#!/usr/bin/env python3
"""Minimal NDJSON v3 client, model profile, and session store for ncnn_moe_worker."""

from __future__ import annotations

import datetime as _datetime
import hashlib
import json
import os
import re
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable


PROTOCOL_VERSION = "ncnn-moe-v3"


class AdapterError(RuntimeError):
    """The model directory or tokenizer metadata is unsupported or invalid."""


class WorkerError(RuntimeError):
    """A native worker process or NDJSON v3 protocol error."""


EventCallback = Callable[[dict[str, Any]], None]


@dataclass(frozen=True)
class VisionMeta:
    start_id: int = 0
    count: int = 0
    img_start_id: int = -1
    img_end_id: int = -1
    vis_row_id: int = -1

    @property
    def enabled(self) -> bool:
        return self.count > 0 and self.img_start_id >= 0 and self.img_end_id >= 0 and self.vis_row_id >= 0

    @classmethod
    def from_ready(cls, ready: dict[str, Any]) -> "VisionMeta":
        model_info = ready.get("model", {})
        vision = model_info.get("vision") if isinstance(model_info, dict) else None
        if not isinstance(vision, dict):
            return cls()
        return cls(
            start_id=int(vision.get("start_id", 0) or 0),
            count=int(vision.get("count", 0) or 0),
            img_start_id=int(vision.get("img_start_id", -1)),
            img_end_id=int(vision.get("img_end_id", -1)),
            vis_row_id=int(vision.get("vis_row_id", -1)),
        )


@dataclass(frozen=True)
class Completion:
    reasoning: str
    answer: str


def model_asset_root(model: Path) -> Path:
    return model.parent if model.is_file() else model


def model_config_path(model: Path) -> Path:
    return model_asset_root(model) / "config.json"


def model_weight_files(model: Path) -> list[Path]:
    if model.is_file():
        if model.suffix.lower() != ".gguf":
            raise AdapterError(f"model file must be GGUF: {model}")
        split = re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})\.gguf", model.name, re.IGNORECASE)
        if split is None:
            return [model]
        shards = [
            model.with_name(model.name[: split.start(2)] + f"{index:05d}" + model.name[split.end(2) :])
            for index in range(1, int(split[3]) + 1)
        ]
        if not shards or any(not path.is_file() for path in shards):
            raise AdapterError(f"GGUF split package is incomplete: {model}")
        return shards
    files = [path for path in model.iterdir() if path.is_file()]
    safetensors = sorted(path for path in files if path.suffix == ".safetensors")
    if safetensors:
        return safetensors
    return sorted(path for path in files if path.suffix.lower() == ".gguf")


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise AdapterError(f"config.json is missing from: {path.parent}") from error
    except json.JSONDecodeError as error:
        raise AdapterError(f"invalid JSON in {path}: {error}") from error
    if not isinstance(value, dict):
        raise AdapterError(f"model config must be a JSON object: {path}")
    return value


_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_GEMMA4_OPEN = "<|channel>"
_GEMMA4_THOUGHT_OPEN = _GEMMA4_OPEN + "thought"
_GEMMA4_CLOSE = "<channel|>"
# Tags that wrap hidden reasoning in streamed model text.
THINK_TAG_RE = re.compile(
    re.escape(_THINK_OPEN) + "|" + re.escape(_THINK_CLOSE) + "|"
    + re.escape(_GEMMA4_THOUGHT_OPEN) + "|" + re.escape(_GEMMA4_CLOSE)
)


def _split_thinking(text: str, thinking: bool) -> Completion:
    if not thinking:
        return Completion("", text.strip())
    text = text.lstrip().removeprefix(_THINK_OPEN)
    if _THINK_CLOSE in text:
        reasoning, answer = text.split(_THINK_CLOSE, 1)
        return Completion(reasoning.strip(), answer.lstrip("\r\n"))
    return Completion(text.strip(), "")


class ModelProfile:
    """Lightweight model descriptor and channel formatter; tokenization stays in C++."""

    def __init__(
        self,
        model: Path,
        *,
        thinking: bool = True,
        ready: dict[str, Any] | None = None,
    ) -> None:
        self.model = Path(model).resolve()
        self._asset_root = model_asset_root(self.model)
        self._config_path = model_config_path(self.model)
        self._weight_files = model_weight_files(self.model)
        self._gguf = bool(self._weight_files and self._weight_files[0].suffix.lower() == ".gguf")
        self.config = _load_json(self._config_path) if self._config_path.is_file() else {}
        self.generation_config = self._read_generation_config()
        self.ready = ready or {}
        model_info = self.ready.get("model", {}) if isinstance(self.ready, dict) else {}
        if not isinstance(model_info, dict):
            model_info = {}
        self.model_info = model_info

        if not self.config and not self._gguf:
            raise AdapterError(f"config.json is missing from: {self._asset_root}")
        config_type = self.config.get("model_type")
        native_type = model_info.get("model_type")
        resolved_type = (native_type or config_type) if self._gguf else (config_type or native_type)
        self.model_type = str(resolved_type or "unknown").lower()
        self.name = self._model_name(self.model_type)
        plain = self.name == "qwen3" and model_info.get("plain_chat") is True
        self.thinking = bool(thinking) and self.name != "phimoe" and not plain
        self.vision = VisionMeta.from_ready(self.ready)
        self.vision_tokenizer_dir = self._detect_vision_tokenizer_dir()

        stops = model_info.get("stop_tokens")
        if isinstance(stops, list) and all(isinstance(t, int) and not isinstance(t, bool) and t >= 0 for t in stops):
            self.stop_tokens = list(dict.fromkeys(stops))
        else:
            self.stop_tokens = []
        self.model_fingerprint = self._compute_fingerprint()

    def _detect_vision_tokenizer_dir(self) -> Path | None:
        candidate = self._asset_root / "Nemotron-Labs-Image-Tokenizer"
        if candidate.is_dir() and (candidate / "config.json").is_file() and (candidate / "model.safetensors").is_file():
            return candidate
        return None

    def _read_generation_config(self) -> dict[str, Any]:
        path = self._asset_root / "generation_config.json"
        if not path.is_file():
            return {}
        try:
            value = _load_json(path)
        except AdapterError:
            return {}
        return value if isinstance(value, dict) else {}

    @staticmethod
    def _model_name(model_type: str) -> str:
        mapping = {
            "gpt_oss": "gpt-oss",
            "gpt-oss": "gpt-oss",
            "gpt_oss_moe": "gpt-oss",
            "deepseek_v4": "deepseek-v4",
            "deepseek-v4": "deepseek-v4",
            "deepseek_v4_flash": "deepseek-v4",
            "deepseek4": "deepseek-v4",
            "qwen4_exp": "qwen3.8",
            "qwen4_exp_text": "qwen3.8",
            "qwen4exp": "qwen3.8",
            "qwen3": "qwen3",
            "qwen3_5_moe": "qwen3.6",
            "qwen3_6": "qwen3.6",
            "qwen3.6": "qwen3.6",
            "qwen3_5": "qwen3.6",
            "qwen35": "qwen3.6",
            "qwen35moe": "qwen3.6",
            "gemma4": "gemma4",
            "gemma4_text": "gemma4",
            "phimoe": "phimoe",
            "bailing_hybrid": "ling",
            "nemotron_h": "nemotron_h",
        }
        name = mapping.get(model_type)
        if name is None:
            raise AdapterError(f"unsupported model_type: {model_type or '<missing>'}")
        return name

    @property
    def context_limit(self) -> int | None:
        native_limit = self.model_info.get("max_context_tokens")
        valid_native = isinstance(native_limit, int) and not isinstance(native_limit, bool) and native_limit > 0
        if self._gguf and valid_native:
            return native_limit
        configs = [self.config]
        text_config = self.config.get("text_config")
        if isinstance(text_config, dict):
            configs.append(text_config)
        for cfg in configs:
            for key in ("max_position_embeddings", "max_sequence_length", "max_seq_len", "max_context_length"):
                value = cfg.get(key)
                if isinstance(value, int) and value > 0:
                    return value
        return native_limit if valid_native else None

    def default_sampling(self) -> tuple[float, int, float]:
        cfg = self.generation_config
        temp = cfg.get("temperature")
        if not isinstance(temp, (int, float)) or isinstance(temp, bool) or temp <= 0:
            temp = 0.9 if self.name == "nemotron_h" else 1.0
        top_k = cfg.get("top_k")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 0:
            top_k = 0 if self.name in {"gpt-oss", "deepseek-v4", "nemotron_h"} else 20
        top_p = cfg.get("top_p")
        if not isinstance(top_p, (int, float)) or isinstance(top_p, bool) or not (0.0 < top_p <= 1.0):
            top_p = 1.0 if self.name in {"gpt-oss", "deepseek-v4", "nemotron_h"} else 0.95
        return float(temp), int(top_k), float(top_p)

    def vision_summary(self) -> str:
        """One-line vision capability shared by the inspect output and the TUI."""
        if not self.vision.enabled:
            return "no"
        return "yes (l24sq_vit)" if self.vision_tokenizer_dir else "tokens only"

    def _compute_fingerprint(self) -> str:
        digest = hashlib.sha256()
        digest.update((PROTOCOL_VERSION + "\0" + self.name + "\0" + self.model_type + "\0").encode("utf-8"))
        for name in ("config.json", "tokenizer_config.json", "unitron_extension_manifest.json"):
            path = self._config_path if name == "config.json" else self._asset_root / name
            if path.is_file():
                digest.update(name.encode("utf-8") + b"\0" + path.read_bytes())
        for path in self._weight_files:
            rel = path.name if self._gguf else path.relative_to(self._asset_root).as_posix()
            digest.update(rel.encode("utf-8") + b"\0" + str(path.stat().st_size).encode("ascii") + b"\0")
        return digest.hexdigest()[:20]

    def decode_completion_text(self, text: str) -> Completion:
        if self.name == "phimoe":
            return Completion("", text.strip())
        if self.name == "gemma4":
            if not self.thinking:
                normalized = re.sub(
                    re.escape(_GEMMA4_THOUGHT_OPEN) + ".*?" + re.escape(_GEMMA4_CLOSE),
                    "",
                    text,
                    flags=re.S,
                )
                return Completion("", normalized.strip())
            normalized = (
                text.replace(_GEMMA4_THOUGHT_OPEN + "\n", "<think>")
                .replace(_GEMMA4_THOUGHT_OPEN, "<think>")
                .replace(_GEMMA4_CLOSE, "</think>")
            )
            if "<think>" not in normalized:
                return Completion("", normalized.strip())
            comp = _split_thinking(normalized, True)
            return Completion(comp.reasoning, comp.answer)
        comp = _split_thinking(text, self.thinking)
        return Completion(comp.reasoning, comp.answer)


def default_worker_path(root: Path) -> Path:
    worker_name = "ncnn_moe_worker.exe" if os.name == "nt" else "ncnn_moe_worker"
    candidates = [
        root / "build-ncnn" / "Release" / worker_name,
        root / "build-ncnn" / worker_name,
        root / "build-test" / "Release" / worker_name,
        root / "build-test" / worker_name,
        root / "build" / "Release" / worker_name,
        root / "build" / worker_name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def find_worker(explicit: str | None, root: Path) -> Path:
    source = "default"
    if explicit:
        candidate = Path(explicit).expanduser()
        source = "--worker"
    elif os.environ.get("NCNN_MOE_WORKER"):
        candidate = Path(os.environ["NCNN_MOE_WORKER"]).expanduser()
        source = "NCNN_MOE_WORKER"
    else:
        candidate = default_worker_path(root)
    if candidate.is_file():
        return candidate.resolve()
    resolved = candidate.resolve()
    if source == "default":
        raise ValueError(f"worker executable not found (checked under build-ncnn/ and build-test/); pass --worker PATH or build ncnn_moe_worker")
    raise ValueError(f"worker from {source} was not found at {resolved}")


RUNTIME_SETTINGS = (
    "backend",
    "device",
    "memory_mb",
    "expert_cache_mb",
    "gpu_cache_mb",
    "expert_memory",
    "io_threads",
)


def runtime_args_from_settings(settings: dict[str, Any]) -> list[str]:
    args: list[str] = []
    backend = settings.get("backend")
    if isinstance(backend, str) and backend and backend != "auto":
        if backend not in ("cpu", "hybrid"):
            raise ValueError(f"unknown backend: {backend}")
        args.extend(["--backend", backend])

    device = settings.get("device")
    if device is not None:
        if isinstance(device, (list, tuple)):
            args.extend(["--device", ",".join(str(d) for d in device)])
        else:
            args.extend(["--device", str(device)])

    for key, flag in (
        ("memory_mb", "--memory-mb"),
        ("expert_cache_mb", "--expert-cache-mb"),
        ("gpu_cache_mb", "--gpu-cache-mb"),
        ("expert_memory", "--expert-memory"),
        ("io_threads", "--io-threads"),
    ):
        value = settings.get(key)
        if value is not None and value != 0 and value != "auto":
            args.extend([flag, str(value)])
    return args


def resolve_model_path(model: str | Path) -> Path:
    """Resolve a model directory or GGUF file, rejecting missing paths."""
    resolved = Path(model).expanduser().resolve()
    if not resolved.is_dir() and not (resolved.is_file() and resolved.suffix.lower() == ".gguf"):
        raise WorkerError(f"model directory or GGUF file does not exist: {resolved}")
    return resolved


class WorkerClient:
    """Strict UTF-8 NDJSON v3 client with single-launch lifecycle."""

    def __init__(
        self,
        worker: Path,
        model: Path,
        runtime_args: Iterable[str] = (),
        *,
        verbose: bool = False,
    ) -> None:
        self.worker = Path(worker).resolve()
        self.model = resolve_model_path(model)
        if not self.worker.is_file():
            raise WorkerError(f"worker does not exist: {self.worker}")

        self._process = subprocess.Popen(
            [str(self.worker), str(self.model), *map(str, runtime_args)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None if verbose else subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="strict",
            bufsize=1,
        )
        self._closed = False
        try:
            ready = self._read_event()
            self._raise_for_error(ready)
            if ready.get("e") != "ready" or ready.get("protocol") != PROTOCOL_VERSION:
                raise WorkerError(f"unexpected worker handshake (expected {PROTOCOL_VERSION}): {ready}")
            self.ready = ready
        except BaseException:
            self._terminate()
            raise

    def _send(self, payload: dict[str, Any]) -> None:
        if self._closed or self._process.stdin is None:
            raise WorkerError("worker is closed")
        try:
            self._process.stdin.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
        except UnicodeEncodeError as error:
            raise WorkerError("worker request must contain valid UTF-8 text") from error
        self._process.stdin.flush()

    def _read_event(self) -> dict[str, Any]:
        if self._process.stdout is None:
            raise WorkerError("worker stdout is unavailable")
        try:
            line = self._process.stdout.readline()
        except UnicodeDecodeError as error:
            raise WorkerError("worker emitted invalid UTF-8") from error
        if not line:
            code = self._process.poll()
            raise WorkerError(f"worker exited unexpectedly (return code {code})")
        try:
            event = json.loads(line)
        except json.JSONDecodeError as error:
            raise WorkerError(f"worker emitted invalid JSONL: {line.rstrip()!r}") from error
        if not isinstance(event, dict):
            raise WorkerError(f"worker event must be a JSON object: {event!r}")
        return event

    @staticmethod
    def _raise_for_error(event: dict[str, Any]) -> None:
        if event.get("e") == "error":
            code = event.get("code", "worker_error")
            message = event.get("message", "native worker error")
            raise WorkerError(f"{code}: {message}")

    def request(self, payload: dict[str, Any], *, expected: str) -> dict[str, Any]:
        self._send(payload)
        event = self._read_event()
        self._raise_for_error(event)
        if event.get("e") != expected:
            raise WorkerError(f"expected {expected!r}, received {event.get('e')!r}")
        return event

    def create_session(
        self,
        session_id: str,
        *,
        seed: int = 0,
        prefill_chunk_size: int = 0,
    ) -> dict[str, Any]:
        return self.request(
            {
                "op": "create_session",
                "session_id": session_id,
                "seed": seed,
                "prefill_chunk_size": prefill_chunk_size,
            },
            expected="session_created",
        )

    def generate(
        self,
        session_id: str,
        *,
        messages: list[dict[str, Any]],
        assistant_prefix: str | None = None,
        enable_thinking: bool | None = None,
        context_tokens: int | None = None,
        request_id: str = "generate",
        max_new_tokens: int = 0,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        min_p: float = 0.0,
        extra_stop_tokens: list[int | str] | None = None,
        metrics_interval_ms: int = 0,
        on_event: EventCallback | None = None,
    ) -> tuple[dict[str, Any], list[int]]:
        payload: dict[str, Any] = {
            "op": "generate",
            "request_id": request_id,
            "session_id": session_id,
            "messages": messages,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "min_p": min_p,
            "metrics_interval_ms": metrics_interval_ms,
        }
        if assistant_prefix:
            payload["assistant_prefix"] = assistant_prefix
        if enable_thinking is not None:
            payload["enable_thinking"] = enable_thinking
        if context_tokens is not None:
            payload["context_tokens"] = context_tokens
        if extra_stop_tokens:
            payload["extra_stop_tokens"] = extra_stop_tokens

        self._send(payload)
        tokens: list[int] = []
        callback_error: Exception | None = None

        def consume(ev: dict[str, Any]) -> None:
            nonlocal callback_error
            self._raise_for_error(ev)
            kind = ev.get("e")
            if kind == "t":
                tokens.append(int(ev["id"]))
            elif kind == "v":
                tokens.extend(int(i) for i in ev.get("ids", ()))
            if on_event is not None and callback_error is None:
                try:
                    on_event(ev)
                except Exception as exc:
                    callback_error = exc

        try:
            while True:
                event = self._read_event()
                consume(event)
                if event.get("e") == "done":
                    if callback_error is not None:
                        raise callback_error
                    return event, tokens
        except KeyboardInterrupt as error:
            try:
                self._send({"op": "cancel", "request_id": request_id})
                while True:
                    event = self._read_event()
                    consume(event)
                    if event.get("e") == "done":
                        break
            except (OSError, WorkerError):
                pass
            raise WorkerError("generation cancelled by user") from error

    def reset(self, session_id: str) -> dict[str, Any]:
        return self.request({"op": "reset", "session_id": session_id}, expected="reset")

    def compact(
        self,
        session_id: str,
        *,
        messages: list[dict[str, Any]],
        enable_thinking: bool | None = None,
        context_tokens: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"op": "compact", "session_id": session_id, "messages": messages}
        if enable_thinking is not None:
            payload["enable_thinking"] = enable_thinking
        if context_tokens is not None:
            payload["context_tokens"] = context_tokens
        return self.request(payload, expected="compacted")

    def stats(
        self,
        session_id: str,
        *,
        messages: list[dict[str, Any]] | None = None,
        enable_thinking: bool | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"op": "stats", "session_id": session_id}
        if messages is not None:
            payload["messages"] = messages
            if enable_thinking is not None:
                payload["enable_thinking"] = enable_thinking
        return self.request(payload, expected="stats")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._process.poll() is None and self._process.stdin is not None:
                self._process.stdin.write('{"op":"shutdown"}\n')
                self._process.stdin.flush()
                while True:
                    event = self._read_event()
                    if event.get("e") in {"shutdown", "error"}:
                        break
        except (BrokenPipeError, OSError, WorkerError):
            pass
        finally:
            self._terminate()

    def _terminate(self) -> None:
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=3)
        for stream in (self._process.stdin, self._process.stdout):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass


def repo_root() -> Path:
    """Repository root when running from a source checkout, else the cwd."""
    source_root = Path(__file__).resolve().parents[1]
    if (source_root / "CMakeLists.txt").is_file():
        return source_root
    return Path.cwd().resolve()


def state_root() -> Path:
    override = os.environ.get("NCNN_MOE_CONFIG_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return repo_root() / ".ncnn-moe"


def safe_name(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip(".-")
    return value[:80] or "session"


def unaligned_safetensors_shards(model: Path) -> list[Path]:
    """Shards whose payload start is not 8-byte aligned, defeating zero-copy mmap."""
    if not model.is_dir():
        return []
    from tools.safetensors_header import read_safetensors_header

    unaligned: list[Path] = []
    for path in sorted(model.glob("*.safetensors")):
        try:
            _, data_start = read_safetensors_header(path)
        except (OSError, ValueError):
            continue
        if data_start % 8 != 0:
            unaligned.append(path)
    return unaligned


class SessionStore:
    def __init__(self, root: Path | None = None) -> None:
        self.root = (root or state_root()).resolve()
        self.sessions_dir = self.root / "sessions"

    def new_id(self) -> str:
        return _datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]

    def path_for(self, session_id: str) -> Path:
        return self.sessions_dir / f"{safe_name(session_id)}.json"

    def load(self, session_id: str) -> dict[str, Any] | None:
        try:
            value = json.loads(self.path_for(session_id).read_text(encoding="utf-8"))
            return value if isinstance(value, dict) else None
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return None

    def save(self, record: dict[str, Any]) -> None:
        session_id = str(record.get("id", ""))
        if not session_id:
            raise ValueError("session record requires id")
        updated = dict(record)
        updated["updated_at"] = _datetime.datetime.now(_datetime.timezone.utc).isoformat()
        target = self.path_for(session_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_suffix(".json.tmp")
        temp.write_text(json.dumps(updated, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temp.replace(target)

    def delete(self, session_id: str) -> bool:
        try:
            self.path_for(session_id).unlink()
            return True
        except FileNotFoundError:
            return False

    def rename(self, session_id: str, title: str) -> dict[str, Any]:
        record = self.load(session_id)
        if record is None:
            raise ValueError(f"session does not exist: {session_id}")
        record["title"] = title.strip() or session_id
        self.save(record)
        return record

    def list(self) -> list[dict[str, Any]]:
        if not self.sessions_dir.is_dir():
            return []
        records: list[dict[str, Any]] = []
        for path in sorted(self.sessions_dir.glob("*.json"), reverse=True):
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            if isinstance(value, dict) and value.get("id"):
                records.append(value)
        return records

    def summary_lines(self) -> list[str]:
        keys = ("id", "title", "model_type", "updated_at")
        return ["\t".join(str(record.get(key, "")) for key in keys) for record in self.list()]
