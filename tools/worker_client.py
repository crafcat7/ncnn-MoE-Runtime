#!/usr/bin/env python3
"""Minimal NDJSON v3 client, model profile, and session store for ncnn_moe_worker."""

from __future__ import annotations

import contextlib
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

from tools.safetensors_header import read_safetensors_header


PROTOCOL_VERSION = "ncnn-moe-v3"
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
GEMMA4_OPEN = "<|channel>"
GEMMA4_THOUGHT_OPEN = GEMMA4_OPEN + "thought"
GEMMA4_CLOSE = "<channel|>"
# Worker model_type aliases mapped to the CLI profile names.
MODEL_NAMES = {
    "gpt_oss": "gpt-oss", "gpt-oss": "gpt-oss", "gpt_oss_moe": "gpt-oss",
    "deepseek_v4": "deepseek-v4", "deepseek-v4": "deepseek-v4",
    "deepseek_v4_flash": "deepseek-v4", "deepseek4": "deepseek-v4",
    "qwen4_exp": "qwen3.8", "qwen4_exp_text": "qwen3.8", "qwen4exp": "qwen3.8",
    "qwen4_moe": "qwen4", "qwen4_moe_text": "qwen4", "qwen4moe": "qwen4", "qwen4": "qwen4",
    "qwen3": "qwen3",
    "qwen3_5_moe": "qwen3.6", "qwen3_6": "qwen3.6", "qwen3.6": "qwen3.6",
    "qwen3_5": "qwen3.6", "qwen35": "qwen3.6", "qwen35moe": "qwen3.6",
    "gemma4": "gemma4", "gemma4_text": "gemma4",
    "phimoe": "phimoe", "bailing_hybrid": "ling", "nemotron_h": "nemotron_h",
}
RUNTIME_SETTINGS = (
    "backend",
    "device",
    "memory_mb",
    "expert_cache_mb",
    "gpu_cache_mb",
    "expert_host_layers",
    "expert_memory",
    "io_threads",
    "expert_io_mode",
    "mmproj",
)


def _set_optional(payload: dict[str, Any], values: tuple[tuple[str, Any], ...]) -> None:
    """Copy non-empty optional request fields into the payload."""
    for key, value in values:
        if value not in (None, [], ""):
            payload[key] = value


class AdapterError(RuntimeError):
    """The model directory or tokenizer metadata is unsupported or invalid."""


class WorkerError(RuntimeError):
    """A native worker process or NDJSON v3 protocol error."""


EventCallback = Callable[[dict[str, Any]], None]


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass(frozen=True)
class VisionMeta:
    """Visual token range and marker IDs reported by the native worker."""

    start_id: int = 0
    count: int = 0
    img_start_id: int = -1
    img_end_id: int = -1
    vis_row_id: int = -1

    @property
    def enabled(self) -> bool:
        return self.count > 0 and min(self.img_start_id, self.img_end_id, self.vis_row_id) >= 0

    @classmethod
    def from_ready(cls, ready: dict[str, Any]) -> "VisionMeta":
        model_info = ready.get("model")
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
class MultimodalMeta:
    """Compact multimodal capability metadata reported by the worker."""

    enabled: bool = False
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    vision_mode: str = "none"
    patch: int = 16
    mel_bins: int = 128
    uses_mrope: bool = False
    text_first: bool = False

    @property
    def supports_image_in(self) -> bool:
        return "image" in self.inputs

    @property
    def supports_video_in(self) -> bool:
        return "video" in self.inputs

    @property
    def supports_audio_in(self) -> bool:
        return "audio" in self.inputs

    @property
    def supports_image_out(self) -> bool:
        return "image" in self.outputs

    @classmethod
    def from_ready(cls, ready: dict[str, Any]) -> "MultimodalMeta":
        model_info = ready.get("model")
        mm = model_info.get("multimodal") if isinstance(model_info, dict) else None
        if not isinstance(mm, dict):
            return cls()
        return cls(
            enabled=True,
            inputs=tuple(str(item) for item in (mm.get("inputs") or ())),
            outputs=tuple(str(item) for item in (mm.get("outputs") or ())),
            vision_mode=str(mm.get("vision_mode", "none")),
            patch=int(mm.get("patch", 16) or 16),
            mel_bins=int(mm.get("mel_bins", 128) or 128),
            uses_mrope=bool(mm.get("uses_mrope", False)),
            text_first=bool(mm.get("text_first", False)),
        )


@dataclass(frozen=True)
class Completion:
    reasoning: str
    answer: str


def model_asset_root(model: Path) -> Path:
    return model.parent if model.is_file() else model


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
    gguf_files = sorted(path for path in files if path.suffix.lower() == ".gguf")
    main_gguf = [path for path in gguf_files if "mmproj" not in path.name.lower()]
    return main_gguf if main_gguf else gguf_files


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


def _split_thinking(text: str, thinking: bool) -> Completion:
    if not thinking:
        return Completion("", text.strip())
    text = text.lstrip().removeprefix(THINK_OPEN)
    if THINK_CLOSE in text:
        reasoning, answer = text.split(THINK_CLOSE, 1)
        return Completion(reasoning.strip(), answer.lstrip("\r\n"))
    return Completion(text.strip(), "")


class ModelProfile:
    """Lightweight model descriptor and channel formatter; tokenization stays in C++."""

    def __init__(self, model: Path, *, thinking: bool = True, reasoning_effort: str | None = None,
                 preserve_thinking: bool = True, ready: dict[str, Any] | None = None) -> None:
        self.model = Path(model).resolve()
        self._asset_root = model_asset_root(self.model)
        self._config_path = self._asset_root / "config.json"
        self._weight_files = model_weight_files(self.model)
        self._gguf = bool(self._weight_files and self._weight_files[0].suffix.lower() == ".gguf")
        self.config = _load_json(self._config_path) if self._config_path.is_file() else {}
        self.generation_config = self._read_generation_config()
        self.ready = ready or {}
        model_info = self.ready.get("model")
        self.model_info = model_info if isinstance(model_info, dict) else {}

        if not self.config and not self._gguf:
            raise AdapterError(f"config.json is missing from: {self._asset_root}")
        config_type = self.config.get("model_type")
        native_type = self.model_info.get("model_type")
        resolved_type = (native_type or config_type) if self._gguf else (config_type or native_type)
        self.model_type = str(resolved_type or "unknown").lower()
        name = MODEL_NAMES.get(self.model_type)
        if name is None:
            raise AdapterError(f"unsupported model_type: {self.model_type or '<missing>'}")
        self.name = name
        plain = self.name == "qwen3" and self.model_info.get("plain_chat") is True
        self.thinking = bool(thinking) and reasoning_effort != "off" and self.name != "phimoe" and not plain
        self.reasoning_effort = reasoning_effort if self.name == "qwen4" else None
        self.preserve_thinking = bool(preserve_thinking)
        self.vision = VisionMeta.from_ready(self.ready)
        self.multimodal = MultimodalMeta.from_ready(self.ready)

        stops = self.model_info.get("stop_tokens")
        if isinstance(stops, list) and all(_is_int(token) and token >= 0 for token in stops):
            self.stop_tokens = list(dict.fromkeys(stops))
        else:
            self.stop_tokens = []
        self.model_fingerprint = self._compute_fingerprint()

    def _read_generation_config(self) -> dict[str, Any]:
        path = self._asset_root / "generation_config.json"
        if not path.is_file():
            return {}
        try:
            return _load_json(path)
        except AdapterError:
            return {}

    @property
    def context_limit(self) -> int | None:
        native_limit = self.model_info.get("max_context_tokens")
        valid_native = _is_int(native_limit) and native_limit > 0
        if self._gguf and valid_native:
            return native_limit
        for config in (self.config, self.config.get("text_config")):
            if not isinstance(config, dict):
                continue
            for key in ("max_position_embeddings", "max_sequence_length", "max_seq_len", "max_context_length"):
                value = config.get(key)
                if _is_int(value) and value > 0:
                    return value
        return native_limit if valid_native else None

    def default_sampling(self) -> tuple[float, int, float]:
        cfg = self.generation_config
        greedy = self.name in {"gpt-oss", "deepseek-v4", "nemotron_h"}
        temperature = cfg.get("temperature")
        if not _is_number(temperature) or temperature <= 0:
            temperature = 0.9 if self.name == "nemotron_h" else 1.0
        top_k = cfg.get("top_k")
        if not _is_int(top_k) or top_k < 0:
            top_k = 0 if greedy else 20
        top_p = cfg.get("top_p")
        if not _is_number(top_p) or not 0.0 < top_p <= 1.0:
            top_p = 1.0 if greedy else 0.95
        return float(temperature), int(top_k), float(top_p)

    def vision_summary(self) -> str:
        """One-line multimodal capability shared by the inspect output and the TUI."""
        if self.multimodal.enabled:
            inputs = ",".join(self.multimodal.inputs) or "text"
            outputs = ",".join(self.multimodal.outputs) or "text"
            return f"yes ({self.multimodal.vision_mode}; in={inputs}; out={outputs})"
        if not self.vision.enabled:
            return "no"
        return "tokens only"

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
            # Stop tokens are protocol markers; legacy events may still carry them.
            text = text.rstrip()
            stripping = True
            while stripping:
                stripping = False
                for marker in ("<turn|>", "<end_of_turn>", "<eos>"):
                    if text.endswith(marker):
                        text = text[: -len(marker)].rstrip()
                        stripping = True
                        break
            if not self.thinking:
                normalized = re.sub(
                    re.escape(GEMMA4_THOUGHT_OPEN) + ".*?" + re.escape(GEMMA4_CLOSE),
                    "",
                    text,
                    flags=re.S,
                )
                return Completion("", normalized.strip())
            normalized = (
                text.replace(GEMMA4_THOUGHT_OPEN + "\n", "<think>")
                .replace(GEMMA4_THOUGHT_OPEN, "<think>")
                .replace(GEMMA4_CLOSE, "</think>")
            )
            if "<think>" not in normalized:
                return Completion("", normalized.strip())
            return _split_thinking(normalized, True)
        return _split_thinking(text, self.thinking)


def default_worker_path(root: Path) -> Path:
    worker_name = "ncnn_moe_worker.exe" if os.name == "nt" else "ncnn_moe_worker"
    candidates = [root / base / variant / worker_name for base in ("build-ncnn", "build-test", "build") for variant in ("Release", "")]
    candidates += [root / base / worker_name for base in ("build-ncnn", "build-test", "build")]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def find_worker(explicit: str | None, root: Path) -> Path:
    if explicit:
        candidate, source = Path(explicit).expanduser(), "--worker"
    elif os.environ.get("NCNN_MOE_WORKER"):
        candidate, source = Path(os.environ["NCNN_MOE_WORKER"]).expanduser(), "NCNN_MOE_WORKER"
    else:
        candidate, source = default_worker_path(root), "default"
    if candidate.is_file():
        return candidate.resolve()
    if source == "default":
        raise ValueError("worker executable not found (checked under build-ncnn/ and build-test/); "
                         "pass --worker PATH or build ncnn_moe_worker")
    raise ValueError(f"worker from {source} was not found at {candidate.resolve()}")


def runtime_args_from_settings(settings: dict[str, Any]) -> list[str]:
    args: list[str] = []
    backend = settings.get("backend")
    if backend and backend != "auto":
        if backend not in ("cpu", "hybrid"):
            raise ValueError(f"unknown backend: {backend}")
        args += ["--backend", backend]
    device = settings.get("device")
    if isinstance(device, (list, tuple)):
        args += ["--device", ",".join(str(index) for index in device)]
    elif device is not None:
        args += ["--device", str(device)]
    for key, flag in (("memory_mb", "--memory-mb"), ("expert_cache_mb", "--expert-cache-mb"),
                      ("gpu_cache_mb", "--gpu-cache-mb"), ("expert_host_layers", "--expert-host-layers"),
                      ("expert_memory", "--expert-memory"), ("io_threads", "--io-threads"),
                      ("expert_io_mode", "--expert-io-mode"), ("mmproj", "--mmproj")):
        value = settings.get(key)
        if value is not None and value != 0 and value != "auto" and value != "":
            args += [flag, str(value)]
    return args


def resolve_model_path(model: str | Path) -> Path:
    """Resolve a model directory or GGUF file, rejecting missing paths."""
    resolved = Path(model).expanduser().resolve()
    if not resolved.is_dir() and not (resolved.is_file() and resolved.suffix.lower() == ".gguf"):
        raise WorkerError(f"model directory or GGUF file does not exist: {resolved}")
    return resolved


class WorkerClient:
    """Strict UTF-8 NDJSON v3 client with single-launch lifecycle."""

    def __init__(self, worker: Path, model: Path, runtime_args: Iterable[str] = (), *, verbose: bool = False) -> None:
        self.worker = Path(worker).resolve()
        self.model = resolve_model_path(model)
        if not self.worker.is_file():
            raise WorkerError(f"worker does not exist: {self.worker}")
        self._process = subprocess.Popen( [str(self.worker), str(self.model), *map(str, runtime_args)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=None if verbose else subprocess.DEVNULL,
            text=True, encoding="utf-8", errors="strict", bufsize=1,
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
            raise WorkerError(f"worker exited unexpectedly (return code {self._process.poll()})")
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
            raise WorkerError(f"{event.get('code', 'worker_error')}: {event.get('message', 'native worker error')}")

    def request(self, payload: dict[str, Any], *, expected: str) -> dict[str, Any]:
        self._send(payload)
        event = self._read_event()
        self._raise_for_error(event)
        if event.get("e") != expected:
            raise WorkerError(f"expected {expected!r}, received {event.get('e')!r}")
        return event

    def create_session(self, session_id: str, *, seed: int = 0, prefill_chunk_size: int = 0) -> dict[str, Any]:
        payload = {"op": "create_session", "session_id": session_id, "seed": seed, "prefill_chunk_size": prefill_chunk_size}
        return self.request(payload, expected="session_created")

    def generate(
        self, session_id: str, *, messages: list[dict[str, Any]], assistant_prefix: str | None = None,
        enable_thinking: bool | None = None, reasoning_effort: str | None = None,
        preserve_thinking: bool | None = None, context_tokens: int | None = None, request_id: str = "generate",
        max_new_tokens: int = 0, temperature: float = 0.0, top_k: int = 0, top_p: float = 1.0,
        min_p: float = 0.0, extra_stop_tokens: list[int | str] | None = None,
        enable_speculative: bool | None = None,
        metrics_interval_ms: int = 0, on_event: EventCallback | None = None,
    ) -> tuple[dict[str, Any], list[int]]:
        payload: dict[str, Any] = {
            "op": "generate", "request_id": request_id, "session_id": session_id, "messages": messages,
            "max_new_tokens": max_new_tokens, "temperature": temperature, "top_k": top_k,
            "top_p": top_p, "min_p": min_p, "metrics_interval_ms": metrics_interval_ms,
        }
        _set_optional(payload, (
            ("assistant_prefix", assistant_prefix), ("enable_thinking", enable_thinking),
            ("reasoning_effort", reasoning_effort), ("preserve_thinking", preserve_thinking),
            ("context_tokens", context_tokens), ("extra_stop_tokens", extra_stop_tokens),
            ("enable_speculative", enable_speculative),
        ))

        self._send(payload)
        tokens: list[int] = []
        callback_error: Exception | None = None

        def consume(event: dict[str, Any]) -> None:
            nonlocal callback_error
            self._raise_for_error(event)
            kind = event.get("e")
            if kind == "t":
                tokens.append(int(event["id"]))
            elif kind == "v":
                tokens.extend(int(index) for index in event.get("ids", ()))
            if on_event is not None and callback_error is None:
                try:
                    on_event(event)
                except Exception as error:  # noqa: BLE001 - re-raised after the stream drains
                    callback_error = error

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
                    cancelled = self._read_event()
                    consume(cancelled)
                    if cancelled.get("e") == "done":
                        break
            except (OSError, WorkerError):
                pass
            raise WorkerError("generation cancelled by user") from error

    def reset(self, session_id: str) -> dict[str, Any]:
        return self.request({"op": "reset", "session_id": session_id}, expected="reset")

    def compact(self, session_id: str, *, messages: list[dict[str, Any]],
                enable_thinking: bool | None = None, reasoning_effort: str | None = None,
                preserve_thinking: bool | None = None, context_tokens: int | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"op": "compact", "session_id": session_id, "messages": messages}
        _set_optional(payload, (("enable_thinking", enable_thinking), ("reasoning_effort", reasoning_effort),
                                ("preserve_thinking", preserve_thinking), ("context_tokens", context_tokens)))
        return self.request(payload, expected="compacted")

    def decode_image(self, codes: list[int] | tuple[int, ...], height: int, width: int,
                     *, path: Path | str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "op": "decode_image",
            "codes": [int(code) for code in codes],
            "height": int(height),
            "width": int(width),
            "path": str(path),
        }
        return self.request(payload, expected="decoded_image")

    def stats(self, session_id: str, *, messages: list[dict[str, Any]] | None = None,
              enable_thinking: bool | None = None, reasoning_effort: str | None = None,
              preserve_thinking: bool | None = None, memory: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {"op": "stats", "session_id": session_id}
        if memory:
            payload["memory"] = True
        if messages is not None:
            payload["messages"] = messages
            _set_optional(payload, (("enable_thinking", enable_thinking), ("reasoning_effort", reasoning_effort),
                                    ("preserve_thinking", preserve_thinking)))
        return self.request(payload, expected="stats")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._process.poll() is None and self._process.stdin is not None:
                self._process.stdin.write('{"op":"shutdown"}\n')
                self._process.stdin.flush()
                while self._read_event().get("e") not in {"shutdown", "error"}:
                    pass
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
                with contextlib.suppress(OSError):
                    stream.close()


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
    unaligned: list[Path] = []
    for path in sorted(model.glob("*.safetensors")):
        try:
            data_start = read_safetensors_header(path)[1]
        except (OSError, ValueError):
            continue
        if data_start % 8 != 0:
            unaligned.append(path)
    return unaligned


class SessionStore:
    """Session records persisted as JSON under the configured state root."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = (root or state_root()).resolve()
        self.sessions_dir = self.root / "sessions"

    def new_id(self) -> str:
        return _datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]

    def path_for(self, session_id: str) -> Path:
        return self.sessions_dir / f"{safe_name(session_id)}.json"

    @staticmethod
    def _read(path: Path) -> dict[str, Any] | None:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return None
        return value if isinstance(value, dict) else None

    def load(self, session_id: str) -> dict[str, Any] | None:
        return self._read(self.path_for(session_id))

    def save(self, record: dict[str, Any]) -> None:
        session_id = str(record.get("id", ""))
        if not session_id:
            raise ValueError("session record requires id")
        updated = dict(record)
        updated["updated_at"] = _datetime.datetime.now(_datetime.timezone.utc).isoformat()
        target = self.path_for(session_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(updated, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(target)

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
        return [ record
            for path in sorted(self.sessions_dir.glob("*.json"), reverse=True)
            if (record := self._read(path)) and record.get("id")
        ]

    def summary_lines(self) -> list[str]:
        keys = ("id", "title", "model_type", "updated_at")
        return ["\t".join(str(record.get(key, "")) for key in keys) for record in self.list()]
