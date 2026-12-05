#!/usr/bin/env python3
"""Interactive terminal UI, streaming renderer, and multimodal commands."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from tools import APP_NAME, TAGLINE
from tools.vision_l24sq import (
    DEFAULT_IMAGE_SIZE,
    NEMOTRON_IMAGE_SYSTEM_PROMPT,
    RECOMMENDED_IMAGE_SIZES,
    EncodedImage,
    L24SQVisionTokenizer,
    VisionError,
    extract_image_blocks,
    image_generation_budget,
    parse_image_size,
)
from tools.worker_client import (
    THINK_TAG_RE,
    AdapterError,
    Completion,
    ModelProfile,
    SessionStore,
    WorkerClient,
    WorkerError,
)

_LARGE_IMAGE_TOKENS = 8192
_SUGGESTED_GPU_CACHE_MB = 2000


def _optional_rich() -> tuple[Any, Any]:
    try:
        from rich.console import Console
        from rich.panel import Panel

        return Console, Panel
    except ImportError:
        return None, None


def _optional_prompt_toolkit() -> tuple[Any, Any, Any]:
    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.completion import WordCompleter
        from prompt_toolkit.history import FileHistory

        return PromptSession, WordCompleter, FileHistory
    except ImportError:
        return None, None, None


def _input_key_bindings() -> Any:
    """Keep pasted multi-line drafts buffered; only a manual Enter sends them.

    The session runs in multiline mode so a bracketed paste (multi-line text,
    blank lines included) lands in the buffer instead of executing per line.
    Enter always submits the whole draft; Ctrl+J (and Alt+Enter where the
    terminal forwards it) inserts a newline for hand-written multi-line prompts;
    Ctrl+D submits a non-empty draft and exits on an empty one.
    """
    from prompt_toolkit.key_binding import KeyBindings

    bindings = KeyBindings()

    @bindings.add("enter")
    def _(event: Any) -> None:
        event.current_buffer.validate_and_handle()

    @bindings.add("c-j")
    def _(event: Any) -> None:
        event.current_buffer.insert_text("\n")

    @bindings.add("escape", "enter")
    def _(event: Any) -> None:
        event.current_buffer.insert_text("\n")

    @bindings.add("c-d")
    def _(event: Any) -> None:
        buffer = event.current_buffer
        if buffer.text:
            buffer.validate_and_handle()
        else:
            event.app.exit(exception=EOFError)

    return bindings


def _format_bytes_gb(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "N/A"
    gb = float(value) / 1_000_000_000.0
    if gb < 0.01 and value > 0:
        return f"{float(value) / 1_000_000.0:.1f} MB"
    return f"{gb:.2f} GB"


def _format_duration_ms(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "N/A"
    ms = float(value)
    return f"{ms / 1000.0:.2f} s" if ms >= 1000.0 else f"{ms:.0f} ms"


def _file_link(path: Path) -> str:
    """Clickable file:// hyperlink on terminals; plain path otherwise."""
    resolved = path.expanduser().resolve()
    if not sys.stderr.isatty():
        return str(resolved)
    return f"\x1b]8;;{resolved.as_uri()}\x1b\\{resolved}\x1b]8;;\x1b\\"


def format_summary_bar(done: dict[str, Any], context_limit: int | None, reused: bool) -> str:
    timing = done.get("timing", {}) if isinstance(done.get("timing"), dict) else {}
    cache = done.get("cache", {}) if isinstance(done.get("cache"), dict) else {}
    parts: list[str] = []
    if isinstance(timing.get("prompt_tps"), (int, float)):
        parts.append(f"Prompt {float(timing['prompt_tps']):.1f} t/s")
    if isinstance(timing.get("gen_tps"), (int, float)):
        parts.append(f"Gen {float(timing['gen_tps']):.1f} t/s")
    if isinstance(timing.get("ttft_ms"), (int, float)):
        parts.append(f"TTFT {_format_duration_ms(timing['ttft_ms'])}")
    seq = done.get("seq")
    if isinstance(seq, int):
        lim = f"{context_limit:,}" if context_limit else "auto"
        parts.append(f"Ctx {seq:,}/{lim}")
    if isinstance(cache.get("hit_rate"), (int, float)):
        parts.append(f"Cache {float(cache['hit_rate']) * 100:.0f}%")
    if reused:
        parts.append("Prefix reused")
    return " · ".join(parts) if parts else "Done"


def _extract_inline_images(prompt: str) -> tuple[str, list[Path]]:
    """Extract @path/to/image.png or @"path with spaces" references from user prompt."""
    found: list[Path] = []
    pattern = re.compile(r'@(?:"([^"]+)"|\'([^\']+)\'|([^\s]+))')

    def replace(match: re.Match[str]) -> str:
        raw = match.group(1) or match.group(2) or match.group(3)
        candidate = Path(raw).expanduser()
        if candidate.is_file():
            found.append(candidate.resolve())
            return ""
        return match.group(0)

    cleaned = re.sub(r"\s{2,}", " ", pattern.sub(replace, prompt)).strip()
    return cleaned, found


class ConversationApp:
    """Unified controller for one-shot runs, image generation, and interactive chat."""

    def __init__(
        self,
        *,
        profile: ModelProfile,
        client: WorkerClient,
        store: SessionStore,
        settings: dict[str, Any],
        stream: bool = True,
        max_new_tokens: int = 0,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        min_p: float = 0.0,
        seed: int = 0,
        prefill_chunk_size: int = 0,
        context_tokens: int = 0,
        metrics_interval_ms: int = 0,
        vision_device: str = "auto",
        keep_vision_loaded: bool = False,
        default_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
        system_prompt: str = "",
        record: dict[str, Any] | None = None,
        ephemeral: bool = False,
        title: str = "",
        banner: bool = True,
        strict_image_grid: bool = False,
    ) -> None:
        self.profile = profile
        self.client = client
        self.store = store
        self.settings = settings
        self.output_dir = (Path.cwd() / "outputs").resolve()
        self.stream = stream
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.min_p = min_p
        self.seed = seed
        self.prefill_chunk_size = prefill_chunk_size
        self.context_tokens = context_tokens
        self.metrics_interval_ms = metrics_interval_ms
        self.vision_device = vision_device
        self.keep_vision_loaded = keep_vision_loaded
        self.default_size = default_size
        self.ephemeral = ephemeral
        self.banner = banner
        self.strict_image_grid = strict_image_grid

        console_cls, panel_cls = _optional_rich()
        self.console = console_cls(stderr=True) if console_cls else None
        self.panel_cls = panel_cls
        self.native_session_id = "main"
        self.messages: list[dict[str, Any]] = []
        self.pending_images: list[EncodedImage] = []
        self.last_reasoning = ""
        self.last_image: Any = None
        self.last_image_path: Path | None = None
        self._vision: L24SQVisionTokenizer | None = None

        self.record = record or self._new_record(title or "New conversation")
        if record:
            self.messages = [
                msg for msg in record.get("messages", [])
                if isinstance(msg, dict) and "role" in msg and "content" in msg
            ]
        if system_prompt and not any(m.get("role") == "system" for m in self.messages):
            self.messages.insert(0, {"role": "system", "content": system_prompt})

        self.client.create_session(
            self.native_session_id,
            seed=self.seed,
            prefill_chunk_size=self.prefill_chunk_size,
        )
        if record and self.messages:
            try:
                replay = self.client.compact(
                    self.native_session_id,
                    messages=self.messages,
                    enable_thinking=self.profile.thinking,
                    context_tokens=self.context_limit,
                )
                self._status(f"resumed {record.get('id')} ({len(self.messages)} msgs, {replay.get('seq', 0)} tokens)")
            except (WorkerError, AdapterError) as error:
                self._status(f"session replay skipped: {error}")

    @property
    def context_limit(self) -> int | None:
        if self.context_tokens > 0:
            return self.context_tokens
        return self.profile.context_limit

    def _new_record(self, title: str) -> dict[str, Any]:
        return {
            "id": self.store.new_id(),
            "title": title,
            "model_type": self.profile.model_type,
            "model_fingerprint": self.profile.model_fingerprint,
            "messages": self.messages,
        }

    def _vision_tokenizer(self) -> L24SQVisionTokenizer:
        if self._vision is None:
            if self.profile.vision_tokenizer_dir is None:
                raise VisionError("Nemotron-Labs-Image-Tokenizer directory not found alongside model")
            self._vision = L24SQVisionTokenizer(
                self.profile.vision_tokenizer_dir,
                device=self.vision_device,
                offload=not self.keep_vision_loaded,
            )
        return self._vision

    def _status(self, message: str) -> None:
        if self.console is not None:
            self.console.print(f"[dim]{message}[/dim]")
        else:
            print(f"[{message}]", file=sys.stderr, flush=True)

    def _save_session(self) -> None:
        if self.ephemeral:
            return
        self.record["messages"] = self.messages
        for msg in self.messages:
            if msg.get("role") == "user":
                content = msg.get("content")
                text = content if isinstance(content, str) else " ".join(
                    p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
                )
                if text.strip() and self.record.get("title") == "New conversation":
                    self.record["title"] = text.strip().splitlines()[0][:60]
                break
        self.store.save(self.record)

    def show_banner(self) -> None:
        ready = self.client.ready
        res = ready.get("resources", {})
        hw = ready.get("hardware", {})
        gpus = hw.get("gpus", [])
        gpu_text = ", ".join(f"{g.get('name')} ({_format_bytes_gb(g.get('heap_budget_bytes'))})" for g in gpus) or "CPU only"
        prompt_cls, _, _ = _optional_prompt_toolkit()
        input_hint = "Enter to send · Ctrl+J newline · Ctrl+D send/quit" if prompt_cls is not None else "Enter to send"
        vis_status = self.profile.vision_summary()
        lines = [
            f"Model     {self.profile.model.name} ({self.profile.model_type})",
            f"Backend   {res.get('backend', 'auto')} · {res.get('expert_memory', 'auto')} · {gpu_text}",
            f"Memory    RAM budget {_format_bytes_gb(res.get('host_memory_bytes'))} · Expert cache {_format_bytes_gb(res.get('expert_cache_bytes'))}",
            f"Vision    {vis_status} · default size {self.default_size[0]}x{self.default_size[1]}",
            f"Session   {self.record['id']} · type /help for commands or @image.png to attach images",
            f"Input     {input_hint}",
        ]
        if self.console is not None and self.panel_cls is not None:
            if self.banner:
                self.console.print(f"[bold]{APP_NAME}[/bold]  [dim]{TAGLINE}[/dim]", highlight=False)
            self.console.print(self.panel_cls("\n".join(lines), title=APP_NAME, border_style="cyan"))
        else:
            print("-" * 64, file=sys.stderr)
            if self.banner:
                print(f"{APP_NAME} - {TAGLINE}", file=sys.stderr)
                print("-" * 64, file=sys.stderr)
            for line in lines:
                print(line, file=sys.stderr)
            print("-" * 64, file=sys.stderr, flush=True)

    def _sampling_params(self) -> tuple[float, int, float]:
        def_temp, def_k, def_p = self.profile.default_sampling()
        return (
            float(self.temperature) if self.temperature is not None else def_temp,
            int(self.top_k) if self.top_k is not None else def_k,
            float(self.top_p) if self.top_p is not None else def_p,
        )

    def _clear_progress_line(self, state: dict[str, Any]) -> None:
        if state.get("vis_line_active"):
            sys.stderr.write("\r" + (" " * 78) + "\r")
            sys.stderr.flush()
            state["vis_line_active"] = False

    def _on_event(self, event: dict[str, Any], state: dict[str, Any], expected_grid: tuple[int, int] | None = None) -> None:
        kind = event.get("e")
        if kind == "metrics":
            self._clear_progress_line(state)
            timing = event.get("timing", {})
            self._status(f"gen {timing.get('gen_tps', 'N/A')} t/s · {timing.get('output_tokens', 0)} tokens")
            return
        if kind == "v":
            ids = event.get("ids", [])
            vis_row = self.profile.vision.vis_row_id
            for tid in ids:
                if tid == vis_row:
                    state["vis_rows"] += 1
                else:
                    state["vis_codes"] += 1
            if self.stream:
                elapsed = max(1e-3, time.monotonic() - state["t0"])
                total_toks = state["vis_codes"] + state["vis_rows"] + len(state["text_ids"])
                rate = total_toks / elapsed
                if expected_grid is not None:
                    gw, gh = expected_grid
                    target = gw * gh
                    eta = max(0.0, (target - state["vis_codes"]) / max(rate, 0.1))
                    msg = f"  Rendering {gw * 16}x{gh * 16} [row {state['vis_rows']}/{gh} · {state['vis_codes']}/{target} vis · {rate:.1f} t/s · ETA {eta:.0f}s]"
                else:
                    msg = f"  Rendering image [row {state['vis_rows']} · {state['vis_codes']} vis · {rate:.1f} t/s]"
                sys.stderr.write("\r" + msg.ljust(78))
                sys.stderr.flush()
                state["vis_line_active"] = True
            return
        if kind != "t":
            return

        text = str(event.get("s", ""))
        tid = int(event.get("id", -1))
        state["text_ids"].append(tid)
        if tid in self.profile.stop_tokens:
            return
        if self.profile.vision.enabled and tid in (self.profile.vision.img_start_id, self.profile.vision.img_end_id):
            if tid == self.profile.vision.img_end_id:
                self._clear_progress_line(state)
            return

        state["text_chunks"].append(text)
        if not self.stream:
            return
        self._clear_progress_line(state)
        visible = THINK_TAG_RE.sub("", text)
        if visible:
            sys.stdout.write(visible)
            sys.stdout.flush()

    def _save_images(
        self,
        token_stream: list[int],
        expected_size: tuple[int, int] | None,
        output_path: Path | None,
        *,
        raw_text: str = "",
    ) -> None:
        header_size: tuple[int, int] | None = None
        match = re.search(r"height\s*=\s*(\d+)\s+width\s*=\s*(\d+)", raw_text)
        if match is not None:
            header_size = (int(match.group(2)), int(match.group(1)))
        blocks = extract_image_blocks(
            token_stream,
            self.profile.vision,
            expected_size=expected_size,
            header_size=header_size,
            repair=not self.strict_image_grid,
        )
        if not blocks:
            return
        vt = self._vision_tokenizer()
        for idx, block in enumerate(blocks):
            if block.repaired:
                self._status(f"image grid repaired: {block.repair_note}")
            img = vt.decode_codes(block.codes, block.height, block.width)
            if output_path is not None:
                dest = output_path if idx == 0 else output_path.with_stem(f"{output_path.stem}_{idx}")
            else:
                self.output_dir.mkdir(parents=True, exist_ok=True)
                stamp = time.strftime("%Y%m%d_%H%M%S")
                suffix = f"_{idx}" if idx > 0 else ""
                dest = self.output_dir / f"img_{stamp}{suffix}.png"
            dest.parent.mkdir(parents=True, exist_ok=True)
            img.save(dest)
            self.last_image = img
            self.last_image_path = dest
            print(f"[saved {block.width}x{block.height} image: {_file_link(dest)}]", file=sys.stderr, flush=True)

    def attach_image(self, path_str: str) -> EncodedImage:
        path = Path(path_str).expanduser().resolve()
        vt = self._vision_tokenizer()
        self._status(f"encoding {path.name} with L24SQ-ViT...")
        encoded = vt.encode_image(path)
        self.pending_images.append(encoded)
        self._status(f"attached {path.name} ({encoded.width}x{encoded.height}, {len(encoded.codes)} vis tokens)")
        return encoded

    def send(self, user_text: str, *, images: list[Path] | None = None, output_path: Path | None = None) -> tuple[Completion, dict[str, Any]]:
        cleaned, inline_paths = _extract_inline_images(user_text)
        for p in [*(images or []), *inline_paths]:
            self.attach_image(str(p))

        if self.pending_images:
            parts: list[dict[str, Any]] = [img.to_message_part() for img in self.pending_images]
            if cleaned:
                parts.append({"type": "text", "text": cleaned})
            self.messages.append({"role": "user", "content": parts})
            self.pending_images.clear()
        else:
            self.messages.append({"role": "user", "content": user_text})

        state: dict[str, Any] = {
            "t0": time.monotonic(),
            "text_chunks": [],
            "text_ids": [],
            "vis_codes": 0,
            "vis_rows": 0,
            "vis_line_active": False,
        }
        temp, top_k, top_p = self._sampling_params()
        done, tokens = self.client.generate(
            self.native_session_id,
            messages=self.messages,
            enable_thinking=self.profile.thinking,
            context_tokens=self.context_limit,
            max_new_tokens=self.max_new_tokens,
            temperature=temp,
            top_k=top_k,
            top_p=top_p,
            min_p=self.min_p,
            metrics_interval_ms=self.metrics_interval_ms,
            on_event=lambda ev: self._on_event(ev, state),
        )
        self._clear_progress_line(state)
        if self.stream and state["text_chunks"]:
            sys.stdout.write("\n")
            sys.stdout.flush()

        completion = self.profile.decode_completion_text("".join(state["text_chunks"]))
        if not self.stream:
            if completion.reasoning:
                print(f"[thinking]\n{completion.reasoning}\n")
            if completion.answer:
                print(completion.answer)

        if self.profile.vision.enabled and self.profile.vision.img_start_id in tokens:
            try:
                self._save_images(tokens, None, output_path, raw_text="".join(state["text_chunks"]))
            except VisionError as error:
                hint = ""
                if any(marker in str(error) for marker in ("jagged", "incomplete image block", "does not match expected")):
                    hint = "; the visual grid could not be repaired - use `gen --size WxH` to prefill a valid grid"
                self._status(f"image decode skipped: {error}{hint}")

        self.last_reasoning = completion.reasoning
        self.messages.append({"role": "assistant", "content": completion.answer or completion.reasoning})
        self._save_session()
        self._status(format_summary_bar(done, self.context_limit, bool(done.get("reused"))))
        return completion, done

    def generate_image(
        self,
        prompt: str,
        *,
        width: int,
        height: int,
        output_path: Path | None = None,
    ) -> Path | None:
        if not self.profile.vision.enabled:
            raise VisionError("this model does not support visual token generation")
        w, h = width, height
        if f"{w}x{h}" not in RECOMMENDED_IMAGE_SIZES:
            self._status(
                f"warning: {w}x{h} is outside the validated resolution set "
                f"({', '.join(RECOMMENDED_IMAGE_SIZES)}); the visual grid may not close"
            )
        budget = image_generation_budget(w, h)
        # Decode KV state grows with the generated grid; very large images can
        # exhaust the device heap while the KV ring doubles, which surfaces as
        # "Vulkan Attention execution failed" mid-generation. A smaller Expert
        # GPU cache keeps enough device memory for the long-context KV.
        grid_tokens = image_generation_budget(w, h, margin=0)
        if grid_tokens > _LARGE_IMAGE_TOKENS and not (self.settings or {}).get("gpu_cache_mb"):
            self._status(
                f"warning: {w}x{h} needs ~{grid_tokens} decode tokens; pass "
                f"--gpu-cache-mb {_SUGGESTED_GPU_CACHE_MB} if generation fails with a Vulkan attention error"
            )
        sys_msg = {"role": "system", "content": NEMOTRON_IMAGE_SYSTEM_PROMPT}
        user_msg = {"role": "user", "content": f"Generate a {w}x{h} image.\n\n{prompt}"}
        prefix = f"<|img_start|>height={h} width={w}<|vis_row|>"
        grid = (w // 16, h // 16)

        state: dict[str, Any] = {
            "t0": time.monotonic(),
            "text_chunks": [],
            "text_ids": [],
            "vis_codes": 0,
            "vis_rows": 1,
            "vis_line_active": False,
        }
        temp, top_k, top_p = self._sampling_params()
        done, tokens = self.client.generate(
            self.native_session_id,
            messages=[sys_msg, user_msg],
            assistant_prefix=prefix,
            enable_thinking=False,
            context_tokens=self.context_limit,
            max_new_tokens=self.max_new_tokens or budget,
            temperature=temp,
            top_k=top_k,
            top_p=top_p,
            min_p=self.min_p,
            extra_stop_tokens=["<|img_end|>"],
            metrics_interval_ms=self.metrics_interval_ms,
            on_event=lambda ev: self._on_event(ev, state, expected_grid=grid),
        )
        self._clear_progress_line(state)
        full_tokens = [self.profile.vision.img_start_id, self.profile.vision.vis_row_id, *tokens]
        try:
            self._save_images(full_tokens, (w, h), output_path)
        except VisionError as error:
            raise VisionError(
                f"{error} (requested {w}x{h}; validated sizes: {', '.join(RECOMMENDED_IMAGE_SIZES)})"
            ) from error
        self._status(format_summary_bar(done, self.context_limit, bool(done.get("reused"))))
        return self.last_image_path

    def _open_last_image(self) -> None:
        if self.last_image_path is None or not self.last_image_path.is_file():
            self._status("no generated image in this session yet")
            return
        if sys.platform.startswith("win"):
            os.startfile(str(self.last_image_path))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(self.last_image_path)])
        else:
            subprocess.Popen(["xdg-open", str(self.last_image_path)])
        self._status(f"opened {self.last_image_path}")

    def handle_command(self, line: str) -> bool:
        try:
            parts = shlex.split(line)
        except ValueError as error:
            self._status(str(error))
            return True
        if not parts:
            return True
        cmd = parts[0].lower()
        rest = line[len(parts[0]) :].strip()

        if cmd in {"/quit", "/exit", "/q"}:
            return False
        if cmd == "/help":
            print(
                "Commands:\n"
                "  /gen [WxH] <prompt>   Generate an image via L24SQ-ViT (e.g. /gen 1024x1024 A fox)\n"
                "  /img <path>           Attach an input image for next prompt (/img clear to drop)\n"
                f"  /size WxH             Set default image size (presets: {', '.join(RECOMMENDED_IMAGE_SIZES)})\n"
                "  /think on|off         Toggle <think> reasoning channel\n"
                "  /open                 Open the last generated image\n"
                "  /save <path>          Save the last generated image to a custom path\n"
                "  /stats                Show detailed worker/process/GPU metrics\n"
                "  /context              Show message and context-token usage\n"
                "  /reasoning            Print reasoning from last turn\n"
                "  /reset /compact /new /sessions /clear /quit"
            )
        elif cmd == "/gen":
            if not rest:
                self._status("usage: /gen [WxH] <prompt>")
                return True
            first = parts[1] if len(parts) > 1 else ""
            size_override: tuple[int, int] | None = None
            prompt = rest
            if re.fullmatch(r"\d+[xX×]\d+", first):
                size_override = parse_image_size(first)
                prompt = rest[len(first) :].strip()
            if not prompt:
                self._status("usage: /gen [WxH] <prompt>")
                return True
            w, h = size_override or self.default_size
            self.generate_image(prompt, width=w, height=h)
        elif cmd == "/img":
            if len(parts) < 2:
                self._status(f"{len(self.pending_images)} image(s) attached; use /img <path> or /img clear")
            elif parts[1].lower() == "clear":
                self.pending_images.clear()
                self._status("cleared attached images")
            else:
                self.attach_image(rest.strip("\"'"))
        elif cmd == "/size":
            if len(parts) < 2:
                self._status(f"current size {self.default_size[0]}x{self.default_size[1]} (recommended: {', '.join(RECOMMENDED_IMAGE_SIZES)})")
            else:
                self.default_size = parse_image_size(parts[1])
                self._status(f"default image size set to {self.default_size[0]}x{self.default_size[1]}")
        elif cmd == "/think":
            mode = parts[1].lower() if len(parts) > 1 else ""
            if mode in {"on", "true", "1"}:
                self.profile.thinking = True
            elif mode in {"off", "false", "0"}:
                self.profile.thinking = False
            else:
                self.profile.thinking = not self.profile.thinking
            self._status(f"thinking={'on' if self.profile.thinking else 'off'}")
        elif cmd == "/open":
            self._open_last_image()
        elif cmd == "/save":
            if self.last_image is None:
                self._status("no generated image in memory")
            elif len(parts) < 2:
                self._status("usage: /save <output.png>")
            else:
                dest = Path(rest.strip("\"'")).expanduser().resolve()
                dest.parent.mkdir(parents=True, exist_ok=True)
                self.last_image.save(dest)
                self.last_image_path = dest
                print(f"[saved: {_file_link(dest)}]", file=sys.stderr, flush=True)
        elif cmd == "/stats":
            print(json.dumps(self.client.stats(self.native_session_id), ensure_ascii=False, indent=2))
        elif cmd == "/reasoning":
            print(self.last_reasoning or "(no reasoning in last response)")
        elif cmd == "/reset":
            self.client.reset(self.native_session_id)
            self.messages = [m for m in self.messages if m.get("role") == "system"]
            self.pending_images.clear()
            self._save_session()
            self._status("session reset")
        elif cmd == "/compact":
            ev = self.client.compact(self.native_session_id, messages=self.messages, enable_thinking=self.profile.thinking, context_tokens=self.context_limit)
            self._status(f"compacted ({ev.get('seq', 0)} context tokens)")
        elif cmd == "/new":
            self._save_session()
            self.native_session_id = f"main-{int(time.time() * 1000)}"
            self.client.create_session(self.native_session_id, seed=self.seed, prefill_chunk_size=self.prefill_chunk_size)
            self.messages = [m for m in self.messages if m.get("role") == "system"][:1]
            self.record = self._new_record("New conversation")
            self._status(f"started session {self.record['id']}")
        elif cmd == "/sessions":
            for line in self.store.summary_lines():
                print(line)
        elif cmd == "/clear":
            os.system("cls" if os.name == "nt" else "clear")
        elif cmd == "/context":
            st = self.client.stats(self.native_session_id, messages=self.messages or None, enable_thinking=self.profile.thinking)
            self._status(f"messages={len(self.messages)} seq={st.get('seq', 0)} limit={self.context_limit or 'auto'}")
        else:
            self._status(f"unknown command: {cmd}; type /help")
        return True

    def run_repl(self) -> int:
        self.show_banner()
        prompt_cls, completer_cls, history_cls = _optional_prompt_toolkit()
        session = None
        if sys.stdin.isatty() and prompt_cls is not None:
            commands = [
                "/gen", "/img", "/size", "/think", "/open", "/save",
                "/stats", "/reasoning", "/context", "/compact", "/reset",
                "/new", "/sessions", "/clear", "/help", "/quit",
            ]
            history_path = self.store.root / "history.txt"
            history_path.parent.mkdir(parents=True, exist_ok=True)
            session = prompt_cls(
                history=history_cls(str(history_path)),
                completer=completer_cls(commands, ignore_case=True, sentence=True),
                multiline=True,
                key_bindings=_input_key_bindings(),
            )
        elif sys.stdin.isatty():
            self._status(
                "prompt-toolkit is not installed; falling back to single-line input "
                "(install with: pip install -e .[tui])"
            )

        while True:
            try:
                if session is not None:
                    line = session.prompt("you> ")
                elif sys.stdin.isatty():
                    line = input("you> ")
                else:
                    line = sys.stdin.readline()
                    if not line:
                        break
                    line = line.rstrip("\r\n")
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if not line.strip():
                continue
            if line.startswith("/"):
                try:
                    if not self.handle_command(line):
                        break
                except (AdapterError, WorkerError, VisionError, ValueError, OSError) as error:
                    self._status(f"error: {error}")
                continue
            try:
                self.send(line)
            except (AdapterError, WorkerError, VisionError, ValueError, OSError) as error:
                self._status(f"error: {error}")
        self._save_session()
        return 0
