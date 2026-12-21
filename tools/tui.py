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
from tools.multimodal import (
    bmp_to_png,
    build_audio_part,
    build_image_part,
    build_video_part,
    cleanup_paths,
)
from tools.vision_l24sq import (
    DEFAULT_IMAGE_SIZE,
    NEMOTRON_IMAGE_SYSTEM_PROMPT,
    RECOMMENDED_IMAGE_SIZES,
    VisionError,
    extract_image_blocks,
    image_generation_budget,
    image_grid,
    parse_image_size,
    parse_size_header,
)
from tools.worker_client import (
    GEMMA4_CLOSE,
    GEMMA4_OPEN,
    THINK_CLOSE,
    THINK_OPEN,
    AdapterError,
    Completion,
    ModelProfile,
    SessionStore,
    WorkerClient,
    WorkerError,
)

_LARGE_IMAGE_TOKENS = 8192
_SUGGESTED_GPU_CACHE_MB = 2000
_COMMANDS = (
    "/gen", "/image", "/video", "/audio", "/size", "/think", "/open", "/save", "/stats",
    "/reasoning", "/context", "/compact", "/reset", "/new", "/sessions", "/clear", "/help", "/quit",
)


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
    """Buffer pasted multi-line drafts so only a manual Enter submits them.

    Enter always submits the whole draft; Ctrl+J (and Alt+Enter where the
    terminal forwards it) inserts a newline; Ctrl+D submits a non-empty draft
    and exits on an empty one.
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
        if event.current_buffer.text:
            event.current_buffer.validate_and_handle()
        else:
            event.app.exit(exception=EOFError)

    return bindings


def _format_bytes_gb(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "N/A"
    if 0 < value < 10_000_000:
        return f"{float(value) / 1_000_000.0:.1f} MB"
    return f"{float(value) / 1_000_000_000.0:.2f} GB"


def _format_duration_ms(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "N/A"
    return f"{float(value) / 1000.0:.2f} s" if value >= 1000.0 else f"{float(value):.0f} ms"


def _file_link(path: Path) -> str:
    """Clickable file:// hyperlink on terminals; plain path otherwise."""
    resolved = path.expanduser().resolve()
    return f"\x1b]8;;{resolved.as_uri()}\x1b\\{resolved}\x1b]8;;\x1b\\" if sys.stderr.isatty() else str(resolved)


def format_summary_bar(done: dict[str, Any], context_limit: int | None, reused: bool) -> str:
    timing = done.get("timing") if isinstance(done.get("timing"), dict) else {}
    cache = done.get("cache") if isinstance(done.get("cache"), dict) else {}
    parts: list[str] = []
    for key, label in (("prompt_tps", "Prompt"), ("gen_tps", "Gen")):
        if isinstance(timing.get(key), (int, float)):
            parts.append(f"{label} {float(timing[key]):.1f} t/s")
    if isinstance(timing.get("ttft_ms"), (int, float)):
        parts.append(f"TTFT {_format_duration_ms(timing['ttft_ms'])}")
    if isinstance(done.get("seq"), int):
        parts.append(f"Ctx {done['seq']:,}/{f'{context_limit:,}' if context_limit else 'auto'}")
    if isinstance(cache.get("hit_rate"), (int, float)):
        parts.append(f"Cache {float(cache['hit_rate']) * 100:.0f}%")
    speculative = done.get("speculative") if isinstance(done.get("speculative"), dict) else {}
    draft_tokens = speculative.get("draft_tokens")
    accepted_tokens = speculative.get("accepted_tokens")
    if isinstance(draft_tokens, int) and draft_tokens > 0 and isinstance(accepted_tokens, int):
        parts.append(f"Spec {accepted_tokens}/{draft_tokens} ({accepted_tokens * 100 // draft_tokens}%)")
    if reused:
        parts.append("Prefix reused")
    return " · ".join(parts) if parts else "Done"


def _extract_inline_images(prompt: str) -> tuple[str, list[Path]]:
    """Extract @path/to/image.png or @"path with spaces" references from user prompt."""
    found: list[Path] = []

    def replace(match: re.Match[str]) -> str:
        candidate = Path(match.group(1) or match.group(2) or match.group(3)).expanduser()
        if candidate.is_file():
            found.append(candidate.resolve())
            return ""
        return match.group(0)

    cleaned = re.sub(r"\s{2,}", " ", re.sub(r'@(?:"([^"]+)"|\'([^\']+)\'|([^\s]+))', replace, prompt)).strip()
    return cleaned, found


class ConversationApp:
    """Unified controller for one-shot runs, image generation, and interactive chat."""

    def __init__(
        self, *, profile: ModelProfile, client: WorkerClient, store: SessionStore,
        settings: dict[str, Any], stream: bool = True, max_new_tokens: int = 0,
        temperature: float | None = None, top_k: int | None = None, top_p: float | None = None,
        min_p: float = 0.0, seed: int = 0, prefill_chunk_size: int = 0, context_tokens: int = 0,
        metrics_interval_ms: int = 0, default_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
        system_prompt: str = "", record: dict[str, Any] | None = None,
        ephemeral: bool = False, title: str = "", strict_image_grid: bool = False,
        enable_speculative: bool | None = None,
    ) -> None:
        self.profile, self.client, self.store, self.settings = profile, client, store, settings
        self.output_dir = (Path.cwd() / "outputs").resolve()
        self.media_tmp_dir = self.output_dir / ".media_tmp"
        self.stream, self.max_new_tokens = stream, max_new_tokens
        self.temperature, self.top_k, self.top_p, self.min_p = temperature, top_k, top_p, min_p
        self.seed, self.prefill_chunk_size, self.context_tokens = seed, prefill_chunk_size, context_tokens
        self.enable_speculative = enable_speculative
        self.metrics_interval_ms = metrics_interval_ms
        self.default_size, self.ephemeral = default_size, ephemeral
        self.strict_image_grid = strict_image_grid

        console_cls, panel_cls = _optional_rich()
        self.console = console_cls(stderr=True) if console_cls else None
        self.panel_cls = panel_cls
        self.native_session_id = "main"
        self.messages: list[dict[str, Any]] = []
        self.pending_parts: list[dict[str, Any]] = []
        self._pending_temps: list[Path] = []
        self._session_temps: list[Path] = []
        self.last_reasoning = ""
        self.last_image: Any = None
        self.last_image_path: Path | None = None

        self.record = record or self._new_record(title or "New conversation")
        if record:
            self.messages = [
                msg for msg in record.get("messages", []) if isinstance(msg, dict) and "role" in msg and "content" in msg
            ]
        if system_prompt and not any(msg.get("role") == "system" for msg in self.messages):
            self.messages.insert(0, {"role": "system", "content": system_prompt})

        self.client.create_session(self.native_session_id, seed=self.seed, prefill_chunk_size=self.prefill_chunk_size)
        if record and self.messages:
            if any(isinstance(m.get("content"), list) for m in self.messages):
                self._status("resumed session contains multimodal history; the next prompt rebuilds context")
            else:
                try:
                    replay = self.client.compact(
                        self.native_session_id, messages=self.messages,
                        **self._reasoning_args(context_tokens=self.context_limit),
                    )
                    self._status(f"resumed {record.get('id')} ({len(self.messages)} msgs, {replay.get('seq', 0)} tokens)")
                except (WorkerError, AdapterError) as error:
                    self._status(f"session replay skipped: {error}")

    @property
    def context_limit(self) -> int | None:
        return self.context_tokens if self.context_tokens > 0 else self.profile.context_limit

    def _new_record(self, title: str) -> dict[str, Any]:
        return {
            "id": self.store.new_id(), "title": title, "model_type": self.profile.model_type,
            "model_fingerprint": self.profile.model_fingerprint, "messages": self.messages,
        }

    def close(self) -> None:
        cleanup_paths(self._pending_temps)
        cleanup_paths(self._session_temps)
        self._pending_temps.clear()
        self._session_temps.clear()
        self.pending_parts.clear()

    def _status(self, message: str) -> None:
        if self.console is not None:
            self.console.print(f"[dim]{message}[/dim]")
        else:
            print(f"[{message}]", file=sys.stderr, flush=True)

    def _reasoning_args(self, **overrides: Any) -> dict[str, Any]:
        """Worker request fields derived from the Qwen4 thinking profile."""
        values: dict[str, Any] = {"enable_thinking": self.profile.thinking,
                                  "reasoning_effort": self.profile.reasoning_effort,
                                  "preserve_thinking": self.profile.preserve_thinking}
        values.update(overrides)
        return values

    def _save_session(self) -> None:
        if self.ephemeral:
            return
        self.record["messages"] = self.messages
        for msg in self.messages:
            if msg.get("role") == "user":
                content = msg.get("content")
                text = content if isinstance(content, str) else " ".join(
                    part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text"
                )
                if text.strip() and self.record.get("title") == "New conversation":
                    self.record["title"] = text.strip().splitlines()[0][:60]
                break
        self.store.save(self.record)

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
            vis_row = self.profile.vision.vis_row_id
            for token_id in event.get("ids", []):
                state["vis_rows" if token_id == vis_row else "vis_codes"] += 1
            if self.stream:
                elapsed = max(1e-3, time.monotonic() - state["t0"])
                total = state["vis_codes"] + state["vis_rows"] + len(state["text_ids"])
                rate = total / elapsed
                if expected_grid is not None:
                    gw, gh = expected_grid
                    eta = max(0.0, (gw * gh - state["vis_codes"]) / max(rate, 0.1))
                    message = (f"  Rendering {gw * 16}x{gh * 16} [row {state['vis_rows']}/{gh} · "
                               f"{state['vis_codes']}/{gw * gh} vis · {rate:.1f} t/s · ETA {eta:.0f}s]")
                else:
                    message = f"  Rendering image [row {state['vis_rows']} · {state['vis_codes']} vis · {rate:.1f} t/s]"
                sys.stderr.write("\r" + message.ljust(78))
                sys.stderr.flush()
                state["vis_line_active"] = True
            return
        if kind != "t":
            return
        text, token_id = str(event.get("s", "")), int(event.get("id", -1))
        state["text_ids"].append(token_id)
        vision = self.profile.vision
        if vision.enabled and token_id in (vision.img_start_id, vision.img_end_id):
            if token_id == vision.img_end_id:
                self._clear_progress_line(state)
            return
        name = self.profile.name
        token_is_stop = event.get("stop") is True or token_id in self.profile.stop_tokens
        if name == "gemma4" and token_is_stop:
            return
        if name == "deepseek-v4" and token_id == 1:
            marker = "\uff5cend\u2581of\u2581sentence\uff5c"
            if text.endswith(marker):
                text = text[: -len(marker)]
            if not text:
                return
        if token_is_stop and name != "gpt-oss" and not name.startswith("qwen"):
            return
        state["text_chunks"].append(text)
        if not self.stream:
            return
        self._clear_progress_line(state)
        if name.startswith("qwen") and token_is_stop:
            state["ended_with_stop_token"] = True
        if name == "gpt-oss":
            self._stream_harmony(token_id, text, state)
            return
        stream_text = self._stream_gemma4(text, state) if name == "gemma4" else text
        if stream_text:
            self._stream_thinking(stream_text, state)

    @staticmethod
    def _marker_suffix(text: str, marker: str) -> str:
        """Longest tail that could still grow into the marker at a chunk boundary."""
        for length in range(min(len(marker) - 1, len(text)), 0, -1):
            if text.endswith(marker[:length]):
                return text[-length:]
        return ""

    def _stream_channel(self, kind: str, chunk: str, state: dict[str, Any]) -> None:
        if kind == "reasoning":
            if not self.profile.thinking:
                return
            if not state.get("reasoning_started"):
                chunk = chunk.lstrip("\n")
                if not chunk:
                    return
                state["reasoning_started"] = True
                sys.stdout.write("\n[reasoning]\n")
        else:
            if state.get("reasoning_started") and not state.get("answer_started"):
                chunk = chunk.lstrip("\n")
                if not chunk:
                    return
                state["answer_started"] = True
                sys.stdout.write("\n[answer]\n")
            else:
                state["answer_started"] = True
        sys.stdout.write(chunk)
        sys.stdout.flush()

    def _stream_thinking(self, text: str, state: dict[str, Any]) -> None:
        markers = ((THINK_OPEN, True), (THINK_CLOSE, False))
        buffer = state.get("think_carry", "") + text
        reasoning = state.get("think_reasoning", self.profile.thinking and self.profile.name != "gemma4")
        segments: list[tuple[bool, str]] = []
        while True:
            match = None
            for marker, next_reasoning in markers:
                index = buffer.find(marker)
                if index >= 0 and (match is None or index < match[0]
                                   or (index == match[0] and len(marker) > len(match[1]))):
                    match = (index, marker, next_reasoning)
            if match is None:
                break
            index, marker, next_reasoning = match
            if index:
                segments.append((reasoning, buffer[:index]))
            reasoning = next_reasoning
            buffer = buffer[index + len(marker) :]
            if buffer.startswith("\n"):
                buffer = buffer[1:]
        carry = 0
        for marker, _ in markers:
            carry = max(carry, len(self._marker_suffix(buffer, marker)))
        if carry < len(buffer):
            segments.append((reasoning, buffer[: len(buffer) - carry]))
        state["think_carry"] = buffer[len(buffer) - carry :]
        state["think_reasoning"] = reasoning
        for in_reasoning, chunk in segments:
            self._stream_channel("reasoning" if in_reasoning else "answer", chunk, state)

    def _stream_gemma4(self, text: str, state: dict[str, Any]) -> str:
        gemma = state.setdefault("gemma4_state", {"buffer": "", "in_thought": False, "opened": False})
        gemma["buffer"] += text
        output: list[str] = []
        while True:
            buffer = gemma["buffer"]
            if gemma["in_thought"]:
                index = buffer.find(GEMMA4_CLOSE)
                if index < 0:
                    keep = self._marker_suffix(buffer, GEMMA4_CLOSE)
                    if self.profile.thinking:
                        output.append(buffer[: len(buffer) - len(keep)] if keep else buffer)
                    gemma["buffer"] = keep
                    break
                if self.profile.thinking:
                    output.append(buffer[:index])
                    output.append(THINK_CLOSE)
                gemma["buffer"] = buffer[index + len(GEMMA4_CLOSE) :]
                gemma["in_thought"] = False
                continue
            if gemma["opened"]:
                output.append(buffer)
                gemma["buffer"] = ""
                break
            index = buffer.find(GEMMA4_OPEN)
            if index < 0:
                keep = self._marker_suffix(buffer, GEMMA4_OPEN)
                output.append(buffer[: len(buffer) - len(keep)] if keep else buffer)
                gemma["buffer"] = keep
                break
            output.append(buffer[:index])
            rest = buffer[index + len(GEMMA4_OPEN) :]
            if "\n" not in rest:
                gemma["buffer"] = GEMMA4_OPEN + rest
                break
            channel, gemma["buffer"] = rest.split("\n", 1)
            if channel == "thought":
                if self.profile.thinking:
                    output.append(THINK_OPEN)
                gemma["in_thought"] = True
                gemma["opened"] = True
            else:
                output.append(GEMMA4_OPEN + channel + "\n")
        return "".join(output)

    def _stream_harmony(self, token_id: int, text: str, state: dict[str, Any]) -> None:
        harmony = state.setdefault(
            "harmony_state",
            {
                "body": False,
                "channel": "answer",
                "expect_channel": False,
                "channel_text": [],
                "reasoning_parts": [],
                "answer_parts": [],
                "reasoning_started": False,
                "answer_started": False,
            },
        )
        special = {
            200006: ("start", "<|start|>"),
            200007: ("end", "<|end|>"),
            200008: ("message", "<|message|>"),
            200005: ("channel", "<|channel|>"),
            200002: ("return", "<|return|>"),
            200012: ("call", "<|call|>"),
        }.get(token_id)
        kind, framing_text = special if special is not None else (None, "")
        body_text = text[: -len(framing_text)] if framing_text and text.endswith(framing_text) else text
        if harmony["body"] and kind is None:
            harmony["reasoning_parts" if harmony["channel"] == "reasoning" else "answer_parts"].append(text)
            self._stream_channel(harmony["channel"], text, harmony)
            return
        if harmony["body"] and kind is not None:
            if body_text:
                harmony["reasoning_parts" if harmony["channel"] == "reasoning" else "answer_parts"].append(body_text)
                self._stream_channel(harmony["channel"], body_text, harmony)
            harmony["body"] = False
        if kind == "start":
            harmony["channel"] = "answer"
            harmony["expect_channel"] = False
            harmony["channel_text"].clear()
        elif kind == "channel":
            harmony["expect_channel"] = True
            harmony["channel_text"].clear()
        elif kind == "message":
            channel = "".join(harmony["channel_text"]).strip()
            harmony["channel"] = "reasoning" if channel == "analysis" else "answer"
            harmony["channel_text"].clear()
            harmony["expect_channel"] = False
            harmony["body"] = True
        elif kind in {"end", "return", "call"}:
            harmony["body"] = False
            harmony["channel"] = "answer"
            harmony["expect_channel"] = False
            harmony["channel_text"].clear()
        elif harmony["expect_channel"]:
            harmony["channel_text"].append(text)

    def _decode_streamed(self, state: dict[str, Any]) -> Completion:
        name = self.profile.name
        if name == "gpt-oss":
            harmony = state.get("harmony_state") or {}
            return Completion(
                "".join(harmony.get("reasoning_parts", [])).strip(),
                "".join(harmony.get("answer_parts", [])).strip(),
            )
        text = "".join(state["text_chunks"])
        if name.startswith("qwen") and state.get("ended_with_stop_token"):
            text = text.rstrip().rstrip("\ufffd").rstrip()
        return self.profile.decode_completion_text(text)

    def _save_images(
        self,
        token_stream: list[int],
        expected_size: tuple[int, int] | None,
        output_path: Path | None,
        *,
        raw_text: str = "",
    ) -> None:
        blocks = extract_image_blocks(
            token_stream, self.profile.vision, expected_size=expected_size,
            header_size=parse_size_header(raw_text), repair=not self.strict_image_grid,
        )
        if not blocks:
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        for index, block in enumerate(blocks):
            if block.repaired:
                self._status(f"image grid repaired: {block.repair_note}")
            if output_path is not None:
                destination = output_path if index == 0 else output_path.with_stem(f"{output_path.stem}_{index}")
            else:
                suffix = f"_{index}" if index > 0 else ""
                destination = self.output_dir / f"img_{time.strftime('%Y%m%d_%H%M%S')}{suffix}.png"
            bmp_path = self.output_dir / f".decode_{time.time_ns()}_{index}.bmp"
            try:
                self.client.decode_image(block.codes, block.height, block.width, path=bmp_path)
                image = bmp_to_png(bmp_path, destination)
            finally:
                bmp_path.unlink(missing_ok=True)
            self.last_image, self.last_image_path = image, destination
            print(f"[saved {block.width}x{block.height} image: {_file_link(destination)}]", file=sys.stderr, flush=True)

    def _attach(self, kind: str, path_str: str) -> dict[str, Any]:
        mm = self.profile.multimodal
        if kind == "image":
            if not mm.supports_image_in and not (self.profile.vision.enabled and mm.vision_mode == "discrete"):
                raise VisionError("this model does not support multimodal image input")
            part, created = build_image_part(Path(path_str), self.media_tmp_dir)
        elif kind == "video":
            if not mm.supports_video_in:
                raise VisionError("this model does not support video input")
            part, created = build_video_part(Path(path_str), self.media_tmp_dir)
        elif kind == "audio":
            if not mm.supports_audio_in:
                raise VisionError("this model does not support audio input")
            part, created = build_audio_part(Path(path_str), self.media_tmp_dir)
        else:
            raise ValueError(f"unknown media kind: {kind}")
        self.pending_parts.append(part)
        self._pending_temps.extend(created)
        self._status(f"attached {kind} {Path(path_str).name}")
        return part

    def attach_image(self, path_str: str) -> dict[str, Any]:
        return self._attach("image", path_str)

    def attach_video(self, path_str: str) -> dict[str, Any]:
        return self._attach("video", path_str)

    def attach_audio(self, path_str: str) -> dict[str, Any]:
        return self._attach("audio", path_str)

    def send(
        self,
        user_text: str,
        *,
        images: list[Path] | None = None,
        videos: list[Path] | None = None,
        audios: list[Path] | None = None,
        output_path: Path | None = None,
    ) -> tuple[Completion, dict[str, Any]]:
        cleaned, inline_paths = _extract_inline_images(user_text)
        for path in [*(images or []), *inline_paths]:
            self.attach_image(str(path))
        for path in (videos or []):
            self.attach_video(str(path))
        for path in (audios or []):
            self.attach_audio(str(path))
        if self.pending_parts:
            text_part = [{"type": "text", "text": cleaned}] if cleaned else []
            parts = [*text_part, *self.pending_parts] if self.profile.multimodal.text_first else [*self.pending_parts, *text_part]
            self.messages.append({"role": "user", "content": parts})
            self.pending_parts.clear()
            self._session_temps.extend(self._pending_temps)
            self._pending_temps.clear()
        else:
            self.messages.append({"role": "user", "content": user_text})

        state: dict[str, Any] = {
            "t0": time.monotonic(), "text_chunks": [], "text_ids": [],
            "vis_codes": 0, "vis_rows": 0, "vis_line_active": False,
        }
        temperature, top_k, top_p = self._sampling_params()
        done, tokens = self.client.generate(
            self.native_session_id, messages=self.messages, **self._reasoning_args(context_tokens=self.context_limit),
            max_new_tokens=self.max_new_tokens,
            temperature=temperature, top_k=top_k, top_p=top_p, min_p=self.min_p,
            enable_speculative=self.enable_speculative,
            metrics_interval_ms=self.metrics_interval_ms, on_event=lambda event: self._on_event(event, state),
        )
        self._clear_progress_line(state)
        if self.stream and state["text_chunks"]:
            sys.stdout.write("\n")
            sys.stdout.flush()
        completion = self._decode_streamed(state)
        if not self.stream:
            show_reasoning = self.profile.thinking and bool(completion.reasoning)
            if show_reasoning:
                print("[reasoning]")
                print(completion.reasoning)
                print()
            if completion.answer:
                if show_reasoning:
                    print("[answer]")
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

    def generate_image(self, prompt: str, *, width: int, height: int, output_path: Path | None = None) -> Path | None:
        if not self.profile.vision.enabled:
            raise VisionError("this model does not support visual token generation")
        if f"{width}x{height}" not in RECOMMENDED_IMAGE_SIZES:
            self._status(
                f"warning: {width}x{height} is outside the validated resolution set "
                f"({', '.join(RECOMMENDED_IMAGE_SIZES)}); the visual grid may not close"
            )
        grid_h, grid_w = image_grid(width, height)
        grid_tokens = grid_h * grid_w
        if grid_tokens > _LARGE_IMAGE_TOKENS and not (self.settings or {}).get("gpu_cache_mb"):
            self._status(f"warning: {width}x{height} needs ~{grid_tokens} decode tokens; pass "
                         f"--gpu-cache-mb {_SUGGESTED_GPU_CACHE_MB} if generation fails with a Vulkan attention error")
        messages = [
            {"role": "system", "content": NEMOTRON_IMAGE_SYSTEM_PROMPT},
            {"role": "user", "content": f"Generate a {width}x{height} image.\n\n{prompt}"},
        ]
        prefix = f"<|img_start|>height={height} width={width}<|vis_row|>"
        state: dict[str, Any] = {
            "t0": time.monotonic(), "text_chunks": [], "text_ids": [],
            "vis_codes": 0, "vis_rows": 1, "vis_line_active": False,
        }
        temperature, top_k, top_p = self._sampling_params()
        done, tokens = self.client.generate(
            self.native_session_id, messages=messages, assistant_prefix=prefix, enable_thinking=False,
            context_tokens=self.context_limit,
            max_new_tokens=self.max_new_tokens or image_generation_budget(width, height),
            temperature=temperature, top_k=top_k, top_p=top_p, min_p=self.min_p,
            extra_stop_tokens=["<|img_end|>"], metrics_interval_ms=self.metrics_interval_ms,
            on_event=lambda event: self._on_event(event, state, expected_grid=(grid_w, grid_h)),
        )
        self._clear_progress_line(state)
        full_tokens = [self.profile.vision.img_start_id, self.profile.vision.vis_row_id, *tokens]
        try:
            self._save_images(full_tokens, (width, height), output_path)
        except VisionError as error:
            raise VisionError(
                f"{error} (requested {width}x{height}; validated sizes: {', '.join(RECOMMENDED_IMAGE_SIZES)})"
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

    def _help_text(self) -> str:
        return (
            "Commands:\n"
            "  /gen [WxH] <prompt>   Generate an image via L24SQ-ViT (e.g. /gen 1024x1024 A fox)\n"
            "  /image <path>           Attach an input image for next prompt (/image clear to drop)\n"
            "  /video <path>         Attach a GIF, frame folder, or video (/video clear to drop)\n"
            "  /audio <path>         Attach a WAV or audio clip (/audio clear to drop)\n"
            f"  /size WxH             Set default image size (presets: {', '.join(RECOMMENDED_IMAGE_SIZES)})\n"
            "  /think on|off         Toggle <think> reasoning channel\n"
            "  /open                 Open the last generated image\n"
            "  /save <path>          Save the last generated image to a custom path\n"
            "  /stats                Show detailed worker/process/GPU metrics\n"
            "  /context              Show message and context-token usage\n"
            "  /reasoning            Print reasoning from last turn\n"
            "  /reset /compact /new /sessions /clear /quit"
        )

    def _command_gen(self, parts: list[str], rest: str) -> None:
        if not rest:
            self._status("usage: /gen [WxH] <prompt>")
            return
        first = parts[1] if len(parts) > 1 else ""
        size_override = parse_image_size(first) if re.fullmatch(r"\d+[xX×]\d+", first) else None
        prompt = rest[len(first) :].strip() if size_override else rest
        if not prompt:
            self._status("usage: /gen [WxH] <prompt>")
            return
        width, height = size_override or self.default_size
        self.generate_image(prompt, width=width, height=height)

    def _command_attach(self, kind: str, parts: list[str], rest: str) -> None:
        if len(parts) < 2:
            count = sum(1 for item in self.pending_parts if item.get("type") == kind)
            self._status(f"{count} {kind} attachment(s) queued; use /{kind} <path> or /{kind} clear")
        elif parts[1].lower() == "clear":
            self.pending_parts = [item for item in self.pending_parts if item.get("type") != kind]
            self._status(f"cleared attached {kind} parts")
        else:
            self._attach(kind, rest.strip("\"'"))

    def _command_size(self, parts: list[str]) -> None:
        if len(parts) < 2:
            self._status(f"current size {self.default_size[0]}x{self.default_size[1]} "
                         f"(recommended: {', '.join(RECOMMENDED_IMAGE_SIZES)})")
        else:
            self.default_size = parse_image_size(parts[1])
            self._status(f"default image size set to {self.default_size[0]}x{self.default_size[1]}")

    def _command_think(self, parts: list[str]) -> None:
        mode = parts[1].lower() if len(parts) > 1 else ""
        if mode in {"on", "true", "1"}:
            self.profile.thinking = True
        elif mode in {"off", "false", "0"}:
            self.profile.thinking = False
        else:
            self.profile.thinking = not self.profile.thinking
        self._status(f"thinking={'on' if self.profile.thinking else 'off'}")

    def _command_save(self, parts: list[str], rest: str) -> None:
        if self.last_image is None:
            self._status("no generated image in memory")
        elif len(parts) < 2:
            self._status("usage: /save <output.png>")
        else:
            destination = Path(rest.strip("\"'")).expanduser().resolve()
            destination.parent.mkdir(parents=True, exist_ok=True)
            self.last_image.save(destination)
            self.last_image_path = destination
            print(f"[saved: {_file_link(destination)}]", file=sys.stderr, flush=True)

    def handle_command(self, line: str) -> bool:
        try:
            parts = shlex.split(line)
        except ValueError as error:
            self._status(str(error))
            return True
        if not parts:
            return True
        cmd, rest = parts[0].lower(), line[len(parts[0]) :].strip()
        if cmd in {"/quit", "/exit", "/q"}:
            return False
        if cmd == "/help":
            print(self._help_text())
        elif cmd == "/gen":
            self._command_gen(parts, rest)
        elif cmd in {"/image", "/video", "/audio"}:
            kind = {"/image": "image", "/video": "video", "/audio": "audio"}[cmd]
            self._command_attach(kind, parts, rest)
        elif cmd == "/size":
            self._command_size(parts)
        elif cmd == "/think":
            self._command_think(parts)
        elif cmd == "/open":
            self._open_last_image()
        elif cmd == "/save":
            self._command_save(parts, rest)
        elif cmd == "/stats":
            print(json.dumps(self.client.stats(self.native_session_id), ensure_ascii=False, indent=2))
        elif cmd == "/reasoning":
            print(self.last_reasoning or "(no reasoning in last response)")
        elif cmd == "/reset":
            self.client.reset(self.native_session_id)
            self.messages = [msg for msg in self.messages if msg.get("role") == "system"]
            self.close()
            self._save_session()
            self._status("session reset")
        elif cmd == "/compact":
            event = self.client.compact(self.native_session_id, messages=self.messages,
                                        **self._reasoning_args(context_tokens=self.context_limit))
            self._status(f"compacted ({event.get('seq', 0)} context tokens)")
        elif cmd == "/new":
            self._save_session()
            self.close()
            self.native_session_id = f"main-{int(time.time() * 1000)}"
            self.client.create_session(self.native_session_id, seed=self.seed, prefill_chunk_size=self.prefill_chunk_size)
            self.messages = [msg for msg in self.messages if msg.get("role") == "system"][:1]
            self.record = self._new_record("New conversation")
            self._status(f"started session {self.record['id']}")
        elif cmd == "/sessions":
            for summary in self.store.summary_lines():
                print(summary)
        elif cmd == "/clear":
            os.system("cls" if os.name == "nt" else "clear")
        elif cmd == "/context":
            stats = self.client.stats(self.native_session_id, messages=self.messages or None,
                                      **self._reasoning_args())
            self._status(f"messages={len(self.messages)} seq={stats.get('seq', 0)} limit={self.context_limit or 'auto'}")
        else:
            self._status(f"unknown command: {cmd}; type /help")
        return True

    def run_repl(self) -> int:
        prompt_cls, completer_cls, history_cls = _optional_prompt_toolkit()
        ready = self.client.ready
        resources = ready.get("resources", {})
        gpus = ready.get("hardware", {}).get("gpus", [])
        gpu_text = ", ".join(f"{gpu.get('name')} ({_format_bytes_gb(gpu.get('heap_budget_bytes'))})" for gpu in gpus) or "CPU only"
        input_hint = "Enter to send · Ctrl+J newline · Ctrl+D send/quit" if prompt_cls is not None else "Enter to send"
        lines = [
            f"Model     {self.profile.model.name} ({self.profile.model_type})",
            f"Backend   {resources.get('backend', 'auto')} · {resources.get('expert_memory', 'auto')} · {gpu_text}",
            f"Memory    RAM budget {_format_bytes_gb(resources.get('host_memory_bytes'))} · "
            f"Expert cache {_format_bytes_gb(resources.get('expert_cache_bytes'))}",
            f"Vision    {self.profile.vision_summary()} · default size {self.default_size[0]}x{self.default_size[1]}",
            f"Session   {self.record['id']} · type /help for commands or @image.png to attach images",
            f"Input     {input_hint}",
        ]
        if self.console is not None and self.panel_cls is not None:
            self.console.print(f"[bold]{APP_NAME}[/bold]  [dim]{TAGLINE}[/dim]", highlight=False)
            self.console.print(self.panel_cls("\n".join(lines), title=APP_NAME, border_style="cyan"))
        else:
            print("-" * 64, file=sys.stderr)
            print(f"{APP_NAME} - {TAGLINE}", file=sys.stderr)
            print("-" * 64, file=sys.stderr)
            for line in lines:
                print(line, file=sys.stderr)
            print("-" * 64, file=sys.stderr, flush=True)

        session = None
        if sys.stdin.isatty() and prompt_cls is not None:
            history_path = self.store.root / "history.txt"
            history_path.parent.mkdir(parents=True, exist_ok=True)
            session = prompt_cls(
                history=history_cls(str(history_path)),
                completer=completer_cls(_COMMANDS, ignore_case=True, sentence=True),
                multiline=True,
                key_bindings=_input_key_bindings(),
            )
        elif sys.stdin.isatty():
            self._status("prompt-toolkit is not installed; falling back to single-line input "
                         "(install with: pip install -e .[tui])")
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
            try:
                if line.startswith("/"):
                    if not self.handle_command(line):
                        break
                else:
                    self.send(line)
            except (AdapterError, WorkerError, VisionError, ValueError, OSError) as error:
                self._status(f"error: {error}")
        self._save_session()
        return 0
