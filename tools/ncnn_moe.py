#!/usr/bin/env python3
"""Unified CLI/TUI entry point for the ncnn-MoE-Runtime."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Iterator

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import APP_NAME, TAGLINE
from tools.tui import ConversationApp
from tools.vision_l24sq import DEFAULT_IMAGE_SIZE, VisionError, image_generation_budget, parse_image_size
from tools.worker_client import (
    RUNTIME_SETTINGS,
    AdapterError,
    ModelProfile,
    SessionStore,
    WorkerClient,
    WorkerError,
    find_worker,
    repo_root,
    resolve_model_path,
    runtime_args_from_settings,
    unaligned_safetensors_shards,
)

_DEFAULT_SIZE_SPEC = f"{DEFAULT_IMAGE_SIZE[0]}x{DEFAULT_IMAGE_SIZE[1]}"
REASONING_EFFORTS = ("xhigh", "high", "low", "off")


def configure_standard_streams() -> None:
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            encoding = stream.encoding if stream.isatty() or os.environ.get("PYTHONIOENCODING") else "utf-8"
            reconfigure(encoding=encoding, errors="strict" if stream is sys.stdin else "backslashreplace")


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("model_pos", nargs="?", help="Model directory or GGUF file")
    parser.add_argument("--model", dest="model_opt", help="Model directory or GGUF file")


def _add_reasoning_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--reasoning-effort", choices=REASONING_EFFORTS, help="Reasoning effort (Qwen4)")
    parser.add_argument("--no-preserve-thinking", action="store_true", help="Drop older turn reasoning history")


def _add_worker_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--worker", help="Path to ncnn_moe_worker executable")
    parser.add_argument("--config-dir", help="Override session/config directory")
    parser.add_argument("--backend", choices=("auto", "cpu", "hybrid"), default="auto")
    parser.add_argument("--device", help="Vulkan device index or comma-separated list (e.g. 0 or 0,1)")
    parser.add_argument("--memory-mb", type=int, help="Host memory budget in MiB")
    parser.add_argument("--expert-cache-mb", type=int, help="CPU expert cache size in MiB")
    parser.add_argument("--gpu-cache-mb", type=int, help="GPU expert cache size in MiB")
    parser.add_argument("--expert-host-layers", type=int,
                        help="Keep routed experts of the first N layers on the host CPU "
                             "(static host Expert placement; hybrid gated-residual models)")
    parser.add_argument("--expert-memory", choices=("auto", "eager", "on-demand"), default="auto")
    parser.add_argument("--io-threads", type=int, help="Expert async I/O worker threads")
    parser.add_argument("--expert-io-mode", choices=("auto", "mmap", "direct", "buffered"),
                        help="Expert weight read path: mmap page cache or explicit reads")
    parser.add_argument("--mmproj", help="Optional multimodal projector (.gguf file or safetensors directory)")
    parser.add_argument("--verbose", action="store_true", help="Show worker stderr logs")


def _add_gen_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-new-tokens", type=int, default=0, help="Max generated tokens (0 = auto)")
    parser.add_argument("--temperature", type=float, help="Sampling temperature")
    parser.add_argument("--top-k", type=int, help="Top-k sampling")
    parser.add_argument("--top-p", type=float, help="Top-p nucleus sampling")
    parser.add_argument("--min-p", type=float, default=0.0, help="Min-p threshold")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed")
    parser.add_argument("--context-tokens", type=int, default=0, help="Override context limit")
    parser.add_argument("--prefill-chunk-size", type=int, default=0, help="Prompt prefill chunk size")
    parser.add_argument("--metrics-interval-ms", type=int, default=0, help="Periodic metrics interval (0 = off)")
    parser.add_argument("--strict-image-grid", action="store_true", help="Reject jagged/mismatched visual grids instead of repairing them")
    stream_group = parser.add_mutually_exclusive_group()
    stream_group.add_argument("--stream", dest="stream", action="store_true")
    stream_group.add_argument("--no-stream", dest="stream", action="store_false")
    parser.set_defaults(stream=True)
    speculative_group = parser.add_mutually_exclusive_group()
    speculative_group.add_argument("--speculative", dest="enable_speculative", action="store_true", default=None,
                                   help="Enable MTP draft speculative decoding (default: runtime default)")
    speculative_group.add_argument("--no-speculative", dest="enable_speculative", action="store_false",
                                   help="Disable MTP draft speculative decoding")


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ncnn-moe",
        description="Unified CLI/TUI for ncnn-MoE-Runtime models and L24SQ vision.",
        epilog=f"\n{APP_NAME} - {TAGLINE}\n",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_p = subparsers.add_parser("run", help="Run a single text or multimodal prompt")
    _add_model_args(run_p)
    run_p.add_argument("prompt_pos", nargs="?", help="Prompt text")
    run_p.add_argument("--prompt", dest="prompt_opt", help="Prompt text")
    run_p.add_argument("--image", action="append", default=[], help="Input image path (repeatable)")
    run_p.add_argument("--video", action="append", default=[], help="Input video path (GIF/animated image, frame directory, or video container)")
    run_p.add_argument("--audio", action="append", default=[], help="Input WAV audio path (repeatable)")
    run_p.add_argument("-o", "--output", help="Output path if the response generates an image")
    run_p.add_argument("--system", default="", help="System prompt")
    run_p.add_argument("--no-thinking", action="store_true")
    _add_reasoning_args(run_p)
    _add_worker_args(run_p)
    _add_gen_args(run_p)

    gen_p = subparsers.add_parser("gen", help="Generate an image via Nemotron-Labs-Image + L24SQ-ViT")
    _add_model_args(gen_p)
    gen_p.add_argument("prompt_pos", nargs="?", help="Image prompt")
    gen_p.add_argument("--prompt", dest="prompt_opt", help="Image prompt")
    gen_p.add_argument("--size", default=_DEFAULT_SIZE_SPEC, help="Output WxH, multiple of 16 (default %(default)s)")
    gen_p.add_argument("-o", "--output", help="Output PNG path")
    _add_worker_args(gen_p)
    _add_gen_args(gen_p)

    chat_p = subparsers.add_parser("chat", help="Start interactive multimodal chat/TUI")
    _add_model_args(chat_p)
    chat_p.add_argument("--session", help="Session ID to resume")
    chat_p.add_argument("--title", default="", help="Title for a new session")
    chat_p.add_argument("--system", default="", help="System prompt")
    chat_p.add_argument("--size", default=_DEFAULT_SIZE_SPEC, help="Default /gen image resolution (default %(default)s)")
    chat_p.add_argument("--image", action="append", default=[], help="Initial image attachment (repeatable)")
    chat_p.add_argument("--video", action="append", default=[], help="Initial video attachment (repeatable)")
    chat_p.add_argument("--audio", action="append", default=[], help="Initial WAV audio attachment (repeatable)")
    chat_p.add_argument("--no-thinking", action="store_true")
    _add_reasoning_args(chat_p)
    chat_p.add_argument("--ephemeral", action="store_true")
    _add_worker_args(chat_p)
    _add_gen_args(chat_p)

    inspect_p = subparsers.add_parser("inspect", help="Inspect model, capabilities, and resource plan")
    _add_model_args(inspect_p)
    inspect_p.add_argument("--json", action="store_true", help="Emit raw ready JSON")
    _add_worker_args(inspect_p)

    sess_p = subparsers.add_parser("sessions", help="List, rename, or delete saved sessions")
    sess_p.add_argument("action", nargs="?", choices=("list", "delete", "rename"), default="list")
    sess_p.add_argument("session_id", nargs="?")
    sess_p.add_argument("title", nargs="?")
    sess_p.add_argument("--config-dir")

    return parser.parse_args(argv)


def _resolve_model(args: argparse.Namespace) -> Path:
    value = getattr(args, "model_opt", None) or getattr(args, "model_pos", None)
    if not value:
        raise ValueError("a model path is required (--model PATH or positional)")
    return resolve_model_path(value)


def _resolve_prompt(args: argparse.Namespace) -> str:
    value = getattr(args, "prompt_opt", None)
    if value is None:
        value = getattr(args, "prompt_pos", None)
    if value is None or not str(value).strip():
        raise ValueError("a prompt is required (--prompt TEXT or positional)")
    return str(value)


def _runtime_settings(args: argparse.Namespace) -> dict[str, Any]:
    return {key: getattr(args, key) for key in RUNTIME_SETTINGS if getattr(args, key, None) is not None}


def _warn_unaligned_model(model: Path) -> None:
    unaligned = unaligned_safetensors_shards(model)
    if not unaligned:
        return
    print(
        f"warning: {len(unaligned)} of the model's Safetensors shards start their payload at an "
        f"unaligned offset, so large float weights are copied to host memory instead of being "
        f"memory-mapped; run `python tools/align_safetensors.py {model}` when host memory is tight.",
        file=sys.stderr,
    )


@contextlib.contextmanager
def _open_client(args: argparse.Namespace) -> Iterator[tuple[Path, WorkerClient, dict[str, Any]]]:
    model = _resolve_model(args)
    _warn_unaligned_model(model)
    worker = find_worker(getattr(args, "worker", None), repo_root())
    settings = _runtime_settings(args)
    client = WorkerClient(
        worker, model, runtime_args_from_settings(settings), verbose=getattr(args, "verbose", False)
    )
    try:
        yield model, client, settings
    finally:
        client.close()


def _make_app(
    args: argparse.Namespace,
    model: Path,
    client: WorkerClient,
    settings: dict[str, Any],
    *,
    profile: ModelProfile | None = None,
    store: SessionStore | None = None,
    default_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    record: dict[str, Any] | None = None,
    ephemeral: bool = True,
) -> ConversationApp:
    options = {
        name: getattr(args, name)
        for name in (
            "stream", "max_new_tokens", "temperature", "top_k", "top_p", "min_p", "seed",
            "prefill_chunk_size", "context_tokens", "metrics_interval_ms", "strict_image_grid",
            "enable_speculative",
        )
    }
    if profile is None:
        profile = ModelProfile(
            model,
            thinking=not getattr(args, "no_thinking", False),
            reasoning_effort=getattr(args, "reasoning_effort", None),
            preserve_thinking=not getattr(args, "no_preserve_thinking", False),
            ready=client.ready,
        )
    return ConversationApp(
        profile=profile, client=client, store=store or SessionStore(), settings=settings,
        default_size=default_size, system_prompt=getattr(args, "system", ""), record=record,
        ephemeral=ephemeral, title=getattr(args, "title", ""),
        **options,
    )


def _output_path(args: argparse.Namespace) -> Path | None:
    return Path(args.output).expanduser().resolve() if args.output else None


def _cmd_run(args: argparse.Namespace) -> int:
    prompt = _resolve_prompt(args)
    with _open_client(args) as (model, client, settings):
        app = _make_app(args, model, client, settings, ephemeral=True)
        try:
            app.send(
                prompt,
                images=[Path(path) for path in args.image],
                videos=[Path(path) for path in getattr(args, "video", [])],
                audios=[Path(path) for path in getattr(args, "audio", [])],
                output_path=_output_path(args),
            )
        finally:
            app.close()
    return 0


def _cmd_gen(args: argparse.Namespace) -> int:
    prompt = _resolve_prompt(args)
    width, height = parse_image_size(args.size)
    if getattr(args, "context_tokens", 0) == 0:
        # Image generation only needs the prompt plus the visual grid. Using the
        # model-wide context would reserve a much larger KV ring than the decode
        # can use and can exhaust host memory on 32GB machines.
        args.context_tokens = image_generation_budget(width, height) + 1024
    with _open_client(args) as (model, client, settings):
        app = _make_app(args, model, client, settings, default_size=(width, height), ephemeral=True)
        try:
            app.generate_image(prompt, width=width, height=height, output_path=_output_path(args))
        finally:
            app.close()
    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    default_size = parse_image_size(args.size)
    store = SessionStore()
    record = store.load(args.session) if args.session else None
    if args.session and record is None:
        raise ValueError(f"session does not exist: {args.session}")
    with _open_client(args) as (model, client, settings):
        profile = ModelProfile(model, thinking=not getattr(args, "no_thinking", False), ready=client.ready)
        if record and record.get("model_fingerprint") and record["model_fingerprint"] != profile.model_fingerprint:
            raise ValueError("session belongs to a different model fingerprint")
        app = _make_app(
            args, model, client, settings, profile=profile, store=store,
            default_size=default_size, record=record, ephemeral=args.ephemeral,
        )
        try:
            for image_path in args.image:
                app.attach_image(image_path)
            for video_path in getattr(args, "video", []):
                app.attach_video(video_path)
            for audio_path in getattr(args, "audio", []):
                app.attach_audio(audio_path)
            return app.run_repl()
        finally:
            app.close()


def _cmd_inspect(args: argparse.Namespace) -> int:
    with _open_client(args) as (model, client, _):
        ready = client.ready
        if args.json:
            print(json.dumps(ready, ensure_ascii=False, indent=2, sort_keys=True))
            return 0
        info = ready.get("model", {})
        resources = ready.get("resources", {})
        hardware = ready.get("hardware", {})
        print(f"model      : {info.get('model_type')} (layers={info.get('layer_count')}, vocab={info.get('vocabulary_size')}, ctx={info.get('max_context_tokens')})")
        print(f"vision     : {ModelProfile(model, ready=ready).vision_summary()}")
        print(f"backend    : {resources.get('backend')} · expert_memory={resources.get('expert_memory')}")
        host_layers = resources.get("expert_host_layers", 0)
        if host_layers:
            print(f"placement  : expert_host_layers={host_layers} host_expert_bytes={resources.get('expert_host_bytes')} B")
        print(f"memory     : host={resources.get('host_memory_bytes')} B · expert_cache={resources.get('expert_cache_bytes')} B · gpu_cache={resources.get('gpu_cache_bytes')} B")
        print(f"cpu        : {hardware.get('cpu_cores')} cores / {hardware.get('cpu_threads')} threads ({hardware.get('cpu_isa')})")
        for device in hardware.get("gpus", []):
            print(f"gpu [{device.get('index')}]    : {device.get('name')} ({device.get('type')}, heap={device.get('heap_budget_bytes')} B)")
    return 0


def _cmd_sessions(args: argparse.Namespace) -> int:
    store = SessionStore()
    if args.action == "list":
        lines = store.summary_lines()
        print("\n".join(lines) if lines else "No saved sessions.")
        return 0
    if not args.session_id:
        raise ValueError(f"sessions {args.action} requires a session_id")
    if args.action == "delete":
        if not store.delete(args.session_id):
            raise ValueError(f"session does not exist: {args.session_id}")
        print(f"deleted {args.session_id}")
        return 0
    if not args.title:
        raise ValueError("sessions rename requires a title")
    store.rename(args.session_id, args.title)
    print(f"renamed {args.session_id}")
    return 0


def main(argv: list[str] | None = None) -> int:
    configure_standard_streams()
    args = parse_arguments(argv)
    if getattr(args, "config_dir", None):
        os.environ["NCNN_MOE_CONFIG_DIR"] = str(Path(args.config_dir).expanduser().resolve())
    try:
        if args.command == "run":
            return _cmd_run(args)
        if args.command == "gen":
            return _cmd_gen(args)
        if args.command == "chat":
            return _cmd_chat(args)
        if args.command == "inspect":
            return _cmd_inspect(args)
        if args.command == "sessions":
            return _cmd_sessions(args)
        raise ValueError(f"unknown command: {args.command}")
    except (AdapterError, WorkerError, VisionError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
