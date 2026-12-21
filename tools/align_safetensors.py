#!/usr/bin/env python3
"""Repack a Safetensors checkpoint with 8-byte aligned headers and tensors.

Some checkpoints pad the JSON header to an odd length, so `8 + header_len` is
not 4/8-byte aligned.  The runtime then cannot zero-copy mmap F32 tensors and
falls back to a resident host copy, which costs both load time and host memory
that would otherwise back the Expert cache.  This tool rewrites the shards so
each payload starts on an aligned address. By default names and dtypes stay
unchanged. With --pack-experts, each GPT-OSS MXFP4 expert is instead stored
in four adjacent ranges for the runtime's single-mapping read path.

Usage:
  python tools/align_safetensors.py <model-dir> [--output DIR] [--align 8] [--pack-experts]
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.safetensors_header import read_safetensors_header


def align_up(value: int, alignment: int) -> int:
    remainder = value % alignment
    return value if remainder == 0 else value + alignment - remainder


def pack_experts(header: dict, config: dict, align: int) -> None:
    """Split stacked GPT-OSS banks into native MXFP4 views without requantizing."""
    count = config["num_local_experts"]
    hidden, inner = config["hidden_size"], config["intermediate_size"]
    roles = (("gate_up_proj", inner * 2, hidden), ("down_proj", hidden, inner))
    if min(config["num_hidden_layers"], count, hidden, inner) <= 0 or hidden % 32 or inner % 32:
        raise ValueError("invalid GPT-OSS expert dimensions")
    for layer in range(config["num_hidden_layers"]):
        prefix = f"model.layers.{layer}.mlp.experts."
        if prefix + "0.gate_up_proj_blocks" in header:
            raise ValueError(f"experts are already split in layer {layer}")
        if prefix + "gate_up_proj_blocks" not in header:
            continue
        parts = []
        for role, rows, cols in roles:
            for suffix, dtype, width in (("_blocks", "I8", 16), ("_scales", "F8_E8M0", 1)):
                key = prefix + role + suffix
                info = header.pop(key, None)
                if not info:
                    raise ValueError(f"expected all four expert tensors in the same shard, missing {key}")
                shape = [count, rows, cols // 32] + ([16] if width == 16 else [])
                start, end = info["data_offsets"]
                size = rows * (cols // 32) * width
                if info["dtype"] != "U8" or info["shape"] != shape or end - start != count * size:
                    raise ValueError(f"invalid stacked MXFP4 tensor: {key}")
                if size % align:
                    raise ValueError(f"alignment would split a contiguous expert: {key}")
                parts.append((role + suffix, dtype, [rows, cols // 32 * width], start, size))
        for expert in range(count):
            for role, dtype, shape, start, size in parts:
                name = f"{prefix}{expert}.{role}"
                if name in header:
                    raise ValueError(f"duplicate expert tensor: {name}")
                offset = start + expert * size
                header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}


def plan_layout(header: dict, align: int) -> tuple[bytes, list[tuple[str, int, int, int]]]:
    """Return (aligned header bytes, [(name, old_start, byte_count, new_start)])."""
    metadata = header.pop("__metadata__", None)
    tensors = {name: info for name, info in header.items() if isinstance(info, dict)}
    cursor = 0
    entries: list[tuple[str, int, int, int]] = []
    for name, info in tensors.items():
        old_start, old_end = info["data_offsets"]
        byte_count = old_end - old_start
        cursor = align_up(cursor, align)
        info["data_offsets"] = [cursor, cursor + byte_count]
        entries.append((name, old_start, byte_count, cursor))
        cursor += byte_count

    new_header: dict = {}
    if metadata is not None:
        new_header["__metadata__"] = metadata
    new_header.update(tensors)
    # Pad the JSON text (trailing whitespace is legal) so that the payload
    # starts aligned after the 8-byte length prefix.
    encoded = json.dumps(new_header, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    while (8 + len(encoded)) % align != 0:
        encoded += b" "
    return encoded, entries


def repack_shard(source: Path, destination: Path, align: int, config: dict | None = None) -> None:
    header, data_start_old = read_safetensors_header(source)
    if config:
        pack_experts(header, config, align)
    encoded, entries = plan_layout(header, align)

    temporary = destination.with_name(destination.name + ".tmp")
    with source.open("rb") as src, temporary.open("wb", buffering=16 * 1024 * 1024) as dst:
        dst.write(struct.pack("<Q", len(encoded)))
        dst.write(encoded)
        cursor_new = 0
        for name, old_start, byte_count, new_start in entries:
            if new_start < cursor_new:
                raise ValueError(f"overlapping tensor layout: {name}")
            if new_start > cursor_new:
                dst.write(b"\0" * (new_start - cursor_new))
            src.seek(data_start_old + old_start)
            remaining = byte_count
            while remaining:
                chunk = src.read(min(remaining, 16 * 1024 * 1024))
                if not chunk:
                    raise ValueError(f"truncated tensor payload: {name}")
                dst.write(chunk)
                remaining -= len(chunk)
            cursor_new = new_start + byte_count
        dst.truncate(dst.tell())
    temporary.replace(destination)
    if destination.stat().st_size != 8 + len(encoded) + cursor_new:
        raise ValueError(f"repacked size mismatch: {destination}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Repack Safetensors shards with aligned payload offsets.")
    parser.add_argument("model", type=Path, help="Model directory with *.safetensors shards")
    parser.add_argument("--output", type=Path, help="Output directory (default: <model>-aligned)")
    parser.add_argument("--align", type=int, default=8, help="Payload alignment in bytes (default: 8)")
    parser.add_argument("--pack-experts", action="store_true",
                        help="Place each stacked GPT-OSS MXFP4 expert in one contiguous range")
    args = parser.parse_args()

    model = args.model.resolve()
    suffix = "-experts" if args.pack_experts else "-aligned"
    output = (args.output or model.with_name(model.name + suffix)).resolve()
    if not model.is_dir():
        raise SystemExit(f"model directory does not exist: {model}")
    if args.align not in (4, 8, 16, 32, 64):
        raise SystemExit("--align must be one of 4, 8, 16, 32, 64")
    if output == model or model in output.parents:
        raise SystemExit("output directory must be outside the source directory")
    config = None
    if args.pack_experts:
        config = json.loads((model / "config.json").read_text(encoding="utf-8"))
        if config.get("model_type") != "gpt_oss":
            raise SystemExit("--pack-experts requires a stacked GPT-OSS MXFP4 checkpoint")
        if output.exists() and any(output.iterdir()):
            raise SystemExit("--pack-experts requires an empty output directory")
    output.mkdir(parents=True, exist_ok=True)

    shards = sorted(path for path in model.glob("*.safetensors") if path.is_file())
    if not shards:
        raise SystemExit(f"no *.safetensors shards found in {model}")
    print(f"repacking {len(shards)} shard(s) into {output} (align={args.align})", flush=True)
    for path in sorted(model.iterdir()):
        destination = output / path.name
        if path.is_dir():
            # Tokenizer/vision assets are not Safetensors shards; copy verbatim.
            shutil.copytree(path, destination, dirs_exist_ok=True)
        elif config and path.name == "model.safetensors.index.json":
            continue
        elif path.is_file() and path.suffix != ".safetensors":
            shutil.copy2(path, destination)
        elif path.is_file() and path.stat().st_size:
            print(f"  shard {path.name}: {(path.stat().st_size / (1024 ** 3)):.2f} GiB", flush=True)
            repack_shard(path, destination, args.align, config)

    print("done; verifying alignment", flush=True)
    weight_map = {}
    for path in sorted(output.glob("*.safetensors")):
        if path.stat().st_size == 0:
            continue
        header, data_start = read_safetensors_header(path)
        if data_start % args.align != 0:
            raise SystemExit(f"unaligned payload start: {path.name}")
        for name, info in header.items():
            if name == "__metadata__":
                continue
            if config:
                if name in weight_map:
                    raise ValueError(f"duplicate tensor: {name}")
                weight_map[name] = path.name
            if info["data_offsets"][0] % args.align != 0:
                raise SystemExit(f"unaligned tensor {name} in {path.name}")
    if config:
        for layer in range(config["num_hidden_layers"]):
            if f"model.layers.{layer}.mlp.experts.0.gate_up_proj_blocks" not in weight_map:
                raise ValueError(f"missing stacked experts in layer {layer}")
        index = model / "model.safetensors.index.json"
        if index.exists():
            data = json.loads(index.read_text(encoding="utf-8"))
            data["weight_map"] = weight_map
            (output / index.name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"verified: {output}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
