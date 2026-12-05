#!/usr/bin/env python3
"""Repack a Safetensors checkpoint with 8-byte aligned headers and tensors.

Some checkpoints pad the JSON header to an odd length, so `8 + header_len` is
not 4/8-byte aligned.  The runtime then cannot zero-copy mmap F32 tensors and
falls back to a resident host copy, which costs both load time and host memory
that would otherwise back the Expert cache.  This tool rewrites the shards so
every tensor payload starts 8-byte aligned; tensor names, dtypes and the index
file are preserved, so the runtime loads the repacked directory unchanged.

Usage:
  python tools/align_safetensors.py <model-dir> [--output DIR] [--align 8]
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


def repack_shard(source: Path, destination: Path, align: int) -> None:
    header, data_start_old = read_safetensors_header(source)
    encoded, entries = plan_layout(header, align)
    payload_bytes = sum(byte_count for _, _, byte_count, _ in entries)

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
    if destination.stat().st_size != 8 + len(encoded) + payload_bytes:
        raise ValueError(f"repacked size mismatch: {destination}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Repack Safetensors shards with aligned payload offsets.")
    parser.add_argument("model", type=Path, help="Model directory with *.safetensors shards")
    parser.add_argument("--output", type=Path, help="Output directory (default: <model>-aligned)")
    parser.add_argument("--align", type=int, default=8, help="Payload alignment in bytes (default: 8)")
    args = parser.parse_args()

    model = args.model.resolve()
    output = (args.output or model.with_name(model.name + "-aligned")).resolve()
    if not model.is_dir():
        raise SystemExit(f"model directory does not exist: {model}")
    if args.align not in (4, 8, 16, 32, 64):
        raise SystemExit("--align must be one of 4, 8, 16, 32, 64")
    if output == model:
        raise SystemExit("output directory must differ from the source directory")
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
            continue
        if not path.is_file():
            continue
        if path.suffix == ".safetensors":
            if path.stat().st_size == 0:
                continue
            print(f"  shard {path.name}: {(path.stat().st_size / (1024 ** 3)):.2f} GiB", flush=True)
            repack_shard(path, destination, args.align)
        else:
            shutil.copy2(path, destination)

    print("done; verifying alignment", flush=True)
    for path in sorted(output.glob("*.safetensors")):
        if path.stat().st_size == 0:
            continue
        header, data_start = read_safetensors_header(path)
        if data_start % args.align != 0:
            raise SystemExit(f"unaligned payload start: {path.name}")
        for name, info in header.items():
            if name == "__metadata__":
                continue
            if info["data_offsets"][0] % args.align != 0:
                raise SystemExit(f"unaligned tensor {name} in {path.name}")
    print(f"verified: {output}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
