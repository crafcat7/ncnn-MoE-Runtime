#!/usr/bin/env python3
"""Minimal Safetensors header reader and tensor index shared by the CLI tools."""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_HEADER_BYTES = 100 * 1024 * 1024

# Safetensors dtype tag -> little-endian NumPy dtype string.
DTYPES = {
    "BF16": "<u2",
    "F16": "<f2",
    "F32": "<f4",
    "I32": "<i4",
    "I64": "<i8",
    "U8": "u1",
    "I8": "i1",
    "F8_E4M3": "u1",
    "F8_E8M0": "u1",
}


def read_safetensors_header(path: Path) -> tuple[dict[str, object], int]:
    """Read a Safetensors JSON header and return (header, payload offset)."""
    with path.open("rb") as stream:
        encoded_length = stream.read(8)
        if len(encoded_length) != 8:
            raise ValueError(f"truncated safetensors header length: {path}")
        (header_length,) = struct.unpack("<Q", encoded_length)
        if header_length == 0 or header_length > MAX_HEADER_BYTES:
            raise ValueError(f"invalid safetensors header length: {path}")
        encoded = stream.read(header_length)
        if len(encoded) != header_length:
            raise ValueError(f"truncated safetensors header: {path}")
    try:
        header = json.loads(encoded)
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid safetensors JSON header: {path}: {error}") from error
    if not isinstance(header, dict):
        raise ValueError(f"safetensors header is not an object: {path}")
    return header, 8 + header_length


@dataclass(frozen=True)
class TensorRange:
    """Byte range of one tensor payload inside a Safetensors shard."""

    path: Path
    dtype: str
    shape: tuple[int, ...]
    offset: int
    byte_count: int

    def read(self) -> Any:
        """Memory-map the tensor payload as a read-only NumPy array.

        Raises:
            ValueError: If the dtype is unsupported or the shape and byte count disagree.
        """
        import numpy as np

        if self.dtype not in DTYPES:
            raise ValueError(f"unsupported Safetensors dtype: {self.dtype}")
        dtype = np.dtype(DTYPES[self.dtype])
        if self.byte_count != math.prod(self.shape) * dtype.itemsize:
            raise ValueError(f"invalid tensor byte count: {self.path}")
        if self.byte_count == 0:
            return np.empty(self.shape, dtype=dtype)
        return np.memmap(self.path, dtype=dtype, mode="r", offset=self.offset, shape=self.shape)


def _is_size(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def scan_safetensors(source: Path, *, exclude: Path | None = None) -> dict[str, TensorRange]:
    """Index every tensor in one shard file or a directory of *.safetensors shards.

    Args:
        source: Safetensors file or model directory.
        exclude: Optional shard to skip for tools that write into the same directory.

    Raises:
        ValueError: If a shard holds invalid, overlapping, or duplicate tensor ranges.
    """
    paths = [source] if source.is_file() else sorted(source.glob("*.safetensors"))
    tensors: dict[str, TensorRange] = {}
    for path in paths:
        if exclude is not None and path.resolve() == exclude.resolve():
            continue
        header, data_start = read_safetensors_header(path)
        file_bytes = path.stat().st_size
        intervals: list[tuple[int, int]] = []
        for name, info in header.items():
            if name == "__metadata__":
                continue
            if not isinstance(info, dict):
                raise ValueError(f"invalid tensor metadata for {name}: {path}")
            dtype, shape, offsets = info.get("dtype"), info.get("shape"), info.get("data_offsets")
            if (not isinstance(dtype, str) or not isinstance(shape, list) or not all(_is_size(item) for item in shape)
                    or not isinstance(offsets, list) or len(offsets) != 2 or not all(_is_size(item) for item in offsets)
                    or offsets[1] < offsets[0] or data_start + offsets[1] > file_bytes or name in tensors):
                raise ValueError(f"invalid or duplicate tensor metadata for {name}: {path}")
            intervals.append((offsets[0], offsets[1]))
            tensors[name] = TensorRange(path, dtype, tuple(shape), data_start + offsets[0], offsets[1] - offsets[0])
        intervals.sort()
        if any(left[1] > right[0] for left, right in zip(intervals, intervals[1:])):
            raise ValueError(f"overlapping tensor ranges: {path}")
    if not tensors:
        raise ValueError(f"source contains no Safetensors tensors: {source}")
    return tensors
