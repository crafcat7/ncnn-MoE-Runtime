#!/usr/bin/env python3
"""Minimal Safetensors header reader shared by the CLI tools."""

from __future__ import annotations

import json
import struct
from pathlib import Path

MAX_HEADER_BYTES = 100 * 1024 * 1024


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
