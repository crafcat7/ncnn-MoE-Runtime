#!/usr/bin/env python3
"""Compile routed BF16 Experts into an optional MXFP4 Safetensors sidecar."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import shutil
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Callable

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.safetensors_header import TensorRange, scan_safetensors


FAMILIES = {
    "qwen3_5_moe": {
        "label": "Qwen3.6", "name": "ncnn-moe-qwen3.6-mxfp4.safetensors", "prefix": "__ncnn_moe_qwen3_6_mxfp4__",
        "format": "ncnn-moe-qwen3.6-mxfp4-v3", "identity": "v3", "scope": "main-and-mtp-routed-experts",
        "mtp": True, "interleave_gate_up": True,
        "expert_source": "model.language_model.layers.{layer}.mlp.experts.",
    },
    "qwen4_exp": {
        "label": "Qwen3.8", "name": "ncnn-moe-qwen3.8-mxfp4.safetensors", "prefix": "__ncnn_moe_qwen3_8_mxfp4__",
        "format": "ncnn-moe-qwen3.8-mxfp4-v1", "identity": "v1", "scope": "main-routed-experts",
        "mtp": False, "interleave_gate_up": True,
        "expert_source": "model.language_model.layers.{layer}.mlp.experts.",
    },
    "qwen4_moe": {
        "label": "Qwen4", "name": "ncnn-moe-qwen4-mxfp4.safetensors", "prefix": "__ncnn_moe_qwen4_mxfp4__",
        "format": "ncnn-moe-qwen4-mxfp4-v1", "identity": "v1", "scope": "main-and-mtp-routed-experts",
        "mtp": True, "interleave_gate_up": True,
        "expert_source": "model.language_model.layers.{layer}.mlp.experts.",
    },
    "gemma4": {
        "label": "Gemma-4 26B-A4B", "name": "ncnn-moe-gemma4-26b-a4b-mxfp4.safetensors",
        "prefix": "__ncnn_moe_gemma4_mxfp4__", "format": "ncnn-moe-gemma4-mxfp4-v1", "identity": "v1",
        "scope": "main-routed-experts", "mtp": False,
        # The MXFP4 expert kernels read gate/up as interleaved row pairs.
        "interleave_gate_up": True,
        "expert_source": "model.language_model.layers.{layer}.experts.",
    },
    "nemotron_h": {
        "label": "Nemotron-H", "name": "ncnn-moe-nemotron-h-mxfp4.safetensors", "prefix": "ncnn_moe_nemotron_h",
        "format": "ncnn-moe-nemotron-h-mxfp4-v1", "identity": "v1", "scope": "main-routed-experts",
        "mtp": False, "interleave_gate_up": False,
        "expert_source": "backbone.layers.{layer}.mixer.experts.",
    },
}
FNV1A64_OFFSET = 14695981039346656037
FNV1A64_PRIME = 1099511628211
UINT64_MASK = (1 << 64) - 1
E2M1_THRESHOLDS = np.asarray(
    (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0),
    dtype=np.float32,
)

# A routed Expert bank role: (artifact name, source suffix, rows, columns, interleaved rows).
Role = tuple[str, str, int, int, bool]


@dataclass(frozen=True)
class ArtifactTensor:
    name: str
    shape: tuple[int, ...]
    byte_count: int


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compile the routed Experts from an official BF16 checkpoint "
            "(Qwen3.6/Qwen3.8/Qwen4/Gemma-4/Nemotron-H) into an optional OCP MXFP4 "
            "Safetensors sidecar."
        )
    )
    parser.add_argument("model", type=Path, help="Official model directory")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing compiled artifact")
    parser.add_argument(
        "--workers", type=int, default=max(1, min(8, (os.cpu_count() or 1) // 2)),
        help="Parallel Expert quantizers (default: half the logical CPUs, capped at 8)",
    )
    return parser.parse_args()


def required_source(
    tensors: dict[str, TensorRange],
    name: str,
    shape: tuple[int, ...],
    *,
    allow_float32: bool = False,
) -> TensorRange:
    source = tensors.get(name)
    if source is None:
        raise ValueError(f"missing source tensor: {name}")
    element_bytes = 4 if allow_float32 and source.dtype == "F32" else 2 if source.dtype == "BF16" else 0
    if element_bytes == 0 or source.shape != shape or source.byte_count != math.prod(shape) * element_bytes:
        raise ValueError(f"invalid source tensor {name}: dtype={source.dtype}, shape={source.shape}")
    return source


def artifact_tensor_plan(
    layer_indices: list[int],
    mtp_layer_count: int,
    expert_count: int,
    hidden_size: int,
    intermediate_size: int,
    roles: tuple[Role, ...],
    family: dict[str, object],
    config_fnv1a64: int,
    index_fnv1a64: int,
) -> list[ArtifactTensor]:
    identity = (
        f"{family['prefix']}.identity.{family['identity']}."
        f"{len(layer_indices)}.{mtp_layer_count}.{expert_count}."
        f"{hidden_size}.{intermediate_size}."
        f"{config_fnv1a64:016x}.{index_fnv1a64:016x}"
    )
    plan = [ArtifactTensor(name=identity, shape=(0,), byte_count=0)]

    def append_bank(prefix: str) -> None:
        for role, _, rows, columns, _ in roles:
            groups = columns // 32
            block_shape = (expert_count, rows, groups, 16)
            scale_shape = (expert_count, rows, groups)
            plan.append(
                ArtifactTensor(
                    name=f"{prefix}{role}.blocks",
                    shape=block_shape,
                    byte_count=math.prod(block_shape),
                )
            )
            plan.append(
                ArtifactTensor(
                    name=f"{prefix}{role}.scales",
                    shape=scale_shape,
                    byte_count=math.prod(scale_shape),
                )
            )

    for layer_id in layer_indices:
        append_bank(f"{family['prefix']}.layers.{layer_id}.experts.")
    for layer_id in range(mtp_layer_count):
        append_bank(f"{family['prefix']}.mtp.layers.{layer_id}.experts.")
    return plan


def encode_header(
    plan: list[ArtifactTensor],
    family: dict[str, object],
    model_type: str,
    config_sha256: str,
    index_sha256: str,
    config_fnv1a64: int,
    index_fnv1a64: int,
) -> bytes:
    header: dict[str, object] = {
        "__metadata__": {
            "format": family["format"],
            "model_type": model_type,
            "scope": family["scope"],
            "quantization": "ocp-e2m1-e8m0-block32-maxabs",
            "source_config_sha256": config_sha256,
            "source_index_sha256": index_sha256,
            "source_config_fnv1a64": f"{config_fnv1a64:016x}",
            "source_index_fnv1a64": f"{index_fnv1a64:016x}",
        }
    }
    offset = 0
    for tensor in plan:
        header[tensor.name] = {
            "dtype": "U8",
            "shape": list(tensor.shape),
            "data_offsets": [offset, offset + tensor.byte_count],
        }
        offset += tensor.byte_count
    encoded = json.dumps(header, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return encoded + b" " * ((-len(encoded)) % 8)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def fnv1a64_file(path: Path) -> int:
    value = FNV1A64_OFFSET
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            for byte in chunk:
                value ^= byte
                value = (value * FNV1A64_PRIME) & UINT64_MASK
    return value


def bfloat16_rows_to_float32(rows: np.ndarray) -> np.ndarray:
    bits = np.asarray(rows, dtype=np.uint16).astype(np.uint32)
    bits <<= np.uint32(16)
    return bits.view(np.float32)


def quantize_mxfp4_float32_rows(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if not np.isfinite(values).all():
        raise ValueError("routed Expert source contains NaN or infinity")
    row_count, columns = values.shape
    grouped = values.reshape(row_count, columns // 32, 32)
    maximum = np.max(np.abs(grouped), axis=2)
    exponent = np.full(maximum.shape, -127, dtype=np.int16)
    nonzero = maximum > 0.0
    exponent[nonzero] = np.ceil(np.log2(maximum[nonzero] / np.float32(6.0))).astype(np.int16)
    np.clip(exponent, -127, 127, out=exponent)
    scale = np.ldexp(np.ones(exponent.shape, dtype=np.float32), exponent)
    normalized = np.abs(grouped) / scale[:, :, None]
    magnitude = np.searchsorted(E2M1_THRESHOLDS, normalized, side="left").astype(np.uint8)
    codes = magnitude | (np.signbit(grouped).astype(np.uint8) << np.uint8(3))
    packed = codes[:, :, 0::2] | (codes[:, :, 1::2] << np.uint8(4))
    scales = (exponent + 127).astype(np.uint8)
    return np.ascontiguousarray(packed), np.ascontiguousarray(scales)


def quantize_mxfp4_rows(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return quantize_mxfp4_float32_rows(bfloat16_rows_to_float32(rows))


def compile_per_expert_role(
    destination: BinaryIO, tensors: dict[str, TensorRange], source_prefix: str, role_suffix: str,
    expert_count: int, rows: int, columns: int, workers: int,
) -> None:
    sources = [
        required_source(tensors, f"{source_prefix}{expert_id}.{role_suffix}", (rows, columns), allow_float32=True)
        for expert_id in range(expert_count)
    ]

    def quantize_one(source: TensorRange) -> tuple[np.ndarray, np.ndarray]:
        mapped = np.memmap(
            source.path,
            mode="r",
            dtype="<f4" if source.dtype == "F32" else "<u2",
            offset=source.offset,
            shape=source.shape,
            order="C",
        )
        try:
            values = np.array(mapped, copy=False)
            if source.dtype == "F32":
                return quantize_mxfp4_float32_rows(values)
            return quantize_mxfp4_rows(values)
        finally:
            del mapped

    scales = np.empty((expert_count, rows, columns // 32), dtype=np.uint8)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        for expert_id, (blocks, expert_scales) in enumerate(executor.map(quantize_one, sources)):
            destination.write(blocks.tobytes(order="C"))
            scales[expert_id] = expert_scales
    destination.write(scales.tobytes(order="C"))


def compile_bank(
    destination: BinaryIO,
    source: TensorRange,
    expert_count: int,
    rows: int,
    columns: int,
    workers: int,
    interleave_gate_up: bool,
) -> None:
    mapped = np.memmap(
        source.path,
        mode="r",
        dtype="<u2",
        offset=source.offset,
        shape=source.shape,
        order="C",
    )
    if interleave_gate_up:
        intermediate = rows // 2
        row_order = np.empty(rows, dtype=np.int64)
        row_order[0::2] = np.arange(intermediate, dtype=np.int64)
        row_order[1::2] = intermediate + np.arange(intermediate, dtype=np.int64)
    else:
        row_order = None

    def quantize_expert(expert_id: int) -> tuple[np.ndarray, np.ndarray]:
        blocks, expert_scales = quantize_mxfp4_rows(mapped[expert_id])
        if row_order is not None:
            blocks = np.ascontiguousarray(blocks[row_order])
            expert_scales = np.ascontiguousarray(expert_scales[row_order])
        return blocks, expert_scales

    scales = np.empty((expert_count, rows, columns // 32), dtype=np.uint8)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        for expert_id, (blocks, expert_scales) in enumerate(executor.map(quantize_expert, range(expert_count))):
            destination.write(blocks.tobytes(order="C"))
            scales[expert_id] = expert_scales
    destination.write(scales.tobytes(order="C"))
    del mapped


def artifact_bytes(layer_count: int, expert_count: int, roles: tuple[Role, ...], header_bytes: int) -> int:
    per_layer = expert_count * sum(rows * columns * 17 // 32 for _, _, rows, columns, _ in roles)
    return 8 + header_bytes + layer_count * per_layer


def write_artifact(
    output: Path, header: bytes, required_bytes: int, overwrite: bool,
    write_payload: Callable[[BinaryIO], None],
) -> None:
    """Write one sidecar shard atomically, verifying the planned payload size."""
    if output.exists() and not overwrite:
        raise FileExistsError(f"artifact already exists (pass --overwrite to replace it): {output}")
    temporary = output.with_name(output.name + ".tmp")
    if temporary.exists():
        temporary.unlink()
    if shutil.disk_usage(output.parent).free < required_bytes:
        raise OSError(f"insufficient free space for {required_bytes / (1024 ** 3):.2f} GiB artifact")
    try:
        with temporary.open("wb", buffering=16 * 1024 * 1024) as destination:
            destination.write(struct.pack("<Q", len(header)))
            destination.write(header)
            write_payload(destination)
            destination.flush()
            os.fsync(destination.fileno())
        if temporary.stat().st_size != required_bytes:
            raise ValueError(
                f"compiled artifact size mismatch: expected {required_bytes}, got {temporary.stat().st_size}"
            )
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()


def compile_stacked_artifact(
    output: Path, header: bytes, tensors: dict[str, TensorRange], layer_count: int,
    mtp_layer_count: int, expert_count: int, workers: int, overwrite: bool,
    expert_source: str, roles: tuple[Role, ...], required_bytes: int,
) -> None:
    """Compile Experts stored as one stacked tensor per bank (Qwen/Gemma layout)."""
    sources = [(f"layer {layer_id}", expert_source.format(layer=layer_id)) for layer_id in range(layer_count)]
    sources += [(f"mtp layer {layer_id}", f"mtp.layers.{layer_id}.mlp.experts.") for layer_id in range(mtp_layer_count)]

    def write_payload(destination: BinaryIO) -> None:
        for position, (label, prefix) in enumerate(sources):
            for role, suffix, rows, columns, interleave in roles:
                source = required_source(tensors, prefix + suffix, (expert_count, rows, columns))
                compile_bank(destination, source, expert_count, rows, columns, workers, interleave)
                print(f"compiled {position + 1}/{len(sources)} ({label}) {role}", flush=True)

    write_artifact(output, header, required_bytes, overwrite, write_payload)


def compile_per_expert_artifact(
    output: Path, header: bytes, tensors: dict[str, TensorRange], layer_indices: list[int],
    expert_count: int, workers: int, overwrite: bool, expert_source: str,
    roles: tuple[Role, ...], required_bytes: int,
) -> None:
    """Compile Experts stored as one tensor per Expert (Nemotron-H layout)."""

    def write_payload(destination: BinaryIO) -> None:
        for position, layer_id in enumerate(layer_indices):
            source_prefix = expert_source.format(layer=layer_id)
            for _, suffix, rows, columns, _ in roles:
                compile_per_expert_role(
                    destination,
                    tensors,
                    source_prefix,
                    suffix,
                    expert_count,
                    rows,
                    columns,
                    workers,
                )
            print(f"compiled layer {position + 1}/{len(layer_indices)} (layer {layer_id})", flush=True)

    write_artifact(output, header, required_bytes, overwrite, write_payload)


def validate_dimensions(
    layer_count: int,
    expert_count: int,
    hidden_size: int,
    intermediate_size: int,
    message: str,
) -> None:
    if (
        layer_count <= 0
        or expert_count <= 0
        or hidden_size <= 0
        or intermediate_size <= 0
        or hidden_size % 32
        or intermediate_size % 32
    ):
        raise ValueError(message)


def stacked_layout(config: dict, family: dict[str, object]) -> tuple[list[int], int, int, int, int, tuple[Role, ...]]:
    text_config = config.get("text_config")
    if not isinstance(text_config, dict):
        raise ValueError("config.json is missing text_config")
    layer_count = int(text_config["num_hidden_layers"])
    mtp_layer_count = int(text_config.get("mtp_num_hidden_layers", 0))
    expert_count = int(text_config["num_experts"])
    hidden_size = int(text_config["hidden_size"])
    intermediate_size = int(text_config["moe_intermediate_size"])
    if family["mtp"]:
        if mtp_layer_count != 1 or bool(text_config.get("mtp_use_dedicated_embeddings", True)):
            raise ValueError("unsupported Qwen MTP routed Expert layout")
    else:
        mtp_layer_count = 0
    validate_dimensions(layer_count, expert_count, hidden_size, intermediate_size, "unsupported routed Expert dimensions")
    roles: tuple[Role, ...] = (
        ("gate_up", "gate_up_proj", intermediate_size * 2, hidden_size, bool(family["interleave_gate_up"])),
        ("down", "down_proj", hidden_size, intermediate_size, False),
    )
    return list(range(layer_count)), mtp_layer_count, expert_count, hidden_size, intermediate_size, roles


def nemotron_layout(config: dict) -> tuple[list[int], int, int, int, int, tuple[Role, ...]]:
    pattern = config.get("hybrid_override_pattern")
    if not isinstance(pattern, str):
        raise ValueError("config.json is missing hybrid_override_pattern")
    layer_indices = [index for index, block in enumerate(pattern) if block == "E"]
    expert_count = int(config["n_routed_experts"])
    hidden_size = int(config["hidden_size"])
    intermediate_size = int(config["moe_intermediate_size"])
    validate_dimensions(
        len(layer_indices),
        expert_count,
        hidden_size,
        intermediate_size,
        "unsupported nemotron_h routed Expert dimensions",
    )
    roles: tuple[Role, ...] = (
        ("up", "up_proj.weight", intermediate_size, hidden_size, False),
        ("down", "down_proj.weight", hidden_size, intermediate_size, False),
    )
    return layer_indices, 0, expert_count, hidden_size, intermediate_size, roles


def main() -> int:
    arguments = parse_arguments()
    try:
        if arguments.workers <= 0:
            raise ValueError("--workers must be positive")
        model = arguments.model.resolve()
        if not model.is_dir():
            raise ValueError(f"model directory does not exist: {model}")
        config_path = model / "config.json"
        index_path = model / "model.safetensors.index.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        model_type = config.get("model_type")
        family = FAMILIES.get(model_type)
        if family is None:
            raise ValueError("the compiler requires an official routed-Expert BF16 package")
        nemotron = model_type == "nemotron_h"
        if nemotron:
            layer_indices, mtp_layer_count, expert_count, hidden_size, intermediate_size, roles = nemotron_layout(config)
            hash_target = index_path if index_path.is_file() else model / "model.safetensors"
            if not hash_target.is_file():
                hash_target = config_path
        else:
            layer_indices, mtp_layer_count, expert_count, hidden_size, intermediate_size, roles = stacked_layout(
                config, family
            )
            hash_target = index_path

        output = model / str(family["name"])
        tensors = scan_safetensors(model, exclude=output)
        config_fnv1a64 = fnv1a64_file(config_path)
        index_fnv1a64 = fnv1a64_file(hash_target)
        plan = artifact_tensor_plan(
            layer_indices, mtp_layer_count, expert_count, hidden_size, intermediate_size,
            roles, family, config_fnv1a64, index_fnv1a64,
        )
        header = encode_header(
            plan, family, model_type, sha256_file(config_path), sha256_file(hash_target),
            config_fnv1a64, index_fnv1a64,
        )
        layer_count = len(layer_indices) + mtp_layer_count
        total_bytes = artifact_bytes(layer_count, expert_count, roles, len(header))
        print(
            f"compiling {layer_count * expert_count} routed Experts "
            f"into {total_bytes / (1024 ** 3):.2f} GiB at {output}",
            flush=True,
        )
        if nemotron:
            compile_per_expert_artifact(
                output, header, tensors, layer_indices, expert_count, arguments.workers,
                arguments.overwrite, str(family["expert_source"]), roles, total_bytes,
            )
        else:
            compile_stacked_artifact(
                output, header, tensors, len(layer_indices), mtp_layer_count, expert_count,
                arguments.workers, arguments.overwrite, str(family["expert_source"]), roles, total_bytes,
            )
        print(f"compiled {family['label']} MXFP4 artifact: {output}", flush=True)
        return 0
    except (FileExistsError, KeyError, OSError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
