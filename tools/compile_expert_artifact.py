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
from typing import BinaryIO

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.safetensors_header import read_safetensors_header


FAMILIES = {
    "qwen3_5_moe": {
        "label": "Qwen3.6",
        "name": "ncnn-moe-qwen3.6-mxfp4.safetensors",
        "prefix": "__ncnn_moe_qwen3_6_mxfp4__",
        "format": "ncnn-moe-qwen3.6-mxfp4-v3",
        "identity": "v3",
        "scope": "main-and-mtp-routed-experts",
        "mtp": True,
        "interleave_gate_up": True,
        "expert_source": "model.language_model.layers.{layer}.mlp.experts.",
    },
    "qwen4_exp": {
        "label": "Qwen3.8",
        "name": "ncnn-moe-qwen3.8-mxfp4.safetensors",
        "prefix": "__ncnn_moe_qwen3_8_mxfp4__",
        "format": "ncnn-moe-qwen3.8-mxfp4-v1",
        "identity": "v1",
        "scope": "main-routed-experts",
        "mtp": False,
        "interleave_gate_up": True,
        "expert_source": "model.language_model.layers.{layer}.mlp.experts.",
    },
    "gemma4": {
        "label": "Gemma-4 26B-A4B",
        "name": "ncnn-moe-gemma4-26b-a4b-mxfp4.safetensors",
        "prefix": "__ncnn_moe_gemma4_mxfp4__",
        "format": "ncnn-moe-gemma4-mxfp4-v1",
        "identity": "v1",
        "scope": "main-routed-experts",
        "mtp": False,
        # The MXFP4 expert kernels read gate/up as interleaved row pairs.
        "interleave_gate_up": True,
        "expert_source": "model.language_model.layers.{layer}.experts.",
    },
    "nemotron_h": {
        "label": "Nemotron-H",
        "name": "ncnn-moe-nemotron-h-mxfp4.safetensors",
        "prefix": "ncnn_moe_nemotron_h",
        "format": "ncnn-moe-nemotron-h-mxfp4-v1",
        "identity": "v1",
        "scope": "main-routed-experts",
        "mtp": False,
        "interleave_gate_up": False,
        "expert_source": "backbone.layers.{layer}.mixer.experts.",
    },
}
ARTIFACT_NAME = FAMILIES["qwen3_5_moe"]["name"]
ARTIFACT_PREFIX = FAMILIES["qwen3_5_moe"]["prefix"]
ARTIFACT_FORMAT = FAMILIES["qwen3_5_moe"]["format"]
ARTIFACT_IDENTITY = FAMILIES["qwen3_5_moe"]["identity"]
ARTIFACT_SCOPE = FAMILIES["qwen3_5_moe"]["scope"]
ARTIFACT_MODEL_TYPE = "qwen3_5_moe"
FNV1A64_OFFSET = 14695981039346656037
FNV1A64_PRIME = 1099511628211
UINT64_MASK = (1 << 64) - 1
E2M1_THRESHOLDS = np.asarray(
    (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0),
    dtype=np.float32,
)


@dataclass(frozen=True)
class TensorRange:
    path: Path
    dtype: str
    shape: tuple[int, ...]
    offset: int
    byte_count: int


@dataclass(frozen=True)
class ArtifactTensor:
    name: str
    shape: tuple[int, ...]
    byte_count: int


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compile the routed Experts from an official BF16 checkpoint "
            "(Qwen3.6/Qwen3.8/Gemma-4) into an optional OCP MXFP4 "
            "Safetensors sidecar."
        )
    )
    parser.add_argument("model", type=Path, help="Official model directory")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing compiled artifact",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(8, (os.cpu_count() or 1) // 2)),
        help="Parallel Expert quantizers (default: half the logical CPUs, capped at 8)",
    )
    return parser.parse_args()


def scan_tensors(model: Path, artifact: Path) -> dict[str, TensorRange]:
    tensors: dict[str, TensorRange] = {}
    for path in sorted(model.glob("*.safetensors")):
        if path.resolve() == artifact.resolve():
            continue
        header, data_start = read_safetensors_header(path)
        file_bytes = path.stat().st_size
        for name, raw_info in header.items():
            if name == "__metadata__":
                continue
            if not isinstance(raw_info, dict):
                raise ValueError(f"invalid tensor metadata for {name}: {path}")
            dtype = raw_info.get("dtype")
            shape = raw_info.get("shape")
            offsets = raw_info.get("data_offsets")
            if (
                not isinstance(dtype, str)
                or not isinstance(shape, list)
                or not all(isinstance(value, int) and value >= 0 for value in shape)
                or not isinstance(offsets, list)
                or len(offsets) != 2
                or not all(isinstance(value, int) and value >= 0 for value in offsets)
                or offsets[1] < offsets[0]
            ):
                raise ValueError(f"invalid tensor metadata for {name}: {path}")
            begin = data_start + offsets[0]
            end = data_start + offsets[1]
            if end > file_bytes:
                raise ValueError(f"tensor range exceeds shard for {name}: {path}")
            if name in tensors:
                raise ValueError(f"duplicate tensor name: {name}")
            tensors[name] = TensorRange(
                path=path,
                dtype=dtype,
                shape=tuple(shape),
                offset=begin,
                byte_count=end - begin,
            )
    return tensors


def required_source(
    tensors: dict[str, TensorRange],
    name: str,
    shape: tuple[int, ...],
) -> TensorRange:
    source = tensors.get(name)
    if source is None:
        raise ValueError(f"missing source tensor: {name}")
    if (
        source.dtype != "BF16"
        or source.shape != shape
        or source.byte_count != math.prod(shape) * 2
    ):
        raise ValueError(
            f"invalid BF16 source tensor {name}: "
            f"dtype={source.dtype}, shape={source.shape}"
        )
    return source


def artifact_tensor_plan(
    layer_count: int,
    mtp_layer_count: int,
    expert_count: int,
    hidden_size: int,
    intermediate_size: int,
    config_fnv1a64: int,
    index_fnv1a64: int,
) -> list[ArtifactTensor]:
    identity = (
        f"{ARTIFACT_PREFIX}.identity.{ARTIFACT_IDENTITY}."
        f"{layer_count}.{mtp_layer_count}.{expert_count}."
        f"{hidden_size}.{intermediate_size}."
        f"{config_fnv1a64:016x}.{index_fnv1a64:016x}"
    )
    plan = [
        ArtifactTensor(
            name=identity,
            shape=(0,),
            byte_count=0,
        )
    ]
    def append_bank(prefix: str) -> None:
        for role, rows, columns in (
            ("gate_up", intermediate_size * 2, hidden_size),
            ("down", hidden_size, intermediate_size),
        ):
            groups = columns // 32
            block_shape = (expert_count, rows, groups, 16)
            scale_shape = (expert_count, rows, groups)
            plan.append(
                ArtifactTensor(
                    name=prefix + role + ".blocks",
                    shape=block_shape,
                    byte_count=math.prod(block_shape),
                )
            )
            plan.append(
                ArtifactTensor(
                    name=prefix + role + ".scales",
                    shape=scale_shape,
                    byte_count=math.prod(scale_shape),
                )
            )
    for layer_id in range(layer_count):
        append_bank(f"{ARTIFACT_PREFIX}.layers.{layer_id}.experts.")
    for layer_id in range(mtp_layer_count):
        append_bank(
            f"{ARTIFACT_PREFIX}.mtp.layers.{layer_id}.experts."
        )
    return plan


def encode_header(
    plan: list[ArtifactTensor],
    config_sha256: str,
    index_sha256: str,
    config_fnv1a64: int,
    index_fnv1a64: int,
) -> bytes:
    header: dict[str, object] = {
        "__metadata__": {
            "format": ARTIFACT_FORMAT,
            "model_type": ARTIFACT_MODEL_TYPE,
            "scope": ARTIFACT_SCOPE,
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
    encoded = json.dumps(
        header,
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("utf-8")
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
    groups = columns // 32
    grouped = values.reshape(row_count, groups, 32)
    maximum = np.max(np.abs(grouped), axis=2)
    exponent = np.full(maximum.shape, -127, dtype=np.int16)
    nonzero = maximum > 0.0
    exponent[nonzero] = np.ceil(
        np.log2(maximum[nonzero] / np.float32(6.0))
    ).astype(np.int16)
    np.clip(exponent, -127, 127, out=exponent)
    scale = np.ldexp(
        np.ones(exponent.shape, dtype=np.float32),
        exponent,
    )
    normalized = np.abs(grouped) / scale[:, :, None]
    magnitude = np.searchsorted(
        E2M1_THRESHOLDS,
        normalized,
        side="left",
    ).astype(np.uint8)
    codes = magnitude | (
        np.signbit(grouped).astype(np.uint8) << np.uint8(3)
    )
    packed = codes[:, :, 0::2] | (codes[:, :, 1::2] << np.uint8(4))
    scales = (exponent + 127).astype(np.uint8)
    return np.ascontiguousarray(packed), np.ascontiguousarray(scales)


def quantize_mxfp4_rows(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return quantize_mxfp4_float32_rows(bfloat16_rows_to_float32(rows))


def required_float_source(
    tensors: dict[str, TensorRange],
    name: str,
    shape: tuple[int, ...],
) -> TensorRange:
    source = tensors.get(name)
    if source is None:
        raise ValueError(f"missing source tensor: {name}")
    elem_bytes = 4 if source.dtype == "F32" else 2 if source.dtype == "BF16" else 0
    if (
        elem_bytes == 0
        or source.shape != shape
        or source.byte_count != math.prod(shape) * elem_bytes
    ):
        raise ValueError(
            f"invalid BF16/F32 source tensor {name}: "
            f"dtype={source.dtype}, shape={source.shape}"
        )
    return source


def compile_per_expert_role(
    destination: BinaryIO,
    tensors: dict[str, TensorRange],
    source_prefix: str,
    role_suffix: str,
    expert_count: int,
    rows: int,
    columns: int,
    workers: int,
) -> None:
    groups = columns // 32
    scales = np.empty((expert_count, rows, groups), dtype=np.uint8)
    sources = [
        required_float_source(
            tensors,
            f"{source_prefix}{expert_id}.{role_suffix}",
            (rows, columns),
        )
        for expert_id in range(expert_count)
    ]

    def quantize_one(source: TensorRange) -> tuple[np.ndarray, np.ndarray]:
        if source.dtype == "F32":
            mapped = np.memmap(
                source.path,
                mode="r",
                dtype="<f4",
                offset=source.offset,
                shape=source.shape,
                order="C",
            )
            try:
                return quantize_mxfp4_float32_rows(np.array(mapped, copy=False))
            finally:
                del mapped
        mapped = np.memmap(
            source.path,
            mode="r",
            dtype="<u2",
            offset=source.offset,
            shape=source.shape,
            order="C",
        )
        try:
            return quantize_mxfp4_rows(mapped)
        finally:
            del mapped

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        for expert_id, (blocks, expert_scales) in enumerate(
            executor.map(quantize_one, sources)
        ):
            destination.write(blocks.tobytes(order="C"))
            scales[expert_id] = expert_scales
    destination.write(scales.tobytes(order="C"))


def compile_nemotron_h_artifact(
    model: Path,
    output: Path,
    tensors: dict[str, TensorRange],
    header: bytes,
    moe_layers: list[int],
    expert_count: int,
    hidden_size: int,
    intermediate_size: int,
    workers: int,
    overwrite: bool,
    expert_source: str,
) -> None:
    if output.exists() and not overwrite:
        raise FileExistsError(
            f"artifact already exists (pass --overwrite to replace it): {output}"
        )
    temporary = output.with_name(output.name + ".tmp")
    if temporary.exists():
        temporary.unlink()
    expected_data_bytes = len(moe_layers) * expert_count * (
        intermediate_size * hidden_size * 17 // 32
        + hidden_size * intermediate_size * 17 // 32
    )
    required_bytes = 8 + len(header) + expected_data_bytes
    if shutil.disk_usage(output.parent).free < required_bytes:
        raise OSError(
            f"insufficient free space for {required_bytes / (1024 ** 3):.2f} GiB artifact"
        )
    try:
        with temporary.open("wb", buffering=16 * 1024 * 1024) as destination:
            destination.write(struct.pack("<Q", len(header)))
            destination.write(header)
            for idx, layer_id in enumerate(moe_layers):
                source_prefix = expert_source.format(layer=layer_id)
                compile_per_expert_role(
                    destination,
                    tensors,
                    source_prefix,
                    "up_proj.weight",
                    expert_count,
                    intermediate_size,
                    hidden_size,
                    workers,
                )
                compile_per_expert_role(
                    destination,
                    tensors,
                    source_prefix,
                    "down_proj.weight",
                    expert_count,
                    hidden_size,
                    intermediate_size,
                    workers,
                )
                print(
                    f"compiled layer {idx + 1}/{len(moe_layers)} (layer {layer_id}) up/down",
                    flush=True,
                )
            destination.flush()
            os.fsync(destination.fileno())
        actual_bytes = temporary.stat().st_size
        if actual_bytes != required_bytes:
            raise ValueError(
                f"compiled artifact size mismatch: expected {required_bytes}, got {actual_bytes}"
            )
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()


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
    groups = columns // 32
    scales = np.empty((expert_count, rows, groups), dtype=np.uint8)
    if interleave_gate_up:
        intermediate = rows // 2
        row_order = np.empty(rows, dtype=np.int64)
        row_order[0::2] = np.arange(intermediate, dtype=np.int64)
        row_order[1::2] = intermediate + np.arange(
            intermediate,
            dtype=np.int64,
        )
    else:
        row_order = None

    def quantize_expert(expert_id: int) -> tuple[np.ndarray, np.ndarray]:
        blocks, expert_scales = quantize_mxfp4_rows(mapped[expert_id])
        if row_order is not None:
            blocks = np.ascontiguousarray(blocks[row_order])
            expert_scales = np.ascontiguousarray(expert_scales[row_order])
        return blocks, expert_scales

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        for expert_id, (blocks, expert_scales) in enumerate(
            executor.map(quantize_expert, range(expert_count))
        ):
            destination.write(blocks.tobytes(order="C"))
            scales[expert_id] = expert_scales
    destination.write(scales.tobytes(order="C"))
    del mapped


def compile_artifact(
    model: Path,
    output: Path,
    tensors: dict[str, TensorRange],
    header: bytes,
    layer_count: int,
    mtp_layer_count: int,
    expert_count: int,
    hidden_size: int,
    intermediate_size: int,
    workers: int,
    overwrite: bool,
    expert_source: str,
    interleave_gate_up: bool,
) -> None:
    if output.exists() and not overwrite:
        raise FileExistsError(
            f"artifact already exists (pass --overwrite to replace it): {output}"
        )
    temporary = output.with_name(output.name + ".tmp")
    if temporary.exists():
        temporary.unlink()
    expected_data_bytes = (layer_count + mtp_layer_count) * expert_count * (
        intermediate_size * 2 * hidden_size * 17 // 32
        + hidden_size * intermediate_size * 17 // 32
    )
    required_bytes = 8 + len(header) + expected_data_bytes
    if shutil.disk_usage(output.parent).free < required_bytes:
        raise OSError(
            f"insufficient free space for {required_bytes / (1024 ** 3):.2f} GiB artifact"
        )

    try:
        with temporary.open("wb", buffering=16 * 1024 * 1024) as destination:
            destination.write(struct.pack("<Q", len(header)))
            destination.write(header)
            for layer_id in range(layer_count):
                source_prefix = expert_source.format(layer=layer_id)
                gate_up = required_source(
                    tensors,
                    source_prefix + "gate_up_proj",
                    (
                        expert_count,
                        intermediate_size * 2,
                        hidden_size,
                    ),
                )
                compile_bank(
                    destination,
                    gate_up,
                    expert_count,
                    intermediate_size * 2,
                    hidden_size,
                    workers,
                    interleave_gate_up,
                )
                print(
                    f"compiled layer {layer_id + 1}/{layer_count} gate/up",
                    flush=True,
                )
                down = required_source(
                    tensors,
                    source_prefix + "down_proj",
                    (
                        expert_count,
                        hidden_size,
                        intermediate_size,
                    ),
                )
                compile_bank(
                    destination,
                    down,
                    expert_count,
                    hidden_size,
                    intermediate_size,
                    workers,
                    False,
                )
                print(
                    f"compiled layer {layer_id + 1}/{layer_count} down",
                    flush=True,
                )
            for layer_id in range(mtp_layer_count):
                source_prefix = f"mtp.layers.{layer_id}.mlp.experts."
                gate_up = required_source(
                    tensors,
                    source_prefix + "gate_up_proj",
                    (
                        expert_count,
                        intermediate_size * 2,
                        hidden_size,
                    ),
                )
                compile_bank(
                    destination,
                    gate_up,
                    expert_count,
                    intermediate_size * 2,
                    hidden_size,
                    workers,
                    True,
                )
                print(
                    f"compiled MTP layer {layer_id + 1}/"
                    f"{mtp_layer_count} gate/up",
                    flush=True,
                )
                down = required_source(
                    tensors,
                    source_prefix + "down_proj",
                    (
                        expert_count,
                        hidden_size,
                        intermediate_size,
                    ),
                )
                compile_bank(
                    destination,
                    down,
                    expert_count,
                    hidden_size,
                    intermediate_size,
                    workers,
                    False,
                )
                print(
                    f"compiled MTP layer {layer_id + 1}/"
                    f"{mtp_layer_count} down",
                    flush=True,
                )
            destination.flush()
            os.fsync(destination.fileno())
        actual_bytes = temporary.stat().st_size
        if actual_bytes != required_bytes:
            raise ValueError(
                f"compiled artifact size mismatch: expected {required_bytes}, got {actual_bytes}"
            )
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()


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
        with config_path.open("r", encoding="utf-8") as stream:
            config = json.load(stream)
        global ARTIFACT_NAME, ARTIFACT_PREFIX, ARTIFACT_FORMAT
        global ARTIFACT_IDENTITY, ARTIFACT_SCOPE, ARTIFACT_MODEL_TYPE
        model_type = config.get("model_type")
        family = FAMILIES.get(model_type)
        if family is None:
            raise ValueError(
                "the compiler requires an official routed-Expert BF16 package"
            )
        ARTIFACT_NAME = family["name"]
        ARTIFACT_PREFIX = family["prefix"]
        ARTIFACT_FORMAT = family["format"]
        ARTIFACT_IDENTITY = family["identity"]
        ARTIFACT_SCOPE = family["scope"]
        ARTIFACT_MODEL_TYPE = model_type
        if model_type == "nemotron_h":
            pattern = config["hybrid_override_pattern"]
            if not isinstance(pattern, str):
                raise ValueError("config.json is missing hybrid_override_pattern")
            moe_layers = [idx for idx, ch in enumerate(pattern) if ch == "E"]
            expert_count = int(config["n_routed_experts"])
            hidden_size = int(config["hidden_size"])
            intermediate_size = int(config["moe_intermediate_size"])
            if (
                not moe_layers
                or expert_count <= 0
                or hidden_size <= 0
                or intermediate_size <= 0
                or hidden_size % 32
                or intermediate_size % 32
            ):
                raise ValueError("unsupported nemotron_h routed Expert dimensions")
            output = model / ARTIFACT_NAME
            tensors = scan_tensors(model, output)
            hash_target = index_path if index_path.is_file() else (model / "model.safetensors")
            if not hash_target.is_file():
                hash_target = config_path
            config_fnv1a64 = fnv1a64_file(config_path)
            index_fnv1a64 = fnv1a64_file(hash_target)
            identity = (
                f"{ARTIFACT_PREFIX}.identity.{ARTIFACT_IDENTITY}."
                f"{len(moe_layers)}.0.{expert_count}."
                f"{hidden_size}.{intermediate_size}."
                f"{config_fnv1a64:016x}.{index_fnv1a64:016x}"
            )
            plan = [ArtifactTensor(name=identity, shape=(0,), byte_count=0)]
            for layer_id in moe_layers:
                prefix = f"{ARTIFACT_PREFIX}.layers.{layer_id}.experts."
                for role, rows, columns in (
                    ("up", intermediate_size, hidden_size),
                    ("down", hidden_size, intermediate_size),
                ):
                    groups = columns // 32
                    block_shape = (expert_count, rows, groups, 16)
                    scale_shape = (expert_count, rows, groups)
                    plan.append(
                        ArtifactTensor(
                            name=prefix + role + ".blocks",
                            shape=block_shape,
                            byte_count=math.prod(block_shape),
                        )
                    )
                    plan.append(
                        ArtifactTensor(
                            name=prefix + role + ".scales",
                            shape=scale_shape,
                            byte_count=math.prod(scale_shape),
                        )
                    )
            header = encode_header(
                plan,
                sha256_file(config_path),
                sha256_file(hash_target),
                config_fnv1a64,
                index_fnv1a64,
            )
            artifact_bytes = 8 + len(header) + sum(tensor.byte_count for tensor in plan)
            print(
                f"compiling {len(moe_layers) * expert_count} "
                f"Nemotron-H routed Experts into {artifact_bytes / (1024 ** 3):.2f} GiB at {output}",
                flush=True,
            )
            compile_nemotron_h_artifact(
                model,
                output,
                tensors,
                header,
                moe_layers,
                expert_count,
                hidden_size,
                intermediate_size,
                arguments.workers,
                arguments.overwrite,
                family["expert_source"],
            )
            print(f"compiled {family['label']} MXFP4 artifact: {output}", flush=True)
            return 0

        text_config = config.get("text_config")
        if not isinstance(text_config, dict):
            raise ValueError("config.json is missing text_config")
        layer_count = int(text_config["num_hidden_layers"])
        mtp_layer_count = int(text_config.get("mtp_num_hidden_layers", 0))
        expert_count = int(text_config["num_experts"])
        hidden_size = int(text_config["hidden_size"])
        intermediate_size = int(text_config["moe_intermediate_size"])
        if family["mtp"]:
            if (
                mtp_layer_count != 1
                or bool(text_config.get("mtp_use_dedicated_embeddings", True))
            ):
                raise ValueError("unsupported Qwen MTP routed Expert layout")
        else:
            mtp_layer_count = 0
        if (
            layer_count <= 0
            or expert_count <= 0
            or hidden_size <= 0
            or intermediate_size <= 0
            or hidden_size % 32
            or intermediate_size % 32
        ):
            raise ValueError("unsupported routed Expert dimensions")

        output = model / ARTIFACT_NAME
        tensors = scan_tensors(model, output)
        config_fnv1a64 = fnv1a64_file(config_path)
        index_fnv1a64 = fnv1a64_file(index_path)
        plan = artifact_tensor_plan(
            layer_count,
            mtp_layer_count,
            expert_count,
            hidden_size,
            intermediate_size,
            config_fnv1a64,
            index_fnv1a64,
        )
        header = encode_header(
            plan,
            sha256_file(config_path),
            sha256_file(index_path),
            config_fnv1a64,
            index_fnv1a64,
        )
        artifact_bytes = 8 + len(header) + sum(
            tensor.byte_count for tensor in plan
        )
        print(
            f"compiling {(layer_count + mtp_layer_count) * expert_count} "
            f"routed Experts "
            f"into {artifact_bytes / (1024 ** 3):.2f} GiB at {output}",
            flush=True,
        )
        compile_artifact(
            model,
            output,
            tensors,
            header,
            layer_count,
            mtp_layer_count,
            expert_count,
            hidden_size,
            intermediate_size,
            arguments.workers,
            arguments.overwrite,
            family["expert_source"],
            family["interleave_gate_up"],
        )
        print(f"compiled {family['label']} MXFP4 artifact: {output}", flush=True)
        return 0
    except (
        FileExistsError,
        KeyError,
        OSError,
        TypeError,
        ValueError,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
