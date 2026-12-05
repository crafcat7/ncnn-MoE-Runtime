#!/usr/bin/env python3
"""Lightweight L24SQ-ViT image tokenizer/decoder wrapper and multimodal utilities."""

from __future__ import annotations

import gc
import json
import mmap
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

try:
    from PIL import Image, ImageOps
except ImportError:  # pragma: no cover - optional runtime guard
    Image = None  # type: ignore[assignment]
    ImageOps = None  # type: ignore[assignment]

from tools.safetensors_header import read_safetensors_header
from tools.worker_client import VisionMeta


NEMOTRON_IMAGE_SYSTEM_PROMPT = (
    "Generate an image matching the requested resolution by detailing the color, "
    "quantity, text, shape, size, texture, spatial relationships of the objects "
    "and background."
)

RECOMMENDED_IMAGE_SIZES = ("1024x1024", "1184x880", "1248x832", "880x1184")
DEFAULT_IMAGE_SIZE = (1024, 1024)


class VisionError(RuntimeError):
    """Error during image preprocessing, token extraction, or L24SQ-ViT execution."""


@dataclass(frozen=True)
class EncodedImage:
    height: int
    width: int
    codes: tuple[int, ...]

    def to_message_part(self) -> dict[str, Any]:
        return {
            "type": "image",
            "height": self.height,
            "width": self.width,
            "codes": list(self.codes),
        }


@dataclass(frozen=True)
class ExtractedImageBlock:
    height: int
    width: int
    codes: tuple[int, ...]
    repaired: bool = False
    repair_note: str = ""


def parse_image_size(spec: str) -> tuple[int, int]:
    match = re.fullmatch(r"\s*(\d+)\s*[xX×,]\s*(\d+)\s*", spec)
    if match is None:
        raise ValueError(f"invalid image size {spec!r}; expected WIDTHxHEIGHT (e.g. 1024x1024)")
    width, height = int(match.group(1)), int(match.group(2))
    if width <= 0 or height <= 0 or width % 16 != 0 or height % 16 != 0:
        raise ValueError(f"image size {width}x{height} must be positive multiples of 16")
    return width, height


def image_generation_budget(width: int, height: int, margin: int = 32) -> int:
    return (width // 16) * (height // 16) + (height // 16) + margin


def inspect_safetensors_header(path: Path) -> tuple[int, dict[str, dict[str, Any]]]:
    """Read only the JSON header of a Safetensors file without mapping payloads."""
    try:
        header, data_start = read_safetensors_header(path)
    except ValueError as error:
        raise VisionError(str(error)) from error
    tensors = {name: info for name, info in header.items() if name != "__metadata__" and isinstance(info, dict)}
    return data_start, tensors


def _require_pillow() -> Any:
    if Image is None:
        raise VisionError("Pillow is required for image I/O (`pip install pillow`)")
    return Image


def _require_numpy() -> Any:
    """Import NumPy on demand so text-only CLI commands do not require it."""
    try:
        import numpy as np
    except ImportError as error:
        raise VisionError("NumPy is required for image preprocessing (`pip install numpy`)") from error
    return np


def prepare_image_pixels(
    image_path: Path,
    *,
    max_side: int = 1024,
    divisor: int = 16,
    zero_mean: bool = True,
) -> tuple[Any, int, int]:
    """Load an image, normalize orientation/RGB, cap max dimension, and replicate-pad to divisor."""
    pil_image = _require_pillow()
    np = _require_numpy()
    path = Path(image_path).expanduser()
    if not path.is_file():
        raise VisionError(f"image file does not exist: {path}")

    with pil_image.open(path) as handle:
        img = ImageOps.exif_transpose(handle) if ImageOps is not None else handle
        if img.mode != "RGB":
            img = img.convert("RGB")
        orig_w, orig_h = img.size
        if max_side > 0 and max(orig_w, orig_h) > max_side:
            scale = max_side / float(max(orig_w, orig_h))
            new_w = max(divisor, int(round(orig_w * scale)))
            new_h = max(divisor, int(round(orig_h * scale)))
            resampling = getattr(pil_image, "Resampling", pil_image).LANCZOS
            img = img.resize((new_w, new_h), resampling)
        arr = np.asarray(img, dtype=np.float32) / 255.0

    h, w, _ = arr.shape
    pad_h = (divisor - h % divisor) % divisor
    pad_w = (divisor - w % divisor) % divisor
    if pad_h or pad_w:
        arr = np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    if zero_mean:
        arr = arr * 2.0 - 1.0
    chw = np.transpose(arr, (2, 0, 1)).copy()
    return chw, int(chw.shape[1]), int(chw.shape[2])


def extract_image_blocks(
    token_ids: Sequence[int],
    vision: VisionMeta,
    *,
    expected_size: tuple[int, int] | None = None,
    header_size: tuple[int, int] | None = None,
    repair: bool = False,
) -> list[ExtractedImageBlock]:
    """Extract and validate one or more <|img_start|>...<|img_end|> image blocks.

    Strict mode requires every ``<|vis_row|>`` row to hold the same number of
    visual tokens and to match the announced header or expected size. Repair
    mode rebuilds grids whose flat token count matches a known grid and pads or
    truncates a rectangular grid to the expected size.

    Args:
        token_ids: Generated token IDs.
        vision: Visual token metadata reported by the worker.
        expected_size: Requested (width, height) for generation.
        header_size: (width, height) parsed from the model's size header.
        repair: Rebuild mismatched grids instead of rejecting them.

    Returns:
        Extracted image blocks in generation order.
    """
    if not vision.enabled:
        raise VisionError("model does not expose visual token metadata")

    blocks: list[ExtractedImageBlock] = []
    index = 0
    total = len(token_ids)
    while index < total:
        if token_ids[index] != vision.img_start_id:
            index += 1
            continue
        try:
            end = list(token_ids).index(vision.img_end_id, index + 1)
        except ValueError as error:
            partial_vis = sum(
                1 for tid in token_ids[index + 1 :] if vision.start_id <= tid < vision.start_id + vision.count
            )
            raise VisionError(f"incomplete image block (missing <|img_end|> after {partial_vis} visual tokens)") from error

        codes: list[int] = []
        row_lengths: list[int] = []
        current_length = 0
        saw_row_marker = False
        for tid in token_ids[index + 1 : end]:
            if tid == vision.vis_row_id:
                if saw_row_marker:
                    row_lengths.append(current_length)
                saw_row_marker = True
                current_length = 0
            elif vision.start_id <= tid < vision.start_id + vision.count:
                if not saw_row_marker:
                    raise VisionError("visual token appeared before the first <|vis_row|> marker")
                codes.append(tid - vision.start_id)
                current_length += 1
            elif saw_row_marker:
                raise VisionError(f"unexpected non-visual token {tid} inside image grid")
        if saw_row_marker:
            row_lengths.append(current_length)

        header_grid = None
        if header_size is not None and min(header_size) > 0 and header_size[0] % 16 == 0 and header_size[1] % 16 == 0:
            header_grid = (header_size[1] // 16, header_size[0] // 16)
        expected_grid: tuple[int, int] | None = None
        if expected_size is not None:
            if expected_size[0] % 16 != 0 or expected_size[1] % 16 != 0:
                raise VisionError(f"expected size {expected_size[0]}x{expected_size[1]} is not a multiple of 16")
            expected_grid = (expected_size[1] // 16, expected_size[0] // 16)
        rectangular = bool(row_lengths) and row_lengths[0] > 0 and all(
            length == row_lengths[0] for length in row_lengths
        )
        repaired = False
        repair_note = ""
        grid_h = grid_w = 0

        if rectangular:
            grid_h, grid_w = len(row_lengths), row_lengths[0]
            if header_grid is not None and header_grid != (grid_h, grid_w):
                if header_grid[0] * header_grid[1] == len(codes):
                    grid_h, grid_w = header_grid
                    repaired = True
                    repair_note = (
                        f"row markers disagreed with the header; rebuilt the "
                        f"{grid_w * 16}x{grid_h * 16} raster"
                    )
        else:
            if not repair:
                lengths = sorted({length for length in row_lengths}) if row_lengths else []
                raise VisionError(f"jagged visual token rows ({lengths}) inside image block")
            candidates = [candidate for candidate in (expected_grid, header_grid) if candidate is not None]
            chosen = next(
                (
                    candidate
                    for candidate in candidates
                    if candidate[0] > 0 and candidate[1] > 0 and candidate[0] * candidate[1] == len(codes)
                ),
                None,
            )
            if chosen is None:
                lengths = sorted({length for length in row_lengths}) if row_lengths else []
                raise VisionError(f"jagged visual token rows ({lengths}) inside image block")
            grid_h, grid_w = chosen
            repaired = True
            repair_note = f"jagged rows rebuilt from a {grid_w * 16}x{grid_h * 16} grid"

        if expected_grid is not None and (grid_h, grid_w) != expected_grid:
            expected_area = expected_grid[0] * expected_grid[1]
            if expected_area == len(codes):
                grid_h, grid_w = expected_grid
                repaired = True
                repair_note = f"rebuilt the raster from the requested {grid_w * 16}x{grid_h * 16} size"
            elif repair and grid_w == expected_grid[1] and abs(len(codes) - expected_area) <= expected_grid[1]:
                if not codes:
                    raise VisionError("image block contains an empty visual grid")
                if len(codes) > expected_area:
                    drift = f"truncated {len(codes) - expected_area}"
                    codes = codes[:expected_area]
                else:
                    drift = f"padded {expected_area - len(codes)}"
                    codes = codes + [codes[-1]] * (expected_area - len(codes))
                grid_h, grid_w = expected_grid
                repaired = True
                repair_note = f"repaired to the requested {grid_w * 16}x{grid_h * 16} size ({drift} tail tokens)"
            else:
                raise VisionError(
                    f"generated visual grid {grid_w * 16}x{grid_h * 16} does not match "
                    f"expected {expected_size[0]}x{expected_size[1]}"
                )

        if grid_h <= 0 or grid_w <= 0 or len(codes) != grid_h * grid_w:
            raise VisionError(f"image grid {grid_w}x{grid_h} does not hold {len(codes)} visual tokens")

        height, width = grid_h * 16, grid_w * 16
        blocks.append(
            ExtractedImageBlock(
                height=height,
                width=width,
                codes=tuple(codes),
                repaired=repaired,
                repair_note=repair_note,
            )
        )
        index = end + 1

    return blocks


def _require_torch() -> Any:
    try:
        import torch

        return torch
    except ImportError as error:
        raise VisionError(
            "PyTorch is required for L24SQ-ViT image encoding/decoding (`pip install torch pillow`)"
        ) from error


def _load_selective_tensors(path: Path, prefixes: tuple[str, ...], device: str, dtype: Any) -> dict[str, Any]:
    """Memory-map safetensors and load only keys matching prefixes (e.g. decoder-only or encoder-only)."""
    torch = _require_torch()
    dtype_map = {
        "F32": torch.float32,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
    }
    data_start, header = inspect_safetensors_header(path)
    state: dict[str, Any] = {}
    with path.open("rb") as stream:
        mm = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            mv = memoryview(mm)
            for key, info in header.items():
                if not any(key.startswith(prefix) for prefix in prefixes):
                    continue
                if key.startswith("decoder.distill_mlp."):
                    continue
                src_dtype = dtype_map.get(str(info.get("dtype", "")))
                if src_dtype is None:
                    raise VisionError(f"unsupported tensor dtype {info.get('dtype')!r} for {key}")
                begin, end = info["data_offsets"]
                shape = tuple(int(dim) for dim in info["shape"])
                tensor = torch.frombuffer(mv, dtype=src_dtype, count=int((end - begin) // torch.empty((), dtype=src_dtype).element_size()), offset=data_start + int(begin))
                tensor = tensor.reshape(shape).to(device=device, dtype=dtype, copy=True)
                state[key] = tensor
            mv.release()
        finally:
            mm.close()
    return state


def _build_l24sq_components(config: dict[str, Any]) -> Any:
    """Construct self-contained L24SQ-ViT encoder/decoder/quantizer modules matching modeling_l24sq_vit.py."""
    torch = _require_torch()
    import torch.nn as nn
    import torch.nn.functional as F

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: Any) -> Any:
            xf = x.float()
            normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
            return normed.to(dtype=x.dtype) * self.weight.to(dtype=x.dtype)

    class SwiGLUMLP(nn.Module):
        def __init__(self, dim: int, mlp_ratio: float = 4.0) -> None:
            super().__init__()
            raw_hidden = int(dim * mlp_ratio * 2 / 3)
            hidden = (raw_hidden + 63) // 64 * 64
            self.gate_proj = nn.Linear(dim, hidden, bias=False)
            self.up_proj = nn.Linear(dim, hidden, bias=False)
            self.down_proj = nn.Linear(hidden, dim, bias=False)

        def forward(self, x: Any) -> Any:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    def build_2d_rope(grid_h: int, grid_w: int, head_dim: int, theta: float, device: Any, dtype: Any) -> tuple[Any, Any]:
        dim_half = head_dim // 2
        dim_quarter = head_dim // 4
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim_quarter, device=device, dtype=torch.float32) * 2 / dim_half))
        angles_h = torch.outer(torch.arange(grid_h, device=device, dtype=torch.float32), inv_freq)
        angles_w = torch.outer(torch.arange(grid_w, device=device, dtype=torch.float32), inv_freq)
        angles_h = angles_h[:, None, :].expand(grid_h, grid_w, dim_quarter).reshape(-1, dim_quarter)
        angles_w = angles_w[None, :, :].expand(grid_h, grid_w, dim_quarter).reshape(-1, dim_quarter)
        emb_h = torch.cat([angles_h, angles_h], dim=-1)
        emb_w = torch.cat([angles_w, angles_w], dim=-1)
        return torch.cat([emb_h.cos(), emb_w.cos()], dim=-1).to(dtype), torch.cat([emb_h.sin(), emb_w.sin()], dim=-1).to(dtype)

    def rotate_half_2d(x: Any) -> Any:
        d = x.shape[-1]
        a1, a2 = x[..., : d // 2].chunk(2, dim=-1)
        b1, b2 = x[..., d // 2 :].chunk(2, dim=-1)
        return torch.cat([-a2, a1, -b2, b1], dim=-1)

    class SelfAttn(nn.Module):
        def __init__(self, dim: int, num_heads: int) -> None:
            super().__init__()
            self.num_heads = num_heads
            self.head_dim = dim // num_heads
            self.dim = dim
            self.q_proj = nn.Linear(dim, dim, bias=False)
            self.k_proj = nn.Linear(dim, dim, bias=False)
            self.v_proj = nn.Linear(dim, dim, bias=False)
            self.out_proj = nn.Linear(dim, dim, bias=False)

        def forward(self, x: Any, cos: Any, sin: Any) -> Any:
            n = x.shape[0]
            q = self.q_proj(x).reshape(n, self.num_heads, self.head_dim)
            k = self.k_proj(x).reshape(n, self.num_heads, self.head_dim)
            v = self.v_proj(x).reshape(n, self.num_heads, self.head_dim)
            c, s = cos[:, None, :].to(q.dtype), sin[:, None, :].to(q.dtype)
            q = q * c + rotate_half_2d(q) * s
            k = k * c + rotate_half_2d(k) * s
            out = F.scaled_dot_product_attention(
                q.transpose(0, 1).unsqueeze(0),
                k.transpose(0, 1).unsqueeze(0),
                v.transpose(0, 1).unsqueeze(0),
                dropout_p=0.0,
                is_causal=False,
            )
            return self.out_proj(out.squeeze(0).transpose(0, 1).reshape(n, self.dim))

    class ViTBlock(nn.Module):
        def __init__(self, dim: int, heads: int, mlp_ratio: float) -> None:
            super().__init__()
            self.norm1 = RMSNorm(dim)
            self.attn = SelfAttn(dim, heads)
            self.norm2 = RMSNorm(dim)
            self.mlp = SwiGLUMLP(dim, mlp_ratio)

        def forward(self, x: Any, cos: Any, sin: Any) -> Any:
            x = x + self.attn(self.norm1(x), cos, sin)
            return x + self.mlp(self.norm2(x))

    class Encoder(nn.Module):
        def __init__(self, patch: int, width: int, layers: int, heads: int, mlp_ratio: float, theta: float) -> None:
            super().__init__()
            self.head_dim = width // heads
            self.theta = theta
            self.patch_embed = nn.Conv2d(3, width, kernel_size=(patch, patch), stride=(patch, patch), bias=True)
            self.blocks = nn.ModuleList([ViTBlock(width, heads, mlp_ratio) for _ in range(layers)])
            self.norm = RMSNorm(width)

        def forward(self, chw_tensor: Any) -> tuple[Any, tuple[int, int]]:
            feat = self.patch_embed(chw_tensor.unsqueeze(0))
            _, width, gh, gw = feat.shape
            x = feat.squeeze(0).permute(1, 2, 0).reshape(gh * gw, width)
            cos, sin = build_2d_rope(gh, gw, self.head_dim, self.theta, x.device, x.dtype)
            for block in self.blocks:
                x = block(x, cos, sin)
            return self.norm(x), (gh, gw)

    class Decoder(nn.Module):
        def __init__(self, patch: int, width: int, layers: int, heads: int, mlp_ratio: float, use_ffn: bool, dim_ffn: int, theta: float) -> None:
            super().__init__()
            self.patch = patch
            self.head_dim = width // heads
            self.theta = theta
            self.blocks = nn.ModuleList([ViTBlock(width, heads, mlp_ratio) for _ in range(layers)])
            self.norm = RMSNorm(width)
            self.ffn = nn.Sequential(nn.Linear(width, dim_ffn), nn.Tanh()) if use_ffn else nn.Identity()
            in_feat = dim_ffn if use_ffn else width
            self.conv_out = nn.Linear(in_feat, 3 * patch * patch, bias=True)

        def forward(self, x: Any, grid_h: int, grid_w: int) -> Any:
            cos, sin = build_2d_rope(grid_h, grid_w, self.head_dim, self.theta, x.device, x.dtype)
            for block in self.blocks:
                x = block(x, cos, sin)
            x = self.conv_out(self.ffn(self.norm(x)))
            p = self.patch
            return x.view(grid_h, grid_w, 3, p, p).permute(2, 0, 3, 1, 4).reshape(3, grid_h * p, grid_w * p)

    class Quantizer(nn.Module):
        def __init__(self, n_embed: int, embed_dim: int, l2_norm: bool) -> None:
            super().__init__()
            self.l2_norm = l2_norm
            self.embedding = nn.Embedding(n_embed, embed_dim)

        def encode(self, z: Any, chunk_size: int = 2048) -> Any:
            if self.l2_norm:
                zn = F.normalize(z.float(), dim=-1)
                cb = F.normalize(self.embedding.weight.float(), dim=-1)
                parts = [torch.argmax(zn[i : i + chunk_size] @ cb.t(), dim=1) for i in range(0, zn.shape[0], chunk_size)]
                return torch.cat(parts, dim=0)
            cb = self.embedding.weight.float()
            cb_sq = (cb ** 2).sum(dim=1)
            zf = z.float()
            parts = [
                torch.argmin((zf[i : i + chunk_size] ** 2).sum(dim=1, keepdim=True) + cb_sq - 2 * (zf[i : i + chunk_size] @ cb.t()), dim=1)
                for i in range(0, zf.shape[0], chunk_size)
            ]
            return torch.cat(parts, dim=0)

        def lookup(self, indices: Any) -> Any:
            zq = self.embedding(indices)
            return F.normalize(zq, dim=-1) if self.l2_norm else zq

    class FullModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            patch = int(config.get("patch_size", 16))
            width = int(config.get("width", 1024))
            layers = int(config.get("layers", 24))
            heads = int(config.get("heads", 16))
            mlp_ratio = float(config.get("mlp_ratio", 4.0))
            theta = float(config.get("vit_rope_theta", 10000.0))
            self.encoder = Encoder(patch, width, layers, heads, mlp_ratio, theta)
            self.decoder = Decoder(
                patch,
                width,
                layers,
                heads,
                mlp_ratio,
                bool(config.get("use_ffn_output", True)),
                int(config.get("dim_ffn_output", 3072)),
                theta,
            )
            self.quantize = Quantizer(
                int(config.get("n_embed", 196560)),
                int(config.get("embed_dim", 24)),
                bool(config.get("l2_norm", True)),
            )
            self.quant_embed = nn.Linear(width, int(config.get("embed_dim", 24)))
            self.post_quant_embed = nn.Linear(int(config.get("embed_dim", 24)), width)

    return FullModel()


class L24SQVisionTokenizer:
    """Lazy-loading, memory-managed PyTorch wrapper around L24SQ-ViT."""

    def __init__(self, tokenizer_dir: Path, *, device: str = "auto", offload: bool = True) -> None:
        self.dir = Path(tokenizer_dir).resolve()
        self.config_path = self.dir / "config.json"
        self.weights_path = self.dir / "model.safetensors"
        if not self.config_path.is_file() or not self.weights_path.is_file():
            raise VisionError(f"missing L24SQ-ViT assets under {self.dir}")
        self.config = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.device_pref = device
        self.offload = offload
        self._model: Any = None
        self._loaded_parts: set[str] = set()

    def _resolve_device(self) -> tuple[str, Any]:
        torch = _require_torch()
        pref = self.device_pref.lower()
        if pref == "auto":
            pref = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if pref.startswith("cuda") else torch.float32
        return pref, dtype

    def _ensure_loaded(self, need: set[str]) -> tuple[Any, str, Any]:
        torch = _require_torch()
        device, dtype = self._resolve_device()
        if self._model is None:
            self._model = _build_l24sq_components(self.config)
            self._model.eval()
        missing = need - self._loaded_parts
        if missing:
            prefixes = tuple(f"{name}." for name in sorted(missing))
            tensors = _load_selective_tensors(self.weights_path, prefixes, device, dtype)
            self._model.load_state_dict(tensors, strict=False)
            self._loaded_parts.update(missing)
        self._model.to(device=device, dtype=dtype)
        return self._model, device, dtype

    def unload(self) -> None:
        if self._model is None:
            return
        self._model = None
        self._loaded_parts.clear()
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def encode_image(self, image_path: Path, *, max_side: int = 1024) -> EncodedImage:
        torch = _require_torch()
        zero_mean = bool(self.config.get("zero_mean", True))
        divisor = int(self.config.get("size_divisor", 16))
        chw, height, width = prepare_image_pixels(image_path, max_side=max_side, divisor=divisor, zero_mean=zero_mean)
        try:
            model, device, dtype = self._ensure_loaded({"encoder", "quant_embed", "quantize"})
            tensor = torch.from_numpy(chw).to(device=device, dtype=dtype)
            with torch.inference_mode():
                hidden, (gh, gw) = model.encoder(tensor)
                z = model.quant_embed(hidden)
                indices = model.quantize.encode(z).cpu().tolist()
            return EncodedImage(height=gh * 16, width=gw * 16, codes=tuple(int(i) for i in indices))
        finally:
            if self.offload:
                self.unload()

    def decode_codes(self, codes: Sequence[int], height: int, width: int) -> Any:
        torch = _require_torch()
        pil_image = _require_pillow()
        grid_h, grid_w = height // 16, width // 16
        if len(codes) != grid_h * grid_w:
            raise VisionError(f"code count {len(codes)} does not match grid {grid_w}x{grid_h}")
        lo, hi = self.config.get("clamp_range", [-1.0, 1.0])
        try:
            model, device, dtype = self._ensure_loaded({"quantize", "post_quant_embed", "decoder"})
            indices = torch.tensor(list(codes), dtype=torch.long, device=device)
            with torch.inference_mode():
                quant = model.quantize.lookup(indices).to(dtype=dtype)
                hidden = model.post_quant_embed(quant)
                decoded = model.decoder(hidden, grid_h, grid_w).float().clamp(float(lo), float(hi))
            pixels = ((decoded + 1.0) * 0.5 * 255.0).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
            return pil_image.fromarray(pixels)
        finally:
            if self.offload:
                self.unload()
