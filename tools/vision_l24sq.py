#!/usr/bin/env python3
"""Grid, resolution, and token-stream helpers for L24SQ-ViT discrete image generation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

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
    """Return the decode-token budget that closes one WxH visual grid."""
    return (width // 16) * (height // 16) + (height // 16) + margin


def image_grid(width: int, height: int) -> tuple[int, int]:
    """Return the (grid_h, grid_w) visual-token grid of a WxH image."""
    return height // 16, width // 16


def parse_size_header(raw_text: str) -> tuple[int, int] | None:
    """Parse the model's ``height=H width=W`` header into (width, height)."""
    match = re.search(r"height\s*=\s*(\d+)\s+width\s*=\s*(\d+)", raw_text)
    if match is None:
        return None
    return int(match.group(2)), int(match.group(1))


def extract_image_blocks(
    token_ids: Sequence[int],
    vision: VisionMeta,
    *,
    expected_size: tuple[int, int] | None = None,
    header_size: tuple[int, int] | None = None,
    repair: bool = False,
) -> list[ExtractedImageBlock]:
    """Extract and validate one or more <|img_start|>...<|img_end|> image blocks."""
    if not vision.enabled:
        raise VisionError("model does not expose visual token metadata")

    def jagged_error(row_lengths: list[int]) -> VisionError:
        lengths = sorted(set(row_lengths)) if row_lengths else []
        return VisionError(f"jagged visual token rows ({lengths}) inside image block")

    header_grid = None
    if header_size is not None and min(header_size) > 0 and not (header_size[0] % 16 or header_size[1] % 16):
        header_grid = image_grid(*header_size)
    expected_grid = None
    if expected_size is not None:
        if expected_size[0] % 16 or expected_size[1] % 16:
            raise VisionError(f"expected size {expected_size[0]}x{expected_size[1]} is not a multiple of 16")
        expected_grid = image_grid(*expected_size)

    tokens = list(token_ids)
    vis_end = vision.start_id + vision.count
    blocks: list[ExtractedImageBlock] = []
    index = 0
    while True:
        try:
            start = tokens.index(vision.img_start_id, index)
        except ValueError:
            return blocks
        try:
            end = tokens.index(vision.img_end_id, start + 1)
        except ValueError as error:
            partial = sum(vision.start_id <= tid < vis_end for tid in tokens[start + 1 :])
            raise VisionError(f"incomplete image block (missing <|img_end|> after {partial} visual tokens)") from error

        codes: list[int] = []
        row_lengths: list[int] = []
        current = 0
        saw_row = False
        for tid in tokens[start + 1 : end]:
            if tid == vision.vis_row_id:
                if saw_row:
                    row_lengths.append(current)
                saw_row, current = True, 0
            elif vision.start_id <= tid < vis_end:
                if not saw_row:
                    raise VisionError("visual token appeared before the first <|vis_row|> marker")
                codes.append(tid - vision.start_id)
                current += 1
            elif saw_row:
                raise VisionError(f"unexpected non-visual token {tid} inside image grid")
        if saw_row:
            row_lengths.append(current)

        repaired, note = False, ""
        if row_lengths and row_lengths[0] > 0 and len(set(row_lengths)) == 1:
            grid_h, grid_w = len(row_lengths), row_lengths[0]
            if header_grid is not None and header_grid != (grid_h, grid_w) and header_grid[0] * header_grid[1] == len(codes):
                grid_h, grid_w = header_grid
                repaired, note = True, f"row markers disagreed with the header; rebuilt the {grid_w * 16}x{grid_h * 16} raster"
        elif not repair:
            raise jagged_error(row_lengths)
        else:
            chosen = next(
                (grid for grid in (expected_grid, header_grid)
                 if grid is not None and grid[0] > 0 and grid[1] > 0 and grid[0] * grid[1] == len(codes)),
                None,
            )
            if chosen is None:
                raise jagged_error(row_lengths)
            grid_h, grid_w = chosen
            repaired, note = True, f"jagged rows rebuilt from a {grid_w * 16}x{grid_h * 16} grid"

        if expected_grid is not None and (grid_h, grid_w) != expected_grid:
            expected_area = expected_grid[0] * expected_grid[1]
            delta = len(codes) - expected_area
            if delta == 0:
                grid_h, grid_w = expected_grid
                repaired, note = True, f"rebuilt the raster from the requested {grid_w * 16}x{grid_h * 16} size"
            elif not (repair and grid_w == expected_grid[1] and abs(delta) <= expected_grid[1]):
                raise VisionError(
                    f"generated visual grid {grid_w * 16}x{grid_h * 16} does not match "
                    f"expected {expected_size[0]}x{expected_size[1]}"
                )
            else:
                if not codes:
                    raise VisionError("image block contains an empty visual grid")
                codes = codes[:expected_area] if delta > 0 else codes + [codes[-1]] * -delta
                grid_h, grid_w = expected_grid
                drift = f"{'truncated' if delta > 0 else 'padded'} {abs(delta)}"
                repaired, note = True, f"repaired to the requested {grid_w * 16}x{grid_h * 16} size ({drift} tail tokens)"

        if grid_h <= 0 or grid_w <= 0 or len(codes) != grid_h * grid_w:
            raise VisionError(f"image grid {grid_w}x{grid_h} does not hold {len(codes)} visual tokens")
        blocks.append(ExtractedImageBlock(grid_h * 16, grid_w * 16, tuple(codes), repaired, note))
        index = end + 1
