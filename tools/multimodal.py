#!/usr/bin/env python3
"""Container conversion helpers (BMP / PCM WAV / PNG) used by the TUI."""

from __future__ import annotations

import shutil
import subprocess
import time
import wave
from pathlib import Path
from typing import Any

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def _require_pillow() -> tuple[Any, Any, Any]:
    try:
        from PIL import Image, ImageOps, ImageSequence

        return Image, ImageOps, ImageSequence
    except ImportError as error:
        raise RuntimeError("Pillow is required for image conversion (`pip install pillow`)") from error


def _unique_path(out_dir: Path, stem: str, suffix: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Keep staged names ASCII so native worker file APIs never depend on the
    # host code page; non-ASCII source names still work through Pillow.
    safe = "".join(ch if ch.isascii() and (ch.isalnum() or ch in "-_") else "_" for ch in stem)
    safe = safe.strip("_")[:48] or "media"
    return out_dir / f"{safe}_{time.time_ns()}{suffix}"


def _save_rgb_bmp(img: Any, ImageOps: Any, dst: Path) -> Path:
    rgb = ImageOps.exif_transpose(img).convert("RGB")
    dst.parent.mkdir(parents=True, exist_ok=True)
    rgb.save(dst, format="BMP")
    return dst


def image_to_bmp(path: Path, out_dir: Path) -> Path:
    """Convert any image readable by Pillow into an uncompressed 24-bit BMP."""
    Image, ImageOps, _ = _require_pillow()
    src = Path(path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"image file does not exist: {src}")
    dst = _unique_path(out_dir, src.stem, ".bmp")
    with Image.open(src) as handle:
        return _save_rgb_bmp(handle, ImageOps, dst)


def _sample_indices(total: int, max_frames: int) -> list[int]:
    if total <= max_frames:
        return list(range(total))
    return sorted({int(i * (total - 1) / max(1, max_frames - 1)) for i in range(max_frames)})


def video_to_bmps(path: Path, out_dir: Path, *, max_frames: int = 16) -> list[Path]:
    """Convert a frame directory, animated image, or video container into BMP frames."""
    src = Path(path).expanduser().resolve()
    if max_frames <= 0:
        raise ValueError("max_frames must be positive")
    if src.is_dir():
        files = sorted(p for p in src.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS)
        if not files:
            raise ValueError(f"no image frames found in directory: {src}")
        return [image_to_bmp(files[i], out_dir) for i in _sample_indices(len(files), max_frames)]

    if not src.is_file():
        raise FileNotFoundError(f"video path does not exist: {src}")

    Image, ImageOps, ImageSequence = _require_pillow()
    if src.suffix.lower() in {".gif", ".apng", ".webp"}:
        out: list[Path] = []
        with Image.open(src) as handle:
            n_frames = getattr(handle, "n_frames", 1)
            wanted = set(_sample_indices(max(1, n_frames), max_frames))
            for idx, frame in enumerate(ImageSequence.Iterator(handle)):
                if idx in wanted:
                    out.append(_save_rgb_bmp(frame, ImageOps, _unique_path(out_dir, f"{src.stem}_{idx:04d}", ".bmp")))
        if out:
            return out

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(f"ffmpeg is required to decode video containers ({src.name})")
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{src.stem}_{time.time_ns()}"
    pattern = out_dir / f"{prefix}_%04d.bmp"
    subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-i", str(src), "-frames:v", str(max_frames), str(pattern)],
        check=True,
    )
    frames = sorted(out_dir.glob(f"{prefix}_*.bmp"))
    if not frames:
        raise RuntimeError(f"ffmpeg produced no frames for: {src}")
    return frames


def audio_to_wav(path: Path, out_dir: Path, *, sample_rate: int = 16000) -> Path:
    """Return a 16-bit PCM WAV path directly or transcode non-PCM audio via ffmpeg."""
    src = Path(path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"audio file does not exist: {src}")
    if src.suffix.lower() == ".wav":
        with wave.open(str(src), "rb") as handle:
            if handle.getcomptype() == "NONE" and handle.getsampwidth() == 2 and handle.getnframes() > 0:
                return src

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(f"ffmpeg is required to convert non-16bit-PCM audio ({src.name}) to WAV")
    dst = _unique_path(out_dir, src.stem, ".wav")
    subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-i", str(src), "-ac", "1", "-ar", str(sample_rate), "-sample_fmt", "s16", str(dst)],
        check=True,
    )
    return dst


def bmp_to_png(bmp_path: Path, png_path: Path) -> Any:
    """Convert a runtime-decoded BMP file into PNG for display/export."""
    Image, _, _ = _require_pillow()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(bmp_path) as handle:
        img = handle.convert("RGB")
        img.save(png_path, format="PNG")
        return img


def build_image_part(path: Path, out_dir: Path) -> tuple[dict[str, Any], list[Path]]:
    """Build a worker image message part backed by an uncompressed BMP file."""
    bmp = image_to_bmp(path, out_dir)
    return {"type": "image", "path": str(bmp)}, [bmp]


def build_video_part(path: Path, out_dir: Path, *, max_frames: int = 16) -> tuple[dict[str, Any], list[Path]]:
    """Build a worker video message part backed by uncompressed BMP frame files."""
    bmps = video_to_bmps(path, out_dir, max_frames=max_frames)
    return {"type": "video", "paths": [str(p) for p in bmps]}, bmps


def build_audio_part(path: Path, out_dir: Path) -> tuple[dict[str, Any], list[Path]]:
    """Build a worker audio message part backed by a 16-bit PCM WAV file."""
    src = Path(path).expanduser().resolve()
    wav = audio_to_wav(src, out_dir)
    return {"type": "audio", "path": str(wav)}, [] if wav == src else [wav]


def cleanup_paths(paths: list[Path]) -> None:
    """Remove temporary converted BMP/WAV files created for worker requests."""
    for item in paths:
        try:
            item.unlink(missing_ok=True)
        except OSError:
            pass
