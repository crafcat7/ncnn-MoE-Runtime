#!/usr/bin/env python3
"""Unit tests for the Python container converters used by the TUI."""

from __future__ import annotations

import contextlib
import importlib.util
import math
import os
import shutil
import struct
import sys
import tempfile
import unittest
import uuid
import wave
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tools.multimodal import build_audio_part, build_video_part, cleanup_paths  # noqa: E402

HAS_PIL = importlib.util.find_spec("PIL") is not None
TEMP_ROOT = Path(os.environ.get("NCNN_MOE_TEST_TMP", tempfile.gettempdir()))


@contextlib.contextmanager
def temp_dir():
    directory = TEMP_ROOT / f"ncnn-moe-media-{uuid.uuid4().hex}"
    directory.mkdir(parents=True)
    try:
        yield directory
    finally:
        shutil.rmtree(directory, ignore_errors=True)


@unittest.skipUnless(HAS_PIL, "Pillow is required for media conversion tests")
class MultimodalConversionTest(unittest.TestCase):
    def test_video_frame_sampling_and_cleanup(self) -> None:
        from PIL import Image

        with temp_dir() as root:
            gif_in = root / "clip.gif"
            frames = [Image.new("RGB", (16, 16), (offset * 20, 0, 0)) for offset in range(3)]
            frames[0].save(gif_in, save_all=True, append_images=frames[1:], loop=0)
            part, created = build_video_part(gif_in, root / "out", max_frames=2)
            self.assertEqual(part["type"], "video")
            self.assertEqual(len(part["paths"]), 2)
            for path in part["paths"]:
                self.assertEqual(Path(path).suffix.lower(), ".bmp")
            cleanup_paths(created)
            self.assertFalse(any(Path(path).exists() for path in part["paths"]))

    def test_pcm_wav_passthrough(self) -> None:
        with temp_dir() as root:
            wav_in = root / "tone.wav"
            sample_rate = 16000
            samples = [int(12000 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate))
                       for i in range(sample_rate // 10)]
            with wave.open(str(wav_in), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(sample_rate)
                handle.writeframes(struct.pack(f"<{len(samples)}h", *samples))
            part, created = build_audio_part(wav_in, root / "out")
            self.assertEqual(part["type"], "audio")
            self.assertEqual(Path(part["path"]), wav_in.resolve())
            self.assertEqual(created, [])


if __name__ == "__main__":
    unittest.main()
