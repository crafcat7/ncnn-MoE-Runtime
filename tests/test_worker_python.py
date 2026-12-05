#!/usr/bin/env python3
"""Unit tests for the Python CLI/TUI helpers.

Covers Python-owned behavior only: CLI argument resolution, model profiles,
session persistence, NDJSON client framing against a fake worker, and visual
grid extraction. Native model numerics live in the C++ test suite.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TEMP_ROOT = Path(os.environ.get("NCNN_MOE_TEST_TMP", tempfile.gettempdir()))
TEMP_ROOT.mkdir(parents=True, exist_ok=True)


def _temp_dir(prefix: str = "ncnn-moe-test-") -> Path:
    directory = TEMP_ROOT / f"{prefix}{uuid.uuid4().hex}"
    directory.mkdir()
    return directory


@contextlib.contextmanager
def _temp_dir_context(prefix: str = "ncnn-moe-test-"):
    directory = _temp_dir(prefix)
    try:
        yield directory
    finally:
        shutil.rmtree(directory, ignore_errors=True)

from tools import ncnn_moe
from tools.vision_l24sq import VisionError, extract_image_blocks, parse_image_size
from tools.worker_client import AdapterError, ModelProfile, SessionStore, VisionMeta, WorkerClient, WorkerError

FAKE_WORKER = '''\
"""Minimal NDJSON v3 worker used by the Python client tests."""
import json
import sys


def _send(payload):
    print(json.dumps(payload), flush=True)


mode = sys.argv[1].rsplit("__", 1)[-1]
protocol = "ncnn-moe-v2" if mode == "badproto" else "ncnn-moe-v3"
_send({"e": "ready", "protocol": protocol, "model": {"model_type": "fake"}})
for line in sys.stdin:
    request = json.loads(line)
    op = request.get("op")
    if op == "shutdown":
        _send({"e": "shutdown"})
        break
    if mode == "error":
        _send({"e": "error", "code": "fake_error", "message": "deliberate failure"})
        continue
    if op == "create_session":
        _send({"e": "session_created", "session_id": request.get("session_id", "")})
    elif op == "compact":
        _send({"e": "compacted", "seq": 3})
    elif op == "reset":
        _send({"e": "reset"})
    elif op == "generate":
        _send({"e": "t", "id": 5, "s": "hi"})
        _send({"e": "v", "ids": [7, 8]})
        if mode == "cancel":
            for pending in sys.stdin:
                if json.loads(pending).get("op") == "cancel":
                    _send({"e": "done", "ok": True})
                    break
            break
        _send({"e": "done", "ok": True, "stop": "max_tokens"})
'''


def _vision_meta() -> VisionMeta:
    return VisionMeta(start_id=1000, count=500, img_start_id=1, img_end_id=2, vis_row_id=3)


def _write_model(root: Path, config: dict) -> Path:
    model = root / "model"
    model.mkdir(parents=True)
    (model / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return model


class WorkerClientTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = _temp_dir()
        self.addCleanup(shutil.rmtree, self.root, True)

    def _client(self, mode: str) -> WorkerClient:
        script = self.root / "fake_worker.py"
        script.write_text(FAKE_WORKER, encoding="utf-8")
        model = self.root / f"model__{mode}"
        model.mkdir()
        worker = self.root / "ncnn_moe_worker"
        worker.write_text("", encoding="utf-8")
        real_popen = subprocess.Popen

        def launch(command, **kwargs):
            return real_popen([sys.executable, str(script), *map(str, command[1:])], **kwargs)

        with mock.patch("tools.worker_client.subprocess.Popen", side_effect=launch):
            return WorkerClient(worker, model, ())

    def test_generate_parses_text_and_visual_events(self) -> None:
        client = self._client("normal")
        self.addCleanup(client.close)
        client.create_session("s1")
        events = []
        done, tokens = client.generate(
            "s1",
            messages=[{"role": "user", "content": "hi"}],
            on_event=events.append,
        )
        self.assertEqual(tokens, [5, 7, 8])
        self.assertEqual(done.get("stop"), "max_tokens")
        self.assertEqual([event.get("e") for event in events], ["t", "v", "done"])

    def test_error_event_raises_worker_error(self) -> None:
        client = self._client("error")
        self.addCleanup(client.close)
        with self.assertRaises(WorkerError) as caught:
            client.create_session("s1")
        self.assertIn("fake_error", str(caught.exception))

    def test_bad_handshake_is_rejected(self) -> None:
        with self.assertRaises(WorkerError) as caught:
            self._client("badproto")
        self.assertIn("handshake", str(caught.exception))

    def test_cancel_drains_until_done(self) -> None:
        client = self._client("cancel")
        self.addCleanup(client.close)
        client.create_session("s1")
        original = client._read_event
        calls = {"count": 0}

        def interrupted():
            calls["count"] += 1
            if calls["count"] == 1:
                raise KeyboardInterrupt
            return original()

        client._read_event = interrupted
        with self.assertRaises(WorkerError):
            client.generate("s1", messages=[{"role": "user", "content": "hi"}])

    def test_close_terminates_the_worker(self) -> None:
        client = self._client("normal")
        client.create_session("s1")
        client.close()
        self.assertTrue(client._closed)
        self.assertIsNotNone(client._process.poll())


class SessionStoreTests(unittest.TestCase):
    def test_round_trip(self) -> None:
        with _temp_dir_context() as directory:
            store = SessionStore(Path(directory))
            self.assertIsNone(store.load("missing"))
            store.save({"id": "abc", "title": "first", "messages": []})
            loaded = store.load("abc")
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["title"], "first")
            self.assertIn("updated_at", loaded)
            store.rename("abc", "renamed")
            self.assertEqual(store.load("abc")["title"], "renamed")
            lines = store.summary_lines()
            self.assertEqual(len(lines), 1)
            self.assertTrue(lines[0].startswith("abc\trenamed\t"))
            self.assertTrue(store.delete("abc"))
            self.assertFalse(store.delete("abc"))
            self.assertEqual(store.summary_lines(), [])


class CliTests(unittest.TestCase):
    def test_parse_image_size(self) -> None:
        self.assertEqual(parse_image_size("1024x768"), (1024, 768))
        for invalid in ("1024", "100x64", "0x64", "64x"):
            with self.assertRaises(ValueError):
                parse_image_size(invalid)

    def test_unaligned_safetensors_detection(self) -> None:
        from tools.worker_client import unaligned_safetensors_shards

        def write_shard(path: Path, align: bool) -> None:
            header = json.dumps({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
            while ((8 + len(header)) % 8 == 0) != align:
                header += b" "
            path.write_bytes(struct.pack("<Q", len(header)) + header + b"\0\0\0\0")

        with _temp_dir_context() as directory:
            misaligned = Path(directory) / "misaligned.safetensors"
            write_shard(misaligned, align=False)
            self.assertEqual(unaligned_safetensors_shards(Path(directory)), [misaligned])
        with _temp_dir_context() as directory:
            aligned = Path(directory) / "aligned.safetensors"
            write_shard(aligned, align=True)
            self.assertEqual(unaligned_safetensors_shards(Path(directory)), [])

    def test_tui_key_bindings(self) -> None:
        try:
            import prompt_toolkit  # noqa: F401
        except ImportError:
            self.skipTest("prompt_toolkit is not installed")
        from tools.tui import _input_key_bindings

        bindings = _input_key_bindings()
        self.assertGreaterEqual(len(bindings.bindings), 4)

    def test_resolve_model_and_prompt(self) -> None:
        with _temp_dir_context() as directory:
            model = _write_model(Path(directory), {"model_type": "qwen3_5_moe"})
            args = ncnn_moe.parse_arguments(["run", "--model", str(model), "--prompt", "hello"])
            self.assertEqual(ncnn_moe._resolve_model(args), model.resolve())
            self.assertEqual(ncnn_moe._resolve_prompt(args), "hello")
            args = ncnn_moe.parse_arguments(["run", "--model", str(model)])
            with self.assertRaises(ValueError):
                ncnn_moe._resolve_prompt(args)
            args = ncnn_moe.parse_arguments(["inspect", "--model", str(Path(directory) / "missing")])
            with self.assertRaises(WorkerError):
                ncnn_moe._resolve_model(args)

    def test_model_profile_name_and_fingerprint(self) -> None:
        with _temp_dir_context() as directory:
            model = _write_model(Path(directory), {"model_type": "qwen3_5_moe"})
            profile = ModelProfile(model)
            self.assertEqual(profile.name, "qwen3.6")
            self.assertEqual(len(profile.model_fingerprint), 20)
            self.assertFalse(profile.vision.enabled)
            unknown = _write_model(Path(directory) / "other", {"model_type": "mystery"})
            with self.assertRaises(AdapterError):
                ModelProfile(unknown)

    def test_image_preprocessing(self) -> None:
        try:
            import numpy as np
            from PIL import Image
        except ImportError:
            self.skipTest("numpy and Pillow are not installed")
        from tools.vision_l24sq import prepare_image_pixels

        with _temp_dir_context() as directory:
            image_path = Path(directory) / "sample.png"
            Image.new("RGB", (32, 16), (10, 20, 30)).save(image_path)
            pixels, height, width = prepare_image_pixels(image_path)
            self.assertEqual((height, width), (16, 32))
            self.assertEqual(pixels.shape, (3, 16, 32))
            self.assertAlmostEqual(float(pixels[0, 0, 0]), 10 / 255 * 2 - 1, places=5)

    def test_saved_image_hyperlink(self) -> None:
        from tools import tui

        path = Path("outputs") / "sample image.png"
        with mock.patch.object(tui.sys, "stderr", mock.Mock(isatty=lambda: False)):
            self.assertEqual(tui._file_link(path), str(path.resolve()))
        with mock.patch.object(tui.sys, "stderr", mock.Mock(isatty=lambda: True)):
            link = tui._file_link(path)
        self.assertIn("\x1b]8;;file:", link)
        self.assertIn("sample%20image.png", link)


class VisionExtractionTests(unittest.TestCase):
    def test_rectangular_grid(self) -> None:
        tokens = [1, 3, 1000, 1001, 3, 1002, 1003, 2]
        blocks = extract_image_blocks(tokens, _vision_meta())
        self.assertEqual(len(blocks), 1)
        block = blocks[0]
        self.assertEqual((block.width, block.height), (32, 32))
        self.assertEqual(block.codes, (0, 1, 2, 3))
        self.assertFalse(block.repaired)

    def test_strict_mode_rejects_jagged_rows(self) -> None:
        tokens = [1, 3, *range(1000, 1005), 3, *range(1005, 1009), 2]
        with self.assertRaises(VisionError):
            extract_image_blocks(tokens, _vision_meta())

    def test_incomplete_block_is_rejected(self) -> None:
        with self.assertRaises(VisionError):
            extract_image_blocks([1, 3, 1000], _vision_meta())

    def test_expected_size_trims_the_tail(self) -> None:
        tokens = [1]
        for _ in range(5):
            tokens += [3, *range(1000, 1005)]
        tokens.append(2)
        blocks = extract_image_blocks(tokens, _vision_meta(), expected_size=(80, 64), repair=True)
        self.assertEqual(len(blocks), 1)
        block = blocks[0]
        self.assertTrue(block.repaired)
        self.assertEqual((block.width, block.height), (80, 64))
        self.assertEqual(len(block.codes), 20)

    def test_expected_size_rebuilds_jagged_rows(self) -> None:
        tokens = [1, 3, 1000, 1001, 1002, 3, 1003, 1004, 3, 1005, 1006, 1007, 2]
        blocks = extract_image_blocks(tokens, _vision_meta(), expected_size=(64, 32), repair=True)
        self.assertEqual(len(blocks), 1)
        block = blocks[0]
        self.assertTrue(block.repaired)
        self.assertEqual((block.width, block.height), (64, 32))
        self.assertEqual(block.codes, tuple(range(8)))


if __name__ == "__main__":
    unittest.main()
