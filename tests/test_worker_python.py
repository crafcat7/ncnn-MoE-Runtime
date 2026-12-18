#!/usr/bin/env python3
"""Behavioral tests for the Python NDJSON v3 client and CLI helpers.
Native model numerics live in the C++ test suite; these tests cover the fake
worker protocol, streaming, sessions, error paths, and visual grids.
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
from tools import ncnn_moe  # noqa: E402
from tools.vision_l24sq import VisionError, extract_image_blocks  # noqa: E402
from tools.worker_client import (  # noqa: E402
    AdapterError, ModelProfile, RUNTIME_SETTINGS, SessionStore, VisionMeta, WorkerClient,
    WorkerError, runtime_args_from_settings,
)
TEMP_ROOT = Path(os.environ.get("NCNN_MOE_TEST_TMP", tempfile.gettempdir()))
TEMP_ROOT.mkdir(parents=True, exist_ok=True)

FAKE_WORKER = '''\
import json, sys

def send(event):
    print(json.dumps(event), flush=True)
mode = sys.argv[1].rsplit("__", 1)[-1]
send({"e": "ready", "protocol": "ncnn-moe-v2" if mode == "badproto" else "ncnn-moe-v3", "model": {"model_type": "fake"}})
for line in sys.stdin:
    request = json.loads(line)
    op = request.get("op")
    if op == "shutdown":
        send({"e": "shutdown"})
        break
    if mode == "error":
        send({"e": "error", "code": "fake_error", "message": "deliberate failure"})
    elif op == "create_session":
        send({"e": "session_created"})
    elif op == "compact":
        send({"e": "compacted", "seq": 3})
    elif op == "decode_image":
        send({"e": "decoded_image", "ok": True, "height": 16, "width": 16, "bytes": 768, "path": request.get("path", "")})
    elif op == "reset":
        send({"e": "reset"})
    elif op == "stats":
        send({"e": "stats", "request": request})
    elif op == "generate":
        send({"e": "t", "id": 5, "s": "hi"})
        send({"e": "v", "ids": [7, 8]})
        if mode != "cancel":
            send({"e": "done", "ok": True, "stop": "max_tokens"})
            continue
        for pending in sys.stdin:
            if json.loads(pending).get("op") == "cancel":
                send({"e": "done", "ok": True})
                break
        break
'''
@contextlib.contextmanager
def temp_dir():
    directory = TEMP_ROOT / f"ncnn-moe-test-{uuid.uuid4().hex}"
    directory.mkdir()
    try:
        yield directory
    finally:
        shutil.rmtree(directory, ignore_errors=True)
def vision_meta() -> VisionMeta:
    return VisionMeta(start_id=1000, count=500, img_start_id=1, img_end_id=2, vis_row_id=3)
def write_model(root: Path, config: dict) -> Path:
    model = root / "model"
    model.mkdir(parents=True)
    (model / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return model
def start_client(root: Path, mode: str = "normal") -> WorkerClient:
    script, worker, model = root / "fake_worker.py", root / "ncnn_moe_worker", root / f"model__{mode}"
    script.write_text(FAKE_WORKER, encoding="utf-8")
    worker.write_text("", encoding="utf-8")
    model.mkdir()
    real_popen = subprocess.Popen
    def launch(command, **kwargs):
        return real_popen([sys.executable, str(script), *map(str, command[1:])], **kwargs)
    with mock.patch("tools.worker_client.subprocess.Popen", side_effect=launch):
        return WorkerClient(worker, model, ())

class WorkerClientTests(unittest.TestCase):

    def setUp(self) -> None:
        self.root = TEMP_ROOT / f"ncnn-moe-client-{uuid.uuid4().hex}"
        self.root.mkdir()
        self.addCleanup(shutil.rmtree, self.root, True)

    def open(self, mode: str = "normal") -> WorkerClient:
        client = start_client(self.root, mode)
        self.addCleanup(client.close)
        return client

    def test_memory_stats_are_opt_in(self) -> None:
        client = self.open()
        self.assertNotIn("memory", client.stats("s1")["request"])
        self.assertIs(client.stats("s1", memory=True)["request"]["memory"], True)

    def test_generate_parses_token_and_visual_events(self) -> None:
        client = self.open()
        client.create_session("s1")
        events = []
        done, tokens = client.generate("s1", messages=[{"role": "user", "content": "hi"}], on_event=events.append)
        self.assertEqual(tokens, [5, 7, 8])
        self.assertEqual(done.get("stop"), "max_tokens")
        self.assertEqual([event.get("e") for event in events], ["t", "v", "done"])

    def test_error_event_raises_worker_error(self) -> None:
        with self.assertRaises(WorkerError) as caught:
            self.open("error").create_session("s1")
        self.assertIn("fake_error", str(caught.exception))

    def test_bad_handshake_is_rejected(self) -> None:
        with self.assertRaises(WorkerError) as caught:
            start_client(self.root, "badproto")
        self.assertIn("handshake", str(caught.exception))

    def test_cancel_drains_until_done(self) -> None:
        client = self.open("cancel")
        client.create_session("s1")
        original, calls = client._read_event, {"count": 0}
        def interrupted():
            calls["count"] += 1
            if calls["count"] == 1:
                raise KeyboardInterrupt
            return original()
        client._read_event = interrupted
        with self.assertRaises(WorkerError):
            client.generate("s1", messages=[{"role": "user", "content": "hi"}])

class SessionStoreTests(unittest.TestCase):

    def test_round_trip(self) -> None:
        with temp_dir() as directory:
            store = SessionStore(Path(directory))
            self.assertIsNone(store.load("missing"))
            store.save({"id": "abc", "title": "first", "messages": []})
            self.assertEqual(store.load("abc")["title"], "first")
            self.assertIn("updated_at", store.load("abc"))
            store.rename("abc", "renamed")
            self.assertEqual(store.summary_lines()[0].split("\t")[:2], ["abc", "renamed"])
            self.assertTrue(store.delete("abc"))
            self.assertFalse(store.delete("abc"))
            self.assertEqual(store.summary_lines(), [])

class CliTests(unittest.TestCase):

    def test_unaligned_safetensors_detection(self) -> None:
        from tools.worker_client import unaligned_safetensors_shards
        def write_shard(path: Path, aligned: bool) -> None:
            header = json.dumps({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
            while ((8 + len(header)) % 8 == 0) != aligned:
                header += b" "
            path.write_bytes(struct.pack("<Q", len(header)) + header + b"\0\0\0\0")
        for aligned, expected in ((False, 1), (True, 0)):
            with temp_dir() as directory:
                write_shard(Path(directory) / "shard.safetensors", aligned)
                self.assertEqual(len(unaligned_safetensors_shards(Path(directory))), expected)

    def test_resolve_model_and_prompt(self) -> None:
        with temp_dir() as directory:
            model = write_model(Path(directory), {"model_type": "qwen3_5_moe"})
            args = ncnn_moe.parse_arguments(["run", "--model", str(model), "--prompt", "hello"])
            self.assertEqual(ncnn_moe._resolve_model(args), model.resolve())
            self.assertEqual(ncnn_moe._resolve_prompt(args), "hello")
            with self.assertRaises(ValueError):
                ncnn_moe._resolve_prompt(ncnn_moe.parse_arguments(["run", "--model", str(model)]))
            missing = ncnn_moe.parse_arguments(["inspect", "--model", str(Path(directory) / "missing")])
            with self.assertRaises(WorkerError):
                ncnn_moe._resolve_model(missing)

    def test_model_profile_name_and_fingerprint(self) -> None:
        with temp_dir() as directory:
            profile = ModelProfile(write_model(Path(directory), {"model_type": "qwen3_5_moe"}))
            self.assertEqual(profile.name, "qwen3.6")
            self.assertEqual(len(profile.model_fingerprint), 20)
            self.assertFalse(profile.vision.enabled)
            with self.assertRaises(AdapterError):
                ModelProfile(write_model(Path(directory) / "other", {"model_type": "mystery"}))

class VisionExtractionTests(unittest.TestCase):

    def test_rectangular_grid(self) -> None:
        (block,) = extract_image_blocks([1, 3, 1000, 1001, 3, 1002, 1003, 2], vision_meta())
        self.assertEqual((block.width, block.height), (32, 32))
        self.assertEqual(block.codes, (0, 1, 2, 3))
        self.assertFalse(block.repaired)

    def test_strict_mode_rejects_jagged_rows(self) -> None:
        tokens = [1, 3, *range(1000, 1005), 3, *range(1005, 1009), 2]
        with self.assertRaises(VisionError):
            extract_image_blocks(tokens, vision_meta())

    def test_incomplete_block_is_rejected(self) -> None:
        with self.assertRaises(VisionError):
            extract_image_blocks([1, 3, 1000], vision_meta())

    def test_expected_size_trims_and_rebuilds_grids(self) -> None:
        tokens = [1]
        for _ in range(5):
            tokens += [3, *range(1000, 1005)]
        (block,) = extract_image_blocks(tokens + [2], vision_meta(), expected_size=(80, 64), repair=True)
        self.assertTrue(block.repaired)
        self.assertEqual((block.width, block.height, len(block.codes)), (80, 64, 20))
        jagged = [1, 3, 1000, 1001, 1002, 3, 1003, 1004, 3, 1005, 1006, 1007, 2]
        (block,) = extract_image_blocks(jagged, vision_meta(), expected_size=(64, 32), repair=True)
        self.assertTrue(block.repaired)
        self.assertEqual((block.width, block.height), (64, 32))
        self.assertEqual(block.codes, tuple(range(8)))

    def test_multimodal_meta_and_decode_image(self) -> None:
        ready = {
            "e": "ready",
            "protocol": "ncnn-moe-v3",
            "model": {
                "model_type": "gemma4",
                "multimodal": {
                    "inputs": ["image", "video", "audio"],
                    "outputs": [],
                    "vision_mode": "continuous",
                    "patch": 16,
                    "mel_bins": 128,
                    "uses_mrope": False,
                    "text_first": True,
                },
            },
        }
        with temp_dir() as directory:
            profile = ModelProfile(write_model(Path(directory), {"model_type": "gemma4"}), ready=ready)
            self.assertTrue(profile.multimodal.enabled)
            self.assertTrue(profile.multimodal.supports_image_in)
            self.assertTrue(profile.multimodal.supports_audio_in)
            self.assertFalse(profile.multimodal.supports_image_out)
            self.assertTrue(profile.multimodal.text_first)
            self.assertIn("continuous", profile.vision_summary())

            client = start_client(Path(directory))
            self.addCleanup(client.close)
            out_bmp = Path(directory) / "out.bmp"
            decoded = client.decode_image([0, 1], 16, 16, path=out_bmp)
            self.assertEqual(decoded.get("bytes"), 768)
            self.assertEqual(decoded.get("path"), str(out_bmp))

            args = ncnn_moe.parse_arguments(["run", "--model", str(profile.model), "--prompt", "hi", "--audio", "a.wav"])
            self.assertEqual(args.audio, ["a.wav"])


class HostLayerPlacementTest(unittest.TestCase):
    """Runtime-process Expert placement option plumbing."""

    def test_runtime_settings_forward_expert_host_layers(self) -> None:
        self.assertIn("expert_host_layers", RUNTIME_SETTINGS)
        self.assertEqual(runtime_args_from_settings({"expert_host_layers": 28}),
                         ["--expert-host-layers", "28"])
        self.assertEqual(runtime_args_from_settings({"expert_host_layers": 0}), [])
        self.assertEqual(runtime_args_from_settings({"gpu_cache_mb": 8700}),
                         ["--gpu-cache-mb", "8700"])

    def test_cli_parses_expert_host_layers(self) -> None:
        args = ncnn_moe.parse_arguments(
            ["inspect", "--model", "model.gguf", "--gpu-cache-mb", "8700", "--expert-host-layers", "18"])
        self.assertEqual(args.expert_host_layers, 18)
        self.assertEqual(ncnn_moe._runtime_settings(args)["expert_host_layers"], 18)
        defaults = ncnn_moe.parse_arguments(["inspect", "--model", "model.gguf"])
        self.assertIsNone(defaults.expert_host_layers)
        self.assertNotIn("expert_host_layers", ncnn_moe._runtime_settings(defaults))


if __name__ == "__main__":
    unittest.main()
