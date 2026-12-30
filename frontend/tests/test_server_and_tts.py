"""Offline unit tests for frontend/server.py helpers and frontend/tts_vocoder.py WAV encoding."""

import io
import json
from pathlib import Path
import sys
import threading
import unittest
import urllib.request
import wave

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from frontend.server import make_handler, strip_think_tags
from frontend.tts_vocoder import encode_wav_bytes, pcm_float_to_int16
from http.server import ThreadingHTTPServer


class _MockRuntime:
    def __init__(self):
        self.lock = threading.Lock()
        self.model_name = "mock-llm"
        self.tts_name = "mock-tts"
        self.session = None
        self.tokenizer = None
        self.tts = None
        self.reset_called = False

    def status(self):
        return {
            "gpu": {"name": "Mock GPU", "vram_used_mib": 1000, "vram_total_mib": 8192},
            "llm": {"name": "mock-llm", "graph_enabled": True, "prefix_reuse_enabled": True},
            "tts": {"name": "mock-tts", "speakers": ["vivian"], "languages": ["auto", "chinese"]},
        }


class ServerAndAudioTest(unittest.TestCase):
    def test_strip_think_tags(self):
        self.assertEqual(strip_think_tags("<think>internal</think>\nHello!"), "Hello!")
        self.assertEqual(strip_think_tags("Plain text"), "Plain text")

    def test_wav_encoding_roundtrip(self):
        audio = np.array([0.0, 0.5, -0.5, 1.5, -1.5], dtype=np.float32)
        pcm = pcm_float_to_int16(audio)
        self.assertEqual(int(pcm[0]), 0)
        self.assertEqual(int(pcm[3]), 32767)
        self.assertEqual(int(pcm[4]), -32767)
        raw = encode_wav_bytes(audio, sample_rate=24000)
        with wave.open(io.BytesIO(raw), "rb") as wf:
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getsampwidth(), 2)
            self.assertEqual(wf.getframerate(), 24000)
            self.assertEqual(wf.getnframes(), 5)

    def test_http_endpoints_offline(self):
        ui_path = REPO_ROOT / "frontend" / "ui" / "index.html"
        self.assertTrue(ui_path.is_file())
        rt = _MockRuntime()
        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(rt, ui_path.read_bytes()))
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as r:
                self.assertEqual(r.status, 200)
                body = r.read().decode("utf-8")
                self.assertIn("edge-infer", body)
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/status") as r:
                data = json.loads(r.read().decode("utf-8"))
                self.assertEqual(data["llm"]["name"], "mock-llm")
                self.assertEqual(data["tts"]["speakers"], ["vivian"])
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models") as r:
                models = json.loads(r.read().decode("utf-8"))
                ids = [m["id"] for m in models["data"]]
                self.assertEqual(ids, ["mock-llm", "mock-tts"])
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
