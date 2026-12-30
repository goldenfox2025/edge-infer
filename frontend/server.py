#!/usr/bin/env python3
"""Single-user local inference server and Chat + Voice cockpit for edge-infer.

Zero web-framework dependencies (Python stdlib ThreadingHTTPServer).
Supports:
- LLM-only, TTS-only, or combined LLM + Qwen3-TTS mode on a single consumer GPU.
- OpenAI-compatible `/v1/chat/completions` (SSE streaming & non-streaming).
- OpenAI-compatible `/v1/audio/speech` (24 kHz WAV synthesis via native Qwen3-TTS).
- Live hardware/VRAM/throughput/prefix-KV-reuse status at `/v1/status`.
- Clean offline single-user web workbench at `/`.
"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import time
import uuid

if __package__:
    from .checkpoint import MODEL_TYPES
    from .chat import decode_stream_incremental, format_chat_ids, load_tokenizer
else:
    from checkpoint import MODEL_TYPES
    from chat import decode_stream_incremental, format_chat_ids, load_tokenizer


def _safe_int(value: str, default: int = 0) -> int:
    try:
        return int(float(value.strip()))
    except (ValueError, TypeError):
        return default


def query_gpu_info() -> dict:
    info = {
        "name": "CPU",
        "vram_used_mib": 0,
        "vram_total_mib": 0,
        "gpu_util_pct": 0,
        "temp_c": 0,
    }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) >= 5:
                info["name"] = parts[0]
                info["vram_used_mib"] = _safe_int(parts[1])
                info["vram_total_mib"] = _safe_int(parts[2])
                info["gpu_util_pct"] = _safe_int(parts[3])
                info["temp_c"] = _safe_int(parts[4])
                return info
    except Exception:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info()
            info["name"] = torch.cuda.get_device_name(0)
            info["vram_used_mib"] = int((total_b - free_b) // (1024 * 1024))
            info["vram_total_mib"] = int(total_b // (1024 * 1024))
    except Exception:
        pass
    return info


def strip_think_tags(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return cleaned if cleaned else text.strip()


class EdgeWorkbenchRuntime:
    """Owns the single-user LLM session and/or Qwen3-TTS pipeline with serialized access."""

    def __init__(
        self,
        model_path: str | None,
        model_type: str,
        device: str,
        context_capacity: int,
        tts_model_path: str | None,
        tts_max_context: int,
    ):
        self.lock = threading.Lock()
        self.model = None
        self.session = None
        self.tokenizer = None
        self.model_name = None
        self.model_type = model_type
        self.llm_load_ms = 0.0

        self.tts = None
        self.tts_name = None

        self.last_llm_stats: dict = {}
        self.last_tts_stats: dict = {}

        repo_root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(repo_root))
        sys.path.insert(0, os.environ.get("BUILD_DIR", str(repo_root / "build")))
        import model_bridge

        if model_path:
            p = Path(model_path)
            self.model_name = p.name
            self.tokenizer = load_tokenizer(str(p), model_type)
            t0 = time.perf_counter()
            self.model = model_bridge.Model.from_pretrained(str(p), model_type, device=device)
            self.session = self.model.new_session(capacity=context_capacity)
            self.llm_load_ms = (time.perf_counter() - t0) * 1000.0
            print(
                f"[server] LLM ready: {self.model_name} ({model_type}) in {self.llm_load_ms:.0f} ms "
                f"| cap={self.session.capacity} | graph={self.session.graph_enabled}",
                flush=True,
            )

        if tts_model_path:
            from frontend.tts import Qwen3TtsPipeline

            tp = Path(tts_model_path)
            self.tts_name = tp.name
            self.tts = Qwen3TtsPipeline(tp, max_context_tokens=tts_max_context, graph=True)
            print(
                f"[server] TTS ready: {self.tts_name} in {self.tts.load_ms:.0f} ms "
                f"| speakers={', '.join(self.tts.speakers)}",
                flush=True,
            )

    def status(self) -> dict:
        gpu = query_gpu_info()
        llm_info = None
        if self.session is not None:
            llm_info = {
                "name": self.model_name,
                "type": self.model_type,
                "device": self.session.device,
                "capacity": self.session.capacity,
                "load_ms": round(self.llm_load_ms, 1),
                "graph_enabled": self.session.graph_enabled,
                "prefix_reuse_enabled": self.session.prefix_reuse_enabled,
                "last_prefix_reuse_tokens": self.session.last_prefix_reuse_tokens,
                "last_prefill_tokens": self.session.last_prefill_tokens,
                "last_stats": self.last_llm_stats,
            }
        tts_info = None
        if self.tts is not None:
            tts_info = {
                "name": self.tts_name,
                "sample_rate": self.tts.sample_rate,
                "load_ms": round(self.tts.load_ms, 1),
                "speakers": self.tts.speakers,
                "languages": self.tts.languages,
                "graph_enabled": self.tts.session.graph_enabled,
                "weight_storage_mib": round(self.tts.native_model.weight_storage_bytes / 1048576.0, 1),
                "last_stats": self.last_tts_stats,
            }
        return {"gpu": gpu, "llm": llm_info, "tts": tts_info}


def make_handler(runtime: EdgeWorkbenchRuntime, ui_html: bytes):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            sys.stderr.write(f"[http] {self.address_string()} - {fmt % args}\n")

        def _send_json(self, payload: dict, status: int = 200):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict:
            raw_len = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_len)
            except ValueError as err:
                raise ValueError("Invalid Content-Length header") from err
            if length < 0 or length > 16 * 1024 * 1024:
                raise ValueError("Request body size out of bounds")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON request body must be an object")
            return data

        def do_OPTIONS(self):
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            if self.path == "/" or self.path.startswith("/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(ui_html)))
                self.end_headers()
                self.wfile.write(ui_html)
                return
            if self.path == "/v1/status":
                self._send_json(runtime.status())
                return
            if self.path == "/v1/models":
                data = []
                if runtime.model_name:
                    data.append({"id": runtime.model_name, "object": "model", "owned_by": "edge-infer"})
                if runtime.tts_name:
                    data.append({"id": runtime.tts_name, "object": "model", "owned_by": "edge-infer"})
                self._send_json({"object": "list", "data": data})
                return
            self._send_json({"error": "Not found"}, status=404)

        def do_POST(self):
            try:
                if self.path == "/v1/chat/reset":
                    with runtime.lock:
                        if runtime.session is not None:
                            runtime.session.reset()
                    self._send_json({"ok": True})
                    return

                if self.path == "/v1/settings":
                    req = self._read_json()
                    with runtime.lock:
                        if runtime.session is not None:
                            if "graph_enabled" in req:
                                runtime.session.set_graph_enabled(bool(req["graph_enabled"]))
                            if "prefix_reuse_enabled" in req:
                                runtime.session.set_prefix_reuse_enabled(bool(req["prefix_reuse_enabled"]))
                        if runtime.tts is not None and "tts_graph_enabled" in req:
                            runtime.tts.session.set_graph_enabled(bool(req["tts_graph_enabled"]))
                    self._send_json(runtime.status())
                    return

                if self.path == "/v1/chat/completions":
                    self._handle_chat_completions()
                    return

                if self.path == "/v1/audio/speech":
                    self._handle_audio_speech()
                    return

                self._send_json({"error": "Not found"}, status=404)
            except (ValueError, json.JSONDecodeError) as err:
                self._send_json({"error": str(err)}, status=400)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as err:
                self._send_json({"error": str(err)}, status=500)

        def _handle_chat_completions(self):
            if runtime.session is None or runtime.tokenizer is None:
                self._send_json({"error": "No LLM loaded on this server"}, status=400)
                return
            req = self._read_json()
            messages = req.get("messages", [])
            if not messages:
                self._send_json({"error": "messages must be non-empty"}, status=400)
                return

            stream = bool(req.get("stream", False))
            max_tokens = int(req.get("max_tokens", 512))
            temperature = float(req.get("temperature", 0.7))
            top_p = float(req.get("top_p", 0.95))
            top_k = int(req.get("top_k", 20))
            enable_thinking = bool(req.get("enable_thinking", False))

            input_ids = format_chat_ids(
                runtime.tokenizer, runtime.model_type, messages, enable_thinking=enable_thinking
            )
            if len(input_ids) >= runtime.session.capacity:
                self._send_json(
                    {"error": f"Prompt length {len(input_ids)} exceeds capacity {runtime.session.capacity}"},
                    status=400,
                )
                return
            max_length = min(runtime.session.capacity, len(input_ids) + max_tokens)
            req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            if not stream:
                with runtime.lock:
                    tokens: list[int] = []
                    t_req = time.monotonic()
                    t_first = None

                    def on_tok(tid):
                        nonlocal t_first
                        if t_first is None:
                            t_first = time.monotonic()
                        tokens.append(tid)

                    runtime.session.generate(
                        input_ids,
                        on_tok,
                        max_length=max_length,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                    )
                    t_end = time.monotonic()
                    text = runtime.tokenizer.decode(tokens, skip_special_tokens=True)
                    ttft_ms = (t_first - t_req) * 1000.0 if t_first else 0.0
                    dec_s = (t_end - t_first) if (t_first and len(tokens) > 1) else 0.0
                    dec_tps = (len(tokens) - 1) / dec_s if dec_s > 0 else 0.0
                    stats = {
                        "prompt_tokens": len(input_ids),
                        "completion_tokens": len(tokens),
                        "ttft_ms": round(ttft_ms, 2),
                        "decode_tps": round(dec_tps, 1),
                        "prefix_reused_tokens": runtime.session.last_prefix_reuse_tokens,
                        "prefilled_tokens": runtime.session.last_prefill_tokens,
                    }
                    runtime.last_llm_stats = stats
                self._send_json(
                    {
                        "id": req_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": runtime.model_name,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": text},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": len(input_ids),
                            "completion_tokens": len(tokens),
                            "total_tokens": len(input_ids) + len(tokens),
                        },
                        "edge_stats": stats,
                    }
                )
                return

            # SSE streaming mode
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.close_connection = True

            def emit_sse(obj: dict | str):
                data = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
                self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
                self.wfile.flush()

            with runtime.lock:
                q: queue.Queue = queue.Queue()
                errors: list[Exception] = []
                t_req = time.monotonic()

                def worker():
                    try:
                        runtime.session.generate(
                            input_ids,
                            q.put,
                            max_length=max_length,
                            temperature=temperature,
                            top_p=top_p,
                            top_k=top_k,
                        )
                    except Exception as err:
                        errors.append(err)
                    finally:
                        q.put(None)

                th = threading.Thread(target=worker)
                th.start()

                accumulated: list[int] = []
                rendered = ""
                t_first = None
                t_last = None

                while True:
                    tid = q.get()
                    if tid is None:
                        break
                    now = time.monotonic()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    accumulated.append(tid)
                    diff, rendered = decode_stream_incremental(runtime.tokenizer, accumulated, rendered)
                    if diff:
                        emit_sse(
                            {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": runtime.model_name,
                                "choices": [{"index": 0, "delta": {"content": diff}, "finish_reason": None}],
                            }
                        )

                th.join()
                if errors:
                    emit_sse({"error": str(errors[0])})
                    emit_sse("[DONE]")
                    return

                tail, rendered = decode_stream_incremental(runtime.tokenizer, accumulated, rendered)
                if tail:
                    emit_sse(
                        {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": runtime.model_name,
                            "choices": [{"index": 0, "delta": {"content": tail}, "finish_reason": None}],
                        }
                    )

                ttft_ms = (t_first - t_req) * 1000.0 if t_first else 0.0
                dec_s = (t_last - t_first) if (t_first and t_last and len(accumulated) > 1) else 0.0
                dec_tps = (len(accumulated) - 1) / dec_s if dec_s > 0 else 0.0
                stats = {
                    "prompt_tokens": len(input_ids),
                    "completion_tokens": len(accumulated),
                    "ttft_ms": round(ttft_ms, 2),
                    "decode_tps": round(dec_tps, 1),
                    "prefix_reused_tokens": runtime.session.last_prefix_reuse_tokens,
                    "prefilled_tokens": runtime.session.last_prefill_tokens,
                }
                runtime.last_llm_stats = stats
                emit_sse(
                    {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": runtime.model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "edge_stats": stats,
                    }
                )
                emit_sse("[DONE]")

        def _handle_audio_speech(self):
            if runtime.tts is None:
                self._send_json({"error": "No TTS model loaded on this server"}, status=400)
                return
            req = self._read_json()
            text = strip_think_tags(str(req.get("input", "")).strip())
            if not text:
                self._send_json({"error": "input text must be non-empty"}, status=400)
                return
            speaker = str(req.get("voice", req.get("speaker", "vivian")))
            language = str(req.get("language", "auto"))
            temperature = float(req.get("temperature", 0.9))
            top_k = int(req.get("top_k", 50))
            seed = int(req.get("seed", 42))
            max_new_tokens = int(req.get("max_new_tokens", 384))

            with runtime.lock:
                wav_bytes, st = runtime.tts.synthesize_wav_bytes(
                    text=text,
                    speaker=speaker,
                    language=language,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    subtalker_temperature=temperature,
                    subtalker_top_k=top_k,
                    seed=seed,
                )
                runtime.last_tts_stats = {
                    "speaker": speaker,
                    "language": language,
                    "frames": st.num_frames,
                    "audio_seconds": round(st.audio_seconds, 2),
                    "prefill_ms": round(st.prefill_ms, 1),
                    "decode_ms": round(st.decode_ms, 1),
                    "vocoder_ms": round(st.vocoder_ms, 1),
                    "transfer_ms": round(st.transfer_ms, 1),
                    "total_ms": round(st.total_ms, 1),
                    "rtf": round(st.rtf, 3),
                }

            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav_bytes)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header(
                "Access-Control-Expose-Headers",
                "X-Edge-TTS-Frames, X-Edge-TTS-RTF, X-Edge-TTS-Total-Ms, X-Edge-TTS-Audio-Sec, "
                "X-Edge-TTS-Prefill-Ms, X-Edge-TTS-Decode-Ms, X-Edge-TTS-Vocoder-Ms",
            )
            self.send_header("X-Edge-TTS-Frames", str(st.num_frames))
            self.send_header("X-Edge-TTS-RTF", f"{st.rtf:.3f}")
            self.send_header("X-Edge-TTS-Total-Ms", f"{st.total_ms:.1f}")
            self.send_header("X-Edge-TTS-Audio-Sec", f"{st.audio_seconds:.2f}")
            self.send_header("X-Edge-TTS-Prefill-Ms", f"{st.prefill_ms:.1f}")
            self.send_header("X-Edge-TTS-Decode-Ms", f"{st.decode_ms:.1f}")
            self.send_header("X-Edge-TTS-Vocoder-Ms", f"{st.vocoder_ms:.1f}")
            self.end_headers()
            self.wfile.write(wav_bytes)

    return Handler


def main():
    parser = argparse.ArgumentParser(description="edge-infer single-user local server & cockpit")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model_path", type=str, default=None, help="Local LLM checkpoint directory")
    parser.add_argument("--model_type", type=str, default="qwen3_awq", choices=MODEL_TYPES)
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--context_capacity", type=int, default=2048)
    parser.add_argument("--tts_model_path", type=str, default=None, help="Local Qwen3-TTS checkpoint directory")
    parser.add_argument("--tts_max_context", type=int, default=1024)
    args = parser.parse_args()

    if not args.model_path and not args.tts_model_path:
        parser.error("Provide at least --model_path or --tts_model_path")

    ui_path = Path(__file__).resolve().parent / "ui" / "index.html"
    ui_html = ui_path.read_bytes()

    runtime = EdgeWorkbenchRuntime(
        model_path=args.model_path,
        model_type=args.model_type,
        device=args.device,
        context_capacity=args.context_capacity,
        tts_model_path=args.tts_model_path,
        tts_max_context=args.tts_max_context,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(runtime, ui_html))
    print(f"[server] edge-infer cockpit running at http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[server] shutting down...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
