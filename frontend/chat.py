#!/usr/bin/env python3
"""Interactive single-user terminal chat for edge-infer (with optional native TTS)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import queue
import sys
import threading
import time

if __package__:
    from .checkpoint import MODEL_TYPES, load_model
else:
    from checkpoint import MODEL_TYPES, load_model

TRANSFORMERS_AVAILABLE = False
try:
    from transformers import AutoTokenizer

    TRANSFORMERS_AVAILABLE = True
except ImportError:
    pass

TOKENIZERS_AVAILABLE = False
try:
    from tokenizers import Tokenizer

    TOKENIZERS_AVAILABLE = True
except ImportError:
    pass


def load_tokenizer(model_path: str, model_type: str):
    """Load the local tokenizer for the selected model type."""
    root = Path(model_path)
    if model_type.startswith("qwen"):
        if not TRANSFORMERS_AVAILABLE:
            print("Error: transformers library required for Qwen models", file=sys.stderr)
            sys.exit(1)
        return AutoTokenizer.from_pretrained(root, local_files_only=True)
    if not TOKENIZERS_AVAILABLE:
        print("Error: tokenizers library required for Llama models", file=sys.stderr)
        sys.exit(1)
    return Tokenizer.from_file(str(root / "tokenizer.json"))


def create_callback(q: queue.Queue):
    """Enqueue generated token IDs without decoding on the inference thread."""

    def token_callback(token_id):
        q.put(token_id)

    return token_callback


def decode_stream_incremental(tokenizer, token_ids, rendered_text: str):
    decode_kwargs = {"skip_special_tokens": False}
    if not TOKENIZERS_AVAILABLE or not isinstance(tokenizer, Tokenizer):
        decode_kwargs["clean_up_tokenization_spaces"] = False

    decoded_text = tokenizer.decode(token_ids, **decode_kwargs)

    prefix_len = 0
    max_prefix = min(len(rendered_text), len(decoded_text))
    while prefix_len < max_prefix and rendered_text[prefix_len] == decoded_text[prefix_len]:
        prefix_len += 1

    pending_suffix = decoded_text[prefix_len:]
    replacement_pos = pending_suffix.find("\ufffd")
    if replacement_pos != -1:
        safe_suffix = pending_suffix[:replacement_pos]
        stable_text = decoded_text[: prefix_len + len(safe_suffix)]
        return safe_suffix, stable_text

    return pending_suffix, decoded_text


def format_chat_ids(tokenizer, model_type: str, messages: list[dict], enable_thinking: bool) -> list[int]:
    if model_type.startswith("qwen"):
        try:
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        return [int(i) for i in tokenizer.encode(text, add_special_tokens=False)]
    conversation = (
        "".join(f"<|{m['role']}|>\n{m['content']}</s>\n" for m in messages) + "<|assistant|>\n"
    )
    return [int(i) for i in tokenizer.encode(conversation).ids]


def main():
    parser = argparse.ArgumentParser(description="edge-infer single-user local chat")
    parser.add_argument("--model_path", type=str, default="./models/Qwen3-1.7B-AWQ")
    parser.add_argument("--model_type", type=str, default="qwen3_awq", choices=MODEL_TYPES)
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--system_prompt", type=str, default="You are a helpful AI assistant.")
    parser.add_argument(
        "--max_new_tokens", "--max_length", dest="max_new_tokens", type=int, default=512
    )
    parser.add_argument(
        "--context_capacity",
        type=int,
        default=None,
        help="Session token capacity (default: min(4096, model limit))",
    )
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument(
        "--no_think",
        action="store_true",
        help="Disable Qwen3 thinking mode in chat template for faster direct answers.",
    )
    parser.add_argument(
        "--python_loader",
        action="store_true",
        help="Use Python safetensors/Torch checkpoint loader instead of native C++ mmap loader.",
    )
    parser.add_argument(
        "--tts_model_path",
        type=str,
        default=None,
        help="Optional local Qwen3-TTS 12Hz 0.6B CustomVoice checkpoint directory.",
    )
    parser.add_argument("--tts_speaker", type=str, default="vivian")
    parser.add_argument("--tts_language", type=str, default="auto")
    parser.add_argument("--audio_out_dir", type=str, default="./audio_out")
    args = parser.parse_args()

    if args.max_new_tokens <= 0:
        parser.error("--max_new_tokens must be positive")

    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, os.environ.get("BUILD_DIR", str(repo_root / "build")))
    from model_bridge import Model

    tokenizer = load_tokenizer(args.model_path, args.model_type)

    t0 = time.perf_counter()
    if args.python_loader:
        config, weights, model_type = load_model(args.model_path, args.model_type)
        model = Model(config, weights, model_type, device=args.device)
        del weights
        loader_label = "python/torch"
    else:
        model = Model.from_pretrained(args.model_path, args.model_type, device=args.device)
        model_type = args.model_type
        loader_label = "native C++ mmap"
    load_ms = (time.perf_counter() - t0) * 1000.0

    session = model.new_session(capacity=args.context_capacity)
    print(
        f"Loaded {Path(args.model_path).name} ({model_type}, {loader_label}) on {model.device} "
        f"in {load_ms:.0f} ms | cap={session.capacity} | "
        f"graph={'ON' if session.graph_enabled else 'OFF'} | "
        f"prefix_reuse={'ON' if session.prefix_reuse_enabled else 'OFF'}"
    )

    tts_pipe = None
    if args.tts_model_path:
        from frontend.tts import Qwen3TtsPipeline

        tts_pipe = Qwen3TtsPipeline(args.tts_model_path)
        print(
            f"Loaded Qwen3-TTS ({Path(args.tts_model_path).name}) in {tts_pipe.load_ms:.0f} ms | "
            f"speaker={args.tts_speaker}, speakers={', '.join(tts_pipe.speakers)}"
        )

    messages = [{"role": "system", "content": args.system_prompt}]
    last_assistant_text = ""
    audio_index = 0

    print("Commands: /reset, /stats, /graph on|off, /speak [text], /quit\n")

    while True:
        try:
            user_message = input("User: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_message:
            continue
        low = user_message.lower()
        if low in {"quit", "exit", "/quit", "/exit"}:
            break
        if low == "/reset":
            session.reset()
            messages = [{"role": "system", "content": args.system_prompt}]
            last_assistant_text = ""
            print("[session reset]\n")
            continue
        if low == "/stats":
            print(
                f"[stats] device={session.device} | cap={session.capacity} | "
                f"graph={'ON' if session.graph_enabled else 'OFF'} | "
                f"prefix_reuse={'ON' if session.prefix_reuse_enabled else 'OFF'} | "
                f"last_reused={session.last_prefix_reuse_tokens} | "
                f"last_prefilled={session.last_prefill_tokens} | turns={(len(messages)-1)//2}\n"
            )
            continue
        if low.startswith("/graph "):
            val = low.split(None, 1)[1].strip()
            if val in {"on", "1", "true"}:
                session.set_graph_enabled(True)
            elif val in {"off", "0", "false"}:
                session.set_graph_enabled(False)
            print(f"[graph={'ON' if session.graph_enabled else 'OFF'}]\n")
            continue
        if low == "/speak" or low.startswith("/speak "):
            if tts_pipe is None:
                print("[tts] Pass --tts_model_path to enable speech synthesis.\n")
                continue
            target_text = (
                user_message[len("/speak") :].strip() if len(user_message) > 6 else last_assistant_text
            )
            if not target_text:
                print("[tts] Nothing to speak yet.\n")
                continue
            from frontend.tts import save_wav

            out_dir = Path(args.audio_out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            audio_index += 1
            out_wav = out_dir / f"reply_{audio_index:03d}_{args.tts_speaker}.wav"
            audio, st = tts_pipe.synthesize(
                target_text, speaker=args.tts_speaker, language=args.tts_language
            )
            save_wav(out_wav, audio, tts_pipe.sample_rate)
            print(
                f"[tts] saved {out_wav} ({st.audio_seconds:.2f}s @ 24kHz | "
                f"total={st.total_ms:.0f}ms, RTF={st.rtf:.3f})\n"
            )
            continue

        messages.append({"role": "user", "content": user_message})
        input_ids = format_chat_ids(tokenizer, model_type, messages, enable_thinking=not args.no_think)

        if len(input_ids) >= session.capacity:
            messages.pop()
            print("Conversation exceeds session capacity. Use /reset or a larger --context_capacity.\n")
            continue
        max_length = min(session.capacity, len(input_ids) + args.max_new_tokens)

        q: queue.Queue = queue.Queue()
        callback = create_callback(q)
        generation_errors: list[Exception] = []
        t_req = time.monotonic()

        def run_generation():
            try:
                session.generate(
                    input_ids,
                    callback,
                    max_length=max_length,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                )
            except Exception as error:
                generation_errors.append(error)
            finally:
                q.put(None)

        thread = threading.Thread(target=run_generation)
        thread.start()

        print("Assistant: ", end="", flush=True)
        accumulated_tokens: list[int] = []
        rendered_text = ""
        first_token_time = None
        last_token_time = None

        while True:
            token_id = q.get()
            if token_id is None:
                break
            now = time.monotonic()
            if first_token_time is None:
                first_token_time = now
            last_token_time = now
            accumulated_tokens.append(token_id)
            diff, rendered_text = decode_stream_incremental(tokenizer, accumulated_tokens, rendered_text)
            if diff:
                print(diff, end="", flush=True)

        thread.join()
        if generation_errors:
            messages.pop()
            print(f"\nGeneration failed: {generation_errors[0]}\n", file=sys.stderr)
            continue

        final_text, rendered_text = decode_stream_incremental(tokenizer, accumulated_tokens, rendered_text)
        if final_text:
            print(final_text, end="", flush=True)

        assistant_text = tokenizer.decode(accumulated_tokens, skip_special_tokens=True)
        last_assistant_text = assistant_text
        messages.append({"role": "assistant", "content": assistant_text})

        ttft_ms = (first_token_time - t_req) * 1000.0 if first_token_time is not None else 0.0
        decode_sec = (
            (last_token_time - first_token_time)
            if (first_token_time is not None and last_token_time is not None and len(accumulated_tokens) > 1)
            else 0.0
        )
        decode_tps = (len(accumulated_tokens) - 1) / decode_sec if decode_sec > 0 else 0.0
        reused = session.last_prefix_reuse_tokens
        prefilled = session.last_prefill_tokens
        print(
            f"\n[{len(accumulated_tokens)} tok | TTFT {ttft_ms:.1f} ms | "
            f"decode {decode_tps:.1f} tok/s | KV reused {reused}/{reused + prefilled}]\n"
        )


if __name__ == "__main__":
    main()
