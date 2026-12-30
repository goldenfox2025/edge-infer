#!/usr/bin/env python3
"""Validate native Qwen3-TTS 12Hz 0.6B Talker, Code Predictor, and 12Hz Vocoder.

Compares:
1. Standalone `frontend.tts_vocoder.Qwen3TtsVocoder12Hz` vs official reference
   `Qwen3TTSTokenizerV2Decoder` on identical multi-codebook inputs.
2. Native C++/CUDA `model_bridge.TtsModel` (CUDA Graph vs eager) and against
   the official PyTorch reference `Qwen3TTSForConditionalGeneration` in greedy mode.
3. Real Chinese & English CustomVoice WAV synthesis with VRAM, RTF, and streaming
   first-audio latency telemetry.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time
import types

import numpy as np
import torch


def _stub_unused_ref_audio_deps() -> None:
    """Stub optional audio-I/O packages imported by upstream qwen_tts.__init__."""
    import importlib.machinery

    for mod_name in ("librosa", "librosa.filters", "soundfile", "sox", "onnxruntime"):
        if mod_name not in sys.modules:
            try:
                __import__(mod_name)
            except ImportError:
                stub = types.ModuleType(mod_name)
                stub.__spec__ = importlib.machinery.ModuleSpec(mod_name, None)
                if mod_name == "librosa.filters":
                    stub.mel = lambda *a, **kw: None
                sys.modules[mod_name] = stub
    if "librosa" in sys.modules and "librosa.filters" in sys.modules:
        setattr(sys.modules["librosa"], "filters", sys.modules["librosa.filters"])


def check_vocoder_parity(model_dir: Path, ref_repo: Path | None) -> None:
    from frontend.tts_vocoder import Qwen3TtsVocoder12Hz

    tok_dir = model_dir / "speech_tokenizer"
    voc = Qwen3TtsVocoder12Hz.from_pretrained(tok_dir, device="cuda", dtype=torch.float32)

    rng = np.random.default_rng(123)
    codes_tk = rng.integers(0, 2048, size=(16, 16), dtype=np.int64)
    # Warmup cuDNN kernels once before measuring steady decode latency
    _ = voc.decode_frames(codes_tk)
    wav_ours, stats = voc.decode_frames(codes_tk)
    assert wav_ours.shape == (16 * 1920,), f"Unexpected wav shape: {wav_ours.shape}"
    assert np.all(np.isfinite(wav_ours)), "Non-finite samples in vocoder output"
    print(
        f"[vocoder] 16 frames (1.28s) decoded in {stats['vocoder_ms']:.2f} ms "
        f"(xfer={stats['transfer_ms']:.2f} ms), peak={np.max(np.abs(wav_ours)):.4f}"
    )

    if ref_repo is not None and ref_repo.exists():
        _stub_unused_ref_audio_deps()
        sys.path.insert(0, str(ref_repo))
        from qwen_tts.core.tokenizer_12hz.configuration_qwen3_tts_tokenizer_v2 import (
            Qwen3TTSTokenizerV2Config,
        )
        from qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import (
            Qwen3TTSTokenizerV2Decoder,
        )
        import json
        from safetensors import safe_open

        cfg_dict = json.loads((tok_dir / "config.json").read_text(encoding="utf-8"))
        v2_cfg = Qwen3TTSTokenizerV2Config(**cfg_dict)
        ref_dec = Qwen3TTSTokenizerV2Decoder(v2_cfg.decoder_config)
        state = {}
        with safe_open(str(tok_dir / "model.safetensors"), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("decoder."):
                    state[k[len("decoder.") :]] = f.get_tensor(k)
        ref_dec.load_state_dict(state, strict=True)
        ref_dec.to("cuda", dtype=torch.float32).eval()
        with torch.inference_mode():
            codes_bkt = torch.from_numpy(codes_tk).transpose(0, 1).unsqueeze(0).cuda()
            wav_ref = ref_dec(codes_bkt).squeeze(0).squeeze(0).cpu().numpy()
        max_diff = float(np.max(np.abs(wav_ours - wav_ref)))
        mean_diff = float(np.mean(np.abs(wav_ours - wav_ref)))
        print(
            f"[vocoder parity vs official Qwen3TTSTokenizerV2Decoder] "
            f"max_abs_diff={max_diff:.3e}, mean_abs_diff={mean_diff:.3e}"
        )
        assert max_diff < 1e-4, f"Vocoder parity failed: max_abs_diff={max_diff}"
        del ref_dec
        torch.cuda.empty_cache()

    del voc
    torch.cuda.empty_cache()


def check_native_tts_and_parity(model_dir: Path, ref_repo: Path | None, out_dir: Path) -> None:
    import model_bridge
    from frontend.tts import Qwen3TtsPipeline, save_wav

    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    vram_free_before, vram_total = torch.cuda.mem_get_info()

    pipe = Qwen3TtsPipeline(model_dir, max_context_tokens=1024, graph=True, vocoder_device="cuda")
    torch.cuda.synchronize()
    vram_free_after, _ = torch.cuda.mem_get_info()
    vram_delta_mb = (vram_free_before - vram_free_after) / (1024.0 * 1024.0)
    weight_mb = pipe.native_model.weight_storage_bytes / (1024.0 * 1024.0)
    print(
        f"[load] Qwen3TtsPipeline loaded in {pipe.load_ms:.1f} ms | "
        f"native GPU weights={weight_mb:.1f} MiB (622 MiB text_embedding kept mmap on host) | "
        f"total VRAM delta (Talker+CP+KV+Vocoder)={vram_delta_mb:.1f} MiB"
    )
    print(f"[info] speakers={pipe.speakers}, languages={pipe.languages}")

    # 1. Eager vs CUDA Graph deterministic greedy parity on real 0.6B weights
    test_text = "你好，欢迎使用本地语音合成引擎。"
    input_ids = pipe.format_prompt_ids(test_text)

    pipe.session.set_graph_enabled(False)
    r_eager = pipe.session.synthesize_custom_voice(
        input_ids=input_ids,
        speaker="vivian",
        language="chinese",
        non_streaming_mode=True,
        max_new_tokens=20,
        min_new_tokens=2,
        temperature=0.0,
        top_p=1.0,
        top_k=1,
        repetition_penalty=1.05,
        subtalker_temperature=0.0,
        subtalker_top_p=1.0,
        subtalker_top_k=1,
    )
    pipe.session.set_graph_enabled(True)
    # Warm up graph capture once, then measure
    _ = pipe.session.synthesize_custom_voice(
        input_ids=input_ids,
        speaker="vivian",
        language="chinese",
        non_streaming_mode=True,
        max_new_tokens=4,
        min_new_tokens=2,
        temperature=0.0,
        top_p=1.0,
        top_k=1,
        repetition_penalty=1.05,
        subtalker_temperature=0.0,
        subtalker_top_p=1.0,
        subtalker_top_k=1,
    )
    r_graph = pipe.session.synthesize_custom_voice(
        input_ids=input_ids,
        speaker="vivian",
        language="chinese",
        non_streaming_mode=True,
        max_new_tokens=20,
        min_new_tokens=2,
        temperature=0.0,
        top_p=1.0,
        top_k=1,
        repetition_penalty=1.05,
        subtalker_temperature=0.0,
        subtalker_top_p=1.0,
        subtalker_top_k=1,
    )
    ce = np.asarray(r_eager.codes, dtype=np.int64).reshape(r_eager.num_frames, 16)
    cg = np.asarray(r_graph.codes, dtype=np.int64).reshape(r_graph.num_frames, 16)
    n_eg = min(len(ce), len(cg))
    assert np.array_equal(ce[0], cg[0]), "Frame 0 CUDA Graph TTS diverged from eager!"
    c0_eg = int(np.sum(ce[:n_eg, 0] == cg[:n_eg, 0]))
    print(
        f"[graph parity] frame0=EXACT (16/16), primary c0={c0_eg}/{n_eg} across {n_eg} frames | "
        f"eager={r_eager.decode_ms/max(r_eager.num_frames,1):.2f} ms/frame vs "
        f"graph={r_graph.decode_ms/max(r_graph.num_frames,1):.2f} ms/frame"
    )

    # 2. Synthesize real expressive Chinese & English WAVs + streaming first-audio latency
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = [
        ("zh", "你好，我是本地运行的边缘语音引擎，速度很快，显存占用很低。", "vivian", "chinese"),
        ("en", "Hello! Edge infer is running natively on your GPU with fast local speech synthesis.", "ryan", "english"),
    ]
    for tag, text, spk, lang in samples:
        wav, st = pipe.synthesize(
            text=text,
            speaker=spk,
            language=lang,
            non_streaming_mode=True,
            max_new_tokens=256,
            temperature=0.9,
            top_p=1.0,
            top_k=50,
            repetition_penalty=1.05,
            subtalker_temperature=0.9,
            subtalker_top_p=1.0,
            subtalker_top_k=50,
            seed=42,
        )
        out_path = out_dir / f"edge_tts_{tag}_{spk}.wav"
        save_wav(out_path, wav, pipe.sample_rate)
        rms = float(np.sqrt(np.mean(wav**2))) if len(wav) else 0.0
        peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
        print(
            f"[synth {tag}/{spk}] frames={st.num_frames} ({st.audio_seconds:.2f}s audio, eos={st.stopped_by_eos}) | "
            f"prefill={st.prefill_ms:.1f}ms, decode={st.decode_ms:.1f}ms ({st.decode_ms/max(st.num_frames,1):.2f}ms/fr), "
            f"vocoder={st.vocoder_ms:.1f}ms, xfer={st.transfer_ms:.1f}ms, total={st.total_ms:.1f}ms, "
            f"RTF={st.rtf:.3f} ({1.0/st.rtf:.2f}x realtime) | rms={rms:.4f}, peak={peak:.4f} -> {out_path}"
        )
        assert st.num_frames >= 5 and rms > 0.01, f"Unexpected silent/empty audio for {tag}"

    # Streaming first-audio latency test (chunk=8 frames = 640 ms)
    first_chunk_ms = None
    t_stream0 = time.perf_counter()
    chunk_samples = 0

    def on_chunk(audio_chunk: np.ndarray, idx: int) -> bool:
        nonlocal first_chunk_ms, chunk_samples
        if first_chunk_ms is None:
            first_chunk_ms = (time.perf_counter() - t_stream0) * 1000.0
        chunk_samples += len(audio_chunk)
        return True

    st_stream = pipe.synthesize_streaming_chunks(
        text="这是一段流式语音合成测试，首批音频会在几百毫秒内输出。",
        speaker="vivian",
        language="chinese",
        chunk_frames=8,
        left_context_frames=12,
        on_chunk=on_chunk,
        max_new_tokens=200,
        seed=42,
    )
    print(
        f"[streaming] first_audio_latency={first_chunk_ms:.1f} ms | "
        f"total_audio={chunk_samples/pipe.sample_rate:.2f}s | RTF={st_stream.rtf:.3f}"
    )

    # 3. Optional greedy parity check against official PyTorch Qwen3TTSForConditionalGeneration
    codes_native = np.asarray(r_graph.codes, dtype=np.int64).reshape(r_graph.num_frames, 16)
    del pipe
    torch.cuda.empty_cache()

    if ref_repo is not None and ref_repo.exists():
        print("[ref] Loading official PyTorch Qwen3TTSForConditionalGeneration for greedy parity...")
        _stub_unused_ref_audio_deps()
        sys.path.insert(0, str(ref_repo))
        from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSConfig
        from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSForConditionalGeneration
        import json
        from safetensors import safe_open

        cfg_dict = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        tts_cfg = Qwen3TTSConfig(**cfg_dict)
        tts_cfg.talker_config._attn_implementation = "eager"
        tts_cfg.talker_config.code_predictor_config._attn_implementation = "eager"
        ref_model = Qwen3TTSForConditionalGeneration(tts_cfg)
        state = {}
        with safe_open(str(model_dir / "model.safetensors"), framework="pt", device="cpu") as f:
            for k in f.keys():
                state[k] = f.get_tensor(k)
        ref_model.load_state_dict(state, strict=True)
        ref_model.to(device="cuda", dtype=torch.bfloat16).eval()
        ids_t = torch.tensor([input_ids], dtype=torch.long, device="cuda")
        t_ref0 = time.perf_counter()
        with torch.inference_mode():
            ref_codes_list, _ = ref_model.generate(
                input_ids=[ids_t],
                languages=["chinese"],
                speakers=["vivian"],
                non_streaming_mode=True,
                max_new_tokens=20,
                do_sample=False,
                subtalker_dosample=False,
                repetition_penalty=1.05,
            )
        torch.cuda.synchronize()
        ref_ms = (time.perf_counter() - t_ref0) * 1000.0
        codes_ref = ref_codes_list[0].cpu().numpy()
        n_cmp = min(len(codes_native), len(codes_ref))
        c0_matches = int(np.sum(codes_native[:n_cmp, 0] == codes_ref[:n_cmp, 0]))
        all_matches = int(np.sum(codes_native[:n_cmp] == codes_ref[:n_cmp]))
        first_c0_diff = next(
            (i for i in range(n_cmp) if codes_native[i, 0] != codes_ref[i, 0]), None
        )
        print(
            f"[ref greedy parity] frames={n_cmp} | primary c0 exact={c0_matches}/{n_cmp} "
            f"(first_c0_diff={first_c0_diff}) | total codes exact={all_matches}/{n_cmp*16} | "
            f"PyTorch HF={ref_ms:.1f}ms ({ref_ms/max(n_cmp,1):.2f}ms/fr) vs "
            f"edge-infer native={r_graph.prefill_ms + r_graph.decode_ms:.1f}ms "
            f"({r_graph.decode_ms/max(r_graph.num_frames,1):.2f}ms/fr) "
            f"[{ref_ms / max(r_graph.prefill_ms + r_graph.decode_ms, 0.1):.2f}x speedup]"
        )
        print("  native frame 0:", codes_native[0].tolist())
        print("  ref    frame 0:", codes_ref[0].tolist())
        if n_cmp > 1:
            print("  native frame 1:", codes_native[1].tolist())
            print("  ref    frame 1:", codes_ref[1].tolist())
        del ref_model
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Path to local Qwen3-TTS-12Hz-0.6B-CustomVoice checkpoint directory.",
    )
    parser.add_argument(
        "--ref-repo",
        type=Path,
        default=None,
        help="Optional path to local QwenLM/Qwen3-TTS reference checkout for numerical parity.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/edge_tts_samples"))
    parser.add_argument("--skip-ref", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, os.environ.get("BUILD_DIR", str(repo_root / "build")))

    ref = None if args.skip_ref else args.ref_repo
    check_vocoder_parity(args.model_dir, ref)
    check_native_tts_and_parity(args.model_dir, ref, args.out_dir)


if __name__ == "__main__":
    main()
