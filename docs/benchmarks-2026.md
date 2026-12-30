# Benchmark & Parity Record (2026)

All measurements below were collected on a single consumer laptop GPU under
single-user workload conditions (batch size = 1).

## Environment

| Property | Value |
| --- | --- |
| GPU | NVIDIA GeForce RTX 4070 Laptop GPU (`sm_89`, 8188 MiB GDDR6, 256 GB/s theoretical) |
| OS / Environment | WSL2 Ubuntu 24.04 on Windows |
| CUDA / Host Compiler | CUDA 12.4.99 (`nvcc`), GCC 12.4.0 (`g++-12`), CMake Release |
| Python (for Python/TTS tests) | Python 3.12.2, pybind11 2.13.6, PyTorch 2.7.0, Transformers 4.57.3, safetensors 0.5.3 |

## Language Models (Native C++ `edge_bench` & Python `model_bridge`)

Command:

```sh
./build/edge_bench --model /path/to/<MODEL> --type <TYPE> --capacity 1024
```

### Before vs After Summary (Greedy `top_k=1`, CUDA Graph default ON after optimization)

| Model (`type`) | Baseline Decode (default / `g=1`) | Optimized Decode (`g=1`) | Baseline TTFT (64 tok) | Optimized TTFT (64 tok) | Cold Load (`mmap -> CUDA`) | VRAM Delta (Weights / Tied Head) | Prefix KV Reuse (512 -> 520 tok) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `Qwen3-0.6B` (`qwen3_bf16`) | 120.8 / 148.9 tok/s | **176.0 tok/s** (5.68 ms/tok) | 10.13 ms | **7.31 ms** (8761 tok/s) | 413 ms | **1280 MiB** (1136.9 MiB, tied=yes) | 39.40 -> **9.00 ms** (**4.4x**, EXACT) |
| `Qwen3-0.6B-AWQ` (`qwen3_awq`) | 141.1 / 222.7 tok/s | **274.8–302.4 tok/s** (3.31–3.64 ms/tok) | 38.93 ms | **7.34 ms** (8723 tok/s) | 204 ms | **658 MiB** (515.1 MiB, tied=yes) | 54.18 -> **9.11 ms** (**5.9x**, EXACT) |
| `Qwen3-1.7B-AWQ` (`qwen3_awq`) | 88.9 / 97.5 tok/s | **144.3–153.2 tok/s** (6.53–6.93 ms/tok) | 89.20 ms | **17.87 ms** (3581 tok/s) | 411 ms | **1434 MiB** (1292.0 MiB, tied=yes) | 133.08 -> **16.21 ms** (**8.2x**, EXACT) |
| `Qwen2.5-1.5B` (`qwen_bf16`) | — | **74.6 tok/s** (13.41 ms/tok) | — | **15.65 ms** (4090 tok/s) | 6672 ms (cold OS cache) | **3018 MiB** (2944.4 MiB, tied=yes) | 75.38 -> **16.28 ms** (**4.6x**, EXACT) |

Stochastic decode (`top_k=20, temp=0.7`) on `Qwen3-0.6B-AWQ` reaches **285.8 tok/s**
and on `Qwen3-1.7B-AWQ` reaches **136.3 tok/s** using the 2-stage exact Radix Top-K kernel.

Note on greedy speculative decoding (`Qwen3-1.7B-AWQ` target + `Qwen3-0.6B-AWQ` draft):
ordinary single-token decode now runs with a single-sync CUDA Graph (`~145–153 tok/s`),
which currently outperforms eager un-graphed speculative verification (`~85 tok/s`) on
this model pair. Furthermore, 1-ULP BF16 differences between `M=1` GEMV and `M=5` MMA GEMM
can flip razor-thin greedy ties after dozens of identical tokens.

### Key Kernel Speedups (Isolated CUDA Event Microbenchmarks on RTX 4070)

| Kernel | Before | After | Speedup |
| --- | --- | --- | --- |
| Greedy Sampling (`V=151936`, CUB sort -> 2-stage vectorized ArgMax) | 108.6 us | 12.3 us | **8.8x** |
| AWQ GEMM (`1.7B` `M=64`, `K=2048, N=6144` gate/up) | 531.7 us | 78.1 us | **6.8x** |
| AWQ GEMM (`1.7B` `M=64`, `K=6144, N=2048` down) | 578.3 us | 95.0 us | **6.1x** |
| AWQ GEMV (`1.7B` `M=1`, `K=6144, N=2048` down) | 42.6 us | 19.3 us | **2.2x** |
| AWQ GEMV (`0.6B` `M=1`, QKV) | 19.9 us | 9.0 us (242 GB/s) | **2.2x** |
| Decode FlashAttention (`seq=1024, 16Q/8KV, d=128`) | 52.3 us | 20.0 us | **2.6x** |

## Native Qwen3-TTS 12Hz 0.6B CustomVoice

Checkpoint: `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` (local ext4 copy).

Command:

```sh
python tools/validation/test_qwen3_tts_parity.py \
  --model-dir /path/to/Qwen3-TTS-12Hz-0.6B-CustomVoice
```

### Memory & Load

- **Cold load (native C++ mmap + 12Hz vocoder)**: `1148.2 ms`
- **Native GPU weight storage**: `1134.2 MiB` (the 622 MiB `[151936, 2048]` `text_embedding` table stays zero-copy `mmap` on host)
- **Total VRAM delta (Talker 28L + Code Predictor 5L + KV caches + 12Hz Vocoder)**: `1726.0 MiB`
- **Combined single-GPU deployment**: `Qwen3-1.7B-AWQ` + `Qwen3-TTS-12Hz-0.6B-CustomVoice` run simultaneously on the 8 GB RTX 4070 Laptop GPU (`frontend/server.py`, multi-turn SSE chat at `159.7 tok/s` with prefix KV reuse + `/v1/audio/speech` at `RTF=0.241`).

### Parity & Performance

| Check / Workload | Measured Result |
| --- | --- |
| `Qwen3TtsVocoder12Hz` vs official `Qwen3TTSTokenizerV2Decoder` (16 frames, 1.28 s) | `max_abs_diff = 0.000e+00`, `mean_abs_diff = 0.000e+00` (`23.25 ms` compute, `0.27 ms` H2D+D2H) |
| Native Talker + Code Predictor vs official PyTorch HF (greedy, 19 frames) | Frame 0: 13/16 consecutive codebooks exact; primary `c0`: first 11 consecutive frames exact (`14/19` overall); **318.3 ms (15.65 ms/fr)** vs **2664.1 ms (140.21 ms/fr)** (**8.37x** faster; **12.4x** vs cold-session HF `194.02 ms/fr`) |
| Chinese synthesis (`vivian`, `top_k=50, temp=0.9`, 99 frames / 7.92 s audio, `eos=True`) | Prefill `5.3 ms` + Decode `1631.4 ms` (`16.48 ms/fr`) + Vocoder `133.5 ms` + Xfer `0.7 ms` = `1773.1 ms` (**RTF 0.224**, **4.47x realtime**) |
| English synthesis (`ryan`, `top_k=50, temp=0.9`, 83 frames / 6.64 s audio, `eos=True`) | Prefill `5.5 ms` + Decode `1337.8 ms` (`16.12 ms/fr`) + Vocoder `105.5 ms` + Xfer `0.7 ms` = `1450.5 ms` (**RTF 0.218**, **4.58x realtime**) |
| Streaming chunked synthesis (8-frame chunks, `left_context=12`, 6.72 s audio) | **First-audio latency `213.8 ms`**, overall **RTF `0.250`** (**4.0x realtime**) |
