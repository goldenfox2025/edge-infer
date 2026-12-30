# edge-infer

An independently maintained C++17/CUDA inference library for language models
on NVIDIA devices, with shared prepared weights, independent bounded sessions
and direct operators.
The maintained branch is `master`. The repository was previously named
`LLM_infer`; its history is preserved.

The primary maintainer is [goldenfox2025](https://github.com/goldenfox2025),
responsible for the project's architecture, operator and runtime development,
memory/session design, validation, and maintenance. The current implementation
has its own architecture and roadmap. Development is maintained independently
from the early Rust exercise repository.

Licensed under [GNU GPL version 3](LICENSE). See
[third-party notices](THIRD_PARTY_NOTICES.md) for retained source attribution.

## Structure

```text
core/                Tensor ownership, zero-copy mmap host views, fixed views, workspace planning
operators/           Independent CPU references and direct CUDA kernels (BF16/AWQ/FlashDecoding/MRoPE)
runtime/             Prepared models, fused decoder, sessions, KV cache, native safetensors loader, Qwen3-TTS
apps/                Standalone C++ tools (`edge_bench` zero-Python/zero-PyTorch benchmark)
bindings/python/     Optional Python bindings (`Model`, `Session`, `TtsModel`, `TtsSession`)
frontend/            Terminal chat, standalone 12Hz TTS vocoder, and single-user Chat + Voice server/UI
tools/validation/    Reproducible checkpoint, numerical parity, and reference checks
```

The compute library depends on CUDA/cuBLAS and portable core headers. It has no
model-runtime, Python, Tensor-ownership, operator-factory or global-pool dependency.
Operators receive fixed-rank borrowed views, explicit execution resources and
caller-owned scratch. Models compose those operators through one fused transformer
decoder (`qkv`, `qk_rope_store_kv`, `add_rms_norm`, `gate_up`, `silu_multiply_split`),
shared by prefill, eager decode and CUDA Graph decode.

A prepared model owns immutable weights with tied-embedding VRAM deduplication
and zero-extra-VRAM contiguous QKV / Gate+Up packing. Each session owns its
stream, handle, KV cache, pinned control block, CUDA Graphs (enabled by default
for single-user low-latency decode), automatic exact prefix KV-cache reuse, and
planned workspace. Decode storage is fixed; prefill storage grows at a
preparation boundary and is reused.

See [architecture](docs/architecture.md), [native API](docs/native-runtime.md),
[Python API](docs/python-api.md), [operators](operators/README.md),
[speech integration](docs/speech-integration.md) and
[2026 benchmarks](docs/benchmarks-2026.md).

## Implemented scope

| Area | Current scope |
| --- | --- |
| Language models | Qwen3 and Qwen2/Llama-style dense & 4-bit AWQ CUDA decoders; zero-copy C++ `mmap` safetensors loader |
| Sessions | Shared weights with tied-head VRAM dedup, CUDA Graph decode (single sync/token), exact multi-turn Prefix KV Reuse |
| Generation | Fast vectorized ArgMax, 2-stage exact Radix Top-K (`top_k <= 64`), CUB fallback (`top_k <= 1024`), greedy speculative decoding |
| Speech (Qwen3-TTS 12Hz 0.6B) | Native CUDA Talker (28L) + Code Predictor (5L) + Interleaved MRoPE + Conditioning (host-mmap `text_embedding`, CUDA Graphs, 1 sync/frame) + standalone 24 kHz 12Hz neural vocoder |
| Single-user UX | Native C++ `edge_bench`, upgraded CLI chat (`frontend/chat.py`), and zero-framework local Chat + Voice server/workbench (`frontend/server.py`, OpenAI-compatible `/v1/chat/completions` & `/v1/audio/speech`) |
| CPU | FP32 model reference and portable operator references; no optimized heterogeneous executor yet |
| Platforms | Local verification on RTX 4070 Laptop / WSL Ubuntu 24.04 (CUDA 12.4, GCC 12); Jetson validation pending |

The native 12Hz audio vocoder port (replacing the standalone Torch decoder bridge
with pure C++/CUDA Conv1d/ConvTranspose1d/SnakeBeta kernels) and Jetson/ARM64
port remain follow-up gates. See [speech integration](docs/speech-integration.md)
and [2026 benchmarks](docs/benchmarks-2026.md) for exact hardware, revision,
parity, and performance records.

## Portable tests

Requirements: CMake 3.20+ and a C++17 compiler. No CUDA, Python or model download
is required.

```sh
cmake -S . -B build-cpu-tests \
  -DEDGE_INFER_BUILD_RUNTIME=OFF -DEDGE_INFER_BUILD_PYTHON=OFF \
  -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build-cpu-tests --parallel 2
ctest --test-dir build-cpu-tests --output-on-failure
```

On Linux/WSL, `bash scripts/test.sh` runs this workflow. The operator API also
builds independently:

```sh
cmake -S operators -B build-operators \
  -DEDGE_INFER_OPERATORS_ENABLE_CUDA=OFF -DBUILD_TESTING=ON
cmake --build build-operators --parallel 2
ctest --test-dir build-operators --output-on-failure
```

## Native CUDA build

Use a supported Linux CUDA/compiler combination and an NVIDIA driver. Local
verification uses CUDA 12.0, GCC 12 and compute capability 89. Native Windows
and Jetson/JetPack support have not been established.

```sh
cmake -S . -B build-native \
  -DEDGE_INFER_BUILD_RUNTIME=ON -DEDGE_INFER_BUILD_PYTHON=OFF \
  -DCMAKE_CXX_COMPILER=g++-12 -DCMAKE_CUDA_HOST_COMPILER=g++-12 \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build build-native --parallel 2
ctest --test-dir build-native --output-on-failure
```

Applications can add this checkout with CMake and link `EdgeInfer::runtime` or
the independent `EdgeInfer::operators_cuda` target. Checkpoint parsing and
tokenization belong to the application/frontend; the native API accepts
validated Tensor weight maps and configuration.

```cpp
auto model = std::make_shared<Qwen3Model<__nv_bfloat16>>(weights, config);
auto first = Qwen3Session<__nv_bfloat16>::create(model, 1024);
auto second = first->new_session(512);

auto logits = first->prefill(std::vector<uint32_t>{3, 7, 11});
logits = first->decode(uint32_t{19});
first->reset();
```

Each session starts with empty history. `prefill` replaces history, `decode`
appends, and `reset` preserves allocations. Returned logits borrow session
storage until its next operation. Successful calls complete before returning;
applications serialize operations within a session. Failed completion makes
that session unusable; see native integration for recovery and borrowed-storage
lifetimes.

## Python, local chat, and Chat + Voice workbench

Build with Python bindings:

```sh
PYTHON_BIN=python bash scripts/build.sh -- \
  -DCMAKE_CXX_COMPILER=g++-12 -DCMAKE_CUDA_HOST_COMPILER=g++-12 \
  -DCMAKE_CUDA_ARCHITECTURES=89
ctest --test-dir build --output-on-failure
```

Zero-Python / zero-PyTorch native benchmark CLI:

```sh
./build/edge_bench --model /path/to/Qwen3-1.7B-AWQ --type qwen3_awq --capacity 1024
```

Terminal chat (loads directly via native C++ `mmap` safetensors, with optional TTS `/speak`):

```sh
PYTHON_BIN=python bash scripts/run.sh \
  --model_path /path/to/Qwen3-1.7B-AWQ \
  --model_type qwen3_awq --device cuda \
  --context_capacity 2048 --no_think \
  --tts_model_path /path/to/Qwen3-TTS-12Hz-0.6B-CustomVoice
```

Single-user local Chat + Voice server and offline web workbench (runs both
`Qwen3-1.7B-AWQ` and `Qwen3-TTS-12Hz-0.6B-CustomVoice` simultaneously in ~3.1 GiB VRAM):

```sh
PYTHON_BIN=python bash scripts/serve.sh \
  --model_path /path/to/Qwen3-1.7B-AWQ --model_type qwen3_awq \
  --tts_model_path /path/to/Qwen3-TTS-12Hz-0.6B-CustomVoice \
  --host 127.0.0.1 --port 8080
```

`model_bridge.Model.from_pretrained(...)` loads local safetensors checkpoints
directly in C++ without PyTorch. `model.new_session(capacity)` creates
independent state with CUDA Graph decode and automatic exact prefix KV reuse
enabled by default. Loading never downloads models or executes checkpoint code.

## Development and validation

Keep code, comments and documentation in English. Add numerical operator checks
for new semantics and reference-model checks for new architectures. Record the
device, checkpoint revision, commands and measured scope before reporting
performance or compatibility. See [roadmap](docs/roadmap.md),
[speech integration](docs/speech-integration.md),
[CPU/GPU cooperation](docs/heterogeneous-inference.md) and [validation tools](tools/README.md).

CI runs portable tests and a GPU-free CUDA 12.0.1/GCC 12 build with CPU binding
integration. GPU tests use explicit skip code 77 when hardware is absent;
compilation and skipped tests do not establish GPU numerical correctness.
The [Docker recipe](Dockerfile) uses the same desktop toolchain. Its local build
status is recorded separately from native testing.

See [project origin and attribution](docs/project-origin.md) for the early Rust
exercise origin, the independently maintained C++/CUDA implementation, and the
current licensing status. Historical commits and author attribution are retained.
