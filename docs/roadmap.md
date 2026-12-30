# Development roadmap

`edge-infer` targets on-device single-user language and speech inference.
`master` is the maintained branch. Native `mmap` safetensors loading, fused
BF16/AWQ CUDA kernels, single-sync CUDA Graph decode, automatic multi-turn
Prefix KV Reuse, and an audible Qwen3-TTS 12Hz 0.6B CustomVoice path (native
C++/CUDA Talker + Code Predictor + Interleaved MRoPE + standalone 12Hz neural
vocoder bridge, plus local Chat + Voice server/UI) are implemented and measured
on RTX 4070 Laptop GPU (see [benchmarks-2026.md](benchmarks-2026.md)).

Remaining speech and platform milestones:

1. Port the 12Hz audio decoder (`Conv1d`, `ConvTranspose1d`, `SnakeBeta`,
   sliding-window pre-transformer) to pure C++/CUDA so end-to-end TTS has zero
   PyTorch dependency, verified against identical audio codes and tolerances.
2. Add Base checkpoint speaker-encoder / ICL voice cloning and extended
   long-form streaming boundary/cancellation stress tests.
3. Optimize speculative verification with CUDA Graphs (or keep ordinary
   CUDA-Graphed single-token decode as the primary fast path) and validate
   distribution-correct stochastic speculation only with independent tests.
4. Validate language and speech builds on a specific Jetson board/JetPack
   release (ARM64 toolchain, memory budget, precision, sustained thermals).

Keep operators independently consumable. Introduce shared abstractions when
existing implementations require them.

CPU/GPU cooperation is a future direction. See the
[heterogeneous inference research note](heterogeneous-inference.md) for the
tentative Strata reference, source evidence and the different requirements of
dense models, speech, sparse MoE and Jetson. No heterogeneous executor or
automatic placement capability is implemented yet.
