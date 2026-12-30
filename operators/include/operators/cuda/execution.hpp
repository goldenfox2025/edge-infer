#pragma once

#include <cublas_v2.h>
#include <curand_kernel.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>

#include "tensor_view.hpp"
#include "operators/cuda/direct.hpp"

namespace op::cuda {

// Borrowed CUDA resources and launch limits. Preparation queries the current
// device once. The owner serializes handle use and keeps all buffers alive
// until this stream completes. Views carry no ownership or device dispatch.
struct ExecutionContext {
  cublasHandle_t handle = nullptr;
  cudaStream_t stream = nullptr;
  int device = 0;
  int multiprocessors = 1;
  int max_threads_per_block = 1024;
  std::size_t shared_memory_limit = 0;
  const void* attention_padding = nullptr;
};

ExecutionContext prepare_execution_context(cublasHandle_t handle,
                                           cudaStream_t stream);
// Bind once at the start of a decoder submission, including graph capture.
void bind_execution_context(const ExecutionContext& context);

template <typename T>
struct DenseLinearWeight {
  const T* data = nullptr;
  const T* bias = nullptr;
  int input_features = 0;
  int output_features = 0;
  int leading_dimension = 0;
  cublasOperation_t operation = CUBLAS_OP_T;
};

template <typename T>
struct AwqLinearWeight {
  const int32_t* qweight = nullptr;
  const T* scales = nullptr;
  const int32_t* zeros = nullptr;
  const T* bias = nullptr;
  int input_features = 0;
  int output_features = 0;
  int group_size = 0;
  int padded_groups = 0;
};

template <typename T>
DenseLinearWeight<T> prepare_dense(TensorView<const T, 2> weight,
                                  TensorView<const T, 1> bias = {});
template <typename T>
AwqLinearWeight<T> prepare_awq(TensorView<const int32_t, 2> qweight,
                               TensorView<const T, 2> scales,
                               TensorView<const int32_t, 2> zeros,
                               std::size_t group_size,
                               std::size_t input_features,
                               TensorView<const T, 1> bias = {});
template <typename T>
void linear(const ExecutionContext& context, TensorView<const T, 2> input,
             const DenseLinearWeight<T>& weight, TensorView<T, 2> output);
template <typename T>
void awq_linear(const ExecutionContext& context, TensorView<const T, 2> input,
                 const AwqLinearWeight<T>& weight, TensorView<T, 2> output);

template <typename T>
void add(const ExecutionContext& context, ArrayView<const T> a,
          ArrayView<const T> b, ArrayView<T> output);
template <typename T>
inline void multiply(const ExecutionContext& context, ArrayView<const T> a,
                      ArrayView<const T> b, ArrayView<T> output) {
  multiply<T>(a, b, output, context.stream);
}
template <typename T>
inline void silu(const ExecutionContext& context, ArrayView<const T> input,
                  ArrayView<T> output) {
  silu<T>(input, output, context.stream);
}
template <typename T>
inline void rms_norm(const ExecutionContext& context, ArrayView<const T> input,
                      ArrayView<const T> weight, ArrayView<T> output,
                      std::size_t rows, std::size_t features, float epsilon) {
  rms_norm<T>(input, weight, output, rows, features, epsilon, context.stream);
}
template <typename T>
inline void add_rms_norm(const ExecutionContext& context, ArrayView<T> residual,
                         ArrayView<const T> delta, ArrayView<const T> weight,
                         ArrayView<T> output, std::size_t rows,
                         std::size_t features, float epsilon) {
  add_rms_norm<T>(residual, delta, weight, output, rows, features, epsilon, context.stream);
}
template <typename T>
inline void silu_multiply_split(const ExecutionContext& context,
                                ArrayView<const T> gate_up, ArrayView<T> output,
                                std::size_t rows, std::size_t width) {
  silu_multiply_split<T>(gate_up, output, rows, width, context.stream);
}

template <typename T>
void gather(const ExecutionContext& context, TensorView<const uint32_t, 1> ids,
             TensorView<const T, 2> table, TensorView<T, 2> output);
template <typename T>
void rope(const ExecutionContext& context, TensorView<T, 3> input,
           std::size_t offset, float theta);
template <typename T>
void rope_precomputed(const ExecutionContext& context, TensorView<T, 3> input,
                       TensorView<const float, 2> cache,
                       std::size_t offset = 0,
                       const std::size_t* offsets = nullptr,
                       const int* pingpong = nullptr);
// 3-axis Multimodal RoPE (interleaved or contiguous) matching Qwen3-TTS / Qwen2-VL.
// positions has shape [3, rows] on device (temporal, height, width axes).
// sections sums to head_dim / 2 (e.g. {24, 20, 20} for head_dim=128).
template <typename T>
void mrope_precomputed(const ExecutionContext& context, TensorView<T, 3> input,
                       TensorView<const float, 2> cache,
                       TensorView<const uint32_t, 2> positions,
                       std::array<int, 3> sections, bool interleaved = true);
template <typename T>
void store_kv(const ExecutionContext& context, TensorView<const T, 2> source,
               TensorView<T, 2> capacity, std::size_t offset,
               const std::size_t* device_offset = nullptr);
// Fused optional Q/K RMSNorm + precomputed RoPE + KV cache store.
// Reads packed [rows, (n_heads + 2 * n_kv_heads) * head_dim] QKV projections,
// writes normalized/rotated Q to contiguous q_out [rows, n_heads * head_dim],
// and writes normalized/rotated K and V directly into KV cache capacity slots.
// Preserves exact per-stage BF16 rounding of standalone norm + RoPE + store.
template <typename T>
void qk_rope_store_kv(const ExecutionContext& context,
                      TensorView<const T, 2> qkv,
                      TensorView<T, 2> q_out,
                      TensorView<T, 2> k_cache_capacity,
                      TensorView<T, 2> v_cache_capacity,
                      TensorView<const T, 1> q_norm_weight,
                      TensorView<const T, 1> k_norm_weight,
                      TensorView<const float, 2> rope_cache,
                      std::size_t n_heads, std::size_t n_kv_heads,
                      std::size_t head_dim, float rms_norm_eps,
                      std::size_t position_offset, std::size_t cache_offset,
                      const std::size_t* device_position = nullptr,
                      const std::size_t* device_cache_offset = nullptr,
                      const int* pingpong = nullptr);
// The optimized BF16 width-128 path requires 5 * query_heads * (128 + 2)
// FP32 scratch elements. Branch numerators, maxima and denominators retain
// FP32 precision until the final output is rounded to the operand dtype.
template <typename T>
void attention_decode(const ExecutionContext& context,
                       TensorView<const T, 3> q, TensorView<const T, 3> k,
                       TensorView<const T, 3> v, TensorView<T, 3> output,
                       TensorView<float, 1> workspace);
template <typename T>
void attention_prefill(const ExecutionContext& context,
                        TensorView<const T, 3> q, TensorView<const T, 3> k,
                        TensorView<const T, 3> v, TensorView<T, 3> output,
                        std::size_t offset);
// K/V describe fixed cache capacity; lengths selects the live extent on device.
// The optimized path uses three device pointers to FP32 branch buffers, each
// with query_heads * (128 + 2) elements, and writes empty-branch identities.
template <typename T>
void attention_graph(const ExecutionContext& context,
                      TensorView<const T, 3> q, TensorView<const T, 3> k,
                      TensorView<const T, 3> v, TensorView<T, 3> output,
                      float** branch_outputs, int* lengths, int* pingpong);

// One row of scratch is reused for batch sampling on the same stream.
// Preparation performs the CUB workspace query; submissions allocate nothing.
struct SamplingPlan {
  std::size_t vocabulary = 0;
  std::size_t scaled_offset = 0;
  std::size_t sorted_offset = 0;
  std::size_t indices_offset = 0;
  std::size_t sorted_indices_offset = 0;
  std::size_t sort_offset = 0;
  std::size_t sort_bytes = 0;
  std::size_t total_bytes = 0;
};

SamplingPlan prepare_sampling(const ExecutionContext& context,
                              std::size_t vocabulary);
// Validate request policy before executing a model that will sample its logits.
void validate_sampling_policy(std::size_t vocabulary, float temperature,
                              float top_p, std::size_t top_k, bool has_rng);
template <typename T>
void sample(const ExecutionContext& context, TensorView<const T, 2> logits,
             TensorView<uint32_t, 1> tokens, TensorView<float, 1> probabilities,
             TensorView<unsigned char, 1> workspace, const SamplingPlan& plan,
             float temperature, float top_p, std::size_t top_k,
             curandState* states);
template <typename T>
void token_probability(const ExecutionContext& context,
                       TensorView<const T, 2> logits, std::size_t row,
                       uint32_t token, float* probability);

// In-place single-row logits processor for speech/autoregressive decoding:
// 1. Suppresses tokens in [suppress_begin, suppress_end) except keep_token_id.
// 2. Optionally suppresses keep_token_id (e.g. min_new_tokens guard).
// 3. Applies HuggingFace repetition_penalty once per unique token in history.
template <typename T>
void apply_logits_policy(const ExecutionContext& context,
                         TensorView<T, 1> logits,
                         uint32_t suppress_begin, uint32_t suppress_end,
                         uint32_t keep_token_id, bool suppress_keep_token,
                         const uint32_t* device_history,
                         std::size_t history_len,
                         float repetition_penalty);

// Single-frame GPU codec embedding sum + optional aligned text addition.
// tables_dev points to device array of num_codebooks pointers [vocab_g, hidden];
// codes_dev points to device array of num_codebooks uint32_t token IDs.
// Accumulates all codebooks in FP32, rounds once to T, then adds optional text_row in T.
template <typename T>
void compose_tts_frame_device(const ExecutionContext& context,
                              const T* const* tables_dev,
                              const uint32_t* codes_dev,
                              std::size_t num_codebooks,
                              const T* aligned_text_row,
                              T* output_row,
                              std::size_t hidden_size);

}  // namespace op::cuda
