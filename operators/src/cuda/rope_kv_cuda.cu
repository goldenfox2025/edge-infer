#include "operators/cuda/execution.hpp"
#include "cuda/execution_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace op::cuda {
namespace {

using internal::check_cuda;
using internal::checked_int;
using internal::require_dense_view;
using internal::require_head_view;

template <typename T>
__global__ void rotate_kernel(T* data, std::size_t row_stride, std::size_t head_dim,
                               std::size_t offset, float theta, const float* cache,
                               std::size_t cache_stride, const std::size_t* offsets,
                               const int* pingpong) {
  const std::size_t pair = threadIdx.x;
  const std::size_t half = head_dim / 2;
  if (pair >= half) return;
  const std::size_t position = blockIdx.x + (offsets ? offsets[pingpong ? *pingpong : 0] : offset);
  float sine, cosine;
  if (cache) {
    sine = cache[position * cache_stride + pair * 2];
    cosine = cache[position * cache_stride + pair * 2 + 1];
  } else {
    const float exponent = (2.0f * pair) / static_cast<float>(head_dim);
    const float power = static_cast<float>(pow(static_cast<double>(theta),
                                              static_cast<double>(exponent)));
    const float frequency = __fdiv_rn(1.0f, power);
    const float angle = __fmul_rn(static_cast<float>(position), frequency);
    sine = static_cast<float>(sin(static_cast<double>(angle)));
    cosine = static_cast<float>(cos(static_cast<double>(angle)));
  }
  T* head = data + static_cast<std::size_t>(blockIdx.x) * row_stride + blockIdx.y * head_dim;
  const float x = static_cast<float>(head[pair]);
  const float y = static_cast<float>(head[pair + half]);
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    sine = __bfloat162float(__float2bfloat16_rn(sine));
    cosine = __bfloat162float(__float2bfloat16_rn(cosine));
    const float x_cosine = __bfloat162float(__float2bfloat16_rn(x * cosine));
    const float y_sine = __bfloat162float(__float2bfloat16_rn(y * sine));
    const float x_sine = __bfloat162float(__float2bfloat16_rn(x * sine));
    const float y_cosine = __bfloat162float(__float2bfloat16_rn(y * cosine));
    head[pair] = __float2bfloat16_rn(x_cosine - y_sine);
    head[pair + half] = __float2bfloat16_rn(x_sine + y_cosine);
  } else {
    head[pair] = static_cast<T>(x * cosine - y * sine);
    head[pair + half] = static_cast<T>(x * sine + y * cosine);
  }
}

template <typename T>
__global__ void mrotate_kernel(T* data, std::size_t row_stride, std::size_t head_dim,
                               const float* cache, std::size_t cache_stride,
                               const uint32_t* positions, std::size_t rows,
                               int sec0, int sec1, int sec2, bool interleaved) {
  const std::size_t pair = threadIdx.x;
  const std::size_t half = head_dim / 2;
  if (pair >= half) return;
  const std::size_t row = blockIdx.x;
  int axis = 0;
  if (interleaved) {
    const int p = static_cast<int>(pair);
    if (p < sec1 * 3 && (p % 3) == 1) {
      axis = 1;
    } else if (p < sec2 * 3 && (p % 3) == 2) {
      axis = 2;
    } else {
      axis = 0;
    }
  } else {
    const int p = static_cast<int>(pair);
    if (p < sec0) axis = 0;
    else if (p < sec0 + sec1) axis = 1;
    else axis = 2;
  }
  const std::size_t position = positions[static_cast<std::size_t>(axis) * rows + row];
  float sine = cache[position * cache_stride + pair * 2];
  float cosine = cache[position * cache_stride + pair * 2 + 1];
  T* head = data + row * row_stride + blockIdx.y * head_dim;
  const float x = static_cast<float>(head[pair]);
  const float y = static_cast<float>(head[pair + half]);
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    sine = __bfloat162float(__float2bfloat16_rn(sine));
    cosine = __bfloat162float(__float2bfloat16_rn(cosine));
    const float x_cosine = __bfloat162float(__float2bfloat16_rn(x * cosine));
    const float y_sine = __bfloat162float(__float2bfloat16_rn(y * sine));
    const float x_sine = __bfloat162float(__float2bfloat16_rn(x * sine));
    const float y_cosine = __bfloat162float(__float2bfloat16_rn(y * cosine));
    head[pair] = __float2bfloat16_rn(x_cosine - y_sine);
    head[pair + half] = __float2bfloat16_rn(x_sine + y_cosine);
  } else {
    head[pair] = static_cast<T>(x * cosine - y * sine);
    head[pair + half] = static_cast<T>(x * sine + y * cosine);
  }
}

template <typename T>
__global__ void store_kv_kernel(const T* source, T* cache, std::size_t count,
    std::size_t rows, std::size_t width, std::size_t capacity,
    std::size_t offset, const std::size_t* device_offset) {
  const std::size_t start_row = device_offset ? *device_offset : offset;
  if (start_row > capacity || rows > capacity - start_row) return;
  const std::size_t start = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = start; i < count; i += step) cache[start_row * width + i] = source[i];
}

// Fused Q/K optional RMSNorm + precomputed RoPE + direct K/V cache write.
// Grid: dim3(n_heads + 2 * n_kv_heads, rows), Block: head_dim / 2 (up to 512).
// Preserves exact BF16 staging of standalone rms_norm -> rope_precomputed -> store_kv.
template <typename T>
__global__ void qk_rope_store_kv_kernel(
    const T* __restrict__ qkv, T* __restrict__ q_out,
    T* __restrict__ k_cache, T* __restrict__ v_cache,
    const T* __restrict__ q_norm_w, const T* __restrict__ k_norm_w,
    const float* __restrict__ rope_cache, std::size_t rope_stride,
    std::size_t n_heads, std::size_t n_kv_heads, std::size_t head_dim,
    std::size_t cache_capacity, float eps,
    std::size_t pos_offset, std::size_t cache_offset,
    const std::size_t* device_pos, const std::size_t* device_cache_offset,
    const int* pingpong) {
  const std::size_t head_slot = blockIdx.x;
  const std::size_t row = blockIdx.y;
  const std::size_t pair = threadIdx.x;
  const std::size_t half = head_dim >> 1;
  if (pair >= half) return;

  const std::size_t q_dim = n_heads * head_dim;
  const std::size_t kv_dim = n_kv_heads * head_dim;
  const std::size_t qkv_stride = q_dim + 2 * kv_dim;
  const std::size_t dst_row_base = device_cache_offset ? *device_cache_offset : cache_offset;

  // V heads: direct copy into v_cache[dst_row_base + row, kv_head, :]
  if (head_slot >= n_heads + n_kv_heads) {
    if (dst_row_base + row >= cache_capacity) return;
    const std::size_t v_head = head_slot - n_heads - n_kv_heads;
    const T* src = qkv + row * qkv_stride + q_dim + kv_dim + v_head * head_dim;
    T* dst = v_cache + (dst_row_base + row) * kv_dim + v_head * head_dim;
    dst[pair] = src[pair];
    dst[pair + half] = src[pair + half];
    return;
  }

  const bool is_q = head_slot < n_heads;
  const std::size_t local_head = is_q ? head_slot : (head_slot - n_heads);
  const T* src = qkv + row * qkv_stride +
                 (is_q ? local_head * head_dim : (q_dim + local_head * head_dim));
  const T* norm_w = is_q ? q_norm_w : k_norm_w;

  float x = static_cast<float>(src[pair]);
  float y = static_cast<float>(src[pair + half]);

  if (norm_w != nullptr) {
    float sq = x * x + y * y;
    for (int off = 16; off > 0; off >>= 1) {
      sq += __shfl_down_sync(__activemask(), sq, off);
    }
    __shared__ float s_warps[16];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) s_warps[warp] = sq;
    __syncthreads();
    __shared__ float s_inv_rms;
    if (warp == 0) {
      const int nwarps = (static_cast<int>(half) + 31) >> 5;
      float total = (lane < nwarps) ? s_warps[lane] : 0.0f;
      for (int off = 16; off > 0; off >>= 1) {
        total += __shfl_down_sync(0xffffffff, total, off);
      }
      if (lane == 0) {
        s_inv_rms = rsqrtf(total / static_cast<float>(head_dim) + eps);
      }
    }
    __syncthreads();
    const float inv_rms = s_inv_rms;
    const float wx = static_cast<float>(norm_w[pair]);
    const float wy = static_cast<float>(norm_w[pair + half]);
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      const float nx = __bfloat162float(__float2bfloat16_rn(x * inv_rms));
      const float ny = __bfloat162float(__float2bfloat16_rn(y * inv_rms));
      x = __bfloat162float(__float2bfloat16_rn(nx * wx));
      y = __bfloat162float(__float2bfloat16_rn(ny * wy));
    } else {
      x = (x * inv_rms) * wx;
      y = (y * inv_rms) * wy;
    }
  }

  const std::size_t pos = row + (device_pos ? device_pos[pingpong ? *pingpong : 0] : pos_offset);
  float sine = rope_cache[pos * rope_stride + pair * 2];
  float cosine = rope_cache[pos * rope_stride + pair * 2 + 1];

  T out_x, out_y;
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    sine = __bfloat162float(__float2bfloat16_rn(sine));
    cosine = __bfloat162float(__float2bfloat16_rn(cosine));
    const float x_cos = __bfloat162float(__float2bfloat16_rn(x * cosine));
    const float y_sin = __bfloat162float(__float2bfloat16_rn(y * sine));
    const float x_sin = __bfloat162float(__float2bfloat16_rn(x * sine));
    const float y_cos = __bfloat162float(__float2bfloat16_rn(y * cosine));
    out_x = __float2bfloat16_rn(x_cos - y_sin);
    out_y = __float2bfloat16_rn(x_sin + y_cos);
  } else {
    out_x = static_cast<T>(x * cosine - y * sine);
    out_y = static_cast<T>(x * sine + y * cosine);
  }

  if (is_q) {
    T* dst = q_out + row * q_dim + local_head * head_dim;
    dst[pair] = out_x;
    dst[pair + half] = out_y;
  } else {
    if (dst_row_base + row >= cache_capacity) return;
    T* dst = k_cache + (dst_row_base + row) * kv_dim + local_head * head_dim;
    dst[pair] = out_x;
    dst[pair + half] = out_y;
  }
}

template <typename T>
__global__ void compose_tts_frame_device_kernel(const T* const* tables,
                                                const uint32_t* codes,
                                                int num_codebooks,
                                                const T* aligned_text_row,
                                                T* output_row,
                                                int hidden_size) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= hidden_size) return;
  float sum = 0.0f;
  for (int g = 0; g < num_codebooks; ++g) {
    const uint32_t code = codes[g];
    const T* table = tables[g];
    sum += static_cast<float>(table[static_cast<std::size_t>(code) * hidden_size + col]);
  }
  T value;
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    value = __float2bfloat16_rn(sum);
    if (aligned_text_row) {
      value = __float2bfloat16_rn(__bfloat162float(value) +
                                  __bfloat162float(aligned_text_row[col]));
    }
  } else {
    value = static_cast<T>(sum);
    if (aligned_text_row) value = static_cast<T>(value + aligned_text_row[col]);
  }
  output_row[col] = value;
}

}  // namespace

template <typename T>
void rope(const ExecutionContext& context, TensorView<T, 3> input,
            std::size_t offset, float theta) {
  require_head_view(input);
  if (input.shape[2] % 2 || input.shape[2] / 2 > static_cast<std::size_t>(context.max_threads_per_block) ||
      !std::isfinite(theta) || theta <= 0.0f)
    throw std::invalid_argument("Direct RoPE requires a positive theta and supported even head width");
  rotate_kernel<T><<<dim3(input.shape[0], input.shape[1]), input.shape[2] / 2, 0, context.stream>>>(
      input.data, input.stride[0], input.shape[2], offset, theta, nullptr, 0, nullptr, nullptr);
  check_cuda(cudaGetLastError());
}

template <typename T>
void rope_precomputed(const ExecutionContext& context, TensorView<T, 3> input,
    TensorView<const float, 2> cache, std::size_t offset,
    const std::size_t* offsets, const int* pingpong) {
  require_head_view(input);
  require_dense_view(cache);
  if (cache.shape[1] != input.shape[2] || input.shape[2] % 2 ||
      input.shape[2] / 2 > static_cast<std::size_t>(context.max_threads_per_block))
    throw std::invalid_argument("Direct cached RoPE has incompatible cache or offsets");
  if (!offsets && (offset > cache.shape[0] || input.shape[0] > cache.shape[0] - offset))
    throw std::out_of_range("Direct cached RoPE positions exceed table capacity");
  rotate_kernel<T><<<dim3(input.shape[0], input.shape[1]), input.shape[2] / 2, 0, context.stream>>>(
      input.data, input.stride[0], input.shape[2], offset, 0.0f, cache.data, cache.stride[0], offsets, pingpong);
  check_cuda(cudaGetLastError());
}

template <typename T>
void mrope_precomputed(const ExecutionContext& context, TensorView<T, 3> input,
                       TensorView<const float, 2> cache,
                       TensorView<const uint32_t, 2> positions,
                       std::array<int, 3> sections, bool interleaved) {
  require_head_view(input);
  require_dense_view(cache);
  require_dense_view(positions);
  if (input.shape[2] % 2 || input.shape[2] > 1024 || cache.shape[1] != input.shape[2]) {
    throw std::invalid_argument("Direct MRoPE requires even head_dim <= 1024 matching cache");
  }
  if (positions.shape[0] != 3 || positions.shape[1] != input.shape[0]) {
    throw std::invalid_argument("Direct MRoPE positions must have shape [3, rows]");
  }
  const int half = static_cast<int>(input.shape[2] / 2);
  if (sections[0] < 0 || sections[1] < 0 || sections[2] < 0 ||
      sections[0] + sections[1] + sections[2] != half) {
    throw std::invalid_argument("Direct MRoPE sections must be non-negative and sum to head_dim/2");
  }
  mrotate_kernel<T><<<dim3(checked_int(input.shape[0]), checked_int(input.shape[1])), half, 0,
                      context.stream>>>(
      input.data, input.stride[0], input.shape[2], cache.data, cache.stride[0],
      positions.data, input.shape[0], sections[0], sections[1], sections[2], interleaved);
  check_cuda(cudaGetLastError());
}

template <typename T>
void store_kv(const ExecutionContext& context, TensorView<const T, 2> source,
    TensorView<T, 2> capacity, std::size_t offset, const std::size_t* device_offset) {
  require_dense_view(source);
  require_dense_view(capacity);
  if (source.shape[1] != capacity.shape[1] || offset > capacity.shape[0] ||
      source.shape[0] > capacity.shape[0] - offset)
    throw std::invalid_argument("Direct KV store source or offset exceeds cache capacity");
  const auto blocks = std::min<std::size_t>((source.numel() + 255) / 256,
                                           context.multiprocessors * 32);
  store_kv_kernel<T><<<blocks, 256, 0, context.stream>>>(source.data, capacity.data,
      source.numel(), source.shape[0], source.shape[1], capacity.shape[0], offset, device_offset);
  check_cuda(cudaGetLastError());
}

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
                      const std::size_t* device_position,
                      const std::size_t* device_cache_offset,
                      const int* pingpong) {
  require_dense_view(qkv);
  require_dense_view(q_out);
  require_dense_view(k_cache_capacity);
  require_dense_view(v_cache_capacity);
  require_dense_view(rope_cache);
  const std::size_t rows = qkv.shape[0];
  const std::size_t q_dim = n_heads * head_dim;
  const std::size_t kv_dim = n_kv_heads * head_dim;
  if (!n_heads || !n_kv_heads || !head_dim || (head_dim & 1U) || head_dim > 1024 ||
      qkv.shape[1] != q_dim + 2 * kv_dim ||
      q_out.shape[0] != rows || q_out.shape[1] != q_dim ||
      k_cache_capacity.shape[1] != kv_dim || v_cache_capacity.shape[1] != kv_dim ||
      k_cache_capacity.shape[0] != v_cache_capacity.shape[0] ||
      rope_cache.shape[1] != head_dim) {
    throw std::invalid_argument("Direct fused QK RoPE/store shapes are incompatible");
  }
  if ((q_norm_weight.data && (q_norm_weight.shape[0] != head_dim || !q_norm_weight.is_contiguous())) ||
      (k_norm_weight.data && (k_norm_weight.shape[0] != head_dim || !k_norm_weight.is_contiguous()))) {
    throw std::invalid_argument("Direct fused QK norm weight extent is invalid");
  }
  if (!device_position &&
      (position_offset > rope_cache.shape[0] || rows > rope_cache.shape[0] - position_offset)) {
    throw std::out_of_range("Direct fused QK RoPE positions exceed table capacity");
  }
  if (!device_cache_offset &&
      (cache_offset > k_cache_capacity.shape[0] || rows > k_cache_capacity.shape[0] - cache_offset)) {
    throw std::invalid_argument("Direct fused QK KV cache offset exceeds capacity");
  }
  const dim3 grid(static_cast<unsigned>(n_heads + 2 * n_kv_heads), static_cast<unsigned>(rows));
  const unsigned threads = static_cast<unsigned>(head_dim >> 1);
  qk_rope_store_kv_kernel<T><<<grid, threads, 0, context.stream>>>(
      qkv.data, q_out.data, k_cache_capacity.data, v_cache_capacity.data,
      q_norm_weight.data, k_norm_weight.data, rope_cache.data, rope_cache.stride[0],
      n_heads, n_kv_heads, head_dim, k_cache_capacity.shape[0], rms_norm_eps,
      position_offset, cache_offset, device_position, device_cache_offset, pingpong);
  check_cuda(cudaGetLastError());
}

template <typename T>
void compose_tts_frame_device(const ExecutionContext& context,
                              const T* const* tables_dev,
                              const uint32_t* codes_dev,
                              std::size_t num_codebooks,
                              const T* aligned_text_row,
                              T* output_row,
                              std::size_t hidden_size) {
  if (!tables_dev || !codes_dev || !output_row || !num_codebooks || !hidden_size) {
    throw std::invalid_argument("compose_tts_frame_device requires nonempty pointers and sizes");
  }
  const int h = checked_int(hidden_size);
  const int ng = checked_int(num_codebooks);
  const int blocks = (h + 255) / 256;
  compose_tts_frame_device_kernel<T><<<blocks, 256, 0, context.stream>>>(
      tables_dev, codes_dev, ng, aligned_text_row, output_row, h);
  check_cuda(cudaGetLastError());
}

#define INSTANTIATE_ROPE_KV(T) \
  template void rope<T>(const ExecutionContext&, TensorView<T, 3>, std::size_t, float); \
  template void rope_precomputed<T>(const ExecutionContext&, TensorView<T, 3>, TensorView<const float, 2>, std::size_t, const std::size_t*, const int*); \
  template void mrope_precomputed<T>(const ExecutionContext&, TensorView<T, 3>, TensorView<const float, 2>, TensorView<const uint32_t, 2>, std::array<int, 3>, bool); \
  template void store_kv<T>(const ExecutionContext&, TensorView<const T, 2>, TensorView<T, 2>, std::size_t, const std::size_t*); \
  template void qk_rope_store_kv<T>(const ExecutionContext&, TensorView<const T, 2>, TensorView<T, 2>, TensorView<T, 2>, TensorView<T, 2>, TensorView<const T, 1>, TensorView<const T, 1>, TensorView<const float, 2>, std::size_t, std::size_t, std::size_t, float, std::size_t, std::size_t, const std::size_t*, const std::size_t*, const int*); \
  template void compose_tts_frame_device<T>(const ExecutionContext&, const T* const*, const uint32_t*, std::size_t, const T*, T*, std::size_t);

INSTANTIATE_ROPE_KV(float)
INSTANTIATE_ROPE_KV(__nv_bfloat16)
#undef INSTANTIATE_ROPE_KV

}  // namespace op::cuda
