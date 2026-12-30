#include "operators/cuda/execution.hpp"
#include "operators/cuda/execution_kernels.cuh"

#include <cub/cub.cuh>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace op::cuda {
namespace {

void check_cuda(cudaError_t result) {
  if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}
void check_blas(cublasStatus_t result) {
  if (result != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error("Direct cuBLAS submission failed: " + std::to_string(result));
  }
}
int checked_int(std::size_t value) {
  if (!value || value > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument("CUDA execution extent must be positive and fit int");
  }
  return static_cast<int>(value);
}
template <typename T, std::size_t Rank>
void require_dense_view(TensorView<T, Rank> view) {
  if (!view.data || !view.numel() || !view.is_contiguous()) {
    throw std::invalid_argument("CUDA execution requires a nonempty contiguous view");
  }
}
template <typename T>
void require_head_view(TensorView<T, 3> view) {
  if (!view.data || !view.numel() || view.stride[2] != 1 ||
      view.stride[1] != view.shape[2] ||
      view.stride[0] < view.shape[1] * view.shape[2]) {
    throw std::invalid_argument("CUDA attention/RoPE requires contiguous heads within each row");
  }
  checked_int(view.shape[0]); checked_int(view.shape[1]); checked_int(view.shape[2]);
}
template <typename T>
bool aligned_attention_view(TensorView<T, 3> view) {
  return reinterpret_cast<std::uintptr_t>(view.data) % 16 == 0 &&
         (view.stride[0] * sizeof(T)) % 16 == 0;
}
template <typename T>
void require_attention(TensorView<const T, 3> q, TensorView<const T, 3> k,
                       TensorView<const T, 3> v, TensorView<T, 3> output) {
  require_head_view(q); require_head_view(k); require_head_view(v); require_head_view(output);
  if (k.shape != v.shape || q.shape != output.shape ||
      q.shape[2] != k.shape[2] || q.shape[1] % k.shape[1] ||
      q.shape[2] > 1024) {
    throw std::invalid_argument("CUDA attention query, KV and output shapes are incompatible");
  }
}

template <typename T>
__global__ void broadcast_bias_kernel(T* output, const T* bias, int rows, int width) {
  const std::size_t count = static_cast<std::size_t>(rows) * width;
  const std::size_t start = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = start; i < count; i += step) output[i] = bias[i % width];
}

// High-bandwidth vectorized BF16 GEMV for M=1 with transposed [N, K] row-major weight
// (CUBLAS_OP_T, leading_dimension == K, K % 8 == 0, 16-byte aligned pointers).
// Accumulates in FP32 and adds optional bias before single BF16 output rounding.
template <int WARPS_PER_BLOCK>
__global__ __launch_bounds__(WARPS_PER_BLOCK * 32, 4)
void bf16_gemv_nt_kernel(const __nv_bfloat16* __restrict__ x,
                         const __nv_bfloat16* __restrict__ w,
                         const __nv_bfloat16* __restrict__ bias,
                         __nv_bfloat16* __restrict__ out,
                         int K, int N) {
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int n = blockIdx.x * WARPS_PER_BLOCK + warp_id;

  extern __shared__ __align__(16) __nv_bfloat16 sh_x[];
  const int vec_k = K >> 3;
  const float4* x_v = reinterpret_cast<const float4*>(x);
  float4* sh_v = reinterpret_cast<float4*>(sh_x);
  for (int i = tid; i < vec_k; i += WARPS_PER_BLOCK * 32) {
    sh_v[i] = x_v[i];
  }
  __syncthreads();

  if (n >= N) return;

  const float4* w_v = reinterpret_cast<const float4*>(w + static_cast<std::size_t>(n) * K);
  float acc0 = 0.0f, acc1 = 0.0f;
  int i = lane;
  for (; i + 32 < vec_k; i += 64) {
    const float4 xv0 = sh_v[i];
    const float4 wv0 = __ldg(&w_v[i]);
    const float4 xv1 = sh_v[i + 32];
    const float4 wv1 = __ldg(&w_v[i + 32]);
    const __nv_bfloat16* xb0 = reinterpret_cast<const __nv_bfloat16*>(&xv0);
    const __nv_bfloat16* wb0 = reinterpret_cast<const __nv_bfloat16*>(&wv0);
    const __nv_bfloat16* xb1 = reinterpret_cast<const __nv_bfloat16*>(&xv1);
    const __nv_bfloat16* wb1 = reinterpret_cast<const __nv_bfloat16*>(&wv1);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      acc0 = __fmaf_rn(__bfloat162float(xb0[k]), __bfloat162float(wb0[k]), acc0);
      acc1 = __fmaf_rn(__bfloat162float(xb1[k]), __bfloat162float(wb1[k]), acc1);
    }
  }
  for (; i < vec_k; i += 32) {
    const float4 xv = sh_v[i];
    const float4 wv = __ldg(&w_v[i]);
    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
    const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      acc0 = __fmaf_rn(__bfloat162float(xb[k]), __bfloat162float(wb[k]), acc0);
    }
  }
  float acc = acc0 + acc1;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffff, acc, off);
  }
  if (lane == 0) {
    if (bias) acc += __bfloat162float(bias[n]);
    out[n] = __float2bfloat16_rn(acc);
  }
}
template <typename T>
__global__ void gather_rows_kernel(const uint32_t* ids, const T* table, T* output,
                                    std::size_t count, std::size_t width,
                                    std::size_t vocabulary) {
  const std::size_t start = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = start; i < count; i += step) {
    const uint32_t token = ids[i / width];
    output[i] = token < vocabulary ? table[static_cast<std::size_t>(token) * width + i % width]
                                   : static_cast<T>(0.0f);
  }
}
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
__global__ void apply_logits_policy_kernel(T* logits, int vocab,
                                           uint32_t suppress_begin, uint32_t suppress_end,
                                           uint32_t keep_token_id, bool suppress_keep_token,
                                           const uint32_t* history, int history_len,
                                           float repetition_penalty) {
  // Single block (256 threads) with 128-word bitset (covers vocab <= 4096).
  // For vocab > 4096 with repetition_penalty != 1, falls back to direct scan.
  __shared__ uint32_t seen_bits[128];
  const bool use_bitset = (history != nullptr && history_len > 0 && repetition_penalty != 1.0f &&
                           vocab <= 4096);
  if (use_bitset) {
    if (threadIdx.x < 128) seen_bits[threadIdx.x] = 0U;
    __syncthreads();
    for (int i = threadIdx.x; i < history_len; i += blockDim.x) {
      const uint32_t tok = history[i];
      if (tok < static_cast<uint32_t>(vocab)) {
        atomicOr(&seen_bits[tok >> 5], 1U << (tok & 31U));
      }
    }
    __syncthreads();
  }

  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < vocab;
       idx += gridDim.x * blockDim.x) {
    const uint32_t uid = static_cast<uint32_t>(idx);
    if ((uid >= suppress_begin && uid < suppress_end && uid != keep_token_id) ||
        (suppress_keep_token && uid == keep_token_id)) {
      if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        logits[idx] = __float2bfloat16_rn(-INFINITY);
      } else {
        logits[idx] = static_cast<T>(-INFINITY);
      }
      continue;
    }
    if (history != nullptr && history_len > 0 && repetition_penalty != 1.0f) {
      bool in_history = false;
      if (use_bitset) {
        in_history = ((seen_bits[uid >> 5] >> (uid & 31U)) & 1U) != 0U;
      } else {
        for (int h = 0; h < history_len; ++h) {
          if (history[h] == uid) {
            in_history = true;
            break;
          }
        }
      }
      if (in_history) {
        const float score = static_cast<float>(logits[idx]);
        const float adjusted = score < 0.0f ? score * repetition_penalty : score / repetition_penalty;
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
          logits[idx] = __float2bfloat16_rn(adjusted);
        } else {
          logits[idx] = static_cast<T>(adjusted);
        }
      }
    }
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
    // Block reduction across half threads (up to 512 threads = 16 warps).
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

// Stable scalar fallback for FP32 and head widths without a specialized kernel.
template <typename T>
__global__ void attention_scalar_kernel(const T* q, const T* k, const T* v, T* out,
    int query_heads, int kv_heads, int width, std::size_t q_stride,
    std::size_t k_stride, std::size_t v_stride, std::size_t output_stride,
    int capacity, std::size_t offset, const int* lengths, const int* pingpong) {
  const int dimension = threadIdx.x;
  const int head = blockIdx.y;
  const int query = blockIdx.x;
  const int kv_head = head / (query_heads / kv_heads);
  const int live = lengths ? lengths[pingpong ? *pingpong : 0] : capacity;
  const int end = lengths ? live : min(capacity, static_cast<int>(offset) + query + 1);
  __shared__ float partial[32];
  __shared__ float score;
  float maximum = -INFINITY, sum = 0.0f, value = 0.0f;
  for (int token = 0; token < end && token < capacity; ++token) {
    float product = dimension < width
        ? static_cast<float>(q[query * q_stride + head * width + dimension]) *
          static_cast<float>(k[token * k_stride + kv_head * width + dimension]) : 0.0f;
    for (int distance = 16; distance; distance >>= 1)
      product += __shfl_down_sync(0xffffffff, product, distance);
    if (dimension % 32 == 0) partial[dimension / 32] = product;
    __syncthreads();
    if (dimension < 32) {
      float total = dimension < blockDim.x / 32 ? partial[dimension] : 0.0f;
      for (int distance = 16; distance; distance >>= 1)
        total += __shfl_down_sync(0xffffffff, total, distance);
      if (dimension == 0) score = total * rsqrtf(static_cast<float>(width));
    }
    __syncthreads();
    const float next_maximum = fmaxf(maximum, score);
    const float previous_scale = __expf(maximum - next_maximum);
    const float current_scale = __expf(score - next_maximum);
    sum = sum * previous_scale + current_scale;
    if (dimension < width)
      value = value * previous_scale + current_scale *
              static_cast<float>(v[token * v_stride + kv_head * width + dimension]);
    maximum = next_maximum;
    __syncthreads();
  }
  if (dimension < width)
    out[query * output_stride + head * width + dimension] =
        static_cast<T>(sum > 0.0f ? value / sum : 0.0f);
}
template <typename T>
void launch_scalar_attention(const ExecutionContext& context,
    TensorView<const T, 3> q, TensorView<const T, 3> k,
    TensorView<const T, 3> v, TensorView<T, 3> output,
    std::size_t offset, const int* lengths = nullptr, const int* pingpong = nullptr) {
  const int threads = static_cast<int>((q.shape[2] + 31) / 32 * 32);
  attention_scalar_kernel<T><<<dim3(q.shape[0], q.shape[1]), threads, 0, context.stream>>>(
      q.data, k.data, v.data, output.data, q.shape[1], k.shape[1], q.shape[2],
      q.stride[0], k.stride[0], v.stride[0], output.stride[0], k.shape[0],
      offset, lengths, pingpong);
  check_cuda(cudaGetLastError());
}

// ============================================================================
// Fast Greedy ArgMax (2-stage vectorized) & Fast Exact Top-K Sampling
// ============================================================================

struct ValIdx {
  float val;
  int idx;
};

__device__ __forceinline__ ValIdx better_pair(ValIdx a, ValIdx b) {
  if (b.val > a.val || (b.val == a.val && b.idx < a.idx)) return b;
  return a;
}

__device__ __forceinline__ float sanitize_logit(float v) {
  return isnan(v) ? -INFINITY : v;
}

__device__ __forceinline__ ValIdx warp_reduce_argmax(ValIdx best) {
  for (int off = 16; off > 0; off >>= 1) {
    ValIdx other;
    other.val = __shfl_down_sync(0xffffffff, best.val, off);
    other.idx = __shfl_down_sync(0xffffffff, best.idx, off);
    best = better_pair(best, other);
  }
  return best;
}

// Stage 1: Each block reduces its strided slice of logits to one (val, idx).
template <typename T>
__global__ void argmax_stage1_kernel(const T* __restrict__ logits, int vocabulary,
                                     float* __restrict__ block_vals,
                                     int* __restrict__ block_idxs) {
  ValIdx best{-INFINITY, 0};
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  bool any = false;

  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    if ((reinterpret_cast<std::uintptr_t>(logits) & 15U) == 0) {
      const int vec_vocab = vocabulary >> 3;
      const float4* vec_logits = reinterpret_cast<const float4*>(logits);
      for (int vi = tid; vi < vec_vocab; vi += stride) {
        const float4 chunk = vec_logits[vi];
        const __nv_bfloat16* elem = reinterpret_cast<const __nv_bfloat16*>(&chunk);
        const int base = vi << 3;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const ValIdx cur{sanitize_logit(__bfloat162float(elem[k])), base + k};
          best = any ? better_pair(best, cur) : cur;
          any = true;
        }
      }
      for (int i = (vec_vocab << 3) + tid; i < vocabulary; i += stride) {
        const ValIdx cur{sanitize_logit(__bfloat162float(logits[i])), i};
        best = any ? better_pair(best, cur) : cur;
        any = true;
      }
    } else {
      for (int i = tid; i < vocabulary; i += stride) {
        const ValIdx cur{sanitize_logit(__bfloat162float(logits[i])), i};
        best = any ? better_pair(best, cur) : cur;
        any = true;
      }
    }
  } else {
    for (int i = tid; i < vocabulary; i += stride) {
      const ValIdx cur{sanitize_logit(static_cast<float>(logits[i])), i};
      best = any ? better_pair(best, cur) : cur;
      any = true;
    }
  }
  if (!any) best = {-INFINITY, vocabulary};

  best = warp_reduce_argmax(best);
  __shared__ float s_val[8];
  __shared__ int s_idx[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) {
    s_val[warp] = best.val;
    s_idx[warp] = best.idx;
  }
  __syncthreads();
  if (warp == 0) {
    const int nwarps = blockDim.x >> 5;
    ValIdx cur = (lane < nwarps) ? ValIdx{s_val[lane], s_idx[lane]} : ValIdx{-INFINITY, vocabulary};
    cur = warp_reduce_argmax(cur);
    if (lane == 0) {
      block_vals[blockIdx.x] = cur.val;
      block_idxs[blockIdx.x] = cur.idx;
    }
  }
}

// Stage 2: Single block merges per-block winners and writes token + prob=1.
__global__ void argmax_stage2_kernel(const float* __restrict__ block_vals,
                                     const int* __restrict__ block_idxs,
                                     int num_blocks, uint32_t* __restrict__ token,
                                     float* __restrict__ probability) {
  ValIdx best{-INFINITY, 0};
  bool any = false;
  for (int i = threadIdx.x; i < num_blocks; i += blockDim.x) {
    const ValIdx cur{block_vals[i], block_idxs[i]};
    best = any ? better_pair(best, cur) : cur;
    any = true;
  }
  if (!any) best = {-INFINITY, INT_MAX};
  best = warp_reduce_argmax(best);
  __shared__ float s_val[8];
  __shared__ int s_idx[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) {
    s_val[warp] = best.val;
    s_idx[warp] = best.idx;
  }
  __syncthreads();
  if (warp == 0) {
    const int nwarps = blockDim.x >> 5;
    ValIdx cur = (lane < nwarps) ? ValIdx{s_val[lane], s_idx[lane]} : ValIdx{-INFINITY, INT_MAX};
    cur = warp_reduce_argmax(cur);
    if (lane == 0) {
      *token = isfinite(cur.val) ? static_cast<uint32_t>(cur.idx) : 0U;
      if (probability) *probability = 1.0f;
    }
  }
}

// Order-preserving float -> uint32 mapping for radix top-k / block sort.
__device__ __forceinline__ uint32_t float_to_ordered_u32(float v) {
  const uint32_t bits = __float_as_uint(v);
  return (bits & 0x80000000U) ? ~bits : (bits ^ 0x80000000U);
}
__device__ __forceinline__ float ordered_u32_to_float(uint32_t key) {
  const uint32_t bits = (key & 0x80000000U) ? (key ^ 0x80000000U) : ~key;
  return __uint_as_float(bits);
}
__device__ __forceinline__ uint64_t pack_val_idx(float v, int idx) {
  return (static_cast<uint64_t>(float_to_ordered_u32(v)) << 32) |
         static_cast<uint64_t>(0xffffffffU - static_cast<uint32_t>(idx));
}
__device__ __forceinline__ int unpack_idx(uint64_t key) {
  return static_cast<int>(0xffffffffU - static_cast<uint32_t>(key & 0xffffffffULL));
}
__device__ __forceinline__ float unpack_val(uint64_t key) {
  return ordered_u32_to_float(static_cast<uint32_t>(key >> 32));
}

// Exact block-level top-K extraction for top_k <= 64 using 256-bin radix filtering
// across 4 passes (32 bits) + deterministic index tie-breaking. Each block emits
// exactly top_k best candidates from its strided partition of logits.
constexpr int kFastTopKMax = 64;
constexpr int kFastTopKBlocks = 64;

template <typename T>
__global__ void topk_stage1_kernel(const T* __restrict__ logits, int vocabulary,
                                   float temperature, int top_k,
                                   float* __restrict__ cand_vals,
                                   int* __restrict__ cand_idxs) {
  // Block threads = 256. Each block covers stride = gridDim.x * blockDim.x,
  // or contiguous partition [start, end) for better locality.
  const int chunk = (vocabulary + gridDim.x - 1) / gridDim.x;
  const int start = blockIdx.x * chunk;
  const int end = min(start + chunk, vocabulary);

  __shared__ unsigned int s_hist[256];
  __shared__ unsigned int s_above_count;
  __shared__ unsigned int s_cutoff_bin;
  __shared__ unsigned int s_write_pos;
  __shared__ unsigned int s_prefix_mask;
  __shared__ unsigned int s_prefix_val;

  if (threadIdx.x == 0) {
    s_write_pos = 0;
    s_prefix_mask = 0;
    s_prefix_val = 0;
  }
  __syncthreads();

  // Four 8-bit passes from MSB to LSB isolate exact top-k values in [start, end).
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - pass * 8;
    const unsigned int remaining = static_cast<unsigned int>(top_k) - s_write_pos;
    if (remaining == 0) break;

    s_hist[threadIdx.x] = 0;
    __syncthreads();

    const unsigned int pmask = s_prefix_mask;
    const unsigned int pval = s_prefix_val;
    for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
      const float raw = static_cast<float>(logits[i]);
      const float val = isnan(raw) ? -INFINITY : raw / temperature;
      const uint32_t key = float_to_ordered_u32(val);
      if ((key & pmask) == pval) {
        const unsigned int bin = (key >> shift) & 0xffU;
        atomicAdd(&s_hist[bin], 1U);
      }
    }
    __syncthreads();

    // Thread 0 scans descending from bin 255 down to 0 to find cutoff bin.
    if (threadIdx.x == 0) {
      unsigned int acc = 0;
      unsigned int cut = 0;
      for (int b = 255; b >= 0; --b) {
        const unsigned int c = s_hist[b];
        if (acc + c >= remaining) {
          cut = static_cast<unsigned int>(b);
          break;
        }
        acc += c;
      }
      s_above_count = acc;
      s_cutoff_bin = cut;
    }
    __syncthreads();

    const unsigned int cut = s_cutoff_bin;
    // Emit all elements strictly above cutoff bin immediately.
    if (s_above_count > 0) {
      for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
        const float raw = static_cast<float>(logits[i]);
        const float val = isnan(raw) ? -INFINITY : raw / temperature;
        const uint32_t key = float_to_ordered_u32(val);
        if ((key & pmask) == pval) {
          const unsigned int bin = (key >> shift) & 0xffU;
          if (bin > cut) {
            const unsigned int pos = atomicAdd(&s_write_pos, 1U);
            if (pos < static_cast<unsigned int>(top_k)) {
              cand_vals[blockIdx.x * top_k + pos] = val;
              cand_idxs[blockIdx.x * top_k + pos] = i;
            }
          }
        }
      }
      __syncthreads();
    }

    if (threadIdx.x == 0) {
      s_prefix_mask |= (0xffU << shift);
      s_prefix_val |= (cut << shift);
    }
    __syncthreads();
  }

  // Fill any remaining slots (exact ties at the cutoff value) with lowest indices.
  if (s_write_pos < static_cast<unsigned int>(top_k)) {
    const unsigned int pval = s_prefix_val;
    // Collect tied indices in ascending order via single-warp scan if rare tie occurs,
    // or thread-ordered emission: since end - start <= ~4096 and remaining <= 64,
    // scanning sequentially in thread 0 for exact tie fill is deterministic and tiny.
    if (threadIdx.x == 0) {
      unsigned int pos = s_write_pos;
      for (int i = start; i < end && pos < static_cast<unsigned int>(top_k); ++i) {
        const float raw = static_cast<float>(logits[i]);
        const float val = isnan(raw) ? -INFINITY : raw / temperature;
        if (float_to_ordered_u32(val) == pval) {
          cand_vals[blockIdx.x * top_k + pos] = val;
          cand_idxs[blockIdx.x * top_k + pos] = i;
          ++pos;
        }
      }
      while (pos < static_cast<unsigned int>(top_k)) {
        cand_vals[blockIdx.x * top_k + pos] = -INFINITY;
        cand_idxs[blockIdx.x * top_k + pos] = vocabulary;
        ++pos;
      }
    }
  }
}

// Stage 2: Single block sorts <= 4096 candidates (256 threads * 16 items/thread)
// using CUB BlockRadixSort with composite (ordered_f32, ~idx) keys, then performs
// exact top-k / top-p sampling on thread 0.
__global__ void topk_stage2_sample_kernel(const float* __restrict__ cand_vals,
                                          const int* __restrict__ cand_idxs,
                                          int total_candidates, int top_k, float top_p,
                                          curandState* state, uint32_t* token,
                                          float* probability) {
  constexpr int kThreads = 256;
  constexpr int kItems = 16;  // 256 * 16 = 4096 max candidates
  using BlockSort = cub::BlockRadixSort<uint64_t, kThreads, kItems>;
  __shared__ typename BlockSort::TempStorage temp_storage;
  __shared__ float s_top_vals[kFastTopKMax];
  __shared__ int s_top_idxs[kFastTopKMax];

  uint64_t keys[kItems];
#pragma unroll
  for (int item = 0; item < kItems; ++item) {
    const int pos = threadIdx.x * kItems + item;
    if (pos < total_candidates) {
      keys[item] = pack_val_idx(cand_vals[pos], cand_idxs[pos]);
    } else {
      keys[item] = 0ULL;
    }
  }
  BlockSort(temp_storage).SortDescending(keys);

  // First top_k keys sit in threads 0 .. (top_k-1)/kItems.
#pragma unroll
  for (int item = 0; item < kItems; ++item) {
    const int rank = threadIdx.x * kItems + item;
    if (rank < top_k) {
      s_top_vals[rank] = unpack_val(keys[item]);
      s_top_idxs[rank] = unpack_idx(keys[item]);
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    if (!isfinite(s_top_vals[0])) {
      *token = static_cast<uint32_t>(s_top_idxs[0]);
      if (probability) *probability = 1.0f;
      return;
    }
    float total = 0.0f;
    for (int i = 0; i < top_k; ++i) total += __expf(s_top_vals[i] - s_top_vals[0]);
    const float threshold = top_p * total;
    float retained = 0.0f;
    int candidates = 0;
    do {
      retained += __expf(s_top_vals[candidates] - s_top_vals[0]);
      ++candidates;
    } while (candidates < top_k && retained < threshold);
    curandState current = *state;
    const float target = curand_uniform(&current) * retained;
    float cumulative = 0.0f;
    int selected = candidates - 1;
    for (int i = 0; i < candidates; ++i) {
      cumulative += __expf(s_top_vals[i] - s_top_vals[0]);
      if (cumulative >= target) { selected = i; break; }
    }
    *token = static_cast<uint32_t>(s_top_idxs[selected]);
    if (probability) *probability = __expf(s_top_vals[selected] - s_top_vals[0]) / retained;
    *state = current;
  }
}

template <typename T>
__global__ void scaled_indices_kernel(const T* logits, float* scaled, int* indices,
                                       int vocabulary, float temperature) {
  const std::size_t start = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = start; i < static_cast<std::size_t>(vocabulary); i += step) {
    const float value = static_cast<float>(logits[i]);
    scaled[i] = isnan(value) ? -INFINITY : value / temperature;
    indices[i] = static_cast<int>(i);
  }
}
__global__ void sample_sorted_kernel(const float* sorted, const int* indices,
                                      int top_k, float top_p, bool greedy,
                                      curandState* state, uint32_t* token,
                                      float* probability) {
  if (threadIdx.x || blockIdx.x) return;
  if (greedy || !isfinite(sorted[0])) {
    *token = static_cast<uint32_t>(indices[0]);
    if (probability) *probability = 1.0f;
    return;
  }
  float total = 0.0f;
  for (int i = 0; i < top_k; ++i) total += __expf(sorted[i] - sorted[0]);
  const float threshold = top_p * total;
  float retained = 0.0f;
  int candidates = 0;
  do {
    retained += __expf(sorted[candidates] - sorted[0]);
    ++candidates;
  } while (candidates < top_k && retained < threshold);
  curandState current = *state;
  const float target = curand_uniform(&current) * retained;
  float cumulative = 0.0f;
  int selected = candidates - 1;
  for (int i = 0; i < candidates; ++i) {
    cumulative += __expf(sorted[i] - sorted[0]);
    if (cumulative >= target) { selected = i; break; }
  }
  *token = static_cast<uint32_t>(indices[selected]);
  if (probability) *probability = __expf(sorted[selected] - sorted[0]) / retained;
  *state = current;
}
template <typename T>
__global__ void probability_kernel(const T* logits, int vocabulary, uint32_t token,
                                    float* output) {
  if (threadIdx.x || blockIdx.x) return;
  float maximum = -INFINITY;
  for (int i = 0; i < vocabulary; ++i) maximum = fmaxf(maximum, static_cast<float>(logits[i]));
  float denominator = 0.0f;
  for (int i = 0; i < vocabulary; ++i) denominator += __expf(static_cast<float>(logits[i]) - maximum);
  *output = __expf(static_cast<float>(logits[token]) - maximum) / denominator;
}

}  // namespace

ExecutionContext prepare_execution_context(cublasHandle_t handle, cudaStream_t stream) {
  ExecutionContext context;
  context.handle = handle; context.stream = stream;
  check_cuda(cudaGetDevice(&context.device));
  cudaDeviceProp properties{};
  check_cuda(cudaGetDeviceProperties(&properties, context.device));
  context.multiprocessors = properties.multiProcessorCount;
  context.max_threads_per_block = properties.maxThreadsPerBlock;
  context.shared_memory_limit = properties.sharedMemPerBlock;
  context.attention_padding = detail::prepare_attention_padding();
  return context;
}
void bind_execution_context(const ExecutionContext& context) {
  if (context.handle) {
    check_blas(cublasSetPointerMode(context.handle, CUBLAS_POINTER_MODE_HOST));
    check_blas(cublasSetStream(context.handle, context.stream));
  }
}

template <typename T>
DenseLinearWeight<T> prepare_dense(TensorView<const T, 2> weight,
                                    TensorView<const T, 1> bias) {
  const int input = checked_int(weight.shape[0]), output = checked_int(weight.shape[1]);
  if (!weight.data || (bias.data && (bias.shape[0] != weight.shape[1] || !bias.is_contiguous())))
    throw std::invalid_argument("Invalid direct dense linear weight or bias");
  DenseLinearWeight<T> prepared;
  prepared.data = weight.data; prepared.bias = bias.data;
  prepared.input_features = input; prepared.output_features = output;
  if (weight.stride[0] == 1 && weight.stride[1] >= weight.shape[0]) {
    prepared.operation = CUBLAS_OP_T;
    prepared.leading_dimension = checked_int(weight.stride[1]);
  } else if (weight.stride[1] == 1 && weight.stride[0] >= weight.shape[1]) {
    prepared.operation = CUBLAS_OP_N;
    prepared.leading_dimension = checked_int(weight.stride[0]);
  } else throw std::invalid_argument("Direct dense linear supports row-major or transposed matrix views");
  return prepared;
}
template <typename T>
AwqLinearWeight<T> prepare_awq(TensorView<const int32_t, 2> qweight,
    TensorView<const T, 2> scales, TensorView<const int32_t, 2> zeros,
    std::size_t group_size, std::size_t input_features, TensorView<const T, 1> bias) {
  require_dense_view(qweight); require_dense_view(scales); require_dense_view(zeros);
  const int input = checked_int(input_features), output = checked_int(qweight.shape[0]);
  const int group = checked_int(group_size), padded = checked_int(scales.shape[1]);
  if (input_features % group_size || qweight.shape[1] != (input_features + 7) / 8 ||
      scales.shape[0] != qweight.shape[0] || scales.shape[1] < input_features / group_size ||
      zeros.shape[0] != qweight.shape[0] || zeros.shape[1] != (input_features / group_size + 7) / 8 ||
      (bias.data && (bias.shape[0] != qweight.shape[0] || !bias.is_contiguous())))
    throw std::invalid_argument("Direct AWQ linear requires N-major packed weights, scales and zeros");
  return {qweight.data, scales.data, zeros.data, bias.data, input, output, group, padded};
}
template <typename T>
void linear(const ExecutionContext& context, TensorView<const T, 2> input,
              const DenseLinearWeight<T>& weight, TensorView<T, 2> output) {
  require_dense_view(input); require_dense_view(output);
  const int rows = checked_int(input.shape[0]);
  if (!context.handle || !weight.data || input.shape[1] != static_cast<std::size_t>(weight.input_features) ||
      output.shape[0] != input.shape[0] || output.shape[1] != static_cast<std::size_t>(weight.output_features))
    throw std::invalid_argument("Direct dense linear input/output dimensions or handle are invalid");
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    const std::size_t smem_bytes = static_cast<std::size_t>(weight.input_features) * sizeof(__nv_bfloat16);
    if (rows == 1 && weight.operation == CUBLAS_OP_T &&
        weight.leading_dimension == weight.input_features &&
        (weight.input_features & 7) == 0 && weight.output_features >= 256 &&
        (reinterpret_cast<std::uintptr_t>(input.data) & 15U) == 0 &&
        (reinterpret_cast<std::uintptr_t>(weight.data) & 15U) == 0 &&
        smem_bytes <= context.shared_memory_limit) {
      constexpr int warps = 4;
      bf16_gemv_nt_kernel<warps>
          <<<(weight.output_features + warps - 1) / warps, warps * 32, smem_bytes, context.stream>>>(
              input.data, weight.data, weight.bias, output.data,
              weight.input_features, weight.output_features);
      check_cuda(cudaGetLastError());
      return;
    }
  }
  const float alpha = 1.0f, beta = weight.bias ? 1.0f : 0.0f;
  constexpr auto dtype = std::is_same_v<T, float> ? CUDA_R_32F : CUDA_R_16BF;
  if (weight.bias) {
    const auto blocks = std::min<std::size_t>((output.numel() + 255) / 256,
                                             context.multiprocessors * 32);
    broadcast_bias_kernel<T><<<blocks, 256, 0, context.stream>>>(
        output.data, weight.bias, rows, weight.output_features);
    check_cuda(cudaGetLastError());
  }
  check_blas(cublasGemmEx(context.handle, weight.operation, CUBLAS_OP_N,
      weight.output_features, rows, weight.input_features, &alpha,
      weight.data, dtype, weight.leading_dimension, input.data, dtype,
      weight.input_features, &beta, output.data, dtype, weight.output_features,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}
template <typename T>
void awq_linear(const ExecutionContext& context, TensorView<const T, 2> input,
                  const AwqLinearWeight<T>& weight, TensorView<T, 2> output) {
  require_dense_view(input); require_dense_view(output);
  checked_int(input.shape[0]);
  if (!weight.qweight || !weight.scales || !weight.zeros ||
      input.shape[1] != static_cast<std::size_t>(weight.input_features) ||
      output.shape[0] != input.shape[0] || output.shape[1] != static_cast<std::size_t>(weight.output_features))
    throw std::invalid_argument("Direct AWQ linear input/output dimensions are invalid");
  detail::launch_awq(context, input, weight, output);
}

template <typename T>
void gather(const ExecutionContext& context, TensorView<const uint32_t, 1> ids,
              TensorView<const T, 2> table, TensorView<T, 2> output) {
  require_dense_view(ids); require_dense_view(table); require_dense_view(output);
  if (output.shape[0] != ids.shape[0] || output.shape[1] != table.shape[1])
    throw std::invalid_argument("Direct gather input/output shapes differ");
  const auto blocks = std::min<std::size_t>((output.numel() + 255) / 256,
                                           context.multiprocessors * 32);
  gather_rows_kernel<T><<<blocks, 256, 0, context.stream>>>(ids.data, table.data, output.data,
      output.numel(), table.shape[1], table.shape[0]);
  check_cuda(cudaGetLastError());
}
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
  require_head_view(input); require_dense_view(cache);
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
void store_kv(const ExecutionContext& context, TensorView<const T, 2> source,
    TensorView<T, 2> capacity, std::size_t offset, const std::size_t* device_offset) {
  require_dense_view(source); require_dense_view(capacity);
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
void attention_decode(const ExecutionContext& context, TensorView<const T, 3> q,
    TensorView<const T, 3> k, TensorView<const T, 3> v, TensorView<T, 3> output,
    TensorView<float, 1> workspace) {
  require_attention(q, k, v, output);
  if (q.shape[0] != 1) throw std::invalid_argument("Direct decode attention requires one query row");
  if (std::is_same_v<T, __nv_bfloat16> && q.shape[2] == 128 &&
      q.is_contiguous() && k.is_contiguous() && v.is_contiguous() && output.is_contiguous() &&
      aligned_attention_view(q) && aligned_attention_view(k) && aligned_attention_view(v) && aligned_attention_view(output)) {
    require_dense_view(workspace);
    if (workspace.numel() < 5 * q.shape[1] * (q.shape[2] + 2))
      throw std::invalid_argument("Direct decode attention scratch capacity is insufficient");
    detail::launch_decode_128(context, q, k, v, output, workspace);
  } else launch_scalar_attention(context, q, k, v, output, k.shape[0] - 1);
}
template <typename T>
void attention_prefill(const ExecutionContext& context, TensorView<const T, 3> q,
    TensorView<const T, 3> k, TensorView<const T, 3> v, TensorView<T, 3> output,
    std::size_t offset) {
  require_attention(q, k, v, output);
  if (offset > k.shape[0] || q.shape[0] > k.shape[0] - offset)
    throw std::invalid_argument("Direct prefill attention offset exceeds live KV extent");
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    if (q.shape[2] == 128 && q.is_contiguous() && k.is_contiguous() && v.is_contiguous() && output.is_contiguous() &&
        aligned_attention_view(q) && aligned_attention_view(k) && aligned_attention_view(v) && aligned_attention_view(output)) {
      detail::launch_prefill_128(context, q, k, v, output, offset);
      return;
    }
  }
  launch_scalar_attention(context, q, k, v, output, offset);
}
template <typename T>
void attention_graph(const ExecutionContext& context, TensorView<const T, 3> q,
    TensorView<const T, 3> k, TensorView<const T, 3> v, TensorView<T, 3> output,
    float** branch_outputs, int* lengths, int* pingpong) {
  require_attention(q, k, v, output);
  if (q.shape[0] != 1 || !lengths || !pingpong)
    throw std::invalid_argument("Direct graph attention requires one query and device extent state");
  if (std::is_same_v<T, __nv_bfloat16> && q.shape[2] == 128 &&
      q.is_contiguous() && k.is_contiguous() && v.is_contiguous() && output.is_contiguous() &&
      aligned_attention_view(q) && aligned_attention_view(k) && aligned_attention_view(v) && aligned_attention_view(output)) {
    if (!branch_outputs) throw std::invalid_argument("Direct graph attention branch pointers are null");
    detail::launch_graph_128(context, q, k, v, output, branch_outputs, lengths, pingpong);
  } else launch_scalar_attention(context, q, k, v, output, 0, lengths, pingpong);
}

SamplingPlan prepare_sampling(const ExecutionContext& context, std::size_t vocabulary) {
  const int count = checked_int(vocabulary);
  SamplingPlan plan;
  plan.vocabulary = vocabulary;
  constexpr std::size_t alignment = 256;
  const auto reserve = [&](std::size_t bytes, std::size_t& offset) {
    if (bytes > std::numeric_limits<std::size_t>::max() - alignment ||
        plan.total_bytes > std::numeric_limits<std::size_t>::max() - bytes - alignment)
      throw std::overflow_error("Direct sampling scratch extent overflow");
    offset = plan.total_bytes;
    plan.total_bytes += (bytes + alignment - 1) & ~(alignment - 1);
  };
  // Ensure scaled/indices always have room for at least 4096 fast-path candidates.
  const std::size_t min_slots = std::max<std::size_t>(vocabulary, 4096);
  reserve(min_slots * sizeof(float), plan.scaled_offset);
  reserve(vocabulary * sizeof(float), plan.sorted_offset);
  reserve(min_slots * sizeof(int), plan.indices_offset);
  reserve(vocabulary * sizeof(int), plan.sorted_indices_offset);
  check_cuda(cub::DeviceRadixSort::SortPairsDescending(nullptr, plan.sort_bytes,
      static_cast<const float*>(nullptr), static_cast<float*>(nullptr),
      static_cast<const int*>(nullptr), static_cast<int*>(nullptr), count, 0, 32, context.stream));
  reserve(plan.sort_bytes, plan.sort_offset);
  return plan;
}
void validate_sampling_policy(std::size_t vocabulary, float temperature,
                              float top_p, std::size_t top_k, bool has_rng) {
  if (!vocabulary || !top_k || !std::isfinite(temperature) || !std::isfinite(top_p) ||
      top_p <= 0.0f || top_p > 1.0f || std::min(top_k, vocabulary) > 1024)
    throw std::invalid_argument("Direct sampling policy exceeds supported parameters");
  if (temperature > 0.0f && std::min(top_k, vocabulary) > 1 && !has_rng)
    throw std::invalid_argument("Direct stochastic sampling requires owned RNG state");
}
template <typename T>
void sample(const ExecutionContext& context, TensorView<const T, 2> logits,
    TensorView<uint32_t, 1> tokens, TensorView<float, 1> probabilities,
    TensorView<unsigned char, 1> workspace, const SamplingPlan& plan,
    float temperature, float top_p, std::size_t top_k, curandState* states) {
  require_dense_view(logits); require_dense_view(tokens); require_dense_view(workspace);
  validate_sampling_policy(plan.vocabulary, temperature, top_p, top_k, states != nullptr);
  if (tokens.shape[0] != logits.shape[0] || plan.vocabulary != logits.shape[1] ||
      workspace.numel() < plan.total_bytes || !top_k || !std::isfinite(temperature) ||
      !std::isfinite(top_p) || top_p <= 0.0f || top_p > 1.0f ||
      (probabilities.data && (probabilities.shape[0] != logits.shape[0] || !probabilities.is_contiguous())))
    throw std::invalid_argument("Direct sampling parameters, plan or output capacities are invalid");
  top_k = std::min(top_k, plan.vocabulary);
  if (top_k > 1024) throw std::invalid_argument("Direct sampling supports at most 1024 candidates");
  const bool greedy = temperature <= 0.0f || top_k == 1;
  if (!greedy && !states) throw std::invalid_argument("Direct stochastic sampling requires owned RNG state");
  float* scaled = reinterpret_cast<float*>(workspace.data + plan.scaled_offset);
  float* sorted = reinterpret_cast<float*>(workspace.data + plan.sorted_offset);
  int* indices = reinterpret_cast<int*>(workspace.data + plan.indices_offset);
  int* sorted_indices = reinterpret_cast<int*>(workspace.data + plan.sorted_indices_offset);
  const int vocabulary = checked_int(plan.vocabulary);

  if (greedy) {
    // Fast 2-stage vectorized ArgMax (no CUB radix sort; CUDA-Graph friendly).
    const int argmax_blocks = std::min<int>(
        128, std::max<int>(1, (vocabulary + 2047) / 2048));
    for (std::size_t row = 0; row < logits.shape[0]; ++row) {
      argmax_stage1_kernel<T><<<argmax_blocks, 256, 0, context.stream>>>(
          logits.data + row * logits.stride[0], vocabulary, scaled, indices);
      check_cuda(cudaGetLastError());
      argmax_stage2_kernel<<<1, 128, 0, context.stream>>>(
          scaled, indices, argmax_blocks, tokens.data + row,
          probabilities.data ? probabilities.data + row : nullptr);
      check_cuda(cudaGetLastError());
    }
    return;
  }

  // Fast 2-kernel exact Top-K for top_k <= 64 (covers interactive chat & TTS).
  if (top_k <= kFastTopKMax) {
    if (vocabulary <= 4096) {
      const int blocks = std::min<int>(32, std::max<int>(1, (vocabulary + 255) / 256));
      for (std::size_t row = 0; row < logits.shape[0]; ++row) {
        scaled_indices_kernel<T><<<blocks, 256, 0, context.stream>>>(
            logits.data + row * logits.stride[0], scaled, indices, vocabulary, temperature);
        check_cuda(cudaGetLastError());
        topk_stage2_sample_kernel<<<1, 256, 0, context.stream>>>(
            scaled, indices, vocabulary, static_cast<int>(top_k), top_p, states,
            tokens.data + row, probabilities.data ? probabilities.data + row : nullptr);
        check_cuda(cudaGetLastError());
      }
      return;
    }
    const int stage1_blocks = kFastTopKBlocks;
    const int total_candidates = stage1_blocks * static_cast<int>(top_k);
    for (std::size_t row = 0; row < logits.shape[0]; ++row) {
      topk_stage1_kernel<T><<<stage1_blocks, 256, 0, context.stream>>>(
          logits.data + row * logits.stride[0], vocabulary, temperature,
          static_cast<int>(top_k), scaled, indices);
      check_cuda(cudaGetLastError());
      topk_stage2_sample_kernel<<<1, 256, 0, context.stream>>>(
          scaled, indices, total_candidates, static_cast<int>(top_k), top_p, states,
          tokens.data + row, probabilities.data ? probabilities.data + row : nullptr);
      check_cuda(cudaGetLastError());
    }
    return;
  }

  // General path for 64 < top_k <= 1024 using CUB full radix sort.
  const auto blocks = std::min<std::size_t>((plan.vocabulary + 255) / 256,
      static_cast<std::size_t>(context.multiprocessors) * 32);
  for (std::size_t row = 0; row < logits.shape[0]; ++row) {
    scaled_indices_kernel<T><<<blocks, 256, 0, context.stream>>>(
        logits.data + row * logits.stride[0], scaled, indices, vocabulary, temperature);
    check_cuda(cudaGetLastError());
    std::size_t sort_bytes = plan.sort_bytes;
    check_cuda(cub::DeviceRadixSort::SortPairsDescending(workspace.data + plan.sort_offset,
        sort_bytes, scaled, sorted, indices, sorted_indices, vocabulary, 0, 32, context.stream));
    sample_sorted_kernel<<<1, 1, 0, context.stream>>>(sorted, sorted_indices, top_k, top_p,
        false, states, tokens.data + row, probabilities.data ? probabilities.data + row : nullptr);
    check_cuda(cudaGetLastError());
  }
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
void apply_logits_policy(const ExecutionContext& context, TensorView<T, 1> logits,
                         uint32_t suppress_begin, uint32_t suppress_end,
                         uint32_t keep_token_id, bool suppress_keep_token,
                         const uint32_t* device_history, std::size_t history_len,
                         float repetition_penalty) {
  require_dense_view(logits);
  if (!std::isfinite(repetition_penalty) || repetition_penalty <= 0.0f) {
    throw std::invalid_argument("repetition_penalty must be finite and positive");
  }
  const int vocab = checked_int(logits.shape[0]);
  const int hlen = history_len ? checked_int(history_len) : 0;
  const int blocks = (vocab <= 4096) ? 1 : std::min<int>(32, (vocab + 255) / 256);
  apply_logits_policy_kernel<T><<<blocks, 256, 0, context.stream>>>(
      logits.data, vocab, suppress_begin, suppress_end, keep_token_id, suppress_keep_token,
      device_history, hlen, repetition_penalty);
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

template <typename T>
void token_probability(const ExecutionContext& context, TensorView<const T, 2> logits,
                        std::size_t row, uint32_t token, float* probability) {
  require_dense_view(logits);
  if (row >= logits.shape[0] || token >= logits.shape[1] || !probability)
    throw std::invalid_argument("Direct token probability index or output is invalid");
  probability_kernel<T><<<1, 1, 0, context.stream>>>(logits.data + row * logits.stride[0],
      checked_int(logits.shape[1]), token, probability);
  check_cuda(cudaGetLastError());
}

#define INSTANTIATE_EXECUTION(T) \
  template DenseLinearWeight<T> prepare_dense<T>(TensorView<const T, 2>, TensorView<const T, 1>); \
  template AwqLinearWeight<T> prepare_awq<T>(TensorView<const int32_t, 2>, TensorView<const T, 2>, TensorView<const int32_t, 2>, std::size_t, std::size_t, TensorView<const T, 1>); \
  template void linear<T>(const ExecutionContext&, TensorView<const T, 2>, const DenseLinearWeight<T>&, TensorView<T, 2>); \
  template void awq_linear<T>(const ExecutionContext&, TensorView<const T, 2>, const AwqLinearWeight<T>&, TensorView<T, 2>); \
  template void gather<T>(const ExecutionContext&, TensorView<const uint32_t, 1>, TensorView<const T, 2>, TensorView<T, 2>); \
  template void rope<T>(const ExecutionContext&, TensorView<T, 3>, std::size_t, float); \
  template void rope_precomputed<T>(const ExecutionContext&, TensorView<T, 3>, TensorView<const float, 2>, std::size_t, const std::size_t*, const int*); \
  template void mrope_precomputed<T>(const ExecutionContext&, TensorView<T, 3>, TensorView<const float, 2>, TensorView<const uint32_t, 2>, std::array<int, 3>, bool); \
  template void store_kv<T>(const ExecutionContext&, TensorView<const T, 2>, TensorView<T, 2>, std::size_t, const std::size_t*); \
  template void qk_rope_store_kv<T>(const ExecutionContext&, TensorView<const T, 2>, TensorView<T, 2>, TensorView<T, 2>, TensorView<T, 2>, TensorView<const T, 1>, TensorView<const T, 1>, TensorView<const float, 2>, std::size_t, std::size_t, std::size_t, float, std::size_t, std::size_t, const std::size_t*, const std::size_t*, const int*); \
  template void attention_decode<T>(const ExecutionContext&, TensorView<const T, 3>, TensorView<const T, 3>, TensorView<const T, 3>, TensorView<T, 3>, TensorView<float, 1>); \
  template void attention_prefill<T>(const ExecutionContext&, TensorView<const T, 3>, TensorView<const T, 3>, TensorView<const T, 3>, TensorView<T, 3>, std::size_t); \
  template void attention_graph<T>(const ExecutionContext&, TensorView<const T, 3>, TensorView<const T, 3>, TensorView<const T, 3>, TensorView<T, 3>, float**, int*, int*); \
  template void sample<T>(const ExecutionContext&, TensorView<const T, 2>, TensorView<uint32_t, 1>, TensorView<float, 1>, TensorView<unsigned char, 1>, const SamplingPlan&, float, float, std::size_t, curandState*); \
  template void token_probability<T>(const ExecutionContext&, TensorView<const T, 2>, std::size_t, uint32_t, float*); \
  template void apply_logits_policy<T>(const ExecutionContext&, TensorView<T, 1>, uint32_t, uint32_t, uint32_t, bool, const uint32_t*, std::size_t, float); \
  template void compose_tts_frame_device<T>(const ExecutionContext&, const T* const*, const uint32_t*, std::size_t, const T*, T*, std::size_t);

INSTANTIATE_EXECUTION(float)
INSTANTIATE_EXECUTION(__nv_bfloat16)
#undef INSTANTIATE_EXECUTION

}  // namespace op::cuda
