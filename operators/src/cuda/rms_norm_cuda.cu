#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "operators/cuda/direct.hpp"

namespace op {
namespace {

__device__ __forceinline__ float warp_reduce_sum(float val) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffff, val, offset);
  }
  return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
  __shared__ float s_warp_sums[32];
  const int lane = threadIdx.x & 31;
  const int warp_id = threadIdx.x >> 5;
  val = warp_reduce_sum(val);
  if (lane == 0) s_warp_sums[warp_id] = val;
  __syncthreads();
  const int num_warps = (blockDim.x + 31) >> 5;
  float total = 0.0f;
  if (warp_id == 0) {
    total = (lane < num_warps) ? s_warp_sums[lane] : 0.0f;
    total = warp_reduce_sum(total);
  }
  return total;
}

template <typename T>
__device__ __forceinline__ T scale_norm_value(float x, float inv_rms, T w) {
  const float wf = static_cast<float>(w);
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    // Qwen RMSNorm casts the normalized activation back to BF16
    // before applying its BF16 weight. Preserve both roundings.
    const float normalized = __bfloat162float(__float2bfloat16_rn(x * inv_rms));
    return __float2bfloat16_rn(normalized * wf);
  } else {
    return static_cast<T>((x * inv_rms) * wf);
  }
}

template <typename T>
__device__ __forceinline__ T add_exact(T a, T b) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
#if __CUDA_ARCH__ >= 800
    return __hadd(a, b);
#else
    return __float2bfloat16_rn(__bfloat162float(a) + __bfloat162float(b));
#endif
  } else {
    return a + b;
  }
}

// Fast vectorized BF16 RMSNorm (and optional fused residual add).
// Requires row_size % 8 == 0 and 16-byte aligned pointers.
template <bool FusedAdd>
__global__ void rms_norm_bf16_vec8_kernel(__nv_bfloat16* residual_or_null,
                                          const __nv_bfloat16* input_or_delta,
                                          __nv_bfloat16* output,
                                          const __nv_bfloat16* __restrict__ weight,
                                          float eps, std::size_t row_size) {
  const std::size_t row = blockIdx.x;
  const std::size_t vec_cols = row_size >> 3;
  const std::size_t row_vec_offset = row * vec_cols;

  float4* res_v = FusedAdd ? reinterpret_cast<float4*>(residual_or_null) + row_vec_offset : nullptr;
  const float4* in_v = reinterpret_cast<const float4*>(input_or_delta) + row_vec_offset;
  float4* out_v = reinterpret_cast<float4*>(output) + row_vec_offset;
  const float4* w_v = reinterpret_cast<const float4*>(weight);

  // Up to 4 float4 vectors per thread covers row_size up to 32 * blockDim.x (e.g. 10240).
  float4 cached[4];
  float local_sum = 0.0f;
  int slot = 0;
  for (std::size_t i = threadIdx.x; i < vec_cols; i += blockDim.x) {
    float4 v;
    if constexpr (FusedAdd) {
      float4 r = res_v[i];
      float4 d = in_v[i];
      __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&r);
      const __nv_bfloat162* d2 = reinterpret_cast<const __nv_bfloat162*>(&d);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
#if __CUDA_ARCH__ >= 800
        r2[k] = __hadd2(r2[k], d2[k]);
#else
        r2[k] = __halves2bfloat162(add_exact(r2[k].x, d2[k].x), add_exact(r2[k].y, d2[k].y));
#endif
      }
      res_v[i] = r;
      v = r;
    } else {
      v = in_v[i];
    }
    if (slot < 4) cached[slot] = v;
    ++slot;
    const __nv_bfloat16* elem = reinterpret_cast<const __nv_bfloat16*>(&v);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float x = __bfloat162float(elem[k]);
      local_sum += x * x;
    }
  }

  const float block_sum = block_reduce_sum(local_sum);
  __shared__ float s_inv_rms;
  if (threadIdx.x == 0) {
    s_inv_rms = rsqrtf(block_sum / static_cast<float>(row_size) + eps);
  }
  __syncthreads();
  const float inv_rms = s_inv_rms;

  slot = 0;
  for (std::size_t i = threadIdx.x; i < vec_cols; i += blockDim.x) {
    const float4 v = (slot < 4) ? cached[slot] : (FusedAdd ? res_v[i] : in_v[i]);
    ++slot;
    const float4 w = w_v[i];
    float4 o;
    const __nv_bfloat16* x_elem = reinterpret_cast<const __nv_bfloat16*>(&v);
    const __nv_bfloat16* w_elem = reinterpret_cast<const __nv_bfloat16*>(&w);
    __nv_bfloat16* o_elem = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      o_elem[k] = scale_norm_value<__nv_bfloat16>(__bfloat162float(x_elem[k]), inv_rms, w_elem[k]);
    }
    out_v[i] = o;
  }
}

template <typename T, bool FusedAdd>
__global__ void rms_norm_scalar_kernel(T* residual_or_null, const T* input_or_delta, T* output,
                                       const T* __restrict__ weight, float eps,
                                       std::size_t row_size) {
  const std::size_t row = blockIdx.x;
  T* res_row = FusedAdd ? residual_or_null + row * row_size : nullptr;
  const T* in_row = input_or_delta + row * row_size;
  T* out_row = output + row * row_size;

  float local_sum = 0.0f;
  float val[10];
  int slot = 0;
  for (std::size_t i = threadIdx.x; i < row_size; i += blockDim.x) {
    T cur;
    if constexpr (FusedAdd) {
      cur = add_exact(res_row[i], in_row[i]);
      res_row[i] = cur;
    } else {
      cur = in_row[i];
    }
    const float x = static_cast<float>(cur);
    if (slot < 10) val[slot] = x;
    ++slot;
    local_sum += x * x;
  }

  const float block_sum = block_reduce_sum(local_sum);
  __shared__ float s_inv_rms;
  if (threadIdx.x == 0) {
    s_inv_rms = rsqrtf(block_sum / static_cast<float>(row_size) + eps);
  }
  __syncthreads();
  const float inv_rms = s_inv_rms;

  slot = 0;
  for (std::size_t i = threadIdx.x; i < row_size; i += blockDim.x) {
    const float x = (slot < 10) ? val[slot] : static_cast<float>(FusedAdd ? res_row[i] : in_row[i]);
    ++slot;
    out_row[i] = scale_norm_value<T>(x, inv_rms, weight[i]);
  }
}

int choose_threads(std::size_t work_items) {
  int threads = 32;
  while (threads < 1024 && static_cast<std::size_t>(threads) < work_items) {
    threads <<= 1;
  }
  return threads;
}

bool is_aligned_16(const void* ptr) {
  return (reinterpret_cast<std::uintptr_t>(ptr) & 15U) == 0;
}

}  // namespace

template <typename T>
void cuda::rms_norm(ArrayView<const T> input, ArrayView<const T> weight,
                    ArrayView<T> output, std::size_t batch_size,
                    std::size_t feature_dim, float eps, cudaStream_t stream) {
  if (output.size != input.size) {
    throw std::runtime_error("RMSNorm operator: input and output views must have the same size");
  }
  if (input.size == 0) {
    return;
  }
  if (feature_dim == 0 || feature_dim > 10240) {
    throw std::runtime_error("RMSNorm CUDA feature_dim must be between 1 and 10240");
  }
  if (batch_size > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::runtime_error("RMSNorm CUDA row count exceeds the kernel index range");
  }
  if (input.size % feature_dim != 0 || input.size / feature_dim != batch_size ||
      weight.size != feature_dim) {
    throw std::runtime_error("RMSNorm CUDA view extents do not match rows and feature_dim");
  }

  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    if ((feature_dim & 7U) == 0 && is_aligned_16(input.data) && is_aligned_16(output.data) &&
        is_aligned_16(weight.data)) {
      const int threads = choose_threads(feature_dim >> 3);
      rms_norm_bf16_vec8_kernel<false><<<static_cast<unsigned>(batch_size), threads, 0, stream>>>(
          nullptr, input.data, output.data, weight.data, eps, feature_dim);
    } else {
      const int threads = choose_threads(feature_dim);
      rms_norm_scalar_kernel<T, false><<<static_cast<unsigned>(batch_size), threads, 0, stream>>>(
          nullptr, input.data, output.data, weight.data, eps, feature_dim);
    }
  } else {
    const int threads = choose_threads(feature_dim);
    rms_norm_scalar_kernel<T, false><<<static_cast<unsigned>(batch_size), threads, 0, stream>>>(
        nullptr, input.data, output.data, weight.data, eps, feature_dim);
  }

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    std::cerr << "CUDA error after rms_norm kernel launch: " << cudaGetErrorString(err) << std::endl;
    throw std::runtime_error("CUDA rms_norm kernel launch failed");
  }
}

template <typename T>
void cuda::add_rms_norm(ArrayView<T> residual, ArrayView<const T> delta,
                        ArrayView<const T> weight, ArrayView<T> output,
                        std::size_t batch_size, std::size_t feature_dim, float eps,
                        cudaStream_t stream) {
  if (delta.size != residual.size || output.size != residual.size) {
    throw std::runtime_error("Add+RMSNorm operator: input and output views must have the same size");
  }
  if (residual.size == 0) {
    return;
  }
  if (feature_dim == 0 || feature_dim > 10240) {
    throw std::runtime_error("Add+RMSNorm CUDA feature_dim must be between 1 and 10240");
  }
  if (batch_size > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::runtime_error("Add+RMSNorm CUDA row count exceeds the kernel index range");
  }
  if (residual.size % feature_dim != 0 || residual.size / feature_dim != batch_size ||
      weight.size != feature_dim) {
    throw std::runtime_error("Add+RMSNorm CUDA view extents do not match rows and feature_dim");
  }

  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    if ((feature_dim & 7U) == 0 && is_aligned_16(residual.data) && is_aligned_16(delta.data) &&
        is_aligned_16(output.data) && is_aligned_16(weight.data)) {
      const int threads = choose_threads(feature_dim >> 3);
      rms_norm_bf16_vec8_kernel<true><<<static_cast<unsigned>(batch_size), threads, 0, stream>>>(
          residual.data, delta.data, output.data, weight.data, eps, feature_dim);
    } else {
      const int threads = choose_threads(feature_dim);
      rms_norm_scalar_kernel<T, true><<<static_cast<unsigned>(batch_size), threads, 0, stream>>>(
          residual.data, delta.data, output.data, weight.data, eps, feature_dim);
    }
  } else {
    const int threads = choose_threads(feature_dim);
    rms_norm_scalar_kernel<T, true><<<static_cast<unsigned>(batch_size), threads, 0, stream>>>(
        residual.data, delta.data, output.data, weight.data, eps, feature_dim);
  }

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("CUDA add_rms_norm kernel launch failed: ") +
                             cudaGetErrorString(err));
  }
}

template void cuda::rms_norm<float>(ArrayView<const float>, ArrayView<const float>, ArrayView<float>, std::size_t, std::size_t, float, cudaStream_t);
template void cuda::rms_norm<__nv_bfloat16>(ArrayView<const __nv_bfloat16>, ArrayView<const __nv_bfloat16>, ArrayView<__nv_bfloat16>, std::size_t, std::size_t, float, cudaStream_t);
template void cuda::add_rms_norm<float>(ArrayView<float>, ArrayView<const float>, ArrayView<const float>, ArrayView<float>, std::size_t, std::size_t, float, cudaStream_t);
template void cuda::add_rms_norm<__nv_bfloat16>(ArrayView<__nv_bfloat16>, ArrayView<const __nv_bfloat16>, ArrayView<const __nv_bfloat16>, ArrayView<__nv_bfloat16>, std::size_t, std::size_t, float, cudaStream_t);

}  // namespace op
