#include <cuda_runtime.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "operators/cuda/direct.hpp"
#include "elementwise_math.cuh"

namespace op {
namespace {

__device__ __forceinline__ float silu_value(float x) {
  // Bit classification avoids flushing a subnormal input during comparison.
  // At |x| <= 2^-125, the nonlinear correction is far below an FP32 step:
  // SiLU rounds exactly to x/2, including subnormals and signed zero.
  if ((__float_as_uint(x) & 0x7fffffffU) <= 0x01000000U) {
    return cuda::detail::multiply_preserving_subnormals(x, 0.5f);
  }
  if (x < -80.0f) {
    // In the negative tail, a fast FP32 reciprocal can flush to zero before
    // multiplication by x; expf(-x) eventually overflows as well. Evaluate the
    // stable expression in double and round only the final activation to FP32.
    const double exponential = exp(static_cast<double>(x));
    const double activation = static_cast<double>(x) * exponential /
                              (1.0 + exponential);
    // Keep the conversion independent of the translation unit's FTZ mode.
    // This is the same explicit PTX conversion used by CUDA's BF16 helpers.
    float result;
    asm("cvt.rn.f32.f64 %0, %1;" : "=f"(result) : "d"(activation));
    return result;
  }
  return x / (1.0f + expf(-x));
}

template <typename T>
__device__ __forceinline__ T silu_mul_elem(T gate_v, T up_v) {
  const float x = static_cast<float>(gate_v);
  // Keep the same rounded activation that the standalone SiLU kernel stores.
  const T activated = static_cast<T>(silu_value(x));
  // An explicit rounded multiply prevents fast-math reassociation through
  // the SiLU division; BF16 conversion preserves the intermediate rounding.
  return static_cast<T>(cuda::detail::multiply_preserving_subnormals(
      static_cast<float>(activated), static_cast<float>(up_v)));
}

template <typename T>
__global__ void silu_kernel(T* output, const T* input, int total) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < total) {
    float x = static_cast<float>(input[idx]);
    output[idx] = static_cast<T>(silu_value(x));
  }
}

template <typename T>
__global__ void silu_multiply_kernel(const T* gate, const T* up, T* output, int total) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < total) {
    output[idx] = silu_mul_elem(gate[idx], up[idx]);
  }
}

__global__ void silu_multiply_bf16_vec8_kernel(const float4* __restrict__ gate,
                                               const float4* __restrict__ up,
                                               float4* __restrict__ output,
                                               int total_vec8) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < total_vec8) {
    const float4 gv = gate[idx];
    const float4 uv = up[idx];
    float4 ov;
    const __nv_bfloat16* g = reinterpret_cast<const __nv_bfloat16*>(&gv);
    const __nv_bfloat16* u = reinterpret_cast<const __nv_bfloat16*>(&uv);
    __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      o[k] = silu_mul_elem(g[k], u[k]);
    }
    output[idx] = ov;
  }
}

template <typename T>
__global__ void silu_multiply_split_kernel(const T* __restrict__ gate_up, T* __restrict__ output,
                                           int rows, int width) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = rows * width;
  if (idx < total) {
    const int row = idx / width;
    const int col = idx % width;
    const std::size_t base = static_cast<std::size_t>(row) * (2 * static_cast<std::size_t>(width));
    output[idx] = silu_mul_elem(gate_up[base + col], gate_up[base + width + col]);
  }
}

__global__ void silu_multiply_split_bf16_vec8_kernel(const float4* __restrict__ gate_up,
                                                     float4* __restrict__ output,
                                                     int rows, int vec_width) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = rows * vec_width;
  if (idx < total) {
    const int row = idx / vec_width;
    const int col = idx % vec_width;
    const std::size_t base =
        static_cast<std::size_t>(row) * (2 * static_cast<std::size_t>(vec_width));
    const float4 gv = gate_up[base + col];
    const float4 uv = gate_up[base + vec_width + col];
    float4 ov;
    const __nv_bfloat16* g = reinterpret_cast<const __nv_bfloat16*>(&gv);
    const __nv_bfloat16* u = reinterpret_cast<const __nv_bfloat16*>(&uv);
    __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      o[k] = silu_mul_elem(g[k], u[k]);
    }
    output[idx] = ov;
  }
}

bool aligned16(const void* p) {
  return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0;
}

}  // namespace

template <typename T>
void cuda::silu(ArrayView<const T> input, ArrayView<T> output, cudaStream_t stream) {
  std::size_t total = input.size;
  if (output.size != total) {
    throw std::runtime_error("SiLU operator: input and output views must have the same size");
  }
  if (total == 0) {
    return;
  }
  if (total > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::runtime_error("SiLU CUDA view extent exceeds the kernel index range");
  }

  constexpr int threads_per_block = 256;
  const int blocks = static_cast<int>((total + threads_per_block - 1) / threads_per_block);

  silu_kernel<T><<<blocks, threads_per_block, 0, stream>>>(
      output.data, input.data, static_cast<int>(total));

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error("CUDA error in SiLU kernel: " +
                             std::string(cudaGetErrorString(err)));
  }
}

template <typename T>
void cuda::silu_multiply(ArrayView<const T> gate, ArrayView<const T> up,
                         ArrayView<T> output, cudaStream_t stream) {
  const std::size_t total = gate.size;
  if (up.size != total || output.size != total) {
    throw std::runtime_error("SiLU multiply operator: input and output views must have the same size");
  }
  if (!total) return;
  if (total > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::runtime_error("SiLU multiply CUDA view extent exceeds the kernel index range");
  }
  constexpr int threads = 256;
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    if ((total & 7U) == 0 && aligned16(gate.data) && aligned16(up.data) && aligned16(output.data)) {
      const int total_vec8 = static_cast<int>(total >> 3);
      const int blocks = (total_vec8 + threads - 1) / threads;
      silu_multiply_bf16_vec8_kernel<<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const float4*>(gate.data),
          reinterpret_cast<const float4*>(up.data),
          reinterpret_cast<float4*>(output.data), total_vec8);
    } else {
      const int blocks = static_cast<int>((total + threads - 1) / threads);
      silu_multiply_kernel<T><<<blocks, threads, 0, stream>>>(
          gate.data, up.data, output.data, static_cast<int>(total));
    }
  } else {
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    silu_multiply_kernel<T><<<blocks, threads, 0, stream>>>(
        gate.data, up.data, output.data, static_cast<int>(total));
  }
  const auto status = cudaGetLastError();
  if (status != cudaSuccess) {
    throw std::runtime_error("CUDA error in SiLU multiply kernel: " +
                             std::string(cudaGetErrorString(status)));
  }
}

template <typename T>
void cuda::silu_multiply_split(ArrayView<const T> gate_up, ArrayView<T> output,
                               std::size_t rows, std::size_t width, cudaStream_t stream) {
  if (rows == 0 || width == 0) {
    if (gate_up.size != 0 || output.size != 0) {
      throw std::runtime_error("SiLU multiply split: mismatched empty extent");
    }
    return;
  }
  if (width > std::numeric_limits<std::size_t>::max() / 2 ||
      rows > std::numeric_limits<std::size_t>::max() / (2 * width)) {
    throw std::runtime_error("SiLU multiply split extent overflow");
  }
  const std::size_t total = rows * width;
  if (output.size != total || gate_up.size != 2 * total) {
    throw std::runtime_error("SiLU multiply split: input must be [rows, 2*width] and output [rows, width]");
  }
  if (total > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::runtime_error("SiLU multiply split CUDA extent exceeds kernel index range");
  }
  constexpr int threads = 256;
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    if ((width & 7U) == 0 && aligned16(gate_up.data) && aligned16(output.data)) {
      const int vec_width = static_cast<int>(width >> 3);
      const int total_vec = static_cast<int>(rows) * vec_width;
      const int blocks = (total_vec + threads - 1) / threads;
      silu_multiply_split_bf16_vec8_kernel<<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const float4*>(gate_up.data),
          reinterpret_cast<float4*>(output.data), static_cast<int>(rows), vec_width);
    } else {
      const int blocks = static_cast<int>((total + threads - 1) / threads);
      silu_multiply_split_kernel<T><<<blocks, threads, 0, stream>>>(
          gate_up.data, output.data, static_cast<int>(rows), static_cast<int>(width));
    }
  } else {
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    silu_multiply_split_kernel<T><<<blocks, threads, 0, stream>>>(
        gate_up.data, output.data, static_cast<int>(rows), static_cast<int>(width));
  }
  const auto status = cudaGetLastError();
  if (status != cudaSuccess) {
    throw std::runtime_error("CUDA error in SiLU multiply split kernel: " +
                             std::string(cudaGetErrorString(status)));
  }
}

template void cuda::silu<float>(ArrayView<const float>, ArrayView<float>, cudaStream_t);
template void cuda::silu<__nv_bfloat16>(ArrayView<const __nv_bfloat16>, ArrayView<__nv_bfloat16>, cudaStream_t);
template void cuda::silu_multiply<float>(ArrayView<const float>, ArrayView<const float>, ArrayView<float>, cudaStream_t);
template void cuda::silu_multiply<__nv_bfloat16>(ArrayView<const __nv_bfloat16>, ArrayView<const __nv_bfloat16>, ArrayView<__nv_bfloat16>, cudaStream_t);
template void cuda::silu_multiply_split<float>(ArrayView<const float>, ArrayView<float>, std::size_t, std::size_t, cudaStream_t);
template void cuda::silu_multiply_split<__nv_bfloat16>(ArrayView<const __nv_bfloat16>, ArrayView<__nv_bfloat16>, std::size_t, std::size_t, cudaStream_t);

}  // namespace op
