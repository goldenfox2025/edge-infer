#include "operators/cuda/execution.hpp"
#include "operators/cuda/execution_kernels.cuh"
#include "cuda/execution_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace op::cuda {
namespace {

using internal::aligned_attention_view;
using internal::check_blas;
using internal::check_cuda;
using internal::checked_int;
using internal::require_dense_view;
using internal::require_head_view;

template <typename T>
void require_attention(TensorView<const T, 3> q, TensorView<const T, 3> k,
                       TensorView<const T, 3> v, TensorView<T, 3> output) {
  require_head_view(q);
  require_head_view(k);
  require_head_view(v);
  require_head_view(output);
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

}  // namespace

ExecutionContext prepare_execution_context(cublasHandle_t handle, cudaStream_t stream) {
  ExecutionContext context;
  context.handle = handle;
  context.stream = stream;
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
  prepared.data = weight.data;
  prepared.bias = bias.data;
  prepared.input_features = input;
  prepared.output_features = output;
  if (weight.stride[0] == 1 && weight.stride[1] >= weight.shape[0]) {
    prepared.operation = CUBLAS_OP_T;
    prepared.leading_dimension = checked_int(weight.stride[1]);
  } else if (weight.stride[1] == 1 && weight.stride[0] >= weight.shape[1]) {
    prepared.operation = CUBLAS_OP_N;
    prepared.leading_dimension = checked_int(weight.stride[0]);
  } else {
    throw std::invalid_argument("Direct dense linear supports row-major or transposed matrix views");
  }
  return prepared;
}

template <typename T>
AwqLinearWeight<T> prepare_awq(TensorView<const int32_t, 2> qweight,
    TensorView<const T, 2> scales, TensorView<const int32_t, 2> zeros,
    std::size_t group_size, std::size_t input_features, TensorView<const T, 1> bias) {
  require_dense_view(qweight);
  require_dense_view(scales);
  require_dense_view(zeros);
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
  require_dense_view(input);
  require_dense_view(output);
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
  require_dense_view(input);
  require_dense_view(output);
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
  require_dense_view(ids);
  require_dense_view(table);
  require_dense_view(output);
  if (output.shape[0] != ids.shape[0] || output.shape[1] != table.shape[1])
    throw std::invalid_argument("Direct gather input/output shapes differ");
  const auto blocks = std::min<std::size_t>((output.numel() + 255) / 256,
                                           context.multiprocessors * 32);
  gather_rows_kernel<T><<<blocks, 256, 0, context.stream>>>(ids.data, table.data, output.data,
      output.numel(), table.shape[1], table.shape[0]);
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
  } else {
    launch_scalar_attention(context, q, k, v, output, k.shape[0] - 1);
  }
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
  } else {
    launch_scalar_attention(context, q, k, v, output, 0, lengths, pingpong);
  }
}

#define INSTANTIATE_EXECUTION_CORE(T) \
  template DenseLinearWeight<T> prepare_dense<T>(TensorView<const T, 2>, TensorView<const T, 1>); \
  template AwqLinearWeight<T> prepare_awq<T>(TensorView<const int32_t, 2>, TensorView<const T, 2>, TensorView<const int32_t, 2>, std::size_t, std::size_t, TensorView<const T, 1>); \
  template void linear<T>(const ExecutionContext&, TensorView<const T, 2>, const DenseLinearWeight<T>&, TensorView<T, 2>); \
  template void awq_linear<T>(const ExecutionContext&, TensorView<const T, 2>, const AwqLinearWeight<T>&, TensorView<T, 2>); \
  template void gather<T>(const ExecutionContext&, TensorView<const uint32_t, 1>, TensorView<const T, 2>, TensorView<T, 2>); \
  template void attention_decode<T>(const ExecutionContext&, TensorView<const T, 3>, TensorView<const T, 3>, TensorView<const T, 3>, TensorView<T, 3>, TensorView<float, 1>); \
  template void attention_prefill<T>(const ExecutionContext&, TensorView<const T, 3>, TensorView<const T, 3>, TensorView<const T, 3>, TensorView<T, 3>, std::size_t); \
  template void attention_graph<T>(const ExecutionContext&, TensorView<const T, 3>, TensorView<const T, 3>, TensorView<const T, 3>, TensorView<T, 3>, float**, int*, int*);

INSTANTIATE_EXECUTION_CORE(float)
INSTANTIATE_EXECUTION_CORE(__nv_bfloat16)
#undef INSTANTIATE_EXECUTION_CORE

}  // namespace op::cuda
