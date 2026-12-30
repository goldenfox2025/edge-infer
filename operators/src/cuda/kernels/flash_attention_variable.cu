// Warp-parallel register-only Split-KV FlashDecoding for eager decode (head_dim == 128).
// All 4 warps per block participate in both Q@K^T and P@V with zero __syncthreads()
// inside the KV loop, preserving exact FP32 per-branch [o[0..127], m, l] outputs.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>

#include <algorithm>
#include <stdexcept>

#include "operators/cuda/execution_kernels.cuh"

namespace cuda_OP {
namespace {

constexpr int kHeadDim = 128;
constexpr int kWarps = 4;
constexpr int kElemsPerLane = 4;  // 32 lanes * 4 = 128

template <typename T>
__device__ __forceinline__ void load_4_as_float(const T* ptr, float out[4]) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
    const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
    out[0] = __bfloat162float(b[0]);
    out[1] = __bfloat162float(b[1]);
    out[2] = __bfloat162float(b[2]);
    out[3] = __bfloat162float(b[3]);
  } else {
    const float4 raw = *reinterpret_cast<const float4*>(ptr);
    out[0] = raw.x;
    out[1] = raw.y;
    out[2] = raw.z;
    out[3] = raw.w;
  }
}

template <typename T>
__global__ __launch_bounds__(kWarps * 32, 4)
void flash_decode_splitkv_variable_kernel(
    const T* __restrict__ q,
    const T* __restrict__ k_base,
    const T* __restrict__ v_base,
    float* __restrict__ workspace,
    int n_q_h, int n_kv_h, int n_groups,
    int total_len, int per_branch, int branch_count,
    float softmax_scale) {
  const int head_id = blockIdx.x;
  const int branch_id = blockIdx.y;
  if (branch_id >= branch_count) return;

  const int start = branch_id * per_branch;
  const int end = min(start + per_branch, total_len);
  const int kv_head = head_id / n_groups;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int d_base = lane * kElemsPerLane;

  float* branch_out = workspace +
      (static_cast<std::size_t>(branch_id) * n_q_h + head_id) * (kHeadDim + 2);

  if (start >= end) {
    if (warp_id == 0) {
      branch_out[d_base + 0] = 0.0f;
      branch_out[d_base + 1] = 0.0f;
      branch_out[d_base + 2] = 0.0f;
      branch_out[d_base + 3] = 0.0f;
      if (lane == 0) {
        branch_out[kHeadDim] = -INFINITY;
        branch_out[kHeadDim + 1] = 0.0f;
      }
    }
    return;
  }

  float q_reg[4];
  load_4_as_float(q + head_id * kHeadDim + d_base, q_reg);
  q_reg[0] *= softmax_scale;
  q_reg[1] *= softmax_scale;
  q_reg[2] *= softmax_scale;
  q_reg[3] *= softmax_scale;

  float m_w = -INFINITY;
  float l_w = 0.0f;
  float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  const std::size_t kv_row_stride = static_cast<std::size_t>(n_kv_h) * kHeadDim;
  const std::size_t kv_head_off = static_cast<std::size_t>(kv_head) * kHeadDim + d_base;

  // Each warp processes disjoint tokens with zero block barriers inside the loop.
  for (int tok = start + warp_id; tok < end; tok += kWarps) {
    const std::size_t kv_idx = static_cast<std::size_t>(tok) * kv_row_stride + kv_head_off;
    float k_reg[4];
    load_4_as_float(k_base + kv_idx, k_reg);
    float dot = q_reg[0] * k_reg[0] + q_reg[1] * k_reg[1] +
                q_reg[2] * k_reg[2] + q_reg[3] * k_reg[3];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      dot += __shfl_xor_sync(0xffffffff, dot, off);
    }

    float v_reg[4];
    load_4_as_float(v_base + kv_idx, v_reg);

    const float new_m = fmaxf(m_w, dot);
    const float exp_old = (l_w > 0.0f) ? __expf(m_w - new_m) : 0.0f;
    const float exp_cur = __expf(dot - new_m);
    l_w = l_w * exp_old + exp_cur;
    o_reg[0] = fmaf(exp_cur, v_reg[0], o_reg[0] * exp_old);
    o_reg[1] = fmaf(exp_cur, v_reg[1], o_reg[1] * exp_old);
    o_reg[2] = fmaf(exp_cur, v_reg[2], o_reg[2] * exp_old);
    o_reg[3] = fmaf(exp_cur, v_reg[3], o_reg[3] * exp_old);
    m_w = new_m;
  }

  // Merge the 4 warps' partial (m, l, o) in shared memory.
  __shared__ float s_m[kWarps];
  __shared__ float s_l[kWarps];
  __shared__ float s_o[kWarps][kHeadDim];

  if (lane == 0) {
    s_m[warp_id] = m_w;
    s_l[warp_id] = l_w;
  }
  s_o[warp_id][d_base + 0] = o_reg[0];
  s_o[warp_id][d_base + 1] = o_reg[1];
  s_o[warp_id][d_base + 2] = o_reg[2];
  s_o[warp_id][d_base + 3] = o_reg[3];
  __syncthreads();

  if (warp_id == 0) {
    float gm = -INFINITY;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) gm = fmaxf(gm, s_m[w]);

    float gl = 0.0f;
    float go[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      if (s_l[w] > 0.0f) {
        const float scale = __expf(s_m[w] - gm);
        gl += s_l[w] * scale;
        go[0] = fmaf(s_o[w][d_base + 0], scale, go[0]);
        go[1] = fmaf(s_o[w][d_base + 1], scale, go[1]);
        go[2] = fmaf(s_o[w][d_base + 2], scale, go[2]);
        go[3] = fmaf(s_o[w][d_base + 3], scale, go[3]);
      }
    }
    branch_out[d_base + 0] = go[0];
    branch_out[d_base + 1] = go[1];
    branch_out[d_base + 2] = go[2];
    branch_out[d_base + 3] = go[3];
    if (lane == 0) {
      branch_out[kHeadDim] = gm;
      branch_out[kHeadDim + 1] = gl;
    }
  }
}

}  // namespace
}  // namespace cuda_OP

namespace op::cuda::detail {

template <typename T>
void launch_decode_128(const ExecutionContext& context, TensorView<const T, 3> q,
    TensorView<const T, 3> k, TensorView<const T, 3> v, TensorView<T, 3> output,
    TensorView<float, 1> workspace) {
  const int heads = q.shape[1], kv_heads = k.shape[1], width = q.shape[2];
  const int length = k.shape[0];
  const int branches = std::min((length + 7) / 8, 5);
  const int per_branch = (length + branches - 1) / branches;
  const std::size_t output_elements = static_cast<std::size_t>(heads) * (width + 2);
  cuda_OP::flash_decode_splitkv_variable_kernel<T>
      <<<dim3(heads, branches), cuda_OP::kWarps * 32, 0, context.stream>>>(
          q.data, k.data, v.data, workspace.data,
          heads, kv_heads, heads / kv_heads, length, per_branch, branches,
          1.0f / sqrtf(static_cast<float>(width)));
  const auto result = cudaGetLastError();
  if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
  launch_attention_gather(context,
      workspace.data,
      branches > 1 ? workspace.data + output_elements : nullptr,
      branches > 2 ? workspace.data + 2 * output_elements : nullptr,
      branches > 3 ? workspace.data + 3 * output_elements : nullptr,
      branches > 4 ? workspace.data + 4 * output_elements : nullptr,
      branches, output);
}

template void launch_decode_128<float>(const ExecutionContext&, TensorView<const float, 3>, TensorView<const float, 3>, TensorView<const float, 3>, TensorView<float, 3>, TensorView<float, 1>);
template void launch_decode_128<__nv_bfloat16>(const ExecutionContext&, TensorView<const __nv_bfloat16, 3>, TensorView<const __nv_bfloat16, 3>, TensorView<const __nv_bfloat16, 3>, TensorView<__nv_bfloat16, 3>, TensorView<float, 1>);

}  // namespace op::cuda::detail
