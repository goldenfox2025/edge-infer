// Packed INT4 AWQ kernels. Keep the weight/zero packing order and group-size layout consistent with the loader.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <stdint.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "ptx_common.h"
#include "operators/cuda/execution_kernels.cuh"

namespace cuda_OP {

constexpr int BITS = 4;
constexpr int PACK_FACTOR = 32 / BITS;
constexpr int WARP_SIZE = 32;

// Bank-conflict-free swizzle for 32-BF16 (64-byte) shared-memory rows:
// Maps 8 rows x 8-BF16 chunks cleanly across all 32 shared memory banks.
static __device__ __forceinline__ int swizzle_32_col(int row, int col) {
  return (((col >> 3) ^ ((row >> 1) & 3)) << 3);
}

// High-throughput BF16 AWQ MMA GEMM for prefill (M > 1).
// Tile: BM=32, BN=64, BK=32, 8 warps (2 in M x 4 in N) = 256 threads.
// Each thread unpacks 1 unique int32_t (8 INT4 weights) per K-stage and writes
// one 128-bit float4 store into swizzled smemB, eliminating 8x redundant global reads.
template <bool UniformGroup8>
__global__ __launch_bounds__(256, 2)
void awq_gemm_bf16_mma_bk32_kernel(
    const __nv_bfloat16* __restrict__ A,   // [M, K]
    const int32_t* __restrict__ qwt,       // [N, K/8] (N-major)
    const __nv_bfloat16* __restrict__ scl, // [N, G_padded] (N-major)
    const int32_t* __restrict__ zos,       // [N, G/8] (N-major)
    __nv_bfloat16* __restrict__ C,         // [M, N]
    int M, int N, int K, int group_size, int G_PADDED,
    const __nv_bfloat16* __restrict__ bias) {
  constexpr int BM = 32;
  constexpr int BN = 64;
  constexpr int BK = 32;
  constexpr int K_STAGE = 2;
  constexpr int SA_SIZE = BM * BK;
  constexpr int SB_SIZE = BN * BK;
  constexpr int VEC_SIZE = 8;  // 16 bytes / sizeof(bf16)

  const int G = K / group_size;
  const int K_PACKED = K >> 3;
  const int G_PACKED = (G + 7) >> 3;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int warp_m_id = warp_id >> 2;  // 0..1
  const int warp_n_id = warp_id & 3;   // 0..3
  const int global_m_base = blockIdx.x * BM;
  const int global_n_base = blockIdx.y * BN;

  __shared__ __align__(16) __nv_bfloat16 smemA[K_STAGE * SA_SIZE];
  __shared__ __align__(16) __nv_bfloat16 smemB[K_STAGE * SB_SIZE];
  const uint32_t smem_a_base = __cvta_generic_to_shared(smemA);

  uint32_t RC[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  // Helper lambdas to load one BK=32 stage of A (128 float4 loads across 256 threads)
  // and one BK=32 stage of B (256 unique int32 chunks = exactly 1 per thread!).
  auto load_stage = [&](int k_base, int stage) {
    // Load A: 32 rows * (32/8 = 4) float4 chunks = 128 chunks (first 128 threads).
    if (tid < 128) {
      const int smem_row = tid >> 2;
      const int smem_col = (tid & 3) << 3;
      const int grow = global_m_base + smem_row;
      const int gcol = k_base + smem_col;
      const int sw_col = swizzle_32_col(smem_row, smem_col);
      const uint32_t dst_ptr = smem_a_base + (stage * SA_SIZE + smem_row * BK + sw_col) * sizeof(__nv_bfloat16);
      if (grow < M && gcol + 7 < K) {
        CP_ASYNC_CG(dst_ptr, &A[static_cast<std::size_t>(grow) * K + gcol], 16);
      } else {
        float4 zero_v{0.0f, 0.0f, 0.0f, 0.0f};
        *reinterpret_cast<float4*>(smemA + stage * SA_SIZE + smem_row * BK + sw_col) = zero_v;
      }
    }

    // Load & dequantize B: 64 rows * (32/8 = 4) int32 chunks = 256 chunks (1 per thread!).
    const int smem_row = tid >> 2;
    const int smem_col = (tid & 3) << 3;
    const int grow = global_n_base + smem_row;
    const int gcol = k_base + smem_col;
    float4 deq_vec;
    __nv_bfloat16* vals = reinterpret_cast<__nv_bfloat16*>(&deq_vec);

    if (grow < N && gcol < K) {
      const uint32_t qval = static_cast<uint32_t>(__ldg(&qwt[static_cast<std::size_t>(grow) * K_PACKED + (gcol >> 3)]));
      if constexpr (UniformGroup8) {
        const int g = gcol / group_size;
        const float s = __bfloat162float(__ldg(&scl[static_cast<std::size_t>(grow) * G_PADDED + g]));
        const uint32_t zpack = static_cast<uint32_t>(__ldg(&zos[static_cast<std::size_t>(grow) * G_PACKED + (g >> 3)]));
        const int z = static_cast<int>((zpack >> ((g & 7) << 2)) & 0xfU);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int w = static_cast<int>((qval >> (i << 2)) & 0xfU);
          vals[i] = __float2bfloat16_rn(static_cast<float>(w - z) * s);
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int c = gcol + i;
          if (c < K) {
            const int g = c / group_size;
            const float s = __bfloat162float(__ldg(&scl[static_cast<std::size_t>(grow) * G_PADDED + g]));
            const uint32_t zpack = static_cast<uint32_t>(__ldg(&zos[static_cast<std::size_t>(grow) * G_PACKED + (g >> 3)]));
            const int z = static_cast<int>((zpack >> ((g & 7) << 2)) & 0xfU);
            const int w = static_cast<int>((qval >> (i << 2)) & 0xfU);
            vals[i] = __float2bfloat16_rn(static_cast<float>(w - z) * s);
          } else {
            vals[i] = __float2bfloat16_rn(0.0f);
          }
        }
      }
    } else {
      deq_vec = {0.0f, 0.0f, 0.0f, 0.0f};
    }

    const int sw_col = swizzle_32_col(smem_row, smem_col);
    *reinterpret_cast<float4*>(smemB + stage * SB_SIZE + smem_row * BK + sw_col) = deq_vec;
    CP_ASYNC_COMMIT_GROUP();
  };

  auto compute_stage = [&](int stage) {
    uint32_t RA[4], RB[4];
#pragma unroll
    for (int tile_k = 0; tile_k < BK; tile_k += 16) {
      // Load A fragment (16x16) via ldmatrix.x4
      const int a_row = warp_m_id * 16 + (lane_id & 15);
      const int a_col = tile_k + ((lane_id >> 4) * VEC_SIZE);
      const int a_sw = swizzle_32_col(a_row, a_col);
      const uint32_t a_ptr = __cvta_generic_to_shared(smemA + stage * SA_SIZE + a_row * BK + a_sw);
      LDMATRIX_X4(RA[0], RA[1], RA[2], RA[3], a_ptr);

      // Load B fragment (16x16) via two ldmatrix.x2
      const int b_col = tile_k + ((lane_id >> 3) & 1) * VEC_SIZE;
      const int b_row1 = warp_n_id * 16 + (lane_id & 7);
      const int b_sw1 = swizzle_32_col(b_row1, b_col);
      const uint32_t b_ptr1 = static_cast<uint32_t>(
          __cvta_generic_to_shared(smemB + stage * SB_SIZE + b_row1 * BK + b_sw1));
      LDMATRIX_X2(RB[0], RB[1], b_ptr1);

      const int b_row2 = warp_n_id * 16 + 8 + (lane_id & 7);
      const int b_sw2 = swizzle_32_col(b_row2, b_col);
      const uint32_t b_ptr2 = static_cast<uint32_t>(
          __cvta_generic_to_shared(smemB + stage * SB_SIZE + b_row2 * BK + b_sw2));
      LDMATRIX_X2(RB[2], RB[3], b_ptr2);

      MMA161616_BF16(RC[0], RC[1], RC[2], RC[3], RC[4], RC[5], RC[6], RC[7],
                     RA[0], RA[1], RA[2], RA[3], RB[0], RB[1], RB[2], RB[3],
                     RC[0], RC[1], RC[2], RC[3], RC[4], RC[5], RC[6], RC[7]);
    }
  };

  // Preload stage 0
  load_stage(0, 0);
  const int num_k_stages = K / BK;
  for (int ks = 1; ks < num_k_stages; ++ks) {
    const int cur_stage = (ks - 1) & 1;
    const int next_stage = ks & 1;
    CP_ASYNC_WAIT_GROUP(0);
    __syncthreads();
    load_stage(ks * BK, next_stage);
    compute_stage(cur_stage);
  }
  CP_ASYNC_WAIT_GROUP(0);
  __syncthreads();
  compute_stage((num_k_stages - 1) & 1);

  // Epilogue: store 16x16 accumulator tile per warp
  const int tile_m0 = global_m_base + warp_m_id * 16;
  const int tile_n0 = global_n_base + warp_n_id * 16;
  const int group = lane_id >> 2;
  const int tid4 = lane_id & 3;
  const int row0 = group;
  const int row1 = group + 8;
  const int col0 = 2 * tid4;
  const int col1 = 2 * tid4 + 1;
  const int col2 = 2 * tid4 + 8;
  const int col3 = 2 * tid4 + 9;

  float v0 = __uint_as_float(RC[0]);
  float v1 = __uint_as_float(RC[1]);
  float v2 = __uint_as_float(RC[2]);
  float v3 = __uint_as_float(RC[3]);
  float v4 = __uint_as_float(RC[4]);
  float v5 = __uint_as_float(RC[5]);
  float v6 = __uint_as_float(RC[6]);
  float v7 = __uint_as_float(RC[7]);

  if (bias) {
    const float b0 = (tile_n0 + col0 < N) ? __bfloat162float(bias[tile_n0 + col0]) : 0.0f;
    const float b1 = (tile_n0 + col1 < N) ? __bfloat162float(bias[tile_n0 + col1]) : 0.0f;
    const float b2 = (tile_n0 + col2 < N) ? __bfloat162float(bias[tile_n0 + col2]) : 0.0f;
    const float b3 = (tile_n0 + col3 < N) ? __bfloat162float(bias[tile_n0 + col3]) : 0.0f;
    v0 += b0; v2 += b0;
    v1 += b1; v3 += b1;
    v4 += b2; v6 += b2;
    v5 += b3; v7 += b3;
  }

  if (tile_m0 + row0 < M) {
    if (tile_n0 + col0 < N) C[static_cast<std::size_t>(tile_m0 + row0) * N + tile_n0 + col0] = __float2bfloat16_rn(v0);
    if (tile_n0 + col1 < N) C[static_cast<std::size_t>(tile_m0 + row0) * N + tile_n0 + col1] = __float2bfloat16_rn(v1);
    if (tile_n0 + col2 < N) C[static_cast<std::size_t>(tile_m0 + row0) * N + tile_n0 + col2] = __float2bfloat16_rn(v4);
    if (tile_n0 + col3 < N) C[static_cast<std::size_t>(tile_m0 + row0) * N + tile_n0 + col3] = __float2bfloat16_rn(v5);
  }
  if (tile_m0 + row1 < M) {
    if (tile_n0 + col0 < N) C[static_cast<std::size_t>(tile_m0 + row1) * N + tile_n0 + col0] = __float2bfloat16_rn(v2);
    if (tile_n0 + col1 < N) C[static_cast<std::size_t>(tile_m0 + row1) * N + tile_n0 + col1] = __float2bfloat16_rn(v3);
    if (tile_n0 + col2 < N) C[static_cast<std::size_t>(tile_m0 + row1) * N + tile_n0 + col2] = __float2bfloat16_rn(v6);
    if (tile_n0 + col3 < N) C[static_cast<std::size_t>(tile_m0 + row1) * N + tile_n0 + col3] = __float2bfloat16_rn(v7);
  }
}

// High-bandwidth vectorized BF16 AWQ GEMV for M=1 decode.
// 4 warps/block (128 threads -> 4 output rows/block) increases grid wave count
// on RTX 4070 (46 SMs) and keeps scales/zeros purely in registers (zero smem waste).
// Uses 64-bit uint2 qweight loads (16 INT4 weights/lane = 512/warp/iter) and
// 128-bit float4 shared-memory activation reads.
template <int WARPS_PER_BLOCK>
__global__ __launch_bounds__(WARPS_PER_BLOCK * 32, 4)
void matmul_awq_gemv_bf16_v2_kernel(
    const __nv_bfloat16* __restrict__ inp,
    const int32_t* __restrict__ qwt,
    const __nv_bfloat16* __restrict__ scl,
    const int32_t* __restrict__ zos,
    __nv_bfloat16* __restrict__ out,
    int K, int N, int group_size, int G_PADDED,
    const __nv_bfloat16* __restrict__ bias) {
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int n = blockIdx.x * WARPS_PER_BLOCK + warp_id;

  extern __shared__ __align__(16) __nv_bfloat16 sh_inp[];
  const int vec_k = K >> 3;
  const float4* inp_v = reinterpret_cast<const float4*>(inp);
  float4* sh_v = reinterpret_cast<float4*>(sh_inp);
  for (int i = tid; i < vec_k; i += WARPS_PER_BLOCK * 32) {
    sh_v[i] = inp_v[i];
  }
  __syncthreads();

  if (n >= N) return;

  const int G = K / group_size;
  const int K_PACKED = K >> 3;
  const int G_PACKED = (G + 7) >> 3;
  const int32_t* qwt_row = qwt + static_cast<std::size_t>(n) * K_PACKED;
  const __nv_bfloat16* scl_row = scl + static_cast<std::size_t>(n) * G_PADDED;
  const int32_t* zos_row = zos + static_cast<std::size_t>(n) * G_PACKED;

  float acc = 0.0f;

  // Fast path: K_PACKED % 64 == 0 (K % 512 == 0) and group_size % 16 == 0
  // -> 64-bit uint2 coalesced qweight loads (16 weights per lane per step).
  if ((K_PACKED & 63) == 0 && (group_size & 15) == 0 &&
      (reinterpret_cast<std::uintptr_t>(qwt_row) & 7U) == 0) {
    const uint2* qwt_u2 = reinterpret_cast<const uint2*>(qwt_row);
    const int k_u2_total = K_PACKED >> 1;
    for (int u2_idx = lane; u2_idx < k_u2_total; u2_idx += 32) {
      const uint2 qp = __ldg(&qwt_u2[u2_idx]);
      const int k0 = u2_idx << 4;
      const int g = k0 / group_size;
      const float s = __bfloat162float(__ldg(&scl_row[g]));
      const uint32_t zpack = static_cast<uint32_t>(__ldg(&zos_row[g >> 3]));
      const float z = static_cast<float>((zpack >> ((g & 7) << 2)) & 0xfU);
      const float neg_zs = -z * s;

      const float4 a0 = sh_v[u2_idx << 1];
      const float4 a1 = sh_v[(u2_idx << 1) + 1];
      const __nv_bfloat16* x0 = reinterpret_cast<const __nv_bfloat16*>(&a0);
      const __nv_bfloat16* x1 = reinterpret_cast<const __nv_bfloat16*>(&a1);

      uint32_t q0 = qp.x;
      uint32_t q1 = qp.y;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float w0 = static_cast<float>(q0 & 0xfU);
        acc = __fmaf_rn(__bfloat162float(x0[i]), __fmaf_rn(w0, s, neg_zs), acc);
        q0 >>= 4;
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float w1 = static_cast<float>(q1 & 0xfU);
        acc = __fmaf_rn(__bfloat162float(x1[i]), __fmaf_rn(w1, s, neg_zs), acc);
        q1 >>= 4;
      }
    }
  } else {
    // General path for any K % 8 == 0 and group_size % 8 == 0.
    for (int p_idx = lane; p_idx < K_PACKED; p_idx += 32) {
      uint32_t q0 = static_cast<uint32_t>(__ldg(&qwt_row[p_idx]));
      const int k0 = p_idx << 3;
      const int g = k0 / group_size;
      const float s = __bfloat162float(__ldg(&scl_row[g]));
      const uint32_t zpack = static_cast<uint32_t>(__ldg(&zos_row[g >> 3]));
      const float z = static_cast<float>((zpack >> ((g & 7) << 2)) & 0xfU);
      const float neg_zs = -z * s;

      const float4 a0 = sh_v[p_idx];
      const __nv_bfloat16* x0 = reinterpret_cast<const __nv_bfloat16*>(&a0);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float w0 = static_cast<float>(q0 & 0xfU);
        acc = __fmaf_rn(__bfloat162float(x0[i]), __fmaf_rn(w0, s, neg_zs), acc);
        q0 >>= 4;
      }
    }
  }

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    acc += __shfl_down_sync(0xffffffff, acc, offset);
  }
  if (lane == 0) {
    if (bias) acc += __bfloat162float(bias[n]);
    out[n] = __float2bfloat16_rn(acc);
  }
}

template <typename T, typename S, int BLOCK_N_GEMV>
__global__ void matmul_awq_gemv_kernel_M_1(
    const T* __restrict__ inp, const int32_t* __restrict__ qwt,
    const S* __restrict__ scl, const int32_t* __restrict__ zos,
    T* __restrict__ out, int K, int N, int group_size, int G_PADDED,
    const T* __restrict__ bias) {
  static_assert(BLOCK_N_GEMV % WARP_SIZE == 0, "BLOCK_N_GEMV must be a multiple of WARP_SIZE");
  const int G = K / group_size;
  const int K_PACKED = (K + PACK_FACTOR - 1) / PACK_FACTOR;
  const int G_PACKED = (G + PACK_FACTOR - 1) / PACK_FACTOR;
  const int warps_per_block = BLOCK_N_GEMV / WARP_SIZE;
  const int warp_id = threadIdx.x / WARP_SIZE;
  const int lane = threadIdx.x % WARP_SIZE;
  const int n = blockIdx.x * warps_per_block + warp_id;

  extern __shared__ char sh_mem_raw[];
  T* sh_inp = reinterpret_cast<T*>(sh_mem_raw);
  for (int k_idx = threadIdx.x; k_idx < K; k_idx += BLOCK_N_GEMV) {
    sh_inp[k_idx] = inp[k_idx];
  }
  __syncthreads();

  if (n >= N) return;

  float acc = 0.0f;
  for (int k = lane; k < K; k += WARP_SIZE) {
    const float iv = static_cast<float>(sh_inp[k]);
    const int g = k / group_size;
    const float scale_val = static_cast<float>(scl[static_cast<std::size_t>(n) * G_PADDED + g]);
    const uint32_t packed_z = static_cast<uint32_t>(zos[static_cast<std::size_t>(n) * G_PACKED + g / PACK_FACTOR]);
    const uint32_t z = (packed_z >> ((g % PACK_FACTOR) * BITS)) & 0xfU;
    const uint32_t packed_w = static_cast<uint32_t>(qwt[static_cast<std::size_t>(n) * K_PACKED + k / PACK_FACTOR]);
    const uint32_t w = (packed_w >> ((k % PACK_FACTOR) * BITS)) & 0xfU;
    acc = __fmaf_rn(iv, (static_cast<float>(w) - static_cast<float>(z)) * scale_val, acc);
  }

#pragma unroll
  for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
    acc += __shfl_down_sync(0xFFFFFFFF, acc, offset);
  }
  if (lane == 0) {
    if (bias) acc += static_cast<float>(bias[n]);
    out[n] = static_cast<T>(acc);
  }
}

}  // namespace cuda_OP

namespace op::cuda::detail {
namespace {

template <typename T>
__global__ void awq_scalar_kernel(const T* input, const int32_t* packed,
    const T* scales, const int32_t* zeros, const T* bias, T* output,
    int rows, int width, int features, int group_size, int padded_groups) {
  const std::size_t count = static_cast<std::size_t>(rows) * width;
  const std::size_t begin = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t step = static_cast<std::size_t>(blockDim.x) * gridDim.x;
  const int weight_stride = (features + 7) / 8;
  const int zero_stride = (features / group_size + 7) / 8;
  for (std::size_t index = begin; index < count; index += step) {
    const int row = index / width, column = index % width;
    float result = bias ? static_cast<float>(bias[column]) : 0.0f;
    for (int feature = 0; feature < features; ++feature) {
      const int group = feature / group_size;
      const uint32_t value = (static_cast<uint32_t>(packed[column * weight_stride + feature / 8]) >>
                                ((feature % 8) * 4)) & 15;
      const uint32_t zero = (static_cast<uint32_t>(zeros[column * zero_stride + group / 8]) >>
                               ((group % 8) * 4)) & 15;
      float weight = (static_cast<float>(value) - static_cast<float>(zero)) *
                      static_cast<float>(scales[column * padded_groups + group]);
      if (rows > 1) weight = static_cast<float>(static_cast<T>(weight));
      result = fmaf(static_cast<float>(input[row * features + feature]), weight, result);
    }
    output[index] = static_cast<T>(result);
  }
}
}  // namespace

template <typename T>
void launch_awq(const ExecutionContext& context, TensorView<const T, 2> input,
                 const AwqLinearWeight<T>& weight, TensorView<T, 2> output) {
  const int rows = input.shape[0], features = weight.input_features, width = weight.output_features;
  const std::size_t inp_smem = static_cast<std::size_t>(features) * sizeof(T);
  bool launched = false;
  if (rows == 1 && features % 8 == 0 && width % 8 == 0 &&
      reinterpret_cast<std::uintptr_t>(input.data) % 16 == 0 &&
      (!std::is_same_v<T, __nv_bfloat16> || weight.group_size % 8 == 0) &&
      inp_smem <= context.shared_memory_limit) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      constexpr int warps = 4;
      cuda_OP::matmul_awq_gemv_bf16_v2_kernel<warps>
          <<<(width + warps - 1) / warps, warps * 32, inp_smem, context.stream>>>(
              input.data, weight.qweight, weight.scales, weight.zeros, output.data,
              features, width, weight.group_size, weight.padded_groups, weight.bias);
    } else {
      cuda_OP::matmul_awq_gemv_kernel_M_1<T, T, 256>
          <<<(width + 7) / 8, 256, inp_smem, context.stream>>>(
              input.data, weight.qweight, weight.scales, weight.zeros, output.data,
              features, width, weight.group_size, weight.padded_groups, weight.bias);
    }
    launched = true;
  }
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    if (!launched && rows > 1 && features >= 32 && features % 32 == 0 &&
        reinterpret_cast<std::uintptr_t>(input.data) % 16 == 0) {
      constexpr int BM = 32, BN = 64;
      const dim3 grid((rows + BM - 1) / BM, (width + BN - 1) / BN);
      if (weight.group_size >= 8 && weight.group_size % 8 == 0) {
        cuda_OP::awq_gemm_bf16_mma_bk32_kernel<true><<<grid, 256, 0, context.stream>>>(
            input.data, weight.qweight, weight.scales, weight.zeros, output.data,
            rows, width, features, weight.group_size, weight.padded_groups, weight.bias);
      } else {
        cuda_OP::awq_gemm_bf16_mma_bk32_kernel<false><<<grid, 256, 0, context.stream>>>(
            input.data, weight.qweight, weight.scales, weight.zeros, output.data,
            rows, width, features, weight.group_size, weight.padded_groups, weight.bias);
      }
      launched = true;
    }
  }
  if (!launched) {
    const auto blocks = std::min<std::size_t>((output.numel() + 255) / 256,
                                              context.multiprocessors * 32);
    awq_scalar_kernel<T><<<blocks, 256, 0, context.stream>>>(input.data, weight.qweight,
        weight.scales, weight.zeros, weight.bias, output.data, rows, width, features,
        weight.group_size, weight.padded_groups);
  }
  const auto result = cudaGetLastError();
  if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

template void launch_awq<float>(const ExecutionContext&, TensorView<const float, 2>, const AwqLinearWeight<float>&, TensorView<float, 2>);
template void launch_awq<__nv_bfloat16>(const ExecutionContext&, TensorView<const __nv_bfloat16, 2>, const AwqLinearWeight<__nv_bfloat16>&, TensorView<__nv_bfloat16, 2>);

}  // namespace op::cuda::detail
