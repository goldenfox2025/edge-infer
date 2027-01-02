#include "operators/cuda/execution.hpp"
#include "cuda/execution_common.cuh"

#include <cub/cub.cuh>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace op::cuda {
namespace {

using internal::check_cuda;
using internal::checked_int;
using internal::require_dense_view;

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

constexpr int kFastTopKMax = 64;
constexpr int kFastTopKBlocks = 64;

template <typename T>
__global__ void topk_stage1_kernel(const T* __restrict__ logits, int vocabulary,
                                   float temperature, int top_k,
                                   float* __restrict__ cand_vals,
                                   int* __restrict__ cand_idxs) {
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

  if (s_write_pos < static_cast<unsigned int>(top_k)) {
    const unsigned int pval = s_prefix_val;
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
      *token = 0U;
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

template <typename T>
__global__ void apply_logits_policy_kernel(T* logits, int vocab,
                                           uint32_t suppress_begin, uint32_t suppress_end,
                                           uint32_t keep_token_id, bool suppress_keep_token,
                                           const uint32_t* history, int history_len,
                                           float repetition_penalty) {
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

}  // namespace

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
  require_dense_view(logits);
  require_dense_view(tokens);
  require_dense_view(workspace);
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
    const int argmax_blocks = std::min<int>(128, std::max<int>(1, (vocabulary + 2047) / 2048));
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
void token_probability(const ExecutionContext& context, TensorView<const T, 2> logits,
                        std::size_t row, uint32_t token, float* probability) {
  require_dense_view(logits);
  if (row >= logits.shape[0] || token >= logits.shape[1] || !probability)
    throw std::invalid_argument("Direct token probability index or output is invalid");
  probability_kernel<T><<<1, 1, 0, context.stream>>>(logits.data + row * logits.stride[0],
      checked_int(logits.shape[1]), token, probability);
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

#define INSTANTIATE_SAMPLING(T) \
  template void sample<T>(const ExecutionContext&, TensorView<const T, 2>, TensorView<uint32_t, 1>, TensorView<float, 1>, TensorView<unsigned char, 1>, const SamplingPlan&, float, float, std::size_t, curandState*); \
  template void token_probability<T>(const ExecutionContext&, TensorView<const T, 2>, std::size_t, uint32_t, float*); \
  template void apply_logits_policy<T>(const ExecutionContext&, TensorView<T, 1>, uint32_t, uint32_t, uint32_t, bool, const uint32_t*, std::size_t, float);

INSTANTIATE_SAMPLING(float)
INSTANTIATE_SAMPLING(__nv_bfloat16)
#undef INSTANTIATE_SAMPLING

}  // namespace op::cuda
