#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "operators/cuda/conditioning.hpp"
#include "operators/cuda/direct.hpp"
#include "operators/cuda/execution.hpp"

namespace {

void require(bool cond, const char* msg) {
  if (!cond) throw std::runtime_error(msg);
}

void cuda_ok(cudaError_t err) {
  if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}

uint16_t bf16_bits(__nv_bfloat16 v) {
  uint16_t out = 0;
  std::memcpy(&out, &v, sizeof(out));
  return out;
}

float bf16_round(float v) {
  return __bfloat162float(__float2bfloat16_rn(v));
}

void test_mrope_interleaved_and_equivalence() {
  constexpr std::size_t rows = 5;
  constexpr std::size_t heads = 4;
  constexpr std::size_t head_dim = 128;
  constexpr std::size_t max_pos = 64;
  constexpr float theta = 1000000.0f;
  const std::array<int, 3> sections = {24, 20, 20};

  // Precompute [sin, cos] cache matching Qwen3Model::initialize_rope.
  std::vector<float> h_cache(max_pos * head_dim);
  for (std::size_t pos = 0; pos < max_pos; ++pos) {
    for (std::size_t i = 0; i < head_dim / 2; ++i) {
      const float freq =
          1.0f / std::pow(theta, 2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
      const float angle = static_cast<float>(pos) * freq;
      h_cache[pos * head_dim + 2 * i] = std::sin(angle);
      h_cache[pos * head_dim + 2 * i + 1] = std::cos(angle);
    }
  }

  std::vector<__nv_bfloat16> h_in(rows * heads * head_dim);
  for (std::size_t i = 0; i < h_in.size(); ++i) {
    const float v = std::sin(static_cast<float>(i) * 0.137f) * 1.75f;
    h_in[i] = __float2bfloat16_rn(v);
  }

  // Distinct 3-axis positions [3, rows]
  std::vector<uint32_t> h_pos_distinct = {
      0, 3, 7, 11, 19,   // axis 0 (temporal)
      2, 5, 9, 14, 23,   // axis 1 (height)
      4, 8, 12, 17, 29,  // axis 2 (width)
  };

  // Identical 3-axis positions [3, rows] starting at offset=7
  constexpr std::size_t eq_offset = 7;
  std::vector<uint32_t> h_pos_same(3 * rows);
  for (int a = 0; a < 3; ++a) {
    for (std::size_t r = 0; r < rows; ++r) {
      h_pos_same[a * rows + r] = static_cast<uint32_t>(eq_offset + r);
    }
  }

  cublasHandle_t handle = nullptr;
  cublasCreate(&handle);
  cudaStream_t stream = nullptr;
  cuda_ok(cudaStreamCreate(&stream));
  auto ctx = op::cuda::prepare_execution_context(handle, stream);

  float* d_cache = nullptr;
  __nv_bfloat16* d_mrope = nullptr;
  __nv_bfloat16* d_rope = nullptr;
  uint32_t* d_pos = nullptr;
  cuda_ok(cudaMalloc(&d_cache, h_cache.size() * sizeof(float)));
  cuda_ok(cudaMalloc(&d_mrope, h_in.size() * sizeof(__nv_bfloat16)));
  cuda_ok(cudaMalloc(&d_rope, h_in.size() * sizeof(__nv_bfloat16)));
  cuda_ok(cudaMalloc(&d_pos, h_pos_distinct.size() * sizeof(uint32_t)));
  cuda_ok(cudaMemcpy(d_cache, h_cache.data(), h_cache.size() * sizeof(float),
                     cudaMemcpyHostToDevice));

  // 1. Distinct 3-axis Interleaved MRoPE vs independent reference.
  cuda_ok(cudaMemcpy(d_mrope, h_in.data(), h_in.size() * sizeof(__nv_bfloat16),
                     cudaMemcpyHostToDevice));
  cuda_ok(cudaMemcpy(d_pos, h_pos_distinct.data(), h_pos_distinct.size() * sizeof(uint32_t),
                     cudaMemcpyHostToDevice));
  TensorView<__nv_bfloat16, 3> v_mrope{d_mrope, {rows, heads, head_dim},
                                       {heads * head_dim, head_dim, 1}};
  TensorView<const float, 2> v_cache{d_cache, {max_pos, head_dim}, {head_dim, 1}};
  TensorView<const uint32_t, 2> v_pos{d_pos, {3, rows}, {rows, 1}};
  op::cuda::mrope_precomputed<__nv_bfloat16>(ctx, v_mrope, v_cache, v_pos, sections, true);
  std::vector<__nv_bfloat16> h_out(h_in.size());
  cuda_ok(cudaMemcpyAsync(h_out.data(), d_mrope, h_out.size() * sizeof(__nv_bfloat16),
                          cudaMemcpyDeviceToHost, stream));
  cuda_ok(cudaStreamSynchronize(stream));

  constexpr std::size_t half = head_dim / 2;
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t h = 0; h < heads; ++h) {
      for (std::size_t p = 0; p < half; ++p) {
        int axis = 0;
        if (static_cast<int>(p) < sections[1] * 3 && (p % 3) == 1) axis = 1;
        else if (static_cast<int>(p) < sections[2] * 3 && (p % 3) == 2) axis = 2;
        const std::size_t pos = h_pos_distinct[axis * rows + r];
        const float s = bf16_round(h_cache[pos * head_dim + 2 * p]);
        const float c = bf16_round(h_cache[pos * head_dim + 2 * p + 1]);
        const std::size_t base = (r * heads + h) * head_dim;
        const float x = __bfloat162float(h_in[base + p]);
        const float y = __bfloat162float(h_in[base + p + half]);
        const __nv_bfloat16 ref_x = __float2bfloat16_rn(bf16_round(x * c) - bf16_round(y * s));
        const __nv_bfloat16 ref_y = __float2bfloat16_rn(bf16_round(x * s) + bf16_round(y * c));
        require(bf16_bits(h_out[base + p]) == bf16_bits(ref_x),
                "Interleaved MRoPE BF16 lower-half mismatch");
        require(bf16_bits(h_out[base + p + half]) == bf16_bits(ref_y),
                "Interleaved MRoPE BF16 upper-half mismatch");
      }
    }
  }

  // 2. Identical-axis (p, p, p) MRoPE == plain rope_precomputed bit-for-bit!
  cuda_ok(cudaMemcpy(d_mrope, h_in.data(), h_in.size() * sizeof(__nv_bfloat16),
                     cudaMemcpyHostToDevice));
  cuda_ok(cudaMemcpy(d_rope, h_in.data(), h_in.size() * sizeof(__nv_bfloat16),
                     cudaMemcpyHostToDevice));
  cuda_ok(cudaMemcpy(d_pos, h_pos_same.data(), h_pos_same.size() * sizeof(uint32_t),
                     cudaMemcpyHostToDevice));
  TensorView<__nv_bfloat16, 3> v_rope{d_rope, {rows, heads, head_dim},
                                      {heads * head_dim, head_dim, 1}};
  op::cuda::mrope_precomputed<__nv_bfloat16>(ctx, v_mrope, v_cache, v_pos, sections, true);
  op::cuda::rope_precomputed<__nv_bfloat16>(ctx, v_rope, v_cache, eq_offset);
  std::vector<__nv_bfloat16> h_out_m(h_in.size()), h_out_r(h_in.size());
  cuda_ok(cudaMemcpyAsync(h_out_m.data(), d_mrope, h_in.size() * sizeof(__nv_bfloat16),
                          cudaMemcpyDeviceToHost, stream));
  cuda_ok(cudaMemcpyAsync(h_out_r.data(), d_rope, h_in.size() * sizeof(__nv_bfloat16),
                          cudaMemcpyDeviceToHost, stream));
  cuda_ok(cudaStreamSynchronize(stream));
  for (std::size_t i = 0; i < h_in.size(); ++i) {
    require(bf16_bits(h_out_m[i]) == bf16_bits(h_out_r[i]),
            "Identical-axis MRoPE must match plain RoPE bit-for-bit");
  }

  cudaFree(d_pos);
  cudaFree(d_rope);
  cudaFree(d_mrope);
  cudaFree(d_cache);
  cudaStreamDestroy(stream);
  cublasDestroy(handle);
}

void test_logits_policy() {
  constexpr std::size_t vocab = 3072;
  constexpr uint32_t eos = 2150;
  constexpr float penalty = 1.25f;
  std::vector<__nv_bfloat16> h_logits(vocab);
  for (std::size_t i = 0; i < vocab; ++i) {
    const float v = (i % 2 == 0) ? (1.0f + 0.001f * i) : (-2.0f - 0.001f * i);
    h_logits[i] = __float2bfloat16_rn(v);
  }
  // Token 10 appears 3 times -> must only be penalized ONCE.
  // Token 11 is negative -> must be multiplied by penalty ONCE.
  std::vector<uint32_t> h_hist = {10, 11, 10, 10, 42};

  cublasHandle_t handle = nullptr;
  cublasCreate(&handle);
  cudaStream_t stream = nullptr;
  cuda_ok(cudaStreamCreate(&stream));
  auto ctx = op::cuda::prepare_execution_context(handle, stream);

  __nv_bfloat16* d_logits = nullptr;
  uint32_t* d_hist = nullptr;
  cuda_ok(cudaMalloc(&d_logits, vocab * sizeof(__nv_bfloat16)));
  cuda_ok(cudaMalloc(&d_hist, h_hist.size() * sizeof(uint32_t)));
  cuda_ok(cudaMemcpy(d_logits, h_logits.data(), vocab * sizeof(__nv_bfloat16),
                     cudaMemcpyHostToDevice));
  cuda_ok(cudaMemcpy(d_hist, h_hist.data(), h_hist.size() * sizeof(uint32_t),
                     cudaMemcpyHostToDevice));

  op::cuda::apply_logits_policy<__nv_bfloat16>(
      ctx, TensorView<__nv_bfloat16, 1>{d_logits, {vocab}, {1}}, 2048, 3072, eos, false,
      d_hist, h_hist.size(), penalty);
  std::vector<__nv_bfloat16> out(vocab);
  cuda_ok(cudaMemcpyAsync(out.data(), d_logits, vocab * sizeof(__nv_bfloat16),
                          cudaMemcpyDeviceToHost, stream));
  cuda_ok(cudaStreamSynchronize(stream));

  // Verify suppression range [2048, 3072) \ {2150}
  for (std::size_t i = 2048; i < vocab; ++i) {
    const float v = __bfloat162float(out[i]);
    if (i == eos) {
      require(bf16_bits(out[i]) == bf16_bits(h_logits[i]), "EOS must remain unsuppressed");
    } else {
      require(std::isinf(v) && v < 0.0f, "Suppressed token must be -inf");
    }
  }
  // Verify repetition penalty applied exactly once
  const float expected_pos = __bfloat162float(h_logits[10]) / penalty;
  const float expected_neg = __bfloat162float(h_logits[11]) * penalty;
  require(bf16_bits(out[10]) == bf16_bits(__float2bfloat16_rn(expected_pos)),
          "Positive history token repetition penalty mismatch");
  require(bf16_bits(out[11]) == bf16_bits(__float2bfloat16_rn(expected_neg)),
          "Negative history token repetition penalty mismatch");
  require(bf16_bits(out[12]) == bf16_bits(h_logits[12]),
          "Non-history token must be untouched");

  // Also test suppress_keep_token = true (min_new_tokens guard)
  op::cuda::apply_logits_policy<__nv_bfloat16>(
      ctx, TensorView<__nv_bfloat16, 1>{d_logits, {vocab}, {1}}, 2048, 3072, eos, true,
      nullptr, 0, 1.0f);
  cuda_ok(cudaMemcpyAsync(out.data(), d_logits, vocab * sizeof(__nv_bfloat16),
                          cudaMemcpyDeviceToHost, stream));
  cuda_ok(cudaStreamSynchronize(stream));
  require(std::isinf(__bfloat162float(out[eos])) && __bfloat162float(out[eos]) < 0.0f,
          "EOS must be suppressed when suppress_keep_token is true");

  cudaFree(d_hist);
  cudaFree(d_logits);
  cudaStreamDestroy(stream);
  cublasDestroy(handle);
}

void test_compose_tts_frame_device_parity() {
  constexpr std::size_t codebooks = 16;
  constexpr std::size_t vocab = 32;
  constexpr std::size_t hidden = 1024;

  cublasHandle_t handle = nullptr;
  cublasCreate(&handle);
  cudaStream_t stream = nullptr;
  cuda_ok(cudaStreamCreate(&stream));
  auto ctx = op::cuda::prepare_execution_context(handle, stream);

  std::vector<__nv_bfloat16*> d_tables(codebooks);
  std::vector<op::cuda::EmbeddingTable<__nv_bfloat16>> host_tables(codebooks);
  for (std::size_t g = 0; g < codebooks; ++g) {
    std::vector<__nv_bfloat16> tbl(vocab * hidden);
    for (std::size_t i = 0; i < tbl.size(); ++i) {
      tbl[i] = __float2bfloat16_rn(std::sin(static_cast<float>((g + 1) * 31 + i) * 0.017f));
    }
    cuda_ok(cudaMalloc(&d_tables[g], tbl.size() * sizeof(__nv_bfloat16)));
    cuda_ok(cudaMemcpy(d_tables[g], tbl.data(), tbl.size() * sizeof(__nv_bfloat16),
                       cudaMemcpyHostToDevice));
    host_tables[g] = {{d_tables[g], tbl.size()}, vocab};
  }
  std::vector<uint32_t> h_codes(codebooks);
  for (std::size_t g = 0; g < codebooks; ++g) h_codes[g] = static_cast<uint32_t>((g * 7 + 3) % vocab);

  std::vector<__nv_bfloat16> h_text(hidden);
  for (std::size_t i = 0; i < hidden; ++i) {
    h_text[i] = __float2bfloat16_rn(std::cos(static_cast<float>(i) * 0.031f) * 0.5f);
  }

  const __nv_bfloat16** d_table_ptrs = nullptr;
  uint32_t* d_codes = nullptr;
  __nv_bfloat16 *d_text = nullptr, *d_out_dev = nullptr, *d_out_ref = nullptr;
  float* d_accum = nullptr;
  cuda_ok(cudaMalloc(&d_table_ptrs, codebooks * sizeof(const __nv_bfloat16*)));
  cuda_ok(cudaMalloc(&d_codes, codebooks * sizeof(uint32_t)));
  cuda_ok(cudaMalloc(&d_text, hidden * sizeof(__nv_bfloat16)));
  cuda_ok(cudaMalloc(&d_out_dev, hidden * sizeof(__nv_bfloat16)));
  cuda_ok(cudaMalloc(&d_out_ref, hidden * sizeof(__nv_bfloat16)));
  cuda_ok(cudaMalloc(&d_accum, hidden * sizeof(float)));

  std::vector<const __nv_bfloat16*> c_ptrs(d_tables.begin(), d_tables.end());
  cuda_ok(cudaMemcpy(d_table_ptrs, c_ptrs.data(), codebooks * sizeof(const __nv_bfloat16*),
                     cudaMemcpyHostToDevice));
  cuda_ok(cudaMemcpy(d_codes, h_codes.data(), codebooks * sizeof(uint32_t),
                     cudaMemcpyHostToDevice));
  cuda_ok(cudaMemcpy(d_text, h_text.data(), hidden * sizeof(__nv_bfloat16),
                     cudaMemcpyHostToDevice));

  op::cuda::compose_tts_frame_device<__nv_bfloat16>(ctx, d_table_ptrs, d_codes, codebooks,
                                                    d_text, d_out_dev, hidden);
  op::cuda::sum_embeddings<__nv_bfloat16>(
      {host_tables.data(), codebooks}, {h_codes.data(), codebooks},
      {d_out_ref, hidden}, {d_accum, hidden}, 1, hidden, stream);
  op::cuda::add<__nv_bfloat16>({d_out_ref, hidden}, {d_text, hidden}, {d_out_ref, hidden}, stream);

  std::vector<__nv_bfloat16> o_dev(hidden), o_ref(hidden);
  cuda_ok(cudaMemcpyAsync(o_dev.data(), d_out_dev, hidden * sizeof(__nv_bfloat16),
                          cudaMemcpyDeviceToHost, stream));
  cuda_ok(cudaMemcpyAsync(o_ref.data(), d_out_ref, hidden * sizeof(__nv_bfloat16),
                          cudaMemcpyDeviceToHost, stream));
  cuda_ok(cudaStreamSynchronize(stream));
  for (std::size_t i = 0; i < hidden; ++i) {
    require(bf16_bits(o_dev[i]) == bf16_bits(o_ref[i]),
            "compose_tts_frame_device must match sum_embeddings+add bit-for-bit");
  }

  for (auto* p : d_tables) cudaFree(p);
  cudaFree(d_accum);
  cudaFree(d_out_ref);
  cudaFree(d_out_dev);
  cudaFree(d_text);
  cudaFree(d_codes);
  cudaFree(d_table_ptrs);
  cudaStreamDestroy(stream);
  cublasDestroy(handle);
}

}  // namespace

int main() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
    std::cout << "Skipping MRoPE CUDA tests: no CUDA device\n";
    return 77;
  }
  test_mrope_interleaved_and_equivalence();
  test_logits_policy();
  test_compose_tts_frame_device_parity();
  std::cout << "operators_cuda_mrope_test passed.\n";
  return 0;
}
