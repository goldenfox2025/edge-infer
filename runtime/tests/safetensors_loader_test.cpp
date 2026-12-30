#include "checkpoint/safetensors_loader.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "inference.hpp"
#include "qwen3.hpp"

namespace {

namespace fs = std::filesystem;

void require(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error(msg);
}

struct TensorSpec {
  std::string name;
  std::string dtype;
  std::vector<size_t> shape;
  std::vector<unsigned char> bytes;
};

void write_safetensors(const fs::path& path, const std::vector<TensorSpec>& specs) {
  std::ostringstream hdr;
  hdr << "{";
  size_t cursor = 0;
  for (size_t i = 0; i < specs.size(); ++i) {
    const auto& s = specs[i];
    if (i) hdr << ",";
    hdr << "\"" << s.name << "\":{\"dtype\":\"" << s.dtype << "\",\"shape\":[";
    for (size_t j = 0; j < s.shape.size(); ++j) {
      if (j) hdr << ",";
      hdr << s.shape[j];
    }
    hdr << "],\"data_offsets\":[" << cursor << "," << (cursor + s.bytes.size()) << "]}";
    cursor += s.bytes.size();
  }
  hdr << "}";
  const std::string header = hdr.str();
  const uint64_t len = header.size();
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(&len), sizeof(len));
  out.write(header.data(), static_cast<std::streamsize>(header.size()));
  for (const auto& s : specs) {
    out.write(reinterpret_cast<const char*>(s.bytes.data()),
              static_cast<std::streamsize>(s.bytes.size()));
  }
}

std::vector<unsigned char> bf16_bytes(size_t count, float value) {
  std::vector<__nv_bfloat16> vals(count, __float2bfloat16(value));
  std::vector<unsigned char> raw(count * sizeof(__nv_bfloat16));
  std::memcpy(raw.data(), vals.data(), raw.size());
  return raw;
}

void write_text(const fs::path& path, const std::string& text) {
  std::ofstream out(path, std::ios::binary);
  out << text;
}

void test_tied_bf16_checkpoint_and_security() {
  const fs::path dir = fs::temp_directory_path() / "edge_infer_safetensors_loader_test";
  fs::remove_all(dir);
  fs::create_directories(dir);

  constexpr size_t V = 64, H = 128, I = 256, D = 128;
  write_text(dir / "config.json", R"({
    "vocab_size": 64, "hidden_size": 128, "num_hidden_layers": 1,
    "num_attention_heads": 1, "num_key_value_heads": 1, "head_dim": 128,
    "intermediate_size": 256, "max_position_embeddings": 32,
    "bos_token_id": 1, "eos_token_id": 2, "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0, "tie_word_embeddings": true, "hidden_act": "silu"
  })");

  // Make embedding row 5 dominate so greedy output is deterministic and finite.
  std::vector<__nv_bfloat16> emb(V * H, __float2bfloat16(0.01f));
  for (size_t c = 0; c < H; ++c) emb[5 * H + c] = __float2bfloat16(0.5f);
  std::vector<unsigned char> emb_raw(emb.size() * sizeof(__nv_bfloat16));
  std::memcpy(emb_raw.data(), emb.data(), emb_raw.size());

  std::vector<TensorSpec> specs{
      {"model.embed_tokens.weight", "BF16", {V, H}, emb_raw},
      {"model.norm.weight", "BF16", {H}, bf16_bytes(H, 1.0f)},
      {"model.layers.0.input_layernorm.weight", "BF16", {H}, bf16_bytes(H, 1.0f)},
      {"model.layers.0.post_attention_layernorm.weight", "BF16", {H}, bf16_bytes(H, 1.0f)},
      {"model.layers.0.self_attn.q_norm.weight", "BF16", {D}, bf16_bytes(D, 1.0f)},
      {"model.layers.0.self_attn.k_norm.weight", "BF16", {D}, bf16_bytes(D, 1.0f)},
      {"model.layers.0.self_attn.q_proj.weight", "BF16", {D, H}, bf16_bytes(D * H, 0.0f)},
      {"model.layers.0.self_attn.k_proj.weight", "BF16", {D, H}, bf16_bytes(D * H, 0.0f)},
      {"model.layers.0.self_attn.v_proj.weight", "BF16", {D, H}, bf16_bytes(D * H, 0.0f)},
      {"model.layers.0.self_attn.o_proj.weight", "BF16", {H, D}, bf16_bytes(H * D, 0.0f)},
      {"model.layers.0.mlp.gate_proj.weight", "BF16", {I, H}, bf16_bytes(I * H, 0.0f)},
      {"model.layers.0.mlp.up_proj.weight", "BF16", {I, H}, bf16_bytes(I * H, 0.0f)},
      {"model.layers.0.mlp.down_proj.weight", "BF16", {H, I}, bf16_bytes(H * I, 0.0f)},
  };
  write_safetensors(dir / "model.safetensors", specs);

  auto model = edge_infer::checkpoint::load_text_model(dir.string(), "qwen3_bf16", Device::CUDA);
  auto* session = dynamic_cast<Qwen3Session<__nv_bfloat16>*>(model.get());
  require(session != nullptr, "Expected Qwen3Session from native loader");
  require(session->tied_output_weight(), "Tied lm_head must share embedding VRAM allocation");

  InferenceEngine<__nv_bfloat16> engine(model, Device::CUDA, 16);
  std::vector<uint32_t> generated;
  engine.generate_with_callback({1, 3, 4}, 7, 0.0f, 1.0f, 1,
                                [&](uint32_t tok) { generated.push_back(tok); });
  require(generated == std::vector<uint32_t>({5, 5, 5, 5}),
          "Native safetensors model produced unexpected greedy tokens");

  // Untied config without lm_head must reject.
  write_text(dir / "config.json", R"({
    "vocab_size": 64, "hidden_size": 128, "num_hidden_layers": 1,
    "num_attention_heads": 1, "num_key_value_heads": 1, "head_dim": 128,
    "intermediate_size": 256, "max_position_embeddings": 32,
    "bos_token_id": 1, "eos_token_id": 2, "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0, "tie_word_embeddings": false
  })");
  bool rejected_untied = false;
  try {
    (void)edge_infer::checkpoint::load_text_model(dir.string(), "qwen3_bf16", Device::CUDA);
  } catch (const std::invalid_argument&) {
    rejected_untied = true;
  }
  require(rejected_untied, "Untied checkpoint without lm_head must be rejected");

  // Index path traversal must reject.
  write_text(dir / "model.safetensors.index.json",
             R"({"weight_map":{"model.embed_tokens.weight":"../escape.safetensors"}})");
  bool rejected_escape = false;
  try {
    edge_infer::checkpoint::SafetensorsArchive bad(dir.string());
  } catch (const std::invalid_argument&) {
    rejected_escape = true;
  }
  require(rejected_escape, "Shard path traversal must be rejected");

  fs::remove_all(dir);
}

}  // namespace

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) {
    std::cout << "safetensors_loader_test skipped: no CUDA device\n";
    return 77;
  }
  try {
    test_tied_bf16_checkpoint_and_security();
    std::cout << "safetensors_loader_test passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "safetensors_loader_test failed: " << e.what() << "\n";
    return 1;
  }
}
