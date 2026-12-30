#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "speech/qwen_tts_engine.hpp"

namespace fs = std::filesystem;

namespace {

void require(bool cond, const char* msg) {
  if (!cond) throw std::runtime_error(msg);
}

uint16_t f32_to_bf16_bits(float f) {
  uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  const uint32_t lsb = (bits >> 16) & 1U;
  bits += 0x7FFFU + lsb;
  return static_cast<uint16_t>(bits >> 16);
}

struct TensorSpec {
  std::vector<size_t> shape;
  std::vector<uint16_t> data;
};

TensorSpec make_bf16(std::vector<size_t> shape, float scale, uint32_t seed) {
  size_t numel = 1;
  for (size_t d : shape) numel *= d;
  TensorSpec out{std::move(shape), std::vector<uint16_t>(numel)};
  for (size_t i = 0; i < numel; ++i) {
    const float v = std::sin(static_cast<float>((i + 1) * 17 + seed * 31) * 0.013f) * scale;
    out.data[i] = f32_to_bf16_bits(v);
  }
  return out;
}

TensorSpec make_ones(size_t n) {
  TensorSpec out{{n}, std::vector<uint16_t>(n, f32_to_bf16_bits(1.0f))};
  return out;
}

void write_safetensors(const fs::path& path, const std::map<std::string, TensorSpec>& tensors) {
  std::string header = "{";
  size_t offset = 0;
  bool first = true;
  for (const auto& [name, spec] : tensors) {
    if (!first) header += ",";
    first = false;
    const size_t nbytes = spec.data.size() * sizeof(uint16_t);
    header += "\"" + name + "\":{\"dtype\":\"BF16\",\"shape\":[";
    for (size_t i = 0; i < spec.shape.size(); ++i) {
      if (i) header += ",";
      header += std::to_string(spec.shape[i]);
    }
    header += "],\"data_offsets\":[" + std::to_string(offset) + "," +
              std::to_string(offset + nbytes) + "]}";
    offset += nbytes;
  }
  header += "}";
  const uint64_t hlen = header.size();
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
  out.write(header.data(), static_cast<std::streamsize>(header.size()));
  for (const auto& [_, spec] : tensors) {
    out.write(reinterpret_cast<const char*>(spec.data.data()),
              static_cast<std::streamsize>(spec.data.size() * sizeof(uint16_t)));
  }
}

void test_synthetic_tts_roundtrip_and_graph_parity() {
  // Miniature Qwen3-TTS with explicit head_dim != hidden/heads:
  // hidden=64, heads=2, kv_heads=1, head_dim=64 (q_dim=128 != hidden=64!), inter=128,
  // text_hidden=128, talker_layers=2, cp_layers=2, num_code_groups=4.
  const fs::path dir = fs::temp_directory_path() / "edge_infer_tts_unit_test";
  fs::remove_all(dir);
  fs::create_directories(dir);

  const std::string cfg_json = R"({
    "tts_bos_token_id": 10,
    "tts_eos_token_id": 11,
    "tts_pad_token_id": 12,
    "tts_model_type": "custom_voice",
    "tts_model_size": "0b6",
    "talker_config": {
      "text_vocab_size": 64,
      "text_hidden_size": 128,
      "vocab_size": 1088,
      "hidden_size": 64,
      "num_hidden_layers": 2,
      "num_attention_heads": 2,
      "num_key_value_heads": 1,
      "head_dim": 64,
      "intermediate_size": 128,
      "max_position_embeddings": 256,
      "rms_norm_eps": 1e-6,
      "rope_theta": 1000000.0,
      "rope_scaling": {"interleaved": true, "mrope_section": [12, 10, 10]},
      "num_code_groups": 4,
      "codec_pad_id": 80,
      "codec_bos_id": 81,
      "codec_eos_token_id": 82,
      "codec_think_id": 83,
      "codec_nothink_id": 84,
      "codec_think_bos_id": 85,
      "codec_think_eos_id": 86,
      "spk_id": {"vivian": 90},
      "spk_is_dialect": {"vivian": false},
      "codec_language_id": {"english": 70, "chinese": 71},
      "code_predictor_config": {
        "vocab_size": 64,
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 64,
        "intermediate_size": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0
      }
    }
  })";
  {
    std::ofstream f(dir / "config.json");
    f << cfg_json;
  }

  std::map<std::string, TensorSpec> w;
  uint32_t s = 1;
  w["talker.model.text_embedding.weight"] = make_bf16({64, 128}, 0.1f, s++);
  w["talker.text_projection.linear_fc1.weight"] = make_bf16({128, 128}, 0.05f, s++);
  w["talker.text_projection.linear_fc1.bias"] = make_bf16({128}, 0.01f, s++);
  w["talker.text_projection.linear_fc2.weight"] = make_bf16({64, 128}, 0.05f, s++);
  w["talker.text_projection.linear_fc2.bias"] = make_bf16({64}, 0.01f, s++);
  w["talker.model.codec_embedding.weight"] = make_bf16({1088, 64}, 0.1f, s++);
  w["talker.codec_head.weight"] = make_bf16({1088, 64}, 0.1f, s++);
  w["talker.model.norm.weight"] = make_ones(64);
  for (int i = 0; i < 2; ++i) {
    const std::string p = "talker.model.layers." + std::to_string(i) + ".";
    w[p + "input_layernorm.weight"] = make_ones(64);
    w[p + "post_attention_layernorm.weight"] = make_ones(64);
    w[p + "self_attn.q_norm.weight"] = make_ones(64);
    w[p + "self_attn.k_norm.weight"] = make_ones(64);
    w[p + "self_attn.q_proj.weight"] = make_bf16({128, 64}, 0.05f, s++);
    w[p + "self_attn.k_proj.weight"] = make_bf16({64, 64}, 0.05f, s++);
    w[p + "self_attn.v_proj.weight"] = make_bf16({64, 64}, 0.05f, s++);
    w[p + "self_attn.o_proj.weight"] = make_bf16({64, 128}, 0.05f, s++);
    w[p + "mlp.gate_proj.weight"] = make_bf16({128, 64}, 0.05f, s++);
    w[p + "mlp.up_proj.weight"] = make_bf16({128, 64}, 0.05f, s++);
    w[p + "mlp.down_proj.weight"] = make_bf16({64, 128}, 0.05f, s++);
  }

  w["talker.code_predictor.model.norm.weight"] = make_ones(64);
  for (int i = 0; i < 2; ++i) {
    const std::string p = "talker.code_predictor.model.layers." + std::to_string(i) + ".";
    w[p + "input_layernorm.weight"] = make_ones(64);
    w[p + "post_attention_layernorm.weight"] = make_ones(64);
    w[p + "self_attn.q_norm.weight"] = make_ones(64);
    w[p + "self_attn.k_norm.weight"] = make_ones(64);
    w[p + "self_attn.q_proj.weight"] = make_bf16({128, 64}, 0.05f, s++);
    w[p + "self_attn.k_proj.weight"] = make_bf16({64, 64}, 0.05f, s++);
    w[p + "self_attn.v_proj.weight"] = make_bf16({64, 64}, 0.05f, s++);
    w[p + "self_attn.o_proj.weight"] = make_bf16({64, 128}, 0.05f, s++);
    w[p + "mlp.gate_proj.weight"] = make_bf16({128, 64}, 0.05f, s++);
    w[p + "mlp.up_proj.weight"] = make_bf16({128, 64}, 0.05f, s++);
    w[p + "mlp.down_proj.weight"] = make_bf16({64, 128}, 0.05f, s++);
  }
  for (int g = 0; g < 3; ++g) {
    w["talker.code_predictor.model.codec_embedding." + std::to_string(g) + ".weight"] =
        make_bf16({64, 64}, 0.1f, s++);
    w["talker.code_predictor.lm_head." + std::to_string(g) + ".weight"] =
        make_bf16({64, 64}, 0.1f, s++);
  }

  write_safetensors(dir / "model.safetensors", w);

  auto model = edge_infer::speech::QwenTtsModel::from_pretrained(dir.string(), 256);
  require(model->supported_speakers().size() == 1 && model->supported_speakers()[0] == "vivian",
          "Expected speaker list to contain vivian");

  const std::vector<uint32_t> prompt = {1, 2, 3, 20, 21, 22, 4, 5, 6, 7, 8};  // 3 + 3 + 5
  edge_infer::speech::QwenTtsGenerateOptions opts;
  opts.speaker = "vivian";
  opts.language = "english";
  opts.non_streaming_mode = true;
  opts.max_new_tokens = 8;
  opts.min_new_tokens = 8;  // Prevent synthetic random weights from hitting EOS before 8 frames.
  opts.temperature = 0.0f;
  opts.top_k = 1;
  opts.subtalker_temperature = 0.0f;
  opts.subtalker_top_k = 1;
  opts.repetition_penalty = 1.05f;

  // Run greedy with eager vs CUDA Graph and assert exact frame-by-frame code parity!
  edge_infer::speech::QwenTtsSession s_eager(model, 128, false);
  edge_infer::speech::QwenTtsSession s_graph(model, 128, true);

  auto r_eager = s_eager.synthesize_custom_voice(prompt, opts);
  auto r_graph = s_graph.synthesize_custom_voice(prompt, opts);

  require(r_eager.num_frames == 8, "Expected 8 generated frames");
  require(r_eager.num_codebooks == 4, "Expected 4 codebooks");
  require(r_eager.codes == r_graph.codes, "CUDA Graph TTS codes must match eager bit-for-bit");

  // Verify suppression: every primary code c0 must be < 64 (vocab - 1024 = 64) or == eos (82)
  for (size_t f = 0; f < r_eager.num_frames; ++f) {
    const uint32_t c0 = r_eager.codes[f * 4];
    require(c0 < 64 || c0 == 82, "Suppressed primary codec token leaked into output");
    for (size_t g = 1; g < 4; ++g) {
      require(r_eager.codes[f * 4 + g] < 64, "Residual code out of cp_vocab range");
    }
  }

  // Verify streaming callback & early cancellation after 3 frames.
  size_t cb_count = 0;
  auto r_cancel = s_graph.synthesize_custom_voice(
      prompt, opts, [&](const uint32_t* codes, size_t idx) {
        require(idx == cb_count, "Callback frame index mismatch");
        for (size_t g = 0; g < 4; ++g) {
          require(codes[g] == r_eager.codes[idx * 4 + g], "Callback frame codes mismatch");
        }
        ++cb_count;
        return cb_count < 3;
      });
  require(cb_count == 3 && r_cancel.num_frames == 3, "Streaming callback cancellation failed");

  // Also test stochastic mode (non-greedy top_k=16, temp=0.9) runs cleanly & deterministically.
  opts.temperature = 0.9f;
  opts.top_k = 16;
  opts.subtalker_temperature = 0.9f;
  opts.subtalker_top_k = 16;
  opts.seed = 12345;
  auto r_stoch1 = s_graph.synthesize_custom_voice(prompt, opts);
  auto r_stoch2 = s_graph.synthesize_custom_voice(prompt, opts);
  require(r_stoch1.codes == r_stoch2.codes, "Stochastic TTS with same seed must be reproducible");

  fs::remove_all(dir);
}

}  // namespace

int main() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
    std::cout << "Skipping qwen_tts_engine_test: no CUDA device\n";
    return 77;
  }
  test_synthetic_tts_roundtrip_and_graph_parity();
  std::cout << "qwen_tts_engine_test passed.\n";
  return 0;
}
