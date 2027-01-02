#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace edge_infer::checkpoint {

enum class DecoderKeyKind { Dense, Norm, Bias, Packed, Scale, Zero };

struct MappedDecoderKey {
  std::string name;
  DecoderKeyKind kind;
  bool transpose = false;
};

inline MappedDecoderKey map_decoder_projection(const std::string& source,
                                               const std::string& name,
                                               const std::string& bias_name,
                                               const std::string& suffix) {
  if (suffix == "weight") return {name, DecoderKeyKind::Dense, true};
  if (suffix == "bias") return {bias_name, DecoderKeyKind::Bias, false};
  if (suffix == "qweight") return {name, DecoderKeyKind::Packed, false};
  if (suffix == "scales") return {name, DecoderKeyKind::Scale, false};
  if (suffix == "qzeros") return {name, DecoderKeyKind::Zero, false};
  throw std::invalid_argument("Unsupported decoder weight key: " + source);
}

// Map Hugging Face Llama/Qwen/Qwen3 safetensors weight names to native runtime keys.
// Shared single source of truth between native C++ mmap loading and Python bindings.
inline MappedDecoderKey parse_decoder_key(const std::string& source, bool qk_norm,
                                          size_t n_layers = 0) {
  if (source == "model.embed_tokens.weight") {
    return {"token_embeddings.weight", DecoderKeyKind::Dense, false};
  }
  if (source == "model.norm.weight") {
    return {"rms_out_w", DecoderKeyKind::Norm, false};
  }
  for (const char* head_prefix : {"lm_head.", "model.lm_head."}) {
    const std::string prefix(head_prefix);
    if (source.compare(0, prefix.size(), prefix) == 0) {
      return map_decoder_projection(source, "lm_head", "lm_head.bias",
                                    source.substr(prefix.size()));
    }
  }
  const std::string prefix = "model.layers.";
  if (source.compare(0, prefix.size(), prefix) != 0) {
    throw std::invalid_argument("Unsupported decoder weight key: " + source);
  }
  const auto end = source.find('.', prefix.size());
  const auto index = source.substr(prefix.size(), end - prefix.size());
  if (end == std::string::npos || index.empty() ||
      index.find_first_not_of("0123456789") != std::string::npos ||
      (index.size() > 1 && index.front() == '0')) {
    throw std::invalid_argument("Malformed decoder layer index: " + source);
  }
  size_t layer = 0;
  for (const char digit : index) {
    const size_t value = static_cast<size_t>(digit - '0');
    if (layer > (static_cast<size_t>(std::numeric_limits<int>::max()) - value) / 10) {
      throw std::invalid_argument("Decoder layer index exceeds the supported range: " + source);
    }
    layer = layer * 10 + value;
  }
  if (n_layers && layer >= n_layers) {
    throw std::invalid_argument("Decoder weight layer exceeds configuration: " + source);
  }
  const auto suffix = source.substr(end + 1);
  const auto number = std::to_string(layer);
  if (suffix == "input_layernorm.weight") return {"rms_att_w" + number, DecoderKeyKind::Norm, false};
  if (suffix == "post_attention_layernorm.weight") {
    return {"rms_ffn_w" + number, DecoderKeyKind::Norm, false};
  }
  if (qk_norm && suffix == "self_attn.q_norm.weight") {
    return {"q_norm" + number, DecoderKeyKind::Norm, false};
  }
  if (qk_norm && suffix == "self_attn.k_norm.weight") {
    return {"k_norm" + number, DecoderKeyKind::Norm, false};
  }
  const auto extension = suffix.rfind('.');
  if (extension != std::string::npos) {
    const auto base = suffix.substr(0, extension);
    const auto format = suffix.substr(extension + 1);
    const std::pair<const char*, const char*> projections[] = {
        {"self_attn.q_proj", "wq"},  {"self_attn.k_proj", "wk"},
        {"self_attn.v_proj", "wv"},  {"self_attn.o_proj", "wo"},
        {"mlp.gate_proj", "w_gate"}, {"mlp.up_proj", "w_up"},
        {"mlp.down_proj", "w_down"},
    };
    for (const auto& item : projections) {
      if (base == item.first) {
        return map_decoder_projection(source, std::string(item.second) + number,
                                      "layers." + number + "." + base + ".bias", format);
      }
    }
  }
  throw std::invalid_argument("Unsupported decoder weight key: " + source);
}

}  // namespace edge_infer::checkpoint
