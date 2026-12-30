#include "checkpoint/safetensors_loader.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

#include "device_manager.hpp"

namespace edge_infer::checkpoint {
namespace {

namespace fs = std::filesystem;

constexpr size_t kMaxHeaderBytes = 64ULL * 1024ULL * 1024ULL;

struct MappedFile {
  void* ptr = nullptr;
  size_t size = 0;
  ~MappedFile() {
    if (ptr && ptr != MAP_FAILED && size > 0) {
      munmap(ptr, size);
    }
  }
};

std::shared_ptr<const MappedFile> mmap_readonly(const std::string& path) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    throw std::runtime_error("Cannot open safetensors file: " + path);
  }
  struct stat st{};
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    ::close(fd);
    throw std::runtime_error("Safetensors path is not a regular file: " + path);
  }
  const size_t file_size = static_cast<size_t>(st.st_size);
  if (file_size < 8) {
    ::close(fd);
    throw std::invalid_argument("Truncated safetensors file: " + path);
  }
  void* mapped = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (mapped == MAP_FAILED) {
    throw std::runtime_error("mmap failed for safetensors file: " + path);
  }
  ::madvise(mapped, file_size, MADV_SEQUENTIAL);
  auto handle = std::make_shared<MappedFile>();
  handle->ptr = mapped;
  handle->size = file_size;
  return handle;
}

size_t dtype_element_bytes(const std::string& dtype) {
  if (dtype == "BOOL" || dtype == "U8" || dtype == "I8" || dtype == "F8_E4M3" || dtype == "F8_E5M2")
    return 1;
  if (dtype == "I16" || dtype == "U16" || dtype == "F16" || dtype == "BF16") return 2;
  if (dtype == "I32" || dtype == "U32" || dtype == "F32") return 4;
  if (dtype == "I64" || dtype == "U64" || dtype == "F64") return 8;
  throw std::invalid_argument("Unsupported safetensors dtype: " + dtype);
}

fs::path resolve_contained_shard(const fs::path& root, const std::string& shard_name) {
  if (shard_name.empty() || shard_name.find('\\') != std::string::npos ||
      shard_name.find(':') != std::string::npos) {
    throw std::invalid_argument("Unsafe checkpoint shard path: " + shard_name);
  }
  fs::path rel(shard_name);
  if (rel.is_absolute()) {
    throw std::invalid_argument("Checkpoint shard path must be relative: " + shard_name);
  }
  for (const auto& part : rel) {
    if (part == "." || part == "..") {
      throw std::invalid_argument("Checkpoint shard path traverses directories: " + shard_name);
    }
  }
  const fs::path canonical_root = fs::weakly_canonical(root);
  const fs::path candidate = fs::weakly_canonical(canonical_root / rel);
  auto root_it = canonical_root.begin();
  auto cand_it = candidate.begin();
  for (; root_it != canonical_root.end(); ++root_it, ++cand_it) {
    if (cand_it == candidate.end() || *cand_it != *root_it) {
      throw std::invalid_argument("Checkpoint shard escapes model directory: " + shard_name);
    }
  }
  if (!fs::is_regular_file(candidate)) {
    throw std::runtime_error("Missing checkpoint shard file: " + candidate.string());
  }
  return candidate;
}

std::string read_text_file(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("Cannot open file: " + path.string());
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

std::string to_lower_copy(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return s;
}

float fp16_bits_to_float(uint16_t h) {
  const uint32_t sign = (static_cast<uint32_t>(h & 0x8000U)) << 16;
  const uint32_t exp = (h >> 10) & 0x1FU;
  const uint32_t mant = h & 0x03FFU;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      float f = std::ldexp(static_cast<float>(mant), -24);
      return sign ? -f : f;
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000U | (mant << 13);
  } else {
    bits = sign | ((exp + 112U) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

float bf16_bits_to_float(uint16_t b) {
  const uint32_t bits = static_cast<uint32_t>(b) << 16;
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

__nv_bfloat16 float_to_bf16_host(float f) {
  uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  if ((bits & 0x7FFFFFFFU) > 0x7F800000U) {
    // Preserve NaN as canonical quiet NaN
    uint16_t qnan = static_cast<uint16_t>((bits >> 16) | 0x0040U);
    __nv_bfloat16 out;
    std::memcpy(static_cast<void*>(&out), &qnan, sizeof(out));
    return out;
  }
  // Round-to-nearest-even
  const uint32_t lsb = (bits >> 16) & 1U;
  bits += 0x7FFFU + lsb;
  uint16_t rounded = static_cast<uint16_t>(bits >> 16);
  __nv_bfloat16 out;
  std::memcpy(static_cast<void*>(&out), &rounded, sizeof(out));
  return out;
}

// Mirror bindings/python/include/decoder_weight_mapper.hpp exact naming contract.
enum class KeyKind { Dense, Norm, Bias, Packed, Scale, Zero };
struct MappedKey {
  std::string name;
  KeyKind kind;
  bool transpose = false;
};

MappedKey map_projection(const std::string& source, const std::string& name,
                         const std::string& bias_name, const std::string& suffix) {
  if (suffix == "weight") return {name, KeyKind::Dense, true};
  if (suffix == "bias") return {bias_name, KeyKind::Bias, false};
  if (suffix == "qweight") return {name, KeyKind::Packed, false};
  if (suffix == "scales") return {name, KeyKind::Scale, false};
  if (suffix == "qzeros") return {name, KeyKind::Zero, false};
  throw std::invalid_argument("Unsupported decoder weight key: " + source);
}

MappedKey parse_decoder_key(const std::string& source, bool qk_norm, size_t n_layers) {
  if (source == "model.embed_tokens.weight") {
    return {"token_embeddings.weight", KeyKind::Dense, false};
  }
  if (source == "model.norm.weight") {
    return {"rms_out_w", KeyKind::Norm, false};
  }
  for (const char* hp : {"lm_head.", "model.lm_head."}) {
    const std::string prefix(hp);
    if (source.compare(0, prefix.size(), prefix) == 0) {
      return map_projection(source, "lm_head", "lm_head.bias", source.substr(prefix.size()));
    }
  }
  const std::string prefix = "model.layers.";
  if (source.compare(0, prefix.size(), prefix) != 0) {
    throw std::invalid_argument("Unsupported decoder weight key: " + source);
  }
  const auto dot = source.find('.', prefix.size());
  const auto idx_str = source.substr(prefix.size(), dot - prefix.size());
  if (dot == std::string::npos || idx_str.empty() ||
      idx_str.find_first_not_of("0123456789") != std::string::npos ||
      (idx_str.size() > 1 && idx_str.front() == '0')) {
    throw std::invalid_argument("Malformed decoder layer index: " + source);
  }
  size_t layer = 0;
  for (char ch : idx_str) {
    const size_t d = static_cast<size_t>(ch - '0');
    if (layer > (static_cast<size_t>(std::numeric_limits<int>::max()) - d) / 10) {
      throw std::invalid_argument("Decoder layer index out of range: " + source);
    }
    layer = layer * 10 + d;
  }
  if (n_layers && layer >= n_layers) {
    throw std::invalid_argument("Decoder weight layer exceeds configuration: " + source);
  }
  const std::string suffix = source.substr(dot + 1);
  const std::string num = std::to_string(layer);
  if (suffix == "input_layernorm.weight") return {"rms_att_w" + num, KeyKind::Norm, false};
  if (suffix == "post_attention_layernorm.weight") return {"rms_ffn_w" + num, KeyKind::Norm, false};
  if (qk_norm && suffix == "self_attn.q_norm.weight") return {"q_norm" + num, KeyKind::Norm, false};
  if (qk_norm && suffix == "self_attn.k_norm.weight") return {"k_norm" + num, KeyKind::Norm, false};
  const auto ext = suffix.rfind('.');
  if (ext != std::string::npos) {
    const std::string base = suffix.substr(0, ext);
    const std::string fmt = suffix.substr(ext + 1);
    const std::pair<const char*, const char*> projs[] = {
        {"self_attn.q_proj", "wq"},   {"self_attn.k_proj", "wk"},
        {"self_attn.v_proj", "wv"},   {"self_attn.o_proj", "wo"},
        {"mlp.gate_proj", "w_gate"},  {"mlp.up_proj", "w_up"},
        {"mlp.down_proj", "w_down"},
    };
    for (const auto& p : projs) {
      if (base == p.first) {
        return map_projection(source, std::string(p.second) + num,
                              "layers." + num + "." + base + ".bias", fmt);
      }
    }
  }
  throw std::invalid_argument("Unsupported decoder weight key: " + source);
}

int parse_awq_group_size(const JsonValue& config) {
  int group = 0;
  std::vector<const JsonValue*> scopes{&config};
  if (config.contains("quantization_config")) {
    const auto& q = config.at("quantization_config");
    if (!q.is_object()) throw std::invalid_argument("quantization_config must be a JSON object");
    scopes.push_back(&q);
  }
  for (const auto* sc : scopes) {
    if (sc->contains("quant_method") &&
        to_lower_copy(sc->at("quant_method").as_string("quant_method")) != "awq") {
      throw std::invalid_argument("Only AWQ quant_method is supported");
    }
    if (sc->contains("version") &&
        to_lower_copy(sc->at("version").as_string("version")) != "gemv") {
      throw std::invalid_argument("Only AWQ GEMV packing is supported");
    }
    for (const char* k : {"bits", "w_bit"}) {
      if (sc->contains(k) && sc->at(k).as_int(k) != 4) {
        throw std::invalid_argument("Only 4-bit AWQ packing is supported");
      }
    }
    if (sc->contains("zero_point") && !sc->at("zero_point").as_bool("zero_point")) {
      throw std::invalid_argument("AWQ zero_point must be true for asymmetric packing");
    }
    for (const char* k : {"group_size", "q_group_size"}) {
      if (!sc->contains(k)) continue;
      const int64_t val = sc->at(k).as_int(k);
      if (val <= 0 || val > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("AWQ group_size out of supported range");
      }
      if (group && group != static_cast<int>(val)) {
        throw std::invalid_argument("Contradictory AWQ group sizes");
      }
      group = static_cast<int>(val);
    }
  }
  return group ? group : 128;
}

ModelConfig build_model_config(const JsonValue& cfg, bool awq) {
  if (cfg.contains("hidden_act") && cfg.at("hidden_act").as_string("hidden_act") != "silu") {
    throw std::invalid_argument("Only SiLU-gated decoder MLPs are supported");
  }
  if (cfg.contains("rope_scaling") && !cfg.at("rope_scaling").is_null()) {
    const auto& rs = cfg.at("rope_scaling");
    if (!rs.is_object() || !rs.as_object("rope_scaling").empty()) {
      throw std::invalid_argument("Scaled or multi-axis RoPE is not supported by text models");
    }
  }
  const bool sliding_enabled =
      cfg.contains("use_sliding_window") && cfg.at("use_sliding_window").as_bool("use_sliding_window");
  const bool implicit_sliding =
      !cfg.contains("use_sliding_window") && cfg.contains("sliding_window") &&
      !cfg.at("sliding_window").is_null() && cfg.at("sliding_window").as_int("sliding_window") > 0;
  if (sliding_enabled || implicit_sliding) {
    throw std::invalid_argument("Sliding-window attention is not supported");
  }
  if (cfg.contains("layer_types") && !cfg.at("layer_types").is_null()) {
    for (const auto& entry : cfg.at("layer_types").as_array("layer_types")) {
      if (entry.as_string("layer_types") != "full_attention") {
        throw std::invalid_argument("Only full-attention decoder layers are supported");
      }
    }
  }
  ModelConfig out;
  out["vocab_size"] = static_cast<double>(cfg.at("vocab_size").as_int("vocab_size"));
  out["hidden_size"] = static_cast<double>(cfg.at("hidden_size").as_int("hidden_size"));
  out["max_position_embeddings"] =
      static_cast<double>(cfg.at("max_position_embeddings").as_int("max_position_embeddings"));
  out["bos_token_id"] =
      cfg.contains("bos_token_id") && !cfg.at("bos_token_id").is_null()
          ? static_cast<double>(cfg.at("bos_token_id").as_int("bos_token_id"))
          : 0.0;
  if (cfg.contains("eos_token_id") && cfg.at("eos_token_id").is_array()) {
    const auto& arr = cfg.at("eos_token_id").as_array("eos_token_id");
    if (arr.empty()) throw std::invalid_argument("Empty eos_token_id array");
    out["eos_token_id"] = static_cast<double>(arr.front().as_int("eos_token_id"));
  } else {
    out["eos_token_id"] = static_cast<double>(cfg.at("eos_token_id").as_int("eos_token_id"));
  }
  out["n_layers"] = static_cast<double>(cfg.at("num_hidden_layers").as_int("num_hidden_layers"));
  out["n_heads"] =
      static_cast<double>(cfg.at("num_attention_heads").as_int("num_attention_heads"));
  out["n_kv_heads"] =
      static_cast<double>(cfg.at("num_key_value_heads").as_int("num_key_value_heads"));
  out["intermediate_size"] =
      static_cast<double>(cfg.at("intermediate_size").as_int("intermediate_size"));
  out["rms_norm_eps"] = cfg.at("rms_norm_eps").as_number("rms_norm_eps");
  out["rope_theta"] =
      cfg.contains("rope_theta") ? cfg.at("rope_theta").as_number("rope_theta") : 10000.0;
  if (cfg.contains("head_dim") && !cfg.at("head_dim").is_null()) {
    out["head_dim"] = static_cast<double>(cfg.at("head_dim").as_int("head_dim"));
  }
  if (awq) {
    out["quant_type"] = 1.0;
    out["group_size"] = static_cast<double>(parse_awq_group_size(cfg));
  }
  return out;
}

template <typename T>
void insert_checked(std::unordered_map<std::string, Tensor<T>>& target,
                    const MappedKey& entry, Tensor<T> tensor) {
  const size_t expected_rank = (entry.kind == KeyKind::Norm || entry.kind == KeyKind::Bias) ? 1 : 2;
  if (tensor.sizes().size() != expected_rank) {
    throw std::invalid_argument("Decoder checkpoint weight rank mismatch: " + entry.name);
  }
  if (entry.transpose) tensor = tensor.transpose(0, 1);
  if (!target.emplace(entry.name, std::move(tensor)).second) {
    throw std::invalid_argument("Duplicate normalized decoder weight: " + entry.name);
  }
}

}  // namespace

SafetensorsArchive::SafetensorsArchive(const std::string& directory) {
  const fs::path root(directory);
  if (!fs::is_directory(root)) {
    throw std::runtime_error("Checkpoint directory does not exist: " + directory);
  }
  const fs::path index_path = root / "model.safetensors.index.json";
  if (fs::is_regular_file(index_path)) {
    const auto idx_json = parse_json(read_text_file(index_path));
    const auto& weight_map = idx_json.at("weight_map").as_object("weight_map");
    if (weight_map.empty()) {
      throw std::invalid_argument("Safetensors index has an empty weight_map");
    }
    std::map<fs::path, std::vector<std::string>> shard_tensors;
    for (const auto& [tensor_name, shard_val] : weight_map) {
      if (tensor_name.empty()) throw std::invalid_argument("Empty tensor name in index");
      const auto shard_path = resolve_contained_shard(root, shard_val.as_string("shard"));
      shard_tensors[shard_path].push_back(tensor_name);
    }
    for (const auto& [shard_path, names] : shard_tensors) {
      map_shard(shard_path.string(), &names);
    }
  } else {
    const auto single_path = resolve_contained_shard(root, "model.safetensors");
    map_shard(single_path.string(), nullptr);
  }
  if (entries_.empty()) {
    throw std::invalid_argument("Checkpoint contains no tensors: " + directory);
  }
}

void SafetensorsArchive::map_shard(const std::string& file_path,
                                   const std::vector<std::string>* filter_names) {
  auto mapped = mmap_readonly(file_path);
  const auto* base = static_cast<const unsigned char*>(mapped->ptr);
  uint64_t header_len = 0;
  std::memcpy(&header_len, base, sizeof(header_len));
  if (header_len == 0 || header_len > kMaxHeaderBytes || header_len > mapped->size - 8) {
    throw std::invalid_argument("Invalid safetensors header length in " + file_path);
  }
  const size_t data_start = 8 + static_cast<size_t>(header_len);
  const size_t payload_bytes = mapped->size - data_start;
  const std::string_view header_view(reinterpret_cast<const char*>(base + 8),
                                     static_cast<size_t>(header_len));
  const auto header = parse_json(header_view);
  const auto& obj = header.as_object("safetensors header");

  std::unordered_set<std::string> wanted;
  if (filter_names) {
    wanted.insert(filter_names->begin(), filter_names->end());
  }

  std::vector<std::pair<size_t, size_t>> ranges;
  ranges.reserve(obj.size());

  for (const auto& [name, val] : obj) {
    if (name == "__metadata__") continue;
    const auto& dtype = val.at("dtype").as_string("dtype");
    const size_t elem_bytes = dtype_element_bytes(dtype);
    const auto& shape_arr = val.at("shape").as_array("shape");
    std::vector<size_t> shape;
    shape.reserve(shape_arr.size());
    size_t numel = 1;
    for (const auto& dim_v : shape_arr) {
      const int64_t d = dim_v.as_int("shape");
      if (d < 0) throw std::invalid_argument("Negative tensor dimension: " + name);
      const size_t ud = static_cast<size_t>(d);
      if (ud > 0 && numel > std::numeric_limits<size_t>::max() / ud) {
        throw std::overflow_error("Tensor element count overflow: " + name);
      }
      numel *= ud;
      shape.push_back(ud);
    }
    if (numel > std::numeric_limits<size_t>::max() / elem_bytes) {
      throw std::overflow_error("Tensor byte count overflow: " + name);
    }
    const size_t expected_bytes = numel * elem_bytes;
    const auto& offsets = val.at("data_offsets").as_array("data_offsets");
    if (offsets.size() != 2) throw std::invalid_argument("Invalid data_offsets: " + name);
    const int64_t b = offsets[0].as_int("data_offsets[0]");
    const int64_t e = offsets[1].as_int("data_offsets[1]");
    if (b < 0 || e < b || static_cast<size_t>(e) > payload_bytes ||
        static_cast<size_t>(e - b) != expected_bytes) {
      throw std::invalid_argument("Safetensors data_offsets mismatch for " + name);
    }
    if (expected_bytes > 0) {
      ranges.emplace_back(static_cast<size_t>(b), static_cast<size_t>(e));
    }
    if (filter_names && !wanted.count(name)) continue;

    SafetensorsEntry entry;
    entry.dtype = dtype;
    entry.shape = std::move(shape);
    entry.data = base + data_start + static_cast<size_t>(b);
    entry.nbytes = expected_bytes;
    entry.mapping_owner = mapped;
    if (!entries_.emplace(name, std::move(entry)).second) {
      throw std::invalid_argument("Duplicate tensor across safetensors shards: " + name);
    }
  }

  // Verify contiguous, non-overlapping payload layout.
  std::sort(ranges.begin(), ranges.end());
  size_t cursor = 0;
  for (const auto& [b, e] : ranges) {
    if (b != cursor) {
      throw std::invalid_argument("Overlapping or non-contiguous safetensors payload in " +
                                  file_path);
    }
    cursor = e;
  }
  if (cursor != payload_bytes) {
    throw std::invalid_argument("Safetensors payload extent mismatch in " + file_path);
  }
  if (filter_names) {
    for (const auto& req : *filter_names) {
      if (!entries_.count(req)) {
        throw std::invalid_argument("Indexed tensor missing from shard: " + req);
      }
    }
  }
  total_mapped_bytes_ += mapped->size;
}

const SafetensorsEntry& SafetensorsArchive::at(const std::string& name) const {
  auto it = entries_.find(name);
  if (it == entries_.end()) throw std::invalid_argument("Missing safetensors tensor: " + name);
  return it->second;
}

Tensor<__nv_bfloat16> SafetensorsArchive::load_bf16(const std::string& name) const {
  const auto& e = at(name);
  if (e.dtype == "BF16") {
    // Zero-copy mmap view!
    return Tensor<__nv_bfloat16>::from_borrowed_host(
        reinterpret_cast<const __nv_bfloat16*>(e.data), e.shape, e.mapping_owner);
  }
  size_t numel = 1;
  for (size_t d : e.shape) numel *= d;
  std::vector<__nv_bfloat16> out(numel);
  if (e.dtype == "F32") {
    const auto* src = reinterpret_cast<const float*>(e.data);
    for (size_t i = 0; i < numel; ++i) out[i] = float_to_bf16_host(src[i]);
  } else if (e.dtype == "F16") {
    const auto* src = reinterpret_cast<const uint16_t*>(e.data);
    for (size_t i = 0; i < numel; ++i) out[i] = float_to_bf16_host(fp16_bits_to_float(src[i]));
  } else {
    throw std::invalid_argument("Cannot convert dtype " + e.dtype + " to BF16 for " + name);
  }
  return Tensor<__nv_bfloat16>(std::move(out), e.shape, Device::CPU);
}

Tensor<float> SafetensorsArchive::load_fp32(const std::string& name) const {
  const auto& e = at(name);
  if (e.dtype == "F32") {
    return Tensor<float>::from_borrowed_host(reinterpret_cast<const float*>(e.data), e.shape,
                                             e.mapping_owner);
  }
  size_t numel = 1;
  for (size_t d : e.shape) numel *= d;
  std::vector<float> out(numel);
  if (e.dtype == "BF16") {
    const auto* src = reinterpret_cast<const uint16_t*>(e.data);
    for (size_t i = 0; i < numel; ++i) out[i] = bf16_bits_to_float(src[i]);
  } else if (e.dtype == "F16") {
    const auto* src = reinterpret_cast<const uint16_t*>(e.data);
    for (size_t i = 0; i < numel; ++i) out[i] = fp16_bits_to_float(src[i]);
  } else {
    throw std::invalid_argument("Cannot convert dtype " + e.dtype + " to F32 for " + name);
  }
  return Tensor<float>(std::move(out), e.shape, Device::CPU);
}

Tensor<int32_t> SafetensorsArchive::load_int32(const std::string& name) const {
  const auto& e = at(name);
  if (e.dtype != "I32") {
    throw std::invalid_argument("Expected I32 dtype for " + name + ", got " + e.dtype);
  }
  return Tensor<int32_t>::from_borrowed_host(reinterpret_cast<const int32_t*>(e.data), e.shape,
                                             e.mapping_owner);
}

JsonValue load_config_json(const std::string& directory) {
  const fs::path path = fs::path(directory) / "config.json";
  return parse_json(read_text_file(path));
}

std::shared_ptr<BaseModel> load_text_model(const std::string& directory, ModelType model_type,
                                           Device device) {
  const auto cfg = load_config_json(directory);
  const bool awq = (model_type == ModelType::QWEN_AWQ || model_type == ModelType::QWEN3_AWQ);
  const bool fp32 = (model_type == ModelType::LLAMA || model_type == ModelType::QWEN);
  const bool qk_norm = (model_type == ModelType::QWEN3_BF16 || model_type == ModelType::QWEN3_AWQ);

  if (device == Device::CUDA && !DeviceManager::instance().isCudaAvailable()) {
    throw std::runtime_error("CUDA requested but no CUDA device is available");
  }
  if (!fp32 && device != Device::CUDA) {
    throw std::invalid_argument("BF16 and AWQ models require CUDA");
  }

  const ModelConfig cpp_config = build_model_config(cfg, awq);
  const size_t n_layers = static_cast<size_t>(cpp_config.at("n_layers"));

  bool tied = false;
  if (cfg.contains("tie_word_embeddings")) {
    tied = cfg.at("tie_word_embeddings").as_bool("tie_word_embeddings");
  }

  SafetensorsArchive archive(directory);
  if (!archive.contains("model.embed_tokens.weight")) {
    throw std::invalid_argument("Decoder checkpoint requires model.embed_tokens.weight");
  }
  bool has_head = false;
  for (const char* k : {"lm_head.weight", "model.lm_head.weight", "lm_head.qweight",
                        "model.lm_head.qweight", "lm_head.scales", "model.lm_head.scales",
                        "lm_head.qzeros", "model.lm_head.qzeros"}) {
    if (archive.contains(k)) {
      has_head = true;
      break;
    }
  }
  if (!has_head && !tied) {
    throw std::invalid_argument("Untied decoder checkpoint requires an explicit lm_head weight");
  }

  bool tied_head_duplicate = false;
  std::string duplicate_head_key;
  if (tied) {
    const auto& emb = archive.at("model.embed_tokens.weight");
    for (const char* k : {"lm_head.weight", "model.lm_head.weight"}) {
      if (archive.contains(k)) {
        const auto& head = archive.at(k);
        if (head.dtype == emb.dtype && head.shape == emb.shape && head.nbytes == emb.nbytes &&
            std::memcmp(head.data, emb.data, emb.nbytes) == 0) {
          tied_head_duplicate = true;
          duplicate_head_key = k;
          break;
        }
      }
    }
  }

  std::shared_ptr<BaseModel> model;
  if (fp32) {
    std::unordered_map<std::string, Tensor<float>> weights;
    weights.reserve(archive.entries().size() + 1);
    for (const auto& [name, _] : archive.entries()) {
      if (tied_head_duplicate && name == duplicate_head_key) continue;
      const auto entry = parse_decoder_key(name, false, n_layers);
      if (entry.kind == KeyKind::Packed || entry.kind == KeyKind::Scale ||
          entry.kind == KeyKind::Zero) {
        throw std::invalid_argument("Packed decoder weights require an AWQ model: " + entry.name);
      }
      insert_checked(weights, entry, archive.load_fp32(name));
    }
    if (!has_head || tied_head_duplicate) {
      insert_checked(weights, {"lm_head", KeyKind::Dense, true},
                     weights.at("token_embeddings.weight"));
    }
    model = ModelFactory::create_model(model_type, weights, cpp_config);
  } else if (!awq) {
    std::unordered_map<std::string, Tensor<__nv_bfloat16>> weights;
    weights.reserve(archive.entries().size() + 1);
    for (const auto& [name, _] : archive.entries()) {
      if (tied_head_duplicate && name == duplicate_head_key) continue;
      const auto entry = parse_decoder_key(name, qk_norm, n_layers);
      if (entry.kind == KeyKind::Packed || entry.kind == KeyKind::Scale ||
          entry.kind == KeyKind::Zero) {
        throw std::invalid_argument("Packed decoder weights require an AWQ model: " + entry.name);
      }
      insert_checked(weights, entry, archive.load_bf16(name));
    }
    if (!has_head || tied_head_duplicate) {
      // Exact same borrowed mmap pointer -> Qwen3Model deduplicates VRAM automatically!
      insert_checked(weights, {"lm_head", KeyKind::Dense, true},
                     weights.at("token_embeddings.weight"));
    }
    model = ModelFactory::create_model_bf16(model_type, weights, cpp_config);
  } else {
    std::unordered_map<std::string, Tensor<__nv_bfloat16>> dense_w, scales_w;
    std::unordered_map<std::string, Tensor<int32_t>> packed_w, zeros_w;
    for (const auto& [name, _] : archive.entries()) {
      if (tied_head_duplicate && name == duplicate_head_key) continue;
      const auto entry = parse_decoder_key(name, qk_norm, n_layers);
      if (entry.kind == KeyKind::Packed) {
        insert_checked(packed_w, entry, archive.load_int32(name));
      } else if (entry.kind == KeyKind::Zero) {
        insert_checked(zeros_w, entry, archive.load_int32(name));
      } else if (entry.kind == KeyKind::Scale) {
        insert_checked(scales_w, entry, archive.load_bf16(name));
      } else {
        insert_checked(dense_w, entry, archive.load_bf16(name));
      }
    }
    if (!has_head || tied_head_duplicate) {
      insert_checked(dense_w, {"lm_head", KeyKind::Dense, true},
                     dense_w.at("token_embeddings.weight"));
    }
    for (const auto& [k, _] : packed_w) {
      if (!scales_w.count(k) || !zeros_w.count(k)) {
        throw std::invalid_argument("Incomplete AWQ decoder weight: " + k);
      }
      if (dense_w.count(k)) {
        throw std::invalid_argument("Dense and AWQ weights overlap: " + k);
      }
    }
    for (const auto& [k, _] : scales_w) {
      if (!packed_w.count(k)) throw std::invalid_argument("AWQ scale has no packed weight: " + k);
    }
    for (const auto& [k, _] : zeros_w) {
      if (!packed_w.count(k)) throw std::invalid_argument("AWQ zero has no packed weight: " + k);
    }
    model = ModelFactory::create_model_quantized(model_type, dense_w, packed_w, scales_w, zeros_w,
                                                 cpp_config);
  }

  if (device == Device::CUDA) model->cuda();
  else model->cpu();
  return model;
}

std::shared_ptr<BaseModel> load_text_model(const std::string& directory,
                                           const std::string& model_type, Device device) {
  return load_text_model(directory, model_type_from_string(model_type), device);
}

}  // namespace edge_infer::checkpoint
