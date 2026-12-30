#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "base_model.hpp"
#include "execution/cuda_workspace_arena.hpp"
#include "operators/cuda/execution.hpp"
#include "tensor_view_adapter.hpp"
#include "weight_tensor.hpp"

struct Qwen3Config {
  size_t vocab_size;
  size_t n_layers;
  size_t n_heads;
  size_t n_kv_heads;
  size_t hidden_size;
  size_t head_dim;
  size_t intermediate_size;
  size_t max_position_embeddings;
  uint32_t bos_token_id;
  uint32_t eos_token_id;
  float rms_norm_eps;
  float rope_theta;
  int quant_type;
  int group_size;
  bool qk_norm;
};

// Checkpoint layout is resolved once. Only the intrinsic weight-format branch
// remains for mixed dense/AWQ checkpoints; there is no operator lookup.
template <typename T>
struct PreparedLinear {
  op::cuda::DenseLinearWeight<T> dense;
  op::cuda::AwqLinearWeight<T> awq;
  bool quantized = false;
  bool is_quantized() const noexcept { return quantized; }
};

// A prepared CUDA model. Execution state belongs to Qwen3Session, never here.
// Weight views refer to private owned storage, copied once during construction.
// Tied embedding/output weights share one VRAM backing allocation, and compatible
// QKV / Gate+Up projection triples/pairs are laid out contiguously in VRAM for
// fused execution with zero duplicate weight memory.
template <typename T>
class Qwen3Model {
 public:
  using Parameters = std::unordered_map<std::string, Tensor<T>>;
  using IntegerParameters = std::unordered_map<std::string, Tensor<int32_t>>;

  static Qwen3Config parse_configuration(const ModelConfig& source, bool quantized = false) {
    return parse_config(source, quantized);
  }

  struct Layer {
    PreparedLinear<T> q, k, v, o, gate, up, down;
    std::optional<PreparedLinear<T>> qkv;
    std::optional<PreparedLinear<T>> gate_up;
    TensorView<const T, 1> attention_norm, ffn_norm, q_norm, k_norm;
  };

  Qwen3Model(const Parameters& params, const ModelConfig& config)
      : Qwen3Model(params, {}, {}, {}, config, false) {}

  Qwen3Model(const Parameters& params, const IntegerParameters& qweights, const Parameters& scales,
             const IntegerParameters& qzeros, const ModelConfig& config)
      : Qwen3Model(params, qweights, scales, qzeros, config, true) {}

  Qwen3Model(const Qwen3Model&) = delete;
  Qwen3Model& operator=(const Qwen3Model&) = delete;
  Qwen3Model(Qwen3Model&&) = delete;
  Qwen3Model& operator=(Qwen3Model&&) = delete;
  ~Qwen3Model() {
    int previous = cuda_device_id_;
    cudaGetDevice(&previous);
    if (previous != cuda_device_id_) cudaSetDevice(cuda_device_id_);
    weight_storage_.release();
    rope_storage_.release();
    if (previous != cuda_device_id_) cudaSetDevice(previous);
  }

  const Qwen3Config& config() const { return config_; }
  Device device() const { return Device::CUDA; }
  int cuda_device_id() const { return cuda_device_id_; }
  size_t weight_storage_bytes() const noexcept { return weight_storage_.capacity_bytes(); }
  bool tied_output_weight() const noexcept { return tied_output_weight_; }
  const Parameters& get_params() const { return params_; }
  const IntegerParameters& get_qweight_params() const { return qweight_params_; }
  const Parameters& get_scales_params() const { return scales_params_; }
  const IntegerParameters& get_qzeros_params() const { return qzeros_params_; }
  const Tensor<float>& rope_cache() const { return rope_sin_cos_cache_; }
  const std::vector<Layer>& layers() const { return layers_; }
  const Tensor<T>& embedding() const { return params_.at("token_embeddings.weight"); }
  const Tensor<T>& output_norm() const { return params_.at("rms_out_w"); }
  const PreparedLinear<T>& output_weight() const { return *output_weight_; }
  TensorView<const T, 2> embedding_view() const noexcept { return embedding_view_; }
  TensorView<const T, 1> output_norm_view() const noexcept { return output_norm_view_; }
  TensorView<const float, 2> rope_view() const noexcept { return rope_view_; }

  op::WeightTensor<T> get_weight(const std::string& key) const {
    if (config_.quant_type == 1) {
      auto q = qweight_params_.find(key);
      auto s = scales_params_.find(key);
      auto z = qzeros_params_.find(key);
      if (q != qweight_params_.end() && s != scales_params_.end() && z != qzeros_params_.end()) {
        return op::WeightTensor<T>(&q->second, &s->second, &z->second, config_.group_size);
      }
    }
    auto dense = params_.find(key);
    if (dense != params_.end()) return op::WeightTensor<T>(&dense->second);
    throw std::runtime_error("Qwen3 weight not found: " + key);
  }

  bool verify_params() const {
    if (!params_.count("token_embeddings.weight") || !params_.count("rms_out_w")) {
      return false;
    }
    try {
      (void)get_weight("lm_head");
      for (size_t layer = 0; layer < config_.n_layers; ++layer) {
        const auto suffix = std::to_string(layer);
        for (const char* prefix : {"rms_att_w", "rms_ffn_w"}) {
          if (!params_.count(std::string(prefix) + suffix)) return false;
        }
        if (config_.qk_norm &&
            (!params_.count("q_norm" + suffix) || !params_.count("k_norm" + suffix)))
          return false;
        for (const char* prefix : {"wq", "wk", "wv", "wo", "w_gate", "w_up", "w_down"}) {
          (void)get_weight(std::string(prefix) + suffix);
        }
      }
    } catch (const std::runtime_error&) {
      return false;
    }
    return true;
  }

 private:
  struct SourceBlobKey {
    const void* ptr;
    Device dev;
    size_t bytes;
    bool operator==(const SourceBlobKey& o) const noexcept {
      return ptr == o.ptr && dev == o.dev && bytes == o.bytes;
    }
  };
  struct SourceBlobHash {
    size_t operator()(const SourceBlobKey& k) const noexcept {
      size_t h = std::hash<const void*>{}(k.ptr);
      h ^= std::hash<size_t>{}(k.bytes) + 0x9e3779b9 + (h << 6) + (h >> 2);
      h ^= static_cast<size_t>(k.dev) << 1;
      return h;
    }
  };

  static size_t positive_size(const ModelConfig& config, const char* key) {
    const double value = config.at(key);
    if (!std::isfinite(value) || value < 1 || std::floor(value) != value ||
        value >= static_cast<double>(std::numeric_limits<size_t>::max())) {
      throw std::invalid_argument(std::string("Invalid Qwen3 config: ") + key);
    }
    return static_cast<size_t>(value);
  }

  static uint32_t token_id(const ModelConfig& config, const char* key) {
    const double value = config.at(key);
    if (!std::isfinite(value) || value < 0 || std::floor(value) != value ||
        value > std::numeric_limits<uint32_t>::max()) {
      throw std::invalid_argument(std::string("Invalid Qwen3 token id: ") + key);
    }
    return static_cast<uint32_t>(value);
  }

  static Qwen3Config parse_config(const ModelConfig& source, bool quantized) {
    Qwen3Config result{};
    result.vocab_size = positive_size(source, "vocab_size");
    result.n_layers = positive_size(source, "n_layers");
    result.n_heads = positive_size(source, "n_heads");
    result.n_kv_heads = positive_size(source, "n_kv_heads");
    result.hidden_size = positive_size(source, "hidden_size");
    result.intermediate_size = positive_size(source, "intermediate_size");
    result.max_position_embeddings = positive_size(source, "max_position_embeddings");
    if (source.count("head_dim")) {
      result.head_dim = positive_size(source, "head_dim");
    } else {
      if (result.hidden_size % result.n_heads) {
        throw std::invalid_argument(
            "Qwen3 hidden_size must be divisible by n_heads when head_dim is absent");
      }
      result.head_dim = result.hidden_size / result.n_heads;
    }
    result.bos_token_id = token_id(source, "bos_token_id");
    result.eos_token_id = token_id(source, "eos_token_id");
    result.rms_norm_eps = static_cast<float>(source.at("rms_norm_eps"));
    result.rope_theta = static_cast<float>(source.at("rope_theta"));
    result.quant_type = quantized ? 1 : 0;
    result.qk_norm = !source.count("qk_norm") || source.at("qk_norm") != 0;
    const size_t group_size =
        source.count("group_size") ? positive_size(source, "group_size") : 128;
    if (group_size > static_cast<size_t>(std::numeric_limits<int>::max())) {
      throw std::invalid_argument("Qwen3 group_size exceeds the supported integer range");
    }
    result.group_size = static_cast<int>(group_size);
    if (result.n_heads % result.n_kv_heads || result.head_dim % 2 ||
        result.n_heads > std::numeric_limits<uint16_t>::max() ||
        result.n_kv_heads > std::numeric_limits<size_t>::max() / result.head_dim ||
        result.n_heads > std::numeric_limits<size_t>::max() / result.head_dim ||
        !std::isfinite(result.rms_norm_eps) || result.rms_norm_eps <= 0 ||
        !std::isfinite(result.rope_theta) || result.rope_theta <= 0) {
      throw std::invalid_argument("Invalid Qwen3 attention or normalization config");
    }
    const auto maximum = static_cast<size_t>(std::numeric_limits<int>::max());
    for (size_t value : {result.vocab_size, result.n_layers, result.hidden_size,
                         result.intermediate_size, result.max_position_embeddings,
                         result.n_heads * result.head_dim, result.n_kv_heads * result.head_dim}) {
      if (value > maximum)
        throw std::invalid_argument("Qwen3 dimensions exceed the supported integer range");
    }
    if (result.hidden_size > 10240 || result.head_dim > 10240) {
      throw std::invalid_argument("Qwen3 normalization width exceeds the supported kernel range");
    }
    return result;
  }

  static size_t aligned_bytes(size_t bytes) {
    constexpr size_t alignment = 256;
    if (bytes > std::numeric_limits<size_t>::max() - alignment + 1) {
      throw std::overflow_error("Qwen3 model storage size overflow");
    }
    return (bytes + alignment - 1) & ~(alignment - 1);
  }

  template <typename U>
  static bool is_transposed_2d(const Tensor<U>& tensor) {
    const auto& shape = tensor.sizes();
    const auto& strides = tensor.strides();
    return shape.size() == 2 && strides.size() == 2 && strides[0] == 1 && strides[1] == shape[0];
  }

  template <typename U>
  static size_t parameter_bytes(const Tensor<U>& tensor) {
    if (!tensor.numel() || tensor.numel() > std::numeric_limits<size_t>::max() / sizeof(U)) {
      throw std::invalid_argument("Empty or oversized Qwen3 weight");
    }
    if (!tensor.is_contiguous() && !is_transposed_2d(tensor)) {
      throw std::invalid_argument(
          "Qwen3 preparation supports contiguous or two-dimensional transposed weights");
    }
    return tensor.numel() * sizeof(U);
  }

  static int current_cuda_device() {
    int device_id = 0;
    const auto status = cudaGetDevice(&device_id);
    if (status != cudaSuccess) throw std::runtime_error("Cannot determine Qwen3 CUDA device");
    return device_id;
  }

  template <typename U>
  static Tensor<U> bind_copied_tensor(U* pointer, const Tensor<U>& input) {
    const auto& shape = input.sizes();
    if (is_transposed_2d(input)) {
      return Tensor<U>::from_external_buffer(pointer, {shape[1], shape[0]}, Device::CUDA)
          .transpose(0, 1);
    }
    return Tensor<U>::from_external_buffer(pointer, shape, Device::CUDA);
  }

  template <typename U>
  void copy_single_tensor(const std::string& name, const Tensor<U>& input,
                          std::unordered_map<std::string, Tensor<U>>& destination,
                          size_t& offset,
                          std::unordered_map<SourceBlobKey, size_t, SourceBlobHash>* dedup,
                          bool align_after = true) {
    const size_t bytes = parameter_bytes(input);
    if (dedup) {
      const SourceBlobKey key{input.data_ptr(), input.device(), bytes};
      auto found = dedup->find(key);
      if (found != dedup->end()) {
        auto* existing = weight_storage_.template ptr_at<U>(found->second);
        destination.emplace(name, bind_copied_tensor(existing, input));
        if (name == "lm_head") tied_output_weight_ = true;
        return;
      }
      dedup->emplace(key, offset);
    }
    auto* output = weight_storage_.template ptr_at<U>(offset);
    const auto kind =
        input.device() == Device::CUDA ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
    const auto status = cudaMemcpy(output, input.data_ptr(), bytes, kind);
    if (status != cudaSuccess) {
      throw std::runtime_error("Failed to prepare Qwen3 weight " + name + ": " +
                               cudaGetErrorString(status));
    }
    destination.emplace(name, bind_copied_tensor(output, input));
    offset += align_after ? aligned_bytes(bytes) : bytes;
  }

  // Copy a group of weights contiguously back-to-back (zero padding between members)
  // so they can execute either individually or as one fused matrix projection.
  template <typename U>
  void copy_packed_group(const std::vector<std::string>& keys,
                         const std::unordered_map<std::string, Tensor<U>>& source,
                         std::unordered_map<std::string, Tensor<U>>& destination,
                         std::unordered_set<std::string>& consumed, size_t& offset) {
    for (size_t idx = 0; idx < keys.size(); ++idx) {
      const auto& key = keys[idx];
      copy_single_tensor(key, source.at(key), destination, offset, nullptr, false);
      consumed.insert(key);
    }
    offset = aligned_bytes(offset);
  }

  template <typename U>
  bool can_pack_dense_group(const std::vector<std::string>& keys,
                            const std::unordered_map<std::string, Tensor<U>>& source) const {
    for (const auto& key : keys) {
      auto it = source.find(key);
      if (it == source.end()) return false;
      const auto& t = it->second;
      if (!is_transposed_2d(t)) return false;
      const size_t bytes = parameter_bytes(t);
      if ((bytes & 15U) != 0) return false;
    }
    return true;
  }

  bool can_pack_awq_group(const std::vector<std::string>& keys,
                          const IntegerParameters& qweights, const Parameters& scales,
                          const IntegerParameters& qzeros) const {
    if (!config_.quant_type) return false;
    size_t common_scale_cols = 0;
    for (const auto& key : keys) {
      auto q = qweights.find(key);
      auto s = scales.find(key);
      auto z = qzeros.find(key);
      if (q == qweights.end() || s == scales.end() || z == qzeros.end()) return false;
      if (!q->second.is_contiguous() || !s->second.is_contiguous() || !z->second.is_contiguous())
        return false;
      if (s->second.sizes().size() != 2) return false;
      if (common_scale_cols == 0) common_scale_cols = s->second.sizes()[1];
      else if (s->second.sizes()[1] != common_scale_cols) return false;
      if ((parameter_bytes(q->second) & 15U) != 0 ||
          (parameter_bytes(s->second) & 15U) != 0 ||
          (parameter_bytes(z->second) & 15U) != 0)
        return false;
    }
    return true;
  }

  bool can_pack_bias_group(const std::vector<std::string>& keys, const Parameters& source) const {
    size_t present = 0;
    for (const auto& key : keys) {
      auto it = source.find(key);
      if (it != source.end()) {
        if (!it->second.is_contiguous() || it->second.sizes().size() != 1) return false;
        ++present;
      }
    }
    return present == keys.size();
  }

  template <typename U>
  static void add_storage_bytes(const std::unordered_map<std::string, Tensor<U>>& params,
                                size_t& total,
                                std::unordered_set<SourceBlobKey, SourceBlobHash>* seen = nullptr) {
    for (const auto& entry : params) {
      const size_t bytes = parameter_bytes(entry.second);
      if (seen) {
        const SourceBlobKey key{entry.second.data_ptr(), entry.second.device(), bytes};
        if (!seen->insert(key).second) continue;
      }
      const size_t padded = aligned_bytes(bytes);
      if (padded > std::numeric_limits<size_t>::max() - total) {
        throw std::overflow_error("Qwen3 model storage size overflow");
      }
      total += padded;
    }
  }

  Qwen3Model(const Parameters& params, const IntegerParameters& qweights, const Parameters& scales,
             const IntegerParameters& qzeros, const ModelConfig& source, bool quantized)
      : config_(parse_config(source, quantized)) {
    if (config_.head_dim > 1024) {
      throw std::invalid_argument("CUDA decoder attention supports head_dim at most 1024");
    }
    // Check which layers can share contiguous packed QKV / Gate+Up weight memory.
    std::vector<bool> pack_qkv_dense(config_.n_layers, false);
    std::vector<bool> pack_qkv_awq(config_.n_layers, false);
    std::vector<bool> pack_qkv_bias(config_.n_layers, false);
    std::vector<bool> pack_gu_dense(config_.n_layers, false);
    std::vector<bool> pack_gu_awq(config_.n_layers, false);
    std::vector<bool> pack_gu_bias(config_.n_layers, false);
    for (size_t i = 0; i < config_.n_layers; ++i) {
      const auto s = std::to_string(i);
      const auto p = "layers." + s + ".";
      const std::vector<std::string> qkv_keys{"wq" + s, "wk" + s, "wv" + s};
      const std::vector<std::string> qkv_bias_keys{
          p + "self_attn.q_proj.bias", p + "self_attn.k_proj.bias", p + "self_attn.v_proj.bias"};
      const size_t qkv_biases = params.count(qkv_bias_keys[0]) + params.count(qkv_bias_keys[1]) +
                                params.count(qkv_bias_keys[2]);
      const bool qkv_bias_ok = (qkv_biases == 0) || can_pack_bias_group(qkv_bias_keys, params);
      if (qkv_bias_ok) {
        if (can_pack_awq_group(qkv_keys, qweights, scales, qzeros)) {
          pack_qkv_awq[i] = true;
          pack_qkv_bias[i] = (qkv_biases == 3);
        } else if (can_pack_dense_group(qkv_keys, params)) {
          pack_qkv_dense[i] = true;
          pack_qkv_bias[i] = (qkv_biases == 3);
        }
      }

      const std::vector<std::string> gu_keys{"w_gate" + s, "w_up" + s};
      const std::vector<std::string> gu_bias_keys{p + "mlp.gate_proj.bias", p + "mlp.up_proj.bias"};
      const size_t gu_biases = params.count(gu_bias_keys[0]) + params.count(gu_bias_keys[1]);
      const bool gu_bias_ok = (gu_biases == 0) || can_pack_bias_group(gu_bias_keys, params);
      if (gu_bias_ok) {
        if (can_pack_awq_group(gu_keys, qweights, scales, qzeros)) {
          pack_gu_awq[i] = true;
          pack_gu_bias[i] = (gu_biases == 2);
        } else if (can_pack_dense_group(gu_keys, params)) {
          pack_gu_dense[i] = true;
          pack_gu_bias[i] = (gu_biases == 2);
        }
      }
    }

    // Reserve exact storage with deduplication for shared dense blobs (e.g. tied lm_head).
    // Packed groups never exceed the sum of individually padded sizes.
    size_t bytes = 0;
    std::unordered_set<SourceBlobKey, SourceBlobHash> seen_dense;
    add_storage_bytes(params, bytes, &seen_dense);
    add_storage_bytes(qweights, bytes);
    add_storage_bytes(scales, bytes);
    add_storage_bytes(qzeros, bytes);
    if (!bytes) throw std::invalid_argument("Qwen3 model has no weights");
    weight_storage_.reserve(bytes);

    size_t offset = 0;
    std::unordered_set<std::string> consumed_dense, consumed_q, consumed_s, consumed_z;
    std::unordered_map<SourceBlobKey, size_t, SourceBlobHash> dedup_dense;

    // 1. Copy token_embeddings first so tied lm_head always hits dedup_dense.
    if (auto it = params.find("token_embeddings.weight"); it != params.end()) {
      copy_single_tensor(it->first, it->second, params_, offset, &dedup_dense);
      consumed_dense.insert(it->first);
    }

    // 2. Copy contiguous packed QKV and Gate+Up groups (zero extra VRAM).
    for (size_t i = 0; i < config_.n_layers; ++i) {
      const auto s = std::to_string(i);
      const auto p = "layers." + s + ".";
      const std::vector<std::string> qkv_keys{"wq" + s, "wk" + s, "wv" + s};
      if (pack_qkv_dense[i]) {
        copy_packed_group(qkv_keys, params, params_, consumed_dense, offset);
      } else if (pack_qkv_awq[i]) {
        copy_packed_group(qkv_keys, qweights, qweight_params_, consumed_q, offset);
        copy_packed_group(qkv_keys, scales, scales_params_, consumed_s, offset);
        copy_packed_group(qkv_keys, qzeros, qzeros_params_, consumed_z, offset);
      }
      if (pack_qkv_bias[i]) {
        copy_packed_group({p + "self_attn.q_proj.bias", p + "self_attn.k_proj.bias",
                           p + "self_attn.v_proj.bias"},
                          params, params_, consumed_dense, offset);
      }

      const std::vector<std::string> gu_keys{"w_gate" + s, "w_up" + s};
      if (pack_gu_dense[i]) {
        copy_packed_group(gu_keys, params, params_, consumed_dense, offset);
      } else if (pack_gu_awq[i]) {
        copy_packed_group(gu_keys, qweights, qweight_params_, consumed_q, offset);
        copy_packed_group(gu_keys, scales, scales_params_, consumed_s, offset);
        copy_packed_group(gu_keys, qzeros, qzeros_params_, consumed_z, offset);
      }
      if (pack_gu_bias[i]) {
        copy_packed_group({p + "mlp.gate_proj.bias", p + "mlp.up_proj.bias"}, params, params_,
                          consumed_dense, offset);
      }
    }

    // 3. Copy remaining parameters (lm_head shares embedding VRAM if tied).
    for (const auto& entry : params) {
      if (!consumed_dense.count(entry.first)) {
        copy_single_tensor(entry.first, entry.second, params_, offset, &dedup_dense);
      }
    }
    for (const auto& entry : qweights) {
      if (!consumed_q.count(entry.first)) {
        copy_single_tensor(entry.first, entry.second, qweight_params_, offset, nullptr);
      }
    }
    for (const auto& entry : scales) {
      if (!consumed_s.count(entry.first)) {
        copy_single_tensor(entry.first, entry.second, scales_params_, offset, nullptr);
      }
    }
    for (const auto& entry : qzeros) {
      if (!consumed_z.count(entry.first)) {
        copy_single_tensor(entry.first, entry.second, qzeros_params_, offset, nullptr);
      }
    }

    if (!verify_params()) throw std::invalid_argument("Qwen3 model parameter verification failed");
    prepare_layers(pack_qkv_dense, pack_qkv_awq, pack_qkv_bias, pack_gu_dense, pack_gu_awq,
                   pack_gu_bias);
    initialize_rope();
    const auto status = cudaStreamSynchronize(nullptr);
    if (status != cudaSuccess)
      throw std::runtime_error("Failed to complete Qwen3 weight preparation");
  }

  const Tensor<T>* optional_parameter(const std::string& name, size_t width) const {
    auto found = params_.find(name);
    if (found == params_.end()) return nullptr;
    require_shape(found->second, {width}, name);
    return &found->second;
  }

  template <typename U>
  static void require_shape(const Tensor<U>& tensor, const std::vector<size_t>& shape,
                            const std::string& name) {
    if (tensor.sizes() != shape)
      throw std::invalid_argument("Qwen3 weight shape mismatch: " + name);
  }

  template <typename U>
  static void require_contiguous(const Tensor<U>& tensor, const std::string& name) {
    if (!tensor.is_contiguous()) {
      throw std::invalid_argument("Qwen3 weight must be contiguous: " + name);
    }
  }

  PreparedLinear<T> prepared_linear(const std::string& name, size_t input, size_t output,
                                    const Tensor<T>* bias = nullptr) const {
    auto weight = get_weight(name);
    if (!weight.is_quantized()) {
      require_shape(*weight.tensor(), {input, output}, name);
    } else {
      if (input % config_.group_size) {
        throw std::invalid_argument("Qwen3 AWQ input width must be divisible by group_size: " +
                                    name);
      }
      const size_t groups = input / config_.group_size;
      require_shape(*weight.qweight(), {output, (input + 7) / 8}, name + ".qweight");
      require_shape(*weight.qzeros(), {output, (groups + 7) / 8}, name + ".qzeros");
      const auto& scale_shape = weight.scales()->sizes();
      if (scale_shape.size() != 2 || scale_shape[0] != output || scale_shape[1] < groups) {
        throw std::invalid_argument("Qwen3 AWQ scale shape mismatch: " + name + ".scales");
      }
      require_contiguous(*weight.qweight(), name + ".qweight");
      require_contiguous(*weight.scales(), name + ".scales");
      require_contiguous(*weight.qzeros(), name + ".qzeros");
    }
    TensorView<const T, 1> bias_view{};
    if (bias) bias_view = borrow_tensor_view<1>(*bias);
    PreparedLinear<T> result;
    result.quantized = weight.is_quantized();
    if (result.quantized) {
      result.awq = op::cuda::prepare_awq<T>(
          borrow_tensor_view<2>(*weight.qweight()), borrow_tensor_view<2>(*weight.scales()),
          borrow_tensor_view<2>(*weight.qzeros()), config_.group_size, input, bias_view);
    } else {
      result.dense = op::cuda::prepare_dense<T>(borrow_tensor_view<2>(*weight.tensor()), bias_view);
    }
    return result;
  }

  PreparedLinear<T> make_packed_linear(const PreparedLinear<T>& first, size_t total_output,
                                       bool has_packed_bias) const {
    PreparedLinear<T> packed = first;
    if (packed.quantized) {
      packed.awq.output_features = static_cast<int>(total_output);
      if (!has_packed_bias) packed.awq.bias = nullptr;
    } else {
      packed.dense.output_features = static_cast<int>(total_output);
      if (!has_packed_bias) packed.dense.bias = nullptr;
    }
    return packed;
  }

  void prepare_layers(const std::vector<bool>& pack_qkv_dense,
                      const std::vector<bool>& pack_qkv_awq,
                      const std::vector<bool>& pack_qkv_bias,
                      const std::vector<bool>& pack_gu_dense,
                      const std::vector<bool>& pack_gu_awq,
                      const std::vector<bool>& pack_gu_bias) {
    require_shape(embedding(), {config_.vocab_size, config_.hidden_size},
                  "token_embeddings.weight");
    require_contiguous(embedding(), "token_embeddings.weight");
    require_shape(output_norm(), {config_.hidden_size}, "rms_out_w");
    require_contiguous(output_norm(), "rms_out_w");
    embedding_view_ = borrow_tensor_view<2>(embedding());
    output_norm_view_ = borrow_tensor_view<1>(output_norm());
    output_weight_ = prepared_linear("lm_head", config_.hidden_size, config_.vocab_size,
                                     optional_parameter("lm_head.bias", config_.vocab_size));
    layers_.reserve(config_.n_layers);
    const size_t q_width = config_.n_heads * config_.head_dim;
    const size_t kv_width = config_.n_kv_heads * config_.head_dim;
    for (size_t index = 0; index < config_.n_layers; ++index) {
      const auto suffix = std::to_string(index);
      const auto prefix = "layers." + suffix + ".";
      auto norm = [&](const char* name, size_t width) -> TensorView<const T, 1> {
        const auto key = std::string(name) + suffix;
        const auto& tensor = params_.at(key);
        require_shape(tensor, {width}, key);
        require_contiguous(tensor, key);
        return borrow_tensor_view<1>(tensor);
      };
      Layer layer{
          prepared_linear("wq" + suffix, config_.hidden_size, q_width,
                          optional_parameter(prefix + "self_attn.q_proj.bias", q_width)),
          prepared_linear("wk" + suffix, config_.hidden_size, kv_width,
                          optional_parameter(prefix + "self_attn.k_proj.bias", kv_width)),
          prepared_linear("wv" + suffix, config_.hidden_size, kv_width,
                          optional_parameter(prefix + "self_attn.v_proj.bias", kv_width)),
          prepared_linear(
              "wo" + suffix, q_width, config_.hidden_size,
              optional_parameter(prefix + "self_attn.o_proj.bias", config_.hidden_size)),
          prepared_linear(
              "w_gate" + suffix, config_.hidden_size, config_.intermediate_size,
              optional_parameter(prefix + "mlp.gate_proj.bias", config_.intermediate_size)),
          prepared_linear(
              "w_up" + suffix, config_.hidden_size, config_.intermediate_size,
              optional_parameter(prefix + "mlp.up_proj.bias", config_.intermediate_size)),
          prepared_linear("w_down" + suffix, config_.intermediate_size, config_.hidden_size,
                          optional_parameter(prefix + "mlp.down_proj.bias", config_.hidden_size)),
          std::nullopt,
          std::nullopt,
          norm("rms_att_w", config_.hidden_size),
          norm("rms_ffn_w", config_.hidden_size),
          config_.qk_norm ? norm("q_norm", config_.head_dim) : TensorView<const T, 1>{},
          config_.qk_norm ? norm("k_norm", config_.head_dim) : TensorView<const T, 1>{}};

      if (pack_qkv_dense[index] || pack_qkv_awq[index]) {
        layer.qkv = make_packed_linear(layer.q, q_width + 2 * kv_width, pack_qkv_bias[index]);
      }
      if (pack_gu_dense[index] || pack_gu_awq[index]) {
        layer.gate_up =
            make_packed_linear(layer.gate, 2 * config_.intermediate_size, pack_gu_bias[index]);
      }
      layers_.push_back(std::move(layer));
    }
  }

  void initialize_rope() {
    if (config_.max_position_embeddings > std::numeric_limits<size_t>::max() / config_.head_dim ||
        config_.max_position_embeddings * config_.head_dim >
            std::numeric_limits<size_t>::max() / sizeof(float)) {
      throw std::overflow_error("Qwen3 RoPE storage size overflow");
    }
    std::vector<float> values(config_.max_position_embeddings * config_.head_dim);
    for (size_t pos = 0; pos < config_.max_position_embeddings; ++pos) {
      for (size_t i = 0; i < config_.head_dim / 2; ++i) {
        const float frequency =
            1.0f / std::pow(config_.rope_theta,
                            2.0f * static_cast<float>(i) / static_cast<float>(config_.head_dim));
        const float angle = static_cast<float>(pos) * frequency;
        const size_t index = pos * config_.head_dim + 2 * i;
        values[index] = std::sin(angle);
        values[index + 1] = std::cos(angle);
      }
    }
    rope_storage_.reserve(values.size() * sizeof(float));
    auto* output = rope_storage_.template ptr_at<float>(0);
    const auto status =
        cudaMemcpy(output, values.data(), values.size() * sizeof(float), cudaMemcpyHostToDevice);
    if (status != cudaSuccess) throw std::runtime_error("Failed to prepare Qwen3 RoPE cache");
    rope_sin_cos_cache_ = Tensor<float>::from_external_buffer(
        output, {config_.max_position_embeddings, config_.head_dim}, Device::CUDA);
    rope_view_ = borrow_tensor_view<2>(static_cast<const Tensor<float>&>(rope_sin_cos_cache_));
  }

  const Qwen3Config config_;
  const int cuda_device_id_ = current_cuda_device();
  bool tied_output_weight_ = false;
  CudaWorkspaceArena weight_storage_;
  CudaWorkspaceArena rope_storage_;
  Parameters params_;
  IntegerParameters qweight_params_;
  Parameters scales_params_;
  IntegerParameters qzeros_params_;
  Tensor<float> rope_sin_cos_cache_;
  std::vector<Layer> layers_;
  std::optional<PreparedLinear<T>> output_weight_;
  TensorView<const T, 2> embedding_view_{};
  TensorView<const T, 1> output_norm_view_{};
  TensorView<const float, 2> rope_view_{};
};
