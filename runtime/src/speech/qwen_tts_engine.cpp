#include "speech/qwen_tts_engine.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

#include "checkpoint/json_min.hpp"
#include "checkpoint/safetensors_loader.hpp"
#include "common.hpp"
#include "operators/cuda/direct.hpp"
#include "operators/cuda/random.hpp"

namespace edge_infer::speech {
namespace {

size_t align256(size_t n) { return (n + 255U) & ~size_t(255U); }

std::string to_lower_copy(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return s;
}

QwenTtsConfig parse_tts_config(const checkpoint::JsonValue& root) {
  QwenTtsConfig cfg;
  if (root.contains("tts_bos_token_id"))
    cfg.tts_bos_token_id = static_cast<uint32_t>(root.at("tts_bos_token_id").as_int("tts_bos_token_id"));
  if (root.contains("tts_eos_token_id"))
    cfg.tts_eos_token_id = static_cast<uint32_t>(root.at("tts_eos_token_id").as_int("tts_eos_token_id"));
  if (root.contains("tts_pad_token_id"))
    cfg.tts_pad_token_id = static_cast<uint32_t>(root.at("tts_pad_token_id").as_int("tts_pad_token_id"));
  if (root.contains("tts_model_type"))
    cfg.tts_model_type = root.at("tts_model_type").as_string("tts_model_type");
  if (root.contains("tts_model_size"))
    cfg.tts_model_size = root.at("tts_model_size").as_string("tts_model_size");

  const auto& tk = root.at("talker_config");
  cfg.text_vocab_size = static_cast<size_t>(tk.at("text_vocab_size").as_int("text_vocab_size"));
  cfg.text_hidden_size = static_cast<size_t>(tk.at("text_hidden_size").as_int("text_hidden_size"));
  cfg.talker_vocab_size = static_cast<size_t>(tk.at("vocab_size").as_int("vocab_size"));
  cfg.talker_hidden_size = static_cast<size_t>(tk.at("hidden_size").as_int("hidden_size"));
  cfg.talker_num_layers = static_cast<size_t>(tk.at("num_hidden_layers").as_int("num_hidden_layers"));
  cfg.talker_num_heads = static_cast<size_t>(tk.at("num_attention_heads").as_int("num_attention_heads"));
  cfg.talker_num_kv_heads = static_cast<size_t>(tk.at("num_key_value_heads").as_int("num_key_value_heads"));
  cfg.talker_head_dim = tk.contains("head_dim")
                            ? static_cast<size_t>(tk.at("head_dim").as_int("head_dim"))
                            : cfg.talker_hidden_size / cfg.talker_num_heads;
  cfg.talker_intermediate_size =
      static_cast<size_t>(tk.at("intermediate_size").as_int("intermediate_size"));
  cfg.talker_max_position_embeddings =
      static_cast<size_t>(tk.at("max_position_embeddings").as_int("max_position_embeddings"));
  cfg.talker_rms_norm_eps = static_cast<float>(tk.at("rms_norm_eps").as_number("rms_norm_eps"));
  cfg.talker_rope_theta =
      tk.contains("rope_theta") ? static_cast<float>(tk.at("rope_theta").as_number("rope_theta"))
                                : 1000000.0f;
  cfg.num_code_groups = static_cast<size_t>(tk.at("num_code_groups").as_int("num_code_groups"));

  if (tk.contains("rope_scaling") && tk.at("rope_scaling").is_object()) {
    const auto& rs = tk.at("rope_scaling");
    if (rs.contains("mrope_section") && rs.at("mrope_section").is_array()) {
      const auto& arr = rs.at("mrope_section").as_array("mrope_section");
      if (arr.size() != 3) throw std::invalid_argument("mrope_section must have 3 elements");
      for (size_t i = 0; i < 3; ++i) cfg.mrope_sections[i] = static_cast<int>(arr[i].as_int("mrope_section"));
    }
    if (rs.contains("interleaved") && rs.at("interleaved").is_bool()) {
      cfg.mrope_interleaved = rs.at("interleaved").as_bool("interleaved");
    }
  }

  cfg.codec_pad_id = static_cast<uint32_t>(tk.at("codec_pad_id").as_int("codec_pad_id"));
  cfg.codec_bos_id = static_cast<uint32_t>(tk.at("codec_bos_id").as_int("codec_bos_id"));
  cfg.codec_eos_token_id =
      static_cast<uint32_t>(tk.at("codec_eos_token_id").as_int("codec_eos_token_id"));
  cfg.codec_think_id = static_cast<uint32_t>(tk.at("codec_think_id").as_int("codec_think_id"));
  cfg.codec_nothink_id = static_cast<uint32_t>(tk.at("codec_nothink_id").as_int("codec_nothink_id"));
  cfg.codec_think_bos_id =
      static_cast<uint32_t>(tk.at("codec_think_bos_id").as_int("codec_think_bos_id"));
  cfg.codec_think_eos_id =
      static_cast<uint32_t>(tk.at("codec_think_eos_id").as_int("codec_think_eos_id"));

  if (tk.contains("spk_id") && tk.at("spk_id").is_object()) {
    for (const auto& [name, val] : tk.at("spk_id").as_object("spk_id")) {
      cfg.spk_id[to_lower_copy(name)] = static_cast<uint32_t>(val.as_int("spk_id"));
    }
  }
  if (tk.contains("spk_is_dialect") && tk.at("spk_is_dialect").is_object()) {
    for (const auto& [name, val] : tk.at("spk_is_dialect").as_object("spk_is_dialect")) {
      if (val.is_string()) {
        cfg.spk_is_dialect[to_lower_copy(name)] = to_lower_copy(val.as_string("spk_is_dialect"));
      }
    }
  }
  if (tk.contains("codec_language_id") && tk.at("codec_language_id").is_object()) {
    for (const auto& [name, val] : tk.at("codec_language_id").as_object("codec_language_id")) {
      cfg.codec_language_id[to_lower_copy(name)] =
          static_cast<uint32_t>(val.as_int("codec_language_id"));
    }
  }

  const auto& cp = tk.at("code_predictor_config");
  cfg.cp_vocab_size = static_cast<size_t>(cp.at("vocab_size").as_int("vocab_size"));
  cfg.cp_hidden_size = static_cast<size_t>(cp.at("hidden_size").as_int("hidden_size"));
  cfg.cp_num_layers = static_cast<size_t>(cp.at("num_hidden_layers").as_int("num_hidden_layers"));
  cfg.cp_num_heads = static_cast<size_t>(cp.at("num_attention_heads").as_int("num_attention_heads"));
  cfg.cp_num_kv_heads =
      static_cast<size_t>(cp.at("num_key_value_heads").as_int("num_key_value_heads"));
  cfg.cp_head_dim = cp.contains("head_dim")
                        ? static_cast<size_t>(cp.at("head_dim").as_int("head_dim"))
                        : cfg.cp_hidden_size / cfg.cp_num_heads;
  cfg.cp_intermediate_size =
      static_cast<size_t>(cp.at("intermediate_size").as_int("intermediate_size"));
  cfg.cp_rms_norm_eps = static_cast<float>(cp.at("rms_norm_eps").as_number("rms_norm_eps"));
  cfg.cp_rope_theta =
      cp.contains("rope_theta") ? static_cast<float>(cp.at("rope_theta").as_number("rope_theta"))
                                : 1000000.0f;

  if (cfg.num_code_groups < 2 || cfg.num_code_groups > 32) {
    throw std::invalid_argument("Unsupported num_code_groups in Qwen3-TTS config");
  }
  if (cfg.cp_hidden_size != cfg.talker_hidden_size) {
    throw std::invalid_argument(
        "QwenTtsModel currently supports equal talker and code_predictor hidden_size (0.6B)");
  }
  return cfg;
}

void load_transformer_layers(const checkpoint::SafetensorsArchive& archive,
                             const std::string& prefix, size_t n_layers,
                             Qwen3Model<__nv_bfloat16>::Parameters& out) {
  for (size_t i = 0; i < n_layers; ++i) {
    const std::string s = std::to_string(i);
    const std::string lp = prefix + "layers." + s + ".";
    out.emplace("rms_att_w" + s, archive.load_bf16(lp + "input_layernorm.weight"));
    out.emplace("rms_ffn_w" + s, archive.load_bf16(lp + "post_attention_layernorm.weight"));
    out.emplace("q_norm" + s, archive.load_bf16(lp + "self_attn.q_norm.weight"));
    out.emplace("k_norm" + s, archive.load_bf16(lp + "self_attn.k_norm.weight"));
    out.emplace("wq" + s, archive.load_bf16(lp + "self_attn.q_proj.weight").transpose(0, 1));
    out.emplace("wk" + s, archive.load_bf16(lp + "self_attn.k_proj.weight").transpose(0, 1));
    out.emplace("wv" + s, archive.load_bf16(lp + "self_attn.v_proj.weight").transpose(0, 1));
    out.emplace("wo" + s, archive.load_bf16(lp + "self_attn.o_proj.weight").transpose(0, 1));
    out.emplace("w_gate" + s, archive.load_bf16(lp + "mlp.gate_proj.weight").transpose(0, 1));
    out.emplace("w_up" + s, archive.load_bf16(lp + "mlp.up_proj.weight").transpose(0, 1));
    out.emplace("w_down" + s, archive.load_bf16(lp + "mlp.down_proj.weight").transpose(0, 1));
  }
}

void copy_h2d_bf16(const Tensor<__nv_bfloat16>& src, __nv_bfloat16* dst) {
  if (!src.is_contiguous()) throw std::invalid_argument("Expected contiguous BF16 tensor");
  CUDA_CHECK(cudaMemcpy(dst, src.data_ptr(), src.numel() * sizeof(__nv_bfloat16),
                        cudaMemcpyHostToDevice));
}

}  // namespace

QwenTtsModel::~QwenTtsModel() {
  int prev = cuda_device_id_;
  cudaGetDevice(&prev);
  if (prev != cuda_device_id_) cudaSetDevice(cuda_device_id_);
  conditioner_.reset();
  talker_.reset();
  code_predictor_.reset();
  extra_weight_storage_.release();
  if (prev != cuda_device_id_) cudaSetDevice(prev);
}

size_t QwenTtsModel::weight_storage_bytes() const noexcept {
  size_t total = extra_weight_storage_.capacity_bytes();
  if (talker_) total += talker_->weight_storage_bytes();
  if (code_predictor_) total += code_predictor_->weight_storage_bytes();
  return total;
}

TensorView<const __nv_bfloat16, 2> QwenTtsModel::cp_codec_embedding(size_t g) const {
  if (g >= cp_codec_embeddings_.size())
    throw std::out_of_range("Code predictor codec embedding index out of range");
  return cp_codec_embeddings_[g];
}

const PreparedLinear<__nv_bfloat16>& QwenTtsModel::cp_lm_head(size_t g) const {
  if (g >= cp_lm_heads_.size())
    throw std::out_of_range("Code predictor lm_head index out of range");
  return cp_lm_heads_[g];
}

std::vector<std::string> QwenTtsModel::supported_speakers() const {
  std::vector<std::string> out;
  out.reserve(config_.spk_id.size());
  for (const auto& [k, _] : config_.spk_id) out.push_back(k);
  std::sort(out.begin(), out.end());
  return out;
}

std::vector<std::string> QwenTtsModel::supported_languages() const {
  std::vector<std::string> out{"auto"};
  for (const auto& [k, _] : config_.codec_language_id) {
    if (k.find("dialect") == std::string::npos) out.push_back(k);
  }
  std::sort(out.begin() + 1, out.end());
  return out;
}

std::shared_ptr<QwenTtsModel> QwenTtsModel::from_pretrained(const std::string& directory,
                                                            size_t max_talker_positions) {
  auto m = std::shared_ptr<QwenTtsModel>(new QwenTtsModel());
  CUDA_CHECK(cudaGetDevice(&m->cuda_device_id_));
  const auto cfg_json = checkpoint::load_config_json(directory);
  m->config_ = parse_tts_config(cfg_json);
  const auto& c = m->config_;

  checkpoint::SafetensorsArchive archive(directory);
  if (archive.contains("talker.code_predictor.small_to_mtp_projection.weight")) {
    throw std::invalid_argument(
        "small_to_mtp_projection checkpoints are not supported by this 0.6B path yet");
  }

  // Keep the 622 MB text_embedding table zero-copy mmap-resident on host!
  m->host_text_embedding_ = archive.load_bf16("talker.model.text_embedding.weight");
  if (m->host_text_embedding_.sizes() != std::vector<size_t>{c.text_vocab_size, c.text_hidden_size}) {
    throw std::invalid_argument("talker.model.text_embedding.weight shape mismatch");
  }

  // 1. Build Talker Qwen3Model (28L, fused QKV & GateUp, explicit head_dim=128).
  const size_t talker_max_pos =
      std::min(c.talker_max_position_embeddings, std::max<size_t>(max_talker_positions, 64));
  ModelConfig tk_cfg{
      {"vocab_size", static_cast<double>(c.talker_vocab_size)},
      {"hidden_size", static_cast<double>(c.talker_hidden_size)},
      {"intermediate_size", static_cast<double>(c.talker_intermediate_size)},
      {"n_layers", static_cast<double>(c.talker_num_layers)},
      {"n_heads", static_cast<double>(c.talker_num_heads)},
      {"n_kv_heads", static_cast<double>(c.talker_num_kv_heads)},
      {"head_dim", static_cast<double>(c.talker_head_dim)},
      {"max_position_embeddings", static_cast<double>(talker_max_pos)},
      {"bos_token_id", static_cast<double>(c.codec_bos_id)},
      {"eos_token_id", static_cast<double>(c.codec_eos_token_id)},
      {"rms_norm_eps", static_cast<double>(c.talker_rms_norm_eps)},
      {"rope_theta", static_cast<double>(c.talker_rope_theta)},
      {"qk_norm", 1.0},
  };
  Qwen3Model<__nv_bfloat16>::Parameters tk_params;
  tk_params.emplace("token_embeddings.weight",
                    archive.load_bf16("talker.model.codec_embedding.weight"));
  tk_params.emplace("lm_head", archive.load_bf16("talker.codec_head.weight").transpose(0, 1));
  tk_params.emplace("rms_out_w", archive.load_bf16("talker.model.norm.weight"));
  load_transformer_layers(archive, "talker.model.", c.talker_num_layers, tk_params);
  m->talker_ = std::make_shared<Qwen3Model<__nv_bfloat16>>(tk_params, tk_cfg);

  // 2. Build Code Predictor Qwen3Model (5L, fused QKV & GateUp, max_pos=64).
  // Share group-0 codec_embedding and lm_head cleanly inside code_predictor_ to avoid duplicate VRAM.
  ModelConfig cp_cfg{
      {"vocab_size", static_cast<double>(c.cp_vocab_size)},
      {"hidden_size", static_cast<double>(c.cp_hidden_size)},
      {"intermediate_size", static_cast<double>(c.cp_intermediate_size)},
      {"n_layers", static_cast<double>(c.cp_num_layers)},
      {"n_heads", static_cast<double>(c.cp_num_heads)},
      {"n_kv_heads", static_cast<double>(c.cp_num_kv_heads)},
      {"head_dim", static_cast<double>(c.cp_head_dim)},
      {"max_position_embeddings", 64.0},
      {"bos_token_id", 0.0},
      {"eos_token_id", 0.0},
      {"rms_norm_eps", static_cast<double>(c.cp_rms_norm_eps)},
      {"rope_theta", static_cast<double>(c.cp_rope_theta)},
      {"qk_norm", 1.0},
  };
  Qwen3Model<__nv_bfloat16>::Parameters cp_params;
  cp_params.emplace("token_embeddings.weight",
                    archive.load_bf16("talker.code_predictor.model.codec_embedding.0.weight"));
  cp_params.emplace("lm_head",
                    archive.load_bf16("talker.code_predictor.lm_head.0.weight").transpose(0, 1));
  cp_params.emplace("rms_out_w", archive.load_bf16("talker.code_predictor.model.norm.weight"));
  load_transformer_layers(archive, "talker.code_predictor.model.", c.cp_num_layers, cp_params);
  m->code_predictor_ = std::make_shared<Qwen3Model<__nv_bfloat16>>(cp_params, cp_cfg);

  // 3. Allocate one contiguous GPU arena for text_projection + residual embeddings/heads[1..14]
  //    + table pointer array + pre-projected [tts_bos, tts_eos, tts_pad].
  const size_t n_res = c.num_code_groups - 1;  // 15
  const auto fc1_w = archive.load_bf16("talker.text_projection.linear_fc1.weight");
  const auto fc1_b = archive.load_bf16("talker.text_projection.linear_fc1.bias");
  const auto fc2_w = archive.load_bf16("talker.text_projection.linear_fc2.weight");
  const auto fc2_b = archive.load_bf16("talker.text_projection.linear_fc2.bias");

  const size_t embed_bytes = c.cp_vocab_size * c.talker_hidden_size * sizeof(__nv_bfloat16);
  const size_t head_bytes = c.cp_vocab_size * c.cp_hidden_size * sizeof(__nv_bfloat16);

  size_t total_extra = 0;
  const size_t off_fc1_w = total_extra;
  total_extra += align256(fc1_w.numel() * sizeof(__nv_bfloat16));
  const size_t off_fc1_b = total_extra;
  total_extra += align256(fc1_b.numel() * sizeof(__nv_bfloat16));
  const size_t off_fc2_w = total_extra;
  total_extra += align256(fc2_w.numel() * sizeof(__nv_bfloat16));
  const size_t off_fc2_b = total_extra;
  total_extra += align256(fc2_b.numel() * sizeof(__nv_bfloat16));

  std::vector<size_t> off_cp_emb(n_res, 0);
  std::vector<size_t> off_cp_head(n_res, 0);
  for (size_t g = 1; g < n_res; ++g) {
    off_cp_emb[g] = total_extra;
    total_extra += align256(embed_bytes);
    off_cp_head[g] = total_extra;
    total_extra += align256(head_bytes);
  }
  const size_t off_ptrs = total_extra;
  total_extra += align256(c.num_code_groups * sizeof(const __nv_bfloat16*));
  const size_t off_specials = total_extra;
  total_extra += align256(3 * c.talker_hidden_size * sizeof(__nv_bfloat16));

  m->extra_weight_storage_.reserve(total_extra);
  auto* d_fc1_w = m->extra_weight_storage_.ptr_at<__nv_bfloat16>(off_fc1_w);
  auto* d_fc1_b = m->extra_weight_storage_.ptr_at<__nv_bfloat16>(off_fc1_b);
  auto* d_fc2_w = m->extra_weight_storage_.ptr_at<__nv_bfloat16>(off_fc2_w);
  auto* d_fc2_b = m->extra_weight_storage_.ptr_at<__nv_bfloat16>(off_fc2_b);
  copy_h2d_bf16(fc1_w, d_fc1_w);
  copy_h2d_bf16(fc1_b, d_fc1_b);
  copy_h2d_bf16(fc2_w, d_fc2_w);
  copy_h2d_bf16(fc2_b, d_fc2_b);

  m->cp_codec_embeddings_.resize(n_res);
  m->cp_lm_heads_.resize(n_res);
  m->cp_codec_embeddings_[0] = m->code_predictor_->embedding_view();
  m->cp_lm_heads_[0] = m->code_predictor_->output_weight();

  for (size_t g = 1; g < n_res; ++g) {
    const std::string gs = std::to_string(g);
    auto emb_t = archive.load_bf16("talker.code_predictor.model.codec_embedding." + gs + ".weight");
    auto head_t = archive.load_bf16("talker.code_predictor.lm_head." + gs + ".weight");
    if (emb_t.sizes() != std::vector<size_t>{c.cp_vocab_size, c.talker_hidden_size} ||
        head_t.sizes() != std::vector<size_t>{c.cp_vocab_size, c.cp_hidden_size}) {
      throw std::invalid_argument("Code predictor embedding/head shape mismatch at group " + gs);
    }
    auto* d_emb = m->extra_weight_storage_.ptr_at<__nv_bfloat16>(off_cp_emb[g]);
    auto* d_head = m->extra_weight_storage_.ptr_at<__nv_bfloat16>(off_cp_head[g]);
    copy_h2d_bf16(emb_t, d_emb);
    copy_h2d_bf16(head_t, d_head);
    m->cp_codec_embeddings_[g] =
        TensorView<const __nv_bfloat16, 2>{d_emb, {c.cp_vocab_size, c.talker_hidden_size},
                                           {c.talker_hidden_size, 1}};
    // Physical [out=cp_vocab_size, in=cp_hidden_size] -> transposed view [in, out] for CUBLAS_OP_T.
    TensorView<const __nv_bfloat16, 2> head_view{
        d_head, {c.cp_hidden_size, c.cp_vocab_size}, {1, c.cp_hidden_size}};
    m->cp_lm_heads_[g].quantized = false;
    m->cp_lm_heads_[g].dense = op::cuda::prepare_dense<__nv_bfloat16>(head_view);
  }

  // Build conditioner & device array of all 16 codec table pointers.
  m->codec_tables_host_.resize(c.num_code_groups);
  std::vector<const __nv_bfloat16*> host_ptrs(c.num_code_groups);
  const auto tk_emb = m->talker_->embedding_view();
  m->codec_tables_host_[0] = {{tk_emb.data, tk_emb.numel()}, c.talker_vocab_size};
  host_ptrs[0] = tk_emb.data;
  for (size_t g = 0; g < n_res; ++g) {
    const auto v = m->cp_codec_embeddings_[g];
    m->codec_tables_host_[g + 1] = {{v.data, v.numel()}, c.cp_vocab_size};
    host_ptrs[g + 1] = v.data;
  }
  auto** d_ptrs = m->extra_weight_storage_.ptr_at<const __nv_bfloat16*>(off_ptrs);
  CUDA_CHECK(cudaMemcpy(d_ptrs, host_ptrs.data(),
                        c.num_code_groups * sizeof(const __nv_bfloat16*), cudaMemcpyHostToDevice));
  m->all_codec_tables_dev_ = d_ptrs;

  QwenTtsConditioningConfig cond_cfg{
      c.text_hidden_size, c.text_hidden_size, c.talker_hidden_size, c.num_code_groups};
  QwenTtsConditioningWeights<__nv_bfloat16> cond_w{
      {d_fc1_w, fc1_w.numel()},
      {d_fc1_b, fc1_b.numel()},
      {d_fc2_w, fc2_w.numel()},
      {d_fc2_b, fc2_b.numel()},
      {m->codec_tables_host_.data(), m->codec_tables_host_.size()},
  };
  m->conditioner_ = std::make_unique<QwenTtsConditioner<__nv_bfloat16>>(cond_cfg, cond_w);

  // Pre-project [tts_bos_token_id, tts_eos_token_id, tts_pad_token_id] once on GPU.
  auto* d_specials = m->extra_weight_storage_.ptr_at<__nv_bfloat16>(off_specials);
  {
    const uint32_t special_ids[3] = {c.tts_bos_token_id, c.tts_eos_token_id, c.tts_pad_token_id};
    std::vector<__nv_bfloat16> h_rows(3 * c.text_hidden_size);
    const auto* base = m->host_text_embedding_.data_ptr();
    for (int i = 0; i < 3; ++i) {
      if (special_ids[i] >= c.text_vocab_size)
        throw std::invalid_argument("Special TTS text token ID exceeds text_vocab_size");
      std::memcpy(h_rows.data() + i * c.text_hidden_size,
                  base + static_cast<size_t>(special_ids[i]) * c.text_hidden_size,
                  c.text_hidden_size * sizeof(__nv_bfloat16));
    }
    CudaWorkspaceArena tmp;
    const size_t in_bytes = align256(3 * c.text_hidden_size * sizeof(__nv_bfloat16));
    const size_t hid_bytes = align256(3 * c.text_hidden_size * sizeof(__nv_bfloat16));
    const size_t acc_bytes =
        align256(3 * std::max(c.text_hidden_size, c.talker_hidden_size) * sizeof(float));
    tmp.reserve(in_bytes + hid_bytes + acc_bytes);
    auto* d_in = tmp.ptr_at<__nv_bfloat16>(0);
    auto* d_hid = tmp.ptr_at<__nv_bfloat16>(in_bytes);
    auto* d_acc = tmp.ptr_at<float>(in_bytes + hid_bytes);
    CUDA_CHECK(cudaMemcpy(d_in, h_rows.data(), 3 * c.text_hidden_size * sizeof(__nv_bfloat16),
                          cudaMemcpyHostToDevice));
    cublasHandle_t handle = nullptr;
    CUBLAS_CHECK(cublasCreate(&handle));
    try {
      m->conditioner_->project_text(
          {d_in, 3 * c.text_hidden_size}, {d_specials, 3 * c.talker_hidden_size},
          {d_hid, 3 * c.text_hidden_size},
          {d_acc, 3 * std::max(c.text_hidden_size, c.talker_hidden_size)}, 3, handle, nullptr);
      CUDA_CHECK(cudaDeviceSynchronize());
    } catch (...) {
      cublasDestroy(handle);
      throw;
    }
    cublasDestroy(handle);
  }
  m->tts_bos_embed_dev_ = d_specials;
  m->tts_eos_embed_dev_ = d_specials + c.talker_hidden_size;
  m->tts_pad_embed_dev_ = d_specials + 2 * c.talker_hidden_size;

  return m;
}

// ============================================================================
// QwenTtsSession
// ============================================================================

QwenTtsSession::QwenTtsSession(std::shared_ptr<const QwenTtsModel> model, size_t max_context_tokens,
                               bool enable_graph)
    : model_(std::move(model)),
      max_context_tokens_(max_context_tokens),
      use_cuda_graph_(enable_graph),
      talker_cache_(model_ ? model_->config().talker_num_layers : 1,
                    std::max<size_t>(max_context_tokens, 16),
                    model_ ? model_->config().talker_num_kv_heads * model_->config().talker_head_dim
                           : 128,
                    Device::CUDA),
      cp_cache_(model_ ? model_->config().cp_num_layers : 1, 32,
                model_ ? model_->config().cp_num_kv_heads * model_->config().cp_head_dim : 128,
                Device::CUDA) {
  if (!model_) throw std::invalid_argument("QwenTtsSession requires a QwenTtsModel");
  if (max_context_tokens_ < 16 ||
      max_context_tokens_ > model_->talker().config().max_position_embeddings) {
    throw std::invalid_argument("QwenTtsSession capacity out of Talker model range");
  }
  try {
    initialize();
  } catch (...) {
    release();
    throw;
  }
}

QwenTtsSession::~QwenTtsSession() { release(); }

void QwenTtsSession::initialize() {
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  if (dev != model_->cuda_device_id()) {
    throw std::invalid_argument("QwenTtsSession must be created on its model CUDA device");
  }
  CUDA_CHECK(cudaStreamCreateWithFlags(&context_.stream, cudaStreamNonBlocking));
  CUBLAS_CHECK(cublasCreate(&context_.handle));
  context_ = op::cuda::prepare_execution_context(context_.handle, context_.stream);
  op::cuda::bind_execution_context(context_);

  const auto& tk_cfg = model_->talker().config();
  const auto& cp_cfg = model_->code_predictor().config();

  talker_decode_plan_ = plan_decoder_workspace<__nv_bfloat16>(tk_cfg, 1, DecoderOutput::Logits);
  talker_decode_buf_ =
      resolve_decoder_buffers<__nv_bfloat16>(tk_cfg, 1, talker_decode_plan_, talker_decode_ws_);

  cp_prefill_plan_ = plan_decoder_workspace<__nv_bfloat16>(cp_cfg, 2, DecoderOutput::Hidden);
  cp_prefill_buf_ =
      resolve_decoder_buffers<__nv_bfloat16>(cp_cfg, 2, cp_prefill_plan_, cp_prefill_ws_);

  cp_decode_plan_ = plan_decoder_workspace<__nv_bfloat16>(cp_cfg, 1, DecoderOutput::Hidden);
  cp_decode_buf_ =
      resolve_decoder_buffers<__nv_bfloat16>(cp_cfg, 1, cp_decode_plan_, cp_decode_ws_);

  talker_sampling_plan_ = op::cuda::prepare_sampling(context_, tk_cfg.vocab_size);
  cp_sampling_plan_ = op::cuda::prepare_sampling(context_, cp_cfg.vocab_size);

  // Lay out all session auxiliary buffers inside a single CUDA arena.
  size_t off = 0;
  const size_t off_tk_samp = off;
  off += align256(talker_sampling_plan_.total_bytes);
  const size_t off_cp_samp = off;
  off += align256(cp_sampling_plan_.total_bytes);
  const size_t off_past_hidden = off;
  off += align256(tk_cfg.hidden_size * sizeof(__nv_bfloat16));
  const size_t off_tk_in = off;
  off += align256(tk_cfg.hidden_size * sizeof(__nv_bfloat16));
  const size_t off_cp_in = off;
  off += align256(cp_cfg.hidden_size * sizeof(__nv_bfloat16));
  const size_t off_cp_logits = off;
  off += align256(cp_cfg.vocab_size * sizeof(__nv_bfloat16));
  const size_t off_frame_codes = off;
  off += align256(32 * sizeof(uint32_t));
  const size_t off_next_c0 = off;
  off += align256(sizeof(uint32_t));
  const size_t off_history = off;
  off += align256(max_context_tokens_ * sizeof(uint32_t));
  const size_t off_prob = off;
  off += align256(sizeof(float));
  const size_t off_rng_tk = off;
  off += align256(sizeof(curandState));
  const size_t off_rng_cp = off;
  off += align256(sizeof(curandState));

  const size_t off_tk_off = off;
  off += align256(sizeof(size_t));
  const size_t off_tk_len = off;
  off += align256(sizeof(int));
  const size_t off_tk_pp = off;
  off += align256(sizeof(int));
  const size_t off_tk_br = off;
  off += align256(5 * sizeof(float*));

  const size_t off_cp_off = off;
  off += align256(sizeof(size_t));
  const size_t off_cp_len = off;
  off += align256(sizeof(int));
  const size_t off_cp_pp = off;
  off += align256(sizeof(int));
  const size_t off_cp_br = off;
  off += align256(5 * sizeof(float*));
  const size_t off_cp_const_off = off;
  off += align256(32 * sizeof(size_t));
  const size_t off_cp_const_len = off;
  off += align256(32 * sizeof(int));

  aux_storage_.reserve(off);
  talker_sampling_scratch_ = {aux_storage_.ptr_at<unsigned char>(off_tk_samp),
                              {talker_sampling_plan_.total_bytes},
                              {1}};
  cp_sampling_scratch_ = {aux_storage_.ptr_at<unsigned char>(off_cp_samp),
                          {cp_sampling_plan_.total_bytes},
                          {1}};
  past_hidden_dev_ = aux_storage_.ptr_at<__nv_bfloat16>(off_past_hidden);
  talker_graph_input_dev_ = aux_storage_.ptr_at<__nv_bfloat16>(off_tk_in);
  cp_graph_input_dev_ = aux_storage_.ptr_at<__nv_bfloat16>(off_cp_in);
  cp_logits_dev_ = aux_storage_.ptr_at<__nv_bfloat16>(off_cp_logits);
  frame_codes_dev_ = aux_storage_.ptr_at<uint32_t>(off_frame_codes);
  next_c0_dev_ = aux_storage_.ptr_at<uint32_t>(off_next_c0);
  history_dev_ = aux_storage_.ptr_at<uint32_t>(off_history);
  dummy_prob_dev_ = aux_storage_.ptr_at<float>(off_prob);
  rng_talker_dev_ = aux_storage_.ptr_at<curandState>(off_rng_tk);
  rng_cp_dev_ = aux_storage_.ptr_at<curandState>(off_rng_cp);

  talker_dev_offset_ = aux_storage_.ptr_at<size_t>(off_tk_off);
  talker_dev_length_ = aux_storage_.ptr_at<int>(off_tk_len);
  talker_dev_pingpong_ = aux_storage_.ptr_at<int>(off_tk_pp);
  talker_graph_branches_ = aux_storage_.ptr_at<float*>(off_tk_br);

  cp_dev_offset_ = aux_storage_.ptr_at<size_t>(off_cp_off);
  cp_dev_length_ = aux_storage_.ptr_at<int>(off_cp_len);
  cp_dev_pingpong_ = aux_storage_.ptr_at<int>(off_cp_pp);
  cp_graph_branches_ = aux_storage_.ptr_at<float*>(off_cp_br);
  cp_const_offsets_dev_ = aux_storage_.ptr_at<size_t>(off_cp_const_off);
  cp_const_lengths_dev_ = aux_storage_.ptr_at<int>(off_cp_const_len);

  CUDA_CHECK(cudaMemsetAsync(talker_dev_pingpong_, 0, sizeof(int), context_.stream));
  CUDA_CHECK(cudaMemsetAsync(cp_dev_pingpong_, 0, sizeof(int), context_.stream));

  float* tk_branches[5];
  for (size_t i = 0; i < 5; ++i) {
    tk_branches[i] =
        talker_decode_buf_.attention_scratch.data + i * tk_cfg.n_heads * (tk_cfg.head_dim + 2);
  }
  CUDA_CHECK(cudaMemcpyAsync(talker_graph_branches_, tk_branches, sizeof(tk_branches),
                             cudaMemcpyHostToDevice, context_.stream));

  float* cp_branches[5];
  for (size_t i = 0; i < 5; ++i) {
    cp_branches[i] =
        cp_decode_buf_.attention_scratch.data + i * cp_cfg.n_heads * (cp_cfg.head_dim + 2);
  }
  CUDA_CHECK(cudaMemcpyAsync(cp_graph_branches_, cp_branches, sizeof(cp_branches),
                             cudaMemcpyHostToDevice, context_.stream));

  // Pre-populate constant position offsets (g + 1) and KV lengths (g + 2) for code predictor steps.
  size_t h_cp_offs[32];
  int h_cp_lens[32];
  for (size_t g = 0; g < 32; ++g) {
    h_cp_offs[g] = g + 1;
    h_cp_lens[g] = static_cast<int>(g + 2);
  }
  CUDA_CHECK(cudaMemcpyAsync(cp_const_offsets_dev_, h_cp_offs, sizeof(h_cp_offs),
                             cudaMemcpyHostToDevice, context_.stream));
  CUDA_CHECK(cudaMemcpyAsync(cp_const_lengths_dev_, h_cp_lens, sizeof(h_cp_lens),
                             cudaMemcpyHostToDevice, context_.stream));

  CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&pinned_), sizeof(PinnedState)));
  new (pinned_) PinnedState{};

  CUDA_CHECK(cudaStreamSynchronize(context_.stream));
}

void QwenTtsSession::release() noexcept {
  if (!model_) return;
  int prev = model_->cuda_device_id();
  cudaGetDevice(&prev);
  if (prev != model_->cuda_device_id()) cudaSetDevice(model_->cuda_device_id());
  if (context_.stream) cudaStreamSynchronize(context_.stream);
  if (talker_graph_exec_) {
    cudaGraphExecDestroy(talker_graph_exec_);
    talker_graph_exec_ = nullptr;
  }
  if (talker_graph_) {
    cudaGraphDestroy(talker_graph_);
    talker_graph_ = nullptr;
  }
  if (cp_graph_exec_) {
    cudaGraphExecDestroy(cp_graph_exec_);
    cp_graph_exec_ = nullptr;
  }
  if (cp_graph_) {
    cudaGraphDestroy(cp_graph_);
    cp_graph_ = nullptr;
  }
  if (pinned_) {
    cudaFreeHost(pinned_);
    pinned_ = nullptr;
  }
  talker_decode_ws_.release();
  talker_prefill_ws_.release();
  cp_prefill_ws_.release();
  cp_decode_ws_.release();
  aux_storage_.release();
  prompt_storage_.release();
  if (context_.handle) {
    cublasDestroy(context_.handle);
    context_.handle = nullptr;
  }
  if (context_.stream) {
    cudaStreamDestroy(context_.stream);
    context_.stream = nullptr;
  }
  if (prev != model_->cuda_device_id()) cudaSetDevice(prev);
}

void QwenTtsSession::set_graph_enabled(bool enabled) {
  CUDA_CHECK(cudaStreamSynchronize(context_.stream));
  use_cuda_graph_ = enabled;
}

void QwenTtsSession::ensure_prefill_capacity(size_t rows) {
  if (talker_prefill_buf_.residual.shape[0] == rows) return;
  const auto plan =
      plan_decoder_workspace<__nv_bfloat16>(model_->talker().config(), rows, DecoderOutput::Hidden);
  talker_prefill_buf_ = resolve_decoder_buffers<__nv_bfloat16>(model_->talker().config(), rows,
                                                               plan, talker_prefill_ws_);
}

void QwenTtsSession::capture_talker_graph() {
  // Capture input copy + 28-layer Talker decode + codec_head projection.
  // Keeping talker_graph_input_dev_ immutable avoids warmup mutating residual in-place.
  const size_t H = model_->talker().config().hidden_size;
  DecoderStep step{0, 0, DecoderMode::Graph, talker_dev_offset_, talker_dev_offset_,
                   talker_dev_length_, talker_dev_pingpong_};
  op::cuda::bind_execution_context(context_);
  CUDA_CHECK(cudaMemcpyAsync(talker_decode_buf_.residual.data, talker_graph_input_dev_,
                             H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, context_.stream));
  auto h = execute_decoder<__nv_bfloat16>(context_, model_->talker(), talker_cache_,
                                          talker_decode_buf_, step, talker_graph_branches_);
  execute_linear<__nv_bfloat16>(context_, h.as_const(), model_->talker().output_weight(),
                                talker_decode_buf_.logits);
  CUDA_CHECK(cudaStreamSynchronize(context_.stream));

  CUDA_CHECK(cudaStreamBeginCapture(context_.stream, cudaStreamCaptureModeThreadLocal));
  bool capturing = true;
  try {
    CUDA_CHECK(cudaMemcpyAsync(talker_decode_buf_.residual.data, talker_graph_input_dev_,
                               H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice,
                               context_.stream));
    auto gh = execute_decoder<__nv_bfloat16>(context_, model_->talker(), talker_cache_,
                                             talker_decode_buf_, step, talker_graph_branches_);
    execute_linear<__nv_bfloat16>(context_, gh.as_const(), model_->talker().output_weight(),
                                  talker_decode_buf_.logits);
    auto st = cudaStreamEndCapture(context_.stream, &talker_graph_);
    capturing = false;
    CUDA_CHECK(st);
    CUDA_CHECK(cudaGraphInstantiate(&talker_graph_exec_, talker_graph_, nullptr, nullptr, 0));
  } catch (...) {
    if (capturing) cudaStreamEndCapture(context_.stream, &talker_graph_);
    if (talker_graph_exec_) {
      cudaGraphExecDestroy(talker_graph_exec_);
      talker_graph_exec_ = nullptr;
    }
    if (talker_graph_) {
      cudaGraphDestroy(talker_graph_);
      talker_graph_ = nullptr;
    }
    throw;
  }
}

void QwenTtsSession::capture_cp_graph() {
  // Capture input copy + 5-layer Code Predictor decode step.
  const size_t H = model_->code_predictor().config().hidden_size;
  DecoderStep step{0, 0, DecoderMode::Graph, cp_dev_offset_, cp_dev_offset_, cp_dev_length_,
                   cp_dev_pingpong_};
  op::cuda::bind_execution_context(context_);
  CUDA_CHECK(cudaMemcpyAsync(cp_decode_buf_.residual.data, cp_graph_input_dev_,
                             H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, context_.stream));
  (void)execute_decoder<__nv_bfloat16>(context_, model_->code_predictor(), cp_cache_,
                                       cp_decode_buf_, step, cp_graph_branches_);
  CUDA_CHECK(cudaStreamSynchronize(context_.stream));

  CUDA_CHECK(cudaStreamBeginCapture(context_.stream, cudaStreamCaptureModeThreadLocal));
  bool capturing = true;
  try {
    CUDA_CHECK(cudaMemcpyAsync(cp_decode_buf_.residual.data, cp_graph_input_dev_,
                               H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice,
                               context_.stream));
    (void)execute_decoder<__nv_bfloat16>(context_, model_->code_predictor(), cp_cache_,
                                         cp_decode_buf_, step, cp_graph_branches_);
    auto st = cudaStreamEndCapture(context_.stream, &cp_graph_);
    capturing = false;
    CUDA_CHECK(st);
    CUDA_CHECK(cudaGraphInstantiate(&cp_graph_exec_, cp_graph_, nullptr, nullptr, 0));
  } catch (...) {
    if (capturing) cudaStreamEndCapture(context_.stream, &cp_graph_);
    if (cp_graph_exec_) {
      cudaGraphExecDestroy(cp_graph_exec_);
      cp_graph_exec_ = nullptr;
    }
    if (cp_graph_) {
      cudaGraphDestroy(cp_graph_);
      cp_graph_ = nullptr;
    }
    throw;
  }
}

void QwenTtsSession::project_host_tokens_to_device(const uint32_t* token_ids, size_t count,
                                                   __nv_bfloat16* device_out) {
  if (count == 0) return;
  const auto& c = model_->config();
  std::vector<__nv_bfloat16> h_gathered(count * c.text_hidden_size);
  const auto* table = model_->host_text_embedding().data_ptr();
  for (size_t i = 0; i < count; ++i) {
    if (token_ids[i] >= c.text_vocab_size) {
      throw std::invalid_argument("Input text token ID exceeds TTS text_vocab_size");
    }
    std::memcpy(h_gathered.data() + i * c.text_hidden_size,
                table + static_cast<size_t>(token_ids[i]) * c.text_hidden_size,
                c.text_hidden_size * sizeof(__nv_bfloat16));
  }
  const size_t in_bytes = align256(count * c.text_hidden_size * sizeof(__nv_bfloat16));
  const size_t hid_bytes = align256(count * c.text_hidden_size * sizeof(__nv_bfloat16));
  const size_t acc_elems = count * std::max(c.text_hidden_size, c.talker_hidden_size);
  const size_t acc_bytes = align256(acc_elems * sizeof(float));
  CudaWorkspaceArena scratch;
  scratch.reserve(in_bytes + hid_bytes + acc_bytes);
  auto* d_in = scratch.ptr_at<__nv_bfloat16>(0);
  auto* d_hid = scratch.ptr_at<__nv_bfloat16>(in_bytes);
  auto* d_acc = scratch.ptr_at<float>(in_bytes + hid_bytes);
  CUDA_CHECK(cudaMemcpyAsync(d_in, h_gathered.data(),
                             count * c.text_hidden_size * sizeof(__nv_bfloat16),
                             cudaMemcpyHostToDevice, context_.stream));
  model_->conditioner().project_text(
      {d_in, count * c.text_hidden_size}, {device_out, count * c.talker_hidden_size},
      {d_hid, count * c.text_hidden_size}, {d_acc, acc_elems}, count, context_.handle,
      context_.stream);
  CUDA_CHECK(cudaStreamSynchronize(context_.stream));
}

QwenTtsResult QwenTtsSession::synthesize_custom_voice(const std::vector<uint32_t>& input_ids,
                                                      const QwenTtsGenerateOptions& options,
                                                      FrameCallback callback) {
  const auto& c = model_->config();
  // Format: "<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"
  // Role prefix = [0..2] (3 tokens), text = [3..N-6] (>=1 token), suffix = [N-5..N-1] (5 tokens).
  if (input_ids.size() < 9) {
    throw std::invalid_argument(
        "CustomVoice input_ids must contain role prefix (3), text (>=1), and suffix (5) tokens");
  }
  const size_t text_len = input_ids.size() - 8;

  // Resolve speaker ID & dialect override (matching official Qwen3TTSForConditionalGeneration).
  const std::string spk_lower = to_lower_copy(options.speaker);
  std::string lang_lower = to_lower_copy(options.language.empty() ? "auto" : options.language);

  bool has_speaker = false;
  uint32_t speaker_token = 0;
  if (!spk_lower.empty()) {
    auto it = c.spk_id.find(spk_lower);
    if (it == c.spk_id.end()) {
      throw std::invalid_argument("Unsupported CustomVoice speaker: " + options.speaker);
    }
    has_speaker = true;
    speaker_token = it->second;
  }

  bool has_language = false;
  uint32_t language_token = 0;
  if (lang_lower != "auto") {
    auto it = c.codec_language_id.find(lang_lower);
    if (it == c.codec_language_id.end()) {
      throw std::invalid_argument("Unsupported CustomVoice language: " + options.language);
    }
    has_language = true;
    language_token = it->second;
  }
  if ((lang_lower == "chinese" || lang_lower == "auto") && has_speaker) {
    auto dit = c.spk_is_dialect.find(spk_lower);
    if (dit != c.spk_is_dialect.end() && !dit->second.empty()) {
      auto lit = c.codec_language_id.find(dit->second);
      if (lit != c.codec_language_id.end()) {
        has_language = true;
        language_token = lit->second;
      }
    }
  }

  // Build codec prefill token list (matching modeling_qwen3_tts.py lines 2145-2172).
  std::vector<uint32_t> codec_prefill_ids;
  if (!has_language) {
    codec_prefill_ids = {c.codec_nothink_id, c.codec_think_bos_id, c.codec_think_eos_id};
  } else {
    codec_prefill_ids = {c.codec_think_id, c.codec_think_bos_id, language_token,
                         c.codec_think_eos_id};
  }
  if (has_speaker) codec_prefill_ids.push_back(speaker_token);
  codec_prefill_ids.push_back(c.codec_pad_id);
  codec_prefill_ids.push_back(c.codec_bos_id);

  const size_t lc = codec_prefill_ids.size();
  const size_t prefill_len = options.non_streaming_mode ? (3 + (lc - 1) + text_len + 2)
                                                        : (3 + (lc - 1) + 1);
  const size_t trailing_len = options.non_streaming_mode ? 0 : text_len;
  if (prefill_len >= max_context_tokens_) {
    throw std::length_error("TTS prompt exceeds session context capacity");
  }

  // Project role prefix [0..2] + text tokens [3..3+text_len-1] in ONE single batched projection!
  const size_t H = c.talker_hidden_size;
  const size_t proj_count = 3 + text_len;
  const size_t proj_bytes = align256(proj_count * H * sizeof(__nv_bfloat16));
  const size_t codec_bytes = align256(lc * H * sizeof(__nv_bfloat16));
  const size_t codec_ids_bytes = align256(lc * sizeof(uint32_t));
  const size_t prefill_bytes = align256(prefill_len * H * sizeof(__nv_bfloat16));
  const size_t trailing_bytes = align256(std::max<size_t>(trailing_len, 1) * H * sizeof(__nv_bfloat16));

  prompt_storage_.reserve(proj_bytes + codec_bytes + codec_ids_bytes + prefill_bytes + trailing_bytes);
  auto* d_proj = prompt_storage_.ptr_at<__nv_bfloat16>(0);
  auto* d_codec = prompt_storage_.ptr_at<__nv_bfloat16>(proj_bytes);
  auto* d_codec_ids = prompt_storage_.ptr_at<uint32_t>(proj_bytes + codec_bytes);
  auto* d_prefill = prompt_storage_.ptr_at<__nv_bfloat16>(proj_bytes + codec_bytes + codec_ids_bytes);
  auto* d_trailing =
      prompt_storage_.ptr_at<__nv_bfloat16>(proj_bytes + codec_bytes + codec_ids_bytes + prefill_bytes);

  project_host_tokens_to_device(input_ids.data(), proj_count, d_proj);

  // Gather codec_prefill_ids from talker.codec_embedding.
  CUDA_CHECK(cudaMemcpyAsync(d_codec_ids, codec_prefill_ids.data(), lc * sizeof(uint32_t),
                             cudaMemcpyHostToDevice, context_.stream));
  op::cuda::gather<__nv_bfloat16>(
      context_, TensorView<const uint32_t, 1>{d_codec_ids, {lc}, {1}},
      model_->talker().embedding_view(),
      TensorView<__nv_bfloat16, 2>{d_codec, {lc, H}, {H, 1}});

  auto copy_row = [&](__nv_bfloat16* dst, const __nv_bfloat16* src) {
    CUDA_CHECK(cudaMemcpyAsync(dst, src, H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice,
                               context_.stream));
  };
  auto add_row = [&](const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out) {
    op::cuda::add<__nv_bfloat16>({a, H}, {b, H}, {out, H}, context_.stream);
  };

  // Rows 0..2: role prefix "<|im_start|>assistant\n"
  CUDA_CHECK(cudaMemcpyAsync(d_prefill, d_proj, 3 * H * sizeof(__nv_bfloat16),
                             cudaMemcpyDeviceToDevice, context_.stream));
  // Rows 3 .. 3 + (lc - 2) - 1: tts_pad + codec[j]
  for (size_t j = 0; j < lc - 2; ++j) {
    add_row(model_->tts_pad_embed_device(), d_codec + j * H, d_prefill + (3 + j) * H);
  }
  // Row 3 + (lc - 2): tts_bos + codec[lc - 2] (codec_pad_id)
  add_row(model_->tts_bos_embed_device(), d_codec + (lc - 2) * H, d_prefill + (3 + lc - 2) * H);

  const __nv_bfloat16* codec_pad_vec = d_codec + (lc - 2) * H;
  const __nv_bfloat16* codec_bos_vec = d_codec + (lc - 1) * H;

  if (options.non_streaming_mode) {
    size_t row = 3 + lc - 1;
    // All text tokens paired with codec_pad
    for (size_t t = 0; t < text_len; ++t, ++row) {
      add_row(d_proj + (3 + t) * H, codec_pad_vec, d_prefill + row * H);
    }
    // tts_eos + codec_pad
    add_row(model_->tts_eos_embed_device(), codec_pad_vec, d_prefill + row * H);
    ++row;
    // tts_pad + codec_bos
    add_row(model_->tts_pad_embed_device(), codec_bos_vec, d_prefill + row * H);
  } else {
    // First text token + codec_bos
    add_row(d_proj + 3 * H, codec_bos_vec, d_prefill + (3 + lc - 1) * H);
    // Trailing text tokens: text[1..text_len-1] followed by tts_eos
    if (text_len > 1) {
      CUDA_CHECK(cudaMemcpyAsync(d_trailing, d_proj + 4 * H,
                                 (text_len - 1) * H * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToDevice, context_.stream));
    }
    copy_row(d_trailing + (text_len - 1) * H, model_->tts_eos_embed_device());
  }

  return run_generation_loop(d_prefill, prefill_len, d_trailing, trailing_len, options,
                             std::move(callback));
}

QwenTtsResult QwenTtsSession::generate_from_embeddings(const __nv_bfloat16* host_prefill_embeds,
                                                       size_t prefill_len,
                                                       const __nv_bfloat16* host_trailing_embeds,
                                                       size_t trailing_len,
                                                       const QwenTtsGenerateOptions& options,
                                                       FrameCallback callback) {
  if (!host_prefill_embeds || prefill_len == 0 || prefill_len >= max_context_tokens_) {
    throw std::invalid_argument("Invalid prefill embedding dimensions for TTS generation");
  }
  const size_t H = model_->config().talker_hidden_size;
  const size_t prefill_bytes = align256(prefill_len * H * sizeof(__nv_bfloat16));
  const size_t trailing_bytes =
      align256(std::max<size_t>(trailing_len, 1) * H * sizeof(__nv_bfloat16));
  prompt_storage_.reserve(prefill_bytes + trailing_bytes);
  auto* d_prefill = prompt_storage_.ptr_at<__nv_bfloat16>(0);
  auto* d_trailing = prompt_storage_.ptr_at<__nv_bfloat16>(prefill_bytes);

  CUDA_CHECK(cudaMemcpyAsync(d_prefill, host_prefill_embeds,
                             prefill_len * H * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice,
                             context_.stream));
  if (trailing_len > 0 && host_trailing_embeds) {
    CUDA_CHECK(cudaMemcpyAsync(d_trailing, host_trailing_embeds,
                               trailing_len * H * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice,
                               context_.stream));
  }
  return run_generation_loop(d_prefill, prefill_len, d_trailing, trailing_len, options,
                             std::move(callback));
}

QwenTtsResult QwenTtsSession::run_generation_loop(const __nv_bfloat16* d_prefill,
                                                  size_t prefill_len,
                                                  const __nv_bfloat16* d_trailing,
                                                  size_t trailing_len,
                                                  const QwenTtsGenerateOptions& options,
                                                  FrameCallback callback) {
  const auto& c = model_->config();
  const auto& tk_cfg = model_->talker().config();
  const auto& cp_cfg = model_->code_predictor().config();
  const size_t H = c.talker_hidden_size;

  const bool tk_greedy = options.temperature <= 0.0f || options.top_k == 1;
  const bool cp_greedy = options.subtalker_temperature <= 0.0f || options.subtalker_top_k == 1;
  op::cuda::validate_sampling_policy(tk_cfg.vocab_size, options.temperature, options.top_p,
                                     options.top_k, !tk_greedy);
  op::cuda::validate_sampling_policy(cp_cfg.vocab_size, options.subtalker_temperature,
                                     options.subtalker_top_p, options.subtalker_top_k, !cp_greedy);
  if (!tk_greedy) op::cuda::init_curand(rng_talker_dev_, options.seed, 0, context_.stream);
  if (!cp_greedy) {
    op::cuda::init_curand(rng_cp_dev_, options.seed ^ 0x9e3779b97f4a7c15ULL, 1, context_.stream);
  }

  const size_t max_frames = std::min(options.max_new_tokens, max_context_tokens_ - prefill_len);
  QwenTtsResult result;
  result.num_codebooks = c.num_code_groups;
  if (max_frames == 0) return result;
  result.codes.reserve(max_frames * c.num_code_groups);

  const uint32_t suppress_begin =
      c.talker_vocab_size > 1024 ? static_cast<uint32_t>(c.talker_vocab_size - 1024) : 0U;
  const uint32_t suppress_end = static_cast<uint32_t>(c.talker_vocab_size);

  // Step 0: Talker Prefill
  auto t_prefill_start = std::chrono::steady_clock::now();
  ensure_prefill_capacity(prefill_len);
  talker_cache_.clear();
  talker_cache_.resize(prefill_len);
  CUDA_CHECK(cudaMemcpyAsync(talker_prefill_buf_.residual.data, d_prefill,
                             prefill_len * H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice,
                             context_.stream));
  op::cuda::bind_execution_context(context_);
  auto prefill_hidden = execute_decoder<__nv_bfloat16>(
      context_, model_->talker(), talker_cache_, talker_prefill_buf_,
      {0, 0, DecoderMode::Prefill});
  CUDA_CHECK(cudaMemcpyAsync(past_hidden_dev_, prefill_hidden.data + (prefill_len - 1) * H,
                             H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice,
                             context_.stream));
  TensorView<const __nv_bfloat16, 2> past_view{past_hidden_dev_, {1, H}, {H, 1}};
  execute_linear<__nv_bfloat16>(context_, past_view, model_->talker().output_weight(),
                                talker_decode_buf_.logits);
  op::cuda::apply_logits_policy<__nv_bfloat16>(
      context_,
      TensorView<__nv_bfloat16, 1>{talker_decode_buf_.logits.data, {tk_cfg.vocab_size}, {1}},
      suppress_begin, suppress_end, c.codec_eos_token_id, (0 < options.min_new_tokens),
      nullptr, 0, 1.0f);
  op::cuda::sample<__nv_bfloat16>(
      context_, talker_decode_buf_.logits.as_const(),
      TensorView<uint32_t, 1>{frame_codes_dev_, {1}, {1}},
      TensorView<float, 1>{dummy_prob_dev_, {1}, {1}}, talker_sampling_scratch_,
      talker_sampling_plan_, options.temperature, options.top_p, options.top_k,
      tk_greedy ? nullptr : rng_talker_dev_);
  CUDA_CHECK(cudaMemcpyAsync(history_dev_, frame_codes_dev_, sizeof(uint32_t),
                             cudaMemcpyDeviceToDevice, context_.stream));
  CUDA_CHECK(cudaMemcpyAsync(&pinned_->next_c0, frame_codes_dev_, sizeof(uint32_t),
                             cudaMemcpyDeviceToHost, context_.stream));
  CUDA_CHECK(cudaStreamSynchronize(context_.stream));
  result.prefill_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_prefill_start)
          .count();
  if (pinned_->next_c0 == c.codec_eos_token_id) {
    result.stopped_by_eos = true;
    return result;
  }

  // Autoregressive Frame Loop (1 stream sync per 80 ms audio frame)
  auto t_decode_start = std::chrono::steady_clock::now();
  const size_t n_res = c.num_code_groups - 1;
  TensorView<__nv_bfloat16, 2> cp_logits_view{
      cp_logits_dev_, {1, cp_cfg.vocab_size}, {cp_cfg.vocab_size, 1}};

  for (size_t frame = 0; frame < max_frames; ++frame) {
    // 1. Code Predictor Prefill: [past_hidden, talker_codec_embed(c0)] -> c1
    cp_cache_.clear();
    cp_cache_.resize(2);
    CUDA_CHECK(cudaMemcpyAsync(cp_prefill_buf_.residual.data, past_hidden_dev_,
                               H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice,
                               context_.stream));
    op::cuda::gather<__nv_bfloat16>(
        context_, TensorView<const uint32_t, 1>{frame_codes_dev_, {1}, {1}},
        model_->talker().embedding_view(),
        TensorView<__nv_bfloat16, 2>{cp_prefill_buf_.residual.data + H, {1, H}, {H, 1}});
    op::cuda::bind_execution_context(context_);
    auto cp_h0 = execute_decoder<__nv_bfloat16>(context_, model_->code_predictor(), cp_cache_,
                                                cp_prefill_buf_, {0, 0, DecoderMode::Prefill});
    TensorView<const __nv_bfloat16, 2> cp_h0_last{cp_h0.data + H, {1, H}, {H, 1}};
    execute_linear<__nv_bfloat16>(context_, cp_h0_last, model_->cp_lm_head(0), cp_logits_view);
    op::cuda::sample<__nv_bfloat16>(
        context_, cp_logits_view.as_const(),
        TensorView<uint32_t, 1>{frame_codes_dev_ + 1, {1}, {1}},
        TensorView<float, 1>{dummy_prob_dev_, {1}, {1}}, cp_sampling_scratch_, cp_sampling_plan_,
        options.subtalker_temperature, options.subtalker_top_p, options.subtalker_top_k,
        cp_greedy ? nullptr : rng_cp_dev_);

    // 2. Code Predictor 14 single-token decode steps (g = 1..14) -> c2..c15
    for (size_t g = 1; g < n_res; ++g) {
      cp_cache_.resize(g + 2);
      op::cuda::gather<__nv_bfloat16>(
          context_, TensorView<const uint32_t, 1>{frame_codes_dev_ + g, {1}, {1}},
          model_->cp_codec_embedding(g - 1),
          use_cuda_graph_
              ? TensorView<__nv_bfloat16, 2>{cp_graph_input_dev_, {1, H}, {H, 1}}
              : cp_decode_buf_.residual);
      if (use_cuda_graph_) {
        CUDA_CHECK(cudaMemcpyAsync(cp_dev_offset_, cp_const_offsets_dev_ + g, sizeof(size_t),
                                   cudaMemcpyDeviceToDevice, context_.stream));
        CUDA_CHECK(cudaMemcpyAsync(cp_dev_length_, cp_const_lengths_dev_ + g, sizeof(int),
                                   cudaMemcpyDeviceToDevice, context_.stream));
        if (!cp_graph_exec_) capture_cp_graph();
        CUDA_CHECK(cudaGraphLaunch(cp_graph_exec_, context_.stream));
      } else {
        (void)execute_decoder<__nv_bfloat16>(context_, model_->code_predictor(), cp_cache_,
                                             cp_decode_buf_, {g + 1, g + 1, DecoderMode::Decode});
      }
      execute_linear<__nv_bfloat16>(context_, cp_decode_buf_.final_norm.as_const(),
                                    model_->cp_lm_head(g), cp_logits_view);
      op::cuda::sample<__nv_bfloat16>(
          context_, cp_logits_view.as_const(),
          TensorView<uint32_t, 1>{frame_codes_dev_ + g + 1, {1}, {1}},
          TensorView<float, 1>{dummy_prob_dev_, {1}, {1}}, cp_sampling_scratch_, cp_sampling_plan_,
          options.subtalker_temperature, options.subtalker_top_p, options.subtalker_top_k,
          cp_greedy ? nullptr : rng_cp_dev_);
    }

    // 3. Async D2H of completed 16 codes (64 bytes)
    CUDA_CHECK(cudaMemcpyAsync(pinned_->frame_codes, frame_codes_dev_,
                               c.num_code_groups * sizeof(uint32_t), cudaMemcpyDeviceToHost,
                               context_.stream));

    const bool run_next_talker = (frame + 1 < max_frames);
    if (run_next_talker) {
      // 4. Sum all 16 codec embeddings + aligned trailing/tts_pad into Talker input
      const __nv_bfloat16* aligned_text =
          (frame < trailing_len) ? (d_trailing + frame * H) : model_->tts_pad_embed_device();
      op::cuda::compose_tts_frame_device<__nv_bfloat16>(
          context_, model_->all_codec_tables_device(), frame_codes_dev_, c.num_code_groups,
          aligned_text,
          use_cuda_graph_ ? talker_graph_input_dev_ : talker_decode_buf_.residual.data, H);

      // 5. Talker 1-step decode -> next c0
      const size_t talker_pos = prefill_len + frame;
      talker_cache_.resize(talker_pos + 1);
      if (use_cuda_graph_) {
        pinned_->talker_offset = talker_pos;
        pinned_->talker_length = static_cast<int>(talker_pos + 1);
        CUDA_CHECK(cudaMemcpyAsync(talker_dev_offset_, &pinned_->talker_offset, sizeof(size_t),
                                   cudaMemcpyHostToDevice, context_.stream));
        CUDA_CHECK(cudaMemcpyAsync(talker_dev_length_, &pinned_->talker_length, sizeof(int),
                                   cudaMemcpyHostToDevice, context_.stream));
        if (!talker_graph_exec_) capture_talker_graph();
        CUDA_CHECK(cudaGraphLaunch(talker_graph_exec_, context_.stream));
      } else {
        auto h = execute_decoder<__nv_bfloat16>(
            context_, model_->talker(), talker_cache_, talker_decode_buf_,
            {talker_pos, talker_pos, DecoderMode::Decode});
        execute_linear<__nv_bfloat16>(context_, h.as_const(), model_->talker().output_weight(),
                                      talker_decode_buf_.logits);
      }
      CUDA_CHECK(cudaMemcpyAsync(past_hidden_dev_, talker_decode_buf_.final_norm.data,
                                 H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice,
                                 context_.stream));
      op::cuda::apply_logits_policy<__nv_bfloat16>(
          context_,
          TensorView<__nv_bfloat16, 1>{talker_decode_buf_.logits.data, {tk_cfg.vocab_size}, {1}},
          suppress_begin, suppress_end, c.codec_eos_token_id,
          (frame + 1 < options.min_new_tokens), history_dev_, frame + 1,
          options.repetition_penalty);
      op::cuda::sample<__nv_bfloat16>(
          context_, talker_decode_buf_.logits.as_const(),
          TensorView<uint32_t, 1>{next_c0_dev_, {1}, {1}},
          TensorView<float, 1>{dummy_prob_dev_, {1}, {1}}, talker_sampling_scratch_,
          talker_sampling_plan_, options.temperature, options.top_p, options.top_k,
          tk_greedy ? nullptr : rng_talker_dev_);
      CUDA_CHECK(cudaMemcpyAsync(history_dev_ + frame + 1, next_c0_dev_, sizeof(uint32_t),
                                 cudaMemcpyDeviceToDevice, context_.stream));
      CUDA_CHECK(cudaMemcpyAsync(frame_codes_dev_, next_c0_dev_, sizeof(uint32_t),
                                 cudaMemcpyDeviceToDevice, context_.stream));
      CUDA_CHECK(cudaMemcpyAsync(&pinned_->next_c0, next_c0_dev_, sizeof(uint32_t),
                                 cudaMemcpyDeviceToHost, context_.stream));
    }

    // 6. Single stream synchronization per 80 ms frame
    CUDA_CHECK(cudaStreamSynchronize(context_.stream));

    result.codes.insert(result.codes.end(), pinned_->frame_codes,
                        pinned_->frame_codes + c.num_code_groups);
    ++result.num_frames;
    if (callback && !callback(pinned_->frame_codes, frame)) break;
    if (run_next_talker && pinned_->next_c0 == c.codec_eos_token_id) {
      result.stopped_by_eos = true;
      break;
    }
  }
  result.decode_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_decode_start)
          .count();
  return result;
}

}  // namespace edge_infer::speech
