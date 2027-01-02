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

}  // namespace edge_infer::speech
