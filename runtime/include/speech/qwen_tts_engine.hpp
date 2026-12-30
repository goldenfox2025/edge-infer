#pragma once

#include <cuda_bf16.h>
#include <curand_kernel.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "execution/cuda_workspace_arena.hpp"
#include "execution/decoder.hpp"
#include "models/qwen3_model.hpp"
#include "speech/qwen_tts_conditioning.hpp"
#include "tensor.hpp"

namespace edge_infer::speech {

struct QwenTtsConfig {
  // Special text token IDs from top-level config.json
  uint32_t tts_bos_token_id = 151672;
  uint32_t tts_eos_token_id = 151673;
  uint32_t tts_pad_token_id = 151671;

  // Talker dimensions & codec special IDs
  size_t text_vocab_size = 151936;
  size_t text_hidden_size = 2048;
  size_t talker_vocab_size = 3072;
  size_t talker_hidden_size = 1024;
  size_t talker_num_layers = 28;
  size_t talker_num_heads = 16;
  size_t talker_num_kv_heads = 8;
  size_t talker_head_dim = 128;
  size_t talker_intermediate_size = 3072;
  size_t talker_max_position_embeddings = 32768;
  float talker_rms_norm_eps = 1e-6f;
  float talker_rope_theta = 1000000.0f;
  std::array<int, 3> mrope_sections = {24, 20, 20};
  bool mrope_interleaved = true;

  size_t num_code_groups = 16;
  uint32_t codec_pad_id = 2148;
  uint32_t codec_bos_id = 2149;
  uint32_t codec_eos_token_id = 2150;
  uint32_t codec_think_id = 2154;
  uint32_t codec_nothink_id = 2155;
  uint32_t codec_think_bos_id = 2156;
  uint32_t codec_think_eos_id = 2157;

  // Code predictor dimensions
  size_t cp_vocab_size = 2048;
  size_t cp_hidden_size = 1024;
  size_t cp_num_layers = 5;
  size_t cp_num_heads = 16;
  size_t cp_num_kv_heads = 8;
  size_t cp_head_dim = 128;
  size_t cp_intermediate_size = 3072;
  float cp_rms_norm_eps = 1e-6f;
  float cp_rope_theta = 1000000.0f;

  // CustomVoice speaker & language tables (lowercase keys)
  std::string tts_model_type;
  std::string tts_model_size;
  std::unordered_map<std::string, uint32_t> spk_id;
  std::unordered_map<std::string, std::string> spk_is_dialect;
  std::unordered_map<std::string, uint32_t> codec_language_id;
};

struct QwenTtsGenerateOptions {
  std::string speaker = "vivian";
  std::string language = "auto";
  bool non_streaming_mode = true;
  size_t max_new_tokens = 512;
  size_t min_new_tokens = 2;
  float temperature = 0.9f;
  float top_p = 1.0f;
  size_t top_k = 50;
  float repetition_penalty = 1.05f;
  float subtalker_temperature = 0.9f;
  float subtalker_top_p = 1.0f;
  size_t subtalker_top_k = 50;
  uint64_t seed = 42;
};

struct QwenTtsResult {
  // Row-major [num_frames, num_code_groups] discrete audio codes.
  std::vector<uint32_t> codes;
  size_t num_frames = 0;
  size_t num_codebooks = 16;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  bool stopped_by_eos = false;
};

// Immutable prepared Qwen3-TTS 12Hz Talker + Code Predictor model on CUDA.
// Keeps the 622 MB text_embedding table zero-copy mmap-resident on host to
// minimize consumer GPU VRAM (~1.12 GB total GPU weight memory for 0.6B).
class QwenTtsModel {
 public:
  static std::shared_ptr<QwenTtsModel> from_pretrained(const std::string& directory,
                                                       size_t max_talker_positions = 4096);

  QwenTtsModel(const QwenTtsModel&) = delete;
  QwenTtsModel& operator=(const QwenTtsModel&) = delete;
  ~QwenTtsModel();

  const QwenTtsConfig& config() const noexcept { return config_; }
  int cuda_device_id() const noexcept { return cuda_device_id_; }
  size_t weight_storage_bytes() const noexcept;

  const Qwen3Model<__nv_bfloat16>& talker() const noexcept { return *talker_; }
  const Qwen3Model<__nv_bfloat16>& code_predictor() const noexcept { return *code_predictor_; }
  const QwenTtsConditioner<__nv_bfloat16>& conditioner() const noexcept { return *conditioner_; }

  // Zero-copy mmap host table [text_vocab_size, text_hidden_size] in BF16.
  const Tensor<__nv_bfloat16>& host_text_embedding() const noexcept { return host_text_embedding_; }

  // Device views for the 15 residual code predictor embeddings and 15 output heads.
  // Group g in [0, num_code_groups - 2] predicts codebook g + 1.
  TensorView<const __nv_bfloat16, 2> cp_codec_embedding(size_t g) const;
  const PreparedLinear<__nv_bfloat16>& cp_lm_head(size_t g) const;

  // Device array of num_code_groups raw table pointers:
  // [0] = talker.codec_embedding, [1..15] = code_predictor.codec_embedding[0..14].
  const __nv_bfloat16* const* all_codec_tables_device() const noexcept {
    return all_codec_tables_dev_;
  }

  // Pre-projected special text tokens [1, talker_hidden_size] on CUDA.
  const __nv_bfloat16* tts_bos_embed_device() const noexcept { return tts_bos_embed_dev_; }
  const __nv_bfloat16* tts_eos_embed_device() const noexcept { return tts_eos_embed_dev_; }
  const __nv_bfloat16* tts_pad_embed_device() const noexcept { return tts_pad_embed_dev_; }

  std::vector<std::string> supported_speakers() const;
  std::vector<std::string> supported_languages() const;

 private:
  QwenTtsModel() = default;

  QwenTtsConfig config_;
  int cuda_device_id_ = 0;

  Tensor<__nv_bfloat16> host_text_embedding_;
  std::shared_ptr<Qwen3Model<__nv_bfloat16>> talker_;
  std::shared_ptr<Qwen3Model<__nv_bfloat16>> code_predictor_;

  CudaWorkspaceArena extra_weight_storage_;
  std::vector<op::cuda::EmbeddingTable<__nv_bfloat16>> codec_tables_host_;
  std::vector<TensorView<const __nv_bfloat16, 2>> cp_codec_embeddings_;
  std::vector<PreparedLinear<__nv_bfloat16>> cp_lm_heads_;
  std::unique_ptr<QwenTtsConditioner<__nv_bfloat16>> conditioner_;

  const __nv_bfloat16* const* all_codec_tables_dev_ = nullptr;
  const __nv_bfloat16* tts_bos_embed_dev_ = nullptr;
  const __nv_bfloat16* tts_eos_embed_dev_ = nullptr;
  const __nv_bfloat16* tts_pad_embed_dev_ = nullptr;
};

// Stateful single-user CUDA synthesis session owning Talker & Code Predictor KV
// caches, workspaces, RNG states, and optional CUDA Graphs.
// One CUDA stream sync per emitted 12.5 Hz (80 ms) audio frame.
class QwenTtsSession {
 public:
  // Optional streaming callback receiving 16 uint32 codes for each completed frame.
  // Returning false cleanly cancels remaining generation.
  using FrameCallback = std::function<bool(const uint32_t* frame_codes, size_t frame_index)>;

  QwenTtsSession(std::shared_ptr<const QwenTtsModel> model, size_t max_context_tokens = 1024,
                 bool enable_graph = true);
  ~QwenTtsSession();

  QwenTtsSession(const QwenTtsSession&) = delete;
  QwenTtsSession& operator=(const QwenTtsSession&) = delete;

  // Synthesize discrete 12Hz multi-codebook frames from tokenized CustomVoice prompt:
  //   "<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"
  // Exact prefix/suffix token boundaries match Qwen3TTSForConditionalGeneration.
  QwenTtsResult synthesize_custom_voice(const std::vector<uint32_t>& input_ids,
                                        const QwenTtsGenerateOptions& options = {},
                                        FrameCallback callback = nullptr);

  // Lower-level deterministic entry point taking pre-built Talker prefill embeddings
  // [prefill_len, hidden] and optional trailing text embeddings [trailing_len, hidden]
  // already on host (BF16). Used by numerical parity tests.
  QwenTtsResult generate_from_embeddings(const __nv_bfloat16* host_prefill_embeds,
                                         size_t prefill_len,
                                         const __nv_bfloat16* host_trailing_embeds,
                                         size_t trailing_len,
                                         const QwenTtsGenerateOptions& options = {},
                                         FrameCallback callback = nullptr);

  bool graph_enabled() const noexcept { return use_cuda_graph_; }
  void set_graph_enabled(bool enabled);
  size_t capacity() const noexcept { return max_context_tokens_; }

 private:
  void initialize();
  void release() noexcept;
  void capture_talker_graph();
  void capture_cp_graph();
  void ensure_prefill_capacity(size_t rows);
  void project_host_tokens_to_device(const uint32_t* token_ids, size_t count,
                                     __nv_bfloat16* device_out);
  QwenTtsResult run_generation_loop(const __nv_bfloat16* d_prefill, size_t prefill_len,
                                    const __nv_bfloat16* d_trailing, size_t trailing_len,
                                    const QwenTtsGenerateOptions& options, FrameCallback callback);

  struct PinnedState {
    uint32_t next_c0 = 0;
    size_t talker_offset = 0;
    int talker_length = 0;
    uint32_t frame_codes[32] = {};
  };

  std::shared_ptr<const QwenTtsModel> model_;
  size_t max_context_tokens_ = 1024;
  bool use_cuda_graph_ = true;

  op::cuda::ExecutionContext context_;
  KVCache<__nv_bfloat16> talker_cache_;
  KVCache<__nv_bfloat16> cp_cache_;

  WorkspacePlan talker_decode_plan_;
  WorkspacePlan cp_prefill_plan_;
  WorkspacePlan cp_decode_plan_;
  CudaWorkspaceArena talker_decode_ws_;
  CudaWorkspaceArena talker_prefill_ws_;
  CudaWorkspaceArena cp_prefill_ws_;
  CudaWorkspaceArena cp_decode_ws_;
  DecoderBuffers<__nv_bfloat16> talker_decode_buf_{};
  DecoderBuffers<__nv_bfloat16> talker_prefill_buf_{};
  DecoderBuffers<__nv_bfloat16> cp_prefill_buf_{};
  DecoderBuffers<__nv_bfloat16> cp_decode_buf_{};

  op::cuda::SamplingPlan talker_sampling_plan_;
  op::cuda::SamplingPlan cp_sampling_plan_;
  CudaWorkspaceArena aux_storage_;
  CudaWorkspaceArena prompt_storage_;

  // Device scratch inside aux_storage_
  TensorView<unsigned char, 1> talker_sampling_scratch_{};
  TensorView<unsigned char, 1> cp_sampling_scratch_{};
  __nv_bfloat16* past_hidden_dev_ = nullptr;
  __nv_bfloat16* talker_graph_input_dev_ = nullptr;
  __nv_bfloat16* cp_graph_input_dev_ = nullptr;
  __nv_bfloat16* cp_logits_dev_ = nullptr;
  uint32_t* frame_codes_dev_ = nullptr;
  uint32_t* next_c0_dev_ = nullptr;
  uint32_t* history_dev_ = nullptr;
  float* dummy_prob_dev_ = nullptr;
  curandState* rng_talker_dev_ = nullptr;
  curandState* rng_cp_dev_ = nullptr;

  // Graph metadata on device
  size_t* talker_dev_offset_ = nullptr;
  int* talker_dev_length_ = nullptr;
  int* talker_dev_pingpong_ = nullptr;
  float** talker_graph_branches_ = nullptr;

  size_t* cp_dev_offset_ = nullptr;
  int* cp_dev_length_ = nullptr;
  int* cp_dev_pingpong_ = nullptr;
  float** cp_graph_branches_ = nullptr;
  size_t* cp_const_offsets_dev_ = nullptr;
  int* cp_const_lengths_dev_ = nullptr;

  cudaGraph_t talker_graph_ = nullptr;
  cudaGraphExec_t talker_graph_exec_ = nullptr;
  cudaGraph_t cp_graph_ = nullptr;
  cudaGraphExec_t cp_graph_exec_ = nullptr;

  PinnedState* pinned_ = nullptr;
};

}  // namespace edge_infer::speech
