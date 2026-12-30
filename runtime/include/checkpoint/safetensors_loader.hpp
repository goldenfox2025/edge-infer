#pragma once

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "base_model.hpp"
#include "checkpoint/json_min.hpp"
#include "model_factory.hpp"
#include "tensor.hpp"

namespace edge_infer::checkpoint {

struct SafetensorsEntry {
  std::string dtype;
  std::vector<size_t> shape;
  const unsigned char* data = nullptr;
  size_t nbytes = 0;
  std::shared_ptr<const void> mapping_owner;
};

// Zero-copy mmap reader for single-file or sharded local safetensors checkpoints.
// Validates header extents, contiguous data offsets and shard path containment
// without Python or PyTorch dependencies.
class SafetensorsArchive {
 public:
  explicit SafetensorsArchive(const std::string& directory);

  bool contains(const std::string& name) const { return entries_.count(name) > 0; }
  const SafetensorsEntry& at(const std::string& name) const;
  const std::unordered_map<std::string, SafetensorsEntry>& entries() const noexcept {
    return entries_;
  }
  size_t total_mapped_bytes() const noexcept { return total_mapped_bytes_; }

  // Borrow or convert a tensor into a CPU Tensor<T>. Zero-copy when on-disk
  // dtype already matches T (BF16->BF16, F32->float, I32->int32_t).
  Tensor<__nv_bfloat16> load_bf16(const std::string& name) const;
  Tensor<float> load_fp32(const std::string& name) const;
  Tensor<int32_t> load_int32(const std::string& name) const;

 private:
  void map_shard(const std::string& file_path, const std::vector<std::string>* filter_names);

  std::unordered_map<std::string, SafetensorsEntry> entries_;
  size_t total_mapped_bytes_ = 0;
};

// Read config.json from a local checkpoint directory.
JsonValue load_config_json(const std::string& directory);

// Load a local text decoder checkpoint (llama, qwen, qwen_bf16, qwen_awq,
// qwen3_bf16, qwen3_awq) directly into a prepared native BaseModel without
// Python or PyTorch. Tied embedding/output weights share one VRAM allocation.
std::shared_ptr<BaseModel> load_text_model(const std::string& directory,
                                           ModelType model_type,
                                           Device device = Device::CUDA);

std::shared_ptr<BaseModel> load_text_model(const std::string& directory,
                                           const std::string& model_type,
                                           Device device = Device::CUDA);

}  // namespace edge_infer::checkpoint
