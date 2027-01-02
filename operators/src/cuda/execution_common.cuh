#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include "tensor_view.hpp"

namespace op::cuda::internal {

inline void check_cuda(cudaError_t result) {
  if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

inline void check_blas(cublasStatus_t result) {
  if (result != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error("Direct cuBLAS submission failed: " + std::to_string(result));
  }
}

inline int checked_int(std::size_t value) {
  if (!value || value > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument("CUDA execution extent must be positive and fit int");
  }
  return static_cast<int>(value);
}

template <typename T, std::size_t Rank>
inline void require_dense_view(TensorView<T, Rank> view) {
  if (!view.data || !view.numel() || !view.is_contiguous()) {
    throw std::invalid_argument("CUDA execution requires a nonempty contiguous view");
  }
}

template <typename T>
inline void require_head_view(TensorView<T, 3> view) {
  if (!view.data || !view.numel() || view.stride[2] != 1 ||
      view.stride[1] != view.shape[2] ||
      view.stride[0] < view.shape[1] * view.shape[2]) {
    throw std::invalid_argument("CUDA attention/RoPE requires contiguous heads within each row");
  }
  checked_int(view.shape[0]);
  checked_int(view.shape[1]);
  checked_int(view.shape[2]);
}

template <typename T>
inline bool aligned_attention_view(TensorView<T, 3> view) {
  return reinterpret_cast<std::uintptr_t>(view.data) % 16 == 0 &&
         (view.stride[0] * sizeof(T)) % 16 == 0;
}

}  // namespace op::cuda::internal
