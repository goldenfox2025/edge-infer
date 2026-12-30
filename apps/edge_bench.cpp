// Pure C++17/CUDA local benchmark tool for edge-infer (zero Python/PyTorch dependency).
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "checkpoint/safetensors_loader.hpp"
#include "inference.hpp"
#include "qwen.hpp"
#include "qwen3.hpp"

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void print_usage(const char* argv0) {
  std::cerr << "Usage: " << argv0
            << " --model <dir> --type <qwen3_bf16|qwen3_awq|qwen_bf16|qwen_awq>\n"
            << "       [--capacity 2048] [--prompt-len 64] [--gen-tokens 128]\n"
            << "       [--repeats 3] [--top-k 1] [--temperature 0.0] [--no-graph]\n"
            << "       [--no-prefix-test]\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir;
  std::string model_type = "qwen3_awq";
  size_t capacity = 2048;
  size_t prompt_len = 64;
  size_t gen_tokens = 128;
  int repeats = 3;
  size_t top_k = 1;
  float temperature = 0.0f;
  float top_p = 1.0f;
  bool use_graph = true;
  bool prefix_test = true;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need = [&](const char* flag) -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument(std::string("Missing value for ") + flag);
      return argv[++i];
    };
    if (arg == "--model") model_dir = need("--model");
    else if (arg == "--type") model_type = need("--type");
    else if (arg == "--capacity") capacity = std::stoull(need("--capacity"));
    else if (arg == "--prompt-len") prompt_len = std::stoull(need("--prompt-len"));
    else if (arg == "--gen-tokens") gen_tokens = std::stoull(need("--gen-tokens"));
    else if (arg == "--repeats") repeats = std::stoi(need("--repeats"));
    else if (arg == "--top-k") top_k = std::stoull(need("--top-k"));
    else if (arg == "--temperature") temperature = std::stof(need("--temperature"));
    else if (arg == "--top-p") top_p = std::stof(need("--top-p"));
    else if (arg == "--no-graph") use_graph = false;
    else if (arg == "--no-prefix-test") prefix_test = false;
    else if (arg == "--help" || arg == "-h") { print_usage(argv[0]); return 0; }
    else { std::cerr << "Unknown argument: " << arg << "\n"; print_usage(argv[0]); return 2; }
  }
  if (model_dir.empty()) {
    print_usage(argv[0]);
    return 2;
  }
  if (repeats <= 0 || prompt_len == 0 || gen_tokens == 0) {
    std::cerr << "--repeats, --prompt-len, and --gen-tokens must be positive\n";
    return 2;
  }
  if (model_type == "llama" || model_type == "qwen") {
    std::cerr << "edge_bench benchmarks CUDA BF16/AWQ models (qwen3_bf16, qwen3_awq, qwen_bf16, qwen_awq)\n";
    return 2;
  }

  try {
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    size_t free_before = 0, total_vram = 0;
    cudaMemGetInfo(&free_before, &total_vram);

    const auto t_load0 = Clock::now();
    auto base = edge_infer::checkpoint::load_text_model(model_dir, model_type, Device::CUDA);
    const double load_ms = ms_since(t_load0);

    InferenceEngine<__nv_bfloat16> engine(base, Device::CUDA, capacity);
    engine.set_graph_enabled(use_graph);

    size_t free_after = 0;
    cudaMemGetInfo(&free_after, &total_vram);
    const double vram_used_mb =
        (free_before > free_after) ? static_cast<double>(free_before - free_after) / 1048576.0 : 0.0;

    size_t weight_bytes = 0;
    bool tied = false;
    if (auto* s = dynamic_cast<Qwen3Session<__nv_bfloat16>*>(base.get())) {
      weight_bytes = s->weight_storage_bytes();
      tied = s->tied_output_weight();
    } else if (auto* q = dynamic_cast<QwenModel<__nv_bfloat16>*>(base.get())) {
      if (auto* s = q->cuda_session()) {
        weight_bytes = s->weight_storage_bytes();
        tied = s->tied_output_weight();
      }
    }

    std::printf("=================================================================\n");
    std::printf("edge-infer native benchmark (zero Python / zero PyTorch)\n");
    std::printf("Device       : %s (SM %d.%d, %.0f MiB VRAM)\n",
                prop.name, prop.major, prop.minor, total_vram / 1048576.0);
    std::printf("Model        : %s (%s)\n", model_dir.c_str(), model_type.c_str());
    std::printf("Config       : %zuL, hidden=%zu, heads=%zu/%zu, vocab=%zu, cap=%zu\n",
                base->get_n_layers(), base->get_hidden_size(),
                base->get_n_kv_heads(), base->get_head_dim(),
                base->get_vocab_size(), capacity);
    std::printf("Cold Load    : %.1f ms (mmap -> CUDA arena)\n", load_ms);
    std::printf("VRAM Usage   : %.1f MiB delta (weights=%.1f MiB, tied_head=%s)\n",
                vram_used_mb, weight_bytes / 1048576.0, tied ? "yes" : "no");
    std::printf("Execution    : graph=%s, top_k=%zu, temp=%.2f\n",
                engine.graph_enabled() ? "ON" : "OFF", top_k, temperature);
    std::printf("=================================================================\n");

    const uint32_t vocab = static_cast<uint32_t>(base->get_vocab_size());
    std::vector<uint32_t> prompt(prompt_len);
    for (size_t i = 0; i < prompt_len; ++i) {
      const uint32_t tok =
          (i == 0) ? 151644U : (i == 1 ? 872U : (i == 2 ? 198U : static_cast<uint32_t>(1000 + (i % 500))));
      prompt[i] = tok % vocab;
    }

    // Warmup
    engine.generate_with_callback(prompt, prompt_len + 8, temperature, top_p, top_k, [](uint32_t) {});

    std::vector<double> ttft_ms, decode_tps;
    std::vector<uint32_t> sample_tokens;
    for (int r = 0; r < repeats; ++r) {
      engine.reset();
      std::vector<uint32_t> tokens;
      tokens.reserve(gen_tokens);
      Clock::time_point t_first{};
      bool got_first = false;
      const auto t0 = Clock::now();
      engine.generate_with_callback(
          prompt, prompt_len + gen_tokens, temperature, top_p, top_k, [&](uint32_t tok) {
            if (!got_first) {
              t_first = Clock::now();
              got_first = true;
            }
            tokens.push_back(tok);
          });
      const auto t_end = Clock::now();
      if (got_first) {
        const double first_ms = std::chrono::duration<double, std::milli>(t_first - t0).count();
        ttft_ms.push_back(first_ms);
        if (tokens.size() >= 2) {
          const double dec_s = std::chrono::duration<double>(t_end - t_first).count();
          if (dec_s > 0.0) decode_tps.push_back(static_cast<double>(tokens.size() - 1) / dec_s);
        }
      }
      if (r == 0) sample_tokens = tokens;
    }

    if (ttft_ms.empty()) {
      std::printf("No non-EOS tokens generated (stopped immediately).\n");
    } else {
      std::sort(ttft_ms.begin(), ttft_ms.end());
      const double med_ttft = ttft_ms[ttft_ms.size() / 2];
      std::printf("Fresh Prefill (%zu tok) : TTFT = %6.2f ms (%.0f tok/s)\n",
                  prompt_len, med_ttft, prompt_len / (med_ttft / 1000.0));
      if (!decode_tps.empty()) {
        std::sort(decode_tps.begin(), decode_tps.end());
        const double med_tps = decode_tps[decode_tps.size() / 2];
        std::printf("Steady Decode (%zu tok) : %6.1f tok/s (%5.2f ms/tok)\n",
                    sample_tokens.size(), med_tps, 1000.0 / med_tps);
      }
    }

    if (prefix_test && capacity >= 540) {
      std::vector<uint32_t> hist(512);
      for (size_t i = 0; i < hist.size(); ++i) hist[i] = static_cast<uint32_t>(1000 + (i % 500)) % vocab;
      std::vector<uint32_t> turn2 = hist;
      for (uint32_t t : {10U, 20U, 30U, 40U, 50U, 60U, 70U, 80U}) turn2.push_back(t % vocab);

      // Fresh reference
      engine.reset();
      std::vector<uint32_t> ref_toks;
      double ref_ttft = 0.0;
      const auto t_ra = Clock::now();
      engine.generate_with_callback(turn2, turn2.size() + 16, 0.0f, 1.0f, 1, [&](uint32_t tok) {
        if (ref_toks.empty()) ref_ttft = ms_since(t_ra);
        ref_toks.push_back(tok);
      });

      // Prefix-cached turn 2
      engine.reset();
      engine.generate_with_callback(hist, hist.size() + 4, 0.0f, 1.0f, 1, [](uint32_t) {});
      std::vector<uint32_t> cached_toks;
      double cached_ttft = 0.0;
      const auto t_ca = Clock::now();
      engine.generate_with_callback(turn2, turn2.size() + 16, 0.0f, 1.0f, 1, [&](uint32_t tok) {
        if (cached_toks.empty()) cached_ttft = ms_since(t_ca);
        cached_toks.push_back(tok);
      });
      const bool exact = (ref_toks == cached_toks);
      std::printf("Prefix KV Reuse (512->520): reused=%zu, prefilled=%zu | TTFT %.2fms -> %.2fms (%.1fx) | parity=%s\n",
                  engine.last_prefix_reuse_tokens(), engine.last_prefill_tokens(),
                  ref_ttft, cached_ttft, ref_ttft / std::max(cached_ttft, 0.01),
                  exact ? "EXACT" : "MISMATCH");
      if (!exact) return 1;
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "edge_bench failed: " << e.what() << "\n";
    return 1;
  }
}
