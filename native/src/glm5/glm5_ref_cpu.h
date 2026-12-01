// Pure C++20 FP64-accumulated CPU reference forward pass for GLM-5.3-Flash (mirrors ref/glm.py).
#pragma once

#include "glm5/glm5_config.h"
#include "glm5/glm5_gguf.h"

#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace ingine::glm5 {

// Intentional ablation switches for negative-invariant testing (all false in faithful mode).
struct Glm5RefAblations {
  bool skip_sinkhorn = false;
  bool per_stream_norm = false;
  bool biased_router_weights = false;
  bool skip_kda_delta = false;
  bool no_swiglu_clamp = false;
  bool skip_dsa_tail = false;
};

struct Glm5ForwardTrace {
  // Seam tensors stored in GGML order [T, ...features] matching ref/glm.py --dump-raw-dir.
  std::unordered_map<std::string, std::vector<float>> seams;
  std::unordered_map<std::string, std::vector<std::int32_t>> int_seams;
};

// Diagnostic MoE route intervention entry targeting a single (layer_id, position) site.
// When use_oracle_weights == false (ids_only), expert routing weights are recomputed strictly
// from native router probabilities using the model's norm/scale rule.
// When use_oracle_weights == true (ids_and_oracle_weights_separate), oracle_weights are paired
// strictly by expert ID via oracle_weight_expert_ids (never blindly by positional index).
struct Glm5RouteOverrideEntry {
  int layer_id = -1;
  int position = -1;
  std::vector<std::int32_t> topk_ids;
  std::vector<std::int32_t> expected_native_only_ids;  // Optional fail-closed check against native free set
  std::vector<std::int32_t> expected_oracle_only_ids;  // Optional fail-closed check against imposed set
  std::vector<std::int32_t> oracle_weight_expert_ids;  // Required when use_oracle_weights == true
  std::vector<float> oracle_weights;                   // Required when use_oracle_weights == true
  bool use_oracle_weights = false;
};

struct Glm5RouteOverrideSpec {
  std::string arm_id;
  std::string intervention_family = "control_unmodified_native";
  std::vector<Glm5RouteOverrideEntry> entries;

  bool empty() const noexcept { return entries.empty(); }
  const Glm5RouteOverrideEntry* find(int layer_id, int position) const noexcept {
    for (const auto& e : entries) {
      if (e.layer_id == layer_id && e.position == position) return &e;
    }
    return nullptr;
  }
};

struct Glm5SharedRouterResult {
  int probes = 0;
  int n_moe = 0;
  int n_expert = 0;
  int k_used = 0;
  int dense_lead_layers = 0;
  std::vector<float> logits;          // [probes, n_moe, n_expert]
  std::vector<float> probs;           // [probes, n_moe, n_expert]
  std::vector<float> biased_scores;   // [probes, n_moe, n_expert]
  std::vector<std::int32_t> topk_ids; // [probes, n_moe, k_used]
  std::vector<float> topk_weights;    // [probes, n_moe, k_used]
};

// Evaluates the native CPU FP64-accumulated MoE router across all MoE layers on shared
// pre-router hidden inputs `shared_ffn_norm` laid out as [probes, n_moe, cfg.n_embd].
Glm5SharedRouterResult glm5_eval_router_shared_inputs_cpu(
    const Glm5Config& cfg, const Glm5GgufSet& set, std::span<const float> shared_ffn_norm, int probes);

// Runs one teacher-forced pass over `tokens` using `set` (F32/F16/BF16/quantized weights) and returns
// float32 logits [tokens.size(), cfg.vocab_size] (token t, vocab v at t * vocab + v).
std::vector<float> glm5_forward_cpu(const Glm5Config& cfg, const Glm5GgufSet& set,
                                    std::span<const std::int32_t> tokens, Glm5ForwardTrace* trace = nullptr,
                                    const Glm5RefAblations& abl = {},
                                    const Glm5RouteOverrideSpec* route_overrides = nullptr);

}  // namespace ingine::glm5
