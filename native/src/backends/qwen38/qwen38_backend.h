#pragma once

#include "backends/qwen38/qwen38_config.h"
#include "backends/qwen38/qwen38_manifest.h"
#include "ingine/model_backend.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>

namespace ingine::backends::qwen38 {

// Phase 2 Thermal KV logical context ceiling (5M tokens via DeepMetalMultiStore H256 Q4_0).
inline constexpr int kQwen38ThermalMaxCtx = 5242880;
inline constexpr int kQwen38DefaultThermalVramMax = 24576;
inline constexpr int kQwen38DefaultThermalVramTarget = 16384;
inline constexpr int kQwen38DefaultThermalQTail = 24;
inline constexpr int kQwen38MaxSupportedBatch = 32;

struct Qwen38RuntimeDispatchPlan {
  ingine::model::RuntimeOptions normalized_options;
  int max_ctx = 32768;             // logical max context (up to 5,242,880 in Thermal KV mode)
  int phys_max_ctx = 32768;        // physical VRAM KV slot allocation
  int prefill_chunk = 1024;
  int max_batch = 1;
  bool verify_pins = true;
  bool use_calibrated_fp8 = true;
  bool prefix_cache = true;
  bool use_tc_prefill = true;      // cuBLASLt BF16-dequant TC prefill (SM >= 80, auto-guarded on SM < 80)
  bool allow_tc_sm120 = true;      // native Blackwell sm_120a MMA (FP8 m16n8k32 + NVFP4 m16n8k16)
  int park_mb = -1;                // Tier-0 VRAM conversation parking MiB (-1 auto, 0 off, >0 cap)
  int park_host_mb = 0;            // Tier-1 pinned host RAM conversation parking MiB (0 off, >0 cap)
  bool kv_fp8 = false;             // FP8 E4M3 full-attention active & parked KV cache (half VRAM/bandwidth)
  bool thermal_enabled = false;
  bool auto_size_dense_window = false;  // Scale hot dense window from free VRAM; escalate to Thermal only on overflow
  int thermal_vram_max_tokens = kQwen38DefaultThermalVramMax;
  int thermal_vram_target_tokens = kQwen38DefaultThermalVramTarget;
  int thermal_q_tail_tokens = kQwen38DefaultThermalQTail;
  std::uint64_t thermal_host_ram_cap_bytes = 64ull << 30;
  std::string kv_cache_mode = "dense_bf16";
  std::string revision = "482ca0f";
  std::filesystem::path qsa_sidecar;
  int qsa_top_k = ingine::kQsaDefaultTopKTokens;
  int qsa_block_size = 0;
  int qsa_sink_tokens = ingine::kQsaDefaultSinkTokens;
  int qsa_local_tokens = ingine::kQsaDefaultLocalTokens;
  std::string qsa_widen_schedule;
  ingine::model::NgramDraftConfig ngram_draft;
};

// Returns true iff Phase 2 Thermal KV streaming mode should be active for (config, options).
bool qwen38_should_enable_thermal(const Qwen38Config& config, const ingine::model::RuntimeOptions& options) noexcept;

// Returns Phase 2 capabilities for the Qwen3.8 text worker.
ingine::model::BackendCapabilities qwen38_dense_capabilities(const Qwen38Config& config,
                                                             int max_supported_batch = kQwen38MaxSupportedBatch);

// Builds an exact BackendStateIdentity for Qwen3.8 state (GDN recurrent+conv + partial-RoPE full-attn KV).
ingine::model::BackendStateIdentity make_qwen38_state_identity(const Qwen38Manifest& manifest,
                                                              const ingine::model::RuntimeOptions& options,
                                                              std::string_view kv_cache_mode = "dense_bf16",
                                                              std::string_view gear = "dense",
                                                              std::string_view cache_namespace = "");

// Builds a host-visible WorkerProfile for Qwen3.8 dispatch (#821/#822/#1855).
ingine::model::WorkerProfile make_qwen38_worker_profile(const Qwen38Manifest& manifest,
                                                        const ingine::model::RuntimeOptions& options,
                                                        std::string_view kv_cache_mode = "dense_bf16",
                                                        std::string_view gear = "dense");

// Fail-closed validation rejecting unsupported options (Inkling loop/MoE/ablation/persona/vision/kv_fp4v/kv_paged)
// while admitting Phase 2 Thermal KV (up to 5M), --kv-fp8, --kv-q4, --park-mb, and --park-host-mb.
void validate_qwen38_runtime_options(const Qwen38Config& config, const ingine::model::RuntimeOptions& options);

// Parses lightweight config metadata from options.model_dir, normalizes checkpoint-intrinsic defaults
// (e.g. calibrated FP8 attention on MixedFp8Nvfp4, Thermal KV physical window sizing), validates
// fail-closed, and returns the exact Qwen3.8 load parameters.
Qwen38RuntimeDispatchPlan resolve_qwen38_runtime_options(const ingine::model::RuntimeOptions& options,
                                                         bool allow_unpinned = false);

// Returns the token index immediately before a trailing Qwen3.5/3.8 assistant generation suffix
// (`<|im_end|>[\n]` followed by `<|im_start|>assistant\n[<think>\n | <think>\n\n</think>\n\n]`),
// or 0 if `prompt_ids` does not end with a recognized Qwen3.5 chat generation suffix.
std::size_t find_qwen35_pre_suffix_checkpoint(std::span<const std::int32_t> prompt_ids) noexcept;

}  // namespace ingine::backends::qwen38
