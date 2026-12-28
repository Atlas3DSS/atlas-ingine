#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "ingine/atlas_lfg_brine_seam.h"
#include "ingine/dormant_reclaim.h"

namespace ingine::wave37 {

inline constexpr std::string_view kStackOptRuntimeSchema = "atlas.stack_opt_runtime.v1";
inline constexpr std::string_view kSpeechBudgetProfilePin =
    "183d55a2a646717f5ead84a91a98ac0ffbfd8b2b5c33f7e1fee71301509fd4f2";
inline constexpr std::int64_t kBudgetMaxPrice = 2147483647LL;
inline constexpr int kSpeechGroupSize = 256;
inline constexpr int kSpeechFoveatedBudget = 64;

struct KernelHint {
  std::string arch;        // exact "sm89" | "sm120" (no silent fallback)
  std::string op;
  std::string backend;     // "triton" | "pytorch" | "flashattn"
  double speedup_x = 1.0;  // strictly >= 1.0 (compile/tile hint only; not end-to-end claim)
  double max_abs_err = 0.0;// strictly <= 0.06
  std::string config_summary;
  std::string confound_status = "clean_microbench_hint";
};

// Fail-closed exact-(arch, op) lookup matching chemistry v1.1 (snap-f9d2c14672945e8a151e1117).
// - When enabled == false (Toggle-OFF): ALWAYS returns std::nullopt.
// - Unmeasured arches (sm70, sm75, sm80, sm86, sm90, unknown): ALWAYS returns std::nullopt.
// - Confounded ops and quarantined >0.06 err or <1.0x ops: NEVER returned.
std::optional<KernelHint> lookup_verified_kernel_hint(std::string_view arch,
                                                      std::string_view op,
                                                      bool enabled = false);

// Lists all verified clean (<=0.06 err, >=1.0x, unconfounded) compile/tile hints for exact arch.
// Returns empty vector when enabled == false or arch is unmeasured.
std::vector<KernelHint> list_verified_kernel_hints(std::string_view arch, bool enabled = false);

// YaRN attention temperature scale factor (Peng et al., 2023): 1.0 when scale_factor <= 1.0.
double yarn_attention_mscale(double scale_factor) noexcept;

// Monotonic per-layer sliding window schedule progressing toward max_window in deeper layers.
std::vector<int> build_swa_window_pyramid(int n_layers,
                                          int base_window = 4096,
                                          int max_window = 32768);

struct YarnSwaPolicy {
  bool enabled = false;                    // Default OFF: exact 0.0 baseline drift.
  bool checkpoint_is_full_attn = true;     // Full-attention checkpoints protected by default.
  bool allow_lossy_swa_override = false;   // Must stay false for full-attn checkpoints unless explicitly opted in.
  int n_layers = 32;
  int base_window = 4096;
  int max_window = 32768;
  double context_scale_factor = 1.0;
};

struct YarnSwaResolution {
  bool applied = false;
  double mscale = 1.0;
  std::vector<int> layer_windows;  // empty when not applied (full attention preserved)
  std::string reason;
};

// Resolves opt-in YaRN SWA pyramid while blocking silent lossy overrides on full-attn checkpoints.
YarnSwaResolution resolve_yarn_swa_policy(const YarnSwaPolicy& policy);

// Exact port of monotonic all-cheaper-feasible learner_budget selector (snap-a95c9109eabdcec6f5c456f7).
// Zero price reversals across the entire (max_diffused, lookup_cost, full_cost) grid.
struct MonotonicBudgetPairRule {
  std::string reference;
  std::string challenger;
  std::string metric;  // "energy" | "mse"
  bool all_positive = false;
  std::int64_t floor = 0;
};

struct MonotonicBudgetProfile {
  std::string task;
  std::string model;
  int group_size = kSpeechGroupSize;
  std::vector<std::string> order;                       // cheapest -> costliest
  std::vector<std::pair<std::string, int>> windows;     // route -> diffused count
  std::vector<MonotonicBudgetPairRule> pairs;
};

// Loads & SHA-256 verifies profile.json against kSpeechBudgetProfilePin (throws on tamper).
MonotonicBudgetProfile load_verified_speech_budget_profile(const std::string& profile_json_path);

// Monotonic all-cheaper-feasible route selector. Returns std::nullopt to abstain on task/model mismatch.
std::optional<std::string> select_monotonic_budget_route(
    const MonotonicBudgetProfile& profile,
    std::string_view task,
    std::string_view model,
    std::string_view objective,
    int max_diffused,
    std::int64_t lookup_cost = 0,
    std::int64_t full_cost = 0);

// Uncertain-quarter (64/256) foveated speech routing selector (default-OFF exact identity).
struct FoveatedSelection {
  bool enabled = false;
  int group_size = 0;
  int diffused_count = 0;
  std::vector<int> diffused_indices;  // sorted ascending; empty when enabled == false
};

FoveatedSelection select_uncertain_quarter_foveated(const std::vector<double>& uncertainties,
                                                    int max_diffused = kSpeechFoveatedBudget,
                                                    bool enabled = false);

// LFG runtime integration hook combining Brine frame safety gate + exact-arch hint + YaRN guard.
struct LfgStackOptDecision {
  bool active = false;
  bool brine_vetoed = false;
  std::string hw_arch;
  std::size_t clean_hints_available = 0u;
  YarnSwaResolution yarn_swa;
  std::string reason;
};

LfgStackOptDecision evaluate_lfg_stack_opt_hook(const AtlasLfgBrineFrame& frame,
                                                const AtlasDynamicKneeKey& knee_key,
                                                const YarnSwaPolicy& yarn_policy);

// Deterministic offline self-test/probe bundle for CLI & read-only HTTP /v1/platonic/stack-opt.
nlohmann::json run_stack_opt_runtime_probe(std::string_view arch = "sm89", bool enabled = false);

}  // namespace ingine::wave37
