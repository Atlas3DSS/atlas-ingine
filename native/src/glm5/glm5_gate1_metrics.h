// CUDA-free Phase 1 Gate 1 parity scoring, hash-bound oracle route trace verification, and atomic JSON helpers.
#pragma once

#include "glm5/glm5_config.h"
#include "glm5/glm5_ref_cpu.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ingine::glm5 {

inline constexpr std::string_view kPinnedGlm5BigGgufSha256 =
    "f50b897e7e0f5cb76d9814048c13b49c61716eb1956a5d233d9c8a4efb750e96";
inline constexpr std::string_view kPinnedGlm5BigGoldenSha256 =
    "f2d452726ab74704c35fa1c9f311ff1e86e05904749ab8da8131862d1c9918b0";
inline constexpr std::string_view kPinnedGlm5BigOracleTraceManifestSha256 =
    "4d792bc45ff8b7cfd4bc2698914bf14ad2b2cba0a53c904008dbd28b021d284c";

struct Glm5Gate1Thresholds {
  double synth_seam_max_abs = 1e-4;
  double kl_p99_max = 1e-5;
  double top1_min = 0.99;
  double stream_vs_batch_max_abs = 1e-5;
  double mutation_min_shift = 1e-2;
  double ablation_min_shift = 1e-3;
  double router_boundary_margin_max = 1e-4;
};

struct Glm5Top1Mismatch {
  int pos = 0;
  std::int32_t got_argmax = -1;
  std::int32_t want_argmax = -1;
  double want_top1_margin = 0.0;
  double got_margin = 0.0;
  double kl = 0.0;
};

struct Glm5LogitParityMetrics {
  int n_tokens = 0;
  int vocab_size = 0;
  std::size_t non_finite_count = 0;
  double max_abs_diff = 0.0;
  double median_col_max_abs = 0.0;
  double p99_col_max_abs = 0.0;
  double kl_p50 = 0.0;
  double kl_p99 = 0.0;
  double kl_max = 0.0;
  int top1_matches = 0;
  double top1_agreement = 0.0;
  double min_cosine = 1.0;
  double mean_cosine = 1.0;
  std::vector<Glm5Top1Mismatch> mismatches;
};

struct Glm5NegativeControlResult {
  bool passed = false;
  bool non_empty = false;
  bool same_size = false;
  bool baseline_finite = false;
  bool perturbed_finite = false;
  bool shift_finite = false;
  std::size_t baseline_size = 0;
  std::size_t perturbed_size = 0;
  double max_abs_shift = std::numeric_limits<double>::quiet_NaN();
  double min_shift = 0.0;
  std::string reason;
};

struct Glm5RouteLayerTrace {
  int layer = -1;
  bool expert_sets_equal = true;
  double ref_boundary_gap = std::numeric_limits<double>::infinity();
  double gpu_boundary_gap = std::numeric_limits<double>::infinity();
  std::vector<std::int32_t> gpu_topk;
  std::vector<std::int32_t> ref_topk;
  std::vector<float> ref_biased_scores;
  std::vector<float> gpu_biased_scores;
};

struct Glm5RouteDivergenceAudit {
  int pos = -1;
  int expected_layer_count = 0;
  int checked_layer_count = 0;
  bool all_layers_checked = false;
  int valid_ref_layer_count = 0;
  int valid_gpu_layer_count = 0;
  std::vector<int> checked_layers;
  bool route_diverged = false;
  bool explained_by_boundary = false;
  int first_divergent_layer = -1;
  double first_divergent_ref_gap = std::numeric_limits<double>::infinity();
  double first_divergent_gpu_gap = std::numeric_limits<double>::infinity();
  double min_gpu_boundary_gap_all_layers = std::numeric_limits<double>::infinity();
  int min_gpu_boundary_layer = -1;
  std::vector<std::int32_t> first_divergent_gpu_topk;
  std::vector<std::int32_t> first_divergent_ref_topk;
  int divergent_layer_count = 0;
  bool first_divergent_ref_set_valid = false;
  bool first_divergent_gpu_set_valid = false;
  double first_divergent_actual_exchange_ref_gap = std::numeric_limits<double>::infinity();
  std::vector<std::int32_t> first_divergent_leaving_ids;
  std::vector<std::int32_t> first_divergent_entering_ids;
  std::vector<double> first_divergent_leaving_ref_scores;
  std::vector<double> first_divergent_entering_ref_scores;
  std::string explanation_status = "unexplained_no_route_divergence";
};

struct Glm5OracleRouteTrace {
  std::filesystem::path manifest_path;
  std::string manifest_sha256;
  std::string oracle_source;
  std::string oracle_script_sha256;
  std::string fixture_generator_sha256;
  std::string fixture_name;
  int fixture_seed = 0;
  std::string fixture_gguf_sha256;
  std::string golden_logits_sha256;
  std::string tokens_sha256;
  std::string oracle_logits_sha256;
  int n_tokens = 0;
  int vocab_size = 0;
  int n_layers = 0;
  int n_layer_dense_lead = 0;
  int n_moe_layers = 0;
  int n_expert = 0;
  int n_expert_used = 0;
  int oracle_vs_golden_top1_matches = 0;
  double oracle_vs_golden_max_abs = 0.0;
  double oracle_vs_golden_kl_p99 = 0.0;
  std::string oracle_argmax_sha256;
  std::string oracle_topk_sha256;
  std::string oracle_probs_biased_sha256;
  std::size_t verified_rows = 0;
  std::vector<std::int32_t> oracle_argmax;
  std::vector<std::int32_t> oracle_topk;
  std::vector<float> oracle_probs_biased;

  std::span<const std::int32_t> topk_row(int moe_idx, int pos) const;
  std::span<const float> probs_biased_row(int moe_idx, int pos) const;
};

struct Glm5MismatchLayerRecord {
  int layer = -1;
  bool oracle_vs_gpu_sets_equal = true;
  double oracle_boundary_gap = std::numeric_limits<double>::infinity();
  double gpu_boundary_gap = std::numeric_limits<double>::infinity();
  std::vector<std::int32_t> oracle_topk;
  std::vector<std::int32_t> gpu_topk;
  std::vector<float> oracle_biased_scores;
  std::vector<float> gpu_biased_scores;

  bool has_cpp_trace = false;
  bool gpu_vs_cpp_sets_equal = false;
  double cpp_boundary_gap = std::numeric_limits<double>::infinity();
  double gpu_vs_cpp_max_score_abs_diff = std::numeric_limits<double>::infinity();
  std::vector<std::int32_t> cpp_topk;
  std::vector<float> cpp_biased_scores;
};

struct Glm5MismatchQualificationRecord {
  int pos = -1;
  std::int32_t got_argmax = -1;
  std::int32_t want_argmax = -1;
  std::int32_t oracle_argmax = -1;
  bool oracle_matches_golden_argmax = false;
  bool has_cpp_trace = false;
  std::int32_t cpp_ref_argmax = -1;
  bool gpu_matches_cpp_ref_argmax = false;
  double want_top1_margin = 0.0;
  double got_margin = 0.0;
  double kl = 0.0;
  bool trace_complete = false;
  bool qualified = false;
  bool output_causality_verified = false;
  std::string output_causality_status = "unverified_missing_routed_reference";
  std::string qualification_reason = "unexplained";
  bool gpu_vs_cpp_logits_checked = false;
  double gpu_vs_cpp_logit_max_abs = std::numeric_limits<double>::infinity();
  double gpu_vs_cpp_logit_kl = std::numeric_limits<double>::infinity();
  Glm5RouteDivergenceAudit oracle_audit;
  Glm5RouteDivergenceAudit gpu_vs_cpp_audit;
  int gpu_vs_cpp_equal_layer_count = 0;
  double gpu_vs_cpp_max_score_abs_diff = std::numeric_limits<double>::infinity();
  std::vector<Glm5MismatchLayerRecord> layers;
};

struct Glm5SuiteRunState {
  bool ran = false;
  bool skipped = false;
  bool passed = false;
};

struct Glm5Gate1QualificationSummary {
  bool qualified = false;
  bool all_three_suites_ran = false;
  std::string reason;
};

Glm5LogitParityMetrics compute_logit_parity(std::span<const float> got, std::span<const float> want, int n_tokens,
                                            int vocab_size);

double compute_max_abs_diff(std::span<const float> a, std::span<const float> b) noexcept;

Glm5NegativeControlResult evaluate_negative_control_shift(std::span<const float> perturbed,
                                                        std::span<const float> baseline, double min_shift);

std::vector<float> read_f32_file_strict(const std::filesystem::path& path, std::size_t expected_elems = 0);
std::vector<std::int32_t> read_i32_file_strict(const std::filesystem::path& path, std::size_t expected_elems = 0);

bool bitwise_equal_f32(std::span<const float> a, std::span<const float> b) noexcept;

// Computes the exact rank-(k_used) vs rank-(k_used + 1) biased routing probability gap
// for one token row [n_expert]. Returns +inf if k_used >= n_expert.
double min_router_boundary_gap(std::span<const float> biased_probs_row, int n_expert, int k_used);

// Validates that `topk` has `k_used` unique expert IDs in `[0, n_expert)`, `biased_scores` has
// `n_expert` finite values, and every selected expert scores >= every unselected expert.
bool moe_topk_valid_for_scores(std::span<const std::int32_t> topk, std::span<const float> biased_scores,
                               int n_expert, int k_used);

// Compares unordered top-k expert ID sets between GPU and reference; validates bounds and uniqueness.
bool moe_expert_sets_equal(std::span<const std::int32_t> gpu_topk, std::span<const std::int32_t> ref_topk,
                           int n_expert, int k_used);

// Audits per-layer GPU vs reference expert-ID traces across all expected MoE layers; validates every layer's
// sets against its score rows and only passes if all layers are checked/valid and the actual exchanged IDs
// at the earliest divergent layer fit boundary_margin_max in the reference score row.
Glm5RouteDivergenceAudit audit_moe_route_divergence(int pos, std::span<const Glm5RouteLayerTrace> layers,
                                                    double boundary_margin_max, int expected_layer_count = 0);

// Resolves the required manifest SHA-256 pin: preserves the canonical glm5-big pin whenever the fixture GGUF
// matches kPinnedGlm5BigGgufSha256 (even if the manifest path is relocated) and requires an explicit 64-hex pin
// for any non-canonical fixture.
std::string resolve_oracle_trace_manifest_pin(std::string_view live_fixture_gguf_sha256,
                                              std::string_view expected_manifest_sha256);

// Loads and fail-closed verifies the hash-bound companion oracle route trace against config, fixture GGUF
// SHA-256, input tokens, golden result_output logits, and non-empty 64-hex expected manifest SHA-256 pin.
Glm5OracleRouteTrace load_and_verify_oracle_route_trace(const std::filesystem::path& manifest_path,
                                                        const Glm5Config& cfg,
                                                        std::string_view live_fixture_gguf_sha256,
                                                        std::span<const std::int32_t> tokens,
                                                        std::span<const float> golden_logits,
                                                        std::string_view expected_manifest_sha256);

// Qualifies one Suite 3 top-1 mismatch against the verified companion oracle route trace, requiring routed
// C++ reference support for the actual output token (and logit row when provided) alongside the boundary check.
Glm5MismatchQualificationRecord qualify_suite3_mismatch(
    const Glm5Config& cfg, const Glm5Top1Mismatch& mm, const Glm5OracleRouteTrace& oracle_trace,
    const Glm5ForwardTrace& gpu_trace, int prefix_len, const Glm5ForwardTrace* cpp_trace,
    std::int32_t cpp_ref_argmax, double boundary_margin_max,
    std::span<const float> gpu_logits_row = {}, std::span<const float> cpp_logits_row = {},
    double max_cpp_logit_kl = 1e-5);

nlohmann::ordered_json oracle_route_trace_json(const Glm5OracleRouteTrace& trace);
nlohmann::ordered_json mismatch_qualification_json(const Glm5MismatchQualificationRecord& rec);

bool evaluate_gate1_logit_parity(const Glm5LogitParityMetrics& m, double kl_p99_max = 1e-5,
                                 double top1_min = 0.99) noexcept;

Glm5Gate1QualificationSummary evaluate_gate1_qualification(const Glm5SuiteRunState& suite1_units,
                                                           const Glm5SuiteRunState& suite2_synth,
                                                           const Glm5SuiteRunState& suite3_big, int total_failures,
                                                           int stop_signal = 0);

bool write_json_atomic(const std::filesystem::path& target, const nlohmann::ordered_json& doc);

}  // namespace ingine::glm5
