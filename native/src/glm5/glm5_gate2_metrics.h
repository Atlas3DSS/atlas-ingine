// CUDA-free Phase 2 Gate 2 parity, tiered residency budget, throughput, and pin verification helpers.
#pragma once

#include "glm5/glm5_config.h"
#include "glm5/glm5_gate1_metrics.h"
#include "glm5/glm5_gguf.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ingine::glm5 {

struct Glm5QuantParityRecord {
  std::uint32_t type_id = 0;
  std::string type_name;
  std::uint64_t num_elems = 0;
  std::size_t non_finite_count = 0;
  double max_abs_diff = 0.0;
  double rmse = 0.0;
  bool bit_exact = false;
};

struct Glm5Phase2BudgetMetrics {
  std::uint64_t total_routed_experts = 0;
  std::uint64_t hot_experts = 0;
  std::uint64_t warm_experts = 0;
  std::uint64_t cold_experts = 0;
  int lru_slots = 0;
  std::uint64_t hot_hits = 0;
  std::uint64_t lru_hits = 0;
  std::uint64_t warm_hits = 0;
  std::uint64_t cold_hits = 0;
  std::uint64_t evictions = 0;
  std::uint64_t h2d_bytes = 0;
  std::uint64_t willneed_calls = 0;
  std::uint64_t willneed_bytes = 0;
  std::uint64_t vram_device_bytes = 0;
  std::uint64_t vram_weights_bytes = 0;
  std::uint64_t vram_state_bytes = 0;
  std::uint64_t vram_cache_bytes = 0;
  std::uint64_t host_ram_bytes = 0;
  std::uint64_t mmap_bytes = 0;
  std::uint64_t process_rss_bytes = 0;
  std::uint64_t post_park_freed_bytes = 0;
  bool post_park_bitwise_equal = false;
  bool post_evict_bitwise_equal = false;
  bool post_ckpt_restore_bitwise_equal = false;
  std::uint64_t ckpt_restored_bytes = 0;
  bool cache_on_off_greedy_equal = false;
  bool cache_on_off_full_logits_bitwise_equal = false;

  std::uint64_t vram_budget_limit_bytes = 0;
  std::uint64_t vram_preflight_fixed_bytes = 0;
  std::uint64_t vram_preflight_state_bytes = 0;
  std::uint64_t vram_preflight_scratch_bytes = 0;
  std::uint64_t vram_preflight_min_lru_bytes = 0;
  std::uint64_t vram_preflight_planned_total_bytes = 0;
  bool vram_preflight_fits = false;
  std::uint64_t vram_peak_bytes = 0;
  bool vram_budget_enforced = false;

  bool constrained_tier_expected = false;
  bool constrained_tier_verified = false;
  std::uint64_t reader_wait_events = 0;
  std::uint64_t forced_multislice_evictions = 0;
  std::uint64_t forced_multislice_reader_waits = 0;
  bool forced_multislice_all_hot_bitwise_equal = false;
};

struct Glm5Phase2ThroughputMetrics {
  std::string model_id;
  std::string source_format = "gguf";
  std::uint32_t shard_count = 0;
  std::string kv_cache_mode = "kda_f32_dsa_bf16";
  int prompt_tokens = 0;
  int generated_tokens = 0;
  double prefill_seconds = 0.0;
  double decode_seconds = 0.0;
  double prefill_tok_s = 0.0;
  double decode_tok_s = 0.0;
  double ttft_ms = 0.0;
  double teacher_forced_nll = 0.0;
  double teacher_forced_perplexity = 0.0;
  double greedy_top1_agreement = 0.0;
  double logit_std_min = 0.0;
  bool reference_parity_checked = false;
  double ref_median_abs_diff = 0.0;
  double ref_min_cosine = 0.0;
  double ref_kl_p99 = 0.0;
  std::size_t non_finite_count = 0;
};

struct Glm5Phase2PinShard {
  std::string filename;
  std::uint64_t byte_size = 0;
  std::array<std::uint8_t, 32> sha256{};
  std::string sha256_hex;
};

struct Glm5Phase2PinProfile {
  std::string profile_name;
  std::string hf_repo;
  std::string revision;
  std::vector<Glm5Phase2PinShard> shards;

  std::map<std::string, std::array<std::uint8_t, 32>> digest_map() const;
  std::array<std::uint8_t, 32> expected_manifest_sha256() const;
  std::array<std::uint8_t, 32> verify_gguf_set(const Glm5GgufSet& set) const;
};

struct Glm5RouterExpertScore {
  std::int32_t expert_id = -1;
  float got_score = 0.0f;
  float ref_score = 0.0f;
  double abs_diff = 0.0;
};

struct Glm5RoutingFlipDetail {
  bool present = false;
  int position = -1;
  int moe_layer_idx = -1;
  int layer_id = -1;
  std::string classification;
  std::vector<std::int32_t> got_topk_ids;
  std::vector<std::int32_t> ref_topk_ids;
  std::vector<Glm5RouterExpertScore> got_topk_scores;
  std::vector<Glm5RouterExpertScore> ref_topk_scores;
  std::vector<Glm5RouterExpertScore> leaving_ref_experts;
  std::vector<Glm5RouterExpertScore> entering_got_experts;
  double ref_boundary_gap = 0.0;
  double got_boundary_gap = 0.0;
  double exchange_gap = 0.0;
  double row_max_score_abs_diff = 0.0;
  double row_mean_score_abs_diff = 0.0;
  int row_max_diff_expert_id = -1;
  float row_max_diff_got_score = 0.0f;
  float row_max_diff_ref_score = 0.0f;
};

struct Glm5MoeLayerRoutingSummary {
  int moe_layer_idx = 0;
  int layer_id = 0;
  int total_rows = 0;
  int exact_rows = 0;
  int exact_tie_rows = 0;
  int boundary_flip_rows = 0;
  int unexplained_flip_rows = 0;
  double max_score_abs_diff = 0.0;
  double mean_score_abs_diff = 0.0;
  double max_unexplained_exchange_gap = 0.0;
};

struct Glm5DecodedToolCall {
  std::string id;
  std::string name;
  std::string arguments;
};

struct Glm5Phase2ReferenceEvidence {
  bool bundle_bound = false;
  std::string runtime_id;
  std::string oracle_revision;
  std::string tokenizer_sha256;
  std::string prompt_ids_sha256;
  int positions_checked = 0;
  std::string reference_logits_sha256;
  std::string got_logits_sha256;
  bool moe_routing_checked = false;
  int moe_routing_probes_checked = 0;
  double moe_routing_exact_match_rate = 0.0;
  bool routing_scores_bound = false;
  std::string routing_tie_rule;
  double routing_tie_epsilon = 1e-6;
  double routing_tie_margin_max = 1e-4;
  std::string reference_routing_scores_sha256;
  double moe_routing_tie_resolved_match_rate = 0.0;
  double moe_routing_first_layer_exact_match_rate = 0.0;
  double moe_routing_first_layer_tie_resolved_match_rate = 0.0;
  int moe_routing_exact_ties_count = 0;
  int moe_routing_boundary_flips_count = 0;
  int moe_routing_unexplained_flips_count = 0;
  double moe_routing_max_unexplained_exchange_gap = 0.0;
  std::string reference_routing_sha256;
  std::string got_routing_sha256;
  Glm5RoutingFlipDetail moe_routing_first_any_flip_by_layer;
  Glm5RoutingFlipDetail moe_routing_first_unexplained_flip_by_layer;
  Glm5RoutingFlipDetail moe_routing_first_unexplained_flip_by_pos;
  std::vector<Glm5MoeLayerRoutingSummary> moe_routing_per_layer;
  bool greedy_64tok_ref_checked = false;
  bool greedy_non_monotonic_divergence_ok = false;
  int greedy_ref_prefix_match = 0;
  double greedy_ref_exact_match_rate = 0.0;
  int greedy_first_divergent_index = -1;
  std::int32_t greedy_got_token_at_divergence = -1;
  std::int32_t greedy_ref_token_at_divergence = -1;
  std::vector<std::int32_t> greedy_ref_tokens;
  double nl_first_half_mean_abs_diff = 0.0;
  double nl_second_half_mean_abs_diff = 0.0;
  bool tool_thinking_contract_checked = false;
  bool tool_thinking_contract_passed = false;
  int tool_thinking_cases_passed = 0;
  std::string tool_thinking_fixture_sha256;
  bool tool_thinking_live_checked = false;
  bool tool_thinking_live_parity_passed = false;
  std::string tool_thinking_prompt_ids_sha256;
  std::string tool_thinking_ref_logits_sha256;
  std::string tool_thinking_got_logits_sha256;
  std::string tool_thinking_ref_tokens_sha256;
  std::string tool_thinking_got_tokens_sha256;
  double tool_thinking_ref_median_abs_diff = 0.0;
  double tool_thinking_ref_min_cosine = 0.0;
  double tool_thinking_ref_kl_p99 = 0.0;
  double tool_thinking_top1_agreement = 0.0;
  int tool_thinking_got_tokens_count = 0;
  int tool_thinking_ref_tokens_count = 0;
  std::vector<std::int32_t> tool_thinking_got_tokens;
  std::vector<std::int32_t> tool_thinking_ref_tokens;
  int tool_thinking_got_tool_calls = 0;
  int tool_thinking_ref_tool_calls = 0;
  std::vector<Glm5DecodedToolCall> tool_thinking_got_decoded_tools;
  std::vector<Glm5DecodedToolCall> tool_thinking_ref_decoded_tools;
  std::string tool_thinking_got_reasoning_text;
  std::string tool_thinking_ref_reasoning_text;
  std::string tool_thinking_got_content_text;
  std::string tool_thinking_ref_content_text;
  bool tool_thinking_tool_names_match = false;
  bool tool_thinking_tool_calls_exact_match = false;
  int tool_thinking_got_reasoning_chars = 0;
  int tool_thinking_ref_reasoning_chars = 0;
  std::string tool_thinking_got_finish_reason;
  std::string tool_thinking_ref_finish_reason;
  bool tool_thinking_cross_arm_logits_match = false;
  bool tool_thinking_cross_arm_tokens_match = false;
};

struct Glm5Phase2OutputDigests {
  std::string eval_logits_sha256;
  std::string final_logit_row_sha256;
  std::vector<std::int32_t> cold_greedy_tokens;
  std::string cold_greedy_tokens_sha256;
  std::string cached_greedy_tokens_sha256;
  std::string cache_on_off_full_logits_sha256;
  bool cross_arm_compared = false;
  std::string cross_arm_source_report;
  bool cross_arm_logits_match = false;
  bool cross_arm_greedy_match = false;
};

struct Glm5VramPreflightPlan {
  std::uint64_t vram_budget_limit_bytes = 0;
  std::uint64_t fixed_non_expert_bytes = 0;
  std::uint64_t session_state_bytes = 0;
  std::uint64_t peak_scratch_bytes = 0;
  std::uint64_t total_routed_expert_bytes = 0;
  std::uint64_t max_expert_bundle_bytes = 0;
  std::uint64_t all_hot_ptr_tables_bytes = 0;
  std::uint64_t slice_ptr_bytes = 0;
  std::uint64_t min_lru_vram_bytes = 0;
  std::uint64_t planned_lru_vram_bytes = 0;
  std::uint64_t planned_hot_vram_bytes = 0;
  std::uint64_t planned_total_vram_bytes = 0;
  std::uint64_t planned_hot_experts = 0;
  std::uint64_t planned_warm_experts = 0;
  std::uint64_t planned_cold_experts = 0;
  int planned_lru_slots = 0;
  bool fits_within_budget = false;
  std::string failure_reason = "not_evaluated";
};

struct Glm5Phase2ReferenceBundle {
  std::string runtime_id;
  std::string oracle_repo;
  std::string oracle_revision;
  std::string checkpoint_manifest_sha256;
  std::string tokenizer_sha256;
  std::string chat_template_sha256;
  std::string nl_prompt_text_sha256;
  std::string prompt_ids_sha256;
  std::vector<std::int32_t> prompt_ids;
  int positions_checked = 0;
  std::string reference_logits_sha256;
  std::filesystem::path reference_logits_path;
  std::string reference_routing_sha256;
  int moe_routing_probes_checked = 0;
  std::filesystem::path reference_routing_path;
  bool has_routing_scores = false;
  std::string reference_routing_scores_sha256;
  std::filesystem::path reference_routing_scores_path;
  std::string routing_tie_rule;
  double routing_tie_epsilon = 1e-6;
  double routing_tie_margin_max = 1e-4;
  std::string reference_greedy_tokens_sha256;
  std::vector<std::int32_t> reference_greedy_tokens;
  int greedy_prefix_tokens = 65;

  bool has_tool_thinking_live = false;
  std::string tool_thinking_prompt_text_sha256;
  std::string tool_thinking_prompt_ids_sha256;
  std::vector<std::int32_t> tool_thinking_prompt_ids;
  std::vector<std::int32_t> tool_thinking_prefill_ids;
  std::vector<std::int32_t> tool_thinking_stop_ids;
  int tool_thinking_decode_max_tokens = 128;
  std::string tool_thinking_logits_sha256;
  std::filesystem::path tool_thinking_logits_path;
  std::string tool_thinking_tokens_sha256;
  std::vector<std::int32_t> tool_thinking_tokens;
};

struct Glm5MoeRoutingAuditSummary {
  int total_rows = 0;
  int exact_matched_rows = 0;
  int exact_tie_rows = 0;
  int boundary_flip_rows = 0;
  int unexplained_flip_rows = 0;
  int first_layer_total_rows = 0;
  int first_layer_exact_rows = 0;
  int first_layer_tie_resolved_rows = 0;
  double exact_match_rate = 0.0;
  double tie_resolved_match_rate = 0.0;
  double first_layer_exact_match_rate = 0.0;
  double first_layer_tie_resolved_match_rate = 0.0;
  double max_unexplained_exchange_gap = 0.0;
  bool scores_verified = false;
  Glm5RoutingFlipDetail first_any_flip_by_layer;
  Glm5RoutingFlipDetail first_unexplained_flip_by_layer;
  Glm5RoutingFlipDetail first_unexplained_flip_by_pos;
  std::vector<Glm5MoeLayerRoutingSummary> per_layer_summary;
};

struct Glm5PairedDiagComparison {
  std::string arm_label;
  std::string manifest_sha256;
  Glm5Phase2ReferenceEvidence reference;
  double nl_ref_median_abs_diff = 0.0;
  double nl_ref_min_cosine = 0.0;
  double nl_ref_kl_p99 = 0.0;
  double nl_greedy_top1_agreement = 0.0;
  bool would_pass_nl_logit_gate = false;
  bool would_pass_routing_gate = false;
  bool would_pass_greedy_gate = false;
  bool would_pass_tt_gate = false;
  bool would_pass_all_reference_gates = false;
};

struct Glm5Phase2Report {
  std::string mode = "synthetic";
  bool diagnostic_smoke = false;
  bool causal_replay_only = false;
  bool causal_replay_executed = false;
  bool diagnostic_passed = false;
  bool gpu_present = false;
  std::string gpu_name;
  std::string manifest_sha256;
  bool checkpoint_pin_verified = false;
  Glm5SuiteRunState suite1_quant_parity;
  Glm5SuiteRunState suite2_tier_and_park;
  Glm5SuiteRunState suite3_real_model;
  std::vector<Glm5QuantParityRecord> quant_parity;
  Glm5Phase2BudgetMetrics budget;
  Glm5Phase2ThroughputMetrics throughput;
  Glm5Phase2ReferenceEvidence reference;
  Glm5Phase2OutputDigests outputs;
  std::vector<std::string> skipped_legacy_suite3_checks;
  std::vector<std::string> missing_qualification_evidence;
  int total_failures = 0;
  int stop_signal = 0;
  bool qualified = false;
  std::string qualification_reason = "not_evaluated";
};

Glm5QuantParityRecord compute_quant_parity_record(std::uint32_t type_id, std::span<const float> got,
                                                  std::span<const float> want);

void compute_teacher_forced_nll_and_perplexity(std::span<const float> logits_rows,
                                               std::span<const std::int32_t> target_ids, int vocab_size,
                                               double& out_nll, double& out_ppl, std::size_t& out_non_finite);

double compute_min_logit_row_std(std::span<const float> logits_rows, int n_rows, int vocab_size);

void compute_reference_logit_parity(std::span<const float> got, std::span<const float> ref, int n_rows, int vocab_size,
                                    double& out_median_abs_diff, double& out_min_cosine, double& out_kl_p99,
                                    double& out_top1_agreement);

Glm5Phase2PinProfile load_phase2_pin_profile(const std::filesystem::path& pin_json_path,
                                             std::string_view profile_name);

std::uint64_t compute_glm5_scratch_bytes(const Glm5Config& cfg, int T_cap, int pool_cap, int logits_rows_cap);

Glm5VramPreflightPlan compute_glm5_vram_preflight(
    const Glm5Config& cfg, const Glm5GgufSet& gguf, int max_ctx, int prefill_chunk, Glm5KvFormat kv_fmt,
    Glm5IndexerFormat idx_fmt, std::uint64_t vram_budget_limit_bytes, std::uint64_t warm_ram_budget_bytes,
    std::uint64_t lru_vram_budget_bytes, int min_lru_slots, const std::filesystem::path& expert_profile_path = {});

Glm5Phase2ReferenceBundle load_and_verify_phase2_reference_bundle(
    const std::filesystem::path& manifest_path, std::string_view expected_checkpoint_manifest_sha256);

Glm5MoeRoutingAuditSummary evaluate_moe_routing_with_ties(
    std::span<const std::int32_t> got_topk, std::span<const std::int32_t> ref_topk,
    std::span<const float> got_biased_scores_opt, std::span<const float> ref_biased_scores_opt,
    int probes, int n_moe_layers, int n_expert, int k_used,
    double exact_tie_epsilon = 1e-6, double boundary_margin_max = 1e-4, int dense_lead_layers = 0);

bool evaluate_non_monotonic_logit_drift(std::span<const float> got, std::span<const float> ref,
                                        int n_rows, int vocab_size,
                                        double& out_first_half_mean_abs, double& out_second_half_mean_abs,
                                        double max_ratio = 2.0);

bool evaluate_phase2_qualification(Glm5Phase2Report& report, bool require_suite3 = true,
                                   double max_quant_abs_diff = 1e-6, double max_quant_rmse = 1e-6) noexcept;

bool decoded_tool_names_match(const std::vector<Glm5DecodedToolCall>& got,
                              const std::vector<Glm5DecodedToolCall>& ref) noexcept;

bool decoded_tool_calls_exact_match(const std::vector<Glm5DecodedToolCall>& got,
                                    const std::vector<Glm5DecodedToolCall>& ref) noexcept;

struct Glm5RouterResidualStats {
  std::size_t count = 0;
  std::size_t non_finite_count = 0;
  double max_abs = 0.0;
  double mean_abs = 0.0;
  double median_abs = 0.0;
  double p99_abs = 0.0;
};

struct Glm5ExpertAlignedWeightResidualStats {
  std::size_t total_rows = 0;
  std::size_t exact_set_rows = 0;
  std::size_t internal_rank_swap_rows = 0;
  std::size_t mismatched_set_rows = 0;
  std::size_t total_slots = 0;
  std::size_t matched_expert_pairs_count = 0;
  std::size_t unmatched_expert_slots_count = 0;
  Glm5RouterResidualStats all_matched_pairs_residual;
  Glm5RouterResidualStats exact_set_rows_residual;
};

struct Glm5SharedRouterLayerAudit {
  int moe_layer_idx = 0;
  int layer_id = 0;
  bool is_first_moe_layer_diagnostic = false;
  int total_rows = 0;
  int exact_rows = 0;
  int exact_tie_rows = 0;
  int boundary_flip_rows = 0;
  int unexplained_flip_rows = 0;
  Glm5RouterResidualStats biased_score_residual;
  Glm5RouterResidualStats logit_residual;
  Glm5RouterResidualStats rank_slot_weight_residual;
  Glm5ExpertAlignedWeightResidualStats expert_id_aligned_weight_residual;
};

struct Glm5SharedRouterAuditReport {
  std::string implementation_label;
  std::string reference_label;
  std::string routing_tie_rule = "unordered_topk_set_with_verified_tie_audit_v1";
  double exact_tie_epsilon = 1e-6;
  double boundary_margin_max = 1e-4;
  Glm5MoeRoutingAuditSummary routing_audit;
  Glm5RouterResidualStats overall_biased_score_residual;
  Glm5RouterResidualStats overall_logit_residual;
  Glm5RouterResidualStats overall_rank_slot_weight_residual;
  Glm5ExpertAlignedWeightResidualStats overall_expert_id_aligned_weight_residual;
  std::vector<Glm5SharedRouterLayerAudit> per_layer;
};

struct Glm5CausalPositionSummary {
  int position = 0;
  int total_layers = 0;
  int exact_layers = 0;
  int exact_tie_layers = 0;
  int boundary_flip_layers = 0;
  int unexplained_flip_layers = 0;
  int recovered_from_control_mismatch = 0;
  int still_mismatched = 0;
  int newly_introduced_mismatch = 0;
  Glm5RouterResidualStats biased_score_residual;
};

struct Glm5CausalRowDelta {
  int position = -1;
  int moe_layer_idx = -1;
  int layer_id = -1;
  std::string control_status;
  std::string arm_status;
  std::vector<std::int32_t> native_only_ids;
  std::vector<std::int32_t> oracle_only_ids;
  double row_max_score_abs_diff = 0.0;
};

struct Glm5NegativeControlAudit {
  std::string control_arm_id = "C0_control_free";
  int max_invariant_pos = -1;
  bool all_prefix_positions_bitwise_equal = false;
  int prefix_topk_diff_rows = 0;
  int prefix_score_diff_elements = 0;
  int max_invariant_layer_id = -1;
  bool all_prefix_layers_bitwise_equal = true;
  int prefix_layer_topk_diff_rows = 0;
  int prefix_layer_score_diff_elements = 0;
  int same_layer_invariant_layer_id = -1;
  bool same_layer_free_positions_bitwise_equal = true;
  int same_layer_free_topk_diff_rows = 0;
  int same_layer_free_score_diff_elements = 0;
  bool target_checked = false;
  int target_layer_id = -1;
  int target_position = -1;
  bool target_topk_bitwise_equal_vs_control = false;
  bool target_scores_bitwise_equal_vs_control = false;
  double target_max_abs_diff_vs_control = 0.0;
  std::vector<std::int32_t> target_native_only_ids;
  std::vector<std::int32_t> target_oracle_only_ids;
  bool target_expected_id_diff_matched = false;
};

struct Glm5CausalArmAuditReport {
  std::string arm_id;
  std::string intervention_family;
  std::string reference_label;
  std::string control_arm_id = "C0_control_free";
  int total_rows = 0;
  int imposed_sites_count = 0;
  int free_rows_total = 0;
  int free_exact_rows = 0;
  int free_exact_tie_rows = 0;
  int free_boundary_flip_rows = 0;
  int free_unexplained_flip_rows = 0;
  std::vector<std::pair<int, int>> imposed_sites;
  bool all_imposed_sites_matched_ref = true;
  Glm5RouterResidualStats overall_biased_score_residual;
  int still_matched_count = 0;
  int recovered_from_control_mismatch_count = 0;
  int still_mismatched_count = 0;
  int newly_introduced_mismatch_count = 0;
  std::vector<Glm5CausalRowDelta> recovered_rows;
  std::vector<Glm5CausalRowDelta> still_mismatched_rows;
  std::vector<Glm5CausalRowDelta> newly_introduced_rows;
  std::vector<Glm5MoeLayerRoutingSummary> per_layer;
  std::vector<Glm5CausalPositionSummary> per_position;
  Glm5NegativeControlAudit negative_control;
};

struct Glm5C5L41Pos5WarrantDecision {
  bool warranted = false;
  bool c4_negative_controls_passed = false;
  bool c4_pos8_to_15_cascade_resolved = false;
  bool c4_newly_introduced_zero_vs_c0 = false;
  bool c4_newly_introduced_zero_vs_c3 = false;
  bool c4_l41_pos5_present_with_expected_ids = false;
  bool c4_downstream_pos5_6_mismatch_present = false;
  int c4_free_unexplained_total = 0;
  int c4_pos8_to_15_free_unexplained = 0;
  int c4_newly_introduced_vs_c0 = 0;
  int c4_newly_introduced_vs_c3 = 0;
  int c4_recovered_vs_c3 = 0;
  std::vector<std::string> downstream_pos5_6_sites_present;
  std::string decision_reason;
};

Glm5RouterResidualStats compute_router_residual_stats(std::span<const float> got, std::span<const float> ref);

Glm5ExpertAlignedWeightResidualStats compute_expert_id_aligned_weight_residual(
    std::span<const std::int32_t> got_topk, std::span<const std::int32_t> ref_topk,
    std::span<const float> got_weights, std::span<const float> ref_weights,
    int rows, int k_used);

Glm5SharedRouterAuditReport audit_shared_router_inputs(
    std::string_view implementation_label, std::string_view reference_label,
    std::span<const std::int32_t> got_topk, std::span<const std::int32_t> ref_topk,
    std::span<const float> got_biased_scores, std::span<const float> ref_biased_scores,
    std::span<const float> got_logits_opt, std::span<const float> ref_logits_opt,
    std::span<const float> got_weights_opt, std::span<const float> ref_weights_opt,
    int probes, int n_moe_layers, int n_expert, int k_used,
    double exact_tie_epsilon = 1e-6, double boundary_margin_max = 1e-4, int dense_lead_layers = 0);

Glm5CausalArmAuditReport audit_causal_intervention_arm(
    std::string_view arm_id, std::string_view intervention_family, std::string_view reference_label,
    std::span<const std::int32_t> arm_topk, std::span<const float> arm_biased_scores,
    std::span<const std::int32_t> control_topk, std::span<const float> control_biased_scores,
    std::span<const std::int32_t> ref_topk, std::span<const float> ref_biased_scores,
    int probes, int n_moe_layers, int n_expert, int k_used,
    std::span<const std::pair<int, int>> imposed_sites,
    int max_invariant_pos, int neg_ctrl_layer_id, int neg_ctrl_pos,
    std::span<const std::int32_t> expected_neg_ctrl_native_only_ids = {},
    std::span<const std::int32_t> expected_neg_ctrl_oracle_only_ids = {},
    double exact_tie_epsilon = 1e-6, double boundary_margin_max = 1e-4, int dense_lead_layers = 0,
    std::string_view control_arm_id = "C0_control_free",
    int max_invariant_layer_id = -1, int same_layer_invariant_layer_id = -1);

Glm5C5L41Pos5WarrantDecision evaluate_c5_l41_pos5_warrant(
    const Glm5CausalArmAuditReport& aud_c4_vs_c0,
    const Glm5CausalArmAuditReport& aud_c4_vs_c3,
    int max_pos8_to_15_unexplained = 2,
    int max_total_unexplained = 6);

std::string compute_causal_mismatch_signature_sha256(const Glm5CausalArmAuditReport& rep);

nlohmann::ordered_json router_residual_stats_to_json(const Glm5RouterResidualStats& s);
nlohmann::ordered_json expert_aligned_weight_residual_to_json(const Glm5ExpertAlignedWeightResidualStats& s);
nlohmann::ordered_json shared_router_audit_to_json(const Glm5SharedRouterAuditReport& rep);
nlohmann::ordered_json causal_arm_audit_to_json(const Glm5CausalArmAuditReport& rep);
nlohmann::ordered_json c5_l41_pos5_warrant_to_json(const Glm5C5L41Pos5WarrantDecision& d);

nlohmann::ordered_json routing_flip_detail_to_json(const Glm5RoutingFlipDetail& detail);
nlohmann::ordered_json moe_layer_routing_summary_to_json(const Glm5MoeLayerRoutingSummary& summary);
nlohmann::ordered_json decoded_tool_calls_to_json(const std::vector<Glm5DecodedToolCall>& tools);
nlohmann::ordered_json paired_diag_comparison_to_json(const Glm5PairedDiagComparison& cmp);
nlohmann::ordered_json phase2_report_to_json(const Glm5Phase2Report& report);

}  // namespace ingine::glm5
