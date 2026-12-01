#pragma once

// Zero-CUDA Phase 2 offline/cross-engine verification, DS41REFv1 binary reference artifact
// I/O, JSONL prompt/baseline loaders, telemetry schema, and Gate 2 coverage evaluation (#833).
// Never include CUDA headers from this translation unit.

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace ingine::model::deepseek {

struct DeepSeekPromptCase {
  std::string id;
  std::string group;
  std::string prompt;
};

struct DeepSeekReferenceAnswer {
  std::string id;
  std::string group;
  std::string label;
  std::string content;
  std::string reasoning_content;
  std::string finish_reason;
  int64_t prompt_tokens = 0;
  int64_t completion_tokens = 0;
  int64_t cached_tokens = 0;
  double wall_s = 0.0;
};

// All 18 required #821/#833/#835 Phase 2 observability keys.
struct DeepSeekPhase2Telemetry {
  double ttft_ms = 0.0;
  double decode_tok_s = 0.0;
  double prefill_tok_s = 0.0;
  uint64_t peak_vram_bytes = 0;
  uint64_t peak_rss_bytes = 0;
  uint64_t engram_mmap_rss_bytes = 0;
  uint64_t engram_page_faults = 0;
  uint64_t lru_hits = 0;
  uint64_t lru_misses = 0;
  uint64_t lru_evictions = 0;
  double pcie_h2d_ms = 0.0;
  double pcie_h2d_gb = 0.0;
  uint64_t nvme_expert_fallbacks = 0;
  bool csa_candidates_used = false;
  uint64_t csa_candidates_avg_kept_tokens = 0;
  uint64_t csa_candidates_max_context = 0;
  bool shard_digests_verified = false;
  uint64_t prefix_checkpoint_bytes = 0;
};

struct DeepSeekLogitComparison {
  size_t vocab_size = 0;
  bool size_matched = false;
  bool all_finite = false;
  int32_t got_argmax = -1;
  int32_t ref_argmax = -1;
  double got_top1_val = 0.0;
  double got_top2_val = 0.0;
  double ref_top1_val = 0.0;
  double ref_top2_val = 0.0;
  double top1_margin_got = 0.0;
  double top1_margin_ref = 0.0;
  bool argmax_exact = false;
  bool near_tie_flagged = false;
  bool exact_byte_match = false;
  double cosine_sim = 0.0;
  double kl_ref_got = 0.0;  // KL(softmax(ref) || softmax(got))
  double max_abs = 0.0;
  double l2_diff = 0.0;
  bool passed_cross_engine = false;  // cos >= 0.9999 && KL <= 1e-4 && max_abs <= 0.05 && argmax_exact (near_tie_flagged separate)
  bool passed_strict_bitlock = false;
};

DeepSeekLogitComparison compare_logit_distributions(std::span<const float> got,
                                                    std::span<const float> ref,
                                                    double min_cosine = 0.9999,
                                                    double max_kl = 1e-4,
                                                    double max_abs_tol = 0.05,
                                                    double near_tie_margin = 1e-3);

// Immutable binary reference artifact captured from oracle/llama.cpp (`DS41REFv1`).
struct DeepSeekRefPromptRecord {
  std::string id;
  std::string group;
  std::vector<int32_t> prompt_token_ids;
  std::vector<int32_t> decode_token_ids;
  std::vector<int32_t> capture_positions;  // pos indices of prefill_last + decode steps
  int32_t vocab_size = 0;
  std::vector<float> logits_flat;          // [capture_positions.size(), vocab_size]
};

struct DeepSeekRefBundle {
  std::string format = "DS41REFv1";
  std::string ref_engine;
  std::string model_pack_id;
  std::string weight_manifest_sha256;
  std::string shard_set_sha256;
  std::string tokenizer_sha256;
  std::string prompts_sha256;
  std::vector<DeepSeekRefPromptRecord> records;
};

bool write_deepseek_ref_file_atomic(const DeepSeekRefBundle& bundle,
                                    const std::filesystem::path& path,
                                    std::string* out_sha256,
                                    std::string* err);

bool read_deepseek_ref_file_verified(const std::filesystem::path& path,
                                     const std::string& expected_sha256,
                                     DeepSeekRefBundle* out,
                                     std::string* err);

bool load_verified_prompts_jsonl(const std::filesystem::path& path,
                                 const std::string& expected_sha256,
                                 std::vector<DeepSeekPromptCase>* out,
                                 std::string* err);

bool load_verified_reference_answers_jsonl(const std::filesystem::path& path,
                                           const std::string& expected_sha256,
                                           std::vector<DeepSeekReferenceAnswer>* out,
                                           std::string* err);

struct DeepSeekGate2RowStatus {
  std::string name;
  std::string status;  // "pass", "fail", "skipped_diagnostic", or "missing_checkpoint"
  bool passed = false;
  double metric = 0.0;
  std::string detail;
};

struct DeepSeekGate2CoverageSummary {
  std::string mode;             // "qualification" or "diagnostic"
  std::string coverage_status;  // "complete_qualified", "incomplete_diagnostic", or "failed"
  bool complete_coverage = false;
  bool executed_checks_passed = false;
  bool model_pins_verified = false;
  bool qualification_passed = false;
  bool all_passed = false;
  size_t required_row_count = 0;
  size_t passed_required_row_count = 0;
  std::vector<std::string> missing_required_rows;
  std::vector<std::string> failed_rows;
};

const std::vector<std::string>& deepseek_gate2_required_row_names();
DeepSeekGate2CoverageSummary evaluate_deepseek_gate2_coverage(std::span<const DeepSeekGate2RowStatus> rows,
                                                               bool diagnostic_mode,
                                                               bool model_pins_verified);

std::string telemetry_to_json_string(const DeepSeekPhase2Telemetry& t);

}  // namespace ingine::model::deepseek
