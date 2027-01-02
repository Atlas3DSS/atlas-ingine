// SPDX-License-Identifier: Apache-2.0
// Pure C++20 CPU Speculative Front-End Drafter, C_bar-Specialist Neural Draft Interface,
// DominatorBytecodeVM (0x10..0x14), and 4-Type M03 Brine Sparse Domain-Functional Index.
//
// Contract: schemas/speculative-cascade.schema.json (speculative_cascade/v1)
// Routes:   CLI  `ingine-wave37-emit --speculative-cascade`
//           HTTP `GET /v1/platonic/speculative-cascade`
//
// Hard invariants:
//   - CPU-only (zero GPU/CUDA/HIP/POSIX dependencies)
//   - Hard r_to_w == 0 exact output parity under batched Stage-2 verification
//   - Strict Toggle-OFF == 0.0 exact bypass
//   - Zero permanent rent for ephemeral Hedge recalibration; <= 256 B rent for T8 templates
//   - All three knee dials (warm_rel_bpt_thresh, recal_lr, type4_min_mi_bits) parameterized at runtime
//   - S=0 epistemic hygiene: certifies_zero_unknowns=false, external_api_calls=0, zero_pickle=true
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace ingine::wave37 {

// ---------------------------------------------------------------------------
// 1. Parameterized Knee Dials (zero hardcoded magic numbers)
// ---------------------------------------------------------------------------
struct SpeculativeKneeDials {
  double warm_rel_bpt_thresh = 0.10;  // M92 causal warm-prefix relational LLR threshold (catches stealth-scrambled OOD)
  double recal_lr = 0.08;             // Ephemeral 1-scalar Hedge recalibration learning rate (0 B permanent rent)
  double type4_min_mi_bits = 0.20;    // Type-IV diphthong seam minimum debiased lag-1 MI

  void validate() const;
};

// ---------------------------------------------------------------------------
// 2. DominatorBytecodeVM (0x10..0x14, <= 64 nodes, uint64_t bitsets)
// ---------------------------------------------------------------------------
inline constexpr std::uint8_t kOpHuntScore = 0x10u;
inline constexpr std::uint8_t kOpM08Verify = 0x11u;
inline constexpr std::uint8_t kOpCdclPop = 0x12u;
inline constexpr std::uint8_t kOpRatchetCommit = 0x13u;
inline constexpr std::uint8_t kOpBatonBackjump = 0x14u;

inline constexpr std::uint32_t kFlagProvenLaw = (1u << 0);
inline constexpr std::uint32_t kFlagHasM08Verifier = (1u << 1);

struct DominatorNodeSpec {
  std::string node_id;
  int idx = 0;
  int parent_idx = -1;
  double prior_p = 0.5;
  double eval_cost = 1.0;
  std::uint32_t flags = kFlagHasM08Verifier;
  std::uint64_t reach_mask = 0;
  int reach_size = 1;
  double initial_hunt_score = 0.0;
  std::string state = "ALIVE";
};

struct DominatorTraceStep {
  int step = 0;
  std::uint8_t opcode = kOpHuntScore;
  std::string mnemonic;
  std::string node_id;
  std::string detail;
};

struct DominatorVmRunResult {
  std::vector<DominatorNodeSpec> nodes;
  std::uint64_t dead_mask = 0;
  std::uint64_t certified_mask = 0;
  std::uint64_t tested_mask = 0;
  int dead_nodes_popped = 0;
  double dominator_vm_cost = 0.0;
  double naive_all_test_cost = 0.0;
  double cost_saved_pct = 0.0;
  std::vector<DominatorTraceStep> trace;
};

class DominatorBytecodeVM {
 public:
  int add_node(const std::string& node_id, int parent_idx, double prior_p, double eval_cost,
               std::uint32_t flags = kFlagHasM08Verifier);
  void finalize_dag();

  [[nodiscard]] double op_hunt_score(int idx) const;
  [[nodiscard]] int select_next_hunt_target() const;
  int op_cdcl_pop(int idx, const std::string& reason = "M08_FAIL");
  void op_ratchet_commit(int idx);
  [[nodiscard]] DominatorVmRunResult run(const std::function<bool(const std::string&)>& m08_oracle);

  [[nodiscard]] std::uint64_t dead_mask() const noexcept { return dead_mask_; }
  [[nodiscard]] std::uint64_t certified_mask() const noexcept { return certified_mask_; }
  [[nodiscard]] std::uint64_t tested_mask() const noexcept { return tested_mask_; }

 private:
  std::vector<DominatorNodeSpec> nodes_;
  bool finalized_ = false;
  std::uint64_t dead_mask_ = 0;
  std::uint64_t certified_mask_ = 0;
  std::uint64_t tested_mask_ = 0;
  std::vector<DominatorTraceStep> trace_;
};

// ---------------------------------------------------------------------------
// 3. M92 Relational Guard (Miller-Madow 1955 MI + Warm-Prefix Relational LLR)
// ---------------------------------------------------------------------------
struct M92GuardMetrics {
  double h1 = 0.0;
  double mi1 = 0.0;
  double vocab_overlap = 0.0;
  double l1_dist = 0.0;
  double warm_rel_bpt = 0.0;
  bool h1_ok = false;
  bool mi_ok = false;
  bool voc_ok = false;
  bool l1_ok = false;
  bool rel_ok = false;

  [[nodiscard]] bool all_ok() const noexcept { return h1_ok && mi_ok && voc_ok && l1_ok && rel_ok; }
};

struct M92DomainFences {
  double h1_lo = 0.5;
  double h1_hi = 7.5;
  double min_vocab_overlap = 0.50;
  double max_home_l1 = 0.90;
  double min_bigram_mi_bits = 0.15;
  double warm_rel_bpt_thresh = 0.10;
  int archived_type2_count = 0;
  bool all_type2_still_blocked = true;
};

struct HomeReferenceModel {
  static constexpr int kVocab = 256;
  std::array<double, kVocab> unigram_prob{};
  std::array<bool, kVocab> vocab_present{};
  std::vector<std::array<double, kVocab>> bigram_prob;  // 256 x 256 smoothed home transitions
  double home_h1 = 0.0;
  double home_mi1 = 0.0;
  M92DomainFences fences;

  static HomeReferenceModel fit_from_corpus(std::span<const int> tokens, const SpeculativeKneeDials& dials);
};

// Compute Miller-Madow (1955) debiased lag-1 MI and Shannon unigram entropy H1.
void compute_h1_and_miller_madow_mi1(std::span<const int> tokens, double& out_h1, double& out_mi1);

// Evaluate M92 guard (unigram H1, debiased MI, vocab overlap, home L1, and causal warm-prefix relational LLR).
M92GuardMetrics evaluate_m92_guard(std::span<const int> tokens, const HomeReferenceModel& home,
                                   const M92DomainFences& fences, int warm_prefix = 64);

// ---------------------------------------------------------------------------
// 4. T8 Smash-to-Pass Fixed Templates (<= 256 B rent each, held-out MDL gate)
// ---------------------------------------------------------------------------
struct SmashTemplateResult {
  std::string stream_tag;
  std::string template_id = "REJECTED_NO_SIMPLE_TEMPLATE";
  int rent_bytes = 0;
  double heldout_net_mdl_bits = 0.0;
  double raw_gain_bits = 0.0;
  bool admitted = false;
  int period_k = 0;  // populated when template_id == "TPL_PERIOD_K"
};

SmashTemplateResult run_t8_smash_to_pass(const std::string& stream_tag, std::span<const int> tokens,
                                         double split_frac = 0.5);

// ---------------------------------------------------------------------------
// 5. Stage-0 CPU Front-End Drafter (CTW-KT D6 + PPM-C O4 + VL>=6 + T8 + Hedge)
// ---------------------------------------------------------------------------
struct CpuDraftStep {
  std::vector<int> tokens;
  std::vector<double> margins;
  std::string source_layer;
};

class CpuSpeculativeDrafter {
 public:
  explicit CpuSpeculativeDrafter(const SpeculativeKneeDials& dials = {});

  void reset();
  void set_active_template(const SmashTemplateResult& tpl);
  void observe(int token);
  [[nodiscard]] double predict_prob(int token, double home_uni_prob) const;
  [[nodiscard]] CpuDraftStep propose(std::span<const int> history, int max_k, double margin_thresh = 0.42) const;

  // Ephemeral 1-scalar Hedge recalibration (0 B permanent rent)
  void update_hedge(double p_base, double p_phi);
  [[nodiscard]] double current_alpha() const noexcept { return w_phi_ / (w_base_ + w_phi_); }
  [[nodiscard]] const SmashTemplateResult& active_template() const noexcept { return tpl_; }

 private:
  static constexpr int kMaxOrder = 4;
  static constexpr int kVlMinLen = 6;
  static constexpr int kVlMaxLen = 16;
  static constexpr std::size_t kTableSize = 1u << 14;  // 16384 slots, zero heap churn per token

  struct ContextSlot {
    std::uint64_t hash = 0;
    std::uint32_t total = 0;
    std::uint8_t top1_tok = 0;
    std::uint32_t top1_cnt = 0;
    std::uint8_t top2_tok = 0;
    std::uint32_t top2_cnt = 0;
    std::uint16_t unique_syms = 0;
    bool used = false;
  };

  struct VlSlot {
    std::uint64_t hash = 0;
    std::uint32_t end_pos = 0;  // index of last token in matched suffix
    bool used = false;
  };

  SpeculativeKneeDials dials_;
  SmashTemplateResult tpl_;
  std::vector<int> history_;
  std::array<std::uint32_t, 256> unigram_counts_{};
  std::uint64_t total_observed_ = 0;

  // Orders 1..4 for CTW/KT recursive weighting & PPM-C escape cascade
  std::array<std::vector<ContextSlot>, kMaxOrder> ctx_tables_;
  // Exact VL suffix match cursor (lengths 6, 8, 12, 16)
  std::array<std::vector<VlSlot>, 4> vl_tables_;
  // T8 order-1 / delta / skip-1 lightweight counts (<= 256 B semantic footprint)
  std::array<std::uint8_t, 256> t8_o1_next_{};
  std::array<std::uint16_t, 256> t8_o1_cnt_{};
  std::array<std::uint32_t, 256> t8_delta_cnt_{};
  int t8_best_delta_ = 0;
  std::uint32_t t8_best_delta_cnt_ = 0;
  std::array<std::uint8_t, 256> t8_skip1_next_{};
  std::array<std::uint16_t, 256> t8_skip1_cnt_{};

  double w_base_ = 0.5;
  double w_phi_ = 0.5;

  [[nodiscard]] static std::uint64_t hash_suffix(std::span<const int> hist, int len) noexcept;
  [[nodiscard]] const ContextSlot* lookup_ctx(int order, std::uint64_t h) const noexcept;
  void update_ctx(int order, std::uint64_t h, int next_tok) noexcept;
  [[nodiscard]] int lookup_vl_match_end(std::span<const int> hist, int& out_len) const noexcept;
  [[nodiscard]] bool predict_next_ctw_ppm(std::span<const int> hist, int& out_tok, double& out_prob,
                                          std::string& out_layer) const noexcept;
  [[nodiscard]] bool predict_next_t8(std::span<const int> hist, int& out_tok, double& out_conf) const noexcept;
};

// ---------------------------------------------------------------------------
// 6. Stage-1 C_bar-Specialist Neural Draft Interface & Stage-2 Exact Verifier
// ---------------------------------------------------------------------------
struct CBarProposal {
  std::vector<int> tokens;
  std::vector<double> margins;
  std::string drafter_tag;
};

class ICBarSpecialistDrafter {
 public:
  virtual ~ICBarSpecialistDrafter() = default;
  [[nodiscard]] virtual std::string name() const = 0;
  [[nodiscard]] virtual bool is_attached() const = 0;
  [[nodiscard]] virtual CBarProposal propose_cbar(std::span<const int> prefix, int max_k) = 0;
  virtual void observe_verified(std::span<const int> committed_tokens) = 0;
};

// Default CPU-only prep pass-through stub (0 GPU weights, escalates cleanly to Stage-2 target verifier).
class StubCBarSpecialistDrafter final : public ICBarSpecialistDrafter {
 public:
  [[nodiscard]] std::string name() const override { return "StubCBarSpecialistDrafter"; }
  [[nodiscard]] bool is_attached() const override { return false; }
  [[nodiscard]] CBarProposal propose_cbar(std::span<const int>, int) override { return {}; }
  void observe_verified(std::span<const int>) override {}
};

using ExactTargetOracleFn = std::function<int(std::span<const int> prefix, std::size_t pos)>;

struct CascadeRunMetrics {
  std::string stream_profile;
  std::uint64_t tokens_total = 0;
  std::uint64_t cpu_tree_t8_accepted = 0;
  std::uint64_t c_bar_escalated = 0;
  double cpu_draft_acceptance_pct = 0.0;
  double c_bar_escalation_pct = 0.0;
  double target_llm_wake_reduction_pct = 0.0;
  std::uint64_t r_to_w_violations = 0;
  bool exact_parity_verified = true;
  std::string m92_state = "ABSTAIN_OOD";
  M92GuardMetrics m92_guard;
  double cpu_us_per_token = 0.0;
  double final_alpha = 0.0;
  double delta_bpt = 0.0;
  double delta_bits = 0.0;
  std::vector<std::string> active_drafter_layers;
  std::string winning_template = "REJECTED_NO_SIMPLE_TEMPLATE";

  bool stage1_attached = false;
  std::string stage1_status = "S0_UNVERIFIED_SLOT_CPU_PREP";
  int max_draft_span_k = 8;
  std::uint64_t batch_verify_rounds = 0;
  std::uint64_t target_verify_calls = 0;
  double toggle_off_exact_diff = 0.0;
  std::vector<int> emitted_tokens;
};

class SpeculativeCascadeRouter {
 public:
  explicit SpeculativeCascadeRouter(const SpeculativeKneeDials& dials = {}, bool enabled = false, int max_draft_k = 8);

  // Run Stage-0 CPU drafter + optional Stage-1 C_bar specialist + Stage-2 exact batch verifier.
  // Enforces hard r_to_w == 0 exact token parity against target_ground_truth.
  [[nodiscard]] CascadeRunMetrics run_stream(const std::string& stream_profile,
                                             std::span<const int> target_ground_truth,
                                             const HomeReferenceModel& home,
                                             ICBarSpecialistDrafter* cbar_drafter = nullptr) const;

 private:
  SpeculativeKneeDials dials_;
  bool enabled_ = false;
  int max_draft_k_ = 8;
};

// ---------------------------------------------------------------------------
// 7. 4-Type M03 Brine & Sparse Domain-Functional Index Payload
// ---------------------------------------------------------------------------
struct Type1DeadNogoodEntry {
  std::string id;
  std::string premise_tag;
  std::string parent_id;
  int reach_popped_count = 1;
  std::string reason;
};

struct Type2TrueBoundaryEntry {
  std::string id;
  std::string stream_tag;
  std::string spawned_slot_id;
  double h1 = 0.0;
  double mi1 = 0.0;
  double vocab_overlap = 0.0;
  double l1_dist = 0.0;
  double warm_rel_bpt = 0.0;
  std::vector<std::string> reject_reasons;
  std::string tightened_fence_note;
};

struct Type3FalseBoundaryEntry {
  std::string id;
  std::string stream_tag;
  double shadow_m08_delta_bpt = 0.0;
  bool relaxed_s_fence = false;
  bool all_type2_still_blocked = true;
  bool admitted = false;
};

struct Type4DiphthongSeamEntry {
  std::string id;
  std::string seam_tag;
  double seam_mi1_bits = 0.0;
  double heldout_net_mdl_bits = 0.0;
  bool double_type2_failed = true;
  std::string status = "BRINED_FAKE_SEAM";
};

struct S0UnverifiedSlotEntry {
  std::string slot_id;
  std::string domain_label;
  std::string status = "S0_UNVERIFIED_SLOT";
  std::string spawned_from;
  std::string required_evidence;
  bool verified = false;
};

struct SpeculativeCascadeQuery {
  std::string profile = "code";  // prose | code | structured_json | ood_white_noise | ood_stealth_scrambled | diphthong_seam
  bool enabled = false;
  SpeculativeKneeDials knee_dials{};
  int max_draft_k = 8;
};

struct SpeculativeCascadePayload {
  std::string schema_version = "speculative_cascade/v1";
  bool certifies_zero_unknowns = false;
  int external_api_calls = 0;
  bool zero_pickle = true;
  int gpu_count = 0;
  bool default_off = true;
  bool enabled = false;
  double toggle_off_exact_diff = 0.0;
  std::string source_repo = "Atlas3DSS/atlas-ingine";
  std::string source_commit = "239429b694ad";
  std::string http_route = "GET /v1/platonic/speculative-cascade";
  std::string cli_command = "ingine-wave37-emit --speculative-cascade";

  CascadeRunMetrics active_cascade;
  std::vector<CascadeRunMetrics> benchmark_matrix;

  // 4-Type M03 Brine & Sparse Domain-Functional Index
  std::vector<Type1DeadNogoodEntry> type1_dead_nogood;
  std::vector<Type2TrueBoundaryEntry> type2_true_boundary;
  std::vector<Type3FalseBoundaryEntry> type3_false_boundary;
  std::vector<Type4DiphthongSeamEntry> type4_diphthong_seam;
  M92DomainFences version_space_fences;
  std::vector<SmashTemplateResult> smash_t8_slots;
  std::vector<S0UnverifiedSlotEntry> s0_unverified_slots;

  // DominatorBytecodeVM & knee dials
  DominatorVmRunResult dominator_vm;
  SpeculativeKneeDials knee_dials;
};

// Built-in deterministic benchmark stream generators (prose, code, structured_json, OOD, diphthong)
std::vector<int> build_speculative_benchmark_stream(const std::string& profile);

// Run full live CPU preset (benchmarks + 4-Type Brine SDI + DominatorBytecodeVM + knee dials)
SpeculativeCascadePayload run_speculative_cascade_preset(const SpeculativeCascadeQuery& query = {});

// Emit Draft 2020-12 compliant speculative_cascade/v1 JSON
nlohmann::json emit_speculative_cascade_json(const SpeculativeCascadePayload& payload);

}  // namespace ingine::wave37
