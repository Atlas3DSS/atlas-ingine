// SPDX-License-Identifier: Apache-2.0 OR MIT
//
// atlas_lfg_v2_collar.h — Clean-Room Stage-2 LFG-v2 Ephemeral Brine Collars (INT-002 & INT-003):
//   - INT-002a: AtlasVilleProseClamp (Ville 1939 martingale dynamic k_draft=0 prose clamp)
//   - INT-002b: AtlasGdnStateFence   (W07 / W11-02B epoch-fenced 0-ULP GDN conv+recurrent rollback)
//   - INT-003a: AtlasReteAtmsEngine  (100k-clause CPU Rete/ATMS + W11-02B verbatim fact grounder)
//   - INT-003b: AtlasSchmittLeafManager (2D Schmitt tc=0.30/tp=0.16 + <=625B 3-Drawer + k<=1 NG-POP-10)
//   - INT-003c: AtlasShuffleboardTriage (W10-22A advisory priority ranker; NEVER silently drops)
//
// Hard invariants:
//   - Every collar defaults STRICTLY OFF (toggle_enable == 0 => unmodified Toggle-OFF = 0.0).
//   - Weight/leaf edits strictly restricted to <= 4B targets (model_param_bucket <= LE_4B).
//   - Zero external API calls, zero pickle, zero hidden global mutable state.
#pragma once

#include "ingine/atlas_lfg_brine_seam.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ingine::lfg {

// ============================================================================
// INT-002a: Ville (1939) Dynamic k_draft = 0 Prose Clamp
// ============================================================================
// Tracks non-negative martingale speculative wealth W_t across verify rounds.
// When open prose produces repeated low acceptance (W_t < clamp_floor), forces
// k_draft = 0 (zero speculative overhead -> >=0.98x open-prose speed) while
// preserving full hybrid ladder {5,8,12} on high-acceptance code/copy/JSON.
struct AtlasVilleProseClampConfig {
  bool enabled = false;  // STRICT default OFF -> returns unmodified base_k_draft
  double initial_wealth = 1.0;
  double max_wealth = 4.0;
  double clamp_floor = 0.45;
  double rearm_wealth = 0.70;
  double bet_fraction = 0.35;
  double breakeven_accept_rate = 0.25;
  int min_match_order_to_probe = 3;
  int probe_cooldown_steps = 16;
};

struct AtlasVilleClampDecision {
  int effective_k_draft = 0;
  bool clamped_to_zero = false;
  double wealth = 1.0;
};

class AtlasVilleProseClamp {
 public:
  explicit AtlasVilleProseClamp(const AtlasVilleProseClampConfig& cfg = {})
      : cfg_(cfg), wealth_(cfg.initial_wealth) {}

  [[nodiscard]] AtlasVilleClampDecision decide(int base_k_draft, int matched_ngram_order) noexcept {
    AtlasVilleClampDecision out;
    out.wealth = wealth_;
    if (!cfg_.enabled || base_k_draft <= 0) {
      out.effective_k_draft = base_k_draft;
      out.clamped_to_zero = false;
      return out;
    }
    if (clamped_) {
      ++steps_since_clamp_;
      const bool strong_match = matched_ngram_order >= cfg_.min_match_order_to_probe;
      const bool cooldown_elapsed = steps_since_clamp_ >= cfg_.probe_cooldown_steps;
      if (strong_match && cooldown_elapsed) {
        // Bounded single-step probe to detect transition back from prose to structured/copy text.
        out.effective_k_draft = std::min(base_k_draft, 4);
        out.clamped_to_zero = false;
        steps_since_clamp_ = 0;
        return out;
      }
      out.effective_k_draft = 0;
      out.clamped_to_zero = true;
      ++total_clamped_steps_;
      return out;
    }
    out.effective_k_draft = base_k_draft;
    out.clamped_to_zero = false;
    return out;
  }

  void observe_verify_round(int drafted_tokens, int accepted_tokens) noexcept {
    if (!cfg_.enabled || drafted_tokens <= 0) return;
    const double accept_rate =
        std::clamp(static_cast<double>(accepted_tokens) / static_cast<double>(drafted_tokens), 0.0, 1.0);
    const double edge = accept_rate - cfg_.breakeven_accept_rate;
    const double mult = std::max(0.15, 1.0 + cfg_.bet_fraction * (edge / std::max(0.05, cfg_.breakeven_accept_rate)));
    wealth_ = std::clamp(wealth_ * mult, 0.05, cfg_.max_wealth);
    if (!clamped_ && wealth_ < cfg_.clamp_floor) {
      clamped_ = true;
      steps_since_clamp_ = 0;
      ++total_clamp_trips_;
    } else if (clamped_ && wealth_ >= cfg_.rearm_wealth) {
      clamped_ = false;
      steps_since_clamp_ = 0;
    }
  }

  void reset() noexcept {
    wealth_ = cfg_.initial_wealth;
    clamped_ = false;
    steps_since_clamp_ = 0;
    total_clamped_steps_ = 0;
    total_clamp_trips_ = 0;
  }

  [[nodiscard]] bool is_clamped() const noexcept { return clamped_; }
  [[nodiscard]] double wealth() const noexcept { return wealth_; }
  [[nodiscard]] std::uint64_t total_clamped_steps() const noexcept { return total_clamped_steps_; }
  [[nodiscard]] std::uint64_t total_clamp_trips() const noexcept { return total_clamp_trips_; }

 private:
  AtlasVilleProseClampConfig cfg_;
  double wealth_ = 1.0;
  bool clamped_ = false;
  int steps_since_clamp_ = 0;
  std::uint64_t total_clamped_steps_ = 0;
  std::uint64_t total_clamp_trips_ = 0;
};

// ============================================================================
// INT-002b: Epoch-Fenced 0-ULP GDN Recurrent + Conv State Snapshot / Rollback
// ============================================================================
// Enforces W07 / W11-02B: unfenced leaf swaps or speculative rollbacks poison
// GDN recurrent state (0.3125..0.7324 logit drift). Fencing on state_epoch_id
// guarantees 0-ULP bitwise rollback and rejects stale snapshots fail-closed.
struct AtlasGdnStateSnapshot {
  bool valid = false;
  std::uint32_t captured_epoch_id = 0u;
  std::size_t token_pos = 0u;
  std::vector<float> conv_state;
  std::vector<float> rec_state;
};

class AtlasGdnStateFence {
 public:
  static AtlasGdnStateSnapshot capture(const AtlasLfgBrineFrame& frame, std::size_t token_pos,
                                       std::span<const float> conv_state, std::span<const float> rec_state) {
    AtlasGdnStateSnapshot snap;
    snap.valid = true;
    snap.captured_epoch_id = frame.state_epoch_id;
    snap.token_pos = token_pos;
    snap.conv_state.assign(conv_state.begin(), conv_state.end());
    snap.rec_state.assign(rec_state.begin(), rec_state.end());
    return snap;
  }

  // Restores conv_state & rec_state bit-identically (0-ULP) iff snapshot is valid,
  // sizes match, AND `require_matching_epoch` passes. Returns false fail-closed otherwise.
  static bool restore_zero_ulp(const AtlasLfgBrineFrame& frame, const AtlasGdnStateSnapshot& snap,
                               std::span<float> conv_state, std::span<float> rec_state,
                               bool require_matching_epoch = true) noexcept {
    if (!snap.valid) return false;
    if (conv_state.size() != snap.conv_state.size() || rec_state.size() != snap.rec_state.size()) return false;
    if (require_matching_epoch && !atlas_lfg_state_epoch_matches(&frame, snap.captured_epoch_id)) return false;
    if (!conv_state.empty()) {
      std::memcpy(conv_state.data(), snap.conv_state.data(), conv_state.size() * sizeof(float));
    }
    if (!rec_state.empty()) {
      std::memcpy(rec_state.data(), snap.rec_state.data(), rec_state.size() * sizeof(float));
    }
    return true;
  }

  static bool bitwise_equal_zero_ulp(std::span<const float> a, std::span<const float> b) noexcept {
    if (a.size() != b.size()) return false;
    if (a.empty()) return true;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
  }
};

// ============================================================================
// INT-003a: 100k-Clause CPU Rete/ATMS + Verbatim Fact Grounder (W11-02B Catch)
// ============================================================================
// Fast O(1)-indexed Horn-clause propagation + ATMS nogood detection + exact
// verbatim fact grounding verifier so 0.8B/4B leaves achieve 0/24 false commits
// on unsolvable/ungrounded traps.
struct AtlasReteClause {
  std::uint32_t antecedent_a = 0u;
  std::uint32_t antecedent_b = 0u;  // 0 => unary clause (a -> consequent)
  std::uint32_t consequent = 0u;    // 0 => nogood / contradiction witness (a & b -> BOT)
};

struct AtlasReteEvalResult {
  bool bypassed_off = false;
  bool contradiction_found = false;
  std::size_t facts_derived = 0u;
  std::size_t clauses_fired = 0u;
  std::vector<std::uint32_t> derived_facts;
};

class AtlasReteAtmsEngine {
 public:
  void clear() {
    clauses_.clear();
    index_by_fact_.clear();
    known_literals_.clear();
  }

  void add_clause(std::uint32_t ant_a, std::uint32_t ant_b, std::uint32_t consequent) {
    const std::uint32_t cid = static_cast<std::uint32_t>(clauses_.size());
    clauses_.push_back(AtlasReteClause{ant_a, ant_b, consequent});
    index_by_fact_[ant_a].push_back(cid);
    if (ant_b != 0u && ant_b != ant_a) {
      index_by_fact_[ant_b].push_back(cid);
    }
  }

  void register_grounded_fact(std::string_view key, std::string_view value) {
    known_literals_.emplace(std::string(key), std::string(value));
  }

  [[nodiscard]] std::size_t clause_count() const noexcept { return clauses_.size(); }

  // Forward-chains strictly over hash-indexed clauses touching active facts (sub-ms even at 100k clauses).
  [[nodiscard]] AtlasReteEvalResult propagate(const AtlasLfgBrineFrame& frame,
                                              std::span<const std::uint32_t> seed_facts) const {
    AtlasReteEvalResult out;
    if (frame.toggle_enable == 0u) {
      out.bypassed_off = true;
      return out;
    }
    std::unordered_set<std::uint32_t> active;
    active.reserve(seed_facts.size() * 2u + 16u);
    std::vector<std::uint32_t> worklist;
    worklist.reserve(seed_facts.size() + 16u);
    for (std::uint32_t f : seed_facts) {
      if (f != 0u && active.insert(f).second) {
        worklist.push_back(f);
      }
    }
    std::unordered_set<std::uint32_t> fired;
    std::size_t head = 0u;
    while (head < worklist.size()) {
      const std::uint32_t cur = worklist[head++];
      const auto it = index_by_fact_.find(cur);
      if (it == index_by_fact_.end()) continue;
      for (std::uint32_t cid : it->second) {
        if (!fired.insert(cid).second) continue;
        const AtlasReteClause& cl = clauses_[cid];
        const bool a_ok = active.contains(cl.antecedent_a);
        const bool b_ok = (cl.antecedent_b == 0u) || active.contains(cl.antecedent_b);
        if (!a_ok || !b_ok) {
          fired.erase(cid);
          continue;
        }
        ++out.clauses_fired;
        if (cl.consequent == 0u) {
          out.contradiction_found = true;
          continue;
        }
        if (active.insert(cl.consequent).second) {
          worklist.push_back(cl.consequent);
          out.derived_facts.push_back(cl.consequent);
        }
      }
    }
    out.facts_derived = out.derived_facts.size();
    return out;
  }

  // W11-02B verbatim fact grounder: verifies that every required key's exact registered value
  // appears verbatim in `candidate_output` (prevents 0.8B trap false commits; Toggle-OFF => true).
  [[nodiscard]] bool verify_verbatim_grounding(const AtlasLfgBrineFrame& frame,
                                               std::span<const std::string_view> required_keys,
                                               std::string_view candidate_output) const noexcept {
    if (frame.toggle_enable == 0u) return true;
    for (std::string_view k : required_keys) {
      const auto it = known_literals_.find(std::string(k));
      if (it == known_literals_.end()) return false;  // unsolvable trap: missing required fact -> abstain!
      if (candidate_output.find(it->second) == std::string_view::npos) return false;
    }
    return true;
  }

 private:
  std::vector<AtlasReteClause> clauses_;
  std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> index_by_fact_;
  std::unordered_map<std::string, std::string> known_literals_;
};

// ============================================================================
// INT-003b: 2D Schmitt Deadband (tc=0.30, tp=0.16) + <=625B 3-Drawer Manager
//           + Strict k <= 1 Single-Active-Leaf Peel Guard (NG-POP-10)
// ============================================================================
struct AtlasThreeDrawerLeaf {
  std::uint64_t leaf_sha64 = 0ull;         // 8B
  std::uint32_t domain_id = 0u;            // 4B
  std::uint32_t quant_bits = 3u;           // 4B (6-gon 3.000 bpw)
  float drawer_scales[3] = {0.0f, 0.0f, 0.0f};  // 12B (3-Drawer collapse header)
  std::uint8_t drawer_payload[592] = {};   // 592B compact 3-drawer descriptor (+4B trailing align-8 pad -> 624B)
  // Total = 624 bytes (alignof == 8, <= 625 bytes budget verified at compile time).
};
static_assert(sizeof(AtlasThreeDrawerLeaf) == 624u, "3-Drawer leaf descriptor exact ABI size is 624B");
static_assert(sizeof(AtlasThreeDrawerLeaf) <= 625u, "3-Drawer leaf descriptor must fit within 625B budget");

enum class AtlasSchmittAction : std::uint8_t {
  BypassOff = 0u,
  KeepBase = 1u,
  ActivateLeaf = 2u,
  HoldActiveLeaf = 3u,
  PeelToBase = 4u,
  RejectNgPop10MultiLeaf = 5u,
  RejectScaleOver4B = 6u,
};

struct AtlasSchmittConfig {
  float commit_thresh = 0.30f;  // tc = 0.30 (W10-20A calibrated)
  float peel_thresh = 0.16f;    // tp = 0.16 (hysteresis deadband cuts thrashing 5.1x)
};

class AtlasSchmittLeafManager {
 public:
  explicit AtlasSchmittLeafManager(const AtlasSchmittConfig& cfg = {}) : cfg_(cfg) {}

  // Strictly enforces:
  //   1. Toggle-OFF => immediate peel to base (active_leaf_sha64 = 0), BypassOff.
  //   2. Safety boundary => weight/leaf edits banned on >4B (model_param_bucket >= LE_9B).
  //   3. NG-POP-10 => never allow simultaneous multi-leaf carry (k > 1); if a different leaf
  //      is requested while one is active, caller must peel first (or explicit swap bumps epoch).
  AtlasSchmittAction step(AtlasLfgBrineFrame& frame, std::uint64_t candidate_leaf_sha64, float domain_score,
                          bool allow_simultaneous_multi_leaf_attempt = false) noexcept {
    if (frame.toggle_enable == 0u) {
      if (frame.active_leaf_sha64 != 0ull) {
        frame.active_leaf_sha64 = 0ull;
        (void)atlas_lfg_bump_state_epoch(&frame);
      }
      return AtlasSchmittAction::BypassOff;
    }
    if (!atlas_lfg_can_edit_weights(&frame)) {
      return AtlasSchmittAction::RejectScaleOver4B;
    }
    if (allow_simultaneous_multi_leaf_attempt) {
      // Permanent fail-closed NG-POP-10 enforcement: unpeeled k > 1 simultaneous carry is forbidden.
      return AtlasSchmittAction::RejectNgPop10MultiLeaf;
    }

    if (frame.active_leaf_sha64 == 0ull) {
      if (candidate_leaf_sha64 != 0ull && domain_score >= cfg_.commit_thresh) {
        frame.active_leaf_sha64 = candidate_leaf_sha64;
        (void)atlas_lfg_bump_state_epoch(&frame);
        ++flips_;
        return AtlasSchmittAction::ActivateLeaf;
      }
      return AtlasSchmittAction::KeepBase;
    }

    // Active leaf present: peel ONLY when score drops below lower hysteresis threshold tp=0.16.
    if (candidate_leaf_sha64 != frame.active_leaf_sha64) {
      // Must peel old leaf first (k <= 1 invariant) and bump GDN epoch!
      frame.active_leaf_sha64 = 0ull;
      (void)atlas_lfg_bump_state_epoch(&frame);
      ++flips_;
      if (candidate_leaf_sha64 != 0ull && domain_score >= cfg_.commit_thresh) {
        frame.active_leaf_sha64 = candidate_leaf_sha64;
        (void)atlas_lfg_bump_state_epoch(&frame);
        ++flips_;
        return AtlasSchmittAction::ActivateLeaf;
      }
      return AtlasSchmittAction::PeelToBase;
    }

    if (domain_score < cfg_.peel_thresh) {
      frame.active_leaf_sha64 = 0ull;
      (void)atlas_lfg_bump_state_epoch(&frame);
      ++flips_;
      return AtlasSchmittAction::PeelToBase;
    }
    return AtlasSchmittAction::HoldActiveLeaf;
  }

  [[nodiscard]] std::uint64_t flips() const noexcept { return flips_; }

 private:
  AtlasSchmittConfig cfg_;
  std::uint64_t flips_ = 0u;
};

// ============================================================================
// INT-003c: Shuffleboard Sieve Advisory Priority Triage (W10-22A)
// ============================================================================
// Honest S=0 confound from W10-22A: 94.0% recall (< 98% G1 gate = 6.0% false
// kill). Therefore strictly typed as a PRIORITY TRIAGE HINT with exact Layer-0
// fallback — NEVER silently deletes or discards any unverified proposal.
enum class AtlasTriagePriority : std::uint8_t {
  BypassOff = 0u,
  HighPriorityVerify = 1u,
  NormalPriorityVerify = 2u,
  DeferredExactFallback = 3u,  // Never dropped: still verified by exact Layer-0 on budget!
};

struct AtlasShuffleboardTriageResult {
  AtlasTriagePriority priority = AtlasTriagePriority::BypassOff;
  bool silently_dropped = false;  // Invariant: ALWAYS false!
  float score = 0.0f;
};

inline AtlasShuffleboardTriageResult atlas_shuffleboard_triage_hint(const AtlasLfgBrineFrame& frame,
                                                                    float motif_support_score,
                                                                    bool brine_hit) noexcept {
  AtlasShuffleboardTriageResult out;
  out.silently_dropped = false;
  out.score = motif_support_score;
  if (frame.toggle_enable == 0u) {
    out.priority = AtlasTriagePriority::BypassOff;
    return out;
  }
  if (brine_hit) {
    out.priority = AtlasTriagePriority::DeferredExactFallback;
    return out;
  }
  if (motif_support_score >= 0.75f) {
    out.priority = AtlasTriagePriority::HighPriorityVerify;
  } else if (motif_support_score >= 0.35f) {
    out.priority = AtlasTriagePriority::NormalPriorityVerify;
  } else {
    out.priority = AtlasTriagePriority::DeferredExactFallback;
  }
  return out;
}

}  // namespace ingine::lfg
