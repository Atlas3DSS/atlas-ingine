// SPDX-License-Identifier: Apache-2.0
// Pure C++20 zero-touch self-healing Open N-Gram governance (Work Package ONG-4, Track 1379):
//   1. Oracle-gated Auto-Harvest (commit-or-keep mutable ring + negative tombstones):
//      output spans enter an unindexed staging buffer and promote into the mutable N-gram
//      ring ONLY when an explicit verifier/compiler/test oracle returns exit code 0 and
//      hard invariants pass; failed spans auto-demote (0% hallucinated promotion) and emit
//      exact negative tombstones suppressing stale or hallucinated continuations.
//   2. Hardware-aware Auto-Cooloff verify-cost guard (EWMA + CUSUM + penalty-scaled duty cycle):
//      tracks runtime T_verify vs T_1tok and automatically mutes drafting on slow-verify
//      low-hit regimes (worst-case overhead <= 0.5%) while staying active on high-hit regimes
//      and recovering via single-probe re-arm when hit rate improves.
// Zero CUDA/HIP/POSIX dependencies: portable across CUDA, CPU, HIP, Vulkan, Metal, and MSVC.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ingine::ngram {

inline constexpr int kSelfHealMaxN = 8;
inline constexpr int kSelfHealMaxGamma = 8;

namespace detail {

inline std::uint64_t sh_splitmix64(std::uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30u)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27u)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31u);
}

inline std::uint64_t sh_hash_tokens(const std::int32_t* ptr, int n) noexcept {
  std::uint64_t h = sh_splitmix64(static_cast<std::uint64_t>(n) * 0x517cc1b727220a95ULL);
  for (int i = 0; i < n; ++i) {
    h = sh_splitmix64(h ^ static_cast<std::uint64_t>(static_cast<std::uint32_t>(ptr[i])));
  }
  return h == 0ULL ? 1ULL : h;
}

inline std::uint64_t sh_hash_tombstone_key(const std::int32_t* prefix, int n, std::int32_t first_cont) noexcept {
  const std::uint64_t kh = sh_hash_tokens(prefix, n);
  return sh_splitmix64(kh ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(first_cont)) * 0x9e3779b185ebca87ULL));
}

}  // namespace detail

// ---------------------------------------------------------------------------
// 1. Hardware-aware EWMA + CUSUM Value-of-Information (VoI) 3-state guard
// ---------------------------------------------------------------------------

// Explicit Value-of-Information (VoI) 3-state decision:
//   - ProbeYellow : cold-start warmup, borderline regime, or bounded single-probe re-arm window
//   - ActFast     : positive net VoI ((1 + E[accepted]) * T_1tok > T_verify by margin) -> draft active
//   - MuteStfu    : VoI <= 0 / CUSUM triggered -> zero-tax mute (<= 0.5% worst-case overhead)
enum class VoiState : std::uint8_t {
  ProbeYellow = 0,
  ActFast = 1,
  MuteStfu = 2,
};

inline constexpr const char* to_string(VoiState st) noexcept {
  switch (st) {
    case VoiState::ActFast: return "ACT_FAST";
    case VoiState::MuteStfu: return "MUTE_STFU";
    default: return "PROBE_YELLOW";
  }
}

struct VerifyCostGuardConfig {
  double ewma_alpha = 0.25;           // smoothing factor for T_1tok, T_verify, and net benefit
  double min_net_gain_margin = 0.02;  // require >= 2% net speedup over 1-tok decode to stay armed
  double cusum_threshold = 0.35;      // cumulative normalized loss threshold to trigger cooloff
  double max_overhead_budget = 0.003; // duty-cycle overhead budget (< 0.5% ceiling with safety margin)
  int min_cooloff_steps = 32;         // floor on cooloff duration between single-probe checks
  int max_cooloff_steps = 4096;       // cap on exponential backoff cooloff steps
  int warmup_rounds = 2;              // minimum verify rounds before initial cooloff trigger

  void validate() const {
    if (!std::isfinite(ewma_alpha) || ewma_alpha <= 0.0 || ewma_alpha > 1.0) {
      throw std::invalid_argument("VerifyCostGuardConfig::ewma_alpha must be finite in (0, 1]");
    }
    if (!std::isfinite(min_net_gain_margin) || min_net_gain_margin < 0.0 || min_net_gain_margin >= 0.95) {
      throw std::invalid_argument("VerifyCostGuardConfig::min_net_gain_margin must be finite in [0, 0.95)");
    }
    if (!std::isfinite(cusum_threshold) || cusum_threshold <= 0.0) {
      throw std::invalid_argument("VerifyCostGuardConfig::cusum_threshold must be finite and > 0");
    }
    if (!std::isfinite(max_overhead_budget) || max_overhead_budget <= 0.0 || max_overhead_budget > 0.25) {
      throw std::invalid_argument("VerifyCostGuardConfig::max_overhead_budget must be finite in (0, 0.25]");
    }
    if (min_cooloff_steps < 1 || max_cooloff_steps < min_cooloff_steps) {
      throw std::invalid_argument("VerifyCostGuardConfig cooloff bounds invalid");
    }
    if (warmup_rounds < 1) {
      throw std::invalid_argument("VerifyCostGuardConfig::warmup_rounds must be >= 1");
    }
  }
};

struct VerifyCostGuardTelemetry {
  std::uint64_t one_tok_observations = 0;
  std::uint64_t verify_rounds = 0;
  std::uint64_t cooloff_triggers = 0;
  std::uint64_t cooloff_muted_steps = 0;
  std::uint64_t probe_rounds = 0;
  std::uint64_t probe_recoveries = 0;
  std::uint64_t total_emitted_tokens = 0;
  std::uint64_t voi_act_fast_steps = 0;
  std::uint64_t voi_probe_yellow_steps = 0;
  std::uint64_t voi_mute_stfu_steps = 0;
  double ewma_t1_us = 0.0;
  double ewma_tverify_us = 0.0;
  double ewma_cost_ratio = 1.0;   // T_verify / T_1tok
  double ewma_net_benefit = 0.0;  // 1 - T_verify / ((1 + accepted) * T_1tok)
  double voi_net_us = 0.0;        // (1 + E[accepted]) * T_1tok - T_verify (>0 => ACT_FAST)
  double cusum_loss = 0.0;
  double total_verify_us = 0.0;
  double total_baseline_equiv_us = 0.0;
  int current_cooloff_remaining = 0;
  int backoff_streak = 0;
  VoiState voi_state = VoiState::ProbeYellow;
  bool muted = false;
  bool probe_active = false;
};

class HardwareVerifyCostGuard {
 public:
  explicit HardwareVerifyCostGuard(VerifyCostGuardConfig cfg = {}) : cfg_(cfg) {
    cfg_.validate();
  }

  void reset() noexcept {
    tel_ = VerifyCostGuardTelemetry{};
  }

  // Records a plain 1-token decode timing in microseconds (strictly finite and > 0).
  void record_one_token_time_us(double t1_us) {
    if (!std::isfinite(t1_us) || t1_us <= 0.0) {
      throw std::invalid_argument("HardwareVerifyCostGuard: t1_us must be finite and > 0");
    }
    if (tel_.one_tok_observations == 0) {
      tel_.ewma_t1_us = t1_us;
    } else {
      tel_.ewma_t1_us = (1.0 - cfg_.ewma_alpha) * tel_.ewma_t1_us + cfg_.ewma_alpha * t1_us;
    }
    ++tel_.one_tok_observations;
    if (tel_.ewma_tverify_us > 0.0 && tel_.ewma_t1_us > 0.0) {
      tel_.ewma_cost_ratio = tel_.ewma_tverify_us / tel_.ewma_t1_us;
    }
  }

  // Computes penalty-scaled cooloff length so steady-state worst-case probe overhead <= max_overhead_budget.
  [[nodiscard]] int compute_cooloff_steps(double penalty_ratio, int streak) const noexcept {
    const double eff_rho = std::max(penalty_ratio, 0.05);
    const double base_duty = std::ceil(eff_rho / cfg_.max_overhead_budget);
    const int clamped_streak = std::clamp(streak, 1, 4);
    const double scaled = base_duty * static_cast<double>(1 << (clamped_streak - 1));
    const double bounded = std::clamp(scaled, static_cast<double>(cfg_.min_cooloff_steps),
                                      static_cast<double>(cfg_.max_cooloff_steps));
    return static_cast<int>(bounded);
  }

  // Returns true when muted and cooloff_remaining has reached 0 (ready to open a single probe ONLY on draft hit).
  [[nodiscard]] bool is_probe_ready() const noexcept {
    return tel_.muted && tel_.current_cooloff_remaining == 0;
  }

  // Opens a single-probe PROBE_YELLOW window strictly when a concrete draft hit is about to be verified.
  void begin_probe_round() noexcept {
    tel_.probe_active = true;
    tel_.voi_state = VoiState::ProbeYellow;
    ++tel_.probe_rounds;
    ++tel_.voi_probe_yellow_steps;
  }

  // Decides whether drafting is allowed on this decode step and updates explicit VoI 3-state telemetry.
  // ForceOff -> MUTE_STFU (false); ForceOn -> ACT_FAST (true); Auto -> ACT_FAST | PROBE_YELLOW | MUTE_STFU.
  [[nodiscard]] bool should_allow_draft(bool force_on, bool force_off) noexcept {
    if (force_off) {
      tel_.voi_state = VoiState::MuteStfu;
      ++tel_.voi_mute_stfu_steps;
      return false;
    }
    if (force_on) {
      tel_.voi_state = VoiState::ActFast;
      ++tel_.voi_act_fast_steps;
      return true;
    }
    if (!tel_.muted) {
      if (tel_.voi_state == VoiState::ActFast) {
        ++tel_.voi_act_fast_steps;
      } else {
        tel_.voi_state = VoiState::ProbeYellow;
        ++tel_.voi_probe_yellow_steps;
      }
      return true;
    }

    if (tel_.current_cooloff_remaining > 0) {
      --tel_.current_cooloff_remaining;
      ++tel_.cooloff_muted_steps;
      tel_.voi_state = VoiState::MuteStfu;
      ++tel_.voi_mute_stfu_steps;
      return false;
    }

    // Cooloff expired: open bounded single-probe PROBE_YELLOW window to test for regime recovery.
    tel_.probe_active = true;
    tel_.voi_state = VoiState::ProbeYellow;
    ++tel_.probe_rounds;
    ++tel_.voi_probe_yellow_steps;
    return true;
  }

  // Updates EWMA + CUSUM after a verify round with exact runtime timing (microseconds).
  // If one_tok_time_us > 0 is passed, updates the 1-token timing estimate inline before computing net benefit.
  void record_verify_round(int proposed, int accepted, double verify_time_us, double one_tok_time_us = -1.0) {
    if (proposed <= 0 || accepted < 0 || accepted > proposed) {
      throw std::invalid_argument("HardwareVerifyCostGuard: invalid proposed/accepted counts");
    }
    if (!std::isfinite(verify_time_us) || verify_time_us <= 0.0) {
      throw std::invalid_argument("HardwareVerifyCostGuard: verify_time_us must be finite and > 0");
    }
    if (one_tok_time_us != -1.0) {
      if (!std::isfinite(one_tok_time_us) || one_tok_time_us <= 0.0) {
        throw std::invalid_argument("HardwareVerifyCostGuard: one_tok_time_us must be finite and > 0 when provided");
      }
      record_one_token_time_us(one_tok_time_us);
    }
    if (tel_.one_tok_observations == 0 || tel_.ewma_t1_us <= 0.0) {
      throw std::invalid_argument("HardwareVerifyCostGuard: T_1tok baseline must be recorded before verify round");
    }

    if (tel_.verify_rounds == 0) {
      tel_.ewma_tverify_us = verify_time_us;
    } else {
      tel_.ewma_tverify_us = (1.0 - cfg_.ewma_alpha) * tel_.ewma_tverify_us + cfg_.ewma_alpha * verify_time_us;
    }
    ++tel_.verify_rounds;

    const double emitted = static_cast<double>(1 + accepted);
    const double baseline_equiv_us = emitted * tel_.ewma_t1_us;
    const double net_benefit = 1.0 - (verify_time_us / baseline_equiv_us);
    const double round_voi_us = baseline_equiv_us - verify_time_us;
    tel_.total_verify_us += verify_time_us;
    tel_.total_baseline_equiv_us += baseline_equiv_us;
    tel_.total_emitted_tokens += static_cast<std::uint64_t>(1 + accepted);

    if (tel_.verify_rounds == 1) {
      tel_.ewma_net_benefit = net_benefit;
      tel_.voi_net_us = round_voi_us;
    } else {
      tel_.ewma_net_benefit = (1.0 - cfg_.ewma_alpha) * tel_.ewma_net_benefit + cfg_.ewma_alpha * net_benefit;
      tel_.voi_net_us = (1.0 - cfg_.ewma_alpha) * tel_.voi_net_us + cfg_.ewma_alpha * round_voi_us;
    }
    tel_.ewma_cost_ratio = tel_.ewma_tverify_us / tel_.ewma_t1_us;
    const double penalty_ratio = std::max(0.0, tel_.ewma_cost_ratio - 1.0);

    // One-sided CUSUM loss accumulator against min_net_gain_margin.
    tel_.cusum_loss = std::max(0.0, tel_.cusum_loss + (cfg_.min_net_gain_margin - net_benefit));

    if (tel_.probe_active) {
      tel_.probe_active = false;
      if (net_benefit >= cfg_.min_net_gain_margin && round_voi_us > 0.0) {
        // Regime recovered: enter ACT_FAST immediately and reset backoff state.
        tel_.muted = false;
        tel_.current_cooloff_remaining = 0;
        tel_.backoff_streak = 0;
        tel_.cusum_loss = 0.0;
        tel_.voi_state = VoiState::ActFast;
        ++tel_.probe_recoveries;
      } else {
        // Still slow / low-hit: immediately re-enter MUTE_STFU with penalty-scaled cooloff.
        tel_.muted = true;
        tel_.backoff_streak = std::min(tel_.backoff_streak + 1, 8);
        tel_.current_cooloff_remaining = compute_cooloff_steps(penalty_ratio, tel_.backoff_streak);
        tel_.cusum_loss = 0.0;
        tel_.voi_state = VoiState::MuteStfu;
        ++tel_.cooloff_triggers;
      }
      return;
    }

    if (static_cast<int>(tel_.verify_rounds) >= cfg_.warmup_rounds &&
        tel_.cusum_loss >= cfg_.cusum_threshold && tel_.voi_net_us <= 0.0) {
      tel_.muted = true;
      tel_.backoff_streak = std::max(1, std::min(tel_.backoff_streak + 1, 8));
      tel_.current_cooloff_remaining = compute_cooloff_steps(penalty_ratio, tel_.backoff_streak);
      tel_.cusum_loss = 0.0;
      tel_.voi_state = VoiState::MuteStfu;
      ++tel_.cooloff_triggers;
    } else if (static_cast<int>(tel_.verify_rounds) >= cfg_.warmup_rounds && tel_.voi_net_us > 0.0 &&
               (tel_.ewma_net_benefit >= cfg_.min_net_gain_margin ||
                tel_.total_baseline_equiv_us > tel_.total_verify_us * (1.0 + cfg_.min_net_gain_margin))) {
      tel_.voi_state = VoiState::ActFast;
    } else {
      tel_.voi_state = VoiState::ProbeYellow;
    }
  }

  [[nodiscard]] VoiState voi_state() const noexcept { return tel_.voi_state; }

  [[nodiscard]] bool has_timing_baseline() const noexcept { return tel_.one_tok_observations > 0; }
  [[nodiscard]] const VerifyCostGuardConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] const VerifyCostGuardTelemetry& telemetry() const noexcept { return tel_; }

 private:
  VerifyCostGuardConfig cfg_;
  VerifyCostGuardTelemetry tel_{};
};

// ---------------------------------------------------------------------------
// 2. Oracle-gated Auto-Harvest mutable N-gram ring + negative tombstones
// ---------------------------------------------------------------------------

struct OracleHarvestConfig {
  std::string tokenizer_sha256;
  int min_n = 3;
  int max_n = 5;
  std::size_t max_ring_tokens = 262144;  // bounded ring capacity
  std::size_t max_staged_spans = 4096;

  void validate() const {
    if (tokenizer_sha256.empty()) {
      throw std::invalid_argument("OracleHarvestConfig requires non-empty tokenizer_sha256 pin");
    }
    if (min_n < 1 || min_n > kSelfHealMaxN || max_n < min_n || max_n > kSelfHealMaxN) {
      throw std::invalid_argument("OracleHarvestConfig invalid n-gram bounds");
    }
    if (max_ring_tokens < 64) {
      throw std::invalid_argument("OracleHarvestConfig::max_ring_tokens must be >= 64");
    }
    if (max_staged_spans < 1) {
      throw std::invalid_argument("OracleHarvestConfig::max_staged_spans must be >= 1");
    }
  }
};

struct OracleHarvestTelemetry {
  std::uint64_t staged_spans = 0;
  std::uint64_t pending_spans = 0;
  std::uint64_t promoted_spans = 0;
  std::uint64_t rejected_spans = 0;
  std::uint64_t promoted_tokens = 0;
  std::uint64_t demoted_tokens = 0;
  std::uint64_t hallucinated_promotions = 0;  // hard invariant: MUST stay 0
  std::uint64_t tombstones_emitted = 0;
  std::uint64_t tombstones_active = 0;
  std::uint64_t tombstone_blocks = 0;
  std::uint64_t ring_version = 0;
  std::uint64_t propose_queries = 0;
  std::uint64_t propose_hits = 0;
  std::uint64_t propose_misses = 0;
};

struct HarvestDecision {
  std::uint64_t stage_id = 0;
  bool promoted = false;
  int oracle_exit_code = -1;
  bool hard_invariants_ok = false;
  std::size_t span_tokens = 0;
  std::size_t tombstones_added = 0;
  std::uint64_t ring_version = 0;
  std::string status;  // "PROMOTED" | "DEMOTED_TOMBSTONED" | "DEMOTED_DROPPED"
  std::string reason;
};

class OracleGatedNgramRing {
 public:
  explicit OracleGatedNgramRing(OracleHarvestConfig cfg) : cfg_(std::move(cfg)) {
    cfg_.validate();
    index_levels_.resize(static_cast<std::size_t>(cfg_.max_n - cfg_.min_n + 1));
  }

  [[nodiscard]] const std::string& tokenizer_sha256() const noexcept { return cfg_.tokenizer_sha256; }

  // Stage a candidate output span. Staged tokens are strictly unindexed and invisible to propose()
  // until finalize_span() receives oracle_exit_code == 0 and hard_invariants_ok == true.
  [[nodiscard]] std::uint64_t stage_span(std::span<const std::int32_t> tokens, std::string_view source_id) {
    if (source_id.empty()) {
      throw std::invalid_argument("OracleGatedNgramRing::stage_span requires non-empty source_id");
    }
    if (tokens.size() < static_cast<std::size_t>(cfg_.min_n + 1)) {
      throw std::invalid_argument("OracleGatedNgramRing::stage_span requires at least min_n + 1 tokens");
    }
    if (tokens.size() + 1u > cfg_.max_ring_tokens) {
      throw std::invalid_argument("OracleGatedNgramRing::stage_span span exceeds max_ring_tokens capacity");
    }
    for (std::int32_t tok : tokens) {
      if (tok < 0) {
        throw std::invalid_argument("OracleGatedNgramRing::stage_span rejects negative sentinel token IDs");
      }
    }
    std::lock_guard<std::mutex> lock(mu_);
    if (staged_.size() >= cfg_.max_staged_spans) {
      throw std::runtime_error("OracleGatedNgramRing staging capacity exceeded");
    }
    const std::uint64_t sid = ++next_stage_id_;
    StagedSpan rec;
    rec.stage_id = sid;
    rec.source_id = std::string(source_id);
    rec.tokens.assign(tokens.begin(), tokens.end());
    staged_.emplace(sid, std::move(rec));
    ++tel_.staged_spans;
    tel_.pending_spans = staged_.size();
    return sid;
  }

  // Commit-or-keep oracle gate:
  //   - exit_code == 0 && hard_invariants_ok == true -> promote span into mutable verified ring.
  //   - otherwise -> drop staged span (0 tokens promoted) and optionally emit negative tombstones.
  HarvestDecision finalize_span(std::uint64_t stage_id, int oracle_exit_code, bool hard_invariants_ok,
                                std::string_view oracle_reason, bool emit_tombstone_on_fail = true) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = staged_.find(stage_id);
    if (it == staged_.end()) {
      throw std::invalid_argument("OracleGatedNgramRing::finalize_span unknown or already-finalized stage_id");
    }
    StagedSpan rec = std::move(it->second);
    staged_.erase(it);
    tel_.pending_spans = staged_.size();

    HarvestDecision dec;
    dec.stage_id = stage_id;
    dec.oracle_exit_code = oracle_exit_code;
    dec.hard_invariants_ok = hard_invariants_ok;
    dec.span_tokens = rec.tokens.size();
    dec.reason = std::string(oracle_reason);

    if (oracle_exit_code == 0 && hard_invariants_ok) {
      promote_verified_locked(rec.tokens);
      ++tel_.promoted_spans;
      tel_.promoted_tokens += static_cast<std::uint64_t>(rec.tokens.size());
      ++tel_.ring_version;
      dec.promoted = true;
      dec.ring_version = tel_.ring_version;
      dec.status = "PROMOTED";
      return dec;
    }

    // Oracle failed or hard invariants violated -> auto-demote (ZERO tokens added to ring).
    ++tel_.rejected_spans;
    tel_.demoted_tokens += static_cast<std::uint64_t>(rec.tokens.size());
    std::size_t added = 0;
    if (emit_tombstone_on_fail) {
      added = add_negative_tombstones_locked(rec.tokens);
    }
    dec.promoted = false;
    dec.tombstones_added = added;
    dec.ring_version = tel_.ring_version;
    dec.status = emit_tombstone_on_fail ? "DEMOTED_TOMBSTONED" : "DEMOTED_DROPPED";
    return dec;
  }

  // Proposes up to max_drafts continuation tokens from the verified mutable ring,
  // failing closed on tokenizer mismatch, negative sentinels, or active negative tombstones.
  [[nodiscard]] int propose(std::span<const std::int32_t> context, int max_drafts,
                            std::span<std::int32_t> out_drafts,
                            std::string_view expected_tokenizer_sha256) const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    ++tel_.propose_queries;
    if (expected_tokenizer_sha256.empty() || expected_tokenizer_sha256 != cfg_.tokenizer_sha256) {
      ++tel_.propose_misses;
      return 0;
    }
    const int cap = std::min({max_drafts, kSelfHealMaxGamma, static_cast<int>(out_drafts.size())});
    if (cap <= 0 || ring_tokens_.size() <= static_cast<std::size_t>(cfg_.min_n)) {
      ++tel_.propose_misses;
      return 0;
    }

    bool saw_tombstone = false;
    for (int n = cfg_.max_n; n >= cfg_.min_n; --n) {
      if (context.size() < static_cast<std::size_t>(n)) continue;
      const std::int32_t* q = context.data() + (context.size() - static_cast<std::size_t>(n));
      bool has_neg = false;
      for (int j = 0; j < n; ++j) {
        if (q[j] < 0) {
          has_neg = true;
          break;
        }
      }
      if (has_neg) continue;

      const auto& lvl = index_levels_[static_cast<std::size_t>(n - cfg_.min_n)];
      const std::uint64_t kh = detail::sh_hash_tokens(q, n);
      auto found = lvl.find(kh);
      if (found == lvl.end()) continue;

      // Scan candidate end positions most-recent-first, verifying exact prefix equality & tombstone absence.
      const auto& ends = found->second;
      for (auto rit = ends.rbegin(); rit != ends.rend(); ++rit) {
        const std::size_t end_pos = *rit;
        if (end_pos + 1u >= ring_tokens_.size()) continue;
        if (!exact_match_locked(end_pos, n, q)) continue;
        const std::int32_t first_cont = ring_tokens_[end_pos + 1u];
        if (first_cont < 0) continue;

        if (is_tombstoned_locked(q, n, first_cont)) {
          saw_tombstone = true;
          continue;
        }

        int emitted = 0;
        for (int i = 0; i < cap && (end_pos + 1u + static_cast<std::size_t>(i)) < ring_tokens_.size(); ++i) {
          const std::int32_t cand = ring_tokens_[end_pos + 1u + static_cast<std::size_t>(i)];
          if (cand < 0) break;  // stop cleanly at span boundary sentinel
          out_drafts[static_cast<std::size_t>(emitted++)] = cand;
        }
        if (emitted > 0) {
          ++tel_.propose_hits;
          return emitted;
        }
      }
    }

    if (saw_tombstone) {
      ++tel_.tombstone_blocks;
    }
    ++tel_.propose_misses;
    return 0;
  }

  // Checks if a specific (prefix, first_continuation) pair is currently tombstoned.
  [[nodiscard]] bool is_tombstoned(std::span<const std::int32_t> prefix, std::int32_t first_cont) const {
    if (prefix.empty() || static_cast<int>(prefix.size()) > cfg_.max_n || first_cont < 0) return false;
    std::lock_guard<std::mutex> lock(mu_);
    return is_tombstoned_locked(prefix.data(), static_cast<int>(prefix.size()), first_cont);
  }

  [[nodiscard]] OracleHarvestTelemetry telemetry() const {
    std::lock_guard<std::mutex> lock(mu_);
    return tel_;
  }

  [[nodiscard]] std::size_t ring_token_count() const {
    std::lock_guard<std::mutex> lock(mu_);
    return ring_tokens_.size();
  }

 private:
  struct StagedSpan {
    std::uint64_t stage_id = 0;
    std::string source_id;
    std::vector<std::int32_t> tokens;
  };

  struct TombstoneEntry {
    std::vector<std::int32_t> prefix;
    std::int32_t first_cont = -1;
  };

  bool exact_match_locked(std::size_t end_pos, int n, const std::int32_t* query) const noexcept {
    if (end_pos >= ring_tokens_.size() || end_pos + 1u < static_cast<std::size_t>(n)) return false;
    const std::int32_t* base = ring_tokens_.data() + (end_pos + 1u - static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
      if (base[i] != query[i]) return false;
    }
    return true;
  }

  bool is_tombstoned_locked(const std::int32_t* prefix, int n, std::int32_t first_cont) const noexcept {
    const std::uint64_t th = detail::sh_hash_tombstone_key(prefix, n, first_cont);
    auto it = tombstones_.find(th);
    if (it == tombstones_.end()) return false;
    for (const auto& entry : it->second) {
      if (entry.first_cont != first_cont || static_cast<int>(entry.prefix.size()) != n) continue;
      bool eq = true;
      for (int i = 0; i < n; ++i) {
        if (entry.prefix[static_cast<std::size_t>(i)] != prefix[i]) {
          eq = false;
          break;
        }
      }
      if (eq) return true;
    }
    return false;
  }

  std::size_t add_negative_tombstones_locked(const std::vector<std::int32_t>& span) {
    std::size_t added = 0;
    for (int n = cfg_.min_n; n <= cfg_.max_n; ++n) {
      if (span.size() < static_cast<std::size_t>(n + 1)) continue;
      for (std::size_t end_pos = static_cast<std::size_t>(n - 1); end_pos + 1u < span.size(); ++end_pos) {
        const std::int32_t* pfx = span.data() + (end_pos + 1u - static_cast<std::size_t>(n));
        const std::int32_t cont = span[end_pos + 1u];
        if (is_tombstoned_locked(pfx, n, cont)) continue;
        const std::uint64_t th = detail::sh_hash_tombstone_key(pfx, n, cont);
        TombstoneEntry entry;
        entry.prefix.assign(pfx, pfx + n);
        entry.first_cont = cont;
        tombstones_[th].push_back(std::move(entry));
        ++added;
        ++tel_.tombstones_emitted;
        ++tel_.tombstones_active;
      }
    }
    return added;
  }

  void clear_matching_tombstone_locked(const std::int32_t* prefix, int n, std::int32_t first_cont) {
    const std::uint64_t th = detail::sh_hash_tombstone_key(prefix, n, first_cont);
    auto it = tombstones_.find(th);
    if (it == tombstones_.end()) return;
    auto& vec = it->second;
    const std::size_t before = vec.size();
    vec.erase(std::remove_if(vec.begin(), vec.end(),
                             [&](const TombstoneEntry& e) {
                               if (e.first_cont != first_cont || static_cast<int>(e.prefix.size()) != n) return false;
                               for (int i = 0; i < n; ++i) {
                                 if (e.prefix[static_cast<std::size_t>(i)] != prefix[i]) return false;
                               }
                               return true;
                             }),
              vec.end());
    const std::size_t removed = before - vec.size();
    if (removed > 0 && tel_.tombstones_active >= removed) {
      tel_.tombstones_active -= removed;
    }
    if (vec.empty()) tombstones_.erase(it);
  }

  void rebuild_index_locked() {
    for (auto& lvl : index_levels_) lvl.clear();
    for (int n = cfg_.min_n; n <= cfg_.max_n; ++n) {
      auto& lvl = index_levels_[static_cast<std::size_t>(n - cfg_.min_n)];
      for (std::size_t pos = static_cast<std::size_t>(n - 1); pos + 1u < ring_tokens_.size(); ++pos) {
        bool has_sentinel = (ring_tokens_[pos + 1u] < 0);
        for (int j = 0; !has_sentinel && j < n; ++j) {
          if (ring_tokens_[pos - static_cast<std::size_t>(j)] < 0) has_sentinel = true;
        }
        if (has_sentinel) continue;
        const std::int32_t* pfx = ring_tokens_.data() + (pos + 1u - static_cast<std::size_t>(n));
        const std::uint64_t kh = detail::sh_hash_tokens(pfx, n);
        auto& bucket = lvl[kh];
        if (bucket.size() >= 8u) bucket.erase(bucket.begin());
        bucket.push_back(pos);
      }
    }
  }

  void promote_verified_locked(const std::vector<std::int32_t>& span) {
    // Enforce bounded ring capacity by dropping oldest prefix chunk and rebuilding index if needed.
    const std::size_t needed = span.size() + 1u;
    if (ring_tokens_.size() + needed > cfg_.max_ring_tokens) {
      const std::size_t keep = (cfg_.max_ring_tokens > needed) ? (cfg_.max_ring_tokens - needed) / 2u : 0u;
      if (keep == 0u) {
        ring_tokens_.clear();
      } else if (ring_tokens_.size() > keep) {
        const std::size_t drop = ring_tokens_.size() - keep;
        ring_tokens_.erase(ring_tokens_.begin(), ring_tokens_.begin() + static_cast<std::ptrdiff_t>(drop));
        // Insert leading boundary sentinel after truncation so truncated edge never forms bogus n-gram.
        ring_tokens_.insert(ring_tokens_.begin(), -1);
      }
      rebuild_index_locked();
    }

    if (!ring_tokens_.empty() && ring_tokens_.back() != -1) {
      ring_tokens_.push_back(-1);  // boundary sentinel separating independent verified spans
    }
    const std::size_t base_offset = ring_tokens_.size();
    ring_tokens_.insert(ring_tokens_.end(), span.begin(), span.end());
    ring_tokens_.push_back(-1);

    for (int n = cfg_.min_n; n <= cfg_.max_n; ++n) {
      if (span.size() < static_cast<std::size_t>(n + 1)) continue;
      auto& lvl = index_levels_[static_cast<std::size_t>(n - cfg_.min_n)];
      for (std::size_t local_end = static_cast<std::size_t>(n - 1); local_end + 1u < span.size(); ++local_end) {
        const std::size_t abs_end = base_offset + local_end;
        const std::int32_t* pfx = ring_tokens_.data() + (abs_end + 1u - static_cast<std::size_t>(n));
        const std::int32_t cont = ring_tokens_[abs_end + 1u];
        clear_matching_tombstone_locked(pfx, n, cont);
        const std::uint64_t kh = detail::sh_hash_tokens(pfx, n);
        auto& bucket = lvl[kh];
        if (bucket.size() >= 8u) bucket.erase(bucket.begin());
        bucket.push_back(abs_end);
      }
    }
  }

  OracleHarvestConfig cfg_;
  mutable std::mutex mu_;
  std::uint64_t next_stage_id_ = 0;
  std::unordered_map<std::uint64_t, StagedSpan> staged_;
  std::vector<std::int32_t> ring_tokens_;
  std::vector<std::unordered_map<std::uint64_t, std::vector<std::size_t>>> index_levels_;
  std::unordered_map<std::uint64_t, std::vector<TombstoneEntry>> tombstones_;
  mutable OracleHarvestTelemetry tel_{};
};

}  // namespace ingine::ngram
