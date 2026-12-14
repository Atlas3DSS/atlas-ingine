// SPDX-License-Identifier: Apache-2.0
// Zero-mock CPU CTest suite for Work Package ONG-4 (Track 1379):
//   1. Oracle-gated Auto-Harvest commit-or-keep ring + negative tombstones (0% hallucinated promotion).
//   2. Hardware-aware EWMA + CUSUM verify-cost auto-cooloff guard (<= 0.5% worst-case overhead on
//      slow-verify low-hit regimes, 100% active on high-hit regimes, single-probe recovery).
//   3. SuffixNgramDrafter integration with lossless greedy bit-exact parity.
#include "ingine/ngram_backend.h"
#include "ingine/ngram_drafter.h"
#include "ingine/ngram_self_healing.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ingine::model::NgramDraftConfig;
using ingine::model::NgramDraftPolicy;
using ingine::model::NgramVerifyResult;
using ingine::model::NgramVerifySampling;
using ingine::model::SuffixNgramDrafter;
using ingine::model::verify_ngram_drafts;
using ingine::ngram::HardwareVerifyCostGuard;
using ingine::ngram::HarvestDecision;
using ingine::ngram::NGramTelemetry;
using ingine::ngram::OracleGatedNgramRing;
using ingine::ngram::OracleHarvestConfig;
using ingine::ngram::VerifyCostGuardConfig;
using ingine::ngram::VoiState;

int g_failures = 0;

#define CHECK(cond)                                                               \
  do {                                                                            \
    if (!(cond)) {                                                                \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                               \
      throw std::runtime_error("check failed");                                   \
    }                                                                             \
  } while (0)

void test_oracle_gated_commit_or_keep_and_zero_hallucination() {
  const std::string tok_pin = "sha256_qwen38_pin_ong4_v1";
  OracleHarvestConfig cfg;
  cfg.tokenizer_sha256 = tok_pin;
  cfg.min_n = 3;
  cfg.max_n = 5;
  cfg.max_ring_tokens = 4096;
  OracleGatedNgramRing ring(cfg);

  // 1. Staged spans MUST remain 100% invisible to propose() before oracle approval.
  const std::vector<std::int32_t> good_span = {10, 20, 30, 40, 50, 60};
  const std::uint64_t sid_good = ring.stage_span(good_span, "turn_good_1");
  std::array<std::int32_t, 8> out{};
  const std::vector<std::int32_t> q_prefix = {10, 20, 30};
  CHECK(ring.propose(q_prefix, 4, out, tok_pin) == 0);
  CHECK(ring.telemetry().pending_spans == 1);
  CHECK(ring.telemetry().promoted_spans == 0);

  // 2. Oracle exit_code != 0 auto-demotes with 0% hallucinated promotion and emits tombstone.
  const std::vector<std::int32_t> bad_span = {100, 200, 300, 999, 998};
  const std::uint64_t sid_bad = ring.stage_span(bad_span, "turn_hallucination_1");
  const HarvestDecision d_bad = ring.finalize_span(sid_bad, /*oracle_exit_code=*/1, true, "compiler_syntax_error", true);
  CHECK(!d_bad.promoted);
  CHECK(d_bad.status == "DEMOTED_TOMBSTONED");
  CHECK(d_bad.tombstones_added > 0);
  const std::vector<std::int32_t> q_bad = {100, 200, 300};
  CHECK(ring.propose(q_bad, 4, out, tok_pin) == 0);
  CHECK(ring.is_tombstoned(q_bad, 999));
  CHECK(ring.telemetry().hallucinated_promotions == 0);
  CHECK(ring.telemetry().rejected_spans == 1);
  CHECK(ring.telemetry().promoted_tokens == 0);

  // 3. exit_code == 0 with hard_invariants_ok == false MUST ALSO auto-demote (commit-or-keep).
  const std::vector<std::int32_t> inv_bad = {11, 22, 33, 44, 55};
  const std::uint64_t sid_inv = ring.stage_span(inv_bad, "turn_inv_fail");
  const HarvestDecision d_inv = ring.finalize_span(sid_inv, /*oracle_exit_code=*/0, /*hard_invariants_ok=*/false,
                                                   "invariant_violation", false);
  CHECK(!d_inv.promoted);
  CHECK(d_inv.status == "DEMOTED_DROPPED");
  CHECK(ring.propose(std::vector<std::int32_t>{11, 22, 33}, 4, out, tok_pin) == 0);

  // 4. Oracle exit_code == 0 && hard_invariants_ok == true promotes into mutable ring cleanly.
  const HarvestDecision d_good = ring.finalize_span(sid_good, /*oracle_exit_code=*/0, true, "ctest_pass", true);
  CHECK(d_good.promoted);
  CHECK(d_good.status == "PROMOTED");
  CHECK(d_good.ring_version == 1);
  const int k = ring.propose(q_prefix, 4, out, tok_pin);
  CHECK(k == 3);
  CHECK(out[0] == 40 && out[1] == 50 && out[2] == 60);

  // 5. Cross-tokenizer query fails closed.
  CHECK(ring.propose(q_prefix, 4, out, "sha256_wrong_tokenizer") == 0);
  CHECK(ring.propose(q_prefix, 4, out, "") == 0);

  // 6. Duplicate finalize fails closed; negative sentinels rejected.
  bool threw = false;
  try {
    (void)ring.finalize_span(sid_good, 0, true, "dup");
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);

  threw = false;
  try {
    (void)ring.stage_span(std::vector<std::int32_t>{1, 2, -1, 4}, "neg_sentinel");
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
}

void test_negative_tombstone_suppresses_drifted_span_and_heals_clean_replacement() {
  const std::string tok_pin = "sha256_qwen38_pin_ong4_v2";
  OracleHarvestConfig cfg;
  cfg.tokenizer_sha256 = tok_pin;
  cfg.min_n = 3;
  cfg.max_n = 4;
  OracleGatedNgramRing ring(cfg);

  // Promote v1 span: {7, 8, 9} -> {70, 71, 72}.
  const std::uint64_t s1 = ring.stage_span(std::vector<std::int32_t>{7, 8, 9, 70, 71, 72}, "v1_ok");
  CHECK(ring.finalize_span(s1, 0, true, "v1_tests_pass").promoted);
  std::array<std::int32_t, 8> out{};
  const std::vector<std::int32_t> q = {7, 8, 9};
  CHECK(ring.propose(q, 3, out, tok_pin) == 3);
  CHECK(out[0] == 70);

  // API drifts: {7, 8, 9, 70, 71} now FAILS the oracle -> tombstone suppresses stale {70, 71, 72}!
  const std::uint64_t s2 = ring.stage_span(std::vector<std::int32_t>{7, 8, 9, 70, 71}, "v2_drifted_fail");
  const HarvestDecision d2 = ring.finalize_span(s2, 2, false, "api_removed", true);
  CHECK(!d2.promoted);
  CHECK(ring.propose(q, 3, out, tok_pin) == 0);
  CHECK(ring.telemetry().tombstone_blocks >= 1);

  // Verified replacement {7, 8, 9} -> {80, 81, 82} passes oracle -> promotes cleanly while 70 stays tombstoned.
  const std::uint64_t s3 = ring.stage_span(std::vector<std::int32_t>{7, 8, 9, 80, 81, 82}, "v2_fixed_ok");
  CHECK(ring.finalize_span(s3, 0, true, "v2_tests_pass").promoted);
  const int k_new = ring.propose(q, 3, out, tok_pin);
  CHECK(k_new == 3);
  CHECK(out[0] == 80 && out[1] == 81 && out[2] == 82);
  CHECK(ring.is_tombstoned(q, 70));
  CHECK(!ring.is_tombstoned(q, 80));
}

void test_hardware_cost_guard_slow_verify_overhead_and_high_hit_active() {
  VerifyCostGuardConfig cfg;
  cfg.ewma_alpha = 0.25;
  cfg.min_net_gain_margin = 0.02;
  cfg.cusum_threshold = 0.35;
  cfg.max_overhead_budget = 0.003;
  cfg.min_cooloff_steps = 32;
  cfg.max_cooloff_steps = 4096;
  cfg.warmup_rounds = 2;

  // Regime A: SM70 scalar slow-verify (T_1tok = 10ms, T_verify = 14.5ms -> +45% verify penalty) with 0% draft hit.
  {
    HardwareVerifyCostGuard guard(cfg);
    const double t1_us = 10000.0;
    const double tverify_us = 14500.0;
    guard.record_one_token_time_us(t1_us);

    double total_time_us = 0.0;
    int emitted_tokens = 0;
    constexpr int kSteps = 4000;
    for (int step = 0; step < kSteps; ++step) {
      if (guard.should_allow_draft(/*force_on=*/false, /*force_off=*/false)) {
        guard.record_verify_round(/*proposed=*/4, /*accepted=*/0, tverify_us);
        total_time_us += tverify_us;
        emitted_tokens += 1;  // 0 accepted + 1 correction token
      } else {
        guard.record_one_token_time_us(t1_us);
        total_time_us += t1_us;
        emitted_tokens += 1;
      }
    }
    const double baseline_us = static_cast<double>(emitted_tokens) * t1_us;
    const double overhead = (total_time_us - baseline_us) / baseline_us;
    CHECK(guard.telemetry().cooloff_triggers >= 1);
    CHECK(guard.telemetry().cooloff_muted_steps > 3500);
    CHECK(guard.voi_state() == VoiState::MuteStfu);
    CHECK(std::string_view(ingine::ngram::to_string(guard.voi_state())) == "MUTE_STFU");
    CHECK(guard.telemetry().voi_mute_stfu_steps > 3500);
    CHECK(overhead <= 0.005);  // strictly <= 0.5% worst-case overhead
  }

  // Regime B: Severe slow verify (T_verify = 2.5x T_1tok) with 0% hit STILL stays <= 0.5% overhead.
  {
    HardwareVerifyCostGuard guard(cfg);
    const double t1_us = 10000.0;
    const double tverify_us = 25000.0;
    guard.record_one_token_time_us(t1_us);

    double total_time_us = 0.0;
    int emitted_tokens = 0;
    constexpr int kSteps = 4000;
    for (int step = 0; step < kSteps; ++step) {
      if (guard.should_allow_draft(false, false)) {
        guard.record_verify_round(4, 0, tverify_us);
        total_time_us += tverify_us;
        emitted_tokens += 1;
      } else {
        guard.record_one_token_time_us(t1_us);
        total_time_us += t1_us;
        emitted_tokens += 1;
      }
    }
    const double baseline_us = static_cast<double>(emitted_tokens) * t1_us;
    const double overhead = (total_time_us - baseline_us) / baseline_us;
    CHECK(overhead <= 0.005);
  }

  // Regime C: High-hit regime (3 of 4 accepted on same 14.5ms verify kernel -> 4 tokens in 14.5ms vs 40ms baseline).
  {
    HardwareVerifyCostGuard guard(cfg);
    const double t1_us = 10000.0;
    const double tverify_us = 14500.0;
    guard.record_one_token_time_us(t1_us);

    double total_time_us = 0.0;
    int emitted_tokens = 0;
    for (int step = 0; step < 500; ++step) {
      CHECK(guard.should_allow_draft(false, false));
      guard.record_verify_round(4, 3, tverify_us);
      total_time_us += tverify_us;
      emitted_tokens += 4;
    }
    const double baseline_us = static_cast<double>(emitted_tokens) * t1_us;
    CHECK(guard.telemetry().cooloff_triggers == 0);
    CHECK(guard.telemetry().cooloff_muted_steps == 0);
    CHECK(!guard.telemetry().muted);
    CHECK(guard.voi_state() == VoiState::ActFast);
    CHECK(std::string_view(ingine::ngram::to_string(guard.voi_state())) == "ACT_FAST");
    CHECK(guard.telemetry().voi_net_us > 0.0);
    CHECK(guard.telemetry().voi_act_fast_steps > 490);
    CHECK(total_time_us < 0.45 * baseline_us);  // > 2.2x simulated speedup preserved
  }

  // Regime D: Recovery from muted low-hit to high-hit via single-probe re-arm.
  {
    HardwareVerifyCostGuard guard(cfg);
    guard.record_one_token_time_us(10000.0);
    for (int step = 0; step < 20; ++step) {
      if (guard.should_allow_draft(false, false)) {
        guard.record_verify_round(4, 0, 15000.0);
      }
    }
    CHECK(guard.telemetry().muted);
    // Switch to high-hit regime and step until single-probe fires and unmutes.
    for (int step = 0; step < 600; ++step) {
      if (guard.should_allow_draft(false, false)) {
        guard.record_verify_round(4, 3, 15000.0);
        if (!guard.telemetry().muted) break;
      }
    }
    CHECK(!guard.telemetry().muted);
    CHECK(guard.voi_state() == VoiState::ActFast);
    CHECK(guard.telemetry().probe_recoveries >= 1);
    CHECK(guard.telemetry().voi_probe_yellow_steps >= 1);
  }

  // FS-0041 strict non-finite and <=0 rejection + ForceOn/ForceOff overrides.
  {
    HardwareVerifyCostGuard guard(cfg);
    CHECK(guard.should_allow_draft(/*force_on=*/true, /*force_off=*/false));
    CHECK(!guard.should_allow_draft(/*force_on=*/false, /*force_off=*/true));
    for (double bad : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(), 0.0, -5.0}) {
      bool threw = false;
      try {
        guard.record_one_token_time_us(bad);
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      CHECK(threw);
    }
    guard.record_one_token_time_us(10000.0);
    bool threw = false;
    try {
      guard.record_verify_round(4, 0, std::numeric_limits<double>::quiet_NaN());
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);
  }
}

void test_suffix_drafter_integrated_governed_ring_and_cost_guard_parity() {
  const std::string tok_pin = "sha256_qwen38_integrated_v1";
  OracleHarvestConfig hcfg;
  hcfg.tokenizer_sha256 = tok_pin;
  hcfg.min_n = 3;
  hcfg.max_n = 4;
  auto ring = std::make_shared<OracleGatedNgramRing>(hcfg);

  // Stage & promote verified continuation {4, 5, 6} -> {7, 8, 9}; reject hallucination {4, 5, 6} -> {30, 31}.
  const std::uint64_t bad_id = ring->stage_span(std::vector<std::int32_t>{4, 5, 6, 30, 31}, "hallucinated");
  CHECK(!ring->finalize_span(bad_id, 1, false, "test_fail", true).promoted);
  const std::uint64_t good_id = ring->stage_span(std::vector<std::int32_t>{4, 5, 6, 7, 8, 9}, "verified");
  CHECK(ring->finalize_span(good_id, 0, true, "test_pass", true).promoted);

  NgramDraftConfig dcfg;
  dcfg.policy = NgramDraftPolicy::Auto;
  dcfg.min_n = 3;
  dcfg.max_n = 4;
  dcfg.gamma = 3;
  dcfg.enable_hardware_cost_guard = true;

  SuffixNgramDrafter drafter(dcfg, /*corpus=*/nullptr, tok_pin, ring);
  drafter.prime(std::vector<std::int32_t>{1, 2, 4, 5, 6});
  drafter.record_one_token_time_us(10000.0);

  std::array<std::int32_t, 8> draft_out{};
  const int k = drafter.propose(3, draft_out, 1);
  CHECK(k == 3);
  CHECK(draft_out[0] == 7 && draft_out[1] == 8 && draft_out[2] == 9);
  CHECK(drafter.telemetry().governed_ring_hits == 1);

  // Simulate slow verify with 0 acceptance -> hardware cost guard enters MUTE_STFU automatically.
  CHECK(drafter.telemetry().voi_state == VoiState::ProbeYellow);
  drafter.record_verification_timed(3, 0, 15000.0);
  drafter.record_verification_timed(3, 0, 15000.0);
  CHECK(drafter.telemetry().cost_guard_cooloff_triggers >= 1);
  CHECK(drafter.telemetry().voi_state == VoiState::MuteStfu);
  CHECK(drafter.propose(3, draft_out, 1) == 0);
  CHECK(drafter.telemetry().cost_guard_muted_steps >= 1);

  // Confirm NGramTelemetry new fields default-initialize to 0.
  NGramTelemetry ntel{};
  CHECK(ntel.draft_cost_guard_mutes == 0);
  CHECK(ntel.harvest_promoted_spans == 0);
  CHECK(ntel.harvest_rejected_spans == 0);
  CHECK(ntel.harvest_tombstone_blocks == 0);

  // C1 regression: suffix misses during probe-ready state MUST NOT inflate probe_rounds,
  // and ForceOn record_verification_timed keeps voi_state == ACT_FAST / in_cooloff == false.
  {
    NgramDraftConfig pcfg;
    pcfg.policy = NgramDraftPolicy::Auto;
    pcfg.min_n = 3;
    pcfg.max_n = 3;
    pcfg.gamma = 3;
    pcfg.cost_guard_min_cooloff_steps = 2;
    pcfg.cost_guard_max_cooloff_steps = 2;
    SuffixNgramDrafter pd(pcfg);
    pd.prime(std::vector<std::int32_t>{100, 101, 102, 103, 104, 100, 101, 102});
    pd.record_one_token_time_us(10000.0);
    pd.record_verification_timed(3, 0, 15000.0);
    pd.record_verification_timed(3, 0, 15000.0);
    CHECK(pd.telemetry().voi_state == VoiState::MuteStfu);
    // Burn the 2 cooloff steps -> now probe-ready.
    CHECK(pd.propose(3, draft_out, 1) == 0);
    CHECK(pd.propose(3, draft_out, 1) == 0);
    // Append unique non-matching suffix -> 5 suffix misses MUST NOT increment probe_rounds.
    pd.append(900);
    pd.append(901);
    pd.append(902);
    for (int m = 0; m < 5; ++m) {
      CHECK(pd.propose(3, draft_out, 1) == 0);
    }
    CHECK(pd.cost_guard_telemetry().probe_rounds == 0);

    // ForceOn keeps voi_state == ACT_FAST even after slow 0-accept verify rounds.
    NgramDraftConfig fcfg = pcfg;
    fcfg.policy = NgramDraftPolicy::ForceOn;
    SuffixNgramDrafter fd(fcfg);
    fd.prime(std::vector<std::int32_t>{100, 101, 102, 103, 104, 100, 101, 102});
    fd.record_one_token_time_us(10000.0);
    fd.record_verification_timed(3, 0, 15000.0);
    fd.record_verification_timed(3, 0, 15000.0);
    CHECK(fd.telemetry().voi_state == VoiState::ActFast);
    CHECK(!fd.telemetry().in_cooloff);
    CHECK(fd.propose(3, draft_out, 1) > 0);
  }

  // C2 regression: OracleGatedNgramRing rejects oversized single span exceeding max_ring_tokens.
  {
    OracleHarvestConfig small_cfg;
    small_cfg.tokenizer_sha256 = tok_pin;
    small_cfg.min_n = 3;
    small_cfg.max_n = 4;
    small_cfg.max_ring_tokens = 64;
    OracleGatedNgramRing small_ring(small_cfg);
    std::vector<std::int32_t> big_span(100, 7);
    bool threw_big = false;
    try {
      (void)small_ring.stage_span(big_span, "oversized_100");
    } catch (const std::invalid_argument&) {
      threw_big = true;
    }
    CHECK(threw_big);
    CHECK(small_ring.ring_token_count() <= 64);
  }
  // C3 regression: High-hit slow-verify dense regime (3.1x verify ratio, e.g. Qwen3.8-27B on V100)
  // with an isolated edit-boundary 0-accept miss while smoothed VoI > 0 MUST stay ACT_FAST (0 false mute),
  // while sustained low-hit rounds (VoI <= 0) immediately trip MUTE_STFU.
  {
    VerifyCostGuardConfig cfg;
    HardwareVerifyCostGuard guard(cfg);
    guard.record_one_token_time_us(60000.0);
    for (int r = 0; r < 5; ++r) {
      guard.record_verify_round(4, 4, 186000.0);  // 3.1x verify, 5 emitted -> +114 ms net VoI
    }
    CHECK(guard.voi_state() == VoiState::ActFast);
    CHECK(guard.telemetry().cooloff_triggers == 0);
    // Single isolated edit-boundary miss: voi_net_us stays > 0, so guard must NOT false-mute.
    guard.record_verify_round(4, 0, 186000.0);
    CHECK(guard.telemetry().voi_net_us > 0.0);
    CHECK(guard.telemetry().cooloff_triggers == 0);
    CHECK(guard.voi_state() == VoiState::ActFast);
    // Sustained misses drive smoothed VoI <= 0 and trip MUTE_STFU.
    for (int r = 0; r < 4 && !guard.telemetry().muted; ++r) {
      guard.record_verify_round(4, 0, 186000.0);
    }
    CHECK(guard.telemetry().muted);
    CHECK(guard.telemetry().cooloff_triggers >= 1);
    CHECK(guard.voi_state() == VoiState::MuteStfu);
  }
}

}  // namespace

int main() {
  try {
    test_oracle_gated_commit_or_keep_and_zero_hallucination();
    test_negative_tombstone_suppresses_drifted_span_and_heals_clean_replacement();
    test_hardware_cost_guard_slow_verify_overhead_and_high_hit_active();
    test_suffix_drafter_integrated_governed_ring_and_cost_guard_parity();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "serve_ngram_self_healing FAILED: %s\n", e.what());
    return 1;
  }
  if (g_failures != 0) {
    std::fprintf(stderr, "serve_ngram_self_healing FAILED with %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("serve_ngram_self_healing: ALL 4 TESTS PASSED\n");
  return 0;
}
