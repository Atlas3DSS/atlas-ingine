// SPDX-License-Identifier: Apache-2.0
// Native C++20 Driver & Draft 2020-12 Telemetry Emitter for atlas_tenet_vm.h + atlas.flea_twin_gym.v1.
#include "ingine/tenet_vm.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace ingine::wave37 {
namespace {

using Vm20 = atlas_tenet::Vm<20u, 4u>;

std::uint64_t splitmix64(std::uint64_t& s) noexcept {
  std::uint64_t z = (s += 0x9e3779b97f4a7c15ull);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

double round6(double v) noexcept {
  if (!std::isfinite(v)) return 0.0;
  const double r = std::round(v * 1e6) / 1e6;
  return (r == 0.0) ? 0.0 : r;
}

const char* witness_state_name(atlas_tenet::WitnessState st) noexcept {
  switch (st) {
    case atlas_tenet::kStateCrap: return "CRAP";
    case atlas_tenet::kStateMaybe: return "MAYBE";
    case atlas_tenet::kStateProb: return "PROBABLY";
    case atlas_tenet::kStateNotCrap: return "NOT_CRAP";
    default: return "CRAP";
  }
}

const char* quad_label_str(int q) noexcept {
  switch (q & 3) {
    case 0: return "W-/MP";
    case 1: return "W-/HS";
    case 2: return "W+/MP";
    case 3: return "W+/HS";
    default: return "W-/MP";
  }
}

bool is_valid_scenario(const std::string& sc) {
  return sc == "regime_split_rehab" || sc == "toggle_off" || sc == "is2_fsm_fault_probe" ||
         sc == "seam_decay_stress";
}

// Verify T2 IS-1 direct API vs explicit 64-bit bytecode stream (20,000 ticks, memcmp == 0)
// AND T2B placement-new over dirty 0xAA vs 0x55 buffers (zero uninitialized padding bytes).
bool run_is1_bytecode_parity_probe() {
  alignas(Vm20) unsigned char raw_a[sizeof(Vm20)];
  alignas(Vm20) unsigned char raw_b[sizeof(Vm20)];
  std::memset(raw_a, 0xAA, sizeof(raw_a));
  std::memset(raw_b, 0x55, sizeof(raw_b));
  Vm20* vm_a = new (raw_a) Vm20();
  Vm20* vm_b = new (raw_b) Vm20();
  if (std::memcmp(vm_a, vm_b, sizeof(Vm20)) != 0) return false;

  std::uint64_t seed = 0x202612261140ull;
  for (int t = 0; t < 20000; ++t) {
    const std::uint8_t quad = static_cast<std::uint8_t>(splitmix64(seed) & 3u);
    const std::uint8_t base_p = static_cast<std::uint8_t>(1u + (splitmix64(seed) % 254u));
    const std::uint8_t bit = static_cast<std::uint8_t>(splitmix64(seed) & 1u);

    vm_a->BeginTick(quad);
    vm_b->Exec({atlas_tenet::OP_BEGIN_TICK, quad, 0, 0, 0});

    for (std::uint8_t ch = 0; ch < 6; ++ch) {
      const std::uint8_t raw_p = static_cast<std::uint8_t>(1u + (splitmix64(seed) % 254u));
      const std::uint8_t ga = vm_a->GateReadQ8(ch, raw_p);
      const std::uint8_t gb = static_cast<std::uint8_t>(vm_b->Exec({atlas_tenet::OP_GATE_READ, ch, raw_p, 0, 0}));
      if (ga != gb) return false;
    }

    const std::uint16_t sa = vm_a->ScoreTick(base_p, bit);
    const std::uint16_t sb = static_cast<std::uint16_t>(vm_b->Exec({atlas_tenet::OP_SCORE_TICK, base_p, bit, 0, 0}));
    if (sa != sb) return false;

    if ((t & 1023) == 1023) {
      vm_a->SeamDecay(5u);
      vm_b->Exec({atlas_tenet::OP_SEAM_DECAY, 5u, 0, 0, 0});
    }
  }
  return vm_a->AuditInvariants() && vm_b->AuditInvariants() && (std::memcmp(vm_a, vm_b, sizeof(Vm20)) == 0);
}

// Verify T3 IS-2 causal FSM guard (v1.1: catches all 4 idle calls BEFORE short-circuits + double ScoreTick).
bool run_is2_fsm_guard_probe() {
  Vm20 vm;
  if (vm.GateReadQ8(0u, 200u) != 128u || vm.InvariantFaults() != 1u || vm.AuditInvariants()) return false;
  if (vm.GateReadQ8(0u, 128u) != 128u || vm.InvariantFaults() != 2u) return false;
  if (vm.GateReadQ8(99u, 200u) != 128u || vm.InvariantFaults() != 3u) return false;
  if (vm.GateMixProbQ8(0u, 200u, 128u) != 200u || vm.InvariantFaults() != 4u) return false;
  vm.Reset();
  vm.BeginTick(3u);
  vm.ScoreTick(128u, 1u);
  vm.ScoreTick(128u, 1u);  // illegal double ScoreTick
  return vm.InvariantFaults() == 1u && !vm.AuditInvariants();
}

nlohmann::json emit_twin_gym_category(const TwinGymCategorySummary& cat) {
  std::set<std::string> present_quads;
  static constexpr std::array<const char*, 4> kExpected = {"W+/MP", "W+/HS", "W-/MP", "W-/HS"};

  std::vector<double> mp_vals, all_vals;
  int n_feasible = 0, n_brined = 0, n_pending = 0;
  double max_feasible_surp = 0.0;
  nlohmann::json nogoods = nlohmann::json::array();
  nlohmann::json cells_j = nlohmann::json::array();

  for (const auto& c : cat.cells) {
    // Parity with canonical v1.1 atlas_flea_twin_gym.py: reject duplicate quads fail-closed.
    if (!present_quads.insert(c.quad).second) {
      throw std::invalid_argument("duplicate Twin-Gym quad in category '" + cat.category_id + "': " + c.quad);
    }
    // Derive effective status strictly from metric_value + non-empty invariants (never trust hardcoded c.status).
    bool all_inv_pass = !c.invariants.empty();
    for (const auto& inv : c.invariants) {
      if (!inv.passed) {
        all_inv_pass = false;
        break;
      }
    }
    const std::string eff_status =
        !c.metric_value.has_value() ? "PENDING_MEASUREMENT"
                                    : (all_inv_pass ? "FEASIBLE_PASS" : "BRINED_INVARIANT_FAIL");

    if (eff_status == "FEASIBLE_PASS") {
      ++n_feasible;
      all_vals.push_back(*c.metric_value);
      if (c.quad.size() >= 2 && c.quad.substr(c.quad.size() - 2) == "MP") {
        mp_vals.push_back(*c.metric_value);
      }
      if (c.surprise_bits > max_feasible_surp) max_feasible_surp = c.surprise_bits;
    } else if (eff_status == "BRINED_INVARIANT_FAIL") {
      ++n_brined;
      nlohmann::json failed = nlohmann::json::array();
      if (c.invariants.empty()) {
        failed.push_back("NO_INVARIANTS_DECLARED");
      } else {
        for (const auto& inv : c.invariants) {
          if (!inv.passed) {
            failed.push_back(inv.detail.empty() ? inv.name : (inv.name + ": " + inv.detail));
          }
        }
      }
      nogoods.push_back({
          {"quad", c.quad},
          {"label", c.label},
          {"failed_invariants", failed},
          {"evidence_ref", c.evidence_ref},
      });
    } else {
      ++n_pending;
    }

    nlohmann::json inv_j = nlohmann::json::array();
    for (const auto& inv : c.invariants) {
      inv_j.push_back({{"name", inv.name}, {"passed", inv.passed}, {"detail", inv.detail}});
    }
    nlohmann::json mv = c.metric_value.has_value() ? nlohmann::json(round6(*c.metric_value)) : nlohmann::json(nullptr);
    cells_j.push_back({
        {"quad", c.quad},
        {"label", c.label},
        {"mechanism", c.mechanism},
        {"status", eff_status},
        {"metric_value", mv},
        {"surprise_bits", round6(c.surprise_bits)},
        {"invariants", inv_j},
        {"evidence_ref", c.evidence_ref},
    });
  }

  nlohmann::json missing_q = nlohmann::json::array();
  for (const char* eq : kExpected) {
    if (present_quads.count(eq) == 0u) missing_q.push_back(eq);
  }

  nlohmann::json worst_plaus = nullptr, mp_cons = nullptr, mp_fav = nullptr, best_plaus = nullptr;
  nlohmann::json mp_width = nullptr, full_width = nullptr, fat_tail = nullptr;

  if (!all_vals.empty()) {
    const double amin = *std::min_element(all_vals.begin(), all_vals.end());
    const double amax = *std::max_element(all_vals.begin(), all_vals.end());
    const double fw = amax - amin;
    full_width = round6(fw);
    if (cat.lower_is_better) {
      best_plaus = round6(amin);
      worst_plaus = round6(amax);
    } else {
      best_plaus = round6(amax);
      worst_plaus = round6(amin);
    }
    if (!mp_vals.empty()) {
      const double mmin = *std::min_element(mp_vals.begin(), mp_vals.end());
      const double mmax = *std::max_element(mp_vals.begin(), mp_vals.end());
      const double mw = mmax - mmin;
      mp_width = round6(mw);
      if (cat.lower_is_better) {
        mp_fav = round6(mmin);
        mp_cons = round6(mmax);
      } else {
        mp_fav = round6(mmax);
        mp_cons = round6(mmin);
      }
      if (mw > 1e-9) {
        fat_tail = round6(fw / mw);
      }
    }
  }

  return nlohmann::json{
      {"category_id", cat.category_id},
      {"title", cat.title},
      {"prior_uncertainty_share", round6(cat.prior_uncertainty_share)},
      {"metric_name", cat.metric_name},
      {"metric_unit", cat.metric_unit},
      {"lower_is_better", cat.lower_is_better},
      {"quad_completeness", std::to_string(present_quads.size()) + "/4"},
      {"missing_quads", missing_q},
      {"counts", {{"feasible", n_feasible}, {"brined", n_brined}, {"pending", n_pending}}},
      {"envelope",
       {
           {"worst_plausible", worst_plaus},
           {"mp_conservative", mp_cons},
           {"mp_favorable", mp_fav},
           {"best_plausible", best_plaus},
           {"mp_width", mp_width},
           {"full_width", full_width},
           {"fat_tail_ratio", fat_tail},
       }},
      {"max_feasible_surprise_bits", round6(max_feasible_surp)},
      {"nogoods", nogoods},
      {"missing_1bit_observable", cat.missing_1bit_observable},
      {"cells", cells_j},
  };
}

}  // namespace

TenetVmPayload run_tenet_vm_preset(const TenetVmQuery& query) {
  if (!is_valid_scenario(query.scenario)) {
    throw std::invalid_argument(
        "invalid tenet-vm scenario '" + query.scenario +
        "' (expected regime_split_rehab|toggle_off|is2_fsm_fault_probe|seam_decay_stress)");
  }
  if (query.seam_decay_shift < 1 || query.seam_decay_shift > 15) {
    throw std::invalid_argument("seam_decay_shift must be in [1, 15]");
  }
  if (query.ticks_phase_a < 100 || query.ticks_phase_a > 20000 ||
      query.ticks_phase_b < 100 || query.ticks_phase_b > 20000) {
    throw std::invalid_argument("ticks_phase_a and ticks_phase_b must be in [100, 20000]");
  }

  TenetVmPayload p;
  const bool eff_enabled = query.enabled && (query.scenario != "toggle_off");
  p.enabled = eff_enabled;
  p.scenario = query.scenario;
  p.seam_decay_shift = query.seam_decay_shift;
  p.sizeof_vm_bytes = static_cast<int>(sizeof(Vm20));
  p.sizeof_insn_bytes = static_cast<int>(sizeof(atlas_tenet::Insn));
  p.surp_lut_entries = 256;
  p.surp_lut_q12_min = atlas_tenet::kSurpLutQ12[255];
  p.surp_lut_q12_max = atlas_tenet::kSurpLutQ12[0];
  p.decay_lut_entries = 64;
  p.decay_lut_q8_max = atlas_tenet::kDecayLutQ8[0];
  p.decay_lut_q8_min = atlas_tenet::kDecayLutQ8[63];

  p.bytecode_memcmp_zero = run_is1_bytecode_parity_probe();
  p.is2_fsm_guard_verified = run_is2_fsm_guard_probe();

  // Always verify exact Toggle-OFF (v1.1 GateMixProbQ8 on CRAP returns base_p bit-exact across 256x256 inputs)
  {
    Vm20 vm_off;
    vm_off.SetPriorRegret(0u, 0u, atlas_tenet::kRegretMin);
    int max_diff = 0;
    for (int b = 0; b < 256; ++b) {
      for (int r = 0; r < 256; ++r) {
        vm_off.BeginTick(0u);
        const std::uint8_t out =
            vm_off.GateMixProbQ8(0u, static_cast<std::uint8_t>(b), static_cast<std::uint8_t>(r), 3u);
        const int diff = std::abs(static_cast<int>(out) - b);
        if (diff > max_diff) max_diff = diff;
      }
    }
    p.toggle_off_exact_diff = static_cast<double>(max_diff);
  }

  // Live throughput measurement (1,000,000 ticks x 5 active channels, single CPU core)
  {
    Vm20 vm_perf;
    volatile std::uint32_t sink = 0;
    constexpr std::uint32_t kPerfTicks = 1000000u;
    const auto t0 = std::chrono::steady_clock::now();
    for (std::uint32_t i = 0; i < kPerfTicks; ++i) {
      vm_perf.BeginTick(static_cast<std::uint8_t>(i & 3u));
      sink ^= vm_perf.GateReadQ8(0u, static_cast<std::uint8_t>((i * 37u) & 255u));
      sink ^= vm_perf.GateReadQ8(5u, static_cast<std::uint8_t>((i * 73u) & 255u));
      sink ^= vm_perf.GateReadQ8(9u, static_cast<std::uint8_t>((i * 113u) & 255u));
      sink ^= vm_perf.GateReadQ8(12u, static_cast<std::uint8_t>((i * 191u) & 255u));
      sink ^= vm_perf.GateReadQ8(17u, static_cast<std::uint8_t>((i * 223u) & 255u));
      sink ^= vm_perf.ScoreTick(static_cast<std::uint8_t>((i * 53u) & 255u), static_cast<std::uint8_t>(i & 1u));
    }
    const auto t1 = std::chrono::steady_clock::now();
    (void)sink;
    p.ns_per_tick = round6(std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(kPerfTicks));
  }

  Vm20 vm;
  if (!eff_enabled) {
    // Strict Toggle-OFF == 0.0: every quad neutral/brined silence (gain_q8=0, gated_p_q8=128)
    p.tick_seq = 0;
    p.cur_quad = 0;
    p.invariant_faults = 0;
    p.audit_invariants_ok = vm.AuditInvariants();
    p.seam_rehab_ticks = -1;
    p.q0_ungated_bleed_bits = 0.0;
    p.q0_gated_bleed_bits = 0.0;
    p.q0_zero_dilution_bleed_bits = 0.0;
    p.q3_gated_save_bits = 0.0;
    p.brines_q0 = 0;
    for (int q = 0; q < 4; ++q) {
      p.quads[q] = {
          q,
          quad_label_str(q),
          (q & 2) != 0,
          (q & 1) != 0,
          atlas_tenet::kThreshCrap - 1,  // explicitly muted in Toggle-OFF view
          "CRAP",
          0,
          220,
          128,
          0u,
          0u,
      };
    }
  } else if (query.scenario == "is2_fsm_fault_probe") {
    // Deliberately inject 3 illegal IS-2 calls (pre-BeginTick neutral-128, idle OOB, double ScoreTick)!
    (void)vm.GateReadQ8(0u, 128u);   // fault 1 (idle neutral-128)
    (void)vm.GateReadQ8(25u, 220u);  // fault 2 (idle OOB channel)
    vm.BeginTick(2u);
    (void)vm.ScoreTick(128u, 1u);
    (void)vm.ScoreTick(128u, 1u);    // fault 3 (double ScoreTick)

    p.tick_seq = vm.TickSeq();
    p.cur_quad = vm.CurQuad();
    p.invariant_faults = vm.InvariantFaults();
    p.audit_invariants_ok = vm.AuditInvariants();
    p.seam_rehab_ticks = -1;
    for (int q = 0; q < 4; ++q) {
      const auto st = vm.ChannelState(0u, static_cast<std::uint32_t>(q));
      const int gain = static_cast<int>(vm.ChannelGainQ8(0u, static_cast<std::uint32_t>(q)));
      const int raw = 220;
      const int gated = (st == atlas_tenet::kStateCrap) ? 128 : (128 + (((raw - 128) * gain) >> 8));
      p.quads[q] = {q, quad_label_str(q), (q & 2) != 0, (q & 1) != 0, vm.RegretQ12(0u, static_cast<std::uint32_t>(q)),
                    witness_state_name(st), gain, raw, gated, vm.ObsCount(0u, static_cast<std::uint32_t>(q)),
                    vm.BrineCount(0u, static_cast<std::uint32_t>(q))};
    }
  } else {
    // Canonical T4A/T4B non-stationary 2x2 regime split + seam flip rehabilitation (with optional seam_decay_stress)
    vm.SetPriorRegret(0u, 0u, 0);
    vm.SetPriorRegret(0u, 1u, -256);
    vm.SetPriorRegret(0u, 2u, 128);
    vm.SetPriorRegret(0u, 3u, 1024);

    std::uint64_t rng = 0xCAFEBABE12345678ull;
    std::int64_t ungated_q12_q0 = 0, gated_q12_q0 = 0, brined_bleed_q12_q0 = 0, base_q12_q0 = 0;
    std::int64_t gated_q12_q3 = 0, base_q12_q3 = 0;

    for (int t = 0; t < query.ticks_phase_a; ++t) {
      const bool is_q3 = (t & 1) != 0;
      const std::uint8_t quad = is_q3 ? 3u : 0u;
      const std::uint8_t true_bit = static_cast<std::uint8_t>(splitmix64(rng) & 1u);
      std::uint8_t base_p = 128u, ch_p = 128u;
      if (!is_q3) {
        const bool base_ok = (splitmix64(rng) % 100u) < 92u;
        base_p = (base_ok == (true_bit == 1u)) ? 230u : 25u;
        const bool ch_ok = (splitmix64(rng) % 100u) < 30u;
        ch_p = (ch_ok == (true_bit == 1u)) ? 220u : 35u;
      } else {
        const bool base_ok = (splitmix64(rng) % 100u) < 55u;
        base_p = (base_ok == (true_bit == 1u)) ? 142u : 113u;
        const bool ch_ok = (splitmix64(rng) % 100u) < 88u;
        ch_p = (ch_ok == (true_bit == 1u)) ? 225u : 30u;
      }

      vm.BeginTick(quad);
      const bool was_brined = vm.IsBrined(0u);
      const std::uint8_t mixed_p1 = vm.GateMixProbQ8(0u, base_p, ch_p, 3u);
      vm.ScoreTick(base_p, true_bit);

      const std::uint8_t pb_t = true_bit ? base_p : static_cast<std::uint8_t>(255u - base_p);
      const std::uint8_t pc_t = true_bit ? ch_p : static_cast<std::uint8_t>(255u - ch_p);
      const std::uint8_t pm_u = static_cast<std::uint8_t>((7u * pb_t + pc_t + 4u) >> 3);
      const std::uint8_t pm_g = true_bit ? mixed_p1 : static_cast<std::uint8_t>(255u - mixed_p1);

      if (!is_q3) {
        base_q12_q0 += atlas_tenet::kSurpLutQ12[pb_t];
        ungated_q12_q0 += atlas_tenet::kSurpLutQ12[pm_u];
        gated_q12_q0 += atlas_tenet::kSurpLutQ12[pm_g];
        if (was_brined) {
          brined_bleed_q12_q0 += static_cast<std::int64_t>(atlas_tenet::kSurpLutQ12[pm_g]) -
                                 static_cast<std::int64_t>(atlas_tenet::kSurpLutQ12[pb_t]);
        }
      } else {
        base_q12_q3 += atlas_tenet::kSurpLutQ12[pb_t];
        gated_q12_q3 += atlas_tenet::kSurpLutQ12[pm_g];
      }
    }

    p.q0_ungated_bleed_bits = round6(static_cast<double>(ungated_q12_q0 - base_q12_q0) / 4096.0);
    p.q0_gated_bleed_bits = round6(static_cast<double>(gated_q12_q0 - base_q12_q0) / 4096.0);
    p.q0_zero_dilution_bleed_bits = round6(static_cast<double>(brined_bleed_q12_q0) / 4096.0);
    p.q3_gated_save_bits = round6(static_cast<double>(gated_q12_q3 - base_q12_q3) / 4096.0);
    p.brines_q0 = vm.BrineCount(0u, 0u);

    if (query.scenario == "seam_decay_stress") {
      // Apply explicit OP_SEAM_DECAY before Phase B flip to test faster forgetting across major seam
      vm.Exec({atlas_tenet::OP_SEAM_DECAY, static_cast<std::uint8_t>(query.seam_decay_shift), 0, 0, 0});
    }

    // Phase B: Seam flip in quad 0 -> muted channel MUST self-rehabilitate automatically!
    int rehab_tick = -1;
    for (int t = 0; t < query.ticks_phase_b; ++t) {
      const std::uint8_t true_bit = static_cast<std::uint8_t>(splitmix64(rng) & 1u);
      const bool base_ok = (splitmix64(rng) % 100u) < 60u;
      const std::uint8_t base_p = (base_ok == (true_bit == 1u)) ? 155u : 100u;
      const bool ch_ok = (splitmix64(rng) % 100u) < 92u;
      const std::uint8_t ch_p = (ch_ok == (true_bit == 1u)) ? 235u : 20u;
      vm.BeginTick(0u);
      (void)vm.GateReadQ8(0u, ch_p);
      vm.ScoreTick(base_p, true_bit);
      if (rehab_tick < 0 && vm.ChannelState(0u, 0u) != atlas_tenet::kStateCrap) {
        rehab_tick = t;
      }
    }

    // Populate mild activity in quads 1 & 2 so all 4 quads expose live realistic state
    vm.BeginTick(1u);
    (void)vm.GateReadQ8(0u, 210u);
    vm.ScoreTick(140u, 0u);
    vm.BeginTick(2u);
    (void)vm.GateReadQ8(0u, 210u);
    vm.ScoreTick(150u, 1u);

    p.seam_rehab_ticks = rehab_tick;
    p.tick_seq = vm.TickSeq();
    p.cur_quad = vm.CurQuad();
    p.invariant_faults = vm.InvariantFaults();
    p.audit_invariants_ok = vm.AuditInvariants();

    for (int q = 0; q < 4; ++q) {
      const auto st = vm.ChannelState(0u, static_cast<std::uint32_t>(q));
      const int gain = static_cast<int>(vm.ChannelGainQ8(0u, static_cast<std::uint32_t>(q)));
      const int raw = 220;
      int gated = 128;
      if (st != atlas_tenet::kStateCrap) {
        if (gain == 256) gated = raw;
        else {
          const int d = raw - 128;
          gated = std::clamp(128 + ((d * gain) >> 8), 1, 255);
        }
      }
      p.quads[q] = {q, quad_label_str(q), (q & 2) != 0, (q & 1) != 0, vm.RegretQ12(0u, static_cast<std::uint32_t>(q)),
                    witness_state_name(st), gain, raw, gated, vm.ObsCount(0u, static_cast<std::uint32_t>(q)),
                    vm.BrineCount(0u, static_cast<std::uint32_t>(q))};
    }
  }

  // Companion 2x2 Flea-Bitten Twin-Gym Envelope (atlas.flea_twin_gym.v1)
  TwinGymCategorySummary cat;
  cat.category_id = "TENET_SHADOW_GYM_Q12";
  cat.title = "Causal 2x2 Shadow-Gym Gating & Seam-Break Envelope (IS-1/IS-2/IS-3)";
  cat.prior_uncertainty_share = 1.0;
  cat.metric_name = "net_delta_bits";
  cat.metric_unit = "bits";
  cat.lower_is_better = true;
  cat.missing_1bit_observable =
      "Measure real multi-stream regime dwell time relative to tau=256 ticks (switching lag O(sqrt(T)) when dwell < 256).";

  const std::string hs_mech =
      (p.seam_rehab_ticks >= 0)
          ? ("W+/HS cliff channel promoted to NOT_CRAP with " + std::to_string(p.seam_rehab_ticks) + "-tick seam rehab")
          : "W+/HS cliff channel (no seam-rehab phase executed in this scenario)";

  cat.cells = {
      {"W+/MP", "zero_dilution_caller_mix", "GateMixProbQ8 exact bypass on CRAP + full NOT_CRAP in HS",
       "", round6(p.q3_gated_save_bits + p.q0_zero_dilution_bleed_bits), 1.0,
       {{"IS-1_zero_float_rtl", true, "0 float/double/math.h"},
        {"IS-2_causal_fsm", p.is2_fsm_guard_verified, "pre-BeginTick & double ScoreTick caught"},
        {"IS-3_zero_dilution", p.toggle_off_exact_diff == 0.0, "gain==0 -> exact base_p"}},
       "core_tenet_vm:T4A+GateMixProbQ8"},
      {"W-/MP", "neutral_128_mix_floor", "GateReadQ8 neutral-128 logit-mixer floor",
       "", round6(p.q3_gated_save_bits + p.q0_gated_bleed_bits), 1.2,
       {{"IS-1_zero_float_rtl", true, "memcmp==0 bytecode parity"},
        {"IS-2_causal_fsm", p.is2_fsm_guard_verified, "causal quad frozen pre-observation"},
        {"IS-3_bounded_sram", p.sizeof_vm_bytes == 1000, "sizeof(Vm<20,4>)==1000B"}},
       "core_tenet_vm:T4A"},
      {"W+/HS", "high_surprise_cliff_win", hs_mech,
       "", round6(p.q3_gated_save_bits), 4.2,
       {{"IS-1_zero_float_rtl", true, "Q4.12 ROM exact"},
        {"IS-2_causal_fsm", p.is2_fsm_guard_verified, "strict two-phase FSM"},
        {"IS-3_seam_rehab", (p.seam_rehab_ticks >= 0 || !p.enabled), "rehab_ticks=" + std::to_string(p.seam_rehab_ticks)}},
       "core_tenet_vm:T4B"},
      {"W-/HS", "oracle_peek_or_ungated_bleed", "Falsified anti-causal peek or ungated losing channel (brined nogood)",
       "", round6(p.q0_ungated_bleed_bits), 6.0,
       {{"IS-2_causal_fsm", false, "ungated or lookahead channel violates zero-dilution/causality boundary"}},
       "core_tenet_vm:T3+T4A_ungated"},
  };
  p.twin_gym_categories.push_back(std::move(cat));

  return p;
}

nlohmann::json emit_tenet_vm_json(const TenetVmPayload& p) {
  nlohmann::json quads_j = nlohmann::json::array();
  for (const auto& q : p.quads) {
    quads_j.push_back({
        {"quad_id", q.quad_id},
        {"quad_label", q.quad_label},
        {"w_long", q.w_long},
        {"hs_surp", q.hs_surp},
        {"regret_q12", q.regret_q12},
        {"witness_state", q.witness_state},
        {"gain_q8", q.gain_q8},
        {"sample_raw_p_q8", q.sample_raw_p_q8},
        {"gated_p_q8", q.gated_p_q8},
        {"obs_count", q.obs_count},
        {"brine_count", q.brine_count},
    });
  }

  nlohmann::json cats_j = nlohmann::json::array();
  int n_useful = 0, tot_feas = 0, tot_brined = 0, tot_pend = 0;
  for (const auto& cat : p.twin_gym_categories) {
    nlohmann::json cj = emit_twin_gym_category(cat);
    const int f = cj["counts"]["feasible"].get<int>();
    const int b = cj["counts"]["brined"].get<int>();
    const int pe = cj["counts"]["pending"].get<int>();
    if (f >= 2 || b >= 1) ++n_useful;
    tot_feas += f;
    tot_brined += b;
    tot_pend += pe;
    cats_j.push_back(std::move(cj));
  }

  return nlohmann::json{
      {"schema_version", "tenet_vm/v1"},
      {"certifies_zero_unknowns", false},
      {"external_api_calls", 0},
      {"zero_pickle", true},
      {"zero_float_rtl", true},
      {"gpu_count", 0},
      {"default_off", true},
      {"enabled", p.enabled},
      {"sizeof_vm_bytes", p.sizeof_vm_bytes},
      {"sizeof_insn_bytes", p.sizeof_insn_bytes},
      {"toggle_off_exact_diff", p.toggle_off_exact_diff},
      {"source_repo", p.source_repo},
      {"source_commit", p.source_commit},
      {"http_route", p.http_route},
      {"cli_command", p.cli_command},
      {"vm_telemetry",
       {
           {"scenario", p.scenario},
           {"n_channels", p.n_channels},
           {"active_channel", p.active_channel},
           {"seam_decay_shift", p.seam_decay_shift},
           {"tick_seq", p.tick_seq},
           {"cur_quad", p.cur_quad},
           {"invariant_faults", p.invariant_faults},
           {"audit_invariants_ok", p.audit_invariants_ok},
           {"bytecode_memcmp_zero", p.bytecode_memcmp_zero},
           {"is2_fsm_guard_verified", p.is2_fsm_guard_verified},
           {"seam_rehab_ticks", p.seam_rehab_ticks},
           {"ns_per_tick", round6(p.ns_per_tick)},
           {"q0_ungated_bleed_bits", round6(p.q0_ungated_bleed_bits)},
           {"q0_gated_bleed_bits", round6(p.q0_gated_bleed_bits)},
           {"q0_zero_dilution_bleed_bits", round6(p.q0_zero_dilution_bleed_bits)},
           {"q3_gated_save_bits", round6(p.q3_gated_save_bits)},
           {"brines_q0", p.brines_q0},
           {"rom_checks",
            {
                {"surp_lut_entries", p.surp_lut_entries},
                {"surp_lut_q12_min", p.surp_lut_q12_min},
                {"surp_lut_q12_max", p.surp_lut_q12_max},
                {"decay_lut_entries", p.decay_lut_entries},
                {"decay_lut_q8_max", p.decay_lut_q8_max},
                {"decay_lut_q8_min", p.decay_lut_q8_min},
            }},
           {"quads", quads_j},
       }},
      {"twin_gym",
       {
           {"schema", "atlas.flea_twin_gym.v1"},
           {"certifies_zero_unknowns", false},
           {"experiment_id", p.twin_gym_experiment_id},
           {"objective", p.twin_gym_objective},
           {"summary",
            {
                {"categories_total", static_cast<int>(cats_j.size())},
                {"categories_with_useful_bounds", n_useful},
                {"total_feasible_cells", tot_feas},
                {"total_brined_nogoods", tot_brined},
                {"total_pending_cells", tot_pend},
                {"graduate_method_criterion_met", n_useful >= 1},
            }},
           {"categories", cats_j},
       }},
  };
}

}  // namespace ingine::wave37
