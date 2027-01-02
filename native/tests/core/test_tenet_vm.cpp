// SPDX-License-Identifier: Apache-2.0
// Exhaustive S=0 CPU Certification & Hardening Test for canonical v1.1 atlas_tenet_vm.h + tenet_vm/v1.

#include "ingine/atlas_tenet_vm.h"
#include "ingine/tenet_vm.h"

#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>

namespace {

using Vm20 = atlas_tenet::Vm<20u, 4u>;
using namespace ingine::wave37;

void check_or_die(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

template <typename Fn>
void expect_throws(Fn&& fn, const char* msg) {
  bool threw = false;
  try {
    fn();
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check_or_die(threw, msg);
}

}  // namespace

int main() {
  const auto off = run_tenet_vm_preset({});
  check_or_die(!off.enabled && off.default_off && off.toggle_off_exact_diff == 0.0 &&
                   off.tick_seq == 0 && off.q0_gated_bleed_bits == 0.0 && off.q3_gated_save_bits == 0.0,
               "Tenet defaults to exact bypass");
  for (const auto& quad : off.quads) {
    check_or_die(quad.gain_q8 == 0 && quad.gated_p_q8 == 128, "disabled quad must be neutral");
  }

  // T1: Exact SRAM & ROM checks + Q1.8 ApplyDecayQ8
  static_assert(sizeof(Vm20) == 1000u, "sizeof(Vm<20,4>) must be exactly 1000 bytes");
  static_assert(sizeof(atlas_tenet::Insn) == 8u, "sizeof(Insn) must be exactly 8 bytes");
  for (int i = 0; i < 255; ++i) {
    check_or_die(atlas_tenet::kSurpLutQ12[i] > atlas_tenet::kSurpLutQ12[i + 1], "kSurpLutQ12 strictly decreasing");
  }
  for (int i = 0; i < 63; ++i) {
    check_or_die(atlas_tenet::kDecayLutQ8[i] >= atlas_tenet::kDecayLutQ8[i + 1], "kDecayLutQ8 monotonic");
  }
  check_or_die(atlas_tenet::kSurpLutQ12[0] == 36864 && atlas_tenet::kSurpLutQ12[255] == 12, "kSurpLutQ12 endpoints");
  check_or_die(atlas_tenet::kDecayLutQ8[0] == 256 && atlas_tenet::kDecayLutQ8[63] == 0, "kDecayLutQ8 endpoints");
  check_or_die(atlas_tenet::ApplyDecayQ8(1000u, 0u) == 1000u && atlas_tenet::ApplyDecayQ8(1000u, 64u) == 0u,
               "ApplyDecayQ8 endpoints");

  // T2B: Placement-new over 0xAA vs 0x55 dirty buffers -> diff_bytes == 0 (zero uninit padding)
  {
    alignas(Vm20) unsigned char buf_a[sizeof(Vm20)];
    alignas(Vm20) unsigned char buf_b[sizeof(Vm20)];
    std::memset(buf_a, 0xAA, sizeof(buf_a));
    std::memset(buf_b, 0x55, sizeof(buf_b));
    Vm20* va = new (buf_a) Vm20();
    Vm20* vb = new (buf_b) Vm20();
    check_or_die(std::memcmp(va, vb, sizeof(Vm20)) == 0, "T2B placement-new dirty buffers memcmp == 0");
  }

  // T6: Portable Ctz32 + OOB getter bounds + INT32_MIN-safe SignedDecayShift
  {
    for (std::uint32_t b = 0; b < 32u; ++b) {
      check_or_die(atlas_tenet::Ctz32(1u << b) == b, "Ctz32 single bit exact");
    }
    check_or_die(atlas_tenet::SignedDecayShift(INT32_MIN, 8u) == -(1 << 23), "SignedDecayShift INT32_MIN UB-free");
    Vm20 vm;
    check_or_die(vm.ChannelState(20u, 0u) == atlas_tenet::kStateCrap, "OOB ChannelState -> CRAP");
    check_or_die(vm.ChannelGainQ8(20u, 0u) == 0u, "OOB ChannelGainQ8 -> 0");
    check_or_die(vm.RegretQ12(20u, 0u) == 0, "OOB RegretQ12 -> 0");
    check_or_die(vm.ObsCount(20u, 0u) == 0u && vm.BrineCount(20u, 0u) == 0u, "OOB counters -> 0");
    check_or_die(vm.IsBrinedInQuad(20u, 0u), "OOB IsBrinedInQuad -> true");
  }

  // T3 + T4A/T4B + Preset & JSON verification
  {
    const auto p = run_tenet_vm_preset({"regime_split_rehab", true, 5, 8000, 4000});
    check_or_die(p.sizeof_vm_bytes == 1000 && p.sizeof_insn_bytes == 8, "preset exact sizes");
    check_or_die(p.bytecode_memcmp_zero && p.is2_fsm_guard_verified, "preset T2/T2B memcmp==0 & T3 FSM verified");
    check_or_die(p.audit_invariants_ok && p.invariant_faults == 0u, "preset audit clean");
    check_or_die(p.toggle_off_exact_diff == 0.0, "preset toggle_off_exact_diff == 0.0");
    check_or_die(p.brines_q0 == 3997u, "canonical brines_q0 == 3997");
    check_or_die(p.seam_rehab_ticks == 47, "canonical seam_rehab_ticks == 47");
    check_or_die(p.q0_zero_dilution_bleed_bits == 0.0, "IS-3 exact brined_bleed == 0.000b across 3,997 brined ticks");
    check_or_die(p.q0_gated_bleed_bits < 0.25 && p.q0_gated_bleed_bits < p.q0_ungated_bleed_bits,
                 "GateMixProbQ8 cuts q0 bleed +309.8b -> +0.090b");
    check_or_die(p.q3_gated_save_bits < -390.0, "q3 HS cliff win preserved");

    const nlohmann::json j = emit_tenet_vm_json(p);
    check_or_die(j.at("schema_version") == "tenet_vm/v1", "schema_version exact");
    check_or_die(j.at("certifies_zero_unknowns") == false && j.at("zero_float_rtl") == true, "epistemic flags");
    check_or_die(j.at("twin_gym").at("schema") == "atlas.flea_twin_gym.v1", "twin_gym schema");
    check_or_die(j.at("twin_gym").at("summary").at("total_brined_nogoods").get<int>() >= 1, "twin_gym nogoods");

    // Toggle-OFF preset
    const auto p_off = run_tenet_vm_preset({"regime_split_rehab", false, 5, 8000, 4000});
    check_or_die(!p_off.enabled && p_off.toggle_off_exact_diff == 0.0 && p_off.q0_gated_bleed_bits == 0.0 &&
                     p_off.q0_zero_dilution_bleed_bits == 0.0 && p_off.q3_gated_save_bits == 0.0,
                 "Toggle-OFF preset exact zero");
    for (const auto& q : p_off.quads) {
      check_or_die(q.witness_state == "CRAP" && q.gain_q8 == 0 && q.gated_p_q8 == 128, "Toggle-OFF quad CRAP/0/128");
    }

    // IS-2 fault probe preset: W+/HS fails IS-3_seam_rehab -> MUST be derived as BRINED_INVARIANT_FAIL (not FEASIBLE_PASS!)
    const auto p_fault = run_tenet_vm_preset({"is2_fsm_fault_probe", true, 5, 8000, 4000});
    check_or_die(p_fault.invariant_faults == 3u && !p_fault.audit_invariants_ok, "IS-2 fault probe surfaces 3 faults");
    const nlohmann::json jf = emit_tenet_vm_json(p_fault);
    const auto& fcat = jf.at("twin_gym").at("categories").at(0);
    check_or_die(fcat.at("counts").at("feasible").get<int>() == 2 &&
                     fcat.at("counts").at("brined").get<int>() == 2 &&
                     fcat.at("nogoods").size() == 2u,
                 "IS-2 fault probe derives W+/HS as BRINED_INVARIANT_FAIL (2 feasible, 2 brined)");
    check_or_die(fcat.at("cells").at(2).at("status") == "BRINED_INVARIANT_FAIL",
                 "W+/HS cell status derived strictly from invariants");
    check_or_die(fcat.at("max_feasible_surprise_bits").get<double>() < 2.0,
                 "brined W+/HS (4.2 bits) excluded from max_feasible_surprise_bits");

    // Duplicate Twin-Gym quad rejected fail-closed
    TenetVmPayload dup_p = p;
    dup_p.twin_gym_categories[0].cells.push_back(dup_p.twin_gym_categories[0].cells[0]);
    expect_throws([&]() { (void)emit_tenet_vm_json(dup_p); }, "duplicate Twin-Gym quad throws");

    // Fail-closed invalid inputs
    expect_throws([]() { (void)run_tenet_vm_preset({"bad_scenario", true, 5, 8000, 4000}); }, "invalid scenario throws");
    expect_throws([]() { (void)run_tenet_vm_preset({"regime_split_rehab", true, 0, 8000, 4000}); }, "shift=0 throws");
    expect_throws([]() { (void)run_tenet_vm_preset({"regime_split_rehab", true, 5, 10, 4000}); }, "ticks<100 throws");
  }

  // T5: 10M-tick x 5ch throughput benchmark
  {
    Vm20 vm_perf;
    volatile std::uint32_t sink = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (std::uint32_t i = 0; i < 10000000u; ++i) {
      vm_perf.BeginTick(static_cast<std::uint8_t>(i & 3u));
      sink ^= vm_perf.GateReadQ8(0u, static_cast<std::uint8_t>((i * 37u) & 255u));
      sink ^= vm_perf.GateReadQ8(5u, static_cast<std::uint8_t>((i * 73u) & 255u));
      sink ^= vm_perf.GateReadQ8(9u, static_cast<std::uint8_t>((i * 113u) & 255u));
      sink ^= vm_perf.GateReadQ8(12u, static_cast<std::uint8_t>((i * 191u) & 255u));
      sink ^= vm_perf.GateReadQ8(17u, static_cast<std::uint8_t>((i * 223u) & 255u));
      sink ^= vm_perf.ScoreTick(static_cast<std::uint8_t>((i * 53u) & 255u), static_cast<std::uint8_t>(i & 1u));
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / 10000000.0;
    check_or_die(vm_perf.AuditInvariants(), "10M perf VM audit OK");
    std::printf("PASS: core_tenet_vm (v1.1 canonical sizeof=%zuB, T1..T6 green, brined_bleed=0.000b, 10M_ticks_5ch=%.2f ns/tick, sink=%u)\n",
                sizeof(Vm20), ns, static_cast<unsigned>(sink));
  }
  return 0;
}
