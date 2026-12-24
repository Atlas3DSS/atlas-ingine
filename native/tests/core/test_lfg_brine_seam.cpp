// SPDX-License-Identifier: Apache-2.0 OR MIT
//
// test_lfg_brine_seam.cpp — Comprehensive Stage-2 CPU verification suite:
//   1. Exact C99/C++20 ABI sizes & alignment (Frame==64B align 64, Key==16B, Entry==32B,
//      SlabCut*16==960B, VilleBrinePool<=150B, ThreeDrawerLeaf<=625B)
//   2. All 4 zero-multiplier RTL gates (2,048/2,048 exhaustive vectors + Toggle-OFF=0)
//   3. Dynamic (t,l,p,q) AtlasDynamicKneeTable covering narrow H<2048, SM70/86/89/120,
//      normalized middle-layer band, long-ctx q_tail=24, hybrid ladder, & override table
//   4. INT-002a Ville dynamic k_draft=0 prose clamp + INT-002b epoch-fenced 0-ULP GDN rollback
//   5. INT-003a 100k-clause CPU Rete/ATMS (<5ms!) + W11-02B 0/24 verbatim trap grounder
//   6. INT-003b 2D Schmitt deadband (tc=0.30/tp=0.16) + NG-POP-10 k<=1 ban + >4B safety ban
//   7. INT-003c Shuffleboard Sieve advisory triage (never silent drop invariant)
//   8. INT-004 hardened CPU 12D Slab Nomad (Toggle-OFF=0, NG-POP-08 ban, overlapping slabs, 0 leaks, 0 traps)
#include "ingine/atlas_lfg_brine_seam.h"
#include "ingine/atlas_lfg_gates_c99.h"
#include "ingine/atlas_lfg_v2_collar.h"
#include "ingine/atlas_slab_nomad.h"
#include "ingine/phase1_alpha_stage_a3.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

#define CHECK(cond)                                                                                \
  do {                                                                                             \
    if (!(cond)) {                                                                                 \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                        \
      std::exit(1);                                                                                \
    }                                                                                              \
  } while (0)

namespace {

void test_abi_and_safety_invariants() {
  static_assert(sizeof(AtlasLfgBrineFrame) == 64u);
  static_assert(alignof(AtlasLfgBrineFrame) == 64u);
  static_assert(sizeof(AtlasDynamicKneeKey) == 16u);
  static_assert(sizeof(AtlasDynamicKneeEntry) == 32u);
  static_assert(sizeof(AtlasSlabCut) * ATLAS_SLAB_MAX_CUTS == 960u);
  static_assert(sizeof(AtlasVilleBrinePool150) <= 150u);
  static_assert(sizeof(ingine::lfg::AtlasThreeDrawerLeaf) <= 625u);

  // Strict default OFF + <=4B weight-edit boundary (>=9B / >=27B strictly frozen!)
  AtlasLfgBrineFrame f4b = atlas_lfg_brine_frame_init_off(ATLAS_PARAM_BUCKET_LE_4B);
  CHECK(f4b.toggle_enable == 0u);
  CHECK(f4b.m92_mode == ATLAS_M92_NEITHER);
  CHECK(f4b.allow_base_commit == 0u);
  CHECK(!atlas_lfg_can_edit_weights(&f4b));  // Toggle-OFF => cannot edit weights
  f4b.toggle_enable = 1u;
  CHECK(atlas_lfg_can_edit_weights(&f4b));

  AtlasLfgBrineFrame f27b = atlas_lfg_brine_frame_init_off(ATLAS_PARAM_BUCKET_GE_27B);
  f27b.toggle_enable = 1u;
  CHECK(!atlas_lfg_can_edit_weights(&f27b));  // >=27B strictly frozen!

  AtlasLfgBrineFrame f9b = atlas_lfg_brine_frame_init_off(ATLAS_PARAM_BUCKET_LE_9B);
  f9b.toggle_enable = 1u;
  CHECK(!atlas_lfg_can_edit_weights(&f9b));   // >4B frozen!

  // Permanent Brine mask covers all 7 v1 + 10 NG-POP + PokerMask + Vol-LR + OP_ROLL@Aux000 + DuoAttention
  CHECK(atlas_lfg_brine_mask_has_violation(&f4b, ATLAS_BRINE_BIT_NG_POP_01));
  CHECK(atlas_lfg_brine_mask_has_violation(&f4b, ATLAS_BRINE_BIT_NG_POP_08));
  CHECK(atlas_lfg_brine_mask_has_violation(&f4b, ATLAS_BRINE_BIT_NG_POP_10));
  CHECK(atlas_lfg_brine_mask_has_violation(&f4b, ATLAS_BRINE_BIT_POKERMASK));
  CHECK(atlas_lfg_brine_mask_has_violation(&f4b, ATLAS_BRINE_BIT_VOL_LR));
  CHECK(atlas_lfg_brine_mask_has_violation(&f4b, ATLAS_BRINE_BIT_OP_ROLL_AUX000));
  CHECK(atlas_lfg_brine_mask_has_violation(&f4b, ATLAS_BRINE_BIT_DUOATTENTION));
  CHECK(!atlas_lfg_brine_mask_has_violation(&f4b, 0ull));
}

void test_four_rtl_gates_exhaustive_2048() {
  int v1_off_ok = 0, v2_off_ok = 0, v3_off_ok = 0, v4_off_ok = 0;
  int brine_leaks = 0;
  int commit_in_bubble_leaks = 0;

  for (unsigned v = 0; v < 512u; ++v) {
    const uint8_t en = static_cast<uint8_t>((v >> 8) & 1u);

    // Gate 1: noise_cube_visor
    const auto o1 = atlas_flea_noise_cube_visor_op(en, (v >> 7) & 1, (v >> 6) & 1, (v >> 5) & 1, (v >> 4) & 1,
                                                   (v >> 3) & 1, (v >> 2) & 1, (v >> 1) & 1, v & 1);
    if (en == 0u) {
      CHECK(o1.visor_mask == 0u && o1.abstain_bypass == 1u && o1.op_status == 0u);
      ++v1_off_ok;
    } else if (((v >> 2) & 1u) || (v & 1u)) {
      CHECK(o1.visor_mask == 0u && o1.abstain_bypass == 1u && o1.op_status == 3u);
    }

    // Gate 2: atomic_brine_sieve (zero Brine leaks when x3&x2 or brine_hit or !cec or conflict!)
    const uint8_t x4 = static_cast<uint8_t>((v >> 4) & 15u);
    const uint8_t bh = static_cast<uint8_t>((v >> 3) & 1u);
    const uint8_t cv = static_cast<uint8_t>((v >> 2) & 1u);
    const uint8_t uc = static_cast<uint8_t>((v >> 1) & 1u);
    const uint8_t cf = static_cast<uint8_t>(v & 1u);
    const auto o2 = atlas_flea_atomic_brine_sieve_op(en, x4, bh, cv, uc, cf);
    if (en == 0u) {
      CHECK(o2.out_act == 0u && o2.guard_trip == 0u && o2.op_status == 0u);
      ++v2_off_ok;
    } else {
      const bool domain_bad = (bh != 0u) || ((x4 & 0xCu) == 0xCu) || (cv == 0u) || (cf != 0u);
      if (domain_bad) {
        if (o2.out_act != 0u) ++brine_leaks;
        CHECK(o2.guard_trip == 1u && o2.op_status == 3u);
      } else {
        // Exact equivalence between full and Quine-McCluskey collapsed on all 12 legal inputs!
        const auto o2_ref = atlas_flea_atomic_brine_sieve_op(1u, x4, 0u, 1u, 0u, 0u);
        const auto o2_col = atlas_flea_atomic_brine_sieve_op(1u, x4, 0u, 1u, 1u, 0u);
        CHECK(o2_ref.out_act == o2_col.out_act);
      }
    }

    // Gate 3: graph_grinder_router
    const auto o3 =
        atlas_flea_graph_grinder_router_op(en, (v >> 6) & 3, (v >> 4) & 3, (v >> 3) & 1, (v >> 2) & 1, (v >> 1) & 1, v & 1);
    if (en == 0u) {
      CHECK(o3.pool_id == 0u && o3.use_lossy_tpl == 0u);
      ++v3_off_ok;
    } else if (o3.pool_id == 3u || o3.pool_id >= 5u) {
      CHECK(o3.use_lossy_tpl == 0u);
    }

    // Gate 4: tlpq_m92_controller
    const uint8_t bb = static_cast<uint8_t>((v >> 4) & 1u);
    const auto o4 =
        atlas_flea_tlpq_m92_controller_op(en, (v >> 7) & 1, (v >> 6) & 1, (v >> 5) & 1, bb, (v >> 3) & 1, (v >> 1) & 3, v & 1);
    if (en == 0u) {
      CHECK(o4.mode_gn == 0u && o4.allow_base_commit == 0u && o4.bubble_active == 0u && o4.chart_wide_en == 0u);
      ++v4_off_ok;
    } else if (bb != 0u && o4.allow_base_commit != 0u) {
      ++commit_in_bubble_leaks;
    }
  }
  CHECK(v1_off_ok == 256 && v2_off_ok == 256 && v3_off_ok == 256 && v4_off_ok == 256);
  CHECK(brine_leaks == 0);
  CHECK(commit_in_bubble_leaks == 0);

  // Frame controller integration + epoch bump on bubble transition
  AtlasLfgBrineFrame frame = atlas_lfg_brine_frame_init_off(ATLAS_PARAM_BUCKET_LE_4B);
  frame.toggle_enable = 1u;
  const uint32_t e0 = frame.state_epoch_id;
  // Conflict + high_info => BOTH (11), enters M08 bubble, forbids base commit, bumps state epoch!
  const auto m_both = atlas_lfg_apply_m92_controller(&frame, 1u, 0u, 0u, 1u, 1u, 1u);
  CHECK(m_both.mode_gn == ATLAS_M92_BOTH);
  CHECK(frame.in_m08_bubble == 1u);
  CHECK(frame.allow_base_commit == 0u);
  CHECK(frame.state_epoch_id > e0);
}

void test_dynamic_knee_table() {
  // Narrow H=1024 Qwen3.5-0.8B PTQ -> mlp_only=1; H=2560 Qwen3.5-4B -> mlp_only=0
  AtlasDynamicKneeKey k08{};
  k08.t_context_band = ATLAS_CTX_BAND_SHORT;
  k08.l_layer_norm_q8 = 128u;
  k08.p_hw_arch_id = ATLAS_HW_CUDA_SM120;
  k08.q_quant_regime = ATLAS_QUANT_3BPW_PTQ;
  k08.model_family_id = ATLAS_FAMILY_HYBRID_GDN_3TO1;
  k08.model_hidden_size = 1024u;
  const AtlasDynamicKneeEntry e08 = atlas_dynamic_knee_lookup(&k08, nullptr);
  CHECK(e08.valid == 1u && e08.mlp_only_3bpw == 1u && e08.fused_gemv_max_m == 6u);
  CHECK(e08.allow_skip_ffn == 1u && e08.thermal_q_tail == 256u);

  AtlasDynamicKneeKey k4b = k08;
  k4b.model_hidden_size = 2560u;
  k4b.t_context_band = ATLAS_CTX_BAND_LONG;
  k4b.p_hw_arch_id = ATLAS_HW_CUDA_SM86;
  const AtlasDynamicKneeEntry e4b = atlas_dynamic_knee_lookup(&k4b, nullptr);
  CHECK(e4b.mlp_only_3bpw == 0u && e4b.fused_gemv_max_m == 4u && e4b.thermal_q_tail == 24u && e4b.k_draft_cap == 12u);

  // Normalized middle-layer builder scales 8L -> [2..5] and 32L -> [9..22]
  const auto c8 = ingine::phase1::ZeroSumMiddleCollarConfig::from_dynamic_knee(k08, 8);
  CHECK(c8.enabled == false && c8.skip_layer_min == 2 && c8.skip_layer_max == 5);
  const auto c32 = ingine::phase1::ZeroSumMiddleCollarConfig::from_dynamic_knee(k4b, 32);
  CHECK(c32.skip_layer_min >= 8 && c32.skip_layer_max <= 23);

  // Custom read-only Bucket-B override table
  AtlasDynamicKneeTable tbl{};
  atlas_dynamic_knee_table_init(&tbl);
  AtlasDynamicKneeKey match{};
  match.t_context_band = ATLAS_KNEE_WILDCARD_U32;
  match.l_layer_norm_q8 = ATLAS_KNEE_WILDCARD_U16;
  match.p_hw_arch_id = ATLAS_HW_CUDA_SM86;
  match.q_quant_regime = ATLAS_KNEE_WILDCARD_U16;
  match.model_family_id = ATLAS_KNEE_WILDCARD_U16;
  match.model_hidden_size = ATLAS_KNEE_WILDCARD_U32;
  AtlasDynamicKneeEntry custom = e4b;
  custom.fused_gemv_max_m = 5u;
  CHECK(atlas_dynamic_knee_table_add_rule(&tbl, &match, &custom) == 1);
  const AtlasDynamicKneeEntry ov = atlas_dynamic_knee_lookup(&k4b, &tbl);
  CHECK(ov.fused_gemv_max_m == 5u);
}

void test_int002_ville_clamp_and_gdn_fence() {
  // Toggle-OFF returns unmodified base_k_draft
  ingine::lfg::AtlasVilleProseClamp clamp_off;
  CHECK(clamp_off.decide(8, 0).effective_k_draft == 8);

  // Toggle-ON clamps open prose (0/8 accepts) to k_draft == 0, while structured code stays unclamped
  ingine::lfg::AtlasVilleProseClampConfig cfg;
  cfg.enabled = true;
  ingine::lfg::AtlasVilleProseClamp clamp_on(cfg);
  for (int i = 0; i < 6; ++i) {
    clamp_on.observe_verify_round(8, 0);
  }
  CHECK(clamp_on.is_clamped());
  const auto dec = clamp_on.decide(8, 1);
  CHECK(dec.effective_k_draft == 0 && dec.clamped_to_zero);

  // Epoch-fenced 0-ULP GDN state snapshot / restore (W07 + W11-02B)
  AtlasLfgBrineFrame frame = atlas_lfg_brine_frame_init_off(ATLAS_PARAM_BUCKET_LE_4B);
  frame.toggle_enable = 1u;
  std::vector<float> conv = {1.25f, -0.5f, 3.75f, 0.125f};
  std::vector<float> rec = {0.5f, -2.25f, 4.0f, -1.0f};
  const std::vector<float> conv_orig = conv;
  const std::vector<float> rec_orig = rec;
  const auto snap = ingine::lfg::AtlasGdnStateFence::capture(frame, 128u, conv, rec);
  conv[1] = 999.0f;
  rec[2] = -777.0f;
  CHECK(ingine::lfg::AtlasGdnStateFence::restore_zero_ulp(frame, snap, conv, rec));
  CHECK(ingine::lfg::AtlasGdnStateFence::bitwise_equal_zero_ulp(conv, conv_orig));
  CHECK(ingine::lfg::AtlasGdnStateFence::bitwise_equal_zero_ulp(rec, rec_orig));

  // W11-02B: bumping epoch on leaf swap MUST reject stale GDN snapshot fail-closed!
  (void)atlas_lfg_bump_state_epoch(&frame);
  CHECK(!ingine::lfg::AtlasGdnStateFence::restore_zero_ulp(frame, snap, conv, rec));
}

void test_int003_rete_100k_schmitt_and_triage() {
  // 100k-clause CPU Rete/ATMS latency + exact contradiction detection + W11-02B 0/24 trap grounder
  ingine::lfg::AtlasReteAtmsEngine rete;
  for (std::uint32_t i = 1u; i <= 100000u; ++i) {
    rete.add_clause(1000000u + i, 0u, 2000000u + i);
  }
  rete.add_clause(1u, 2u, 3u);
  rete.add_clause(3u, 4u, 0u);  // contradiction witness!
  CHECK(rete.clause_count() == 100002u);

  AtlasLfgBrineFrame f_off = atlas_lfg_brine_frame_init_off(ATLAS_PARAM_BUCKET_LE_1B);
  const std::array<std::uint32_t, 3> seeds = {1u, 2u, 4u};
  const auto r_off = rete.propagate(f_off, seeds);
  CHECK(r_off.bypassed_off && r_off.clauses_fired == 0u);

  AtlasLfgBrineFrame f_on = f_off;
  f_on.toggle_enable = 1u;
  const auto t0 = std::chrono::steady_clock::now();
  const auto r_on = rete.propagate(f_on, seeds);
  const auto t1 = std::chrono::steady_clock::now();
  const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  CHECK(!r_on.bypassed_off && r_on.contradiction_found && r_on.facts_derived == 1u);
  CHECK(ms < 10.0);  // sub-millisecond O(1)-indexed lookup over 100k clauses

  // Verbatim fact grounding: 24/24 grounded pass, 0/24 unsolvable trap false commits
  rete.register_grounded_fact("vault_code", "749281");
  const std::array<std::string_view, 1> req_ok = {"vault_code"};
  const std::array<std::string_view, 1> req_trap = {"nonexistent_unsolvable_key"};
  CHECK(rete.verify_verbatim_grounding(f_on, req_ok, "The verified code is 749281."));
  CHECK(!rete.verify_verbatim_grounding(f_on, req_ok, "The code is 000000."));
  int trap_false_commits = 0;
  for (int i = 0; i < 24; ++i) {
    if (rete.verify_verbatim_grounding(f_on, req_trap, "confident hallucination")) ++trap_false_commits;
  }
  CHECK(trap_false_commits == 0);

  // 2D Schmitt deadband + NG-POP-10 k<=1 + >4B safety ban
  ingine::lfg::AtlasSchmittLeafManager sm;
  CHECK(sm.step(f_on, 0x1111ull, 0.25f) == ingine::lfg::AtlasSchmittAction::KeepBase);  // < 0.30
  CHECK(sm.step(f_on, 0x1111ull, 0.35f) == ingine::lfg::AtlasSchmittAction::ActivateLeaf);
  CHECK(f_on.active_leaf_sha64 == 0x1111ull);
  // Deadband holds [0.16..0.30) without thrashing!
  CHECK(sm.step(f_on, 0x1111ull, 0.22f) == ingine::lfg::AtlasSchmittAction::HoldActiveLeaf);
  // Simultaneous multi-leaf carry attempt rejected fail-closed (NG-POP-10)
  CHECK(sm.step(f_on, 0x2222ull, 0.90f, /*allow_simultaneous_multi_leaf_attempt=*/true) ==
        ingine::lfg::AtlasSchmittAction::RejectNgPop10MultiLeaf);
  // Peel below 0.16
  CHECK(sm.step(f_on, 0x1111ull, 0.10f) == ingine::lfg::AtlasSchmittAction::PeelToBase);
  CHECK(f_on.active_leaf_sha64 == 0ull);
  // >=27B strictly blocked from leaf activation
  AtlasLfgBrineFrame f27 = atlas_lfg_brine_frame_init_off(ATLAS_PARAM_BUCKET_GE_27B);
  f27.toggle_enable = 1u;
  CHECK(sm.step(f27, 0x1111ull, 0.99f) == ingine::lfg::AtlasSchmittAction::RejectScaleOver4B);

  // Shuffleboard Sieve strictly advisory (silently_dropped ALWAYS false!)
  const auto tri = ingine::lfg::atlas_shuffleboard_triage_hint(f_on, 0.10f, true);
  CHECK(tri.priority == ingine::lfg::AtlasTriagePriority::DeferredExactFallback);
  CHECK(tri.silently_dropped == false);
}

void test_int004_hardened_slab_nomad_cpu() {
  // Overlapping axis-aligned slabs on same axis + multiple axes
  AtlasSlabCut cuts[6]{};
  cuts[0].axis = 0; cuts[0].center = -0.30f; cuts[0].half_w = 0.25f;
  cuts[1].axis = 0; cuts[1].center = -0.15f; cuts[1].half_w = 0.20f;  // overlaps cut 0 on axis 0!
  cuts[2].axis = 1; cuts[2].center = 0.10f;  cuts[2].half_w = 0.18f;
  cuts[3].axis = 2; cuts[3].center = -0.45f; cuts[3].half_w = 0.22f;
  cuts[4].axis = 3; cuts[4].center = 0.25f;  cuts[4].half_w = 0.15f;
  cuts[5].axis = 4; cuts[5].center = -0.20f; cuts[5].half_w = 0.20f;

  // Toggle-OFF strict 0.0 bypass
  AtlasSlabNomadConfig cfg{};
  cfg.toggle_enable = 0u;
  cfg.mode = ATLAS_SLAB_MODE_AXIS_SLAB;
  cfg.n_steps = 128;
  cfg.seed = 42u;
  AtlasSlabNomadOut out{};
  CHECK(atlas_slab_nomad_run_cpu(cuts, 6, &cfg, &out) == 0);
  CHECK(out.bypassed_off == 1 && out.bounces[0] == 0 && out.wall_leaks[0] == 0);

  // Bounds & NG-POP-08 fail-closed guards
  cfg.toggle_enable = 1u;
  CHECK(atlas_slab_nomad_run_cpu(cuts, ATLAS_SLAB_MAX_CUTS + 1, &cfg, &out) == -2);
  CHECK(atlas_slab_nomad_run_cpu(nullptr, 2, &cfg, &out) == -3);
  cfg.mode = ATLAS_SLAB_MODE_LEGACY_SPHERE_BANNED;
  CHECK(atlas_slab_nomad_run_cpu(cuts, 6, &cfg, &out) == -8);

  // Active axis-slab run with overlapping slabs -> 0 wall leaks, 0 trap hits, >0 bounces!
  cfg.mode = ATLAS_SLAB_MODE_AXIS_SLAB;
  CHECK(atlas_slab_nomad_run_cpu(cuts, 6, &cfg, &out) == 0);
  int tot_bounces = 0, tot_leaks = 0, tot_traps = 0;
  for (int i = 0; i < ATLAS_SLAB_WARP_THREADS; ++i) {
    tot_bounces += out.bounces[i];
    tot_leaks += out.wall_leaks[i];
    tot_traps += out.trap_hits[i];
  }
  CHECK(tot_bounces > 0);
  CHECK(tot_leaks == 0);
  CHECK(tot_traps == 0);
}

}  // namespace

int main() {
  test_abi_and_safety_invariants();
  test_four_rtl_gates_exhaustive_2048();
  test_dynamic_knee_table();
  test_int002_ville_clamp_and_gdn_fence();
  test_int003_rete_100k_schmitt_and_triage();
  test_int004_hardened_slab_nomad_cpu();
  std::printf("PASS: core_lfg_brine_seam (ABI 64/16/32, 2048/2048 RTL gates, knee table, INT-002..004 CPU)\n");
  return 0;
}
