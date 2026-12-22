// SPDX-License-Identifier: Apache-2.0
// Offline C++20 CTest suite for Phase 1 Alpha Stage a1 (separate RMSNorm per loop depth +
// Win-Close gated loop-2) and Stage a2 (Bidirectional Collar Opcodes 0x0..0x4 w/ 0 KV holes +
// 4-slot r=4 BLEND_INIT + M43 Persistent Distant-Copy 5-gram + causal Ville e-process head).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "ingine/phase1_alpha_gate.h"
#include "ingine/phase1_alpha_stage_a1_a2.h"

namespace {

using ingine::phase1::BlendInitRank4Table;
using ingine::phase1::CollarExecutionPlan;
using ingine::phase1::CollarIsaConfig;
using ingine::phase1::CollarOpcode;
using ingine::phase1::Loop2GateConfig;
using ingine::phase1::LoopDepthRmsNormConfig;
using ingine::phase1::LoopDepthRmsNormTable;
using ingine::phase1::M43PersistentDistantCopyVilleHead;
using ingine::phase1::M43Prediction;
using ingine::phase1::M43VilleConfig;

#define REQUIRE(cond)                                                            \
  do {                                                                           \
    if (!(cond)) {                                                               \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

void test_stage_a1_separate_rmsnorm_and_loop2_gate() {
  LoopDepthRmsNormConfig cfg_off;
  cfg_off.enabled = false;
  cfg_off.n_layers = 8;
  cfg_off.max_loop_depths = 2;
  cfg_off.hidden_dim = 16;

  LoopDepthRmsNormConfig cfg_on = cfg_off;
  cfg_on.enabled = true;

  LoopDepthRmsNormTable t_off(cfg_off);
  LoopDepthRmsNormTable t_on(cfg_on);

  std::vector<float> g0(16u, 1.0f), g1(16u, 1.5f), x(16u);
  for (std::size_t i = 0; i < 16u; ++i) {
    g0[i] = 0.8f + 0.02f * static_cast<float>(i);
    g1[i] = 1.4f - 0.03f * static_cast<float>(i);
    x[i] = -0.5f + 0.1f * static_cast<float>(i);
  }
  t_off.set_slot_gamma(2, 0, g0);
  t_off.set_slot_gamma(2, 1, g1);
  t_on.set_slot_gamma(2, 0, g0);
  t_on.set_slot_gamma(2, 1, g1);

  // 1. Pass-1 invariance (depth 0): bit-exact identical between enabled=false and enabled=true
  const auto y_off_d0 = t_off.apply_rmsnorm(2, 0, x);
  const auto y_on_d0 = t_on.apply_rmsnorm(2, 0, x);
  REQUIRE(y_off_d0 == y_on_d0);

  // 2. Toggle-OFF on depth 1: enabled=false ALWAYS uses slot 0 (exact Toggle-OFF 0.0)
  const auto y_off_d1 = t_off.apply_rmsnorm(2, 1, x);
  REQUIRE(y_off_d1 == y_off_d0);

  // 3. Enabled on depth 1: genuinely uses independent slot 1 gamma
  const auto y_on_d1 = t_on.apply_rmsnorm(2, 1, x);
  REQUIRE(y_on_d1 != y_on_d0);

  // 4. Win-Close gated loop-2 early exit
  Loop2GateConfig g_off;
  REQUIRE(!ingine::phase1::evaluate_loop2_gate(g_off, 5.0f, false, 0.0f).run_loop2);

  Loop2GateConfig g_on;
  g_on.enabled = true;
  REQUIRE(!ingine::phase1::evaluate_loop2_gate(g_on, 2.0f, false, 0.0f).run_loop2);
  REQUIRE(ingine::phase1::evaluate_loop2_gate(g_on, 3.8f, false, 0.0f).run_loop2);
  const auto d_wc = ingine::phase1::evaluate_loop2_gate(g_on, 3.8f, true, 0.95f);
  REQUIRE(!d_wc.run_loop2 && d_wc.skipped_by_win_close);
}

void test_stage_a2_collar_isa_blend_init_and_m43_ville() {
  // 1. Collar ISA default OFF -> 0x0 PASS, 0 KV holes
  CollarIsaConfig isa_off;
  const CollarExecutionPlan p0 = ingine::phase1::select_collar_plan(isa_off, 4.5f, false, 1);
  REQUIRE(p0.opcode == CollarOpcode::Pass && p0.kv_write_required && p0.run_ffn && !p0.run_loop2);

  CollarIsaConfig isa_on;
  isa_on.enabled = true;
  const CollarExecutionPlan p_skip = ingine::phase1::select_collar_plan(isa_on, 0.25f, false, 0);
  REQUIRE(p_skip.opcode == CollarOpcode::SkipFfnLeaf && !p_skip.run_ffn && p_skip.kv_write_required);

  const CollarExecutionPlan p_blend = ingine::phase1::select_collar_plan(isa_on, 3.6f, false, 3);
  REQUIRE(p_blend.opcode == CollarOpcode::BlendInit && p_blend.run_loop2 && p_blend.run_blend_init &&
          p_blend.blend_slot == 3 && p_blend.rmsnorm_depth_slot == 1 && p_blend.kv_write_required);

  // 2. 4-slot r=4 BLEND_INIT: Toggle-OFF bit-exact copy, active produces exact residual blend
  BlendInitRank4Table blend;
  blend.init_zeros(8);
  for (int i = 0; i < 8; ++i) {
    blend.u_mats[2][static_cast<std::size_t>(i) * 4u + 0u] = 0.5f;
    blend.v_mats[2][0u * 8u + static_cast<std::size_t>(i)] = 1.0f;
  }
  const std::vector<float> h(8u, 0.25f);
  REQUIRE(blend.apply(h, 2, 1.0f, false) == h);
  const auto h_on = blend.apply(h, 2, 1.0f, true);
  // dot(v, h) = 8 * 0.25 = 2.0; u * 2.0 = 1.0 -> h_out = 0.25 + 1.0 = 1.25
  for (float val : h_on) {
    REQUIRE(std::fabs(val - 1.25f) < 1e-5f);
  }

  // 3. M43 Persistent Distant-Copy 5-gram + causal Ville e-process head
  constexpr std::size_t kVocab = 32u;
  const std::vector<double> base_probs(kVocab, 1.0 / static_cast<double>(kVocab));
  const std::vector<std::int32_t> motif = {3, 7, 11, 15, 19, 23, 27, 4, 8, 12, 16, 20, 24, 28, 5, 9, 13, 17, 21, 25};
  std::vector<std::int32_t> stream = motif;
  for (int i = 0; i < 80; ++i) stream.push_back((i * 7 + 1) % static_cast<int>(kVocab));
  stream.insert(stream.end(), motif.begin(), motif.end());
  for (int i = 0; i < 80; ++i) stream.push_back((i * 11 + 3) % static_cast<int>(kVocab));
  stream.insert(stream.end(), motif.begin(), motif.end());

  M43VilleConfig v_off;
  v_off.enabled = false;
  M43PersistentDistantCopyVilleHead h_off(v_off);

  M43VilleConfig v_on;
  v_on.enabled = true;
  v_on.ngram_order = 5u;
  v_on.min_distant_gap = 64u;
  M43PersistentDistantCopyVilleHead h_on_ville(v_on);

  double base_bits = 0.0, ville_bits = 0.0;
  for (std::int32_t tok : stream) {
    M43Prediction po;
    const auto probs_off = h_off.mix_probabilities(base_probs, &po);
    REQUIRE(probs_off == base_probs && !po.distant_hit);
    h_off.observe_and_update(tok, base_probs);

    M43Prediction pn;
    const auto probs_on = h_on_ville.mix_probabilities(base_probs, &pn);
    base_bits += -std::log2(base_probs[static_cast<std::size_t>(tok)]);
    ville_bits += -std::log2(probs_on[static_cast<std::size_t>(tok)]);
    h_on_ville.observe_and_update(tok, base_probs);
  }
  REQUIRE(h_on_ville.total_hits() >= 25u);
  REQUIRE(h_on_ville.empirical_precision() > 0.90);
  REQUIRE(h_on_ville.copy_expert_weight() > 0.70);
  REQUIRE(ville_bits < base_bits - 40.0);

  // 4. Gate emitter accepts both stage_a1_separate_rmsnorm_loop and stage_a2_bidir_collar_m43_ville
  const std::string sha_ok(64u, 'c');
  ingine::phase1::Phase1AlphaLayerGateInput g_a2;
  g_a2.stage = "a2_top_head";
  g_a2.primitive_id = "stage_a2_bidir_collar_m43_ville";
  g_a2.toggle_off_parity = {false, 0.0, true, sha_ok, sha_ok};
  g_a2.sensor_wall = {"m43_ville_bpb_gain", "gte", 0.16560, 0.05, true, "W10-7 M43+Ville."};
  g_a2.roofline_wall = {"relative_flops_vs_8l", "lte", 1.2259, 1.50, 1.40, 1.2236, 2102668, "sm_70", "Beats 12L."};
  g_a2.provenance = {"67f88a4cb59dd8d0be5bd2ea6176bb5d895b3d0b", sha_ok, std::nullopt};
  REQUIRE(ingine::phase1::emit_phase1_alpha_layer_gate_json(g_a2).at("gate_verdict") == "PASS");
}

}  // namespace

int main() {
  test_stage_a1_separate_rmsnorm_and_loop2_gate();
  test_stage_a2_collar_isa_blend_init_and_m43_ville();
  std::printf("core_phase1_alpha_stage_a1_a2: ALL PASS\n");
  return 0;
}
