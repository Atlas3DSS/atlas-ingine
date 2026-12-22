// SPDX-License-Identifier: Apache-2.0
// Offline C++20 unit tests for Phase 1 Alpha Stage a4 (End-to-End Multi-Layer Decode Composition +
// Wave-3.5-B {5,8,12} hybrid ladder + Wave-3.5-C orthogonal TTT episodic sleep + M43+Ville).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/sha256.h"
#include "ingine/phase1_alpha_gate.h"
#include "ingine/phase1_alpha_stage_a4.h"

namespace {

#define REQUIRE(cond)                                                                  \
  do {                                                                                 \
    if (!(cond)) {                                                                     \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);             \
      std::exit(1);                                                                    \
    }                                                                                  \
  } while (0)

void test_a4_fail_closed_validation() {
  using namespace ingine::phase1;

  // 1. Default config (Toggle-OFF) is always valid.
  StageA4DecodeConfig def;
  validate_stage_a4_config(def);
  REQUIRE(!def.enabled);

  // 2. Arch-tuned full-layer GEMV/Drop-Tank crossover (Stage a4+a5 silicon: SM120=4, SM89/SM86=8).
  REQUIRE(recommended_stage_a4_fused_gemv_max_m(12, 0) == 4);
  REQUIRE(recommended_stage_a4_fused_gemv_max_m(8, 9) == 8);
  REQUIRE(recommended_stage_a4_fused_gemv_max_m(8, 6) == 8);

  // 3. Fail-closed reject: DuoAttention head pruning on 3:1 hybrid (G6).
  {
    StageA4DecodeConfig bad;
    bad.enabled = true;
    bad.is_3to1_hybrid_arch = true;
    bad.kvarn_kv.duoattention_head_pruning = true;
    bool threw = false;
    try {
      validate_stage_a4_config(bad);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    REQUIRE(threw);
  }

  // 4. Fail-closed reject: WHT64 enabled under QAT/STE (G3).
  {
    StageA4DecodeConfig bad;
    bad.enabled = true;
    bad.is_qat_ste = true;
    bad.enable_wht64_ptq = true;
    bool threw = false;
    try {
      validate_stage_a4_config(bad);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    REQUIRE(threw);
  }

  // 5. Fail-closed reject: unlocking early layers [0..1] or late layers [6..7] for 0x1 skip (G4).
  {
    StageA4DecodeConfig bad;
    bad.enabled = true;
    bad.collar_cfg.enabled = true;
    bad.collar_cfg.skip_layer_min = 1;  // Forbidden!
    bool threw = false;
    try {
      validate_stage_a4_config(bad);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    REQUIRE(threw);
  }
  {
    StageA4DecodeConfig bad;
    bad.enabled = true;
    bad.n_layers = 8;
    bad.collar_cfg.enabled = true;
    bad.collar_cfg.skip_layer_max = 6;  // Forbidden (late layer)!
    bool threw = false;
    try {
      validate_stage_a4_config(bad);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    REQUIRE(threw);
  }
}

void test_a4_toggle_off_vs_active_multilayer_plan() {
  using namespace ingine::phase1;

  // Toggle-OFF -> strictly stock 8-layer 0x0 PASS, depth_slot=0, no 3bpw/WHT64, 0 KV holes
  StageA4DecodeConfig off_cfg;
  off_cfg.enabled = false;
  const auto p_off = plan_stage_a4_multilayer_step(off_cfg, 1, 0.99f, 9.0f, false, 2);
  REQUIRE(!p_off.stage_a4_active);
  REQUIRE(p_off.ops.size() == 8u);
  REQUIRE(p_off.kv_holes == 0);
  REQUIRE(p_off.pass1_ffn_executed == 8 && p_off.pass1_ffn_skipped == 0 && p_off.pass2_loop_layers == 0);
  REQUIRE(p_off.effective_ffn_ratio == 1.0);
  for (const auto& op : p_off.ops) {
    REQUIRE(op.opcode == CollarOpcode::Pass && op.rmsnorm_depth_slot == 0 &&
            !op.use_3bpw && !op.use_wht64 && op.kv_write_required && op.run_ffn);
  }

  // Active Stage a4 on easy token (max_prob=0.90) -> middle layers [2..5] skip FFN (0x1),
  // early [0..1] & late [6..7] run FFN, 0 KV holes, effective_ffn_ratio = 4/8 = 0.50x!
  StageA4DecodeConfig on_cfg;
  on_cfg.enabled = true;
  on_cfg.fused_gemv_max_m = 6;  // SM120 Blackwell optimal
  on_cfg.rmsnorm_cfg.enabled = true;
  on_cfg.collar_cfg.enabled = true;
  const auto p_easy = plan_stage_a4_multilayer_step(on_cfg, 6, 0.90f, 0.4f, false, 0);
  REQUIRE(p_easy.stage_a4_active && p_easy.use_fused_gemv);
  REQUIRE(p_easy.kv_holes == 0);
  REQUIRE(p_easy.pass1_ffn_executed == 4 && p_easy.pass1_ffn_skipped == 4 && p_easy.pass2_loop_layers == 0);
  REQUIRE(std::fabs(p_easy.effective_ffn_ratio - 0.5) < 1e-9);
  for (int l : {0, 1, 6, 7}) REQUIRE(p_easy.ops[static_cast<size_t>(l)].run_ffn);
  for (int l : {2, 3, 4, 5}) {
    REQUIRE(!p_easy.ops[static_cast<size_t>(l)].run_ffn);
    REQUIRE(p_easy.ops[static_cast<size_t>(l)].kv_write_required);
  }

  // Active Stage a4 on hard token (entropy=6.5, M=12 Drop-Tank TC) -> Pass-1 + Pass-2 subset {2,4,5}
  // with depth_slot=1 RMSNorm and 0x4 BLEND_INIT on loop-2 entry, 0 KV holes!
  const auto p_hard = plan_stage_a4_multilayer_step(on_cfg, 12, 0.25f, 6.5f, false, 2);
  REQUIRE(!p_hard.use_fused_gemv);  // M=12 > fused_gemv_max_m=6 -> Drop-Tank TC!
  REQUIRE(p_hard.kv_holes == 0);
  REQUIRE(p_hard.pass1_ffn_executed == 8 && p_hard.pass2_loop_layers == 3);
  REQUIRE(p_hard.ops.size() == 11u);
  REQUIRE(p_hard.ops[8].pass_idx == 1 && p_hard.ops[8].layer_idx == 2 &&
          p_hard.ops[8].rmsnorm_depth_slot == 1 && p_hard.ops[8].run_blend_init && p_hard.ops[8].blend_slot == 2);
  REQUIRE(p_hard.ops[9].layer_idx == 4 && !p_hard.ops[9].run_blend_init && p_hard.ops[9].rmsnorm_depth_slot == 1);
  REQUIRE(p_hard.ops[10].layer_idx == 5 && p_hard.ops[10].rmsnorm_depth_slot == 1);
}

void test_a4_session_w35_hybrid_and_episodic_sleep() {
  using namespace ingine::phase1;

  StageA4DecodeConfig cfg;
  cfg.enabled = true;
  cfg.is_3to1_hybrid_arch = true;
  cfg.collar_cfg.enabled = true;
  cfg.spec_cfg.enabled = true;
  cfg.m43_ville_cfg.enabled = true;
  cfg.m43_ville_cfg.min_distant_gap = 8u;
  cfg.enable_online_ttt_episodic = true;
  cfg.ttt_sleep_boundary_bytes = 32u;  // Small boundary for deterministic unit check
  cfg.ttt_bytes_per_token_est = 4u;

  StageA4DecodeSession sess(cfg);
  const std::vector<std::int32_t> prompt = {
      10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120,
      1,  2,  3,  4,  5,  6,  10, 20, 30, 40};
  sess.seed_prompt(prompt);

  // W3.5-B: 3:1 hybrid immediately proposes rung 5 ({5, 8, 12}) on 4-gram match!
  const auto prop = sess.propose_spec_burst();
  REQUIRE(prop.rung_k == 5 && prop.draft_tokens == (std::vector<std::int32_t>{50, 60, 70, 80, 90}));
  const auto plan = sess.plan_burst_forward(prop, 0.85f, 0.5f, false, 0);
  REQUIRE(plan.batch_tokens == 6 && plan.kv_holes == 0);

  const std::vector<std::int32_t> target_greedy = {50, 60, 70, 80, 90, 100};
  const std::vector<double> base_probs(128, 1.0 / 128.0);
  const auto out = sess.commit_burst(prop, plan, target_greedy, base_probs);
  REQUIRE(out.accepted_count == 5 && out.committed_tokens == target_greedy);
  REQUIRE(sess.summary().tokens_committed == 6u);
  REQUIRE(sess.summary().kv_holes_total == 0u);
  REQUIRE(sess.summary().ttt_bytes_processed == 24u);
  REQUIRE(sess.summary().ttt_sleep_consolidations == 0u);

  // Commit 3 more tokens -> crosses 32 B episodic sleep boundary -> triggers consolidation cleanly!
  TelescopingDraftProposal p2;
  p2.draft_tokens = {110, 120};
  const auto pl2 = sess.plan_burst_forward(p2, 0.85f, 0.5f, false, 0);
  sess.commit_burst(p2, pl2, std::vector<std::int32_t>{110, 120, 1}, base_probs);
  REQUIRE(sess.summary().ttt_bytes_processed == 36u);
  REQUIRE(sess.summary().ttt_sleep_consolidations == 1u);

  // Emit canonical Stage a4 gate JSON and verify PASS verdict
  const std::string sha = ingine::sha256_hex(ingine::sha256_bytes("a4_ok", 5));
  Phase1AlphaLayerGateInput gi;
  gi.stage = "a4_e2e_multilayer_decode";
  gi.primitive_id = "a4_multilayer_decode_poc";
  gi.toggle_off_parity = {false, 0.0, true, sha, sha};
  gi.sensor_wall = {"e2e_8layer_rel_l2", "lte", 0.0004, 0.002, true, "8L real .w2.xz parity + 0/32 spec miss"};
  gi.roofline_wall = {"e2e_8layer_speedup", "gte", 1.85, 1.0, 1.2, 1.85, 1002700800LL, "sm_120", "8L cold-HBM"};
  gi.provenance = {"2b1b03d0e7f3", sha, std::nullopt};
  const auto j = emit_phase1_alpha_layer_gate_json(gi);
  REQUIRE(j.at("gate_verdict") == "PASS");
}

}  // namespace

int main() {
  test_a4_fail_closed_validation();
  test_a4_toggle_off_vs_active_multilayer_plan();
  test_a4_session_w35_hybrid_and_episodic_sleep();
  std::printf("core_phase1_alpha_stage_a4: ALL PASS\n");
  return 0;
}
