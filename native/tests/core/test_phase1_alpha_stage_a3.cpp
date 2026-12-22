// SPDX-License-Identifier: Apache-2.0
// Offline C++20 CTest suite for Phase 1 Alpha Stage a3 (Walking the Dogs Wave-3 survivors):
//   - A3.1: KVarN 3-bit KV + Attn-Sink(8)+Recent(64) + fail-closed DuoAttention 3:1 hybrid ban
//   - A3.2: Involutive orthonormal WHT64 (PTQ ONLY; OFF on QAT/STE)
//   - A3.3: Middle-layer [2..5] locked Zero-Sum Collar ISA (never skips Early 0..1 or Late 6..7)
//   - A3.4: Lossless TelescopingSeedSpreaderSpecCollar (0 mismatches, 0 MB VRAM, 3:1 hybrid {3,5,12} clamp)
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "ingine/phase1_alpha_gate.h"
#include "ingine/phase1_alpha_stage_a3.h"

namespace {

using ingine::phase1::CollarOpcode;
using ingine::phase1::KVarN3BitKvPolicy;
using ingine::phase1::TelescopingSeedSpreaderSpecCollar;
using ingine::phase1::TelescopingSpecCollarConfig;
using ingine::phase1::ZeroSumMiddleCollarConfig;

#define REQUIRE(cond)                                                            \
  do {                                                                           \
    if (!(cond)) {                                                               \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

template <typename Fn>
void require_throws(Fn&& fn, const char* label) {
  try {
    fn();
  } catch (const std::exception&) {
    return;
  }
  std::fprintf(stderr, "FAIL: expected exception for %s\n", label);
  std::exit(1);
}

void test_a3_1_kvarn_and_duoattention_ban() {
  // 1. Fail-closed ban on DuoAttention head pruning for 3:1 Hybrid Linear+Full (G6: 9/9 -> 2/9 collapse)
  KVarN3BitKvPolicy banned;
  banned.enabled = true;
  banned.is_3to1_hybrid_arch = true;
  banned.duoattention_head_pruning = true;
  require_throws([&]() { ingine::phase1::validate_kvarn_kv_policy(banned); }, "duoattention_3to1_ban");

  // 2. KVarN 3-bit KV + Attn-Sink(8) + Recent(64): Toggle-OFF bit-exact, active ~3.5-4.0 bits/elem
  const int seq_len = 512;
  const int head_dim = 64;
  std::vector<float> kv(static_cast<std::size_t>(seq_len) * head_dim);
  std::uint64_t rng = 0xA31A31ULL;
  for (int t = 0; t < seq_len; ++t) {
    for (int c = 0; c < head_dim; ++c) {
      rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
      const float r = (static_cast<float>((rng >> 32) & 2047u) - 1024.0f) / 1024.0f;
      // Deliberate outlier channel c==3 (10x variance) to test per-channel variance normalization
      const float ch_scale = (c == 3) ? 10.0f : 0.5f;
      kv[static_cast<std::size_t>(t) * head_dim + c] = ch_scale * r + (c == 3 ? 2.5f : 0.0f);
    }
  }

  KVarN3BitKvPolicy p_off;
  p_off.enabled = false;
  const auto r_off = ingine::phase1::apply_kvarn_3bit_kv_f32(kv, seq_len, head_dim, p_off);
  REQUIRE(r_off.dequant_kv == kv);
  REQUIRE(r_off.effective_bits_per_elem == 16.0);

  KVarN3BitKvPolicy p_on;
  p_on.enabled = true;
  p_on.is_3to1_hybrid_arch = true;
  p_on.duoattention_head_pruning = false;
  const auto r_on = ingine::phase1::apply_kvarn_3bit_kv_f32(kv, seq_len, head_dim, p_on);
  REQUIRE(r_on.fp16_kept_tokens == 72);   // 8 sink + 64 recent
  REQUIRE(r_on.int3_quant_tokens == 440);
  REQUIRE(r_on.effective_bits_per_elem < 5.5);
  // First 8 sink tokens and last 64 recent tokens MUST be bit-exact FP16 preserved!
  for (int t = 0; t < 8; ++t) {
    for (int c = 0; c < head_dim; ++c) {
      REQUIRE(r_on.dequant_kv[static_cast<std::size_t>(t) * head_dim + c] ==
              kv[static_cast<std::size_t>(t) * head_dim + c]);
    }
  }
  for (int t = seq_len - 64; t < seq_len; ++t) {
    for (int c = 0; c < head_dim; ++c) {
      REQUIRE(r_on.dequant_kv[static_cast<std::size_t>(t) * head_dim + c] ==
              kv[static_cast<std::size_t>(t) * head_dim + c]);
    }
  }
  // Outlier channel c==3 accurately preserved under variance normalization (cosine > 0.96)
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < kv.size(); ++i) {
    dot += static_cast<double>(kv[i]) * static_cast<double>(r_on.dequant_kv[i]);
    na += static_cast<double>(kv[i]) * static_cast<double>(kv[i]);
    nb += static_cast<double>(r_on.dequant_kv[i]) * static_cast<double>(r_on.dequant_kv[i]);
  }
  REQUIRE(dot / (std::sqrt(na * nb) + 1e-18) > 0.96);
}

void test_a3_2_wht64_ptq_only() {
  REQUIRE(ingine::phase1::ptq_wht64_eligible(false) == true);
  REQUIRE(ingine::phase1::ptq_wht64_eligible(true) == false);  // G3: strictly OFF for QAT/STE

  std::vector<float> x(256u);
  for (std::size_t i = 0; i < x.size(); ++i) {
    x[i] = 0.1f * std::sin(static_cast<float>(i) * 1.37f) + ((i % 64u == 0u) ? 8.0f : 0.0f);
  }
  // Toggle-OFF exact identity
  REQUIRE(ingine::phase1::apply_wht64_f32(x, false) == x);

  // Involutive exactness: WHT64(WHT64(x)) == x and energy preserved
  const auto y = ingine::phase1::apply_wht64_f32(x, true);
  const auto z = ingine::phase1::apply_wht64_f32(y, true);
  double max_err = 0.0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    max_err = std::max(max_err, std::fabs(static_cast<double>(x[i]) - static_cast<double>(z[i])));
  }
  REQUIRE(max_err < 1e-5);
  // Hadamard spreads the 5.0 outlier across all 64 channels -> lowers max_abs!
  float max_x = 0.0f, max_y = 0.0f;
  for (std::size_t i = 0; i < 64u; ++i) {
    max_x = std::max(max_x, std::fabs(x[i]));
    max_y = std::max(max_y, std::fabs(y[i]));
  }
  REQUIRE(max_y < max_x * 0.5f);
}

void test_a3_3_middle_layer_zerosum_collar_lock() {
  ZeroSumMiddleCollarConfig cfg_off;
  for (int l = 0; l < 8; ++l) {
    const auto p = ingine::phase1::select_zerosum_middle_collar_plan(cfg_off, l, 0.99f, 7.0f, false, 1);
    REQUIRE(p.opcode == CollarOpcode::Pass && p.kv_write_required && p.run_ffn && !p.run_loop2);
  }

  ZeroSumMiddleCollarConfig cfg_on;
  cfg_on.enabled = true;  // Default middle lock [2..5], Blackwell knee skip_maxp=0.70, imply_ent=5.60
  // Early layers [0, 1] and Late layers [6, 7] MUST NEVER execute 0x1 SKIP_FFN_LEAF even at max_prob=0.99!
  for (int forbidden_l : {0, 1, 6, 7}) {
    const auto p = ingine::phase1::select_zerosum_middle_collar_plan(cfg_on, forbidden_l, 0.99f, 0.2f, false, 0);
    REQUIRE(p.opcode == CollarOpcode::Pass && p.run_ffn && p.kv_write_required);
  }
  // Middle layers [2, 3, 4, 5] CAN execute 0x1 SKIP_FFN_LEAF with 0 KV holes!
  for (int mid_l : {2, 3, 4, 5}) {
    const auto p = ingine::phase1::select_zerosum_middle_collar_plan(cfg_on, mid_l, 0.85f, 0.2f, false, 0);
    REQUIRE(p.opcode == CollarOpcode::SkipFfnLeaf && !p.run_ffn && p.kv_write_required);
  }
  // High-entropy token (>= 5.60) fires 0x4 BLEND_INIT + loop-2 with separate RMSNorm slot 1
  const auto p_imp = ingine::phase1::select_zerosum_middle_collar_plan(cfg_on, 3, 0.20f, 5.8f, false, 2);
  REQUIRE(p_imp.opcode == CollarOpcode::BlendInit && p_imp.run_loop2 && p_imp.rmsnorm_depth_slot == 1 &&
          p_imp.kv_write_required);
}

void test_a3_4_telescoping_spec_collar_lossless_and_hybrid_clamp() {
  // History containing a repeated code motif
  const std::vector<std::int32_t> hist = {
      10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160,
      1,  2,  3,  10, 20, 30, 40};

  // 1. Toggle-OFF -> empty draft (stock 1-tok greedy)
  TelescopingSeedSpreaderSpecCollar off_collar(TelescopingSpecCollarConfig{});
  REQUIRE(off_collar.propose(hist).draft_tokens.empty());

  // 2. Non-hybrid starts at rung 0 -> rung_k = 1
  TelescopingSpecCollarConfig std_cfg;
  std_cfg.enabled = true;
  std_cfg.is_3to1_hybrid_arch = false;
  TelescopingSeedSpreaderSpecCollar std_collar(std_cfg);
  const auto p_std = std_collar.propose(hist);
  REQUIRE(p_std.rung_k == 1 && p_std.matched_order == 4u && p_std.draft_tokens == (std::vector<std::int32_t>{50}));

  // 3. 3:1 Hybrid LLM uses calibrated W3.5-B {5, 8, 12} ladder on match_n >= 3
  TelescopingSpecCollarConfig hyb_cfg;
  hyb_cfg.enabled = true;
  hyb_cfg.is_3to1_hybrid_arch = true;
  TelescopingSeedSpreaderSpecCollar hyb_collar(hyb_cfg);
  const auto p_hyb = hyb_collar.propose(hist);
  REQUIRE(p_hyb.rung_k == 5 && p_hyb.matched_order == 4u);
  REQUIRE(p_hyb.draft_tokens == (std::vector<std::int32_t>{50, 60, 70, 80, 90}));

  // Full acceptance -> commits all 5 drafted + 1 bonus token = 6 tokens, advances rung to 8!
  const std::vector<std::int32_t> target_full = {50, 60, 70, 80, 90, 100};
  const auto v1 = hyb_collar.verify_and_advance(p_hyb, target_full);
  REQUIRE(v1.accepted_count == 5 && v1.committed_tokens == target_full && v1.next_rung_idx == 1);
  REQUIRE(hyb_collar.propose(hist).rung_k == 8);

  // Partial mismatch at index 1 -> exact lossless recovery (commits 50 + target's 999, 0 mismatches!)
  const std::vector<std::int32_t> target_miss = {50, 999, 70, 80, 90, 100};
  const auto v2 = hyb_collar.verify_and_advance(p_hyb, target_miss);
  REQUIRE(v2.accepted_count == 1 && v2.committed_tokens == (std::vector<std::int32_t>{50, 999}));
}

void test_a7_w10_11g_3bpw_ptq_eligibility_guard() {
  // W10-11G verified clean families: Qwen3.5 & Qwen2.5 allowed for calibration-free WHT64+8-gon PTQ
  const auto q35 = ingine::phase1::check_phase1_3bpw_ptq_eligibility("qwen3_5", false);
  REQUIRE(q35.allowed && !q35.requires_qat_or_fleas && q35.empirical_kl_nats > 0.0 && q35.empirical_kl_nats < 0.25);
  ingine::phase1::validate_phase1_3bpw_ptq_eligibility("qwen3_5", false);

  const auto q25 = ingine::phase1::check_phase1_3bpw_ptq_eligibility("qwen2_5", false);
  REQUIRE(q25.allowed && !q25.requires_qat_or_fleas);
  ingine::phase1::validate_phase1_3bpw_ptq_eligibility("qwen2", false);

  // W10-11G Llama-3 PTQ cliff (KL=1.660, PPL 48.8->266.1): FAIL-CLOSED banned without QAT/Fleas!
  const auto ll = ingine::phase1::check_phase1_3bpw_ptq_eligibility("llama", false);
  REQUIRE(!ll.allowed && ll.requires_qat_or_fleas && ll.empirical_kl_nats > 1.5);
  require_throws([]() { ingine::phase1::validate_phase1_3bpw_ptq_eligibility("llama", false); }, "llama_ptq_ban");
  require_throws([]() { ingine::phase1::validate_phase1_3bpw_ptq_eligibility("llama3", false); }, "llama3_ptq_ban");
  require_throws([]() { ingine::phase1::validate_phase1_3bpw_ptq_eligibility("unknown_arch", false); }, "unknown_ptq_ban");

  // QAT/Flea weights (or explicit experimental override) unblock cleanly
  ingine::phase1::validate_phase1_3bpw_ptq_eligibility("llama", /*has_qat_or_flea_weights=*/true);
  ingine::phase1::validate_phase1_3bpw_ptq_eligibility("llama", false, /*allow_experimental_ptq_override=*/true);
}

}  // namespace

int main() {
  test_a3_1_kvarn_and_duoattention_ban();
  test_a3_2_wht64_ptq_only();
  test_a3_3_middle_layer_zerosum_collar_lock();
  test_a3_4_telescoping_spec_collar_lossless_and_hybrid_clamp();
  test_a7_w10_11g_3bpw_ptq_eligibility_guard();
  std::printf("core_phase1_alpha_stage_a3: ALL PASS\n");
  return 0;
}
