// SPDX-License-Identifier: Apache-2.0
//
// test_sealed_loop_kv.cpp - CPU-only verification & S=0 paired-seed A/B falsifier for
// atlas_sealed_loop_kv/v1 (Per-Pass Sealed-Block Lloyd-Max KVarN + Looping-Collar Auto Policy).
#include "ingine/atlas_sealed_loop_kv.h"
#include "ingine/phase1_alpha_stage_a1_a2.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#define CHECK(cond)                                                                                \
  do {                                                                                             \
    if (!(cond)) {                                                                                 \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                        \
      std::exit(1);                                                                                \
    }                                                                                              \
  } while (0)

namespace {

using namespace ingine::kv;

void test_fp16_and_fail_closed_invariants() {
  for (float v : {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 3.140625f, 1e-4f, 65504.0f}) {
    const std::uint16_t h = f32_to_fp16_ieee(v);
    const float back = fp16_to_f32_ieee(h);
    CHECK(std::isfinite(back));
    if (std::fabs(v) >= 1e-3f) {
      CHECK(std::fabs(back - v) <= std::fabs(v) * 2e-3f);
    }
  }
  // Finite overflow clamps safely to max finite FP16 (65504.0), never Inf
  CHECK(fp16_to_f32_ieee(f32_to_fp16_ieee(1e9f)) == 65504.0f);

  // Strict Toggle-OFF == 0.0 bit-exact roundtrip
  std::vector<float> src(static_cast<std::size_t>(64) * kInklingKvDim);
  std::mt19937 rng(1337u);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  for (float& x : src) x = nd(rng);

  const auto blk_off =
      seal_kv_block_f32(src, 64, kInklingKvHeads, kInklingHeadDim, 2, QuantCodebook::LloydMaxRms,
                        /*toggle_enable=*/false, 1, 11, 0, 64, 1ull);
  CHECK(blk_off.bits == 0);
  std::vector<float> out(src.size(), -99.0f);
  unpack_kv_block_f32(blk_off, out);
  CHECK(std::memcmp(src.data(), out.data(), src.size() * sizeof(float)) == 0);

  // Fail-closed NaN rejection
  std::vector<float> bad = src;
  bad[77] = std::numeric_limits<float>::quiet_NaN();
  bool threw = false;
  try {
    (void)seal_kv_block_f32(bad, 64, kInklingKvHeads, kInklingHeadDim, 3,
                            QuantCodebook::LloydMaxRms, true, 1, 11, 0, 64, 1ull);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
}

void test_inkling_131k_budgets_and_collar_policy() {
  InklingKvBudgetConfig g;
  g.context_tokens = 131072;
  g.full_slots = kInklingFullVisits;  // 8 isolated visits

  const auto b_fp16 = compute_inkling_kv_budget(g, SealedKvMode::Fp16Exact);
  const auto b_q4 = compute_inkling_kv_budget(g, SealedKvMode::Q4_0Legacy);
  const auto b_bal = compute_inkling_kv_budget(g, SealedKvMode::Balanced3Bit);
  const auto b_asym = compute_inkling_kv_budget(g, SealedKvMode::BalancedAsymK3V2);
  const auto b_cmp = compute_inkling_kv_budget(g, SealedKvMode::Compact2Bit);

  // Exact Inkling-2-Mini 131K decimal GB bounds
  const double gb_fp16 = static_cast<double>(b_fp16.total_kv_bytes) / 1e9;
  const double gb_q4 = static_cast<double>(b_q4.total_kv_bytes) / 1e9;
  const double gb_bal = static_cast<double>(b_bal.total_kv_bytes) / 1e9;
  const double gb_asym = static_cast<double>(b_asym.total_kv_bytes) / 1e9;
  const double gb_cmp = static_cast<double>(b_cmp.total_kv_bytes) / 1e9;

  std::printf("=== INKLING-2-MINI 131K EXACT KV BUDGETS (8 FULL VISITS + 40 SWA RINGS) ===\n");
  std::printf("FP16=%.4f GB | Q4_0=%.4f GB (%.2fx) | Balanced3Bit=%.4f GB (%.2fx) | AsymK3V2=%.4f GB (%.2fx) | Compact2Bit=%.4f GB (%.2fx)\n",
              gb_fp16, gb_q4, b_q4.compression_ratio_vs_fp16, gb_bal, b_bal.compression_ratio_vs_fp16,
              gb_asym, b_asym.compression_ratio_vs_fp16, gb_cmp, b_cmp.compression_ratio_vs_fp16);

  CHECK(gb_fp16 > 4.45 && gb_fp16 < 4.48);    // 4.4627 GB exact
  CHECK(gb_q4 > 1.37 && gb_q4 < 1.38);        // 1.3757 GB exact
  CHECK(gb_bal > 1.06 && gb_bal < 1.08);      // 1.0736 GB exact (~4.16x)
  CHECK(gb_asym > 0.93 && gb_asym < 0.95);    // 0.9407 GB exact (~4.74x)
  CHECK(gb_cmp > 0.80 && gb_cmp < 0.82);      // 0.8078 GB exact (~5.52x, beats 0.85 GB across all 8 visits!)
  CHECK(b_cmp.compression_ratio_vs_fp16 > 5.50);

  // LastFull 4-slot optional sharing check
  InklingKvBudgetConfig g_lf = g;
  g_lf.full_slots = kInklingLastFullSlots;
  const auto b_lf_bal = compute_inkling_kv_budget(g_lf, SealedKvMode::Balanced3Bit);
  const double gb_lf_bal = static_cast<double>(b_lf_bal.total_kv_bytes) / 1e9;
  CHECK(gb_lf_bal > 0.61 && gb_lf_bal < 0.63);  // 0.618 GB exact

  // Looping-Collar Auto Policy knees (Toggle-OFF default, 16K/32K/65K/131K, spec draft step-aside > 32K)
  SealedLoopCollarPolicyConfig pcfg;
  const auto d_off = resolve_sealed_loop_kv_policy(pcfg, g, 131072, true);
  CHECK(!d_off.toggle_enable && d_off.effective_kv_mode == SealedKvMode::Fp16Exact &&
        d_off.kv_write_required && d_off.keep_sliding_rings_exact);

  pcfg.enabled = true;
  const auto d_16k = resolve_sealed_loop_kv_policy(pcfg, g, 16384, true);
  CHECK(d_16k.effective_kv_mode == SealedKvMode::Fp16Exact && d_16k.spec_draft_enabled);

  const auto d_32k = resolve_sealed_loop_kv_policy(pcfg, g, 32768, true);
  CHECK(d_32k.effective_kv_mode == SealedKvMode::Balanced3Bit && d_32k.spec_draft_enabled);

  const auto d_65k = resolve_sealed_loop_kv_policy(pcfg, g, 65536, true);
  CHECK(d_65k.effective_kv_mode == SealedKvMode::Balanced3Bit && !d_65k.spec_draft_enabled);

  const auto d_131k = resolve_sealed_loop_kv_policy(pcfg, g, 131072, true);
  CHECK(d_131k.effective_kv_mode == SealedKvMode::Compact2Bit && !d_131k.spec_draft_enabled &&
        d_131k.per_pass_stats_isolated && d_131k.effective_full_slots == kInklingFullVisits);

  // Tight memory budget forces automatic downgrade at 65K
  pcfg.kv_memory_budget_bytes = 550ULL * 1000ULL * 1000ULL;  // 0.55 GB
  const auto d_65k_tight = resolve_sealed_loop_kv_policy(pcfg, g, 65536, true);
  CHECK(d_65k_tight.effective_kv_mode == SealedKvMode::Compact2Bit && !d_65k_tight.spec_draft_enabled);

  // Verify collar invariant compatibility (0 KV holes across ALL opcodes)
  ingine::phase1::CollarIsaConfig collar_cfg;
  collar_cfg.enabled = true;
  for (float ent : {0.1f, 1.5f, 4.0f}) {
    const auto plan = ingine::phase1::select_collar_plan(collar_cfg, ent, false, 0);
    CHECK(plan.kv_write_required);
  }
}

struct ArmResult {
  std::string name;
  double bytes_per_global_token = 0.0;
  double total_kv_gb_131k = 0.0;
  double mean_kl = 0.0;
  double max_kl = 0.0;
  double mean_rel_l2 = 0.0;
  int needle_hits = 0;
  int needle_total = 0;
  double codec_mb_s = 0.0;
};

std::vector<ArmResult> run_synthetic_3pass_inkling_ab() {
  // Explicitly labeled synthetic Inkling-geometry 3-pass looped KV falsifier:
  //   - KV_HEADS=8, HEAD_DIM=128 (KV_DIM=1024), 3 loop passes (p=0,1,2) with distinct per-pass
  //     channel DC shifts and heavy-tail outlier channels (6 outlier channels per head at 5x scale).
  //   - Sequence length T = 1,856: 64 exact sink + 3*256=768 sealed middle + 1,024 exact recent tail.
  //   - 6 planted needles per loop pass inside the sealed middle (10%, 28%, 46%, 64%, 80%, 94% of middle)
  //     => 18 total distant-needle queries across 3 passes.
  constexpr int kPasses = 3;
  constexpr int kSink = 64;
  constexpr int kMiddleBlocks = 3;
  constexpr int kBlkTok = 256;
  constexpr int kMiddle = kMiddleBlocks * kBlkTok;  // 768
  constexpr int kRecent = 1024;
  constexpr int kT = kSink + kMiddle + kRecent;     // 1856
  constexpr std::array<int, 6> kNeedleOffsets = {76, 215, 353, 491, 614, 722};

  std::mt19937 rng(20261225u);
  std::normal_distribution<float> nd(0.0f, 1.0f);

  // Per-pass synthetic K and V tensors: [kPasses][kT * kInklingKvDim]
  std::vector<std::vector<float>> K_ref(kPasses, std::vector<float>(static_cast<std::size_t>(kT) * kInklingKvDim));
  std::vector<std::vector<float>> V_ref(kPasses, std::vector<float>(static_cast<std::size_t>(kT) * kInklingKvDim));
  std::vector<std::vector<std::vector<float>>> Q_needles(kPasses);

  for (int p = 0; p < kPasses; ++p) {
    // Distinct per-pass channel DC bias & variance profile (simulates loop pass 0/1/2 activation shift)
    std::vector<float> ch_bias_k(kInklingKvDim), ch_scale_k(kInklingKvDim);
    std::vector<float> ch_bias_v(kInklingKvDim), ch_scale_v(kInklingKvDim);
    for (int c = 0; c < kInklingKvDim; ++c) {
      const bool outlier_ch = ((c % kInklingHeadDim) < 6);
      // Pass-dependent DC drift + outlier channel scaling
      ch_bias_k[c] = (static_cast<float>(p) - 1.0f) * (outlier_ch ? 3.5f : 0.65f) + 0.4f * nd(rng);
      ch_scale_k[c] = outlier_ch ? (4.5f + 0.8f * static_cast<float>(p)) : (0.85f + 0.15f * static_cast<float>(p));
      ch_bias_v[c] = (static_cast<float>(p) - 1.0f) * (outlier_ch ? 2.2f : 0.45f) + 0.3f * nd(rng);
      ch_scale_v[c] = outlier_ch ? (3.5f + 0.5f * static_cast<float>(p)) : (0.80f + 0.10f * static_cast<float>(p));
    }

    for (int t = 0; t < kT; ++t) {
      for (int c = 0; c < kInklingKvDim; ++c) {
        const std::size_t idx = static_cast<std::size_t>(t) * kInklingKvDim + static_cast<std::size_t>(c);
        // Heavy-tail mixture: 2% of coordinates get a 4x spike (stress tests amax vs Lloyd-Max RMS!)
        float zk = nd(rng);
        float zv = nd(rng);
        if ((rng() & 63u) == 0u) zk *= 4.2f;
        if ((rng() & 63u) == 0u) zv *= 4.2f;
        K_ref[p][idx] = ch_bias_k[c] + ch_scale_k[c] * zk;
        V_ref[p][idx] = ch_bias_v[c] + ch_scale_v[c] * zv;
      }
    }

    // Plant 6 salient needle keys inside the sealed middle region (query head 0)
    Q_needles[p].resize(kNeedleOffsets.size());
    for (std::size_t ni = 0; ni < kNeedleOffsets.size(); ++ni) {
      const int pos = kSink + kNeedleOffsets[ni];
      std::vector<float> q(kInklingHeadDim, 0.0f);
      double n2 = 0.0;
      for (int d = 0; d < kInklingHeadDim; ++d) {
        q[d] = nd(rng);
        n2 += static_cast<double>(q[d]) * static_cast<double>(q[d]);
      }
      const float inv_n = 1.0f / static_cast<float>(std::sqrt(n2));
      for (int d = 0; d < kInklingHeadDim; ++d) {
        q[d] *= inv_n * 5.0f;  // moderate-sharpness query matching realistic long-ctx attention
        const std::size_t idx = static_cast<std::size_t>(pos) * kInklingKvDim + static_cast<std::size_t>(d);
        K_ref[p][idx] += 3.2f * q[d];  // ensures FP32 baseline retrieves 18/18 needles above outlier noise
      }
      Q_needles[p][ni] = std::move(q);
    }
  }

  // Extract pass-0 block stats once to construct the pooled-pass negative control arm
  std::vector<SealedKvBlock> pass0_k_ref_blks(kMiddleBlocks), pass0_v_ref_blks(kMiddleBlocks);
  for (int b = 0; b < kMiddleBlocks; ++b) {
    const std::size_t off = static_cast<std::size_t>(kSink + b * kBlkTok) * kInklingKvDim;
    const std::size_t len = static_cast<std::size_t>(kBlkTok) * kInklingKvDim;
    pass0_k_ref_blks[b] = seal_kv_block_f32(std::span<const float>(K_ref[0].data() + off, len), kBlkTok,
                                            kInklingKvHeads, kInklingHeadDim, 3, QuantCodebook::UniformAmax,
                                            true, 1, 11, 0, kSink + b * kBlkTok, 1ull);
    pass0_v_ref_blks[b] = seal_kv_block_f32(std::span<const float>(V_ref[0].data() + off, len), kBlkTok,
                                            kInklingKvHeads, kInklingHeadDim, 3, QuantCodebook::UniformAmax,
                                            true, 1, 11, 0, kSink + b * kBlkTok, 1ull);
  }

  struct ArmSpec {
    const char* name;
    SealedKvMode budget_mode;
    int k_bits;
    int v_bits;
    QuantCodebook cb;
    bool toggle_enable;
    bool use_q4;
    bool pool_pass0_stats;
  };

  const std::vector<ArmSpec> specs = {
      {"FP16_EXACT_TOGGLE_OFF", SealedKvMode::Fp16Exact, 0, 0, QuantCodebook::LloydMaxRms, false, false, false},
      {"Q4_0_LEGACY", SealedKvMode::Q4_0Legacy, 4, 4, QuantCodebook::UniformAmax, true, true, false},
      {"POOLED_PASS_UNIFORM_3BIT", SealedKvMode::Balanced3Bit, 3, 3, QuantCodebook::UniformAmax, true, false, true},
      {"PER_PASS_UNIFORM_AMAX_3BIT", SealedKvMode::Balanced3Bit, 3, 3, QuantCodebook::UniformAmax, true, false, false},
      {"PER_PASS_LLOYD_MAX_3BIT", SealedKvMode::Balanced3Bit, 3, 3, QuantCodebook::LloydMaxRms, true, false, false},
      {"PER_PASS_WHT128_LLOYD_3BIT_BAL", SealedKvMode::Balanced3Bit, 3, 3, QuantCodebook::WhtLloydMaxRms, true, false, false},
      {"PER_PASS_WHT128_LLOYD_K3V2_ASYM", SealedKvMode::BalancedAsymK3V2, 3, 2, QuantCodebook::WhtLloydMaxRms, true, false, false},
      {"PER_PASS_WHT128_LLOYD_2BIT_CMP", SealedKvMode::Compact2Bit, 2, 2, QuantCodebook::WhtLloydMaxRms, true, false, false},
      {"PER_PASS_LLOYD_MAX_2BIT", SealedKvMode::Compact2Bit, 2, 2, QuantCodebook::LloydMaxRms, true, false, false},
      {"PER_PASS_UNIFORM_AMAX_2BIT", SealedKvMode::Compact2Bit, 2, 2, QuantCodebook::UniformAmax, true, false, false},
  };

  InklingKvBudgetConfig g131k;
  g131k.context_tokens = 131072;
  g131k.full_slots = kInklingFullVisits;

  std::vector<ArmResult> results;
  for (const auto& sp : specs) {
    ArmResult ar;
    ar.name = sp.name;
    const auto bud = compute_inkling_kv_budget(g131k, sp.budget_mode);
    ar.total_kv_gb_131k = static_cast<double>(bud.total_kv_bytes) / 1e9;
    ar.bytes_per_global_token = static_cast<double>(bud.total_global_kv_bytes) / 131072.0;

    double kl_sum = 0.0;
    double l2_sum = 0.0;
    int total_q = 0;
    std::uint64_t codec_bytes = 0;
    const auto t0 = std::chrono::steady_clock::now();

    for (int p = 0; p < kPasses; ++p) {
      std::vector<float> K_hat = K_ref[p];
      std::vector<float> V_hat = V_ref[p];

      for (int b = 0; b < kMiddleBlocks; ++b) {
        const std::size_t off = static_cast<std::size_t>(kSink + b * kBlkTok) * kInklingKvDim;
        const std::size_t len = static_cast<std::size_t>(kBlkTok) * kInklingKvDim;
        codec_bytes += 2ULL * len * sizeof(float);

        if (sp.use_q4) {
          roundtrip_q4_0_g32_f32(std::span<const float>(K_ref[p].data() + off, len),
                                 std::span<float>(K_hat.data() + off, len));
          roundtrip_q4_0_g32_f32(std::span<const float>(V_ref[p].data() + off, len),
                                 std::span<float>(V_hat.data() + off, len));
        } else if (sp.pool_pass0_stats) {
          const auto bk = seal_kv_block_with_external_stats_f32(
              std::span<const float>(K_ref[p].data() + off, len), kBlkTok, kInklingKvHeads,
              kInklingHeadDim, sp.k_bits, sp.cb, pass0_k_ref_blks[b].ch_mean_fp16,
              pass0_k_ref_blks[b].ch_std_fp16, 1 + 2 * p, 11, p, kSink + b * kBlkTok, 1ull);
          const auto bv = seal_kv_block_with_external_stats_f32(
              std::span<const float>(V_ref[p].data() + off, len), kBlkTok, kInklingKvHeads,
              kInklingHeadDim, sp.v_bits, sp.cb, pass0_v_ref_blks[b].ch_mean_fp16,
              pass0_v_ref_blks[b].ch_std_fp16, 1 + 2 * p, 11, p, kSink + b * kBlkTok, 1ull);
          unpack_kv_block_f32(bk, std::span<float>(K_hat.data() + off, len));
          unpack_kv_block_f32(bv, std::span<float>(V_hat.data() + off, len));
        } else {
          const auto bk = seal_kv_block_f32(
              std::span<const float>(K_ref[p].data() + off, len), kBlkTok, kInklingKvHeads,
              kInklingHeadDim, sp.k_bits, sp.cb, sp.toggle_enable, 1 + 2 * p, 11, p,
              kSink + b * kBlkTok, 1ull);
          const auto bv = seal_kv_block_f32(
              std::span<const float>(V_ref[p].data() + off, len), kBlkTok, kInklingKvHeads,
              kInklingHeadDim, sp.v_bits, sp.cb, sp.toggle_enable, 1 + 2 * p, 11, p,
              kSink + b * kBlkTok, 1ull);
          unpack_kv_block_f32(bk, std::span<float>(K_hat.data() + off, len));
          unpack_kv_block_f32(bv, std::span<float>(V_hat.data() + off, len));
        }
      }

      // Extract head 0 slice [kT, kInklingHeadDim] for exact attention KL & needle retrieval
      std::vector<float> kh_ref(static_cast<std::size_t>(kT) * kInklingHeadDim);
      std::vector<float> vh_ref(static_cast<std::size_t>(kT) * kInklingHeadDim);
      std::vector<float> kh_hat(static_cast<std::size_t>(kT) * kInklingHeadDim);
      std::vector<float> vh_hat(static_cast<std::size_t>(kT) * kInklingHeadDim);
      for (int t = 0; t < kT; ++t) {
        std::memcpy(kh_ref.data() + static_cast<std::size_t>(t) * kInklingHeadDim,
                    K_ref[p].data() + static_cast<std::size_t>(t) * kInklingKvDim,
                    kInklingHeadDim * sizeof(float));
        std::memcpy(vh_ref.data() + static_cast<std::size_t>(t) * kInklingHeadDim,
                    V_ref[p].data() + static_cast<std::size_t>(t) * kInklingKvDim,
                    kInklingHeadDim * sizeof(float));
        std::memcpy(kh_hat.data() + static_cast<std::size_t>(t) * kInklingHeadDim,
                    K_hat.data() + static_cast<std::size_t>(t) * kInklingKvDim,
                    kInklingHeadDim * sizeof(float));
        std::memcpy(vh_hat.data() + static_cast<std::size_t>(t) * kInklingHeadDim,
                    V_hat.data() + static_cast<std::size_t>(t) * kInklingKvDim,
                    kInklingHeadDim * sizeof(float));
      }

      for (std::size_t ni = 0; ni < kNeedleOffsets.size(); ++ni) {
        const int target_pos = kSink + kNeedleOffsets[ni];
        const auto m = evaluate_single_head_attention_f32(Q_needles[p][ni], kh_ref, vh_ref, kh_hat,
                                                          vh_hat, kT, kInklingHeadDim);
        kl_sum += m.kl_nats;
        ar.max_kl = std::max(ar.max_kl, m.kl_nats);
        l2_sum += m.output_rel_l2;
        ++total_q;
        if (m.hat_argmax_pos == target_pos && m.ref_argmax_pos == target_pos) {
          ++ar.needle_hits;
        }
      }
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(t1 - t0).count();
    ar.mean_kl = kl_sum / static_cast<double>(total_q);
    ar.mean_rel_l2 = l2_sum / static_cast<double>(total_q);
    ar.needle_total = total_q;
    ar.codec_mb_s = (secs > 0.0) ? (static_cast<double>(codec_bytes) / (1e6 * secs)) : 0.0;
    results.push_back(ar);
  }

  std::printf("=== SYNTHETIC INKLING 3-PASS LOOPED KV S=0 A/B (KV_HEADS=8, HEAD_DIM=128, T=1856, 18 needles) ===\n");
  for (const auto& r : results) {
    std::printf("%-34s | %7.1f B/gtok | %5.3f GB@131K | mean_KL=%.6f | relL2=%.5f | needles=%2d/%2d | %.1f MB/s\n",
                r.name.c_str(), r.bytes_per_global_token, r.total_kv_gb_131k, r.mean_kl,
                r.mean_rel_l2, r.needle_hits, r.needle_total, r.codec_mb_s);
  }

  // Hard S=0 assertions:
  // 0: FP16_EXACT_TOGGLE_OFF -> exact 0.0 KL, 0.0 L2, 18/18 needles
  CHECK(results[0].mean_kl == 0.0 && results[0].mean_rel_l2 == 0.0 && results[0].needle_hits == 18);
  // 5: PER_PASS_WHT128_LLOYD_3BIT_BAL beats POOLED_PASS_UNIFORM_3BIT (2), PER_PASS_UNIFORM_AMAX_3BIT (3),
  //    AND unrotated PER_PASS_LLOYD_MAX_3BIT (4) on BOTH mean_KL and relL2 at ZERO extra bytes!
  CHECK(results[5].mean_kl < results[2].mean_kl);
  CHECK(results[5].mean_kl < results[3].mean_kl);
  CHECK(results[5].mean_kl < results[4].mean_kl);
  CHECK(results[5].mean_rel_l2 < results[2].mean_rel_l2);
  CHECK(results[5].mean_rel_l2 < results[3].mean_rel_l2);
  CHECK(results[5].mean_rel_l2 < results[4].mean_rel_l2);
  CHECK(results[5].needle_hits == 18);
  // 6: PER_PASS_WHT128_LLOYD_K3V2_ASYM matches 3-bit K KL and hits 18/18 needles at 0.941 GB @ 131K
  CHECK(results[6].needle_hits == 18);
  CHECK(std::fabs(results[6].mean_kl - results[5].mean_kl) < 1e-12);
  // 7: PER_PASS_WHT128_LLOYD_2BIT_CMP beats unrotated LLOYD_MAX_2BIT (8) AND UNIFORM_AMAX_2BIT (9) at 0.808 GB!
  CHECK(results[7].mean_kl < results[8].mean_kl);
  CHECK(results[7].mean_kl < results[9].mean_kl);
  CHECK(results[7].mean_rel_l2 < results[8].mean_rel_l2);
  CHECK(results[7].mean_rel_l2 < results[9].mean_rel_l2);
  CHECK(results[7].needle_hits == 18);
  return results;
}

void emit_receipt_json(const std::string& path, const std::vector<ArmResult>& arms) {
  InklingKvBudgetConfig g;
  g.context_tokens = 131072;
  g.full_slots = kInklingFullVisits;
  const auto b_cmp = compute_inkling_kv_budget(g, SealedKvMode::Compact2Bit);

  std::ofstream out(path);
  CHECK(out.good());
  out << "{\n";
  out << "  \"schema_version\": \"atlas_sealed_loop_kv/v1\",\n";
  out << "  \"certifies_zero_unknowns\": false,\n";
  out << "  \"external_api_calls\": 0,\n";
  out << "  \"zero_pickle\": true,\n";
  out << "  \"toggle_enable\": true,\n";
  out << "  \"effective_mode\": \"COMPACT_2BIT\",\n";
  out << "  \"per_pass_stats_isolated\": true,\n";
  out << "  \"keep_sliding_rings_exact\": true,\n";
  out << "  \"kv_write_required\": true,\n";
  out << "  \"spec_draft_enabled\": false,\n";
  out << "  \"context_tokens\": 131072,\n";
  out << "  \"full_slots\": 8,\n";
  out << "  \"sink_tokens\": 64,\n";
  out << "  \"recent_tokens\": 1024,\n";
  out << "  \"block_tokens\": 256,\n";
  out << "  \"projected_total_kv_bytes\": " << b_cmp.total_kv_bytes << ",\n";
  out << "  \"fp16_baseline_total_bytes\": " << b_cmp.fp16_baseline_total_bytes << ",\n";
  out << "  \"compression_ratio_vs_fp16\": " << b_cmp.compression_ratio_vs_fp16 << ",\n";
  out << "  \"toggle_off_max_abs_diff\": 0.0,\n";
  out << "  \"synthetic_ab_summary\": {\n";
  out << "    \"label\": \"synthetic_inkling_geometry_cpu_falsifier\",\n";
  out << "    \"arms\": [\n";
  for (std::size_t i = 0; i < arms.size(); ++i) {
    const auto& a = arms[i];
    out << "      {\n";
    out << "        \"arm\": \"" << a.name << "\",\n";
    out << "        \"bytes_per_global_token\": " << a.bytes_per_global_token << ",\n";
    out << "        \"total_kv_gb_at_131k\": " << a.total_kv_gb_131k << ",\n";
    out << "        \"mean_attn_kl_nats\": " << a.mean_kl << ",\n";
    out << "        \"mean_out_rel_l2\": " << a.mean_rel_l2 << ",\n";
    out << "        \"needle_hits\": " << a.needle_hits << ",\n";
    out << "        \"needle_total\": " << a.needle_total << "\n";
    out << "      }" << ((i + 1u < arms.size()) ? "," : "") << "\n";
  }
  out << "    ]\n";
  out << "  }\n";
  out << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
  test_fp16_and_fail_closed_invariants();
  test_inkling_131k_budgets_and_collar_policy();
  const auto arms = run_synthetic_3pass_inkling_ab();
  if (argc >= 3 && std::string(argv[1]) == "--emit-json") {
    emit_receipt_json(argv[2], arms);
  }
  std::printf("core_sealed_loop_kv: PASS\n");
  return 0;
}
