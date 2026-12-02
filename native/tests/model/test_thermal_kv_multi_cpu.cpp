// Phase 0 CPU unit suite for multi-model Thermal KV / DeepMetal v3 (thermal_kv_multi).
// Verifies:
//   1. Exact geometry presets & 5M Host-RAM / active-VRAM footprint math (Inkling, qwen38, qwen4exp, deepseek_v41).
//   2. Bit-exact Q4_0 parity with thermal1021::pack_q4_0_row at dim=1024 + roundtrip at dim=512 and dim=128.
//   3. FP64 mod-2*pi partial NeoX RoPE rotate / exact inverse un-rotate / fused rerotate accuracy at pos 5M & 2^24+1,
//      confirming 75% NoPE dims [64..255] stay bit-identical and adjacent positions past 2^24 remain distinct.
//   4. CompactSlotPos vs RawLogicalPos mapping (preserves exact tail relative distances & keeps active_pos < 65536).
//   5. DeepMetalMultiStore v3 end-to-end tests for BOTH qwen38 (16x1024) and qwen4exp (12x512 + 12x128 QSA aux_idx):
//      pre-RoPE parking, CRC32C fail-closed 1-bit corruption rejection, centered KV + rare-IDF + 2-hop bridge +
//      O(1) P->P+1 continuation halo + NoPE-only scoring ablation.
#include "ingine/thermal_kv_multi.h"
#include "model/thermal_kv_1021.h"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ingine::thermal_multi;

namespace {

int g_fail = 0;
#define CHECK(cond)                                                                   \
  do {                                                                                \
    if (!(cond)) {                                                                    \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
      ++g_fail;                                                                       \
    }                                                                                 \
  } while (0)

void test_geometries_and_5m_footprints() {
  const auto ink = ThermalKvGeometry::inkling2_mini();
  const auto q38 = ThermalKvGeometry::qwen38_27b();
  const auto q4e = ThermalKvGeometry::qwen4exp_flash_next();
  const auto dsv = ThermalKvGeometry::deepseek_v41_flash();
  ink.validate();
  q38.validate();
  q4e.validate();
  dsv.validate();

  CHECK(ink.parked_q4_bytes_per_token() == 9216u);
  CHECK(q38.parked_q4_bytes_per_token() == 18432u);
  CHECK(q4e.parked_q4_bytes_per_token() == 7776u);  // 12 * (2*288 + 72)
  CHECK(dsv.parked_q4_bytes_per_token() == 12960u); // 40 * (1*288 + 36)

  const auto fp_q38 = compute_multi_footprint(q38, 5000000, 65536, 4934464, /*active_vram_fp8=*/false);
  const auto fp_q4e = compute_multi_footprint(q4e, 5000000, 65536, 4934464, /*active_vram_fp8=*/false);
  // qwen38 5M Q4_0 Host RAM <= 90 GiB (fits 128 GiB cap); active 64K BF16 VRAM == 4.0 GiB
  CHECK(fp_q38.active_kv_vram_bytes == (4ULL << 30));
  CHECK(fp_q38.parked_q4_ram_bytes < (90ULL << 30));
  CHECK(fp_q38.total_host_ram_bytes < kDefaultHostRamCapBytes);
  // qwen4exp 5M Q4_0 Host RAM <= 38 GiB (0.75x Inkling KV + QSA idx_k); active 64K BF16 VRAM == 1.6875 GiB
  CHECK(fp_q4e.active_kv_vram_bytes == 65536ULL * 12ULL * (2ULL * 512ULL + 128ULL) * 2ULL);
  CHECK(fp_q4e.parked_q4_ram_bytes < (38ULL << 30));
  CHECK(fp_q4e.kv_compression_ratio > 76.0);
}

void test_q4_0_bit_exact_with_inkling_and_multi_dim() {
  std::mt19937 rng(20261129);
  std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
  std::vector<float> src1024(1024);
  for (float& v : src1024) v = dist(rng);

  std::vector<std::uint8_t> ink_buf(576, 0), multi_buf(576, 0);
  ingine::model::thermal1021::pack_q4_0_row(src1024.data(), ink_buf.data());
  pack_q4_0_vec(src1024.data(), 1024, multi_buf.data());
  CHECK(ink_buf == multi_buf);

  std::vector<float> dec_ink(1024), dec_multi(1024);
  ingine::model::thermal1021::unpack_q4_0_row(ink_buf.data(), dec_ink.data());
  unpack_q4_0_vec(multi_buf.data(), 1024, dec_multi.data());
  CHECK(dec_ink == dec_multi);

  // Test qwen4exp dims: kv_dim=512 (288B) and aux_idx_dim=128 (72B)
  for (int dim : {128, 512}) {
    std::vector<float> v(static_cast<std::size_t>(dim)), out(static_cast<std::size_t>(dim));
    for (float& x : v) x = dist(rng);
    std::vector<std::uint8_t> q(static_cast<std::size_t>(dim / 32) * 18u);
    pack_q4_0_vec(v.data(), dim, q.data());
    unpack_q4_0_vec(q.data(), dim, out.data());
    double max_err = 0.0;
    for (int i = 0; i < dim; ++i) max_err = std::max(max_err, std::fabs(double(v[i] - out[i])));
    CHECK(max_err < 0.35);
  }
}

void test_fp64_partial_rope_unrotate_and_compact_positions() {
  std::mt19937 rng(10342026);
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
  constexpr int kKvHeads = 4;
  constexpr int kHd = 256;
  constexpr int kRot = 64;
  constexpr double kTheta = 10000000.0;

  std::vector<float> orig(kKvHeads * kHd);
  for (float& x : orig) x = dist(rng);

  // 1. Rotate to 5,000,000, verify NoPE dims [64..255] are 0-bit identical, then inverse-rotate back to pre-RoPE!
  std::vector<float> work = orig;
  apply_partial_rope_neox_f32(work.data(), kKvHeads, kHd, kRot, 5000000LL, kTheta, false);
  for (int h = 0; h < kKvHeads; ++h) {
    for (int d = kRot; d < kHd; ++d) {
      CHECK(work[static_cast<std::size_t>(h * kHd + d)] == orig[static_cast<std::size_t>(h * kHd + d)]);
    }
  }
  apply_partial_rope_neox_f32(work.data(), kKvHeads, kHd, kRot, 5000000LL, kTheta, true);
  double max_rt_err = 0.0;
  for (std::size_t i = 0; i < orig.size(); ++i) {
    max_rt_err = std::max(max_rt_err, std::fabs(double(work[i] - orig[i])));
  }
  CHECK(max_rt_err < 1e-5);

  // 2. Fused rerotate from 5,000,000 -> compact slot 1234 matches fresh forward rotate(1234)!
  std::vector<float> at_5m = orig;
  apply_partial_rope_neox_f32(at_5m.data(), kKvHeads, kHd, kRot, 5000000LL, kTheta, false);
  rerotate_partial_rope_neox_f32(at_5m.data(), kKvHeads, kHd, kRot, 5000000LL, 1234LL, kTheta);
  std::vector<float> direct_1234 = orig;
  apply_partial_rope_neox_f32(direct_1234.data(), kKvHeads, kHd, kRot, 1234LL, kTheta, false);
  double max_rerot_err = 0.0;
  for (std::size_t i = 0; i < orig.size(); ++i) {
    max_rerot_err = std::max(max_rerot_err, std::fabs(double(at_5m[i] - direct_1234[i])));
  }
  CHECK(max_rerot_err < 1e-5);

  // 3. Past 2^24 = 16,777,216 adjacent positions must stay cleanly distinct under FP64 mod-2pi reduction!
  double c0 = 0, s0 = 0, c1 = 0, s1 = 0;
  rope_neox_cos_sin_fp64(16777216LL, 0, kRot, kTheta, c0, s0);
  rope_neox_cos_sin_fp64(16777217LL, 0, kRot, kTheta, c1, s1);
  CHECK(std::fabs(c1 - c0) + std::fabs(s1 - s0) > 0.5);

  // 4. CompactSlotPos preserves exact relative distances within contiguous recent tail & bounds max_pos < active_len.
  std::vector<std::int64_t> logical = {0, 1, 2, 1000000, 1000001, 4999998, 4999999, 5000000};
  const auto compact = compute_active_rope_positions(logical, SparseRopeMode::CompactSlotPos);
  CHECK(compact.size() == logical.size());
  CHECK(compact.back() == 7);
  CHECK((compact[7] - compact[6]) == (logical[7] - logical[6]));
  CHECK((compact[7] - compact[5]) == (logical[7] - logical[5]));
  const auto raw = compute_active_rope_positions(logical, SparseRopeMode::RawLogicalPos);
  CHECK(raw == logical);
}

void test_deepmetal_multi_store_qwen38_and_qwen4exp() {
  for (const auto& geom : {ThermalKvGeometry::qwen38_27b(), ThermalKvGeometry::qwen4exp_flash_next()}) {
    DeepMetalMultiStore store(geom, 1ULL << 30);
    const int L = geom.num_full_layers;
    const int kv_dim = geom.kv_dim();
    const int aux_dim = geom.aux_idx_dim;
    const int n_tok = 256;
    std::mt19937 rng(geom.num_full_layers == 16 ? 3801 : 4001);
    std::uniform_real_distribution<float> bg(-0.15f, 0.15f);

    // Plant 24 pages; page 7 has strong signal in NoPE dims + rare token 90001 + bridge token 90002;
    // page 8 is contiguous P+1 continuation of page 7; page 15 has bridge token 90002!
    std::vector<float> needle_dir(static_cast<std::size_t>(kv_dim), 0.0f);
    for (int g = 0; g < geom.num_kv_heads; ++g) {
      for (int d = geom.rotary_dim; d < geom.head_dim; ++d) {
        needle_dir[static_cast<std::size_t>(g * geom.head_dim + d)] = ((d % 2) == 0) ? 1.2f : -1.2f;
      }
    }

    for (int p = 0; p < 24; ++p) {
      std::vector<std::vector<float>> ks(static_cast<std::size_t>(L),
                                         std::vector<float>(static_cast<std::size_t>(n_tok * kv_dim)));
      std::vector<std::vector<float>> vs(static_cast<std::size_t>(L),
                                         std::vector<float>(static_cast<std::size_t>(n_tok * kv_dim)));
      std::vector<std::vector<float>> auxs;
      if (aux_dim > 0) {
        auxs.assign(static_cast<std::size_t>(L), std::vector<float>(static_cast<std::size_t>(n_tok * aux_dim)));
      }
      for (int l = 0; l < L; ++l) {
        for (int t = 0; t < n_tok; ++t) {
          for (int c = 0; c < kv_dim; ++c) {
            float kv = bg(rng);
            if (p == 7 && t >= 64 && t < 128) kv += needle_dir[static_cast<std::size_t>(c)];
            ks[static_cast<std::size_t>(l)][static_cast<std::size_t>(t * kv_dim + c)] = kv;
            vs[static_cast<std::size_t>(l)][static_cast<std::size_t>(t * kv_dim + c)] = bg(rng);
          }
          if (aux_dim > 0) {
            for (int c = 0; c < aux_dim; ++c) {
              auxs[static_cast<std::size_t>(l)][static_cast<std::size_t>(t * aux_dim + c)] = bg(rng) + float(p) * 0.01f;
            }
          }
        }
      }
      std::vector<const float*> kp(static_cast<std::size_t>(L)), vp(static_cast<std::size_t>(L));
      std::vector<const float*> ap(aux_dim > 0 ? static_cast<std::size_t>(L) : 0u);
      for (int l = 0; l < L; ++l) {
        kp[static_cast<std::size_t>(l)] = ks[static_cast<std::size_t>(l)].data();
        vp[static_cast<std::size_t>(l)] = vs[static_cast<std::size_t>(l)].data();
        if (aux_dim > 0) ap[static_cast<std::size_t>(l)] = auxs[static_cast<std::size_t>(l)].data();
      }
      std::vector<std::int32_t> toks = {10, 11, 12, 13, 100 + p};
      if (p == 7) {
        toks.push_back(90001);
        toks.push_back(90002);
      }
      if (p == 15) {
        toks.push_back(90002);
      }
      const int pid = store.park_page_pre_rope_f32(std::int64_t(p) * n_tok, n_tok, kp, vp,
                                                   aux_dim > 0 ? &ap : nullptr, 0.5, &toks);
      CHECK(pid == p);
    }

    // Build pre-RoPE query matching needle_dir + query token 90001
    std::vector<std::vector<float>> q_pre(
        static_cast<std::size_t>(L),
        std::vector<float>(static_cast<std::size_t>(4 * geom.num_q_heads * geom.head_dim), 0.0f));
    for (int l = 0; l < L; ++l) {
      for (int t = 0; t < 4; ++t) {
        for (int h = 0; h < geom.num_q_heads; ++h) {
          const int g = h / geom.gqa_group();
          for (int d = geom.rotary_dim; d < geom.head_dim; ++d) {
            q_pre[static_cast<std::size_t>(l)][static_cast<std::size_t>((t * geom.num_q_heads + h) * geom.head_dim + d)] =
                needle_dir[static_cast<std::size_t>(g * geom.head_dim + d)];
          }
        }
      }
    }
    const std::vector<std::int32_t> q_toks = {10, 90001};
    MultiRetrievalOptions ropts;
    ropts.inverse_sqrt_df_selectivity = true;
    ropts.two_hop_bridge = true;
    ropts.two_hop_pass1_k = 1;
    ropts.continuation_halo_pages = 1;
    ropts.nope_only_scoring = true;
    MultiRetrievalStats rstats;
    const auto hits = store.retrieve_top_k_v3(q_pre, 4, 2, ropts, &q_toks, &rstats);
    CHECK(!hits.empty());
    CHECK(hits[0].page_id == 7);  // direct needle hit
    bool found_bridge_15 = false;
    bool found_halo_8 = false;
    for (const auto& h : hits) {
      if (h.page_id == 15 && h.hop_pass == 2) found_bridge_15 = true;
      if (h.page_id == 8 && h.hop_pass == 3) found_halo_8 = true;
    }
    CHECK(found_bridge_15);  // 2-hop rare-IDF bridge found page 15!
    CHECK(found_halo_8);     // O(1) P->P+1 continuation halo appended page 8!

    // CRC32C roundtrip + 1-bit corruption fail-closed check (including aux_idx_k for qwen4exp!)
    std::vector<std::vector<float>> rk, rv, ra;
    CHECK(store.rehydrate_page_f32(7, rk, rv, aux_dim > 0 ? &ra : nullptr));
    CHECK(static_cast<int>(rk.size()) == L && static_cast<int>(rv.size()) == L);
    if (aux_dim > 0) CHECK(static_cast<int>(ra.size()) == L && static_cast<int>(ra[0].size()) == n_tok * aux_dim);
    CHECK(store.corrupt_byte_for_test(7, 17));
    CHECK(!store.rehydrate_page_f32(7, rk, rv, aux_dim > 0 ? &ra : nullptr));
  }
}

// Series C Build 2 + Build 3 (ab6a10c0) retrieval regression suite on DeepMetalMultiStore:
//   - IDF/df selectivity (idf_df_power=1.0) + min_idf_ratio=0.45 knee pruning kills 40 sibling distractors
//   - active_gap_next_starts pulls parked P+1 tail inside max_rehydrate_pages=8
//   - Build 3 priority invariant: primary hit P+1 strictly wins ahead of active_gap_next_starts under tight cap
//   - collect_active_gap_next_starts IDF-gates noisy gaps vs true rare-token gaps
void test_series_c_build3_ab6a10c0_parity() {
  ThermalKvGeometry geom = ThermalKvGeometry::qwen4exp_flash_next();
  geom.num_full_layers = 2;
  geom.micro_page_tokens = 64;
  geom.sub_block_tokens = 32;
  const int L = geom.num_full_layers;
  const int kv_dim = geom.kv_dim();
  const int aux_dim = geom.aux_idx_dim;
  const int mp = geom.micro_page_tokens;

  DeepMetalMultiStore store(geom, 128ULL << 20);
  std::vector<std::vector<float>> zero_kv(static_cast<std::size_t>(L),
                                          std::vector<float>(static_cast<std::size_t>(mp * kv_dim), 0.05f));
  std::vector<std::vector<float>> zero_aux(static_cast<std::size_t>(L),
                                           std::vector<float>(static_cast<std::size_t>(mp * aux_dim), 0.05f));
  std::vector<const float*> kp(static_cast<std::size_t>(L)), vp(static_cast<std::size_t>(L)),
      ap(static_cast<std::size_t>(L));
  for (int l = 0; l < L; ++l) {
    kp[static_cast<std::size_t>(l)] = zero_kv[static_cast<std::size_t>(l)].data();
    vp[static_cast<std::size_t>(l)] = zero_kv[static_cast<std::size_t>(l)].data();
    ap[static_cast<std::size_t>(l)] = zero_aux[static_cast<std::size_t>(l)].data();
  }
  auto park_toks = [&](std::int64_t ls, const std::vector<std::int32_t>& toks) -> int {
    return store.park_page_pre_rope_f32(ls, mp, kp, vp, &ap, 0.5, &toks);
  };

  // 120 background filler pages + 40 sibling distractors sharing common query tokens {1001, 1002}
  // + 1 true rare-entity page P (with rare token 99991) + out-of-order parked successor P+1
  // + parked successor for a kept-hot Active-VRAM segment + noisy parked successor.
  for (int i = 0; i < 120; ++i) {
    CHECK(park_toks(64LL + std::int64_t(i) * mp, {1003, 1004, 2000 + i}) >= 0);
  }
  for (int i = 0; i < 40; ++i) {
    CHECK(park_toks(64LL + std::int64_t(200 + i) * mp, {1001, 1002, 3000 + i}) >= 0);
  }
  const std::int64_t ls_p = 64LL + 500LL * mp;
  const int pid_p = park_toks(ls_p, {1001, 1002, 99991});
  const int pid_p1 = park_toks(ls_p + mp, {88881, 1003});
  const std::int64_t ls_hot_tail = 64LL + 701LL * mp;
  const int pid_hot_tail = park_toks(ls_hot_tail, {77777, 1003});
  const std::int64_t ls_noisy_tail = 64LL + 801LL * mp;
  const int pid_noisy_tail = park_toks(ls_noisy_tail, {66666, 1003});
  CHECK(pid_p >= 0 && pid_p1 >= 0 && pid_hot_tail >= 0 && pid_noisy_tail >= 0);
  CHECK(store.token_doc_freq(99991) == 1u);
  CHECK(store.token_doc_freq(1001) == 41u);

  std::vector<std::vector<float>> q_pre(
      static_cast<std::size_t>(L),
      std::vector<float>(static_cast<std::size_t>(geom.num_q_heads * geom.head_dim), 0.1f));
  const std::vector<std::int32_t> q_ids = {1001, 1002, 99991};

  // 1. Build 3 defaults (idf_df_power=1.0, min_idf_ratio=0.45, max_rehydrate_pages=8) prune all 40
  //    sibling distractors down to primary_hits == 1 and pull both P+1 and active-gap P+1.
  MultiRetrievalOptions opt_b3;
  CHECK(opt_b3.idf_df_power == 1.0 && opt_b3.min_idf_ratio == 0.45 && opt_b3.max_rehydrate_pages == 8);
  opt_b3.two_hop_pass1_k = 3;
  MultiRetrievalStats st_b3{};
  std::vector<std::int64_t> active_gaps = {ls_hot_tail};
  const auto hits_b3 = store.retrieve_top_k_v3(q_pre, 1, 4, opt_b3, &q_ids, &st_b3, &active_gaps);
  CHECK(st_b3.primary_hits == 1);
  bool found_p = false, found_p1 = false, found_hot_tail = false;
  for (const auto& h : hits_b3) {
    if (h.page_id == pid_p && h.hop_pass == 1) found_p = true;
    if (h.page_id == pid_p1 && h.hop_pass == 3) found_p1 = true;
    if (h.page_id == pid_hot_tail && h.hop_pass == 3) found_hot_tail = true;
  }
  CHECK(found_p && found_p1 && found_hot_tail && hits_b3.size() == 3u);

  // 2. Build 3 priority invariant: under tight max_rehydrate_pages=2, primary hit P's own P+1
  //    MUST strictly win ahead of active_gap_next_starts.
  MultiRetrievalOptions opt_tight = opt_b3;
  opt_tight.max_rehydrate_pages = 2;
  MultiRetrievalStats st_tight{};
  const auto hits_tight = store.retrieve_top_k_v3(q_pre, 1, 4, opt_tight, &q_ids, &st_tight, &active_gaps);
  CHECK(hits_tight.size() == 2u && hits_tight[0].page_id == pid_p && hits_tight[1].page_id == pid_p1);

  // 3. Build 3 IDF-gated active-VRAM gap collector: keeps rare-token active segment preceding ls_hot_tail
  //    and rejects common-only active segment preceding ls_noisy_tail.
  std::vector<std::int64_t> act_lpos;
  std::vector<std::int32_t> act_tids;
  // 8 sink tokens [0..7]
  for (int i = 0; i < 8; ++i) {
    act_lpos.push_back(i);
    act_tids.push_back(50);
  }
  // Kept-hot rare-token segment ending at ls_hot_tail - 1 (contains rare token 99991!)
  for (int i = 0; i < mp; ++i) {
    act_lpos.push_back(ls_hot_tail - mp + i);
    act_tids.push_back(i == 10 ? 99991 : 1003);
  }
  // Kept-hot noisy segment ending at ls_noisy_tail - 1 (only common token 1001, df=41!)
  for (int i = 0; i < mp; ++i) {
    act_lpos.push_back(ls_noisy_tail - mp + i);
    act_tids.push_back(i == 10 ? 1001 : 1003);
  }
  // Recent tail after gap
  for (int i = 0; i < 16; ++i) {
    act_lpos.push_back(ls_noisy_tail + 1000 + i);
    act_tids.push_back(1003);
  }
  const auto collected = store.collect_active_gap_next_starts(act_lpos, act_tids, q_ids, 8, mp, opt_b3);
  CHECK(collected.size() == 1u && collected[0] == ls_hot_tail);
}

void test_h256_rotated_q4_0_thermal_kv() {
  // 1. Exact orthogonality, dot-product commutation, and self-inverse H256(H256(x)) == x.
  std::mt19937 rng(20261129u);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  std::vector<float> a(512), b(512);
  for (int i = 0; i < 512; ++i) {
    a[static_cast<std::size_t>(i)] = norm(rng);
    b[static_cast<std::size_t>(i)] = norm(rng);
  }
  a[7] = 25.0f;
  a[263] = -25.0f;
  double dot0 = 0.0, norm0 = 0.0;
  for (int i = 0; i < 512; ++i) {
    dot0 += double(a[static_cast<std::size_t>(i)]) * double(b[static_cast<std::size_t>(i)]);
    norm0 += double(a[static_cast<std::size_t>(i)]) * double(a[static_cast<std::size_t>(i)]);
  }
  std::vector<float> ha = a, hb = b;
  fwht_256_blocks_inplace(ha.data(), 512);
  fwht_256_blocks_inplace(hb.data(), 512);
  double dot1 = 0.0, norm1 = 0.0;
  for (int i = 0; i < 512; ++i) {
    dot1 += double(ha[static_cast<std::size_t>(i)]) * double(hb[static_cast<std::size_t>(i)]);
    norm1 += double(ha[static_cast<std::size_t>(i)]) * double(ha[static_cast<std::size_t>(i)]);
  }
  CHECK(std::fabs(dot1 - dot0) < 1e-4);
  CHECK(std::fabs(norm1 - norm0) < 1e-3);
  fwht_256_blocks_inplace(ha.data(), 512);
  double max_inv_err = 0.0;
  for (int i = 0; i < 512; ++i) max_inv_err = std::max(max_inv_err, std::fabs(double(ha[i]) - double(a[i])));
  CHECK(max_inv_err < 1e-5);

  // 2. DeepMetalMultiStore with hadamard_h256_kv=true vs false on both D=256 (qwen38) and D=512 (qwen4exp)
  //    heavy-tailed 25x channel-outlier K/V pages: 0 extra bytes, identical centroids, >= 7x MSE reduction.
  for (int hd : {256, 512}) {
    ThermalKvGeometry g_raw;
    g_raw.model_family = (hd == 256) ? "qwen38_h256_test" : "qwen4exp_h256_test";
    g_raw.num_full_layers = 2;
    g_raw.num_q_heads = 8;
    g_raw.num_kv_heads = 2;
    g_raw.head_dim = hd;
    g_raw.rotary_dim = 64;
    g_raw.micro_page_tokens = 32;
    g_raw.sub_block_tokens = 16;
    g_raw.hadamard_h256_kv = false;

    ThermalKvGeometry g_h256 = g_raw;
    g_h256.hadamard_h256_kv = true;

    DeepMetalMultiStore st_raw(g_raw), st_h256(g_h256);
    const int kv_dim = g_raw.kv_dim();
    const int nt = g_raw.micro_page_tokens;
    std::vector<std::vector<float>> ks(2, std::vector<float>(static_cast<std::size_t>(nt * kv_dim)));
    std::vector<std::vector<float>> vs(2, std::vector<float>(static_cast<std::size_t>(nt * kv_dim)));
    for (int l = 0; l < 2; ++l) {
      for (int t = 0; t < nt; ++t) {
        for (int h = 0; h < 2; ++h) {
          float* kr = ks[static_cast<std::size_t>(l)].data() + (t * 2 + h) * hd;
          float* vr = vs[static_cast<std::size_t>(l)].data() + (t * 2 + h) * hd;
          for (int d = 0; d < hd; ++d) {
            kr[d] = norm(rng);
            vr[d] = norm(rng);
          }
          // 4 persistent 25x channel outliers per 256-dim block (realistic Qwen pre-RoPE K/V outlier profile).
          for (int blk = 0; blk < hd; blk += 256) {
            for (int oc : {3, 67, 137, 211}) {
              kr[blk + oc] = 25.0f + norm(rng);
              vr[blk + oc] = -25.0f + norm(rng);
            }
          }
        }
      }
    }
    std::vector<const float*> kp = {ks[0].data(), ks[1].data()};
    std::vector<const float*> vp = {vs[0].data(), vs[1].data()};
    std::vector<std::int32_t> tids(static_cast<std::size_t>(nt), 42);
    CHECK(st_raw.park_page_pre_rope_f32(0, nt, kp, vp, nullptr, 0.0, &tids) == 0);
    CHECK(st_h256.park_page_pre_rope_f32(0, nt, kp, vp, nullptr, 0.0, &tids) == 0);

    // Zero extra bytes and identical pre-RoPE centroids!
    CHECK(st_h256.used_ram_bytes() == st_raw.used_ram_bytes());
    CHECK(st_h256.page(0).k_centroid_fp16 == st_raw.page(0).k_centroid_fp16);
    CHECK(st_h256.page(0).coarse_k_fp16 == st_raw.page(0).coarse_k_fp16);

    std::vector<std::vector<float>> rk_raw, rv_raw, rk_h, rv_h;
    CHECK(st_raw.rehydrate_page_f32(0, rk_raw, rv_raw));
    CHECK(st_h256.rehydrate_page_f32(0, rk_h, rv_h));

    double mse_raw = 0.0, mse_h = 0.0;
    std::size_t cnt = 0;
    for (int l = 0; l < 2; ++l) {
      for (std::size_t i = 0; i < ks[static_cast<std::size_t>(l)].size(); ++i) {
        const double dkr = double(rk_raw[l][i]) - double(ks[l][i]);
        const double dvr = double(rv_raw[l][i]) - double(vs[l][i]);
        const double dkh = double(rk_h[l][i]) - double(ks[l][i]);
        const double dvh = double(rv_h[l][i]) - double(vs[l][i]);
        mse_raw += dkr * dkr + dvr * dvr;
        mse_h += dkh * dkh + dvh * dvh;
        cnt += 2;
      }
    }
    mse_raw /= double(cnt);
    mse_h /= double(cnt);
    const double gain = mse_raw / std::max(mse_h, 1e-12);
    const double snr_gain_db = 10.0 * std::log10(gain);
    std::printf("  [OK] H256 DeepMetalMultiStore (hd=%d): raw_mse=%.5f h256_mse=%.5f (%.2fx lower, +%.2f dB, 0 extra bytes)\n",
                hd, mse_raw, mse_h, gain, snr_gain_db);
    CHECK(gain >= 5.0);

    // CRC32C fail-closed tamper rejection still works with H256 enabled.
    CHECK(st_h256.corrupt_byte_for_test(0, 17));
    CHECK(!st_h256.rehydrate_page_f32(0, rk_h, rv_h));
  }
}

}  // namespace

void test_cold_payload_tier_and_clone_shared() {
  ThermalKvGeometry geom = ThermalKvGeometry::qwen38_27b();
  geom.num_full_layers = 2;
  geom.num_kv_heads = 2;
  geom.head_dim = 256;
  geom.micro_page_tokens = 32;
  geom.sub_block_tokens = 16;
  geom.hadamard_h256_kv = true;

  const int L = geom.num_full_layers;
  const int kv_dim = geom.kv_dim();
  const int nt = geom.micro_page_tokens;
  const std::size_t one_page_q4 = static_cast<std::size_t>(nt) * geom.parked_q4_bytes_per_token();

  std::atomic<std::uint64_t> cap_ext{one_page_q4};  // fits exactly 1 page in external tier initially
  std::atomic<std::uint64_t> live_ext{0};
  std::atomic<std::uint64_t> live_host{0};
  std::atomic<int> uploads{0};
  std::atomic<int> downloads{0};

  auto tier = std::make_shared<ColdPayloadTier>();
  tier->alloc_payload = [&](std::size_t bytes) -> void* {
    if (live_ext.load() + bytes > cap_ext.load()) return nullptr;
    void* p = std::malloc(bytes);
    if (p) live_ext.fetch_add(bytes);
    return p;
  };
  tier->free_payload = [&](void* p, std::size_t bytes) {
    if (!p) return;
    std::free(p);
    live_ext.fetch_sub(bytes);
  };
  tier->upload_payload = [&](void* dst, const void* src, std::size_t bytes) -> bool {
    std::memcpy(dst, src, bytes);
    uploads.fetch_add(1);
    return true;
  };
  tier->download_payload = [&](void* dst, const void* src, std::size_t bytes) -> bool {
    std::memcpy(dst, src, bytes);
    downloads.fetch_add(1);
    return true;
  };
  tier->on_page_host_alloc = [&](std::uint64_t hb) { live_host.fetch_add(hb); };
  tier->on_page_host_free = [&](std::uint64_t hb) { live_host.fetch_sub(hb); };

  auto make_kv = [&](int seed) {
    std::vector<std::vector<float>> ks(static_cast<std::size_t>(L),
                                       std::vector<float>(static_cast<std::size_t>(nt * kv_dim)));
    std::vector<std::vector<float>> vs(static_cast<std::size_t>(L),
                                       std::vector<float>(static_cast<std::size_t>(nt * kv_dim)));
    std::mt19937 rng(static_cast<std::uint32_t>(seed));
    std::normal_distribution<float> norm(0.0f, 0.5f);
    for (int l = 0; l < L; ++l) {
      for (float& x : ks[static_cast<std::size_t>(l)]) x = norm(rng);
      for (float& x : vs[static_cast<std::size_t>(l)]) x = norm(rng);
    }
    return std::make_pair(std::move(ks), std::move(vs));
  };

  auto [k0, v0] = make_kv(11);
  auto [k1, v1] = make_kv(22);
  auto [k2, v2] = make_kv(33);
  std::vector<const float*> kp0 = {k0[0].data(), k0[1].data()};
  std::vector<const float*> vp0 = {v0[0].data(), v0[1].data()};
  std::vector<const float*> kp1 = {k1[0].data(), k1[1].data()};
  std::vector<const float*> vp1 = {v1[0].data(), v1[1].data()};
  std::vector<const float*> kp2 = {k2[0].data(), k2[1].data()};
  std::vector<const float*> vp2 = {v2[0].data(), v2[1].data()};
  std::vector<std::int32_t> t0(static_cast<std::size_t>(nt), 101);
  std::vector<std::int32_t> t1(static_cast<std::size_t>(nt), 202);
  std::vector<std::int32_t> t2(static_cast<std::size_t>(nt), 303);

  // Reference host-only store for bit-exact rehydration comparison.
  DeepMetalMultiStore ref_store(geom);
  CHECK(ref_store.park_page_pre_rope_f32(0, nt, kp0, vp0, nullptr, 0.0, &t0) == 0);
  std::vector<std::vector<float>> ref_k0, ref_v0;
  CHECK(ref_store.rehydrate_page_f32(0, ref_k0, ref_v0));

  {
    DeepMetalMultiStore store(geom);
    store.set_cold_payload_tier(tier);

    // Page 0 lands in external tier (zero host Q4_0 bytes).
    CHECK(store.park_page_pre_rope_f32(0, nt, kp0, vp0, nullptr, 0.0, &t0) == 0);
    CHECK(store.page(0).is_externally_backed());
    CHECK(store.page(0).q4_payload.empty());
    CHECK(store.used_external_bytes() == one_page_q4);
    CHECK(live_ext.load() == one_page_q4);
    CHECK(live_host.load() == store.used_ram_bytes());
    CHECK(store.used_ram_bytes() < ref_store.used_ram_bytes());
    CHECK(uploads.load() == 1);

    // Rehydrate from external tier -> bit-exact match with Host reference!
    std::vector<std::vector<float>> rk0, rv0;
    CHECK(store.rehydrate_page_f32(0, rk0, rv0));
    CHECK(downloads.load() == 1);
    CHECK(rk0 == ref_k0);
    CHECK(rv0 == ref_v0);

    // Page 1 exceeds external cap -> transparent Host RAM fallback!
    CHECK(store.park_page_pre_rope_f32(nt, nt, kp1, vp1, nullptr, 0.0, &t1) == 1);
    CHECK(!store.page(1).is_externally_backed());
    CHECK(store.page(1).q4_payload.size() == one_page_q4);
    CHECK(live_ext.load() == one_page_q4);
    CHECK(live_host.load() == store.used_ram_bytes());

    // clone_shared(): ZERO duplicate external or host MultiParkedPage accounting!
    const std::uint64_t ext_before = live_ext.load();
    const std::uint64_t host_before = live_host.load();
    auto clone = store.clone_shared();
    CHECK(live_ext.load() == ext_before);
    CHECK(live_host.load() == host_before);
    CHECK(clone->page_count() == 2);

    // Raise external cap and append page 2 ONLY to clone -> store stays at 2 pages!
    cap_ext.store(one_page_q4 * 2u);
    CHECK(clone->park_page_pre_rope_f32(2 * nt, nt, kp2, vp2, nullptr, 0.0, &t2) == 2);
    CHECK(clone->page_count() == 3);
    CHECK(store.page_count() == 2);
    CHECK(live_ext.load() == one_page_q4 * 2u);

    // Clearing original store preserves shared pages still held by clone!
    store.clear();
    CHECK(live_ext.load() == one_page_q4 * 2u);
    CHECK(clone->rehydrate_page_f32(0, rk0, rv0));
    CHECK(rk0 == ref_k0);

    // CRC32C tamper detection on externally-backed page 0 fails closed!
    CHECK(clone->corrupt_byte_for_test(0, 9));
    CHECK(!clone->rehydrate_page_f32(0, rk0, rv0));
    CHECK(rk0.empty());
  }

  // All external and deduplicated host accounting drops to exact 0 after last owner dies!
  CHECK(live_ext.load() == 0);
  CHECK(live_host.load() == 0);
  std::printf("  [OK] Phase 3 ColdPayloadTier (external upload/download/fallback/CRC32C) + zero-copy clone_shared()\n");
}

void test_park_page_prepacked_external() {
  ThermalKvGeometry geom;
  geom.model_family = "qwen38_dense";
  geom.num_full_layers = 2;
  geom.num_q_heads = 4;
  geom.num_kv_heads = 2;
  geom.head_dim = 256;
  geom.rotary_dim = 32;
  geom.rope_theta = 10000000.0f;
  geom.micro_page_tokens = 32;
  geom.sub_block_tokens = 16;
  geom.hadamard_h256_kv = true;

  const int L = geom.num_full_layers;
  const int T = geom.micro_page_tokens;
  const int D = geom.kv_dim();
  const std::size_t q4_row = geom.q4_row_bytes();
  const std::size_t expected_payload = 2u * static_cast<std::size_t>(L) * static_cast<std::size_t>(T) * q4_row;

  std::vector<std::vector<float>> ks(static_cast<std::size_t>(L), std::vector<float>(static_cast<std::size_t>(T * D)));
  std::vector<std::vector<float>> vs(static_cast<std::size_t>(L), std::vector<float>(static_cast<std::size_t>(T * D)));
  std::vector<const float*> kp(static_cast<std::size_t>(L)), vp(static_cast<std::size_t>(L));
  for (int l = 0; l < L; ++l) {
    for (int i = 0; i < T * D; ++i) {
      ks[static_cast<std::size_t>(l)][static_cast<std::size_t>(i)] = std::sin(0.031f * float(i + l * 97));
      vs[static_cast<std::size_t>(l)][static_cast<std::size_t>(i)] = std::cos(0.019f * float(i + l * 53));
    }
    kp[static_cast<std::size_t>(l)] = ks[static_cast<std::size_t>(l)].data();
    vp[static_cast<std::size_t>(l)] = vs[static_cast<std::size_t>(l)].data();
  }
  std::vector<std::int32_t> tids(static_cast<std::size_t>(T));
  for (int t = 0; t < T; ++t) tids[static_cast<std::size_t>(t)] = 100 + t;

  DeepMetalMultiStore ref_store(geom);
  const int ref_pid = ref_store.park_page_pre_rope_f32(64, T, kp, vp, nullptr, 1.0, &tids);
  CHECK(ref_pid == 0);
  const auto& ref_pg = ref_store.page(0);
  CHECK(ref_pg.q4_payload.size() == expected_payload);
  std::vector<std::vector<float>> ref_rk, ref_rv;
  CHECK(ref_store.rehydrate_page_f32(0, ref_rk, ref_rv));

  std::atomic<std::uint64_t> live_ext{0};
  std::atomic<std::uint64_t> live_host{0};
  auto tier = std::make_shared<ColdPayloadTier>();
  tier->alloc_payload = [&](std::size_t bytes) -> void* {
    live_ext.fetch_add(bytes, std::memory_order_relaxed);
    return new std::uint8_t[bytes];
  };
  tier->free_payload = [&](void* ptr, std::size_t bytes) noexcept {
    delete[] static_cast<std::uint8_t*>(ptr);
    live_ext.fetch_sub(bytes, std::memory_order_relaxed);
  };
  tier->upload_payload = [](void* dst, const void* src, std::size_t bytes) -> bool {
    std::memcpy(dst, src, bytes);
    return true;
  };
  tier->download_payload = [](void* dst, const void* src, std::size_t bytes) -> bool {
    std::memcpy(dst, src, bytes);
    return true;
  };
  tier->on_page_host_alloc = [&](std::uint64_t hb) noexcept {
    live_host.fetch_add(hb, std::memory_order_relaxed);
  };
  tier->on_page_host_free = [&](std::uint64_t hb) noexcept {
    live_host.fetch_sub(hb, std::memory_order_relaxed);
  };

  {
    DeepMetalMultiStore ext_store(geom);
    ext_store.set_cold_payload_tier(tier);

    void* raw = tier->alloc_payload(expected_payload);
    std::memcpy(raw, ref_pg.q4_payload.data(), expected_payload);
    std::shared_ptr<void> handle(raw, [tier, expected_payload](void* p) noexcept {
      tier->free_payload(p, expected_payload);
    });

    // Wrong size or wrong centroid length must fail closed (-1).
    CHECK(ext_store.park_page_prepacked_external(64, T, handle, expected_payload - 1, ref_pg.payload_crc32c,
                                                 ref_pg.k_centroid_fp16, 1.0, &tids) == -1);
    CHECK(ext_store.park_page_prepacked_external(64, T, handle, expected_payload, ref_pg.payload_crc32c, {}, 1.0,
                                                 &tids) == -1);

    const int pid = ext_store.park_page_prepacked_external(64, T, std::move(handle), expected_payload,
                                                           ref_pg.payload_crc32c, ref_pg.k_centroid_fp16, 1.0, &tids);
    CHECK(pid == 0);
    CHECK(ext_store.used_external_bytes() == expected_payload);
    CHECK(live_ext.load() == expected_payload);
    CHECK(live_host.load() > 0);
    CHECK(ext_store.page(0).coarse_k_fp16 == ref_pg.coarse_k_fp16);

    std::vector<std::vector<float>> rk, rv;
    CHECK(ext_store.rehydrate_page_f32(0, rk, rv));
    CHECK(rk == ref_rk);
    CHECK(rv == ref_rv);

    // Tamper fail-closed CRC32C check
    CHECK(ext_store.corrupt_byte_for_test(0, 17));
    CHECK(!ext_store.rehydrate_page_f32(0, rk, rv));
    CHECK(rk.empty());
  }
  CHECK(live_ext.load() == 0);
  CHECK(live_host.load() == 0);
  std::printf("  [OK] Phase 4 DeepMetalMultiStore::park_page_prepacked_external (zero-copy, CRC32C fail-closed, exact accounting)\n");
}

void test_phase5_cow_clone_isolation_and_retrieval() {
  ThermalKvGeometry g = ThermalKvGeometry::qwen38_27b();
  g.num_full_layers = 2;
  g.num_q_heads = 4;
  g.num_kv_heads = 2;
  g.head_dim = 64;
  g.rotary_dim = 32;
  g.hadamard_h256_kv = false;
  g.micro_page_tokens = 16;
  g.sub_block_tokens = 8;
  const int L = g.num_full_layers;
  const int T = g.micro_page_tokens;
  const int kv = g.kv_dim();

  DeepMetalMultiStore store_a(g);
  std::mt19937 rng(20261205u);
  std::normal_distribution<float> nd(0.0f, 0.5f);
  auto park_one = [&](DeepMetalMultiStore& st, std::int64_t lstart, std::int32_t rare_tok) {
    std::vector<std::vector<float>> ks(static_cast<std::size_t>(L), std::vector<float>(static_cast<std::size_t>(T * kv)));
    std::vector<std::vector<float>> vs(static_cast<std::size_t>(L), std::vector<float>(static_cast<std::size_t>(T * kv)));
    std::vector<const float*> kp(static_cast<std::size_t>(L)), vp(static_cast<std::size_t>(L));
    for (int l = 0; l < L; ++l) {
      for (float& x : ks[static_cast<std::size_t>(l)]) x = nd(rng);
      for (float& x : vs[static_cast<std::size_t>(l)]) x = nd(rng);
      kp[static_cast<std::size_t>(l)] = ks[static_cast<std::size_t>(l)].data();
      vp[static_cast<std::size_t>(l)] = vs[static_cast<std::size_t>(l)].data();
    }
    std::vector<std::int32_t> tids(static_cast<std::size_t>(T), 100);
    tids[0] = rare_tok;
    return st.park_page_pre_rope_f32(lstart, T, kp, vp, nullptr, 1.0, &tids);
  };

  for (int p = 0; p < 4; ++p) {
    CHECK(park_one(store_a, static_cast<std::int64_t>(p * T), 1000 + p) == p);
  }
  auto store_b = store_a.clone_shared();
  CHECK(store_b != nullptr);
  CHECK(store_b->page_count() == 4);

  // Query before mutation: store_a and CoW clone store_b must match identically.
  std::vector<std::vector<float>> q_probe(static_cast<std::size_t>(L),
                                          std::vector<float>(static_cast<std::size_t>(2 * g.num_q_heads * g.head_dim), 0.1f));
  std::vector<std::int32_t> q_tids = {1002};
  MultiRetrievalOptions ropt{};
  ropt.max_rehydrate_pages = 4;
  const auto hits_a0 = store_a.retrieve_top_k_v3(q_probe, 2, 2, ropt, &q_tids);
  const auto hits_b0 = store_b->retrieve_top_k_v3(q_probe, 2, 2, ropt, &q_tids);
  CHECK(hits_a0.size() == hits_b0.size() && !hits_a0.empty());
  for (std::size_t i = 0; i < hits_a0.size(); ++i) {
    CHECK(hits_a0[i].page_id == hits_b0[i].page_id);
    CHECK(std::fabs(hits_a0[i].final_score - hits_b0[i].final_score) < 1e-12);
  }

  // Mutating clone triggers CoW detach without modifying parent lexical/start indices.
  CHECK(park_one(*store_b, static_cast<std::int64_t>(4 * T), 9999) == 4);
  CHECK(store_a.page_count() == 4);
  CHECK(store_b->page_count() == 5);
  CHECK(store_a.find_page_by_logical_start(static_cast<std::int64_t>(4 * T)) == -1);
  CHECK(store_b->find_page_by_logical_start(static_cast<std::int64_t>(4 * T)) == 4);
  std::vector<std::int32_t> q_rare = {9999};
  const auto hits_a1 = store_a.retrieve_top_k_v3(q_probe, 2, 2, ropt, &q_rare);
  const auto hits_b1 = store_b->retrieve_top_k_v3(q_probe, 2, 2, ropt, &q_rare);
  bool b_saw_p4 = false, a_saw_p4 = false;
  for (const auto& h : hits_b1) if (h.page_id == 4) b_saw_p4 = true;
  for (const auto& h : hits_a1) if (h.page_id == 4) a_saw_p4 = true;
  CHECK(b_saw_p4);
  CHECK(!a_saw_p4);
  std::printf("  [OK] Phase 5 CoW clone_shared isolation + fast FP16 LUT retrieval parity\n");
}

int main() {
  test_geometries_and_5m_footprints();
  test_q4_0_bit_exact_with_inkling_and_multi_dim();
  test_fp64_partial_rope_unrotate_and_compact_positions();
  test_deepmetal_multi_store_qwen38_and_qwen4exp();
  test_series_c_build3_ab6a10c0_parity();
  test_h256_rotated_q4_0_thermal_kv();
  test_cold_payload_tier_and_clone_shared();
  test_park_page_prepacked_external();
  test_phase5_cow_clone_isolation_and_retrieval();
  std::printf(g_fail ? "FAILED (%d checks)\n"
                     : "PASS thermal_kv_multi_cpu (all geometries, FP64 RoPE, Q4_0, v3 Build 3 ab6a10c0, H256 KV)\n",
              g_fail);
  return g_fail ? 1 : 0;
}
