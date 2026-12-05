#include "model/deepseek/block_cpu.h"
#include "model/deepseek/ggml_tables.h"
#include "model/deepseek/scalar_ops.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace ingine::model::deepseek;

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond);     \
      return false;                                                                      \
    }                                                                                    \
  } while (0)

void store_u16_le(uint8_t* dst, uint16_t v) {
  dst[0] = static_cast<uint8_t>(v & 0xFFU);
  dst[1] = static_cast<uint8_t>(v >> 8U);
}

void store_u32_le(uint8_t* dst, uint32_t v) {
  dst[0] = static_cast<uint8_t>(v & 0xFFU);
  dst[1] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
  dst[2] = static_cast<uint8_t>((v >> 16U) & 0xFFU);
  dst[3] = static_cast<uint8_t>((v >> 24U) & 0xFFU);
}

constexpr uint16_t kFp16One = 0x3C00U;   // 1.0
constexpr uint16_t kFp16Half = 0x3800U;  // 0.5
constexpr uint16_t kFp16Two = 0x4000U;   // 2.0

bool test_analytical_ggml_decoders() {
  // 1. IQ4_NL: d = 1.0, byte 0 = 0x90 -> elem[0]=kvalues_iq4nl[0]=-127, elem[16]=kvalues_iq4nl[9]=13
  {
    uint8_t blk[18]{};
    store_u16_le(blk, kFp16One);
    blk[2 + 0] = 0x90U;
    blk[2 + 5] = 0xF8U;  // elem[5]=1, elem[21]=113
    float out[32]{};
    dequant_iq4_nl_block(blk, out);
    CHECK(out[0] == -127.0f);
    CHECK(out[16] == 13.0f);
    CHECK(out[5] == 1.0f);
    CHECK(out[21] == 113.0f);
    CHECK(out[1] == -127.0f);  // nibble 0
  }

  // 2. Q5_K: d=1.0, dmin=0.5; scales[0]=3, scales[4]=2 -> d1=3.0, m1=1.0; scales[1]=4, scales[5]=1 -> d2=4.0, m2=0.5
  {
    uint8_t blk[176]{};
    store_u16_le(blk + 0, kFp16One);
    store_u16_le(blk + 2, kFp16Half);
    blk[4 + 0] = 3U;   // sc0
    blk[4 + 4] = 2U;   // min0
    blk[4 + 1] = 4U;   // sc1
    blk[4 + 5] = 1U;   // min1
    blk[16 + 0] = 0x03U;  // hi bits for pass 0 (bit0=1) and pass 1 (bit1=1) at l=0
    blk[48 + 0] = 0x25U;  // low=5, hi=2 at l=0
    float out[256]{};
    dequant_q5_k_block(blk, out);
    CHECK(out[0] == 3.0f * (5 + 16) - 1.0f);   // 62.0
    CHECK(out[32] == 4.0f * (2 + 16) - 0.5f);  // 71.5
    CHECK(out[1] == 3.0f * 0.0f - 1.0f);       // -1.0
  }

  // 3. Q6_K: d=2.0, ql[0]=0x23, ql[32]=0x45, qh[0]=0b11_10_01_00 = 0xE4, sc[0..7]=1,2,3,4,5,6,7,8
  {
    uint8_t blk[210]{};
    blk[0] = 0x23U;
    blk[32] = 0x45U;
    blk[128] = 0xE4U;  // bits: 0..1=0, 2..3=1, 4..5=2, 6..7=3
    for (int s = 0; s < 8; ++s) blk[192 + s] = static_cast<uint8_t>(s + 1);
    store_u16_le(blk + 208, kFp16Two);
    float out[256]{};
    dequant_q6_k_block(blk, out);
    // l=0 -> is=0:
    // q1 = ((3) | (0<<4)) - 32 = -29; d*sc[0]*q1 = 2*1*(-29) = -58
    // q2 = ((5) | (1<<4)) - 32 = 21 - 32 = -11; d*sc[2]*q2 = 2*3*(-11) = -66
    // q3 = ((2) | (2<<4)) - 32 = 34 - 32 = +2; d*sc[4]*q3 = 2*5*2 = 20
    // q4 = ((4) | (3<<4)) - 32 = 52 - 32 = +20; d*sc[6]*q4 = 2*7*20 = 280
    CHECK(out[0] == -58.0f);
    CHECK(out[32] == -66.0f);
    CHECK(out[64] == 20.0f);
    CHECK(out[96] == 280.0f);
  }

  // 4. IQ2_XXS: d=2.0, ib32=0: aux0 = idx(l=0)=1, aux1: top nibble=3 -> db=2*(0.5+3)*0.25 = 1.75; signs(l=0)=1 -> ksigns[1]=129 (bits 0 and 7 set)
  {
    uint8_t blk[66]{};
    store_u16_le(blk, kFp16Two);
    store_u32_le(blk + 2, 0x00000001U);
    store_u32_le(blk + 6, (3U << 28U) | 1U);
    float out[256]{};
    dequant_iq2_xxs_block(blk, out);
    const uint64_t g = ggml_tables::k_iq2xxs_grid[1];
    const uint8_t s = ggml_tables::k_ksigns_iq2xs[1];
    for (int j = 0; j < 8; ++j) {
      const float expected = 1.75f * static_cast<float>((g >> (8 * j)) & 0xFFU) *
                             ((s & ggml_tables::k_kmask_iq2xs[j]) ? -1.0f : 1.0f);
      CHECK(std::fabs(out[j] - expected) < 1e-6f);
    }
  }

  // 5. IQ2_S: d=2.0, ib32=0: scale=0x42 (db0=2*(0.5+2)*0.25=1.25, db1=2*(0.5+4)*0.25=2.25)
  {
    uint8_t blk[82]{};
    store_u16_le(blk, kFp16Two);
    blk[2 + 0] = 0x05U;
    blk[2 + 2] = 0x03U;
    blk[34 + 0] = 0x01U;  // sign bit 0
    blk[66 + 0] = 0x30U;  // qh=0b00110000 -> for l=0 (<<8 & 0x300)=0, for l=2 (<<4 & 0x300)=0x300
    blk[74 + 0] = 0x42U;
    float out[256]{};
    dequant_iq2_s_block(blk, out);
    const uint64_t g0 = ggml_tables::k_iq2s_grid[0x005U];
    const uint64_t g2 = ggml_tables::k_iq2s_grid[0x303U];
    CHECK(std::fabs(out[0] - (-1.25f * static_cast<float>(g0 & 0xFFU))) < 1e-6f);
    CHECK(std::fabs(out[16] - (2.25f * static_cast<float>(g2 & 0xFFU))) < 1e-6f);
  }

  // 6. IQ3_XXS: d=2.0, aux32 top=1 -> db=2*(0.5+1)*0.5 = 1.5; l=0 uses qs[0]=2, qs[1]=3
  {
    uint8_t blk[98]{};
    store_u16_le(blk, kFp16Two);
    blk[2 + 0] = 2U;
    blk[2 + 1] = 3U;
    store_u32_le(blk + 66, (1U << 28U) | 1U);
    float out[256]{};
    dequant_iq3_xxs_block(blk, out);
    const uint32_t g1 = ggml_tables::k_iq3xxs_grid[2];
    const uint32_t g2 = ggml_tables::k_iq3xxs_grid[3];
    const uint8_t s = ggml_tables::k_ksigns_iq2xs[1];
    CHECK(std::fabs(out[0] - 1.5f * static_cast<float>(g1 & 0xFFU) * ((s & 1U) ? -1.0f : 1.0f)) < 1e-6f);
    CHECK(std::fabs(out[7] - 1.5f * static_cast<float>((g2 >> 24U) & 0xFFU) * ((s & 128U) ? -1.0f : 1.0f)) < 1e-6f);
  }

  // 7. IQ3_S: d=1.0, scales[0]=0x21 (db1=3, db2=5), qh[0]=0x01 (for l=0: bit0<<8 & 256 -> idx1 |= 256!)
  {
    uint8_t blk[110]{};
    store_u16_le(blk, kFp16One);
    blk[2 + 0] = 7U;    // qs[0]
    blk[2 + 1] = 9U;    // qs[1]
    blk[66 + 0] = 0x01U;
    blk[74 + 0] = 0x10U;  // bit 4 set -> negative on out[4]
    blk[106 + 0] = 0x21U;
    float out[256]{};
    dequant_iq3_s_block(blk, out);
    const uint32_t g1 = ggml_tables::k_iq3s_grid[7U | 256U];
    const uint32_t g2 = ggml_tables::k_iq3s_grid[9U];
    CHECK(std::fabs(out[0] - 3.0f * static_cast<float>(g1 & 0xFFU)) < 1e-6f);
    CHECK(std::fabs(out[4] - (-3.0f * static_cast<float>(g2 & 0xFFU))) < 1e-6f);
  }
  return true;
}

bool test_unit_linear_and_core_ops() {
  const DeepSeekGate1UnitFixtures fx = make_deepseek_gate1_unit_fixtures(20261125U);
  CHECK(fx.linear_fixtures.size() == 12);
  for (const auto& lf : fx.linear_fixtures) {
    const auto st_f32 = compare_f32_vectors(lf.warp_sim_f32, lf.ref_f32);
    CHECK(st_f32.valid() && st_f32.cosine_sim > 0.999999 && st_f32.max_abs < 1e-4f);
  }

  // RoPE forward * inverse == identity, nope slice untouched, SWA vs YaRN compressed.
  {
    std::vector<float> cos_t, sin_t;
    yarn_rope_freqs_ref(64, 16, 65536, 160000.0f, 16.0f, 32.0f, 1.0f, &cos_t, &sin_t);
    std::vector<float> orig(2 * 4 * 128);
    for (size_t i = 0; i < orig.size(); ++i) orig[i] = std::sin(0.13f * static_cast<float>(i));
    std::vector<float> rot = orig;
    apply_rope_norm_ref(rot.data(), cos_t.data(), sin_t.data(), 2, 4, 128, 64, 2, 2, false, rot.data());
    for (int t = 0; t < 2; ++t) {
      for (int h = 0; h < 4; ++h) {
        for (int d = 0; d < 64; ++d) {
          CHECK(rot[(t * 4 + h) * 128 + d] == orig[(t * 4 + h) * 128 + d]);
        }
      }
    }
    apply_rope_norm_ref(rot.data(), cos_t.data(), sin_t.data(), 2, 4, 128, 64, 2, 2, true, rot.data());
    const auto st = compare_f32_vectors(rot, orig);
    CHECK(st.valid() && st.max_abs < 1e-5f);
  }

  // CSA compress pool chunk (T=5, partial trailing slot) vs stepwise (t=0..4).
  {
    constexpr int kSeq = 5, kDim = 32, kRatio = 2;
    std::vector<float> x_kv(kSeq * kDim), x_sc(kSeq * kDim), nw(kDim, 1.0f);
    for (int i = 0; i < kSeq * kDim; ++i) {
      x_kv[i] = std::cos(0.11f * static_cast<float>(i));
      x_sc[i] = std::sin(0.17f * static_cast<float>(i));
    }
    std::vector<float> pkv_c(kRatio * kDim, 0.0f), psc_c(kRatio * kDim, -1e30f), out_c(kSeq * kDim, 0.0f);
    int gc = 0;
    csa_compress_pool_ref(x_kv.data(), x_sc.data(), nw.data(), kSeq, kDim, kRatio, 0, 1e-20, pkv_c.data(), psc_c.data(), out_c.data(), &gc);
    CHECK(gc == 2);

    std::vector<float> pkv_s(kRatio * kDim, 0.0f), psc_s(kRatio * kDim, -1e30f), out_s;
    for (int t = 0; t < kSeq; ++t) {
      std::vector<float> step_lat(kDim, 0.0f);
      int gs = 0;
      csa_compress_pool_ref(x_kv.data() + t * kDim, x_sc.data() + t * kDim, nw.data(), 1, kDim, kRatio, t, 1e-20, pkv_s.data(), psc_s.data(), step_lat.data(), &gs);
      if (t % 2 == 1) {
        CHECK(gs == 1);
        out_s.insert(out_s.end(), step_lat.begin(), step_lat.end());
      } else {
        CHECK(gs == 0);
      }
    }
    out_c.resize(2 * kDim);
    const auto st_out = compare_f32_vectors_expected(out_s, out_c, 2 * kDim);
    const auto st_pkv = compare_f32_vectors_expected(pkv_s, pkv_c, kRatio * kDim);
    const auto st_psc = compare_f32_vectors_expected(psc_s, psc_c, kRatio * kDim);
    CHECK(st_out.valid() && st_out.max_abs < 1e-6f);
    CHECK(st_pkv.valid() && st_pkv.max_abs < 1e-6f);
    CHECK(st_psc.valid() && st_psc.max_abs < 1e-6f);
  }

  // Sparse attention all-(-1) row yields exact zeros (no NaN) and positive sink reduces mass.
  {
    std::vector<float> q = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> kv = {2.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> sink = {100.0f};
    std::vector<int> idxs = {-1, -1, 0, -1};
    std::vector<float> out(8, -999.0f);
    sparse_attn_with_sink_ref(q.data(), kv.data(), sink.data(), idxs.data(), 2, 1, 4, 1, 2, 0.5f, out.data());
    for (int d = 0; d < 4; ++d) CHECK(out[d] == 0.0f);
    CHECK(std::isfinite(out[4]) && out[4] > 0.0f && out[4] < 1e-10f);
  }
  return true;
}

bool test_synthetic_profiles_and_slice_roundtrip() {
  const std::vector<int32_t> tokens = {1, 5, 11, 19};
  const std::vector<uint8_t> mask = {1U, 0U, 1U, 1U};
  const DeepSeekSyntheticQuantProfile profiles[3] = {
      DeepSeekSyntheticQuantProfile::MrfakenameQ8Mxfp4,
      DeepSeekSyntheticQuantProfile::Mix256gSchemaB,
      DeepSeekSyntheticQuantProfile::AcrogenesisIq2xxs,
  };

  for (auto prof : profiles) {
    DeepSeekBlockBundleHost bundle;
    std::string err;
    CHECK(make_synthetic_deepseek_bundle(prof, tokens, mask, 20261125U, &bundle, &err));

    DeepSeekBlockRunOutput out_chunk_a, out_chunk_b, out_step, out_warp;
    CHECK(run_deepseek_blocks_cpu(bundle, false, false, 4, &out_chunk_a, &err));
    CHECK(run_deepseek_blocks_cpu(bundle, false, false, 1, &out_chunk_b, &err));
    CHECK(run_deepseek_blocks_cpu(bundle, true, false, 4, &out_step, &err));
    CHECK(run_deepseek_blocks_cpu(bundle, false, true, 1, &out_warp, &err));

    // Exact multi-thread vs single-thread determinism.
    CHECK(out_chunk_a.hidden_stream_seq == out_chunk_b.hidden_stream_seq);
    CHECK(out_chunk_a.routed_expert_indices == out_chunk_b.routed_expert_indices);

    // Stepwise vs Chunk parity.
    const auto p_step = evaluate_deepseek_block_parity(bundle, out_step, out_chunk_a, DeepSeekBlockParityTier::StepwiseVsChunk);
    CHECK(p_step.passed);

    // FP64 vs matched-warp F32 parity.
    const auto p_warp = evaluate_deepseek_block_parity(bundle, out_warp, out_chunk_a, DeepSeekBlockParityTier::SyntheticStrict);
    CHECK(p_warp.passed);
  }

  // DS41SLICEv1 roundtrip + tamper test.
  DeepSeekBlockBundleHost bundle;
  std::string err, sha;
  CHECK(make_synthetic_deepseek_bundle(DeepSeekSyntheticQuantProfile::Mix256gSchemaB, tokens, mask, 777U, &bundle, &err));
  const std::string tmp_path = "/tmp/test_ds41_slice_roundtrip.bin";
  CHECK(write_deepseek_slice_file_atomic(bundle, tmp_path, &sha, &err));
  CHECK(sha.size() == 64);

  DeepSeekBlockBundleHost loaded;
  CHECK(read_deepseek_slice_file_verified(tmp_path, sha, &loaded, &err));
  CHECK(loaded.pack_id == bundle.pack_id);
  CHECK(loaded.layers.size() == bundle.layers.size());
  CHECK(loaded.token_embd.raw_rows == bundle.token_embd.raw_rows);

  // Wrong expected hash must fail.
  std::string bad_sha = sha;
  bad_sha[0] = (bad_sha[0] == 'a') ? 'b' : 'a';
  CHECK(!read_deepseek_slice_file_verified(tmp_path, bad_sha, &loaded, &err));

  // Corrupted file body must fail even against internal tensor hashes or SHA check.
  std::fstream f(tmp_path, std::ios::in | std::ios::out | std::ios::binary);
  f.seekp(-5, std::ios::end);
  char byte = 0;
  f.read(&byte, 1);
  f.seekp(-5, std::ios::end);
  byte ^= 0x5AU;
  f.write(&byte, 1);
  f.close();
  CHECK(!read_deepseek_slice_file_verified(tmp_path, sha, &loaded, &err));
  std::error_code ec;
  std::filesystem::remove(tmp_path, ec);
  return true;
}

bool test_bf16_and_negative_regressions() {
  // BF16 floor behavior regression.
  {
    const float tiny_ref = 1.0e-5f;
    const uint16_t tiny_ref_b = f32_to_bf16_rne(tiny_ref);
    const uint16_t tiny_off = static_cast<uint16_t>(tiny_ref_b + 3U);
    const auto st_tiny = compare_bf16_against_rounded_oracle({&tiny_off, 1}, {&tiny_ref, 1}, 1U, 1e-3f);
    CHECK(st_tiny.max_bf16_ulp == 3U && st_tiny.max_bf16_ulp_above_floor == 0U &&
          st_tiny.floor_exempt_count == 1U && st_tiny.passed);

    const float big_ref = 10.0f;
    const uint16_t big_ref_b = f32_to_bf16_rne(big_ref);
    const uint16_t big_off = static_cast<uint16_t>(big_ref_b + 2U);
    const auto st_big = compare_bf16_against_rounded_oracle({&big_off, 1}, {&big_ref, 1}, 1U, 1e-3f);
    CHECK(st_big.max_bf16_ulp_above_floor == 2U && st_big.criterion_violations == 1U && !st_big.passed);
  }

  // 11 negative parity corruption regressions.
  DeepSeekBlockBundleHost bundle;
  std::string err;
  const std::vector<int32_t> tokens = {1, 5, 11, 19};
  const std::vector<uint8_t> mask = {1U, 0U, 1U, 1U};
  CHECK(make_synthetic_deepseek_bundle(DeepSeekSyntheticQuantProfile::MrfakenameQ8Mxfp4, tokens, mask, 20261125U, &bundle, &err));
  DeepSeekBlockRunOutput ref;
  CHECK(run_deepseek_blocks_cpu(bundle, false, false, 1, &ref, &err));
  CHECK(evaluate_deepseek_block_parity(bundle, ref, ref, DeepSeekBlockParityTier::SyntheticStrict).passed);

  for (int mode = 0; mode < 11; ++mode) {
    DeepSeekBlockRunOutput bad = ref;
    switch (mode) {
      case 0: bad.hidden_stream_seq[0] = -bad.hidden_stream_seq[0] + 5.0f; break;
      case 1: bad.final_pre_mix[0] = -bad.final_pre_mix[0] + 0.5f; break;
      case 2: bad.final_collapsed[0] = -bad.final_collapsed[0] + 10.0f; break;
      case 3: bad.window_kv_caches[0][0] = -bad.window_kv_caches[0][0] + 5.0f; break;
      case 4: bad.compress_kv_caches[2][0] = -bad.compress_kv_caches[2][0] + 5.0f; break;
      case 5: bad.comp_partial_kv_states[2][0] += 0.1f; break;
      case 6: bad.comp_partial_score_states[2][0] += 0.1f; break;
      case 7: bad.indexer_k_caches[2][0] = -bad.indexer_k_caches[2][0] + 5.0f; break;
      case 8: bad.routed_expert_indices[0][0] = (bad.routed_expert_indices[0][0] + 1) % 8; break;
      case 9: bad.routed_expert_weights[0][0] += 0.1f; break;
      case 10: bad.window_kv_caches[0].pop_back(); break;
    }
    const auto st = evaluate_deepseek_block_parity(bundle, bad, ref, DeepSeekBlockParityTier::SyntheticStrict);
    if (st.passed) {
      std::fprintf(stderr, "Negative regression mode %d unexpectedly passed! h_cos=%.9f rel_l2=%.9f c_cos=%.9f pm=%.6f\n",
                   mode, st.hidden_stream.cosine_sim, st.hidden_stream.rel_l2, st.final_collapsed.cosine_sim, st.final_pre_mix.max_abs);
    }
    CHECK(!st.passed);
  }

  // Coverage enforcer regressions.
  const auto& req = deepseek_gate1_required_row_names();
  CHECK(req.size() == 54);
  std::vector<DeepSeekGate1RowStatus> rows;
  for (const auto& name : req) rows.push_back({name, "pass", true});

  CHECK(evaluate_deepseek_gate1_coverage(rows, false, true).qualification_passed);
  CHECK(!evaluate_deepseek_gate1_coverage(rows, true, true).qualification_passed);
  CHECK(!evaluate_deepseek_gate1_coverage(rows, false, false).qualification_passed);

  auto missing_rows = rows;
  missing_rows.pop_back();
  CHECK(!evaluate_deepseek_gate1_coverage(missing_rows, false, true).qualification_passed);

  auto failed_rows = rows;
  failed_rows.back().status = "fail";
  failed_rows.back().passed = false;
  CHECK(!evaluate_deepseek_gate1_coverage(failed_rows, false, true).qualification_passed);

  return true;
}

bool test_fail_closed_comparators_manifest_and_csa_sublayer() {
  // 1. compare_f32_vectors fail-closed regressions (NaN, Inf, short, empty pair).
  {
    const float nan_val = std::numeric_limits<float>::quiet_NaN();
    const float inf_val = std::numeric_limits<float>::infinity();
    const std::vector<float> ref2 = {1.0f, 1.0f};
    const std::vector<float> nan_v = {nan_val, 1.0f};
    const std::vector<float> inf_v = {inf_val, 1.0f};
    const std::vector<float> short_v = {1.0f};

    const auto st_nan = compare_f32_vectors(nan_v, ref2);
    CHECK(!st_nan.finite && !st_nan.valid() && st_nan.size_matched);
    CHECK(!std::isfinite(st_nan.max_abs) && !(st_nan.max_abs < 1e-4f) && !(st_nan.rel_l2 < 1.0f));

    const auto st_inf = compare_f32_vectors(inf_v, ref2);
    CHECK(!st_inf.finite && !st_inf.valid());
    CHECK(!std::isfinite(st_inf.max_abs) && !(st_inf.max_abs < 1e-4f));

    const auto st_short = compare_f32_vectors(short_v, ref2);
    CHECK(!st_short.size_matched && !st_short.finite && !st_short.valid());
    CHECK(st_short.got_count == 1 && st_short.ref_count == 2);
    CHECK(!(st_short.max_abs < 1e-4f) && st_short.cosine_sim == 0.0);

    const std::vector<float> empty_v;
    const auto st_empty = compare_f32_vectors(empty_v, empty_v);
    CHECK(!st_empty.size_matched && !st_empty.finite && !st_empty.valid());
    CHECK(!(st_empty.max_abs < 1e-4f) && st_empty.cosine_sim == 0.0);

    const auto st_exp0 = compare_f32_vectors_expected(empty_v, empty_v, 0);
    CHECK(st_exp0.valid() && st_exp0.size_matched && st_exp0.max_abs == 0.0f && st_exp0.cosine_sim == 1.0);
    const auto st_exp4 = compare_f32_vectors_expected(empty_v, empty_v, 4);
    CHECK(!st_exp4.valid() && !st_exp4.size_matched && !(st_exp4.max_abs < 1e-4f));
  }

  // 2. BF16 empty / NaN / mismatched regressions.
  {
    const std::vector<uint16_t> empty_b;
    const std::vector<float> empty_f;
    const auto st_e = compare_bf16_against_rounded_oracle(empty_b, empty_f, 1U, 1e-3f);
    CHECK(!st_e.passed && !st_e.size_matched && st_e.criterion_violations >= 1U);

    const uint16_t one_b = f32_to_bf16_rne(1.0f);
    const uint16_t nan_b = 0x7FC0U;
    const float one_f = 1.0f;
    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    const auto st_nan_ref = compare_bf16_against_rounded_oracle({&one_b, 1}, {&nan_f, 1}, 1U, 1e-3f);
    CHECK(!st_nan_ref.passed && !st_nan_ref.all_finite);
    const auto st_nan_got = compare_bf16_against_rounded_oracle({&nan_b, 1}, {&one_f, 1}, 1U, 1e-3f);
    CHECK(!st_nan_got.passed && !st_nan_got.all_finite);
  }

  // 3. Block parity preserves legitimately empty non-KV-source layer states while rejecting unexpected empty states.
  {
    const std::vector<int32_t> tokens = {1, 5, 11, 19};
    const std::vector<uint8_t> mask = {1U, 0U, 1U, 1U};
    DeepSeekBlockBundleHost bundle;
    std::string err;
    CHECK(make_synthetic_deepseek_bundle(DeepSeekSyntheticQuantProfile::MrfakenameQ8Mxfp4, tokens, mask, 20261125U, &bundle, &err));

    DeepSeekBlockBundleHost l0_only = bundle;
    l0_only.layers = {bundle.layers[0]};
    DeepSeekBlockRunOutput ref_l0;
    CHECK(run_deepseek_blocks_cpu(l0_only, false, false, 1, &ref_l0, &err));
    CHECK(ref_l0.compress_kv_caches[0].empty());
    CHECK(evaluate_deepseek_block_parity(l0_only, ref_l0, ref_l0, DeepSeekBlockParityTier::RealSingleLayer).passed);

    // Unexpected empty window_kv on BOTH got and ref must FAIL!
    DeepSeekBlockRunOutput bad_empty_win = ref_l0;
    bad_empty_win.window_kv_caches[0].clear();
    const auto st_bad_win =
        evaluate_deepseek_block_parity(l0_only, bad_empty_win, bad_empty_win, DeepSeekBlockParityTier::RealSingleLayer);
    CHECK(!st_bad_win.state_shapes_valid && !st_bad_win.all_finite && !st_bad_win.passed);

    // Unexpected empty compress_kv on L2 (is_kv_source=true) on BOTH got and ref must FAIL!
    DeepSeekBlockRunOutput ref_3l;
    CHECK(run_deepseek_blocks_cpu(bundle, false, false, 1, &ref_3l, &err));
    CHECK(!ref_3l.compress_kv_caches[2].empty());
    DeepSeekBlockRunOutput bad_empty_comp = ref_3l;
    bad_empty_comp.compress_kv_caches[2].clear();
    const auto st_bad_comp =
        evaluate_deepseek_block_parity(bundle, bad_empty_comp, bad_empty_comp, DeepSeekBlockParityTier::SyntheticStrict);
    CHECK(!st_bad_comp.state_shapes_valid && !st_bad_comp.all_finite && !st_bad_comp.passed);
  }

  // 4. Independent CSA sublayer FP64 vs matched-warp F32 + negative checks.
  {
    const std::vector<int32_t> tokens = {1, 5, 11, 19};
    const std::vector<uint8_t> mask = {1U, 0U, 1U, 1U};
    DeepSeekBlockBundleHost bundle;
    std::string err;
    CHECK(make_synthetic_deepseek_bundle(DeepSeekSyntheticQuantProfile::MrfakenameQ8Mxfp4, tokens, mask, 20261125U, &bundle, &err));
    const int T = static_cast<int>(tokens.size());
    const int dim = bundle.cfg.hidden_size;
    std::vector<float> x_attn_in(static_cast<size_t>(T) * dim);
    for (int t = 0; t < T; ++t) {
      CHECK(bundle.token_embd.dequantize_row_by_id(tokens[static_cast<size_t>(t)], x_attn_in.data() + static_cast<size_t>(t) * dim, &err));
    }

    DeepSeekCsaSublayerOutput csa_fp64, csa_warp;
    CHECK(run_deepseek_csa_sublayer_cpu(bundle.cfg, bundle.layers[2], x_attn_in, T, false, 4, &csa_fp64, &err));
    CHECK(run_deepseek_csa_sublayer_cpu(bundle.cfg, bundle.layers[2], x_attn_in, T, true, 1, &csa_warp, &err));
    const auto csa_ok = evaluate_deepseek_csa_sublayer_parity(bundle.cfg, bundle.layers[2], T, csa_warp, csa_fp64);
    CHECK(csa_ok.shapes_valid && csa_ok.all_finite && csa_ok.indexer_topk_exact && csa_ok.passed);

    // Negative CSA mutations must fail.
    DeepSeekCsaSublayerOutput bad_nan = csa_warp;
    bad_nan.compress_kv[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!evaluate_deepseek_csa_sublayer_parity(bundle.cfg, bundle.layers[2], T, bad_nan, csa_fp64).passed);

    DeepSeekCsaSublayerOutput bad_short = csa_warp;
    bad_short.indexer_k.pop_back();
    CHECK(!evaluate_deepseek_csa_sublayer_parity(bundle.cfg, bundle.layers[2], T, bad_short, csa_fp64).passed);

    DeepSeekCsaSublayerOutput bad_empty = csa_fp64;
    bad_empty.compress_kv.clear();
    CHECK(!evaluate_deepseek_csa_sublayer_parity(bundle.cfg, bundle.layers[2], T, bad_empty, bad_empty).passed);

    DeepSeekCsaSublayerOutput bad_topk = csa_warp;
    bad_topk.indexer_topk_idxs[0] ^= 1;
    CHECK(!evaluate_deepseek_csa_sublayer_parity(bundle.cfg, bundle.layers[2], T, bad_topk, csa_fp64).passed);
  }

  // 5. Pinned manifest digest & non-empty slice digest checks.
  {
    const std::filesystem::path tmp_dir = "/tmp/test_ds41_manifest_pin";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);
    const std::string m_path = (tmp_dir / "manifest.json").string();

    const std::string sha_a(64, 'a');
    const std::string sha_b(64, 'b');
    const std::string sha_c(64, 'c');
    nlohmann::ordered_json good_j;
    good_j["format"] = "DS41SLICEv1_MANIFEST";
    good_j["total_slice_bytes"] = 600;
    good_j["shard_digests_verified"] = false;
    good_j["slices"] = nlohmann::ordered_json::array({
        {{"alias", "mrfakename"}, {"pack_id", "p1"}, {"filename", "a.bin"}, {"file_bytes", 100}, {"sha256", sha_a}},
        {{"alias", "mix256g"}, {"pack_id", "p2"}, {"filename", "b.bin"}, {"file_bytes", 200}, {"sha256", sha_b}},
        {{"alias", "acrogenesis"}, {"pack_id", "p3"}, {"filename", "c.bin"}, {"file_bytes", 300}, {"sha256", sha_c}},
    });
    const std::string good_str = good_j.dump(2) + "\n";
    {
      std::ofstream out(m_path, std::ios::binary | std::ios::trunc);
      out.write(good_str.data(), static_cast<std::streamsize>(good_str.size()));
    }
    const std::string good_sha = sha256_bytes(good_str.data(), good_str.size());

    DeepSeekVerifiedSliceManifest vm;
    std::string err;
    CHECK(load_and_verify_deepseek_slice_manifest(m_path, good_sha, true, &vm, &err));
    CHECK(vm.manifest_sha256_verified && vm.manifest_sha256 == good_sha && vm.total_slice_bytes == 600);

    std::string wrong_sha = good_sha;
    wrong_sha[0] = (wrong_sha[0] == 'a') ? 'b' : 'a';
    CHECK(!load_and_verify_deepseek_slice_manifest(m_path, wrong_sha, true, &vm, &err));
    CHECK(!load_and_verify_deepseek_slice_manifest(m_path, "", true, &vm, &err));

    // Empty slice digest must fail even if manifest digest itself matches!
    nlohmann::ordered_json empty_slice_sha_j = good_j;
    empty_slice_sha_j["slices"][1]["sha256"] = "";
    const std::string es_str = empty_slice_sha_j.dump(2) + "\n";
    {
      std::ofstream out(m_path, std::ios::binary | std::ios::trunc);
      out.write(es_str.data(), static_cast<std::streamsize>(es_str.size()));
    }
    const std::string es_sha = sha256_bytes(es_str.data(), es_str.size());
    CHECK(!load_and_verify_deepseek_slice_manifest(m_path, es_sha, true, &vm, &err));

    // Disagreed total_slice_bytes must fail.
    nlohmann::ordered_json bad_total_j = good_j;
    bad_total_j["total_slice_bytes"] = 999;
    const std::string bt_str = bad_total_j.dump(2) + "\n";
    {
      std::ofstream out(m_path, std::ios::binary | std::ios::trunc);
      out.write(bt_str.data(), static_cast<std::streamsize>(bt_str.size()));
    }
    const std::string bt_sha = sha256_bytes(bt_str.data(), bt_str.size());
    CHECK(!load_and_verify_deepseek_slice_manifest(m_path, bt_sha, true, &vm, &err));

    std::filesystem::remove_all(tmp_dir, ec);
  }

  // Non-Engram layer must allow empty sparse engram_embd even when engram_hashes_flat is populated;
  // Engram layer must resolve sparse row slots and fail closed when engram_embd is empty or missing hashes.
  {
    std::string err;
    const std::vector<int32_t> tok_ids = {11, 22, 33, 44};
    const std::vector<uint8_t> eg_mask = {0, 1, 1, 1};
    DeepSeekBlockBundleHost synth;
    CHECK(make_synthetic_deepseek_bundle(
        DeepSeekSyntheticQuantProfile::AcrogenesisIq2xxs, tok_ids, eg_mask, 20261125U, &synth, &err));
    CHECK(synth.layers.size() == 3);

    DeepSeekBlockBundleHost non_eg = synth;
    non_eg.layers.erase(non_eg.layers.begin(), non_eg.layers.begin() + 2);  // Layer 2 only (has_engram == false).
    CHECK(non_eg.layers.size() == 1 && !non_eg.layers[0].has_engram);
    non_eg.engram_embd.row_ids.clear();
    non_eg.engram_embd.raw_rows.clear();
    CHECK(!non_eg.engram_hashes_flat.empty());

    std::vector<int32_t> slots;
    CHECK(resolve_engram_sparse_slots_for_layer(non_eg, non_eg.layers[0], &slots, &err));
    CHECK(slots.empty());
    DeepSeekBlockRunOutput out_non_eg;
    CHECK(run_deepseek_blocks_cpu(non_eg, false, false, 4, &out_non_eg, &err));

    DeepSeekBlockBundleHost eg_ok = synth;
    eg_ok.layers.erase(eg_ok.layers.begin());      // Layer 1 (has_engram == true).
    eg_ok.layers.erase(eg_ok.layers.begin() + 1);  // Drop Layer 2.
    CHECK(eg_ok.layers.size() == 1 && eg_ok.layers[0].has_engram);
    CHECK(resolve_engram_sparse_slots_for_layer(eg_ok, eg_ok.layers[0], &slots, &err));
    const int cols = (eg_ok.cfg.engram_max_ngram_size - 1) * eg_ok.cfg.engram_n_heads;
    CHECK(slots.size() == eg_ok.token_ids.size() * static_cast<size_t>(cols));

    DeepSeekBlockBundleHost eg_bad = eg_ok;
    eg_bad.engram_embd.row_ids.clear();
    eg_bad.engram_embd.raw_rows.clear();
    CHECK(!resolve_engram_sparse_slots_for_layer(eg_bad, eg_bad.layers[0], &slots, &err));
    CHECK(err.find("missing") != std::string::npos);

    // Multi-layer Engram slot indexing: simulate an Engram config with two Engram layer IDs [1, 7]
    // and confirm layer 7 uses eg_slot == 1 rather than hardcoding slot 0.
    DeepSeekBlockBundleHost eg_slot1 = eg_ok;
    eg_slot1.cfg.engram_layer_ids = {1, 7};
    eg_slot1.layers[0].layer_idx = 7;
    const size_t T = eg_slot1.token_ids.size();
    eg_slot1.engram_hashes_flat.assign(T * 2U * static_cast<size_t>(cols), -1LL);
    eg_slot1.engram_mask.assign(T, 1U);
    CHECK(!eg_slot1.engram_embd.row_ids.empty());
    const int64_t valid_rid = eg_slot1.engram_embd.row_ids.front();
    // Put a bogus unresolvable hash in slot 0 and valid_rid in slot 1 for t=0, c=0.
    eg_slot1.engram_hashes_flat[0] = 999999999LL;
    eg_slot1.engram_hashes_flat[static_cast<size_t>(cols)] = valid_rid;
    CHECK(resolve_engram_sparse_slots_for_layer(eg_slot1, eg_slot1.layers[0], &slots, &err));
    CHECK(slots.size() == T * static_cast<size_t>(cols));
    CHECK(slots[0] == 0);
  }

  return true;
}

bool verify_slice_manifest_on_cpu(const std::string& manifest_path, const std::string& pin_file) {
  DeepSeekVerifiedSliceManifest vm;
  std::string err;
  CHECK(load_and_verify_deepseek_slice_manifest(manifest_path, kPinnedGate1SliceManifestSha256, true, &vm, &err));
  CHECK(vm.manifest_sha256_verified && vm.total_slice_bytes == kPinnedGate1SliceTotalBytes);

  std::printf("Manifest sha256 = %s (verified=%s, total_slice_bytes=%llu / %.2f GiB, shard_digests_verified=%s)\n",
              vm.manifest_sha256.c_str(),
              vm.manifest_sha256_verified ? "true" : "false",
              static_cast<unsigned long long>(vm.total_slice_bytes),
              static_cast<double>(vm.total_slice_bytes) / (1024.0 * 1024.0 * 1024.0),
              vm.shard_digests_verified ? "true" : "false");

  if (!pin_file.empty()) {
    std::ifstream pin_in(pin_file);
    CHECK(pin_in.is_open());
    nlohmann::json pj;
    pin_in >> pj;
    CHECK(pj.at("slice_manifest_sha256").get<std::string>() == vm.manifest_sha256);
    CHECK(pj.at("total_slice_bytes").get<uint64_t>() == vm.total_slice_bytes);
    CHECK(pj.at("slices").size() == vm.entries.size());
    for (size_t i = 0; i < vm.entries.size(); ++i) {
      CHECK(pj.at("slices")[i].at("alias").get<std::string>() == vm.entries[i].alias);
      CHECK(pj.at("slices")[i].at("filename").get<std::string>() == vm.entries[i].filename);
      CHECK(pj.at("slices")[i].at("file_bytes").get<uint64_t>() == vm.entries[i].file_bytes);
      CHECK(pj.at("slices")[i].at("sha256").get<std::string>() == vm.entries[i].sha256);
    }
    std::printf("Pin file verified: %s\n", pin_file.c_str());
  }

  for (const auto& e : vm.entries) {
    CHECK(is_valid_sha256_hex(e.sha256));
    std::error_code ec;
    CHECK(std::filesystem::file_size(e.resolved_path, ec) == e.file_bytes && !ec);
    DeepSeekBlockBundleHost bundle;
    CHECK(read_deepseek_slice_file_verified(e.resolved_path, e.sha256, &bundle, &err));
    CHECK(bundle.header_and_size_pins_verified);

    DeepSeekBlockRunOutput out_fp64, out_warp, out_step;
    CHECK(run_deepseek_blocks_cpu(bundle, false, false, 8, &out_fp64, &err));
    CHECK(run_deepseek_blocks_cpu(bundle, false, true, 8, &out_warp, &err));
    CHECK(run_deepseek_blocks_cpu(bundle, true, false, 8, &out_step, &err));

    const auto p_warp = evaluate_deepseek_block_parity(bundle, out_warp, out_fp64, DeepSeekBlockParityTier::RealMatchedWarpF32);
    const auto p_step = evaluate_deepseek_block_parity(bundle, out_step, out_fp64, DeepSeekBlockParityTier::StepwiseVsChunk);
    std::printf("Verified slice %s: layers=%zu warp_cos=%.9f step_cos=%.9f probes=%zu\n",
                e.pack_id.c_str(),
                bundle.layers.size(),
                p_warp.hidden_stream.cosine_sim,
                p_step.hidden_stream.cosine_sim,
                bundle.extra_quant_probes.size());
    CHECK(p_warp.passed);
    CHECK(p_step.passed);

    for (const auto& lw : bundle.layers) {
      std::vector<int32_t> eg_slots;
      CHECK(resolve_engram_sparse_slots_for_layer(bundle, lw, &eg_slots, &err));
      if (!lw.has_engram) {
        CHECK(eg_slots.empty());
      } else {
        const int cols = (bundle.cfg.engram_max_ngram_size - 1) * bundle.cfg.engram_n_heads;
        CHECK(eg_slots.size() == bundle.token_ids.size() * static_cast<size_t>(cols));
      }
    }

    if (e.alias == "mrfakename") {
      CHECK(bundle.layers.size() > 2);
      const int T = static_cast<int>(bundle.token_ids.size());
      const int dim = bundle.cfg.hidden_size;
      std::vector<float> x_attn_in(static_cast<size_t>(T) * dim);
      for (int t = 0; t < T; ++t) {
        CHECK(bundle.token_embd.dequantize_row_by_id(
            bundle.token_ids[static_cast<size_t>(t)], x_attn_in.data() + static_cast<size_t>(t) * dim, &err));
      }
      DeepSeekCsaSublayerOutput csa_fp64, csa_warp;
      CHECK(run_deepseek_csa_sublayer_cpu(bundle.cfg, bundle.layers.at(2), x_attn_in, T, false, 8, &csa_fp64, &err));
      CHECK(run_deepseek_csa_sublayer_cpu(bundle.cfg, bundle.layers.at(2), x_attn_in, T, true, 8, &csa_warp, &err));
      const auto csa_pr = evaluate_deepseek_csa_sublayer_parity(bundle.cfg, bundle.layers.at(2), T, csa_warp, csa_fp64);
      std::printf("Verified real L2 CSA sublayer %s: proj_cos=%.9f attn_o_cos=%.9f ckv_cos=%.9f ik_cos=%.9f topk_exact=%s\n",
                  e.pack_id.c_str(),
                  csa_pr.attn_proj_out.cosine_sim,
                  csa_pr.attn_o.cosine_sim,
                  csa_pr.compress_kv.cosine_sim,
                  csa_pr.indexer_k.cosine_sim,
                  csa_pr.indexer_topk_exact ? "true" : "false");
      CHECK(csa_pr.passed);
    }

    for (const auto& probe : bundle.extra_quant_probes) {
      DeepSeekTensorSlice single_slot = probe;
      single_slot.dims = {probe.dims[0], probe.dims[1]};
      std::vector<float> x(static_cast<size_t>(single_slot.dims[0]), 0.1f);
      std::vector<float> y_warp(static_cast<size_t>(single_slot.dims[1]));
      CHECK(simulate_warp_f32_ggml_linear(x.data(), single_slot, 1, y_warp.data(), &err));
      for (float v : y_warp) CHECK(std::isfinite(v));
    }
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, BUFSIZ);
  std::setvbuf(stderr, nullptr, _IOLBF, BUFSIZ);

  std::string verify_manifest;
  std::string pin_file;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--verify-slice-manifest") == 0 && i + 1 < argc) {
      verify_manifest = argv[++i];
    } else if (std::strcmp(argv[i], "--pin-file") == 0 && i + 1 < argc) {
      pin_file = argv[++i];
    }
  }

  if (!verify_manifest.empty()) {
    if (!verify_slice_manifest_on_cpu(verify_manifest, pin_file)) return 1;
    std::printf("PASS: verify-slice-manifest\n");
    return 0;
  }

  if (!test_analytical_ggml_decoders()) return 1;
  if (!test_unit_linear_and_core_ops()) return 1;
  if (!test_synthetic_profiles_and_slice_roundtrip()) return 1;
  if (!test_bf16_and_negative_regressions()) return 1;
  if (!test_fail_closed_comparators_manifest_and_csa_sublayer()) return 1;

  std::printf("PASS: deepseek_phase1_cpu_prep (all CPU Phase 1 tests passed)\n");
  return 0;
}
