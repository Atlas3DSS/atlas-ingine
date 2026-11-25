#include "deepseek/deepseek_test.h"
#include "model/deepseek/engram.h"
#include "model/deepseek/scalar_ops.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

using namespace ingine::model::deepseek;
using namespace ingine::model::deepseek::test;

int main() {
  Checker ck;

  const auto golden = load_ordered_json(source_deepseek_test_dir() + "/golden_deepseek_text.json");
  const auto& eng = golden["engram"];

  // 1. EngramHashSession exact bit-level parity vs inference/engram.py across all 4 golden cases.
  EngramHashSession sess;
  std::string err;
  ck.expect(sess.init_explicit(
                eng["layer_ids"].get<std::vector<int32_t>>(),
                eng["max_ngram_size"].get<int32_t>(),
                eng["n_heads"].get<int32_t>(),
                eng["pad_id"].get<int32_t>(),
                eng["token_map"].get<std::vector<int32_t>>(),
                eng["multipliers"].get<std::vector<int64_t>>(),
                eng["primes"].get<std::vector<int64_t>>(),
                eng["offsets"].get<std::vector<int64_t>>(),
                &err),
            "init EngramHashSession: " + err);

  for (const auto& c : eng["cases"]) {
    const std::string name = c["name"].get<std::string>();
    const auto ids = c["ids"].get<std::vector<int32_t>>();
    std::vector<uint8_t> mask_bytes;
    const uint8_t* mask_ptr = nullptr;
    if (!c["token_mask"].is_null()) {
      for (const auto& b : c["token_mask"]) mask_bytes.push_back(b.get<bool>() ? 1U : 0U);
      mask_ptr = mask_bytes.data();
    }

    sess.reset();
    std::vector<int64_t> got;
    ck.expect(sess.step(ids.data(), mask_ptr, ids.size(), &got, &err), "step " + name + ": " + err);

    const auto& exp_nested = c["hashes"];
    std::vector<int64_t> exp;
    for (const auto& t_row : exp_nested) {
      for (const auto& l_row : t_row) {
        for (const auto& v : l_row) exp.push_back(v.get<int64_t>());
      }
    }
    ck.expect(got == exp, "batch Engram hash match: " + name);

    // Token-by-token incremental check.
    sess.reset();
    std::vector<int64_t> inc;
    for (size_t t = 0; t < ids.size(); ++t) {
      std::vector<int64_t> one;
      uint8_t m = mask_ptr ? mask_ptr[t] : 1;
      ck.expect(sess.step(&ids[t], mask_ptr ? &m : nullptr, 1, &one, &err), "1-tok step " + name);
      inc.insert(inc.end(), one.begin(), one.end());
    }
    ck.expect(inc == exp, "1-tok incremental Engram hash match: " + name);
  }

  // Explicitly test truncate() rollback equivalence (prefill 12 -> append 6 -> truncate(12) -> append remaining 12).
  {
    const auto& c0 = eng["cases"][0];
    const auto ids = c0["ids"].get<std::vector<int32_t>>();
    std::vector<int64_t> exp;
    for (const auto& t_row : c0["hashes"])
      for (const auto& l_row : t_row)
        for (const auto& v : l_row) exp.push_back(v.get<int64_t>());

    sess.reset();
    std::vector<int64_t> h1, junk, h2;
    ck.expect(sess.step(ids.data(), nullptr, 12, &h1, &err), "truncate prefill 12");
    std::vector<int32_t> bad_tail = {99, 100, 101, 102, 103, 104};
    ck.expect(sess.step(bad_tail.data(), nullptr, bad_tail.size(), &junk, &err), "append junk");
    ck.expect(sess.position() == 18, "position == 18 before truncate");
    sess.truncate(12);
    ck.expect(sess.position() == 12, "position == 12 after truncate");
    ck.expect(sess.step(ids.data() + 12, nullptr, ids.size() - 12, &h2, &err), "re-append real tail");
    std::vector<int64_t> combined = h1;
    combined.insert(combined.end(), h2.begin(), h2.end());
    ck.expect(combined == exp, "EngramHashSession::truncate produces bit-identical hashes");
  }

  // Failure atomicity tests: {1, 4} against 4-entry token_map must not mutate position or output.
  {
    EngramHashSession tiny, fresh;
    std::vector<int64_t> out_empty;
    ck.expect(!tiny.step(nullptr, nullptr, 0, &out_empty, &err),
              "uninitialized EngramHashSession fails even on seq_len=0");

    const std::vector<int32_t> tiny_tmap = {10, 11, 12, 13};
    const std::vector<int64_t> tiny_mult = {3, 5, 7, 11};
    const std::vector<int64_t> tiny_primes = {97, 101, 103};
    const std::vector<int64_t> tiny_offsets = {0, 200, 500};
    ck.expect(tiny.init_explicit({1}, 4, 1, 2, tiny_tmap, tiny_mult, tiny_primes, tiny_offsets, &err),
              "init tiny 4-entry session: " + err);
    ck.expect(fresh.init_explicit({1}, 4, 1, 2, tiny_tmap, tiny_mult, tiny_primes, tiny_offsets, &err),
              "init fresh 4-entry session: " + err);

    std::vector<int64_t> out = {999, 888};
    const int32_t bad_chunk[2] = {1, 4};
    ck.expect(!tiny.step(bad_chunk, nullptr, 2, &out, &err),
              "step({1, 4}) against 4-entry map fails");
    ck.expect(tiny.position() == 0, "failed step({1, 4}) preserves position == 0");
    ck.expect(out == std::vector<int64_t>({999, 888}),
              "failed step({1, 4}) preserves output sentinel untouched");

    const uint8_t masked_bad[2] = {1, 0};
    ck.expect(!tiny.step(bad_chunk, masked_bad, 2, &out, &err),
              "step({1, 4}) with masked invalid ID still fails closed");
    ck.expect(tiny.position() == 0 && out == std::vector<int64_t>({999, 888}),
              "masked failed step leaves position and output untouched");

    // Mid-session partial valid prefix {0, 1} -> failing {2, 4} -> retry {2, 3} == fresh({0, 1, 2, 3}).
    const int32_t part1[2] = {0, 1};
    const int32_t fail2[2] = {2, 4};
    const int32_t retry2[2] = {2, 3};
    const int32_t full4[4] = {0, 1, 2, 3};
    std::vector<int64_t> h_p1, h_r2, h_full;
    ck.expect(tiny.step(part1, nullptr, 2, &h_p1, &err), "tiny valid prefix {0, 1}");
    ck.expect(tiny.position() == 2, "tiny position == 2 after valid prefix");
    out = {777};
    ck.expect(!tiny.step(fail2, nullptr, 2, &out, &err), "tiny mid-session fail {2, 4}");
    ck.expect(tiny.position() == 2, "mid-session fail preserves position == 2");
    ck.expect(out == std::vector<int64_t>({777}), "mid-session fail preserves output sentinel");
    ck.expect(tiny.step(retry2, nullptr, 2, &h_r2, &err), "tiny retry valid {2, 3}");
    ck.expect(fresh.step(full4, nullptr, 4, &h_full, &err), "fresh full {0, 1, 2, 3}");
    std::vector<int64_t> retried = h_p1;
    retried.insert(retried.end(), h_r2.begin(), h_r2.end());
    ck.expect(retried == h_full, "retry after failed step matches fresh session hashes bit-for-bit");
  }

  // 2. Hyper-Connections Sinkhorn-Knopp doubly stochastic matrix invariants.
  {
    const float mixes[24] = {0.2f, -0.4f, 0.7f, 0.1f, -0.3f, 0.5f, 0.8f, -0.1f,
                             0.1f, -0.2f, 0.3f, -0.4f, 0.5f, -0.6f, 0.7f, -0.8f,
                             0.9f, 0.2f, -0.5f, 0.4f, -0.1f, 0.6f, -0.3f, 0.2f};
    const float scale[3] = {1.0f, 1.0f, 1.0f};
    float base[24] = {};
    base[0] = 2.0f;
    float pre[4]{}, post[4]{}, comb[16]{};
    hc_split_sinkhorn_ref(mixes, scale, base, 4, 20, 1e-6f, pre, post, comb);
    for (int i = 0; i < 4; ++i) {
      float rs = 0.0f, cs = 0.0f;
      for (int j = 0; j < 4; ++j) {
        ck.expect(comb[i * 4 + j] >= 0.0f, "comb entry non-negative");
        rs += comb[i * 4 + j];
        cs += comb[j * 4 + i];
      }
      ck.expect(std::fabs(rs - 1.0f) < 1e-5f, "Sinkhorn row sum == 1");
      ck.expect(std::fabs(cs - 1.0f) < 1e-5f, "Sinkhorn col sum == 1");
    }
    const float x_hc[8] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    const float pre2[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    float collapsed[2]{};
    hc_pre_ref(x_hc, pre2, 4, 2, collapsed);
    ck.expect(std::fabs(collapsed[0] - 1.0f) < 1e-6f && std::fabs(collapsed[1] - 2.0f) < 1e-6f,
              "hc_pre selects [1,0,0,0] cleanly");
  }

  // 3. EngramGate exact sign(+/-0.0) & token_mask zeroing.
  {
    const int n_tok = 4, hc = 4, dim = 4;
    std::vector<float> x(n_tok * hc * dim, 1.0f);
    std::vector<float> k(n_tok * hc * dim, 1.0f);
    std::vector<float> v(n_tok * dim, 2.0f);
    // Tok 0: +0 dot; Tok 1: -0 dot (via copysign negative zero in key); Tok 2: positive dot; Tok 3: masked out.
    for (int s = 0; s < hc; ++s) {
      // Tok 0: orthogonal +0 (x=[1,1,-1,-1], k=[1,1,1,1] => dot = +0.0)
      x[(0 * hc + s) * dim + 2] = -1.0f;
      x[(0 * hc + s) * dim + 3] = -1.0f;
      // Tok 1: tiny negative dot (-1e-12) clamped at 1e-6 => copysign gives -sqrt(1e-6)
      x[(1 * hc + s) * dim + 0] = -1e-12f; k[(1 * hc + s) * dim + 0] = 1.0f;
      x[(1 * hc + s) * dim + 1] = 1.0f;    k[(1 * hc + s) * dim + 1] = 0.0f;
      x[(1 * hc + s) * dim + 2] = 0.0f;    k[(1 * hc + s) * dim + 2] = 0.0f;
      x[(1 * hc + s) * dim + 3] = 0.0f;    k[(1 * hc + s) * dim + 3] = 0.0f;
      // Tok 2: +1 dot
    }
    const uint8_t tmask[4] = {1, 1, 1, 0};
    std::vector<float> out(x.size()), gates(n_tok * hc);
    engram_gate_ref(x.data(), k.data(), v.data(), nullptr, tmask, n_tok, hc, dim, 1e-20, 1e-6f,
                    out.data(), gates.data());

    float expected_pos_zero_gate = 1.0f / (1.0f + std::exp(-std::sqrt(1e-6f)));
    float expected_neg_zero_gate = 1.0f / (1.0f + std::exp(std::sqrt(1e-6f)));
    ck.expect(std::fabs(gates[0] - expected_pos_zero_gate) < 1e-6f,
              "engram_gate +0.0 yields sigmoid(+sqrt(1e-6))");
    ck.expect(std::fabs(gates[hc] - expected_neg_zero_gate) < 1e-6f,
              "engram_gate -0.0 preserves IEEE copysign negative sqrt");
    ck.expect(gates[2 * hc] > 0.6f, "engram_gate positive dot > 0.6");
    ck.expect(gates[3 * hc] == 0.0f && out[3 * hc * dim] == 1.0f,
              "engram_gate token_mask=0 zeroes gate and leaves x unchanged");
  }

  // 4. MoE sqrt(softplus) + unbiased weight normalization.
  {
    const float logits[4] = {0.0f, 1.0f, 2.0f, 3.0f};
    const float bias[4] = {100.0f, 0.0f, 0.0f, 0.0f};  // Steers index 0 into top-2 without scaling weights!
    int32_t idxs[2]{};
    float w[2]{};
    moe_route_sqrtsoftplus_ref(logits, bias, 4, 2, true, 1.5f, idxs, w);
    ck.expect(idxs[0] == 0 && idxs[1] == 3, "MoE bias picks indices 0 and 3");
    ck.expect(std::fabs((w[0] + w[1]) - 1.5f) < 1e-5f, "MoE normalized weights sum to route_scale=1.5");
    float s0 = std::sqrt(std::log(2.0f));
    float s3 = std::sqrt(std::log1p(std::exp(3.0f)));
    float exp_w0 = 1.5f * s0 / (s0 + s3);
    ck.expect(std::fabs(w[0] - exp_w0) < 1e-5f, "MoE weights come from unbiased scores only");
  }

  // 5. SwiGLU clamp asymmetry (model.py:847-850: up +/-10, gate upper-only +10).
  {
    const float gate[3] = {-25.0f, 5.0f, 25.0f};
    const float up[3] = {-25.0f, 2.0f, 25.0f};
    float out[3]{};
    clamp_swiglu_ref(gate, up, 3, 10.0f, out);
    float silu_m25 = -25.0f / (1.0f + std::exp(25.0f));
    float silu_p10 = 10.0f / (1.0f + std::exp(-10.0f));
    ck.expect(std::fabs(out[0] - silu_m25 * (-10.0f)) < 1e-6f,
              "gate=-25 NOT clamped below, up=-25 clamped to -10");
    ck.expect(std::fabs(out[2] - silu_p10 * 10.0f) < 1e-5f,
              "gate=+25 and up=+25 both clamped to +10");
  }

  // 6. CSA Candidate Block Selection (+1e30f newest-block pin, zero NaN).
  {
    std::vector<float> logits(24, -10.0f);
    logits[2] = 50.0f;   // block 0 wins naturally
    logits[10] = 25.0f;  // block 1 has higher natural score than block 2 (newest)
    logits[18] = -5.0f;  // block 2 holds newest position compress_len=19
    std::vector<uint8_t> keep;
    select_candidate_blocks_ref(logits.data(), 24, 19, 2, 8, &keep);
    ck.expect(keep[0] == 1 && keep[7] == 1, "block 0 kept");
    ck.expect(keep[8] == 0 && keep[15] == 0, "block 1 dropped in favor of pinned block 2");
    ck.expect(keep[16] == 1 && keep[23] == 1, "newest block 2 pinned despite low score");

    // NaN/Inf resilience check on -inf padded block.
    std::vector<float> neg_inf_logits(16, -std::numeric_limits<float>::infinity());
    select_candidate_blocks_ref(neg_inf_logits.data(), 16, 4, 4, 8, &keep);
    ck.expect(keep[0] == 1 && keep[8] == 0, "newest block kept and unreachable -inf block dropped");
  }

  // 7. YaRN RoPE cos^2 + sin^2 == 1 and scale sensitivity.
  {
    std::vector<float> cos0, sin0, cos1, sin1;
    yarn_rope_freqs_ref(64, 4, 0, 10000.0f, 16.0f, 32.0f, 1.0f, &cos0, &sin0);
    yarn_rope_freqs_ref(64, 4, 65536, 160000.0f, 16.0f, 32.0f, 1.0f, &cos1, &sin1);
    ck.expect(cos0.size() == 128 && sin1.size() == 128, "YaRN table size == seq*dim/2");
    for (size_t i = 0; i < cos1.size(); ++i) {
      float unit = cos1[i] * cos1[i] + sin1[i] * sin1[i];
      if (std::fabs(unit - 1.0f) > 1e-5f) ck.expect(false, "cos^2 + sin^2 != 1");
    }
    ck.expect(std::fabs(cos0[3 * 32 + 15] - cos1[3 * 32 + 15]) > 1e-4f,
              "window vs compressed YaRN frequencies differ");
  }

  // 8. MXFP4 & Q8_0 GGML block dequantizers.
  {
    uint8_t mxfp4[17]{};
    mxfp4[0] = 127;  // e8m0 = 127 => d = half of 2^0 = 0.5
    // low nibble 7 -> +12 * 0.5 = +6.0; high nibble 15 -> -12 * 0.5 = -6.0
    for (int j = 0; j < 16; ++j) mxfp4[1 + j] = static_cast<uint8_t>((15U << 4U) | 7U);
    float out[32]{};
    dequant_mxfp4_block(mxfp4, out);
    ck.expect(out[0] == 6.0f && out[15] == 6.0f, "MXFP4 low nibble split 0..15 == +6.0");
    ck.expect(out[16] == -6.0f && out[31] == -6.0f, "MXFP4 high nibble split 16..31 == -6.0");

    // E8M0 subnormal check: e = 0 -> bits(0x00200000) = 2^-128
    mxfp4[0] = 0;
    dequant_mxfp4_block(mxfp4, out);
    ck.expect(out[0] > 0.0f && std::isfinite(out[0]), "MXFP4 e8m0=0 positive subnormal");

    uint8_t q8[34]{};
    // FP16 1.0 = 0x3C00
    q8[0] = 0x00; q8[1] = 0x3C;
    for (int i = 0; i < 32; ++i) q8[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(i - 16));
    dequant_q8_0_block(q8, out);
    ck.expect(out[0] == -16.0f && out[16] == 0.0f && out[31] == 15.0f, "Q8_0 block exact");
  }

  return ck.finish("deepseek_engram_ops_test");
}
