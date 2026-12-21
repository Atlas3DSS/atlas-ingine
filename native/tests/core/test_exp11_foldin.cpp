// Offline C++20 CTest suite for Exp 11 Stage 3D-2 fold-in survivors:
//   1. O(1) 64-bit Direct Range Coder + causal rolling exact-match mixer (flat-BPE default + optional case)
//   2. Weyl-A2 3.000 bpw + INT4/INT5 group-64 .w2 / .w2.xz container exact max_abs_diff == 0.0 reload
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/sha256.h"
#include "ingine/direct_range_coder.h"
#include "ingine/weyl_a2_container.h"

namespace {

using ingine::wave37::DirectRangeCoder;
using ingine::wave37::DirectRangeStats;
using ingine::wave37::W2Container;
using ingine::wave37::W2TensorEntry;
using ingine::wave37::WeylA2Codebook;

#define REQUIRE(cond)                                                              \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
      std::exit(1);                                                                \
    }                                                                              \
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

std::vector<float> make_synth_probs(int V, int peaked_tok, std::uint32_t seed) {
  std::vector<float> p(static_cast<std::size_t>(V), 0.0f);
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(0.1f, 1.0f);
  double sum = 0.0;
  for (int i = 0; i < V; ++i) {
    float v = dist(rng);
    if (i == peaked_tok) v += 12.0f;
    p[static_cast<std::size_t>(i)] = v;
    sum += v;
  }
  for (int i = 0; i < V; ++i) {
    p[static_cast<std::size_t>(i)] = static_cast<float>(p[static_cast<std::size_t>(i)] / sum);
  }
  return p;
}

void test_direct_range_coder_o1_and_full_roundtrip() {
  // 1. O(1) segment encoder <-> blind O(log V) decoder (flat-BPE tokenizer-agnostic, no case channel)
  //    with repeated 16-token phrases across B=4 lanes so the causal 3/6-gram match cache fires heavily!
  constexpr int B = 4;
  constexpr int V = 256;
  constexpr int T = 128;
  constexpr std::uint32_t kHt = 1u << 14;

  std::vector<std::uint16_t> toks(static_cast<std::size_t>(T) * B);
  for (int t = 0; t < T; ++t) {
    for (int b = 0; b < B; ++b) {
      // Repeat a 16-token phrase with occasional mutations to test both match hits and misses.
      const int idx = t * B + b;
      toks[static_cast<std::size_t>(idx)] =
          static_cast<std::uint16_t>(((t % 16) * 7 + (b * 3) + ((t == 77) ? 5 : 0)) % V);
    }
  }

  // Precompute per-step integer freqs/cums exactly matching GPU O1_NN_TOT quantizer.
  std::vector<std::vector<std::uint32_t>> all_cum_nn(static_cast<std::size_t>(T));
  std::vector<std::vector<std::uint32_t>> all_freq_nn(static_cast<std::size_t>(T));
  std::vector<std::uint32_t> gathered_cum(static_cast<std::size_t>(T) * B);
  std::vector<std::uint32_t> gathered_freq(static_cast<std::size_t>(T) * B);

  for (int t = 0; t < T; ++t) {
    all_cum_nn[static_cast<std::size_t>(t)].resize(static_cast<std::size_t>(B) * (V + 1));
    all_freq_nn[static_cast<std::size_t>(t)].resize(static_cast<std::size_t>(B) * V);
    for (int b = 0; b < B; ++b) {
      const auto tok = toks[static_cast<std::size_t>(t * B + b)];
      const auto p = make_synth_probs(V, (tok + 1) % V, static_cast<std::uint32_t>(t * 97 + b * 13 + 7));
      std::uint32_t* fn = all_freq_nn[static_cast<std::size_t>(t)].data() + static_cast<std::size_t>(b) * V;
      std::uint32_t* cn = all_cum_nn[static_cast<std::size_t>(t)].data() + static_cast<std::size_t>(b) * (V + 1);
      ingine::wave37::quantize_probs_o1_exact(p.data(), V, fn, cn);
      REQUIRE(cn[V] == ingine::wave37::kDrcO1NnTot);
      gathered_cum[static_cast<std::size_t>(t * B + b)] = cn[tok];
      gathered_freq[static_cast<std::size_t>(t * B + b)] = fn[tok];
    }
  }

  DirectRangeCoder enc = DirectRangeCoder::create_encoder(B, V, true, kHt);
  enc.encode_segment_o1(T, toks.data(), gathered_cum.data(), gathered_freq.data());
  const std::vector<std::uint8_t> bitstream = enc.finish_and_take();
  const DirectRangeStats st = enc.stats();
  REQUIRE(!bitstream.empty());
  REQUIRE(st.match_proposals > 200u);
  REQUIRE(st.match_hits > 150u);
  // Causal match mixer must strictly beat raw NN bits on repeated sequences!
  REQUIRE(st.total_mix_bits < st.total_nn_bits);

  DirectRangeCoder dec = DirectRangeCoder::create_decoder(B, V, true, bitstream.data(), bitstream.size(), kHt);
  std::vector<std::uint16_t> decoded(static_cast<std::size_t>(T) * B, 0u);
  for (int t = 0; t < T; ++t) {
    dec.decode_tok_step_o1(all_cum_nn[static_cast<std::size_t>(t)].data(),
                           all_freq_nn[static_cast<std::size_t>(t)].data(),
                           decoded.data() + static_cast<std::size_t>(t) * B);
  }
  REQUIRE(decoded == toks);
  const auto orig_sha = ingine::sha256_hex(ingine::sha256_bytes(toks.data(), toks.size() * sizeof(std::uint16_t)));
  const auto dec_sha = ingine::sha256_hex(ingine::sha256_bytes(decoded.data(), decoded.size() * sizeof(std::uint16_t)));
  REQUIRE(orig_sha == dec_sha);

  // 2. Full-prob path with optional case side-channel (<25M quotient-v3 optional mode).
  DirectRangeCoder enc2 = DirectRangeCoder::create_encoder(2, 64, true, kHt);
  std::vector<std::uint16_t> toks2 = {5, 11, 5, 11, 5, 11, 19, 23, 5, 11, 5, 11};
  std::vector<std::uint8_t> n_alphas = {0, 1, 2, 1, 0, 3, 2, 0, 1, 2, 0, 1};
  std::vector<std::uint8_t> cases2 = {0, 1, 3, 0, 0, 2, 1, 0, 1, 0, 0, 1};
  std::vector<std::vector<float>> step_p(6);
  std::vector<std::vector<float>> step_pc(6);
  for (int t = 0; t < 6; ++t) {
    step_p[static_cast<std::size_t>(t)].resize(2 * 64);
    for (int b = 0; b < 2; ++b) {
      auto pv = make_synth_probs(64, toks2[static_cast<std::size_t>(t * 2 + b)], static_cast<std::uint32_t>(500 + t * 7 + b));
      std::memcpy(step_p[static_cast<std::size_t>(t)].data() + b * 64, pv.data(), 64 * sizeof(float));
    }
    step_pc[static_cast<std::size_t>(t)] = {0.4f, 0.3f, 0.2f, 0.1f, 0.15f, 0.35f, 0.25f, 0.25f};
    enc2.encode_step(step_p[static_cast<std::size_t>(t)].data(),
                     toks2.data() + t * 2,
                     step_pc[static_cast<std::size_t>(t)].data(),
                     cases2.data() + t * 2,
                     n_alphas.data() + t * 2);
  }
  const auto bs2 = enc2.finish_and_take();
  DirectRangeCoder dec2 = DirectRangeCoder::create_decoder(2, 64, true, bs2.data(), bs2.size(), kHt);
  std::vector<std::uint16_t> dec_toks2(12, 0u);
  std::vector<std::uint8_t> dec_cases2(12, 0u);
  for (int t = 0; t < 6; ++t) {
    dec2.decode_tok_step(step_p[static_cast<std::size_t>(t)].data(), dec_toks2.data() + t * 2);
    dec2.decode_case_step(step_pc[static_cast<std::size_t>(t)].data(), n_alphas.data() + t * 2,
                          dec_cases2.data() + t * 2);
  }
  REQUIRE(dec_toks2 == toks2);
  REQUIRE(dec_cases2 == cases2);

  // 3. Fail-closed validation: B > 255 rejected (prevents 8-bit lane_id truncation).
  require_throws([&]() { (void)DirectRangeCoder::create_encoder(256, 64, true, kHt); }, "batch_over_255");
  require_throws([&]() { (void)DirectRangeCoder::create_encoder(1, 1, true, kHt); }, "vocab_lt_2");
}

void test_weyl_a2_container_exact_reload() {
  // 1. Codebook invariants: 64 points, origin at index 0, unit-disk max norm == 1.0f.
  const WeylA2Codebook cb = ingine::wave37::build_weyl_a2_codebook_64();
  REQUIRE(cb[0][0] == 0.0f && cb[0][1] == 0.0f);
  float max_r = 0.0f;
  for (const auto& pt : cb) {
    const float r = std::sqrt(pt[0] * pt[0] + pt[1] * pt[1]);
    if (r > max_r) max_r = r;
  }
  REQUIRE(std::fabs(max_r - 1.0f) < 1e-6f);

  // 2. Pack mixed INT4 embed + Weyl-A2 3.000 bpw block linear + FP16 norm -> raw .w2 -> .w2.xz -> reload
  //    and assert bit-exact max_abs_diff == 0.0f on EVERY tensor!
  std::mt19937 rng(20261220u);
  std::normal_distribution<float> nd(0.0f, 0.25f);
  std::vector<float> w_emb(128u * 96u);
  std::vector<float> w_blk(64u * 128u);
  std::vector<float> w_norm(96u);
  for (float& x : w_emb) x = nd(rng);
  for (float& x : w_blk) x = nd(rng);
  for (float& x : w_norm) x = 1.0f + 0.05f * nd(rng);

  std::vector<float> dq_emb, dq_blk, dq_norm;
  std::vector<W2TensorEntry> entries;
  entries.push_back(ingine::wave37::make_w2_intk_entry("embed", w_emb.data(), 128, 96, 4, &dq_emb));
  entries.push_back(ingine::wave37::make_w2_weyl_a2_entry("L0.gate_proj", w_blk.data(), 64, 128, &dq_blk));
  entries.push_back(ingine::wave37::make_w2_fp16_entry("norm_f.w", w_norm.data(), {96}, &dq_norm));

  const std::vector<std::uint8_t> raw = ingine::wave37::pack_w2_raw(entries);
  const W2Container parsed = ingine::wave37::parse_w2_raw(raw.data(), raw.size());
  REQUIRE(parsed.entries.size() == 3u);

  const std::vector<float> rec_emb = ingine::wave37::dequantize_w2_entry_f32(parsed.entries[0]);
  const std::vector<float> rec_blk = ingine::wave37::dequantize_w2_entry_f32(parsed.entries[1]);
  const std::vector<float> rec_norm = ingine::wave37::dequantize_w2_entry_f32(parsed.entries[2]);
  REQUIRE(rec_emb == dq_emb);
  REQUIRE(rec_blk == dq_blk);
  REQUIRE(rec_norm == dq_norm);

  // 3. Full .w2.xz disk round-trip when liblzma.so.5 is present (verified present on Linux devbox).
  REQUIRE(ingine::wave37::xz_runtime_available());
  const std::filesystem::path tmp_path =
      std::filesystem::temp_directory_path() / "core_exp11_foldin_test.w2.xz";
  ingine::wave37::save_w2_xz_file(tmp_path, entries, 6);
  const W2Container loaded = ingine::wave37::load_w2_xz_file(tmp_path);
  std::filesystem::remove(tmp_path);
  REQUIRE(loaded.raw_sha256 == parsed.raw_sha256);
  REQUIRE(loaded.compressed_bytes > 0u && loaded.compressed_bytes < loaded.raw_bytes);
  REQUIRE(ingine::wave37::dequantize_w2_entry_f32(loaded.entries[0]) == dq_emb);
  REQUIRE(ingine::wave37::dequantize_w2_entry_f32(loaded.entries[1]) == dq_blk);
  REQUIRE(ingine::wave37::dequantize_w2_entry_f32(loaded.entries[2]) == dq_norm);

  const nlohmann::json summary = ingine::wave37::summarize_w2_container_json(loaded);
  REQUIRE(summary.at("certifies_zero_unknowns") == false);
  REQUIRE(summary.at("external_api_calls") == 0);
  REQUIRE(summary.at("inferred_model").at("V") == 128);
  REQUIRE(summary.at("inferred_model").at("d") == 96);
  REQUIRE(summary.at("inferred_model").at("n_layers") == 1);
  REQUIRE(summary.at("inferred_model").at("d_ff") == 64);

  // 4. Hostile fail-closed checks: trailing garbage, out-of-range Weyl index >= 64, corrupt XZ.
  std::vector<std::uint8_t> raw_trailing = raw;
  raw_trailing.push_back(0xAAu);
  require_throws([&]() { (void)ingine::wave37::parse_w2_raw(raw_trailing.data(), raw_trailing.size()); },
                 "trailing_bytes");

  std::vector<W2TensorEntry> bad_ix = entries;
  bad_ix[1].q_raw[0] = 64u;
  const std::vector<std::uint8_t> raw_bad_ix = ingine::wave37::pack_w2_raw(bad_ix);
  require_throws([&]() { (void)ingine::wave37::parse_w2_raw(raw_bad_ix.data(), raw_bad_ix.size()); },
                 "weyl_ix_64");

  const std::vector<std::uint8_t> bad_xz = {0x00, 0x01, 0x02, 0x03, 0x04, 0x05};
  require_throws([&]() { (void)ingine::wave37::xz_decompress_bytes(bad_xz.data(), bad_xz.size()); },
                 "bad_xz_magic");
}

}  // namespace

int main() {
  test_direct_range_coder_o1_and_full_roundtrip();
  test_weyl_a2_container_exact_reload();
  std::printf("core_exp11_foldin: ALL PASS\n");
  return 0;
}
