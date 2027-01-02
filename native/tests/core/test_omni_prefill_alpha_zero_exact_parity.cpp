// Mandatory G2 executable CTest: test_omni_prefill_alpha_zero_exact_parity
// Asserts that setting alpha=0 on ALL 5 reversible orthogonal omni-modal prefill dials
// (alpha_shape, alpha_xy, alpha_depth, alpha_f0, alpha_timbre) recovers BIT-EXACT (0-ULP, memcmp == 0)
// raw dense mmproj/audio logits and identical output_tokens_sha256 (0 regression floor), even under extreme
// dial feature magnitudes, while non-zero alpha on each dial produces a finite measurable shift.
#include "ingine/trunk_gate_determinism.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <vector>

namespace {

using namespace ingine::trunk_gate;

void require(bool ok, const char* msg) {
  if (!ok) {
    std::fprintf(stderr, "FAIL test_omni_prefill_alpha_zero_exact_parity: %s\n", msg);
    std::exit(1);
  }
}

std::vector<float> matvec(const std::vector<float>& w, const std::vector<float>& x, int rows, int cols) {
  std::vector<float> y(static_cast<std::size_t>(rows), 0.0f);
  for (int r = 0; r < rows; ++r) {
    float acc = 0.0f;
    const float* wr = w.data() + static_cast<std::size_t>(r) * cols;
    for (int c = 0; c < cols; ++c) acc += wr[c] * x[static_cast<std::size_t>(c)];
    y[static_cast<std::size_t>(r)] = acc;
  }
  return y;
}

}  // namespace

int main(int argc, char** argv) {
  std::filesystem::path json_out;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--json-out") == 0 && i + 1 < argc) json_out = argv[++i];
  }

  constexpr int kHidden = 128;
  constexpr int kVisIn = 64;
  constexpr int kAudIn = 32;
  constexpr int kVocab = 128;
  constexpr int kDialDim = 8;
  constexpr int kSamples = 32;

  std::mt19937 rng(20261219u);
  std::normal_distribution<float> nd(0.0f, 0.1f);
  auto rand_vec = [&](std::size_t n) {
    std::vector<float> v(n);
    for (float& x : v) x = nd(rng);
    return v;
  };

  // Dense mmproj (vis -> hidden) + dense audio projector (aud -> hidden) + LM head (hidden -> vocab)
  const std::vector<float> w_mmproj = rand_vec(static_cast<std::size_t>(kHidden) * kVisIn);
  const std::vector<float> w_audproj = rand_vec(static_cast<std::size_t>(kHidden) * kAudIn);
  const std::vector<float> w_lm_head = rand_vec(static_cast<std::size_t>(kVocab) * kHidden);

  // Extract 16-dim dense subspace basis for exact Gram-Schmidt orthogonal complement
  std::vector<std::vector<float>> dense_basis(16, std::vector<float>(kHidden));
  for (int b = 0; b < 16; ++b) {
    for (int h = 0; h < kHidden; ++h) dense_basis[b][h] = w_mmproj[static_cast<std::size_t>(h) * kVisIn + b];
  }
  const OmniDialBank bank = OmniDialBank::build_orthogonal(kHidden, kDialDim, dense_basis);

  std::vector<std::int32_t> raw_tokens, alpha0_tokens;
  double max_abs_diff = 0.0;
  bool all_zero_ulp = true;

  const OmniDialAlphas zero_alphas{};
  require(zero_alphas.all_zero(), "default OmniDialAlphas must be all zero");

  for (int s = 0; s < kSamples; ++s) {
    const std::vector<float> vis = rand_vec(kVisIn);
    const std::vector<float> aud = rand_vec(kAudIn);
    const std::vector<float> h_vis = matvec(w_mmproj, vis, kHidden, kVisIn);
    const std::vector<float> h_aud = matvec(w_audproj, aud, kHidden, kAudIn);
    std::vector<float> h_dense(kHidden);
    for (int h = 0; h < kHidden; ++h) h_dense[h] = h_vis[h] + h_aud[h];

    // Deliberately inject extreme non-zero dial features (scale 1e3) to prove alpha=0 completely isolates them
    std::array<std::vector<float>, OmniDialAlphas::kNumDials> dial_feats;
    for (int d = 0; d < OmniDialAlphas::kNumDials; ++d) {
      dial_feats[static_cast<std::size_t>(d)] = rand_vec(kDialDim);
      for (float& v : dial_feats[static_cast<std::size_t>(d)]) v *= 1000.0f;
    }

    const std::vector<float> h_alpha0 = bank.apply(h_dense, dial_feats, zero_alphas);
    require(std::memcmp(h_dense.data(), h_alpha0.data(), kHidden * sizeof(float)) == 0,
            "alpha=0 prefill hidden state must be 0-ULP bit-exact!");

    const std::vector<float> raw_logits = matvec(w_lm_head, h_dense, kVocab, kHidden);
    const std::vector<float> a0_logits = matvec(w_lm_head, h_alpha0, kVocab, kHidden);
    if (std::memcmp(raw_logits.data(), a0_logits.data(), kVocab * sizeof(float)) != 0) all_zero_ulp = false;
    for (int v = 0; v < kVocab; ++v) {
      max_abs_diff = std::max(max_abs_diff, std::fabs(double(raw_logits[v]) - double(a0_logits[v])));
    }

    int best_raw = 0, best_a0 = 0;
    for (int v = 1; v < kVocab; ++v) {
      if (raw_logits[v] > raw_logits[best_raw]) best_raw = v;
      if (a0_logits[v] > a0_logits[best_a0]) best_a0 = v;
    }
    raw_tokens.push_back(best_raw);
    alpha0_tokens.push_back(best_a0);

    // Live-wiring verification on sample 0: each individual dial with alpha=0.05 MUST produce a non-zero finite shift
    if (s == 0) {
      for (int d = 0; d < OmniDialAlphas::kNumDials; ++d) {
        OmniDialAlphas single{};
        if (d == 0) single.alpha_shape = 0.05f;
        if (d == 1) single.alpha_xy = 0.05f;
        if (d == 2) single.alpha_depth = 0.05f;
        if (d == 3) single.alpha_f0 = 0.05f;
        if (d == 4) single.alpha_timbre = 0.05f;
        const std::vector<float> h_d = bank.apply(h_dense, dial_feats, single);
        const std::vector<float> l_d = matvec(w_lm_head, h_d, kVocab, kHidden);
        double dmax = 0.0;
        for (int v = 0; v < kVocab; ++v) {
          require(std::isfinite(l_d[v]), "non-finite logit on active dial");
          dmax = std::max(dmax, std::fabs(double(l_d[v]) - double(raw_logits[v])));
        }
        require(dmax > 1e-3, "active dial produced zero shift (dial not wired!)");
      }
    }
  }

  const std::string raw_sha = sha256_token_ids(raw_tokens);
  const std::string a0_sha = sha256_token_ids(alpha0_tokens);
  require(all_zero_ulp && max_abs_diff == 0.0, "alpha=0 failed 0-ULP exact logit parity!");
  require(raw_sha == a0_sha, "alpha=0 output_tokens_sha256 mismatch!");

  std::printf("[OMNI-ALPHA0] samples=%d zero_ulp=%d max_abs_diff=%.6e active_dials_wired=5/5 sha256=%s\n",
              kSamples, int(all_zero_ulp), max_abs_diff, raw_sha.c_str());

  if (!json_out.empty()) {
    nlohmann::json out = {
        {"test", "test_omni_prefill_alpha_zero_exact_parity"},
        {"samples", kSamples},
        {"zero_ulp_exact_parity", all_zero_ulp},
        {"max_abs_logit_diff", max_abs_diff},
        {"active_dials_wired", 5},
        {"output_tokens_sha256", raw_sha},
    };
    std::ofstream f(json_out);
    f << out.dump(2) << "\n";
  }

  std::printf("PASS test_omni_prefill_alpha_zero_exact_parity\n");
  return 0;
}
