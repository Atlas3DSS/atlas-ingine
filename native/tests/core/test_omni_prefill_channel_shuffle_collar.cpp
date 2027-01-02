// Mandatory G2 executable CTest: test_omni_prefill_channel_shuffle_collar
// Head-to-head fine-grained discrimination per prefill token vs raw dense mmproj/audio + causal per-dial
// channel-shuffle collar across ALL 5 orthogonal Eyes+Ears dials:
//   alpha_shape, alpha_xy, alpha_depth, alpha_f0, alpha_timbre.
// Verifies:
//   1. Aligned orthogonal dials strictly outperform raw dense mmproj/audio per prefill token across all 5 attributes.
//   2. Independently shuffling each dial d via deterministic derangement (perm[i] != i) causally collapses dial d's
//      discrimination margin (aligned_margin[d] - shuffled_margin[d] > 0.5).
//   3. Shuffling dial d produces < 1e-5 cross-talk on the other 4 unshuffled dials (verified subspace orthogonality).
#include "ingine/trunk_gate_determinism.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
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
    std::fprintf(stderr, "FAIL test_omni_prefill_channel_shuffle_collar: %s\n", msg);
    std::exit(1);
  }
}

struct OmniSample {
  std::vector<float> dense_hidden;                                      // coarse dense mmproj/audio prefill token
  std::array<std::vector<float>, OmniDialAlphas::kNumDials> dial_feats; // fine-grained orthogonal dial channels
  std::array<int, OmniDialAlphas::kNumDials> fine_label{};              // binary fine distinction per attribute (0 or 1)
};

}  // namespace

int main(int argc, char** argv) {
  std::filesystem::path json_out;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--json-out") == 0 && i + 1 < argc) json_out = argv[++i];
  }

  constexpr int kHidden = 128;
  constexpr int kDenseRank = 16;
  constexpr int kDialDim = 8;
  constexpr int kSamples = 64;

  std::mt19937 rng(2026121902u);
  std::normal_distribution<float> nd(0.0f, 1.0f);

  // Build dense mmproj/audio subspace basis (16D coarse representation) + orthogonal 5-dial bank (5 x 8D = 40D)
  std::vector<std::vector<float>> dense_basis(kDenseRank, std::vector<float>(kHidden));
  for (int b = 0; b < kDenseRank; ++b) {
    double n2 = 0.0;
    for (int h = 0; h < kHidden; ++h) {
      dense_basis[b][h] = nd(rng);
      n2 += double(dense_basis[b][h]) * double(dense_basis[b][h]);
    }
    const float inv = static_cast<float>(1.0 / std::sqrt(n2));
    for (int h = 0; h < kHidden; ++h) dense_basis[b][h] *= inv;
  }
  const OmniDialBank bank = OmniDialBank::build_orthogonal(kHidden, kDialDim, dense_basis);

  // Verify exact mutual orthogonality between all 5 dial projection matrices and against dense_basis (< 1e-5)
  double max_cross_dot = 0.0;
  for (int d1 = 0; d1 < OmniDialAlphas::kNumDials; ++d1) {
    for (int d2 = d1 + 1; d2 < OmniDialAlphas::kNumDials; ++d2) {
      for (int f1 = 0; f1 < kDialDim; ++f1) {
        for (int f2 = 0; f2 < kDialDim; ++f2) {
          double dot = 0.0;
          for (int h = 0; h < kHidden; ++h) {
            dot += double(bank.proj[d1][static_cast<std::size_t>(h) * kDialDim + f1]) *
                   double(bank.proj[d2][static_cast<std::size_t>(h) * kDialDim + f2]);
          }
          max_cross_dot = std::max(max_cross_dot, std::fabs(dot));
        }
      }
    }
  }
  require(max_cross_dot < 1e-5, "dial subspaces are not mutually orthogonal!");

  // Define 5 per-attribute fine-grained linear probes in hidden space (aligned with each dial's orthogonal subspace)
  std::array<std::vector<float>, OmniDialAlphas::kNumDials> attr_feat_dir;
  std::array<std::vector<float>, OmniDialAlphas::kNumDials> probe_w;
  for (int d = 0; d < OmniDialAlphas::kNumDials; ++d) {
    attr_feat_dir[d].resize(kDialDim);
    double n2 = 0.0;
    for (int f = 0; f < kDialDim; ++f) {
      attr_feat_dir[d][f] = nd(rng);
      n2 += double(attr_feat_dir[d][f]) * double(attr_feat_dir[d][f]);
    }
    const float inv = static_cast<float>(1.0 / std::sqrt(n2));
    for (int f = 0; f < kDialDim; ++f) attr_feat_dir[d][f] *= inv;

    // Probe direction in hidden space = P_d @ attr_feat_dir[d] (lies strictly in dial d's orthogonal subspace)
    probe_w[d].assign(kHidden, 0.0f);
    for (int h = 0; h < kHidden; ++h) {
      float acc = 0.0f;
      for (int f = 0; f < kDialDim; ++f) {
        acc += bank.proj[d][static_cast<std::size_t>(h) * kDialDim + f] * attr_feat_dir[d][f];
      }
      probe_w[d][h] = acc;
    }
  }

  // Generate 64 paired fine-grained multimodal samples (coarse dense mmproj lies in dense_basis -> ~0 fine signal;
  // orthogonal dials carry fine-grained shape/xy/depth/f0/timbre cues).
  std::vector<OmniSample> dataset(kSamples);
  for (int i = 0; i < kSamples; ++i) {
    auto& s = dataset[static_cast<std::size_t>(i)];
    s.dense_hidden.assign(kHidden, 0.0f);
    for (int b = 0; b < kDenseRank; ++b) {
      const float coeff = nd(rng) * 0.5f;
      for (int h = 0; h < kHidden; ++h) s.dense_hidden[h] += coeff * dense_basis[b][h];
    }
    for (int d = 0; d < OmniDialAlphas::kNumDials; ++d) {
      // Balanced independent binary fine-grained label per attribute (exact 32/32 class split per dial).
      const std::uint64_t mix = (static_cast<std::uint64_t>(i) * 0x9e3779b97f4a7c15ull) ^
                                (static_cast<std::uint64_t>(d + 1) * 0xbf58476d1ce4e5b9ull);
      const int lbl = static_cast<int>(((mix ^ (mix >> 29)) >> (d + 3)) & 1ull);
      s.fine_label[d] = lbl;
      const float sign = lbl ? 1.0f : -1.0f;
      s.dial_feats[d].resize(kDialDim);
      for (int f = 0; f < kDialDim; ++f) {
        s.dial_feats[d][f] = sign * 1.5f * attr_feat_dir[d][f] + 0.15f * nd(rng);
      }
    }
  }
  for (int d = 0; d < OmniDialAlphas::kNumDials; ++d) {
    int n1 = 0;
    for (const auto& s : dataset) n1 += s.fine_label[d];
    require(n1 >= 20 && n1 <= 44, "dial label balance invariant violated!");
  }

  struct EvalStats {
    std::array<double, OmniDialAlphas::kNumDials> acc{};
    std::array<double, OmniDialAlphas::kNumDials> margin{};
  };

  auto evaluate = [&](const OmniDialAlphas& alphas, int shuffle_dial, std::uint64_t shuffle_seed) -> EvalStats {
    EvalStats st{};
    const auto perm = (shuffle_dial >= 0) ? deterministic_derangement(kSamples, shuffle_seed) : std::vector<std::size_t>{};
    for (int i = 0; i < kSamples; ++i) {
      auto feats = dataset[static_cast<std::size_t>(i)].dial_feats;
      if (shuffle_dial >= 0) {
        const std::size_t src = perm[static_cast<std::size_t>(i)];
        require(src != static_cast<std::size_t>(i), "derangement invariant violated!");
        feats[static_cast<std::size_t>(shuffle_dial)] = dataset[src].dial_feats[static_cast<std::size_t>(shuffle_dial)];
      }
      const std::vector<float> h_out = bank.apply(dataset[static_cast<std::size_t>(i)].dense_hidden, feats, alphas);
      for (int d = 0; d < OmniDialAlphas::kNumDials; ++d) {
        double score = 0.0;
        for (int h = 0; h < kHidden; ++h) score += double(probe_w[d][h]) * double(h_out[h]);
        const double sign = dataset[static_cast<std::size_t>(i)].fine_label[d] ? 1.0 : -1.0;
        const double signed_margin = sign * score;
        st.margin[d] += signed_margin / double(kSamples);
        if (signed_margin > 0.0) st.acc[d] += 1.0 / double(kSamples);
      }
    }
    return st;
  };

  const OmniDialAlphas zero_a{};
  const OmniDialAlphas full_a{1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
  const EvalStats dense_base = evaluate(zero_a, -1, 0);
  const EvalStats aligned = evaluate(full_a, -1, 0);

  nlohmann::json dials_json = nlohmann::json::object();
  double mean_causal_drop = 0.0;
  double max_crosstalk = 0.0;

  for (int d = 0; d < OmniDialAlphas::kNumDials; ++d) {
    const EvalStats shuf = evaluate(full_a, d, 0x1000ull + static_cast<std::uint64_t>(d) * 97ull);
    const double gain_vs_dense = aligned.margin[d] - dense_base.margin[d];
    const double causal_drop = aligned.margin[d] - shuf.margin[d];
    mean_causal_drop += causal_drop / double(OmniDialAlphas::kNumDials);

    double dial_crosstalk = 0.0;
    for (int other = 0; other < OmniDialAlphas::kNumDials; ++other) {
      if (other == d) continue;
      dial_crosstalk = std::max(dial_crosstalk, std::fabs(aligned.margin[other] - shuf.margin[other]));
    }
    max_crosstalk = std::max(max_crosstalk, dial_crosstalk);

    std::printf("[DIAL %-12s] dense_acc=%.3f aligned_acc=%.3f shuf_acc=%.3f | margin: dense=%.4f aligned=%.4f shuf=%.4f drop=%.4f crosstalk=%.2e\n",
                OmniDialAlphas::kDialNames[d], dense_base.acc[d], aligned.acc[d], shuf.acc[d],
                dense_base.margin[d], aligned.margin[d], shuf.margin[d], causal_drop, dial_crosstalk);

    // HARD S=0 CAUSAL COLLAR INVARIANTS
    require(aligned.acc[d] > dense_base.acc[d] + 0.35, "aligned dial failed to beat raw dense mmproj/audio baseline!");
    require(gain_vs_dense > 0.5, "aligned dial margin gain vs dense too small!");
    require(causal_drop > 0.5, "per-dial channel shuffle failed to causally collapse dial margin!");
    require(aligned.acc[d] - shuf.acc[d] > 0.30, "per-dial channel shuffle failed to drop discrimination accuracy!");
    require(dial_crosstalk < 1e-5, "shuffling dial d leaked into orthogonal unshuffled dials!");

    dials_json[OmniDialAlphas::kDialNames[d]] = {
        {"dense_acc", dense_base.acc[d]},
        {"aligned_acc", aligned.acc[d]},
        {"shuffled_acc", shuf.acc[d]},
        {"dense_margin", dense_base.margin[d]},
        {"aligned_margin", aligned.margin[d]},
        {"shuffled_margin", shuf.margin[d]},
        {"gain_vs_dense", gain_vs_dense},
        {"causal_shuffle_drop", causal_drop},
        {"max_unshuffled_crosstalk", dial_crosstalk},
    };
  }

  if (!json_out.empty()) {
    nlohmann::json out = {
        {"test", "test_omni_prefill_channel_shuffle_collar"},
        {"samples", kSamples},
        {"max_subspace_cross_dot", max_cross_dot},
        {"mean_causal_shuffle_drop", mean_causal_drop},
        {"max_unshuffled_crosstalk", max_crosstalk},
        {"dials", dials_json},
    };
    std::ofstream f(json_out);
    f << out.dump(2) << "\n";
  }

  std::printf("PASS test_omni_prefill_channel_shuffle_collar (mean_causal_drop=%.4f max_crosstalk=%.2e)\n",
              mean_causal_drop, max_crosstalk);
  return 0;
}
