// Deterministic G0..G2 runtime primitives for atlas-ingine:
//   - Canonical output_tokens_sha256 (FIPS 180-4 SHA-256 over little-endian int32 token IDs)
//   - LogicalTickCommitBarrier: arrival-order-independent canonical (logical_tick, session_id, expert_id)
//     commit & fixed-order FP32 reduction across all placement tiers & scheduler policies
//   - OmniPrefillDials: reversible orthogonal Eyes+Ears prefill conditioning dials
//     (alpha_shape, alpha_xy, alpha_depth, alpha_f0, alpha_timbre) with exact 0-ULP alpha=0 invariance
//     and deterministic per-dial derangement shuffling for causal collar verification.
// Strictly CUDA-free C++20 header.
#pragma once

#include "core/sha256.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ingine::trunk_gate {

enum class PlacementTier : std::uint8_t {
  SingleVramHot = 0,
  DualVramHot = 1,
  VramPinnedRam = 2,
  VramRamNvmeMmap = 3,
};

inline const char* to_string(PlacementTier t) noexcept {
  switch (t) {
    case PlacementTier::SingleVramHot: return "single_vram_hot";
    case PlacementTier::DualVramHot: return "dual_vram_hot";
    case PlacementTier::VramPinnedRam: return "vram_pinned_ram";
    case PlacementTier::VramRamNvmeMmap: return "vram_ram_nvme_mmap";
  }
  return "single_vram_hot";
}

enum class SchedulerPolicy : std::uint8_t {
  NaiveFifo = 0,
  TrunkAwareSticky = 1,
  PinnedRamAsyncPrefetch = 2,
  KvLeaseHold = 3,
  NvmeRamVramSlabStream = 4,
};

inline const char* to_string(SchedulerPolicy p) noexcept {
  switch (p) {
    case SchedulerPolicy::NaiveFifo: return "naive_fifo";
    case SchedulerPolicy::TrunkAwareSticky: return "trunk_aware_sticky";
    case SchedulerPolicy::PinnedRamAsyncPrefetch: return "pinned_ram_async_prefetch";
    case SchedulerPolicy::KvLeaseHold: return "kv_lease_hold";
    case SchedulerPolicy::NvmeRamVramSlabStream: return "nvme_ram_vram_slab_stream";
  }
  return "naive_fifo";
}

// Canonical little-endian SHA-256 over int32 token IDs (matches Python struct.pack("<" + "i"*N, *toks)).
inline std::string sha256_token_ids(std::span<const std::int32_t> tokens) {
  ingine::Sha256 h;
  for (std::int32_t id : tokens) {
    const std::uint32_t u = static_cast<std::uint32_t>(id);
    const std::uint8_t le[4] = {
        static_cast<std::uint8_t>(u & 0xFFu),
        static_cast<std::uint8_t>((u >> 8) & 0xFFu),
        static_cast<std::uint8_t>((u >> 16) & 0xFFu),
        static_cast<std::uint8_t>((u >> 24) & 0xFFu),
    };
    h.update(le, 4);
  }
  return ingine::sha256_hex(h.finish());
}

// ---- Logical-Tick Commit Barrier & Deterministic Scheduler Planning ---------------------------------------------

struct ScheduledDecodeItem {
  int arrival_index = 0;   // physical arrival order (must NOT affect committed outputs)
  int session_id = 0;      // canonical logical session ID
  int logical_tick = 0;    // canonical step index within the trace
  int trunk_id = 0;        // 0 = dense trunk, 1 = cleaved MoE trunk
  bool is_moe = false;
  int kv_lease_group = 0;
};

struct CommittedDecodeResult {
  int session_id = 0;
  int logical_tick = 0;
  std::int32_t token_id = 0;
  double latency_ms = 0.0;
  double swap_stall_ms = 0.0;
};

class LogicalTickCommitBarrier {
 public:
  // Plan physical execution order according to `policy` while preserving every item's logical identity.
  static std::vector<ScheduledDecodeItem> plan_execution_order(SchedulerPolicy policy,
                                                               std::span<const ScheduledDecodeItem> arrivals) {
    std::vector<ScheduledDecodeItem> order(arrivals.begin(), arrivals.end());
    switch (policy) {
      case SchedulerPolicy::NaiveFifo:
        // Strictly execute in physical arrival order (maximizes trunk thrashing on interleaved traces).
        break;
      case SchedulerPolicy::TrunkAwareSticky:
        // Group consecutive work by trunk_id (Dense vs Cleaved-MoE) to eliminate redundant trunk swaps.
        std::stable_sort(order.begin(), order.end(), [](const ScheduledDecodeItem& a, const ScheduledDecodeItem& b) {
          if (a.trunk_id != b.trunk_id) return a.trunk_id < b.trunk_id;
          if (a.logical_tick != b.logical_tick) return a.logical_tick < b.logical_tick;
          return a.session_id < b.session_id;
        });
        break;
      case SchedulerPolicy::PinnedRamAsyncPrefetch:
        // Sort by (trunk_id, session_id, logical_tick) so async prefetch predicts the next resident expert/slab.
        std::stable_sort(order.begin(), order.end(), [](const ScheduledDecodeItem& a, const ScheduledDecodeItem& b) {
          if (a.trunk_id != b.trunk_id) return a.trunk_id < b.trunk_id;
          if (a.session_id != b.session_id) return a.session_id < b.session_id;
          return a.logical_tick < b.logical_tick;
        });
        break;
      case SchedulerPolicy::KvLeaseHold:
        // Keep active KV lease group pinned in VRAM across consecutive ticks before releasing.
        std::stable_sort(order.begin(), order.end(), [](const ScheduledDecodeItem& a, const ScheduledDecodeItem& b) {
          if (a.kv_lease_group != b.kv_lease_group) return a.kv_lease_group < b.kv_lease_group;
          if (a.trunk_id != b.trunk_id) return a.trunk_id < b.trunk_id;
          if (a.logical_tick != b.logical_tick) return a.logical_tick < b.logical_tick;
          return a.session_id < b.session_id;
        });
        break;
      case SchedulerPolicy::NvmeRamVramSlabStream:
        // Reverse-interleave by logical_tick then trunk_id to stress cold NVMe slab streaming under canonical commit.
        std::stable_sort(order.begin(), order.end(), [](const ScheduledDecodeItem& a, const ScheduledDecodeItem& b) {
          if (a.logical_tick != b.logical_tick) return a.logical_tick > b.logical_tick;
          if (a.trunk_id != b.trunk_id) return a.trunk_id < b.trunk_id;
          return a.session_id < b.session_id;
        });
        break;
    }
    return order;
  }

  // Canonical fixed-order FP32 MoE expert reduction: sorts active experts by ascending expert_id BEFORE summing,
  // guaranteeing 0-ULP bit-identical hidden states regardless of which expert finished DMA/compute first.
  static void commit_canonical_moe_reduction(std::span<const int> expert_ids, std::span<const float> expert_weights,
                                             const std::vector<std::vector<float>>& expert_outputs,
                                             std::vector<float>& out_hidden) {
    const std::size_t k = expert_ids.size();
    if (k == 0 || expert_weights.size() != k || expert_outputs.size() != k) {
      throw std::invalid_argument("commit_canonical_moe_reduction: mismatched active expert inputs");
    }
    const std::size_t H = expert_outputs[0].size();
    std::vector<std::size_t> perm(k);
    std::iota(perm.begin(), perm.end(), 0u);
    std::sort(perm.begin(), perm.end(), [&](std::size_t a, std::size_t b) {
      if (expert_ids[a] != expert_ids[b]) return expert_ids[a] < expert_ids[b];
      return a < b;
    });
    out_hidden.assign(H, 0.0f);
    for (std::size_t idx : perm) {
      const float w = expert_weights[idx];
      const auto& eo = expert_outputs[idx];
      if (eo.size() != H) throw std::invalid_argument("commit_canonical_moe_reduction: hidden dim mismatch");
      for (std::size_t c = 0; c < H; ++c) {
        out_hidden[c] += w * eo[c];
      }
    }
  }

  // Commit execution results strictly in canonical (logical_tick, session_id) order and emit canonical token stream.
  static std::vector<std::int32_t> commit_canonical_tokens(std::vector<CommittedDecodeResult> results) {
    std::sort(results.begin(), results.end(), [](const CommittedDecodeResult& a, const CommittedDecodeResult& b) {
      if (a.logical_tick != b.logical_tick) return a.logical_tick < b.logical_tick;
      return a.session_id < b.session_id;
    });
    std::vector<std::int32_t> out;
    out.reserve(results.size());
    for (const auto& r : results) out.push_back(r.token_id);
    return out;
  }

  static double percentile(std::vector<double> vals, double q) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const double idx = std::clamp(q, 0.0, 1.0) * double(vals.size() - 1u);
    const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
    const std::size_t hi = std::min(vals.size() - 1u, lo + 1u);
    const double frac = idx - double(lo);
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
  }
};

// ---- Reversible Orthogonal Omni-Modal Prefill Alpha-Dials (Eyes + Ears, G2) -------------------------------------

struct OmniDialAlphas {
  static constexpr int kNumDials = 5;
  static constexpr std::array<const char*, kNumDials> kDialNames = {
      "alpha_shape", "alpha_xy", "alpha_depth", "alpha_f0", "alpha_timbre"};

  float alpha_shape = 0.0f;
  float alpha_xy = 0.0f;
  float alpha_depth = 0.0f;
  float alpha_f0 = 0.0f;
  float alpha_timbre = 0.0f;

  [[nodiscard]] std::array<float, kNumDials> as_array() const noexcept {
    return {alpha_shape, alpha_xy, alpha_depth, alpha_f0, alpha_timbre};
  }
  [[nodiscard]] bool all_zero() const noexcept {
    return alpha_shape == 0.0f && alpha_xy == 0.0f && alpha_depth == 0.0f && alpha_f0 == 0.0f && alpha_timbre == 0.0f;
  }
};

struct OmniDialBank {
  int hidden_dim = 0;
  int dial_feat_dim = 0;
  // 5 orthogonal projection matrices P_d [hidden_dim, dial_feat_dim], each column orthonormal and mutually
  // orthogonal both across the 5 dials AND against the dense mmproj/audio subspace basis.
  std::array<std::vector<float>, OmniDialAlphas::kNumDials> proj;

  // Build deterministic orthonormal dial projections in the orthogonal complement of `dense_basis`
  // (`dense_basis` has `dense_rank` row-major vectors of length `hidden_dim`).
  static OmniDialBank build_orthogonal(int hidden_dim, int dial_feat_dim,
                                       const std::vector<std::vector<float>>& dense_basis) {
    const int needed = static_cast<int>(dense_basis.size()) + OmniDialAlphas::kNumDials * dial_feat_dim;
    if (hidden_dim < needed) {
      throw std::invalid_argument("OmniDialBank::build_orthogonal: hidden_dim too small for orthogonal complement");
    }
    // Modified Gram-Schmidt in FP64 over dense_basis followed by canonical unit vectors to extract exact
    // orthonormal complement basis vectors with <1e-6 cross-talk.
    std::vector<std::vector<double>> basis;
    basis.reserve(static_cast<std::size_t>(needed));
    auto add_vec = [&](std::vector<double> v) -> bool {
      for (const auto& b : basis) {
        double dot = 0.0;
        for (int i = 0; i < hidden_dim; ++i) dot += v[static_cast<std::size_t>(i)] * b[static_cast<std::size_t>(i)];
        for (int i = 0; i < hidden_dim; ++i) v[static_cast<std::size_t>(i)] -= dot * b[static_cast<std::size_t>(i)];
      }
      double norm2 = 0.0;
      for (double x : v) norm2 += x * x;
      if (norm2 < 1e-10) return false;
      const double inv = 1.0 / std::sqrt(norm2);
      for (double& x : v) x *= inv;
      basis.push_back(std::move(v));
      return true;
    };
    for (const auto& dv : dense_basis) {
      std::vector<double> d64(static_cast<std::size_t>(hidden_dim));
      for (int i = 0; i < hidden_dim; ++i) d64[static_cast<std::size_t>(i)] = double(dv[static_cast<std::size_t>(i)]);
      (void)add_vec(std::move(d64));
    }
    const std::size_t comp_start = basis.size();
    const std::size_t want_comp = static_cast<std::size_t>(OmniDialAlphas::kNumDials * dial_feat_dim);
    // Deterministic pseudo-random candidate directions via SplitMix64 (spread across all hidden coordinates)
    std::uint64_t rng = 0x9e3779b97f4a7c15ull;
    auto next_f64 = [&]() {
      rng += 0x9e3779b97f4a7c15ull;
      std::uint64_t z = rng;
      z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
      z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
      z = z ^ (z >> 31);
      return (double(z >> 11) * (1.0 / double(1ull << 53))) * 2.0 - 1.0;
    };
    while (basis.size() - comp_start < want_comp) {
      std::vector<double> cand(static_cast<std::size_t>(hidden_dim));
      for (int i = 0; i < hidden_dim; ++i) cand[static_cast<std::size_t>(i)] = next_f64();
      (void)add_vec(std::move(cand));
    }

    OmniDialBank bank;
    bank.hidden_dim = hidden_dim;
    bank.dial_feat_dim = dial_feat_dim;
    for (int d = 0; d < OmniDialAlphas::kNumDials; ++d) {
      bank.proj[static_cast<std::size_t>(d)].assign(static_cast<std::size_t>(hidden_dim) * dial_feat_dim, 0.0f);
      for (int f = 0; f < dial_feat_dim; ++f) {
        const auto& col = basis[comp_start + static_cast<std::size_t>(d * dial_feat_dim + f)];
        for (int h = 0; h < hidden_dim; ++h) {
          bank.proj[static_cast<std::size_t>(d)][static_cast<std::size_t>(h) * dial_feat_dim + f] =
              static_cast<float>(col[static_cast<std::size_t>(h)]);
        }
      }
    }
    return bank;
  }

  // Apply reversible orthogonal omni-modal prefill dials to `base_dense_hidden` [hidden_dim].
  // HARD INVARIANT: when alphas.all_zero() == true, returns BIT-EXACT copy of base_dense_hidden (0-ULP, zero FMA).
  [[nodiscard]] std::vector<float> apply(
      std::span<const float> base_dense_hidden,
      const std::array<std::vector<float>, OmniDialAlphas::kNumDials>& dial_feats,
      const OmniDialAlphas& alphas) const {
    if (static_cast<int>(base_dense_hidden.size()) != hidden_dim) {
      throw std::invalid_argument("OmniDialBank::apply: hidden_dim mismatch");
    }
    std::vector<float> out(base_dense_hidden.begin(), base_dense_hidden.end());
    if (alphas.all_zero()) return out;  // Exact 0-ULP zero-regression floor

    const auto a = alphas.as_array();
    for (int d = 0; d < OmniDialAlphas::kNumDials; ++d) {
      if (a[static_cast<std::size_t>(d)] == 0.0f) continue;
      const auto& feat = dial_feats[static_cast<std::size_t>(d)];
      if (static_cast<int>(feat.size()) != dial_feat_dim) {
        throw std::invalid_argument("OmniDialBank::apply: dial_feat_dim mismatch");
      }
      const auto& P = proj[static_cast<std::size_t>(d)];
      const float alpha = a[static_cast<std::size_t>(d)];
      for (int h = 0; h < hidden_dim; ++h) {
        float acc = 0.0f;
        const float* pr = P.data() + static_cast<std::size_t>(h) * dial_feat_dim;
        for (int f = 0; f < dial_feat_dim; ++f) acc += pr[f] * feat[static_cast<std::size_t>(f)];
        out[static_cast<std::size_t>(h)] += alpha * acc;
      }
    }
    return out;
  }
};

// Deterministic SplitMix64 derangement (perm[i] != i for every i when n >= 2) for causal channel-shuffle collars.
inline std::vector<std::size_t> deterministic_derangement(std::size_t n, std::uint64_t seed) {
  std::vector<std::size_t> p(n);
  std::iota(p.begin(), p.end(), 0u);
  if (n < 2) return p;
  std::uint64_t s = seed ^ 0x6a09e667f3bcc908ull;
  auto next_u64 = [&]() {
    s += 0x9e3779b97f4a7c15ull;
    std::uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  };
  // Sattolo's algorithm generates a uniform single-cycle derangement (guaranteed perm[i] != i for ALL i).
  for (std::size_t i = n - 1u; i > 0u; --i) {
    const std::size_t j = static_cast<std::size_t>(next_u64() % i);
    std::swap(p[i], p[j]);
  }
  return p;
}

}  // namespace ingine::trunk_gate
