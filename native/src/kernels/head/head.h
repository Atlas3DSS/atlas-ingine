// Adapted from fngine (github.com/satellitedown/fngine, Apache-2.0) for ingine.
// Token selection over FP32 logits rows (vocabulary 200058): greedy argmax and engine.Engine's sampling
// (temperature, top-k, top-p, then a multinomial draw), plus the distribution and random draws the
// speculative acceptance (engine._accept) needs.
//
// Semantics (engine._probs): z = logits * (1 / temperature) (torch divides by a scalar via its reciprocal);
// top-k (k in [1, V)) keeps z >= the k-th largest z (ties kept, as masked_fill(logits < kth)); p = softmax(z);
// top-p (< 1) sorts p descending and drops every token whose exclusive cumulative probability exceeds top_p,
// then renormalises. Tokens tied with the last kept one are kept too (torch's unstable sort may split such
// ties; float ties at the boundary are the only difference). Draws use a counter-based RNG: a pure
// function of (seed, counter, row, index), so a seeded request is reproducible and graph replay is safe;
// every launcher that draws randomness uses rng.counter and then increments it.
//
// No workspace, no host synchronisation; all outputs are device memory on `stream`. Up to 8 rows, every entry
// point splits each row over multiple blocks (a few microseconds at V = 200058): on CUDA, `sample()` with
// `1 <= top_k <= 20` uses a 2-launch threshold-bounded warp shfl_up top-(k+1) fast path (with exact in-CTA
// fallback on kth-boundary ties and NaN rows), while larger top-k / top-p-only / sampling_probs select their
// threshold key digit by digit (~25 us of GPU time per row). State lives in static device memory, so calls of
// the same entry point on the same device must not run concurrently (one stream, as the Generator uses). Their
// draws match the one-CTA kernels' (more than 8 rows) for selections up to FP32 softmax summation order and FMA
// contraction near `top_p` / Gumbel boundaries.
#pragma once

#include "core/gpu_compat.h"

#include <cstdint>

namespace ingine::kernels::head {

struct SamplerRng {
  std::uint64_t seed = 0;
  std::uint64_t counter = 0;
};

struct BannedTokens {
  static constexpr int kMax = 16;
  int count = 0;
  std::int32_t ids[kMax] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
};

struct SamplingParams {
  float temperature = 1.0f;  // <= 0: greedy (sample() = argmax)
  int top_k = 0;             // <= 0 or >= V: disabled
  float top_p = 1.0f;        // >= 1: disabled
  BannedTokens banned{};     // token ids masked to -inf before selection/softmax
};

// out[r] = first index of the maximum of row r (torch.argmax). logits fp32 [rows, stride], V <= stride.
void argmax(const float* logits, int rows, int V, std::int64_t stride, std::int32_t* out, cudaStream_t stream,
            const BannedTokens& banned = {});

// probs[r, v] = engine._probs(logits[r], params) (requires temperature > 0); probs fp32 [rows, V].
void sampling_probs(const float* logits, int rows, int V, std::int64_t stride, const SamplingParams& params,
                    float* probs, cudaStream_t stream);

// out[r] = one draw from engine._probs(logits[r]) (Gumbel-max over the kept tokens); temperature <= 0: argmax.
void sample(const float* logits, int rows, int V, std::int64_t stride, const SamplingParams& params,
            SamplerRng& rng, std::int32_t* out, cudaStream_t stream);

// out[r] = one draw from the non-negative weights probs[r] (torch.multinomial of the normalised row;
// an all-zero row gives 0).
void sample_from_probs(const float* probs, int rows, int V, std::int64_t stride, SamplerRng& rng,
                       std::int32_t* out, cudaStream_t stream);

// out[i] = uniform in [0, 1), i < n (24-bit resolution, like torch.rand for FP32).
void uniform(int n, SamplerRng& rng, float* out, cudaStream_t stream);

// Copies one FP32 logits row [V] into dst [V], setting disallowed tokens (bit v == 0 in packed
// uint32_t bitmask `mask`) to -INFINITY. src and dst may alias.
void apply_bitmask(const float* src, const std::uint32_t* mask, int V, float* dst, cudaStream_t stream);

}  // namespace ingine::kernels::head
