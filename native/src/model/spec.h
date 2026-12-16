// DSpark speculative decoding loop: C++ port of engine.Engine._generate_spec / _accept / _rollback.
//
// Per round: the drafter proposes 7 tokens after the anchor (the last sampled, not yet processed token at
// position P); only the leading drafts whose confidence (max softmax probability) exceeds
// options.spec_threshold are verified, in the smallest verify width of {2, 4, 8} holding anchor + them; the
// verify call runs the target's decode step of that width (history + taps); acceptance is the longest
// prefix equal to the target argmax (greedy) or speculative rejection sampling against the drafts' own
// distributions (sampled, exact for the target's distribution); rejected rows are rolled back (conv states
// from the call's history, ring slots from the backup), the accepted rows' taps become draft context, and
// the accepted drafts plus the correction/bonus token are emitted.
//
// The width choice, the backup, the acceptance and the rollback run on the device (two graphs with a switch
// over the verify widths), and so do the commit of the accepted rows and the next draft (Drafter::advance,
// bound to this loop's device buffers), so a round and the next draft are launched as a whole: one host
// synchronisation per round, after the acceptance, while the next draft already runs.
#pragma once

#include "kernels/head/head.h"
#include "model/drafter.h"
#include "model/runtime.h"

#include "ingine/generator.h"

#include "core/gpu_compat.h"

#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace ingine::model {

class SpecLoop {
 public:
  // Captures the verify graph (verify_select -> switch { save_verify + decode(m) }) for `rt` and `drafter`
  // (same stream; rt with the verify widths). Both must outlive the loop.
  SpecLoop(Runtime& rt, Drafter& drafter);
  ~SpecLoop();
  SpecLoop(const SpecLoop&) = delete;
  SpecLoop& operator=(const SpecLoop&) = delete;

  // Generates after a prefill: `token` is the first sampled token (not yet processed), at position
  // P = tokens_in_state.size(); the drafter must hold every position before P (drafter.length() == P).
  // Emits tokens through on_tokens (several per round; stops after a token in stop_ids, after
  // max_new_tokens tokens, or when on_tokens returns false). Appends every processed token to
  // tokens_in_state and sets stats.generated_tokens, spec_rounds and spec_accepted. Sampled acceptance draws
  // from `rng` (and seeds the drafter's Gumbel noise from it). The caller reserves BLOCK positions of
  // max_ctx for the verify calls (engine.generate: prompt + max_new_tokens + 8 <= max_ctx).
  void generate(std::int32_t token, int max_new_tokens, const Sampling& sampling, kernels::head::SamplerRng& rng,
                std::span<const std::int32_t> stop_ids,
                const std::function<bool(std::span<const std::int32_t>)>& on_tokens, GenerateStats& stats,
                std::vector<std::int32_t>& tokens_in_state);

 private:
  // The accept graph (width_select -> switch { accept + rollback + publish }) for this sampling setup,
  // or direct eager acceptance/rollback/publication for a runtime-selected width when conditional graphs
  // are disabled.
  void prepare_accept(const Sampling& sampling);
  void record_accept_for_width(int m, cudaStream_t stream);
  void ensure_verify_hooked();

  Runtime& rt_;
  Drafter& drafter_;
  Drafter::Draft draft_{};               // the drafter's fixed output buffers
  DeviceBuffer width_;                   // int32: the verify width chosen on the device
  PinnedHostBuffer width_host_;          // int32: host staging for stream-ordered eager verify width readback
  DeviceBuffer record_dev_;              // VerifyRecord of the last round (device VRAM)
  PinnedHostBuffer record_host_;         // VerifyRecord host staging for stream-ordered D2H copy
  DeviceBuffer forced_window_dev_;       // forced replay: int32 [8] on device (fixed address for accept graph)
  PinnedHostBuffer forced_window_host_;  // forced replay: int32 [8] host staging for stream-ordered H2D copy
  GraphExec verify_, verify_hooked_, accept_;
  struct AcceptKey {
    bool greedy, forced;
    float temperature, top_p;
    int top_k;
    int num_banned = 0;
    std::array<std::int32_t, kernels::head::BannedTokens::kMax> banned = [] {
      std::array<std::int32_t, kernels::head::BannedTokens::kMax> a{};
      a.fill(-1);
      return a;
    }();
#if __cplusplus >= 202002L
    bool operator==(const AcceptKey&) const = default;
#else
    bool operator==(const AcceptKey& o) const noexcept {
      return greedy == o.greedy && forced == o.forced && temperature == o.temperature && top_p == o.top_p &&
             top_k == o.top_k && num_banned == o.num_banned && banned == o.banned;
    }
    bool operator!=(const AcceptKey& o) const noexcept { return !(*this == o); }
#endif
  };
  AcceptKey accept_key_{};
  kernels::head::SamplingParams accept_params_{};
  bool accept_prepared_ = false;
  cudaEvent_t done_ = nullptr;
  cudaEvent_t width_ready_ = nullptr;
};

}  // namespace ingine::model
