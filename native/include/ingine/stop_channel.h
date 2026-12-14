// Channel-scoped stop-token filter for reasoning (<think>...</think>) traces.
// Adapted from satellitedown/cinference @ 01603a61 (Apache-2.0). See NOTICE.
//
// Pure C++20 header (zero CUDA/HIP/POSIX dependencies): portable across CUDA,
// ROCm/HIP, Vulkan, Metal, CPU, and Windows MSVC.
#pragma once

#include <algorithm>
#include <cstdint>
#include <span>

namespace ingine::model {

// Token IDs defining channel-scoped turn stops. Disabled when think_open_id < 0 or think_close_id < 0.
// When enabled, non-EOS stop tokens (such as <|im_end|>) are suppressed while inside an open
// <think>...</think> trace, whereas hard_eos_id (such as <|endoftext|>) terminates unconditionally.
struct StopChannelConfig {
  std::int32_t think_open_id = -1;
  std::int32_t think_close_id = -1;
  std::int32_t hard_eos_id = -1;
  std::int32_t turn_reset_id = -1;  // e.g. <|im_start|>; resets stale prior-turn state during prompt priming

  constexpr bool enabled() const noexcept { return think_open_id >= 0 && think_close_id >= 0; }
};

class StopChannelTracker {
 public:
  explicit constexpr StopChannelTracker(StopChannelConfig cfg = {}) noexcept : cfg_(cfg) {}

  // Initializes in_thinking_ from the active turn tail of `prompt_ids`.
  void prime(std::span<const std::int32_t> prompt_ids) noexcept {
    in_thinking_ = false;
    if (!cfg_.enabled()) return;
    for (const std::int32_t tok : prompt_ids) {
      if (cfg_.turn_reset_id >= 0 && tok == cfg_.turn_reset_id) {
        in_thinking_ = false;
      } else if (tok == cfg_.think_open_id) {
        in_thinking_ = true;
      } else if (tok == cfg_.think_close_id) {
        in_thinking_ = false;
      }
    }
  }

  // Advances channel state for generated token `tok` and returns true iff generation must stop.
  bool should_stop(std::int32_t tok, std::span<const std::int32_t> stop_ids) noexcept {
    if (cfg_.enabled()) {
      if (tok == cfg_.think_open_id) {
        in_thinking_ = true;
        return false;
      }
      if (tok == cfg_.think_close_id) {
        in_thinking_ = false;
        return false;
      }
      if (in_thinking_) {
        // Hard EOS remains fatal inside unclosed <think> (when present in stop_ids) to prevent runaway loops.
        if (cfg_.hard_eos_id < 0 || tok != cfg_.hard_eos_id) return false;
      }
    }
    return std::find(stop_ids.begin(), stop_ids.end(), tok) != stop_ids.end();
  }

  constexpr bool in_thinking() const noexcept { return in_thinking_; }
  constexpr const StopChannelConfig& config() const noexcept { return cfg_; }

 private:
  StopChannelConfig cfg_;
  bool in_thinking_ = false;
};

}  // namespace ingine::model
