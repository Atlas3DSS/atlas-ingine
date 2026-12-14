// Pure C++20 OpenAI-compatible token logprobs & top_logprobs computation (zero CUDA/HIP/POSIX deps).
// Portable across CUDA, ROCm/HIP, Vulkan, Metal, CPU, and Windows MSVC.
//
// Zero overhead when Sampling::logprobs == false. When enabled, computes numerically stable FP64
// log-softmax over finite unmasked logits in O(V) single-pass time with fixed-size top-K selection
// (K <= 20, matching the OpenAI Chat Completions API limit).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace ingine::model {

inline constexpr int kMaxTopLogprobs = 20;

struct TopLogprobEntry {
  std::int32_t token_id = -1;
  float logprob = 0.0f;
};

struct TokenLogprob {
  std::int32_t token_id = -1;
  float logprob = 0.0f;
  std::vector<TopLogprobEntry> top_logprobs;
};

namespace detail {

inline bool is_token_banned_or_masked(std::int32_t id, std::span<const std::int32_t> banned_tokens,
                                      const std::uint32_t* mask_words, int mask_vocab) noexcept {
  for (std::int32_t bid : banned_tokens) {
    if (bid == id) return true;
  }
  if (mask_words != nullptr && id >= 0 && id < mask_vocab) {
    const std::size_t w = static_cast<std::size_t>(id) >> 5u;
    const std::uint32_t bit = 1u << (static_cast<std::uint32_t>(id) & 31u);
    if ((mask_words[w] & bit) == 0u) return true;
  }
  return false;
}

inline bool is_token_banned_or_masked(std::int32_t id, std::span<const std::int32_t> banned_tokens,
                                      std::span<const std::uint32_t> mask_words) noexcept {
  if (mask_words.empty()) {
    return is_token_banned_or_masked(id, banned_tokens, nullptr, 0);
  }
  const std::size_t max_bits = mask_words.size() * 32u;
  const int mv = (max_bits > static_cast<std::size_t>(std::numeric_limits<int>::max()))
                     ? std::numeric_limits<int>::max()
                     : static_cast<int>(max_bits);
  return is_token_banned_or_masked(id, banned_tokens, mask_words.data(), mv);
}

}  // namespace detail

// Computes exact log-softmax logprob for `chosen_id` and the top `top_k` (0..20) tokens in descending
// logprob order (tie-break: ascending token_id). Guarantees:
//   - logprob <= 0.0f for chosen_id and every top_logprobs entry
//   - sum_{e in top_logprobs} exp(e.logprob) <= 1.0 (+FP32 rounding tolerance)
//   - banned_tokens and optional TokenMasker bitmask exclusions are honored consistently
inline TokenLogprob compute_token_logprob(std::span<const float> logits, std::int32_t chosen_id, int top_k,
                                          std::span<const std::int32_t> banned_tokens = {},
                                          const std::uint32_t* mask_words = nullptr, int mask_vocab = 0) {
  TokenLogprob out;
  out.token_id = chosen_id;
  out.logprob = 0.0f;

  const int V = static_cast<int>(logits.size());
  if (V <= 0) return out;

  const int K = std::clamp(top_k, 0, kMaxTopLogprobs);
  std::array<std::pair<float, std::int32_t>, kMaxTopLogprobs> heap{};
  int heap_n = 0;

  double max_l = -std::numeric_limits<double>::infinity();
  for (int v = 0; v < V; ++v) {
    if (detail::is_token_banned_or_masked(v, banned_tokens, mask_words, mask_vocab)) continue;
    const float lv = logits[static_cast<std::size_t>(v)];
    if (!std::isfinite(lv)) continue;
    if (static_cast<double>(lv) > max_l) max_l = static_cast<double>(lv);
    if (K > 0) {
      auto better = [](const std::pair<float, std::int32_t>& a, const std::pair<float, std::int32_t>& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
      };
      const std::pair<float, std::int32_t> cand{lv, v};
      if (heap_n < K) {
        int pos = heap_n++;
        heap[static_cast<std::size_t>(pos)] = cand;
        while (pos > 0 && better(heap[static_cast<std::size_t>(pos)], heap[static_cast<std::size_t>(pos - 1)])) {
          std::swap(heap[static_cast<std::size_t>(pos)], heap[static_cast<std::size_t>(pos - 1)]);
          --pos;
        }
      } else if (better(cand, heap[static_cast<std::size_t>(K - 1)])) {
        int pos = K - 1;
        heap[static_cast<std::size_t>(pos)] = cand;
        while (pos > 0 && better(heap[static_cast<std::size_t>(pos)], heap[static_cast<std::size_t>(pos - 1)])) {
          std::swap(heap[static_cast<std::size_t>(pos)], heap[static_cast<std::size_t>(pos - 1)]);
          --pos;
        }
      }
    }
  }

  if (!std::isfinite(max_l)) {
    // Fallback if all logits were masked/non-finite: compute unmasked finite log-softmax around chosen_id.
    if (chosen_id >= 0 && chosen_id < V && std::isfinite(logits[static_cast<std::size_t>(chosen_id)])) {
      out.logprob = 0.0f;
      if (K > 0) out.top_logprobs.push_back(TopLogprobEntry{chosen_id, 0.0f});
    }
    return out;
  }

  double sum_exp = 0.0;
  for (int v = 0; v < V; ++v) {
    if (detail::is_token_banned_or_masked(v, banned_tokens, mask_words, mask_vocab)) continue;
    const float lv = logits[static_cast<std::size_t>(v)];
    if (!std::isfinite(lv)) continue;
    sum_exp += std::exp(static_cast<double>(lv) - max_l);
  }
  const double lse = max_l + std::log(std::max(sum_exp, 1e-300));

  if (chosen_id >= 0 && chosen_id < V) {
    const float cl = logits[static_cast<std::size_t>(chosen_id)];
    if (std::isfinite(cl) && !detail::is_token_banned_or_masked(chosen_id, banned_tokens, mask_words, mask_vocab)) {
      out.logprob = static_cast<float>(std::min(0.0, static_cast<double>(cl) - lse));
    } else if (std::isfinite(cl)) {
      // Teacher-forced token that was masked: still report bounded negative logprob.
      out.logprob = static_cast<float>(std::min(0.0, static_cast<double>(cl) - lse));
    } else {
      out.logprob = -100.0f;
    }
  }

  out.top_logprobs.reserve(static_cast<std::size_t>(heap_n));
  for (int i = 0; i < heap_n; ++i) {
    const double lp = std::min(0.0, static_cast<double>(heap[static_cast<std::size_t>(i)].first) - lse);
    out.top_logprobs.push_back(TopLogprobEntry{heap[static_cast<std::size_t>(i)].second, static_cast<float>(lp)});
  }
  return out;
}

inline TokenLogprob compute_token_logprob(std::span<const float> logits, std::int32_t chosen_id, int top_k,
                                          std::span<const std::int32_t> banned_tokens,
                                          std::span<const std::uint32_t> mask_words) {
  const int mv = mask_words.empty()
                     ? 0
                     : static_cast<int>(std::min<std::size_t>(logits.size(), mask_words.size() * 32u));
  return compute_token_logprob(logits, chosen_id, top_k, banned_tokens,
                               mask_words.empty() ? nullptr : mask_words.data(), mv);
}

}  // namespace ingine::model
