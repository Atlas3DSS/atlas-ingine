// Shared CUDA-free prefix-checkpoint contract for B=1 EngineGenerator (#826) and B>1 BatchEngine (#825).
//
// Invariants (fail-closed):
//   * Hashes (hash_state_identity, hash_token_prefix) are index accelerators ONLY; every cache hit MUST
//     verify exact StateIdentity::operator== and exact token-ID prefix equality.
//   * root_prefix_tokens is strictly a snapshot-boundary hint (never a trust key); validate_root_prefix_tokens
//     ensures [0, ids.size()] range and that no PromptImage straddles the boundary.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace ingine::model {

struct PromptImage;

// Complete runtime/model/isolation identity for prefix-cache compatibility. Any mismatch MUST fail closed to miss.
struct StateIdentity {
  std::array<std::uint8_t, 32> model_sha256{};  // config.json + optional ablation file digest
  std::uint32_t act_dtype = 0;                  // 0 = BF16, 1 = FP16
  bool dense_fp8 = true;
  std::uint32_t kv_format = 0;                  // 0 = ACT (BF16/FP16), 1 = FP8, 2 = Q4_0
  std::uint32_t kv_cache_mode = 0;              // 0 = per_pass (2+2*L full slots), 1 = last_full (4 full slots, L=3)
  int loop_passes = 3;                          // recurrent loop passes (1..8, default 3)
  std::uint8_t loopcd_mode = 0;                 // 0 = off, 1 = logits-adaptive, 2 = hidden
  std::uint32_t loopcd_omega_bits = 0;          // IEEE-754 float bits of effective loopcd omega (0 when off)
  std::uint8_t attn_requant = 0;                // 0 = off, 1 = q5_k (#888 opt-in attention requantization)
  int max_ctx = 0;
  int prefill_chunk = 0;
  bool spec_enabled = false;
  std::uint64_t persona_key = 0;                // 0 = unhooked baseline; PersonaProfile::cache_key when hooked
  std::string persona_fingerprint;              // SHA-256 hex digest when hooked (empty when unhooked)
  std::string cache_namespace;                  // optional tenant/branch isolation namespace

#if __cplusplus >= 202002L
  bool operator==(const StateIdentity&) const = default;
#else
  bool operator==(const StateIdentity& o) const noexcept {
    return model_sha256 == o.model_sha256 && act_dtype == o.act_dtype && dense_fp8 == o.dense_fp8 &&
           kv_format == o.kv_format && kv_cache_mode == o.kv_cache_mode && loop_passes == o.loop_passes &&
           loopcd_mode == o.loopcd_mode && loopcd_omega_bits == o.loopcd_omega_bits &&
           attn_requant == o.attn_requant && max_ctx == o.max_ctx && prefill_chunk == o.prefill_chunk &&
           spec_enabled == o.spec_enabled && persona_key == o.persona_key &&
           persona_fingerprint == o.persona_fingerprint && cache_namespace == o.cache_namespace;
  }
  bool operator!=(const StateIdentity& o) const noexcept { return !(*this == o); }
#endif
};

namespace detail {
inline std::uint64_t fnv1a_mix(std::uint64_t h, const void* data, std::size_t bytes) noexcept {
  const auto* p = static_cast<const std::uint8_t*>(data);
  for (std::size_t i = 0; i < bytes; ++i) {
    h ^= std::uint64_t(p[i]);
    h *= 1099511628211ull;
  }
  return h;
}
}  // namespace detail

// Index hash ONLY (never used for equality without full StateIdentity::operator==).
inline std::uint64_t hash_state_identity(const StateIdentity& id) noexcept {
  std::uint64_t h = 14695981039346656037ull;
  h = detail::fnv1a_mix(h, id.model_sha256.data(), id.model_sha256.size());
  h = detail::fnv1a_mix(h, &id.act_dtype, sizeof(id.act_dtype));
  h = detail::fnv1a_mix(h, &id.dense_fp8, sizeof(id.dense_fp8));
  h = detail::fnv1a_mix(h, &id.kv_format, sizeof(id.kv_format));
  h = detail::fnv1a_mix(h, &id.kv_cache_mode, sizeof(id.kv_cache_mode));
  h = detail::fnv1a_mix(h, &id.loop_passes, sizeof(id.loop_passes));
  h = detail::fnv1a_mix(h, &id.loopcd_mode, sizeof(id.loopcd_mode));
  h = detail::fnv1a_mix(h, &id.loopcd_omega_bits, sizeof(id.loopcd_omega_bits));
  h = detail::fnv1a_mix(h, &id.attn_requant, sizeof(id.attn_requant));
  h = detail::fnv1a_mix(h, &id.max_ctx, sizeof(id.max_ctx));
  h = detail::fnv1a_mix(h, &id.prefill_chunk, sizeof(id.prefill_chunk));
  h = detail::fnv1a_mix(h, &id.spec_enabled, sizeof(id.spec_enabled));
  h = detail::fnv1a_mix(h, &id.persona_key, sizeof(id.persona_key));
  const std::size_t pf_len = id.persona_fingerprint.size();
  h = detail::fnv1a_mix(h, &pf_len, sizeof(pf_len));
  if (pf_len > 0) h = detail::fnv1a_mix(h, id.persona_fingerprint.data(), pf_len);
  const std::size_t ns_len = id.cache_namespace.size();
  h = detail::fnv1a_mix(h, &ns_len, sizeof(ns_len));
  if (ns_len > 0) h = detail::fnv1a_mix(h, id.cache_namespace.data(), ns_len);
  return h;
}

// Index hash ONLY over an exact token-ID prefix (never used for equality without exact std::equal).
inline std::uint64_t hash_token_prefix(std::span<const std::int32_t> ids) noexcept {
  std::uint64_t h = 14695981039346656037ull;
  const std::size_t n = ids.size();
  h = detail::fnv1a_mix(h, &n, sizeof(n));
  if (!ids.empty()) h = detail::fnv1a_mix(h, ids.data(), ids.size_bytes());
  return h;
}

// Clean-room implementation of pre-<think> (plen - 1 / pre-opener) dual-snapshot boundary detection informed
// conceptually by tobi/dgx-station-autoresearch (docs/knowledge/; unlicensed — zero source code copied).
//
// In multi-turn thinking conversations with drop_thinking (where Turn t+1 strips Turn t's <think>...</think>
// reasoning block), Turn t's prompt ends with a thinking opener (<think>, <think>\n, or empty no-think
// <think>\n\n</think>\n\n) that is absent from Turn t+1's rendered history. Capturing a secondary snapshot
// strictly before the trailing thinking opener preserves O(new turn) prefix hits on Turn 2, Turn 3, ...
// while retaining the full-prompt / post-decode snapshot for preserve_thinking turns.
//
// Returns a strict interior boundary in (0, prompt_ids.size()), or 0 if no trailing thinking opener matches.
inline std::size_t find_pre_think_boundary(std::span<const std::int32_t> prompt_ids, std::int32_t think_token_id,
                                           std::int32_t end_think_token_id = -1,
                                           std::int32_t newline_token_id = -1,
                                           std::int32_t double_newline_token_id = -1) noexcept {
  if (think_token_id < 0 || prompt_ids.size() < 2) return 0;
  const std::size_t n = prompt_ids.size();
  // 1. Direct trailing <think> (exact plen - 1 boundary; e.g. DeepSeek-V4, GLM-5, or Qwen3.8 without trailing \n).
  if (prompt_ids[n - 1] == think_token_id) {
    return n - 1;
  }
  // 2. Trailing <think>\n (plen - 2; e.g. Qwen3.8 enable_thinking=true).
  if (newline_token_id >= 0 && n > 2 && prompt_ids[n - 2] == think_token_id &&
      prompt_ids[n - 1] == newline_token_id) {
    return n - 2;
  }
  // 3. Trailing <think></think> (plen - 2; e.g. GLM-5 enable_thinking=false).
  if (end_think_token_id >= 0 && n > 2 && prompt_ids[n - 2] == think_token_id &&
      prompt_ids[n - 1] == end_think_token_id) {
    return n - 2;
  }
  // 4. Trailing <think>\n\n</think>\n\n (plen - 4 with fused \n\n token; e.g. Qwen3.8 enable_thinking=false).
  if (end_think_token_id >= 0 && double_newline_token_id >= 0 && n > 4 &&
      prompt_ids[n - 4] == think_token_id && prompt_ids[n - 3] == double_newline_token_id &&
      prompt_ids[n - 2] == end_think_token_id && prompt_ids[n - 1] == double_newline_token_id) {
    return n - 4;
  }
  // 5. Trailing <think>\n\n</think>\n\n with unfused single \n tokens (plen - 6).
  if (end_think_token_id >= 0 && newline_token_id >= 0 && n > 6 &&
      prompt_ids[n - 6] == think_token_id && prompt_ids[n - 5] == newline_token_id &&
      prompt_ids[n - 4] == newline_token_id && prompt_ids[n - 3] == end_think_token_id &&
      prompt_ids[n - 2] == newline_token_id && prompt_ids[n - 1] == newline_token_id) {
    return n - 6;
  }
  return 0;
}

// Inkling-2 pre-<|content_thinking|> boundary detector (exact plen - 1 right after <|message_model|>).
// Matches [..., <|message_model|>, <|content_thinking|>] so a follow-up drop_thinking turn rendering
// [..., <|message_model|>, <|content_text|>, ...] hits the pre-thinking snapshot at plen - 1.
inline std::size_t find_inkling2_pre_think_boundary(std::span<const std::int32_t> prompt_ids,
                                                    std::int32_t message_model_id,
                                                    std::int32_t content_thinking_id) noexcept {
  if (message_model_id < 0 || content_thinking_id < 0 || prompt_ids.size() < 3) return 0;
  const std::size_t n = prompt_ids.size();
  if (prompt_ids[n - 2] == message_model_id && prompt_ids[n - 1] == content_thinking_id) {
    return n - 1;
  }
  return 0;
}

// Inkling-2 canonical special token IDs for direct engine-level pre-thinking detection when a Prompt caller
// omits an explicit pre_think_prefix_tokens hint.
inline constexpr std::int32_t kInkling2MessageModelId = 200001;
inline constexpr std::int32_t kInkling2ContentThinkingId = 200008;

// Phase 1 Alpha Stage a0 (P3): Opt-in canonical-prefix / dynamic-suffix Radix split contract.
// Default OFF (enabled == false) returns 0 for strict Toggle-OFF 0.000000 KLD parity.
// When enabled, locates the canonical prefix boundary strictly before a dynamic-stamp sentinel
// subsequence (e.g. timestamp/session header moved after static system prompt), enabling high
// Radix block reuse across concurrent requests while preserving exact StateIdentity equality.
struct CanonicalPrefixSplitPolicy {
  bool enabled = false;           // Default OFF (exact Toggle-OFF)
  std::size_t block_align = 16u;  // Align split boundary down to Radix page/block granularity (>= 1)
};

inline std::size_t find_canonical_prefix_split_boundary(
    std::span<const std::int32_t> prompt_ids,
    std::span<const std::int32_t> dynamic_sentinel,
    const CanonicalPrefixSplitPolicy& policy) noexcept {
  if (!policy.enabled || prompt_ids.empty() || dynamic_sentinel.empty() ||
      dynamic_sentinel.size() > prompt_ids.size()) {
    return 0u;
  }
  const std::size_t align = (policy.block_align > 0u) ? policy.block_align : 1u;
  const std::size_t limit = prompt_ids.size() - dynamic_sentinel.size();
  for (std::size_t pos = 0u; pos <= limit; ++pos) {
    bool match = true;
    for (std::size_t j = 0u; j < dynamic_sentinel.size(); ++j) {
      if (prompt_ids[pos + j] != dynamic_sentinel[j]) {
        match = false;
        break;
      }
    }
    if (match) {
      return (pos / align) * align;
    }
  }
  return 0u;
}

// Exact runtime accounting for prefix-cache / conversation-parking memory, transfers, and evictions.
struct PrefixCacheStats {
  std::size_t vram_budget_bytes = 0;
  std::size_t vram_used_bytes = 0;
  std::size_t vram_peak_bytes = 0;
  std::size_t device_staging_bytes = 0;  // fixed pre-allocated checkpoint staging buffer in VRAM
  std::size_t host_budget_bytes = 0;
  std::size_t host_used_bytes = 0;
  std::size_t host_peak_bytes = 0;
  std::uint64_t vram_entries = 0;
  std::uint64_t host_entries = 0;
  std::uint64_t root_entries = 0;
  std::uint64_t vram_evictions = 0;
  std::uint64_t host_evictions = 0;
  std::uint64_t host_demotions = 0;       // Tier-0 VRAM -> Tier-1 pinned host RAM demotions
  std::uint64_t host_alloc_failures = 0;  // graceful fallbacks under host memory pressure
  std::uint64_t vram_pressure_releases = 0;
  std::uint64_t h2d_restore_bytes = 0;
  std::uint64_t d2h_park_bytes = 0;
  std::uint64_t d2d_restore_bytes = 0;
  std::uint64_t d2d_park_bytes = 0;
};

}  // namespace ingine::model
