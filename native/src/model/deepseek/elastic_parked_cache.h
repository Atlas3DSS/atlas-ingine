#pragma once

// Persistent multi-session host-RAM prefix cache (ElasticParked) for DeepSeek-V4.1-Flash (#1783/#1785).
// Mirrors EngineGenerator::ElasticParked (bounded by park_host_mb, strict BackendStateIdentity +
// cache_namespace isolation, q_tail=24 pre-tail park boundary, and PrefixCacheStats accounting)
// while keeping the container CUDA-free so both CPU host tests and DeepSeekGpuBackend share it.

#include "ingine/elastic_kv_policy.h"
#include "ingine/model_backend.h"
#include "ingine/prefix_cache.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace ingine::model::deepseek {

struct DeepSeekLayerKvSnapshot {
  int win_len_seen = 0;
  int comp_len_seen = 0;
  std::vector<float> window_kv;          // [min(win_len_seen, W) * head_dim]
  std::vector<float> compress_kv;        // [comp_len_seen * head_dim] (kv_source layers)
  std::vector<float> comp_partial_kv;    // [compress_ratio * head_dim] (kv_source layers)
  std::vector<float> comp_partial_score; // [compress_ratio * head_dim] (kv_source layers)
  std::vector<float> indexer_k;          // [comp_len_seen * index_head_dim] (kv_source layers)

  std::size_t bytes() const noexcept {
    return (window_kv.size() + compress_kv.size() + comp_partial_kv.size() +
            comp_partial_score.size() + indexer_k.size()) *
           sizeof(float);
  }
};

struct DeepSeekParkedEntry {
  ingine::model::BackendStateIdentity identity;
  std::vector<std::int32_t> tokens;
  std::vector<std::uint8_t> token_mask;
  std::string prefix_digest_sha256;
  std::vector<DeepSeekLayerKvSnapshot> layers;  // empty for CPU host-only scaffold, [L] for GPU backend
  std::size_t bytes = 0;
  std::uint64_t last_used_tick = 0;
  bool is_root_prefix = false;

  std::size_t compute_bytes() const noexcept;
};

// Computes the persistent park boundary for a DeepSeek prompt using the shared Arm3 q_tail=24 policy
// (CLI --elastic-q-tail / RuntimeOptions::elastic_q_tail_tokens / INGINE_ELASTIC_Q_TAIL, default 24).
// Returns 0 if prompt_len <= 1.
int compute_deepseek_park_target(int prompt_len,
                                 int prefill_chunk,
                                 int configured_q_tail,
                                 const char* env_override = nullptr) noexcept;

// Bounded host-RAM LRU cache of full DeepSeek CSA/window/indexer prefix snapshots.
// Thread-safety: caller holds backend execution/slot mutex.
class DeepSeekParkedCache {
 public:
  explicit DeepSeekParkedCache(std::size_t budget_bytes = 0) noexcept;

  void reset_budget(std::size_t budget_bytes) noexcept;
  void clear() noexcept;

  std::size_t budget_bytes() const noexcept { return budget_bytes_; }
  std::size_t used_bytes() const noexcept { return used_bytes_; }
  std::size_t entry_count() const noexcept { return entries_.size(); }
  ingine::model::PrefixCacheStats stats() const noexcept;

  // Fail-closed longest-prefix match <= max_prefix_len with exact BackendStateIdentity::is_reusable_with
  // (including cache_namespace and shard_digests_verified) and exact token-ID + token-mask equality.
  // Returns nullptr on miss; touches LRU clock on hit.
  const DeepSeekParkedEntry* find_longest_prefix(const ingine::model::BackendStateIdentity& req_identity,
                                                 std::span<const std::int32_t> prompt_ids,
                                                 std::span<const std::uint8_t> prompt_mask,
                                                 std::size_t max_prefix_len) noexcept;

  // Inserts (or refreshes) a parked entry strictly within budget_bytes_, evicting oldest non-root
  // entries first (then oldest root entries if needed). Returns true if stored/refreshed.
  bool insert(DeepSeekParkedEntry entry);

  void record_h2d_restore(std::size_t bytes) noexcept;

 private:
  std::size_t budget_bytes_ = 0;
  std::size_t used_bytes_ = 0;
  std::uint64_t clock_ = 0;
  std::vector<DeepSeekParkedEntry> entries_;
  ingine::model::PrefixCacheStats stats_;
};

}  // namespace ingine::model::deepseek
