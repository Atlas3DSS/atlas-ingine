// Multi-conversation 2-tier (Tier-0 VRAM / Tier-1 Host RAM) LRU prefix parking cache
// and DeepMetal v3 Q4_0 Thermal KV DSA page compaction/rehydration for GLM-5.3-Flash.
// CUDA-free (pluggable device/host allocator callbacks for both GPU runtime and CPU tests).
#pragma once

#include "glm5/glm5_config.h"
#include "ingine/model_backend.h"
#include "ingine/prefix_cache.h"
#include "ingine/thermal_kv_multi.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <span>
#include <vector>

namespace ingine::glm5 {

// Pluggable allocator for Tier-0 VRAM and Tier-1 Host RAM conversation parking buffers.
struct Glm5ParkedAllocator {
  std::function<void*(std::size_t bytes)> alloc_vram;
  std::function<void(void* ptr, std::size_t bytes)> free_vram;
  std::function<void*(std::size_t bytes)> alloc_host;
  std::function<void(void* ptr, std::size_t bytes)> free_host;
  std::function<bool(void* dst_host, const void* src_vram, std::size_t bytes)> copy_d2h;
};

Glm5ParkedAllocator make_cpu_glm5_parked_allocator();

// Metadata describing the flat packed layout inside a parked GLM-5.3 state buffer:
//   [kda_S_all_layers | kda_conv_q_all | kda_conv_k_all | kda_conv_v_all |
//    dsa_c_kv_all | dsa_ik_all | dsa_ig_all | dsa_pooled_k_all]
struct Glm5ParkedBlobLayout {
  int n_kda_layers = 0;
  int n_dsa_layers = 0;
  int active_tokens = 0;
  int active_pools = 0;
  std::uint32_t kv_storage_format = 0;       // Glm5DsaStorageFormat cast to u32
  std::uint32_t indexer_storage_format = 0;  // Glm5DsaStorageFormat cast to u32
  std::size_t kda_s_per_layer = 0;
  std::size_t kda_conv_per_layer = 0;
  std::size_t dsa_ckv_per_layer = 0;
  std::size_t dsa_idx_per_layer = 0;
  std::size_t dsa_pool_per_layer = 0;
  std::size_t total_bytes = 0;
};

Glm5ParkedBlobLayout compute_glm5_parked_blob_layout(const Glm5Config& cfg, int active_tokens,
                                                     std::size_t kv_elem_bytes, std::size_t idx_elem_bytes,
                                                     std::uint32_t kv_storage_format,
                                                     std::uint32_t indexer_storage_format);

struct Glm5ParkedEntry {
  ingine::model::BackendStateIdentity identity;
  std::vector<std::int32_t> tokens;
  std::array<std::uint8_t, 32> prefix_sha256{};
  Glm5ParkedBlobLayout layout{};
  void* payload_ptr = nullptr;
  std::size_t payload_bytes = 0;
  bool in_vram = false;
  bool is_root = false;
  bool thermal_active = false;
  std::vector<std::int64_t> active_logical_positions;
  std::shared_ptr<ingine::thermal_multi::DeepMetalMultiStore> thermal_store;
  std::uint64_t last_use_seq = 0;
};

struct Glm5ParkedLookupResult {
  const Glm5ParkedEntry* entry = nullptr;
  std::size_t matched_tokens = 0;
  bool exact_match = false;
};

// Multi-conversation 2-tier LRU prefix cache (Tier-0 VRAM -> Tier-1 Host RAM demotion).
// Never wipes unrelated conversations on cache miss; matches longest exact token prefix
// under BackendStateIdentity::is_reusable_with().
class Glm5ParkedCache {
 public:
  Glm5ParkedCache(std::size_t vram_budget_bytes, std::size_t host_budget_bytes, Glm5ParkedAllocator alloc);
  ~Glm5ParkedCache();

  Glm5ParkedCache(const Glm5ParkedCache&) = delete;
  Glm5ParkedCache& operator=(const Glm5ParkedCache&) = delete;

  // Finds the longest parked prefix (<= max_prefix_len) matching `identity` and `prompt_tokens`.
  // Updates LRU recency on hit.
  Glm5ParkedLookupResult lookup_longest_prefix(const ingine::model::BackendStateIdentity& identity,
                                               std::span<const std::int32_t> prompt_tokens,
                                               std::size_t max_prefix_len) noexcept;

  // Checks if an exact (identity, tokens) entry is already parked in either tier.
  [[nodiscard]] bool contains_exact(const ingine::model::BackendStateIdentity& identity,
                                    std::span<const std::int32_t> tokens) const noexcept;

  // Reserves a Tier-0 VRAM buffer (evicting/demoting LRU entries if needed). Returns nullptr if unavailable.
  void* reserve_vram_buffer(std::size_t bytes);

  // Reserves a Tier-1 Host buffer (evicting LRU host entries if needed). Returns nullptr if unavailable.
  void* reserve_host_buffer(std::size_t bytes);

  // Releases a reserved buffer that was not committed.
  void release_uncommitted_buffer(void* ptr, std::size_t bytes, bool is_vram) noexcept;

  // Commits a populated entry (taking ownership of entry.payload_ptr). Deduplicates exact matches.
  // Returns true on commit; frees entry.payload_ptr cleanly and returns false on rejection.
  bool commit_entry(Glm5ParkedEntry&& entry);

  // Frees at least `target_free_bytes` from Tier-0 VRAM (demoting to Tier-1 Host if allow_demote).
  std::size_t evict_vram(std::size_t target_free_bytes, bool allow_demote = true, bool pressure_release = false);

  // Frees at least `target_free_bytes` from Tier-1 Host RAM.
  std::size_t evict_host(std::size_t target_free_bytes);

  // Clears both tiers completely (preserves cumulative transfer/eviction counters).
  void clear() noexcept;

  void record_d2d_park(std::size_t bytes) noexcept { stats_.d2d_park_bytes += bytes; }
  void record_d2h_park(std::size_t bytes) noexcept { stats_.d2h_park_bytes += bytes; }
  void record_d2d_restore(std::size_t bytes) noexcept { stats_.d2d_restore_bytes += bytes; }
  void record_h2d_restore(std::size_t bytes) noexcept { stats_.h2d_restore_bytes += bytes; }

  [[nodiscard]] std::size_t vram_budget_bytes() const noexcept { return vram_budget_bytes_; }
  [[nodiscard]] std::size_t host_budget_bytes() const noexcept { return host_budget_bytes_; }
  [[nodiscard]] ingine::model::PrefixCacheStats stats() const noexcept { return stats_; }

 private:
  void free_entry_buffer(Glm5ParkedEntry& e) noexcept;
  void erase_exact(const ingine::model::BackendStateIdentity& identity,
                   std::span<const std::int32_t> tokens) noexcept;
  std::list<Glm5ParkedEntry>::iterator pick_lru_victim(std::list<Glm5ParkedEntry>& tier) noexcept;
  bool evict_one_vram(bool allow_demote, bool pressure_release);
  bool evict_one_host();
  void refresh_counts() noexcept;

  std::size_t vram_budget_bytes_ = 0;
  std::size_t host_budget_bytes_ = 0;
  std::size_t vram_used_bytes_ = 0;
  std::size_t host_used_bytes_ = 0;
  Glm5ParkedAllocator alloc_;
  std::list<Glm5ParkedEntry> vram_entries_;
  std::list<Glm5ParkedEntry> host_entries_;
  std::uint64_t use_seq_ = 0;
  ingine::model::PrefixCacheStats stats_{};
};

// ---- GLM-5.3 DSA Thermal KV Q4_0 Compaction & CRC32C Rehydration ----
ingine::thermal_multi::ThermalKvGeometry glm5_build_thermal_geometry(const Glm5Config& cfg);

// Compacts one cold DSA micro-page (n_tokens) across all DSA layers into `store` as CRC32C-verified Q4_0
// (c_kv latent with optional H256 FWHT + packed [ik || ig] auxiliary indexer keys).
// `dsa_c_kv[d]` has [n_tokens * kv_lora_rank], `dsa_ik[d]` and `dsa_ig[d]` have [n_tokens * idx_key_dim].
// Returns page_id >= 0, or -1 fail-closed on invalid shapes / host RAM cap exceeded.
int glm5_pack_dsa_micro_page_to_thermal(ingine::thermal_multi::DeepMetalMultiStore& store, const Glm5Config& cfg,
                                        std::int64_t logical_start, int n_tokens,
                                        const std::vector<std::vector<float>>& dsa_c_kv,
                                        const std::vector<std::vector<float>>& dsa_ik,
                                        const std::vector<std::vector<float>>& dsa_ig, double thermal_score,
                                        const std::vector<std::int32_t>* page_token_ids = nullptr);

// CRC32C-verified fail-closed rehydration of one cold DSA micro-page back into FP32 c_kv, ik, and ig arrays.
bool glm5_rehydrate_dsa_micro_page_from_thermal(const ingine::thermal_multi::DeepMetalMultiStore& store,
                                                const Glm5Config& cfg, int page_id,
                                                std::vector<std::vector<float>>& out_dsa_c_kv,
                                                std::vector<std::vector<float>>& out_dsa_ik,
                                                std::vector<std::vector<float>>& out_dsa_ig);

}  // namespace ingine::glm5
