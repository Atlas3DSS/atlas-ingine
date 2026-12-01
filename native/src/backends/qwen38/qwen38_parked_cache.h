// Multi-session 2-tier GDN+KV checkpoint parking cache for Qwen3.8-27B Phase 2 (#1855).
//
// Matches #1657/#1714 semantics:
//   * Tier 0 (VRAM, --park-mb): contiguous device checkpoints with LRU eviction.
//   * Tier 1 (Pinned Host RAM, --park-host-mb): receives evicted Tier-0 checkpoints via
//     VRAM -> Host demotion, or direct parking when Tier-0 budget is 0.
//   * Fail-closed identity & prefix verification: every hit checks
//     BackendStateIdentity::is_reusable_with() (including cache_namespace, numeric_abi,
//     kv_format, verification_level) and prefix_matches_exact_with_mask().
//   * Graceful fallback under VRAM or host memory pressure: allocation failures evict LRU
//     or skip parking without failing the request.
#pragma once

#include "ingine/model_backend.h"
#include "ingine/prefix_cache.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ingine::backends::qwen38 {

// Byte layout inside one contiguous parked checkpoint buffer (either Tier-0 VRAM or Tier-1 Host RAM):
//   [ gdn_conv (gdn_conv_bytes) | gdn_rec (gdn_rec_bytes) | k_caches (kv_k_bytes) | v_caches (kv_v_bytes) ]
struct Qwen38ParkedPayload {
  void* ptr = nullptr;
  std::uint64_t gdn_conv_bytes = 0;
  std::uint64_t gdn_rec_bytes = 0;
  std::uint64_t kv_k_bytes = 0;
  std::uint64_t kv_v_bytes = 0;

  [[nodiscard]] std::uint64_t total_bytes() const noexcept {
    return gdn_conv_bytes + gdn_rec_bytes + kv_k_bytes + kv_v_bytes;
  }
};

// Optional Thermal KV streaming snapshot attached to a parked entry (logical prefix > active VRAM window).
// `store_owner` holds a type-erased std::shared_ptr<DeepMetalMultiStore> so CPU-only builds need no CUDA/core link.
struct Qwen38ThermalSnapshot {
  int active_len = 0;
  std::int64_t logical_len = 0;
  int micro_page_tokens = 0;
  int n_sinks = 0;
  std::uint8_t rope_mode = 0;
  bool hadamard_h256_kv = false;
  std::vector<std::int64_t> slot_logical_pos;
  std::vector<std::int64_t> slot_rope_pos;
  std::vector<std::int32_t> slot_token_ids;
  std::shared_ptr<void> store_owner;
  std::uint64_t store_ram_bytes = 0;
};

struct Qwen38ParkedEntry {
  ingine::model::BackendStateIdentity identity;
  std::vector<std::int32_t> tokens;
  std::vector<std::uint8_t> token_mask;
  bool is_root_prefix = false;
  bool is_thermal = false;
  bool is_intermediate = false;
  bool has_tip_logits = false;
  int tip_logits_pos = -1;
  std::vector<float> tip_logits;
  Qwen38ParkedPayload payload;
  std::optional<Qwen38ThermalSnapshot> thermal;
  bool in_vram = false;
  std::uint64_t last_use_seq = 0;
};

// Injectable storage backend so Qwen38ParkedCache is 100% CPU-unit-testable without CUDA
// while using cudaMalloc / cudaMallocHost / cudaMemcpyAsync on GPU.
struct Qwen38ParkedAllocator {
  std::function<void*(std::size_t)> alloc_vram;
  std::function<void(void*)> free_vram;
  std::function<void*(std::size_t)> alloc_host;
  std::function<void(void*)> free_host;
  std::function<bool(void* dst_host, const void* src_vram, std::size_t bytes)> copy_vram_to_host;
};

struct Qwen38ParkedLookup {
  const Qwen38ParkedEntry* entry = nullptr;
  bool from_vram = false;
};

class Qwen38ParkedCache {
 public:
  Qwen38ParkedCache(std::size_t vram_budget_bytes, std::size_t host_budget_bytes, Qwen38ParkedAllocator alloc);
  ~Qwen38ParkedCache();

  Qwen38ParkedCache(const Qwen38ParkedCache&) = delete;
  Qwen38ParkedCache& operator=(const Qwen38ParkedCache&) = delete;

  [[nodiscard]] std::size_t vram_budget_bytes() const noexcept { return vram_budget_bytes_; }
  [[nodiscard]] std::size_t host_budget_bytes() const noexcept { return host_budget_bytes_; }
  [[nodiscard]] std::size_t vram_used_bytes() const noexcept {
    return vram_used_bytes_atomic_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::uint64_t external_vram_used_bytes() const noexcept {
    return external_vram_used_fn_ ? external_vram_used_fn_() : 0ull;
  }
  [[nodiscard]] std::uint64_t thermal_store_budget_bytes() const noexcept { return thermal_store_budget_bytes_; }
  [[nodiscard]] std::uint64_t thermal_store_used_bytes() const noexcept {
    return external_thermal_host_used_fn_ ? external_thermal_host_used_fn_()
                                          : thermal_store_used_bytes_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::size_t thermal_entries_count() const noexcept { return thermal_entries_count_; }
  void set_thermal_store_budget(std::uint64_t budget_bytes) noexcept { thermal_store_budget_bytes_ = budget_bytes; }
  // Registers an external atomic VRAM residency reader (e.g., Tier-0 VRAM cold Q4 pages) sharing vram_budget_bytes_.
  void set_external_vram_used_fn(std::function<std::uint64_t()> fn) noexcept {
    external_vram_used_fn_ = std::move(fn);
  }
  // Registers a deduplicated atomic Thermal Host-RAM residency reader (exact unique MultiParkedPage bytes).
  void set_external_thermal_host_used_fn(std::function<std::uint64_t()> fn) noexcept {
    external_thermal_host_used_fn_ = std::move(fn);
  }
  [[nodiscard]] bool enabled() const noexcept { return vram_budget_bytes_ > 0 || host_budget_bytes_ > 0; }

  // Finds the longest fail-closed matching dense prefix (<= prompt_ids.size()) across Tier-0 VRAM and Tier-1 Host.
  // Skips Thermal KV snapshots. Prefers longer match; ties prefer Tier-0 VRAM, then MRU. Updates LRU on hit.
  Qwen38ParkedLookup find_longest_prefix(const ingine::model::BackendStateIdentity& query_id,
                                         std::span<const std::int32_t> prompt_ids,
                                         std::span<const std::uint8_t> token_mask, std::size_t min_len = 1) noexcept;

  // Finds the longest fail-closed matching prefix (<= ctx_ids.size()) usable to resume Thermal KV streaming.
  // Matches compatible Thermal snapshots (exact micro_page/n_sinks/rope_mode/hadamard_h256_kv & active_len bounds)
  // as well as Dense checkpoints eligible for lossless Dense->Thermal promotion. Updates LRU on hit.
  Qwen38ParkedLookup find_longest_thermal_prefix(const ingine::model::BackendStateIdentity& query_id,
                                                 std::span<const std::int32_t> ctx_ids,
                                                 std::span<const std::uint8_t> ctx_mask, int micro_page_tokens,
                                                 int n_sinks, std::uint8_t rope_mode, bool hadamard_h256_kv,
                                                 int phys_cap, int exact_max_active_len,
                                                 std::size_t min_len = 1) noexcept;

  // Detaches the type-erased cold store from a matched Thermal entry and immediately frees its superseded active
  // payload + removes the entry from the cache (zero-copy in-place conversation extension with no ancestor bloat).
  std::shared_ptr<void> detach_thermal_store(const Qwen38ParkedEntry* entry_ptr) noexcept;

  // Evicts the least-recently-used Thermal entry (freeing both active payload and cold store). Returns true if freed.
  bool evict_one_thermal_store(int* evictions_out = nullptr) noexcept;

  // Frees one Tier-0 VRAM checkpoint (demoting to Tier-1 Host if permitted) to make room for external Tier-0 VRAM
  // allocations (such as cold Q4 Thermal pages). Falls back to evicting an LRU Thermal store if no VRAM checkpoints exist.
  bool evict_one_vram_for_external(int* evictions_out = nullptr);

  // Checks if an exact (identity, tokens, token_mask) checkpoint is already parked in either tier.
  [[nodiscard]] bool contains_exact(const ingine::model::BackendStateIdentity& id,
                                    std::span<const std::int32_t> tokens,
                                    std::span<const std::uint8_t> token_mask) const noexcept;

  // Allocates a Tier-0 VRAM buffer of `bytes` (evicting/demoting LRU entries if needed to fit within
  // vram_budget_bytes_). Returns nullptr if bytes == 0, bytes > vram_budget_bytes_, or VRAM allocation fails.
  void* reserve_vram_buffer(std::size_t bytes, int* evictions_out = nullptr);

  // Allocates a Tier-1 Host buffer of `bytes` (evicting LRU host entries if needed to fit within
  // host_budget_bytes_). Returns nullptr if bytes == 0, bytes > host_budget_bytes_, or host allocation fails.
  void* reserve_host_buffer(std::size_t bytes, int* evictions_out = nullptr);

  // Releases a reserved buffer that will not be committed (e.g. if capture failed before commit).
  void release_uncommitted_buffer(void* ptr, bool is_vram) noexcept;

  // Commits a populated entry into Tier-0 VRAM (`entry.in_vram == true`) or Tier-1 Host (`entry.in_vram == false`).
  // Deduplicates identical (identity, tokens, token_mask) entries. Takes ownership of `entry.payload.ptr`.
  // Returns true if committed; on failure frees `entry.payload.ptr` cleanly and returns false.
  bool commit_entry(Qwen38ParkedEntry&& entry, int* evictions_out = nullptr);

  // Frees Tier-0 VRAM entries (demoting to Tier-1 Host if `allow_demote` and space permits) until at least
  // `target_free_bytes` have been freed from VRAM. Returns bytes freed from VRAM.
  std::size_t evict_vram(std::size_t target_free_bytes, bool allow_demote = true, bool pressure_release = false);

  // Frees Tier-1 Host entries until at least `target_free_bytes` have been freed from Host RAM.
  std::size_t evict_host(std::size_t target_free_bytes);

  // Clears both tiers completely (frees all buffers, resets used_bytes/entries, preserves cumulative counters).
  void clear() noexcept;

  void record_d2d_park(std::size_t bytes) noexcept { stats_.d2d_park_bytes += bytes; }
  void record_d2h_park(std::size_t bytes) noexcept { stats_.d2h_park_bytes += bytes; }
  void record_d2d_restore(std::size_t bytes) noexcept { stats_.d2d_restore_bytes += bytes; }
  void record_h2d_restore(std::size_t bytes) noexcept { stats_.h2d_restore_bytes += bytes; }
  void record_restore_bytes(std::size_t bytes, bool from_vram) noexcept {
    if (from_vram) record_d2d_restore(bytes);
    else record_h2d_restore(bytes);
  }

  [[nodiscard]] ingine::model::PrefixCacheStats stats() const noexcept { return stats_; }

 private:
  void free_entry_buffer(Qwen38ParkedEntry& e) noexcept;
  void release_thermal_accounting(Qwen38ParkedEntry& e) noexcept;
  bool erase_exact_locked(const ingine::model::BackendStateIdentity& id, std::span<const std::int32_t> tokens,
                          std::span<const std::uint8_t> token_mask, bool is_thermal) noexcept;
  std::list<Qwen38ParkedEntry>::iterator pick_lru_victim(std::list<Qwen38ParkedEntry>& tier) noexcept;
  bool evict_one_vram(bool allow_demote, bool pressure_release, int* evictions_out);
  bool evict_one_host(int* evictions_out);
  void refresh_counts() noexcept;

  std::size_t vram_budget_bytes_ = 0;
  std::size_t host_budget_bytes_ = 0;
  std::atomic<std::size_t> vram_used_bytes_atomic_{0};
  std::uint64_t thermal_store_budget_bytes_ = 0;
  std::atomic<std::uint64_t> thermal_store_used_bytes_{0};
  std::function<std::uint64_t()> external_vram_used_fn_;
  std::function<std::uint64_t()> external_thermal_host_used_fn_;
  std::size_t thermal_entries_count_ = 0;
  Qwen38ParkedAllocator alloc_;
  std::list<Qwen38ParkedEntry> vram_entries_;
  std::list<Qwen38ParkedEntry> host_entries_;
  std::uint64_t use_seq_ = 0;
  ingine::model::PrefixCacheStats stats_{};
};

// Creates a default CPU-only allocator using std::malloc / std::free / std::memcpy (for unit tests).
Qwen38ParkedAllocator make_cpu_parked_allocator();

}  // namespace ingine::backends::qwen38
