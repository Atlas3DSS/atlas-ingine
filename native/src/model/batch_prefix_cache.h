// CUDA-free refcounted paged full-KV page pool and exact prefix checkpoint cache for batched (B>1) decoding (#825).
//
// Clean-room implementation of an O(1) IntrusiveFreeList-backed KV block/page allocator and non-rescanning LRU
// eviction loop informed conceptually by tobi/dgx-station-autoresearch (docs/knowledge/; unlicensed — zero source
// code copied).
//
// Invariants enforced by this module:
//   1. Only committed immutable full pages (all 64 rows written & stream-synchronized) may be shared across
//      active slots or cached checkpoints. Partial tail pages (<64 rows) are ALWAYS private to one slot.
//   2. Every physical page p tracks active_refs[p] (live slots) and cache_refs[p] (cached checkpoints).
//      A page returns to free lists ONLY when active_refs[p] == 0 && cache_refs[p] == 0.
//   3. Evicting a checkpoint decrements cache_refs[p] without disturbing live sibling slots (active_refs[p] > 0).
//   4. Evictable cache pages (active_refs == 0 && cache_refs > 0) NEVER starve active admission or decode growth:
//      ensure_free_pages() evicts LRU checkpoints until enough physical pages are free (or cache is empty),
//      skipping an optional protected_entry_id currently being restored.
//   5. Hashes (hash_state_identity, hash_token_prefix) are index accelerators ONLY; every hit verifies exact
//      StateIdentity::operator== and exact std::equal over the full prefix token IDs.
#pragma once

#include "ingine/intrusive_free_list.h"
#include "ingine/prefix_cache.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <list>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ingine::model {

class PagedKvPagePool {
 public:
  enum class BlockKind : std::uint8_t { Empty = 0, Kv = 1, Ring = 2 };

  // Allocator-verified Copy-on-Write (CoW) KV fork & snap-back counters.
  // cow_parent_bytes_copied_on_fork stays strictly 0 across every cow_retain_parent_pages() call.
  struct CowPoolAccounting {
    std::uint64_t cow_forks_total = 0;
    std::uint64_t cow_parent_pages_shared = 0;
    std::uint64_t cow_parent_bytes_copied_on_fork = 0;
    std::uint64_t cow_private_pages_allocated = 0;
    std::uint64_t cow_snapbacks_total = 0;
    std::uint64_t cow_pages_reclaimed_on_snapback = 0;
    std::uint64_t cow_pages_reclaimed_on_prune = 0;
  };

  // Legacy pure KV-page mode (all pages are permanent KV-only pages, no unified ring blocks).
  void init(int num_pages) {
    if (num_pages < 0) throw std::invalid_argument("PagedKvPagePool: negative num_pages");
    unified_mode_ = false;
    dedicated_ring_mode_ = false;
    num_pages_ = num_pages;
    kv_only_pages_ = num_pages;
    pages_per_block_ = 0;
    num_blocks_ = 0;
    open_kv_free_pages_ = 0;
    evictable_pages_ = 0;
    cow_accounting_ = CowPoolAccounting{};
    active_refs_.assign(std::size_t(num_pages), 0);
    cache_refs_.assign(std::size_t(num_pages), 0);
    committed_.assign(std::size_t(num_pages), false);
    block_page_next_free_.clear();
    blocks_.clear();
    kv_only_free_.init(num_pages, /*fill_ascending=*/true);
    empty_blocks_list_.init(0, false);
    kv_blocks_with_free_.init(0, false);
    reclaimable_kv_blocks_.init(0, false);
  }

  // Unified ring/KV block pool mode (when kv_page_cap < 0) or dedicated-ring + capped-KV mode (when kv_page_cap >= 0).
  // Pool backing buffers hold `total_pages` page-slots:
  //   - Unified mode (`kv_page_cap < 0`): [0, tail) are permanent KV-only pages; `num_blocks = total_pages / P` blocks
  //     at `[tail + b * P, tail + (b + 1) * P)` dynamically switch between Empty, Kv (P full-KV pages), and Ring (1 slot).
  //   - Dedicated mode (`kv_page_cap >= 0`): [0, kv_page_cap) are permanent KV-only pages; `num_blocks` blocks above it
  //     at `[kv_page_cap + b * P, ...)` are ring-only blocks (exact explicit max_kv_tokens semantics).
  void init_unified(int total_pages, int pages_per_block, int kv_page_cap = -1) {
    if (total_pages < 0 || pages_per_block < 1)
      throw std::invalid_argument("PagedKvPagePool: bad unified pool dimensions");
    pages_per_block_ = pages_per_block;
    if (kv_page_cap >= 0) {
      if (kv_page_cap > total_pages) throw std::invalid_argument("PagedKvPagePool: kv_page_cap > total_pages");
      unified_mode_ = false;
      dedicated_ring_mode_ = true;
      kv_only_pages_ = kv_page_cap;
      num_pages_ = kv_page_cap;
      num_blocks_ = (total_pages - kv_page_cap) / pages_per_block;
    } else {
      unified_mode_ = true;
      dedicated_ring_mode_ = false;
      kv_only_pages_ = total_pages % pages_per_block;
      num_blocks_ = total_pages / pages_per_block;
      num_pages_ = total_pages;
    }
    open_kv_free_pages_ = 0;
    evictable_pages_ = 0;
    cow_accounting_ = CowPoolAccounting{};
    active_refs_.assign(std::size_t(num_pages_), 0);
    cache_refs_.assign(std::size_t(num_pages_), 0);
    committed_.assign(std::size_t(num_pages_), false);
    block_page_next_free_.assign(std::size_t(num_pages_), IntrusiveFreeList::kInvalid);
    blocks_.assign(std::size_t(num_blocks_), BlockState{});
    kv_only_free_.init(kv_only_pages_, /*fill_ascending=*/true);
    empty_blocks_list_.init(num_blocks_, /*fill_ascending=*/true);
    kv_blocks_with_free_.init(num_blocks_, false);
    reclaimable_kv_blocks_.init(num_blocks_, false);
  }

  int num_pages() const noexcept { return num_pages_; }
  int num_blocks() const noexcept { return num_blocks_; }
  int pages_per_block() const noexcept { return pages_per_block_; }
  int empty_block_count() const noexcept { return empty_blocks_list_.size(); }
  bool is_unified_mode() const noexcept { return unified_mode_; }
  int ring_block_cost_in_kv_pages() const noexcept { return unified_mode_ ? pages_per_block_ : 0; }

  // O(1) free page count.
  int free_count() const noexcept {
    int total = kv_only_free_.size();
    if (unified_mode_) {
      total += open_kv_free_pages_;
      total += empty_blocks_list_.size() * pages_per_block_;
    }
    return total;
  }

  // O(1) evictable page count (pages with active_refs == 0 && cache_refs > 0).
  int evictable_count() const noexcept { return evictable_pages_; }

  int available_for_admission() const noexcept { return free_count() + evictable_count(); }

  // Returns true iff at least one ring block is currently Empty or can be reclaimed by evicting non-protected cached
  // pages from a Kv block with zero active_refs. O(1) when protected_pages == nullptr.
  bool has_available_ring_block(const std::vector<bool>* protected_pages = nullptr) const noexcept {
    if (!unified_mode_ && !dedicated_ring_mode_) return true;
    if (!empty_blocks_list_.empty()) return true;
    if (!unified_mode_) return false;
    if (!protected_pages) return !reclaimable_kv_blocks_.empty();
    bool found = false;
    reclaimable_kv_blocks_.for_each([&](int b) -> bool {
      const int p0 = kv_only_pages_ + b * pages_per_block_;
      bool has_protected = false;
      for (int off = 0; off < pages_per_block_; ++off) {
        const int p = p0 + off;
        if (std::size_t(p) < protected_pages->size() && (*protected_pages)[std::size_t(p)]) {
          has_protected = true;
          break;
        }
      }
      if (!has_protected) {
        found = true;
        return false;  // stop early
      }
      return true;
    });
    return found;
  }

  int block_start_page(int block_idx) const {
    if (block_idx < 0 || block_idx >= num_blocks_) throw std::out_of_range("PagedKvPagePool: block_idx out of range");
    return kv_only_pages_ + block_idx * pages_per_block_;
  }

  // O(1) sliding-ring block allocation (pops from back of empty_blocks_list_, opposite the low-index Kv zone).
  // Sets `needs_zero_out = true` iff the block previously held KV pages (may contain arbitrary FP8 bit patterns).
  int alloc_ring_block(bool& needs_zero_out) {
    needs_zero_out = false;
    const int b = empty_blocks_list_.pop_back();
    if (b < 0) return -1;
    BlockState& bs = blocks_[std::size_t(b)];
    if (bs.kind != BlockKind::Empty) throw std::logic_error("PagedKvPagePool: corrupted empty_blocks_list");
    bs.kind = BlockKind::Ring;
    needs_zero_out = bs.dirty_from_kv;
    bs.dirty_from_kv = false;
    return b;
  }

  // O(1) sliding-ring block release (recycles to back of empty_blocks_list_).
  void free_ring_block(int block_idx) {
    if (block_idx < 0 || block_idx >= num_blocks_) throw std::out_of_range("PagedKvPagePool: block_idx out of range");
    BlockState& bs = blocks_[std::size_t(block_idx)];
    if (bs.kind != BlockKind::Ring) throw std::logic_error("PagedKvPagePool: freeing non-Ring block");
    bs.kind = BlockKind::Empty;
    empty_blocks_list_.push_back(block_idx);
  }

  int active_refs(int p) const {
    check_page(p);
    return active_refs_[std::size_t(p)];
  }
  int cache_refs(int p) const {
    check_page(p);
    return cache_refs_[std::size_t(p)];
  }
  bool is_committed(int p) const {
    check_page(p);
    return committed_[std::size_t(p)];
  }

  // O(1) private page allocation (active_refs = 1, cache_refs = 0, committed = false).
  int alloc_private_page() {
    int p = -1;
    if (!kv_only_free_.empty()) {
      p = kv_only_free_.pop_front();
    } else if (unified_mode_) {
      if (!kv_blocks_with_free_.empty()) {
        // Pack into an already-open Kv block in O(1) so upper Empty blocks remain available for sliding rings.
        const int b = kv_blocks_with_free_.front();
        BlockState& bs = blocks_[std::size_t(b)];
        if (bs.kind != BlockKind::Kv || bs.live_pages >= pages_per_block_)
          throw std::logic_error("PagedKvPagePool: corrupted kv_blocks_with_free state");
        if (bs.free_head != IntrusiveFreeList::kInvalid) {
          p = bs.free_head;
          bs.free_head = block_page_next_free_[std::size_t(p)];
          block_page_next_free_[std::size_t(p)] = IntrusiveFreeList::kInvalid;
        } else {
          if (bs.next_unopened >= pages_per_block_)
            throw std::logic_error("PagedKvPagePool: corrupted Kv block bump cursor");
          p = kv_only_pages_ + b * pages_per_block_ + bs.next_unopened;
          ++bs.next_unopened;
        }
        ++bs.live_pages;
        --open_kv_free_pages_;
        if (bs.active_pages == 0 && reclaimable_kv_blocks_.contains(b)) {
          reclaimable_kv_blocks_.remove(b);
        }
        ++bs.active_pages;
        if (bs.live_pages == pages_per_block_) {
          kv_blocks_with_free_.remove(b);
        }
      } else if (!empty_blocks_list_.empty()) {
        // Open an Empty block from the low-index front in O(1) with zero page-list initialization loop.
        const int b = empty_blocks_list_.pop_front();
        BlockState& bs = blocks_[std::size_t(b)];
        if (bs.kind != BlockKind::Empty) throw std::logic_error("PagedKvPagePool: corrupted empty_blocks_list");
        bs.kind = BlockKind::Kv;
        bs.dirty_from_kv = true;
        bs.live_pages = 1;
        bs.active_pages = 1;
        bs.next_unopened = 1;
        bs.free_head = IntrusiveFreeList::kInvalid;
        p = kv_only_pages_ + b * pages_per_block_;
        open_kv_free_pages_ += (pages_per_block_ - 1);
        if (pages_per_block_ > 1) {
          kv_blocks_with_free_.push_front(b);
        }
      }
    }
    if (p < 0) return -1;
    const auto idx = std::size_t(p);
    if (active_refs_[idx] != 0 || cache_refs_[idx] != 0 || committed_[idx])
      throw std::logic_error("PagedKvPagePool: corrupted free page state");
    active_refs_[idx] = 1;
    return p;
  }

  // O(1) retains an already-committed immutable page for a new active slot (zero-copy sharing).
  void retain_committed_page(int p) {
    check_page(p);
    const auto idx = std::size_t(p);
    if (!committed_[idx] || (active_refs_[idx] == 0 && cache_refs_[idx] == 0))
      throw std::logic_error("PagedKvPagePool: cannot retain uncommitted or unowned page");
    if (active_refs_[idx] == 0) {
      if (cache_refs_[idx] > 0) --evictable_pages_;
      if (unified_mode_ && p >= kv_only_pages_) {
        const int b = (p - kv_only_pages_) / pages_per_block_;
        BlockState& bs = blocks_[std::size_t(b)];
        if (bs.active_pages == 0 && reclaimable_kv_blocks_.contains(b)) {
          reclaimable_kv_blocks_.remove(b);
        }
        ++bs.active_pages;
      }
    }
    ++active_refs_[idx];
  }

  // O(1) releases one active-slot reference; returns page to free pool iff no active or cache refs remain.
  void release_active_page(int p) {
    check_page(p);
    const auto idx = std::size_t(p);
    if (active_refs_[idx] <= 0) throw std::logic_error("PagedKvPagePool: active_refs underflow");
    --active_refs_[idx];
    if (active_refs_[idx] == 0) {
      if (unified_mode_ && p >= kv_only_pages_) {
        const int b = (p - kv_only_pages_) / pages_per_block_;
        --blocks_[std::size_t(b)].active_pages;
      }
      if (cache_refs_[idx] > 0) {
        ++evictable_pages_;
        if (unified_mode_ && p >= kv_only_pages_) {
          const int b = (p - kv_only_pages_) / pages_per_block_;
          const BlockState& bs = blocks_[std::size_t(b)];
          if (bs.active_pages == 0 && bs.live_pages > 0 && !reclaimable_kv_blocks_.contains(b)) {
            reclaimable_kv_blocks_.push_back(b);
          }
        }
      } else {
        committed_[idx] = false;
        return_freed_page(p);
      }
    }
  }

  // O(1) marks an active slot's full page as committed immutable and adds a cache reference.
  // Caller MUST have synchronized the GPU stream that wrote all 64 rows of `p` before calling this.
  void pin_for_cache(int p) {
    check_page(p);
    const auto idx = std::size_t(p);
    if (active_refs_[idx] <= 0 && !committed_[idx])
      throw std::logic_error("PagedKvPagePool: cannot pin unowned uncommitted page");
    if (active_refs_[idx] == 0 && cache_refs_[idx] == 0) ++evictable_pages_;
    committed_[idx] = true;
    ++cache_refs_[idx];
  }

  // O(1) removes one cache reference; returns page to free pool iff no active or cache refs remain.
  void unpin_from_cache(int p) {
    check_page(p);
    const auto idx = std::size_t(p);
    if (cache_refs_[idx] <= 0) throw std::logic_error("PagedKvPagePool: cache_refs underflow");
    --cache_refs_[idx];
    if (active_refs_[idx] == 0 && cache_refs_[idx] == 0) {
      --evictable_pages_;
      committed_[idx] = false;
      return_freed_page(p);
    }
  }

  // O(1) marks an active slot's full page as committed immutable for zero-copy CoW sharing
  // (does NOT add a cache_ref; caller ensures stream sync before freezing).
  void commit_active_page(int p) {
    check_page(p);
    const auto idx = std::size_t(p);
    if (active_refs_[idx] <= 0) {
      throw std::logic_error("PagedKvPagePool: cannot commit unowned page");
    }
    committed_[idx] = true;
  }

  // O(K) zero-copy CoW fork retention over K committed parent pages: bumps active_refs for every
  // page with ZERO new page allocation and ZERO parent KV byte copies (atomic rollback on error).
  void cow_retain_parent_pages(std::span<const int> parent_committed_pages) {
    std::size_t retained = 0;
    try {
      for (int p : parent_committed_pages) {
        retain_committed_page(p);
        ++retained;
      }
    } catch (...) {
      for (std::size_t i = 0; i < retained; ++i) {
        release_active_page(parent_committed_pages[i]);
      }
      throw;
    }
    ++cow_accounting_.cow_forks_total;
    cow_accounting_.cow_parent_pages_shared += parent_committed_pages.size();
    // Explicit zero-copy accounting invariant: parent pages are shared by page-table reference only.
    cow_accounting_.cow_parent_bytes_copied_on_fork += 0u;
  }

  // O(1) allocates a private divergent KV page for a CoW child branch and records accounting.
  int cow_alloc_private_page() {
    const int p = alloc_private_page();
    if (p >= 0) ++cow_accounting_.cow_private_pages_allocated;
    return p;
  }

  // Releases pages dropped during loop-witness snap-back or counterfactual sibling pruning.
  // Returns the number of physical pages that actually returned to free lists (active==0 && cache==0).
  int cow_release_pages(std::span<const int> pages_to_drop, bool is_snapback) {
    const int free_before = free_count();
    for (int p : pages_to_drop) {
      release_active_page(p);
    }
    const int reclaimed = std::max(0, free_count() - free_before);
    if (is_snapback) {
      ++cow_accounting_.cow_snapbacks_total;
      cow_accounting_.cow_pages_reclaimed_on_snapback += static_cast<std::uint64_t>(reclaimed);
    } else {
      cow_accounting_.cow_pages_reclaimed_on_prune += static_cast<std::uint64_t>(reclaimed);
    }
    return reclaimed;
  }

  const CowPoolAccounting& cow_accounting() const noexcept { return cow_accounting_; }

  // Exhaustive O(num_pages + num_blocks) consistency audit for unit & fuzz testing.
  [[nodiscard]] bool verify_invariants() const noexcept {
    if (!kv_only_free_.verify_invariants() || !empty_blocks_list_.verify_invariants() ||
        !kv_blocks_with_free_.verify_invariants() || !reclaimable_kv_blocks_.verify_invariants()) {
      return false;
    }
    int brute_evictable = 0;
    for (int p = 0; p < num_pages_; ++p) {
      const auto idx = std::size_t(p);
      if (active_refs_[idx] < 0 || cache_refs_[idx] < 0) return false;
      if (active_refs_[idx] == 0 && cache_refs_[idx] > 0) ++brute_evictable;
      if (active_refs_[idx] == 0 && cache_refs_[idx] == 0 && committed_[idx]) return false;
      if (p < kv_only_pages_) {
        const bool should_free = (active_refs_[idx] == 0 && cache_refs_[idx] == 0);
        if (kv_only_free_.contains(p) != should_free) return false;
      }
    }
    if (brute_evictable != evictable_pages_) return false;

    int brute_empty = 0;
    int brute_open_kv_free = 0;
    for (int b = 0; b < num_blocks_; ++b) {
      const BlockState& bs = blocks_[std::size_t(b)];
      if (bs.kind == BlockKind::Empty) {
        ++brute_empty;
        if (!empty_blocks_list_.contains(b)) return false;
        if (kv_blocks_with_free_.contains(b) || reclaimable_kv_blocks_.contains(b)) return false;
        if (bs.live_pages != 0 || bs.active_pages != 0) return false;
      } else if (bs.kind == BlockKind::Ring) {
        if (empty_blocks_list_.contains(b) || kv_blocks_with_free_.contains(b) || reclaimable_kv_blocks_.contains(b)) {
          return false;
        }
      } else {
        if (!unified_mode_) return false;
        if (empty_blocks_list_.contains(b)) return false;
        const int p0 = kv_only_pages_ + b * pages_per_block_;
        int live = 0, active = 0;
        for (int off = 0; off < pages_per_block_; ++off) {
          const int p = p0 + off;
          if (active_refs_[std::size_t(p)] > 0 || cache_refs_[std::size_t(p)] > 0) ++live;
          if (active_refs_[std::size_t(p)] > 0) ++active;
        }
        if (live != bs.live_pages || active != bs.active_pages || live <= 0 || live > pages_per_block_) return false;
        const int blk_free = pages_per_block_ - live;
        brute_open_kv_free += blk_free;
        if (kv_blocks_with_free_.contains(b) != (blk_free > 0)) return false;
        if (reclaimable_kv_blocks_.contains(b) != (active == 0)) return false;
      }
    }
    if (brute_empty != empty_blocks_list_.size()) return false;
    if (brute_open_kv_free != open_kv_free_pages_) return false;
    return true;
  }

 private:
  struct BlockState {
    BlockKind kind = BlockKind::Empty;
    int live_pages = 0;
    int active_pages = 0;
    int next_unopened = 0;
    std::int32_t free_head = IntrusiveFreeList::kInvalid;
    bool dirty_from_kv = false;
  };

  void check_page(int p) const {
    if (p < 0 || p >= num_pages_) throw std::out_of_range("PagedKvPagePool: page id out of range");
  }

  void return_freed_page(int p) {
    if (!unified_mode_ || p < kv_only_pages_) {
      kv_only_free_.push_front(p);
      return;
    }
    const int b = (p - kv_only_pages_) / pages_per_block_;
    BlockState& bs = blocks_[std::size_t(b)];
    if (bs.kind != BlockKind::Kv || bs.live_pages <= 0)
      throw std::logic_error("PagedKvPagePool: corrupted Kv block state on release");
    --bs.live_pages;
    if (bs.live_pages == 0) {
      open_kv_free_pages_ -= (pages_per_block_ - 1);
      if (kv_blocks_with_free_.contains(b)) kv_blocks_with_free_.remove(b);
      if (reclaimable_kv_blocks_.contains(b)) reclaimable_kv_blocks_.remove(b);
      bs.kind = BlockKind::Empty;
      bs.next_unopened = 0;
      bs.free_head = IntrusiveFreeList::kInvalid;
      empty_blocks_list_.push_front(b);
    } else {
      block_page_next_free_[std::size_t(p)] = bs.free_head;
      bs.free_head = p;
      ++open_kv_free_pages_;
      if (!kv_blocks_with_free_.contains(b)) kv_blocks_with_free_.push_front(b);
      if (bs.active_pages == 0 && !reclaimable_kv_blocks_.contains(b)) {
        reclaimable_kv_blocks_.push_back(b);
      }
    }
  }

  bool unified_mode_ = false;
  bool dedicated_ring_mode_ = false;
  int num_pages_ = 0;
  int kv_only_pages_ = 0;
  int pages_per_block_ = 0;
  int num_blocks_ = 0;
  CowPoolAccounting cow_accounting_{};
  int open_kv_free_pages_ = 0;
  int evictable_pages_ = 0;
  std::vector<int> active_refs_;
  std::vector<int> cache_refs_;
  std::vector<bool> committed_;
  std::vector<std::int32_t> block_page_next_free_;
  IntrusiveFreeList kv_only_free_;
  IntrusiveFreeList empty_blocks_list_;
  IntrusiveFreeList kv_blocks_with_free_;
  IntrusiveFreeList reclaimable_kv_blocks_;
  std::vector<BlockState> blocks_;
};

template <typename Payload>
struct BatchPrefixEntry {
  std::uint64_t id = 0;
  StateIdentity identity{};
  std::uint64_t identity_hash = 0;
  std::vector<std::int32_t> tokens;  // exact prefix [0, L)
  std::uint64_t prefix_hash = 0;     // index accelerator ONLY
  std::vector<int> committed_pages;  // floor(L / kPageSize) physical pages pinned in PagedKvPagePool
  int tail_tokens = 0;               // L % kPageSize (0..63), stored privately inside Payload
  std::size_t private_vram_bytes = 0;
  bool is_root = false;
  Payload payload{};
};

template <typename Payload>
class BatchPrefixCache {
 public:
  using Entry = BatchPrefixEntry<Payload>;

  void set_vram_budget(std::size_t budget_bytes) noexcept {
    stats_.vram_budget_bytes = budget_bytes;
  }

  std::size_t vram_budget_bytes() const noexcept { return stats_.vram_budget_bytes; }
  std::size_t size() const noexcept { return entries_.size(); }
  const PrefixCacheStats& stats() const noexcept { return stats_; }

  void record_d2d_restore(std::size_t bytes) noexcept { stats_.d2d_restore_bytes += bytes; }
  void record_d2d_park(std::size_t bytes) noexcept { stats_.d2d_park_bytes += bytes; }

  // Non-mutating longest-prefix lookup for prompt-aware admission checks (does not touch LRU or stats).
  const Entry* find_longest_prefix_const(const StateIdentity& identity,
                                         std::span<const std::int32_t> prompt_ids) const {
    if (prompt_ids.empty() || entries_.empty()) return nullptr;
    const std::uint64_t id_hash = hash_state_identity(identity);
    const Entry* best = nullptr;
    std::size_t best_len = 0;
    for (const Entry& e : entries_) {
      if (e.identity_hash != id_hash) continue;
      const std::size_t len = e.tokens.size();
      if (len == 0 || len > prompt_ids.size() || len <= best_len) continue;
      if (!(e.identity == identity)) continue;
      if (std::equal(e.tokens.begin(), e.tokens.end(), prompt_ids.begin())) {
        best = &e;
        best_len = len;
        if (best_len == prompt_ids.size()) break;
      }
    }
    return best;
  }

  // Counts physical KV pages with active_refs == 0 that can be freed by evicting cached entries other than
  // `protected_entry_id` (0 = none). Used by prompt-aware admission checks so shared committed pages of the
  // matched hit are never counted as evictable while non-overlapping cached pages are.
  int reclaimable_pages_excluding(const PagedKvPagePool& pool, std::uint64_t protected_entry_id = 0) const {
    const int base = pool.evictable_count();
    if (protected_entry_id == 0 || base == 0) return base;
    const auto found = id_index_.find(protected_entry_id);
    if (found == id_index_.end()) return base;
    int held_by_protected = 0;
    for (int p : found->second->committed_pages) {
      if (pool.active_refs(p) == 0 && pool.cache_refs(p) > 0) ++held_by_protected;
    }
    return base > held_by_protected ? (base - held_by_protected) : 0;
  }

  // Finds the longest exact prefix entry matching both StateIdentity::operator== and exact token IDs.
  // Moves the matched entry to MRU position on hit. Returns nullptr on miss.
  const Entry* find_longest_prefix(const StateIdentity& identity, std::span<const std::int32_t> prompt_ids) {
    if (prompt_ids.empty() || entries_.empty()) return nullptr;
    const std::uint64_t id_hash = hash_state_identity(identity);

    auto best = entries_.end();
    std::size_t best_len = 0;
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      if (it->identity_hash != id_hash) continue;
      const std::size_t len = it->tokens.size();
      if (len == 0 || len > prompt_ids.size() || len <= best_len) continue;
      if (!(it->identity == identity)) continue;
      if (std::equal(it->tokens.begin(), it->tokens.end(), prompt_ids.begin())) {
        best = it;
        best_len = len;
        if (best_len == prompt_ids.size()) break;  // cannot beat exact full-prompt match
      }
    }
    if (best == entries_.end()) return nullptr;
    // Promote to MRU (front of list).
    if (best != entries_.begin()) entries_.splice(entries_.begin(), entries_, best);
    return &(*best);
  }

  // Returns true iff an exact (identity, tokens) entry already exists (and promotes it to MRU).
  // Uses exact_index_ strictly as an accelerator; always verifies exact StateIdentity::operator== and std::equal.
  bool touch_exact(const StateIdentity& identity, std::span<const std::int32_t> tokens) {
    const std::uint64_t id_hash = hash_state_identity(identity);
    const std::uint64_t tok_hash = hash_token_prefix(tokens);
    const auto range = exact_index_.equal_range(exact_key(id_hash, tok_hash));
    for (auto mit = range.first; mit != range.second; ++mit) {
      auto it = mit->second;
      if (it->identity_hash != id_hash || it->prefix_hash != tok_hash) continue;
      if (it->tokens.size() != tokens.size()) continue;
      if (!(it->identity == identity)) continue;
      if (std::equal(it->tokens.begin(), it->tokens.end(), tokens.begin())) {
        if (it != entries_.begin()) entries_.splice(entries_.begin(), entries_, it);
        return true;
      }
    }
    return false;
  }

  // Returns true iff at least one ring block is already Empty or can be reclaimed by evicting non-protected cached
  // entries from a Kv block with zero active_refs.
  bool can_obtain_ring_block_excluding(const PagedKvPagePool& pool, std::uint64_t protected_entry_id = 0) const {
    if (pool.empty_block_count() > 0 || !pool.is_unified_mode()) {
      return pool.has_available_ring_block(nullptr);
    }
    if (protected_entry_id == 0) {
      return pool.has_available_ring_block(nullptr);
    }
    const auto found = id_index_.find(protected_entry_id);
    if (found == id_index_.end()) {
      return pool.has_available_ring_block(nullptr);
    }
    std::vector<bool> prot(std::size_t(pool.num_pages()), false);
    for (int p : found->second->committed_pages) {
      if (p >= 0 && p < pool.num_pages()) prot[std::size_t(p)] = true;
    }
    return pool.has_available_ring_block(&prot);
  }

  // Evicts LRU entries until pool.empty_block_count() >= 1 (or no evictable entry remains).
  int ensure_empty_ring_block(PagedKvPagePool& pool, std::uint64_t protected_entry_id = 0) {
    int evicted = 0;
    for (int pass = 0; pass < 2 && pool.empty_block_count() == 0; ++pass) {
      const bool allow_root = (pass == 1);
      auto it = entries_.end();
      while (it != entries_.begin() && pool.empty_block_count() == 0) {
        auto victim = std::prev(it);
        if (victim->id == protected_entry_id || (!allow_root && victim->is_root)) {
          it = victim;
          continue;
        }
        evict_entry(pool, victim);
        ++evicted;
      }
    }
    return evicted;
  }

  // Evicts LRU entries until pool.free_count() >= needed_free_pages (or no evictable entry remains).
  // Skips `protected_entry_id` so the entry currently being restored is never evicted out from under itself.
  // Returns number of evicted cache entries.
  int ensure_free_pages(PagedKvPagePool& pool, int needed_free_pages, std::uint64_t protected_entry_id = 0) {
    int evicted = 0;
    // First pass: prefer evicting non-root LRU entries; second pass: evict root entries too if still needed.
    for (int pass = 0; pass < 2 && pool.free_count() < needed_free_pages; ++pass) {
      const bool allow_root = (pass == 1);
      auto it = entries_.end();
      while (it != entries_.begin() && pool.free_count() < needed_free_pages) {
        auto victim = std::prev(it);
        if (victim->id == protected_entry_id || (!allow_root && victim->is_root)) {
          it = victim;
          continue;
        }
        evict_entry(pool, victim);
        ++evicted;
      }
    }
    return evicted;
  }

  // Evicts LRU entries until private VRAM usage + needed_bytes <= vram_budget_bytes (or empty).
  int ensure_private_vram(PagedKvPagePool& pool, std::size_t needed_bytes, std::uint64_t protected_entry_id = 0) {
    int evicted = 0;
    for (int pass = 0; pass < 2 && stats_.vram_used_bytes + needed_bytes > stats_.vram_budget_bytes; ++pass) {
      const bool allow_root = (pass == 1);
      auto it = entries_.end();
      while (it != entries_.begin() && stats_.vram_used_bytes + needed_bytes > stats_.vram_budget_bytes) {
        auto victim = std::prev(it);
        if (victim->id == protected_entry_id || (!allow_root && victim->is_root)) {
          it = victim;
          continue;
        }
        evict_entry(pool, victim);
        ++evicted;
      }
    }
    return evicted;
  }

  // Publishes a new entry after stream sync. Caller provides committed page ids (currently owned by an active slot);
  // this function pins them in `pool`. Returns {published, evictions}.
  std::pair<bool, int> publish(PagedKvPagePool& pool, Entry entry) {
    if (entry.tokens.empty() || stats_.vram_budget_bytes == 0 || entry.private_vram_bytes > stats_.vram_budget_bytes) {
      return {false, 0};
    }
    if (touch_exact(entry.identity, entry.tokens)) {
      return {false, 0};
    }
    const int evicted = ensure_private_vram(pool, entry.private_vram_bytes);
    if (stats_.vram_used_bytes + entry.private_vram_bytes > stats_.vram_budget_bytes) {
      return {false, evicted};
    }
    // Transactional publish: perform all potentially-throwing allocations (list node + hash-index nodes) BEFORE
    // pinning pages in `pool` or updating counters, rolling back cleanly on any exception.
    std::list<Entry> node;
    node.push_front(std::move(entry));
    auto node_it = node.begin();
    Entry& inserted = *node_it;
    const std::uint64_t assigned_id = next_id_ + 1;
    inserted.id = assigned_id;
    inserted.identity_hash = hash_state_identity(inserted.identity);
    inserted.prefix_hash = hash_token_prefix(inserted.tokens);
    const std::uint64_t ekey = exact_key(inserted.identity_hash, inserted.prefix_hash);

    auto id_ins = id_index_.emplace(assigned_id, node_it);
    typename std::unordered_multimap<std::uint64_t, EntryIter>::iterator exact_ins;
    try {
      exact_ins = exact_index_.emplace(ekey, node_it);
    } catch (...) {
      id_index_.erase(id_ins.first);
      throw;
    }

    std::size_t pinned = 0;
    try {
      for (int p : inserted.committed_pages) {
        pool.pin_for_cache(p);
        ++pinned;
      }
    } catch (...) {
      for (std::size_t i = 0; i < pinned; ++i) pool.unpin_from_cache(inserted.committed_pages[i]);
      exact_index_.erase(exact_ins);
      id_index_.erase(id_ins.first);
      throw;
    }

    next_id_ = assigned_id;
    stats_.vram_used_bytes += inserted.private_vram_bytes;
    stats_.vram_peak_bytes = std::max(stats_.vram_peak_bytes, stats_.vram_used_bytes);
    ++stats_.vram_entries;
    if (inserted.is_root) ++stats_.root_entries;
    entries_.splice(entries_.begin(), node);
    return {true, evicted};
  }

  // Releases all cached entries (e.g. on VRAM allocation pressure or shutdown).
  int clear(PagedKvPagePool& pool, bool pressure_release = false) {
    int evicted = 0;
    while (!entries_.empty()) {
      evict_entry(pool, std::prev(entries_.end()));
      ++evicted;
    }
    if (pressure_release && evicted > 0) ++stats_.vram_pressure_releases;
    return evicted;
  }

 private:
  using EntryIter = typename std::list<Entry>::iterator;

  static std::uint64_t exact_key(std::uint64_t id_hash, std::uint64_t prefix_hash) noexcept {
    return id_hash ^ (prefix_hash * 0x9e3779b97f4a7c15ull);
  }

  void evict_entry(PagedKvPagePool& pool, EntryIter it) {
    id_index_.erase(it->id);
    const auto range = exact_index_.equal_range(exact_key(it->identity_hash, it->prefix_hash));
    for (auto mit = range.first; mit != range.second; ++mit) {
      if (mit->second == it) {
        exact_index_.erase(mit);
        break;
      }
    }
    for (int p : it->committed_pages) pool.unpin_from_cache(p);
    stats_.vram_used_bytes =
        (stats_.vram_used_bytes >= it->private_vram_bytes) ? (stats_.vram_used_bytes - it->private_vram_bytes) : 0;
    if (stats_.vram_entries > 0) --stats_.vram_entries;
    if (it->is_root && stats_.root_entries > 0) --stats_.root_entries;
    ++stats_.vram_evictions;
    entries_.erase(it);
  }

  std::uint64_t next_id_ = 0;
  std::list<Entry> entries_;  // MRU at front, LRU at back
  std::unordered_map<std::uint64_t, EntryIter> id_index_;
  std::unordered_multimap<std::uint64_t, EntryIter> exact_index_;
  PrefixCacheStats stats_{};
};

}  // namespace ingine::model
