// SPDX-License-Identifier: Apache-2.0
// Pure C++20, CUDA-free promoted Copy-on-Write KV context tree (`CowContextNode::cow_fork`)
// backed by `PagedKvPagePool`, generalizing:
//   1. Exact loop-witness KV snap-back (`t_entry` rollback + re-entry ban + tombstoned proof ID), and
//   2. Model-agnostic MonkeySNARK counterfactual multi-edit branching and fractal tournament pruning
//      (e.g. 5 -> 3 -> 2 -> 1) across Inkling-2-Mini, Qwen, DeepSeek, and GLM.
//
// Core invariant: `CowContextNode::cow_fork` retains committed parent KV pages in `PagedKvPagePool`
// with allocator-verified 0 B parent KV page copy (`cow_parent_bytes_copied_on_fork == 0`).
#pragma once

#include "core/sha256.h"
#include "ingine/prefix_cache.h"
#include "model/batch_prefix_cache.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ingine::model {

// Exact loop witness emitted by a sequence loop detector or host verifier for CoW KV snap-back.
struct CowLoopWitness {
  std::string witness_id;
  int t_entry = 0;                       // token position where the cycle began (snap-back target)
  int cycle_period = 0;                  // cycle length in tokens (must be >= 1)
  std::int32_t banned_reentry_token = -1;  // token ID banned on the recovery branch at t_entry
  std::string witness_sha256;            // cryptographic proof ID added to killed_proof_ids tombstone set
  std::string recall_hint;               // optional Verified Ledger recall hint injected after snap-back
};

struct SnapBackResult {
  std::uint64_t recovery_branch_id = 0;
  std::uint64_t tombstoned_branch_id = 0;
  int t_entry = 0;
  int pages_reclaimed = 0;
  std::uint64_t parent_kv_bytes_copied = 0;  // strictly 0 B over committed pages <= t_entry
  std::int32_t banned_reentry_token = -1;
  bool witness_tombstoned = false;
  std::string recall_hint;
};

struct TournamentRoundResult {
  std::vector<std::uint64_t> survivors;
  std::vector<std::uint64_t> pruned;
  int pages_reclaimed = 0;
};

struct CowTreeStats {
  std::uint64_t cow_forks_total = 0;
  std::uint64_t parent_pages_shared = 0;
  std::uint64_t parent_kv_bytes_copied_on_fork = 0;
  std::uint64_t private_pages_allocated = 0;
  std::uint64_t snapbacks_total = 0;
  std::uint64_t pages_reclaimed_on_snapback = 0;
  std::uint64_t pages_reclaimed_on_prune = 0;
  std::uint64_t tombstoned_proofs = 0;
  std::uint64_t pruned_branches = 0;
  std::uint64_t active_branches = 0;
};

// Promoted Copy-on-Write KV context branch node backed by `PagedKvPagePool`.
struct CowContextNode {
  std::uint64_t branch_id = 0;
  std::uint64_t parent_branch_id = 0;
  int depth = 0;
  std::string model_family = "inkling2";  // model-agnostic: inkling2 | qwen3_5 | qwen4exp | glm_flash | deepseek_v4
  StateIdentity identity{};
  int page_size = 64;
  int inherited_tokens = 0;
  int total_tokens = 0;
  // Ordered physical page IDs covering [0, total_tokens):
  //   - shared_parent_pages: read-only committed pages inherited from parent via zero-copy retain_committed_page.
  //   - private_pages: pages allocated strictly for this branch's divergent tokens (full committed + optional tail).
  std::vector<int> shared_parent_pages;
  std::vector<int> private_pages;
  std::vector<std::int32_t> tokens;
  std::vector<std::int32_t> banned_tokens;
  std::string parent_merkle_root;
  std::string merkle_root;
  std::uint64_t parent_kv_bytes_copied_on_fork = 0;
  bool alive = true;
  bool tombstoned = false;
  std::string tombstone_reason;

  // All physical page IDs owned/retained by this branch in logical page order.
  std::vector<int> all_pages() const {
    std::vector<int> out;
    out.reserve(shared_parent_pages.size() + private_pages.size());
    out.insert(out.end(), shared_parent_pages.begin(), shared_parent_pages.end());
    out.insert(out.end(), private_pages.begin(), private_pages.end());
    return out;
  }

  static std::string compute_merkle_root(std::string_view parent_root, std::uint64_t id,
                                         std::string_view family, std::span<const std::int32_t> toks) {
    Sha256 h;
    h.update(parent_root.data(), parent_root.size());
    const char sep = '|';
    h.update(&sep, 1);
    h.update(&id, sizeof(id));
    h.update(&sep, 1);
    h.update(family.data(), family.size());
    h.update(&sep, 1);
    if (!toks.empty()) {
      h.update(toks.data(), toks.size() * sizeof(std::int32_t));
    }
    return sha256_hex(h.finish());
  }

  // Zero-copy Copy-on-Write fork of `parent` at `fork_at_tokens` (-1 => full parent.total_tokens).
  // Commits full pages of `parent` covering [0, aligned_fork_tokens) and retains them in `pool`
  // via `cow_retain_parent_pages` with allocator-verified 0 B parent KV page copy.
  static CowContextNode cow_fork(const CowContextNode& parent, std::uint64_t child_branch_id, PagedKvPagePool& pool,
                                 int fork_at_tokens = -1) {
    if (!parent.alive || parent.tombstoned) {
      throw std::invalid_argument("CowContextNode::cow_fork: cannot fork dead or tombstoned parent branch");
    }
    const int target_tokens = (fork_at_tokens < 0) ? parent.total_tokens : fork_at_tokens;
    if (target_tokens < 0 || target_tokens > parent.total_tokens) {
      throw std::out_of_range("CowContextNode::cow_fork: fork_at_tokens out of range");
    }
    const std::vector<int> parent_pages = parent.all_pages();
    const int full_pages = target_tokens / parent.page_size;
    if (full_pages > static_cast<int>(parent_pages.size())) {
      throw std::logic_error("CowContextNode::cow_fork: parent page table shorter than full_pages");
    }

    // Freeze any full parent pages before sharing (idempotent if already committed).
    std::vector<int> to_share;
    to_share.reserve(static_cast<std::size_t>(full_pages));
    for (int i = 0; i < full_pages; ++i) {
      const int p = parent_pages[static_cast<std::size_t>(i)];
      if (!pool.is_committed(p)) {
        pool.commit_active_page(p);
      }
      to_share.push_back(p);
    }

    // Zero-copy retention in PagedKvPagePool (bumps active_refs; 0 B parent KV copied!).
    const std::uint64_t copied_before = pool.cow_accounting().cow_parent_bytes_copied_on_fork;
    pool.cow_retain_parent_pages(to_share);
    const std::uint64_t copied_after = pool.cow_accounting().cow_parent_bytes_copied_on_fork;

    CowContextNode child;
    child.branch_id = child_branch_id;
    child.parent_branch_id = parent.branch_id;
    child.depth = parent.depth + 1;
    child.model_family = parent.model_family;
    child.identity = parent.identity;
    child.page_size = parent.page_size;
    child.inherited_tokens = target_tokens;
    child.total_tokens = target_tokens;
    child.shared_parent_pages = std::move(to_share);
    child.tokens.assign(parent.tokens.begin(), parent.tokens.begin() + static_cast<std::ptrdiff_t>(target_tokens));
    child.banned_tokens = parent.banned_tokens;
    child.parent_merkle_root = parent.merkle_root;
    child.parent_kv_bytes_copied_on_fork = copied_after - copied_before;

    // If fork_at_tokens falls mid-page, allocate a fresh private tail page for the child so the
    // child's future divergent tokens NEVER mutate the parent's partial tail page.
    const int tail_tokens = target_tokens % parent.page_size;
    if (tail_tokens > 0) {
      const int p_tail = pool.cow_alloc_private_page();
      if (p_tail < 0) {
        pool.cow_release_pages(child.shared_parent_pages, /*is_snapback=*/false);
        throw std::runtime_error("CowContextNode::cow_fork: out of KV pages for partial tail page");
      }
      child.private_pages.push_back(p_tail);
    }

    child.merkle_root =
        compute_merkle_root(child.parent_merkle_root, child.branch_id, child.model_family, child.tokens);
    return child;
  }
};

// Manages a multi-level Copy-on-Write KV context tree over a `PagedKvPagePool`, enforcing:
//   - Allocator-verified 0 B parent KV page copy on every fork,
//   - Tombstone non-resurrection (`killed_proof_ids`),
//   - Exact loop-witness `t_entry` KV snap-back, and
//   - Generalized MonkeySNARK counterfactual sibling branching & fractal tournament pruning.
class CowContextTree {
 public:
  explicit CowContextTree(PagedKvPagePool& pool, int page_size = 64)
      : pool_(pool), page_size_(page_size) {
    if (page_size_ < 1) throw std::invalid_argument("CowContextTree: page_size must be >= 1");
  }

  ~CowContextTree() { release_all(); }
  CowContextTree(const CowContextTree&) = delete;
  CowContextTree& operator=(const CowContextTree&) = delete;

  // Creates a root context branch for any model family (inkling2, qwen3_5, qwen4exp, glm_flash, deepseek_v4).
  std::uint64_t create_root(std::string model_family, const StateIdentity& identity,
                            std::span<const std::int32_t> prompt_tokens) {
    const std::uint64_t id = next_branch_id_++;
    const int n_toks = static_cast<int>(prompt_tokens.size());
    const int needed_pages = (n_toks + page_size_ - 1) / page_size_;
    std::vector<int> alloced;
    alloced.reserve(static_cast<std::size_t>(needed_pages));
    try {
      for (int i = 0; i < needed_pages; ++i) {
        const int p = pool_.cow_alloc_private_page();
        if (p < 0) throw std::runtime_error("CowContextTree::create_root: insufficient KV pages");
        alloced.push_back(p);
      }
    } catch (...) {
      for (int p : alloced) pool_.release_active_page(p);
      throw;
    }

    const int full_pages = n_toks / page_size_;
    for (int i = 0; i < full_pages; ++i) {
      pool_.commit_active_page(alloced[static_cast<std::size_t>(i)]);
    }

    CowContextNode root;
    root.branch_id = id;
    root.parent_branch_id = 0;
    root.depth = 0;
    root.model_family = std::move(model_family);
    root.identity = identity;
    root.page_size = page_size_;
    root.inherited_tokens = 0;
    root.total_tokens = n_toks;
    root.private_pages = std::move(alloced);
    root.tokens.assign(prompt_tokens.begin(), prompt_tokens.end());
    root.parent_merkle_root = std::string(64, '0');
    root.merkle_root =
        CowContextNode::compute_merkle_root(root.parent_merkle_root, root.branch_id, root.model_family, root.tokens);
    branches_.emplace(id, std::move(root));
    return id;
  }

  // Appends generated or injected tokens to a live branch, allocating ONLY private divergent pages
  // and never mutating any shared parent page.
  void append_tokens(std::uint64_t branch_id, std::span<const std::int32_t> new_tokens) {
    CowContextNode& node = require_alive_mut(branch_id);
    if (new_tokens.empty()) return;
    const int new_total = node.total_tokens + static_cast<int>(new_tokens.size());
    const int needed_total_pages = (new_total + page_size_ - 1) / page_size_;
    const int current_total_pages =
        static_cast<int>(node.shared_parent_pages.size() + node.private_pages.size());
    const int add = std::max(0, needed_total_pages - current_total_pages);

    std::vector<int> newly_alloced;
    newly_alloced.reserve(static_cast<std::size_t>(add));
    try {
      for (int i = 0; i < add; ++i) {
        const int p = pool_.cow_alloc_private_page();
        if (p < 0) throw std::runtime_error("CowContextTree::append_tokens: insufficient KV pages");
        newly_alloced.push_back(p);
      }
    } catch (...) {
      for (int p : newly_alloced) pool_.release_active_page(p);
      throw;
    }

    node.private_pages.insert(node.private_pages.end(), newly_alloced.begin(), newly_alloced.end());
    node.tokens.insert(node.tokens.end(), new_tokens.begin(), new_tokens.end());
    node.total_tokens = new_total;

    // Commit any private pages that are now completely filled (64/64 rows).
    const int full_pages_total = node.total_tokens / page_size_;
    const int shared_count = static_cast<int>(node.shared_parent_pages.size());
    const int full_private = std::max(0, full_pages_total - shared_count);
    for (int i = 0; i < full_private && i < static_cast<int>(node.private_pages.size()); ++i) {
      const int p = node.private_pages[static_cast<std::size_t>(i)];
      if (!pool_.is_committed(p)) pool_.commit_active_page(p);
    }

    node.merkle_root =
        CowContextNode::compute_merkle_root(node.parent_merkle_root, node.branch_id, node.model_family, node.tokens);
  }

  // Zero-copy CoW fork of `parent_branch_id` at `fork_at_tokens` (-1 => full parent length).
  std::uint64_t cow_fork(std::uint64_t parent_branch_id, int fork_at_tokens = -1) {
    const CowContextNode& parent = require_alive(parent_branch_id);
    const std::uint64_t child_id = next_branch_id_++;
    CowContextNode child = CowContextNode::cow_fork(parent, child_id, pool_, fork_at_tokens);
    branches_.emplace(child_id, std::move(child));
    return child_id;
  }

  // Hook 1: Exact loop-witness KV snap-back.
  // Tombstones `witness.witness_sha256` (non-resurrectable), forks a clean recovery child at
  // `witness.t_entry` with 0 B parent KV copy + `banned_reentry_token`, and drops all post-`t_entry`
  // pages of the looping branch back to `PagedKvPagePool`.
  SnapBackResult snap_back_on_loop_witness(std::uint64_t looping_branch_id, const CowLoopWitness& witness) {
    if (witness.witness_sha256.empty()) {
      throw std::invalid_argument("snap_back_on_loop_witness: witness_sha256 is required");
    }
    if (witness.cycle_period < 1) {
      throw std::invalid_argument("snap_back_on_loop_witness: cycle_period must be >= 1");
    }
    if (killed_proof_ids_.count(witness.witness_sha256)) {
      throw std::invalid_argument("snap_back_on_loop_witness: witness proof is already tombstoned (non-resurrectable)");
    }

    const CowContextNode& looping = require_alive(looping_branch_id);
    if (witness.t_entry < 0 || witness.t_entry > looping.total_tokens) {
      throw std::out_of_range("snap_back_on_loop_witness: t_entry out of range");
    }

    // 1. Zero-copy CoW fork clean recovery branch at exact `t_entry` BEFORE releasing looping branch.
    const std::uint64_t recovery_id = cow_fork(looping_branch_id, witness.t_entry);
    CowContextNode& rec = branches_.at(recovery_id);
    if (witness.banned_reentry_token >= 0 &&
        std::find(rec.banned_tokens.begin(), rec.banned_tokens.end(), witness.banned_reentry_token) ==
            rec.banned_tokens.end()) {
      rec.banned_tokens.push_back(witness.banned_reentry_token);
    }

    // 2. Tombstone the loop witness proof ID and release ALL pages held by the looping branch
    //    (shared <= t_entry pages stay alive via recovery branch; post-t_entry pages return to free pool!).
    killed_proof_ids_.insert(witness.witness_sha256);
    CowContextNode& dead = branches_.at(looping_branch_id);
    const std::vector<int> dead_pages = dead.all_pages();
    const int reclaimed = pool_.cow_release_pages(dead_pages, /*is_snapback=*/true);
    dead.shared_parent_pages.clear();
    dead.private_pages.clear();
    dead.alive = false;
    dead.tombstoned = true;
    dead.tombstone_reason = "loop_witness:" + witness.witness_id;
    ++pruned_branches_;

    SnapBackResult out;
    out.recovery_branch_id = recovery_id;
    out.tombstoned_branch_id = looping_branch_id;
    out.t_entry = witness.t_entry;
    out.pages_reclaimed = reclaimed;
    out.parent_kv_bytes_copied = rec.parent_kv_bytes_copied_on_fork;
    out.banned_reentry_token = witness.banned_reentry_token;
    out.witness_tombstoned = true;
    out.recall_hint = witness.recall_hint;
    return out;
  }

  // Hook 2a: Generalized MonkeySNARK blind counterfactual sibling forking (#1003 & #1149).
  // Forks `count` isolated CoW branches from `parent_branch_id` with 0 B parent KV page copy.
  std::vector<std::uint64_t> fork_counterfactual_siblings(std::uint64_t parent_branch_id, int count,
                                                        int fork_at_tokens = -1) {
    if (count < 1) throw std::invalid_argument("fork_counterfactual_siblings: count must be >= 1");
    (void)require_alive(parent_branch_id);
    std::vector<std::uint64_t> children;
    children.reserve(static_cast<std::size_t>(count));
    try {
      for (int i = 0; i < count; ++i) {
        children.push_back(cow_fork(parent_branch_id, fork_at_tokens));
      }
    } catch (...) {
      for (std::uint64_t cid : children) release_branch(cid, "fork_rollback");
      throw;
    }
    return children;
  }

  // Hook 2b: Admits a verified winner branch (refusing tombstoned proofs fail-closed) and prunes
  // all losing siblings, reclaiming 100% of losing private pages back into `PagedKvPagePool`.
  int admit_winner_and_prune_siblings(std::uint64_t winner_branch_id, std::span<const std::uint64_t> sibling_ids,
                                      std::string_view winner_receipt_sha256 = {}) {
    if (!winner_receipt_sha256.empty() && killed_proof_ids_.count(std::string(winner_receipt_sha256))) {
      throw std::invalid_argument("admit_winner_and_prune_siblings: cannot resurrect tombstoned proof");
    }
    (void)require_alive(winner_branch_id);
    std::unordered_set<std::uint64_t> seen;
    int total_reclaimed = 0;
    for (std::uint64_t bid : sibling_ids) {
      if (bid == winner_branch_id) continue;
      if (!seen.insert(bid).second) continue;
      total_reclaimed += release_branch(bid, "pruned_loser");
    }
    return total_reclaimed;
  }

  // Hook 2c: Executes one generalized fractal tournament round (e.g. 5 -> 3 -> 2 -> 1), keeping the
  // top `target_survivors` by caller-supplied verifier score and immediately pruning & reclaiming losers.
  // Deduplicates `candidate_ids` (first-seen order) so duplicate winner IDs can never be pruned, and
  // rejects non-finite (NaN / Inf) scores fail-closed to preserve strict weak ordering.
  TournamentRoundResult run_fractal_tournament_round(
      std::span<const std::uint64_t> candidate_ids, int target_survivors,
      const std::function<double(const CowContextNode&)>& score_fn) {
    std::vector<std::uint64_t> unique_ids;
    unique_ids.reserve(candidate_ids.size());
    std::unordered_set<std::uint64_t> seen;
    for (std::uint64_t id : candidate_ids) {
      if (seen.insert(id).second) unique_ids.push_back(id);
    }
    if (target_survivors < 1 || target_survivors > static_cast<int>(unique_ids.size())) {
      throw std::invalid_argument("run_fractal_tournament_round: invalid target_survivors");
    }
    struct Scored {
      std::uint64_t id;
      double score;
      std::size_t order;
    };
    std::vector<Scored> scored;
    scored.reserve(unique_ids.size());
    for (std::size_t i = 0; i < unique_ids.size(); ++i) {
      const CowContextNode& n = require_alive(unique_ids[i]);
      const double s = score_fn(n);
      if (!std::isfinite(s)) {
        throw std::invalid_argument("run_fractal_tournament_round: non-finite score (NaN/Inf)");
      }
      scored.push_back(Scored{n.branch_id, s, i});
    }
    std::stable_sort(scored.begin(), scored.end(), [](const Scored& a, const Scored& b) {
      if (a.score != b.score) return a.score > b.score;
      return a.order < b.order;
    });

    TournamentRoundResult res;
    for (std::size_t i = 0; i < scored.size(); ++i) {
      if (static_cast<int>(i) < target_survivors) {
        res.survivors.push_back(scored[i].id);
      } else {
        res.pruned.push_back(scored[i].id);
        res.pages_reclaimed += release_branch(scored[i].id, "tournament_pruned");
      }
    }
    return res;
  }

  void tombstone_proof(std::string proof_sha256) {
    if (!proof_sha256.empty()) killed_proof_ids_.insert(std::move(proof_sha256));
  }

  bool is_proof_tombstoned(std::string_view proof_sha256) const {
    return killed_proof_ids_.count(std::string(proof_sha256)) > 0;
  }

  int release_branch(std::uint64_t branch_id, std::string reason = "released") {
    auto it = branches_.find(branch_id);
    if (it == branches_.end() || !it->second.alive) return 0;
    CowContextNode& node = it->second;
    const std::vector<int> pages = node.all_pages();
    const int reclaimed = pool_.cow_release_pages(pages, /*is_snapback=*/false);
    node.shared_parent_pages.clear();
    node.private_pages.clear();
    node.alive = false;
    node.tombstoned = true;
    node.tombstone_reason = std::move(reason);
    ++pruned_branches_;
    return reclaimed;
  }

  void release_all() {
    for (auto& [id, node] : branches_) {
      if (!node.alive) continue;
      const std::vector<int> pages = node.all_pages();
      (void)pool_.cow_release_pages(pages, /*is_snapback=*/false);
      node.shared_parent_pages.clear();
      node.private_pages.clear();
      node.alive = false;
      node.tombstoned = true;
      node.tombstone_reason = "shutdown";
    }
  }

  const CowContextNode& node(std::uint64_t branch_id) const {
    const auto it = branches_.find(branch_id);
    if (it == branches_.end()) throw std::out_of_range("CowContextTree: unknown branch_id");
    return it->second;
  }

  CowTreeStats stats() const noexcept {
    const auto& acct = pool_.cow_accounting();
    CowTreeStats st;
    st.cow_forks_total = acct.cow_forks_total;
    st.parent_pages_shared = acct.cow_parent_pages_shared;
    st.parent_kv_bytes_copied_on_fork = acct.cow_parent_bytes_copied_on_fork;
    st.private_pages_allocated = acct.cow_private_pages_allocated;
    st.snapbacks_total = acct.cow_snapbacks_total;
    st.pages_reclaimed_on_snapback = acct.cow_pages_reclaimed_on_snapback;
    st.pages_reclaimed_on_prune = acct.cow_pages_reclaimed_on_prune;
    st.tombstoned_proofs = killed_proof_ids_.size();
    st.pruned_branches = pruned_branches_;
    for (const auto& [_, n] : branches_) {
      if (n.alive) ++st.active_branches;
    }
    return st;
  }

 private:
  const CowContextNode& require_alive(std::uint64_t branch_id) const {
    const auto it = branches_.find(branch_id);
    if (it == branches_.end() || !it->second.alive || it->second.tombstoned) {
      throw std::invalid_argument("CowContextTree: branch is missing or not alive");
    }
    return it->second;
  }

  CowContextNode& require_alive_mut(std::uint64_t branch_id) {
    const auto it = branches_.find(branch_id);
    if (it == branches_.end() || !it->second.alive || it->second.tombstoned) {
      throw std::invalid_argument("CowContextTree: branch is missing or not alive");
    }
    return it->second;
  }

  PagedKvPagePool& pool_;
  int page_size_ = 64;
  std::uint64_t next_branch_id_ = 1;
  std::uint64_t pruned_branches_ = 0;
  std::unordered_map<std::uint64_t, CowContextNode> branches_;
  std::unordered_set<std::string> killed_proof_ids_;
};

// Fail-closed recurrent-state soundness guard shared by BatchGenerator::cow_fork_slot and
// BatchGenerator::cow_snap_back_slot: rewinding full-attention KV to `target_tokens < current_tokens`
// on a model with active sliding-window or 4-tap convolution recurrent state MUST fail closed unless
// a matching recurrent-state checkpoint at `target_tokens` is available for restoration.
inline void require_recurrent_state_sound_for_cow(int target_tokens, int current_tokens,
                                                  bool has_active_recurrent_state,
                                                  bool has_recurrent_checkpoint, const char* op_name) {
  if (target_tokens < 0 || target_tokens > current_tokens) {
    throw std::out_of_range(std::string(op_name) + ": target_tokens out of range");
  }
  if (target_tokens < current_tokens && has_active_recurrent_state && !has_recurrent_checkpoint) {
    throw std::invalid_argument(
        std::string(op_name) +
        ": historical target_tokens < current_tokens requires recurrent-state checkpoint/replay "
        "on models with active sliding-window or conv state (fail-closed)");
  }
}

// Two-phase atomic slot snap-back plan for PagedKvPagePool-backed engines (BatchGenerator):
// Phase 1 (`prepare_atomic_slot_snap_back`) validates recurrent-state soundness and pre-allocates
// any required private mid-page tail copy BEFORE releasing trailing pages or mutating `slot_pages`
// or device `page_table`. If OOM occurs, zero pages are dropped and slot state remains intact.
struct CowSnapBackPlan {
  int keep_pages = 0;
  bool needs_tail_priv = false;
  int old_committed_tail = -1;
  int new_private_tail = -1;
  std::vector<int> dropped_pages;
};

inline CowSnapBackPlan prepare_atomic_slot_snap_back(
    PagedKvPagePool& pool, std::span<const int> current_slot_pages, int cur_pos, int t_entry, int page_size,
    bool has_active_recurrent_state, bool has_recurrent_checkpoint = false,
    const std::function<void()>& try_reclaim_one_page = {}) {
  require_recurrent_state_sound_for_cow(t_entry, cur_pos, has_active_recurrent_state, has_recurrent_checkpoint,
                                        "cow_snap_back_slot");
  CowSnapBackPlan plan;
  plan.keep_pages = (t_entry + page_size - 1) / page_size;
  if (plan.keep_pages > static_cast<int>(current_slot_pages.size())) {
    throw std::logic_error("cow_snap_back_slot: slot_pages shorter than keep_pages");
  }
  if (plan.keep_pages < static_cast<int>(current_slot_pages.size())) {
    plan.dropped_pages.assign(current_slot_pages.begin() + plan.keep_pages, current_slot_pages.end());
  }
  if (t_entry % page_size != 0 && plan.keep_pages > 0 &&
      pool.is_committed(current_slot_pages[static_cast<std::size_t>(plan.keep_pages - 1)])) {
    plan.needs_tail_priv = true;
    plan.old_committed_tail = current_slot_pages[static_cast<std::size_t>(plan.keep_pages - 1)];
    if (pool.free_count() < 1 && try_reclaim_one_page) try_reclaim_one_page();
    plan.new_private_tail = pool.cow_alloc_private_page();
    if (plan.new_private_tail < 0) {
      throw std::runtime_error("cow_snap_back_slot: out of pages for tail copy-on-write (slot state preserved)");
    }
  }
  return plan;
}

inline int commit_atomic_slot_snap_back(PagedKvPagePool& pool, std::vector<int>& slot_pages,
                                        const CowSnapBackPlan& plan) {
  int reclaimed = 0;
  if (!plan.dropped_pages.empty()) {
    reclaimed = pool.cow_release_pages(plan.dropped_pages, /*is_snapback=*/true);
    slot_pages.resize(static_cast<std::size_t>(plan.keep_pages));
  } else {
    (void)pool.cow_release_pages({}, /*is_snapback=*/true);
  }
  if (plan.needs_tail_priv) {
    slot_pages[static_cast<std::size_t>(plan.keep_pages - 1)] = plan.new_private_tail;
    pool.release_active_page(plan.old_committed_tail);
  }
  return reclaimed;
}

}  // namespace ingine::model
