// SPDX-License-Identifier: Apache-2.0
// CPU unit tests for promoted CowContextNode::cow_fork & CowContextTree over PagedKvPagePool:
//   1. Allocator-verified 0 B parent KV copy across multi-level CoW fork trees (legacy + unified pools).
//   2. Exact loop-witness KV snap-back (t_entry rollback + re-entry ban + killed_proof_ids non-resurrection).
//   3. Generalized MonkeySNARK fractal tournament (5 -> 3 -> 2 -> 1) and counterfactual blind multi-edit
//      branching across Inkling-2-Mini, Qwen, and GLM StateIdentity profiles with 0 leaked pages.
#include "ingine/cow_context_tree.h"

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ingine::model::CowContextNode;
using ingine::model::CowContextTree;
using ingine::model::CowLoopWitness;
using ingine::model::PagedKvPagePool;
using ingine::model::SnapBackResult;
using ingine::model::StateIdentity;
using ingine::model::TournamentRoundResult;

#define CHECK(cond)                                                                   \
  do {                                                                                \
    if (!(cond)) {                                                                    \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
      std::exit(1);                                                                   \
    }                                                                                 \
  } while (0)

StateIdentity make_family_identity(const std::string& family, std::uint8_t digest_tag) {
  StateIdentity id{};
  id.model_sha256[0] = digest_tag;
  id.act_dtype = 0;
  id.dense_fp8 = true;
  id.kv_format = 1;
  id.max_ctx = 65536;
  id.prefill_chunk = 3072;
  id.spec_enabled = false;
  id.cache_namespace = "cow:" + family;
  return id;
}

std::vector<std::int32_t> make_seq(int count, int base) {
  std::vector<std::int32_t> out(static_cast<std::size_t>(count));
  for (int i = 0; i < count; ++i) out[static_cast<std::size_t>(i)] = base + i;
  return out;
}

void test_zero_byte_parent_kv_copy_cow_fork(bool unified_pool) {
  PagedKvPagePool pool;
  if (unified_pool) {
    pool.init_unified(/*total_pages=*/64, /*pages_per_block=*/8, /*kv_page_cap=*/-1);
  } else {
    pool.init(/*num_pages=*/64);
  }
  CHECK(pool.verify_invariants());
  const int initial_free = pool.free_count();

  {
    CowContextTree tree(pool, /*page_size=*/64);
    // Parent root: 256 tokens = exactly 4 full committed pages.
    const auto root = tree.create_root("inkling2", make_family_identity("inkling2", 0x11), make_seq(256, 1000));
    CHECK(pool.free_count() == initial_free - 4);
    CHECK(pool.verify_invariants());

    const auto& rnode = tree.node(root);
    CHECK(rnode.private_pages.size() == 4u);
    for (int p : rnode.private_pages) {
      CHECK(pool.is_committed(p));
      CHECK(pool.active_refs(p) == 1);
    }

    // Fork 5 counterfactual siblings at page-aligned parent boundary:
    // MUST consume 0 new KV pages and copy 0 B of parent KV!
    const int free_before_fork = pool.free_count();
    const auto siblings = tree.fork_counterfactual_siblings(root, 5);
    CHECK(siblings.size() == 5u);
    CHECK(pool.free_count() == free_before_fork);
    CHECK(pool.cow_accounting().cow_forks_total == 5u);
    CHECK(pool.cow_accounting().cow_parent_pages_shared == 20u);
    CHECK(pool.cow_accounting().cow_parent_bytes_copied_on_fork == 0u);
    CHECK(pool.verify_invariants());

    for (int p : rnode.private_pages) {
      CHECK(pool.active_refs(p) == 6);  // root + 5 siblings
    }
    for (std::uint64_t sid : siblings) {
      const auto& sn = tree.node(sid);
      CHECK(sn.depth == 1);
      CHECK(sn.parent_kv_bytes_copied_on_fork == 0u);
      CHECK(sn.shared_parent_pages == rnode.private_pages);
      CHECK(sn.private_pages.empty());
    }

    // Diverge each sibling by 64 private tokens (1 private page each) and fork a grandchild (depth 2).
    for (std::size_t i = 0; i < siblings.size(); ++i) {
      tree.append_tokens(siblings[i], make_seq(64, 5000 + static_cast<int>(i) * 100));
    }
    CHECK(pool.free_count() == free_before_fork - 5);
    const std::uint64_t grandchild = tree.cow_fork(siblings[0]);
    CHECK(pool.free_count() == free_before_fork - 5);  // 0 pages allocated on aligned grandchild fork!
    CHECK(pool.cow_accounting().cow_parent_bytes_copied_on_fork == 0u);
    CHECK(tree.node(grandchild).depth == 2);
    CHECK(tree.node(grandchild).shared_parent_pages.size() == 5u);
    CHECK(pool.verify_invariants());

    // Partial-tail CoW fork (non-64-aligned): shares all full committed pages with 0 B parent copy
    // and allocates ONLY 1 private tail page so parent/child never race on partial pages.
    tree.append_tokens(grandchild, make_seq(17, 9000));
    const int free_before_partial = pool.free_count();
    const std::uint64_t partial_child = tree.cow_fork(grandchild);
    CHECK(pool.free_count() == free_before_partial - 1);  // strictly 1 private tail page
    CHECK(tree.node(partial_child).shared_parent_pages.size() == 5u);
    CHECK(tree.node(partial_child).private_pages.size() == 1u);
    CHECK(tree.node(partial_child).parent_kv_bytes_copied_on_fork == 0u);
    CHECK(pool.cow_accounting().cow_parent_bytes_copied_on_fork == 0u);
    CHECK(pool.verify_invariants());
  }

  // After CowContextTree destruction, 100% of pages MUST return cleanly to PagedKvPagePool!
  CHECK(pool.free_count() == initial_free);
  CHECK(pool.verify_invariants());
}

void test_exact_loop_witness_kv_snap_back_and_tombstone() {
  PagedKvPagePool pool;
  pool.init_unified(/*total_pages=*/48, /*pages_per_block=*/8, /*kv_page_cap=*/-1);
  const int initial_free = pool.free_count();

  CowContextTree tree(pool, /*page_size=*/64);
  // Start root with 128 tokens (2 committed pages).
  const auto root = tree.create_root("qwen4exp", make_family_identity("qwen4exp", 0x22), make_seq(128, 100));
  const auto live = tree.cow_fork(root);
  // Branch generates 192 tokens of looping drift (3 extra private pages, total 320 tokens).
  tree.append_tokens(live, make_seq(192, 7000));
  CHECK(tree.node(live).total_tokens == 320);
  CHECK(pool.free_count() == initial_free - 5);  // 2 shared root + 3 looping private pages

  CowLoopWitness witness;
  witness.witness_id = "loop-w1";
  witness.t_entry = 128;
  witness.cycle_period = 32;
  witness.banned_reentry_token = 7000;
  witness.witness_sha256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
  witness.recall_hint = "[VERIFIED_LEDGER] port_8443=8443";

  const SnapBackResult sb = tree.snap_back_on_loop_witness(live, witness);
  CHECK(sb.t_entry == 128);
  CHECK(sb.pages_reclaimed == 3);               // ALL 3 post-t_entry looping pages immediately reclaimed!
  CHECK(sb.parent_kv_bytes_copied == 0u);       // 0 B parent KV copy!
  CHECK(sb.banned_reentry_token == 7000);
  CHECK(sb.witness_tombstoned);
  CHECK(tree.is_proof_tombstoned(witness.witness_sha256));
  CHECK(!tree.node(live).alive && tree.node(live).tombstoned);
  CHECK(tree.node(sb.recovery_branch_id).alive);
  CHECK(tree.node(sb.recovery_branch_id).total_tokens == 128);
  CHECK(tree.node(sb.recovery_branch_id).banned_tokens.size() == 1u);
  CHECK(tree.node(sb.recovery_branch_id).banned_tokens[0] == 7000);
  CHECK(pool.free_count() == initial_free - 2);  // back to just the 2 shared root pages!
  CHECK(pool.cow_accounting().cow_parent_bytes_copied_on_fork == 0u);
  CHECK(pool.verify_invariants());

  // Attempting to replay/resurrect the tombstoned witness proof MUST fail closed!
  bool threw_replay = false;
  try {
    (void)tree.snap_back_on_loop_witness(sb.recovery_branch_id, witness);
  } catch (const std::invalid_argument&) {
    threw_replay = true;
  }
  CHECK(threw_replay);

  bool threw_admit = false;
  try {
    const std::vector<std::uint64_t> single = {sb.recovery_branch_id};
    (void)tree.admit_winner_and_prune_siblings(sb.recovery_branch_id, single, witness.witness_sha256);
  } catch (const std::invalid_argument&) {
    threw_admit = true;
  }
  CHECK(threw_admit);

  tree.release_all();
  CHECK(pool.free_count() == initial_free);
  CHECK(pool.verify_invariants());
}

void test_generalized_monkeysnark_across_inkling_qwen_glm() {
  struct FamilyCase {
    std::string family;
    std::uint8_t tag;
  };
  const std::vector<FamilyCase> families = {
      {"inkling2", 0x31},
      {"qwen3_5", 0x32},
      {"glm_flash", 0x33},
  };

  for (const auto& fc : families) {
    PagedKvPagePool pool;
    pool.init_unified(/*total_pages=*/96, /*pages_per_block=*/8, /*kv_page_cap=*/-1);
    const int initial_free = pool.free_count();

    CowContextTree tree(pool, /*page_size=*/64);
    // Shared 192-token problem prompt (3 committed pages).
    const auto root = tree.create_root(fc.family, make_family_identity(fc.family, fc.tag), make_seq(192, 400));
    CHECK(pool.free_count() == initial_free - 3);

    // Generalized #1003 Fractal Tournament: 5 -> 3 -> 2 -> 1 over shared CoW parent KV.
    const auto round0 = tree.fork_counterfactual_siblings(root, 5);
    CHECK(pool.free_count() == initial_free - 3);  // 0 pages allocated on 5-way fork!
    CHECK(pool.cow_accounting().cow_parent_bytes_copied_on_fork == 0u);

    // Each of the 5 counterfactual edits diverges by 64 private tokens (distinct last token = deterministic score).
    for (std::size_t i = 0; i < round0.size(); ++i) {
      tree.append_tokens(round0[i], make_seq(64, 10000 + static_cast<int>(i) * 500));
    }
    CHECK(pool.free_count() == initial_free - 8);  // 3 shared + 5 private

    auto score_branch = [](const CowContextNode& n) -> double {
      return n.tokens.empty() ? -1.0 : static_cast<double>(n.tokens.back());
    };

    // 5 -> 3: prunes 2 losers, reclaims 2 private pages immediately.
    const TournamentRoundResult r53 = tree.run_fractal_tournament_round(round0, 3, score_branch);
    CHECK(r53.survivors.size() == 3u && r53.pruned.size() == 2u);
    CHECK(r53.pages_reclaimed == 2);
    CHECK(pool.free_count() == initial_free - 6);
    CHECK(pool.verify_invariants());

    // Remaining 3 survivors advance by 64 more tokens (3 new private pages) -> 3 -> 2.
    for (std::uint64_t sid : r53.survivors) tree.append_tokens(sid, make_seq(64, 20000));
    const TournamentRoundResult r32 = tree.run_fractal_tournament_round(r53.survivors, 2, score_branch);
    CHECK(r32.survivors.size() == 2u && r32.pruned.size() == 1u);
    CHECK(r32.pages_reclaimed == 2);  // loser's 2 private pages reclaimed!
    CHECK(pool.verify_invariants());

    // Blind multi-edit counterfactual fork (#1149) on the 2 finalists before final 2 -> 1 admission!
    const auto cf_a = tree.cow_fork(r32.survivors[0]);
    const auto cf_b = tree.cow_fork(r32.survivors[1]);
    tree.append_tokens(cf_a, make_seq(64, 30500));
    tree.append_tokens(cf_b, make_seq(64, 30100));
    CHECK(pool.cow_accounting().cow_parent_bytes_copied_on_fork == 0u);

    const std::vector<std::uint64_t> finalists = {cf_a, cf_b};
    const TournamentRoundResult r21 = tree.run_fractal_tournament_round(finalists, 1, score_branch);
    CHECK(r21.survivors.size() == 1u);
    CHECK(r21.survivors[0] == cf_a);
    CHECK(r21.pages_reclaimed == 1);

    // Admit winner and prune remaining non-winner branches cleanly.
    const std::vector<std::uint64_t> cleanup = {r32.survivors[0], r32.survivors[1], cf_a};
    (void)tree.admit_winner_and_prune_siblings(cf_a, cleanup, "verified-winner-" + fc.family);
    CHECK(tree.node(cf_a).alive);
    CHECK(tree.node(cf_a).model_family == fc.family);
    CHECK(tree.stats().parent_kv_bytes_copied_on_fork == 0u);
    CHECK(pool.verify_invariants());

    // Final release: 0 leaked pages across the entire pool!
    tree.release_all();
    CHECK(pool.free_count() == initial_free);
    CHECK(pool.verify_invariants());
  }
}

void test_tournament_dedup_nan_guard_and_atomic_recurrent_rollback() {
  // 1. Duplicate candidate branch IDs in run_fractal_tournament_round must never prune the winning survivor.
  {
    PagedKvPagePool pool;
    pool.init(/*num_pages=*/16);
    const int initial_free = pool.free_count();
    CowContextTree tree(pool, /*page_size=*/64);
    const auto root = tree.create_root("inkling2", make_family_identity("inkling2", 0x51), make_seq(64, 1));
    const auto b1 = tree.cow_fork(root);
    const auto b2 = tree.cow_fork(root);
    tree.append_tokens(b1, make_seq(16, 100));
    tree.append_tokens(b2, make_seq(16, 200));

    auto score_fn = [&](const CowContextNode& n) -> double { return (n.branch_id == b1) ? 10.0 : 1.0; };
    const std::vector<std::uint64_t> dup_candidates = {b1, b1, b2};
    const TournamentRoundResult res = tree.run_fractal_tournament_round(dup_candidates, 1, score_fn);
    CHECK(res.survivors.size() == 1u && res.survivors[0] == b1);
    CHECK(res.pruned.size() == 1u && res.pruned[0] == b2);
    CHECK(tree.node(b1).alive && !tree.node(b1).tombstoned);
    CHECK(!tree.node(b2).alive && tree.node(b2).tombstoned);
    CHECK(pool.verify_invariants());

    // Asking for target_survivors=2 when only 1 unique alive branch {b1, b1} is given must throw.
    bool threw_dup_count = false;
    try {
      const std::vector<std::uint64_t> only_b1 = {b1, b1};
      (void)tree.run_fractal_tournament_round(only_b1, 2, score_fn);
    } catch (const std::invalid_argument&) {
      threw_dup_count = true;
    }
    CHECK(threw_dup_count);

    // 2. NaN and +/-Inf scores must fail closed without mutating any branch.
    const auto b3 = tree.cow_fork(root);
    for (double bad_score : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(),
                             -std::numeric_limits<double>::infinity()}) {
      bool threw_nan = false;
      try {
        const std::vector<std::uint64_t> cands = {b1, b3};
        (void)tree.run_fractal_tournament_round(
            cands, 1, [&](const CowContextNode& n) -> double { return (n.branch_id == b3) ? bad_score : 5.0; });
      } catch (const std::invalid_argument&) {
        threw_nan = true;
      }
      CHECK(threw_nan);
      CHECK(tree.node(b1).alive && tree.node(b3).alive);
    }

    tree.release_all();
    CHECK(pool.free_count() == initial_free);
    CHECK(pool.verify_invariants());
  }

  // 3. Recurrent-state soundness guard: historical fork/snap-back fails closed when active sliding/conv
  //    state exists without a checkpoint; live-frontier fork and checkpointed rollback succeed.
  {
    bool threw_hist_fork = false;
    try {
      ingine::model::require_recurrent_state_sound_for_cow(/*target_tokens=*/64, /*current_tokens=*/128,
                                                           /*has_active_recurrent_state=*/true,
                                                           /*has_recurrent_checkpoint=*/false,
                                                           "BatchGenerator::cow_fork_slot");
    } catch (const std::invalid_argument&) {
      threw_hist_fork = true;
    }
    CHECK(threw_hist_fork);

    // Live-frontier fork (target == current) and checkpointed rollback succeed cleanly.
    ingine::model::require_recurrent_state_sound_for_cow(128, 128, true, false, "BatchGenerator::cow_fork_slot");
    ingine::model::require_recurrent_state_sound_for_cow(64, 128, true, true, "BatchGenerator::cow_snap_back_slot");
    ingine::model::require_recurrent_state_sound_for_cow(64, 128, false, false, "BatchGenerator::cow_snap_back_slot");
  }

  // 4. OOM-atomic slot snap-back: mid-page tail privatization must allocate BEFORE dropping trailing pages
  //    or mutating slot_pages, preserving all pages and pool invariants on OOM.
  {
    PagedKvPagePool pool;
    pool.init(/*num_pages=*/3);
    const int p0 = pool.cow_alloc_private_page();
    const int p1 = pool.cow_alloc_private_page();
    const int p2 = pool.cow_alloc_private_page();
    CHECK(p0 >= 0 && p1 >= 0 && p2 >= 0);
    pool.commit_active_page(p0);
    pool.commit_active_page(p1);
    CHECK(pool.free_count() == 0);

    std::vector<int> slot_pages = {p0, p1, p2};
    const std::vector<int> before_pages = slot_pages;

    // Historical snap-back on active recurrent model fails closed before touching pool or slot_pages.
    bool threw_recurrent = false;
    try {
      (void)ingine::model::prepare_atomic_slot_snap_back(pool, slot_pages, /*cur_pos=*/150, /*t_entry=*/100,
                                                         /*page_size=*/64, /*has_active_recurrent_state=*/true);
    } catch (const std::invalid_argument&) {
      threw_recurrent = true;
    }
    CHECK(threw_recurrent);
    CHECK(slot_pages == before_pages);
    CHECK(pool.free_count() == 0);
    CHECK(pool.verify_invariants());

    // Mid-page tail OOM (0 free pages) on non-recurrent path fails atomically: ZERO pages dropped!
    bool threw_oom = false;
    try {
      (void)ingine::model::prepare_atomic_slot_snap_back(pool, slot_pages, /*cur_pos=*/150, /*t_entry=*/100,
                                                         /*page_size=*/64, /*has_active_recurrent_state=*/false);
    } catch (const std::runtime_error&) {
      threw_oom = true;
    }
    CHECK(threw_oom);
    CHECK(slot_pages == before_pages);
    CHECK(pool.free_count() == 0);
    CHECK(pool.verify_invariants());

    // Release all pages cleanly.
    pool.cow_release_pages(slot_pages, /*is_snapback=*/false);
    CHECK(pool.free_count() == 3);
    CHECK(pool.verify_invariants());
  }

  // With 1 free page available, atomic prepare + commit succeeds, privatizes p1, and drops p2 cleanly.
  {
    PagedKvPagePool pool;
    pool.init(/*num_pages=*/4);
    const int p0 = pool.cow_alloc_private_page();
    const int p1 = pool.cow_alloc_private_page();
    const int p2 = pool.cow_alloc_private_page();
    pool.commit_active_page(p0);
    pool.commit_active_page(p1);
    std::vector<int> slot_pages = {p0, p1, p2};

    const auto plan = ingine::model::prepare_atomic_slot_snap_back(
        pool, slot_pages, /*cur_pos=*/150, /*t_entry=*/100, /*page_size=*/64, /*has_active_recurrent_state=*/false);
    CHECK(plan.needs_tail_priv && plan.old_committed_tail == p1 && plan.new_private_tail >= 0);
    CHECK(plan.dropped_pages.size() == 1u && plan.dropped_pages[0] == p2);
    const int reclaimed = ingine::model::commit_atomic_slot_snap_back(pool, slot_pages, plan);
    CHECK(reclaimed == 1);
    CHECK(slot_pages.size() == 2u);
    CHECK(slot_pages[0] == p0 && slot_pages[1] == plan.new_private_tail);
    CHECK(!pool.is_committed(slot_pages[1]));
    CHECK(pool.verify_invariants());

    pool.cow_release_pages(slot_pages, /*is_snapback=*/false);
    CHECK(pool.free_count() == 4);
    CHECK(pool.verify_invariants());
  }
}

}  // namespace

int main() {
  test_zero_byte_parent_kv_copy_cow_fork(/*unified_pool=*/false);
  std::printf("PASS zero_byte_parent_kv_copy_cow_fork[legacy]\n");
  test_zero_byte_parent_kv_copy_cow_fork(/*unified_pool=*/true);
  std::printf("PASS zero_byte_parent_kv_copy_cow_fork[unified]\n");
  test_exact_loop_witness_kv_snap_back_and_tombstone();
  std::printf("PASS exact_loop_witness_kv_snap_back_and_tombstone\n");
  test_generalized_monkeysnark_across_inkling_qwen_glm();
  std::printf("PASS generalized_monkeysnark_across_inkling_qwen_glm\n");
  test_tournament_dedup_nan_guard_and_atomic_recurrent_rollback();
  std::printf("PASS tournament_dedup_nan_guard_and_atomic_recurrent_rollback\n");
  std::printf("5/5 cow context fork tests passed\n");
  return 0;
}
