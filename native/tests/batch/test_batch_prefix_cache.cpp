// CPU unit tests for Stage 2 (#825) refcounted paged full-KV pool & exact prefix checkpoint cache:
//   1. Page refcount lifecycle (active_refs, cache_refs, committed flag, never sharing partial pages).
//   2. Page boundaries (63/64/65/128/129), exact hit vs longest-prefix hit, root vs non-root LRU eviction.
//   3. Eviction with live sibling slots (shared pages stay pinned until active_refs == 0, then return to free).
//   4. Non-starvation guarantee: evictable cache pages NEVER starve active admission or decode page growth.
//   5. Protected entry during eviction (never evicts the checkpoint currently being restored).
//   6. Fail-closed StateIdentity isolation & hash-collision resistance (exact operator== and token-ID std::equal).
//   7. Root-prefix boundary validation (validate_root_prefix_tokens, including straddling PromptImage).
#include "ingine/generator.h"
#include "model/batch_prefix_cache.h"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ingine::model::BatchPrefixCache;
using ingine::model::BatchPrefixEntry;
using ingine::model::PagedKvPagePool;
using ingine::model::PromptImage;
using ingine::model::StateIdentity;

int g_failures = 0;
#define CHECK(cond)                                                                   \
  do {                                                                                \
    if (!(cond)) {                                                                    \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                                   \
    }                                                                                 \
  } while (0)

struct DummyPayload {
  int tag = 0;
};

StateIdentity make_id(const std::string& ns = "", bool dense_fp8 = true, std::uint32_t kv_fmt = 1) {
  StateIdentity id{};
  id.model_sha256[0] = 0x42;
  id.act_dtype = 0;
  id.dense_fp8 = dense_fp8;
  id.kv_format = kv_fmt;
  id.max_ctx = 4096;
  id.prefill_chunk = 3072;
  id.spec_enabled = false;
  id.cache_namespace = ns;
  return id;
}

std::vector<std::int32_t> make_tokens(int n, int base = 100) {
  std::vector<std::int32_t> t(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) t[static_cast<std::size_t>(i)] = base + i;
  return t;
}

void test_refcount_and_sibling_eviction() {
  PagedKvPagePool pool;
  pool.init(4);
  CHECK(pool.free_count() == 4);
  CHECK(pool.available_for_admission() == 4);

  BatchPrefixCache<DummyPayload> cache;
  cache.set_vram_budget(1024);

  // Slot 0 prefills 130 tokens -> 2 committed pages (0..127) + 1 private partial tail page (128..129).
  const int p0 = pool.alloc_private_page();
  const int p1 = pool.alloc_private_page();
  const int p_tail = pool.alloc_private_page();
  CHECK(pool.free_count() == 1);

  BatchPrefixEntry<DummyPayload> e;
  e.identity = make_id("t1");
  e.tokens = make_tokens(130);
  e.committed_pages = {p0, p1};
  e.tail_tokens = 2;
  e.private_vram_bytes = 256;
  e.payload = {1};
  auto [pub, ev] = cache.publish(pool, std::move(e));
  CHECK(pub && ev == 0);
  CHECK(pool.is_committed(p0) && pool.is_committed(p1));
  CHECK(!pool.is_committed(p_tail));  // partial tail NEVER shared/committed
  CHECK(pool.active_refs(p0) == 1 && pool.cache_refs(p0) == 1);

  // Sibling Slot 1 hits the 130-token prefix -> retains committed pages p0, p1 zero-copy, allocates its own tail.
  const auto* hit = cache.find_longest_prefix(make_id("t1"), make_tokens(140));
  CHECK(hit != nullptr && hit->tokens.size() == 130 && hit->tail_tokens == 2);
  pool.retain_committed_page(p0);
  pool.retain_committed_page(p1);
  const int p_tail1 = pool.alloc_private_page();
  CHECK(pool.free_count() == 0);
  CHECK(pool.active_refs(p0) == 2 && pool.cache_refs(p0) == 1);

  // Slot 0 finishes and releases its active refs; p0, p1 stay alive for sibling Slot 1 + cache.
  pool.release_active_page(p0);
  pool.release_active_page(p1);
  pool.release_active_page(p_tail);
  CHECK(pool.free_count() == 1);  // only p_tail freed
  CHECK(pool.active_refs(p0) == 1 && pool.cache_refs(p0) == 1);

  // Evict cache entry while sibling Slot 1 is STILL LIVE: p0, p1 must NOT be freed!
  const int evicted = cache.clear(pool);
  CHECK(evicted == 1);
  CHECK(pool.free_count() == 1);
  CHECK(pool.active_refs(p0) == 1 && pool.cache_refs(p0) == 0 && pool.is_committed(p0));

  // Once sibling Slot 1 finishes, p0, p1, and p_tail1 ALL return cleanly to free_pages!
  pool.release_active_page(p0);
  pool.release_active_page(p1);
  pool.release_active_page(p_tail1);
  CHECK(pool.free_count() == 4);
  CHECK(!pool.is_committed(p0) && !pool.is_committed(p1));
}

void test_non_starvation_and_protected_hit() {
  PagedKvPagePool pool;
  pool.init(4);
  BatchPrefixCache<DummyPayload> cache;
  cache.set_vram_budget(4096);

  // Publish 2 cached entries holding 2 pages each (total 4 pages = 100% of pool, zero active slots).
  int a0 = pool.alloc_private_page(), a1 = pool.alloc_private_page();
  {
    BatchPrefixEntry<DummyPayload> e;
    e.identity = make_id();
    e.tokens = make_tokens(128, 1000);
    e.committed_pages = {a0, a1};
    e.private_vram_bytes = 256;
    e.is_root = true;
    CHECK(cache.publish(pool, std::move(e)).first);
  }
  pool.release_active_page(a0);
  pool.release_active_page(a1);

  int b0 = pool.alloc_private_page(), b1 = pool.alloc_private_page();
  {
    BatchPrefixEntry<DummyPayload> e;
    e.identity = make_id();
    e.tokens = make_tokens(128, 2000);
    e.committed_pages = {b0, b1};
    e.private_vram_bytes = 256;
    e.is_root = false;
    CHECK(cache.publish(pool, std::move(e)).first);
  }
  pool.release_active_page(b0);
  pool.release_active_page(b1);

  CHECK(pool.free_count() == 0);
  CHECK(pool.evictable_count() == 4);
  CHECK(pool.available_for_admission() == 4);  // cache NEVER starves admission!

  // New request hits entry A (root, 128 toks) and needs 2 fresh pages for suffix -> must evict B, NEVER A!
  auto q = make_tokens(200, 1000);
  const auto* hit = cache.find_longest_prefix(make_id(), q);
  CHECK(hit != nullptr && hit->tokens.size() == 128 && hit->is_root);
  const std::uint64_t hit_id = hit->id;
  const int ev = cache.ensure_free_pages(pool, 2, hit_id);
  CHECK(ev == 1);
  CHECK(pool.free_count() == 2);
  CHECK(cache.size() == 1);
  // Hit entry A is still intact and pinned!
  CHECK(pool.cache_refs(a0) == 1 && pool.cache_refs(a1) == 1);

  // Even root entry gets evicted when an active request needs all 4 pages (non-starvation).
  const int ev2 = cache.ensure_free_pages(pool, 4, 0);
  CHECK(ev2 == 1);
  CHECK(pool.free_count() == 4);
  CHECK(cache.size() == 0);
}

void test_identity_isolation_and_exact_prefix_boundaries() {
  PagedKvPagePool pool;
  pool.init(16);
  BatchPrefixCache<DummyPayload> cache;
  cache.set_vram_budget(8192);

  // Publish page-boundary lengths 63, 64, 65 for identical base tokens in namespace "alpha".
  for (int len : {63, 64, 65}) {
    std::vector<int> pages;
    for (int i = 0; i < len / 64; ++i) pages.push_back(pool.alloc_private_page());
    BatchPrefixEntry<DummyPayload> e;
    e.identity = make_id("alpha");
    e.tokens = make_tokens(len, 500);
    e.committed_pages = pages;
    e.tail_tokens = len % 64;
    e.private_vram_bytes = 128;
    CHECK(cache.publish(pool, std::move(e)).first);
    for (int p : pages) pool.release_active_page(p);
  }

  // Exact longest-prefix lookup for 63, 64, 65, and 70 tokens.
  CHECK(cache.find_longest_prefix(make_id("alpha"), make_tokens(63, 500))->tokens.size() == 63);
  CHECK(cache.find_longest_prefix(make_id("alpha"), make_tokens(64, 500))->tokens.size() == 64);
  CHECK(cache.find_longest_prefix(make_id("alpha"), make_tokens(65, 500))->tokens.size() == 65);
  CHECK(cache.find_longest_prefix(make_id("alpha"), make_tokens(70, 500))->tokens.size() == 65);

  // Single-token divergence at index 63 -> must fall back cleanly to length-63 prefix, NOT 64/65!
  auto forked = make_tokens(70, 500);
  forked[63] = 999999;
  const auto* fhit = cache.find_longest_prefix(make_id("alpha"), forked);
  CHECK(fhit != nullptr && fhit->tokens.size() == 63);

  // Single-token divergence at index 0 -> clean miss!
  auto miss_tok = make_tokens(70, 500);
  miss_tok[0] = 888888;
  CHECK(cache.find_longest_prefix(make_id("alpha"), miss_tok) == nullptr);

  // Identity isolation: different namespace, dense_fp8, kv_format, prefill_chunk, persona, model_sha256 -> ALL MISS!
  const auto full = make_tokens(70, 500);
  CHECK(cache.find_longest_prefix(make_id("beta"), full) == nullptr);
  CHECK(cache.find_longest_prefix(make_id("alpha", false, 1), full) == nullptr);
  CHECK(cache.find_longest_prefix(make_id("alpha", true, 0), full) == nullptr);
  {
    auto id_chunk = make_id("alpha");
    id_chunk.prefill_chunk = 512;
    CHECK(cache.find_longest_prefix(id_chunk, full) == nullptr);
  }
  {
    auto id_persona = make_id("alpha");
    id_persona.persona_key = 7;
    id_persona.persona_fingerprint = "deadbeef";
    CHECK(cache.find_longest_prefix(id_persona, full) == nullptr);
  }
  {
    auto id_model = make_id("alpha");
    id_model.model_sha256[0] = 0x99;
    CHECK(cache.find_longest_prefix(id_model, full) == nullptr);
  }

  cache.clear(pool);
  CHECK(pool.free_count() == 16);
}

void test_private_vram_budget_and_root_validation() {
  PagedKvPagePool pool;
  pool.init(8);
  BatchPrefixCache<DummyPayload> cache;
  cache.set_vram_budget(300);

  auto add_entry = [&](int base) {
    int p = pool.alloc_private_page();
    BatchPrefixEntry<DummyPayload> e;
    e.identity = make_id();
    e.tokens = make_tokens(64, base);
    e.committed_pages = {p};
    e.private_vram_bytes = 200;
    auto res = cache.publish(pool, std::move(e));
    pool.release_active_page(p);
    return res;
  };

  CHECK(add_entry(100).first);
  CHECK(cache.stats().vram_used_bytes == 200);
  auto [pub2, ev2] = add_entry(200);
  CHECK(pub2 && ev2 == 1);  // 200 + 200 > 300 -> evicts first entry cleanly!
  CHECK(cache.stats().vram_used_bytes == 200);
  CHECK(cache.stats().vram_evictions == 1);
  CHECK(pool.free_count() == 7);

  // Zero budget disables caching cleanly.
  cache.clear(pool);
  cache.set_vram_budget(0);
  CHECK(!add_entry(300).first);
  CHECK(pool.free_count() == 8);

  // Root-prefix boundary validation (including straddling PromptImage).
  const auto ids = make_tokens(100);
  PromptImage img;
  img.pos = 40;
  img.height = 80;  // 2 rows
  img.width = 120;  // 3 cols -> 6 tokens [40, 46)
  std::vector<PromptImage> imgs = {img};
  CHECK(ingine::model::validate_root_prefix_tokens(ids, imgs, 0) == 0);
  CHECK(ingine::model::validate_root_prefix_tokens(ids, imgs, -5) == 0);
  CHECK(ingine::model::validate_root_prefix_tokens(ids, imgs, 101) == 0);
  CHECK(ingine::model::validate_root_prefix_tokens(ids, imgs, 40) == 40);
  CHECK(ingine::model::validate_root_prefix_tokens(ids, imgs, 43) == 0);  // straddles [40, 46)
  CHECK(ingine::model::validate_root_prefix_tokens(ids, imgs, 46) == 46);
  CHECK(ingine::model::validate_root_prefix_tokens(ids, imgs, 100) == 100);
}

struct ThrowingMovePayload {
  // >= 0: decrements on each move constructor and throws std::bad_alloc when it hits 0.
  // Setting throws_after_moves = 1 lets move #1 (constructing publish's by-value parameter) succeed
  // while move #2 (inside publish at list-node construction) throws — discriminating transactional publish
  // from pinning pages/counters before list insertion.
  int throws_after_moves = -1;
  ThrowingMovePayload() = default;
  ThrowingMovePayload(ThrowingMovePayload&& other) {
    if (other.throws_after_moves == 0) throw std::bad_alloc();
    throws_after_moves = other.throws_after_moves > 0 ? (other.throws_after_moves - 1) : -1;
    other.throws_after_moves = -1;
  }
  ThrowingMovePayload& operator=(ThrowingMovePayload&& other) {
    if (other.throws_after_moves == 0) throw std::bad_alloc();
    throws_after_moves = other.throws_after_moves > 0 ? (other.throws_after_moves - 1) : -1;
    other.throws_after_moves = -1;
    return *this;
  }
};

void test_transactional_publish_and_prompt_aware_admission() {
  // 1. Discriminating transactional publish(): move #1 enters publish() by value; move #2 inside list-node
  //    construction throws std::bad_alloc. Old non-transactional publish leaked cache_refs=1 & stats=1;
  //    transactional publish leaves zero leaked cache_refs or stats.
  {
    PagedKvPagePool pool;
    pool.init(4);
    BatchPrefixCache<ThrowingMovePayload> cache;
    cache.set_vram_budget(1024);

    int p0 = pool.alloc_private_page();
    BatchPrefixEntry<ThrowingMovePayload> bad;
    bad.identity = make_id("tx");
    bad.tokens = make_tokens(64, 10);
    bad.committed_pages = {p0};
    bad.private_vram_bytes = 256;
    bad.payload.throws_after_moves = 1;  // succeeds into param, throws inside node.push_front!

    bool threw = false;
    try {
      (void)cache.publish(pool, std::move(bad));
    } catch (const std::bad_alloc&) {
      threw = true;
    }
    CHECK(threw);
    CHECK(pool.cache_refs(p0) == 0);
    CHECK(cache.size() == 0);
    CHECK(cache.stats().vram_entries == 0);
    CHECK(cache.stats().vram_used_bytes == 0);

    // Subsequent valid publish on the same page succeeds cleanly.
    BatchPrefixEntry<ThrowingMovePayload> good;
    good.identity = make_id("tx");
    good.tokens = make_tokens(64, 10);
    good.committed_pages = {p0};
    good.private_vram_bytes = 256;
    good.payload.throws_after_moves = -1;
    auto [ok, ev] = cache.publish(pool, std::move(good));
    CHECK(ok && ev == 0);
    CHECK(pool.cache_refs(p0) == 1);
    CHECK(cache.stats().vram_entries == 1);
    pool.release_active_page(p0);
    cache.clear(pool);
    CHECK(pool.free_count() == 4);
  }

  // 2. Prompt-aware admission on a 6-page pool (astartes-maxima review scenario):
  //    Live sibling 1 owns 3 shared committed pages (192-tok exact prefix) + 1 private decode page -> 2 pages free.
  //    Sibling 2 with identical 192-tok prompt needs only 1 fresh page (4 - 3 = 1 <= 2 free), whereas a cold
  //    192-tok request needs 4 fresh pages (> 2 free).
  {
    PagedKvPagePool pool;
    pool.init(6);
    BatchPrefixCache<DummyPayload> cache;
    cache.set_vram_budget(4096);

    int p0 = pool.alloc_private_page();
    int p1 = pool.alloc_private_page();
    int p2 = pool.alloc_private_page();
    BatchPrefixEntry<DummyPayload> e192;
    e192.identity = make_id("sib");
    e192.tokens = make_tokens(192, 500);
    e192.committed_pages = {p0, p1, p2};
    e192.private_vram_bytes = 128;
    CHECK(cache.publish(pool, std::move(e192)).first);
    pool.release_active_page(p0);
    pool.release_active_page(p1);
    pool.release_active_page(p2);

    // Live sibling 1 retains the 3 shared pages + allocates 1 private decode page -> 2 free pages left.
    pool.retain_committed_page(p0);
    pool.retain_committed_page(p1);
    pool.retain_committed_page(p2);
    int p_dec1 = pool.alloc_private_page();
    CHECK(pool.free_count() == 2);

    const auto sib_tokens = make_tokens(192, 500);
    const auto* hit = cache.find_longest_prefix_const(make_id("sib"), sib_tokens);
    CHECK(hit != nullptr && hit->tokens.size() == 192);
    const int F = int(hit->tokens.size()) / 64;
    const int total_pages = (192 + 1 + 63) / 64;  // 4
    const int fresh_needed = total_pages - F;     // 1
    const int avail_for_sib = pool.free_count() + cache.reclaimable_pages_excluding(pool, hit->id);
    CHECK(fresh_needed == 1 && avail_for_sib == 2 && avail_for_sib >= fresh_needed);

    // Meanwhile an unrelated 192-tok prompt gets no hit and needs 4 > 2 pages -> cannot admit yet.
    const auto cold_tokens = make_tokens(192, 900);
    CHECK(cache.find_longest_prefix_const(make_id("sib"), cold_tokens) == nullptr);
    const int avail_for_cold = pool.free_count() + cache.reclaimable_pages_excluding(pool, 0);
    CHECK(avail_for_cold == 2 && avail_for_cold < total_pages);

    pool.release_active_page(p_dec1);
    pool.release_active_page(p0);
    pool.release_active_page(p1);
    pool.release_active_page(p2);
    cache.clear(pool);
    CHECK(pool.free_count() == 6);
  }
}

void test_unified_ring_kv_pool_invariants() {
  // 1. Unified block lifecycle: tail KV-only pages, low-index Kv packing, high-index Ring allocation, dirty_from_kv flag.
  {
    constexpr int P = 160;
    PagedKvPagePool pool;
    pool.init_unified(3 * P + 16, P);
    CHECK(pool.is_unified_mode());
    CHECK(pool.num_blocks() == 3);
    CHECK(pool.empty_block_count() == 3);
    CHECK(pool.ring_block_cost_in_kv_pages() == P);
    CHECK(pool.free_count() == 3 * P + 16);

    bool needs_zero = true;
    const int r0 = pool.alloc_ring_block(needs_zero);
    CHECK(r0 == 2 && !needs_zero);
    CHECK(pool.empty_block_count() == 2);
    CHECK(pool.free_count() == 2 * P + 16);

    // First 16 pages come from tail [0..15] without opening any unified block; 17th opens lowest block b=0.
    std::vector<int> held;
    for (int i = 0; i < 16; ++i) held.push_back(pool.alloc_private_page());
    CHECK(pool.empty_block_count() == 2);
    const int p_blk0 = pool.alloc_private_page();
    CHECK(p_blk0 >= 16 && p_blk0 < 16 + P);
    CHECK(pool.empty_block_count() == 1);
    CHECK(pool.free_count() == 2 * P - 1);

    // Releasing p_blk0 returns block 0 immediately back to Empty!
    pool.release_active_page(p_blk0);
    CHECK(pool.empty_block_count() == 2);
    CHECK(pool.free_count() == 2 * P);
    for (int p : held) pool.release_active_page(p);
    CHECK(pool.free_count() == 2 * P + 16);

    // Allocating blocks 1 and 0 as rings: block 1 was never Kv (needs_zero=false), block 0 was Kv (needs_zero=true)!
    const int r1 = pool.alloc_ring_block(needs_zero);
    CHECK(r1 == 1 && !needs_zero);
    const int r2 = pool.alloc_ring_block(needs_zero);
    CHECK(r2 == 0 && needs_zero);
    CHECK(pool.empty_block_count() == 0);
    CHECK(pool.free_count() == 16);

    // Re-allocating block 0 after Ring -> Empty -> Ring MUST NOT re-trigger needs_zero!
    pool.free_ring_block(r2);
    const int r2_again = pool.alloc_ring_block(needs_zero);
    CHECK(r2_again == 0 && !needs_zero);

    pool.free_ring_block(r0);
    pool.free_ring_block(r1);
    pool.free_ring_block(r2_again);
    CHECK(pool.empty_block_count() == 3 && pool.free_count() == 3 * P + 16);
  }

  // 2. Prefix cache eviction to reclaim a ring block while preserving protected hit_id + active-page protection.
  {
    constexpr int P = 4;  // small block size for crisp boundary testing
    PagedKvPagePool pool;
    pool.init_unified(3 * P, P);  // 3 unified blocks of 4 pages each, 0 tail
    BatchPrefixCache<DummyPayload> cache;
    cache.set_vram_budget(1 << 20);

    // Populate 3 cached entries, 1 filling each block (b=0: protected root, b=1: non-root, b=2: non-root).
    std::vector<std::uint64_t> ids;
    for (int b = 0; b < 3; ++b) {
      std::vector<int> pg;
      for (int i = 0; i < P; ++i) pg.push_back(pool.alloc_private_page());
      BatchPrefixEntry<DummyPayload> e;
      e.identity = make_id("ring-evict");
      e.tokens = make_tokens(P * 64, (b + 1) * 1000);
      e.committed_pages = pg;
      e.private_vram_bytes = 256;
      e.is_root = (b == 0);
      CHECK(cache.publish(pool, std::move(e)).first);
      for (int p : pg) pool.release_active_page(p);
      ids.push_back(cache.find_longest_prefix_const(make_id("ring-evict"), make_tokens(P * 64, (b + 1) * 1000))->id);
    }
    CHECK(pool.empty_block_count() == 0);
    CHECK(pool.free_count() == 0);
    CHECK(cache.can_obtain_ring_block_excluding(pool, ids[0]));

    // Ensure an empty ring block while protecting entry 0 (root in block 0): must evict another entry, never entry 0!
    const int ev = cache.ensure_empty_ring_block(pool, ids[0]);
    CHECK(ev == 1);
    CHECK(pool.empty_block_count() == 1);
    CHECK(cache.find_longest_prefix_const(make_id("ring-evict"), make_tokens(P * 64, 1000)) != nullptr);

    // If an active slot retains 1 page in every remaining Kv block AND no Empty blocks exist, ring acquisition fails closed!
    bool nz = false;
    const int rb = pool.alloc_ring_block(nz);
    CHECK(rb >= 0 && pool.empty_block_count() == 0);
    const auto* e0 = cache.find_longest_prefix_const(make_id("ring-evict"), make_tokens(P * 64, 1000));
    const auto* e1 = cache.find_longest_prefix_const(make_id("ring-evict"), make_tokens(P * 64, 2000));
    const auto* e2 = cache.find_longest_prefix_const(make_id("ring-evict"), make_tokens(P * 64, 3000));
    const auto* surviving = e1 ? e1 : e2;
    CHECK(e0 && surviving);
    pool.retain_committed_page(e0->committed_pages[0]);
    pool.retain_committed_page(surviving->committed_pages[0]);
    CHECK(!cache.can_obtain_ring_block_excluding(pool, 0));

    pool.release_active_page(e0->committed_pages[0]);
    pool.release_active_page(surviving->committed_pages[0]);
    pool.free_ring_block(rb);
    cache.clear(pool);
    CHECK(pool.empty_block_count() == 3 && pool.free_count() == 3 * P);
  }

  // 3. Explicit max_kv_tokens > 0 dedicated mode: ring blocks NEVER leak into KV page budget!
  {
    PagedKvPagePool pool;
    pool.init_unified(2 * 160 + 6, 160, /*kv_page_cap=*/6);
    CHECK(!pool.is_unified_mode());
    CHECK(pool.num_pages() == 6);
    CHECK(pool.free_count() == 6);
    CHECK(pool.ring_block_cost_in_kv_pages() == 0);
    bool nz = false;
    const int r0 = pool.alloc_ring_block(nz);
    const int r1 = pool.alloc_ring_block(nz);
    CHECK(r0 >= 0 && r1 >= 0 && pool.alloc_ring_block(nz) == -1);
    CHECK(pool.free_count() == 6);
    std::vector<int> kvs;
    for (int i = 0; i < 6; ++i) kvs.push_back(pool.alloc_private_page());
    CHECK(pool.alloc_private_page() == -1);
    for (int p : kvs) pool.release_active_page(p);
    pool.free_ring_block(r0);
    pool.free_ring_block(r1);
    CHECK(pool.free_count() == 6 && pool.empty_block_count() == 2);
  }

  // 4. High-concurrency zero-OOM stress simulation matching 32 GiB V100 B=64 8K (81 unified 160-MiB blocks + 16 tail):
  //    4K thinking (66 pages/slot) reaches >=55 concurrent slots; 2K (34 pages/slot) reaches full 64/64; ZERO OOM!
  for (const auto [lifetime_pages, expected_min_peak] : std::vector<std::pair<int, int>>{{66, 55}, {34, 64}}) {
    constexpr int P = 160;
    constexpr int kBlocks = 81;
    constexpr int kTail = 16;
    constexpr int kMaxBatch = 64;
    PagedKvPagePool pool;
    pool.init_unified(kBlocks * P + kTail, P);

    struct ActiveSlot {
      bool used = false;
      int ring_blk = -1;
      int max_pages = 0;
      std::vector<int> pages;
    };
    std::vector<ActiveSlot> slots(kMaxBatch);
    auto reserved_growth = [&]() {
      int r = 0;
      for (const auto& s : slots)
        if (s.used && s.max_pages > int(s.pages.size())) r += (s.max_pages - int(s.pages.size()));
      return r;
    };
    int pending = 192;
    int active = 0, peak_active = 0, completed = 0;
    bool any_oom = false;

    for (int tick = 0; tick < 2000 && (pending > 0 || active > 0); ++tick) {
      // Admit as many pending requests as pass exact admission check.
      while (pending > 0 && active < kMaxBatch) {
        if (pool.empty_block_count() == 0) break;
        const int need = lifetime_pages + reserved_growth() + pool.ring_block_cost_in_kv_pages();
        if (pool.available_for_admission() < need) break;
        bool nz = false;
        const int rb = pool.alloc_ring_block(nz);
        if (rb < 0) { any_oom = true; break; }
        int sidx = -1;
        for (int s = 0; s < kMaxBatch; ++s) {
          if (!slots[std::size_t(s)].used) { sidx = s; break; }
        }
        slots[std::size_t(sidx)].used = true;
        slots[std::size_t(sidx)].ring_blk = rb;
        slots[std::size_t(sidx)].max_pages = lifetime_pages;
        slots[std::size_t(sidx)].pages.clear();
        // Initial 2 prompt pages
        for (int k = 0; k < 2; ++k) {
          const int p = pool.alloc_private_page();
          if (p < 0) { any_oom = true; break; }
          slots[std::size_t(sidx)].pages.push_back(p);
        }
        --pending;
        ++active;
        peak_active = std::max(peak_active, active);
      }
      // Grow each active slot by 1 page per tick until max_pages, then retire.
      for (int s = 0; s < kMaxBatch; ++s) {
        auto& sl = slots[std::size_t(s)];
        if (!sl.used) continue;
        if (int(sl.pages.size()) < sl.max_pages) {
          const int p = pool.alloc_private_page();
          if (p < 0) { any_oom = true; break; }
          sl.pages.push_back(p);
        } else {
          for (int p : sl.pages) pool.release_active_page(p);
          sl.pages.clear();
          pool.free_ring_block(sl.ring_blk);
          sl.ring_blk = -1;
          sl.used = false;
          --active;
          ++completed;
        }
      }
    }
    CHECK(!any_oom);
    CHECK(completed == 192);
    CHECK(peak_active >= expected_min_peak);
    CHECK(pool.empty_block_count() == kBlocks);
    CHECK(pool.free_count() == kBlocks * P + kTail);
  }
}

}  // namespace

int main() {
  test_refcount_and_sibling_eviction();
  test_non_starvation_and_protected_hit();
  test_identity_isolation_and_exact_prefix_boundaries();
  test_private_vram_budget_and_root_validation();
  test_transactional_publish_and_prompt_aware_admission();
  test_unified_ring_kv_pool_invariants();
  std::printf(g_failures ? "FAILED (%d checks)\n" : "batch_prefix_cache ok\n", g_failures);
  return g_failures ? 1 : 0;
}
