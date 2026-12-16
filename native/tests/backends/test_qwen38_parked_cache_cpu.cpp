#include "backends/qwen38/qwen38_parked_cache.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <atomic>
#include <thread>
#include <vector>

namespace {

using namespace ingine::backends::qwen38;
using namespace ingine::model;

#define CHECK(cond)                                                                                       \
  do {                                                                                                    \
    if (!(cond)) {                                                                                        \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                                \
      std::exit(1);                                                                                       \
    }                                                                                                     \
  } while (0)

struct FakeArena {
  std::unordered_set<void*> live_vram;
  std::unordered_set<void*> live_host;
  bool fail_vram = false;
  bool fail_host = false;
  bool fail_copy = false;
  int d2h_copies = 0;

  Qwen38ParkedAllocator make_allocator() {
    Qwen38ParkedAllocator a;
    a.alloc_vram = [this](std::size_t bytes) -> void* {
      if (fail_vram || bytes == 0) return nullptr;
      void* p = std::malloc(bytes);
      if (p) {
        std::memset(p, 0xA5, bytes);
        live_vram.insert(p);
      }
      return p;
    };
    a.free_vram = [this](void* p) {
      if (!p) return;
      CHECK(live_vram.erase(p) == 1);
      std::free(p);
    };
    a.alloc_host = [this](std::size_t bytes) -> void* {
      if (fail_host || bytes == 0) return nullptr;
      void* p = std::malloc(bytes);
      if (p) {
        std::memset(p, 0x5A, bytes);
        live_host.insert(p);
      }
      return p;
    };
    a.free_host = [this](void* p) {
      if (!p) return;
      CHECK(live_host.erase(p) == 1);
      std::free(p);
    };
    a.copy_vram_to_host = [this](void* dst_host, const void* src_vram, std::size_t bytes) -> bool {
      if (fail_copy) return false;
      CHECK(live_host.count(dst_host) == 1);
      CHECK(live_vram.count(const_cast<void*>(src_vram)) == 1);
      std::memcpy(dst_host, src_vram, bytes);
      ++d2h_copies;
      return true;
    };
    a.drain_stream = []() noexcept -> bool { return true; };
    return a;
  }
};

BackendStateIdentity make_id(const std::string& ns = "", const std::string& abi = "act=f32;kv=bf16",
                             VerificationLevel v = VerificationLevel::PinnedVerified) {
  BackendStateIdentity id;
  id.family = ModelFamily::Qwen3_5;
  id.backend_name = "qwen38-dense";
  id.checkpoint.format = CheckpointFormat::Safetensors;
  id.checkpoint.model_id = "qwen38-test";
  id.checkpoint.schema_variant = "qwen3_5_bf16";
  id.checkpoint.shard_count = 1;
  id.checkpoint.verification_level = v;
  id.checkpoint.weight_manifest_verified = true;
  id.checkpoint.shard_digests_verified = (v == VerificationLevel::PinnedVerified);
  id.checkpoint.weight_manifest_sha256.fill(0x11);
  id.checkpoint.shard_set_sha256.fill(0x22);
  id.act_dtype = ActivationDtype::Fp32;
  id.numeric_abi = abi;
  id.weight_precision = "bf16";
  id.kv_format = "gdn_f32_conv_f32_kv_bf16";
  id.kv_cache_mode = "dense_bf16";
  id.gear = "dense";
  id.max_ctx = 32768;
  id.prefill_chunk = 1024;
  id.state_layout_id = "qwen3_5_gdn_kv_v1";
  id.cache_namespace = ns;
  return id;
}

bool park_helper(Qwen38ParkedCache& cache, const BackendStateIdentity& id, std::vector<std::int32_t> tokens,
                 std::uint64_t payload_bytes, bool is_root, std::uint8_t fill_byte, int* evictions_out = nullptr,
                 std::vector<std::uint8_t> mask = {}) {
  bool in_vram = false;
  void* buf = nullptr;
  if (cache.vram_budget_bytes() >= payload_bytes) {
    buf = cache.reserve_vram_buffer(static_cast<std::size_t>(payload_bytes), evictions_out);
    in_vram = (buf != nullptr);
  }
  if (!buf && cache.host_budget_bytes() >= payload_bytes) {
    buf = cache.reserve_host_buffer(static_cast<std::size_t>(payload_bytes), evictions_out);
    in_vram = false;
  }
  if (!buf) return false;
  std::memset(buf, fill_byte, static_cast<std::size_t>(payload_bytes));
  Qwen38ParkedEntry e;
  e.identity = id;
  e.tokens = std::move(tokens);
  e.token_mask = std::move(mask);
  e.is_root_prefix = is_root;
  e.payload.ptr = buf;
  e.payload.gdn_conv_bytes = payload_bytes / 4;
  e.payload.gdn_rec_bytes = payload_bytes / 4;
  e.payload.kv_k_bytes = payload_bytes / 4;
  e.payload.kv_v_bytes = payload_bytes - (payload_bytes / 4) * 3;
  e.in_vram = in_vram;
  cache.commit_entry(std::move(e));
  return true;
}

void test_tier0_demotion_and_root_protection() {
  FakeArena arena;
  {
    // VRAM fits 2 entries (2000 B), Host fits 2 entries (2000 B). Each entry = 1000 B.
    Qwen38ParkedCache cache(2000, 2000, arena.make_allocator());
    CHECK(cache.enabled());
    const auto id = make_id("tenant-a");

    int ev = 0;
    // 1. Park root prefix [1, 2, 3] and conversation A [1, 2, 3, 10, 11].
    CHECK(park_helper(cache, id, {1, 2, 3}, 1000, /*is_root=*/true, 0x11, &ev));
    CHECK(park_helper(cache, id, {1, 2, 3, 10, 11}, 1000, /*is_root=*/false, 0x22, &ev));
    CHECK(ev == 0);
    CHECK(cache.stats().vram_entries == 2);
    CHECK(cache.stats().root_entries == 1);
    CHECK(cache.stats().host_entries == 0);
    CHECK(cache.stats().d2d_park_bytes == 2000);

    // 2. Park conversation B [1, 2, 3, 20, 21]: VRAM is full -> MUST demote non-root A (NOT root!) to Tier-1 Host!
    CHECK(park_helper(cache, id, {1, 2, 3, 20, 21}, 1000, /*is_root=*/false, 0x33, &ev));
    CHECK(ev == 0);  // Demoted cleanly to Tier-1 Host rather than discarded.
    CHECK(cache.stats().vram_entries == 2);
    CHECK(cache.stats().host_entries == 1);
    CHECK(cache.stats().host_demotions == 1);
    CHECK(cache.stats().vram_evictions == 0);
    CHECK(cache.stats().d2h_park_bytes == 1000);
    CHECK(arena.d2h_copies == 1);

    // Root [1, 2, 3] MUST still be in Tier-0 VRAM!
    const std::vector<std::int32_t> probe_root = {1, 2, 3, 99};
    auto hit_root = cache.find_longest_prefix(id, probe_root, {});
    CHECK(hit_root.entry != nullptr);
    CHECK(hit_root.from_vram);
    CHECK(hit_root.entry->is_root_prefix);
    CHECK(hit_root.entry->tokens.size() == 3);
    CHECK(static_cast<const std::uint8_t*>(hit_root.entry->payload.ptr)[0] == 0x11);

    // Conversation A [1, 2, 3, 10, 11, 12] MUST hit demoted Tier-1 Host entry (longer than 3-token VRAM root)!
    const std::vector<std::int32_t> probe_a = {1, 2, 3, 10, 11, 12};
    auto hit_a = cache.find_longest_prefix(id, probe_a, {});
    CHECK(hit_a.entry != nullptr);
    CHECK(!hit_a.from_vram);
    CHECK(hit_a.entry->tokens.size() == 5);
    CHECK(static_cast<const std::uint8_t*>(hit_a.entry->payload.ptr)[0] == 0x22);

    // Fail-closed namespace & ABI isolation: different tenant or ABI MUST miss.
    CHECK(cache.find_longest_prefix(make_id("tenant-b"), probe_a, {}).entry == nullptr);
    CHECK(cache.find_longest_prefix(make_id("tenant-a", "act=f16;kv=bf16"), probe_a, {}).entry == nullptr);
    CHECK(cache.find_longest_prefix(make_id("tenant-a", "act=f32;kv=bf16", VerificationLevel::Unverified), probe_a, {})
              .entry == nullptr);

    // 3. Park conversations C and D -> demote B, then demote C -> evict oldest Host entry (A was touched recently so B
    //    should be evicted before A? Let's touch A again and verify Host LRU).
    CHECK(park_helper(cache, id, {1, 2, 3, 30, 31}, 1000, /*is_root=*/false, 0x44, &ev));
    CHECK(cache.stats().host_entries == 2);  // A and B in Host
    CHECK(cache.find_longest_prefix(id, probe_a, {}).entry != nullptr);  // Refresh A in Host LRU
    CHECK(park_helper(cache, id, {1, 2, 3, 40, 41}, 1000, /*is_root=*/false, 0x55, &ev));
    CHECK(cache.stats().host_entries == 2);  // A and C in Host; B evicted from Host
    CHECK(cache.stats().host_evictions == 1);
    const std::vector<std::int32_t> probe_b = {1, 2, 3, 20, 21, 22};
    auto after_evict_b = cache.find_longest_prefix(id, probe_b, {});
    CHECK(after_evict_b.entry != nullptr);
    CHECK(after_evict_b.entry->tokens.size() == 3);  // Fell back to protected root prefix!
    CHECK(after_evict_b.from_vram);

    // 4. Token mask exact matching.
    const std::vector<std::int32_t> masked_toks = {7, 8, 9};
    const std::vector<std::uint8_t> mask_a = {1, 1, 0};
    const std::vector<std::uint8_t> mask_b = {1, 0, 1};
    CHECK(park_helper(cache, id, masked_toks, 1000, false, 0x66, &ev, mask_a));
    CHECK(cache.find_longest_prefix(id, masked_toks, mask_a).entry != nullptr);
    CHECK(cache.find_longest_prefix(id, masked_toks, mask_b).entry == nullptr);

    // 5. Partial & full eviction.
    const std::uint64_t freed_v = cache.evict_vram(1000);
    CHECK(freed_v == 1000);
    CHECK(cache.stats().vram_used_bytes == 1000);
    const std::uint64_t freed_h = cache.evict_host(0);
    CHECK(freed_h == 2000);
    CHECK(cache.stats().host_used_bytes == 0);
    cache.clear();
    CHECK(cache.stats().vram_used_bytes == 0);
    CHECK(cache.stats().host_used_bytes == 0);
  }
  CHECK(arena.live_vram.empty());
  CHECK(arena.live_host.empty());
}

void test_oom_graceful_fallback() {
  FakeArena arena;
  {
    Qwen38ParkedCache cache(2000, 2000, arena.make_allocator());
    const auto id = make_id("oom");
    CHECK(park_helper(cache, id, {1, 2}, 1000, false, 0x01));

    // Simulate VRAM OOM: should release pressure and fall back cleanly to Host tier without crashing.
    arena.fail_vram = true;
    int ev = 0;
    CHECK(park_helper(cache, id, {3, 4}, 1000, false, 0x02, &ev));
    CHECK(cache.stats().vram_pressure_releases >= 1);
    CHECK(cache.stats().host_entries >= 1);

    // Simulate Host OOM too: returns false gracefully and increments host_alloc_failures.
    arena.fail_host = true;
    CHECK(!park_helper(cache, id, {5, 6}, 1000, false, 0x03, &ev));
    CHECK(cache.stats().host_alloc_failures >= 1);
  }
  CHECK(arena.live_vram.empty());
  CHECK(arena.live_host.empty());
}

}  // namespace

void test_thermal_snapshot_parking_and_store_budget() {
  FakeArena arena;
  int live_stores = 0;
  auto make_dummy_store = [&]() -> std::shared_ptr<void> {
    ++live_stores;
    return std::shared_ptr<void>(new int(42), [&](void* p) {
      delete static_cast<int*>(p);
      --live_stores;
    });
  };
  auto park_thermal = [&](Qwen38ParkedCache& cache, const BackendStateIdentity& id,
                          const std::vector<std::int32_t>& toks, int active_len, std::uint64_t store_bytes,
                          std::size_t payload_bytes, bool is_root, int* ev_out = nullptr) -> bool {
    void* buf = cache.reserve_vram_buffer(payload_bytes, ev_out);
    bool in_vram = (buf != nullptr);
    if (!buf) buf = cache.reserve_host_buffer(payload_bytes, ev_out);
    if (!buf) return false;
    std::memset(buf, 0x5a, payload_bytes);
    Qwen38ThermalSnapshot snap;
    snap.active_len = active_len;
    snap.logical_len = static_cast<std::int64_t>(toks.size());
    snap.micro_page_tokens = 256;
    snap.n_sinks = 64;
    snap.rope_mode = 0;
    snap.hadamard_h256_kv = true;
    snap.store_owner = make_dummy_store();
    snap.store_ram_bytes = store_bytes;

    Qwen38ParkedEntry e;
    e.identity = id;
    e.tokens = toks;
    e.is_root_prefix = is_root;
    e.is_thermal = true;
    e.payload.ptr = buf;
    e.payload.kv_k_bytes = payload_bytes;
    e.thermal = std::move(snap);
    e.in_vram = in_vram;
    return cache.commit_entry(std::move(e), ev_out);
  };

  {
    Qwen38ParkedCache cache(4000, 4000, arena.make_allocator());
    cache.set_thermal_store_budget(9000);
    const auto id_a = make_id("tenant-a");
    const auto id_b = make_id("tenant-b");

    const std::vector<std::int32_t> conv_a = {1, 2, 3, 4, 5, 6};
    const std::vector<std::int32_t> conv_b = {1, 2, 9, 8, 7, 6};
    const std::vector<std::int32_t> conv_c = {7, 8, 9, 10, 11, 12};

    CHECK(park_thermal(cache, id_a, conv_a, 200, 4000, 1000, false));
    CHECK(park_thermal(cache, id_a, conv_b, 200, 4000, 1000, false));
    CHECK(live_stores == 2);
    CHECK(cache.thermal_entries_count() == 2);
    CHECK(cache.thermal_store_used_bytes() == 8000);

    // Dense lookup MUST skip thermal snapshots (fail-closed).
    CHECK(cache.find_longest_prefix(id_a, conv_a, {}).entry == nullptr);

    // Thermal lookup hits Conv A on matching identity + window geometry.
    const std::vector<std::int32_t> conv_a_t2 = {1, 2, 3, 4, 5, 6, 99, 100};
    auto hit = cache.find_longest_thermal_prefix(id_a, conv_a_t2, {}, 256, 64, 0, true, 512, 480);
    CHECK(hit.entry != nullptr);
    CHECK(hit.from_vram);
    CHECK(hit.entry->is_thermal);
    CHECK(hit.entry->tokens == conv_a);

    // Fail-closed checks: wrong namespace, wrong micro_page, wrong rope_mode, wrong hadamard_h256_kv.
    CHECK(cache.find_longest_thermal_prefix(id_b, conv_a_t2, {}, 256, 64, 0, true, 512, 480).entry == nullptr);
    CHECK(cache.find_longest_thermal_prefix(id_a, conv_a_t2, {}, 128, 64, 0, true, 512, 480).entry == nullptr);
    CHECK(cache.find_longest_thermal_prefix(id_a, conv_a_t2, {}, 256, 64, 1, true, 512, 480).entry == nullptr);
    CHECK(cache.find_longest_thermal_prefix(id_a, conv_a_t2, {}, 256, 64, 0, false, 512, 480).entry == nullptr);

    // Detach Conv A store in-place: transfers ownership without cloning and immediately frees superseded VRAM payload.
    auto detached = cache.detach_thermal_store(hit.entry);
    CHECK(detached != nullptr);
    CHECK(live_stores == 2);
    CHECK(cache.thermal_entries_count() == 1);
    CHECK(cache.thermal_store_used_bytes() == 4000);
    CHECK(cache.stats().vram_used_bytes == 1000);
    detached.reset();
    CHECK(live_stores == 1);

    // Budget enforcement: committing Conv C (6000 B) when Conv B (4000 B) is cached exceeds 9000 B -> evicts Conv B!
    int ev = 0;
    CHECK(park_thermal(cache, id_a, conv_c, 200, 6000, 1000, false, &ev));
    CHECK(ev >= 1);
    CHECK(live_stores == 1);
    CHECK(cache.thermal_entries_count() == 1);
    CHECK(cache.thermal_store_used_bytes() == 6000);

    // Dense -> Thermal promotion: a Dense entry is matched by find_longest_thermal_prefix when no longer Thermal hit exists.
    const std::vector<std::int32_t> dense_pref = {20, 21, 22};
    const std::vector<std::int32_t> thermal_ext = {20, 21, 22, 23, 24, 25};
    CHECK(park_helper(cache, id_a, dense_pref, 500, false, 0x33));
    auto promo = cache.find_longest_thermal_prefix(id_a, thermal_ext, {}, 256, 64, 0, true, 512, 480);
    CHECK(promo.entry != nullptr);
    CHECK(!promo.entry->is_thermal);
    CHECK(promo.entry->tokens == dense_pref);

    // [B1] Concurrent reader thread reading thermal_store_used_bytes() while writer mutates cache (atomic, race-free).
    {
      std::atomic<bool> done{false};
      std::uint64_t max_seen = 0;
      std::thread reader([&]() {
        while (!done.load(std::memory_order_acquire)) {
          const std::uint64_t v = cache.thermal_store_used_bytes();
          if (v > max_seen) max_seen = v;
        }
      });
      for (int i = 0; i < 64; ++i) {
        CHECK(park_thermal(cache, id_a, {100 + i, 200 + i}, 200, 3000, 1000, false));
        cache.evict_one_thermal_store();
      }
      done.store(true, std::memory_order_release);
      reader.join();
      CHECK(max_seen <= 9000);
    }

    cache.clear();
    CHECK(live_stores == 0);
    CHECK(cache.thermal_store_used_bytes() == 0);
    CHECK(cache.thermal_entries_count() == 0);
  }
  CHECK(arena.live_vram.empty());
  CHECK(arena.live_host.empty());
}

void test_unified_external_vram_budget_and_intermediate() {
  FakeArena arena;
  std::atomic<std::uint64_t> ext_vram{0};
  std::atomic<std::uint64_t> ext_host{0};
  const auto id = make_id();

  {
    Qwen38ParkedCache cache(/*vram_budget=*/4000, /*host_budget=*/8000, arena.make_allocator());
    cache.set_thermal_store_budget(5000);
    cache.set_external_vram_used_fn([&]() noexcept { return ext_vram.load(std::memory_order_relaxed); });
    cache.set_external_thermal_host_used_fn([&]() noexcept { return ext_host.load(std::memory_order_relaxed); });

    auto park_th = [&](std::vector<std::int32_t> toks, std::uint64_t store_ext_vram, std::uint64_t store_host,
                       std::size_t active_bytes, bool is_interm, int* ev_out = nullptr) -> bool {
      void* p = cache.reserve_vram_buffer(active_bytes, ev_out);
      bool in_vram = (p != nullptr);
      if (!p) p = cache.reserve_host_buffer(active_bytes, ev_out);
      if (!p) return false;
      ext_vram.fetch_add(store_ext_vram, std::memory_order_relaxed);
      ext_host.fetch_add(store_host, std::memory_order_relaxed);
      std::shared_ptr<void> owner(new int(1), [&, store_ext_vram, store_host](int* ip) {
        delete ip;
        ext_vram.fetch_sub(store_ext_vram, std::memory_order_relaxed);
        ext_host.fetch_sub(store_host, std::memory_order_relaxed);
      });
      Qwen38ParkedEntry e;
      e.identity = id;
      e.tokens = std::move(toks);
      e.is_thermal = true;
      e.is_intermediate = is_interm;
      e.in_vram = in_vram;
      e.payload.ptr = p;
      e.payload.gdn_conv_bytes = active_bytes;
      Qwen38ThermalSnapshot snap;
      snap.active_len = 64;
      snap.logical_len = static_cast<std::int64_t>(e.tokens.size());
      snap.micro_page_tokens = 256;
      snap.n_sinks = 64;
      snap.rope_mode = 0;
      snap.hadamard_h256_kv = true;
      snap.store_owner = std::move(owner);
      snap.store_ram_bytes = store_host;
      e.thermal = std::move(snap);
      return cache.commit_entry(std::move(e), ev_out);
    };

    // Commit intermediate + tip sharing 4000 B total VRAM budget:
    // Entry 1: active=1000 B (VRAM) + ext_vram=1500 B -> total VRAM = 2500 B <= 4000 B.
    CHECK(park_th({1, 2, 3}, 1500, 500, 1000, /*is_interm=*/true));
    CHECK(cache.vram_used_bytes() == 1000);
    CHECK(cache.external_vram_used_bytes() == 1500);
    CHECK(cache.thermal_store_used_bytes() == 500);

    const std::vector<std::int32_t> q_ids = {1, 2, 3, 99};
    auto hit_i = cache.find_longest_thermal_prefix(id, q_ids, {}, 256, 64, 0, true, 512, 480);
    CHECK(hit_i.entry != nullptr);
    CHECK(hit_i.entry->is_intermediate);

    // Requesting 2000 B active VRAM now exceeds unified 4000 B budget (1000 + 1500 + 2000 = 4500 > 4000)
    // -> reserve_vram_buffer demotes Entry 1 to Host, freeing 1000 B VRAM so 1500 + 2000 = 3500 <= 4000 succeeds!
    int ev = 0;
    CHECK(park_th({4, 5, 6}, 0, 500, 2000, /*is_interm=*/false, &ev));
    CHECK(cache.stats().host_demotions >= 1);
    CHECK(cache.vram_used_bytes() + cache.external_vram_used_bytes() <= 4000);

    // evict_one_vram_for_external demotes Entry 2 (VRAM -> Host) first, then evicts Thermal store when VRAM empty.
    CHECK(cache.evict_one_vram_for_external());
    CHECK(cache.vram_used_bytes() == 0);
    CHECK(cache.evict_one_vram_for_external());
    CHECK(cache.external_vram_used_bytes() == 0);

    cache.clear();
  }
  CHECK(ext_vram.load() == 0);
  CHECK(ext_host.load() == 0);
  CHECK(arena.live_vram.empty());
  CHECK(arena.live_host.empty());
}

void test_superseded_parent_eviction_protects_sibling_tips() {
  FakeArena arena;
  {
    // Budget holds 2 entries of 1000 B in VRAM and 1 entry in Host.
    Qwen38ParkedCache cache(2000, 1000, arena.make_allocator());
    const auto id = make_id("a");

    std::vector<std::int32_t> conv_b(300, 77);
    std::vector<std::int32_t> conv_a_t1(300, 11);
    std::vector<std::int32_t> conv_a_t2 = conv_a_t1;
    conv_a_t2.push_back(12);
    conv_a_t2.push_back(13);

    auto park = [&](const std::vector<std::int32_t>& toks) {
      const Qwen38PrefixHint hint{&id, toks, {}};
      void* p = cache.reserve_vram_buffer(1000, nullptr, &hint);
      CHECK(p != nullptr);
      Qwen38ParkedEntry e;
      e.identity = id;
      e.tokens = toks;
      e.in_vram = true;
      e.payload.ptr = p;
      e.payload.gdn_conv_bytes = 1000;
      return cache.commit_entry(std::move(e));
    };

    // Park Conv B (older LRU), then Conv A Turn 1 (newer LRU), then Conv A Turn 2 extending Turn 1.
    // Turn 1 must be marked superseded and evicted BEFORE older sibling Conv B, without Host demotion!
    CHECK(park(conv_b));
    CHECK(park(conv_a_t1));
    CHECK(park(conv_a_t2));
    CHECK(cache.stats().host_demotions == 0);
    CHECK(cache.stats().vram_evictions == 1);
    auto hit_b = cache.find_longest_prefix(id, conv_b, {}, 1);
    CHECK(hit_b.entry != nullptr && hit_b.from_vram && hit_b.entry->tokens.size() == conv_b.size());
    auto hit_a2 = cache.find_longest_prefix(id, conv_a_t2, {}, 1);
    CHECK(hit_a2.entry != nullptr && hit_a2.from_vram && hit_a2.entry->tokens.size() == conv_a_t2.size());
    cache.clear();
  }
  CHECK(arena.live_vram.empty());
  CHECK(arena.live_host.empty());
}

void test_stage2f_audit_invariants() {
  FakeArena arena;
  {
    const auto id = make_id("s2f");

    // 1. Intermediate checkpoint must NOT be marked superseded by final tip (retains Host demotion).
    // 2. Exact upgrade to root updates stats().root_entries immediately and marks superseded ancestors.
    {
      Qwen38ParkedCache cache(2000, 1000, arena.make_allocator());
      std::vector<std::int32_t> mid(300, 5);
      std::vector<std::int32_t> tip = mid;
      tip.push_back(6);
      std::vector<std::int32_t> sib(300, 9);

      auto park = [&](const std::vector<std::int32_t>& toks, bool is_inter) {
        const Qwen38PrefixHint hint{&id, toks, {}};
        void* p = cache.reserve_vram_buffer(1000, nullptr, is_inter ? nullptr : &hint);
        CHECK(p != nullptr);
        Qwen38ParkedEntry e;
        e.identity = id;
        e.tokens = toks;
        e.is_intermediate = is_inter;
        e.in_vram = true;
        e.payload.ptr = p;
        e.payload.gdn_conv_bytes = 1000;
        return cache.commit_entry(std::move(e));
      };

      CHECK(park(mid, /*is_inter=*/true));
      CHECK(park(tip, /*is_inter=*/false));
      // Now parking sibling must demote `mid` (intermediate, NOT superseded!) to Host rather than discarding it.
      CHECK(park(sib, /*is_inter=*/false));
      CHECK(cache.stats().host_demotions == 1);
      CHECK(cache.stats().host_entries == 1);

      // Exact root promotion immediately increments stats().root_entries.
      CHECK(cache.stats().root_entries == 0);
      CHECK(cache.upgrade_exact_metadata(id, sib, {}, /*is_root_prefix=*/true, /*is_intermediate=*/false, -1, {}));
      CHECK(cache.stats().root_entries == 1);
      cache.clear();
    }

    // 3. Thermal-store eviction prefers superseded parent over older active sibling.
    {
      Qwen38ParkedCache cache(4000, 1000, arena.make_allocator());
      std::vector<std::int32_t> th_sib(300, 21);
      std::vector<std::int32_t> th_a1(300, 31);
      std::vector<std::int32_t> th_a2 = th_a1;
      th_a2.push_back(32);

      auto park_th = [&](const std::vector<std::int32_t>& toks) {
        const Qwen38PrefixHint hint{&id, toks, {}};
        void* p = cache.reserve_vram_buffer(1000, nullptr, &hint);
        CHECK(p != nullptr);
        Qwen38ParkedEntry e;
        e.identity = id;
        e.tokens = toks;
        e.is_thermal = true;
        e.in_vram = true;
        e.payload.ptr = p;
        e.payload.gdn_conv_bytes = 1000;
        Qwen38ThermalSnapshot snap;
        snap.active_len = 64;
        snap.logical_len = static_cast<std::int64_t>(toks.size());
        snap.store_owner = std::make_shared<int>(42);
        snap.store_ram_bytes = 500;
        e.thermal = std::move(snap);
        return cache.commit_entry(std::move(e));
      };

      CHECK(park_th(th_sib));
      CHECK(park_th(th_a1));
      CHECK(park_th(th_a2));  // marks th_a1 superseded
      CHECK(cache.thermal_store_used_bytes() == 1500);
      CHECK(cache.evict_one_thermal_store());
      CHECK(cache.thermal_store_used_bytes() == 1000);
      // Older active sibling `th_sib` and child `th_a2` MUST survive while superseded parent `th_a1` was evicted!
      auto hit_sib = cache.find_longest_thermal_prefix(id, th_sib, {}, 0, 0, 0, false, 128, 128, 1);
      CHECK(hit_sib.entry != nullptr && hit_sib.entry->tokens.size() == th_sib.size());
      auto hit_a2 = cache.find_longest_thermal_prefix(id, th_a2, {}, 0, 0, 0, false, 128, 128, 1);
      CHECK(hit_a2.entry != nullptr && hit_a2.entry->tokens.size() == th_a2.size());
      auto hit_a1 = cache.find_longest_thermal_prefix(id, th_a1, {}, 0, 0, 0, false, 128, 128, 1);
      CHECK(hit_a1.entry == nullptr);
      // Direct VRAM & Host eviction must also decrement thermal_store_used_bytes to 0 (MOD 6 + MIN 1).
      CHECK(cache.evict_vram(0, /*allow_demote=*/false) == 2000);
      CHECK(cache.thermal_store_used_bytes() == 0);
      {
        std::vector<std::int32_t> th_host(300, 91);
        void* hp = cache.reserve_host_buffer(1000);
        CHECK(hp != nullptr);
        Qwen38ParkedEntry he;
        he.identity = id;
        he.tokens = th_host;
        he.is_thermal = true;
        he.in_vram = false;
        he.payload.ptr = hp;
        he.payload.gdn_conv_bytes = 1000;
        Qwen38ThermalSnapshot hsnap;
        hsnap.active_len = 64;
        hsnap.logical_len = static_cast<std::int64_t>(th_host.size());
        hsnap.store_owner = std::make_shared<int>(99);
        hsnap.store_ram_bytes = 500;
        he.thermal = std::move(hsnap);
        CHECK(cache.commit_entry(std::move(he)));
        CHECK(cache.thermal_store_used_bytes() == 500);
        CHECK(cache.evict_host(0) == 1000);
        CHECK(cache.thermal_store_used_bytes() == 0);
      }
      cache.clear();
    }

    // 3b. Non-root exact upgrade marks superseded ancestors (verified BEFORE lookup) and lookup hit clears is_superseded.
    {
      Qwen38ParkedCache cache(2000, 1000, arena.make_allocator());
      std::vector<std::int32_t> anc(300, 51);
      std::vector<std::int32_t> child = anc;
      child.push_back(52);
      std::vector<std::int32_t> sib(300, 61);

      auto park = [&](const std::vector<std::int32_t>& toks, bool is_inter) {
        void* p = cache.reserve_vram_buffer(1000);
        CHECK(p != nullptr);
        Qwen38ParkedEntry e;
        e.identity = id;
        e.tokens = toks;
        e.is_intermediate = is_inter;
        e.in_vram = true;
        e.payload.ptr = p;
        e.payload.gdn_conv_bytes = 1000;
        return cache.commit_entry(std::move(e));
      };
      CHECK(park(anc, /*is_inter=*/false));
      const Qwen38ParkedEntry* anc_ptr = cache.find_longest_prefix(id, anc, {}, 1).entry;
      CHECK(anc_ptr != nullptr && !anc_ptr->is_superseded);
      CHECK(park(child, /*is_inter=*/true));
      CHECK(!anc_ptr->is_superseded);
      // Promote `child` via non-root exact upgrade -> marks `anc` superseded BEFORE lookup!
      CHECK(cache.upgrade_exact_metadata(id, child, {}, /*is_root_prefix=*/false, /*is_intermediate=*/false, -1, {}));
      CHECK(anc_ptr->is_superseded);
      // Hitting `anc` clears is_superseded so it regains Host demotion eligibility.
      auto hit_anc = cache.find_longest_prefix(id, anc, {}, 1);
      CHECK(hit_anc.entry == anc_ptr && !anc_ptr->is_superseded);
      CHECK(park(sib, /*is_inter=*/false));
      CHECK(cache.stats().host_demotions == 1);
      cache.clear();
    }

    // 3c. Failed exact replacement preserves existing duplicate without UAF (CRIT 2 + MOD 7).
    {
      std::atomic<std::uint64_t> ext_vram{0};
      Qwen38ParkedCache cache(1000, 0, arena.make_allocator());
      cache.set_external_vram_used_fn([&]() { return ext_vram.load(); });
      std::vector<std::int32_t> dup_toks(300, 88);
      void* p1 = cache.reserve_vram_buffer(400);
      CHECK(p1 != nullptr);
      Qwen38ParkedEntry e1;
      e1.identity = id;
      e1.tokens = dup_toks;
      e1.in_vram = true;
      e1.payload.ptr = p1;
      e1.payload.gdn_conv_bytes = 400;
      CHECK(cache.commit_entry(std::move(e1)));

      // External VRAM rises to 600 so 500B replacement cannot fit even replacing 400B duplicate.
      void* p2 = cache.reserve_vram_buffer(500);
      CHECK(p2 != nullptr);
      ext_vram.store(600);
      Qwen38ParkedEntry e2;
      e2.identity = id;
      e2.tokens = dup_toks;
      e2.in_vram = true;
      e2.payload.ptr = p2;
      e2.payload.gdn_conv_bytes = 500;
      CHECK(!cache.commit_entry(std::move(e2)));
      // Existing 400B duplicate MUST survive intact!
      auto hit_dup = cache.find_longest_prefix(id, dup_toks, {}, 1);
      CHECK(hit_dup.entry != nullptr && hit_dup.entry->payload.ptr == p1);
      ext_vram.store(0);
      cache.clear();
    }

    // 3d. supersede_ancestors=false protects same-turn pre_suffix anchor from its own prompt tip S.
    {
      Qwen38ParkedCache cache(2000, 1000, arena.make_allocator());
      std::vector<std::int32_t> pre_suf(300, 71);
      std::vector<std::int32_t> prompt_tip = pre_suf;
      prompt_tip.push_back(72);
      prompt_tip.push_back(73);
      void* p1 = cache.reserve_vram_buffer(1000);
      CHECK(p1 != nullptr);
      Qwen38ParkedEntry e1;
      e1.identity = id;
      e1.tokens = pre_suf;
      e1.in_vram = true;
      e1.payload.ptr = p1;
      e1.payload.gdn_conv_bytes = 1000;
      CHECK(cache.commit_entry(std::move(e1)));
      const Qwen38ParkedEntry* pre_ptr = cache.find_longest_prefix(id, pre_suf, {}, 1).entry;
      CHECK(pre_ptr != nullptr && !pre_ptr->is_superseded);

      void* p2 = cache.reserve_vram_buffer(1000);
      CHECK(p2 != nullptr);
      Qwen38ParkedEntry e2;
      e2.identity = id;
      e2.tokens = prompt_tip;
      e2.in_vram = true;
      e2.supersede_ancestors = false;
      e2.payload.ptr = p2;
      e2.payload.gdn_conv_bytes = 1000;
      CHECK(cache.commit_entry(std::move(e2)));
      CHECK(!pre_ptr->is_superseded);  // same-turn prompt tip MUST NOT supersede its pre_suffix anchor!
      cache.clear();
    }

    // 4. Exception in free_vram during Host demotion (HostBufGuard) AND direct superseded eviction (no std::terminate).
    {
      auto alloc = arena.make_allocator();
      bool throw_free = false;
      void* last_freed_ptr = nullptr;
      auto orig_free_vram = alloc.free_vram;
      alloc.free_vram = [&](void* p) {
        last_freed_ptr = p;
        if (throw_free) throw std::runtime_error("injected free_vram throw");
        orig_free_vram(p);
      };
      Qwen38ParkedCache cache(2000, 1000, alloc);
      std::vector<std::int32_t> t1(300, 41);
      std::vector<std::int32_t> t2 = t1;
      t2.push_back(42);
      auto park = [&](const std::vector<std::int32_t>& toks) -> void* {
        void* p = cache.reserve_vram_buffer(1000);
        CHECK(p != nullptr);
        Qwen38ParkedEntry e;
        e.identity = id;
        e.tokens = toks;
        e.in_vram = true;
        e.payload.ptr = p;
        e.payload.gdn_conv_bytes = 1000;
        CHECK(cache.commit_entry(std::move(e)));
        return p;
      };
      void* t1_ptr = park(t1);

      // Case 4a: Demotion path throw frees host_buf cleanly.
      throw_free = true;
      bool caught = false;
      try {
        (void)cache.evict_vram(1, /*allow_demote=*/true);
      } catch (const std::runtime_error&) {
        caught = true;
      }
      CHECK(caught);
      CHECK(arena.live_host.empty());  // HostBufGuard freed host_buf cleanly!

      // Case 4b: Direct eviction of superseded victim skips demotion (0 new d2h_copies), targets t1_ptr,
      // propagates throw without std::terminate, and retains both entries with exact accounting.
      throw_free = false;
      (void)park(t2);  // marks t1 superseded (bypasses Host demotion)
      const int d2h_before = arena.d2h_copies;
      last_freed_ptr = nullptr;
      throw_free = true;
      caught = false;
      try {
        (void)cache.evict_vram(1, /*allow_demote=*/true);
      } catch (const std::runtime_error&) {
        caught = true;
      }
      CHECK(caught);
      CHECK(arena.d2h_copies == d2h_before);  // confirms direct eviction bypassed demotion
      CHECK(last_freed_ptr == t1_ptr);        // confirms superseded t1 was targeted
      CHECK(cache.stats().vram_entries == 2);
      CHECK(cache.stats().vram_used_bytes == 2000);
      throw_free = false;
      cache.clear();
    }

    // 5a. Production-capped Host allocator rotates LRU cleanly via bounded staging and preserves Host on copy failure.
    {
      constexpr std::size_t kHostCap = 1000;
      std::size_t live_host_bytes = 0;
      std::unordered_map<void*, std::size_t> host_sizes;
      bool fail_copy = false;
      auto alloc = arena.make_allocator();
      auto orig_ah = alloc.alloc_host;
      auto orig_fh = alloc.free_host;
      auto orig_cp = alloc.copy_vram_to_host;
      alloc.alloc_host = [&](std::size_t bytes) -> void* {
        if (bytes == 0 || live_host_bytes + bytes > kHostCap) return nullptr;
        void* p = orig_ah(bytes);
        if (p) {
          host_sizes[p] = bytes;
          live_host_bytes += bytes;
        }
        return p;
      };
      alloc.alloc_host_staging = [&](std::size_t bytes) -> void* {
        if (bytes == 0 || bytes > kHostCap || live_host_bytes > kHostCap || live_host_bytes + bytes > kHostCap + bytes) {
          return nullptr;
        }
        void* p = orig_ah(bytes);
        if (p) {
          host_sizes[p] = bytes;
          live_host_bytes += bytes;
        }
        return p;
      };
      alloc.free_host = [&](void* p) {
        auto it = host_sizes.find(p);
        if (it != host_sizes.end()) {
          live_host_bytes -= it->second;
          host_sizes.erase(it);
        }
        orig_fh(p);
      };
      alloc.copy_vram_to_host = [&](void* dst, const void* src, std::size_t bytes) -> bool {
        if (fail_copy) return false;
        return orig_cp(dst, src, bytes);
      };

      Qwen38ParkedCache cache(1000, kHostCap, alloc);
      std::vector<std::int32_t> h_old(300, 101);
      std::vector<std::int32_t> v_dem(300, 102);
      std::vector<std::int32_t> v_new(300, 103);

      void* ph = cache.reserve_host_buffer(1000);
      CHECK(ph != nullptr);
      {
        Qwen38ParkedEntry e;
        e.identity = id;
        e.tokens = h_old;
        e.in_vram = false;
        e.payload.ptr = ph;
        e.payload.gdn_conv_bytes = 1000;
        CHECK(cache.commit_entry(std::move(e)));
      }
      void* pv1 = cache.reserve_vram_buffer(1000);
      CHECK(pv1 != nullptr);
      {
        Qwen38ParkedEntry e;
        e.identity = id;
        e.tokens = v_dem;
        e.in_vram = true;
        e.payload.ptr = pv1;
        e.payload.gdn_conv_bytes = 1000;
        CHECK(cache.commit_entry(std::move(e)));
      }
      // Failed copy during full-tier Host rotation must NOT evict `h_old`.
      fail_copy = true;
      CHECK(cache.evict_vram(1, /*allow_demote=*/true) == 1000);
      CHECK(cache.find_longest_prefix(id, h_old, {}, 1).entry != nullptr);
      CHECK(live_host_bytes == 1000);

      // Re-park `v_dem` in VRAM, allow copy, and reserve `v_new` -> `v_dem` rotates `h_old` out of full Host tier!
      fail_copy = false;
      void* pv2 = cache.reserve_vram_buffer(1000);
      CHECK(pv2 != nullptr);
      {
        Qwen38ParkedEntry e;
        e.identity = id;
        e.tokens = v_dem;
        e.in_vram = true;
        e.payload.ptr = pv2;
        e.payload.gdn_conv_bytes = 1000;
        CHECK(cache.commit_entry(std::move(e)));
      }
      void* pv3 = cache.reserve_vram_buffer(1000);
      CHECK(pv3 != nullptr);
      {
        Qwen38ParkedEntry e;
        e.identity = id;
        e.tokens = v_new;
        e.in_vram = true;
        e.payload.ptr = pv3;
        e.payload.gdn_conv_bytes = 1000;
        CHECK(cache.commit_entry(std::move(e)));
      }
      CHECK(cache.stats().host_demotions == 1);
      CHECK(cache.stats().host_evictions == 1);
      CHECK(cache.stats().host_used_bytes == 1000);
      CHECK(live_host_bytes == 1000);
      CHECK(cache.find_longest_prefix(id, h_old, {}, 1).entry == nullptr);
      CHECK(cache.find_longest_prefix(id, v_dem, {}, 1).entry != nullptr);
      CHECK(cache.find_longest_prefix(id, v_new, {}, 1).entry != nullptr);
      cache.clear();
      CHECK(live_host_bytes == 0);
    }

    // 5b. Post-demotion Host trim failure unwinds provisional demotion and keeps counts/budget exact (MOD 5).
    {
      auto alloc = arena.make_allocator();
      void* poison_host_ptr = nullptr;
      auto orig_fh = alloc.free_host;
      alloc.free_host = [&](void* p) {
        if (p && p == poison_host_ptr) throw std::runtime_error("injected second host free throw");
        orig_fh(p);
      };
      Qwen38ParkedCache cache(1000, 1000, alloc);
      std::vector<std::int32_t> h1(300, 111), h2(300, 112), v1(300, 113);
      auto park_h = [&](const std::vector<std::int32_t>& toks) -> void* {
        void* p = cache.reserve_host_buffer(500);
        CHECK(p != nullptr);
        Qwen38ParkedEntry e;
        e.identity = id;
        e.tokens = toks;
        e.in_vram = false;
        e.payload.ptr = p;
        e.payload.gdn_conv_bytes = 500;
        CHECK(cache.commit_entry(std::move(e)));
        return p;
      };
      (void)park_h(h1);
      poison_host_ptr = park_h(h2);
      void* pv = cache.reserve_vram_buffer(1000);
      CHECK(pv != nullptr);
      {
        Qwen38ParkedEntry e;
        e.identity = id;
        e.tokens = v1;
        e.in_vram = true;
        e.payload.ptr = pv;
        e.payload.gdn_conv_bytes = 1000;
        CHECK(cache.commit_entry(std::move(e)));
      }
      bool caught = false;
      try {
        (void)cache.evict_vram(1, /*allow_demote=*/true);
      } catch (const std::runtime_error&) {
        caught = true;
      }
      CHECK(caught);
      CHECK(cache.stats().host_used_bytes == 500);
      CHECK(cache.stats().host_entries == 1);
      CHECK(cache.stats().vram_entries == 0);
      CHECK(cache.find_longest_prefix(id, h2, {}, 1).entry != nullptr);
      CHECK(cache.find_longest_prefix(id, v1, {}, 1).entry == nullptr);
      poison_host_ptr = nullptr;
      cache.clear();
    }

    // 5c. detach_thermal_store & rollback retain allocation ownership on persistent free_vram failure + exclude_entry reservation (MOD 1 + MOD 3).
    {
      auto alloc = arena.make_allocator();
      bool throw_vram = false;
      auto orig_fv = alloc.free_vram;
      alloc.free_vram = [&](void* p) {
        if (throw_vram) throw std::runtime_error("persistent free_vram fault");
        orig_fv(p);
      };
      Qwen38ParkedCache cache(1000, 0, alloc);
      std::vector<std::int32_t> th_toks(300, 121);
      void* p1 = cache.reserve_vram_buffer(500);
      CHECK(p1 != nullptr);
      {
        Qwen38ParkedEntry e;
        e.identity = id;
        e.tokens = th_toks;
        e.is_thermal = true;
        e.in_vram = true;
        e.payload.ptr = p1;
        e.payload.gdn_conv_bytes = 500;
        Qwen38ThermalSnapshot snap;
        snap.active_len = 64;
        snap.logical_len = static_cast<std::int64_t>(th_toks.size());
        snap.store_owner = std::make_shared<int>(77);
        snap.store_ram_bytes = 400;
        e.thermal = std::move(snap);
        CHECK(cache.commit_entry(std::move(e)));
      }
      // Exclude exact predecessor during reservation when staging cannot fit (MOD 3).
      const Qwen38ParkedEntry* ex = cache.find_exact_entry(id, th_toks, {}, /*is_thermal=*/true);
      CHECK(ex != nullptr);
      CHECK(cache.reserve_vram_buffer(600, nullptr, nullptr, ex) == nullptr);
      CHECK(cache.find_exact_entry(id, th_toks, {}, /*is_thermal=*/true) == ex);

      // Failed detach leaves entry intact & owned in cache; retry after recovery succeeds (MOD 1).
      throw_vram = true;
      CHECK(cache.detach_thermal_store(ex) == nullptr);
      CHECK(cache.stats().vram_entries == 1);
      CHECK(cache.thermal_store_used_bytes() == 400);
      throw_vram = false;
      auto detached = cache.detach_thermal_store(ex);
      CHECK(detached != nullptr);
      CHECK(cache.stats().vram_entries == 0);
      CHECK(cache.thermal_store_used_bytes() == 0);

      // Persistent free_vram failure during exact replacement rollback keeps staged allocation owned & accounted (MOD 1).
      void* p_old = cache.reserve_vram_buffer(400);
      void* p_new = cache.reserve_vram_buffer(400);
      CHECK(p_old != nullptr && p_new != nullptr);
      {
        Qwen38ParkedEntry e;
        e.identity = id;
        e.tokens = th_toks;
        e.in_vram = true;
        e.payload.ptr = p_old;
        e.payload.gdn_conv_bytes = 400;
        CHECK(cache.commit_entry(std::move(e)));
      }
      throw_vram = true;
      bool caught = false;
      try {
        Qwen38ParkedEntry e2;
        e2.identity = id;
        e2.tokens = th_toks;
        e2.in_vram = true;
        e2.payload.ptr = p_new;
        e2.payload.gdn_conv_bytes = 400;
        (void)cache.commit_entry(std::move(e2));
      } catch (const std::runtime_error&) {
        caught = true;
      }
      CHECK(caught);
      CHECK(cache.failed_releases_count() == 1);
      CHECK(cache.stats().vram_entries == 1);
      CHECK(cache.vram_used_bytes() == 800);  // both p_old (live) and p_new (retained) accounted!
      throw_vram = false;
      cache.clear();
      CHECK(cache.failed_releases_count() == 0);
      CHECK(cache.vram_used_bytes() == 0);
    }

    // 5d. Quarantine drain fail-closed (null/throwing drain_stream), commit pending-budget accounting,
    // and authoritative reservation size/tier validation on commit_entry (Re-Audit #11 MOD 5/6/7).
    {
      // Null drain_stream must NOT release a needs_drain quarantine entry.
      auto alloc_null = arena.make_allocator();
      alloc_null.drain_stream = nullptr;
      Qwen38ParkedCache cache_null(1000, 1000, alloc_null);
      void* p_null = cache_null.reserve_vram_buffer(400);
      CHECK(p_null != nullptr);
      cache_null.release_uncommitted_buffer(p_null, /*is_vram=*/true, /*bytes=*/0, /*sync_failed=*/true);
      CHECK(cache_null.failed_releases_count() == 1);
      CHECK(cache_null.vram_used_bytes() == 400);
      CHECK(!cache_null.evict_one_vram_for_external());
      CHECK(cache_null.failed_releases_count() == 1);
      CHECK(cache_null.vram_used_bytes() == 400);

      // Throwing drain_stream must also fail-closed without escaping noexcept, then succeed once healthy.
      auto alloc_throw = arena.make_allocator();
      bool should_throw_drain = true;
      alloc_throw.drain_stream = [&]() -> bool {
        if (should_throw_drain) throw std::runtime_error("drain fault");
        return true;
      };
      Qwen38ParkedCache cache_thr(1000, 1000, alloc_throw);
      void* p_thr = cache_thr.reserve_vram_buffer(400);
      CHECK(p_thr != nullptr);
      cache_thr.release_uncommitted_buffer(p_thr, /*is_vram=*/true, /*bytes=*/0, /*sync_failed=*/true);
      CHECK(!cache_thr.evict_one_vram_for_external());
      CHECK(cache_thr.failed_releases_count() == 1);
      should_throw_drain = false;
      CHECK(cache_thr.evict_one_vram_for_external());
      CHECK(cache_thr.failed_releases_count() == 0);
      CHECK(cache_thr.vram_used_bytes() == 0);
      // Clean up p_null manually from arena since cache_null cannot drain without callback.
      alloc_null.free_vram(p_null);

      // Commit budget check must account for OTHER pending reservations (Host AND VRAM), reject
      // size-only / tier-only / overflow mismatches independently, and quarantine needs_drain mismatches.
      Qwen38ParkedCache cache_res(1000, 1000, arena.make_allocator());
      void* ph1 = cache_res.reserve_host_buffer(600);
      CHECK(ph1 != nullptr);
      // Direct host commit of 500 while 600 is reserved (total 1100 > 1000 budget) must fail cleanly.
      void* ph_direct = arena.make_allocator().alloc_host(500);
      CHECK(ph_direct != nullptr);
      {
        Qwen38ParkedEntry e_over;
        e_over.identity = id;
        e_over.tokens = std::vector<std::int32_t>(300, 131);
        e_over.in_vram = false;
        e_over.payload.ptr = ph_direct;
        e_over.payload.gdn_conv_bytes = 500;
        CHECK(!cache_res.commit_entry(std::move(e_over)));
      }
      // Tier-only mismatch (right size 600, wrong tier VRAM vs Host) must reject & free on Host!
      {
        Qwen38ParkedEntry e_tier;
        e_tier.identity = id;
        e_tier.tokens = std::vector<std::int32_t>(300, 132);
        e_tier.in_vram = true;  // WRONG tier
        e_tier.payload.ptr = ph1;
        e_tier.payload.gdn_conv_bytes = 600;  // EXACT size
        CHECK(!cache_res.commit_entry(std::move(e_tier)));
      }
      // Size-only mismatch (right tier Host, wrong size 200 vs 600) must reject & free on Host!
      void* ph2 = cache_res.reserve_host_buffer(600);
      CHECK(ph2 != nullptr);
      {
        Qwen38ParkedEntry e_size;
        e_size.identity = id;
        e_size.tokens = std::vector<std::int32_t>(300, 133);
        e_size.in_vram = false;  // EXACT tier
        e_size.payload.ptr = ph2;
        e_size.payload.gdn_conv_bytes = 200;  // WRONG size
        CHECK(!cache_res.commit_entry(std::move(e_size)));
      }
      // Unsigned wrap payload total_bytes (UINT64_MAX + 601 == 600 mod 2^64) must be rejected!
      void* ph3 = cache_res.reserve_host_buffer(600);
      CHECK(ph3 != nullptr);
      {
        Qwen38ParkedEntry e_wrap;
        e_wrap.identity = id;
        e_wrap.tokens = std::vector<std::int32_t>(300, 134);
        e_wrap.in_vram = false;
        e_wrap.payload.ptr = ph3;
        e_wrap.payload.gdn_conv_bytes = ~std::uint64_t{0};
        e_wrap.payload.gdn_rec_bytes = 601;
        CHECK(!cache_res.commit_entry(std::move(e_wrap)));
      }
      // VRAM pending-budget check: direct VRAM commit of 500 while 600 is reserved (1100 > 1000) must fail cleanly.
      void* pv1 = cache_res.reserve_vram_buffer(600);
      CHECK(pv1 != nullptr);
      void* pv_direct = arena.make_allocator().alloc_vram(500);
      CHECK(pv_direct != nullptr);
      {
        Qwen38ParkedEntry ev_over;
        ev_over.identity = id;
        ev_over.tokens = std::vector<std::int32_t>(300, 135);
        ev_over.in_vram = true;
        ev_over.payload.ptr = pv_direct;
        ev_over.payload.gdn_conv_bytes = 500;
        CHECK(!cache_res.commit_entry(std::move(ev_over)));
      }
      cache_res.release_uncommitted_buffer(pv1, /*is_vram=*/true, /*bytes=*/0, /*sync_failed=*/false);
      // Mismatched reservation with needs_drain=true must quarantine directly without calling free_host!
      {
        auto alloc_nd = arena.make_allocator();
        alloc_nd.drain_stream = nullptr;
        Qwen38ParkedCache cache_nd(1000, 1000, alloc_nd);
        void* p_nd = cache_nd.reserve_host_buffer(400);
        CHECK(p_nd != nullptr);
        Qwen38ParkedEntry e_nd;
        e_nd.identity = id;
        e_nd.tokens = std::vector<std::int32_t>(300, 136);
        e_nd.in_vram = true;  // mismatch
        e_nd.needs_drain = true;
        e_nd.payload.ptr = p_nd;
        e_nd.payload.gdn_conv_bytes = 400;
        CHECK(!cache_nd.commit_entry(std::move(e_nd)));
        CHECK(cache_nd.failed_releases_count() == 1);
        CHECK(cache_nd.stats().host_used_bytes == 400);
        CHECK(arena.live_host.count(p_nd) == 1);  // NOT freed prematurely!
        alloc_nd.free_host(p_nd);
      }
      // Matching reservation with needs_drain=true must NOT enter live cache; must quarantine directly!
      {
        auto alloc_nd2 = arena.make_allocator();
        alloc_nd2.drain_stream = nullptr;
        Qwen38ParkedCache cache_nd2(1000, 1000, alloc_nd2);
        void* p_nd2 = cache_nd2.reserve_vram_buffer(400);
        CHECK(p_nd2 != nullptr);
        Qwen38ParkedEntry e_nd2;
        e_nd2.identity = id;
        e_nd2.tokens = std::vector<std::int32_t>(300, 137);
        e_nd2.in_vram = true;  // exact tier match
        e_nd2.needs_drain = true;
        e_nd2.payload.ptr = p_nd2;
        e_nd2.payload.gdn_conv_bytes = 400;  // exact size match
        CHECK(!cache_nd2.commit_entry(std::move(e_nd2)));
        CHECK(cache_nd2.stats().vram_entries == 0);
        CHECK(cache_nd2.failed_releases_count() == 1);
        CHECK(cache_nd2.stats().vram_used_bytes == 400);
        CHECK(arena.live_vram.count(p_nd2) == 1);
        alloc_nd2.free_vram(p_nd2);
      }
      // Direct unreserved commit with overflowing payload (including kv_k_bytes=SIZE_MAX) & needs_drain=true must
      // preserve live entry accounting, block admission while quarantined, and restore admission cleanly after retry!
      {
        auto alloc_wrapq = arena.make_allocator();
        bool drain_ready = false;
        alloc_wrapq.drain_stream = [&]() noexcept -> bool { return drain_ready; };
        Qwen38ParkedCache cache_wq(1000, 1000, alloc_wrapq);
        void* p_live = cache_wq.reserve_host_buffer(300);
        CHECK(p_live != nullptr);
        {
          Qwen38ParkedEntry e_live;
          e_live.identity = id;
          e_live.tokens = std::vector<std::int32_t>(300, 138);
          e_live.in_vram = false;
          e_live.payload.ptr = p_live;
          e_live.payload.gdn_conv_bytes = 300;
          CHECK(cache_wq.commit_entry(std::move(e_live)));
        }
        void* p_direct_wrap = alloc_wrapq.alloc_host(200);
        CHECK(p_direct_wrap != nullptr);
        {
          Qwen38ParkedEntry e_wq;
          e_wq.identity = id;
          e_wq.tokens = std::vector<std::int32_t>(300, 139);
          e_wq.in_vram = false;
          e_wq.needs_drain = true;
          e_wq.payload.ptr = p_direct_wrap;
          e_wq.payload.gdn_conv_bytes = ~std::uint64_t{0};
          e_wq.payload.gdn_rec_bytes = 201;
          e_wq.payload.kv_k_bytes = ~std::uint64_t{0};
          CHECK(!cache_wq.commit_entry(std::move(e_wq)));
        }
        CHECK(cache_wq.failed_releases_count() == 1);
        CHECK(cache_wq.stats().host_used_bytes == 300);
        // Host admission must remain blocked while the overflow-quarantined buffer is unreleased.
        CHECK(cache_wq.reserve_host_buffer(100) == nullptr);
        // A direct commit against the blocked tier must fail fast WITHOUT evicting healthy p_live!
        void* p_blocked = alloc_wrapq.alloc_host(150);
        CHECK(p_blocked != nullptr);
        {
          Qwen38ParkedEntry e_blk;
          e_blk.identity = id;
          e_blk.tokens = std::vector<std::int32_t>(300, 141);
          e_blk.in_vram = false;
          e_blk.payload.ptr = p_blocked;
          e_blk.payload.gdn_conv_bytes = 150;
          CHECK(!cache_wq.commit_entry(std::move(e_blk)));
        }
        CHECK(cache_wq.stats().host_entries == 1);
        CHECK(cache_wq.stats().host_used_bytes == 300);
        CHECK(arena.live_host.count(p_live) == 1);
        CHECK(arena.live_host.count(p_blocked) == 0);
        drain_ready = true;
        // Retry frees p_direct_wrap, lifts the overflow quarantine block, and preserves p_live's 300 bytes!
        void* p_probe = cache_wq.reserve_host_buffer(100);
        CHECK(p_probe != nullptr);
        cache_wq.release_uncommitted_buffer(p_probe, /*is_vram=*/false, /*bytes=*/0, /*sync_failed=*/false);
        CHECK(cache_wq.failed_releases_count() == 0);
        CHECK(cache_wq.stats().host_used_bytes == 300);
        cache_wq.clear();
      }
      // VRAM overflow quarantine must block evict_one_vram_for_external() without evicting healthy VRAM entries!
      {
        auto alloc_vq = arena.make_allocator();
        bool vdrain_ready = false;
        alloc_vq.drain_stream = [&]() noexcept -> bool { return vdrain_ready; };
        Qwen38ParkedCache cache_vq(1000, 1000, alloc_vq);
        void* pv_live = cache_vq.reserve_vram_buffer(300);
        CHECK(pv_live != nullptr);
        {
          Qwen38ParkedEntry ev_live;
          ev_live.identity = id;
          ev_live.tokens = std::vector<std::int32_t>(300, 142);
          ev_live.in_vram = true;
          ev_live.payload.ptr = pv_live;
          ev_live.payload.gdn_conv_bytes = 300;
          CHECK(cache_vq.commit_entry(std::move(ev_live)));
        }
        void* pv_wrap = alloc_vq.alloc_vram(200);
        CHECK(pv_wrap != nullptr);
        {
          Qwen38ParkedEntry ev_wrap;
          ev_wrap.identity = id;
          ev_wrap.tokens = std::vector<std::int32_t>(300, 143);
          ev_wrap.in_vram = true;
          ev_wrap.needs_drain = true;
          ev_wrap.payload.ptr = pv_wrap;
          ev_wrap.payload.gdn_conv_bytes = ~std::uint64_t{0};
          ev_wrap.payload.gdn_rec_bytes = 201;
          ev_wrap.payload.kv_k_bytes = ~std::uint64_t{0};
          CHECK(!cache_vq.commit_entry(std::move(ev_wrap)));
        }
        CHECK(cache_vq.vram_admission_blocked());
        CHECK(cache_vq.failed_releases_count() == 1);
        CHECK(!cache_vq.evict_one_vram_for_external());
        CHECK(cache_vq.stats().vram_entries == 1);
        CHECK(cache_vq.vram_used_bytes() == 300);
        CHECK(arena.live_vram.count(pv_live) == 1);
        vdrain_ready = true;
        CHECK(cache_vq.evict_one_vram_for_external());
        CHECK(!cache_vq.vram_admission_blocked());
        CHECK(cache_vq.failed_releases_count() == 0);
        CHECK(cache_vq.stats().vram_entries == 1);
        CHECK(cache_vq.vram_used_bytes() == 300);
        cache_vq.clear();
      }
      // clear() encountering a throwing free must record quarantine_bytes so subsequent retry debits to 0.
      {
        auto alloc_clr = arena.make_allocator();
        bool fail_vfree = false;
        auto base_vfree = alloc_clr.free_vram;
        alloc_clr.free_vram = [&](void* p) {
          if (fail_vfree) throw std::runtime_error("clear vram free fault");
          base_vfree(p);
        };
        Qwen38ParkedCache cache_clr(1000, 1000, alloc_clr);
        void* p_clr = cache_clr.reserve_vram_buffer(350);
        CHECK(p_clr != nullptr);
        {
          Qwen38ParkedEntry e_clr;
          e_clr.identity = id;
          e_clr.tokens = std::vector<std::int32_t>(300, 140);
          e_clr.in_vram = true;
          e_clr.payload.ptr = p_clr;
          e_clr.payload.gdn_conv_bytes = 350;
          CHECK(cache_clr.commit_entry(std::move(e_clr)));
        }
        fail_vfree = true;
        cache_clr.clear();
        CHECK(cache_clr.failed_releases_count() == 1);
        CHECK(cache_clr.vram_used_bytes() == 350);
        fail_vfree = false;
        CHECK(cache_clr.evict_one_vram_for_external());
        CHECK(cache_clr.failed_releases_count() == 0);
        CHECK(cache_clr.vram_used_bytes() == 0);
      }
      CHECK(cache_res.stats().host_used_bytes == 0);
      CHECK(cache_res.stats().vram_used_bytes == 0);
      cache_res.clear();
    }
  }
  CHECK(arena.live_vram.empty());
  CHECK(arena.live_host.empty());
}

int main() {
  test_tier0_demotion_and_root_protection();
  test_oom_graceful_fallback();
  test_thermal_snapshot_parking_and_store_budget();
  test_unified_external_vram_budget_and_intermediate();
  test_superseded_parent_eviction_protects_sibling_tips();
  test_stage2f_audit_invariants();
  std::printf("PASS test_qwen38_parked_cache_cpu\n");
  return 0;
}
