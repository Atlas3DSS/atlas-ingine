#include "backends/qwen38/qwen38_parked_cache.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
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

int main() {
  test_tier0_demotion_and_root_protection();
  test_oom_graceful_fallback();
  test_thermal_snapshot_parking_and_store_budget();
  test_unified_external_vram_budget_and_intermediate();
  std::printf("PASS test_qwen38_parked_cache_cpu\n");
  return 0;
}
