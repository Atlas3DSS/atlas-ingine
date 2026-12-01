#include "backends/qwen38/qwen38_parked_cache.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_set>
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

int main() {
  test_tier0_demotion_and_root_protection();
  test_oom_graceful_fallback();
  std::printf("PASS test_qwen38_parked_cache_cpu\n");
  return 0;
}
