// 3-tier MoE expert residency manager (HOT VRAM / WARM HostRegion / COLD hint-free mmap)
// with STRP v1 priority ordering, token-slice deadlock-free LRU staging, and #836 park/evict.
#pragma once

#include "core/arena.h"
#include "core/host_memory.h"
#include "core/paged_tier.h"
#include "glm5/glm5_config.h"
#include "glm5/glm5_expert_profile.h"
#include "glm5/glm5_gguf.h"
#include "glm5/glm5_mmap.h"
#include "glm5/glm5_safetensors.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ingine::glm5 {

struct Glm5ExpertTierConfig {
  std::uint64_t hot_vram_budget_bytes = std::numeric_limits<std::uint64_t>::max();
  std::uint64_t lru_vram_budget_bytes = 256ull << 20;
  std::uint64_t warm_ram_budget_bytes = 0;
  int min_lru_slots = 0;
  int bounce_slots = 4;
  bool enable_willneed = true;
  bool pin_warm_host_memory = true;
  std::filesystem::path expert_profile_path;
  std::vector<std::pair<int, int>> ranked_pairs_override;
};

struct Glm5ExpertTierStats {
  std::uint64_t total_routed_experts = 0;
  std::uint64_t hot_experts = 0;
  std::uint64_t warm_experts = 0;
  std::uint64_t cold_experts = 0;
  int lru_slots = 0;
  std::uint64_t hot_hits = 0;
  std::uint64_t lru_hits = 0;
  std::uint64_t warm_hits = 0;
  std::uint64_t cold_hits = 0;
  std::uint64_t evictions = 0;
  std::uint64_t h2d_bytes = 0;
  std::uint64_t willneed_calls = 0;
  std::uint64_t willneed_bytes = 0;
  std::uint64_t hot_vram_bytes = 0;
  std::uint64_t lru_vram_bytes = 0;
  std::uint64_t ptr_table_vram_bytes = 0;
  std::uint64_t warm_host_bytes = 0;
  std::uint64_t bounce_host_bytes = 0;
  std::uint64_t reader_wait_events = 0;
  bool warm_registered = false;
  bool parked = false;
};

class Glm5ExpertTierManager {
 public:
  Glm5ExpertTierManager(const Glm5Config& cfg, const Glm5GgufSet& gguf, Glm5ExpertTierConfig tier_cfg);
  Glm5ExpertTierManager(const Glm5Config& cfg, const Glm5SafetensorsSet& safetensors, Glm5ExpertTierConfig tier_cfg);
  ~Glm5ExpertTierManager();

  Glm5ExpertTierManager(const Glm5ExpertTierManager&) = delete;
  Glm5ExpertTierManager& operator=(const Glm5ExpertTierManager&) = delete;

  void ensure_ready();
  std::uint64_t park_weights(std::uint64_t target_free_bytes = 0);
  std::uint64_t evict_caches(std::uint64_t target_free_bytes = 0);

  bool layer_all_hot(int layer_idx) const noexcept;
  void prefetch_topk_async(int layer_idx, const std::int32_t* d_topk_ids, int T, cudaStream_t compute_stream);

  void execute_moe_layer(int layer_idx, const float* d_normed, const std::int32_t* d_topk_ids,
                         const float* d_topk_weights, float* d_exp_hidden, float* d_moe_out,
                         int T, cudaStream_t compute_stream, bool topk_already_prefetched = false);

  Glm5ExpertTierStats stats() const noexcept;
  bool all_experts_hot() const noexcept;

 private:
  enum class Tier : std::uint8_t { Hot = 0, Warm = 1, Cold = 2 };

  struct StExpertBundleDesc {
    Glm5StNvfp4Desc gate_fp4;
    Glm5StNvfp4Desc up_fp4;
    Glm5StNvfp4Desc down_fp4;
    Glm5StBf16Desc gate_bf16;
    Glm5StBf16Desc up_bf16;
    Glm5StBf16Desc down_bf16;
    bool valid = false;
  };

  struct ColdIoPool;

  struct LayerLayout {
    bool is_moe = false;
    int ff_exp = 0;
    std::uint32_t gate_type = 0;
    std::uint32_t up_type = 0;
    std::uint32_t down_type = 0;
    Glm5GgufTensorSpan span_gate;
    Glm5GgufTensorSpan span_up;
    Glm5GgufTensorSpan span_down;
    std::uint64_t gate_exp_bytes = 0;
    std::uint64_t up_exp_bytes = 0;
    std::uint64_t down_exp_bytes = 0;
    std::uint64_t up_rel_off = 0;
    std::uint64_t down_rel_off = 0;
    std::uint64_t bundle_bytes = 0;
    std::string st_layer_prefix;  // non-empty when backed by Glm5SafetensorsSet
    bool all_hot = false;
    ingine::DeviceBuffer d_all_hot_gate_ptrs;
    ingine::DeviceBuffer d_all_hot_up_ptrs;
    ingine::DeviceBuffer d_all_hot_down_ptrs;
  };

  struct Placement {
    Tier tier = Tier::Cold;
    std::uint64_t offset = 0;  // offset inside hot_vram_ (Hot) or warm_region_ (Warm)
    bool priority = false;
  };

  static std::uint64_t expert_key(int il, int e) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(il)) << 32) |
           static_cast<std::uint64_t>(static_cast<std::uint32_t>(e));
  }

  void init_placements_and_tiers();
  void copy_expert_bundle_to_host(int il, int e, std::byte* dst_bundle) const;
  void advise_cold_expert_willneed(int il, int e) const noexcept;
  void populate_hot_vram();
  void rebuild_all_hot_pointer_tables();
  void ensure_lru_slab();
  void ensure_slot_events();
  void ensure_topk_pinned(std::size_t count);
  void sync_all_slot_readers() noexcept;
  void destroy_slot_events() noexcept;
  void ensure_slice_ptr_buffers(std::size_t count, cudaStream_t compute_stream);
  void ensure_group_buffers(int T, int k_used, int n_expert, int H, cudaStream_t compute_stream);
  std::uint64_t release_group_buffers();

  Glm5Config cfg_;
  Glm5ExpertTierConfig tier_cfg_;
  std::optional<Glm5GgufMmapSet> mmap_;
  const Glm5SafetensorsSet* safetensors_ = nullptr;
  std::vector<LayerLayout> layers_;
  std::vector<Placement> placements_;  // [il * n_expert + e]
  std::vector<StExpertBundleDesc> st_expert_descs_;  // [il * n_expert + e], Safetensors only
  std::vector<std::pair<int, int>> priority_order_;
  std::unique_ptr<ColdIoPool> cold_io_pool_;

  std::uint64_t max_bundle_bytes_ = 0;
  std::uint64_t total_hot_bytes_ = 0;
  std::uint64_t total_warm_bytes_ = 0;
  std::uint64_t total_routed_experts_ = 0;
  std::uint64_t hot_count_ = 0;
  std::uint64_t warm_count_ = 0;
  std::uint64_t cold_count_ = 0;
  int configured_lru_slots_ = 0;

  ingine::DeviceBuffer hot_vram_;
  ingine::HostRegion warm_region_;
  ingine::VramLruSlab lru_slab_;
  ingine::PinnedBounceRing bounce_;
  ingine::TieredDmaStream dma_;
  cudaEvent_t ev_route_ready_ = nullptr;
  cudaEvent_t ev_topk_d2h_done_ = nullptr;

  std::size_t topk_pinned_cap_ = 0;
  ingine::MappedHostBuffer h_topk_pinned_;

  std::size_t slice_ptr_cap_ = 0;
  ingine::MappedHostBuffer h_slice_ptrs_pinned_;
  ingine::DeviceBuffer d_slice_ptrs_;

  // Reusable per-layer scratch buffers (zero heap allocations during decode).
  std::vector<int> scratch_non_hot_;
  std::vector<int> scratch_misses_;
  std::vector<int> scratch_used_slots_;
  std::vector<std::uint8_t*> scratch_vram_ptrs_;
  std::vector<std::uint32_t> scratch_seen_gen_;
  std::vector<std::uint32_t> scratch_miss_gen_;
  std::vector<std::uint32_t> scratch_advised_gen_;
  std::uint32_t seen_gen_counter_ = 0;
  std::uint32_t miss_gen_counter_ = 0;
  std::uint32_t advised_gen_counter_ = 0;

  int group_T_cap_ = 0;
  int group_max_tiles_cap_ = 0;
  ingine::DeviceBuffer d_group_tiles_;
  ingine::DeviceBuffer d_group_total_tiles_;
  ingine::DeviceBuffer d_sorted_tok_;
  ingine::DeviceBuffer d_sorted_ti_;
  ingine::DeviceBuffer d_moe_down_slots_;

  bool parked_ = false;
  std::uint64_t pin_gen_ = 0;
  std::uint64_t hot_hits_ = 0;
  std::uint64_t lru_hits_ = 0;
  std::uint64_t warm_hits_ = 0;
  std::uint64_t cold_hits_ = 0;
  std::uint64_t evictions_ = 0;
  std::uint64_t h2d_bytes_ = 0;
  std::uint64_t reader_wait_events_ = 0;
  mutable std::uint64_t st_willneed_calls_ = 0;
  mutable std::uint64_t st_willneed_bytes_ = 0;
  std::vector<cudaEvent_t> slot_read_done_;
  std::vector<bool> slot_has_reader_;
};

}  // namespace ingine::glm5
