// GPU-side Paged MoE Expert Cache with Next-Layer Predicted Pre-Copy and Paper 2 Domain-Warm Residency (#815).
//
// Attribution:
//   GPU-side LRU residency decision, direct-read UVA gather, and overlapped next-layer predicted
//   pre-copy design inspired by and attributed to SGLang Paged Experts (Jan Schalkamp, Xiaoyu Zhang
//   & SGLang Team, Dec 2, 2026; https://www.lmsys.org/blog/2026-12-02-paged-experts/ and
//   sgl-project/sglang#51279, Apache License 2.0). Implemented natively for Atlas3DSS/atlas-ingine
//   with zero kernel rewrite in moe.cu, native Inkling sigmoid+bias routing + looped visit look-ahead,
//   and Paper 2 domain-warm atlas residency seeding.
#pragma once

#include "core/act.h"
#include "core/arena.h"
#include "core/host_memory.h"
#include "kernels/moe/moe.h"
#include "kernels/moe/paged_experts.h"
#include "core/gpu_compat.h"
#include "model/model_data.h"
#include "model/paged_expert_policy.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace ingine::model {

class PagedExpertCache {
 public:
  struct LayerSlotView {
    const void* w13 = nullptr;
    const void* w13_scale = nullptr;  // block scales or EXL3 w13_rin
    const float* w13_factor = nullptr;
    const void* w13_rout = nullptr;
    const void* w2 = nullptr;
    const void* w2_scale = nullptr;   // block scales or EXL3 w2_rin
    const float* w2_factor = nullptr;
    const void* w2_rout = nullptr;
  };

  // Load all LAYERS x EXPERTS in kernel-native packed layout into a single pinned UVA HostRegion,
  // allocate K contiguous GPU slots per layer, and seed initial residency (Paper 2 warm atlas or neutral).
  static std::shared_ptr<PagedExpertCache> create(
      const std::filesystem::path& model_dir,
      const std::array<ExpertFormat, LAYERS>& w13_formats,
      const std::array<ExpertFormat, LAYERS>& w2_formats,
      const std::array<std::vector<float>, LAYERS>& router_biases,
      const std::array<const float*, LAYERS>& d_w13_factors_full,
      const std::array<const float*, LAYERS>& d_w2_factors_full,
      std::size_t expert_vram_budget,
      const PagedExpertsConfig& cfg,
      cudaStream_t stream);

  // Build a PagedExpertCache from already-loaded resident Weights (for synthetic & parity tests).
  // Copies all LAYERS x EXPERTS from `weights` into the pinned UVA host store and seeds K slots per layer.
  static std::shared_ptr<PagedExpertCache> create_from_weights(
      const Weights& weights,
      const PagedExpertsConfig& cfg,
      cudaStream_t stream);

  ~PagedExpertCache();
  PagedExpertCache(const PagedExpertCache&) = delete;
  PagedExpertCache& operator=(const PagedExpertCache&) = delete;

  int slots_per_layer() const noexcept { return slots_per_layer_; }
  bool precopy_enabled() const noexcept { return precopy_enabled_; }
  int precopy_blocks() const noexcept { return precopy_blocks_; }
  bool warm_atlas_loaded() const noexcept { return warm_atlas_loaded_; }
  // Maximum decode tokens per static slice guaranteed to fit in K GPU slots (M * TOP_K <= K).
  int max_decode_slice_tokens() const noexcept {
    const int s = slots_per_layer_ / TOP_K;
    return s > 0 ? s : 1;
  }

  // Contiguous K-slot GPU pointers for decode (pass with ptrs=nullptr and remapped slot ids to moe_up/moe_down).
  LayerSlotView decode_slot_view(int l) const noexcept;

  // Per-expert [EXPERTS] device pointer table for prefill wave staging.
  kernels::moe::ExpertPtrs prefill_layer_ptrs(int l) const noexcept;

  // --- Decode CUDA-graph-capturable execution hooks (zero host sync!) ---
  // Wait on `main_stream` for the pre-copy forked by visit `prev_visit` targeting this visit's physical layer.
  void join_precopy(int prev_visit, cudaStream_t main_stream);

  // Run GPU-side LRU decide + direct-read UVA gather for a slice of `tok_m` tokens (`tok_m * TOP_K <= K`).
  // Returns device pointer to `tok_m * TOP_K` remapped GPU slot indices in `[0, K)`.
  const int* prepare_decode_slice(int l, const int* d_idx, int tok_m, cudaStream_t main_stream);

  // Fork next-layer predicted pre-copy onto `precopy_stream_` using visit `visit`'s MLP input `d_xm_row0`.
  // Race-free: copies `d_xm_row0` (4,608 B) into dedicated `d_pred_x_` on `main_stream` before signaling fork_ev.
  void launch_next_precopy(int visit, int next_layer, const ActT* d_xm_row0, const ActT* d_next_router_bf16,
                           const float* d_next_router_bias, cudaStream_t main_stream);

  // --- Eager prefill wave staging (handles up to all 128 active experts cleanly inside K slots) ---
  void run_prefill_layer(int l, const int* d_counts, cudaStream_t compute_stream,
                         const std::function<void(const std::uint8_t* d_active_mask)>& launch_moe_pair);

  // Restore exact initial residency (Paper 2 warm atlas or neutral) and zero runtime counters (used after graph capture).
  void reset_to_initial_residency(cudaStream_t stream);
  void reset_runtime_stats(cudaStream_t stream);

  // Test hook: inject GPU clock64 spin between precopy_plan and precopy gather to stress fork/join ordering.
  void set_debug_side_sleep_cycles(std::uint64_t cycles) noexcept { debug_side_sleep_cycles_ = cycles; }

  // Synchronize stream and read cumulative GPU + prefill telemetry.
  PagedExpertStats read_stats(cudaStream_t stream) const;
  std::string summary(cudaStream_t stream = nullptr) const;

  // Verification helper: checks strict slot<->expert bijection AND byte-for-byte equality between every
  // resident GPU slot across all 24 layers and its corresponding pinned host expert payload.
  // Throws std::logic_error on any mismatch.
  void verify_all_slots_match_host(cudaStream_t stream) const;

 private:
  struct LayerLayout {
    std::size_t w13_bytes = 0;
    std::size_t w13_scale_bytes = 0;  // block scales or EXL3 rin
    std::size_t w13_factor_bytes = 0; // 4 B for scaled-block, 0 for MXFP8/EXL3
    std::size_t w13_rout_bytes = 0;   // EXL3 rout, 0 otherwise
    std::size_t w2_bytes = 0;
    std::size_t w2_scale_bytes = 0;   // block scales or EXL3 rin
    std::size_t w2_factor_bytes = 0;  // 4 B for scaled-block, 0 for MXFP8/EXL3
    std::size_t w2_rout_bytes = 0;    // EXL3 rout, 0 otherwise
    std::size_t slot_total_bytes = 0; // sum of per-expert bytes across paged tensors
  };

  struct LayerState {
    LayerLayout layout;
    InitialLayerResidency initial;

    // Offsets into host_store_ (each tensor stored contiguously as [EXPERTS, row_bytes]).
    std::size_t h_off_w13 = 0;
    std::size_t h_off_w13_scale = 0;
    std::size_t h_off_w13_factor = 0;
    std::size_t h_off_w13_rout = 0;
    std::size_t h_off_w2 = 0;
    std::size_t h_off_w2_scale = 0;
    std::size_t h_off_w2_factor = 0;
    std::size_t h_off_w2_rout = 0;

    // GPU K-slot contiguous storage (one DeviceBuffer per layer, carved 256-byte aligned).
    DeviceBuffer gpu_slots;
    std::uint8_t* g_w13 = nullptr;
    std::uint8_t* g_w13_scale = nullptr;
    float* g_w13_factor = nullptr;
    std::uint8_t* g_w13_rout = nullptr;
    std::uint8_t* g_w2 = nullptr;
    std::uint8_t* g_w2_scale = nullptr;
    float* g_w2_factor = nullptr;
    std::uint8_t* g_w2_rout = nullptr;

    kernels::moe::PagedTensorTable tensor_table{};

    // GPU residency & planner metadata (one small DeviceBuffer per layer).
    DeviceBuffer meta_dev;
    std::int64_t* d_step = nullptr;          // [1]
    std::int32_t* d_slot_expert = nullptr;   // [K]
    std::int32_t* d_expert_slot = nullptr;   // [EXPERTS]
    std::int64_t* d_slot_lastuse = nullptr;  // [K]
    std::int32_t* d_src = nullptr;           // [K] demand plan src
    std::int32_t* d_dst = nullptr;           // [K] demand plan dst
    std::int32_t* d_count = nullptr;         // [1] demand plan count
    std::int32_t* d_pre_src = nullptr;       // [K] pre-copy plan src
    std::int32_t* d_pre_dst = nullptr;       // [K] pre-copy plan dst
    std::int32_t* d_pre_count = nullptr;     // [1] pre-copy plan count
    std::int32_t* d_pre_last = nullptr;      // [K] previous pre-copied experts
    std::int64_t* d_pre_stamp = nullptr;     // [1] step of previous pre-copy
    std::uint64_t* d_decide_stats = nullptr; // [3]: routed_hits, routed_misses, demand_copies
    std::uint64_t* d_pre_counts = nullptr;   // [4]: planned, used, wasted, skipped

    // Prefill per-expert [EXPERTS] device pointer table (6 x 128 pointers = 6 KiB).
    DeviceBuffer prefill_ptrs_dev;
    std::uint8_t** d_pf_w13 = nullptr;
    std::uint8_t** d_pf_w13_s = nullptr;
    std::uint8_t** d_pf_w13_rout = nullptr;
    std::uint8_t** d_pf_w2 = nullptr;
    std::uint8_t** d_pf_w2_s = nullptr;
    std::uint8_t** d_pf_w2_rout = nullptr;
  };

  static constexpr int kMaxVisitEvents = 128;   // covers up to MAX_PASSES=8 (108 visits)
  static constexpr int kMaxPrefillWaves = 17;   // 1 resident wave + ceil(128 / 8) missing waves

  PagedExpertCache() = default;
  static LayerLayout layout_for(ExpertFormat w13_fmt, ExpertFormat w2_fmt);
  void allocate_gpu_and_init(const PagedExpertsConfig& cfg,
                             const std::vector<std::vector<float>>& scores,
                             bool use_score_order,
                             cudaStream_t stream);
  void seed_layer_to_gpu(int l, cudaStream_t stream);
  void sync_prefill_ptrs_for_layer(int l, const std::vector<std::int32_t>& expert_slot, int wave_slot,
                                   cudaStream_t stream);

  int slots_per_layer_ = 64;
  bool precopy_enabled_ = true;
  int precopy_max_copies_ = 3;
  float precopy_margin_ = 0.0f;
  int full_gather_blocks_ = 128;
  int precopy_blocks_ = 32;
  int predict_blocks_ = 8;
  bool warm_atlas_loaded_ = false;
  std::string warm_domain_ = "cm";
  std::uint64_t debug_side_sleep_cycles_ = 0;

  std::array<ExpertFormat, LAYERS> w13_formats_{};
  std::array<ExpertFormat, LAYERS> w2_formats_{};
  std::array<LayerState, LAYERS> layers_{};

  HostRegion host_store_;
  std::size_t gpu_slot_vram_bytes_ = 0;
  std::size_t host_store_ram_bytes_ = 0;

  // Shared decode & pre-copy scratch (fixed addresses for CUDA graph capture).
  DeviceBuffer run_ids_dev_;      // int32 [8 * TOP_K]
  DeviceBuffer pred_x_dev_;       // ActT [HIDDEN]
  DeviceBuffer pred_logits_dev_;  // float [EXPERTS]
  cudaStream_t precopy_stream_ = nullptr;
  std::array<cudaEvent_t, kMaxVisitEvents> fork_ev_{};
  std::array<cudaEvent_t, kMaxVisitEvents> precopy_done_ev_{};

  // Prefill staging scratch (eager only; per-wave pinned slots prevent CPU overwrite of in-flight H2D).
  MappedHostBuffer pf_counts_host_;     // int32 [EXPERTS]
  MappedHostBuffer pf_mask_host_;       // uint8 [kMaxPrefillWaves * EXPERTS]
  MappedHostBuffer pf_ptrs_wave_host_;  // uint8* [kMaxPrefillWaves * 6 * EXPERTS]
  DeviceBuffer pf_mask_dev_;            // uint8 [EXPERTS]
  std::uint64_t prefill_copies_ = 0;
  std::uint64_t prefill_h2d_bytes_ = 0;
};

}  // namespace ingine::model
