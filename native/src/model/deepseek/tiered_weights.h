#pragma once

// Zero-CUDA 3-tier GGUF weight placement, page-cache-safe host staging,
// POSIX mmap Engram lookup store, and synthetic full-model CPU oracle (#833 Phase 2).
// Never include CUDA headers from this translation unit.

#include "ingine/generator.h"
#include "ingine/ngram_backend.h"
#include "model/deepseek/block_cpu.h"
#include "model/deepseek/config.h"
#include "model/deepseek/gguf_reader.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ingine::model::deepseek {

enum class DeepSeekTierRole {
  VramFixedDense,
  VramDynamicLruPool,
  HostRamColdExpert,
  NvmeMmapColdExpert,
  NvmeMmapEngram,
};

struct DeepSeekPlacementOptions {
  uint64_t vram_budget_bytes = 96ULL * 1024ULL * 1024ULL * 1024ULL;
  uint64_t host_ram_budget_bytes = 512ULL * 1024ULL * 1024ULL * 1024ULL;
  uint64_t kv_workspace_reserve_bytes = 12ULL * 1024ULL * 1024ULL * 1024ULL;
  uint64_t min_lru_slots = 16;
  uint64_t engram_rss_soft_cap_bytes = 1ULL * 1024ULL * 1024ULL * 1024ULL;
  // Host RAM cap in bytes for decoded-F32 4-way set-associative Engram row LRU cache
  // (0 = auto bounded up to default 524,288 slots / ~320 MiB at head_dim=160).
  uint64_t engram_cache_bytes = 0ULL;
  bool keep_embeddings_in_vram = true;
  bool allow_routed_nvme_mmap = true;
  bool allow_engram_nvme_mmap = true;
  bool advise_engram_random = true;
  bool pin_overflow_layers_in_vram = false;
};

struct DeepSeekLayerExpertLayout {
  int32_t layer_idx = 0;
  int32_t n_experts = 0;
  int32_t in_features = 0;
  int32_t moe_inter = 0;
  GgmlType gate_type = GgmlType::MXFP4;
  GgmlType up_type = GgmlType::MXFP4;
  GgmlType down_type = GgmlType::MXFP4;
  uint64_t gate_bytes = 0;
  uint64_t up_bytes = 0;
  uint64_t down_bytes = 0;
  uint64_t gate_off = 0;   // Offset within unified 256B-aligned VRAM/host expert slot
  uint64_t up_off = 0;
  uint64_t down_off = 0;
  uint64_t slot_bytes = 0;  // Padded per-(layer, expert) triple size in this layer
  bool placed_in_vram_static = false;
  uint64_t vram_static_base_offset = 0;
  bool placed_in_host_ram = false;
  uint64_t host_region_base_offset = 0;
};

struct DeepSeekTensorPlacementEntry {
  std::string name;
  DeepSeekTierRole role = DeepSeekTierRole::VramFixedDense;
  uint64_t bytes = 0;
  int32_t layer_idx = -1;
};

struct DeepSeekTierPlacementPlan {
  std::string pack_id;
  std::string weight_manifest_sha256;
  std::string shard_set_sha256;
  DeepSeekPlacementOptions options;

  uint64_t vram_dense_bytes = 0;
  uint64_t vram_kv_workspace_bytes = 0;
  uint64_t vram_static_routed_bytes = 0;
  uint64_t vram_lru_slot_bytes = 0;
  uint64_t vram_lru_num_slots = 0;
  uint64_t vram_lru_total_bytes = 0;
  uint64_t vram_total_planned_bytes = 0;

  uint64_t host_routed_bytes = 0;
  uint64_t nvme_routed_bytes = 0;
  uint64_t nvme_engram_bytes = 0;
  uint64_t total_expert_triples = 0;
  uint64_t vram_static_expert_triples = 0;
  uint64_t host_expert_triples = 0;
  uint64_t nvme_expert_triples = 0;

  bool feasible = false;
  std::string feasibility_reason;
  std::vector<DeepSeekLayerExpertLayout> layer_experts;
  std::vector<DeepSeekTensorPlacementEntry> summary_entries;
};

bool build_deepseek_tier_placement_plan(const GgufPack& pack,
                                        const DeepSeekPlacementOptions& opts,
                                        bool require_verified_pack,
                                        DeepSeekTierPlacementPlan* out,
                                        std::string* err);

// Pure-POSIX mmap / open-FD host store for verified multi-shard DeepSeek-V4.1 GGUF packs.
// Streams cold routed experts into caller-owned host buffers with POSIX_FADV_DONTNEED so
// Linux page cache does not double-count gigabytes, and serves Engram rows via isolated
// page-aligned read-only mmaps with bounded RSS tracking (/proc/self/smaps + getrusage).
class DeepSeekTieredHostStore {
 public:
  DeepSeekTieredHostStore();
  ~DeepSeekTieredHostStore();

  DeepSeekTieredHostStore(const DeepSeekTieredHostStore&) = delete;
  DeepSeekTieredHostStore& operator=(const DeepSeekTieredHostStore&) = delete;
  DeepSeekTieredHostStore(DeepSeekTieredHostStore&& other) noexcept;
  DeepSeekTieredHostStore& operator=(DeepSeekTieredHostStore&& other) noexcept;

  bool init(const GgufPack& pack,
            const DeepSeekPlacementOptions& opts,
            bool require_verified_pack,
            std::string* err);
  void close() noexcept;

  bool initialized() const noexcept { return initialized_; }
  const GgufPack& pack() const noexcept { return pack_; }
  const DeepSeekTierPlacementPlan& plan() const noexcept { return plan_; }

  // Copies a dense or metadata tensor raw payload via open shard FD (does not copy routed/engram tables).
  bool read_tensor_raw(const std::string& tensor_name,
                       std::vector<uint8_t>* out_bytes,
                       GgufTensorInfo* out_info,
                       std::string* err) const;

  // Streams all host-eligible routed expert triples into caller-allocated `dst_host_buf`
  // (`dst_bytes >= plan().host_routed_bytes`), calling POSIX_FADV_DONTNEED on consumed chunks.
  bool populate_routed_host_buffer(void* dst_host_buf,
                                   size_t dst_bytes,
                                   std::string* err);

  // Reads one `(layer_idx, expert_id)` triple packed as [gate | up | down] directly from shard FDs.
  bool read_routed_expert_packed_from_disk(int32_t layer_idx,
                                           int32_t expert_id,
                                           void* dst_buf,
                                           size_t dst_capacity,
                                           std::string* err) const;

  // Copies one `(layer_idx, expert_id)` triple packed as [gate | up | down] at layer offsets into
  // `dst_buf` (`dst_capacity >= layout.slot_bytes`), reading from `opt_host_buf` when resident or
  // via open-FD pread from NVMe shards otherwise.
  bool fetch_routed_expert_packed(int32_t layer_idx,
                                  int32_t expert_id,
                                  const void* opt_host_buf,
                                  size_t opt_host_bytes,
                                  void* dst_buf,
                                  size_t dst_capacity,
                                  bool* out_from_host_ram,
                                  std::string* err) const;

  // Gathers Engram lookup rows for `engram_slot` (`0` or `1` -> layer 1 or 14) across
  // `global_row_ids` from isolated Engram mmap VMAs. Masked/negative IDs write zeroed rows.
  bool gather_engram_rows_raw(int32_t engram_slot,
                              std::span<const int64_t> global_row_ids,
                              std::vector<uint8_t>* out_raw,
                              uint64_t* out_row_bytes,
                              GgmlType* out_type,
                              uint64_t* out_major_faults_delta,
                              uint64_t* out_minor_faults_delta,
                              std::string* err) const;

  // Gathers decoded F32 Engram rows for `engram_slot`, consulting any active PLOVL01 live overlay
  // first, then the bounded 4-way set-associative host LRU cache, then read-only base mmap with
  // POSIX_FADV_WILLNEED prefetch on cache misses. Masked/negative IDs emit exact zero rows.
  // Never mutates base mmap tables or shard files (invariant: base_ple_edits == 0).
  bool gather_engram_rows_f32(int32_t engram_slot,
                              std::span<const int64_t> global_row_ids,
                              std::vector<float>* out_f32,
                              uint64_t* out_major_faults_delta = nullptr,
                              uint64_t* out_minor_faults_delta = nullptr,
                              std::string* err = nullptr,
                              bool bypass_overlay = false) const;

  // Native Engram / PLOVL01 table geometry, live overlay lifecycle, and N-Gram telemetry.
  bool has_engram_table() const noexcept;
  uint64_t engram_total_rows() const noexcept;
  int engram_head_dim() const noexcept;
  int engram_table_layers() const noexcept;
  uint64_t engram_slot_row_base(int32_t engram_slot) const noexcept;
  ingine::model::PleOverlayStatus engram_overlay_status(uint64_t prefix_cache_invalidations = 0) const;
  ingine::ngram::NGramCapabilities engram_ngram_capabilities() const;
  ingine::ngram::NGramTelemetry engram_ngram_telemetry(
      ingine::ngram::PolicyMode effective_policy = ingine::ngram::PolicyMode::Auto,
      bool human_override = false) const;
  ingine::model::PleOverlayStatus install_engram_overlay_binary(std::span<const std::uint8_t> bytes);
  ingine::model::PleOverlayStatus install_engram_overlay_json(std::string_view json_body);
  ingine::model::PleOverlayStatus load_engram_overlay_file(const std::filesystem::path& path);
  std::optional<std::vector<std::uint8_t>> export_engram_overlay_binary() const;
  ingine::model::PleOverlayStatus clear_engram_overlay();

  // Advises kernel to drop clean Engram mmap pages when RSS exceeds soft cap.
  void advise_engram_dontneed() const noexcept;

  // Exact VmRSS currently backed by our isolated Engram mmap VMAs via /proc/self/smaps.
  uint64_t engram_mmap_rss_bytes() const noexcept;

  // Number of /proc/self/smaps scans performed by this store (diagnostic counter).
  uint64_t engram_smaps_scan_count() const noexcept {
    return engram_smaps_scan_count_.load(std::memory_order_relaxed);
  }

 private:
  struct EngramMappedSlice {
    int32_t slot_index = -1;
    uint32_t shard_index = 0;
    void* map_addr = nullptr;
    size_t map_len = 0;
    size_t tensor_offset_in_map = 0;
    uint64_t tensor_bytes = 0;
    uint64_t row_bytes = 0;         // Packed output row bytes (in ggml_type)
    uint64_t hf_raw_row_bytes = 0;  // Disk row bytes when hf_encoding != RawNative
    int64_t num_rows = 0;
    int64_t row_dim = 0;
    uint64_t flat_row_base = 0;
    uint64_t file_data_offset = 0;
    GgmlType ggml_type = GgmlType::Q8_0;
    HfTensorEncoding hf_encoding = HfTensorEncoding::RawNative;

    // Optional companion scale VMA (true POSIX mmap on HF Safetensors Engram scale tensor).
    uint32_t scale_shard_index = 0;
    void* scale_map_addr = nullptr;
    size_t scale_map_len = 0;
    size_t scale_offset_in_map = 0;
    uint64_t scale_file_offset = 0;
    uint64_t scale_row_bytes = 0;
  };

  struct EngramRuntimeState;

  const EngramMappedSlice* find_engram_slice(int32_t engram_slot) const noexcept;
  bool read_engram_base_row_f32_readonly(const EngramMappedSlice& slice,
                                         uint64_t local_row_idx,
                                         float* out_f32,
                                         std::string* err) const;
  void prefetch_engram_rows_disk(const EngramMappedSlice& slice,
                                 std::span<const uint64_t> sorted_local_rows) const noexcept;
  void maybe_trim_engram_rss_after_touch(uint64_t touched_rows,
                                         uint64_t row_bytes,
                                         uint64_t maj_d,
                                         uint64_t min_d) const noexcept;

  bool pread_exact(uint32_t shard_index, uint64_t file_offset, uint64_t bytes, void* dst, std::string* err) const;
  bool pread_routed_expert_matrix(const std::string& tensor_name,
                                  int32_t expert_id,
                                  uint64_t expected_expert_bytes,
                                  void* dst,
                                  std::string* err) const;

  bool initialized_ = false;
  GgufPack pack_;
  DeepSeekTierPlacementPlan plan_;
  std::vector<int> shard_fds_;
  std::vector<EngramMappedSlice> engram_mmaps_;
  uint64_t page_size_bytes_ = 4096ULL;
  mutable std::atomic<uint64_t> engram_rss_upper_bound_bytes_{0ULL};
  mutable std::atomic<uint64_t> engram_smaps_scan_count_{0ULL};
  std::unique_ptr<EngramRuntimeState> engram_rt_;
};

// Writes a complete multi-shard verified DeepSeek-V4.1 GGUF pack for CPU / single-GPU testing
// (supports Schema A BF16/Q8_0/MXFP4, Schema B Q6_K/IQ4_NL/IQ3_S, and Acrogenesis IQ2_XXS/IQ2_S).
bool write_synthetic_deepseek_gguf_pack(const std::filesystem::path& output_dir,
                                        const DeepSeekV41Config& cfg,
                                        DeepSeekSyntheticQuantProfile profile,
                                        int num_shards,
                                        uint32_t seed,
                                        GgufPack* out_verified_pack,
                                        ExpectedGgufPackPin* out_pin,
                                        std::string* err);

// Computes independent CPU FP64 logits via `output_norm` + `output.weight` from final_collapsed.
bool run_synthetic_full_model_cpu_oracle(const GgufPack& pack,
                                         std::span<const int32_t> token_ids,
                                         std::span<const uint8_t> token_mask,
                                         std::span<const int32_t> capture_positions,
                                         bool fp32_warp_sim,
                                         int num_threads,
                                         std::vector<float>* out_logits_per_capture,
                                         std::vector<float>* out_final_collapsed,
                                         std::string* err);

}  // namespace ingine::model::deepseek
