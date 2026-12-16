// CUDA runtime for model-agnostic QSA FP32 sidecar indexing and fused/indexed sparse-page decode.
//
// Attribution:
//   - QSA FP32 block-indexer architecture & head_dim^-0.5 scoring adapted from higa2515 / kuraneko1
//     (@_ryu15_, Apache-2.0): qsa-indexer-forge, Qwen3.8-27B-QSA-BF16, Qwen3.8-27B-QSA-GGUF.
#pragma once

#include "ingine/qsa_sidecar.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ingine {

// Immutable GPU-resident FP32 QSA sidecar weights. Allocates its own device memory without
// modifying any base model weights.
class QsaSidecarGpu {
 public:
  struct LayerDevicePtrs {
    int layer_index = -1;
    const float* q_proj = nullptr;        // [num_heads * head_dim, hidden_size]
    const float* k_proj = nullptr;        // [head_dim, hidden_size]
    const float* q_norm = nullptr;        // [head_dim]
    const float* k_norm = nullptr;        // [head_dim]
    const float* k_block_norm = nullptr;  // [head_dim]
    int hidden_size = 0;
    int num_heads = 0;
    int head_dim = 0;
    int rope_dim = 64;
    int block_size = kQsaDefaultBlockSize;
    float norm_eps = 1e-6f;
    bool zero_centered_norm = true;
    bool skip_pre_pool_k_norm = false;  // true => native Qwen4 order: mean(raw_k) -> k_layernorm -> RoPE
    float logit_scale = 0.0f;
  };

  ~QsaSidecarGpu();
  QsaSidecarGpu(const QsaSidecarGpu&) = delete;
  QsaSidecarGpu& operator=(const QsaSidecarGpu&) = delete;

  static std::unique_ptr<QsaSidecarGpu> create(std::shared_ptr<const QsaSidecar> sidecar,
                                               cudaStream_t stream = nullptr);

  [[nodiscard]] const QsaSidecar& host_sidecar() const noexcept { return *sidecar_; }
  [[nodiscard]] std::uint64_t device_bytes() const noexcept { return device_bytes_; }
  [[nodiscard]] const LayerDevicePtrs* find_layer(int layer_index) const noexcept;
  [[nodiscard]] const LayerDevicePtrs& layer_at_slot(int slot) const noexcept { return layers_[slot]; }
  [[nodiscard]] int num_layers() const noexcept { return static_cast<int>(layers_.size()); }

 private:
  QsaSidecarGpu() = default;

  std::shared_ptr<const QsaSidecar> sidecar_;
  float* arena_dev_ = nullptr;
  std::uint64_t device_bytes_ = 0;
  std::vector<LayerDevicePtrs> layers_;
};

// Per-session, per-full-attention-layer GPU indexer cache & page-selection workspace.
class QsaLayerStateGpu {
 public:
  QsaLayerStateGpu(int max_ctx, int num_heads, int head_dim, int block_size);
  ~QsaLayerStateGpu();

  QsaLayerStateGpu(const QsaLayerStateGpu&) = delete;
  QsaLayerStateGpu& operator=(const QsaLayerStateGpu&) = delete;

  void reset(cudaStream_t stream = nullptr);

  // Captures the tiny incomplete tail block (< block_size tokens) on host for exact checkpoint/truncate.
  [[nodiscard]] std::size_t tail_floats() const noexcept {
    const int tail_len = valid_tokens_ % block_size_;
    return (tail_len > 0) ? (static_cast<std::size_t>(tail_len) * static_cast<std::size_t>(head_dim_)) : 0u;
  }
  cudaError_t enqueue_save_tail_to_host_checked(float* dst_host, std::size_t dst_floats,
                                                cudaStream_t stream = nullptr) const noexcept;
  void reset_device_noexcept(cudaStream_t stream = nullptr) noexcept;
  std::vector<float> save_tail_to_host(cudaStream_t stream = nullptr) const;
  void truncate(int new_token_count, const std::vector<float>& saved_tail_host, cudaStream_t stream = nullptr);

  [[nodiscard]] int max_ctx() const noexcept { return max_ctx_; }
  [[nodiscard]] int max_blocks() const noexcept { return max_blocks_; }
  [[nodiscard]] int num_heads() const noexcept { return num_heads_; }
  [[nodiscard]] int head_dim() const noexcept { return head_dim_; }
  [[nodiscard]] int block_size() const noexcept { return block_size_; }
  [[nodiscard]] int valid_tokens() const noexcept { return valid_tokens_; }
  [[nodiscard]] int completed_blocks() const noexcept { return completed_blocks_; }
  [[nodiscard]] std::uint64_t device_bytes() const noexcept { return device_bytes_; }

  void set_valid_tokens(int n) noexcept {
    valid_tokens_ = n;
    completed_blocks_ = n / block_size_;
  }

  float* k_tail_normed_dev() noexcept { return k_tail_normed_; }
  float* k_blocks_rot_dev() noexcept { return k_blocks_rot_; }
  float* q_idx_dev() noexcept { return q_idx_; }
  float* k_tmp_dev() noexcept { return k_tmp_; }
  float* block_scores_dev() noexcept { return block_scores_; }
  std::int32_t* selected_blocks_dev() noexcept { return selected_blocks_; }
  std::int32_t* selected_count_dev() noexcept { return selected_count_; }
  std::uint32_t* select_scratch_dev() noexcept { return select_scratch_; }

  const float* k_blocks_rot_dev() const noexcept { return k_blocks_rot_; }
  const float* block_scores_dev() const noexcept { return block_scores_; }
  const std::int32_t* selected_blocks_dev() const noexcept { return selected_blocks_; }
  const std::int32_t* selected_count_dev() const noexcept { return selected_count_; }

  // Ensures k_chunk_scratch holds at least `m * head_dim` floats for prefill ingest.
  float* ensure_prefill_k_scratch(int m);

 private:
  int max_ctx_ = 0;
  int max_blocks_ = 0;
  int num_heads_ = 0;
  int head_dim_ = 0;
  int block_size_ = kQsaDefaultBlockSize;
  int valid_tokens_ = 0;
  int completed_blocks_ = 0;
  std::uint64_t device_bytes_ = 0;

  float* k_tail_normed_ = nullptr;        // [block_size, head_dim]
  float* k_blocks_rot_ = nullptr;         // [max_blocks, head_dim]
  float* q_idx_ = nullptr;                // [num_heads, head_dim]
  float* k_tmp_ = nullptr;                // [head_dim]
  float* block_scores_ = nullptr;         // [max_blocks]
  std::int32_t* selected_blocks_ = nullptr;  // [max_blocks + 1]
  std::int32_t* selected_count_ = nullptr;   // [1]
  std::uint32_t* select_scratch_ = nullptr;  // [2320] multi-CTA radix histogram scratch
  float* prefill_k_scratch_ = nullptr;
  std::size_t prefill_k_scratch_cap_ = 0;
};

// Maximum split-K CTAs per KV head used by qsa_cuda_indexed_paged_decode_attn_bf16.
inline constexpr int kQsaMaxDecodeSplits = 32;

// Required scratch floats for qsa_cuda_indexed_paged_decode_attn_bf16 split-K combine.
std::size_t qsa_cuda_decode_split_scratch_floats(int num_heads, int head_dim) noexcept;

// Incrementally projects normalized prefill hidden states `[m, hidden_size]` at `[pos_offset, pos_offset + m)`,
// normalizes indexer keys, pools newly completed `block_size`-token blocks into `state.k_blocks_rot_dev()`,
// and preserves any trailing incomplete block in `state.k_tail_normed_dev()`. Zero host syncs.
void qsa_cuda_ingest_prefill_chunk(const QsaSidecarGpu::LayerDevicePtrs& layer, QsaLayerStateGpu& state,
                                   const float* normed_hidden_f32, int m, int pos_offset, float rope_theta,
                                   cudaStream_t stream = nullptr);

// Single-token decode indexer step at position `pos` (`kv_len = pos + 1`):
//   1. Fused Q_idx + K_idx projection from `normed_hidden_f32 [hidden_size]`
//   2. Zero-centered RMSNorm + partial NeoX RoPE; incremental block completion when `(pos+1) % block_size == 0`
//   3. Scaled ReLU head-summed scoring (`head_dim^-0.5`) over completed cached blocks
//   4. Exact GPU top-K page selection (sink + recent local + mutually disjoint top-K foveal blocks)
// Writes ascending unique page/block IDs to `state.selected_blocks_dev()` and count to `state.selected_count_dev()`.
// Zero host syncs.
void qsa_cuda_decode_step_select(const QsaSidecarGpu::LayerDevicePtrs& layer, QsaLayerStateGpu& state,
                                 const float* normed_hidden_f32, int pos, float rope_theta, int top_k_tokens,
                                 int sink_tokens, int local_tokens, cudaStream_t stream = nullptr);

// Fused / indexed sparse-page decode attention over BF16 KV cache:
// Reads ONLY KV rows belonging to `selected_blocks_dev[0 .. *selected_count_dev - 1]` (skipping all
// non-selected pages completely). Supports both gated attention (`gate_row != nullptr`: out * sigmoid(gate))
// and ungated attention (`gate_row == nullptr`, e.g. standard dense transformers).
// `max_selected_blocks_hint` upper-bounds `*selected_count_dev` on host to size split-K without host sync.
void qsa_cuda_indexed_paged_decode_attn_bf16(const float* q_row, const float* gate_row, const __nv_bfloat16* k_cache,
                                             const __nv_bfloat16* v_cache, const std::int32_t* selected_blocks_dev,
                                             const std::int32_t* selected_count_dev, int max_selected_blocks_hint,
                                             int block_size, int kv_len, int num_heads, int num_kv_heads, int head_dim,
                                             float* split_scratch, std::size_t split_scratch_floats, float* out_row,
                                             cudaStream_t stream = nullptr);

// Full gated/ungated M=1 decode step helper: splits Q/gate (when `has_output_gate`), applies zero-centered
// Q/K RMSNorm + partial NeoX RoPE, appends K/V into BF16 caches at `pos`, and runs
// `qsa_cuda_indexed_paged_decode_attn_bf16` over the selected page IDs.
void qsa_cuda_full_attn_gated_sparse_decode_f32_kvbf16(
    const float* q_with_gate, float* k_raw_inout, const float* v_in, const __nv_bfloat16* q_norm_w,
    const __nv_bfloat16* k_norm_w, float rms_eps, float rope_theta, int pos, int num_heads, int num_kv_heads,
    int head_dim, int rotary_dim, __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, int max_cache_len,
    const std::int32_t* selected_blocks_dev, const std::int32_t* selected_count_dev, int max_selected_blocks_hint,
    int block_size, float* q_scratch, float* gate_scratch, float* split_scratch, std::size_t split_scratch_floats,
    float* out_attn, bool has_output_gate = true, cudaStream_t stream = nullptr);

}  // namespace ingine
