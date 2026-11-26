#pragma once

#include "model/deepseek/block_cpu.h"
#include "model/deepseek/gguf_reader.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace ingine::model::deepseek {

// Pure-CUDA SM86/SM89/SM120a execution kernels for DeepSeek-V4.1-Flash-1017 (#833).
// Never include this header from CPU-only host translation units.

bool ggml_type_gpu_supported(GgmlType type) noexcept;

cudaError_t launch_ggml_dequant_row(GgmlType type,
                                    const void* d_raw,
                                    int64_t n_elems,
                                    float* d_out,
                                    cudaStream_t stream = nullptr);

cudaError_t launch_ggml_linear_f32(GgmlType type,
                                   const void* d_w_raw,
                                   const float* d_x,
                                   int m,
                                   int out_f,
                                   int in_f,
                                   float* d_out,
                                   cudaStream_t stream = nullptr);

cudaError_t launch_ggml_linear_bf16(GgmlType type,
                                    const void* d_w_raw,
                                    const uint16_t* d_x_bf16,
                                    int m,
                                    int out_f,
                                    int in_f,
                                    uint16_t* d_out_bf16,
                                    cudaStream_t stream = nullptr);

cudaError_t launch_ggml_grouped_wo_a_f32(GgmlType type,
                                         const void* d_w_raw,
                                         const float* d_x,
                                         int m,
                                         int o_groups,
                                         int o_lora_rank,
                                         int group_in_dim,
                                         float* d_out,
                                         cudaStream_t stream = nullptr);

cudaError_t launch_rmsnorm_f32(const float* d_x,
                               const float* d_weight,
                               int rows,
                               int dim,
                               double eps,
                               float* d_out,
                               cudaStream_t stream = nullptr);

cudaError_t launch_hc_split_sinkhorn_f32(const float* d_mixes,
                                         const float* d_hc_scale,
                                         const float* d_hc_base,
                                         int rows,
                                         int hc_mult,
                                         int sinkhorn_iters,
                                         float hc_eps,
                                         float* d_pre,
                                         float* d_post,
                                         float* d_comb,
                                         cudaStream_t stream = nullptr);

cudaError_t launch_hc_pre_f32(const float* d_x,
                              const float* d_pre,
                              int rows,
                              int hc_mult,
                              int dim,
                              float* d_out,
                              cudaStream_t stream = nullptr);

cudaError_t launch_hc_post_f32(const float* d_x,
                               const float* d_res,
                               const float* d_post,
                               const float* d_comb,
                               int rows,
                               int hc_mult,
                               int dim,
                               float* d_out,
                               cudaStream_t stream = nullptr);

cudaError_t launch_engram_gate_f32(const float* d_x,
                                   const float* d_key,
                                   const float* d_val,
                                   const float* d_weight_qk,
                                   const uint8_t* d_mask,
                                   int rows,
                                   int hc_mult,
                                   int dim,
                                   double rms_eps,
                                   float clamp_value,
                                   float* d_out,
                                   float* d_gates = nullptr,
                                   cudaStream_t stream = nullptr);

cudaError_t launch_apply_rope_norm_f32(float* d_x,
                                       const float* d_cos,
                                       const float* d_sin,
                                       int seq_len,
                                       int n_heads,
                                       int head_dim,
                                       int rope_dim,
                                       int pos_offset,
                                       int pos_stride,
                                       bool inverse,
                                       cudaStream_t stream = nullptr);

cudaError_t launch_csa_compress_pool_f32(const float* d_x_kv,
                                         const float* d_x_score,
                                         const float* d_norm_w,
                                         int seq_len,
                                         int head_dim,
                                         int ratio,
                                         int start_pos,
                                         double eps,
                                         float* d_partial_kv,
                                         float* d_partial_score,
                                         float* d_out_latents,
                                         int* out_groups,
                                         cudaStream_t stream = nullptr);

cudaError_t launch_select_candidate_blocks(const float* d_scores,
                                           int rows,
                                           int width,
                                           int fixed_compress_vis,
                                           const int* d_compress_vis_per_row,
                                           int topk_blocks,
                                           int block_size,
                                           uint8_t* d_out_mask,
                                           cudaStream_t stream = nullptr);

cudaError_t launch_lightning_indexer_step_f32(const float* d_q,
                                              const float* d_k,
                                              const float* d_proj_w,
                                              const uint8_t* d_cand_mask,
                                              int seq_len,
                                              int compress_total,
                                              int n_heads,
                                              int idx_dim,
                                              int start_pos,
                                              int ratio,
                                              int index_topk,
                                              int kv_offset,
                                              int* d_out_idxs,
                                              int* out_topk,
                                              cudaStream_t stream = nullptr);

cudaError_t launch_sparse_attn_with_sink_f32(const float* d_q,
                                              const float* d_kv,
                                              const float* d_attn_sink,
                                              const int* d_topk_idxs,
                                              int seq_len,
                                              int n_heads,
                                              int head_dim,
                                              int kv_total,
                                              int topk_width,
                                              float softmax_scale,
                                              float* d_out,
                                              cudaStream_t stream = nullptr);

cudaError_t launch_moe_route_sqrtsoftplus_f32(const float* d_logits,
                                              const float* d_bias,
                                              int rows,
                                              int n_experts,
                                              int topk,
                                              bool norm_topk_prob,
                                              float route_scale,
                                              int32_t* d_out_indices,
                                              float* d_out_weights,
                                              cudaStream_t stream = nullptr);

cudaError_t launch_clamp_swiglu_f32(const float* d_gate,
                                    const float* d_up,
                                    int total_elems,
                                    float swiglu_limit,
                                    float* d_out,
                                    cudaStream_t stream = nullptr);

// Executes full DeepSeek-V4.1 block stack (all weights + KV + activations on GPU) across chunk
// or stepwise decode modes, returning final outputs, intermediate state snapshots, CUDA event
// latency, and peak VRAM footprint.
bool run_deepseek_blocks_gpu(const DeepSeekBlockBundleHost& bundle,
                             bool use_stepwise,
                             DeepSeekBlockRunOutput* out,
                             std::string* err,
                             cudaStream_t stream = nullptr);

bool run_deepseek_csa_sublayer_gpu(const DeepSeekV41Config& cfg,
                                   const DeepSeekLayerWeightsHost& lw,
                                   std::span<const float> x_attn_in,
                                   int seq_len,
                                   DeepSeekCsaSublayerOutput* out,
                                   std::string* err,
                                   cudaStream_t stream = nullptr);

// Phase 2 full-model execution primitives (#833).
cudaError_t launch_dequant_ggml_rows_f32(GgmlType type,
                                         const void* d_table_raw,
                                         uint64_t row_bytes,
                                         const int32_t* d_row_slots,
                                         const uint8_t* d_mask,
                                         int cols_per_token,
                                         int num_rows,
                                         int64_t row_elems,
                                         float* d_out,
                                         cudaStream_t stream = nullptr);

cudaError_t launch_repeat_tokens_to_hc_f32(const float* d_tok_emb,
                                           int seq_len,
                                           int hc_mult,
                                           int dim,
                                           float* d_h_stream,
                                           cudaStream_t stream = nullptr);

cudaError_t launch_init_pre_mix_f32(int rows,
                                    int hc_mult,
                                    float* d_pre_mix,
                                    cudaStream_t stream = nullptr);

cudaError_t launch_split_engram_kv_f32(const float* d_kv_all,
                                       int rows,
                                       int hc_mult,
                                       int dim,
                                       float* d_out_k,
                                       float* d_out_v,
                                       cudaStream_t stream = nullptr);

cudaError_t launch_add_f32(const float* d_a,
                           const float* d_b,
                           int total_elems,
                           float* d_out,
                           cudaStream_t stream = nullptr);

cudaError_t launch_mul_f32(const float* d_a,
                           const float* d_b,
                           int total_elems,
                           float* d_out,
                           cudaStream_t stream = nullptr);

cudaError_t launch_scale_f32(float* d_x,
                             int total_elems,
                             float alpha,
                             cudaStream_t stream = nullptr);

cudaError_t launch_gather_rows_f32(const float* d_src,
                                   const int32_t* d_row_ids,
                                   int num_rows,
                                   int cols,
                                   float* d_dst,
                                   cudaStream_t stream = nullptr);

cudaError_t launch_scatter_weighted_add_f32(const float* d_src,
                                            const int32_t* d_dst_rows,
                                            const float* d_weights,
                                            int num_entries,
                                            int cols,
                                            float* d_dst,
                                            cudaStream_t stream = nullptr);

// Assembles chronological history [0..hist_keep) + new `seq_len` rows `d_wkv` into `d_win_seq`
// and builds causal `d_win_idxs [seq_len, win_width]` for arbitrary `start_pos >= 0, seq_len >= 1`.
cudaError_t launch_assemble_window_kv_f32(const float* d_win_cache,
                                          int hist_total,
                                          const float* d_wkv,
                                          int seq_len,
                                          int win,
                                          int head_dim,
                                          int win_width,
                                          float* d_win_seq,
                                          int32_t* d_win_idxs,
                                          cudaStream_t stream = nullptr);

cudaError_t launch_update_window_kv_cache_f32(const float* d_win_seq,
                                              int hist_keep,
                                              int seq_len,
                                              int win,
                                              int head_dim,
                                              float* d_win_cache,
                                              cudaStream_t stream = nullptr);

cudaError_t launch_concat_idx_rows_i32(const int32_t* d_win_idxs,
                                       int win_width,
                                       const int32_t* d_topk_idxs,
                                       int topk_width,
                                       int seq_len,
                                       int32_t* d_combined_idxs,
                                       cudaStream_t stream = nullptr);

// Workspace-backed 256-thread block-parallel candidate selector for 20k+ CSA contexts.
cudaError_t launch_select_candidate_blocks_ws(const float* d_scores,
                                              int rows,
                                              int width,
                                              int fixed_compress_vis,
                                              int start_pos,
                                              int ratio,
                                              int topk_blocks,
                                              int block_size,
                                              float* d_bmax_ws,
                                              uint8_t* d_out_mask,
                                              cudaStream_t stream = nullptr);

// Workspace-backed Lightning Indexer (zero per-step cudaMalloc/cudaFree, O(256-parallel) topk).
// When `d_out_cand_mask != nullptr`, selects `cand_topk_blocks` from raw scores before topk mutates ws.
cudaError_t launch_lightning_indexer_step_ws_f32(const float* d_q,
                                                  const float* d_k,
                                                  const float* d_proj_w,
                                                  const uint8_t* d_cand_mask,
                                                  int seq_len,
                                                  int compress_total,
                                                  int n_heads,
                                                  int idx_dim,
                                                  int start_pos,
                                                  int ratio,
                                                  int index_topk,
                                                  int kv_offset,
                                                  float* d_scores_ws,
                                                  float* d_bmax_ws,
                                                  int cand_topk_blocks,
                                                  int cand_block_size,
                                                  uint8_t* d_out_cand_mask,
                                                  int* d_out_idxs,
                                                  int* out_topk,
                                                  cudaStream_t stream = nullptr);

cudaError_t launch_argmax_f32(const float* d_logits,
                              int n_vocab,
                              int32_t* d_out_idx,
                              cudaStream_t stream = nullptr);

}  // namespace ingine::model::deepseek
