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

}  // namespace ingine::model::deepseek
