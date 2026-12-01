// Native FP32 CUDA kernels for GLM-5.3-Flash (mHC, stateful KDA, absorbed NoPE-MLA + k-pool DSA, clamped SwiGLU, noaux_tc MoE).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace ingine::glm5 {

void glm5_cuda_embed_hc_init(const float* emb, const std::int32_t* tokens_dev, float* R_out, int T, int hc, int H,
                             cudaStream_t stream);

void glm5_cuda_rmsnorm(const float* x, const float* w_opt, float* y, int dim, int n_rows, float eps,
                       cudaStream_t stream);

void glm5_cuda_layernorm(const float* x, const float* w_opt, const float* b_opt, float* y, int dim, int n_rows,
                         float eps, cudaStream_t stream);

void glm5_cuda_linear_f32(const float* w_out_in, const float* x_t_in, float* y_t_out, int T, int out_dim, int in_dim,
                          cudaStream_t stream);

void glm5_cuda_hc_pre_params(const float* mixes, const float* scale, const float* base, float* pre, float* post,
                             float* comb, int T, int hc, int sinkhorn_iters, float hc_eps, cudaStream_t stream);

void glm5_cuda_hc_mix_input(const float* R, const float* pre, float* mixed, int T, int hc, int H, cudaStream_t stream);

void glm5_cuda_hc_post(const float* block_out, const float* residual, const float* post, const float* comb,
                       float* R_out, int T, int hc, int H, cudaStream_t stream);

void glm5_cuda_hc_head_mean(const float* R, float* head_out, int T, int hc, int H, cudaStream_t stream);

void glm5_cuda_conv1d_silu_stateful(const float* x_proj, const float* conv_w, float* conv_state, float* out, int T,
                                    int d_inner, int d_conv, cudaStream_t stream);

void glm5_cuda_kda_g1(const float* g1_raw, const float* dt_bias, const float* ssm_a, float* g1_out, int T, int nh,
                      int dk, float gate_lower_bound, cudaStream_t stream);

void glm5_cuda_sigmoid_inplace(float* x, int n, cudaStream_t stream);

void glm5_cuda_l2norm_rows_inplace(float* x, int dim, int n_rows, float eps, cudaStream_t stream);

void glm5_cuda_kda_scan_stateful(const float* q, const float* k, const float* v, const float* g1, const float* beta,
                                 float* S_state, float* o_out, int T, int nh, int dk, cudaStream_t stream);

void glm5_cuda_mul_sigmoid_inplace(float* x, const float* g, int n, cudaStream_t stream);

void glm5_cuda_mla_absorb_q(const float* wk_b, const float* q, float* q_abs, int T, int nh, int kv_lora, int mla_k,
                            cudaStream_t stream);

void glm5_cuda_dsa_append_cache(const float* kv_cmpr, const float* ik, const float* ig, float* c_kv_cache,
                                float* ik_cache, float* ig_cache, int pos0, int T, int kv_lora, int idx_d,
                                cudaStream_t stream);

void glm5_cuda_dsa_pool_keys(const float* ik_cache, const float* ig_cache, const float* ape, float* pooled_k_cache,
                             int first_pool, int n_new_pools, int kpool, int idx_d, cudaStream_t stream);

void glm5_cuda_dsa_score_pools(const float* iq, const float* pooled_k_cache, const float* weights, float* scores, int T,
                               int total_pools, int idx_h, int idx_d, cudaStream_t stream);

void glm5_cuda_dsa_scale_weights(float* weights, int n, float scale, cudaStream_t stream);

void glm5_cuda_dsa_select_cells(const float* scores_opt, std::uint8_t* pool_used_scratch_opt,
                                std::int32_t* cell_counts, std::int32_t* cell_indices, int pos0, int T,
                                int total_pools, int kpool, int idx_top_k, bool select_tail, int max_cells,
                                cudaStream_t stream);

void glm5_cuda_mla_sparse_attn(const float* q_abs, const float* c_kv_cache, const float* wv_b,
                               const std::int32_t* cell_counts, const std::int32_t* cell_indices,
                               float* attn_logits_scratch, float* kqv_out, int T, int nh, int kv_lora, int mla_k,
                               int mla_v, int max_cells, cudaStream_t stream);

void glm5_cuda_swiglu_clamp(const float* gate, const float* up, float* out, int n, float limit, cudaStream_t stream);

void glm5_cuda_moe_route(const float* logits, const float* bias, float* probs, float* biased, std::int32_t* topk_ids,
                         float* topk_weights, int T, int ne, int k_used, bool expert_weights_norm,
                         float expert_weights_scale, cudaStream_t stream);

void glm5_cuda_moe_gate_up_swiglu(const float* x, const std::int32_t* topk_ids, const float* gate_exps,
                                  const float* up_exps, float* expert_hidden, int T, int H, int k_used, int ff_exp,
                                  float limit, cudaStream_t stream);

void glm5_cuda_moe_down_accum(const float* expert_hidden, const std::int32_t* topk_ids, const float* topk_weights,
                              const float* down_exps, float* moe_out, int T, int H, int k_used, int ff_exp,
                              cudaStream_t stream);

void glm5_cuda_add_inplace(float* a, const float* b, int n, cudaStream_t stream);

}  // namespace ingine::glm5
