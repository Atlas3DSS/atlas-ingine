#pragma once

#include <cstdint>
#include <vector>

namespace ingine::model::deepseek {

// Pure-CPU scalar reference operations for DeepSeek-V4.1 Phase 0 verification
// and Phase 1+ GPU kernel equivalence oracles. Zero CUDA dependencies.

void rmsnorm_ref(const float* x, const float* weight, int n, double eps, float* out);

// Matches inference/kernel.py:426-460 & llama.cpp-dsv41/deepseek4.cpp:313-406.
// mixes: [mix_hc], hc_scale: [3], hc_base: [mix_hc], mix_hc = (2 + hc_mult) * hc_mult.
void hc_split_sinkhorn_ref(const float* mixes,
                           const float* hc_scale,
                           const float* hc_base,
                           int hc_mult,
                           int sinkhorn_iters,
                           float hc_eps,
                           float* out_pre,
                           float* out_post,
                           float* out_comb);

// x: [hc_mult, dim], pre: [hc_mult] -> out: [dim].
void hc_pre_ref(const float* x, const float* pre, int hc_mult, int dim, float* out);

// x: [dim], residual: [hc_mult, dim], post: [hc_mult], comb: [hc_mult, hc_mult] -> out: [hc_mult, dim].
void hc_post_ref(const float* x,
                 const float* residual,
                 const float* post,
                 const float* comb,
                 int hc_mult,
                 int dim,
                 float* out);

// Matches inference/model.py:350-366 (no Conv1D).
// x: [n_tokens, hc_mult, dim], key: [n_tokens, hc_mult, dim], value: [n_tokens, dim],
// weight_qk: [hc_mult, dim] (or nullptr for all-1s), token_mask: [n_tokens] (or nullptr for all-valid).
void engram_gate_ref(const float* x,
                     const float* key,
                     const float* value,
                     const float* weight_qk,
                     const uint8_t* token_mask,
                     int n_tokens,
                     int hc_mult,
                     int dim,
                     double rms_eps,
                     float clamp_value,
                     float* out,
                     float* out_gates = nullptr);

// Matches inference/model.py:811-829 (sqrtsoftplus gating + unbiased weight norm).
void moe_route_sqrtsoftplus_ref(const float* logits,
                                const float* bias,
                                int n_experts,
                                int topk,
                                bool norm_topk_prob,
                                float route_scale,
                                int32_t* out_indices,
                                float* out_weights);

// Matches inference/model.py:847-850: up clamped both [-limit, +limit], gate upper-clamped max=+limit only.
void clamp_swiglu_ref(const float* gate,
                      const float* up,
                      int n,
                      float swiglu_limit,
                      float* out);

// Matches inference/model.py:584-612 + llama.cpp-pr30817 finite +1e30f newest-block pin.
void select_candidate_blocks_ref(const float* logits,
                                 int n_pos,
                                 int compress_len,
                                 int topk_blocks,
                                 int block_size,
                                 std::vector<uint8_t>* out_keep);

// Matches inference/model.py:369-390. Writes [seq_len, head_dim / 2] cos & sin tables.
void yarn_rope_freqs_ref(int head_dim,
                         int seq_len,
                         int orig_seq_len,
                         float base,
                         float factor,
                         float beta_fast,
                         float beta_slow,
                         std::vector<float>* out_cos,
                         std::vector<float>* out_sin);

// Exact GGML block decoders for Q8_0 (34 B) and MXFP4 (17 B) -> 32 floats.
void dequant_q8_0_block(const uint8_t* block34, float out32[32]);
void dequant_mxfp4_block(const uint8_t* block17, float out32[32]);

}  // namespace ingine::model::deepseek
