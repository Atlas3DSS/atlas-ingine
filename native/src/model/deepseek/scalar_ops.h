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

// IEEE-754 BF16 helpers (round-to-nearest-even and monotone ordinal ULP distance).
uint16_t f32_to_bf16_rne(float x);
float bf16_to_f32(uint16_t b);
uint32_t bf16_ulp_distance(uint16_t a, uint16_t b);

// Exact GGML block decoders for Q8_0 (34 B) and MXFP4 (17 B) -> 32 floats.
void dequant_q8_0_block(const uint8_t* block34, float out32[32]);
void dequant_mxfp4_block(const uint8_t* block17, float out32[32]);

// Additional GGML block decoders required across mrfakename / Mix-256G / acrogenesis (#833).
void dequant_iq4_nl_block(const uint8_t* block18, float out32[32]);
void dequant_q5_k_block(const uint8_t* block176, float out256[256]);
void dequant_q6_k_block(const uint8_t* block210, float out256[256]);
void dequant_iq2_xxs_block(const uint8_t* block66, float out256[256]);
void dequant_iq2_s_block(const uint8_t* block82, float out256[256]);
void dequant_iq3_xxs_block(const uint8_t* block98, float out256[256]);
void dequant_iq3_s_block(const uint8_t* block110, float out256[256]);

// Exact HF Safetensors FP8 E4M3FN / UE8M0 / FP4 E2M1 / NVFP4 (group=16) helpers (#2106).
float decode_fp8_e4m3fn(uint8_t b);
uint8_t encode_fp8_e4m3fn(float x);
float decode_fp4_e2m1(uint8_t nib);
float e8m0_to_fp32_host(uint8_t x);

// Packs one HF MXFP4 row (consecutive nibbles in `hf_qs[n_elems/2]`, E8M0 in `hf_scales[n_elems/32]`)
// into GGML MXFP4 split-half blocks (`17 * (n_elems / 32)` bytes).
bool pack_hf_mxfp4_row_to_ggml(const uint8_t* hf_qs,
                               const uint8_t* hf_scales,
                               int64_t n_elems,
                               uint8_t* dst_ggml_row);

// Packs one HF FP8 E4M3FN row (`n_elems` bytes) + E8M0 scales (`n_elems / 32` bytes)
// into GgmlType::HF_FP8_E4M3_UE8M0 (`33 * (n_elems / 32)` bytes).
bool pack_hf_fp8_row_to_ggml(const uint8_t* hf_fp8_row,
                             const uint8_t* hf_e8m0_scales,
                             int64_t n_elems,
                             uint8_t* dst_row);

// Packs one HF NVFP4 row (consecutive nibbles `hf_qs[n_elems/2]`, E4M3FN scales `hf_e4m3_scales[n_elems/16]`,
// tensor F32 `weight_scale_2`) into GgmlType::HF_NVFP4_G16 (`4 + 9 * (n_elems / 16)` bytes).
bool pack_hf_nvfp4_g16_row_to_ggml(const uint8_t* hf_qs,
                                   const uint8_t* hf_e4m3_scales,
                                   float weight_scale_2,
                                   int64_t n_elems,
                                   uint8_t* dst_row);

void dequant_hf_fp8_e4m3_ue8m0_block(const uint8_t* block33, float out32[32]);
bool dequant_hf_nvfp4_g16_row(const uint8_t* raw_row, int64_t n_elems, float* out);

// Decodes `n_elems` elements of a single contiguous GGML row (`ggml_type` matches GgmlType).
// Returns false on unsupported type or non-divisible block size or negative element count.
bool dequant_ggml_row(uint32_t ggml_type,
                      const uint8_t* raw_row,
                      int64_t n_elems,
                      float* out);

// Applies LLAMA_ROPE_TYPE_NORM (adjacent pairs) to the trailing `rope_dim` elements
// of `[seq_len, n_heads, head_dim]`; `x` and `out` may alias. Step `t` indexes position
// `pos_offset + t * pos_stride` in `[..., rope_dim / 2]` cos/sin tables.
void apply_rope_norm_ref(const float* x,
                         const float* cos_tbl,
                         const float* sin_tbl,
                         int seq_len,
                         int n_heads,
                         int head_dim,
                         int rope_dim,
                         int pos_offset,
                         int pos_stride,
                         bool inverse,
                         float* out);

// Matches inference/model.py:429-486 (Compressor.forward + rmsnorm_eps=1e-20).
// `x_kv`: [seq_len, head_dim], `x_score`: [seq_len, head_dim], `norm_weight`: [head_dim].
// `partial_kv` & `partial_score`: [ratio, head_dim] buffers preserved across decode steps.
void csa_compress_pool_ref(const float* x_kv,
                           const float* x_score,
                           const float* norm_weight,
                           int seq_len,
                           int head_dim,
                           int ratio,
                           int start_pos,
                           double eps,
                           float* partial_kv,
                           float* partial_score,
                           float* out_latents,
                           int* out_groups);

// Matches inference/model.py:488-581 (Indexer scores, causal visibility, top-k sort).
// `q`: [seq_len, n_heads, idx_dim], `k`: [compress_total, idx_dim], `proj_weights`: [seq_len, n_heads].
// Optional `candidate_mask`: `[seq_len * compress_total]` (nullptr = all candidate-eligible).
// Writes `out_idxs`: `[seq_len * min(index_topk, compress_total)]` with `-1` where masked/unreachable.
void lightning_indexer_step_ref(const float* q,
                                const float* k,
                                const float* proj_weights,
                                const uint8_t* candidate_mask,
                                int seq_len,
                                int compress_total,
                                int n_heads,
                                int idx_dim,
                                int start_pos,
                                int ratio,
                                int index_topk,
                                int kv_offset,
                                int* out_idxs,
                                int* out_topk,
                                float* out_scores = nullptr);

// Matches inference/kernel.py:311-389 (shared-KV sparse attention + learnable attn_sink).
void sparse_attn_with_sink_ref(const float* q,
                               const float* kv,
                               const float* attn_sink,
                               const int* topk_idxs,
                               int seq_len,
                               int n_heads,
                               int head_dim,
                               int kv_total,
                               int topk_width,
                               float softmax_scale,
                               float* out);

}  // namespace ingine::model::deepseek
