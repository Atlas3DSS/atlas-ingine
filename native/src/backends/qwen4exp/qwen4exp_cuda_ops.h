// CUDA kernels for Qwen3.8-Flash-Next (qwen4exp, #849):
//   - Direct GGML quantized GEMV/GEMM (F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K)
//   - Native Elastic Quant GEMV/GEMM (NVFP4 4.50 b/w, ATLAS3 3.50 b/w, ATLAS2 2.50 b/w)
//   - Hyper-Connections (grouped RMSNorm, low-rank gate collapse, 2*sigmoid combine)
//   - PLE Layer-1 step (signed-sqrt sigmoid gate + dilated causal depthwise conv1d + SiLU)
//   - Gated DeltaNet with sigmoid output gate (causal conv1d+SiLU, L2 norm, exact FP32 delta rule except default
//     BF16 Tensor Core prefill on sm_80+ for m >= 64; see gdn_prefill_sigmoid_f32_cuda / INGINE_QWEN4EXP_GDN_TC=0)
//   - Full Attention + QSA block-4 sparse indexer (partial NeoX RoPE, Q/K RMSNorm, gated GQA)
//   - Top-K Softmax MoE router + SwiGLU expert accumulation + sigmoid-gated shared expert
//
// Strictly portable across SM70 (Volta V100) through SM120a (Blackwell PRO 6000) using FP32 activations
// at operator boundaries for parity against qwen4exp_cpu_ops and llama.cpp (exact FP32 GDN prefill parity
// requires INGINE_QWEN4EXP_GDN_TC=0 on sm_80+).
#pragma once

#include "backends/qwen4exp/qwen4exp_config.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <tuple>

namespace ingine::backends::qwen4exp {

enum class ElasticWeightFormat : std::uint8_t {
  Nvfp4 = 0,   // E2M1 + E4M3 scale/16 + FP32 outer factor
  Atlas3 = 1,  // 8-centroid Lloyd-Max (12B/32) + E4M3 scale/16 + FP32 outer factor
  Atlas2 = 2,  // 4-centroid Lloyd-Max (4B/16) + E4M3 scale/16 + FP32 outer factor
};

// Direct GGML quantized row-major matrix-vector/matrix multiply:
//   y[m, r] = dot(dequant(W[r, :]), x[m, :])
// `w_raw` points to row-major GGML quantized weights of shape [out_features, in_features]
// (row stride = (in_features / block_elems) * block_bytes). Supports type_id: F32(0), F16(1),
// Q4_0(2), Q5_1(7), Q8_0(8), Q4_K(12), Q5_K(13), Q6_K(14), BF16(30).
void ggml_linear_f32_cuda(std::uint32_t type_id, const void* w_raw, const float* x, float* y, int m, int out_features,
                          int in_features, cudaStream_t stream);

// Native Elastic Quant linear multiply (matching tools/quantize_elastic_ingine.py & kernels/moe/dequant.cu):
//   y[m, r] = dot(dequant_elastic(codes[r, :], scales[r, :], factor), x[m, :])
// `factor_ptr` points to 1 FP32 scalar on device (or `factor_scalar` when `factor_ptr == nullptr`).
void elastic_linear_f32_cuda(ElasticWeightFormat fmt, const std::uint8_t* codes, const std::uint8_t* scales_e4m3,
                             const float* factor_ptr, float factor_scalar, const float* x, float* y, int m,
                             int out_features, int in_features, cudaStream_t stream);

// Weight-only FP8 E4M3FN linear multiply (used by dense projections in Elastic Qwen4Exp packs):
void fp8_linear_f32_cuda(const std::uint8_t* w_e4m3, float weight_scale, const float* x, float* y, int m,
                         int out_features, int in_features, cudaStream_t stream);

// 2D block-quantized FP8 E4M3FN linear multiply (HF Qwen4-35B-A3B-FP8 128x128 block scales):
//   y[t, r] = sum_c (decode_e4m3fn(w[r, c]) * scale_inv[(r / block_n) * scale_cols + (c / block_k)]) * x[t, c].
void fp8_block_linear_f32_cuda(const std::uint8_t* w_e4m3, const float* scale_inv, const float* x, float* y, int m,
                               int out_features, int in_features, int block_n, int block_k, cudaStream_t stream);

// Fused pair linear projections sharing input x [m, in_features] with independent outputs/scales (0-ULP vs 2 calls).
void fp8_linear_pair_f32_cuda(const std::uint8_t* w_a, float scale_a, int out_a, const std::uint8_t* w_b, float scale_b,
                              int out_b, const float* x, float* y_a, float* y_b, int m, int in_features,
                              cudaStream_t stream);

void elastic_linear_pair_f32_cuda(ElasticWeightFormat fmt, const std::uint8_t* codes_a, const std::uint8_t* scales_a,
                                  float factor_a, int out_a, const std::uint8_t* codes_b, const std::uint8_t* scales_b,
                                  float factor_b, int out_b, const float* x, float* y_a, float* y_b, int m,
                                  int in_features, cudaStream_t stream);

// BF16 / FP16 conversion & dense weight dequant helpers for TensorCore cuBLASLt prefill:
// (BF16 on sm_80+ Ampere/Ada/Blackwell; FP16 with FP32 accumulation on sm_70 Volta / sm_75 Turing.)
void qwen4exp_f32_to_bf16_cuda(const float* src, __nv_bfloat16* dst, std::size_t n, cudaStream_t stream);
void qwen4exp_bf16_to_f32_cuda(const __nv_bfloat16* src, float* dst, std::size_t n, cudaStream_t stream);
void qwen4exp_dequant_fp8_to_bf16_cuda(const std::uint8_t* w_e4m3, int out_f, int in_f, __nv_bfloat16* out_bf16,
                                       cudaStream_t stream);
void qwen4exp_dequant_elastic_to_bf16_cuda(ElasticWeightFormat fmt, const std::uint8_t* codes,
                                           const std::uint8_t* scales_e4m3, int out_f, int in_f,
                                           __nv_bfloat16* out_bf16, cudaStream_t stream);

void qwen4exp_f32_to_fp16_cuda(const float* src, __half* dst, std::size_t n, cudaStream_t stream);
void qwen4exp_bf16_to_fp16_cuda(const __nv_bfloat16* src, __half* dst, std::size_t n, cudaStream_t stream);
void qwen4exp_dequant_fp8_to_fp16_cuda(const std::uint8_t* w_e4m3, int out_f, int in_f, __half* out_fp16,
                                       cudaStream_t stream);
void qwen4exp_dequant_fp8_block_to_fp16_cuda(const std::uint8_t* w_e4m3, const float* scale_inv, int out_f, int in_f,
                                             int block_n, int block_k, __half* out_fp16, cudaStream_t stream);
void qwen4exp_dequant_fp8_block_to_bf16_cuda(const std::uint8_t* w_e4m3, const float* scale_inv, int out_f, int in_f,
                                             int block_n, int block_k, __nv_bfloat16* out_bf16, cudaStream_t stream);
void qwen4exp_dequant_elastic_to_fp16_cuda(ElasticWeightFormat fmt, const std::uint8_t* codes,
                                           const std::uint8_t* scales_e4m3, int out_f, int in_f,
                                           __half* out_fp16, cudaStream_t stream);

// Reusable per-device cuBLASLt 16-bit (BF16 on sm_80+, FP16 on sm_70/75) -> FP32 TensorCore GEMM runner:
// Computes row-major y [m, out_f] (FP32) = alpha * x_16 [m, in_f] @ w_16 [out_f, in_f]^T.
// Lazily creates handle and workspace on the active CUDA device on first use.
class Qwen4ExpLtGemm {
 public:
  explicit Qwen4ExpLtGemm(std::size_t workspace_bytes = std::size_t(32) << 20);
  ~Qwen4ExpLtGemm();

  Qwen4ExpLtGemm(const Qwen4ExpLtGemm&) = delete;
  Qwen4ExpLtGemm& operator=(const Qwen4ExpLtGemm&) = delete;

  void destroy() noexcept;

  // True on sm_70/sm_75 GPUs (Volta/Turing) where TensorCore cuBLASLt uses FP16 inputs + FP32 accumulation.
  [[nodiscard]] bool prefers_fp16();

  // Returns false only if cuBLASLt reports no supported heuristic for (m, out_f, in_f).
  bool try_run(const __nv_bfloat16* w_bf16, const __nv_bfloat16* x_bf16, float* y_f32, int m, int out_f, int in_f,
               float alpha, cudaStream_t stream);
  bool try_run_fp16(const __half* w_fp16, const __half* x_fp16, float* y_f32, int m, int out_f, int in_f,
                    float alpha, cudaStream_t stream);

 private:
  struct Plan {
    bool supported = false;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr;
    cublasLtMatrixLayout_t b = nullptr;
    cublasLtMatrixLayout_t c = nullptr;
    cublasLtMatmulAlgo_t algo{};
  };

  void ensure_init();
  const Plan& plan(int m, int out_f, int in_f, bool fp16);

  int device_id_ = -1;
  int cc_major_ = 0;
  cublasLtHandle_t handle_ = nullptr;
  void* workspace_ = nullptr;
  std::size_t workspace_bytes_ = std::size_t(32) << 20;
  std::map<std::tuple<int, int, int, int>, Plan> plans_;
};

// Replicate token embedding [H] into wide Hyper-Connections residual [hc, H].
void hc_init_repeat_f32_cuda(const float* emb, float* res_hc, int hc, int hidden, cudaStream_t stream);

// Batched replicate token embeddings [m, H] -> [m, hc, H].
void hc_init_repeat_batched_f32_cuda(const float* emb, float* res_hc, int m, int hc, int hidden, cudaStream_t stream);

// Grouped RMSNorm: normalizes each group of `group_dim` elements independently and multiplies by flat `weight`.
void grouped_rmsnorm_f32_cuda(const float* x, const float* weight, float* out, int groups, int group_dim, float eps,
                              cudaStream_t stream);

// Batched Grouped RMSNorm over `m` tokens of shape [m, groups, group_dim] sharing `weight [groups * group_dim]`.
void grouped_rmsnorm_batched_f32_cuda(const float* x, const float* weight, float* out, int m, int groups, int group_dim,
                                      float eps, cudaStream_t stream);

// Hyper-Connections low-rank activation: lo[i] = silu(lo[i] / hc).
void hc_silu_scale_inplace_f32_cuda(float* lo, int n, int hc, cudaStream_t stream);

// Hyper-Connections gated mean collapse: mixed[i] = (1/hc) * sum_c xn[c, i] * sigmoid(gate[c, i]).
void hc_gate_collapse_f32_cuda(const float* xn, const float* gate, float* mixed, int hc, int hidden,
                               cudaStream_t stream);

// Batched Hyper-Connections gated mean collapse: xn/gate [m, hc, H] -> mixed [m, H].
void hc_gate_collapse_batched_f32_cuda(const float* xn, const float* gate, float* mixed, int m, int hc, int hidden,
                                       cudaStream_t stream);

// Hyper-Connections combine: out[c, i] = residual[c, i] + block_out[i] * (2 * sigmoid(inject[c] / hc)).
void hc_combine_f32_cuda(const float* residual, const float* block_out, const float* inject, float* out, int hc,
                         int hidden, cudaStream_t stream);

// Batched Hyper-Connections combine: residual/out [m, hc, H], block_out [m, H], inject [m, hc].
void hc_combine_batched_f32_cuda(const float* residual, const float* block_out, const float* inject, float* out, int m,
                                 int hc, int hidden, cudaStream_t stream);

// PLE gate + broadcast value:
//   per stream c in [0..hc): s = dot(key[c], query[c]) / sqrt(H),
//   g = sigmoid(sgn(s) * sqrt(max(|s|, 1e-6))), gated[c, i] = value[i] * g.
void ple_gate_value_f32_cuda(const float* key, const float* query, const float* value, float* gated, int hc, int hidden,
                             cudaStream_t stream);

// Batched PLE gate + broadcast value: key/query/gated [m, hc, H], value [m, H].
void ple_gate_value_batched_f32_cuda(const float* key, const float* query, const float* value, float* gated, int m,
                                     int hc, int hidden, cudaStream_t stream);

// PLE dilated causal depthwise conv1d + SiLU + residual update:
//   updates `ple_conv_state [hist, hc_dim]` in place (shift left by 1, store `normed` at tail),
//   computes `hidden_out = hidden_in + gated + silu(conv_out)`.
void ple_conv_residual_step_f32_cuda(const float* hidden_in, const float* gated, const float* normed,
                                     const float* w_conv1d, float* ple_conv_state, float* hidden_out, int hc_dim,
                                     int kern, int dil, cudaStream_t stream);

// Batched PLE dilated causal depthwise conv1d + SiLU + residual update across `m` sequential tokens:
//   hidden_in/gated/normed/hidden_out [m, hc_dim]; advances `ple_conv_state [hist, hc_dim]` by `m` steps.
void ple_conv_residual_prefill_f32_cuda(const float* hidden_in, const float* gated, const float* normed,
                                        const float* w_conv1d, float* ple_conv_state, float* hidden_out, int m,
                                        int hc_dim, int kern, int dil, cudaStream_t stream);

// Zero-copy dil-stream dilated PLE conv1d ring buffer (same [hist, hc_dim] buffer size; zero history shifts).
// `ring_pos` is the cumulative token count prior to this call (0 after reset; advances by `m` per call).
void ple_conv_residual_ring_prefill_f32_cuda(const float* hidden_in, const float* gated, const float* normed,
                                             const float* w_conv1d, float* ple_conv_ring, float* hidden_out, int m,
                                             int hc_dim, int kern, int dil, std::int64_t ring_pos,
                                             cudaStream_t stream);

// Gated DeltaNet single-token step with SIGMOID output gate:
//   1. Causal conv1d + SiLU over `qkv_mixed [conv_dim]` updating `conv_state [conv_kernel, conv_dim]`.
//   2. L2-norm on q/k, exact FP32 delta-rule update of `recurrent_state [num_v_heads, head_dim, head_dim]`,
//      RMSNorm(raw_out, ssm_norm_weight) * sigmoid(z_vdim).
void gdn_step_sigmoid_f32_cuda(const float* qkv_mixed, const float* z_vdim, const float* alpha_vheads,
                               const float* beta_raw_vheads, const float* ssm_conv_weight, const float* ssm_dt_bias,
                               const float* ssm_a_neg, const float* ssm_norm_weight, float rms_eps, int conv_kernel,
                               int num_k_heads, int num_v_heads, int head_dim, float* conv_state,
                               float* recurrent_state, float* conv_tmp, float* out_vdim, cudaStream_t stream,
                               bool repeat_interleave = false);

// Zero-copy coalesced (kern-1)-tap GDN conv1d ring buffer inside the existing [kern, conv_dim] state buffer
// (rows [0..kern-2] hold coalesced taps; row kern-1 holds per-channel device-resident ring_head).
void gdn_conv1d_silu_ring_prefill_f32_cuda(const float* qkv_mixed, const float* ssm_conv_weight, float* conv_state_ring,
                                           float* out_seq, int m, int conv_dim, int conv_kernel, cudaStream_t stream);

// Batched Gated DeltaNet prefill over `m` tokens:
//   qkv_mixed/conv_tmp [m, conv_dim], z_vdim/out_vdim [m, v_dim], alpha/beta_raw [m, num_v_heads].
// On sm_80+ with PTX/binary >= 80, head_dim == 128, num_v_heads == 2 * num_k_heads, and m >= 64, complete 64-token
// chunks use an L2-striped BF16 Tensor Core WY scan (approximate BF16 matmul precision; rel output diff < 3.4e-3 and
// recurrent state max-abs diff < 2.6e-4 measured on synthetic inputs for m in {64, 100, 1088} on sm_89; trailing
// m % 64 tokens use scalar FP32). Falls back to exact FP32 scalar recurrence on any of: HIP builds,
// INGINE_QWEN4EXP_GDN_TC=0, sm_<80 or PTX/binary <80, m < 64, head_dim != 128, num_v_heads != 2*num_k_heads, active
// CUDA graph capture on `stream`, missing CUDA memory pools, insufficient opt-in SMEM, misaligned `conv_tmp`,
// `cudaMallocAsync` OOM, or a failed kernel-attribute or stream-capture-status query. Set INGINE_QWEN4EXP_GDN_TC=0 for
// deterministic exact FP32 recurrence matching `m` single-token steps regardless of chunk boundaries or VRAM headroom.
void gdn_prefill_sigmoid_f32_cuda(const float* qkv_mixed, const float* z_vdim, const float* alpha_vheads,
                                  const float* beta_raw_vheads, const float* ssm_conv_weight, const float* ssm_dt_bias,
                                  const float* ssm_a_neg, const float* ssm_norm_weight, float rms_eps, int m,
                                  int conv_kernel, int num_k_heads, int num_v_heads, int head_dim, float* conv_state,
                                  float* recurrent_state, float* conv_tmp, float* out_vdim, cudaStream_t stream,
                                  bool use_conv_ring = false, bool repeat_interleave = false);

// Monotonic diagnostic counter of L2-striped BF16 Tensor Core GDN prefill dispatches (0 on pre-sm_80 or TC=0).
std::uint64_t gdn_tc_prefill_launch_count_cuda() noexcept;

// True iff the current CUDA device & compiled kernel binary/PTX support the BF16 Tensor Core GDN prefill path.
bool gdn_tc_prefill_supported_cuda() noexcept;

// On-GPU exact QSA top-K block selection (zero host syncs, bit-exact match to CPU stable_sort):
//   All incomplete tail positions [n_blocks * compress_ratio .. pos] are always selected first,
//   followed by the highest-scoring complete blocks (tie-broken by smaller block index).
//   Writes `min(pos + 1, width)` ascending token indices into `selected_positions_out`.
void qsa_select_top_k_positions_cuda(const float* block_scores, int n_blocks, int compress_ratio, int pos, int width,
                                     std::int32_t* selected_positions_out, cudaStream_t stream);

// Policy-aware QSA block selector (pins leading sink_tokens and trailing local_tokens, selects top-K middle blocks
// via 12+10+10-bit radix descent with tie-break by smaller block index, preserves incomplete tail tokens, and
// pads trailing slots up to `pad_width` with -1).
void qsa_select_policy_positions_cuda(const float* block_scores, int n_blocks, int compress_ratio, int pos,
                                      int top_k_budget, int pad_width, int sink_tokens, int local_tokens,
                                      std::int32_t* selected_positions_out, cudaStream_t stream);

// QSA indexer scoring kernel (appends raw k_idx at `pos`, computes block-4 pooled scores on GPU when sparse).
// Writes `n_blocks` block scores to `block_scores_out` (caller selects top blocks + tail, or dense when n_kv <= width).
void qsa_indexer_append_and_score_f32_cuda(const float* q_idx_raw, const float* k_idx_raw, const float* idx_q_norm,
                                           const float* idx_k_norm, float rms_eps, float rope_theta, int rotary_dim,
                                           int idx_heads, int idx_dim, int compress_ratio, int pos,
                                           float* idx_k_cache, float* block_scores_out, cudaStream_t stream);

// BF16 idx_k_cache QSA indexer scoring kernel (stores pre-RoPE k_idx as BF16, pools & scores in FP32).
// Optional `rope_pos >= 0` overrides the RoPE position (default -1 uses physical `pos`).
// Optional `slot_rope_pos_dev` provides per-slot RoPE positions (block `b` rotates by `slot_rope_pos_dev[b * cr]`).
void qsa_indexer_append_and_score_bf16_cuda(const float* q_idx_raw, const float* k_idx_raw, const float* idx_q_norm,
                                            const float* idx_k_norm, float rms_eps, float rope_theta, int rotary_dim,
                                            int idx_heads, int idx_dim, int compress_ratio, int pos,
                                            __nv_bfloat16* idx_k_cache, float* block_scores_out, cudaStream_t stream,
                                            std::int64_t rope_pos = -1,
                                            const std::int64_t* slot_rope_pos_dev = nullptr);

// Compute required scratch floats for the fully batched QSA indexer prefill fast path.
std::size_t qsa_indexer_prefill_work_floats(int m, int max_n_blocks, int idx_heads, int idx_dim) noexcept;

// Batched QSA indexer append + per-token GPU top-K selection (FP32 and BF16 idx_k_cache overloads, zero host syncs).
// For each token `t` in [0..m) where `pos_offset + t + 1 > top_k_budget + compress_ratio - 1`, writes
// `top_k_budget + compress_ratio - 1` ascending selected positions into `selected_positions_out + t * sel_stride`.
// When `qsa_work_scratch` provides at least `qsa_indexer_prefill_work_floats(m, (pos_offset + m) / compress_ratio,
// idx_heads, idx_dim)` floats, runs the 4-launch fully batched GPU path (zero per-token launch loop); otherwise
// falls back to the legacy per-token path using `block_scores_scratch`.
void qsa_indexer_prefill_select_f32_cuda(const float* q_idx_raw, const float* k_idx_raw, const float* idx_q_norm,
                                         const float* idx_k_norm, float rms_eps, float rope_theta, int rotary_dim,
                                         int idx_heads, int idx_dim, int compress_ratio, int top_k_budget, int m,
                                         int pos_offset, float* idx_k_cache, float* block_scores_scratch,
                                         std::int32_t* selected_positions_out, int sel_stride, cudaStream_t stream,
                                         std::int64_t rope_pos_offset = -1, float* qsa_work_scratch = nullptr,
                                         std::size_t qsa_work_floats = 0);

void qsa_indexer_prefill_select_bf16_cuda(const float* q_idx_raw, const float* k_idx_raw, const float* idx_q_norm,
                                          const float* idx_k_norm, float rms_eps, float rope_theta, int rotary_dim,
                                          int idx_heads, int idx_dim, int compress_ratio, int top_k_budget, int m,
                                          int pos_offset, __nv_bfloat16* idx_k_cache, float* block_scores_scratch,
                                          std::int32_t* selected_positions_out, int sel_stride, cudaStream_t stream,
                                          std::int64_t rope_pos_offset = -1,
                                          const std::int64_t* slot_rope_pos_dev = nullptr,
                                          float* qsa_work_scratch = nullptr, std::size_t qsa_work_floats = 0);

// Immediate 4-token pooled QSA indexer: incrementally pools/RMSNorms/RoPEs only newly completed blocks into
// `idx_k_pooled_cache [max_blocks, idx_dim]` (even below sparse_width, allowing q_idx_raw == nullptr below 2K),
// and scores directly against `idx_k_pooled_cache` above sparse_width with 0-ULP parity vs full recompute.
void qsa_indexer_pooled_prefill_select_f32_cuda(const float* q_idx_raw, const float* k_idx_raw, const float* idx_q_norm,
                                                const float* idx_k_norm, float rms_eps, float rope_theta,
                                                int rotary_dim, int idx_heads, int idx_dim, int compress_ratio,
                                                int top_k_budget, int m, int pos_offset, float* idx_k_cache,
                                                float* idx_k_pooled_cache, int* pooled_valid_blocks_inout,
                                                float* block_scores_scratch, std::int32_t* selected_positions_out,
                                                int sel_stride, cudaStream_t stream, std::int64_t rope_pos_offset = -1,
                                                float* qsa_work_scratch = nullptr, std::size_t qsa_work_floats = 0,
                                                bool exact_tail_only = false, int sink_tokens = 0,
                                                int local_tokens = 0);

void qsa_indexer_pooled_prefill_select_bf16_cuda(const float* q_idx_raw, const float* k_idx_raw,
                                                 const float* idx_q_norm, const float* idx_k_norm, float rms_eps,
                                                 float rope_theta, int rotary_dim, int idx_heads, int idx_dim,
                                                 int compress_ratio, int top_k_budget, int m, int pos_offset,
                                                 __nv_bfloat16* idx_k_cache, float* idx_k_pooled_cache,
                                                 int* pooled_valid_blocks_inout, float* block_scores_scratch,
                                                 std::int32_t* selected_positions_out, int sel_stride,
                                                 cudaStream_t stream, std::int64_t rope_pos_offset = -1,
                                                 const std::int64_t* slot_rope_pos_dev = nullptr,
                                                 float* qsa_work_scratch = nullptr, std::size_t qsa_work_floats = 0,
                                                 bool exact_tail_only = false, int sink_tokens = 0,
                                                 int local_tokens = 0);

constexpr int kQsaDecodeSplits = 16;
constexpr int kQsaDecodePartStride = 260;

inline std::size_t qsa_decode_splitk_scratch_floats(int num_heads) noexcept {
  return static_cast<std::size_t>(num_heads > 0 ? num_heads : 1) * static_cast<std::size_t>(kQsaDecodeSplits) *
         static_cast<std::size_t>(kQsaDecodePartStride);
}

inline std::size_t qwen4exp_kv_q4_head_bytes(int head_dim) noexcept {
  return (static_cast<std::size_t>(head_dim) / 32u) * 18u;
}

inline std::size_t qwen4exp_kv_q4_row_bytes(int num_kv_heads, int head_dim) noexcept {
  return static_cast<std::size_t>(num_kv_heads) * qwen4exp_kv_q4_head_bytes(head_dim);
}

// Full gated GQA single-token step restricted to `selected_positions` (`num_selected` ints on device,
// or dense `[0..pos]` when `selected_positions == nullptr`). Appends K/V into FP32 caches.
void full_attn_qsa_step_f32_cuda(const float* q_with_gate, const float* k_raw, const float* v_raw,
                                 const float* q_norm_w, const float* k_norm_w, float rms_eps, float rope_theta,
                                 int num_heads, int num_kv_heads, int head_dim, int rotary_dim, int pos,
                                 const int32_t* selected_positions, int num_selected, float* k_cache, float* v_cache,
                                 float* q_scratch, float* gate_scratch, float* out_attn, cudaStream_t stream);

// Full gated GQA single-token step storing post-norm, post-RoPE K and raw V in BF16 caches (FP32 online softmax).
// Optional `rope_pos >= 0` overrides the RoPE position (default -1 uses physical `pos`).
void full_attn_qsa_step_bf16_cuda(const float* q_with_gate, const float* k_raw, const float* v_raw,
                                  const float* q_norm_w, const float* k_norm_w, float rms_eps, float rope_theta,
                                  int num_heads, int num_kv_heads, int head_dim, int rotary_dim, int pos,
                                  const int32_t* selected_positions, int num_selected, __nv_bfloat16* k_cache,
                                  __nv_bfloat16* v_cache, float* q_scratch, float* gate_scratch, float* out_attn,
                                  cudaStream_t stream, std::int64_t rope_pos = -1);

// Batched Full gated GQA prefill for `m` tokens at physical positions [pos_offset .. pos_offset + m - 1].
// Token `t` attends to `selected_positions_table + t * sel_stride` (`sparse_width` indices) whenever
// `selected_positions_table != nullptr && sparse_width > 0 && (pos_offset + t + 1) > sparse_width`,
// and otherwise attends densely to causal prefix [0 .. pos_offset + t].
void full_attn_qsa_prefill_f32_cuda(const float* q_with_gate, const float* k_raw, const float* v_raw,
                                    const float* q_norm_w, const float* k_norm_w, float rms_eps, float rope_theta,
                                    int num_heads, int num_kv_heads, int head_dim, int rotary_dim, int m,
                                    int pos_offset, const std::int32_t* selected_positions_table, int sel_stride,
                                    int sparse_width, float* k_cache, float* v_cache, float* q_scratch,
                                    float* gate_scratch, float* out_attn, cudaStream_t stream,
                                    std::int64_t rope_pos_offset = -1, float* split_scratch = nullptr,
                                    std::size_t split_scratch_floats = 0);

void full_attn_qsa_prefill_bf16_cuda(const float* q_with_gate, const float* k_raw, const float* v_raw,
                                     const float* q_norm_w, const float* k_norm_w, float rms_eps, float rope_theta,
                                     int num_heads, int num_kv_heads, int head_dim, int rotary_dim, int m,
                                     int pos_offset, const std::int32_t* selected_positions_table, int sel_stride,
                                     int sparse_width, __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, float* q_scratch,
                                     float* gate_scratch, float* out_attn, cudaStream_t stream,
                                     std::int64_t rope_pos_offset = -1, float* q_pre_rope_out = nullptr,
                                     float* split_scratch = nullptr, std::size_t split_scratch_floats = 0);

// 4-bit symmetric Q4_0 K/V cache + sparse top-512 block (2048-tok) gather gated GQA (3.56x smaller KV vs BF16).
void full_attn_qsa_prefill_q4_cuda(const float* q_with_gate, const float* k_raw, const float* v_raw,
                                   const float* q_norm_w, const float* k_norm_w, float rms_eps, float rope_theta,
                                   int num_heads, int num_kv_heads, int head_dim, int rotary_dim, int m, int pos_offset,
                                   const std::int32_t* selected_positions_table, int sel_stride, int sparse_width,
                                   std::uint8_t* k_cache_q4, std::uint8_t* v_cache_q4, float* q_scratch,
                                   float* gate_scratch, float* out_attn, cudaStream_t stream,
                                   std::int64_t rope_pos_offset = -1, float* split_scratch = nullptr,
                                   std::size_t split_scratch_floats = 0);

// Thermal KV / DeepMetal v3 BF16 cache kernels (#880 pre-RoPE unrotate + CompactSlotPos delta-RoPE + gather):
void qwen4exp_unrotate_k_bf16_to_f32_cuda(const __nv_bfloat16* k_cache, const std::int64_t* old_rope_pos_dev,
                                          int slot_begin, int count, int num_kv_heads, int head_dim, int rotary_dim,
                                          float rope_theta, float* k_pre_rope_out, cudaStream_t stream);

void qwen4exp_rerotate_copy_k_bf16_cuda(const __nv_bfloat16* src_k_cache, const int* src_slots_dev,
                                        const std::int64_t* delta_pos_dev, int count, int num_kv_heads, int head_dim,
                                        int rotary_dim, float rope_theta, __nv_bfloat16* dst_k_cache,
                                        cudaStream_t stream);

void qwen4exp_rotate_f32_to_kv_bf16_cuda(const float* k_pre_rope_f32, const float* v_f32,
                                         const std::int64_t* target_rope_pos_dev, int count, int num_kv_heads,
                                         int head_dim, int rotary_dim, float rope_theta, __nv_bfloat16* k_cache_dst,
                                         __nv_bfloat16* v_cache_dst, cudaStream_t stream);

void qwen4exp_gather_rows_bf16_cuda(const __nv_bfloat16* src, const int* src_slots_dev, int count, int row_elems,
                                    __nv_bfloat16* dst, cudaStream_t stream);

// Top-K Softmax router on GPU (single token, `expert_count <= 1024`, `top_k <= 16`).
void route_top_k_softmax_f32_cuda(const float* router_logits, int expert_count, int top_k, float weights_scale,
                                  int32_t* out_experts, float* out_weights, cudaStream_t stream);

// Batched Top-K Softmax router on GPU: router_logits [m, expert_count] -> out_experts/out_weights [m, top_k].
void route_top_k_softmax_batched_f32_cuda(const float* router_logits, int m, int expert_count, int top_k,
                                          float weights_scale, std::int32_t* out_experts, float* out_weights,
                                          cudaStream_t stream);

// Elementwise SwiGLU activation: `out[i] = silu(gate[i]) * up[i]`.
void swiglu_mul_f32_cuda(const float* gate, const float* up, float* out, int n, cudaStream_t stream);

// Weighted residual accumulate: `dst[i] += weight * src[i]`.
void axpy_f32_cuda(float* dst, const float* src, float weight, int n, cudaStream_t stream);

// Sigmoid-gated shared expert accumulate: `dst[i] += sigmoid(dot(gate_w, x)) * sh_out[i]`.
void shared_expert_gate_add_f32_cuda(float* dst, const float* sh_out, const float* gate_w, const float* x, int hidden,
                                     cudaStream_t stream);

// Batched sigmoid-gated shared expert accumulate: dst/sh_out/x [m, hidden], shared gate_w [hidden].
void shared_expert_gate_add_batched_f32_cuda(float* dst, const float* sh_out, const float* gate_w, const float* x,
                                             int m, int hidden, cudaStream_t stream);

// Fused device-indexed Top-K Elastic MoE gate + up + SwiGLU (AllResident zero-sync path):
//   For each k in [0..top_k), e = expert_ids[k], row n in [0..ff_e):
//     act_out[k * ff_e + n] = silu(dot(dequant(gate[e, n, :]), x)) * dot(dequant(up[e, n, :]), x)
void elastic_moe_gate_up_swiglu_topk_f32_cuda(
    ElasticWeightFormat gate_fmt, const std::uint8_t* gate_codes, const std::uint8_t* gate_scales,
    const float* gate_scale2_dev, std::size_t gate_code_stride, std::size_t gate_scale_stride,
    ElasticWeightFormat up_fmt, const std::uint8_t* up_codes, const std::uint8_t* up_scales,
    const float* up_scale2_dev, std::size_t up_code_stride, std::size_t up_scale_stride,
    const std::int32_t* expert_ids, const float* x, float* act_out, int top_k, int expert_count,
    int ff_e, int hidden, cudaStream_t stream);

// Batched fused device-indexed Top-K Elastic MoE gate + up + SwiGLU over `m` tokens:
//   expert_ids [m, top_k], x [m, hidden], act_out [m, top_k, ff_e].
void elastic_moe_gate_up_swiglu_topk_batched_f32_cuda(
    ElasticWeightFormat gate_fmt, const std::uint8_t* gate_codes, const std::uint8_t* gate_scales,
    const float* gate_scale2_dev, std::size_t gate_code_stride, std::size_t gate_scale_stride,
    ElasticWeightFormat up_fmt, const std::uint8_t* up_codes, const std::uint8_t* up_scales,
    const float* up_scale2_dev, std::size_t up_code_stride, std::size_t up_scale_stride,
    const std::int32_t* expert_ids, const float* x, float* act_out, int m, int top_k, int expert_count,
    int ff_e, int hidden, cudaStream_t stream);

// Fused device-indexed Top-K Elastic MoE down + weighted accumulate (AllResident zero-sync path):
//   For each row n in [0..hidden):
//     out[n] = sum_{k=0}^{top_k-1} expert_weights[k] * dot(dequant(down[expert_ids[k], n, :]), act_in[k * ff_e..])
void elastic_moe_down_reduce_topk_f32_cuda(
    ElasticWeightFormat down_fmt, const std::uint8_t* down_codes, const std::uint8_t* down_scales,
    const float* down_scale2_dev, std::size_t down_code_stride, std::size_t down_scale_stride,
    const std::int32_t* expert_ids, const float* expert_weights, const float* act_in, float* out,
    int top_k, int expert_count, int hidden, int ff_e, cudaStream_t stream);

// Batched fused device-indexed Top-K Elastic MoE down + weighted accumulate over `m` tokens:
//   expert_ids/expert_weights [m, top_k], act_in [m, top_k, ff_e], out [m, hidden].
void elastic_moe_down_reduce_topk_batched_f32_cuda(
    ElasticWeightFormat down_fmt, const std::uint8_t* down_codes, const std::uint8_t* down_scales,
    const float* down_scale2_dev, std::size_t down_code_stride, std::size_t down_scale_stride,
    const std::int32_t* expert_ids, const float* expert_weights, const float* act_in, float* out,
    int m, int top_k, int expert_count, int hidden, int ff_e, cudaStream_t stream);

// Zero-sync GPU counting-sort bucketing of `m * top_k` routed expert IDs into per-expert ranges (`expert_count <= 2048`):
//   expert_offsets [expert_count + 1], sorted_tk [m * top_k] holding flat `tk = t * top_k + k`.
void moe_group_tokens_by_expert_cuda(const std::int32_t* expert_ids, int m, int top_k, int expert_count,
                                     std::int32_t* expert_offsets, std::int32_t* sorted_tk, cudaStream_t stream);

// Grouped-expert tiled AllResident Elastic MoE gate + up + SwiGLU (reads each expert weight once per 16 routed tokens):
//   expert_offsets [expert_count + 1], sorted_tk [m * top_k], x [m, hidden], act_out [m * top_k, ff_e].
void elastic_moe_gate_up_swiglu_grouped_f32_cuda(
    ElasticWeightFormat gate_fmt, const std::uint8_t* gate_codes, const std::uint8_t* gate_scales,
    const float* gate_scale2_dev, std::size_t gate_code_stride, std::size_t gate_scale_stride,
    ElasticWeightFormat up_fmt, const std::uint8_t* up_codes, const std::uint8_t* up_scales,
    const float* up_scale2_dev, std::size_t up_code_stride, std::size_t up_scale_stride,
    const std::int32_t* expert_offsets, const std::int32_t* sorted_tk, const float* x, float* act_out,
    int top_k, int expert_count, int ff_e, int hidden, cudaStream_t stream);

// Grouped-expert tiled AllResident Elastic MoE down projection (reads each expert weight once per 16 routed tokens):
//   act_in [m * top_k, ff_e] -> down_out [m * top_k, hidden].
void elastic_moe_down_grouped_f32_cuda(
    ElasticWeightFormat down_fmt, const std::uint8_t* down_codes, const std::uint8_t* down_scales,
    const float* down_scale2_dev, std::size_t down_code_stride, std::size_t down_scale_stride,
    const std::int32_t* expert_offsets, const std::int32_t* sorted_tk, const float* act_in, float* down_out,
    int expert_count, int hidden, int ff_e, cudaStream_t stream);

// TensorCore WMMA BF16-dequant grouped-expert AllResident Elastic MoE gate + up + SwiGLU:
//   Fuses activation gather (F32->BF16), on-the-fly Elastic weight dequant (NVFP4/ATLAS3/ATLAS2 -> SMEM BF16),
//   and 16x16x16 BF16->FP32 TensorCore MMA with zero host syncs and zero global dequant weight buffers.
//   Falls back cleanly to `elastic_moe_gate_up_swiglu_grouped_f32_cuda` when `ff_e % 16 != 0`, `hidden % 32 != 0`,
//   or the active GPU is pre-Ampere (< sm_80).
void elastic_moe_gate_up_swiglu_grouped_tc_f32_cuda(
    ElasticWeightFormat gate_fmt, const std::uint8_t* gate_codes, const std::uint8_t* gate_scales,
    const float* gate_scale2_dev, std::size_t gate_code_stride, std::size_t gate_scale_stride,
    ElasticWeightFormat up_fmt, const std::uint8_t* up_codes, const std::uint8_t* up_scales,
    const float* up_scale2_dev, std::size_t up_code_stride, std::size_t up_scale_stride,
    const std::int32_t* expert_offsets, const std::int32_t* sorted_tk, const float* x, float* act_out,
    int top_k, int expert_count, int ff_e, int hidden, cudaStream_t stream);

// TensorCore WMMA BF16-dequant grouped-expert AllResident Elastic MoE down projection:
//   act_in [m * top_k, ff_e] -> down_out [m * top_k, hidden].
//   Falls back cleanly to `elastic_moe_down_grouped_f32_cuda` when `hidden % 16 != 0`, `ff_e % 32 != 0`,
//   or the active GPU is pre-Ampere (< sm_80).
void elastic_moe_down_grouped_tc_f32_cuda(
    ElasticWeightFormat down_fmt, const std::uint8_t* down_codes, const std::uint8_t* down_scales,
    const float* down_scale2_dev, std::size_t down_code_stride, std::size_t down_scale_stride,
    const std::int32_t* expert_offsets, const std::int32_t* sorted_tk, const float* act_in, float* down_out,
    int expert_count, int hidden, int ff_e, cudaStream_t stream);

// Deterministic exact-order Top-K weighted reduce (preserves 0-ULP k=0..top_k-1 summation order):
//   out[t, n] = sum_{k=0}^{top_k-1} expert_weights[t, k] * down_out[(t * top_k + k) * hidden + n].
void moe_weighted_reduce_topk_f32_cuda(const std::int32_t* expert_ids, const float* expert_weights,
                                       const float* down_out, float* out, int m, int top_k, int expert_count,
                                       int hidden, cudaStream_t stream);

// Native HF Qwen4-35B-A3B 128x128 block-FP8 MoE kernels (AllResident zero-sync Top-K and Grouped paths):
void fp8_block_moe_gate_up_swiglu_topk_batched_f32_cuda(
    const std::uint8_t* gate_w, const float* gate_scales, std::size_t gate_w_stride, std::size_t gate_scale_elems,
    const std::uint8_t* up_w, const float* up_scales, std::size_t up_w_stride, std::size_t up_scale_elems,
    const std::int32_t* expert_ids, const float* x, float* act_out, int m, int top_k, int expert_count, int ff_e,
    int hidden, int block_n, int block_k, cudaStream_t stream);

void fp8_block_moe_down_reduce_topk_batched_f32_cuda(
    const std::uint8_t* down_w, const float* down_scales, std::size_t down_w_stride, std::size_t down_scale_elems,
    const std::int32_t* expert_ids, const float* expert_weights, const float* act_in, float* out, int m, int top_k,
    int expert_count, int hidden, int ff_e, int block_n, int block_k, cudaStream_t stream);

void fp8_block_moe_gate_up_swiglu_grouped_f32_cuda(
    const std::uint8_t* gate_w, const float* gate_scales, std::size_t gate_w_stride, std::size_t gate_scale_elems,
    const std::uint8_t* up_w, const float* up_scales, std::size_t up_w_stride, std::size_t up_scale_elems,
    const std::int32_t* expert_offsets, const std::int32_t* sorted_tk, const float* x, float* act_out, int top_k,
    int expert_count, int ff_e, int hidden, int block_n, int block_k, cudaStream_t stream);

void fp8_block_moe_down_grouped_f32_cuda(
    const std::uint8_t* down_w, const float* down_scales, std::size_t down_w_stride, std::size_t down_scale_elems,
    const std::int32_t* expert_offsets, const std::int32_t* sorted_tk, const float* act_in, float* down_out,
    int expert_count, int hidden, int ff_e, int block_n, int block_k, cudaStream_t stream);

}  // namespace ingine::backends::qwen4exp
