// Native CUDA compute kernels for Muse-Glimmer-1.5-30B (sm_70 Volta through sm_120a Blackwell).
// Supports zero-requantization raw Q4_K / Q4_1 / Q8_0 / Q6_K / fractional_q4 (gs=256) / NVFP4 (gs=16) / BF16 / F16 / F32
// GEMV & batched GEMM, 3:1 Hybrid KV Cache (BF16 / fractional_q4 gs=32 / Q4_1 gs=32), DFlash-2 dynamic conv & non-causal
// attention, LoRA overlays, and optional QAT dynamic per-token INT8 activations.
#pragma once

#include "backends/muse_glimmer/muse_glimmer_config.h"
#include "backends/muse_glimmer/muse_glimmer_weights.h"
#include "core/gpu_compat.h"

#include <cstdint>

namespace ingine::backends::muse_glimmer {

struct DeviceMatrix {
  MatrixEncoding encoding = MatrixEncoding::None;
  ingine::GgmlType ggml_type = ingine::GgmlType::F32;
  int rows = 0;
  int cols = 0;
  int group_size = 0;

  void* d_primary = nullptr;  // raw GGUF blocks / packed u8 / bf16 / f16 / f32 / i8
  void* d_scale = nullptr;    // f16 (fractional_q4/int4_affine/int8_sym) or f8_e4m3 (nvfp4)
  void* d_offset = nullptr;   // f16 (fractional_q4 offset / int4_affine min)
  float global_scale = 1.0f;  // scalar weight_scale_2 for nvfp4

  std::size_t bytes = 0;

  void free_device() noexcept;
  [[nodiscard]] bool valid() const noexcept { return encoding != MatrixEncoding::None && d_primary != nullptr; }
};

// Uploads a host QuantMatrixView to current CUDA device with zero dense expansion.
DeviceMatrix upload_matrix_to_device(const QuantMatrixView& src, cudaStream_t stream);

// Batched quantized matrix-vector / matrix-matrix product: Y[m, r] = sum_c W[r, c] * X[m, c].
// X: [m, w.cols] FP32, Y: [m, w.rows] FP32.
void launch_muse_matmul_f32(const DeviceMatrix& w, const float* d_x, float* d_y, int m, cudaStream_t stream);

// Token embedding gather from quantized/dense token_embd + weightless RMSNorm (eps = 1e-5).
// tokens: [m] int32 on device, out: [m, hidden] FP32 on device.
void launch_muse_embed_rmsnorm(const DeviceMatrix& token_embd, const std::int32_t* d_tokens, float* d_out, int m,
                               float eps, cudaStream_t stream);

// Row-wise RMSNorm: out[r, i] = x[r, i] / sqrt(mean(x^2) + eps) * (w ? w[i] : 1).
void launch_muse_rmsnorm(const float* d_x, const float* d_w, float* d_out, int m, int dim, float eps,
                         cudaStream_t stream);

// Fused post-norm + residual add: residual[r, i] += rms_norm(x[r], w, post_eps)[i].
void launch_muse_post_rmsnorm_add(const float* d_x, const float* d_w, float* d_residual, int m, int dim,
                                  float post_eps, cudaStream_t stream);

// Per-head QK RMSNorm (w_q has qk_scale_factor folded in; w_k is ones) + optional RoPE (skipped if rope_theta <= 0).
// rope_interleaved=true for GGUF backbone (pairs (2i, 2i+1)); false for HF/INGPACK1/DFlash-2 (pairs (i, i+head_dim/2)).
void launch_muse_qk_norm_rope(float* d_q, float* d_k, const float* d_wq, const float* d_wk, int m, int pos0,
                              int n_qh, int n_kvh, int head_dim, float eps, float rope_theta, bool rope_interleaved,
                              cudaStream_t stream);

// Optional dynamic per-token symmetric INT8 activation quant-dequant matching qat_quantization_spec.json.
void launch_muse_int8_act_quant(const float* d_in, float* d_out, int m, int dim, cudaStream_t stream);

// Stores m tokens of K/V [m, kv_dim] into ring (local) or linear (global) KV cache in selected storage_kind:
// storage_kind: 0 = BF16 (uint16_t), 1 = FractionalQ4 gs=32 (20B/32), 2 = Q4_1 gs=32 (20B/32).
void launch_muse_kv_store(const float* d_k, const float* d_v, void* d_k_cache, void* d_v_cache, int m, int pos0,
                          int max_slots, int kv_dim, bool is_global, int storage_kind, cudaStream_t stream);

// Causal GQA SDPA reading directly from BF16 / FractionalQ4 / Q4_1 hybrid KV cache.
// For token t in [0..m-1] at pos = pos0 + t, attends over [max(0, pos - window + 1) .. pos] (or [0..pos] if global).
void launch_muse_sdpa_hybrid(const float* d_q, const void* d_k_cache, const void* d_v_cache, float* d_out, int m,
                             int pos0, int max_slots, int sliding_window, bool is_global, int n_qh, int n_kvh,
                             int head_dim, int storage_kind, cudaStream_t stream);

// Elementwise attention output gate: attn_out[i] *= sigmoid(gate[i]).
void launch_muse_attn_sigmoid_gate(float* d_attn_out, const float* d_gate, int total_elems, cudaStream_t stream);

// Fused SwiGLU: out[i] = silu(gate[i]) * up[i].
void launch_muse_swiglu(const float* d_gate, const float* d_up, float* d_out, int total_elems, cudaStream_t stream);

// Output multiplier + final tanh logit softcapping: y = cap * tanh((x * mult) / cap).
void launch_muse_logit_softcap(float* d_logits, int total_elems, float output_multiplier, float softcap,
                               cudaStream_t stream);

// Exact deterministic argmax over [m, vocab_size] -> d_out_ids [m].
void launch_muse_argmax(const float* d_logits, std::int32_t* d_out_ids, int m, int vocab_size, cudaStream_t stream);

// Exact deterministic top-K (k <= 32) over [m, vocab_size] -> d_out_ids [m, k], d_out_vals [m, k].
void launch_muse_topk(const float* d_logits, std::int32_t* d_out_ids, float* d_out_vals, int m, int vocab_size, int k,
                      cudaStream_t stream);

// DFlash-2 dynamic depthwise block convolution (side 0 = pre-op, side 1 = post-op).
void launch_dflash2_conv(const float* d_hidden, const float* d_dynamic, const float* d_base, float* d_out,
                         int block_size, int hidden_size, int kernel_size, int group_size, int side,
                         cudaStream_t stream);

// DFlash-2 non-causal cache-aware GQA SDPA over [ctx_len cached slots (BF16) + block_size current block tokens (FP32)].
void launch_dflash2_sdpa(const float* d_q, const float* d_k_blk, const float* d_v_blk, const std::uint16_t* d_k_ctx,
                         const std::uint16_t* d_v_ctx, float* d_out, int block_size, int ctx_count, int ctx_start_slot,
                         int ctx_max_slots, int n_qh, int n_kvh, int head_dim, cudaStream_t stream);

// Hot-loadable LoRA additive delta: Y[m, out_dim] += scale * (X[m, in_dim] @ A^T) @ B^T.
void launch_muse_lora_add(const float* d_x, const float* d_a, const float* d_b, float* d_scratch_r, float* d_y, int m,
                          int in_dim, int rank, int out_dim, float scale, cudaStream_t stream);

}  // namespace ingine::backends::muse_glimmer
