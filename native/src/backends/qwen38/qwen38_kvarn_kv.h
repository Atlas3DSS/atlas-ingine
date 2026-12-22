// SPDX-License-Identifier: Apache-2.0
// Phase 1 Alpha Stage a8: Live GPU KVarN (2026) Per-Channel Variance-Norm 3-Bit Full-Attention KV
// + Attn-Sink(8) + Recent(64) for Qwen3.5 / Qwen3.8 3:1 Hybrid backends.
//
// Packed 3-bit bitstream layout (EXACT 3.000 bits/element, zero wasted padding):
//   - Requires head_dim > 0 && (head_dim % 32) == 0 (e.g. head_dim=256 -> 24 uint32_t words = 96 B/head).
//   - Each element d in [0, head_dim) stores unsigned 3-bit code u = q + 3 in [0..6] (signed q in [-3..+3])
//     at little-endian bit position 3*d inside words[0 .. words_per_head - 1].
//   - Per-(token, kv_head) FP16 scale: tok_scale[t * num_kv_heads + kvh].
//   - Per-(kv_head, channel) FP16 stats: ch_mean[kvh * head_dim + d], ch_std[kvh * head_dim + d].
//   - Dequant formula: x_hat[d] = (float(q) * float(tok_scale)) * float(ch_std[d]) + float(ch_mean[d]).
//
// Zero network/API calls, zero pickle, CUDA-Graph-capture-safe batched decode.
#pragma once

#include "backends/qwen38/qwen38_cuda_ops.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ingine::backends::qwen38 {

inline constexpr int qwen38_kvarn_words_per_head(int head_dim) noexcept {
  return (head_dim / 32) * 3;
}

inline constexpr std::size_t qwen38_kvarn_packed_bytes_per_token(int num_kv_heads, int head_dim) noexcept {
  // Both K and V packed 3-bit payloads + FP16 per-(token, head) scales.
  const std::size_t words_per_tok =
      static_cast<std::size_t>(num_kv_heads) * static_cast<std::size_t>(qwen38_kvarn_words_per_head(head_dim));
  const std::size_t payload_kv = 2u * words_per_tok * sizeof(std::uint32_t);
  const std::size_t scales_kv = 2u * static_cast<std::size_t>(num_kv_heads) * sizeof(__half);
  return payload_kv + scales_kv;
}

inline constexpr std::size_t qwen38_kvarn_ch_stats_bytes_per_layer(int num_kv_heads, int head_dim) noexcept {
  // K mean, K std, V mean, V std in FP16.
  return 4u * static_cast<std::size_t>(num_kv_heads) * static_cast<std::size_t>(head_dim) * sizeof(__half);
}

// Device-accessible view of one full-attention layer's packed 3-bit KVarN buffers for one session slot.
// When mid_end <= mid_start, decode kernels read 100% BF16 KV with zero packed-buffer reads.
struct Qwen38KVarNLayerView {
  const std::uint32_t* k_packed = nullptr;  // [max_ctx, num_kv_heads * words_per_head]
  const std::uint32_t* v_packed = nullptr;  // [max_ctx, num_kv_heads * words_per_head]
  const __half* k_tok_scale = nullptr;      // [max_ctx, num_kv_heads]
  const __half* v_tok_scale = nullptr;      // [max_ctx, num_kv_heads]
  const __half* k_ch_mean = nullptr;        // [num_kv_heads * head_dim]
  const __half* k_ch_std = nullptr;         // [num_kv_heads * head_dim]
  const __half* v_ch_mean = nullptr;        // [num_kv_heads * head_dim]
  const __half* v_ch_std = nullptr;         // [num_kv_heads * head_dim]
  int mid_start = 0;                        // Attn-Sink prefix tokens kept exact BF16 [0..mid_start)
  int mid_end = 0;                          // Packed 3-bit KVarN middle range [mid_start..mid_end)
};

// Computes FP64-accumulated per-channel (mean, std=sqrt(var + var_eps)) over BF16 [mid_start, mid_end)
// and writes FP16 ch_mean / ch_std of length num_kv_heads * head_dim.
void qwen38_cuda_kvarn_compute_stats_bf16(const __nv_bfloat16* kv_bf16, int mid_start, int mid_end,
                                          int num_kv_heads, int head_dim, float var_eps,
                                          __half* ch_mean_out, __half* ch_std_out,
                                          cudaStream_t stream = nullptr);

// Quantizes and packs BF16 tokens [pack_start, pack_end) using (ch_mean, ch_std) into exact 3-bit
// packed words and FP16 per-(token, kv_head) scales at the corresponding token row indices [pack_start, pack_end).
void qwen38_cuda_kvarn_pack_bf16_to_3bit(const __nv_bfloat16* kv_bf16, const __half* ch_mean, const __half* ch_std,
                                         int pack_start, int pack_end, int num_kv_heads, int head_dim,
                                         std::uint32_t* packed_out, __half* tok_scale_out,
                                         cudaStream_t stream = nullptr);

// Unpacks 3-bit KVarN tokens [unpack_start, unpack_end) back to BF16 (for unit parity and safe truncate restore).
void qwen38_cuda_kvarn_unpack_3bit_to_bf16(const std::uint32_t* packed_in, const __half* tok_scale_in,
                                           const __half* ch_mean, const __half* ch_std,
                                           int unpack_start, int unpack_end, int num_kv_heads, int head_dim,
                                           __nv_bfloat16* kv_bf16_out, cudaStream_t stream = nullptr);

// Audit/cleanup helper: fills BF16 [start_tok, end_tok) with quiet NaN (0x7fc0 when fill_nan=true)
// or zero (0x0000 when fill_nan=false). NaN-poisoning BF16 middle KV proves decode reads 100% real 3-bit KVarN.
void qwen38_cuda_kvarn_fill_bf16_range(__nv_bfloat16* kv_bf16, int start_tok, int end_tok,
                                       int num_kv_heads, int head_dim, bool fill_nan,
                                       cudaStream_t stream = nullptr);

// Single-session full-attention gated forward for M >= 1 (M=1 decode, M=2..13 Telescoping verify, multi-turn)
// reading BF16 sink [0..mid_start), real packed 3-bit KVarN middle [mid_start..mid_end), and BF16 recent [mid_end..kv_len).
// Uses exact canonical block-64 reduction + ascending combine -> 0-ULP batch invariance across M=1 and M=2..13.
void qwen38_cuda_full_attn_gated_f32_kvarn3(
    const float* q_with_gate, float* k_raw_inout, const float* v_in,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    float rms_eps, float rope_theta, int seq_len, int pos_offset,
    int num_heads, int num_kv_heads, int head_dim, int rotary_dim,
    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, int max_cache_len,
    const Qwen38KVarNLayerView& kvarn,
    float* q_scratch, float* gate_scratch, float* out_attn,
    cudaStream_t stream = nullptr, float* split_scratch = nullptr,
    std::size_t split_scratch_floats = 0, std::int64_t rope_pos_offset = -1);

// Batched single-token full-attention decode across B active slots (100% CUDA-Graph-capture-safe).
// Reads BF16 sink/recent from k_cache_ptrs_dev/v_cache_ptrs_dev and real packed 3-bit middle KV from kvarn_views_dev.
void qwen38_cuda_full_attn_decode_batch_f32_kvarn3(
    const float* q_with_gate_batch, const float* k_raw_batch, const float* v_in_batch,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w, float rms_eps, float rope_theta, int batch,
    const int* phys_pos_dev, const std::int64_t* rope_pos_dev, int num_heads, int num_kv_heads, int head_dim,
    int rotary_dim, __nv_bfloat16* const* k_cache_ptrs_dev, __nv_bfloat16* const* v_cache_ptrs_dev,
    const Qwen38KVarNLayerView* kvarn_views_dev,
    float* q_scratch, float* gate_scratch, float* split_scratch, std::size_t split_scratch_floats,
    float* out_attn_batch, bool use_fast_attn = true, cudaStream_t stream = nullptr);

}  // namespace ingine::backends::qwen38
