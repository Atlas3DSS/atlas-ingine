#pragma once

#include "backends/qwen38/qwen38_block_cpu.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>

namespace ingine::backends::qwen38 {

// Gate 1 CUDA unit kernels (internal accumulation strictly FP32; F32 and BF16 boundary overloads).

void qwen38_cuda_f32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t n, cudaStream_t stream = nullptr);
void qwen38_cuda_bf16_to_f32(const __nv_bfloat16* src, float* dst, std::size_t n, cudaStream_t stream = nullptr);
void qwen38_cuda_fp8_to_bf16(const std::uint8_t* src_e4m3, __nv_bfloat16* dst_bf16, std::size_t n,
                             cudaStream_t stream = nullptr);
void qwen38_cuda_gather_rows_u8(const std::uint8_t* src, const int* row_indices, int num_rows, int hidden_size,
                                std::uint8_t* dst, cudaStream_t stream = nullptr);

void qwen38_cuda_nvfp4_linear_f32(const float* x, const std::uint8_t* w_packed, const std::uint8_t* block_scales_e4m3,
                                  float weight_scale_2, int m, int out_features, int in_features, float* out,
                                  cudaStream_t stream = nullptr);
void qwen38_cuda_nvfp4_linear_bf16(const __nv_bfloat16* x, const std::uint8_t* w_packed,
                                   const std::uint8_t* block_scales_e4m3, float weight_scale_2, int m, int out_features,
                                   int in_features, __nv_bfloat16* out, cudaStream_t stream = nullptr);

void qwen38_cuda_fp8_linear_f32(const float* x, const std::uint8_t* w_e4m3, float weight_scale, float input_scale,
                                int m, int out_features, int in_features, float* out, cudaStream_t stream = nullptr);
void qwen38_cuda_fp8_linear_bf16(const __nv_bfloat16* x, const std::uint8_t* w_e4m3, float weight_scale,
                                 float input_scale, int m, int out_features, int in_features, __nv_bfloat16* out,
                                 cudaStream_t stream = nullptr);

void qwen38_cuda_bf16_linear_f32(const float* x, const __nv_bfloat16* w_bf16, int m, int out_features, int in_features,
                                 float* out, cudaStream_t stream = nullptr);
void qwen38_cuda_bf16_linear_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w_bf16, int m, int out_features,
                                  int in_features, __nv_bfloat16* out, cudaStream_t stream = nullptr);

void qwen38_cuda_rmsnorm_zero_centered_f32(const float* x, const __nv_bfloat16* weight_bf16, float eps, int m, int dim,
                                           float* out, cudaStream_t stream = nullptr);
void qwen38_cuda_add_residual_rmsnorm_zero_centered_f32(float* hidden, const float* residual,
                                                        const __nv_bfloat16* weight_bf16, float eps, int m, int dim,
                                                        float* out, cudaStream_t stream = nullptr);
void qwen38_cuda_rmsnorm_zero_centered_bf16(const __nv_bfloat16* x, const __nv_bfloat16* weight_bf16, float eps, int m,
                                            int dim, __nv_bfloat16* out, cudaStream_t stream = nullptr);

void qwen38_cuda_rmsnorm_gated_silu_f32(const float* x, const float* gate_z, const float* weight, float eps, int m,
                                        int dim, float* out, cudaStream_t stream = nullptr);
void qwen38_cuda_rmsnorm_gated_silu_bf16(const __nv_bfloat16* x, const __nv_bfloat16* gate_z, const float* weight,
                                         float eps, int m, int dim, __nv_bfloat16* out, cudaStream_t stream = nullptr);

void qwen38_cuda_partial_rope_neox_f32(float* qk, int m, int num_heads, int head_dim, int rotary_dim, int pos_offset,
                                       float rope_theta, cudaStream_t stream = nullptr);
void qwen38_cuda_partial_rope_neox_bf16(__nv_bfloat16* qk, int m, int num_heads, int head_dim, int rotary_dim,
                                        int pos_offset, float rope_theta, cudaStream_t stream = nullptr);

void qwen38_cuda_causal_conv1d_silu_step_f32(const float* x_in, const float* conv_weight, int conv_dim, int kernel_size,
                                             float* conv_state, float* out, cudaStream_t stream = nullptr);
void qwen38_cuda_causal_conv1d_silu_step_bf16(const __nv_bfloat16* x_in, const float* conv_weight, int conv_dim,
                                              int kernel_size, float* conv_state, __nv_bfloat16* out,
                                              cudaStream_t stream = nullptr);
void qwen38_cuda_causal_conv1d_silu_prefill_f32(const float* x_seq, const float* conv_weight, int seq_len, int conv_dim,
                                                int kernel_size, float* conv_state, float* out_seq,
                                                cudaStream_t stream = nullptr);
void qwen38_cuda_causal_conv1d_silu_prefill_bf16(const __nv_bfloat16* x_seq, const float* conv_weight, int seq_len,
                                                 int conv_dim, int kernel_size, float* conv_state,
                                                 __nv_bfloat16* out_seq, cudaStream_t stream = nullptr);

void qwen38_cuda_gdn_recurrent_step_f32(const float* q_kheads, const float* k_kheads, const float* v_vheads,
                                        const float* z_vheads, const float* a_vheads, const float* b_vheads,
                                        const float* a_log, const float* dt_bias, const float* norm_weight,
                                        float rms_eps, int num_k_heads, int num_v_heads, int k_dim, int v_dim,
                                        float* recurrent_state, float* qk_norm_scratch, float* out_vdim,
                                        cudaStream_t stream = nullptr);
void qwen38_cuda_gdn_recurrent_step_bf16(const __nv_bfloat16* q_kheads, const __nv_bfloat16* k_kheads,
                                         const __nv_bfloat16* v_vheads, const __nv_bfloat16* z_vheads,
                                         const __nv_bfloat16* a_vheads, const __nv_bfloat16* b_vheads,
                                         const float* a_log, const float* dt_bias, const float* norm_weight,
                                         float rms_eps, int num_k_heads, int num_v_heads, int k_dim, int v_dim,
                                         float* recurrent_state, float* qk_norm_scratch, __nv_bfloat16* out_vdim,
                                         cudaStream_t stream = nullptr);

// Required scratch floats for qwen38_cuda_gdn_chunk_prefill*:
//   qn [seq_len * num_k_heads * k_dim] + kn [seq_len * num_k_heads * k_dim] +
//   w_mat [num_v_heads * chunk_size * k_dim] + v_new [num_v_heads * chunk_size * v_dim].
std::size_t qwen38_cuda_gdn_chunk_scratch_floats(int seq_len, int chunk_size, int num_k_heads, int num_v_heads,
                                                 int k_dim, int v_dim) noexcept;

void qwen38_cuda_gdn_chunk_prefill_f32(const float* q_seq, const float* k_seq, const float* v_seq, const float* z_seq,
                                       const float* a_seq, const float* b_seq, const float* a_log, const float* dt_bias,
                                       const float* norm_weight, float rms_eps, int seq_len, int chunk_size,
                                       int num_k_heads, int num_v_heads, int k_dim, int v_dim, float* recurrent_state,
                                       float* scratch, float* out_seq, cudaStream_t stream = nullptr);
void qwen38_cuda_gdn_chunk_prefill_bf16(const __nv_bfloat16* q_seq, const __nv_bfloat16* k_seq,
                                        const __nv_bfloat16* v_seq, const __nv_bfloat16* z_seq,
                                        const __nv_bfloat16* a_seq, const __nv_bfloat16* b_seq, const float* a_log,
                                        const float* dt_bias, const float* norm_weight, float rms_eps, int seq_len,
                                        int chunk_size, int num_k_heads, int num_v_heads, int k_dim, int v_dim,
                                        float* recurrent_state, float* scratch, __nv_bfloat16* out_seq,
                                        cudaStream_t stream = nullptr);

void qwen38_cuda_full_attn_gated_f32(const float* q_with_gate, const float* k_raw, const float* v_in,
                                     const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w, float rms_eps,
                                     float rope_theta, int seq_len, int pos_offset, int num_heads, int num_kv_heads,
                                     int head_dim, int rotary_dim, float* k_cache, float* v_cache, int max_cache_len,
                                     float* q_scratch, float* gate_scratch, float* out_attn,
                                     cudaStream_t stream = nullptr);
void qwen38_cuda_full_attn_gated_bf16(const __nv_bfloat16* q_with_gate, const __nv_bfloat16* k_raw,
                                      const __nv_bfloat16* v_in, const __nv_bfloat16* q_norm_w,
                                      const __nv_bfloat16* k_norm_w, float rms_eps, float rope_theta, int seq_len,
                                      int pos_offset, int num_heads, int num_kv_heads, int head_dim, int rotary_dim,
                                      __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, int max_cache_len,
                                      __nv_bfloat16* q_scratch, __nv_bfloat16* gate_scratch, __nv_bfloat16* out_attn,
                                      cudaStream_t stream = nullptr);

void qwen38_cuda_swiglu_mul_bf16(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out,
                                 std::size_t n, cudaStream_t stream = nullptr);
void qwen38_cuda_add_residual_bf16(__nv_bfloat16* hidden, const __nv_bfloat16* residual, std::size_t n,
                                   cudaStream_t stream = nullptr);
void qwen38_cuda_split_qkv_sep_bf16(const __nv_bfloat16* mixed, __nv_bfloat16* q_sep, __nv_bfloat16* k_sep,
                                    __nv_bfloat16* v_sep, int seq_len, int kd, int vd, cudaStream_t stream = nullptr);

// Phase 1B prefill & logit helpers: bit-exact BF16 weight/activation converters, gather, and M=1 F32 linear out.
void qwen38_cuda_dequant_nvfp4_to_bf16(const std::uint8_t* w_packed, const std::uint8_t* block_scales_e4m3, int n_rows,
                                       int in_features, __nv_bfloat16* out_bf16, cudaStream_t stream = nullptr);
void qwen38_cuda_dequant_fp8_to_bf16(const std::uint8_t* w_e4m3, int n_rows, int in_features, __nv_bfloat16* out_bf16,
                                     cudaStream_t stream = nullptr);
void qwen38_cuda_quant_fp8_act_to_bf16(const __nv_bfloat16* x_in, float input_scale, std::size_t n,
                                       __nv_bfloat16* x_out, cudaStream_t stream = nullptr);
void qwen38_cuda_embed_lookup_bf16(const __nv_bfloat16* embed_table, const std::int32_t* token_ids, int seq_len,
                                   int hidden_size, int vocab_size, __nv_bfloat16* out_hidden,
                                   cudaStream_t stream = nullptr);
void qwen38_cuda_gather_rows_bf16(const __nv_bfloat16* src, const int* row_indices, int num_rows, int hidden_size,
                                  __nv_bfloat16* dst, cudaStream_t stream = nullptr);
void qwen38_cuda_nvfp4_linear_bf16_to_f32(const __nv_bfloat16* x, const std::uint8_t* w_packed,
                                          const std::uint8_t* block_scales_e4m3, float weight_scale_2, int m,
                                          int out_features, int in_features, float* out_f32,
                                          cudaStream_t stream = nullptr);
void qwen38_cuda_bf16_linear_bf16_to_f32(const __nv_bfloat16* x, const __nv_bfloat16* w_bf16, int m, int out_features,
                                         int in_features, float* out_f32, cudaStream_t stream = nullptr);

// Phase 1B batch-size-invariant FP32 activation kernels (bit-identical across M=1..256) and BF16-KV attention.
void qwen38_cuda_quant_fp8_act_f32(const float* x_in, float input_scale, std::size_t n, float* x_out,
                                   cudaStream_t stream = nullptr);
void qwen38_cuda_nvfp4_linear_f32_batched(const float* x, const std::uint8_t* w_packed,
                                          const std::uint8_t* block_scales_e4m3, float weight_scale_2, int m,
                                          int out_features, int in_features, float* out,
                                          cudaStream_t stream = nullptr);
void qwen38_cuda_fp8_linear_f32_batched(const float* x, const std::uint8_t* w_e4m3, float weight_scale,
                                        float input_scale, int m, int out_features, int in_features, float* out,
                                        cudaStream_t stream = nullptr);
void qwen38_cuda_bf16_linear_f32_batched(const float* x, const __nv_bfloat16* w_bf16, int m, int out_features,
                                         int in_features, float* out, cudaStream_t stream = nullptr);

// Non-aborting status-returning M=1 helpers for optional tip-logit materialization.
cudaError_t qwen38_cuda_rmsnorm_zero_centered_f32_checked(const float* x, const __nv_bfloat16* weight_bf16, float eps,
                                                          int m, int dim, float* out,
                                                          cudaStream_t stream = nullptr) noexcept;
cudaError_t qwen38_cuda_bf16_linear_f32_m1_checked(const float* x, const __nv_bfloat16* w_bf16, int out_features,
                                                   int in_features, float* out, cudaStream_t stream = nullptr) noexcept;
cudaError_t qwen38_cuda_fp8_linear_f32_m1_checked(const float* x, const std::uint8_t* w_e4m3, float weight_scale,
                                                  float input_scale, int out_features, int in_features, float* out,
                                                  cudaStream_t stream = nullptr) noexcept;
cudaError_t qwen38_cuda_nvfp4_linear_f32_m1_checked(const float* x, const std::uint8_t* w_packed,
                                                    const std::uint8_t* block_scales_e4m3, float weight_scale_2,
                                                    int out_features, int in_features, float* out,
                                                    cudaStream_t stream = nullptr) noexcept;

// Fused BF16 linear pair sharing input x [m, in_features] -> out_a [m, out_a_f] + out_b [m, out_b_f] (0-ULP, graph-safe).
void qwen38_cuda_bf16_linear_pair_f32_batched(const float* x, const __nv_bfloat16* w_a, const __nv_bfloat16* w_b, int m,
                                              int out_a_features, int out_b_features, int in_features, float* out_a,
                                              float* out_b, cudaStream_t stream = nullptr);

void qwen38_cuda_embed_lookup_f32(const __nv_bfloat16* embed_table, const std::int32_t* token_ids, int seq_len,
                                  int hidden_size, int vocab_size, float* out_hidden,
                                  cudaStream_t stream = nullptr);
void qwen38_cuda_gather_rows_f32(const float* src, const int* row_indices, int num_rows, int hidden_size,
                                 float* dst, cudaStream_t stream = nullptr);
void qwen38_cuda_swiglu_mul_f32(const float* gate, const float* up, float* out, std::size_t n,
                                cudaStream_t stream = nullptr);
void qwen38_cuda_swiglu_mul_to_bf16(const float* gate, const float* up, __nv_bfloat16* out_bf16, std::size_t n,
                                    cudaStream_t stream = nullptr);
void qwen38_cuda_add_residual_f32(float* hidden, const float* residual, std::size_t n,
                                  cudaStream_t stream = nullptr);
void qwen38_cuda_split_qkv_sep_f32(const float* mixed, float* q_sep, float* k_sep, float* v_sep, int seq_len,
                                   int kd, int vd, cudaStream_t stream = nullptr);
// Required scratch floats for fast split-KV decode in qwen38_cuda_full_attn_gated_f32_kvbf16.
std::size_t qwen38_cuda_full_attn_split_scratch_floats(int num_heads, int max_cache_len, int head_dim) noexcept;

// Owns lazy device scratch buffers and cached cuBLASLt strided-batched GEMM plans for tiled
// FlashAttention-2 full-attention prefill (BF16 Tensor Cores on SM >= 80, FP16 Tensor Cores on SM 70,
// strict CUBLAS_COMPUTE_32F accumulation). Non-copyable; create/use/destroy on the same CUDA device.
class Qwen38AttnTcContext {
 public:
  Qwen38AttnTcContext();
  ~Qwen38AttnTcContext();
  Qwen38AttnTcContext(const Qwen38AttnTcContext&) = delete;
  Qwen38AttnTcContext& operator=(const Qwen38AttnTcContext&) = delete;

  void release() noexcept;
  [[nodiscard]] std::uint64_t device_bytes() const noexcept;
  [[nodiscard]] bool uses_bf16() const noexcept;

  struct Impl;
  Impl* impl() noexcept { return impl_.get(); }

 private:
  std::unique_ptr<Impl> impl_;
};

void qwen38_cuda_full_attn_gated_f32_kvbf16(const float* q_with_gate, float* k_raw_inout, const float* v_in,
                                            const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
                                            float rms_eps, float rope_theta, int seq_len, int pos_offset,
                                            int num_heads, int num_kv_heads, int head_dim, int rotary_dim,
                                            __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, int max_cache_len,
                                            float* q_scratch, float* gate_scratch, float* out_attn,
                                            cudaStream_t stream = nullptr, float* split_scratch = nullptr,
                                            std::size_t split_scratch_floats = 0, bool use_fast_attn = true,
                                            std::int64_t rope_pos_offset = -1, float* q_pre_rope_out = nullptr,
                                            float* k_pre_rope_out = nullptr,
                                            Qwen38AttnTcContext* attn_tc_ctx = nullptr);

void qwen38_cuda_full_attn_gated_f32_kvfp8(const float* q_with_gate, float* k_raw_inout, const float* v_in,
                                           const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
                                           float rms_eps, float rope_theta, int seq_len, int pos_offset,
                                           int num_heads, int num_kv_heads, int head_dim, int rotary_dim,
                                           std::uint8_t* k_cache, std::uint8_t* v_cache, int max_cache_len,
                                           float* q_scratch, float* gate_scratch, float* out_attn,
                                           cudaStream_t stream = nullptr, float* split_scratch = nullptr,
                                           std::size_t split_scratch_floats = 0, bool use_fast_attn = true,
                                           std::int64_t rope_pos_offset = -1, float* q_pre_rope_out = nullptr,
                                           float* k_pre_rope_out = nullptr,
                                           Qwen38AttnTcContext* attn_tc_ctx = nullptr);

// Thermal KV / DeepMetal v3 BF16 and FP8 E4M3 cache kernels (#880 pre-RoPE unrotate + CompactSlotPos delta-RoPE):
void qwen38_cuda_unrotate_k_bf16_to_f32(const __nv_bfloat16* k_cache, const std::int64_t* old_rope_pos_dev,
                                        int slot_begin, int count, int num_kv_heads, int head_dim, int rotary_dim,
                                        float rope_theta, float* k_pre_rope_out, cudaStream_t stream = nullptr);

void qwen38_cuda_unrotate_k_fp8_to_f32(const std::uint8_t* k_cache, const std::int64_t* old_rope_pos_dev,
                                       int slot_begin, int count, int num_kv_heads, int head_dim, int rotary_dim,
                                       float rope_theta, float* k_pre_rope_out, cudaStream_t stream = nullptr);

void qwen38_cuda_rerotate_copy_k_bf16(const __nv_bfloat16* src_k_cache, const int* src_slots_dev,
                                      const std::int64_t* delta_pos_dev, int count, int num_kv_heads, int head_dim,
                                      int rotary_dim, float rope_theta, __nv_bfloat16* dst_k_cache,
                                      cudaStream_t stream = nullptr);

void qwen38_cuda_rerotate_copy_k_fp8(const std::uint8_t* src_k_cache, const int* src_slots_dev,
                                     const std::int64_t* delta_pos_dev, int count, int num_kv_heads, int head_dim,
                                     int rotary_dim, float rope_theta, std::uint8_t* dst_k_cache,
                                     cudaStream_t stream = nullptr);

void qwen38_cuda_rotate_f32_to_kv_bf16(const float* k_pre_rope_f32, const float* v_f32,
                                       const std::int64_t* target_rope_pos_dev, int count, int num_kv_heads,
                                       int head_dim, int rotary_dim, float rope_theta, __nv_bfloat16* k_cache_dst,
                                       __nv_bfloat16* v_cache_dst, cudaStream_t stream = nullptr);

void qwen38_cuda_rotate_f32_to_kv_fp8(const float* k_pre_rope_f32, const float* v_f32,
                                      const std::int64_t* target_rope_pos_dev, int count, int num_kv_heads,
                                      int head_dim, int rotary_dim, float rope_theta, std::uint8_t* k_cache_dst,
                                      std::uint8_t* v_cache_dst, cudaStream_t stream = nullptr);

inline constexpr int kQwen38Crc32cChunks = 4096;
inline constexpr int kQwen38Crc32cGroups = 32;
inline constexpr std::size_t kQwen38Crc32cScratchU32 =
    static_cast<std::size_t>(kQwen38Crc32cChunks) + 1u + static_cast<std::size_t>(kQwen38Crc32cGroups);

// GPU-direct Thermal KV micro-page compaction: precomputes exact FP64 mod-2pi inverse NeoX RoPE
// (cos, sin) once per unique (token, pair) when rope_cos_sin_dev is provided (2 * n_tokens * (rotary_dim/2) floats),
// unrotates K from BF16 cache, optionally applies FWHT-256 in shared memory, packs Q4_0 directly into
// dst_packed_dev (Tier-0 VRAM), computes FP64-accumulated pre-RoPE K FP16 sub-block centroids into
// dst_centroids_dev, and writes exact Castagnoli CRC32C into crc_scratch_dev[kQwen38Crc32cChunks].
void qwen38_cuda_pack_thermal_page_q4_0(const __nv_bfloat16* const* k_caches_dev,
                                        const __nv_bfloat16* const* v_caches_dev,
                                        const std::int64_t* old_rope_pos_dev, int slot_begin, int n_tokens,
                                        int num_layers, int num_kv_heads, int head_dim, int rotary_dim,
                                        float rope_theta, int sub_block_tokens, bool use_h256,
                                        std::uint8_t* dst_packed_dev, std::uint16_t* dst_centroids_dev,
                                        std::uint32_t* crc_scratch_dev, cudaStream_t stream = nullptr,
                                        float* rope_cos_sin_dev = nullptr);

void qwen38_cuda_pack_thermal_page_q4_0_kvfp8(const std::uint8_t* const* k_caches_dev,
                                              const std::uint8_t* const* v_caches_dev,
                                              const std::int64_t* old_rope_pos_dev, int slot_begin, int n_tokens,
                                              int num_layers, int num_kv_heads, int head_dim, int rotary_dim,
                                              float rope_theta, int sub_block_tokens, bool use_h256,
                                              std::uint8_t* dst_packed_dev, std::uint16_t* dst_centroids_dev,
                                              std::uint32_t* crc_scratch_dev, cudaStream_t stream = nullptr,
                                              float* rope_cos_sin_dev = nullptr);

// Computes exact Castagnoli CRC32C asynchronously over device bytes and writes the resulting uint32_t to
// out_crc_dev (defaulting to crc_scratch_dev + kQwen38Crc32cChunks when out_crc_dev is null).
void qwen38_cuda_crc32c_async(const std::uint8_t* data_dev, std::size_t total_bytes, std::uint32_t* crc_scratch_dev,
                              cudaStream_t stream = nullptr, std::uint32_t* out_crc_dev = nullptr);

// GPU-direct Thermal KV micro-page rehydration: unpacks Q4_0 directly from src_packed_dev (Tier-0 VRAM or staged
// device buffer), optionally applies self-inverse FWHT-256 in shared memory, rotates K with exact FP64 mod-2pi
// NeoX RoPE to target_rope_pos_dev[0..n_tokens), and writes BF16 K/V directly into active layer caches starting
// at dst_slot_begin. Requires head_dim <= 256 and (256 % head_dim) == 0.
void qwen38_cuda_rehydrate_thermal_page_q4_0_to_kv_bf16(
    const std::uint8_t* src_packed_dev, const std::int64_t* target_rope_pos_dev, int dst_slot_begin, int n_tokens,
    int num_layers, int num_kv_heads, int head_dim, int rotary_dim, float rope_theta, bool use_h256,
    __nv_bfloat16* const* k_caches_dev, __nv_bfloat16* const* v_caches_dev, cudaStream_t stream = nullptr,
    float* rope_cos_sin_dev = nullptr);

void qwen38_cuda_rehydrate_thermal_page_q4_0_to_kv_fp8(
    const std::uint8_t* src_packed_dev, const std::int64_t* target_rope_pos_dev, int dst_slot_begin, int n_tokens,
    int num_layers, int num_kv_heads, int head_dim, int rotary_dim, float rope_theta, bool use_h256,
    std::uint8_t* const* k_caches_dev, std::uint8_t* const* v_caches_dev, cudaStream_t stream = nullptr,
    float* rope_cos_sin_dev = nullptr);

// Batch-size-invariant exact recurrent GDN prefill over packed conv_out [seq_len, 2*kd + vd].
// Executes identical FP32 recurrence order for seq_len == 1 and seq_len > 1 (0 ULP diff).
// qk_norm_scratch must hold at least 2 * seq_len * num_k_heads * k_dim floats.
// Optional step_state_snaps (when non-null and seq_len > 1) stores post-token-t recurrent states
// for t in [0, seq_len - 1) as [seq_len - 1, num_v_heads, k_dim, v_dim] for zero-replay rollback.
void qwen38_cuda_gdn_recurrent_prefill_f32(const float* conv_out_packed, const float* z_seq, const float* a_seq,
                                           const float* b_seq, const float* a_log, const float* dt_bias,
                                           const float* norm_weight, float rms_eps, int seq_len, int num_k_heads,
                                           int num_v_heads, int k_dim, int v_dim, float* recurrent_state,
                                           float* qk_norm_scratch, float* out_seq, cudaStream_t stream = nullptr,
                                           bool force_global_fallback = false, float* step_state_snaps = nullptr);

// Owns lazy device scratch buffers and cached cuBLASLt strided-batched FP32 GEMM plans for chunkwise WY GDN prefill.
// Non-copyable; must be created, used, and destroyed on the same CUDA device.
class Qwen38GdnWyContext {
 public:
  Qwen38GdnWyContext();
  ~Qwen38GdnWyContext();
  Qwen38GdnWyContext(const Qwen38GdnWyContext&) = delete;
  Qwen38GdnWyContext& operator=(const Qwen38GdnWyContext&) = delete;

  void release() noexcept;
  [[nodiscard]] std::uint64_t device_bytes() const noexcept;

  struct Impl;
  Impl* impl() noexcept { return impl_.get(); }

 private:
  std::unique_ptr<Impl> impl_;
};

// Chunkwise-parallel WY + cuBLASLt strided-batched FP32 GDN prefill (chunk_size = 64).
// Algebraically equivalent to qwen38_cuda_gdn_recurrent_prefill_f32 (exact IEEE CUBLAS_COMPUTE_32F accumulation;
// zero TF32 truncation drift). Delegates automatically to the exact recurrent kernel when seq_len < 16.
// qk_norm_scratch must hold at least 2 * seq_len * num_k_heads * k_dim floats.
void qwen38_cuda_gdn_chunkwise_wy_prefill_f32(const float* conv_out_packed, const float* z_seq, const float* a_seq,
                                              const float* b_seq, const float* a_log, const float* dt_bias,
                                              const float* norm_weight, float rms_eps, int seq_len, int num_k_heads,
                                              int num_v_heads, int k_dim, int v_dim, float* recurrent_state,
                                              float* qk_norm_scratch, float* out_seq, Qwen38GdnWyContext& wy_ctx,
                                              cudaStream_t stream = nullptr, bool allow_tf32 = false);

inline constexpr int kQwen38DecodeBatchSplits = 256;
inline constexpr std::size_t kQwen38DecodeBatchPartStride = 260u;  // o[256], m, l, pad[2] (16-byte aligned)

inline std::size_t qwen38_cuda_full_attn_decode_batch_scratch_floats(int batch, int num_heads) noexcept {
  return static_cast<std::size_t>(batch) * static_cast<std::size_t>(num_heads) *
         static_cast<std::size_t>(kQwen38DecodeBatchSplits) * kQwen38DecodeBatchPartStride;
}

// Batched single-token causal conv1d + SiLU across B active slots (graph-capture-safe; reads per-slot state ptrs from device).
void qwen38_cuda_causal_conv1d_silu_decode_batch_f32(const float* x_batch, const float* conv_weight, int batch,
                                                     int conv_dim, int kernel_size,
                                                     float* const* conv_state_ptrs_dev, float* out_batch,
                                                     cudaStream_t stream = nullptr);

// Zero-copy coalesced (kernel_size-1)-tap GDN conv1d ring buffer inside existing [kernel_size, conv_dim] state buffer
// (rows [0..kernel_size-2] hold coalesced taps; row kernel_size-1 holds per-channel device-resident ring_head; graph-safe).
void qwen38_cuda_causal_conv1d_silu_ring_prefill_f32(const float* x_seq, const float* conv_weight, int seq_len,
                                                     int conv_dim, int kernel_size, float* conv_state_ring,
                                                     float* out_seq, cudaStream_t stream = nullptr);

void qwen38_cuda_causal_conv1d_silu_ring_decode_batch_f32(const float* x_batch, const float* conv_weight, int batch,
                                                          int conv_dim, int kernel_size,
                                                          float* const* conv_state_ring_ptrs_dev, float* out_batch,
                                                          cudaStream_t stream = nullptr);

// Batched single-token exact GDN recurrent step across B active slots (graph-capture-safe; 0-ULP identical to seq_len=1).
// qk_norm_scratch must hold at least 2 * batch * num_k_heads * k_dim floats.
void qwen38_cuda_gdn_decode_step_batch_f32(const float* conv_out_batch, const float* z_batch, const float* a_batch,
                                           const float* b_batch, const float* a_log, const float* dt_bias,
                                           const float* norm_weight, float rms_eps, int batch, int num_k_heads,
                                           int num_v_heads, int k_dim, int v_dim, float* const* rec_state_ptrs_dev,
                                           float* qk_norm_scratch, float* out_batch, cudaStream_t stream = nullptr);

// Batched single-token gated GQA full-attention decode across B active slots (graph-capture-safe).
// Fuses split_q_gate + Q/K RMSNorm + partial NeoX RoPE + BF16/FP8 KV cache write + fixed-split FlashDecoding.
// Fast split-K path requires 16-byte aligned k_cache_ptrs_dev[b], v_cache_ptrs_dev[b], q_scratch, and split_scratch
// (misaligned q_scratch or split_scratch falls back automatically to the scalar generic decode kernel).
void qwen38_cuda_full_attn_decode_batch_f32_kvbf16(
    const float* q_with_gate_batch, const float* k_raw_batch, const float* v_in_batch,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w, float rms_eps, float rope_theta, int batch,
    const int* phys_pos_dev, const std::int64_t* rope_pos_dev, int num_heads, int num_kv_heads, int head_dim,
    int rotary_dim, __nv_bfloat16* const* k_cache_ptrs_dev, __nv_bfloat16* const* v_cache_ptrs_dev,
    float* q_scratch, float* gate_scratch, float* split_scratch, std::size_t split_scratch_floats,
    float* out_attn_batch, bool use_fast_attn = true, cudaStream_t stream = nullptr);

void qwen38_cuda_full_attn_decode_batch_f32_kvfp8(
    const float* q_with_gate_batch, const float* k_raw_batch, const float* v_in_batch,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w, float rms_eps, float rope_theta, int batch,
    const int* phys_pos_dev, const std::int64_t* rope_pos_dev, int num_heads, int num_kv_heads, int head_dim,
    int rotary_dim, std::uint8_t* const* k_cache_ptrs_dev, std::uint8_t* const* v_cache_ptrs_dev,
    float* q_scratch, float* gate_scratch, float* split_scratch, std::size_t split_scratch_floats,
    float* out_attn_batch, bool use_fast_attn = true, cudaStream_t stream = nullptr);

// Per-(head, k) symmetric INT8 GDN recurrent-state compression (~3.88x smaller recurrent-state payload at
// v_dim=128: 512 B -> 132 B per row; conv state and KV remain separate; follows SGLang Team's Apache-2.0
// Int8CheckpointStore design: quantized once on park, dequantized once on hit).
// Packed byte layout per linear layer: [ int8 q[num_rows * v_dim] (16-byte aligned) | float scale[num_rows] ].
inline std::size_t qwen38_gdn_state_int8_q_bytes_aligned(int num_rows, int v_dim) noexcept {
  const std::size_t raw = static_cast<std::size_t>(num_rows) * static_cast<std::size_t>(v_dim);
  return (raw + 15u) & ~std::size_t(15u);
}

inline std::size_t qwen38_gdn_state_int8_layer_bytes(int num_rows, int v_dim) noexcept {
  return qwen38_gdn_state_int8_q_bytes_aligned(num_rows, v_dim) +
         static_cast<std::size_t>(num_rows) * sizeof(float);
}

void qwen38_cuda_quant_gdn_state_f32_to_i8(const float* src_f32, std::uint8_t* dst_packed, int num_rows, int v_dim,
                                         cudaStream_t stream = nullptr);

cudaError_t qwen38_cuda_quant_gdn_state_f32_to_i8_checked(const float* src_f32, std::uint8_t* dst_packed, int num_rows,
                                                          int v_dim, cudaStream_t stream = nullptr) noexcept;

void qwen38_cuda_dequant_gdn_state_i8_to_f32(const std::uint8_t* src_packed, float* dst_f32, int num_rows, int v_dim,
                                             cudaStream_t stream = nullptr);

// Native Blackwell cuBLASLt NVFP4 (CUDA_R_4F_E2M1 + VEC16_UE4M3) helpers:
// Swizzles row-major [rows, scale_cols] UE4M3 scales into 128x4 VEC16_UE4M3 tile layout.
inline std::size_t qwen38_nvfp4_swizzled_sf_bytes(int rows, int k) noexcept {
  const std::size_t pad_r = static_cast<std::size_t>(((rows + 127) / 128) * 128);
  const std::size_t pad_c = static_cast<std::size_t>((((k / 16) + 3) / 4) * 4);
  return pad_r * pad_c;
}

void qwen38_cuda_swizzle_nvfp4_scales_128x4(const std::uint8_t* src, std::uint8_t* dst, int rows, int scale_cols,
                                            cudaStream_t stream = nullptr);

// Inverse of swizzle_nvfp4_scales_128x4: restores row-major [rows, scale_cols] UE4M3 scales for fallback paths.
void qwen38_cuda_unswizzle_nvfp4_scales_128x4(const std::uint8_t* src_swizzled, std::uint8_t* dst_row_major, int rows,
                                              int scale_cols, cudaStream_t stream = nullptr);

// Zero-allocation, stream-ordered CUDA W4A4 fallback consuming already-quantized NVFP4 activations and
// 128x4 swizzled UE4M3 scales directly (matches cublasLt NVFP4 quantized-activation numerics & graph capture).
void qwen38_cuda_nvfp4_swizzled_w4a4_linear_f32(const std::uint8_t* x_fp4, const std::uint8_t* x_sf_swizzled,
                                                const std::uint8_t* w_fp4, const std::uint8_t* w_sf_swizzled,
                                                float alpha, int m, int out_features, int in_features, float* out_f32,
                                                cudaStream_t stream = nullptr);

// Quantizes FP32 [m, k] -> packed NVFP4 E2M1 [m, k/2] + 128x4 swizzled UE4M3 scales [pad128(m), pad4(k/16)].
// Zeroes padded tail rows [m..pad128(m)) in out_sf deterministically.
void qwen38_cuda_quant_f32_to_nvfp4_swizzled(const float* x, std::uint8_t* out_fp4, std::uint8_t* out_sf, int m, int k,
                                             float input_scale, cudaStream_t stream = nullptr);

// Fused SwiGLU (silu(gate) * up) -> packed NVFP4 E2M1 [m, k/2] + 128x4 swizzled UE4M3 scales for down_proj.
void qwen38_cuda_swiglu_mul_to_nvfp4_swizzled(const float* gate, const float* up, std::uint8_t* out_fp4,
                                              std::uint8_t* out_sf, int m, int k, float input_scale,
                                              cudaStream_t stream = nullptr);

// Exact fail-closed GPU greedy argmax over [batch, vocab] FP32 logits (lowest index on tie; writes -2 on any non-finite).
void qwen38_cuda_argmax_batch_f32(const float* logits, int batch, int vocab, std::int32_t* out_ids,
                                  cudaStream_t stream = nullptr);

// Runs a 1-layer or 4-layer block bundle on the active CUDA device with BF16 activation boundaries
// and F32 GDN recurrent state. Caller must ensure a valid CUDA device is active.
Qwen38BlockRunOutput run_qwen38_blocks_gpu(const Qwen38BlockBundleHost& bundle, bool use_chunk_prefill,
                                           int chunk_size = 64, bool use_calibrated_fp8_input_scale = true);

}  // namespace ingine::backends::qwen38
