// SPDX-License-Identifier: Apache-2.0
// Phase 1 Alpha Stage a4: End-to-End Multi-Layer GPU Decode PoC Engine.
//
// Stacks ALL verified Phase 1 Alpha GPU kernels into a real multi-layer Transformer block stack:
//   - Stage a0/a3.4: 3.000 bpw Half2-SHMEM LUT GEMV (M <= fused_gemv_max_m) + single shared
//                    reusable FP16 Layer Drop-Tank + cuBLAS TC (M > fused_gemv_max_m), with
//                    exact Toggle-OFF stock cuBLAS FP16 fallback (0.000000 KLD, bit-exact).
//   - Stage a1:      Separate RMSNorm depth slots (slot 0 = Pass-1 invariant, slot 1 = Pass-2 loop).
//   - Stage a2:      0x4 BLEND_INIT 4-slot rank-4 residual blend on loop-2 entry.
//   - Stage a3.1:    Real GPU KV cache append + causal GQA attention + KVarN 3-bit per-channel
//                    variance-normalized KV quantization preserving Attn-Sink(8) + Recent(64).
//   - Stage a3.2:    Zero-SMEM warp-shuffle orthonormal WHT64 (PTQ-ONLY; Toggle-OFF bit-exact).
//   - Stage a3.3:    Middle-layer locked 0x1 SKIP_FFN_LEAF (attention + KV write ALWAYS execute ->
//                    exact 0 KV holes across all layers).
#pragma once

#include <cstdint>
#include <vector>

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "ingine/phase1_alpha_stage_a4.h"

namespace ingine::kernels::prefill {

// Weight handle for a single [N, K] linear projection in BOTH 3.000 bpw (always resident)
// and optional FP16 baseline (used strictly for Toggle-OFF baseline verification / benchmarking).
struct StageA4LinearWeights {
  int N = 0;
  int K = 0;
  const uint32_t* d_Wpack = nullptr;
  const half* d_Wscale = nullptr;
  const half* d_Wfp16_baseline = nullptr;  // Required only when !cfg.enabled or Toggle-OFF parity
};

// Device pointers for one Transformer layer in the Stage a4 multi-layer decode stack:
//   - qkv: [H + 2*KV, H]  (Q=[0..H), K=[H..H+KV), V=[H+KV..H+2*KV))
//   - o:   [H, H]
//   - gate: [F, H], up: [F, H], down: [H, F]
//   - rmsnorm_attn_slots: [2, H], rmsnorm_ffn_slots: [2, H]
//   - blend_u_slots: [4, H, 4], blend_v_slots: [4, 4, H] (optional; required only if 0x4 fires)
//   - k_cache, v_cache: [max_seq, KV]
struct StageA4GpuLayer {
  StageA4LinearWeights qkv;
  StageA4LinearWeights o;
  StageA4LinearWeights gate;
  StageA4LinearWeights up;
  StageA4LinearWeights down;
  const half* d_rmsnorm_attn_slots = nullptr;  // [2, H]
  const half* d_rmsnorm_ffn_slots = nullptr;   // [2, H]
  const half* d_blend_u_slots = nullptr;       // [4, H, 4]
  const half* d_blend_v_slots = nullptr;       // [4, 4, H]
  half* d_k_cache = nullptr;                   // [max_seq, KV]
  half* d_v_cache = nullptr;                   // [max_seq, KV]
};

// Preallocated reusable scratch buffers shared across ALL layers (1 Layer Drop-Tank for entire stack!).
struct StageA4GpuScratch {
  int max_batch = 16;
  int max_seq = 256;
  int H = 0;
  int KV = 0;
  int F = 0;
  half* d_hidden_a = nullptr;     // [max_batch, H]
  half* d_hidden_b = nullptr;     // [max_batch, H]
  half* d_norm = nullptr;         // [max_batch, H]
  half* d_wht = nullptr;          // [max_batch, H]
  half* d_qkv = nullptr;          // [max_batch, H + 2*KV]
  half* d_attn_out = nullptr;     // [max_batch, H]
  half* d_proj_out = nullptr;     // [max_batch, H]
  half* d_ffn_gate = nullptr;     // [max_batch, F]
  half* d_ffn_up = nullptr;       // [max_batch, F]
  half* d_ffn_act = nullptr;      // [max_batch, F]
  half* d_droptank_fp16 = nullptr;  // Single reusable [max(F*H, (H+2*KV)*H)] Layer Drop-Tank!
};

struct StageA4ForwardStats {
  cudaError_t cuda_status = cudaSuccess;
  cublasStatus_t cublas_status = CUBLAS_STATUS_SUCCESS;
  int kv_writes_executed = 0;  // Must equal n_layers * M on Pass-1 (0 KV holes!)
  int ffn_layers_executed = 0;
  int ffn_layers_skipped = 0;
  int loop2_layers_executed = 0;
  int fused_gemv_calls = 0;
  int droptank_tc_calls = 0;
  int cublas_toggle_off_calls = 0;
};

// GPU helper kernels used inside Stage a4 multi-layer decode:
cudaError_t launch_swiglu_fp16(const half* d_gate, const half* d_up, half* d_out, int n_elems,
                               cudaStream_t stream = nullptr);

cudaError_t launch_residual_add_fp16(const half* d_a, const half* d_b, half* d_out, int n_elems,
                                     cudaStream_t stream = nullptr);

// Appends K, V slices from d_qkv[M, H+2*KV] into d_k_cache/d_v_cache at [kv_pos .. kv_pos+M-1]
// (when write_kv == true) and computes exact causal GQA attention for each burst token m in [0..M-1]
// attending over [0 .. kv_pos + m]. Guarantees M-token burst matches 1-by-1 decode bit-for-bit!
// If d_kv_pos != nullptr, reads kv_pos dynamically from device memory (CUDA Graph capture safe!).
cudaError_t launch_kv_append_and_causal_gqa_fp16(
    const half* d_qkv,
    half* d_k_cache,
    half* d_v_cache,
    half* d_attn_out,
    int M,
    int kv_pos,
    int max_seq,
    int H,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    bool write_kv,
    cudaStream_t stream = nullptr,
    const int* d_kv_pos = nullptr);

// Stage a3.1 GPU KVarN (2026) per-channel variance-norm 3-bit KV quantization over middle tokens
// [sink_tokens .. seq_len - recent_tokens), leaving sink + recent bit-exact FP16.
// When !enabled (Toggle-OFF), returns cudaSuccess with zero writes.
cudaError_t launch_kvarn_3bit_kv_quant_fp16(
    half* d_kv_cache,  // [max_seq, KV] in-place middle-token quant+dequant
    int seq_len,
    int KV,
    int sink_tokens,
    int recent_tokens,
    bool enabled,
    cudaStream_t stream = nullptr);

// Executes a complete Stage a4 multi-layer forward step for M tokens starting at KV position `kv_pos`
// (or dynamically at `*d_kv_pos` when `d_kv_pos != nullptr` for zero-recapture CUDA Graph replay!):
//   - Follows `plan` deterministically across Pass-1 [0..n_layers-1] and optional Pass-2 loop subset.
//   - Writes output hidden states [M, H] to `d_out_hidden`.
//   - When !cfg.enabled (Toggle-OFF), runs stock cuBLAS FP16 across all n_layers with 0x0 PASS and
//     depth_slot=0, guaranteeing bit-exact SHA-256 parity with baseline FP16 decode.
StageA4ForwardStats launch_stage_a4_multilayer_forward(
    cublasHandle_t cublas_handle,
    const ingine::phase1::StageA4DecodeConfig& cfg,
    const ingine::phase1::StageA4StepPlan& plan,
    const std::vector<StageA4GpuLayer>& layers,
    const half2* d_codebook_h2,
    const half* d_in_hidden,  // [M, H]
    half* d_out_hidden,       // [M, H]
    int M,
    int kv_pos,
    const StageA4GpuScratch& scratch,
    cudaStream_t stream = nullptr,
    const int* d_kv_pos = nullptr);

}  // namespace ingine::kernels::prefill
