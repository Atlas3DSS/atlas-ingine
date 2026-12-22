// SPDX-License-Identifier: Apache-2.0
#include "kernels/prefill/stage_a4_multilayer_decode.h"

#include <cmath>
#include <cstring>

#include "kernels/dense/gemv_3bpw_lut.h"
#include "kernels/dense/loop_depth_rmsnorm.h"
#include "kernels/prefill/droptank_3bpw.h"

namespace ingine::kernels::prefill {

namespace {

__global__ void swiglu_fp16_kernel(const half* __restrict__ gate,
                                   const half* __restrict__ up,
                                   half* __restrict__ out,
                                   int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const float g = __half2float(gate[idx]);
  const float u = __half2float(up[idx]);
  const float silu = g / (1.0f + expf(-g));
  out[idx] = __float2half(silu * u);
}

__global__ void residual_add_fp16_kernel(const half* __restrict__ a,
                                         const half* __restrict__ b,
                                         half* __restrict__ out,
                                         int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  out[idx] = __float2half(__half2float(a[idx]) + __half2float(b[idx]));
}

// Step 1: Append K and V rows from d_qkv[M, H + 2*KV] into d_k_cache / d_v_cache at [kv_pos..kv_pos+M-1].
// Supports optional device-resident d_kv_pos for zero-recapture CUDA Graph replay!
__global__ void kv_append_fp16_kernel(const half* __restrict__ qkv,
                                      half* __restrict__ k_cache,
                                      half* __restrict__ v_cache,
                                      int M,
                                      int kv_pos_fallback,
                                      const int* __restrict__ d_kv_pos,
                                      int max_seq,
                                      int H,
                                      int KV) {
  const int m = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M || c >= KV) return;
  const int kv_pos = (d_kv_pos != nullptr) ? *d_kv_pos : kv_pos_fallback;
  const int dst_t = kv_pos + m;
  if (dst_t < 0 || dst_t >= max_seq) return;
  const int qkv_stride = H + 2 * KV;
  const half* row = qkv + static_cast<size_t>(m) * qkv_stride;
  const size_t dst = static_cast<size_t>(dst_t) * KV + c;
  k_cache[dst] = row[H + c];
  v_cache[dst] = row[H + KV + c];
}

// Step 2: Fast warp-reduced exact causal GQA attention for each (m, head) attending over [0..kv_pos+m].
// Grid: (n_heads, M), Block: head_dim threads (multiple of 32, <= 256).
// Uses deterministic warp-shuffle + cross-warp tree reduction (replaces serial thread-0 loop for ~10x speedup
// while staying 100% deterministic across M=1 and M>1 and supporting *d_kv_pos CUDA Graph replay!).
__global__ void causal_gqa_attn_fp16_kernel(const half* __restrict__ qkv,
                                            const half* __restrict__ k_cache,
                                            const half* __restrict__ v_cache,
                                            half* __restrict__ attn_out,
                                            int M,
                                            int kv_pos_fallback,
                                            const int* __restrict__ d_kv_pos,
                                            int max_seq,
                                            int H,
                                            int KV,
                                            int n_heads,
                                            int n_kv_heads,
                                            int head_dim) {
  const int h = blockIdx.x;
  const int m = blockIdx.y;
  const int d = threadIdx.x;
  if (h >= n_heads || m >= M || d >= head_dim) return;

  const int kv_pos = (d_kv_pos != nullptr) ? *d_kv_pos : kv_pos_fallback;
  int seq_end = kv_pos + m + 1;
  if (seq_end > max_seq) seq_end = max_seq;
  if (seq_end < 1) seq_end = 1;

  const int group = n_heads / n_kv_heads;
  const int kvh = h / group;
  const int qkv_stride = H + 2 * KV;
  const half* q_ptr = qkv + static_cast<size_t>(m) * qkv_stride + h * head_dim;
  const float q_d = __half2float(q_ptr[d]);
  const float scale = rsqrtf(static_cast<float>(head_dim));

  const int lane = d & 31;
  const int warp = d >> 5;
  const int n_warps = (head_dim + 31) >> 5;
  __shared__ float s_warp[8];
  __shared__ float s_score;

  float running_max = -1e30f;
  float running_sum = 0.0f;
  float acc_v = 0.0f;

  for (int t = 0; t < seq_end; ++t) {
    const half* k_ptr = k_cache + static_cast<size_t>(t) * KV + kvh * head_dim;
    const half* v_ptr = v_cache + static_cast<size_t>(t) * KV + kvh * head_dim;
    float prod = q_d * __half2float(k_ptr[d]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      prod += __shfl_down_sync(0xFFFFFFFFu, prod, off);
    }
    if (lane == 0) s_warp[warp] = prod;
    __syncthreads();
    if (warp == 0) {
      float sum = (lane < n_warps) ? s_warp[lane] : 0.0f;
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
      }
      if (lane == 0) s_score = sum * scale;
    }
    __syncthreads();
    const float score = s_score;
    const float new_max = fmaxf(running_max, score);
    const float corr = expf(running_max - new_max);
    const float w = expf(score - new_max);
    running_sum = running_sum * corr + w;
    acc_v = acc_v * corr + w * __half2float(v_ptr[d]);
    running_max = new_max;
  }

  const float out_val = (running_sum > 0.0f) ? (acc_v / running_sum) : 0.0f;
  attn_out[static_cast<size_t>(m) * H + h * head_dim + d] = __float2half(out_val);
}

// Stage a3.1 GPU KVarN (2026) per-channel variance-norm 3-bit KV quantization over middle tokens
// [sink_tokens .. seq_len - recent_tokens). One thread per KV channel `c`.
__global__ void kvarn_3bit_kv_quant_fp16_kernel(half* __restrict__ kv_cache,
                                                int seq_len,
                                                int KV,
                                                int sink_tokens,
                                                int recent_tokens) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= KV) return;
  const int q_start = sink_tokens;
  const int q_end = seq_len - recent_tokens;
  if (q_end <= q_start) return;

  const int count = q_end - q_start;
  float mean = 0.0f;
  for (int t = q_start; t < q_end; ++t) {
    mean += __half2float(kv_cache[static_cast<size_t>(t) * KV + c]);
  }
  mean /= static_cast<float>(count);

  float var = 0.0f;
  for (int t = q_start; t < q_end; ++t) {
    const float diff = __half2float(kv_cache[static_cast<size_t>(t) * KV + c]) - mean;
    var += diff * diff;
  }
  var /= static_cast<float>(count);
  const float inv_std = rsqrtf(var + 1e-6f);
  const float std_val = 1.0f / inv_std;

  float max_abs = 0.0f;
  for (int t = q_start; t < q_end; ++t) {
    const float norm = fabsf((__half2float(kv_cache[static_cast<size_t>(t) * KV + c]) - mean) * inv_std);
    if (norm > max_abs) max_abs = norm;
  }
  const float q_step = (max_abs > 1e-7f) ? (max_abs / 3.0f) : 1.0f;
  const float inv_q = 1.0f / q_step;

  for (int t = q_start; t < q_end; ++t) {
    const float x = __half2float(kv_cache[static_cast<size_t>(t) * KV + c]);
    const float norm = (x - mean) * inv_std;
    const float q = fminf(3.0f, fmaxf(-3.0f, rintf(norm * inv_q)));
    const float deq = mean + (q * q_step) * std_val;
    kv_cache[static_cast<size_t>(t) * KV + c] = __float2half(deq);
  }
}

}  // namespace

cudaError_t launch_swiglu_fp16(const half* d_gate, const half* d_up, half* d_out, int n_elems,
                               cudaStream_t stream) {
  if (n_elems <= 0) return cudaErrorInvalidValue;
  const int threads = 256;
  const int blocks = (n_elems + threads - 1) / threads;
  swiglu_fp16_kernel<<<blocks, threads, 0, stream>>>(d_gate, d_up, d_out, n_elems);
  return cudaGetLastError();
}

cudaError_t launch_residual_add_fp16(const half* d_a, const half* d_b, half* d_out, int n_elems,
                                     cudaStream_t stream) {
  if (n_elems <= 0) return cudaErrorInvalidValue;
  const int threads = 256;
  const int blocks = (n_elems + threads - 1) / threads;
  residual_add_fp16_kernel<<<blocks, threads, 0, stream>>>(d_a, d_b, d_out, n_elems);
  return cudaGetLastError();
}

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
    cudaStream_t stream,
    const int* d_kv_pos) {
  if (M <= 0 || head_dim <= 0 || head_dim > 256 || (head_dim % 32) != 0 ||
      n_heads <= 0 || n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0 || n_heads * head_dim != H) {
    return cudaErrorInvalidValue;
  }
  if (d_kv_pos == nullptr && (kv_pos < 0 || kv_pos + M > max_seq)) {
    return cudaErrorInvalidValue;
  }
  const int KV = n_kv_heads * head_dim;
  if (write_kv) {
    const int threads = 256;
    dim3 grid((KV + threads - 1) / threads, M);
    kv_append_fp16_kernel<<<grid, threads, 0, stream>>>(
        d_qkv, d_k_cache, d_v_cache, M, kv_pos, d_kv_pos, max_seq, H, KV);
    cudaError_t st = cudaGetLastError();
    if (st != cudaSuccess) return st;
  }
  dim3 grid_attn(n_heads, M);
  causal_gqa_attn_fp16_kernel<<<grid_attn, head_dim, 0, stream>>>(
      d_qkv, d_k_cache, d_v_cache, d_attn_out, M, kv_pos, d_kv_pos, max_seq,
      H, KV, n_heads, n_kv_heads, head_dim);
  return cudaGetLastError();
}

cudaError_t launch_kvarn_3bit_kv_quant_fp16(
    half* d_kv_cache,
    int seq_len,
    int KV,
    int sink_tokens,
    int recent_tokens,
    bool enabled,
    cudaStream_t stream) {
  if (!enabled) {
    return cudaSuccess;  // Toggle-OFF: zero writes!
  }
  if (seq_len <= sink_tokens + recent_tokens || KV <= 0) {
    return cudaSuccess;
  }
  const int threads = 256;
  const int blocks = (KV + threads - 1) / threads;
  kvarn_3bit_kv_quant_fp16_kernel<<<blocks, threads, 0, stream>>>(
      d_kv_cache, seq_len, KV, sink_tokens, recent_tokens);
  return cudaGetLastError();
}

StageA4ForwardStats launch_stage_a4_multilayer_forward(
    cublasHandle_t cublas_handle,
    const ingine::phase1::StageA4DecodeConfig& cfg,
    const ingine::phase1::StageA4StepPlan& plan,
    const std::vector<StageA4GpuLayer>& layers,
    const half2* d_codebook_h2,
    const half* d_in_hidden,
    half* d_out_hidden,
    int M,
    int kv_pos,
    const StageA4GpuScratch& scratch,
    cudaStream_t stream,
    const int* d_kv_pos) {
  StageA4ForwardStats stats;
  const int H = cfg.hidden_dim;
  const int F = cfg.ffn_dim;
  const int n_heads = H / cfg.head_dim;

  if (M <= 0 || M > scratch.max_batch ||
      (d_kv_pos == nullptr && (kv_pos < 0 || kv_pos + M > scratch.max_seq)) ||
      static_cast<int>(layers.size()) < cfg.n_layers || n_heads * cfg.head_dim != H) {
    stats.cuda_status = cudaErrorInvalidValue;
    return stats;
  }

  stats.cuda_status = cudaMemcpyAsync(
      scratch.d_hidden_a, d_in_hidden, static_cast<size_t>(M) * H * sizeof(half),
      cudaMemcpyDeviceToDevice, stream);
  if (stats.cuda_status != cudaSuccess) return stats;

  half* d_cur = scratch.d_hidden_a;
  half* d_nxt = scratch.d_hidden_b;

  auto run_linear = [&](const StageA4LinearWeights& w, const half* d_x, half* d_y, bool use_3bpw) -> bool {
    Linear3BpwPolicy lp;
    lp.enabled = use_3bpw;
    lp.fused_gemv_max_m = cfg.fused_gemv_max_m;
    auto res = launch_linear_3bpw_or_toggle_off(
        cublas_handle, d_x, w.d_Wfp16_baseline, w.d_Wpack, w.d_Wscale, d_codebook_h2,
        scratch.d_droptank_fp16, d_y, M, w.N, w.K, lp, stream);
    stats.cuda_status = res.cuda_status;
    stats.cublas_status = res.cublas_status;
    if (res.cuda_status != cudaSuccess || res.cublas_status != CUBLAS_STATUS_SUCCESS) {
      return false;
    }
    if (std::strcmp(res.path_used, "fused_half2_shmem_gemv") == 0) {
      ++stats.fused_gemv_calls;
    } else if (std::strcmp(res.path_used, "droptank_dequant_tc") == 0) {
      ++stats.droptank_tc_calls;
    } else {
      ++stats.cublas_toggle_off_calls;
    }
    return true;
  };

  for (const auto& op : plan.ops) {
    const auto& layer = layers[static_cast<size_t>(op.layer_idx)];
    const bool sep_norm = cfg.enabled && cfg.rmsnorm_cfg.enabled;

    // Optional Stage a2 0x4 BLEND_INIT on Pass-2 entry
    if (op.run_blend_init && layer.d_blend_u_slots != nullptr && layer.d_blend_v_slots != nullptr) {
      stats.cuda_status = ingine::kernels::dense::launch_blend_init_rank4_fp16(
          d_cur, layer.d_blend_u_slots, layer.d_blend_v_slots, d_nxt, M, H,
          op.blend_slot, 0.25f, true, stream);
      if (stats.cuda_status != cudaSuccess) return stats;
      std::swap(d_cur, d_nxt);
    }

    // 1. Attention RMSNorm (Stage a1 depth slot: 0 on Pass-1, 1 on Pass-2)
    stats.cuda_status = ingine::kernels::dense::launch_loop_depth_rmsnorm_fp16(
        d_cur, layer.d_rmsnorm_attn_slots, scratch.d_norm, M, H,
        op.rmsnorm_depth_slot, 2, cfg.rmsnorm_cfg.eps, sep_norm, stream);
    if (stats.cuda_status != cudaSuccess) return stats;

    // 2. Optional Stage a3.2 WHT64 rotation (PTQ-only; Toggle-OFF bypasses cleanly)
    const half* d_attn_in = scratch.d_norm;
    if (op.use_wht64) {
      stats.cuda_status = ingine::kernels::dense::launch_wht64_fp16(
          scratch.d_norm, scratch.d_wht, M, H, true, stream);
      if (stats.cuda_status != cudaSuccess) return stats;
      d_attn_in = scratch.d_wht;
    }

    // 3. QKV Projection + KV Cache Append + Causal GQA Attention + O Projection
    //    INVARIANT: Pass-1 ALWAYS writes KV even when 0x1 SKIP_FFN_LEAF fires (0 KV holes!)
    if (!run_linear(layer.qkv, d_attn_in, scratch.d_qkv, op.use_3bpw)) return stats;
    const bool write_kv_now = (op.pass_idx == 0) && op.kv_write_required;
    stats.cuda_status = launch_kv_append_and_causal_gqa_fp16(
        scratch.d_qkv, layer.d_k_cache, layer.d_v_cache, scratch.d_attn_out,
        M, kv_pos, scratch.max_seq, H, n_heads, cfg.n_kv_heads, cfg.head_dim, write_kv_now,
        stream, d_kv_pos);
    if (stats.cuda_status != cudaSuccess) return stats;
    if (write_kv_now) {
      stats.kv_writes_executed += M;
    }

    if (!run_linear(layer.o, scratch.d_attn_out, scratch.d_proj_out, op.use_3bpw)) return stats;

    // Residual add after attention
    stats.cuda_status = launch_residual_add_fp16(d_cur, scratch.d_proj_out, d_nxt, M * H, stream);
    if (stats.cuda_status != cudaSuccess) return stats;
    std::swap(d_cur, d_nxt);

    // 4. Conditional FFN (0x1 SKIP_FFN_LEAF skips FFN ONLY on middle layers [2..n_layers-3]!)
    if (op.run_ffn) {
      stats.cuda_status = ingine::kernels::dense::launch_loop_depth_rmsnorm_fp16(
          d_cur, layer.d_rmsnorm_ffn_slots, scratch.d_norm, M, H,
          op.rmsnorm_depth_slot, 2, cfg.rmsnorm_cfg.eps, sep_norm, stream);
      if (stats.cuda_status != cudaSuccess) return stats;

      const half* d_ffn_in = scratch.d_norm;
      if (op.use_wht64) {
        stats.cuda_status = ingine::kernels::dense::launch_wht64_fp16(
            scratch.d_norm, scratch.d_wht, M, H, true, stream);
        if (stats.cuda_status != cudaSuccess) return stats;
        d_ffn_in = scratch.d_wht;
      }

      if (!run_linear(layer.gate, d_ffn_in, scratch.d_ffn_gate, op.use_3bpw)) return stats;
      if (!run_linear(layer.up, d_ffn_in, scratch.d_ffn_up, op.use_3bpw)) return stats;
      stats.cuda_status = launch_swiglu_fp16(scratch.d_ffn_gate, scratch.d_ffn_up, scratch.d_ffn_act, M * F, stream);
      if (stats.cuda_status != cudaSuccess) return stats;
      if (!run_linear(layer.down, scratch.d_ffn_act, scratch.d_proj_out, op.use_3bpw)) return stats;

      stats.cuda_status = launch_residual_add_fp16(d_cur, scratch.d_proj_out, d_nxt, M * H, stream);
      if (stats.cuda_status != cudaSuccess) return stats;
      std::swap(d_cur, d_nxt);
      ++stats.ffn_layers_executed;
    } else {
      ++stats.ffn_layers_skipped;
    }

    if (op.pass_idx == 1) {
      ++stats.loop2_layers_executed;
    }
  }

  stats.cuda_status = cudaMemcpyAsync(
      d_out_hidden, d_cur, static_cast<size_t>(M) * H * sizeof(half),
      cudaMemcpyDeviceToDevice, stream);
  return stats;
}

}  // namespace ingine::kernels::prefill
