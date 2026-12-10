// Attention core of one layer visit for M = 1..8 consecutive decode tokens (the PyTorch extension's kernel ported
// to a raw-pointer launcher; contract in native/KERNELS.md, area `attn`): q/rel post-processing, key/value convs +
// state update, KV cache write, split-K attention with relative bias, sink and output gate, in one kernel.
// Always launched with programmatic dependent launch (as the Python binding does); graph capturable.
#pragma once

#include "core/act.h"
#include "core/gpu_compat.h"

#include <cstddef>
#include <cstdint>

namespace ingine::kernels::attn {

struct DecodeArgs {
  const float* proj = nullptr;  // fp32 [M, R]: R = 8600 (sliding) or 8664 (full), SEG order
  int M = 1;                    // 1..8
  const float* q_scale = nullptr;   // fp32 [24, 128]
  const float* r_scale = nullptr;   // fp32 [24, 16]
  const float* rel_proj = nullptr;  // fp32 [16, 1024]
  const float* k_conv = nullptr;    // sliding: fp32 [1024, 4] (conv1d order); full: k_static [4, 1024] by lag
  const float* v_conv = nullptr;
  float* conv_k_state = nullptr;    // fp32 [3, 1024]
  float* conv_v_state = nullptr;
  void* k_cache = nullptr;          // [rows, 8, 128] bf16/fp8, or [rows, 576] u8 Q4_0 (full layers only)
  void* v_cache = nullptr;
  void* const* k_pages = nullptr;   // optional [num_pages] Q4_0 K page pointers (full Q4 only)
  void* const* v_pages = nullptr;   // optional [num_pages] Q4_0 V page pointers (full Q4 only)
  int page_shift = 0;               // log2(page_tokens), e.g. 12 for 4096 tokens/page
  bool cache_fp8 = false;
  bool cache_q4 = false;
  std::int64_t cache_rows = 0;      // 1024 (sliding) or max_ctx (full), at most 2^30
  std::int64_t* kpos = nullptr;     // sliding: int64 [1024] slot positions (-1 = empty); full: unused
  const std::int64_t* pos = nullptr;  // int64 device, pos[0] = position of the first token
  int window = 0;                   // 1024 (sliding ring) or 0 (full layer, linear cache)
  bool log_scaling = false;         // full layers: q, rel *= tau(p)
  void* workspace = nullptr;        // workspace_bytes(M) bytes, zeroed once at allocation
  std::size_t workspace_size = 0;
  ActT* out = nullptr;     // bf16 [M, 3072]
  // Optional causal per-16-token-page thermal attention heat accumulator (full layers only; nullptr = off).
  float* thermal_heat = nullptr;
  int thermal_max_pages = 0;
  // Optional compacted-cache offset (full layers only, default 0): logical_pos = *pos, physical active length =
  // *pos - full_active_offset. Keeps tau(logical_pos) exact while reading/writing compacted physical KV rows.
  std::int64_t full_active_offset = 0;
  // Evaluate tau(p) with the position held exactly in FP64 (kernels/common/log_scale_tau.h). Off by default:
  // the FP32 form is the reference for every existing output, and the two differ by at most 1 ulp of tau.
  bool tau_fp64 = false;
};

// Bytes of workspace attn_decode needs for up to max_m tokens: a counter (zero the workspace once; the
// kernel resets the counter itself) and the split partials. One workspace serves every layer of a
// stream-ordered decode step.
std::size_t workspace_bytes(int max_m);

// How many of the kernel's 16-block clusters (one per KV head, 8 per call) fit on the GPU at once.
int max_active_clusters(int M, int window);

void attn_decode(const DecodeArgs& a, cudaStream_t stream);

}  // namespace ingine::kernels::attn
