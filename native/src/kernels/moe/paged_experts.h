// GPU-side Paged Experts kernels: zero-sync LRU decide, multi-tensor direct-read UVA gather,
// narrow-grid next-layer router logit prediction, and warp-parallel next-layer pre-copy planner.
//
// Attribution:
//   Design inspired by and attributed to SGLang Paged Experts (Jan Schalkamp, Xiaoyu Zhang &
//   SGLang Team, Dec 2, 2026; https://www.lmsys.org/blog/2026-12-02-paged-experts/ and
//   sgl-project/sglang#51279, Apache License 2.0). Implemented natively for Atlas3DSS/atlas-ingine
//   with native Inkling sigmoid+bias routing and CUDA-graph capture compatibility.
#pragma once

#include "core/act.h"
#include "core/gpu_compat.h"

#include <cstdint>

namespace ingine::kernels::moe {

inline constexpr int kMaxPagedTensors = 8;

// Device-side descriptor of up to kMaxPagedTensors paged tensors belonging to one MoE layer.
// Passed by value into paged_experts_gather so zero extra device pointer tables are required.
struct PagedTensorTable {
  std::uint64_t host_ptrs[kMaxPagedTensors]{};
  std::uint64_t gpu_ptrs[kMaxPagedTensors]{};
  std::int64_t row_bytes[kMaxPagedTensors]{};
  int count = 0;
};

// GPU-side LRU residency decision for one MoE decode slice of T routed (token, k) entries (T <= K <= E <= 1024).
// Advances `step[0]` on the device, marks all resident step experts with `now`, evicts LRU slots
// not needed by this step, writes page-in plan `(src[0..*count), dst[0..*count), count[0])`,
// writes remapped GPU slot indices `run_ids[0..T)` (0 for negative padding), and optionally
// accumulates `[routed_hits, routed_misses, demand_copies]` in `stats[3]` (nullable).
// Zero host synchronization; 100% CUDA-graph capturable.
void paged_experts_decide(const std::int32_t* topk, int T, int E, int K, std::int64_t* step,
                          std::int32_t* slot_expert, std::int32_t* expert_slot, std::int64_t* slot_lastuse,
                          std::int32_t* src, std::int32_t* dst, std::int32_t* count, std::int32_t* run_ids,
                          std::uint64_t* stats, cudaStream_t stream);

// Direct-read UVA copy of all P paged tensors for `n = *count` planned experts (`src[j] -> dst[j]`).
// Reads `*count` directly from device memory so replayed CUDA graphs move exactly the dynamic count
// chosen by decide or precopy_plan. `blocks` controls SM occupancy (e.g. 128 for demand gather on
// main stream; narrow <=32 blocks for overlapped pre-copy on side stream).
void paged_experts_gather(const PagedTensorTable& table, const std::int32_t* src, const std::int32_t* dst,
                          const std::int32_t* count, int blocks, cudaStream_t stream);

// Compact narrow-grid router GEMV on the pre-copy side stream: logits_out[e] = dot(x[0..H), router_w[e, 0..H)).
// Supports ActT (BF16/FP16) activations and BF16/ActT router weights `[E, H]`.
void paged_experts_predict_logits(const ActT* x, const ActT* router_w, int E, int H, float* logits_out,
                                  int blocks, cudaStream_t stream);

// Warp-parallel next-layer pre-copy planner (1 block, <= 1024 experts).
// routing_mode: 0 = SigmoidBias (Inkling native: sigmoid(logit) + bias), 1 = Softmax (SGLang #51279).
// Protects all predicted top-k slots from eviction, assigns up to `max_copies` missing predicted experts
// into LRU slots, updates residency tables + `last[K]`/`last_stamp[0]` + `counts[4]` = [planned, used, wasted, skipped].
void paged_experts_precopy_plan(const float* logits, const float* bias, int routing_mode, int top_k, float margin,
                                int max_copies, int E, int K, const std::int64_t* step, std::int32_t* slot_expert,
                                std::int32_t* expert_slot, std::int64_t* slot_lastuse, std::int32_t* src,
                                std::int32_t* dst, std::int32_t* count, std::int32_t* last, std::int64_t* last_stamp,
                                std::uint64_t* counts, cudaStream_t stream);

// Test helper: busy-wait `cycles` GPU clock ticks on `stream` to stress-test side-stream fork/join ordering.
void paged_experts_sleep_cycles(std::uint64_t cycles, cudaStream_t stream);

}  // namespace ingine::kernels::moe
