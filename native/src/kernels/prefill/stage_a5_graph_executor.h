// SPDX-License-Identifier: Apache-2.0
// Phase 1 Alpha Stage a5: CUDA Graph Bucket Executor for Multi-Layer Decode (SM86/SM89/SM120).
//
// Eliminates per-layer kernel launch overhead across 8L/12L/32L Transformer stacks while enforcing
// fail-closed graph-bucket isolation across:
//   - Toggle-OFF (stock FP16 cuBLAS) vs Active Stage a5 3bpw
//   - Dynamic Collar ISA topologies (0x0 PASS, 0x1 SKIP_FFN_LEAF middle band, 0x4 BLEND_INIT loop-2)
//   - Dynamic Telescoping speculative burst sizes M (routing M <= arch_max_m Fused GEMV vs Drop-Tank TC)
//   - Dynamic sequence position *d_kv_pos updated via single async H2D copy -> ZERO graph re-capture!
//
// Built directly atop ingine::DecodeGraphDefinition & ingine::DecodeGraphExecutable
// (exposing exact topology_signature() node counts & hashes for verification).
#pragma once

#include <cstdint>
#include <functional>
#include <unordered_map>
#include <utility>
#include <vector>

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "core/decode_graph.h"
#include "kernels/prefill/stage_a4_multilayer_decode.h"

namespace ingine::kernels::prefill {

enum class StageA5CollarBucket : std::uint8_t {
  Pass0x0 = 0,
  MiddleSkip0x1 = 1,
  Loop2Blend0x4 = 2,
};

struct StageA5GraphBucketKey {
  bool stage_enabled = false;
  bool use_wht64 = false;
  int batch_tokens = 1;
  StageA5CollarBucket collar_bucket = StageA5CollarBucket::Pass0x0;
  int blend_slot = -1;

  bool operator==(const StageA5GraphBucketKey& o) const noexcept {
    return stage_enabled == o.stage_enabled && use_wht64 == o.use_wht64 &&
           batch_tokens == o.batch_tokens && collar_bucket == o.collar_bucket &&
           blend_slot == o.blend_slot;
  }
};

struct StageA5GraphBucketKeyHash {
  std::size_t operator()(const StageA5GraphBucketKey& k) const noexcept {
    std::uint64_t h = 1469598103934665603ULL;
    auto mix = [&](std::uint64_t v) { h = (h ^ v) * 1099511628211ULL; };
    mix(k.stage_enabled ? 1ULL : 0ULL);
    mix(k.use_wht64 ? 1ULL : 0ULL);
    mix(static_cast<std::uint64_t>(k.batch_tokens));
    mix(static_cast<std::uint64_t>(k.collar_bucket));
    mix(static_cast<std::uint64_t>(k.blend_slot + 2));
    return static_cast<std::size_t>(h);
  }
};

// Derives the exact fail-closed graph bucket key directly from a StageA4StepPlan so dynamic
// collar/spec topologies can NEVER collide on the wrong captured CUDA Graph executable.
StageA5GraphBucketKey derive_stage_a5_bucket_key(const ingine::phase1::StageA4StepPlan& plan) noexcept;

struct StageA5BucketInfo {
  std::size_t node_count = 0;
  std::uint64_t topology_hash = 0;
  std::uint64_t launch_count = 0;
};

class StageA5GraphBucketExecutor {
 public:
  StageA5GraphBucketExecutor();
  ~StageA5GraphBucketExecutor();

  StageA5GraphBucketExecutor(const StageA5GraphBucketExecutor&) = delete;
  StageA5GraphBucketExecutor& operator=(const StageA5GraphBucketExecutor&) = delete;

  // Binds fixed device input/output buffers and executes (capturing on first sight of a bucket key,
  // replaying via cudaGraphLaunch on all subsequent calls across ANY kv_pos!).
  // Caller MUST copy input activations into `d_in_hidden` prior to calling execute().
  cudaError_t execute(
      cublasHandle_t cublas_handle,
      cudaStream_t stream,
      const ingine::phase1::StageA4DecodeConfig& cfg,
      const ingine::phase1::StageA4StepPlan& plan,
      const std::vector<StageA4GpuLayer>& layers,
      const half2* d_codebook_h2,
      const half* d_in_hidden,
      half* d_out_hidden,
      int kv_pos,
      const StageA4GpuScratch& scratch);

  bool has_bucket(const StageA5GraphBucketKey& key) const noexcept;
  StageA5BucketInfo bucket_info(const StageA5GraphBucketKey& key) const noexcept;
  std::size_t total_buckets_captured() const noexcept { return buckets_.size(); }
  std::uint64_t total_graph_captures() const noexcept { return total_captures_; }
  std::uint64_t total_graph_replays() const noexcept { return total_replays_; }

  void reset();

 private:
  struct CapturedBucket {
    ingine::DecodeGraphDefinition def;
    ingine::DecodeGraphExecutable exec;
    StageA5BucketInfo info;
  };

  int* d_kv_pos_ = nullptr;
  std::unordered_map<StageA5GraphBucketKey, CapturedBucket, StageA5GraphBucketKeyHash> buckets_;
  std::uint64_t total_captures_ = 0;
  std::uint64_t total_replays_ = 0;
};

}  // namespace ingine::kernels::prefill
