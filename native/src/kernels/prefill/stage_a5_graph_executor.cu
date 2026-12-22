// SPDX-License-Identifier: Apache-2.0
#include "kernels/prefill/stage_a5_graph_executor.h"

#include <stdexcept>

namespace ingine::kernels::prefill {

StageA5GraphBucketKey derive_stage_a5_bucket_key(const ingine::phase1::StageA4StepPlan& plan) noexcept {
  StageA5GraphBucketKey key;
  key.stage_enabled = plan.stage_a4_active;
  key.batch_tokens = plan.batch_tokens;
  key.use_wht64 = (!plan.ops.empty()) && plan.ops[0].use_wht64;
  key.blend_slot = -1;
  if (plan.pass2_loop_layers > 0) {
    key.collar_bucket = StageA5CollarBucket::Loop2Blend0x4;
    for (const auto& op : plan.ops) {
      if (op.run_blend_init) {
        key.blend_slot = op.blend_slot;
        break;
      }
    }
  } else if (plan.pass1_ffn_skipped > 0) {
    key.collar_bucket = StageA5CollarBucket::MiddleSkip0x1;
  } else {
    key.collar_bucket = StageA5CollarBucket::Pass0x0;
  }
  return key;
}

StageA5GraphBucketExecutor::StageA5GraphBucketExecutor() {
  cudaError_t st = cudaMalloc(&d_kv_pos_, sizeof(int));
  if (st != cudaSuccess) {
    throw std::runtime_error(std::string("StageA5GraphBucketExecutor cudaMalloc failed: ") +
                             cudaGetErrorString(st));
  }
}

StageA5GraphBucketExecutor::~StageA5GraphBucketExecutor() {
  reset();
  if (d_kv_pos_ != nullptr) {
    cudaFree(d_kv_pos_);
    d_kv_pos_ = nullptr;
  }
}

void StageA5GraphBucketExecutor::reset() {
  buckets_.clear();
  total_captures_ = 0;
  total_replays_ = 0;
}

bool StageA5GraphBucketExecutor::has_bucket(const StageA5GraphBucketKey& key) const noexcept {
  return buckets_.find(key) != buckets_.end();
}

StageA5BucketInfo StageA5GraphBucketExecutor::bucket_info(const StageA5GraphBucketKey& key) const noexcept {
  auto it = buckets_.find(key);
  if (it == buckets_.end()) return {};
  return it->second.info;
}

cudaError_t StageA5GraphBucketExecutor::execute(
    cublasHandle_t cublas_handle,
    cudaStream_t stream,
    const ingine::phase1::StageA4DecodeConfig& cfg,
    const ingine::phase1::StageA4StepPlan& plan,
    const std::vector<StageA4GpuLayer>& layers,
    const half2* d_codebook_h2,
    const half* d_in_hidden,
    half* d_out_hidden,
    int kv_pos,
    const StageA4GpuScratch& scratch) {
  if (stream == nullptr || kv_pos < 0 || kv_pos + plan.batch_tokens > scratch.max_seq) {
    return cudaErrorInvalidValue;
  }

  cublasStatus_t bst = cublasSetStream(cublas_handle, stream);
  if (bst != CUBLAS_STATUS_SUCCESS) return cudaErrorUnknown;

  // Update dynamic sequence position on device before capture or graph launch.
  cudaError_t st = cudaMemcpyAsync(d_kv_pos_, &kv_pos, sizeof(int), cudaMemcpyHostToDevice, stream);
  if (st != cudaSuccess) return st;

  const StageA5GraphBucketKey key = derive_stage_a5_bucket_key(plan);
  auto it = buckets_.find(key);
  if (it == buckets_.end()) {
    // 1. Warmup run outside capture so cuBLAS initializes internal heuristic/workspace state
    //    (prevents cudaStreamCaptureUnsupported during cuBLAS GEMM capture!).
    auto warm = launch_stage_a4_multilayer_forward(
        cublas_handle, cfg, plan, layers, d_codebook_h2, d_in_hidden, d_out_hidden,
        plan.batch_tokens, kv_pos, scratch, stream, d_kv_pos_);
    if (warm.cuda_status != cudaSuccess) return warm.cuda_status;
    if (warm.cublas_status != CUBLAS_STATUS_SUCCESS) return cudaErrorUnknown;
    st = cudaStreamSynchronize(stream);
    if (st != cudaSuccess) return st;

    // 2. Capture exact multi-layer topology using ingine::DecodeGraphDefinition!
    CapturedBucket bucket;
    cudaError_t cap_err = cudaSuccess;
    cublasStatus_t cap_berr = CUBLAS_STATUS_SUCCESS;
    bucket.def.capture(stream, [&]() {
      auto res = launch_stage_a4_multilayer_forward(
          cublas_handle, cfg, plan, layers, d_codebook_h2, d_in_hidden, d_out_hidden,
          plan.batch_tokens, kv_pos, scratch, stream, d_kv_pos_);
      cap_err = res.cuda_status;
      cap_berr = res.cublas_status;
    });
    if (cap_err != cudaSuccess) return cap_err;
    if (cap_berr != CUBLAS_STATUS_SUCCESS) return cudaErrorUnknown;

    const auto [nodes, hash] = bucket.def.topology_signature();
    bucket.exec.instantiate(bucket.def);
    bucket.exec.upload(stream);
    bucket.info.node_count = nodes;
    bucket.info.topology_hash = hash;
    bucket.info.launch_count = 0;

    auto [ins_it, ok] = buckets_.emplace(key, std::move(bucket));
    (void)ok;
    it = ins_it;
    ++total_captures_;
    // Note: warmup already computed exact outputs for this call; still replay once cleanly
    // so the caller sees bit-identical graph-executed output!
  }

  it->second.exec.launch(stream);
  ++it->second.info.launch_count;
  ++total_replays_;
  return cudaGetLastError();
}

}  // namespace ingine::kernels::prefill
