#include "backends/qwen4exp/qwen4exp_gpu.h"
#include "backends/qwen4exp/qwen4exp_cpu_ops.h"
#include "backends/qwen4exp/qwen4exp_cuda_ops.h"
#include "backends/qwen4exp/qwen4exp_elastic_safetensors.h"
#include "core/device.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <fstream>
#include <sys/stat.h>
#include <unistd.h>
#include <initializer_list>
#include <limits>
#include <list>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace ingine::backends::qwen4exp {
namespace {

using ingine::model::ActivationDtype;
using ingine::model::AdmissionEstimate;
using ingine::model::BackendCapabilities;
using ingine::model::BackendRegistration;
using ingine::model::BackendRegistry;
using ingine::model::BackendRequest;
using ingine::model::BackendSession;
using ingine::model::BackendStateIdentity;
using ingine::model::GenerateStats;
using ingine::model::LogitCallback;
using ingine::model::LogitStep;
using ingine::model::ModelBackend;
using ingine::model::ModelFamily;
using ingine::model::PrefillCallback;
using ingine::model::PrefixCacheStats;
using ingine::model::Prompt;
using ingine::model::ResidencyReport;
using ingine::model::Reuse;
using ingine::model::RuntimeOptions;
using ingine::model::Sampling;

bool env_flag_truthy(const char* name) {
  const char* v = std::getenv(name);
  if (!v || !*v) return false;
  std::string s(v);
  for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return s == "1" || s == "true" || s == "yes" || s == "on";
}

std::unordered_set<int> parse_env_int_set(const char* name) {
  std::unordered_set<int> out;
  const char* v = std::getenv(name);
  if (!v || !*v) return out;
  const std::string s(v);
  std::size_t pos = 0;
  while (pos < s.size()) {
    std::size_t comma = s.find(',', pos);
    if (comma == std::string::npos) comma = s.size();
    std::string tok = s.substr(pos, comma - pos);
    const std::size_t b = tok.find_first_not_of(" \t\r\n");
    if (b != std::string::npos) {
      const std::size_t e = tok.find_last_not_of(" \t\r\n");
      tok = tok.substr(b, e - b + 1);
      try {
        std::size_t idx = 0;
        const int val = std::stoi(tok, &idx, 10);
        if (idx == tok.size()) out.insert(val);
      } catch (...) {
      }
    }
    if (comma == s.size()) break;
    pos = comma + 1;
  }
  return out;
}

// RAII guard restoring the thread-local active CUDA device on scope exit so multi-GPU PP stages never leak device
// selection into co-resident models (e.g. Inkling-2-Mini on GPU 0 in Tandem Array Mode).
struct ScopedCudaDevice {
  int prev = -1;
  explicit ScopedCudaDevice(int target) {
    if (cudaGetDevice(&prev) != cudaSuccess) prev = -1;
    if (target >= 0 && target != prev) CUDA_CHECK(cudaSetDevice(target));
  }
  ~ScopedCudaDevice() {
    if (prev >= 0) (void)cudaSetDevice(prev);
  }
  ScopedCudaDevice(const ScopedCudaDevice&) = delete;
  ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;
};

struct DevBuf {
  void* p = nullptr;
  std::size_t bytes = 0;
  int dev = -1;
  DevBuf() = default;
  explicit DevBuf(std::size_t b) : bytes(b) {
    if (bytes > 0) {
      CUDA_CHECK(cudaGetDevice(&dev));
      CUDA_CHECK(cudaMalloc(&p, bytes));
    }
  }
  ~DevBuf() { reset(); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  DevBuf(DevBuf&& o) noexcept : p(o.p), bytes(o.bytes), dev(o.dev) {
    o.p = nullptr;
    o.bytes = 0;
    o.dev = -1;
  }
  DevBuf& operator=(DevBuf&& o) noexcept {
    if (this != &o) {
      reset();
      p = o.p;
      bytes = o.bytes;
      dev = o.dev;
      o.p = nullptr;
      o.bytes = 0;
      o.dev = -1;
    }
    return *this;
  }
  void reset() noexcept {
    if (p) {
      cudaFree(p);
      p = nullptr;
      bytes = 0;
      dev = -1;
    }
  }
  void zero(cudaStream_t stream) {
    if (p && bytes > 0) CUDA_CHECK(cudaMemsetAsync(p, 0, bytes, stream));
  }
  float* f32() noexcept { return static_cast<float*>(p); }
  const float* f32() const noexcept { return static_cast<const float*>(p); }
  __half* f16() noexcept { return static_cast<__half*>(p); }
  const __half* f16() const noexcept { return static_cast<const __half*>(p); }
  __nv_bfloat16* bf16() noexcept { return static_cast<__nv_bfloat16*>(p); }
  const __nv_bfloat16* bf16() const noexcept { return static_cast<const __nv_bfloat16*>(p); }
  std::uint8_t* u8() noexcept { return static_cast<std::uint8_t*>(p); }
  const std::uint8_t* u8() const noexcept { return static_cast<const std::uint8_t*>(p); }
  std::int32_t* i32() noexcept { return static_cast<std::int32_t*>(p); }
  std::int64_t* i64() noexcept { return static_cast<std::int64_t*>(p); }
};

void ensure_dev_buf(DevBuf& buf, std::size_t need_bytes, cudaStream_t stream) {
  if (buf.bytes >= need_bytes) return;
  if (buf.p != nullptr && stream != nullptr) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  buf.reset();
  buf = DevBuf(need_bytes);
}

__global__ void gather_rows_f32_kernel(const float* __restrict__ src, const std::int32_t* __restrict__ src_rows,
                                       float* __restrict__ dst, int count, int cols) {
  const int r = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= count || c >= cols) return;
  const int sr = src_rows[r];
  dst[static_cast<std::size_t>(r) * cols + c] = src[static_cast<std::size_t>(sr) * cols + c];
}

__global__ void scatter_rows_f32_kernel(const float* __restrict__ src, const std::int32_t* __restrict__ dst_rows,
                                        float* __restrict__ dst, int count, int cols) {
  const int r = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= count || c >= cols) return;
  const int dr = dst_rows[r];
  dst[static_cast<std::size_t>(dr) * cols + c] = src[static_cast<std::size_t>(r) * cols + c];
}

__global__ void fill_iota_i64_kernel(std::int64_t* __restrict__ dst, std::int64_t start_val, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) dst[i] = start_val + static_cast<std::int64_t>(i);
}

struct DevQuantWeight {
  enum class Kind : std::uint8_t { Ggml = 0, Fp8 = 1, Nvfp4 = 2, Atlas3 = 3, Atlas2 = 4, Fp8Block128 = 5 };
  Kind kind = Kind::Ggml;
  DevBuf buf;
  DevBuf scales;
  float scale = 1.0f;
  std::uint32_t type_id = 0;
  int in_features = 0;
  int out_features = 0;
  int block_n = 128;
  int block_k = 128;
};

struct DevLayerWeights {
  int stage_idx = 0;
  bool is_linear = true;
  bool has_ple = false;
  bool has_qsa = false;

  // Hyper-Connections
  DevBuf hc_attn_norm, hc_ffn_norm;
  DevQuantWeight hc_attn_down, hc_attn_up, hc_attn_inject;
  DevQuantWeight hc_ffn_down, hc_ffn_up, hc_ffn_inject;

  // PLE (layer 1)
  DevBuf ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;
  DevQuantWeight ple_key, ple_value;

  // LinearAttention (GDN)
  DevQuantWeight attn_qkv, attn_gate, ssm_alpha, ssm_beta, ssm_out;
  DevBuf ssm_conv1d, ssm_dt_bias, ssm_a, ssm_norm;

  // FullAttention + QSA
  DevQuantWeight attn_q, attn_k, attn_v, attn_output;
  DevBuf attn_q_norm, attn_k_norm;
  DevQuantWeight idx_q_proj, idx_k_proj;
  DevBuf idx_q_norm, idx_k_norm;

  // MoE router + shared expert
  DevQuantWeight ffn_gate_inp;
  DevBuf ffn_gate_inp_shexp;
  DevQuantWeight ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;

  // Routed MoE experts metadata (GGUF, Atlas-Elastic, or native HF 128x128 block-FP8) + optional resident VRAM tensors
  bool elastic_moe = false;
  bool fp8_block_moe = false;
  int fp8_block_n = 128;
  int fp8_block_k = 128;
  ElasticWeightFormat gate_moe_fmt = ElasticWeightFormat::Nvfp4;
  ElasticWeightFormat up_moe_fmt = ElasticWeightFormat::Nvfp4;
  ElasticWeightFormat down_moe_fmt = ElasticWeightFormat::Nvfp4;
  const GgufTensorEntry* gate_exps_entry = nullptr;
  const GgufTensorEntry* up_exps_entry = nullptr;
  const GgufTensorEntry* down_exps_entry = nullptr;
  const SafetensorsEntry* e_gate_w = nullptr;
  const SafetensorsEntry* e_gate_s = nullptr;
  const SafetensorsEntry* e_up_w = nullptr;
  const SafetensorsEntry* e_up_s = nullptr;
  const SafetensorsEntry* e_down_w = nullptr;
  const SafetensorsEntry* e_down_s = nullptr;
  std::vector<const SafetensorsEntry*> e_gate_w_vec;
  std::vector<const SafetensorsEntry*> e_gate_s_vec;
  std::vector<const SafetensorsEntry*> e_up_w_vec;
  std::vector<const SafetensorsEntry*> e_up_s_vec;
  std::vector<const SafetensorsEntry*> e_down_w_vec;
  std::vector<const SafetensorsEntry*> e_down_s_vec;
  DevBuf gate_exps_dev;
  DevBuf up_exps_dev;
  DevBuf down_exps_dev;
  DevBuf gate_exps_scales_dev;
  DevBuf up_exps_scales_dev;
  DevBuf down_exps_scales_dev;
  // Device-resident per-expert outer scale2 [expert_count] for zero-sync fused Top-K Elastic MoE.
  DevBuf gate_scale2_dev;
  DevBuf up_scale2_dev;
  DevBuf down_scale2_dev;
  std::size_t gate_exp_bytes = 0;
  std::size_t up_exp_bytes = 0;
  std::size_t down_exp_bytes = 0;
  std::size_t gate_code_bytes = 0, gate_scale_bytes = 0, gate_scale_off = 0, gate_scale_elems = 0;
  std::size_t up_code_bytes = 0, up_scale_bytes = 0, up_scale_off = 0, up_scale_elems = 0;
  std::size_t down_code_bytes = 0, down_scale_bytes = 0, down_scale_off = 0, down_scale_elems = 0;
  std::vector<float> gate_scale2, up_scale2, down_scale2;
};

// Direct-mapped / LRU GPU cache for quantized routed MoE experts (key = (layer << 16) | expert_id).
class GpuExpertLruCache {
 public:
  static constexpr int kStagingRing = 8;

  void init(std::size_t max_slots, std::size_t max_gate_bytes, std::size_t max_up_bytes, std::size_t max_down_bytes) {
    slot_stride_ = max_gate_bytes + max_up_bytes + max_down_bytes;
    gate_off_ = 0;
    up_off_ = max_gate_bytes;
    down_off_ = max_gate_bytes + max_up_bytes;
    capacity_ = max_slots;
    if (capacity_ > 0 && slot_stride_ > 0) {
      pool_ = DevBuf(capacity_ * slot_stride_);
      CUDA_CHECK(cudaMallocHost(&pinned_staging_, static_cast<std::size_t>(kStagingRing) * slot_stride_));
      for (int i = 0; i < kStagingRing; ++i) {
        CUDA_CHECK(cudaEventCreateWithFlags(&stage_done_[i], cudaEventDisableTiming));
        stage_inflight_[i] = false;
      }
      stage_cursor_ = 0;
    }
  }

  ~GpuExpertLruCache() {
    for (int i = 0; i < kStagingRing; ++i) {
      if (stage_done_[i]) {
        (void)cudaEventDestroy(stage_done_[i]);
        stage_done_[i] = nullptr;
      }
      stage_inflight_[i] = false;
    }
    if (pinned_staging_) {
      cudaFreeHost(pinned_staging_);
      pinned_staging_ = nullptr;
    }
  }

  GpuExpertLruCache() = default;
  GpuExpertLruCache(const GpuExpertLruCache&) = delete;
  GpuExpertLruCache& operator=(const GpuExpertLruCache&) = delete;

  struct ExpertPtrs {
    const void* gate = nullptr;
    const void* up = nullptr;
    const void* down = nullptr;
  };

  ExpertPtrs fetch(const Qwen4ExpGgufSet& gguf, int layer_idx, int expert_id, const DevLayerWeights& L,
                   cudaStream_t stream) {
    const std::uint64_t key = (static_cast<std::uint64_t>(layer_idx) << 16) | static_cast<std::uint64_t>(expert_id);
    if (const auto it = map_.find(key); it != map_.end()) {
      ++hits_;
      lru_.splice(lru_.begin(), lru_, it->second.lru_it);
      return slot_ptrs(it->second.slot);
    }
    ++misses_;

    std::size_t slot = 0;
    if (used_ < capacity_) {
      slot = used_++;
      lru_.push_front(key);
    } else {
      const std::uint64_t evict_key = lru_.back();
      lru_.pop_back();
      slot = map_.at(evict_key).slot;
      map_.erase(evict_key);
      lru_.push_front(key);
    }
    map_.emplace(key, Entry{slot, lru_.begin()});

    const auto ff_e = static_cast<std::uint64_t>(L.gate_exps_entry->dims[1]);
    const auto H = static_cast<std::uint64_t>(L.down_exps_entry->dims[1]);
    gguf.read_tensor_rows_raw(*L.gate_exps_entry, static_cast<std::uint64_t>(expert_id) * ff_e, ff_e,
                              std::span<std::uint8_t>(pinned_staging_ + gate_off_, L.gate_exp_bytes));
    gguf.read_tensor_rows_raw(*L.up_exps_entry, static_cast<std::uint64_t>(expert_id) * ff_e, ff_e,
                              std::span<std::uint8_t>(pinned_staging_ + up_off_, L.up_exp_bytes));
    gguf.read_tensor_rows_raw(*L.down_exps_entry, static_cast<std::uint64_t>(expert_id) * H, H,
                              std::span<std::uint8_t>(pinned_staging_ + down_off_, L.down_exp_bytes));

    std::uint8_t* dst = pool_.u8() + slot * slot_stride_;
    CUDA_CHECK(cudaMemcpyAsync(dst + gate_off_, pinned_staging_ + gate_off_, L.gate_exp_bytes, cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(dst + up_off_, pinned_staging_ + up_off_, L.up_exp_bytes, cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(dst + down_off_, pinned_staging_ + down_off_, L.down_exp_bytes, cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return slot_ptrs(slot);
  }

  ExpertPtrs fetch_elastic(const Qwen4ExpElasticSet& eset, int layer_idx, int expert_id, const DevLayerWeights& L,
                           cudaStream_t stream) {
    const std::uint64_t key = (static_cast<std::uint64_t>(layer_idx) << 16) | static_cast<std::uint64_t>(expert_id);
    if (const auto it = map_.find(key); it != map_.end()) {
      ++hits_;
      lru_.splice(lru_.begin(), lru_, it->second.lru_it);
      return slot_ptrs(it->second.slot);
    }
    ++misses_;

    std::size_t slot = 0;
    if (used_ < capacity_) {
      slot = used_++;
      lru_.push_front(key);
    } else {
      const std::uint64_t evict_key = lru_.back();
      lru_.pop_back();
      slot = map_.at(evict_key).slot;
      map_.erase(evict_key);
      lru_.push_front(key);
    }
    map_.emplace(key, Entry{slot, lru_.begin()});

    const auto e = static_cast<std::uint64_t>(expert_id);
    eset.read_tensor_bytes(*L.e_gate_w, e * L.gate_code_bytes,
                           std::span<std::uint8_t>(pinned_staging_ + gate_off_, L.gate_code_bytes));
    eset.read_tensor_bytes(*L.e_gate_s, e * L.gate_scale_bytes,
                           std::span<std::uint8_t>(pinned_staging_ + gate_off_ + L.gate_code_bytes, L.gate_scale_bytes));
    eset.read_tensor_bytes(*L.e_up_w, e * L.up_code_bytes,
                           std::span<std::uint8_t>(pinned_staging_ + up_off_, L.up_code_bytes));
    eset.read_tensor_bytes(*L.e_up_s, e * L.up_scale_bytes,
                           std::span<std::uint8_t>(pinned_staging_ + up_off_ + L.up_code_bytes, L.up_scale_bytes));
    eset.read_tensor_bytes(*L.e_down_w, e * L.down_code_bytes,
                           std::span<std::uint8_t>(pinned_staging_ + down_off_, L.down_code_bytes));
    eset.read_tensor_bytes(*L.e_down_s, e * L.down_scale_bytes,
                           std::span<std::uint8_t>(pinned_staging_ + down_off_ + L.down_code_bytes, L.down_scale_bytes));

    std::uint8_t* dst = pool_.u8() + slot * slot_stride_;
    CUDA_CHECK(cudaMemcpyAsync(dst + gate_off_, pinned_staging_ + gate_off_, L.gate_exp_bytes, cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(dst + up_off_, pinned_staging_ + up_off_, L.up_exp_bytes, cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(dst + down_off_, pinned_staging_ + down_off_, L.down_exp_bytes, cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return slot_ptrs(slot);
  }

  ExpertPtrs fetch_fp8_block(const Qwen4ExpElasticSet& eset, int layer_idx, int expert_id, const DevLayerWeights& L,
                             cudaStream_t stream) {
    const std::uint64_t key = (static_cast<std::uint64_t>(layer_idx) << 16) | static_cast<std::uint64_t>(expert_id);
    if (const auto it = map_.find(key); it != map_.end()) {
      ++hits_;
      if (it->second.in_lru) lru_.splice(lru_.begin(), lru_, it->second.lru_it);
      return slot_ptrs(it->second.slot);
    }
    ++misses_;

    // Belady-safe pinned prefix: when cache holds >512 experts, permanently pin the first
    // (capacity_ - 256) slots so cyclic 40-layer sweeps retain ~80% VRAM residency instead of 0%.
    const std::size_t pin_slots = (capacity_ > 512u) ? (capacity_ - 256u) : 0u;
    std::size_t slot = 0;
    bool put_in_lru = true;
    if (used_ < capacity_) {
      slot = used_++;
      put_in_lru = (slot >= pin_slots);
      if (put_in_lru) lru_.push_front(key);
    } else {
      const std::uint64_t evict_key = lru_.back();
      lru_.pop_back();
      slot = map_.at(evict_key).slot;
      map_.erase(evict_key);
      lru_.push_front(key);
    }
    map_.emplace(key, Entry{slot, put_in_lru ? lru_.begin() : lru_.end(), put_in_lru});

    const int r = stage_cursor_;
    stage_cursor_ = (stage_cursor_ + 1) % kStagingRing;
    if (stage_inflight_[r]) {
      CUDA_CHECK(cudaEventSynchronize(stage_done_[r]));
      stage_inflight_[r] = false;
    }
    std::uint8_t* stg = pinned_staging_ + static_cast<std::size_t>(r) * slot_stride_;

    const auto eu = static_cast<std::size_t>(expert_id);
    auto load_fp8_part = [&](const std::vector<const SafetensorsEntry*>& w_vec,
                             const std::vector<const SafetensorsEntry*>& s_vec, const SafetensorsEntry* w_3d,
                             const SafetensorsEntry* s_3d, std::size_t off, std::size_t code_b, std::size_t scale_off,
                             std::size_t scale_b, std::size_t scale_elems) {
      if (!w_vec.empty()) {
        eset.read_tensor_bytes(*w_vec[eu], 0, std::span<std::uint8_t>(stg + off, code_b));
        const auto sc = eset.read_tensor_f32(*s_vec[eu]);
        if (sc.size() != scale_elems) {
          throw std::runtime_error("GpuExpertLruCache::fetch_fp8_block: per-expert scale count mismatch");
        }
        std::memcpy(stg + off + scale_off, sc.data(), scale_b);
      } else {
        eset.read_tensor_bytes(*w_3d, static_cast<std::uint64_t>(eu) * code_b,
                               std::span<std::uint8_t>(stg + off, code_b));
        if (s_3d->dtype == "F32") {
          eset.read_tensor_bytes(*s_3d, static_cast<std::uint64_t>(eu) * scale_b,
                                 std::span<std::uint8_t>(stg + off + scale_off, scale_b));
        } else {
          std::vector<std::uint8_t> raw_bf16(scale_elems * 2u);
          eset.read_tensor_bytes(*s_3d, static_cast<std::uint64_t>(eu) * raw_bf16.size(), raw_bf16);
          auto* dst_f = reinterpret_cast<float*>(stg + off + scale_off);
          for (std::size_t i = 0; i < scale_elems; ++i) {
            std::uint16_t b = 0;
            std::memcpy(&b, raw_bf16.data() + i * 2u, 2u);
            const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
            std::memcpy(dst_f + i, &u, sizeof(float));
          }
        }
      }
    };

    load_fp8_part(L.e_gate_w_vec, L.e_gate_s_vec, L.e_gate_w, L.e_gate_s, gate_off_, L.gate_code_bytes,
                  L.gate_scale_off, L.gate_scale_bytes, L.gate_scale_elems);
    load_fp8_part(L.e_up_w_vec, L.e_up_s_vec, L.e_up_w, L.e_up_s, up_off_, L.up_code_bytes, L.up_scale_off,
                  L.up_scale_bytes, L.up_scale_elems);
    load_fp8_part(L.e_down_w_vec, L.e_down_s_vec, L.e_down_w, L.e_down_s, down_off_, L.down_code_bytes,
                  L.down_scale_off, L.down_scale_bytes, L.down_scale_elems);

    std::uint8_t* dst = pool_.u8() + slot * slot_stride_;
    CUDA_CHECK(cudaMemcpyAsync(dst, stg, slot_stride_, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaEventRecord(stage_done_[r], stream));
    stage_inflight_[r] = true;
    return slot_ptrs(slot);
  }

  std::uint64_t clear() {
    const std::uint64_t evicted = used_ * slot_stride_;
    map_.clear();
    lru_.clear();
    used_ = 0;
    return evicted;
  }

  [[nodiscard]] std::uint64_t bytes() const noexcept { return pool_.bytes; }
  [[nodiscard]] Qwen4ExpExpertCacheStats stats() const noexcept { return {hits_, misses_, capacity_, used_}; }

 private:
  struct Entry {
    std::size_t slot = 0;
    std::list<std::uint64_t>::iterator lru_it;
    bool in_lru = true;
  };

  ExpertPtrs slot_ptrs(std::size_t slot) const noexcept {
    const std::uint8_t* base = pool_.u8() + slot * slot_stride_;
    return {base + gate_off_, base + up_off_, base + down_off_};
  }

  DevBuf pool_;
  std::uint8_t* pinned_staging_ = nullptr;
  cudaEvent_t stage_done_[kStagingRing] = {};
  bool stage_inflight_[kStagingRing] = {};
  int stage_cursor_ = 0;
  std::size_t slot_stride_ = 0;
  std::size_t gate_off_ = 0;
  std::size_t up_off_ = 0;
  std::size_t down_off_ = 0;
  std::size_t capacity_ = 0;
  std::size_t used_ = 0;
  std::list<std::uint64_t> lru_;
  std::unordered_map<std::uint64_t, Entry> map_;
  std::uint64_t hits_ = 0;
  std::uint64_t misses_ = 0;
};

struct StageCtx {
  static constexpr int kHostRing = 4;

  int device_id = 0;
  cudaStream_t stream = nullptr;
  cudaEvent_t xfer_ready = nullptr;     // owned by this stage's device; recorded on this->stream after last layer
  cudaEvent_t xfer_consumed = nullptr;  // owned by this stage's device; recorded on this->stream after reading prev res_in
  bool xfer_consumed_valid = false;
  bool p2p_from_prev = false;
  bool has_ple = false;
  bool has_linear = false;
  bool has_full = false;
  int qsa_sel_stride = 0;
  std::uint64_t allocated_bytes = 0;
  std::size_t max_gate_exp_b = 0, max_up_exp_b = 0, max_down_exp_b = 0;
  std::uint64_t expert_bytes_needed = 0;
  GpuExpertLruCache expert_cache;

  // Per-stage pinned host staging buffer for non-P2P fallback (zero cross-hop race on >=3 stages).
  float* h_stage_res = nullptr;

  // Per-stage reusable activation scratch buffers on `device_id`.
  DevBuf d_emb, d_res_a, d_res_b, d_xn, d_hc_lo, d_hc_gate, d_cur, d_inject, d_block_out;
  DevBuf d_ple_emb, d_ple_key_raw, d_ple_val, d_ple_key, d_ple_q, d_ple_gated, d_ple_norm;
  DevBuf d_qkv, d_z, d_alpha, d_beta, d_conv_tmp, d_gdn_out;
  DevBuf d_iq, d_ik, d_block_scores, d_sel_pos, d_qg, d_kr, d_vr, d_q_sc, d_g_sc, d_attn_out;
  DevBuf d_r_logits, d_r_exp, d_r_w, d_ff_g, d_ff_u, d_ff_act, d_ff_act_topk, d_e_out, d_sh_out;
  DevBuf d_logits;

  // Lazily allocated TensorCore cuBLASLt prefill runner & 16-bit scratch (`use_tc_prefill == true`).
  Qwen4ExpLtGemm lt_gemm;
  DevBuf d_w_16_scratch, d_x_16_scratch;

  // Lazily allocated grouped-expert MoE scratch (both AllResident Elastic and grouped GGUF/Mode-B).
  DevBuf d_moe_offsets, d_moe_sorted_tk, d_moe_down_out;
  DevBuf d_moe_x_grouped, d_moe_t_idx, d_moe_tk_idx;

  // Lazily allocated Thermal KV / DeepMetal v3 scratch buffers on `device_id` (0 VRAM when unused).
  DevBuf d_thermal_k_tmp, d_thermal_v_tmp, d_thermal_idx_tmp;
  DevBuf d_thermal_k_f32_tmp, d_thermal_v_f32_tmp, d_thermal_idx_f32_tmp;
  DevBuf d_thermal_q_tap;
  DevBuf d_thermal_slots, d_thermal_pos, d_thermal_delta;
  DevBuf d_slot_rope_pos;

  // Lazily allocated fully batched QSA indexer prefill scratch.
  DevBuf d_qsa_prefill_work;
  DevBuf d_qsa_split_scratch;

  // Pinned PLE H2D ring bound to this stage's device (only allocated when `has_ple == true`).
  float* h_ple_ring[kHostRing] = {};
  cudaEvent_t h_ple_done[kHostRing] = {};
  bool h_ple_inflight[kHostRing] = {};
  int ple_ring_cursor = 0;

  StageCtx() = default;
  StageCtx(const StageCtx&) = delete;
  StageCtx& operator=(const StageCtx&) = delete;

  void destroy() noexcept {
    ScopedCudaDevice guard(device_id);
    if (stream) (void)cudaStreamSynchronize(stream);
    lt_gemm.destroy();
    for (int i = 0; i < kHostRing; ++i) {
      if (h_ple_done[i]) {
        (void)cudaEventDestroy(h_ple_done[i]);
        h_ple_done[i] = nullptr;
      }
      if (h_ple_ring[i]) {
        (void)cudaFreeHost(h_ple_ring[i]);
        h_ple_ring[i] = nullptr;
      }
      h_ple_inflight[i] = false;
    }
    if (h_stage_res) {
      (void)cudaFreeHost(h_stage_res);
      h_stage_res = nullptr;
    }
    if (xfer_consumed) {
      (void)cudaEventDestroy(xfer_consumed);
      xfer_consumed = nullptr;
    }
    if (xfer_ready) {
      (void)cudaEventDestroy(xfer_ready);
      xfer_ready = nullptr;
    }
    if (stream) {
      (void)cudaStreamDestroy(stream);
      stream = nullptr;
    }
  }
  ~StageCtx() { destroy(); }
};

std::int32_t sample_logits_cpu(std::span<const float> logits, const Sampling& sampling, std::mt19937_64& rng,
                               std::int32_t forced_override = -1) {
  const int V = static_cast<int>(logits.size());
  if (V <= 0) throw std::invalid_argument("Qwen4ExpGpuBackend: empty logits");

  std::vector<std::uint32_t> mask_words;
  bool use_mask = false;
  int mask_vocab = 0;
  if (sampling.logit_masker && sampling.logit_masker->is_active()) {
    mask_vocab = std::min(V, sampling.logit_masker->vocab_size());
    mask_words.assign(sampling.logit_masker->mask_words(), 0u);
    use_mask = sampling.logit_masker->fill_mask(mask_words.data(), mask_words.size());
  }
  const std::uint32_t* mask_ptr = use_mask ? mask_words.data() : nullptr;

  auto is_masked = [&](int id) noexcept -> bool {
    return ingine::model::detail::is_token_banned_or_masked(id, sampling.banned_tokens, mask_ptr, mask_vocab);
  };

  std::int32_t chosen = forced_override;
  if (chosen < 0) {
    if (sampling.temperature <= 0.0f || sampling.top_k == 1) {
      int best_id = -1;
      float best_v = -std::numeric_limits<float>::infinity();
      for (int i = 0; i < V; ++i) {
        if (is_masked(i)) continue;
        const float lv = logits[static_cast<std::size_t>(i)];
        if (!std::isfinite(lv)) throw std::runtime_error("Qwen4ExpGpuBackend: non-finite logit");
        if (best_id < 0 || lv > best_v) {
          best_id = i;
          best_v = lv;
        }
      }
      if (best_id < 0) throw std::invalid_argument("Qwen4ExpGpuBackend: all vocabulary tokens banned or masked");
      chosen = static_cast<std::int32_t>(best_id);
    } else {
      const float inv_t = 1.0f / sampling.temperature;
      std::vector<std::pair<float, int>> cands;
      cands.reserve(static_cast<std::size_t>(V));
      for (int i = 0; i < V; ++i) {
        if (is_masked(i)) continue;
        const float lv = logits[static_cast<std::size_t>(i)];
        if (!std::isfinite(lv)) throw std::runtime_error("Qwen4ExpGpuBackend: non-finite logit");
        cands.emplace_back(lv * inv_t, i);
      }
      if (cands.empty()) throw std::invalid_argument("Qwen4ExpGpuBackend: all vocabulary tokens banned or masked");
      const std::size_t k = (sampling.top_k > 0 && static_cast<std::size_t>(sampling.top_k) < cands.size())
                                ? static_cast<std::size_t>(sampling.top_k)
                                : cands.size();
      auto cmp = [](const auto& a, const auto& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
      };
      if (k < cands.size()) {
        std::partial_sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(k), cands.end(), cmp);
        cands.resize(k);
      } else {
        std::sort(cands.begin(), cands.end(), cmp);
      }

      const double max_l = static_cast<double>(cands[0].first);
      std::vector<double> probs(cands.size());
      double sum = 0.0;
      for (std::size_t i = 0; i < cands.size(); ++i) {
        probs[i] = std::exp(static_cast<double>(cands[i].first) - max_l);
        sum += probs[i];
      }
      double cum = 0.0;
      std::size_t keep = cands.size();
      if (sampling.top_p > 0.0f && sampling.top_p < 1.0f) {
        for (std::size_t i = 0; i < probs.size(); ++i) {
          cum += probs[i] / sum;
          if (cum >= sampling.top_p) {
            keep = i + 1;
            break;
          }
        }
      }
      double keep_sum = 0.0;
      for (std::size_t i = 0; i < keep; ++i) keep_sum += probs[i];
      std::uniform_real_distribution<double> u(0.0, keep_sum);
      double r = u(rng);
      chosen = static_cast<std::int32_t>(cands[keep - 1].second);
      for (std::size_t i = 0; i < keep; ++i) {
        r -= probs[i];
        if (r <= 0.0) {
          chosen = static_cast<std::int32_t>(cands[i].second);
          break;
        }
      }
    }
  }

  if (sampling.logprobs && sampling.on_logprob) {
    sampling.on_logprob(ingine::model::compute_token_logprob(
        logits, chosen, sampling.top_logprobs, sampling.banned_tokens, mask_ptr, mask_vocab));
  }
  return chosen;
}

bool is_routed_moe_tensor_name(const std::string& tname) noexcept {
  return tname.find("ffn_gate_exps") != std::string::npos || tname.find("ffn_up_exps") != std::string::npos ||
         tname.find("ffn_down_exps") != std::string::npos;
}

}  // namespace

Qwen4ExpPpHopStatus probe_qwen4exp_pp_hop(int stage_src, int stage_dst, int src_dev, int dst_dev, bool disable_p2p,
                                          bool force_fail) {
  Qwen4ExpPpHopStatus st;
  st.stage_src = stage_src;
  st.stage_dst = stage_dst;
  st.src_dev = src_dev;
  st.dst_dev = dst_dev;

  if (src_dev == dst_dev) {
    st.detail = "same_device";
    return st;
  }
  if (disable_p2p) {
    st.detail = "disabled_by_user";
    return st;
  }

  ScopedCudaDevice guard(dst_dev);
  int can_dst_to_src = 0;
  CUDA_CHECK(cudaDeviceCanAccessPeer(&can_dst_to_src, dst_dev, src_dev));
  if (!can_dst_to_src) {
    st.peer_capable = false;
    st.p2p_enabled = false;
    st.detail = "no_peer_access_host_staging";
    return st;
  }
  st.peer_capable = true;

  auto disable_hop_peers = [&]() {
    (void)cudaSetDevice(dst_dev);
    if (cudaDeviceDisablePeerAccess(src_dev) != cudaSuccess) (void)cudaGetLastError();
    (void)cudaSetDevice(src_dev);
    if (cudaDeviceDisablePeerAccess(dst_dev) != cudaSuccess) (void)cudaGetLastError();
  };

  // Enable peer access on receiving device (dst_dev -> src_dev) and reverse if supported.
  CUDA_CHECK(cudaSetDevice(dst_dev));
  const cudaError_t e1 = cudaDeviceEnablePeerAccess(src_dev, 0);
  if (e1 == cudaErrorPeerAccessAlreadyEnabled) {
    (void)cudaGetLastError();
  } else if (e1 != cudaSuccess) {
    (void)cudaGetLastError();
    st.corrupted = true;
    st.p2p_enabled = false;
    st.detail = std::string("cudaDeviceEnablePeerAccess failed: ") + cudaGetErrorString(e1);
    return st;
  }
  int can_src_to_dst = 0;
  if (cudaDeviceCanAccessPeer(&can_src_to_dst, src_dev, dst_dev) == cudaSuccess && can_src_to_dst) {
    CUDA_CHECK(cudaSetDevice(src_dev));
    const cudaError_t e2 = cudaDeviceEnablePeerAccess(dst_dev, 0);
    if (e2 == cudaErrorPeerAccessAlreadyEnabled) {
      (void)cudaGetLastError();
    } else if (e2 != cudaSuccess) {
      (void)cudaGetLastError();
      disable_hop_peers();
      st.corrupted = true;
      st.p2p_enabled = false;
      st.detail = std::string("cudaDeviceEnablePeerAccess(rev) failed: ") + cudaGetErrorString(e2);
      return st;
    }
  } else {
    (void)cudaGetLastError();
  }

  // Byte-exact 4 KiB poison+verify cudaMemcpyPeer probe (matches tp_engine.cpp:57-175).
  constexpr std::size_t kProbeWords = 1024;  // 4 KiB
  constexpr std::size_t kProbeBytes = kProbeWords * sizeof(std::uint32_t);
  constexpr std::uint32_t kPoison = 0xDEADBEEFu;

  void* src_buf = nullptr;
  void* dst_buf = nullptr;
  std::vector<std::uint32_t> host_poison(kProbeWords, kPoison);
  std::vector<std::uint32_t> host_expected(kProbeWords);
  std::vector<std::uint32_t> host_got(kProbeWords, 0u);
  for (std::size_t k = 0; k < kProbeWords; ++k) host_expected[k] = qwen4exp_pp_p2p_probe_word(src_dev, k);

  auto cleanup = [&]() {
    if (src_buf) {
      (void)cudaSetDevice(src_dev);
      (void)cudaFree(src_buf);
      src_buf = nullptr;
    }
    if (dst_buf) {
      (void)cudaSetDevice(dst_dev);
      (void)cudaFree(dst_buf);
      dst_buf = nullptr;
    }
  };

  try {
    CUDA_CHECK(cudaSetDevice(src_dev));
    CUDA_CHECK(cudaMalloc(&src_buf, kProbeBytes));
    CUDA_CHECK(cudaMemcpy(src_buf, host_expected.data(), kProbeBytes, cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaSetDevice(dst_dev));
    CUDA_CHECK(cudaMalloc(&dst_buf, kProbeBytes));
    CUDA_CHECK(cudaMemcpy(dst_buf, host_poison.data(), kProbeBytes, cudaMemcpyHostToDevice));

    const cudaError_t pe = cudaMemcpyPeer(dst_buf, dst_dev, src_buf, src_dev, kProbeBytes);
    const cudaError_t se = (pe == cudaSuccess) ? cudaDeviceSynchronize() : pe;
    if (se != cudaSuccess) {
      (void)cudaGetLastError();
      st.corrupted = true;
      st.p2p_enabled = false;
      st.detail = std::string("cudaMemcpyPeer failed: ") + cudaGetErrorString(se);
    } else {
      CUDA_CHECK(cudaMemcpy(host_got.data(), dst_buf, kProbeBytes, cudaMemcpyDeviceToHost));
      if (force_fail) host_got[0] ^= 0x00000001u;
      std::size_t mismatches = 0;
      for (std::size_t k = 0; k < kProbeWords; ++k) {
        if (host_got[k] != host_expected[k]) ++mismatches;
      }
      if (mismatches > 0) {
        st.corrupted = true;
        st.p2p_enabled = false;
        st.mismatches = mismatches;
        st.detail = "silent P2P corruption (" + std::to_string(mismatches) + "/" + std::to_string(kProbeWords) +
                    " u32 words mismatched; check Linux IOMMU / iommu=pt)";
      } else {
        st.corrupted = false;
        st.p2p_enabled = true;
        st.mismatches = 0;
        st.detail = "p2p_verified_4096B";
      }
    }
  } catch (...) {
    cleanup();
    disable_hop_peers();
    throw;
  }
  cleanup();

  if (st.corrupted) {
    // Fail-closed on this hop only so verified NVLink hops on other device pairs stay active.
    disable_hop_peers();
  }
  return st;
}

struct Qwen4ExpGpuSession::StateImpl {
  BackendStateIdentity identity;
  std::vector<std::int32_t> committed_tokens;
  std::vector<std::int32_t> ple_token_history;

  std::vector<DevBuf> ple_conv_states;
  std::vector<std::int64_t> ple_conv_ring_pos;
  std::vector<DevBuf> gdn_conv_states;
  std::vector<DevBuf> gdn_recurrent_states;
  std::vector<DevBuf> k_caches;
  std::vector<DevBuf> v_caches;
  std::vector<DevBuf> idx_k_caches;
  std::vector<DevBuf> idx_k_pooled_caches;
  std::vector<int> idx_k_pooled_valid_blocks;
  std::vector<float> last_logits;
  bool has_last_logits = false;
  bool bypass_prefix_cache = false;
  std::size_t total_state_bytes = 0;
  std::vector<std::uint64_t> stage_state_bytes;

  // Compact recurrent/conv snapshot (0 B KV duplication) enabling safe O(1) truncate() and
  // zero-copy KV speculative verification rollback without requiring an external checkpoint.
  struct RecurrentSnap {
    bool valid = false;
    std::size_t token_count = 0;
    std::vector<std::int32_t> ple_token_history;
    std::vector<std::int64_t> ple_conv_ring_pos;
    std::vector<int> idx_k_pooled_valid_blocks;
    std::vector<DevBuf> ple_conv;
    std::vector<DevBuf> gdn_conv;
    std::vector<DevBuf> gdn_rec;
  };
  static constexpr std::size_t kMaxRecurrentSnaps = 4;
  std::vector<RecurrentSnap> recurrent_snaps;
  RecurrentSnap verify_snap;

  // Phase 2b Thermal KV / DeepMetal v3 streaming slot tracking.
  bool thermal_active = false;
  std::int64_t thermal_logical_len = 0;
  int thermal_active_len = 0;
  std::vector<std::int64_t> thermal_slot_logical_pos;
  std::vector<std::int64_t> thermal_slot_rope_pos;
  std::vector<std::int32_t> thermal_slot_token_ids;
};

struct Qwen4ExpGpuBackend::Impl {
  static constexpr int kHostRing = StageCtx::kHostRing;
  static constexpr std::size_t kPleCacheWays = 4u;

  std::size_t ple_cache_sets = std::size_t(1) << 17;  // 131,072 sets x 4 ways = 524,288 rows (~320 MiB at D=160)
  std::size_t ple_cache_slots = (std::size_t(1) << 17) * kPleCacheWays;
  std::uint64_t ple_cache_alloc_bytes = 0;

  std::size_t ple_set_index(std::uint64_t row_idx) const noexcept {
    return qwen4exp_ple_cache_set(row_idx, ple_cache_sets);
  }

  struct ParkedSessionData {
    BackendStateIdentity identity;
    std::vector<std::int32_t> committed_tokens;
    std::vector<std::int32_t> ple_token_history;
    std::vector<std::int64_t> ple_conv_ring_pos;
    std::vector<float> last_logits;
    bool has_last_logits = false;
    bool is_root_prefix = false;
    std::size_t byte_size = 0;

    // Host buffers (when parked on host) OR device buffers (when parked in VRAM):
    bool on_device = false;
    std::vector<std::vector<std::uint8_t>> host_ple_conv;
    std::vector<std::vector<std::uint8_t>> host_gdn_conv;
    std::vector<std::vector<std::uint8_t>> host_gdn_rec;
    std::vector<std::vector<std::uint8_t>> host_k;
    std::vector<std::vector<std::uint8_t>> host_v;
    std::vector<std::vector<std::uint8_t>> host_idx_k;

    std::vector<DevBuf> dev_ple_conv;
    std::vector<DevBuf> dev_gdn_conv;
    std::vector<DevBuf> dev_gdn_rec;
    std::vector<DevBuf> dev_k;
    std::vector<DevBuf> dev_v;
    std::vector<DevBuf> dev_idx_k;
  };

  Qwen4ExpGpuLoadOptions opts;
  Qwen4ExpConfig resolved_cfg;
  std::vector<Qwen4ExpVisitStep> visit_schedule;
  std::vector<int> full_visit_indices;
  std::vector<int> full_visit_to_store_idx;
  bool is_elastic = false;
  std::optional<Qwen4ExpGgufSet> gguf;
  std::optional<Qwen4ExpElasticSet> elastic;

  // Pipeline stage contexts (S == 1 single GPU; S >= 2 heterogeneous PP).
  std::vector<int> devices;
  std::vector<int> layer_stage;
  std::vector<std::unique_ptr<StageCtx>> stages;
  int split_layer = 0;

  // Global dense weights (output_* live on stages.back()->device_id).
  DevBuf output_hc_norm;
  DevQuantWeight output_hc_down, output_hc_up, output_weight;
  const GgufTensorEntry* tok_embd_entry = nullptr;
  const GgufTensorEntry* ple_table_entry = nullptr;
  std::vector<DevLayerWeights> layers;

  // Pinned host staging buffers (avoid pageable H2D/D2H implicit syncs).
  float* h_emb_ring[kHostRing] = {};
  cudaEvent_t h_emb_done[kHostRing] = {};
  bool h_emb_inflight[kHostRing] = {};
  int emb_ring_cursor = 0;
  float* h_logits_pinned = nullptr;
  std::int32_t* h_exps_pinned = nullptr;
  float* h_exp_w_pinned = nullptr;
  std::int32_t* h_moe_t_idx_pinned = nullptr;
  std::int32_t* h_moe_tk_idx_pinned = nullptr;

  std::unique_ptr<Qwen4ExpGpuSession> default_session;
  std::unique_ptr<Qwen4ExpGpuSession> embed_session;
  std::list<ParkedSessionData> vram_park_lru;
  std::list<ParkedSessionData> host_park_lru;
  std::uint64_t park_vram_budget = 0;
  std::uint64_t park_host_budget = 0;
  PrefixCacheStats cache_stats{};
  // Lazily allocated host-RAM 4-way set-associative decoded-F32 PLE row cache (read-only weight rows, session-independent).
  std::vector<std::uint64_t> ple_cache_tags;
  std::vector<std::uint8_t> ple_cache_rr;
  std::vector<float> ple_cache_data;
  float* ple_cache_pinned_ptr = nullptr;
  bool ple_cache_is_pinned = false;

  // Immutable Room-B live PLE n-gram overlay snapshot (read-only lookup ahead of ple_cache; never mutates base).
  struct PleOverlaySnapshot {
    std::unordered_map<std::uint64_t, std::vector<float>> rows;
    std::uint64_t overlay_bytes = 0;
    std::uint64_t serialized_bytes = 0;
  };
  std::shared_ptr<const PleOverlaySnapshot> ple_overlay;
  mutable std::mutex ple_overlay_mu;
  std::atomic<std::uint64_t> ple_overlay_hits{0};
  std::atomic<std::uint64_t> ple_cache_hits{0};
  std::atomic<std::uint64_t> ple_cache_misses{0};
  std::atomic<std::uint64_t> ple_cache_evictions{0};
  std::atomic<std::uint64_t> prefix_cache_invalidations{0};

  [[nodiscard]] bool has_ple_table_backing() const noexcept {
    if (resolved_cfg.ple_head_dim <= 0 || resolved_cfg.ple_n_heads() <= 0) return false;
    return is_elastic ? (elastic.has_value() && elastic->has_embedded_ple()) : (ple_table_entry != nullptr);
  }

  [[nodiscard]] std::uint64_t ple_table_row_count() const noexcept {
    if (!has_ple_table_backing()) return 0ull;
    if (is_elastic) return elastic->ple_total_rows();
    if (ple_table_entry != nullptr) {
      return ple_table_entry->num_rows();
    }
    return 0ull;
  }

  void read_base_ple_row_f32_readonly(std::uint64_t row_idx, std::span<float> out) const {
    if (is_elastic) {
      elastic->read_ple_row_f32(row_idx, out);
    } else {
      gguf->read_tensor_row_f32(*ple_table_entry, row_idx, out);
    }
  }

  void invalidate_prefix_caches_locked() {
    if (default_session) default_session->reset();
    vram_park_lru.clear();
    host_park_lru.clear();
    cache_stats.vram_used_bytes = 0;
    cache_stats.vram_entries = 0;
    cache_stats.host_used_bytes = 0;
    cache_stats.host_entries = 0;
    prefix_cache_invalidations.fetch_add(1u, std::memory_order_relaxed);
  }

  // Runtime QSA policy & Widen-on-Fail state/telemetry.
  std::optional<int> qsa_top_k_override;
  int qsa_sink_tokens = 0;
  int qsa_local_tokens = 0;
  ingine::QsaWidenSchedule qsa_widen_schedule;
  ingine::QsaDecodeStats qsa_stats{};
  mutable std::mutex qsa_stats_mu;
  int first_qsa_visit = -1;
  std::uint64_t last_widen_snapshot_device_bytes = 0;

  mutable std::mutex mu;

  float* ple_cache_base() noexcept { return ple_cache_pinned_ptr ? ple_cache_pinned_ptr : ple_cache_data.data(); }

  void ensure_ple_cache_allocated(std::size_t ple_d) {
    if (!ple_cache_tags.empty() || ple_d == 0 || ple_cache_slots == 0) return;
    ple_cache_tags.assign(ple_cache_slots, ~0ULL);
    ple_cache_rr.assign(ple_cache_sets, 0u);
    const std::size_t total_floats = ple_cache_slots * ple_d;
    const std::size_t total_bytes = total_floats * sizeof(float);
    // Cap pinned cudaHostAlloc at 512 MiB to avoid exhausting lockable host memory; larger --ple-cache-mb
    // caps use pageable std::vector<float> and copy hits into the pinned h_ple_ring before cudaMemcpyAsync.
    constexpr std::size_t kMaxPinnedPleBytes = std::size_t(512) << 20;
    if (total_bytes > 0 && total_bytes <= kMaxPinnedPleBytes) {
      void* p_alloc = nullptr;
      if (cudaHostAlloc(&p_alloc, total_bytes, cudaHostAllocDefault) == cudaSuccess) {
        ple_cache_pinned_ptr = static_cast<float*>(p_alloc);
        ple_cache_is_pinned = true;
        return;
      }
      (void)cudaGetLastError();
    }
    ple_cache_data.resize(total_floats);
    ple_cache_is_pinned = false;
  }

  int effective_qsa_top_k() const noexcept {
    if (qsa_top_k_override.has_value()) return *qsa_top_k_override;
    if (opts.qsa_top_k >= 0) return opts.qsa_top_k;
    return resolved_cfg.indexer_top_k;
  }

  explicit Impl(const Qwen4ExpGpuLoadOptions& o) : opts(o) {
    if (Qwen4ExpElasticSet::is_safetensors_dir(o.model_dir)) {
      is_elastic = true;
      elastic = Qwen4ExpElasticSet::inspect_headers(o.model_dir);
    } else {
      is_elastic = false;
      gguf = (o.verify_pins && o.expected_pins.has_value())
                 ? Qwen4ExpGgufSet::inspect_pinned(o.model_dir, *o.expected_pins)
                 : Qwen4ExpGgufSet::inspect_headers(o.model_dir);
    }
  }

  const Qwen4ExpConfig& cfg() const noexcept { return is_elastic ? elastic->config() : gguf->config(); }
  const ingine::model::CheckpointIdentity& ckpt_id() const noexcept {
    return is_elastic ? elastic->identity() : gguf->identity();
  }
  std::uint64_t total_tensor_bytes() const noexcept {
    return is_elastic ? elastic->total_tensor_bytes() : gguf->total_tensor_bytes();
  }

  void sync_all_stages() {
    for (auto& st : stages) {
      if (!st || !st->stream) continue;
      ScopedCudaDevice guard(st->device_id);
      CUDA_CHECK(cudaStreamSynchronize(st->stream));
    }
  }

  ~Impl() {
    for (auto& st : stages) {
      if (st && st->stream) {
        ScopedCudaDevice guard(st->device_id);
        (void)cudaStreamSynchronize(st->stream);
      }
    }
    default_session.reset();
    embed_session.reset();
    vram_park_lru.clear();
    host_park_lru.clear();
    layers.clear();
    output_hc_norm.reset();
    output_hc_down = {};
    output_hc_up = {};
    output_weight = {};

    if (!stages.empty()) {
      ScopedCudaDevice guard(stages[0]->device_id);
      for (int i = 0; i < kHostRing; ++i) {
        if (h_emb_done[i]) {
          (void)cudaEventDestroy(h_emb_done[i]);
          h_emb_done[i] = nullptr;
        }
        if (h_emb_ring[i]) {
          (void)cudaFreeHost(h_emb_ring[i]);
          h_emb_ring[i] = nullptr;
        }
      }
    }
    if (h_logits_pinned) {
      (void)cudaFreeHost(h_logits_pinned);
      h_logits_pinned = nullptr;
    }
    if (h_exps_pinned) {
      (void)cudaFreeHost(h_exps_pinned);
      h_exps_pinned = nullptr;
    }
    if (h_exp_w_pinned) {
      (void)cudaFreeHost(h_exp_w_pinned);
      h_exp_w_pinned = nullptr;
    }
    if (h_moe_t_idx_pinned) {
      (void)cudaFreeHost(h_moe_t_idx_pinned);
      h_moe_t_idx_pinned = nullptr;
    }
    if (h_moe_tk_idx_pinned) {
      (void)cudaFreeHost(h_moe_tk_idx_pinned);
      h_moe_tk_idx_pinned = nullptr;
    }
    if (ple_cache_pinned_ptr) {
      (void)cudaFreeHost(ple_cache_pinned_ptr);
      ple_cache_pinned_ptr = nullptr;
      ple_cache_is_pinned = false;
    }
    stages.clear();
  }
};

Qwen4ExpGpuSession::Qwen4ExpGpuSession(Qwen4ExpGpuBackend& owner) : owner_(owner), state_(std::make_unique<StateImpl>()) {
  const auto& c = owner_.config();
  const int max_ctx = owner_.impl_->opts.max_ctx;
  const bool kv_bf16 = owner_.impl_->opts.kv_bf16;
  const bool kv_q4 = owner_.impl_->opts.kv_q4 && (c.head_dim == 256);
  const std::size_t kv_elem_bytes = kv_bf16 ? sizeof(__nv_bfloat16) : sizeof(float);
  const std::size_t kv_row_bytes =
      kv_q4 ? qwen4exp_kv_q4_row_bytes(c.num_key_value_heads, c.head_dim)
            : (static_cast<std::size_t>(c.full_kv_out_dim()) * kv_elem_bytes);
  const std::size_t n_stages = owner_.impl_->stages.size();
  const std::size_t n_visits = static_cast<std::size_t>(c.total_visits());
  state_->identity = owner_.state_identity();
  state_->ple_conv_states.resize(static_cast<std::size_t>(c.num_hidden_layers));
  state_->ple_conv_ring_pos.assign(static_cast<std::size_t>(c.num_hidden_layers), 0);
  state_->gdn_conv_states.resize(n_visits);
  state_->gdn_recurrent_states.resize(n_visits);
  state_->k_caches.resize(n_visits);
  state_->v_caches.resize(n_visits);
  state_->idx_k_caches.resize(n_visits);
  state_->idx_k_pooled_caches.resize(n_visits);
  state_->idx_k_pooled_valid_blocks.assign(n_visits, 0);
  state_->stage_state_bytes.assign(n_stages, 0ull);

  ScopedCudaDevice dev_guard(owner_.impl_->stages[0]->device_id);
  std::size_t bytes = 0;
  for (int il = 0; il < c.num_hidden_layers; ++il) {
    if (!c.is_ple(il)) continue;
    const int st = owner_.impl_->layer_stage[static_cast<std::size_t>(il)];
    CUDA_CHECK(cudaSetDevice(owner_.impl_->stages[static_cast<std::size_t>(st)]->device_id));
    const std::size_t b = static_cast<std::size_t>(c.ple_conv_history_cols()) * c.hc_dim() * sizeof(float);
    state_->ple_conv_states[il] = DevBuf(b);
    bytes += b;
    state_->stage_state_bytes[static_cast<std::size_t>(st)] += b;
  }
  for (const auto& vs : owner_.impl_->visit_schedule) {
    const int il = vs.layer;
    const int sv = vs.visit;
    const int st = owner_.impl_->layer_stage[static_cast<std::size_t>(il)];
    CUDA_CHECK(cudaSetDevice(owner_.impl_->stages[static_cast<std::size_t>(st)]->device_id));
    std::size_t visit_b = 0;
    if (c.is_linear(il)) {
      const std::size_t cb = static_cast<std::size_t>(c.ssm_conv_kernel) * c.gdn_conv_dim() * sizeof(float);
      const std::size_t rb =
          static_cast<std::size_t>(c.ssm_time_step_rank) * c.ssm_state_size * c.ssm_state_size * sizeof(float);
      state_->gdn_conv_states[sv] = DevBuf(cb);
      state_->gdn_recurrent_states[sv] = DevBuf(rb);
      visit_b += cb + rb;
    } else {
      const std::size_t kvb = static_cast<std::size_t>(max_ctx) * kv_row_bytes;
      state_->k_caches[sv] = DevBuf(kvb);
      state_->v_caches[sv] = DevBuf(kvb);
      visit_b += 2 * kvb;
      if (c.has_qsa(il)) {
        const std::size_t ib = static_cast<std::size_t>(max_ctx) * c.indexer_key_length * kv_elem_bytes;
        state_->idx_k_caches[sv] = DevBuf(ib);
        visit_b += ib;
        const int cr = c.compress_ratios[static_cast<std::size_t>(il)];
        if (owner_.impl_->opts.use_qsa_pooled_cache && cr > 0) {
          const int max_blks = std::max(1, max_ctx / cr);
          const std::size_t pb = static_cast<std::size_t>(max_blks) * c.indexer_key_length * sizeof(float);
          state_->idx_k_pooled_caches[sv] = DevBuf(pb);
          visit_b += pb;
        }
      }
    }
    bytes += visit_b;
    state_->stage_state_bytes[static_cast<std::size_t>(st)] += visit_b;
  }
  state_->total_state_bytes = bytes;
  reset();
}

Qwen4ExpGpuSession::~Qwen4ExpGpuSession() = default;

void Qwen4ExpGpuSession::reset() {
  const auto& c = owner_.config();
  ScopedCudaDevice dev_guard(owner_.impl_->stages[0]->device_id);
  state_->committed_tokens.clear();
  state_->has_last_logits = false;
  state_->bypass_prefix_cache = false;
  state_->last_logits.clear();
  state_->recurrent_snaps.clear();
  state_->verify_snap.valid = false;
  state_->verify_snap.token_count = 0;
  state_->thermal_active = false;
  state_->thermal_logical_len = 0;
  state_->thermal_active_len = 0;
  state_->thermal_slot_logical_pos.clear();
  state_->thermal_slot_rope_pos.clear();
  state_->thermal_slot_token_ids.clear();
  if (c.ple_ngram_size >= 2) {
    state_->ple_token_history.assign(static_cast<std::size_t>(c.ple_ngram_size - 1), c.ple_eos_token_id);
  } else {
    state_->ple_token_history.clear();
  }
  for (int il = 0; il < c.num_hidden_layers; ++il) {
    const int st = owner_.impl_->layer_stage[static_cast<std::size_t>(il)];
    auto& sctx = *owner_.impl_->stages[static_cast<std::size_t>(st)];
    CUDA_CHECK(cudaSetDevice(sctx.device_id));
    state_->ple_conv_states[il].zero(sctx.stream);
    state_->ple_conv_ring_pos[il] = 0;
  }
  for (const auto& vs : owner_.impl_->visit_schedule) {
    const int st = owner_.impl_->layer_stage[static_cast<std::size_t>(vs.layer)];
    auto& sctx = *owner_.impl_->stages[static_cast<std::size_t>(st)];
    CUDA_CHECK(cudaSetDevice(sctx.device_id));
    const int sv = vs.visit;
    state_->gdn_conv_states[sv].zero(sctx.stream);
    state_->gdn_recurrent_states[sv].zero(sctx.stream);
    state_->k_caches[sv].zero(sctx.stream);
    state_->v_caches[sv].zero(sctx.stream);
    state_->idx_k_caches[sv].zero(sctx.stream);
    state_->idx_k_pooled_caches[sv].zero(sctx.stream);
    state_->idx_k_pooled_valid_blocks[sv] = 0;
  }
  owner_.impl_->sync_all_stages();
}

std::size_t Qwen4ExpGpuSession::state_bytes() const noexcept { return state_->total_state_bytes; }
std::span<const std::int32_t> Qwen4ExpGpuSession::committed_tokens() const noexcept { return state_->committed_tokens; }
std::span<const std::uint8_t> Qwen4ExpGpuSession::committed_token_mask() const noexcept { return {}; }
const BackendStateIdentity& Qwen4ExpGpuSession::identity() const noexcept { return state_->identity; }

void Qwen4ExpGpuSession::save_recurrent_snapshot() {
  if (state_->thermal_active) return;
  auto& st = *state_;
  const auto& c = owner_.config();
  const std::size_t tc = st.committed_tokens.size();
  // Replace existing snapshot at identical token_count, or evict oldest when ring is full.
  StateImpl::RecurrentSnap* slot = nullptr;
  for (auto& existing : st.recurrent_snaps) {
    if (existing.valid && existing.token_count == tc) {
      slot = &existing;
      break;
    }
  }
  if (slot == nullptr) {
    if (st.recurrent_snaps.size() < StateImpl::kMaxRecurrentSnaps) {
      st.recurrent_snaps.emplace_back();
      slot = &st.recurrent_snaps.back();
    } else {
      st.recurrent_snaps.erase(st.recurrent_snaps.begin());
      st.recurrent_snaps.emplace_back();
      slot = &st.recurrent_snaps.back();
    }
  }
  slot->valid = true;
  slot->token_count = tc;
  slot->ple_token_history = st.ple_token_history;
  slot->ple_conv_ring_pos = st.ple_conv_ring_pos;
  slot->idx_k_pooled_valid_blocks = st.idx_k_pooled_valid_blocks;
  slot->ple_conv.resize(static_cast<std::size_t>(c.num_hidden_layers));
  const std::size_t nv = owner_.impl_->visit_schedule.size();
  slot->gdn_conv.resize(nv);
  slot->gdn_rec.resize(nv);

  ScopedCudaDevice dg(owner_.impl_->stages[0]->device_id);
  for (int il = 0; il < c.num_hidden_layers; ++il) {
    const std::size_t ilu = static_cast<std::size_t>(il);
    const std::size_t nb = st.ple_conv_states[ilu].bytes;
    if (nb == 0 || !st.ple_conv_states[ilu].p) continue;
    auto& sctx = *owner_.impl_->stages[static_cast<std::size_t>(owner_.impl_->layer_stage[ilu])];
    CUDA_CHECK(cudaSetDevice(sctx.device_id));
    if (slot->ple_conv[ilu].bytes != nb) slot->ple_conv[ilu] = DevBuf(nb);
    CUDA_CHECK(cudaMemcpyAsync(slot->ple_conv[ilu].p, st.ple_conv_states[ilu].p, nb, cudaMemcpyDeviceToDevice,
                               sctx.stream));
  }
  for (const auto& vs : owner_.impl_->visit_schedule) {
    if (!c.is_linear(vs.layer)) continue;
    const std::size_t sv = static_cast<std::size_t>(vs.visit);
    auto& sctx = *owner_.impl_->stages[static_cast<std::size_t>(owner_.impl_->layer_stage[static_cast<std::size_t>(vs.layer)])];
    CUDA_CHECK(cudaSetDevice(sctx.device_id));
    auto copy_d2d = [&](const DevBuf& src, DevBuf& dst) {
      if (src.bytes == 0 || !src.p) return;
      if (dst.bytes != src.bytes) dst = DevBuf(src.bytes);
      CUDA_CHECK(cudaMemcpyAsync(dst.p, src.p, src.bytes, cudaMemcpyDeviceToDevice, sctx.stream));
    };
    copy_d2d(st.gdn_conv_states[sv], slot->gdn_conv[sv]);
    copy_d2d(st.gdn_recurrent_states[sv], slot->gdn_rec[sv]);
  }
  owner_.impl_->sync_all_stages();
}

void Qwen4ExpGpuSession::truncate(std::size_t new_token_count) {
  auto& st = *state_;
  const std::size_t cur_len = st.committed_tokens.size();
  if (new_token_count > cur_len) {
    throw std::out_of_range("Qwen4ExpGpuSession::truncate: new_token_count exceeds committed tokens");
  }
  if (st.thermal_active) {
    throw std::logic_error("Qwen4ExpGpuSession::truncate: cannot truncate compacted Thermal KV session");
  }
  if (new_token_count == 0) {
    reset();
    return;
  }
  if (new_token_count == cur_len) return;

  const auto& c = owner_.config();
  auto restore_from_snap = [&](const StateImpl::RecurrentSnap& snap) {
    st.committed_tokens.resize(snap.token_count);
    st.ple_token_history = snap.ple_token_history;
    st.ple_conv_ring_pos = snap.ple_conv_ring_pos;
    st.idx_k_pooled_valid_blocks = snap.idx_k_pooled_valid_blocks;
    st.has_last_logits = false;
    st.last_logits.clear();

    ScopedCudaDevice dg(owner_.impl_->stages[0]->device_id);
    for (int il = 0; il < c.num_hidden_layers; ++il) {
      const std::size_t ilu = static_cast<std::size_t>(il);
      if (ilu >= snap.ple_conv.size() || snap.ple_conv[ilu].bytes == 0 || !snap.ple_conv[ilu].p) continue;
      auto& sctx = *owner_.impl_->stages[static_cast<std::size_t>(owner_.impl_->layer_stage[ilu])];
      CUDA_CHECK(cudaSetDevice(sctx.device_id));
      CUDA_CHECK(cudaMemcpyAsync(st.ple_conv_states[ilu].p, snap.ple_conv[ilu].p, snap.ple_conv[ilu].bytes,
                                 cudaMemcpyDeviceToDevice, sctx.stream));
    }
    for (const auto& vs : owner_.impl_->visit_schedule) {
      if (!c.is_linear(vs.layer)) continue;
      const std::size_t sv = static_cast<std::size_t>(vs.visit);
      auto& sctx = *owner_.impl_->stages[static_cast<std::size_t>(owner_.impl_->layer_stage[static_cast<std::size_t>(vs.layer)])];
      CUDA_CHECK(cudaSetDevice(sctx.device_id));
      if (sv < snap.gdn_conv.size() && snap.gdn_conv[sv].bytes > 0 && snap.gdn_conv[sv].p) {
        CUDA_CHECK(cudaMemcpyAsync(st.gdn_conv_states[sv].p, snap.gdn_conv[sv].p, snap.gdn_conv[sv].bytes,
                                   cudaMemcpyDeviceToDevice, sctx.stream));
      }
      if (sv < snap.gdn_rec.size() && snap.gdn_rec[sv].bytes > 0 && snap.gdn_rec[sv].p) {
        CUDA_CHECK(cudaMemcpyAsync(st.gdn_recurrent_states[sv].p, snap.gdn_rec[sv].p, snap.gdn_rec[sv].bytes,
                                   cudaMemcpyDeviceToDevice, sctx.stream));
      }
    }
    owner_.impl_->sync_all_stages();
  };

  auto prune_above = [&](std::size_t keep_len) {
    st.recurrent_snaps.erase(
        std::remove_if(st.recurrent_snaps.begin(), st.recurrent_snaps.end(),
                       [keep_len](const StateImpl::RecurrentSnap& s) { return !s.valid || s.token_count > keep_len; }),
        st.recurrent_snaps.end());
    if (st.verify_snap.valid && st.verify_snap.token_count > keep_len) {
      st.verify_snap.valid = false;
    }
  };

  // Path 1: Zero-copy KV + O(1) compact recurrent snapshot hit (exact match at new_token_count).
  if (st.verify_snap.valid && st.verify_snap.token_count == new_token_count) {
    restore_from_snap(st.verify_snap);
    prune_above(new_token_count);
    return;
  }
  const StateImpl::RecurrentSnap* best_snap = nullptr;
  for (const auto& snap : st.recurrent_snaps) {
    if (snap.valid && snap.token_count <= new_token_count) {
      if (best_snap == nullptr || snap.token_count > best_snap->token_count) {
        best_snap = &snap;
      }
    }
  }
  if (st.verify_snap.valid && st.verify_snap.token_count <= new_token_count) {
    if (best_snap == nullptr || st.verify_snap.token_count > best_snap->token_count) {
      best_snap = &st.verify_snap;
    }
  }
  if (best_snap != nullptr && best_snap->token_count == new_token_count) {
    restore_from_snap(*best_snap);
    prune_above(new_token_count);
    return;
  }

  // Path 2: Nearest earlier compact snapshot -> zero-copy KV for [0..snap_len), replay only tail delta.
  if (best_snap != nullptr && best_snap->token_count > 0 && best_snap->token_count < new_token_count) {
    const std::size_t snap_len = best_snap->token_count;
    std::vector<std::int32_t> tail(st.committed_tokens.begin() + static_cast<std::ptrdiff_t>(snap_len),
                                   st.committed_tokens.begin() + static_cast<std::ptrdiff_t>(new_token_count));
    restore_from_snap(*best_snap);
    prune_above(snap_len);
    owner_.forward_chunk_gpu(*this, tail, /*compute_last_logits=*/false, nullptr);
    return;
  }

  // Path 3: Safe checkpoint-free fallback -> preserve identity and replay exact prefix [0..new_token_count).
  std::vector<std::int32_t> prefix(st.committed_tokens.begin(),
                                   st.committed_tokens.begin() + static_cast<std::ptrdiff_t>(new_token_count));
  const BackendStateIdentity saved_id = st.identity;
  const bool saved_bypass = st.bypass_prefix_cache;
  reset();
  st.identity = saved_id;
  st.bypass_prefix_cache = saved_bypass;
  owner_.forward_chunk_gpu(*this, prefix, /*compute_last_logits=*/false, nullptr);
}

std::size_t Qwen4ExpGpuSession::restorable_prefix_len(std::size_t max_prefix_len) const noexcept {
  if (state_->thermal_active) return 0;
  const std::size_t tip = state_->committed_tokens.size();
  return (tip > 0 && max_prefix_len > 0) ? std::min(tip, max_prefix_len) : 0;
}

bool Qwen4ExpGpuSession::try_restore_prefix(std::size_t token_count) {
  if (state_->thermal_active || token_count == 0 || token_count > state_->committed_tokens.size()) return false;
  if (token_count == state_->committed_tokens.size()) return true;
  truncate(token_count);
  return state_->committed_tokens.size() == token_count;
}

Qwen4ExpGpuBackend::Qwen4ExpGpuBackend(const Qwen4ExpGpuLoadOptions& options) {
  const auto t0 = std::chrono::steady_clock::now();

  int dev_count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&dev_count));
  std::vector<int> devices = options.device_ids;
  if (devices.empty()) devices.push_back(options.device_id);
  for (int d : devices) {
    if (d < 0 || d >= dev_count) {
      throw std::invalid_argument("Qwen4ExpGpuBackend: invalid CUDA device_id " + std::to_string(d) +
                                  " (visible devices=" + std::to_string(dev_count) + ")");
    }
  }

  ScopedCudaDevice dev_guard(devices[0]);
  impl_ = std::make_unique<Impl>(options);
  impl_->opts.prefill_chunk = std::max(1, options.prefill_chunk);
  auto env_off = [](const char* k) -> bool {
    const char* v = std::getenv(k);
    return v && v[0] == '0';
  };
  auto env_on = [](const char* k) -> bool {
    const char* v = std::getenv(k);
    return v && v[0] == '1';
  };
  if (env_on("INGINE_QWEN4EXP_KV_Q4")) impl_->opts.kv_q4 = true;
  if (env_off("INGINE_QWEN4EXP_QSA_K_ONLY_BELOW_2K")) impl_->opts.use_qsa_k_only_below_2k = false;
  if (env_off("INGINE_QWEN4EXP_QSA_POOLED_CACHE")) impl_->opts.use_qsa_pooled_cache = false;
  if (env_off("INGINE_QWEN4EXP_QSA_SPLITK")) impl_->opts.use_qsa_splitk = false;
  if (env_off("INGINE_QWEN4EXP_FUSED_PLE_KV")) impl_->opts.use_fused_ple_kv = false;
  if (env_off("INGINE_QWEN4EXP_PLE_CONV_RING")) impl_->opts.use_ple_conv_ring = false;
  if (env_off("INGINE_QWEN4EXP_FUSED_IN_PROJ_BA")) impl_->opts.use_fused_in_proj_ba = false;
  if (env_off("INGINE_QWEN4EXP_GDN_CONV_RING")) impl_->opts.use_gdn_conv_ring = false;
  impl_->devices = devices;

  impl_->resolved_cfg = impl_->cfg();
  if (options.loop_start_layer >= 0) impl_->resolved_cfg.loop_start_layer = options.loop_start_layer;
  if (options.loop_end_layer >= 0) impl_->resolved_cfg.loop_end_layer = options.loop_end_layer;
  if (options.loop_passes > 0) impl_->resolved_cfg.loop_passes = options.loop_passes;
  impl_->resolved_cfg.finalize_and_validate();
  impl_->visit_schedule = impl_->resolved_cfg.visit_schedule();
  const auto& c = impl_->resolved_cfg;
  const bool is_elastic = impl_->is_elastic;
  impl_->park_vram_budget = options.park_vram_bytes;
  impl_->park_host_budget = options.park_host_bytes;
  impl_->cache_stats.vram_budget_bytes = static_cast<std::size_t>(impl_->park_vram_budget);
  impl_->cache_stats.host_budget_bytes = static_cast<std::size_t>(impl_->park_host_budget);
  if (options.qsa_top_k < -1) {
    throw std::invalid_argument("Qwen4ExpGpuBackend: qsa_top_k must be >= -1");
  }
  if (options.qsa_sink_tokens < 0 || options.qsa_local_tokens < 0) {
    throw std::invalid_argument("Qwen4ExpGpuBackend: qsa_sink_tokens and qsa_local_tokens must be >= 0");
  }
  impl_->qsa_sink_tokens = options.qsa_sink_tokens;
  impl_->qsa_local_tokens = options.qsa_local_tokens;
  if (!options.qsa_widen_schedule.empty()) {
    impl_->qsa_widen_schedule = ingine::QsaWidenSchedule::parse(options.qsa_widen_schedule);
  }
  if (c.ple_head_dim > 0) {
    const auto ple_geom = compute_ple_cache_geometry(c.ple_head_dim, options.ple_cache_bytes);
    impl_->ple_cache_sets = ple_geom.num_sets;
    impl_->ple_cache_slots = ple_geom.num_slots;
    impl_->ple_cache_alloc_bytes = ple_geom.alloc_bytes;
    load_stats_.ple_cache_slots = static_cast<std::uint64_t>(ple_geom.num_slots);
    load_stats_.ple_cache_bytes = ple_geom.alloc_bytes;
    if (is_elastic) {
      load_stats_.ple_mmap_active = impl_->elastic->ple_mmap_active();
      load_stats_.ple_mmap_bytes = impl_->elastic->ple_mmap_bytes();
      if (impl_->elastic->has_embedded_ple()) {
        impl_->ensure_ple_cache_allocated(static_cast<std::size_t>(c.ple_head_dim));
        load_stats_.ple_cache_pinned = impl_->ple_cache_is_pinned;
      }
    }
  }
  load_stats_.pins_verified = impl_->ckpt_id().shard_digests_verified;
  const int n_layers = c.num_hidden_layers;
  const int n_stages = static_cast<int>(devices.size());
  if (n_stages > n_layers) {
    throw std::invalid_argument("Qwen4ExpGpuBackend: more pipeline stages (" + std::to_string(n_stages) +
                                ") than hidden layers (" + std::to_string(n_layers) + ")");
  }

  // Resolve optional per-stage VRAM caps (explicit option takes precedence over INGINE_PP_VRAM_CAPS_MB).
  std::vector<std::uint64_t> stage_caps(static_cast<std::size_t>(n_stages), 0ull);
  if (!options.stage_vram_cap_bytes.empty()) {
    if (options.stage_vram_cap_bytes.size() != static_cast<std::size_t>(n_stages)) {
      throw std::invalid_argument("Qwen4ExpGpuBackend: stage_vram_cap_bytes length (" +
                                  std::to_string(options.stage_vram_cap_bytes.size()) + ") must match stage count (" +
                                  std::to_string(n_stages) + ")");
    }
    stage_caps = options.stage_vram_cap_bytes;
  } else if (const char* cap_env = std::getenv("INGINE_PP_VRAM_CAPS_MB"); cap_env && *cap_env) {
    const auto caps_mb = parse_pp_vram_caps_mb_csv(cap_env, "INGINE_PP_VRAM_CAPS_MB");
    if (caps_mb.size() != static_cast<std::size_t>(n_stages)) {
      throw std::invalid_argument("Qwen4ExpGpuBackend: INGINE_PP_VRAM_CAPS_MB length (" +
                                  std::to_string(caps_mb.size()) + ") must match stage count (" +
                                  std::to_string(n_stages) + ")");
    }
    for (int st = 0; st < n_stages; ++st) {
      stage_caps[static_cast<std::size_t>(st)] = static_cast<std::uint64_t>(caps_mb[static_cast<std::size_t>(st)]) *
                                                 1024ull * 1024ull;
    }
  }

  // Partition layers across stages via exact minimax-headroom DP (respects explicit split_layer for 2-stage PP).
  impl_->layer_stage.assign(static_cast<std::size_t>(n_layers), 0);
  load_stats_.stage_layer_counts.assign(static_cast<std::size_t>(n_stages), 0);
  if (n_stages == 1) {
    load_stats_.stage_layer_counts[0] = n_layers;
  } else {
    const bool has_output_w_pre =
        is_elastic ? (impl_->elastic->find_tensor("output.weight") != nullptr)
                   : (impl_->gguf->find_tensor("output.weight") != nullptr);

    std::vector<std::uint64_t> full_layer_cost(static_cast<std::size_t>(n_layers), 0ull);
    std::vector<std::uint64_t> resident_layer_cost(static_cast<std::size_t>(n_layers), 0ull);
    std::uint64_t head_cost = 0ull;
    bool has_experts = false;
    auto add_tensor_cost = [&](const std::string& tname, std::uint64_t nbytes) {
      if (tname.rfind("blk.", 0) == 0) {
        const std::size_t dot = tname.find('.', 4);
        if (dot != std::string::npos) {
          try {
            const int il = std::stoi(tname.substr(4, dot - 4));
            if (il >= 0 && il < n_layers) {
              full_layer_cost[static_cast<std::size_t>(il)] += nbytes;
              if (is_routed_moe_tensor_name(tname)) {
                has_experts = true;
              } else {
                resident_layer_cost[static_cast<std::size_t>(il)] += nbytes;
              }
              return;
            }
          } catch (...) {
          }
        }
      }
      if (tname.rfind("output", 0) == 0) {
        head_cost += nbytes;
      } else if (!has_output_w_pre && tname.rfind("token_embd", 0) == 0) {
        head_cost += nbytes;
      }
    };
    if (is_elastic) {
      for (const auto& [name, entry] : impl_->elastic->tensors()) add_tensor_cost(name, entry.byte_size);
    } else {
      for (const auto& [name, entry] : impl_->gguf->tensors()) add_tensor_cost(name, entry.byte_size);
    }
    for (const auto& vs : impl_->visit_schedule) {
      const std::uint64_t kv_b = qwen4exp_visit_kv_state_bytes(
          c, vs, options.max_ctx, impl_->opts.kv_bf16, impl_->opts.kv_q4, impl_->opts.use_qsa_pooled_cache);
      full_layer_cost[static_cast<std::size_t>(vs.layer)] += kv_b;
      resident_layer_cost[static_cast<std::size_t>(vs.layer)] += kv_b;
    }

    std::unordered_map<int, int> dev_stage_cnt;
    for (int d : devices) ++dev_stage_cnt[d];

    std::vector<std::uint64_t> stage_free_bytes(static_cast<std::size_t>(n_stages), 0ull);
    std::uint64_t min_stage_free = std::numeric_limits<std::uint64_t>::max();
    for (int st = 0; st < n_stages; ++st) {
      const int d = devices[static_cast<std::size_t>(st)];
      CUDA_CHECK(cudaSetDevice(d));
      std::size_t f = 0, t = 0;
      CUDA_CHECK(cudaMemGetInfo(&f, &t));
      std::uint64_t eff_free = static_cast<std::uint64_t>(f);
      if (stage_caps[static_cast<std::size_t>(st)] > 0) {
        eff_free = std::min(eff_free, stage_caps[static_cast<std::size_t>(st)]);
      } else {
        eff_free /= static_cast<std::uint64_t>(std::max(1, dev_stage_cnt[d]));
      }
      stage_free_bytes[static_cast<std::size_t>(st)] = eff_free;
      min_stage_free = std::min(min_stage_free, eff_free);
    }

    const std::uint64_t fixed_overhead =
        (min_stage_free >= 4ull * 1024ull * 1024ull * 1024ull) ? (512ull * 1024ull * 1024ull) : 0ull;
    Qwen4ExpPpStagePlan plan = plan_qwen4exp_pp_stages(full_layer_cost, /*embed_cost=*/0ull, head_cost, fixed_overhead,
                                                       stage_free_bytes, options.split_layer);
    bool used_tiered_plan = false;
    const std::int64_t min_all_res_headroom =
        (min_stage_free >= 4ull * 1024ull * 1024ull * 1024ull)
            ? static_cast<std::int64_t>(1024ull * 1024ull * 1024ull)
            : 0ll;
    if (options.split_layer == 0 && has_experts &&
        (options.expert_cache_bytes > 0 || plan.min_headroom_bytes < min_all_res_headroom)) {
      // Full model + KV does not fit AllResident with safety margin across all stages; optimize contiguous split
      // for mandatory resident cost (dense + KV + output_head) so Mode B LRU cache maximizes min headroom per card.
      plan = plan_qwen4exp_pp_stages(resident_layer_cost, /*embed_cost=*/0ull, head_cost, fixed_overhead,
                                     stage_free_bytes, 0);
      used_tiered_plan = true;
    }

    impl_->layer_stage = plan.layer_stage;
    impl_->split_layer = plan.split_layer;
    load_stats_.stage_layer_counts = plan.stage_layer_counts;

    std::fprintf(stderr, "[qwen4exp-pp] stages=%d plan=%s kv=%s max_ctx=%d layers=[", n_stages,
                 used_tiered_plan ? "tiered-resident-dp" : "all-resident-dp", options.kv_bf16 ? "bf16" : "f32",
                 options.max_ctx);
    for (int st = 0; st < n_stages; ++st) {
      std::fprintf(stderr, "%s%d", st > 0 ? "," : "", plan.stage_layer_counts[static_cast<std::size_t>(st)]);
    }
    std::fprintf(stderr, "] eff_vram_MiB=[");
    for (int st = 0; st < n_stages; ++st) {
      std::fprintf(stderr, "%s%llu", st > 0 ? "," : "",
                   static_cast<unsigned long long>(stage_free_bytes[static_cast<std::size_t>(st)] >> 20));
    }
    std::fprintf(stderr, "] est_headroom_MiB=[");
    for (int st = 0; st < n_stages; ++st) {
      std::fprintf(stderr, "%s%lld", st > 0 ? "," : "",
                   static_cast<long long>(plan.stage_headroom[static_cast<std::size_t>(st)] / (1024ll * 1024ll)));
    }
    std::fprintf(stderr, "]\n");
  }

  // Create per-stage streams, events, and per-hop byte-exact startup P2P probes (fail-closed IOMMU guard).
  const bool disable_p2p = options.disable_p2p || env_flag_truthy("INGINE_PP_DISABLE_P2P");
  const bool force_fail_all = env_flag_truthy("INGINE_PP_FORCE_P2P_PROBE_FAIL");
  const auto force_fail_hops = parse_env_int_set("INGINE_PP_FORCE_P2P_PROBE_FAIL_HOPS");
  load_stats_.p2p_disabled_by_user = disable_p2p;

  impl_->stages.reserve(static_cast<std::size_t>(n_stages));
  bool all_distinct_hops_p2p = (n_stages >= 2);
  bool any_distinct_hop = false;
  for (int st = 0; st < n_stages; ++st) {
    auto ctx = std::make_unique<StageCtx>();
    ctx->device_id = devices[static_cast<std::size_t>(st)];
    CUDA_CHECK(cudaSetDevice(ctx->device_id));
    CUDA_CHECK(cudaStreamCreate(&ctx->stream));
    CUDA_CHECK(cudaEventCreateWithFlags(&ctx->xfer_ready, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ctx->xfer_consumed, cudaEventDisableTiming));
    if (st > 0) {
      const int prev_dev = devices[static_cast<std::size_t>(st - 1)];
      const int hop_idx = st - 1;
      const bool hop_force_fail = force_fail_all || (force_fail_hops.count(hop_idx) > 0);
      const Qwen4ExpPpHopStatus hop =
          probe_qwen4exp_pp_hop(st - 1, st, prev_dev, ctx->device_id, disable_p2p, hop_force_fail);
      load_stats_.pp_hops.push_back(hop);
      if (prev_dev != ctx->device_id) {
        any_distinct_hop = true;
        ctx->p2p_from_prev = hop.p2p_enabled;
        if (!hop.p2p_enabled) all_distinct_hops_p2p = false;
      }
      std::fprintf(stderr, "[qwen4exp-pp] hop %d st%d(gpu%d)->st%d(gpu%d): p2p=%s%s (%s)\n", hop_idx, st - 1, prev_dev,
                   st, ctx->device_id, hop.p2p_enabled ? "ON" : "OFF host_staging",
                   hop.corrupted ? " [FAIL-CLOSED]" : "", hop.detail.c_str());
    }
    impl_->stages.push_back(std::move(ctx));
  }
  load_stats_.device_ids = devices;
  load_stats_.split_layer = impl_->split_layer;
  load_stats_.peer_access_enabled = any_distinct_hop && all_distinct_hops_p2p;

  impl_->full_visit_indices.clear();
  impl_->full_visit_to_store_idx.assign(impl_->visit_schedule.size(), -1);
  for (const auto& vs : impl_->visit_schedule) {
    auto& sctx = *impl_->stages[static_cast<std::size_t>(impl_->layer_stage[static_cast<std::size_t>(vs.layer)])];
    if (c.is_ple(vs.layer) && vs.pass == 0) sctx.has_ple = true;
    if (c.is_linear(vs.layer)) {
      sctx.has_linear = true;
    } else {
      sctx.has_full = true;
      impl_->full_visit_to_store_idx[static_cast<std::size_t>(vs.visit)] =
          static_cast<int>(impl_->full_visit_indices.size());
      impl_->full_visit_indices.push_back(vs.visit);
    }
  }

  auto is_supported_gpu_ggml_type = [](std::uint32_t tid) noexcept {
    switch (tid) {
      case 0:
      case 1:
      case 2:
      case 7:
      case 8:
      case 12:
      case 13:
      case 14:
      case 30: return true;
      default: return false;
    }
  };
  auto to_elastic_weight_format = [](ElasticTensorKind kind, const std::string& ctx) -> ElasticWeightFormat {
    if (kind == ElasticTensorKind::Nvfp4) return ElasticWeightFormat::Nvfp4;
    if (kind == ElasticTensorKind::Atlas3) return ElasticWeightFormat::Atlas3;
    if (kind == ElasticTensorKind::Atlas2) return ElasticWeightFormat::Atlas2;
    throw std::invalid_argument("Qwen4ExpGpuBackend: unsupported packed Elastic format on " + ctx);
  };

  int active_stage = 0;
  auto set_stage = [&](int st) {
    active_stage = st;
    CUDA_CHECK(cudaSetDevice(impl_->stages[static_cast<std::size_t>(st)]->device_id));
  };
  auto track_stage_bytes = [&](std::uint64_t b) {
    impl_->stages[static_cast<std::size_t>(active_stage)]->allocated_bytes += b;
  };

  auto upload_f32 = [&](const std::string& name, std::initializer_list<std::int64_t> expected_shape) -> DevBuf {
    std::vector<std::int64_t> sh(expected_shape.begin(), expected_shape.end());
    std::uint64_t expected_numel = 1;
    for (std::int64_t d : sh) {
      if (d <= 0) throw std::invalid_argument("Qwen4ExpGpuBackend: invalid expected shape on " + name);
      expected_numel *= static_cast<std::uint64_t>(d);
    }
    std::vector<float> v;
    if (is_elastic) {
      const auto& e = impl_->elastic->validate_f32_tensor(name, sh);
      v = impl_->elastic->read_tensor_f32(e);
    } else {
      const auto& e = impl_->gguf->require_tensor(name);
      if (e.numel() != expected_numel) {
        throw std::invalid_argument("Qwen4ExpGpuBackend: GGUF tensor numel mismatch on " + name);
      }
      v = impl_->gguf->read_tensor_f32(e);
    }
    if (v.size() != expected_numel) {
      throw std::invalid_argument("Qwen4ExpGpuBackend: decoded F32 count mismatch on " + name);
    }
    DevBuf b(v.size() * sizeof(float));
    CUDA_CHECK(cudaMemcpy(b.p, v.data(), b.bytes, cudaMemcpyHostToDevice));
    load_stats_.dense_device_bytes += b.bytes;
    track_stage_bytes(b.bytes);
    return b;
  };
  auto upload_quant = [&](const std::string& name, int expected_out, int expected_in) -> DevQuantWeight {
    if (expected_out <= 0 || expected_in <= 0) {
      throw std::invalid_argument("Qwen4ExpGpuBackend: invalid expected linear shape on " + name);
    }
    if (!is_elastic) {
      const auto& e = impl_->gguf->require_tensor(name);
      if (!is_supported_gpu_ggml_type(e.type_id)) {
        throw std::invalid_argument("Qwen4ExpGpuBackend: unsupported GPU GGML type_id " + std::to_string(e.type_id) +
                                    " on " + name);
      }
      if (e.dims.size() != 2 || e.dims[0] != static_cast<std::uint64_t>(expected_in) ||
          e.dims[1] != static_cast<std::uint64_t>(expected_out)) {
        throw std::invalid_argument("Qwen4ExpGpuBackend: GGUF linear shape mismatch on " + name);
      }
      const std::uint64_t expected_bytes = static_cast<std::uint64_t>(expected_out) * e.row_bytes();
      if (e.byte_size != expected_bytes) {
        throw std::invalid_argument("Qwen4ExpGpuBackend: GGUF linear byte size mismatch on " + name);
      }
      const auto raw = impl_->gguf->read_tensor_raw(e);
      if (raw.size() != expected_bytes) {
        throw std::invalid_argument("Qwen4ExpGpuBackend: GGUF raw payload size mismatch on " + name);
      }
      DevQuantWeight w;
      w.kind = DevQuantWeight::Kind::Ggml;
      w.type_id = e.type_id;
      w.in_features = expected_in;
      w.out_features = expected_out;
      w.buf = DevBuf(raw.size());
      CUDA_CHECK(cudaMemcpy(w.buf.p, raw.data(), raw.size(), cudaMemcpyHostToDevice));
      load_stats_.dense_device_bytes += w.buf.bytes;
      track_stage_bytes(w.buf.bytes);
      return w;
    }
    const auto& es = *impl_->elastic;
    const ElasticLinearLayout lay = es.validate_dense_linear(name, expected_out, expected_in);
    DevQuantWeight w;
    w.out_features = lay.out_features;
    w.in_features = lay.in_features;
    if (lay.kind == ElasticTensorKind::Fp8Block128) {
      w.kind = DevQuantWeight::Kind::Fp8Block128;
      w.block_n = es.fp8_block_n();
      w.block_k = es.fp8_block_k();
      const auto raw = es.read_tensor_raw(*lay.weight);
      if (raw.size() != lay.expected_weight_bytes) {
        throw std::invalid_argument("Qwen4ExpGpuBackend: block-FP8 weight byte size mismatch on " + name);
      }
      const auto sc = es.read_tensor_f32(*lay.scale);
      if (sc.size() * sizeof(float) != lay.expected_scale_bytes) {
        throw std::invalid_argument("Qwen4ExpGpuBackend: block-FP8 scale count mismatch on " + name);
      }
      w.buf = DevBuf(raw.size());
      w.scales = DevBuf(sc.size() * sizeof(float));
      CUDA_CHECK(cudaMemcpy(w.buf.p, raw.data(), raw.size(), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(w.scales.p, sc.data(), w.scales.bytes, cudaMemcpyHostToDevice));
      load_stats_.dense_device_bytes += w.buf.bytes + w.scales.bytes;
      track_stage_bytes(w.buf.bytes + w.scales.bytes);
      return w;
    }
    if (lay.kind == ElasticTensorKind::Fp8) {
      w.kind = DevQuantWeight::Kind::Fp8;
      w.scale = es.read_scalar_f32(*lay.scale);
      const auto raw = es.read_tensor_raw(*lay.weight);
      if (raw.size() != lay.expected_weight_bytes) {
        throw std::invalid_argument("Qwen4ExpGpuBackend: FP8 weight byte size mismatch on " + name);
      }
      w.buf = DevBuf(raw.size());
      CUDA_CHECK(cudaMemcpy(w.buf.p, raw.data(), raw.size(), cudaMemcpyHostToDevice));
      load_stats_.dense_device_bytes += w.buf.bytes;
      track_stage_bytes(w.buf.bytes);
      return w;
    }
    if (lay.kind == ElasticTensorKind::Nvfp4 || lay.kind == ElasticTensorKind::Atlas3 ||
        lay.kind == ElasticTensorKind::Atlas2) {
      w.kind = (lay.kind == ElasticTensorKind::Nvfp4)
                   ? DevQuantWeight::Kind::Nvfp4
                   : (lay.kind == ElasticTensorKind::Atlas3 ? DevQuantWeight::Kind::Atlas3
                                                            : DevQuantWeight::Kind::Atlas2);
      w.scale = es.read_scalar_f32(*lay.scale_2);
      const auto raw_c = es.read_tensor_raw(*lay.weight);
      const auto raw_s = es.read_tensor_raw(*lay.scale);
      if (raw_c.size() != lay.expected_weight_bytes || raw_s.size() != lay.expected_scale_bytes) {
        throw std::invalid_argument("Qwen4ExpGpuBackend: packed dense byte size mismatch on " + name);
      }
      w.buf = DevBuf(raw_c.size());
      w.scales = DevBuf(raw_s.size());
      CUDA_CHECK(cudaMemcpy(w.buf.p, raw_c.data(), raw_c.size(), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(w.scales.p, raw_s.data(), raw_s.size(), cudaMemcpyHostToDevice));
      load_stats_.dense_device_bytes += w.buf.bytes + w.scales.bytes;
      track_stage_bytes(w.buf.bytes + w.scales.bytes);
      return w;
    }
    if (lay.kind == ElasticTensorKind::F32 || lay.kind == ElasticTensorKind::Bf16) {
      w.kind = DevQuantWeight::Kind::Ggml;
      w.type_id = (lay.kind == ElasticTensorKind::Bf16) ? 30u : 0u;
      const auto raw = es.read_tensor_raw(*lay.weight);
      if (raw.size() != lay.expected_weight_bytes) {
        throw std::invalid_argument("Qwen4ExpGpuBackend: dense F32/BF16 byte size mismatch on " + name);
      }
      w.buf = DevBuf(raw.size());
      CUDA_CHECK(cudaMemcpy(w.buf.p, raw.data(), raw.size(), cudaMemcpyHostToDevice));
      load_stats_.dense_device_bytes += w.buf.bytes;
      track_stage_bytes(w.buf.bytes);
      return w;
    }
    throw std::invalid_argument("Qwen4ExpGpuBackend: unsupported Elastic linear format on " + name);
  };

  const int H = c.hidden_size, hc = c.hc_mult, hc_dim = c.hc_dim(), hc_lr = c.hc_low_rank;
  const int conv_dim = c.gdn_conv_dim(), val_dim = c.gdn_value_dim(), v_heads = c.ssm_time_step_rank;
  if (!is_elastic) {
    impl_->tok_embd_entry = &impl_->gguf->require_tensor("token_embd.weight");
    impl_->ple_table_entry = impl_->gguf->find_tensor("per_layer_token_embd.weight");
  }

  // Upload output norm/head onto the final pipeline stage.
  set_stage(n_stages - 1);
  impl_->output_hc_norm = upload_f32("output_hc_norm.weight", {hc_dim});
  impl_->output_hc_down = upload_quant("output_hc_down.weight", hc_lr, hc_dim);
  impl_->output_hc_up = upload_quant("output_hc_up.weight", hc_dim, hc_lr);
  const bool has_output_w =
      is_elastic ? (impl_->elastic->find_tensor("output.weight") != nullptr)
                 : (impl_->gguf->find_tensor("output.weight") != nullptr);
  impl_->output_weight = upload_quant(has_output_w ? "output.weight" : "token_embd.weight", c.vocab_size, H);

  impl_->layers.resize(static_cast<std::size_t>(n_layers));
  for (int il = 0; il < n_layers; ++il) {
    const int st = impl_->layer_stage[static_cast<std::size_t>(il)];
    set_stage(st);
    auto& sctx = *impl_->stages[static_cast<std::size_t>(st)];
    const std::string p = "blk." + std::to_string(il) + ".";
    auto& L = impl_->layers[static_cast<std::size_t>(il)];
    L.stage_idx = st;
    L.is_linear = c.is_linear(il);
    L.has_ple = c.is_ple(il);
    L.has_qsa = c.has_qsa(il);

    L.hc_attn_norm = upload_f32(p + "hc_attn_norm.weight", {hc_dim});
    L.hc_attn_down = upload_quant(p + "hc_attn_down.weight", hc_lr, hc_dim);
    L.hc_attn_up = upload_quant(p + "hc_attn_up.weight", hc_dim, hc_lr);
    L.hc_attn_inject = upload_quant(p + "hc_attn_inject.weight", hc, hc_dim);
    L.hc_ffn_norm = upload_f32(p + "hc_ffn_norm.weight", {hc_dim});
    L.hc_ffn_down = upload_quant(p + "hc_ffn_down.weight", hc_lr, hc_dim);
    L.hc_ffn_up = upload_quant(p + "hc_ffn_up.weight", hc_dim, hc_lr);
    L.hc_ffn_inject = upload_quant(p + "hc_ffn_inject.weight", hc, hc_dim);

    if (L.has_ple) {
      L.ple_key = upload_quant(p + "ple_key.weight", hc_dim, H);
      L.ple_value = upload_quant(p + "ple_value.weight", H, H);
      L.ple_norm_key = upload_f32(p + "ple_norm_key.weight", {hc_dim});
      L.ple_norm_query = upload_f32(p + "ple_norm_query.weight", {hc_dim});
      L.ple_norm_conv = upload_f32(p + "ple_norm_conv.weight", {hc_dim});
      L.ple_conv1d = upload_f32(p + "ple_conv1d.weight", {hc_dim, c.ple_conv_kernel});
    }

    if (L.is_linear) {
      L.attn_qkv = upload_quant(p + "attn_qkv.weight", conv_dim, H);
      L.attn_gate = upload_quant(p + "attn_gate.weight", val_dim, H);
      L.ssm_alpha = upload_quant(p + "ssm_alpha.weight", v_heads, H);
      L.ssm_beta = upload_quant(p + "ssm_beta.weight", v_heads, H);
      L.ssm_out = upload_quant(p + "ssm_out.weight", H, val_dim);
      L.ssm_conv1d = upload_f32(p + "ssm_conv1d.weight", {conv_dim, c.ssm_conv_kernel});
      L.ssm_dt_bias = upload_f32(p + "ssm_dt.bias", {v_heads});
      L.ssm_a = upload_f32(p + "ssm_a", {v_heads});
      L.ssm_norm = upload_f32(p + "ssm_norm.weight", {c.ssm_state_size});
    } else {
      L.attn_q = upload_quant(p + "attn_q.weight", c.full_q_out_dim(), H);
      L.attn_k = upload_quant(p + "attn_k.weight", c.full_kv_out_dim(), H);
      L.attn_v = upload_quant(p + "attn_v.weight", c.full_kv_out_dim(), H);
      L.attn_output = upload_quant(p + "attn_output.weight", H, c.num_attention_heads * c.head_dim);
      L.attn_q_norm = upload_f32(p + "attn_q_norm.weight", {c.head_dim});
      L.attn_k_norm = upload_f32(p + "attn_k_norm.weight", {c.head_dim});
      if (L.has_qsa) {
        L.idx_q_proj = upload_quant(p + "indexer.q_proj.weight", c.indexer_head_count * c.indexer_key_length, H);
        L.idx_k_proj = upload_quant(p + "indexer.k_proj.weight", c.indexer_key_length, H);
        L.idx_q_norm = upload_f32(p + "indexer.q_norm.weight", {c.indexer_key_length});
        L.idx_k_norm = upload_f32(p + "indexer.k_norm.weight", {c.indexer_key_length});
      }
    }

    L.ffn_gate_inp = upload_quant(p + "ffn_gate_inp.weight", c.expert_count, H);
    if (c.shared_expert_ffn_length > 0) {
      L.ffn_gate_inp_shexp = upload_f32(p + "ffn_gate_inp_shexp.weight", {H});
      L.ffn_gate_shexp = upload_quant(p + "ffn_gate_shexp.weight", c.shared_expert_ffn_length, H);
      L.ffn_up_shexp = upload_quant(p + "ffn_up_shexp.weight", c.shared_expert_ffn_length, H);
      L.ffn_down_shexp = upload_quant(p + "ffn_down_shexp.weight", H, c.shared_expert_ffn_length);
    }

    if (!is_elastic) {
      L.elastic_moe = false;
      auto bind_gguf_exp = [&](const std::string& name, int exp_in,
                               int exp_out) -> std::pair<const GgufTensorEntry*, std::size_t> {
        const auto& e = impl_->gguf->require_tensor(name);
        if (!is_supported_gpu_ggml_type(e.type_id)) {
          throw std::invalid_argument("Qwen4ExpGpuBackend: unsupported GPU GGML expert type_id " +
                                      std::to_string(e.type_id) + " on " + name);
        }
        if (e.dims.size() != 3 || e.dims[0] != static_cast<std::uint64_t>(exp_in) ||
            e.dims[1] != static_cast<std::uint64_t>(exp_out) ||
            e.dims[2] != static_cast<std::uint64_t>(c.expert_count)) {
          throw std::invalid_argument("Qwen4ExpGpuBackend: GGUF expert shape mismatch on " + name);
        }
        const std::uint64_t per_exp = static_cast<std::uint64_t>(exp_out) * e.row_bytes();
        if (e.byte_size != static_cast<std::uint64_t>(c.expert_count) * per_exp) {
          throw std::invalid_argument("Qwen4ExpGpuBackend: GGUF expert byte size mismatch on " + name);
        }
        return {&e, static_cast<std::size_t>(per_exp)};
      };
      std::tie(L.gate_exps_entry, L.gate_exp_bytes) = bind_gguf_exp(p + "ffn_gate_exps.weight", H, c.expert_ffn_length);
      std::tie(L.up_exps_entry, L.up_exp_bytes) = bind_gguf_exp(p + "ffn_up_exps.weight", H, c.expert_ffn_length);
      std::tie(L.down_exps_entry, L.down_exp_bytes) = bind_gguf_exp(p + "ffn_down_exps.weight", c.expert_ffn_length, H);
      sctx.expert_bytes_needed +=
          L.gate_exps_entry->byte_size + L.up_exps_entry->byte_size + L.down_exps_entry->byte_size;
    } else {
      const auto& es = *impl_->elastic;
      const ElasticExpertLayout gate_lay =
          es.validate_moe_experts(p + "ffn_gate_exps", c.expert_count, c.expert_ffn_length, H);
      const ElasticExpertLayout up_lay =
          es.validate_moe_experts(p + "ffn_up_exps", c.expert_count, c.expert_ffn_length, H);
      const ElasticExpertLayout down_lay =
          es.validate_moe_experts(p + "ffn_down_exps", c.expert_count, H, c.expert_ffn_length);
      const std::size_t exp_n = static_cast<std::size_t>(c.expert_count);

      if (gate_lay.kind == ElasticTensorKind::Fp8Block128) {
        if (up_lay.kind != ElasticTensorKind::Fp8Block128 || down_lay.kind != ElasticTensorKind::Fp8Block128) {
          throw std::invalid_argument("Qwen4ExpGpuBackend: mixed Fp8Block128 and non-Fp8Block128 MoE experts at layer " +
                                      std::to_string(il));
        }
        L.elastic_moe = false;
        L.fp8_block_moe = true;
        L.fp8_block_n = gate_lay.block_n;
        L.fp8_block_k = gate_lay.block_k;
        L.e_gate_w = gate_lay.weight;
        L.e_gate_s = gate_lay.scale;
        L.e_up_w = up_lay.weight;
        L.e_up_s = up_lay.scale;
        L.e_down_w = down_lay.weight;
        L.e_down_s = down_lay.scale;
        L.e_gate_w_vec = gate_lay.per_expert_weights;
        L.e_gate_s_vec = gate_lay.per_expert_scales;
        L.e_up_w_vec = up_lay.per_expert_weights;
        L.e_up_s_vec = up_lay.per_expert_scales;
        L.e_down_w_vec = down_lay.per_expert_weights;
        L.e_down_s_vec = down_lay.per_expert_scales;

        L.gate_code_bytes = static_cast<std::size_t>(gate_lay.per_expert_code_bytes);
        L.gate_scale_bytes = static_cast<std::size_t>(gate_lay.per_expert_scale_bytes);
        L.gate_scale_off = (L.gate_code_bytes + 3u) & ~std::size_t(3u);
        L.gate_scale_elems = L.gate_scale_bytes / sizeof(float);
        L.up_code_bytes = static_cast<std::size_t>(up_lay.per_expert_code_bytes);
        L.up_scale_bytes = static_cast<std::size_t>(up_lay.per_expert_scale_bytes);
        L.up_scale_off = (L.up_code_bytes + 3u) & ~std::size_t(3u);
        L.up_scale_elems = L.up_scale_bytes / sizeof(float);
        L.down_code_bytes = static_cast<std::size_t>(down_lay.per_expert_code_bytes);
        L.down_scale_bytes = static_cast<std::size_t>(down_lay.per_expert_scale_bytes);
        L.down_scale_off = (L.down_code_bytes + 3u) & ~std::size_t(3u);
        L.down_scale_elems = L.down_scale_bytes / sizeof(float);
        L.gate_exp_bytes = L.gate_scale_off + L.gate_scale_bytes;
        L.up_exp_bytes = L.up_scale_off + L.up_scale_bytes;
        L.down_exp_bytes = L.down_scale_off + L.down_scale_bytes;
        sctx.expert_bytes_needed +=
            exp_n * (L.gate_code_bytes + L.gate_scale_bytes + L.up_code_bytes + L.up_scale_bytes +
                     L.down_code_bytes + L.down_scale_bytes);
      } else {
        L.elastic_moe = true;
        L.fp8_block_moe = false;
        L.gate_moe_fmt = to_elastic_weight_format(gate_lay.kind, p + "ffn_gate_exps");
        L.up_moe_fmt = to_elastic_weight_format(up_lay.kind, p + "ffn_up_exps");
        L.down_moe_fmt = to_elastic_weight_format(down_lay.kind, p + "ffn_down_exps");
        L.e_gate_w = gate_lay.weight;
        L.e_gate_s = gate_lay.scale;
        L.e_up_w = up_lay.weight;
        L.e_up_s = up_lay.scale;
        L.e_down_w = down_lay.weight;
        L.e_down_s = down_lay.scale;

        L.gate_scale2 = es.read_tensor_f32(*gate_lay.scale_2);
        L.up_scale2 = es.read_tensor_f32(*up_lay.scale_2);
        L.down_scale2 = es.read_tensor_f32(*down_lay.scale_2);
        if (L.gate_scale2.size() != exp_n || L.up_scale2.size() != exp_n || L.down_scale2.size() != exp_n) {
          throw std::invalid_argument("Qwen4ExpGpuBackend: expert weight_scale_2 count mismatch at layer " +
                                      std::to_string(il));
        }

        L.gate_code_bytes = static_cast<std::size_t>(gate_lay.per_expert_code_bytes);
        L.gate_scale_bytes = static_cast<std::size_t>(gate_lay.per_expert_scale_bytes);
        L.up_code_bytes = static_cast<std::size_t>(up_lay.per_expert_code_bytes);
        L.up_scale_bytes = static_cast<std::size_t>(up_lay.per_expert_scale_bytes);
        L.down_code_bytes = static_cast<std::size_t>(down_lay.per_expert_code_bytes);
        L.down_scale_bytes = static_cast<std::size_t>(down_lay.per_expert_scale_bytes);
        L.gate_exp_bytes = L.gate_code_bytes + L.gate_scale_bytes;
        L.up_exp_bytes = L.up_code_bytes + L.up_scale_bytes;
        L.down_exp_bytes = L.down_code_bytes + L.down_scale_bytes;
        sctx.expert_bytes_needed += L.e_gate_w->byte_size + L.e_gate_s->byte_size + L.e_up_w->byte_size +
                                    L.e_up_s->byte_size + L.e_down_w->byte_size + L.e_down_s->byte_size +
                                    3ull * exp_n * sizeof(float);
      }
    }
    sctx.max_gate_exp_b = std::max(sctx.max_gate_exp_b, L.gate_exp_bytes);
    sctx.max_up_exp_b = std::max(sctx.max_up_exp_b, L.up_exp_bytes);
    sctx.max_down_exp_b = std::max(sctx.max_down_exp_b, L.down_exp_bytes);
  }

  // Allocate reusable GPU activation scratch buffers per stage sized for `P = prefill_chunk`.
  const std::size_t P = static_cast<std::size_t>(impl_->opts.prefill_chunk);
  const int max_ff = std::max(c.expert_ffn_length, std::max(1, c.shared_expert_ffn_length));
  int max_cr = 1;
  int num_qsa_layers = 0;
  for (int il = 0; il < n_layers; ++il) {
    if (c.has_qsa(il)) {
      max_cr = std::max(max_cr, c.compress_ratios[static_cast<std::size_t>(il)]);
      ++num_qsa_layers;
    }
  }
  for (const auto& vs : impl_->visit_schedule) {
    if (c.has_qsa(vs.layer)) {
      impl_->first_qsa_visit = vs.visit;
      break;
    }
  }
  impl_->qsa_stats.enabled = (num_qsa_layers > 0);
  impl_->qsa_stats.num_sidecar_layers = num_qsa_layers;
  impl_->qsa_stats.top_k_tokens = impl_->effective_qsa_top_k();
  impl_->qsa_stats.block_size = num_qsa_layers > 0 ? max_cr : 0;
  impl_->qsa_stats.sink_tokens = impl_->qsa_sink_tokens;
  impl_->qsa_stats.local_tokens = impl_->qsa_local_tokens;
  impl_->qsa_stats.schema_variant = is_elastic ? impl_->elastic->identity().schema_variant : "qwen4exp_gguf_native_qsa";

  const int init_qsa_budget = std::max(c.indexer_top_k, options.qsa_top_k);
  const int max_qsa_width = std::max(1, std::min(options.max_ctx, init_qsa_budget + max_cr - 1));

  for (int st = 0; st < n_stages; ++st) {
    set_stage(st);
    auto& sctx = *impl_->stages[static_cast<std::size_t>(st)];
    auto alloc_f32 = [&](std::size_t n) {
      DevBuf b(n * sizeof(float));
      load_stats_.scratch_device_bytes += b.bytes;
      sctx.allocated_bytes += b.bytes;
      return b;
    };
    if (st == 0) sctx.d_emb = alloc_f32(P * H);
    if (n_stages > 1) {
      CUDA_CHECK(cudaMallocHost(&sctx.h_stage_res, P * static_cast<std::size_t>(hc_dim) * sizeof(float)));
    }
    sctx.d_res_a = alloc_f32(P * hc_dim);
    sctx.d_res_b = alloc_f32(P * hc_dim);
    sctx.d_xn = alloc_f32(P * hc_dim);
    sctx.d_hc_lo = alloc_f32(P * hc_lr);
    sctx.d_hc_gate = alloc_f32(P * hc_dim);
    sctx.d_cur = alloc_f32(P * H);
    sctx.d_inject = alloc_f32(P * hc);
    sctx.d_block_out = alloc_f32(P * H);
    if (sctx.has_ple) {
      sctx.d_ple_emb = alloc_f32(P * H);
      sctx.d_ple_key_raw = alloc_f32(P * hc_dim);
      sctx.d_ple_val = alloc_f32(P * H);
      sctx.d_ple_key = alloc_f32(P * hc_dim);
      sctx.d_ple_q = alloc_f32(P * hc_dim);
      sctx.d_ple_gated = alloc_f32(P * hc_dim);
      sctx.d_ple_norm = alloc_f32(P * hc_dim);
      for (int r = 0; r < StageCtx::kHostRing; ++r) {
        CUDA_CHECK(cudaMallocHost(&sctx.h_ple_ring[r], P * static_cast<std::size_t>(H) * sizeof(float)));
        CUDA_CHECK(cudaEventCreateWithFlags(&sctx.h_ple_done[r], cudaEventDisableTiming));
      }
    }
    if (sctx.has_linear) {
      sctx.d_qkv = alloc_f32(P * c.gdn_conv_dim());
      sctx.d_z = alloc_f32(P * c.gdn_value_dim());
      sctx.d_alpha = alloc_f32(P * c.ssm_time_step_rank);
      sctx.d_beta = alloc_f32(P * c.ssm_time_step_rank);
      sctx.d_conv_tmp = alloc_f32(P * c.gdn_conv_dim());
      sctx.d_gdn_out = alloc_f32(P * c.gdn_value_dim());
    }
    if (sctx.has_full) {
      sctx.d_iq = alloc_f32(P * static_cast<std::size_t>(std::max(1, c.indexer_head_count * c.indexer_key_length)));
      sctx.d_ik = alloc_f32(P * static_cast<std::size_t>(std::max(1, c.indexer_key_length)));
      sctx.d_block_scores = alloc_f32(std::max<std::size_t>(1, static_cast<std::size_t>(options.max_ctx)));
      sctx.qsa_sel_stride = max_qsa_width;
      sctx.d_sel_pos = DevBuf(P * static_cast<std::size_t>(max_qsa_width) * sizeof(std::int32_t));
      load_stats_.scratch_device_bytes += sctx.d_sel_pos.bytes;
      sctx.allocated_bytes += sctx.d_sel_pos.bytes;
      sctx.d_qg = alloc_f32(P * c.full_q_out_dim());
      sctx.d_kr = alloc_f32(P * c.full_kv_out_dim());
      sctx.d_vr = alloc_f32(P * c.full_kv_out_dim());
      sctx.d_q_sc = alloc_f32(P * c.num_attention_heads * c.head_dim);
      sctx.d_g_sc = alloc_f32(P * c.num_attention_heads * c.head_dim);
      sctx.d_attn_out = alloc_f32(P * c.num_attention_heads * c.head_dim);
      if (impl_->opts.use_qsa_splitk && c.head_dim == 256) {
        sctx.d_qsa_split_scratch = alloc_f32(qsa_decode_splitk_scratch_floats(c.num_attention_heads));
      }
    }
    sctx.d_r_logits = alloc_f32(P * c.expert_count);
    sctx.d_r_exp = DevBuf(P * static_cast<std::size_t>(c.expert_used_count) * sizeof(std::int32_t));
    load_stats_.scratch_device_bytes += sctx.d_r_exp.bytes;
    sctx.allocated_bytes += sctx.d_r_exp.bytes;
    sctx.d_r_w = alloc_f32(P * c.expert_used_count);
    sctx.d_ff_g = alloc_f32(P * max_ff);
    sctx.d_ff_u = alloc_f32(P * max_ff);
    sctx.d_ff_act = alloc_f32(P * max_ff);
    sctx.d_ff_act_topk = alloc_f32(P * static_cast<std::size_t>(c.expert_used_count) * c.expert_ffn_length);
    sctx.d_e_out = alloc_f32(P * H);
    sctx.d_sh_out = alloc_f32(P * H);
    if (st == n_stages - 1) sctx.d_logits = alloc_f32(c.vocab_size);
  }

  // Allocate pinned host staging buffers once (bound to stage 0 for embedding events).
  set_stage(0);
  for (int r = 0; r < Impl::kHostRing; ++r) {
    CUDA_CHECK(cudaMallocHost(&impl_->h_emb_ring[r], P * static_cast<std::size_t>(H) * sizeof(float)));
    CUDA_CHECK(cudaEventCreateWithFlags(&impl_->h_emb_done[r], cudaEventDisableTiming));
  }
  CUDA_CHECK(cudaMallocHost(&impl_->h_logits_pinned, static_cast<std::size_t>(c.vocab_size) * sizeof(float)));
  const std::size_t max_route = P * static_cast<std::size_t>(c.expert_used_count);
  CUDA_CHECK(cudaMallocHost(&impl_->h_exps_pinned, max_route * sizeof(std::int32_t)));
  CUDA_CHECK(cudaMallocHost(&impl_->h_exp_w_pinned, max_route * sizeof(float)));
  CUDA_CHECK(cudaMallocHost(&impl_->h_moe_t_idx_pinned, max_route * sizeof(std::int32_t)));
  CUDA_CHECK(cudaMallocHost(&impl_->h_moe_tk_idx_pinned, max_route * sizeof(std::int32_t)));

  // Build capabilities & WorkerProfile BEFORE constructing default session.
  int cc_major = 8;
  (void)cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, devices[0]);
  profile_.family = ModelFamily::Qwen4Exp;
  profile_.model_id = c.model_name.empty() ? "Qwen3.8-Flash-Next" : c.model_name;
  profile_.gear = "gguf_tiered_moe";
  profile_.kv_cache_mode = "per_pass";
  profile_.tokenizer_format = "qwen3_bpe";
  profile_.chat_template_family = "chatml";
  profile_.max_ctx = options.max_ctx;
  profile_.max_batch = 1;
  profile_.capabilities.family = ModelFamily::Qwen4Exp;
  profile_.capabilities.backend_name = "qwen4exp-cuda";
  profile_.capabilities.architecture = c.architecture;
  profile_.capabilities.supports_text = true;
  profile_.capabilities.supports_prefix_cache = options.prefix_cache;
  profile_.capabilities.supports_host_park = (options.park_host_bytes > 0);
  profile_.capabilities.supports_images = false;
  profile_.capabilities.supports_continuous_batching = false;
  profile_.capabilities.supports_speculation = false;
  profile_.capabilities.supports_ngram_draft = true;
  profile_.capabilities.supports_persona_hooks = false;
  profile_.capabilities.supports_tiered_residency = true;
  profile_.capabilities.supports_logit_capture = true;
  profile_.capabilities.max_supported_batch = 1;
  profile_.capabilities.vocab_size = c.vocab_size;
  profile_.capabilities.max_position_embeddings = c.max_position_embeddings;

  auto& sid = profile_.state_identity;
  sid.family = ModelFamily::Qwen4Exp;
  sid.backend_name = "qwen4exp-cuda";
  sid.checkpoint = impl_->ckpt_id();
  const bool kv_q4_eff = impl_->opts.kv_q4 && (c.head_dim == 256);
  sid.state_layout_id =
      kv_q4_eff ? (options.kv_bf16 ? "qwen4exp_ple_gdn_qsa_q4_bf16_v3" : "qwen4exp_ple_gdn_qsa_q4_f32_v3")
                : (options.kv_bf16 ? "qwen4exp_ple_gdn_qsa_bf16_v2" : "qwen4exp_ple_gdn_qsa_f32_v1");
  sid.act_dtype = ActivationDtype::Fp32;
  const std::string kv_abi =
      kv_q4_eff ? (options.kv_bf16 ? ";kv=q4_0;qsa=bf16" : ";kv=q4_0;qsa=f32")
                : (options.kv_bf16 ? ";kv=bf16" : ";kv=f32");
  const std::string tc_abi = options.use_tc_prefill ? (cc_major < 8 ? ";prefill=tc_fp16" : ";prefill=tc_bf16") : "";
  sid.numeric_abi =
      is_elastic ? ("act=f32;weights=atlas_elastic_" + impl_->elastic->profile() + ";gdn=sigmoid_f32" + kv_abi + tc_abi)
                 : ("act=f32;weights=ggml_direct;gdn=sigmoid_f32" + kv_abi + tc_abi);
  sid.weight_precision = is_elastic ? ("atlas_elastic_" + impl_->elastic->profile()) : "gguf_mixed";
  sid.kv_format = kv_q4_eff ? (options.kv_bf16 ? "gdn_f32_kv_q4_0_qsa_bf16" : "gdn_f32_kv_q4_0_qsa_f32")
                            : (options.kv_bf16 ? "gdn_f32_kv_bf16_qsa_bf16" : "gdn_f32_kv_f32_qsa_f32");
  sid.kv_cache_mode = "per_pass";
  sid.gear = is_elastic ? "elastic_tiered_moe" : "gguf_tiered_moe";
  profile_.gear = sid.gear;
  sid.max_ctx = options.max_ctx;
  sid.prefill_chunk = impl_->opts.prefill_chunk;
  sid.family_state_fingerprint = c.canonical_fingerprint();

  // Construct default session so KV VRAM is accounted before deciding expert residency!
  impl_->default_session = std::unique_ptr<Qwen4ExpGpuSession>(new Qwen4ExpGpuSession(*this));
  load_stats_.kv_state_device_bytes = impl_->default_session->state_bytes();
  for (int st = 0; st < n_stages; ++st) {
    impl_->stages[static_cast<std::size_t>(st)]->allocated_bytes +=
        impl_->default_session->state_->stage_state_bytes[static_cast<std::size_t>(st)];
  }

  // Query live free VRAM per physical GPU AND enforce optional per-stage VRAM caps for Mode A vs Mode B!
  const std::uint64_t default_safety_margin = 1024ull * 1024ull * 1024ull;  // 1 GiB headroom per card
  std::unordered_map<int, std::uint64_t> phys_needed_experts;
  std::unordered_map<int, std::uint64_t> phys_avail_experts;
  std::unordered_map<int, int> phys_stage_count;
  for (int st = 0; st < n_stages; ++st) {
    const int d = impl_->stages[static_cast<std::size_t>(st)]->device_id;
    phys_needed_experts[d] += impl_->stages[static_cast<std::size_t>(st)]->expert_bytes_needed;
    ++phys_stage_count[d];
  }
  bool fits_all_resident = (options.expert_cache_bytes == 0);
  for (const auto& [d, needed] : phys_needed_experts) {
    CUDA_CHECK(cudaSetDevice(d));
    std::size_t free_v = 0, total_v = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_v, &total_v));
    const std::uint64_t avail = (free_v > default_safety_margin) ? (free_v - default_safety_margin) : 0ull;
    phys_avail_experts[d] = avail;
    if (needed > avail) fits_all_resident = false;
  }

  std::vector<std::uint64_t> stage_avail_experts(static_cast<std::size_t>(n_stages), 0ull);
  for (int st = 0; st < n_stages; ++st) {
    const auto& sctx = *impl_->stages[static_cast<std::size_t>(st)];
    const std::uint64_t live_share =
        phys_avail_experts[sctx.device_id] / static_cast<std::uint64_t>(std::max(1, phys_stage_count[sctx.device_id]));
    std::uint64_t avail = live_share;
    const std::uint64_t cap = stage_caps[static_cast<std::size_t>(st)];
    if (cap > 0) {
      const std::uint64_t cap_margin =
          (cap < 4ull * 1024ull * 1024ull * 1024ull) ? (cap / 8ull) : default_safety_margin;
      const std::uint64_t used_plus_margin = sctx.allocated_bytes + cap_margin;
      const std::uint64_t cap_rem = (cap > used_plus_margin) ? (cap - used_plus_margin) : 0ull;
      avail = std::min(live_share, cap_rem);
    }
    stage_avail_experts[static_cast<std::size_t>(st)] = avail;
    if (sctx.expert_bytes_needed > avail) fits_all_resident = false;
  }

  const std::string pp_suffix = (n_stages > 1) ? ("_pp" + std::to_string(n_stages)) : std::string();
  if (fits_all_resident) {
    // Mode A: All-Resident MoE across all pipeline stages (zero expert swaps, zero syncs on Elastic!).
    for (int il = 0; il < n_layers; ++il) {
      auto& L = impl_->layers[static_cast<std::size_t>(il)];
      set_stage(L.stage_idx);
      if (!is_elastic) {
        const auto g_raw = impl_->gguf->read_tensor_raw(*L.gate_exps_entry);
        const auto u_raw = impl_->gguf->read_tensor_raw(*L.up_exps_entry);
        const auto d_raw = impl_->gguf->read_tensor_raw(*L.down_exps_entry);
        L.gate_exps_dev = DevBuf(g_raw.size());
        L.up_exps_dev = DevBuf(u_raw.size());
        L.down_exps_dev = DevBuf(d_raw.size());
        CUDA_CHECK(cudaMemcpy(L.gate_exps_dev.p, g_raw.data(), g_raw.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(L.up_exps_dev.p, u_raw.data(), u_raw.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(L.down_exps_dev.p, d_raw.data(), d_raw.size(), cudaMemcpyHostToDevice));
        const std::uint64_t b = g_raw.size() + u_raw.size() + d_raw.size();
        load_stats_.expert_device_bytes += b;
        track_stage_bytes(b);
      } else if (L.fp8_block_moe) {
        const std::size_t exp_n = static_cast<std::size_t>(c.expert_count);
        auto up_fp8_exp = [&](const std::vector<const SafetensorsEntry*>& w_vec,
                              const std::vector<const SafetensorsEntry*>& s_vec, const SafetensorsEntry* w_3d,
                              const SafetensorsEntry* s_3d, std::size_t code_b, std::size_t scale_elems,
                              DevBuf& w_dst, DevBuf& s_dst) {
          std::vector<std::uint8_t> w_all(exp_n * code_b);
          std::vector<float> s_all(exp_n * scale_elems);
          if (!w_vec.empty()) {
            for (std::size_t e = 0; e < exp_n; ++e) {
              impl_->elastic->read_tensor_bytes(*w_vec[e], 0,
                                                std::span<std::uint8_t>(w_all.data() + e * code_b, code_b));
              const auto sc = impl_->elastic->read_tensor_f32(*s_vec[e]);
              if (sc.size() != scale_elems) {
                throw std::invalid_argument("Qwen4ExpGpuBackend: block-FP8 expert scale count mismatch");
              }
              std::memcpy(s_all.data() + e * scale_elems, sc.data(), scale_elems * sizeof(float));
            }
          } else {
            const auto raw = impl_->elastic->read_tensor_raw(*w_3d);
            if (raw.size() != w_all.size()) {
              throw std::invalid_argument("Qwen4ExpGpuBackend: stacked block-FP8 expert weight size mismatch");
            }
            w_all = raw;
            const auto sc = impl_->elastic->read_tensor_f32(*s_3d);
            if (sc.size() != s_all.size()) {
              throw std::invalid_argument("Qwen4ExpGpuBackend: stacked block-FP8 expert scale count mismatch");
            }
            s_all = sc;
          }
          w_dst = DevBuf(w_all.size());
          s_dst = DevBuf(s_all.size() * sizeof(float));
          CUDA_CHECK(cudaMemcpy(w_dst.p, w_all.data(), w_all.size(), cudaMemcpyHostToDevice));
          CUDA_CHECK(cudaMemcpy(s_dst.p, s_all.data(), s_dst.bytes, cudaMemcpyHostToDevice));
          load_stats_.expert_device_bytes += w_dst.bytes + s_dst.bytes;
          track_stage_bytes(w_dst.bytes + s_dst.bytes);
        };
        up_fp8_exp(L.e_gate_w_vec, L.e_gate_s_vec, L.e_gate_w, L.e_gate_s, L.gate_code_bytes, L.gate_scale_elems,
                   L.gate_exps_dev, L.gate_exps_scales_dev);
        up_fp8_exp(L.e_up_w_vec, L.e_up_s_vec, L.e_up_w, L.e_up_s, L.up_code_bytes, L.up_scale_elems, L.up_exps_dev,
                   L.up_exps_scales_dev);
        up_fp8_exp(L.e_down_w_vec, L.e_down_s_vec, L.e_down_w, L.e_down_s, L.down_code_bytes, L.down_scale_elems,
                   L.down_exps_dev, L.down_exps_scales_dev);
      } else {
        auto up_dev = [&](const SafetensorsEntry& e, std::size_t expected_total, DevBuf& dst) {
          const auto raw = impl_->elastic->read_tensor_raw(e);
          if (raw.size() != expected_total) {
            throw std::invalid_argument("Qwen4ExpGpuBackend: resident expert payload size mismatch on " + e.name);
          }
          dst = DevBuf(raw.size());
          CUDA_CHECK(cudaMemcpy(dst.p, raw.data(), raw.size(), cudaMemcpyHostToDevice));
          load_stats_.expert_device_bytes += raw.size();
          track_stage_bytes(raw.size());
        };
        auto up_scale2 = [&](const std::vector<float>& s2, DevBuf& dst) {
          dst = DevBuf(s2.size() * sizeof(float));
          CUDA_CHECK(cudaMemcpy(dst.p, s2.data(), dst.bytes, cudaMemcpyHostToDevice));
          load_stats_.expert_device_bytes += dst.bytes;
          track_stage_bytes(dst.bytes);
        };
        const std::size_t exp_n = static_cast<std::size_t>(c.expert_count);
        up_dev(*L.e_gate_w, exp_n * L.gate_code_bytes, L.gate_exps_dev);
        up_dev(*L.e_gate_s, exp_n * L.gate_scale_bytes, L.gate_exps_scales_dev);
        up_dev(*L.e_up_w, exp_n * L.up_code_bytes, L.up_exps_dev);
        up_dev(*L.e_up_s, exp_n * L.up_scale_bytes, L.up_exps_scales_dev);
        up_dev(*L.e_down_w, exp_n * L.down_code_bytes, L.down_exps_dev);
        up_dev(*L.e_down_s, exp_n * L.down_scale_bytes, L.down_exps_scales_dev);
        up_scale2(L.gate_scale2, L.gate_scale2_dev);
        up_scale2(L.up_scale2, L.up_scale2_dev);
        up_scale2(L.down_scale2, L.down_scale2_dev);
      }
    }
    load_stats_.all_experts_resident = true;
    profile_.gear = (is_elastic ? "elastic_all_resident" : "gguf_all_resident") + pp_suffix;
    sid.gear = profile_.gear;
  } else {
    // Mode B: Tiered LRU GPU Expert Cache per stage (works on 16/24/32 GB cards or forced cache-cap tests).
    for (int st = 0; st < n_stages; ++st) {
      set_stage(st);
      auto& sctx = *impl_->stages[static_cast<std::size_t>(st)];
      const std::size_t one_slot = sctx.max_gate_exp_b + sctx.max_up_exp_b + sctx.max_down_exp_b;
      const std::uint64_t avail_share = stage_avail_experts[static_cast<std::size_t>(st)];
      const std::uint64_t req_cap =
          options.expert_cache_bytes > 0 ? (options.expert_cache_bytes / static_cast<std::uint64_t>(n_stages)) : 0ull;
      const std::uint64_t budget = req_cap > 0 ? std::min<std::uint64_t>(req_cap, avail_share) : avail_share;
      const std::size_t slots = std::max<std::size_t>(static_cast<std::size_t>(c.expert_used_count),
                                                      one_slot > 0 ? static_cast<std::size_t>(budget / one_slot) : 0);
      sctx.expert_cache.init(slots, sctx.max_gate_exp_b, sctx.max_up_exp_b, sctx.max_down_exp_b);
      load_stats_.expert_device_bytes += sctx.expert_cache.bytes();
      load_stats_.expert_cache_slots += slots;
      sctx.allocated_bytes += sctx.expert_cache.bytes();
    }
    load_stats_.all_experts_resident = false;
    profile_.gear = (is_elastic ? "elastic_tiered_moe" : "gguf_tiered_moe") + pp_suffix;
    sid.gear = profile_.gear;
  }

  load_stats_.per_device_bytes.resize(static_cast<std::size_t>(n_stages), 0ull);
  for (int st = 0; st < n_stages; ++st) {
    load_stats_.per_device_bytes[static_cast<std::size_t>(st)] =
        impl_->stages[static_cast<std::size_t>(st)]->allocated_bytes;
  }
  if (!options.ple_overlay_path.empty()) {
    load_ple_overlay_file(options.ple_overlay_path);
  }
  load_stats_.load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

Qwen4ExpGpuBackend::~Qwen4ExpGpuBackend() = default;

const Qwen4ExpConfig& Qwen4ExpGpuBackend::config() const noexcept { return impl_->resolved_cfg; }
std::size_t Qwen4ExpGpuBackend::ple_cache_slots() const noexcept {
  return impl_->ple_cache_slots;
}

std::uint64_t Qwen4ExpGpuBackend::ple_cache_bytes() const noexcept {
  return impl_->ple_cache_alloc_bytes;
}

namespace {

constexpr char kPleOverlayMagic[8] = {'P', 'L', 'O', 'V', 'L', '0', '1', '\0'};
constexpr std::uint32_t kPleOverlayDtypeF32 = 1u;
constexpr std::uint32_t kPleOverlayDtypeBf16 = 2u;
constexpr std::uint64_t kPleOverlayHeaderBytes = 24ull;
constexpr std::uint64_t kMaxPleOverlayBytes = 64ull << 20;

float ple_bf16_u16_to_f32(std::uint16_t b) noexcept {
  const std::uint32_t u = static_cast<std::uint32_t>(b) << 16u;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

std::vector<std::uint8_t> read_ple_overlay_file_readonly(const std::filesystem::path& path) {
  const std::string raw = path.string();
  if (raw.empty() || raw.size() > 4096u) {
    throw std::invalid_argument("ple_overlay: path must be non-empty and <= 4096 bytes");
  }
  if (raw.find('\0') != std::string::npos) {
    throw std::invalid_argument("ple_overlay: path contains NUL byte");
  }
  for (const auto& part : path) {
    if (part == "..") {
      throw std::invalid_argument("ple_overlay: path traversal ('..') is forbidden");
    }
  }
  const int fd = ::open(raw.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0) {
    if (errno == ELOOP) {
      throw std::invalid_argument("ple_overlay: symlinks are forbidden: " + raw);
    }
    throw std::invalid_argument("ple_overlay: failed to open file: " + raw + " (" + std::strerror(errno) + ")");
  }
  struct FdGuard {
    int fd = -1;
    ~FdGuard() {
      if (fd >= 0) (void)::close(fd);
    }
  } guard{fd};

  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    throw std::invalid_argument("ple_overlay: fstat failed: " + raw);
  }
  if (!S_ISREG(st.st_mode)) {
    throw std::invalid_argument("ple_overlay: path is not a regular file: " + raw);
  }
  if (st.st_size <= 0 || static_cast<std::uint64_t>(st.st_size) > kMaxPleOverlayBytes) {
    throw std::invalid_argument("ple_overlay: file size must be in [1, 67108864] bytes");
  }
  std::vector<std::uint8_t> out(static_cast<std::size_t>(st.st_size));
  std::size_t total = 0;
  while (total < out.size()) {
    const ssize_t n = ::read(fd, out.data() + total, out.size() - total);
    if (n < 0) {
      if (errno == EINTR) continue;
      throw std::invalid_argument("ple_overlay: read failed: " + raw);
    }
    if (n == 0) break;
    total += static_cast<std::size_t>(n);
  }
  if (total != out.size()) {
    throw std::invalid_argument("ple_overlay: short read from file: " + raw);
  }
  std::uint8_t extra = 0;
  const ssize_t tail = ::read(fd, &extra, 1);
  if (tail > 0) {
    throw std::invalid_argument("ple_overlay: file grew during read: " + raw);
  }
  return out;
}

std::uint64_t canonical_ple_overlay_binary_bytes(std::size_t row_count, std::size_t ple_d) noexcept {
  return kPleOverlayHeaderBytes +
         static_cast<std::uint64_t>(row_count) * (8ull + static_cast<std::uint64_t>(ple_d) * sizeof(float));
}

std::vector<std::uint8_t> serialize_ple_overlay_binary(
    const std::unordered_map<std::uint64_t, std::vector<float>>& rows, std::size_t ple_d) {
  std::vector<std::uint64_t> sorted_keys;
  sorted_keys.reserve(rows.size());
  for (const auto& [k, _] : rows) sorted_keys.push_back(k);
  std::sort(sorted_keys.begin(), sorted_keys.end());

  const std::uint64_t total_bytes = canonical_ple_overlay_binary_bytes(sorted_keys.size(), ple_d);
  std::vector<std::uint8_t> out(static_cast<std::size_t>(total_bytes));
  const std::uint32_t dim_u32 = static_cast<std::uint32_t>(ple_d);
  const std::uint32_t dtype_u32 = kPleOverlayDtypeF32;
  const std::uint64_t count_u64 = static_cast<std::uint64_t>(sorted_keys.size());
  std::size_t off = 0;
  std::memcpy(out.data() + off, kPleOverlayMagic, 8);
  off += 8;
  std::memcpy(out.data() + off, &dim_u32, 4);
  off += 4;
  std::memcpy(out.data() + off, &dtype_u32, 4);
  off += 4;
  std::memcpy(out.data() + off, &count_u64, 8);
  off += 8;
  for (std::uint64_t rk : sorted_keys) {
    const auto& vec = rows.at(rk);
    std::memcpy(out.data() + off, &rk, 8);
    off += 8;
    std::memcpy(out.data() + off, vec.data(), ple_d * sizeof(float));
    off += ple_d * sizeof(float);
  }
  return out;
}

void parse_ple_overlay_binary_bytes(std::span<const std::uint8_t> raw_bytes, std::size_t ple_d,
                                    std::uint64_t total_rows,
                                    std::unordered_map<std::uint64_t, std::vector<float>>& out_rows) {
  if (raw_bytes.size() < kPleOverlayHeaderBytes) {
    throw std::invalid_argument("ple_overlay: binary payload truncated (< 24-byte header)");
  }
  if (raw_bytes.size() > kMaxPleOverlayBytes) {
    throw std::invalid_argument("ple_overlay: binary payload exceeds 64 MiB safety cap");
  }
  if (std::memcmp(raw_bytes.data(), kPleOverlayMagic, 8) != 0) {
    throw std::invalid_argument("ple_overlay: invalid binary magic (expected PLOVL01)");
  }
  std::uint32_t dim_u32 = 0;
  std::uint32_t dtype_u32 = 0;
  std::uint64_t count_u64 = 0;
  std::memcpy(&dim_u32, raw_bytes.data() + 8, 4);
  std::memcpy(&dtype_u32, raw_bytes.data() + 12, 4);
  std::memcpy(&count_u64, raw_bytes.data() + 16, 8);
  if (dim_u32 != ple_d) {
    throw std::invalid_argument("ple_overlay: binary ple_head_dim mismatch (got " + std::to_string(dim_u32) +
                                ", expected " + std::to_string(ple_d) + ")");
  }
  if (dtype_u32 != kPleOverlayDtypeF32 && dtype_u32 != kPleOverlayDtypeBf16) {
    throw std::invalid_argument("ple_overlay: unsupported binary dtype code " + std::to_string(dtype_u32));
  }
  if (count_u64 == 0) {
    throw std::invalid_argument("ple_overlay: binary overlay must contain at least 1 row");
  }
  const std::uint64_t elem_b = (dtype_u32 == kPleOverlayDtypeF32) ? 4ull : 2ull;
  const std::uint64_t rec_b = 8ull + static_cast<std::uint64_t>(ple_d) * elem_b;
  if (count_u64 > (kMaxPleOverlayBytes - kPleOverlayHeaderBytes) / rec_b) {
    throw std::invalid_argument("ple_overlay: binary row_count exceeds 64 MiB safety cap");
  }
  const std::uint64_t expected_sz = kPleOverlayHeaderBytes + count_u64 * rec_b;
  if (raw_bytes.size() != expected_sz) {
    throw std::invalid_argument("ple_overlay: binary payload size mismatch (got " + std::to_string(raw_bytes.size()) +
                                ", expected " + std::to_string(expected_sz) + ")");
  }
  std::size_t off = kPleOverlayHeaderBytes;
  for (std::uint64_t i = 0; i < count_u64; ++i) {
    std::uint64_t row_idx = 0;
    std::memcpy(&row_idx, raw_bytes.data() + off, 8);
    off += 8;
    if (row_idx >= total_rows) {
      throw std::out_of_range("ple_overlay: row_idx " + std::to_string(row_idx) + " >= ple_table_rows " +
                              std::to_string(total_rows));
    }
    std::vector<float> vals(ple_d);
    if (dtype_u32 == kPleOverlayDtypeF32) {
      std::memcpy(vals.data(), raw_bytes.data() + off, ple_d * sizeof(float));
      off += ple_d * sizeof(float);
    } else {
      for (std::size_t j = 0; j < ple_d; ++j) {
        std::uint16_t b = 0;
        std::memcpy(&b, raw_bytes.data() + off, 2);
        off += 2;
        vals[j] = ple_bf16_u16_to_f32(b);
      }
    }
    for (float v : vals) {
      if (!std::isfinite(v)) {
        throw std::invalid_argument("ple_overlay: non-finite value (NaN/Inf) in binary overlay");
      }
    }
    if (!out_rows.emplace(row_idx, std::move(vals)).second) {
      throw std::invalid_argument("ple_overlay: duplicate row_idx " + std::to_string(row_idx) + " in binary overlay");
    }
  }
}

}  // namespace

bool Qwen4ExpGpuBackend::supports_ple_overlay() const {
  return impl_->has_ple_table_backing();
}

ingine::model::PleOverlayStatus Qwen4ExpGpuBackend::ple_overlay_status() const {
  ingine::model::PleOverlayStatus st{};
  st.supported = impl_->has_ple_table_backing();
  st.base_ple_edits = 0;
  st.overlay_hits = impl_->ple_overlay_hits.load(std::memory_order_relaxed);
  st.ple_cache_hits = impl_->ple_cache_hits.load(std::memory_order_relaxed);
  st.ple_cache_misses = impl_->ple_cache_misses.load(std::memory_order_relaxed);
  st.ple_cache_evictions = impl_->ple_cache_evictions.load(std::memory_order_relaxed);
  st.ple_cache_bytes = impl_->ple_cache_alloc_bytes;
  st.ple_cache_slots = static_cast<std::uint64_t>(impl_->ple_cache_slots);
  st.ple_mmap_bytes = load_stats_.ple_mmap_bytes;
  st.ple_table_rows = impl_->ple_table_row_count();
  st.ple_head_dim = impl_->resolved_cfg.ple_head_dim;
  st.ple_n_heads = impl_->resolved_cfg.ple_n_heads();
  st.prefix_cache_invalidations = impl_->prefix_cache_invalidations.load(std::memory_order_relaxed);
  std::lock_guard<std::mutex> lk(impl_->ple_overlay_mu);
  if (impl_->ple_overlay && !impl_->ple_overlay->rows.empty()) {
    st.active = true;
    st.entry_count = static_cast<std::uint64_t>(impl_->ple_overlay->rows.size());
    st.overlay_bytes = impl_->ple_overlay->overlay_bytes;
    st.serialized_bytes = impl_->ple_overlay->serialized_bytes;
  }
  return st;
}

void Qwen4ExpGpuBackend::load_ple_overlay_file(const std::filesystem::path& path) {
  const std::vector<std::uint8_t> bytes = read_ple_overlay_file_readonly(path);
  if (bytes.size() >= 8u && std::memcmp(bytes.data(), kPleOverlayMagic, 8) == 0) {
    (void)install_ple_overlay_binary(bytes);
  } else {
    const std::string_view sv(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    (void)install_ple_overlay_json(sv);
  }
}

ingine::model::PleOverlayStatus Qwen4ExpGpuBackend::install_ple_overlay_binary(std::span<const std::uint8_t> bytes) {
  if (!impl_->has_ple_table_backing()) {
    throw std::invalid_argument("ple_overlay: this qwen4exp checkpoint has no embedded/GGUF PLE table");
  }
  if (bytes.empty() || bytes.size() > kMaxPleOverlayBytes) {
    throw std::invalid_argument("ple_overlay: binary body must be non-empty and <= 64 MiB");
  }
  const auto& c = impl_->resolved_cfg;
  const std::size_t ple_d = static_cast<std::size_t>(c.ple_head_dim);
  const std::uint64_t total_rows = impl_->ple_table_row_count();
  if (ple_d == 0 || total_rows == 0) {
    throw std::invalid_argument("ple_overlay: invalid PLE table metadata");
  }

  auto snap = std::make_shared<Impl::PleOverlaySnapshot>();
  parse_ple_overlay_binary_bytes(bytes, ple_d, total_rows, snap->rows);
  if (snap->rows.empty()) {
    throw std::invalid_argument("ple_overlay: binary overlay produced 0 rows (use DELETE /v1/ple-overlay to clear)");
  }
  snap->overlay_bytes = static_cast<std::uint64_t>(snap->rows.size()) * static_cast<std::uint64_t>(ple_d) * sizeof(float);
  if (snap->overlay_bytes > kMaxPleOverlayBytes) {
    throw std::invalid_argument("ple_overlay: overlay exceeds 64 MiB memory cap");
  }
  snap->serialized_bytes = canonical_ple_overlay_binary_bytes(snap->rows.size(), ple_d);

  {
    std::lock_guard<std::mutex> lock(impl_->mu);
    {
      std::lock_guard<std::mutex> ov_lk(impl_->ple_overlay_mu);
      impl_->ple_overlay = std::move(snap);
    }
    impl_->invalidate_prefix_caches_locked();
  }
  return ple_overlay_status();
}

std::optional<std::vector<std::uint8_t>> Qwen4ExpGpuBackend::export_ple_overlay_binary() const {
  if (!impl_->has_ple_table_backing()) {
    throw std::invalid_argument("ple_overlay: this qwen4exp checkpoint has no embedded/GGUF PLE table");
  }
  const std::size_t ple_d = static_cast<std::size_t>(impl_->resolved_cfg.ple_head_dim);
  std::shared_ptr<const Impl::PleOverlaySnapshot> snap;
  {
    std::lock_guard<std::mutex> lk(impl_->ple_overlay_mu);
    snap = impl_->ple_overlay;
  }
  if (!snap || snap->rows.empty()) {
    return std::nullopt;
  }
  return serialize_ple_overlay_binary(snap->rows, ple_d);
}

ingine::model::PleOverlayStatus Qwen4ExpGpuBackend::install_ple_overlay_json(std::string_view json_body) {
  if (!impl_->has_ple_table_backing()) {
    throw std::invalid_argument("ple_overlay: this qwen4exp checkpoint has no embedded/GGUF PLE table");
  }
  if (json_body.empty() || json_body.size() > kMaxPleOverlayBytes) {
    throw std::invalid_argument("ple_overlay: JSON body must be non-empty and <= 64 MiB");
  }
  const auto& c = impl_->resolved_cfg;
  const std::size_t ple_d = static_cast<std::size_t>(c.ple_head_dim);
  const int n_ple_heads = c.ple_n_heads();
  const int per_gram = c.ple_heads_per_ngram;
  const std::uint64_t total_rows = impl_->ple_table_row_count();
  if (ple_d == 0 || n_ple_heads <= 0 || total_rows == 0) {
    throw std::invalid_argument("ple_overlay: invalid PLE table metadata");
  }

  auto snap = std::make_shared<Impl::PleOverlaySnapshot>();
  const nlohmann::json j = nlohmann::json::parse(json_body);
  if (!j.is_object()) {
    throw std::invalid_argument("ple_overlay: request body must be a JSON object");
  }
  if (j.contains("path")) {
    throw std::invalid_argument(
        "ple_overlay: 'path' is forbidden; use startup --ple-overlay or POST application/octet-stream");
  }
  if (j.contains("save_path")) {
    throw std::invalid_argument("ple_overlay: 'save_path' is forbidden; use GET /v1/ple-overlay/export");
  }
  const bool has_rows = j.contains("rows") && !j["rows"].is_null();
  const bool has_edits = j.contains("edits") && !j["edits"].is_null();
  if (!has_rows && !has_edits) {
    throw std::invalid_argument("ple_overlay: specify at least one of 'rows' or 'edits'");
  }

  if (has_rows) {
    if (!j["rows"].is_array()) {
      throw std::invalid_argument("ple_overlay: 'rows' must be a JSON array");
    }
    for (const auto& item : j["rows"]) {
      if (!item.is_object()) {
        throw std::invalid_argument("ple_overlay: each entry in 'rows' must be a JSON object");
      }
      if (!item.contains("row_idx") || !item["row_idx"].is_number_integer()) {
        throw std::invalid_argument("ple_overlay: row entry missing integer 'row_idx'");
      }
      const std::int64_t r_signed = item["row_idx"].get<std::int64_t>();
      if (r_signed < 0 || static_cast<std::uint64_t>(r_signed) >= total_rows) {
        throw std::out_of_range("ple_overlay: row_idx out of range [0, " + std::to_string(total_rows) + ")");
      }
      const std::uint64_t row_idx = static_cast<std::uint64_t>(r_signed);
      const bool has_vals = item.contains("values") && !item["values"].is_null();
      const bool has_bf16 = item.contains("bf16") && !item["bf16"].is_null();
      if (has_vals == has_bf16) {
        throw std::invalid_argument("ple_overlay: row entry must specify exactly one of 'values' or 'bf16'");
      }
      std::vector<float> vec(ple_d);
      if (has_vals) {
        const auto& arr = item["values"];
        if (!arr.is_array() || arr.size() != ple_d) {
          throw std::invalid_argument("ple_overlay: 'values' length must equal ple_head_dim (" +
                                      std::to_string(ple_d) + ")");
        }
        for (std::size_t k = 0; k < ple_d; ++k) {
          if (!arr[k].is_number()) {
            throw std::invalid_argument("ple_overlay: 'values' elements must be finite numbers");
          }
          const double d = arr[k].get<double>();
          const float f = static_cast<float>(d);
          if (!std::isfinite(d) || !std::isfinite(f)) {
            throw std::invalid_argument("ple_overlay: non-finite float (NaN/Inf) in 'values'");
          }
          vec[k] = f;
        }
      } else {
        const auto& arr = item["bf16"];
        if (!arr.is_array() || arr.size() != ple_d) {
          throw std::invalid_argument("ple_overlay: 'bf16' length must equal ple_head_dim (" +
                                      std::to_string(ple_d) + ")");
        }
        for (std::size_t k = 0; k < ple_d; ++k) {
          if (!arr[k].is_number_integer()) {
            throw std::invalid_argument("ple_overlay: 'bf16' elements must be uint16 integers");
          }
          const std::int64_t b = arr[k].get<std::int64_t>();
          if (b < 0 || b > 65535) {
            throw std::invalid_argument("ple_overlay: 'bf16' element out of uint16 range");
          }
          const float f = ple_bf16_u16_to_f32(static_cast<std::uint16_t>(b));
          if (!std::isfinite(f)) {
            throw std::invalid_argument("ple_overlay: non-finite bf16 value (NaN/Inf)");
          }
          vec[k] = f;
        }
      }
      if (!snap->rows.emplace(row_idx, std::move(vec)).second) {
        throw std::invalid_argument("ple_overlay: duplicate row_idx " + std::to_string(row_idx) + " in 'rows'");
      }
      if (snap->rows.size() * ple_d * sizeof(float) > kMaxPleOverlayBytes) {
        throw std::invalid_argument("ple_overlay: overlay exceeds 64 MiB memory cap");
      }
    }
  }

  if (has_edits) {
    if (!j["edits"].is_array()) {
      throw std::invalid_argument("ple_overlay: 'edits' must be a JSON array");
    }
    auto parse_tok_vec = [&](const nlohmann::json& obj, const char* key) -> std::vector<std::int32_t> {
      if (!obj.contains(key) || !obj[key].is_array()) {
        throw std::invalid_argument(std::string("ple_overlay: edit missing integer array '") + key + "'");
      }
      const auto& arr = obj[key];
      if (arr.size() < 2u || arr.size() > 256u) {
        throw std::invalid_argument(std::string("ple_overlay: '") + key + "' length must be in [2, 256]");
      }
      std::vector<std::int32_t> toks;
      toks.reserve(arr.size());
      for (const auto& el : arr) {
        if (!el.is_number_integer()) {
          throw std::invalid_argument(std::string("ple_overlay: '") + key + "' elements must be integers");
        }
        const std::int64_t tid = el.get<std::int64_t>();
        if (tid < 0 || tid >= static_cast<std::int64_t>(c.vocab_size)) {
          throw std::out_of_range(std::string("ple_overlay: token id out of vocab range in '") + key + "'");
        }
        toks.push_back(static_cast<std::int32_t>(tid));
      }
      return toks;
    };
    auto hash_final_token = [&](const std::vector<std::int32_t>& toks) -> std::vector<std::int32_t> {
      std::vector<std::int32_t> hist(static_cast<std::size_t>(std::max(0, c.ple_ngram_size - 1)),
                                     c.ple_eos_token_id);
      std::vector<std::int32_t> out_rows(static_cast<std::size_t>(n_ple_heads), 0);
      for (std::int32_t tok : toks) {
        ple_hash_step(c, tok, hist, out_rows);
      }
      return out_rows;
    };

    for (const auto& ed : j["edits"]) {
      if (!ed.is_object()) {
        throw std::invalid_argument("ple_overlay: each entry in 'edits' must be a JSON object");
      }
      const std::vector<std::int32_t> tgt_toks = parse_tok_vec(ed, "target_tokens");
      const std::vector<std::int32_t> dnr_toks = parse_tok_vec(ed, "donor_tokens");
      double scale = 1.0;
      if (ed.contains("scale") && !ed["scale"].is_null()) {
        if (!ed["scale"].is_number()) {
          throw std::invalid_argument("ple_overlay: edit 'scale' must be a finite number");
        }
        scale = ed["scale"].get<double>();
        if (!std::isfinite(scale) || std::abs(scale) > 100.0) {
          throw std::invalid_argument("ple_overlay: edit 'scale' must be finite with |scale| <= 100");
        }
      }
      const std::size_t min_len = std::min(tgt_toks.size(), dnr_toks.size());
      std::string heads_mode = (min_len >= 3u && c.ple_ngram_size >= 3) ? "all" : "bigram";
      if (ed.contains("heads") && !ed["heads"].is_null()) {
        if (!ed["heads"].is_string()) {
          throw std::invalid_argument("ple_overlay: edit 'heads' must be 'all', 'bigram', or 'trigram'");
        }
        heads_mode = ed["heads"].get<std::string>();
      }
      int h_begin = 0;
      int h_end = n_ple_heads;
      if (heads_mode == "bigram") {
        h_begin = 0;
        h_end = std::min(per_gram, n_ple_heads);
      } else if (heads_mode == "trigram") {
        if (c.ple_ngram_size < 3 || min_len < 3u) {
          throw std::invalid_argument(
              "ple_overlay: heads='trigram' requires ple_ngram_size >= 3 and >= 3 tokens in target/donor");
        }
        h_begin = per_gram;
        h_end = std::min(2 * per_gram, n_ple_heads);
      } else if (heads_mode == "all") {
        if (c.ple_ngram_size >= 3 && min_len < 3u) {
          throw std::invalid_argument(
              "ple_overlay: heads='all' on trigram PLE requires >= 3 tokens in target/donor (or set heads='bigram')");
        }
        h_begin = 0;
        h_end = n_ple_heads;
      } else {
        throw std::invalid_argument("ple_overlay: unknown heads mode '" + heads_mode +
                                    "' (expected 'all', 'bigram', or 'trigram')");
      }

      const std::vector<std::int32_t> tgt_rows = hash_final_token(tgt_toks);
      const std::vector<std::int32_t> dnr_rows = hash_final_token(dnr_toks);
      for (int h = h_begin; h < h_end; ++h) {
        const std::int32_t tr = tgt_rows[static_cast<std::size_t>(h)];
        const std::int32_t dr = dnr_rows[static_cast<std::size_t>(h)];
        if (tr < 0 || static_cast<std::uint64_t>(tr) >= total_rows || dr < 0 ||
            static_cast<std::uint64_t>(dr) >= total_rows) {
          throw std::out_of_range("ple_overlay: hashed PLE row index out of base table range");
        }
        std::vector<float> vec(ple_d, 0.0f);
        impl_->read_base_ple_row_f32_readonly(static_cast<std::uint64_t>(dr), vec);
        const float sf = static_cast<float>(scale);
        for (float& v : vec) {
          v *= sf;
          if (!std::isfinite(v)) {
            throw std::invalid_argument("ple_overlay: scaled donor row produced non-finite float");
          }
        }
        snap->rows[static_cast<std::uint64_t>(tr)] = std::move(vec);
        if (snap->rows.size() * ple_d * sizeof(float) > kMaxPleOverlayBytes) {
          throw std::invalid_argument("ple_overlay: overlay exceeds 64 MiB memory cap");
        }
      }
    }
  }

  if (snap->rows.empty()) {
    throw std::invalid_argument("ple_overlay: overlay produced 0 rows (use DELETE /v1/ple-overlay to clear)");
  }
  snap->overlay_bytes = static_cast<std::uint64_t>(snap->rows.size()) * static_cast<std::uint64_t>(ple_d) * sizeof(float);
  snap->serialized_bytes = canonical_ple_overlay_binary_bytes(snap->rows.size(), ple_d);

  {
    std::lock_guard<std::mutex> lock(impl_->mu);
    {
      std::lock_guard<std::mutex> ov_lk(impl_->ple_overlay_mu);
      impl_->ple_overlay = std::move(snap);
    }
    impl_->invalidate_prefix_caches_locked();
  }
  return ple_overlay_status();
}

ingine::model::PleOverlayStatus Qwen4ExpGpuBackend::clear_ple_overlay() {
  if (!impl_->has_ple_table_backing()) {
    throw std::invalid_argument("ple_overlay: this qwen4exp checkpoint has no embedded/GGUF PLE table");
  }
  {
    std::lock_guard<std::mutex> lock(impl_->mu);
    {
      std::lock_guard<std::mutex> ov_lk(impl_->ple_overlay_mu);
      impl_->ple_overlay.reset();
    }
    impl_->invalidate_prefix_caches_locked();
  }
  return ple_overlay_status();
}

ingine::QsaDecodeStats Qwen4ExpGpuBackend::qsa_decode_stats() const {
  std::lock_guard<std::mutex> lk(impl_->qsa_stats_mu);
  return impl_->qsa_stats;
}

std::uint64_t Qwen4ExpGpuBackend::last_widen_snapshot_device_bytes() const noexcept {
  return impl_->last_widen_snapshot_device_bytes;
}

std::uint64_t Qwen4ExpGpuBackend::session_kv_cache_device_bytes(const Qwen4ExpGpuSession* session) const noexcept {
  const Qwen4ExpGpuSession& sess = (session != nullptr) ? *session : *impl_->default_session;
  const auto& st = *sess.state_;
  std::uint64_t total = 0;
  for (std::size_t sv = 0; sv < st.k_caches.size(); ++sv) {
    total += static_cast<std::uint64_t>(st.k_caches[sv].bytes);
    total += static_cast<std::uint64_t>(st.v_caches[sv].bytes);
    total += static_cast<std::uint64_t>(st.idx_k_caches[sv].bytes);
    total += static_cast<std::uint64_t>(st.idx_k_pooled_caches[sv].bytes);
  }
  return total;
}

void Qwen4ExpGpuBackend::reset_qsa_decode_stats() noexcept {
  std::lock_guard<std::mutex> lk(impl_->qsa_stats_mu);
  impl_->qsa_stats.decode_steps = 0;
  impl_->qsa_stats.sparse_decode_steps = 0;
  impl_->qsa_stats.dense_fallback_steps = 0;
  impl_->qsa_stats.attended_kv_tokens = 0;
  impl_->qsa_stats.dense_kv_tokens = 0;
  impl_->qsa_stats.widen_queries = 0;
  impl_->qsa_stats.widen_fires = 0;
  impl_->qsa_stats.widen_commits = 0;
  impl_->qsa_stats.widen_tombstones = 0;
  impl_->qsa_stats.widen_dense_fallbacks = 0;
}

void Qwen4ExpGpuBackend::set_qsa_top_k_override(std::optional<int> budget_tokens) {
  if (budget_tokens.has_value() && *budget_tokens < 0) {
    throw std::invalid_argument("Qwen4ExpGpuBackend::set_qsa_top_k_override requires budget_tokens >= 0");
  }
  impl_->qsa_top_k_override = budget_tokens;
  {
    std::lock_guard<std::mutex> lk(impl_->qsa_stats_mu);
    if (impl_->qsa_stats.enabled) {
      impl_->qsa_stats.top_k_tokens = impl_->effective_qsa_top_k();
    }
  }
}

Qwen4ExpExpertCacheStats Qwen4ExpGpuBackend::expert_cache_stats() const noexcept {
  Qwen4ExpExpertCacheStats out{};
  for (const auto& st : impl_->stages) {
    const auto s = st->expert_cache.stats();
    out.hits += s.hits;
    out.misses += s.misses;
    out.slots_capacity += s.slots_capacity;
    out.slots_used += s.slots_used;
  }
  return out;
}
std::string Qwen4ExpGpuBackend::model_id() const { return profile_.model_id; }
int Qwen4ExpGpuBackend::max_model_len() const { return impl_->opts.max_ctx; }
ingine::model::NgramDraftPolicy Qwen4ExpGpuBackend::ngram_draft_policy() const { return impl_->opts.ngram_draft.policy; }
PrefixCacheStats Qwen4ExpGpuBackend::cache_stats() const {
  std::lock_guard lock(impl_->mu);
  return impl_->cache_stats;
}
void Qwen4ExpGpuBackend::reset_session() {
  std::lock_guard lock(impl_->mu);
  impl_->default_session->reset();
}
std::unique_ptr<BackendSession> Qwen4ExpGpuBackend::create_session() {
  return std::unique_ptr<BackendSession>(new Qwen4ExpGpuSession(*this));
}
BackendSession* Qwen4ExpGpuBackend::acquire_session(int slot) {
  if (slot != 0) return nullptr;
  return impl_->default_session.get();
}
void Qwen4ExpGpuBackend::release_session(int /*slot*/) {}

ResidencyReport Qwen4ExpGpuBackend::residency_report() const {
  std::lock_guard lock(impl_->mu);
  ResidencyReport r;
  r.weights_device_bytes = load_stats_.dense_device_bytes +
                           (load_stats_.all_experts_resident ? load_stats_.expert_device_bytes : 0ull);
  r.cache_device_bytes = (load_stats_.all_experts_resident ? 0ull : load_stats_.expert_device_bytes) +
                         static_cast<std::uint64_t>(impl_->cache_stats.vram_used_bytes);
  const std::uint64_t embed_state_bytes =
      impl_->embed_session ? static_cast<std::uint64_t>(impl_->embed_session->state_bytes()) : 0ull;
  r.state_device_bytes = load_stats_.kv_state_device_bytes + embed_state_bytes;
  r.host_ram_bytes = static_cast<std::uint64_t>(impl_->cache_stats.host_used_bytes);
  r.device_bytes = r.weights_device_bytes + r.cache_device_bytes + r.state_device_bytes +
                   load_stats_.scratch_device_bytes;
  r.mmap_bytes = impl_->total_tensor_bytes();
  return r;
}

AdmissionEstimate Qwen4ExpGpuBackend::admission_estimate(int max_ctx, int max_batch) const {
  AdmissionEstimate est;
  const auto& c = config();
  std::uint64_t state_bytes = 0;
  for (const auto& vs : impl_->visit_schedule) {
    state_bytes += qwen4exp_visit_kv_state_bytes(c, vs, max_ctx, impl_->opts.kv_bf16, impl_->opts.kv_q4,
                                                 impl_->opts.use_qsa_pooled_cache);
  }
  est.required_device_bytes = load_stats_.dense_device_bytes + state_bytes * std::max(1, max_batch) +
                              256ull * 1024ull * 1024ull;
  est.required_mmap_bytes = impl_->total_tensor_bytes();
  std::unordered_set<int> uniq_devs(impl_->devices.begin(), impl_->devices.end());
  ScopedCudaDevice dev_guard(impl_->devices[0]);
  std::uint64_t sum_total_v = 0;
  bool ok = true;
  for (int d : uniq_devs) {
    if (cudaSetDevice(d) != cudaSuccess) {
      ok = false;
      break;
    }
    std::size_t free_v = 0, total_v = 0;
    if (cudaMemGetInfo(&free_v, &total_v) != cudaSuccess) {
      ok = false;
      break;
    }
    sum_total_v += total_v;
  }
  if (ok) {
    est.fits_current_budget = (max_batch <= 1) && (est.required_device_bytes <= sum_total_v);
    est.reason = est.fits_current_budget ? "ok" : "insufficient_vram_or_batch_gt_1";
  }
  return est;
}

std::uint64_t Qwen4ExpGpuBackend::evict_caches(std::uint64_t /*target_free_bytes*/) {
  std::lock_guard lock(impl_->mu);
  std::uint64_t total = 0;
  for (auto& st : impl_->stages) total += st->expert_cache.clear();
  for (const auto& e : impl_->vram_park_lru) {
    total += static_cast<std::uint64_t>(e.byte_size);
    ++impl_->cache_stats.vram_evictions;
  }
  impl_->vram_park_lru.clear();
  impl_->cache_stats.vram_used_bytes = 0;
  impl_->cache_stats.vram_entries = 0;
  impl_->host_park_lru.clear();
  impl_->cache_stats.host_used_bytes = 0;
  impl_->cache_stats.host_entries = 0;
  if (impl_->embed_session) {
    total += static_cast<std::uint64_t>(impl_->embed_session->state_bytes());
    impl_->embed_session.reset();
  }
  return total;
}

void Qwen4ExpGpuBackend::forward_chunk_step_impl(
    Qwen4ExpGpuSession& session, std::span<const std::int32_t> token_ids, int phys_pos, std::int64_t rope_pos,
    bool update_committed_tokens, bool compute_last_logits, std::vector<float>* last_logits_out,
    const std::vector<int>* full_visit_to_store_idx, std::vector<std::vector<float>>* q_pre_rope_tap_out,
    std::size_t tap_row_offset, bool use_slot_rope_pos_for_qsa, const Qwen4ExpVisitTapCallback* on_visit_tap,
    int stop_visit, std::vector<float>* final_hidden_out, std::vector<float>* all_logits_out) {
  const int m = static_cast<int>(token_ids.size());
  if (m <= 0) {
    if (last_logits_out) last_logits_out->clear();
    return;
  }
  if (m > impl_->opts.prefill_chunk) {
    throw std::invalid_argument("Qwen4ExpGpuBackend::forward_chunk_step_impl: chunk exceeds prefill_chunk");
  }

  const auto& c = config();
  const bool is_elastic = impl_->is_elastic;
  const bool kv_bf16 = impl_->opts.kv_bf16;
  auto& st = *session.state_;
  if (phys_pos < 0 || phys_pos + m > impl_->opts.max_ctx) {
    throw std::runtime_error("Qwen4ExpGpuBackend: context length exceeded max_ctx");
  }
  for (int t = 0; t < m; ++t) {
    if (token_ids[t] < 0 || token_ids[t] >= c.vocab_size) {
      throw std::out_of_range("Qwen4ExpGpuBackend: token_id out of range");
    }
  }

  const int H = c.hidden_size, hc = c.hc_mult, hc_dim = c.hc_dim(), hc_lr = c.hc_low_rank;
  const int n_stages = static_cast<int>(impl_->stages.size());
  int cur_stage = 0;
  StageCtx* sctx = impl_->stages[0].get();
  ScopedCudaDevice dev_guard(sctx->device_id);
  cudaStream_t s = sctx->stream;

  if (use_slot_rope_pos_for_qsa) {
    const std::int64_t r0 = (rope_pos >= 0) ? rope_pos : static_cast<std::int64_t>(phys_pos);
    for (int st_i = 0; st_i < n_stages; ++st_i) {
      auto& stc = *impl_->stages[static_cast<std::size_t>(st_i)];
      if (!stc.has_full) continue;
      CUDA_CHECK(cudaSetDevice(stc.device_id));
      ensure_dev_buf(stc.d_slot_rope_pos, static_cast<std::size_t>(impl_->opts.max_ctx) * sizeof(std::int64_t),
                     stc.stream);
      fill_iota_i64_kernel<<<(m + 255) / 256, 256, 0, stc.stream>>>(stc.d_slot_rope_pos.i64() + phys_pos, r0, m);
      CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaSetDevice(sctx->device_id));
  }

  // Ensure stage 0 does not overwrite d_res_a/d_res_b while stage 1 is still reading the prior chunk's buffer.
  if (n_stages > 1 && impl_->stages[1]->xfer_consumed_valid) {
    CUDA_CHECK(cudaStreamWaitEvent(s, impl_->stages[1]->xfer_consumed, 0));
  }

  // 1. Batched token embedding gather on host into pinned ring -> single async H2D -> repeat across `hc`.
  const int emb_slot = impl_->emb_ring_cursor;
  impl_->emb_ring_cursor = (impl_->emb_ring_cursor + 1) % Impl::kHostRing;
  if (impl_->h_emb_inflight[emb_slot]) {
    CUDA_CHECK(cudaEventSynchronize(impl_->h_emb_done[emb_slot]));
  }
  float* h_emb_base = impl_->h_emb_ring[emb_slot];
  for (int t = 0; t < m; ++t) {
    std::span<float> row_span(h_emb_base + static_cast<std::size_t>(t) * H, static_cast<std::size_t>(H));
    if (is_elastic) {
      impl_->elastic->read_embed_row_f32(static_cast<std::uint64_t>(token_ids[t]), row_span);
    } else {
      impl_->gguf->read_tensor_row_f32(*impl_->tok_embd_entry, static_cast<std::uint64_t>(token_ids[t]), row_span);
    }
  }
  CUDA_CHECK(cudaMemcpyAsync(sctx->d_emb.p, h_emb_base,
                             static_cast<std::size_t>(m) * static_cast<std::size_t>(H) * sizeof(float),
                             cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaEventRecord(impl_->h_emb_done[emb_slot], s));
  impl_->h_emb_inflight[emb_slot] = true;
  hc_init_repeat_batched_f32_cuda(sctx->d_emb.f32(), sctx->d_res_a.f32(), m, hc, H, s);

  float* res_in = sctx->d_res_a.f32();
  float* res_out = sctx->d_res_b.f32();

  auto run_linear = [&](const DevQuantWeight& w, const float* x, float* y, int batch_m) {
    if (impl_->opts.use_tc_prefill && batch_m >= 8) {
      const bool use_fp16 = sctx->lt_gemm.prefers_fp16();
      const bool is_f16_w = (w.kind == DevQuantWeight::Kind::Ggml && w.type_id == 1u);
      const bool is_bf16_w = (w.kind == DevQuantWeight::Kind::Ggml && w.type_id == 30u);
      const bool is_fp8_w = (w.kind == DevQuantWeight::Kind::Fp8);
      const bool is_fp8_block_w = (w.kind == DevQuantWeight::Kind::Fp8Block128);
      const bool is_elastic_w = (w.kind == DevQuantWeight::Kind::Nvfp4 || w.kind == DevQuantWeight::Kind::Atlas3 ||
                                 w.kind == DevQuantWeight::Kind::Atlas2);
      if (use_fp16) {
        if (is_f16_w || is_bf16_w || is_fp8_w || is_fp8_block_w || is_elastic_w) {
          const std::size_t x_elems = static_cast<std::size_t>(batch_m) * static_cast<std::size_t>(w.in_features);
          ensure_dev_buf(sctx->d_x_16_scratch, x_elems * sizeof(__half), s);
          qwen4exp_f32_to_fp16_cuda(x, sctx->d_x_16_scratch.f16(), x_elems, s);

          const __half* w_f16 = nullptr;
          float alpha = 1.0f;
          if (is_f16_w) {
            w_f16 = w.buf.f16();
            alpha = 1.0f;
          } else {
            const std::size_t w_elems =
                static_cast<std::size_t>(w.out_features) * static_cast<std::size_t>(w.in_features);
            ensure_dev_buf(sctx->d_w_16_scratch, w_elems * sizeof(__half), s);
            if (is_bf16_w) {
              qwen4exp_bf16_to_fp16_cuda(w.buf.bf16(), sctx->d_w_16_scratch.f16(), w_elems, s);
              alpha = 1.0f;
            } else if (is_fp8_w) {
              qwen4exp_dequant_fp8_to_fp16_cuda(w.buf.u8(), w.out_features, w.in_features, sctx->d_w_16_scratch.f16(),
                                                s);
              alpha = w.scale;
            } else if (is_fp8_block_w) {
              qwen4exp_dequant_fp8_block_to_fp16_cuda(w.buf.u8(), w.scales.f32(), w.out_features, w.in_features,
                                                      w.block_n, w.block_k, sctx->d_w_16_scratch.f16(), s);
              alpha = 1.0f;
            } else {
              const auto ef = (w.kind == DevQuantWeight::Kind::Nvfp4)
                                  ? ElasticWeightFormat::Nvfp4
                                  : (w.kind == DevQuantWeight::Kind::Atlas3 ? ElasticWeightFormat::Atlas3
                                                                            : ElasticWeightFormat::Atlas2);
              qwen4exp_dequant_elastic_to_fp16_cuda(ef, w.buf.u8(), w.scales.u8(), w.out_features, w.in_features,
                                                    sctx->d_w_16_scratch.f16(), s);
              alpha = w.scale;
            }
            w_f16 = sctx->d_w_16_scratch.f16();
          }
          if (sctx->lt_gemm.try_run_fp16(w_f16, sctx->d_x_16_scratch.f16(), y, batch_m, w.out_features, w.in_features,
                                         alpha, s)) {
            return;
          }
        }
      } else if (is_bf16_w || is_fp8_w || is_fp8_block_w || is_elastic_w) {
        const std::size_t x_elems = static_cast<std::size_t>(batch_m) * static_cast<std::size_t>(w.in_features);
        ensure_dev_buf(sctx->d_x_16_scratch, x_elems * sizeof(__nv_bfloat16), s);
        qwen4exp_f32_to_bf16_cuda(x, sctx->d_x_16_scratch.bf16(), x_elems, s);

        const __nv_bfloat16* w_bf16 = nullptr;
        float alpha = 1.0f;
        if (is_bf16_w) {
          w_bf16 = w.buf.bf16();
          alpha = 1.0f;
        } else {
          const std::size_t w_elems =
              static_cast<std::size_t>(w.out_features) * static_cast<std::size_t>(w.in_features);
          ensure_dev_buf(sctx->d_w_16_scratch, w_elems * sizeof(__nv_bfloat16), s);
          if (is_fp8_w) {
            qwen4exp_dequant_fp8_to_bf16_cuda(w.buf.u8(), w.out_features, w.in_features, sctx->d_w_16_scratch.bf16(),
                                              s);
            alpha = w.scale;
          } else if (is_fp8_block_w) {
            qwen4exp_dequant_fp8_block_to_bf16_cuda(w.buf.u8(), w.scales.f32(), w.out_features, w.in_features,
                                                    w.block_n, w.block_k, sctx->d_w_16_scratch.bf16(), s);
            alpha = 1.0f;
          } else {
            const auto ef = (w.kind == DevQuantWeight::Kind::Nvfp4)
                                ? ElasticWeightFormat::Nvfp4
                                : (w.kind == DevQuantWeight::Kind::Atlas3 ? ElasticWeightFormat::Atlas3
                                                                          : ElasticWeightFormat::Atlas2);
            qwen4exp_dequant_elastic_to_bf16_cuda(ef, w.buf.u8(), w.scales.u8(), w.out_features, w.in_features,
                                                  sctx->d_w_16_scratch.bf16(), s);
            alpha = w.scale;
          }
          w_bf16 = sctx->d_w_16_scratch.bf16();
        }
        if (sctx->lt_gemm.try_run(w_bf16, sctx->d_x_16_scratch.bf16(), y, batch_m, w.out_features, w.in_features, alpha,
                                  s)) {
          return;
        }
      }
    }
    if (w.kind == DevQuantWeight::Kind::Ggml) {
      ggml_linear_f32_cuda(w.type_id, w.buf.p, x, y, batch_m, w.out_features, w.in_features, s);
    } else if (w.kind == DevQuantWeight::Kind::Fp8) {
      fp8_linear_f32_cuda(w.buf.u8(), w.scale, x, y, batch_m, w.out_features, w.in_features, s);
    } else if (w.kind == DevQuantWeight::Kind::Fp8Block128) {
      fp8_block_linear_f32_cuda(w.buf.u8(), w.scales.f32(), x, y, batch_m, w.out_features, w.in_features, w.block_n,
                                w.block_k, s);
    } else {
      const auto ef = (w.kind == DevQuantWeight::Kind::Nvfp4)
                          ? ElasticWeightFormat::Nvfp4
                          : (w.kind == DevQuantWeight::Kind::Atlas3 ? ElasticWeightFormat::Atlas3
                                                                    : ElasticWeightFormat::Atlas2);
      elastic_linear_f32_cuda(ef, w.buf.u8(), w.scales.u8(), nullptr, w.scale, x, y, batch_m, w.out_features,
                              w.in_features, s);
    }
  };
  auto run_linear_pair = [&](const DevQuantWeight& wa, float* ya, const DevQuantWeight& wb, float* yb, const float* x,
                             int batch_m, bool allow_fuse) {
    if (allow_fuse && !(impl_->opts.use_tc_prefill && batch_m >= 16) && wa.kind == wb.kind &&
        wa.in_features == wb.in_features) {
      if (wa.kind == DevQuantWeight::Kind::Fp8) {
        fp8_linear_pair_f32_cuda(wa.buf.u8(), wa.scale, wa.out_features, wb.buf.u8(), wb.scale, wb.out_features, x, ya,
                                 yb, batch_m, wa.in_features, s);
        return;
      }
      if (wa.kind == DevQuantWeight::Kind::Nvfp4 || wa.kind == DevQuantWeight::Kind::Atlas3 ||
          wa.kind == DevQuantWeight::Kind::Atlas2) {
        const auto ef = (wa.kind == DevQuantWeight::Kind::Nvfp4)
                            ? ElasticWeightFormat::Nvfp4
                            : (wa.kind == DevQuantWeight::Kind::Atlas3 ? ElasticWeightFormat::Atlas3
                                                                       : ElasticWeightFormat::Atlas2);
        elastic_linear_pair_f32_cuda(ef, wa.buf.u8(), wa.scales.u8(), wa.scale, wa.out_features, wb.buf.u8(),
                                     wb.scales.u8(), wb.scale, wb.out_features, x, ya, yb, batch_m, wa.in_features, s);
        return;
      }
    }
    run_linear(wa, x, ya, batch_m);
    run_linear(wb, x, yb, batch_m);
  };
  auto run_hc_mix = [&](const float* x, const DevBuf& wn, const DevQuantWeight& wd, const DevQuantWeight& wu,
                        const DevQuantWeight* wi, int batch_m) {
    grouped_rmsnorm_batched_f32_cuda(x, wn.f32(), sctx->d_xn.f32(), batch_m, hc, H, c.rms_norm_eps, s);
    run_linear(wd, sctx->d_xn.f32(), sctx->d_hc_lo.f32(), batch_m);
    hc_silu_scale_inplace_f32_cuda(sctx->d_hc_lo.f32(), batch_m * hc_lr, hc, s);
    run_linear(wu, sctx->d_hc_lo.f32(), sctx->d_hc_gate.f32(), batch_m);
    hc_gate_collapse_batched_f32_cuda(sctx->d_xn.f32(), sctx->d_hc_gate.f32(), sctx->d_cur.f32(), batch_m, hc, H, s);
    if (wi) run_linear(*wi, sctx->d_xn.f32(), sctx->d_inject.f32(), batch_m);
  };

  const bool force_host_staging = (std::getenv("INGINE_PP_FORCE_HOST_STAGING") != nullptr);
  auto handoff_to_stage = [&](int next_stage) {
    StageCtx* prev = sctx;
    StageCtx* next = impl_->stages[static_cast<std::size_t>(next_stage)].get();
    const std::size_t xfer_bytes = static_cast<std::size_t>(m) * static_cast<std::size_t>(hc_dim) * sizeof(float);

    CUDA_CHECK(cudaEventRecord(prev->xfer_ready, prev->stream));
    if (next->device_id == prev->device_id && !force_host_staging) {
      CUDA_CHECK(cudaStreamWaitEvent(next->stream, prev->xfer_ready, 0));
      CUDA_CHECK(cudaMemcpyAsync(next->d_res_a.p, res_in, xfer_bytes, cudaMemcpyDeviceToDevice, next->stream));
      CUDA_CHECK(cudaEventRecord(next->xfer_consumed, next->stream));
      next->xfer_consumed_valid = true;
    } else if (next_stage == cur_stage + 1 && next->p2p_from_prev) {
      CUDA_CHECK(cudaSetDevice(next->device_id));
      if (next_stage + 1 < n_stages && impl_->stages[static_cast<std::size_t>(next_stage + 1)]->xfer_consumed_valid) {
        CUDA_CHECK(cudaStreamWaitEvent(next->stream,
                                       impl_->stages[static_cast<std::size_t>(next_stage + 1)]->xfer_consumed, 0));
      }
      CUDA_CHECK(cudaStreamWaitEvent(next->stream, prev->xfer_ready, 0));
      CUDA_CHECK(cudaMemcpyPeerAsync(next->d_res_a.p, next->device_id, res_in, prev->device_id, xfer_bytes,
                                     next->stream));
      CUDA_CHECK(cudaEventRecord(next->xfer_consumed, next->stream));
      next->xfer_consumed_valid = true;
    } else {
      // Non-P2P fallback via per-stage pinned host staging; synchronize prior H2D on `next->h_stage_res` before overwrite.
      if (next->h_stage_res == nullptr) {
        throw std::runtime_error("handoff_to_stage: missing host-staging buffer on stage " + std::to_string(next_stage));
      }
      if (next->xfer_consumed_valid) {
        CUDA_CHECK(cudaEventSynchronize(next->xfer_consumed));
      }
      CUDA_CHECK(cudaMemcpyAsync(next->h_stage_res, res_in, xfer_bytes, cudaMemcpyDeviceToHost, prev->stream));
      CUDA_CHECK(cudaStreamSynchronize(prev->stream));
      CUDA_CHECK(cudaSetDevice(next->device_id));
      if (next_stage + 1 < n_stages && impl_->stages[static_cast<std::size_t>(next_stage + 1)]->xfer_consumed_valid) {
        CUDA_CHECK(cudaStreamWaitEvent(next->stream,
                                       impl_->stages[static_cast<std::size_t>(next_stage + 1)]->xfer_consumed, 0));
      }
      CUDA_CHECK(cudaMemcpyAsync(next->d_res_a.p, next->h_stage_res, xfer_bytes, cudaMemcpyHostToDevice, next->stream));
      CUDA_CHECK(cudaEventRecord(next->xfer_consumed, next->stream));
      next->xfer_consumed_valid = true;
    }
    cur_stage = next_stage;
    sctx = next;
    s = sctx->stream;
    res_in = sctx->d_res_a.f32();
    res_out = sctx->d_res_b.f32();
  };

  const bool has_ple_table = is_elastic ? impl_->elastic->has_embedded_ple() : (impl_->ple_table_entry != nullptr);
  std::vector<std::int32_t> ple_rows;
  std::vector<std::int32_t> ple_chunk_rows;

  std::vector<float> tap_hc_host;
  std::vector<float> tap_mean_host;
  for (const auto& vs : impl_->visit_schedule) {
    const int il = vs.layer;
    const int sv = vs.visit;
    const auto& L = impl_->layers[static_cast<std::size_t>(il)];
    if (L.stage_idx != cur_stage) {
      handoff_to_stage(L.stage_idx);
    }

    // Optional PLE module (Pass-1 PLE guard: runs strictly once per token on pass == 0).
    if (L.has_ple && has_ple_table && vs.pass == 0) {
      const int n_ple_heads = c.ple_n_heads();
      const std::size_t ple_d = static_cast<std::size_t>(c.ple_head_dim);
      const std::size_t total_ple_lookups = static_cast<std::size_t>(m) * static_cast<std::size_t>(n_ple_heads);

      if (impl_->ple_cache_tags.empty() && ple_d > 0) {
        impl_->ensure_ple_cache_allocated(ple_d);
      }
      float* ple_cache_ptr = impl_->ple_cache_base();

      ple_rows.resize(static_cast<std::size_t>(n_ple_heads));
      ple_chunk_rows.resize(total_ple_lookups);
      for (int t = 0; t < m; ++t) {
        ple_hash_step(c, token_ids[t], st.ple_token_history, ple_rows);
        std::memcpy(ple_chunk_rows.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(n_ple_heads),
                    ple_rows.data(), static_cast<std::size_t>(n_ple_heads) * sizeof(std::int32_t));
      }

      const int pslot = sctx->ple_ring_cursor;
      sctx->ple_ring_cursor = (sctx->ple_ring_cursor + 1) % StageCtx::kHostRing;
      if (sctx->h_ple_inflight[pslot]) {
        CUDA_CHECK(cudaEventSynchronize(sctx->h_ple_done[pslot]));
      }
      float* h_ple = sctx->h_ple_ring[pslot];

      struct PleMissRef {
        std::uint64_t row_idx = 0;
        std::size_t dst_float_off = 0;
      };
      std::vector<PleMissRef> misses;
      misses.reserve(total_ple_lookups);

      std::shared_ptr<const Impl::PleOverlaySnapshot> active_overlay;
      {
        std::lock_guard<std::mutex> ov_lk(impl_->ple_overlay_mu);
        active_overlay = impl_->ple_overlay;
      }
      std::uint64_t batch_overlay_hits = 0;
      std::uint64_t batch_cache_hits = 0;
      std::uint64_t batch_cache_misses = 0;
      std::uint64_t batch_cache_evictions = 0;

      for (int t = 0; t < m; ++t) {
        const std::size_t t_base = static_cast<std::size_t>(t) * static_cast<std::size_t>(H);
        const std::size_t r_base = static_cast<std::size_t>(t) * static_cast<std::size_t>(n_ple_heads);
        for (int h = 0; h < n_ple_heads; ++h) {
          const std::uint64_t row_idx =
              static_cast<std::uint64_t>(ple_chunk_rows[r_base + static_cast<std::size_t>(h)]);
          const std::size_t dst_off = t_base + static_cast<std::size_t>(h) * ple_d;
          if (active_overlay) {
            const auto ov_it = active_overlay->rows.find(row_idx);
            if (ov_it != active_overlay->rows.end()) {
              std::memcpy(h_ple + dst_off, ov_it->second.data(), ple_d * sizeof(float));
              ++batch_overlay_hits;
              continue;
            }
          }
          const std::size_t base_slot = impl_->ple_set_index(row_idx) * Impl::kPleCacheWays;
          std::size_t hit_slot = impl_->ple_cache_slots;
          for (std::size_t w = 0; w < Impl::kPleCacheWays; ++w) {
            if (impl_->ple_cache_tags[base_slot + w] == row_idx) {
              hit_slot = base_slot + w;
              break;
            }
          }
          if (hit_slot < impl_->ple_cache_slots) {
            std::memcpy(h_ple + dst_off, ple_cache_ptr + hit_slot * ple_d, ple_d * sizeof(float));
            ++batch_cache_hits;
          } else {
            ++batch_cache_misses;
            misses.push_back(PleMissRef{row_idx, dst_off});
          }
        }
      }

      if (!misses.empty()) {
        std::sort(misses.begin(), misses.end(), [](const PleMissRef& a, const PleMissRef& b) {
          if (a.row_idx != b.row_idx) return a.row_idx < b.row_idx;
          return a.dst_float_off < b.dst_float_off;
        });

        struct UniquePleMiss {
          std::uint64_t row_idx = 0;
          std::size_t first_idx = 0;
          std::size_t count = 0;
        };
        std::vector<UniquePleMiss> uniq;
        uniq.reserve(misses.size());
        for (std::size_t i = 0; i < misses.size();) {
          std::size_t j = i + 1;
          while (j < misses.size() && misses[j].row_idx == misses[i].row_idx) ++j;
          uniq.push_back(UniquePleMiss{misses[i].row_idx, i, j - i});
          i = j;
        }

        if (uniq.size() >= 2u) {
          std::vector<std::uint64_t> uniq_rows;
          uniq_rows.reserve(uniq.size());
          for (const auto& u : uniq) uniq_rows.push_back(u.row_idx);
          if (is_elastic) {
            (void)impl_->elastic->prefetch_ple_rows(uniq_rows);
          } else {
            (void)impl_->gguf->prefetch_tensor_rows(*impl_->ple_table_entry, uniq_rows);
          }
        }

        auto decode_range = [&](std::size_t u_begin, std::size_t u_end) {
          for (std::size_t ui = u_begin; ui < u_end; ++ui) {
            const auto& u = uniq[ui];
            float* dst0 = h_ple + misses[u.first_idx].dst_float_off;
            std::span<float> dst_span(dst0, ple_d);
            if (is_elastic) {
              impl_->elastic->read_ple_row_f32(u.row_idx, dst_span);
            } else {
              impl_->gguf->read_tensor_row_f32(*impl_->ple_table_entry, u.row_idx, dst_span);
            }
            for (std::size_t k = 1; k < u.count; ++k) {
              std::memcpy(h_ple + misses[u.first_idx + k].dst_float_off, dst0, ple_d * sizeof(float));
            }
          }
        };

        if (uniq.size() >= 16u) {
          const int n_threads = static_cast<int>(std::min<std::size_t>(8u, uniq.size()));
          std::vector<std::thread> workers;
          workers.reserve(static_cast<std::size_t>(n_threads));
          std::vector<std::exception_ptr> errs(static_cast<std::size_t>(n_threads));
          for (int ti = 0; ti < n_threads; ++ti) {
            const std::size_t u_begin =
                (uniq.size() * static_cast<std::size_t>(ti)) / static_cast<std::size_t>(n_threads);
            const std::size_t u_end =
                (uniq.size() * static_cast<std::size_t>(ti + 1)) / static_cast<std::size_t>(n_threads);
            workers.emplace_back([&, ti, u_begin, u_end]() {
              try {
                decode_range(u_begin, u_end);
              } catch (...) {
                errs[static_cast<std::size_t>(ti)] = std::current_exception();
              }
            });
          }
          for (auto& w : workers) w.join();
          for (const auto& ep : errs) {
            if (ep) std::rethrow_exception(ep);
          }
        } else {
          decode_range(0, uniq.size());
        }

        for (const auto& u : uniq) {
          const std::size_t set_idx = impl_->ple_set_index(u.row_idx);
          const std::size_t base_slot = set_idx * Impl::kPleCacheWays;
          std::size_t dst_slot = impl_->ple_cache_slots;
          for (std::size_t w = 0; w < Impl::kPleCacheWays; ++w) {
            const std::uint64_t tag = impl_->ple_cache_tags[base_slot + w];
            if (tag == u.row_idx || tag == ~0ULL) {
              dst_slot = base_slot + w;
              break;
            }
          }
          if (dst_slot == impl_->ple_cache_slots) {
            const std::size_t way = static_cast<std::size_t>(impl_->ple_cache_rr[set_idx] & 3u);
            impl_->ple_cache_rr[set_idx] = static_cast<std::uint8_t>((way + 1u) & 3u);
            dst_slot = base_slot + way;
            if (impl_->ple_cache_tags[dst_slot] != ~0ULL) {
              ++batch_cache_evictions;
            }
          }
          impl_->ple_cache_tags[dst_slot] = u.row_idx;
          std::memcpy(ple_cache_ptr + dst_slot * ple_d, h_ple + misses[u.first_idx].dst_float_off,
                      ple_d * sizeof(float));
        }
      }
      if (batch_overlay_hits > 0) impl_->ple_overlay_hits.fetch_add(batch_overlay_hits, std::memory_order_relaxed);
      if (batch_cache_hits > 0) impl_->ple_cache_hits.fetch_add(batch_cache_hits, std::memory_order_relaxed);
      if (batch_cache_misses > 0) impl_->ple_cache_misses.fetch_add(batch_cache_misses, std::memory_order_relaxed);
      if (batch_cache_evictions > 0) {
        impl_->ple_cache_evictions.fetch_add(batch_cache_evictions, std::memory_order_relaxed);
      }
      CUDA_CHECK(cudaMemcpyAsync(sctx->d_ple_emb.p, h_ple,
                                 static_cast<std::size_t>(m) * static_cast<std::size_t>(H) * sizeof(float),
                                 cudaMemcpyHostToDevice, s));
      CUDA_CHECK(cudaEventRecord(sctx->h_ple_done[pslot], s));
      sctx->h_ple_inflight[pslot] = true;
      run_linear_pair(L.ple_key, sctx->d_ple_key_raw.f32(), L.ple_value, sctx->d_ple_val.f32(), sctx->d_ple_emb.f32(),
                      m, impl_->opts.use_fused_ple_kv);
      grouped_rmsnorm_batched_f32_cuda(sctx->d_ple_key_raw.f32(), L.ple_norm_key.f32(), sctx->d_ple_key.f32(), m, hc, H,
                                       c.rms_norm_eps, s);
      grouped_rmsnorm_batched_f32_cuda(res_in, L.ple_norm_query.f32(), sctx->d_ple_q.f32(), m, hc, H, c.rms_norm_eps,
                                       s);
      ple_gate_value_batched_f32_cuda(sctx->d_ple_key.f32(), sctx->d_ple_q.f32(), sctx->d_ple_val.f32(),
                                      sctx->d_ple_gated.f32(), m, hc, H, s);
      grouped_rmsnorm_batched_f32_cuda(sctx->d_ple_gated.f32(), L.ple_norm_conv.f32(), sctx->d_ple_norm.f32(), m, hc, H,
                                       c.rms_norm_eps, s);
      if (impl_->opts.use_ple_conv_ring && c.ple_conv_kernel >= 2 && c.ple_ngram_size >= 1) {
        ple_conv_residual_ring_prefill_f32_cuda(res_in, sctx->d_ple_gated.f32(), sctx->d_ple_norm.f32(),
                                                L.ple_conv1d.f32(), st.ple_conv_states[il].f32(), res_out, m, hc_dim,
                                                c.ple_conv_kernel, c.ple_ngram_size, st.ple_conv_ring_pos[il], s);
        st.ple_conv_ring_pos[il] += m;
      } else {
        ple_conv_residual_prefill_f32_cuda(res_in, sctx->d_ple_gated.f32(), sctx->d_ple_norm.f32(), L.ple_conv1d.f32(),
                                           st.ple_conv_states[il].f32(), res_out, m, hc_dim, c.ple_conv_kernel,
                                           c.ple_ngram_size, s);
      }
      std::swap(res_in, res_out);
    }

    // Attention / GDN block
    run_hc_mix(res_in, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, &L.hc_attn_inject, m);
    if (L.is_linear) {
      run_linear(L.attn_qkv, sctx->d_cur.f32(), sctx->d_qkv.f32(), m);
      run_linear(L.attn_gate, sctx->d_cur.f32(), sctx->d_z.f32(), m);
      run_linear_pair(L.ssm_alpha, sctx->d_alpha.f32(), L.ssm_beta, sctx->d_beta.f32(), sctx->d_cur.f32(), m,
                      impl_->opts.use_fused_in_proj_ba);
      gdn_prefill_sigmoid_f32_cuda(sctx->d_qkv.f32(), sctx->d_z.f32(), sctx->d_alpha.f32(), sctx->d_beta.f32(),
                                   L.ssm_conv1d.f32(), L.ssm_dt_bias.f32(), L.ssm_a.f32(), L.ssm_norm.f32(),
                                   c.rms_norm_eps, m, c.ssm_conv_kernel, c.ssm_group_count, c.ssm_time_step_rank,
                                   c.ssm_state_size, st.gdn_conv_states[sv].f32(), st.gdn_recurrent_states[sv].f32(),
                                   sctx->d_conv_tmp.f32(), sctx->d_gdn_out.f32(), s, impl_->opts.use_gdn_conv_ring,
                                   c.gdn_repeat_interleave);
      run_linear(L.ssm_out, sctx->d_gdn_out.f32(), sctx->d_block_out.f32(), m);
    } else {
      const std::int32_t* sel_table = nullptr;
      int sparse_width = 0;
      if (L.has_qsa) {
        const int cr = c.compress_ratios[static_cast<std::size_t>(il)];
        const int eff_top_k = impl_->effective_qsa_top_k();
        const bool use_policy =
            c.qsa_exact_tail_only || impl_->qsa_sink_tokens > 0 || impl_->qsa_local_tokens > 0;
        // Unified bounded invariant: sink_blks + local_blks <= k_budget_blks so sparse_width stays eff_top_k + cr - 1.
        sparse_width = (eff_top_k > 0) ? (eff_top_k + cr - 1) : 0;
        if (sparse_width > sctx->qsa_sel_stride) {
          ensure_dev_buf(sctx->d_sel_pos,
                         static_cast<std::size_t>(impl_->opts.prefill_chunk) *
                             static_cast<std::size_t>(sparse_width) * sizeof(std::int32_t),
                         s);
          sctx->qsa_sel_stride = sparse_width;
        }
        const bool need_qsa_q =
            (eff_top_k > 0) && ((!impl_->opts.use_qsa_k_only_below_2k) || (phys_pos + m > sparse_width));
        if (need_qsa_q) {
          run_linear(L.idx_q_proj, sctx->d_cur.f32(), sctx->d_iq.f32(), m);
        }
        run_linear(L.idx_k_proj, sctx->d_cur.f32(), sctx->d_ik.f32(), m);
        float* qsa_work_ptr = nullptr;
        std::size_t qsa_work_floats = 0;
        if (eff_top_k > 0 && phys_pos + m > sparse_width) {
          const int n_blocks_now = (phys_pos + m) / cr;
          const int max_ctx_blocks = std::max(1, impl_->opts.max_ctx / cr);
          const std::size_t need_now =
              qsa_indexer_prefill_work_floats(m, n_blocks_now, c.indexer_head_count, c.indexer_key_length);
          if (sctx->d_qsa_prefill_work.bytes < need_now * sizeof(float)) {
            const int grow_blocks =
                std::min(max_ctx_blocks, std::max(std::min(max_ctx_blocks, 8192), n_blocks_now * 2));
            const std::size_t grow_floats = qsa_indexer_prefill_work_floats(
                impl_->opts.prefill_chunk, grow_blocks, c.indexer_head_count, c.indexer_key_length);
            ensure_dev_buf(sctx->d_qsa_prefill_work, grow_floats * sizeof(float), s);
          }
          qsa_work_ptr = sctx->d_qsa_prefill_work.f32();
          qsa_work_floats = sctx->d_qsa_prefill_work.bytes / sizeof(float);
        }
        const float* iq_ptr = need_qsa_q ? sctx->d_iq.f32() : nullptr;
        float* pooled_ptr = (impl_->opts.use_qsa_pooled_cache && st.idx_k_pooled_caches[sv].p != nullptr)
                                ? st.idx_k_pooled_caches[sv].f32()
                                : nullptr;
        int* pooled_valid_ptr = pooled_ptr ? &st.idx_k_pooled_valid_blocks[sv] : nullptr;
        if (kv_bf16) {
          const std::int64_t* slot_rpos_dev = use_slot_rope_pos_for_qsa ? sctx->d_slot_rope_pos.i64() : nullptr;
          qsa_indexer_pooled_prefill_select_bf16_cuda(
              iq_ptr, sctx->d_ik.f32(), L.idx_q_norm.f32(), L.idx_k_norm.f32(), c.rms_norm_eps, c.rope_theta,
              c.rotary_dim, c.indexer_head_count, c.indexer_key_length, cr, eff_top_k, m, phys_pos,
              st.idx_k_caches[sv].bf16(), pooled_ptr, pooled_valid_ptr, sctx->d_block_scores.f32(),
              sctx->d_sel_pos.i32(), sctx->qsa_sel_stride, s, rope_pos, slot_rpos_dev, qsa_work_ptr, qsa_work_floats,
              c.qsa_exact_tail_only, impl_->qsa_sink_tokens, impl_->qsa_local_tokens);
        } else {
          qsa_indexer_pooled_prefill_select_f32_cuda(
              iq_ptr, sctx->d_ik.f32(), L.idx_q_norm.f32(), L.idx_k_norm.f32(), c.rms_norm_eps, c.rope_theta,
              c.rotary_dim, c.indexer_head_count, c.indexer_key_length, cr, eff_top_k, m, phys_pos,
              st.idx_k_caches[sv].f32(), pooled_ptr, pooled_valid_ptr, sctx->d_block_scores.f32(),
              sctx->d_sel_pos.i32(), sctx->qsa_sel_stride, s, rope_pos, qsa_work_ptr, qsa_work_floats,
              c.qsa_exact_tail_only, impl_->qsa_sink_tokens, impl_->qsa_local_tokens);
        }
        sel_table = (eff_top_k > 0) ? sctx->d_sel_pos.i32() : nullptr;

        for (int t = 0; t < m; ++t) {
          const int n_kv = phys_pos + t + 1;
          const bool is_sparse_t = (eff_top_k > 0 && n_kv > sparse_width);
          int att_toks = n_kv;
          if (is_sparse_t) {
            if (use_policy) {
              const int n_blks = n_kv / cr;
              const int tail = n_kv - n_blks * cr;
              const int k_b = std::max(1, eff_top_k / cr);
              const int eff_b = std::min(n_blks, k_b);
              att_toks = std::min(n_kv, eff_b * cr + tail);
            } else {
              att_toks = std::min(n_kv, sparse_width);
            }
          }
          {
            std::lock_guard<std::mutex> lk(impl_->qsa_stats_mu);
            impl_->qsa_stats.attended_kv_tokens += static_cast<std::uint64_t>(att_toks);
            impl_->qsa_stats.dense_kv_tokens += static_cast<std::uint64_t>(n_kv);
            if (sv == impl_->first_qsa_visit) {
              impl_->qsa_stats.decode_steps += 1;
              impl_->qsa_stats.top_k_tokens = eff_top_k;
              if (is_sparse_t) {
                impl_->qsa_stats.sparse_decode_steps += 1;
              } else {
                impl_->qsa_stats.dense_fallback_steps += 1;
              }
            }
          }
        }
      }
      run_linear(L.attn_q, sctx->d_cur.f32(), sctx->d_qg.f32(), m);
      run_linear(L.attn_k, sctx->d_cur.f32(), sctx->d_kr.f32(), m);
      run_linear(L.attn_v, sctx->d_cur.f32(), sctx->d_vr.f32(), m);
      float* split_ptr = (impl_->opts.use_qsa_splitk && sctx->d_qsa_split_scratch.p != nullptr)
                             ? sctx->d_qsa_split_scratch.f32()
                             : nullptr;
      const std::size_t split_floats = split_ptr ? (sctx->d_qsa_split_scratch.bytes / sizeof(float)) : 0u;
      const bool kv_q4 = impl_->opts.kv_q4 && (c.head_dim == 256);
      if (kv_q4) {
        full_attn_qsa_prefill_q4_cuda(sctx->d_qg.f32(), sctx->d_kr.f32(), sctx->d_vr.f32(), L.attn_q_norm.f32(),
                                      L.attn_k_norm.f32(), c.rms_norm_eps, c.rope_theta, c.num_attention_heads,
                                      c.num_key_value_heads, c.head_dim, c.rotary_dim, m, phys_pos, sel_table,
                                      sctx->qsa_sel_stride, sparse_width, st.k_caches[sv].u8(), st.v_caches[sv].u8(),
                                      sctx->d_q_sc.f32(), sctx->d_g_sc.f32(), sctx->d_attn_out.f32(), s, rope_pos,
                                      split_ptr, split_floats);
      } else if (kv_bf16) {
        float* q_tap_ptr = nullptr;
        if (q_pre_rope_tap_out != nullptr) {
          const std::size_t attn_dim =
              static_cast<std::size_t>(c.num_attention_heads) * static_cast<std::size_t>(c.head_dim);
          ensure_dev_buf(sctx->d_thermal_q_tap, static_cast<std::size_t>(m) * attn_dim * sizeof(float), s);
          q_tap_ptr = sctx->d_thermal_q_tap.f32();
        }
        full_attn_qsa_prefill_bf16_cuda(sctx->d_qg.f32(), sctx->d_kr.f32(), sctx->d_vr.f32(), L.attn_q_norm.f32(),
                                        L.attn_k_norm.f32(), c.rms_norm_eps, c.rope_theta, c.num_attention_heads,
                                        c.num_key_value_heads, c.head_dim, c.rotary_dim, m, phys_pos, sel_table,
                                        sctx->qsa_sel_stride, sparse_width, st.k_caches[sv].bf16(),
                                        st.v_caches[sv].bf16(), sctx->d_q_sc.f32(), sctx->d_g_sc.f32(),
                                        sctx->d_attn_out.f32(), s, rope_pos, q_tap_ptr, split_ptr, split_floats);
        if (q_pre_rope_tap_out != nullptr && full_visit_to_store_idx != nullptr) {
          const int store_l = (*full_visit_to_store_idx)[static_cast<std::size_t>(sv)];
          if (store_l >= 0) {
            const std::size_t attn_dim =
                static_cast<std::size_t>(c.num_attention_heads) * static_cast<std::size_t>(c.head_dim);
            const std::size_t copy_floats = static_cast<std::size_t>(m) * attn_dim;
            float* dst = (*q_pre_rope_tap_out)[static_cast<std::size_t>(store_l)].data() + tap_row_offset * attn_dim;
            CUDA_CHECK(cudaMemcpyAsync(dst, sctx->d_thermal_q_tap.p, copy_floats * sizeof(float),
                                       cudaMemcpyDeviceToHost, s));
          }
        }
      } else {
        full_attn_qsa_prefill_f32_cuda(sctx->d_qg.f32(), sctx->d_kr.f32(), sctx->d_vr.f32(), L.attn_q_norm.f32(),
                                       L.attn_k_norm.f32(), c.rms_norm_eps, c.rope_theta, c.num_attention_heads,
                                       c.num_key_value_heads, c.head_dim, c.rotary_dim, m, phys_pos, sel_table,
                                       sctx->qsa_sel_stride, sparse_width, st.k_caches[sv].f32(),
                                       st.v_caches[sv].f32(), sctx->d_q_sc.f32(), sctx->d_g_sc.f32(),
                                       sctx->d_attn_out.f32(), s, rope_pos, split_ptr, split_floats);
      }
      run_linear(L.attn_output, sctx->d_attn_out.f32(), sctx->d_block_out.f32(), m);
    }
    hc_combine_batched_f32_cuda(res_in, sctx->d_block_out.f32(), sctx->d_inject.f32(), res_out, m, hc, H, s);
    std::swap(res_in, res_out);

    // MoE + Shared Expert block
    run_hc_mix(res_in, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, &L.hc_ffn_inject, m);
    run_linear(L.ffn_gate_inp, sctx->d_cur.f32(), sctx->d_r_logits.f32(), m);
    route_top_k_softmax_batched_f32_cuda(sctx->d_r_logits.f32(), m, c.expert_count, c.expert_used_count,
                                         c.expert_weights_scale, sctx->d_r_exp.i32(), sctx->d_r_w.f32(), s);

    if (L.fp8_block_moe && load_stats_.all_experts_resident) {
      if (m >= 8 && c.expert_count <= 2048) {
        const std::size_t total_tk = static_cast<std::size_t>(m) * static_cast<std::size_t>(c.expert_used_count);
        ensure_dev_buf(sctx->d_moe_offsets, static_cast<std::size_t>(c.expert_count + 1) * sizeof(std::int32_t), s);
        ensure_dev_buf(sctx->d_moe_sorted_tk, total_tk * sizeof(std::int32_t), s);
        ensure_dev_buf(sctx->d_moe_down_out, total_tk * static_cast<std::size_t>(H) * sizeof(float), s);
        moe_group_tokens_by_expert_cuda(sctx->d_r_exp.i32(), m, c.expert_used_count, c.expert_count,
                                        sctx->d_moe_offsets.i32(), sctx->d_moe_sorted_tk.i32(), s);
        fp8_block_moe_gate_up_swiglu_grouped_f32_cuda(
            L.gate_exps_dev.u8(), L.gate_exps_scales_dev.f32(), L.gate_code_bytes, L.gate_scale_elems,
            L.up_exps_dev.u8(), L.up_exps_scales_dev.f32(), L.up_code_bytes, L.up_scale_elems,
            sctx->d_moe_offsets.i32(), sctx->d_moe_sorted_tk.i32(), sctx->d_cur.f32(), sctx->d_ff_act_topk.f32(),
            c.expert_used_count, c.expert_count, c.expert_ffn_length, H, L.fp8_block_n, L.fp8_block_k, s);
        fp8_block_moe_down_grouped_f32_cuda(L.down_exps_dev.u8(), L.down_exps_scales_dev.f32(), L.down_code_bytes,
                                            L.down_scale_elems, sctx->d_moe_offsets.i32(), sctx->d_moe_sorted_tk.i32(),
                                            sctx->d_ff_act_topk.f32(), sctx->d_moe_down_out.f32(), c.expert_count, H,
                                            c.expert_ffn_length, L.fp8_block_n, L.fp8_block_k, s);
        moe_weighted_reduce_topk_f32_cuda(sctx->d_r_exp.i32(), sctx->d_r_w.f32(), sctx->d_moe_down_out.f32(),
                                          sctx->d_block_out.f32(), m, c.expert_used_count, c.expert_count, H, s);
      } else {
        fp8_block_moe_gate_up_swiglu_topk_batched_f32_cuda(
            L.gate_exps_dev.u8(), L.gate_exps_scales_dev.f32(), L.gate_code_bytes, L.gate_scale_elems,
            L.up_exps_dev.u8(), L.up_exps_scales_dev.f32(), L.up_code_bytes, L.up_scale_elems, sctx->d_r_exp.i32(),
            sctx->d_cur.f32(), sctx->d_ff_act_topk.f32(), m, c.expert_used_count, c.expert_count, c.expert_ffn_length,
            H, L.fp8_block_n, L.fp8_block_k, s);
        fp8_block_moe_down_reduce_topk_batched_f32_cuda(
            L.down_exps_dev.u8(), L.down_exps_scales_dev.f32(), L.down_code_bytes, L.down_scale_elems,
            sctx->d_r_exp.i32(), sctx->d_r_w.f32(), sctx->d_ff_act_topk.f32(), sctx->d_block_out.f32(), m,
            c.expert_used_count, c.expert_count, H, c.expert_ffn_length, L.fp8_block_n, L.fp8_block_k, s);
      }
    } else if (L.elastic_moe && load_stats_.all_experts_resident) {
      if (m >= 8 && c.expert_count <= 2048) {
        // Zero-sync GPU grouped-expert tiled Elastic MoE (0-ULP deterministic reduce, ~5x fewer expert weight reads).
        const std::size_t total_tk = static_cast<std::size_t>(m) * static_cast<std::size_t>(c.expert_used_count);
        ensure_dev_buf(sctx->d_moe_offsets, static_cast<std::size_t>(c.expert_count + 1) * sizeof(std::int32_t), s);
        ensure_dev_buf(sctx->d_moe_sorted_tk, total_tk * sizeof(std::int32_t), s);
        ensure_dev_buf(sctx->d_moe_down_out, total_tk * static_cast<std::size_t>(H) * sizeof(float), s);
        moe_group_tokens_by_expert_cuda(sctx->d_r_exp.i32(), m, c.expert_used_count, c.expert_count,
                                        sctx->d_moe_offsets.i32(), sctx->d_moe_sorted_tk.i32(), s);
        if (impl_->opts.use_tc_prefill && m >= 16) {
          elastic_moe_gate_up_swiglu_grouped_tc_f32_cuda(
              L.gate_moe_fmt, L.gate_exps_dev.u8(), L.gate_exps_scales_dev.u8(), L.gate_scale2_dev.f32(),
              L.gate_code_bytes, L.gate_scale_bytes, L.up_moe_fmt, L.up_exps_dev.u8(), L.up_exps_scales_dev.u8(),
              L.up_scale2_dev.f32(), L.up_code_bytes, L.up_scale_bytes, sctx->d_moe_offsets.i32(),
              sctx->d_moe_sorted_tk.i32(), sctx->d_cur.f32(), sctx->d_ff_act_topk.f32(), c.expert_used_count,
              c.expert_count, c.expert_ffn_length, H, s);
          elastic_moe_down_grouped_tc_f32_cuda(L.down_moe_fmt, L.down_exps_dev.u8(), L.down_exps_scales_dev.u8(),
                                               L.down_scale2_dev.f32(), L.down_code_bytes, L.down_scale_bytes,
                                               sctx->d_moe_offsets.i32(), sctx->d_moe_sorted_tk.i32(),
                                               sctx->d_ff_act_topk.f32(), sctx->d_moe_down_out.f32(), c.expert_count, H,
                                               c.expert_ffn_length, s);
        } else {
          elastic_moe_gate_up_swiglu_grouped_f32_cuda(
              L.gate_moe_fmt, L.gate_exps_dev.u8(), L.gate_exps_scales_dev.u8(), L.gate_scale2_dev.f32(),
              L.gate_code_bytes, L.gate_scale_bytes, L.up_moe_fmt, L.up_exps_dev.u8(), L.up_exps_scales_dev.u8(),
              L.up_scale2_dev.f32(), L.up_code_bytes, L.up_scale_bytes, sctx->d_moe_offsets.i32(),
              sctx->d_moe_sorted_tk.i32(), sctx->d_cur.f32(), sctx->d_ff_act_topk.f32(), c.expert_used_count,
              c.expert_count, c.expert_ffn_length, H, s);
          elastic_moe_down_grouped_f32_cuda(L.down_moe_fmt, L.down_exps_dev.u8(), L.down_exps_scales_dev.u8(),
                                            L.down_scale2_dev.f32(), L.down_code_bytes, L.down_scale_bytes,
                                            sctx->d_moe_offsets.i32(), sctx->d_moe_sorted_tk.i32(),
                                            sctx->d_ff_act_topk.f32(), sctx->d_moe_down_out.f32(), c.expert_count, H,
                                            c.expert_ffn_length, s);
        }
        moe_weighted_reduce_topk_f32_cuda(sctx->d_r_exp.i32(), sctx->d_r_w.f32(), sctx->d_moe_down_out.f32(),
                                          sctx->d_block_out.f32(), m, c.expert_used_count, c.expert_count, H, s);
      } else {
        // Zero-sync batched device-indexed fused Top-K Elastic MoE (2 launches for all `m` tokens, 0 host syncs!).
        elastic_moe_gate_up_swiglu_topk_batched_f32_cuda(
            L.gate_moe_fmt, L.gate_exps_dev.u8(), L.gate_exps_scales_dev.u8(), L.gate_scale2_dev.f32(),
            L.gate_code_bytes, L.gate_scale_bytes, L.up_moe_fmt, L.up_exps_dev.u8(), L.up_exps_scales_dev.u8(),
            L.up_scale2_dev.f32(), L.up_code_bytes, L.up_scale_bytes, sctx->d_r_exp.i32(), sctx->d_cur.f32(),
            sctx->d_ff_act_topk.f32(), m, c.expert_used_count, c.expert_count, c.expert_ffn_length, H, s);
        elastic_moe_down_reduce_topk_batched_f32_cuda(
            L.down_moe_fmt, L.down_exps_dev.u8(), L.down_exps_scales_dev.u8(), L.down_scale2_dev.f32(),
            L.down_code_bytes, L.down_scale_bytes, sctx->d_r_exp.i32(), sctx->d_r_w.f32(), sctx->d_ff_act_topk.f32(),
            sctx->d_block_out.f32(), m, c.expert_used_count, c.expert_count, H, c.expert_ffn_length, s);
      }
    } else if (m > 1) {
      // Grouped-by-expert path for GGUF (AllResident or Mode B LRU) and Elastic Mode B LRU:
      // fetches each active expert AT MOST ONCE per chunk, batches all tokens hitting that expert,
      // and reduces in exact k=0..top_k-1 order via moe_weighted_reduce_topk_f32_cuda (0-ULP deterministic!).
      const std::size_t n_route = static_cast<std::size_t>(m) * static_cast<std::size_t>(c.expert_used_count);
      CUDA_CHECK(
          cudaMemcpyAsync(impl_->h_exps_pinned, sctx->d_r_exp.p, n_route * sizeof(std::int32_t), cudaMemcpyDeviceToHost, s));
      CUDA_CHECK(cudaStreamSynchronize(s));

      std::vector<int> exp_counts(static_cast<std::size_t>(c.expert_count), 0);
      for (std::size_t tk = 0; tk < n_route; ++tk) {
        const int e = impl_->h_exps_pinned[tk];
        if (e < 0 || e >= c.expert_count) {
          throw std::out_of_range("Qwen4ExpGpuBackend: routed expert id out of range");
        }
        ++exp_counts[static_cast<std::size_t>(e)];
      }
      std::vector<int> exp_off(static_cast<std::size_t>(c.expert_count) + 1, 0);
      for (int e = 0; e < c.expert_count; ++e) {
        exp_off[static_cast<std::size_t>(e) + 1] =
            exp_off[static_cast<std::size_t>(e)] + exp_counts[static_cast<std::size_t>(e)];
      }
      std::vector<int> exp_cur = exp_off;
      for (int t = 0; t < m; ++t) {
        for (int k = 0; k < c.expert_used_count; ++k) {
          const int tk = t * c.expert_used_count + k;
          const int e = impl_->h_exps_pinned[static_cast<std::size_t>(tk)];
          const int dst_pos = exp_cur[static_cast<std::size_t>(e)]++;
          impl_->h_moe_t_idx_pinned[dst_pos] = t;
          impl_->h_moe_tk_idx_pinned[dst_pos] = tk;
        }
      }

      ensure_dev_buf(sctx->d_moe_x_grouped, static_cast<std::size_t>(m) * static_cast<std::size_t>(H) * sizeof(float), s);
      ensure_dev_buf(sctx->d_moe_t_idx, n_route * sizeof(std::int32_t), s);
      ensure_dev_buf(sctx->d_moe_tk_idx, n_route * sizeof(std::int32_t), s);
      ensure_dev_buf(sctx->d_moe_down_out, n_route * static_cast<std::size_t>(H) * sizeof(float), s);
      CUDA_CHECK(cudaMemcpyAsync(sctx->d_moe_t_idx.p, impl_->h_moe_t_idx_pinned, n_route * sizeof(std::int32_t),
                                 cudaMemcpyHostToDevice, s));
      CUDA_CHECK(cudaMemcpyAsync(sctx->d_moe_tk_idx.p, impl_->h_moe_tk_idx_pinned, n_route * sizeof(std::int32_t),
                                 cudaMemcpyHostToDevice, s));

      const dim3 row_block(256);
      for (int e = 0; e < c.expert_count; ++e) {
        const int off = exp_off[static_cast<std::size_t>(e)];
        const int cnt = exp_counts[static_cast<std::size_t>(e)];
        if (cnt <= 0) continue;

        const dim3 row_grid(static_cast<unsigned int>((H + 255) / 256), static_cast<unsigned int>(cnt));
        gather_rows_f32_kernel<<<row_grid, row_block, 0, s>>>(sctx->d_cur.f32(), sctx->d_moe_t_idx.i32() + off,
                                                              sctx->d_moe_x_grouped.f32(), cnt, H);
        CUDA_CHECK(cudaGetLastError());

        if (!L.elastic_moe && !L.fp8_block_moe) {
          const void* gate_ptr = nullptr;
          const void* up_ptr = nullptr;
          const void* down_ptr = nullptr;
          if (load_stats_.all_experts_resident) {
            gate_ptr = L.gate_exps_dev.u8() + static_cast<std::size_t>(e) * L.gate_exp_bytes;
            up_ptr = L.up_exps_dev.u8() + static_cast<std::size_t>(e) * L.up_exp_bytes;
            down_ptr = L.down_exps_dev.u8() + static_cast<std::size_t>(e) * L.down_exp_bytes;
          } else {
            const auto ptrs = sctx->expert_cache.fetch(*impl_->gguf, il, e, L, s);
            gate_ptr = ptrs.gate;
            up_ptr = ptrs.up;
            down_ptr = ptrs.down;
          }
          ggml_linear_f32_cuda(L.gate_exps_entry->type_id, gate_ptr, sctx->d_moe_x_grouped.f32(), sctx->d_ff_g.f32(),
                               cnt, c.expert_ffn_length, H, s);
          ggml_linear_f32_cuda(L.up_exps_entry->type_id, up_ptr, sctx->d_moe_x_grouped.f32(), sctx->d_ff_u.f32(), cnt,
                               c.expert_ffn_length, H, s);
          swiglu_mul_f32_cuda(sctx->d_ff_g.f32(), sctx->d_ff_u.f32(), sctx->d_ff_act.f32(), cnt * c.expert_ffn_length,
                              s);
          ggml_linear_f32_cuda(L.down_exps_entry->type_id, down_ptr, sctx->d_ff_act.f32(), sctx->d_e_out.f32(), cnt, H,
                               c.expert_ffn_length, s);
        } else if (L.fp8_block_moe) {
          const auto ptrs = sctx->expert_cache.fetch_fp8_block(*impl_->elastic, il, e, L, s);
          const auto* g_w = static_cast<const std::uint8_t*>(ptrs.gate);
          const auto* g_s = reinterpret_cast<const float*>(g_w + L.gate_scale_off);
          const auto* u_w = static_cast<const std::uint8_t*>(ptrs.up);
          const auto* u_s = reinterpret_cast<const float*>(u_w + L.up_scale_off);
          const auto* d_w = static_cast<const std::uint8_t*>(ptrs.down);
          const auto* d_s = reinterpret_cast<const float*>(d_w + L.down_scale_off);
          auto run_exp_fp8 = [&](const std::uint8_t* ew, const float* es, const float* ex, float* ey, int out_f,
                                 int in_f) {
            if (impl_->opts.use_tc_prefill && cnt >= 4) {
              const std::size_t xe = static_cast<std::size_t>(cnt) * static_cast<std::size_t>(in_f);
              const std::size_t we = static_cast<std::size_t>(out_f) * static_cast<std::size_t>(in_f);
              if (sctx->lt_gemm.prefers_fp16()) {
                ensure_dev_buf(sctx->d_x_16_scratch, xe * sizeof(__half), s);
                ensure_dev_buf(sctx->d_w_16_scratch, we * sizeof(__half), s);
                qwen4exp_f32_to_fp16_cuda(ex, sctx->d_x_16_scratch.f16(), xe, s);
                qwen4exp_dequant_fp8_block_to_fp16_cuda(ew, es, out_f, in_f, L.fp8_block_n, L.fp8_block_k,
                                                        sctx->d_w_16_scratch.f16(), s);
                if (sctx->lt_gemm.try_run_fp16(sctx->d_w_16_scratch.f16(), sctx->d_x_16_scratch.f16(), ey, cnt, out_f,
                                               in_f, 1.0f, s)) {
                  return;
                }
              } else {
                ensure_dev_buf(sctx->d_x_16_scratch, xe * sizeof(__nv_bfloat16), s);
                ensure_dev_buf(sctx->d_w_16_scratch, we * sizeof(__nv_bfloat16), s);
                qwen4exp_f32_to_bf16_cuda(ex, sctx->d_x_16_scratch.bf16(), xe, s);
                qwen4exp_dequant_fp8_block_to_bf16_cuda(ew, es, out_f, in_f, L.fp8_block_n, L.fp8_block_k,
                                                        sctx->d_w_16_scratch.bf16(), s);
                if (sctx->lt_gemm.try_run(sctx->d_w_16_scratch.bf16(), sctx->d_x_16_scratch.bf16(), ey, cnt, out_f,
                                          in_f, 1.0f, s)) {
                  return;
                }
              }
            }
            fp8_block_linear_f32_cuda(ew, es, ex, ey, cnt, out_f, in_f, L.fp8_block_n, L.fp8_block_k, s);
          };
          run_exp_fp8(g_w, g_s, sctx->d_moe_x_grouped.f32(), sctx->d_ff_g.f32(), c.expert_ffn_length, H);
          run_exp_fp8(u_w, u_s, sctx->d_moe_x_grouped.f32(), sctx->d_ff_u.f32(), c.expert_ffn_length, H);
          swiglu_mul_f32_cuda(sctx->d_ff_g.f32(), sctx->d_ff_u.f32(), sctx->d_ff_act.f32(), cnt * c.expert_ffn_length,
                              s);
          run_exp_fp8(d_w, d_s, sctx->d_ff_act.f32(), sctx->d_e_out.f32(), H, c.expert_ffn_length);
        } else {
          const auto ptrs = sctx->expert_cache.fetch_elastic(*impl_->elastic, il, e, L, s);
          const auto* g_c = static_cast<const std::uint8_t*>(ptrs.gate);
          const auto* g_s = g_c + L.gate_code_bytes;
          const auto* u_c = static_cast<const std::uint8_t*>(ptrs.up);
          const auto* u_s = u_c + L.up_code_bytes;
          const auto* d_c = static_cast<const std::uint8_t*>(ptrs.down);
          const auto* d_s = d_c + L.down_code_bytes;
          elastic_linear_f32_cuda(L.gate_moe_fmt, g_c, g_s, nullptr, L.gate_scale2.at(static_cast<std::size_t>(e)),
                                  sctx->d_moe_x_grouped.f32(), sctx->d_ff_g.f32(), cnt, c.expert_ffn_length, H, s);
          elastic_linear_f32_cuda(L.up_moe_fmt, u_c, u_s, nullptr, L.up_scale2.at(static_cast<std::size_t>(e)),
                                  sctx->d_moe_x_grouped.f32(), sctx->d_ff_u.f32(), cnt, c.expert_ffn_length, H, s);
          swiglu_mul_f32_cuda(sctx->d_ff_g.f32(), sctx->d_ff_u.f32(), sctx->d_ff_act.f32(), cnt * c.expert_ffn_length,
                              s);
          elastic_linear_f32_cuda(L.down_moe_fmt, d_c, d_s, nullptr, L.down_scale2.at(static_cast<std::size_t>(e)),
                                  sctx->d_ff_act.f32(), sctx->d_e_out.f32(), cnt, H, c.expert_ffn_length, s);
        }

        scatter_rows_f32_kernel<<<row_grid, row_block, 0, s>>>(sctx->d_e_out.f32(), sctx->d_moe_tk_idx.i32() + off,
                                                               sctx->d_moe_down_out.f32(), cnt, H);
        CUDA_CHECK(cudaGetLastError());
      }
      moe_weighted_reduce_topk_f32_cuda(sctx->d_r_exp.i32(), sctx->d_r_w.f32(), sctx->d_moe_down_out.f32(),
                                        sctx->d_block_out.f32(), m, c.expert_used_count, c.expert_count, H, s);
    } else {
      // Single-token decode (m == 1) direct path for GGUF or Mode B LRU cache.
      const std::size_t n_route = static_cast<std::size_t>(c.expert_used_count);
      CUDA_CHECK(
          cudaMemcpyAsync(impl_->h_exps_pinned, sctx->d_r_exp.p, n_route * sizeof(std::int32_t), cudaMemcpyDeviceToHost, s));
      CUDA_CHECK(
          cudaMemcpyAsync(impl_->h_exp_w_pinned, sctx->d_r_w.p, n_route * sizeof(float), cudaMemcpyDeviceToHost, s));
      CUDA_CHECK(cudaStreamSynchronize(s));

      CUDA_CHECK(cudaMemsetAsync(sctx->d_block_out.p, 0, static_cast<std::size_t>(H) * sizeof(float), s));
      const float* x_t = sctx->d_cur.f32();
      float* out_t = sctx->d_block_out.f32();
      for (int k = 0; k < c.expert_used_count; ++k) {
        const int e = impl_->h_exps_pinned[k];
        if (e < 0 || e >= c.expert_count) {
          throw std::out_of_range("Qwen4ExpGpuBackend: routed expert id out of range");
        }
        const float w = impl_->h_exp_w_pinned[k];
        if (!L.elastic_moe && !L.fp8_block_moe) {
          const void* gate_ptr = nullptr;
          const void* up_ptr = nullptr;
          const void* down_ptr = nullptr;
          if (load_stats_.all_experts_resident) {
            gate_ptr = L.gate_exps_dev.u8() + static_cast<std::size_t>(e) * L.gate_exp_bytes;
            up_ptr = L.up_exps_dev.u8() + static_cast<std::size_t>(e) * L.up_exp_bytes;
            down_ptr = L.down_exps_dev.u8() + static_cast<std::size_t>(e) * L.down_exp_bytes;
          } else {
            const auto ptrs = sctx->expert_cache.fetch(*impl_->gguf, il, e, L, s);
            gate_ptr = ptrs.gate;
            up_ptr = ptrs.up;
            down_ptr = ptrs.down;
          }
          ggml_linear_f32_cuda(L.gate_exps_entry->type_id, gate_ptr, x_t, sctx->d_ff_g.f32(), 1, c.expert_ffn_length, H,
                               s);
          ggml_linear_f32_cuda(L.up_exps_entry->type_id, up_ptr, x_t, sctx->d_ff_u.f32(), 1, c.expert_ffn_length, H, s);
          swiglu_mul_f32_cuda(sctx->d_ff_g.f32(), sctx->d_ff_u.f32(), sctx->d_ff_act.f32(), c.expert_ffn_length, s);
          ggml_linear_f32_cuda(L.down_exps_entry->type_id, down_ptr, sctx->d_ff_act.f32(), sctx->d_e_out.f32(), 1, H,
                               c.expert_ffn_length, s);
        } else if (L.fp8_block_moe) {
          const auto ptrs = sctx->expert_cache.fetch_fp8_block(*impl_->elastic, il, e, L, s);
          const auto* g_w = static_cast<const std::uint8_t*>(ptrs.gate);
          const auto* g_s = reinterpret_cast<const float*>(g_w + L.gate_scale_off);
          const auto* u_w = static_cast<const std::uint8_t*>(ptrs.up);
          const auto* u_s = reinterpret_cast<const float*>(u_w + L.up_scale_off);
          const auto* d_w = static_cast<const std::uint8_t*>(ptrs.down);
          const auto* d_s = reinterpret_cast<const float*>(d_w + L.down_scale_off);
          fp8_block_linear_f32_cuda(g_w, g_s, x_t, sctx->d_ff_g.f32(), 1, c.expert_ffn_length, H, L.fp8_block_n,
                                    L.fp8_block_k, s);
          fp8_block_linear_f32_cuda(u_w, u_s, x_t, sctx->d_ff_u.f32(), 1, c.expert_ffn_length, H, L.fp8_block_n,
                                    L.fp8_block_k, s);
          swiglu_mul_f32_cuda(sctx->d_ff_g.f32(), sctx->d_ff_u.f32(), sctx->d_ff_act.f32(), c.expert_ffn_length, s);
          fp8_block_linear_f32_cuda(d_w, d_s, sctx->d_ff_act.f32(), sctx->d_e_out.f32(), 1, H, c.expert_ffn_length,
                                    L.fp8_block_n, L.fp8_block_k, s);
        } else {
          const auto ptrs = sctx->expert_cache.fetch_elastic(*impl_->elastic, il, e, L, s);
          const auto* g_c = static_cast<const std::uint8_t*>(ptrs.gate);
          const auto* g_s = g_c + L.gate_code_bytes;
          const auto* u_c = static_cast<const std::uint8_t*>(ptrs.up);
          const auto* u_s = u_c + L.up_code_bytes;
          const auto* d_c = static_cast<const std::uint8_t*>(ptrs.down);
          const auto* d_s = d_c + L.down_code_bytes;
          elastic_linear_f32_cuda(L.gate_moe_fmt, g_c, g_s, nullptr, L.gate_scale2.at(static_cast<std::size_t>(e)), x_t,
                                  sctx->d_ff_g.f32(), 1, c.expert_ffn_length, H, s);
          elastic_linear_f32_cuda(L.up_moe_fmt, u_c, u_s, nullptr, L.up_scale2.at(static_cast<std::size_t>(e)), x_t,
                                  sctx->d_ff_u.f32(), 1, c.expert_ffn_length, H, s);
          swiglu_mul_f32_cuda(sctx->d_ff_g.f32(), sctx->d_ff_u.f32(), sctx->d_ff_act.f32(), c.expert_ffn_length, s);
          elastic_linear_f32_cuda(L.down_moe_fmt, d_c, d_s, nullptr, L.down_scale2.at(static_cast<std::size_t>(e)),
                                  sctx->d_ff_act.f32(), sctx->d_e_out.f32(), 1, H, c.expert_ffn_length, s);
        }
        axpy_f32_cuda(out_t, sctx->d_e_out.f32(), w, H, s);
      }
    }

    if (c.shared_expert_ffn_length > 0) {
      run_linear(L.ffn_gate_shexp, sctx->d_cur.f32(), sctx->d_ff_g.f32(), m);
      run_linear(L.ffn_up_shexp, sctx->d_cur.f32(), sctx->d_ff_u.f32(), m);
      swiglu_mul_f32_cuda(sctx->d_ff_g.f32(), sctx->d_ff_u.f32(), sctx->d_ff_act.f32(), m * c.shared_expert_ffn_length,
                          s);
      run_linear(L.ffn_down_shexp, sctx->d_ff_act.f32(), sctx->d_sh_out.f32(), m);
      shared_expert_gate_add_batched_f32_cuda(sctx->d_block_out.f32(), sctx->d_sh_out.f32(), L.ffn_gate_inp_shexp.f32(),
                                              sctx->d_cur.f32(), m, H, s);
    }

    hc_combine_batched_f32_cuda(res_in, sctx->d_block_out.f32(), sctx->d_inject.f32(), res_out, m, hc, H, s);
    std::swap(res_in, res_out);

    if (on_visit_tap != nullptr && *on_visit_tap) {
      const std::size_t n_hc_floats = static_cast<std::size_t>(m) * static_cast<std::size_t>(hc_dim);
      tap_hc_host.resize(n_hc_floats);
      tap_mean_host.resize(static_cast<std::size_t>(m) * static_cast<std::size_t>(H));
      CUDA_CHECK(cudaMemcpyAsync(tap_hc_host.data(), res_in, n_hc_floats * sizeof(float), cudaMemcpyDeviceToHost, s));
      CUDA_CHECK(cudaStreamSynchronize(s));
      const float inv_hc = 1.0f / static_cast<float>(hc);
      for (int t = 0; t < m; ++t) {
        const float* src_t = tap_hc_host.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(hc_dim);
        float* dst_t = tap_mean_host.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(H);
        for (int h = 0; h < H; ++h) {
          double sum = 0.0;
          for (int s_idx = 0; s_idx < hc; ++s_idx) {
            sum += static_cast<double>(src_t[static_cast<std::size_t>(s_idx) * H + static_cast<std::size_t>(h)]);
          }
          dst_t[static_cast<std::size_t>(h)] = static_cast<float>(sum * inv_hc);
        }
      }
      (*on_visit_tap)(
          Qwen4ExpVisitTap{vs.visit, vs.layer, vs.pass, vs.zone, hc, H, m, tap_mean_host, tap_hc_host});
    }
    if (stop_visit >= 0 && sv == stop_visit) break;
  }

  if (update_committed_tokens) {
    st.committed_tokens.insert(st.committed_tokens.end(), token_ids.begin(), token_ids.end());
  }

  if (all_logits_out != nullptr) {
    if (cur_stage != n_stages - 1) handoff_to_stage(n_stages - 1);
    const std::size_t vocab = static_cast<std::size_t>(c.vocab_size);
    all_logits_out->resize(static_cast<std::size_t>(m) * vocab);
    for (int row = 0; row < m; ++row) {
      const float* row_res = res_in + static_cast<std::size_t>(row) * hc_dim;
      run_hc_mix(row_res, impl_->output_hc_norm, impl_->output_hc_down, impl_->output_hc_up, nullptr, 1);
      run_linear(impl_->output_weight, sctx->d_cur.f32(), sctx->d_logits.f32(), 1);
      CUDA_CHECK(
          cudaMemcpyAsync(impl_->h_logits_pinned, sctx->d_logits.p, vocab * sizeof(float), cudaMemcpyDeviceToHost, s));
      CUDA_CHECK(cudaStreamSynchronize(s));
      std::memcpy(all_logits_out->data() + static_cast<std::size_t>(row) * vocab, impl_->h_logits_pinned,
                  vocab * sizeof(float));
    }
    if (update_committed_tokens) {
      st.last_logits.assign(all_logits_out->end() - static_cast<std::ptrdiff_t>(vocab), all_logits_out->end());
      st.has_last_logits = true;
      if (last_logits_out) *last_logits_out = st.last_logits;
    } else if (last_logits_out) {
      last_logits_out->assign(all_logits_out->end() - static_cast<std::ptrdiff_t>(vocab), all_logits_out->end());
    }
  } else if (compute_last_logits) {
    if (cur_stage != n_stages - 1) handoff_to_stage(n_stages - 1);
    const float* last_res = res_in + static_cast<std::size_t>(m - 1) * hc_dim;
    run_hc_mix(last_res, impl_->output_hc_norm, impl_->output_hc_down, impl_->output_hc_up, nullptr, 1);
    run_linear(impl_->output_weight, sctx->d_cur.f32(), sctx->d_logits.f32(), 1);
    const std::size_t vocab = static_cast<std::size_t>(c.vocab_size);
    CUDA_CHECK(
        cudaMemcpyAsync(impl_->h_logits_pinned, sctx->d_logits.p, vocab * sizeof(float), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    if (update_committed_tokens) {
      st.last_logits.assign(impl_->h_logits_pinned, impl_->h_logits_pinned + vocab);
      st.has_last_logits = true;
      if (last_logits_out) *last_logits_out = st.last_logits;
    } else if (last_logits_out) {
      last_logits_out->assign(impl_->h_logits_pinned, impl_->h_logits_pinned + vocab);
    }
  } else {
    if (update_committed_tokens) st.has_last_logits = false;
    if (last_logits_out) last_logits_out->clear();
  }
  if (final_hidden_out != nullptr && stop_visit < 0) {
    if (cur_stage != n_stages - 1) handoff_to_stage(n_stages - 1);
    run_hc_mix(res_in, impl_->output_hc_norm, impl_->output_hc_down, impl_->output_hc_up, nullptr, m);
    final_hidden_out->resize(static_cast<std::size_t>(m) * static_cast<std::size_t>(H));
    CUDA_CHECK(cudaMemcpyAsync(final_hidden_out->data(), sctx->d_cur.p,
                               final_hidden_out->size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
  }
}

void Qwen4ExpGpuBackend::forward_chunk_step_gpu(Qwen4ExpGpuSession& session, std::span<const std::int32_t> token_ids,
                                                bool compute_last_logits, std::vector<float>* last_logits_out) {
  const int pos0 = static_cast<int>(session.state_->committed_tokens.size());
  forward_chunk_step_impl(session, token_ids, pos0, -1, /*update_committed_tokens=*/true, compute_last_logits,
                          last_logits_out, nullptr, nullptr, 0, false, nullptr, -1);
}

void Qwen4ExpGpuBackend::forward_chunk_with_taps(Qwen4ExpGpuSession& session, std::span<const std::int32_t> token_ids,
                                                 const Qwen4ExpVisitTapCallback& on_tap, bool compute_last_logits,
                                                 std::vector<float>* last_logits_out, int stop_visit,
                                                 std::vector<float>* final_hidden_out) {
  if (token_ids.empty()) {
    if (last_logits_out) last_logits_out->clear();
    if (final_hidden_out) final_hidden_out->clear();
    return;
  }
  const auto& c = config();
  const std::size_t cur_pos = session.state_->committed_tokens.size();
  if (cur_pos + token_ids.size() > static_cast<std::size_t>(impl_->opts.max_ctx)) {
    throw std::runtime_error("Qwen4ExpGpuBackend::forward_chunk_with_taps: context length exceeded max_ctx");
  }
  for (std::int32_t tok : token_ids) {
    if (tok < 0 || tok >= c.vocab_size) {
      throw std::out_of_range("Qwen4ExpGpuBackend::forward_chunk_with_taps: token_id out of range");
    }
  }
  const Qwen4ExpVisitTapCallback* tap_ptr = on_tap ? &on_tap : nullptr;
  if (final_hidden_out) {
    final_hidden_out->clear();
    final_hidden_out->reserve(token_ids.size() * static_cast<std::size_t>(c.hidden_size));
  }
  std::vector<float> chunk_final;
  const std::size_t chunk_cap = static_cast<std::size_t>(std::max(1, impl_->opts.prefill_chunk));
  for (std::size_t off = 0; off < token_ids.size(); off += chunk_cap) {
    const std::size_t n = std::min(chunk_cap, token_ids.size() - off);
    const bool need_logits = compute_last_logits && (off + n == token_ids.size());
    const int pos0 = static_cast<int>(session.state_->committed_tokens.size());
    forward_chunk_step_impl(session, token_ids.subspan(off, n), pos0, -1, /*update_committed_tokens=*/true,
                            need_logits, need_logits ? last_logits_out : nullptr, nullptr, nullptr, 0, false, tap_ptr,
                            stop_visit, (final_hidden_out && stop_visit < 0) ? &chunk_final : nullptr);
    if (final_hidden_out && stop_visit < 0) {
      final_hidden_out->insert(final_hidden_out->end(), chunk_final.begin(), chunk_final.end());
    }
  }
}

ingine::model::EmbeddingResult Qwen4ExpGpuBackend::embed(const ingine::model::EmbeddingRequest& req) {
  std::lock_guard lock(impl_->mu);
  const auto& c = config();
  const int H = c.hidden_size;
  const int V = c.vocab_size;
  const int n_taps = c.total_visits();
  if (req.inputs.empty()) throw std::invalid_argument("embed: inputs must not be empty");
  if (!req.images.empty()) throw std::invalid_argument("embed: qwen4exp does not support images");
  if (!req.audios.empty()) throw std::invalid_argument("embed: qwen4exp does not support audio");
  if (req.use_platos_key) {
    throw std::invalid_argument("embed: platos_key requested but qwen4exp has no platos_key loaded");
  }
  if (req.tap_layer.has_value() && (*req.tap_layer < 0 || *req.tap_layer >= n_taps)) {
    throw std::invalid_argument("embed: tap_layer " + std::to_string(*req.tap_layer) + " out of range [0, " +
                                std::to_string(n_taps - 1) + "]");
  }
  if (req.dimensions.has_value() && (*req.dimensions <= 0 || *req.dimensions > H)) {
    throw std::invalid_argument("embed: dimensions must be in [1, " + std::to_string(H) + "]");
  }

  const bool use_tap = req.tap_layer.has_value();
  const int stop_visit = use_tap ? *req.tap_layer : -1;
  if (!impl_->embed_session) {
    impl_->embed_session = std::unique_ptr<Qwen4ExpGpuSession>(new Qwen4ExpGpuSession(*this));
  }

  ingine::model::EmbeddingResult res;
  res.embeddings.reserve(req.inputs.size());
  int total_tokens = 0;
  const auto t0 = std::chrono::steady_clock::now();

  for (const auto& seq : req.inputs) {
    if (seq.empty()) throw std::invalid_argument("embed: input sequence must not be empty");
    if (static_cast<int>(seq.size()) > impl_->opts.max_ctx) {
      throw std::invalid_argument("embed: input sequence length exceeds max_model_len");
    }
    for (std::int32_t tid : seq) {
      if (tid < 0 || tid >= V) {
        throw std::out_of_range("embed: token id out of vocab range");
      }
    }
    total_tokens += static_cast<int>(seq.size());
    impl_->embed_session->reset();

    std::vector<float> seq_rows;
    seq_rows.reserve(seq.size() * static_cast<std::size_t>(H));
    if (use_tap) {
      auto on_tap = [&](const Qwen4ExpVisitTap& tap) {
        if (tap.visit == stop_visit) {
          seq_rows.insert(seq_rows.end(), tap.hidden_states.begin(), tap.hidden_states.end());
        }
      };
      forward_chunk_with_taps(*impl_->embed_session, seq, on_tap, /*compute_last_logits=*/false, nullptr, stop_visit);
    } else {
      forward_chunk_with_taps(*impl_->embed_session, seq, {}, /*compute_last_logits=*/false, nullptr, -1, &seq_rows);
    }

    const std::size_t T = seq.size();
    std::vector<float> pooled(static_cast<std::size_t>(H), 0.0f);
    if (req.pooling == ingine::model::EmbeddingPooling::Mean) {
      const float inv_t = 1.0f / static_cast<float>(T);
      for (int h = 0; h < H; ++h) {
        double sum = 0.0;
        for (std::size_t t = 0; t < T; ++t) {
          sum += static_cast<double>(seq_rows[t * static_cast<std::size_t>(H) + static_cast<std::size_t>(h)]);
        }
        pooled[static_cast<std::size_t>(h)] = static_cast<float>(sum * inv_t);
      }
    } else if (req.pooling == ingine::model::EmbeddingPooling::LastToken) {
      const float* last = seq_rows.data() + (T - 1) * static_cast<std::size_t>(H);
      std::copy_n(last, H, pooled.data());
    } else {
      std::copy_n(seq_rows.data(), H, pooled.data());
    }

    auto l2_norm_vec = [](std::vector<float>& v) {
      double ss = 0.0;
      for (float x : v) ss += static_cast<double>(x) * static_cast<double>(x);
      if (ss > 0.0) {
        const float inv = static_cast<float>(1.0 / std::sqrt(ss));
        for (float& x : v) x *= inv;
      }
    };
    if (req.dimensions.has_value()) {
      if (req.normalize) l2_norm_vec(pooled);
      pooled.resize(static_cast<std::size_t>(*req.dimensions));
    }
    if (req.normalize) l2_norm_vec(pooled);
    res.embeddings.push_back(std::move(pooled));
  }

  res.stats.total_prompt_tokens = total_tokens;
  res.stats.prefill_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  res.stats.effective_tap_layer = req.tap_layer.value_or(-1);
  res.stats.output_dim = req.dimensions.value_or(H);
  res.stats.kv_slots_allocated = impl_->opts.max_ctx;
  res.stats.lm_head_skipped = true;
  return res;
}

void Qwen4ExpGpuBackend::stream_prefill_thermal(Qwen4ExpGpuSession& session, std::span<const std::int32_t> tokens,
                                                const Qwen4ExpThermalConfig& cfg,
                                                ingine::thermal_multi::DeepMetalMultiStore& store,
                                                Qwen4ExpThermalStats& stats, bool reset_first) {
  if (!impl_->opts.kv_bf16 || (impl_->opts.kv_q4 && config().head_dim == 256)) {
    throw std::invalid_argument("stream_prefill_thermal: qwen4exp thermal KV requires kv_bf16 == true and kv_q4 == false");
  }
  const auto& c = config();
  const int V = c.vocab_size;
  const int num_full = static_cast<int>(impl_->full_visit_indices.size());
  const int kv_dim = c.full_kv_out_dim();
  const int idx_dim = c.indexer_key_length;
  const int micro = cfg.micro_page_tokens;

  const auto& geom = store.geometry();
  if (geom.num_full_layers != num_full || geom.num_q_heads != c.num_attention_heads ||
      geom.num_kv_heads != c.num_key_value_heads || geom.head_dim != c.head_dim || geom.rotary_dim != c.rotary_dim ||
      geom.micro_page_tokens != micro || geom.mla_shared_kv) {
    throw std::invalid_argument("stream_prefill_thermal: DeepMetalMultiStore geometry does not match qwen4exp config");
  }
  if (geom.aux_idx_dim != 0 && geom.aux_idx_dim != idx_dim) {
    throw std::invalid_argument("stream_prefill_thermal: DeepMetalMultiStore aux_idx_dim mismatch");
  }
  if (cfg.vram_max_tokens <= 0 || cfg.vram_max_tokens > impl_->opts.max_ctx || cfg.vram_target_tokens <= 0 ||
      cfg.vram_target_tokens >= cfg.vram_max_tokens || micro <= 0 || cfg.n_sinks < 0 ||
      cfg.n_sinks + micro > cfg.vram_max_tokens) {
    throw std::invalid_argument("stream_prefill_thermal: invalid thermal window configuration");
  }
  for (std::int32_t tid : tokens) {
    if (tid < 0 || tid >= V) {
      throw std::invalid_argument("stream_prefill_thermal: token id out of vocab range");
    }
  }

  auto& st = *session.state_;
  if (reset_first) {
    session.reset();
    store.clear();
    stats = Qwen4ExpThermalStats{};
    st.thermal_active = true;
  } else if (!st.thermal_active) {
    throw std::logic_error("stream_prefill_thermal: reset_first=false on non-thermal session");
  }

  const bool park_aux_idx = (geom.aux_idx_dim > 0);
  const bool use_slot_rpos = (cfg.rope_mode == ingine::thermal_multi::SparseRopeMode::RawLogicalPos);
  const int n_stages = static_cast<int>(impl_->stages.size());
  std::vector<int> stage_full_count(static_cast<std::size_t>(n_stages), 0);
  for (int l = 0; l < num_full; ++l) {
    const int sv = impl_->full_visit_indices[static_cast<std::size_t>(l)];
    const int il = impl_->visit_schedule[static_cast<std::size_t>(sv)].layer;
    const int st_i = impl_->layer_stage[static_cast<std::size_t>(il)];
    ++stage_full_count[static_cast<std::size_t>(st_i)];
  }

  const std::size_t layer_kv_elems = static_cast<std::size_t>(impl_->opts.max_ctx) * static_cast<std::size_t>(kv_dim);
  const std::size_t layer_idx_elems = static_cast<std::size_t>(impl_->opts.max_ctx) * static_cast<std::size_t>(idx_dim);
  const std::size_t page_floats = static_cast<std::size_t>(micro) * static_cast<std::size_t>(kv_dim);
  const std::size_t aux_page_floats = static_cast<std::size_t>(micro) * static_cast<std::size_t>(idx_dim);

  ScopedCudaDevice dev_guard(impl_->stages[0]->device_id);
  for (int st_i = 0; st_i < n_stages; ++st_i) {
    auto& sctx = *impl_->stages[static_cast<std::size_t>(st_i)];
    if (!sctx.has_full) continue;
    CUDA_CHECK(cudaSetDevice(sctx.device_id));
    const std::size_t nf = static_cast<std::size_t>(std::max(1, stage_full_count[static_cast<std::size_t>(st_i)]));
    ensure_dev_buf(sctx.d_thermal_k_tmp, layer_kv_elems * sizeof(__nv_bfloat16), sctx.stream);
    ensure_dev_buf(sctx.d_thermal_v_tmp, layer_kv_elems * sizeof(__nv_bfloat16), sctx.stream);
    if (idx_dim > 0) {
      ensure_dev_buf(sctx.d_thermal_idx_tmp, layer_idx_elems * sizeof(__nv_bfloat16), sctx.stream);
    }
    ensure_dev_buf(sctx.d_thermal_k_f32_tmp, nf * page_floats * sizeof(float), sctx.stream);
    ensure_dev_buf(sctx.d_thermal_v_f32_tmp, nf * page_floats * sizeof(float), sctx.stream);
    if (park_aux_idx) {
      ensure_dev_buf(sctx.d_thermal_idx_f32_tmp, nf * aux_page_floats * sizeof(float), sctx.stream);
    }
    ensure_dev_buf(sctx.d_thermal_slots, static_cast<std::size_t>(impl_->opts.max_ctx) * sizeof(int), sctx.stream);
    ensure_dev_buf(sctx.d_thermal_pos, static_cast<std::size_t>(impl_->opts.max_ctx) * sizeof(std::int64_t),
                   sctx.stream);
    ensure_dev_buf(sctx.d_thermal_delta, static_cast<std::size_t>(impl_->opts.max_ctx) * sizeof(std::int64_t),
                   sctx.stream);
    if (use_slot_rpos) {
      ensure_dev_buf(sctx.d_slot_rope_pos, static_cast<std::size_t>(impl_->opts.max_ctx) * sizeof(std::int64_t),
                     sctx.stream);
    }
  }

  struct PinnedSlabF32 {
    float* ptr = nullptr;
    std::size_t cap = 0;
    bool pinned = false;
    std::vector<float> fallback;
    ~PinnedSlabF32() { release(); }
    void release() noexcept {
      if (pinned && ptr) cudaFreeHost(ptr);
      ptr = nullptr;
      cap = 0;
      pinned = false;
      fallback.clear();
    }
    void ensure(std::size_t n) {
      if (n <= cap) return;
      release();
      if (n == 0) return;
      void* p_alloc = nullptr;
      if (cudaHostAlloc(&p_alloc, n * sizeof(float), cudaHostAllocDefault) == cudaSuccess) {
        ptr = static_cast<float*>(p_alloc);
        cap = n;
        pinned = true;
      } else {
        (void)cudaGetLastError();
        fallback.resize(n);
        ptr = fallback.data();
        cap = n;
        pinned = false;
      }
    }
    float* data() noexcept { return ptr; }
  };

  struct PinnedSlabU16 {
    std::uint16_t* ptr = nullptr;
    std::size_t cap = 0;
    bool pinned = false;
    std::vector<std::uint16_t> fallback;
    ~PinnedSlabU16() { release(); }
    void release() noexcept {
      if (pinned && ptr) cudaFreeHost(ptr);
      ptr = nullptr;
      cap = 0;
      pinned = false;
      fallback.clear();
    }
    void ensure(std::size_t n) {
      if (n <= cap) return;
      release();
      if (n == 0) return;
      void* p_alloc = nullptr;
      if (cudaHostAlloc(&p_alloc, n * sizeof(std::uint16_t), cudaHostAllocDefault) == cudaSuccess) {
        ptr = static_cast<std::uint16_t*>(p_alloc);
        cap = n;
        pinned = true;
      } else {
        (void)cudaGetLastError();
        fallback.resize(n);
        ptr = fallback.data();
        cap = n;
        pinned = false;
      }
    }
    std::uint16_t* data() noexcept { return ptr; }
  };

  auto unpack_bf16_exact = [](const std::uint16_t* s_ptr, float* dst, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
      const std::uint32_t bits = static_cast<std::uint32_t>(s_ptr[i]) << 16;
      float v = 0.0f;
      std::memcpy(&v, &bits, sizeof(v));
      dst[i] = v;
    }
  };

  PinnedSlabF32 host_k_slab;
  PinnedSlabU16 host_v_slab;
  PinnedSlabU16 host_aux_slab;

  struct ParkBatchJob {
    int evict_count = 0;
    std::vector<std::int64_t> page_logical_starts;
    std::vector<std::int32_t> batch_token_ids;
    std::vector<std::uint8_t> layer_has_aux;
  };

  std::vector<float> worker_v_page(static_cast<std::size_t>(num_full) * page_floats);
  std::vector<float> worker_aux_page(park_aux_idx ? static_cast<std::size_t>(num_full) * aux_page_floats : 0u);
  std::vector<const float*> worker_k_ptrs(static_cast<std::size_t>(num_full), nullptr);
  std::vector<const float*> worker_v_ptrs(static_cast<std::size_t>(num_full), nullptr);
  std::vector<const float*> worker_aux_ptrs(park_aux_idx ? static_cast<std::size_t>(num_full) : 0u, nullptr);
  for (int l = 0; l < num_full; ++l) {
    worker_v_ptrs[static_cast<std::size_t>(l)] = worker_v_page.data() + static_cast<std::size_t>(l) * page_floats;
    if (park_aux_idx) {
      worker_aux_ptrs[static_cast<std::size_t>(l)] =
          worker_aux_page.data() + static_cast<std::size_t>(l) * aux_page_floats;
    }
  }
  std::vector<std::int32_t> worker_page_tids(static_cast<std::size_t>(micro), 0);

  auto run_park_batch = [&](const ParkBatchJob& job) -> int {
    const int n_pages = job.evict_count / micro;
    const std::size_t evict_kv_floats = static_cast<std::size_t>(job.evict_count) * static_cast<std::size_t>(kv_dim);
    const std::size_t evict_aux_floats = static_cast<std::size_t>(job.evict_count) * static_cast<std::size_t>(idx_dim);
    for (int pi = 0; pi < n_pages; ++pi) {
      const std::size_t p_kv_off = static_cast<std::size_t>(pi) * page_floats;
      const std::size_t p_aux_off = static_cast<std::size_t>(pi) * aux_page_floats;
      for (int l = 0; l < num_full; ++l) {
        const std::size_t lu = static_cast<std::size_t>(l);
        worker_k_ptrs[lu] = host_k_slab.data() + lu * evict_kv_floats + p_kv_off;
        unpack_bf16_exact(host_v_slab.data() + lu * evict_kv_floats + p_kv_off,
                          worker_v_page.data() + lu * page_floats, page_floats);
        if (park_aux_idx) {
          float* adst = worker_aux_page.data() + lu * aux_page_floats;
          if (job.layer_has_aux[lu]) {
            unpack_bf16_exact(host_aux_slab.data() + lu * evict_aux_floats + p_aux_off, adst, aux_page_floats);
          } else {
            std::memset(adst, 0, aux_page_floats * sizeof(float));
          }
        }
      }
      const std::size_t t0 = static_cast<std::size_t>(pi) * static_cast<std::size_t>(micro);
      std::memcpy(worker_page_tids.data(), job.batch_token_ids.data() + t0,
                  static_cast<std::size_t>(micro) * sizeof(std::int32_t));
      const int pid = store.park_page_pre_rope_f32(job.page_logical_starts[static_cast<std::size_t>(pi)], micro,
                                                   worker_k_ptrs, worker_v_ptrs,
                                                   park_aux_idx ? &worker_aux_ptrs : nullptr, 0.0, &worker_page_tids);
      if (pid < 0) {
        throw std::runtime_error("stream_prefill_thermal: DeepMetalMultiStore::park_page_pre_rope_f32 failed");
      }
    }
    return n_pages;
  };

  struct AsyncParkWorker {
    std::function<int(const ParkBatchJob&)> fn;
    std::mutex mu;
    std::condition_variable cv_job;
    std::condition_variable cv_done;
    ParkBatchJob pending;
    bool has_job = false;
    bool stop = false;
    std::exception_ptr err;
    int pages_parked = 0;
    double park_ms = 0.0;
    std::thread thr;

    explicit AsyncParkWorker(bool enable, std::function<int(const ParkBatchJob&)> f) : fn(std::move(f)) {
      if (!enable) return;
      thr = std::thread([this]() {
        for (;;) {
          ParkBatchJob job;
          {
            std::unique_lock<std::mutex> lk(mu);
            cv_job.wait(lk, [&]() { return has_job || stop; });
            if (stop && !has_job) return;
            job = std::move(pending);
          }
          const auto tp0 = std::chrono::steady_clock::now();
          int parked_now = 0;
          std::exception_ptr local_err;
          try {
            parked_now = fn(job);
          } catch (...) {
            local_err = std::current_exception();
          }
          const double dt_ms =
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
          {
            std::lock_guard<std::mutex> lk(mu);
            pages_parked += parked_now;
            park_ms += dt_ms;
            if (local_err && !err) err = local_err;
            has_job = false;
          }
          cv_done.notify_one();
        }
      });
    }

    ~AsyncParkWorker() {
      if (!thr.joinable()) return;
      {
        std::lock_guard<std::mutex> lk(mu);
        stop = true;
      }
      cv_job.notify_one();
      thr.join();
    }

    double wait_idle() {
      if (!thr.joinable()) return 0.0;
      const auto tw0 = std::chrono::steady_clock::now();
      std::exception_ptr rethrow_err;
      {
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return !has_job; });
        if (err) {
          rethrow_err = err;
          err = nullptr;
        }
      }
      const double wait_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
      if (rethrow_err) std::rethrow_exception(rethrow_err);
      return wait_ms;
    }

    void submit(ParkBatchJob&& job) {
      {
        std::lock_guard<std::mutex> lk(mu);
        pending = std::move(job);
        has_job = true;
      }
      cv_job.notify_one();
    }
  };

  AsyncParkWorker async_worker(cfg.async_compaction, run_park_batch);

  const auto t_stream0 = std::chrono::steady_clock::now();
  const int step_cap = std::max(1, impl_->opts.prefill_chunk);
  const std::size_t total_n = tokens.size();

  for (std::size_t off = 0; off < total_n; off += static_cast<std::size_t>(step_cap)) {
    const int M = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(step_cap), total_n - off));

    while (st.thermal_active_len + M > cfg.vram_max_tokens) {
      const auto t_c0 = std::chrono::steady_clock::now();
      const int evict_begin = std::min(cfg.n_sinks, st.thermal_active_len);
      const int min_evict = ((st.thermal_active_len + M - cfg.vram_max_tokens + micro - 1) / micro) * micro;
      const int want_evict = ((st.thermal_active_len + M - cfg.vram_target_tokens + micro - 1) / micro) * micro;
      const int max_evict = ((st.thermal_active_len - evict_begin) / micro) * micro;
      const int evict_count = std::min(max_evict, std::max(min_evict, want_evict));
      if (evict_count <= 0 || evict_count < min_evict) {
        throw std::invalid_argument("stream_prefill_thermal: unable to evict enough micro-pages to fit next chunk");
      }

      if (cfg.async_compaction) {
        stats.async_wait_ms += async_worker.wait_idle();
      }

      const int n_evict_pages = evict_count / micro;
      const std::size_t evict_kv_floats = static_cast<std::size_t>(evict_count) * static_cast<std::size_t>(kv_dim);
      const std::size_t evict_aux_floats = static_cast<std::size_t>(evict_count) * static_cast<std::size_t>(idx_dim);
      host_k_slab.ensure(static_cast<std::size_t>(num_full) * evict_kv_floats);
      host_v_slab.ensure(static_cast<std::size_t>(num_full) * evict_kv_floats);
      if (park_aux_idx) {
        host_aux_slab.ensure(static_cast<std::size_t>(num_full) * evict_aux_floats);
      }

      for (int st_i = 0; st_i < n_stages; ++st_i) {
        auto& sctx = *impl_->stages[static_cast<std::size_t>(st_i)];
        if (!sctx.has_full) continue;
        CUDA_CHECK(cudaSetDevice(sctx.device_id));
        ensure_dev_buf(sctx.d_thermal_k_f32_tmp, evict_kv_floats * sizeof(float), sctx.stream);
        CUDA_CHECK(cudaMemcpyAsync(sctx.d_thermal_pos.p, st.thermal_slot_rope_pos.data() + evict_begin,
                                   static_cast<std::size_t>(evict_count) * sizeof(std::int64_t), cudaMemcpyHostToDevice,
                                   sctx.stream));
      }

      std::vector<std::uint8_t> layer_has_aux(static_cast<std::size_t>(num_full), 0u);
      for (int l = 0; l < num_full; ++l) {
        const int sv = impl_->full_visit_indices[static_cast<std::size_t>(l)];
        const int il = impl_->visit_schedule[static_cast<std::size_t>(sv)].layer;
        const auto& L = impl_->layers[static_cast<std::size_t>(il)];
        auto& sctx = *impl_->stages[static_cast<std::size_t>(L.stage_idx)];
        CUDA_CHECK(cudaSetDevice(sctx.device_id));
        const std::size_t lu = static_cast<std::size_t>(l);
        qwen4exp_unrotate_k_bf16_to_f32_cuda(st.k_caches[static_cast<std::size_t>(sv)].bf16(),
                                             sctx.d_thermal_pos.i64(), evict_begin, evict_count, c.num_key_value_heads,
                                             c.head_dim, c.rotary_dim, c.rope_theta, sctx.d_thermal_k_f32_tmp.f32(),
                                             sctx.stream);
        CUDA_CHECK(cudaMemcpyAsync(host_k_slab.data() + lu * evict_kv_floats, sctx.d_thermal_k_f32_tmp.p,
                                   evict_kv_floats * sizeof(float), cudaMemcpyDeviceToHost, sctx.stream));
        CUDA_CHECK(cudaMemcpyAsync(host_v_slab.data() + lu * evict_kv_floats,
                                   st.v_caches[static_cast<std::size_t>(sv)].bf16() +
                                       static_cast<std::size_t>(evict_begin) * static_cast<std::size_t>(kv_dim),
                                   evict_kv_floats * sizeof(std::uint16_t), cudaMemcpyDeviceToHost, sctx.stream));
        if (park_aux_idx && L.has_qsa && st.idx_k_caches[static_cast<std::size_t>(sv)].p != nullptr) {
          layer_has_aux[lu] = 1u;
          CUDA_CHECK(cudaMemcpyAsync(host_aux_slab.data() + lu * evict_aux_floats,
                                     st.idx_k_caches[static_cast<std::size_t>(sv)].bf16() +
                                         static_cast<std::size_t>(evict_begin) * static_cast<std::size_t>(idx_dim),
                                     evict_aux_floats * sizeof(std::uint16_t), cudaMemcpyDeviceToHost, sctx.stream));
        }
      }
      impl_->sync_all_stages();

      ParkBatchJob job;
      job.evict_count = evict_count;
      job.page_logical_starts.resize(static_cast<std::size_t>(n_evict_pages));
      for (int pi = 0; pi < n_evict_pages; ++pi) {
        job.page_logical_starts[static_cast<std::size_t>(pi)] =
            st.thermal_slot_logical_pos[static_cast<std::size_t>(evict_begin + pi * micro)];
      }
      job.batch_token_ids.assign(st.thermal_slot_token_ids.begin() + evict_begin,
                                 st.thermal_slot_token_ids.begin() + evict_begin + evict_count);
      job.layer_has_aux = std::move(layer_has_aux);

      if (cfg.async_compaction) {
        async_worker.submit(std::move(job));
      } else {
        const auto tp0 = std::chrono::steady_clock::now();
        stats.pages_parked += run_park_batch(job);
        stats.async_park_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
      }

      const int keep_count = st.thermal_active_len - evict_count;
      std::vector<int> src_slots(static_cast<std::size_t>(keep_count));
      std::vector<std::int64_t> delta_pos(static_cast<std::size_t>(keep_count), 0);
      std::vector<std::int64_t> new_logical(static_cast<std::size_t>(keep_count));
      std::vector<std::int64_t> new_rope(static_cast<std::size_t>(keep_count));
      std::vector<std::int32_t> new_tids(static_cast<std::size_t>(keep_count));

      for (int i = 0; i < evict_begin; ++i) {
        src_slots[static_cast<std::size_t>(i)] = i;
        delta_pos[static_cast<std::size_t>(i)] = 0;
        new_logical[static_cast<std::size_t>(i)] = st.thermal_slot_logical_pos[static_cast<std::size_t>(i)];
        new_rope[static_cast<std::size_t>(i)] = st.thermal_slot_rope_pos[static_cast<std::size_t>(i)];
        new_tids[static_cast<std::size_t>(i)] = st.thermal_slot_token_ids[static_cast<std::size_t>(i)];
      }
      const int tail_src_begin = evict_begin + evict_count;
      for (int old_s = tail_src_begin; old_s < st.thermal_active_len; ++old_s) {
        const int new_s = evict_begin + (old_s - tail_src_begin);
        const std::int64_t old_r = st.thermal_slot_rope_pos[static_cast<std::size_t>(old_s)];
        const std::int64_t new_r = (cfg.rope_mode == ingine::thermal_multi::SparseRopeMode::CompactSlotPos)
                                       ? static_cast<std::int64_t>(new_s)
                                       : old_r;
        src_slots[static_cast<std::size_t>(new_s)] = old_s;
        delta_pos[static_cast<std::size_t>(new_s)] = new_r - old_r;
        new_logical[static_cast<std::size_t>(new_s)] = st.thermal_slot_logical_pos[static_cast<std::size_t>(old_s)];
        new_rope[static_cast<std::size_t>(new_s)] = new_r;
        new_tids[static_cast<std::size_t>(new_s)] = st.thermal_slot_token_ids[static_cast<std::size_t>(old_s)];
      }

      if (keep_count > 0) {
        for (int st_i = 0; st_i < n_stages; ++st_i) {
          auto& sctx = *impl_->stages[static_cast<std::size_t>(st_i)];
          if (!sctx.has_full) continue;
          CUDA_CHECK(cudaSetDevice(sctx.device_id));
          CUDA_CHECK(cudaMemcpyAsync(sctx.d_thermal_slots.p, src_slots.data(),
                                     static_cast<std::size_t>(keep_count) * sizeof(int), cudaMemcpyHostToDevice,
                                     sctx.stream));
          CUDA_CHECK(cudaMemcpyAsync(sctx.d_thermal_delta.p, delta_pos.data(),
                                     static_cast<std::size_t>(keep_count) * sizeof(std::int64_t),
                                     cudaMemcpyHostToDevice, sctx.stream));
          if (use_slot_rpos) {
            CUDA_CHECK(cudaMemcpyAsync(sctx.d_slot_rope_pos.p, new_rope.data(),
                                       static_cast<std::size_t>(keep_count) * sizeof(std::int64_t),
                                       cudaMemcpyHostToDevice, sctx.stream));
          }
        }
        for (int l = 0; l < num_full; ++l) {
          const int sv = impl_->full_visit_indices[static_cast<std::size_t>(l)];
          const int il = impl_->visit_schedule[static_cast<std::size_t>(sv)].layer;
          const auto& L = impl_->layers[static_cast<std::size_t>(il)];
          auto& sctx = *impl_->stages[static_cast<std::size_t>(L.stage_idx)];
          CUDA_CHECK(cudaSetDevice(sctx.device_id));
          __nv_bfloat16* kc = st.k_caches[static_cast<std::size_t>(sv)].bf16();
          __nv_bfloat16* vc = st.v_caches[static_cast<std::size_t>(sv)].bf16();
          qwen4exp_rerotate_copy_k_bf16_cuda(kc, sctx.d_thermal_slots.i32(), sctx.d_thermal_delta.i64(), keep_count,
                                               c.num_key_value_heads, c.head_dim, c.rotary_dim, c.rope_theta,
                                               sctx.d_thermal_k_tmp.bf16(), sctx.stream);
          qwen4exp_gather_rows_bf16_cuda(vc, sctx.d_thermal_slots.i32(), keep_count, kv_dim,
                                         sctx.d_thermal_v_tmp.bf16(), sctx.stream);
          const std::size_t kv_bytes =
              static_cast<std::size_t>(keep_count) * static_cast<std::size_t>(kv_dim) * sizeof(__nv_bfloat16);
          CUDA_CHECK(cudaMemcpyAsync(kc, sctx.d_thermal_k_tmp.p, kv_bytes, cudaMemcpyDeviceToDevice, sctx.stream));
          CUDA_CHECK(cudaMemcpyAsync(vc, sctx.d_thermal_v_tmp.p, kv_bytes, cudaMemcpyDeviceToDevice, sctx.stream));
          if (L.has_qsa && st.idx_k_caches[static_cast<std::size_t>(sv)].p != nullptr) {
            __nv_bfloat16* idxc = st.idx_k_caches[static_cast<std::size_t>(sv)].bf16();
            qwen4exp_gather_rows_bf16_cuda(idxc, sctx.d_thermal_slots.i32(), keep_count, idx_dim,
                                           sctx.d_thermal_idx_tmp.bf16(), sctx.stream);
            const std::size_t idx_bytes =
                static_cast<std::size_t>(keep_count) * static_cast<std::size_t>(idx_dim) * sizeof(__nv_bfloat16);
            CUDA_CHECK(
                cudaMemcpyAsync(idxc, sctx.d_thermal_idx_tmp.p, idx_bytes, cudaMemcpyDeviceToDevice, sctx.stream));
            st.idx_k_pooled_valid_blocks[static_cast<std::size_t>(sv)] = 0;
          }
        }
        impl_->sync_all_stages();
      }

      st.thermal_active_len = keep_count;
      st.thermal_slot_logical_pos.swap(new_logical);
      st.thermal_slot_rope_pos.swap(new_rope);
      st.thermal_slot_token_ids.swap(new_tids);
      ++stats.compactions;
      stats.compact_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_c0).count();
    }

    const int phys_pos = st.thermal_active_len;
    const std::int64_t rope_pos = (cfg.rope_mode == ingine::thermal_multi::SparseRopeMode::CompactSlotPos)
                                      ? static_cast<std::int64_t>(phys_pos)
                                      : st.thermal_logical_len;
    const std::span<const std::int32_t> chunk = tokens.subspan(off, static_cast<std::size_t>(M));
    forward_chunk_step_impl(session, chunk, phys_pos, rope_pos, /*update_committed_tokens=*/false,
                            /*compute_last_logits=*/false, nullptr, nullptr, nullptr, 0, use_slot_rpos);
    for (int i = 0; i < M; ++i) {
      st.thermal_slot_logical_pos.push_back(st.thermal_logical_len + static_cast<std::int64_t>(i));
      st.thermal_slot_rope_pos.push_back(rope_pos + static_cast<std::int64_t>(i));
      st.thermal_slot_token_ids.push_back(chunk[static_cast<std::size_t>(i)]);
    }
    st.thermal_active_len += M;
    st.thermal_logical_len += M;
  }

  if (cfg.async_compaction) {
    stats.async_wait_ms += async_worker.wait_idle();
    stats.pages_parked += async_worker.pages_parked;
    stats.async_park_ms += async_worker.park_ms;
  }

  impl_->sync_all_stages();
  stats.stream_prefill_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_stream0).count();
  stats.logical_tokens_streamed = st.thermal_logical_len;
  stats.active_vram_tokens = st.thermal_active_len;
  stats.parked_ram_tokens = static_cast<std::int64_t>(store.page_count()) * static_cast<std::int64_t>(micro);
  stats.parked_ram_bytes = store.used_ram_bytes();
}

void Qwen4ExpGpuBackend::rehydrate_and_generate_thermal(Qwen4ExpGpuSession& session,
                                                         std::span<const std::int32_t> query_tokens,
                                                         int max_new_tokens, std::span<const std::int32_t> stop_ids,
                                                         const Qwen4ExpThermalConfig& cfg,
                                                         const ingine::thermal_multi::DeepMetalMultiStore& store,
                                                         std::vector<std::int32_t>& out_tokens,
                                                         Qwen4ExpThermalStats& stats) {
  out_tokens.clear();
  auto& st = *session.state_;
  if (!st.thermal_active) {
    throw std::logic_error("rehydrate_and_generate_thermal: session has not been initialized with stream_prefill_thermal");
  }
  const auto& c = config();
  const int V = c.vocab_size;
  const int Q = static_cast<int>(query_tokens.size());
  if (Q <= 0) throw std::invalid_argument("rehydrate_and_generate_thermal: empty query_tokens");
  if (max_new_tokens < 1) throw std::invalid_argument("rehydrate_and_generate_thermal: max_new_tokens must be >= 1");
  for (std::int32_t tid : query_tokens) {
    if (tid < 0 || tid >= V) {
      throw std::invalid_argument("rehydrate_and_generate_thermal: query token id out of vocab range");
    }
  }
  const int step_cap = std::max(1, impl_->opts.prefill_chunk);
  if (st.thermal_active_len + Q + max_new_tokens > impl_->opts.max_ctx) {
    throw std::invalid_argument("rehydrate_and_generate_thermal: active_len + query + max_new_tokens exceeds max_ctx");
  }

  const int n_layers = c.num_hidden_layers;
  const int n_visits = c.total_visits();
  const int num_full = static_cast<int>(impl_->full_visit_indices.size());
  const int kv_dim = c.full_kv_out_dim();
  const int idx_dim = c.indexer_key_length;
  const int attn_dim = c.num_attention_heads * c.head_dim;
  const bool park_aux_idx = (store.geometry().aux_idx_dim > 0);
  const bool use_slot_rpos = (cfg.rope_mode == ingine::thermal_multi::SparseRopeMode::RawLogicalPos);

  ScopedCudaDevice dev_guard(impl_->stages[0]->device_id);

  if (store.page_count() > 0) {
    std::vector<std::int32_t> saved_ple_history = st.ple_token_history;
    std::vector<std::int64_t> saved_ple_ring_pos = st.ple_conv_ring_pos;
    std::vector<std::vector<std::uint8_t>> saved_ple_conv(static_cast<std::size_t>(n_layers));
    std::vector<std::vector<std::uint8_t>> saved_gdn_conv(static_cast<std::size_t>(n_visits));
    std::vector<std::vector<std::uint8_t>> saved_gdn_rec(static_cast<std::size_t>(n_visits));
    for (int il = 0; il < n_layers; ++il) {
      auto& sctx = *impl_->stages[static_cast<std::size_t>(impl_->layer_stage[static_cast<std::size_t>(il)])];
      CUDA_CHECK(cudaSetDevice(sctx.device_id));
      if (st.ple_conv_states[static_cast<std::size_t>(il)].bytes > 0) {
        saved_ple_conv[static_cast<std::size_t>(il)].resize(st.ple_conv_states[static_cast<std::size_t>(il)].bytes);
        CUDA_CHECK(cudaMemcpyAsync(saved_ple_conv[static_cast<std::size_t>(il)].data(),
                                   st.ple_conv_states[static_cast<std::size_t>(il)].p,
                                   st.ple_conv_states[static_cast<std::size_t>(il)].bytes, cudaMemcpyDeviceToHost,
                                   sctx.stream));
      }
    }
    for (const auto& vs : impl_->visit_schedule) {
      const int sv = vs.visit;
      auto& sctx = *impl_->stages[static_cast<std::size_t>(impl_->layer_stage[static_cast<std::size_t>(vs.layer)])];
      CUDA_CHECK(cudaSetDevice(sctx.device_id));
      if (st.gdn_conv_states[static_cast<std::size_t>(sv)].bytes > 0) {
        saved_gdn_conv[static_cast<std::size_t>(sv)].resize(st.gdn_conv_states[static_cast<std::size_t>(sv)].bytes);
        CUDA_CHECK(cudaMemcpyAsync(saved_gdn_conv[static_cast<std::size_t>(sv)].data(),
                                   st.gdn_conv_states[static_cast<std::size_t>(sv)].p,
                                   st.gdn_conv_states[static_cast<std::size_t>(sv)].bytes, cudaMemcpyDeviceToHost,
                                   sctx.stream));
      }
      if (st.gdn_recurrent_states[static_cast<std::size_t>(sv)].bytes > 0) {
        saved_gdn_rec[static_cast<std::size_t>(sv)].resize(st.gdn_recurrent_states[static_cast<std::size_t>(sv)].bytes);
        CUDA_CHECK(cudaMemcpyAsync(saved_gdn_rec[static_cast<std::size_t>(sv)].data(),
                                   st.gdn_recurrent_states[static_cast<std::size_t>(sv)].p,
                                   st.gdn_recurrent_states[static_cast<std::size_t>(sv)].bytes, cudaMemcpyDeviceToHost,
                                   sctx.stream));
      }
    }
    impl_->sync_all_stages();

    const int pre_active = st.thermal_active_len;
    const std::int64_t pre_logical = st.thermal_logical_len;

    const auto t_p0 = std::chrono::steady_clock::now();
    std::vector<std::vector<float>> q_tap_all(
        static_cast<std::size_t>(num_full),
        std::vector<float>(static_cast<std::size_t>(Q) * static_cast<std::size_t>(attn_dim), 0.0f));
    for (int off = 0; off < Q; off += step_cap) {
      const int M = std::min(step_cap, Q - off);
      const int phys_pos = pre_active + off;
      const std::int64_t rope_pos = (cfg.rope_mode == ingine::thermal_multi::SparseRopeMode::CompactSlotPos)
                                        ? static_cast<std::int64_t>(phys_pos)
                                        : (pre_logical + static_cast<std::int64_t>(off));
      forward_chunk_step_impl(
          session, query_tokens.subspan(static_cast<std::size_t>(off), static_cast<std::size_t>(M)), phys_pos, rope_pos,
          /*update_committed_tokens=*/false, /*compute_last_logits=*/false, nullptr, &impl_->full_visit_to_store_idx,
          &q_tap_all, static_cast<std::size_t>(off), use_slot_rpos);
    }
    impl_->sync_all_stages();
    stats.query_probe_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_p0).count();

    const int n_probe = std::min(Q, std::max(1, cfg.max_query_probe_tokens));
    const int probe_row0 = Q - n_probe;
    std::vector<std::vector<float>> q_probe(static_cast<std::size_t>(num_full));
    for (int l = 0; l < num_full; ++l) {
      const float* s_ptr = q_tap_all[static_cast<std::size_t>(l)].data() +
                           static_cast<std::size_t>(probe_row0) * static_cast<std::size_t>(attn_dim);
      q_probe[static_cast<std::size_t>(l)].assign(
          s_ptr, s_ptr + static_cast<std::size_t>(n_probe) * static_cast<std::size_t>(attn_dim));
    }

    const auto t_r0 = std::chrono::steady_clock::now();
    std::vector<std::int32_t> query_tids(query_tokens.begin(), query_tokens.end());
    const auto active_gaps = store.collect_active_gap_next_starts(
        st.thermal_slot_logical_pos, st.thermal_slot_token_ids, query_tids, cfg.n_sinks, cfg.micro_page_tokens,
        cfg.retrieval);
    stats.retrieved_hits = store.retrieve_top_k_v3(q_probe, n_probe, cfg.rehydrate_top_k, cfg.retrieval, &query_tids,
                                                   &stats.retrieval_stats,
                                                   active_gaps.empty() ? nullptr : &active_gaps);
    stats.retrieve_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r0).count();

    const auto t_s0 = std::chrono::steady_clock::now();
    std::vector<int> pids;
    pids.reserve(stats.retrieved_hits.size());
    for (const auto& h : stats.retrieved_hits) {
      if (h.page_id >= 0 && std::find(pids.begin(), pids.end(), h.page_id) == pids.end()) {
        pids.push_back(h.page_id);
      }
    }
    std::sort(pids.begin(), pids.end(), [&](int a, int b) {
      return store.page(a).logical_start < store.page(b).logical_start;
    });

    const int S_len = std::min(cfg.n_sinks, pre_active);
    const int max_kv_for_splice = impl_->opts.max_ctx - Q - max_new_tokens;
    const int min_tail = std::min(cfg.recent_tail, pre_active - S_len);
    const int max_rehyd_tokens = std::max(0, max_kv_for_splice - S_len - min_tail);

    std::vector<int> splice_pids;
    int R_len = 0;
    for (int pid : pids) {
      const int nt = store.page(pid).n_tokens;
      if (R_len + nt <= max_rehyd_tokens) {
        splice_pids.push_back(pid);
        R_len += nt;
      }
    }

    const int T_len = std::min(pre_active - S_len, std::max(0, max_kv_for_splice - S_len - R_len));
    const int new_active_len = S_len + R_len + T_len;

    std::vector<std::vector<float>> rehyd_k_all(
        static_cast<std::size_t>(num_full),
        std::vector<float>(static_cast<std::size_t>(R_len) * static_cast<std::size_t>(kv_dim)));
    std::vector<std::vector<float>> rehyd_v_all(
        static_cast<std::size_t>(num_full),
        std::vector<float>(static_cast<std::size_t>(R_len) * static_cast<std::size_t>(kv_dim)));
    std::vector<std::vector<float>> rehyd_aux_all(
        park_aux_idx ? static_cast<std::size_t>(num_full) : 0u,
        std::vector<float>(park_aux_idx ? static_cast<std::size_t>(R_len) * static_cast<std::size_t>(idx_dim) : 0u));
    std::vector<std::int64_t> rehyd_logical(static_cast<std::size_t>(R_len));
    std::vector<std::int64_t> rehyd_rope(static_cast<std::size_t>(R_len));

    int r_cur = 0;
    std::vector<std::vector<float>> pk, pv, paux;
    for (int pid : splice_pids) {
      if (!store.rehydrate_page_f32(pid, pk, pv, park_aux_idx ? &paux : nullptr)) {
        throw std::runtime_error("rehydrate_and_generate_thermal: CRC32C rehydration failed for page " +
                                 std::to_string(pid));
      }
      const auto& pg = store.page(pid);
      const int nt = pg.n_tokens;
      const std::size_t kv_floats = static_cast<std::size_t>(nt) * static_cast<std::size_t>(kv_dim);
      const std::size_t aux_floats = static_cast<std::size_t>(nt) * static_cast<std::size_t>(idx_dim);
      for (int l = 0; l < num_full; ++l) {
        std::memcpy(rehyd_k_all[static_cast<std::size_t>(l)].data() +
                        static_cast<std::size_t>(r_cur) * static_cast<std::size_t>(kv_dim),
                    pk[static_cast<std::size_t>(l)].data(), kv_floats * sizeof(float));
        std::memcpy(rehyd_v_all[static_cast<std::size_t>(l)].data() +
                        static_cast<std::size_t>(r_cur) * static_cast<std::size_t>(kv_dim),
                    pv[static_cast<std::size_t>(l)].data(), kv_floats * sizeof(float));
        if (park_aux_idx) {
          std::memcpy(rehyd_aux_all[static_cast<std::size_t>(l)].data() +
                          static_cast<std::size_t>(r_cur) * static_cast<std::size_t>(idx_dim),
                      paux[static_cast<std::size_t>(l)].data(), aux_floats * sizeof(float));
        }
      }
      for (int i = 0; i < nt; ++i) {
        const std::int64_t lp = pg.logical_start + static_cast<std::int64_t>(i);
        rehyd_logical[static_cast<std::size_t>(r_cur + i)] = lp;
        rehyd_rope[static_cast<std::size_t>(r_cur + i)] =
            (cfg.rope_mode == ingine::thermal_multi::SparseRopeMode::CompactSlotPos)
                ? static_cast<std::int64_t>(S_len + r_cur + i)
                : lp;
      }
      r_cur += nt;
    }

    std::vector<int> tail_src_slots(static_cast<std::size_t>(T_len));
    std::vector<std::int64_t> tail_delta_pos(static_cast<std::size_t>(T_len), 0);
    std::vector<std::int64_t> new_logical(static_cast<std::size_t>(new_active_len));
    std::vector<std::int64_t> new_rope(static_cast<std::size_t>(new_active_len));
    std::vector<std::int32_t> new_tids(static_cast<std::size_t>(new_active_len), 0);
    for (int i = 0; i < S_len; ++i) {
      new_logical[static_cast<std::size_t>(i)] = st.thermal_slot_logical_pos[static_cast<std::size_t>(i)];
      new_rope[static_cast<std::size_t>(i)] = st.thermal_slot_rope_pos[static_cast<std::size_t>(i)];
      new_tids[static_cast<std::size_t>(i)] = st.thermal_slot_token_ids[static_cast<std::size_t>(i)];
    }
    for (int i = 0; i < R_len; ++i) {
      new_logical[static_cast<std::size_t>(S_len + i)] = rehyd_logical[static_cast<std::size_t>(i)];
      new_rope[static_cast<std::size_t>(S_len + i)] = rehyd_rope[static_cast<std::size_t>(i)];
    }
    const int tail_old_begin = pre_active - T_len;
    for (int i = 0; i < T_len; ++i) {
      const int old_s = tail_old_begin + i;
      const int new_s = S_len + R_len + i;
      const std::int64_t old_r = st.thermal_slot_rope_pos[static_cast<std::size_t>(old_s)];
      const std::int64_t new_r = (cfg.rope_mode == ingine::thermal_multi::SparseRopeMode::CompactSlotPos)
                                     ? static_cast<std::int64_t>(new_s)
                                     : old_r;
      tail_src_slots[static_cast<std::size_t>(i)] = old_s;
      tail_delta_pos[static_cast<std::size_t>(i)] = new_r - old_r;
      new_logical[static_cast<std::size_t>(new_s)] = st.thermal_slot_logical_pos[static_cast<std::size_t>(old_s)];
      new_rope[static_cast<std::size_t>(new_s)] = new_r;
      new_tids[static_cast<std::size_t>(new_s)] = st.thermal_slot_token_ids[static_cast<std::size_t>(old_s)];
    }

    const std::size_t rehyd_kv_floats = static_cast<std::size_t>(R_len) * static_cast<std::size_t>(kv_dim);
    const std::size_t rehyd_aux_floats = static_cast<std::size_t>(R_len) * static_cast<std::size_t>(idx_dim);
    const std::size_t tail_kv_elems = static_cast<std::size_t>(T_len) * static_cast<std::size_t>(kv_dim);
    const std::size_t tail_idx_elems = static_cast<std::size_t>(T_len) * static_cast<std::size_t>(idx_dim);
    const int n_stages = static_cast<int>(impl_->stages.size());
    for (int st_i = 0; st_i < n_stages; ++st_i) {
      auto& sctx = *impl_->stages[static_cast<std::size_t>(st_i)];
      if (!sctx.has_full) continue;
      CUDA_CHECK(cudaSetDevice(sctx.device_id));
      if (R_len > 0) {
        ensure_dev_buf(sctx.d_thermal_pos, static_cast<std::size_t>(R_len) * sizeof(std::int64_t), sctx.stream);
        ensure_dev_buf(sctx.d_thermal_k_f32_tmp, rehyd_kv_floats * sizeof(float), sctx.stream);
        ensure_dev_buf(sctx.d_thermal_v_f32_tmp, rehyd_kv_floats * sizeof(float), sctx.stream);
        if (park_aux_idx && rehyd_aux_floats > 0) {
          ensure_dev_buf(sctx.d_thermal_idx_f32_tmp, rehyd_aux_floats * sizeof(float), sctx.stream);
        }
        CUDA_CHECK(cudaMemcpyAsync(sctx.d_thermal_pos.p, rehyd_rope.data(),
                                   static_cast<std::size_t>(R_len) * sizeof(std::int64_t), cudaMemcpyHostToDevice,
                                   sctx.stream));
      }
      if (T_len > 0) {
        ensure_dev_buf(sctx.d_thermal_slots, static_cast<std::size_t>(T_len) * sizeof(int), sctx.stream);
        ensure_dev_buf(sctx.d_thermal_delta, static_cast<std::size_t>(T_len) * sizeof(std::int64_t), sctx.stream);
        ensure_dev_buf(sctx.d_thermal_k_tmp, tail_kv_elems * sizeof(__nv_bfloat16), sctx.stream);
        ensure_dev_buf(sctx.d_thermal_v_tmp, tail_kv_elems * sizeof(__nv_bfloat16), sctx.stream);
        if (idx_dim > 0 && tail_idx_elems > 0) {
          ensure_dev_buf(sctx.d_thermal_idx_tmp, tail_idx_elems * sizeof(__nv_bfloat16), sctx.stream);
        }
        CUDA_CHECK(cudaMemcpyAsync(sctx.d_thermal_slots.p, tail_src_slots.data(),
                                   static_cast<std::size_t>(T_len) * sizeof(int), cudaMemcpyHostToDevice, sctx.stream));
        CUDA_CHECK(cudaMemcpyAsync(sctx.d_thermal_delta.p, tail_delta_pos.data(),
                                   static_cast<std::size_t>(T_len) * sizeof(std::int64_t), cudaMemcpyHostToDevice,
                                   sctx.stream));
      }
      if (use_slot_rpos && new_active_len > 0) {
        ensure_dev_buf(sctx.d_slot_rope_pos, static_cast<std::size_t>(new_active_len) * sizeof(std::int64_t),
                       sctx.stream);
        CUDA_CHECK(cudaMemcpyAsync(sctx.d_slot_rope_pos.p, new_rope.data(),
                                   static_cast<std::size_t>(new_active_len) * sizeof(std::int64_t),
                                   cudaMemcpyHostToDevice, sctx.stream));
      }
    }
    for (int l = 0; l < num_full; ++l) {
      const int sv = impl_->full_visit_indices[static_cast<std::size_t>(l)];
      const int il = impl_->visit_schedule[static_cast<std::size_t>(sv)].layer;
      const auto& L = impl_->layers[static_cast<std::size_t>(il)];
      auto& sctx = *impl_->stages[static_cast<std::size_t>(L.stage_idx)];
      CUDA_CHECK(cudaSetDevice(sctx.device_id));
      __nv_bfloat16* kc = st.k_caches[static_cast<std::size_t>(sv)].bf16();
      __nv_bfloat16* vc = st.v_caches[static_cast<std::size_t>(sv)].bf16();
      __nv_bfloat16* idxc = (L.has_qsa && st.idx_k_caches[static_cast<std::size_t>(sv)].p != nullptr)
                                ? st.idx_k_caches[static_cast<std::size_t>(sv)].bf16()
                                : nullptr;

      if (T_len > 0) {
        qwen4exp_rerotate_copy_k_bf16_cuda(kc, sctx.d_thermal_slots.i32(), sctx.d_thermal_delta.i64(), T_len,
                                             c.num_key_value_heads, c.head_dim, c.rotary_dim, c.rope_theta,
                                             sctx.d_thermal_k_tmp.bf16(), sctx.stream);
        qwen4exp_gather_rows_bf16_cuda(vc, sctx.d_thermal_slots.i32(), T_len, kv_dim, sctx.d_thermal_v_tmp.bf16(),
                                       sctx.stream);
        if (idxc != nullptr) {
          qwen4exp_gather_rows_bf16_cuda(idxc, sctx.d_thermal_slots.i32(), T_len, idx_dim,
                                         sctx.d_thermal_idx_tmp.bf16(), sctx.stream);
        }
      }

      if (R_len > 0) {
        CUDA_CHECK(cudaMemcpyAsync(sctx.d_thermal_k_f32_tmp.p, rehyd_k_all[static_cast<std::size_t>(l)].data(),
                                   rehyd_kv_floats * sizeof(float), cudaMemcpyHostToDevice, sctx.stream));
        CUDA_CHECK(cudaMemcpyAsync(sctx.d_thermal_v_f32_tmp.p, rehyd_v_all[static_cast<std::size_t>(l)].data(),
                                   rehyd_kv_floats * sizeof(float), cudaMemcpyHostToDevice, sctx.stream));
        qwen4exp_rotate_f32_to_kv_bf16_cuda(
            sctx.d_thermal_k_f32_tmp.f32(), sctx.d_thermal_v_f32_tmp.f32(), sctx.d_thermal_pos.i64(), R_len,
            c.num_key_value_heads, c.head_dim, c.rotary_dim, c.rope_theta,
            kc + static_cast<std::size_t>(S_len) * static_cast<std::size_t>(kv_dim),
            vc + static_cast<std::size_t>(S_len) * static_cast<std::size_t>(kv_dim), sctx.stream);
        if (idxc != nullptr) {
          __nv_bfloat16* idx_dst = idxc + static_cast<std::size_t>(S_len) * static_cast<std::size_t>(idx_dim);
          if (park_aux_idx) {
            CUDA_CHECK(cudaMemcpyAsync(sctx.d_thermal_idx_f32_tmp.p, rehyd_aux_all[static_cast<std::size_t>(l)].data(),
                                       rehyd_aux_floats * sizeof(float), cudaMemcpyHostToDevice, sctx.stream));
            qwen4exp_f32_to_bf16_cuda(sctx.d_thermal_idx_f32_tmp.f32(), idx_dst, rehyd_aux_floats, sctx.stream);
          } else {
            CUDA_CHECK(cudaMemsetAsync(idx_dst, 0, rehyd_aux_floats * sizeof(__nv_bfloat16), sctx.stream));
          }
        }
      }

      if (T_len > 0) {
        const std::size_t tail_kv_bytes =
            static_cast<std::size_t>(T_len) * static_cast<std::size_t>(kv_dim) * sizeof(__nv_bfloat16);
        const std::size_t dst_kv_off = static_cast<std::size_t>(S_len + R_len) * static_cast<std::size_t>(kv_dim);
        CUDA_CHECK(cudaMemcpyAsync(kc + dst_kv_off, sctx.d_thermal_k_tmp.p, tail_kv_bytes, cudaMemcpyDeviceToDevice,
                                   sctx.stream));
        CUDA_CHECK(cudaMemcpyAsync(vc + dst_kv_off, sctx.d_thermal_v_tmp.p, tail_kv_bytes, cudaMemcpyDeviceToDevice,
                                   sctx.stream));
        if (idxc != nullptr) {
          const std::size_t tail_idx_bytes =
              static_cast<std::size_t>(T_len) * static_cast<std::size_t>(idx_dim) * sizeof(__nv_bfloat16);
          const std::size_t dst_idx_off = static_cast<std::size_t>(S_len + R_len) * static_cast<std::size_t>(idx_dim);
          CUDA_CHECK(cudaMemcpyAsync(idxc + dst_idx_off, sctx.d_thermal_idx_tmp.p, tail_idx_bytes,
                                     cudaMemcpyDeviceToDevice, sctx.stream));
        }
      }
    }

    st.ple_token_history = std::move(saved_ple_history);
    st.ple_conv_ring_pos = std::move(saved_ple_ring_pos);
    std::fill(st.idx_k_pooled_valid_blocks.begin(), st.idx_k_pooled_valid_blocks.end(), 0);
    for (int il = 0; il < n_layers; ++il) {
      auto& sctx = *impl_->stages[static_cast<std::size_t>(impl_->layer_stage[static_cast<std::size_t>(il)])];
      CUDA_CHECK(cudaSetDevice(sctx.device_id));
      if (!saved_ple_conv[static_cast<std::size_t>(il)].empty()) {
        CUDA_CHECK(cudaMemcpyAsync(st.ple_conv_states[static_cast<std::size_t>(il)].p,
                                   saved_ple_conv[static_cast<std::size_t>(il)].data(),
                                   st.ple_conv_states[static_cast<std::size_t>(il)].bytes, cudaMemcpyHostToDevice,
                                   sctx.stream));
      }
    }
    for (const auto& vs : impl_->visit_schedule) {
      const int sv = vs.visit;
      auto& sctx = *impl_->stages[static_cast<std::size_t>(impl_->layer_stage[static_cast<std::size_t>(vs.layer)])];
      CUDA_CHECK(cudaSetDevice(sctx.device_id));
      if (!saved_gdn_conv[static_cast<std::size_t>(sv)].empty()) {
        CUDA_CHECK(cudaMemcpyAsync(st.gdn_conv_states[static_cast<std::size_t>(sv)].p,
                                   saved_gdn_conv[static_cast<std::size_t>(sv)].data(),
                                   st.gdn_conv_states[static_cast<std::size_t>(sv)].bytes, cudaMemcpyHostToDevice,
                                   sctx.stream));
      }
      if (!saved_gdn_rec[static_cast<std::size_t>(sv)].empty()) {
        CUDA_CHECK(cudaMemcpyAsync(st.gdn_recurrent_states[static_cast<std::size_t>(sv)].p,
                                   saved_gdn_rec[static_cast<std::size_t>(sv)].data(),
                                   st.gdn_recurrent_states[static_cast<std::size_t>(sv)].bytes, cudaMemcpyHostToDevice,
                                   sctx.stream));
      }
    }
    impl_->sync_all_stages();

    st.thermal_active_len = new_active_len;
    st.thermal_slot_logical_pos.swap(new_logical);
    st.thermal_slot_rope_pos.swap(new_rope);
    st.thermal_slot_token_ids.swap(new_tids);
    stats.pages_rehydrated = static_cast<int>(splice_pids.size());
    stats.tokens_rehydrated = R_len;
    stats.rehydrate_splice_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_s0).count();
  }

  const auto t_qa0 = std::chrono::steady_clock::now();
  std::vector<float> logits;
  for (int off = 0; off < Q; off += step_cap) {
    const int M = std::min(step_cap, Q - off);
    const bool is_last = (off + M == Q);
    const int phys_pos = st.thermal_active_len;
    const std::int64_t rope_pos = (cfg.rope_mode == ingine::thermal_multi::SparseRopeMode::CompactSlotPos)
                                      ? static_cast<std::int64_t>(phys_pos)
                                      : st.thermal_logical_len;
    const std::span<const std::int32_t> chunk =
        query_tokens.subspan(static_cast<std::size_t>(off), static_cast<std::size_t>(M));
    forward_chunk_step_impl(session, chunk, phys_pos, rope_pos, /*update_committed_tokens=*/false, is_last,
                            is_last ? &logits : nullptr, nullptr, nullptr, 0, use_slot_rpos);
    for (int i = 0; i < M; ++i) {
      st.thermal_slot_logical_pos.push_back(st.thermal_logical_len + static_cast<std::int64_t>(i));
      st.thermal_slot_rope_pos.push_back(rope_pos + static_cast<std::int64_t>(i));
      st.thermal_slot_token_ids.push_back(chunk[static_cast<std::size_t>(i)]);
    }
    st.thermal_active_len += M;
    st.thermal_logical_len += M;
  }
  stats.query_answer_prefill_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_qa0).count();

  const auto t_dec0 = std::chrono::steady_clock::now();
  auto pick_greedy_checked = [&](const std::vector<float>& lg, std::int32_t& tok_out) -> bool {
    if (static_cast<int>(lg.size()) < V) return false;
    float best_v = -std::numeric_limits<float>::infinity();
    std::int32_t best_id = 0;
    for (int i = 0; i < V; ++i) {
      const float v = lg[static_cast<std::size_t>(i)];
      if (!std::isfinite(v)) return false;
      if (v > best_v) {
        best_v = v;
        best_id = i;
      }
    }
    tok_out = best_id;
    return true;
  };

  stats.finite_decode_steps = 0;
  stats.nonfinite_decode_steps = 0;
  ingine::model::StopChannelTracker stop_tracker(cfg.stop_channel);
  stop_tracker.prime(query_tokens);
  for (int step = 0; step < max_new_tokens; ++step) {
    std::int32_t next_tok = 0;
    if (!pick_greedy_checked(logits, next_tok)) {
      ++stats.nonfinite_decode_steps;
      break;
    }
    ++stats.finite_decode_steps;
    out_tokens.push_back(next_tok);
    if (stop_tracker.should_stop(next_tok, stop_ids)) break;
    if (step + 1 == max_new_tokens) break;

    const std::int32_t tok_arr[1] = {next_tok};
    const int phys_pos = st.thermal_active_len;
    const std::int64_t rope_pos = (cfg.rope_mode == ingine::thermal_multi::SparseRopeMode::CompactSlotPos)
                                      ? static_cast<std::int64_t>(phys_pos)
                                      : st.thermal_logical_len;
    forward_chunk_step_impl(session, std::span<const std::int32_t>(tok_arr, 1), phys_pos, rope_pos,
                            /*update_committed_tokens=*/false, /*compute_last_logits=*/true, &logits, nullptr, nullptr,
                            0, use_slot_rpos);
    st.thermal_slot_logical_pos.push_back(st.thermal_logical_len);
    st.thermal_slot_rope_pos.push_back(rope_pos);
    st.thermal_slot_token_ids.push_back(next_tok);
    ++st.thermal_active_len;
    ++st.thermal_logical_len;
  }
  impl_->sync_all_stages();
  stats.decode_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
  stats.active_vram_tokens = st.thermal_active_len;
}

void Qwen4ExpGpuBackend::forward_chunk_gpu(Qwen4ExpGpuSession& session, std::span<const std::int32_t> token_ids,
                                           bool compute_last_logits, std::vector<float>* last_logits_out) {
  if (token_ids.empty()) {
    if (last_logits_out) last_logits_out->clear();
    return;
  }
  const auto& c = config();
  const std::size_t cur_pos = session.state_->committed_tokens.size();
  if (cur_pos + token_ids.size() > static_cast<std::size_t>(impl_->opts.max_ctx)) {
    throw std::runtime_error("Qwen4ExpGpuBackend: context length exceeded max_ctx");
  }
  for (std::int32_t tok : token_ids) {
    if (tok < 0 || tok >= c.vocab_size) {
      throw std::out_of_range("Qwen4ExpGpuBackend: token_id out of range");
    }
  }
  const std::size_t chunk_cap = static_cast<std::size_t>(std::max(1, impl_->opts.prefill_chunk));
  for (std::size_t off = 0; off < token_ids.size(); off += chunk_cap) {
    const std::size_t n = std::min(chunk_cap, token_ids.size() - off);
    const bool need_logits = compute_last_logits && (off + n == token_ids.size());
    forward_chunk_step_gpu(session, token_ids.subspan(off, n), need_logits, need_logits ? last_logits_out : nullptr);
  }
}

std::vector<float> Qwen4ExpGpuBackend::forward_token_logits_gpu(Qwen4ExpGpuSession& session, std::int32_t token_id,
                                                                bool compute_logits) {
  std::vector<float> logits;
  const std::int32_t tok[1] = {token_id};
  forward_chunk_step_gpu(session, std::span<const std::int32_t>(tok, 1), compute_logits,
                         compute_logits ? &logits : nullptr);
  return logits;
}

GenerateStats Qwen4ExpGpuBackend::generate(std::span<const std::int32_t> prompt, int max_new_tokens,
                                           const Sampling& sampling, std::span<const std::int32_t> stop_ids,
                                           const std::function<bool(std::span<const std::int32_t>)>& on_tokens) {
  Prompt p;
  p.ids = prompt;
  return generate(p, max_new_tokens, sampling, stop_ids, on_tokens, {});
}

GenerateStats Qwen4ExpGpuBackend::generate(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
                                           std::span<const std::int32_t> stop_ids,
                                           const std::function<bool(std::span<const std::int32_t>)>& on_tokens) {
  return generate(prompt, max_new_tokens, sampling, stop_ids, on_tokens, PrefillCallback{});
}

GenerateStats Qwen4ExpGpuBackend::generate(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
                                           std::span<const std::int32_t> stop_ids,
                                           const std::function<bool(std::span<const std::int32_t>)>& on_tokens,
                                           const PrefillCallback& on_prefill) {
  BackendRequest req;
  req.prompt = prompt;
  req.cache_namespace = prompt.cache_namespace;
  req.use_prefix_cache = impl_->opts.prefix_cache && !prompt.bypass_prefix_cache;
  return generate_request(req, max_new_tokens, sampling, stop_ids, on_tokens, on_prefill);
}

GenerateStats Qwen4ExpGpuBackend::generate_request(const BackendRequest& req, int max_new_tokens,
                                                   const Sampling& sampling, std::span<const std::int32_t> stop_ids,
                                                   const std::function<bool(std::span<const std::int32_t>)>& on_tokens,
                                                   const PrefillCallback& on_prefill) {
  std::lock_guard lock(impl_->mu);
  GenerateStats stats;
  const auto& ids = req.prompt.ids;
  if (ids.empty()) throw std::invalid_argument("Qwen4ExpGpuBackend::generate_request: empty prompt");
  stats.prompt_tokens = static_cast<int>(ids.size());

  auto& sess = *impl_->default_session;
  auto& st = *sess.state_;
  BackendStateIdentity req_id = profile_.state_identity;
  req_id.cache_namespace = req.cache_namespace;

  const auto& cfg_ref = config();
  const std::size_t kv_elem_bytes = impl_->opts.kv_bf16 ? sizeof(__nv_bfloat16) : sizeof(float);
  const bool kv_q4_park = impl_->opts.kv_q4 && (cfg_ref.head_dim == 256);
  const std::size_t kv_row_bytes = kv_q4_park ? qwen4exp_kv_q4_row_bytes(cfg_ref.num_key_value_heads, cfg_ref.head_dim)
                                              : (static_cast<std::size_t>(cfg_ref.full_kv_out_dim()) * kv_elem_bytes);
  const std::size_t idx_row_bytes = static_cast<std::size_t>(cfg_ref.indexer_key_length) * kv_elem_bytes;

  auto capture_session_to_park = [&](bool on_device, bool is_root_prefix) -> Impl::ParkedSessionData {
    Impl::ParkedSessionData entry;
    entry.identity = st.identity;
    entry.committed_tokens = st.committed_tokens;
    entry.ple_token_history = st.ple_token_history;
    entry.ple_conv_ring_pos = st.ple_conv_ring_pos;
    entry.last_logits = st.last_logits;
    entry.has_last_logits = st.has_last_logits;
    entry.is_root_prefix = is_root_prefix;
    entry.on_device = on_device;
    const std::size_t tip = st.committed_tokens.size();
    const std::size_t n_layers_cfg = static_cast<std::size_t>(cfg_ref.num_hidden_layers);
    const std::size_t n_visits_cfg = impl_->visit_schedule.size();
    if (on_device) {
      entry.dev_ple_conv.resize(n_layers_cfg);
      entry.dev_gdn_conv.resize(n_visits_cfg);
      entry.dev_gdn_rec.resize(n_visits_cfg);
      entry.dev_k.resize(n_visits_cfg);
      entry.dev_v.resize(n_visits_cfg);
      entry.dev_idx_k.resize(n_visits_cfg);
    } else {
      entry.host_ple_conv.resize(n_layers_cfg);
      entry.host_gdn_conv.resize(n_visits_cfg);
      entry.host_gdn_rec.resize(n_visits_cfg);
      entry.host_k.resize(n_visits_cfg);
      entry.host_v.resize(n_visits_cfg);
      entry.host_idx_k.resize(n_visits_cfg);
    }
    std::size_t total_b = 0;
    ScopedCudaDevice dev_guard(impl_->stages[0]->device_id);
    for (int il = 0; il < cfg_ref.num_hidden_layers; ++il) {
      const auto b = st.ple_conv_states[static_cast<std::size_t>(il)].bytes;
      if (b == 0) continue;
      auto& sctx = *impl_->stages[static_cast<std::size_t>(impl_->layer_stage[static_cast<std::size_t>(il)])];
      CUDA_CHECK(cudaSetDevice(sctx.device_id));
      if (on_device) {
        entry.dev_ple_conv[static_cast<std::size_t>(il)] = DevBuf(b);
        CUDA_CHECK(cudaMemcpyAsync(entry.dev_ple_conv[static_cast<std::size_t>(il)].p,
                                   st.ple_conv_states[static_cast<std::size_t>(il)].p, b, cudaMemcpyDeviceToDevice,
                                   sctx.stream));
      } else {
        entry.host_ple_conv[static_cast<std::size_t>(il)].resize(b);
        CUDA_CHECK(cudaMemcpyAsync(entry.host_ple_conv[static_cast<std::size_t>(il)].data(),
                                   st.ple_conv_states[static_cast<std::size_t>(il)].p, b, cudaMemcpyDeviceToHost,
                                   sctx.stream));
      }
      total_b += b;
    }
    for (const auto& vs : impl_->visit_schedule) {
      const std::size_t sv = static_cast<std::size_t>(vs.visit);
      auto& sctx = *impl_->stages[static_cast<std::size_t>(impl_->layer_stage[static_cast<std::size_t>(vs.layer)])];
      CUDA_CHECK(cudaSetDevice(sctx.device_id));
      auto copy_slice = [&](const DevBuf& src_buf, std::size_t nb, DevBuf& dev_dst,
                            std::vector<std::uint8_t>& host_dst) {
        if (nb == 0 || src_buf.p == nullptr) return;
        if (on_device) {
          dev_dst = DevBuf(nb);
          CUDA_CHECK(cudaMemcpyAsync(dev_dst.p, src_buf.p, nb, cudaMemcpyDeviceToDevice, sctx.stream));
        } else {
          host_dst.resize(nb);
          CUDA_CHECK(cudaMemcpyAsync(host_dst.data(), src_buf.p, nb, cudaMemcpyDeviceToHost, sctx.stream));
        }
        total_b += nb;
      };
      if (cfg_ref.is_linear(vs.layer)) {
        copy_slice(st.gdn_conv_states[sv], st.gdn_conv_states[sv].bytes, entry.dev_gdn_conv[sv],
                   entry.host_gdn_conv[sv]);
        copy_slice(st.gdn_recurrent_states[sv], st.gdn_recurrent_states[sv].bytes, entry.dev_gdn_rec[sv],
                   entry.host_gdn_rec[sv]);
      } else {
        const std::size_t kv_nb = tip * kv_row_bytes;
        copy_slice(st.k_caches[sv], kv_nb, entry.dev_k[sv], entry.host_k[sv]);
        copy_slice(st.v_caches[sv], kv_nb, entry.dev_v[sv], entry.host_v[sv]);
        if (cfg_ref.has_qsa(vs.layer)) {
          copy_slice(st.idx_k_caches[sv], tip * idx_row_bytes, entry.dev_idx_k[sv], entry.host_idx_k[sv]);
        }
      }
    }
    impl_->sync_all_stages();
    entry.byte_size = total_b;
    return entry;
  };

  // Pick LRU eviction victim while protecting `protected_entry` and preferring non-root entries over root prefixes.
  auto pick_evict_victim = [&](std::list<Impl::ParkedSessionData>& lru,
                               const Impl::ParkedSessionData* protected_entry) {
    auto fallback = lru.end();
    for (auto rit = lru.rbegin(); rit != lru.rend(); ++rit) {
      auto fwd = std::prev(rit.base());
      if (&(*fwd) == protected_entry) continue;
      if (!fwd->is_root_prefix) return fwd;
      if (fallback == lru.end()) fallback = fwd;
    }
    return fallback;
  };

  auto insert_into_host_park = [&](Impl::ParkedSessionData&& entry, const Impl::ParkedSessionData* protected_entry) {
    if (impl_->park_host_budget == 0 || entry.byte_size > impl_->park_host_budget) return;
    entry.on_device = false;
    while (!impl_->host_park_lru.empty() &&
           impl_->cache_stats.host_used_bytes + entry.byte_size > impl_->park_host_budget) {
      auto vic_it = pick_evict_victim(impl_->host_park_lru, protected_entry);
      if (vic_it == impl_->host_park_lru.end()) return;
      impl_->cache_stats.host_used_bytes -= vic_it->byte_size;
      impl_->host_park_lru.erase(vic_it);
      ++impl_->cache_stats.host_evictions;
    }
    if (impl_->cache_stats.host_used_bytes + entry.byte_size > impl_->park_host_budget) return;
    impl_->cache_stats.host_used_bytes += entry.byte_size;
    impl_->cache_stats.host_peak_bytes =
        std::max(impl_->cache_stats.host_peak_bytes, impl_->cache_stats.host_used_bytes);
    impl_->cache_stats.d2h_park_bytes += entry.byte_size;
    impl_->host_park_lru.push_front(std::move(entry));
    impl_->cache_stats.host_entries = impl_->host_park_lru.size();
  };

  auto has_vram_headroom = [&](const std::vector<std::size_t>& stage_need) -> bool {
    std::unordered_map<int, std::size_t> dev_need;
    for (std::size_t si = 0; si < impl_->stages.size() && si < stage_need.size(); ++si) {
      if (stage_need[si] > 0) {
        dev_need[impl_->stages[si]->device_id] += stage_need[si];
      }
    }
    ScopedCudaDevice dev_guard(impl_->stages[0]->device_id);
    for (const auto& [dev_id, need_bytes] : dev_need) {
      if (cudaSetDevice(dev_id) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      std::size_t free_v = 0, total_v = 0;
      if (cudaMemGetInfo(&free_v, &total_v) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      const std::size_t safety_margin = (total_v > (4ull << 30)) ? (256ull << 20) : (64ull << 20);
      if (free_v <= safety_margin || (free_v - safety_margin) < need_bytes) {
        return false;
      }
    }
    return true;
  };

  auto park_active_session = [&](bool is_root_prefix, const Impl::ParkedSessionData* protected_entry) {
    // Decide parkability from the active session's own bypass flag (never park a bypass_prefix_cache session,
    // while still preserving an existing cacheable session when a bypassed request arrives).
    if (!impl_->opts.prefix_cache || st.bypass_prefix_cache || st.committed_tokens.empty() || st.thermal_active) return;
    if (impl_->park_vram_budget == 0 && impl_->park_host_budget == 0) return;

    auto same_key = [&](const Impl::ParkedSessionData& e) {
      return e.identity.cache_namespace == st.identity.cache_namespace &&
             e.identity.family_state_fingerprint == st.identity.family_state_fingerprint &&
             e.identity.max_ctx == st.identity.max_ctx && e.identity.kv_format == st.identity.kv_format &&
             e.committed_tokens == st.committed_tokens;
    };
    // In-place metadata merge + MRU promotion when an identical key is already parked (avoids erasing a valid
    // cached entry before budget/headroom checks and eliminates redundant D2D/D2H re-copies).
    for (auto it = impl_->vram_park_lru.begin(); it != impl_->vram_park_lru.end(); ++it) {
      if (same_key(*it)) {
        it->is_root_prefix = it->is_root_prefix || is_root_prefix;
        if (!it->has_last_logits && st.has_last_logits) {
          it->last_logits = st.last_logits;
          it->has_last_logits = true;
        }
        impl_->vram_park_lru.splice(impl_->vram_park_lru.begin(), impl_->vram_park_lru, it);
        return;
      }
    }
    for (auto it = impl_->host_park_lru.begin(); it != impl_->host_park_lru.end(); ++it) {
      if (same_key(*it)) {
        it->is_root_prefix = it->is_root_prefix || is_root_prefix;
        if (!it->has_last_logits && st.has_last_logits) {
          it->last_logits = st.last_logits;
          it->has_last_logits = true;
        }
        impl_->host_park_lru.splice(impl_->host_park_lru.begin(), impl_->host_park_lru, it);
        return;
      }
    }

    const std::size_t tip = st.committed_tokens.size();
    std::vector<std::size_t> stage_est(impl_->stages.size(), 0u);
    std::size_t est_bytes = 0;
    for (int il = 0; il < cfg_ref.num_hidden_layers; ++il) {
      const std::size_t b = st.ple_conv_states[static_cast<std::size_t>(il)].bytes;
      const std::size_t si = static_cast<std::size_t>(impl_->layer_stage[static_cast<std::size_t>(il)]);
      stage_est[si] += b;
      est_bytes += b;
    }
    for (const auto& vs : impl_->visit_schedule) {
      const std::size_t si = static_cast<std::size_t>(impl_->layer_stage[static_cast<std::size_t>(vs.layer)]);
      std::size_t b = 0;
      if (cfg_ref.is_linear(vs.layer)) {
        b = st.gdn_conv_states[static_cast<std::size_t>(vs.visit)].bytes +
            st.gdn_recurrent_states[static_cast<std::size_t>(vs.visit)].bytes;
      } else {
        b = 2 * tip * kv_row_bytes + (cfg_ref.has_qsa(vs.layer) ? tip * idx_row_bytes : 0);
      }
      stage_est[si] += b;
      est_bytes += b;
    }
    if (impl_->park_vram_budget > 0 && est_bytes <= impl_->park_vram_budget) {
      bool can_fit_vram = true;
      while (!impl_->vram_park_lru.empty() &&
             (impl_->cache_stats.vram_used_bytes + est_bytes > impl_->park_vram_budget ||
              !has_vram_headroom(stage_est))) {
        auto vic_it = pick_evict_victim(impl_->vram_park_lru, protected_entry);
        if (vic_it == impl_->vram_park_lru.end()) {
          can_fit_vram = false;
          break;
        }
        auto victim = std::move(*vic_it);
        impl_->vram_park_lru.erase(vic_it);
        impl_->cache_stats.vram_used_bytes -= victim.byte_size;
        impl_->cache_stats.vram_entries = impl_->vram_park_lru.size();
        ++impl_->cache_stats.vram_evictions;
        if (impl_->park_host_budget > 0 && victim.byte_size <= impl_->park_host_budget) {
          Impl::ParkedSessionData h_victim;
          h_victim.identity = std::move(victim.identity);
          h_victim.committed_tokens = std::move(victim.committed_tokens);
          h_victim.ple_token_history = std::move(victim.ple_token_history);
          h_victim.ple_conv_ring_pos = std::move(victim.ple_conv_ring_pos);
          h_victim.last_logits = std::move(victim.last_logits);
          h_victim.has_last_logits = victim.has_last_logits;
          h_victim.is_root_prefix = victim.is_root_prefix;
          h_victim.byte_size = victim.byte_size;
          h_victim.on_device = false;
          h_victim.host_ple_conv.resize(victim.dev_ple_conv.size());
          h_victim.host_gdn_conv.resize(victim.dev_gdn_conv.size());
          h_victim.host_gdn_rec.resize(victim.dev_gdn_rec.size());
          h_victim.host_k.resize(victim.dev_k.size());
          h_victim.host_v.resize(victim.dev_v.size());
          h_victim.host_idx_k.resize(victim.dev_idx_k.size());
          ScopedCudaDevice dg(impl_->stages[0]->device_id);
          for (std::size_t il = 0; il < victim.dev_ple_conv.size(); ++il) {
            if (victim.dev_ple_conv[il].bytes == 0) continue;
            auto& sctx = *impl_->stages[static_cast<std::size_t>(impl_->layer_stage[il])];
            CUDA_CHECK(cudaSetDevice(sctx.device_id));
            h_victim.host_ple_conv[il].resize(victim.dev_ple_conv[il].bytes);
            CUDA_CHECK(cudaMemcpyAsync(h_victim.host_ple_conv[il].data(), victim.dev_ple_conv[il].p,
                                       victim.dev_ple_conv[il].bytes, cudaMemcpyDeviceToHost, sctx.stream));
          }
          for (const auto& vs : impl_->visit_schedule) {
            const std::size_t sv = static_cast<std::size_t>(vs.visit);
            auto& sctx = *impl_->stages[static_cast<std::size_t>(impl_->layer_stage[vs.layer])];
            CUDA_CHECK(cudaSetDevice(sctx.device_id));
            auto dem = [&](const DevBuf& db, std::vector<std::uint8_t>& hb) {
              if (db.bytes == 0 || !db.p) return;
              hb.resize(db.bytes);
              CUDA_CHECK(cudaMemcpyAsync(hb.data(), db.p, db.bytes, cudaMemcpyDeviceToHost, sctx.stream));
            };
            dem(victim.dev_gdn_conv[sv], h_victim.host_gdn_conv[sv]);
            dem(victim.dev_gdn_rec[sv], h_victim.host_gdn_rec[sv]);
            dem(victim.dev_k[sv], h_victim.host_k[sv]);
            dem(victim.dev_v[sv], h_victim.host_v[sv]);
            dem(victim.dev_idx_k[sv], h_victim.host_idx_k[sv]);
          }
          impl_->sync_all_stages();
          ++impl_->cache_stats.host_demotions;
          insert_into_host_park(std::move(h_victim), protected_entry);
        }
      }
      if (can_fit_vram && impl_->cache_stats.vram_used_bytes + est_bytes <= impl_->park_vram_budget &&
          has_vram_headroom(stage_est)) {
        auto entry = capture_session_to_park(/*on_device=*/true, is_root_prefix);
        impl_->cache_stats.vram_used_bytes += entry.byte_size;
        impl_->cache_stats.vram_peak_bytes =
            std::max(impl_->cache_stats.vram_peak_bytes, impl_->cache_stats.vram_used_bytes);
        impl_->cache_stats.d2d_park_bytes += entry.byte_size;
        impl_->vram_park_lru.push_front(std::move(entry));
        impl_->cache_stats.vram_entries = impl_->vram_park_lru.size();
        return;
      }
    }
    if (impl_->park_host_budget > 0 && est_bytes <= impl_->park_host_budget) {
      auto entry = capture_session_to_park(/*on_device=*/false, is_root_prefix);
      insert_into_host_park(std::move(entry), protected_entry);
    }
  };

  auto restore_session_from_park = [&](const Impl::ParkedSessionData& entry) {
    sess.reset();
    st.identity = entry.identity;
    st.committed_tokens = entry.committed_tokens;
    st.ple_token_history = entry.ple_token_history;
    st.ple_conv_ring_pos = entry.ple_conv_ring_pos;
    if (st.ple_conv_ring_pos.size() != static_cast<std::size_t>(cfg_ref.num_hidden_layers)) {
      st.ple_conv_ring_pos.assign(static_cast<std::size_t>(cfg_ref.num_hidden_layers), 0);
    }
    std::fill(st.idx_k_pooled_valid_blocks.begin(), st.idx_k_pooled_valid_blocks.end(), 0);
    st.last_logits = entry.last_logits;
    st.has_last_logits = entry.has_last_logits;
    ScopedCudaDevice dev_guard(impl_->stages[0]->device_id);
    const cudaMemcpyKind kind = entry.on_device ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
    for (int il = 0; il < cfg_ref.num_hidden_layers; ++il) {
      const std::size_t ilu = static_cast<std::size_t>(il);
      auto& sctx = *impl_->stages[static_cast<std::size_t>(impl_->layer_stage[ilu])];
      CUDA_CHECK(cudaSetDevice(sctx.device_id));
      if (entry.on_device) {
        if (ilu < entry.dev_ple_conv.size() && entry.dev_ple_conv[ilu].bytes > 0 && entry.dev_ple_conv[ilu].p) {
          CUDA_CHECK(cudaMemcpyAsync(st.ple_conv_states[ilu].p, entry.dev_ple_conv[ilu].p,
                                     entry.dev_ple_conv[ilu].bytes, kind, sctx.stream));
        }
      } else if (ilu < entry.host_ple_conv.size() && !entry.host_ple_conv[ilu].empty()) {
        CUDA_CHECK(cudaMemcpyAsync(st.ple_conv_states[ilu].p, entry.host_ple_conv[ilu].data(),
                                   entry.host_ple_conv[ilu].size(), kind, sctx.stream));
      }
    }
    for (const auto& vs : impl_->visit_schedule) {
      const std::size_t sv = static_cast<std::size_t>(vs.visit);
      auto& sctx = *impl_->stages[static_cast<std::size_t>(impl_->layer_stage[static_cast<std::size_t>(vs.layer)])];
      CUDA_CHECK(cudaSetDevice(sctx.device_id));
      auto rst = [&](DevBuf& dst, const std::vector<DevBuf>& src_d,
                     const std::vector<std::vector<std::uint8_t>>& src_h) {
        if (entry.on_device) {
          if (sv < src_d.size() && src_d[sv].bytes > 0 && src_d[sv].p) {
            CUDA_CHECK(cudaMemcpyAsync(dst.p, src_d[sv].p, src_d[sv].bytes, kind, sctx.stream));
          }
        } else if (sv < src_h.size() && !src_h[sv].empty()) {
          CUDA_CHECK(cudaMemcpyAsync(dst.p, src_h[sv].data(), src_h[sv].size(), kind, sctx.stream));
        }
      };
      rst(st.gdn_conv_states[sv], entry.dev_gdn_conv, entry.host_gdn_conv);
      rst(st.gdn_recurrent_states[sv], entry.dev_gdn_rec, entry.host_gdn_rec);
      rst(st.k_caches[sv], entry.dev_k, entry.host_k);
      rst(st.v_caches[sv], entry.dev_v, entry.host_v);
      rst(st.idx_k_caches[sv], entry.dev_idx_k, entry.host_idx_k);
    }
    impl_->sync_all_stages();
    if (entry.on_device) {
      impl_->cache_stats.d2d_restore_bytes += entry.byte_size;
    } else {
      impl_->cache_stats.h2d_restore_bytes += entry.byte_size;
    }
  };

  auto is_reusable_park = [&](const Impl::ParkedSessionData& e) -> bool {
    const std::size_t tip = e.committed_tokens.size();
    if (tip == 0 || tip > ids.size()) return false;
    if (tip == ids.size() && !e.has_last_logits) return false;
    if (e.identity.cache_namespace != req_id.cache_namespace ||
        e.identity.family_state_fingerprint != req_id.family_state_fingerprint ||
        e.identity.max_ctx != req_id.max_ctx || e.identity.kv_format != req_id.kv_format) {
      return false;
    }
    return std::equal(e.committed_tokens.begin(), e.committed_tokens.end(), ids.begin());
  };

  const bool active_matches =
      req.use_prefix_cache && !st.bypass_prefix_cache && !st.thermal_active &&
      st.identity.cache_namespace == req_id.cache_namespace &&
      st.identity.family_state_fingerprint == req_id.family_state_fingerprint &&
      st.identity.max_ctx == req_id.max_ctx && st.identity.kv_format == req_id.kv_format &&
      !st.committed_tokens.empty() && st.committed_tokens.size() <= ids.size() &&
      (st.committed_tokens.size() < ids.size() || st.has_last_logits) &&
      std::equal(st.committed_tokens.begin(), st.committed_tokens.end(), ids.begin());
  const std::size_t len_active = active_matches ? st.committed_tokens.size() : 0;

  auto best_v = impl_->vram_park_lru.end();
  auto best_h = impl_->host_park_lru.end();
  if (req.use_prefix_cache) {
    for (auto it = impl_->vram_park_lru.begin(); it != impl_->vram_park_lru.end(); ++it) {
      if (is_reusable_park(*it) &&
          (best_v == impl_->vram_park_lru.end() || it->committed_tokens.size() > best_v->committed_tokens.size())) {
        best_v = it;
      }
    }
    for (auto it = impl_->host_park_lru.begin(); it != impl_->host_park_lru.end(); ++it) {
      if (is_reusable_park(*it) &&
          (best_h == impl_->host_park_lru.end() || it->committed_tokens.size() > best_h->committed_tokens.size())) {
        best_h = it;
      }
    }
  }
  const std::size_t len_v = (best_v != impl_->vram_park_lru.end()) ? best_v->committed_tokens.size() : 0;
  const std::size_t len_h = (best_h != impl_->host_park_lru.end()) ? best_h->committed_tokens.size() : 0;
  const std::size_t len_park = std::max(len_v, len_h);

  // RAII guard ensures a bypass_prefix_cache session is ALWAYS reset on exit (even on exception or early cancel)
  // so private KV/GDN/PLE tensors are never left live for subsequent extend or park writes.
  struct BypassResetGuard {
    Qwen4ExpGpuSession* session = nullptr;
    ~BypassResetGuard() {
      if (session != nullptr) {
        session->reset();
      }
    }
  };
  BypassResetGuard bypass_guard;

  std::size_t start = 0;
  if (len_active > 0 && len_active >= len_park) {
    start = len_active;
    stats.reused_tokens = static_cast<int>(start);
    stats.reuse = Reuse::Extend;
    stats.restored_bytes = 0;
    stats.restore_seconds = 0.0;
  } else if (len_park > 0) {
    // Non-destructive parked restore: promote matched entry to MRU front and protect it while parking active session.
    const auto tr0 = std::chrono::steady_clock::now();
    const bool take_v = (len_v >= len_h);
    const Impl::ParkedSessionData* matched = nullptr;
    if (take_v) {
      impl_->vram_park_lru.splice(impl_->vram_park_lru.begin(), impl_->vram_park_lru, best_v);
      matched = &impl_->vram_park_lru.front();
    } else {
      impl_->host_park_lru.splice(impl_->host_park_lru.begin(), impl_->host_park_lru, best_h);
      matched = &impl_->host_park_lru.front();
    }
    park_active_session(/*is_root_prefix=*/false, /*protected_entry=*/matched);
    restore_session_from_park(*matched);
    start = matched->committed_tokens.size();
    stats.reused_tokens = static_cast<int>(start);
    stats.reuse = take_v ? Reuse::Parked : Reuse::HostParked;
    stats.restored_bytes = matched->byte_size;
    stats.restore_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - tr0).count();
  } else {
    park_active_session(/*is_root_prefix=*/false, /*protected_entry=*/nullptr);
    sess.reset();
    st.identity = req_id;
    st.bypass_prefix_cache = !req.use_prefix_cache;
    if (!req.use_prefix_cache) {
      bypass_guard.session = &sess;
    }
  }

  const auto tp0 = std::chrono::steady_clock::now();
  std::vector<float> logits;
  const bool can_park_checkpoints = req.use_prefix_cache && !st.bypass_prefix_cache && !st.thermal_active &&
                                    (impl_->park_vram_budget > 0 || impl_->park_host_budget > 0);
  const int valid_root =
      can_park_checkpoints ? ingine::model::validate_root_prefix_tokens(ids, {}, req.prompt.root_prefix_tokens) : 0;
  const bool is_exact_root = (valid_root > 0 && static_cast<std::size_t>(valid_root) == ids.size());
  if (start == ids.size() && st.has_last_logits) {
    logits = st.last_logits;
    if (can_park_checkpoints && is_exact_root) {
      park_active_session(/*is_root_prefix=*/true, /*protected_entry=*/nullptr);
    }
  } else {
    if (start == ids.size()) {
      sess.reset();
      st.identity = req_id;
      st.bypass_prefix_cache = !req.use_prefix_cache;
      start = 0;
      stats.reused_tokens = 0;
      stats.reuse = Reuse::None;
    }

    // Split prefill at validated interior boundaries so hybrid GDN+PLE+KV checkpoints exist for:
    //   1) root_prefix_tokens (shared system+tools block, protected as is_root_prefix=true)
    //   2) pre_think_prefix_tokens (pre-<think> dual-snapshot boundary for drop_thinking multi-turn reuse)
    std::vector<std::pair<std::size_t, bool>> interior_stops;
    if (can_park_checkpoints) {
      if (valid_root > 0 && static_cast<std::size_t>(valid_root) > start &&
          static_cast<std::size_t>(valid_root) < ids.size()) {
        interior_stops.emplace_back(static_cast<std::size_t>(valid_root), true);
      }
      const int valid_pre_think =
          ingine::model::validate_pre_think_prefix_tokens(ids, {}, req.prompt.pre_think_prefix_tokens);
      if (valid_pre_think > 0 && static_cast<std::size_t>(valid_pre_think) > start &&
          static_cast<std::size_t>(valid_pre_think) < ids.size()) {
        if (interior_stops.empty() || interior_stops.front().first != static_cast<std::size_t>(valid_pre_think)) {
          interior_stops.emplace_back(static_cast<std::size_t>(valid_pre_think), false);
        }
      }
      std::sort(interior_stops.begin(), interior_stops.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
    }

    std::size_t cursor = start;
    for (const auto& [stop_pos, is_root] : interior_stops) {
      if (stop_pos <= cursor) continue;
      forward_chunk_gpu(sess, ids.subspan(cursor, stop_pos - cursor), /*compute_last_logits=*/false, nullptr);
      park_active_session(is_root, /*protected_entry=*/nullptr);
      cursor = stop_pos;
    }

    const bool need_logits = (max_new_tokens > 0) || sampling.capture_first_logits;
    forward_chunk_gpu(sess, ids.subspan(cursor), need_logits, need_logits ? &logits : nullptr);
    if (max_new_tokens <= 0) {
      impl_->sync_all_stages();
    }
    // Park end-of-prefill checkpoint before decode mutates committed_tokens, or when a max_new_tokens == 0
    // warm-start prefills an exact root prefix (root_prefix_tokens == ids.size()).
    if (can_park_checkpoints && (max_new_tokens > 0 || is_exact_root)) {
      park_active_session(/*is_root_prefix=*/is_exact_root, /*protected_entry=*/nullptr);
    }
  }
  if (sampling.capture_first_logits) {
    stats.first_step_logits = logits;
  }
  stats.prefill_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
  if (on_prefill) on_prefill(stats);

  if (max_new_tokens <= 0) return stats;

  std::mt19937_64 rng(sampling.seed.value_or(0x9e3779b97f4a7c15ull));
  ingine::model::StopChannelTracker stop_tracker(sampling.stop_channel);
  stop_tracker.prime(ids);
  const auto td0 = std::chrono::steady_clock::now();
  const int limit = sampling.forced.empty() ? max_new_tokens : std::min(max_new_tokens, int(sampling.forced.size()));

  ingine::model::NgramDraftConfig nd_cfg = impl_->opts.ngram_draft;
  if (sampling.ngram_draft_policy.has_value()) {
    nd_cfg.policy = *sampling.ngram_draft_policy;
  }
  const bool use_ngram_draft = nd_cfg.enabled() && !sampling.logit_masker && !st.thermal_active &&
                               impl_->opts.prefill_chunk >= (1 + ingine::model::kNgramDraftMaxGamma);
  ingine::model::SuffixNgramDrafter drafter(use_ngram_draft ? nd_cfg : ingine::model::NgramDraftConfig{});
  if (use_ngram_draft) {
    drafter.prime(ids);
    sess.save_recurrent_snapshot();
  }

  auto save_verify_snap = [&]() {
    auto& vsnap = st.verify_snap;
    const auto& cfg_r = config();
    vsnap.valid = true;
    vsnap.token_count = st.committed_tokens.size();
    vsnap.ple_token_history = st.ple_token_history;
    vsnap.ple_conv_ring_pos = st.ple_conv_ring_pos;
    vsnap.idx_k_pooled_valid_blocks = st.idx_k_pooled_valid_blocks;
    vsnap.ple_conv.resize(static_cast<std::size_t>(cfg_r.num_hidden_layers));
    const std::size_t nv = impl_->visit_schedule.size();
    vsnap.gdn_conv.resize(nv);
    vsnap.gdn_rec.resize(nv);
    ScopedCudaDevice dg(impl_->stages[0]->device_id);
    for (int il = 0; il < cfg_r.num_hidden_layers; ++il) {
      const std::size_t ilu = static_cast<std::size_t>(il);
      const std::size_t nb = st.ple_conv_states[ilu].bytes;
      if (nb == 0 || !st.ple_conv_states[ilu].p) continue;
      auto& sctx_l = *impl_->stages[static_cast<std::size_t>(impl_->layer_stage[ilu])];
      CUDA_CHECK(cudaSetDevice(sctx_l.device_id));
      if (vsnap.ple_conv[ilu].bytes != nb) vsnap.ple_conv[ilu] = DevBuf(nb);
      CUDA_CHECK(cudaMemcpyAsync(vsnap.ple_conv[ilu].p, st.ple_conv_states[ilu].p, nb, cudaMemcpyDeviceToDevice,
                                 sctx_l.stream));
    }
    for (const auto& vs : impl_->visit_schedule) {
      if (!cfg_r.is_linear(vs.layer)) continue;
      const std::size_t sv = static_cast<std::size_t>(vs.visit);
      auto& sctx_l =
          *impl_->stages[static_cast<std::size_t>(impl_->layer_stage[static_cast<std::size_t>(vs.layer)])];
      CUDA_CHECK(cudaSetDevice(sctx_l.device_id));
      auto copy_d2d = [&](const DevBuf& src, DevBuf& dst) {
        if (src.bytes == 0 || !src.p) return;
        if (dst.bytes != src.bytes) dst = DevBuf(src.bytes);
        CUDA_CHECK(cudaMemcpyAsync(dst.p, src.p, src.bytes, cudaMemcpyDeviceToDevice, sctx_l.stream));
      };
      copy_d2d(st.gdn_conv_states[sv], vsnap.gdn_conv[sv]);
      copy_d2d(st.gdn_recurrent_states[sv], vsnap.gdn_rec[sv]);
    }
    impl_->sync_all_stages();
  };

  std::array<std::int32_t, ingine::model::kNgramDraftMaxGamma> draft_buf{};
  std::vector<std::int32_t> verify_in;
  std::vector<float> verify_logits;

  int step = 0;
  bool have_anchor = false;
  std::int32_t anchor_tok = 0;

  while (step < limit) {
    if (!have_anchor) {
      const std::int32_t forced_t =
          sampling.forced.empty() ? -1 : sampling.forced[static_cast<std::size_t>(step)];
      anchor_tok = sample_logits_cpu(logits, sampling, rng, forced_t);
      if (sampling.logit_masker) sampling.logit_masker->advance(anchor_tok);
      ++step;
      stats.generated_tokens = step;
      const std::int32_t emit[1] = {anchor_tok};
      const bool keep_going = on_tokens(std::span<const std::int32_t>(emit, 1));
      const bool is_stop = stop_tracker.should_stop(anchor_tok, stop_ids);
      if (!keep_going || is_stop || step >= limit) break;
      if (use_ngram_draft) drafter.append(anchor_tok);
      have_anchor = true;
    }

    const int remaining = limit - step;
    const int ctx_room = impl_->opts.max_ctx - static_cast<int>(st.committed_tokens.size());
    int k = 0;
    if (use_ngram_draft && remaining >= 2 && ctx_room >= 2) {
      const int max_k = std::min({remaining - 1, ctx_room - 1, ingine::model::kNgramDraftMaxGamma});
      k = drafter.propose(max_k, draft_buf, /*active_concurrency=*/1);
    }

    if (k <= 0) {
      // Zero-throwaway miss bypass: standard 1-token decode with zero snapshots or rollbacks.
      logits = forward_token_logits_gpu(sess, anchor_tok, /*compute_logits=*/true);
      have_anchor = false;
      continue;
    }

    // Lossless W = 1 + k zero-copy KV verification with compact recurrent snapshot rollback.
    const std::size_t pos_before = st.committed_tokens.size();
    save_verify_snap();
    verify_in.resize(static_cast<std::size_t>(1 + k));
    verify_in[0] = anchor_tok;
    for (int j = 0; j < k; ++j) verify_in[static_cast<std::size_t>(1 + j)] = draft_buf[static_cast<std::size_t>(j)];
    forward_chunk_step_impl(sess, verify_in, static_cast<int>(pos_before), -1, /*update_committed_tokens=*/true,
                            /*compute_last_logits=*/false, nullptr, nullptr, nullptr, 0, false, nullptr, -1, nullptr,
                            &verify_logits);

    ingine::model::NgramVerifySampling vsamp;
    vsamp.temperature = sampling.temperature;
    vsamp.top_p = sampling.top_p;
    vsamp.top_k = sampling.top_k;
    vsamp.banned_tokens = sampling.banned_tokens;
    vsamp.want_logprobs = sampling.logprobs && static_cast<bool>(sampling.on_logprob);
    vsamp.top_logprobs = sampling.top_logprobs;
    if (!sampling.forced.empty() && static_cast<std::size_t>(step) < sampling.forced.size()) {
      vsamp.forced_remaining = sampling.forced.subspan(static_cast<std::size_t>(step));
    }

    const ingine::model::NgramVerifyResult vres = ingine::model::verify_ngram_drafts(
        std::span<const std::int32_t>(draft_buf.data(), static_cast<std::size_t>(k)), verify_logits,
        config().vocab_size, vsamp, rng);

    drafter.record_verification(k, vres.accepted);
    stats.spec_rounds += 1;
    stats.spec_accepted += vres.accepted;

    std::array<std::int32_t, ingine::model::kNgramDraftMaxGamma + 1> emit_buf{};
    int take = 0;
    bool stopped = false;
    for (int j = 0; j < vres.count && step < limit; ++j) {
      const std::int32_t tok = vres.emitted[static_cast<std::size_t>(j)];
      if (vsamp.want_logprobs) sampling.on_logprob(vres.logprobs[static_cast<std::size_t>(j)]);
      emit_buf[static_cast<std::size_t>(take++)] = tok;
      ++step;
      if (stop_tracker.should_stop(tok, stop_ids)) {
        stopped = true;
        break;
      }
    }
    stats.generated_tokens = step;
    const bool keep_going =
        (take > 0) ? on_tokens(std::span<const std::int32_t>(emit_buf.data(), static_cast<std::size_t>(take))) : true;
    if (!keep_going || stopped || step >= limit) {
      if (!vres.all_accepted || take < vres.count) {
        sess.truncate(pos_before);
      }
      break;
    }

    for (int j = 0; j < take; ++j) drafter.append(emit_buf[static_cast<std::size_t>(j)]);

    if (vres.all_accepted) {
      // Zero rollback: state already sits at pos_before + k + 1 after [anchor, d_1..d_k]; bonus is next anchor.
      anchor_tok = emit_buf[static_cast<std::size_t>(take - 1)];
      have_anchor = true;
    } else {
      // Partial accept: zero-copy KV restore to pos_before, then commit [anchor, d_1..d_a, correction] in one chunk.
      sess.truncate(pos_before);
      verify_in.resize(static_cast<std::size_t>(1 + vres.accepted + 1));
      verify_in[0] = anchor_tok;
      for (int j = 0; j < vres.accepted; ++j) {
        verify_in[static_cast<std::size_t>(1 + j)] = draft_buf[static_cast<std::size_t>(j)];
      }
      verify_in[static_cast<std::size_t>(1 + vres.accepted)] = emit_buf[static_cast<std::size_t>(take - 1)];
      forward_chunk_gpu(sess, verify_in, /*compute_last_logits=*/true, &logits);
      have_anchor = false;
    }
  }
  if (use_ngram_draft) {
    stats.ngram_draft = drafter.telemetry();
  }
  stats.decode_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
  return stats;
}

void Qwen4ExpGpuBackend::evaluate_teacher_forced(std::span<const std::int32_t> token_ids,
                                                 std::span<const int> capture_positions, bool use_prefix_cache,
                                                 const LogitCallback& on_logits,
                                                 std::span<const std::uint8_t> /*token_mask*/) {
  BackendRequest req;
  req.prompt.ids = token_ids;
  req.use_prefix_cache = use_prefix_cache;
  evaluate_teacher_forced(req, capture_positions, on_logits);
}

void Qwen4ExpGpuBackend::evaluate_teacher_forced(const BackendRequest& req, std::span<const int> capture_positions,
                                                 const LogitCallback& on_logits) {
  std::lock_guard lock(impl_->mu);
  auto& sess = *impl_->default_session;
  sess.reset();
  const auto ids = req.prompt.ids;
  std::vector<int> targets;
  targets.reserve(capture_positions.size());
  for (int p : capture_positions) {
    if (p >= 0 && static_cast<std::size_t>(p) < ids.size()) targets.push_back(p);
  }
  std::sort(targets.begin(), targets.end());
  targets.erase(std::unique(targets.begin(), targets.end()), targets.end());

  std::size_t cursor = 0;
  std::vector<float> logits;
  for (int target : targets) {
    const std::size_t end_pos = static_cast<std::size_t>(target) + 1;
    forward_chunk_gpu(sess, ids.subspan(cursor, end_pos - cursor), /*compute_last_logits=*/true, &logits);
    cursor = end_pos;
    if (on_logits) {
      on_logits(LogitStep{target, logits});
    }
  }
  if (cursor < ids.size()) {
    forward_chunk_gpu(sess, ids.subspan(cursor), /*compute_last_logits=*/false, nullptr);
  }
  impl_->sync_all_stages();
}

ingine::QsaWidenAuditTrace Qwen4ExpGpuBackend::generate_with_qsa_widen(
    const ingine::model::Prompt& prompt, int max_new_tokens, const Sampling& sampling,
    std::span<const std::int32_t> stop_ids, bool is_verifiable,
    const std::function<std::string(std::span<const std::int32_t>)>& detokenize_fn,
    const std::function<ingine::QsaVerifyOutcome(const std::string&)>& verifier_fn,
    const ingine::QsaWidenSchedule* schedule_override, std::vector<std::int32_t>* out_generated_tokens,
    ingine::model::GenerateStats* out_stats) {
  if (!prompt.images.empty()) {
    throw std::invalid_argument("Qwen4ExpGpuBackend::generate_with_qsa_widen does not take images");
  }
  return generate_with_qsa_widen(prompt.ids, max_new_tokens, sampling, stop_ids, is_verifiable, detokenize_fn,
                                 verifier_fn, schedule_override, nullptr, out_generated_tokens, out_stats);
}

ingine::QsaWidenAuditTrace Qwen4ExpGpuBackend::generate_with_qsa_widen(
    std::span<const std::int32_t> prompt_ids, int max_new_tokens, const Sampling& sampling,
    std::span<const std::int32_t> stop_ids, bool is_verifiable,
    const std::function<std::string(std::span<const std::int32_t>)>& detokenize_fn,
    const std::function<ingine::QsaVerifyOutcome(const std::string&)>& verifier_fn,
    const ingine::QsaWidenSchedule* schedule_override, Qwen4ExpGpuSession* session,
    std::vector<std::int32_t>* out_generated_tokens, ingine::model::GenerateStats* out_stats) {
  std::lock_guard lock(impl_->mu);
  if (prompt_ids.empty() || max_new_tokens <= 0) {
    throw std::invalid_argument("Qwen4ExpGpuBackend::generate_with_qsa_widen requires non-empty prompt and max_new_tokens > 0");
  }
  if (static_cast<int>(prompt_ids.size()) >= impl_->opts.max_ctx) {
    throw std::invalid_argument("Qwen4ExpGpuBackend::generate_with_qsa_widen prompt exceeds max_ctx");
  }
  if (!detokenize_fn) {
    throw std::invalid_argument("Qwen4ExpGpuBackend::generate_with_qsa_widen requires detokenize_fn");
  }
  const int eff_max_new = std::min(max_new_tokens, impl_->opts.max_ctx - static_cast<int>(prompt_ids.size()));

  Qwen4ExpGpuSession& sess = (session != nullptr) ? *session : *impl_->default_session;
  auto& st = *sess.state_;
  const auto& cfg_ref = config();

  ingine::QsaWidenSchedule eff_sched;
  if (schedule_override != nullptr && !schedule_override->empty()) {
    eff_sched = *schedule_override;
  } else if (!impl_->qsa_widen_schedule.empty()) {
    eff_sched = impl_->qsa_widen_schedule;
  } else {
    eff_sched = ingine::QsaWidenSchedule::parse(ingine::kQsaDefaultWidenLadder);
  }

  const auto prev_override = impl_->qsa_top_k_override;
  struct OverrideGuard {
    std::optional<int>& slot;
    std::optional<int> saved;
    ingine::QsaDecodeStats& stats;
    std::mutex& stats_mu;
    int saved_top_k;
    ~OverrideGuard() {
      slot = saved;
      std::lock_guard<std::mutex> lk(stats_mu);
      if (stats.enabled) stats.top_k_tokens = saved_top_k;
    }
  } guard{impl_->qsa_top_k_override, prev_override, impl_->qsa_stats, impl_->qsa_stats_mu, impl_->effective_qsa_top_k()};

  const auto t_prefill_0 = std::chrono::steady_clock::now();
  const std::size_t S = prompt_ids.size();
  const std::size_t prefix_len = (S > 1) ? (S - 1) : 0;
  sess.reset();

  // Prefill prompt[0..S-2] once. When verifiable multi-rung escalation is active, prefill the shared
  // prefix at dense so every decode rung (128 -> 512 -> 2048 -> dense) operates over an exact KV prefix.
  if (prefix_len > 0) {
    impl_->qsa_top_k_override = (is_verifiable && eff_sched.size() > 1) ? ingine::kQsaBudgetDense
                                                                         : eff_sched.initial_budget();
    forward_chunk_gpu(sess, prompt_ids.subspan(0, prefix_len), /*compute_last_logits=*/false, nullptr);
  }
  const double prefill_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t_prefill_0).count();

  // Zero-copy KV prefix snapshot: decode attempts write strictly to positions >= prefix_len and never
  // mutate prefix slots in k_caches, v_caches, idx_k_caches, or complete prefix blocks in idx_k_pooled_caches.
  // Snapshot ONLY compact context-independent recurrent/conv states (ple_conv, gdn_conv, gdn_rec) and
  // restore committed_tokens + idx_k_pooled_valid_blocks in place (0 B KV duplication at any context length).
  struct PrefixSnap {
    bool valid = false;
    std::vector<std::int32_t> committed_tokens;
    std::vector<std::int32_t> ple_token_history;
    std::vector<std::int64_t> ple_conv_ring_pos;
    std::vector<int> idx_k_pooled_valid_blocks;
    std::vector<DevBuf> ple_conv;
    std::vector<DevBuf> gdn_conv;
    std::vector<DevBuf> gdn_rec;
  } snap;

  std::uint64_t snap_dev_bytes = 0;
  if (is_verifiable && eff_sched.size() > 1 && prefix_len > 0) {
    snap.valid = true;
    snap.committed_tokens = st.committed_tokens;
    snap.ple_token_history = st.ple_token_history;
    snap.ple_conv_ring_pos = st.ple_conv_ring_pos;
    snap.idx_k_pooled_valid_blocks = st.idx_k_pooled_valid_blocks;
    snap.ple_conv.resize(static_cast<std::size_t>(cfg_ref.num_hidden_layers));
    const std::size_t nv = impl_->visit_schedule.size();
    snap.gdn_conv.resize(nv);
    snap.gdn_rec.resize(nv);

    ScopedCudaDevice dg(impl_->stages[0]->device_id);
    for (int il = 0; il < cfg_ref.num_hidden_layers; ++il) {
      const std::size_t ilu = static_cast<std::size_t>(il);
      const std::size_t nb = st.ple_conv_states[ilu].bytes;
      if (nb == 0 || !st.ple_conv_states[ilu].p) continue;
      auto& sctx = *impl_->stages[static_cast<std::size_t>(impl_->layer_stage[ilu])];
      CUDA_CHECK(cudaSetDevice(sctx.device_id));
      snap.ple_conv[ilu] = DevBuf(nb);
      snap_dev_bytes += static_cast<std::uint64_t>(nb);
      CUDA_CHECK(cudaMemcpyAsync(snap.ple_conv[ilu].p, st.ple_conv_states[ilu].p, nb, cudaMemcpyDeviceToDevice,
                                 sctx.stream));
    }
    for (const auto& vs : impl_->visit_schedule) {
      if (!cfg_ref.is_linear(vs.layer)) continue;
      const std::size_t sv = static_cast<std::size_t>(vs.visit);
      auto& sctx = *impl_->stages[static_cast<std::size_t>(impl_->layer_stage[static_cast<std::size_t>(vs.layer)])];
      CUDA_CHECK(cudaSetDevice(sctx.device_id));
      auto copy_d2d = [&](const DevBuf& src, std::size_t nb, DevBuf& dst) {
        if (nb == 0 || !src.p) return;
        dst = DevBuf(nb);
        snap_dev_bytes += static_cast<std::uint64_t>(nb);
        CUDA_CHECK(cudaMemcpyAsync(dst.p, src.p, nb, cudaMemcpyDeviceToDevice, sctx.stream));
      };
      copy_d2d(st.gdn_conv_states[sv], st.gdn_conv_states[sv].bytes, snap.gdn_conv[sv]);
      copy_d2d(st.gdn_recurrent_states[sv], st.gdn_recurrent_states[sv].bytes, snap.gdn_rec[sv]);
    }
    impl_->sync_all_stages();
  }
  impl_->last_widen_snapshot_device_bytes = snap_dev_bytes;

  auto restore_snap = [&]() {
    if (!snap.valid) {
      sess.reset();
      return;
    }
    // Truncate KV/QSA logical cursors in place (prefix [0..prefix_len) remains intact in GPU memory).
    st.committed_tokens = snap.committed_tokens;
    st.ple_token_history = snap.ple_token_history;
    st.ple_conv_ring_pos = snap.ple_conv_ring_pos;
    st.idx_k_pooled_valid_blocks = snap.idx_k_pooled_valid_blocks;
    st.has_last_logits = false;
    st.last_logits.clear();

    ScopedCudaDevice dg(impl_->stages[0]->device_id);
    for (int il = 0; il < cfg_ref.num_hidden_layers; ++il) {
      const std::size_t ilu = static_cast<std::size_t>(il);
      if (snap.ple_conv[ilu].bytes == 0 || !snap.ple_conv[ilu].p) continue;
      auto& sctx = *impl_->stages[static_cast<std::size_t>(impl_->layer_stage[ilu])];
      CUDA_CHECK(cudaSetDevice(sctx.device_id));
      CUDA_CHECK(cudaMemcpyAsync(st.ple_conv_states[ilu].p, snap.ple_conv[ilu].p, snap.ple_conv[ilu].bytes,
                                 cudaMemcpyDeviceToDevice, sctx.stream));
    }
    for (const auto& vs : impl_->visit_schedule) {
      if (!cfg_ref.is_linear(vs.layer)) continue;
      const std::size_t sv = static_cast<std::size_t>(vs.visit);
      auto& sctx = *impl_->stages[static_cast<std::size_t>(impl_->layer_stage[static_cast<std::size_t>(vs.layer)])];
      CUDA_CHECK(cudaSetDevice(sctx.device_id));
      auto rst = [&](DevBuf& dst, const DevBuf& src) {
        if (src.bytes == 0 || !src.p) return;
        CUDA_CHECK(cudaMemcpyAsync(dst.p, src.p, src.bytes, cudaMemcpyDeviceToDevice, sctx.stream));
      };
      rst(st.gdn_conv_states[sv], snap.gdn_conv[sv]);
      rst(st.gdn_recurrent_states[sv], snap.gdn_rec[sv]);
    }
    impl_->sync_all_stages();
  };

  const auto t_decode_0 = std::chrono::steady_clock::now();
  std::size_t attempt_no = 0;
  std::vector<std::int32_t> last_attempt_tokens;
  auto run_attempt = [&](int budget_tokens) -> ingine::QsaWidenAttemptResult {
    if (attempt_no > 0) restore_snap();
    ++attempt_no;

    impl_->qsa_top_k_override = budget_tokens;
    std::uint64_t att_before = 0;
    std::uint64_t den_before = 0;
    {
      std::lock_guard<std::mutex> lk(impl_->qsa_stats_mu);
      att_before = impl_->qsa_stats.attended_kv_tokens;
      den_before = impl_->qsa_stats.dense_kv_tokens;
    }

    std::mt19937_64 rng(sampling.seed.value_or(0x9e3779b97f4a7c15ull));
    std::vector<float> logits = forward_token_logits_gpu(sess, prompt_ids.back(), /*compute_logits=*/true);

    std::vector<std::int32_t> generated;
    const int limit = sampling.forced.empty() ? eff_max_new : std::min(eff_max_new, int(sampling.forced.size()));
    generated.reserve(static_cast<std::size_t>(limit));
    ingine::model::StopChannelTracker stop_tracker(sampling.stop_channel);
    stop_tracker.prime(prompt_ids);
    for (int i = 0; i < limit; ++i) {
      const std::int32_t forced_t =
          sampling.forced.empty() ? -1 : sampling.forced[static_cast<std::size_t>(i)];
      const std::int32_t emit = sample_logits_cpu(logits, sampling, rng, forced_t);
      if (sampling.logit_masker) sampling.logit_masker->advance(emit);
      generated.push_back(emit);
      const bool stopped = stop_tracker.should_stop(emit, stop_ids);
      if (i + 1 == limit || stopped) break;
      logits = forward_token_logits_gpu(sess, emit, /*compute_logits=*/true);
    }

    last_attempt_tokens = generated;
    ingine::QsaWidenAttemptResult out;
    out.output_text = detokenize_fn(generated);
    {
      std::lock_guard<std::mutex> lk(impl_->qsa_stats_mu);
      out.attended_kv_tokens = impl_->qsa_stats.attended_kv_tokens - att_before;
      out.dense_kv_tokens = impl_->qsa_stats.dense_kv_tokens - den_before;
    }
    return out;
  };

  ingine::QsaWidenAuditTrace trace = ingine::run_qsa_widen_on_fail(eff_sched, is_verifiable, run_attempt, verifier_fn);
  const double decode_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t_decode_0).count();
  const int final_gen_tokens = static_cast<int>(last_attempt_tokens.size());
  if (out_generated_tokens != nullptr) {
    *out_generated_tokens = std::move(last_attempt_tokens);
  }
  if (out_stats != nullptr) {
    GenerateStats gs{};
    gs.prompt_tokens = static_cast<int>(prompt_ids.size());
    gs.reused_tokens = 0;
    gs.generated_tokens = final_gen_tokens;
    gs.reuse = Reuse::None;
    gs.prefill_seconds = prefill_seconds;
    gs.decode_seconds = decode_seconds;
    *out_stats = std::move(gs);
  }
  {
    std::lock_guard<std::mutex> lk(impl_->qsa_stats_mu);
    if (impl_->qsa_stats.enabled) {
      impl_->qsa_stats.widen_queries += 1;
      impl_->qsa_stats.widen_fires += static_cast<std::uint64_t>(trace.widen_fires);
      if (trace.committed) impl_->qsa_stats.widen_commits += 1;
      for (const auto& e : trace.entries) {
        if (!e.verifier_passed) impl_->qsa_stats.widen_tombstones += 1;
      }
      if (trace.used_dense_fallback) impl_->qsa_stats.widen_dense_fallbacks += 1;
    }
  }
  return trace;
}

void register_qwen4exp_cuda_backend() {
  static std::once_flag once;
  std::call_once(once, []() {
    auto& reg = BackendRegistry::instance();
    if (reg.find(ModelFamily::Qwen4Exp).has_value()) return;
    reg.register_backend(BackendRegistration{
        ModelFamily::Qwen4Exp,
        "qwen4exp-cuda",
        [](const RuntimeOptions& rt) -> std::unique_ptr<ModelBackend> {
          Qwen4ExpGpuLoadOptions opts;
          opts.model_dir = rt.model_dir;
          opts.max_ctx = rt.max_ctx > 0 ? rt.max_ctx : 4096;
          opts.prefix_cache = rt.prefix_cache;
          opts.prefill_chunk = rt.prefill_chunk > 0 ? std::min(rt.prefill_chunk, 512) : 128;
          opts.use_tc_prefill = true;
          opts.kv_bf16 = true;
          opts.kv_q4 = rt.kv_q4;
          opts.disable_p2p = rt.disable_p2p;
          if (rt.loop_passes_explicit) {
            opts.loop_passes = rt.loop_passes;
          }
          if (rt.park_mb > 0) {
            opts.park_vram_bytes = static_cast<std::uint64_t>(rt.park_mb) * 1024ull * 1024ull;
          } else if (rt.park_mb < 0) {
            ScopedCudaDevice park_dev_guard(rt.device_ids.empty() ? 0 : rt.device_ids[0]);
            std::size_t free_v = 0, total_v = 0;
            if (cudaMemGetInfo(&free_v, &total_v) == cudaSuccess && free_v > (4ull << 30)) {
              opts.park_vram_bytes = std::min<std::uint64_t>(256ull << 20, free_v / 8ull);
            } else {
              (void)cudaGetLastError();
            }
          }
          if (rt.park_host_mb > 0) {
            opts.park_host_bytes = static_cast<std::uint64_t>(rt.park_host_mb) * 1024ull * 1024ull;
          }
          if (!rt.device_ids.empty()) {
            opts.device_ids = rt.device_ids;
            opts.device_id = rt.device_ids[0];
          }
          opts.split_layer = rt.split_layer;
          if (!rt.pp_vram_caps_mb.empty()) {
            opts.stage_vram_cap_bytes.reserve(rt.pp_vram_caps_mb.size());
            for (int mb : rt.pp_vram_caps_mb) {
              opts.stage_vram_cap_bytes.push_back(static_cast<std::uint64_t>(mb) * 1024ull * 1024ull);
            }
          }
          if (rt.offload_vram_mb > 0) {
            opts.expert_cache_bytes = static_cast<std::uint64_t>(rt.offload_vram_mb) * 1024ull * 1024ull;
          }
          if (rt.ple_cache_mb > 0) {
            opts.ple_cache_bytes = static_cast<std::uint64_t>(rt.ple_cache_mb) * 1024ull * 1024ull;
          }
          if (!rt.ple_overlay_path.empty()) {
            opts.ple_overlay_path = rt.ple_overlay_path;
          }
          if (rt.qsa_top_k_explicit) {
            opts.qsa_top_k = rt.qsa_top_k;
          }
          if (rt.qsa_sink_explicit) {
            opts.qsa_sink_tokens = rt.qsa_sink_tokens;
          }
          if (rt.qsa_local_explicit) {
            opts.qsa_local_tokens = rt.qsa_local_tokens;
          }
          if (!rt.qsa_widen_schedule.empty()) {
            opts.qsa_widen_schedule = rt.qsa_widen_schedule;
          }
          opts.ngram_draft = rt.ngram_draft;
          return std::make_unique<Qwen4ExpGpuBackend>(opts);
        },
    });
  });
}


Qwen4ExpGpuBackend::ThermalSessionSnapshot Qwen4ExpGpuBackend::snapshot_thermal_session(
    const Qwen4ExpGpuSession& session) const {
  ThermalSessionSnapshot snap;
  const auto& st = *session.state_;
  const auto& c = config();
  const int n_layers = c.num_hidden_layers;
  const int n_visits = c.total_visits();
  const int kv_dim = c.full_kv_out_dim();
  const int idx_dim = c.indexer_key_length;
  const std::size_t kv_elem = impl_->opts.kv_bf16 ? sizeof(__nv_bfloat16) : sizeof(float);

  impl_->sync_all_stages();
  snap.thermal_active = st.thermal_active;
  snap.thermal_logical_len = st.thermal_logical_len;
  snap.thermal_active_len = st.thermal_active_len;
  snap.thermal_slot_logical_pos = st.thermal_slot_logical_pos;
  snap.thermal_slot_rope_pos = st.thermal_slot_rope_pos;
  snap.thermal_slot_token_ids = st.thermal_slot_token_ids;
  snap.ple_token_history = st.ple_token_history;
  snap.ple_conv_ring_pos = st.ple_conv_ring_pos;

  snap.k_active_bytes.resize(static_cast<std::size_t>(n_visits));
  snap.v_active_bytes.resize(static_cast<std::size_t>(n_visits));
  snap.idx_active_bytes.resize(static_cast<std::size_t>(n_visits));
  snap.ple_conv_bytes.resize(static_cast<std::size_t>(n_layers));
  snap.gdn_conv_bytes.resize(static_cast<std::size_t>(n_visits));
  snap.gdn_rec_bytes.resize(static_cast<std::size_t>(n_visits));

  std::uint32_t acc_crc = 0u;
  auto mix_crc = [&](const std::vector<std::uint8_t>& buf) {
    if (buf.empty()) return;
    const std::uint32_t c_part = ingine::thermal_multi::crc32c(buf.data(), buf.size());
    acc_crc = ingine::thermal_multi::crc32c(&c_part, sizeof(c_part)) ^ (acc_crc * 16777619u);
    snap.total_bytes += buf.size();
  };

  for (int il = 0; il < n_layers; ++il) {
    const auto& buf = st.ple_conv_states[static_cast<std::size_t>(il)];
    if (buf.p && buf.bytes > 0) {
      auto& sctx = *impl_->stages[static_cast<std::size_t>(impl_->layer_stage[static_cast<std::size_t>(il)])];
      CUDA_CHECK(cudaSetDevice(sctx.device_id));
      snap.ple_conv_bytes[static_cast<std::size_t>(il)].resize(buf.bytes);
      CUDA_CHECK(cudaMemcpy(snap.ple_conv_bytes[static_cast<std::size_t>(il)].data(), buf.p, buf.bytes,
                            cudaMemcpyDeviceToHost));
      mix_crc(snap.ple_conv_bytes[static_cast<std::size_t>(il)]);
    }
  }
  const std::size_t active_kv_b = static_cast<std::size_t>(std::max(0, st.thermal_active_len)) *
                                  static_cast<std::size_t>(kv_dim) * kv_elem;
  const std::size_t active_idx_b = static_cast<std::size_t>(std::max(0, st.thermal_active_len)) *
                                   static_cast<std::size_t>(idx_dim) * kv_elem;
  for (const auto& vs : impl_->visit_schedule) {
    const int sv = vs.visit;
    auto& sctx = *impl_->stages[static_cast<std::size_t>(impl_->layer_stage[static_cast<std::size_t>(vs.layer)])];
    CUDA_CHECK(cudaSetDevice(sctx.device_id));
    if (st.k_caches[static_cast<std::size_t>(sv)].p && active_kv_b > 0) {
      snap.k_active_bytes[static_cast<std::size_t>(sv)].resize(active_kv_b);
      snap.v_active_bytes[static_cast<std::size_t>(sv)].resize(active_kv_b);
      CUDA_CHECK(cudaMemcpy(snap.k_active_bytes[static_cast<std::size_t>(sv)].data(),
                            st.k_caches[static_cast<std::size_t>(sv)].p, active_kv_b, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(snap.v_active_bytes[static_cast<std::size_t>(sv)].data(),
                            st.v_caches[static_cast<std::size_t>(sv)].p, active_kv_b, cudaMemcpyDeviceToHost));
      mix_crc(snap.k_active_bytes[static_cast<std::size_t>(sv)]);
      mix_crc(snap.v_active_bytes[static_cast<std::size_t>(sv)]);
    }
    if (st.idx_k_caches[static_cast<std::size_t>(sv)].p && active_idx_b > 0) {
      snap.idx_active_bytes[static_cast<std::size_t>(sv)].resize(active_idx_b);
      CUDA_CHECK(cudaMemcpy(snap.idx_active_bytes[static_cast<std::size_t>(sv)].data(),
                            st.idx_k_caches[static_cast<std::size_t>(sv)].p, active_idx_b, cudaMemcpyDeviceToHost));
      mix_crc(snap.idx_active_bytes[static_cast<std::size_t>(sv)]);
    }
    if (st.gdn_conv_states[static_cast<std::size_t>(sv)].p && st.gdn_conv_states[static_cast<std::size_t>(sv)].bytes > 0) {
      const std::size_t b = st.gdn_conv_states[static_cast<std::size_t>(sv)].bytes;
      snap.gdn_conv_bytes[static_cast<std::size_t>(sv)].resize(b);
      CUDA_CHECK(cudaMemcpy(snap.gdn_conv_bytes[static_cast<std::size_t>(sv)].data(),
                            st.gdn_conv_states[static_cast<std::size_t>(sv)].p, b, cudaMemcpyDeviceToHost));
      mix_crc(snap.gdn_conv_bytes[static_cast<std::size_t>(sv)]);
    }
    if (st.gdn_recurrent_states[static_cast<std::size_t>(sv)].p &&
        st.gdn_recurrent_states[static_cast<std::size_t>(sv)].bytes > 0) {
      const std::size_t b = st.gdn_recurrent_states[static_cast<std::size_t>(sv)].bytes;
      snap.gdn_rec_bytes[static_cast<std::size_t>(sv)].resize(b);
      CUDA_CHECK(cudaMemcpy(snap.gdn_rec_bytes[static_cast<std::size_t>(sv)].data(),
                            st.gdn_recurrent_states[static_cast<std::size_t>(sv)].p, b, cudaMemcpyDeviceToHost));
      mix_crc(snap.gdn_rec_bytes[static_cast<std::size_t>(sv)]);
    }
  }
  snap.state_crc32c = acc_crc;
  return snap;
}

void Qwen4ExpGpuBackend::restore_thermal_session(Qwen4ExpGpuSession& session,
                                                 const ThermalSessionSnapshot& snap) const {
  auto& st = *session.state_;
  const auto& c = config();
  const int n_layers = c.num_hidden_layers;
  impl_->sync_all_stages();
  st.thermal_active = snap.thermal_active;
  st.thermal_logical_len = snap.thermal_logical_len;
  st.thermal_active_len = snap.thermal_active_len;
  st.thermal_slot_logical_pos = snap.thermal_slot_logical_pos;
  st.thermal_slot_rope_pos = snap.thermal_slot_rope_pos;
  st.thermal_slot_token_ids = snap.thermal_slot_token_ids;
  st.ple_token_history = snap.ple_token_history;
  st.ple_conv_ring_pos = snap.ple_conv_ring_pos;
  std::fill(st.idx_k_pooled_valid_blocks.begin(), st.idx_k_pooled_valid_blocks.end(), 0);

  for (int il = 0; il < n_layers; ++il) {
    const auto& src = snap.ple_conv_bytes[static_cast<std::size_t>(il)];
    if (!src.empty()) {
      auto& sctx = *impl_->stages[static_cast<std::size_t>(impl_->layer_stage[static_cast<std::size_t>(il)])];
      CUDA_CHECK(cudaSetDevice(sctx.device_id));
      CUDA_CHECK(cudaMemcpyAsync(st.ple_conv_states[static_cast<std::size_t>(il)].p, src.data(), src.size(),
                                 cudaMemcpyHostToDevice, sctx.stream));
    }
  }
  for (const auto& vs : impl_->visit_schedule) {
    const int sv = vs.visit;
    auto& sctx = *impl_->stages[static_cast<std::size_t>(impl_->layer_stage[static_cast<std::size_t>(vs.layer)])];
    CUDA_CHECK(cudaSetDevice(sctx.device_id));
    if (!snap.k_active_bytes[static_cast<std::size_t>(sv)].empty()) {
      const auto& kb = snap.k_active_bytes[static_cast<std::size_t>(sv)];
      const auto& vb = snap.v_active_bytes[static_cast<std::size_t>(sv)];
      CUDA_CHECK(cudaMemcpyAsync(st.k_caches[static_cast<std::size_t>(sv)].p, kb.data(), kb.size(),
                                 cudaMemcpyHostToDevice, sctx.stream));
      CUDA_CHECK(cudaMemcpyAsync(st.v_caches[static_cast<std::size_t>(sv)].p, vb.data(), vb.size(),
                                 cudaMemcpyHostToDevice, sctx.stream));
    }
    if (!snap.idx_active_bytes[static_cast<std::size_t>(sv)].empty()) {
      const auto& ib = snap.idx_active_bytes[static_cast<std::size_t>(sv)];
      CUDA_CHECK(cudaMemcpyAsync(st.idx_k_caches[static_cast<std::size_t>(sv)].p, ib.data(), ib.size(),
                                 cudaMemcpyHostToDevice, sctx.stream));
    }
    if (!snap.gdn_conv_bytes[static_cast<std::size_t>(sv)].empty()) {
      const auto& gb = snap.gdn_conv_bytes[static_cast<std::size_t>(sv)];
      CUDA_CHECK(cudaMemcpyAsync(st.gdn_conv_states[static_cast<std::size_t>(sv)].p, gb.data(), gb.size(),
                                 cudaMemcpyHostToDevice, sctx.stream));
    }
    if (!snap.gdn_rec_bytes[static_cast<std::size_t>(sv)].empty()) {
      const auto& rb = snap.gdn_rec_bytes[static_cast<std::size_t>(sv)];
      CUDA_CHECK(cudaMemcpyAsync(st.gdn_recurrent_states[static_cast<std::size_t>(sv)].p, rb.data(), rb.size(),
                                 cudaMemcpyHostToDevice, sctx.stream));
    }
  }
  impl_->sync_all_stages();
}

}  // namespace ingine::backends::qwen4exp
