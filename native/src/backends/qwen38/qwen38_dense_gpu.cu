#include "backends/qwen38/qwen38_dense_gpu.h"

#include "backends/qwen38/qwen38_cpu_ops.h"
#include "backends/qwen38/qwen38_cuda_ops.h"
#include "backends/qwen38/qwen38_elastic_ops.h"
#include "backends/qwen38/qwen38_kvarn_kv.h"
#include "backends/qwen38/qwen38_parked_cache.h"
#include "backends/qwen38/qwen38_tc_sm120.h"
#include "core/device.h"
#include "core/hal.h"
#include "engine/log.h"
#include "ingine/atlas_lfg_brine_seam.h"
#include "ingine/elastic_kv_policy.h"
#include "ingine/phase1_alpha_stage_a3.h"
#include "ingine/weyl_a2_container.h"
#include "kernels/dense/gemv_3bpw_lut.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "ingine/qsa_sidecar_cuda.h"
#if defined(INGINE_HAS_SHIFTER_QUANT)
#include <shifter_quant/cuda.h>
#endif

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <fcntl.h>
#include <functional>
#include <limits>
#include <list>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#include <sys/resource.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <utility>

namespace ingine::backends::qwen38 {
namespace {

inline void trim_glibc_heap() noexcept {
#if defined(__GLIBC__)
  (void)::malloc_trim(0);
#endif
}

template <typename T>
struct DevBuf {
  T* ptr = nullptr;
  std::size_t count = 0;
  std::list<void*> orphaned_allocs;
  std::list<void*> spare_orphan_nodes;
  DevBuf() = default;
  explicit DevBuf(std::size_t n) { allocate(n); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  DevBuf(DevBuf&& o) noexcept
      : ptr(std::exchange(o.ptr, nullptr)),
        count(std::exchange(o.count, 0)),
        orphaned_allocs(std::move(o.orphaned_allocs)),
        spare_orphan_nodes(std::move(o.spare_orphan_nodes)) {}
  DevBuf& operator=(DevBuf&& o) noexcept {
    if (this != &o) {
      free();
      ptr = std::exchange(o.ptr, nullptr);
      count = std::exchange(o.count, 0);
      orphaned_allocs.splice(orphaned_allocs.end(), o.orphaned_allocs);
      spare_orphan_nodes.splice(spare_orphan_nodes.end(), o.spare_orphan_nodes);
    }
    return *this;
  }
  ~DevBuf() { free(); }
  void retry_orphans_noexcept() noexcept {
    for (auto it = orphaned_allocs.begin(); it != orphaned_allocs.end();) {
      if (cudaFree(*it) == cudaSuccess) {
        auto next = std::next(it);
        if (spare_orphan_nodes.size() < 4u) {
          *it = nullptr;
          spare_orphan_nodes.splice(spare_orphan_nodes.end(), orphaned_allocs, it);
        } else {
          orphaned_allocs.erase(it);
        }
        it = next;
      } else {
        (void)cudaGetLastError();
        ++it;
      }
    }
  }
  void allocate(std::size_t n) {
    retry_orphans_noexcept();
    if (n == 0) {
      if (ptr) {
        const cudaError_t ferr = cudaFree(ptr);
        if (ferr != cudaSuccess) {
          (void)cudaGetLastError();
          throw std::runtime_error(std::string("qwen38 DevBuf::allocate(0) cudaFree failed: ") +
                                   cudaGetErrorString(ferr));
        }
        ptr = nullptr;
        count = 0;
      }
      return;
    }
    // Pre-allocate rollback & future-free orphan nodes BEFORE cudaMalloc so rollback never allocates.
    std::list<void*> rollback_node(1u, nullptr);
    if (spare_orphan_nodes.empty()) spare_orphan_nodes.push_back(nullptr);
    T* next_ptr = nullptr;
    const cudaError_t merr = cudaMalloc(&next_ptr, n * sizeof(T));
    if (merr != cudaSuccess) {
      (void)cudaGetLastError();
      throw std::runtime_error(std::string("qwen38 DevBuf::allocate cudaMalloc failed: ") +
                               cudaGetErrorString(merr));
    }
    if (ptr) {
      const cudaError_t ferr = cudaFree(ptr);
      if (ferr != cudaSuccess) {
        (void)cudaGetLastError();
        const cudaError_t rerr = cudaFree(next_ptr);
        if (rerr != cudaSuccess) {
          (void)cudaGetLastError();
          rollback_node.front() = static_cast<void*>(next_ptr);
          orphaned_allocs.splice(orphaned_allocs.end(), rollback_node);
        }
        throw std::runtime_error(std::string("qwen38 DevBuf::allocate cudaFree old buffer failed: ") +
                                 cudaGetErrorString(ferr));
      }
    }
    ptr = next_ptr;
    count = n;
  }
  bool try_allocate(std::size_t n) noexcept {
    retry_orphans_noexcept();
    if (n == 0) {
      if (ptr) {
        if (cudaFree(ptr) != cudaSuccess) {
          (void)cudaGetLastError();
          return false;
        }
        ptr = nullptr;
        count = 0;
      }
      return true;
    }
    std::list<void*> rollback_node;
    try {
      rollback_node.push_back(nullptr);
      if (spare_orphan_nodes.empty()) spare_orphan_nodes.push_back(nullptr);
    } catch (...) {
      return false;
    }
    T* next_ptr = nullptr;
    if (cudaMalloc(&next_ptr, n * sizeof(T)) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    if (ptr) {
      if (cudaFree(ptr) != cudaSuccess) {
        (void)cudaGetLastError();
        if (cudaFree(next_ptr) != cudaSuccess) {
          (void)cudaGetLastError();
          rollback_node.front() = static_cast<void*>(next_ptr);
          orphaned_allocs.splice(orphaned_allocs.end(), rollback_node);
        }
        return false;
      }
    }
    ptr = next_ptr;
    count = n;
    return true;
  }
  void free() noexcept {
    retry_orphans_noexcept();
    if (ptr) {
      if (cudaFree(ptr) == cudaSuccess) {
        ptr = nullptr;
        count = 0;
      } else {
        (void)cudaGetLastError();
        if (!spare_orphan_nodes.empty()) {
          auto it = spare_orphan_nodes.begin();
          *it = static_cast<void*>(ptr);
          orphaned_allocs.splice(orphaned_allocs.end(), spare_orphan_nodes, it);
          ptr = nullptr;
          count = 0;
        } else {
          try {
            orphaned_allocs.push_back(static_cast<void*>(ptr));
            ptr = nullptr;
            count = 0;
          } catch (...) {
          }
        }
      }
    }
  }
};

struct DevProj {
  int out_features = 0;
  int in_features = 0;
  Qwen38LinearQuantKind quant = Qwen38LinearQuantKind::Bf16;
  const __nv_bfloat16* w_bf16 = nullptr;
  const std::uint8_t* w_u8 = nullptr;
  const std::uint8_t* w_scales = nullptr;
  float weight_scale = 1.0f;
  float weight_scale_2 = 1.0f;
  float input_scale = 0.0f;
  bool tc_sm120 = false;
  Qwen38Sm120TcPlan tc_sm120_plan{};
  bool nvfp4_cublas_tc = false;
  cublasLtMatmulDesc_t nvfp4_desc = nullptr;
#if defined(INGINE_HAS_SHIFTER_QUANT)
  shq_cuda_plan* shq_plan = nullptr;
  bool shq_phased = false;
#endif
  bool p1_3bpw_active = false;
  bool p1_wht64 = false;
  const std::uint32_t* p1_wpack = nullptr;
  const __half* p1_wscale = nullptr;
};

struct DevLayer {
  Qwen38LayerKind kind = Qwen38LayerKind::LinearAttention;
  const __nv_bfloat16* input_layernorm = nullptr;
  const __nv_bfloat16* post_attention_layernorm = nullptr;

  DevProj in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj;
  const float* a_log = nullptr;
  const float* dt_bias = nullptr;
  const float* conv1d_weight = nullptr;
  const float* linear_norm_weight = nullptr;

  DevProj q_proj, k_proj, v_proj, o_proj;
  const __nv_bfloat16* q_norm = nullptr;
  const __nv_bfloat16* k_norm = nullptr;

  DevProj gate_proj, up_proj, down_proj;
};

std::uint64_t align_up(std::uint64_t x, std::uint64_t a = 256) noexcept { return (x + (a - 1)) & ~(a - 1); }

std::uint64_t parse_header_len_le(std::span<const std::uint8_t> eight_bytes) {
  std::uint64_t h = 0;
  for (int i = 0; i < 8; ++i) h |= (static_cast<std::uint64_t>(eight_bytes[i]) << (8 * i));
  if (h == 0 || h > (64ull * 1024ull * 1024ull)) {
    throw std::invalid_argument("invalid safetensors header length during GPU load");
  }
  return h;
}

float fp16_to_f32(std::uint16_t bits) noexcept {
  const std::uint32_t sign = (static_cast<std::uint32_t>(bits) & 0x8000u) << 16;
  const std::uint32_t exp = (bits >> 10) & 0x1fu;
  const std::uint32_t frac = bits & 0x3ffu;
  if (exp == 0) {
    if (frac == 0) {
      float out = 0.0f;
      std::memcpy(&out, &sign, 4);
      return out;
    }
    return std::ldexp(static_cast<float>(frac) / 1024.0f, -14) * (sign ? -1.0f : 1.0f);
  }
  if (exp == 0x1fu) {
    const std::uint32_t inf_or_nan = sign | 0x7f800000u | (frac << 13);
    float out = 0.0f;
    std::memcpy(&out, &inf_or_nan, 4);
    return out;
  }
  const std::uint32_t f_bits = sign | ((exp + 112u) << 23) | (frac << 13);
  float out = 0.0f;
  std::memcpy(&out, &f_bits, 4);
  return out;
}

float decode_scalar_bytes(std::span<const std::uint8_t> raw, std::string_view dtype, std::string_view name) {
  if (dtype == "F32") {
    if (raw.size() != 4) throw std::invalid_argument("scalar F32 byte size != 4 for " + std::string(name));
    float v = 0.0f;
    std::memcpy(&v, raw.data(), 4);
    return v;
  }
  if (dtype == "BF16") {
    if (raw.size() != 2) throw std::invalid_argument("scalar BF16 byte size != 2 for " + std::string(name));
    std::uint16_t b = 0;
    std::memcpy(&b, raw.data(), 2);
    return bf16_to_f32(b);
  }
  if (dtype == "F16") {
    if (raw.size() != 2) throw std::invalid_argument("scalar F16 byte size != 2 for " + std::string(name));
    std::uint16_t b = 0;
    std::memcpy(&b, raw.data(), 2);
    return fp16_to_f32(b);
  }
  throw std::invalid_argument("unsupported scalar dtype '" + std::string(dtype) + "' for " + std::string(name));
}

void decode_f32_vec_bytes(std::span<const std::uint8_t> raw, std::string_view dtype, std::size_t expected_elems,
                          std::string_view name, std::vector<float>& dst, std::size_t dst_off) {
  if (dtype == "F32") {
    if (raw.size() != expected_elems * 4) throw std::invalid_argument("F32 byte mismatch for " + std::string(name));
    std::memcpy(dst.data() + dst_off, raw.data(), raw.size());
    return;
  }
  if (dtype == "BF16") {
    if (raw.size() != expected_elems * 2) throw std::invalid_argument("BF16 byte mismatch for " + std::string(name));
    for (std::size_t i = 0; i < expected_elems; ++i) {
      std::uint16_t b = 0;
      std::memcpy(&b, raw.data() + 2 * i, 2);
      dst[dst_off + i] = bf16_to_f32(b);
    }
    return;
  }
  throw std::invalid_argument("unsupported 1D GDN dtype '" + std::string(dtype) + "' for " + std::string(name));
}

void stream_unpinned_shard(const Qwen38Manifest& manifest, const std::filesystem::path& model_dir,
                           const std::string& shard,
                           const std::function<void(std::uint64_t, std::span<const std::uint8_t>)>& on_chunk,
                           const std::function<void()>& on_abort) {
  const std::filesystem::path sp = model_dir / shard;
  int fd = ::open(sp.c_str(), O_RDONLY);
  if (fd < 0) {
    if (on_abort) on_abort();
    throw std::invalid_argument("cannot open shard " + sp.string() + ": " + std::strerror(errno));
  }
  try {
    struct stat st {};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
      throw std::invalid_argument("not a regular file: " + sp.string());
    }
    const auto vf_it = manifest.verified_files.find(shard);
    if (vf_it != manifest.verified_files.end()) {
      if (static_cast<std::uint64_t>(st.st_dev) != vf_it->second.dev ||
          static_cast<std::uint64_t>(st.st_ino) != vf_it->second.ino ||
          static_cast<std::uint64_t>(st.st_size) != vf_it->second.byte_size) {
        throw std::invalid_argument("open FD mismatch for unpinned shard " + shard);
      }
    }
    std::vector<std::uint8_t> buf(4ull * 1024ull * 1024ull);
    std::uint64_t offset = 0;
    while (true) {
      const ssize_t got = ::pread(fd, buf.data(), buf.size(), static_cast<off_t>(offset));
      if (got < 0) {
        if (errno == EINTR) continue;
        throw std::invalid_argument("pread failed on " + sp.string() + ": " + std::strerror(errno));
      }
      if (got == 0) break;
      on_chunk(offset, std::span<const std::uint8_t>(buf.data(), static_cast<std::size_t>(got)));
      offset += static_cast<std::uint64_t>(got);
    }
    ::close(fd);
  } catch (...) {
    ::close(fd);
    if (on_abort) on_abort();
    throw;
  }
}

struct CopySpec {
  const Qwen38TensorInfo* info = nullptr;
  bool to_device = true;
  std::uint64_t dev_offset = 0;
  std::vector<std::uint8_t>* host_dst = nullptr;
  int stream_3bpw_idx = -1;
};

struct ActiveTarget {
  std::uint64_t file_begin = 0;
  std::uint64_t file_end = 0;
  bool to_device = true;
  std::uint64_t dev_offset = 0;
  std::vector<std::uint8_t>* host_dst = nullptr;
  int stream_3bpw_idx = -1;
};

struct HostScalarEntry {
  float* target_field = nullptr;
  std::string dtype;
  std::vector<std::uint8_t> raw;
};

struct HostF32VecEntry {
  std::size_t f32_offset = 0;
  std::size_t elems = 0;
  std::string dtype;
  std::string name;
  std::vector<std::uint8_t> raw;
};

struct SavedCheckpoint {
  std::size_t token_count = 0;
  std::shared_ptr<std::vector<float>> conv_host;
  std::shared_ptr<std::vector<float>> rec_host;
  std::vector<float> last_logits;
  bool has_last_logits = false;
  int last_logits_pos = -1;
  std::shared_ptr<std::vector<std::vector<float>>> qsa_tails;
};

}  // namespace

struct Qwen38DenseSession::StateImpl {
  bool kv_is_fp8 = false;
  std::vector<DevBuf<float>> conv_states;
  std::vector<DevBuf<float>> rec_states;
  std::vector<DevBuf<__nv_bfloat16>> k_caches;
  std::vector<DevBuf<__nv_bfloat16>> v_caches;
  std::vector<DevBuf<std::uint8_t>> k_caches_fp8;
  std::vector<DevBuf<std::uint8_t>> v_caches_fp8;
  std::size_t total_state_bytes = 0;
  std::size_t gdn_conv_total_floats = 0;
  std::size_t gdn_rec_total_floats = 0;
  std::size_t kv_stride_elems = 0;

  Qwen38CheckpointIndex index{4};
  std::vector<SavedCheckpoint> checkpoints;
  std::vector<float> tip_logits;
  DevBuf<float> tip_hidden_dev;
  int tip_hidden_pos = -1;
  std::uint64_t last_restore_bytes = 0;
  double last_restore_seconds = 0.0;
  double last_reset_ms = 0.0;

  // Phase 1 Thermal KV / DeepMetal v3 streaming slot tracking.
  bool needs_reset = false;
  std::uint64_t config_generation = 0;
  bool thermal_active = false;
  std::int64_t thermal_logical_len = 0;
  int thermal_active_len = 0;
  std::vector<std::int64_t> thermal_slot_logical_pos;
  std::vector<std::int64_t> thermal_slot_rope_pos;
  std::vector<std::int32_t> thermal_slot_token_ids;

  // Per-full-attention-layer QSA sidecar GPU state (empty when --qsa-sidecar is unset).
  std::vector<std::unique_ptr<ingine::QsaLayerStateGpu>> qsa_states;

  // Phase 1 Alpha Stage a8 live GPU KVarN 3-bit full-attention KV buffers (empty / 0 B when disabled).
  struct KVarNLayerState {
    DevBuf<std::uint32_t> k_packed;
    DevBuf<std::uint32_t> v_packed;
    DevBuf<__half> k_tok_scale;
    DevBuf<__half> v_tok_scale;
    DevBuf<__half> k_ch_mean;
    DevBuf<__half> k_ch_std;
    DevBuf<__half> v_ch_mean;
    DevBuf<__half> v_ch_std;
  };
  int kv_capacity_tokens = 0;
  std::vector<KVarNLayerState> kvarn_layers;
  int kvarn_mid_start = 0;
  int kvarn_mid_end = 0;
  bool kvarn_stats_fitted = false;
  bool kvarn_poisoned_bf16_middle = false;

  // Compact on-device GDN/QSA verification snapshot for zero-copy KV rollback on n-gram draft verify.
  struct VerifySnap {
    bool valid = false;
    std::uint32_t state_epoch_id = 0u;  // W11-02B monotonic GDN epoch fence
    std::size_t token_count = 0;
    std::vector<DevBuf<float>> conv_states;
    std::vector<DevBuf<float>> rec_states;
    std::shared_ptr<std::vector<std::vector<float>>> qsa_tails;
    // Per-step GDN snapshots [slot * state_elems] captured during a single W=1+k verify sweep
    // so partial accepts restore directly to pos_before + 1 + accepted with zero forward replay.
    int step_snap_slots = 0;
    bool step_snaps_failed = false;
    std::vector<DevBuf<float>> step_conv_snaps;
    std::vector<DevBuf<float>> step_rec_snaps;
  } verify_snap;
};

namespace {

std::int32_t sample_token_from_logits(std::span<const float> logits, int vocab_size,
                                      const ingine::model::Sampling& sampling, std::mt19937_64& rng,
                                      std::int32_t forced_token = -1,
                                      std::optional<ingine::model::TokenLogprob>* staged_logprob_out = nullptr) {
  std::vector<std::uint32_t> mask_words;
  bool use_mask = false;
  if (sampling.logit_masker && sampling.logit_masker->is_active() &&
      sampling.logit_masker->vocab_size() > 0 && sampling.logit_masker->vocab_size() <= vocab_size) {
    const std::size_t words_for_vocab = (static_cast<std::size_t>(vocab_size) + 31u) / 32u;
    mask_words.assign(words_for_vocab, 0u);
    use_mask = sampling.logit_masker->fill_mask(mask_words.data(), sampling.logit_masker->mask_words());
  }
  const std::span<const std::uint32_t> mask_span =
      use_mask ? std::span<const std::uint32_t>(mask_words) : std::span<const std::uint32_t>{};

  auto emit_lp = [&](std::int32_t chosen) {
    if (sampling.logprobs && sampling.on_logprob) {
      auto lp = ingine::model::compute_token_logprob(
          logits.subspan(0, static_cast<std::size_t>(vocab_size)), chosen, sampling.top_logprobs,
          sampling.banned_tokens, mask_span);
      if (staged_logprob_out != nullptr) {
        *staged_logprob_out = std::move(lp);
      } else {
        sampling.on_logprob(lp);
      }
    }
  };

  if (forced_token >= 0) {
    if (forced_token >= vocab_size) {
      throw std::out_of_range("qwen38-dense forced token id out of vocab range");
    }
    emit_lp(forced_token);
    return forced_token;
  }

  auto is_masked = [&](int i) -> bool {
    return ingine::model::detail::is_token_banned_or_masked(i, sampling.banned_tokens, mask_span);
  };

  if (sampling.temperature <= 0.0f || sampling.top_k == 1) {
    float best_v = -std::numeric_limits<float>::infinity();
    std::int32_t best_id = -1;
    for (int i = 0; i < vocab_size; ++i) {
      const float lv = logits[static_cast<std::size_t>(i)];
      if (!std::isfinite(lv)) throw std::runtime_error("nonfinite logit during generate()");
      if (is_masked(i)) continue;
      if (best_id < 0 || lv > best_v) {
        best_v = lv;
        best_id = i;
      }
    }
    if (best_id < 0) throw std::invalid_argument("qwen38-dense: all vocabulary tokens banned or masked");
    emit_lp(best_id);
    return best_id;
  }

  std::vector<std::pair<float, std::int32_t>> cand;
  cand.reserve(static_cast<std::size_t>(sampling.top_k > 0 ? std::min(sampling.top_k, vocab_size) : 256));
  const float inv_t = 1.0f / sampling.temperature;
  for (int i = 0; i < vocab_size; ++i) {
    const float lv = logits[static_cast<std::size_t>(i)];
    if (!std::isfinite(lv)) throw std::runtime_error("nonfinite logit during generate()");
    if (is_masked(i)) continue;
    cand.emplace_back(lv * inv_t, i);
  }
  if (cand.empty()) throw std::invalid_argument("qwen38-dense: all vocabulary tokens banned or masked");
  if (sampling.top_k > 0 && sampling.top_k < static_cast<int>(cand.size())) {
    std::partial_sort(cand.begin(), cand.begin() + sampling.top_k, cand.end(),
                      [](const auto& a, const auto& b) {
                        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                      });
    cand.resize(static_cast<std::size_t>(sampling.top_k));
  } else {
    std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
      return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    });
  }
  const float max_l = cand.front().first;
  std::vector<double> probs(cand.size());
  double sum = 0.0;
  for (std::size_t i = 0; i < cand.size(); ++i) {
    probs[i] = std::exp(static_cast<double>(cand[i].first - max_l));
    sum += probs[i];
  }
  double cum = 0.0;
  std::size_t keep = cand.size();
  if (sampling.top_p > 0.0f && sampling.top_p < 1.0f) {
    for (std::size_t i = 0; i < probs.size(); ++i) {
      cum += probs[i] / sum;
      if (cum >= static_cast<double>(sampling.top_p)) {
        keep = i + 1;
        break;
      }
    }
  }
  double sub_sum = 0.0;
  for (std::size_t i = 0; i < keep; ++i) sub_sum += probs[i];
  std::uniform_real_distribution<double> u(0.0, sub_sum);
  double r = u(rng);
  std::int32_t chosen = cand[keep - 1].second;
  for (std::size_t i = 0; i < keep; ++i) {
    r -= probs[i];
    if (r <= 0.0) {
      chosen = cand[i].second;
      break;
    }
  }
  emit_lp(chosen);
  return chosen;
}

}  // namespace

struct Qwen38DenseBackend::Impl {
  DeviceContext ctx;
  std::string backend_name;
  std::string device_arch;
  Qwen38Manifest manifest;
  Qwen38DenseLoadOptions opts;

  DevBuf<std::uint8_t> weights_arena;
  DevBuf<float> f32_arena;

  Qwen38LinearQuantKind embed_quant = Qwen38LinearQuantKind::Bf16;
  const __nv_bfloat16* embed_tokens = nullptr;
  const std::uint8_t* embed_u8 = nullptr;
  const std::uint8_t* embed_scales = nullptr;
  float embed_scale = 1.0f;
  const __nv_bfloat16* final_norm = nullptr;
  DevProj lm_head;
  std::vector<DevLayer> layers;

  // Shared execution scratch buffers (FP32 activations for bit-exact batch invariance across M=1..256).
  DevBuf<float> act_quant_scratch;
  DevBuf<std::int32_t> token_ids_dev;
  DevBuf<int> gather_rows_dev;
  DevBuf<float> hidden;
  DevBuf<float> normed;
  DevBuf<float> residual;
  DevBuf<float> qkv;
  DevBuf<float> conv_out;
  DevBuf<float> z_buf;
  DevBuf<float> a_buf;
  DevBuf<float> b_buf;
  DevBuf<float> core_out;
  DevBuf<float> gdn_scratch;

  DevBuf<float> q_gate;
  DevBuf<float> k_raw;
  DevBuf<float> v_raw;
  DevBuf<float> q_tmp;
  DevBuf<float> gate_tmp;
  DevBuf<float> attn_out;
  DevBuf<float> attn_split_scratch;

  DevBuf<float> mlp_gate;
  DevBuf<float> mlp_up;

  static constexpr int kLogitBatchMax = 64;
  DevBuf<float> cap_hidden;
  DevBuf<float> cap_normed;
  DevBuf<float> logits_f32;
  std::vector<float> host_logits_stage;
  std::vector<std::int32_t> decode_single_tok;

  std::unique_ptr<Qwen38DenseSession> default_session;
  std::shared_ptr<const ingine::PlatosKeyGpu> platos_key_gpu;
  // Optional model-agnostic QSA FP32 sidecar indexer & sparse-page decode state (null/empty when off).
  std::shared_ptr<const ingine::QsaSidecar> qsa_sidecar;
  std::unique_ptr<ingine::QsaSidecarGpu> qsa_gpu;
  std::vector<int> qsa_full_layer_ids;
  int qsa_eff_block_size = ingine::kQsaDefaultBlockSize;
  int qsa_sink_tokens = ingine::kQsaDefaultSinkTokens;
  int qsa_local_tokens = ingine::kQsaDefaultLocalTokens;
  std::optional<int> qsa_top_k_override;
  ingine::QsaWidenSchedule qsa_widen_schedule;
  ingine::QsaDecodeStats qsa_stats;
  DevBuf<float> qsa_split_scratch;

  int effective_qsa_top_k() const noexcept {
    return qsa_top_k_override.value_or(opts.qsa_top_k);
  }

  void init_qsa_sidecar(const Qwen38DenseLoadOptions& load_opts) {
    const auto& c = manifest.config;
    qsa_full_layer_ids.clear();
    qsa_full_layer_ids.reserve(static_cast<std::size_t>(c.num_full_layers));
    for (int li = 0; li < c.num_hidden_layers; ++li) {
      if (c.layer_types[static_cast<std::size_t>(li)] == Qwen38LayerKind::FullAttention) {
        qsa_full_layer_ids.push_back(li);
      }
    }
    qsa_sidecar = ingine::QsaSidecar::load(load_opts.qsa_sidecar, c.hidden_size);
    qsa_sidecar->validate_binding(c.num_hidden_layers, c.hidden_size, qsa_full_layer_ids);
    qsa_eff_block_size =
        (load_opts.qsa_block_size > 0) ? load_opts.qsa_block_size : qsa_sidecar->metadata().block_size;
    qsa_sink_tokens = std::max(0, load_opts.qsa_sink_tokens);
    qsa_local_tokens = std::max(0, load_opts.qsa_local_tokens);
    if (!load_opts.qsa_widen_schedule.empty()) {
      qsa_widen_schedule = ingine::QsaWidenSchedule::parse(load_opts.qsa_widen_schedule);
    }
    qsa_gpu = ingine::QsaSidecarGpu::create(qsa_sidecar, ctx.stream);
    qsa_split_scratch.allocate(ingine::qsa_cuda_decode_split_scratch_floats(c.num_attention_heads, c.head_dim));

    qsa_stats = ingine::QsaDecodeStats{};
    qsa_stats.enabled = true;
    qsa_stats.sidecar_sha256 = qsa_sidecar->metadata().file_sha256;
    qsa_stats.schema_variant = qsa_sidecar->metadata().schema_variant;
    qsa_stats.num_sidecar_layers = static_cast<int>(qsa_sidecar->layers().size());
    qsa_stats.top_k_tokens = effective_qsa_top_k();
    qsa_stats.block_size = qsa_eff_block_size;
    qsa_stats.sink_tokens = qsa_sink_tokens;
    qsa_stats.local_tokens = qsa_local_tokens;
    qsa_stats.sidecar_device_bytes = qsa_gpu->device_bytes();
  }
  // Lazily allocated single-layer ephemeral scratch for zero-KV batched /v1/embeddings (never touches default_session).
  DevBuf<float> embed_conv_tmp;
  DevBuf<float> embed_rec_tmp;
  DevBuf<__nv_bfloat16> embed_k_tmp;
  DevBuf<__nv_bfloat16> embed_v_tmp;
  DevBuf<std::uint8_t> embed_k_fp8_tmp;
  DevBuf<std::uint8_t> embed_v_fp8_tmp;
  DevBuf<std::int32_t> embed_offsets_dev;
  DevBuf<float> embed_pooled_dev;
  DevBuf<float> embed_proj_dev;

  // Lazily allocated single-layer scratch for Thermal KV compaction & rehydration (0 VRAM when unused).
  DevBuf<__nv_bfloat16> thermal_k_tmp;
  DevBuf<__nv_bfloat16> thermal_v_tmp;
  DevBuf<std::uint8_t> thermal_k_fp8_tmp;
  DevBuf<std::uint8_t> thermal_v_fp8_tmp;
  DevBuf<float> thermal_k_f32_tmp;
  DevBuf<float> thermal_v_f32_tmp;
  DevBuf<float> thermal_q_tap_tmp;
  DevBuf<int> thermal_slots_dev;
  DevBuf<std::int64_t> thermal_pos_dev;
  DevBuf<const __nv_bfloat16*> thermal_k_ptrs_dev;
  DevBuf<const __nv_bfloat16*> thermal_v_ptrs_dev;
  DevBuf<const std::uint8_t*> thermal_k_fp8_ptrs_dev;
  DevBuf<const std::uint8_t*> thermal_v_fp8_ptrs_dev;
  DevBuf<std::uint16_t> thermal_centroids_dev;
  DevBuf<std::uint32_t> thermal_crc_dev;
  DevBuf<float> thermal_rope_cs_dev;
  DevBuf<__nv_bfloat16*> thermal_mut_k_ptrs_dev;
  DevBuf<__nv_bfloat16*> thermal_mut_v_ptrs_dev;
  DevBuf<std::uint8_t*> thermal_mut_k_fp8_ptrs_dev;
  DevBuf<std::uint8_t*> thermal_mut_v_fp8_ptrs_dev;
  DevBuf<std::uint32_t> thermal_rehyd_crc_out_dev;
  DevBuf<std::uint8_t> thermal_rehyd_q4_staging_dev;
  DevBuf<float> thermal_saved_conv_dev;
  DevBuf<float> thermal_saved_rec_dev;
  DevBuf<std::uint8_t> park_gdn_i8_stage;

  // Lazily allocated cuBLASLt TensorCore BF16-dequant prefill handle & reusable single-matrix scratch (0 VRAM when unused).
  struct LtPlan {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr;
    cublasLtMatrixLayout_t b = nullptr;
    cublasLtMatrixLayout_t c = nullptr;
    cublasLtMatmulAlgo_t algo{};
  };
  struct LtFp8Plan {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr;
    cublasLtMatrixLayout_t b = nullptr;
    cublasLtMatrixLayout_t c = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool supported = false;
  };
  struct LtNvfp4Plan {
    cublasLtMatrixLayout_t a = nullptr;
    cublasLtMatrixLayout_t b = nullptr;
    cublasLtMatrixLayout_t c = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool supported = false;
  };
  cublasLtHandle_t cublas_lt = nullptr;
  std::unordered_map<std::uint64_t, LtPlan> lt_plans;
  std::unordered_map<std::uint64_t, LtFp8Plan> lt_fp8_plans;
  std::unordered_map<std::uint64_t, LtNvfp4Plan> lt_nvfp4_plans;
  DevBuf<std::uint8_t> cublas_ws;
  DevBuf<__nv_bfloat16> tc_w_bf16;
  DevBuf<__nv_bfloat16> tc_x_bf16;
  DevBuf<std::uint8_t> tc_x_nvfp4;
  DevBuf<std::uint8_t> tc_x_nvfp4_sf;
  const float* tc_x_cached_src = nullptr;
  int tc_x_cached_m = 0;
  int tc_x_cached_k = 0;
  float tc_x_cached_scale = -1.0f;
  const float* tc_x_fp8_cached_src = nullptr;
  int tc_x_fp8_cached_m = 0;
  int tc_x_fp8_cached_k = 0;
  float tc_x_fp8_cached_scale = -1.0f;
  const float* tc_x_nvfp4_cached_src = nullptr;
  int tc_x_nvfp4_cached_m = 0;
  int tc_x_nvfp4_cached_k = 0;
  float tc_x_nvfp4_cached_scale = -1.0f;

  // Optional Shifter Quant runtime state (#984, zero VRAM when mode == Off).
  Qwen38ShifterStats shifter_stats{};
#if defined(INGINE_HAS_SHIFTER_QUANT)
  void* shq_ws = nullptr;
  std::size_t shq_ws_bytes = 0;
#endif

  // Phase 1 Alpha Stage a6 zero-spill 3.000 bpw LUT + PTQ WHT64 state (0 B when disabled).
  Qwen38Phase1Alpha3BpwStats p1_3bpw_stats{};
  DevBuf<__half2> p1_cb_h2;
  DevBuf<std::uint32_t> p1_wpack_arena;
  DevBuf<__half> p1_wscale_arena;
  DevBuf<float> p1_x_wht_f32;
  const float* p1_wht_cached_src = nullptr;
  int p1_wht_cached_m = 0;
  int p1_wht_cached_k = 0;

  // Phase 1 Alpha Stage a8 live GPU KVarN 3-bit full-attention KV state (default OFF -> 0 B).
  ingine::phase1::KVarN3BitKvPolicy p1_kvarn_policy{};
  Qwen38Phase1AlphaKVarNStats p1_kvarn_stats{};
  DevBuf<Qwen38KVarNLayerView> decode_kvarn_views_dev;

  std::uint64_t ensure_session_kvarn_buffers(Qwen38DenseSession::StateImpl& st) {
    const auto& c = manifest.config;
    const int n_full = c.num_full_layers;
    const int max_t = (st.kv_capacity_tokens > 0) ? st.kv_capacity_tokens : opts.max_ctx;
    const int words_per_head = qwen38_kvarn_words_per_head(c.head_dim);
    const std::size_t pack_words =
        static_cast<std::size_t>(max_t) * static_cast<std::size_t>(c.num_key_value_heads * words_per_head);
    const std::size_t scale_elems =
        static_cast<std::size_t>(max_t) * static_cast<std::size_t>(c.num_key_value_heads);
    const std::size_t ch_elems =
        static_cast<std::size_t>(c.num_key_value_heads) * static_cast<std::size_t>(c.head_dim);

    if (static_cast<int>(st.kvarn_layers.size()) != n_full) {
      st.kvarn_layers.clear();
      st.kvarn_layers.resize(static_cast<std::size_t>(n_full));
    }
    std::uint64_t total_bytes = 0;
    for (int fi = 0; fi < n_full; ++fi) {
      auto& kl = st.kvarn_layers[static_cast<std::size_t>(fi)];
      if (kl.k_packed.count < pack_words) kl.k_packed.allocate(pack_words);
      if (kl.v_packed.count < pack_words) kl.v_packed.allocate(pack_words);
      if (kl.k_tok_scale.count < scale_elems) kl.k_tok_scale.allocate(scale_elems);
      if (kl.v_tok_scale.count < scale_elems) kl.v_tok_scale.allocate(scale_elems);
      if (kl.k_ch_mean.count < ch_elems) kl.k_ch_mean.allocate(ch_elems);
      if (kl.k_ch_std.count < ch_elems) kl.k_ch_std.allocate(ch_elems);
      if (kl.v_ch_mean.count < ch_elems) kl.v_ch_mean.allocate(ch_elems);
      if (kl.v_ch_std.count < ch_elems) kl.v_ch_std.allocate(ch_elems);
      total_bytes += (kl.k_packed.count + kl.v_packed.count) * sizeof(std::uint32_t) +
                     (kl.k_tok_scale.count + kl.v_tok_scale.count + kl.k_ch_mean.count + kl.k_ch_std.count +
                      kl.v_ch_mean.count + kl.v_ch_std.count) *
                         sizeof(__half);
    }
    return total_bytes;
  }

  void free_session_kvarn_buffers(Qwen38DenseSession::StateImpl& st) noexcept {
    st.kvarn_layers.clear();
    st.kvarn_mid_start = 0;
    st.kvarn_mid_end = 0;
    st.kvarn_stats_fitted = false;
    st.kvarn_poisoned_bf16_middle = false;
  }

  Qwen38KVarNLayerView make_kvarn_layer_view(const Qwen38DenseSession::StateImpl& st,
                                             std::size_t full_idx) const noexcept {
    Qwen38KVarNLayerView v{};
    if (!p1_kvarn_policy.enabled || full_idx >= st.kvarn_layers.size() || st.kvarn_mid_end <= st.kvarn_mid_start) {
      return v;
    }
    const auto& kl = st.kvarn_layers[full_idx];
    v.k_packed = kl.k_packed.ptr;
    v.v_packed = kl.v_packed.ptr;
    v.k_tok_scale = kl.k_tok_scale.ptr;
    v.v_tok_scale = kl.v_tok_scale.ptr;
    v.k_ch_mean = kl.k_ch_mean.ptr;
    v.k_ch_std = kl.k_ch_std.ptr;
    v.v_ch_mean = kl.v_ch_mean.ptr;
    v.v_ch_std = kl.v_ch_std.ptr;
    v.mid_start = st.kvarn_mid_start;
    v.mid_end = st.kvarn_mid_end;
    return v;
  }

  void update_kvarn_active_telemetry(const Qwen38DenseSession::StateImpl& st, int cur_len, double pack_ms) noexcept {
    const auto& c = manifest.config;
    const int mid_n = std::max(0, st.kvarn_mid_end - st.kvarn_mid_start);
    const int kept_bf16_n = std::max(0, cur_len - mid_n);
    const std::uint64_t n_full = static_cast<std::uint64_t>(c.num_full_layers);
    const std::uint64_t bf16_per_tok_layer =
        2ull * static_cast<std::uint64_t>(c.num_key_value_heads * c.head_dim) * sizeof(__nv_bfloat16);
    const std::uint64_t kvarn_per_tok_layer =
        static_cast<std::uint64_t>(qwen38_kvarn_packed_bytes_per_token(c.num_key_value_heads, c.head_dim));
    const std::uint64_t ch_stats_layer =
        (mid_n > 0) ? static_cast<std::uint64_t>(qwen38_kvarn_ch_stats_bytes_per_layer(c.num_key_value_heads, c.head_dim))
                    : 0ull;

    const std::uint64_t active_bf16 = static_cast<std::uint64_t>(cur_len) * bf16_per_tok_layer * n_full;
    const std::uint64_t active_kvarn =
        (static_cast<std::uint64_t>(kept_bf16_n) * bf16_per_tok_layer +
         static_cast<std::uint64_t>(mid_n) * kvarn_per_tok_layer + ch_stats_layer) *
        n_full;

    p1_kvarn_stats.last_seq_len = cur_len;
    p1_kvarn_stats.last_mid_start = st.kvarn_mid_start;
    p1_kvarn_stats.last_mid_end = st.kvarn_mid_end;
    if (pack_ms >= 0.0) p1_kvarn_stats.last_pack_ms = pack_ms;
    p1_kvarn_stats.active_bf16_kv_bytes = active_bf16;
    p1_kvarn_stats.active_kvarn_kv_bytes = active_kvarn;
    p1_kvarn_stats.active_kv_compression_ratio =
        (active_kvarn > 0) ? (static_cast<double>(active_bf16) / static_cast<double>(active_kvarn)) : 1.0;
  }

  void maybe_compact_kvarn_kv(Qwen38DenseSession& sess, int min_incremental_stride = 64) {
    if (!p1_kvarn_policy.enabled || opts.kv_fp8) return;
    auto& st = *sess.state_;
    if (st.thermal_active) return;
    const int cur_len = static_cast<int>(st.index.committed_tokens().size());
    const int sink = p1_kvarn_policy.attn_sink_tokens;
    const int recent = p1_kvarn_policy.recent_fp16_tokens;
    const int target_mid_end = cur_len - recent;
    if (target_mid_end <= sink) {
      update_kvarn_active_telemetry(st, cur_len, -1.0);
      return;
    }
    const bool initial_pack = (!st.kvarn_stats_fitted || st.kvarn_mid_end <= sink);
    if (!initial_pack && (target_mid_end - st.kvarn_mid_end) < min_incremental_stride) {
      update_kvarn_active_telemetry(st, cur_len, -1.0);
      return;
    }
    if (st.kvarn_layers.size() != st.k_caches.size()) {
      p1_kvarn_stats.packed_arena_bytes = ensure_session_kvarn_buffers(st);
    }

    const auto& c = manifest.config;
    const auto t0 = std::chrono::steady_clock::now();
    const int pack_start = initial_pack ? sink : st.kvarn_mid_end;
    const int pack_end = target_mid_end;

    for (std::size_t fi = 0; fi < st.kvarn_layers.size(); ++fi) {
      auto& kl = st.kvarn_layers[fi];
      if (initial_pack) {
        qwen38_cuda_kvarn_compute_stats_bf16(st.k_caches[fi].ptr, sink, pack_end, c.num_key_value_heads, c.head_dim,
                                             p1_kvarn_policy.var_eps, kl.k_ch_mean.ptr, kl.k_ch_std.ptr, ctx.stream);
        qwen38_cuda_kvarn_compute_stats_bf16(st.v_caches[fi].ptr, sink, pack_end, c.num_key_value_heads, c.head_dim,
                                             p1_kvarn_policy.var_eps, kl.v_ch_mean.ptr, kl.v_ch_std.ptr, ctx.stream);
      }
      qwen38_cuda_kvarn_pack_bf16_to_3bit(st.k_caches[fi].ptr, kl.k_ch_mean.ptr, kl.k_ch_std.ptr, pack_start, pack_end,
                                          c.num_key_value_heads, c.head_dim, kl.k_packed.ptr, kl.k_tok_scale.ptr,
                                          ctx.stream);
      qwen38_cuda_kvarn_pack_bf16_to_3bit(st.v_caches[fi].ptr, kl.v_ch_mean.ptr, kl.v_ch_std.ptr, pack_start, pack_end,
                                          c.num_key_value_heads, c.head_dim, kl.v_packed.ptr, kl.v_tok_scale.ptr,
                                          ctx.stream);
    }
    if (!try_sync_compute_stream_noexcept()) {
      throw std::runtime_error("maybe_compact_kvarn_kv stream sync failed");
    }
    st.kvarn_mid_start = sink;
    st.kvarn_mid_end = pack_end;
    st.kvarn_stats_fitted = true;
    p1_kvarn_stats.pack_events += 1;
    const double pack_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    update_kvarn_active_telemetry(st, cur_len, pack_ms);
  }

  void clear_p1_3bpw_plans() noexcept {
    auto reset_p = [](DevProj& p) noexcept {
      p.p1_3bpw_active = false;
      p.p1_wht64 = false;
      p.p1_wpack = nullptr;
      p.p1_wscale = nullptr;
    };
    for (auto& l : layers) {
      reset_p(l.in_proj_qkv);
      reset_p(l.in_proj_z);
      reset_p(l.in_proj_a);
      reset_p(l.in_proj_b);
      reset_p(l.out_proj);
      reset_p(l.q_proj);
      reset_p(l.k_proj);
      reset_p(l.v_proj);
      reset_p(l.o_proj);
      reset_p(l.gate_proj);
      reset_p(l.up_proj);
      reset_p(l.down_proj);
    }
    reset_p(lm_head);
    p1_wpack_arena.free();
    p1_wscale_arena.free();
    p1_cb_h2.free();
    p1_x_wht_f32.free();
    p1_wht_cached_src = nullptr;
    p1_wht_cached_m = 0;
    p1_wht_cached_k = 0;
    p1_3bpw_stats = Qwen38Phase1Alpha3BpwStats{};
  }

  std::uint64_t scratch_bytes = 0;
  std::uint64_t max_state_bytes = 0;
  ingine::model::SessionLookupResult last_lookup;
  double last_lookup_ms = 0.0;
  double last_reset_ms = 0.0;
  double last_t1_decode_us = 0.0;

  void clear_shifter_plans() noexcept {
#if defined(INGINE_HAS_SHIFTER_QUANT)
    auto destroy_p = [](DevProj& p) noexcept {
      if (p.shq_plan != nullptr) {
        shq_cuda_destroy(p.shq_plan);
        p.shq_plan = nullptr;
      }
      p.shq_phased = false;
    };
    for (auto& l : layers) {
      destroy_p(l.in_proj_qkv);
      destroy_p(l.in_proj_z);
      destroy_p(l.in_proj_a);
      destroy_p(l.in_proj_b);
      destroy_p(l.out_proj);
      destroy_p(l.q_proj);
      destroy_p(l.k_proj);
      destroy_p(l.v_proj);
      destroy_p(l.o_proj);
      destroy_p(l.gate_proj);
      destroy_p(l.up_proj);
      destroy_p(l.down_proj);
    }
    destroy_p(lm_head);
    if (shq_ws != nullptr) {
      shq_cuda_free(shq_ws);
      shq_ws = nullptr;
      shq_ws_bytes = 0;
    }
#endif
    shifter_stats = Qwen38ShifterStats{};
  }

  bool cublas_bf16_supported = false;
  bool cublas_fp8_supported = false;
  bool cublas_nvfp4_supported = false;
  bool use_cublas_nvfp4 = false;
  bool use_fp8_decode_tc = false;
  int logical_max_ctx = 0;
  bool use_tc_sm120 = false;
  DevBuf<std::uint8_t> tc_x_e4m3;
  DevBuf<__half> tc_x_f16;
  DevBuf<float> tc_inv_f32;
  DevBuf<float> tc_partial_f32;
  std::size_t tc_x_e4m3_init_count = 0;
  std::size_t tc_inv_f32_init_count = 0;
  std::size_t tc_x_nvfp4_init_count = 0;
  std::size_t tc_x_nvfp4_sf_init_count = 0;
  std::size_t decode_argmax_init_count = 0;
  std::uint64_t tc_sm120_nvfp4_calls = 0;
  std::uint64_t tc_sm120_fp8_calls = 0;
  const float* tc_sm120_x_cached_src = nullptr;
  int tc_sm120_x_cached_m = 0;
  int tc_sm120_x_cached_k = 0;
  Qwen38Sm120TcKind tc_sm120_x_cached_kind = Qwen38Sm120TcKind::TargetCalFp8E4m3;
  float tc_sm120_x_cached_scale = -1.0f;

  // Phase 5 batched graph-capture-safe decode buffers and per-B CUDA Graph cache.
  DevBuf<int> decode_phys_pos_dev;
  DevBuf<std::int64_t> decode_rope_pos_dev;
  DevBuf<float*> decode_conv_ptrs_dev;
  DevBuf<float*> decode_rec_ptrs_dev;
  DevBuf<__nv_bfloat16*> decode_k_ptrs_dev;
  DevBuf<__nv_bfloat16*> decode_v_ptrs_dev;
  DevBuf<std::uint8_t*> decode_k_ptrs_fp8_dev;
  DevBuf<std::uint8_t*> decode_v_ptrs_fp8_dev;
  DevBuf<float> decode_split_scratch_dev;
  DevBuf<std::int32_t> decode_argmax_ids_dev;
  std::vector<std::int32_t> host_argmax_stage;
  struct DecodeGraphPtrFingerprint {
    const void* token_ids = nullptr;
    const void* phys_pos = nullptr;
    const void* rope_pos = nullptr;
    const void* conv_ptrs = nullptr;
    const void* rec_ptrs = nullptr;
    const void* k_ptrs = nullptr;
    const void* v_ptrs = nullptr;
    const void* split_scratch = nullptr;
    const void* tc_x_e4m3_p = nullptr;
    const void* tc_x_f16_p = nullptr;
    const void* tc_inv_p = nullptr;
    const void* tc_partial_p = nullptr;
    const void* act_quant_p = nullptr;
    const void* tc_x_nvfp4_p = nullptr;
    const void* tc_x_nvfp4_sf_p = nullptr;
    const void* argmax_ids_p = nullptr;
    const void* p1_cb_h2_p = nullptr;
    const void* p1_x_wht_p = nullptr;
    const void* p1_kvarn_views_p = nullptr;
    bool use_fast_attn = true;
    bool p1_3bpw_enabled = false;
    bool p1_kvarn_enabled = false;
#if __cplusplus >= 202002L
    bool operator==(const DecodeGraphPtrFingerprint&) const = default;
#else
    bool operator==(const DecodeGraphPtrFingerprint& o) const noexcept {
      return token_ids == o.token_ids && phys_pos == o.phys_pos && rope_pos == o.rope_pos &&
             conv_ptrs == o.conv_ptrs && rec_ptrs == o.rec_ptrs && k_ptrs == o.k_ptrs &&
             v_ptrs == o.v_ptrs && split_scratch == o.split_scratch && tc_x_e4m3_p == o.tc_x_e4m3_p &&
             tc_x_f16_p == o.tc_x_f16_p && tc_inv_p == o.tc_inv_p && tc_partial_p == o.tc_partial_p &&
             act_quant_p == o.act_quant_p && tc_x_nvfp4_p == o.tc_x_nvfp4_p &&
             tc_x_nvfp4_sf_p == o.tc_x_nvfp4_sf_p && argmax_ids_p == o.argmax_ids_p &&
             p1_cb_h2_p == o.p1_cb_h2_p && p1_x_wht_p == o.p1_x_wht_p &&
             p1_kvarn_views_p == o.p1_kvarn_views_p &&
             use_fast_attn == o.use_fast_attn && p1_3bpw_enabled == o.p1_3bpw_enabled &&
             p1_kvarn_enabled == o.p1_kvarn_enabled;
    }
    bool operator!=(const DecodeGraphPtrFingerprint& o) const noexcept { return !(*this == o); }
#endif
  };
  struct DecodeGraphEntry {
    cudaGraphExec_t exec = nullptr;
    DecodeGraphPtrFingerprint fp{};
    std::uint64_t nvfp4_calls = 0;
    std::uint64_t fp8_calls = 0;
    int warmup_runs = 0;
  };
  std::unordered_map<int, DecodeGraphEntry> decode_graphs;
  std::vector<int> last_decode_slots;
  bool decode_graph_disabled = false;

  void clear_decode_graphs() noexcept {
    for (auto& [b, entry] : decode_graphs) {
      if (entry.exec != nullptr) {
        (void)cudaGraphExecDestroy(entry.exec);
        entry.exec = nullptr;
      }
    }
    decode_graphs.clear();
    last_decode_slots.clear();
  }

  DecodeGraphPtrFingerprint current_decode_graph_fp() const noexcept {
    return DecodeGraphPtrFingerprint{
        token_ids_dev.ptr, decode_phys_pos_dev.ptr, decode_rope_pos_dev.ptr, decode_conv_ptrs_dev.ptr,
        decode_rec_ptrs_dev.ptr,
        opts.kv_fp8 ? static_cast<const void*>(decode_k_ptrs_fp8_dev.ptr)
                    : static_cast<const void*>(decode_k_ptrs_dev.ptr),
        opts.kv_fp8 ? static_cast<const void*>(decode_v_ptrs_fp8_dev.ptr)
                    : static_cast<const void*>(decode_v_ptrs_dev.ptr),
        decode_split_scratch_dev.ptr, tc_x_e4m3.ptr, tc_x_f16.ptr, tc_inv_f32.ptr, tc_partial_f32.ptr,
        act_quant_scratch.ptr, tc_x_nvfp4.ptr, tc_x_nvfp4_sf.ptr, decode_argmax_ids_dev.ptr,
        p1_cb_h2.ptr, p1_x_wht_f32.ptr, decode_kvarn_views_dev.ptr, opts.use_fast_attn, p1_3bpw_stats.enabled,
        p1_kvarn_policy.enabled};
  }

  // Bounded pinned host buffer reuse pool eliminating synchronous cudaMallocHost/cudaFreeHost kernel
  // page-pinning stalls during Tier-0 -> Tier-1 checkpoint demotion.
  struct PinnedHostPool {
    static constexpr std::size_t kMaxFreeBlocks = 4u;
    struct ActiveBlock {
      void* ptr = nullptr;
      std::size_t cap = 0;
      bool unsynced = false;
    };
    std::size_t budget_bytes = 0;
    std::size_t active_bytes = 0;
    std::size_t free_bytes = 0;
    std::array<std::pair<void*, std::size_t>, kMaxFreeBlocks> free_blocks{};
    std::size_t free_count = 0;
    std::vector<ActiveBlock> active_blocks;

    void mark_unsynced(void* p) noexcept {
      if (!p) return;
      for (auto& b : active_blocks) {
        if (b.ptr == p) {
          b.unsynced = true;
          return;
        }
      }
    }

    void trim_free_to_budget() noexcept {
      if (budget_bytes == 0) return;
      while (free_count > 0 && active_bytes + free_bytes > budget_bytes) {
        const auto bk = free_blocks[free_count - 1];
        if (cudaFreeHost(bk.first) != cudaSuccess) {
          (void)cudaGetLastError();
          break;
        }
        --free_count;
        free_bytes = (free_bytes >= bk.second) ? (free_bytes - bk.second) : 0;
      }
    }

    void* alloc(std::size_t bytes, bool allow_staging = false) {
      if (bytes == 0) return nullptr;
      if (!allow_staging) trim_free_to_budget();
      if (budget_bytes > 0) {
        if (bytes > budget_bytes) return nullptr;
        // Permit at most one bounded transient staging allocation (<= budget_bytes) while a full
        // Host tier rotates its LRU entry; never stack staging allocations.
        if (allow_staging && active_bytes > budget_bytes) return nullptr;
      }
      const std::size_t eff_limit = (budget_bytes > 0) ? (allow_staging ? (budget_bytes + bytes) : budget_bytes) : 0u;
      // Pre-reserve bookkeeping slot BEFORE touching CUDA or popping a free block so recording ownership
      // after allocation is strictly noexcept with zero risk of losing a newly pinned block.
      try {
        active_blocks.reserve(active_blocks.size() + 1u);
      } catch (...) {
        return nullptr;
      }
      // Restrict reuse to exact-size blocks so physical active_bytes matches logical parked entry bytes 1:1,
      // and verify total physical pinned residency stays within eff_limit.
      for (std::size_t i = 0; i < free_count; ++i) {
        const std::size_t cap = free_blocks[i].second;
        if (cap == bytes) {
          if (eff_limit > 0 && (active_bytes + cap > eff_limit || active_bytes + free_bytes > eff_limit)) {
            return nullptr;
          }
          void* p = free_blocks[i].first;
          free_bytes = (free_bytes >= cap) ? (free_bytes - cap) : 0;
          free_blocks[i] = free_blocks[--free_count];
          active_blocks.push_back(ActiveBlock{p, cap, false});
          active_bytes += cap;
          return p;
        }
      }
      if (eff_limit > 0 && active_bytes + bytes > eff_limit) {
        return nullptr;
      }
      while (free_count > 0 && eff_limit > 0 && active_bytes + free_bytes + bytes > eff_limit) {
        const auto bk = free_blocks[free_count - 1];
        if (cudaFreeHost(bk.first) != cudaSuccess) {
          (void)cudaGetLastError();
          break;
        }
        --free_count;
        free_bytes = (free_bytes >= bk.second) ? (free_bytes - bk.second) : 0;
      }
      if (eff_limit > 0 && active_bytes + free_bytes + bytes > eff_limit) {
        return nullptr;
      }
      void* p = nullptr;
      if (cudaMallocHost(&p, bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        release_free();
        if (eff_limit > 0 && active_bytes + free_bytes + bytes > eff_limit) {
          return nullptr;
        }
        if (cudaMallocHost(&p, bytes) != cudaSuccess) {
          (void)cudaGetLastError();
          return nullptr;
        }
      }
      active_blocks.push_back(ActiveBlock{p, bytes, false});
      active_bytes += bytes;
      return p;
    }

    bool free(void* p, cudaStream_t sync_stream) {
      if (!p) return false;
      bool did_sync = false;
      auto it = std::find_if(active_blocks.begin(), active_blocks.end(),
                             [p](const ActiveBlock& kv) { return kv.ptr == p; });
      if (it == active_blocks.end()) {
        const cudaError_t err = cudaFreeHost(p);
        if (err != cudaSuccess) {
          (void)cudaGetLastError();
          throw std::runtime_error(std::string("parked free_host failed: ") + cudaGetErrorString(err));
        }
        trim_free_to_budget();
        return false;
      }
      if (it->unsynced) {
        if (sync_stream == nullptr) {
          throw std::runtime_error("parked free_host unsynced block missing sync stream");
        }
        const cudaError_t serr = cudaStreamSynchronize(sync_stream);
        if (serr != cudaSuccess) {
          (void)cudaGetLastError();
          throw std::runtime_error(std::string("parked free_host unsynced drain failed: ") +
                                   cudaGetErrorString(serr));
        }
        did_sync = true;
        it->unsynced = false;
      }
      const std::size_t cap = it->cap;
      if (budget_bytes > 0 && free_count < kMaxFreeBlocks && active_bytes >= cap &&
          active_bytes + free_bytes <= budget_bytes) {
        *it = active_blocks.back();
        active_blocks.pop_back();
        active_bytes -= cap;
        free_blocks[free_count++] = {p, cap};
        free_bytes += cap;
        return did_sync;
      }
      const cudaError_t err = cudaFreeHost(p);
      if (err != cudaSuccess) {
        (void)cudaGetLastError();
        throw std::runtime_error(std::string("parked free_host failed: ") + cudaGetErrorString(err));
      }
      *it = active_blocks.back();
      active_blocks.pop_back();
      active_bytes = (active_bytes >= cap) ? (active_bytes - cap) : 0;
      trim_free_to_budget();
      return did_sync;
    }

    void release_free() noexcept {
      std::size_t keep = 0;
      std::size_t kept_bytes = 0;
      for (std::size_t i = 0; i < free_count; ++i) {
        if (cudaFreeHost(free_blocks[i].first) == cudaSuccess) {
          continue;
        }
        (void)cudaGetLastError();
        free_blocks[keep++] = free_blocks[i];
        kept_bytes += free_blocks[i].second;
      }
      free_count = keep;
      free_bytes = kept_bytes;
    }

    [[nodiscard]] std::size_t total_pinned_bytes() const noexcept { return active_bytes + free_bytes; }

    ~PinnedHostPool() { release_free(); }
  };
  PinnedHostPool pinned_host_pool;
  cudaMemPool_t park_vram_pool = nullptr;
  bool use_async_vram_park = false;
  // Unified Tier-0 VRAM backing pool for immutable DeepMetalMultiStore Q4_0 cold pages + exact
  // deduplicated atomic Host-RAM accounting across zero-copy shared MultiParkedPage handles.
  struct ColdVramPool {
    int device_id = 0;
    std::atomic<std::size_t> vram_budget_bytes{0};
    std::function<std::size_t()> parked_vram_used_fn;
    std::function<bool()> parked_vram_blocked_fn;
    std::atomic<std::uint64_t> live_vram_bytes{0};
    std::atomic<std::uint64_t> live_host_bytes{0};
    std::atomic<std::uint64_t> total_uploads{0};
    std::atomic<std::uint64_t> total_downloads{0};
    std::atomic<std::uint64_t> total_host_fallbacks{0};
    std::mutex transfer_mu;
    cudaStream_t transfer_stream = nullptr;
    std::unique_ptr<std::vector<std::shared_ptr<std::vector<std::uint8_t>>>> retained_transfer_bufs =
        std::make_unique<std::vector<std::shared_ptr<std::vector<std::uint8_t>>>>();
    std::atomic<cudaStream_t> compute_stream{nullptr};
    std::atomic<cudaMemPool_t> park_pool{nullptr};
    std::mutex free_retry_mu;
    std::list<std::pair<void*, std::size_t>> failed_frees;
    std::list<std::pair<void*, std::size_t>> spare_free_nodes;

    explicit ColdVramPool(int dev_id) : device_id(dev_id) {
      if (cudaSetDevice(device_id) == cudaSuccess) {
        (void)cudaStreamCreateWithFlags(&transfer_stream, cudaStreamNonBlocking);
      }
    }

    void debit_vram_bytes(std::size_t bytes) noexcept {
      std::uint64_t cur = live_vram_bytes.load(std::memory_order_relaxed);
      while (!live_vram_bytes.compare_exchange_weak(cur, (cur >= bytes) ? (cur - bytes) : 0ull,
                                                    std::memory_order_relaxed)) {}
    }

    void retry_failed_frees() noexcept {
      std::lock_guard<std::mutex> lk(free_retry_mu);
      if (failed_frees.empty()) return;
      if (cudaSetDevice(device_id) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
      }
      if (cudaStream_t cst = compute_stream.load(std::memory_order_acquire); cst != nullptr) {
        if (cudaStreamSynchronize(cst) != cudaSuccess) {
          (void)cudaGetLastError();
          return;
        }
      }
      for (auto it = failed_frees.begin(); it != failed_frees.end();) {
        if (cudaFree(it->first) == cudaSuccess) {
          debit_vram_bytes(it->second);
          it = failed_frees.erase(it);
        } else {
          (void)cudaGetLastError();
          ++it;
        }
      }
    }

    void retain_failed_free_noexcept(void* ptr, std::size_t bytes) noexcept {
      std::lock_guard<std::mutex> lk(free_retry_mu);
      if (!spare_free_nodes.empty()) {
        auto it = spare_free_nodes.begin();
        *it = {ptr, bytes};
        failed_frees.splice(failed_frees.end(), spare_free_nodes, it);
        return;
      }
      try {
        failed_frees.emplace_back(ptr, bytes);
      } catch (...) {
      }
    }

    ~ColdVramPool() {
      retry_failed_frees();
      bool drained = (transfer_stream == nullptr);
      if (transfer_stream != nullptr) {
        if (cudaSetDevice(device_id) == cudaSuccess) {
          if (cudaStreamSynchronize(transfer_stream) == cudaSuccess) {
            drained = true;
            (void)cudaStreamDestroy(transfer_stream);
            transfer_stream = nullptr;
          } else {
            (void)cudaGetLastError();
          }
        } else {
          (void)cudaGetLastError();
        }
      }
      if (drained) {
        if (retained_transfer_bufs) retained_transfer_bufs->clear();
      } else {
        // Transfer stream drain failed: leak the staging owner and keep transfer_stream alive
        // until process/context teardown so unverified DMA never touches freed host memory.
        (void)retained_transfer_bufs.release();
      }
    }
    ColdVramPool(const ColdVramPool&) = delete;
    ColdVramPool& operator=(const ColdVramPool&) = delete;
  };

  std::shared_ptr<ColdVramPool> cold_vram_pool;
  std::shared_ptr<ingine::thermal_multi::ColdPayloadTier> cold_payload_tier;
  // Keeps host staging buffers alive if a failed CUDA stream sync prevents proving DMA completion.
  // Heap-owned so ~Impl() can leak the owner noexcept if final compute-stream drain fails.
  std::unique_ptr<std::vector<std::shared_ptr<void>>> retained_unsynced_host_bufs_owner =
      std::make_unique<std::vector<std::shared_ptr<void>>>();
  std::vector<std::shared_ptr<void>>& retained_unsynced_host_bufs = *retained_unsynced_host_bufs_owner;
  void reserve_retained_host_bufs(std::size_t extra = 1u) {
    const std::size_t need = retained_unsynced_host_bufs.size() + extra;
    if (need > retained_unsynced_host_bufs.capacity()) {
      retained_unsynced_host_bufs.reserve(std::max(need, retained_unsynced_host_bufs.capacity() * 2u));
    }
  }
  void retain_host_buf_before_async(std::shared_ptr<void> buf) {
    if (!buf) return;
    reserve_retained_host_bufs(1u);
    retained_unsynced_host_bufs.push_back(std::move(buf));
  }
  void release_retained_host_bufs_after_sync() noexcept { retained_unsynced_host_bufs.clear(); }
  bool try_sync_compute_stream_noexcept() noexcept {
    if (cudaStreamSynchronize(ctx.stream) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    release_retained_host_bufs_after_sync();
    return true;
  }
  static void ensure_thermal_slot_capacity(Qwen38DenseSession::StateImpl& st, std::size_t extra) {
    auto grow = [extra](auto& vec) {
      const std::size_t need = vec.size() + extra;
      if (need > vec.capacity()) {
        vec.reserve(std::max(need, vec.capacity() * 2u));
      }
    };
    grow(st.thermal_slot_logical_pos);
    grow(st.thermal_slot_rope_pos);
    grow(st.thermal_slot_token_ids);
  }
  std::unique_ptr<Qwen38ParkedCache> parked_cache;
  Qwen38GdnWyContext gdn_wy_ctx;
  Qwen38AttnTcContext attn_tc_ctx;

  struct BatchSlotState {
    bool in_use = false;
    bool prefill_done = false;
    bool is_thermal = false;
    std::vector<std::int32_t> owned_ids;
    int root_prefix_tokens = 0;
    int pre_think_prefix_tokens = 0;
    std::string cache_namespace;
    bool bypass_prefix_cache = false;
    int max_new_tokens = 0;
    ingine::model::Sampling sampling{};
    std::mt19937_64 rng{};
    int generated_steps = 0;

    ingine::model::BackendStateIdentity req_id;
    bool allow_reuse = false;
    bool can_save_ckpt = false;
    ingine::model::GenerateStats stats{};
    std::chrono::steady_clock::time_point t_prefill_start{};
    double prefill_work_ms = 0.0;
    int cache_evictions = 0;

    // Dense chunked prefill state
    std::size_t dense_cursor = 0;
    std::size_t dense_pre_suffix_pos = 0;
    struct DenseStop {
      std::size_t pos = 0;
      bool is_root = false;
      bool is_intermediate = false;
    };
    std::vector<DenseStop> dense_stops;
    std::size_t dense_stop_idx = 0;

    // Thermal chunked prefill state
    Qwen38ThermalConfig tcfg{};
    Qwen38ThermalStats tstats{};
    std::shared_ptr<ingine::thermal_multi::DeepMetalMultiStore> thermal_store;
    bool thermal_had_h256 = false;
    std::size_t thermal_ctx_len = 0;
    std::size_t thermal_cursor = 0;
    struct ThermalStop {
      std::size_t pos = 0;
      bool is_root = false;
      bool is_intermediate = false;
    };
    std::vector<ThermalStop> thermal_stops;
    std::size_t thermal_stop_idx = 0;
    bool thermal_context_done = false;
    bool thermal_can_save = false;

    void reset_slot_meta() noexcept {
      in_use = false;
      prefill_done = false;
      is_thermal = false;
      owned_ids.clear();
      root_prefix_tokens = 0;
      pre_think_prefix_tokens = 0;
      cache_namespace.clear();
      bypass_prefix_cache = false;
      max_new_tokens = 0;
      sampling = ingine::model::Sampling{};
      generated_steps = 0;
      allow_reuse = false;
      can_save_ckpt = false;
      stats = ingine::model::GenerateStats{};
      prefill_work_ms = 0.0;
      cache_evictions = 0;
      dense_cursor = 0;
      dense_pre_suffix_pos = 0;
      dense_stops.clear();
      dense_stop_idx = 0;
      tcfg = Qwen38ThermalConfig{};
      tstats = Qwen38ThermalStats{};
      thermal_store.reset();
      thermal_had_h256 = false;
      thermal_ctx_len = 0;
      thermal_cursor = 0;
      thermal_stops.clear();
      thermal_stop_idx = 0;
      thermal_context_done = false;
      thermal_can_save = false;
    }
  };

  std::vector<std::unique_ptr<Qwen38DenseSession>> extra_slot_sessions;
  std::vector<BatchSlotState> batch_slots;

  Qwen38DenseSession& session_for_slot(int slot) {
    if (slot == 0) return *default_session;
    return *extra_slot_sessions.at(static_cast<std::size_t>(slot - 1));
  }
  const Qwen38DenseSession& session_for_slot(int slot) const {
    if (slot == 0) return *default_session;
    return *extra_slot_sessions.at(static_cast<std::size_t>(slot - 1));
  }
  std::uint64_t thermal_ram_budget_bytes = ingine::thermal_multi::kDefaultHostRamCapBytes;
  std::uint64_t live_ram_pressure_floor_bytes = 0;

  // Persistent single-thread Q4_0 compaction packer + reusable bounded pinned staging slabs.
  // Eliminates per-request std::thread glibc arena proliferation and caps staging RAM across all compaction widths.
  struct ThermalPacker {
    template <typename T>
    struct PinnedSlab {
      struct Backing {
        T* ptr = nullptr;
        std::size_t cap = 0;
        bool pinned = false;
        std::vector<T> fallback;
        ~Backing() {
          if (pinned && ptr) {
            if (cudaFreeHost(ptr) != cudaSuccess) (void)cudaGetLastError();
          }
        }
      };
      std::shared_ptr<Backing> backing;
      ~PinnedSlab() { (void)release(); }
      std::uint64_t release() noexcept {
        if (!backing) return 0ull;
        const std::uint64_t bytes =
            backing->pinned ? (static_cast<std::uint64_t>(backing->cap) * sizeof(T))
                            : (static_cast<std::uint64_t>(backing->fallback.capacity()) * sizeof(T));
        const bool exclusive = (backing.use_count() == 1);
        backing.reset();
        return exclusive ? bytes : 0ull;
      }
      void ensure(std::size_t n) {
        if (backing && n <= backing->cap) return;
        if (n == 0) {
          (void)release();
          return;
        }
        auto next = std::make_shared<Backing>();
        void* p = nullptr;
        if (cudaHostAlloc(&p, n * sizeof(T), cudaHostAllocDefault) == cudaSuccess) {
          next->ptr = static_cast<T*>(p);
          next->cap = n;
          next->pinned = true;
        } else {
          (void)cudaGetLastError();
          next->fallback.resize(n);
          next->ptr = next->fallback.data();
          next->cap = n;
          next->pinned = false;
        }
        backing = std::move(next);
      }
      T* data() noexcept { return backing ? backing->ptr : nullptr; }
      std::shared_ptr<void> owner() const noexcept { return backing; }
    };
    using PinnedSlabF32 = PinnedSlab<float>;
    using PinnedSlabU16 = PinnedSlab<std::uint16_t>;

    struct Job {
      ingine::thermal_multi::DeepMetalMultiStore* store = nullptr;
      int evict_count = 0;
      int micro = 0;
      int num_full = 0;
      int kv_dim = 0;
      std::vector<std::int64_t> page_logical_starts;
      std::vector<std::int32_t> batch_token_ids;
      std::shared_ptr<void> k_slab_keep;
      std::shared_ptr<void> v_slab_keep;
      const float* k_slab_ptr = nullptr;
      const std::uint16_t* v_slab_ptr = nullptr;
    };

    PinnedSlabF32 host_k_slab;
    PinnedSlabU16 host_v_slab;
    std::vector<float> worker_v_page;
    std::vector<const float*> worker_k_ptrs;
    std::vector<const float*> worker_v_ptrs;
    std::vector<std::int32_t> worker_page_tids;

    std::mutex mu;
    std::condition_variable cv_job;
    std::condition_variable cv_done;
    Job pending;
    bool has_job = false;
    bool stop = false;
    std::exception_ptr err;
    int pending_pages_parked = 0;
    double pending_park_ms = 0.0;
    std::thread thr;

    static void unpack_bf16_exact(const std::uint16_t* src, float* dst, std::size_t n) noexcept {
      for (std::size_t i = 0; i < n; ++i) {
        const std::uint32_t bits = static_cast<std::uint32_t>(src[i]) << 16;
        float v = 0.0f;
        std::memcpy(&v, &bits, sizeof(v));
        dst[i] = v;
      }
    }

    int execute_job(const Job& job) {
      const int n_pages = job.evict_count / job.micro;
      const std::size_t page_floats = static_cast<std::size_t>(job.micro) * static_cast<std::size_t>(job.kv_dim);
      const std::size_t all_layers_page_floats = static_cast<std::size_t>(job.num_full) * page_floats;
      if (worker_v_page.size() < all_layers_page_floats) worker_v_page.resize(all_layers_page_floats);
      worker_k_ptrs.resize(static_cast<std::size_t>(job.num_full), nullptr);
      worker_v_ptrs.resize(static_cast<std::size_t>(job.num_full), nullptr);
      for (int l = 0; l < job.num_full; ++l) {
        worker_v_ptrs[static_cast<std::size_t>(l)] = worker_v_page.data() + static_cast<std::size_t>(l) * page_floats;
      }
      worker_page_tids.resize(static_cast<std::size_t>(job.micro), 0);

      const std::size_t evict_kv_floats =
          static_cast<std::size_t>(job.evict_count) * static_cast<std::size_t>(job.kv_dim);
      const float* k_src = job.k_slab_ptr ? job.k_slab_ptr : host_k_slab.data();
      const std::uint16_t* v_src = job.v_slab_ptr ? job.v_slab_ptr : host_v_slab.data();
      for (int pi = 0; pi < n_pages; ++pi) {
        const std::size_t p_kv_off = static_cast<std::size_t>(pi) * page_floats;
        for (int l = 0; l < job.num_full; ++l) {
          const std::size_t lu = static_cast<std::size_t>(l);
          worker_k_ptrs[lu] = k_src + lu * evict_kv_floats + p_kv_off;
          unpack_bf16_exact(v_src + lu * evict_kv_floats + p_kv_off,
                            worker_v_page.data() + lu * page_floats, page_floats);
        }
        const std::size_t t0 = static_cast<std::size_t>(pi) * static_cast<std::size_t>(job.micro);
        std::memcpy(worker_page_tids.data(), job.batch_token_ids.data() + t0,
                    static_cast<std::size_t>(job.micro) * sizeof(std::int32_t));
        const int pid = job.store->park_page_pre_rope_f32(job.page_logical_starts[static_cast<std::size_t>(pi)],
                                                          job.micro, worker_k_ptrs, worker_v_ptrs, nullptr, 0.0,
                                                          &worker_page_tids);
        if (pid < 0) {
          throw std::runtime_error("stream_prefill_thermal: DeepMetalMultiStore::park_page_pre_rope_f32 failed");
        }
      }
      return n_pages;
    }

    void ensure_thread() {
      if (thr.joinable()) return;
      stop = false;
      thr = std::thread([this]() {
        for (;;) {
          Job job;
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
            parked_now = execute_job(job);
          } catch (...) {
            local_err = std::current_exception();
          }
          const double dt_ms =
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
          {
            std::lock_guard<std::mutex> lk(mu);
            pending_pages_parked += parked_now;
            pending_park_ms += dt_ms;
            if (local_err && !err) err = local_err;
            has_job = false;
          }
          cv_done.notify_one();
        }
      });
    }

    void submit(Job&& job) {
      ensure_thread();
      {
        std::lock_guard<std::mutex> lk(mu);
        pending = std::move(job);
        has_job = true;
      }
      cv_job.notify_one();
    }

    double wait_idle(int* pages_out = nullptr, double* park_ms_out = nullptr) {
      if (!thr.joinable()) return 0.0;
      const auto tw0 = std::chrono::steady_clock::now();
      std::exception_ptr rethrow_err;
      int pages = 0;
      double pms = 0.0;
      {
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return !has_job; });
        pages = pending_pages_parked;
        pms = pending_park_ms;
        pending_pages_parked = 0;
        pending_park_ms = 0.0;
        if (err) {
          rethrow_err = err;
          err = nullptr;
        }
      }
      if (pages_out) *pages_out += pages;
      if (park_ms_out) *park_ms_out += pms;
      const double wait_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
      if (rethrow_err) std::rethrow_exception(rethrow_err);
      return wait_ms;
    }

    void wait_idle_nothrow() noexcept {
      if (!thr.joinable()) return;
      std::unique_lock<std::mutex> lk(mu);
      cv_done.wait(lk, [&]() { return !has_job; });
      pending_pages_parked = 0;
      pending_park_ms = 0.0;
      err = nullptr;
    }

    std::uint64_t release_slabs() noexcept {
      wait_idle_nothrow();
      const std::uint64_t vec_bytes =
          static_cast<std::uint64_t>(worker_v_page.capacity()) * sizeof(float) +
          static_cast<std::uint64_t>(worker_k_ptrs.capacity()) * sizeof(const float*) +
          static_cast<std::uint64_t>(worker_v_ptrs.capacity()) * sizeof(const float*) +
          static_cast<std::uint64_t>(worker_page_tids.capacity()) * sizeof(std::int32_t);
      const std::uint64_t slab_bytes = host_k_slab.release() + host_v_slab.release();
      std::vector<float>().swap(worker_v_page);
      std::vector<const float*>().swap(worker_k_ptrs);
      std::vector<const float*>().swap(worker_v_ptrs);
      std::vector<std::int32_t>().swap(worker_page_tids);
      return slab_bytes + vec_bytes;
    }

    void shutdown() noexcept {
      if (thr.joinable()) {
        {
          std::lock_guard<std::mutex> lk(mu);
          stop = true;
        }
        cv_job.notify_one();
        thr.join();
      }
      host_k_slab.release();
      host_v_slab.release();
      std::vector<float>().swap(worker_v_page);
      std::vector<const float*>().swap(worker_k_ptrs);
      std::vector<const float*>().swap(worker_v_ptrs);
      std::vector<std::int32_t>().swap(worker_page_tids);
    }

    ~ThermalPacker() { shutdown(); }
  };
  ThermalPacker thermal_packer;

  void enforce_thermal_host_ram_budget(std::uint64_t extra_needed_bytes, int* evictions_out = nullptr,
                                       const Qwen38PrefixHint* hint = nullptr,
                                       const Qwen38ParkedEntry* exclude_entry = nullptr) noexcept {
    if (!parked_cache || parked_cache->thermal_entries_count() == 0) return;
    bool evicted_any = false;
    while (parked_cache->thermal_entries_count() > 0) {
      const bool over_budget = (thermal_ram_budget_bytes > 0) &&
                               (parked_cache->thermal_store_used_bytes() + extra_needed_bytes >
                                thermal_ram_budget_bytes);
      bool under_pressure = false;
      if (!over_budget && live_ram_pressure_floor_bytes > 0) {
        const std::uint64_t live_avail = ingine::model::detect_available_host_ram_bytes();
        under_pressure = (live_avail > 0 && live_avail < live_ram_pressure_floor_bytes);
      }
      if (!over_budget && !under_pressure) break;
      bool evicted = false;
      try {
        evicted = parked_cache->evict_one_thermal_store(evictions_out, hint, exclude_entry);
      } catch (...) {
        break;
      }
      if (!evicted) break;
      evicted_any = true;
      trim_glibc_heap();
    }
    if (evicted_any) trim_glibc_heap();
  }

  // Called strictly on the main scheduler thread before submitting compaction sub-batches to ThermalPacker.
  // Demotes/evicts LRU parked checkpoints as needed so incoming cold Q4 pages fit inside unified Tier-0 VRAM (--park-mb).
  std::uint64_t config_generation = 0;
  [[nodiscard]] bool session_needs_reset(const Qwen38DenseSession::StateImpl& st) const noexcept {
    return st.needs_reset || st.config_generation != config_generation;
  }

  void ensure_cold_vram_headroom(std::uint64_t need_bytes, int* evictions_out = nullptr) noexcept {
    if (!parked_cache || !cold_vram_pool || need_bytes == 0) return;
    const std::size_t budget = parked_cache->vram_budget_bytes();
    if (budget == 0 || need_bytes > budget) return;
    if (parked_cache->vram_admission_blocked()) {
      // Retry draining quarantine once; if still blocked, stop immediately without evicting healthy entries.
      try {
        (void)parked_cache->evict_one_vram_for_external(evictions_out);
      } catch (...) {
      }
      if (parked_cache->vram_admission_blocked()) return;
    }
    auto exceeds_budget = [&]() noexcept -> bool {
      if (parked_cache->vram_admission_blocked()) return false;
      const std::uint64_t b = static_cast<std::uint64_t>(budget);
      const std::uint64_t parked_used = static_cast<std::uint64_t>(parked_cache->vram_used_bytes());
      if (parked_used > b) return true;
      const std::uint64_t r1 = b - parked_used;
      const std::uint64_t cur = cold_vram_pool->live_vram_bytes.load(std::memory_order_relaxed);
      if (cur > r1) return true;
      return need_bytes > (r1 - cur);
    };
    while (exceeds_budget()) {
      bool evicted = false;
      try {
        evicted = parked_cache->evict_one_vram_for_external(evictions_out);
      } catch (...) {
        break;
      }
      if (!evicted) break;
    }
  }

  void gdn_prefill_f32(const float* conv_out_packed, const float* z_seq, const float* a_seq, const float* b_seq,
                       const float* a_log, const float* dt_bias, const float* norm_weight, float rms_eps, int seq_len,
                       int num_k_heads, int num_v_heads, int k_dim, int v_dim, float* recurrent_state,
                       float* out_seq, float* step_state_snaps = nullptr) {
    if (opts.use_chunkwise_gdn && seq_len >= 16 && step_state_snaps == nullptr) {
      qwen38_cuda_gdn_chunkwise_wy_prefill_f32(conv_out_packed, z_seq, a_seq, b_seq, a_log, dt_bias, norm_weight,
                                               rms_eps, seq_len, num_k_heads, num_v_heads, k_dim, v_dim,
                                               recurrent_state, gdn_scratch.ptr, out_seq, gdn_wy_ctx, ctx.stream,
                                               opts.use_gdn_tf32);
    } else {
      qwen38_cuda_gdn_recurrent_prefill_f32(conv_out_packed, z_seq, a_seq, b_seq, a_log, dt_bias, norm_weight, rms_eps,
                                            seq_len, num_k_heads, num_v_heads, k_dim, v_dim, recurrent_state,
                                            gdn_scratch.ptr, out_seq, ctx.stream, false, step_state_snaps);
    }
  }

  std::string make_numeric_abi(bool tc_prefill_active, bool use_fast_attn,
                               std::optional<Qwen38ShifterMode> shifter_mode_override = std::nullopt,
                               std::optional<bool> shifter_mlp_only_override = std::nullopt,
                               std::optional<Qwen38Phase1Alpha3BpwStats> p1_3bpw_override = std::nullopt,
                               std::optional<ingine::phase1::KVarN3BitKvPolicy> p1_kvarn_override = std::nullopt) const {
    const Qwen38ShifterMode eff_shifter_mode = shifter_mode_override.value_or(shifter_stats.mode);
    const bool eff_shifter_mlp_only = shifter_mlp_only_override.value_or(shifter_stats.mlp_only);
    const Qwen38Phase1Alpha3BpwStats eff_p1 = p1_3bpw_override.value_or(p1_3bpw_stats);
    const ingine::phase1::KVarN3BitKvPolicy eff_kvarn = p1_kvarn_override.value_or(p1_kvarn_policy);
    const auto& c = manifest.config;
    const std::string kv_tok = opts.kv_fp8 ? ";kv=fp8_e4m3" : ";kv=bf16";
    std::string abi;
    if (use_tc_sm120) {
      abi = "act=f16_tc;attn=fp8_e4m3_cal_tc;mlp=nvfp4_w4a16_tc;gdn=f32" + kv_tok + ";proj=sm120a_tc";
    } else if (!manifest.elastic_profile.empty()) {
      abi = "act=f32;elastic=" + manifest.elastic_profile + ";gdn=f32" + kv_tok;
    } else if (c.weight_precision == Qwen38WeightPrecision::MixedFp8Nvfp4) {
      abi = "act=f32;attn=fp8_e4m3_cal;mlp=nvfp4_w4a32;gdn=f32" + kv_tok;
    } else {
      abi = "act=f32;attn=bf16;mlp=bf16;gdn=f32" + kv_tok;
    }
    abi += (use_fast_attn ? ";attn_kernel=gqa64" : ";attn_kernel=ref");
    if (opts.use_chunkwise_gdn) {
      abi += ";gdn_prefill=wy_chunk64";
    }
    if (opts.use_attn_tc && use_fast_attn) {
      abi += ";attn_prefill=tc_flash";
    }
    if (tc_prefill_active && eff_shifter_mode == Qwen38ShifterMode::Off) {
      abi += ";prefill=tc_bf16";
      if (opts.use_fp8_prefill && cublas_fp8_supported) {
        abi += ";prefill_fp8=1";
      }
    }
    if (use_cublas_nvfp4 && eff_shifter_mode == Qwen38ShifterMode::Off) {
      abi += ";nvfp4_tc=cublaslt";
    }
    if (opts.use_gdn_tf32 && cublas_bf16_supported) {
      abi += ";gdn_tf32=1";
    }
    if (opts.use_park_gdn_int8) {
      abi += ";park_gdn=i8";
    }
    if (eff_shifter_mode != Qwen38ShifterMode::Off) {
      abi += std::string(";shifter=") + to_string(eff_shifter_mode) + (eff_shifter_mlp_only ? ":mlp" : ":all");
    }
    if (eff_p1.enabled) {
      abi += std::string(";p1_3bpw=") + (eff_p1.use_weyl_a2_codebook ? "weyl_a2" : "8gon") +
             (eff_p1.use_wht64_ptq ? ":wht64" : ":raw") + (eff_p1.mlp_only ? ":mlp" : ":all");
    }
    if (eff_kvarn.enabled) {
      abi += ";p1_kvarn3=s" + std::to_string(eff_kvarn.attn_sink_tokens) + ":r" +
             std::to_string(eff_kvarn.recent_fp16_tokens);
    }
    return abi;
  }

  std::uint64_t lazy_scratch_device_bytes() const noexcept {
    const std::uint64_t embed_bytes =
        static_cast<std::uint64_t>(embed_conv_tmp.count + embed_rec_tmp.count + embed_pooled_dev.count +
                                   embed_proj_dev.count) *
            sizeof(float) +
        static_cast<std::uint64_t>(embed_k_tmp.count + embed_v_tmp.count) * sizeof(__nv_bfloat16) +
        static_cast<std::uint64_t>(embed_k_fp8_tmp.count + embed_v_fp8_tmp.count) +
        static_cast<std::uint64_t>(embed_offsets_dev.count) * sizeof(std::int32_t);
    const std::uint64_t thermal_bytes =
        static_cast<std::uint64_t>(thermal_k_tmp.count + thermal_v_tmp.count) * sizeof(__nv_bfloat16) +
        static_cast<std::uint64_t>(thermal_k_fp8_tmp.count + thermal_v_fp8_tmp.count + park_gdn_i8_stage.count) +
        static_cast<std::uint64_t>(thermal_k_f32_tmp.count + thermal_v_f32_tmp.count + thermal_q_tap_tmp.count) *
            sizeof(float) +
        static_cast<std::uint64_t>(thermal_slots_dev.count) * sizeof(int) +
        static_cast<std::uint64_t>(thermal_pos_dev.count) * sizeof(std::int64_t) +
        static_cast<std::uint64_t>(thermal_k_ptrs_dev.count + thermal_v_ptrs_dev.count +
                                   thermal_k_fp8_ptrs_dev.count + thermal_v_fp8_ptrs_dev.count +
                                   thermal_mut_k_fp8_ptrs_dev.count + thermal_mut_v_fp8_ptrs_dev.count) *
            sizeof(void*) +
        static_cast<std::uint64_t>(thermal_centroids_dev.count) * sizeof(std::uint16_t) +
        static_cast<std::uint64_t>(thermal_crc_dev.count + thermal_rehyd_crc_out_dev.count) * sizeof(std::uint32_t) +
        static_cast<std::uint64_t>(thermal_rope_cs_dev.count + thermal_saved_conv_dev.count +
                                   thermal_saved_rec_dev.count) *
            sizeof(float) +
        static_cast<std::uint64_t>(thermal_mut_k_ptrs_dev.count + thermal_mut_v_ptrs_dev.count) *
            sizeof(__nv_bfloat16*) +
        static_cast<std::uint64_t>(thermal_rehyd_q4_staging_dev.count);
    const std::uint64_t decode_argmax_extra =
        (decode_argmax_ids_dev.count > decode_argmax_init_count)
            ? static_cast<std::uint64_t>(decode_argmax_ids_dev.count - decode_argmax_init_count) * sizeof(std::int32_t)
            : 0ull;
    const std::uint64_t decode_bytes =
        static_cast<std::uint64_t>(decode_phys_pos_dev.count) * sizeof(int) +
        static_cast<std::uint64_t>(decode_rope_pos_dev.count) * sizeof(std::int64_t) +
        static_cast<std::uint64_t>(decode_conv_ptrs_dev.count + decode_rec_ptrs_dev.count) * sizeof(float*) +
        static_cast<std::uint64_t>(decode_k_ptrs_dev.count + decode_v_ptrs_dev.count +
                                   decode_k_ptrs_fp8_dev.count + decode_v_ptrs_fp8_dev.count) *
            sizeof(void*) +
        static_cast<std::uint64_t>(decode_split_scratch_dev.count) * sizeof(float) + decode_argmax_extra;
    const std::uint64_t tc_e4m3_extra =
        (tc_x_e4m3.count > tc_x_e4m3_init_count) ? static_cast<std::uint64_t>(tc_x_e4m3.count - tc_x_e4m3_init_count)
                                                 : 0ull;
    const std::uint64_t tc_inv_extra =
        (tc_inv_f32.count > tc_inv_f32_init_count)
            ? static_cast<std::uint64_t>(tc_inv_f32.count - tc_inv_f32_init_count) * sizeof(float)
            : 0ull;
    const std::uint64_t tc_nvfp4_extra =
        (tc_x_nvfp4.count > tc_x_nvfp4_init_count)
            ? static_cast<std::uint64_t>(tc_x_nvfp4.count - tc_x_nvfp4_init_count)
            : 0ull;
    const std::uint64_t tc_nvfp4_sf_extra =
        (tc_x_nvfp4_sf.count > tc_x_nvfp4_sf_init_count)
            ? static_cast<std::uint64_t>(tc_x_nvfp4_sf.count - tc_x_nvfp4_sf_init_count)
            : 0ull;
    const std::uint64_t cublas_bytes =
        static_cast<std::uint64_t>(cublas_ws.count) + tc_e4m3_extra + tc_inv_extra + tc_nvfp4_extra +
        tc_nvfp4_sf_extra +
        static_cast<std::uint64_t>(tc_w_bf16.count + tc_x_bf16.count) * sizeof(__nv_bfloat16);
    const std::uint64_t gdn_wy_bytes = gdn_wy_ctx.device_bytes();
    const std::uint64_t attn_tc_bytes = attn_tc_ctx.device_bytes();
    const std::uint64_t shifter_bytes = shifter_stats.resident_bytes + shifter_stats.workspace_bytes;
    const std::uint64_t p1_3bpw_bytes =
        p1_3bpw_stats.resident_3bpw_bytes + static_cast<std::uint64_t>(p1_x_wht_f32.count) * sizeof(float);
    return embed_bytes + thermal_bytes + decode_bytes + cublas_bytes + gdn_wy_bytes + attn_tc_bytes + shifter_bytes +
           p1_3bpw_bytes;
  }

  explicit Impl(int dev_id) : ctx(dev_id) {
    ctx.bind_to_current_thread();
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev_id) == cudaSuccess) {
      cublas_bf16_supported = (prop.major >= 8);
      cublas_fp8_supported = (prop.major > 8 || (prop.major == 8 && prop.minor >= 9));
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
      cublas_nvfp4_supported = (prop.major >= 12);
#endif
    }
    use_fp8_decode_tc = cublas_fp8_supported;
    if (const char* env_fp8d = std::getenv("INGINE_QWEN38_FP8_DECODE_TC"); env_fp8d && env_fp8d[0] == '0') {
      use_fp8_decode_tc = false;
    }
  }
  ~Impl() {
    const bool dev_ok = (cudaSetDevice(ctx.device) == cudaSuccess);
    if (!dev_ok) (void)cudaGetLastError();
    if (dev_ok) (void)try_sync_compute_stream_noexcept();
    thermal_packer.shutdown();
    clear_decode_graphs();
    if (cold_vram_pool) {
      cold_vram_pool->compute_stream.store(nullptr, std::memory_order_release);
      cold_vram_pool->park_pool.store(nullptr, std::memory_order_release);
      cold_vram_pool->vram_budget_bytes.store(0, std::memory_order_relaxed);
      cold_vram_pool->parked_vram_used_fn = nullptr;
      cold_vram_pool->parked_vram_blocked_fn = nullptr;
    }
    for (auto& bs : batch_slots) bs.reset_slot_meta();
    batch_slots.clear();
    extra_slot_sessions.clear();
    default_session.reset();
    parked_cache.reset();
    pinned_host_pool.release_free();
    const bool final_drained = dev_ok && try_sync_compute_stream_noexcept();
    if (!final_drained && !retained_unsynced_host_bufs.empty()) {
      (void)retained_unsynced_host_bufs_owner.release();
    }
    if (park_vram_pool != nullptr) {
      (void)cudaMemPoolTrimTo(park_vram_pool, 0);
      (void)cudaMemPoolDestroy(park_vram_pool);
      park_vram_pool = nullptr;
    }
    use_async_vram_park = false;
    gdn_wy_ctx.release();
    attn_tc_ctx.release();
    cold_payload_tier.reset();
    cold_vram_pool.reset();
    clear_shifter_plans();
    clear_p1_3bpw_plans();
    for (auto& [k, p] : lt_plans) {
      if (p.c) cublasLtMatrixLayoutDestroy(p.c);
      if (p.b) cublasLtMatrixLayoutDestroy(p.b);
      if (p.a) cublasLtMatrixLayoutDestroy(p.a);
      if (p.op) cublasLtMatmulDescDestroy(p.op);
    }
    lt_plans.clear();
    for (auto& [k, p] : lt_fp8_plans) {
      if (p.c) cublasLtMatrixLayoutDestroy(p.c);
      if (p.b) cublasLtMatrixLayoutDestroy(p.b);
      if (p.a) cublasLtMatrixLayoutDestroy(p.a);
      if (p.op) cublasLtMatmulDescDestroy(p.op);
    }
    lt_fp8_plans.clear();
    for (auto& [k, p] : lt_nvfp4_plans) {
      if (p.c) cublasLtMatrixLayoutDestroy(p.c);
      if (p.b) cublasLtMatrixLayoutDestroy(p.b);
      if (p.a) cublasLtMatrixLayoutDestroy(p.a);
    }
    lt_nvfp4_plans.clear();
    auto destroy_nvfp4_desc = [](DevProj& pr) noexcept {
      if (pr.nvfp4_desc != nullptr) {
        cublasLtMatmulDescDestroy(pr.nvfp4_desc);
        pr.nvfp4_desc = nullptr;
      }
      pr.nvfp4_cublas_tc = false;
    };
    for (auto& l : layers) {
      destroy_nvfp4_desc(l.in_proj_qkv);
      destroy_nvfp4_desc(l.in_proj_z);
      destroy_nvfp4_desc(l.in_proj_a);
      destroy_nvfp4_desc(l.in_proj_b);
      destroy_nvfp4_desc(l.out_proj);
      destroy_nvfp4_desc(l.q_proj);
      destroy_nvfp4_desc(l.k_proj);
      destroy_nvfp4_desc(l.v_proj);
      destroy_nvfp4_desc(l.o_proj);
      destroy_nvfp4_desc(l.gate_proj);
      destroy_nvfp4_desc(l.up_proj);
      destroy_nvfp4_desc(l.down_proj);
    }
    destroy_nvfp4_desc(lm_head);
    if (cublas_lt != nullptr) {
      cublasLtDestroy(cublas_lt);
      cublas_lt = nullptr;
    }
  }

  void ensure_cublas_lt() {
    if (cublas_lt != nullptr) return;
    const cublasStatus_t st = cublasLtCreate(&cublas_lt);
    if (st != CUBLAS_STATUS_SUCCESS) {
      throw std::runtime_error("Qwen38DenseBackend: cublasLtCreate failed (" + std::to_string(int(st)) + ")");
    }
    constexpr std::size_t kWsBytes = 32ull << 20;
    if (cublas_ws.count < kWsBytes) cublas_ws.allocate(kWsBytes);
  }

  void run_cublas_lt_bf16_to_f32(const __nv_bfloat16* w_bf16, const __nv_bfloat16* x_bf16, float* out_f32, int m,
                                 int out_f, int in_f, float alpha) {
    ensure_cublas_lt();
    const std::uint64_t key = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(m)) << 40) |
                              (static_cast<std::uint64_t>(static_cast<std::uint32_t>(out_f)) << 20) |
                              static_cast<std::uint64_t>(static_cast<std::uint32_t>(in_f));
    auto lt_chk = [](cublasStatus_t s, const char* what) {
      if (s != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("Qwen38DenseBackend cublasLt ") + what + " failed (" +
                                 std::to_string(int(s)) + ")");
      }
    };
    auto it = lt_plans.find(key);
    if (it == lt_plans.end()) {
      LtPlan p;
      cublasLtMatmulPreference_t pref = nullptr;
      auto fail_clean = [&]() {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (p.c) cublasLtMatrixLayoutDestroy(p.c);
        if (p.b) cublasLtMatrixLayoutDestroy(p.b);
        if (p.a) cublasLtMatrixLayoutDestroy(p.a);
        if (p.op) cublasLtMatmulDescDestroy(p.op);
      };
      try {
        lt_chk(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "desc");
        const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
        lt_chk(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)), "ta");
        lt_chk(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)), "tb");
        lt_chk(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, in_f, out_f, in_f), "layout_a");
        lt_chk(cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, in_f, m, in_f), "layout_b");
        lt_chk(cublasLtMatrixLayoutCreate(&p.c, CUDA_R_32F, out_f, m, out_f), "layout_c");
        lt_chk(cublasLtMatmulPreferenceCreate(&pref), "pref");
        const std::size_t ws_bytes = cublas_ws.count;
        lt_chk(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes,
                                                    sizeof(ws_bytes)),
               "ws");
        cublasLtMatmulHeuristicResult_t heur{};
        int found = 0;
        lt_chk(cublasLtMatmulAlgoGetHeuristic(cublas_lt, p.op, p.a, p.b, p.c, p.c, pref, 1, &heur, &found),
               "heuristic");
        cublasLtMatmulPreferenceDestroy(pref);
        pref = nullptr;
        if (found == 0) throw std::runtime_error("Qwen38DenseBackend cublasLt heuristic found 0 algos");
        p.algo = heur.algo;
        it = lt_plans.emplace(key, p).first;
      } catch (...) {
        fail_clean();
        throw;
      }
    }
    const LtPlan& p = it->second;
    const float beta = 0.0f;
    lt_chk(cublasLtMatmul(cublas_lt, p.op, &alpha, w_bf16, p.a, x_bf16, p.b, &beta, out_f32, p.c, out_f32, p.c,
                          &p.algo, cublas_ws.ptr, cublas_ws.count, ctx.stream),
           "matmul");
  }

  bool try_run_cublas_lt_fp8_to_f32(const std::uint8_t* w_e4m3, const std::uint8_t* x_e4m3, float* out_f32, int m,
                                    int out_f, int in_f, float alpha) {
    const bool m_ok = ((m & 15) == 0) || (use_fp8_decode_tc && m >= 1 && m < 16);
    if ((in_f & 15) != 0 || (out_f & 15) != 0 || !m_ok ||
        ((reinterpret_cast<std::uintptr_t>(w_e4m3) | reinterpret_cast<std::uintptr_t>(x_e4m3) |
          reinterpret_cast<std::uintptr_t>(out_f32)) &
         15u) != 0u) {
      return false;
    }
    ensure_cublas_lt();
    const std::uint64_t key = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(m)) << 40) |
                              (static_cast<std::uint64_t>(static_cast<std::uint32_t>(out_f)) << 20) |
                              static_cast<std::uint64_t>(static_cast<std::uint32_t>(in_f));
    auto it = lt_fp8_plans.find(key);
    if (it == lt_fp8_plans.end()) {
      LtFp8Plan p;
      cublasLtMatmulPreference_t pref = nullptr;
      auto cleanup = [&]() {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (p.c) cublasLtMatrixLayoutDestroy(p.c);
        if (p.b) cublasLtMatrixLayoutDestroy(p.b);
        if (p.a) cublasLtMatrixLayoutDestroy(p.a);
        if (p.op) cublasLtMatmulDescDestroy(p.op);
        p = LtFp8Plan{};
      };
      const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
      const std::size_t ws_bytes = cublas_ws.count;
      cublasLtMatmulHeuristicResult_t heurs[8]{};
      int found = 0;
      const bool ok =
          cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatrixLayoutCreate(&p.a, CUDA_R_8F_E4M3, in_f, out_f, in_f) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatrixLayoutCreate(&p.b, CUDA_R_8F_E4M3, in_f, m, in_f) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatrixLayoutCreate(&p.c, CUDA_R_32F, out_f, m, out_f) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes,
                                               sizeof(ws_bytes)) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatmulAlgoGetHeuristic(cublas_lt, p.op, p.a, p.b, p.c, p.c, pref, 8, heurs, &found) ==
              CUBLAS_STATUS_SUCCESS &&
          found > 0;
      if (pref) cublasLtMatmulPreferenceDestroy(pref);
      pref = nullptr;
      if (ok) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        const bool capturing = (cudaStreamIsCapturing(ctx.stream, &cap_st) == cudaSuccess &&
                                cap_st != cudaStreamCaptureStatusNone);
        const float beta0 = 0.0f;
        bool picked = false;
        if (!capturing && found > 1) {
          float best_ms = 1e9f;
          cudaEvent_t e0 = nullptr, e1 = nullptr;
          if (cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess) {
            for (int i = 0; i < found; ++i) {
              if (heurs[i].state != CUBLAS_STATUS_SUCCESS) continue;
              if (cublasLtMatmul(cublas_lt, p.op, &alpha, w_e4m3, p.a, x_e4m3, p.b, &beta0, out_f32, p.c, out_f32, p.c,
                                 &heurs[i].algo, cublas_ws.ptr, cublas_ws.count, ctx.stream) != CUBLAS_STATUS_SUCCESS) {
                continue;
              }
              if (cudaStreamSynchronize(ctx.stream) != cudaSuccess) {
                (void)cudaGetLastError();
                continue;
              }
              cudaEventRecord(e0, ctx.stream);
              for (int it_b = 0; it_b < 3; ++it_b) {
                (void)cublasLtMatmul(cublas_lt, p.op, &alpha, w_e4m3, p.a, x_e4m3, p.b, &beta0, out_f32, p.c, out_f32,
                                     p.c, &heurs[i].algo, cublas_ws.ptr, cublas_ws.count, ctx.stream);
              }
              cudaEventRecord(e1, ctx.stream);
              if (cudaEventSynchronize(e1) != cudaSuccess) {
                (void)cudaGetLastError();
                continue;
              }
              float ms = 1e9f;
              if (cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess && ms < best_ms) {
                best_ms = ms;
                p.algo = heurs[i].algo;
                picked = true;
              }
            }
          }
          if (e0) (void)cudaEventDestroy(e0);
          if (e1) (void)cudaEventDestroy(e1);
        }
        if (!picked) {
          for (int i = 0; i < found; ++i) {
            if (heurs[i].state == CUBLAS_STATUS_SUCCESS) {
              p.algo = heurs[i].algo;
              picked = true;
              break;
            }
          }
        }
        if (picked) {
          p.supported = true;
        } else {
          cleanup();
        }
      } else {
        cleanup();
      }
      try {
        it = lt_fp8_plans.emplace(key, p).first;
      } catch (...) {
        cleanup();
        throw;
      }
    }
    const LtFp8Plan& p = it->second;
    if (!p.supported) return false;
    const float beta = 0.0f;
    const cublasStatus_t st =
        cublasLtMatmul(cublas_lt, p.op, &alpha, w_e4m3, p.a, x_e4m3, p.b, &beta, out_f32, p.c, out_f32, p.c, &p.algo,
                       cublas_ws.ptr, cublas_ws.count, ctx.stream);
    return st == CUBLAS_STATUS_SUCCESS;
  }

  bool try_run_cublas_lt_nvfp4_to_f32(const DevProj& proj, const std::uint8_t* x_fp4, float* out_f32, int m,
                                      float alpha) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    if (!proj.nvfp4_cublas_tc || proj.nvfp4_desc == nullptr) return false;
    const int out_f = proj.out_features;
    const int in_f = proj.in_features;
    if ((in_f & 63) != 0 || (out_f & 127) != 0 || m <= 0) return false;
    ensure_cublas_lt();
    const std::uint64_t key = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(m)) << 40) |
                              (static_cast<std::uint64_t>(static_cast<std::uint32_t>(out_f)) << 20) |
                              static_cast<std::uint64_t>(static_cast<std::uint32_t>(in_f));
    auto it = lt_nvfp4_plans.find(key);
    if (it == lt_nvfp4_plans.end()) {
      LtNvfp4Plan p;
      cublasLtMatmulPreference_t pref = nullptr;
      auto cleanup = [&]() {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (p.c) cublasLtMatrixLayoutDestroy(p.c);
        if (p.b) cublasLtMatrixLayoutDestroy(p.b);
        if (p.a) cublasLtMatrixLayoutDestroy(p.a);
        p = LtNvfp4Plan{};
      };
      const std::size_t ws_bytes = cublas_ws.count;
      cublasLtMatmulHeuristicResult_t heurs[8]{};
      int found = 0;
      const bool ok =
          cublasLtMatrixLayoutCreate(&p.a, CUDA_R_4F_E2M1, in_f, out_f, in_f) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatrixLayoutCreate(&p.b, CUDA_R_4F_E2M1, in_f, m, in_f) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatrixLayoutCreate(&p.c, CUDA_R_32F, out_f, m, out_f) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes,
                                               sizeof(ws_bytes)) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatmulAlgoGetHeuristic(cublas_lt, proj.nvfp4_desc, p.a, p.b, p.c, p.c, pref, 8, heurs, &found) ==
              CUBLAS_STATUS_SUCCESS &&
          found > 0;
      if (pref) cublasLtMatmulPreferenceDestroy(pref);
      pref = nullptr;
      if (ok) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        const bool capturing = (cudaStreamIsCapturing(ctx.stream, &cap_st) == cudaSuccess &&
                                cap_st != cudaStreamCaptureStatusNone);
        const float beta0 = 0.0f;
        bool picked = false;
        if (!capturing && found > 1) {
          float best_ms = 1e9f;
          cudaEvent_t e0 = nullptr, e1 = nullptr;
          if (cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess) {
            for (int i = 0; i < found; ++i) {
              if (heurs[i].state != CUBLAS_STATUS_SUCCESS) continue;
              if (cublasLtMatmul(cublas_lt, proj.nvfp4_desc, &alpha, proj.w_u8, p.a, x_fp4, p.b, &beta0, out_f32, p.c,
                                 out_f32, p.c, &heurs[i].algo, cublas_ws.ptr, cublas_ws.count,
                                 ctx.stream) != CUBLAS_STATUS_SUCCESS) {
                continue;
              }
              if (cudaStreamSynchronize(ctx.stream) != cudaSuccess) {
                (void)cudaGetLastError();
                continue;
              }
              cudaEventRecord(e0, ctx.stream);
              for (int it_b = 0; it_b < 3; ++it_b) {
                (void)cublasLtMatmul(cublas_lt, proj.nvfp4_desc, &alpha, proj.w_u8, p.a, x_fp4, p.b, &beta0, out_f32,
                                     p.c, out_f32, p.c, &heurs[i].algo, cublas_ws.ptr, cublas_ws.count, ctx.stream);
              }
              cudaEventRecord(e1, ctx.stream);
              if (cudaEventSynchronize(e1) != cudaSuccess) {
                (void)cudaGetLastError();
                continue;
              }
              float ms = 1e9f;
              if (cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess && ms < best_ms) {
                best_ms = ms;
                p.algo = heurs[i].algo;
                picked = true;
              }
            }
          }
          if (e0) (void)cudaEventDestroy(e0);
          if (e1) (void)cudaEventDestroy(e1);
        }
        if (!picked) {
          for (int i = 0; i < found; ++i) {
            if (heurs[i].state == CUBLAS_STATUS_SUCCESS) {
              p.algo = heurs[i].algo;
              picked = true;
              break;
            }
          }
        }
        if (picked) {
          p.supported = true;
        } else {
          cleanup();
        }
      } else {
        cleanup();
      }
      try {
        it = lt_nvfp4_plans.emplace(key, p).first;
      } catch (...) {
        cleanup();
        throw;
      }
    }
    const LtNvfp4Plan& p = it->second;
    if (!p.supported) return false;
    const float beta = 0.0f;
    const cublasStatus_t st =
        cublasLtMatmul(cublas_lt, proj.nvfp4_desc, &alpha, proj.w_u8, p.a, x_fp4, p.b, &beta, out_f32, p.c, out_f32,
                       p.c, &p.algo, cublas_ws.ptr, cublas_ws.count, ctx.stream);
    return st == CUBLAS_STATUS_SUCCESS;
#else
    (void)proj; (void)x_fp4; (void)out_f32; (void)m; (void)alpha;
    return false;
#endif
  }

  void tc_sm120_run_with_produced(const DevProj& p, int m, float gain, float* out) {
    const bool is_cal_fp8 = (p.tc_sm120_plan.kind == Qwen38Sm120TcKind::TargetCalFp8E4m3);
    const bool is_fp4 = (p.quant == Qwen38LinearQuantKind::Nvfp4);
    qwen38_tc_sm120_project(is_cal_fp8 ? tc_x_e4m3.ptr : nullptr, is_cal_fp8 ? nullptr : tc_x_f16.ptr, tc_inv_f32.ptr,
                            p.w_u8, p.w_scales, gain, nullptr, out, tc_partial_f32.ptr, tc_partial_f32.count, m,
                            p.out_features, p.in_features, p.tc_sm120_plan, ctx.stream);
    if (is_fp4) ++tc_sm120_nvfp4_calls;
    else ++tc_sm120_fp8_calls;
  }

  void tc_sm120_proj_single(const DevProj& p, const float* x, int m, float* out, bool reuse_cached_x = false) {
    const float eff_scale =
        (p.tc_sm120_plan.kind == Qwen38Sm120TcKind::TargetCalFp8E4m3) ? p.input_scale : 0.0f;
    const bool hit = reuse_cached_x && (tc_sm120_x_cached_src == x) && (tc_sm120_x_cached_m == m) &&
                     (tc_sm120_x_cached_k == p.in_features) && (tc_sm120_x_cached_kind == p.tc_sm120_plan.kind) &&
                     (tc_sm120_x_cached_scale == eff_scale);
    if (p.tc_sm120_plan.kind == Qwen38Sm120TcKind::TargetCalFp8E4m3) {
      if (!hit) {
        qwen38_tc_sm120_produce_e4m3(x, tc_x_e4m3.ptr, tc_inv_f32.ptr, m, p.in_features, p.input_scale, ctx.stream);
        tc_sm120_x_cached_src = x;
        tc_sm120_x_cached_m = m;
        tc_sm120_x_cached_k = p.in_features;
        tc_sm120_x_cached_kind = p.tc_sm120_plan.kind;
        tc_sm120_x_cached_scale = eff_scale;
      }
      tc_sm120_run_with_produced(p, m, p.input_scale * p.weight_scale, out);
    } else {
      const float gain = (p.quant == Qwen38LinearQuantKind::Nvfp4) ? p.weight_scale_2 : p.weight_scale;
      if (!hit) {
        qwen38_tc_sm120_produce_f16(x, tc_x_f16.ptr, tc_inv_f32.ptr, m, p.in_features, ctx.stream);
        tc_sm120_x_cached_src = x;
        tc_sm120_x_cached_m = m;
        tc_sm120_x_cached_k = p.in_features;
        tc_sm120_x_cached_kind = p.tc_sm120_plan.kind;
        tc_sm120_x_cached_scale = eff_scale;
      }
      tc_sm120_run_with_produced(p, m, gain, out);
    }
  }

  void proj_forward_pair_f32(const DevProj& pa, const DevProj& pb, const float* x, int m, float* out_a, float* out_b,
                             bool reuse_cached_x_bf16 = false) {
    if (m <= 0) throw std::invalid_argument("proj_forward_pair_f32 m <= 0");
    if (opts.use_fused_in_proj_ba && !(opts.use_tc_prefill && cublas_bf16_supported && m >= 16) && !pa.tc_sm120 &&
        !pb.tc_sm120 && pa.quant == Qwen38LinearQuantKind::Bf16 && pb.quant == Qwen38LinearQuantKind::Bf16 &&
        pa.in_features == pb.in_features
#if defined(INGINE_HAS_SHIFTER_QUANT)
        && pa.shq_plan == nullptr && pb.shq_plan == nullptr
#endif
        && !pa.p1_3bpw_active && !pb.p1_3bpw_active
    ) {
      tc_x_cached_src = nullptr;
      tc_x_fp8_cached_src = nullptr;
      tc_sm120_x_cached_src = nullptr;
      qwen38_cuda_bf16_linear_pair_f32_batched(x, pa.w_bf16, pb.w_bf16, m, pa.out_features, pb.out_features,
                                               pa.in_features, out_a, out_b, ctx.stream);
      return;
    }
    proj_forward_f32(pa, x, m, out_a, reuse_cached_x_bf16);
    proj_forward_f32(pb, x, m, out_b, true);
  }

  void run_gdn_conv_prefill(const float* x_seq, const float* conv_weight, int seq_len, int conv_dim, int kernel_size,
                            float* conv_state, float* out_seq) {
    if (opts.use_gdn_conv_ring && kernel_size >= 2 && kernel_size <= 8) {
      qwen38_cuda_causal_conv1d_silu_ring_prefill_f32(x_seq, conv_weight, seq_len, conv_dim, kernel_size, conv_state,
                                                      out_seq, ctx.stream);
    } else {
      qwen38_cuda_causal_conv1d_silu_prefill_f32(x_seq, conv_weight, seq_len, conv_dim, kernel_size, conv_state,
                                                 out_seq, ctx.stream);
    }
  }

  void run_nvfp4_swizzled_fallback_f32(const DevProj& p, int m, float* out) {
    // Zero-allocation, stream-ordered W4A4 CUDA fallback consuming already-quantized NVFP4 activations
    // and 128x4 swizzled scales directly (preserves quantized-activation numerics & CUDA graph capture).
    qwen38_cuda_nvfp4_swizzled_w4a4_linear_f32(tc_x_nvfp4.ptr, tc_x_nvfp4_sf.ptr, p.w_u8, p.w_scales,
                                               p.weight_scale_2 * p.input_scale, m, p.out_features, p.in_features, out,
                                               ctx.stream);
  }

  void proj_forward_f32(const DevProj& p, const float* x, int m, float* out, bool reuse_cached_x_bf16 = false) {
    if (m <= 0) throw std::invalid_argument("proj_forward_f32 m <= 0");
    if (!reuse_cached_x_bf16) {
      tc_x_cached_src = nullptr;
      tc_x_fp8_cached_src = nullptr;
      tc_x_nvfp4_cached_src = nullptr;
      tc_sm120_x_cached_src = nullptr;
      p1_wht_cached_src = nullptr;
    }
#if defined(INGINE_HAS_SHIFTER_QUANT)
    if (p.shq_plan != nullptr) {
      tc_x_cached_src = nullptr; tc_x_fp8_cached_src = nullptr; tc_x_nvfp4_cached_src = nullptr;
      tc_sm120_x_cached_src = nullptr;
      shq_status st = SHQ_OK;
      if (p.shq_phased) {
        const shq_activation act = (m >= 16) ? SHQ_ACTIVATION_A4 : SHQ_ACTIVATION_A8;
        st = shq_cuda_run_for(p.shq_plan, act, x, SHQ_F32, static_cast<std::size_t>(m), out, shq_ws, shq_ws_bytes,
                              ctx.stream);
      } else {
        st = shq_cuda_run(p.shq_plan, x, SHQ_F32, static_cast<std::size_t>(m), out, shq_ws, shq_ws_bytes, ctx.stream);
      }
      if (st != SHQ_OK) {
        throw std::runtime_error(std::string("Qwen38DenseBackend: shq_cuda_run failed: ") + shq_status_string(st));
      }
      return;
    }
#endif
    if (p.p1_3bpw_active) {
      tc_x_fp8_cached_src = nullptr;
      tc_x_nvfp4_cached_src = nullptr;
      tc_sm120_x_cached_src = nullptr;
      const float* x_use = x;
      if (p.p1_wht64) {
        const std::size_t x_elems = static_cast<std::size_t>(m) * static_cast<std::size_t>(p.in_features);
        if (p1_x_wht_f32.count < x_elems) {
          p1_x_wht_f32.allocate(x_elems);
          p1_wht_cached_src = nullptr;
        }
        const bool hit_wht = reuse_cached_x_bf16 && (p1_wht_cached_src == x) && (p1_wht_cached_m == m) &&
                             (p1_wht_cached_k == p.in_features);
        if (!hit_wht) {
          const cudaError_t we = ingine::kernels::dense::launch_wht64_f32(
              x, p1_x_wht_f32.ptr, m, p.in_features, true, ctx.stream);
          if (we != cudaSuccess) {
            throw std::runtime_error(std::string("Qwen38DenseBackend: launch_wht64_f32 failed: ") +
                                     cudaGetErrorString(we));
          }
          p1_wht_cached_src = x;
          p1_wht_cached_m = m;
          p1_wht_cached_k = p.in_features;
        }
        x_use = p1_x_wht_f32.ptr;
      }
      const int gemv_cap = std::clamp(p1_3bpw_stats.fused_gemv_max_m, 1, 8);
      if (m <= gemv_cap) {
        tc_x_cached_src = nullptr;
        const cudaError_t ge = ingine::kernels::dense::launch_gemv_3bpw_f32(
            x_use, p.p1_wpack, p.p1_wscale, p1_cb_h2.ptr, out, m, p.out_features, p.in_features, ctx.stream);
        if (ge != cudaSuccess) {
          throw std::runtime_error(std::string("Qwen38DenseBackend: launch_gemv_3bpw_f32 failed: ") +
                                   cudaGetErrorString(ge));
        }
        return;
      }
      if (cublas_bf16_supported) {
        const std::size_t x_elems = static_cast<std::size_t>(m) * static_cast<std::size_t>(p.in_features);
        if (tc_x_bf16.count < x_elems) {
          tc_x_bf16.allocate(x_elems);
          tc_x_cached_src = nullptr;
        }
        const bool hit_x_bf16 = reuse_cached_x_bf16 && (tc_x_cached_src == x_use) && (tc_x_cached_m == m) &&
                                (tc_x_cached_k == p.in_features) && (tc_x_cached_scale == 0.0f);
        if (!hit_x_bf16) {
          qwen38_cuda_f32_to_bf16(x_use, tc_x_bf16.ptr, x_elems, ctx.stream);
          tc_x_cached_src = x_use;
          tc_x_cached_m = m;
          tc_x_cached_k = p.in_features;
          tc_x_cached_scale = 0.0f;
        }
        const std::size_t w_elems =
            static_cast<std::size_t>(p.out_features) * static_cast<std::size_t>(p.in_features);
        if (tc_w_bf16.count < w_elems) tc_w_bf16.allocate(w_elems);
        const cudaError_t de = ingine::kernels::dense::launch_dequant_3bpw_half2_to_bf16(
            p.p1_wpack, p.p1_wscale, p1_cb_h2.ptr, tc_w_bf16.ptr, p.out_features, p.in_features, ctx.stream);
        if (de != cudaSuccess) {
          throw std::runtime_error(std::string("Qwen38DenseBackend: launch_dequant_3bpw_half2_to_bf16 failed: ") +
                                   cudaGetErrorString(de));
        }
        run_cublas_lt_bf16_to_f32(tc_w_bf16.ptr, tc_x_bf16.ptr, out, m, p.out_features, p.in_features, 1.0f);
        return;
      }
      tc_x_cached_src = nullptr;
      for (int r0 = 0; r0 < m; r0 += 8) {
        const int chunk = std::min(8, m - r0);
        const cudaError_t ge = ingine::kernels::dense::launch_gemv_3bpw_f32(
            x_use + static_cast<std::size_t>(r0) * static_cast<std::size_t>(p.in_features),
            p.p1_wpack, p.p1_wscale, p1_cb_h2.ptr,
            out + static_cast<std::size_t>(r0) * static_cast<std::size_t>(p.out_features),
            chunk, p.out_features, p.in_features, ctx.stream);
        if (ge != cudaSuccess) {
          throw std::runtime_error(std::string("Qwen38DenseBackend: launch_gemv_3bpw_f32 chunk failed: ") +
                                   cudaGetErrorString(ge));
        }
      }
      return;
    }
    if (p.nvfp4_cublas_tc && p.nvfp4_desc != nullptr && p.input_scale > 0.0f) {
      const std::size_t x_fp4_bytes =
          static_cast<std::size_t>(m) * static_cast<std::size_t>(p.in_features >> 1);
      const std::size_t x_sf_bytes = qwen38_nvfp4_swizzled_sf_bytes(m, p.in_features);
      if (tc_x_nvfp4.count < x_fp4_bytes) {
        tc_x_nvfp4.allocate(x_fp4_bytes);
        tc_x_nvfp4_cached_src = nullptr;
      }
      if (tc_x_nvfp4_sf.count < x_sf_bytes) {
        throw std::runtime_error("Qwen38DenseBackend: tc_x_nvfp4_sf buffer under-allocated");
      }
      const bool hit_nvfp4_x = reuse_cached_x_bf16 && (tc_x_nvfp4_cached_src == x) && (tc_x_nvfp4_cached_m == m) &&
                               (tc_x_nvfp4_cached_k == p.in_features) && (tc_x_nvfp4_cached_scale == p.input_scale);
      if (!hit_nvfp4_x) {
        qwen38_cuda_quant_f32_to_nvfp4_swizzled(x, tc_x_nvfp4.ptr, tc_x_nvfp4_sf.ptr, m, p.in_features, p.input_scale,
                                                ctx.stream);
        tc_x_nvfp4_cached_src = x;
        tc_x_nvfp4_cached_m = m;
        tc_x_nvfp4_cached_k = p.in_features;
        tc_x_nvfp4_cached_scale = p.input_scale;
      }
      if (!try_run_cublas_lt_nvfp4_to_f32(p, tc_x_nvfp4.ptr, out, m, p.weight_scale_2 * p.input_scale)) {
        run_nvfp4_swizzled_fallback_f32(p, m, out);
      }
      return;
    }
    const bool fp8_tc_m_ok =
        (m >= 16 && (m & 15) == 0) || (use_fp8_decode_tc && m >= 1 && m < 16 && !p.tc_sm120);
    if (opts.use_tc_prefill && opts.use_fp8_prefill && cublas_fp8_supported && fp8_tc_m_ok &&
        p.quant == Qwen38LinearQuantKind::Fp8E4M3 && opts.use_calibrated_fp8 && p.input_scale > 0.0f &&
        (!p.tc_sm120 || p.tc_sm120_plan.kind == Qwen38Sm120TcKind::TargetCalFp8E4m3) &&
        (p.in_features & 63) == 0 && (p.out_features & 15) == 0) {
      const std::size_t x_elems = static_cast<std::size_t>(m) * static_cast<std::size_t>(p.in_features);
      if (tc_x_e4m3.count < x_elems) {
        tc_x_e4m3.allocate(x_elems);
        tc_x_fp8_cached_src = nullptr;
      }
      if (tc_inv_f32.count < static_cast<std::size_t>(m)) {
        tc_inv_f32.allocate(static_cast<std::size_t>(m));
      }
      const bool hit_fp8_x = reuse_cached_x_bf16 && (tc_x_fp8_cached_src == x) && (tc_x_fp8_cached_m == m) &&
                             (tc_x_fp8_cached_k == p.in_features) && (tc_x_fp8_cached_scale == p.input_scale);
      if (!hit_fp8_x) {
        qwen38_tc_sm120_produce_e4m3(x, tc_x_e4m3.ptr, tc_inv_f32.ptr, m, p.in_features, p.input_scale, ctx.stream);
        tc_x_fp8_cached_src = x;
        tc_x_fp8_cached_m = m;
        tc_x_fp8_cached_k = p.in_features;
        tc_x_fp8_cached_scale = p.input_scale;
      }
      const std::uint8_t* w_e4m3 = p.w_u8;
      if (p.tc_sm120) {
        const std::size_t w_elems =
            static_cast<std::size_t>(p.out_features) * static_cast<std::size_t>(p.in_features);
        const std::size_t need_bf16 = (w_elems + 1u) >> 1;
        if (tc_w_bf16.count < need_bf16) tc_w_bf16.allocate(need_bf16);
        auto* dst_u8 = reinterpret_cast<std::uint8_t*>(tc_w_bf16.ptr);
        qwen38_tc_sm120_unpack_fp8_to_rowmajor(p.w_u8, p.out_features, p.in_features, dst_u8, ctx.stream);
        w_e4m3 = dst_u8;
      }
      if (try_run_cublas_lt_fp8_to_f32(w_e4m3, tc_x_e4m3.ptr, out, m, p.out_features, p.in_features,
                                       p.input_scale * p.weight_scale)) {
        return;
      }
    }
    if (opts.use_tc_prefill && cublas_bf16_supported && m >= 16) {
      const std::size_t x_elems = static_cast<std::size_t>(m) * static_cast<std::size_t>(p.in_features);
      const float eff_in_scale =
          (p.quant == Qwen38LinearQuantKind::Fp8E4M3 && opts.use_calibrated_fp8 && p.input_scale > 0.0f)
              ? p.input_scale
              : 0.0f;
      if (tc_x_bf16.count < x_elems) {
        tc_x_bf16.allocate(x_elems);
        tc_x_cached_src = nullptr; tc_x_fp8_cached_src = nullptr;
      }
      const bool hit_x_cache = reuse_cached_x_bf16 && (tc_x_cached_src == x) && (tc_x_cached_m == m) &&
                               (tc_x_cached_k == p.in_features) && (tc_x_cached_scale == eff_in_scale);
      if (!hit_x_cache) {
        const float* x_use = x;
        if (eff_in_scale > 0.0f) {
          if (x_elems > act_quant_scratch.count) throw std::runtime_error("act_quant_scratch overflow");
          qwen38_cuda_quant_fp8_act_f32(x, eff_in_scale, x_elems, act_quant_scratch.ptr, ctx.stream);
          x_use = act_quant_scratch.ptr;
        }
        qwen38_cuda_f32_to_bf16(x_use, tc_x_bf16.ptr, x_elems, ctx.stream);
        tc_x_cached_src = x;
        tc_x_cached_m = m;
        tc_x_cached_k = p.in_features;
        tc_x_cached_scale = eff_in_scale;
      }

      const __nv_bfloat16* w_bf16 = nullptr;
      float alpha = 1.0f;
      const std::size_t w_elems =
          static_cast<std::size_t>(p.out_features) * static_cast<std::size_t>(p.in_features);
      if (p.quant == Qwen38LinearQuantKind::Bf16) {
        w_bf16 = p.w_bf16;
        alpha = 1.0f;
      } else {
        if (tc_w_bf16.count < w_elems) tc_w_bf16.allocate(w_elems);
        w_bf16 = tc_w_bf16.ptr;
        if (p.quant == Qwen38LinearQuantKind::Fp8E4M3) {
          if (p.tc_sm120) {
            if (p.tc_sm120_plan.kind != Qwen38Sm120TcKind::TargetCalFp8E4m3) {
              throw std::logic_error("proj_forward_f32: unexpected sm_120a FP8 layout kind for BF16 prefill");
            }
            qwen38_tc_sm120_dequant_fp8_to_bf16(p.w_u8, p.out_features, p.in_features, tc_w_bf16.ptr, ctx.stream);
          } else {
            qwen38_cuda_dequant_fp8_to_bf16(p.w_u8, p.out_features, p.in_features, tc_w_bf16.ptr, ctx.stream);
          }
          alpha = p.weight_scale;
        } else if (p.quant == Qwen38LinearQuantKind::Atlas3) {
          qwen38_cuda_dequant_atlas3_to_bf16(p.w_u8, p.w_scales, p.out_features, p.in_features, tc_w_bf16.ptr,
                                             ctx.stream);
          alpha = p.weight_scale_2;
        } else if (p.quant == Qwen38LinearQuantKind::Atlas2) {
          qwen38_cuda_dequant_atlas2_to_bf16(p.w_u8, p.w_scales, p.out_features, p.in_features, tc_w_bf16.ptr,
                                             ctx.stream);
          alpha = p.weight_scale_2;
        } else {
          if (p.tc_sm120) {
            if (p.tc_sm120_plan.kind != Qwen38Sm120TcKind::TargetNvfp4W4a16) {
              throw std::logic_error("proj_forward_f32: unexpected sm_120a NVFP4 layout kind for BF16 prefill");
            }
            qwen38_tc_sm120_dequant_nvfp4_to_bf16(p.w_u8, p.w_scales, p.out_features, p.in_features, tc_w_bf16.ptr,
                                                  ctx.stream);
          } else {
            qwen38_cuda_dequant_nvfp4_to_bf16(p.w_u8, p.w_scales, p.out_features, p.in_features, tc_w_bf16.ptr,
                                              ctx.stream);
          }
          alpha = p.weight_scale_2;
        }
      }
      run_cublas_lt_bf16_to_f32(w_bf16, tc_x_bf16.ptr, out, m, p.out_features, p.in_features, alpha);
      return;
    }
    tc_x_cached_src = nullptr; tc_x_fp8_cached_src = nullptr;
    if (p.tc_sm120) {
      tc_sm120_proj_single(p, x, m, out, reuse_cached_x_bf16);
      return;
    }
    tc_sm120_x_cached_src = nullptr;

    if (p.quant == Qwen38LinearQuantKind::Bf16) {
      qwen38_cuda_bf16_linear_f32_batched(x, p.w_bf16, m, p.out_features, p.in_features, out, ctx.stream);
    } else if (p.quant == Qwen38LinearQuantKind::Fp8E4M3) {
      const float* x_use = x;
      if (opts.use_calibrated_fp8 && p.input_scale > 0.0f) {
        const std::size_t x_elems = static_cast<std::size_t>(m) * static_cast<std::size_t>(p.in_features);
        if (x_elems > act_quant_scratch.count) throw std::runtime_error("act_quant_scratch overflow");
        qwen38_cuda_quant_fp8_act_f32(x, p.input_scale, x_elems, act_quant_scratch.ptr, ctx.stream);
        x_use = act_quant_scratch.ptr;
      }
      qwen38_cuda_fp8_linear_f32_batched(x_use, p.w_u8, p.weight_scale, 0.0f, m, p.out_features, p.in_features, out,
                                         ctx.stream);
    } else if (p.quant == Qwen38LinearQuantKind::Atlas3) {
      qwen38_cuda_atlas3_linear_f32_batched(x, p.w_u8, p.w_scales, p.weight_scale_2, m, p.out_features, p.in_features,
                                            out, ctx.stream);
    } else if (p.quant == Qwen38LinearQuantKind::Atlas2) {
      qwen38_cuda_atlas2_linear_f32_batched(x, p.w_u8, p.w_scales, p.weight_scale_2, m, p.out_features, p.in_features,
                                            out, ctx.stream);
    } else {
      qwen38_cuda_nvfp4_linear_f32_batched(x, p.w_u8, p.w_scales, p.weight_scale_2, m, p.out_features, p.in_features,
                                           out, ctx.stream);
    }
  }

  bool lm_head_forward_m1_checked(const float* x, float* out_f32) noexcept {
    const DevProj& p = lm_head;
    if (p.nvfp4_cublas_tc || p.tc_sm120) return false;
    cudaError_t err = cudaErrorNotSupported;
    if (p.quant == Qwen38LinearQuantKind::Bf16) {
      err = qwen38_cuda_bf16_linear_f32_m1_checked(x, p.w_bf16, p.out_features, p.in_features, out_f32, ctx.stream);
    } else if (p.quant == Qwen38LinearQuantKind::Fp8E4M3) {
      err = qwen38_cuda_fp8_linear_f32_m1_checked(x, p.w_u8, p.weight_scale, 0.0f, p.out_features, p.in_features,
                                                  out_f32, ctx.stream);
    } else if (p.quant == Qwen38LinearQuantKind::Nvfp4) {
      err = qwen38_cuda_nvfp4_linear_f32_m1_checked(x, p.w_u8, p.w_scales, p.weight_scale_2, p.out_features,
                                                    p.in_features, out_f32, ctx.stream);
    }
    if (err != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    return true;
  }

  void lm_head_forward_f32(const float* x, int m, float* out_f32) {
    const DevProj& p = lm_head;
    if (m <= 0) throw std::invalid_argument("lm_head_forward_f32 m <= 0");
    if (p.nvfp4_cublas_tc && p.nvfp4_desc != nullptr && p.input_scale > 0.0f) {
      const std::size_t x_fp4_bytes =
          static_cast<std::size_t>(m) * static_cast<std::size_t>(p.in_features >> 1);
      const std::size_t x_sf_bytes = qwen38_nvfp4_swizzled_sf_bytes(m, p.in_features);
      if (tc_x_nvfp4.count < x_fp4_bytes) {
        tc_x_nvfp4.allocate(x_fp4_bytes);
      }
      if (tc_x_nvfp4_sf.count < x_sf_bytes) {
        throw std::runtime_error("Qwen38DenseBackend: tc_x_nvfp4_sf buffer under-allocated in lm_head");
      }
      tc_x_nvfp4_cached_src = nullptr;
      qwen38_cuda_quant_f32_to_nvfp4_swizzled(x, tc_x_nvfp4.ptr, tc_x_nvfp4_sf.ptr, m, p.in_features, p.input_scale,
                                              ctx.stream);
      if (!try_run_cublas_lt_nvfp4_to_f32(p, tc_x_nvfp4.ptr, out_f32, m, p.weight_scale_2 * p.input_scale)) {
        run_nvfp4_swizzled_fallback_f32(p, m, out_f32);
      }
      return;
    }
    if (p.tc_sm120) {
      tc_sm120_proj_single(p, x, m, out_f32);
      return;
    }
    if (p.quant == Qwen38LinearQuantKind::Bf16) {
      qwen38_cuda_bf16_linear_f32_batched(x, p.w_bf16, m, p.out_features, p.in_features, out_f32, ctx.stream);
    } else if (p.quant == Qwen38LinearQuantKind::Fp8E4M3) {
      qwen38_cuda_fp8_linear_f32_batched(x, p.w_u8, p.weight_scale, 0.0f, m, p.out_features, p.in_features, out_f32,
                                         ctx.stream);
    } else if (p.quant == Qwen38LinearQuantKind::Nvfp4) {
      qwen38_cuda_nvfp4_linear_f32_batched(x, p.w_u8, p.w_scales, p.weight_scale_2, m, p.out_features, p.in_features,
                                           out_f32, ctx.stream);
    } else if (p.quant == Qwen38LinearQuantKind::Atlas3) {
      qwen38_cuda_atlas3_linear_f32_batched(x, p.w_u8, p.w_scales, p.weight_scale_2, m, p.out_features, p.in_features,
                                            out_f32, ctx.stream);
    } else if (p.quant == Qwen38LinearQuantKind::Atlas2) {
      qwen38_cuda_atlas2_linear_f32_batched(x, p.w_u8, p.w_scales, p.weight_scale_2, m, p.out_features, p.in_features,
                                            out_f32, ctx.stream);
    } else {
      throw std::invalid_argument("unsupported lm_head quant");
    }
  }

  void forward_range(Qwen38DenseSession& sess, std::span<const std::int32_t> token_ids,
                     std::span<const int> sorted_capture_positions, bool use_chunk_prefill,
                     const ingine::model::LogitCallback& on_logits, double* prefill_ms_out,
                     std::span<const std::uint8_t> token_mask = {}, bool capture_tip_logits = true,
                     bool record_verify_step_snaps = false) {
    ctx.bind_to_current_thread();
    const auto& c = manifest.config;
    const int S = static_cast<int>(token_ids.size());
    const int H = c.hidden_size;
    const int I = c.intermediate_size;
    const int V = c.vocab_size;
    const int pos_start = static_cast<int>(sess.committed_tokens().size());
    if (!token_mask.empty() && token_mask.size() != token_ids.size()) {
      throw std::invalid_argument("forward_range token_mask length mismatch");
    }
    if (session_needs_reset(*sess.state_)) {
      throw std::logic_error("Qwen38DenseBackend::forward_range: session requires reset() after prior failure");
    }
    if (S == 0) return;
    if (pos_start + S > opts.max_ctx) {
      throw std::invalid_argument("Qwen38DenseBackend sequence exceeds max_ctx");
    }

    const int step_cap = use_chunk_prefill ? opts.prefill_chunk : 1;
    std::size_t cap_idx = 0;
    while (cap_idx < sorted_capture_positions.size() && sorted_capture_positions[cap_idx] < pos_start) {
      ++cap_idx;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const int cd = c.linear_conv_dim();
    const int nhv = c.linear_num_value_heads;
    const int nkh = c.linear_num_key_heads;
    const int k_dim = c.linear_key_head_dim;
    const int v_dim = c.linear_value_head_dim;

    struct DensePrefillGuard {
      Impl* self = nullptr;
      Qwen38DenseSession::StateImpl* st = nullptr;
      bool armed = false;
      ~DensePrefillGuard() {
        if (!armed || !st) return;
        if (self) (void)self->try_sync_compute_stream_noexcept();
        st->needs_reset = true;
        st->checkpoints.clear();
        st->tip_logits.clear();
        st->tip_hidden_pos = -1;
        st->verify_snap.valid = false;
        st->verify_snap.token_count = 0;
        for (auto& qs : st->qsa_states) {
          if (qs) qs->set_valid_tokens(0);
        }
        st->index.reset(ingine::model::BackendStateIdentity{});
      }
    } prefill_guard{this, sess.state_.get(), false};

    auto prefill_memcpy_throwing = [&](void* dst, const void* src, std::size_t nbytes, cudaMemcpyKind kind,
                                       const char* what) {
      const cudaError_t err = cudaMemcpyAsync(dst, src, nbytes, kind, ctx.stream);
      if (err != cudaSuccess) {
        (void)cudaGetLastError();
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
      }
    };

    for (int off = 0; off < S; off += step_cap) {
      const int M = std::min(step_cap, S - off);
      const int global_pos = pos_start + off;
      auto staged_toks = std::make_shared<std::vector<std::int32_t>>(
          token_ids.begin() + off, token_ids.begin() + off + M);
      retain_host_buf_before_async(staged_toks);
      if (off == 0) {
        prefill_guard.armed = true;
        sess.state_->index.clear_tip_logits();
        sess.state_->tip_logits.clear();
        sess.state_->tip_hidden_pos = -1;
      }
      prefill_memcpy_throwing(token_ids_dev.ptr, staged_toks->data(),
                              static_cast<std::size_t>(M) * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                              "forward_range token H2D");
      if (embed_quant == Qwen38LinearQuantKind::Fp8E4M3) {
        qwen38_cuda_embed_lookup_fp8_f32(embed_u8, embed_scale, token_ids_dev.ptr, M, H, V, hidden.ptr, ctx.stream);
      } else if (embed_quant == Qwen38LinearQuantKind::Nvfp4) {
        qwen38_cuda_embed_lookup_nvfp4_f32(embed_u8, embed_scales, embed_scale, token_ids_dev.ptr, M, H, V, hidden.ptr,
                                           ctx.stream);
      } else {
        qwen38_cuda_embed_lookup_f32(embed_tokens, token_ids_dev.ptr, M, H, V, hidden.ptr, ctx.stream);
      }

      std::size_t lin_idx = 0;
      std::size_t full_idx = 0;
      for (std::size_t li = 0; li < layers.size(); ++li) {
        const auto& l = layers[li];
        qwen38_cuda_rmsnorm_zero_centered_f32(hidden.ptr, l.input_layernorm, c.rms_norm_eps, M, H, normed.ptr,
                                              ctx.stream);
        if (l.kind == Qwen38LayerKind::LinearAttention) {
          proj_forward_f32(l.in_proj_qkv, normed.ptr, M, qkv.ptr, false);
          proj_forward_f32(l.in_proj_z, normed.ptr, M, z_buf.ptr, true);
          proj_forward_pair_f32(l.in_proj_a, l.in_proj_b, normed.ptr, M, a_buf.ptr, b_buf.ptr, true);

          float* conv_st = sess.state_->conv_states[lin_idx].ptr;
          float* rec_st = sess.state_->rec_states[lin_idx].ptr;
          auto& vs = sess.state_->verify_snap;
          const bool save_steps = record_verify_step_snaps && (M >= 2) && (M - 1 <= vs.step_snap_slots) &&
                                  (lin_idx < vs.step_conv_snaps.size()) && (lin_idx < vs.step_rec_snaps.size());
          if (save_steps) {
            const std::size_t conv_elems = sess.state_->conv_states[lin_idx].count;
            for (int t = 0; t < M; ++t) {
              run_gdn_conv_prefill(qkv.ptr + static_cast<std::size_t>(t) * static_cast<std::size_t>(cd),
                                   l.conv1d_weight, 1, cd, c.linear_conv_kernel_dim, conv_st,
                                   conv_out.ptr + static_cast<std::size_t>(t) * static_cast<std::size_t>(cd));
              if (t + 1 < M) {
                prefill_memcpy_throwing(
                    vs.step_conv_snaps[lin_idx].ptr + static_cast<std::size_t>(t) * conv_elems, conv_st,
                    conv_elems * sizeof(float), cudaMemcpyDeviceToDevice, "forward_range verify step conv D2D");
              }
            }
            gdn_prefill_f32(conv_out.ptr, z_buf.ptr, a_buf.ptr, b_buf.ptr, l.a_log, l.dt_bias, l.linear_norm_weight,
                            c.rms_norm_eps, M, nkh, nhv, k_dim, v_dim, rec_st, core_out.ptr,
                            vs.step_rec_snaps[lin_idx].ptr);
          } else {
            run_gdn_conv_prefill(qkv.ptr, l.conv1d_weight, M, cd, c.linear_conv_kernel_dim, conv_st, conv_out.ptr);
            gdn_prefill_f32(conv_out.ptr, z_buf.ptr, a_buf.ptr, b_buf.ptr, l.a_log, l.dt_bias, l.linear_norm_weight,
                            c.rms_norm_eps, M, nkh, nhv, k_dim, v_dim, rec_st, core_out.ptr);
          }
          proj_forward_f32(l.out_proj, core_out.ptr, M, residual.ptr);
          ++lin_idx;
        } else {
          proj_forward_f32(l.q_proj, normed.ptr, M, q_gate.ptr, false);
          proj_forward_f32(l.k_proj, normed.ptr, M, k_raw.ptr, true);
          proj_forward_f32(l.v_proj, normed.ptr, M, v_raw.ptr, true);
          const bool qsa_layer_ready = (qsa_gpu != nullptr && full_idx < sess.state_->qsa_states.size() &&
                                        full_idx < qsa_full_layer_ids.size());
          const int eff_qsa_k = qsa_layer_ready ? effective_qsa_top_k() : 0;
          const bool run_qsa_sparse_decode =
              qsa_layer_ready && (M == 1) && (global_pos > 0) && (eff_qsa_k > 0) && ((global_pos + 1) > eff_qsa_k);
          if (run_qsa_sparse_decode) {
            const auto* lp = qsa_gpu->find_layer(qsa_full_layer_ids[full_idx]);
            auto& qst = *sess.state_->qsa_states[full_idx];
            ingine::qsa_cuda_decode_step_select(*lp, qst, normed.ptr, global_pos, c.rope_theta, eff_qsa_k,
                                                qsa_sink_tokens, qsa_local_tokens, ctx.stream);
            const int kv_len_cur = global_pos + 1;
            const int max_sel_blocks =
                (qsa_local_tokens == 0)
                    ? (std::max(1, eff_qsa_k / qsa_eff_block_size) + 1)
                    : std::max(1, (eff_qsa_k + qsa_eff_block_size - 1) / qsa_eff_block_size);
            ingine::qsa_cuda_full_attn_gated_sparse_decode_f32_kvbf16(
                q_gate.ptr, k_raw.ptr, v_raw.ptr, l.q_norm, l.k_norm, c.rms_norm_eps, c.rope_theta, global_pos,
                c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.rotary_dim,
                sess.state_->k_caches[full_idx].ptr, sess.state_->v_caches[full_idx].ptr, opts.max_ctx,
                qst.selected_blocks_dev(), qst.selected_count_dev(), max_sel_blocks, qsa_eff_block_size, q_tmp.ptr,
                gate_tmp.ptr, qsa_split_scratch.ptr, qsa_split_scratch.count, attn_out.ptr, c.attn_output_gate,
                ctx.stream);
            if (full_idx == 0) {
              qsa_stats.decode_steps += 1;
              qsa_stats.sparse_decode_steps += 1;
              qsa_stats.top_k_tokens = eff_qsa_k;
            }
            const int att_toks =
                (qsa_local_tokens == 0)
                    ? std::min(kv_len_cur, std::max(1, eff_qsa_k / qsa_eff_block_size) * qsa_eff_block_size +
                                               (kv_len_cur % qsa_eff_block_size))
                    : std::min(kv_len_cur, max_sel_blocks * qsa_eff_block_size);
            qsa_stats.attended_kv_tokens += static_cast<std::uint64_t>(att_toks);
            qsa_stats.dense_kv_tokens += static_cast<std::uint64_t>(kv_len_cur);
          } else {
            if (opts.kv_fp8) {
              qwen38_cuda_full_attn_gated_f32_kvfp8(
                  q_gate.ptr, k_raw.ptr, v_raw.ptr, l.q_norm, l.k_norm, c.rms_norm_eps, c.rope_theta, M, global_pos,
                  c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.rotary_dim,
                  sess.state_->k_caches_fp8[full_idx].ptr, sess.state_->v_caches_fp8[full_idx].ptr, opts.max_ctx,
                  q_tmp.ptr, gate_tmp.ptr, attn_out.ptr, ctx.stream, attn_split_scratch.ptr, attn_split_scratch.count,
                  opts.use_fast_attn, -1, nullptr, nullptr, opts.use_attn_tc ? &attn_tc_ctx : nullptr);
            } else if (p1_kvarn_policy.enabled &&
                       sess.state_->kvarn_mid_end > sess.state_->kvarn_mid_start &&
                       full_idx < sess.state_->kvarn_layers.size()) {
              const Qwen38KVarNLayerView kv_view = make_kvarn_layer_view(*sess.state_, full_idx);
              qwen38_cuda_full_attn_gated_f32_kvarn3(
                  q_gate.ptr, k_raw.ptr, v_raw.ptr, l.q_norm, l.k_norm, c.rms_norm_eps, c.rope_theta, M, global_pos,
                  c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.rotary_dim,
                  sess.state_->k_caches[full_idx].ptr, sess.state_->v_caches[full_idx].ptr, opts.max_ctx, kv_view,
                  q_tmp.ptr, gate_tmp.ptr, attn_out.ptr, ctx.stream, attn_split_scratch.ptr, attn_split_scratch.count,
                  -1);
            } else {
              qwen38_cuda_full_attn_gated_f32_kvbf16(
                  q_gate.ptr, k_raw.ptr, v_raw.ptr, l.q_norm, l.k_norm, c.rms_norm_eps, c.rope_theta, M, global_pos,
                  c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.rotary_dim,
                  sess.state_->k_caches[full_idx].ptr, sess.state_->v_caches[full_idx].ptr, opts.max_ctx, q_tmp.ptr,
                  gate_tmp.ptr, attn_out.ptr, ctx.stream, attn_split_scratch.ptr, attn_split_scratch.count,
                  opts.use_fast_attn, -1, nullptr, nullptr, opts.use_attn_tc ? &attn_tc_ctx : nullptr);
            }
            if (qsa_layer_ready) {
              // Always keep QSA sidecar token position aligned with dense state (even under top_k=0
              // dense fallback) so save_checkpoint() + truncate() never observe a shorter QSA tail.
              const auto* lp = qsa_gpu->find_layer(qsa_full_layer_ids[full_idx]);
              auto& qst = *sess.state_->qsa_states[full_idx];
              ingine::qsa_cuda_ingest_prefill_chunk(*lp, qst, normed.ptr, M, global_pos, c.rope_theta, ctx.stream);
              if (M == 1 && global_pos > 0) {
                if (full_idx == 0) {
                  qsa_stats.decode_steps += 1;
                  qsa_stats.dense_fallback_steps += 1;
                }
                qsa_stats.attended_kv_tokens += static_cast<std::uint64_t>(global_pos + 1);
                qsa_stats.dense_kv_tokens += static_cast<std::uint64_t>(global_pos + 1);
              }
            }
          }
          proj_forward_f32(l.o_proj, attn_out.ptr, M, residual.ptr);
          ++full_idx;
        }

        qwen38_cuda_add_residual_f32(hidden.ptr, residual.ptr, static_cast<std::size_t>(M * H), ctx.stream);
        qwen38_cuda_rmsnorm_zero_centered_f32(hidden.ptr, l.post_attention_layernorm, c.rms_norm_eps, M, H,
                                              normed.ptr, ctx.stream);
        proj_forward_f32(l.gate_proj, normed.ptr, M, mlp_gate.ptr, false);
        proj_forward_f32(l.up_proj, normed.ptr, M, mlp_up.ptr, true);
        if (l.down_proj.nvfp4_cublas_tc && l.down_proj.input_scale > 0.0f
#if defined(INGINE_HAS_SHIFTER_QUANT)
            && l.down_proj.shq_plan == nullptr
#endif
            && !l.down_proj.p1_3bpw_active
        ) {
          qwen38_cuda_swiglu_mul_to_nvfp4_swizzled(mlp_gate.ptr, mlp_up.ptr, tc_x_nvfp4.ptr, tc_x_nvfp4_sf.ptr, M, I,
                                                   l.down_proj.input_scale, ctx.stream);
          tc_x_nvfp4_cached_src = nullptr;
          tc_x_cached_src = nullptr;
          tc_x_fp8_cached_src = nullptr;
          tc_sm120_x_cached_src = nullptr;
          if (!try_run_cublas_lt_nvfp4_to_f32(l.down_proj, tc_x_nvfp4.ptr, residual.ptr, M,
                                              l.down_proj.weight_scale_2 * l.down_proj.input_scale)) {
            run_nvfp4_swizzled_fallback_f32(l.down_proj, M, residual.ptr);
          }
        } else {
        const bool fuse_down_bf16 =
            opts.use_tc_prefill && cublas_bf16_supported && M >= 16 &&
            (l.down_proj.quant != Qwen38LinearQuantKind::Fp8E4M3 || !opts.use_calibrated_fp8 ||
             l.down_proj.input_scale <= 0.0f)
#if defined(INGINE_HAS_SHIFTER_QUANT)
            && (l.down_proj.shq_plan == nullptr)
#endif
            && !l.down_proj.p1_3bpw_active
            ;
        if (fuse_down_bf16) {
          const std::size_t n_mi = static_cast<std::size_t>(M) * static_cast<std::size_t>(I);
          if (tc_x_bf16.count < n_mi) tc_x_bf16.allocate(n_mi);
          qwen38_cuda_swiglu_mul_to_bf16(mlp_gate.ptr, mlp_up.ptr, tc_x_bf16.ptr, n_mi, ctx.stream);
          tc_x_cached_src = mlp_gate.ptr;
          tc_x_cached_m = M;
          tc_x_cached_k = I;
          tc_x_cached_scale = 0.0f;
          tc_x_fp8_cached_src = nullptr;
          tc_sm120_x_cached_src = nullptr;
          proj_forward_f32(l.down_proj, mlp_gate.ptr, M, residual.ptr, true);
        } else {
          qwen38_cuda_swiglu_mul_f32(mlp_gate.ptr, mlp_up.ptr, mlp_gate.ptr, static_cast<std::size_t>(M * I),
                                     ctx.stream);
          proj_forward_f32(l.down_proj, mlp_gate.ptr, M, residual.ptr);
        }
        }
        qwen38_cuda_add_residual_f32(hidden.ptr, residual.ptr, static_cast<std::size_t>(M * H), ctx.stream);
      }

      std::vector<int> local_rows;
      std::vector<int> global_rows;
      std::vector<bool> emit_cb;
      const int tip_gp = pos_start + S - 1;
      while (cap_idx < sorted_capture_positions.size() && sorted_capture_positions[cap_idx] < global_pos + M) {
        const int gp = sorted_capture_positions[cap_idx];
        if (on_logits || gp == tip_gp) {
          local_rows.push_back(gp - global_pos);
          global_rows.push_back(gp);
          emit_cb.push_back(static_cast<bool>(on_logits));
        }
        ++cap_idx;
      }
      if (capture_tip_logits && (off + M == S) && (global_rows.empty() || global_rows.back() != tip_gp)) {
        local_rows.push_back(M - 1);
        global_rows.push_back(tip_gp);
        emit_cb.push_back(false);
      }

      if (!local_rows.empty()) {
        for (std::size_t b0 = 0; b0 < local_rows.size(); b0 += kLogitBatchMax) {
          const int bc = static_cast<int>(std::min<std::size_t>(kLogitBatchMax, local_rows.size() - b0));
          const float* x_cap = nullptr;
          if (bc == 1 && M == 1) {
            x_cap = hidden.ptr;
          } else {
            auto gather_stage = std::make_shared<std::vector<int>>(
                local_rows.begin() + static_cast<std::ptrdiff_t>(b0),
                local_rows.begin() + static_cast<std::ptrdiff_t>(b0 + static_cast<std::size_t>(bc)));
            retain_host_buf_before_async(gather_stage);
            prefill_memcpy_throwing(gather_rows_dev.ptr, gather_stage->data(),
                                    static_cast<std::size_t>(bc) * sizeof(int), cudaMemcpyHostToDevice,
                                    "forward_range gather_rows H2D");
            qwen38_cuda_gather_rows_f32(hidden.ptr, gather_rows_dev.ptr, bc, H, cap_hidden.ptr, ctx.stream);
            x_cap = cap_hidden.ptr;
          }
          qwen38_cuda_rmsnorm_zero_centered_f32(x_cap, final_norm, c.rms_norm_eps, bc, H, cap_normed.ptr, ctx.stream);
          lm_head_forward_f32(cap_normed.ptr, bc, logits_f32.ptr);
          const std::size_t copy_elems = static_cast<std::size_t>(bc) * static_cast<std::size_t>(V);
          auto cap_logits = std::make_shared<std::vector<float>>(copy_elems);
          retain_host_buf_before_async(cap_logits);
          prefill_memcpy_throwing(cap_logits->data(), logits_f32.ptr, copy_elems * sizeof(float),
                                  cudaMemcpyDeviceToHost, "forward_range capture logits D2H");
          if (!try_sync_compute_stream_noexcept()) {
            throw std::runtime_error("forward_range capture logits sync failed");
          }
          for (int r = 0; r < bc; ++r) {
            const std::size_t row_idx = b0 + static_cast<std::size_t>(r);
            const int gp = global_rows[row_idx];
            const std::span<const float> row_logits(
                cap_logits->data() + static_cast<std::size_t>(r) * V, static_cast<std::size_t>(V));
            if (gp == tip_gp) {
              sess.state_->tip_logits.assign(row_logits.begin(), row_logits.end());
              sess.state_->index.set_tip_logits(gp);
            }
            if (on_logits && emit_cb[row_idx]) {
              on_logits(ingine::model::LogitStep{gp, row_logits});
            }
          }
        }
      }

      const std::span<const std::uint8_t> mask_slice =
          token_mask.empty() ? std::span<const std::uint8_t>{} : token_mask.subspan(off, static_cast<std::size_t>(M));
      sess.state_->index.append_committed(token_ids.subspan(off, static_cast<std::size_t>(M)), mask_slice);
    }

    if (!try_sync_compute_stream_noexcept()) {
      throw std::runtime_error("forward_range final sync failed");
    }
    prefill_guard.armed = false;
    if (p1_kvarn_policy.enabled && !opts.kv_fp8 && !record_verify_step_snaps && capture_tip_logits) {
      maybe_compact_kvarn_kv(sess);
    }
    if (prefill_ms_out) {
      *prefill_ms_out += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
  }

  void forward_chunk_thermal(Qwen38DenseSession& sess, std::span<const std::int32_t> chunk, int physical_pos,
                             std::int64_t rope_pos, bool compute_last_logits, std::vector<float>* last_logits_out,
                             std::vector<std::vector<float>>* q_pre_rope_tap_out = nullptr,
                             std::size_t tap_row_offset = 0) {
    ctx.bind_to_current_thread();
    const auto& c = manifest.config;
    const int M = static_cast<int>(chunk.size());
    if (M <= 0 || M > opts.prefill_chunk) {
      throw std::invalid_argument("forward_chunk_thermal invalid chunk length");
    }
    if (physical_pos < 0 || physical_pos + M > opts.max_ctx) {
      throw std::invalid_argument("forward_chunk_thermal physical_pos + M exceeds max_ctx");
    }
    const int H = c.hidden_size;
    const int I = c.intermediate_size;
    const int V = c.vocab_size;
    const int cd = c.linear_conv_dim();
    const int nhv = c.linear_num_value_heads;
    const int nkh = c.linear_num_key_heads;
    const int k_dim = c.linear_key_head_dim;
    const int v_dim = c.linear_value_head_dim;
    const int attn_dim = c.num_attention_heads * c.head_dim;

    if (q_pre_rope_tap_out != nullptr) {
      const std::size_t need_q = static_cast<std::size_t>(M) * static_cast<std::size_t>(attn_dim);
      if (thermal_q_tap_tmp.count < need_q && !thermal_q_tap_tmp.try_allocate(need_q)) {
        throw std::runtime_error("forward_chunk_thermal q_tap VRAM allocation failed");
      }
    }

    // Stage token IDs in owned memory retained BEFORE async H2D so a caller's pinned span is never
    // read across an unverified async copy after an error.
    auto staged_tokens = std::make_shared<std::vector<std::int32_t>>(chunk.begin(), chunk.end());
    retain_host_buf_before_async(staged_tokens);
    const cudaError_t tok_h2d_err =
        cudaMemcpyAsync(token_ids_dev.ptr, staged_tokens->data(), static_cast<std::size_t>(M) * sizeof(std::int32_t),
                        cudaMemcpyHostToDevice, ctx.stream);
    if (tok_h2d_err != cudaSuccess) {
      (void)cudaGetLastError();
      throw std::runtime_error(std::string("forward_chunk_thermal token H2D failed: ") +
                               cudaGetErrorString(tok_h2d_err));
    }
    if (embed_quant == Qwen38LinearQuantKind::Fp8E4M3) {
      qwen38_cuda_embed_lookup_fp8_f32(embed_u8, embed_scale, token_ids_dev.ptr, M, H, V, hidden.ptr, ctx.stream);
    } else if (embed_quant == Qwen38LinearQuantKind::Nvfp4) {
      qwen38_cuda_embed_lookup_nvfp4_f32(embed_u8, embed_scales, embed_scale, token_ids_dev.ptr, M, H, V, hidden.ptr,
                                         ctx.stream);
    } else {
      qwen38_cuda_embed_lookup_f32(embed_tokens, token_ids_dev.ptr, M, H, V, hidden.ptr, ctx.stream);
    }

    std::size_t lin_idx = 0;
    std::size_t full_idx = 0;
    for (std::size_t li = 0; li < layers.size(); ++li) {
      const auto& l = layers[li];
      qwen38_cuda_rmsnorm_zero_centered_f32(hidden.ptr, l.input_layernorm, c.rms_norm_eps, M, H, normed.ptr,
                                            ctx.stream);
      if (l.kind == Qwen38LayerKind::LinearAttention) {
        proj_forward_f32(l.in_proj_qkv, normed.ptr, M, qkv.ptr, false);
        proj_forward_f32(l.in_proj_z, normed.ptr, M, z_buf.ptr, true);
        proj_forward_pair_f32(l.in_proj_a, l.in_proj_b, normed.ptr, M, a_buf.ptr, b_buf.ptr, true);

        float* conv_st = sess.state_->conv_states[lin_idx].ptr;
        float* rec_st = sess.state_->rec_states[lin_idx].ptr;
        run_gdn_conv_prefill(qkv.ptr, l.conv1d_weight, M, cd, c.linear_conv_kernel_dim, conv_st, conv_out.ptr);
        gdn_prefill_f32(conv_out.ptr, z_buf.ptr, a_buf.ptr, b_buf.ptr, l.a_log, l.dt_bias, l.linear_norm_weight,
                        c.rms_norm_eps, M, nkh, nhv, k_dim, v_dim, rec_st, core_out.ptr);
        proj_forward_f32(l.out_proj, core_out.ptr, M, residual.ptr);
        ++lin_idx;
      } else {
        proj_forward_f32(l.q_proj, normed.ptr, M, q_gate.ptr, false);
        proj_forward_f32(l.k_proj, normed.ptr, M, k_raw.ptr, true);
        proj_forward_f32(l.v_proj, normed.ptr, M, v_raw.ptr, true);
        float* q_tap_ptr = (q_pre_rope_tap_out != nullptr) ? thermal_q_tap_tmp.ptr : nullptr;
        if (opts.kv_fp8) {
          qwen38_cuda_full_attn_gated_f32_kvfp8(
              q_gate.ptr, k_raw.ptr, v_raw.ptr, l.q_norm, l.k_norm, c.rms_norm_eps, c.rope_theta, M, physical_pos,
              c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.rotary_dim,
              sess.state_->k_caches_fp8[full_idx].ptr, sess.state_->v_caches_fp8[full_idx].ptr, opts.max_ctx, q_tmp.ptr,
              gate_tmp.ptr, attn_out.ptr, ctx.stream, attn_split_scratch.ptr, attn_split_scratch.count,
              opts.use_fast_attn, rope_pos, q_tap_ptr, nullptr, opts.use_attn_tc ? &attn_tc_ctx : nullptr);
        } else {
          qwen38_cuda_full_attn_gated_f32_kvbf16(
              q_gate.ptr, k_raw.ptr, v_raw.ptr, l.q_norm, l.k_norm, c.rms_norm_eps, c.rope_theta, M, physical_pos,
              c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.rotary_dim,
              sess.state_->k_caches[full_idx].ptr, sess.state_->v_caches[full_idx].ptr, opts.max_ctx, q_tmp.ptr,
              gate_tmp.ptr, attn_out.ptr, ctx.stream, attn_split_scratch.ptr, attn_split_scratch.count,
              opts.use_fast_attn, rope_pos, q_tap_ptr, nullptr, opts.use_attn_tc ? &attn_tc_ctx : nullptr);
        }
        if (q_pre_rope_tap_out != nullptr) {
          const std::size_t copy_floats = static_cast<std::size_t>(M) * static_cast<std::size_t>(attn_dim);
          float* dst = (*q_pre_rope_tap_out)[full_idx].data() + tap_row_offset * static_cast<std::size_t>(attn_dim);
          const cudaError_t qerr =
              cudaMemcpyAsync(dst, thermal_q_tap_tmp.ptr, copy_floats * sizeof(float), cudaMemcpyDeviceToHost,
                              ctx.stream);
          if (qerr != cudaSuccess) {
            (void)cudaGetLastError();
            throw std::runtime_error(std::string("thermal q_tap D2H failed: ") + cudaGetErrorString(qerr));
          }
        }
        proj_forward_f32(l.o_proj, attn_out.ptr, M, residual.ptr);
        ++full_idx;
      }

      qwen38_cuda_add_residual_f32(hidden.ptr, residual.ptr, static_cast<std::size_t>(M * H), ctx.stream);
      qwen38_cuda_rmsnorm_zero_centered_f32(hidden.ptr, l.post_attention_layernorm, c.rms_norm_eps, M, H, normed.ptr,
                                            ctx.stream);
      proj_forward_f32(l.gate_proj, normed.ptr, M, mlp_gate.ptr, false);
      proj_forward_f32(l.up_proj, normed.ptr, M, mlp_up.ptr, true);
      if (l.down_proj.nvfp4_cublas_tc && l.down_proj.input_scale > 0.0f
#if defined(INGINE_HAS_SHIFTER_QUANT)
          && l.down_proj.shq_plan == nullptr
#endif
          && !l.down_proj.p1_3bpw_active
      ) {
        qwen38_cuda_swiglu_mul_to_nvfp4_swizzled(mlp_gate.ptr, mlp_up.ptr, tc_x_nvfp4.ptr, tc_x_nvfp4_sf.ptr, M, I,
                                                 l.down_proj.input_scale, ctx.stream);
        tc_x_nvfp4_cached_src = nullptr;
        tc_x_cached_src = nullptr;
        tc_x_fp8_cached_src = nullptr;
        tc_sm120_x_cached_src = nullptr;
        if (!try_run_cublas_lt_nvfp4_to_f32(l.down_proj, tc_x_nvfp4.ptr, residual.ptr, M,
                                            l.down_proj.weight_scale_2 * l.down_proj.input_scale)) {
          run_nvfp4_swizzled_fallback_f32(l.down_proj, M, residual.ptr);
        }
      } else {
      const bool fuse_down_bf16 =
          opts.use_tc_prefill && cublas_bf16_supported && M >= 16 &&
          (l.down_proj.quant != Qwen38LinearQuantKind::Fp8E4M3 || !opts.use_calibrated_fp8 ||
           l.down_proj.input_scale <= 0.0f)
#if defined(INGINE_HAS_SHIFTER_QUANT)
          && (l.down_proj.shq_plan == nullptr)
#endif
          && !l.down_proj.p1_3bpw_active
          ;
      if (fuse_down_bf16) {
        const std::size_t n_mi = static_cast<std::size_t>(M) * static_cast<std::size_t>(I);
        if (tc_x_bf16.count < n_mi && !tc_x_bf16.try_allocate(n_mi)) {
          throw std::runtime_error("forward_chunk_thermal tc_x_bf16 VRAM allocation failed");
        }
        qwen38_cuda_swiglu_mul_to_bf16(mlp_gate.ptr, mlp_up.ptr, tc_x_bf16.ptr, n_mi, ctx.stream);
        tc_x_cached_src = mlp_gate.ptr;
        tc_x_cached_m = M;
        tc_x_cached_k = I;
        tc_x_cached_scale = 0.0f;
        tc_x_fp8_cached_src = nullptr;
        tc_sm120_x_cached_src = nullptr;
        proj_forward_f32(l.down_proj, mlp_gate.ptr, M, residual.ptr, true);
      } else {
        qwen38_cuda_swiglu_mul_f32(mlp_gate.ptr, mlp_up.ptr, mlp_gate.ptr, static_cast<std::size_t>(M * I), ctx.stream);
        proj_forward_f32(l.down_proj, mlp_gate.ptr, M, residual.ptr);
      }
      }
      qwen38_cuda_add_residual_f32(hidden.ptr, residual.ptr, static_cast<std::size_t>(M * H), ctx.stream);
    }

    if (compute_last_logits && last_logits_out != nullptr) {
      const float* x_last = hidden.ptr + static_cast<std::size_t>(M - 1) * static_cast<std::size_t>(H);
      qwen38_cuda_rmsnorm_zero_centered_f32(x_last, final_norm, c.rms_norm_eps, 1, H, cap_normed.ptr, ctx.stream);
      lm_head_forward_f32(cap_normed.ptr, 1, logits_f32.ptr);
      auto tmp_logits = std::make_shared<std::vector<float>>(static_cast<std::size_t>(V));
      retain_host_buf_before_async(tmp_logits);
      const cudaError_t derr = cudaMemcpyAsync(tmp_logits->data(), logits_f32.ptr,
                                               static_cast<std::size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost,
                                               ctx.stream);
      if (derr != cudaSuccess) {
        (void)cudaGetLastError();
        throw std::runtime_error(std::string("forward_chunk_thermal logits D2H failed: ") + cudaGetErrorString(derr));
      }
      if (!try_sync_compute_stream_noexcept()) {
        throw std::runtime_error("forward_chunk_thermal logits sync failed");
      }
      *last_logits_out = std::move(*tmp_logits);
    }
    // For tap-only chunks (q_pre_rope_tap_out != nullptr without logits), leave stream synchronization
    // to the caller's checked QTapDrainGuard so errors unwind cleanly instead of aborting via ctx.synchronize().
  }

  // True batched M=B decode across active Dense and/or Thermal slots: reads all 48 layers of weights
  // and lm_head ONCE per step for the entire batch while updating each slot's GDN & KV state independently.
  void invalidate_slots_noexcept(std::span<const int> slots) noexcept {
    // Pass 1 (host-first across ALL slots before any CUDA call): mark every slot unusable and clear
    // all host session/QSA metadata so even a stalled/broken CUDA stream never leaves an active slot.
    last_decode_slots.clear();
    for (int sid : slots) {
      if (sid >= 0 && sid < static_cast<int>(batch_slots.size())) {
        batch_slots[static_cast<std::size_t>(sid)].prefill_done = false;
        batch_slots[static_cast<std::size_t>(sid)].in_use = false;
        batch_slots[static_cast<std::size_t>(sid)].thermal_context_done = false;
      }
      try {
        auto& st = *session_for_slot(sid).state_;
        st.needs_reset = true;
        st.checkpoints.clear();
        st.tip_logits.clear();
        st.tip_hidden_pos = -1;
        st.last_restore_bytes = 0;
        st.last_restore_seconds = 0.0;
        st.thermal_active = false;
        st.thermal_logical_len = 0;
        st.thermal_active_len = 0;
        st.thermal_slot_logical_pos.clear();
        st.thermal_slot_rope_pos.clear();
        st.thermal_slot_token_ids.clear();
        st.verify_snap.valid = false;
        st.verify_snap.token_count = 0;
        for (auto& qs : st.qsa_states) {
          if (qs) qs->set_valid_tokens(0);
        }
        st.index.reset(ingine::model::BackendStateIdentity{});
      } catch (...) {
      }
    }
    // Pass 2 (best-effort non-aborting device cleanup).
    if (cudaSetDevice(ctx.device) != cudaSuccess) {
      (void)cudaGetLastError();
      return;
    }
    if (cudaStreamSynchronize(ctx.stream) != cudaSuccess) {
      (void)cudaGetLastError();
    } else {
      release_retained_host_bufs_after_sync();
    }
    auto zero_buf = [&](void* p, std::size_t nbytes) noexcept {
      if (p && nbytes > 0 && cudaMemsetAsync(p, 0, nbytes, ctx.stream) != cudaSuccess) {
        (void)cudaGetLastError();
      }
    };
    for (int sid : slots) {
      try {
        auto& st = *session_for_slot(sid).state_;
        for (auto& b : st.conv_states) zero_buf(b.ptr, b.count * sizeof(float));
        for (auto& b : st.rec_states) zero_buf(b.ptr, b.count * sizeof(float));
        if (st.kv_is_fp8) {
          for (auto& b : st.k_caches_fp8) zero_buf(b.ptr, b.count);
          for (auto& b : st.v_caches_fp8) zero_buf(b.ptr, b.count);
        } else {
          for (auto& b : st.k_caches) zero_buf(b.ptr, b.count * sizeof(__nv_bfloat16));
          for (auto& b : st.v_caches) zero_buf(b.ptr, b.count * sizeof(__nv_bfloat16));
        }
        for (auto& qs : st.qsa_states) {
          if (qs) qs->reset_device_noexcept(ctx.stream);
        }
      } catch (...) {
      }
    }
    if (cudaStreamSynchronize(ctx.stream) != cudaSuccess) {
      (void)cudaGetLastError();
    } else {
      release_retained_host_bufs_after_sync();
    }
  }

  void forward_decode_batch_f32(std::span<const int> slots, std::span<const std::int32_t> tokens,
                                std::vector<float>& out_logits_bv,
                                std::span<std::int32_t> out_argmax_b = {}) {
    ctx.bind_to_current_thread();
    const int B = static_cast<int>(slots.size());
    if (B <= 0 || B > opts.prefill_chunk || static_cast<int>(tokens.size()) != B) {
      throw std::invalid_argument("forward_decode_batch_f32 invalid batch size");
    }
    const auto& c = manifest.config;
    const int H = c.hidden_size;
    const int I = c.intermediate_size;
    const int V = c.vocab_size;
    const int cd = c.linear_conv_dim();
    const int nhv = c.linear_num_value_heads;
    const int nkh = c.linear_num_key_heads;
    const int k_dim = c.linear_key_head_dim;
    const int v_dim = c.linear_value_head_dim;

    std::vector<int> phys_pos(static_cast<std::size_t>(B), 0);
    std::vector<std::int64_t> rope_pos(static_cast<std::size_t>(B), 0);
    std::vector<std::uint8_t> seen_slot(batch_slots.size(), 0u);
    for (int b = 0; b < B; ++b) {
      const int sid = slots[static_cast<std::size_t>(b)];
      if (sid < 0 || static_cast<std::size_t>(sid) >= batch_slots.size()) {
        throw std::invalid_argument("forward_decode_batch_f32: slot out of range");
      }
      if (seen_slot[static_cast<std::size_t>(sid)] != 0u) {
        throw std::invalid_argument("forward_decode_batch_f32: duplicate slot id in batch");
      }
      seen_slot[static_cast<std::size_t>(sid)] = 1u;
      const std::int32_t tid = tokens[static_cast<std::size_t>(b)];
      if (tid < 0 || tid >= V) throw std::invalid_argument("forward_decode_batch_f32: token id out of vocab range");
      const auto& bs = batch_slots.at(static_cast<std::size_t>(sid));
      const auto& st = *session_for_slot(sid).state_;
      if (st.thermal_active) {
        phys_pos[static_cast<std::size_t>(b)] = st.thermal_active_len;
        rope_pos[static_cast<std::size_t>(b)] =
            (bs.tcfg.rope_mode == ingine::thermal_multi::SparseRopeMode::CompactSlotPos)
                ? static_cast<std::int64_t>(st.thermal_active_len)
                : st.thermal_logical_len;
      } else {
        phys_pos[static_cast<std::size_t>(b)] = static_cast<int>(st.index.committed_tokens().size());
        rope_pos[static_cast<std::size_t>(b)] = static_cast<std::int64_t>(phys_pos[static_cast<std::size_t>(b)]);
      }
      if (phys_pos[static_cast<std::size_t>(b)] >= opts.max_ctx) {
        throw std::runtime_error("forward_decode_batch_f32: slot KV cache full");
      }
    }

    const int num_lin = c.num_linear_layers;
    const int num_full = c.num_full_layers;
    const std::size_t need_lin_ptrs = static_cast<std::size_t>(num_lin) * static_cast<std::size_t>(B);
    const std::size_t need_full_ptrs = static_cast<std::size_t>(num_full) * static_cast<std::size_t>(B);
    const int attn_group = (c.num_key_value_heads > 0) ? (c.num_attention_heads / c.num_key_value_heads) : 0;
    const bool fast_split_ok = opts.use_fast_attn && (c.head_dim == 256) &&
                               (attn_group == 6 || attn_group == 4 || attn_group == 2 || attn_group == 1);
    const std::size_t need_split =
        fast_split_ok ? qwen38_cuda_full_attn_decode_batch_scratch_floats(B, c.num_attention_heads) : 0u;
    bool ptrs_reallocated = false;
    auto invalidate_cached_slots = [&]() noexcept {
      ptrs_reallocated = true;
      last_decode_slots.clear();
    };
    if (decode_phys_pos_dev.count < static_cast<std::size_t>(B)) {
      invalidate_cached_slots();
      decode_phys_pos_dev.allocate(static_cast<std::size_t>(B));
    }
    if (decode_rope_pos_dev.count < static_cast<std::size_t>(B)) {
      invalidate_cached_slots();
      decode_rope_pos_dev.allocate(static_cast<std::size_t>(B));
    }
    if (need_lin_ptrs > 0 && decode_conv_ptrs_dev.count < need_lin_ptrs) {
      invalidate_cached_slots();
      decode_conv_ptrs_dev.allocate(need_lin_ptrs);
    }
    if (need_lin_ptrs > 0 && decode_rec_ptrs_dev.count < need_lin_ptrs) {
      invalidate_cached_slots();
      decode_rec_ptrs_dev.allocate(need_lin_ptrs);
    }
    if (opts.kv_fp8) {
      if (need_full_ptrs > 0 && decode_k_ptrs_fp8_dev.count < need_full_ptrs) {
        invalidate_cached_slots();
        decode_k_ptrs_fp8_dev.allocate(need_full_ptrs);
      }
      if (need_full_ptrs > 0 && decode_v_ptrs_fp8_dev.count < need_full_ptrs) {
        invalidate_cached_slots();
        decode_v_ptrs_fp8_dev.allocate(need_full_ptrs);
      }
    } else {
      if (need_full_ptrs > 0 && decode_k_ptrs_dev.count < need_full_ptrs) {
        invalidate_cached_slots();
        decode_k_ptrs_dev.allocate(need_full_ptrs);
      }
      if (need_full_ptrs > 0 && decode_v_ptrs_dev.count < need_full_ptrs) {
        invalidate_cached_slots();
        decode_v_ptrs_dev.allocate(need_full_ptrs);
      }
    }
    if (need_split > 0 && decode_split_scratch_dev.count < need_split) {
      decode_split_scratch_dev.allocate(need_split);
    }
    if (p1_kvarn_policy.enabled && !opts.kv_fp8 && need_full_ptrs > 0 && decode_kvarn_views_dev.count < need_full_ptrs) {
      decode_kvarn_views_dev.allocate(need_full_ptrs);
    }

    auto h2d_throwing = [&](void* dst, const void* src, std::size_t nbytes, const char* what) {
      const cudaError_t err = cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyHostToDevice, ctx.stream);
      if (err != cudaSuccess) {
        (void)cudaGetLastError();
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
      }
    };
    auto d2h_throwing = [&](void* dst, const void* src, std::size_t nbytes, const char* what) {
      const cudaError_t err = cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyDeviceToHost, ctx.stream);
      if (err != cudaSuccess) {
        (void)cudaGetLastError();
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
      }
    };
    auto sync_throwing = [&](const char* what) {
      const cudaError_t err = cudaStreamSynchronize(ctx.stream);
      if (err != cudaSuccess) {
        (void)cudaGetLastError();
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
      }
      release_retained_host_bufs_after_sync();
    };

    const bool slots_changed = ptrs_reallocated || (static_cast<int>(last_decode_slots.size()) != B) ||
                               !std::equal(slots.begin(), slots.end(), last_decode_slots.begin());
    if (slots_changed) {
      // Clear cached slot order before mutating any device pointer table so a partial upload failure
      // forces a full pointer-table refresh on retry. Keep pointer vectors in shared staging retained
      // on failed drain so H2D reads never observe freed host storage.
      last_decode_slots.clear();
      struct DecodePtrStage {
        std::vector<float*> h_conv_ptrs;
        std::vector<float*> h_rec_ptrs;
        std::vector<std::uint8_t*> h_k_fp8_ptrs;
        std::vector<std::uint8_t*> h_v_fp8_ptrs;
        std::vector<__nv_bfloat16*> h_k_bf16_ptrs;
        std::vector<__nv_bfloat16*> h_v_bf16_ptrs;
      };
      auto ptr_stage = std::make_shared<DecodePtrStage>();
      ptr_stage->h_conv_ptrs.resize(need_lin_ptrs);
      ptr_stage->h_rec_ptrs.resize(need_lin_ptrs);
      if (opts.kv_fp8) {
        ptr_stage->h_k_fp8_ptrs.resize(need_full_ptrs);
        ptr_stage->h_v_fp8_ptrs.resize(need_full_ptrs);
      } else {
        ptr_stage->h_k_bf16_ptrs.resize(need_full_ptrs);
        ptr_stage->h_v_bf16_ptrs.resize(need_full_ptrs);
      }
      struct PtrDrainGuard {
        Impl* self = nullptr;
        bool armed = false;
        ~PtrDrainGuard() {
          if (!armed || !self) return;
          (void)self->try_sync_compute_stream_noexcept();
        }
      } ptr_guard{this, false};
      if (opts.kv_fp8) {
        for (int b = 0; b < B; ++b) {
          auto& st = *session_for_slot(slots[static_cast<std::size_t>(b)]).state_;
          for (int li = 0; li < num_lin; ++li) {
            ptr_stage->h_conv_ptrs[static_cast<std::size_t>(li) * static_cast<std::size_t>(B) + b] =
                st.conv_states[static_cast<std::size_t>(li)].ptr;
            ptr_stage->h_rec_ptrs[static_cast<std::size_t>(li) * static_cast<std::size_t>(B) + b] =
                st.rec_states[static_cast<std::size_t>(li)].ptr;
          }
          for (int fi = 0; fi < num_full; ++fi) {
            ptr_stage->h_k_fp8_ptrs[static_cast<std::size_t>(fi) * static_cast<std::size_t>(B) + b] =
                st.k_caches_fp8[static_cast<std::size_t>(fi)].ptr;
            ptr_stage->h_v_fp8_ptrs[static_cast<std::size_t>(fi) * static_cast<std::size_t>(B) + b] =
                st.v_caches_fp8[static_cast<std::size_t>(fi)].ptr;
          }
        }
        if (need_lin_ptrs > 0 || need_full_ptrs > 0) {
          retain_host_buf_before_async(ptr_stage);
        }
        if (need_lin_ptrs > 0) {
          ptr_guard.armed = true;
          h2d_throwing(decode_conv_ptrs_dev.ptr, ptr_stage->h_conv_ptrs.data(), need_lin_ptrs * sizeof(float*),
                       "decode conv ptrs");
          h2d_throwing(decode_rec_ptrs_dev.ptr, ptr_stage->h_rec_ptrs.data(), need_lin_ptrs * sizeof(float*),
                       "decode rec ptrs");
        }
        if (need_full_ptrs > 0) {
          ptr_guard.armed = true;
          h2d_throwing(decode_k_ptrs_fp8_dev.ptr, ptr_stage->h_k_fp8_ptrs.data(),
                       need_full_ptrs * sizeof(std::uint8_t*), "decode fp8 k ptrs");
          h2d_throwing(decode_v_ptrs_fp8_dev.ptr, ptr_stage->h_v_fp8_ptrs.data(),
                       need_full_ptrs * sizeof(std::uint8_t*), "decode fp8 v ptrs");
        }
        if (ptr_guard.armed) {
          sync_throwing("decode fp8 slot ptr sync");
          ptr_guard.armed = false;
        }
      } else {
        for (int b = 0; b < B; ++b) {
          auto& st = *session_for_slot(slots[static_cast<std::size_t>(b)]).state_;
          for (int li = 0; li < num_lin; ++li) {
            ptr_stage->h_conv_ptrs[static_cast<std::size_t>(li) * static_cast<std::size_t>(B) + b] =
                st.conv_states[static_cast<std::size_t>(li)].ptr;
            ptr_stage->h_rec_ptrs[static_cast<std::size_t>(li) * static_cast<std::size_t>(B) + b] =
                st.rec_states[static_cast<std::size_t>(li)].ptr;
          }
          for (int fi = 0; fi < num_full; ++fi) {
            ptr_stage->h_k_bf16_ptrs[static_cast<std::size_t>(fi) * static_cast<std::size_t>(B) + b] =
                st.k_caches[static_cast<std::size_t>(fi)].ptr;
            ptr_stage->h_v_bf16_ptrs[static_cast<std::size_t>(fi) * static_cast<std::size_t>(B) + b] =
                st.v_caches[static_cast<std::size_t>(fi)].ptr;
          }
        }
        if (need_lin_ptrs > 0 || need_full_ptrs > 0) {
          retain_host_buf_before_async(ptr_stage);
        }
        if (need_lin_ptrs > 0) {
          ptr_guard.armed = true;
          h2d_throwing(decode_conv_ptrs_dev.ptr, ptr_stage->h_conv_ptrs.data(), need_lin_ptrs * sizeof(float*),
                       "decode conv ptrs");
          h2d_throwing(decode_rec_ptrs_dev.ptr, ptr_stage->h_rec_ptrs.data(), need_lin_ptrs * sizeof(float*),
                       "decode rec ptrs");
        }
        if (need_full_ptrs > 0) {
          ptr_guard.armed = true;
          h2d_throwing(decode_k_ptrs_dev.ptr, ptr_stage->h_k_bf16_ptrs.data(),
                       need_full_ptrs * sizeof(__nv_bfloat16*), "decode bf16 k ptrs");
          h2d_throwing(decode_v_ptrs_dev.ptr, ptr_stage->h_v_bf16_ptrs.data(),
                       need_full_ptrs * sizeof(__nv_bfloat16*), "decode bf16 v ptrs");
        }
        if (ptr_guard.armed) {
          sync_throwing("decode bf16 slot ptr sync");
          ptr_guard.armed = false;
        }
      }
      last_decode_slots.assign(slots.begin(), slots.end());
    }

    const bool use_gpu_argmax = (!out_argmax_b.empty() && static_cast<int>(out_argmax_b.size()) == B);
    if (p1_kvarn_policy.enabled && !opts.kv_fp8) {
      for (int b = 0; b < B; ++b) {
        maybe_compact_kvarn_kv(session_for_slot(slots[static_cast<std::size_t>(b)]));
      }
    }
    struct DecodeIoStage {
      std::vector<std::int32_t> tokens;
      std::vector<int> phys_pos;
      std::vector<std::int64_t> rope_pos;
      std::vector<Qwen38KVarNLayerView> kvarn_views;
      std::vector<std::int32_t> argmax;
      std::vector<float> logits;
    };
    auto io_stage = std::make_shared<DecodeIoStage>();
    io_stage->tokens.assign(tokens.begin(), tokens.end());
    io_stage->phys_pos.assign(phys_pos.begin(), phys_pos.end());
    io_stage->rope_pos.assign(rope_pos.begin(), rope_pos.end());
    if (p1_kvarn_policy.enabled && !opts.kv_fp8 && need_full_ptrs > 0) {
      io_stage->kvarn_views.resize(need_full_ptrs);
      for (int b = 0; b < B; ++b) {
        const auto& st = *session_for_slot(slots[static_cast<std::size_t>(b)]).state_;
        for (int fi = 0; fi < num_full; ++fi) {
          io_stage->kvarn_views[static_cast<std::size_t>(fi) * static_cast<std::size_t>(B) + b] =
              make_kvarn_layer_view(st, static_cast<std::size_t>(fi));
        }
      }
    }
    if (use_gpu_argmax) {
      io_stage->argmax.resize(static_cast<std::size_t>(B), -1);
    } else {
      io_stage->logits.resize(static_cast<std::size_t>(B) * static_cast<std::size_t>(V));
    }
    retain_host_buf_before_async(io_stage);
    struct IoDrainGuard {
      Impl* self = nullptr;
      bool armed = false;
      ~IoDrainGuard() {
        if (!armed || !self) return;
        (void)self->try_sync_compute_stream_noexcept();
      }
    } io_drain_guard{this, true};
    h2d_throwing(token_ids_dev.ptr, io_stage->tokens.data(), static_cast<std::size_t>(B) * sizeof(std::int32_t),
                 "decode token_ids");
    h2d_throwing(decode_phys_pos_dev.ptr, io_stage->phys_pos.data(), static_cast<std::size_t>(B) * sizeof(int),
                 "decode phys_pos");
    h2d_throwing(decode_rope_pos_dev.ptr, io_stage->rope_pos.data(),
                 static_cast<std::size_t>(B) * sizeof(std::int64_t), "decode rope_pos");
    if (!io_stage->kvarn_views.empty()) {
      h2d_throwing(decode_kvarn_views_dev.ptr, io_stage->kvarn_views.data(),
                   io_stage->kvarn_views.size() * sizeof(Qwen38KVarNLayerView), "decode kvarn_views");
    }

    auto launch_decode_body = [&]() {
      tc_x_cached_src = nullptr;
      tc_x_fp8_cached_src = nullptr;
      tc_sm120_x_cached_src = nullptr;
      if (embed_quant == Qwen38LinearQuantKind::Fp8E4M3) {
        qwen38_cuda_embed_lookup_fp8_f32(embed_u8, embed_scale, token_ids_dev.ptr, B, H, V, hidden.ptr, ctx.stream);
      } else if (embed_quant == Qwen38LinearQuantKind::Nvfp4) {
        qwen38_cuda_embed_lookup_nvfp4_f32(embed_u8, embed_scales, embed_scale, token_ids_dev.ptr, B, H, V, hidden.ptr,
                                           ctx.stream);
      } else {
        qwen38_cuda_embed_lookup_f32(embed_tokens, token_ids_dev.ptr, B, H, V, hidden.ptr, ctx.stream);
      }

      std::size_t lin_idx = 0;
      std::size_t full_idx = 0;
      if (!layers.empty()) {
        qwen38_cuda_rmsnorm_zero_centered_f32(hidden.ptr, layers[0].input_layernorm, c.rms_norm_eps, B, H, normed.ptr,
                                              ctx.stream);
      }
      for (std::size_t li = 0; li < layers.size(); ++li) {
        const auto& l = layers[li];
        if (l.kind == Qwen38LayerKind::LinearAttention) {
          proj_forward_f32(l.in_proj_qkv, normed.ptr, B, qkv.ptr, false);
          proj_forward_f32(l.in_proj_z, normed.ptr, B, z_buf.ptr, true);
          proj_forward_pair_f32(l.in_proj_a, l.in_proj_b, normed.ptr, B, a_buf.ptr, b_buf.ptr, true);

          if (opts.use_gdn_conv_ring && c.linear_conv_kernel_dim >= 2 && c.linear_conv_kernel_dim <= 8) {
            qwen38_cuda_causal_conv1d_silu_ring_decode_batch_f32(
                qkv.ptr, l.conv1d_weight, B, cd, c.linear_conv_kernel_dim,
                decode_conv_ptrs_dev.ptr + lin_idx * static_cast<std::size_t>(B), conv_out.ptr, ctx.stream);
          } else {
            qwen38_cuda_causal_conv1d_silu_decode_batch_f32(
                qkv.ptr, l.conv1d_weight, B, cd, c.linear_conv_kernel_dim,
                decode_conv_ptrs_dev.ptr + lin_idx * static_cast<std::size_t>(B), conv_out.ptr, ctx.stream);
          }
          qwen38_cuda_gdn_decode_step_batch_f32(
              conv_out.ptr, z_buf.ptr, a_buf.ptr, b_buf.ptr, l.a_log, l.dt_bias, l.linear_norm_weight, c.rms_norm_eps,
              B, nkh, nhv, k_dim, v_dim, decode_rec_ptrs_dev.ptr + lin_idx * static_cast<std::size_t>(B),
              gdn_scratch.ptr, core_out.ptr, ctx.stream);
          proj_forward_f32(l.out_proj, core_out.ptr, B, residual.ptr, false);
          ++lin_idx;
        } else {
          proj_forward_f32(l.q_proj, normed.ptr, B, q_gate.ptr, false);
          proj_forward_f32(l.k_proj, normed.ptr, B, k_raw.ptr, true);
          proj_forward_f32(l.v_proj, normed.ptr, B, v_raw.ptr, true);
          if (qsa_gpu != nullptr && full_idx < qsa_full_layer_ids.size()) {
            const auto* lp = qsa_gpu->find_layer(qsa_full_layer_ids[full_idx]);
            const int eff_qsa_k = effective_qsa_top_k();
            const int qg_dim_cur = c.full_q_proj_out_dim();
            const int kv_dim_cur = c.full_kv_proj_out_dim();
            const int attn_dim_cur = c.num_attention_heads * c.head_dim;
            for (int b = 0; b < B; ++b) {
              auto& b_sess = session_for_slot(slots[static_cast<std::size_t>(b)]);
              const bool b_thermal = b_sess.state_->thermal_active;
              const bool has_qsa =
                  (!b_thermal && !opts.kv_fp8 && lp != nullptr && full_idx < b_sess.state_->qsa_states.size() &&
                   b_sess.state_->qsa_states[full_idx] != nullptr);
              const int p_pos = phys_pos[static_cast<std::size_t>(b)];
              const float* x_b = normed.ptr + static_cast<std::size_t>(b) * static_cast<std::size_t>(H);
              const float* qg_b = q_gate.ptr + static_cast<std::size_t>(b) * static_cast<std::size_t>(qg_dim_cur);
              float* kr_b = k_raw.ptr + static_cast<std::size_t>(b) * static_cast<std::size_t>(kv_dim_cur);
              const float* vr_b = v_raw.ptr + static_cast<std::size_t>(b) * static_cast<std::size_t>(kv_dim_cur);
              float* ao_b = attn_out.ptr + static_cast<std::size_t>(b) * static_cast<std::size_t>(attn_dim_cur);
              if (has_qsa && eff_qsa_k > 0 && (p_pos + 1) > eff_qsa_k) {
                auto& qst = *b_sess.state_->qsa_states[full_idx];
                ingine::qsa_cuda_decode_step_select(*lp, qst, x_b, p_pos, c.rope_theta, eff_qsa_k, qsa_sink_tokens,
                                                    qsa_local_tokens, ctx.stream);
                const int kv_len_cur = p_pos + 1;
                const int max_sel_blocks =
                    (qsa_local_tokens == 0)
                        ? (std::max(1, eff_qsa_k / qsa_eff_block_size) + 1)
                        : std::max(1, (eff_qsa_k + qsa_eff_block_size - 1) / qsa_eff_block_size);
                ingine::qsa_cuda_full_attn_gated_sparse_decode_f32_kvbf16(
                    qg_b, kr_b, vr_b, l.q_norm, l.k_norm, c.rms_norm_eps, c.rope_theta, p_pos, c.num_attention_heads,
                    c.num_key_value_heads, c.head_dim, c.rotary_dim, b_sess.state_->k_caches[full_idx].ptr,
                    b_sess.state_->v_caches[full_idx].ptr, opts.max_ctx, qst.selected_blocks_dev(),
                    qst.selected_count_dev(), max_sel_blocks, qsa_eff_block_size, q_tmp.ptr, gate_tmp.ptr,
                    qsa_split_scratch.ptr, qsa_split_scratch.count, ao_b, c.attn_output_gate, ctx.stream);
                if (full_idx == 0) {
                  qsa_stats.decode_steps += 1;
                  qsa_stats.sparse_decode_steps += 1;
                  qsa_stats.top_k_tokens = eff_qsa_k;
                }
                const int att_toks =
                    (qsa_local_tokens == 0)
                        ? std::min(kv_len_cur, std::max(1, eff_qsa_k / qsa_eff_block_size) * qsa_eff_block_size +
                                                   (kv_len_cur % qsa_eff_block_size))
                        : std::min(kv_len_cur, max_sel_blocks * qsa_eff_block_size);
                qsa_stats.attended_kv_tokens += static_cast<std::uint64_t>(att_toks);
                qsa_stats.dense_kv_tokens += static_cast<std::uint64_t>(kv_len_cur);
              } else {
                if (opts.kv_fp8) {
                  qwen38_cuda_full_attn_gated_f32_kvfp8(
                      qg_b, kr_b, vr_b, l.q_norm, l.k_norm, c.rms_norm_eps, c.rope_theta, 1, p_pos,
                      c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.rotary_dim,
                      b_sess.state_->k_caches_fp8[full_idx].ptr, b_sess.state_->v_caches_fp8[full_idx].ptr,
                      opts.max_ctx, q_tmp.ptr, gate_tmp.ptr, ao_b, ctx.stream, attn_split_scratch.ptr,
                      attn_split_scratch.count, opts.use_fast_attn, rope_pos[static_cast<std::size_t>(b)], nullptr,
                      nullptr, nullptr);
                } else {
                  qwen38_cuda_full_attn_gated_f32_kvbf16(
                      qg_b, kr_b, vr_b, l.q_norm, l.k_norm, c.rms_norm_eps, c.rope_theta, 1, p_pos,
                      c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.rotary_dim,
                      b_sess.state_->k_caches[full_idx].ptr, b_sess.state_->v_caches[full_idx].ptr, opts.max_ctx,
                      q_tmp.ptr, gate_tmp.ptr, ao_b, ctx.stream, attn_split_scratch.ptr, attn_split_scratch.count,
                      opts.use_fast_attn, rope_pos[static_cast<std::size_t>(b)], nullptr, nullptr, nullptr);
                }
                if (has_qsa) {
                  auto& qst = *b_sess.state_->qsa_states[full_idx];
                  ingine::qsa_cuda_ingest_prefill_chunk(*lp, qst, x_b, 1, p_pos, c.rope_theta, ctx.stream);
                  if (full_idx == 0) {
                    qsa_stats.decode_steps += 1;
                    qsa_stats.dense_fallback_steps += 1;
                  }
                  qsa_stats.attended_kv_tokens += static_cast<std::uint64_t>(p_pos + 1);
                  qsa_stats.dense_kv_tokens += static_cast<std::uint64_t>(p_pos + 1);
                }
              }
            }
          } else {
            if (opts.kv_fp8) {
              qwen38_cuda_full_attn_decode_batch_f32_kvfp8(
                  q_gate.ptr, k_raw.ptr, v_raw.ptr, l.q_norm, l.k_norm, c.rms_norm_eps, c.rope_theta, B,
                  decode_phys_pos_dev.ptr, decode_rope_pos_dev.ptr, c.num_attention_heads, c.num_key_value_heads,
                  c.head_dim, c.rotary_dim, decode_k_ptrs_fp8_dev.ptr + full_idx * static_cast<std::size_t>(B),
                  decode_v_ptrs_fp8_dev.ptr + full_idx * static_cast<std::size_t>(B), q_tmp.ptr, gate_tmp.ptr,
                  decode_split_scratch_dev.ptr, decode_split_scratch_dev.count, attn_out.ptr, opts.use_fast_attn,
                  ctx.stream);
            } else if (p1_kvarn_policy.enabled) {
              qwen38_cuda_full_attn_decode_batch_f32_kvarn3(
                  q_gate.ptr, k_raw.ptr, v_raw.ptr, l.q_norm, l.k_norm, c.rms_norm_eps, c.rope_theta, B,
                  decode_phys_pos_dev.ptr, decode_rope_pos_dev.ptr, c.num_attention_heads, c.num_key_value_heads,
                  c.head_dim, c.rotary_dim, decode_k_ptrs_dev.ptr + full_idx * static_cast<std::size_t>(B),
                  decode_v_ptrs_dev.ptr + full_idx * static_cast<std::size_t>(B),
                  decode_kvarn_views_dev.ptr + full_idx * static_cast<std::size_t>(B), q_tmp.ptr, gate_tmp.ptr,
                  decode_split_scratch_dev.ptr, decode_split_scratch_dev.count, attn_out.ptr, opts.use_fast_attn,
                  ctx.stream);
            } else {
              qwen38_cuda_full_attn_decode_batch_f32_kvbf16(
                  q_gate.ptr, k_raw.ptr, v_raw.ptr, l.q_norm, l.k_norm, c.rms_norm_eps, c.rope_theta, B,
                  decode_phys_pos_dev.ptr, decode_rope_pos_dev.ptr, c.num_attention_heads, c.num_key_value_heads,
                  c.head_dim, c.rotary_dim, decode_k_ptrs_dev.ptr + full_idx * static_cast<std::size_t>(B),
                  decode_v_ptrs_dev.ptr + full_idx * static_cast<std::size_t>(B), q_tmp.ptr, gate_tmp.ptr,
                  decode_split_scratch_dev.ptr, decode_split_scratch_dev.count, attn_out.ptr, opts.use_fast_attn,
                  ctx.stream);
            }
          }
          proj_forward_f32(l.o_proj, attn_out.ptr, B, residual.ptr, false);
          ++full_idx;
        }

        qwen38_cuda_add_residual_rmsnorm_zero_centered_f32(
            hidden.ptr, residual.ptr, l.post_attention_layernorm, c.rms_norm_eps, B, H, normed.ptr, ctx.stream);
        proj_forward_f32(l.gate_proj, normed.ptr, B, mlp_gate.ptr, false);
        proj_forward_f32(l.up_proj, normed.ptr, B, mlp_up.ptr, true);
        if (l.down_proj.nvfp4_cublas_tc && l.down_proj.input_scale > 0.0f
#if defined(INGINE_HAS_SHIFTER_QUANT)
            && l.down_proj.shq_plan == nullptr
#endif
            && !l.down_proj.p1_3bpw_active
        ) {
          qwen38_cuda_swiglu_mul_to_nvfp4_swizzled(mlp_gate.ptr, mlp_up.ptr, tc_x_nvfp4.ptr, tc_x_nvfp4_sf.ptr, B, I,
                                                   l.down_proj.input_scale, ctx.stream);
          tc_x_nvfp4_cached_src = nullptr;
          tc_x_cached_src = nullptr;
          tc_x_fp8_cached_src = nullptr;
          tc_sm120_x_cached_src = nullptr;
          if (!try_run_cublas_lt_nvfp4_to_f32(l.down_proj, tc_x_nvfp4.ptr, residual.ptr, B,
                                              l.down_proj.weight_scale_2 * l.down_proj.input_scale)) {
            run_nvfp4_swizzled_fallback_f32(l.down_proj, B, residual.ptr);
          }
        } else {
          qwen38_cuda_swiglu_mul_f32(mlp_gate.ptr, mlp_up.ptr, mlp_gate.ptr,
                                     static_cast<std::size_t>(B) * static_cast<std::size_t>(I), ctx.stream);
          proj_forward_f32(l.down_proj, mlp_gate.ptr, B, residual.ptr, false);
        }
        if (li + 1 < layers.size()) {
          qwen38_cuda_add_residual_rmsnorm_zero_centered_f32(
              hidden.ptr, residual.ptr, layers[li + 1].input_layernorm, c.rms_norm_eps, B, H, normed.ptr, ctx.stream);
        } else if (B <= kLogitBatchMax) {
          qwen38_cuda_add_residual_rmsnorm_zero_centered_f32(
              hidden.ptr, residual.ptr, final_norm, c.rms_norm_eps, B, H, cap_normed.ptr, ctx.stream);
        } else {
          qwen38_cuda_add_residual_f32(hidden.ptr, residual.ptr, static_cast<std::size_t>(B) * static_cast<std::size_t>(H),
                                       ctx.stream);
        }
      }

      if (B <= kLogitBatchMax) {
        if (layers.empty()) {
          qwen38_cuda_rmsnorm_zero_centered_f32(hidden.ptr, final_norm, c.rms_norm_eps, B, H, cap_normed.ptr,
                                                ctx.stream);
        }
        lm_head_forward_f32(cap_normed.ptr, B, logits_f32.ptr);
        if (!out_argmax_b.empty()) {
          qwen38_cuda_argmax_batch_f32(logits_f32.ptr, B, V, decode_argmax_ids_dev.ptr, ctx.stream);
        }
      }
    };

    if (use_gpu_argmax && decode_argmax_ids_dev.count < static_cast<std::size_t>(std::max(B, kLogitBatchMax))) {
      decode_argmax_ids_dev.allocate(static_cast<std::size_t>(std::max(B, kLogitBatchMax)));
    }
    const bool can_graph = opts.use_decode_graph && !decode_graph_disabled && (B < 16) && (B <= kLogitBatchMax) &&
                           (shifter_stats.mode == Qwen38ShifterMode::Off) && (qsa_gpu == nullptr);
    bool launched_via_graph = false;
    // Once decode execution begins, device KV/GDN/QSA state for all B slots may be mutated.
    // Keep this guard armed through argmax validation and host bookkeeping commit too; on any failure,
    // invalidate ALL slots' host/QSA metadata first before best-effort non-aborting device cleanup.
    bool decode_in_flight = false;
    struct DecodeSlotGuard {
      Impl* self = nullptr;
      std::span<const int> slots;
      bool* in_flight = nullptr;
      ~DecodeSlotGuard() {
        if (!self || !in_flight || !*in_flight) return;
        self->invalidate_slots_noexcept(slots);
      }
    } decode_slot_guard{this, slots, &decode_in_flight};

    if (can_graph) {
      const int graph_key = (B << 1) | (use_gpu_argmax ? 1 : 0);
      auto& ge = decode_graphs[graph_key];
      const DecodeGraphPtrFingerprint cur_fp = current_decode_graph_fp();
      if (ge.exec != nullptr && ge.fp != cur_fp) {
        (void)cudaGraphExecDestroy(ge.exec);
        ge.exec = nullptr;
      }
      if (ge.exec == nullptr && ge.warmup_runs >= 1) {
        cudaGraph_t graph = nullptr;
        const std::uint64_t nv_before = tc_sm120_nvfp4_calls;
        const std::uint64_t fp_before = tc_sm120_fp8_calls;
        if (cudaStreamBeginCapture(ctx.stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
          bool cap_ok = true;
          try {
            launch_decode_body();
          } catch (...) {
            cap_ok = false;
          }
          const cudaError_t end_st = cudaStreamEndCapture(ctx.stream, &graph);
          if (cap_ok && end_st == cudaSuccess && graph != nullptr) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
            const cudaError_t inst_st = cudaGraphInstantiate(&ge.exec, graph, 0);
#else
            const cudaError_t inst_st = cudaGraphInstantiate(&ge.exec, graph, nullptr, nullptr, 0);
#endif
            (void)cudaGraphDestroy(graph);
            if (inst_st == cudaSuccess && ge.exec != nullptr) {
              ge.fp = cur_fp;
              ge.nvfp4_calls = tc_sm120_nvfp4_calls - nv_before;
              ge.fp8_calls = tc_sm120_fp8_calls - fp_before;
              tc_sm120_nvfp4_calls = nv_before;
              tc_sm120_fp8_calls = fp_before;
            } else {
              (void)cudaGetLastError();
              ge.exec = nullptr;
              decode_graph_disabled = true;
            }
          } else {
            if (graph != nullptr) (void)cudaGraphDestroy(graph);
            (void)cudaGetLastError();
            tc_sm120_nvfp4_calls = nv_before;
            tc_sm120_fp8_calls = fp_before;
            decode_graph_disabled = true;
          }
        } else {
          (void)cudaGetLastError();
          decode_graph_disabled = true;
        }
      }
      if (ge.exec != nullptr) {
        decode_in_flight = true;
        const cudaError_t launch_err = cudaGraphLaunch(ge.exec, ctx.stream);
        if (launch_err != cudaSuccess) {
          (void)cudaGetLastError();
          throw std::runtime_error(std::string("decode cudaGraphLaunch failed: ") + cudaGetErrorString(launch_err));
        }
        tc_sm120_nvfp4_calls += ge.nvfp4_calls;
        tc_sm120_fp8_calls += ge.fp8_calls;
        launched_via_graph = true;
      } else {
        ++ge.warmup_runs;
      }
    }

    if (!launched_via_graph) {
      decode_in_flight = true;
      launch_decode_body();
    }

    if (use_gpu_argmax) {
      if (B <= kLogitBatchMax) {
        d2h_throwing(io_stage->argmax.data(), decode_argmax_ids_dev.ptr,
                     static_cast<std::size_t>(B) * sizeof(std::int32_t), "decode argmax readback");
      } else {
        for (int b0 = 0; b0 < B; b0 += kLogitBatchMax) {
          const int bc = std::min(kLogitBatchMax, B - b0);
          const float* x_strip = hidden.ptr + static_cast<std::size_t>(b0) * static_cast<std::size_t>(H);
          qwen38_cuda_rmsnorm_zero_centered_f32(x_strip, final_norm, c.rms_norm_eps, bc, H, cap_normed.ptr, ctx.stream);
          lm_head_forward_f32(cap_normed.ptr, bc, logits_f32.ptr);
          qwen38_cuda_argmax_batch_f32(logits_f32.ptr, bc, V, decode_argmax_ids_dev.ptr, ctx.stream);
          d2h_throwing(io_stage->argmax.data() + b0, decode_argmax_ids_dev.ptr,
                       static_cast<std::size_t>(bc) * sizeof(std::int32_t), "decode strip argmax readback");
        }
      }
    } else if (B <= kLogitBatchMax) {
      d2h_throwing(io_stage->logits.data(), logits_f32.ptr,
                   static_cast<std::size_t>(B) * static_cast<std::size_t>(V) * sizeof(float), "decode logits readback");
    } else {
      for (int b0 = 0; b0 < B; b0 += kLogitBatchMax) {
        const int bc = std::min(kLogitBatchMax, B - b0);
        const float* x_strip = hidden.ptr + static_cast<std::size_t>(b0) * static_cast<std::size_t>(H);
        qwen38_cuda_rmsnorm_zero_centered_f32(x_strip, final_norm, c.rms_norm_eps, bc, H, cap_normed.ptr, ctx.stream);
        lm_head_forward_f32(cap_normed.ptr, bc, logits_f32.ptr);
        d2h_throwing(io_stage->logits.data() + static_cast<std::size_t>(b0) * static_cast<std::size_t>(V),
                     logits_f32.ptr, static_cast<std::size_t>(bc) * static_cast<std::size_t>(V) * sizeof(float),
                     "decode strip logits readback");
      }
    }
    sync_throwing("decode step synchronize");
    io_drain_guard.armed = false;

    // Validate ALL GPU argmax results BEFORE committing any row to host state (while decode_in_flight is still true).
    if (use_gpu_argmax) {
      for (int b = 0; b < B; ++b) {
        const std::int32_t chosen = io_stage->argmax[static_cast<std::size_t>(b)];
        if (chosen == -2) throw std::runtime_error("nonfinite logit during generate()");
        if (chosen < 0 || chosen >= V) throw std::runtime_error("gpu argmax produced invalid token id");
      }
      std::copy(io_stage->argmax.begin(), io_stage->argmax.end(), out_argmax_b.begin());
    } else {
      out_logits_bv = std::move(io_stage->logits);
    }

    for (int b = 0; b < B; ++b) {
      const int sid = slots[static_cast<std::size_t>(b)];
      const std::int32_t tid = tokens[static_cast<std::size_t>(b)];
      auto& st = *session_for_slot(sid).state_;
      if (st.thermal_active) {
        st.tip_hidden_pos = -1;
        st.thermal_slot_logical_pos.push_back(st.thermal_logical_len);
        st.thermal_slot_rope_pos.push_back(rope_pos[static_cast<std::size_t>(b)]);
        st.thermal_slot_token_ids.push_back(tid);
        st.thermal_active_len += 1;
        st.thermal_logical_len += 1;
      } else {
        if (use_gpu_argmax) {
          st.tip_logits.clear();
          st.index.clear_tip_logits();
          if (st.tip_hidden_dev.count >= static_cast<std::size_t>(H) &&
              cudaMemcpyAsync(st.tip_hidden_dev.ptr,
                              hidden.ptr + static_cast<std::size_t>(b) * static_cast<std::size_t>(H),
                              static_cast<std::size_t>(H) * sizeof(float), cudaMemcpyDeviceToDevice, ctx.stream) ==
                  cudaSuccess) {
            st.tip_hidden_pos = phys_pos[static_cast<std::size_t>(b)];
          } else {
            (void)cudaGetLastError();
            st.tip_hidden_pos = -1;
          }
        } else {
          const std::span<const float> row_logits(
              out_logits_bv.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(V),
              static_cast<std::size_t>(V));
          st.tip_logits.assign(row_logits.begin(), row_logits.end());
          st.index.set_tip_logits(phys_pos[static_cast<std::size_t>(b)]);
          st.tip_hidden_pos = -1;
        }
        const std::array<std::uint8_t, 1> mask_one = {1u};
        const std::span<const std::uint8_t> dmask =
            st.index.committed_token_mask().empty() ? std::span<const std::uint8_t>{}
                                                    : std::span<const std::uint8_t>(mask_one);
        st.index.append_committed(std::span<const std::int32_t>(&tid, 1), dmask);
      }
    }
    decode_in_flight = false;
  }

  bool materialize_tip_logits_if_needed(Qwen38DenseSession& sess, int expected_pos) {
    auto& st = *sess.state_;
    const auto& c = manifest.config;
    const int V = c.vocab_size;
    const int H = c.hidden_size;
    if (st.index.has_tip_logits() && st.index.tip_logits_pos() == expected_pos &&
        st.tip_logits.size() == static_cast<std::size_t>(V)) {
      return true;
    }
    if (st.tip_hidden_pos == expected_pos && st.tip_hidden_dev.count == static_cast<std::size_t>(H)) {
      if (cudaSetDevice(ctx.device) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      // Check pre-existing last error BEFORE cudaStreamQuery, because cudaStreamQuery returning
      // cudaErrorNotReady sets the thread-local last error to cudaErrorNotReady!
      if (cudaPeekAtLastError() != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      const cudaError_t qerr = cudaStreamQuery(ctx.stream);
      if (qerr == cudaErrorNotReady) {
        (void)cudaGetLastError();
      } else if (qerr != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      std::shared_ptr<std::vector<float>> tmp_logits;
      try {
        tmp_logits = std::make_shared<std::vector<float>>(static_cast<std::size_t>(V));
        retain_host_buf_before_async(tmp_logits);
      } catch (...) {
        return false;
      }
      if (qwen38_cuda_rmsnorm_zero_centered_f32_checked(st.tip_hidden_dev.ptr, final_norm, c.rms_norm_eps, 1, H,
                                                        cap_normed.ptr, ctx.stream) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      if (!lm_head_forward_m1_checked(cap_normed.ptr, logits_f32.ptr)) {
        return false;
      }
      if (cudaMemcpyAsync(tmp_logits->data(), logits_f32.ptr, static_cast<std::size_t>(V) * sizeof(float),
                          cudaMemcpyDeviceToHost, ctx.stream) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      if (!try_sync_compute_stream_noexcept()) {
        return false;
      }
      st.tip_logits = std::move(*tmp_logits);
      st.index.set_tip_logits(expected_pos);
      return true;
    }
    return false;
  }

  std::uint64_t calc_parked_gdn_rec_bytes(const Qwen38DenseSession::StateImpl& st, bool& use_int8_out) const noexcept {
    const auto& c = manifest.config;
    const int num_rows = c.linear_num_value_heads * c.linear_key_head_dim;
    const int v_dim = c.linear_value_head_dim;
    use_int8_out = opts.use_park_gdn_int8 && !st.rec_states.empty() && num_rows > 0 && v_dim >= 16;
    if (use_int8_out) {
      return static_cast<std::uint64_t>(st.rec_states.size()) *
             static_cast<std::uint64_t>(qwen38_gdn_state_int8_layer_bytes(num_rows, v_dim));
    }
    return static_cast<std::uint64_t>(st.gdn_rec_total_floats) * sizeof(float);
  }

  bool pack_gdn_rec_to_parked(const Qwen38DenseSession::StateImpl& st, std::uint8_t* dst, std::uint64_t& off,
                              bool dest_in_vram, bool use_int8) {
    if (!use_int8) {
      const cudaMemcpyKind copy_kind = dest_in_vram ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;
      for (const auto& b : st.rec_states) {
        const std::size_t nbytes = b.count * sizeof(float);
        if (nbytes > 0) {
          if (cudaMemcpyAsync(dst + off, b.ptr, nbytes, copy_kind, ctx.stream) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
          }
          off += nbytes;
        }
      }
      return true;
    }
    const auto& c = manifest.config;
    const int num_rows = c.linear_num_value_heads * c.linear_key_head_dim;
    const int v_dim = c.linear_value_head_dim;
    const std::size_t layer_bytes = qwen38_gdn_state_int8_layer_bytes(num_rows, v_dim);
    if (dest_in_vram) {
      for (const auto& b : st.rec_states) {
        if (qwen38_cuda_quant_gdn_state_f32_to_i8_checked(b.ptr, dst + off, num_rows, v_dim, ctx.stream) !=
            cudaSuccess) {
          return false;
        }
        off += layer_bytes;
      }
    } else {
      // Stage one recurrent layer at a time (~0.81 MiB vs ~39 MiB all-layers) and degrade cleanly to a cache miss
      // if staging VRAM is unavailable under memory pressure.
      if (park_gdn_i8_stage.count < layer_bytes && !park_gdn_i8_stage.try_allocate(layer_bytes)) {
        return false;
      }
      for (const auto& b : st.rec_states) {
        if (qwen38_cuda_quant_gdn_state_f32_to_i8_checked(b.ptr, park_gdn_i8_stage.ptr, num_rows, v_dim, ctx.stream) !=
            cudaSuccess) {
          return false;
        }
        if (cudaMemcpyAsync(dst + off, park_gdn_i8_stage.ptr, layer_bytes, cudaMemcpyDeviceToHost, ctx.stream) !=
            cudaSuccess) {
          (void)cudaGetLastError();
          return false;
        }
        off += layer_bytes;
      }
    }
    return true;
  }

  bool ensure_host_gdn_i8_stage_for_restore(bool from_vram, bool use_int8) noexcept {
    if (from_vram || !use_int8) return true;
    const auto& c = manifest.config;
    const int num_rows = c.linear_num_value_heads * c.linear_key_head_dim;
    const int v_dim = c.linear_value_head_dim;
    const std::size_t layer_bytes = qwen38_gdn_state_int8_layer_bytes(num_rows, v_dim);
    return (park_gdn_i8_stage.count >= layer_bytes) || park_gdn_i8_stage.try_allocate(layer_bytes);
  }

  void restore_gdn_rec_from_parked(Qwen38DenseSession::StateImpl& st, const std::uint8_t* src, std::uint64_t& off,
                                   bool from_vram, bool use_int8) {
    auto checked_copy = [&](void* dst, const void* s, std::size_t nbytes, cudaMemcpyKind kind, const char* what) {
      const cudaError_t err = cudaMemcpyAsync(dst, s, nbytes, kind, ctx.stream);
      if (err != cudaSuccess) {
        (void)cudaGetLastError();
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
      }
    };
    if (!use_int8) {
      const cudaMemcpyKind copy_kind = from_vram ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
      for (auto& b : st.rec_states) {
        const std::size_t nbytes = b.count * sizeof(float);
        if (nbytes > 0) {
          checked_copy(b.ptr, src + off, nbytes, copy_kind, "restore_gdn_rec_from_parked copy");
          off += nbytes;
        }
      }
      return;
    }
    const auto& c = manifest.config;
    const int num_rows = c.linear_num_value_heads * c.linear_key_head_dim;
    const int v_dim = c.linear_value_head_dim;
    const std::size_t layer_bytes = qwen38_gdn_state_int8_layer_bytes(num_rows, v_dim);
    if (from_vram) {
      for (auto& b : st.rec_states) {
        qwen38_cuda_dequant_gdn_state_i8_to_f32(src + off, b.ptr, num_rows, v_dim, ctx.stream);
        off += layer_bytes;
      }
    } else {
      for (auto& b : st.rec_states) {
        checked_copy(park_gdn_i8_stage.ptr, src + off, layer_bytes, cudaMemcpyHostToDevice,
                     "restore_gdn_rec_from_parked int8 stage H2D");
        qwen38_cuda_dequant_gdn_state_i8_to_f32(park_gdn_i8_stage.ptr, b.ptr, num_rows, v_dim, ctx.stream);
        off += layer_bytes;
      }
    }
  }

  bool pack_kv_to_parked(const Qwen38DenseSession::StateImpl& st, std::uint64_t kv_layer_bytes, std::uint8_t* dst,
                         std::uint64_t& off, cudaMemcpyKind copy_kind) {
    if (kv_layer_bytes == 0) return true;
    if (st.kv_is_fp8) {
      for (const auto& b : st.k_caches_fp8) {
        if (cudaMemcpyAsync(dst + off, b.ptr, static_cast<std::size_t>(kv_layer_bytes), copy_kind, ctx.stream) !=
            cudaSuccess) {
          (void)cudaGetLastError();
          return false;
        }
        off += kv_layer_bytes;
      }
      for (const auto& b : st.v_caches_fp8) {
        if (cudaMemcpyAsync(dst + off, b.ptr, static_cast<std::size_t>(kv_layer_bytes), copy_kind, ctx.stream) !=
            cudaSuccess) {
          (void)cudaGetLastError();
          return false;
        }
        off += kv_layer_bytes;
      }
    } else {
      for (const auto& b : st.k_caches) {
        if (cudaMemcpyAsync(dst + off, b.ptr, static_cast<std::size_t>(kv_layer_bytes), copy_kind, ctx.stream) !=
            cudaSuccess) {
          (void)cudaGetLastError();
          return false;
        }
        off += kv_layer_bytes;
      }
      for (const auto& b : st.v_caches) {
        if (cudaMemcpyAsync(dst + off, b.ptr, static_cast<std::size_t>(kv_layer_bytes), copy_kind, ctx.stream) !=
            cudaSuccess) {
          (void)cudaGetLastError();
          return false;
        }
        off += kv_layer_bytes;
      }
    }
    return true;
  }

  void restore_kv_from_parked(Qwen38DenseSession::StateImpl& st, std::uint64_t kv_layer_bytes, const std::uint8_t* src,
                              std::uint64_t& off, cudaMemcpyKind copy_kind) {
    if (kv_layer_bytes == 0) return;
    auto checked_copy = [&](void* dst, const void* s, std::size_t nbytes, const char* what) {
      const cudaError_t err = cudaMemcpyAsync(dst, s, nbytes, copy_kind, ctx.stream);
      if (err != cudaSuccess) {
        (void)cudaGetLastError();
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
      }
    };
    if (st.kv_is_fp8) {
      for (auto& b : st.k_caches_fp8) {
        checked_copy(b.ptr, src + off, static_cast<std::size_t>(kv_layer_bytes), "restore_kv_from_parked fp8 k");
        off += kv_layer_bytes;
      }
      for (auto& b : st.v_caches_fp8) {
        checked_copy(b.ptr, src + off, static_cast<std::size_t>(kv_layer_bytes), "restore_kv_from_parked fp8 v");
        off += kv_layer_bytes;
      }
    } else {
      for (auto& b : st.k_caches) {
        checked_copy(b.ptr, src + off, static_cast<std::size_t>(kv_layer_bytes), "restore_kv_from_parked bf16 k");
        off += kv_layer_bytes;
      }
      for (auto& b : st.v_caches) {
        checked_copy(b.ptr, src + off, static_cast<std::size_t>(kv_layer_bytes), "restore_kv_from_parked bf16 v");
        off += kv_layer_bytes;
      }
    }
  }

  bool park_session_checkpoint(Qwen38DenseSession& sess, bool is_root_prefix, int* evictions_out,
                               bool is_intermediate = false, bool supersede_ancestors = true) {
    if (!parked_cache || !parked_cache->enabled() || qsa_gpu != nullptr) return false;
    auto& st = *sess.state_;
    if (st.thermal_active || !st.qsa_states.empty()) return false;
    const auto tokens = st.index.committed_tokens();
    const auto mask = st.index.committed_token_mask();
    const std::size_t tc = tokens.size();
    if (tc == 0 || tc > static_cast<std::size_t>(opts.max_ctx)) return false;
    const auto& id = st.index.identity();
    if (!id.is_reusable_with(id)) return false;
    if (parked_cache->contains_exact(id, tokens, mask)) {
      if (!is_intermediate && !st.index.has_tip_logits() && st.tip_hidden_pos == static_cast<int>(tc) - 1) {
        (void)materialize_tip_logits_if_needed(sess, static_cast<int>(tc) - 1);
      }
      const bool have_tip = st.index.has_tip_logits() && st.index.tip_logits_pos() == static_cast<int>(tc) - 1 &&
                            !st.tip_logits.empty();
      (void)parked_cache->upgrade_exact_metadata(id, tokens, mask, is_root_prefix, is_intermediate,
                                                 have_tip ? st.index.tip_logits_pos() : -1,
                                                 have_tip ? std::span<const float>(st.tip_logits)
                                                          : std::span<const float>{},
                                                 supersede_ancestors);
      return false;
    }

    bool use_rec_int8 = false;
    const std::uint64_t gdn_conv_bytes = static_cast<std::uint64_t>(st.gdn_conv_total_floats) * sizeof(float);
    const std::uint64_t gdn_rec_bytes = calc_parked_gdn_rec_bytes(st, use_rec_int8);
    const std::uint64_t kv_elem_bytes = st.kv_is_fp8 ? 1ull : sizeof(__nv_bfloat16);
    const std::size_t num_full_layers = st.kv_is_fp8 ? st.k_caches_fp8.size() : st.k_caches.size();
    const std::uint64_t kv_layer_bytes =
        static_cast<std::uint64_t>(tc) * static_cast<std::uint64_t>(st.kv_stride_elems) * kv_elem_bytes;
    const std::uint64_t kv_k_bytes = static_cast<std::uint64_t>(num_full_layers) * kv_layer_bytes;
    const std::uint64_t kv_v_bytes = kv_k_bytes;
    const std::uint64_t total_bytes = gdn_conv_bytes + gdn_rec_bytes + kv_k_bytes + kv_v_bytes;
    if (total_bytes == 0) return false;

    ctx.bind_to_current_thread();
    const Qwen38PrefixHint incoming_hint{&id, tokens, mask};
    const Qwen38PrefixHint* hint_ptr =
        (supersede_ancestors && !is_root_prefix && !is_intermediate) ? &incoming_hint : nullptr;
    const Qwen38ParkedEntry* existing_dup =
        parked_cache->find_exact_entry(id, tokens, mask, /*is_thermal=*/false);
    bool dest_in_vram = false;
    void* buf = nullptr;
    if (parked_cache->vram_budget_bytes() >= total_bytes) {
      buf = parked_cache->reserve_vram_buffer(static_cast<std::size_t>(total_bytes), evictions_out, hint_ptr,
                                              existing_dup);
      dest_in_vram = (buf != nullptr);
    }
    if (!buf && !is_intermediate && parked_cache->host_budget_bytes() >= total_bytes) {
      buf = parked_cache->reserve_host_buffer(static_cast<std::size_t>(total_bytes), evictions_out, hint_ptr,
                                              existing_dup);
      dest_in_vram = false;
    }
    if (!buf) return false;

    struct ParkedBufGuard {
      Impl* self = nullptr;
      Qwen38ParkedCache* cache = nullptr;
      void* ptr = nullptr;
      std::size_t bytes = 0;
      bool in_vram = false;
      cudaStream_t stream = nullptr;
      bool need_sync = false;
      void release() noexcept { ptr = nullptr; }
      ~ParkedBufGuard() {
        if (ptr && cache) {
          bool sync_failed = false;
          if (need_sync && stream) {
            if (cudaStreamSynchronize(stream) != cudaSuccess) {
              (void)cudaGetLastError();
              sync_failed = true;
              if (!in_vram && self) self->pinned_host_pool.mark_unsynced(ptr);
            } else if (self) {
              self->release_retained_host_bufs_after_sync();
            }
          }
          cache->release_uncommitted_buffer(ptr, in_vram, bytes, sync_failed);
        }
      }
    } buf_guard{this, parked_cache.get(), buf, static_cast<std::size_t>(total_bytes), dest_in_vram, ctx.stream, false};

    const cudaMemcpyKind copy_kind = dest_in_vram ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;
    auto* dst = static_cast<std::uint8_t*>(buf);
    std::uint64_t off = 0;
    buf_guard.need_sync = true;
    for (const auto& b : st.conv_states) {
      const std::size_t nbytes = b.count * sizeof(float);
      if (nbytes > 0) {
        if (cudaMemcpyAsync(dst + off, b.ptr, nbytes, copy_kind, ctx.stream) != cudaSuccess) {
          (void)cudaGetLastError();
          return false;
        }
        off += nbytes;
      }
    }
    if (!pack_gdn_rec_to_parked(st, dst, off, dest_in_vram, use_rec_int8)) {
      return false;
    }
    if (!pack_kv_to_parked(st, kv_layer_bytes, dst, off, copy_kind)) {
      return false;
    }
    // Synchronize before publication for BOTH VRAM and Host destinations so a failing quantizer or D2D/D2H
    // copy never publishes a corrupt checkpoint or retires a live predecessor.
    if (cudaStreamSynchronize(ctx.stream) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    release_retained_host_bufs_after_sync();
    buf_guard.need_sync = false;

    if (!is_intermediate && !st.index.has_tip_logits() && st.tip_hidden_pos == static_cast<int>(tc) - 1) {
      (void)materialize_tip_logits_if_needed(sess, static_cast<int>(tc) - 1);
    }

    Qwen38ParkedEntry entry;
    entry.identity = id;
    entry.tokens.assign(tokens.begin(), tokens.end());
    entry.token_mask.assign(mask.begin(), mask.end());
    entry.is_root_prefix = is_root_prefix;
    entry.is_intermediate = is_intermediate;
    entry.supersede_ancestors = supersede_ancestors;
    if (st.index.has_tip_logits() && st.index.tip_logits_pos() == static_cast<int>(tc) - 1 &&
        !st.tip_logits.empty()) {
      entry.has_tip_logits = true;
      entry.tip_logits_pos = st.index.tip_logits_pos();
      entry.tip_logits = st.tip_logits;
    }
    entry.payload.ptr = buf;
    entry.payload.gdn_conv_bytes = gdn_conv_bytes;
    entry.payload.gdn_rec_bytes = gdn_rec_bytes;
    entry.payload.kv_k_bytes = kv_k_bytes;
    entry.payload.kv_v_bytes = kv_v_bytes;
    entry.payload.gdn_rec_int8 = use_rec_int8;
    entry.payload.kv_fp8 = st.kv_is_fp8;
    entry.in_vram = dest_in_vram;
    buf_guard.release();
    return parked_cache->commit_entry(std::move(entry), evictions_out);
  }

  bool restore_parked_checkpoint(Qwen38DenseSession& sess, const Qwen38ParkedEntry& entry, bool from_vram) {
    const auto t0 = std::chrono::steady_clock::now();
    ctx.bind_to_current_thread();
    auto& st = *sess.state_;
    if (session_needs_reset(st)) {
      throw std::logic_error("restore_parked_checkpoint: session requires reset() after prior failure");
    }
    if (qsa_gpu != nullptr || !st.qsa_states.empty()) return false;
    if (entry.payload.kv_fp8 != st.kv_is_fp8) {
      throw std::logic_error("restore_parked_checkpoint: KV format mismatch");
    }
    if (!ensure_host_gdn_i8_stage_for_restore(from_vram, entry.payload.gdn_rec_int8)) {
      return false;
    }
    const std::size_t tc = entry.tokens.size();
    const std::uint64_t kv_elem_bytes = st.kv_is_fp8 ? 1ull : sizeof(__nv_bfloat16);
    const std::uint64_t kv_layer_bytes =
        static_cast<std::uint64_t>(tc) * static_cast<std::uint64_t>(st.kv_stride_elems) * kv_elem_bytes;
    const cudaMemcpyKind copy_kind = from_vram ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
    const auto* src = static_cast<const std::uint8_t*>(entry.payload.ptr);
    struct RestoreGuard {
      Impl* self = nullptr;
      Qwen38DenseSession::StateImpl* st = nullptr;
      void* host_src_ptr = nullptr;
      bool armed = false;
      ~RestoreGuard() {
        if (!armed || !st) return;
        const bool drained = (self != nullptr) && self->try_sync_compute_stream_noexcept();
        if (!drained && host_src_ptr && self) {
          self->pinned_host_pool.mark_unsynced(host_src_ptr);
        }
        st->needs_reset = true;
        st->thermal_active = false;
        st->thermal_logical_len = 0;
        st->thermal_active_len = 0;
        st->thermal_slot_logical_pos.clear();
        st->thermal_slot_rope_pos.clear();
        st->thermal_slot_token_ids.clear();
        st->checkpoints.clear();
        st->tip_logits.clear();
        st->tip_hidden_pos = -1;
        st->verify_snap.valid = false;
        st->verify_snap.token_count = 0;
        for (auto& qs : st->qsa_states) {
          if (qs) qs->set_valid_tokens(0);
        }
        st->index.reset(ingine::model::BackendStateIdentity{});
      }
    } restore_guard{this, &st, from_vram ? nullptr : entry.payload.ptr, true};
    std::uint64_t off = 0;
    for (auto& b : st.conv_states) {
      const std::size_t nbytes = b.count * sizeof(float);
      if (nbytes > 0) {
        const cudaError_t err = cudaMemcpyAsync(b.ptr, src + off, nbytes, copy_kind, ctx.stream);
        if (err != cudaSuccess) {
          (void)cudaGetLastError();
          throw std::runtime_error(std::string("restore_parked_checkpoint conv copy failed: ") +
                                   cudaGetErrorString(err));
        }
        off += nbytes;
      }
    }
    restore_gdn_rec_from_parked(st, src, off, from_vram, entry.payload.gdn_rec_int8);
    restore_kv_from_parked(st, kv_layer_bytes, src, off, copy_kind);
    // Synchronize for BOTH VRAM and Host tiers before publishing metadata so D2D or int8 dequant
    // failures cannot escape RestoreGuard invalidation.
    if (!try_sync_compute_stream_noexcept()) {
      throw std::runtime_error(from_vram ? "restore_parked_checkpoint VRAM D2D sync failed"
                                         : "restore_parked_checkpoint host H2D sync failed");
    }

    std::vector<SavedCheckpoint>().swap(st.checkpoints);
    st.thermal_active = false;
    st.thermal_logical_len = 0;
    st.thermal_active_len = 0;
    st.thermal_slot_logical_pos.clear();
    st.thermal_slot_rope_pos.clear();
    st.thermal_slot_token_ids.clear();
    st.kvarn_mid_start = 0;
    st.kvarn_mid_end = 0;
    st.kvarn_stats_fitted = false;
    st.kvarn_poisoned_bf16_middle = false;
    st.index.reset(entry.identity);
    st.index.append_committed(entry.tokens, entry.token_mask);
    st.tip_hidden_pos = -1;
    if (entry.has_tip_logits && entry.tip_logits_pos == static_cast<int>(tc) - 1 && !entry.tip_logits.empty()) {
      st.tip_logits = entry.tip_logits;
      st.index.set_tip_logits(entry.tip_logits_pos);
    } else {
      st.tip_logits.clear();
      st.index.clear_tip_logits();
    }
    restore_guard.armed = false;

    const std::uint64_t total_bytes = entry.payload.total_bytes();
    st.last_restore_bytes = total_bytes;
    st.last_restore_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (parked_cache) {
      parked_cache->record_restore_bytes(total_bytes, from_vram);
    }
    return true;
  }

  bool park_thermal_checkpoint(Qwen38DenseSession& sess, const ingine::model::BackendStateIdentity& id,
                               std::span<const std::int32_t> logical_tokens, std::span<const std::uint8_t> token_mask,
                               const Qwen38ThermalConfig& cfg, bool hadamard_h256_kv,
                               std::shared_ptr<ingine::thermal_multi::DeepMetalMultiStore> store, bool is_root_prefix,
                               bool is_intermediate, int* evictions_out) {
    if (!parked_cache || !parked_cache->enabled() || !store || qsa_gpu != nullptr) return false;
    auto& st = *sess.state_;
    if (!st.qsa_states.empty()) return false;
    if (!st.thermal_active || st.thermal_active_len <= 0 ||
        st.thermal_logical_len != static_cast<std::int64_t>(logical_tokens.size())) {
      return false;
    }
    if (!id.is_reusable_with(id) || logical_tokens.empty()) return false;

    const Qwen38PrefixHint incoming_hint{&id, logical_tokens, token_mask};
    const Qwen38PrefixHint* hint_ptr = (!is_root_prefix && !is_intermediate) ? &incoming_hint : nullptr;
    const Qwen38ParkedEntry* existing_dup =
        parked_cache->find_exact_entry(id, logical_tokens, token_mask, /*is_thermal=*/true);
    const std::uint64_t store_bytes = store->used_ram_bytes();
    if (thermal_ram_budget_bytes > 0 && store_bytes > thermal_ram_budget_bytes) return false;
    // When ColdVramPool tracks unique MultiParkedPages atomically, `store` is already counted in live_host_bytes.
    const std::uint64_t extra_host = (store->cold_payload_tier() == cold_payload_tier) ? 0ull : store_bytes;
    enforce_thermal_host_ram_budget(extra_host, evictions_out, hint_ptr, existing_dup);

    bool use_rec_int8 = false;
    const std::uint64_t gdn_conv_bytes = static_cast<std::uint64_t>(st.gdn_conv_total_floats) * sizeof(float);
    const std::uint64_t gdn_rec_bytes = calc_parked_gdn_rec_bytes(st, use_rec_int8);
    const std::uint64_t kv_elem_bytes = st.kv_is_fp8 ? 1ull : sizeof(__nv_bfloat16);
    const std::size_t num_full_layers = st.kv_is_fp8 ? st.k_caches_fp8.size() : st.k_caches.size();
    const std::uint64_t kv_layer_bytes = static_cast<std::uint64_t>(st.thermal_active_len) *
                                         static_cast<std::uint64_t>(st.kv_stride_elems) * kv_elem_bytes;
    const std::uint64_t kv_k_bytes = static_cast<std::uint64_t>(num_full_layers) * kv_layer_bytes;
    const std::uint64_t kv_v_bytes = kv_k_bytes;
    const std::uint64_t total_bytes = gdn_conv_bytes + gdn_rec_bytes + kv_k_bytes + kv_v_bytes;
    if (total_bytes == 0) return false;

    ctx.bind_to_current_thread();
    bool dest_in_vram = false;
    void* buf = nullptr;
    if (parked_cache->vram_budget_bytes() >= total_bytes) {
      buf = parked_cache->reserve_vram_buffer(static_cast<std::size_t>(total_bytes), evictions_out, hint_ptr,
                                              existing_dup);
      dest_in_vram = (buf != nullptr);
    }
    if (!buf && !is_intermediate && parked_cache->host_budget_bytes() >= total_bytes) {
      buf = parked_cache->reserve_host_buffer(static_cast<std::size_t>(total_bytes), evictions_out, hint_ptr,
                                              existing_dup);
      dest_in_vram = false;
    }
    if (!buf) return false;

    struct ParkedBufGuard {
      Impl* self = nullptr;
      Qwen38ParkedCache* cache = nullptr;
      void* ptr = nullptr;
      std::size_t bytes = 0;
      bool in_vram = false;
      cudaStream_t stream = nullptr;
      bool need_sync = false;
      void release() noexcept { ptr = nullptr; }
      ~ParkedBufGuard() {
        if (ptr && cache) {
          bool sync_failed = false;
          if (need_sync && stream) {
            if (cudaStreamSynchronize(stream) != cudaSuccess) {
              (void)cudaGetLastError();
              sync_failed = true;
              if (!in_vram && self) self->pinned_host_pool.mark_unsynced(ptr);
            } else if (self) {
              self->release_retained_host_bufs_after_sync();
            }
          }
          cache->release_uncommitted_buffer(ptr, in_vram, bytes, sync_failed);
        }
      }
    } buf_guard{this, parked_cache.get(), buf, static_cast<std::size_t>(total_bytes), dest_in_vram, ctx.stream, false};

    const cudaMemcpyKind copy_kind = dest_in_vram ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;
    auto* dst = static_cast<std::uint8_t*>(buf);
    std::uint64_t off = 0;
    buf_guard.need_sync = true;
    for (const auto& b : st.conv_states) {
      const std::size_t nbytes = b.count * sizeof(float);
      if (nbytes > 0) {
        if (cudaMemcpyAsync(dst + off, b.ptr, nbytes, copy_kind, ctx.stream) != cudaSuccess) {
          (void)cudaGetLastError();
          return false;
        }
        off += nbytes;
      }
    }
    if (!pack_gdn_rec_to_parked(st, dst, off, dest_in_vram, use_rec_int8)) {
      return false;
    }
    if (!pack_kv_to_parked(st, kv_layer_bytes, dst, off, copy_kind)) {
      return false;
    }
    // Synchronize before publication for BOTH VRAM and Host destinations so a failing quantizer or D2D/D2H
    // copy never publishes a corrupt checkpoint or retires a live predecessor.
    if (cudaStreamSynchronize(ctx.stream) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    release_retained_host_bufs_after_sync();
    buf_guard.need_sync = false;

    Qwen38ThermalSnapshot snap;
    snap.active_len = st.thermal_active_len;
    snap.logical_len = st.thermal_logical_len;
    snap.micro_page_tokens = cfg.micro_page_tokens;
    snap.n_sinks = cfg.n_sinks;
    snap.rope_mode = static_cast<std::uint8_t>(cfg.rope_mode);
    snap.hadamard_h256_kv = hadamard_h256_kv;
    snap.slot_logical_pos = st.thermal_slot_logical_pos;
    snap.slot_rope_pos = st.thermal_slot_rope_pos;
    snap.slot_token_ids = st.thermal_slot_token_ids;
    snap.store_owner = std::move(store);
    snap.store_ram_bytes = store_bytes;

    Qwen38ParkedEntry entry;
    entry.identity = id;
    entry.tokens.assign(logical_tokens.begin(), logical_tokens.end());
    entry.token_mask.assign(token_mask.begin(), token_mask.end());
    entry.is_root_prefix = is_root_prefix;
    entry.is_thermal = true;
    entry.is_intermediate = is_intermediate;
    entry.has_tip_logits = false;
    entry.tip_logits_pos = -1;
    entry.payload.ptr = buf;
    entry.payload.gdn_conv_bytes = gdn_conv_bytes;
    entry.payload.gdn_rec_bytes = gdn_rec_bytes;
    entry.payload.kv_k_bytes = kv_k_bytes;
    entry.payload.kv_v_bytes = kv_v_bytes;
    entry.payload.gdn_rec_int8 = use_rec_int8;
    entry.payload.kv_fp8 = st.kv_is_fp8;
    entry.thermal = std::move(snap);
    entry.in_vram = dest_in_vram;
    buf_guard.release();
    const bool ok = parked_cache->commit_entry(std::move(entry), evictions_out);
    if (!ok) trim_glibc_heap();
    return ok;
  }

  bool restore_thermal_checkpoint(Qwen38DenseSession& sess, const Qwen38ParkedEntry& entry, bool from_vram) {
    const auto t0 = std::chrono::steady_clock::now();
    ctx.bind_to_current_thread();
    auto& st = *sess.state_;
    if (session_needs_reset(st)) {
      throw std::logic_error("restore_thermal_checkpoint: session requires reset() after prior failure");
    }
    if (qsa_gpu != nullptr || !st.qsa_states.empty()) return false;
    if (entry.payload.kv_fp8 != st.kv_is_fp8) {
      throw std::logic_error("restore_thermal_checkpoint: KV format mismatch");
    }
    if (!ensure_host_gdn_i8_stage_for_restore(from_vram, entry.payload.gdn_rec_int8)) {
      return false;
    }
    const auto& snap = *entry.thermal;
    const std::uint64_t kv_elem_bytes = st.kv_is_fp8 ? 1ull : sizeof(__nv_bfloat16);
    const std::uint64_t kv_layer_bytes = static_cast<std::uint64_t>(snap.active_len) *
                                         static_cast<std::uint64_t>(st.kv_stride_elems) * kv_elem_bytes;
    const cudaMemcpyKind copy_kind = from_vram ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
    const auto* src = static_cast<const std::uint8_t*>(entry.payload.ptr);
    struct ThermalRestoreGuard {
      Impl* self = nullptr;
      Qwen38DenseSession::StateImpl* st = nullptr;
      void* host_src_ptr = nullptr;
      bool armed = false;
      ~ThermalRestoreGuard() {
        if (!armed || !st) return;
        const bool drained = (self != nullptr) && self->try_sync_compute_stream_noexcept();
        if (!drained && host_src_ptr && self) {
          self->pinned_host_pool.mark_unsynced(host_src_ptr);
        }
        st->needs_reset = true;
        st->thermal_active = false;
        st->thermal_logical_len = 0;
        st->thermal_active_len = 0;
        st->thermal_slot_logical_pos.clear();
        st->thermal_slot_rope_pos.clear();
        st->thermal_slot_token_ids.clear();
        st->checkpoints.clear();
        st->tip_logits.clear();
        st->tip_hidden_pos = -1;
        st->verify_snap.valid = false;
        st->verify_snap.token_count = 0;
        st->index.reset(ingine::model::BackendStateIdentity{});
      }
    } restore_guard{this, &st, from_vram ? nullptr : entry.payload.ptr, true};
    std::uint64_t off = 0;
    for (auto& b : st.conv_states) {
      const std::size_t nbytes = b.count * sizeof(float);
      if (nbytes > 0) {
        const cudaError_t err = cudaMemcpyAsync(b.ptr, src + off, nbytes, copy_kind, ctx.stream);
        if (err != cudaSuccess) {
          (void)cudaGetLastError();
          throw std::runtime_error(std::string("restore_thermal_checkpoint conv copy failed: ") +
                                   cudaGetErrorString(err));
        }
        off += nbytes;
      }
    }
    restore_gdn_rec_from_parked(st, src, off, from_vram, entry.payload.gdn_rec_int8);
    restore_kv_from_parked(st, kv_layer_bytes, src, off, copy_kind);
    // Synchronize for BOTH VRAM and Host tiers before publishing metadata so D2D or int8 dequant
    // failures cannot escape ThermalRestoreGuard invalidation.
    if (!try_sync_compute_stream_noexcept()) {
      throw std::runtime_error(from_vram ? "restore_thermal_checkpoint VRAM D2D sync failed"
                                         : "restore_thermal_checkpoint host H2D sync failed");
    }

    std::vector<SavedCheckpoint>().swap(st.checkpoints);
    st.thermal_active = true;
    st.thermal_active_len = snap.active_len;
    st.thermal_logical_len = snap.logical_len;
    st.thermal_slot_logical_pos = snap.slot_logical_pos;
    st.thermal_slot_rope_pos = snap.slot_rope_pos;
    st.thermal_slot_token_ids = snap.slot_token_ids;
    st.index.reset(entry.identity);
    st.tip_logits.clear();
    st.index.clear_tip_logits();
    st.tip_hidden_pos = -1;
    restore_guard.armed = false;

    const std::uint64_t total_bytes = entry.payload.total_bytes();
    st.last_restore_bytes = total_bytes;
    st.last_restore_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (parked_cache) {
      parked_cache->record_restore_bytes(total_bytes, from_vram);
    }
    return true;
  }

  void thermal_rehydrate_and_prefill_query(Qwen38DenseSession& session, std::span<const std::int32_t> query_tokens,
                                           int max_new_tokens, const Qwen38ThermalConfig& cfg,
                                           const ingine::thermal_multi::DeepMetalMultiStore& store,
                                           std::vector<float>& logits_out, Qwen38ThermalStats& stats) {
    ctx.bind_to_current_thread();
    const auto& c = manifest.config;
    const int V = c.vocab_size;
    const int num_full = c.num_full_layers;
    const int kv_dim = c.full_kv_proj_out_dim();
    const int attn_dim = c.num_attention_heads * c.head_dim;
    if (max_new_tokens < 0 || cfg.n_sinks < 0 || cfg.recent_tail < 0 ||
        query_tokens.size() > static_cast<std::size_t>(opts.max_ctx)) {
      throw std::invalid_argument(
          "rehydrate_and_generate_thermal: invalid max_new_tokens, negative n_sinks/recent_tail, or query exceeds max_ctx");
    }
    const auto& store_geom = store.geometry();
    if (store_geom.num_full_layers != num_full || store_geom.num_q_heads != c.num_attention_heads ||
        store_geom.num_kv_heads != c.num_key_value_heads || store_geom.head_dim != c.head_dim ||
        store_geom.rotary_dim != c.rotary_dim || cfg.micro_page_tokens <= 0 ||
        store_geom.micro_page_tokens != cfg.micro_page_tokens || store_geom.aux_idx_dim != 0 ||
        store_geom.mla_shared_kv) {
      throw std::invalid_argument(
          "rehydrate_and_generate_thermal: DeepMetalMultiStore geometry is unsupported or mismatches qwen38 config");
    }
    const int Q = static_cast<int>(query_tokens.size());
    for (std::int32_t tid : query_tokens) {
      if (tid < 0 || tid >= V) {
        throw std::invalid_argument("rehydrate_and_generate_thermal: query token id out of vocab range");
      }
    }

    auto& st = *session.state_;
    if (session_needs_reset(st)) {
      throw std::logic_error("rehydrate_and_generate_thermal: session requires reset() after prior failure");
    }
    if (!st.thermal_active) {
      throw std::logic_error("rehydrate_and_generate_thermal: session was not populated via stream_prefill_thermal");
    }
    const std::int64_t need_ctx_64 = static_cast<std::int64_t>(st.thermal_active_len) + static_cast<std::int64_t>(Q) +
                                     static_cast<std::int64_t>(max_new_tokens);
    if (need_ctx_64 > static_cast<std::int64_t>(opts.max_ctx)) {
      throw std::invalid_argument(
          "rehydrate_and_generate_thermal: active_len + query + max_new_tokens exceeds backend max_ctx");
    }

    const int step_cap = std::max(1, opts.prefill_chunk);

    // Once query probe, KV splice, or query prefill mutates GPU state, any exceptional exit before
    // completion would leave a partially mutated session; drain the stream and invalidate thermal state.
    struct ThermalRehydSessionGuard {
      Impl* self = nullptr;
      Qwen38DenseSession::StateImpl* st = nullptr;
      bool armed = false;
      ~ThermalRehydSessionGuard() {
        if (!armed || !st) return;
        if (self) (void)self->try_sync_compute_stream_noexcept();
        st->needs_reset = true;
        st->thermal_active = false;
        st->thermal_active_len = 0;
        st->thermal_logical_len = 0;
        st->thermal_slot_logical_pos.clear();
        st->thermal_slot_rope_pos.clear();
        st->thermal_slot_token_ids.clear();
        st->tip_logits.clear();
        st->tip_hidden_pos = -1;
        st->index.clear_tip_logits();
      }
    } rehyd_session_guard{this, &st, false};

    auto checked_rehyd_copy = [&](void* dst, const void* src, std::size_t nbytes, cudaMemcpyKind kind,
                                  const char* what) {
      const cudaError_t err = cudaMemcpyAsync(dst, src, nbytes, kind, ctx.stream);
      if (err != cudaSuccess) {
        (void)cudaGetLastError();
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
      }
    };
    auto checked_rehyd_sync = [&](const char* what) {
      const cudaError_t err = cudaStreamSynchronize(ctx.stream);
      if (err != cudaSuccess) {
        (void)cudaGetLastError();
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
      }
      release_retained_host_bufs_after_sync();
    };

    if (store.page_count() > 0 && cfg.rehydrate_top_k > 0) {
      if (st.gdn_conv_total_floats > 0 && thermal_saved_conv_dev.count < st.gdn_conv_total_floats) {
        thermal_saved_conv_dev.allocate(st.gdn_conv_total_floats);
      }
      if (st.gdn_rec_total_floats > 0 && thermal_saved_rec_dev.count < st.gdn_rec_total_floats) {
        thermal_saved_rec_dev.allocate(st.gdn_rec_total_floats);
      }
      {
        std::size_t off_c = 0;
        for (const auto& b : st.conv_states) {
          if (b.count > 0) {
            checked_rehyd_copy(thermal_saved_conv_dev.ptr + off_c, b.ptr, b.count * sizeof(float),
                               cudaMemcpyDeviceToDevice, "thermal rehydrate save conv D2D");
            off_c += b.count;
          }
        }
        std::size_t off_r = 0;
        for (const auto& b : st.rec_states) {
          if (b.count > 0) {
            checked_rehyd_copy(thermal_saved_rec_dev.ptr + off_r, b.ptr, b.count * sizeof(float),
                               cudaMemcpyDeviceToDevice, "thermal rehydrate save rec D2D");
            off_r += b.count;
          }
        }
      }

      const int pre_active = st.thermal_active_len;
      const std::int64_t pre_logical = st.thermal_logical_len;

      rehyd_session_guard.armed = true;
      const auto t_p0 = std::chrono::steady_clock::now();
      auto q_tap_stage = std::make_shared<std::vector<std::vector<float>>>(
          static_cast<std::size_t>(num_full),
          std::vector<float>(static_cast<std::size_t>(Q) * static_cast<std::size_t>(attn_dim), 0.0f));
      // Retain BEFORE launching probe chunks so nested forward_chunk_thermal retentions can never
      // consume spare capacity and ~QTapDrainGuard never allocates during stack unwind.
      retain_host_buf_before_async(q_tap_stage);
      struct QTapDrainGuard {
        Impl* self = nullptr;
        bool armed = false;
        ~QTapDrainGuard() {
          if (!armed || !self) return;
          (void)self->try_sync_compute_stream_noexcept();
        }
      } q_tap_drain{this, true};
      for (int off = 0; off < Q; off += step_cap) {
        const int M = std::min(step_cap, Q - off);
        const int phys_pos = pre_active + off;
        const std::int64_t rope_pos = (cfg.rope_mode == ingine::thermal_multi::SparseRopeMode::CompactSlotPos)
                                          ? static_cast<std::int64_t>(phys_pos)
                                          : (pre_logical + static_cast<std::int64_t>(off));
        forward_chunk_thermal(session,
                              query_tokens.subspan(static_cast<std::size_t>(off), static_cast<std::size_t>(M)),
                              phys_pos, rope_pos, false, nullptr, q_tap_stage.get(), static_cast<std::size_t>(off));
      }
      checked_rehyd_sync("thermal rehydrate query probe sync");
      q_tap_drain.armed = false;
      stats.query_probe_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_p0).count();

      const int n_probe = std::min(Q, std::max(1, cfg.max_query_probe_tokens));
      const int probe_row0 = Q - n_probe;
      std::vector<std::vector<float>> q_probe(static_cast<std::size_t>(num_full));
      for (int l = 0; l < num_full; ++l) {
        const float* src = (*q_tap_stage)[static_cast<std::size_t>(l)].data() +
                           static_cast<std::size_t>(probe_row0) * static_cast<std::size_t>(attn_dim);
        q_probe[static_cast<std::size_t>(l)].assign(
            src, src + static_cast<std::size_t>(n_probe) * static_cast<std::size_t>(attn_dim));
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
      const std::int64_t max_kv_for_splice_64 =
          static_cast<std::int64_t>(opts.max_ctx) - static_cast<std::int64_t>(Q) -
          static_cast<std::int64_t>(max_new_tokens);
      if (max_kv_for_splice_64 < 0) {
        throw std::invalid_argument("rehydrate_and_generate_thermal: query + max_new_tokens exceeds backend max_ctx");
      }
      const int min_tail = std::min(cfg.recent_tail, pre_active - S_len);
      const std::int64_t max_rehyd_64 = std::max<std::int64_t>(
          0, max_kv_for_splice_64 - static_cast<std::int64_t>(S_len) - static_cast<std::int64_t>(min_tail));

      std::vector<int> splice_pids;
      std::int64_t R_len_64 = 0;
      for (int pid : pids) {
        const int nt = store.page(pid).n_tokens;
        if (nt > 0 && R_len_64 + static_cast<std::int64_t>(nt) <= max_rehyd_64) {
          splice_pids.push_back(pid);
          R_len_64 += static_cast<std::int64_t>(nt);
        }
      }
      const int R_len = static_cast<int>(R_len_64);
      const int T_len = static_cast<int>(std::min<std::int64_t>(
          static_cast<std::int64_t>(pre_active - S_len),
          std::max<std::int64_t>(0, max_kv_for_splice_64 - static_cast<std::int64_t>(S_len) - R_len_64)));
      const std::int64_t new_active_64 =
          static_cast<std::int64_t>(S_len) + R_len_64 + static_cast<std::int64_t>(T_len);
      if (new_active_64 < 0 ||
          new_active_64 + static_cast<std::int64_t>(Q) + static_cast<std::int64_t>(max_new_tokens) >
              static_cast<std::int64_t>(opts.max_ctx)) {
        throw std::invalid_argument(
            "rehydrate_and_generate_thermal: spliced KV + query + max_new_tokens exceeds backend max_ctx");
      }
      const int new_active_len = static_cast<int>(new_active_64);

      const auto& geom = store.geometry();
      const bool can_gpu_rehyd =
          opts.use_gpu_thermal_rehyd && !geom.mla_shared_kv && geom.aux_idx_dim == 0 && c.head_dim > 0 &&
          c.head_dim <= 256 && (256 % c.head_dim == 0) && (!geom.hadamard_h256_kv || (kv_dim % 256 == 0)) &&
          std::all_of(splice_pids.begin(), splice_pids.end(), [&](int pid) {
            const auto& pg = store.page(pid);
            return !pg.is_externally_backed() ||
                   (cold_payload_tier != nullptr && store.cold_payload_tier() == cold_payload_tier);
          });

      struct RehydHostStage {
        std::vector<int> tail_src_slots;
        std::vector<std::int64_t> tail_delta_pos;
        std::vector<std::int64_t> rehyd_rope;
        std::vector<std::vector<float>> rehyd_k_all;
        std::vector<std::vector<float>> rehyd_v_all;
        std::vector<std::uint8_t*> host_k_fp8_ptrs;
        std::vector<std::uint8_t*> host_v_fp8_ptrs;
        std::vector<__nv_bfloat16*> host_k_bf16_ptrs;
        std::vector<__nv_bfloat16*> host_v_bf16_ptrs;
        std::vector<std::uint8_t> host_q4_staging;
        std::vector<std::uint32_t> crc_host;
      };
      auto rehyd_stage = std::make_shared<RehydHostStage>();
      retain_host_buf_before_async(rehyd_stage);
      rehyd_stage->rehyd_rope.resize(static_cast<std::size_t>(R_len));
      rehyd_stage->tail_src_slots.resize(static_cast<std::size_t>(T_len));
      rehyd_stage->tail_delta_pos.resize(static_cast<std::size_t>(T_len));

      std::vector<std::int64_t> rehyd_logical(static_cast<std::size_t>(R_len));
      std::vector<const std::uint8_t*> gpu_page_ptrs;
      std::vector<int> gpu_page_tokens;

      struct RehydDrainGuard {
        Impl* self = nullptr;
        bool armed = false;
        ~RehydDrainGuard() {
          if (!armed || !self) return;
          (void)self->try_sync_compute_stream_noexcept();
        }
      } splice_drain{this, false};

      if (R_len > 0 && can_gpu_rehyd) {
        const std::size_t n_pages = splice_pids.size();
        const std::size_t q4_row = geom.q4_row_bytes();
        gpu_page_ptrs.resize(n_pages, nullptr);
        gpu_page_tokens.resize(n_pages, 0);
        std::vector<std::size_t> gpu_page_bytes(n_pages, 0u);
        std::size_t host_stage_total = 0u;
        for (std::size_t i = 0; i < n_pages; ++i) {
          const auto& pg = store.page(splice_pids[i]);
          const std::size_t expected =
              2u * static_cast<std::size_t>(num_full) * static_cast<std::size_t>(pg.n_tokens) * q4_row;
          const std::size_t actual = pg.payload_bytes();
          if (actual != expected) {
            throw std::runtime_error("rehydrate_and_generate_thermal: CRC32C rehydration failed for page " +
                                     std::to_string(splice_pids[i]));
          }
          gpu_page_tokens[i] = pg.n_tokens;
          gpu_page_bytes[i] = actual;
          if (!pg.is_externally_backed()) {
            host_stage_total += actual;
          }
        }
        if (host_stage_total > 0u && thermal_rehyd_q4_staging_dev.count < host_stage_total) {
          thermal_rehyd_q4_staging_dev.allocate(host_stage_total);
        }
        rehyd_stage->host_q4_staging.resize(host_stage_total);
        std::size_t stage_off = 0u;
        int r_cur = 0;
        for (std::size_t i = 0; i < n_pages; ++i) {
          const auto& pg = store.page(splice_pids[i]);
          if (pg.is_externally_backed()) {
            gpu_page_ptrs[i] = static_cast<const std::uint8_t*>(pg.external_payload.get());
          } else {
            std::uint8_t* h_src = rehyd_stage->host_q4_staging.data() + stage_off;
            std::memcpy(h_src, pg.q4_payload.data(), gpu_page_bytes[i]);
            std::uint8_t* dst = thermal_rehyd_q4_staging_dev.ptr + stage_off;
            splice_drain.armed = true;
            checked_rehyd_copy(dst, h_src, gpu_page_bytes[i], cudaMemcpyHostToDevice,
                               "thermal rehydrate q4 stage H2D");
            gpu_page_ptrs[i] = dst;
            stage_off += gpu_page_bytes[i];
          }
          for (int k = 0; k < pg.n_tokens; ++k) {
            const std::int64_t lp = pg.logical_start + static_cast<std::int64_t>(k);
            rehyd_logical[static_cast<std::size_t>(r_cur + k)] = lp;
            rehyd_stage->rehyd_rope[static_cast<std::size_t>(r_cur + k)] =
                (cfg.rope_mode == ingine::thermal_multi::SparseRopeMode::CompactSlotPos)
                    ? static_cast<std::int64_t>(S_len + r_cur + k)
                    : lp;
          }
          r_cur += pg.n_tokens;
        }

        // Fail-closed GPU CRC32C check across all selected pages BEFORE mutating active KV caches.
        if (thermal_crc_dev.count < kQwen38Crc32cScratchU32) {
          thermal_crc_dev.allocate(kQwen38Crc32cScratchU32);
        }
        if (thermal_rehyd_crc_out_dev.count < n_pages) {
          thermal_rehyd_crc_out_dev.allocate(n_pages);
        }
        for (std::size_t i = 0; i < n_pages; ++i) {
          qwen38_cuda_crc32c_async(gpu_page_ptrs[i], gpu_page_bytes[i], thermal_crc_dev.ptr, ctx.stream,
                                   thermal_rehyd_crc_out_dev.ptr + i);
        }
        rehyd_stage->crc_host.assign(n_pages, 0u);
        splice_drain.armed = true;
        checked_rehyd_copy(rehyd_stage->crc_host.data(), thermal_rehyd_crc_out_dev.ptr,
                           n_pages * sizeof(std::uint32_t), cudaMemcpyDeviceToHost, "thermal rehydrate crc D2H");
        checked_rehyd_sync("thermal rehydrate crc sync");
        splice_drain.armed = false;
        // Re-retain rehyd_stage after the CRC sync cleared the retention vector so subsequent tail,
        // RoPE, and pointer-table uploads remain owned across any failed splice drain.
        retain_host_buf_before_async(rehyd_stage);
        for (std::size_t i = 0; i < n_pages; ++i) {
          if (rehyd_stage->crc_host[i] != store.page(splice_pids[i]).payload_crc32c) {
            throw std::runtime_error("rehydrate_and_generate_thermal: CRC32C rehydration failed for page " +
                                     std::to_string(splice_pids[i]));
          }
        }
      } else if (R_len > 0) {
        rehyd_stage->rehyd_k_all.assign(
            static_cast<std::size_t>(num_full),
            std::vector<float>(static_cast<std::size_t>(R_len) * static_cast<std::size_t>(kv_dim)));
        rehyd_stage->rehyd_v_all.assign(
            static_cast<std::size_t>(num_full),
            std::vector<float>(static_cast<std::size_t>(R_len) * static_cast<std::size_t>(kv_dim)));
        int r_cur = 0;
        std::vector<std::vector<float>> pk, pv;
        for (int pid : splice_pids) {
          if (!store.rehydrate_page_f32(pid, pk, pv, nullptr)) {
            throw std::runtime_error("rehydrate_and_generate_thermal: CRC32C rehydration failed for page " +
                                     std::to_string(pid));
          }
          const auto& pg = store.page(pid);
          const int nt = pg.n_tokens;
          const std::size_t floats = static_cast<std::size_t>(nt) * static_cast<std::size_t>(kv_dim);
          for (int l = 0; l < num_full; ++l) {
            std::memcpy(rehyd_stage->rehyd_k_all[static_cast<std::size_t>(l)].data() +
                            static_cast<std::size_t>(r_cur) * static_cast<std::size_t>(kv_dim),
                        pk[static_cast<std::size_t>(l)].data(), floats * sizeof(float));
            std::memcpy(rehyd_stage->rehyd_v_all[static_cast<std::size_t>(l)].data() +
                            static_cast<std::size_t>(r_cur) * static_cast<std::size_t>(kv_dim),
                        pv[static_cast<std::size_t>(l)].data(), floats * sizeof(float));
          }
          for (int i = 0; i < nt; ++i) {
            const std::int64_t lp = pg.logical_start + static_cast<std::int64_t>(i);
            rehyd_logical[static_cast<std::size_t>(r_cur + i)] = lp;
            rehyd_stage->rehyd_rope[static_cast<std::size_t>(r_cur + i)] =
                (cfg.rope_mode == ingine::thermal_multi::SparseRopeMode::CompactSlotPos)
                    ? static_cast<std::int64_t>(S_len + r_cur + i)
                    : lp;
          }
          r_cur += nt;
        }
      }

      std::vector<std::int64_t> new_logical(static_cast<std::size_t>(new_active_len), 0);
      std::vector<std::int64_t> new_rope(static_cast<std::size_t>(new_active_len), 0);
      std::vector<std::int32_t> new_tids(static_cast<std::size_t>(new_active_len), -1);
      for (int s = 0; s < S_len; ++s) {
        new_logical[static_cast<std::size_t>(s)] = st.thermal_slot_logical_pos[static_cast<std::size_t>(s)];
        new_rope[static_cast<std::size_t>(s)] = st.thermal_slot_rope_pos[static_cast<std::size_t>(s)];
        new_tids[static_cast<std::size_t>(s)] = st.thermal_slot_token_ids[static_cast<std::size_t>(s)];
      }
      for (int r = 0; r < R_len; ++r) {
        new_logical[static_cast<std::size_t>(S_len + r)] = rehyd_logical[static_cast<std::size_t>(r)];
        new_rope[static_cast<std::size_t>(S_len + r)] = rehyd_stage->rehyd_rope[static_cast<std::size_t>(r)];
      }
      const int tail_old_start = pre_active - T_len;
      for (int t = 0; t < T_len; ++t) {
        const int old_s = tail_old_start + t;
        const int new_s = S_len + R_len + t;
        const std::int64_t old_r = st.thermal_slot_rope_pos[static_cast<std::size_t>(old_s)];
        const std::int64_t new_r = (cfg.rope_mode == ingine::thermal_multi::SparseRopeMode::CompactSlotPos)
                                       ? static_cast<std::int64_t>(new_s)
                                       : old_r;
        rehyd_stage->tail_src_slots[static_cast<std::size_t>(t)] = old_s;
        rehyd_stage->tail_delta_pos[static_cast<std::size_t>(t)] = new_r - old_r;
        new_logical[static_cast<std::size_t>(new_s)] = st.thermal_slot_logical_pos[static_cast<std::size_t>(old_s)];
        new_rope[static_cast<std::size_t>(new_s)] = new_r;
        new_tids[static_cast<std::size_t>(new_s)] = st.thermal_slot_token_ids[static_cast<std::size_t>(old_s)];
      }

      const std::size_t need_pos = static_cast<std::size_t>(std::max(R_len, T_len));
      if (need_pos > 0 && thermal_pos_dev.count < need_pos) thermal_pos_dev.allocate(need_pos);

      // Step A: Move and re-rotate active tail [pre_active - T_len .. pre_active) -> [S_len + R_len .. S_len + R_len + T_len)
      // FIRST so [S_len .. S_len + R_len) is completely disjoint before writing rehydrated pages.
      if (T_len > 0) {
        const std::size_t tail_kv_elems = static_cast<std::size_t>(T_len) * static_cast<std::size_t>(kv_dim);
        if (st.kv_is_fp8) {
          if (thermal_k_fp8_tmp.count < tail_kv_elems) thermal_k_fp8_tmp.allocate(tail_kv_elems);
          if (thermal_v_fp8_tmp.count < tail_kv_elems) thermal_v_fp8_tmp.allocate(tail_kv_elems);
        } else {
          if (thermal_k_tmp.count < tail_kv_elems) thermal_k_tmp.allocate(tail_kv_elems);
          if (thermal_v_tmp.count < tail_kv_elems) thermal_v_tmp.allocate(tail_kv_elems);
        }
        if (thermal_slots_dev.count < static_cast<std::size_t>(T_len)) {
          thermal_slots_dev.allocate(static_cast<std::size_t>(T_len));
        }
        splice_drain.armed = true;
        checked_rehyd_copy(thermal_slots_dev.ptr, rehyd_stage->tail_src_slots.data(),
                           static_cast<std::size_t>(T_len) * sizeof(int), cudaMemcpyHostToDevice,
                           "thermal rehydrate tail slots H2D");
        checked_rehyd_copy(thermal_pos_dev.ptr, rehyd_stage->tail_delta_pos.data(),
                           static_cast<std::size_t>(T_len) * sizeof(std::int64_t), cudaMemcpyHostToDevice,
                           "thermal rehydrate tail delta H2D");
        const std::size_t dst_off = static_cast<std::size_t>(S_len + R_len) * static_cast<std::size_t>(kv_dim);
        if (st.kv_is_fp8) {
          const std::size_t tail_bytes = static_cast<std::size_t>(T_len) * static_cast<std::size_t>(kv_dim);
          for (int l = 0; l < num_full; ++l) {
            std::uint8_t* kc = st.k_caches_fp8[static_cast<std::size_t>(l)].ptr;
            std::uint8_t* vc = st.v_caches_fp8[static_cast<std::size_t>(l)].ptr;
            qwen38_cuda_rerotate_copy_k_fp8(kc, thermal_slots_dev.ptr, thermal_pos_dev.ptr, T_len,
                                            c.num_key_value_heads, c.head_dim, c.rotary_dim, c.rope_theta,
                                            thermal_k_fp8_tmp.ptr, ctx.stream);
            qwen38_cuda_gather_rows_u8(vc, thermal_slots_dev.ptr, T_len, kv_dim, thermal_v_fp8_tmp.ptr, ctx.stream);
            checked_rehyd_copy(kc + dst_off, thermal_k_fp8_tmp.ptr, tail_bytes, cudaMemcpyDeviceToDevice,
                               "thermal rehydrate tail fp8 K D2D");
            checked_rehyd_copy(vc + dst_off, thermal_v_fp8_tmp.ptr, tail_bytes, cudaMemcpyDeviceToDevice,
                               "thermal rehydrate tail fp8 V D2D");
          }
        } else {
          const std::size_t tail_bytes =
              static_cast<std::size_t>(T_len) * static_cast<std::size_t>(kv_dim) * sizeof(__nv_bfloat16);
          for (int l = 0; l < num_full; ++l) {
            __nv_bfloat16* kc = st.k_caches[static_cast<std::size_t>(l)].ptr;
            __nv_bfloat16* vc = st.v_caches[static_cast<std::size_t>(l)].ptr;
            qwen38_cuda_rerotate_copy_k_bf16(kc, thermal_slots_dev.ptr, thermal_pos_dev.ptr, T_len,
                                             c.num_key_value_heads, c.head_dim, c.rotary_dim, c.rope_theta,
                                             thermal_k_tmp.ptr, ctx.stream);
            qwen38_cuda_gather_rows_bf16(vc, thermal_slots_dev.ptr, T_len, kv_dim, thermal_v_tmp.ptr, ctx.stream);
            checked_rehyd_copy(kc + dst_off, thermal_k_tmp.ptr, tail_bytes, cudaMemcpyDeviceToDevice,
                               "thermal rehydrate tail bf16 K D2D");
            checked_rehyd_copy(vc + dst_off, thermal_v_tmp.ptr, tail_bytes, cudaMemcpyDeviceToDevice,
                               "thermal rehydrate tail bf16 V D2D");
          }
        }
      }

      // Step B: Populate disjoint rehydrated window [S_len .. S_len + R_len).
      if (R_len > 0) {
        splice_drain.armed = true;
        checked_rehyd_copy(thermal_pos_dev.ptr, rehyd_stage->rehyd_rope.data(),
                           static_cast<std::size_t>(R_len) * sizeof(std::int64_t), cudaMemcpyHostToDevice,
                           "thermal rehydrate pos H2D");
        if (can_gpu_rehyd) {
          int max_page_nt = 0;
          for (int nt : gpu_page_tokens) max_page_nt = std::max(max_page_nt, nt);
          const std::size_t cs_floats =
              2u * static_cast<std::size_t>(max_page_nt) * static_cast<std::size_t>(c.rotary_dim / 2);
          if (cs_floats > 0u && thermal_rope_cs_dev.count < cs_floats) {
            thermal_rope_cs_dev.allocate(cs_floats);
          }
          if (st.kv_is_fp8) {
            if (thermal_mut_k_fp8_ptrs_dev.count < static_cast<std::size_t>(num_full)) {
              thermal_mut_k_fp8_ptrs_dev.allocate(static_cast<std::size_t>(num_full));
            }
            if (thermal_mut_v_fp8_ptrs_dev.count < static_cast<std::size_t>(num_full)) {
              thermal_mut_v_fp8_ptrs_dev.allocate(static_cast<std::size_t>(num_full));
            }
            rehyd_stage->host_k_fp8_ptrs.resize(static_cast<std::size_t>(num_full));
            rehyd_stage->host_v_fp8_ptrs.resize(static_cast<std::size_t>(num_full));
            for (int l = 0; l < num_full; ++l) {
              rehyd_stage->host_k_fp8_ptrs[static_cast<std::size_t>(l)] = st.k_caches_fp8[static_cast<std::size_t>(l)].ptr;
              rehyd_stage->host_v_fp8_ptrs[static_cast<std::size_t>(l)] = st.v_caches_fp8[static_cast<std::size_t>(l)].ptr;
            }
            checked_rehyd_copy(thermal_mut_k_fp8_ptrs_dev.ptr, rehyd_stage->host_k_fp8_ptrs.data(),
                               static_cast<std::size_t>(num_full) * sizeof(std::uint8_t*), cudaMemcpyHostToDevice,
                               "thermal rehydrate fp8 k ptrs");
            checked_rehyd_copy(thermal_mut_v_fp8_ptrs_dev.ptr, rehyd_stage->host_v_fp8_ptrs.data(),
                               static_cast<std::size_t>(num_full) * sizeof(std::uint8_t*), cudaMemcpyHostToDevice,
                               "thermal rehydrate fp8 v ptrs");
            int r_cur = 0;
            for (std::size_t i = 0; i < gpu_page_ptrs.size(); ++i) {
              const int nt = gpu_page_tokens[i];
              qwen38_cuda_rehydrate_thermal_page_q4_0_to_kv_fp8(
                  gpu_page_ptrs[i], thermal_pos_dev.ptr + r_cur, S_len + r_cur, nt, num_full, c.num_key_value_heads,
                  c.head_dim, c.rotary_dim, c.rope_theta, geom.hadamard_h256_kv, thermal_mut_k_fp8_ptrs_dev.ptr,
                  thermal_mut_v_fp8_ptrs_dev.ptr, ctx.stream,
                  (cs_floats > 0u) ? thermal_rope_cs_dev.ptr : nullptr);
              r_cur += nt;
            }
          } else {
            if (thermal_mut_k_ptrs_dev.count < static_cast<std::size_t>(num_full)) {
              thermal_mut_k_ptrs_dev.allocate(static_cast<std::size_t>(num_full));
            }
            if (thermal_mut_v_ptrs_dev.count < static_cast<std::size_t>(num_full)) {
              thermal_mut_v_ptrs_dev.allocate(static_cast<std::size_t>(num_full));
            }
            rehyd_stage->host_k_bf16_ptrs.resize(static_cast<std::size_t>(num_full));
            rehyd_stage->host_v_bf16_ptrs.resize(static_cast<std::size_t>(num_full));
            for (int l = 0; l < num_full; ++l) {
              rehyd_stage->host_k_bf16_ptrs[static_cast<std::size_t>(l)] = st.k_caches[static_cast<std::size_t>(l)].ptr;
              rehyd_stage->host_v_bf16_ptrs[static_cast<std::size_t>(l)] = st.v_caches[static_cast<std::size_t>(l)].ptr;
            }
            checked_rehyd_copy(thermal_mut_k_ptrs_dev.ptr, rehyd_stage->host_k_bf16_ptrs.data(),
                               static_cast<std::size_t>(num_full) * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice,
                               "thermal rehydrate bf16 k ptrs");
            checked_rehyd_copy(thermal_mut_v_ptrs_dev.ptr, rehyd_stage->host_v_bf16_ptrs.data(),
                               static_cast<std::size_t>(num_full) * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice,
                               "thermal rehydrate bf16 v ptrs");
            int r_cur = 0;
            for (std::size_t i = 0; i < gpu_page_ptrs.size(); ++i) {
              const int nt = gpu_page_tokens[i];
              qwen38_cuda_rehydrate_thermal_page_q4_0_to_kv_bf16(
                  gpu_page_ptrs[i], thermal_pos_dev.ptr + r_cur, S_len + r_cur, nt, num_full, c.num_key_value_heads,
                  c.head_dim, c.rotary_dim, c.rope_theta, geom.hadamard_h256_kv, thermal_mut_k_ptrs_dev.ptr,
                  thermal_mut_v_ptrs_dev.ptr, ctx.stream,
                  (cs_floats > 0u) ? thermal_rope_cs_dev.ptr : nullptr);
              r_cur += nt;
            }
          }
        } else {
          const std::size_t rehyd_floats = static_cast<std::size_t>(R_len) * static_cast<std::size_t>(kv_dim);
          if (thermal_k_f32_tmp.count < rehyd_floats) thermal_k_f32_tmp.allocate(rehyd_floats);
          if (thermal_v_f32_tmp.count < rehyd_floats) thermal_v_f32_tmp.allocate(rehyd_floats);
          for (int l = 0; l < num_full; ++l) {
            checked_rehyd_copy(thermal_k_f32_tmp.ptr, rehyd_stage->rehyd_k_all[static_cast<std::size_t>(l)].data(),
                               rehyd_floats * sizeof(float), cudaMemcpyHostToDevice, "thermal rehydrate f32 k H2D");
            checked_rehyd_copy(thermal_v_f32_tmp.ptr, rehyd_stage->rehyd_v_all[static_cast<std::size_t>(l)].data(),
                               rehyd_floats * sizeof(float), cudaMemcpyHostToDevice, "thermal rehydrate f32 v H2D");
            if (st.kv_is_fp8) {
              std::uint8_t* kc = st.k_caches_fp8[static_cast<std::size_t>(l)].ptr;
              std::uint8_t* vc = st.v_caches_fp8[static_cast<std::size_t>(l)].ptr;
              qwen38_cuda_rotate_f32_to_kv_fp8(
                  thermal_k_f32_tmp.ptr, thermal_v_f32_tmp.ptr, thermal_pos_dev.ptr, R_len, c.num_key_value_heads,
                  c.head_dim, c.rotary_dim, c.rope_theta,
                  kc + static_cast<std::size_t>(S_len) * static_cast<std::size_t>(kv_dim),
                  vc + static_cast<std::size_t>(S_len) * static_cast<std::size_t>(kv_dim), ctx.stream);
            } else {
              __nv_bfloat16* kc = st.k_caches[static_cast<std::size_t>(l)].ptr;
              __nv_bfloat16* vc = st.v_caches[static_cast<std::size_t>(l)].ptr;
              qwen38_cuda_rotate_f32_to_kv_bf16(
                  thermal_k_f32_tmp.ptr, thermal_v_f32_tmp.ptr, thermal_pos_dev.ptr, R_len, c.num_key_value_heads,
                  c.head_dim, c.rotary_dim, c.rope_theta,
                  kc + static_cast<std::size_t>(S_len) * static_cast<std::size_t>(kv_dim),
                  vc + static_cast<std::size_t>(S_len) * static_cast<std::size_t>(kv_dim), ctx.stream);
            }
          }
        }
      }

      // Synchronize BEFORE releasing host upload vectors on EVERY branch (including T_len > 0 && R_len == 0).
      if (splice_drain.armed) {
        checked_rehyd_sync("thermal rehydrate splice sync");
        splice_drain.armed = false;
      }

      {
        std::size_t off_c = 0;
        for (auto& b : st.conv_states) {
          if (b.count > 0) {
            checked_rehyd_copy(b.ptr, thermal_saved_conv_dev.ptr + off_c, b.count * sizeof(float),
                               cudaMemcpyDeviceToDevice, "thermal rehydrate restore conv D2D");
            off_c += b.count;
          }
        }
        std::size_t off_r = 0;
        for (auto& b : st.rec_states) {
          if (b.count > 0) {
            checked_rehyd_copy(b.ptr, thermal_saved_rec_dev.ptr + off_r, b.count * sizeof(float),
                               cudaMemcpyDeviceToDevice, "thermal rehydrate restore rec D2D");
            off_r += b.count;
          }
        }
      }

      st.thermal_active_len = new_active_len;
      st.thermal_slot_logical_pos.swap(new_logical);
      st.thermal_slot_rope_pos.swap(new_rope);
      st.thermal_slot_token_ids.swap(new_tids);
      stats.pages_rehydrated = static_cast<int>(splice_pids.size());
      stats.tokens_rehydrated = R_len;
      stats.rehydrate_splice_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_s0).count();
    }

    rehyd_session_guard.armed = true;
    const auto t_qa0 = std::chrono::steady_clock::now();
    logits_out.clear();
    ensure_thermal_slot_capacity(st, static_cast<std::size_t>(Q));
    for (int off = 0; off < Q; off += step_cap) {
      const int M = std::min(step_cap, Q - off);
      const bool is_last = (off + M == Q);
      const int phys_pos = st.thermal_active_len;
      const std::int64_t rope_pos = (cfg.rope_mode == ingine::thermal_multi::SparseRopeMode::CompactSlotPos)
                                        ? static_cast<std::int64_t>(phys_pos)
                                        : st.thermal_logical_len;
      const std::span<const std::int32_t> chunk =
          query_tokens.subspan(static_cast<std::size_t>(off), static_cast<std::size_t>(M));
      forward_chunk_thermal(session, chunk, phys_pos, rope_pos, is_last, is_last ? &logits_out : nullptr, nullptr, 0);
      for (int i = 0; i < M; ++i) {
        st.thermal_slot_logical_pos.push_back(st.thermal_logical_len + static_cast<std::int64_t>(i));
        st.thermal_slot_rope_pos.push_back(rope_pos + static_cast<std::int64_t>(i));
        st.thermal_slot_token_ids.push_back(chunk[static_cast<std::size_t>(i)]);
      }
      st.thermal_active_len += M;
      st.thermal_logical_len += M;
    }
    rehyd_session_guard.armed = false;
    stats.query_answer_prefill_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_qa0).count();
  }
};

Qwen38DenseSession::Qwen38DenseSession(Qwen38DenseBackend& owner, std::size_t max_checkpoints,
                                       int kv_capacity_override)
    : owner_(owner), state_(std::make_unique<StateImpl>()) {
  state_->index = Qwen38CheckpointIndex(max_checkpoints);
  const auto& c = owner_.config();
  const int max_ctx = (kv_capacity_override > 0) ? std::min(kv_capacity_override, owner_.impl_->opts.max_ctx)
                                                 : owner_.impl_->opts.max_ctx;
  const int cd = c.linear_conv_dim();
  const std::size_t conv_elems = static_cast<std::size_t>(cd) * static_cast<std::size_t>(c.linear_conv_kernel_dim);
  const std::size_t rec_elems = static_cast<std::size_t>(c.linear_num_value_heads) *
                                static_cast<std::size_t>(c.linear_key_head_dim) *
                                static_cast<std::size_t>(c.linear_value_head_dim);
  const std::size_t kv_stride = static_cast<std::size_t>(c.full_kv_proj_out_dim());
  const std::size_t kv_elems = static_cast<std::size_t>(max_ctx) * kv_stride;
  state_->kv_stride_elems = kv_stride;

  owner_.impl_->ctx.bind_to_current_thread();
  if (kv_capacity_override == 0 && c.hidden_size > 0) {
    state_->tip_hidden_dev.allocate(static_cast<std::size_t>(c.hidden_size));
    state_->total_state_bytes += static_cast<std::size_t>(c.hidden_size) * sizeof(float);
  }
  state_->conv_states.resize(static_cast<std::size_t>(c.num_linear_layers));
  state_->rec_states.resize(static_cast<std::size_t>(c.num_linear_layers));
  for (int i = 0; i < c.num_linear_layers; ++i) {
    state_->conv_states[static_cast<std::size_t>(i)].allocate(conv_elems);
    state_->rec_states[static_cast<std::size_t>(i)].allocate(rec_elems);
    state_->gdn_conv_total_floats += conv_elems;
    state_->gdn_rec_total_floats += rec_elems;
    state_->total_state_bytes += (conv_elems + rec_elems) * sizeof(float);
  }
  state_->kv_is_fp8 = owner_.impl_->opts.kv_fp8;
  state_->kv_capacity_tokens = max_ctx;
  if (state_->kv_is_fp8) {
    state_->k_caches_fp8.resize(static_cast<std::size_t>(c.num_full_layers));
    state_->v_caches_fp8.resize(static_cast<std::size_t>(c.num_full_layers));
    for (int i = 0; i < c.num_full_layers; ++i) {
      state_->k_caches_fp8[static_cast<std::size_t>(i)].allocate(kv_elems);
      state_->v_caches_fp8[static_cast<std::size_t>(i)].allocate(kv_elems);
      state_->total_state_bytes += kv_elems * 2ull;
    }
  } else {
    state_->k_caches.resize(static_cast<std::size_t>(c.num_full_layers));
    state_->v_caches.resize(static_cast<std::size_t>(c.num_full_layers));
    for (int i = 0; i < c.num_full_layers; ++i) {
      state_->k_caches[static_cast<std::size_t>(i)].allocate(kv_elems);
      state_->v_caches[static_cast<std::size_t>(i)].allocate(kv_elems);
      state_->total_state_bytes += kv_elems * sizeof(__nv_bfloat16) * 2ull;
    }
  }
  if (owner_.impl_->qsa_gpu != nullptr) {
    const auto& qmeta = owner_.impl_->qsa_sidecar->metadata();
    state_->qsa_states.reserve(static_cast<std::size_t>(c.num_full_layers));
    for (int i = 0; i < c.num_full_layers; ++i) {
      auto st = std::make_unique<ingine::QsaLayerStateGpu>(max_ctx, qmeta.num_heads, qmeta.head_dim,
                                                           owner_.impl_->qsa_eff_block_size);
      state_->total_state_bytes += st->device_bytes();
      state_->qsa_states.push_back(std::move(st));
    }
  }
  if (owner_.impl_->p1_kvarn_policy.enabled && !state_->kv_is_fp8) {
    (void)owner_.impl_->ensure_session_kvarn_buffers(*state_);
  }
  reset();
}

Qwen38DenseSession::~Qwen38DenseSession() = default;

void Qwen38DenseSession::reset() {
  const auto t0 = std::chrono::steady_clock::now();
  owner_.impl_->ctx.bind_to_current_thread();
  state_->needs_reset = true;
  auto checked_memset = [&](void* ptr, std::size_t nbytes, const char* what) {
    const cudaError_t err = cudaMemsetAsync(ptr, 0, nbytes, owner_.impl_->ctx.stream);
    if (err != cudaSuccess) {
      (void)cudaGetLastError();
      throw std::runtime_error(std::string("Qwen38DenseSession::reset ") + what + ": " + cudaGetErrorString(err));
    }
  };
  for (auto& b : state_->conv_states) {
    if (b.count > 0) checked_memset(b.ptr, b.count * sizeof(float), "conv");
  }
  for (auto& b : state_->rec_states) {
    if (b.count > 0) checked_memset(b.ptr, b.count * sizeof(float), "rec");
  }
  if (state_->kv_is_fp8) {
    for (auto& b : state_->k_caches_fp8) {
      if (b.count > 0) checked_memset(b.ptr, b.count, "k_fp8");
    }
    for (auto& b : state_->v_caches_fp8) {
      if (b.count > 0) checked_memset(b.ptr, b.count, "v_fp8");
    }
  } else {
    for (auto& b : state_->k_caches) {
      if (b.count > 0) checked_memset(b.ptr, b.count * sizeof(__nv_bfloat16), "k_bf16");
    }
    for (auto& b : state_->v_caches) {
      if (b.count > 0) checked_memset(b.ptr, b.count * sizeof(__nv_bfloat16), "v_bf16");
    }
  }
  for (auto& qs : state_->qsa_states) {
    if (qs) qs->reset(owner_.impl_->ctx.stream);
  }
  if (!owner_.impl_->try_sync_compute_stream_noexcept()) {
    throw std::runtime_error("Qwen38DenseSession::reset stream sync failed");
  }
  state_->last_reset_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  owner_.impl_->last_reset_ms = state_->last_reset_ms;
  std::vector<SavedCheckpoint>().swap(state_->checkpoints);
  state_->tip_logits.clear();
  state_->tip_hidden_pos = -1;
  state_->last_restore_bytes = 0;
  state_->last_restore_seconds = 0.0;
  state_->thermal_active = false;
  state_->thermal_logical_len = 0;
  state_->thermal_active_len = 0;
  state_->thermal_slot_logical_pos.clear();
  state_->thermal_slot_rope_pos.clear();
  state_->thermal_slot_token_ids.clear();
  state_->verify_snap.valid = false;
  state_->verify_snap.token_count = 0;
  state_->kvarn_mid_start = 0;
  state_->kvarn_mid_end = 0;
  state_->kvarn_stats_fitted = false;
  state_->kvarn_poisoned_bf16_middle = false;
  state_->index.reset(owner_.state_identity());
  state_->config_generation = owner_.impl_->config_generation;
  state_->needs_reset = false;
}

std::size_t Qwen38DenseSession::state_bytes() const noexcept { return state_->total_state_bytes; }

std::span<const std::int32_t> Qwen38DenseSession::committed_tokens() const noexcept {
  return state_->index.committed_tokens();
}

std::span<const std::uint8_t> Qwen38DenseSession::committed_token_mask() const noexcept {
  return state_->index.committed_token_mask();
}

const ingine::model::BackendStateIdentity& Qwen38DenseSession::identity() const noexcept {
  return state_->index.identity();
}

std::size_t Qwen38DenseSession::restorable_prefix_len(std::size_t max_prefix_len) const noexcept {
  if (owner_.impl_->session_needs_reset(*state_)) return 0;
  return state_->index.restorable_prefix_len(max_prefix_len);
}

bool Qwen38DenseSession::try_restore_prefix(std::size_t prefix_len) {
  if (owner_.impl_->session_needs_reset(*state_)) return false;
  return ingine::model::BackendSession::try_restore_prefix(prefix_len);
}

void Qwen38DenseSession::truncate(std::size_t new_token_count) {
  if (new_token_count == 0) {
    reset();
    return;
  }
  if (owner_.impl_->session_needs_reset(*state_)) {
    throw std::logic_error("Qwen38DenseSession::truncate: session requires reset() after prior failure");
  }
  const std::size_t old_tc = state_->index.committed_tokens().size();
  if (new_token_count > old_tc) {
    throw std::out_of_range("Qwen38DenseSession::truncate exceeds committed token count");
  }
  if (new_token_count == old_tc) {
    state_->last_restore_bytes = 0;
    state_->last_restore_seconds = 0.0;
    return;
  }

  auto it = std::find_if(state_->checkpoints.begin(), state_->checkpoints.end(),
                         [&](const SavedCheckpoint& ck) { return ck.token_count == new_token_count; });
  if (it == state_->checkpoints.end()) {
    throw std::logic_error("no saved GDN checkpoint at requested token_count");
  }

  // Copy shared ownership of checkpoint host buffers & tip logits BEFORE mutating the GPU, and
  // retain the H2D source buffers so evict_checkpoints() / session destruction cannot free them
  // while GPU DMA is still in flight if truncate fails to drain.
  const std::shared_ptr<std::vector<float>> conv_ref = it->conv_host;
  const std::shared_ptr<std::vector<float>> rec_ref = it->rec_host;
  const std::shared_ptr<std::vector<std::vector<float>>> qsa_ref = it->qsa_tails;
  const bool kept_has_logits = it->has_last_logits;
  const int kept_logits_pos = it->last_logits_pos;
  std::vector<float> kept_logits;
  if (kept_has_logits && kept_logits_pos == static_cast<int>(new_token_count) - 1) {
    kept_logits = it->last_logits;
  }
  owner_.impl_->reserve_retained_host_bufs(3u);

  const auto t0 = std::chrono::steady_clock::now();
  owner_.impl_->ctx.bind_to_current_thread();
  if (conv_ref) owner_.impl_->retained_unsynced_host_bufs.push_back(conv_ref);
  if (rec_ref) owner_.impl_->retained_unsynced_host_bufs.push_back(rec_ref);
  if (qsa_ref) owner_.impl_->retained_unsynced_host_bufs.push_back(qsa_ref);

  struct TruncateGuard {
    Qwen38DenseBackend::Impl* impl = nullptr;
    StateImpl* st = nullptr;
    bool armed = false;
    ~TruncateGuard() {
      if (!armed || !st) return;
      if (impl) (void)impl->try_sync_compute_stream_noexcept();
      st->needs_reset = true;
      st->tip_logits.clear();
      st->tip_hidden_pos = -1;
      st->verify_snap.valid = false;
      st->index.reset(ingine::model::BackendStateIdentity{});
    }
  } trunc_guard{owner_.impl_.get(), state_.get(), true};

  auto checked_h2d = [&](void* dst, const void* src, std::size_t nbytes, const char* what) {
    const cudaError_t err = cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyHostToDevice, owner_.impl_->ctx.stream);
    if (err != cudaSuccess) {
      (void)cudaGetLastError();
      throw std::runtime_error(std::string("Qwen38DenseSession::truncate ") + what + ": " + cudaGetErrorString(err));
    }
  };
  auto checked_memset = [&](void* dst, std::size_t nbytes, const char* what) {
    const cudaError_t err = cudaMemsetAsync(dst, 0, nbytes, owner_.impl_->ctx.stream);
    if (err != cudaSuccess) {
      (void)cudaGetLastError();
      throw std::runtime_error(std::string("Qwen38DenseSession::truncate ") + what + ": " + cudaGetErrorString(err));
    }
  };

  std::size_t conv_off = 0;
  for (auto& b : state_->conv_states) {
    if (b.count > 0) {
      checked_h2d(b.ptr, conv_ref->data() + conv_off, b.count * sizeof(float), "conv H2D");
      conv_off += b.count;
    }
  }
  std::size_t rec_off = 0;
  for (auto& b : state_->rec_states) {
    if (b.count > 0) {
      checked_h2d(b.ptr, rec_ref->data() + rec_off, b.count * sizeof(float), "rec H2D");
      rec_off += b.count;
    }
  }

  const std::size_t tail_tokens = old_tc - new_token_count;
  const std::size_t kv_off_elems = new_token_count * state_->kv_stride_elems;
  const std::size_t kv_elem_bytes = state_->kv_is_fp8 ? 1u : sizeof(__nv_bfloat16);
  const std::size_t kv_clr_bytes = tail_tokens * state_->kv_stride_elems * kv_elem_bytes;
  if (kv_clr_bytes > 0) {
    if (state_->kv_is_fp8) {
      for (auto& b : state_->k_caches_fp8) checked_memset(b.ptr + kv_off_elems, kv_clr_bytes, "k_fp8 memset");
      for (auto& b : state_->v_caches_fp8) checked_memset(b.ptr + kv_off_elems, kv_clr_bytes, "v_fp8 memset");
    } else {
      for (auto& b : state_->k_caches) checked_memset(b.ptr + kv_off_elems, kv_clr_bytes, "k_bf16 memset");
      for (auto& b : state_->v_caches) checked_memset(b.ptr + kv_off_elems, kv_clr_bytes, "v_bf16 memset");
    }
  }
  if (!state_->qsa_states.empty() && qsa_ref && qsa_ref->size() == state_->qsa_states.size()) {
    for (std::size_t fi = 0; fi < state_->qsa_states.size(); ++fi) {
      state_->qsa_states[fi]->truncate(static_cast<int>(new_token_count), (*qsa_ref)[fi], owner_.impl_->ctx.stream);
    }
  }
  if (state_->kvarn_mid_end > state_->kvarn_mid_start && !state_->kv_is_fp8) {
    const int recent = owner_.impl_->p1_kvarn_policy.recent_fp16_tokens;
    const int desired_mid_end = std::max(0, static_cast<int>(new_token_count) - recent);
    const auto& cfg_t = owner_.impl_->manifest.config;
    if (desired_mid_end <= state_->kvarn_mid_start) {
      if (state_->kvarn_poisoned_bf16_middle) {
        const int restore_end = std::min(static_cast<int>(new_token_count), state_->kvarn_mid_end);
        for (std::size_t fi = 0; fi < state_->kvarn_layers.size(); ++fi) {
          const auto& kl = state_->kvarn_layers[fi];
          qwen38_cuda_kvarn_unpack_3bit_to_bf16(kl.k_packed.ptr, kl.k_tok_scale.ptr, kl.k_ch_mean.ptr, kl.k_ch_std.ptr,
                                                state_->kvarn_mid_start, restore_end, cfg_t.num_key_value_heads,
                                                cfg_t.head_dim, state_->k_caches[fi].ptr, owner_.impl_->ctx.stream);
          qwen38_cuda_kvarn_unpack_3bit_to_bf16(kl.v_packed.ptr, kl.v_tok_scale.ptr, kl.v_ch_mean.ptr, kl.v_ch_std.ptr,
                                                state_->kvarn_mid_start, restore_end, cfg_t.num_key_value_heads,
                                                cfg_t.head_dim, state_->v_caches[fi].ptr, owner_.impl_->ctx.stream);
        }
      }
      state_->kvarn_mid_start = 0;
      state_->kvarn_mid_end = 0;
      state_->kvarn_stats_fitted = false;
      state_->kvarn_poisoned_bf16_middle = false;
    } else if (desired_mid_end < state_->kvarn_mid_end) {
      if (state_->kvarn_poisoned_bf16_middle) {
        const int restore_end = std::min(static_cast<int>(new_token_count), state_->kvarn_mid_end);
        for (std::size_t fi = 0; fi < state_->kvarn_layers.size(); ++fi) {
          const auto& kl = state_->kvarn_layers[fi];
          qwen38_cuda_kvarn_unpack_3bit_to_bf16(kl.k_packed.ptr, kl.k_tok_scale.ptr, kl.k_ch_mean.ptr, kl.k_ch_std.ptr,
                                                desired_mid_end, restore_end, cfg_t.num_key_value_heads, cfg_t.head_dim,
                                                state_->k_caches[fi].ptr, owner_.impl_->ctx.stream);
          qwen38_cuda_kvarn_unpack_3bit_to_bf16(kl.v_packed.ptr, kl.v_tok_scale.ptr, kl.v_ch_mean.ptr, kl.v_ch_std.ptr,
                                                desired_mid_end, restore_end, cfg_t.num_key_value_heads, cfg_t.head_dim,
                                                state_->v_caches[fi].ptr, owner_.impl_->ctx.stream);
        }
      }
      state_->kvarn_mid_end = desired_mid_end;
    }
  }
  if (!owner_.impl_->try_sync_compute_stream_noexcept()) {
    throw std::runtime_error("Qwen38DenseSession::truncate stream sync failed");
  }

  state_->last_restore_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  state_->last_restore_bytes =
      static_cast<std::uint64_t>(state_->gdn_conv_total_floats + state_->gdn_rec_total_floats) * sizeof(float);

  state_->index.truncate_committed(new_token_count);
  (void)state_->index.prune_above(new_token_count);
  state_->checkpoints.erase(
      std::remove_if(state_->checkpoints.begin(), state_->checkpoints.end(),
                     [&](const SavedCheckpoint& ck) { return ck.token_count > new_token_count; }),
      state_->checkpoints.end());

  state_->tip_hidden_pos = -1;
  if (kept_has_logits && kept_logits_pos == static_cast<int>(new_token_count) - 1) {
    state_->tip_logits = std::move(kept_logits);
    state_->index.set_tip_logits(kept_logits_pos);
  } else {
    state_->tip_logits.clear();
  }
  trunc_guard.armed = false;
}

const Qwen38CheckpointIndex& Qwen38DenseSession::checkpoint_index() const noexcept { return state_->index; }

std::uint64_t Qwen38DenseSession::saved_checkpoint_bytes() const noexcept {
  std::uint64_t total = 0;
  for (const auto& ck : state_->checkpoints) {
    std::size_t elems = (ck.conv_host ? ck.conv_host->size() : 0u) +
                        (ck.rec_host ? ck.rec_host->size() : 0u) + ck.last_logits.size();
    if (ck.qsa_tails) {
      for (const auto& tail : *ck.qsa_tails) {
        elems += tail.size();
      }
    }
    total += static_cast<std::uint64_t>(elems) * sizeof(float);
  }
  return total;
}

std::uint64_t Qwen38DenseSession::last_restore_bytes() const noexcept { return state_->last_restore_bytes; }

double Qwen38DenseSession::last_restore_seconds() const noexcept { return state_->last_restore_seconds; }

double Qwen38DenseSession::last_reset_ms() const noexcept { return state_->last_reset_ms; }

int Qwen38DenseSession::save_checkpoint() {
  if (owner_.impl_->session_needs_reset(*state_)) {
    throw std::logic_error("Qwen38DenseSession::save_checkpoint: session requires reset() after prior failure");
  }
  const std::size_t tc = state_->index.committed_tokens().size();
  if (tc == 0) return 0;

  auto existing = std::find_if(state_->checkpoints.begin(), state_->checkpoints.end(),
                               [&](const SavedCheckpoint& ck) { return ck.token_count == tc; });
  if (existing != state_->checkpoints.end()) {
    if (!existing->has_last_logits && state_->index.has_tip_logits() &&
        state_->index.tip_logits_pos() == static_cast<int>(tc) - 1) {
      existing->last_logits = state_->tip_logits;
      existing->has_last_logits = true;
      existing->last_logits_pos = state_->index.tip_logits_pos();
    }
    return 0;
  }

  // Stage the full checkpoint payload (GDN conv/rec + QSA tails) and reserve vector capacity BEFORE publishing `tc`
  // in `state_->index` so an allocation or D2H failure never leaves an advertised checkpoint without a payload.
  // Keep all D2H buffers in shared_ptr staging retained on sync failure so DMA never writes freed host memory.
  auto conv_stage = std::make_shared<std::vector<float>>(state_->gdn_conv_total_floats);
  auto rec_stage = std::make_shared<std::vector<float>>(state_->gdn_rec_total_floats);
  auto qsa_stage = std::make_shared<std::vector<std::vector<float>>>();
  if (!state_->qsa_states.empty()) {
    qsa_stage->resize(state_->qsa_states.size());
    for (std::size_t qi = 0; qi < state_->qsa_states.size(); ++qi) {
      const std::size_t tf = state_->qsa_states[qi]->tail_floats();
      if (tf > 0) (*qsa_stage)[qi].resize(tf);
    }
  }
  SavedCheckpoint ck;
  ck.token_count = tc;

  // Complete all host allocations & reserve retention slots BEFORE registering any owner so OOM in
  // qsa_stage never strands large conv/rec buffers before any DMA is enqueued.
  owner_.impl_->reserve_retained_host_bufs(3u);
  owner_.impl_->ctx.bind_to_current_thread();
  owner_.impl_->retained_unsynced_host_bufs.push_back(conv_stage);
  owner_.impl_->retained_unsynced_host_bufs.push_back(rec_stage);
  owner_.impl_->retained_unsynced_host_bufs.push_back(qsa_stage);
  struct CkptDrainGuard {
    Qwen38DenseBackend::Impl* impl = nullptr;
    bool armed = false;
    ~CkptDrainGuard() {
      if (!armed || !impl) return;
      (void)impl->try_sync_compute_stream_noexcept();
    }
  } ckpt_drain{owner_.impl_.get(), false};
  std::size_t conv_off = 0;
  for (const auto& b : state_->conv_states) {
    if (b.count > 0) {
      ckpt_drain.armed = true;
      const cudaError_t err = cudaMemcpyAsync(conv_stage->data() + conv_off, b.ptr, b.count * sizeof(float),
                                              cudaMemcpyDeviceToHost, owner_.impl_->ctx.stream);
      if (err != cudaSuccess) {
        (void)cudaGetLastError();
        throw std::runtime_error(std::string("save_checkpoint conv D2H failed: ") + cudaGetErrorString(err));
      }
      conv_off += b.count;
    }
  }
  std::size_t rec_off = 0;
  for (const auto& b : state_->rec_states) {
    if (b.count > 0) {
      ckpt_drain.armed = true;
      const cudaError_t err = cudaMemcpyAsync(rec_stage->data() + rec_off, b.ptr, b.count * sizeof(float),
                                              cudaMemcpyDeviceToHost, owner_.impl_->ctx.stream);
      if (err != cudaSuccess) {
        (void)cudaGetLastError();
        throw std::runtime_error(std::string("save_checkpoint rec D2H failed: ") + cudaGetErrorString(err));
      }
      rec_off += b.count;
    }
  }
  for (std::size_t qi = 0; qi < state_->qsa_states.size(); ++qi) {
    auto& dst_tail = (*qsa_stage)[qi];
    if (!dst_tail.empty()) {
      ckpt_drain.armed = true;
      const cudaError_t err = state_->qsa_states[qi]->enqueue_save_tail_to_host_checked(
          dst_tail.data(), dst_tail.size(), owner_.impl_->ctx.stream);
      if (err != cudaSuccess) {
        throw std::runtime_error(std::string("save_checkpoint qsa tail D2H failed: ") + cudaGetErrorString(err));
      }
    }
  }
  if (ckpt_drain.armed) {
    const cudaError_t err = cudaStreamSynchronize(owner_.impl_->ctx.stream);
    if (err != cudaSuccess) {
      (void)cudaGetLastError();
      throw std::runtime_error(std::string("save_checkpoint sync failed: ") + cudaGetErrorString(err));
    }
    owner_.impl_->release_retained_host_bufs_after_sync();
    ckpt_drain.armed = false;
  }
  ck.conv_host = std::move(conv_stage);
  ck.rec_host = std::move(rec_stage);
  if (!state_->qsa_states.empty()) {
    ck.qsa_tails = std::move(qsa_stage);
  }

  if (state_->index.has_tip_logits() && state_->index.tip_logits_pos() == static_cast<int>(tc) - 1 &&
      !state_->tip_logits.empty()) {
    ck.last_logits = state_->tip_logits;
    ck.has_last_logits = true;
    ck.last_logits_pos = state_->index.tip_logits_pos();
  }
  state_->checkpoints.reserve(state_->checkpoints.size() + 1u);

  int evicted_cnt = 0;
  if (const auto evicted = state_->index.record_checkpoint(tc); evicted.has_value()) {
    state_->checkpoints.erase(
        std::remove_if(state_->checkpoints.begin(), state_->checkpoints.end(),
                       [&](const SavedCheckpoint& old_ck) { return old_ck.token_count == *evicted; }),
        state_->checkpoints.end());
    evicted_cnt = 1;
  }
  state_->checkpoints.push_back(std::move(ck));
  std::sort(state_->checkpoints.begin(), state_->checkpoints.end(),
            [](const SavedCheckpoint& a, const SavedCheckpoint& b) { return a.token_count < b.token_count; });
  return evicted_cnt;
}

std::optional<std::uint64_t> Qwen38DenseSession::evict_one_checkpoint() {
  if (state_->checkpoints.empty()) return std::nullopt;
  const auto& ck = state_->checkpoints.front();
  std::size_t elems = ck.last_logits.size();
  // Credit shared H2D buffers only when eviction releases their last owner (not while retained for an
  // unsynced truncate drain).
  if (ck.conv_host && ck.conv_host.use_count() == 1) elems += ck.conv_host->size();
  if (ck.rec_host && ck.rec_host.use_count() == 1) elems += ck.rec_host->size();
  if (ck.qsa_tails && ck.qsa_tails.use_count() == 1) {
    for (const auto& tail : *ck.qsa_tails) {
      elems += tail.size();
    }
  }
  const std::uint64_t freed = static_cast<std::uint64_t>(elems) * sizeof(float);
  const std::size_t ck_tc = ck.token_count;
  (void)state_->index.evict_checkpoint_len(ck_tc);
  state_->checkpoints.erase(state_->checkpoints.begin());
  return freed;
}

std::uint64_t Qwen38DenseSession::evict_checkpoints() {
  std::uint64_t freed = 0;
  for (const auto& ck : state_->checkpoints) {
    std::size_t elems = ck.last_logits.size();
    if (ck.conv_host && ck.conv_host.use_count() == 1) elems += ck.conv_host->size();
    if (ck.rec_host && ck.rec_host.use_count() == 1) elems += ck.rec_host->size();
    if (ck.qsa_tails && ck.qsa_tails.use_count() == 1) {
      for (const auto& tail : *ck.qsa_tails) {
        elems += tail.size();
      }
    }
    freed += static_cast<std::uint64_t>(elems) * sizeof(float);
  }
  (void)state_->index.evict_all_checkpoints();
  std::vector<SavedCheckpoint>().swap(state_->checkpoints);
  return freed;
}

Qwen38GemmParityReport Qwen38DenseBackend::self_check_gemm_parity(int device_id) {
  DeviceContext ctx(device_id);
  ctx.bind_to_current_thread();

  constexpr int M = 17, N = 256, K = 5120;
  std::mt19937 rng(20261125u);
  std::normal_distribution<float> dist(0.0f, 0.25f);
  std::vector<float> x_f32(static_cast<std::size_t>(M * K));
  for (float& v : x_f32) v = dist(rng);

  std::vector<std::uint8_t> nv_p(static_cast<std::size_t>(N * (K / 2)));
  std::vector<std::uint8_t> nv_s(static_cast<std::size_t>(N * (K / 16)));
  for (auto& b : nv_p) b = static_cast<std::uint8_t>(rng() & 0xffu);
  for (auto& s : nv_s) s = static_cast<std::uint8_t>(0x38u + (rng() % 20));
  constexpr float kWs2 = 0.015f;

  std::vector<std::uint8_t> fp8_w(static_cast<std::size_t>(N * K));
  for (auto& b : fp8_w) b = quantize_e4m3fn(static_cast<float>(static_cast<int>(rng() % 200) - 100) * 0.01f);
  constexpr float kFp8Ws = 0.025f;
  constexpr float kFp8In = 0.125f;

  std::vector<std::uint16_t> bf_w(static_cast<std::size_t>(N * K));
  for (auto& b : bf_w) b = f32_to_bf16(dist(rng));

  DevBuf<float> d_x(x_f32.size()), d_xq(x_f32.size()), d_out_ref(static_cast<std::size_t>(M * N)),
      d_out_batched(static_cast<std::size_t>(M * N)), d_out_m1_row0(N), d_out_m1_row16(N);
  DevBuf<std::uint8_t> d_nv_p(nv_p.size()), d_nv_s(nv_s.size()), d_fp8_w(fp8_w.size());
  DevBuf<std::uint16_t> d_bf_w(bf_w.size());

  CUDA_CHECK(cudaMemcpy(d_x.ptr, x_f32.data(), x_f32.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_nv_p.ptr, nv_p.data(), nv_p.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_nv_s.ptr, nv_s.data(), nv_s.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_fp8_w.ptr, fp8_w.data(), fp8_w.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_bf_w.ptr, bf_w.data(), bf_w.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice));

  auto dev_max_abs = [&](const float* a_dev, const float* b_dev, std::size_t count) -> float {
    std::vector<float> a(count), b(count);
    CUDA_CHECK(cudaMemcpy(a.data(), a_dev, count * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b.data(), b_dev, count * sizeof(float), cudaMemcpyDeviceToHost));
    float mx = 0.0f;
    for (std::size_t i = 0; i < count; ++i) {
      if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return std::numeric_limits<float>::infinity();
      mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
  };

  Qwen38GemmParityReport rep;
  float max_batch_inv = 0.0f;

  // 1. NVFP4 batched vs Gate 1 reference F32 + M=1 invariance check on rows 0 and 16.
  qwen38_cuda_nvfp4_linear_f32(d_x.ptr, d_nv_p.ptr, d_nv_s.ptr, kWs2, M, N, K, d_out_ref.ptr, ctx.stream);
  qwen38_cuda_nvfp4_linear_f32_batched(d_x.ptr, d_nv_p.ptr, d_nv_s.ptr, kWs2, M, N, K, d_out_batched.ptr, ctx.stream);
  qwen38_cuda_nvfp4_linear_f32_batched(d_x.ptr, d_nv_p.ptr, d_nv_s.ptr, kWs2, 1, N, K, d_out_m1_row0.ptr, ctx.stream);
  qwen38_cuda_nvfp4_linear_f32_batched(d_x.ptr + static_cast<std::size_t>(16 * K), d_nv_p.ptr, d_nv_s.ptr, kWs2, 1, N,
                                       K, d_out_m1_row16.ptr, ctx.stream);
  ctx.synchronize();
  rep.nvfp4_max_abs = dev_max_abs(d_out_ref.ptr, d_out_batched.ptr, static_cast<std::size_t>(M * N));
  max_batch_inv = std::max(max_batch_inv, dev_max_abs(d_out_m1_row0.ptr, d_out_batched.ptr, N));
  max_batch_inv = std::max(max_batch_inv, dev_max_abs(d_out_m1_row16.ptr, d_out_batched.ptr + 16 * N, N));

  // 2. Calibrated FP8 batched vs Gate 1 reference F32 + M=1 invariance check on rows 0 and 16.
  qwen38_cuda_fp8_linear_f32(d_x.ptr, d_fp8_w.ptr, kFp8Ws, kFp8In, M, N, K, d_out_ref.ptr, ctx.stream);
  qwen38_cuda_quant_fp8_act_f32(d_x.ptr, kFp8In, static_cast<std::size_t>(M * K), d_xq.ptr, ctx.stream);
  qwen38_cuda_fp8_linear_f32_batched(d_xq.ptr, d_fp8_w.ptr, kFp8Ws, 0.0f, M, N, K, d_out_batched.ptr, ctx.stream);
  qwen38_cuda_fp8_linear_f32_batched(d_xq.ptr, d_fp8_w.ptr, kFp8Ws, 0.0f, 1, N, K, d_out_m1_row0.ptr, ctx.stream);
  qwen38_cuda_fp8_linear_f32_batched(d_xq.ptr + static_cast<std::size_t>(16 * K), d_fp8_w.ptr, kFp8Ws, 0.0f, 1, N, K,
                                     d_out_m1_row16.ptr, ctx.stream);
  ctx.synchronize();
  rep.fp8_cal_max_abs = dev_max_abs(d_out_ref.ptr, d_out_batched.ptr, static_cast<std::size_t>(M * N));
  max_batch_inv = std::max(max_batch_inv, dev_max_abs(d_out_m1_row0.ptr, d_out_batched.ptr, N));
  max_batch_inv = std::max(max_batch_inv, dev_max_abs(d_out_m1_row16.ptr, d_out_batched.ptr + 16 * N, N));

  // 3. BF16 batched vs Gate 1 reference F32 + M=1 invariance check on rows 0 and 16.
  const auto* d_bf_w_ptr = reinterpret_cast<const __nv_bfloat16*>(d_bf_w.ptr);
  qwen38_cuda_bf16_linear_f32(d_x.ptr, d_bf_w_ptr, M, N, K, d_out_ref.ptr, ctx.stream);
  qwen38_cuda_bf16_linear_f32_batched(d_x.ptr, d_bf_w_ptr, M, N, K, d_out_batched.ptr, ctx.stream);
  qwen38_cuda_bf16_linear_f32_batched(d_x.ptr, d_bf_w_ptr, 1, N, K, d_out_m1_row0.ptr, ctx.stream);
  qwen38_cuda_bf16_linear_f32_batched(d_x.ptr + static_cast<std::size_t>(16 * K), d_bf_w_ptr, 1, N, K,
                                      d_out_m1_row16.ptr, ctx.stream);
  ctx.synchronize();
  rep.bf16_max_abs = dev_max_abs(d_out_ref.ptr, d_out_batched.ptr, static_cast<std::size_t>(M * N));
  max_batch_inv = std::max(max_batch_inv, dev_max_abs(d_out_m1_row0.ptr, d_out_batched.ptr, N));
  max_batch_inv = std::max(max_batch_inv, dev_max_abs(d_out_m1_row16.ptr, d_out_batched.ptr + 16 * N, N));

  // 4. GDN exact recurrent prefill invariance from non-zero initial state:
  // whole (273, 64 KiB/head smem across 64/256 boundaries), ragged+boundary splits {17,47,192,17},
  // forced same-order global fallback {64,192,17}, 273x M=1 seq prefill, and 273x Gate 1 recurrent_step.
  constexpr int kGdnSeq = 273, kGdnKh = 2, kGdnVh = 6, kGdnKd = 128, kGdnVd = 128;
  constexpr int kGdnKdTot = kGdnKh * kGdnKd;
  constexpr int kGdnVdTot = kGdnVh * kGdnVd;
  constexpr int kGdnCd = 2 * kGdnKdTot + kGdnVdTot;
  constexpr std::size_t kGdnStateElems =
      static_cast<std::size_t>(kGdnVh) * static_cast<std::size_t>(kGdnKd) * static_cast<std::size_t>(kGdnVd);

  std::vector<float> h_gdn_conv(static_cast<std::size_t>(kGdnSeq * kGdnCd));
  std::vector<float> h_gdn_z(static_cast<std::size_t>(kGdnSeq * kGdnVdTot));
  std::vector<float> h_gdn_a(static_cast<std::size_t>(kGdnSeq * kGdnVh));
  std::vector<float> h_gdn_b(static_cast<std::size_t>(kGdnSeq * kGdnVh));
  std::vector<float> h_gdn_alog(static_cast<std::size_t>(kGdnVh));
  std::vector<float> h_gdn_dtb(static_cast<std::size_t>(kGdnVh));
  std::vector<float> h_gdn_nw(static_cast<std::size_t>(kGdnVd));
  std::vector<float> h_gdn_st_init(kGdnStateElems);
  for (float& v : h_gdn_conv) v = dist(rng);
  for (float& v : h_gdn_z) v = dist(rng);
  for (float& v : h_gdn_a) v = dist(rng) * 4.0f;
  for (float& v : h_gdn_b) v = dist(rng) * 4.0f;
  for (int i = 0; i < kGdnVh; ++i) {
    h_gdn_alog[static_cast<std::size_t>(i)] = -2.0f + 1.3f * static_cast<float>(i);
    h_gdn_dtb[static_cast<std::size_t>(i)] = -3.0f + 2.6f * static_cast<float>(i);
  }
  for (float& v : h_gdn_nw) v = 1.0f + dist(rng) * 0.2f;
  for (float& v : h_gdn_st_init) v = dist(rng) * 0.1f;

  DevBuf<float> d_gdn_conv(h_gdn_conv.size()), d_gdn_z(h_gdn_z.size()), d_gdn_a(h_gdn_a.size()),
      d_gdn_b(h_gdn_b.size()), d_gdn_alog(h_gdn_alog.size()), d_gdn_dtb(h_gdn_dtb.size()), d_gdn_nw(h_gdn_nw.size()),
      d_gdn_st_whole(kGdnStateElems), d_gdn_st_split(kGdnStateElems), d_gdn_st_fb(kGdnStateElems),
      d_gdn_st_seq1(kGdnStateElems), d_gdn_st_gate1(kGdnStateElems),
      d_gdn_scratch(static_cast<std::size_t>(2 * kGdnSeq * kGdnKdTot)), d_gdn_out_whole(h_gdn_z.size()),
      d_gdn_out_split(h_gdn_z.size()), d_gdn_out_fb(h_gdn_z.size()), d_gdn_out_seq1(h_gdn_z.size()),
      d_gdn_out_gate1(h_gdn_z.size());

  CUDA_CHECK(cudaMemcpy(d_gdn_conv.ptr, h_gdn_conv.data(), h_gdn_conv.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_gdn_z.ptr, h_gdn_z.data(), h_gdn_z.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_gdn_a.ptr, h_gdn_a.data(), h_gdn_a.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_gdn_b.ptr, h_gdn_b.data(), h_gdn_b.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_gdn_alog.ptr, h_gdn_alog.data(), h_gdn_alog.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_gdn_dtb.ptr, h_gdn_dtb.data(), h_gdn_dtb.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_gdn_nw.ptr, h_gdn_nw.data(), h_gdn_nw.size() * sizeof(float), cudaMemcpyHostToDevice));
  for (float* st_dst :
       {d_gdn_st_whole.ptr, d_gdn_st_split.ptr, d_gdn_st_fb.ptr, d_gdn_st_seq1.ptr, d_gdn_st_gate1.ptr}) {
    CUDA_CHECK(cudaMemcpy(st_dst, h_gdn_st_init.data(), kGdnStateElems * sizeof(float), cudaMemcpyHostToDevice));
  }

  // Whole sequence across 64/256 boundaries.
  qwen38_cuda_gdn_recurrent_prefill_f32(d_gdn_conv.ptr, d_gdn_z.ptr, d_gdn_a.ptr, d_gdn_b.ptr, d_gdn_alog.ptr,
                                        d_gdn_dtb.ptr, d_gdn_nw.ptr, 1e-6f, kGdnSeq, kGdnKh, kGdnVh, kGdnKd, kGdnVd,
                                        d_gdn_st_whole.ptr, d_gdn_scratch.ptr, d_gdn_out_whole.ptr, ctx.stream);

  // Ragged + 64/256 boundary splits: {17, 47, 192, 17} -> cumulative [17, 64, 256, 273].
  {
    int off = 0;
    for (int slen : {17, 47, 192, 17}) {
      qwen38_cuda_gdn_recurrent_prefill_f32(
          d_gdn_conv.ptr + static_cast<std::size_t>(off * kGdnCd),
          d_gdn_z.ptr + static_cast<std::size_t>(off * kGdnVdTot),
          d_gdn_a.ptr + static_cast<std::size_t>(off * kGdnVh),
          d_gdn_b.ptr + static_cast<std::size_t>(off * kGdnVh), d_gdn_alog.ptr, d_gdn_dtb.ptr, d_gdn_nw.ptr, 1e-6f,
          slen, kGdnKh, kGdnVh, kGdnKd, kGdnVd, d_gdn_st_split.ptr, d_gdn_scratch.ptr,
          d_gdn_out_split.ptr + static_cast<std::size_t>(off * kGdnVdTot), ctx.stream);
      off += slen;
    }
  }

  // Forced same-order global fallback splits {64, 192, 17}.
  {
    int off = 0;
    for (int slen : {64, 192, 17}) {
      qwen38_cuda_gdn_recurrent_prefill_f32(
          d_gdn_conv.ptr + static_cast<std::size_t>(off * kGdnCd),
          d_gdn_z.ptr + static_cast<std::size_t>(off * kGdnVdTot),
          d_gdn_a.ptr + static_cast<std::size_t>(off * kGdnVh),
          d_gdn_b.ptr + static_cast<std::size_t>(off * kGdnVh), d_gdn_alog.ptr, d_gdn_dtb.ptr, d_gdn_nw.ptr, 1e-6f,
          slen, kGdnKh, kGdnVh, kGdnKd, kGdnVd, d_gdn_st_fb.ptr, d_gdn_scratch.ptr,
          d_gdn_out_fb.ptr + static_cast<std::size_t>(off * kGdnVdTot), ctx.stream, true);
      off += slen;
    }
  }

  // M=1 sequential prefill + Gate 1 recurrent_step reference.
  for (int t = 0; t < kGdnSeq; ++t) {
    const float* conv_t = d_gdn_conv.ptr + static_cast<std::size_t>(t * kGdnCd);
    const float* z_t = d_gdn_z.ptr + static_cast<std::size_t>(t * kGdnVdTot);
    const float* a_t = d_gdn_a.ptr + static_cast<std::size_t>(t * kGdnVh);
    const float* b_t = d_gdn_b.ptr + static_cast<std::size_t>(t * kGdnVh);
    qwen38_cuda_gdn_recurrent_prefill_f32(conv_t, z_t, a_t, b_t, d_gdn_alog.ptr, d_gdn_dtb.ptr, d_gdn_nw.ptr, 1e-6f, 1,
                                          kGdnKh, kGdnVh, kGdnKd, kGdnVd, d_gdn_st_seq1.ptr, d_gdn_scratch.ptr,
                                          d_gdn_out_seq1.ptr + static_cast<std::size_t>(t * kGdnVdTot), ctx.stream);
    qwen38_cuda_gdn_recurrent_step_f32(conv_t, conv_t + kGdnKdTot, conv_t + 2 * kGdnKdTot, z_t, a_t, b_t,
                                       d_gdn_alog.ptr, d_gdn_dtb.ptr, d_gdn_nw.ptr, 1e-6f, kGdnKh, kGdnVh, kGdnKd,
                                       kGdnVd, d_gdn_st_gate1.ptr, d_gdn_scratch.ptr,
                                       d_gdn_out_gate1.ptr + static_cast<std::size_t>(t * kGdnVdTot), ctx.stream);
  }
  ctx.synchronize();

  rep.batch_invariance_max_abs = max_batch_inv;
  float gdn_bi = 0.0f;
  gdn_bi = std::max(gdn_bi, dev_max_abs(d_gdn_out_whole.ptr, d_gdn_out_seq1.ptr, h_gdn_z.size()));
  gdn_bi = std::max(gdn_bi, dev_max_abs(d_gdn_st_whole.ptr, d_gdn_st_seq1.ptr, kGdnStateElems));
  gdn_bi = std::max(gdn_bi, dev_max_abs(d_gdn_out_split.ptr, d_gdn_out_seq1.ptr, h_gdn_z.size()));
  gdn_bi = std::max(gdn_bi, dev_max_abs(d_gdn_st_split.ptr, d_gdn_st_seq1.ptr, kGdnStateElems));
  gdn_bi = std::max(gdn_bi, dev_max_abs(d_gdn_out_fb.ptr, d_gdn_out_seq1.ptr, h_gdn_z.size()));
  gdn_bi = std::max(gdn_bi, dev_max_abs(d_gdn_st_fb.ptr, d_gdn_st_seq1.ptr, kGdnStateElems));
  rep.gdn_batch_invariance_max_abs = gdn_bi;
  rep.gdn_prefill_vs_step_max_abs = std::max(dev_max_abs(d_gdn_out_whole.ptr, d_gdn_out_gate1.ptr, h_gdn_z.size()),
                                             dev_max_abs(d_gdn_st_whole.ptr, d_gdn_st_gate1.ptr, kGdnStateElems));

  // 5. Fast canonical-64 GQA attention parity vs reference and 0-ULP invariance across M=1/M=5/M=273 (#883).
  {
    constexpr int kAttnSeq = 273, kNh = 24, kNkvh = 4, kHd = 256, kRd = 64;
    constexpr int kQgDim = kNh * kHd * 2;
    constexpr int kKvDim = kNkvh * kHd;
    constexpr int kOutDim = kNh * kHd;
    std::vector<float> h_qg(static_cast<std::size_t>(kAttnSeq * kQgDim));
    std::vector<float> h_kr(static_cast<std::size_t>(kAttnSeq * kKvDim));
    std::vector<float> h_vr(static_cast<std::size_t>(kAttnSeq * kKvDim));
    std::vector<std::uint16_t> h_qnw(kHd), h_knw(kHd);
    for (float& v : h_qg) v = dist(rng);
    for (float& v : h_kr) v = dist(rng);
    for (float& v : h_vr) v = dist(rng);
    for (int i = 0; i < kHd; ++i) {
      h_qnw[static_cast<std::size_t>(i)] = f32_to_bf16(dist(rng) * 0.1f);
      h_knw[static_cast<std::size_t>(i)] = f32_to_bf16(dist(rng) * 0.1f);
    }

    DevBuf<float> d_qg(h_qg.size()), d_kr_orig(h_kr.size()), d_kr_tmp(h_kr.size()), d_vr(h_vr.size());
    DevBuf<std::uint16_t> d_qnw(kHd), d_knw(kHd);
    DevBuf<__nv_bfloat16> d_kc(static_cast<std::size_t>(kAttnSeq * kKvDim)),
        d_vc(static_cast<std::size_t>(kAttnSeq * kKvDim));
    DevBuf<float> d_qt(static_cast<std::size_t>(kAttnSeq * kOutDim)),
        d_gt(static_cast<std::size_t>(kAttnSeq * kOutDim)),
        d_out_ref(static_cast<std::size_t>(kAttnSeq * kOutDim)),
        d_out_fast_whole(static_cast<std::size_t>(kAttnSeq * kOutDim)),
        d_out_fast_split(static_cast<std::size_t>(kAttnSeq * kOutDim)),
        d_out_fast_seq1(static_cast<std::size_t>(kAttnSeq * kOutDim));
    const std::size_t sp_floats = qwen38_cuda_full_attn_split_scratch_floats(kNh, kAttnSeq, kHd);
    DevBuf<float> d_sp(sp_floats);

    CUDA_CHECK(cudaMemcpy(d_qg.ptr, h_qg.data(), h_qg.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kr_orig.ptr, h_kr.data(), h_kr.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vr.ptr, h_vr.data(), h_vr.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qnw.ptr, h_qnw.data(), kHd * sizeof(std::uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_knw.ptr, h_knw.data(), kHd * sizeof(std::uint16_t), cudaMemcpyHostToDevice));
    const auto* qnw_bf = reinterpret_cast<const __nv_bfloat16*>(d_qnw.ptr);
    const auto* knw_bf = reinterpret_cast<const __nv_bfloat16*>(d_knw.ptr);

    // Reference whole sequence.
    CUDA_CHECK(cudaMemcpyAsync(d_kr_tmp.ptr, d_kr_orig.ptr, h_kr.size() * sizeof(float), cudaMemcpyDeviceToDevice,
                               ctx.stream));
    qwen38_cuda_full_attn_gated_f32_kvbf16(d_qg.ptr, d_kr_tmp.ptr, d_vr.ptr, qnw_bf, knw_bf, 1e-6f, 10000000.0f,
                                           kAttnSeq, 0, kNh, kNkvh, kHd, kRd, d_kc.ptr, d_vc.ptr, kAttnSeq, d_qt.ptr,
                                           d_gt.ptr, d_out_ref.ptr, ctx.stream, nullptr, 0, false);

    // Fast whole sequence (tiled prefill).
    CUDA_CHECK(cudaMemcpyAsync(d_kr_tmp.ptr, d_kr_orig.ptr, h_kr.size() * sizeof(float), cudaMemcpyDeviceToDevice,
                               ctx.stream));
    qwen38_cuda_full_attn_gated_f32_kvbf16(d_qg.ptr, d_kr_tmp.ptr, d_vr.ptr, qnw_bf, knw_bf, 1e-6f, 10000000.0f,
                                           kAttnSeq, 0, kNh, kNkvh, kHd, kRd, d_kc.ptr, d_vc.ptr, kAttnSeq, d_qt.ptr,
                                           d_gt.ptr, d_out_fast_whole.ptr, ctx.stream, d_sp.ptr, sp_floats, true);

    // Fast ragged splits {17, 47, 5, 192, 12} covering 64/128/256 boundaries and short-tail split-KV.
    CUDA_CHECK(cudaMemcpyAsync(d_kr_tmp.ptr, d_kr_orig.ptr, h_kr.size() * sizeof(float), cudaMemcpyDeviceToDevice,
                               ctx.stream));
    {
      int off = 0;
      for (int slen : {17, 47, 5, 192, 12}) {
        qwen38_cuda_full_attn_gated_f32_kvbf16(
            d_qg.ptr + static_cast<std::size_t>(off * kQgDim), d_kr_tmp.ptr + static_cast<std::size_t>(off * kKvDim),
            d_vr.ptr + static_cast<std::size_t>(off * kKvDim), qnw_bf, knw_bf, 1e-6f, 10000000.0f, slen, off, kNh,
            kNkvh, kHd, kRd, d_kc.ptr, d_vc.ptr, kAttnSeq, d_qt.ptr, d_gt.ptr,
            d_out_fast_split.ptr + static_cast<std::size_t>(off * kOutDim), ctx.stream, d_sp.ptr, sp_floats, true);
        off += slen;
      }
    }

    // Fast 273x M=1 split-KV decode.
    CUDA_CHECK(cudaMemcpyAsync(d_kr_tmp.ptr, d_kr_orig.ptr, h_kr.size() * sizeof(float), cudaMemcpyDeviceToDevice,
                               ctx.stream));
    for (int t = 0; t < kAttnSeq; ++t) {
      qwen38_cuda_full_attn_gated_f32_kvbf16(
          d_qg.ptr + static_cast<std::size_t>(t * kQgDim), d_kr_tmp.ptr + static_cast<std::size_t>(t * kKvDim),
          d_vr.ptr + static_cast<std::size_t>(t * kKvDim), qnw_bf, knw_bf, 1e-6f, 10000000.0f, 1, t, kNh, kNkvh, kHd,
          kRd, d_kc.ptr, d_vc.ptr, kAttnSeq, d_qt.ptr, d_gt.ptr,
          d_out_fast_seq1.ptr + static_cast<std::size_t>(t * kOutDim), ctx.stream, d_sp.ptr, sp_floats, true);
    }
    ctx.synchronize();

    const std::size_t tot_out = static_cast<std::size_t>(kAttnSeq * kOutDim);
    rep.attn_fast_vs_ref_max_abs = dev_max_abs(d_out_ref.ptr, d_out_fast_whole.ptr, tot_out);
    float attn_bi = 0.0f;
    attn_bi = std::max(attn_bi, dev_max_abs(d_out_fast_whole.ptr, d_out_fast_seq1.ptr, tot_out));
    attn_bi = std::max(attn_bi, dev_max_abs(d_out_fast_split.ptr, d_out_fast_seq1.ptr, tot_out));
    rep.attn_batch_invariance_max_abs = attn_bi;
  }

  rep.passed = (rep.nvfp4_max_abs <= 1e-4f && rep.fp8_cal_max_abs <= 1e-4f && rep.bf16_max_abs <= 1e-4f &&
                rep.batch_invariance_max_abs == 0.0f && rep.gdn_prefill_vs_step_max_abs <= 1e-6f &&
                rep.gdn_batch_invariance_max_abs == 0.0f && rep.attn_fast_vs_ref_max_abs <= 1e-4f &&
                rep.attn_batch_invariance_max_abs == 0.0f);
  return rep;
}

void Qwen38DenseBackend::self_check_phase5_proj_guards(int device_id) {
  Impl impl(device_id);
  impl.ctx.bind_to_current_thread();
  impl.opts.use_tc_prefill = true;
  impl.opts.use_fp8_prefill = true;
  impl.opts.use_calibrated_fp8 = true;

  constexpr int M = 16;
  constexpr int K48 = 48;  // divisible by 16, NOT divisible by 64
  constexpr int K64 = 64;
  constexpr int N = 16;
  impl.act_quant_scratch.allocate(static_cast<std::size_t>(M * K64));

  std::mt19937 rng(202612059u);
  std::normal_distribution<float> nd(0.0f, 0.35f);
  std::vector<float> h_x1(static_cast<std::size_t>(M * K64)), h_x2(static_cast<std::size_t>(M * K64));
  for (float& v : h_x1) v = nd(rng);
  for (float& v : h_x2) v = nd(rng);
  std::vector<std::uint16_t> h_w_bf16(static_cast<std::size_t>(N * K64));
  for (auto& v : h_w_bf16) v = f32_to_bf16(nd(rng));
  std::vector<std::uint8_t> h_w_fp8_48(static_cast<std::size_t>(N * K48));
  for (auto& v : h_w_fp8_48) v = quantize_e4m3fn(nd(rng));
  std::vector<std::uint8_t> h_w_fp8_64(static_cast<std::size_t>(N * K64));
  for (auto& v : h_w_fp8_64) v = quantize_e4m3fn(nd(rng));

  DevBuf<float> d_x(h_x1.size()), d_out(static_cast<std::size_t>(M * N + 4)), d_ref(static_cast<std::size_t>(M * N));
  DevBuf<std::uint16_t> d_w_bf16(h_w_bf16.size());
  DevBuf<std::uint8_t> d_w_fp8_48(h_w_fp8_48.size()), d_w_fp8_64(h_w_fp8_64.size());
  CUDA_CHECK(cudaMemcpy(d_x.ptr, h_x1.data(), h_x1.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_w_bf16.ptr, h_w_bf16.data(), h_w_bf16.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_w_fp8_48.ptr, h_w_fp8_48.data(), h_w_fp8_48.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_w_fp8_64.ptr, h_w_fp8_64.data(), h_w_fp8_64.size(), cudaMemcpyHostToDevice));

  DevProj p_bf16;
  p_bf16.quant = Qwen38LinearQuantKind::Bf16;
  p_bf16.w_bf16 = reinterpret_cast<const __nv_bfloat16*>(d_w_bf16.ptr);
  p_bf16.out_features = N;
  p_bf16.in_features = K64;

  DevProj p_fp8_64;
  p_fp8_64.quant = Qwen38LinearQuantKind::Fp8E4M3;
  p_fp8_64.w_u8 = d_w_fp8_64.ptr;
  p_fp8_64.out_features = N;
  p_fp8_64.in_features = K64;
  p_fp8_64.weight_scale = 0.25f;
  p_fp8_64.input_scale = 0.5f;

  DevProj p_fp8_48 = p_fp8_64;
  p_fp8_48.w_u8 = d_w_fp8_48.ptr;
  p_fp8_48.in_features = K48;

  // Unconditional cross-path cache invalidation when reuse_cached_x_bf16 is false.
  impl.tc_x_cached_src = d_x.ptr;
  impl.tc_x_cached_m = M;
  impl.tc_x_cached_k = K64;
  impl.tc_x_cached_scale = 0.0f;
  impl.tc_x_fp8_cached_src = d_x.ptr;
  impl.tc_x_fp8_cached_m = M;
  impl.tc_x_fp8_cached_k = K64;
  impl.tc_x_fp8_cached_scale = p_fp8_64.input_scale;
  impl.tc_sm120_x_cached_src = d_x.ptr;
  impl.tc_sm120_x_cached_m = M;
  impl.tc_sm120_x_cached_k = K64;
  impl.proj_forward_f32(p_fp8_64, d_x.ptr, M, d_out.ptr, /*reuse_cached_x_bf16=*/false);
  if (impl.tc_sm120_x_cached_src != nullptr) {
    throw std::runtime_error("self_check_phase5_proj_guards: tc_sm120_x_cached_src not invalidated");
  }
  if (impl.cublas_fp8_supported && impl.tc_x_cached_src != nullptr) {
    throw std::runtime_error("self_check_phase5_proj_guards: tc_x_cached_src stale after cublas_fp8");
  }
  if (!impl.cublas_fp8_supported && impl.tc_x_fp8_cached_src != nullptr) {
    throw std::runtime_error("self_check_phase5_proj_guards: tc_x_fp8_cached_src stale after non-fp8 path");
  }
  if (!impl.cublas_bf16_supported && impl.tc_x_cached_src != nullptr) {
    throw std::runtime_error("self_check_phase5_proj_guards: tc_x_cached_src stale after scalar path");
  }
  // Overwrite d_x in-place and run FP8 (reuse=false) -> BF16 (reuse=true): BF16 must not read stale x1.
  CUDA_CHECK(cudaMemcpy(d_x.ptr, h_x2.data(), h_x2.size() * sizeof(float), cudaMemcpyHostToDevice));
  impl.proj_forward_f32(p_fp8_64, d_x.ptr, M, d_out.ptr, /*reuse_cached_x_bf16=*/false);
  impl.proj_forward_f32(p_bf16, d_x.ptr, M, d_out.ptr, /*reuse_cached_x_bf16=*/true);
  qwen38_cuda_bf16_linear_f32_batched(d_x.ptr, p_bf16.w_bf16, M, N, K64, d_ref.ptr, impl.ctx.stream);
  impl.ctx.synchronize();
  std::vector<float> h_out(static_cast<std::size_t>(M * N)), h_ref(static_cast<std::size_t>(M * N));
  CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.ptr, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref.ptr, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
  for (std::size_t i = 0; i < h_out.size(); ++i) {
    if (std::fabs(h_out[i] - h_ref[i]) > 2e-2f) {
      throw std::runtime_error("self_check_phase5_proj_guards: cross-path stale activation detected");
    }
  }

  // Calibrated FP8 with in_features % 64 != 0 (48) must fall back cleanly instead of throwing.
  impl.proj_forward_f32(p_fp8_48, d_x.ptr, M, d_out.ptr, /*reuse_cached_x_bf16=*/false);
  // Unaligned out_f32 (+1 float = 4B alignment, not 16B) must be rejected cleanly by try_run_cublas_lt_fp8_to_f32.
  if (impl.try_run_cublas_lt_fp8_to_f32(d_w_fp8_64.ptr, d_w_fp8_64.ptr, d_out.ptr + 1, M, N, K64, 1.0f)) {
    throw std::runtime_error("self_check_phase5_proj_guards: unaligned out_f32 accepted by cublasLt FP8");
  }

  // Lazy scratch telemetry must account for thermal rehydration and batched decode buffers.
  const std::uint64_t before_bytes = impl.lazy_scratch_device_bytes();
  impl.thermal_saved_rec_dev.allocate(1024);
  impl.decode_split_scratch_dev.allocate(512);
  impl.thermal_rehyd_q4_staging_dev.allocate(2048);
  const std::uint64_t after_bytes = impl.lazy_scratch_device_bytes();
  const std::uint64_t expected_delta = (1024ull + 512ull) * sizeof(float) + 2048ull;
  if (after_bytes - before_bytes != expected_delta) {
    throw std::runtime_error("self_check_phase5_proj_guards: lazy_scratch_device_bytes delta mismatch");
  }
}

Qwen38DenseBackend::Qwen38DenseBackend(const Qwen38DenseLoadOptions& options)
    : impl_(std::make_unique<Impl>(options.device_id)) {
  if (options.max_ctx <= 0 || options.prefill_chunk <= 0) {
    throw std::invalid_argument("Qwen38DenseBackend max_ctx and prefill_chunk must be > 0");
  }
  if (options.max_batch < 1 || options.max_batch > kQwen38MaxSupportedBatch) {
    throw std::invalid_argument("Qwen38DenseBackend max_batch must be in [1, " +
                                std::to_string(kQwen38MaxSupportedBatch) + "]");
  }
  impl_->opts = options;
  const ingine::hal::DeviceCaps dev_caps = ingine::hal::query_device_caps(options.device_id);
  impl_->backend_name = ingine::hal::backend_name(dev_caps.backend);
  impl_->device_arch = dev_caps.arch_name;
  auto& log = ingine::engine::server_log();
  const auto t_total0 = std::chrono::steady_clock::now();
  if (const char* env_ba = std::getenv("INGINE_QWEN38_FUSED_IN_PROJ_BA"); env_ba && env_ba[0] == '0') {
    impl_->opts.use_fused_in_proj_ba = false;
  }
  if (const char* env_cr = std::getenv("INGINE_QWEN38_GDN_CONV_RING"); env_cr && env_cr[0] == '0') {
    impl_->opts.use_gdn_conv_ring = false;
  }
  if (const char* env_i8 = std::getenv("INGINE_QWEN38_PARK_GDN_INT8"); env_i8 && env_i8[0] == '0') {
    impl_->opts.use_park_gdn_int8 = false;
  }
  if (const char* env_adw = std::getenv("INGINE_QWEN38_AUTO_DENSE_WINDOW"); env_adw && env_adw[0] == '0') {
    impl_->opts.auto_size_dense_window = false;
  }

  log.info("qwen38-dense: loading {} on device {} ({}, backend={}, arch={}, verify_pins={})",
           options.model_dir.string(), options.device_id, dev_caps.name, impl_->backend_name, impl_->device_arch,
           options.verify_pins ? "on" : "off");
  const auto t_sha0 = std::chrono::steady_clock::now();
  if (options.verify_pins) {
    if (options.expected_pins.has_value()) {
      impl_->manifest = Qwen38Manifest::inspect_pinned(options.model_dir, *options.expected_pins, options.revision);
    } else if (const auto def_spec = qwen38_default_pin_spec_for_dir(options.model_dir); def_spec.has_value()) {
      impl_->manifest = Qwen38Manifest::inspect_pinned(options.model_dir, *def_spec, options.revision);
    } else {
      impl_->manifest = Qwen38Manifest::inspect(options.model_dir, false, options.revision);
    }
  } else {
    impl_->manifest = Qwen38Manifest::inspect(options.model_dir, false, options.revision);
  }
  const double sha_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sha0).count();

  const auto& m = impl_->manifest;
  std::uint64_t total_shard_bytes = 0;
  for (const auto& [sname, sbytes] : m.shard_sizes) total_shard_bytes += sbytes;
  const bool log_shard_progress = (total_shard_bytes >= (64ull << 20));
  if (log_shard_progress) {
    log.info("qwen38-dense: manifest verified in {:.1f}s ({} shard(s), {:.2f} GiB on disk, {:.2f} GiB active text weights, pins_verified={}); uploading weights...",
             sha_ms / 1000.0, m.shard_files.size(), double(total_shard_bytes) / double(1ull << 30),
             double(m.memory_budget.text_weight_bytes) / double(1ull << 30),
             (options.verify_pins && m.checkpoint.verification_level == ingine::model::VerificationLevel::PinnedVerified &&
              m.checkpoint.shard_digests_verified)
                 ? "true"
                 : "false");
  }
  const auto& c = m.config;
  c.validate();
  const int eff_logical_max_ctx = (options.logical_max_ctx > 0) ? options.logical_max_ctx : options.max_ctx;
  if (eff_logical_max_ctx < options.max_ctx) {
    throw std::invalid_argument("logical_max_ctx must be >= physical max_ctx");
  }
  if (!options.thermal_enabled && eff_logical_max_ctx > c.max_position_embeddings) {
    throw std::invalid_argument("max_ctx exceeds model max_position_embeddings");
  }
  if (options.thermal_enabled && eff_logical_max_ctx > kQwen38ThermalMaxCtx) {
    throw std::invalid_argument("logical_max_ctx exceeds Phase 2 Thermal KV ceiling (5242880)");
  }
  if (options.park_mb < -1 || options.park_host_mb < 0) {
    throw std::invalid_argument("invalid park_mb or park_host_mb");
  }
  impl_->logical_max_ctx = eff_logical_max_ctx;

  bool allow_nvfp4_tc = impl_->cublas_nvfp4_supported && options.use_tc_prefill && options.use_calibrated_fp8 &&
                        (c.weight_precision == Qwen38WeightPrecision::MixedFp8Nvfp4) &&
                        (c.hidden_size >= 128) && ((c.hidden_size & 127) == 0) &&
                        (c.intermediate_size >= 128) && ((c.intermediate_size & 127) == 0);
  if (const char* env_nvfp4 = std::getenv("INGINE_QWEN38_NVFP4_TC"); env_nvfp4 && env_nvfp4[0] == '0') {
    allow_nvfp4_tc = false;
  }
  impl_->use_cublas_nvfp4 = allow_nvfp4_tc;

  bool allow_sm120 = options.allow_tc_sm120 && !impl_->use_cublas_nvfp4;
  if (const char* env_sm120 = std::getenv("INGINE_QWEN38_TC_SM120"); env_sm120 && env_sm120[0] == '0') {
    allow_sm120 = false;
  }
  impl_->use_tc_sm120 = allow_sm120 && options.use_calibrated_fp8 && m.elastic_profile.empty() &&
                        (c.weight_precision == Qwen38WeightPrecision::MixedFp8Nvfp4) &&
                        qwen38_tc_sm120_device_supported(options.device_id);
  const bool tc_prefill_active = options.use_tc_prefill && impl_->cublas_bf16_supported;

  ingine::model::RuntimeOptions ropt;
  ropt.model_dir = options.model_dir;
  ropt.max_ctx = eff_logical_max_ctx;
  ropt.prefill_chunk = options.prefill_chunk;
  ropt.dense_fp8 = (c.weight_precision == Qwen38WeightPrecision::MixedFp8Nvfp4);
  ropt.prefix_cache = options.prefix_cache;
  ropt.kv_fp8 = options.kv_fp8;
  ropt.kv_q4 = options.thermal_enabled;
  ropt.qsa_sidecar = options.qsa_sidecar;
  ropt.park_mb = options.park_mb;
  ropt.park_host_mb = options.park_host_mb;
  ropt.max_batch = options.max_batch;
  const std::string kv_mode_str =
      options.thermal_enabled ? "thermal_q4" : (options.kv_fp8 ? "dense_fp8" : "dense_bf16");
  profile_ = make_qwen38_worker_profile(m, ropt, kv_mode_str, "dense");
  profile_.state_identity.act_dtype =
      impl_->use_tc_sm120 ? ingine::model::ActivationDtype::Fp16 : ingine::model::ActivationDtype::Fp32;
  profile_.state_identity.numeric_abi = impl_->make_numeric_abi(tc_prefill_active, options.use_fast_attn);
  profile_.state_identity.kv_format =
      options.thermal_enabled ? (options.kv_fp8 ? "gdn_f32_conv_f32_kv_thermal_q4_actfp8" : "gdn_f32_conv_f32_kv_thermal_q4")
                              : (options.kv_fp8 ? "gdn_f32_conv_f32_kv_fp8" : "gdn_f32_conv_f32_kv_bf16");
  load_stats_.tc_prefill_active = tc_prefill_active;

  load_stats_.pins_verified =
      options.verify_pins && m.checkpoint.verification_level == ingine::model::VerificationLevel::PinnedVerified &&
      m.checkpoint.shard_digests_verified;
  load_stats_.cold_manifest_sha_ms = sha_ms;

  std::size_t vram_free_before = 0, vram_total = 0;
  CUDA_CHECK(cudaMemGetInfo(&vram_free_before, &vram_total));

  const auto t_ld0 = std::chrono::steady_clock::now();

  // Plan device arena + small F32/scalar staging across every active text tensor.
  std::uint64_t dev_arena_bytes = 0;
  std::unordered_map<std::string, CopySpec> copy_specs;
  std::deque<HostScalarEntry> scalar_entries;
  std::deque<HostF32VecEntry> f32_entries;

  auto plan_dev = [&](const std::string& name) -> std::uint64_t {
    const auto it = m.active_tensors.find(name);
    if (it == m.active_tensors.end()) throw std::invalid_argument("missing active tensor: " + name);
    const std::uint64_t off = align_up(dev_arena_bytes);
    dev_arena_bytes = off + it->second.byte_size();
    copy_specs.emplace(name, CopySpec{&it->second, true, off, nullptr});
    return off;
  };

  auto plan_scalar = [&](const std::string& name, float* dst_field) {
    const auto it = m.active_tensors.find(name);
    if (it == m.active_tensors.end()) throw std::invalid_argument("missing scalar tensor: " + name);
    scalar_entries.push_back(HostScalarEntry{dst_field, it->second.dtype, {}});
    copy_specs.emplace(name, CopySpec{&it->second, false, 0, &scalar_entries.back().raw});
  };

  std::size_t f32_total_elems = 0;
  auto plan_f32_vec = [&](const std::string& name, std::size_t elems) -> std::size_t {
    const auto it = m.active_tensors.find(name);
    if (it == m.active_tensors.end()) throw std::invalid_argument("missing 1D GDN tensor: " + name);
    const std::size_t off = f32_total_elems;
    f32_total_elems += elems;
    f32_entries.push_back(HostF32VecEntry{off, elems, it->second.dtype, name, {}});
    copy_specs.emplace(name, CopySpec{&it->second, false, 0, &f32_entries.back().raw});
    return off;
  };

  struct PlannedProj {
    DevProj* dst = nullptr;
    std::uint64_t main_off = 0;
    std::uint64_t scale_off = 0;
  };
  std::vector<PlannedProj> planned_projs;
  planned_projs.reserve(static_cast<std::size_t>(c.num_hidden_layers) * 9u + 1u);

  // Stage a9 opt-in Zero-Peak Streaming 3.000 bpw load: quantize eligible BF16 layer projections
  // directly from a ~45 MiB single-matrix staging buffer into p1_wpack_arena/p1_wscale_arena during
  // safetensors streaming so peak physical VRAM never allocates the 7.1 GiB BF16 projection arena.
  const bool stream_3bpw_requested =
      options.phase1_3bpw.enabled && options.phase1_3bpw.streaming_load && !impl_->use_tc_sm120 && !impl_->use_cublas_nvfp4;
  bool stream_3bpw_mlp_only = options.phase1_3bpw.mlp_only;
  int stream_3bpw_eff_max_m = 0;
  if (stream_3bpw_requested) {
    ingine::phase1::validate_phase1_3bpw_ptq_eligibility("qwen3_5", /*has_qat_or_flea_weights=*/false);
    cudaDeviceProp sprop{};
    int sm_major = 8;
    int sm_minor = 6;
    if (cudaGetDeviceProperties(&sprop, options.device_id) == cudaSuccess) {
      sm_major = sprop.major;
      sm_minor = sprop.minor;
    }
    AtlasDynamicKneeKey knee_key{};
    knee_key.t_context_band = static_cast<uint32_t>(ATLAS_CTX_BAND_SHORT);
    knee_key.l_layer_norm_q8 = 128u;
    knee_key.p_hw_arch_id = static_cast<uint16_t>(
        (sm_major >= 12) ? ATLAS_HW_CUDA_SM120
                         : ((sm_major == 8 && sm_minor >= 9) ? ATLAS_HW_CUDA_SM89
                                                             : ((sm_major >= 8) ? ATLAS_HW_CUDA_SM86 : ATLAS_HW_CUDA_SM70)));
    knee_key.q_quant_regime = static_cast<uint16_t>(ATLAS_QUANT_3BPW_PTQ);
    knee_key.model_family_id = static_cast<uint16_t>(ATLAS_FAMILY_HYBRID_GDN_3TO1);
    knee_key.model_hidden_size = static_cast<uint32_t>(c.hidden_size > 0 ? c.hidden_size : 0);
    const AtlasDynamicKneeEntry knee = atlas_dynamic_knee_lookup(&knee_key, nullptr);
    if (!options.phase1_3bpw.mlp_only && knee.mlp_only_3bpw != 0u) {
      stream_3bpw_mlp_only = true;
    }
    stream_3bpw_eff_max_m = (options.phase1_3bpw.fused_gemv_max_m > 0)
                                ? std::clamp(options.phase1_3bpw.fused_gemv_max_m, 1, 8)
                                : std::clamp(static_cast<int>(knee.fused_gemv_max_m), 1, 8);
  }
  struct Stream3BpwTarget {
    DevProj* dst = nullptr;
    std::size_t wp_off = 0;
    std::size_t ws_off = 0;
    int n_rows = 0;
    int in_cols = 0;
  };
  std::vector<Stream3BpwTarget> stream_3bpw_targets;
  std::size_t stream_wpack_words = 0;
  std::size_t stream_wscale_elems = 0;
  std::size_t stream_max_w_elems = 0;
  std::size_t stream_max_k = 0;
  std::uint64_t stream_orig_bf16_bytes = 0;
  int stream_total_layer_projs = 0;

  const bool is_elastic = !m.elastic_profile.empty();
  auto plan_proj = [&](const std::string& prefix, int out_f, int in_f, Qwen38LinearQuantKind default_q, DevProj* dst,
                       bool is_layer_proj = true, bool is_mlp = false) {
    const Qwen38LinearQuantKind q = m.quant_for(prefix, default_q);
    dst->out_features = out_f;
    dst->in_features = in_f;
    dst->quant = q;
    if (is_layer_proj) ++stream_total_layer_projs;
    const bool use_stream_3bpw = stream_3bpw_requested && is_layer_proj && (q == Qwen38LinearQuantKind::Bf16) &&
                                 (!stream_3bpw_mlp_only || is_mlp) && (out_f >= 64) && (in_f >= 64) &&
                                 ((in_f % 64) == 0);
    if (use_stream_3bpw) {
      const auto it = m.active_tensors.find(prefix + ".weight");
      if (it == m.active_tensors.end()) throw std::invalid_argument("missing active tensor: " + prefix + ".weight");
      const std::size_t N = static_cast<std::size_t>(out_f);
      const std::size_t K = static_cast<std::size_t>(in_f);
      const std::uint64_t expect_bf16_bytes = static_cast<std::uint64_t>(N * K) * sizeof(__nv_bfloat16);
      if (it->second.byte_size() != expect_bf16_bytes) {
        throw std::invalid_argument("streaming 3bpw tensor byte size mismatch for " + prefix + ".weight");
      }
      const std::size_t groups = N * (K >> 6);
      const int idx = static_cast<int>(stream_3bpw_targets.size());
      stream_3bpw_targets.push_back(Stream3BpwTarget{dst, stream_wpack_words, stream_wscale_elems, out_f, in_f});
      stream_wpack_words += groups * 6u;
      stream_wscale_elems += groups;
      stream_max_w_elems = std::max(stream_max_w_elems, N * K);
      stream_max_k = std::max(stream_max_k, K);
      stream_orig_bf16_bytes += expect_bf16_bytes;
      copy_specs.emplace(prefix + ".weight", CopySpec{&it->second, true, 0ull, nullptr, idx});
      return;
    }
    PlannedProj pp;
    pp.dst = dst;
    pp.main_off = plan_dev(prefix + ".weight");
    const bool has_in_scale = m.active_tensors.find(prefix + ".input_scale") != m.active_tensors.end();
    if (q == Qwen38LinearQuantKind::Fp8E4M3) {
      plan_scalar(prefix + ".weight_scale", &dst->weight_scale);
      if (!is_elastic || has_in_scale) plan_scalar(prefix + ".input_scale", &dst->input_scale);
    } else if (q == Qwen38LinearQuantKind::Nvfp4 || q == Qwen38LinearQuantKind::Atlas3 ||
               q == Qwen38LinearQuantKind::Atlas2) {
      pp.scale_off = plan_dev(prefix + ".weight_scale");
      plan_scalar(prefix + ".weight_scale_2", &dst->weight_scale_2);
      if (!is_elastic || has_in_scale) plan_scalar(prefix + ".input_scale", &dst->input_scale);
    }
    planned_projs.push_back(pp);
  };

  impl_->embed_quant = m.quant_for("model.language_model.embed_tokens", Qwen38LinearQuantKind::Bf16);
  const std::uint64_t embed_off = plan_dev("model.language_model.embed_tokens.weight");
  std::uint64_t embed_scale_off = 0;
  if (impl_->embed_quant == Qwen38LinearQuantKind::Fp8E4M3) {
    plan_scalar("model.language_model.embed_tokens.weight_scale", &impl_->embed_scale);
  } else if (impl_->embed_quant == Qwen38LinearQuantKind::Nvfp4) {
    embed_scale_off = plan_dev("model.language_model.embed_tokens.weight_scale");
    plan_scalar("model.language_model.embed_tokens.weight_scale_2", &impl_->embed_scale);
  }
  const std::uint64_t norm_off = plan_dev("model.language_model.norm.weight");
  if (!c.tie_word_embeddings) {
    plan_proj("lm_head", c.vocab_size, c.hidden_size, c.lm_head_quant(), &impl_->lm_head,
              /*is_layer_proj=*/false, /*is_mlp=*/false);
  }

  impl_->layers.resize(static_cast<std::size_t>(c.num_hidden_layers));
  struct LayerOffsets {
    std::uint64_t in_norm = 0, post_norm = 0, q_norm = 0, k_norm = 0;
    std::size_t a_log = 0, dt_bias = 0, conv1d = 0, lin_norm = 0;
  };
  std::vector<LayerOffsets> layer_offs(static_cast<std::size_t>(c.num_hidden_layers));

  for (int li = 0; li < c.num_hidden_layers; ++li) {
    auto& l = impl_->layers[static_cast<std::size_t>(li)];
    auto& lo = layer_offs[static_cast<std::size_t>(li)];
    l.kind = c.layer_types[static_cast<std::size_t>(li)];
    const std::string lp = "model.language_model.layers." + std::to_string(li);
    lo.in_norm = plan_dev(lp + ".input_layernorm.weight");
    lo.post_norm = plan_dev(lp + ".post_attention_layernorm.weight");
    if (l.kind == Qwen38LayerKind::LinearAttention) {
      const std::string attn = lp + ".linear_attn";
      lo.a_log = plan_f32_vec(attn + ".A_log", static_cast<std::size_t>(c.linear_num_value_heads));
      lo.dt_bias = plan_f32_vec(attn + ".dt_bias", static_cast<std::size_t>(c.linear_num_value_heads));
      lo.conv1d = plan_f32_vec(
          attn + ".conv1d.weight",
          static_cast<std::size_t>(c.linear_conv_dim()) * static_cast<std::size_t>(c.linear_conv_kernel_dim));
      lo.lin_norm = plan_f32_vec(attn + ".norm.weight", static_cast<std::size_t>(c.linear_value_head_dim));
      plan_proj(attn + ".in_proj_a", c.linear_num_value_heads, c.hidden_size, Qwen38LinearQuantKind::Bf16, &l.in_proj_a, true, false);
      plan_proj(attn + ".in_proj_b", c.linear_num_value_heads, c.hidden_size, Qwen38LinearQuantKind::Bf16, &l.in_proj_b, true, false);
      plan_proj(attn + ".in_proj_qkv", c.linear_conv_dim(), c.hidden_size, c.linear_attn_quant(), &l.in_proj_qkv, true, false);
      plan_proj(attn + ".in_proj_z", c.linear_value_dim(), c.hidden_size, c.linear_attn_quant(), &l.in_proj_z, true, false);
      plan_proj(attn + ".out_proj", c.hidden_size, c.linear_value_dim(), c.linear_attn_quant(), &l.out_proj, true, false);
    } else {
      const std::string attn = lp + ".self_attn";
      lo.q_norm = plan_dev(attn + ".q_norm.weight");
      lo.k_norm = plan_dev(attn + ".k_norm.weight");
      plan_proj(attn + ".q_proj", c.full_q_proj_out_dim(), c.hidden_size, c.full_attn_quant(), &l.q_proj, true, false);
      plan_proj(attn + ".k_proj", c.full_kv_proj_out_dim(), c.hidden_size, c.full_attn_quant(), &l.k_proj, true, false);
      plan_proj(attn + ".v_proj", c.full_kv_proj_out_dim(), c.hidden_size, c.full_attn_quant(), &l.v_proj, true, false);
      plan_proj(attn + ".o_proj", c.hidden_size, c.num_attention_heads * c.head_dim, c.full_attn_quant(), &l.o_proj, true, false);
    }
    plan_proj(lp + ".mlp.gate_proj", c.intermediate_size, c.hidden_size, c.mlp_quant(), &l.gate_proj, true, true);
    plan_proj(lp + ".mlp.up_proj", c.intermediate_size, c.hidden_size, c.mlp_quant(), &l.up_proj, true, true);
    plan_proj(lp + ".mlp.down_proj", c.hidden_size, c.intermediate_size, c.mlp_quant(), &l.down_proj, true, true);
  }

  impl_->weights_arena.allocate(dev_arena_bytes);
  impl_->f32_arena.allocate(f32_total_elems);

  const bool stream_3bpw_active = !stream_3bpw_targets.empty();
  DevBuf<__nv_bfloat16> stream_stage_bf16;
  double stream_quant_ms = 0.0;
  std::uint64_t stream_peak_vram_bytes = 0ull;
  if (stream_3bpw_active) {
    __half2 h_cb[64]{};
    if (options.phase1_3bpw.use_weyl_a2_codebook) {
      const auto weyl = ingine::wave37::build_weyl_a2_codebook_64();
      float cb_f32[128]{};
      for (int i = 0; i < 64; ++i) {
        cb_f32[2 * i + 0] = weyl[static_cast<std::size_t>(i)][0];
        cb_f32[2 * i + 1] = weyl[static_cast<std::size_t>(i)][1];
      }
      ingine::kernels::dense::convert_codebook_f32_to_half2(cb_f32, h_cb);
    } else {
      ingine::kernels::dense::build_8gon_codebook_half2(h_cb);
    }
    impl_->p1_cb_h2.allocate(64u);
    CUDA_CHECK(cudaMemcpyAsync(impl_->p1_cb_h2.ptr, h_cb, 64u * sizeof(__half2), cudaMemcpyHostToDevice, impl_->ctx.stream));
    CUDA_CHECK(cudaStreamSynchronize(impl_->ctx.stream));
    impl_->p1_wpack_arena.allocate(stream_wpack_words);
    impl_->p1_wscale_arena.allocate(stream_wscale_elems);
    stream_stage_bf16.allocate(stream_max_w_elems);
    std::size_t vfree_s = 0, vtot_s = 0;
    CUDA_CHECK(cudaMemGetInfo(&vfree_s, &vtot_s));
    stream_peak_vram_bytes = (vram_free_before > vfree_s) ? (vram_free_before - vfree_s) : 0ull;
  }

  // Group CopySpecs by shard and stream directly to device / tiny staging vectors.
  std::unordered_map<std::string, std::vector<const CopySpec*>> by_shard;
  for (const auto& [name, spec] : copy_specs) {
    by_shard[spec.info->shard_file].push_back(&spec);
  }

  const bool is_pinned = load_stats_.pins_verified;
  std::uint64_t uploaded_shard_bytes = 0;
  for (std::size_t si = 0; si < m.shard_files.size(); ++si) {
    const std::string& shard = m.shard_files[si];
    const auto sz_it = m.shard_sizes.find(shard);
    const std::uint64_t shard_bytes = (sz_it != m.shard_sizes.end()) ? sz_it->second : 0ull;
    if (log_shard_progress) {
      log.info("qwen38-dense: loading shard {}/{} ({}, {:.2f} GiB, verified_stream={})", si + 1,
               m.shard_files.size(), shard, double(shard_bytes) / double(1ull << 30), is_pinned ? "on" : "off");
    }
    const auto shard_it = by_shard.find(shard);
    if (shard_it == by_shard.end() || shard_it->second.empty()) {
      if (is_pinned) {
        (void)m.stream_verified_file(options.model_dir, shard, {}, {}, {}, 4ull << 20);
      }
      uploaded_shard_bytes += shard_bytes;
      if (log_shard_progress) {
        const double up_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ld0).count();
        log.info("qwen38-dense: shard {}/{} complete ({:.2f}/{:.2f} GiB, {:.1f}s elapsed)", si + 1,
                 m.shard_files.size(), double(uploaded_shard_bytes) / double(1ull << 30),
                 double(total_shard_bytes) / double(1ull << 30), up_s);
      }
      continue;
    }

    const auto& specs = shard_it->second;
    std::array<std::uint8_t, 8> hdr_bytes{};
    std::uint8_t hdr_have = 0;
    bool targets_built = false;
    std::vector<ActiveTarget> targets;
    std::size_t next_target = 0;

    auto on_chunk = [&](std::uint64_t off, std::span<const std::uint8_t> chunk) {
      if (off < 8) {
        const std::uint64_t take = std::min<std::uint64_t>(8 - off, chunk.size());
        std::memcpy(hdr_bytes.data() + off, chunk.data(), static_cast<std::size_t>(take));
        hdr_have = static_cast<std::uint8_t>(std::max<std::uint64_t>(hdr_have, off + take));
      }
      if (!targets_built && hdr_have == 8) {
        const std::uint64_t data_base = 8ull + parse_header_len_le(hdr_bytes);
        targets.reserve(specs.size());
        for (const CopySpec* sp : specs) {
          if (!sp->to_device) sp->host_dst->assign(sp->info->byte_size(), 0u);
          targets.push_back(ActiveTarget{data_base + sp->info->data_offset_begin,
                                         data_base + sp->info->data_offset_end, sp->to_device, sp->dev_offset,
                                         sp->host_dst, sp->stream_3bpw_idx});
        }
        std::sort(targets.begin(), targets.end(),
                  [](const ActiveTarget& a, const ActiveTarget& b) { return a.file_begin < b.file_begin; });
        targets_built = true;
      }
      if (!targets_built) return;
      const std::uint64_t c0 = off;
      const std::uint64_t c1 = off + chunk.size();
      while (next_target < targets.size() && targets[next_target].file_end <= c0) ++next_target;
      for (std::size_t ti = next_target; ti < targets.size(); ++ti) {
        const ActiveTarget& tg = targets[ti];
        if (tg.file_begin >= c1) break;
        const std::uint64_t s0 = std::max(c0, tg.file_begin);
        const std::uint64_t s1 = std::min(c1, tg.file_end);
        const std::size_t n = static_cast<std::size_t>(s1 - s0);
        const std::uint8_t* src = chunk.data() + static_cast<std::size_t>(s0 - c0);
        const std::uint64_t dst_off = s0 - tg.file_begin;
        if (tg.stream_3bpw_idx >= 0) {
          auto* stage_u8 = reinterpret_cast<std::uint8_t*>(stream_stage_bf16.ptr);
          CUDA_CHECK(cudaMemcpyAsync(stage_u8 + dst_off, src, n, cudaMemcpyHostToDevice, impl_->ctx.stream));
          if (s1 == tg.file_end) {
            const auto tq0 = std::chrono::steady_clock::now();
            const auto& stg = stream_3bpw_targets[static_cast<std::size_t>(tg.stream_3bpw_idx)];
            std::uint32_t* dst_wp = impl_->p1_wpack_arena.ptr + stg.wp_off;
            __half* dst_ws = impl_->p1_wscale_arena.ptr + stg.ws_off;
            const cudaError_t qe = ingine::kernels::dense::launch_quantize_bf16_to_3bpw_g64(
                stream_stage_bf16.ptr, 1.0f, impl_->p1_cb_h2.ptr, options.phase1_3bpw.use_wht64_ptq, dst_wp, dst_ws,
                stg.n_rows, stg.in_cols, impl_->ctx.stream);
            if (qe != cudaSuccess) {
              throw std::runtime_error(std::string("streaming 3bpw quant kernel failed: ") + cudaGetErrorString(qe));
            }
            CUDA_CHECK(cudaStreamSynchronize(impl_->ctx.stream));
            stream_quant_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tq0).count();
            stg.dst->p1_3bpw_active = true;
            stg.dst->p1_wht64 = options.phase1_3bpw.use_wht64_ptq;
            stg.dst->p1_wpack = dst_wp;
            stg.dst->p1_wscale = dst_ws;
          }
        } else if (tg.to_device) {
          CUDA_CHECK(cudaMemcpy(impl_->weights_arena.ptr + tg.dev_offset + dst_off, src, n, cudaMemcpyHostToDevice));
        } else {
          std::memcpy(tg.host_dst->data() + dst_off, src, n);
        }
      }
    };

    auto on_abort = [&]() {
      stream_stage_bf16.free();
      impl_->clear_p1_3bpw_plans();
      impl_->weights_arena.free();
      impl_->f32_arena.free();
    };

    if (is_pinned) {
      (void)m.stream_verified_file(options.model_dir, shard, on_chunk, {}, on_abort, 4ull << 20);
    } else {
      stream_unpinned_shard(m, options.model_dir, shard, on_chunk, on_abort);
    }
    uploaded_shard_bytes += shard_bytes;
    if (log_shard_progress) {
      const double up_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ld0).count();
      log.info("qwen38-dense: shard {}/{} complete ({:.2f}/{:.2f} GiB, {:.1f}s elapsed)", si + 1,
               m.shard_files.size(), double(uploaded_shard_bytes) / double(1ull << 30),
               double(total_shard_bytes) / double(1ull << 30), up_s);
    }
  }

  std::uint64_t stream_3bpw_resident_bytes = 0ull;
  if (stream_3bpw_active) {
    stream_stage_bf16.free();
    if (stream_max_w_elems > 0 && impl_->tc_w_bf16.count < stream_max_w_elems) {
      impl_->tc_w_bf16.allocate(stream_max_w_elems);
    }
    const std::size_t max_act_m =
        static_cast<std::size_t>(std::max({options.prefill_chunk, options.max_batch, 16}));
    if (stream_max_k > 0) {
      const std::size_t need_x = max_act_m * stream_max_k;
      if (options.phase1_3bpw.use_wht64_ptq && impl_->p1_x_wht_f32.count < need_x) {
        impl_->p1_x_wht_f32.allocate(need_x);
      }
      if (impl_->tc_x_bf16.count < need_x) {
        impl_->tc_x_bf16.allocate(need_x);
      }
    }
    stream_3bpw_resident_bytes = static_cast<std::uint64_t>(stream_wpack_words) * sizeof(std::uint32_t) +
                                 static_cast<std::uint64_t>(stream_wscale_elems) * sizeof(__half) +
                                 static_cast<std::uint64_t>(64u) * sizeof(__half2);
    Qwen38Phase1Alpha3BpwStats st{};
    st.enabled = true;
    st.use_weyl_a2_codebook = options.phase1_3bpw.use_weyl_a2_codebook;
    st.use_wht64_ptq = options.phase1_3bpw.use_wht64_ptq;
    st.mlp_only = stream_3bpw_mlp_only;
    st.streaming_loaded = true;
    st.source_weights_released = true;
    st.fused_gemv_max_m = stream_3bpw_eff_max_m;
    st.quantized_projections = static_cast<int>(stream_3bpw_targets.size());
    st.total_projections = stream_total_layer_projs;
    st.quant_ms = stream_quant_ms;
    st.original_bf16_bytes = stream_orig_bf16_bytes;
    st.resident_3bpw_bytes = stream_3bpw_resident_bytes;
    st.vram_bytes_saved = (stream_orig_bf16_bytes > stream_3bpw_resident_bytes)
                              ? (stream_orig_bf16_bytes - stream_3bpw_resident_bytes)
                              : 0ull;
    impl_->p1_3bpw_stats = st;
    profile_.state_identity.numeric_abi = impl_->make_numeric_abi(tc_prefill_active, options.use_fast_attn,
                                                                  Qwen38ShifterMode::Off, false, st);
  }

  // Decode staged scalar scales and 1D F32 GDN arrays (ONLY after all shards verified/loaded).
  for (const auto& se : scalar_entries) {
    *se.target_field = decode_scalar_bytes(se.raw, se.dtype, "scalar");
  }
  std::vector<float> host_f32_all(f32_total_elems, 0.0f);
  for (const auto& fe : f32_entries) {
    decode_f32_vec_bytes(fe.raw, fe.dtype, fe.elems, fe.name, host_f32_all, fe.f32_offset);
  }
  if (f32_total_elems > 0) {
    CUDA_CHECK(cudaMemcpy(impl_->f32_arena.ptr, host_f32_all.data(), f32_total_elems * sizeof(float),
                          cudaMemcpyHostToDevice));
  }
  // Ensure all legacy stream-0 weight/f32 H2D transfers are fully visible to non-blocking ctx.stream.
  CUDA_CHECK(cudaDeviceSynchronize());

  // Resolve device pointers inside arenas.
  const std::uint8_t* wbase = impl_->weights_arena.ptr;
  const float* fbase = impl_->f32_arena.ptr;
  if (impl_->embed_quant == Qwen38LinearQuantKind::Bf16) {
    impl_->embed_tokens = reinterpret_cast<const __nv_bfloat16*>(wbase + embed_off);
  } else if (impl_->embed_quant == Qwen38LinearQuantKind::Fp8E4M3) {
    impl_->embed_u8 = wbase + embed_off;
  } else {
    impl_->embed_u8 = wbase + embed_off;
    impl_->embed_scales = wbase + embed_scale_off;
  }
  impl_->final_norm = reinterpret_cast<const __nv_bfloat16*>(wbase + norm_off);
  for (const auto& pp : planned_projs) {
    if (pp.dst->quant == Qwen38LinearQuantKind::Bf16) {
      pp.dst->w_bf16 = reinterpret_cast<const __nv_bfloat16*>(wbase + pp.main_off);
    } else if (pp.dst->quant == Qwen38LinearQuantKind::Fp8E4M3) {
      pp.dst->w_u8 = wbase + pp.main_off;
    } else {
      pp.dst->w_u8 = wbase + pp.main_off;
      pp.dst->w_scales = wbase + pp.scale_off;
    }
  }
  if (c.tie_word_embeddings) {
    impl_->lm_head.out_features = c.vocab_size;
    impl_->lm_head.in_features = c.hidden_size;
    impl_->lm_head.quant = Qwen38LinearQuantKind::Bf16;
    impl_->lm_head.w_bf16 = impl_->embed_tokens;
  }

  for (int li = 0; li < c.num_hidden_layers; ++li) {
    auto& l = impl_->layers[static_cast<std::size_t>(li)];
    const auto& lo = layer_offs[static_cast<std::size_t>(li)];
    l.input_layernorm = reinterpret_cast<const __nv_bfloat16*>(wbase + lo.in_norm);
    l.post_attention_layernorm = reinterpret_cast<const __nv_bfloat16*>(wbase + lo.post_norm);
    if (l.kind == Qwen38LayerKind::LinearAttention) {
      l.a_log = fbase + lo.a_log;
      l.dt_bias = fbase + lo.dt_bias;
      l.conv1d_weight = fbase + lo.conv1d;
      l.linear_norm_weight = fbase + lo.lin_norm;
    } else {
      l.q_norm = reinterpret_cast<const __nv_bfloat16*>(wbase + lo.q_norm);
      l.k_norm = reinterpret_cast<const __nv_bfloat16*>(wbase + lo.k_norm);
    }
  }

  // Allocate reusable execution scratch + default session.
  const int P = options.prefill_chunk;
  const int H = c.hidden_size;
  const int I = c.intermediate_size;
  const int V = c.vocab_size;
  const int cd = c.linear_conv_dim();
  const int kd = c.linear_key_dim();
  const int vd = c.linear_value_dim();
  const int nhv = c.linear_num_value_heads;
  const int qg_dim = c.full_q_proj_out_dim();
  const int kv_dim = c.full_kv_proj_out_dim();
  const int attn_dim = c.num_attention_heads * c.head_dim;

  const std::size_t max_k_elems =
      static_cast<std::size_t>(P) * static_cast<std::size_t>(std::max({H, I, vd, attn_dim}));

  impl_->act_quant_scratch.allocate(max_k_elems);
  impl_->token_ids_dev.allocate(static_cast<std::size_t>(P));
  impl_->gather_rows_dev.allocate(static_cast<std::size_t>(Impl::kLogitBatchMax));
  impl_->hidden.allocate(static_cast<std::size_t>(P * H));
  impl_->normed.allocate(static_cast<std::size_t>(P * H));
  impl_->residual.allocate(static_cast<std::size_t>(P * H));
  impl_->qkv.allocate(static_cast<std::size_t>(P * cd));
  impl_->conv_out.allocate(static_cast<std::size_t>(P * cd));
  impl_->z_buf.allocate(static_cast<std::size_t>(P * vd));
  impl_->a_buf.allocate(static_cast<std::size_t>(P * nhv));
  impl_->b_buf.allocate(static_cast<std::size_t>(P * nhv));
  impl_->core_out.allocate(static_cast<std::size_t>(P * vd));
  impl_->gdn_scratch.allocate(static_cast<std::size_t>(P) * static_cast<std::size_t>(kd) * 2ull);

  impl_->q_gate.allocate(static_cast<std::size_t>(P * qg_dim));
  impl_->k_raw.allocate(static_cast<std::size_t>(P * kv_dim));
  impl_->v_raw.allocate(static_cast<std::size_t>(P * kv_dim));
  impl_->q_tmp.allocate(static_cast<std::size_t>(P * attn_dim));
  impl_->gate_tmp.allocate(static_cast<std::size_t>(P * attn_dim));
  impl_->attn_out.allocate(static_cast<std::size_t>(P * attn_dim));
  impl_->attn_split_scratch.allocate(
      qwen38_cuda_full_attn_split_scratch_floats(c.num_attention_heads, options.max_ctx, c.head_dim));
  impl_->mlp_gate.allocate(static_cast<std::size_t>(P * I));
  impl_->mlp_up.allocate(static_cast<std::size_t>(P * I));
  impl_->cap_hidden.allocate(static_cast<std::size_t>(Impl::kLogitBatchMax * H));
  impl_->cap_normed.allocate(static_cast<std::size_t>(Impl::kLogitBatchMax * H));
  impl_->logits_f32.allocate(static_cast<std::size_t>(Impl::kLogitBatchMax) * static_cast<std::size_t>(V));
  impl_->host_logits_stage.resize(static_cast<std::size_t>(Impl::kLogitBatchMax) * static_cast<std::size_t>(V));
  impl_->decode_argmax_ids_dev.allocate(static_cast<std::size_t>(std::max(options.max_batch, Impl::kLogitBatchMax)));
  impl_->host_argmax_stage.resize(static_cast<std::size_t>(std::max(options.max_batch, Impl::kLogitBatchMax)));
  impl_->decode_single_tok.resize(1);

  // Pre-allocate FP8 activation scratch when cublasLt FP8 decode/prefill is enabled so pointers stay immutable
  // across CUDA graph captures.
  if (impl_->cublas_fp8_supported && options.use_tc_prefill && options.use_fp8_prefill && options.use_calibrated_fp8 &&
      !impl_->use_tc_sm120) {
    impl_->tc_x_e4m3.allocate(max_k_elems);
    impl_->tc_inv_f32.allocate(static_cast<std::size_t>(P));
  }

  if (impl_->use_cublas_nvfp4) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    const auto t_sw0 = std::chrono::steady_clock::now();
    const int max_k_nvfp4 = std::max({H, I, vd, attn_dim});
    impl_->tc_x_nvfp4.allocate(static_cast<std::size_t>(P) * static_cast<std::size_t>(max_k_nvfp4 >> 1));
    impl_->tc_x_nvfp4_sf.allocate(qwen38_nvfp4_swizzled_sf_bytes(P, max_k_nvfp4));

    std::size_t max_s_bytes = 0;
    for (const auto& pp : planned_projs) {
      if (pp.dst->quant == Qwen38LinearQuantKind::Nvfp4 && pp.dst->input_scale > 0.0f &&
          (pp.dst->out_features & 127) == 0 && pp.dst->in_features >= 128 && (pp.dst->in_features & 63) == 0) {
        const std::size_t sb =
            static_cast<std::size_t>(pp.dst->out_features) * static_cast<std::size_t>(pp.dst->in_features >> 4);
        max_s_bytes = std::max(max_s_bytes, sb);
      }
    }
    int swizzled_nvfp4 = 0;
    if (max_s_bytes > 0) {
      impl_->ensure_cublas_lt();
      DevBuf<std::uint8_t> tmp_s(max_s_bytes);
      const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
      const std::int32_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
      const std::uint8_t* x_sf_ptr = impl_->tc_x_nvfp4_sf.ptr;
      for (const auto& pp : planned_projs) {
        if (pp.dst->quant != Qwen38LinearQuantKind::Nvfp4 || !(pp.dst->input_scale > 0.0f) ||
            (pp.dst->out_features & 127) != 0 || pp.dst->in_features < 128 || (pp.dst->in_features & 63) != 0) {
          continue;
        }
        std::uint8_t* s_mut = impl_->weights_arena.ptr + pp.scale_off;
        const int sc_cols = pp.dst->in_features >> 4;
        const std::size_t sb = static_cast<std::size_t>(pp.dst->out_features) * static_cast<std::size_t>(sc_cols);
        qwen38_cuda_swizzle_nvfp4_scales_128x4(s_mut, tmp_s.ptr, pp.dst->out_features, sc_cols, impl_->ctx.stream);
        CUDA_CHECK(cudaMemcpyAsync(s_mut, tmp_s.ptr, sb, cudaMemcpyDeviceToDevice, impl_->ctx.stream));

        cublasLtMatmulDesc_t desc = nullptr;
        const std::uint8_t* w_sf_ptr = pp.dst->w_scales;
        const bool desc_ok =
            cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode)) ==
                CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode)) ==
                CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_sf_ptr, sizeof(w_sf_ptr)) ==
                CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_sf_ptr, sizeof(x_sf_ptr)) ==
                CUBLAS_STATUS_SUCCESS;
        if (!desc_ok) {
          if (desc) cublasLtMatmulDescDestroy(desc);
          throw std::runtime_error("Qwen38DenseBackend: failed to create Blackwell cublasLt NVFP4 descriptor");
        }
        pp.dst->nvfp4_desc = desc;
        pp.dst->nvfp4_cublas_tc = true;
        ++swizzled_nvfp4;
      }
      impl_->ctx.synchronize();
      tmp_s.free();
    }
    if (swizzled_nvfp4 == 0) {
      impl_->use_cublas_nvfp4 = false;
      impl_->tc_x_nvfp4.free();
      impl_->tc_x_nvfp4_sf.free();
      profile_.state_identity.numeric_abi = impl_->make_numeric_abi(tc_prefill_active, options.use_fast_attn);
    } else if (log_shard_progress) {
      const double sw_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sw0).count();
      log.info("qwen38-dense: enabled native Blackwell cublasLt NVFP4 on {} projections (0 B extra weight VRAM, {:.1f} ms)",
               swizzled_nvfp4, sw_ms);
    }
#else
    impl_->use_cublas_nvfp4 = false;
#endif
  }

  if (impl_->use_tc_sm120) {
    const auto t_repack0 = std::chrono::steady_clock::now();
    if (log_shard_progress) {
      log.info("qwen38-dense: repacking projections for sm_120a Tensor Cores...");
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    std::size_t max_w_bytes = 0;
    std::size_t max_s_bytes = 0;
    for (const auto& pp : planned_projs) {
      if (pp.dst->quant == Qwen38LinearQuantKind::Fp8E4M3) {
        const std::size_t wb =
            static_cast<std::size_t>(pp.dst->out_features) * static_cast<std::size_t>(pp.dst->in_features);
        max_w_bytes = std::max(max_w_bytes, wb);
      } else if (pp.dst->quant == Qwen38LinearQuantKind::Nvfp4) {
        const std::size_t wb =
            static_cast<std::size_t>(pp.dst->out_features) * static_cast<std::size_t>(pp.dst->in_features / 2);
        const std::size_t sb =
            static_cast<std::size_t>(pp.dst->out_features) * static_cast<std::size_t>(pp.dst->in_features / 16);
        max_w_bytes = std::max(max_w_bytes, wb);
        max_s_bytes = std::max(max_s_bytes, sb);
      }
    }
    DevBuf<std::uint8_t> tmp_w(max_w_bytes);
    DevBuf<std::uint8_t> tmp_s(max_s_bytes);
    std::size_t vram_free_repack = 0, vram_tot_repack = 0;
    CUDA_CHECK(cudaMemGetInfo(&vram_free_repack, &vram_tot_repack));
    load_stats_.tc_sm120_repack_peak_vram_bytes =
        vram_free_before > vram_free_repack ? (vram_free_before - vram_free_repack) : 0ull;

    int repacked_nvfp4 = 0;
    int repacked_fp8 = 0;
    for (const auto& pp : planned_projs) {
      if (pp.dst->quant != Qwen38LinearQuantKind::Fp8E4M3 && pp.dst->quant != Qwen38LinearQuantKind::Nvfp4) continue;
      const bool is_fp4 = (pp.dst->quant == Qwen38LinearQuantKind::Nvfp4);
      if (!is_fp4 && !(pp.dst->input_scale > 0.0f)) {
        throw std::runtime_error("Target sm_120a calibrated FP8 requires positive input_scale");
      }
      Qwen38Sm120TcPlan plan{};
      if (!qwen38_tc_sm120_resolve_plan(is_fp4, /*has_column_gains=*/false, pp.dst->out_features, pp.dst->in_features,
                                        &plan)) {
        throw std::runtime_error("Target sm_120a TC plan resolution failed for shape " +
                                 std::to_string(pp.dst->out_features) + "x" + std::to_string(pp.dst->in_features));
      }
      std::uint8_t* w_mut = impl_->weights_arena.ptr + pp.main_off;
      std::uint8_t* s_mut = is_fp4 ? (impl_->weights_arena.ptr + pp.scale_off) : nullptr;
      const std::size_t wb = static_cast<std::size_t>(pp.dst->out_features) *
                             static_cast<std::size_t>(is_fp4 ? (pp.dst->in_features / 2) : pp.dst->in_features);
      qwen38_tc_sm120_repack_weights(w_mut, s_mut, tmp_w.ptr, is_fp4 ? tmp_s.ptr : nullptr, pp.dst->out_features,
                                     pp.dst->in_features, plan.kind, impl_->ctx.stream);
      CUDA_CHECK(cudaMemcpyAsync(w_mut, tmp_w.ptr, wb, cudaMemcpyDeviceToDevice, impl_->ctx.stream));
      if (is_fp4) {
        const std::size_t sb =
            static_cast<std::size_t>(pp.dst->out_features) * static_cast<std::size_t>(pp.dst->in_features / 16);
        CUDA_CHECK(cudaMemcpyAsync(s_mut, tmp_s.ptr, sb, cudaMemcpyDeviceToDevice, impl_->ctx.stream));
        ++repacked_nvfp4;
      } else {
        ++repacked_fp8;
      }
      pp.dst->tc_sm120 = true;
      pp.dst->tc_sm120_plan = plan;
    }
    impl_->ctx.synchronize();
    tmp_w.free();
    tmp_s.free();

    impl_->tc_x_e4m3.allocate(max_k_elems);
    impl_->tc_x_f16.allocate(max_k_elems);
    impl_->tc_inv_f32.allocate(static_cast<std::size_t>(P));
    std::size_t max_partial = 0;
    for (const auto& pp : planned_projs) {
      if (!pp.dst->tc_sm120) continue;
      const int max_m_proj = (pp.dst == &impl_->lm_head) ? Impl::kLogitBatchMax : P;
      max_partial = std::max(max_partial, qwen38_tc_sm120_required_partial_floats(max_m_proj, pp.dst->out_features,
                                                                                   pp.dst->tc_sm120_plan));
    }
    if (max_partial > 0) impl_->tc_partial_f32.allocate(max_partial);

    load_stats_.tc_sm120_enabled = true;
    load_stats_.tc_sm120_repacked_nvfp4 = repacked_nvfp4;
    load_stats_.tc_sm120_repacked_fp8 = repacked_fp8;
    if (log_shard_progress) {
      const double repack_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_repack0).count();
      log.info("qwen38-dense: repacked {} NVFP4 + {} FP8 projections for sm_120a in {:.1f}s", repacked_nvfp4,
               repacked_fp8, repack_s);
    }
  }

  impl_->scratch_bytes =
      (impl_->act_quant_scratch.count + impl_->hidden.count + impl_->normed.count + impl_->residual.count +
       impl_->qkv.count + impl_->conv_out.count + impl_->z_buf.count + impl_->a_buf.count + impl_->b_buf.count +
       impl_->core_out.count + impl_->q_gate.count + impl_->k_raw.count + impl_->v_raw.count + impl_->q_tmp.count +
       impl_->gate_tmp.count + impl_->attn_out.count + impl_->attn_split_scratch.count + impl_->mlp_gate.count +
       impl_->mlp_up.count + impl_->cap_hidden.count + impl_->cap_normed.count + impl_->gdn_scratch.count +
       impl_->logits_f32.count + impl_->tc_inv_f32.count + impl_->tc_partial_f32.count) *
          sizeof(float) +
      impl_->tc_x_f16.count * sizeof(__half) + impl_->tc_x_e4m3.count + impl_->tc_x_nvfp4.count +
      impl_->tc_x_nvfp4_sf.count +
      (impl_->token_ids_dev.count + impl_->gather_rows_dev.count + impl_->decode_argmax_ids_dev.count) *
          sizeof(std::int32_t);
  impl_->tc_x_e4m3_init_count = impl_->tc_x_e4m3.count;
  impl_->tc_inv_f32_init_count = impl_->tc_inv_f32.count;
  impl_->tc_x_nvfp4_init_count = impl_->tc_x_nvfp4.count;
  impl_->tc_x_nvfp4_sf_init_count = impl_->tc_x_nvfp4_sf.count;
  impl_->decode_argmax_init_count = impl_->decode_argmax_ids_dev.count;

  if (!options.qsa_sidecar.empty()) {
    impl_->init_qsa_sidecar(options);
  }

  // VRAM-aware auto-sized hot Dense window: when Thermal KV was auto-enabled for extreme max_ctx
  // (e.g. 589K / 5M) on a high-VRAM GPU, expand the zero-compaction live KV window up to 128K/slot
  // while keeping overflow turns (> dense_vram_max_tokens) on fast O(N) Thermal Q4_0 streaming.
  if (impl_->opts.thermal_enabled && impl_->opts.auto_size_dense_window && impl_->opts.dense_vram_max_tokens <= 0 &&
      c.num_full_layers > 0 && kv_dim > 0) {
    std::size_t vram_free_pre_kv = 0, vram_tot_pre_kv = 0;
    CUDA_CHECK(cudaMemGetInfo(&vram_free_pre_kv, &vram_tot_pre_kv));
    const std::size_t conv_elems_s =
        static_cast<std::size_t>(cd) * static_cast<std::size_t>(c.linear_conv_kernel_dim);
    const std::size_t rec_elems_s = static_cast<std::size_t>(c.linear_num_value_heads) *
                                    static_cast<std::size_t>(c.linear_key_head_dim) *
                                    static_cast<std::size_t>(c.linear_value_head_dim);
    const std::size_t gdn_total_bytes = static_cast<std::size_t>(options.max_batch) *
                                        static_cast<std::size_t>(c.num_linear_layers) *
                                        (conv_elems_s + rec_elems_s) * sizeof(float);
    std::size_t park_reserve = 0;
    if (options.park_mb > 0) {
      park_reserve = static_cast<std::size_t>(options.park_mb) << 20;
    } else if (options.park_mb == -1) {
      park_reserve = std::min<std::size_t>(49152ull << 20, vram_free_pre_kv / 2u);
    }
    const std::size_t safety_headroom =
        std::clamp<std::size_t>(vram_tot_pre_kv / 16u, 2048ull << 20, 4608ull << 20);
    const std::size_t reserved = gdn_total_bytes + park_reserve + safety_headroom;
    if (vram_free_pre_kv > reserved) {
      const std::size_t avail_kv_bytes = vram_free_pre_kv - reserved;
      const std::size_t kv_elem_b = options.kv_fp8 ? 1u : sizeof(__nv_bfloat16);
      const std::size_t bytes_per_tok_all_slots = static_cast<std::size_t>(options.max_batch) *
                                                  static_cast<std::size_t>(c.num_full_layers) * 2u *
                                                  static_cast<std::size_t>(kv_dim) * kv_elem_b;
      const int phys_toks = static_cast<int>(
          std::min<std::size_t>(static_cast<std::size_t>(eff_logical_max_ctx),
                                avail_kv_bytes / std::max<std::size_t>(1u, bytes_per_tok_all_slots)));
      const int headroom = std::max(8192, options.prefill_chunk + 512);
      if (phys_toks > headroom + impl_->opts.thermal_vram_max_tokens) {
        int auto_dense = std::min(131072, std::min(eff_logical_max_ctx, phys_toks - headroom));
        auto_dense = (auto_dense / 4096) * 4096;
        if (auto_dense > impl_->opts.thermal_vram_max_tokens) {
          impl_->opts.dense_vram_max_tokens = auto_dense;
          impl_->opts.max_ctx = std::min(eff_logical_max_ctx, auto_dense + headroom);
          const std::size_t new_split_floats =
              qwen38_cuda_full_attn_split_scratch_floats(c.num_attention_heads, impl_->opts.max_ctx, c.head_dim);
          if (new_split_floats > impl_->attn_split_scratch.count) {
            const std::size_t old_floats = impl_->attn_split_scratch.count;
            impl_->attn_split_scratch.allocate(new_split_floats);
            impl_->scratch_bytes += static_cast<std::uint64_t>(new_split_floats - old_floats) * sizeof(float);
          }
          if (log_shard_progress) {
            log.info(
                "qwen38-dense: auto-sized hot dense window to {} tokens/slot (phys_max_ctx={}, thermal_stream={}/{}, "
                "kv={}, park_gdn_i8={})",
                impl_->opts.dense_vram_max_tokens, impl_->opts.max_ctx, impl_->opts.thermal_vram_max_tokens,
                impl_->opts.thermal_vram_target_tokens, options.kv_fp8 ? "fp8_e4m3" : "bf16",
                impl_->opts.use_park_gdn_int8 ? "on" : "off");
          }
        }
      }
    }
  }

  impl_->default_session.reset(new Qwen38DenseSession(*this));
  impl_->max_state_bytes = impl_->default_session->state_bytes();
  impl_->extra_slot_sessions.reserve(static_cast<std::size_t>(std::max(0, options.max_batch - 1)));
  for (int s = 1; s < options.max_batch; ++s) {
    impl_->extra_slot_sessions.emplace_back(new Qwen38DenseSession(*this));
    impl_->max_state_bytes += impl_->extra_slot_sessions.back()->state_bytes();
  }
  impl_->batch_slots.resize(static_cast<std::size_t>(options.max_batch));

  if (!options.platos_key.empty()) {
    impl_->platos_key_gpu =
        ingine::PlatosKeyGpu::load(options.platos_key, options.platos_key_metadata, c.hidden_size, impl_->ctx.stream);
    impl_->platos_key_gpu->key()->validate_binding(model_id(), model_family(), c.hidden_size, c.num_hidden_layers);
  }

  std::size_t vram_free_after = 0;
  CUDA_CHECK(cudaMemGetInfo(&vram_free_after, &vram_total));

  // Initialize Phase 2 2-tier (VRAM + Pinned Host RAM) GDN+KV conversation parking cache (#1657/#1714/#1855).
  {
    std::size_t park_vram_bytes = 0;
    if (options.park_mb > 0) {
      park_vram_bytes = static_cast<std::size_t>(options.park_mb) << 20;
    } else if (options.park_mb == -1) {
      constexpr std::size_t kAutoHeadroom = 4096ull << 20;
      if (vram_free_after > kAutoHeadroom) {
        const std::size_t avail = vram_free_after - kAutoHeadroom;
        // Phase 3: In Thermal mode on large-VRAM GPUs (e.g. 96 GiB Blackwell with ~67 GiB free), scale unified
        // Tier-0 VRAM pool up to 48 GiB to hold >2M cold Q4 tokens + active multi-session checkpoints on GPU.
        const std::size_t auto_cap =
            (options.thermal_enabled && avail >= (24576ull << 20))
                ? (49152ull << 20)
                : ((avail >= (24576ull << 20)) ? (12288ull << 20) : (3072ull << 20));
        park_vram_bytes = std::min(auto_cap, avail);
      }
    }
    const std::size_t park_host_bytes =
        (options.park_host_mb > 0) ? (static_cast<std::size_t>(options.park_host_mb) << 20) : 0ull;
    impl_->pinned_host_pool.budget_bytes = park_host_bytes;
    int mem_pools_supported = 0;
    if (park_vram_bytes > 0 &&
        cudaDeviceGetAttribute(&mem_pools_supported, cudaDevAttrMemoryPoolsSupported, options.device_id) ==
            cudaSuccess &&
        mem_pools_supported != 0) {
      cudaMemPoolProps pool_props{};
      pool_props.allocType = cudaMemAllocationTypePinned;
      pool_props.handleTypes = cudaMemHandleTypeNone;
      pool_props.location.type = cudaMemLocationTypeDevice;
      pool_props.location.id = options.device_id;
      cudaMemPool_t own_pool = nullptr;
      if (cudaMemPoolCreate(&own_pool, &pool_props) == cudaSuccess && own_pool != nullptr) {
        std::uint64_t rel_thresh = static_cast<std::uint64_t>(park_vram_bytes);
        (void)cudaMemPoolSetAttribute(own_pool, cudaMemPoolAttrReleaseThreshold, &rel_thresh);
        impl_->park_vram_pool = own_pool;
        impl_->use_async_vram_park = true;
      }
    }
    auto* impl_raw = impl_.get();
    Qwen38ParkedAllocator alloc;
    alloc.alloc_vram = [impl_raw](std::size_t bytes) -> void* {
      impl_raw->ctx.bind_to_current_thread();
      void* p = nullptr;
      cudaError_t err = (impl_raw->use_async_vram_park && impl_raw->park_vram_pool != nullptr)
                            ? cudaMallocFromPoolAsync(&p, bytes, impl_raw->park_vram_pool, impl_raw->ctx.stream)
                            : cudaMalloc(&p, bytes);
      if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
      }
      return p;
    };
    alloc.free_vram = [impl_raw](void* p) {
      if (!p) return;
      const cudaError_t dev_err = cudaSetDevice(impl_raw->ctx.device);
      if (dev_err != cudaSuccess) {
        (void)cudaGetLastError();
        throw std::runtime_error(std::string("parked free_vram cudaSetDevice failed: ") + cudaGetErrorString(dev_err));
      }
      cudaError_t free_err = cudaSuccess;
      if (impl_raw->use_async_vram_park && impl_raw->park_vram_pool != nullptr) {
        free_err = cudaFreeAsync(p, impl_raw->ctx.stream);
      } else {
        const cudaError_t sync_err = cudaStreamSynchronize(impl_raw->ctx.stream);
        if (sync_err != cudaSuccess) {
          (void)cudaGetLastError();
          throw std::runtime_error(std::string("parked free_vram sync failed: ") + cudaGetErrorString(sync_err));
        }
        impl_raw->release_retained_host_bufs_after_sync();
        free_err = cudaFree(p);
      }
      if (free_err != cudaSuccess) {
        (void)cudaGetLastError();
        throw std::runtime_error(std::string("parked free_vram failed: ") + cudaGetErrorString(free_err));
      }
    };
    alloc.alloc_host = [impl_raw](std::size_t bytes) -> void* {
      return impl_raw->pinned_host_pool.alloc(bytes, /*allow_staging=*/false);
    };
    alloc.alloc_host_staging = [impl_raw](std::size_t bytes) -> void* {
      return impl_raw->pinned_host_pool.alloc(bytes, /*allow_staging=*/true);
    };
    alloc.free_host = [impl_raw](void* p) {
      if (impl_raw->pinned_host_pool.free(p, impl_raw->ctx.stream)) {
        impl_raw->release_retained_host_bufs_after_sync();
      }
    };
    alloc.copy_vram_to_host = [impl_raw](void* dst_host, const void* src_vram, std::size_t bytes) -> bool {
      impl_raw->ctx.bind_to_current_thread();
      if (cudaMemcpyAsync(dst_host, src_vram, bytes, cudaMemcpyDeviceToHost, impl_raw->ctx.stream) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      if (!impl_raw->try_sync_compute_stream_noexcept()) {
        impl_raw->pinned_host_pool.mark_unsynced(dst_host);
        return false;
      }
      return true;
    };
    alloc.drain_stream = [impl_raw]() noexcept -> bool {
      if (cudaSetDevice(impl_raw->ctx.device) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      return impl_raw->try_sync_compute_stream_noexcept();
    };
    const std::uint64_t live_avail = ingine::model::detect_available_host_ram_bytes();
    std::uint64_t safe_live_cap = options.thermal_host_ram_cap_bytes;
    if (live_avail > 0) {
      if (live_avail > (6ull << 30)) {
        safe_live_cap = std::min<std::uint64_t>((live_avail * 75ull) / 100ull, live_avail - (3ull << 30));
      } else {
        safe_live_cap = std::max<std::uint64_t>(256ull << 20, (live_avail * 70ull) / 100ull);
      }
    }
    impl_->thermal_ram_budget_bytes = std::min(options.thermal_host_ram_cap_bytes, safe_live_cap);
    if (impl_->thermal_ram_budget_bytes >= (1024ull << 20)) {
      impl_->live_ram_pressure_floor_bytes =
          std::min<std::uint64_t>(2048ull << 20, impl_->thermal_ram_budget_bytes / 4ull);
    } else {
      impl_->live_ram_pressure_floor_bytes = 0;
    }

    impl_->cold_vram_pool = std::make_shared<Impl::ColdVramPool>(options.device_id);
    impl_->cold_vram_pool->vram_budget_bytes.store(park_vram_bytes, std::memory_order_relaxed);
    impl_->parked_cache = std::make_unique<Qwen38ParkedCache>(park_vram_bytes, park_host_bytes, std::move(alloc));
    impl_->parked_cache->set_thermal_store_budget(impl_->thermal_ram_budget_bytes);

    auto pool = impl_->cold_vram_pool;
    pool->compute_stream.store(impl_->ctx.stream, std::memory_order_release);
    pool->park_pool.store(impl_->park_vram_pool, std::memory_order_release);
    Qwen38ParkedCache* cache_raw = impl_->parked_cache.get();
    pool->parked_vram_used_fn = [cache_raw]() noexcept -> std::size_t { return cache_raw->vram_used_bytes(); };
    pool->parked_vram_blocked_fn = [cache_raw]() noexcept -> bool { return cache_raw->vram_admission_blocked(); };
    impl_->parked_cache->set_external_vram_used_fn(
        [pool]() noexcept -> std::uint64_t { return pool->live_vram_bytes.load(std::memory_order_relaxed); });
    impl_->parked_cache->set_external_thermal_host_used_fn(
        [pool]() noexcept -> std::uint64_t { return pool->live_host_bytes.load(std::memory_order_relaxed); });

    auto tier = std::make_shared<ingine::thermal_multi::ColdPayloadTier>();
    tier->alloc_payload = [pool](std::size_t bytes) -> void* {
      pool->retry_failed_frees();
      const std::size_t budget = pool->vram_budget_bytes.load(std::memory_order_relaxed);
      if (budget == 0 || bytes == 0 || bytes > budget || pool->transfer_stream == nullptr) {
        pool->total_host_fallbacks.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
      }
      if (pool->parked_vram_blocked_fn && pool->parked_vram_blocked_fn()) {
        pool->total_host_fallbacks.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
      }
      const std::uint64_t budget_u64 = static_cast<std::uint64_t>(budget);
      const std::uint64_t parked_used =
          pool->parked_vram_used_fn ? static_cast<std::uint64_t>(pool->parked_vram_used_fn()) : 0ull;
      if (parked_used > budget_u64) {
        pool->total_host_fallbacks.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
      }
      const std::uint64_t rem_after_parked = budget_u64 - parked_used;
      std::uint64_t cur = pool->live_vram_bytes.load(std::memory_order_relaxed);
      while (true) {
        if (cur > rem_after_parked || static_cast<std::uint64_t>(bytes) > (rem_after_parked - cur)) {
          pool->total_host_fallbacks.fetch_add(1, std::memory_order_relaxed);
          return nullptr;
        }
        if (pool->live_vram_bytes.compare_exchange_weak(cur, cur + bytes, std::memory_order_relaxed)) {
          break;
        }
      }
      // Pre-allocate 1 retry-list node per live allocation so a failed free_payload never loses ownership.
      bool added_spare = false;
      try {
        std::lock_guard<std::mutex> lk(pool->free_retry_mu);
        pool->spare_free_nodes.emplace_back(nullptr, 0u);
        added_spare = true;
      } catch (...) {
        pool->debit_vram_bytes(bytes);
        pool->total_host_fallbacks.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
      }
      auto rollback_alloc = [&]() noexcept {
        if (added_spare) {
          std::lock_guard<std::mutex> lk(pool->free_retry_mu);
          if (!pool->spare_free_nodes.empty()) pool->spare_free_nodes.pop_back();
        }
        pool->debit_vram_bytes(bytes);
        pool->total_host_fallbacks.fetch_add(1, std::memory_order_relaxed);
      };
      if (cudaSetDevice(pool->device_id) != cudaSuccess) {
        (void)cudaGetLastError();
        rollback_alloc();
        return nullptr;
      }
      void* p = nullptr;
      if (cudaMalloc(&p, bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        if (cudaStream_t cst = pool->compute_stream.load(std::memory_order_acquire); cst != nullptr) {
          (void)cudaStreamSynchronize(cst);
        }
        if (cudaMemPool_t ppool = pool->park_pool.load(std::memory_order_acquire); ppool != nullptr) {
          (void)cudaMemPoolTrimTo(ppool, 0);
        }
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
          (void)cudaGetLastError();
          rollback_alloc();
          return nullptr;
        }
      }
      return p;
    };
    tier->free_payload = [pool](void* ptr, std::size_t bytes) noexcept {
      if (!ptr) return;
      if (cudaSetDevice(pool->device_id) != cudaSuccess) {
        (void)cudaGetLastError();
        pool->retain_failed_free_noexcept(ptr, bytes);
        return;
      }
      if (cudaStream_t cst = pool->compute_stream.load(std::memory_order_acquire); cst != nullptr) {
        if (cudaStreamSynchronize(cst) != cudaSuccess) {
          (void)cudaGetLastError();
          pool->retain_failed_free_noexcept(ptr, bytes);
          return;
        }
      }
      if (cudaFree(ptr) != cudaSuccess) {
        (void)cudaGetLastError();
        pool->retain_failed_free_noexcept(ptr, bytes);
        return;
      }
      pool->debit_vram_bytes(bytes);
      {
        std::lock_guard<std::mutex> lk(pool->free_retry_mu);
        if (!pool->spare_free_nodes.empty()) pool->spare_free_nodes.pop_back();
      }
      pool->retry_failed_frees();
    };
    tier->upload_payload = [pool](void* dst_ext, const void* src_host, std::size_t bytes) -> bool {
      if (!dst_ext || !src_host || pool->transfer_stream == nullptr || !pool->retained_transfer_bufs) return false;
      std::lock_guard<std::mutex> lk(pool->transfer_mu);
      if (cudaSetDevice(pool->device_id) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      std::shared_ptr<std::vector<std::uint8_t>> stage;
      try {
        auto& ret = *pool->retained_transfer_bufs;
        if (ret.size() == ret.capacity()) ret.reserve(std::max<std::size_t>(ret.size() + 1u, ret.capacity() * 2u));
        stage = std::make_shared<std::vector<std::uint8_t>>(bytes);
      } catch (...) {
        return false;
      }
      std::memcpy(stage->data(), src_host, bytes);
      pool->retained_transfer_bufs->push_back(stage);  // noexcept: pre-reserved
      if (cudaMemcpyAsync(dst_ext, stage->data(), bytes, cudaMemcpyHostToDevice, pool->transfer_stream) !=
          cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      if (cudaStreamSynchronize(pool->transfer_stream) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      pool->retained_transfer_bufs->clear();
      pool->total_uploads.fetch_add(1, std::memory_order_relaxed);
      return true;
    };
    tier->download_payload = [pool](void* dst_host, const void* src_ext, std::size_t bytes) -> bool {
      if (!dst_host || !src_ext || pool->transfer_stream == nullptr || !pool->retained_transfer_bufs) return false;
      std::lock_guard<std::mutex> lk(pool->transfer_mu);
      if (cudaSetDevice(pool->device_id) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      std::shared_ptr<std::vector<std::uint8_t>> stage;
      try {
        auto& ret = *pool->retained_transfer_bufs;
        if (ret.size() == ret.capacity()) ret.reserve(std::max<std::size_t>(ret.size() + 1u, ret.capacity() * 2u));
        stage = std::make_shared<std::vector<std::uint8_t>>(bytes);
      } catch (...) {
        return false;
      }
      pool->retained_transfer_bufs->push_back(stage);  // noexcept: pre-reserved
      if (cudaMemcpyAsync(stage->data(), src_ext, bytes, cudaMemcpyDeviceToHost, pool->transfer_stream) !=
          cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      if (cudaStreamSynchronize(pool->transfer_stream) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      pool->retained_transfer_bufs->clear();
      std::memcpy(dst_host, stage->data(), bytes);
      pool->total_downloads.fetch_add(1, std::memory_order_relaxed);
      return true;
    };
    tier->on_page_host_alloc = [pool](std::uint64_t hb) noexcept {
      pool->live_host_bytes.fetch_add(hb, std::memory_order_relaxed);
    };
    tier->on_page_host_free = [pool](std::uint64_t hb) noexcept {
      std::uint64_t cur = pool->live_host_bytes.load(std::memory_order_relaxed);
      while (!pool->live_host_bytes.compare_exchange_weak(cur, (cur >= hb) ? (cur - hb) : 0ull,
                                                          std::memory_order_relaxed)) {}
    };
    impl_->cold_payload_tier = std::move(tier);

    load_stats_.park_vram_budget_bytes = park_vram_bytes;
    load_stats_.park_host_budget_bytes = park_host_bytes;
  }

  struct rusage ru {};
  if (::getrusage(RUSAGE_SELF, &ru) == 0 && ru.ru_maxrss > 0) {
    load_stats_.host_rss_bytes = static_cast<std::uint64_t>(ru.ru_maxrss) * 1024ull;
  }
  load_stats_.cold_safetensors_load_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ld0).count();
  load_stats_.weights_device_bytes = dev_arena_bytes + f32_total_elems * sizeof(float) + stream_3bpw_resident_bytes;
  load_stats_.state_device_bytes = impl_->max_state_bytes;
  load_stats_.scratch_device_bytes = impl_->scratch_bytes;
  const std::uint64_t post_load_used = vram_free_before > vram_free_after ? (vram_free_before - vram_free_after) : 0ull;
  load_stats_.peak_vram_bytes =
      std::max({post_load_used, load_stats_.tc_sm120_repack_peak_vram_bytes, stream_peak_vram_bytes});
  const double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_total0).count();
  log.info("qwen38-dense: ready in {:.1f}s (backend={}, arch={}, weights={:.2f} GiB, vram_used={:.2f} GiB, max_ctx={}, kv_mode={})",
           total_s, impl_->backend_name, impl_->device_arch,
           double(load_stats_.weights_device_bytes) / double(1ull << 30),
           double(load_stats_.peak_vram_bytes) / double(1ull << 30), eff_logical_max_ctx, kv_mode_str);
  if (options.phase1_kvarn_kv.enabled) {
    (void)configure_phase1_kvarn_kv(options.phase1_kvarn_kv);
  }
}

Qwen38DenseBackend::~Qwen38DenseBackend() = default;

const Qwen38Manifest& Qwen38DenseBackend::manifest() const noexcept { return impl_->manifest; }

std::string Qwen38DenseBackend::model_id() const { return profile_.model_id; }

std::string Qwen38DenseBackend::backend_name() const { return impl_->backend_name; }

std::string Qwen38DenseBackend::device_arch() const { return impl_->device_arch; }

int Qwen38DenseBackend::max_model_len() const { return profile_.max_ctx; }

bool Qwen38DenseBackend::elastic_kv_enabled() const { return impl_->opts.thermal_enabled; }

ingine::model::NgramDraftPolicy Qwen38DenseBackend::ngram_draft_policy() const {
  return impl_->opts.ngram_draft.policy;
}

int Qwen38DenseBackend::dense_max_model_len() const {
  if (!impl_->opts.thermal_enabled) return impl_->opts.max_ctx;
  const int dense_lim = (impl_->opts.dense_vram_max_tokens > 0) ? impl_->opts.dense_vram_max_tokens
                                                                : impl_->opts.thermal_vram_max_tokens;
  return std::min(impl_->opts.max_ctx, dense_lim);
}

ingine::model::ElasticKvAdmission Qwen38DenseBackend::check_kv_admission(int prompt_tokens, int max_new_tokens) const {
  ingine::model::ElasticKvAdmission out;
  const int eff_max = max_model_len();
  const int dense_ctx = dense_max_model_len();
  const int safe_new = std::max(0, max_new_tokens);

  if (prompt_tokens <= 0) {
    out.decision = ingine::model::ElasticKvDecision::AllowQuiet;
    out.kv_mode = "dense";
    out.admitted_max_new_tokens = std::min(safe_new, eff_max);
    return out;
  }

  const bool fits_dense =
      (prompt_tokens < dense_ctx) && (!impl_->opts.thermal_enabled || prompt_tokens + safe_new <= impl_->opts.max_ctx);
  if (fits_dense) {
    out.decision = ingine::model::ElasticKvDecision::AllowQuiet;
    out.use_elastic = false;
    out.kv_mode = "dense";
    out.admitted_max_new_tokens = std::max(0, std::min(safe_new, impl_->opts.max_ctx - prompt_tokens));
    return out;
  }

  if (!impl_->opts.thermal_enabled) {
    out.decision = ingine::model::ElasticKvDecision::Refuse;
    out.use_elastic = false;
    out.kv_mode = "dense";
    out.error = "prompt of " + std::to_string(prompt_tokens) + " tokens exceeds dense max_ctx " +
                std::to_string(dense_ctx);
    return out;
  }

  if (prompt_tokens >= eff_max) {
    out.decision = ingine::model::ElasticKvDecision::Refuse;
    out.use_elastic = true;
    out.kv_mode = "thermal-q4";
    out.error = "prompt of " + std::to_string(prompt_tokens) + " tokens exceeds Thermal KV context limit " +
                std::to_string(eff_max) + " tokens";
    return out;
  }

  const auto& c = manifest().config;
  const int bounded_new = std::max(0, std::min(safe_new, eff_max - prompt_tokens));
  out.use_elastic = true;
  out.kv_mode = "thermal-q4";
  out.admitted_max_new_tokens = bounded_new;

  const std::uint64_t num_full = static_cast<std::uint64_t>(std::max(1, c.num_full_layers));
  const std::uint64_t kv_dim = static_cast<std::uint64_t>(std::max(32, c.full_kv_proj_out_dim()));
  const std::uint64_t q4_bytes_per_tok = num_full * 2ull * (kv_dim / 32ull) * 18ull;
  const std::uint64_t centroid_bytes_per_tok =
      (4ull * num_full * kv_dim * 2ull) / static_cast<std::uint64_t>(ingine::thermal_multi::kDefaultMicroPageTokens);
  const int target_toks = std::max(0, impl_->opts.thermal_vram_target_tokens);
  const std::uint64_t parked_tokens =
      (prompt_tokens > target_toks) ? static_cast<std::uint64_t>(prompt_tokens - target_toks) : 0ull;
  const std::uint64_t batch_toks =
      static_cast<std::uint64_t>(std::min(2048, std::max(64, impl_->opts.thermal_vram_max_tokens)));
  const std::uint64_t working_set_bytes = batch_toks * num_full * kv_dim * 6ull;  // bounded pinned K(F32)+V(BF16) slabs
  const std::uint64_t q4_est_bytes = parked_tokens * q4_bytes_per_tok;
  const std::uint64_t meta_est_bytes = parked_tokens * (centroid_bytes_per_tok + 768ull);
  const std::uint64_t cold_vram_budget =
      (impl_->cold_vram_pool != nullptr) ? static_cast<std::uint64_t>(impl_->cold_vram_pool->vram_budget_bytes.load(
                                               std::memory_order_relaxed))
                                         : 0ull;
  const std::uint64_t vram_absorbed_q4 = std::min<std::uint64_t>(q4_est_bytes, cold_vram_budget);
  const std::uint64_t store_est_bytes = meta_est_bytes + (q4_est_bytes - vram_absorbed_q4);
  out.estimated_host_ram_bytes = working_set_bytes + store_est_bytes;

  const std::uint64_t live_avail = ingine::model::detect_available_host_ram_bytes();
  if (live_avail == 0) {
    out.decision = ingine::model::ElasticKvDecision::Refuse;
    out.host_ram_fraction = 1.0;
    out.error = "refusing thermal-q4 upfront before OOM: available host RAM is 0 GiB (exhausted cgroup limit or "
                "unreadable MemAvailable; needed ~" +
                ingine::model::format_gib(out.estimated_host_ram_bytes) + " GiB)";
    return out;
  }

  // Idle parked Thermal stores are LRU-evictable on demand, so count them as reclaimable headroom.
  const std::uint64_t reclaimable =
      impl_->parked_cache ? impl_->parked_cache->thermal_store_used_bytes() : 0ull;
  const std::uint64_t eff_avail = live_avail + reclaimable;
  const std::uint64_t admitted_total =
      static_cast<std::uint64_t>(double(eff_avail) * ingine::model::kElasticKvRefuseRamFraction);
  out.admitted_store_ram_bytes =
      (admitted_total > working_set_bytes) ? (admitted_total - working_set_bytes) : 0ull;
  if (impl_->thermal_ram_budget_bytes > 0) {
    out.admitted_store_ram_bytes = std::min(out.admitted_store_ram_bytes, impl_->thermal_ram_budget_bytes);
  }
  out.host_ram_fraction = double(out.estimated_host_ram_bytes) / double(eff_avail);

  if (out.host_ram_fraction > ingine::model::kElasticKvRefuseRamFraction ||
      (impl_->thermal_ram_budget_bytes > 0 && store_est_bytes > impl_->thermal_ram_budget_bytes)) {
    char pct[24];
    std::snprintf(pct, sizeof(pct), "%.1f", out.host_ram_fraction * 100.0);
    out.decision = ingine::model::ElasticKvDecision::Refuse;
    out.admitted_store_ram_bytes = 0;
    out.error = "refusing thermal-q4 upfront before OOM: prompt of " + std::to_string(prompt_tokens) +
                " tokens requires ~" + ingine::model::format_gib(out.estimated_host_ram_bytes) + " GiB host RAM (" +
                pct + "% of " + ingine::model::format_gib(eff_avail) + " GiB available host RAM, cap " +
                ingine::model::format_gib(impl_->thermal_ram_budget_bytes) + " GiB)";
    return out;
  }

  if (out.host_ram_fraction > ingine::model::kElasticKvQuietRamFraction) {
    char pct[24];
    std::snprintf(pct, sizeof(pct), "%.1f", out.host_ram_fraction * 100.0);
    out.decision = ingine::model::ElasticKvDecision::AllowWarn;
    out.warning = "thermal-q4 host RAM estimate " + ingine::model::format_gib(out.estimated_host_ram_bytes) + " GiB (" +
                  pct + "% of " + ingine::model::format_gib(eff_avail) + " GiB available host RAM, >50% warning)";
    return out;
  }

  out.decision = ingine::model::ElasticKvDecision::AllowQuiet;
  return out;
}

ingine::model::PrefixCacheStats Qwen38DenseBackend::cache_stats() const {
  ingine::model::PrefixCacheStats cs = impl_->parked_cache ? impl_->parked_cache->stats()
                                                           : ingine::model::PrefixCacheStats{};
  if (impl_->cold_vram_pool) {
    cs.vram_used_bytes += static_cast<std::size_t>(impl_->cold_vram_pool->live_vram_bytes.load(std::memory_order_relaxed));
    cs.vram_peak_bytes = std::max(cs.vram_peak_bytes, cs.vram_used_bytes);
  }
  if (impl_->parked_cache) {
    cs.host_used_bytes += static_cast<std::size_t>(impl_->parked_cache->thermal_store_used_bytes());
    cs.host_peak_bytes = std::max(cs.host_peak_bytes, cs.host_used_bytes);
  }
  if (impl_->opts.prefix_cache && impl_->default_session) {
    cs.host_entries +=
        static_cast<std::uint64_t>(impl_->default_session->checkpoint_index().saved_checkpoint_lengths().size());
    cs.host_used_bytes += static_cast<std::size_t>(impl_->default_session->saved_checkpoint_bytes());
    cs.host_peak_bytes = std::max(cs.host_peak_bytes, cs.host_used_bytes);
  }
  return cs;
}

void Qwen38DenseBackend::reset_session() {
  // Invalidate batched slot metadata BEFORE resetting sessions so a failing reset never leaves
  // an earlier already-reset slot marked active/ready for decode.
  for (auto& bs : impl_->batch_slots) bs.reset_slot_meta();
  if (impl_->default_session) impl_->default_session->reset();
  for (auto& s : impl_->extra_slot_sessions) {
    if (s) s->reset();
  }
  if (impl_->parked_cache) impl_->parked_cache->clear();
  if (impl_->cold_vram_pool) impl_->cold_vram_pool->retry_failed_frees();
  trim_glibc_heap();
}

std::unique_ptr<ingine::model::BackendSession> Qwen38DenseBackend::create_session() {
  return std::unique_ptr<ingine::model::BackendSession>(new Qwen38DenseSession(*this));
}

ingine::model::BackendSession* Qwen38DenseBackend::acquire_session(int slot) {
  if (slot < 0 || slot >= impl_->opts.max_batch) return nullptr;
  return &impl_->session_for_slot(slot);
}

void Qwen38DenseBackend::release_session(int slot) { release_slot(slot); }

ingine::model::ResidencyReport Qwen38DenseBackend::residency_report() const {
  ingine::model::ResidencyReport r;
  const auto parked = impl_->parked_cache ? impl_->parked_cache->stats() : ingine::model::PrefixCacheStats{};
  r.weights_device_bytes = load_stats_.weights_device_bytes;
  std::uint64_t total_state_bytes = impl_->default_session ? impl_->default_session->state_bytes() : 0ull;
  std::uint64_t total_sess_ckpt = impl_->default_session ? impl_->default_session->saved_checkpoint_bytes() : 0ull;
  for (const auto& s : impl_->extra_slot_sessions) {
    if (s) {
      total_state_bytes += s->state_bytes();
      total_sess_ckpt += s->saved_checkpoint_bytes();
    }
  }
  r.state_device_bytes = (total_state_bytes > 0) ? total_state_bytes : impl_->max_state_bytes;
  const std::uint64_t cold_vram =
      impl_->cold_vram_pool ? impl_->cold_vram_pool->live_vram_bytes.load(std::memory_order_relaxed) : 0ull;
  r.cache_device_bytes = static_cast<std::uint64_t>(parked.vram_used_bytes) + cold_vram;
  r.device_bytes = r.weights_device_bytes + r.state_device_bytes + load_stats_.scratch_device_bytes +
                   impl_->lazy_scratch_device_bytes() + r.cache_device_bytes;
  const std::uint64_t ckpt_bytes =
      total_sess_ckpt + static_cast<std::uint64_t>(parked.host_used_bytes) +
      (impl_->parked_cache ? impl_->parked_cache->thermal_store_used_bytes() : 0ull);
  struct rusage ru {};
  if (::getrusage(RUSAGE_SELF, &ru) == 0 && ru.ru_maxrss > 0) {
    r.process_rss_bytes = static_cast<std::uint64_t>(ru.ru_maxrss) * 1024ull;
  }
  r.host_ram_bytes = std::max(r.process_rss_bytes, ckpt_bytes);
  return r;
}

std::uint64_t Qwen38DenseBackend::evict_caches(std::uint64_t target_free_bytes) {
  const bool has_vram_pool = (impl_->park_vram_pool != nullptr);
  std::uint64_t last_vram_pool_reserved = 0;
  bool track_vram_pool = false;
  if (has_vram_pool) {
    impl_->ctx.bind_to_current_thread();
    std::uint64_t init_res = 0;
    if (cudaMemPoolGetAttribute(impl_->park_vram_pool, cudaMemPoolAttrReservedMemCurrent, &init_res) == cudaSuccess) {
      last_vram_pool_reserved = init_res;
      track_vram_pool = true;
    }
  }
  auto read_vram_pool_reserved = [&]() -> std::uint64_t {
    if (!track_vram_pool || !has_vram_pool) return 0ull;
    impl_->ctx.bind_to_current_thread();
    std::uint64_t cur = 0;
    if (cudaMemPoolGetAttribute(impl_->park_vram_pool, cudaMemPoolAttrReservedMemCurrent, &cur) == cudaSuccess) {
      last_vram_pool_reserved = cur;
    }
    return last_vram_pool_reserved;
  };
  auto read_tracked_residency = [&]() -> std::uint64_t {
    const std::uint64_t pinned_now = static_cast<std::uint64_t>(impl_->pinned_host_pool.total_pinned_bytes());
    const std::uint64_t vram_pool_now = read_vram_pool_reserved();
    const std::uint64_t thermal_now = impl_->parked_cache ? impl_->parked_cache->thermal_store_used_bytes() : 0ull;
    const std::uint64_t cold_vram_now =
        impl_->cold_vram_pool ? impl_->cold_vram_pool->live_vram_bytes.load(std::memory_order_relaxed) : 0ull;
    return pinned_now + vram_pool_now + thermal_now + cold_vram_now;
  };

  // Measure net physical drop against the call-entry residency baseline across all tracked tiers so
  // VRAM -> Host demotions followed by Host evictions cannot double-count released bytes.
  const std::uint64_t tracked_start = read_tracked_residency();
  std::uint64_t direct_freed = 0;
  std::uint64_t tracked_now = tracked_start;

  auto refresh_residency = [&](bool trim_vram_pool) {
    impl_->pinned_host_pool.release_free();
    if (impl_->cold_vram_pool) impl_->cold_vram_pool->retry_failed_frees();
    if (trim_vram_pool && has_vram_pool) {
      impl_->ctx.bind_to_current_thread();
      if (!impl_->try_sync_compute_stream_noexcept()) {
        throw std::runtime_error("Qwen38DenseBackend::evict_caches stream sync failed");
      }
      (void)cudaMemPoolTrimTo(impl_->park_vram_pool, 0);
    }
    tracked_now = read_tracked_residency();
  };
  auto net_freed = [&]() -> std::uint64_t {
    const std::uint64_t credit = tracked_start + direct_freed;
    return (credit > tracked_now) ? (credit - tracked_now) : 0ull;
  };

  // First release any already-idle pooled pinned host blocks and idle CUDA pool segments.
  refresh_residency(/*trim_vram_pool=*/true);

  if (impl_->parked_cache && (target_free_bytes == 0 || net_freed() < target_free_bytes)) {
    if (target_free_bytes > 0) {
      // Step one VRAM entry at a time without triggering nested multi-entry Host evictions;
      // demote only into already-available Host capacity and remeasure net physical residency after each step.
      while (net_freed() < target_free_bytes) {
        const std::uint64_t ev_step = impl_->parked_cache->evict_vram(
            1ull, /*allow_demote=*/true, /*pressure_release=*/false, /*allow_host_evict_for_demote=*/false);
        if (ev_step == 0) break;
        // Credit logical frees only when using direct cudaMalloc/cudaFree (never for an unmeasured pool).
        if (!has_vram_pool) direct_freed += ev_step;
        refresh_residency(/*trim_vram_pool=*/true);
      }
    } else {
      const std::uint64_t logical_vram_evicted = impl_->parked_cache->evict_vram(0, /*allow_demote=*/false);
      if (!has_vram_pool) direct_freed += logical_vram_evicted;
      refresh_residency(/*trim_vram_pool=*/true);
    }

    if (target_free_bytes == 0) {
      (void)impl_->parked_cache->evict_host(0);
      refresh_residency(/*trim_vram_pool=*/false);
    } else {
      // Evict one Host entry at a time and remeasure across all tiers so releasing a single thermal-store
      // or cold-VRAM owner stops immediately once the net target is satisfied.
      while (net_freed() < target_free_bytes) {
        const std::uint64_t ev_step = impl_->parked_cache->evict_host(1ull);
        if (ev_step == 0) break;
        refresh_residency(/*trim_vram_pool=*/false);
      }
    }
  }
  auto evict_session_ckpts = [&](Qwen38DenseSession* sess) {
    if (!sess) return;
    if (target_free_bytes == 0) {
      direct_freed += sess->evict_checkpoints();
    } else {
      while (net_freed() < target_free_bytes) {
        const auto one = sess->evict_one_checkpoint();
        if (!one.has_value()) break;
        direct_freed += *one;
      }
    }
  };
  if (target_free_bytes == 0 || net_freed() < target_free_bytes) {
    evict_session_ckpts(impl_->default_session.get());
  }
  for (auto& s : impl_->extra_slot_sessions) {
    if (target_free_bytes == 0 || net_freed() < target_free_bytes) {
      evict_session_ckpts(s.get());
    }
  }
  refresh_residency(/*trim_vram_pool=*/true);
  if (target_free_bytes == 0) {
    direct_freed += impl_->thermal_packer.release_slabs();
  }
  trim_glibc_heap();
  return net_freed();
}

const ingine::model::SessionLookupResult& Qwen38DenseBackend::last_lookup() const noexcept {
  return impl_->last_lookup;
}

double Qwen38DenseBackend::last_lookup_ms() const noexcept { return impl_->last_lookup_ms; }

double Qwen38DenseBackend::last_reset_ms() const noexcept { return impl_->last_reset_ms; }

Qwen38TcSm120DispatchStats Qwen38DenseBackend::tc_sm120_stats() const noexcept {
  Qwen38TcSm120DispatchStats st;
  st.enabled = impl_->use_tc_sm120;
  st.target_nvfp4_calls = impl_->tc_sm120_nvfp4_calls;
  st.target_fp8_calls = impl_->tc_sm120_fp8_calls;
  return st;
}

void Qwen38DenseBackend::reset_tc_sm120_stats() noexcept {
  impl_->tc_sm120_nvfp4_calls = 0;
  impl_->tc_sm120_fp8_calls = 0;
}

void Qwen38DenseBackend::configure_883_ablation(bool pre_suffix_checkpoint, bool use_fast_attn) {
  // Pre-compute the next ABI string BEFORE mutating any state so OOM leaves configuration,
  // numeric_abi, and parked_cache completely consistent; then commit all state changes noexceptly.
  std::string next_abi = impl_->make_numeric_abi(load_stats_.tc_prefill_active, use_fast_attn);
  ++impl_->config_generation;
  for (auto& bs : impl_->batch_slots) bs.reset_slot_meta();
  if (impl_->default_session) impl_->default_session->state_->needs_reset = true;
  for (auto& s : impl_->extra_slot_sessions) {
    if (s) s->state_->needs_reset = true;
  }
  if (impl_->parked_cache) {
    impl_->parked_cache->clear();
  }
  impl_->clear_decode_graphs();
  impl_->opts.pre_suffix_checkpoint = pre_suffix_checkpoint;
  impl_->opts.use_fast_attn = use_fast_attn;
  profile_.state_identity.numeric_abi = std::move(next_abi);
  if (impl_->default_session) {
    impl_->default_session->reset();
  }
  for (auto& s : impl_->extra_slot_sessions) {
    if (s) s->reset();
  }
  trim_glibc_heap();
}

ingine::model::AdmissionEstimate Qwen38DenseBackend::admission_estimate(int max_ctx, int max_batch) const {
  ingine::model::AdmissionEstimate est;
  const auto& c = manifest().config;
  const auto& mb = manifest().memory_budget;
  const int max_allowed_ctx = impl_->opts.thermal_enabled ? kQwen38ThermalMaxCtx : c.max_position_embeddings;
  if (max_batch < 1 || max_batch > kQwen38MaxSupportedBatch || max_ctx <= 0 || max_ctx > max_allowed_ctx) {
    est.fits_current_budget = false;
    est.reason = impl_->opts.thermal_enabled
                     ? "qwen38-dense Thermal KV supports 1 <= max_batch <= 32 and 0 < max_ctx <= 5242880"
                     : "qwen38-dense supports 1 <= max_batch <= 32 and 0 < max_ctx <= max_position_embeddings";
    return est;
  }
  const int phys_ctx = impl_->opts.thermal_enabled ? std::min(max_ctx, impl_->opts.max_ctx) : max_ctx;
  const std::uint64_t kv_bytes_per_tok = impl_->opts.kv_fp8 ? (mb.kv_bytes_per_token / 2ull) : mb.kv_bytes_per_token;
  const std::uint64_t kv_bytes = static_cast<std::uint64_t>(phys_ctx) * kv_bytes_per_tok;
  const std::uint64_t state_bytes =
      (mb.gdn_recurrent_bytes + mb.gdn_conv_bytes * 2ull + kv_bytes) * static_cast<std::uint64_t>(max_batch);
  const int attn_group = (c.num_key_value_heads > 0) ? (c.num_attention_heads / c.num_key_value_heads) : 0;
  const bool fast_split_ok = impl_->opts.use_fast_attn && (c.head_dim == 256) &&
                             (attn_group == 6 || attn_group == 4 || attn_group == 2 || attn_group == 1);
  const std::uint64_t decode_split_bytes =
      fast_split_ok
          ? static_cast<std::uint64_t>(qwen38_cuda_full_attn_decode_batch_scratch_floats(max_batch, c.num_attention_heads)) *
                sizeof(float)
          : 0ull;
  est.required_device_bytes = load_stats_.weights_device_bytes + state_bytes + load_stats_.scratch_device_bytes +
                              decode_split_bytes + load_stats_.park_vram_budget_bytes;
  if (impl_->opts.thermal_enabled && max_ctx > phys_ctx) {
    // H256 Q4_0 parked micro-pages: ~18/32 of F16 = ~0.28125x BF16 K+V per parked token (1.125 B/elem * 2).
    const std::uint64_t parked_tokens = static_cast<std::uint64_t>(max_ctx - phys_ctx);
    const std::uint64_t q4_kv_bytes_per_tok =
        static_cast<std::uint64_t>(c.num_full_layers) * static_cast<std::uint64_t>(c.full_kv_proj_out_dim() / 32) *
        18ull * 2ull;
    est.required_host_ram_bytes = parked_tokens * q4_kv_bytes_per_tok + load_stats_.park_host_budget_bytes;
  } else {
    est.required_host_ram_bytes = load_stats_.park_host_budget_bytes;
  }
  impl_->ctx.bind_to_current_thread();
  std::size_t vram_free = 0, vram_total = 0;
  const cudaError_t minfo_err = cudaMemGetInfo(&vram_free, &vram_total);
  if (minfo_err != cudaSuccess) {
    (void)cudaGetLastError();
    throw std::runtime_error(std::string("admission_estimate cudaMemGetInfo failed: ") +
                             cudaGetErrorString(minfo_err));
  }
  est.fits_current_budget = (est.required_device_bytes <= vram_total);
  return est;
}

void Qwen38DenseBackend::evaluate_teacher_forced_mode(std::span<const std::int32_t> token_ids,
                                                      std::span<const int> capture_positions, bool use_chunk_prefill,
                                                      const ingine::model::LogitCallback& on_logits,
                                                      double* prefill_ms_out, Qwen38DenseSession* session,
                                                      bool reset_before) {
  if (token_ids.empty()) throw std::invalid_argument("evaluate_teacher_forced empty token_ids");
  const int V = manifest().config.vocab_size;
  for (std::int32_t tid : token_ids) {
    if (tid < 0 || tid >= V) throw std::invalid_argument("evaluate_teacher_forced token_id out of range");
  }
  std::vector<int> caps(capture_positions.begin(), capture_positions.end());
  std::sort(caps.begin(), caps.end());
  caps.erase(std::unique(caps.begin(), caps.end()), caps.end());
  for (int pos : caps) {
    if (pos < 0 || pos >= static_cast<int>(token_ids.size())) {
      throw std::invalid_argument("evaluate_teacher_forced capture position out of bounds");
    }
  }
  if (session != nullptr && &session->owner_ != this) {
    throw std::invalid_argument("evaluate_teacher_forced_mode: session does not belong to this backend");
  }
  Qwen38DenseSession& sess = session ? *session : *impl_->default_session;
  if (reset_before) sess.reset();
  if (reset_before) {
    impl_->forward_range(sess, token_ids, caps, use_chunk_prefill, on_logits, prefill_ms_out);
  } else {
    if (impl_->session_needs_reset(*sess.state_)) {
      throw std::logic_error("evaluate_teacher_forced_mode: session requires reset() after prior failure");
    }
    const int base = static_cast<int>(sess.committed_tokens().size());
    for (int& p : caps) p += base;
    impl_->forward_range(sess, token_ids, caps, use_chunk_prefill, on_logits, prefill_ms_out);
  }
}

void Qwen38DenseBackend::evaluate_teacher_forced_on_session(Qwen38DenseSession& sess,
                                                            const ingine::model::BackendRequest& req,
                                                            std::span<const int> capture_positions,
                                                            const ingine::model::LogitCallback& on_logits,
                                                            double* prefill_ms_out) {
  if (&sess.owner_ != this) {
    throw std::invalid_argument("evaluate_teacher_forced_on_session: session does not belong to this backend");
  }
  ingine::model::validate_request_against_capabilities(profile_.capabilities, profile_.max_ctx, req.prompt, 1,
                                                       ingine::model::Sampling{});
  if (!req.token_mask.empty() && req.token_mask.size() != req.prompt.ids.size()) {
    throw std::invalid_argument("token_mask size mismatch");
  }
  if (impl_->session_needs_reset(*sess.state_)) sess.reset();

  std::vector<int> caps(capture_positions.begin(), capture_positions.end());
  std::sort(caps.begin(), caps.end());
  caps.erase(std::unique(caps.begin(), caps.end()), caps.end());
  for (int pos : caps) {
    if (pos < 0 || pos >= static_cast<int>(req.prompt.ids.size())) {
      throw std::invalid_argument("evaluate_teacher_forced capture position out of bounds");
    }
  }

  ingine::model::BackendStateIdentity req_id = profile_.state_identity;
  if (!req.cache_namespace.empty()) req_id.cache_namespace = req.cache_namespace;
  req_id.media_sha256 = ingine::model::hash_prompt_media(req.prompt.images);

  const bool allow_reuse = impl_->opts.prefix_cache && req.use_prefix_cache;
  const auto tl0 = std::chrono::steady_clock::now();
  ingine::model::SessionLookupResult lk =
      sess.state_->thermal_active
          ? ingine::model::SessionLookupResult{false, 0, ingine::model::Reuse::None, "session_in_thermal_mode"}
          : ingine::model::restore_session_prefix(
                sess,
                ingine::model::SessionLookupQuery{req_id, req.prompt.ids, req.token_mask, req.prompt.images, allow_reuse});
  impl_->last_lookup_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();

  const int V = manifest().config.vocab_size;
  if (lk.hit && !caps.empty() && caps.front() < static_cast<int>(lk.reused_tokens)) {
    const bool tip_pos_match =
        (caps.size() == 1 || caps[1] >= static_cast<int>(lk.reused_tokens)) &&
        caps.front() == static_cast<int>(lk.reused_tokens) - 1;
    const bool tip_covers_only_last =
        tip_pos_match && impl_->materialize_tip_logits_if_needed(sess, caps.front());
    if (!tip_covers_only_last) {
      const std::size_t pre_restore_tip = sess.committed_tokens().size();
      const std::size_t prev = sess.restorable_prefix_len(static_cast<std::size_t>(caps.front()));
      if (prev > 0 && sess.try_restore_prefix(prev)) {
        lk.reused_tokens = prev;
        lk.reuse =
            (prev == pre_restore_tip) ? ingine::model::Reuse::Extend : ingine::model::Reuse::Checkpoint;
        lk.reason = (lk.reuse == ingine::model::Reuse::Extend) ? "exact_prefix_match" : "exact_checkpoint_match";
      } else {
        lk = ingine::model::SessionLookupResult{false, 0, ingine::model::Reuse::None,
                                                "capture_before_reused_prefix"};
      }
    }
  }

  impl_->last_lookup = lk;
  if (!lk.hit) {
    sess.reset();
    ingine::model::BackendStateIdentity sess_id = req_id;
    if (!allow_reuse) {
      // Isolate bypassed requests so subsequent prefix-cached requests cannot reuse or extend this session.
      sess_id.checkpoint.verification_level = ingine::model::VerificationLevel::Unverified;
    }
    sess.state_->index.set_identity(std::move(sess_id));
  }

  std::vector<int> rem_caps;
  rem_caps.reserve(caps.size());
  for (int pos : caps) {
    if (lk.hit && pos == static_cast<int>(lk.reused_tokens) - 1 && sess.state_->index.has_tip_logits() &&
        sess.state_->index.tip_logits_pos() == pos && sess.state_->tip_logits.size() == static_cast<std::size_t>(V)) {
      if (on_logits) {
        on_logits(ingine::model::LogitStep{pos, sess.state_->tip_logits});
      }
    } else {
      rem_caps.push_back(pos);
    }
  }

  if (lk.reused_tokens < req.prompt.ids.size()) {
    const std::span<const std::int32_t> suffix_ids = req.prompt.ids.subspan(lk.reused_tokens);
    const std::span<const std::uint8_t> suffix_mask =
        req.token_mask.empty() ? std::span<const std::uint8_t>{} : req.token_mask.subspan(lk.reused_tokens);
    impl_->forward_range(sess, suffix_ids, rem_caps, true, on_logits, prefill_ms_out, suffix_mask);
  }
  if (allow_reuse && req_id.is_reusable_with(req_id)) {
    (void)sess.save_checkpoint();
  }
}

void Qwen38DenseBackend::evaluate_teacher_forced(std::span<const std::int32_t> token_ids,
                                                 std::span<const int> capture_positions, bool use_prefix_cache,
                                                 const ingine::model::LogitCallback& on_logits,
                                                 std::span<const std::uint8_t> token_mask) {
  ingine::model::BackendRequest req;
  req.prompt.ids = token_ids;
  req.token_mask = token_mask;
  req.use_prefix_cache = use_prefix_cache;
  evaluate_teacher_forced_on_session(*impl_->default_session, req, capture_positions, on_logits, nullptr);
}

void Qwen38DenseBackend::evaluate_teacher_forced(const ingine::model::BackendRequest& req,
                                                 std::span<const int> capture_positions,
                                                 const ingine::model::LogitCallback& on_logits) {
  evaluate_teacher_forced_on_session(*impl_->default_session, req, capture_positions, on_logits, nullptr);
}

void Qwen38DenseBackend::generate_greedy_exact(std::span<const std::int32_t> prompt_ids, int max_new_tokens,
                                               bool use_chunk_prefill, bool stop_on_eos,
                                               std::vector<std::int32_t>& out_tokens, double* prefill_ms_out,
                                               double* decode_ms_out, Qwen38DenseSession* session,
                                               const ingine::model::LogitCallback& on_step_logits) {
  out_tokens.clear();
  if (prompt_ids.empty() || max_new_tokens <= 0) return;
  const int V = manifest().config.vocab_size;
  for (std::int32_t tid : prompt_ids) {
    if (tid < 0 || tid >= V) throw std::invalid_argument("generate_greedy_exact prompt token out of range");
  }
  if (session != nullptr && &session->owner_ != this) {
    throw std::invalid_argument("generate_greedy_exact: session does not belong to this backend");
  }
  Qwen38DenseSession& sess = session ? *session : *impl_->default_session;
  sess.reset();

  std::int32_t next_tok = -1;
  auto pick_argmax = [&](const ingine::model::LogitStep& step) {
    float best_v = -std::numeric_limits<float>::infinity();
    std::int32_t best_id = 0;
    for (int i = 0; i < V; ++i) {
      const float lv = step.logits[static_cast<std::size_t>(i)];
      if (!std::isfinite(lv)) throw std::runtime_error("nonfinite logit in greedy generation");
      if (lv > best_v) {
        best_v = lv;
        best_id = i;
      }
    }
    next_tok = best_id;
    if (on_step_logits) on_step_logits(step);
  };

  const std::array<int, 1> last_cap = {static_cast<int>(prompt_ids.size()) - 1};
  impl_->forward_range(sess, prompt_ids, last_cap, use_chunk_prefill, pick_argmax, prefill_ms_out);

  const auto td0 = std::chrono::steady_clock::now();
  for (int step = 0; step < max_new_tokens; ++step) {
    out_tokens.push_back(next_tok);
    if (stop_on_eos && (next_tok == 248044 || next_tok == 248046)) break;
    if (step + 1 == max_new_tokens) break;
    impl_->decode_single_tok[0] = next_tok;
    const std::array<int, 1> cap_cur = {static_cast<int>(sess.committed_tokens().size())};
    impl_->forward_range(sess, impl_->decode_single_tok, cap_cur, false, pick_argmax, nullptr);
  }
  if (decode_ms_out) {
    *decode_ms_out += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
  }
}

ingine::model::GenerateStats Qwen38DenseBackend::generate_request_on_session(
    Qwen38DenseSession& sess, const ingine::model::BackendRequest& req, int max_new_tokens,
    const ingine::model::Sampling& sampling, std::span<const std::int32_t> stop_ids,
    const std::function<bool(std::span<const std::int32_t>)>& on_tokens,
    const ingine::model::PrefillCallback& on_prefill, const ingine::model::LogitCallback& on_step_logits) {
  if (&sess.owner_ != this) {
    throw std::invalid_argument("generate_request_on_session: session does not belong to this backend");
  }
  ingine::model::validate_request_against_capabilities(profile_.capabilities, profile_.max_ctx, req.prompt,
                                                       max_new_tokens, sampling);
  if (!req.token_mask.empty() && req.token_mask.size() != req.prompt.ids.size()) {
    throw std::invalid_argument("BackendRequest token_mask length must equal prompt.ids length");
  }
  const int V_check = manifest().config.vocab_size;
  for (std::int32_t ft : sampling.forced) {
    if (ft < 0 || ft >= V_check) {
      throw std::out_of_range("generate_request_on_session: forced token id out of vocab range");
    }
  }
  if (impl_->session_needs_reset(*sess.state_)) sess.reset();

  int eff_max_new =
      sampling.forced.empty() ? max_new_tokens : std::min<int>(max_new_tokens, static_cast<int>(sampling.forced.size()));
  const int n_prompt = static_cast<int>(req.prompt.ids.size());
  if (n_prompt + std::int64_t(eff_max_new) > profile_.max_ctx) {
    eff_max_new = std::max(0, profile_.max_ctx - n_prompt);
  }
  ingine::model::GenerateStats stats;
  stats.prompt_tokens = n_prompt;
  if (eff_max_new <= 0) return stats;

  const int V = manifest().config.vocab_size;
  std::mt19937_64 rng(sampling.seed.value_or(0x9e3779b97f4a7c15ull));

  std::uint64_t tombstone_tokens_masked = 0;
  auto select_token = [&](std::span<const float> logits, int step_idx) -> std::int32_t {
    const std::int32_t forced_t =
        (!sampling.forced.empty() && step_idx >= 0 && static_cast<std::size_t>(step_idx) < sampling.forced.size())
            ? sampling.forced[static_cast<std::size_t>(step_idx)]
            : -1;
    if (sampling.logit_masker && sampling.logit_masker->is_active() &&
        sampling.logit_masker->vocab_size() > 0 && sampling.logit_masker->vocab_size() <= V) {
      ++tombstone_tokens_masked;
    }
    return sample_token_from_logits(logits, V, sampling, rng, forced_t);
  };

  const std::size_t S = req.prompt.ids.size();

  ingine::model::BackendStateIdentity req_id = profile_.state_identity;
  if (!req.cache_namespace.empty()) req_id.cache_namespace = req.cache_namespace;
  req_id.media_sha256 = ingine::model::hash_prompt_media(req.prompt.images);

  const bool allow_reuse = impl_->opts.prefix_cache && req.use_prefix_cache;

  // Seamless Phase 2 Thermal KV overflow path (>=589K / 5M logical context in bounded physical VRAM)
  // with persistent multi-session prefix/parking reuse and bounded cgroup-safe Host RAM accounting.
  const int dense_trigger_limit = (impl_->opts.dense_vram_max_tokens > 0) ? impl_->opts.dense_vram_max_tokens
                                                                          : impl_->opts.thermal_vram_max_tokens;
  const bool engage_thermal = impl_->opts.thermal_enabled && (S > 1) &&
                              (static_cast<int>(S) + eff_max_new > impl_->opts.max_ctx ||
                               static_cast<int>(S) >= dense_trigger_limit);
  if (engage_thermal) {
    const auto& c = manifest().config;
    const int q_tail = std::clamp(impl_->opts.thermal_q_tail_tokens, 1, std::max(1, static_cast<int>(S) - 1));
    int thermal_max_new = eff_max_new;

    Qwen38ThermalConfig tcfg;
    tcfg.host_ram_cap_bytes = impl_->thermal_ram_budget_bytes;
    tcfg.max_query_probe_tokens = std::max(tcfg.max_query_probe_tokens, q_tail);
    tcfg.stop_channel = sampling.stop_channel;
    tcfg.loop_guard = sampling.loop_guard;

    // Scale micro-page / sink / recent-tail cleanly if running in a small synthetic physical window while keeping
    // exact production defaults (64 sinks, 256 micro-page, 4096 tail, 24576/16384 window) at 27B scale.
    const int phys_cap = impl_->opts.max_ctx;
    int avail_for_stream = phys_cap - q_tail - thermal_max_new;
    const int min_micro = (phys_cap >= 1024) ? 256 : std::max(16, (phys_cap / 8) & ~15);
    tcfg.micro_page_tokens = std::min(tcfg.micro_page_tokens, min_micro);
    if (tcfg.micro_page_tokens < 16) tcfg.micro_page_tokens = 16;
    tcfg.n_sinks = std::min(tcfg.n_sinks, std::max(4, phys_cap / 16));
    const int min_stream_window = tcfg.n_sinks + tcfg.micro_page_tokens * 2;
    if (avail_for_stream < min_stream_window) {
      thermal_max_new = std::max(1, phys_cap - q_tail - min_stream_window);
      avail_for_stream = phys_cap - q_tail - thermal_max_new;
    }
    tcfg.vram_max_tokens = std::min(impl_->opts.thermal_vram_max_tokens, avail_for_stream);
    if (tcfg.vram_max_tokens < tcfg.n_sinks + tcfg.micro_page_tokens + 1) {
      tcfg.vram_max_tokens = std::min(avail_for_stream, phys_cap - q_tail - 1);
    }
    tcfg.vram_target_tokens = std::min(impl_->opts.thermal_vram_target_tokens, tcfg.vram_max_tokens - 1);
    if (tcfg.vram_target_tokens <= tcfg.n_sinks) {
      tcfg.vram_target_tokens = std::max(1, (tcfg.n_sinks + tcfg.vram_max_tokens) / 2);
    }
    tcfg.recent_tail = std::min(tcfg.recent_tail, std::max(0, tcfg.vram_target_tokens - tcfg.n_sinks));

    ingine::thermal_multi::ThermalKvGeometry geom;
    geom.model_family = "qwen38_dense";
    geom.num_full_layers = c.num_full_layers;
    geom.num_q_heads = c.num_attention_heads;
    geom.num_kv_heads = c.num_key_value_heads;
    geom.head_dim = c.head_dim;
    geom.rotary_dim = c.rotary_dim;
    geom.rope_theta = c.rope_theta;
    geom.native_max_ctx = c.max_position_embeddings;
    geom.micro_page_tokens = tcfg.micro_page_tokens;
    geom.sub_block_tokens = std::min(ingine::thermal_multi::kDefaultSubBlockTokens, tcfg.micro_page_tokens);
    geom.hadamard_h256_kv = (c.head_dim % 256 == 0);
    geom.o1_recurrent_state_bytes =
        manifest().memory_budget.gdn_recurrent_bytes + manifest().memory_budget.gdn_conv_bytes;

    const std::span<const std::int32_t> ctx_ids = req.prompt.ids.subspan(0, S - static_cast<std::size_t>(q_tail));
    const std::span<const std::int32_t> qry_ids = req.prompt.ids.subspan(S - static_cast<std::size_t>(q_tail));
    const std::span<const std::uint8_t> ctx_mask =
        req.token_mask.empty() ? std::span<const std::uint8_t>{} : req.token_mask.subspan(0, ctx_ids.size());

    const bool can_save_thermal = allow_reuse && req_id.is_reusable_with(req_id);
    int evictions = 0;
    std::size_t reused_len = 0;
    ingine::model::Reuse thermal_reuse = ingine::model::Reuse::None;
    std::string lookup_reason = "thermal_streaming";
    std::shared_ptr<ingine::thermal_multi::DeepMetalMultiStore> active_store;
    bool store_parked_in_cache = false;

    // Release and trim unparked DeepMetalMultiStore on any normal or exceptional return path.
    struct UnparkedStoreTrimGuard {
      std::shared_ptr<ingine::thermal_multi::DeepMetalMultiStore>* sp = nullptr;
      bool* parked = nullptr;
      ~UnparkedStoreTrimGuard() {
        if (sp && (!parked || !*parked) && *sp) {
          sp->reset();
        }
        trim_glibc_heap();
      }
    } store_trim_guard{&active_store, &store_parked_in_cache};

    const auto tl0 = std::chrono::steady_clock::now();
    if (allow_reuse && impl_->parked_cache && impl_->parked_cache->enabled()) {
      const int exact_max_active = std::max(0, phys_cap - q_tail - thermal_max_new);
      const Qwen38ParkedLookup tlookup = impl_->parked_cache->find_longest_thermal_prefix(
          req_id, ctx_ids, ctx_mask, tcfg.micro_page_tokens, tcfg.n_sinks, static_cast<std::uint8_t>(tcfg.rope_mode),
          geom.hadamard_h256_kv, phys_cap, exact_max_active);
      if (tlookup.entry != nullptr) {
        reused_len = tlookup.entry->tokens.size();
        const bool is_root = tlookup.entry->is_root_prefix;
        thermal_reuse = !tlookup.from_vram
                            ? ingine::model::Reuse::HostParked
                            : (is_root ? ingine::model::Reuse::RootCheckpoint : ingine::model::Reuse::Parked);
        if (tlookup.entry->is_thermal) {
          if (impl_->restore_thermal_checkpoint(sess, *tlookup.entry, tlookup.from_vram)) {
            lookup_reason = tlookup.from_vram ? "thermal_hit_vram_parked" : "thermal_hit_host_parked";
            auto src_store =
                std::static_pointer_cast<ingine::thermal_multi::DeepMetalMultiStore>(tlookup.entry->thermal->store_owner);
            const bool keep_in_cache = is_root || tlookup.entry->is_intermediate;
            if (reused_len == ctx_ids.size()) {
              // Exact context match: borrow read-only without copying or detaching.
              active_store = std::move(src_store);
              store_parked_in_cache = true;
            } else if (keep_in_cache) {
              // Zero-copy shared-page clone so sibling/retried turns keep hitting root & intermediate checkpoints.
              active_store = src_store->clone_shared();
            } else {
              // Proper tip extension: adopt store in-place and immediately free superseded tip's active VRAM buffer.
              // Keep src_store alive until detach succeeds so a failed VRAM release falls back cleanly to clone_shared.
              auto detached = impl_->parked_cache->detach_thermal_store(tlookup.entry);
              if (detached) {
                src_store.reset();
                active_store = std::static_pointer_cast<ingine::thermal_multi::DeepMetalMultiStore>(std::move(detached));
              } else {
                active_store = src_store->clone_shared();
              }
              trim_glibc_heap();
            }
          } else {
            reused_len = 0;
            thermal_reuse = ingine::model::Reuse::None;
            lookup_reason = "host_stage_oom";
          }
        } else {
          // Lossless Dense -> Thermal promotion: dense slots [0..reused_len) are bit-identical to pre-compaction KV.
          if (impl_->restore_parked_checkpoint(sess, *tlookup.entry, tlookup.from_vram)) {
            lookup_reason = tlookup.from_vram ? "thermal_promote_vram_parked" : "thermal_promote_host_parked";
            auto& st = *sess.state_;
            // Build all three thermal slot vectors & store BEFORE flipping thermal_active/active_len
            // so host OOM never publishes mismatched vector bounds.
            std::vector<std::int64_t> slot_logical(reused_len);
            std::vector<std::int64_t> slot_rope(reused_len);
            std::vector<std::int32_t> slot_tokens(ctx_ids.begin(),
                                                  ctx_ids.begin() + static_cast<std::ptrdiff_t>(reused_len));
            for (std::size_t i = 0; i < reused_len; ++i) {
              slot_logical[i] = static_cast<std::int64_t>(i);
              slot_rope[i] = static_cast<std::int64_t>(i);
            }
            auto promoted_store =
                std::make_shared<ingine::thermal_multi::DeepMetalMultiStore>(geom, tcfg.host_ram_cap_bytes);
            if (impl_->cold_payload_tier) promoted_store->set_cold_payload_tier(impl_->cold_payload_tier);
            st.index.reset(req_id);
            st.tip_logits.clear();
            st.index.clear_tip_logits();
            st.tip_hidden_pos = -1;
            st.thermal_slot_logical_pos.swap(slot_logical);
            st.thermal_slot_rope_pos.swap(slot_rope);
            st.thermal_slot_token_ids.swap(slot_tokens);
            st.thermal_active_len = static_cast<int>(reused_len);
            st.thermal_logical_len = static_cast<std::int64_t>(reused_len);
            st.thermal_active = true;
            active_store = std::move(promoted_store);
          } else {
            reused_len = 0;
            thermal_reuse = ingine::model::Reuse::None;
            lookup_reason = "host_stage_oom";
          }
        }
      }
    }
    impl_->last_lookup_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
    if (!active_store) {
      active_store = std::make_shared<ingine::thermal_multi::DeepMetalMultiStore>(geom, tcfg.host_ram_cap_bytes);
      if (impl_->cold_payload_tier) active_store->set_cold_payload_tier(impl_->cold_payload_tier);
    }

    Qwen38ThermalStats tstats;
    std::vector<float> logits;
    const auto tp0 = std::chrono::steady_clock::now();
    if (reused_len < ctx_ids.size()) {
      std::size_t cursor = reused_len;
      struct ThermalCkptStop {
        std::size_t pos = 0;
        bool is_root = false;
        bool is_intermediate = false;
      };
      std::vector<ThermalCkptStop> stops;
      const std::size_t root_pos =
          (can_save_thermal && req.prompt.root_prefix_tokens > 0 &&
           static_cast<std::size_t>(req.prompt.root_prefix_tokens) < ctx_ids.size())
              ? static_cast<std::size_t>(req.prompt.root_prefix_tokens)
              : 0;
      if (can_save_thermal && impl_->parked_cache && impl_->parked_cache->enabled()) {
        if (root_pos > cursor) {
          stops.push_back(ThermalCkptStop{root_pos, true, false});
        }
        // Phase 3: Save up to `thermal_max_intermediate_checkpoints` trailing block-boundary checkpoints
        // (every `thermal_checkpoint_stride` tokens) using zero-copy shared MultiParkedPage clones so
        // Primer -> Turn-1 shared prefixes diverging before the tip hit 97-99% prefix reuse.
        if (impl_->opts.thermal_checkpoint_stride > 0 && impl_->opts.thermal_max_intermediate_checkpoints > 0 &&
            ctx_ids.size() > 1) {
          const std::size_t stride = static_cast<std::size_t>(impl_->opts.thermal_checkpoint_stride);
          const std::size_t max_interm = static_cast<std::size_t>(impl_->opts.thermal_max_intermediate_checkpoints);
          std::size_t boundary = ((ctx_ids.size() - 1) / stride) * stride;
          std::size_t added = 0;
          while (boundary > cursor && added < max_interm) {
            if (boundary != root_pos) {
              stops.push_back(ThermalCkptStop{boundary, false, true});
              ++added;
            }
            if (boundary < stride) break;
            boundary -= stride;
          }
        }
        std::sort(stops.begin(), stops.end(),
                  [](const ThermalCkptStop& a, const ThermalCkptStop& b) { return a.pos < b.pos; });
      }

      for (const auto& stop : stops) {
        if (stop.pos <= cursor || stop.pos >= ctx_ids.size()) continue;
        stream_prefill_thermal(sess, ctx_ids.subspan(cursor, stop.pos - cursor), tcfg, *active_store, tstats,
                               /*reset_first=*/(cursor == 0));
        cursor = stop.pos;
        if (impl_->parked_cache && impl_->parked_cache->enabled()) {
          auto stop_store = active_store->clone_shared();
          const std::span<const std::uint8_t> stop_mask =
              ctx_mask.empty() ? std::span<const std::uint8_t>{} : ctx_mask.subspan(0, stop.pos);
          (void)impl_->park_thermal_checkpoint(sess, req_id, ctx_ids.subspan(0, stop.pos), stop_mask, tcfg,
                                               geom.hadamard_h256_kv, std::move(stop_store), stop.is_root,
                                               stop.is_intermediate, &evictions);
        }
      }
      stream_prefill_thermal(sess, ctx_ids.subspan(cursor), tcfg, *active_store, tstats,
                             /*reset_first=*/(cursor == 0));
      if (can_save_thermal && impl_->parked_cache && impl_->parked_cache->enabled()) {
        store_parked_in_cache =
            impl_->park_thermal_checkpoint(sess, req_id, ctx_ids, ctx_mask, tcfg, geom.hadamard_h256_kv, active_store,
                                           /*is_root_prefix=*/false, /*is_intermediate=*/false, &evictions);
      }
    } else {
      if (reused_len == 0 && ctx_ids.empty()) {
        sess.reset();
        auto& st = *sess.state_;
        st.thermal_active = true;
        st.thermal_active_len = 0;
        st.thermal_logical_len = 0;
        st.thermal_slot_logical_pos.clear();
        st.thermal_slot_rope_pos.clear();
        st.thermal_slot_token_ids.clear();
      }
      tstats.logical_tokens_streamed = sess.state_->thermal_logical_len;
      tstats.active_vram_tokens = sess.state_->thermal_active_len;
      tstats.parked_ram_tokens = active_store->total_parked_tokens();
      tstats.parked_ram_bytes = active_store->used_ram_bytes();
    }
    impl_->thermal_rehydrate_and_prefill_query(sess, qry_ids, thermal_max_new, tcfg, *active_store, logits, tstats);
    stats.prefill_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
    stats.reuse = thermal_reuse;
    stats.reused_tokens = static_cast<int>(reused_len);
    stats.restored_bytes = (reused_len > 0) ? sess.last_restore_bytes() : 0ull;
    stats.restore_seconds = (reused_len > 0) ? sess.last_restore_seconds() : 0.0;
    stats.cache_evictions = evictions;
    stats.kv_mode = "thermal-q4";
    stats.elastic_compactions = tstats.compactions;
    stats.elastic_parked_ram_bytes = tstats.parked_ram_bytes;
    impl_->last_lookup = ingine::model::SessionLookupResult{reused_len > 0, reused_len, thermal_reuse, lookup_reason};
    if (on_prefill) on_prefill(stats);

    std::int32_t next_tok = select_token(logits, 0);
    if (on_step_logits) {
      on_step_logits(ingine::model::LogitStep{static_cast<int>(S) - 1, logits});
    }

    auto& st = *sess.state_;
    ingine::model::StopChannelTracker stop_tracker(sampling.stop_channel);
    stop_tracker.prime(req.prompt.ids);
    ingine::model::LoopDetectorConfig loop_cfg = sampling.loop_guard;
    loop_cfg.backend_supports_ban = false;
    loop_cfg.backend_supports_rollback = false;
    ingine::model::ExactTokenLoopDetector loop_det(loop_cfg);
    auto check_loop = [&](std::int32_t tok) -> bool {
      if (!loop_cfg.enabled()) return false;
      const auto dec = loop_det.push(tok, ingine::model::LoopTokenContext{stop_tracker.in_thinking(), false, false});
      if (!dec.triggered) return false;
      ++stats.loop_events;
      stats.loop_witness = dec.witness;
      stats.loop_bans_applied = loop_det.bans_applied();
      stats.loop_rollbacks_applied = loop_det.rollbacks_applied();
      if (dec.should_stop) {
        stats.stopped_by_loop = true;
        return true;
      }
      return false;
    };
    const auto td0 = std::chrono::steady_clock::now();
    for (int i = 0; i < thermal_max_new; ++i) {
      const std::int32_t emit = next_tok;
      if (sampling.logit_masker) sampling.logit_masker->advance(emit);
      stats.generated_tokens = i + 1;
      const std::array<std::int32_t, 1> one = {emit};
      const bool cont = on_tokens ? on_tokens(one) : true;
      const bool stopped = stop_tracker.should_stop(emit, stop_ids) || check_loop(emit);
      if (i + 1 == thermal_max_new || stopped || !cont) break;
      impl_->decode_single_tok[0] = emit;
      const int phys_pos = st.thermal_active_len;
      const std::int64_t rope_pos = (tcfg.rope_mode == ingine::thermal_multi::SparseRopeMode::CompactSlotPos)
                                        ? static_cast<std::int64_t>(phys_pos)
                                        : st.thermal_logical_len;
      Impl::ensure_thermal_slot_capacity(st, 1u);
      struct ThermalGenStepGuard {
        Impl* impl = nullptr;
        Qwen38DenseSession::StateImpl* st = nullptr;
        bool armed = true;
        ~ThermalGenStepGuard() {
          if (!armed || !st) return;
          if (impl) (void)impl->try_sync_compute_stream_noexcept();
          st->needs_reset = true;
          st->thermal_active = false;
          st->thermal_active_len = 0;
          st->thermal_logical_len = 0;
          st->thermal_slot_logical_pos.clear();
          st->thermal_slot_rope_pos.clear();
          st->thermal_slot_token_ids.clear();
          st->tip_logits.clear();
          st->tip_hidden_pos = -1;
          st->index.clear_tip_logits();
        }
      } step_guard{impl_.get(), &st, true};
      impl_->forward_chunk_thermal(sess, impl_->decode_single_tok, phys_pos, rope_pos, true, &logits, nullptr, 0);
      st.thermal_slot_logical_pos.push_back(st.thermal_logical_len);
      st.thermal_slot_rope_pos.push_back(rope_pos);
      st.thermal_slot_token_ids.push_back(emit);
      st.thermal_active_len += 1;
      st.thermal_logical_len += 1;
      step_guard.armed = false;
      next_tok = select_token(logits, i + 1);
      if (on_step_logits) {
        on_step_logits(ingine::model::LogitStep{static_cast<int>(st.thermal_logical_len) - 1, logits});
      }
    }
    stats.decode_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
    return stats;
  }
  eff_max_new = std::max(1, std::min(eff_max_new, impl_->opts.max_ctx - static_cast<int>(S)));
  const auto tl0 = std::chrono::steady_clock::now();
  const ingine::model::SessionLookupQuery lquery{req_id, req.prompt.ids, req.token_mask, req.prompt.images,
                                                 allow_reuse};
  ingine::model::SessionLookupResult live_lookup =
      sess.state_->thermal_active
          ? ingine::model::SessionLookupResult{false, 0, ingine::model::Reuse::None, "session_in_thermal_mode"}
          : ingine::model::lookup_session_prefix(sess, lquery);
  Qwen38ParkedLookup parked_lookup{};
  if (allow_reuse && impl_->parked_cache && impl_->parked_cache->enabled()) {
    parked_lookup = impl_->parked_cache->find_longest_prefix(req_id, req.prompt.ids, req.token_mask);
  }
  const std::size_t live_len = live_lookup.hit ? live_lookup.reused_tokens : 0;
  std::size_t parked_len = (parked_lookup.entry != nullptr) ? parked_lookup.entry->tokens.size() : 0;
  if (parked_lookup.entry != nullptr && parked_len == S) {
    const bool parked_tip_ok = parked_lookup.entry->has_tip_logits &&
                               parked_lookup.entry->tip_logits_pos == static_cast<int>(S) - 1 &&
                               parked_lookup.entry->tip_logits.size() == static_cast<std::size_t>(V);
    if (!parked_tip_ok) {
      parked_lookup = Qwen38ParkedLookup{};
      parked_len = 0;
      if (S > 1 && impl_->parked_cache) {
        parked_lookup = impl_->parked_cache->find_longest_prefix(
            req_id, req.prompt.ids.subspan(0, S - 1),
            req.token_mask.empty() ? std::span<const std::uint8_t>{} : req.token_mask.subspan(0, S - 1));
        parked_len = (parked_lookup.entry != nullptr) ? parked_lookup.entry->tokens.size() : 0;
      }
    }
  }

  ingine::model::SessionLookupResult lookup{};
  bool restored_from_parked = false;
  const bool prefer_parked =
      (parked_lookup.entry != nullptr) &&
      (parked_len > live_len ||
       (parked_len == live_len && parked_len > 0 && parked_lookup.from_vram &&
        live_lookup.reuse != ingine::model::Reuse::Extend));
  if (prefer_parked && impl_->restore_parked_checkpoint(sess, *parked_lookup.entry, parked_lookup.from_vram)) {
    restored_from_parked = true;
    const ingine::model::Reuse parked_reuse =
        !parked_lookup.from_vram
            ? ingine::model::Reuse::HostParked
            : (parked_lookup.entry->is_root_prefix ? ingine::model::Reuse::RootCheckpoint
                                                   : ingine::model::Reuse::Parked);
    lookup = ingine::model::SessionLookupResult{
        true, parked_len, parked_reuse,
        parked_lookup.from_vram ? "hit_vram_parked" : "hit_host_parked"};
  } else if (live_lookup.hit) {
    if (sess.try_restore_prefix(live_lookup.reused_tokens)) {
      lookup = live_lookup;
    } else {
      lookup = ingine::model::SessionLookupResult{false, 0, ingine::model::Reuse::None, "restore_failed"};
    }
  } else {
    lookup = live_lookup;
  }
  impl_->last_lookup_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();

  if (lookup.hit && !restored_from_parked && lookup.reused_tokens == S) {
    const bool tip_ok = impl_->materialize_tip_logits_if_needed(sess, static_cast<int>(S) - 1);
    if (!tip_ok) {
      const std::size_t prev = (S > 1) ? sess.restorable_prefix_len(S - 1) : 0;
      if (prev > 0 && sess.try_restore_prefix(prev)) {
        lookup.reused_tokens = prev;
        lookup.reuse = ingine::model::Reuse::Checkpoint;
        lookup.reason = "exact_checkpoint_match";
      } else {
        lookup = ingine::model::SessionLookupResult{false, 0, ingine::model::Reuse::None, "tip_logits_unavailable"};
      }
    }
  }

  impl_->last_lookup = lookup;
  if (!lookup.hit) {
    sess.reset();
    ingine::model::BackendStateIdentity sess_id = req_id;
    if (!allow_reuse) {
      sess_id.checkpoint.verification_level = ingine::model::VerificationLevel::Unverified;
    }
    sess.state_->index.set_identity(std::move(sess_id));
    stats.restored_bytes = 0ull;
    stats.restore_seconds = 0.0;
  } else if (lookup.reuse == ingine::model::Reuse::Checkpoint || lookup.reuse == ingine::model::Reuse::Parked ||
             lookup.reuse == ingine::model::Reuse::RootCheckpoint ||
             lookup.reuse == ingine::model::Reuse::HostParked) {
    stats.restored_bytes = sess.last_restore_bytes();
    stats.restore_seconds = sess.last_restore_seconds();
  } else {
    stats.restored_bytes = 0ull;
    stats.restore_seconds = 0.0;
  }

  stats.reuse = lookup.reuse;
  stats.reused_tokens = static_cast<int>(lookup.reused_tokens);
  stats.kv_mode = "dense";

  std::int32_t next_tok = 0;
  double pf_ms = 0.0;
  int evictions = 0;
  const bool can_save_ckpt = allow_reuse && req_id.is_reusable_with(req_id);
  const std::size_t root_pos =
      (can_save_ckpt && req.prompt.root_prefix_tokens > 0 &&
       static_cast<std::size_t>(req.prompt.root_prefix_tokens) < S)
          ? static_cast<std::size_t>(req.prompt.root_prefix_tokens)
          : 0;
  // Clean-room pre-<think> (plen - 1 / pre-opener) dual-snapshot stop for drop_thinking multi-turn reuse,
  // informed conceptually by tobi/dgx-station-autoresearch (docs/knowledge/; unlicensed — zero source code copied).
  const int explicit_pre_think =
      can_save_ckpt ? ingine::model::validate_pre_think_prefix_tokens(req.prompt.ids, {},
                                                                      req.prompt.pre_think_prefix_tokens)
                    : 0;
  const std::size_t pre_suffix_pos =
      (explicit_pre_think > 0)
          ? static_cast<std::size_t>(explicit_pre_think)
          : ((can_save_ckpt && impl_->opts.pre_suffix_checkpoint) ? find_qwen35_pre_suffix_checkpoint(req.prompt.ids)
                                                                  : 0);

  // Build strictly increasing interior checkpoint stops (root prefix, pre-suffix) in (reused_tokens, S).
  std::vector<std::pair<std::size_t, bool>> interior_stops;
  if (root_pos > lookup.reused_tokens && root_pos < S) {
    interior_stops.emplace_back(root_pos, true);
  }
  if (pre_suffix_pos > lookup.reused_tokens && pre_suffix_pos < S) {
    if (interior_stops.empty() || interior_stops.front().first != pre_suffix_pos) {
      interior_stops.emplace_back(pre_suffix_pos, false);
    }
  }
  std::sort(interior_stops.begin(), interior_stops.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });

  if (lookup.reused_tokens == S) {
    next_tok = select_token(sess.state_->tip_logits, 0);
  } else {
    std::size_t cursor = lookup.reused_tokens;
    for (const auto& [stop_pos, is_root] : interior_stops) {
      if (stop_pos <= cursor) continue;
      const std::size_t seg_len = stop_pos - cursor;
      const std::span<const std::int32_t> seg_ids = req.prompt.ids.subspan(cursor, seg_len);
      const std::span<const std::uint8_t> seg_mask =
          req.token_mask.empty() ? std::span<const std::uint8_t>{} : req.token_mask.subspan(cursor, seg_len);
      impl_->forward_range(sess, seg_ids, {}, true, {}, &pf_ms, seg_mask, false);
      evictions += sess.save_checkpoint();
      (void)impl_->park_session_checkpoint(sess, is_root, &evictions);
      cursor = stop_pos;
    }
    const std::span<const std::int32_t> tail_ids = req.prompt.ids.subspan(cursor);
    const std::span<const std::uint8_t> tail_mask =
        req.token_mask.empty() ? std::span<const std::uint8_t>{} : req.token_mask.subspan(cursor);
    const std::array<int, 1> last_cap = {static_cast<int>(S) - 1};
    impl_->forward_range(sess, tail_ids, last_cap, true,
                         [&](const ingine::model::LogitStep& st) { next_tok = select_token(st.logits, 0); }, &pf_ms,
                         tail_mask, true);
  }

  if (can_save_ckpt) {
    evictions += sess.save_checkpoint();
    const bool has_same_turn_anchor = (pre_suffix_pos > 0 && pre_suffix_pos < S);
    const std::span<const std::uint8_t> anchor_mask =
        req.token_mask.empty() ? std::span<const std::uint8_t>{} : req.token_mask.subspan(0, pre_suffix_pos);
    const bool anchor_parked =
        has_same_turn_anchor && impl_->parked_cache &&
        impl_->parked_cache->contains_exact(req_id, req.prompt.ids.subspan(0, pre_suffix_pos), anchor_mask);
    const bool pre_suffix_covers_tip = anchor_parked && ((S - pre_suffix_pos) <= 16u);
    if (!pre_suffix_covers_tip || S < 4096u) {
      (void)impl_->park_session_checkpoint(sess, /*is_root_prefix=*/false, &evictions, /*is_intermediate=*/false,
                                           /*supersede_ancestors=*/!has_same_turn_anchor);
    }
  }
  stats.cache_evictions = evictions;
  stats.prefill_seconds = pf_ms / 1000.0;
  if (on_prefill) on_prefill(stats);

  if (on_step_logits) {
    on_step_logits(ingine::model::LogitStep{static_cast<int>(S) - 1, sess.state_->tip_logits});
  }

  ingine::model::StopChannelTracker stop_tracker(sampling.stop_channel);
  stop_tracker.prime(req.prompt.ids);
  ingine::model::LoopDetectorConfig loop_cfg = sampling.loop_guard;
  loop_cfg.backend_supports_ban = false;
  loop_cfg.backend_supports_rollback = false;
  ingine::model::ExactTokenLoopDetector loop_det(loop_cfg);
  auto check_loop = [&](std::int32_t tok) -> bool {
    if (!loop_cfg.enabled()) return false;
    const auto dec = loop_det.push(tok, ingine::model::LoopTokenContext{stop_tracker.in_thinking(), false, false});
    if (!dec.triggered) return false;
    ++stats.loop_events;
    stats.loop_witness = dec.witness;
    stats.loop_bans_applied = loop_det.bans_applied();
    stats.loop_rollbacks_applied = loop_det.rollbacks_applied();
    if (dec.should_stop) {
      stats.stopped_by_loop = true;
      return true;
    }
    return false;
  };
  const auto td0 = std::chrono::steady_clock::now();
  const auto pack_ring = ngram_corpus_ring();
  const std::string pack_tok_sha = ngram_corpus_tokenizer_sha256();
  const auto eff_corpus_ring = sampling.ngram_corpus_ring ? sampling.ngram_corpus_ring : pack_ring;
  const std::string eff_tok_sha = sampling.ngram_corpus_ring ? sampling.ngram_tokenizer_sha256 : pack_tok_sha;

  ingine::model::NgramDraftConfig nd_cfg = impl_->opts.ngram_draft;
  if (sampling.ngram_draft_policy.has_value()) {
    nd_cfg.policy = *sampling.ngram_draft_policy;
  } else if (pack_ring != nullptr && !sampling.disable_ngram_draft &&
             nd_cfg.policy == ingine::model::NgramDraftPolicy::ForceOff) {
    nd_cfg.policy = ingine::model::NgramDraftPolicy::Auto;
  }
  const bool masker_blocks_ngram = (sampling.logit_masker != nullptr) && !sampling.logit_masker->allows_ngram_draft();
  const bool greedy_sampling = (sampling.temperature <= 0.0f || sampling.top_k == 1);
  const bool use_telescoping_collar =
      impl_->opts.phase1_telescoping_collar.enabled && !sampling.disable_ngram_draft && !masker_blocks_ngram &&
      !on_step_logits && greedy_sampling && !(sampling.logprobs && sampling.on_logprob) && sampling.forced.empty() &&
      impl_->opts.prefill_chunk >= 13;
  const bool use_ngram_draft = !use_telescoping_collar && nd_cfg.enabled() && !sampling.disable_ngram_draft &&
                               !masker_blocks_ngram && !on_step_logits &&
                               impl_->opts.prefill_chunk >= (1 + ingine::model::kNgramDraftMaxGamma);
  ingine::model::SuffixNgramDrafter drafter(use_ngram_draft ? nd_cfg : ingine::model::NgramDraftConfig{},
                                            eff_corpus_ring, eff_tok_sha, sampling.dual_polarity_state_hash);
  if (use_ngram_draft && pack_ring && eff_corpus_ring.get() != pack_ring.get()) {
    drafter.set_pack_corpus(pack_ring, pack_tok_sha);
  }
  ingine::phase1::TelescopingSpecCollarConfig tcollar_cfg = impl_->opts.phase1_telescoping_collar;
  if (use_telescoping_collar && manifest().config.num_linear_layers > 0 && manifest().config.num_full_layers > 0) {
    tcollar_cfg.is_3to1_hybrid_arch = true;
  }
  ingine::phase1::TelescopingSeedSpreaderSpecCollar tcollar(
      use_telescoping_collar ? tcollar_cfg : ingine::phase1::TelescopingSpecCollarConfig{});
  std::vector<std::int32_t> collar_history;
  if (use_telescoping_collar) {
    collar_history.assign(req.prompt.ids.begin(), req.prompt.ids.end());
  }
  bool has_t1_baseline = false;
  if (use_ngram_draft) {
    drafter.prime(req.prompt.ids);
    if (impl_->last_t1_decode_us > 0.0) {
      drafter.record_one_token_time_us(impl_->last_t1_decode_us);
      has_t1_baseline = true;
    }
  }

  auto save_verify_snap = [&]() {
    auto& st = *sess.state_;
    auto& vs = st.verify_snap;
    vs.valid = false;
    impl_->ctx.bind_to_current_thread();
    const std::size_t snap_tc = st.index.committed_tokens().size();
    if (vs.conv_states.size() != st.conv_states.size()) vs.conv_states.resize(st.conv_states.size());
    for (std::size_t li = 0; li < st.conv_states.size(); ++li) {
      if (st.conv_states[li].count == 0) continue;
      if (vs.conv_states[li].count != st.conv_states[li].count &&
          !vs.conv_states[li].try_allocate(st.conv_states[li].count)) {
        throw std::runtime_error("save_verify_snap conv state VRAM allocation failed");
      }
      const cudaError_t err = cudaMemcpyAsync(vs.conv_states[li].ptr, st.conv_states[li].ptr,
                                              st.conv_states[li].count * sizeof(float), cudaMemcpyDeviceToDevice,
                                              impl_->ctx.stream);
      if (err != cudaSuccess) {
        (void)cudaGetLastError();
        throw std::runtime_error(std::string("save_verify_snap conv D2D failed: ") + cudaGetErrorString(err));
      }
    }
    if (vs.rec_states.size() != st.rec_states.size()) vs.rec_states.resize(st.rec_states.size());
    for (std::size_t li = 0; li < st.rec_states.size(); ++li) {
      if (st.rec_states[li].count == 0) continue;
      if (vs.rec_states[li].count != st.rec_states[li].count &&
          !vs.rec_states[li].try_allocate(st.rec_states[li].count)) {
        throw std::runtime_error("save_verify_snap rec state VRAM allocation failed");
      }
      const cudaError_t err = cudaMemcpyAsync(vs.rec_states[li].ptr, st.rec_states[li].ptr,
                                              st.rec_states[li].count * sizeof(float), cudaMemcpyDeviceToDevice,
                                              impl_->ctx.stream);
      if (err != cudaSuccess) {
        (void)cudaGetLastError();
        throw std::runtime_error(std::string("save_verify_snap rec D2D failed: ") + cudaGetErrorString(err));
      }
    }
    auto qsa_stage = std::make_shared<std::vector<std::vector<float>>>();
    if (!st.qsa_states.empty()) {
      qsa_stage->resize(st.qsa_states.size());
      for (std::size_t qi = 0; qi < st.qsa_states.size(); ++qi) {
        const std::size_t tf = st.qsa_states[qi]->tail_floats();
        if (tf > 0) (*qsa_stage)[qi].resize(tf);
      }
      impl_->retain_host_buf_before_async(qsa_stage);
    }
    struct VerifySnapDrainGuard {
      Impl* impl = nullptr;
      bool armed = false;
      ~VerifySnapDrainGuard() {
        if (!armed || !impl) return;
        (void)impl->try_sync_compute_stream_noexcept();
      }
    } snap_drain{impl_.get(), false};
    for (std::size_t qi = 0; qi < st.qsa_states.size(); ++qi) {
      auto& dst_tail = (*qsa_stage)[qi];
      if (!dst_tail.empty()) {
        snap_drain.armed = true;
        const cudaError_t err =
            st.qsa_states[qi]->enqueue_save_tail_to_host_checked(dst_tail.data(), dst_tail.size(), impl_->ctx.stream);
        if (err != cudaSuccess) {
          throw std::runtime_error(std::string("save_verify_snap qsa tail D2H failed: ") + cudaGetErrorString(err));
        }
      }
    }
    if (!impl_->try_sync_compute_stream_noexcept()) {
      throw std::runtime_error("save_verify_snap sync failed");
    }
    snap_drain.armed = false;
    vs.qsa_tails = !st.qsa_states.empty() ? std::move(qsa_stage) : nullptr;
    vs.token_count = snap_tc;
    vs.valid = true;
  };

  auto restore_verify_snap = [&]() {
    auto& st = *sess.state_;
    auto& vs = st.verify_snap;
    if (!vs.valid) return;
    const std::size_t old_tc = st.index.committed_tokens().size();
    const std::size_t new_tc = vs.token_count;
    const std::shared_ptr<std::vector<std::vector<float>>> qsa_ref = vs.qsa_tails;
    if (!st.qsa_states.empty() && qsa_ref && qsa_ref->size() == st.qsa_states.size()) {
      impl_->retain_host_buf_before_async(qsa_ref);
    }
    struct VerifyRestoreGuard {
      Impl* impl = nullptr;
      Qwen38DenseSession::StateImpl* st = nullptr;
      bool armed = true;
      ~VerifyRestoreGuard() {
        if (!armed || !st) return;
        if (impl) (void)impl->try_sync_compute_stream_noexcept();
        st->needs_reset = true;
        st->tip_logits.clear();
        st->tip_hidden_pos = -1;
        st->verify_snap.valid = false;
        st->verify_snap.token_count = 0;
        st->index.reset(ingine::model::BackendStateIdentity{});
      }
    } vr_guard{impl_.get(), &st, true};
    impl_->ctx.bind_to_current_thread();
    auto checked_d2d = [&](void* dst, const void* src, std::size_t nbytes, const char* what) {
      const cudaError_t err = cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyDeviceToDevice, impl_->ctx.stream);
      if (err != cudaSuccess) {
        (void)cudaGetLastError();
        throw std::runtime_error(std::string("restore_verify_snap ") + what + ": " + cudaGetErrorString(err));
      }
    };
    auto checked_memset = [&](void* dst, std::size_t nbytes, const char* what) {
      const cudaError_t err = cudaMemsetAsync(dst, 0, nbytes, impl_->ctx.stream);
      if (err != cudaSuccess) {
        (void)cudaGetLastError();
        throw std::runtime_error(std::string("restore_verify_snap ") + what + ": " + cudaGetErrorString(err));
      }
    };
    for (std::size_t li = 0; li < st.conv_states.size() && li < vs.conv_states.size(); ++li) {
      if (st.conv_states[li].count > 0 && vs.conv_states[li].count == st.conv_states[li].count) {
        checked_d2d(st.conv_states[li].ptr, vs.conv_states[li].ptr,
                    st.conv_states[li].count * sizeof(float), "conv D2D");
      }
    }
    for (std::size_t li = 0; li < st.rec_states.size() && li < vs.rec_states.size(); ++li) {
      if (st.rec_states[li].count > 0 && vs.rec_states[li].count == st.rec_states[li].count) {
        checked_d2d(st.rec_states[li].ptr, vs.rec_states[li].ptr,
                    st.rec_states[li].count * sizeof(float), "rec D2D");
      }
    }
    if (old_tc > new_tc) {
      const std::size_t tail_tokens = old_tc - new_tc;
      const std::size_t kv_off_elems = new_tc * st.kv_stride_elems;
      const std::size_t kv_elem_bytes = st.kv_is_fp8 ? 1u : sizeof(__nv_bfloat16);
      const std::size_t kv_clr_bytes = tail_tokens * st.kv_stride_elems * kv_elem_bytes;
      if (kv_clr_bytes > 0) {
        if (st.kv_is_fp8) {
          for (auto& b : st.k_caches_fp8) checked_memset(b.ptr + kv_off_elems, kv_clr_bytes, "k_fp8 memset");
          for (auto& b : st.v_caches_fp8) checked_memset(b.ptr + kv_off_elems, kv_clr_bytes, "v_fp8 memset");
        } else {
          for (auto& b : st.k_caches) checked_memset(b.ptr + kv_off_elems, kv_clr_bytes, "k_bf16 memset");
          for (auto& b : st.v_caches) checked_memset(b.ptr + kv_off_elems, kv_clr_bytes, "v_bf16 memset");
        }
      }
    }
    if (!st.qsa_states.empty() && qsa_ref && qsa_ref->size() == st.qsa_states.size()) {
      for (std::size_t fi = 0; fi < st.qsa_states.size(); ++fi) {
        st.qsa_states[fi]->truncate(static_cast<int>(new_tc), (*qsa_ref)[fi], impl_->ctx.stream);
      }
    }
    if (!impl_->try_sync_compute_stream_noexcept()) {
      throw std::runtime_error("restore_verify_snap stream sync failed");
    }
    st.index.truncate_committed(new_tc);
    (void)st.index.prune_above(new_tc);
    st.checkpoints.erase(
        std::remove_if(st.checkpoints.begin(), st.checkpoints.end(),
                       [&](const SavedCheckpoint& ck) { return ck.token_count > new_tc; }),
        st.checkpoints.end());
    st.tip_logits.clear();
    st.tip_hidden_pos = -1;
    vr_guard.armed = false;
  };

  constexpr int kMaxSpecDraftGamma = 12;
  std::array<std::int32_t, kMaxSpecDraftGamma> draft_buf{};
  ingine::phase1::TelescopingDraftProposal tcollar_prop{};
  std::vector<std::int32_t> verify_in;
  std::vector<std::uint8_t> verify_mask;
  std::vector<int> verify_caps;
  std::vector<float> verify_logits;

  int step = 0;
  bool have_anchor = false;
  std::int32_t anchor_tok = 0;

  while (step < eff_max_new) {
    if (!have_anchor) {
      anchor_tok = next_tok;
      if (sampling.logit_masker) sampling.logit_masker->advance(anchor_tok);
      ++step;
      stats.generated_tokens = step;
      const std::array<std::int32_t, 1> one = {anchor_tok};
      const bool cont = on_tokens ? on_tokens(one) : true;
      const bool stopped = stop_tracker.should_stop(anchor_tok, stop_ids) || check_loop(anchor_tok);
      if (step >= eff_max_new || stopped || !cont) break;
      if (use_ngram_draft) drafter.append(anchor_tok);
      if (use_telescoping_collar) collar_history.push_back(anchor_tok);
      have_anchor = true;
    }

    const int remaining = eff_max_new - step;
    const int ctx_room = impl_->opts.max_ctx - static_cast<int>(sess.committed_tokens().size());
    int k = 0;
    if (use_telescoping_collar && remaining >= 2 && ctx_room >= 2) {
      const int max_k = std::min({remaining - 1, ctx_room - 1, kMaxSpecDraftGamma});
      tcollar_prop = tcollar.propose(collar_history);
      if (static_cast<int>(tcollar_prop.draft_tokens.size()) > max_k) {
        tcollar_prop.draft_tokens.resize(static_cast<std::size_t>(max_k));
        tcollar_prop.rung_k = max_k;
      }
      k = static_cast<int>(tcollar_prop.draft_tokens.size());
      for (int j = 0; j < k; ++j) draft_buf[static_cast<std::size_t>(j)] = tcollar_prop.draft_tokens[static_cast<std::size_t>(j)];
    } else if (use_ngram_draft && remaining >= 2 && ctx_room >= 2) {
      const int max_k = std::min({remaining - 1, ctx_room - 1, ingine::model::kNgramDraftMaxGamma});
      k = drafter.propose(max_k, std::span<std::int32_t>(draft_buf.data(), ingine::model::kNgramDraftMaxGamma),
                          /*active_concurrency=*/1);
    }

    if (k <= 0) {
      // Zero-throwaway miss bypass: standard 1-token decode with zero snapshots or rollbacks.
      const auto t_one0 = std::chrono::steady_clock::now();
      impl_->decode_single_tok[0] = anchor_tok;
      const std::array<std::uint8_t, 1> decode_mask_arr = {1u};
      const std::span<const std::uint8_t> decode_mask = sess.committed_token_mask().empty()
                                                            ? std::span<const std::uint8_t>{}
                                                            : std::span<const std::uint8_t>(decode_mask_arr);
      const std::array<int, 1> cur_cap = {static_cast<int>(sess.committed_tokens().size())};
      impl_->forward_range(sess, impl_->decode_single_tok, cur_cap, false,
                           [&](const ingine::model::LogitStep& st) {
                             next_tok = select_token(st.logits, step);
                             if (on_step_logits) on_step_logits(st);
                           },
                           nullptr, decode_mask);
      const double t1_us = std::max(
          1.0, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_one0).count());
      impl_->last_t1_decode_us =
          (impl_->last_t1_decode_us > 0.0) ? (0.75 * impl_->last_t1_decode_us + 0.25 * t1_us) : t1_us;
      if (use_ngram_draft) {
        drafter.record_one_token_time_us(t1_us);
        has_t1_baseline = true;
      }
      have_anchor = false;
      continue;
    }

    const std::size_t pos_before = sess.committed_tokens().size();
    auto ensure_step_snaps = [&](int need_slots) -> bool {
      auto& st = *sess.state_;
      auto& vs = st.verify_snap;
      if (!st.qsa_states.empty() || vs.step_snaps_failed || need_slots <= 0) return false;
      if (vs.step_snap_slots >= need_slots) return true;
      const int alloc_slots = std::max(
          need_slots, use_telescoping_collar ? kMaxSpecDraftGamma : std::min(nd_cfg.gamma, ingine::model::kNgramDraftMaxGamma));
      std::size_t need_bytes = 0;
      for (const auto& b : st.conv_states) need_bytes += static_cast<std::size_t>(alloc_slots) * b.count * sizeof(float);
      for (const auto& b : st.rec_states) need_bytes += static_cast<std::size_t>(alloc_slots) * b.count * sizeof(float);
      impl_->ctx.bind_to_current_thread();
      std::size_t free_b = 0;
      std::size_t total_b = 0;
      if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < need_bytes + (512ULL << 20)) {
        vs.step_snaps_failed = true;
        return false;
      }
      vs.step_conv_snaps.resize(st.conv_states.size());
      vs.step_rec_snaps.resize(st.rec_states.size());
      for (std::size_t li = 0; li < st.conv_states.size(); ++li) {
        vs.step_conv_snaps[li].allocate(static_cast<std::size_t>(alloc_slots) * st.conv_states[li].count);
      }
      for (std::size_t li = 0; li < st.rec_states.size(); ++li) {
        vs.step_rec_snaps[li].allocate(static_cast<std::size_t>(alloc_slots) * st.rec_states[li].count);
      }
      vs.step_snap_slots = alloc_slots;
      return true;
    };
    auto restore_step_snap = [&](int snap_idx, std::size_t new_tc) {
      auto& st = *sess.state_;
      auto& vs = st.verify_snap;
      struct StepRestoreGuard {
        Impl* impl = nullptr;
        Qwen38DenseSession::StateImpl* st = nullptr;
        bool armed = true;
        ~StepRestoreGuard() {
          if (!armed || !st) return;
          if (impl) (void)impl->try_sync_compute_stream_noexcept();
          st->needs_reset = true;
          st->tip_logits.clear();
          st->tip_hidden_pos = -1;
          st->verify_snap.valid = false;
          st->verify_snap.token_count = 0;
          st->index.reset(ingine::model::BackendStateIdentity{});
        }
      } sr_guard{impl_.get(), &st, true};
      impl_->ctx.bind_to_current_thread();
      for (std::size_t li = 0; li < st.conv_states.size() && li < vs.step_conv_snaps.size(); ++li) {
        const std::size_t n_el = st.conv_states[li].count;
        const cudaError_t err = cudaMemcpyAsync(
            st.conv_states[li].ptr, vs.step_conv_snaps[li].ptr + static_cast<std::size_t>(snap_idx) * n_el,
            n_el * sizeof(float), cudaMemcpyDeviceToDevice, impl_->ctx.stream);
        if (err != cudaSuccess) {
          (void)cudaGetLastError();
          throw std::runtime_error(std::string("restore_step_snap conv D2D failed: ") + cudaGetErrorString(err));
        }
      }
      for (std::size_t li = 0; li < st.rec_states.size() && li < vs.step_rec_snaps.size(); ++li) {
        const std::size_t n_el = st.rec_states[li].count;
        const cudaError_t err = cudaMemcpyAsync(
            st.rec_states[li].ptr, vs.step_rec_snaps[li].ptr + static_cast<std::size_t>(snap_idx) * n_el,
            n_el * sizeof(float), cudaMemcpyDeviceToDevice, impl_->ctx.stream);
        if (err != cudaSuccess) {
          (void)cudaGetLastError();
          throw std::runtime_error(std::string("restore_step_snap rec D2D failed: ") + cudaGetErrorString(err));
        }
      }
      if (!impl_->try_sync_compute_stream_noexcept()) {
        throw std::runtime_error("restore_step_snap stream sync failed");
      }
      st.index.truncate_committed(new_tc);
      (void)st.index.prune_above(new_tc);
      st.checkpoints.erase(
          std::remove_if(st.checkpoints.begin(), st.checkpoints.end(),
                         [&](const SavedCheckpoint& ck) { return ck.token_count > new_tc; }),
          st.checkpoints.end());
      st.tip_logits.clear();
      st.tip_hidden_pos = -1;
      sr_guard.armed = false;
    };

    const auto t_ver0 = std::chrono::steady_clock::now();
    const bool use_step_snaps = ensure_step_snaps(k);
    if (!use_step_snaps) {
      save_verify_snap();
    }
    const int W = 1 + k;
    verify_in.resize(static_cast<std::size_t>(W));
    verify_in[0] = anchor_tok;
    for (int j = 0; j < k; ++j) verify_in[static_cast<std::size_t>(1 + j)] = draft_buf[static_cast<std::size_t>(j)];
    verify_caps.resize(static_cast<std::size_t>(W));
    for (int j = 0; j < W; ++j) verify_caps[static_cast<std::size_t>(j)] = static_cast<int>(pos_before) + j;
    const bool has_mask = !sess.committed_token_mask().empty();
    if (has_mask) verify_mask.assign(static_cast<std::size_t>(W), 1u);
    const std::span<const std::uint8_t> vmask =
        has_mask ? std::span<const std::uint8_t>(verify_mask) : std::span<const std::uint8_t>{};

    verify_logits.resize(static_cast<std::size_t>(W) * static_cast<std::size_t>(V));
    // Guard the entire speculative verification transaction from tentative forward through callbacks
    // and rollback/replay so any exception (including on_logprob/on_tokens) never leaves rejected draft
    // tokens committed with needs_reset == false.
    struct SpecRoundGuard {
      Impl* impl = nullptr;
      Qwen38DenseSession::StateImpl* st = nullptr;
      bool armed = true;
      ~SpecRoundGuard() {
        if (!armed || !st) return;
        if (impl) (void)impl->try_sync_compute_stream_noexcept();
        st->needs_reset = true;
        st->tip_logits.clear();
        st->tip_hidden_pos = -1;
        st->verify_snap.valid = false;
        st->verify_snap.token_count = 0;
        st->index.reset(ingine::model::BackendStateIdentity{});
      }
    } spec_round_guard{impl_.get(), sess.state_.get(), true};
    impl_->forward_range(
        sess, verify_in, verify_caps, true,
        [&](const ingine::model::LogitStep& st) {
          const int row = st.position - static_cast<int>(pos_before);
          if (row >= 0 && row < W) {
            std::memcpy(verify_logits.data() + static_cast<std::size_t>(row) * static_cast<std::size_t>(V),
                        st.logits.data(), static_cast<std::size_t>(V) * sizeof(float));
          }
        },
        nullptr, vmask, /*capture_tip_logits=*/false, /*record_verify_step_snaps=*/use_step_snaps);

    std::array<std::int32_t, kMaxSpecDraftGamma + 1> emit_buf{};
    int vres_count = 0;
    int vres_accepted = 0;
    bool vres_all_accepted = false;
    int take = 0;
    bool stopped = false;

    if (use_telescoping_collar) {
      std::array<std::int32_t, kMaxSpecDraftGamma + 1> target_greedy{};
      for (int j = 0; j <= k; ++j) {
        const std::span<const float> row(
            verify_logits.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(V),
            static_cast<std::size_t>(V));
        target_greedy[static_cast<std::size_t>(j)] = select_token(row, step + j);
      }
      const auto tout = tcollar.verify_and_advance(
          tcollar_prop, std::span<const std::int32_t>(target_greedy.data(), static_cast<std::size_t>(k + 1)));
      vres_count = static_cast<int>(tout.committed_tokens.size());
      vres_accepted = tout.accepted_count;
      vres_all_accepted = (tout.accepted_count == k);
      stats.spec_rounds += 1;
      stats.spec_accepted += vres_accepted;
      for (int j = 0; j < vres_count && step < eff_max_new; ++j) {
        const std::int32_t tok = tout.committed_tokens[static_cast<std::size_t>(j)];
        emit_buf[static_cast<std::size_t>(take++)] = tok;
        ++step;
        if (stop_tracker.should_stop(tok, stop_ids) || check_loop(tok)) {
          stopped = true;
          break;
        }
      }
    } else {
      ingine::model::NgramVerifySampling vsamp;
      vsamp.temperature = sampling.temperature;
      vsamp.top_p = sampling.top_p;
      vsamp.top_k = sampling.top_k;
      vsamp.banned_tokens = sampling.banned_tokens;
      vsamp.want_logprobs = sampling.logprobs && static_cast<bool>(sampling.on_logprob);
      vsamp.top_logprobs = sampling.top_logprobs;
      vsamp.logit_masker = sampling.logit_masker.get();
      vsamp.out_masked_steps = &tombstone_tokens_masked;
      if (!sampling.forced.empty() && static_cast<std::size_t>(step) < sampling.forced.size()) {
        vsamp.forced_remaining = sampling.forced.subspan(static_cast<std::size_t>(step));
      }

      const ingine::model::NgramVerifyResult vres = ingine::model::verify_ngram_drafts(
          std::span<const std::int32_t>(draft_buf.data(), static_cast<std::size_t>(k)), verify_logits, V, vsamp, rng);

      const double verify_us = std::max(
          1.0, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_ver0).count());
      if (has_t1_baseline) {
        drafter.record_verification_timed(k, vres.accepted, verify_us, -1.0);
      } else {
        drafter.record_verification(k, vres.accepted);
      }
      vres_count = vres.count;
      vres_accepted = vres.accepted;
      vres_all_accepted = vres.all_accepted;
      stats.spec_rounds += 1;
      stats.spec_accepted += vres.accepted;

      for (int j = 0; j < vres.count && step < eff_max_new; ++j) {
        const std::int32_t tok = vres.emitted[static_cast<std::size_t>(j)];
        if (vsamp.want_logprobs) sampling.on_logprob(vres.logprobs[static_cast<std::size_t>(j)]);
        emit_buf[static_cast<std::size_t>(take++)] = tok;
        ++step;
        if (stop_tracker.should_stop(tok, stop_ids) || check_loop(tok)) {
          stopped = true;
          break;
        }
      }
    }
    stats.generated_tokens = step;
    const bool cont =
        (take > 0 && on_tokens) ? on_tokens(std::span<const std::int32_t>(emit_buf.data(), static_cast<std::size_t>(take)))
                                : true;
    if (!cont || stopped || step >= eff_max_new) {
      if (!vres_all_accepted || take < vres_count) {
        if (use_step_snaps) {
          const int keep_slot = std::min(vres_accepted, std::max(0, take - 1));
          if (keep_slot < k) {
            restore_step_snap(keep_slot, pos_before + 1 + static_cast<std::size_t>(keep_slot));
          }
        } else {
          restore_verify_snap();
        }
      }
      spec_round_guard.armed = false;
      break;
    }

    for (int j = 0; j < take; ++j) {
      if (use_ngram_draft) drafter.append(emit_buf[static_cast<std::size_t>(j)]);
      if (use_telescoping_collar) collar_history.push_back(emit_buf[static_cast<std::size_t>(j)]);
    }

    if (vres_all_accepted) {
      anchor_tok = emit_buf[static_cast<std::size_t>(take - 1)];
      have_anchor = true;
    } else if (use_step_snaps) {
      // Zero-replay rollback: restore GDN conv/recurrent state directly to pos_before + 1 + accepted
      // and leave the correction token as next anchor (full-attention KV slots [0..pos_before+accepted] stay intact).
      restore_step_snap(vres_accepted, pos_before + 1 + static_cast<std::size_t>(vres_accepted));
      anchor_tok = emit_buf[static_cast<std::size_t>(take - 1)];
      have_anchor = true;
    } else {
      restore_verify_snap();
      const int commit_len = 1 + vres_accepted + 1;
      verify_in.resize(static_cast<std::size_t>(commit_len));
      verify_in[0] = anchor_tok;
      for (int j = 0; j < vres_accepted; ++j) {
        verify_in[static_cast<std::size_t>(1 + j)] = draft_buf[static_cast<std::size_t>(j)];
      }
      verify_in[static_cast<std::size_t>(1 + vres_accepted)] = emit_buf[static_cast<std::size_t>(take - 1)];
      if (has_mask) verify_mask.assign(static_cast<std::size_t>(commit_len), 1u);
      const std::span<const std::uint8_t> cmask =
          has_mask ? std::span<const std::uint8_t>(verify_mask) : std::span<const std::uint8_t>{};
      const std::array<int, 1> cur_cap = {static_cast<int>(pos_before) + commit_len - 1};
      impl_->forward_range(sess, verify_in, cur_cap, true,
                           [&](const ingine::model::LogitStep& st) { next_tok = select_token(st.logits, step); },
                           nullptr, cmask);
      have_anchor = false;
    }
    spec_round_guard.armed = false;
  }
  if (use_telescoping_collar) {
    stats.ngram_draft.verify_rounds = static_cast<std::uint64_t>(stats.spec_rounds);
    stats.ngram_draft.proposed_tokens = tcollar.total_drafted();
    stats.ngram_draft.accepted_tokens = tcollar.total_accepted();
    stats.ngram_draft.single_pass_verify_steps_saved = tcollar.total_accepted();
  } else if (use_ngram_draft) {
    stats.ngram_draft = drafter.telemetry();
    stats.ngram_draft.single_pass_verify_steps_saved = stats.ngram_draft.accepted_tokens;
  }
  if (tombstone_tokens_masked > 0) {
    stats.ngram_draft.tombstone_tokens_masked = tombstone_tokens_masked;
    if (stats.ngram_draft.tombstone_hits == 0) {
      stats.ngram_draft.tombstone_hits = tombstone_tokens_masked;
    }
  }
  stats.decode_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
  return stats;
}

int Qwen38DenseBackend::max_batch_size() const { return impl_->opts.max_batch; }

bool Qwen38DenseBackend::supports_chunked_prefill() const { return impl_->opts.max_batch > 1; }

bool Qwen38DenseBackend::can_admit_slot(int prompt_tokens, int max_new_tokens) const {
  if (prompt_tokens <= 0) return false;
  bool has_free = false;
  for (const auto& bs : impl_->batch_slots) {
    if (!bs.in_use) {
      has_free = true;
      break;
    }
  }
  if (!has_free) return false;
  const auto adm = check_kv_admission(prompt_tokens, std::max(1, max_new_tokens));
  return adm.decision != ingine::model::ElasticKvDecision::Refuse;
}

bool Qwen38DenseBackend::can_admit_slot(const ingine::model::Prompt& prompt, int max_new_tokens,
                                        const ingine::model::Sampling& /*sampling*/) const {
  if (!prompt.images.empty()) return false;
  return can_admit_slot(static_cast<int>(prompt.ids.size()), max_new_tokens);
}

int Qwen38DenseBackend::begin_slot_prefill(const ingine::model::Prompt& prompt, int max_new_tokens,
                                           const ingine::model::Sampling& sampling) {
  impl_->ctx.bind_to_current_thread();
  if (prompt.ids.empty()) {
    throw std::invalid_argument("Qwen38DenseBackend::begin_slot_prefill requires non-empty prompt");
  }
  if (!prompt.images.empty()) {
    throw std::invalid_argument("qwen38-dense does not support image prompts");
  }
  const int V = manifest().config.vocab_size;
  for (std::int32_t tid : prompt.ids) {
    if (tid < 0 || tid >= V) {
      throw std::invalid_argument("Qwen38DenseBackend::begin_slot_prefill token id out of vocab range");
    }
  }
  for (std::int32_t ft : sampling.forced) {
    if (ft < 0 || ft >= V) {
      throw std::out_of_range("Qwen38DenseBackend::begin_slot_prefill forced token id out of vocab range");
    }
  }
  const int n_prompt = static_cast<int>(prompt.ids.size());
  const auto adm = check_kv_admission(n_prompt, std::max(1, max_new_tokens));
  if (adm.decision == ingine::model::ElasticKvDecision::Refuse) {
    throw std::invalid_argument(adm.error.empty() ? "prompt exceeds max_ctx" : adm.error);
  }
  int eff_max_new = std::max(1, std::min(max_new_tokens, adm.admitted_max_new_tokens));
  if (!sampling.forced.empty()) {
    eff_max_new = std::min(eff_max_new, static_cast<int>(sampling.forced.size()));
  }
  if (eff_max_new <= 0) {
    throw std::invalid_argument("Qwen38DenseBackend::begin_slot_prefill requires max_new_tokens > 0");
  }

  int slot_id = -1;
  for (int s = 0; s < impl_->opts.max_batch; ++s) {
    if (!impl_->batch_slots[static_cast<std::size_t>(s)].in_use) {
      slot_id = s;
      break;
    }
  }
  if (slot_id < 0) return -1;

  auto& bs = impl_->batch_slots[static_cast<std::size_t>(slot_id)];
  bs.reset_slot_meta();
  try {
    auto& sess = impl_->session_for_slot(slot_id);
    if (impl_->session_needs_reset(*sess.state_)) sess.reset();
    bs.owned_ids.assign(prompt.ids.begin(), prompt.ids.end());
    bs.root_prefix_tokens = prompt.root_prefix_tokens;
    bs.pre_think_prefix_tokens = prompt.pre_think_prefix_tokens;
    bs.cache_namespace = prompt.cache_namespace;
    bs.bypass_prefix_cache = prompt.bypass_prefix_cache;
    bs.max_new_tokens = eff_max_new;
    bs.sampling = sampling;
    bs.rng.seed(sampling.seed.value_or(0x9e3779b97f4a7c15ull));
    bs.stats.prompt_tokens = n_prompt;
    bs.t_prefill_start = std::chrono::steady_clock::now();

    bs.req_id = profile_.state_identity;
    if (!bs.cache_namespace.empty()) bs.req_id.cache_namespace = bs.cache_namespace;
    bs.req_id.media_sha256 = ingine::model::hash_prompt_media(prompt.images);
    bs.allow_reuse = impl_->opts.prefix_cache && !bs.bypass_prefix_cache;
    bs.can_save_ckpt = bs.allow_reuse && bs.req_id.is_reusable_with(bs.req_id);

    const std::size_t S = bs.owned_ids.size();
    const int dense_trigger_limit = (impl_->opts.dense_vram_max_tokens > 0) ? impl_->opts.dense_vram_max_tokens
                                                                            : impl_->opts.thermal_vram_max_tokens;
    const bool engage_thermal = impl_->opts.thermal_enabled && (S > 1) &&
                                (static_cast<int>(S) + eff_max_new > impl_->opts.max_ctx ||
                                 static_cast<int>(S) >= dense_trigger_limit);
    bs.is_thermal = engage_thermal;

    if (engage_thermal) {
      const auto& c = manifest().config;
      const int q_tail = std::clamp(impl_->opts.thermal_q_tail_tokens, 1, std::max(1, static_cast<int>(S) - 1));
      int thermal_max_new = eff_max_new;
      Qwen38ThermalConfig tcfg;
      tcfg.host_ram_cap_bytes = impl_->thermal_ram_budget_bytes;
      tcfg.max_query_probe_tokens = std::max(tcfg.max_query_probe_tokens, q_tail);
      tcfg.stop_channel = sampling.stop_channel;

      const int phys_cap = impl_->opts.max_ctx;
      int avail_for_stream = phys_cap - q_tail - thermal_max_new;
      const int min_micro = (phys_cap >= 1024) ? 256 : std::max(16, (phys_cap / 8) & ~15);
      tcfg.micro_page_tokens = std::min(tcfg.micro_page_tokens, min_micro);
      if (tcfg.micro_page_tokens < 16) tcfg.micro_page_tokens = 16;
      tcfg.n_sinks = std::min(tcfg.n_sinks, std::max(4, phys_cap / 16));
      const int min_stream_window = tcfg.n_sinks + tcfg.micro_page_tokens * 2;
      if (avail_for_stream < min_stream_window) {
        thermal_max_new = std::max(1, phys_cap - q_tail - min_stream_window);
        avail_for_stream = phys_cap - q_tail - thermal_max_new;
      }
      bs.max_new_tokens = thermal_max_new;
      tcfg.vram_max_tokens = std::min(impl_->opts.thermal_vram_max_tokens, avail_for_stream);
      if (tcfg.vram_max_tokens < tcfg.n_sinks + tcfg.micro_page_tokens + 1) {
        tcfg.vram_max_tokens = std::min(avail_for_stream, phys_cap - q_tail - 1);
      }
      tcfg.vram_target_tokens = std::min(impl_->opts.thermal_vram_target_tokens, tcfg.vram_max_tokens - 1);
      if (tcfg.vram_target_tokens <= tcfg.n_sinks) {
        tcfg.vram_target_tokens = std::max(1, (tcfg.n_sinks + tcfg.vram_max_tokens) / 2);
      }
      tcfg.recent_tail = std::min(tcfg.recent_tail, std::max(0, tcfg.vram_target_tokens - tcfg.n_sinks));
      bs.tcfg = tcfg;

      ingine::thermal_multi::ThermalKvGeometry geom;
      geom.model_family = "qwen38_dense";
      geom.num_full_layers = c.num_full_layers;
      geom.num_q_heads = c.num_attention_heads;
      geom.num_kv_heads = c.num_key_value_heads;
      geom.head_dim = c.head_dim;
      geom.rotary_dim = c.rotary_dim;
      geom.rope_theta = c.rope_theta;
      geom.native_max_ctx = c.max_position_embeddings;
      geom.micro_page_tokens = tcfg.micro_page_tokens;
      geom.sub_block_tokens = std::min(ingine::thermal_multi::kDefaultSubBlockTokens, tcfg.micro_page_tokens);
      geom.hadamard_h256_kv = (c.head_dim % 256 == 0);
      geom.o1_recurrent_state_bytes =
          manifest().memory_budget.gdn_recurrent_bytes + manifest().memory_budget.gdn_conv_bytes;
      bs.thermal_had_h256 = geom.hadamard_h256_kv;
      bs.thermal_ctx_len = S - static_cast<std::size_t>(q_tail);
      bs.thermal_can_save = bs.can_save_ckpt;

      const std::span<const std::int32_t> ctx_ids(bs.owned_ids.data(), bs.thermal_ctx_len);
      std::size_t reused_len = 0;
      ingine::model::Reuse thermal_reuse = ingine::model::Reuse::None;
      std::string lookup_reason = "thermal_streaming";

      const auto tl0 = std::chrono::steady_clock::now();
      if (bs.allow_reuse && impl_->parked_cache && impl_->parked_cache->enabled()) {
        const int exact_max_active = std::max(0, phys_cap - q_tail - thermal_max_new);
        const Qwen38ParkedLookup tlookup = impl_->parked_cache->find_longest_thermal_prefix(
            bs.req_id, ctx_ids, {}, tcfg.micro_page_tokens, tcfg.n_sinks, static_cast<std::uint8_t>(tcfg.rope_mode),
            geom.hadamard_h256_kv, phys_cap, exact_max_active);
        if (tlookup.entry != nullptr) {
          reused_len = tlookup.entry->tokens.size();
          const bool is_root = tlookup.entry->is_root_prefix;
          thermal_reuse = !tlookup.from_vram
                              ? ingine::model::Reuse::HostParked
                              : (is_root ? ingine::model::Reuse::RootCheckpoint : ingine::model::Reuse::Parked);
          if (tlookup.entry->is_thermal) {
            if (impl_->restore_thermal_checkpoint(sess, *tlookup.entry, tlookup.from_vram)) {
              lookup_reason = tlookup.from_vram ? "thermal_hit_vram_parked" : "thermal_hit_host_parked";
              auto src_store = std::static_pointer_cast<ingine::thermal_multi::DeepMetalMultiStore>(
                  tlookup.entry->thermal->store_owner);
              if (reused_len == bs.thermal_ctx_len) {
                bs.thermal_store = std::move(src_store);
              } else {
                bs.thermal_store = src_store->clone_shared();
              }
            } else {
              reused_len = 0;
              thermal_reuse = ingine::model::Reuse::None;
              lookup_reason = "host_stage_oom";
            }
          } else {
            if (impl_->restore_parked_checkpoint(sess, *tlookup.entry, tlookup.from_vram)) {
              lookup_reason = tlookup.from_vram ? "thermal_promote_vram_parked" : "thermal_promote_host_parked";
              auto& st = *sess.state_;
              // Build all three thermal slot vectors & store BEFORE flipping thermal_active/active_len
              // so host OOM never publishes mismatched vector bounds.
              std::vector<std::int64_t> slot_logical(reused_len);
              std::vector<std::int64_t> slot_rope(reused_len);
              std::vector<std::int32_t> slot_tokens(ctx_ids.begin(),
                                                    ctx_ids.begin() + static_cast<std::ptrdiff_t>(reused_len));
              for (std::size_t i = 0; i < reused_len; ++i) {
                slot_logical[i] = static_cast<std::int64_t>(i);
                slot_rope[i] = static_cast<std::int64_t>(i);
              }
              auto promoted_store =
                  std::make_shared<ingine::thermal_multi::DeepMetalMultiStore>(geom, tcfg.host_ram_cap_bytes);
              if (impl_->cold_payload_tier) promoted_store->set_cold_payload_tier(impl_->cold_payload_tier);
              st.index.reset(bs.req_id);
              st.tip_logits.clear();
              st.index.clear_tip_logits();
              st.tip_hidden_pos = -1;
              st.thermal_slot_logical_pos.swap(slot_logical);
              st.thermal_slot_rope_pos.swap(slot_rope);
              st.thermal_slot_token_ids.swap(slot_tokens);
              st.thermal_active_len = static_cast<int>(reused_len);
              st.thermal_logical_len = static_cast<std::int64_t>(reused_len);
              st.thermal_active = true;
              bs.thermal_store = std::move(promoted_store);
            } else {
              reused_len = 0;
              thermal_reuse = ingine::model::Reuse::None;
              lookup_reason = "host_stage_oom";
            }
          }
        }
      }
      impl_->last_lookup_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
      if (!bs.thermal_store) {
        bs.thermal_store = std::make_shared<ingine::thermal_multi::DeepMetalMultiStore>(geom, tcfg.host_ram_cap_bytes);
        if (impl_->cold_payload_tier) bs.thermal_store->set_cold_payload_tier(impl_->cold_payload_tier);
      }

      bs.thermal_cursor = reused_len;
      bs.thermal_context_done = (reused_len >= bs.thermal_ctx_len);
      if (reused_len == 0 && bs.thermal_context_done) {
        sess.reset();
        auto& st = *sess.state_;
        st.thermal_active = true;
        st.thermal_active_len = 0;
        st.thermal_logical_len = 0;
        st.thermal_slot_logical_pos.clear();
        st.thermal_slot_rope_pos.clear();
        st.thermal_slot_token_ids.clear();
      }
      bs.stats.reuse = thermal_reuse;
      bs.stats.reused_tokens = static_cast<int>(reused_len);
      bs.stats.restored_bytes = (reused_len > 0) ? sess.last_restore_bytes() : 0ull;
      bs.stats.restore_seconds = (reused_len > 0) ? sess.last_restore_seconds() : 0.0;
      bs.stats.kv_mode = "thermal-q4";
      impl_->last_lookup = ingine::model::SessionLookupResult{reused_len > 0, reused_len, thermal_reuse, lookup_reason};

      if (!bs.thermal_context_done && bs.thermal_can_save && impl_->parked_cache && impl_->parked_cache->enabled()) {
        const std::size_t root_pos =
            (bs.root_prefix_tokens > 0 && static_cast<std::size_t>(bs.root_prefix_tokens) < bs.thermal_ctx_len)
                ? static_cast<std::size_t>(bs.root_prefix_tokens)
                : 0;
        if (root_pos > bs.thermal_cursor) {
          bs.thermal_stops.push_back(Impl::BatchSlotState::ThermalStop{root_pos, true, false});
        }
        if (impl_->opts.thermal_checkpoint_stride > 0 && impl_->opts.thermal_max_intermediate_checkpoints > 0 &&
            bs.thermal_ctx_len > 1) {
          const std::size_t stride = static_cast<std::size_t>(impl_->opts.thermal_checkpoint_stride);
          const std::size_t max_interm = static_cast<std::size_t>(impl_->opts.thermal_max_intermediate_checkpoints);
          std::size_t boundary = ((bs.thermal_ctx_len - 1) / stride) * stride;
          std::size_t added = 0;
          while (boundary > bs.thermal_cursor && added < max_interm) {
            if (boundary != root_pos) {
              bs.thermal_stops.push_back(Impl::BatchSlotState::ThermalStop{boundary, false, true});
              ++added;
            }
            if (boundary < stride) break;
            boundary -= stride;
          }
        }
        std::sort(bs.thermal_stops.begin(), bs.thermal_stops.end(),
                  [](const auto& a, const auto& b) { return a.pos < b.pos; });
      }
    } else {
      bs.max_new_tokens = std::max(1, std::min(eff_max_new, impl_->opts.max_ctx - static_cast<int>(S)));
      const auto tl0 = std::chrono::steady_clock::now();
      const std::span<const std::int32_t> id_span(bs.owned_ids);
      const ingine::model::SessionLookupQuery lquery{bs.req_id, id_span, {}, prompt.images, bs.allow_reuse};
      const ingine::model::SessionLookupResult live_lookup =
          sess.state_->thermal_active
              ? ingine::model::SessionLookupResult{false, 0, ingine::model::Reuse::None, "session_in_thermal_mode"}
              : ingine::model::lookup_session_prefix(sess, lquery);
      Qwen38ParkedLookup parked_lookup{};
      if (bs.allow_reuse && impl_->parked_cache && impl_->parked_cache->enabled()) {
        parked_lookup = impl_->parked_cache->find_longest_prefix(bs.req_id, id_span, {});
      }
      const std::size_t live_len = live_lookup.hit ? live_lookup.reused_tokens : 0;
      std::size_t parked_len = (parked_lookup.entry != nullptr) ? parked_lookup.entry->tokens.size() : 0;
      if (parked_lookup.entry != nullptr && parked_len == S) {
        const bool parked_tip_ok = parked_lookup.entry->has_tip_logits &&
                                   parked_lookup.entry->tip_logits_pos == static_cast<int>(S) - 1 &&
                                   parked_lookup.entry->tip_logits.size() == static_cast<std::size_t>(V);
        if (!parked_tip_ok) {
          parked_lookup = Qwen38ParkedLookup{};
          parked_len = 0;
          if (S > 1 && impl_->parked_cache) {
            parked_lookup = impl_->parked_cache->find_longest_prefix(bs.req_id, id_span.subspan(0, S - 1), {});
            parked_len = (parked_lookup.entry != nullptr) ? parked_lookup.entry->tokens.size() : 0;
          }
        }
      }

      ingine::model::SessionLookupResult lookup{};
      bool restored_from_parked = false;
      const bool prefer_parked =
          (parked_lookup.entry != nullptr) &&
          (parked_len > live_len || (parked_len == live_len && parked_len > 0 && parked_lookup.from_vram &&
                                     live_lookup.reuse != ingine::model::Reuse::Extend));
      if (prefer_parked && impl_->restore_parked_checkpoint(sess, *parked_lookup.entry, parked_lookup.from_vram)) {
        restored_from_parked = true;
        const ingine::model::Reuse parked_reuse =
            !parked_lookup.from_vram
                ? ingine::model::Reuse::HostParked
                : (parked_lookup.entry->is_root_prefix ? ingine::model::Reuse::RootCheckpoint
                                                       : ingine::model::Reuse::Parked);
        lookup = ingine::model::SessionLookupResult{true, parked_len, parked_reuse,
                                                    parked_lookup.from_vram ? "hit_vram_parked" : "hit_host_parked"};
      } else if (live_lookup.hit) {
        if (sess.try_restore_prefix(live_lookup.reused_tokens)) {
          lookup = live_lookup;
        } else {
          lookup = ingine::model::SessionLookupResult{false, 0, ingine::model::Reuse::None, "restore_failed"};
        }
      } else {
        lookup = live_lookup;
      }
      impl_->last_lookup_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();

      if (lookup.hit && !restored_from_parked && lookup.reused_tokens == S) {
        const bool tip_ok = impl_->materialize_tip_logits_if_needed(sess, static_cast<int>(S) - 1);
        if (!tip_ok) {
          const std::size_t prev = (S > 1) ? sess.restorable_prefix_len(S - 1) : 0;
          if (prev > 0 && sess.try_restore_prefix(prev)) {
            lookup.reused_tokens = prev;
            lookup.reuse = ingine::model::Reuse::Checkpoint;
            lookup.reason = "exact_checkpoint_match";
          } else {
            lookup = ingine::model::SessionLookupResult{false, 0, ingine::model::Reuse::None, "tip_logits_unavailable"};
          }
        }
      }

      impl_->last_lookup = lookup;
      if (!lookup.hit) {
        sess.reset();
        ingine::model::BackendStateIdentity sess_id = bs.req_id;
        if (!bs.allow_reuse) {
          sess_id.checkpoint.verification_level = ingine::model::VerificationLevel::Unverified;
        }
        sess.state_->index.set_identity(std::move(sess_id));
        bs.stats.restored_bytes = 0ull;
        bs.stats.restore_seconds = 0.0;
      } else if (lookup.reuse == ingine::model::Reuse::Checkpoint || lookup.reuse == ingine::model::Reuse::Parked ||
                 lookup.reuse == ingine::model::Reuse::RootCheckpoint ||
                 lookup.reuse == ingine::model::Reuse::HostParked) {
        bs.stats.restored_bytes = sess.last_restore_bytes();
        bs.stats.restore_seconds = sess.last_restore_seconds();
      } else {
        bs.stats.restored_bytes = 0ull;
        bs.stats.restore_seconds = 0.0;
      }

      bs.stats.reuse = lookup.reuse;
      bs.stats.reused_tokens = static_cast<int>(lookup.reused_tokens);
      bs.stats.kv_mode = "dense";
      bs.dense_cursor = lookup.reused_tokens;

      const std::size_t root_pos =
          (bs.can_save_ckpt && bs.root_prefix_tokens > 0 && static_cast<std::size_t>(bs.root_prefix_tokens) < S)
              ? static_cast<std::size_t>(bs.root_prefix_tokens)
              : 0;
      const int explicit_pre_think =
          bs.can_save_ckpt
              ? ingine::model::validate_pre_think_prefix_tokens(id_span, {}, bs.pre_think_prefix_tokens)
              : 0;
      const std::size_t pre_suffix_pos =
          (explicit_pre_think > 0)
              ? static_cast<std::size_t>(explicit_pre_think)
              : ((bs.can_save_ckpt && impl_->opts.pre_suffix_checkpoint) ? find_qwen35_pre_suffix_checkpoint(id_span)
                                                                         : 0);
      bs.dense_pre_suffix_pos = pre_suffix_pos;
      if (root_pos > bs.dense_cursor && root_pos < S) {
        bs.dense_stops.push_back(Impl::BatchSlotState::DenseStop{root_pos, true, false});
      }
      if (pre_suffix_pos > bs.dense_cursor && pre_suffix_pos < S) {
        if (bs.dense_stops.empty() || bs.dense_stops.front().pos != pre_suffix_pos) {
          bs.dense_stops.push_back(Impl::BatchSlotState::DenseStop{pre_suffix_pos, false, false});
        }
      }
      // On long dense prompts (>= 8K), save one trailing 4K-aligned intermediate checkpoint only when no
      // pre_suffix_pos anchor already sits within one stride on either side (avoids duplicating near-tip stops).
      if (bs.can_save_ckpt && impl_->opts.thermal_checkpoint_stride > 0 && S >= 8192u &&
          (S - bs.dense_cursor) >= 4096u) {
        const std::size_t stride = static_cast<std::size_t>(impl_->opts.thermal_checkpoint_stride);
        const std::size_t boundary = ((S - 1u) / stride) * stride;
        const std::size_t pre_suffix_dist =
            (pre_suffix_pos > boundary) ? (pre_suffix_pos - boundary) : (boundary - pre_suffix_pos);
        const bool covered_by_pre_suffix = (pre_suffix_pos > 0 && pre_suffix_pos < S && pre_suffix_dist < stride);
        if (!covered_by_pre_suffix && boundary > bs.dense_cursor && boundary < S && boundary != root_pos &&
            boundary != pre_suffix_pos) {
          bs.dense_stops.push_back(Impl::BatchSlotState::DenseStop{boundary, false, true});
        }
      }
      std::sort(bs.dense_stops.begin(), bs.dense_stops.end(),
                [](const auto& a, const auto& b) { return a.pos < b.pos; });
    }

    bs.in_use = true;
    bs.prefill_done = false;
    return slot_id;
  } catch (...) {
    bs.reset_slot_meta();
    throw;
  }
}

int Qwen38DenseBackend::slot_prefill_remaining_tokens(int slot) const {
  if (slot < 0 || slot >= impl_->opts.max_batch) return 0;
  const auto& bs = impl_->batch_slots[static_cast<std::size_t>(slot)];
  if (!bs.in_use || bs.prefill_done) return 0;
  if (bs.is_thermal) {
    const std::size_t rem_ctx =
        (bs.thermal_cursor < bs.thermal_ctx_len) ? (bs.thermal_ctx_len - bs.thermal_cursor) : 0u;
    const std::size_t qry_len = bs.owned_ids.size() - bs.thermal_ctx_len;
    return static_cast<int>(rem_ctx + qry_len);
  }
  return static_cast<int>(bs.owned_ids.size() - std::min(bs.dense_cursor, bs.owned_ids.size()));
}

int Qwen38DenseBackend::slot_max_new_tokens(int slot, int requested_max_new) const {
  if (slot < 0 || slot >= impl_->opts.max_batch) return requested_max_new;
  const auto& bs = impl_->batch_slots[static_cast<std::size_t>(slot)];
  if (!bs.in_use || bs.max_new_tokens <= 0) return requested_max_new;
  return std::min(requested_max_new, bs.max_new_tokens);
}

bool Qwen38DenseBackend::step_slot_prefill(int slot, std::int32_t& first_token, ingine::model::GenerateStats& stats) {
  return step_slot_prefill_budget(slot, 0, first_token, stats);
}

bool Qwen38DenseBackend::step_slot_prefill_budget(int slot, int max_chunk_tokens, std::int32_t& first_token,
                                                  ingine::model::GenerateStats& stats) {
  impl_->ctx.bind_to_current_thread();
  const int eff_chunk = (max_chunk_tokens > 0) ? std::min(impl_->opts.prefill_chunk, max_chunk_tokens)
                                               : impl_->opts.prefill_chunk;
  if (slot < 0 || slot >= impl_->opts.max_batch) {
    throw std::invalid_argument("Qwen38DenseBackend::step_slot_prefill invalid slot");
  }
  auto& bs = impl_->batch_slots[static_cast<std::size_t>(slot)];
  if (!bs.in_use || bs.prefill_done) {
    throw std::logic_error("Qwen38DenseBackend::step_slot_prefill slot is not in prefill state");
  }
  auto& sess = impl_->session_for_slot(slot);
  if (impl_->session_needs_reset(*sess.state_)) {
    throw std::logic_error("Qwen38DenseBackend::step_slot_prefill: slot session requires reset() after prior failure");
  }
  const int V = manifest().config.vocab_size;
  const std::size_t S = bs.owned_ids.size();

  if (bs.is_thermal) {
    const std::span<const std::int32_t> ctx_ids(bs.owned_ids.data(), bs.thermal_ctx_len);
    const std::span<const std::int32_t> qry_ids(bs.owned_ids.data() + bs.thermal_ctx_len, S - bs.thermal_ctx_len);
    const bool had_context_work = !bs.thermal_context_done;

    if (!bs.thermal_context_done) {
      const int micro = bs.tcfg.micro_page_tokens;
      const int max_evictable_step = std::max(1, bs.tcfg.vram_max_tokens - bs.tcfg.n_sinks - (micro - 1));
      const int step_cap = std::max(1, std::min(eff_chunk, max_evictable_step));
      std::size_t next_end = std::min(bs.thermal_ctx_len, bs.thermal_cursor + static_cast<std::size_t>(step_cap));
      while (bs.thermal_stop_idx < bs.thermal_stops.size() &&
             bs.thermal_stops[bs.thermal_stop_idx].pos <= bs.thermal_cursor) {
        ++bs.thermal_stop_idx;
      }
      bool hit_stop = false;
      if (bs.thermal_stop_idx < bs.thermal_stops.size() && bs.thermal_stops[bs.thermal_stop_idx].pos <= next_end) {
        next_end = bs.thermal_stops[bs.thermal_stop_idx].pos;
        hit_stop = true;
      }
      const auto tc0 = std::chrono::steady_clock::now();
      if (next_end > bs.thermal_cursor) {
        stream_prefill_thermal(sess, ctx_ids.subspan(bs.thermal_cursor, next_end - bs.thermal_cursor), bs.tcfg,
                               *bs.thermal_store, bs.tstats, /*reset_first=*/(bs.thermal_cursor == 0));
        bs.thermal_cursor = next_end;
      }
      if (hit_stop) {
        const auto& stop = bs.thermal_stops[bs.thermal_stop_idx++];
        if (impl_->parked_cache && impl_->parked_cache->enabled()) {
          auto stop_store = bs.thermal_store->clone_shared();
          (void)impl_->park_thermal_checkpoint(sess, bs.req_id, ctx_ids.subspan(0, stop.pos), {}, bs.tcfg,
                                               bs.thermal_had_h256, std::move(stop_store), stop.is_root,
                                               stop.is_intermediate, &bs.cache_evictions);
        }
      }
      if (bs.thermal_cursor >= bs.thermal_ctx_len) {
        if (bs.thermal_can_save && impl_->parked_cache && impl_->parked_cache->enabled()) {
          (void)impl_->park_thermal_checkpoint(sess, bs.req_id, ctx_ids, {}, bs.tcfg, bs.thermal_had_h256,
                                               bs.thermal_store, false, false, &bs.cache_evictions);
        }
        bs.thermal_context_done = true;
      }
      bs.prefill_work_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
      if (!bs.thermal_context_done || had_context_work) {
        return false;
      }
    }

    const auto tr0 = std::chrono::steady_clock::now();
    std::vector<float> logits;
    impl_->thermal_rehydrate_and_prefill_query(sess, qry_ids, bs.max_new_tokens, bs.tcfg, *bs.thermal_store, logits,
                                               bs.tstats);
    bs.prefill_work_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
    bs.stats.prefill_seconds = bs.prefill_work_ms / 1000.0;
    bs.stats.cache_evictions = bs.cache_evictions;
    bs.stats.elastic_compactions = bs.tstats.compactions;
    bs.stats.elastic_parked_ram_bytes = bs.thermal_store->used_ram_bytes();
    bs.thermal_store.reset();

    const std::int32_t forced_t = bs.sampling.forced.empty() ? -1 : bs.sampling.forced[0];
    first_token = sample_token_from_logits(logits, V, bs.sampling, bs.rng, forced_t);
    if (bs.sampling.logit_masker) bs.sampling.logit_masker->advance(first_token);
    bs.generated_steps = 1;
    bs.prefill_done = true;
    stats = bs.stats;
    return true;
  }

  // Dense chunked prefill path
  if (bs.dense_cursor >= S) {
    if (bs.can_save_ckpt) {
      bs.cache_evictions += sess.save_checkpoint();
      const bool has_same_turn_anchor = (bs.dense_pre_suffix_pos > 0 && bs.dense_pre_suffix_pos < S);
      const bool anchor_parked =
          has_same_turn_anchor && impl_->parked_cache &&
          impl_->parked_cache->contains_exact(
              bs.req_id, std::span<const std::int32_t>(bs.owned_ids.data(), bs.dense_pre_suffix_pos), {});
      const bool pre_suffix_covers_tip = anchor_parked && ((S - bs.dense_pre_suffix_pos) <= 16u);
      if (!pre_suffix_covers_tip || S < 4096u) {
        (void)impl_->park_session_checkpoint(sess, /*is_root_prefix=*/false, &bs.cache_evictions,
                                             /*is_intermediate=*/false,
                                             /*supersede_ancestors=*/!has_same_turn_anchor);
      }
    }
    const std::int32_t forced_t = bs.sampling.forced.empty() ? -1 : bs.sampling.forced[0];
    first_token = sample_token_from_logits(sess.state_->tip_logits, V, bs.sampling, bs.rng, forced_t);
    if (bs.sampling.logit_masker) bs.sampling.logit_masker->advance(first_token);
    bs.stats.cache_evictions = bs.cache_evictions;
    bs.stats.prefill_seconds = bs.prefill_work_ms / 1000.0;
    bs.generated_steps = 1;
    bs.prefill_done = true;
    stats = bs.stats;
    return true;
  }

  std::size_t next_end = std::min(S, bs.dense_cursor + static_cast<std::size_t>(eff_chunk));
  while (bs.dense_stop_idx < bs.dense_stops.size() && bs.dense_stops[bs.dense_stop_idx].pos <= bs.dense_cursor) {
    ++bs.dense_stop_idx;
  }
  bool hit_stop = false;
  if (bs.dense_stop_idx < bs.dense_stops.size() && bs.dense_stops[bs.dense_stop_idx].pos <= next_end) {
    next_end = bs.dense_stops[bs.dense_stop_idx].pos;
    hit_stop = true;
  }

  const std::span<const std::int32_t> slice(bs.owned_ids.data() + bs.dense_cursor, next_end - bs.dense_cursor);
  if (next_end == S) {
    std::int32_t sampled = 0;
    const std::int32_t forced_t = bs.sampling.forced.empty() ? -1 : bs.sampling.forced[0];
    const std::array<int, 1> last_cap = {static_cast<int>(S) - 1};
    impl_->forward_range(
        sess, slice, last_cap, true,
        [&](const ingine::model::LogitStep& st) {
          sampled = sample_token_from_logits(st.logits, V, bs.sampling, bs.rng, forced_t);
        },
        &bs.prefill_work_ms, {}, true);
    bs.dense_cursor = next_end;
    if (bs.can_save_ckpt) {
      bs.cache_evictions += sess.save_checkpoint();
      const bool has_same_turn_anchor = (bs.dense_pre_suffix_pos > 0 && bs.dense_pre_suffix_pos < S);
      const bool anchor_parked =
          has_same_turn_anchor && impl_->parked_cache &&
          impl_->parked_cache->contains_exact(
              bs.req_id, std::span<const std::int32_t>(bs.owned_ids.data(), bs.dense_pre_suffix_pos), {});
      const bool pre_suffix_covers_tip = anchor_parked && ((S - bs.dense_pre_suffix_pos) <= 16u);
      if (!pre_suffix_covers_tip || S < 4096u) {
        (void)impl_->park_session_checkpoint(sess, /*is_root_prefix=*/false, &bs.cache_evictions,
                                             /*is_intermediate=*/false,
                                             /*supersede_ancestors=*/!has_same_turn_anchor);
      }
    }
    first_token = sampled;
    if (bs.sampling.logit_masker) bs.sampling.logit_masker->advance(first_token);
    bs.stats.cache_evictions = bs.cache_evictions;
    bs.stats.prefill_seconds = bs.prefill_work_ms / 1000.0;
    bs.generated_steps = 1;
    bs.prefill_done = true;
    stats = bs.stats;
    return true;
  }

  impl_->forward_range(sess, slice, {}, true, {}, &bs.prefill_work_ms, {}, false);
  bs.dense_cursor = next_end;
  if (hit_stop) {
    const auto stop = bs.dense_stops[bs.dense_stop_idx++];
    if (!stop.is_intermediate) {
      bs.cache_evictions += sess.save_checkpoint();
    }
    (void)impl_->park_session_checkpoint(sess, stop.is_root, &bs.cache_evictions, stop.is_intermediate);
  }
  return false;
}

int Qwen38DenseBackend::start_slot(const ingine::model::Prompt& prompt, int max_new_tokens,
                                   const ingine::model::Sampling& sampling, std::int32_t& first_token,
                                   ingine::model::GenerateStats& stats) {
  const int slot = begin_slot_prefill(prompt, max_new_tokens, sampling);
  if (slot < 0) return -1;
  try {
    while (!step_slot_prefill(slot, first_token, stats)) {
    }
    return slot;
  } catch (...) {
    release_slot(slot);
    throw;
  }
}

void Qwen38DenseBackend::step_slots(std::span<const ingine::model::BatchSlotStep> inputs,
                                    std::span<std::int32_t> out_tokens) {
  impl_->ctx.bind_to_current_thread();
  if (inputs.empty()) return;
  if (out_tokens.size() < inputs.size()) {
    throw std::invalid_argument("Qwen38DenseBackend::step_slots: out_tokens smaller than inputs");
  }
  const int V = manifest().config.vocab_size;
  const std::size_t total = inputs.size();
  const std::size_t chunk_cap = static_cast<std::size_t>(std::max(1, impl_->opts.prefill_chunk));

  // Pre-validate the entire call (slot range, uniqueness, active state, token range, KV capacity, and
  // forced token range across ALL chunks) before mutating any slot so input errors never invalidate sessions.
  std::vector<std::uint8_t> seen_slot(static_cast<std::size_t>(impl_->opts.max_batch), 0u);
  for (std::size_t i = 0; i < total; ++i) {
    const int sid = inputs[i].slot;
    if (sid < 0 || sid >= impl_->opts.max_batch) {
      throw std::invalid_argument("Qwen38DenseBackend::step_slots: slot out of range");
    }
    if (seen_slot[static_cast<std::size_t>(sid)] != 0u) {
      throw std::invalid_argument("Qwen38DenseBackend::step_slots: duplicate slot id in batch");
    }
    seen_slot[static_cast<std::size_t>(sid)] = 1u;
    const auto& bs = impl_->batch_slots[static_cast<std::size_t>(sid)];
    if (!bs.in_use || !bs.prefill_done) {
      throw std::logic_error("Qwen38DenseBackend::step_slots: slot is not active in decode phase");
    }
    const std::int32_t tok = inputs[i].token;
    if (tok < 0 || tok >= V) {
      throw std::invalid_argument("Qwen38DenseBackend::step_slots: token id out of vocab range");
    }
    const auto& st = *impl_->session_for_slot(sid).state_;
    if (impl_->session_needs_reset(st)) {
      throw std::logic_error("Qwen38DenseBackend::step_slots: slot session requires reset() after prior failure");
    }
    const int ppos = st.thermal_active ? st.thermal_active_len : static_cast<int>(st.index.committed_tokens().size());
    if (ppos < 0 || ppos >= impl_->opts.max_ctx) {
      throw std::runtime_error("Qwen38DenseBackend::step_slots: slot KV cache full");
    }
    if (!bs.sampling.forced.empty() && bs.generated_steps < static_cast<int>(bs.sampling.forced.size())) {
      const std::int32_t ft = bs.sampling.forced[static_cast<std::size_t>(bs.generated_steps)];
      if (ft < 0 || ft >= V) {
        throw std::out_of_range("Qwen38DenseBackend::step_slots: forced token id out of vocab range");
      }
    }
  }

  std::vector<int> slot_ids;
  std::vector<std::int32_t> in_toks;
  std::vector<float> logits_bv;
  std::vector<std::int32_t> all_chosen(total, -1);
  std::vector<std::mt19937_64> staged_rngs(total);
  std::vector<std::optional<ingine::model::TokenLogprob>> staged_logprobs(total);
  std::vector<int> mutated_slots;
  mutated_slots.reserve(total);
  slot_ids.reserve(std::min(total, chunk_cap));
  in_toks.reserve(std::min(total, chunk_cap));
  // Pre-construct the typed post-commit error and reserve its failed_slots vector BEFORE decoding so
  // post-commit callback error recording is completely allocation-free and cannot trigger bad_alloc.
  ingine::model::BatchPostCommitError post_commit_err("batch post-commit slot callback failed", {});
  post_commit_err.failed_slots.reserve(total);

  // Owns previously-decoded chunks across multi-chunk calls; the in-flight chunk is owned by
  // forward_decode_batch_f32's DecodeSlotGuard and added to mutated_slots only after decode succeeds.
  struct CallStepGuard {
    Impl* impl = nullptr;
    std::vector<int>* mutated = nullptr;
    bool armed = true;
    ~CallStepGuard() {
      if (armed && impl && mutated && !mutated->empty()) {
        impl->invalidate_slots_noexcept(*mutated);
      }
    }
  } call_guard{impl_.get(), &mutated_slots, true};

  for (std::size_t off = 0; off < total; off += chunk_cap) {
    const std::size_t n = std::min(chunk_cap, total - off);
    slot_ids.resize(n);
    in_toks.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
      slot_ids[i] = inputs[off + i].slot;
      in_toks[i] = inputs[off + i].token;
      staged_rngs[off + i] = impl_->batch_slots[static_cast<std::size_t>(slot_ids[i])].rng;
    }

    bool all_plain_greedy = true;
    for (std::size_t i = 0; i < n; ++i) {
      const auto& bs = impl_->batch_slots[static_cast<std::size_t>(slot_ids[i])];
      const auto& s = bs.sampling;
      const bool has_forced = (!s.forced.empty() && bs.generated_steps < static_cast<int>(s.forced.size()));
      const bool has_mask = (s.logit_masker && s.logit_masker->is_active() && s.logit_masker->vocab_size() > 0 &&
                             s.logit_masker->vocab_size() <= V);
      if (!((s.temperature <= 0.0f || s.top_k == 1) && !has_forced && !(s.logprobs && s.on_logprob) &&
            s.banned_tokens.empty() && !has_mask)) {
        all_plain_greedy = false;
        break;
      }
    }

    if (all_plain_greedy) {
      impl_->host_argmax_stage.resize(n);
      impl_->forward_decode_batch_f32(slot_ids, in_toks, logits_bv,
                                      std::span<std::int32_t>(impl_->host_argmax_stage.data(), n));
      for (std::size_t i = 0; i < n; ++i) {
        mutated_slots.push_back(slot_ids[i]);
        all_chosen[off + i] = impl_->host_argmax_stage[i];
      }
    } else {
      impl_->forward_decode_batch_f32(slot_ids, in_toks, logits_bv);
      for (std::size_t i = 0; i < n; ++i) mutated_slots.push_back(slot_ids[i]);
      for (std::size_t i = 0; i < n; ++i) {
        const auto& bs = impl_->batch_slots[static_cast<std::size_t>(slot_ids[i])];
        const std::span<const float> row_logits(logits_bv.data() + i * static_cast<std::size_t>(V),
                                                static_cast<std::size_t>(V));
        const std::int32_t forced_t =
            (!bs.sampling.forced.empty() && bs.generated_steps < static_cast<int>(bs.sampling.forced.size()))
                ? bs.sampling.forced[static_cast<std::size_t>(bs.generated_steps)]
                : -1;
        all_chosen[off + i] =
            sample_token_from_logits(row_logits, V, bs.sampling, staged_rngs[off + i], forced_t,
                                     &staged_logprobs[off + i]);
      }
    }
  }

  // No-throw commit: GPU KV state, RNGs, out_tokens, and generated_steps publish together.
  for (std::size_t i = 0; i < total; ++i) {
    auto& bs = impl_->batch_slots[static_cast<std::size_t>(inputs[i].slot)];
    bs.rng = staged_rngs[i];
    out_tokens[i] = all_chosen[i];
    ++bs.generated_steps;
  }
  call_guard.armed = false;

  // Post-commit external updates: advance every caller-owned masker and deliver staged logprobs per-slot.
  // Error recording uses pre-constructed `post_commit_err` (zero allocation after commit) so a throwing
  // callback never triggers bad_alloc or causes the scheduler to retire healthy sibling slots.
  auto record_post_commit_slot_noexcept = [&](int sid) noexcept {
    if (std::find(post_commit_err.failed_slots.begin(), post_commit_err.failed_slots.end(), sid) ==
        post_commit_err.failed_slots.end()) {
      post_commit_err.failed_slots.push_back(sid);  // noexcept: pre-reserved to `total`
    }
  };
  for (std::size_t i = 0; i < total; ++i) {
    const int sid = inputs[i].slot;
    auto& bs = impl_->batch_slots[static_cast<std::size_t>(sid)];
    if (bs.sampling.logit_masker) {
      try {
        bs.sampling.logit_masker->advance(all_chosen[i]);
      } catch (...) {
        const int bad_slot[1] = {sid};
        impl_->invalidate_slots_noexcept(bad_slot);
        record_post_commit_slot_noexcept(sid);
      }
    }
  }
  for (std::size_t i = 0; i < total; ++i) {
    const int sid = inputs[i].slot;
    const auto& bs = impl_->batch_slots[static_cast<std::size_t>(sid)];
    if (staged_logprobs[i].has_value() && bs.sampling.on_logprob) {
      try {
        bs.sampling.on_logprob(std::move(*staged_logprobs[i]));
      } catch (...) {
        record_post_commit_slot_noexcept(sid);
      }
    }
  }
  if (!post_commit_err.failed_slots.empty()) {
    throw std::move(post_commit_err);
  }
}

void Qwen38DenseBackend::release_slot(int slot) {
  if (slot < 0 || slot >= impl_->opts.max_batch) return;
  impl_->batch_slots[static_cast<std::size_t>(slot)].reset_slot_meta();
}

ingine::model::GenerateStats Qwen38DenseBackend::generate_request(
    const ingine::model::BackendRequest& req, int max_new_tokens, const ingine::model::Sampling& sampling,
    std::span<const std::int32_t> stop_ids, const std::function<bool(std::span<const std::int32_t>)>& on_tokens,
    const ingine::model::PrefillCallback& on_prefill) {
  return generate_request_on_session(*impl_->default_session, req, max_new_tokens, sampling, stop_ids, on_tokens,
                                     on_prefill);
}

ingine::model::GenerateStats Qwen38DenseBackend::generate(
    const ingine::model::Prompt& prompt, int max_new_tokens, const ingine::model::Sampling& sampling,
    std::span<const std::int32_t> stop_ids, const std::function<bool(std::span<const std::int32_t>)>& on_tokens,
    const ingine::model::PrefillCallback& on_prefill) {
  ingine::model::BackendRequest req;
  req.prompt = prompt;
  req.cache_namespace = prompt.cache_namespace;
  req.use_prefix_cache = impl_->opts.prefix_cache && !prompt.bypass_prefix_cache;
  return generate_request_on_session(*impl_->default_session, req, max_new_tokens, sampling, stop_ids, on_tokens,
                                     on_prefill);
}

ingine::model::GenerateStats Qwen38DenseBackend::generate(
    std::span<const std::int32_t> prompt, int max_new_tokens, const ingine::model::Sampling& sampling,
    std::span<const std::int32_t> stop_ids, const std::function<bool(std::span<const std::int32_t>)>& on_tokens) {
  ingine::model::Prompt p;
  p.ids = prompt;
  return generate(p, max_new_tokens, sampling, stop_ids, on_tokens, nullptr);
}

ingine::model::GenerateStats Qwen38DenseBackend::warm_start(const ingine::model::Prompt& prompt,
                                                            const ingine::model::Sampling& sampling) {
  if (!impl_->opts.prefix_cache) {
    throw std::invalid_argument("warm_start requires prefix caching to be enabled");
  }
  if (prompt.ids.empty()) {
    throw std::invalid_argument("warm_start: prompt is empty");
  }
  if (prompt.bypass_prefix_cache) {
    throw std::invalid_argument("warm_start: prefix cache bypass requested");
  }
  if (!prompt.images.empty()) {
    throw std::invalid_argument("warm_start: images are not supported in startup warm-start prompts");
  }
  if (static_cast<int>(prompt.ids.size()) >= profile_.max_ctx) {
    throw std::invalid_argument("warm_start: prompt of " + std::to_string(prompt.ids.size()) +
                                " tokens leaves no generation room within max_ctx " +
                                std::to_string(profile_.max_ctx));
  }
  ingine::model::validate_request_against_capabilities(profile_.capabilities, profile_.max_ctx, prompt, 1, sampling);
  ingine::model::BackendStateIdentity req_id = profile_.state_identity;
  if (!prompt.cache_namespace.empty()) req_id.cache_namespace = prompt.cache_namespace;
  if (!req_id.is_reusable_with(req_id)) {
    throw std::invalid_argument("warm_start requires verified reusable checkpoint identity");
  }
  ingine::model::BackendRequest req;
  req.prompt = prompt;
  req.cache_namespace = prompt.cache_namespace;
  req.use_prefix_cache = true;
  double pf_ms = 0.0;
  evaluate_teacher_forced_on_session(*impl_->default_session, req, {}, nullptr, &pf_ms);
  const auto& sess = *impl_->default_session;
  const auto committed = sess.committed_tokens();
  const bool exact_retained = sess.identity().is_reusable_with(req_id) && committed.size() == prompt.ids.size() &&
                              ingine::model::prefix_matches_exact(committed, prompt.ids, prompt.ids.size()) &&
                              sess.restorable_prefix_len(prompt.ids.size()) == prompt.ids.size();
  if (!exact_retained) {
    throw std::runtime_error("warm_start: Qwen38 session could not retain exact reusable prefix and checkpoint");
  }
  ingine::model::GenerateStats stats;
  stats.prompt_tokens = static_cast<int>(prompt.ids.size());
  stats.reused_tokens = static_cast<int>(impl_->last_lookup.reused_tokens);
  stats.reuse = impl_->last_lookup.reuse;
  stats.prefill_seconds = pf_ms / 1000.0;
  stats.restored_bytes = 0ull;
  stats.restore_seconds = 0.0;
  return stats;
}

bool Qwen38DenseBackend::has_platos_key() const { return impl_->platos_key_gpu != nullptr; }

int Qwen38DenseBackend::platos_key_out_dim() const {
  return impl_->platos_key_gpu ? impl_->platos_key_gpu->out_dim() : 0;
}

std::string Qwen38DenseBackend::platos_key_tap_spec() const {
  return impl_->platos_key_gpu ? impl_->platos_key_gpu->metadata().tap_spec : "";
}

std::shared_ptr<const PlatosKey> Qwen38DenseBackend::platos_key() const {
  return impl_->platos_key_gpu ? impl_->platos_key_gpu->key() : nullptr;
}

ingine::model::EmbeddingResult Qwen38DenseBackend::embed(const ingine::model::EmbeddingRequest& req) {
  impl_->ctx.bind_to_current_thread();
  const auto& c = impl_->manifest.config;
  const int H = c.hidden_size;
  const int I = c.intermediate_size;
  const int V = c.vocab_size;
  const int P = impl_->opts.prefill_chunk;
  const int num_layers = static_cast<int>(impl_->layers.size());

  if (req.inputs.empty()) throw std::invalid_argument("embed: inputs must not be empty");
  if (req.tap_layer.has_value() && (*req.tap_layer < 0 || *req.tap_layer >= num_layers)) {
    throw std::invalid_argument("embed: tap_layer " + std::to_string(*req.tap_layer) + " out of range [0, " +
                                std::to_string(num_layers - 1) + "]");
  }
  if (req.use_platos_key && !impl_->platos_key_gpu) {
    throw std::invalid_argument("embed: platos_key requested but server was started without --platos-key");
  }
  if (req.use_platos_key) {
    impl_->platos_key_gpu->key()->validate_request_tap(req.tap_layer);
    impl_->platos_key_gpu->key()->validate_request_identity(req.cartridge_id.value_or(""),
                                                           req.cartridge_sha256.value_or(""));
  }

  const int total_seqs = static_cast<int>(req.inputs.size());
  int total_tokens = 0;
  for (int i = 0; i < total_seqs; ++i) {
    const auto& seq = req.inputs[static_cast<std::size_t>(i)];
    if (seq.empty()) throw std::invalid_argument("embed: input sequence must not be empty");
    if (static_cast<int>(seq.size()) > impl_->opts.max_ctx) {
      throw std::invalid_argument("embed: input sequence length " + std::to_string(seq.size()) +
                                  " exceeds max_model_len " + std::to_string(impl_->opts.max_ctx));
    }
    for (std::int32_t tid : seq) {
      if (tid < 0 || tid >= V) {
        throw std::out_of_range("embed: token id " + std::to_string(tid) + " out of vocab range [0, " +
                                std::to_string(V) + ")");
      }
    }
    total_tokens += static_cast<int>(seq.size());
  }

  // Allocate tiny single-layer ephemeral scratch on first embed() call (reused across all 64 layers; ~4.2 MB total).
  const int cd = c.linear_conv_dim();
  const int nhv = c.linear_num_value_heads;
  const int nkh = c.linear_num_key_heads;
  const int k_dim = c.linear_key_head_dim;
  const int v_dim = c.linear_value_head_dim;
  const int vd = c.linear_value_dim();
  const int qg_dim = c.full_q_proj_out_dim();
  const int kv_dim = c.full_kv_proj_out_dim();
  const int attn_dim = c.num_attention_heads * c.head_dim;

  const std::size_t conv_elems = static_cast<std::size_t>(cd) * static_cast<std::size_t>(c.linear_conv_kernel_dim);
  const std::size_t rec_elems = static_cast<std::size_t>(nhv) * static_cast<std::size_t>(k_dim) *
                                static_cast<std::size_t>(v_dim);
  const std::size_t kv_tmp_elems = static_cast<std::size_t>(P) * static_cast<std::size_t>(kv_dim);
  if (impl_->embed_conv_tmp.count < conv_elems) impl_->embed_conv_tmp.allocate(conv_elems);
  if (impl_->embed_rec_tmp.count < rec_elems) impl_->embed_rec_tmp.allocate(rec_elems);
  if (impl_->opts.kv_fp8) {
    if (impl_->embed_k_fp8_tmp.count < kv_tmp_elems) impl_->embed_k_fp8_tmp.allocate(kv_tmp_elems);
    if (impl_->embed_v_fp8_tmp.count < kv_tmp_elems) impl_->embed_v_fp8_tmp.allocate(kv_tmp_elems);
  } else {
    if (impl_->embed_k_tmp.count < kv_tmp_elems) impl_->embed_k_tmp.allocate(kv_tmp_elems);
    if (impl_->embed_v_tmp.count < kv_tmp_elems) impl_->embed_v_tmp.allocate(kv_tmp_elems);
  }

  const int out_dim = req.use_platos_key ? impl_->platos_key_gpu->out_dim() : H;
  if (impl_->embed_offsets_dev.count < static_cast<std::size_t>(total_seqs + 1)) {
    impl_->embed_offsets_dev.allocate(static_cast<std::size_t>(total_seqs + 1));
  }
  const std::size_t need_pool = static_cast<std::size_t>(total_seqs) * static_cast<std::size_t>(H);
  if (impl_->embed_pooled_dev.count < need_pool) impl_->embed_pooled_dev.allocate(need_pool);
  if (req.use_platos_key) {
    const std::size_t need_proj = static_cast<std::size_t>(total_seqs) * static_cast<std::size_t>(out_dim);
    if (impl_->embed_proj_dev.count < need_proj) impl_->embed_proj_dev.allocate(need_proj);
  }

  const int stop_layer = req.tap_layer.value_or(num_layers - 1);
  const bool apply_final_norm = !req.tap_layer.has_value();
  const bool pool_norm_now = req.normalize && !req.use_platos_key;

  const auto t_prefill_start = std::chrono::steady_clock::now();

  struct EmbedDrainGuard {
    Impl* impl = nullptr;
    bool armed = false;
    ~EmbedDrainGuard() {
      if (!armed || !impl) return;
      (void)impl->try_sync_compute_stream_noexcept();
    }
  } embed_drain{impl_.get(), false};

  auto embed_memcpy = [&](void* dst, const void* src, std::size_t nbytes, cudaMemcpyKind kind, const char* what) {
    const cudaError_t err = cudaMemcpyAsync(dst, src, nbytes, kind, impl_->ctx.stream);
    if (err != cudaSuccess) {
      (void)cudaGetLastError();
      throw std::runtime_error(std::string("embed ") + what + ": " + cudaGetErrorString(err));
    }
  };

  struct EmbedPackStage {
    std::vector<std::int32_t> toks;
    std::vector<std::int32_t> offsets;
  };
  std::vector<int> packed_lens;

  int idx = 0;
  while (idx < total_seqs) {
    const int seq_len = static_cast<int>(req.inputs[static_cast<std::size_t>(idx)].size());
    if (seq_len <= P) {
      auto pack_stage = std::make_shared<EmbedPackStage>();
      pack_stage->toks.reserve(static_cast<std::size_t>(P));
      packed_lens.clear();
      pack_stage->offsets.push_back(0);
      const int batch_start = idx;
      int packed_T = 0;
      while (idx < total_seqs) {
        const auto& seq = req.inputs[static_cast<std::size_t>(idx)];
        const int L = static_cast<int>(seq.size());
        if (L > P || (packed_T > 0 && packed_T + L > P)) break;
        pack_stage->toks.insert(pack_stage->toks.end(), seq.begin(), seq.end());
        packed_lens.push_back(L);
        packed_T += L;
        pack_stage->offsets.push_back(packed_T);
        ++idx;
      }

      const int pack_b = static_cast<int>(packed_lens.size());
      impl_->retain_host_buf_before_async(pack_stage);
      embed_drain.armed = true;
      embed_memcpy(impl_->token_ids_dev.ptr, pack_stage->toks.data(),
                   pack_stage->toks.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice, "packed toks H2D");
      embed_memcpy(impl_->embed_offsets_dev.ptr, pack_stage->offsets.data(),
                   pack_stage->offsets.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice, "packed offsets H2D");

      if (impl_->embed_quant == Qwen38LinearQuantKind::Fp8E4M3) {
        qwen38_cuda_embed_lookup_fp8_f32(impl_->embed_u8, impl_->embed_scale, impl_->token_ids_dev.ptr, packed_T, H, V,
                                         impl_->hidden.ptr, impl_->ctx.stream);
      } else if (impl_->embed_quant == Qwen38LinearQuantKind::Nvfp4) {
        qwen38_cuda_embed_lookup_nvfp4_f32(impl_->embed_u8, impl_->embed_scales, impl_->embed_scale,
                                           impl_->token_ids_dev.ptr, packed_T, H, V, impl_->hidden.ptr,
                                           impl_->ctx.stream);
      } else {
        qwen38_cuda_embed_lookup_f32(impl_->embed_tokens, impl_->token_ids_dev.ptr, packed_T, H, V, impl_->hidden.ptr,
                                     impl_->ctx.stream);
      }

      for (int li = 0; li <= stop_layer; ++li) {
        const auto& l = impl_->layers[static_cast<std::size_t>(li)];
        qwen38_cuda_rmsnorm_zero_centered_f32(impl_->hidden.ptr, l.input_layernorm, c.rms_norm_eps, packed_T, H,
                                              impl_->normed.ptr, impl_->ctx.stream);
        if (l.kind == Qwen38LayerKind::LinearAttention) {
          // Packed compute-bound GEMMs across all packed_T tokens, then sequence-isolated zero-state conv+GDN.
          impl_->proj_forward_f32(l.in_proj_qkv, impl_->normed.ptr, packed_T, impl_->qkv.ptr);
          impl_->proj_forward_f32(l.in_proj_z, impl_->normed.ptr, packed_T, impl_->z_buf.ptr);
          impl_->proj_forward_pair_f32(l.in_proj_a, l.in_proj_b, impl_->normed.ptr, packed_T, impl_->a_buf.ptr,
                                       impl_->b_buf.ptr, true);

          int off = 0;
          for (int b = 0; b < pack_b; ++b) {
            const int L = packed_lens[static_cast<std::size_t>(b)];
            const cudaError_t cerr_conv =
                cudaMemsetAsync(impl_->embed_conv_tmp.ptr, 0, conv_elems * sizeof(float), impl_->ctx.stream);
            if (cerr_conv != cudaSuccess) {
              (void)cudaGetLastError();
              throw std::runtime_error(std::string("embed conv_tmp memset failed: ") + cudaGetErrorString(cerr_conv));
            }
            const cudaError_t cerr_rec =
                cudaMemsetAsync(impl_->embed_rec_tmp.ptr, 0, rec_elems * sizeof(float), impl_->ctx.stream);
            if (cerr_rec != cudaSuccess) {
              (void)cudaGetLastError();
              throw std::runtime_error(std::string("embed rec_tmp memset failed: ") + cudaGetErrorString(cerr_rec));
            }
            impl_->run_gdn_conv_prefill(impl_->qkv.ptr + static_cast<std::size_t>(off) * cd, l.conv1d_weight, L, cd,
                                        c.linear_conv_kernel_dim, impl_->embed_conv_tmp.ptr,
                                        impl_->conv_out.ptr + static_cast<std::size_t>(off) * cd);
            impl_->gdn_prefill_f32(impl_->conv_out.ptr + static_cast<std::size_t>(off) * cd,
                                   impl_->z_buf.ptr + static_cast<std::size_t>(off) * vd,
                                   impl_->a_buf.ptr + static_cast<std::size_t>(off) * nhv,
                                   impl_->b_buf.ptr + static_cast<std::size_t>(off) * nhv, l.a_log, l.dt_bias,
                                   l.linear_norm_weight, c.rms_norm_eps, L, nkh, nhv, k_dim, v_dim,
                                   impl_->embed_rec_tmp.ptr, impl_->core_out.ptr + static_cast<std::size_t>(off) * vd);
            off += L;
          }
          impl_->proj_forward_f32(l.out_proj, impl_->core_out.ptr, packed_T, impl_->residual.ptr);
        } else {
          // Packed QKV GEMMs across all packed_T tokens, then sequence-isolated causal attention into ephemeral KV tmp.
          impl_->proj_forward_f32(l.q_proj, impl_->normed.ptr, packed_T, impl_->q_gate.ptr);
          impl_->proj_forward_f32(l.k_proj, impl_->normed.ptr, packed_T, impl_->k_raw.ptr);
          impl_->proj_forward_f32(l.v_proj, impl_->normed.ptr, packed_T, impl_->v_raw.ptr);

          int off = 0;
          for (int b = 0; b < pack_b; ++b) {
            const int L = packed_lens[static_cast<std::size_t>(b)];
            if (impl_->opts.kv_fp8) {
              qwen38_cuda_full_attn_gated_f32_kvfp8(
                  impl_->q_gate.ptr + static_cast<std::size_t>(off) * qg_dim,
                  impl_->k_raw.ptr + static_cast<std::size_t>(off) * kv_dim,
                  impl_->v_raw.ptr + static_cast<std::size_t>(off) * kv_dim, l.q_norm, l.k_norm, c.rms_norm_eps,
                  c.rope_theta, L, /*pos_offset=*/0, c.num_attention_heads, c.num_key_value_heads, c.head_dim,
                  c.rotary_dim, impl_->embed_k_fp8_tmp.ptr, impl_->embed_v_fp8_tmp.ptr, P,
                  impl_->q_tmp.ptr + static_cast<std::size_t>(off) * attn_dim,
                  impl_->gate_tmp.ptr + static_cast<std::size_t>(off) * attn_dim,
                  impl_->attn_out.ptr + static_cast<std::size_t>(off) * attn_dim, impl_->ctx.stream,
                  impl_->attn_split_scratch.ptr, impl_->attn_split_scratch.count, impl_->opts.use_fast_attn);
            } else {
              qwen38_cuda_full_attn_gated_f32_kvbf16(
                  impl_->q_gate.ptr + static_cast<std::size_t>(off) * qg_dim,
                  impl_->k_raw.ptr + static_cast<std::size_t>(off) * kv_dim,
                  impl_->v_raw.ptr + static_cast<std::size_t>(off) * kv_dim, l.q_norm, l.k_norm, c.rms_norm_eps,
                  c.rope_theta, L, /*pos_offset=*/0, c.num_attention_heads, c.num_key_value_heads, c.head_dim,
                  c.rotary_dim, impl_->embed_k_tmp.ptr, impl_->embed_v_tmp.ptr, P,
                  impl_->q_tmp.ptr + static_cast<std::size_t>(off) * attn_dim,
                  impl_->gate_tmp.ptr + static_cast<std::size_t>(off) * attn_dim,
                  impl_->attn_out.ptr + static_cast<std::size_t>(off) * attn_dim, impl_->ctx.stream,
                  impl_->attn_split_scratch.ptr, impl_->attn_split_scratch.count, impl_->opts.use_fast_attn);
            }
            off += L;
          }
          impl_->proj_forward_f32(l.o_proj, impl_->attn_out.ptr, packed_T, impl_->residual.ptr);
        }

        qwen38_cuda_add_residual_f32(impl_->hidden.ptr, impl_->residual.ptr,
                                     static_cast<std::size_t>(packed_T) * static_cast<std::size_t>(H),
                                     impl_->ctx.stream);
        qwen38_cuda_rmsnorm_zero_centered_f32(impl_->hidden.ptr, l.post_attention_layernorm, c.rms_norm_eps, packed_T,
                                              H, impl_->normed.ptr, impl_->ctx.stream);
        impl_->proj_forward_f32(l.gate_proj, impl_->normed.ptr, packed_T, impl_->mlp_gate.ptr);
        impl_->proj_forward_f32(l.up_proj, impl_->normed.ptr, packed_T, impl_->mlp_up.ptr);
        qwen38_cuda_swiglu_mul_f32(impl_->mlp_gate.ptr, impl_->mlp_up.ptr, impl_->mlp_gate.ptr,
                                   static_cast<std::size_t>(packed_T) * static_cast<std::size_t>(I),
                                   impl_->ctx.stream);
        impl_->proj_forward_f32(l.down_proj, impl_->mlp_gate.ptr, packed_T, impl_->residual.ptr);
        qwen38_cuda_add_residual_f32(impl_->hidden.ptr, impl_->residual.ptr,
                                     static_cast<std::size_t>(packed_T) * static_cast<std::size_t>(H),
                                     impl_->ctx.stream);
      }

      const float* pool_src = impl_->hidden.ptr;
      if (apply_final_norm) {
        qwen38_cuda_rmsnorm_zero_centered_f32(impl_->hidden.ptr, impl_->final_norm, c.rms_norm_eps, packed_T, H,
                                              impl_->normed.ptr, impl_->ctx.stream);
        pool_src = impl_->normed.ptr;
      }
      // Completely skip lm_head GEMM! Pool directly into embed_pooled_dev.
      float* dst = impl_->embed_pooled_dev.ptr + static_cast<std::size_t>(batch_start) * static_cast<std::size_t>(H);
      ingine::embed_pool_f32_cuda(pool_src, impl_->embed_offsets_dev.ptr, pack_b, H, static_cast<int>(req.pooling),
                                  pool_norm_now, dst, impl_->ctx.stream);
    } else {
      // Transient chunked fallback for a single long input > prefill_chunk (never mutates default_session).
      const auto& seq = req.inputs[static_cast<std::size_t>(idx)];
      const int L = static_cast<int>(seq.size());
      Qwen38DenseSession tmp_sess(*this, /*max_checkpoints=*/1, /*kv_capacity_override=*/L);
      std::vector<double> mean_acc(static_cast<std::size_t>(H), 0.0);
      auto seq_out = std::make_shared<std::vector<float>>(static_cast<std::size_t>(H), 0.0f);
      for (int off = 0; off < L; off += P) {
        const int M = std::min(P, L - off);
        auto chunk_toks = std::make_shared<std::vector<std::int32_t>>(seq.begin() + off, seq.begin() + off + M);
        impl_->retain_host_buf_before_async(chunk_toks);
        embed_drain.armed = true;
        embed_memcpy(impl_->token_ids_dev.ptr, chunk_toks->data(),
                     static_cast<std::size_t>(M) * sizeof(std::int32_t), cudaMemcpyHostToDevice, "chunk toks H2D");
        if (impl_->embed_quant == Qwen38LinearQuantKind::Fp8E4M3) {
          qwen38_cuda_embed_lookup_fp8_f32(impl_->embed_u8, impl_->embed_scale, impl_->token_ids_dev.ptr, M, H, V,
                                           impl_->hidden.ptr, impl_->ctx.stream);
        } else if (impl_->embed_quant == Qwen38LinearQuantKind::Nvfp4) {
          qwen38_cuda_embed_lookup_nvfp4_f32(impl_->embed_u8, impl_->embed_scales, impl_->embed_scale,
                                             impl_->token_ids_dev.ptr, M, H, V, impl_->hidden.ptr, impl_->ctx.stream);
        } else {
          qwen38_cuda_embed_lookup_f32(impl_->embed_tokens, impl_->token_ids_dev.ptr, M, H, V, impl_->hidden.ptr,
                                       impl_->ctx.stream);
        }
        std::size_t lin_idx = 0;
        std::size_t full_idx = 0;
        for (int li = 0; li <= stop_layer; ++li) {
          const auto& l = impl_->layers[static_cast<std::size_t>(li)];
          qwen38_cuda_rmsnorm_zero_centered_f32(impl_->hidden.ptr, l.input_layernorm, c.rms_norm_eps, M, H,
                                                impl_->normed.ptr, impl_->ctx.stream);
          if (l.kind == Qwen38LayerKind::LinearAttention) {
            impl_->proj_forward_f32(l.in_proj_qkv, impl_->normed.ptr, M, impl_->qkv.ptr);
            impl_->proj_forward_f32(l.in_proj_z, impl_->normed.ptr, M, impl_->z_buf.ptr);
            impl_->proj_forward_pair_f32(l.in_proj_a, l.in_proj_b, impl_->normed.ptr, M, impl_->a_buf.ptr,
                                         impl_->b_buf.ptr, true);
            impl_->run_gdn_conv_prefill(impl_->qkv.ptr, l.conv1d_weight, M, cd, c.linear_conv_kernel_dim,
                                        tmp_sess.state_->conv_states[lin_idx].ptr, impl_->conv_out.ptr);
            impl_->gdn_prefill_f32(impl_->conv_out.ptr, impl_->z_buf.ptr, impl_->a_buf.ptr, impl_->b_buf.ptr, l.a_log,
                                   l.dt_bias, l.linear_norm_weight, c.rms_norm_eps, M, nkh, nhv, k_dim, v_dim,
                                   tmp_sess.state_->rec_states[lin_idx].ptr, impl_->core_out.ptr);
            impl_->proj_forward_f32(l.out_proj, impl_->core_out.ptr, M, impl_->residual.ptr);
            ++lin_idx;
          } else {
            impl_->proj_forward_f32(l.q_proj, impl_->normed.ptr, M, impl_->q_gate.ptr);
            impl_->proj_forward_f32(l.k_proj, impl_->normed.ptr, M, impl_->k_raw.ptr);
            impl_->proj_forward_f32(l.v_proj, impl_->normed.ptr, M, impl_->v_raw.ptr);
            if (impl_->opts.kv_fp8) {
              qwen38_cuda_full_attn_gated_f32_kvfp8(
                  impl_->q_gate.ptr, impl_->k_raw.ptr, impl_->v_raw.ptr, l.q_norm, l.k_norm, c.rms_norm_eps,
                  c.rope_theta, M, off, c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.rotary_dim,
                  tmp_sess.state_->k_caches_fp8[full_idx].ptr, tmp_sess.state_->v_caches_fp8[full_idx].ptr, L,
                  impl_->q_tmp.ptr, impl_->gate_tmp.ptr, impl_->attn_out.ptr, impl_->ctx.stream,
                  impl_->attn_split_scratch.ptr, impl_->attn_split_scratch.count, impl_->opts.use_fast_attn);
            } else {
              qwen38_cuda_full_attn_gated_f32_kvbf16(
                  impl_->q_gate.ptr, impl_->k_raw.ptr, impl_->v_raw.ptr, l.q_norm, l.k_norm, c.rms_norm_eps,
                  c.rope_theta, M, off, c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.rotary_dim,
                  tmp_sess.state_->k_caches[full_idx].ptr, tmp_sess.state_->v_caches[full_idx].ptr, L,
                  impl_->q_tmp.ptr, impl_->gate_tmp.ptr, impl_->attn_out.ptr, impl_->ctx.stream,
                  impl_->attn_split_scratch.ptr, impl_->attn_split_scratch.count, impl_->opts.use_fast_attn);
            }
            impl_->proj_forward_f32(l.o_proj, impl_->attn_out.ptr, M, impl_->residual.ptr);
            ++full_idx;
          }
          qwen38_cuda_add_residual_f32(impl_->hidden.ptr, impl_->residual.ptr,
                                       static_cast<std::size_t>(M) * static_cast<std::size_t>(H), impl_->ctx.stream);
          qwen38_cuda_rmsnorm_zero_centered_f32(impl_->hidden.ptr, l.post_attention_layernorm, c.rms_norm_eps, M, H,
                                                impl_->normed.ptr, impl_->ctx.stream);
          impl_->proj_forward_f32(l.gate_proj, impl_->normed.ptr, M, impl_->mlp_gate.ptr);
          impl_->proj_forward_f32(l.up_proj, impl_->normed.ptr, M, impl_->mlp_up.ptr);
          qwen38_cuda_swiglu_mul_f32(impl_->mlp_gate.ptr, impl_->mlp_up.ptr, impl_->mlp_gate.ptr,
                                     static_cast<std::size_t>(M) * static_cast<std::size_t>(I), impl_->ctx.stream);
          impl_->proj_forward_f32(l.down_proj, impl_->mlp_gate.ptr, M, impl_->residual.ptr);
          qwen38_cuda_add_residual_f32(impl_->hidden.ptr, impl_->residual.ptr,
                                       static_cast<std::size_t>(M) * static_cast<std::size_t>(H), impl_->ctx.stream);
        }
        const bool need_chunk =
            (req.pooling == ingine::model::EmbeddingPooling::Mean) ||
            (req.pooling == ingine::model::EmbeddingPooling::Cls && off == 0) ||
            (req.pooling == ingine::model::EmbeddingPooling::LastToken && off + M == L);
        if (!need_chunk) continue;
        const float* src = impl_->hidden.ptr;
        if (apply_final_norm) {
          qwen38_cuda_rmsnorm_zero_centered_f32(impl_->hidden.ptr, impl_->final_norm, c.rms_norm_eps, M, H,
                                                impl_->normed.ptr, impl_->ctx.stream);
          src = impl_->normed.ptr;
        }
        auto host_chunk = std::make_shared<std::vector<float>>(static_cast<std::size_t>(M) * static_cast<std::size_t>(H));
        impl_->retain_host_buf_before_async(host_chunk);
        embed_drain.armed = true;
        embed_memcpy(host_chunk->data(), src, host_chunk->size() * sizeof(float), cudaMemcpyDeviceToHost,
                     "chunk hidden D2H");
        if (!impl_->try_sync_compute_stream_noexcept()) {
          throw std::runtime_error("embed chunk hidden sync failed");
        }
        embed_drain.armed = false;
        if (req.pooling == ingine::model::EmbeddingPooling::Cls) {
          std::memcpy(seq_out->data(), host_chunk->data(), static_cast<std::size_t>(H) * sizeof(float));
        } else if (req.pooling == ingine::model::EmbeddingPooling::LastToken) {
          std::memcpy(seq_out->data(), host_chunk->data() + static_cast<std::size_t>(M - 1) * static_cast<std::size_t>(H),
                      static_cast<std::size_t>(H) * sizeof(float));
        } else {
          for (int t = 0; t < M; ++t) {
            const std::size_t base = static_cast<std::size_t>(t) * static_cast<std::size_t>(H);
            for (int d = 0; d < H; ++d) mean_acc[static_cast<std::size_t>(d)] += (*host_chunk)[base + d];
          }
        }
      }
      if (req.pooling == ingine::model::EmbeddingPooling::Mean) {
        const double inv = 1.0 / static_cast<double>(L);
        for (int d = 0; d < H; ++d) (*seq_out)[static_cast<std::size_t>(d)] = static_cast<float>(mean_acc[d] * inv);
      }
      if (pool_norm_now) ingine::l2_normalize_rows_cpu(seq_out->data(), 1, H);
      float* dst = impl_->embed_pooled_dev.ptr + static_cast<std::size_t>(idx) * static_cast<std::size_t>(H);
      impl_->retain_host_buf_before_async(seq_out);
      embed_drain.armed = true;
      embed_memcpy(dst, seq_out->data(), static_cast<std::size_t>(H) * sizeof(float), cudaMemcpyHostToDevice,
                   "seq_out H2D");
      if (!impl_->try_sync_compute_stream_noexcept()) {
        throw std::runtime_error("embed seq_out sync failed");
      }
      embed_drain.armed = false;
      ++idx;
    }
  }
  if (!impl_->try_sync_compute_stream_noexcept()) {
    throw std::runtime_error("embed prefill sync failed");
  }
  embed_drain.armed = false;
  const double prefill_sec =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t_prefill_start).count();

  double platos_sec = 0.0;
  const float* final_dev = impl_->embed_pooled_dev.ptr;
  if (req.use_platos_key) {
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    struct EvPairGuard {
      cudaEvent_t* a = nullptr;
      cudaEvent_t* b = nullptr;
      ~EvPairGuard() {
        if (a && *a) (void)cudaEventDestroy(*a);
        if (b && *b) (void)cudaEventDestroy(*b);
      }
    } ev_guard{&ev0, &ev1};
    auto check_ev = [](cudaError_t err, const char* what) {
      if (err != cudaSuccess) {
        (void)cudaGetLastError();
        throw std::runtime_error(std::string("embed platos_key ") + what + ": " + cudaGetErrorString(err));
      }
    };
    check_ev(cudaEventCreate(&ev0), "eventCreate ev0");
    check_ev(cudaEventCreate(&ev1), "eventCreate ev1");
    check_ev(cudaEventRecord(ev0, impl_->ctx.stream), "eventRecord ev0");
    impl_->platos_key_gpu->project(impl_->embed_pooled_dev.ptr, total_seqs, impl_->embed_proj_dev.ptr, req.normalize,
                                   impl_->ctx.stream);
    check_ev(cudaEventRecord(ev1, impl_->ctx.stream), "eventRecord ev1");
    check_ev(cudaEventSynchronize(ev1), "eventSynchronize ev1");
    float pk_ms = 0.0f;
    check_ev(cudaEventElapsedTime(&pk_ms, ev0, ev1), "eventElapsedTime");
    platos_sec = static_cast<double>(pk_ms) * 1e-3;
    final_dev = impl_->embed_proj_dev.ptr;
  }

  auto flat = std::make_shared<std::vector<float>>(static_cast<std::size_t>(total_seqs) * static_cast<std::size_t>(out_dim));
  impl_->retain_host_buf_before_async(flat);
  embed_drain.armed = true;
  embed_memcpy(flat->data(), final_dev, flat->size() * sizeof(float), cudaMemcpyDeviceToHost, "final flat D2H");
  if (!impl_->try_sync_compute_stream_noexcept()) {
    throw std::runtime_error("embed final flat sync failed");
  }
  embed_drain.armed = false;

  ingine::model::EmbeddingResult res;
  res.embeddings.resize(static_cast<std::size_t>(total_seqs));
  for (int b = 0; b < total_seqs; ++b) {
    const float* row = flat->data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(out_dim);
    res.embeddings[static_cast<std::size_t>(b)].assign(row, row + out_dim);
  }
  res.stats.total_prompt_tokens = total_tokens;
  res.stats.prefill_seconds = prefill_sec;
  res.stats.platos_key_seconds = platos_sec;
  res.stats.effective_tap_layer = req.tap_layer.value_or(-1);
  res.stats.output_dim = out_dim;
  res.stats.kv_slots_allocated = 0;
  res.stats.lm_head_skipped = true;
  return res;
}

void Qwen38DenseBackend::stream_prefill_thermal(Qwen38DenseSession& session, std::span<const std::int32_t> tokens,
                                                const Qwen38ThermalConfig& cfg,
                                                ingine::thermal_multi::DeepMetalMultiStore& store,
                                                Qwen38ThermalStats& stats, bool reset_first) {
  if (&session.owner_ != this) {
    throw std::invalid_argument("stream_prefill_thermal: session does not belong to this backend");
  }
  impl_->ctx.bind_to_current_thread();
  const auto& c = impl_->manifest.config;
  const int V = c.vocab_size;
  const int num_full = c.num_full_layers;
  const int kv_dim = c.full_kv_proj_out_dim();
  const int micro = cfg.micro_page_tokens;

  const auto& geom = store.geometry();
  if (geom.num_full_layers != num_full || geom.num_q_heads != c.num_attention_heads ||
      geom.num_kv_heads != c.num_key_value_heads || geom.head_dim != c.head_dim || geom.rotary_dim != c.rotary_dim ||
      micro <= 0 || geom.micro_page_tokens != micro || geom.aux_idx_dim != 0 || geom.mla_shared_kv) {
    throw std::invalid_argument(
        "stream_prefill_thermal: DeepMetalMultiStore geometry is unsupported or does not match qwen38 config");
  }
  if (cfg.vram_max_tokens <= 0 || cfg.vram_max_tokens > impl_->opts.max_ctx || cfg.vram_target_tokens <= 0 ||
      cfg.vram_target_tokens >= cfg.vram_max_tokens || cfg.n_sinks < 0 ||
      static_cast<std::int64_t>(cfg.n_sinks) + static_cast<std::int64_t>(micro) >
          static_cast<std::int64_t>(cfg.vram_max_tokens)) {
    throw std::invalid_argument("stream_prefill_thermal: invalid thermal window configuration");
  }
  for (std::int32_t tid : tokens) {
    if (tid < 0 || tid >= V) {
      throw std::invalid_argument("stream_prefill_thermal: token id out of vocab range");
    }
  }

  auto& st = *session.state_;
  // Construct call-wide guard BEFORE reset_first / scratch allocation so any OOM during scratch setup
  // invalidates `thermal_active` and sets `needs_reset` instead of publishing an active empty session.
  struct ThermalStreamCallGuard {
    Impl* impl = nullptr;
    Qwen38DenseSession::StateImpl* st = nullptr;
    bool armed = false;
    ~ThermalStreamCallGuard() {
      if (!armed || !st) return;
      if (impl) (void)impl->try_sync_compute_stream_noexcept();
      st->needs_reset = true;
      st->thermal_active = false;
      st->thermal_active_len = 0;
      st->thermal_logical_len = 0;
      st->thermal_slot_logical_pos.clear();
      st->thermal_slot_rope_pos.clear();
      st->thermal_slot_token_ids.clear();
      st->tip_logits.clear();
      st->tip_hidden_pos = -1;
      st->index.clear_tip_logits();
    }
  } stream_call_guard{impl_.get(), &st, false};

  if (reset_first) {
    stream_call_guard.armed = true;
    session.reset();
    store.clear();
    stats = Qwen38ThermalStats{};
    st.thermal_active = true;
  } else if (impl_->session_needs_reset(st) || !st.thermal_active) {
    throw std::logic_error("stream_prefill_thermal: reset_first=false on non-thermal or unreset session");
  }

  // Ensure lazily-allocated single-layer compaction scratch buffers (sized to active window, not full auto-dense ctx).
  const std::size_t stream_kv_elems = static_cast<std::size_t>(cfg.vram_max_tokens) * static_cast<std::size_t>(kv_dim);
  const std::size_t page_floats = static_cast<std::size_t>(micro) * static_cast<std::size_t>(kv_dim);
  const std::size_t all_layers_page_floats = static_cast<std::size_t>(num_full) * page_floats;
  if (!st.kv_is_fp8) {
    if (impl_->thermal_k_tmp.count < stream_kv_elems) impl_->thermal_k_tmp.allocate(stream_kv_elems);
    if (impl_->thermal_v_tmp.count < stream_kv_elems) impl_->thermal_v_tmp.allocate(stream_kv_elems);
  }
  if (impl_->thermal_k_f32_tmp.count < all_layers_page_floats) impl_->thermal_k_f32_tmp.allocate(all_layers_page_floats);
  if (impl_->thermal_v_f32_tmp.count < all_layers_page_floats) impl_->thermal_v_f32_tmp.allocate(all_layers_page_floats);
  const std::size_t need_idx_slots = static_cast<std::size_t>(std::max(cfg.vram_max_tokens, micro * 8));
  if (impl_->thermal_slots_dev.count < need_idx_slots) {
    impl_->thermal_slots_dev.allocate(need_idx_slots);
  }
  if (impl_->thermal_pos_dev.count < need_idx_slots) {
    impl_->thermal_pos_dev.allocate(need_idx_slots);
  }

  // Ensure any in-flight background packing job completes before `store` leaves scope on exception.
  struct PackerIdleGuard {
    Impl::ThermalPacker* p = nullptr;
    ~PackerIdleGuard() {
      if (p) p->wait_idle_nothrow();
    }
  } packer_guard{&impl_->thermal_packer};

  constexpr int kMaxCompactBatchPages = 8;  // <= 2048 tokens/batch => <= 192 MiB fixed pinned slab on 27B
  const int compact_batch_tokens = std::max(micro, kMaxCompactBatchPages * micro);
  const std::uint64_t q4_only_page_bytes =
      static_cast<std::uint64_t>(micro) * static_cast<std::uint64_t>(geom.parked_q4_bytes_per_token());
  const std::uint64_t meta_only_page_bytes = static_cast<std::uint64_t>(micro) * 1280ull;
  const std::uint64_t q4_page_est_bytes = q4_only_page_bytes + meta_only_page_bytes;
  const bool store_uses_pool = (impl_->cold_payload_tier != nullptr && store.cold_payload_tier() == impl_->cold_payload_tier);
  const bool cold_vram_active = store_uses_pool && impl_->parked_cache && impl_->parked_cache->vram_budget_bytes() > 0;

  struct ScopedCudaEvent {
    cudaEvent_t ev = nullptr;
    ScopedCudaEvent() {
      const cudaError_t err = cudaEventCreate(&ev);
      if (err != cudaSuccess) {
        (void)cudaGetLastError();
        throw std::runtime_error(std::string("stream_prefill_thermal cudaEventCreate failed: ") +
                                 cudaGetErrorString(err));
      }
    }
    ~ScopedCudaEvent() {
      if (ev) cudaEventDestroy(ev);
    }
  };
  ScopedCudaEvent ev_c0, ev_c1, ev_c2, ev_c3;

  const auto t_stream0 = std::chrono::steady_clock::now();
  // Clamp streaming step to the evictable window (vram_max_tokens - n_sinks - (micro - 1)) so maximal
  // micro-page eviction always leaves enough free slots for the next chunk (guaranteed >= 1 by validation above).
  const int max_evictable_step = std::max(1, cfg.vram_max_tokens - cfg.n_sinks - (micro - 1));
  const int step_cap = std::max(1, std::min(impl_->opts.prefill_chunk, max_evictable_step));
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
      // Arm BEFORE the first sub-batch parking/packer mutation so any mid-compaction failure
      // invalidates the session rather than leaving duplicate logical pages parked on retry.
      stream_call_guard.armed = true;

      // 1. Bounded chunked GPU pre-RoPE K unrotation + pinned D2H of K(F32) and V(BF16 exact).
      // Bounds pinned staging slabs to <= 8 micro-pages (<= 2048 tok) even on >= 114K-token compactions.
      for (int sub_off = 0; sub_off < evict_count; sub_off += compact_batch_tokens) {
        const int sub_count = std::min(compact_batch_tokens, evict_count - sub_off);
        const int sub_pages = sub_count / micro;
        const int sub_begin = evict_begin + sub_off;
        if (cfg.async_compaction) {
          stats.async_wait_ms += impl_->thermal_packer.wait_idle(&stats.pages_parked, &stats.async_park_ms);
        }
        if (cold_vram_active) {
          impl_->ensure_cold_vram_headroom(static_cast<std::uint64_t>(sub_pages) * q4_only_page_bytes);
        }
        const std::uint64_t sub_host_need =
            static_cast<std::uint64_t>(sub_pages) * (cold_vram_active ? meta_only_page_bytes : q4_page_est_bytes);
        const std::uint64_t extra_host_need = store_uses_pool ? sub_host_need : (store.used_ram_bytes() + sub_host_need);
        impl_->enforce_thermal_host_ram_budget(extra_host_need);

        int gpu_packed_pages = 0;
        if (impl_->opts.use_gpu_thermal_pack && cold_vram_active && !geom.mla_shared_kv && geom.aux_idx_dim == 0 &&
            (kv_dim % 32) == 0 && (!geom.hadamard_h256_kv || (kv_dim % 256) == 0)) {
          auto tier = impl_->cold_payload_tier;
          std::vector<std::shared_ptr<void>> gpu_ptrs;
          gpu_ptrs.reserve(static_cast<std::size_t>(sub_pages));
          for (int pi = 0; pi < sub_pages; ++pi) {
            void* raw = tier->alloc_payload(static_cast<std::size_t>(q4_only_page_bytes));
            if (!raw) break;
            gpu_ptrs.emplace_back(
                raw, [tier, sz = static_cast<std::size_t>(q4_only_page_bytes)](void* p) noexcept {
                  if (p && tier && tier->free_payload) tier->free_payload(p, sz);
                });
          }
          gpu_packed_pages = static_cast<int>(gpu_ptrs.size());
          if (gpu_packed_pages > 0) {
            const int n_sub_blocks = (micro + geom.sub_block_tokens - 1) / geom.sub_block_tokens;
            const std::size_t page_cent_elems =
                static_cast<std::size_t>(n_sub_blocks) * static_cast<std::size_t>(num_full) *
                static_cast<std::size_t>(kv_dim);
            const std::size_t total_cent_elems = static_cast<std::size_t>(gpu_packed_pages) * page_cent_elems;
            const std::size_t total_crc_u32 =
                static_cast<std::size_t>(gpu_packed_pages) * kQwen38Crc32cScratchU32;
            if (impl_->thermal_centroids_dev.count < total_cent_elems) {
              impl_->thermal_centroids_dev.allocate(total_cent_elems);
            }
            if (impl_->thermal_crc_dev.count < total_crc_u32) {
              impl_->thermal_crc_dev.allocate(total_crc_u32);
            }
            const std::size_t rope_cs_floats = static_cast<std::size_t>(micro) * static_cast<std::size_t>(c.rotary_dim);
            if (rope_cs_floats > 0 && impl_->thermal_rope_cs_dev.count < rope_cs_floats) {
              impl_->thermal_rope_cs_dev.allocate(rope_cs_floats);
            }

            const int gpu_count = gpu_packed_pages * micro;
            // Keep host pointer-table and D2H staging vectors alive through checked stream synchronization;
            // retain staging via pre-reserved vector if completion cannot be established during error recovery.
            struct PackHostStage {
              std::vector<std::int64_t> h_rope_pos;
              std::vector<const std::uint8_t*> h_k_fp8_ptrs;
              std::vector<const std::uint8_t*> h_v_fp8_ptrs;
              std::vector<const __nv_bfloat16*> h_k_bf16_ptrs;
              std::vector<const __nv_bfloat16*> h_v_bf16_ptrs;
              std::vector<std::uint16_t> h_centroids;
              std::vector<std::uint32_t> h_crcs;
            };
            auto pack_stage = std::make_shared<PackHostStage>();
            impl_->retain_host_buf_before_async(pack_stage);
            pack_stage->h_rope_pos.assign(st.thermal_slot_rope_pos.begin() + sub_begin,
                                          st.thermal_slot_rope_pos.begin() + sub_begin + gpu_count);
            pack_stage->h_centroids.resize(total_cent_elems);
            pack_stage->h_crcs.assign(static_cast<std::size_t>(gpu_packed_pages), 0u);
            struct PackDrainGuard {
              Impl* impl = nullptr;
              bool armed = false;
              ~PackDrainGuard() {
                if (!armed || !impl) return;
                (void)impl->try_sync_compute_stream_noexcept();
              }
            } pack_drain{impl_.get(), false};
            auto pack_memcpy_throwing = [&](void* dst, const void* src, std::size_t nbytes, cudaMemcpyKind kind,
                                            const char* what) {
              const cudaError_t err = cudaMemcpyAsync(dst, src, nbytes, kind, impl_->ctx.stream);
              if (err != cudaSuccess) {
                (void)cudaGetLastError();
                throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
              }
            };

            const bool ev_c0_ok = (cudaEventRecord(ev_c0.ev, impl_->ctx.stream) == cudaSuccess);
            if (!ev_c0_ok) (void)cudaGetLastError();
            pack_drain.armed = true;
            pack_memcpy_throwing(impl_->thermal_pos_dev.ptr, pack_stage->h_rope_pos.data(),
                                 static_cast<std::size_t>(gpu_count) * sizeof(std::int64_t), cudaMemcpyHostToDevice,
                                 "thermal pack pos H2D");
            if (st.kv_is_fp8) {
              if (impl_->thermal_k_fp8_ptrs_dev.count < static_cast<std::size_t>(num_full)) {
                impl_->thermal_k_fp8_ptrs_dev.allocate(static_cast<std::size_t>(num_full));
              }
              if (impl_->thermal_v_fp8_ptrs_dev.count < static_cast<std::size_t>(num_full)) {
                impl_->thermal_v_fp8_ptrs_dev.allocate(static_cast<std::size_t>(num_full));
              }
              pack_stage->h_k_fp8_ptrs.resize(static_cast<std::size_t>(num_full));
              pack_stage->h_v_fp8_ptrs.resize(static_cast<std::size_t>(num_full));
              for (int l = 0; l < num_full; ++l) {
                pack_stage->h_k_fp8_ptrs[static_cast<std::size_t>(l)] = st.k_caches_fp8[static_cast<std::size_t>(l)].ptr;
                pack_stage->h_v_fp8_ptrs[static_cast<std::size_t>(l)] = st.v_caches_fp8[static_cast<std::size_t>(l)].ptr;
              }
              pack_memcpy_throwing(impl_->thermal_k_fp8_ptrs_dev.ptr, pack_stage->h_k_fp8_ptrs.data(),
                                   static_cast<std::size_t>(num_full) * sizeof(const std::uint8_t*),
                                   cudaMemcpyHostToDevice, "thermal pack fp8 k ptrs H2D");
              pack_memcpy_throwing(impl_->thermal_v_fp8_ptrs_dev.ptr, pack_stage->h_v_fp8_ptrs.data(),
                                   static_cast<std::size_t>(num_full) * sizeof(const std::uint8_t*),
                                   cudaMemcpyHostToDevice, "thermal pack fp8 v ptrs H2D");
              for (int pi = 0; pi < gpu_packed_pages; ++pi) {
                qwen38_cuda_pack_thermal_page_q4_0_kvfp8(
                    impl_->thermal_k_fp8_ptrs_dev.ptr, impl_->thermal_v_fp8_ptrs_dev.ptr,
                    impl_->thermal_pos_dev.ptr + static_cast<std::size_t>(pi * micro), sub_begin + pi * micro, micro,
                    num_full, c.num_key_value_heads, c.head_dim, c.rotary_dim, c.rope_theta, geom.sub_block_tokens,
                    geom.hadamard_h256_kv, static_cast<std::uint8_t*>(gpu_ptrs[static_cast<std::size_t>(pi)].get()),
                    impl_->thermal_centroids_dev.ptr + static_cast<std::size_t>(pi) * page_cent_elems,
                    impl_->thermal_crc_dev.ptr + static_cast<std::size_t>(pi) * kQwen38Crc32cScratchU32,
                    impl_->ctx.stream, rope_cs_floats > 0 ? impl_->thermal_rope_cs_dev.ptr : nullptr);
              }
            } else {
              if (impl_->thermal_k_ptrs_dev.count < static_cast<std::size_t>(num_full)) {
                impl_->thermal_k_ptrs_dev.allocate(static_cast<std::size_t>(num_full));
              }
              if (impl_->thermal_v_ptrs_dev.count < static_cast<std::size_t>(num_full)) {
                impl_->thermal_v_ptrs_dev.allocate(static_cast<std::size_t>(num_full));
              }
              pack_stage->h_k_bf16_ptrs.resize(static_cast<std::size_t>(num_full));
              pack_stage->h_v_bf16_ptrs.resize(static_cast<std::size_t>(num_full));
              for (int l = 0; l < num_full; ++l) {
                pack_stage->h_k_bf16_ptrs[static_cast<std::size_t>(l)] = st.k_caches[static_cast<std::size_t>(l)].ptr;
                pack_stage->h_v_bf16_ptrs[static_cast<std::size_t>(l)] = st.v_caches[static_cast<std::size_t>(l)].ptr;
              }
              pack_memcpy_throwing(impl_->thermal_k_ptrs_dev.ptr, pack_stage->h_k_bf16_ptrs.data(),
                                   static_cast<std::size_t>(num_full) * sizeof(const __nv_bfloat16*),
                                   cudaMemcpyHostToDevice, "thermal pack bf16 k ptrs H2D");
              pack_memcpy_throwing(impl_->thermal_v_ptrs_dev.ptr, pack_stage->h_v_bf16_ptrs.data(),
                                   static_cast<std::size_t>(num_full) * sizeof(const __nv_bfloat16*),
                                   cudaMemcpyHostToDevice, "thermal pack bf16 v ptrs H2D");
              for (int pi = 0; pi < gpu_packed_pages; ++pi) {
                qwen38_cuda_pack_thermal_page_q4_0(
                    impl_->thermal_k_ptrs_dev.ptr, impl_->thermal_v_ptrs_dev.ptr,
                    impl_->thermal_pos_dev.ptr + static_cast<std::size_t>(pi * micro), sub_begin + pi * micro, micro,
                    num_full, c.num_key_value_heads, c.head_dim, c.rotary_dim, c.rope_theta, geom.sub_block_tokens,
                    geom.hadamard_h256_kv, static_cast<std::uint8_t*>(gpu_ptrs[static_cast<std::size_t>(pi)].get()),
                    impl_->thermal_centroids_dev.ptr + static_cast<std::size_t>(pi) * page_cent_elems,
                    impl_->thermal_crc_dev.ptr + static_cast<std::size_t>(pi) * kQwen38Crc32cScratchU32,
                    impl_->ctx.stream, rope_cs_floats > 0 ? impl_->thermal_rope_cs_dev.ptr : nullptr);
              }
            }

            pack_memcpy_throwing(pack_stage->h_centroids.data(), impl_->thermal_centroids_dev.ptr,
                                 total_cent_elems * sizeof(std::uint16_t), cudaMemcpyDeviceToHost,
                                 "thermal pack centroids D2H");
            for (int pi = 0; pi < gpu_packed_pages; ++pi) {
              pack_memcpy_throwing(&pack_stage->h_crcs[static_cast<std::size_t>(pi)],
                                   impl_->thermal_crc_dev.ptr + static_cast<std::size_t>(pi) * kQwen38Crc32cScratchU32 +
                                       static_cast<std::size_t>(kQwen38Crc32cChunks),
                                   sizeof(std::uint32_t), cudaMemcpyDeviceToHost, "thermal pack crc D2H");
            }
            const bool ev_c1_ok = ev_c0_ok && (cudaEventRecord(ev_c1.ev, impl_->ctx.stream) == cudaSuccess);
            if (!ev_c1_ok) (void)cudaGetLastError();
            const cudaError_t sync_err = cudaStreamSynchronize(impl_->ctx.stream);
            if (sync_err != cudaSuccess) {
              (void)cudaGetLastError();
              throw std::runtime_error(std::string("thermal pack sync failed: ") + cudaGetErrorString(sync_err));
            }
            impl_->release_retained_host_bufs_after_sync();
            pack_drain.armed = false;
            if (ev_c1_ok) {
              float gpu_pack_ms = 0.0f;
              if (cudaEventElapsedTime(&gpu_pack_ms, ev_c0.ev, ev_c1.ev) == cudaSuccess) {
                stats.compact_gpu_ms += static_cast<double>(gpu_pack_ms);
              } else {
                (void)cudaGetLastError();
              }
            }

            for (int pi = 0; pi < gpu_packed_pages; ++pi) {
              std::vector<std::uint16_t> page_cent(
                  pack_stage->h_centroids.begin() +
                      static_cast<std::ptrdiff_t>(static_cast<std::size_t>(pi) * page_cent_elems),
                  pack_stage->h_centroids.begin() +
                      static_cast<std::ptrdiff_t>(static_cast<std::size_t>(pi + 1) * page_cent_elems));
              std::vector<std::int32_t> page_tids(
                  st.thermal_slot_token_ids.begin() + sub_begin + pi * micro,
                  st.thermal_slot_token_ids.begin() + sub_begin + (pi + 1) * micro);
              const std::int64_t logical_start =
                  st.thermal_slot_logical_pos[static_cast<std::size_t>(sub_begin + pi * micro)];
              const int pid = store.park_page_prepacked_external(
                  logical_start, micro, std::move(gpu_ptrs[static_cast<std::size_t>(pi)]),
                  static_cast<std::size_t>(q4_only_page_bytes), pack_stage->h_crcs[static_cast<std::size_t>(pi)],
                  std::move(page_cent), 1.0, &page_tids);
              if (pid < 0) {
                throw std::runtime_error(
                    "stream_prefill_thermal: DeepMetalMultiStore::park_page_prepacked_external failed");
              }
              ++stats.pages_parked;
            }
          }
        }

        if (gpu_packed_pages < sub_pages) {
          const int rem_pages = sub_pages - gpu_packed_pages;
          const int rem_count = rem_pages * micro;
          const int rem_begin = sub_begin + gpu_packed_pages * micro;
          const std::size_t sub_kv_floats = static_cast<std::size_t>(rem_count) * static_cast<std::size_t>(kv_dim);
          if (impl_->thermal_k_f32_tmp.count < sub_kv_floats) impl_->thermal_k_f32_tmp.allocate(sub_kv_floats);
          impl_->thermal_packer.host_k_slab.ensure(static_cast<std::size_t>(num_full) * sub_kv_floats);
          impl_->thermal_packer.host_v_slab.ensure(static_cast<std::size_t>(num_full) * sub_kv_floats);

          const bool ev_c0_ok = (cudaEventRecord(ev_c0.ev, impl_->ctx.stream) == cudaSuccess);
          if (!ev_c0_ok) (void)cudaGetLastError();
          auto cpu_rope_stage = std::make_shared<std::vector<std::int64_t>>(
              st.thermal_slot_rope_pos.begin() + rem_begin,
              st.thermal_slot_rope_pos.begin() + rem_begin + rem_count);
          // Retain the rope H2D source AND both CPU compaction D2H slab backings BEFORE issuing any async
          // copy so growth, eviction, or teardown never frees DMA destinations across an unverified drain.
          impl_->retain_host_buf_before_async(cpu_rope_stage);
          impl_->retain_host_buf_before_async(impl_->thermal_packer.host_k_slab.owner());
          impl_->retain_host_buf_before_async(impl_->thermal_packer.host_v_slab.owner());
          auto checked_cpu_memcpy = [&](void* dst, const void* src, std::size_t nbytes, cudaMemcpyKind kind,
                                        const char* what) {
            const cudaError_t err = cudaMemcpyAsync(dst, src, nbytes, kind, impl_->ctx.stream);
            if (err != cudaSuccess) {
              (void)cudaGetLastError();
              throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
            }
          };
          checked_cpu_memcpy(impl_->thermal_pos_dev.ptr, cpu_rope_stage->data(),
                             static_cast<std::size_t>(rem_count) * sizeof(std::int64_t), cudaMemcpyHostToDevice,
                             "thermal cpu compact pos H2D");
          for (int l = 0; l < num_full; ++l) {
            const std::size_t lu = static_cast<std::size_t>(l);
            if (st.kv_is_fp8) {
              if (impl_->thermal_v_tmp.count < sub_kv_floats && !impl_->thermal_v_tmp.try_allocate(sub_kv_floats)) {
                throw std::runtime_error("thermal cpu compact v_tmp VRAM alloc failed");
              }
              qwen38_cuda_unrotate_k_fp8_to_f32(st.k_caches_fp8[lu].ptr, impl_->thermal_pos_dev.ptr, rem_begin,
                                                rem_count, c.num_key_value_heads, c.head_dim, c.rotary_dim,
                                                c.rope_theta, impl_->thermal_k_f32_tmp.ptr, impl_->ctx.stream);
              qwen38_cuda_fp8_to_bf16(st.v_caches_fp8[lu].ptr +
                                          static_cast<std::size_t>(rem_begin) * static_cast<std::size_t>(kv_dim),
                                      impl_->thermal_v_tmp.ptr, sub_kv_floats, impl_->ctx.stream);
              checked_cpu_memcpy(impl_->thermal_packer.host_k_slab.data() + lu * sub_kv_floats,
                                 impl_->thermal_k_f32_tmp.ptr, sub_kv_floats * sizeof(float), cudaMemcpyDeviceToHost,
                                 "thermal cpu compact fp8 k D2H");
              checked_cpu_memcpy(impl_->thermal_packer.host_v_slab.data() + lu * sub_kv_floats,
                                 impl_->thermal_v_tmp.ptr, sub_kv_floats * sizeof(std::uint16_t),
                                 cudaMemcpyDeviceToHost, "thermal cpu compact fp8 v D2H");
            } else {
              qwen38_cuda_unrotate_k_bf16_to_f32(st.k_caches[lu].ptr, impl_->thermal_pos_dev.ptr, rem_begin, rem_count,
                                                 c.num_key_value_heads, c.head_dim, c.rotary_dim, c.rope_theta,
                                                 impl_->thermal_k_f32_tmp.ptr, impl_->ctx.stream);
              checked_cpu_memcpy(impl_->thermal_packer.host_k_slab.data() + lu * sub_kv_floats,
                                 impl_->thermal_k_f32_tmp.ptr, sub_kv_floats * sizeof(float), cudaMemcpyDeviceToHost,
                                 "thermal cpu compact bf16 k D2H");
              checked_cpu_memcpy(impl_->thermal_packer.host_v_slab.data() + lu * sub_kv_floats,
                                 st.v_caches[lu].ptr +
                                     static_cast<std::size_t>(rem_begin) * static_cast<std::size_t>(kv_dim),
                                 sub_kv_floats * sizeof(std::uint16_t), cudaMemcpyDeviceToHost,
                                 "thermal cpu compact bf16 v D2H");
            }
          }
          const bool ev_c1_ok = ev_c0_ok && (cudaEventRecord(ev_c1.ev, impl_->ctx.stream) == cudaSuccess);
          if (!ev_c1_ok) (void)cudaGetLastError();
          if (!impl_->try_sync_compute_stream_noexcept()) {
            throw std::runtime_error("stream_prefill_thermal cpu compact D2H sync failed");
          }
          if (ev_c1_ok) {
            float gpu_d2h_ms = 0.0f;
            if (cudaEventElapsedTime(&gpu_d2h_ms, ev_c0.ev, ev_c1.ev) == cudaSuccess) {
              stats.compact_gpu_ms += static_cast<double>(gpu_d2h_ms);
            } else {
              (void)cudaGetLastError();
            }
          }

          Impl::ThermalPacker::Job job;
          job.store = &store;
          job.evict_count = rem_count;
          job.micro = micro;
          job.num_full = num_full;
          job.kv_dim = kv_dim;
          job.page_logical_starts.resize(static_cast<std::size_t>(rem_pages));
          for (int pi = 0; pi < rem_pages; ++pi) {
            job.page_logical_starts[static_cast<std::size_t>(pi)] =
                st.thermal_slot_logical_pos[static_cast<std::size_t>(rem_begin + pi * micro)];
          }
          job.batch_token_ids.assign(st.thermal_slot_token_ids.begin() + rem_begin,
                                     st.thermal_slot_token_ids.begin() + rem_begin + rem_count);
          job.k_slab_keep = impl_->thermal_packer.host_k_slab.owner();
          job.v_slab_keep = impl_->thermal_packer.host_v_slab.owner();
          job.k_slab_ptr = impl_->thermal_packer.host_k_slab.data();
          job.v_slab_ptr = impl_->thermal_packer.host_v_slab.data();

          if (cfg.async_compaction) {
            impl_->thermal_packer.submit(std::move(job));
          } else {
            const auto tp0 = std::chrono::steady_clock::now();
            stats.pages_parked += impl_->thermal_packer.execute_job(job);
            stats.async_park_ms +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
          }
        }
      }

      // 2. Compact surviving VRAM rows ([0..evict_begin) + [evict_begin+evict_count..active_len)) on GPU.
      const int keep_count = st.thermal_active_len - evict_count;
      struct ShiftHostStage {
        std::vector<int> src_slots;
        std::vector<std::int64_t> delta_pos;
      };
      impl_->reserve_retained_host_bufs(1u);
      auto shift_stage = std::make_shared<ShiftHostStage>();
      shift_stage->src_slots.resize(static_cast<std::size_t>(keep_count));
      shift_stage->delta_pos.assign(static_cast<std::size_t>(keep_count), 0);
      std::vector<std::int64_t> new_logical(static_cast<std::size_t>(keep_count));
      std::vector<std::int64_t> new_rope(static_cast<std::size_t>(keep_count));
      std::vector<std::int32_t> new_tids(static_cast<std::size_t>(keep_count));

      for (int i = 0; i < evict_begin; ++i) {
        shift_stage->src_slots[static_cast<std::size_t>(i)] = i;
        shift_stage->delta_pos[static_cast<std::size_t>(i)] = 0;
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
        shift_stage->src_slots[static_cast<std::size_t>(new_s)] = old_s;
        shift_stage->delta_pos[static_cast<std::size_t>(new_s)] = new_r - old_r;
        new_logical[static_cast<std::size_t>(new_s)] = st.thermal_slot_logical_pos[static_cast<std::size_t>(old_s)];
        new_rope[static_cast<std::size_t>(new_s)] = new_r;
        new_tids[static_cast<std::size_t>(new_s)] = st.thermal_slot_token_ids[static_cast<std::size_t>(old_s)];
      }

      auto checked_shift_memcpy = [&](void* dst, const void* src, std::size_t nbytes, cudaMemcpyKind kind,
                                      const char* what) {
        const cudaError_t err = cudaMemcpyAsync(dst, src, nbytes, kind, impl_->ctx.stream);
        if (err != cudaSuccess) {
          (void)cudaGetLastError();
          throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
        }
      };
      // Retain shift_stage BEFORE the first H2D upload so any failure on the second upload cannot
      // destroy shift_stage while the first upload is still unverified on the stream.
      impl_->retain_host_buf_before_async(shift_stage);
      stream_call_guard.armed = true;
      const bool ev_c2_ok = (cudaEventRecord(ev_c2.ev, impl_->ctx.stream) == cudaSuccess);
      if (!ev_c2_ok) (void)cudaGetLastError();
      checked_shift_memcpy(impl_->thermal_slots_dev.ptr, shift_stage->src_slots.data(),
                           static_cast<std::size_t>(keep_count) * sizeof(int), cudaMemcpyHostToDevice,
                           "thermal compact src_slots H2D");
      checked_shift_memcpy(impl_->thermal_pos_dev.ptr, shift_stage->delta_pos.data(),
                           static_cast<std::size_t>(keep_count) * sizeof(std::int64_t), cudaMemcpyHostToDevice,
                           "thermal compact delta_pos H2D");
      if (st.kv_is_fp8) {
        const std::size_t keep_elems = static_cast<std::size_t>(keep_count) * static_cast<std::size_t>(kv_dim);
        if (impl_->thermal_k_fp8_tmp.count < keep_elems && !impl_->thermal_k_fp8_tmp.try_allocate(keep_elems)) {
          throw std::runtime_error("thermal compact k_fp8_tmp VRAM alloc failed");
        }
        if (impl_->thermal_v_fp8_tmp.count < keep_elems && !impl_->thermal_v_fp8_tmp.try_allocate(keep_elems)) {
          throw std::runtime_error("thermal compact v_fp8_tmp VRAM alloc failed");
        }
        for (int l = 0; l < num_full; ++l) {
          qwen38_cuda_rerotate_copy_k_fp8(st.k_caches_fp8[static_cast<std::size_t>(l)].ptr, impl_->thermal_slots_dev.ptr,
                                          impl_->thermal_pos_dev.ptr, keep_count, c.num_key_value_heads, c.head_dim,
                                          c.rotary_dim, c.rope_theta, impl_->thermal_k_fp8_tmp.ptr, impl_->ctx.stream);
          qwen38_cuda_gather_rows_u8(st.v_caches_fp8[static_cast<std::size_t>(l)].ptr, impl_->thermal_slots_dev.ptr,
                                     keep_count, kv_dim, impl_->thermal_v_fp8_tmp.ptr, impl_->ctx.stream);
          checked_shift_memcpy(st.k_caches_fp8[static_cast<std::size_t>(l)].ptr, impl_->thermal_k_fp8_tmp.ptr,
                               keep_elems, cudaMemcpyDeviceToDevice, "thermal compact k_fp8 D2D");
          checked_shift_memcpy(st.v_caches_fp8[static_cast<std::size_t>(l)].ptr, impl_->thermal_v_fp8_tmp.ptr,
                               keep_elems, cudaMemcpyDeviceToDevice, "thermal compact v_fp8 D2D");
        }
      } else {
        const std::size_t copy_bytes =
            static_cast<std::size_t>(keep_count) * static_cast<std::size_t>(kv_dim) * sizeof(__nv_bfloat16);
        for (int l = 0; l < num_full; ++l) {
          qwen38_cuda_rerotate_copy_k_bf16(st.k_caches[static_cast<std::size_t>(l)].ptr, impl_->thermal_slots_dev.ptr,
                                           impl_->thermal_pos_dev.ptr, keep_count, c.num_key_value_heads, c.head_dim,
                                           c.rotary_dim, c.rope_theta, impl_->thermal_k_tmp.ptr, impl_->ctx.stream);
          qwen38_cuda_gather_rows_bf16(st.v_caches[static_cast<std::size_t>(l)].ptr, impl_->thermal_slots_dev.ptr,
                                       keep_count, kv_dim, impl_->thermal_v_tmp.ptr, impl_->ctx.stream);
          checked_shift_memcpy(st.k_caches[static_cast<std::size_t>(l)].ptr, impl_->thermal_k_tmp.ptr, copy_bytes,
                               cudaMemcpyDeviceToDevice, "thermal compact k_bf16 D2D");
          checked_shift_memcpy(st.v_caches[static_cast<std::size_t>(l)].ptr, impl_->thermal_v_tmp.ptr, copy_bytes,
                               cudaMemcpyDeviceToDevice, "thermal compact v_bf16 D2D");
        }
      }
      const bool ev_c3_ok = ev_c2_ok && (cudaEventRecord(ev_c3.ev, impl_->ctx.stream) == cudaSuccess);
      if (!ev_c3_ok) (void)cudaGetLastError();
      if (!impl_->try_sync_compute_stream_noexcept()) {
        throw std::runtime_error("stream_prefill_thermal compaction shift sync failed");
      }
      if (ev_c3_ok) {
        float gpu_shift_ms = 0.0f;
        if (cudaEventElapsedTime(&gpu_shift_ms, ev_c2.ev, ev_c3.ev) == cudaSuccess) {
          stats.compact_gpu_ms += static_cast<double>(gpu_shift_ms);
        } else {
          (void)cudaGetLastError();
        }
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
    Impl::ensure_thermal_slot_capacity(st, static_cast<std::size_t>(M));
    stream_call_guard.armed = true;
    impl_->forward_chunk_thermal(session, chunk, phys_pos, rope_pos, false, nullptr, nullptr, 0);

    for (int i = 0; i < M; ++i) {
      st.thermal_slot_logical_pos.push_back(st.thermal_logical_len + static_cast<std::int64_t>(i));
      st.thermal_slot_rope_pos.push_back(rope_pos + static_cast<std::int64_t>(i));
      st.thermal_slot_token_ids.push_back(chunk[static_cast<std::size_t>(i)]);
    }
    st.thermal_active_len += M;
    st.thermal_logical_len += M;
  }

  if (!impl_->try_sync_compute_stream_noexcept()) {
    throw std::runtime_error("stream_prefill_thermal final compute-stream sync failed");
  }
  if (cfg.async_compaction) {
    stats.async_wait_ms += impl_->thermal_packer.wait_idle(&stats.pages_parked, &stats.async_park_ms);
  }
  stream_call_guard.armed = false;
  stats.stream_prefill_ms +=
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_stream0).count();
  stats.logical_tokens_streamed = st.thermal_logical_len;
  stats.active_vram_tokens = st.thermal_active_len;
  stats.parked_ram_tokens = store.total_parked_tokens();
  stats.parked_ram_bytes = store.used_ram_bytes();
  stats.footprint = ingine::thermal_multi::compute_multi_footprint(
      geom, st.thermal_logical_len, st.thermal_active_len, store.total_parked_tokens(), false);
}

void Qwen38DenseBackend::rehydrate_and_generate_thermal(Qwen38DenseSession& session,
                                                        std::span<const std::int32_t> query_tokens, int max_new_tokens,
                                                        std::span<const std::int32_t> stop_ids,
                                                        const Qwen38ThermalConfig& cfg,
                                                        const ingine::thermal_multi::DeepMetalMultiStore& store,
                                                        std::vector<std::int32_t>& out_tokens,
                                                        Qwen38ThermalStats& stats) {
  if (&session.owner_ != this) {
    throw std::invalid_argument("rehydrate_and_generate_thermal: session does not belong to this backend");
  }
  impl_->ctx.bind_to_current_thread();
  out_tokens.clear();
  if (query_tokens.empty() || max_new_tokens <= 0) {
    throw std::invalid_argument("rehydrate_and_generate_thermal: empty query_tokens or max_new_tokens <= 0");
  }
  const int V = impl_->manifest.config.vocab_size;
  auto& st = *session.state_;
  std::vector<float> logits;
  impl_->thermal_rehydrate_and_prefill_query(session, query_tokens, max_new_tokens, cfg, store, logits, stats);

  // 7. Greedy argmax decode with strict finite-logit accounting (no silent NaN clamping).
  const auto t_dec0 = std::chrono::steady_clock::now();
  auto pick_greedy_checked = [&](const std::vector<float>& lg, std::int32_t& tok_out) -> bool {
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
  ingine::model::LoopDetectorConfig loop_cfg = cfg.loop_guard;
  loop_cfg.backend_supports_ban = false;
  loop_cfg.backend_supports_rollback = false;
  ingine::model::ExactTokenLoopDetector loop_det(loop_cfg);
  for (int step = 0; step < max_new_tokens; ++step) {
    std::int32_t next_tok = 0;
    if (!pick_greedy_checked(logits, next_tok)) {
      ++stats.nonfinite_decode_steps;
      break;
    }
    ++stats.finite_decode_steps;
    out_tokens.push_back(next_tok);
    const bool loop_stop = cfg.loop_guard.enabled() &&
                           loop_det.push(next_tok, {stop_tracker.in_thinking(), false, false}).should_stop;
    if (stop_tracker.should_stop(next_tok, stop_ids) || loop_stop) break;
    if (step + 1 == max_new_tokens) break;

    impl_->decode_single_tok[0] = next_tok;
    const int phys_pos = st.thermal_active_len;
    const std::int64_t rope_pos = (cfg.rope_mode == ingine::thermal_multi::SparseRopeMode::CompactSlotPos)
                                      ? static_cast<std::int64_t>(phys_pos)
                                      : st.thermal_logical_len;
    Impl::ensure_thermal_slot_capacity(st, 1u);
    struct ThermalRehydStepGuard {
      Impl* impl = nullptr;
      Qwen38DenseSession::StateImpl* st = nullptr;
      bool armed = true;
      ~ThermalRehydStepGuard() {
        if (!armed || !st) return;
        if (impl) (void)impl->try_sync_compute_stream_noexcept();
        st->needs_reset = true;
        st->thermal_active = false;
        st->thermal_active_len = 0;
        st->thermal_logical_len = 0;
        st->thermal_slot_logical_pos.clear();
        st->thermal_slot_rope_pos.clear();
        st->thermal_slot_token_ids.clear();
        st->tip_logits.clear();
        st->tip_hidden_pos = -1;
        st->index.clear_tip_logits();
      }
    } step_guard{impl_.get(), &st, true};
    impl_->forward_chunk_thermal(session, impl_->decode_single_tok, phys_pos, rope_pos, true, &logits, nullptr, 0);
    st.thermal_slot_logical_pos.push_back(st.thermal_logical_len);
    st.thermal_slot_rope_pos.push_back(rope_pos);
    st.thermal_slot_token_ids.push_back(next_tok);
    st.thermal_active_len += 1;
    st.thermal_logical_len += 1;
    step_guard.armed = false;
  }
  stats.decode_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
  stats.active_vram_tokens = st.thermal_active_len;
}

bool Qwen38DenseBackend::has_qsa_sidecar() const noexcept { return impl_->qsa_gpu != nullptr; }

ingine::QsaDecodeStats Qwen38DenseBackend::qsa_decode_stats() const noexcept { return impl_->qsa_stats; }

void Qwen38DenseBackend::reset_qsa_decode_stats() noexcept {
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

void Qwen38DenseBackend::set_qsa_top_k_override(std::optional<int> budget_tokens) {
  if (budget_tokens.has_value() && *budget_tokens < 0) {
    throw std::invalid_argument("set_qsa_top_k_override requires budget_tokens >= 0");
  }
  impl_->qsa_top_k_override = budget_tokens;
  if (impl_->qsa_stats.enabled) {
    impl_->qsa_stats.top_k_tokens = impl_->effective_qsa_top_k();
  }
}

std::string Qwen38DenseBackend::core_weights_sha256() const {
  impl_->ctx.bind_to_current_thread();
  if (!impl_->try_sync_compute_stream_noexcept()) {
    throw std::runtime_error("core_weights_sha256 stream sync failed");
  }
  constexpr std::size_t kChunkBytes = 16ull << 20;
  std::vector<std::uint8_t> buf(kChunkBytes);
  std::string combined;
  auto hash_dev_range = [&](const void* dev_ptr, std::size_t total_bytes) {
    const auto* base = static_cast<const std::uint8_t*>(dev_ptr);
    for (std::size_t off = 0; off < total_bytes; off += kChunkBytes) {
      const std::size_t n = std::min(kChunkBytes, total_bytes - off);
      const cudaError_t err = cudaMemcpy(buf.data(), base + off, n, cudaMemcpyDeviceToHost);
      if (err != cudaSuccess) {
        (void)cudaGetLastError();
        throw std::runtime_error(std::string("core_weights_sha256 cudaMemcpy failed: ") + cudaGetErrorString(err));
      }
      combined += ingine::qsa_sha256_hex(buf.data(), n);
    }
  };
  if (impl_->weights_arena.count > 0) {
    hash_dev_range(impl_->weights_arena.ptr, impl_->weights_arena.count * sizeof(std::uint8_t));
  }
  if (impl_->f32_arena.count > 0) {
    hash_dev_range(impl_->f32_arena.ptr, impl_->f32_arena.count * sizeof(float));
  }
  if (impl_->p1_3bpw_stats.streaming_loaded) {
    if (impl_->p1_wpack_arena.count > 0) {
      hash_dev_range(impl_->p1_wpack_arena.ptr, impl_->p1_wpack_arena.count * sizeof(std::uint32_t));
    }
    if (impl_->p1_wscale_arena.count > 0) {
      hash_dev_range(impl_->p1_wscale_arena.ptr, impl_->p1_wscale_arena.count * sizeof(__half));
    }
  }
  return ingine::qsa_sha256_hex(combined.data(), combined.size());
}

ingine::QsaWidenAuditTrace Qwen38DenseBackend::generate_with_qsa_widen(
    std::span<const std::int32_t> prompt_ids, int max_new_tokens, const ingine::model::Sampling& sampling,
    std::span<const std::int32_t> stop_ids, bool is_verifiable,
    const std::function<std::string(std::span<const std::int32_t>)>& detokenize_fn,
    const std::function<ingine::QsaVerifyOutcome(const std::string&)>& verifier_fn,
    const ingine::QsaWidenSchedule* schedule_override, Qwen38DenseSession* session) {
  if (prompt_ids.empty() || max_new_tokens <= 0) {
    throw std::invalid_argument("generate_with_qsa_widen requires non-empty prompt and max_new_tokens > 0");
  }
  if (!detokenize_fn) {
    throw std::invalid_argument("generate_with_qsa_widen requires detokenize_fn");
  }

  if (session != nullptr && &session->owner_ != this) {
    throw std::invalid_argument("generate_with_qsa_widen: session does not belong to this backend");
  }
  Qwen38DenseSession& sess = (session != nullptr) ? *session : *impl_->default_session;
  const int V = manifest().config.vocab_size;

  ingine::QsaWidenSchedule eff_sched;
  if (schedule_override != nullptr && !schedule_override->empty()) {
    eff_sched = *schedule_override;
  } else if (!impl_->qsa_widen_schedule.empty()) {
    eff_sched = impl_->qsa_widen_schedule;
  } else {
    const int base_k = impl_->effective_qsa_top_k();
    eff_sched = ingine::QsaWidenSchedule::parse(base_k > 0 ? std::to_string(base_k) : "dense");
  }

  const auto prev_override = impl_->qsa_top_k_override;
  struct OverrideGuard {
    std::optional<int>& slot;
    std::optional<int> saved;
    ~OverrideGuard() { slot = saved; }
  } guard{impl_->qsa_top_k_override, prev_override};

  // Prefill prompt prefix [0..S-1) ONCE; checkpoint at S-1 so every widen rung evaluates the final
  // query token AND all generated tokens at the rung's exact QSA budget with zero re-prefill.
  const std::size_t S = prompt_ids.size();
  const std::size_t prefix_len = (S > 1) ? (S - 1) : 0;
  sess.reset();
  if (prefix_len > 0) {
    impl_->forward_range(sess, prompt_ids.subspan(0, prefix_len), {}, true, {}, nullptr, {}, false);
    if (is_verifiable) {
      (void)sess.save_checkpoint();
    }
  }

  std::size_t attempt_no = 0;
  auto run_attempt = [&](int budget_tokens) -> ingine::QsaWidenAttemptResult {
    if (attempt_no > 0) {
      if (prefix_len > 0) {
        sess.truncate(prefix_len);
      } else {
        sess.reset();
      }
    }
    ++attempt_no;

    impl_->qsa_top_k_override = budget_tokens;
    const std::uint64_t att_before = impl_->qsa_stats.attended_kv_tokens;
    const std::uint64_t den_before = impl_->qsa_stats.dense_kv_tokens;

    std::mt19937_64 rng(sampling.seed.value_or(0x9e3779b97f4a7c15ull));
    std::int32_t next_tok = 0;
    const std::array<std::int32_t, 1> last_prompt_tok = {prompt_ids.back()};
    const std::array<int, 1> last_cap = {static_cast<int>(S - 1)};
    impl_->forward_range(
        sess, last_prompt_tok, last_cap, false,
        [&](const ingine::model::LogitStep& st) {
          const std::int32_t f0 = sampling.forced.empty() ? -1 : sampling.forced[0];
          next_tok = sample_token_from_logits(st.logits, V, sampling, rng, f0);
        },
        nullptr, {}, true);

    std::vector<std::int32_t> generated;
    generated.reserve(static_cast<std::size_t>(max_new_tokens));
    ingine::model::StopChannelTracker stop_tracker(sampling.stop_channel);
    stop_tracker.prime(prompt_ids);
    ingine::model::LoopDetectorConfig loop_cfg = sampling.loop_guard;
    loop_cfg.backend_supports_ban = false;
    loop_cfg.backend_supports_rollback = false;
    ingine::model::ExactTokenLoopDetector loop_det(loop_cfg);
    for (int i = 0; i < max_new_tokens; ++i) {
      const std::int32_t emit = next_tok;
      if (sampling.logit_masker) sampling.logit_masker->advance(emit);
      generated.push_back(emit);
      const bool loop_stop = sampling.loop_guard.enabled() &&
                             loop_det.push(emit, {stop_tracker.in_thinking(), false, false}).should_stop;
      const bool stopped = stop_tracker.should_stop(emit, stop_ids) || loop_stop;
      if (i + 1 == max_new_tokens || stopped) break;
      impl_->decode_single_tok[0] = emit;
      const std::array<int, 1> cur_cap = {static_cast<int>(sess.committed_tokens().size())};
      impl_->forward_range(
          sess, impl_->decode_single_tok, cur_cap, false,
          [&](const ingine::model::LogitStep& st) {
            const std::int32_t fi =
                (!sampling.forced.empty() && static_cast<std::size_t>(i + 1) < sampling.forced.size())
                    ? sampling.forced[static_cast<std::size_t>(i + 1)]
                    : -1;
            next_tok = sample_token_from_logits(st.logits, V, sampling, rng, fi);
          },
          nullptr, {}, false);
    }

    ingine::QsaWidenAttemptResult out;
    out.output_text = detokenize_fn(generated);
    out.attended_kv_tokens = impl_->qsa_stats.attended_kv_tokens - att_before;
    out.dense_kv_tokens = impl_->qsa_stats.dense_kv_tokens - den_before;
    return out;
  };

  ingine::QsaWidenAuditTrace trace = ingine::run_qsa_widen_on_fail(eff_sched, is_verifiable, run_attempt, verifier_fn);
  if (impl_->qsa_stats.enabled) {
    impl_->qsa_stats.widen_queries += 1;
    impl_->qsa_stats.widen_fires += static_cast<std::uint64_t>(trace.widen_fires);
    if (trace.committed) impl_->qsa_stats.widen_commits += 1;
    for (const auto& e : trace.entries) {
      if (!e.verifier_passed) impl_->qsa_stats.widen_tombstones += 1;
    }
    if (trace.used_dense_fallback) impl_->qsa_stats.widen_dense_fallbacks += 1;
  }
  return trace;
}

void register_qwen38_cuda_backend() {
  static std::once_flag once;
  std::call_once(once, []() {
    auto& reg = ingine::model::BackendRegistry::instance();
    if (reg.find(ingine::model::ModelFamily::Qwen3_5).has_value()) return;
    reg.register_backend(ingine::model::BackendRegistration{
        ingine::model::ModelFamily::Qwen3_5,
        "qwen38-dense",
        [](const ingine::model::RuntimeOptions& options) -> std::unique_ptr<ingine::model::ModelBackend> {
          const Qwen38RuntimeDispatchPlan plan =
              resolve_qwen38_runtime_options(options, /*allow_unpinned=*/options.deep_allow_unverified);
          Qwen38DenseLoadOptions load_opts;
          load_opts.model_dir = plan.normalized_options.model_dir;
          load_opts.max_ctx = plan.phys_max_ctx;
          load_opts.logical_max_ctx = plan.max_ctx;
          load_opts.prefill_chunk = plan.prefill_chunk;
          load_opts.max_batch = plan.max_batch;
          load_opts.verify_pins = plan.verify_pins;
          load_opts.use_calibrated_fp8 = plan.use_calibrated_fp8;
          load_opts.prefix_cache = plan.prefix_cache;
          load_opts.use_tc_prefill = plan.use_tc_prefill;
          load_opts.allow_tc_sm120 = plan.allow_tc_sm120;
          if (!options.phase1_3bpw_mode.empty() && options.phase1_3bpw_mode != "off") {
            // Keep loaded weights un-repacked and enable Stage a9 zero-peak streaming 3.000 bpw load
            // so BF16 checkpoints never spike physical VRAM to full BF16 size.
            load_opts.allow_tc_sm120 = false;
            load_opts.phase1_3bpw.enabled = true;
            if (options.phase1_3bpw_mode == "8gon") {
              load_opts.phase1_3bpw.use_weyl_a2_codebook = false;
            } else if (options.phase1_3bpw_mode == "weyl_a2") {
              load_opts.phase1_3bpw.use_weyl_a2_codebook = true;
            } else {
              throw std::invalid_argument("invalid --phase1-3bpw mode '" + options.phase1_3bpw_mode +
                                          "' (expected off|8gon|weyl_a2)");
            }
            load_opts.phase1_3bpw.use_wht64_ptq = options.phase1_3bpw_wht64;
            load_opts.phase1_3bpw.mlp_only = options.phase1_3bpw_mlp_only;
            load_opts.phase1_3bpw.streaming_load = true;
          }
          if (options.phase1_telescoping_collar) {
            load_opts.phase1_telescoping_collar.enabled = true;
            load_opts.phase1_telescoping_collar.is_3to1_hybrid_arch = true;
          }
          load_opts.park_mb = plan.park_mb;
          load_opts.park_host_mb = plan.park_host_mb;
          load_opts.kv_fp8 = plan.kv_fp8;
          load_opts.thermal_enabled = plan.thermal_enabled;
          load_opts.auto_size_dense_window = plan.auto_size_dense_window;
          load_opts.thermal_vram_max_tokens = plan.thermal_vram_max_tokens;
          load_opts.thermal_vram_target_tokens = plan.thermal_vram_target_tokens;
          load_opts.thermal_q_tail_tokens = plan.thermal_q_tail_tokens;
          load_opts.thermal_host_ram_cap_bytes = plan.thermal_host_ram_cap_bytes;
          load_opts.platos_key = plan.normalized_options.platos_key;
          load_opts.platos_key_metadata = plan.normalized_options.platos_key_metadata;
          load_opts.qsa_sidecar = plan.qsa_sidecar;
          load_opts.qsa_top_k = plan.qsa_top_k;
          load_opts.qsa_block_size = plan.qsa_block_size;
          load_opts.qsa_sink_tokens = plan.qsa_sink_tokens;
          load_opts.qsa_local_tokens = plan.qsa_local_tokens;
          load_opts.qsa_widen_schedule = plan.qsa_widen_schedule;
          load_opts.ngram_draft = plan.ngram_draft;
          if (const char* env_ps = std::getenv("INGINE_QWEN38_PRE_SUFFIX_CKPT"); env_ps && env_ps[0] == '0') {
            load_opts.pre_suffix_checkpoint = false;
          }
          if (const char* env_fa = std::getenv("INGINE_QWEN38_FAST_ATTN"); env_fa && env_fa[0] == '0') {
            load_opts.use_fast_attn = false;
          }
          if (const char* env_tc = std::getenv("INGINE_QWEN38_TC_PREFILL"); env_tc && env_tc[0] == '0') {
            load_opts.use_tc_prefill = false;
          }
          if (const char* env_sm120 = std::getenv("INGINE_QWEN38_TC_SM120"); env_sm120 && env_sm120[0] == '0') {
            load_opts.allow_tc_sm120 = false;
          }
          if (const char* env_gdn = std::getenv("INGINE_QWEN38_GDN_CHUNK"); env_gdn && env_gdn[0] == '0') {
            load_opts.use_chunkwise_gdn = false;
          }
          if (const char* env_atc = std::getenv("INGINE_QWEN38_ATTN_TC"); env_atc && env_atc[0] == '0') {
            load_opts.use_attn_tc = false;
          }
          if (const char* env_gtp = std::getenv("INGINE_QWEN38_GPU_THERMAL_PACK"); env_gtp && env_gtp[0] == '0') {
            load_opts.use_gpu_thermal_pack = false;
          }
          if (const char* env_gtr = std::getenv("INGINE_QWEN38_GPU_THERMAL_REHYD"); env_gtr && env_gtr[0] == '0') {
            load_opts.use_gpu_thermal_rehyd = false;
          }
          if (const char* env_fp8p = std::getenv("INGINE_QWEN38_FP8_PREFILL"); env_fp8p && env_fp8p[0] == '0') {
            load_opts.use_fp8_prefill = false;
          }
          if (const char* env_gtf = std::getenv("INGINE_QWEN38_GDN_TF32"); env_gtf && env_gtf[0] == '0') {
            load_opts.use_gdn_tf32 = false;
          }
          if (const char* env_dg = std::getenv("INGINE_QWEN38_DECODE_GRAPH"); env_dg && env_dg[0] == '0') {
            load_opts.use_decode_graph = false;
          }
          if (const char* env_ba = std::getenv("INGINE_QWEN38_FUSED_IN_PROJ_BA"); env_ba && env_ba[0] == '0') {
            load_opts.use_fused_in_proj_ba = false;
          }
          if (const char* env_cr = std::getenv("INGINE_QWEN38_GDN_CONV_RING"); env_cr && env_cr[0] == '0') {
            load_opts.use_gdn_conv_ring = false;
          }
          if (const char* env_i8 = std::getenv("INGINE_QWEN38_PARK_GDN_INT8"); env_i8 && env_i8[0] == '0') {
            load_opts.use_park_gdn_int8 = false;
          }
          if (const char* env_adw = std::getenv("INGINE_QWEN38_AUTO_DENSE_WINDOW"); env_adw && env_adw[0] == '0') {
            load_opts.auto_size_dense_window = false;
          }
          if (const char* env_stride = std::getenv("INGINE_QWEN38_THERMAL_CKPT_STRIDE"); env_stride && env_stride[0]) {
            load_opts.thermal_checkpoint_stride = std::max(0, std::atoi(env_stride));
          }
          if (const char* env_mi = std::getenv("INGINE_QWEN38_THERMAL_MAX_INTERMEDIATE"); env_mi && env_mi[0]) {
            load_opts.thermal_max_intermediate_checkpoints = std::max(0, std::atoi(env_mi));
          }
          load_opts.revision = plan.revision;
          auto backend = std::make_unique<Qwen38DenseBackend>(load_opts);
          if (!options.phase1_3bpw_mode.empty() && options.phase1_3bpw_mode != "off") {
            ingine::phase1::validate_phase1_3bpw_ptq_eligibility(backend->model_family(),
                                                                 /*has_qat_or_flea_weights=*/false);
            const bool auto_narrow_mlp_only = (!options.phase1_3bpw_mlp_only && backend->config().hidden_size < 2048);
            if (backend->phase1_alpha_3bpw_stats().enabled && backend->phase1_alpha_3bpw_stats().streaming_loaded) {
              const auto& st = backend->phase1_alpha_3bpw_stats();
              ingine::engine::server_log().info(
                  "qwen38-dense: Phase 1 Alpha 3.000 bpw active (streaming=on, cb={}, wht64={}, mlp_only={}{}, "
                  "projs={}/{}, saved={:.2f} GB, weights={:.2f} GiB, peak_vram={:.2f} GiB, quant={:.1f} ms, fused_gemv_max_m={})",
                  options.phase1_3bpw_mode, st.use_wht64_ptq ? "on" : "off", st.mlp_only ? "on" : "off",
                  auto_narrow_mlp_only ? ":auto_H<2048" : "", st.quantized_projections, st.total_projections,
                  static_cast<double>(st.vram_bytes_saved) / 1e9,
                  static_cast<double>(backend->load_stats().weights_device_bytes) / double(1ull << 30),
                  static_cast<double>(backend->load_stats().peak_vram_bytes) / double(1ull << 30),
                  st.quant_ms, st.fused_gemv_max_m);
            } else {
              Qwen38Phase1Alpha3BpwOptions p1_opt{};
              p1_opt.enabled = true;
              p1_opt.use_weyl_a2_codebook = (options.phase1_3bpw_mode == "weyl_a2");
              p1_opt.use_wht64_ptq = options.phase1_3bpw_wht64;
              p1_opt.mlp_only = options.phase1_3bpw_mlp_only || auto_narrow_mlp_only;
              const auto st = backend->configure_phase1_alpha_3bpw_mode(p1_opt);
              ingine::engine::server_log().info(
                  "qwen38-dense: Phase 1 Alpha 3.000 bpw active (streaming=off, cb={}, wht64={}, mlp_only={}{}, "
                  "projs={}/{}, saved={:.2f} GB, quant={:.1f} ms, fused_gemv_max_m={})",
                  options.phase1_3bpw_mode, p1_opt.use_wht64_ptq ? "on" : "off", p1_opt.mlp_only ? "on" : "off",
                  auto_narrow_mlp_only ? ":auto_H<2048" : "", st.quantized_projections, st.total_projections,
                  static_cast<double>(st.vram_bytes_saved) / 1e9, st.quant_ms, st.fused_gemv_max_m);
            }
          }
          if (options.phase1_kvarn_kv) {
            ingine::phase1::KVarN3BitKvPolicy kv_pol{};
            kv_pol.enabled = true;
            kv_pol.attn_sink_tokens = options.phase1_kvarn_sink;
            kv_pol.recent_fp16_tokens = options.phase1_kvarn_recent;
            kv_pol.quant_bits = 3;
            kv_pol.duoattention_head_pruning = false;
            kv_pol.is_3to1_hybrid_arch = true;
            const auto kst = backend->configure_phase1_kvarn_kv(kv_pol);
            ingine::engine::server_log().info(
                "qwen38-dense: Phase 1 Alpha KVarN 3-bit KV active (sink={}, recent={}, arena={:.2f} MiB, "
                "duoattention_ban=enforced)",
                kst.attn_sink_tokens, kst.recent_fp16_tokens, static_cast<double>(kst.packed_arena_bytes) / double(1ull << 20));
          }
          return backend;
        },
    });
  });
}

const char* to_string(Qwen38ShifterMode mode) noexcept {
  switch (mode) {
    case Qwen38ShifterMode::Off:
      return "off";
    case Qwen38ShifterMode::Sq4W4A8:
      return "sq4_a8";
    case Qwen38ShifterMode::Shi4W4A8:
      return "shi4_a8";
    case Qwen38ShifterMode::Shi4E0M3_3P_Phased:
      return "e0m3_3p_phased";
    case Qwen38ShifterMode::Shi4E0M3_2P_Phased:
      return "e0m3_2p_phased";
    case Qwen38ShifterMode::Shi4E0M3_3P_All:
      return "e0m3_3p_all";
    case Qwen38ShifterMode::Shi4E0M3_2P_All:
      return "e0m3_2p_all";
  }
  return "off";
}

Qwen38ShifterMode parse_qwen38_shifter_mode(const std::string& s) {
  if (s == "off" || s == "none" || s.empty()) return Qwen38ShifterMode::Off;
  if (s == "sq4_a8" || s == "sq4" || s == "sq4_w4a8") return Qwen38ShifterMode::Sq4W4A8;
  if (s == "shi4_a8" || s == "shi4" || s == "shi4_w4a8") return Qwen38ShifterMode::Shi4W4A8;
  if (s == "e0m3_3p_phased" || s == "shi4_e0m3_3p_phased") return Qwen38ShifterMode::Shi4E0M3_3P_Phased;
  if (s == "e0m3_2p_phased" || s == "shi4_e0m3_2p_phased") return Qwen38ShifterMode::Shi4E0M3_2P_Phased;
  if (s == "e0m3_3p_all" || s == "shi4_e0m3_3p_all") return Qwen38ShifterMode::Shi4E0M3_3P_All;
  if (s == "e0m3_2p_all" || s == "shi4_e0m3_2p_all") return Qwen38ShifterMode::Shi4E0M3_2P_All;
  throw std::invalid_argument("unknown Qwen38ShifterMode: '" + s + "'");
}

bool Qwen38DenseBackend::shifter_quant_compiled_in() noexcept {
#if defined(INGINE_HAS_SHIFTER_QUANT)
  return true;
#else
  return false;
#endif
}

const Qwen38ShifterStats& Qwen38DenseBackend::shifter_stats() const noexcept { return impl_->shifter_stats; }

Qwen38ShifterStats Qwen38DenseBackend::configure_shifter_mode(Qwen38ShifterMode mode, int fit_iters, bool mlp_only,
                                                              std::uint32_t protection_cap, float a4_clipping_factor) {
  if (impl_->p1_3bpw_stats.source_weights_released) {
    throw std::logic_error(
        "Qwen38DenseBackend::configure_shifter_mode: BF16 source weights were released by streaming zero-peak "
        "3.000 bpw load; reload backend with phase1_3bpw.enabled=false first");
  }
  if (mode != Qwen38ShifterMode::Off && (impl_->use_tc_sm120 || impl_->use_cublas_nvfp4)) {
    throw std::logic_error(
        "Qwen38DenseBackend::configure_shifter_mode cannot run when sm_120a / cuBLASLt NVFP4 in-place weight/scale "
        "repacking is active; reload with both repacking paths disabled (allow_tc_sm120=false or "
        "INGINE_QWEN38_TC_SM120=0, and INGINE_QWEN38_NVFP4_TC=0)");
  }
  impl_->ctx.bind_to_current_thread();
  if (!impl_->try_sync_compute_stream_noexcept()) {
    throw std::runtime_error("configure_shifter_mode stream sync failed");
  }
  // Pre-compute Off ABI (and a rollback copy when enabling a new mode) BEFORE destroying plans or
  // mutating numeric_abi so OOM can never desynchronize numeric_abi from active plans/parked_cache.
  std::string off_abi = impl_->make_numeric_abi(load_stats_.tc_prefill_active, impl_->opts.use_fast_attn,
                                                Qwen38ShifterMode::Off, false);
  std::string rollback_abi = (mode != Qwen38ShifterMode::Off) ? off_abi : std::string{};
  ++impl_->config_generation;
  for (auto& bs : impl_->batch_slots) bs.reset_slot_meta();
  if (impl_->default_session) impl_->default_session->state_->needs_reset = true;
  for (auto& s : impl_->extra_slot_sessions) {
    if (s) s->state_->needs_reset = true;
  }
  if (impl_->parked_cache) impl_->parked_cache->clear();
  impl_->clear_shifter_plans();
  impl_->clear_p1_3bpw_plans();
  impl_->clear_decode_graphs();
  profile_.state_identity.numeric_abi = std::move(off_abi);
  if (impl_->default_session) impl_->default_session->reset();
  for (auto& s : impl_->extra_slot_sessions) {
    if (s) s->reset();
  }
  trim_glibc_heap();

  if (mode == Qwen38ShifterMode::Off) {
    return impl_->shifter_stats;
  }

#if !defined(INGINE_HAS_SHIFTER_QUANT)
  (void)fit_iters;
  (void)mlp_only;
  (void)protection_cap;
  (void)a4_clipping_factor;
  throw std::runtime_error("Qwen38DenseBackend built without INGINE_ENABLE_SHIFTER_QUANT=ON");
#else
  if (!shq_cuda_available()) {
    throw std::runtime_error("Qwen38DenseBackend: shq_cuda_available() returned false");
  }
  if (fit_iters <= 0) fit_iters = 1;
  if (!std::isfinite(a4_clipping_factor) || a4_clipping_factor <= 0.0f || a4_clipping_factor > 1.0f) {
    throw std::invalid_argument("Qwen38DenseBackend: a4_clipping_factor must be in (0, 1]");
  }

  const bool is_sq4 = (mode == Qwen38ShifterMode::Sq4W4A8);
  const bool is_a4 = (mode == Qwen38ShifterMode::Shi4E0M3_3P_Phased || mode == Qwen38ShifterMode::Shi4E0M3_2P_Phased ||
                      mode == Qwen38ShifterMode::Shi4E0M3_3P_All || mode == Qwen38ShifterMode::Shi4E0M3_2P_All);
  const bool is_phased =
      (mode == Qwen38ShifterMode::Shi4E0M3_3P_Phased || mode == Qwen38ShifterMode::Shi4E0M3_2P_Phased);
  const std::uint32_t passes =
      (mode == Qwen38ShifterMode::Shi4E0M3_3P_Phased || mode == Qwen38ShifterMode::Shi4E0M3_3P_All)
          ? 3u
          : ((mode == Qwen38ShifterMode::Shi4E0M3_2P_Phased || mode == Qwen38ShifterMode::Shi4E0M3_2P_All) ? 2u : 0u);
  const shq_codec codec = is_sq4 ? SHQ_SQ4_G8_A1S1_V1 : SHQ_SHI4_G8_V1;
  const shq_activation create_act = is_a4 ? SHQ_ACTIVATION_A4 : SHQ_ACTIVATION_A8;
  // shifter-quant cuda.cu rejects protection_cap != 0 on A4 plans (SHQ_UNSUPPORTED).
  const std::uint32_t eff_prot_cap = is_a4 ? 0u : std::min<std::uint32_t>(protection_cap, 256u);

  shq_codec_info cinfo{};
  cinfo.struct_size = sizeof(cinfo);
  const shq_status st_ci = shq_get_codec_info(codec, &cinfo);
  if (st_ci != SHQ_OK) {
    throw std::runtime_error(std::string("Qwen38DenseBackend: shq_get_codec_info failed: ") + shq_status_string(st_ci));
  }

  auto chk_shq = [](shq_status st, const char* what) {
    if (st != SHQ_OK) {
      throw std::runtime_error(std::string("Qwen38DenseBackend: ") + what + " failed: " + shq_status_string(st));
    }
  };

  std::vector<DevProj*> candidates;
  int total_layer_projs = 0;
  auto consider = [&](DevProj& p, bool is_mlp) {
    if (p.out_features <= 0 || p.in_features <= 0) return;
    ++total_layer_projs;
    if (mlp_only && !is_mlp) return;
    if ((p.in_features % 512) != 0 || (p.out_features % 128) != 0) return;
    candidates.push_back(&p);
  };
  for (auto& l : impl_->layers) {
    if (l.kind == Qwen38LayerKind::LinearAttention) {
      consider(l.in_proj_qkv, false);
      consider(l.in_proj_z, false);
      consider(l.in_proj_a, false);
      consider(l.in_proj_b, false);
      consider(l.out_proj, false);
    } else {
      consider(l.q_proj, false);
      consider(l.k_proj, false);
      consider(l.v_proj, false);
      consider(l.o_proj, false);
    }
    consider(l.gate_proj, true);
    consider(l.up_proj, true);
    consider(l.down_proj, true);
  }

  const auto t0 = std::chrono::steady_clock::now();
  const int dev_id = impl_->opts.device_id;
  const std::size_t prefill_m = static_cast<std::size_t>(std::max(1, impl_->opts.prefill_chunk));

  // Reusable single-matrix host staging buffers (freed on return: ~450 MiB peak host RAM, 0 B persistent).
  std::vector<std::uint16_t> h_bf16;
  std::vector<float> h_w_f32;
  std::vector<std::uint16_t> h_signs;
  std::vector<std::int8_t> h_base;
  std::vector<std::int8_t> h_groups;
  std::vector<std::uint16_t> h_sc_out;
  std::vector<std::uint16_t> h_sc_in;
  std::vector<std::uint8_t> h_packed;

  Qwen38ShifterStats stats{};
  stats.mode = mode;
  stats.total_projections = total_layer_projs;
  stats.mlp_only = mlp_only;
  stats.protection_cap = eff_prot_cap;
  stats.fit_iters = fit_iters;

  std::size_t max_ws_bytes = 0;
  std::uint64_t total_resident_bytes = 0;
  bool any_e0m3 = false;

  try {
    for (std::size_t pi = 0; pi < candidates.size(); ++pi) {
      DevProj& p = *candidates[pi];
      if (p.tc_sm120) {
        throw std::logic_error("configure_shifter_mode encountered sm_120a-repacked projection");
      }
      const std::size_t N = static_cast<std::size_t>(p.out_features);
      const std::size_t K = static_cast<std::size_t>(p.in_features);
      const std::size_t elems = N * K;

      // 1. Dequantize loaded Atlas/FP8/BF16 weight matrix into reusable single-matrix BF16 buffer on GPU.
      const __nv_bfloat16* src_bf16 = nullptr;
      float alpha = 1.0f;
      if (p.quant == Qwen38LinearQuantKind::Bf16) {
        src_bf16 = p.w_bf16;
        alpha = 1.0f;
      } else {
        if (impl_->tc_w_bf16.count < elems) impl_->tc_w_bf16.allocate(elems);
        src_bf16 = impl_->tc_w_bf16.ptr;
        if (p.quant == Qwen38LinearQuantKind::Fp8E4M3) {
          qwen38_cuda_dequant_fp8_to_bf16(p.w_u8, p.out_features, p.in_features, impl_->tc_w_bf16.ptr,
                                          impl_->ctx.stream);
          alpha = p.weight_scale;
        } else if (p.quant == Qwen38LinearQuantKind::Atlas3) {
          qwen38_cuda_dequant_atlas3_to_bf16(p.w_u8, p.w_scales, p.out_features, p.in_features, impl_->tc_w_bf16.ptr,
                                             impl_->ctx.stream);
          alpha = p.weight_scale_2;
        } else if (p.quant == Qwen38LinearQuantKind::Atlas2) {
          qwen38_cuda_dequant_atlas2_to_bf16(p.w_u8, p.w_scales, p.out_features, p.in_features, impl_->tc_w_bf16.ptr,
                                             impl_->ctx.stream);
          alpha = p.weight_scale_2;
        } else {
          qwen38_cuda_dequant_nvfp4_to_bf16(p.w_u8, p.w_scales, p.out_features, p.in_features, impl_->tc_w_bf16.ptr,
                                            impl_->ctx.stream);
          alpha = p.weight_scale_2;
        }
      }

      auto h_bf16_stage = std::make_shared<std::vector<std::uint16_t>>(elems);
      impl_->retain_host_buf_before_async(h_bf16_stage);
      {
        const cudaError_t err = cudaMemcpyAsync(h_bf16_stage->data(), src_bf16, elems * sizeof(std::uint16_t),
                                                cudaMemcpyDeviceToHost, impl_->ctx.stream);
        if (err != cudaSuccess) {
          (void)cudaGetLastError();
          (void)impl_->try_sync_compute_stream_noexcept();
          throw std::runtime_error(std::string("configure_shifter_mode D2H failed: ") + cudaGetErrorString(err));
        }
        if (!impl_->try_sync_compute_stream_noexcept()) {
          throw std::runtime_error("configure_shifter_mode D2H sync failed");
        }
      }

      h_w_f32.resize(elems);
      for (std::size_t i = 0; i < elems; ++i) {
        h_w_f32[i] = bf16_to_f32((*h_bf16_stage)[i]) * alpha;
      }

      // Deterministic Rademacher H512 signs (BF16 +1/-1 words) suppress activation outliers & unlock shared prep.
      std::mt19937_64 sign_rng(0x51F7E20984ULL ^ (static_cast<std::uint64_t>(pi) << 32) ^
                               (static_cast<std::uint64_t>(N) << 16) ^ static_cast<std::uint64_t>(K));
      h_signs.resize(K);
      for (std::size_t c = 0; c < K; ++c) {
        h_signs[c] = (sign_rng() & 1ULL) ? 0x3f80u : 0xbf80u;
      }

      // 2. Calibration-free GPU weight fit + packing.
      const std::size_t gcount = elems / cinfo.group_size;
      h_base.resize(elems);
      h_groups.resize(gcount);
      h_sc_out.resize(N);
      h_sc_in.resize(K);
      chk_shq(shq_cuda_fit(codec, N, K, h_w_f32.data(), elems, h_signs.data(), K,
                           static_cast<unsigned>(fit_iters), dev_id, h_base.data(), elems, h_groups.data(), gcount,
                           h_sc_out.data(), N, h_sc_in.data(), K),
              "shq_cuda_fit");

      std::size_t pbytes = 0;
      chk_shq(shq_packed_size(codec, N, K, &pbytes), "shq_packed_size");
      h_packed.resize(pbytes);
      chk_shq(shq_pack(codec, N, K, h_base.data(), elems, h_groups.data(), gcount, h_packed.data(), pbytes),
              "shq_pack");

      // 3. Create resident GPU plan (phased A4+A8 or single-mode A8/A4).
      shq_scale_segment seg{0, N, 0};
      shq_matrix_view view{};
      view.struct_size = sizeof(view);
      view.codec = codec;
      view.rows = N;
      view.columns = K;
      view.data = h_packed.data();
      view.data_bytes = pbytes;
      view.scale_out = h_sc_out.data();
      view.scale_out_count = N;
      view.scale_in = h_sc_in.data();
      view.scale_in_count = K;
      view.scale_in_rows = 1;
      view.segments = &seg;
      view.segment_count = 1;
      view.signs = h_signs.data();
      view.signs_count = K;

      shq_cuda_options opt{};
      opt.struct_size = sizeof(opt);
      opt.device = dev_id;
      opt.activation = create_act;
      opt.clipping_factor = is_a4 ? a4_clipping_factor : 1.0f;
      opt.protection_cap = eff_prot_cap;
      opt.token_tile = std::min<std::uint32_t>(4096u, std::max<std::uint32_t>(256u, static_cast<std::uint32_t>(prefill_m)));
      opt.implementation = 0;  // AUTO (mandatory for phased; selects SM120 E0M3 when available)
      opt.passes = passes;
      opt.activation_append_bits = (is_a4 && passes == 3u) ? 2u : 0u;

      shq_cuda_plan* plan = nullptr;
      if (is_phased) {
        chk_shq(shq_cuda_create_phased(&view, &opt, &plan), "shq_cuda_create_phased");
      } else {
        chk_shq(shq_cuda_create(&view, &opt, &plan), "shq_cuda_create");
      }
      p.shq_plan = plan;
      p.shq_phased = is_phased;

      shq_cuda_info pinfo{};
      pinfo.struct_size = sizeof(pinfo);
      chk_shq(shq_cuda_get_info(plan, &pinfo), "shq_cuda_get_info");
      total_resident_bytes += static_cast<std::uint64_t>(pinfo.resident_bytes);

      // Query worst-case workspace across all valid M in [1, prefill_chunk] (including 5..15 non-compact A8 tail!).
      std::size_t ws = 0;
      if (is_phased) {
        chk_shq(shq_cuda_workspace_size_for(plan, SHQ_ACTIVATION_A4, prefill_m, &ws), "shq_cuda_workspace_size_for(A4)");
        max_ws_bytes = std::max(max_ws_bytes, ws);
        chk_shq(shq_cuda_workspace_size_for(plan, SHQ_ACTIVATION_A8, 1, &ws), "shq_cuda_workspace_size_for(A8,1)");
        max_ws_bytes = std::max(max_ws_bytes, ws);
        const std::size_t tail_a8_m = std::min<std::size_t>(prefill_m, 15u);
        chk_shq(shq_cuda_workspace_size_for(plan, SHQ_ACTIVATION_A8, tail_a8_m, &ws),
                "shq_cuda_workspace_size_for(A8,15)");
        max_ws_bytes = std::max(max_ws_bytes, ws);
      } else {
        chk_shq(shq_cuda_workspace_size(plan, prefill_m, &ws), "shq_cuda_workspace_size(prefill)");
        max_ws_bytes = std::max(max_ws_bytes, ws);
        chk_shq(shq_cuda_workspace_size(plan, 1, &ws), "shq_cuda_workspace_size(1)");
        max_ws_bytes = std::max(max_ws_bytes, ws);
        const std::size_t mid_m = std::min<std::size_t>(prefill_m, 15u);
        chk_shq(shq_cuda_workspace_size(plan, mid_m, &ws), "shq_cuda_workspace_size(15)");
        max_ws_bytes = std::max(max_ws_bytes, ws);
      }

      if (pi == 0) {
        const char* r_pre = nullptr;
        const char* r_dec = nullptr;
        if (is_phased) {
          chk_shq(shq_cuda_execution_for(plan, SHQ_ACTIVATION_A4, prefill_m, &r_pre), "shq_cuda_execution_for(A4)");
          chk_shq(shq_cuda_execution_for(plan, SHQ_ACTIVATION_A8, 1, &r_dec), "shq_cuda_execution_for(A8)");
        } else {
          chk_shq(shq_cuda_execution(plan, prefill_m, &r_pre), "shq_cuda_execution(prefill)");
          chk_shq(shq_cuda_execution(plan, 1, &r_dec), "shq_cuda_execution(1)");
        }
        stats.prefill_route = r_pre ? std::string(r_pre) : "unknown";
        stats.decode_route = r_dec ? std::string(r_dec) : "unknown";
      }
      if (pinfo.implementation && std::strstr(pinfo.implementation, "e0m3") != nullptr) {
        any_e0m3 = true;
      }
    }

    if (max_ws_bytes > 0) {
      chk_shq(shq_cuda_allocate_on_device(max_ws_bytes, dev_id, &impl_->shq_ws), "shq_cuda_allocate_on_device");
      impl_->shq_ws_bytes = max_ws_bytes;
    }

    stats.fitted_projections = static_cast<int>(candidates.size());
    stats.e0m3_active = any_e0m3;
    stats.fit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    stats.resident_bytes = total_resident_bytes;
    stats.workspace_bytes = static_cast<std::uint64_t>(max_ws_bytes);
    // Pre-compute final ABI BEFORE publishing shifter_stats so OOM cannot strand a stale ABI.
    std::string next_abi =
        impl_->make_numeric_abi(load_stats_.tc_prefill_active, impl_->opts.use_fast_attn, stats.mode, stats.mlp_only);
    ++impl_->config_generation;
    for (auto& bs : impl_->batch_slots) bs.reset_slot_meta();
    if (impl_->default_session) impl_->default_session->state_->needs_reset = true;
    for (auto& s : impl_->extra_slot_sessions) {
      if (s) s->state_->needs_reset = true;
    }
    if (impl_->parked_cache) impl_->parked_cache->clear();
    impl_->shifter_stats = stats;
    profile_.state_identity.numeric_abi = std::move(next_abi);
    if (impl_->default_session) impl_->default_session->reset();
    for (auto& s : impl_->extra_slot_sessions) {
      if (s) s->reset();
    }
    trim_glibc_heap();
    return impl_->shifter_stats;
  } catch (...) {
    // Allocation-free rollback: restore pre-computed Off ABI, clear plans/cache, and preserve the
    // original exception even if best-effort session resets fail.
    ++impl_->config_generation;
    for (auto& bs : impl_->batch_slots) bs.reset_slot_meta();
    if (impl_->default_session) impl_->default_session->state_->needs_reset = true;
    for (auto& s : impl_->extra_slot_sessions) {
      if (s) s->state_->needs_reset = true;
    }
    impl_->clear_shifter_plans();
    if (impl_->parked_cache) impl_->parked_cache->clear();
    profile_.state_identity.numeric_abi = std::move(rollback_abi);
    try {
      if (impl_->default_session) impl_->default_session->reset();
    } catch (...) {
    }
    for (auto& s : impl_->extra_slot_sessions) {
      try {
        if (s) s->reset();
      } catch (...) {
      }
    }
    trim_glibc_heap();
    throw;
  }
#endif
}

const Qwen38Phase1Alpha3BpwStats& Qwen38DenseBackend::phase1_alpha_3bpw_stats() const noexcept {
  return impl_->p1_3bpw_stats;
}

const ingine::phase1::TelescopingSpecCollarConfig& Qwen38DenseBackend::phase1_telescoping_collar() const noexcept {
  return impl_->opts.phase1_telescoping_collar;
}

void Qwen38DenseBackend::configure_phase1_telescoping_collar(const ingine::phase1::TelescopingSpecCollarConfig& cfg) {
  impl_->opts.phase1_telescoping_collar = cfg;
}

Qwen38Phase1Alpha3BpwStats Qwen38DenseBackend::configure_phase1_alpha_3bpw_mode(
    const Qwen38Phase1Alpha3BpwOptions& options) {
  if (impl_->p1_3bpw_stats.source_weights_released) {
    throw std::logic_error(
        "Qwen38DenseBackend::configure_phase1_alpha_3bpw_mode: BF16 source weights were released by streaming zero-peak "
        "3.000 bpw load; reload backend with phase1_3bpw.enabled=false for Toggle-OFF");
  }
  if (options.enabled && (impl_->use_tc_sm120 || impl_->use_cublas_nvfp4)) {
    throw std::logic_error(
        "Qwen38DenseBackend::configure_phase1_alpha_3bpw_mode cannot run when sm_120a / cuBLASLt NVFP4 in-place "
        "weight/scale repacking is active");
  }
  impl_->ctx.bind_to_current_thread();
  if (!impl_->try_sync_compute_stream_noexcept()) {
    throw std::runtime_error("configure_phase1_alpha_3bpw_mode stream sync failed");
  }
  const Qwen38Phase1Alpha3BpwStats off_p1{};
  std::string off_abi = impl_->make_numeric_abi(load_stats_.tc_prefill_active, impl_->opts.use_fast_attn,
                                                Qwen38ShifterMode::Off, false, off_p1);
  std::string rollback_abi = options.enabled ? off_abi : std::string{};
  ++impl_->config_generation;
  for (auto& bs : impl_->batch_slots) bs.reset_slot_meta();
  if (impl_->default_session) impl_->default_session->state_->needs_reset = true;
  for (auto& s : impl_->extra_slot_sessions) {
    if (s) s->state_->needs_reset = true;
  }
  if (impl_->parked_cache) impl_->parked_cache->clear();
  impl_->clear_shifter_plans();
  impl_->clear_p1_3bpw_plans();
  impl_->clear_decode_graphs();
  profile_.state_identity.numeric_abi = std::move(off_abi);
  if (impl_->default_session) impl_->default_session->reset();
  for (auto& s : impl_->extra_slot_sessions) {
    if (s) s->reset();
  }

  if (!options.enabled) {
    return impl_->p1_3bpw_stats;
  }

  const auto t0 = std::chrono::steady_clock::now();
  try {
    cudaDeviceProp prop{};
    int arch_major = 8;
    if (cudaGetDeviceProperties(&prop, impl_->opts.device_id) == cudaSuccess) {
      arch_major = prop.major;
    }
    const int eff_max_m =
        (options.fused_gemv_max_m > 0) ? std::clamp(options.fused_gemv_max_m, 1, 8) : ((arch_major >= 12) ? 4 : 8);

    std::vector<DevProj*> candidates;
    int total_layer_projs = 0;
    auto consider = [&](DevProj& p, bool is_mlp) {
      if (p.out_features <= 0 || p.in_features <= 0) return;
      ++total_layer_projs;
      if (options.mlp_only && !is_mlp) return;
      if (p.out_features < 64 || p.in_features < 64 || (p.in_features % 64) != 0) return;
      candidates.push_back(&p);
    };
    for (auto& l : impl_->layers) {
      if (l.kind == Qwen38LayerKind::LinearAttention) {
        consider(l.in_proj_qkv, false);
        consider(l.in_proj_z, false);
        consider(l.in_proj_a, false);
        consider(l.in_proj_b, false);
        consider(l.out_proj, false);
      } else {
        consider(l.q_proj, false);
        consider(l.k_proj, false);
        consider(l.v_proj, false);
        consider(l.o_proj, false);
      }
      consider(l.gate_proj, true);
      consider(l.up_proj, true);
      consider(l.down_proj, true);
    }

    // Build and upload runtime 64-entry 2D codebook (Weyl-A2 hexagonal or 8-gon).
    __half2 h_cb[64]{};
    if (options.use_weyl_a2_codebook) {
      const auto weyl = ingine::wave37::build_weyl_a2_codebook_64();
      float cb_f32[128]{};
      for (int i = 0; i < 64; ++i) {
        cb_f32[2 * i + 0] = weyl[static_cast<std::size_t>(i)][0];
        cb_f32[2 * i + 1] = weyl[static_cast<std::size_t>(i)][1];
      }
      ingine::kernels::dense::convert_codebook_f32_to_half2(cb_f32, h_cb);
    } else {
      ingine::kernels::dense::build_8gon_codebook_half2(h_cb);
    }
    impl_->p1_cb_h2.allocate(64u);
    const cudaError_t cb_err =
        cudaMemcpyAsync(impl_->p1_cb_h2.ptr, h_cb, 64u * sizeof(__half2), cudaMemcpyHostToDevice, impl_->ctx.stream);
    if (cb_err != cudaSuccess) {
      throw std::runtime_error(std::string("configure_phase1_alpha_3bpw_mode codebook H2D failed: ") +
                               cudaGetErrorString(cb_err));
    }

    std::size_t total_wpack_words = 0;
    std::size_t total_wscale_elems = 0;
    std::size_t max_w_elems = 0;
    std::size_t max_k = 0;
    std::uint64_t total_orig_bf16_bytes = 0;
    for (const DevProj* pp : candidates) {
      const std::size_t N = static_cast<std::size_t>(pp->out_features);
      const std::size_t K = static_cast<std::size_t>(pp->in_features);
      const std::size_t groups = N * (K >> 6);
      total_wpack_words += groups * 6u;
      total_wscale_elems += groups;
      max_w_elems = std::max(max_w_elems, N * K);
      max_k = std::max(max_k, K);
      total_orig_bf16_bytes += static_cast<std::uint64_t>(N * K) * sizeof(__nv_bfloat16);
    }

    // Pre-allocate arenas + reusable Drop-Tank/WHT buffers so decode & CUDA Graphs do zero lazy cudaMallocs.
    impl_->p1_wpack_arena.allocate(total_wpack_words);
    impl_->p1_wscale_arena.allocate(total_wscale_elems);
    if (max_w_elems > 0 && impl_->tc_w_bf16.count < max_w_elems) {
      impl_->tc_w_bf16.allocate(max_w_elems);
    }
    const std::size_t max_act_m =
        static_cast<std::size_t>(std::max({impl_->opts.prefill_chunk, impl_->opts.max_batch, 16}));
    if (max_k > 0) {
      const std::size_t need_x = max_act_m * max_k;
      if (options.use_wht64_ptq && impl_->p1_x_wht_f32.count < need_x) {
        impl_->p1_x_wht_f32.allocate(need_x);
      }
      if (impl_->tc_x_bf16.count < need_x) {
        impl_->tc_x_bf16.allocate(need_x);
      }
    }

    std::size_t wp_off = 0;
    std::size_t ws_off = 0;
    for (DevProj* pp : candidates) {
      DevProj& p = *pp;
      const std::size_t N = static_cast<std::size_t>(p.out_features);
      const std::size_t K = static_cast<std::size_t>(p.in_features);
      const std::size_t groups = N * (K >> 6);

      const __nv_bfloat16* src_bf16 = nullptr;
      float alpha = 1.0f;
      if (p.quant == Qwen38LinearQuantKind::Bf16) {
        src_bf16 = p.w_bf16;
        alpha = 1.0f;
      } else if (p.quant == Qwen38LinearQuantKind::Fp8E4M3) {
        qwen38_cuda_dequant_fp8_to_bf16(p.w_u8, p.out_features, p.in_features, impl_->tc_w_bf16.ptr, impl_->ctx.stream);
        src_bf16 = impl_->tc_w_bf16.ptr;
        alpha = p.weight_scale;
      } else if (p.quant == Qwen38LinearQuantKind::Atlas3) {
        qwen38_cuda_dequant_atlas3_to_bf16(p.w_u8, p.w_scales, p.out_features, p.in_features, impl_->tc_w_bf16.ptr,
                                           impl_->ctx.stream);
        src_bf16 = impl_->tc_w_bf16.ptr;
        alpha = p.weight_scale_2;
      } else if (p.quant == Qwen38LinearQuantKind::Atlas2) {
        qwen38_cuda_dequant_atlas2_to_bf16(p.w_u8, p.w_scales, p.out_features, p.in_features, impl_->tc_w_bf16.ptr,
                                           impl_->ctx.stream);
        src_bf16 = impl_->tc_w_bf16.ptr;
        alpha = p.weight_scale_2;
      } else {
        qwen38_cuda_dequant_nvfp4_to_bf16(p.w_u8, p.w_scales, p.out_features, p.in_features, impl_->tc_w_bf16.ptr,
                                          impl_->ctx.stream);
        src_bf16 = impl_->tc_w_bf16.ptr;
        alpha = p.weight_scale_2;
      }

      std::uint32_t* dst_wp = impl_->p1_wpack_arena.ptr + wp_off;
      __half* dst_ws = impl_->p1_wscale_arena.ptr + ws_off;
      const cudaError_t qe = ingine::kernels::dense::launch_quantize_bf16_to_3bpw_g64(
          src_bf16, alpha, impl_->p1_cb_h2.ptr, options.use_wht64_ptq, dst_wp, dst_ws,
          p.out_features, p.in_features, impl_->ctx.stream);
      if (qe != cudaSuccess) {
        throw std::runtime_error(std::string("configure_phase1_alpha_3bpw_mode quant kernel failed: ") +
                                 cudaGetErrorString(qe));
      }
      p.p1_3bpw_active = true;
      p.p1_wht64 = options.use_wht64_ptq;
      p.p1_wpack = dst_wp;
      p.p1_wscale = dst_ws;
      wp_off += groups * 6u;
      ws_off += groups;
    }

    if (!impl_->try_sync_compute_stream_noexcept()) {
      throw std::runtime_error("configure_phase1_alpha_3bpw_mode final sync failed");
    }

    const std::uint64_t resident_bytes =
        static_cast<std::uint64_t>(total_wpack_words) * sizeof(std::uint32_t) +
        static_cast<std::uint64_t>(total_wscale_elems) * sizeof(__half) +
        static_cast<std::uint64_t>(64u) * sizeof(__half2);
    Qwen38Phase1Alpha3BpwStats stats{};
    stats.enabled = true;
    stats.use_weyl_a2_codebook = options.use_weyl_a2_codebook;
    stats.use_wht64_ptq = options.use_wht64_ptq;
    stats.mlp_only = options.mlp_only;
    stats.fused_gemv_max_m = eff_max_m;
    stats.quantized_projections = static_cast<int>(candidates.size());
    stats.total_projections = total_layer_projs;
    stats.quant_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    stats.original_bf16_bytes = total_orig_bf16_bytes;
    stats.resident_3bpw_bytes = resident_bytes;
    stats.vram_bytes_saved = (total_orig_bf16_bytes > resident_bytes) ? (total_orig_bf16_bytes - resident_bytes) : 0ull;

    std::string next_abi = impl_->make_numeric_abi(load_stats_.tc_prefill_active, impl_->opts.use_fast_attn,
                                                   Qwen38ShifterMode::Off, false, stats);
    ++impl_->config_generation;
    for (auto& bs : impl_->batch_slots) bs.reset_slot_meta();
    if (impl_->default_session) impl_->default_session->state_->needs_reset = true;
    for (auto& s : impl_->extra_slot_sessions) {
      if (s) s->state_->needs_reset = true;
    }
    if (impl_->parked_cache) impl_->parked_cache->clear();
    impl_->p1_3bpw_stats = stats;
    profile_.state_identity.numeric_abi = std::move(next_abi);
    if (impl_->default_session) impl_->default_session->reset();
    for (auto& s : impl_->extra_slot_sessions) {
      if (s) s->reset();
    }
    return impl_->p1_3bpw_stats;
  } catch (...) {
    ++impl_->config_generation;
    for (auto& bs : impl_->batch_slots) bs.reset_slot_meta();
    if (impl_->default_session) impl_->default_session->state_->needs_reset = true;
    for (auto& s : impl_->extra_slot_sessions) {
      if (s) s->state_->needs_reset = true;
    }
    impl_->clear_p1_3bpw_plans();
    if (impl_->parked_cache) impl_->parked_cache->clear();
    profile_.state_identity.numeric_abi = std::move(rollback_abi);
    try {
      if (impl_->default_session) impl_->default_session->reset();
    } catch (...) {
    }
    for (auto& s : impl_->extra_slot_sessions) {
      try {
        if (s) s->reset();
      } catch (...) {
      }
    }
    throw;
  }
}

const Qwen38Phase1AlphaKVarNStats& Qwen38DenseBackend::phase1_kvarn_kv_stats() const noexcept {
  return impl_->p1_kvarn_stats;
}

Qwen38Phase1AlphaKVarNStats Qwen38DenseBackend::configure_phase1_kvarn_kv(
    const ingine::phase1::KVarN3BitKvPolicy& policy) {
  const auto& c = impl_->manifest.config;
  ingine::phase1::KVarN3BitKvPolicy eff = policy;
  if (c.num_linear_layers > 0 && c.num_full_layers > 0) {
    eff.is_3to1_hybrid_arch = true;
  }
  ingine::phase1::validate_kvarn_kv_policy(eff);
  if (eff.enabled) {
    if (impl_->opts.kv_fp8) {
      throw std::invalid_argument(
          "Qwen38DenseBackend::configure_phase1_kvarn_kv is incompatible with kv_fp8=true (requires BF16 KV cache)");
    }
    if (eff.quant_bits != 3) {
      throw std::invalid_argument(
          "Qwen38DenseBackend::configure_phase1_kvarn_kv GPU kernel requires quant_bits == 3");
    }
    if (c.head_dim <= 0 || (c.head_dim % 32) != 0) {
      throw std::invalid_argument(
          "Qwen38DenseBackend::configure_phase1_kvarn_kv requires head_dim % 32 == 0");
    }
  }

  impl_->ctx.bind_to_current_thread();
  if (!impl_->try_sync_compute_stream_noexcept()) {
    throw std::runtime_error("configure_phase1_kvarn_kv stream sync failed");
  }

  const ingine::phase1::KVarN3BitKvPolicy off_pol{};
  std::string next_abi = impl_->make_numeric_abi(load_stats_.tc_prefill_active, impl_->opts.use_fast_attn,
                                                 std::nullopt, std::nullopt, std::nullopt, eff);
  ++impl_->config_generation;
  for (auto& bs : impl_->batch_slots) bs.reset_slot_meta();
  if (impl_->default_session) impl_->default_session->state_->needs_reset = true;
  for (auto& s : impl_->extra_slot_sessions) {
    if (s) s->state_->needs_reset = true;
  }
  if (impl_->parked_cache) impl_->parked_cache->clear();
  impl_->clear_decode_graphs();

  if (!eff.enabled) {
    impl_->p1_kvarn_policy = off_pol;
    impl_->p1_kvarn_stats = Qwen38Phase1AlphaKVarNStats{};
    impl_->decode_kvarn_views_dev.free();
    if (impl_->default_session) impl_->free_session_kvarn_buffers(*impl_->default_session->state_);
    for (auto& s : impl_->extra_slot_sessions) {
      if (s) impl_->free_session_kvarn_buffers(*s->state_);
    }
    profile_.state_identity.numeric_abi = std::move(next_abi);
    if (impl_->default_session) impl_->default_session->reset();
    for (auto& s : impl_->extra_slot_sessions) {
      if (s) s->reset();
    }
    return impl_->p1_kvarn_stats;
  }

  impl_->p1_kvarn_policy = eff;
  std::uint64_t arena_bytes = 0;
  if (impl_->default_session) {
    arena_bytes = impl_->ensure_session_kvarn_buffers(*impl_->default_session->state_);
  }
  for (auto& s : impl_->extra_slot_sessions) {
    if (s) (void)impl_->ensure_session_kvarn_buffers(*s->state_);
  }
  Qwen38Phase1AlphaKVarNStats st{};
  st.enabled = true;
  st.attn_sink_tokens = eff.attn_sink_tokens;
  st.recent_fp16_tokens = eff.recent_fp16_tokens;
  st.quant_bits = eff.quant_bits;
  st.packed_arena_bytes = arena_bytes;
  impl_->p1_kvarn_stats = st;
  profile_.state_identity.numeric_abi = std::move(next_abi);
  if (impl_->default_session) impl_->default_session->reset();
  for (auto& s : impl_->extra_slot_sessions) {
    if (s) s->reset();
  }
  return impl_->p1_kvarn_stats;
}

void Qwen38DenseBackend::poison_bf16_kvarn_middle_nan_for_audit(Qwen38DenseSession* session) {
  Qwen38DenseSession* s = session ? session : impl_->default_session.get();
  if (!s || !s->state_) throw std::logic_error("poison_bf16_kvarn_middle_nan_for_audit: no active session");
  auto& st = *s->state_;
  if (!impl_->p1_kvarn_policy.enabled || st.kvarn_mid_end <= st.kvarn_mid_start) {
    throw std::logic_error("poison_bf16_kvarn_middle_nan_for_audit: KVarN middle range is not compacted");
  }
  impl_->ctx.bind_to_current_thread();
  const auto& c = impl_->manifest.config;
  for (std::size_t fi = 0; fi < st.k_caches.size(); ++fi) {
    qwen38_cuda_kvarn_fill_bf16_range(st.k_caches[fi].ptr, st.kvarn_mid_start, st.kvarn_mid_end,
                                      c.num_key_value_heads, c.head_dim, /*fill_nan=*/true, impl_->ctx.stream);
    qwen38_cuda_kvarn_fill_bf16_range(st.v_caches[fi].ptr, st.kvarn_mid_start, st.kvarn_mid_end,
                                      c.num_key_value_heads, c.head_dim, /*fill_nan=*/true, impl_->ctx.stream);
  }
  if (!impl_->try_sync_compute_stream_noexcept()) {
    throw std::runtime_error("poison_bf16_kvarn_middle_nan_for_audit stream sync failed");
  }
  st.kvarn_poisoned_bf16_middle = true;
}

}  // namespace ingine::backends::qwen38
