// GPU-side Paged MoE Expert Cache with Next-Layer Predicted Pre-Copy and Paper 2 Domain-Warm Residency (#815).
//
// Attribution:
//   GPU-side LRU residency decision, direct-read UVA gather, and overlapped next-layer predicted
//   pre-copy design inspired by and attributed to SGLang Paged Experts (Jan Schalkamp, Xiaoyu Zhang
//   & SGLang Team, Dec 2, 2026; https://www.lmsys.org/blog/2026-12-02-paged-experts/ and
//   sgl-project/sglang#51279, Apache License 2.0). Implemented natively for Atlas3DSS/atlas-ingine.
#include "model/paged_expert_cache.h"

#include "core/device.h"
#include "core/safetensors.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace ingine::model {
namespace {

constexpr std::size_t align256(std::size_t n) noexcept { return (n + 255) / 256 * 256; }

std::size_t proj_code_bytes(ExpertFormat fmt, int N, int K) noexcept {
  switch (fmt) {
    case ExpertFormat::NVFP4: return std::size_t(N) * (K / 2);
    case ExpertFormat::MXFP8: return std::size_t(N) * K;
    case ExpertFormat::ATLAS2: return std::size_t(N) * (K / 4);
    case ExpertFormat::ATLAS3: return std::size_t(N) * ((K * 3) / 8);
    case ExpertFormat::EXL3_2: return std::size_t(N / 16) * (K / 16) * 64;
    case ExpertFormat::EXL3_3: return std::size_t(N / 16) * (K / 16) * 96;
    default: return std::size_t(N) * (K / 2);
  }
}

std::size_t proj_scale_bytes(ExpertFormat fmt, int N, int K) noexcept {
  switch (fmt) {
    case ExpertFormat::MXFP8: return std::size_t(N) * (K / 32);
    case ExpertFormat::EXL3_2:
    case ExpertFormat::EXL3_3: return std::size_t(K) * 2;  // rin F16 [K]
    default: return std::size_t(N) * (K / 16);
  }
}

std::size_t proj_factor_bytes(ExpertFormat fmt) noexcept {
  return (fmt == ExpertFormat::MXFP8 || is_exl3(fmt)) ? 0 : sizeof(float);
}

std::size_t proj_rout_bytes(ExpertFormat fmt, int N) noexcept {
  return is_exl3(fmt) ? (std::size_t(N) * 2) : 0;  // rout F16 [N]
}

struct CarvePtr {
  std::uint8_t* p;
  template <typename T>
  T* take(std::size_t count) {
    T* out = reinterpret_cast<T*>(p);
    p += align256(count * sizeof(T));
    return out;
  }
};

}  // namespace

PagedExpertCache::LayerLayout PagedExpertCache::layout_for(ExpertFormat w13_fmt, ExpertFormat w2_fmt) {
  LayerLayout lo;
  lo.w13_bytes = proj_code_bytes(w13_fmt, 2 * INTER, HIDDEN);
  lo.w13_scale_bytes = proj_scale_bytes(w13_fmt, 2 * INTER, HIDDEN);
  lo.w13_factor_bytes = proj_factor_bytes(w13_fmt);
  lo.w13_rout_bytes = proj_rout_bytes(w13_fmt, 2 * INTER);
  lo.w2_bytes = proj_code_bytes(w2_fmt, HIDDEN, INTER);
  lo.w2_scale_bytes = proj_scale_bytes(w2_fmt, HIDDEN, INTER);
  lo.w2_factor_bytes = proj_factor_bytes(w2_fmt);
  lo.w2_rout_bytes = proj_rout_bytes(w2_fmt, HIDDEN);
  lo.slot_total_bytes = lo.w13_bytes + lo.w13_scale_bytes + lo.w13_factor_bytes + lo.w13_rout_bytes +
                        lo.w2_bytes + lo.w2_scale_bytes + lo.w2_factor_bytes + lo.w2_rout_bytes;
  return lo;
}

PagedExpertCache::~PagedExpertCache() {
  if (precopy_stream_) {
    cudaStreamSynchronize(precopy_stream_);
    cudaStreamDestroy(precopy_stream_);
    precopy_stream_ = nullptr;
  }
  for (cudaEvent_t& e : fork_ev_) {
    if (e) cudaEventDestroy(e);
    e = nullptr;
  }
  for (cudaEvent_t& e : precopy_done_ev_) {
    if (e) cudaEventDestroy(e);
    e = nullptr;
  }
}

void PagedExpertCache::allocate_gpu_and_init(const PagedExpertsConfig& cfg,
                                             const std::vector<std::vector<float>>& scores,
                                             bool use_score_order,
                                             cudaStream_t stream) {
  if (!host_store_.registered() || !host_store_.device_ptr()) {
    throw std::runtime_error(
        "paged_experts: CUDA pinned host registration (cudaHostRegister) failed; "
        "GPU direct-read paging requires UVA mapped pinned host memory");
  }

  int active_dev = 0;
  CUDA_CHECK(cudaGetDevice(&active_dev));
  int sm_count = 64;
  CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, active_dev));

  precopy_enabled_ = cfg.precopy && cfg.precopy_max_copies > 0;
  precopy_max_copies_ = std::max(0, std::min(cfg.precopy_max_copies, slots_per_layer_));
  precopy_margin_ = cfg.precopy_margin;
  full_gather_blocks_ = std::max(32, std::min(256, sm_count * 2));
  precopy_blocks_ = cfg.precopy_blocks > 0 ? cfg.precopy_blocks : default_precopy_gather_blocks(sm_count);
  predict_blocks_ = std::max(4, std::min(16, sm_count / 4));

  CUDA_CHECK(cudaStreamCreateWithFlags(&precopy_stream_, cudaStreamNonBlocking));
  for (int i = 0; i < kMaxVisitEvents; ++i) {
    CUDA_CHECK(cudaEventCreateWithFlags(&fork_ev_[std::size_t(i)], cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&precopy_done_ev_[std::size_t(i)], cudaEventDisableTiming));
  }

  run_ids_dev_ = DeviceBuffer(std::size_t(slots_per_layer_) * sizeof(std::int32_t));
  pred_x_dev_ = DeviceBuffer(std::size_t(HIDDEN) * sizeof(ActT));
  pred_logits_dev_ = DeviceBuffer(std::size_t(EXPERTS) * sizeof(float));
  pf_counts_host_ = MappedHostBuffer(std::size_t(EXPERTS) * sizeof(std::int32_t));
  pf_mask_host_ = MappedHostBuffer(std::size_t(kMaxPrefillWaves) * std::size_t(EXPERTS));
  pf_ptrs_wave_host_ =
      MappedHostBuffer(std::size_t(kMaxPrefillWaves) * 6 * std::size_t(EXPERTS) * sizeof(std::uint8_t*));
  pf_mask_dev_ = DeviceBuffer(std::size_t(EXPERTS));

  const auto* host_uva_base = static_cast<const std::uint8_t*>(host_store_.device_ptr());
  gpu_slot_vram_bytes_ = 0;

  for (int l = 0; l < LAYERS; ++l) {
    LayerState& ls = layers_[std::size_t(l)];
    const LayerLayout& lo = ls.layout;
    const std::size_t K = static_cast<std::size_t>(slots_per_layer_);

    // Carve contiguous K-slot GPU buffers (256-byte aligned bases).
    std::size_t gpu_bytes = align256(K * lo.w13_bytes) + align256(K * lo.w13_scale_bytes) +
                            align256(K * lo.w2_bytes) + align256(K * lo.w2_scale_bytes);
    if (lo.w13_factor_bytes) gpu_bytes += align256(K * lo.w13_factor_bytes);
    if (lo.w13_rout_bytes) gpu_bytes += align256(K * lo.w13_rout_bytes);
    if (lo.w2_factor_bytes) gpu_bytes += align256(K * lo.w2_factor_bytes);
    if (lo.w2_rout_bytes) gpu_bytes += align256(K * lo.w2_rout_bytes);

    ls.gpu_slots = DeviceBuffer(gpu_bytes);
    gpu_slot_vram_bytes_ += gpu_bytes;
    CarvePtr c{static_cast<std::uint8_t*>(ls.gpu_slots.p)};
    ls.g_w13 = c.take<std::uint8_t>(K * lo.w13_bytes);
    ls.g_w13_scale = c.take<std::uint8_t>(K * lo.w13_scale_bytes);
    if (lo.w13_factor_bytes) ls.g_w13_factor = c.take<float>(K);
    if (lo.w13_rout_bytes) ls.g_w13_rout = c.take<std::uint8_t>(K * lo.w13_rout_bytes);
    ls.g_w2 = c.take<std::uint8_t>(K * lo.w2_bytes);
    ls.g_w2_scale = c.take<std::uint8_t>(K * lo.w2_scale_bytes);
    if (lo.w2_factor_bytes) ls.g_w2_factor = c.take<float>(K);
    if (lo.w2_rout_bytes) ls.g_w2_rout = c.take<std::uint8_t>(K * lo.w2_rout_bytes);

    // Populate PagedTensorTable (4..8 tensors copied in one gather launch).
    kernels::moe::PagedTensorTable& tbl = ls.tensor_table;
    tbl.count = 0;
    auto add_tensor = [&](std::size_t h_off, void* g_ptr, std::size_t row_b) {
      if (row_b == 0 || g_ptr == nullptr) return;
      const int idx = tbl.count++;
      tbl.host_ptrs[idx] = reinterpret_cast<std::uint64_t>(host_uva_base + h_off);
      tbl.gpu_ptrs[idx] = reinterpret_cast<std::uint64_t>(g_ptr);
      tbl.row_bytes[idx] = static_cast<std::int64_t>(row_b);
    };
    add_tensor(ls.h_off_w13, ls.g_w13, lo.w13_bytes);
    add_tensor(ls.h_off_w13_scale, ls.g_w13_scale, lo.w13_scale_bytes);
    add_tensor(ls.h_off_w13_factor, ls.g_w13_factor, lo.w13_factor_bytes);
    add_tensor(ls.h_off_w13_rout, ls.g_w13_rout, lo.w13_rout_bytes);
    add_tensor(ls.h_off_w2, ls.g_w2, lo.w2_bytes);
    add_tensor(ls.h_off_w2_scale, ls.g_w2_scale, lo.w2_scale_bytes);
    add_tensor(ls.h_off_w2_factor, ls.g_w2_factor, lo.w2_factor_bytes);
    add_tensor(ls.h_off_w2_rout, ls.g_w2_rout, lo.w2_rout_bytes);

    // Carve per-layer GPU residency & planner metadata buffer.
    const std::size_t meta_bytes =
        align256(sizeof(std::int64_t)) +            // d_step
        align256(K * sizeof(std::int32_t)) +        // d_slot_expert
        align256(EXPERTS * sizeof(std::int32_t)) +  // d_expert_slot
        align256(K * sizeof(std::int64_t)) +        // d_slot_lastuse
        align256(K * sizeof(std::int32_t)) +        // d_src
        align256(K * sizeof(std::int32_t)) +        // d_dst
        align256(sizeof(std::int32_t)) +            // d_count
        align256(K * sizeof(std::int32_t)) +        // d_pre_src
        align256(K * sizeof(std::int32_t)) +        // d_pre_dst
        align256(sizeof(std::int32_t)) +            // d_pre_count
        align256(K * sizeof(std::int32_t)) +        // d_pre_last
        align256(sizeof(std::int64_t)) +            // d_pre_stamp
        align256(3 * sizeof(std::uint64_t)) +       // d_decide_stats
        align256(4 * sizeof(std::uint64_t));        // d_pre_counts
    ls.meta_dev = DeviceBuffer(meta_bytes);
    CarvePtr mc{static_cast<std::uint8_t*>(ls.meta_dev.p)};
    ls.d_step = mc.take<std::int64_t>(1);
    ls.d_slot_expert = mc.take<std::int32_t>(K);
    ls.d_expert_slot = mc.take<std::int32_t>(EXPERTS);
    ls.d_slot_lastuse = mc.take<std::int64_t>(K);
    ls.d_src = mc.take<std::int32_t>(K);
    ls.d_dst = mc.take<std::int32_t>(K);
    ls.d_count = mc.take<std::int32_t>(1);
    ls.d_pre_src = mc.take<std::int32_t>(K);
    ls.d_pre_dst = mc.take<std::int32_t>(K);
    ls.d_pre_count = mc.take<std::int32_t>(1);
    ls.d_pre_last = mc.take<std::int32_t>(K);
    ls.d_pre_stamp = mc.take<std::int64_t>(1);
    ls.d_decide_stats = mc.take<std::uint64_t>(3);
    ls.d_pre_counts = mc.take<std::uint64_t>(4);

    // Prefill per-expert [EXPERTS] device pointer table.
    const std::size_t ptr_bytes = 6 * std::size_t(EXPERTS) * sizeof(std::uint8_t*);
    ls.prefill_ptrs_dev = DeviceBuffer(ptr_bytes);
    auto* dbase = static_cast<std::uint8_t**>(ls.prefill_ptrs_dev.p);
    ls.d_pf_w13 = dbase;
    ls.d_pf_w13_s = dbase + EXPERTS;
    ls.d_pf_w13_rout = dbase + 2 * EXPERTS;
    ls.d_pf_w2 = dbase + 3 * EXPERTS;
    ls.d_pf_w2_s = dbase + 4 * EXPERTS;
    ls.d_pf_w2_rout = dbase + 5 * EXPERTS;

    ls.initial = plan_initial_residency(scores[std::size_t(l)], EXPERTS, slots_per_layer_, use_score_order);
    seed_layer_to_gpu(l, stream);
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

void PagedExpertCache::seed_layer_to_gpu(int l, cudaStream_t stream) {
  LayerState& ls = layers_[std::size_t(l)];
  const int K = slots_per_layer_;
  const std::vector<std::int32_t>& init_se = ls.initial.slot_expert;
  const std::vector<std::int32_t>& init_es = ls.initial.expert_slot;
  const std::vector<std::int64_t>& init_lu = ls.initial.slot_lastuse;
  const std::int64_t init_step = ls.initial.initial_step;

  CUDA_CHECK(cudaMemcpyAsync(ls.d_step, &init_step, sizeof(init_step), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(ls.d_slot_expert, init_se.data(), std::size_t(K) * sizeof(std::int32_t),
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(ls.d_expert_slot, init_es.data(), std::size_t(EXPERTS) * sizeof(std::int32_t),
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(ls.d_slot_lastuse, init_lu.data(), std::size_t(K) * sizeof(std::int64_t),
                             cudaMemcpyHostToDevice, stream));

  std::vector<std::int32_t> dst_slots(static_cast<std::size_t>(K), 0);
  for (int s = 0; s < K; ++s) dst_slots[std::size_t(s)] = s;
  CUDA_CHECK(cudaMemcpyAsync(ls.d_src, init_se.data(), std::size_t(K) * sizeof(std::int32_t),
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(ls.d_dst, dst_slots.data(), std::size_t(K) * sizeof(std::int32_t),
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(ls.d_count, &K, sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));

  std::vector<std::int32_t> neg1(std::size_t(K), -1);
  const std::int32_t zero_i32 = 0;
  CUDA_CHECK(cudaMemcpyAsync(ls.d_pre_count, &zero_i32, sizeof(zero_i32), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(ls.d_pre_last, neg1.data(), std::size_t(K) * sizeof(std::int32_t),
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(ls.d_pre_stamp, &init_step, sizeof(init_step), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemsetAsync(ls.d_decide_stats, 0, 3 * sizeof(std::uint64_t), stream));
  CUDA_CHECK(cudaMemsetAsync(ls.d_pre_counts, 0, 4 * sizeof(std::uint64_t), stream));

  // Copy all initial K resident experts into GPU slots using the exact same gather kernel.
  kernels::moe::paged_experts_gather(ls.tensor_table, ls.d_src, ls.d_dst, ls.d_count, full_gather_blocks_, stream);
  sync_prefill_ptrs_for_layer(l, init_es, /*wave_slot=*/0, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

void PagedExpertCache::sync_prefill_ptrs_for_layer(int l, const std::vector<std::int32_t>& expert_slot, int wave_slot,
                                                   cudaStream_t stream) {
  if (wave_slot < 0 || wave_slot >= kMaxPrefillWaves) {
    throw std::logic_error("paged_experts: prefill wave_slot out of range: " + std::to_string(wave_slot));
  }
  LayerState& ls = layers_[std::size_t(l)];
  const LayerLayout& lo = ls.layout;
  constexpr std::size_t kPtrsPerWave = 6 * std::size_t(EXPERTS);
  auto* hbase = static_cast<std::uint8_t**>(pf_ptrs_wave_host_.data()) + std::size_t(wave_slot) * kPtrsPerWave;
  auto* h_w13 = hbase;
  auto* h_w13_s = hbase + EXPERTS;
  auto* h_w13_rout = hbase + 2 * EXPERTS;
  auto* h_w2 = hbase + 3 * EXPERTS;
  auto* h_w2_s = hbase + 4 * EXPERTS;
  auto* h_w2_rout = hbase + 5 * EXPERTS;
  for (int e = 0; e < EXPERTS; ++e) {
    const int sl = expert_slot[std::size_t(e)];
    if (sl >= 0) {
      h_w13[e] = ls.g_w13 + std::size_t(sl) * lo.w13_bytes;
      h_w13_s[e] = ls.g_w13_scale + std::size_t(sl) * lo.w13_scale_bytes;
      h_w13_rout[e] = lo.w13_rout_bytes ? (ls.g_w13_rout + std::size_t(sl) * lo.w13_rout_bytes) : nullptr;
      h_w2[e] = ls.g_w2 + std::size_t(sl) * lo.w2_bytes;
      h_w2_s[e] = ls.g_w2_scale + std::size_t(sl) * lo.w2_scale_bytes;
      h_w2_rout[e] = lo.w2_rout_bytes ? (ls.g_w2_rout + std::size_t(sl) * lo.w2_rout_bytes) : nullptr;
    } else {
      h_w13[e] = nullptr;
      h_w13_s[e] = nullptr;
      h_w13_rout[e] = nullptr;
      h_w2[e] = nullptr;
      h_w2_s[e] = nullptr;
      h_w2_rout[e] = nullptr;
    }
  }
  const std::size_t bytes = kPtrsPerWave * sizeof(std::uint8_t*);
  CUDA_CHECK(cudaMemcpyAsync(ls.prefill_ptrs_dev.p, hbase, bytes, cudaMemcpyHostToDevice, stream));
}

std::shared_ptr<PagedExpertCache> PagedExpertCache::create(
    const std::filesystem::path& model_dir,
    const std::array<ExpertFormat, LAYERS>& w13_formats,
    const std::array<ExpertFormat, LAYERS>& w2_formats,
    const std::array<std::vector<float>, LAYERS>& router_biases,
    const std::array<const float*, LAYERS>& d_w13_factors_full,
    const std::array<const float*, LAYERS>& d_w2_factors_full,
    std::size_t expert_vram_budget,
    const PagedExpertsConfig& cfg,
    cudaStream_t stream) {
  auto cache = std::shared_ptr<PagedExpertCache>(new PagedExpertCache());
  cache->w13_formats_ = w13_formats;
  cache->w2_formats_ = w2_formats;
  const WarmAtlasDomain domain = parse_warm_atlas_domain(cfg.warm_domain);
  cache->warm_domain_ = to_string(domain);

  std::size_t sum_one_slot_bytes = 0;
  std::size_t total_host_bytes = 0;
  for (int l = 0; l < LAYERS; ++l) {
    LayerState& ls = cache->layers_[std::size_t(l)];
    ls.layout = layout_for(w13_formats[std::size_t(l)], w2_formats[std::size_t(l)]);
    const LayerLayout& lo = ls.layout;
    sum_one_slot_bytes += lo.slot_total_bytes;

    ls.h_off_w13 = total_host_bytes;
    total_host_bytes = align256(total_host_bytes + std::size_t(EXPERTS) * lo.w13_bytes);
    ls.h_off_w13_scale = total_host_bytes;
    total_host_bytes = align256(total_host_bytes + std::size_t(EXPERTS) * lo.w13_scale_bytes);
    if (lo.w13_factor_bytes) {
      ls.h_off_w13_factor = total_host_bytes;
      total_host_bytes = align256(total_host_bytes + std::size_t(EXPERTS) * lo.w13_factor_bytes);
    }
    if (lo.w13_rout_bytes) {
      ls.h_off_w13_rout = total_host_bytes;
      total_host_bytes = align256(total_host_bytes + std::size_t(EXPERTS) * lo.w13_rout_bytes);
    }
    ls.h_off_w2 = total_host_bytes;
    total_host_bytes = align256(total_host_bytes + std::size_t(EXPERTS) * lo.w2_bytes);
    ls.h_off_w2_scale = total_host_bytes;
    total_host_bytes = align256(total_host_bytes + std::size_t(EXPERTS) * lo.w2_scale_bytes);
    if (lo.w2_factor_bytes) {
      ls.h_off_w2_factor = total_host_bytes;
      total_host_bytes = align256(total_host_bytes + std::size_t(EXPERTS) * lo.w2_factor_bytes);
    }
    if (lo.w2_rout_bytes) {
      ls.h_off_w2_rout = total_host_bytes;
      total_host_bytes = align256(total_host_bytes + std::size_t(EXPERTS) * lo.w2_rout_bytes);
    }
  }

  // Resolve K (slots per layer): explicit --paged-experts-slots, else VRAM-budget derived, else default 64.
  int K = cfg.slots_per_layer;
  if (K == 0) {
    if (expert_vram_budget > 0 && sum_one_slot_bytes > 0) {
      K = static_cast<int>(expert_vram_budget / sum_one_slot_bytes);
      K = std::max(TOP_K, std::min(EXPERTS, K));
    } else {
      K = 64;
    }
  }
  if (K < TOP_K || K > EXPERTS) {
    throw std::invalid_argument("paged_experts: --paged-experts-slots must be in [" + std::to_string(TOP_K) + ", " +
                                std::to_string(EXPERTS) + "], got " + std::to_string(K));
  }
  cache->slots_per_layer_ = K;

  // Allocate pinned UVA host store and stream all 24 x 128 experts directly from safetensors in kernel-native layout.
  cache->host_store_ = HostRegion(total_host_bytes);
  cache->host_store_ram_bytes_ = cache->host_store_.size();
  auto* hbase = reinterpret_cast<std::uint8_t*>(cache->host_store_.data());

  const SafetensorsModel m(model_dir);
  for (int l = 0; l < LAYERS; ++l) {
    LayerState& ls = cache->layers_[std::size_t(l)];
    const LayerLayout& lo = ls.layout;
    const std::string ep = "model.llm.layers." + std::to_string(l) + ".mlp.experts.";
    const ExpertFormat f13 = w13_formats[std::size_t(l)];
    const ExpertFormat f2 = w2_formats[std::size_t(l)];

    auto read_exact = [&](const std::string& name, std::size_t h_off, std::size_t expected_bytes) {
      const SafetensorsRef ref = m.at(name);
      if (ref->bytes != expected_bytes) {
        throw std::runtime_error("paged_experts: tensor " + name + " size mismatch (" +
                                 std::to_string(ref->bytes) + " vs " + std::to_string(expected_bytes) + ")");
      }
      ref.file->read(*ref.tensor, hbase + h_off);
    };

    read_exact(ep + "w13_weight", ls.h_off_w13, std::size_t(EXPERTS) * lo.w13_bytes);
    if (is_exl3(f13)) {
      read_exact(ep + "w13_rin", ls.h_off_w13_scale, std::size_t(EXPERTS) * lo.w13_scale_bytes);
      read_exact(ep + "w13_rout", ls.h_off_w13_rout, std::size_t(EXPERTS) * lo.w13_rout_bytes);
    } else {
      read_exact(ep + "w13_weight_scale", ls.h_off_w13_scale, std::size_t(EXPERTS) * lo.w13_scale_bytes);
      if (lo.w13_factor_bytes) {
        if (!d_w13_factors_full[std::size_t(l)]) {
          throw std::logic_error("paged_experts: missing w13_factor GPU tensor for layer " + std::to_string(l));
        }
        CUDA_CHECK(cudaMemcpyAsync(hbase + ls.h_off_w13_factor, d_w13_factors_full[std::size_t(l)],
                                   std::size_t(EXPERTS) * sizeof(float), cudaMemcpyDeviceToHost, stream));
      }
    }

    read_exact(ep + "w2_weight", ls.h_off_w2, std::size_t(EXPERTS) * lo.w2_bytes);
    if (is_exl3(f2)) {
      read_exact(ep + "w2_rin", ls.h_off_w2_scale, std::size_t(EXPERTS) * lo.w2_scale_bytes);
      read_exact(ep + "w2_rout", ls.h_off_w2_rout, std::size_t(EXPERTS) * lo.w2_rout_bytes);
    } else {
      read_exact(ep + "w2_weight_scale", ls.h_off_w2_scale, std::size_t(EXPERTS) * lo.w2_scale_bytes);
      if (lo.w2_factor_bytes) {
        if (!d_w2_factors_full[std::size_t(l)]) {
          throw std::logic_error("paged_experts: missing w2_factor GPU tensor for layer " + std::to_string(l));
        }
        CUDA_CHECK(cudaMemcpyAsync(hbase + ls.h_off_w2_factor, d_w2_factors_full[std::size_t(l)],
                                   std::size_t(EXPERTS) * sizeof(float), cudaMemcpyDeviceToHost, stream));
      }
    }
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
  cache->host_store_.register_with_cuda();

  std::vector<std::vector<float>> rb_vec(LAYERS);
  for (int l = 0; l < LAYERS; ++l) rb_vec[std::size_t(l)] = router_biases[std::size_t(l)];
  const auto scores =
      load_warm_atlas_scores(cfg.warm_atlas, domain, LAYERS, EXPERTS, rb_vec, &cache->warm_atlas_loaded_);

  cache->allocate_gpu_and_init(cfg, scores, cache->warm_atlas_loaded_, stream);
  return cache;
}

std::shared_ptr<PagedExpertCache> PagedExpertCache::create_from_weights(const Weights& weights,
                                                                        const PagedExpertsConfig& cfg,
                                                                        cudaStream_t stream) {
  if (int(weights.layers.size()) != LAYERS) {
    throw std::invalid_argument("paged_experts: create_from_weights requires LAYERS=" + std::to_string(LAYERS));
  }
  auto cache = std::shared_ptr<PagedExpertCache>(new PagedExpertCache());
  const WarmAtlasDomain domain = parse_warm_atlas_domain(cfg.warm_domain);
  cache->warm_domain_ = to_string(domain);

  std::size_t total_host_bytes = 0;
  for (int l = 0; l < LAYERS; ++l) {
    const Experts& ex = weights.layers[std::size_t(l)].experts;
    cache->w13_formats_[std::size_t(l)] = ex.w13_fmt;
    cache->w2_formats_[std::size_t(l)] = ex.w2_fmt;
    LayerState& ls = cache->layers_[std::size_t(l)];
    ls.layout = layout_for(ex.w13_fmt, ex.w2_fmt);
    const LayerLayout& lo = ls.layout;

    ls.h_off_w13 = total_host_bytes;
    total_host_bytes = align256(total_host_bytes + std::size_t(EXPERTS) * lo.w13_bytes);
    ls.h_off_w13_scale = total_host_bytes;
    total_host_bytes = align256(total_host_bytes + std::size_t(EXPERTS) * lo.w13_scale_bytes);
    if (lo.w13_factor_bytes) {
      ls.h_off_w13_factor = total_host_bytes;
      total_host_bytes = align256(total_host_bytes + std::size_t(EXPERTS) * lo.w13_factor_bytes);
    }
    if (lo.w13_rout_bytes) {
      ls.h_off_w13_rout = total_host_bytes;
      total_host_bytes = align256(total_host_bytes + std::size_t(EXPERTS) * lo.w13_rout_bytes);
    }
    ls.h_off_w2 = total_host_bytes;
    total_host_bytes = align256(total_host_bytes + std::size_t(EXPERTS) * lo.w2_bytes);
    ls.h_off_w2_scale = total_host_bytes;
    total_host_bytes = align256(total_host_bytes + std::size_t(EXPERTS) * lo.w2_scale_bytes);
    if (lo.w2_factor_bytes) {
      ls.h_off_w2_factor = total_host_bytes;
      total_host_bytes = align256(total_host_bytes + std::size_t(EXPERTS) * lo.w2_factor_bytes);
    }
    if (lo.w2_rout_bytes) {
      ls.h_off_w2_rout = total_host_bytes;
      total_host_bytes = align256(total_host_bytes + std::size_t(EXPERTS) * lo.w2_rout_bytes);
    }
  }

  const int K = cfg.slots_per_layer > 0 ? cfg.slots_per_layer : 32;
  if (K < TOP_K || K > EXPERTS) {
    throw std::invalid_argument("paged_experts: slots_per_layer out of range");
  }
  cache->slots_per_layer_ = K;

  cache->host_store_ = HostRegion(total_host_bytes);
  cache->host_store_ram_bytes_ = cache->host_store_.size();
  auto* hbase = reinterpret_cast<std::uint8_t*>(cache->host_store_.data());

  std::vector<std::vector<float>> rb_vec(LAYERS, std::vector<float>(EXPERTS, 0.0f));
  for (int l = 0; l < LAYERS; ++l) {
    const Layer& layer = weights.layers[std::size_t(l)];
    const Experts& ex = layer.experts;
    const LayerState& ls = cache->layers_[std::size_t(l)];
    const LayerLayout& lo = ls.layout;
    const bool exl13 = is_exl3(ex.w13_fmt), exl2 = is_exl3(ex.w2_fmt);

    CUDA_CHECK(cudaMemcpyAsync(hbase + ls.h_off_w13, ex.w13.data, std::size_t(EXPERTS) * lo.w13_bytes,
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(hbase + ls.h_off_w13_scale, exl13 ? ex.w13_rin.data : ex.w13_scale.data,
                               std::size_t(EXPERTS) * lo.w13_scale_bytes, cudaMemcpyDeviceToHost, stream));
    if (lo.w13_factor_bytes) {
      CUDA_CHECK(cudaMemcpyAsync(hbase + ls.h_off_w13_factor, ex.w13_factor.data,
                                 std::size_t(EXPERTS) * lo.w13_factor_bytes, cudaMemcpyDeviceToHost, stream));
    }
    if (lo.w13_rout_bytes) {
      CUDA_CHECK(cudaMemcpyAsync(hbase + ls.h_off_w13_rout, ex.w13_rout.data,
                                 std::size_t(EXPERTS) * lo.w13_rout_bytes, cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(hbase + ls.h_off_w2, ex.w2.data, std::size_t(EXPERTS) * lo.w2_bytes,
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(hbase + ls.h_off_w2_scale, exl2 ? ex.w2_rin.data : ex.w2_scale.data,
                               std::size_t(EXPERTS) * lo.w2_scale_bytes, cudaMemcpyDeviceToHost, stream));
    if (lo.w2_factor_bytes) {
      CUDA_CHECK(cudaMemcpyAsync(hbase + ls.h_off_w2_factor, ex.w2_factor.data,
                                 std::size_t(EXPERTS) * lo.w2_factor_bytes, cudaMemcpyDeviceToHost, stream));
    }
    if (lo.w2_rout_bytes) {
      CUDA_CHECK(cudaMemcpyAsync(hbase + ls.h_off_w2_rout, ex.w2_rout.data,
                                 std::size_t(EXPERTS) * lo.w2_rout_bytes, cudaMemcpyDeviceToHost, stream));
    }
    if (layer.router_bias.data) {
      CUDA_CHECK(cudaMemcpyAsync(rb_vec[std::size_t(l)].data(), layer.router_bias.data,
                                 std::size_t(EXPERTS) * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
  cache->host_store_.register_with_cuda();

  const auto scores =
      load_warm_atlas_scores(cfg.warm_atlas, domain, LAYERS, EXPERTS, rb_vec, &cache->warm_atlas_loaded_);
  cache->allocate_gpu_and_init(cfg, scores, cache->warm_atlas_loaded_, stream);
  return cache;
}

PagedExpertCache::LayerSlotView PagedExpertCache::decode_slot_view(int l) const noexcept {
  const LayerState& ls = layers_[std::size_t(l)];
  return LayerSlotView{ls.g_w13, ls.g_w13_scale, ls.g_w13_factor, ls.g_w13_rout,
                       ls.g_w2,  ls.g_w2_scale,  ls.g_w2_factor,  ls.g_w2_rout};
}

kernels::moe::ExpertPtrs PagedExpertCache::prefill_layer_ptrs(int l) const noexcept {
  const LayerState& ls = layers_[std::size_t(l)];
  return kernels::moe::ExpertPtrs{ls.d_pf_w13, ls.d_pf_w13_s, ls.d_pf_w2, ls.d_pf_w2_s,
                                  ls.d_pf_w13_rout, ls.d_pf_w2_rout};
}

void PagedExpertCache::join_precopy(int prev_visit, cudaStream_t main_stream) {
  if (!precopy_enabled_ || prev_visit < 0 || prev_visit >= kMaxVisitEvents) return;
  CUDA_CHECK(cudaStreamWaitEvent(main_stream, precopy_done_ev_[std::size_t(prev_visit)], 0));
}

const int* PagedExpertCache::prepare_decode_slice(int l, const int* d_idx, int tok_m, cudaStream_t main_stream) {
  LayerState& ls = layers_[std::size_t(l)];
  const int T = tok_m * TOP_K;
  if (tok_m < 1 || T > slots_per_layer_) {
    throw std::invalid_argument("paged_experts: decode slice tok_m=" + std::to_string(tok_m) +
                                " (T=" + std::to_string(T) + ") exceeds slots_per_layer=" +
                                std::to_string(slots_per_layer_));
  }
  auto* d_run_ids = static_cast<std::int32_t*>(run_ids_dev_.p);
  kernels::moe::paged_experts_decide(d_idx, T, EXPERTS, slots_per_layer_, ls.d_step, ls.d_slot_expert,
                                     ls.d_expert_slot, ls.d_slot_lastuse, ls.d_src, ls.d_dst, ls.d_count, d_run_ids,
                                     ls.d_decide_stats, main_stream);
  kernels::moe::paged_experts_gather(ls.tensor_table, ls.d_src, ls.d_dst, ls.d_count, full_gather_blocks_,
                                     main_stream);
  return d_run_ids;
}

void PagedExpertCache::launch_next_precopy(int visit, int next_layer, const ActT* d_xm_row0,
                                           const ActT* d_next_router_bf16, const float* d_next_router_bias,
                                           cudaStream_t main_stream) {
  if (!precopy_enabled_ || visit < 0 || visit >= kMaxVisitEvents) return;
  if (next_layer < 0 || next_layer >= LAYERS || !d_xm_row0 || !d_next_router_bf16) return;

  LayerState& next_ls = layers_[std::size_t(next_layer)];
  // Copy row 0 of current visit's MLP input into dedicated d_pred_x_ on main_stream before forking,
  // eliminating any data race when the next visit's mix_mlp later overwrites b.xm.
  CUDA_CHECK(cudaMemcpyAsync(pred_x_dev_.p, d_xm_row0, std::size_t(HIDDEN) * sizeof(ActT),
                             cudaMemcpyDeviceToDevice, main_stream));
  CUDA_CHECK(cudaEventRecord(fork_ev_[std::size_t(visit)], main_stream));

  CUDA_CHECK(cudaStreamWaitEvent(precopy_stream_, fork_ev_[std::size_t(visit)], 0));
  auto* d_pred_x = static_cast<const ActT*>(pred_x_dev_.p);
  auto* d_pred_logits = static_cast<float*>(pred_logits_dev_.p);
  kernels::moe::paged_experts_predict_logits(d_pred_x, d_next_router_bf16, EXPERTS, HIDDEN, d_pred_logits,
                                             predict_blocks_, precopy_stream_);
  kernels::moe::paged_experts_precopy_plan(
      d_pred_logits, d_next_router_bias, /*SigmoidBias=*/0, TOP_K, precopy_margin_, precopy_max_copies_, EXPERTS,
      slots_per_layer_, next_ls.d_step, next_ls.d_slot_expert, next_ls.d_expert_slot, next_ls.d_slot_lastuse,
      next_ls.d_pre_src, next_ls.d_pre_dst, next_ls.d_pre_count, next_ls.d_pre_last, next_ls.d_pre_stamp,
      next_ls.d_pre_counts, precopy_stream_);
  if (debug_side_sleep_cycles_ > 0) {
    kernels::moe::paged_experts_sleep_cycles(debug_side_sleep_cycles_, precopy_stream_);
  }
  kernels::moe::paged_experts_gather(next_ls.tensor_table, next_ls.d_pre_src, next_ls.d_pre_dst, next_ls.d_pre_count,
                                     precopy_blocks_, precopy_stream_);
  CUDA_CHECK(cudaEventRecord(precopy_done_ev_[std::size_t(visit)], precopy_stream_));
}

void PagedExpertCache::run_prefill_layer(int l, const int* d_counts, cudaStream_t compute_stream,
                                         const std::function<void(const std::uint8_t* d_active_mask)>& launch_moe_pair) {
  LayerState& ls = layers_[std::size_t(l)];
  const int K = slots_per_layer_;

  // Read active expert counts + current GPU residency state (prefill runs eagerly).
  std::vector<std::int32_t> slot_expert(static_cast<std::size_t>(K), -1);
  std::vector<std::int32_t> expert_slot(static_cast<std::size_t>(EXPERTS), -1);
  std::vector<std::int64_t> slot_lastuse(static_cast<std::size_t>(K), 0);
  std::int64_t step = 0;

  CUDA_CHECK(cudaMemcpyAsync(pf_counts_host_.data(), d_counts, std::size_t(EXPERTS) * sizeof(std::int32_t),
                             cudaMemcpyDeviceToHost, compute_stream));
  CUDA_CHECK(cudaMemcpyAsync(&step, ls.d_step, sizeof(step), cudaMemcpyDeviceToHost, compute_stream));
  CUDA_CHECK(cudaMemcpyAsync(slot_expert.data(), ls.d_slot_expert, std::size_t(K) * sizeof(std::int32_t),
                             cudaMemcpyDeviceToHost, compute_stream));
  CUDA_CHECK(cudaMemcpyAsync(expert_slot.data(), ls.d_expert_slot, std::size_t(EXPERTS) * sizeof(std::int32_t),
                             cudaMemcpyDeviceToHost, compute_stream));
  CUDA_CHECK(cudaMemcpyAsync(slot_lastuse.data(), ls.d_slot_lastuse, std::size_t(K) * sizeof(std::int64_t),
                             cudaMemcpyDeviceToHost, compute_stream));
  CUDA_CHECK(cudaStreamSynchronize(compute_stream));

  const auto* h_counts = static_cast<const std::int32_t*>(pf_counts_host_.data());
  std::vector<int> resident_active;
  std::vector<int> missing_active;
  for (int e = 0; e < EXPERTS; ++e) {
    if (h_counts[e] <= 0) continue;
    if (expert_slot[std::size_t(e)] >= 0) resident_active.push_back(e);
    else missing_active.push_back(e);
  }
  if (resident_active.empty() && missing_active.empty()) return;

  int wave_slot = 0;
  auto run_wave = [&](const std::vector<int>& wave_experts) {
    if (wave_experts.empty()) return;
    if (wave_slot >= kMaxPrefillWaves) {
      throw std::logic_error("paged_experts: prefill exceeded kMaxPrefillWaves");
    }
    auto* hm = static_cast<std::uint8_t*>(pf_mask_host_.data()) + std::size_t(wave_slot) * std::size_t(EXPERTS);
    std::memset(hm, 0, EXPERTS);
    for (int e : wave_experts) hm[e] = 1;
    sync_prefill_ptrs_for_layer(l, expert_slot, wave_slot, compute_stream);
    CUDA_CHECK(cudaMemcpyAsync(pf_mask_dev_.p, hm, EXPERTS, cudaMemcpyHostToDevice, compute_stream));
    launch_moe_pair(static_cast<const std::uint8_t*>(pf_mask_dev_.p));
    ++wave_slot;
  };

  // Wave 0: execute all already-resident active experts with zero copies.
  if (!resident_active.empty()) {
    ++step;
    for (int e : resident_active) {
      slot_lastuse[std::size_t(expert_slot[std::size_t(e)])] = step;
    }
    run_wave(resident_active);
  }

  // Subsequent waves: stage up to K missing active experts at a time into the K GPU slots via LRU.
  std::size_t off = 0;
  while (off < missing_active.size()) {
    const int batch_n = static_cast<int>(std::min<std::size_t>(std::size_t(K), missing_active.size() - off));
    ++step;
    std::vector<std::int32_t> src(static_cast<std::size_t>(batch_n), 0);
    std::vector<std::int32_t> dst(static_cast<std::size_t>(batch_n), 0);
    std::vector<int> wave;
    wave.reserve(std::size_t(batch_n));

    for (int j = 0; j < batch_n; ++j) {
      const int e = missing_active[off + std::size_t(j)];
      std::int64_t oldest = std::numeric_limits<std::int64_t>::max();
      int victim = K;
      for (int sl = 0; sl < K; ++sl) {
        if (slot_lastuse[std::size_t(sl)] < step &&
            (slot_lastuse[std::size_t(sl)] < oldest || (slot_lastuse[std::size_t(sl)] == oldest && sl < victim))) {
          oldest = slot_lastuse[std::size_t(sl)];
          victim = sl;
        }
      }
      if (victim == K) {
        throw std::logic_error("paged_experts: prefill wave exceeded slot capacity K=" + std::to_string(K));
      }
      const int old = slot_expert[std::size_t(victim)];
      if (old >= 0) expert_slot[std::size_t(old)] = -1;
      slot_expert[std::size_t(victim)] = e;
      expert_slot[std::size_t(e)] = victim;
      slot_lastuse[std::size_t(victim)] = step;
      src[std::size_t(j)] = e;
      dst[std::size_t(j)] = victim;
      wave.push_back(e);
    }

    CUDA_CHECK(cudaMemcpyAsync(ls.d_src, src.data(), std::size_t(batch_n) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, compute_stream));
    CUDA_CHECK(cudaMemcpyAsync(ls.d_dst, dst.data(), std::size_t(batch_n) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, compute_stream));
    CUDA_CHECK(cudaMemcpyAsync(ls.d_count, &batch_n, sizeof(std::int32_t), cudaMemcpyHostToDevice, compute_stream));
    kernels::moe::paged_experts_gather(ls.tensor_table, ls.d_src, ls.d_dst, ls.d_count, full_gather_blocks_,
                                       compute_stream);
    prefill_copies_ += static_cast<std::uint64_t>(batch_n);
    prefill_h2d_bytes_ += static_cast<std::uint64_t>(batch_n) * ls.layout.slot_total_bytes;

    run_wave(wave);
    off += std::size_t(batch_n);
  }

  // Push updated residency back to GPU so subsequent decode steps immediately see warm slots.
  CUDA_CHECK(cudaMemcpyAsync(ls.d_step, &step, sizeof(step), cudaMemcpyHostToDevice, compute_stream));
  CUDA_CHECK(cudaMemcpyAsync(ls.d_slot_expert, slot_expert.data(), std::size_t(K) * sizeof(std::int32_t),
                             cudaMemcpyHostToDevice, compute_stream));
  CUDA_CHECK(cudaMemcpyAsync(ls.d_expert_slot, expert_slot.data(), std::size_t(EXPERTS) * sizeof(std::int32_t),
                             cudaMemcpyHostToDevice, compute_stream));
  CUDA_CHECK(cudaMemcpyAsync(ls.d_slot_lastuse, slot_lastuse.data(), std::size_t(K) * sizeof(std::int64_t),
                             cudaMemcpyHostToDevice, compute_stream));
}

void PagedExpertCache::reset_to_initial_residency(cudaStream_t stream) {
  CUDA_CHECK(cudaStreamSynchronize(precopy_stream_));
  for (int l = 0; l < LAYERS; ++l) {
    seed_layer_to_gpu(l, stream);
  }
  prefill_copies_ = 0;
  prefill_h2d_bytes_ = 0;
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

void PagedExpertCache::reset_runtime_stats(cudaStream_t stream) {
  CUDA_CHECK(cudaStreamSynchronize(precopy_stream_));
  for (int l = 0; l < LAYERS; ++l) {
    LayerState& ls = layers_[std::size_t(l)];
    CUDA_CHECK(cudaMemsetAsync(ls.d_decide_stats, 0, 3 * sizeof(std::uint64_t), stream));
    CUDA_CHECK(cudaMemsetAsync(ls.d_pre_counts, 0, 4 * sizeof(std::uint64_t), stream));
  }
  prefill_copies_ = 0;
  prefill_h2d_bytes_ = 0;
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

PagedExpertStats PagedExpertCache::read_stats(cudaStream_t stream) const {
  if (stream) CUDA_CHECK(cudaStreamSynchronize(stream));
  if (precopy_stream_) CUDA_CHECK(cudaStreamSynchronize(precopy_stream_));

  PagedExpertStats st;
  st.num_layers = LAYERS;
  st.num_experts = EXPERTS;
  st.slots_per_layer = slots_per_layer_;
  st.precopy_enabled = precopy_enabled_;
  st.warm_atlas_loaded = warm_atlas_loaded_;
  st.warm_domain = warm_domain_;
  st.gpu_slot_vram_bytes = gpu_slot_vram_bytes_;
  st.host_store_ram_bytes = host_store_ram_bytes_;
  st.prefill_copies = prefill_copies_;
  st.pcie_h2d_bytes = prefill_h2d_bytes_;

  for (int l = 0; l < LAYERS; ++l) {
    const LayerState& ls = layers_[std::size_t(l)];
    std::uint64_t ds[3]{0, 0, 0};
    std::uint64_t pc[4]{0, 0, 0, 0};
    CUDA_CHECK(cudaMemcpy(ds, ls.d_decide_stats, sizeof(ds), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(pc, ls.d_pre_counts, sizeof(pc), cudaMemcpyDeviceToHost));
    st.routed_hits += ds[0];
    st.routed_misses += ds[1];
    st.demand_copies += ds[2];
    st.precopy_planned += pc[0];
    st.precopy_used += pc[1];
    st.precopy_wasted += pc[2];
    st.precopy_skipped += pc[3];
    st.pcie_h2d_bytes += (ds[2] + pc[0]) * ls.layout.slot_total_bytes;
  }
  return st;
}

std::string PagedExpertCache::summary(cudaStream_t stream) const {
  const PagedExpertStats st = read_stats(stream);
  const std::uint64_t total_routed = st.routed_hits + st.routed_misses;
  const double hit_pct = total_routed ? (100.0 * double(st.routed_hits) / double(total_routed)) : 0.0;
  const std::uint64_t tallied = st.precopy_used + st.precopy_wasted;
  const double precopy_acc = tallied ? (100.0 * double(st.precopy_used) / double(tallied)) : 0.0;
  char buf[512];
  std::snprintf(
      buf, sizeof(buf),
      "[paged-experts] K=%d/%d slots/layer | vram=%.1f MiB | host_pinned=%.1f MiB | precopy=%s(max=%d,blk=%d) | "
      "warm_atlas=%s(%s) | decode_hits=%llu/%llu (%.2f%%) demand_copies=%llu | "
      "precopy(planned=%llu used=%llu wasted=%llu skipped=%llu acc=%.1f%%) | prefill_copies=%llu | h2d=%.2f MB",
      st.slots_per_layer, st.num_experts, double(st.gpu_slot_vram_bytes) / (1024.0 * 1024.0),
      double(st.host_store_ram_bytes) / (1024.0 * 1024.0), st.precopy_enabled ? "on" : "off", precopy_max_copies_,
      precopy_blocks_, st.warm_atlas_loaded ? "on" : "off", st.warm_domain.c_str(),
      static_cast<unsigned long long>(st.routed_hits), static_cast<unsigned long long>(total_routed), hit_pct,
      static_cast<unsigned long long>(st.demand_copies), static_cast<unsigned long long>(st.precopy_planned),
      static_cast<unsigned long long>(st.precopy_used), static_cast<unsigned long long>(st.precopy_wasted),
      static_cast<unsigned long long>(st.precopy_skipped), precopy_acc,
      static_cast<unsigned long long>(st.prefill_copies), double(st.pcie_h2d_bytes) / 1e6);
  return std::string(buf);
}

void PagedExpertCache::verify_all_slots_match_host(cudaStream_t stream) const {
  if (stream) CUDA_CHECK(cudaStreamSynchronize(stream));
  if (precopy_stream_) CUDA_CHECK(cudaStreamSynchronize(precopy_stream_));

  const auto* hbase = reinterpret_cast<const std::uint8_t*>(host_store_.data());
  const int K = slots_per_layer_;

  for (int l = 0; l < LAYERS; ++l) {
    const LayerState& ls = layers_[std::size_t(l)];
    std::vector<std::int32_t> slot_expert(static_cast<std::size_t>(K), -1);
    std::vector<std::int32_t> expert_slot(static_cast<std::size_t>(EXPERTS), -1);
    CUDA_CHECK(cudaMemcpy(slot_expert.data(), ls.d_slot_expert, std::size_t(K) * sizeof(std::int32_t),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(expert_slot.data(), ls.d_expert_slot, std::size_t(EXPERTS) * sizeof(std::int32_t),
                          cudaMemcpyDeviceToHost));

    // 1. Verify strict slot <-> expert bijection.
    std::vector<int> seen(EXPERTS, 0);
    for (int s = 0; s < K; ++s) {
      const int e = slot_expert[std::size_t(s)];
      if (e == -1) continue;
      if (e < 0 || e >= EXPERTS || seen[std::size_t(e)]++ || expert_slot[std::size_t(e)] != s) {
        throw std::logic_error("paged_experts: bijection violation in layer " + std::to_string(l) + " slot " +
                               std::to_string(s));
      }
    }
    for (int e = 0; e < EXPERTS; ++e) {
      const int s = expert_slot[std::size_t(e)];
      if (s == -1) continue;
      if (s < 0 || s >= K || slot_expert[std::size_t(s)] != e) {
        throw std::logic_error("paged_experts: inverse bijection violation in layer " + std::to_string(l) + " expert " +
                               std::to_string(e));
      }
    }

    // 2. Verify byte-for-byte payload equality of every resident slot across all paged tensors.
    const auto& tbl = ls.tensor_table;
    for (int p = 0; p < tbl.count; ++p) {
      const std::size_t rb = static_cast<std::size_t>(tbl.row_bytes[p]);
      std::vector<std::uint8_t> gpu_buf(std::size_t(K) * rb);
      CUDA_CHECK(cudaMemcpy(gpu_buf.data(), reinterpret_cast<const void*>(tbl.gpu_ptrs[p]), gpu_buf.size(),
                            cudaMemcpyDeviceToHost));
      const auto host_offset = static_cast<std::size_t>(
          tbl.host_ptrs[p] - reinterpret_cast<std::uint64_t>(host_store_.device_ptr()));
      const std::uint8_t* h_tensor = hbase + host_offset;
      for (int s = 0; s < K; ++s) {
        const int e = slot_expert[std::size_t(s)];
        if (e < 0) continue;
        if (std::memcmp(gpu_buf.data() + std::size_t(s) * rb, h_tensor + std::size_t(e) * rb, rb) != 0) {
          throw std::logic_error("paged_experts: byte mismatch in layer " + std::to_string(l) + " tensor " +
                                 std::to_string(p) + " slot " + std::to_string(s) + " expert " + std::to_string(e));
        }
      }
    }
  }
}

}  // namespace ingine::model
