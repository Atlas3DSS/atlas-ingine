#include "glm5/glm5_expert_tier.h"

#include "glm5/glm5_cuda_quant.h"
#include "glm5/glm5_quant_cpu.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#ifdef __linux__
#include <sched.h>
#endif

namespace ingine::glm5 {
namespace {

constexpr std::uint64_t kAlignBytes = 256;

std::uint64_t align_up_u64(std::uint64_t v, std::uint64_t a) noexcept {
  return ((v + a - 1) / a) * a;
}

void check_cuda(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
  }
}

std::uint64_t expert_slice_bytes(const Glm5GgufTensor& t, int n_expert, const std::string& label) {
  if (!glm5_quant_type_supported(t.type_id)) {
    throw std::invalid_argument("Glm5ExpertTierManager: unsupported GGML type " + t.type_name + " on " + label);
  }
  if (t.byte_size == 0 || (t.byte_size % static_cast<std::uint64_t>(n_expert)) != 0) {
    throw std::invalid_argument("Glm5ExpertTierManager: tensor bytes not divisible by n_expert on " + label);
  }
  return t.byte_size / static_cast<std::uint64_t>(n_expert);
}

}  // namespace

struct Glm5ExpertTierManager::ColdIoPool {
  explicit ColdIoPool(int num_workers) {
    if (num_workers <= 0) return;
    workers_.reserve(static_cast<std::size_t>(num_workers));
    for (int i = 0; i < num_workers; ++i) {
      workers_.emplace_back([this]() { worker_loop(); });
    }
  }

  ~ColdIoPool() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_start_.notify_all();
    for (auto& t : workers_) {
      if (t.joinable()) t.join();
    }
  }

  int num_workers() const noexcept { return static_cast<int>(workers_.size()); }

  // Runs fn(i) for i in [0, count) across pool workers while simultaneously invoking
  // on_ready(i) on the calling thread as soon as task i completes (streaming DMA overlap).
  template <class WorkFn, class ReadyFn>
  void run_streaming(int count, WorkFn&& work_fn, ReadyFn&& ready_fn) {
    if (count <= 0) return;
    if (workers_.empty() || count == 1) {
      for (int i = 0; i < count; ++i) {
        work_fn(i);
        ready_fn(i);
      }
      return;
    }

    // Status per task: 0 = pending, 1 = succeeded (safe to DMA), 2 = failed (skip ready_fn).
    std::vector<std::atomic<std::uint8_t>> done(static_cast<std::size_t>(count));
    for (auto& d : done) d.store(0u, std::memory_order_relaxed);
    std::vector<std::uint8_t> dispatched(static_cast<std::size_t>(count), 0u);
    std::atomic<int> next_idx{0};
    std::atomic<int> completed{0};
    std::exception_ptr first_err = nullptr;
    std::mutex err_mu;
    std::mutex item_mu;
    std::condition_variable cv_item;

    auto task_runner = [&]() {
      while (true) {
        const int idx = next_idx.fetch_add(1, std::memory_order_relaxed);
        if (idx >= count) break;
        std::uint8_t status = 1u;
        try {
          work_fn(idx);
        } catch (...) {
          status = 2u;
          std::lock_guard<std::mutex> elk(err_mu);
          if (!first_err) first_err = std::current_exception();
        }
        done[static_cast<std::size_t>(idx)].store(status, std::memory_order_release);
        completed.fetch_add(1, std::memory_order_release);
        {
          std::lock_guard<std::mutex> ilk(item_mu);
        }
        cv_item.notify_one();
      }
    };

    // Wait unconditionally for all pool workers to exit task_runner before any stack local unwinds.
    struct PoolWaitGuard {
      ColdIoPool* pool = nullptr;
      ~PoolWaitGuard() noexcept {
        if (!pool) return;
        std::unique_lock<std::mutex> lk(pool->mu_);
        pool->cv_done_.wait(lk, [this]() { return pool->pending_workers_ == 0; });
        pool->active_fn_ = nullptr;
      }
    };

    {
      std::lock_guard<std::mutex> lk(mu_);
      active_fn_ = task_runner;
      pending_workers_ = static_cast<int>(workers_.size());
      ++generation_;
    }
    PoolWaitGuard wait_guard{this};
    cv_start_.notify_all();

    // Main thread dispatches ready_fn (DMA submission) as soon as each task succeeds,
    // helping with work when tasks remain and sleeping cleanly on cv_item otherwise.
    int dispatched_count = 0;
    std::exception_ptr ready_err = nullptr;
    while (dispatched_count < count) {
      bool made_progress = false;
      for (int i = 0; i < count; ++i) {
        const std::uint8_t st = done[static_cast<std::size_t>(i)].load(std::memory_order_acquire);
        if (!dispatched[static_cast<std::size_t>(i)] && st != 0u) {
          dispatched[static_cast<std::size_t>(i)] = 1u;
          ++dispatched_count;
          made_progress = true;
          if (st == 1u && !ready_err) {
            try {
              ready_fn(i);
            } catch (...) {
              ready_err = std::current_exception();
            }
          }
        }
      }
      if (!made_progress) {
        const int idx = next_idx.fetch_add(1, std::memory_order_relaxed);
        if (idx < count) {
          std::uint8_t status = 1u;
          try {
            work_fn(idx);
          } catch (...) {
            status = 2u;
            std::lock_guard<std::mutex> elk(err_mu);
            if (!first_err) first_err = std::current_exception();
          }
          done[static_cast<std::size_t>(idx)].store(status, std::memory_order_release);
          completed.fetch_add(1, std::memory_order_release);
        } else {
          std::unique_lock<std::mutex> ilk(item_mu);
          cv_item.wait(ilk, [&]() { return completed.load(std::memory_order_acquire) > dispatched_count; });
        }
      }
    }

    // Explicitly join workers before checking/rethrowing exceptions.
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_done_.wait(lk, [this]() { return pending_workers_ == 0; });
      active_fn_ = nullptr;
    }
    wait_guard.pool = nullptr;

    if (first_err) std::rethrow_exception(first_err);
    if (ready_err) std::rethrow_exception(ready_err);
  }

 private:
  void worker_loop() {
    std::uint64_t seen_gen = 0;
    while (true) {
      std::function<void()> fn;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_start_.wait(lk, [&]() { return stop_ || generation_ != seen_gen; });
        if (stop_) return;
        seen_gen = generation_;
        fn = active_fn_;
      }
      if (fn) fn();
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (--pending_workers_ == 0) {
          cv_done_.notify_one();
        }
      }
    }
  }

  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cv_start_;
  std::condition_variable cv_done_;
  std::function<void()> active_fn_;
  std::uint64_t generation_ = 0;
  int pending_workers_ = 0;
  bool stop_ = false;
};

Glm5ExpertTierManager::Glm5ExpertTierManager(const Glm5Config& cfg, const Glm5GgufSet& gguf,
                                             Glm5ExpertTierConfig tier_cfg)
    : cfg_(cfg), tier_cfg_(std::move(tier_cfg)), mmap_(std::in_place, gguf) {
  cfg_.validate();
  if (tier_cfg_.bounce_slots <= 0) {
    throw std::invalid_argument("Glm5ExpertTierManager: bounce_slots must be positive");
  }

  layers_.resize(static_cast<std::size_t>(cfg_.n_layers));
  for (int il = 0; il < cfg_.n_layers; ++il) {
    if (cfg_.is_dense_ffn_layer(il)) continue;
    auto& lay = layers_[static_cast<std::size_t>(il)];
    lay.is_moe = true;
    lay.ff_exp = cfg_.n_ff_exp_of(il);

    const std::string p = "blk." + std::to_string(il) + ".";
    lay.span_gate = gguf.tensor_span(p + "ffn_gate_exps.weight");
    lay.span_up = gguf.tensor_span(p + "ffn_up_exps.weight");
    lay.span_down = gguf.tensor_span(p + "ffn_down_exps.weight");

    lay.gate_type = lay.span_gate.tensor->type_id;
    lay.up_type = lay.span_up.tensor->type_id;
    lay.down_type = lay.span_down.tensor->type_id;

    lay.gate_exp_bytes = expert_slice_bytes(*lay.span_gate.tensor, cfg_.n_expert, lay.span_gate.tensor->name);
    lay.up_exp_bytes = expert_slice_bytes(*lay.span_up.tensor, cfg_.n_expert, lay.span_up.tensor->name);
    lay.down_exp_bytes = expert_slice_bytes(*lay.span_down.tensor, cfg_.n_expert, lay.span_down.tensor->name);

    lay.up_rel_off = align_up_u64(lay.gate_exp_bytes, kAlignBytes);
    lay.down_rel_off = lay.up_rel_off + align_up_u64(lay.up_exp_bytes, kAlignBytes);
    lay.bundle_bytes = lay.down_rel_off + align_up_u64(lay.down_exp_bytes, kAlignBytes);
    max_bundle_bytes_ = std::max(max_bundle_bytes_, lay.bundle_bytes);
    total_routed_experts_ += static_cast<std::uint64_t>(cfg_.n_expert);
  }
  init_placements_and_tiers();
}

Glm5ExpertTierManager::Glm5ExpertTierManager(const Glm5Config& cfg, const Glm5SafetensorsSet& safetensors,
                                             Glm5ExpertTierConfig tier_cfg)
    : cfg_(cfg), tier_cfg_(std::move(tier_cfg)), safetensors_(&safetensors) {
  cfg_.validate();
  if (tier_cfg_.bounce_slots <= 0) {
    throw std::invalid_argument("Glm5ExpertTierManager: bounce_slots must be positive");
  }

  const int H = cfg_.n_embd;
  layers_.resize(static_cast<std::size_t>(cfg_.n_layers));
  for (int il = 0; il < cfg_.n_layers; ++il) {
    if (cfg_.is_dense_ffn_layer(il)) continue;
    auto& lay = layers_[static_cast<std::size_t>(il)];
    lay.is_moe = true;
    lay.ff_exp = cfg_.n_ff_exp_of(il);
    lay.st_layer_prefix = safetensors.resolve_text_name("layers." + std::to_string(il) + ".mlp.experts.");

    const std::string ep0 = lay.st_layer_prefix + "0.";
    const bool g_fp4 = safetensors.is_nvfp4_proj(ep0 + "gate_proj");
    const bool u_fp4 = safetensors.is_nvfp4_proj(ep0 + "up_proj");
    const bool d_fp4 = safetensors.is_nvfp4_proj(ep0 + "down_proj");

    lay.gate_type = g_fp4 ? kGlm5TypeModelOptNvfp4 : 30u;  // BF16 = 30
    lay.up_type = u_fp4 ? kGlm5TypeModelOptNvfp4 : 30u;
    lay.down_type = d_fp4 ? kGlm5TypeModelOptNvfp4 : 30u;

    lay.gate_exp_bytes =
        g_fp4 ? glm5_nvfp4_bundle_bytes(lay.ff_exp, H)
              : (static_cast<std::uint64_t>(lay.ff_exp) * static_cast<std::uint64_t>(H) * sizeof(std::uint16_t));
    lay.up_exp_bytes =
        u_fp4 ? glm5_nvfp4_bundle_bytes(lay.ff_exp, H)
              : (static_cast<std::uint64_t>(lay.ff_exp) * static_cast<std::uint64_t>(H) * sizeof(std::uint16_t));
    lay.down_exp_bytes =
        d_fp4 ? glm5_nvfp4_bundle_bytes(H, lay.ff_exp)
              : (static_cast<std::uint64_t>(H) * static_cast<std::uint64_t>(lay.ff_exp) * sizeof(std::uint16_t));

    lay.up_rel_off = align_up_u64(lay.gate_exp_bytes, kAlignBytes);
    lay.down_rel_off = lay.up_rel_off + align_up_u64(lay.up_exp_bytes, kAlignBytes);
    lay.bundle_bytes = lay.down_rel_off + align_up_u64(lay.down_exp_bytes, kAlignBytes);
    max_bundle_bytes_ = std::max(max_bundle_bytes_, lay.bundle_bytes);
    total_routed_experts_ += static_cast<std::uint64_t>(cfg_.n_expert);
  }
  init_placements_and_tiers();
}

void Glm5ExpertTierManager::init_placements_and_tiers() {
  if (total_routed_experts_ == 0) {
    return;
  }

  placements_.resize(static_cast<std::size_t>(cfg_.n_layers) * static_cast<std::size_t>(cfg_.n_expert));

  // Build deduplicated ranking of all routed trunk (layer, expert) pairs.
  std::vector<std::uint8_t> seen(static_cast<std::size_t>(cfg_.n_layers) * cfg_.n_expert, 0);
  auto push_pair = [&](int il, int e) {
    if (il < 0 || il >= cfg_.n_layers || cfg_.is_dense_ffn_layer(il) || e < 0 || e >= cfg_.n_expert) return;
    const std::size_t idx = static_cast<std::size_t>(il) * cfg_.n_expert + e;
    if (seen[idx] != 0) return;
    seen[idx] = 1;
    priority_order_.emplace_back(il, e);
  };

  if (!tier_cfg_.ranked_pairs_override.empty()) {
    for (const auto& [il, e] : tier_cfg_.ranked_pairs_override) push_pair(il, e);
  } else if (!tier_cfg_.expert_profile_path.empty()) {
    const Glm5ExpertProfile prof =
        read_strp_expert_profile(tier_cfg_.expert_profile_path, cfg_.n_layers, cfg_.n_expert);
    for (const auto& [il, e] : prof.ranked_pairs) push_pair(il, e);
  }
  for (int il = 0; il < cfg_.n_layers; ++il) {
    if (cfg_.is_dense_ffn_layer(il)) continue;
    for (int e = 0; e < cfg_.n_expert; ++e) push_pair(il, e);
  }

  // Assign HOT -> WARM -> COLD offsets cleanly within budgets.
  std::uint64_t hot_used = 0;
  std::uint64_t warm_used = 0;
  for (std::size_t rank = 0; rank < priority_order_.size(); ++rank) {
    const int il = priority_order_[rank].first;
    const int e = priority_order_[rank].second;
    const std::uint64_t b = layers_[static_cast<std::size_t>(il)].bundle_bytes;
    auto& pl = placements_[static_cast<std::size_t>(il) * cfg_.n_expert + e];
    if (b <= tier_cfg_.hot_vram_budget_bytes && hot_used <= tier_cfg_.hot_vram_budget_bytes - b) {
      pl.tier = Tier::Hot;
      pl.offset = hot_used;
      pl.priority = (rank < priority_order_.size() / 4);
      hot_used += b;
      ++hot_count_;
    } else if (b <= tier_cfg_.warm_ram_budget_bytes && warm_used <= tier_cfg_.warm_ram_budget_bytes - b) {
      pl.tier = Tier::Warm;
      pl.offset = warm_used;
      pl.priority = (rank < priority_order_.size() / 2);
      warm_used += b;
      ++warm_count_;
    } else {
      pl.tier = Tier::Cold;
      pl.offset = 0;
      pl.priority = false;
      ++cold_count_;
    }
  }
  total_hot_bytes_ = hot_used;
  total_warm_bytes_ = warm_used;

  for (int il = 0; il < cfg_.n_layers; ++il) {
    if (!layers_[static_cast<std::size_t>(il)].is_moe) continue;
    bool all_hot = true;
    for (int e = 0; e < cfg_.n_expert; ++e) {
      if (placements_[static_cast<std::size_t>(il) * cfg_.n_expert + e].tier != Tier::Hot) {
        all_hot = false;
        break;
      }
    }
    layers_[static_cast<std::size_t>(il)].all_hot = all_hot;
  }

  // Pre-resolve Safetensors per-expert NVFP4/BF16 descriptors once at load time so
  // hot/warm population and cold misses never hash strings, re-open shards, or re-read scalars.
  if (safetensors_ != nullptr) {
    const int H = cfg_.n_embd;
    st_expert_descs_.resize(static_cast<std::size_t>(cfg_.n_layers) * static_cast<std::size_t>(cfg_.n_expert));
    for (int il = 0; il < cfg_.n_layers; ++il) {
      const auto& lay = layers_[static_cast<std::size_t>(il)];
      if (!lay.is_moe) continue;
      for (int e = 0; e < cfg_.n_expert; ++e) {
        auto& desc = st_expert_descs_[static_cast<std::size_t>(il) * cfg_.n_expert + e];
        const std::string ep = lay.st_layer_prefix + std::to_string(e) + ".";
        if (lay.gate_type == kGlm5TypeModelOptNvfp4) {
          desc.gate_fp4 = safetensors_->resolve_nvfp4_desc(ep + "gate_proj", lay.ff_exp, H);
        } else {
          desc.gate_bf16 = safetensors_->resolve_bf16_desc(ep + "gate_proj.weight");
        }
        if (lay.up_type == kGlm5TypeModelOptNvfp4) {
          desc.up_fp4 = safetensors_->resolve_nvfp4_desc(ep + "up_proj", lay.ff_exp, H);
        } else {
          desc.up_bf16 = safetensors_->resolve_bf16_desc(ep + "up_proj.weight");
        }
        if (lay.down_type == kGlm5TypeModelOptNvfp4) {
          desc.down_fp4 = safetensors_->resolve_nvfp4_desc(ep + "down_proj", H, lay.ff_exp);
        } else {
          desc.down_bf16 = safetensors_->resolve_bf16_desc(ep + "down_proj.weight");
        }
        desc.valid = true;
      }
    }
  }

  // Create lightweight cold/warm I/O worker pool bounded by CPU affinity (never oversubscribing).
  if ((cold_count_ > 0 || (warm_count_ > 0 && safetensors_ != nullptr)) && !cold_io_pool_) {
    int avail_cpus = static_cast<int>(std::thread::hardware_concurrency());
#ifdef __linux__
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    if (::sched_getaffinity(0, sizeof(cpuset), &cpuset) == 0) {
      const int aff = CPU_COUNT(&cpuset);
      if (aff > 0) avail_cpus = std::min(avail_cpus > 0 ? avail_cpus : aff, aff);
    }
#endif
    // Main thread also participates in run_streaming, so workers = avail_cpus - 1 capped at 3 (<=4 total threads).
    const int workers = std::min<int>(3, std::max<int>(0, avail_cpus - 1));
    if (workers > 0) {
      cold_io_pool_ = std::make_unique<ColdIoPool>(workers);
    }
  }

  // Populate WARM HostRegion.
  if (total_warm_bytes_ > 0) {
    warm_region_ = ingine::HostRegion(static_cast<std::size_t>(total_warm_bytes_));
    if (safetensors_ != nullptr) {
      std::vector<std::pair<int, int>> warm_list;
      warm_list.reserve(static_cast<std::size_t>(warm_count_));
      for (int il = 0; il < cfg_.n_layers; ++il) {
        if (!layers_[static_cast<std::size_t>(il)].is_moe) continue;
        for (int e = 0; e < cfg_.n_expert; ++e) {
          if (placements_[static_cast<std::size_t>(il) * cfg_.n_expert + e].tier == Tier::Warm) {
            warm_list.emplace_back(il, e);
          }
        }
      }
      if (cold_io_pool_ != nullptr && warm_list.size() > 1) {
        cold_io_pool_->run_streaming(
            static_cast<int>(warm_list.size()),
            [&](int idx) {
              const auto [il, e] = warm_list[static_cast<std::size_t>(idx)];
              const auto& pl = placements_[static_cast<std::size_t>(il) * cfg_.n_expert + e];
              copy_expert_bundle_to_host(il, e, reinterpret_cast<std::byte*>(warm_region_.data() + pl.offset));
            },
            [](int) {});
      } else {
        for (const auto& [il, e] : warm_list) {
          const auto& pl = placements_[static_cast<std::size_t>(il) * cfg_.n_expert + e];
          copy_expert_bundle_to_host(il, e, reinterpret_cast<std::byte*>(warm_region_.data() + pl.offset));
        }
      }
    } else {
      struct TensorSliceLoadTask {
        int il = 0;
        Glm5GgufTensorSpan span{};
        std::uint64_t exp_bytes = 0;
        std::uint64_t dst_rel_off = 0;
      };
      std::vector<TensorSliceLoadTask> tasks;
      tasks.reserve(static_cast<std::size_t>(cfg_.num_moe_layers()) * 3u);
      for (int il = 0; il < cfg_.n_layers; ++il) {
        const auto& lay = layers_[static_cast<std::size_t>(il)];
        if (!lay.is_moe) continue;
        tasks.push_back(TensorSliceLoadTask{il, lay.span_gate, lay.gate_exp_bytes, 0});
        tasks.push_back(TensorSliceLoadTask{il, lay.span_up, lay.up_exp_bytes, lay.up_rel_off});
        tasks.push_back(TensorSliceLoadTask{il, lay.span_down, lay.down_exp_bytes, lay.down_rel_off});
      }
      std::sort(tasks.begin(), tasks.end(), [](const TensorSliceLoadTask& a, const TensorSliceLoadTask& b) {
        if (a.span.shard_index != b.span.shard_index) return a.span.shard_index < b.span.shard_index;
        return a.span.abs_offset < b.span.abs_offset;
      });
      for (const auto& task : tasks) {
        for (int e = 0; e < cfg_.n_expert; ++e) {
          const auto& pl = placements_[static_cast<std::size_t>(task.il) * cfg_.n_expert + e];
          if (pl.tier != Tier::Warm) continue;
          mmap_->copy_span(task.span, static_cast<std::uint64_t>(e) * task.exp_bytes,
                           static_cast<std::size_t>(task.exp_bytes), warm_region_.data() + pl.offset + task.dst_rel_off);
        }
      }
    }
    if (tier_cfg_.pin_warm_host_memory) {
      (void)warm_region_.register_with_cuda();
    }
    if (cold_count_ == 0) {
      // No cold experts remain; release startup I/O workers to keep runtime idle threads minimal.
      cold_io_pool_.reset();
    }
  }

  try {
    // Size LRU cache and bounce ring for any non-HOT experts.
    if (warm_count_ + cold_count_ > 0) {
      const int min_required = std::max(cfg_.n_expert_used, tier_cfg_.min_lru_slots);
      const int by_budget = (max_bundle_bytes_ > 0)
                                ? static_cast<int>(tier_cfg_.lru_vram_budget_bytes / max_bundle_bytes_)
                                : 0;
      const int total_non_hot = static_cast<int>(std::min<std::uint64_t>(warm_count_ + cold_count_, 1000000ull));
      configured_lru_slots_ = std::max(min_required, std::min(total_non_hot, std::max(min_required, by_budget)));
      // Keep at least max(8, k_used) bounce slots so all active misses in a decode layer pipeline without blocking.
      const int eff_bounce_slots = std::max(tier_cfg_.bounce_slots, std::max(8, cfg_.n_expert_used));
      bounce_ = ingine::PinnedBounceRing(eff_bounce_slots, static_cast<std::size_t>(max_bundle_bytes_));
      check_cuda(cudaEventCreateWithFlags(&ev_route_ready_, cudaEventDisableTiming),
                 "Glm5ExpertTierManager cudaEventCreateWithFlags ev_route_ready");
      check_cuda(cudaEventCreateWithFlags(&ev_topk_d2h_done_, cudaEventDisableTiming),
                 "Glm5ExpertTierManager cudaEventCreateWithFlags ev_topk_d2h_done");
      scratch_vram_ptrs_.assign(static_cast<std::size_t>(cfg_.n_expert), nullptr);
      scratch_seen_gen_.assign(static_cast<std::size_t>(cfg_.n_expert), 0u);
      scratch_miss_gen_.assign(static_cast<std::size_t>(cfg_.n_expert), 0u);
      scratch_advised_gen_.assign(static_cast<std::size_t>(cfg_.n_expert), 0u);
    }

    ensure_ready();
  } catch (...) {
    destroy_slot_events();
    if (ev_topk_d2h_done_ != nullptr) {
      (void)cudaEventDestroy(ev_topk_d2h_done_);
      ev_topk_d2h_done_ = nullptr;
    }
    if (ev_route_ready_ != nullptr) {
      (void)cudaEventDestroy(ev_route_ready_);
      ev_route_ready_ = nullptr;
    }
    throw;
  }
}

void Glm5ExpertTierManager::copy_expert_bundle_to_host(int il, int e, std::byte* dst_bundle) const {
  const auto& lay = layers_[static_cast<std::size_t>(il)];
  if (safetensors_ != nullptr) {
    const std::size_t idx = static_cast<std::size_t>(il) * cfg_.n_expert + e;
    if (idx < st_expert_descs_.size() && st_expert_descs_[idx].valid) {
      const auto& d = st_expert_descs_[idx];
      if (lay.gate_type == kGlm5TypeModelOptNvfp4) {
        safetensors_->read_nvfp4_desc_into(d.gate_fp4, dst_bundle);
      } else {
        safetensors_->read_bf16_desc_into(d.gate_bf16, dst_bundle);
      }
      if (lay.up_type == kGlm5TypeModelOptNvfp4) {
        safetensors_->read_nvfp4_desc_into(d.up_fp4, dst_bundle + lay.up_rel_off);
      } else {
        safetensors_->read_bf16_desc_into(d.up_bf16, dst_bundle + lay.up_rel_off);
      }
      if (lay.down_type == kGlm5TypeModelOptNvfp4) {
        safetensors_->read_nvfp4_desc_into(d.down_fp4, dst_bundle + lay.down_rel_off);
      } else {
        safetensors_->read_bf16_desc_into(d.down_bf16, dst_bundle + lay.down_rel_off);
      }
      return;
    }
    const int H = cfg_.n_embd;
    const std::string ep = lay.st_layer_prefix + std::to_string(e) + ".";
    auto copy_proj = [&](const std::string& pfx, std::uint32_t tid, int out_d, int in_d, std::byte* dst) {
      if (tid == kGlm5TypeModelOptNvfp4) {
        safetensors_->read_nvfp4_bundle_into(pfx, out_d, in_d, dst);
      } else {
        const auto bf16 = safetensors_->read_bf16_u16(pfx + ".weight");
        std::memcpy(dst, bf16.data(), bf16.size() * sizeof(std::uint16_t));
      }
    };
    copy_proj(ep + "gate_proj", lay.gate_type, lay.ff_exp, H, dst_bundle);
    copy_proj(ep + "up_proj", lay.up_type, lay.ff_exp, H, dst_bundle + lay.up_rel_off);
    copy_proj(ep + "down_proj", lay.down_type, H, lay.ff_exp, dst_bundle + lay.down_rel_off);
    return;
  }
  mmap_->copy_span(lay.span_gate, static_cast<std::uint64_t>(e) * lay.gate_exp_bytes, lay.gate_exp_bytes, dst_bundle);
  mmap_->copy_span(lay.span_up, static_cast<std::uint64_t>(e) * lay.up_exp_bytes, lay.up_exp_bytes,
                   dst_bundle + lay.up_rel_off);
  mmap_->copy_span(lay.span_down, static_cast<std::uint64_t>(e) * lay.down_exp_bytes, lay.down_exp_bytes,
                   dst_bundle + lay.down_rel_off);
}

void Glm5ExpertTierManager::advise_cold_expert_willneed(int il, int e) const noexcept {
  const auto& lay = layers_[static_cast<std::size_t>(il)];
  if (safetensors_ != nullptr) {
    const std::size_t idx = static_cast<std::size_t>(il) * cfg_.n_expert + e;
    if (idx < st_expert_descs_.size() && st_expert_descs_[idx].valid) {
      const auto& d = st_expert_descs_[idx];
      auto adv_proj = [&](std::uint32_t tid, const Glm5StNvfp4Desc& fp4, const Glm5StBf16Desc& bf16) {
        if (tid == kGlm5TypeModelOptNvfp4) {
          safetensors_->advise_willneed(fp4.weight_shard, fp4.weight_offset, fp4.weight_nbytes);
          safetensors_->advise_willneed(fp4.scales_shard, fp4.scales_offset_file, fp4.scales_nbytes);
          st_willneed_calls_ += 2;
          st_willneed_bytes_ += fp4.weight_nbytes + fp4.scales_nbytes;
        } else if (bf16.raw_bf16) {
          safetensors_->advise_willneed(bf16.shard_index, bf16.abs_offset, bf16.nbytes);
          st_willneed_calls_ += 1;
          st_willneed_bytes_ += bf16.nbytes;
        }
      };
      adv_proj(lay.gate_type, d.gate_fp4, d.gate_bf16);
      adv_proj(lay.up_type, d.up_fp4, d.up_bf16);
      adv_proj(lay.down_type, d.down_fp4, d.down_bf16);
    }
    return;
  }
  if (mmap_.has_value()) {
    mmap_->advise_span_willneed(lay.span_gate, static_cast<std::uint64_t>(e) * lay.gate_exp_bytes,
                                static_cast<std::size_t>(lay.gate_exp_bytes));
    mmap_->advise_span_willneed(lay.span_up, static_cast<std::uint64_t>(e) * lay.up_exp_bytes,
                                static_cast<std::size_t>(lay.up_exp_bytes));
    mmap_->advise_span_willneed(lay.span_down, static_cast<std::uint64_t>(e) * lay.down_exp_bytes,
                                static_cast<std::size_t>(lay.down_exp_bytes));
  }
}

void Glm5ExpertTierManager::populate_hot_vram() {
  if (total_hot_bytes_ == 0 || hot_vram_.p != nullptr) return;
  // Stage into a local DeviceBuffer so any load/DMA exception leaves hot_vram_ untouched
  // (never half-populated) and ensure inflight DMA completes before stage_ring frees pinned memory.
  ingine::DeviceBuffer staged_hot(static_cast<std::size_t>(total_hot_bytes_));
  if (safetensors_ != nullptr) {
    ingine::PinnedBounceRing stage_ring(2, static_cast<std::size_t>(max_bundle_bytes_));
    struct DmaSyncGuard {
      ingine::TieredDmaStream* dma = nullptr;
      ~DmaSyncGuard() noexcept {
        if (!dma) return;
        try {
          dma->synchronize();
        } catch (...) {
        }
      }
    } dma_sync_guard{&dma_};
    auto* hot_base = static_cast<std::uint8_t*>(staged_hot.p);
    for (int il = 0; il < cfg_.n_layers; ++il) {
      const auto& lay = layers_[static_cast<std::size_t>(il)];
      if (!lay.is_moe) continue;
      for (int e = 0; e < cfg_.n_expert; ++e) {
        const auto& pl = placements_[static_cast<std::size_t>(il) * cfg_.n_expert + e];
        if (pl.tier != Tier::Hot) continue;
        const auto slot = stage_ring.acquire();
        copy_expert_bundle_to_host(il, e, reinterpret_cast<std::byte*>(slot.ptr));
        dma_.copy_h2d_async(hot_base + pl.offset, slot.ptr, static_cast<std::size_t>(lay.bundle_bytes));
        stage_ring.mark_submitted(slot.index, dma_.stream());
      }
    }
    dma_.synchronize();
    dma_sync_guard.dma = nullptr;
    hot_vram_ = std::move(staged_hot);
    try {
      rebuild_all_hot_pointer_tables();
    } catch (...) {
      hot_vram_ = ingine::DeviceBuffer{};
      throw;
    }
    return;
  }
  struct TensorSliceLoadTask {
    int il = 0;
    Glm5GgufTensorSpan span{};
    std::uint64_t exp_bytes = 0;
    std::uint64_t dst_rel_off = 0;
  };
  std::vector<TensorSliceLoadTask> tasks;
  tasks.reserve(static_cast<std::size_t>(cfg_.num_moe_layers()) * 3u);
  std::uint64_t max_slice_bytes = 0;
  for (int il = 0; il < cfg_.n_layers; ++il) {
    const auto& lay = layers_[static_cast<std::size_t>(il)];
    if (!lay.is_moe) continue;
    tasks.push_back(TensorSliceLoadTask{il, lay.span_gate, lay.gate_exp_bytes, 0});
    tasks.push_back(TensorSliceLoadTask{il, lay.span_up, lay.up_exp_bytes, lay.up_rel_off});
    tasks.push_back(TensorSliceLoadTask{il, lay.span_down, lay.down_exp_bytes, lay.down_rel_off});
    max_slice_bytes = std::max({max_slice_bytes, lay.gate_exp_bytes, lay.up_exp_bytes, lay.down_exp_bytes});
  }
  // Stream tensors strictly monotonically by (shard_index, abs_offset) to eliminate random seeks
  // across multi-shard GGUFs while keeping every HOT expert at its exact priority-assigned offset.
  std::sort(tasks.begin(), tasks.end(), [](const TensorSliceLoadTask& a, const TensorSliceLoadTask& b) {
    if (a.span.shard_index != b.span.shard_index) return a.span.shard_index < b.span.shard_index;
    return a.span.abs_offset < b.span.abs_offset;
  });
  std::vector<std::byte> stage(static_cast<std::size_t>(max_slice_bytes));
  for (const auto& task : tasks) {
    for (int e = 0; e < cfg_.n_expert; ++e) {
      const auto& pl = placements_[static_cast<std::size_t>(task.il) * cfg_.n_expert + e];
      if (pl.tier != Tier::Hot) continue;
      mmap_->copy_span(task.span, static_cast<std::uint64_t>(e) * task.exp_bytes,
                       static_cast<std::size_t>(task.exp_bytes), stage.data());
      staged_hot.copy_from_host(stage.data(), static_cast<std::size_t>(task.exp_bytes),
                                static_cast<std::size_t>(pl.offset + task.dst_rel_off));
    }
  }
  hot_vram_ = std::move(staged_hot);
  try {
    rebuild_all_hot_pointer_tables();
  } catch (...) {
    hot_vram_ = ingine::DeviceBuffer{};
    throw;
  }
}

void Glm5ExpertTierManager::rebuild_all_hot_pointer_tables() {
  if (hot_vram_.p == nullptr) return;
  const auto* base = static_cast<const std::uint8_t*>(hot_vram_.p);
  std::vector<const void*> h_gate(static_cast<std::size_t>(cfg_.n_expert));
  std::vector<const void*> h_up(static_cast<std::size_t>(cfg_.n_expert));
  std::vector<const void*> h_down(static_cast<std::size_t>(cfg_.n_expert));
  const std::size_t tbl_bytes = static_cast<std::size_t>(cfg_.n_expert) * sizeof(void*);

  for (int il = 0; il < cfg_.n_layers; ++il) {
    auto& lay = layers_[static_cast<std::size_t>(il)];
    if (!lay.is_moe || !lay.all_hot) continue;
    for (int e = 0; e < cfg_.n_expert; ++e) {
      const auto& pl = placements_[static_cast<std::size_t>(il) * cfg_.n_expert + e];
      const std::uint8_t* ptr = base + pl.offset;
      h_gate[static_cast<std::size_t>(e)] = ptr;
      h_up[static_cast<std::size_t>(e)] = ptr + lay.up_rel_off;
      h_down[static_cast<std::size_t>(e)] = ptr + lay.down_rel_off;
    }
    lay.d_all_hot_gate_ptrs = ingine::DeviceBuffer(tbl_bytes);
    lay.d_all_hot_up_ptrs = ingine::DeviceBuffer(tbl_bytes);
    lay.d_all_hot_down_ptrs = ingine::DeviceBuffer(tbl_bytes);
    lay.d_all_hot_gate_ptrs.copy_from_host(h_gate.data(), tbl_bytes);
    lay.d_all_hot_up_ptrs.copy_from_host(h_up.data(), tbl_bytes);
    lay.d_all_hot_down_ptrs.copy_from_host(h_down.data(), tbl_bytes);
  }
}

void Glm5ExpertTierManager::ensure_lru_slab() {
  if (configured_lru_slots_ <= 0 || lru_slab_.capacity() > 0) return;
  lru_slab_ = ingine::VramLruSlab(configured_lru_slots_, static_cast<std::size_t>(max_bundle_bytes_));
  ensure_slot_events();
}

void Glm5ExpertTierManager::ensure_slot_events() {
  const int cap = lru_slab_.capacity();
  if (cap <= 0 || static_cast<int>(slot_read_done_.size()) == cap) return;
  destroy_slot_events();
  slot_read_done_.resize(static_cast<std::size_t>(cap), nullptr);
  slot_has_reader_.assign(static_cast<std::size_t>(cap), false);
  for (int i = 0; i < cap; ++i) {
    const cudaError_t err = cudaEventCreateWithFlags(&slot_read_done_[static_cast<std::size_t>(i)], cudaEventDisableTiming);
    if (err != cudaSuccess) {
      destroy_slot_events();
      throw std::runtime_error(std::string("Glm5ExpertTierManager cudaEventCreateWithFlags: ") + cudaGetErrorString(err));
    }
  }
}

void Glm5ExpertTierManager::sync_all_slot_readers() noexcept {
  for (std::size_t i = 0; i < slot_has_reader_.size(); ++i) {
    if (slot_has_reader_[i] && i < slot_read_done_.size() && slot_read_done_[i] != nullptr) {
      (void)cudaEventSynchronize(slot_read_done_[i]);
      slot_has_reader_[i] = false;
    }
  }
}

void Glm5ExpertTierManager::destroy_slot_events() noexcept {
  sync_all_slot_readers();
  for (cudaEvent_t e : slot_read_done_) {
    if (e != nullptr) (void)cudaEventDestroy(e);
  }
  slot_read_done_.clear();
  slot_has_reader_.clear();
}

Glm5ExpertTierManager::~Glm5ExpertTierManager() {
  cold_io_pool_.reset();
  sync_all_slot_readers();
  try {
    dma_.synchronize();
  } catch (...) {
  }
  destroy_slot_events();
  if (ev_topk_d2h_done_ != nullptr) {
    (void)cudaEventDestroy(ev_topk_d2h_done_);
    ev_topk_d2h_done_ = nullptr;
  }
  if (ev_route_ready_ != nullptr) {
    (void)cudaEventDestroy(ev_route_ready_);
    ev_route_ready_ = nullptr;
  }
}

void Glm5ExpertTierManager::ensure_topk_pinned(std::size_t count) {
  if (count <= topk_pinned_cap_) return;
  if (topk_pinned_cap_ > 0) {
    dma_.synchronize();
  }
  const std::size_t next_cap = std::max<std::size_t>(count, 64u);
  ingine::MappedHostBuffer next_buf(next_cap * sizeof(std::int32_t));
  h_topk_pinned_ = std::move(next_buf);
  topk_pinned_cap_ = next_cap;
}

void Glm5ExpertTierManager::ensure_slice_ptr_buffers(std::size_t count, cudaStream_t compute_stream) {
  if (count <= slice_ptr_cap_) return;
  if (slice_ptr_cap_ > 0) {
    dma_.synchronize();
    check_cuda(cudaStreamSynchronize(compute_stream), "Glm5ExpertTierManager::ensure_slice_ptr_buffers sync");
  }
  const std::size_t bytes = count * 3u * sizeof(void*);
  ingine::MappedHostBuffer next_host(bytes);
  ingine::DeviceBuffer next_dev(bytes);
  h_slice_ptrs_pinned_ = std::move(next_host);
  d_slice_ptrs_ = std::move(next_dev);
  slice_ptr_cap_ = count;
}

void Glm5ExpertTierManager::ensure_group_buffers(int T, int k_used, int n_expert, int H,
                                                 cudaStream_t compute_stream) {
  const int max_tiles = glm5_cuda_moe_group_max_tiles(T, k_used, n_expert, kGlm5MoeGroupTileT);
  if (T <= group_T_cap_ && max_tiles <= group_max_tiles_cap_ && d_group_total_tiles_.p != nullptr) return;
  if (d_group_total_tiles_.p != nullptr) {
    check_cuda(cudaStreamSynchronize(compute_stream), "Glm5ExpertTierManager::ensure_group_buffers sync");
  }
  const int next_T_cap = std::max(group_T_cap_, T);
  const int next_tiles_cap = std::max(group_max_tiles_cap_, max_tiles);
  const std::size_t n_slots = static_cast<std::size_t>(next_T_cap) * static_cast<std::size_t>(k_used);
  ingine::DeviceBuffer next_tiles(static_cast<std::size_t>(next_tiles_cap) * 3u * sizeof(std::int32_t));
  ingine::DeviceBuffer next_total(sizeof(std::int32_t));
  ingine::DeviceBuffer next_tok(n_slots * sizeof(std::int32_t));
  ingine::DeviceBuffer next_ti(n_slots * sizeof(std::int32_t));
  ingine::DeviceBuffer next_down(n_slots * static_cast<std::size_t>(H) * sizeof(float));
  d_group_tiles_ = std::move(next_tiles);
  d_group_total_tiles_ = std::move(next_total);
  d_sorted_tok_ = std::move(next_tok);
  d_sorted_ti_ = std::move(next_ti);
  d_moe_down_slots_ = std::move(next_down);
  group_T_cap_ = next_T_cap;
  group_max_tiles_cap_ = next_tiles_cap;
}

std::uint64_t Glm5ExpertTierManager::release_group_buffers() {
  const std::uint64_t freed = d_group_tiles_.bytes + d_group_total_tiles_.bytes + d_sorted_tok_.bytes +
                              d_sorted_ti_.bytes + d_moe_down_slots_.bytes;
  d_group_tiles_ = ingine::DeviceBuffer{};
  d_group_total_tiles_ = ingine::DeviceBuffer{};
  d_sorted_tok_ = ingine::DeviceBuffer{};
  d_sorted_ti_ = ingine::DeviceBuffer{};
  d_moe_down_slots_ = ingine::DeviceBuffer{};
  group_T_cap_ = 0;
  group_max_tiles_cap_ = 0;
  return freed;
}

void Glm5ExpertTierManager::ensure_ready() {
  if (total_routed_experts_ == 0) {
    parked_ = false;
    return;
  }
  populate_hot_vram();
  ensure_lru_slab();
  parked_ = false;
}

std::uint64_t Glm5ExpertTierManager::park_weights(std::uint64_t /*target_free_bytes*/) {
  sync_all_slot_readers();
  dma_.synchronize();
  std::uint64_t freed = 0;
  for (auto& lay : layers_) {
    freed += lay.d_all_hot_gate_ptrs.bytes + lay.d_all_hot_up_ptrs.bytes + lay.d_all_hot_down_ptrs.bytes;
    lay.d_all_hot_gate_ptrs = ingine::DeviceBuffer{};
    lay.d_all_hot_up_ptrs = ingine::DeviceBuffer{};
    lay.d_all_hot_down_ptrs = ingine::DeviceBuffer{};
  }
  freed += hot_vram_.bytes;
  hot_vram_ = ingine::DeviceBuffer{};

  freed += lru_slab_.total_bytes();
  lru_slab_ = ingine::VramLruSlab{};
  destroy_slot_events();

  freed += d_slice_ptrs_.bytes;
  d_slice_ptrs_ = ingine::DeviceBuffer{};
  h_slice_ptrs_pinned_ = ingine::MappedHostBuffer{};
  slice_ptr_cap_ = 0;
  freed += release_group_buffers();

  parked_ = true;
  return freed;
}

std::uint64_t Glm5ExpertTierManager::evict_caches(std::uint64_t target_free_bytes) {
  sync_all_slot_readers();
  dma_.synchronize();
  std::uint64_t freed = 0;
  if (lru_slab_.capacity() > 0) {
    lru_slab_.clear();
    if (target_free_bytes > 0) {
      freed += lru_slab_.total_bytes();
      lru_slab_ = ingine::VramLruSlab{};
      destroy_slot_events();
      freed += d_slice_ptrs_.bytes;
      d_slice_ptrs_ = ingine::DeviceBuffer{};
      h_slice_ptrs_pinned_ = ingine::MappedHostBuffer{};
      slice_ptr_cap_ = 0;
    }
  }
  if (target_free_bytes > 0) {
    freed += release_group_buffers();
  }
  return freed;
}

bool Glm5ExpertTierManager::layer_all_hot(int layer_idx) const noexcept {
  if (layer_idx < 0 || layer_idx >= static_cast<int>(layers_.size())) return true;
  return layers_[static_cast<std::size_t>(layer_idx)].all_hot;
}

void Glm5ExpertTierManager::prefetch_topk_async(int layer_idx, const std::int32_t* d_topk_ids, int T,
                                                cudaStream_t compute_stream) {
  if (T <= 0 || layer_idx < 0 || layer_idx >= cfg_.n_layers) return;
  const auto& lay = layers_[static_cast<std::size_t>(layer_idx)];
  if (!lay.is_moe || lay.all_hot) return;
  ensure_ready();
  const std::size_t n_topk = static_cast<std::size_t>(T) * static_cast<std::size_t>(cfg_.n_expert_used);
  ensure_topk_pinned(n_topk);
  check_cuda(cudaEventRecord(ev_route_ready_, compute_stream),
             "Glm5ExpertTierManager cudaEventRecord ev_route_ready");
  check_cuda(cudaStreamWaitEvent(dma_.stream(), ev_route_ready_, 0),
             "Glm5ExpertTierManager cudaStreamWaitEvent dma wait route");
  dma_.copy_d2h_async(h_topk_pinned_.data(), d_topk_ids, n_topk * sizeof(std::int32_t));
  check_cuda(cudaEventRecord(ev_topk_d2h_done_, dma_.stream()),
             "Glm5ExpertTierManager cudaEventRecord ev_topk_d2h_done");
}

void Glm5ExpertTierManager::execute_moe_layer(int layer_idx, const float* d_normed,
                                                const std::int32_t* d_topk_ids, const float* d_topk_weights,
                                                float* d_exp_hidden, float* d_moe_out, int T,
                                                cudaStream_t compute_stream, bool topk_already_prefetched) {
  if (layer_idx < 0 || layer_idx >= cfg_.n_layers) {
    throw std::out_of_range("Glm5ExpertTierManager::execute_moe_layer: layer_idx out of range");
  }
  const auto& lay = layers_[static_cast<std::size_t>(layer_idx)];
  if (!lay.is_moe) {
    throw std::invalid_argument("Glm5ExpertTierManager::execute_moe_layer: called on non-MoE layer");
  }
  ensure_ready();

  const int H = cfg_.n_embd;
  const int k_used = cfg_.n_expert_used;
  const int ff_exp = lay.ff_exp;

  if (lay.all_hot) {
    if (T > 1 && cfg_.n_expert <= kGlm5MoeGroupMaxExperts) {
      ensure_group_buffers(T, k_used, cfg_.n_expert, H, compute_stream);
      const int max_tiles = glm5_cuda_moe_group_max_tiles(T, k_used, cfg_.n_expert, kGlm5MoeGroupTileT);
      glm5_cuda_moe_group_tokens(
          d_topk_ids, T, k_used, cfg_.n_expert, kGlm5MoeGroupTileT, static_cast<std::int32_t*>(d_group_tiles_.p),
          static_cast<std::int32_t*>(d_group_total_tiles_.p), static_cast<std::int32_t*>(d_sorted_tok_.p),
          static_cast<std::int32_t*>(d_sorted_ti_.p), compute_stream);
      if (lay.gate_type == lay.up_type) {
        glm5_cuda_moe_gate_up_swiglu_grouped(
            d_normed, reinterpret_cast<const void* const*>(lay.d_all_hot_gate_ptrs.p),
            reinterpret_cast<const void* const*>(lay.d_all_hot_up_ptrs.p), lay.gate_type, lay.up_type,
            static_cast<const std::int32_t*>(d_group_tiles_.p),
            static_cast<const std::int32_t*>(d_group_total_tiles_.p), max_tiles,
            static_cast<const std::int32_t*>(d_sorted_tok_.p), static_cast<const std::int32_t*>(d_sorted_ti_.p),
            d_exp_hidden, H, k_used, ff_exp, cfg_.swiglu_limit_exp, compute_stream);
      } else {
        glm5_cuda_moe_gate_up_swiglu_indexed(
            d_normed, d_topk_ids, reinterpret_cast<const void* const*>(lay.d_all_hot_gate_ptrs.p),
            reinterpret_cast<const void* const*>(lay.d_all_hot_up_ptrs.p), lay.gate_type, lay.up_type, d_exp_hidden, T,
            H, k_used, ff_exp, cfg_.swiglu_limit_exp, compute_stream);
      }
      glm5_cuda_moe_down_grouped(
          d_exp_hidden, d_topk_weights, reinterpret_cast<const void* const*>(lay.d_all_hot_down_ptrs.p), lay.down_type,
          static_cast<const std::int32_t*>(d_group_tiles_.p), static_cast<const std::int32_t*>(d_group_total_tiles_.p),
          max_tiles, static_cast<const std::int32_t*>(d_sorted_ti_.p), static_cast<float*>(d_moe_down_slots_.p),
          d_moe_out, T, H, k_used, ff_exp, compute_stream);
    } else {
      glm5_cuda_moe_gate_up_swiglu_indexed(
          d_normed, d_topk_ids, reinterpret_cast<const void* const*>(lay.d_all_hot_gate_ptrs.p),
          reinterpret_cast<const void* const*>(lay.d_all_hot_up_ptrs.p), lay.gate_type, lay.up_type, d_exp_hidden, T,
          H, k_used, ff_exp, cfg_.swiglu_limit_exp, compute_stream);
      glm5_cuda_moe_down_accum_indexed(
          d_exp_hidden, d_topk_ids, d_topk_weights, reinterpret_cast<const void* const*>(lay.d_all_hot_down_ptrs.p),
          lay.down_type, d_moe_out, T, H, k_used, ff_exp, compute_stream);
    }
    hot_hits_ += static_cast<std::uint64_t>(T) * static_cast<std::uint64_t>(k_used);
    return;
  }

  // Non-all-HOT layer: await pinned async top-k D2H on dma_ stream (leaving compute_stream
  // running any overlapped shared-expert work), advise NVMe readahead for COLD experts,
  // and execute deadlock-free token slices bounded by lru_slab_.capacity() with zero heap allocs.
  if (!topk_already_prefetched) {
    prefetch_topk_async(layer_idx, d_topk_ids, T, compute_stream);
  }
  check_cuda(cudaEventSynchronize(ev_topk_d2h_done_), "Glm5ExpertTierManager sync topk_d2h");

  const std::size_t n_topk = static_cast<std::size_t>(T) * static_cast<std::size_t>(k_used);
  const auto* h_topk = static_cast<const std::int32_t*>(h_topk_pinned_.data());
  const std::size_t layer_pl_base = static_cast<std::size_t>(layer_idx) * static_cast<std::size_t>(cfg_.n_expert);

  if (tier_cfg_.enable_willneed && cold_count_ > 0) {
    if (++advised_gen_counter_ == 0u) {
      std::fill(scratch_advised_gen_.begin(), scratch_advised_gen_.end(), 0u);
      advised_gen_counter_ = 1u;
    }
    const std::uint32_t ag = advised_gen_counter_;
    for (std::size_t idx = 0; idx < n_topk; ++idx) {
      const std::int32_t e = h_topk[idx];
      if (e < 0 || e >= cfg_.n_expert) {
        throw std::out_of_range("Glm5ExpertTierManager: routed expert id out of range");
      }
      const auto& pl = placements_[layer_pl_base + static_cast<std::size_t>(e)];
      if (pl.tier == Tier::Cold && scratch_advised_gen_[static_cast<std::size_t>(e)] != ag) {
        scratch_advised_gen_[static_cast<std::size_t>(e)] = ag;
        advise_cold_expert_willneed(layer_idx, e);
      }
    }
  }

  ensure_slice_ptr_buffers(n_topk, compute_stream);
  const int lru_cap = std::max(k_used, lru_slab_.capacity());
  const std::uint8_t* hot_base = static_cast<const std::uint8_t*>(hot_vram_.p);
  auto** h_ptrs_all = static_cast<const void**>(h_slice_ptrs_pinned_.data());
  auto** d_ptrs_all = static_cast<const void**>(d_slice_ptrs_.p);

  int t_beg = 0;
  while (t_beg < T) {
    scratch_non_hot_.clear();
    if (++seen_gen_counter_ == 0u) {
      std::fill(scratch_seen_gen_.begin(), scratch_seen_gen_.end(), 0u);
      seen_gen_counter_ = 1u;
    }
    const std::uint32_t sg = seen_gen_counter_;
    int t_end = t_beg;
    while (t_end < T) {
      // Count how many distinct new non-HOT experts token t_end would add.
      int added = 0;
      for (int i = 0; i < k_used; ++i) {
        const int e = h_topk[static_cast<std::size_t>(t_end) * k_used + i];
        if (e < 0 || e >= cfg_.n_expert) {
          throw std::out_of_range("Glm5ExpertTierManager: routed expert id out of range");
        }
        const auto& pl = placements_[layer_pl_base + static_cast<std::size_t>(e)];
        if (pl.tier != Tier::Hot && scratch_seen_gen_[static_cast<std::size_t>(e)] != sg) {
          bool dup_in_tok = false;
          for (int j = 0; j < i; ++j) {
            if (h_topk[static_cast<std::size_t>(t_end) * k_used + j] == e) {
              dup_in_tok = true;
              break;
            }
          }
          if (!dup_in_tok) ++added;
        }
      }
      if (static_cast<int>(scratch_non_hot_.size()) + added > lru_cap && t_end > t_beg) {
        break;
      }
      for (int i = 0; i < k_used; ++i) {
        const int e = h_topk[static_cast<std::size_t>(t_end) * k_used + i];
        const auto& pl = placements_[layer_pl_base + static_cast<std::size_t>(e)];
        if (pl.tier != Tier::Hot && scratch_seen_gen_[static_cast<std::size_t>(e)] != sg) {
          scratch_seen_gen_[static_cast<std::size_t>(e)] = sg;
          scratch_non_hot_.push_back(e);
        }
      }
      ++t_end;
      if (static_cast<int>(scratch_non_hot_.size()) >= lru_cap) {
        break;
      }
    }

    const int slice_T = t_end - t_beg;
    ++pin_gen_;

    // Pin all currently resident LRU hits first so subsequent misses never evict a hit from this slice.
    scratch_misses_.clear();
    scratch_used_slots_.clear();
    if (++miss_gen_counter_ == 0u) {
      std::fill(scratch_miss_gen_.begin(), scratch_miss_gen_.end(), 0u);
      miss_gen_counter_ = 1u;
    }
    const std::uint32_t mg = miss_gen_counter_;

    for (int e : scratch_non_hot_) {
      const auto& pl = placements_[layer_pl_base + static_cast<std::size_t>(e)];
      const int hit_slot = lru_slab_.touch_and_pin(expert_key(layer_idx, e), pin_gen_, pl.priority);
      if (hit_slot >= 0) {
        scratch_vram_ptrs_[static_cast<std::size_t>(e)] = lru_slab_.slot_ptr(hit_slot);
        scratch_used_slots_.push_back(hit_slot);
      } else {
        scratch_misses_.push_back(e);
        scratch_miss_gen_[static_cast<std::size_t>(e)] = mg;
      }
    }

    struct ColdTask {
      int e = 0;
      std::uint8_t* vram_ptr = nullptr;
      ingine::PinnedBounceRing::Slot bounce_slot{};
      bool dma_submitted = false;
    };
    std::vector<ColdTask> cold_tasks;
    std::vector<std::uint64_t> uncommitted_keys;
    uncommitted_keys.reserve(scratch_misses_.size());

    // Roll back any newly installed LRU slab keys whose H2D DMA did not succeed so a read/DMA error
    // can never poison lru_slab_ with stale or partially-copied expert weights on subsequent calls.
    auto rollback_uncommitted = [&]() noexcept {
      try {
        dma_.synchronize();
      } catch (...) {
      }
      for (std::uint64_t key : uncommitted_keys) {
        (void)lru_slab_.erase(key);
      }
    };

    try {
      // Submit all WARM H2D DMAs first so PCIe stays busy while any COLD experts are read from storage.
      for (int e : scratch_misses_) {
        const auto& pl = placements_[layer_pl_base + static_cast<std::size_t>(e)];
        const std::uint64_t key = expert_key(layer_idx, e);
        const auto acq = lru_slab_.acquire(key, pin_gen_, pl.priority);
        uncommitted_keys.push_back(key);
        if (acq.evicted) ++evictions_;
        scratch_used_slots_.push_back(acq.slot);
        if (acq.slot >= 0 && static_cast<std::size_t>(acq.slot) < slot_has_reader_.size() &&
            slot_has_reader_[static_cast<std::size_t>(acq.slot)]) {
          // Order prior compute-stream kernel readers before DMA overwrites this reused LRU slot.
          check_cuda(cudaStreamWaitEvent(dma_.stream(), slot_read_done_[static_cast<std::size_t>(acq.slot)], 0),
                     "Glm5ExpertTierManager cudaStreamWaitEvent dma wait prior reader");
          slot_has_reader_[static_cast<std::size_t>(acq.slot)] = false;
          ++reader_wait_events_;
        }
        scratch_vram_ptrs_[static_cast<std::size_t>(e)] = acq.vram_ptr;
        if (pl.tier == Tier::Warm) {
          if (warm_region_.registered()) {
            dma_.copy_h2d_async(acq.vram_ptr, warm_region_.data() + pl.offset,
                                static_cast<std::size_t>(lay.bundle_bytes));
          } else {
            const auto slot = bounce_.acquire();
            std::memcpy(slot.ptr, warm_region_.data() + pl.offset, static_cast<std::size_t>(lay.bundle_bytes));
            dma_.copy_h2d_async(acq.vram_ptr, slot.ptr, static_cast<std::size_t>(lay.bundle_bytes));
            bounce_.mark_submitted(slot.index, dma_.stream());
          }
          uncommitted_keys.pop_back();
          ++warm_hits_;
          h2d_bytes_ += lay.bundle_bytes;
        } else {
          cold_tasks.push_back(ColdTask{e, acq.vram_ptr, {}, false});
        }
      }

      // Stream COLD misses in chunks up to bounce_.num_slots() with parallel pread + immediate per-task H2D DMA.
      if (!cold_tasks.empty()) {
        const int ring_cap = std::max(1, bounce_.num_slots());
        for (std::size_t cbeg = 0; cbeg < cold_tasks.size(); cbeg += static_cast<std::size_t>(ring_cap)) {
          const int ccnt = static_cast<int>(
              std::min<std::size_t>(static_cast<std::size_t>(ring_cap), cold_tasks.size() - cbeg));
          for (int i = 0; i < ccnt; ++i) {
            cold_tasks[cbeg + static_cast<std::size_t>(i)].bounce_slot = bounce_.acquire();
          }
          auto read_one = [&](int i) {
            const auto& ct = cold_tasks[cbeg + static_cast<std::size_t>(i)];
            copy_expert_bundle_to_host(layer_idx, ct.e, reinterpret_cast<std::byte*>(ct.bounce_slot.ptr));
          };
          auto dma_one = [&](int i) {
            auto& ct = cold_tasks[cbeg + static_cast<std::size_t>(i)];
            dma_.copy_h2d_async(ct.vram_ptr, ct.bounce_slot.ptr, static_cast<std::size_t>(lay.bundle_bytes));
            bounce_.mark_submitted(ct.bounce_slot.index, dma_.stream());
            ct.dma_submitted = true;
            ++cold_hits_;
            h2d_bytes_ += lay.bundle_bytes;
          };
          if (cold_io_pool_ != nullptr && ccnt > 1) {
            cold_io_pool_->run_streaming(ccnt, read_one, dma_one);
          } else {
            for (int i = 0; i < ccnt; ++i) {
              read_one(i);
              dma_one(i);
            }
          }
        }
      }
      uncommitted_keys.clear();
    } catch (...) {
      // Remove any cold task whose DMA succeeded from rollback? No: fail-closed erase all
      // uncommitted cold keys (any ct with !dma_submitted is guaranteed uncommitted; erasing
      // uncommitted_keys is safe and guarantees zero corrupt/partial entries remain resident).
      uncommitted_keys.erase(
          std::remove_if(uncommitted_keys.begin(), uncommitted_keys.end(),
                         [&](std::uint64_t k) {
                           for (const auto& ct : cold_tasks) {
                             if (ct.dma_submitted && expert_key(layer_idx, ct.e) == k) return true;
                           }
                           return false;
                         }),
          uncommitted_keys.end());
      rollback_uncommitted();
      throw;
    }

    // Populate contiguous pinned [gate | up | down] pointer block for this slice at disjoint offset 3*t_beg*k_used.
    const std::size_t slice_n = static_cast<std::size_t>(slice_T) * static_cast<std::size_t>(k_used);
    const std::size_t slice_ptr_off = static_cast<std::size_t>(t_beg) * static_cast<std::size_t>(k_used) * 3u;
    const void** h_gate = h_ptrs_all + slice_ptr_off;
    const void** h_up = h_gate + slice_n;
    const void** h_down = h_up + slice_n;

    for (int dt = 0; dt < slice_T; ++dt) {
      for (int i = 0; i < k_used; ++i) {
        const std::size_t src_ti = static_cast<std::size_t>(t_beg + dt) * k_used + i;
        const std::size_t dst_ti = static_cast<std::size_t>(dt) * k_used + i;
        const int e = h_topk[src_ti];
        const auto& pl = placements_[layer_pl_base + static_cast<std::size_t>(e)];
        const std::uint8_t* ptr = nullptr;
        if (pl.tier == Tier::Hot) {
          ptr = hot_base + pl.offset;
          ++hot_hits_;
        } else {
          ptr = scratch_vram_ptrs_[static_cast<std::size_t>(e)];
          if (scratch_miss_gen_[static_cast<std::size_t>(e)] != mg) {
            ++lru_hits_;
          }
        }
        h_gate[dst_ti] = ptr;
        h_up[dst_ti] = ptr + lay.up_rel_off;
        h_down[dst_ti] = ptr + lay.down_rel_off;
      }
    }

    const void** d_gate = d_ptrs_all + slice_ptr_off;
    const void** d_up = d_gate + slice_n;
    const void** d_down = d_up + slice_n;
    dma_.copy_h2d_async(const_cast<void**>(d_gate), h_gate, slice_n * 3u * sizeof(void*));
    dma_.record_and_wait_on(compute_stream);

    const float* x_slice = d_normed + static_cast<std::size_t>(t_beg) * H;
    float* hidden_slice = d_exp_hidden + static_cast<std::size_t>(t_beg) * k_used * ff_exp;
    const float* w_slice = d_topk_weights + static_cast<std::size_t>(t_beg) * k_used;
    float* out_slice = d_moe_out + static_cast<std::size_t>(t_beg) * H;

    glm5_cuda_moe_gate_up_swiglu_ptrs(
        x_slice, d_gate, d_up, lay.gate_type, lay.up_type, hidden_slice,
        slice_T, H, k_used, ff_exp, cfg_.swiglu_limit_exp, compute_stream);
    glm5_cuda_moe_down_accum_ptrs(
        hidden_slice, w_slice, d_down, lay.down_type,
        out_slice, slice_T, H, k_used, ff_exp, compute_stream);

    for (int s : scratch_used_slots_) {
      if (s >= 0 && static_cast<std::size_t>(s) < slot_read_done_.size()) {
        check_cuda(cudaEventRecord(slot_read_done_[static_cast<std::size_t>(s)], compute_stream),
                   "Glm5ExpertTierManager cudaEventRecord slot_read_done");
        slot_has_reader_[static_cast<std::size_t>(s)] = true;
      }
    }

    t_beg = t_end;
  }
}

Glm5ExpertTierStats Glm5ExpertTierManager::stats() const noexcept {
  Glm5ExpertTierStats s;
  s.total_routed_experts = total_routed_experts_;
  s.hot_experts = hot_count_;
  s.warm_experts = warm_count_;
  s.cold_experts = cold_count_;
  s.lru_slots = lru_slab_.capacity();
  s.hot_hits = hot_hits_;
  s.lru_hits = lru_hits_;
  s.warm_hits = warm_hits_;
  s.cold_hits = cold_hits_;
  s.evictions = evictions_;
  s.h2d_bytes = h2d_bytes_;
  s.willneed_calls = mmap_.has_value() ? mmap_->total_willneed_calls() : st_willneed_calls_;
  s.willneed_bytes = mmap_.has_value() ? mmap_->total_willneed_bytes() : st_willneed_bytes_;
  s.hot_vram_bytes = hot_vram_.bytes;
  s.lru_vram_bytes = lru_slab_.total_bytes();
  std::uint64_t ptr_bytes = d_slice_ptrs_.bytes;
  for (const auto& lay : layers_) {
    ptr_bytes += lay.d_all_hot_gate_ptrs.bytes + lay.d_all_hot_up_ptrs.bytes + lay.d_all_hot_down_ptrs.bytes;
  }
  ptr_bytes += d_group_tiles_.bytes + d_group_total_tiles_.bytes + d_sorted_tok_.bytes + d_sorted_ti_.bytes +
               d_moe_down_slots_.bytes;
  s.ptr_table_vram_bytes = ptr_bytes;
  s.warm_host_bytes = warm_region_.size();
  s.bounce_host_bytes = bounce_.valid() ? (static_cast<std::uint64_t>(bounce_.num_slots()) * bounce_.slot_bytes()) : 0;
  s.reader_wait_events = reader_wait_events_;
  s.warm_registered = warm_region_.registered();
  s.parked = parked_;
  return s;
}

bool Glm5ExpertTierManager::all_experts_hot() const noexcept {
  return warm_count_ == 0 && cold_count_ == 0;
}

}  // namespace ingine::glm5
