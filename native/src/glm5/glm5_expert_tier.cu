#include "glm5/glm5_expert_tier.h"

#include "glm5/glm5_cuda_quant.h"
#include "glm5/glm5_quant_cpu.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_set>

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

  // Populate WARM HostRegion.
  if (total_warm_bytes_ > 0) {
    warm_region_ = ingine::HostRegion(static_cast<std::size_t>(total_warm_bytes_));
    if (safetensors_ != nullptr) {
      for (int il = 0; il < cfg_.n_layers; ++il) {
        if (!layers_[static_cast<std::size_t>(il)].is_moe) continue;
        for (int e = 0; e < cfg_.n_expert; ++e) {
          const auto& pl = placements_[static_cast<std::size_t>(il) * cfg_.n_expert + e];
          if (pl.tier != Tier::Warm) continue;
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
  }

  // Size LRU cache for any non-HOT experts.
  if (warm_count_ + cold_count_ > 0) {
    const int min_required = std::max(cfg_.n_expert_used, tier_cfg_.min_lru_slots);
    const int by_budget = (max_bundle_bytes_ > 0)
                              ? static_cast<int>(tier_cfg_.lru_vram_budget_bytes / max_bundle_bytes_)
                              : 0;
    const int total_non_hot = static_cast<int>(std::min<std::uint64_t>(warm_count_ + cold_count_, 1000000ull));
    configured_lru_slots_ = std::max(min_required, std::min(total_non_hot, std::max(min_required, by_budget)));
    bounce_ = ingine::PinnedBounceRing(tier_cfg_.bounce_slots, static_cast<std::size_t>(max_bundle_bytes_));
  }

  ensure_ready();
}

void Glm5ExpertTierManager::copy_expert_bundle_to_host(int il, int e, std::byte* dst_bundle) const {
  const auto& lay = layers_[static_cast<std::size_t>(il)];
  if (safetensors_ != nullptr) {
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

void Glm5ExpertTierManager::populate_hot_vram() {
  if (total_hot_bytes_ == 0 || hot_vram_.p != nullptr) return;
  hot_vram_ = ingine::DeviceBuffer(static_cast<std::size_t>(total_hot_bytes_));
  if (safetensors_ != nullptr) {
    std::vector<std::byte> stage(static_cast<std::size_t>(max_bundle_bytes_));
    for (int il = 0; il < cfg_.n_layers; ++il) {
      const auto& lay = layers_[static_cast<std::size_t>(il)];
      if (!lay.is_moe) continue;
      for (int e = 0; e < cfg_.n_expert; ++e) {
        const auto& pl = placements_[static_cast<std::size_t>(il) * cfg_.n_expert + e];
        if (pl.tier != Tier::Hot) continue;
        copy_expert_bundle_to_host(il, e, stage.data());
        hot_vram_.copy_from_host(stage.data(), static_cast<std::size_t>(lay.bundle_bytes),
                                 static_cast<std::size_t>(pl.offset));
      }
    }
    rebuild_all_hot_pointer_tables();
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
      hot_vram_.copy_from_host(stage.data(), static_cast<std::size_t>(task.exp_bytes),
                               static_cast<std::size_t>(pl.offset + task.dst_rel_off));
    }
  }
  rebuild_all_hot_pointer_tables();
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
  sync_all_slot_readers();
  try {
    dma_.synchronize();
  } catch (...) {
  }
  destroy_slot_events();
}

void Glm5ExpertTierManager::ensure_slice_ptr_buffers(std::size_t count) {
  if (count <= slice_ptr_cap_) return;
  slice_ptr_cap_ = count;
  const std::size_t bytes = count * sizeof(void*);
  d_slice_gate_ptrs_ = ingine::DeviceBuffer(bytes);
  d_slice_up_ptrs_ = ingine::DeviceBuffer(bytes);
  d_slice_down_ptrs_ = ingine::DeviceBuffer(bytes);
}

void Glm5ExpertTierManager::ensure_group_buffers(int T, int k_used, int n_expert, int H,
                                                 cudaStream_t compute_stream) {
  const int max_tiles = glm5_cuda_moe_group_max_tiles(T, k_used, n_expert, kGlm5MoeGroupTileT);
  if (T <= group_T_cap_ && max_tiles <= group_max_tiles_cap_ && d_group_total_tiles_.p != nullptr) return;
  if (d_group_total_tiles_.p != nullptr) {
    check_cuda(cudaStreamSynchronize(compute_stream), "Glm5ExpertTierManager::ensure_group_buffers sync");
  }
  group_T_cap_ = std::max(group_T_cap_, T);
  group_max_tiles_cap_ = std::max(group_max_tiles_cap_, max_tiles);
  const std::size_t n_slots = static_cast<std::size_t>(group_T_cap_) * static_cast<std::size_t>(k_used);
  d_group_tiles_ = ingine::DeviceBuffer(static_cast<std::size_t>(group_max_tiles_cap_) * 3u * sizeof(std::int32_t));
  d_group_total_tiles_ = ingine::DeviceBuffer(sizeof(std::int32_t));
  d_sorted_tok_ = ingine::DeviceBuffer(n_slots * sizeof(std::int32_t));
  d_sorted_ti_ = ingine::DeviceBuffer(n_slots * sizeof(std::int32_t));
  d_moe_down_slots_ = ingine::DeviceBuffer(n_slots * static_cast<std::size_t>(H) * sizeof(float));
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

  freed += d_slice_gate_ptrs_.bytes + d_slice_up_ptrs_.bytes + d_slice_down_ptrs_.bytes;
  d_slice_gate_ptrs_ = ingine::DeviceBuffer{};
  d_slice_up_ptrs_ = ingine::DeviceBuffer{};
  d_slice_down_ptrs_ = ingine::DeviceBuffer{};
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
      freed += d_slice_gate_ptrs_.bytes + d_slice_up_ptrs_.bytes + d_slice_down_ptrs_.bytes;
      d_slice_gate_ptrs_ = ingine::DeviceBuffer{};
      d_slice_up_ptrs_ = ingine::DeviceBuffer{};
      d_slice_down_ptrs_ = ingine::DeviceBuffer{};
      slice_ptr_cap_ = 0;
    }
  }
  if (target_free_bytes > 0) {
    freed += release_group_buffers();
  }
  return freed;
}

void Glm5ExpertTierManager::execute_moe_layer(int layer_idx, const float* d_normed,
                                                const std::int32_t* d_topk_ids, const float* d_topk_weights,
                                                float* d_exp_hidden, float* d_moe_out, int T,
                                                cudaStream_t compute_stream) {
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

  // Non-all-HOT layer: copy chunk top-k routing IDs, advise NVMe readahead for COLD experts,
  // and execute deadlock-free token slices bounded by lru_slab_.capacity().
  std::vector<std::int32_t> h_topk(static_cast<std::size_t>(T) * static_cast<std::size_t>(k_used));
  check_cuda(cudaMemcpyAsync(h_topk.data(), d_topk_ids, h_topk.size() * sizeof(std::int32_t),
                             cudaMemcpyDeviceToHost, compute_stream),
             "Glm5ExpertTierManager cudaMemcpyAsync topk_ids D2H");
  check_cuda(cudaStreamSynchronize(compute_stream), "Glm5ExpertTierManager sync topk_ids");

  if (tier_cfg_.enable_willneed && cold_count_ > 0 && mmap_.has_value()) {
    std::unordered_set<int> advised;
    for (std::int32_t e : h_topk) {
      if (e < 0 || e >= cfg_.n_expert) {
        throw std::out_of_range("Glm5ExpertTierManager: routed expert id out of range");
      }
      const auto& pl = placements_[static_cast<std::size_t>(layer_idx) * cfg_.n_expert + e];
      if (pl.tier == Tier::Cold && advised.insert(e).second) {
        mmap_->advise_span_willneed(lay.span_gate, static_cast<std::uint64_t>(e) * lay.gate_exp_bytes,
                                    static_cast<std::size_t>(lay.gate_exp_bytes));
        mmap_->advise_span_willneed(lay.span_up, static_cast<std::uint64_t>(e) * lay.up_exp_bytes,
                                    static_cast<std::size_t>(lay.up_exp_bytes));
        mmap_->advise_span_willneed(lay.span_down, static_cast<std::uint64_t>(e) * lay.down_exp_bytes,
                                    static_cast<std::size_t>(lay.down_exp_bytes));
      }
    }
  }

  ensure_slice_ptr_buffers(static_cast<std::size_t>(T) * static_cast<std::size_t>(k_used));
  const int lru_cap = std::max(k_used, lru_slab_.capacity());
  const std::uint8_t* hot_base = static_cast<const std::uint8_t*>(hot_vram_.p);

  std::vector<const void*> h_gate_ptrs;
  std::vector<const void*> h_up_ptrs;
  std::vector<const void*> h_down_ptrs;
  std::unordered_set<int> slice_non_hot;
  std::vector<int> token_non_hot;

  int t_beg = 0;
  while (t_beg < T) {
    slice_non_hot.clear();
    int t_end = t_beg;
    while (t_end < T) {
      std::unordered_set<int> trial = slice_non_hot;
      for (int i = 0; i < k_used; ++i) {
        const int e = h_topk[static_cast<std::size_t>(t_end) * k_used + i];
        if (e < 0 || e >= cfg_.n_expert) {
          throw std::out_of_range("Glm5ExpertTierManager: routed expert id out of range");
        }
        const auto& pl = placements_[static_cast<std::size_t>(layer_idx) * cfg_.n_expert + e];
        if (pl.tier != Tier::Hot) trial.insert(e);
      }
      if (static_cast<int>(trial.size()) > lru_cap && t_end > t_beg) {
        break;
      }
      slice_non_hot = std::move(trial);
      ++t_end;
      if (static_cast<int>(slice_non_hot.size()) >= lru_cap) {
        break;
      }
    }

    const int slice_T = t_end - t_beg;
    ++pin_gen_;

    // Pin all currently resident LRU hits first so subsequent misses never evict a hit from this slice.
    std::vector<int> misses;
    std::vector<int> slice_used_slots;
    std::vector<std::uint8_t*> expert_vram_ptrs(static_cast<std::size_t>(cfg_.n_expert), nullptr);
    for (int e : slice_non_hot) {
      const auto& pl = placements_[static_cast<std::size_t>(layer_idx) * cfg_.n_expert + e];
      const int hit_slot = lru_slab_.touch_and_pin(expert_key(layer_idx, e), pin_gen_, pl.priority);
      if (hit_slot >= 0) {
        expert_vram_ptrs[static_cast<std::size_t>(e)] = lru_slab_.slot_ptr(hit_slot);
        slice_used_slots.push_back(hit_slot);
      } else {
        misses.push_back(e);
      }
    }

    bool any_dma = false;
    for (int e : misses) {
      const auto& pl = placements_[static_cast<std::size_t>(layer_idx) * cfg_.n_expert + e];
      const auto acq = lru_slab_.acquire(expert_key(layer_idx, e), pin_gen_, pl.priority);
      if (acq.evicted) ++evictions_;
      slice_used_slots.push_back(acq.slot);
      if (acq.slot >= 0 && static_cast<std::size_t>(acq.slot) < slot_has_reader_.size() &&
          slot_has_reader_[static_cast<std::size_t>(acq.slot)]) {
        // Order prior compute-stream kernel readers before DMA overwrites this reused LRU slot.
        check_cuda(cudaStreamWaitEvent(dma_.stream(), slot_read_done_[static_cast<std::size_t>(acq.slot)], 0),
                   "Glm5ExpertTierManager cudaStreamWaitEvent dma wait prior reader");
        slot_has_reader_[static_cast<std::size_t>(acq.slot)] = false;
        ++reader_wait_events_;
      }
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
        ++warm_hits_;
      } else {
        const auto slot = bounce_.acquire();
        copy_expert_bundle_to_host(layer_idx, e, reinterpret_cast<std::byte*>(slot.ptr));
        dma_.copy_h2d_async(acq.vram_ptr, slot.ptr, static_cast<std::size_t>(lay.bundle_bytes));
        bounce_.mark_submitted(slot.index, dma_.stream());
        ++cold_hits_;
      }
      h2d_bytes_ += lay.bundle_bytes;
      expert_vram_ptrs[static_cast<std::size_t>(e)] = acq.vram_ptr;
      any_dma = true;
    }

    if (any_dma) {
      dma_.record_and_wait_on(compute_stream);
    }

    // Count exact per-routing hits in this slice (Hot vs LRU-hit vs already accounted Warm/Cold misses).
    std::unordered_set<int> miss_set(misses.begin(), misses.end());
    h_gate_ptrs.resize(static_cast<std::size_t>(slice_T) * k_used);
    h_up_ptrs.resize(static_cast<std::size_t>(slice_T) * k_used);
    h_down_ptrs.resize(static_cast<std::size_t>(slice_T) * k_used);
    for (int dt = 0; dt < slice_T; ++dt) {
      for (int i = 0; i < k_used; ++i) {
        const std::size_t src_ti = static_cast<std::size_t>(t_beg + dt) * k_used + i;
        const std::size_t dst_ti = static_cast<std::size_t>(dt) * k_used + i;
        const int e = h_topk[src_ti];
        const auto& pl = placements_[static_cast<std::size_t>(layer_idx) * cfg_.n_expert + e];
        const std::uint8_t* ptr = nullptr;
        if (pl.tier == Tier::Hot) {
          ptr = hot_base + pl.offset;
          ++hot_hits_;
        } else {
          ptr = expert_vram_ptrs[static_cast<std::size_t>(e)];
          if (miss_set.find(e) == miss_set.end()) {
            ++lru_hits_;
          }
        }
        h_gate_ptrs[dst_ti] = ptr;
        h_up_ptrs[dst_ti] = ptr + lay.up_rel_off;
        h_down_ptrs[dst_ti] = ptr + lay.down_rel_off;
      }
    }

    const std::size_t ptr_bytes = h_gate_ptrs.size() * sizeof(void*);
    check_cuda(cudaMemcpyAsync(d_slice_gate_ptrs_.p, h_gate_ptrs.data(), ptr_bytes, cudaMemcpyHostToDevice,
                               compute_stream),
               "cudaMemcpyAsync slice gate ptrs");
    check_cuda(
        cudaMemcpyAsync(d_slice_up_ptrs_.p, h_up_ptrs.data(), ptr_bytes, cudaMemcpyHostToDevice, compute_stream),
        "cudaMemcpyAsync slice up ptrs");
    check_cuda(cudaMemcpyAsync(d_slice_down_ptrs_.p, h_down_ptrs.data(), ptr_bytes, cudaMemcpyHostToDevice,
                               compute_stream),
               "cudaMemcpyAsync slice down ptrs");

    const float* x_slice = d_normed + static_cast<std::size_t>(t_beg) * H;
    float* hidden_slice = d_exp_hidden + static_cast<std::size_t>(t_beg) * k_used * ff_exp;
    const float* w_slice = d_topk_weights + static_cast<std::size_t>(t_beg) * k_used;
    float* out_slice = d_moe_out + static_cast<std::size_t>(t_beg) * H;

    glm5_cuda_moe_gate_up_swiglu_ptrs(
        x_slice, reinterpret_cast<const void* const*>(d_slice_gate_ptrs_.p),
        reinterpret_cast<const void* const*>(d_slice_up_ptrs_.p), lay.gate_type, lay.up_type, hidden_slice,
        slice_T, H, k_used, ff_exp, cfg_.swiglu_limit_exp, compute_stream);
    glm5_cuda_moe_down_accum_ptrs(
        hidden_slice, w_slice, reinterpret_cast<const void* const*>(d_slice_down_ptrs_.p), lay.down_type,
        out_slice, slice_T, H, k_used, ff_exp, compute_stream);

    for (int s : slice_used_slots) {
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
  s.willneed_calls = mmap_.has_value() ? mmap_->total_willneed_calls() : 0;
  s.willneed_bytes = mmap_.has_value() ? mmap_->total_willneed_bytes() : 0;
  s.hot_vram_bytes = hot_vram_.bytes;
  s.lru_vram_bytes = lru_slab_.total_bytes();
  std::uint64_t ptr_bytes = d_slice_gate_ptrs_.bytes + d_slice_up_ptrs_.bytes + d_slice_down_ptrs_.bytes;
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
