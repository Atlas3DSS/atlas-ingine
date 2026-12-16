// Continuous-batching runtime and generator (B = 1..64+ concurrent sequences) with paged full-attention KV
// cache (page size 64), per-slot sliding rings + 4-tap conv states, bucketed CUDA-graph decode capture, and
// zero-copy Prefiller slot integration.
#include "model/batch_engine.h"

#include "core/act.h"
#include "core/arena.h"
#include "core/device.h"
#include "core/hal.h"
#include "core/host_memory.h"
#include "core/ops.h"
#include "core/safetensors.h"
#include "ingine/batch_spec_plan.h"
#include "ingine/cow_context_tree.h"
#include "ingine/platos_key.h"
#include "kernels/batch/batch.h"
#include "kernels/dense/dense.h"
#include "kernels/draft/batch_draft.h"
#include "kernels/draft/draft.h"
#include "kernels/head/head.h"
#include "kernels/prefill/prefill.h"
#include "model/batch_drafter.h"
#include "model/batch_prefix_cache.h"
#include "model/batch_spec_trace.h"
#include "model/kv_checkpoint.h"
#include "model/prefill.h"
#include "model/runtime.h"
#include "model/vision.h"
#include "model/weights_gguf.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ingine::model {
namespace {

// Test-only seam allowing matched-chunk-boundary verification (e.g. cold 63+1+1 vs cached 63->64->65)
// without linker symbol wrapping. Empty in production (zero overhead).
std::mutex g_test_splits_mu;
std::vector<int> g_test_prefill_splits;

std::vector<int> snapshot_test_prefill_splits() {
  std::lock_guard<std::mutex> lock(g_test_splits_mu);
  return g_test_prefill_splits;
}

std::mutex g_spec_trace_mu;
BatchSpecTraceConfig g_spec_trace_cfg;

BatchSpecTraceConfig snapshot_spec_trace_cfg() {
  std::lock_guard<std::mutex> lock(g_spec_trace_mu);
  return g_spec_trace_cfg;
}

namespace bk = kernels::batch;
namespace dense = kernels::dense;
namespace kd = kernels::draft;
namespace head = kernels::head;
namespace pk = kernels::prefill;

std::uint64_t splitmix64(std::uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

std::vector<int> build_batch_buckets(int max_batch) {
  static constexpr int kCanonical[] = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64};
  std::vector<int> out;
  for (int b : kCanonical) {
    if (b < max_batch) out.push_back(b);
  }
  for (int b = 128; b < max_batch; b <<= 1) out.push_back(b);
  out.push_back(max_batch);
  return out;
}

int bucket_for_batch(int active, int max_batch) {
  static constexpr int kCanonical[] = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64};
  for (int b : kCanonical) {
    if (b >= active && b <= max_batch) return b;
  }
  return max_batch;
}

constexpr int H = HIDDEN;
constexpr int kHeadChunk = 16384;  // tiled unscaled FP8/BF16 unembed chunk for M > 32 (16384 * 2304 * 2 = 75.5 MB)

double seconds_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

const float* f32p(const Tensor& t) { return static_cast<const float*>(t.data); }
const ActT* bf16p(const Tensor& t) { return static_cast<const ActT*>(t.data); }
const ActT* bf16p(const void* p) { return static_cast<const ActT*>(p); }

dense::Matrix matrix(const Dense& d) {
  return dense::Matrix{d.w.data, static_cast<const float*>(d.scale.data), d.rows(), d.q5_k(),
                       static_cast<const std::int64_t*>(d.blk_off.data),
                       static_cast<const std::int32_t*>(d.blk_soff.data),
                       static_cast<const std::uint16_t*>(d.q8_scale.data)};
}

std::vector<int> proj_layout(bool full, bool single_input) {
  std::vector<int> t;
  for (int s = 0; s < num_segs(full); ++s) {
    t.push_back(SEG_BEGIN[s]);
    t.push_back(SEG_BEGIN[s + 1]);
    t.push_back(single_input ? 0 : SEG_INPUT[s]);
  }
  return t;
}

DeviceBuffer upload_ints(const std::vector<int>& v) {
  DeviceBuffer b(v.size() * sizeof(int));
  b.copy_from_host(v.data(), v.size() * sizeof(int));
  return b;
}

std::vector<const float*> blocks_of(int l, int p, const float* B0, const float* B1, float* const* B2, float* const* E) {
  if (l < 1) return {};
  if (l < 7) return {B0};
  if (l < 13) return {B0, B1};
  if (l < 19) return {B0, B1, B2[l < LOOP_END ? p : 2]};
  return {B0, B1, B2[2], E[2]};
}

head::SamplingParams to_head_params(const Sampling& sampling) {
  head::SamplingParams p;
  p.temperature = sampling.temperature;
  p.top_k = sampling.top_k;
  p.top_p = sampling.top_p;
  for (std::int32_t id : sampling.banned_tokens) {
    if (id >= 0 && p.banned.count < head::BannedTokens::kMax) p.banned.ids[p.banned.count++] = id;
  }
  return p;
}

bool same_banned(const head::BannedTokens& a, const head::BannedTokens& b) {
  if (a.count != b.count) return false;
  for (int i = 0; i < a.count; ++i)
    if (a.ids[i] != b.ids[i]) return false;
  return true;
}

// ----------------------------------------------------------------------------- Per-slot state + paged full KV pool

struct BatchStatePool {
  int max_batch = 1;
  int max_ctx = 0;
  bool kv_fp8 = false;
  int max_pages_per_slot = 0;
  int num_pages = 0;
  int pages_per_ring_block = 0;
  std::size_t page_one_side_bytes = 0;

  // Per-slot contiguous slices for small recurrent buffers (`ring_pos`, `conv_*`).
  // Sliding rings (`k_ring`, `v_ring`) are allocated on demand as 160 MiB blocks from `k_full_pool`/`v_full_pool`
  // and addressed via fixed device pointer tables `k_ring_slot_ptrs[s]` / `v_ring_slot_ptrs[s]` (CUDA-graph safe).
  std::size_t ring_slot_stride = std::size_t(NUM_SLIDING_VISITS) * WINDOW * KV_DIM;
  std::size_t ring_pos_slot_stride = std::size_t(NUM_SLIDING_VISITS) * WINDOW;
  std::size_t conv_kv_slot_stride = std::size_t(NUM_VISITS) * (CONV_K - 1) * KV_DIM;
  std::size_t conv_h_slot_stride = std::size_t(NUM_VISITS) * (CONV_K - 1) * HIDDEN;

  DeviceBuffer ring_pos;
  DeviceBuffer conv_k, conv_v, conv_attn, conv_mlp;
  DeviceBuffer slot_pos;          // int64 [max_batch]
  DeviceBuffer k_ring_slot_ptrs;  // ActT* [max_batch]
  DeviceBuffer v_ring_slot_ptrs;  // ActT* [max_batch]

  // Unified paged full-attention KV & sliding-ring backing pool: [total_pool_pages, NUM_FULL_VISITS, kPageSize, 8, 128]
  // Prefill writes and attends directly through `page_table`, eliminating the max_ctx-sized scratch buffer.
  DeviceBuffer k_full_pool, v_full_pool;
  DeviceBuffer page_table;  // int32 [max_batch, max_pages_per_slot]
  // Optional per-slot causal thermal page heat accumulator [max_batch, thermal_max_pages] FP32 (#1034 Hook A).
  DeviceBuffer thermal_heat;
  int thermal_max_pages = 0;

  // Refcounted host-side allocator for physical full-KV pages + unified sliding-ring blocks.
  PagedKvPagePool pages;
  std::vector<std::vector<int>> slot_pages;
  std::vector<int> slot_pos_host;
  std::vector<bool> slot_in_use;
  std::vector<int> slot_ring_block;
  std::vector<ActT*> slot_k_ring_host;
  std::vector<ActT*> slot_v_ring_host;

  void init(int max_b, int ctx, bool fp8, int max_kv_tokens, std::size_t extra_reserve_bytes = 0,
            std::optional<std::size_t> vram_budget_bytes = std::nullopt, bool prefix_cache = true, int park_mb = -1) {
    max_batch = max_b;
    max_ctx = ctx;
    kv_fp8 = fp8;

    std::size_t free_bytes = 0, total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));

    BatchPoolSizingInput in{};
    in.max_batch = max_b;
    in.max_ctx = ctx;
    in.kv_fp8 = fp8;
    in.max_kv_tokens = max_kv_tokens;
    in.free_bytes = free_bytes;
    in.decoder_reserve_bytes = extra_reserve_bytes;
    in.vram_budget_bytes = vram_budget_bytes;
    in.prefix_cache = prefix_cache;
    in.park_mb = park_mb;
    in.page_size = bk::kPageSize;
    in.window = WINDOW;
    in.conv_k = CONV_K;
    in.num_visits = NUM_VISITS;
    in.num_full_visits = NUM_FULL_VISITS;
    in.num_sliding_visits = NUM_SLIDING_VISITS;
    in.kv_dim = KV_DIM;
    in.hidden = HIDDEN;
    in.act_bytes = sizeof(ActT);

    const BatchPoolSizingPlan plan = plan_batch_pool_sizing(in);
    if (!plan.ok) {
      throw std::runtime_error(
          "BatchStatePool: insufficient VRAM for pool + decoder reserve (need >= " +
          std::to_string(plan.min_required_bytes >> 20) + " MiB [fixed=" +
          std::to_string(plan.fixed_small_bytes >> 20) + " MiB, decoder=" +
          std::to_string(extra_reserve_bytes >> 20) + " MiB, slack=" +
          std::to_string(plan.runtime_slack_bytes >> 20) + " MiB], available=" +
          std::to_string(plan.effective_budget_bytes >> 20) + " MiB, max_batch=" + std::to_string(max_b) +
          ", max_ctx=" + std::to_string(ctx) + ")");
    }

    max_pages_per_slot = plan.max_pages_per_slot;
    pages_per_ring_block = plan.pages_per_ring_block;
    page_one_side_bytes = plan.page_one_side_bytes;
    num_pages = plan.unified_ring_blocks ? plan.total_pool_pages : plan.kv_page_cap;

    ring_pos = DeviceBuffer(std::size_t(max_b) * ring_pos_slot_stride * sizeof(std::int64_t));
    conv_k = DeviceBuffer(std::size_t(max_b) * conv_kv_slot_stride * sizeof(float));
    conv_v = DeviceBuffer(std::size_t(max_b) * conv_kv_slot_stride * sizeof(float));
    conv_attn = DeviceBuffer(std::size_t(max_b) * conv_h_slot_stride * sizeof(float));
    conv_mlp = DeviceBuffer(std::size_t(max_b) * conv_h_slot_stride * sizeof(float));
    slot_pos = DeviceBuffer(std::size_t(max_b) * sizeof(std::int64_t));
    k_ring_slot_ptrs = DeviceBuffer(std::size_t(max_b) * sizeof(ActT*));
    v_ring_slot_ptrs = DeviceBuffer(std::size_t(max_b) * sizeof(ActT*));

    ring_pos.fill(0xff);
    conv_k.fill(0);
    conv_v.fill(0);
    conv_attn.fill(0);
    conv_mlp.fill(0);
    slot_pos.fill(0);
    k_ring_slot_ptrs.fill(0);
    v_ring_slot_ptrs.fill(0);

    k_full_pool = DeviceBuffer(std::size_t(plan.total_pool_pages) * page_one_side_bytes);
    v_full_pool = DeviceBuffer(std::size_t(plan.total_pool_pages) * page_one_side_bytes);
    k_full_pool.fill(0);
    v_full_pool.fill(0);

    page_table = DeviceBuffer(std::size_t(max_b) * max_pages_per_slot * sizeof(std::int32_t));
    page_table.fill(0xff);  // -1

    pages.init_unified(plan.total_pool_pages, plan.pages_per_ring_block, plan.kv_page_cap);
    slot_pages.assign(max_b, {});
    for (auto& sp : slot_pages) sp.reserve(std::size_t(max_pages_per_slot));
    slot_pos_host.assign(max_b, 0);
    slot_in_use.assign(max_b, false);
    slot_ring_block.assign(max_b, -1);
    slot_k_ring_host.assign(max_b, nullptr);
    slot_v_ring_host.assign(max_b, nullptr);

    if (const char* mlog = std::getenv("INGINE_MEM_LOG"); mlog && mlog[0] != '\0' && mlog[0] != '0') {
      std::fprintf(stderr,
                   "[BatchStatePool] max_batch=%d max_ctx=%d kv_fp8=%d mode=%s total_pool_pages=%d blocks=%d "
                   "pages_per_block=%d kv_cap=%d fixed_small=%zuMiB pool=%zuMiB decoder_res=%zuMiB slack=%zuMiB "
                   "free_before=%zuMiB\n",
                   max_b, ctx, int(fp8), plan.unified_ring_blocks ? "unified" : "explicit", plan.total_pool_pages,
                   plan.num_ring_blocks, plan.pages_per_ring_block, plan.kv_page_cap, plan.fixed_small_bytes >> 20,
                   (std::size_t(plan.total_pool_pages) * plan.bytes_per_page) >> 20, extra_reserve_bytes >> 20,
                   plan.runtime_slack_bytes >> 20, free_bytes >> 20);
    }
  }

  // Zero-copy State view pointing directly at slot `s`'s sliding rings, conv states, and paged full-KV pool.
  State prefill_view(int s) const {
    State st;
    st.max_ctx = max_ctx;
    st.kv_fp8 = kv_fp8;
    st.k_pool = k_full_pool.p;
    st.v_pool = v_full_pool.p;
    st.pool_page_table = static_cast<const std::int32_t*>(page_table.p);
    st.pool_slot = s;
    st.pool_max_pages = max_pages_per_slot;
    st.kv_v4 = false;
    st.k_ring = rm(slot_k_ring_host[std::size_t(s)], kActDType, {NUM_SLIDING_VISITS, WINDOW, KV_HEADS, HEAD_DIM});
    st.v_ring = rm(slot_v_ring_host[std::size_t(s)], kActDType, {NUM_SLIDING_VISITS, WINDOW, KV_HEADS, HEAD_DIM});
    st.ring_pos = rm(static_cast<std::int64_t*>(ring_pos.p) + std::size_t(s) * ring_pos_slot_stride, DType::I64,
                     {NUM_SLIDING_VISITS, WINDOW});
    st.conv_k = rm(static_cast<float*>(conv_k.p) + std::size_t(s) * conv_kv_slot_stride, DType::FP32,
                   {NUM_VISITS, CONV_K - 1, KV_DIM});
    st.conv_v = rm(static_cast<float*>(conv_v.p) + std::size_t(s) * conv_kv_slot_stride, DType::FP32,
                   {NUM_VISITS, CONV_K - 1, KV_DIM});
    st.conv_attn = rm(static_cast<float*>(conv_attn.p) + std::size_t(s) * conv_h_slot_stride, DType::FP32,
                      {NUM_VISITS, CONV_K - 1, HIDDEN});
    st.conv_mlp = rm(static_cast<float*>(conv_mlp.p) + std::size_t(s) * conv_h_slot_stride, DType::FP32,
                     {NUM_VISITS, CONV_K - 1, HIDDEN});
    st.length = 0;
    if (thermal_heat.p && thermal_max_pages > 0) {
      st.thermal_heat = static_cast<float*>(thermal_heat.p) + std::size_t(s) * std::size_t(thermal_max_pages);
      st.thermal_max_pages = thermal_max_pages;
    }
    return st;
  }

  void init_thermal(int max_b, int ctx) {
    thermal_max_pages = (ctx + kernels::draft::THERMAL_PAGE - 1) / kernels::draft::THERMAL_PAGE;
    thermal_heat = DeviceBuffer(std::size_t(max_b) * std::size_t(thermal_max_pages) * sizeof(float));
    thermal_heat.fill(0);
  }

  int free_slot_count() const {
    int n = 0;
    for (bool used : slot_in_use)
      if (!used) ++n;
    return n;
  }

  int active_slot_count() const { return max_batch - free_slot_count(); }

  int alloc_slot(cudaStream_t stream) {
    for (int s = 0; s < max_batch; ++s) {
      if (!slot_in_use[s]) {
        bool needs_zero = false;
        const int blk = pages.alloc_ring_block(needs_zero);
        if (blk < 0) return -1;
        const std::size_t byte_off = std::size_t(pages.block_start_page(blk)) * page_one_side_bytes;
        ActT* kr = reinterpret_cast<ActT*>(static_cast<char*>(k_full_pool.p) + byte_off);
        ActT* vr = reinterpret_cast<ActT*>(static_cast<char*>(v_full_pool.p) + byte_off);
        slot_ring_block[std::size_t(s)] = blk;
        slot_k_ring_host[std::size_t(s)] = kr;
        slot_v_ring_host[std::size_t(s)] = vr;
        slot_in_use[s] = true;
        slot_pages[s].clear();
        slot_pos_host[s] = 0;
        try {
          if (needs_zero) {
            CUDA_CHECK(cudaMemsetAsync(kr, 0, ring_slot_stride * sizeof(ActT), stream));
            CUDA_CHECK(cudaMemsetAsync(vr, 0, ring_slot_stride * sizeof(ActT), stream));
          }
          CUDA_CHECK(cudaMemcpyAsync(static_cast<ActT**>(k_ring_slot_ptrs.p) + s, &slot_k_ring_host[std::size_t(s)],
                                     sizeof(ActT*), cudaMemcpyHostToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(static_cast<ActT**>(v_ring_slot_ptrs.p) + s, &slot_v_ring_host[std::size_t(s)],
                                     sizeof(ActT*), cudaMemcpyHostToDevice, stream));
        } catch (...) {
          pages.free_ring_block(blk);
          slot_ring_block[std::size_t(s)] = -1;
          slot_k_ring_host[std::size_t(s)] = nullptr;
          slot_v_ring_host[std::size_t(s)] = nullptr;
          slot_in_use[s] = false;
          throw;
        }
        return s;
      }
    }
    return -1;
  }

  bool attach_committed_pages(int s, std::span<const int> committed, cudaStream_t stream) {
    if (committed.empty()) return true;
    auto& sp = slot_pages[s];
    const int cur = int(sp.size());
    if (cur + int(committed.size()) > max_pages_per_slot) return false;
    // Reserve capacity BEFORE retaining any page ref so a host std::bad_alloc never leaks active_refs.
    sp.reserve(std::size_t(cur) + committed.size());
    for (int p : committed) {
      pages.retain_committed_page(p);
      try {
        sp.push_back(p);
      } catch (...) {
        pages.release_active_page(p);
        throw;
      }
    }
    std::int32_t* dev_row = static_cast<std::int32_t*>(page_table.p) + std::size_t(s) * max_pages_per_slot;
    CUDA_CHECK(cudaMemcpyAsync(dev_row + cur, sp.data() + cur, committed.size() * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream));
    return true;
  }

  // Zero-copy Copy-on-Write parent page attachment for CowContextNode::cow_fork:
  // retains committed parent pages via PagedKvPagePool::cow_retain_parent_pages (0 B parent KV copied)
  // and writes only the int32 page-table indices for child slot `s`.
  bool attach_cow_parent_pages(int s, std::span<const int> committed, cudaStream_t stream) {
    if (committed.empty()) return true;
    auto& sp = slot_pages[s];
    const int cur = int(sp.size());
    if (cur + int(committed.size()) > max_pages_per_slot) return false;
    sp.reserve(std::size_t(cur) + committed.size());
    pages.cow_retain_parent_pages(committed);
    for (int p : committed) sp.push_back(p);
    std::int32_t* dev_row = static_cast<std::int32_t*>(page_table.p) + std::size_t(s) * max_pages_per_slot;
    CUDA_CHECK(cudaMemcpyAsync(dev_row + cur, sp.data() + cur, committed.size() * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream));
    // Synchronize before returning so subsequent sp.push_back() cannot reallocate the pageable source buffer.
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return true;
  }

  // Copies only the fixed-size per-slot sliding-window ring and 4-tap conv recurrent buffers
  // from `src_slot` to `dst_slot` (never touches full-attention KV pages).
  void copy_slot_recurrent_state_for_cow(int dst_slot, int src_slot, cudaStream_t stream) {
    CUDA_CHECK(cudaMemcpyAsync(slot_k_ring_host[std::size_t(dst_slot)], slot_k_ring_host[std::size_t(src_slot)],
                               ring_slot_stride * sizeof(ActT), cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(slot_v_ring_host[std::size_t(dst_slot)], slot_v_ring_host[std::size_t(src_slot)],
                               ring_slot_stride * sizeof(ActT), cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(static_cast<std::int64_t*>(ring_pos.p) + std::size_t(dst_slot) * ring_pos_slot_stride,
                               static_cast<const std::int64_t*>(ring_pos.p) +
                                   std::size_t(src_slot) * ring_pos_slot_stride,
                               ring_pos_slot_stride * sizeof(std::int64_t), cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(static_cast<float*>(conv_k.p) + std::size_t(dst_slot) * conv_kv_slot_stride,
                               static_cast<const float*>(conv_k.p) + std::size_t(src_slot) * conv_kv_slot_stride,
                               conv_kv_slot_stride * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(static_cast<float*>(conv_v.p) + std::size_t(dst_slot) * conv_kv_slot_stride,
                               static_cast<const float*>(conv_v.p) + std::size_t(src_slot) * conv_kv_slot_stride,
                               conv_kv_slot_stride * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(static_cast<float*>(conv_attn.p) + std::size_t(dst_slot) * conv_h_slot_stride,
                               static_cast<const float*>(conv_attn.p) + std::size_t(src_slot) * conv_h_slot_stride,
                               conv_h_slot_stride * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(static_cast<float*>(conv_mlp.p) + std::size_t(dst_slot) * conv_h_slot_stride,
                               static_cast<const float*>(conv_mlp.p) + std::size_t(src_slot) * conv_h_slot_stride,
                               conv_h_slot_stride * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  }

  int additional_pages_needed(int s, int total_tokens) const {
    const int needed = (total_tokens + bk::kPageSize - 1) / bk::kPageSize;
    const int cur = int(slot_pages[s].size());
    return needed > cur ? (needed - cur) : 0;
  }

  bool ensure_pages(int s, int total_tokens, cudaStream_t stream) {
    const int needed = (total_tokens + bk::kPageSize - 1) / bk::kPageSize;
    if (needed > max_pages_per_slot) return false;
    auto& sp = slot_pages[s];
    const int cur = int(sp.size());
    if (needed <= cur) return true;
    const int add = needed - cur;
    if (pages.free_count() < add) return false;
    // Reserve capacity BEFORE allocating any page so a host std::bad_alloc never leaks active_refs.
    sp.reserve(std::size_t(needed));
    for (int i = 0; i < add; ++i) {
      const int p = pages.alloc_private_page();
      if (p < 0) return false;
      try {
        sp.push_back(p);
      } catch (...) {
        pages.release_active_page(p);
        throw;
      }
    }
    std::int32_t* dev_row = static_cast<std::int32_t*>(page_table.p) + std::size_t(s) * max_pages_per_slot;
    CUDA_CHECK(cudaMemcpyAsync(dev_row + cur, sp.data() + cur, std::size_t(add) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream));
    return true;
  }

  void free_slot(int s) {
    if (s < 0 || s >= max_batch || !slot_in_use[s]) return;
    for (int p : slot_pages[s]) pages.release_active_page(p);
    slot_pages[s].clear();
    if (slot_ring_block[std::size_t(s)] >= 0) {
      pages.free_ring_block(slot_ring_block[std::size_t(s)]);
      slot_ring_block[std::size_t(s)] = -1;
    }
    slot_k_ring_host[std::size_t(s)] = nullptr;
    slot_v_ring_host[std::size_t(s)] = nullptr;
    slot_pos_host[s] = 0;
    slot_in_use[s] = false;
  }

  void set_slot_pos(int s, std::int64_t pos, cudaStream_t stream) {
    slot_pos_host[s] = int(pos);
    CUDA_CHECK(cudaMemcpyAsync(static_cast<std::int64_t*>(slot_pos.p) + s, &pos, sizeof(std::int64_t),
                               cudaMemcpyHostToDevice, stream));
  }
};

// ----------------------------------------------------------------------------- BatchDecoder (B = 1..max_batch, W = 1..8)

class BatchDecoder {
 public:
  struct VerifyOutput {
    const float* logits = nullptr;  // [B * W, UNPADDED_VOCAB]
    const ActT* taps = nullptr;     // [B * W, NUM_TAPS, H]
  };

  static std::size_t estimate_bytes(int max_batch, int max_verify_width, bool dense_fp8, bool spec_enabled) {
    const int W = spec_enabled ? std::max(1, max_verify_width) : 1;
    const std::size_t attn_ws =
        spec_enabled ? std::max(bk::attn_workspace_bytes(max_batch), bk::attn_verify_workspace_bytes(max_batch, W))
                     : bk::attn_workspace_bytes(max_batch);
    BatchDecoderGeometry geom{};
    geom.hidden = std::size_t(H);
    geom.vocab = std::size_t(UNPADDED_VOCAB);
    geom.heads = std::size_t(HEADS);
    geom.head_dim = std::size_t(HEAD_DIM);
    geom.kv_dim = std::size_t(KV_DIM);
    geom.inter = std::size_t(INTER);
    geom.top_k = std::size_t(TOP_K);
    geom.proj_rows_full = std::size_t(PROJ_ROWS_FULL);
    geom.gate_rank = std::size_t(GATE_RANK);
    geom.head_chunk = std::size_t(kHeadChunk);
    geom.num_taps = std::size_t(NUM_TAPS);
    geom.num_visits = std::size_t(NUM_VISITS);
    geom.num_sliding_visits = std::size_t(NUM_SLIDING_VISITS);
    geom.act_bytes = sizeof(ActT);
    return estimate_batch_decoder_bytes(max_batch, W, dense_fp8, spec_enabled, attn_ws, geom) +
           dense::message_gates_workspace_bytes();
  }

  BatchDecoder(const Weights& w, const Ablation& abl, BatchStatePool& pool, int max_batch, int max_verify_width = 1,
               bool spec_enabled = false, std::optional<std::size_t> vram_limit_bytes = std::nullopt,
               std::size_t free_at_entry = 0)
      : w_(w),
        abl_(abl),
        pool_(pool),
        max_batch_(max_batch),
        max_verify_width_(spec_enabled ? std::max(1, max_verify_width) : 1),
        max_rows_(max_batch * max_verify_width_),
        embed_rows_(std::max(max_rows_, 8)),
        spec_enabled_(spec_enabled),
        vram_limit_bytes_(vram_limit_bytes),
        free_at_entry_(free_at_entry),
        gemm_(std::make_unique<pk::Gemm>()),
        tokens_host_(std::size_t(embed_rows_) * sizeof(std::int64_t)),
        slots_host_(std::size_t(max_batch_) * sizeof(std::int32_t)),
        wlim_host_(std::size_t(max_batch_) * sizeof(std::int32_t)) {
    auto alloc = [&](std::size_t bytes) {
      storage_.emplace_back(bytes);
      storage_.back().fill(0);
      return storage_.back().p;
    };
    const std::size_t B = std::size_t(max_batch_);
    const std::size_t M = std::size_t(max_rows_);
    const std::size_t ME = std::size_t(embed_rows_);
    auto f32 = [&](std::size_t n) { return static_cast<float*>(alloc(n * sizeof(float))); };
    auto bf16 = [&](std::size_t n) { return static_cast<ActT*>(alloc(n * sizeof(ActT))); };
    auto i32 = [&](std::size_t n) { return static_cast<int*>(alloc(n * sizeof(int))); };

    tokens_dev_ = static_cast<std::int64_t*>(alloc(ME * sizeof(std::int64_t)));
    slot_ids_dev_ = static_cast<std::int32_t*>(alloc(B * sizeof(std::int32_t)));
    slot_w_limit_dev_ = static_cast<std::int32_t*>(alloc(B * sizeof(std::int32_t)));
    B0_ = f32(ME * H), B1_ = f32(M * H);
    for (int p = 0; p < PASSES; ++p) B2_[p] = f32(M * H), E_[p] = f32(M * H);
    hid_ = f32(M * H), part_ = f32(M * H), y_ = f32(M * H), y2_ = f32(M * H);
    xin_ = bf16(3 * M * H), xm_ = bf16(M * H), xf_ = bf16(M * H);
    xin_chunk_ = M >= 2 ? bf16(3 * 8 * H) : nullptr;
    mixf_ = f32(3 * M * H), msgs_ = f32(4 * M * H), mixm_ = f32(M * H);
    proj_fp32_ = f32(M * PROJ_ROWS_FULL);
    attn_out_ = bf16(M * HEADS * HEAD_DIM);
    wo_fp32_ = f32(M * H);
    gin_ = bf16(3 * M * 2 * H);
    g16_ = bf16(3 * M * GATE_RANK);
    gate_ss_ = f32(3 * M * 16);
    router_logits_ = f32(M * EXPERTS);
    idx_ = i32(M * TOP_K);
    wts_ = f32(M * TOP_K);
    counts_ = i32(EXPERTS);
    tiles_n_ = i32(1);
    pair_token_ = i32(M * TOP_K);
    pair_dst_ = i32(M * TOP_K);
    tiles_ = static_cast<int4*>(alloc(std::size_t(pk::moe_tiles_capacity(max_rows_)) * sizeof(int4)));
    act_ = bf16(M * TOP_K * INTER);
    down_ = bf16(M * TOP_K * H);
    moe_sum_ = bf16(M * H);
    logits_ = f32(M * UNPADDED_VOCAB);
    head_fp32_ = M > 8 ? f32(M * kHeadChunk) : nullptr;
    wscratch_ = (w.dense_fp8 && M > 32) ? bf16(std::size_t(kHeadChunk) * H) : nullptr;
    attn_ws_ = DeviceBuffer(spec_enabled_ ? std::max(bk::attn_workspace_bytes(max_batch_),
                                                     bk::attn_verify_workspace_bytes(max_batch_, max_verify_width_))
                                          : bk::attn_workspace_bytes(max_batch_));
    attn_ws_.fill(0);
    gates_ws_ = DeviceBuffer(dense::message_gates_workspace_bytes());
    gates_ws_.fill(0);

    if (spec_enabled_) {
      taps_ = bf16(M * NUM_TAPS * H);
      if (max_verify_width_ > 1) {
        const std::size_t W = std::size_t(max_verify_width_);
        bk_buf_.max_W = max_verify_width_;
        bk_buf_.conv_k = f32(B * NUM_VISITS * 2 * KV_DIM);
        bk_buf_.conv_v = f32(B * NUM_VISITS * 2 * KV_DIM);
        bk_buf_.conv_attn = f32(B * NUM_VISITS * 2 * H);
        bk_buf_.conv_mlp = f32(B * NUM_VISITS * 2 * H);
        bk_buf_.ring_k = bf16(B * NUM_SLIDING_VISITS * W * KV_DIM);
        bk_buf_.ring_v = bf16(B * NUM_SLIDING_VISITS * W * KV_DIM);
        bk_buf_.ring_pos = static_cast<std::int64_t*>(alloc(B * NUM_SLIDING_VISITS * W * sizeof(std::int64_t)));

        hist_kv_visit_stride_ = M * KV_DIM;
        hist_h_visit_stride_ = M * H;
        hist_k_ = f32(std::size_t(NUM_VISITS) * hist_kv_visit_stride_);
        hist_v_ = f32(std::size_t(NUM_VISITS) * hist_kv_visit_stride_);
        hist_attn_ = f32(std::size_t(NUM_VISITS) * hist_h_visit_stride_);
        hist_mlp_ = f32(std::size_t(NUM_VISITS) * hist_h_visit_stride_);
      }
    }

    segments_[0] = upload_ints(proj_layout(false, true));
    segments_[1] = upload_ints(proj_layout(false, false));
    full_segments_ = upload_ints(proj_layout(true, false));
  }

  ~BatchDecoder() {
    for (auto& [b, exec] : graphs_)
      if (exec) cudaGraphExecDestroy(exec);
    for (auto& [k, exec] : verify_graphs_)
      if (exec) cudaGraphExecDestroy(exec);
  }

  void capture_buckets(cudaStream_t stream) {
    // Capture power-of-2 + intermediate buckets (1,2,3,4,6,8,12,16,24,32,48,64) up to max_batch_
    // to eliminate non-power-of-two padding cliffs at c=12, c=24, c=48.
    const std::vector<int> buckets = build_batch_buckets(max_batch_);

    // Warmup & capture with all slot_ids = -1 so ZERO state is modified.
    std::vector<std::int64_t> ztok(std::size_t(embed_rows_), 0);
    std::vector<std::int32_t> nslot(std::size_t(max_batch_), -1);
    CUDA_CHECK(cudaMemcpyAsync(tokens_dev_, ztok.data(), ztok.size() * sizeof(std::int64_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(slot_ids_dev_, nslot.data(), nslot.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int B : buckets) {
      for (int w = 0; w < 2; ++w) decode_eager(B, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));

      cudaGraph_t graph = nullptr;
      CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      try {
        decode_eager(B, stream);
      } catch (...) {
        cudaStreamEndCapture(stream, &graph);
        if (graph) cudaGraphDestroy(graph);
        throw;
      }
      CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
      cudaGraphExec_t exec = nullptr;
      const cudaError_t err = cudaGraphInstantiate(&exec, graph, 0);
      cudaGraphDestroy(graph);
      CUDA_CHECK(err);
      CUDA_CHECK(cudaGraphUpload(exec, stream));
      graphs_[B] = exec;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  // Runs one plain 1-token batched decode step for `inputs` (1..max_batch_). Returns logits [B_active, UNPADDED_VOCAB].
  const float* run_step(std::span<const BatchSlotStep> inputs, cudaStream_t stream) {
    const int B_active = int(inputs.size());
    if (B_active < 1 || B_active > max_batch_) throw std::invalid_argument("BatchDecoder::run_step: bad batch size");

    auto it = graphs_.lower_bound(B_active);
    const int B_cap = (it != graphs_.end()) ? it->first : B_active;

    auto* ht = static_cast<std::int64_t*>(tokens_host_.data());
    auto* hs = static_cast<std::int32_t*>(slots_host_.data());
    for (int i = 0; i < B_active; ++i) {
      ht[i] = inputs[i].token;
      hs[i] = inputs[i].slot;
    }
#if defined(INGINE_BACKEND_HIP) && INGINE_BACKEND_HIP
    const int tok_copy = (B_cap < 8) ? 8 : B_cap;
#else
    const int tok_copy = ((spec_enabled_ || B_cap > 1) && B_cap < 8) ? 8 : B_cap;
#endif
    for (int i = B_active; i < B_cap; ++i) {
      ht[i] = 0;
      hs[i] = -1;
    }
    for (int i = B_cap; i < tok_copy; ++i) ht[i] = 0;
    CUDA_CHECK(cudaMemcpyAsync(tokens_dev_, ht, std::size_t(tok_copy) * sizeof(std::int64_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(slot_ids_dev_, hs, std::size_t(B_cap) * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));

    if (it != graphs_.end()) {
      CUDA_CHECK(cudaGraphLaunch(it->second, stream));
    } else {
      decode_eager(B_active, stream);
    }
    return logits_;
  }

  const float* last_logits() const { return logits_; }

  // Runs one batched speculative verify pass for B_active slots x W trial rows (W in {1, 2, 4, 8}).
  // Captures target taps [B_cap * W, NUM_TAPS, H] and pre-verify backup + conv histories (when W > 1).
  // Does NOT advance slot_pos; caller MUST call rollback_verify() with commit_counts [B_cap].
  VerifyOutput run_verify(int B_active, int W, const std::int64_t* tokens_host_bw, const std::int32_t* slot_ids_host,
                          const std::int32_t* slot_w_limit_host, int& B_cap_out, cudaStream_t stream) {
    if (!spec_enabled_) throw std::logic_error("BatchDecoder::run_verify called with spec disabled");
    if (B_active < 1 || B_active > max_batch_ || W < 1 || W > max_verify_width_)
      throw std::invalid_argument("BatchDecoder::run_verify: bad B or W");

    const int B_cap = bucket_for_batch(B_active, max_batch_);
    B_cap_out = B_cap;

    // Lazily capture CUDA graph for (B_cap, W) using padded slot_ids=-1 (ZERO mutation of live slots).
    // If a process VRAM lease cap is active, require >= 64 MiB remaining headroom before capturing a lazy graph;
    // otherwise fall back safely to eager verify without ever crossing the lease.
    const std::pair<int, int> key{B_cap, W};
    auto it = verify_graphs_.find(key);
    if (it == verify_graphs_.end() && verify_graphs_.size() < 24 && lazy_graph_within_lease()) {
      ensure_verify_graph(B_cap, W, stream);
      it = verify_graphs_.find(key);
    }

    auto* ht = static_cast<std::int64_t*>(tokens_host_.data());
    auto* hs = static_cast<std::int32_t*>(slots_host_.data());
    auto* hw = static_cast<std::int32_t*>(wlim_host_.data());
    for (int b = 0; b < B_active; ++b) {
      hs[b] = slot_ids_host[b];
      hw[b] = slot_w_limit_host[b];
      for (int w = 0; w < W; ++w) ht[b * W + w] = tokens_host_bw[b * W + w];
    }
    const int n_rows = B_cap * W;
    const int tok_copy = (n_rows < 8) ? 8 : n_rows;
    for (int b = B_active; b < B_cap; ++b) {
      hs[b] = -1;
      hw[b] = 1;
      for (int w = 0; w < W; ++w) ht[b * W + w] = 0;
    }
    for (int i = n_rows; i < tok_copy; ++i) ht[i] = 0;
    CUDA_CHECK(cudaMemcpyAsync(tokens_dev_, ht, std::size_t(tok_copy) * sizeof(std::int64_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(slot_ids_dev_, hs, std::size_t(B_cap) * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(slot_w_limit_dev_, hw, std::size_t(B_cap) * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));

    if (it != verify_graphs_.end() && it->second != nullptr) {
      CUDA_CHECK(cudaGraphLaunch(it->second, stream));
    } else {
      decode_verify_eager(B_cap, W, stream);
    }
    return {logits_, taps_};
  }

  void rollback_verify(int B_cap, int W, const std::int32_t* commit_counts_dev, cudaStream_t stream) {
    bk::BatchedVerifyStatePtrs st = state_ptrs();
    bk::BatchedVerifyHistory hist{};
    hist.hist_k = hist_k_;
    hist.hist_v = hist_v_;
    hist.hist_attn = hist_attn_;
    hist.hist_mlp = hist_mlp_;
    hist.kv_visit_stride = hist_kv_visit_stride_;
    hist.h_visit_stride = hist_h_visit_stride_;
    bk::batched_verify_rollback(st, bk_buf_, hist, slot_ids_dev_, slot_w_limit_dev_, commit_counts_dev, B_cap, W, stream);
  }

  const std::int32_t* slot_w_limit_dev() const { return slot_w_limit_dev_; }

 private:
  bool lazy_graph_within_lease() const {
    if (!vram_limit_bytes_.has_value()) return true;
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return false;
    const std::size_t used = free_at_entry_ > free_b ? (free_at_entry_ - free_b) : 0;
    const std::size_t rem = *vram_limit_bytes_ > used ? (*vram_limit_bytes_ - used) : 0;
    return rem >= (std::size_t(64) << 20);
  }

  bk::BatchedVerifyStatePtrs state_ptrs() const {
    bk::BatchedVerifyStatePtrs st{};
    st.conv_k = static_cast<float*>(pool_.conv_k.p);
    st.conv_v = static_cast<float*>(pool_.conv_v.p);
    st.conv_attn = static_cast<float*>(pool_.conv_attn.p);
    st.conv_mlp = static_cast<float*>(pool_.conv_mlp.p);
    st.conv_kv_slot_stride = pool_.conv_kv_slot_stride;
    st.conv_h_slot_stride = pool_.conv_h_slot_stride;
    st.k_ring_slot_ptrs = static_cast<ActT* const*>(pool_.k_ring_slot_ptrs.p);
    st.v_ring_slot_ptrs = static_cast<ActT* const*>(pool_.v_ring_slot_ptrs.p);
    st.ring_pos = static_cast<std::int64_t*>(pool_.ring_pos.p);
    st.ring_slot_stride = pool_.ring_slot_stride;
    st.ring_pos_slot_stride = pool_.ring_pos_slot_stride;
    st.slot_pos = static_cast<std::int64_t*>(pool_.slot_pos.p);
    return st;
  }

  void ensure_verify_graph(int B_cap, int W, cudaStream_t stream) {
    auto* ht = static_cast<std::int64_t*>(tokens_host_.data());
    auto* hs = static_cast<std::int32_t*>(slots_host_.data());
    auto* hw = static_cast<std::int32_t*>(wlim_host_.data());
    const int n_tok = (B_cap * W < 8) ? 8 : (B_cap * W);
    std::memset(ht, 0, std::size_t(n_tok) * sizeof(std::int64_t));
    for (int b = 0; b < B_cap; ++b) {
      hs[b] = -1;
      hw[b] = W;
    }
    CUDA_CHECK(cudaMemcpyAsync(tokens_dev_, ht, std::size_t(n_tok) * sizeof(std::int64_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(slot_ids_dev_, hs, std::size_t(B_cap) * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(slot_w_limit_dev_, hw, std::size_t(B_cap) * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
    decode_verify_eager(B_cap, W, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaGraph_t graph = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    try {
      decode_verify_eager(B_cap, W, stream);
    } catch (...) {
      cudaStreamEndCapture(stream, &graph);
      if (graph) cudaGraphDestroy(graph);
      verify_graphs_[{B_cap, W}] = nullptr;
      return;
    }
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    cudaGraphExec_t exec = nullptr;
    const cudaError_t err = cudaGraphInstantiate(&exec, graph, 0);
    cudaGraphDestroy(graph);
    if (err != cudaSuccess) {
      verify_graphs_[{B_cap, W}] = nullptr;
      return;
    }
    CUDA_CHECK(cudaGraphUpload(exec, stream));
    verify_graphs_[{B_cap, W}] = exec;
  }

  const float* const* block_table(const std::vector<const float*>& blocks) {
    auto it = tables_.find(blocks);
    if (it == tables_.end()) {
      DeviceBuffer b(std::max<std::size_t>(blocks.size(), 1) * sizeof(void*));
      if (!blocks.empty()) b.copy_from_host(blocks.data(), blocks.size() * sizeof(void*));
      it = tables_.emplace(blocks, std::move(b)).first;
    }
    return static_cast<const float* const*>(it->second.p);
  }

  void decode_core_eager(int B, int W, bool verify_mode, cudaStream_t stream) {
    const int M = B * W;
    const Weights& w = w_;
    const Ablation& abl = abl_;
    const std::size_t slab = std::size_t(M) * H;
    const bool use_gemv = (M <= 8);
    const bool save_hist = (verify_mode && W > 1);
    // Non-speculative B=1 continuous batching uses the native single-stream fast path on CUDA
    // (unpadded M=1 GEMV/embed, fused cluster message_gates, and parallel 16-split attention);
    // speculative batching preserves B/W-invariant kernels across B=1..max_batch and W=1..8.
    // On FP16-activation CUDA builds (INGINE_ACT_FP16=1, e.g. sm_70 Volta), keep wproj and wo on the
    // M=1->2 padded gemv_mma_kernel so B=8 vs B=1 parity stays exact while preserving embed, head,
    // b1_fast_gates, router_m1, and 16-split sliding-window attention.
    // On ROCm HIP (e.g. gfx1151 BF16 Wave32), keep B=1 on the exact B/W-invariant kernel path so
    // B=1/B=2/B=8/B=32/B=64 match without SIMT-vs-WMMA or split-reduction divergence.
#if defined(INGINE_BACKEND_HIP) && INGINE_BACKEND_HIP
    const bool fast_m1 = false;
    const bool fast_m1_gemv = false;
    const bool b1_fast_gates = false;
#else
    const bool fast_m1 = (!spec_enabled_ && !verify_mode && M == 1);
    const bool fast_m1_gemv = (!INGINE_ACT_FP16) && fast_m1;
    const bool b1_fast_gates = (!spec_enabled_ && B == 1 && M <= 8);
#endif

    if (save_hist) {
      bk::batched_verify_save(state_ptrs(), bk_buf_, slot_ids_dev_, slot_w_limit_dev_, B, W, stream);
    }

    const float* attn_dirs = f32p(abl.attn_dirs);
    const float* attn_w = f32p(abl.attn_w);
    const float* mlp_dirs = f32p(abl.mlp_dirs);
    const float* mlp_w = f32p(abl.mlp_w);

    auto make_mix = [&](const std::vector<const float*>& blocks, const float* base, const float* write,
                        const float* abl_r, const float* abl_w, float* partial_out, const float* queries, int Q,
                        const float* norm_w, ActT* out_bf16, float* out_f32, ActT* tap_new_bf16 = nullptr,
                        ActT* tap_out_copy = nullptr) {
      dense::MixParams p;
      p.blocks = blocks.empty() ? nullptr : block_table(blocks);
      p.nblocks = int(blocks.size());
      p.base = base;
      p.write = write;
      p.abl_r = write ? abl_r : nullptr;
      p.abl_d = write && abl.detect ? abl_r + std::size_t(NUM_VISITS) * H : nullptr;
      p.abl_w = write ? abl_w : nullptr;
      p.partial_out = partial_out;
      p.queries = queries;
      p.Q = Q;
      p.norm_w = norm_w;
      p.out_bf16 = out_bf16;
      p.out_f32 = out_f32;
      if (tap_new_bf16) {
        p.new_bf16 = tap_new_bf16;
        p.new_bf16_stride = std::int64_t(NUM_TAPS) * H;
      }
      if (tap_out_copy) {
        p.out_copy = tap_out_copy;
        p.out_copy_stride = std::int64_t(NUM_TAPS) * H;
      }
      p.M = M;
      return p;
    };

    auto run_mix = [&](const std::vector<const float*>& blocks, const float* base, const float* write,
                       const float* abl_r, const float* abl_w, float* partial_out, const float* queries, int Q,
                       const float* norm_w, ActT* out_bf16, float* out_f32, ActT* tap_new_bf16 = nullptr,
                       ActT* tap_out_copy = nullptr) {
      dense::mix(make_mix(blocks, base, write, abl_r, abl_w, partial_out, queries, Q, norm_w, out_bf16, out_f32,
                          tap_new_bf16, tap_out_copy),
                 false, stream);
    };

    auto next_gemv_chunk = [](int rem) -> int {
      if (rem <= 8) return rem;
      if (rem == 9) return 5;  // keep every chunk in {2..8} so M >= 2 stays on gemv_mma_kernel
      return 8;
    };

    // Keep embed RMSNorm on fixed BW=64 (M >= 8) for batched/verify rows (including max_batch < 8);
    // plain CUDA M=1 avoids 8-row padding.
    const int M_embed = (!fast_m1 && M < 8) ? 8 : M;
    if (w.embed_q8()) {
      dense::embed_q8(tokens_dev_, M_embed, w.embed.data, f32p(w.embed_norm), B0_, false, stream);
    } else if (w.embed_q4()) {
      auto desc = ops::make_inkling_embed_q4_desc(M_embed, VOCAB, /*allow_pdl=*/false);
      desc.token_bounds = ops::TokenBoundsMode::PreValidated;
      const ops::EmbedQ4RmsNormArgs args{tokens_dev_, w.embed.data, f32p(w.embed_norm), B0_};
      ops::run_embed_q4_rmsnorm(desc, args, stream, /*allow_fallback=*/false, /*force_fallback=*/false);
    } else {
      dense::embed(tokens_dev_, M_embed, bf16p(w.embed), f32p(w.embed_norm), B0_, false, stream);
    }

    int prev_v = -1;
    int tap = 0;
    if (verify_mode && pool_.thermal_heat.p && pool_.thermal_max_pages > 0) {
      kernels::draft::batch_thermal_decay_f32(static_cast<float*>(pool_.thermal_heat.p), pool_.thermal_max_pages,
                                              slot_ids_dev_, static_cast<const std::int64_t*>(pool_.slot_pos.p), B,
                                              0.85f, stream);
    }
    for (int v = 0; v < NUM_VISITS; ++v) {
      const int l = VISITS[v].layer, p = VISITS[v].pass;
      const Layer& layer = w.layers[l];
      const bool msgs = is_loop_layer(l) && p > 0;
      const bool boundary = (l % BLOCK == 0);
      const std::vector<const float*> blocks = blocks_of(l, p, B0_, B1_, B2_, E_);

      float* hid;
      const float* base;
      const float* write;
      if (v == 0) {
        hid = B0_, base = B0_, write = nullptr;
      } else if (l == LOOP_START && p > 0) {
        hid = B1_, base = B1_, write = nullptr;
      } else {
        hid = l == 6 ? B1_ : l == 12 ? B2_[p] : l == 18 ? E_[2] : hid_;
        base = part_, write = y2_;
      }

      const int pv = prev_v >= 0 ? prev_v : 0;
      const float* r_prev = mlp_dirs + std::size_t(pv) * H;
      const float* w_prev = mlp_w + 4 * std::size_t(pv);
      dense::MixParams msg_mix;
      if (msgs) {
        const int i = l - LOOP_START;
        const float* src_base = i == 0 ? part_ : E_[p - 1];
        const float* src_write = i == 0 ? y2_ : nullptr;
        msg_mix = make_mix({B2_[p - 1]}, src_base, src_write, r_prev, w_prev, i == 0 ? E_[p - 1] : nullptr,
                           f32p(w.message_queries) + std::size_t(i) * 4 * H, 4, nullptr, nullptr, msgs_);
        if (i == 0) write = nullptr;
      }

      // ---- Attention read + message gates + optional target tap capture (visits 5, 23, 41)
      ActT* tap_dst = nullptr;
      if (verify_mode && taps_ && tap < 3 && v == TAP_VISITS[tap]) {
        tap_dst = taps_ + std::size_t(tap) * H;
        ++tap;
      }
      const float* queries = layer.attn_query.data ? f32p(layer.attn_query) : nullptr;
      const int nq = layer.attn_query.data ? layer.attn_query.ne[1] : 1;
      float* partial_out = hid != base ? hid : nullptr;
      if (msgs) {
        dense::MixParams ap = make_mix(blocks, base, write, r_prev, w_prev, partial_out, queries, nq, nullptr, nullptr,
                                       mixf_, tap_dst);
        dense::mix_pair(ap, msg_mix, false, stream);
        if (b1_fast_gates) {
          dense::message_gates(mixf_, !layer.full, msgs_, 3, M, bf16p(layer.qkv_gate_down),
                               layer.qkv_gate_forget16.data, layer.qkv_gate_gain16.data, false, f32p(layer.attn_norm3),
                               xin_, nullptr, false, stream, gates_ws_.p, gates_ws_.bytes);
        } else {
          bk::batched_message_gates(mixf_, !layer.full, msgs_, 3, M, bf16p(layer.qkv_gate_down),
                                    bf16p(layer.qkv_gate_forget16), bf16p(layer.qkv_gate_gain16),
                                    f32p(layer.attn_norm3), gin_, g16_, gate_ss_, xin_, stream);
        }
      } else {
        run_mix(blocks, base, write, r_prev, w_prev, partial_out, l > 0 ? queries : nullptr, l > 0 ? nq : 1,
                f32p(layer.attn_norm_mix), xin_, nullptr, tap_dst);
      }

      // ---- Attention projections over M = B * W rows
      // Plain M=1 decode calls the native M=1 GEMV kernel directly on BF16 builds (avoiding M=1->2
      // padding memcpy/memset overhead); FP16-activation, multi-row, and verify paths stay on
      // chunked gemv_mma_kernel (chunks in {2..8}) for M-invariance.
      const int R = proj_rows(layer.full);
      const bool single = !layer.full && !msgs;
      const DeviceBuffer& seg = layer.full ? full_segments_ : segments_[single ? 0 : 1];
      if (!fast_m1_gemv && M == 1 && max_rows_ >= 2) {
        const ActT* xptr = xin_;
        if (!single) {
          for (int g = 0; g < 3; ++g) {
            CUDA_CHECK(cudaMemcpyAsync(xin_chunk_ + std::size_t(g) * 2 * H, xin_ + std::size_t(g) * slab,
                                       std::size_t(H) * sizeof(ActT), cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemsetAsync(xin_chunk_ + std::size_t(g) * 2 * H + H, 0,
                                       std::size_t(H) * sizeof(ActT), stream));
          }
          xptr = xin_chunk_;
        } else {
          CUDA_CHECK(cudaMemsetAsync(xin_ + H, 0, std::size_t(H) * sizeof(ActT), stream));
        }
        dense::proj(xptr, 2, matrix(layer.wproj), static_cast<const int*>(seg.p), num_segs(layer.full), proj_fp32_,
                    false, stream);
      } else if (M <= 8) {
        dense::proj(xin_, M, matrix(layer.wproj), static_cast<const int*>(seg.p), num_segs(layer.full), proj_fp32_,
                    false, stream);
      } else {
        for (int m0 = 0; m0 < M;) {
          const int cm = next_gemv_chunk(M - m0);
          const ActT* xptr = xin_ + std::size_t(m0) * H;
          if (!single) {
            for (int g = 0; g < 3; ++g) {
              CUDA_CHECK(cudaMemcpyAsync(xin_chunk_ + std::size_t(g) * cm * H,
                                         xin_ + std::size_t(g) * slab + std::size_t(m0) * H,
                                         std::size_t(cm) * H * sizeof(ActT), cudaMemcpyDeviceToDevice, stream));
            }
            xptr = xin_chunk_;
          }
          dense::proj(xptr, cm, matrix(layer.wproj), static_cast<const int*>(seg.p), num_segs(layer.full),
                      proj_fp32_ + std::size_t(m0) * R, false, stream);
          m0 += cm;
        }
      }

      // ---- Batched per-slot attention (1-tok fast path when !verify_mode or W==1 vs multi-token verify path)
      const bool use_verify_kernels = (verify_mode && W > 1);
      if (!use_verify_kernels) {
        bk::BatchedAttnArgs a;
        a.proj = static_cast<const void*>(proj_fp32_);
        a.proj_fp32 = true;
        a.B = B;
        a.slot_ids = slot_ids_dev_;
        a.slot_pos = static_cast<const std::int64_t*>(pool_.slot_pos.p);
        a.q_scale = f32p(layer.q_scale);
        a.r_scale = f32p(layer.r_scale);
        a.rel_proj = f32p(layer.rel_proj);
        a.conv_k_visit = static_cast<float*>(pool_.conv_k.p) + std::size_t(v) * (CONV_K - 1) * KV_DIM;
        a.conv_v_visit = static_cast<float*>(pool_.conv_v.p) + std::size_t(v) * (CONV_K - 1) * KV_DIM;
        a.conv_slot_stride = pool_.conv_kv_slot_stride;
        a.workspace = attn_ws_.p;
        a.workspace_size = attn_ws_.bytes;
        a.out = attn_out_;
        if (layer.full) {
          a.k_conv = f32p(layer.k_static);
          a.v_conv = f32p(layer.v_static);
          a.k_full_pool = pool_.k_full_pool.p;
          a.v_full_pool = pool_.v_full_pool.p;
          a.page_table = static_cast<const std::int32_t*>(pool_.page_table.p);
          a.max_pages_per_slot = pool_.max_pages_per_slot;
          a.full_visit_idx = FULL_INDEX[v];
          a.max_ctx = pool_.max_ctx;
          a.cache_fp8 = pool_.kv_fp8;
          a.window = 0;
          a.log_scaling = true;
        } else {
          const int ri = RING_INDEX[v];
          a.k_conv = f32p(layer.k_conv);
          a.v_conv = f32p(layer.v_conv);
          a.k_ring_slot_ptrs = static_cast<ActT* const*>(pool_.k_ring_slot_ptrs.p);
          a.v_ring_slot_ptrs = static_cast<ActT* const*>(pool_.v_ring_slot_ptrs.p);
          a.ring_visit_offset = std::size_t(ri) * WINDOW * KV_DIM;
          a.ring_pos_visit = static_cast<std::int64_t*>(pool_.ring_pos.p) + std::size_t(ri) * WINDOW;
          a.ring_slot_stride = pool_.ring_slot_stride;
          a.ring_pos_slot_stride = pool_.ring_pos_slot_stride;
          a.cache_fp8 = false;
          a.window = WINDOW;
          a.log_scaling = false;
        }
#if defined(INGINE_BACKEND_HIP) && INGINE_BACKEND_HIP
        a.bw_invariant_single_split = true;
#else
        a.bw_invariant_single_split = (spec_enabled_ || B > 1);
#endif
        bk::batched_attn_decode(a, stream);
      } else {
        bk::BatchedVerifyAttnArgs va;
        va.proj = static_cast<const void*>(proj_fp32_);
        va.proj_fp32 = true;
        va.B = B;
        va.W = W;
        va.slot_ids = slot_ids_dev_;
        va.slot_w_limit = slot_w_limit_dev_;
        va.slot_pos = static_cast<const std::int64_t*>(pool_.slot_pos.p);
        va.q_scale = f32p(layer.q_scale);
        va.r_scale = f32p(layer.r_scale);
        va.rel_proj = f32p(layer.rel_proj);
        va.conv_k_visit = static_cast<float*>(pool_.conv_k.p) + std::size_t(v) * (CONV_K - 1) * KV_DIM;
        va.conv_v_visit = static_cast<float*>(pool_.conv_v.p) + std::size_t(v) * (CONV_K - 1) * KV_DIM;
        va.conv_slot_stride = pool_.conv_kv_slot_stride;
        va.hist_k_visit = save_hist ? (hist_k_ + std::size_t(v) * hist_kv_visit_stride_) : nullptr;
        va.hist_v_visit = save_hist ? (hist_v_ + std::size_t(v) * hist_kv_visit_stride_) : nullptr;
        va.workspace = attn_ws_.p;
        va.workspace_size = attn_ws_.bytes;
        va.out = attn_out_;
        if (layer.full) {
          va.k_conv = f32p(layer.k_static);
          va.v_conv = f32p(layer.v_static);
          va.k_full_pool = pool_.k_full_pool.p;
          va.v_full_pool = pool_.v_full_pool.p;
          va.page_table = static_cast<const std::int32_t*>(pool_.page_table.p);
          va.max_pages_per_slot = pool_.max_pages_per_slot;
          va.full_visit_idx = FULL_INDEX[v];
          va.max_ctx = pool_.max_ctx;
          va.cache_fp8 = pool_.kv_fp8;
          va.window = 0;
          va.log_scaling = true;
          va.thermal_heat = static_cast<float*>(pool_.thermal_heat.p);
          va.thermal_max_pages = pool_.thermal_max_pages;
        } else {
          const int ri = RING_INDEX[v];
          va.k_conv = f32p(layer.k_conv);
          va.v_conv = f32p(layer.v_conv);
          va.k_ring_slot_ptrs = static_cast<ActT* const*>(pool_.k_ring_slot_ptrs.p);
          va.v_ring_slot_ptrs = static_cast<ActT* const*>(pool_.v_ring_slot_ptrs.p);
          va.ring_visit_offset = std::size_t(ri) * WINDOW * KV_DIM;
          va.ring_pos_visit = static_cast<std::int64_t*>(pool_.ring_pos.p) + std::size_t(ri) * WINDOW;
          va.ring_slot_stride = pool_.ring_slot_stride;
          va.ring_pos_slot_stride = pool_.ring_pos_slot_stride;
          va.cache_fp8 = false;
          va.window = WINDOW;
          va.log_scaling = false;
        }
        bk::batched_attn_verify(va, stream);
      }

      // ---- Output projection + per-slot post-attention 4-tap conv
      float* conv_attn_v = static_cast<float*>(pool_.conv_attn.p) + std::size_t(v) * (CONV_K - 1) * H;
      float* hist_attn_v = save_hist ? (hist_attn_ + std::size_t(v) * hist_h_visit_stride_) : nullptr;
      if (!fast_m1_gemv && M == 1 && max_rows_ >= 2) {
        CUDA_CHECK(cudaMemsetAsync(attn_out_ + HEADS * HEAD_DIM, 0, std::size_t(HEADS * HEAD_DIM) * sizeof(ActT), stream));
        dense::gemv(attn_out_, 2, HEADS * HEAD_DIM, matrix(layer.wo), wo_fp32_, false, stream);
      } else {
        for (int m0 = 0; m0 < M;) {
          const int cm = next_gemv_chunk(M - m0);
          dense::gemv(attn_out_ + std::size_t(m0) * HEADS * HEAD_DIM, cm, HEADS * HEAD_DIM, matrix(layer.wo),
                      wo_fp32_ + std::size_t(m0) * H, false, stream);
          m0 += cm;
        }
      }
      if (!use_verify_kernels) {
        bk::batched_static_conv_step(wo_fp32_, true, H, B, H, slot_ids_dev_, f32p(layer.attn_conv), conv_attn_v,
                                     pool_.conv_h_slot_stride, y_, stream);
      } else {
        bk::batched_static_conv_verify(wo_fp32_, true, H, B, W, H, slot_ids_dev_, slot_w_limit_dev_,
                                       f32p(layer.attn_conv), conv_attn_v, pool_.conv_h_slot_stride, y_, hist_attn_v,
                                       stream);
      }

      // ---- MLP read + message gate
      std::vector<const float*> mlp_blocks = blocks;
      if (boundary) mlp_blocks.push_back(hid);
      const float* mbase = boundary ? nullptr : hid;
      if (msgs) {
        run_mix(mlp_blocks, mbase, y_, attn_dirs + std::size_t(v) * H, attn_w + 4 * std::size_t(v), part_,
                f32p(layer.mlp_query), 1, nullptr, nullptr, mixm_);
        if (b1_fast_gates) {
          dense::message_gates(mixm_, false, msgs_ + 3 * slab, 1, M, bf16p(layer.mlp1_gate_down),
                               layer.mlp1_gate_forget16.data, layer.mlp1_gate_gain16.data, false,
                               f32p(layer.mlp_norm1), xm_, nullptr, false, stream, gates_ws_.p, gates_ws_.bytes);
        } else {
          bk::batched_message_gates(mixm_, false, msgs_ + 3 * slab, 1, M, bf16p(layer.mlp1_gate_down),
                                    bf16p(layer.mlp1_gate_forget16), bf16p(layer.mlp1_gate_gain16),
                                    f32p(layer.mlp_norm1), gin_, g16_, gate_ss_, xm_, stream);
        }
      } else {
        run_mix(mlp_blocks, mbase, y_, attn_dirs + std::size_t(v) * H, attn_w + 4 * std::size_t(v), part_,
                f32p(layer.mlp_query), 1, f32p(layer.mlp_norm1), xm_, nullptr);
      }

      // ---- Router + grouped tensor-core MoE + per-slot post-MLP 4-tap conv
      bk::batched_router_logits(xm_, bf16p(layer.router_bf16), M, router_logits_, stream);
      CUDA_CHECK(cudaMemsetAsync(counts_, 0, EXPERTS * sizeof(int), stream));
      pk::moe_topk(router_logits_, f32p(layer.router_bias), M, idx_, wts_, counts_, stream);
      const Experts& ex = layer.experts;
      const bool exl13 = is_exl3(ex.w13_fmt), exl2 = is_exl3(ex.w2_fmt);
      const int moe_tr = (exl13 || exl2) ? 32 : pk::moe_tile_rows(M);
      const pk::MoeWork work{counts_, tiles_n_, tiles_, pair_token_, pair_dst_};
      pk::moe_route(idx_, M, work, stream, moe_tr);
      pk::MoeExperts me;
      me.fmt = static_cast<int>(ex.w13_fmt);
      me.w13 = ex.w13.data;
      me.w13_scale = exl13 ? ex.w13_rin.data : ex.w13_scale.data;
      me.w13_factor = exl13 ? nullptr : f32p(ex.w13_factor);
      me.w2 = ex.w2.data;
      me.w2_scale = exl2 ? ex.w2_rin.data : ex.w2_scale.data;
      me.w2_factor = exl2 ? nullptr : f32p(ex.w2_factor);
      me.w2_fmt = static_cast<int>(ex.w2_fmt);
      me.w13_rout = ex.w13_rout.data;
      me.w2_rout = ex.w2_rout.data;
      me.exl3_scratch = down_;
      me.tile_rows = moe_tr;
      pk::moe_gate_up(me, xm_, M, work, act_, stream);
      pk::moe_down(me, act_, M, work, down_, stream);
      pk::moe_combine(down_, wts_, M, moe_sum_, stream);
      float* conv_mlp_v = static_cast<float*>(pool_.conv_mlp.p) + std::size_t(v) * (CONV_K - 1) * H;
      float* hist_mlp_v = save_hist ? (hist_mlp_ + std::size_t(v) * hist_h_visit_stride_) : nullptr;
      if (!use_verify_kernels) {
        bk::batched_static_conv_step(moe_sum_, false, H, B, H, slot_ids_dev_, f32p(layer.mlp_conv), conv_mlp_v,
                                     pool_.conv_h_slot_stride, y2_, stream);
      } else {
        bk::batched_static_conv_verify(moe_sum_, false, H, B, W, H, slot_ids_dev_, slot_w_limit_dev_,
                                       f32p(layer.mlp_conv), conv_mlp_v, pool_.conv_h_slot_stride, y2_, hist_mlp_v,
                                       stream);
      }
      prev_v = v;
    }

    // ---- Final read (capturing tap 3 = xf_ in verify mode) + LM head
    ActT* final_tap = (verify_mode && taps_) ? (taps_ + std::size_t(NUM_TAPS - 1) * H) : nullptr;
    run_mix({B0_, B1_, B2_[2], E_[2]}, part_, y2_, mlp_dirs + std::size_t(prev_v) * H,
            mlp_w + 4 * std::size_t(prev_v), nullptr, f32p(w.final_query), 1, f32p(w.final_norm), xf_, nullptr,
            nullptr, final_tap);
    const bool head_gemv = use_gemv || (w.unembed.fp8() && M <= 32) || w.unembed.blocked();
    if (head_gemv) {
      if (!fast_m1 && M == 1 && max_rows_ >= 2) {
        CUDA_CHECK(cudaMemsetAsync(xf_ + H, 0, std::size_t(H) * sizeof(ActT), stream));
        dense::head(xf_, 2, matrix(w.unembed), logits_, false, stream);
      } else {
        for (int m0 = 0; m0 < M;) {
          const int cm = next_gemv_chunk(M - m0);
          dense::head(xf_ + std::size_t(m0) * H, cm, matrix(w.unembed), logits_ + std::size_t(m0) * UNPADDED_VOCAB,
                      false, stream);
          m0 += cm;
        }
      }
    } else {
      const float* hscale = w.unembed.fp8() ? f32p(w.unembed.scale) : nullptr;
      for (int v0 = 0; v0 < UNPADDED_VOCAB; v0 += kHeadChunk) {
        const int cv = std::min(kHeadChunk, UNPADDED_VOCAB - v0);
        const ActT* wchunk;
        if (w.unembed.fp8()) {
          const auto* q = static_cast<const std::uint8_t*>(w.unembed.w.data) + std::size_t(v0) * H;
          bk::dequant_e4m3_unscaled(q, cv, H, wscratch_, stream);
          wchunk = wscratch_;
        } else {
          wchunk = bf16p(w.unembed.w) + std::size_t(v0) * H;
        }
        gemm_->run(xf_, H, wchunk, H, head_fp32_, cv, true, M, cv, H, stream);
        bk::batched_head_scale_softcap(head_fp32_, hscale, M, cv, v0, UNPADDED_VOCAB, logits_, stream);
      }
    }

    // Plain 1-token path advances slot_pos directly; verify path advances ONCE per slot inside rollback_verify!
    if (!verify_mode) {
      bk::batched_advance_pos(slot_ids_dev_, B, static_cast<std::int64_t*>(pool_.slot_pos.p), stream);
    }
  }

  void decode_eager(int B, cudaStream_t stream) { decode_core_eager(B, 1, false, stream); }
  void decode_verify_eager(int B, int W, cudaStream_t stream) { decode_core_eager(B, W, true, stream); }

  const Weights& w_;
  const Ablation& abl_;
  BatchStatePool& pool_;
  int max_batch_;
  int max_verify_width_;
  int max_rows_;
  int embed_rows_;
  bool spec_enabled_;
  std::optional<std::size_t> vram_limit_bytes_;
  std::size_t free_at_entry_ = 0;
  std::unique_ptr<pk::Gemm> gemm_;

  std::vector<DeviceBuffer> storage_;
  std::map<std::vector<const float*>, DeviceBuffer> tables_;
  std::array<DeviceBuffer, 2> segments_;
  DeviceBuffer full_segments_;
  DeviceBuffer attn_ws_;
  DeviceBuffer gates_ws_;
  std::map<int, cudaGraphExec_t> graphs_;
  std::map<std::pair<int, int>, cudaGraphExec_t> verify_graphs_;
  PinnedHostBuffer tokens_host_, slots_host_, wlim_host_;

  std::int64_t* tokens_dev_ = nullptr;
  std::int32_t* slot_ids_dev_ = nullptr;
  std::int32_t* slot_w_limit_dev_ = nullptr;
  float *B0_ = nullptr, *B1_ = nullptr, *B2_[PASSES] = {}, *E_[PASSES] = {};
  float *hid_ = nullptr, *part_ = nullptr, *y_ = nullptr, *y2_ = nullptr;
  ActT *xin_ = nullptr, *xin_chunk_ = nullptr, *xm_ = nullptr, *xf_ = nullptr;
  float *mixf_ = nullptr, *msgs_ = nullptr, *mixm_ = nullptr;
  float* proj_fp32_ = nullptr;
  ActT* attn_out_ = nullptr;
  float* wo_fp32_ = nullptr;
  ActT *gin_ = nullptr, *g16_ = nullptr;
  float* gate_ss_ = nullptr;
  float* router_logits_ = nullptr;
  int *idx_ = nullptr, *counts_ = nullptr, *tiles_n_ = nullptr, *pair_token_ = nullptr, *pair_dst_ = nullptr;
  int4* tiles_ = nullptr;
  float* wts_ = nullptr;
  ActT *act_ = nullptr, *down_ = nullptr, *moe_sum_ = nullptr;
  float* logits_ = nullptr;
  float* head_fp32_ = nullptr;
  ActT* wscratch_ = nullptr;
  ActT* taps_ = nullptr;
  bk::BatchedVerifyBackup bk_buf_{};
  float *hist_k_ = nullptr, *hist_v_ = nullptr, *hist_attn_ = nullptr, *hist_mlp_ = nullptr;
  std::size_t hist_kv_visit_stride_ = 0, hist_h_visit_stride_ = 0;
};

// ----------------------------------------------------------------------------- BatchGenerator (implements Generator)

struct PrefixCheckpointGpu {
  int ring_rows = 0;  // min(prefix_len, WINDOW) valid rows saved per sliding visit
  DeviceBuffer k_ring, v_ring, ring_pos;
  DeviceBuffer conv_k, conv_v, conv_attn, conv_mlp;
  DeviceBuffer tail_k, tail_v;  // [NUM_FULL_VISITS, tail_tokens, KV_DIM] when tail_tokens > 0
  DeviceBuffer logits;          // [UNPADDED_VOCAB] fp32
  int thermal_pages = 0;        // ceil(prefix_len / THERMAL_PAGE) when thermal drafting is active
  DeviceBuffer thermal_heat;    // [thermal_pages] fp32
  bool has_draft = false;
  DraftCheckpointGpu draft;     // populated when RuntimeOptions::spec is enabled
};

class BatchGenerator final : public Generator {
 public:
  explicit BatchGenerator(const RuntimeOptions& options)
      : options_(options), sampled_host_(std::size_t(std::max(1, options.max_batch)) * sizeof(std::int32_t)) {
    if (options.max_batch < 1) throw std::invalid_argument("max_batch must be >= 1");
    if (options.max_ctx < 16) throw std::invalid_argument("max_ctx must be >= 16");
    if (options.kv_cache_mode != KvCacheMode::PerPass)
      throw std::invalid_argument("--kv-cache-mode last_full requires --max-batch 1 (B=1 qualification control)");
    if (options.loop_passes != PASSES)
      throw std::invalid_argument("--loop-passes != 3 currently requires --max-batch 1");
    if (options.kv_q4 || options.kv_paged || options.kv_vram_mb > 0)
      throw std::invalid_argument("continuous batching (--max-batch > 1) supports BF16 or --kv-fp8 KV cache (not --kv-q4/--kv-paged)");
    if (options.offload_vram_mb > 0 || options.enable_paged_experts)
      throw std::invalid_argument("continuous batching (--max-batch > 1) requires resident weights (not --offload-vram-mb/--atlas-6g/--enable-paged-experts)");
    if (options.vram_limit_mb > 0 && is_gguf_model(options.model_dir))
      throw std::invalid_argument(
          "BatchGenerator: --vram-limit-mb is not supported for GGUF models (leave --vram-limit-mb 0)");
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    std::size_t total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_at_entry_, &total_b));
    if (options.vram_limit_mb > 0) {
      // Preflight weights peak BEFORE allocating a single byte on GPU (header-only safetensors scan).
      SafetensorsModel hdr(options.model_dir);
      std::size_t non_vision_bytes = 0;
      for (const auto& f : hdr.files()) {
        for (const auto& t : f->tensors()) {
          const bool is_vis =
              (t.name.rfind("vision", 0) == 0 || t.name.rfind("visual", 0) == 0 || t.name.rfind("model.visual", 0) == 0);
          if (!is_vis || options.vision) non_vision_bytes += std::size_t(t.bytes);
        }
      }
      const std::size_t cap = std::size_t(options.vram_limit_mb) << 20;
      const std::size_t est_weights_peak = estimate_weights_peak_bytes(non_vision_bytes, options.dense_fp8,
                                                                       UNPADDED_VOCAB, HIDDEN);
      const VramLeaseCheck chk = check_vram_lease_fit(std::min(free_at_entry_, cap), est_weights_peak);
      if (!chk.ok) {
        throw std::runtime_error("BatchGenerator: VRAM lease cap exceeded before load_weights (peak_need=" +
                                 std::to_string(chk.planned_bytes >> 20) + " MiB, budget=" +
                                 std::to_string(chk.remaining_bytes >> 20) + " MiB)");
      }
    }
    weights_ = load_weights(options.model_dir, options.dense_fp8, stream_);
    ablation_ = load_ablation(options.ablation);
    init();
  }

  BatchGenerator(const RuntimeOptions& options, Weights weights, Ablation ablation)
      : options_(options),
        weights_(std::move(weights)),
        ablation_(std::move(ablation)),
        sampled_host_(std::size_t(std::max(1, options.max_batch)) * sizeof(std::int32_t)) {
    if (options.max_batch < 1) throw std::invalid_argument("max_batch must be >= 1");
    if (options.max_ctx < 16) throw std::invalid_argument("max_ctx must be >= 16");
    if (options.kv_cache_mode != KvCacheMode::PerPass)
      throw std::invalid_argument("--kv-cache-mode last_full requires --max-batch 1 (B=1 qualification control)");
    if (options.loop_passes != PASSES)
      throw std::invalid_argument("--loop-passes != 3 currently requires --max-batch 1");
    if (options.kv_q4 || options.kv_paged || options.kv_vram_mb > 0)
      throw std::invalid_argument("continuous batching (--max-batch > 1) supports BF16 or --kv-fp8 KV cache (not --kv-q4/--kv-paged)");
    if (options.offload_vram_mb > 0 || options.enable_paged_experts)
      throw std::invalid_argument("continuous batching (--max-batch > 1) requires resident weights (not --offload-vram-mb/--atlas-6g/--enable-paged-experts)");
    if (options.vram_limit_mb > 0) {
      bool is_gguf = is_gguf_model(options.model_dir);
      for (const Layer& layer : weights_.layers) {
        if (static_cast<int>(layer.experts.w13_fmt) > 5 || static_cast<int>(layer.experts.w2_fmt) > 5) {
          is_gguf = true;
          break;
        }
      }
      if (is_gguf)
        throw std::invalid_argument(
            "BatchGenerator: --vram-limit-mb is not supported for GGUF models (leave --vram-limit-mb 0)");
    }
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    std::size_t total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_at_entry_, &total_b));
    init();
  }

  ~BatchGenerator() override {
    if (stream_) cudaStreamSynchronize(stream_);
    prefix_cache_.clear(pool_.pages);
    decoder_.reset();
    drafter_.reset();
    prefiller_.reset();
    vision_.reset();
    if (restore_ev_stop_) cudaEventDestroy(restore_ev_stop_);
    if (restore_ev_start_) cudaEventDestroy(restore_ev_start_);
    if (stream_) cudaStreamDestroy(stream_);
  }

  std::string model_id() const override {
    return options_.ablation.empty() ? "inkling-2-mini" : "inkling-2-mini-abliterated";
  }

  int max_model_len() const override { return options_.max_ctx; }
  bool supports_images() const override { return vision_ != nullptr; }
  bool supports_kv_rollback() const override { return false; }
  bool supports_ngram_draft() const override { return drafter_ != nullptr; }
  bool handles_loop_guard_internally() const override { return false; }
  int max_batch_size() const override { return options_.max_batch; }
  NgramDraftPolicy ngram_draft_policy() const override { return options_.ngram_draft.policy; }
  bool supports_batched_spec() const override { return drafter_ != nullptr; }
  MtpCutoffStats mtp_cutoff_stats() const override {
    return MtpCutoffStats{drafter_ != nullptr, options_.mtp_max_concurrency,
                          mtp_spec_steps_.load(std::memory_order_relaxed),
                          mtp_cutoff_bypass_steps_.load(std::memory_order_relaxed)};
  }
  std::string backend_name() const override { return backend_name_; }
  std::string device_arch() const override { return device_arch_; }
  std::optional<std::string> content_sha256() const override { return content_sha256_; }
  PrefixCacheStats cache_stats() const override {
    std::lock_guard<std::mutex> lock(mutex_);
    return prefix_cache_.stats();
  }

  bool can_admit_slot(int prompt_tokens, int max_new_tokens) const override {
    std::lock_guard<std::mutex> lock(mutex_);
    if (pool_.free_slot_count() <= 0) return false;
    if (!prefix_cache_.can_obtain_ring_block_excluding(pool_.pages, 0)) return false;
    const int eff_max = std::max(0, std::min(max_new_tokens, options_.max_ctx - prompt_tokens));
    const int worst_tokens = std::min(options_.max_ctx, prompt_tokens + std::max(1, eff_max - 1));
    const int lifetime_pages = (worst_tokens + bk::kPageSize - 1) / bk::kPageSize;
    const int reserved = active_reserved_growth_pages();
    const int ring_cost = pool_.pages.ring_block_cost_in_kv_pages();
    return pool_.pages.available_for_admission() >= lifetime_pages + reserved + ring_cost;
  }

  bool can_admit_slot(const Prompt& full_prompt, int max_new_tokens, const Sampling& sampling) const override {
    std::lock_guard<std::mutex> lock(mutex_);
    if (pool_.free_slot_count() <= 0) return false;
    const int n = int(full_prompt.ids.size());
    const int eff_max = effective_max_new(n, max_new_tokens, sampling);
    const int worst_tokens = std::min(options_.max_ctx, n + std::max(1, eff_max - 1));
    const int lifetime_pages = (worst_tokens + bk::kPageSize - 1) / bk::kPageSize;
    const bool cache_eligible = options_.prefix_cache && !full_prompt.bypass_prefix_cache &&
                                !options_.enable_persona_hooks && sampling.persona == nullptr &&
                                full_prompt.images.empty() && prefix_cache_.vram_budget_bytes() > 0;
    int F = 0;
    std::uint64_t hit_id = 0;
    if (cache_eligible && n > 0) {
      const StateIdentity identity = build_identity(full_prompt);
      if (const auto* hit = prefix_cache_.find_longest_prefix_const(identity, full_prompt.ids)) {
        if ((!drafter_ || hit->payload.has_draft) && (!pool_.thermal_heat.p || hit->payload.thermal_pages > 0)) {
          F = int(hit->tokens.size()) / bk::kPageSize;
          hit_id = hit->id;
        }
      }
    }
    if (!prefix_cache_.can_obtain_ring_block_excluding(pool_.pages, hit_id)) return false;
    const int fresh_lifetime = std::max(0, lifetime_pages - F);
    const int reserved = active_reserved_growth_pages();
    const int ring_cost = pool_.pages.ring_block_cost_in_kv_pages();
    const int avail = pool_.pages.free_count() + prefix_cache_.reclaimable_pages_excluding(pool_.pages, hit_id);
    return avail >= fresh_lifetime + reserved + ring_cost;
  }

  GenerateStats warm_start(const Prompt& full_prompt, const Sampling& sampling) override {
    if (!options_.prefix_cache || prefix_cache_.vram_budget_bytes() == 0) {
      throw std::invalid_argument("warm_start requires batched prefix caching to be enabled");
    }
    if (options_.enable_persona_hooks || sampling.persona != nullptr) {
      throw std::invalid_argument("warm_start is not supported with persona hooks in continuous-batch mode");
    }
    if (full_prompt.ids.empty()) {
      throw std::invalid_argument("warm_start: prompt is empty");
    }
    if (full_prompt.bypass_prefix_cache) {
      throw std::invalid_argument("warm_start: prefix cache bypass requested");
    }
    if (!full_prompt.images.empty()) {
      throw std::invalid_argument("warm_start: images are not supported in startup warm-start prompts");
    }
    if (int(full_prompt.ids.size()) >= options_.max_ctx) {
      throw std::invalid_argument("warm_start: prompt of " + std::to_string(full_prompt.ids.size()) +
                                  " tokens leaves no generation room within max_ctx " +
                                  std::to_string(options_.max_ctx));
    }
    std::int32_t first_tok = 0;
    GenerateStats stats;
    const int s = start_slot(full_prompt, 1, sampling, first_tok, stats);
    if (s < 0) throw std::runtime_error("warm_start: no free batch slot");
    release_slot(s);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      const StateIdentity expected_id = build_identity(full_prompt);
      const auto* hit = prefix_cache_.find_longest_prefix_const(expected_id, full_prompt.ids);
      const bool exact_retained = hit != nullptr && hit->tokens.size() == full_prompt.ids.size() &&
                                  std::equal(full_prompt.ids.begin(), full_prompt.ids.end(), hit->tokens.begin()) &&
                                  (!drafter_ || hit->payload.has_draft) &&
                                  (!pool_.thermal_heat.p || hit->payload.thermal_pages > 0);
      if (!exact_retained) {
        throw std::runtime_error(
            "warm_start: batched prefix cache could not retain exact warmed prefix and identity");
      }
    }
    return stats;
  }

  int start_slot(const Prompt& full_prompt, int max_new_tokens, const Sampling& sampling,
                 std::int32_t& first_token, GenerateStats& stats) override {
    const std::span<const std::int32_t> prompt = full_prompt.ids;
    if (prompt.empty()) throw std::invalid_argument("prompt is empty");
    const int n = int(prompt.size());
    const int image_tokens = check_images(full_prompt);
    for (std::size_t i = 0; i < prompt.size(); ++i) {
      if (prompt[i] >= VOCAB) {
        throw std::out_of_range("prompt token id " + std::to_string(prompt[i]) +
                                " out of vocabulary range [0, " + std::to_string(VOCAB) + ")");
      }
    }
    if (!sampling.forced.empty()) {
      ops::validate_token_ids_i32(sampling.forced.data(), int(sampling.forced.size()), VOCAB);
    }
    if (n >= options_.max_ctx) {
      throw std::invalid_argument("prompt of " + std::to_string(n) + " tokens does not fit max_ctx " +
                                  std::to_string(options_.max_ctx));
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (pool_.free_slot_count() <= 0) return -1;

    // Prefix-cache eligibility: text + supported resident KV modes (with or without batched spec), unhooked, not bypassed.
    const bool cache_eligible = options_.prefix_cache && !full_prompt.bypass_prefix_cache &&
                                !options_.enable_persona_hooks && sampling.persona == nullptr &&
                                full_prompt.images.empty() && prefix_cache_.vram_budget_bytes() > 0;
    const StateIdentity identity = build_identity(full_prompt);
    const auto* hit = cache_eligible ? prefix_cache_.find_longest_prefix(identity, prompt) : nullptr;
    if (hit && drafter_ && !hit->payload.has_draft) hit = nullptr;
    if (hit && pool_.thermal_heat.p != nullptr && hit->payload.thermal_pages <= 0) hit = nullptr;

    const int L = hit ? int(hit->tokens.size()) : 0;
    const int F = L / bk::kPageSize;
    const int tail = L % bk::kPageSize;
    const std::uint64_t hit_id = hit ? hit->id : 0;

    const int eff_max = effective_max_new(n, max_new_tokens, sampling);
    const int worst_tokens = std::min(options_.max_ctx, n + std::max(1, eff_max - 1));
    const int lifetime_pages = (worst_tokens + bk::kPageSize - 1) / bk::kPageSize;
    const int fresh_lifetime = std::max(0, lifetime_pages - F);
    const int initial_pages = (n + 1 + bk::kPageSize - 1) / bk::kPageSize;
    const int fresh_needed = std::max(0, initial_pages - F);

    const int ring_cost = pool_.pages.ring_block_cost_in_kv_pages();
    if (!prefix_cache_.can_obtain_ring_block_excluding(pool_.pages, hit_id)) return -1;
    if (pool_.active_slot_count() > 0) {
      const int reserved = active_reserved_growth_pages();
      const int avail = pool_.pages.free_count() + prefix_cache_.reclaimable_pages_excluding(pool_.pages, hit_id);
      if (avail < fresh_lifetime + reserved + ring_cost) return -1;
    }

    int evictions = 0;
    if (pool_.pages.empty_block_count() == 0) {
      evictions += prefix_cache_.ensure_empty_ring_block(pool_.pages, hit_id);
    }
    if (pool_.pages.empty_block_count() == 0) return -1;

    // Claim the slot and its sliding-ring block BEFORE checking fresh_needed so KV eviction/allocation
    // can never consume the last empty block, and SlotGuard unconditionally releases both on any failure.
    const int s = pool_.alloc_slot(stream_);
    if (s < 0) return -1;
    slot_meta_[s].max_pos = worst_tokens;

    bool slot_committed = false;
    struct SlotGuard {
      BatchStatePool& pool;
      cudaStream_t stream;
      int slot;
      bool& committed;
      ~SlotGuard() {
        if (!committed && slot >= 0) {
          if (stream) cudaStreamSynchronize(stream);
          pool.free_slot(slot);
        }
      }
    } slot_guard{pool_, stream_, s, slot_committed};

    if (pool_.pages.free_count() < fresh_needed) {
      evictions += prefix_cache_.ensure_free_pages(pool_.pages, fresh_needed, hit_id);
    }
    if (pool_.pages.free_count() < fresh_needed) return -1;

    if (F > 0 && !pool_.attach_committed_pages(s, hit->committed_pages, stream_)) return -1;
    if (!pool_.ensure_pages(s, n + 1, stream_)) return -1;

    const auto t0 = std::chrono::steady_clock::now();
    std::uint64_t restored_bytes = 0;
    double restore_seconds = 0.0;
    bool recorded_restore_events = false;
    const int root_boundary =
        cache_eligible ? validate_root_prefix_tokens(prompt, full_prompt.images, full_prompt.root_prefix_tokens) : 0;
    // Clean-room pre-<think> (plen - 1 / pre-opener) dual-snapshot boundary for drop_thinking multi-turn reuse,
    // informed conceptually by tobi/dgx-station-autoresearch (docs/knowledge/; unlicensed — zero source code copied).
    int pre_think_boundary = 0;
    if (cache_eligible) {
      int raw_pre_think = full_prompt.pre_think_prefix_tokens;
      if (raw_pre_think <= 0) {
        raw_pre_think = int(find_inkling2_pre_think_boundary(prompt, kInkling2MessageModelId, kInkling2ContentThinkingId));
      }
      pre_think_boundary = validate_pre_think_prefix_tokens(prompt, full_prompt.images, raw_pre_think);
    }

    if (L == n && hit != nullptr) {
      // Exact prompt hit: zero prefill compute and zero full-KV gather.
      CUDA_CHECK(cudaEventRecord(restore_ev_start_, stream_));
      restored_bytes += restore_recurrent_state(s, hit->payload);
      if (tail > 0) {
        bk::copy_tail_kv_to_pool_page(hit->payload.tail_k.p, hit->payload.tail_v.p, tail, pool_.kv_fp8,
                                      pool_.slot_pages[s][std::size_t(F)], pool_.k_full_pool.p, pool_.v_full_pool.p,
                                      stream_);
        restored_bytes += hit->payload.tail_k.bytes + hit->payload.tail_v.bytes;
      }
      CUDA_CHECK(cudaMemcpyAsync(prefill_logits_.p, hit->payload.logits.p, prefill_logits_.bytes,
                                 cudaMemcpyDeviceToDevice, stream_));
      restored_bytes += prefill_logits_.bytes;
      if (drafter_) {
        restored_bytes += drafter_->restore_slot_checkpoint(s, hit->payload.draft);
      }
      CUDA_CHECK(cudaEventRecord(restore_ev_stop_, stream_));
      recorded_restore_events = true;
      pool_.set_slot_pos(s, n, stream_);
      prefix_cache_.record_d2d_restore(restored_bytes);
    } else {
      State st = pool_.prefill_view(s);
      if (L == 0) {
        reset_state(st, stream_);
        if (drafter_) drafter_->reset_slot(s);
      } else {
        CUDA_CHECK(cudaEventRecord(restore_ev_start_, stream_));
        restored_bytes += restore_recurrent_state(s, hit->payload);
        // Committed full pages [0, F) are already attached zero-copy in page_table[s]; only copy partial tail < 64.
        if (tail > 0) {
          bk::copy_tail_kv_to_pool_page(hit->payload.tail_k.p, hit->payload.tail_v.p, tail, pool_.kv_fp8,
                                        pool_.slot_pages[s][std::size_t(F)], pool_.k_full_pool.p, pool_.v_full_pool.p,
                                        stream_);
          restored_bytes += hit->payload.tail_k.bytes + hit->payload.tail_v.bytes;
        }
        if (drafter_) {
          restored_bytes += drafter_->restore_slot_checkpoint(s, hit->payload.draft);
        }
        CUDA_CHECK(cudaEventRecord(restore_ev_stop_, stream_));
        recorded_restore_events = true;
        st.length = L;
        prefix_cache_.record_d2d_restore(restored_bytes);
      }

      const std::size_t chunk = std::size_t(prefill_chunk_);
      struct Encoded {
        const PromptImage* image;
        DeviceBuffer rows;
      };
      std::deque<Encoded> encoded;
      std::size_t next_image = 0;
      std::vector<EmbedRows> rows;

      const std::vector<int> forced_splits = (L == 0) ? snapshot_test_prefill_splits() : std::vector<int>{};
      std::size_t split_idx = 0;
      std::size_t start = std::size_t(L);
      st.thermal_min_qpos = std::max(0, n - 256);
      while (start < std::size_t(n)) {
        std::size_t target_end = std::min(start + chunk, std::size_t(n));
        if (split_idx < forced_splits.size() && forced_splits[split_idx] > 0) {
          target_end = std::min(target_end, start + std::size_t(forced_splits[split_idx]));
          ++split_idx;
        }
        if (root_boundary > L && root_boundary < n && start < std::size_t(root_boundary) &&
            target_end > std::size_t(root_boundary)) {
          target_end = std::size_t(root_boundary);
        }
        if (pre_think_boundary > L && pre_think_boundary < n && start < std::size_t(pre_think_boundary) &&
            target_end > std::size_t(pre_think_boundary)) {
          target_end = std::size_t(pre_think_boundary);
        }
        const int T = int(target_end - start);
        for (; next_image < full_prompt.images.size() &&
               std::size_t(full_prompt.images[next_image].pos) < start + std::size_t(T);
             ++next_image) {
          const PromptImage& image = full_prompt.images[next_image];
          const auto tv = std::chrono::steady_clock::now();
          DeviceBuffer out = vision_->encode(image.rgb->data(), image.height, image.width);
          while (!encoded.empty() &&
                 std::size_t(encoded.front().image->pos + encoded.front().image->tokens()) <= start) {
            encoded.pop_front();
          }
          encoded.push_back(Encoded{&image, std::move(out)});
          stats.vision_seconds += seconds_since(tv);
          ++stats.images_encoded;
        }
        rows.clear();
        for (const Encoded& e : encoded) {
          const std::int64_t first = std::max<std::int64_t>(e.image->pos, std::int64_t(start));
          const std::int64_t last =
              std::min<std::int64_t>(std::int64_t(e.image->pos) + e.image->tokens(), std::int64_t(start) + T);
          if (first < last) {
            rows.push_back(EmbedRows{int(first - std::int64_t(start)), int(last - first),
                                     static_cast<const ActT*>(e.rows.p) + std::size_t(first - e.image->pos) * H});
          }
        }
        CUDA_CHECK(cudaMemcpyAsync(chunk_tokens_.p, prompt.data() + start, std::size_t(T) * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream_));
        Tensor taps_view;
        Tensor* taps_ptr = nullptr;
        if (drafter_) {
          taps_view = rm(prefill_taps_.p, kActDType, {T, NUM_TAPS, H});
          taps_ptr = &taps_view;
        }
        prefiller_->run(st, static_cast<const std::int32_t*>(chunk_tokens_.p), T, int(start),
                        static_cast<float*>(prefill_logits_.p), taps_ptr, rows);
        if (drafter_) {
          drafter_->commit_slot_prefill(s, static_cast<const ActT*>(prefill_taps_.p), T, int(start));
          drafter_->note_tokens_slot(s, prompt.subspan(start, std::size_t(T)));
        }
        start = target_end;

        if (cache_eligible && root_boundary > L && root_boundary < n && start == std::size_t(root_boundary)) {
          CUDA_CHECK(cudaStreamSynchronize(stream_));
          evictions += snapshot_and_publish(s, identity, prompt.subspan(0, std::size_t(root_boundary)), true);
        } else if (cache_eligible && pre_think_boundary > L && pre_think_boundary < n &&
                   start == std::size_t(pre_think_boundary)) {
          CUDA_CHECK(cudaStreamSynchronize(stream_));
          evictions += snapshot_and_publish(s, identity, prompt.subspan(0, std::size_t(pre_think_boundary)), false);
        }
      }
      if (!encoded.empty()) CUDA_CHECK(cudaStreamSynchronize(stream_));
      pool_.set_slot_pos(s, n, stream_);
    }

    // Initialize per-slot sampling state and sample first_token.
    SlotMeta& meta = slot_meta_[s];
    meta.params = to_head_params(sampling);
    meta.rng.seed =
        sampling.seed ? *sampling.seed : (std::uint64_t(std::random_device{}()) << 32) ^ std::random_device{}();
    meta.rng.counter = 0;
    meta.forced.assign(sampling.forced.begin(), sampling.forced.end());
    meta.forced_idx = 0;
    meta.max_pos = worst_tokens;
    meta.remaining_emissions = std::max(0, eff_max - 1);
    meta.logit_masker = sampling.logit_masker;
    meta.want_logprobs = sampling.logprobs && static_cast<bool>(sampling.on_logprob);
    meta.top_logprobs = sampling.top_logprobs;
    meta.on_logprob = sampling.on_logprob;
    meta.banned_vec.assign(sampling.banned_tokens.begin(), sampling.banned_tokens.end());

    auto* sampled = static_cast<std::int32_t*>(sampled_dev_.p);
    bool mask_applied = false;
    const float* first_logits = apply_slot_mask(static_cast<const float*>(prefill_logits_.p), meta.logit_masker, &mask_applied);
    head::sample(first_logits, 1, UNPADDED_VOCAB, UNPADDED_VOCAB, meta.params, meta.rng, sampled, stream_);
    CUDA_CHECK(cudaMemcpyAsync(sampled_host_.data(), sampled, sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    if (recorded_restore_events) {
      float restore_ms = 0.0f;
      CUDA_CHECK(cudaEventElapsedTime(&restore_ms, restore_ev_start_, restore_ev_stop_));
      restore_seconds = double(restore_ms) * 1e-3;
    }
    first_token = static_cast<const std::int32_t*>(sampled_host_.data())[0];
    if (!meta.forced.empty()) {
      first_token = meta.forced[0];
      meta.forced_idx = 1;
    }
    if (meta.want_logprobs && meta.on_logprob) {
      emit_slot_logprob(static_cast<const float*>(prefill_logits_.p), first_token, meta, mask_applied);
    }
    if (meta.logit_masker) meta.logit_masker->advance(first_token);

    // Stream is synchronized: publish end-of-prefill checkpoint BEFORE any decode/speculation occurs!
    if (cache_eligible && L < n) {
      evictions += snapshot_and_publish(s, identity, prompt, root_boundary == n);
    }

    if (drafter_ && !sampling.disable_ngram_draft) {
      drafter_->set_slot_seed(s, splitmix64(meta.rng.seed ^ splitmix64(meta.rng.counter++)));
      drafter_->note_tokens_slot(s, std::span<const std::int32_t>(&first_token, 1));
      meta.draft_synced = true;
    } else {
      meta.draft_synced = false;
    }

    stats.prompt_tokens = n;
    stats.reused_tokens = L;
    stats.reuse = (L > 0) ? Reuse::PagedPrefix : Reuse::None;
    stats.restored_bytes = restored_bytes;
    stats.restore_seconds = restore_seconds;
    stats.cache_evictions = evictions;
    stats.image_tokens = image_tokens;
    stats.prefill_seconds = seconds_since(t0);
    last_prefill_logits_valid_ = true;
    slot_committed = true;
    return s;
  }

  void step_slots(std::span<const BatchSlotStep> inputs, std::span<std::int32_t> out_tokens) override {
    const int B = int(inputs.size());
    if (B == 0) return;
    if (B > options_.max_batch) throw std::invalid_argument("step_slots: batch size exceeds max_batch");
    if (int(out_tokens.size()) < B) throw std::invalid_argument("step_slots: out_tokens too small");

    std::lock_guard<std::mutex> lock(mutex_);
    step_slots_locked(inputs, out_tokens, /*sync_drafter=*/true);
  }

  void step_slots_locked(std::span<const BatchSlotStep> inputs, std::span<std::int32_t> out_tokens,
                         bool sync_drafter) {
    const int B = int(inputs.size());
    // Pass 1 (read-only): validate every slot, token id, and KV page capacity before mutating any state.
    std::vector<bool> seen(static_cast<std::size_t>(options_.max_batch), false);
    int total_add_pages = 0;
    for (int i = 0; i < B; ++i) {
      const int s = inputs[i].slot;
      if (s < 0 || s >= options_.max_batch || !pool_.slot_in_use[s])
        throw std::invalid_argument("step_slots: invalid or inactive slot");
      if (seen[static_cast<std::size_t>(s)])
        throw std::invalid_argument("step_slots: duplicate slot in batch");
      seen[static_cast<std::size_t>(s)] = true;
      ops::validate_token_ids_i32(&inputs[i].token, 1, VOCAB);
      const int pos = pool_.slot_pos_host[s];
      if (pos >= options_.max_ctx) throw std::runtime_error("step_slots: slot reached max_ctx");
      const int needed = (pos + 1 + bk::kPageSize - 1) / bk::kPageSize;
      if (needed > pool_.max_pages_per_slot) throw std::runtime_error("step_slots: paged KV pool exhausted");
      total_add_pages += pool_.additional_pages_needed(s, pos + 1);
    }
    if (pool_.pages.free_count() + pool_.pages.evictable_count() < total_add_pages) {
      throw std::runtime_error("step_slots: paged KV pool exhausted");
    }
    // Pass 2: evict cached pages if needed and allocate KV pages only after all inputs and capacity are verified.
    if (total_add_pages > 0 && pool_.pages.free_count() < total_add_pages) {
      prefix_cache_.ensure_free_pages(pool_.pages, total_add_pages);
    }
    for (int i = 0; i < B; ++i) {
      const int s = inputs[i].slot;
      const int pos = pool_.slot_pos_host[s];
      if (!pool_.ensure_pages(s, pos + 1, stream_))
        throw std::runtime_error("step_slots: paged KV pool exhausted");
    }

    const float* logits = nullptr;
    const ActT* taps = nullptr;
    int B_cap = B;
    std::vector<int> old_pos(static_cast<std::size_t>(B), 0);
    for (int i = 0; i < B; ++i) old_pos[std::size_t(i)] = pool_.slot_pos_host[inputs[i].slot];
    bool do_sync_drafter = sync_drafter && (drafter_ != nullptr);
    if (do_sync_drafter) {
      for (int i = 0; i < B; ++i) {
        if (!slot_meta_[inputs[i].slot].draft_synced) {
          do_sync_drafter = false;
          break;
        }
      }
    }
    if (do_sync_drafter) {
      // Keep drafter taps & position synchronized when every slot is draft-synced and caller requests sync.
      std::vector<std::int64_t> toks(static_cast<std::size_t>(B), 0);
      std::vector<std::int32_t> sids(static_cast<std::size_t>(B), -1), wlims(static_cast<std::size_t>(B), 1);
      for (int i = 0; i < B; ++i) {
        toks[std::size_t(i)] = inputs[i].token;
        sids[std::size_t(i)] = inputs[i].slot;
      }
      auto vout = decoder_->run_verify(B, 1, toks.data(), sids.data(), wlims.data(), B_cap, stream_);
      logits = vout.logits;
      taps = vout.taps;
      std::vector<std::int32_t> ones(std::size_t(B_cap), 1);
      CUDA_CHECK(cudaMemcpyAsync(drafter_->accept_scratch().commit, ones.data(), std::size_t(B_cap) * sizeof(std::int32_t),
                                 cudaMemcpyHostToDevice, stream_));
      decoder_->rollback_verify(B_cap, 1, drafter_->accept_scratch().commit, stream_);
    } else {
      logits = decoder_->run_step(inputs, stream_);
      for (int i = 0; i < B; ++i) slot_meta_[inputs[i].slot].draft_synced = false;
    }
    last_step_batch_ = B;
    for (int i = 0; i < B; ++i) pool_.slot_pos_host[inputs[i].slot] += 1;

    // Fast path: all greedy with identical banned tokens and no active logit masker -> single batched argmax launch.
    bool all_greedy = true;
    const head::BannedTokens& b0 = slot_meta_[inputs[0].slot].params.banned;
    for (int i = 0; i < B; ++i) {
      const SlotMeta& sm = slot_meta_[inputs[i].slot];
      const head::SamplingParams& sp = sm.params;
      if (sp.temperature > 0.0f || !same_banned(sp.banned, b0) || (sm.logit_masker && sm.logit_masker->is_active())) {
        all_greedy = false;
        break;
      }
    }

    auto* sampled = static_cast<std::int32_t*>(sampled_dev_.p);
    if (all_greedy) {
      head::argmax(logits, B, UNPADDED_VOCAB, UNPADDED_VOCAB, sampled, stream_, b0);
    } else {
      for (int i = 0; i < B; ++i) {
        SlotMeta& meta = slot_meta_[inputs[i].slot];
        const float* row_logits = apply_slot_mask(logits + std::size_t(i) * UNPADDED_VOCAB, meta.logit_masker);
        head::sample(row_logits, 1, UNPADDED_VOCAB, UNPADDED_VOCAB, meta.params, meta.rng, sampled + i, stream_);
      }
    }

    if (do_sync_drafter) {
      std::vector<kd::BatchSlotCommitMeta> cmetas(static_cast<std::size_t>(B));
      for (int i = 0; i < B; ++i) {
        cmetas[std::size_t(i)] = {inputs[i].slot, old_pos[std::size_t(i)], 1, 0};
      }
      drafter_->commit_batch(cmetas, taps, 1);
    }

    CUDA_CHECK(cudaMemcpyAsync(sampled_host_.data(), sampled, std::size_t(B) * sizeof(std::int32_t),
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    const auto* host_out = static_cast<const std::int32_t*>(sampled_host_.data());

    const BatchSpecTraceConfig trace_cfg = snapshot_spec_trace_cfg();
    std::vector<BatchSpecSlotTrace> traces;
    if (trace_cfg.on_step) traces.resize(static_cast<std::size_t>(B));

    for (int i = 0; i < B; ++i) {
      SlotMeta& meta = slot_meta_[inputs[i].slot];
      std::int32_t tok = host_out[i];
      if (meta.forced_idx < meta.forced.size()) tok = meta.forced[meta.forced_idx++];
      if (meta.want_logprobs && meta.on_logprob && logits) {
        bool mask_applied = false;
        if (meta.logit_masker && meta.logit_masker->is_active()) {
          const std::size_t words = (std::size_t(UNPADDED_VOCAB) + 31u) / 32u;
          if (mask_host_.size() < words) mask_host_.resize(words);
          std::fill(mask_host_.begin(), mask_host_.begin() + std::ptrdiff_t(words), 0u);
          mask_applied = meta.logit_masker->fill_mask(mask_host_.data(), words);
        }
        emit_slot_logprob(logits + std::size_t(i) * UNPADDED_VOCAB, tok, meta, mask_applied);
      }
      if (meta.logit_masker) meta.logit_masker->advance(tok);
      if (meta.remaining_emissions > 0) --meta.remaining_emissions;
      out_tokens[i] = tok;
      if (do_sync_drafter) drafter_->note_tokens_slot(inputs[i].slot, std::span<const std::int32_t>(&tok, 1));
      if (trace_cfg.on_step) {
        auto& tr = traces[std::size_t(i)];
        tr.slot = inputs[i].slot;
        tr.pos = old_pos[std::size_t(i)];
        tr.anchor = inputs[i].token;
        tr.temperature = meta.params.temperature;
        tr.top_k = meta.params.top_k;
        tr.top_p = meta.params.top_p;
        for (int bi = 0; bi < meta.params.banned.count; ++bi) tr.banned.push_back(meta.params.banned.ids[bi]);
        tr.w_cap = 1;
        tr.W_batch = 1;
        tr.accepted = 0;
        tr.next_token = tok;
        tr.commit = 1;
        if (trace_cfg.capture_target_logits && logits) {
          tr.target_logits.resize(std::size_t(UNPADDED_VOCAB));
          CUDA_CHECK(cudaMemcpy(tr.target_logits.data(), logits + std::size_t(i) * UNPADDED_VOCAB,
                                std::size_t(UNPADDED_VOCAB) * sizeof(float), cudaMemcpyDeviceToHost));
        }
        if (trace_cfg.capture_target_taps && taps) {
          std::vector<ActT> raw(std::size_t(NUM_TAPS) * H);
          CUDA_CHECK(cudaMemcpy(raw.data(), taps + std::size_t(i) * NUM_TAPS * H, raw.size() * sizeof(ActT),
                                cudaMemcpyDeviceToHost));
          tr.target_taps.resize(raw.size());
          for (std::size_t k = 0; k < raw.size(); ++k) tr.target_taps[k] = act::host_to_float(raw[k]);
        }
      }
    }
    if (trace_cfg.on_step) trace_cfg.on_step(traces);
  }

  void step_slots_multi(std::span<const BatchSlotStep> inputs, std::span<BatchSlotResult> out) override {
    const int B = int(inputs.size());
    if (B == 0) return;
    if (B > options_.max_batch) throw std::invalid_argument("step_slots_multi: batch size exceeds max_batch");
    if (int(out.size()) < B) throw std::invalid_argument("step_slots_multi: out too small");
    if (!drafter_) {
      Generator::step_slots_multi(inputs, out);
      return;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    const bool cutoff_allows = should_use_mtp_for_concurrency(B, options_.mtp_max_concurrency);
    bool any_synced = false;
    bool any_logprobs = false;
    if (cutoff_allows) {
      for (int b = 0; b < B; ++b) {
        const int s = inputs[b].slot;
        if (s >= 0 && s < options_.max_batch && pool_.slot_in_use[s]) {
          if (slot_meta_[s].draft_synced) any_synced = true;
          if (slot_meta_[s].want_logprobs) any_logprobs = true;
        }
      }
    }
    if (!cutoff_allows || !any_synced || any_logprobs) {
      // Zero-overhead plain CUDA-graph 1-token decode: skips drafter forward pass, tap capture, and verify rollback.
      std::vector<std::int32_t> toks(static_cast<std::size_t>(B), 0);
      step_slots_locked(inputs, toks, /*sync_drafter=*/false);
      for (int b = 0; b < B; ++b) {
        out[b] = BatchSlotResult{};
        out[b].tokens[0] = toks[std::size_t(b)];
        out[b].count = 1;
        out[b].spec_rounds = 0;
        out[b].spec_accepted = 0;
      }
      if (!cutoff_allows) mtp_cutoff_bypass_steps_.fetch_add(1, std::memory_order_relaxed);
      return;
    }

    const BatchSpecTraceConfig trace_cfg = snapshot_spec_trace_cfg();

    // 1. Validate slots, token ids, and guarantee mandatory 1-token progress page for EVERY active slot first.
    std::vector<bool> in_batch(std::size_t(options_.max_batch), false);
    for (int b = 0; b < B; ++b) {
      const int s = inputs[b].slot;
      if (s < 0 || s >= options_.max_batch || !pool_.slot_in_use[s])
        throw std::invalid_argument("step_slots_multi: invalid or inactive slot");
      if (in_batch[std::size_t(s)]) throw std::invalid_argument("step_slots_multi: duplicate slot in batch");
      in_batch[std::size_t(s)] = true;
      ops::validate_token_ids_i32(&inputs[b].token, 1, VOCAB);
      const int pos = pool_.slot_pos_host[s];
      if (pos >= options_.max_ctx) throw std::runtime_error("step_slots_multi: slot reached max_ctx");
      const int add = pool_.additional_pages_needed(s, pos + 1);
      if (add > 0 && pool_.pages.free_count() < add) {
        prefix_cache_.ensure_free_pages(pool_.pages, add);
      }
      if (!pool_.ensure_pages(s, pos + 1, stream_))
        throw std::runtime_error("step_slots_multi: paged KV pool exhausted");
    }

    // 2. Run batched drafter across all synced slots simultaneously (unsynced survivors pass slot=-1 no-op).
    mtp_spec_steps_.fetch_add(1, std::memory_order_relaxed);
    std::vector<BatchDrafter::DraftRequest> dreqs(static_cast<std::size_t>(B));
    std::vector<bool> slot_synced(static_cast<std::size_t>(B), false);
    std::vector<BatchSpecSlotTrace> traces;
    if (trace_cfg.on_step) traces.resize(static_cast<std::size_t>(B));
    for (int b = 0; b < B; ++b) {
      const int s = inputs[b].slot;
      const bool synced = slot_meta_[s].draft_synced;
      slot_synced[std::size_t(b)] = synced;
      dreqs[std::size_t(b)] =
          synced ? BatchDrafter::DraftRequest{s, inputs[b].token, slot_meta_[s].params.temperature}
                 : BatchDrafter::DraftRequest{-1, 0, 0.0f};
      if (trace_cfg.on_step) {
        auto& tr = traces[std::size_t(b)];
        tr.slot = s;
        tr.pos = pool_.slot_pos_host[s];
        tr.anchor = inputs[b].token;
        tr.temperature = slot_meta_[s].params.temperature;
        tr.top_k = slot_meta_[s].params.top_k;
        tr.top_p = slot_meta_[s].params.top_p;
        for (int bi = 0; bi < slot_meta_[s].params.banned.count; ++bi)
          tr.banned.push_back(slot_meta_[s].params.banned.ids[bi]);
        tr.has_draft = synced;
        tr.draft_seed = drafter_->slot_seed(s);
        tr.draft_draws = drafter_->slot_draws(s);
        tr.slot_extra_ids = drafter_->slot_extra_ids(s);
      }
    }
    const BatchDrafter::BatchDraftOutput dout = drafter_->draft_batch(dreqs);
    std::vector<std::int32_t> h_drafts(std::size_t(B) * kd::GAMMA);
    std::vector<float> h_conf(std::size_t(B) * kd::GAMMA);
    CUDA_CHECK(cudaMemcpyAsync(h_drafts.data(), dout.tokens, h_drafts.size() * sizeof(std::int32_t),
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(h_conf.data(), dout.conf, h_conf.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    if (trace_cfg.on_step) {
      std::vector<float> h_qstats(std::size_t(B) * kd::GAMMA * 2);
      CUDA_CHECK(cudaMemcpy(h_qstats.data(), dout.qstats, h_qstats.size() * sizeof(float), cudaMemcpyDeviceToHost));
      for (int b = 0; b < B; ++b) {
        auto& tr = traces[std::size_t(b)];
        for (int g = 0; g < kd::GAMMA; ++g) {
          tr.draft_tokens[g] = h_drafts[std::size_t(b) * kd::GAMMA + g];
          tr.draft_conf[g] = h_conf[std::size_t(b) * kd::GAMMA + g];
          tr.draft_qstats[g][0] = h_qstats[(std::size_t(b) * kd::GAMMA + g) * 2 + 0];
          tr.draft_qstats[g][1] = h_qstats[(std::size_t(b) * kd::GAMMA + g) * 2 + 1];
        }
        if (trace_cfg.capture_candidates) {
          const std::size_t ncand = std::size_t(kd::GAMMA) * kd::CANDIDATES;
          tr.draft_cand_idx.resize(ncand);
          tr.draft_cand_logits.resize(ncand);
          CUDA_CHECK(cudaMemcpy(tr.draft_cand_idx.data(), dout.cand_idx + std::size_t(b) * ncand,
                                ncand * sizeof(std::int32_t), cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(tr.draft_cand_logits.data(), dout.cand_logits + std::size_t(b) * ncand,
                                ncand * sizeof(float), cudaMemcpyDeviceToHost));
        }
      }
    }

    // 3-5. Plan exact per-slot verify widths w_cap[b] <= lead + 1 (respecting confidence, remaining emissions,
    //      max_ctx, reserved lifetime page ceiling, and aggregate spec_page_budget) and pad ONLY the shared launch
    //      shape W_batch in {1, 2, 4, 8}.
    std::vector<std::int32_t> slot_ids(std::size_t(B), -1);
    std::vector<int> old_pos(std::size_t(B), 0);
    std::vector<VerifySlotInput> slot_plan_inputs(static_cast<std::size_t>(B));
    for (int b = 0; b < B; ++b) {
      const int s = inputs[b].slot;
      slot_ids[std::size_t(b)] = s;
      const int pos = pool_.slot_pos_host[s];
      old_pos[std::size_t(b)] = pos;
      const SlotMeta& meta = slot_meta_[s];

      int lead = 0;
      if (!slot_synced[std::size_t(b)] || meta.logit_masker != nullptr) {
        lead = 0;  // Unsynced survivor from cutoff bypass or constrained decoding (#830): 1-token exact decode.
      } else if (meta.forced_idx < meta.forced.size() && options_.spec_threshold <= 0.f) {
        lead = kd::GAMMA;
      } else {
        while (lead < kd::GAMMA && h_conf[std::size_t(b) * kd::GAMMA + lead] > options_.spec_threshold) ++lead;
      }
      if (trace_cfg.on_step) traces[std::size_t(b)].lead = lead;

      const int max_pages_res = (meta.max_pos + bk::kPageSize - 1) / bk::kPageSize;
      const int max_pos_res = max_pages_res * bk::kPageSize;
      slot_plan_inputs[std::size_t(b)] = VerifySlotInput{lead,
                                                         meta.remaining_emissions,
                                                         pos,
                                                         options_.max_ctx,
                                                         max_pos_res,
                                                         int(pool_.slot_pages[s].size()),
                                                         inputs[b].max_tokens};
    }

    int other_reserved = 0;
    for (int s = 0; s < options_.max_batch; ++s) {
      if (!pool_.slot_in_use[s] || in_batch[std::size_t(s)]) continue;
      const int mp = (slot_meta_[s].max_pos + bk::kPageSize - 1) / bk::kPageSize;
      const int cp = int(pool_.slot_pages[s].size());
      if (mp > cp) other_reserved += (mp - cp);
    }
    const int avail_pages = pool_.pages.free_count() + prefix_cache_.reclaimable_pages_excluding(pool_.pages, 0);
    const int spec_page_budget = std::max(0, avail_pages - other_reserved);

    const VerifyWidthPlan width_plan =
        plan_batch_verify_widths(slot_plan_inputs, max_verify_width_, bk::kPageSize, spec_page_budget);
    std::vector<std::int32_t> w_cap(std::size_t(B), 1);
    for (int b = 0; b < B; ++b) w_cap[std::size_t(b)] = width_plan.w_cap[std::size_t(b)];
    const int W_batch = width_plan.W_batch;
    const int total_extra = width_plan.total_extra_pages;

    if (total_extra > 0) {
      if (pool_.pages.free_count() < total_extra) {
        prefix_cache_.ensure_free_pages(pool_.pages, total_extra);
      }
      for (int b = 0; b < B; ++b) {
        if (!pool_.ensure_pages(slot_ids[std::size_t(b)], old_pos[std::size_t(b)] + w_cap[std::size_t(b)], stream_)) {
          throw std::runtime_error("step_slots_multi: planned page allocation failed");
        }
      }
    }

    // 6. Populate verify input tokens [B * W_batch] and execute batched target verification.
    std::vector<std::int64_t> v_tokens(std::size_t(B) * W_batch, 0);
    for (int b = 0; b < B; ++b) {
      v_tokens[std::size_t(b) * W_batch + 0] = inputs[b].token;
      for (int k = 0; k < w_cap[std::size_t(b)] - 1; ++k) {
        v_tokens[std::size_t(b) * W_batch + 1 + k] = h_drafts[std::size_t(b) * kd::GAMMA + k];
      }
    }

    int B_cap = B;
    const BatchDecoder::VerifyOutput vout =
        decoder_->run_verify(B, W_batch, v_tokens.data(), slot_ids.data(), w_cap.data(), B_cap, stream_);

    // 7. Heterogeneous acceptance (fast batched greedy path, or general mixed greedy / forced / exact sampled path).
    const BatchDrafter::AcceptScratch& ascr = drafter_->accept_scratch();
    bool all_greedy_uniform = true;
    const head::BannedTokens& b0 = slot_meta_[slot_ids[0]].params.banned;
    for (int b = 0; b < B; ++b) {
      const SlotMeta& meta = slot_meta_[slot_ids[std::size_t(b)]];
      if (meta.params.temperature > 0.f || !same_banned(meta.params.banned, b0) || meta.forced_idx < meta.forced.size() ||
          meta.logit_masker != nullptr) {
        all_greedy_uniform = false;
        break;
      }
    }

    std::vector<std::int32_t> h_acc(std::size_t(B), 0);
    std::vector<std::int32_t> h_next(std::size_t(B), 0);
    std::vector<std::int32_t> h_commit(std::size_t(B_cap), 1);

    if (all_greedy_uniform) {
      head::argmax(vout.logits, B * W_batch, UNPADDED_VOCAB, UNPADDED_VOCAB, ascr.target_argmax, stream_, b0);
      kd::batch_greedy_accept(ascr.target_argmax, dout.tokens, decoder_->slot_w_limit_dev(), B, W_batch, ascr.accepted,
                              ascr.next, ascr.commit, stream_);
      // Pad commit_counts for [B, B_cap) with 1 (ignored since slot_ids == -1) and run rollback on device.
      decoder_->rollback_verify(B_cap, W_batch, ascr.commit, stream_);
      CUDA_CHECK(cudaMemcpyAsync(h_acc.data(), ascr.accepted, std::size_t(B) * sizeof(std::int32_t),
                                 cudaMemcpyDeviceToHost, stream_));
      CUDA_CHECK(cudaMemcpyAsync(h_next.data(), ascr.next, std::size_t(B) * sizeof(std::int32_t),
                                 cudaMemcpyDeviceToHost, stream_));
      CUDA_CHECK(cudaStreamSynchronize(stream_));
      for (int b = 0; b < B; ++b) h_commit[std::size_t(b)] = h_acc[std::size_t(b)] + 1;
    } else {
      for (int b = 0; b < B; ++b) {
        const int s = slot_ids[std::size_t(b)];
        SlotMeta& meta = slot_meta_[s];
        const int wl = w_cap[std::size_t(b)];
        const float* slot_logits = vout.logits + std::size_t(b) * W_batch * UNPADDED_VOCAB;

        if (meta.forced_idx < meta.forced.size()) {
          // Teacher-forced replay: accept drafts matching forced sequence, next = forced[forced_idx + acc].
          int acc = 0;
          while (acc < wl - 1 && meta.forced_idx + std::size_t(acc) < meta.forced.size() &&
                 h_drafts[std::size_t(b) * kd::GAMMA + acc] == meta.forced[meta.forced_idx + std::size_t(acc)]) {
            ++acc;
          }
          std::int32_t next_tok = 0;
          if (meta.forced_idx + std::size_t(acc) < meta.forced.size()) {
            next_tok = meta.forced[meta.forced_idx + std::size_t(acc)];
          } else {
            const float* row_logits = apply_slot_mask(slot_logits + std::size_t(acc) * UNPADDED_VOCAB, meta.logit_masker);
            head::argmax(row_logits, 1, UNPADDED_VOCAB, UNPADDED_VOCAB, ascr.target_argmax, stream_, meta.params.banned);
            CUDA_CHECK(cudaMemcpyAsync(&next_tok, ascr.target_argmax, sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                                       stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
          }
          h_acc[std::size_t(b)] = acc;
          h_next[std::size_t(b)] = next_tok;
          h_commit[std::size_t(b)] = acc + 1;
          meta.forced_idx = std::min(meta.forced.size(), meta.forced_idx + std::size_t(acc + 1));
        } else if (meta.logit_masker != nullptr) {
          // Constrained decoding (#830): wl == 1; apply bitmask before greedy/sampled selection.
          std::int32_t next_tok = 0;
          const float* row_logits = apply_slot_mask(slot_logits, meta.logit_masker);
          head::sample(row_logits, 1, UNPADDED_VOCAB, UNPADDED_VOCAB, meta.params, meta.rng, ascr.target_argmax,
                       stream_);
          CUDA_CHECK(cudaMemcpyAsync(&next_tok, ascr.target_argmax, sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                                     stream_));
          CUDA_CHECK(cudaStreamSynchronize(stream_));
          h_acc[std::size_t(b)] = 0;
          h_next[std::size_t(b)] = next_tok;
          h_commit[std::size_t(b)] = 1;
        } else if (meta.params.temperature <= 0.f) {
          head::argmax(slot_logits, wl, UNPADDED_VOCAB, UNPADDED_VOCAB, ascr.target_argmax, stream_, meta.params.banned);
          std::int32_t h_targ[kd::BLOCK] = {};
          CUDA_CHECK(cudaMemcpyAsync(h_targ, ascr.target_argmax, std::size_t(wl) * sizeof(std::int32_t),
                                     cudaMemcpyDeviceToHost, stream_));
          CUDA_CHECK(cudaStreamSynchronize(stream_));
          int acc = 0;
          while (acc < wl - 1 && h_drafts[std::size_t(b) * kd::GAMMA + acc] == h_targ[acc]) ++acc;
          h_acc[std::size_t(b)] = acc;
          h_next[std::size_t(b)] = h_targ[acc];
          h_commit[std::size_t(b)] = acc + 1;
        } else {
          // Exact speculative rejection sampling against slot's own temperature, top-k, top-p, bans, RNG, and proposal q!
          if (wl == 1) {
            std::int32_t next_tok = 0;
            head::sample(slot_logits, 1, UNPADDED_VOCAB, UNPADDED_VOCAB, meta.params, meta.rng, ascr.target_argmax,
                         stream_);
            CUDA_CHECK(cudaMemcpyAsync(&next_tok, ascr.target_argmax, sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                                       stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            h_acc[std::size_t(b)] = 0;
            h_next[std::size_t(b)] = next_tok;
            h_commit[std::size_t(b)] = 1;
          } else {
            const std::int32_t* slot_cidx = dout.cand_idx + std::size_t(b) * kd::GAMMA * kd::CANDIDATES;
            const float* slot_clog = dout.cand_logits + std::size_t(b) * kd::GAMMA * kd::CANDIDATES;
            kd::scatter_slot_draft_logits(slot_cidx, slot_clog, UNPADDED_VOCAB, ascr.draft_logits, stream_);
            head::sampling_probs(slot_logits, wl, UNPADDED_VOCAB, UNPADDED_VOCAB, meta.params, ascr.probs, stream_);
            const std::uint64_t rng_seed = meta.rng.seed;
            const std::uint64_t rng_cnt_u = meta.rng.counter;
            head::uniform(wl - 1, meta.rng, ascr.uniforms, stream_);
            kd::sampled_accept(ascr.probs, ascr.draft_logits, UNPADDED_VOCAB, dout.tokens + std::size_t(b) * kd::GAMMA,
                               wl - 1, meta.params.temperature, dout.qstats + std::size_t(b) * kd::GAMMA * 2,
                               ascr.uniforms, ascr.ws, ascr.resid, ascr.one_res, stream_);
            const std::uint64_t rng_cnt_resid = meta.rng.counter;
            head::sample_from_probs(ascr.resid, 1, UNPADDED_VOCAB, UNPADDED_VOCAB, meta.rng, &ascr.one_res->next,
                                    stream_);
            kd::clear_slot_draft_logits(slot_cidx, UNPADDED_VOCAB, ascr.draft_logits, stream_);
            kd::AcceptResult res_h{};
            CUDA_CHECK(cudaMemcpyAsync(&res_h, ascr.one_res, sizeof(res_h), cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            if (trace_cfg.on_step && trace_cfg.capture_sampled_details) {
              auto& tr = traces[std::size_t(b)];
              tr.has_sampled_details = true;
              tr.accept_rng_seed = rng_seed;
              tr.accept_rng_counter_u = rng_cnt_u;
              tr.accept_rng_counter_resid = rng_cnt_resid;
              tr.uniforms.resize(std::size_t(wl - 1));
              tr.target_probs.resize(std::size_t(wl) * UNPADDED_VOCAB);
              tr.residual_probs.resize(std::size_t(UNPADDED_VOCAB));
              CUDA_CHECK(cudaMemcpy(tr.uniforms.data(), ascr.uniforms, std::size_t(wl - 1) * sizeof(float),
                                    cudaMemcpyDeviceToHost));
              CUDA_CHECK(cudaMemcpy(tr.target_probs.data(), ascr.probs,
                                    std::size_t(wl) * UNPADDED_VOCAB * sizeof(float), cudaMemcpyDeviceToHost));
              CUDA_CHECK(cudaMemcpy(tr.residual_probs.data(), ascr.resid, std::size_t(UNPADDED_VOCAB) * sizeof(float),
                                    cudaMemcpyDeviceToHost));
            }
            h_acc[std::size_t(b)] = res_h.accepted;
            h_next[std::size_t(b)] = res_h.next;
            h_commit[std::size_t(b)] = res_h.accepted + 1;
          }
        }
      }
      CUDA_CHECK(cudaMemcpyAsync(ascr.commit, h_commit.data(), std::size_t(B_cap) * sizeof(std::int32_t),
                                 cudaMemcpyHostToDevice, stream_));
      decoder_->rollback_verify(B_cap, W_batch, ascr.commit, stream_);
    }

    // 8. Commit exact accepted tap rows (including W=1 single-row commits!) into BatchDrafter.
    std::vector<kd::BatchSlotCommitMeta> cmetas(static_cast<std::size_t>(B));
    for (int b = 0; b < B; ++b) {
      cmetas[std::size_t(b)] = slot_synced[std::size_t(b)]
                                   ? kd::BatchSlotCommitMeta{slot_ids[std::size_t(b)], old_pos[std::size_t(b)],
                                                             h_commit[std::size_t(b)], 0}
                                   : kd::BatchSlotCommitMeta{-1, 0, 0, 0};
    }
    drafter_->commit_batch(cmetas, vout.taps, W_batch);

    if (trace_cfg.on_step && (trace_cfg.capture_target_logits || trace_cfg.capture_target_taps)) {
      CUDA_CHECK(cudaStreamSynchronize(stream_));
      for (int b = 0; b < B; ++b) {
        auto& tr = traces[std::size_t(b)];
        const int wl = w_cap[std::size_t(b)];
        const int cm = h_commit[std::size_t(b)];
        if (trace_cfg.capture_target_logits && vout.logits) {
          tr.target_logits.resize(std::size_t(wl) * UNPADDED_VOCAB);
          CUDA_CHECK(cudaMemcpy(tr.target_logits.data(), vout.logits + std::size_t(b) * W_batch * UNPADDED_VOCAB,
                                std::size_t(wl) * UNPADDED_VOCAB * sizeof(float), cudaMemcpyDeviceToHost));
        }
        if (trace_cfg.capture_target_taps && vout.taps) {
          std::vector<ActT> raw(std::size_t(cm) * NUM_TAPS * H);
          CUDA_CHECK(cudaMemcpy(raw.data(), vout.taps + std::size_t(b) * W_batch * NUM_TAPS * H,
                                raw.size() * sizeof(ActT), cudaMemcpyDeviceToHost));
          tr.target_taps.resize(raw.size());
          for (std::size_t k = 0; k < raw.size(); ++k) tr.target_taps[k] = act::host_to_float(raw[k]);
        }
      }
    }

    // 9. Update host state, slot-local dynamic shortlists, and output results.
    for (int b = 0; b < B; ++b) {
      const int s = slot_ids[std::size_t(b)];
      const int acc = h_acc[std::size_t(b)];
      const int commit = h_commit[std::size_t(b)];
      pool_.slot_pos_host[s] += commit;
      SlotMeta& meta = slot_meta_[s];
      meta.remaining_emissions = std::max(0, meta.remaining_emissions - commit);

      BatchSlotResult res{};
      for (int k = 0; k < acc; ++k) res.tokens[k] = h_drafts[std::size_t(b) * kd::GAMMA + k];
      res.tokens[acc] = h_next[std::size_t(b)];
      res.count = commit;
      res.spec_rounds = (w_cap[std::size_t(b)] > 1) ? 1 : 0;
      res.spec_accepted = acc;
      out[b] = res;

      if (trace_cfg.on_step) {
        auto& tr = traces[std::size_t(b)];
        tr.w_cap = w_cap[std::size_t(b)];
        tr.W_batch = W_batch;
        tr.accepted = acc;
        tr.next_token = h_next[std::size_t(b)];
        tr.commit = commit;
      }

      if (meta.logit_masker) {
        for (int k = 0; k < res.count; ++k) meta.logit_masker->advance(res.tokens[k]);
      }
      if (slot_synced[std::size_t(b)]) {
        drafter_->note_tokens_slot(s, std::span<const std::int32_t>(res.tokens, std::size_t(res.count)));
      }
    }
    if (trace_cfg.on_step) trace_cfg.on_step(traces);
  }

  void release_slot(int slot) override {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stream_) CUDA_CHECK(cudaStreamSynchronize(stream_));
    if (slot >= 0 && slot < int(slot_meta_.size())) {
      slot_meta_[slot].logit_masker.reset();
      slot_meta_[slot].draft_synced = false;
    }
    pool_.free_slot(slot);
    if (drafter_ && slot >= 0 && slot < options_.max_batch) drafter_->reset_slot(slot);
  }

  bool supports_cow_fork() const override { return true; }

  CowForkSlotResult cow_fork_slot(int parent_slot, int fork_at_tokens = -1) override {
    std::lock_guard<std::mutex> lock(mutex_);
    if (parent_slot < 0 || parent_slot >= options_.max_batch || !pool_.slot_in_use[parent_slot]) {
      throw std::invalid_argument("BatchGenerator::cow_fork_slot: parent_slot is not active");
    }
    if (stream_) CUDA_CHECK(cudaStreamSynchronize(stream_));
    const int parent_pos = pool_.slot_pos_host[parent_slot];
    const int target_tokens = (fork_at_tokens < 0) ? parent_pos : fork_at_tokens;
    // Fail closed if caller requests historical fork_at_tokens < parent_pos while sliding-window/conv
    // recurrent state is active (live frontier fork_at_tokens == parent_pos is exact).
    require_recurrent_state_sound_for_cow(target_tokens, parent_pos,
                                          /*has_active_recurrent_state=*/(NUM_SLIDING_VISITS > 0 || CONV_K > 1),
                                          /*has_recurrent_checkpoint=*/false,
                                          "BatchGenerator::cow_fork_slot");
    const int aligned_pages = target_tokens / bk::kPageSize;
    const int tail_tokens = target_tokens % bk::kPageSize;
    const auto& p_pages = pool_.slot_pages[parent_slot];
    if (aligned_pages > int(p_pages.size())) {
      throw std::logic_error("BatchGenerator::cow_fork_slot: parent slot_pages shorter than aligned_pages");
    }
    if (aligned_pages + (tail_tokens > 0 ? 1 : 0) > pool_.max_pages_per_slot) {
      throw std::out_of_range("BatchGenerator::cow_fork_slot: forked pages exceed max_pages_per_slot");
    }

    if (pool_.free_slot_count() <= 0) {
      throw std::runtime_error("BatchGenerator::cow_fork_slot: no free batch slot available");
    }
    if (pool_.pages.empty_block_count() == 0) {
      (void)prefix_cache_.ensure_empty_ring_block(pool_.pages, 0);
    }
    if (pool_.pages.empty_block_count() == 0) {
      throw std::runtime_error("BatchGenerator::cow_fork_slot: no free sliding-ring block available");
    }
    if (tail_tokens > 0 && pool_.pages.free_count() < 1) {
      (void)prefix_cache_.ensure_free_pages(pool_.pages, 1, 0);
    }
    if (tail_tokens > 0 && pool_.pages.free_count() < 1) {
      throw std::runtime_error("BatchGenerator::cow_fork_slot: no free KV page for partial tail");
    }

    // Freeze all full parent pages [0, aligned_pages) as committed immutable before sharing.
    std::vector<int> shared_pages;
    shared_pages.reserve(std::size_t(aligned_pages));
    for (int i = 0; i < aligned_pages; ++i) {
      const int p = p_pages[std::size_t(i)];
      if (!pool_.pages.is_committed(p)) pool_.pages.commit_active_page(p);
      shared_pages.push_back(p);
    }

    const int child_slot = pool_.alloc_slot(stream_);
    if (child_slot < 0) {
      throw std::runtime_error("BatchGenerator::cow_fork_slot: alloc_slot failed");
    }
    bool committed = false;
    struct ChildGuard {
      BatchStatePool& pool;
      cudaStream_t stream;
      int slot;
      bool& committed;
      ~ChildGuard() {
        if (!committed && slot >= 0) {
          if (stream) cudaStreamSynchronize(stream);
          pool.free_slot(slot);
        }
      }
    } guard{pool_, stream_, child_slot, committed};

    const std::uint64_t copied_before = pool_.pages.cow_accounting().cow_parent_bytes_copied_on_fork;
    if (!pool_.attach_cow_parent_pages(child_slot, shared_pages, stream_)) {
      throw std::runtime_error("BatchGenerator::cow_fork_slot: attach_cow_parent_pages failed");
    }
    const std::uint64_t copied_after = pool_.pages.cow_accounting().cow_parent_bytes_copied_on_fork;

    // Preserve PagedKvPagePool Invariant #1: partial tail page (<64 rows) is ALWAYS private to child_slot.
    if (tail_tokens > 0) {
      const int dst_tail = pool_.pages.cow_alloc_private_page();
      if (dst_tail < 0) throw std::runtime_error("BatchGenerator::cow_fork_slot: tail page allocation failed");
      pool_.slot_pages[child_slot].push_back(dst_tail);
      const std::int32_t dst_tail_i32 = dst_tail;
      std::int32_t* dev_row = static_cast<std::int32_t*>(pool_.page_table.p) +
                              std::size_t(child_slot) * pool_.max_pages_per_slot;
      CUDA_CHECK(cudaMemcpyAsync(dev_row + aligned_pages, &dst_tail_i32, sizeof(std::int32_t),
                                 cudaMemcpyHostToDevice, stream_));
      // Synchronize before stack local `dst_tail_i32` leaves scope.
      CUDA_CHECK(cudaStreamSynchronize(stream_));
      if (aligned_pages < int(p_pages.size())) {
        const int src_tail = p_pages[std::size_t(aligned_pages)];
        CUDA_CHECK(cudaMemcpyAsync(static_cast<char*>(pool_.k_full_pool.p) +
                                       std::size_t(dst_tail) * pool_.page_one_side_bytes,
                                   static_cast<const char*>(pool_.k_full_pool.p) +
                                       std::size_t(src_tail) * pool_.page_one_side_bytes,
                                   pool_.page_one_side_bytes, cudaMemcpyDeviceToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(static_cast<char*>(pool_.v_full_pool.p) +
                                       std::size_t(dst_tail) * pool_.page_one_side_bytes,
                                   static_cast<const char*>(pool_.v_full_pool.p) +
                                       std::size_t(src_tail) * pool_.page_one_side_bytes,
                                   pool_.page_one_side_bytes, cudaMemcpyDeviceToDevice, stream_));
      }
    }

    pool_.copy_slot_recurrent_state_for_cow(child_slot, parent_slot, stream_);
    pool_.set_slot_pos(child_slot, target_tokens, stream_);

    slot_meta_[child_slot] = slot_meta_[parent_slot];
    slot_meta_[child_slot].rng.seed ^= (0x9e3779b97f4a7c15ull * static_cast<std::uint64_t>(child_slot + 1));
    slot_meta_[child_slot].draft_synced = false;
    if (drafter_) drafter_->reset_slot(child_slot);
    committed = true;

    CowForkSlotResult res;
    res.child_slot = child_slot;
    res.shared_committed_pages = aligned_pages;
    res.parent_kv_bytes_copied = copied_after - copied_before;  // strictly 0 B over committed parent pages
    res.forked_tokens = target_tokens;
    return res;
  }

  CowSnapBackSlotResult cow_snap_back_slot(int slot, int t_entry, std::int32_t banned_reentry_token = -1) override {
    std::lock_guard<std::mutex> lock(mutex_);
    if (slot < 0 || slot >= options_.max_batch || !pool_.slot_in_use[slot]) {
      throw std::invalid_argument("BatchGenerator::cow_snap_back_slot: slot is not active");
    }
    if (stream_) CUDA_CHECK(cudaStreamSynchronize(stream_));
    const int cur_pos = pool_.slot_pos_host[slot];
    auto& sp = pool_.slot_pages[slot];

    // Phase 1 (atomic): verify recurrent-state soundness (fail closed when t_entry < cur_pos on active
    // sliding-window/conv models without a saved recurrent checkpoint) and pre-allocate any mid-page
    // private tail page BEFORE mutating `slot_pages`, releasing dropped pages, or writing device `page_table`.
    const CowSnapBackPlan plan = prepare_atomic_slot_snap_back(
        pool_.pages, sp, cur_pos, t_entry, bk::kPageSize,
        /*has_active_recurrent_state=*/(NUM_SLIDING_VISITS > 0 || CONV_K > 1),
        /*has_recurrent_checkpoint=*/false,
        [&]() { (void)prefix_cache_.ensure_free_pages(pool_.pages, 1, 0); });

    bool committed = false;
    struct TailPageGuard {
      PagedKvPagePool& pages;
      cudaStream_t stream;
      int page_idx;
      bool& committed;
      ~TailPageGuard() {
        if (!committed && page_idx >= 0) {
          if (stream) cudaStreamSynchronize(stream);
          pages.release_active_page(page_idx);
        }
      }
    } tail_guard{pool_.pages, stream_, plan.new_private_tail, committed};

    std::int32_t* dev_row =
        static_cast<std::int32_t*>(pool_.page_table.p) + std::size_t(slot) * pool_.max_pages_per_slot;

    // Populate the newly allocated private tail page BEFORE modifying device `page_table`.
    if (plan.needs_tail_priv) {
      CUDA_CHECK(cudaMemcpyAsync(static_cast<char*>(pool_.k_full_pool.p) +
                                     std::size_t(plan.new_private_tail) * pool_.page_one_side_bytes,
                                 static_cast<const char*>(pool_.k_full_pool.p) +
                                     std::size_t(plan.old_committed_tail) * pool_.page_one_side_bytes,
                                 pool_.page_one_side_bytes, cudaMemcpyDeviceToDevice, stream_));
      CUDA_CHECK(cudaMemcpyAsync(static_cast<char*>(pool_.v_full_pool.p) +
                                     std::size_t(plan.new_private_tail) * pool_.page_one_side_bytes,
                                 static_cast<const char*>(pool_.v_full_pool.p) +
                                     std::size_t(plan.old_committed_tail) * pool_.page_one_side_bytes,
                                 pool_.page_one_side_bytes, cudaMemcpyDeviceToDevice, stream_));
    }

    // Apply all page-table updates (optional private tail + dropped -1 entries) in one single
    // contiguous host-to-device copy and synchronize before the pageable `patch` vector leaves scope.
    if (plan.needs_tail_priv || !plan.dropped_pages.empty()) {
      const int start_idx = plan.needs_tail_priv ? (plan.keep_pages - 1) : plan.keep_pages;
      std::vector<std::int32_t> patch;
      patch.reserve((plan.needs_tail_priv ? 1u : 0u) + plan.dropped_pages.size());
      if (plan.needs_tail_priv) patch.push_back(plan.new_private_tail);
      patch.insert(patch.end(), plan.dropped_pages.size(), -1);
      CUDA_CHECK(cudaMemcpyAsync(dev_row + start_idx, patch.data(), patch.size() * sizeof(std::int32_t),
                                 cudaMemcpyHostToDevice, stream_));
      CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    // Phase 2 (no-throw commit): update host slot_pages and release dropped / old committed pages.
    const int reclaimed = commit_atomic_slot_snap_back(pool_.pages, sp, plan);
    committed = true;

    pool_.set_slot_pos(slot, t_entry, stream_);
    slot_meta_[slot].draft_synced = false;
    if (drafter_) drafter_->reset_slot(slot);
    if (banned_reentry_token >= 0) {
      auto& banned = slot_meta_[slot].params.banned;
      bool present = false;
      for (int i = 0; i < banned.count; ++i) {
        if (banned.ids[i] == banned_reentry_token) {
          present = true;
          break;
        }
      }
      if (!present && banned.count < head::BannedTokens::kMax) {
        banned.ids[banned.count++] = banned_reentry_token;
      }
    }

    CowSnapBackSlotResult res;
    res.slot = slot;
    res.t_entry = t_entry;
    res.pages_reclaimed = reclaimed;
    res.parent_kv_bytes_copied = 0;
    res.banned_token = banned_reentry_token;
    return res;
  }

  CowForkGeneratorStats cow_fork_stats() const override {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto& acct = pool_.pages.cow_accounting();
    CowForkGeneratorStats out;
    out.supported = true;
    out.cow_forks_total = acct.cow_forks_total;
    out.parent_pages_shared = acct.cow_parent_pages_shared;
    out.parent_kv_bytes_copied_on_fork = acct.cow_parent_bytes_copied_on_fork;
    out.private_pages_allocated = acct.cow_private_pages_allocated;
    out.snapbacks_total = acct.cow_snapbacks_total;
    out.pages_reclaimed_total = acct.cow_pages_reclaimed_on_snapback + acct.cow_pages_reclaimed_on_prune;
    return out;
  }

  GenerateStats generate(std::span<const std::int32_t> prompt, int max_new_tokens, const Sampling& sampling,
                         std::span<const std::int32_t> stop_ids,
                         const std::function<bool(std::span<const std::int32_t>)>& on_tokens) override {
    return generate(Prompt{prompt, {}}, max_new_tokens, sampling, stop_ids, on_tokens, PrefillCallback{});
  }

  GenerateStats generate(const Prompt& full_prompt, int max_new_tokens, const Sampling& sampling,
                         std::span<const std::int32_t> stop_ids,
                         const std::function<bool(std::span<const std::int32_t>)>& on_tokens) override {
    return generate(full_prompt, max_new_tokens, sampling, stop_ids, on_tokens, PrefillCallback{});
  }

  GenerateStats generate(const Prompt& full_prompt, int max_new_tokens, const Sampling& sampling,
                         std::span<const std::int32_t> stop_ids,
                         const std::function<bool(std::span<const std::int32_t>)>& on_tokens,
                         const PrefillCallback& on_prefill) override {
    return generate_from_slots(full_prompt, max_new_tokens, sampling, stop_ids, on_tokens, on_prefill);
  }

  bool supports_embeddings() const override { return true; }
  int embedding_dim() const override { return HIDDEN; }
  int num_tap_layers() const override { return prefiller_ ? prefiller_->num_visits() : NUM_VISITS; }
  bool has_platos_key() const override { return platos_key_gpu_ != nullptr; }
  int platos_key_out_dim() const override { return platos_key_gpu_ ? platos_key_gpu_->out_dim() : 0; }
  std::string platos_key_tap_spec() const override {
    return platos_key_gpu_ ? platos_key_gpu_->metadata().tap_spec : "";
  }
  std::shared_ptr<const PlatosKey> platos_key() const override {
    return platos_key_gpu_ ? platos_key_gpu_->key() : nullptr;
  }
  EmbeddingResult embed(const EmbeddingRequest& req) override {
    std::lock_guard<std::mutex> lock(mutex_);
    // Stateless zero-KV embedding prefill: never allocates a batch slot or touches pool_/prefix_cache_.
    return prefiller_->embed(req, options_.max_ctx, platos_key_gpu_.get());
  }

 private:
  struct SlotMeta {
    head::SamplingParams params{};
    head::SamplerRng rng{};
    std::vector<std::int32_t> forced;
    std::size_t forced_idx = 0;
    int max_pos = 0;
    std::shared_ptr<TokenMasker> logit_masker;
    int remaining_emissions = 0;
    bool draft_synced = false;
    bool want_logprobs = false;
    int top_logprobs = 0;
    std::function<void(TokenLogprob)> on_logprob;
    std::vector<std::int32_t> banned_vec;
  };

  void emit_slot_logprob(const float* dev_logits, std::int32_t chosen, const SlotMeta& meta, bool mask_applied) {
    if (!meta.want_logprobs || !meta.on_logprob) return;
    if (logprob_host_.size() < static_cast<std::size_t>(UNPADDED_VOCAB)) {
      logprob_host_.resize(static_cast<std::size_t>(UNPADDED_VOCAB));
    }
    CUDA_CHECK(cudaMemcpy(logprob_host_.data(), dev_logits,
                          static_cast<std::size_t>(UNPADDED_VOCAB) * sizeof(float), cudaMemcpyDeviceToHost));
    const std::size_t words = (std::size_t(UNPADDED_VOCAB) + 31u) / 32u;
    const std::span<const std::uint32_t> mask_span =
        mask_applied ? std::span<const std::uint32_t>(mask_host_.data(), words) : std::span<const std::uint32_t>{};
    meta.on_logprob(compute_token_logprob(
        std::span<const float>(logprob_host_.data(), static_cast<std::size_t>(UNPADDED_VOCAB)), chosen,
        meta.top_logprobs, meta.banned_vec, mask_span));
  }

  const float* apply_slot_mask(const float* row_logits, const std::shared_ptr<TokenMasker>& masker,
                               bool* applied_out = nullptr) {
    if (applied_out) *applied_out = false;
    if (!masker || !masker->is_active()) return row_logits;
    const std::size_t words = (std::size_t(UNPADDED_VOCAB) + 31u) / 32u;
    if (mask_host_.size() < words) mask_host_.resize(words);
    std::fill(mask_host_.begin(), mask_host_.begin() + std::ptrdiff_t(words), 0u);
    if (!masker->fill_mask(mask_host_.data(), words)) return row_logits;
    if (!mask_dev_.p || mask_dev_.bytes < words * sizeof(std::uint32_t)) {
      mask_dev_ = DeviceBuffer(words * sizeof(std::uint32_t));
    }
    if (!masked_logits_.p || masked_logits_.bytes < prefill_logits_.bytes) {
      masked_logits_ = DeviceBuffer(prefill_logits_.bytes);
    }
    CUDA_CHECK(cudaMemcpyAsync(mask_dev_.p, mask_host_.data(), words * sizeof(std::uint32_t),
                               cudaMemcpyHostToDevice, stream_));
    head::apply_bitmask(row_logits, static_cast<const std::uint32_t*>(mask_dev_.p), UNPADDED_VOCAB,
                        static_cast<float*>(masked_logits_.p), stream_);
    if (applied_out) *applied_out = true;
    return static_cast<const float*>(masked_logits_.p);
  }

  int effective_max_new(int prompt_tokens, int max_new_tokens, const Sampling& sampling) const {
    int eff = std::max(0, max_new_tokens);
    if (!sampling.forced.empty()) eff = std::min(eff, int(sampling.forced.size()));
    const int room = std::max(0, options_.max_ctx - prompt_tokens);
    return std::min(eff, room);
  }

  int active_reserved_growth_pages() const {
    int reserved = 0;
    for (int s = 0; s < options_.max_batch; ++s) {
      if (!pool_.slot_in_use[s]) continue;
      const int max_pages = (slot_meta_[s].max_pos + bk::kPageSize - 1) / bk::kPageSize;
      const int cur_pages = int(pool_.slot_pages[s].size());
      if (max_pages > cur_pages) reserved += (max_pages - cur_pages);
    }
    return reserved;
  }

  StateIdentity build_identity(const Prompt& prompt) const {
    StateIdentity id{};
    id.model_sha256 = model_sha256_;
    id.act_dtype = INGINE_ACT_FP16 ? 1u : 0u;
    id.dense_fp8 = options_.dense_fp8;
    id.kv_format = options_.kv_fp8 ? 1u : 0u;
    id.kv_cache_mode = static_cast<std::uint32_t>(options_.kv_cache_mode);
    id.loop_passes = options_.loop_passes;
    id.max_ctx = options_.max_ctx;
    id.prefill_chunk = prefill_chunk_;
    id.spec_enabled = options_.spec;
    id.cache_namespace = prompt.cache_namespace;
    return id;
  }

  std::uint64_t restore_recurrent_state(int s, const PrefixCheckpointGpu& gpu) {
    std::uint64_t bytes = 0;
    const int r = gpu.ring_rows;
    const std::size_t ring_visit_pitch = std::size_t(WINDOW) * KV_DIM * sizeof(ActT);
    const std::size_t ring_row_width = std::size_t(r) * KV_DIM * sizeof(ActT);
    ActT* dst_kr = pool_.slot_k_ring_host[std::size_t(s)];
    ActT* dst_vr = pool_.slot_v_ring_host[std::size_t(s)];
    std::int64_t* dst_rp = static_cast<std::int64_t*>(pool_.ring_pos.p) + std::size_t(s) * pool_.ring_pos_slot_stride;

    if (r < WINDOW) {
      CUDA_CHECK(cudaMemsetAsync(dst_rp, 0xff, pool_.ring_pos_slot_stride * sizeof(std::int64_t), stream_));
    }
    if (r > 0) {
      CUDA_CHECK(cudaMemcpy2DAsync(dst_kr, ring_visit_pitch, gpu.k_ring.p, ring_row_width, ring_row_width,
                                   NUM_SLIDING_VISITS, cudaMemcpyDeviceToDevice, stream_));
      CUDA_CHECK(cudaMemcpy2DAsync(dst_vr, ring_visit_pitch, gpu.v_ring.p, ring_row_width, ring_row_width,
                                   NUM_SLIDING_VISITS, cudaMemcpyDeviceToDevice, stream_));
      const std::size_t rp_pitch = std::size_t(WINDOW) * sizeof(std::int64_t);
      const std::size_t rp_width = std::size_t(r) * sizeof(std::int64_t);
      CUDA_CHECK(cudaMemcpy2DAsync(dst_rp, rp_pitch, gpu.ring_pos.p, rp_width, rp_width, NUM_SLIDING_VISITS,
                                   cudaMemcpyDeviceToDevice, stream_));
      bytes += gpu.k_ring.bytes + gpu.v_ring.bytes + gpu.ring_pos.bytes;
    }

    const std::size_t conv_kv_bytes = pool_.conv_kv_slot_stride * sizeof(float);
    const std::size_t conv_h_bytes = pool_.conv_h_slot_stride * sizeof(float);
    CUDA_CHECK(cudaMemcpyAsync(static_cast<float*>(pool_.conv_k.p) + std::size_t(s) * pool_.conv_kv_slot_stride,
                               gpu.conv_k.p, conv_kv_bytes, cudaMemcpyDeviceToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(static_cast<float*>(pool_.conv_v.p) + std::size_t(s) * pool_.conv_kv_slot_stride,
                               gpu.conv_v.p, conv_kv_bytes, cudaMemcpyDeviceToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(static_cast<float*>(pool_.conv_attn.p) + std::size_t(s) * pool_.conv_h_slot_stride,
                               gpu.conv_attn.p, conv_h_bytes, cudaMemcpyDeviceToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(static_cast<float*>(pool_.conv_mlp.p) + std::size_t(s) * pool_.conv_h_slot_stride,
                               gpu.conv_mlp.p, conv_h_bytes, cudaMemcpyDeviceToDevice, stream_));
    bytes += 2 * conv_kv_bytes + 2 * conv_h_bytes;
    if (pool_.thermal_heat.p && pool_.thermal_max_pages > 0) {
      float* dst_heat =
          static_cast<float*>(pool_.thermal_heat.p) + std::size_t(s) * std::size_t(pool_.thermal_max_pages);
      const int copy_pages =
          (gpu.thermal_heat.p && gpu.thermal_pages > 0) ? std::min(gpu.thermal_pages, pool_.thermal_max_pages) : 0;
      if (copy_pages > 0) {
        const std::size_t copy_bytes = std::size_t(copy_pages) * sizeof(float);
        CUDA_CHECK(cudaMemcpyAsync(dst_heat, gpu.thermal_heat.p, copy_bytes, cudaMemcpyDeviceToDevice, stream_));
        bytes += copy_bytes;
      }
      if (copy_pages < pool_.thermal_max_pages) {
        const std::size_t tail_bytes = std::size_t(pool_.thermal_max_pages - copy_pages) * sizeof(float);
        CUDA_CHECK(cudaMemsetAsync(dst_heat + copy_pages, 0, tail_bytes, stream_));
      }
    }
    return bytes;
  }

  int snapshot_and_publish(int s, const StateIdentity& identity, std::span<const std::int32_t> prefix_tokens,
                           bool is_root) {
    const int L = int(prefix_tokens.size());
    if (L <= 0 || prefix_cache_.vram_budget_bytes() == 0) return 0;
    if (prefix_cache_.touch_exact(identity, prefix_tokens)) return 0;

    const int F = L / bk::kPageSize;
    const int tail = L % bk::kPageSize;
    const int ring_rows = std::min(L, WINDOW);
    const std::size_t es = pool_.kv_fp8 ? 1 : 2;
    const std::size_t ring_bytes = std::size_t(NUM_SLIDING_VISITS) * std::size_t(ring_rows) * KV_DIM * sizeof(ActT);
    const std::size_t rp_bytes = std::size_t(NUM_SLIDING_VISITS) * std::size_t(ring_rows) * sizeof(std::int64_t);
    const std::size_t conv_kv_bytes = pool_.conv_kv_slot_stride * sizeof(float);
    const std::size_t conv_h_bytes = pool_.conv_h_slot_stride * sizeof(float);
    const std::size_t tail_bytes = tail > 0 ? (std::size_t(NUM_FULL_VISITS) * std::size_t(tail) * KV_DIM * es) : 0;
    const std::size_t logits_bytes = prefill_logits_.bytes;
    const std::size_t draft_bytes = drafter_ ? drafter_->estimate_checkpoint_bytes(L) : 0;
    const int thermal_pages =
        (pool_.thermal_heat.p && pool_.thermal_max_pages > 0)
            ? std::min(pool_.thermal_max_pages, (L + kd::THERMAL_PAGE - 1) / kd::THERMAL_PAGE)
            : 0;
    const std::size_t thermal_bytes = std::size_t(thermal_pages) * sizeof(float);
    const std::size_t total_private_bytes =
        2 * ring_bytes + rp_bytes + 2 * conv_kv_bytes + 2 * conv_h_bytes + 2 * tail_bytes + logits_bytes +
        draft_bytes + thermal_bytes;
    if (total_private_bytes > prefix_cache_.vram_budget_bytes()) return 0;

    int evicted = prefix_cache_.ensure_private_vram(pool_.pages, total_private_bytes);
    if (prefix_cache_.stats().vram_used_bytes + total_private_bytes > prefix_cache_.vram_budget_bytes()) {
      return evicted;
    }

    try {
      BatchPrefixEntry<PrefixCheckpointGpu> entry;
      entry.identity = identity;
      entry.tokens.assign(prefix_tokens.begin(), prefix_tokens.end());
      entry.committed_pages.assign(pool_.slot_pages[s].begin(), pool_.slot_pages[s].begin() + F);
      entry.tail_tokens = tail;
      entry.private_vram_bytes = total_private_bytes;
      entry.is_root = is_root;

      PrefixCheckpointGpu& gpu = entry.payload;
      gpu.ring_rows = ring_rows;
      gpu.k_ring = DeviceBuffer(ring_bytes);
      gpu.v_ring = DeviceBuffer(ring_bytes);
      gpu.ring_pos = DeviceBuffer(rp_bytes);
      gpu.conv_k = DeviceBuffer(conv_kv_bytes);
      gpu.conv_v = DeviceBuffer(conv_kv_bytes);
      gpu.conv_attn = DeviceBuffer(conv_h_bytes);
      gpu.conv_mlp = DeviceBuffer(conv_h_bytes);
      if (tail > 0) {
        gpu.tail_k = DeviceBuffer(tail_bytes);
        gpu.tail_v = DeviceBuffer(tail_bytes);
      }
      gpu.logits = DeviceBuffer(logits_bytes);
      gpu.thermal_pages = thermal_pages;
      if (thermal_bytes > 0) {
        gpu.thermal_heat = DeviceBuffer(thermal_bytes);
      }

      const std::size_t ring_visit_pitch = std::size_t(WINDOW) * KV_DIM * sizeof(ActT);
      const std::size_t ring_row_width = std::size_t(ring_rows) * KV_DIM * sizeof(ActT);
      const ActT* src_kr = pool_.slot_k_ring_host[std::size_t(s)];
      const ActT* src_vr = pool_.slot_v_ring_host[std::size_t(s)];
      const std::int64_t* src_rp =
          static_cast<const std::int64_t*>(pool_.ring_pos.p) + std::size_t(s) * pool_.ring_pos_slot_stride;
      CUDA_CHECK(cudaMemcpy2DAsync(gpu.k_ring.p, ring_row_width, src_kr, ring_visit_pitch, ring_row_width,
                                   NUM_SLIDING_VISITS, cudaMemcpyDeviceToDevice, stream_));
      CUDA_CHECK(cudaMemcpy2DAsync(gpu.v_ring.p, ring_row_width, src_vr, ring_visit_pitch, ring_row_width,
                                   NUM_SLIDING_VISITS, cudaMemcpyDeviceToDevice, stream_));
      const std::size_t rp_pitch = std::size_t(WINDOW) * sizeof(std::int64_t);
      const std::size_t rp_width = std::size_t(ring_rows) * sizeof(std::int64_t);
      CUDA_CHECK(cudaMemcpy2DAsync(gpu.ring_pos.p, rp_width, src_rp, rp_pitch, rp_width, NUM_SLIDING_VISITS,
                                   cudaMemcpyDeviceToDevice, stream_));
      CUDA_CHECK(cudaMemcpyAsync(gpu.conv_k.p,
                                 static_cast<const float*>(pool_.conv_k.p) + std::size_t(s) * pool_.conv_kv_slot_stride,
                                 conv_kv_bytes, cudaMemcpyDeviceToDevice, stream_));
      CUDA_CHECK(cudaMemcpyAsync(gpu.conv_v.p,
                                 static_cast<const float*>(pool_.conv_v.p) + std::size_t(s) * pool_.conv_kv_slot_stride,
                                 conv_kv_bytes, cudaMemcpyDeviceToDevice, stream_));
      CUDA_CHECK(cudaMemcpyAsync(
          gpu.conv_attn.p, static_cast<const float*>(pool_.conv_attn.p) + std::size_t(s) * pool_.conv_h_slot_stride,
          conv_h_bytes, cudaMemcpyDeviceToDevice, stream_));
      CUDA_CHECK(cudaMemcpyAsync(gpu.conv_mlp.p,
                                 static_cast<const float*>(pool_.conv_mlp.p) + std::size_t(s) * pool_.conv_h_slot_stride,
                                 conv_h_bytes, cudaMemcpyDeviceToDevice, stream_));
      if (tail > 0) {
        bk::copy_tail_kv_from_pool_page(pool_.k_full_pool.p, pool_.v_full_pool.p, pool_.slot_pages[s][std::size_t(F)],
                                        tail, pool_.kv_fp8, gpu.tail_k.p, gpu.tail_v.p, stream_);
      }
      CUDA_CHECK(cudaMemcpyAsync(gpu.logits.p, prefill_logits_.p, logits_bytes, cudaMemcpyDeviceToDevice, stream_));
      if (thermal_bytes > 0) {
        const float* src_heat =
            static_cast<const float*>(pool_.thermal_heat.p) + std::size_t(s) * std::size_t(pool_.thermal_max_pages);
        CUDA_CHECK(cudaMemcpyAsync(gpu.thermal_heat.p, src_heat, thermal_bytes, cudaMemcpyDeviceToDevice, stream_));
      }
      if (drafter_) {
        gpu.has_draft = true;
        (void)drafter_->save_slot_checkpoint(s, L, gpu.draft);
      }
      // Synchronize stream before publishing committed pages & snapshot buffers into shared cache.
      CUDA_CHECK(cudaStreamSynchronize(stream_));

      prefix_cache_.record_d2d_park(total_private_bytes);
      auto [published, pub_evicted] = prefix_cache_.publish(pool_.pages, std::move(entry));
      (void)published;
      evicted += pub_evicted;
    } catch (...) {
      // Graceful fallback under VRAM pressure: release cached entries, never fail live request.
      cudaGetLastError();
      evicted += prefix_cache_.clear(pool_.pages, true);
    }
    return evicted;
  }

  void init() {
    if (options_.mtp_max_concurrency < 0) throw std::invalid_argument("--mtp-max-concurrency must be >= 0");
    prefill_chunk_ = std::min(options_.prefill_chunk, options_.max_ctx);
    if (prefill_chunk_ < 1) throw std::invalid_argument("prefill_chunk must be positive");

    const std::optional<std::size_t> vram_limit_bytes =
        options_.vram_limit_mb > 0 ? std::optional<std::size_t>(std::size_t(options_.vram_limit_mb) << 20)
                                   : std::nullopt;
    auto remaining_lease_opt = [&]() -> std::optional<std::size_t> {
      if (!vram_limit_bytes.has_value()) return std::nullopt;
      std::size_t free_b = 0, total_b = 0;
      CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
      const std::size_t used_since_entry = free_at_entry_ > free_b ? (free_at_entry_ - free_b) : 0;
      const std::size_t rem = *vram_limit_bytes > used_since_entry ? (*vram_limit_bytes - used_since_entry) : 0;
      return std::min(free_b, rem);
    };
    auto effective_free_bytes = [&]() -> std::size_t {
      const auto rem = remaining_lease_opt();
      if (rem.has_value()) return *rem;
      std::size_t free_b = 0, total_b = 0;
      CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
      return free_b;
    };
    auto enforce_lease_now = [&](const char* phase) {
      if (!vram_limit_bytes.has_value()) return;
      std::size_t free_b = 0, total_b = 0;
      CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
      const std::size_t used_since_entry = free_at_entry_ > free_b ? (free_at_entry_ - free_b) : 0;
      if (used_since_entry > *vram_limit_bytes) {
        throw std::runtime_error(std::string("BatchGenerator: VRAM lease cap exceeded after ") + phase + " (used " +
                                 std::to_string(used_since_entry >> 20) + " MiB > cap " +
                                 std::to_string(*vram_limit_bytes >> 20) + " MiB)");
      }
    };
    enforce_lease_now("weights");

    {
      bool any_exl3_w13 = false;
      for (int l = 0; l < LAYERS; ++l) any_exl3_w13 |= is_exl3(weights_.expert_formats[l]);
      const bool dense_wscratch = weights_.dense_fp8 || weights_.attn_q5_k || weights_.dense_q8;
      const bool expert_cache = (weights_.expert_cache != nullptr) || (weights_.paged_experts != nullptr);
      const int split_max = prefill_attn_split_max_for_env(expert_cache, prefill_chunk_);
      const std::size_t est_prefill = estimate_prefiller_peak_bytes(
          prefill_chunk_, UNPADDED_VOCAB, options_.max_batch, dense_wscratch, any_exl3_w13, expert_cache, split_max);
      const VramLeaseCheck chk = check_vram_lease_fit(remaining_lease_opt(), est_prefill);
      if (!chk.ok) {
        throw std::runtime_error("BatchGenerator: VRAM lease cap exceeded before Prefiller allocation (peak_need=" +
                                 std::to_string(chk.planned_bytes >> 20) + " MiB, remaining=" +
                                 std::to_string(chk.remaining_bytes >> 20) + " MiB)");
      }
    }
    if (options_.vision) vision_ = std::make_unique<VisionEncoder>(options_.model_dir, stream_);
    prefiller_ = std::make_unique<Prefiller>(weights_, ablation_, prefill_chunk_, stream_);
    if (!options_.platos_key.empty()) {
      platos_key_gpu_ = PlatosKeyGpu::load(options_.platos_key, options_.platos_key_metadata, HIDDEN, stream_);
      platos_key_gpu_->key()->validate_binding(model_id(), model_family(), HIDDEN, prefiller_->num_visits());
    }
    chunk_tokens_ = DeviceBuffer(std::size_t(prefill_chunk_) * sizeof(std::int32_t));
    prefill_logits_ = DeviceBuffer(std::size_t(UNPADDED_VOCAB) * sizeof(float));
    sampled_dev_ = DeviceBuffer(std::size_t(options_.max_batch) * sizeof(std::int32_t));

    // Pin model identity digest over config.json + optional ablation file (fail-closed across models/ablations).
    std::array<std::uint8_t, 64> id_buf{};
    const auto cfg_h = sha256_file_or_zero(options_.model_dir / "config.json");
    std::memcpy(id_buf.data(), cfg_h.data(), 32);
    if (!options_.ablation.empty()) {
      const auto abl_h = sha256_file_or_zero(options_.ablation);
      std::memcpy(id_buf.data() + 32, abl_h.data(), 32);
    }
    model_sha256_ = sha256_bytes(id_buf.data(), id_buf.size());
    {
      int active_dev = 0;
      CUDA_CHECK(cudaGetDevice(&active_dev));
      const hal::DeviceCaps dev_caps = hal::query_device_caps(active_dev);
      backend_name_ = hal::backend_name(dev_caps.backend);
      device_arch_ = dev_caps.arch_name;
      content_sha256_ = compute_runtime_content_sha256(weights_.content_sha256, options_.ablation, ablation_.active);
    }
    enforce_lease_now("weights+prefiller");

    // Size and allocate BatchDrafter BEFORE BatchStatePool page reservation so VRAM headroom is exact.
    max_verify_width_ = 1;
    std::size_t decoder_reserve_bytes =
        BatchDecoder::estimate_bytes(options_.max_batch, 1, options_.dense_fp8, false);
    if (options_.spec) {
      const auto rem_lease = remaining_lease_opt();
      const std::size_t free_b = effective_free_bytes();
      const int draft_ctx_est = choose_draft_ctx_for_free_bytes(options_.max_batch, options_.max_ctx, free_b);
      std::size_t mtp_raw_bytes = std::size_t(640) << 20;
      int mtp_inter = 9216;
      const std::filesystem::path mtp_path = options_.model_dir / "mtp.safetensors";
      if (std::filesystem::exists(mtp_path)) {
        SafetensorsFile mtp_hdr(mtp_path);
        mtp_raw_bytes = std::size_t(mtp_hdr.file_size() - mtp_hdr.data_offset());
        mtp_inter = int(mtp_hdr.at("layers.0.mlp.gate_proj.weight").shape.at(0));
      }
      const DrafterVramPeakEstimate d_est = estimate_drafter_peak_bytes(
          mtp_raw_bytes, mtp_inter, options_.max_batch, draft_ctx_est, weights_.unembed.rows(),
          BatchDrafter::SHORTLIST_ROWS, 8, weights_.unembed.fp8());
      const std::size_t prefill_taps_bytes = std::size_t(prefill_chunk_) * NUM_TAPS * H * sizeof(ActT);

      BatchPoolSizingInput pool_probe{};
      pool_probe.max_batch = options_.max_batch;
      pool_probe.max_ctx = options_.max_ctx;
      pool_probe.kv_fp8 = options_.kv_fp8;
      pool_probe.max_kv_tokens = options_.max_kv_tokens;
      pool_probe.free_bytes = free_b;
      pool_probe.vram_budget_bytes = rem_lease;
      pool_probe.prefix_cache = options_.prefix_cache;
      pool_probe.park_mb = options_.park_mb;
      pool_probe.page_size = bk::kPageSize;
      pool_probe.window = WINDOW;
      pool_probe.conv_k = CONV_K;
      pool_probe.num_visits = NUM_VISITS;
      pool_probe.num_full_visits = NUM_FULL_VISITS;
      pool_probe.num_sliding_visits = NUM_SLIDING_VISITS;
      pool_probe.kv_dim = KV_DIM;
      pool_probe.hidden = HIDDEN;
      pool_probe.act_bytes = sizeof(ActT);

      const int tb = effective_draft_thermal_budget(options_);
      const std::size_t thermal_bytes = estimate_batch_thermal_bytes(options_.max_batch, options_.max_ctx, tb);
      max_verify_width_ = choose_batch_verify_width(
          pool_probe, d_est.steady_bytes + prefill_taps_bytes + thermal_bytes, [&](int cand_w) {
            return BatchDecoder::estimate_bytes(options_.max_batch, cand_w, options_.dense_fp8, true);
          });
      drafter_ = std::make_unique<BatchDrafter>(options_.model_dir, weights_, options_.max_batch, options_.max_ctx,
                                                max_verify_width_, stream_, BatchDrafter::SHORTLIST_ROWS,
                                                remaining_lease_opt());
      if (tb > 0) {
        pool_.init_thermal(options_.max_batch, options_.max_ctx);
        drafter_->set_thermal_config(tb, static_cast<const float*>(pool_.thermal_heat.p), pool_.thermal_max_pages);
      }
      prefill_taps_ = DeviceBuffer(prefill_taps_bytes);
      decoder_reserve_bytes =
          BatchDecoder::estimate_bytes(options_.max_batch, max_verify_width_, options_.dense_fp8, true);
      enforce_lease_now("BatchDrafter");
    }

    pool_.init(options_.max_batch, options_.max_ctx, options_.kv_fp8, options_.max_kv_tokens, decoder_reserve_bytes,
               remaining_lease_opt(), options_.prefix_cache, options_.park_mb);
    enforce_lease_now("BatchStatePool");
    slot_meta_.resize(options_.max_batch);

    {
      const VramLeaseCheck chk = check_vram_lease_fit(remaining_lease_opt(), decoder_reserve_bytes);
      if (!chk.ok) {
        throw std::runtime_error("BatchGenerator: VRAM lease cap exceeded before BatchDecoder allocation (need " +
                                 std::to_string(chk.planned_bytes >> 20) + " MiB, remaining " +
                                 std::to_string(chk.remaining_bytes >> 20) + " MiB)");
      }
    }
    decoder_ = std::make_unique<BatchDecoder>(weights_, ablation_, pool_, options_.max_batch, max_verify_width_,
                                              drafter_ != nullptr, vram_limit_bytes, free_at_entry_);
    decoder_->capture_buckets(stream_);
    CUDA_CHECK(cudaEventCreate(&restore_ev_start_));
    CUDA_CHECK(cudaEventCreate(&restore_ev_stop_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    enforce_lease_now("BatchDecoder+graphs");

    // Size private recurrent/tail/logits VRAM budget for prefix checkpoints while reserving headroom for lazy
    // verify CUDA graphs so neither runtime checkpoints nor lazy graph capture can ever exceed the lease.
    const std::size_t lazy_graph_reserve = std::size_t(drafter_ ? 256 : 64) << 20;
    if (!options_.prefix_cache || options_.park_mb == 0) {
      prefix_cache_.set_vram_budget(0);
    } else if (options_.park_mb > 0) {
      const std::size_t cap = std::size_t(options_.park_mb) << 20;
      const VramLeaseCheck chk = check_vram_lease_fit(remaining_lease_opt(), cap + lazy_graph_reserve);
      if (!chk.ok) {
        throw std::runtime_error("BatchGenerator: explicit --park-mb=" + std::to_string(options_.park_mb) +
                                 " + lazy graph reserve exceeds remaining VRAM lease (" +
                                 std::to_string(chk.remaining_bytes >> 20) + " MiB)");
      }
      prefix_cache_.set_vram_budget(cap);
    } else {
      const std::size_t free_b = effective_free_bytes();
      const std::size_t reserve = std::max(lazy_graph_reserve, std::min<std::size_t>(std::size_t(1024) << 20, free_b / 4));
      const std::size_t avail = free_b > reserve ? free_b - reserve : 0;
      const std::size_t auto_cap = std::min<std::size_t>(std::size_t(2048) << 20, avail / 2);
      prefix_cache_.set_vram_budget(auto_cap);
    }
  }

  int check_images(const Prompt& prompt) const {
    if (!prompt.images.empty() && !vision_) {
      throw std::invalid_argument("the prompt has images but the vision tower is not loaded (RuntimeOptions::vision)");
    }
    const std::int64_t n = std::int64_t(prompt.ids.size());
    std::int64_t end = 0, tokens = 0;
    for (const PromptImage& image : prompt.images) {
      if (!image.rgb || image.height < 1 || image.width < 1 ||
          image.rgb->size() != std::size_t(image.height) * std::size_t(image.width) * 3) {
        throw std::invalid_argument("a prompt image has no pixels or pixels of another size");
      }
      if (image.pos < end || std::int64_t(image.pos) + image.tokens() > n) {
        throw std::invalid_argument("the prompt's images overlap, are out of order or lie outside the prompt");
      }
      end = std::int64_t(image.pos) + image.tokens();
      tokens += image.tokens();
    }
    const std::int64_t negative =
        std::count_if(prompt.ids.begin(), prompt.ids.end(), [](std::int32_t id) { return id < 0; });
    bool covered = negative == tokens;
    for (const PromptImage& image : prompt.images) {
      for (int k = 0; covered && k < image.tokens(); ++k) covered = prompt.ids[std::size_t(image.pos + k)] < 0;
    }
    if (!covered) throw std::invalid_argument("negative token ids of the prompt are not exactly its image tokens");
    return int(tokens);
  }

 public:
  bool copy_last_prefill_logits(std::vector<float>& out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!last_prefill_logits_valid_ || !prefill_logits_.p) return false;
    out.resize(UNPADDED_VOCAB);
    CUDA_CHECK(cudaMemcpy(out.data(), prefill_logits_.p, std::size_t(UNPADDED_VOCAB) * sizeof(float),
                          cudaMemcpyDeviceToHost));
    return true;
  }

  bool copy_last_step_logits(int lane_idx, std::vector<float>& out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (lane_idx < 0 || lane_idx >= last_step_batch_ || !decoder_ || !decoder_->last_logits()) return false;
    out.resize(UNPADDED_VOCAB);
    CUDA_CHECK(cudaMemcpy(out.data(), decoder_->last_logits() + std::size_t(lane_idx) * UNPADDED_VOCAB,
                          std::size_t(UNPADDED_VOCAB) * sizeof(float), cudaMemcpyDeviceToHost));
    return true;
  }

  bool copy_slot_thermal_heat(int slot, std::vector<float>& out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (slot < 0 || slot >= options_.max_batch || !pool_.thermal_heat.p || pool_.thermal_max_pages <= 0) return false;
    out.resize(std::size_t(pool_.thermal_max_pages));
    if (stream_) CUDA_CHECK(cudaStreamSynchronize(stream_));
    const float* src =
        static_cast<const float*>(pool_.thermal_heat.p) + std::size_t(slot) * std::size_t(pool_.thermal_max_pages);
    CUDA_CHECK(cudaMemcpy(out.data(), src, std::size_t(pool_.thermal_max_pages) * sizeof(float), cudaMemcpyDeviceToHost));
    return true;
  }

  bool copy_last_selected_pages(int lane_idx, std::vector<std::int32_t>& out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!drafter_) return false;
    return drafter_->copy_last_active_pages(lane_idx, out);
  }

 private:
  RuntimeOptions options_;
  cudaStream_t stream_ = nullptr;
  cudaEvent_t restore_ev_start_ = nullptr;
  cudaEvent_t restore_ev_stop_ = nullptr;
  Weights weights_;
  Ablation ablation_;
  std::array<std::uint8_t, 32> model_sha256_{};
  std::string backend_name_;
  std::string device_arch_;
  std::optional<std::string> content_sha256_;
  int prefill_chunk_ = 3072;
  int max_verify_width_ = 1;
  std::size_t free_at_entry_ = 0;
  std::unique_ptr<VisionEncoder> vision_;
  std::shared_ptr<const PlatosKeyGpu> platos_key_gpu_;
  std::unique_ptr<Prefiller> prefiller_;
  std::unique_ptr<BatchDrafter> drafter_;
  BatchStatePool pool_;
  BatchPrefixCache<PrefixCheckpointGpu> prefix_cache_;
  std::unique_ptr<BatchDecoder> decoder_;
  DeviceBuffer chunk_tokens_, prefill_logits_, prefill_taps_, sampled_dev_;
  DeviceBuffer masked_logits_, mask_dev_;
  std::vector<std::uint32_t> mask_host_;
  std::vector<float> logprob_host_;
  PinnedHostBuffer sampled_host_;
  std::vector<SlotMeta> slot_meta_;
  bool last_prefill_logits_valid_ = false;
  int last_step_batch_ = 0;
  std::atomic<std::uint64_t> mtp_spec_steps_{0};
  std::atomic<std::uint64_t> mtp_cutoff_bypass_steps_{0};
  mutable std::mutex mutex_;
};

}  // namespace

void set_batch_prefill_splits_for_test(std::vector<int> splits) {
  std::lock_guard<std::mutex> lock(g_test_splits_mu);
  g_test_prefill_splits = std::move(splits);
}

bool copy_batch_prefill_logits_for_test(const Generator& gen, std::vector<float>& out) {
  const auto* bg = dynamic_cast<const BatchGenerator*>(&gen);
  return bg ? bg->copy_last_prefill_logits(out) : false;
}

bool copy_batch_step_logits_for_test(const Generator& gen, int lane_idx, std::vector<float>& out) {
  const auto* bg = dynamic_cast<const BatchGenerator*>(&gen);
  return bg ? bg->copy_last_step_logits(lane_idx, out) : false;
}

bool copy_batch_slot_thermal_heat_for_test(const Generator& gen, int slot, std::vector<float>& out) {
  const auto* bg = dynamic_cast<const BatchGenerator*>(&gen);
  return bg ? bg->copy_slot_thermal_heat(slot, out) : false;
}

bool copy_batch_last_selected_pages_for_test(const Generator& gen, int lane_idx, std::vector<std::int32_t>& out) {
  const auto* bg = dynamic_cast<const BatchGenerator*>(&gen);
  return bg ? bg->copy_last_selected_pages(lane_idx, out) : false;
}

void set_batch_spec_trace_hook_for_test(BatchSpecTraceConfig cfg) {
  std::lock_guard<std::mutex> lock(g_spec_trace_mu);
  g_spec_trace_cfg = std::move(cfg);
}

void clear_batch_spec_trace_hook_for_test() {
  std::lock_guard<std::mutex> lock(g_spec_trace_mu);
  g_spec_trace_cfg = BatchSpecTraceConfig{};
}

std::unique_ptr<Generator> make_batch_generator(const RuntimeOptions& options) {
  return std::make_unique<BatchGenerator>(options);
}

std::unique_ptr<Generator> make_batch_generator(const RuntimeOptions& options, Weights weights, Ablation ablation) {
  return std::make_unique<BatchGenerator>(options, std::move(weights), std::move(ablation));
}

}  // namespace ingine::model
