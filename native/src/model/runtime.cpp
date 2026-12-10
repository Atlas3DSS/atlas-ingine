// Model runtime: weights + ablation + state + decoder, decode graphs per call width (engine.Engine._capture),
// state snapshots and speculative rollback (engine.Engine._snapshot/_restore/_rollback), pipelined width-1
// steps and the switch graphs of device-selected verify widths.
#include "model/runtime.h"

#include "core/device.h"
#include "core/hal.h"
#include "core/ops.h"
#include "kernels/draft/draft.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <stdexcept>

namespace ingine::model {
namespace {

constexpr int kMaxWidth = 8;
constexpr std::array<int, 3> kVerifyWidths = {2, 4, 8};

DeviceBuffer device_copy(const Tensor& t, cudaStream_t stream) {
  DeviceBuffer b(t.bytes());
  CUDA_CHECK(cudaMemcpyAsync(b.p, t.data, t.bytes(), cudaMemcpyDeviceToDevice, stream));
  return b;
}

// Carves consecutive 256-byte aligned pieces out of one allocation.
struct Carve {
  char* p;
  template <class T>
  T* take(std::size_t count) {
    T* r = reinterpret_cast<T*>(p);
    p += (count * sizeof(T) + 255) / 256 * 256;
    return r;
  }
};
constexpr std::size_t carved(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

std::size_t undo_bytes_for(const VisitPlan& plan) {
  return carved(std::size_t(plan.num_visits) * CONV_ROW_FLOATS * 4) +
         2 * carved(std::size_t(plan.num_sliding_visits) * KV_DIM * 2) +
         carved(std::size_t(plan.num_sliding_visits) * 8);
}

std::size_t backup_bytes_for(const VisitPlan& plan) {
  return 2 * carved(std::size_t(plan.num_visits) * 3 * KV_DIM * 4) +
         2 * carved(std::size_t(plan.num_visits) * 3 * HIDDEN * 4) +
         2 * carved(std::size_t(plan.num_sliding_visits) * kMaxWidth * KV_DIM * 2) +
         carved(std::size_t(plan.num_sliding_visits) * kMaxWidth * 8);
}

void validate_loop_passes_options(const RuntimeOptions& options, bool ablation_active = false) {
  options.ngram_draft.validate();
  if (options.loop_passes < 1 || options.loop_passes > MAX_PASSES) {
    throw std::invalid_argument("loop_passes must be in 1.." + std::to_string(MAX_PASSES));
  }
  if (options.loop_passes != PASSES) {
    if (options.spec) {
      throw std::invalid_argument("--loop-passes != 3 is not supported with --spec (DSpark drafter requires 3 passes)");
    }
    if (!options.ablation.empty() || ablation_active) {
      throw std::invalid_argument("--loop-passes != 3 is not supported with --ablation (48-visit ablation file)");
    }
    if (options.enable_persona_hooks) {
      throw std::invalid_argument("--loop-passes != 3 is not supported with persona hooks (fixed 48-visit hook ABI)");
    }
    if (options.max_batch > 1) {
      throw std::invalid_argument("--loop-passes != 3 currently requires --max-batch 1");
    }
    if (options.kv_cache_mode == KvCacheMode::LastFull) {
      throw std::invalid_argument("--loop-passes != 3 is not supported with --kv-cache-mode last_full");
    }
  }
  if (!std::isfinite(options.loopcd_omega) ||
      (options.loopcd_omega < 0.0f && options.loopcd_omega != -1.0f) || options.loopcd_omega > 4.0f) {
    throw std::invalid_argument("--loopcd-omega must be finite and in [0.0, 4.0]");
  }
  if (options.loopcd_mode != LoopCdMode::Off) {
    if (options.loop_passes < 2) {
      throw std::invalid_argument("--loopcd requires --loop-passes >= 2 (need earlier pass h_{L-1} to contrast with h_L)");
    }
    if (options.max_batch > 1) {
      throw std::invalid_argument("--loopcd currently requires --max-batch 1");
    }
    if (options.kv_cache_mode == KvCacheMode::LastFull) {
      throw std::invalid_argument("--loopcd requires --kv-cache-mode per_pass");
    }
    if (options.loopcd_mode == LoopCdMode::Hidden && (!options.ablation.empty() || ablation_active)) {
      throw std::invalid_argument("--loopcd hidden cannot be combined with --ablation");
    }
#if INGINE_TP_SIZE > 1
    throw std::invalid_argument("--loopcd currently requires TP=1");
#endif
  }
  if (options.expert_swaps < 0) {
    throw std::invalid_argument("--expert-swaps must be >= 0");
  }
  if (options.expert_swaps > 0) {
    if (options.enable_paged_experts) {
      throw std::invalid_argument("--expert-swaps cannot be combined with --enable-paged-experts");
    }
    if (options.offload_vram_mb <= 0) {
      throw std::invalid_argument("--expert-swaps > 0 requires --offload-vram-mb > 0 or --atlas-6g");
    }
    if (options.offload_mode == "uva") {
      throw std::invalid_argument(
          "--expert-swaps > 0 is not supported with --offload-mode uva (use auto or dma-lru)");
    }
  }
  if (options.enable_paged_experts) {
    if (options.paged_experts_slots != 0 &&
        (options.paged_experts_slots < TOP_K || options.paged_experts_slots > EXPERTS)) {
      throw std::invalid_argument("--paged-experts-slots must be 0 (auto) or in [" + std::to_string(TOP_K) + ", " +
                                  std::to_string(EXPERTS) + "]");
    }
    if (options.paged_experts_max_precopy < 0 || options.paged_experts_max_precopy > EXPERTS) {
      throw std::invalid_argument("--paged-experts-max-precopy must be in [0, " + std::to_string(EXPERTS) + "]");
    }
    if (!std::isfinite(options.paged_experts_precopy_margin) || options.paged_experts_precopy_margin < 0.0f) {
      throw std::invalid_argument("--paged-experts-precopy-margin must be finite and >= 0.0");
    }
    (void)parse_warm_atlas_domain(options.expert_warm_domain);
    if (options.spec || !options.dflash2_dir.empty()) {
      throw std::invalid_argument("--enable-paged-experts is not supported with --spec / --dflash2-dir yet");
    }
    if (options.max_batch > 1) {
      throw std::invalid_argument("--enable-paged-experts currently requires --max-batch 1");
    }
#if INGINE_TP_SIZE > 1
    throw std::invalid_argument("--enable-paged-experts currently requires TP=1");
#endif
  }
  if (options.attn_requant != AttnRequantMode::Off) {
    if (options.max_batch > 1) {
      throw std::invalid_argument("--attn-requant q5_k currently requires --max-batch 1");
    }
#if INGINE_TP_SIZE > 1
    throw std::invalid_argument("--attn-requant q5_k currently requires TP=1");
#endif
  }
}

}  // namespace

GraphExec::~GraphExec() {
  if (exec_) cudaGraphExecDestroy(exec_);
}

GraphExec& GraphExec::operator=(GraphExec&& o) noexcept {
  if (this != &o) {
    if (exec_) cudaGraphExecDestroy(exec_);
    exec_ = o.exec_;
    o.exec_ = nullptr;
  }
  return *this;
}

void GraphExec::launch(cudaStream_t stream) const {
  if (!exec_) throw std::logic_error("GraphExec::launch: empty graph");
  CUDA_CHECK(cudaGraphLaunch(exec_, stream));
}

Runtime::Runtime(const RuntimeOptions& options) : options_(options) {
  if (options.max_ctx < 16) throw std::invalid_argument("max_ctx must be at least 16");
  if (options_.kv_cache_mode == KvCacheMode::LastFull && options_.spec) {
    throw std::invalid_argument("--kv-cache-mode last_full cannot be combined with --spec (B=1 non-spec control)");
  }
  validate_loop_passes_options(options_);
  if (options_.kv_paged || options_.kv_vram_mb > 0) {
    options_.kv_paged = true;
    options_.kv_q4 = true;
    options_.kv_fp8 = false;
    if (options_.kv_vram_mb <= 0) {
      options_.kv_vram_mb = options_.offload_vram_mb > 0 ? 256 : 1536;
    }
  }
  if (options_.offload_vram_mb > 0 && options_.prefill_chunk > 1024) {
    options_.prefill_chunk = 1024;  // aliased Prefiller phase arena fits 1024-token chunks (~315 MB) inside 6 GB caps
  }
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
  OffloadConfig offload;
  offload.vram_mb = options_.offload_vram_mb;
  offload.ram_mb = options_.offload_ram_mb;
  offload.mode = options_.offload_mode;
  offload.ranking = options_.expert_ranking;
  offload.dump_router_stats = options_.dump_router_stats;
  offload.max_ctx = options_.max_ctx;
  offload.prefill_chunk = options_.prefill_chunk;
  offload.kv_fp8 = options_.kv_fp8;
  offload.kv_q4 = options_.kv_q4;
  offload.kv_last_full = (options_.kv_cache_mode == KvCacheMode::LastFull);
  offload.spec = options_.spec;
  offload.dflash2_thermal =
      options_.spec && !options_.dflash2_dir.empty() && effective_draft_thermal_budget(options_) > 0;
  offload.kv_vram_mb = options_.kv_paged ? options_.kv_vram_mb : 0;
  offload.loop_passes = options_.loop_passes;
  offload.loop_bf16 = options_.loop_bf16;
  offload.attn_requant = options_.attn_requant;
  offload.expert_swaps = options_.expert_swaps;
  offload.enable_paged_experts = options_.enable_paged_experts;
  offload.paged_experts_slots = options_.paged_experts_slots;
  offload.paged_experts_precopy = options_.paged_experts_precopy;
  offload.paged_experts_max_precopy = options_.paged_experts_max_precopy;
  offload.paged_experts_precopy_margin = options_.paged_experts_precopy_margin;
  offload.expert_warm_atlas = options_.expert_warm_atlas;
  offload.expert_warm_domain = options_.expert_warm_domain;
  weights_ = load_weights(options_.model_dir, options_.dense_fp8, stream_, offload);
  ablation_ = load_ablation(options_.ablation);
  init();
}

Runtime::Runtime(const RuntimeOptions& options, Weights weights, Ablation ablation)
    : options_(options), weights_(std::move(weights)), ablation_(std::move(ablation)) {
  if (options.max_ctx < 16) throw std::invalid_argument("max_ctx must be at least 16");
  if (options_.kv_cache_mode == KvCacheMode::LastFull && options_.spec) {
    throw std::invalid_argument("--kv-cache-mode last_full cannot be combined with --spec (B=1 non-spec control)");
  }
  validate_loop_passes_options(options_, ablation_.active);
  // Decoder/Prefiller always dereference the ablation buffers (zeroed when inactive); materialize an
  // empty device ablation if the caller passed a default-constructed Ablation{}.
  if (!ablation_.active && (!ablation_.attn_dirs.data || !ablation_.attn_w.data || !ablation_.mlp_dirs.data ||
                            !ablation_.mlp_w.data)) {
    ablation_ = load_ablation({});
  }
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
  init();
}

void Runtime::init() {
  const RuntimeOptions& options = options_;
  PagedKvConfig pkv;
  if (options.kv_paged || options.kv_vram_mb > 0) {
    pkv.max_ctx = options.max_ctx;
    pkv.vram_mb = options.kv_vram_mb > 0 ? options.kv_vram_mb : (options.offload_vram_mb > 0 ? 256 : 1536);
    pkv.ram_mb = options.kv_ram_mb;
    pkv.prefill_chunk = options.prefill_chunk;
    pkv.swap_dir = options.kv_swap_dir;
  }
  state_ = make_state(options.max_ctx, options.kv_fp8, options.kv_q4, pkv,
                      options.kv_cache_mode == KvCacheMode::LastFull, options.loop_passes);
  if (options.spec && effective_draft_thermal_budget(options) > 0) {
    const int max_pages = (options.max_ctx + kernels::draft::THERMAL_PAGE - 1) / kernels::draft::THERMAL_PAGE;
    thermal_heat_ = DeviceBuffer(std::size_t(max_pages) * sizeof(float));
    thermal_heat_.fill(0);
    state_.thermal_heat = static_cast<float*>(thermal_heat_.p);
    state_.thermal_max_pages = max_pages;
  }
  const VisitPlan& plan = state_.plan;
  if (state_.paged_kv) {
    state_.paged_kv->ensure_decode_pages(0, kMaxWidth, stream_);
  }
  decoder_ = std::make_unique<Decoder>(weights_, ablation_, state_, true, options.loopcd_mode,
                                       effective_loopcd_omega(options.loopcd_mode, options.loopcd_omega));
  persona_rt_ = std::make_unique<PersonaRuntime>();
  pos_ = DeviceBuffer(sizeof(std::int64_t));
  pos_.fill(0);
  token_ = DeviceBuffer(kMaxWidth * sizeof(std::int64_t));
  token_.fill(0);
  CUDA_CHECK(cudaStreamCreateWithFlags(&capture_stream_, cudaStreamNonBlocking));
  for (cudaEvent_t& e : chain_done_) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  chain_host_ = MappedHostBuffer(2 * sizeof(std::int32_t));
  const std::size_t undo_bytes = undo_bytes_for(plan);
  for (int i = 0; i < 2; ++i) {
    undo_storage_[i] = DeviceBuffer(undo_bytes);
    Carve c{static_cast<char*>(undo_storage_[i].p)};
    undo_[i].conv = c.take<float>(std::size_t(plan.num_visits) * CONV_ROW_FLOATS);
    undo_[i].k = c.take<ActT>(std::size_t(plan.num_sliding_visits) * KV_DIM);
    undo_[i].v = c.take<ActT>(std::size_t(plan.num_sliding_visits) * KV_DIM);
    undo_[i].pos = c.take<std::int64_t>(std::size_t(plan.num_sliding_visits));
  }

  buffers_.emplace(1, make_buffers(1, options.loop_passes, options.loopcd_mode));
  history_[1] = false;
  const bool need_verify_widths =
      options.spec || (options.ngram_draft.enabled() && options.kv_cache_mode != KvCacheMode::LastFull &&
                       !options.enable_paged_experts);
  if (need_verify_widths) {
    std::vector<int> widths_to_build;
    if (options.spec) {
      widths_to_build.assign(kVerifyWidths.begin(), kVerifyWidths.end());
    }
    if (options.ngram_draft.enabled()) {
      // Exact widths {2..min(5, gamma+1)} avoid jumping from W=5 (k=4) to M=8 on every verify round.
      const int max_ng_w = std::min(kMaxWidth, options.ngram_draft.gamma + 1);
      for (int w = 2; w <= std::min(5, max_ng_w); ++w) {
        if (std::find(widths_to_build.begin(), widths_to_build.end(), w) == widths_to_build.end()) {
          widths_to_build.push_back(w);
        }
      }
      if (max_ng_w > 5 && std::find(widths_to_build.begin(), widths_to_build.end(), kMaxWidth) == widths_to_build.end()) {
        widths_to_build.push_back(kMaxWidth);
      }
      std::sort(widths_to_build.begin(), widths_to_build.end());
    }
    for (int w : widths_to_build) {
      buffers_.emplace(w, make_buffers(w, options.loop_passes, options.loopcd_mode));
      history_[w] = true;
      verify_widths_.push_back(w);
    }
    backup_storage_ = DeviceBuffer(backup_bytes_for(plan));
    Carve c{static_cast<char*>(backup_storage_.p)};
    for (int i = 0; i < 4; ++i) backup_.conv[i] = c.take<float>(std::size_t(plan.num_visits) * 3 * CONV_COLS[i]);
    backup_.k = c.take<ActT>(std::size_t(plan.num_sliding_visits) * kMaxWidth * KV_DIM);
    backup_.v = c.take<ActT>(std::size_t(plan.num_sliding_visits) * kMaxWidth * KV_DIM);
    backup_.pos = c.take<std::int64_t>(std::size_t(plan.num_sliding_visits) * kMaxWidth);
  }
  // every width reads its tokens from the shared buffer (set_inputs, chain_advance and the verify selector
  // write one place)
  for (auto& [m, b] : buffers_) b.token = rm(token_.p, DType::I64, {m});
  int active_dev = 0;
  CUDA_CHECK(cudaGetDevice(&active_dev));
  supports_conditional_graphs_ = hal::conditional_graphs_enabled(active_dev);
  const bool eager_offload = weights_.expert_cache && weights_.expert_cache->needs_host_dispatch();
  if (!eager_offload) {
    for (const auto& [m, history] : history_) capture(m, history);
    if (options_.enable_persona_hooks) {
      persona_rt_->upload_zero_table(stream_);
      for (const auto& [m, history] : history_) capture_hooked(m, history);
    }
  }
  CUDA_CHECK(cudaStreamSynchronize(stream_));
}

Runtime::~Runtime() {
  if (stream_) cudaStreamSynchronize(stream_);
  for (auto& [m, exec] : graphs_) cudaGraphExecDestroy(exec);
  graphs_.clear();
  for (auto& [m, exec] : hooked_graphs_) cudaGraphExecDestroy(exec);
  hooked_graphs_.clear();
  persona_rt_.reset();
  decoder_.reset();
  for (cudaEvent_t e : chain_done_)
    if (e) cudaEventDestroy(e);
  if (capture_stream_) cudaStreamDestroy(capture_stream_);
  if (stream_) cudaStreamDestroy(stream_);
}

bool Runtime::has_width(int m) const { return buffers_.count(m) != 0; }

std::span<const int> Runtime::verify_widths() const { return verify_widths_; }

bool Runtime::needs_eager_step() const noexcept {
  return (weights_.expert_cache && weights_.expert_cache->needs_host_dispatch()) ||
         (state_.paged_kv && state_.paged_kv->needs_streamed_decode());
}

bool Runtime::supports_conditional_graphs() const noexcept { return supports_conditional_graphs_; }

bool Runtime::has_verify_graph() const noexcept {
  return supports_conditional_graphs_ && !needs_eager_step();
}

Buffers& Runtime::buffers(int m) {
  auto it = buffers_.find(m);
  if (it == buffers_.end()) throw std::invalid_argument("no decode buffers for width " + std::to_string(m));
  return it->second;
}

StatePtrs Runtime::state_ptrs() const {
  StatePtrs p;
  p.conv[0] = ptr<float>(state_.conv_k);
  p.conv[1] = ptr<float>(state_.conv_v);
  p.conv[2] = ptr<float>(state_.conv_attn);
  p.conv[3] = ptr<float>(state_.conv_mlp);
  p.k_ring = ptr<ActT>(state_.k_ring);
  p.v_ring = ptr<ActT>(state_.v_ring);
  p.ring_pos = ptr<std::int64_t>(state_.ring_pos);
  p.num_visits = state_.plan.num_visits;
  p.num_sliding_visits = state_.plan.num_sliding_visits;
  return p;
}

void Runtime::capture(int m, bool history) {
  // warm up so the pointer tables and kernel attributes are set outside capture; the scratch writes to the
  // conv states and ring positions are undone afterwards (the cache rows it wrote are never valid)
  const Snapshot saved = snapshot();
  Buffers& b = buffers(m);
  for (int i = 0; i < 2; ++i) decoder_->decode(b, pos(), history, stream_);
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  cudaGraph_t graph = nullptr;
  CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
  try {
    decoder_->decode(b, pos(), history, stream_);
  } catch (...) {
    cudaStreamEndCapture(stream_, &graph);
    if (graph) cudaGraphDestroy(graph);
    throw;
  }
  CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
  cudaGraphExec_t exec = nullptr;
  const cudaError_t err = cudaGraphInstantiate(&exec, graph, 0);
  cudaGraphDestroy(graph);
  CUDA_CHECK(err);
  CUDA_CHECK(cudaGraphUpload(exec, stream_));
  graphs_[m] = exec;
  restore(saved);
  if (weights_.paged_experts) weights_.paged_experts->reset_to_initial_residency(stream_);
  CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Runtime::capture_hooked(int m, bool history) {
  const Snapshot saved = snapshot();
  Buffers& b = buffers(m);
  const auto* tbl = persona_rt_->device_table();
  for (int i = 0; i < 2; ++i) decoder_->decode(b, pos(), history, stream_, tbl);
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  cudaGraph_t graph = nullptr;
  CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
  try {
    decoder_->decode(b, pos(), history, stream_, tbl);
  } catch (...) {
    cudaStreamEndCapture(stream_, &graph);
    if (graph) cudaGraphDestroy(graph);
    throw;
  }
  CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
  cudaGraphExec_t exec = nullptr;
  const cudaError_t err = cudaGraphInstantiate(&exec, graph, 0);
  cudaGraphDestroy(graph);
  CUDA_CHECK(err);
  CUDA_CHECK(cudaGraphUpload(exec, stream_));
  hooked_graphs_[m] = exec;
  restore(saved);
  if (weights_.paged_experts) weights_.paged_experts->reset_to_initial_residency(stream_);
  CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Runtime::ensure_hooked_graphs() {
  if (!hooked_graphs_.empty()) return;
  if ((weights_.expert_cache && weights_.expert_cache->needs_host_dispatch()) ||
      (state_.paged_kv && state_.paged_kv->needs_streamed_decode())) {
    return;
  }
  // Losslessly preserve live state, pos_, token_, and full-attention rows [0..kMaxWidth) so lazy capture
  // mid-session cannot corrupt any cached or parked conversation.
  DeviceBuffer saved_ckpt(checkpoint_bytes());
  DeviceBuffer saved_full;
  if (!state_.paged_kv) saved_full = DeviceBuffer(full_rows_bytes(kMaxWidth));
  DeviceBuffer saved_pos(pos_.bytes);
  DeviceBuffer saved_tok(token_.bytes);
  save_checkpoint(saved_ckpt.p);
  if (saved_full.p) save_full_rows(saved_full.p, kMaxWidth);
  CUDA_CHECK(cudaMemcpyAsync(saved_pos.p, pos_.p, pos_.bytes, cudaMemcpyDeviceToDevice, stream_));
  CUDA_CHECK(cudaMemcpyAsync(saved_tok.p, token_.p, token_.bytes, cudaMemcpyDeviceToDevice, stream_));
  CUDA_CHECK(cudaMemsetAsync(pos_.p, 0, pos_.bytes, stream_));
  CUDA_CHECK(cudaMemsetAsync(token_.p, 0, token_.bytes, stream_));
  persona_rt_->upload_zero_table(stream_);
  for (const auto& [m, history] : history_) capture_hooked(m, history);
  restore_checkpoint(saved_ckpt.p);
  if (saved_full.p) restore_full_rows(saved_full.p, kMaxWidth);
  CUDA_CHECK(cudaMemcpyAsync(pos_.p, saved_pos.p, pos_.bytes, cudaMemcpyDeviceToDevice, stream_));
  CUDA_CHECK(cudaMemcpyAsync(token_.p, saved_tok.p, token_.bytes, cudaMemcpyDeviceToDevice, stream_));
  CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Runtime::set_persona(const persona::PersonaProfile* profile, const PersonaTapConfig& taps) {
  const bool want_active = (profile != nullptr && !profile->is_unhooked()) || !taps.empty();
  if (want_active && options_.loop_passes != PASSES) {
    throw std::invalid_argument("--loop-passes != 3 is not supported with active persona hooks");
  }
  if (want_active && hooked_graphs_.empty()) ensure_hooked_graphs();
  persona_rt_->configure(profile, taps, stream_);
}

void Runtime::set_inputs(std::span<const std::int32_t> tokens, int position) {
  const int m = int(tokens.size());
  buffers(m);  // the width must exist
  ops::validate_token_ids_i32(tokens.data(), m, VOCAB);
  if (state_.paged_kv) state_.paged_kv->ensure_decode_pages(position, m, stream_);
  set_step_inputs(tokens.data(), m, position, this->tokens(), pos(), stream_);
}

const float* Runtime::run_step(int m) {
  if ((weights_.expert_cache && weights_.expert_cache->needs_host_dispatch()) ||
      (state_.paged_kv && state_.paged_kv->needs_streamed_decode())) {
    return run_step_eager(m);
  }
  const auto& map = hooked_active() ? hooked_graphs_ : graphs_;
  auto it = map.find(m);
  if (it == map.end()) throw std::invalid_argument("no decode graph for width " + std::to_string(m));
  CUDA_CHECK(cudaGraphLaunch(it->second, stream_));
  return static_cast<const float*>(buffers(m).logits.data);
}

const float* Runtime::run_step_eager(int m, std::int64_t full_active_offset) {
  Buffers& b = buffers(m);
  decoder_->decode(b, pos(), history_.at(m), stream_, active_hooks(), full_active_offset);
  return static_cast<const float*>(b.logits.data);
}

const float* Runtime::decode_logits(std::int32_t token, int position) {
  const std::int32_t t[1] = {token};
  set_inputs(t, position);
  return run_step(1);
}

void Runtime::chain_advance(const std::int32_t* sampled, int position) {
  const int k = position & 1;
  if (state_.paged_kv) state_.paged_kv->ensure_decode_pages(position, 1, stream_);
  model::chain_advance(sampled, tokens(), pos(), position, static_cast<std::int32_t*>(chain_host_.device_ptr()) + k,
                       state_ptrs(), undo_[k], stream_);
  CUDA_CHECK(cudaEventRecord(chain_done_[k], stream_));
}

std::int32_t Runtime::chain_token(int position) {
  const int k = position & 1;
  CUDA_CHECK(cudaEventSynchronize(chain_done_[k]));
  return static_cast<const volatile std::int32_t*>(chain_host_.data())[k];
}

void Runtime::chain_undo(int position) { model::chain_undo(state_ptrs(), undo_[position & 1], position, stream_); }

Runtime::Snapshot Runtime::snapshot() {
  Snapshot s;
  for (const Tensor* t : {&state_.ring_pos, &state_.conv_k, &state_.conv_v, &state_.conv_attn, &state_.conv_mlp})
    s.tensors.push_back(device_copy(*t, stream_));
  return s;
}

void Runtime::restore(const Snapshot& snap) {
  const Tensor* ts[5] = {&state_.ring_pos, &state_.conv_k, &state_.conv_v, &state_.conv_attn, &state_.conv_mlp};
  for (int i = 0; i < 5; ++i)
    CUDA_CHECK(cudaMemcpyAsync(ts[i]->data, snap.tensors[i].p, ts[i]->bytes(), cudaMemcpyDeviceToDevice, stream_));
}

namespace {
// the state tensors a prompt checkpoint holds, in checkpoint order
std::array<const Tensor*, 7> checkpoint_tensors(const State& st) {
  return {&st.k_ring, &st.v_ring, &st.ring_pos, &st.conv_k, &st.conv_v, &st.conv_attn, &st.conv_mlp};
}
}  // namespace

std::size_t Runtime::checkpoint_bytes() const {
  std::size_t n = 0;
  for (const Tensor* t : checkpoint_tensors(state_)) n += carved(t->bytes());
  if (thermal_heat_.bytes > 0) n += carved(thermal_heat_.bytes);
  return n;
}

std::size_t Runtime::save_checkpoint(void* dst) {
  char* p = static_cast<char*>(dst);
  std::size_t copied = 0;
  for (const Tensor* t : checkpoint_tensors(state_)) {
    CUDA_CHECK(cudaMemcpyAsync(p, t->data, t->bytes(), cudaMemcpyDefault, stream_));
    copied += t->bytes();
    p += carved(t->bytes());
  }
  if (thermal_heat_.bytes > 0) {
    CUDA_CHECK(cudaMemcpyAsync(p, thermal_heat_.p, thermal_heat_.bytes, cudaMemcpyDefault, stream_));
    copied += thermal_heat_.bytes;
    p += carved(thermal_heat_.bytes);
  }
  return copied;
}

std::size_t Runtime::restore_checkpoint(const void* src) {
  const char* p = static_cast<const char*>(src);
  std::size_t copied = 0;
  for (const Tensor* t : checkpoint_tensors(state_)) {
    CUDA_CHECK(cudaMemcpyAsync(t->data, p, t->bytes(), cudaMemcpyDefault, stream_));
    copied += t->bytes();
    p += carved(t->bytes());
  }
  if (thermal_heat_.bytes > 0) {
    CUDA_CHECK(cudaMemcpyAsync(thermal_heat_.p, p, thermal_heat_.bytes, cudaMemcpyDefault, stream_));
    copied += thermal_heat_.bytes;
    p += carved(thermal_heat_.bytes);
  }
  return copied;
}

std::size_t Runtime::full_rows_bytes(int n) const {
  if (n < 0 || n > options_.max_ctx)
    throw std::invalid_argument("full_rows_bytes: n = " + std::to_string(n) + " outside [0, max_ctx = " +
                                std::to_string(options_.max_ctx) + "]");
  const int nfull = state_.num_full_slots();
  const std::size_t row = state_.k_full.bytes() / std::size_t(nfull) / std::size_t(options_.max_ctx);
  return 2 * std::size_t(nfull) * row * std::size_t(n);
}

// Copy active full slots (2+2*L in per_pass, 4 in last_full) of n positions packed contiguously (k slots, then v slots).
// Per-slot 1D copies avoid CUDA's 2 GiB cudaMemcpy2DAsync pitch ceiling at >=1M context lengths.
std::size_t Runtime::save_full_rows(void* dst, int n) {
  const int nfull = state_.num_full_slots();
  const std::size_t bytes = full_rows_bytes(n) / 2, width = bytes / std::size_t(nfull);
  if (n == 0) return 0;
  const std::size_t pitch = state_.k_full.bytes() / std::size_t(nfull);
  char* p = static_cast<char*>(dst);
  std::size_t copied = 0;
  for (const Tensor* t : {&state_.k_full, &state_.v_full}) {
    const char* src = static_cast<const char*>(t->data);
    for (int f = 0; f < nfull; ++f) {
      CUDA_CHECK(cudaMemcpyAsync(p + std::size_t(f) * width, src + std::size_t(f) * pitch, width, cudaMemcpyDefault,
                                 stream_));
      copied += width;
    }
    p += bytes;
  }
  return copied;
}

std::size_t Runtime::restore_full_rows(const void* src, int n) {
  const int nfull = state_.num_full_slots();
  const std::size_t total = full_rows_bytes(n);
  const std::size_t bytes = total / 2, width = bytes / std::size_t(nfull);
  if (n == 0) return 0;
  const std::size_t pitch = state_.k_full.bytes() / std::size_t(nfull);
  const char* p = static_cast<const char*>(src);
  std::size_t copied = 0;
  for (const Tensor* t : {&state_.k_full, &state_.v_full}) {
    char* dst = static_cast<char*>(t->data);
    for (int f = 0; f < nfull; ++f) {
      CUDA_CHECK(cudaMemcpyAsync(dst + std::size_t(f) * pitch, p + std::size_t(f) * width, width, cudaMemcpyDefault,
                                 stream_));
      copied += width;
    }
    p += bytes;
  }
  return copied;
}

void Runtime::save_verify(int P, int m) {
  if (verify_widths_.empty()) throw std::logic_error("save_verify needs the speculative widths (options.spec)");
  verify_save(state_ptrs(), backup_, nullptr, P, m, stream_);
}

void Runtime::rollback(int P, int commit, int m) {
  if (commit == m) return;
  if (commit < 1 || commit > m) throw std::invalid_argument("rollback: commit out of range");
  const Buffers& b = buffers(m);
  const float* hist[4] = {ptr<float>(b.hist_k), ptr<float>(b.hist_v), ptr<float>(b.hist_attn), ptr<float>(b.hist_mlp)};
  verify_rollback(state_ptrs(), backup_, hist, nullptr, P, nullptr, commit, m, stream_);
}

void Runtime::record_step(int m, cudaStream_t stream, bool hooked) {
  if (!graphs_.count(m)) throw std::invalid_argument("record_step: no decode graph for width " + std::to_string(m));
  decoder_->decode(buffers(m), pos(), history_.at(m), stream, hooked ? persona_rt_->device_table() : nullptr);
}

void Runtime::record_save_verify(int m, cudaStream_t stream) {
  if (verify_widths_.empty()) throw std::logic_error("record_save_verify needs the speculative widths (options.spec)");
  verify_save(state_ptrs(), backup_, pos(), 0, m, stream);
}

void Runtime::record_rollback(int m, const std::int32_t* accepted, cudaStream_t stream) {
  if (!history_.count(m) || !history_.at(m)) throw std::invalid_argument("record_rollback: width without history");
  const Buffers& b = buffers(m);
  const float* hist[4] = {ptr<float>(b.hist_k), ptr<float>(b.hist_v), ptr<float>(b.hist_attn), ptr<float>(b.hist_mlp)};
  verify_rollback(state_ptrs(), backup_, hist, pos(), 0, accepted, 0, m, stream);
}

namespace {

std::atomic<int> g_fail_next_switch_capture{int(cudaSuccess)};
std::atomic<std::uint64_t> g_switch_verify_launches{0};
std::atomic<std::uint64_t> g_switch_accept_launches{0};
std::atomic<std::uint64_t> g_eager_verify_launches{0};
std::atomic<std::uint64_t> g_eager_accept_launches{0};
std::atomic<std::uint64_t> g_switch_capture_fallbacks{0};

bool is_conditional_unsupported(cudaError_t err) noexcept {
  switch (err) {
    case cudaErrorNotSupported:
    case cudaErrorInsufficientDriver:
    case cudaErrorOperatingSystem:
#if defined(INGINE_BACKEND_CUDA) && INGINE_BACKEND_CUDA
    case cudaErrorNotPermitted:
    case cudaErrorCallRequiresNewerDriver:
    case cudaErrorUnsupportedPtxVersion:
#elif defined(INGINE_BACKEND_HIP) && INGINE_BACKEND_HIP
    case hipErrorInvalidKernelFile:
#endif
      return true;
    default:
      return false;
  }
}

struct SwitchCudaError {
  cudaError_t err = cudaSuccess;
  const char* what = "";
  bool from_switch_node = false;
};

void throw_if_switch_err(cudaError_t err, const char* what, bool from_switch_node = false) {
  if (err != cudaSuccess) throw SwitchCudaError{err, what, from_switch_node};
}

}  // namespace

bool is_conditional_switch_unsupported_error(cudaError_t err) noexcept {
  return is_conditional_unsupported(err);
}

void fail_next_switch_capture(cudaError_t err) noexcept {
  g_fail_next_switch_capture.store(int(err), std::memory_order_relaxed);
}

SpecExecutionCounters spec_execution_counters() noexcept {
  return SpecExecutionCounters{
      g_switch_verify_launches.load(std::memory_order_relaxed),
      g_switch_accept_launches.load(std::memory_order_relaxed),
      g_eager_verify_launches.load(std::memory_order_relaxed),
      g_eager_accept_launches.load(std::memory_order_relaxed),
      g_switch_capture_fallbacks.load(std::memory_order_relaxed),
  };
}

void reset_spec_execution_counters() noexcept {
  g_switch_verify_launches.store(0, std::memory_order_relaxed);
  g_switch_accept_launches.store(0, std::memory_order_relaxed);
  g_eager_verify_launches.store(0, std::memory_order_relaxed);
  g_eager_accept_launches.store(0, std::memory_order_relaxed);
  g_switch_capture_fallbacks.store(0, std::memory_order_relaxed);
}

void record_spec_execution(bool is_verify, bool used_switch) noexcept {
  if (is_verify) {
    if (used_switch) g_switch_verify_launches.fetch_add(1, std::memory_order_relaxed);
    else g_eager_verify_launches.fetch_add(1, std::memory_order_relaxed);
  } else {
    if (used_switch) g_switch_accept_launches.fetch_add(1, std::memory_order_relaxed);
    else g_eager_accept_launches.fetch_add(1, std::memory_order_relaxed);
  }
}

GraphExec Runtime::try_capture_switch(const std::function<cudaError_t(cudaStream_t, cudaGraphConditionalHandle)>& head,
                                      const std::function<void(cudaStream_t, int)>& branch) {
  if (!supports_conditional_graphs_) return GraphExec{};
  if (verify_widths_.empty()) throw std::logic_error("capture_switch needs the speculative widths (options.spec)");
#if !(defined(INGINE_BACKEND_CUDA) && INGINE_BACKEND_CUDA && defined(CUDART_VERSION) && CUDART_VERSION >= 12080)
  (void)head;
  (void)branch;
  supports_conditional_graphs_ = false;
  g_switch_capture_fallbacks.fetch_add(1, std::memory_order_relaxed);
  return GraphExec{};
#elif defined(INGINE_BACKEND_CUDA) && INGINE_BACKEND_CUDA && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
  const cudaStream_t s = capture_stream_;
  cudaGraph_t graph = nullptr;
  struct Owned {
    cudaGraph_t& g;
    ~Owned() {
      if (g) (void)cudaGraphDestroy(g);
    }
  } owned{graph};

  try {
    throw_if_switch_err(cudaGraphCreate(&graph, 0), "cudaGraphCreate");
    // run `body` captured into `g` (an exception ends the capture first)
    auto captured = [&](cudaGraph_t g, const std::function<void()>& body) {
      throw_if_switch_err(
          cudaStreamBeginCaptureToGraph(s, g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal),
          "cudaStreamBeginCaptureToGraph");
      try {
        body();
      } catch (...) {
        cudaGraph_t out = nullptr;
        (void)cudaStreamEndCapture(s, &out);
        throw;
      }
      cudaGraph_t out = nullptr;
      throw_if_switch_err(cudaStreamEndCapture(s, &out), "cudaStreamEndCapture");
    };

    cudaGraphConditionalHandle handle{};
    throw_if_switch_err(cudaGraphConditionalHandleCreate(&handle, graph, 0, 0),
                        "cudaGraphConditionalHandleCreate", /*from_switch_node=*/true);
    cudaGraph_t* bodies = nullptr;
    captured(graph, [&] {
      const cudaError_t head_err = head(s, handle);
      throw_if_switch_err(head_err, "switch head selector", /*from_switch_node=*/true);
      const cudaError_t injected = static_cast<cudaError_t>(g_fail_next_switch_capture.exchange(int(cudaSuccess)));
      if (injected != cudaSuccess) {
        throw_if_switch_err(injected, "injected switch capture error", /*from_switch_node=*/true);
      }
      cudaStreamCaptureStatus status;
      cudaGraph_t g = nullptr;
      const cudaGraphNode_t* deps = nullptr;
      std::size_t n = 0;
#if CUDART_VERSION >= 13000
      const cudaGraphEdgeData* edges = nullptr;
      throw_if_switch_err(cudaStreamGetCaptureInfo(s, &status, nullptr, &g, &deps, &edges, &n),
                          "cudaStreamGetCaptureInfo");
#else
      throw_if_switch_err(cudaStreamGetCaptureInfo(s, &status, nullptr, &g, &deps, &n),
                          "cudaStreamGetCaptureInfo");
#endif
      cudaGraphNodeParams p{};
      p.type = cudaGraphNodeTypeConditional;
      p.conditional.handle = handle;
      p.conditional.type = cudaGraphCondTypeSwitch;
      p.conditional.size = unsigned(verify_widths_.size());
      cudaGraphNode_t node = nullptr;
#if CUDART_VERSION >= 13000
      throw_if_switch_err(cudaGraphAddNode(&node, g, deps, edges, n, &p), "cudaGraphAddNode(SWITCH)",
                          /*from_switch_node=*/true);
      bodies = p.conditional.phGraph_out;
      throw_if_switch_err(
          cudaStreamUpdateCaptureDependencies(s, &node, nullptr, 1, cudaStreamSetCaptureDependencies),
          "cudaStreamUpdateCaptureDependencies");
#else
      throw_if_switch_err(cudaGraphAddNode(&node, g, deps, n, &p), "cudaGraphAddNode(SWITCH)",
                          /*from_switch_node=*/true);
      bodies = p.conditional.phGraph_out;
      throw_if_switch_err(cudaStreamUpdateCaptureDependencies(s, &node, 1, cudaStreamSetCaptureDependencies),
                          "cudaStreamUpdateCaptureDependencies");
#endif
    });
    for (std::size_t i = 0; i < verify_widths_.size(); ++i)
      captured(bodies[i], [&] { branch(s, verify_widths_[i]); });

    cudaGraphExec_t exec = nullptr;
    throw_if_switch_err(cudaGraphInstantiate(&exec, graph, 0), "cudaGraphInstantiate(SWITCH)",
                        /*from_switch_node=*/true);
    GraphExec result(exec);
    throw_if_switch_err(cudaGraphUpload(exec, stream_), "cudaGraphUpload(SWITCH)");
    return result;
  } catch (const SwitchCudaError& e) {
    (void)cudaGetLastError();
    if (is_conditional_unsupported(e.err) || (e.from_switch_node && e.err == cudaErrorInvalidValue)) {
      supports_conditional_graphs_ = false;
      g_switch_capture_fallbacks.fetch_add(1, std::memory_order_relaxed);
      return GraphExec{};
    }
    throw std::runtime_error(std::string(e.what) + ": " + cudaGetErrorName(e.err) + ": " + cudaGetErrorString(e.err));
  }
#endif
}

GraphExec Runtime::capture_switch(const std::function<cudaError_t(cudaStream_t, cudaGraphConditionalHandle)>& head,
                                  const std::function<void(cudaStream_t, int)>& branch) {
  GraphExec result = try_capture_switch(head, branch);
  if (!result) {
    throw std::runtime_error("capture_switch: conditional SWITCH CUDA graphs are disabled or unsupported");
  }
  return result;
}

}  // namespace ingine::model
