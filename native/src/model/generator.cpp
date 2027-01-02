// The Generator (engine.Engine): one resident model, one request at a time. Prefill runs in chunks through
// the Prefiller; plain decoding replays the width-1 graph per token, pipelined (each step's input token
// stays on the device, the host launches the next step before it reads the current token); with
// options.spec the speculative loop (SpecLoop) drafts with DSpark and verifies with the width-2/4/8 graphs.
//
// Prefix reuse hierarchy (all fail-closed on exact StateIdentity + exact token-ID match; disabled wholly
// when RuntimeOptions::prefix_cache == false):
//   1. Extend: live state is a strict prefix of the incoming prompt.
//   2. Checkpoint: last prefill's in-place device checkpoint is a prefix of the incoming prompt.
//   3. Parked (2-tier bounded LRU: Tier 0 VRAM `park_mb` + Tier 1 pinned host RAM `park_host_mb`):
//      longest exact prefix match across parked conversations and verified root-prefix checkpoints.
//      Root checkpoints (`is_root = true`) are captured at a verified token boundary `root_prefix_tokens`
//      during cold prefill and are never erased as "superseded" by longer child extensions.
//   4. Optional disk KV checkpoint resume (`kv_ckpt_resume` / `kv_ckpt_path`).
#include "ingine/generator.h"
#include "ingine/platos_key.h"

#if defined(INGINE_BACKEND_CUDA) && INGINE_BACKEND_CUDA
#include "backends/embedding_gemma2/eg2_cuda.h"
#include "backends/muse_glimmer/muse_glimmer_gpu.h"
#include "backends/qwen38/qwen38_dense_gpu.h"
#include "backends/qwen4exp/qwen4exp_gpu.h"
#include "model/deepseek/gpu_backend.h"
#include "glm5/glm5_runtime_backend.h"
#endif
#include "core/arena.h"
#include "core/device.h"
#include "core/gpu_compat.h"
#include "core/hal.h"
#include "core/host_memory.h"
#include "core/ops.h"
#include "ingine/model_backend.h"
#include "kernels/head/head.h"
#include "model/batch_engine.h"
#include "model/paged_expert_policy.h"
#include "model/tp_engine.h"
#include "model/drafter.h"
#include "model/kv_checkpoint.h"
#include "model/prefill.h"
#include "model/runtime.h"
#include "model/spec.h"
#include "model/thermal_kv_1021.h"
#include "model/vision.h"
#include "model/weights_gguf.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <list>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>

namespace ingine::model {
namespace {

namespace head = kernels::head;

double seconds_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

const RuntimeOptions& without_spec(const RuntimeOptions& options) {
  if (options.spec) throw std::invalid_argument("make_generator over given weights: spec needs the model directory");
  return options;
}

std::array<std::uint8_t, 32> compute_model_identity_sha(const RuntimeOptions& opt, const Weights& weights) {
  std::array<std::uint8_t, 128> buf{};
  if (weights.content_sha256.has_value()) {
    std::memcpy(buf.data(), weights.content_sha256->data(), 32);
  }
  const auto abl_sha = opt.ablation.empty() ? std::array<std::uint8_t, 32>{} : sha256_file_or_zero(opt.ablation);
  std::memcpy(buf.data() + 32, abl_sha.data(), 32);
  if (opt.dflash2_dir.empty()) {
    return sha256_bytes(buf.data(), 64);
  }
  const auto df2_cfg = sha256_file_or_zero(opt.dflash2_dir / "config.json");
  const auto df2_wt = sha256_file_or_zero(opt.dflash2_dir / "model.safetensors");
  std::memcpy(buf.data() + 64, df2_cfg.data(), 32);
  std::memcpy(buf.data() + 96, df2_wt.data(), 32);
  return sha256_bytes(buf.data(), buf.size());
}

// Verified media identity bound to exact position, dimensions, and full SHA-256 over RGB pixels.
struct VerifiedImageSpan {
  int pos = 0;
  int height = 0;
  int width = 0;
  int tokens = 0;
  std::array<std::uint8_t, 32> rgb_sha256{};
  bool operator==(const VerifiedImageSpan&) const = default;
};

std::vector<VerifiedImageSpan> build_verified_images(std::span<const PromptImage> images) {
  std::vector<VerifiedImageSpan> out;
  out.reserve(images.size());
  for (const PromptImage& img : images) {
    VerifiedImageSpan span;
    span.pos = img.pos;
    span.height = img.height;
    span.width = img.width;
    span.tokens = img.tokens();
    if (img.rgb && !img.rgb->empty()) {
      span.rgb_sha256 = sha256_bytes(img.rgb->data(), img.rgb->size());
    }
    out.push_back(span);
  }
  return out;
}

std::vector<VerifiedImageSpan> filter_images_in_prefix(const std::vector<VerifiedImageSpan>& imgs,
                                                       std::size_t prefix_len) {
  std::vector<VerifiedImageSpan> out;
  for (const VerifiedImageSpan& img : imgs) {
    if (std::size_t(img.pos) + std::size_t(img.tokens) <= prefix_len) out.push_back(img);
  }
  return out;
}

// True iff every image of `incoming` intersecting [0, prefix_len) lies wholly inside [0, prefix_len) and matches
// `cached` (exact position, geometry, and full RGB SHA-256).
bool images_match_prefix(const std::vector<VerifiedImageSpan>& cached, const std::vector<VerifiedImageSpan>& incoming,
                         std::size_t prefix_len) {
  std::size_t ci = 0;
  for (const VerifiedImageSpan& img : incoming) {
    if (std::size_t(img.pos) >= prefix_len) break;
    if (std::size_t(img.pos) + std::size_t(img.tokens) > prefix_len) return false;  // straddles boundary
    if (ci >= cached.size() || !(cached[ci] == img)) return false;
    ++ci;
  }
  return ci == cached.size();
}

inline float elastic_act_to_f32(ActT x) { return act::host_to_float(x); }

inline float elastic_fp8_to_f32(std::uint8_t b) { return ingine::gpu::e4m3fn_to_float_portable(b); }

inline std::uint8_t elastic_f32_to_fp8(float x) { return ingine::gpu::float_to_e4m3fn_sat_portable(x); }

void elastic_download_kv_rows_raw(const State& st, bool is_v, int fi, int row_start, int n_rows,
                                  std::vector<std::uint8_t>& raw_out) {
  const std::size_t row_b = st.full_row_bytes();
  raw_out.resize(std::size_t(n_rows) * row_b);
  if (n_rows <= 0) return;
  const void* base = is_v ? st.v_full_at(fi).data : st.k_full_at(fi).data;
  const auto* src = static_cast<const char*>(base) + std::size_t(row_start) * row_b;
  CUDA_CHECK(cudaMemcpy(raw_out.data(), src, raw_out.size(), cudaMemcpyDeviceToHost));
}

void elastic_dequant_raw_kv_to_f32(const std::vector<std::uint8_t>& raw, bool kv_fp8, int n_rows,
                                   std::vector<float>& out) {
  out.resize(std::size_t(n_rows) * KV_DIM);
  if (n_rows <= 0) return;
  if (kv_fp8) {
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = elastic_fp8_to_f32(raw[i]);
  } else {
    const auto* src = reinterpret_cast<const ActT*>(raw.data());
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = elastic_act_to_f32(src[i]);
  }
}

void elastic_upload_kv_rows_f32(State& st, bool is_v, int fi, int row_start, int n_rows, const float* src_f32,
                                cudaStream_t stream) {
  if (n_rows <= 0) return;
  void* base = is_v ? st.v_full_at(fi).data : st.k_full_at(fi).data;
  const std::size_t row_b = st.full_row_bytes();
  char* dst = static_cast<char*>(base) + std::size_t(row_start) * row_b;
  if (st.kv_fp8) {
    std::vector<std::uint8_t> raw(std::size_t(n_rows) * KV_DIM);
    for (std::size_t i = 0; i < raw.size(); ++i) raw[i] = elastic_f32_to_fp8(src_f32[i]);
    CUDA_CHECK(cudaMemcpyAsync(dst, raw.data(), raw.size(), cudaMemcpyHostToDevice, stream));
  } else {
    std::vector<ActT> raw(std::size_t(n_rows) * KV_DIM);
    for (std::size_t i = 0; i < raw.size(); ++i) raw[i] = act::host_from_float(src_f32[i]);
    CUDA_CHECK(cudaMemcpyAsync(dst, raw.data(), raw.size() * sizeof(ActT), cudaMemcpyHostToDevice, stream));
  }
}

struct ElasticPageScores {
  double attn_score = 0.0;
  double salience_score = 0.0;
};

// Pre-Position Thermal page scorer for Arm3 (streamed per visit & per micro-page so host scratch stays <= 4 MiB
// regardless of dense_max_ctx; Repulsor strictly OFF).
std::vector<ElasticPageScores> score_elastic_aging_pages_streamed(
    const State& st, int aging_begin, const std::array<std::vector<ActT>, NUM_FULL_VISITS>& obs_q, int n_pages,
    int mp) {
  std::vector<double> sum_attn(static_cast<std::size_t>(n_pages), 0.0);
  std::vector<double> sum_sal(static_cast<std::size_t>(n_pages), 0.0);
  std::vector<std::uint8_t> raw_k, raw_v;
  std::vector<float> f32_k, f32_v;
  std::vector<float> page_cent_k(static_cast<std::size_t>(n_pages) * KV_DIM);
  std::vector<double> page_v_norm(static_cast<std::size_t>(n_pages));

  for (int fi = 0; fi < NUM_FULL_VISITS; ++fi) {
    const auto& qh = obs_q[std::size_t(fi)];
    const int nq = int(qh.size()) / (HEADS * HEAD_DIM);
    std::array<float, KV_DIM> q_mean{};
    if (nq > 0) {
      std::array<double, KV_DIM> acc{};
      for (int t = 0; t < nq; ++t) {
        for (int h = 0; h < HEADS; ++h) {
          const int g = h / 3;
          for (int d = 0; d < HEAD_DIM; ++d) {
            acc[std::size_t(g * HEAD_DIM + d)] +=
                double(elastic_act_to_f32(qh[(std::size_t(t) * HEADS + h) * HEAD_DIM + d]));
          }
        }
      }
      const double inv = 1.0 / double(nq * 3);
      for (int c = 0; c < KV_DIM; ++c) q_mean[std::size_t(c)] = float(acc[std::size_t(c)] * inv);
    }

    std::array<double, KV_DIM> k_win_sum{};
    for (int p = 0; p < n_pages; ++p) {
      const int row0 = aging_begin + p * mp;
      elastic_download_kv_rows_raw(st, false, fi, row0, mp, raw_k);
      elastic_download_kv_rows_raw(st, true, fi, row0, mp, raw_v);
      elastic_dequant_raw_kv_to_f32(raw_k, st.kv_fp8, mp, f32_k);
      elastic_dequant_raw_kv_to_f32(raw_v, st.kv_fp8, mp, f32_v);

      std::array<double, KV_DIM> ck_acc{};
      double v_norm_acc = 0.0;
      for (int t = 0; t < mp; ++t) {
        const float* kr = f32_k.data() + std::size_t(t) * KV_DIM;
        const float* vr = f32_v.data() + std::size_t(t) * KV_DIM;
        double vn = 0.0;
        for (int c = 0; c < KV_DIM; ++c) {
          ck_acc[std::size_t(c)] += double(kr[c]);
          vn += double(vr[c]) * double(vr[c]);
        }
        v_norm_acc += std::sqrt(vn / double(KV_DIM));
      }
      float* ck_dst = page_cent_k.data() + std::size_t(p) * KV_DIM;
      for (int c = 0; c < KV_DIM; ++c) {
        k_win_sum[std::size_t(c)] += ck_acc[std::size_t(c)];
        ck_dst[c] = float(ck_acc[std::size_t(c)] / double(mp));
      }
      page_v_norm[std::size_t(p)] = v_norm_acc / double(mp);
    }

    const double inv_win = 1.0 / double(std::max(1, n_pages * mp));
    std::array<double, KV_DIM> k_win_mean{};
    for (int c = 0; c < KV_DIM; ++c) k_win_mean[std::size_t(c)] = k_win_sum[std::size_t(c)] * inv_win;

    for (int p = 0; p < n_pages; ++p) {
      const float* ck = page_cent_k.data() + std::size_t(p) * KV_DIM;
      double dot = 0.0, dev2 = 0.0;
      for (int c = 0; c < KV_DIM; ++c) {
        dot += double(q_mean[std::size_t(c)]) * double(ck[c]);
        const double diff = double(ck[c]) - k_win_mean[std::size_t(c)];
        dev2 += diff * diff;
      }
      sum_attn[std::size_t(p)] += std::exp(std::max(-20.0, std::min(20.0, dot * 0.0883883476 / 8.0)));
      sum_sal[std::size_t(p)] += std::sqrt(dev2 / double(KV_DIM)) * page_v_norm[std::size_t(p)];
    }
  }

  std::vector<ElasticPageScores> out(static_cast<std::size_t>(n_pages));
  for (int p = 0; p < n_pages; ++p) {
    out[std::size_t(p)] = {sum_attn[std::size_t(p)] / double(NUM_FULL_VISITS),
                           sum_sal[std::size_t(p)] / double(NUM_FULL_VISITS)};
  }
  return out;
}

std::string sha256_array_hex(const std::array<std::uint8_t, 32>& digest) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(64, '0');
  for (std::size_t i = 0; i < 32; ++i) {
    out[2 * i] = kHex[digest[i] >> 4];
    out[2 * i + 1] = kHex[digest[i] & 0x0f];
  }
  return out;
}

// Whether the zero-flag Arm3 elastic KV path applies to these options (single-GPU B=1 contiguous full-KV).
bool elastic_kv_configured(const RuntimeOptions& o) {
  return !o.strict_dense && !o.kv_paged && !o.kv_q4 && o.kv_cache_mode == KvCacheMode::PerPass &&
         o.loop_passes == PASSES && o.max_batch == 1 && o.device_ids.size() <= 1 &&
         o.max_ctx >= kElasticKvMinDenseCtx && o.elastic_max_ctx > o.max_ctx;
}

ElasticKvTuning elastic_tuning_of(const RuntimeOptions& o) {
  ElasticKvTuning t;
  t.vram_max_tokens = o.elastic_vram_max_tokens;
  t.vram_target_tokens = o.elastic_vram_target_tokens;
  t.nvme_spill = !o.elastic_nvme_spill_file.empty();
  t.ram_q4_cap_bytes = t.nvme_spill ? (std::uint64_t(std::max(0, o.elastic_ram_q4_cap_gib)) << 30) : 0ULL;
  return t;
}

// Elastic tuning (explicit window, Tier-3 spill) is validated at startup, before any weights are loaded, so a
// bad window or an unusable spill file stops the process instead of failing the first long request. Returns
// its argument; a no-op when no tuning is set.
const RuntimeOptions& checked_elastic_tuning(const RuntimeOptions& o) {
  const ElasticKvTuning tuning = elastic_tuning_of(o);
  const bool q_tail_given = (o.elastic_q_tail_tokens != 0);
  const bool ret_given = o.elastic_retrieval.any_set();
  if (tuning.vram_max_tokens == 0 && tuning.vram_target_tokens == 0 && !tuning.nvme_spill && !q_tail_given &&
      !ret_given) {
    return o;
  }
  if (!elastic_kv_configured(o)) {
    throw std::invalid_argument(
        "--vram-max-tokens/--vram-target-tokens/--nvme-spill-file/--elastic-q-tail/--elastic-v3-preset/--v3-* "
        "need the Arm3 elastic KV path, which this configuration disables (--strict-dense, --kv-paged, --kv-q4, "
        "batching, multi-GPU, a non-default KV cache mode or loop passes, --max-ctx < " +
        std::to_string(kElasticKvMinDenseCtx) + ", or --max-ctx >= " + std::to_string(o.elastic_max_ctx) +
        "; --max-ctx sizes the Tier-1 dense GPU window, so pass e.g. --max-ctx 65536 to enable Thermal KV spill "
        "up to " + std::to_string(o.elastic_max_ctx) + " tokens)");
  }
  if (std::string e = validate_elastic_q_tail_tokens(q_tail_given, o.elastic_q_tail_tokens); !e.empty()) {
    throw std::invalid_argument(e);
  }
  if (std::string e = validate_elastic_retrieval_config(o.elastic_retrieval); !e.empty()) {
    throw std::invalid_argument(e);
  }
  if (std::string e = validate_elastic_window_for_dense_ctx(o.max_ctx, o.prefill_chunk, tuning); !e.empty()) {
    throw std::invalid_argument(e);
  }
  if (tuning.nvme_spill) {
    if (o.elastic_ram_q4_cap_gib < 0) throw std::invalid_argument("--ram-q4-cap-gib must be >= 0");
    std::string err;
    if (!thermal1021::probe_nvme_spill_path(o.elastic_nvme_spill_file.string(), &err)) {
      throw std::runtime_error("--nvme-spill-file: " + err);
    }
  }
  return o;
}

class EngineGenerator final : public Generator {
 public:
  explicit EngineGenerator(const RuntimeOptions& options)
      : EngineGenerator(options, std::make_unique<Runtime>(checked_elastic_tuning(options)),
                        /*file_backed_runtime=*/true) {}
  EngineGenerator(const RuntimeOptions& options, Weights weights, Ablation ablation)
      : EngineGenerator(without_spec(options),
                        std::make_unique<Runtime>(checked_elastic_tuning(options), std::move(weights),
                                                  std::move(ablation)),
                        /*file_backed_runtime=*/false) {}

  std::string model_id() const override {
    return options_.ablation.empty() ? "inkling-2-mini" : "inkling-2-mini-abliterated";
  }

  int max_model_len() const override {
    return elastic_enabled_ ? std::max(options_.max_ctx, options_.elastic_max_ctx) : options_.max_ctx;
  }

  bool elastic_kv_enabled() const override { return elastic_enabled_; }
  int dense_max_model_len() const override { return options_.max_ctx; }

  ElasticKvAdmission check_kv_admission(int prompt_tokens, int max_new_tokens = 1) const override {
    const int reserve =
        !rt_.verify_widths().empty() ? *std::max_element(rt_.verify_widths().begin(), rt_.verify_widths().end()) : 0;
    const std::uint64_t live_avail = detect_available_host_ram_bytes();
    const std::uint64_t cap_bytes =
        options_.elastic_host_ram_cap_gib > 0 ? (std::uint64_t(options_.elastic_host_ram_cap_gib) << 30) : 0ULL;
    // Preserve zero headroom even when an explicit cap is configured (never mask an exhausted cgroup limit).
    const std::uint64_t avail = (cap_bytes > 0) ? std::min(live_avail, cap_bytes) : live_avail;
    return evaluate_elastic_kv_admission(prompt_tokens, options_.max_ctx, options_.elastic_max_ctx,
                                         options_.strict_dense, elastic_enabled_, avail, reserve,
                                         options_.prefill_chunk, max_new_tokens, rt_.state().kv_fp8,
                                         elastic_tuning());
  }

  ElasticKvTuning elastic_tuning() const { return elastic_tuning_of(options_); }

  std::optional<ElasticKvTelemetry> elastic_kv_telemetry() const override {
    std::lock_guard<std::mutex> lk(elastic_telemetry_mu_);
    return elastic_telemetry_;
  }

  bool supports_images() const override { return vision_ != nullptr; }
  bool supports_embeddings() const override { return true; }
  bool supports_kv_rollback() const override { return false; }
  bool supports_ngram_draft() const override { return drafter_ != nullptr || !rt_.verify_widths().empty(); }
  bool handles_loop_guard_internally() const override { return true; }
  int embedding_dim() const override { return HIDDEN; }
  int num_tap_layers() const override { return prefiller_.num_visits(); }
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
    // Stateless zero-KV embedding prefill: never reads or writes rt_.state(), checkpoint_, or parked_.
    return prefiller_.embed(req, options_.max_ctx, platos_key_gpu_.get());
  }

  PrefixCacheStats cache_stats() const override {
    std::lock_guard<std::mutex> lock(mutex_);
    return cache_stats_locked();
  }

  KvCacheMode kv_cache_mode() const override { return options_.kv_cache_mode; }

  std::vector<KvCacheMode> supported_kv_cache_modes() const override {
    if (options_.spec || options_.loop_passes != PASSES || options_.loopcd_mode != LoopCdMode::Off) {
      return {KvCacheMode::PerPass};
    }
    return {KvCacheMode::PerPass, KvCacheMode::LastFull};
  }

  int loop_passes() const override { return options_.loop_passes; }
  LoopCdMode loopcd_mode() const override { return options_.loopcd_mode; }
  NgramDraftPolicy ngram_draft_policy() const override { return options_.ngram_draft.policy; }
  AttnRequantMode attn_requant_mode() const override { return options_.attn_requant; }
  std::string backend_name() const override { return backend_name_; }
  std::string device_arch() const override { return device_arch_; }
  std::optional<std::string> content_sha256() const override { return content_sha256_; }

  std::string offload_summary() const override {
    std::string out;
    if (rt_.weights().paged_experts) out = rt_.weights().paged_experts->summary(rt_.stream());
    else if (rt_.weights().expert_cache) out = rt_.weights().expert_cache->summary();
    if (rt_.state().paged_kv) {
      if (!out.empty()) out += "\n";
      out += rt_.state().paged_kv->summary();
    }
    const PrefixCacheStats cs = cache_stats();
    if (cs.vram_budget_bytes > 0 || cs.host_budget_bytes > 0) {
      char buf[512];
      std::snprintf(
          buf, sizeof(buf),
          "[prefix-cache] staging=%.1f MiB | vram=%.1f/%.1f MiB (peak=%.1f MiB, entries=%llu, evict=%llu) | "
          "host_pinned=%.1f/%.1f MiB (peak=%.1f MiB, entries=%llu, evict=%llu, demote=%llu, oom_fallback=%llu) | "
          "roots=%llu | xfer(h2d=%.2f MB d2h=%.2f MB d2d_r=%.2f MB d2d_p=%.2f MB)",
          double(cs.device_staging_bytes) / (1024.0 * 1024.0), double(cs.vram_used_bytes) / (1024.0 * 1024.0),
          double(cs.vram_budget_bytes) / (1024.0 * 1024.0), double(cs.vram_peak_bytes) / (1024.0 * 1024.0),
          static_cast<unsigned long long>(cs.vram_entries), static_cast<unsigned long long>(cs.vram_evictions),
          double(cs.host_used_bytes) / (1024.0 * 1024.0), double(cs.host_budget_bytes) / (1024.0 * 1024.0),
          double(cs.host_peak_bytes) / (1024.0 * 1024.0), static_cast<unsigned long long>(cs.host_entries),
          static_cast<unsigned long long>(cs.host_evictions), static_cast<unsigned long long>(cs.host_demotions),
          static_cast<unsigned long long>(cs.host_alloc_failures), static_cast<unsigned long long>(cs.root_entries),
          double(cs.h2d_restore_bytes) / 1e6, double(cs.d2h_park_bytes) / 1e6, double(cs.d2d_restore_bytes) / 1e6,
          double(cs.d2d_park_bytes) / 1e6);
      if (!out.empty()) out += "\n";
      out += buf;
    }
    return out;
  }

 private:
  EngineGenerator(const RuntimeOptions& options, std::unique_ptr<Runtime> runtime, bool file_backed_runtime)
      : options_(runtime->options()),
        runtime_(std::move(runtime)),
        rt_(*runtime_),
        prefiller_(rt_.weights(), rt_.ablation(), rt_.options().prefill_chunk, rt_.stream(), rt_.options().loop_passes,
                   rt_.options().loopcd_mode,
                   effective_loopcd_omega(rt_.options().loopcd_mode, rt_.options().loopcd_omega)),
        chunk_tokens_(std::size_t(rt_.options().prefill_chunk) * sizeof(std::int32_t)),
        logits_(std::size_t(UNPADDED_VOCAB) * sizeof(float)),
        token_(sizeof(std::int32_t)),
        host_token_(sizeof(std::int32_t)) {
    if (options_.prefill_chunk < 1) throw std::invalid_argument("prefill_chunk must be positive");
    refusal_map_ = options_.refusal_map.empty() ? persona::RefusalMap::default_map()
                                                : persona::RefusalMap::load(options_.refusal_map);
    if (options_.spec) {
      drafter_ = std::make_unique<Drafter>(options_.model_dir, rt_.weights(), options_.max_ctx, rt_.stream(),
                                           Drafter::SHORTLIST_ROWS, options_.dflash2_dir,
                                           effective_draft_thermal_budget(options_), rt_.state().thermal_heat,
                                           rt_.state().thermal_max_pages, effective_draft_thermal_rope(options_));
      drafter_->capture();
      taps_ = DeviceBuffer(std::size_t(options_.prefill_chunk) * NUM_TAPS * HIDDEN * 2);
      spec_ = std::make_unique<SpecLoop>(rt_, *drafter_);
    }
    // checkpoint layout: target state | drafter context | last prompt logits
    checkpoint_drafter_ = carved(rt_.checkpoint_bytes());
    checkpoint_logits_ = checkpoint_drafter_ + (drafter_ ? carved(drafter_->checkpoint_bytes()) : 0);
    checkpoint_ = DeviceBuffer(checkpoint_logits_ + logits_.bytes);
    cache_stats_.device_staging_bytes = checkpoint_.bytes;

    CUDA_CHECK(cudaEventCreate(&restore_start_));
    CUDA_CHECK(cudaEventCreate(&restore_end_));

    // Build fail-closed runtime/model identity pinned for all prefix-cache lookups.
    // Verified disk producer identity is permitted ONLY for untouched file-backed models (make_generator(options))
    // with consumed-byte weight SHA-256, non-tiered resident experts, and no active ablation (file OR supplied).
    const bool ablation_active = rt_.ablation().active || !options_.ablation.empty();
    has_verified_producer_ = file_backed_runtime && rt_.weights().content_sha256.has_value() && !ablation_active &&
                             !rt_.weights().expert_cache && !rt_.weights().paged_experts;
    base_identity_.model_sha256 = compute_model_identity_sha(options_, rt_.weights());
    base_identity_.act_dtype = (kActDType == DType::FP16) ? 1u : 0u;
    base_identity_.dense_fp8 = options_.dense_fp8;
    base_identity_.kv_format = options_.kv_q4 ? 2u : (options_.kv_fp8 ? 1u : 0u);
    base_identity_.kv_cache_mode = static_cast<std::uint32_t>(options_.kv_cache_mode);
    base_identity_.loop_passes = options_.loop_passes;
    base_identity_.loopcd_mode = static_cast<std::uint32_t>(options_.loopcd_mode);
    if (options_.loopcd_mode != LoopCdMode::Off) {
      const float eff_omega = effective_loopcd_omega(options_.loopcd_mode, options_.loopcd_omega);
      std::uint32_t omega_bits = 0u;
      std::memcpy(&omega_bits, &eff_omega, sizeof(omega_bits));
      base_identity_.loopcd_omega_bits = omega_bits;
    } else {
      base_identity_.loopcd_omega_bits = 0u;
    }
    base_identity_.attn_requant = static_cast<std::uint8_t>(options_.attn_requant);
    base_identity_.max_ctx = options_.max_ctx;
    base_identity_.prefill_chunk = options_.prefill_chunk;
    base_identity_.spec_enabled = (drafter_ != nullptr);
    if (has_verified_producer_) {
      disk_producer_sha_ = compute_disk_producer_sha256(base_identity_);
    }
    {
      int active_dev = 0;
      CUDA_CHECK(cudaGetDevice(&active_dev));
      const hal::DeviceCaps dev_caps = hal::query_device_caps(active_dev);
      backend_name_ = hal::backend_name(dev_caps.backend);
      device_arch_ = dev_caps.arch_name;
      content_sha256_ = compute_runtime_content_sha256(rt_.weights().content_sha256, options_.ablation, ablation_active);
    }

    // the vision tower's weights are resident: loaded before the park budget below is measured
    if (options_.vision) vision_ = std::make_unique<VisionEncoder>(options_.model_dir, rt_.stream());
    if (!options_.platos_key.empty()) {
      platos_key_gpu_ = PlatosKeyGpu::load(options_.platos_key, options_.platos_key_metadata, HIDDEN, rt_.stream());
      platos_key_gpu_->key()->validate_binding(model_id(), model_family(), HIDDEN, prefiller_.num_visits());
    }
    CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));

    if (!options_.prefix_cache) {
      park_budget_ = 0;
      host_park_budget_ = 0;
    } else if (rt_.state().paged_kv) {
      // Full-row parking requires contiguous full-attention buffers; fail closed under 3-tier paged KV.
      if (options_.park_mb > 0 || options_.park_host_mb > 0) {
        std::fprintf(stderr, "prefix-cache: parking disabled with --kv-paged (contiguous full-KV required)\n");
      }
      park_budget_ = 0;
      host_park_budget_ = 0;
    } else {
      if ((options_.offload_vram_mb > 0 || options_.enable_paged_experts) && options_.park_mb < 0) {
        park_budget_ = 0;  // keep strict VRAM cap in offload/paged mode unless user explicitly requests VRAM parking
      } else if (options_.park_mb < 0) {  // leave room for the workspaces a long prefill adds later
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        park_budget_ = std::min<std::size_t>(3072, std::max<std::size_t>(free >> 20, 4096) - 4096) << 20;
      } else {
        park_budget_ = std::size_t(options_.park_mb) << 20;
      }
      host_park_budget_ = options_.park_host_mb > 0 ? (std::size_t(options_.park_host_mb) << 20) : 0;
    }
    cache_stats_.vram_budget_bytes = park_budget_;
    cache_stats_.host_budget_bytes = host_park_budget_;

    // Zero-flag Arm3 elastic KV (default ON for single-GPU B=1 Inkling-2-Mini with contiguous full-KV;
    // Repulsor strictly OFF). Opt out via --strict-dense.
    elastic_enabled_ = elastic_kv_configured(options_);
    // Re-checked against the runtime's final options (the constructors already checked the caller's).
    checked_elastic_tuning(options_);
    {
      const ElasticKvTuning tuning = elastic_tuning_of(options_);
      const ElasticKvWindow win = resolve_elastic_window(options_.max_ctx, options_.prefill_chunk, tuning);
      std::lock_guard<std::mutex> tlk(elastic_telemetry_mu_);
      elastic_telemetry_ = ElasticKvTelemetry{};
      elastic_telemetry_.enabled = elastic_enabled_;
      elastic_telemetry_.mode = elastic_enabled_ ? "elastic-arm3" : "dense";
      elastic_telemetry_.tier1_max_ctx_tokens = options_.max_ctx;
      elastic_telemetry_.tier1_vram_max_tokens = elastic_enabled_ ? win.vram_max_tokens : options_.max_ctx;
      elastic_telemetry_.tier1_vram_target_tokens = elastic_enabled_ ? win.vram_target_tokens : options_.max_ctx;
      elastic_telemetry_.tier1_kv_format =
          rt_.state().kv_q4 ? "q4_0" : (rt_.state().kv_fp8 ? "fp8_e4m3" : "bf16");
      elastic_telemetry_.tier1_allocated_kv_bytes =
          std::uint64_t(std::max(0, options_.max_ctx)) * 2ULL * std::uint64_t(NUM_FULL_VISITS) *
          std::uint64_t(rt_.state().full_row_bytes());
      elastic_telemetry_.tier3_nvme_enabled = elastic_enabled_ && tuning.nvme_spill;
      if (elastic_telemetry_.tier3_nvme_enabled) {
        elastic_telemetry_.tier2_ram_q4_cap_bytes = tuning.ram_q4_cap_bytes;
        elastic_telemetry_.tier3_nvme_spill_path = options_.elastic_nvme_spill_file.string();
      }
      elastic_telemetry_.tier3_nvme_unlink_on_close = true;
      elastic_telemetry_.retrieval_v3_preset = options_.elastic_retrieval.v3_preset;
    }

    // parked VRAM conversations are best-effort: a device allocation that fails releases them and retries.
    // HookControl prevents a copied ReleaseHook invoked outside arena.cu's registry lock from touching a
    // destroyed EngineGenerator.
    hook_ctrl_ = std::make_shared<HookControl>();
    hook_ctrl_->gen = this;
    auto ctrl = hook_ctrl_;
    release_hook_ = add_release_hook([ctrl] {
      std::lock_guard<std::mutex> hlk(ctrl->m);
      return ctrl->gen ? ctrl->gen->release_parked() : false;
    });
  }

 public:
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

  GenerateStats warm_start(const Prompt& full_prompt, const Sampling& sampling) override {
    if (!options_.prefix_cache) {
      throw std::invalid_argument("warm_start requires prefix caching to be enabled");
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
    if (sampling.persona && sampling.persona->bypasses_prefix_reuse()) {
      throw std::invalid_argument("warm_start: default persona bypasses prefix cache reuse");
    }
    const int reserve = drafter_ ? *std::max_element(rt_.verify_widths().begin(), rt_.verify_widths().end()) : 0;
    if (int(full_prompt.ids.size()) + reserve >= options_.max_ctx) {
      throw std::invalid_argument("warm_start: prompt of " + std::to_string(full_prompt.ids.size()) +
                                  " tokens leaves no generation room within max_ctx " +
                                  std::to_string(options_.max_ctx));
    }
    const GenerateStats stats = generate(full_prompt, /*max_new_tokens=*/0, sampling, {},
                                         [](std::span<const std::int32_t>) { return false; }, PrefillCallback{});
    {
      std::lock_guard<std::mutex> lock(mutex_);
      const bool active_persona = (sampling.persona && !sampling.persona->is_unhooked());
      StateIdentity expected_id = base_identity_;
      if (active_persona) {
        expected_id.persona_key = sampling.persona->cache_key;
        expected_id.persona_fingerprint = sampling.persona->fingerprint_sha256;
      }
      expected_id.cache_namespace = full_prompt.cache_namespace;
      const bool live_retained = !live_bypass_reuse_ && live_identity_ == expected_id && live_images_.empty() &&
                                 tokens_in_state_.size() == full_prompt.ids.size() &&
                                 std::equal(full_prompt.ids.begin(), full_prompt.ids.end(), tokens_in_state_.begin());
      if (!live_retained) {
        throw std::runtime_error(
            "warm_start: requested prefix/identity could not be retained as reusable in B=1 prefix cache");
      }
      const bool ckpt_retained = checkpoint_identity_ == expected_id && checkpoint_images_.empty() &&
                                 checkpoint_ids_.size() == full_prompt.ids.size() &&
                                 std::equal(full_prompt.ids.begin(), full_prompt.ids.end(), checkpoint_ids_.begin());
      if (!ckpt_retained) {
        save_checkpoint();
        CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
      }
    }
    return stats;
  }

  GenerateStats generate(const Prompt& full_prompt, int max_new_tokens, const Sampling& sampling,
                         std::span<const std::int32_t> stop_ids,
                         const std::function<bool(std::span<const std::int32_t>)>& on_tokens,
                         const PrefillCallback& on_prefill) override {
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
      max_new_tokens = std::min(max_new_tokens, int(sampling.forced.size()));
    }
    // a verify call writes up to max(verify widths) positions
    const int reserve = drafter_ ? *std::max_element(rt_.verify_widths().begin(), rt_.verify_widths().end()) : 0;
    const ElasticKvAdmission kv_adm = check_kv_admission(n, max_new_tokens);
    if (kv_adm.decision == ElasticKvDecision::Refuse) {
      throw std::invalid_argument(kv_adm.error);
    }
    if (kv_adm.use_elastic) {
      if (kv_adm.decision == ElasticKvDecision::AllowWarn && !kv_adm.warning.empty()) {
        std::fprintf(stderr, "warning: %s\n", kv_adm.warning.c_str());
      }
      GenerateStats stats;
      head::SamplerRng rng;
      rng.seed = sampling.seed ? *sampling.seed : (std::uint64_t(std::random_device{}()) << 32) ^ std::random_device{}();
      if (sampling.persona) persona::validate_profile_safety(*sampling.persona, refusal_map_);
      const bool bypass_reuse = !options_.prefix_cache || full_prompt.bypass_prefix_cache ||
                                (sampling.persona && sampling.persona->bypasses_prefix_reuse());
      std::lock_guard<std::mutex> lock(mutex_);
      struct OwnerGuard {
        std::atomic<std::thread::id>& tid;
        explicit OwnerGuard(std::atomic<std::thread::id>& t) : tid(t) {
          tid.store(std::this_thread::get_id(), std::memory_order_release);
        }
        ~OwnerGuard() { tid.store(std::thread::id{}, std::memory_order_release); }
      } owner_guard(active_owner_);
      try {
        rt_.set_persona(sampling.persona.get());
        generate_elastic_arm3(full_prompt, image_tokens, max_new_tokens, sampling, rng, stop_ids, on_tokens, on_prefill,
                              bypass_reuse, kv_adm, stats);
      } catch (...) {
        forget_state();
        throw;
      }
      return stats;
    }
    if (n + std::int64_t(max_new_tokens) + reserve > options_.max_ctx) {
      max_new_tokens = options_.max_ctx - n - reserve;
      if (max_new_tokens <= 0)
        throw std::invalid_argument("prompt of " + std::to_string(n) + " tokens does not fit max_ctx " +
                                    std::to_string(options_.max_ctx));
    }
    GenerateStats stats;
    stats.kv_mode = "dense";
    head::SamplerRng rng;
    rng.seed = sampling.seed ? *sampling.seed : (std::uint64_t(std::random_device{}()) << 32) ^ std::random_device{}();
    if (sampling.persona) persona::validate_profile_safety(*sampling.persona, refusal_map_);
    const bool active_persona = (sampling.persona && !sampling.persona->is_unhooked());
    StateIdentity req_identity = base_identity_;
    if (active_persona) {
      req_identity.persona_key = sampling.persona->cache_key;
      req_identity.persona_fingerprint = sampling.persona->fingerprint_sha256;
    }
    req_identity.cache_namespace = full_prompt.cache_namespace;
    const bool bypass_reuse = !options_.prefix_cache || full_prompt.bypass_prefix_cache ||
                              (sampling.persona && sampling.persona->bypasses_prefix_reuse());
    const int root_prefix_tokens =
        validate_root_prefix_tokens(prompt, full_prompt.images, full_prompt.root_prefix_tokens);
    int raw_pre_think = full_prompt.pre_think_prefix_tokens;
    if (raw_pre_think <= 0) {
      raw_pre_think = int(find_inkling2_pre_think_boundary(prompt, kInkling2MessageModelId, kInkling2ContentThinkingId));
    }
    const int pre_think_prefix_tokens =
        validate_pre_think_prefix_tokens(prompt, full_prompt.images, raw_pre_think);
    std::lock_guard<std::mutex> lock(mutex_);
    struct OwnerGuard {
      std::atomic<std::thread::id>& tid;
      explicit OwnerGuard(std::atomic<std::thread::id>& t) : tid(t) {
        tid.store(std::this_thread::get_id(), std::memory_order_release);
      }
      ~OwnerGuard() { tid.store(std::thread::id{}, std::memory_order_release); }
    } owner_guard(active_owner_);

    auto t = std::chrono::steady_clock::now();
    bool restore_timed = false;
    try {
      rt_.set_persona(sampling.persona.get());
      prefill(prompt, full_prompt.images, root_prefix_tokens, pre_think_prefix_tokens, req_identity, bypass_reuse, stats,
              restore_timed);
      stats.prompt_tokens = n;
      stats.image_tokens = image_tokens;
      auto finalize_restore_timing = [&] {
        if (restore_timed) {
          float ms = 0.f;
          CUDA_CHECK(cudaEventElapsedTime(&ms, restore_start_, restore_end_));
          stats.restore_seconds = double(ms) * 1e-3;
          restore_timed = false;
        }
      };
      if (spec_ && !sampling.logit_masker && !sampling.logprobs && !sampling.disable_ngram_draft) {
        std::int32_t token = sample(static_cast<const float*>(logits_.p), sampling, rng);
        if (!sampling.forced.empty()) token = sampling.forced[0];
        finalize_restore_timing();
        stats.prefill_seconds = seconds_since(t);
        if (on_prefill) on_prefill(stats);
        t = std::chrono::steady_clock::now();
        if (max_new_tokens > 0) {
          drafter_->set_seed(rng.seed);
          spec_->generate(token, max_new_tokens, sampling, rng, stop_ids, on_tokens, stats, tokens_in_state_);
        }
      } else {
        decode(n, max_new_tokens, sampling, rng, stop_ids, on_tokens, on_prefill, finalize_restore_timing, stats, t);
        // Constrained, logprob, or policy-bypassed decode skips speculative drafter updates; reset drafter
        // so the next unconstrained --spec request re-syncs cleanly without stale draft rows.
        if (drafter_ && (sampling.logit_masker || sampling.logprobs || sampling.disable_ngram_draft)) drafter_->reset();
      }
      CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
      finalize_restore_timing();
    } catch (...) {
      forget_state();
      throw;
    }
    stats.decode_seconds = seconds_since(t);
    return stats;
  }

  ~EngineGenerator() override {
    if (hook_ctrl_) {
      std::lock_guard<std::mutex> hlk(hook_ctrl_->m);
      hook_ctrl_->gen = nullptr;
    }
    remove_release_hook(release_hook_);
    // nothing queued may outlive the graphs and buffers of the members destroyed below
    if (rt_.stream()) cudaStreamSynchronize(rt_.stream());
    if (restore_start_) cudaEventDestroy(restore_start_);
    if (restore_end_) cudaEventDestroy(restore_end_);
  }

 private:
  // The images of a prompt lie inside it, in order and without overlap, and cover exactly its negative ids
  // (an image token's id; anything else negative would index outside the embedding table). Returns their tokens.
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
    const std::int64_t negative = std::count_if(prompt.ids.begin(), prompt.ids.end(), [](std::int32_t id) { return id < 0; });
    bool covered = negative == tokens;
    for (const PromptImage& image : prompt.images) {
      for (int k = 0; covered && k < image.tokens(); ++k) covered = prompt.ids[std::size_t(image.pos + k)] < 0;
    }
    if (!covered) throw std::invalid_argument("negative token ids of the prompt are not exactly its image tokens");
    return int(tokens);
  }

  // After a failure anywhere in a request the device state may be ahead of or behind tokens_in_state_ (a step
  // in flight, a partial prefill, a round between launch and bookkeeping): wait for the stream and forget
  // everything reusable, so the next request starts from an empty state.
  void forget_state() noexcept {
    cudaStreamSynchronize(rt_.stream());
    tokens_in_state_.clear();
    checkpoint_ids_.clear();
    live_images_.clear();
    checkpoint_images_.clear();
    live_identity_ = StateIdentity{};
    checkpoint_identity_ = StateIdentity{};
    live_bypass_reuse_ = false;
    active_keep_ = nullptr;
    unparking_ = false;
    if (drafter_) drafter_->reset();  // stream-ordered; CUDA failures abort (CUDA_CHECK)
  }

  head::SamplingParams to_head_params(const Sampling& sampling) const {
    head::SamplingParams p;
    p.temperature = sampling.temperature;
    p.top_k = sampling.top_k;
    p.top_p = sampling.top_p;
    for (std::int32_t id : sampling.banned_tokens) {
      if (id >= 0 && p.banned.count < head::BannedTokens::kMax) p.banned.ids[p.banned.count++] = id;
    }
    return p;
  }

  void emit_dev_logprob(const float* dev_logits, std::int32_t chosen, const Sampling& sampling,
                        std::span<const std::uint32_t> mask_words = {}) {
    if (!sampling.logprobs || !sampling.on_logprob) return;
    if (logprob_host_.size() < static_cast<std::size_t>(UNPADDED_VOCAB)) {
      logprob_host_.resize(static_cast<std::size_t>(UNPADDED_VOCAB));
    }
    CUDA_CHECK(cudaMemcpyAsync(logprob_host_.data(), dev_logits,
                               static_cast<std::size_t>(UNPADDED_VOCAB) * sizeof(float), cudaMemcpyDeviceToHost,
                               rt_.stream()));
    CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
    sampling.on_logprob(compute_token_logprob(
        std::span<const float>(logprob_host_.data(), static_cast<std::size_t>(UNPADDED_VOCAB)), chosen,
        sampling.top_logprobs, sampling.banned_tokens, mask_words));
  }

  void decode(int n, int max_new_tokens, const Sampling& sampling, head::SamplerRng& rng,
              std::span<const std::int32_t> stop_ids,
              const std::function<bool(std::span<const std::int32_t>)>& on_tokens,
              const PrefillCallback& on_prefill, const std::function<void()>& finalize_restore_timing,
              GenerateStats& stats, std::chrono::steady_clock::time_point& t) {
    const cudaStream_t stream = rt_.stream();
    if (max_new_tokens <= 0) {
      CUDA_CHECK(cudaStreamSynchronize(stream));
      finalize_restore_timing();
      stats.prefill_seconds = seconds_since(t);
      if (on_prefill) on_prefill(stats);
      t = std::chrono::steady_clock::now();
      return;
    }
    const head::SamplingParams params = to_head_params(sampling);
    auto* sampled = static_cast<std::int32_t*>(token_.p);
    // Constrained decoding path (response_format json_object / json_schema):
    // Keeps the captured CUDA decode graph (rt_.run_step(1)) untouched and applies a 25 KiB
    // bitmask kernel only on steps where logit_masker->is_active() is true (zero masking in thinking).
    if (sampling.logit_masker) {
      TokenMasker& masker = *sampling.logit_masker;
      const std::size_t words = (std::size_t(UNPADDED_VOCAB) + 31u) / 32u;
      if (mask_host_.size() < words) mask_host_.resize(words);
      if (!mask_dev_.p || mask_dev_.bytes < words * sizeof(std::uint32_t)) {
        mask_dev_ = DeviceBuffer(words * sizeof(std::uint32_t));
      }
      if (!masked_logits_.p || masked_logits_.bytes < logits_.bytes) {
        masked_logits_ = DeviceBuffer(logits_.bytes);
      }
      auto sample_masked = [&](const float* row_logits, int step_idx) -> std::int32_t {
        const float* use_logits = row_logits;
        bool mask_applied = false;
        if (masker.is_active()) {
          std::fill(mask_host_.begin(), mask_host_.begin() + std::ptrdiff_t(words), 0u);
          if (masker.fill_mask(mask_host_.data(), words)) {
            CUDA_CHECK(cudaMemcpyAsync(mask_dev_.p, mask_host_.data(), words * sizeof(std::uint32_t),
                                       cudaMemcpyHostToDevice, stream));
            head::apply_bitmask(row_logits, static_cast<const std::uint32_t*>(mask_dev_.p), UNPADDED_VOCAB,
                                static_cast<float*>(masked_logits_.p), stream);
            use_logits = static_cast<const float*>(masked_logits_.p);
            mask_applied = true;
          }
        }
        head::sample(use_logits, 1, UNPADDED_VOCAB, UNPADDED_VOCAB, params, rng, sampled, stream);
        CUDA_CHECK(cudaMemcpyAsync(host_token_.data(), sampled, sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::int32_t tok = *static_cast<const std::int32_t*>(host_token_.data());
        if (std::size_t(step_idx) < sampling.forced.size()) tok = sampling.forced[std::size_t(step_idx)];
        emit_dev_logprob(row_logits, tok, sampling,
                         mask_applied ? std::span<const std::uint32_t>(mask_host_.data(), words)
                                      : std::span<const std::uint32_t>{});
        return tok;
      };
      StopChannelTracker stop_tracker(sampling.stop_channel);
      stop_tracker.prime(tokens_in_state_);
      auto is_stop = [&](std::int32_t tok) {
        return stop_tracker.should_stop(tok, stop_ids);
      };
      LoopDetectorConfig loop_cfg = sampling.loop_guard;
      loop_cfg.backend_supports_ban = false;
      loop_cfg.backend_supports_rollback = false;
      ExactTokenLoopDetector loop_det(loop_cfg);
      auto check_loop = [&](std::int32_t tok) -> bool {
        if (!loop_cfg.enabled()) return false;
        const auto dec = loop_det.push(tok, LoopTokenContext{stop_tracker.in_thinking(), false, false});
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

      const float* cur_logits = static_cast<const float*>(logits_.p);
      for (int i = 0; i < max_new_tokens; ++i) {
        const std::int32_t token = sample_masked(cur_logits, i);
        if (i == 0) {
          finalize_restore_timing();
          stats.prefill_seconds = seconds_since(t);
          if (on_prefill) on_prefill(stats);
          t = std::chrono::steady_clock::now();
        }
        masker.advance(token);
        const bool last = i + 1 == max_new_tokens;
        stats.generated_tokens = i + 1;
        const std::int32_t out[1] = {token};
        const bool go_on = on_tokens(out);
        if (last || is_stop(token) || check_loop(token) || !go_on) break;
        tokens_in_state_.push_back(token);
        CUDA_CHECK(cudaMemcpyAsync(sampled, &token, sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
        rt_.chain_advance(sampled, n + i);
        cur_logits = rt_.run_step(1);
      }
      return;
    }

    const auto pack_ring = ngram_corpus_ring();
    const std::string pack_tok_sha = ngram_corpus_tokenizer_sha256();
    const auto eff_corpus_ring = sampling.ngram_corpus_ring ? sampling.ngram_corpus_ring : pack_ring;
    const std::string eff_tok_sha = sampling.ngram_corpus_ring ? sampling.ngram_tokenizer_sha256 : pack_tok_sha;

    NgramDraftConfig nd_cfg = options_.ngram_draft;
    if (sampling.ngram_draft_policy.has_value()) {
      nd_cfg.policy = *sampling.ngram_draft_policy;
    } else if (pack_ring != nullptr && !sampling.disable_ngram_draft &&
               nd_cfg.policy == NgramDraftPolicy::ForceOff) {
      nd_cfg.policy = NgramDraftPolicy::Auto;
    }
    // Fast CUDA-graphed Inkling decode (~95 tok/s) uses a stricter Auto breakeven floor so low-hit
    // prose/math prompts pause drafting within 3 rounds (<= 1% overhead) while high-hit editing stays on.
    // Note: M>1 Tensor Core MMA vs M=1 SIMT GEMV carries ~0.002-0.024-nat FP16 reduction non-associativity
    // (identical to neural --spec); ForceOff preserves strict 0-ULP identity against base decode.
    if (nd_cfg.policy == NgramDraftPolicy::Auto) {
      nd_cfg.min_accept_rate = std::max(nd_cfg.min_accept_rate, 0.50f);
      nd_cfg.min_ewma_rounds = std::min(nd_cfg.min_ewma_rounds, 3);
      nd_cfg.cooloff_steps = std::max(nd_cfg.cooloff_steps, 64);
    }
    const bool use_ngram_draft = nd_cfg.enabled() && !sampling.disable_ngram_draft && !rt_.verify_widths().empty();
    if (use_ngram_draft || sampling.logprobs) {
      const auto widths = rt_.verify_widths();
      const int max_verify_w = widths.empty() ? 1 : *std::max_element(widths.begin(), widths.end());
      SuffixNgramDrafter drafter(use_ngram_draft ? nd_cfg : NgramDraftConfig{}, eff_corpus_ring, eff_tok_sha,
                                 sampling.dual_polarity_state_hash);
      if (use_ngram_draft && pack_ring && eff_corpus_ring.get() != pack_ring.get()) {
        drafter.set_pack_corpus(pack_ring, pack_tok_sha);
      }
      if (use_ngram_draft) {
        drafter.prime(tokens_in_state_);
      }
      std::mt19937_64 host_rng(rng.seed ^ 0x6c62272e07bb0142ull);
      StopChannelTracker stop_tracker(sampling.stop_channel);
      stop_tracker.prime(tokens_in_state_);
      auto is_stop = [&](std::int32_t tok) { return stop_tracker.should_stop(tok, stop_ids); };
      LoopDetectorConfig loop_cfg = sampling.loop_guard;
      loop_cfg.backend_supports_ban = false;
      loop_cfg.backend_supports_rollback = false;
      ExactTokenLoopDetector loop_det(loop_cfg);
      auto check_loop = [&](std::int32_t tok) -> bool {
        if (!loop_cfg.enabled()) return false;
        const auto dec = loop_det.push(tok, LoopTokenContext{stop_tracker.in_thinking(), false, false});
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

      auto sample_row = [&](const float* dev_row, int step_idx) -> std::int32_t {
        head::sample(dev_row, 1, UNPADDED_VOCAB, UNPADDED_VOCAB, params, rng, sampled, stream);
        CUDA_CHECK(cudaMemcpyAsync(host_token_.data(), sampled, sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::int32_t tok = *static_cast<const std::int32_t*>(host_token_.data());
        if (std::size_t(step_idx) < sampling.forced.size()) tok = sampling.forced[std::size_t(step_idx)];
        emit_dev_logprob(dev_row, tok, sampling);
        return tok;
      };

      std::int32_t anchor = sample_row(static_cast<const float*>(logits_.p), 0);
      finalize_restore_timing();
      stats.prefill_seconds = seconds_since(t);
      if (on_prefill) on_prefill(stats);
      t = std::chrono::steady_clock::now();

      int emitted = 1;
      stats.generated_tokens = 1;
      const std::int32_t first_out[1] = {anchor};
      const bool first_go = on_tokens(first_out);
      if (!first_go || is_stop(anchor) || check_loop(anchor) || emitted >= max_new_tokens) {
        if (use_ngram_draft) stats.ngram_draft = drafter.telemetry();
        return;
      }
      if (use_ngram_draft) drafter.append(anchor);

      std::array<std::int32_t, kNgramDraftMaxGamma> draft_buf{};
      std::vector<std::int32_t> verify_in;
      std::vector<float> verify_logits_host;
      DeviceBuffer verify_toks_dev;
      PinnedHostBuffer verify_toks_host;
      const bool greedy_gpu_verify = use_ngram_draft && (sampling.temperature <= 0.0f) && !sampling.logprobs &&
                                     sampling.forced.empty() && !sampling.logit_masker;
      if (greedy_gpu_verify) {
        verify_toks_dev = DeviceBuffer(std::size_t(kNgramDraftMaxGamma + 1) * sizeof(std::int32_t));
        verify_toks_host = PinnedHostBuffer(std::size_t(kNgramDraftMaxGamma + 1) * sizeof(std::int32_t));
      }

      while (emitted < max_new_tokens) {
        const int P = static_cast<int>(tokens_in_state_.size());
        const int remaining = max_new_tokens - emitted;
        const int ctx_room = options_.max_ctx - P;
        if (ctx_room < 1) break;

        int k = 0;
        int chosen_m = 1;
        if (use_ngram_draft && remaining >= 2 && max_verify_w >= 2 && ctx_room >= 2) {
          const int max_k = std::min({remaining - 1, ctx_room - 1, max_verify_w - 1, kNgramDraftMaxGamma});
          k = drafter.propose(max_k, draft_buf, /*active_concurrency=*/1);
          if (k > 0) {
            chosen_m = 0;
            for (int w : widths) {
              if (w >= 1 + k && P + w <= options_.max_ctx) {
                chosen_m = w;
                break;
              }
            }
            if (chosen_m < 1 + k) {
              // Trim k to largest available verify width fitting max_ctx.
              int best_w = 0;
              for (int w : widths) {
                if (w <= ctx_room && w > best_w) best_w = w;
              }
              if (best_w >= 2) {
                chosen_m = best_w;
                k = std::min(k, chosen_m - 1);
              } else {
                k = 0;
                chosen_m = 1;
              }
            }
          }
        }

        if (k <= 0) {
          // Zero-throwaway miss bypass: single width-1 decode step.
          const std::int32_t one_in[1] = {anchor};
          if (rt_.state().paged_kv) {
            rt_.state().paged_kv->ensure_decode_pages(P, 1, stream);
          }
          rt_.set_inputs(one_in, P);
          const float* row = rt_.run_step(1);
          tokens_in_state_.push_back(anchor);
          const std::int32_t next_tok = sample_row(row, emitted);
          ++emitted;
          stats.generated_tokens = emitted;
          const std::int32_t out_one[1] = {next_tok};
          const bool go_on = on_tokens(out_one);
          if (!go_on || is_stop(next_tok) || check_loop(next_tok) || emitted >= max_new_tokens) break;
          if (use_ngram_draft) drafter.append(next_tok);
          anchor = next_tok;
          continue;
        }

        // Lossless zero-copy, zero-replay Runtime::save_verify / run_step(m) / rollback(P, commit, m).
        verify_in.assign(static_cast<std::size_t>(chosen_m), 0);
        verify_in[0] = anchor;
        for (int j = 0; j < k; ++j) verify_in[static_cast<std::size_t>(1 + j)] = draft_buf[static_cast<std::size_t>(j)];
        if (rt_.state().paged_kv) {
          rt_.state().paged_kv->ensure_decode_pages(P, chosen_m, stream);
        }
        rt_.set_inputs(verify_in, P);
        rt_.save_verify(P, chosen_m);
        const float* dev_logits = rt_.run_step(chosen_m);
        const int W = 1 + k;
        NgramVerifyResult vres;
        if (greedy_gpu_verify) {
          // GPU-side batched argmax copies only W*4 bytes (20 B for k=4) instead of W*V*4 bytes (~4-5 MB).
          head::sample(dev_logits, W, UNPADDED_VOCAB, UNPADDED_VOCAB, params, rng,
                       static_cast<std::int32_t*>(verify_toks_dev.p), stream);
          CUDA_CHECK(cudaMemcpyAsync(verify_toks_host.data(), verify_toks_dev.p,
                                     static_cast<std::size_t>(W) * sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                                     stream));
          CUDA_CHECK(cudaStreamSynchronize(stream));
          const auto* sampled_ids = static_cast<const std::int32_t*>(verify_toks_host.data());
          vres.all_accepted = true;
          for (int j = 0; j < k; ++j) {
            const std::int32_t target_tok = sampled_ids[j];
            if (target_tok == draft_buf[static_cast<std::size_t>(j)]) {
              vres.emitted[static_cast<std::size_t>(vres.count++)] = target_tok;
              vres.accepted++;
            } else {
              vres.emitted[static_cast<std::size_t>(vres.count++)] = target_tok;
              vres.all_accepted = false;
              break;
            }
          }
          if (vres.all_accepted) {
            vres.emitted[static_cast<std::size_t>(vres.count++)] = sampled_ids[k];
          }
        } else {
          verify_logits_host.resize(static_cast<std::size_t>(W) * static_cast<std::size_t>(UNPADDED_VOCAB));
          CUDA_CHECK(cudaMemcpyAsync(verify_logits_host.data(), dev_logits,
                                     verify_logits_host.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaStreamSynchronize(stream));

          NgramVerifySampling vsamp;
          vsamp.temperature = sampling.temperature;
          vsamp.top_p = sampling.top_p;
          vsamp.top_k = sampling.top_k;
          vsamp.banned_tokens = sampling.banned_tokens;
          vsamp.want_logprobs = sampling.logprobs && static_cast<bool>(sampling.on_logprob);
          vsamp.top_logprobs = sampling.top_logprobs;
          vsamp.logit_masker = sampling.logit_masker.get();
          if (!sampling.forced.empty() && static_cast<std::size_t>(emitted) < sampling.forced.size()) {
            vsamp.forced_remaining = sampling.forced.subspan(static_cast<std::size_t>(emitted));
          }
          vres = verify_ngram_drafts(std::span<const std::int32_t>(draft_buf.data(), static_cast<std::size_t>(k)),
                                     verify_logits_host, UNPADDED_VOCAB, vsamp, host_rng);
        }

        drafter.record_verification(k, vres.accepted);
        stats.spec_rounds += 1;
        stats.spec_accepted += vres.accepted;

        const bool want_lp = sampling.logprobs && static_cast<bool>(sampling.on_logprob);
        std::array<std::int32_t, kNgramDraftMaxGamma + 1> emit_buf{};
        int take = 0;
        bool stopped = false;
        for (int j = 0; j < vres.count && emitted < max_new_tokens; ++j) {
          const std::int32_t tok = vres.emitted[static_cast<std::size_t>(j)];
          if (want_lp) sampling.on_logprob(vres.logprobs[static_cast<std::size_t>(j)]);
          emit_buf[static_cast<std::size_t>(take++)] = tok;
          ++emitted;
          if (is_stop(tok) || check_loop(tok)) {
            stopped = true;
            break;
          }
        }
        stats.generated_tokens = emitted;
        const bool go_on =
            (take > 0) ? on_tokens(std::span<const std::int32_t>(emit_buf.data(), static_cast<std::size_t>(take)))
                       : true;
        const bool ending = (!go_on || stopped || emitted >= max_new_tokens);
        // Commit anchor + accepted drafts before the last emitted token (which stays unprocessed as next anchor).
        const int commit = ending ? std::max(0, take) : (1 + vres.accepted);
        if (commit < chosen_m) {
          rt_.rollback(P, commit, chosen_m);
        }
        for (int c = 0; c < commit; ++c) {
          tokens_in_state_.push_back(verify_in[static_cast<std::size_t>(c)]);
        }
        if (ending) break;
        for (int j = 0; j < take; ++j) drafter.append(emit_buf[static_cast<std::size_t>(j)]);
        anchor = emit_buf[static_cast<std::size_t>(take - 1)];
      }
      if (use_ngram_draft) {
        stats.ngram_draft = drafter.telemetry();
      }
      return;
    }

    // forced replay: the forced tokens on the device; each sampled token is replaced by its forced one
    DeviceBuffer forced;
    if (!sampling.forced.empty()) {
      forced = DeviceBuffer(sampling.forced.size_bytes());
      CUDA_CHECK(cudaMemcpyAsync(forced.p, sampling.forced.data(), sampling.forced.size_bytes(),
                                 cudaMemcpyHostToDevice, stream));
    }
    // engine._sample of the logits into `sampled`, then the inputs of the step at `position`
    auto sample_for = [&](const float* logits, int position) {
      head::sample(logits, 1, UNPADDED_VOCAB, UNPADDED_VOCAB, params, rng, sampled, stream);
      if (forced.p)
        CUDA_CHECK(cudaMemcpyAsync(sampled, static_cast<const std::int32_t*>(forced.p) + (position - n),
                                   sizeof(std::int32_t), cudaMemcpyDeviceToDevice, stream));
      rt_.chain_advance(sampled, position);
    };
    // the step at `position` (its input token is on the device), then the next token
    auto launch = [&](int position) { sample_for(rt_.run_step(1), position + 1); };
    StopChannelTracker stop_tracker(sampling.stop_channel);
    stop_tracker.prime(tokens_in_state_);
    auto is_stop = [&](std::int32_t tok) { return stop_tracker.should_stop(tok, stop_ids); };
    LoopDetectorConfig loop_cfg = sampling.loop_guard;
    loop_cfg.backend_supports_ban = false;
    loop_cfg.backend_supports_rollback = false;
    ExactTokenLoopDetector loop_det(loop_cfg);
    auto check_loop = [&](std::int32_t tok) -> bool {
      if (!loop_cfg.enabled()) return false;
      const auto dec = loop_det.push(tok, LoopTokenContext{stop_tracker.in_thinking(), false, false});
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

    sample_for(static_cast<const float*>(logits_.p), n);
    if (max_new_tokens > 1) launch(n);
    std::int32_t token = rt_.chain_token(n);
    finalize_restore_timing();
    stats.prefill_seconds = seconds_since(t);
    if (on_prefill) on_prefill(stats);
    t = std::chrono::steady_clock::now();
    for (int i = 0; i < max_new_tokens; ++i) {
      // `token` is at position n + i; its step is in flight unless it is the budget's last token
      const bool last = i + 1 == max_new_tokens;
      stats.generated_tokens = i + 1;
      const std::int32_t out[1] = {token};
      const bool go_on = on_tokens(out);
      if (last || is_stop(token) || check_loop(token) || !go_on) {
        if (!last) rt_.chain_undo(n + i);
        break;
      }
      tokens_in_state_.push_back(token);
      if (i + 2 < max_new_tokens) launch(n + i + 1);
      token = rt_.chain_token(n + i + 1);
    }
  }

  void prefill(std::span<const std::int32_t> ids, std::span<const PromptImage> images, int root_prefix_tokens,
               int pre_think_prefix_tokens, const StateIdentity& req_identity, bool bypass_reuse, GenerateStats& stats,
               bool& restore_timed) {
    const std::vector<std::int32_t>& prev = tokens_in_state_;
    const std::size_t n = ids.size();
    const std::vector<VerifiedImageSpan> req_images = build_verified_images(images);
    const bool drafter_in_step = !drafter_ || drafter_->length() == int(prev.size());  // else a row is missing
    State& st = rt_.state();
    const cudaStream_t stream = rt_.stream();
    const bool extend = !bypass_reuse && !live_bypass_reuse_ && live_identity_ == req_identity && drafter_in_step &&
                        !prev.empty() && prev.size() < n && std::equal(prev.begin(), prev.end(), ids.begin()) &&
                        images_match_prefix(live_images_, req_images, prev.size());
    const bool checkpoint = !bypass_reuse && !extend && checkpoint_identity_ == req_identity &&
                            !checkpoint_ids_.empty() && checkpoint_ids_.size() <= n &&
                            std::equal(checkpoint_ids_.begin(), checkpoint_ids_.end(), ids.begin()) &&
                            images_match_prefix(checkpoint_images_, req_images, checkpoint_ids_.size());
    const std::size_t live_match = extend ? prev.size() : (checkpoint ? checkpoint_ids_.size() : 0u);
    Parked* parked = bypass_reuse ? nullptr : find_parked(ids, req_images, live_match, req_identity);
    std::size_t start = 0;
    bool resumed_has_full_state = true;
    bool resumed_unverified_legacy = false;
    request_evictions_ = 0;
    if (parked) {
      // Pin the selected parked node across park_live() and unpark() so neither LRU eviction nor a re-entrant
      // release_parked() hook can drop the entry we are about to restore (std::list keeps node pointers stable).
      struct RestorePinGuard {
        const Parked*& keep_ref;
        bool& unpark_ref;
        RestorePinGuard(const Parked*& k, bool& u, const Parked* target) : keep_ref(k), unpark_ref(u) {
          keep_ref = target;
        }
        ~RestorePinGuard() {
          unpark_ref = false;
          keep_ref = nullptr;
        }
      } pin_guard(active_keep_, unparking_, parked);

      park_live(parked, request_evictions_);
      const ParkTier restored_tier = parked->tier;
      const bool restored_root = parked->is_root;
      unparking_ = true;
      CUDA_CHECK(cudaEventRecord(restore_start_, stream));
      const std::size_t unpark_bytes = unpark(*parked);
      const std::size_t ckpt_bytes = restore_checkpoint();
      CUDA_CHECK(cudaEventRecord(restore_end_, stream));
      unparking_ = false;
      restore_timed = true;
      start = checkpoint_ids_.size();
      stats.restored_bytes = std::uint64_t(unpark_bytes + ckpt_bytes);
      stats.reuse = restored_tier == ParkTier::Host
                        ? Reuse::HostParked
                        : (restored_root ? Reuse::RootCheckpoint : Reuse::Parked);
    } else if (extend) {
      start = prev.size();
      stats.reuse = Reuse::Extend;
      stats.restored_bytes = 0u;
      stats.restore_seconds = 0.0;
    } else if (checkpoint) {
      CUDA_CHECK(cudaEventRecord(restore_start_, stream));
      const std::size_t ckpt_bytes = restore_checkpoint();
      CUDA_CHECK(cudaEventRecord(restore_end_, stream));
      restore_timed = true;
      start = checkpoint_ids_.size();
      stats.reuse = Reuse::Checkpoint;
      stats.restored_bytes = std::uint64_t(ckpt_bytes);
    } else {
      if (!bypass_reuse) park_live(nullptr, request_evictions_);
      reset_state(st, stream);
      if (drafter_) drafter_->reset();
      tokens_in_state_.clear();
      checkpoint_ids_.clear();
      live_images_.clear();
      checkpoint_images_.clear();
      live_identity_ = req_identity;
      checkpoint_identity_ = StateIdentity{};
      live_bypass_reuse_ = bypass_reuse;
      stats.reuse = Reuse::None;
      stats.restored_bytes = 0u;
      stats.restore_seconds = 0.0;
      // Optional disk KV checkpoint resume (single-fd atomic validation + load):
      //   * Explicit --kv-ckpt-resume fails loudly on runtime/producer/media/missing-logits mismatches — requiring a
      //     verified matching reader whenever the file carries a v1 producer stamp — while preserving unstamped legacy
      //     checkpoints that lack the v1 producer trailer (legacy resumes remain isolated and are never promoted to
      //     reusable root entries).
      //   * Auto --kv-ckpt-path requires verified producer identity (weights package + ablation + act_dtype +
      //     dense_fp8 + kv_format + prefill_chunk), text-only prefix, non-spec mode, and boundary logits when
      //     pos == n; deliberate compatible case: max_ctx_at_save may differ as long as pos <= runtime.max_ctx.
      auto has_media_before = [&](int pos_limit) {
        for (const PromptImage& img : images) {
          if (img.pos < pos_limit) return true;
        }
        return false;
      };
      const bool ablation_active = rt_.ablation().active || !options_.ablation.empty();
      const bool baseline_disk_ok =
          req_identity.persona_key == 0 && req_identity.cache_namespace.empty() && !bypass_reuse && !ablation_active;
      if (!options_.kv_ckpt_resume.empty()) {
        if (!baseline_disk_ok) {
          throw std::invalid_argument(
              "--kv-ckpt-resume cannot be combined with an ablation, hooked persona, namespace, or --no-prefix-cache");
        }
        if (drafter_) {
          throw std::invalid_argument(
              "--kv-ckpt-resume is incompatible with --spec (disk checkpoint stores no DSpark drafter state)");
        }
        const auto tr = std::chrono::steady_clock::now();
        const KvCheckpointLoadResult res = load_kv_checkpoint_checked(
            st, options_.model_dir, ids, static_cast<float*>(logits_.p), options_.kv_ckpt_resume, stream,
            [&](const KvCheckpointInfo& info) -> bool {
              if (!kv_checkpoint_runtime_matches(info, req_identity)) {
                throw std::runtime_error("--kv-ckpt-resume runtime dtype/kv_format mismatch");
              }
              if (info.has_producer_identity) {
                if (!has_verified_producer_) {
                  throw std::runtime_error(
                      "--kv-ckpt-resume cannot verify stamped checkpoint producer against an unverified runtime "
                      "(tiered offload or caller-supplied weights)");
                }
                if (info.producer_sha256 != disk_producer_sha_) {
                  throw std::runtime_error(
                      "--kv-ckpt-resume producer identity mismatch (weights package, dense_fp8, or prefill_chunk)");
                }
              }
              if (info.pos > 0 && has_media_before(info.pos)) {
                throw std::invalid_argument(
                    "--kv-ckpt-resume cannot resume a prefix containing images (disk checkpoint hashes token IDs only)");
              }
              if (info.pos == int(n) && !info.has_logits) {
                throw std::runtime_error(
                    "--kv-ckpt-resume checkpoint omits boundary logits (has_logits=false) at full prompt length");
              }
              return true;
            });
        start = std::size_t(res.info.pos);
        const bool verified_producer =
            has_verified_producer_ && res.info.has_producer_identity && res.info.producer_sha256 == disk_producer_sha_;
        resumed_has_full_state = res.info.has_logits && !drafter_ && verified_producer;
        resumed_unverified_legacy = !verified_producer;
        stats.reuse = Reuse::Checkpoint;
        stats.restored_bytes = std::nullopt;  // disk payload transfer bytes not counted inside load_kv_checkpoint
        stats.restore_seconds = seconds_since(tr);
        std::fprintf(stderr, "[kv-ckpt] resumed %d / %zu tokens from %s (has_logits=%s, verified_producer=%s)\n",
                     res.info.pos, n, options_.kv_ckpt_resume.string().c_str(), res.info.has_logits ? "true" : "false",
                     verified_producer ? "true" : "false");
      } else if (has_verified_producer_ && baseline_disk_ok && !drafter_ && !options_.kv_ckpt_path.empty() &&
                 std::filesystem::exists(options_.kv_ckpt_path)) {
        try {
          const auto tr = std::chrono::steady_clock::now();
          const KvCheckpointLoadResult res = load_kv_checkpoint_checked(
              st, options_.model_dir, ids, static_cast<float*>(logits_.p), options_.kv_ckpt_path, stream,
              [&](const KvCheckpointInfo& info) -> bool {
                if (!kv_checkpoint_auto_resume_eligible(info, req_identity, disk_producer_sha_, n, options_.max_ctx,
                                                        has_media_before(info.pos))) {
                  if (info.kv_cache_mode != options_.kv_cache_mode) {
                    std::fprintf(stderr, "[kv-ckpt] skipping auto-resume %s: kv_cache_mode mismatch (ckpt=%s, engine=%s)\n",
                                 options_.kv_ckpt_path.string().c_str(), to_string(info.kv_cache_mode),
                                 to_string(options_.kv_cache_mode));
                  }
                  return false;
                }
                const auto psha = sha256_bytes(ids.data(), std::size_t(info.pos) * sizeof(std::int32_t));
                return psha == info.prompt_sha256;
              });
          if (res.loaded) {
            start = std::size_t(res.info.pos);
            const bool verified_producer =
                has_verified_producer_ && res.info.has_producer_identity &&
                res.info.producer_sha256 == disk_producer_sha_;
            resumed_has_full_state = res.info.has_logits && !drafter_ && verified_producer;
            resumed_unverified_legacy = !verified_producer;
            stats.reuse = Reuse::Checkpoint;
            stats.restored_bytes = std::nullopt;
            stats.restore_seconds = seconds_since(tr);
            std::fprintf(stderr, "[kv-ckpt] auto-resumed %d / %zu tokens from %s (has_logits=%s)\n", res.info.pos, n,
                         options_.kv_ckpt_path.string().c_str(), res.info.has_logits ? "true" : "false");
          }
        } catch (const std::exception& e) {
          // Always reset live/paged/recurrent state before cold fallback in case copying started before failure.
          reset_state(st, stream);
          if (drafter_) drafter_->reset();
          start = 0;
          resumed_has_full_state = false;
          resumed_unverified_legacy = false;
          stats.reuse = Reuse::None;
          stats.restored_bytes = 0u;
          stats.restore_seconds = 0.0;
          std::fprintf(stderr, "[kv-ckpt] ignoring incompatible existing checkpoint %s: %s\n",
                       options_.kv_ckpt_path.string().c_str(), e.what());
        }
      }
    }

    // Verified root-prefix snapshot boundary: only capture if we have parking budget, a valid verified root
    // boundary >= kMinRootTokens, no unverified legacy disk provenance, and no exact parked copy already exists.
    const std::size_t root_len =
        (!bypass_reuse && !resumed_unverified_legacy && can_park_any() && root_prefix_tokens >= int(kMinRootTokens))
            ? std::size_t(root_prefix_tokens)
            : 0u;
    const std::vector<VerifiedImageSpan> root_images =
        root_len > 0 ? filter_images_in_prefix(req_images, root_len) : std::vector<VerifiedImageSpan>{};
    bool need_root_capture =
        !resumed_unverified_legacy && root_len > 0 &&
        !has_exact_parked(ids.subspan(0, root_len), root_images, req_identity, /*mark_root=*/true, /*mark_pre_think=*/false);
    // Only promote an exact-length restored checkpoint to a reusable root when full runtime/drafter state AND
    // boundary logits at root_len - 1 are proved (never promote a logit-less or drafter-less disk resume).
    if (need_root_capture && start == root_len && stats.reuse == Reuse::Checkpoint && resumed_has_full_state) {
      capture_interior_checkpoint(ids.subspan(0, root_len), root_images, req_identity, /*is_root=*/true,
                                  /*is_pre_think=*/false, request_evictions_);
      need_root_capture = false;
    }

    // Clean-room pre-<think> (plen - 1 / pre-opener) dual-snapshot boundary for drop_thinking multi-turn reuse,
    // informed conceptually by tobi/dgx-station-autoresearch (docs/knowledge/; unlicensed — zero source code copied).
    const std::size_t pre_think_len =
        (!bypass_reuse && !resumed_unverified_legacy && can_park_any() &&
         pre_think_prefix_tokens >= int(kMinPreThinkTokens) && std::size_t(pre_think_prefix_tokens) < n)
            ? std::size_t(pre_think_prefix_tokens)
            : 0u;
    const std::vector<VerifiedImageSpan> pre_think_images =
        pre_think_len > 0 ? filter_images_in_prefix(req_images, pre_think_len) : std::vector<VerifiedImageSpan>{};
    bool need_pre_think_capture =
        !resumed_unverified_legacy && pre_think_len > 0 &&
        !has_exact_parked(ids.subspan(0, pre_think_len), pre_think_images, req_identity,
                          /*mark_root=*/(pre_think_len == root_len), /*mark_pre_think=*/true);
    if (need_pre_think_capture && start == pre_think_len && stats.reuse == Reuse::Checkpoint && resumed_has_full_state) {
      capture_interior_checkpoint(ids.subspan(0, pre_think_len), pre_think_images, req_identity,
                                  /*is_root=*/(pre_think_len == root_len), /*is_pre_think=*/true, request_evictions_);
      if (pre_think_len == root_len) need_root_capture = false;
      need_pre_think_capture = false;
    }

    st.length = int(start);  // decode steps advance the state without its host-side length
    std::size_t next_ckpt =
        options_.kv_ckpt_every > 0
            ? ((start / std::size_t(options_.kv_ckpt_every)) + 1u) * std::size_t(options_.kv_ckpt_every)
            : 0u;
    const std::size_t chunk = std::size_t(options_.prefill_chunk);
    struct Encoded {
      const PromptImage* image;
      DeviceBuffer rows;  // bf16 [>= tokens, HIDDEN]
    };
    std::deque<Encoded> encoded;  // images whose rows the chunks still need (or were queued to read)
    std::size_t next_image = 0;
    while (next_image < images.size() &&
           std::size_t(images[next_image].pos) + std::size_t(images[next_image].tokens()) <= start) {
      ++next_image;  // inside the reused prefix
    }
    std::vector<EmbedRows> rows;
    st.thermal_min_qpos = std::max(0, int(n) - 256);
    for (std::size_t s = start; s < n;) {
      std::size_t step = std::min(chunk, n - s);
      // Split at verified root / pre-<think> boundaries so sliding rings, conv states, drafter context, and exact
      // boundary logits can be snapshotted in one pass with zero recomputation.
      if (need_root_capture && s < root_len && s + step > root_len) {
        step = root_len - s;
      }
      if (need_pre_think_capture && s < pre_think_len && s + step > pre_think_len) {
        step = pre_think_len - s;
      }
      const int T = int(step);
      for (; next_image < images.size() && std::size_t(images[next_image].pos) < s + step; ++next_image) {
        const PromptImage& image = images[next_image];
        const auto t = std::chrono::steady_clock::now();
        DeviceBuffer out = vision_->encode(image.rgb->data(), image.height, image.width);
        // encode() returns with the stream idle: the rows of images that ended before this chunk have been read
        while (!encoded.empty() && std::size_t(encoded.front().image->pos + encoded.front().image->tokens()) <= s) {
          encoded.pop_front();
        }
        encoded.push_back(Encoded{&image, std::move(out)});
        stats.vision_seconds += seconds_since(t);
        ++stats.images_encoded;
      }
      rows.clear();
      for (const Encoded& e : encoded) {
        const std::int64_t first = std::max<std::int64_t>(e.image->pos, std::int64_t(s));
        const std::int64_t last = std::min<std::int64_t>(std::int64_t(e.image->pos) + e.image->tokens(), std::int64_t(s) + T);
        if (first < last) {
          rows.push_back(EmbedRows{int(first - std::int64_t(s)), int(last - first),
                                   static_cast<const ActT*>(e.rows.p) + std::size_t(first - e.image->pos) * HIDDEN});
        }
      }
      CUDA_CHECK(cudaMemcpyAsync(chunk_tokens_.p, ids.data() + s, std::size_t(T) * sizeof(std::int32_t),
                                 cudaMemcpyHostToDevice, stream));
      Tensor taps;
      if (drafter_) taps = rm(taps_.p, kActDType, {T, NUM_TAPS, HIDDEN});
      prefiller_.run(st, static_cast<const std::int32_t*>(chunk_tokens_.p), T, int(s), static_cast<float*>(logits_.p),
                     drafter_ ? &taps : nullptr, rows, rt_.active_hooks());
      if (drafter_) {
        drafter_->note_tokens(ids.subspan(s, step));  // the prompt's tokens join the drafter's shortlist
        drafter_->commit(taps, int(s));
      }
      const std::size_t done = s + step;
      if (need_root_capture && done == root_len) {
        const bool also_pre_think = (need_pre_think_capture && root_len == pre_think_len);
        capture_interior_checkpoint(ids.subspan(0, root_len), root_images, req_identity, /*is_root=*/true,
                                    also_pre_think, request_evictions_);
        need_root_capture = false;
        if (also_pre_think) need_pre_think_capture = false;
      }
      if (need_pre_think_capture && done == pre_think_len) {
        capture_interior_checkpoint(ids.subspan(0, pre_think_len), pre_think_images, req_identity, /*is_root=*/false,
                                    /*is_pre_think=*/true, request_evictions_);
        need_pre_think_capture = false;
      }
      if (!drafter_ && options_.ablation.empty() && !rt_.ablation().active && images.empty() &&
          req_identity.persona_key == 0 && req_identity.cache_namespace.empty() && !bypass_reuse &&
          !options_.kv_ckpt_path.empty()) {
        const bool sigterm = kv_checkpoint_sigterm_requested();
        const bool periodic = (options_.kv_ckpt_every > 0 && done >= next_ckpt && done < n);
        if (periodic || sigterm) {
          // Never stamp verified producer identity on checkpoints from unverified given weights or legacy descendants.
          const bool stamp_verified_producer = has_verified_producer_ && !resumed_unverified_legacy;
          const KvCheckpointProducer producer{stamp_verified_producer, options_.dense_fp8, options_.prefill_chunk,
                                              disk_producer_sha_};
          save_kv_checkpoint(st, options_.model_dir, ids.subspan(0, done), static_cast<const float*>(logits_.p),
                             options_.kv_ckpt_path, stream, stamp_verified_producer ? &producer : nullptr);
          std::fprintf(stderr, "[kv-ckpt] %s saved atomic checkpoint at pos=%zu / %zu -> %s (verified_producer=%s)\n",
                       sigterm ? "SIGTERM" : "periodic", done, n, options_.kv_ckpt_path.string().c_str(),
                       stamp_verified_producer ? "true" : "false");
          if (options_.kv_ckpt_every > 0) {
            while (next_ckpt <= done) next_ckpt += std::size_t(options_.kv_ckpt_every);
          }
          if (sigterm) {
            throw std::runtime_error("prefill interrupted by SIGTERM after saving atomic KV checkpoint");
          }
        }
      }
      s = done;
    }
    if (!encoded.empty()) CUDA_CHECK(cudaStreamSynchronize(stream));  // queued chunks read the rows freed here
    tokens_in_state_.assign(ids.begin(), ids.end());
    live_images_ = req_images;
    live_identity_ = req_identity;
    // Isolate explicit legacy-resumed descendants from all reusable state (live Extend, last-prefill Checkpoint,
    // and parked Tier-0/Tier-1 entries) until a subsequent verified cold recompute replaces the live state.
    const bool isolate_reuse = bypass_reuse || resumed_unverified_legacy;
    live_bypass_reuse_ = isolate_reuse;
    if (isolate_reuse) {
      checkpoint_ids_.clear();
      checkpoint_images_.clear();
      checkpoint_identity_ = StateIdentity{};
    } else if (start < n) {
      save_checkpoint();
    }
    stats.reused_tokens = int(start);
    stats.cache_evictions = request_evictions_;
  }

  // Two-tier bounded conversation & root-prefix parking (stored in std::list for stable node addresses/iterators
  // across concurrent-tier LRU evictions and demotions).
  // Tier 0 (VRAM): up to park_budget_ bytes, fast D2D copies, dropped on VRAM pressure.
  // Tier 1 (Pinned Host RAM): up to host_park_budget_ bytes, async PCIe D2H/H2D DMA, strict LRU eviction,
  //   graceful fallback under host memory pressure, survives GPU VRAM pressure (0 bytes of VRAM).
  // Every entry is keyed by full StateIdentity + exact token IDs + verified image SHA-256 spans.
  // Eviction semantics:
  //   - vram_evictions: Tier-0 VRAM entries dropped (capacity drop without demotion, VRAM OOM release, or disable).
  //   - host_evictions: Tier-1 Host entries dropped (capacity LRU or host pinned OOM retry).
  //   - host_demotions: Tier-0 -> Tier-1 moves (preserved in Tier 1, NOT counted as evictions).
  //   - Superseded same-conversation prefix replacements are NOT counted as capacity evictions.
  enum class ParkTier : std::uint8_t { Vram = 0, Host = 1 };

  struct Parked {
    std::vector<std::int32_t> ids, context;
    std::vector<VerifiedImageSpan> images;
    StateIdentity identity;
    std::uint64_t id_hash = 0;
    std::uint64_t prefix_hash = 0;
    bool is_root = false;       // root checkpoints are never erased as superseded by longer child extensions
    bool is_pre_think = false;  // pre-<think> dual snapshots survive same-turn full-prompt parking
    ParkTier tier = ParkTier::Vram;
    DeviceBuffer vram_data;
    PinnedHostBuffer host_data;
    std::size_t bytes = 0;
    std::uint64_t used = 0;

    void* ptr() noexcept { return tier == ParkTier::Vram ? vram_data.p : host_data.data(); }
    const void* ptr() const noexcept { return tier == ParkTier::Vram ? vram_data.p : host_data.data(); }
  };
  static constexpr std::size_t kMinParked = 256;       // shorter non-root prompts are cheaper to prefill than to keep
  static constexpr std::size_t kMinRootTokens = 64;    // skip bare ~12-tok effort-only prefixes with no system/tools
  static constexpr std::size_t kMinPreThinkTokens = 16;  // dual-snapshot pre-<think> boundary for drop_thinking turns
  static constexpr std::uint64_t kHostSafetyReserveBytes = std::uint64_t(256) << 20;  // keep >=256 MiB host RAM free

  bool can_park_any() const noexcept { return park_budget_ > 0 || host_park_budget_ > 0; }

  // the layout of a parked copy of n tokens: {offset, bytes} of each drafter region, logits, full rows
  struct ParkLayout {
    std::array<Drafter::Region, 3> drafter{};
    std::size_t drafter_off[3] = {}, logits = 0, rows = 0, bytes = 0;
  };
  ParkLayout park_layout(int n) const {
    ParkLayout l;
    std::size_t off = checkpoint_drafter_;
    if (drafter_) {
      l.drafter = drafter_->checkpoint_regions(n);
      for (int i = 0; i < 3; ++i) l.drafter_off[i] = off, off += carved(l.drafter[i].bytes);
    }
    l.logits = off;
    l.rows = off + carved(logits_.bytes);
    l.bytes = l.rows + rt_.full_rows_bytes(n);
    return l;
  }

  void refresh_cache_usage_locked() noexcept {
    std::size_t v_used = 0, h_used = 0;
    std::uint64_t v_cnt = 0, h_cnt = 0, r_cnt = 0;
    for (const Parked& p : parked_) {
      if (p.tier == ParkTier::Vram) {
        v_used += p.bytes;
        ++v_cnt;
      } else {
        h_used += p.bytes;
        ++h_cnt;
      }
      if (p.is_root) ++r_cnt;
    }
    cache_stats_.vram_budget_bytes = park_budget_;
    cache_stats_.host_budget_bytes = host_park_budget_;
    cache_stats_.vram_used_bytes = v_used;
    cache_stats_.host_used_bytes = h_used;
    cache_stats_.vram_peak_bytes = std::max(cache_stats_.vram_peak_bytes, v_used);
    cache_stats_.host_peak_bytes = std::max(cache_stats_.host_peak_bytes, h_used);
    cache_stats_.vram_entries = v_cnt;
    cache_stats_.host_entries = h_cnt;
    cache_stats_.root_entries = r_cnt;
  }

  PrefixCacheStats cache_stats_locked() const noexcept { return cache_stats_; }

  bool has_exact_parked(std::span<const std::int32_t> prefix, const std::vector<VerifiedImageSpan>& imgs,
                        const StateIdentity& identity, bool mark_root, bool mark_pre_think = false) {
    const std::uint64_t ih = hash_state_identity(identity);
    const std::uint64_t ph = hash_token_prefix(prefix);
    for (Parked& p : parked_) {
      if (p.id_hash == ih && p.prefix_hash == ph && p.ids.size() == prefix.size() && p.identity == identity &&
          p.images == imgs && std::equal(p.ids.begin(), p.ids.end(), prefix.begin())) {
        if (mark_root) p.is_root = true;
        if (mark_pre_think) p.is_pre_think = true;
        p.used = ++clock_;
        refresh_cache_usage_locked();
        return true;
      }
    }
    return false;
  }

  // Longest exact parked prefix of `ids` matching `identity` and verified `req_images` with length > `live`.
  // Prefers Tier 0 (VRAM) over Tier 1 (Host) on equal length.
  Parked* find_parked(std::span<const std::int32_t> ids, const std::vector<VerifiedImageSpan>& req_images,
                      std::size_t live, const StateIdentity& identity) {
    const std::uint64_t ih = hash_state_identity(identity);
    Parked* best = nullptr;
    for (Parked& p : parked_) {
      const std::size_t min_len = p.is_root ? kMinRootTokens : (p.is_pre_think ? kMinPreThinkTokens : kMinParked);
      if (p.id_hash != ih || p.ids.size() < min_len || p.ids.size() <= live || p.ids.size() > ids.size()) continue;
      if (best && p.ids.size() < best->ids.size()) continue;
      if (best && p.ids.size() == best->ids.size() && best->tier == ParkTier::Vram) continue;
      if (p.identity == identity && std::equal(p.ids.begin(), p.ids.end(), ids.begin()) &&
          images_match_prefix(p.images, req_images, p.ids.size())) {
        best = &p;
      }
    }
    return best;
  }

  // The release hook (core/arena.h): invoked outside arena.cu's registry lock by THIS generator (same thread,
  // holding mutex_) or by ANOTHER generator on another thread. Never deadlocks or races with an active request,
  // never drops a pinned pending restore (`active_keep_`), and preserves Tier-1 pinned host entries (0 VRAM).
  bool release_parked() {
    const bool same_thread = (active_owner_.load(std::memory_order_acquire) == std::this_thread::get_id());
    std::unique_lock<std::mutex> lk;
    if (!same_thread) {
      lk = std::unique_lock<std::mutex>(mutex_, std::try_to_lock);
      if (!lk.owns_lock()) return false;  // another thread is mid-request on this generator; skip safely
    }
    if (parking_ || unparking_) return false;
    bool any_vram = false;
    for (const Parked& p : parked_) {
      if (p.tier == ParkTier::Vram && &p != active_keep_) {
        any_vram = true;
        break;
      }
    }
    if (!any_vram) return false;
    cudaStreamSynchronize(rt_.stream());  // copies from or into parked buffers may be queued
    std::size_t dropped = 0;
    for (auto it = parked_.begin(); it != parked_.end();) {
      if (it->tier == ParkTier::Vram && &(*it) != active_keep_) {
        it = parked_.erase(it);
        ++dropped;
      } else {
        ++it;
      }
    }
    if (same_thread) request_evictions_ += int(dropped);
    cache_stats_.vram_evictions += dropped;
    ++cache_stats_.vram_pressure_releases;
    refresh_cache_usage_locked();
    std::fprintf(stderr, "device memory low: released %zu VRAM parked conversation(s)\n", dropped);
    return dropped > 0;
  }

  std::size_t tier_used_bytes(ParkTier tier, const Parked* keep_entry, std::size_t* kept_out = nullptr) const noexcept {
    std::size_t total = 0, kept_bytes = 0;
    for (const Parked& p : parked_) {
      if (p.tier != tier) continue;
      total += p.bytes;
      if (keep_entry && &p == keep_entry) kept_bytes += p.bytes;
    }
    if (kept_out) *kept_out = kept_bytes;
    return total;
  }

  // Attempt to allocate a PinnedHostBuffer of `bytes` within `host_park_budget_`, evicting Tier-1 LRU entries
  // as needed and degrading gracefully under host memory pressure (never throws). Because `parked_` is a
  // std::list, erasing any Tier-1 entry NEVER invalidates caller iterators or `keep_entry`.
  bool alloc_host_park_slot(std::size_t bytes, const Parked* keep_entry, PinnedHostBuffer& out, int& req_evictions) {
    if (host_park_budget_ == 0 || bytes == 0) return false;
    auto kept = [&](const Parked& p) { return keep_entry && &p == keep_entry; };
    std::size_t kept_host = 0;
    std::size_t host_used = tier_used_bytes(ParkTier::Host, keep_entry, &kept_host);
    if (kept_host + bytes > host_park_budget_) return false;

    auto evict_one_host_lru = [&]() -> bool {
      auto lru = parked_.end();
      for (auto it = parked_.begin(); it != parked_.end(); ++it) {
        if (it->tier == ParkTier::Host && !kept(*it) && (lru == parked_.end() || it->used < lru->used)) lru = it;
      }
      if (lru == parked_.end()) return false;
      CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));  // ensure no in-flight H2D/D2H touches the buffer being freed
      host_used -= lru->bytes;
      parked_.erase(lru);
      ++cache_stats_.host_evictions;
      ++req_evictions;
      return true;
    };

    while (host_used + bytes > host_park_budget_) {
      if (!evict_one_host_lru()) return false;
    }

    // Respect OS MemAvailable safety margin before pinning new host RAM.
    const std::uint64_t avail = mem_available_bytes();
    if (avail > 0 && avail < kHostSafetyReserveBytes + bytes) {
      std::uint64_t cur_avail = avail;
      while (cur_avail < kHostSafetyReserveBytes + bytes && evict_one_host_lru()) {
        cur_avail = mem_available_bytes();
      }
      if (cur_avail > 0 && cur_avail < kHostSafetyReserveBytes + bytes) {
        ++cache_stats_.host_alloc_failures;
        refresh_cache_usage_locked();
        std::fprintf(stderr, "prefix-cache: skipped host park of %.1f MiB (MemAvailable %.1f MiB below safety reserve)\n",
                     double(bytes) / (1024.0 * 1024.0), double(cur_avail) / (1024.0 * 1024.0));
        return false;
      }
    }

    try {
      out = PinnedHostBuffer(bytes);
      return true;
    } catch (const std::exception& e) {
      cudaGetLastError();  // clear sticky allocation error
      bool freed_any = false;
      while (evict_one_host_lru()) freed_any = true;
      if (freed_any) {
        try {
          out = PinnedHostBuffer(bytes);
          return true;
        } catch (const std::exception&) {
          cudaGetLastError();
        }
      }
      ++cache_stats_.host_alloc_failures;
      refresh_cache_usage_locked();
      std::fprintf(stderr, "prefix-cache: host pinned allocation failed (%.1f MiB): %s (continuing without parking)\n",
                   double(bytes) / (1024.0 * 1024.0), e.what());
      return false;
    }
  }

  // Demote a Tier-0 VRAM list node into Tier-1 pinned host RAM instead of dropping it, when budget allows.
  // `victim` is a stable std::list iterator and remains valid even if alloc_host_park_slot evicts earlier nodes
  // or fails allocation.
  bool try_demote_to_host(std::list<Parked>::iterator victim, const Parked* keep_entry, int& req_evictions) {
    if (host_park_budget_ == 0 || victim == parked_.end() || victim->tier != ParkTier::Vram ||
        &(*victim) == keep_entry) {
      return false;
    }
    PinnedHostBuffer hbuf;
    if (!alloc_host_park_slot(victim->bytes, keep_entry, hbuf, req_evictions)) return false;
    const cudaStream_t s = rt_.stream();
    CUDA_CHECK(cudaMemcpyAsync(hbuf.data(), victim->vram_data.p, victim->bytes, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));  // D2H must finish before releasing victim->vram_data
    cache_stats_.d2h_park_bytes += victim->bytes;  // exact cudaMemcpyAsync transfer size
    victim->vram_data = DeviceBuffer();
    victim->host_data = std::move(hbuf);
    victim->tier = ParkTier::Host;
    ++cache_stats_.host_demotions;
    refresh_cache_usage_locked();
    return true;
  }

  // Copies the current packed checkpoint in `checkpoint_` plus full rows [0, n) from `rt_.state()` into a new
  // Tier-0 VRAM or Tier-1 pinned host RAM entry. Never fails the request and never evicts `keep_entry`.
  void store_parked_from_checkpoint(std::span<const std::int32_t> ids, const std::vector<VerifiedImageSpan>& imgs,
                                    const StateIdentity& identity, bool is_root, bool is_pre_think,
                                    const Parked* keep_entry, int& req_evictions) {
    const std::size_t n = ids.size();
    const std::size_t min_len = is_root ? kMinRootTokens : (is_pre_think ? kMinPreThinkTokens : kMinParked);
    if (!can_park_any() || n < min_len) return;
    if (has_exact_parked(ids, imgs, identity, is_root, is_pre_think)) return;

    auto kept = [&](const Parked& p) { return keep_entry && &p == keep_entry; };

    // A non-root parked prefix of this conversation (same StateIdentity & verified images) is superseded by it.
    // Root checkpoints (`p.is_root == true`) are NEVER erased as superseded so forks immediately after the
    // root boundary still hit the root checkpoint even after a sibling conversation grows longer.
    // Likewise, pre-<think> dual snapshots (`p.is_pre_think == true`) are NOT superseded by a full-prompt
    // (`!is_pre_think`) park from the same turn; they are only superseded when a later turn captures a longer
    // pre-<think> snapshot (`is_pre_think == true`) of the same conversation.
    if (!is_root) {
      auto is_superseded = [&](const Parked& p) {
        if (kept(p) || p.is_root || p.ids.size() >= n || !(p.identity == identity)) return false;
        if (p.is_pre_think && !is_pre_think) return false;
        if (!p.is_pre_think && is_pre_think) return false;
        return std::equal(p.ids.begin(), p.ids.end(), ids.begin()) && images_match_prefix(p.images, imgs, p.ids.size());
      };
      bool any_superseded = false;
      for (const Parked& p : parked_) {
        if (is_superseded(p)) {
          any_superseded = true;
          break;
        }
      }
      if (any_superseded) {
        CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
        for (auto it = parked_.begin(); it != parked_.end();) {
          if (is_superseded(*it)) {
            it = parked_.erase(it);
          } else {
            ++it;
          }
        }
        refresh_cache_usage_locked();
      }
    }

    const ParkLayout l = park_layout(int(n));
    Parked entry;
    entry.ids.assign(ids.begin(), ids.end());
    entry.images = imgs;
    entry.identity = identity;
    entry.id_hash = hash_state_identity(identity);
    entry.prefix_hash = hash_token_prefix(ids);
    entry.is_root = is_root;
    entry.is_pre_think = is_pre_think;
    entry.bytes = l.bytes;

    bool allocated = false;
    // Try Tier 0 (VRAM) first if budget fits.
    if (park_budget_ > 0) {
      std::size_t kept_vram = 0;
      std::size_t vram_used = tier_used_bytes(ParkTier::Vram, keep_entry, &kept_vram);
      if (kept_vram + l.bytes <= park_budget_) {
        while (vram_used + l.bytes > park_budget_) {
          auto lru = parked_.end();
          for (auto it = parked_.begin(); it != parked_.end(); ++it) {
            if (it->tier == ParkTier::Vram && !kept(*it) && (lru == parked_.end() || it->used < lru->used)) lru = it;
          }
          if (lru == parked_.end()) break;
          const std::size_t victim_bytes = lru->bytes;
          if (try_demote_to_host(lru, keep_entry, req_evictions)) {
            vram_used -= victim_bytes;
          } else {
            // `lru` remains valid in std::list even if alloc_host_park_slot evicted earlier Tier-1 nodes.
            CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
            vram_used -= victim_bytes;
            parked_.erase(lru);
            ++cache_stats_.vram_evictions;
            ++req_evictions;
          }
        }
        if (vram_used + l.bytes <= park_budget_) {
          try {
            parking_ = true;  // a failure here must not trigger release_parked()
            entry.vram_data = DeviceBuffer(l.bytes);
            parking_ = false;
            entry.tier = ParkTier::Vram;
            allocated = true;
          } catch (const std::exception& e) {
            parking_ = false;
            std::fprintf(stderr, "VRAM conversation parking disabled: %s\n", e.what());
            cudaGetLastError();  // clear sticky error
            CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
            park_budget_ = 0;
            std::size_t dropped = 0;
            for (auto it = parked_.begin(); it != parked_.end();) {
              if (it->tier == ParkTier::Vram && !kept(*it)) {
                it = parked_.erase(it);
                ++dropped;
              } else {
                ++it;
              }
            }
            req_evictions += int(dropped);
            cache_stats_.vram_evictions += dropped;
            refresh_cache_usage_locked();
          }
        }
      }
    }

    // Fall back to Tier 1 (Pinned Host RAM) if Tier 0 was disabled, too small, or failed allocation.
    if (!allocated && host_park_budget_ > 0) {
      PinnedHostBuffer hbuf;
      if (alloc_host_park_slot(l.bytes, keep_entry, hbuf, req_evictions)) {
        entry.host_data = std::move(hbuf);
        entry.tier = ParkTier::Host;
        allocated = true;
      }
    }
    if (!allocated) {
      refresh_cache_usage_locked();
      return;
    }

    char* dst = static_cast<char*>(entry.ptr());
    const char* c = static_cast<const char*>(checkpoint_.p);
    const cudaStream_t s = rt_.stream();
    const cudaMemcpyKind kind = (entry.tier == ParkTier::Vram) ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;
    std::size_t copied = 0;
    CUDA_CHECK(cudaMemcpyAsync(dst, c, checkpoint_drafter_, kind, s));
    copied += checkpoint_drafter_;
    for (int i = 0; i < 3 && drafter_; ++i) {
      if (l.drafter[i].bytes > 0) {
        CUDA_CHECK(cudaMemcpyAsync(dst + l.drafter_off[i], c + checkpoint_drafter_ + l.drafter[i].offset,
                                   l.drafter[i].bytes, kind, s));
        copied += l.drafter[i].bytes;
      }
    }
    CUDA_CHECK(cudaMemcpyAsync(dst + l.logits, c + checkpoint_logits_, logits_.bytes, kind, s));
    copied += logits_.bytes;
    copied += rt_.save_full_rows(dst + l.rows, int(n));
    if (drafter_) entry.context = drafter_->checkpoint_context();
    entry.used = ++clock_;
    if (entry.tier == ParkTier::Vram) cache_stats_.d2d_park_bytes += copied;
    else cache_stats_.d2h_park_bytes += copied;
    parked_.push_back(std::move(entry));
    refresh_cache_usage_locked();
  }

  // Parks the live conversation's checkpoint (from checkpoint_ + live full rows [0, n)).
  void park_live(const Parked* keep_entry, int& req_evictions) {
    if (checkpoint_ids_.empty()) return;
    store_parked_from_checkpoint(checkpoint_ids_, checkpoint_images_, checkpoint_identity_, /*is_root=*/false,
                                 /*is_pre_think=*/false, keep_entry, req_evictions);
  }

  // Captures the live state at an exact verified interior boundary (root-prefix or pre-<think> dual snapshot)
  // right after prefilling to it. Uses the pre-allocated fixed `checkpoint_` device staging buffer (zero dynamic
  // device staging allocation) and books the exact live-to-staging D2D bytes copied into `cache_stats_.d2d_park_bytes`.
  void capture_interior_checkpoint(std::span<const std::int32_t> prefix_ids,
                                   const std::vector<VerifiedImageSpan>& prefix_imgs, const StateIdentity& identity,
                                   bool is_root, bool is_pre_think, int& req_evictions) {
    char* p = static_cast<char*>(checkpoint_.p);
    std::size_t staging_d2d = rt_.save_checkpoint(p);
    if (drafter_) staging_d2d += drafter_->save_checkpoint(p + checkpoint_drafter_);
    CUDA_CHECK(cudaMemcpyAsync(p + checkpoint_logits_, logits_.p, logits_.bytes, cudaMemcpyDeviceToDevice,
                               rt_.stream()));
    staging_d2d += logits_.bytes;
    cache_stats_.d2d_park_bytes += staging_d2d;
    store_parked_from_checkpoint(prefix_ids, prefix_imgs, identity, is_root, is_pre_think, nullptr, req_evictions);
  }

  // Puts a parked conversation (VRAM or pinned host RAM) back into the fixed `checkpoint_` staging buffer and
  // restores its full rows into the target caches. Entry stays parked. Returns exact bytes copied via cudaMemcpyAsync.
  std::size_t unpark(Parked& p) {
    const int n = int(p.ids.size());
    const ParkLayout l = park_layout(n);
    const char* src = static_cast<const char*>(p.ptr());
    char* c = static_cast<char*>(checkpoint_.p);
    const cudaStream_t s = rt_.stream();
    const cudaMemcpyKind kind = (p.tier == ParkTier::Vram) ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
    std::size_t copied = 0;
    CUDA_CHECK(cudaMemcpyAsync(c, src, checkpoint_drafter_, kind, s));
    copied += checkpoint_drafter_;
    for (int i = 0; i < 3 && drafter_; ++i) {
      if (l.drafter[i].bytes > 0) {
        CUDA_CHECK(cudaMemcpyAsync(c + checkpoint_drafter_ + l.drafter[i].offset, src + l.drafter_off[i],
                                   l.drafter[i].bytes, kind, s));
        copied += l.drafter[i].bytes;
      }
    }
    CUDA_CHECK(cudaMemcpyAsync(c + checkpoint_logits_, src + l.logits, logits_.bytes, kind, s));
    copied += logits_.bytes;
    copied += rt_.restore_full_rows(src + l.rows, n);
    if (drafter_) drafter_->adopt_checkpoint(c + checkpoint_drafter_, n, p.context);
    checkpoint_ids_ = p.ids;
    checkpoint_images_ = p.images;
    checkpoint_identity_ = p.identity;
    p.used = ++clock_;
    if (p.tier == ParkTier::Vram) cache_stats_.d2d_restore_bytes += copied;
    else cache_stats_.h2d_restore_bytes += copied;
    return copied;
  }

  // The checkpoint (on the device): target state (Runtime::save_checkpoint) | drafter context
  // (Drafter::save_checkpoint) | logits of the last prompt token.
  void save_checkpoint() {
    char* p = static_cast<char*>(checkpoint_.p);
    rt_.save_checkpoint(p);
    if (drafter_) drafter_->save_checkpoint(p + checkpoint_drafter_);
    CUDA_CHECK(cudaMemcpyAsync(p + checkpoint_logits_, logits_.p, logits_.bytes, cudaMemcpyDeviceToDevice,
                               rt_.stream()));
    checkpoint_ids_ = tokens_in_state_;
    checkpoint_images_ = live_images_;
    checkpoint_identity_ = live_identity_;
  }

  // Restores the saved checkpoint into live device state and returns exact bytes copied via cudaMemcpyAsync.
  std::size_t restore_checkpoint() {
    const char* p = static_cast<const char*>(checkpoint_.p);
    std::size_t copied = rt_.restore_checkpoint(p);
    if (drafter_) copied += drafter_->restore_checkpoint(p + checkpoint_drafter_);
    CUDA_CHECK(cudaMemcpyAsync(logits_.p, p + checkpoint_logits_, logits_.bytes, cudaMemcpyDeviceToDevice,
                               rt_.stream()));
    copied += logits_.bytes;
    cache_stats_.d2d_restore_bytes += copied;
    tokens_in_state_ = checkpoint_ids_;
    live_images_ = checkpoint_images_;
    live_identity_ = checkpoint_identity_;
    live_bypass_reuse_ = false;
    return copied;
  }

  static std::size_t carved(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

  // engine._sample with a host synchronisation (the speculative loop's first anchor): argmax at
  // temperature <= 0, else one draw from engine._probs.
  std::int32_t sample(const float* logits, const Sampling& sampling, head::SamplerRng& rng) {
    const head::SamplingParams p = to_head_params(sampling);
    head::sample(logits, 1, UNPADDED_VOCAB, UNPADDED_VOCAB, p, rng, static_cast<std::int32_t*>(token_.p),
                 rt_.stream());
    CUDA_CHECK(cudaMemcpyAsync(host_token_.data(), token_.p, sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                               rt_.stream()));
    CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
    return *static_cast<const std::int32_t*>(host_token_.data());
  }

  bool compact_active_state_arm3(State& st, int& active_len, std::vector<std::int64_t>& active_lpos,
                                 std::span<const std::int32_t> prompt,
                                 const std::array<std::vector<ActT>, NUM_FULL_VISITS>& obs_q,
                                 const thermal1021::CompactionPolicyConfig& cfg,
                                 thermal1021::DeepMetalRamStore& ram_store, int logical_pos,
                                 const std::string& req_sha, const std::string& model_sha) {
    const cudaStream_t stream = rt_.stream();
    const int aging_begin = cfg.n_sinks;
    const int aging_end = active_len - cfg.recent_tail;
    const int aging_toks = aging_end - aging_begin;
    const int mp = cfg.micro_page_tokens;
    const int n_pages = (aging_toks > 0) ? (aging_toks / mp) : 0;
    if (n_pages <= 0) return false;
    const int aging_aligned_toks = n_pages * mp;
    const int tail_start = aging_begin + aging_aligned_toks;
    const int tail_len = active_len - tail_start;
    const std::size_t row_b = st.full_row_bytes();
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Pass 1: stream aging pages per visit & micro-page (peak scratch <= 4 MiB instead of 4.59 GiB).
    const auto raw_scores = score_elastic_aging_pages_streamed(st, aging_begin, obs_q, n_pages, mp);
    std::vector<thermal1021::AgingPageInput> page_inputs(static_cast<std::size_t>(n_pages));
    for (int p = 0; p < n_pages; ++p) {
      const int row0 = p * mp;
      const std::int64_t l0 = active_lpos[std::size_t(aging_begin + row0)];
      const std::int64_t l1 = active_lpos[std::size_t(aging_begin + row0 + mp - 1)] + 1;
      page_inputs[std::size_t(p)] = {
          p,
          l0,
          l1,
          raw_scores[std::size_t(p)].attn_score,
          raw_scores[std::size_t(p)].salience_score,
          /*has_structured_ledger_tag=*/false,
          /*ledger_commit_verified=*/false,
          /*measurement_complete=*/true,
      };
    }

    const auto plan = thermal1021::plan_compaction_step(cfg, active_len, page_inputs, "elastic-arm3", req_sha,
                                                        model_sha, "runtime", logical_pos);
    std::vector<int> keep_pages, park_pages;
    for (int p = 0; p < n_pages; ++p) {
      const auto& dec = plan.decisions[std::size_t(p)];
      if (dec.action == thermal1021::StorageAction::HotVram) {
        keep_pages.push_back(p);
      } else {
        park_pages.push_back(p);
      }
    }

    // Pass 2: stream Q4_0 packing and host-RAM parking one micro-page at a time (peak scratch <= 4 MiB).
    if (!park_pages.empty()) {
      const int n_sub = (mp + thermal1021::kSubBlockTokens - 1) / thermal1021::kSubBlockTokens;
      const std::size_t half_b = std::size_t(NUM_FULL_VISITS) * std::size_t(mp) * std::size_t(thermal1021::kQ4RowBytes);
      std::vector<std::uint8_t> raw_page;
      std::vector<float> f32_page;
      std::vector<std::uint8_t> packed(half_b * 2);
      std::vector<std::uint16_t> cent(std::size_t(n_sub) * std::size_t(NUM_FULL_VISITS) * std::size_t(KV_DIM), 0);

      for (int p : park_pages) {
        const int row0 = aging_begin + p * mp;
        std::fill(cent.begin(), cent.end(), std::uint16_t(0));
        for (int fi = 0; fi < NUM_FULL_VISITS; ++fi) {
          // Key page: download -> dequant -> Q4_0 pack + sub-block centroids
          elastic_download_kv_rows_raw(st, false, fi, row0, mp, raw_page);
          elastic_dequant_raw_kv_to_f32(raw_page, st.kv_fp8, mp, f32_page);
          std::uint8_t* kdst =
              packed.data() + std::size_t(fi) * std::size_t(mp) * std::size_t(thermal1021::kQ4RowBytes);
          for (int t = 0; t < mp; ++t) {
            thermal1021::pack_q4_0_row(f32_page.data() + std::size_t(t) * KV_DIM,
                                       kdst + std::size_t(t) * thermal1021::kQ4RowBytes);
          }
          for (int sb = 0; sb < n_sub; ++sb) {
            const int t0 = sb * thermal1021::kSubBlockTokens;
            const int t1 = std::min(mp, t0 + thermal1021::kSubBlockTokens);
            std::array<double, KV_DIM> mean_k{};
            for (int t = t0; t < t1; ++t) {
              const float* kr = f32_page.data() + std::size_t(t) * KV_DIM;
              for (int c = 0; c < KV_DIM; ++c) mean_k[std::size_t(c)] += double(kr[c]);
            }
            const double inv_n = 1.0 / double(std::max(1, t1 - t0));
            std::uint16_t* cdst =
                cent.data() + (std::size_t(sb) * std::size_t(NUM_FULL_VISITS) + std::size_t(fi)) * KV_DIM;
            for (int c = 0; c < KV_DIM; ++c) {
              cdst[c] = thermal1021::f32_to_fp16_bits(float(mean_k[std::size_t(c)] * inv_n));
            }
          }
          // Value page: download -> dequant -> Q4_0 pack (reuses raw_page and f32_page)
          elastic_download_kv_rows_raw(st, true, fi, row0, mp, raw_page);
          elastic_dequant_raw_kv_to_f32(raw_page, st.kv_fp8, mp, f32_page);
          std::uint8_t* vdst =
              packed.data() + half_b + std::size_t(fi) * std::size_t(mp) * std::size_t(thermal1021::kQ4RowBytes);
          for (int t = 0; t < mp; ++t) {
            thermal1021::pack_q4_0_row(f32_page.data() + std::size_t(t) * KV_DIM,
                                       vdst + std::size_t(t) * thermal1021::kQ4RowBytes);
          }
        }

        const auto& dec = plan.decisions[std::size_t(p)];
        const auto tag = dec.receipt.has_value() ? dec.receipt->routing_tag : std::nullopt;
        std::vector<std::int32_t> page_toks;
        if (dec.logical_start >= 0 && dec.logical_start < std::int64_t(prompt.size())) {
          const std::int64_t tok_hi = std::min<std::int64_t>(std::int64_t(prompt.size()), dec.logical_start + mp);
          page_toks.reserve(std::size_t(tok_hi - dec.logical_start));
          for (std::int64_t pos = dec.logical_start; pos < tok_hi; ++pos) {
            if (prompt[std::size_t(pos)] >= 0) page_toks.push_back(prompt[std::size_t(pos)]);
          }
        }
        const std::uint64_t spill_io_before = ram_store.spill_io_errors();
        const int pid = ram_store.park_page_q4(dec.logical_start, mp, packed, cent, dec.thermal_score,
                                               /*basin_score=*/0.0, dec.action, tag, /*taboo_suppressed=*/false,
                                               &page_toks);
        if (pid < 0) {
          if (ram_store.spill_io_errors() != spill_io_before) {
            throw std::runtime_error("elastic-arm3 NVMe spill write failed while parking Q4_0 KV page (" +
                                     options_.elastic_nvme_spill_file.string() + ")");
          }
          throw std::runtime_error("elastic-arm3 host RAM cap exceeded while parking Q4_0 KV page");
        }
      }
    }

    const int new_active_len = cfg.n_sinks + int(keep_pages.size()) * mp + tail_len;
    std::vector<std::int64_t> new_lpos;
    new_lpos.reserve(std::size_t(new_active_len));
    for (int i = 0; i < cfg.n_sinks; ++i) new_lpos.push_back(active_lpos[std::size_t(i)]);
    for (int kp : keep_pages) {
      for (int t = 0; t < mp; ++t) new_lpos.push_back(active_lpos[std::size_t(aging_begin + kp * mp + t)]);
    }
    for (int i = 0; i < tail_len; ++i) new_lpos.push_back(active_lpos[std::size_t(tail_start + i)]);

    // Pass 3: compact kept pages + tail back into VRAM using ONE reusable buffer (<= vram_target_tokens * row_b),
    // processing K then V synchronously per visit (eliminates both multi-GiB staging and host-buffer reuse hazards).
    const std::size_t kept_and_tail_b = std::size_t(int(keep_pages.size()) * mp + tail_len) * row_b;
    const std::size_t tail_b = std::size_t(tail_len) * row_b;
    const std::size_t page_b = std::size_t(mp) * row_b;
    std::vector<std::uint8_t> dst_buf(kept_and_tail_b);
    for (int fi = 0; fi < NUM_FULL_VISITS; ++fi) {
      for (int is_v = 0; is_v < 2; ++is_v) {
        char* base = static_cast<char*>(is_v ? st.v_full_at(fi).data : st.k_full_at(fi).data);
        std::size_t off_b = 0;
        for (int kp : keep_pages) {
          CUDA_CHECK(cudaMemcpy(dst_buf.data() + off_b, base + std::size_t(aging_begin + kp * mp) * row_b, page_b,
                                cudaMemcpyDeviceToHost));
          off_b += page_b;
        }
        if (tail_b > 0) {
          CUDA_CHECK(cudaMemcpy(dst_buf.data() + off_b, base + std::size_t(tail_start) * row_b, tail_b,
                                cudaMemcpyDeviceToHost));
        }
        if (kept_and_tail_b > 0) {
          CUDA_CHECK(cudaMemcpy(base + std::size_t(cfg.n_sinks) * row_b, dst_buf.data(), kept_and_tail_b,
                                cudaMemcpyHostToDevice));
        }
      }
    }
    active_len = new_active_len;
    active_lpos = std::move(new_lpos);
    return true;
  }

  void generate_elastic_arm3(const Prompt& full_prompt, int image_tokens, int max_new_tokens,
                             const Sampling& sampling, head::SamplerRng& rng,
                             std::span<const std::int32_t> stop_ids,
                             const std::function<bool(std::span<const std::int32_t>)>& on_tokens,
                             const PrefillCallback& on_prefill, bool bypass_reuse,
                             const ElasticKvAdmission& admission, GenerateStats& stats) {
    const std::span<const std::int32_t> prompt = full_prompt.ids;
    const int n = int(prompt.size());
    const cudaStream_t stream = rt_.stream();
    State& st = rt_.state();
    auto t = std::chrono::steady_clock::now();

    request_evictions_ = 0;
    if (!bypass_reuse) park_live(nullptr, request_evictions_);
    forget_state();
    reset_state(st, stream);

    thermal1021::CompactionPolicyConfig cfg;
    cfg.arm = thermal1021::CompactionArm::ThermalLedgerDeepMetal;  // Arm3; Repulsor strictly OFF
    cfg.n_sinks = thermal1021::kDefaultSinks;
    cfg.recent_tail = thermal1021::kDefaultRecentTail;
    cfg.micro_page_tokens = thermal1021::kDefaultMicroPageTokens;
    const int elastic_chunk = elastic_prefill_chunk(options_.max_ctx, options_.prefill_chunk);
    const ElasticKvTuning tuning = elastic_tuning();
    const ElasticKvWindow window = resolve_elastic_window(options_.max_ctx, options_.prefill_chunk, tuning);
    const bool window_overridden = (tuning.vram_max_tokens != 0 || tuning.vram_target_tokens != 0);
    cfg.vram_max_tokens = window.vram_max_tokens;
    cfg.vram_target_tokens = window.vram_target_tokens;
    cfg.rehydrate_top_k_pages = 8;
    cfg.use_post_rope_homology = false;

    // Keep runtime DeepMetalRamStore + working set strictly within the admitted <=80% host RAM budget.
    const std::uint64_t ram_cap = admission.admitted_store_ram_bytes;
    const std::string req_sha = thermal1021::sha256_hex(prompt.data(), prompt.size() * sizeof(std::int32_t));
    const std::string model_sha = sha256_array_hex(base_identity_.model_sha256);

    StateIdentity req_identity = base_identity_;
    if (sampling.persona && !sampling.persona->is_unhooked()) {
      req_identity.persona_key = sampling.persona->cache_key;
      req_identity.persona_fingerprint = sampling.persona->fingerprint_sha256;
    }
    req_identity.cache_namespace = full_prompt.cache_namespace;

    // Split off the trailing query window [body_end .. n) so Top-K rehydrated pages from DeepMetal Host-RAM
    // are injected BEFORE the final query/turn-close tokens are prefilled and produce token 0 logits.
    // Explicit --elastic-q-tail or INGINE_ELASTIC_Q_TAIL always takes precedence; otherwise adaptive boundary
    // detection keeps short 1-sentence queries at 24 tokens while expanding up to 256 tokens for multi-record
    // question blocks or final user turns.
    const char* env_q_tail = std::getenv("INGINE_ELASTIC_Q_TAIL");
    const bool q_tail_explicit =
        (options_.elastic_q_tail_tokens > 0) ||
        (env_q_tail && env_q_tail[0] != '\0' &&
         resolve_elastic_q_tail_tokens(0, n, options_.prefill_chunk, env_q_tail) !=
             resolve_elastic_q_tail_tokens(0, n, options_.prefill_chunk, nullptr));
    const int base_q_tail =
        resolve_adaptive_elastic_q_tail_tokens(prompt, options_.elastic_q_tail_tokens, options_.prefill_chunk,
                                               env_q_tail);
    int q_tail = base_q_tail;
    int body_end = n - q_tail;
    for (const PromptImage& img : full_prompt.images) {
      if (img.pos < body_end && img.pos + img.tokens() > body_end) {
        body_end = img.pos;
        q_tail = n - body_end;
        break;
      }
    }
    if (body_end <= cfg.n_sinks + cfg.recent_tail || q_tail > options_.prefill_chunk) {
      q_tail = std::min(base_q_tail, n - 1);
      body_end = n - q_tail;
    }

    int logical_pos = 0;
    int active_len = 0;
    int compactions_done = 0;
    int rehydrated_pages_done = 0;
    std::vector<std::int64_t> active_lpos;
    active_lpos.reserve(std::size_t(options_.max_ctx));
    std::array<std::vector<ActT>, NUM_FULL_VISITS> last_obs_q;
    std::unique_ptr<thermal1021::DeepMetalRamStore> ram_store_ptr;
    int reused_tokens = 0;
    Reuse reuse_path = Reuse::None;
    std::size_t restored_bytes = 0;
    double restore_seconds = 0.0;

    // Persistent multi-session Arm3 Elastic KV prefix cache (bounded by host_park_budget_, strict identity match).
    // Disabled when Tier-3 NVMe spill is active so the per-request scratch spill file is always unlinked on exit.
    const bool allow_elastic_cache =
        !bypass_reuse && host_park_budget_ > 0 && full_prompt.images.empty() && !tuning.nvme_spill;
    if (allow_elastic_cache && !elastic_parked_.empty()) {
      auto best_it = elastic_parked_.end();
      std::size_t best_len = 0;
      for (auto it = elastic_parked_.begin(); it != elastic_parked_.end(); ++it) {
        if (!(it->identity == req_identity)) continue;
        if (it->tokens.empty() || int(it->tokens.size()) > body_end) continue;
        if (it->tokens.size() <= best_len) continue;
        if (std::equal(it->tokens.begin(), it->tokens.end(), prompt.begin())) {
          best_len = it->tokens.size();
          best_it = it;
        }
      }
      if (best_it != elastic_parked_.end()) {
        ElasticParked hit = std::move(*best_it);
        elastic_parked_.erase(best_it);
        const auto t_res = std::chrono::steady_clock::now();
        std::size_t copied = rt_.restore_checkpoint(hit.ckpt_host.data());
        copied += rt_.restore_full_rows(hit.rows_host.data(), hit.active_len);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        st.length = hit.logical_pos;
        logical_pos = hit.logical_pos;
        active_len = hit.active_len;
        active_lpos = std::move(hit.active_lpos);
        last_obs_q = std::move(hit.last_obs_q);
        ram_store_ptr = std::move(hit.ram_store);
        reused_tokens = hit.logical_pos;
        reuse_path = Reuse::HostParked;
        restored_bytes = copied;
        restore_seconds = seconds_since(t_res);
        cache_stats_.h2d_restore_bytes += copied;
      }
    }
    if (!ram_store_ptr) {
      ram_store_ptr = std::make_unique<thermal1021::DeepMetalRamStore>(ram_cap);
      if (tuning.nvme_spill) {
        std::string err;
        if (!ram_store_ptr->configure_nvme_spill(options_.elastic_nvme_spill_file.string(), tuning.ram_q4_cap_bytes,
                                                 /*unlink_on_close=*/true, &err)) {
          throw std::runtime_error("elastic-arm3 NVMe spill unavailable: " + err);
        }
      }
    }
    thermal1021::DeepMetalRamStore& ram_store = *ram_store_ptr;
    const std::uint64_t kv_bytes_per_active_tok =
        2ULL * std::uint64_t(NUM_FULL_VISITS) * std::uint64_t(st.full_row_bytes());
    auto snapshot_tier_counters = [&]() -> ElasticKvTierCounters {
      ElasticKvTierCounters c;
      c.prompt_tokens = n;
      c.tier1_active_tokens = active_len;
      c.tier1_active_kv_bytes = std::uint64_t(std::max(0, active_len)) * kv_bytes_per_active_tok;
      c.tier2_ram_q4_pages = std::uint64_t(ram_store.ram_q4_page_count());
      c.tier2_ram_q4_bytes = ram_store.ram_q4_bytes();
      c.tier2_ram_index_bytes = ram_store.index_ram_bytes();
      c.tier2_ram_total_bytes = ram_store.used_ram_bytes();
      c.tier3_nvme_spilled_pages = std::uint64_t(ram_store.spilled_page_count());
      c.tier3_nvme_spilled_bytes = ram_store.spilled_disk_bytes();
      c.tier3_nvme_rehydrated_pages = ram_store.spill_rehydrated_pages();
      c.tier3_nvme_crc_errors = ram_store.spill_crc_errors();
      c.tier3_nvme_io_errors = ram_store.spill_io_errors();
      c.compactions = compactions_done;
      c.rehydrated_pages = rehydrated_pages_done;
      return c;
    };
    struct ElasticTelemetryGuard {
      EngineGenerator* self;
      ElasticKvTierCounters last_published;
      ~ElasticTelemetryGuard() {
        std::lock_guard<std::mutex> tlk(self->elastic_telemetry_mu_);
        self->elastic_telemetry_.request_active = false;
        self->elastic_telemetry_.live = ElasticKvTierCounters{};
        self->elastic_telemetry_.has_last_request = true;
        self->elastic_telemetry_.last_request = last_published;
        ++self->elastic_telemetry_.cumulative_requests;
        self->elastic_telemetry_.cumulative_compactions += std::uint64_t(std::max(0, last_published.compactions));
        self->elastic_telemetry_.cumulative_spilled_pages += last_published.tier3_nvme_spilled_pages;
        self->elastic_telemetry_.cumulative_spilled_bytes += last_published.tier3_nvme_spilled_bytes;
        self->elastic_telemetry_.cumulative_spill_rehydrated_pages += last_published.tier3_nvme_rehydrated_pages;
        self->elastic_telemetry_.cumulative_crc_errors += last_published.tier3_nvme_crc_errors;
        self->elastic_telemetry_.cumulative_io_errors += last_published.tier3_nvme_io_errors;
      }
    } telemetry_guard{this, ElasticKvTierCounters{}};
    auto publish_live_telemetry = [&] {
      const ElasticKvTierCounters snap = snapshot_tier_counters();
      telemetry_guard.last_published = snap;
      std::lock_guard<std::mutex> tlk(elastic_telemetry_mu_);
      elastic_telemetry_.request_active = true;
      elastic_telemetry_.live = snap;
    };
    publish_live_telemetry();

    auto record_store_stats = [&] {
      stats.elastic_parked_ram_bytes = ram_store.used_ram_bytes();
      stats.elastic_ram_q4_bytes = ram_store.ram_q4_bytes();
      stats.elastic_rehydrated_pages = rehydrated_pages_done;
      stats.elastic_spilled_pages = ram_store.spilled_page_count();
      stats.elastic_spilled_disk_bytes = ram_store.spilled_disk_bytes();
      stats.elastic_spill_rehydrated_pages = ram_store.spill_rehydrated_pages();
      publish_live_telemetry();
    };

    struct EncodedImg {
      const PromptImage* image;
      DeviceBuffer rows;
    };
    std::deque<EncodedImg> encoded;
    std::size_t next_image = 0;
    std::vector<EmbedRows> embed_rows;
    auto prepare_images_for_span = [&](int s, int T) {
      for (; next_image < full_prompt.images.size() && full_prompt.images[next_image].pos < s + T; ++next_image) {
        const PromptImage& image = full_prompt.images[next_image];
        const auto tv = std::chrono::steady_clock::now();
        DeviceBuffer out = vision_->encode(image.rgb->data(), image.height, image.width);
        while (!encoded.empty() && encoded.front().image->pos + encoded.front().image->tokens() <= s) {
          encoded.pop_front();
        }
        encoded.push_back(EncodedImg{&image, std::move(out)});
        stats.vision_seconds += seconds_since(tv);
        ++stats.images_encoded;
      }
      embed_rows.clear();
      for (const EncodedImg& e : encoded) {
        const int first = std::max(e.image->pos, s);
        const int last = std::min(e.image->pos + e.image->tokens(), s + T);
        if (first < last) {
          embed_rows.push_back(EmbedRows{first - s, last - first,
                                         static_cast<const ActT*>(e.rows.p) +
                                             std::size_t(first - e.image->pos) * HIDDEN});
        }
      }
    };

    // Phase 1: Stream & compact prompt body [logical_pos .. body_end) inside existing State VRAM.
    // Snapshot cleanly at `park_target` (~2048 tokens before body_end so trailing turn-edit/subagent divergence
    // still hits the cached session prefix at ~99% reuse) and keep ram_store unmodified after the snapshot.
    const int park_target =
        (allow_elastic_cache && body_end > 4096) ? std::max(logical_pos, body_end - 2048) : body_end;
    bool have_body_snap = false;
    std::vector<std::uint8_t> body_ckpt_host;
    std::vector<std::uint8_t> body_rows_host;
    int body_snap_logical_pos = 0;
    int body_snap_active_len = 0;
    std::vector<std::int64_t> body_snap_active_lpos;
    std::array<std::vector<ActT>, NUM_FULL_VISITS> body_snap_last_obs_q;
    std::size_t body_snap_page_count = 0;
    auto try_take_body_snap = [&]() {
      if (have_body_snap || !allow_elastic_cache || logical_pos < 256 || active_len > options_.max_ctx) return;
      const int rem_tail = (body_end - logical_pos) + q_tail + cfg.rehydrate_top_k_pages * cfg.micro_page_tokens + 256;
      if (active_len + rem_tail > cfg.vram_max_tokens && active_len > cfg.vram_target_tokens) {
        if (compact_active_state_arm3(st, active_len, active_lpos, prompt, last_obs_q, cfg, ram_store, logical_pos,
                                      req_sha, model_sha)) {
          ++compactions_done;
          publish_live_telemetry();
        }
      }
      const std::size_t ckpt_b = rt_.checkpoint_bytes();
      const std::size_t rows_b = rt_.full_rows_bytes(active_len);
      const std::size_t est_total = ckpt_b + rows_b + ram_store.used_ram_bytes();
      if (est_total <= host_park_budget_) {
        body_ckpt_host.resize(ckpt_b);
        body_rows_host.resize(rows_b);
        rt_.save_checkpoint(body_ckpt_host.data());
        rt_.save_full_rows(body_rows_host.data(), active_len);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        cache_stats_.d2h_park_bytes += ckpt_b + rows_b;
        body_snap_logical_pos = logical_pos;
        body_snap_active_len = active_len;
        body_snap_active_lpos = active_lpos;
        body_snap_last_obs_q = last_obs_q;
        body_snap_page_count = ram_store.page_count();
        have_body_snap = true;
      }
    };
    if (logical_pos >= park_target) try_take_body_snap();
    while (logical_pos < body_end) {
      int T = std::min(elastic_chunk, body_end - logical_pos);
      if (!have_body_snap && logical_pos < park_target && logical_pos + T > park_target) {
        T = park_target - logical_pos;
      }
      prepare_images_for_span(logical_pos, T);
      CUDA_CHECK(cudaMemcpyAsync(chunk_tokens_.p, prompt.data() + logical_pos, std::size_t(T) * sizeof(std::int32_t),
                                 cudaMemcpyHostToDevice, stream));
      PrefillCompactionHook ch;
      ch.kv_write_pos = active_len;
      const bool will_compact = (active_len + T > cfg.vram_max_tokens);
      if (will_compact) {
        ch.capture_q_tail = std::min(T, 64);
        ch.q_tail_host = &last_obs_q;
      }
      prefiller_.run(st, static_cast<const std::int32_t*>(chunk_tokens_.p), T, logical_pos,
                     static_cast<float*>(logits_.p), nullptr, embed_rows, rt_.active_hooks(), &ch);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      for (int i = 0; i < T; ++i) active_lpos.push_back(std::int64_t(logical_pos + i));
      logical_pos += T;
      active_len += T;
      if (active_len > cfg.vram_max_tokens) {
        if (compact_active_state_arm3(st, active_len, active_lpos, prompt, last_obs_q, cfg, ram_store, logical_pos,
                                      req_sha, model_sha)) {
          ++compactions_done;
          publish_live_telemetry();
        }
      }
      if (!have_body_snap && logical_pos >= park_target) try_take_body_snap();
    }
    auto commit_elastic_park = [&]() {
      if (!have_body_snap || !ram_store_ptr || ram_store_ptr->page_count() != body_snap_page_count) return;
      const std::size_t entry_bytes =
          body_ckpt_host.size() + body_rows_host.size() + ram_store_ptr->used_ram_bytes();
      if (entry_bytes > host_park_budget_) return;
      auto total_elastic_bytes = [&]() {
        std::size_t sum = 0;
        for (const auto& ep : elastic_parked_) sum += ep.bytes;
        return sum;
      };
      while (!elastic_parked_.empty() && total_elastic_bytes() + entry_bytes > host_park_budget_) {
        auto victim = std::min_element(elastic_parked_.begin(), elastic_parked_.end(),
                                       [](const ElasticParked& a, const ElasticParked& b) { return a.used < b.used; });
        elastic_parked_.erase(victim);
        ++cache_stats_.host_evictions;
        ++request_evictions_;
      }
      if (total_elastic_bytes() + entry_bytes <= host_park_budget_) {
        ElasticParked ep;
        ep.identity = req_identity;
        ep.tokens.assign(prompt.begin(), prompt.begin() + body_snap_logical_pos);
        ep.logical_pos = body_snap_logical_pos;
        ep.active_len = body_snap_active_len;
        ep.active_lpos = std::move(body_snap_active_lpos);
        ep.last_obs_q = std::move(body_snap_last_obs_q);
        ep.ckpt_host = std::move(body_ckpt_host);
        ep.rows_host = std::move(body_rows_host);
        ep.ram_store = std::move(ram_store_ptr);
        ep.bytes = entry_bytes;
        ep.used = ++clock_;
        elastic_parked_.push_back(std::move(ep));
      }
    };

    // Phase 2: Query-tail probe -> hybrid KV-centroid + rare-token-IDF Top-K CRC-verified rehydration.
    if (ram_store.page_count() > 0 && q_tail > 0) {
      const ResolvedElasticRetrievalConfig ret_cfg = resolve_elastic_retrieval_config(options_.elastic_retrieval);
      thermal1021::RetrievalOptions ret_opts;
      ret_opts.inverse_sqrt_df_selectivity = ret_cfg.rare_idf_selectivity;
      ret_opts.idf_df_power = ret_cfg.idf_df_power;
      ret_opts.min_idf_ratio = ret_cfg.min_idf_ratio;
      ret_opts.two_hop_bridge = ret_cfg.two_hop_bridge;
      ret_opts.two_hop_pass1_k = ret_cfg.two_hop_pass1_k;
      ret_opts.continuation_halo_pages = ret_cfg.continuation_halo_pages;
      ret_opts.max_rehydrate_pages = ret_cfg.max_rehydrate_pages;
      // Enable causal exact contiguous n-gram disambiguation and submodular multi-target coverage on
      // live Arm3 serving (neutral defaults remain off for evaluator parity tests).
      ret_opts.exact_ngram_matching = true;
      ret_opts.exact_ngram_weight = 1.2;
      ret_opts.multi_target_coverage = true;

      int configured_top_k = (ret_cfg.rehydrate_top_k > 0) ? ret_cfg.rehydrate_top_k : cfg.rehydrate_top_k_pages;
      if (ret_opts.max_rehydrate_pages > 0 && configured_top_k > ret_opts.max_rehydrate_pages) {
        configured_top_k = ret_opts.max_rehydrate_pages;
      }
      const int desired_rehyd_pages =
          (ret_opts.max_rehydrate_pages > 0)
              ? ret_opts.max_rehydrate_pages
              : ((ret_opts.continuation_halo_pages > 0)
                     ? configured_top_k * (1 + ret_opts.continuation_halo_pages)
                     : configured_top_k);
      const int desired_rehyd_toks =
          std::min<int>(desired_rehyd_pages, int(ram_store.page_count())) * cfg.micro_page_tokens;
      if (active_len + desired_rehyd_toks + q_tail + 64 > options_.max_ctx && active_len > cfg.vram_target_tokens) {
        if (compact_active_state_arm3(st, active_len, active_lpos, prompt, last_obs_q, cfg, ram_store, logical_pos,
                                      req_sha, model_sha)) {
          ++compactions_done;
          publish_live_telemetry();
        }
      }
      const int avail_rehyd_pages =
          std::max(0, (options_.max_ctx - active_len - q_tail - 64) / cfg.micro_page_tokens);
      const int budget_cap = std::min<int>(desired_rehyd_pages, avail_rehyd_pages);
      const int top_k_pages =
          std::min<int>(std::min<int>(configured_top_k, int(ram_store.page_count())), budget_cap);
      if (ret_opts.max_rehydrate_pages > 0 || ret_opts.continuation_halo_pages > 0) {
        ret_opts.max_rehydrate_pages = budget_cap;
      }
      if (top_k_pages > 0) {
        prepare_images_for_span(body_end, q_tail);
        rt_.save_checkpoint(checkpoint_.p);
        CUDA_CHECK(cudaMemcpyAsync(chunk_tokens_.p, prompt.data() + body_end, std::size_t(q_tail) * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream));
        std::array<std::vector<ActT>, NUM_FULL_VISITS> q_cap_act;
        PrefillCompactionHook qh;
        qh.kv_write_pos = active_len;
        qh.capture_q_tail = q_tail;
        qh.q_tail_host = &q_cap_act;
        prefiller_.run(st, static_cast<const std::int32_t*>(chunk_tokens_.p), q_tail, body_end,
                       static_cast<float*>(logits_.p), nullptr, embed_rows, rt_.active_hooks(), &qh);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        rt_.restore_checkpoint(checkpoint_.p);
        st.length = body_end;
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::array<std::vector<float>, NUM_FULL_VISITS> q_cap_f32;
        for (int fi = 0; fi < NUM_FULL_VISITS; ++fi) {
          q_cap_f32[std::size_t(fi)].resize(q_cap_act[std::size_t(fi)].size());
          for (std::size_t i = 0; i < q_cap_act[std::size_t(fi)].size(); ++i) {
            q_cap_f32[std::size_t(fi)][i] = elastic_act_to_f32(q_cap_act[std::size_t(fi)][i]);
          }
        }
        std::vector<std::int32_t> q_ret_ids;
        q_ret_ids.reserve(std::size_t(q_tail));
        for (int i = 0; i < q_tail; ++i) {
          const std::int32_t tid = prompt[std::size_t(body_end + i)];
          if (tid >= 0) q_ret_ids.push_back(tid);
        }
        // Empty-footer fallback (auto q_tail only): if the trailing paragraph (e.g. "\n\nFormat: one per line.")
        // contains neither a rare unigram nor a rare exact bigram in the parked store, check one preceding
        // paragraph within 256 tokens and include it in lexical retrieval iff it matches rare exact bigrams.
        auto has_rare_unigram = [&](const std::vector<std::int32_t>& ids) -> bool {
          const std::uint32_t rare_uni_df =
              std::max<std::uint32_t>(8u, std::uint32_t(ram_store.page_count() / 20u));
          for (std::int32_t tid : ids) {
            const std::uint32_t df = ram_store.token_doc_freq(tid);
            if (df >= 1u && df <= rare_uni_df) return true;
          }
          return false;
        };
        if (!q_tail_explicit && q_tail < kElasticKvMaxQueryTailTokens && !has_rare_unigram(q_ret_ids) &&
            !ram_store.has_rare_exact_bigram_match(q_ret_ids)) {
          const int ext_lo = std::max(0, n - kElasticKvMaxQueryTailTokens);
          int prev_start = ext_lo;
          // Walk back past the separator right before body_end, then find the preceding paragraph/turn start.
          int cur = body_end - 1;
          while (cur > ext_lo &&
                 (prompt[std::size_t(cur)] == kInklingNewlineTokenId ||
                  prompt[std::size_t(cur)] == kInklingDoubleNewlineTokenId)) {
            --cur;
          }
          for (int i = cur; i >= ext_lo; --i) {
            const std::int32_t tid = prompt[std::size_t(i)];
            if (tid == kInklingMessageUserTokenId) {
              prev_start = i;
              break;
            }
            if (tid == kInklingDoubleNewlineTokenId) {
              prev_start = i + 1;
              break;
            }
            if (tid == kInklingNewlineTokenId && i > ext_lo &&
                prompt[std::size_t(i - 1)] == kInklingNewlineTokenId) {
              prev_start = i + 1;
              break;
            }
          }
          if (prev_start < body_end) {
            std::vector<std::int32_t> prev_ids;
            prev_ids.reserve(std::size_t(body_end - prev_start));
            for (int i = prev_start; i < body_end; ++i) {
              if (prompt[std::size_t(i)] >= 0) prev_ids.push_back(prompt[std::size_t(i)]);
            }
            if (ram_store.has_rare_exact_bigram_match(prev_ids)) {
              prev_ids.insert(prev_ids.end(), q_ret_ids.begin(), q_ret_ids.end());
              q_ret_ids = std::move(prev_ids);
            }
          }
        }

        // Optional active-gap continuation seeds when continuation_halo_pages > 0: if a page still held in VRAM
        // matches rare query tokens and its immediate logical successor was parked, seed its continuation chain.
        const std::vector<std::int64_t> active_gap_next_starts = ram_store.select_active_gap_next_starts(
            active_lpos, prompt, q_ret_ids, cfg.n_sinks, cfg.recent_tail, cfg.micro_page_tokens, ret_opts);

        // Pure Arm3 retrieval (hybrid KV-centroid + causal token-IDF + optional v3 rare-IDF/two-hop/halo; no Repulsor).
        auto hits = ram_store.retrieve_top_k_v3(
            q_cap_f32, q_tail, top_k_pages, /*skip_taboo_suppressed=*/false, ret_opts, &q_ret_ids, nullptr,
            active_gap_next_starts.empty() ? nullptr : &active_gap_next_starts);
        std::stable_sort(hits.begin(), hits.end(),
                         [](const thermal1021::PageRetrievalHit& a, const thermal1021::PageRetrievalHit& b) {
                           if (a.logical_start != b.logical_start) return a.logical_start < b.logical_start;
                           return a.page_id < b.page_id;
                         });
        if (!hits.empty()) {
          std::vector<std::array<std::vector<float>, NUM_FULL_VISITS>> rk_list, rv_list;
          std::vector<std::int64_t> rehyd_lpos;
          int add_toks = 0;
          for (const auto& hit : hits) {
            std::array<std::vector<float>, NUM_FULL_VISITS> ok_k, ok_v;
            if (!ram_store.rehydrate_page_f32(hit.page_id, ok_k, ok_v)) {
              if (ram_store.spill_io_errors() != 0) {
                throw std::runtime_error("elastic-arm3 short read or I/O error during NVMe spill rehydration of page " +
                                         std::to_string(hit.page_id) + " (" +
                                         options_.elastic_nvme_spill_file.string() + ")");
              }
              if (ram_store.spill_crc_errors() != 0) {
                throw std::runtime_error("elastic-arm3 CRC32C verification failed during NVMe spill rehydration of page " +
                                         std::to_string(hit.page_id) + " (" +
                                         options_.elastic_nvme_spill_file.string() + ")");
              }
              throw std::runtime_error("elastic-arm3 CRC32C verification failed during Host-RAM Q4_0 rehydration");
            }
            const int nt = ram_store.page(hit.page_id).n_tokens;
            add_toks += nt;
            for (int k = 0; k < nt; ++k) rehyd_lpos.push_back(hit.logical_start + k);
            rk_list.push_back(std::move(ok_k));
            rv_list.push_back(std::move(ok_v));
          }
          if (add_toks > 0 && active_len + add_toks + q_tail <= options_.max_ctx) {
            const int tail_n = std::min(cfg.recent_tail, std::max(0, active_len - cfg.n_sinks));
            const int insert_at = active_len - tail_n;
            const std::size_t row_b = st.full_row_bytes();
            std::vector<std::uint8_t> tail_k(std::size_t(tail_n) * row_b), tail_v(std::size_t(tail_n) * row_b);
            for (int fi = 0; fi < NUM_FULL_VISITS; ++fi) {
              char* kc = static_cast<char*>(st.k_full_at(fi).data);
              char* vc = static_cast<char*>(st.v_full_at(fi).data);
              if (tail_n > 0) {
                CUDA_CHECK(cudaMemcpy(tail_k.data(), kc + std::size_t(insert_at) * row_b, tail_k.size(),
                                      cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(tail_v.data(), vc + std::size_t(insert_at) * row_b, tail_v.size(),
                                      cudaMemcpyDeviceToHost));
              }
              int cur_r = insert_at;
              for (std::size_t hi = 0; hi < rk_list.size(); ++hi) {
                const int nt = int(rk_list[hi][std::size_t(fi)].size()) / KV_DIM;
                elastic_upload_kv_rows_f32(st, false, fi, cur_r, nt, rk_list[hi][std::size_t(fi)].data(), stream);
                elastic_upload_kv_rows_f32(st, true, fi, cur_r, nt, rv_list[hi][std::size_t(fi)].data(), stream);
                cur_r += nt;
              }
              if (tail_n > 0) {
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaMemcpy(kc + std::size_t(cur_r) * row_b, tail_k.data(), tail_k.size(),
                                      cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(vc + std::size_t(cur_r) * row_b, tail_v.data(), tail_v.size(),
                                      cudaMemcpyHostToDevice));
              }
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            active_lpos.insert(active_lpos.begin() + insert_at, rehyd_lpos.begin(), rehyd_lpos.end());
            active_len += add_toks;
            rehydrated_pages_done = int(hits.size());
            publish_live_telemetry();
          }
        }
      }
    }

    // Phase 3: Final tail prefill [body_end .. n) attending to rehydrated pages + Hot VRAM + exact recent tail.
    if (q_tail > 0) {
      prepare_images_for_span(body_end, q_tail);
      CUDA_CHECK(cudaMemcpyAsync(chunk_tokens_.p, prompt.data() + body_end, std::size_t(q_tail) * sizeof(std::int32_t),
                                 cudaMemcpyHostToDevice, stream));
      PrefillCompactionHook tail_h;
      tail_h.kv_write_pos = active_len;
      prefiller_.run(st, static_cast<const std::int32_t*>(chunk_tokens_.p), q_tail, body_end,
                     static_cast<float*>(logits_.p), nullptr, embed_rows, rt_.active_hooks(), &tail_h);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      for (int i = 0; i < q_tail; ++i) active_lpos.push_back(std::int64_t(body_end + i));
      logical_pos = n;
      active_len += q_tail;
    }
    encoded.clear();

    // Phase 4: Bounded-VRAM decode loop with true logical_pos & full_active_offset.
    stats.prompt_tokens = n;
    stats.image_tokens = image_tokens;
    stats.reused_tokens = reused_tokens;
    stats.reuse = reuse_path;
    stats.restored_bytes = restored_bytes;
    stats.restore_seconds = restore_seconds;
    stats.cache_evictions = request_evictions_;
    stats.kv_mode = "elastic-arm3";
    stats.kv_warning = admission.warning;
    record_store_stats();
    stats.elastic_compactions = compactions_done;

    const int room = std::max(0, max_model_len() - n);
    max_new_tokens = std::min({max_new_tokens, room, admission.admitted_max_new_tokens});
    if (max_new_tokens <= 0) {
      stats.prefill_seconds = seconds_since(t);
      if (on_prefill) on_prefill(stats);
      stats.decode_seconds = 0.0;
      commit_elastic_park();
      forget_state();
      return;
    }

    const head::SamplingParams params = to_head_params(sampling);
    auto* sampled = static_cast<std::int32_t*>(token_.p);
    const std::size_t mask_words = (std::size_t(UNPADDED_VOCAB) + 31u) / 32u;
    if (sampling.logit_masker) {
      if (mask_host_.size() < mask_words) mask_host_.resize(mask_words);
      if (!mask_dev_.p || mask_dev_.bytes < mask_words * sizeof(std::uint32_t)) {
        mask_dev_ = DeviceBuffer(mask_words * sizeof(std::uint32_t));
      }
      if (!masked_logits_.p || masked_logits_.bytes < logits_.bytes) {
        masked_logits_ = DeviceBuffer(logits_.bytes);
      }
    }
    auto sample_step = [&](const float* row_logits, int step_idx) -> std::int32_t {
      const float* use_logits = row_logits;
      bool mask_applied = false;
      if (sampling.logit_masker && sampling.logit_masker->is_active()) {
        std::fill(mask_host_.begin(), mask_host_.begin() + std::ptrdiff_t(mask_words), 0u);
        if (sampling.logit_masker->fill_mask(mask_host_.data(), mask_words)) {
          CUDA_CHECK(cudaMemcpyAsync(mask_dev_.p, mask_host_.data(), mask_words * sizeof(std::uint32_t),
                                     cudaMemcpyHostToDevice, stream));
          head::apply_bitmask(row_logits, static_cast<const std::uint32_t*>(mask_dev_.p), UNPADDED_VOCAB,
                              static_cast<float*>(masked_logits_.p), stream);
          use_logits = static_cast<const float*>(masked_logits_.p);
          mask_applied = true;
        }
      }
      head::sample(use_logits, 1, UNPADDED_VOCAB, UNPADDED_VOCAB, params, rng, sampled, stream);
      CUDA_CHECK(cudaMemcpyAsync(host_token_.data(), sampled, sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      std::int32_t tok = *static_cast<const std::int32_t*>(host_token_.data());
      if (std::size_t(step_idx) < sampling.forced.size()) tok = sampling.forced[std::size_t(step_idx)];
      emit_dev_logprob(row_logits, tok, sampling,
                       mask_applied ? std::span<const std::uint32_t>(mask_host_.data(), mask_words)
                                    : std::span<const std::uint32_t>{});
      return tok;
    };
    StopChannelTracker stop_tracker(sampling.stop_channel);
    stop_tracker.prime(prompt);
    auto is_stop = [&](std::int32_t tok) {
      return stop_tracker.should_stop(tok, stop_ids);
    };
    LoopDetectorConfig loop_cfg = sampling.loop_guard;
    loop_cfg.backend_supports_ban = false;
    loop_cfg.backend_supports_rollback = false;
    ExactTokenLoopDetector loop_det(loop_cfg);
    auto check_loop = [&](std::int32_t tok) -> bool {
      if (!loop_cfg.enabled()) return false;
      const auto dec = loop_det.push(tok, LoopTokenContext{stop_tracker.in_thinking(), false, false});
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

    const float* cur_logits = static_cast<const float*>(logits_.p);
    std::array<std::vector<ActT>, NUM_FULL_VISITS> empty_obs_q;
    auto maybe_compact_decode = [&]() -> bool {
      if (active_len + 1 >= options_.max_ctx) {
        if (compact_active_state_arm3(st, active_len, active_lpos, prompt, empty_obs_q, cfg, ram_store, logical_pos,
                                      req_sha, model_sha)) {
          ++compactions_done;
          stats.elastic_compactions = compactions_done;
          record_store_stats();
          return true;
        }
        return false;
      }
      if (window_overridden && active_len > cfg.vram_max_tokens) {
        // An explicit window also bounds decode growth; without one decode compacts only when the State is full.
        if (compact_active_state_arm3(st, active_len, active_lpos, prompt, empty_obs_q, cfg, ram_store, logical_pos,
                                      req_sha, model_sha)) {
          ++compactions_done;
          stats.elastic_compactions = compactions_done;
          record_store_stats();
        }
      }
      return true;
    };

    const auto pack_ring = ngram_corpus_ring();
    const std::string pack_tok_sha = ngram_corpus_tokenizer_sha256();
    const auto eff_corpus_ring = sampling.ngram_corpus_ring ? sampling.ngram_corpus_ring : pack_ring;
    const std::string eff_tok_sha = sampling.ngram_corpus_ring ? sampling.ngram_tokenizer_sha256 : pack_tok_sha;
    const std::optional<NgramDraftPolicy> eff_req_pol =
        sampling.ngram_draft_policy.has_value()
            ? sampling.ngram_draft_policy
            : ((pack_ring != nullptr && !sampling.disable_ngram_draft &&
                options_.ngram_draft.policy == NgramDraftPolicy::ForceOff)
                   ? std::optional<NgramDraftPolicy>(NgramDraftPolicy::Auto)
                   : std::nullopt);
    const NgramDraftConfig nd_cfg =
        resolve_elastic_ngram_config(options_.ngram_draft, eff_req_pol, prompt.size(),
                                     /*apply_auto_floor=*/true);
    const bool masker_blocks_ngram = (sampling.logit_masker != nullptr) && !sampling.logit_masker->allows_ngram_draft();
    const bool use_ngram_draft = elastic_ngram_draft_active(
        nd_cfg, sampling.disable_ngram_draft, masker_blocks_ngram, !rt_.verify_widths().empty());

    if (use_ngram_draft) {
      const auto widths = rt_.verify_widths();
      const int max_verify_w = *std::max_element(widths.begin(), widths.end());
      SuffixNgramDrafter drafter(nd_cfg, eff_corpus_ring, eff_tok_sha, sampling.dual_polarity_state_hash);
      if (pack_ring && eff_corpus_ring.get() != pack_ring.get()) {
        drafter.set_pack_corpus(pack_ring, pack_tok_sha);
      }
      drafter.prime(prompt);
      std::mt19937_64 host_rng(rng.seed ^ 0x6c62272e07bb0142ull);

      std::int32_t anchor = sample_step(cur_logits, 0);
      stats.prefill_seconds = seconds_since(t);
      if (on_prefill) on_prefill(stats);
      t = std::chrono::steady_clock::now();

      int emitted = 1;
      stats.generated_tokens = 1;
      const std::int32_t first_out[1] = {anchor};
      const bool first_go = on_tokens(first_out);
      if (!first_go || is_stop(anchor) || check_loop(anchor) || emitted >= max_new_tokens) {
        stats.ngram_draft = drafter.telemetry();
        CUDA_CHECK(cudaStreamSynchronize(stream));
        stats.decode_seconds = seconds_since(t);
        commit_elastic_park();
        forget_state();
        return;
      }
      drafter.append(anchor);

      std::array<std::int32_t, kNgramDraftMaxGamma> draft_buf{};
      std::vector<std::int32_t> verify_in;
      std::vector<float> verify_logits_host;
      DeviceBuffer verify_toks_dev;
      PinnedHostBuffer verify_toks_host;
      const bool greedy_gpu_verify = (sampling.temperature <= 0.0f) && !sampling.logprobs && sampling.forced.empty() &&
                                     !sampling.logit_masker;
      if (greedy_gpu_verify) {
        verify_toks_dev = DeviceBuffer(std::size_t(kNgramDraftMaxGamma + 1) * sizeof(std::int32_t));
        verify_toks_host = PinnedHostBuffer(std::size_t(kNgramDraftMaxGamma + 1) * sizeof(std::int32_t));
      }

      while (emitted < max_new_tokens) {
        if (!maybe_compact_decode()) break;
        const int phys_room = options_.max_ctx - active_len;
        const int logical_room = max_model_len() - logical_pos;
        const int step_room = std::min(phys_room, logical_room);
        if (step_room < 1) break;
        const int remaining = max_new_tokens - emitted;

        ElasticNgramStepPlan plan{0, 1};
        if (remaining >= 2 && max_verify_w >= 2 && step_room >= 2) {
          const int max_k = std::min({remaining - 1, step_room - 1, max_verify_w - 1, kNgramDraftMaxGamma});
          const int proposed_k = drafter.propose(max_k, draft_buf, /*active_concurrency=*/1);
          plan = select_elastic_ngram_verify_width(proposed_k, remaining, phys_room, logical_room, widths);
        }

        const std::int64_t full_off = std::int64_t(logical_pos) - std::int64_t(active_len);
        if (plan.k <= 0) {
          // Zero-throwaway miss bypass: single width-1 eager elastic decode step.
          const std::int32_t one_in[1] = {anchor};
          rt_.set_inputs(one_in, logical_pos);
          const float* row = rt_.run_step_eager(1, full_off);
          active_lpos.push_back(std::int64_t(logical_pos));
          ++logical_pos;
          ++active_len;
          const std::int32_t next_tok = sample_step(row, emitted);
          ++emitted;
          stats.generated_tokens = emitted;
          const std::int32_t out_one[1] = {next_tok};
          const bool go_on = on_tokens(out_one);
          if (!go_on || is_stop(next_tok) || check_loop(next_tok) || emitted >= max_new_tokens) break;
          drafter.append(next_tok);
          anchor = next_tok;
          continue;
        }

        // Lossless elastic-arm3 verify: save_verify / run_step_eager(chosen_m, full_off) / rollback.
        const int k = plan.k;
        const int chosen_m = plan.chosen_m;
        verify_in.assign(static_cast<std::size_t>(chosen_m), 0);
        verify_in[0] = anchor;
        for (int j = 0; j < k; ++j) verify_in[static_cast<std::size_t>(1 + j)] = draft_buf[static_cast<std::size_t>(j)];
        rt_.set_inputs(verify_in, logical_pos);
        rt_.save_verify(logical_pos, chosen_m);
        const float* dev_logits = rt_.run_step_eager(chosen_m, full_off);

        const int W = 1 + k;
        NgramVerifyResult vres;
        if (greedy_gpu_verify) {
          head::sample(dev_logits, W, UNPADDED_VOCAB, UNPADDED_VOCAB, params, rng,
                       static_cast<std::int32_t*>(verify_toks_dev.p), stream);
          CUDA_CHECK(cudaMemcpyAsync(verify_toks_host.data(), verify_toks_dev.p,
                                     static_cast<std::size_t>(W) * sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                                     stream));
          CUDA_CHECK(cudaStreamSynchronize(stream));
          const auto* sampled_ids = static_cast<const std::int32_t*>(verify_toks_host.data());
          vres.all_accepted = true;
          for (int j = 0; j < k; ++j) {
            const std::int32_t target_tok = sampled_ids[j];
            if (target_tok == draft_buf[static_cast<std::size_t>(j)]) {
              vres.emitted[static_cast<std::size_t>(vres.count++)] = target_tok;
              vres.accepted++;
            } else {
              vres.emitted[static_cast<std::size_t>(vres.count++)] = target_tok;
              vres.all_accepted = false;
              break;
            }
          }
          if (vres.all_accepted) {
            vres.emitted[static_cast<std::size_t>(vres.count++)] = sampled_ids[k];
          }
        } else {
          verify_logits_host.resize(static_cast<std::size_t>(W) * static_cast<std::size_t>(UNPADDED_VOCAB));
          CUDA_CHECK(cudaMemcpyAsync(verify_logits_host.data(), dev_logits,
                                     verify_logits_host.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaStreamSynchronize(stream));

          NgramVerifySampling vsamp;
          vsamp.temperature = sampling.temperature;
          vsamp.top_p = sampling.top_p;
          vsamp.top_k = sampling.top_k;
          vsamp.banned_tokens = sampling.banned_tokens;
          vsamp.want_logprobs = sampling.logprobs && static_cast<bool>(sampling.on_logprob);
          vsamp.top_logprobs = sampling.top_logprobs;
          vsamp.logit_masker = sampling.logit_masker.get();
          if (!sampling.forced.empty() && static_cast<std::size_t>(emitted) < sampling.forced.size()) {
            vsamp.forced_remaining = sampling.forced.subspan(static_cast<std::size_t>(emitted));
          }
          vres = verify_ngram_drafts(std::span<const std::int32_t>(draft_buf.data(), static_cast<std::size_t>(k)),
                                     verify_logits_host, UNPADDED_VOCAB, vsamp, host_rng);
        }

        drafter.record_verification(k, vres.accepted);
        stats.spec_rounds += 1;
        stats.spec_accepted += vres.accepted;

        const bool want_lp = sampling.logprobs && static_cast<bool>(sampling.on_logprob);
        std::array<std::int32_t, kNgramDraftMaxGamma + 1> emit_buf{};
        int take = 0;
        bool stopped = false;
        for (int j = 0; j < vres.count && emitted < max_new_tokens; ++j) {
          const std::int32_t tok = vres.emitted[static_cast<std::size_t>(j)];
          if (want_lp) sampling.on_logprob(vres.logprobs[static_cast<std::size_t>(j)]);
          emit_buf[static_cast<std::size_t>(take++)] = tok;
          ++emitted;
          if (is_stop(tok) || check_loop(tok)) {
            stopped = true;
            break;
          }
        }
        stats.generated_tokens = emitted;
        const bool go_on =
            (take > 0) ? on_tokens(std::span<const std::int32_t>(emit_buf.data(), static_cast<std::size_t>(take)))
                       : true;
        const bool ending = (!go_on || stopped || emitted >= max_new_tokens);
        const int commit = elastic_ngram_commit_count(vres.accepted, take, ending, chosen_m);
        if (commit < chosen_m) {
          rt_.rollback(logical_pos, commit, chosen_m);
        }
        for (int c = 0; c < commit; ++c) {
          active_lpos.push_back(std::int64_t(logical_pos + c));
        }
        logical_pos += commit;
        active_len += commit;
        if (ending) break;
        for (int j = 0; j < take; ++j) drafter.append(emit_buf[static_cast<std::size_t>(j)]);
        anchor = emit_buf[static_cast<std::size_t>(take - 1)];
      }
      stats.ngram_draft = drafter.telemetry();
      CUDA_CHECK(cudaStreamSynchronize(stream));
      stats.decode_seconds = seconds_since(t);
      commit_elastic_park();
      forget_state();
      return;
    }

    for (int i = 0; i < max_new_tokens; ++i) {
      const std::int32_t token = sample_step(cur_logits, i);
      if (i == 0) {
        stats.prefill_seconds = seconds_since(t);
        if (on_prefill) on_prefill(stats);
        t = std::chrono::steady_clock::now();
      }
      if (sampling.logit_masker) sampling.logit_masker->advance(token);
      stats.generated_tokens = i + 1;
      const std::int32_t out[1] = {token};
      const bool go_on = on_tokens(out);
      if (i + 1 == max_new_tokens || is_stop(token) || check_loop(token) || !go_on) break;

      if (!maybe_compact_decode()) break;
      const std::int64_t full_off = std::int64_t(logical_pos) - std::int64_t(active_len);
      rt_.set_inputs(out, logical_pos);
      cur_logits = rt_.run_step_eager(1, full_off);
      active_lpos.push_back(std::int64_t(logical_pos));
      ++logical_pos;
      ++active_len;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    stats.decode_seconds = seconds_since(t);
    commit_elastic_park();
    forget_state();
  }

  struct ElasticParked {
    StateIdentity identity;
    std::vector<std::int32_t> tokens;
    int logical_pos = 0;
    int active_len = 0;
    std::vector<std::int64_t> active_lpos;
    std::array<std::vector<ActT>, NUM_FULL_VISITS> last_obs_q;
    std::vector<std::uint8_t> ckpt_host;
    std::vector<std::uint8_t> rows_host;
    std::unique_ptr<thermal1021::DeepMetalRamStore> ram_store;
    std::size_t bytes = 0;
    std::uint64_t used = 0;
  };

  RuntimeOptions options_;
  bool elastic_enabled_ = false;
  mutable std::mutex elastic_telemetry_mu_;
  ElasticKvTelemetry elastic_telemetry_;
  std::unique_ptr<Runtime> runtime_;
  Runtime& rt_;
  Prefiller prefiller_;
  std::unique_ptr<Drafter> drafter_;
  std::unique_ptr<SpecLoop> spec_;
  std::unique_ptr<VisionEncoder> vision_;  // image input (RuntimeOptions::vision)
  std::shared_ptr<const PlatosKeyGpu> platos_key_gpu_;  // optional --platos-key projection for /v1/embeddings
  DeviceBuffer chunk_tokens_, logits_, token_, taps_;
  DeviceBuffer masked_logits_, mask_dev_;
  std::vector<std::uint32_t> mask_host_;
  PinnedHostBuffer host_token_;
  std::vector<float> logprob_host_;
  // prompt checkpoint (save_checkpoint) — also serves as the fixed device staging buffer for parking
  DeviceBuffer checkpoint_;
  std::size_t checkpoint_drafter_ = 0, checkpoint_logits_ = 0;  // byte offsets in checkpoint_
  cudaEvent_t restore_start_ = nullptr, restore_end_ = nullptr;
  struct HookControl {
    std::mutex m;
    EngineGenerator* gen = nullptr;
  };

  StateIdentity base_identity_;
  bool has_verified_producer_ = false;
  std::array<std::uint8_t, 32> disk_producer_sha_{};
  std::string backend_name_;
  std::string device_arch_;
  std::optional<std::string> content_sha256_;
  StateIdentity live_identity_;
  StateIdentity checkpoint_identity_;
  std::vector<std::int32_t> checkpoint_ids_;
  std::vector<std::int32_t> tokens_in_state_;
  std::vector<VerifiedImageSpan> checkpoint_images_;
  std::vector<VerifiedImageSpan> live_images_;
  bool live_bypass_reuse_ = false;
  persona::RefusalMap refusal_map_;
  std::list<Parked> parked_;
  std::list<ElasticParked> elastic_parked_;
  std::size_t park_budget_ = 0;       // Tier-0 VRAM bytes
  std::size_t host_park_budget_ = 0;  // Tier-1 pinned host RAM bytes
  PrefixCacheStats cache_stats_;
  std::uint64_t clock_ = 0;           // monotonic LRU clock
  bool parking_ = false;              // park allocation guard against re-entrant release hook
  bool unparking_ = false;            // restore guard against re-entrant release hook
  const Parked* active_keep_ = nullptr;  // pinned entry currently being restored
  int request_evictions_ = 0;         // parked entries evicted/released during the active request
  std::shared_ptr<HookControl> hook_ctrl_;
  int release_hook_ = -1;
  std::atomic<std::thread::id> active_owner_{};
  mutable std::mutex mutex_;
};

}  // namespace

namespace {

bool has_detectable_model_metadata(const std::filesystem::path& model_dir) {
  if (model_dir.empty()) return false;
  std::error_code ec;
  if (std::filesystem::is_regular_file(model_dir, ec)) {
    return model_dir.extension() == ".gguf";
  }
  if (!std::filesystem::is_directory(model_dir, ec)) return false;
  if (std::filesystem::is_regular_file(model_dir / "config.json", ec) ||
      std::filesystem::is_regular_file(model_dir / "tokenizer.json", ec)) {
    return true;
  }
  for (const auto& entry : std::filesystem::directory_iterator(model_dir, ec)) {
    if (ec) break;
    if (entry.is_regular_file(ec) && entry.path().extension() == ".gguf") return true;
  }
  return false;
}

void validate_loopcd_options(const RuntimeOptions& options) {
  if (!std::isfinite(options.loopcd_omega) ||
      (options.loopcd_omega < 0.0f && options.loopcd_omega != -1.0f) || options.loopcd_omega > 4.0f) {
    throw std::invalid_argument("--loopcd-omega must be finite and in [0, 4]");
  }
  if (options.loopcd_mode == LoopCdMode::Off) return;
  if (options.loop_passes < 2) {
    throw std::invalid_argument("--loopcd requires --loop-passes >= 2 (needs earlier pass L-1 for contrast)");
  }
  if (options.kv_cache_mode != KvCacheMode::PerPass) {
    throw std::invalid_argument("--loopcd requires --kv-cache-mode per_pass");
  }
#if INGINE_TP_SIZE > 1
  throw std::invalid_argument("--loopcd currently requires TP=1");
#endif
  if (options.max_batch > 1) {
    throw std::invalid_argument("--loopcd currently requires --max-batch 1");
  }
}

void validate_small_card_options(const RuntimeOptions& options) {
  if (options.expert_swaps < 0) {
    throw std::invalid_argument("--expert-swaps must be >= 0");
  }
  if (options.expert_swaps > 0) {
    if (options.offload_vram_mb <= 0) {
      throw std::invalid_argument("--expert-swaps > 0 requires --offload-vram-mb > 0 or --atlas-6g");
    }
    if (options.offload_mode == "uva") {
      throw std::invalid_argument(
          "--expert-swaps > 0 is not supported with --offload-mode uva (use auto or dma-lru)");
    }
    if (options.max_batch > 1) {
      throw std::invalid_argument("--expert-swaps > 0 currently requires --max-batch 1");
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

std::unique_ptr<Generator> make_generator(const RuntimeOptions& options) {
  if (has_detectable_model_metadata(options.model_dir)) {
    const ModelFamily family = detect_model_family(options.model_dir);
    if (options.enable_paged_experts && family != ModelFamily::Inkling2) {
      throw std::invalid_argument(
          std::string("--enable-paged-experts is currently only supported on Inkling-2-Mini (got model family '") +
          to_string(family) + "')");
    }
#if defined(INGINE_BACKEND_CUDA) && INGINE_BACKEND_CUDA
    if (family == ModelFamily::Qwen3_5) {
#if INGINE_TP_SIZE > 1
      throw std::invalid_argument("qwen38-dense does not support INGINE_TP_SIZE > 1");
#else
      backends::qwen38::register_qwen38_cuda_backend();
      return BackendRegistry::instance().create(ModelFamily::Qwen3_5, options);
#endif
    }
    if (family == ModelFamily::Qwen4Exp) {
#if INGINE_TP_SIZE > 1
      throw std::invalid_argument("qwen4exp-cuda does not support INGINE_TP_SIZE > 1 yet");
#else
      backends::qwen4exp::register_qwen4exp_cuda_backend();
      return BackendRegistry::instance().create(ModelFamily::Qwen4Exp, options);
#endif
    }
    if (family == ModelFamily::EmbeddingGemma2) {
#if INGINE_TP_SIZE > 1
      throw std::invalid_argument("embeddinggemma2-cuda does not support INGINE_TP_SIZE > 1");
#else
      backends::embedding_gemma2::register_eg2_cuda_backend();
      return BackendRegistry::instance().create(ModelFamily::EmbeddingGemma2, options);
#endif
    }
    if (family == ModelFamily::DeepSeekV4) {
#if INGINE_TP_SIZE > 1
      throw std::invalid_argument("deepseek-v41-cuda does not support INGINE_TP_SIZE > 1");
#else
      deepseek::register_deepseek_cuda_backend();
      return BackendRegistry::instance().create(ModelFamily::DeepSeekV4, options);
#endif
    }
    if (family == ModelFamily::GlmFlash) {
#if INGINE_TP_SIZE > 1
      throw std::invalid_argument("glm5-cuda does not support INGINE_TP_SIZE > 1");
#else
      glm5::register_glm5_cuda_backend();
      return BackendRegistry::instance().create(ModelFamily::GlmFlash, options);
#endif
    }
    if (family == ModelFamily::MuseGlimmer) {
#if INGINE_TP_SIZE > 1
      throw std::invalid_argument("muse_glimmer-cuda does not support INGINE_TP_SIZE > 1");
#else
      backends::muse_glimmer::register_muse_glimmer_cuda_backend();
      return BackendRegistry::instance().create(ModelFamily::MuseGlimmer, options);
#endif
    }
#endif
    if (family != ModelFamily::Inkling2) {
      throw std::invalid_argument(std::string("make_generator: model family '") + to_string(family) +
                                  "' has no enabled GPU generator backend in this build");
    }
  }
  if (options.loop_passes < 1 || options.loop_passes > MAX_PASSES) {
    throw std::invalid_argument("loop_passes must be in 1.." + std::to_string(MAX_PASSES));
  }
  {
    ngram::NGramCapabilities inkling_ng{};
    inkling_ng.has_native_engram_table = false;
    inkling_ng.supports_plovl01_overlay = false;
    inkling_ng.supports_external_ngram_draft = false;
    inkling_ng.supports_verified_ledger = true;
    inkling_ng.supports_token_logprobs = true;
    (void)ngram::resolve_ngram_policy(options.ngram_policy, options.ngram_kind, inkling_ng,
                                      !options.ple_overlay_path.empty());
  }
  validate_loopcd_options(options);
  validate_small_card_options(options);
  if (!options.dflash2_dir.empty()) {
    if (!options.spec) {
      throw std::invalid_argument("--dflash2-dir requires --spec");
    }
    if (options.loop_passes != PASSES) {
      throw std::invalid_argument("--dflash2-dir requires --loop-passes 3");
    }
    if (options.kv_cache_mode != KvCacheMode::PerPass) {
      throw std::invalid_argument("--dflash2-dir requires --kv-cache-mode per_pass");
    }
#if INGINE_TP_SIZE > 1
    throw std::invalid_argument("--dflash2-dir currently requires TP=1");
#endif
    if (options.max_batch > 1) {
      throw std::invalid_argument("--dflash2-dir currently requires --max-batch 1 (batched speculation uses DSpark BatchDrafter)");
    }
  }
#if INGINE_TP_SIZE > 1
  if (options.loop_passes != PASSES) {
    throw std::invalid_argument("--loop-passes != 3 currently requires TP=1");
  }
  return make_tp_generator(options);
#endif
  if (options.max_batch > 1) {
    if (options.kv_cache_mode != KvCacheMode::PerPass) {
      throw std::invalid_argument("--kv-cache-mode last_full requires --max-batch 1 (B=1 qualification control)");
    }
    if (options.loop_passes != PASSES) {
      throw std::invalid_argument("--loop-passes != 3 currently requires --max-batch 1");
    }
    if (options.enable_persona_hooks) {
      throw std::invalid_argument("persona hooks require --max-batch 1 (continuous batching with hooked persona tables is not yet enabled)");
    }
    return make_batch_generator(options);
  }
  if (is_gguf_model(options.model_dir)) {
    throw std::invalid_argument("TP1 GGUF models require --max-batch > 1 (batched wgemm path) or TP > 1");
  }
  return std::make_unique<EngineGenerator>(options);
}

std::unique_ptr<Generator> make_generator(const RuntimeOptions& options, Weights weights, Ablation ablation) {
  if (options.loop_passes < 1 || options.loop_passes > MAX_PASSES) {
    throw std::invalid_argument("loop_passes must be in 1.." + std::to_string(MAX_PASSES));
  }
  {
    ngram::NGramCapabilities inkling_ng{};
    inkling_ng.has_native_engram_table = false;
    inkling_ng.supports_plovl01_overlay = false;
    inkling_ng.supports_external_ngram_draft = false;
    inkling_ng.supports_verified_ledger = true;
    inkling_ng.supports_token_logprobs = true;
    (void)ngram::resolve_ngram_policy(options.ngram_policy, options.ngram_kind, inkling_ng,
                                      !options.ple_overlay_path.empty());
  }
  validate_loopcd_options(options);
  validate_small_card_options(options);
  if (!options.dflash2_dir.empty()) {
    if (!options.spec) {
      throw std::invalid_argument("--dflash2-dir requires --spec");
    }
    if (options.loop_passes != PASSES) {
      throw std::invalid_argument("--dflash2-dir requires --loop-passes 3");
    }
    if (options.kv_cache_mode != KvCacheMode::PerPass) {
      throw std::invalid_argument("--dflash2-dir requires --kv-cache-mode per_pass");
    }
#if INGINE_TP_SIZE > 1
    throw std::invalid_argument("--dflash2-dir currently requires TP=1");
#endif
    if (options.max_batch > 1) {
      throw std::invalid_argument("--dflash2-dir currently requires --max-batch 1 (batched speculation uses DSpark BatchDrafter)");
    }
  }
  if (options.max_batch > 1) {
    if (options.kv_cache_mode != KvCacheMode::PerPass) {
      throw std::invalid_argument("--kv-cache-mode last_full requires --max-batch 1 (B=1 qualification control)");
    }
    if (options.loop_passes != PASSES) {
      throw std::invalid_argument("--loop-passes != 3 currently requires --max-batch 1");
    }
    if (options.enable_persona_hooks) {
      throw std::invalid_argument("persona hooks require --max-batch 1 (continuous batching with hooked persona tables is not yet enabled)");
    }
    return make_batch_generator(options, std::move(weights), std::move(ablation));
  }
  for (const Layer& layer : weights.layers) {
    if (static_cast<int>(layer.experts.w13_fmt) > 5 || static_cast<int>(layer.experts.w2_fmt) > 5) {
      throw std::invalid_argument("TP1 GGUF models require --max-batch > 1 (batched wgemm path) or TP > 1");
    }
  }
  return std::make_unique<EngineGenerator>(options, std::move(weights), std::move(ablation));
}

}  // namespace ingine::model
