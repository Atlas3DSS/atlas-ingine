#include "backends/muse_glimmer/muse_glimmer_gpu.h"
#include "backends/muse_glimmer/muse_glimmer_cuda_ops.h"
#include "core/gpu_compat.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>

namespace ingine::backends::muse_glimmer {

namespace {

inline void cuda_check(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("muse_glimmer_gpu: ") + what + ": " + cudaGetErrorString(err));
  }
}

float* upload_f32_vec(const std::vector<float>& v, cudaStream_t stream, std::uint64_t& counter) {
  if (v.empty()) return nullptr;
  float* d = nullptr;
  const std::size_t nb = v.size() * sizeof(float);
  cuda_check(cudaMalloc(&d, nb), "cudaMalloc f32 vec");
  cuda_check(cudaMemcpyAsync(d, v.data(), nb, cudaMemcpyHostToDevice, stream), "cudaMemcpyAsync f32 vec");
  counter += nb;
  return d;
}

struct DeviceLayerLora {
  struct DevDelta {
    int rank = 0, in_dim = 0, out_dim = 0;
    float scale = 1.0f;
    float* d_a = nullptr;
    float* d_b = nullptr;
    void free_dev() noexcept {
      if (d_a) cudaFree(d_a);
      if (d_b) cudaFree(d_b);
      d_a = d_b = nullptr;
      rank = 0;
    }
  };
  DevDelta q_proj, k_proj, v_proj, gate_proj, o_proj, ffn_gate, ffn_up, ffn_down;
  void free_dev() noexcept {
    q_proj.free_dev(); k_proj.free_dev(); v_proj.free_dev(); gate_proj.free_dev();
    o_proj.free_dev(); ffn_gate.free_dev(); ffn_up.free_dev(); ffn_down.free_dev();
  }
};

struct DeviceLayerWeights {
  float* d_attn_norm = nullptr;
  float* d_attn_post_norm = nullptr;
  float* d_attn_q_norm = nullptr;
  float* d_attn_k_norm = nullptr;
  float* d_ffn_norm = nullptr;
  float* d_ffn_post_norm = nullptr;
  DeviceMatrix wq, wk, wv, wgate, wo, ffn_gate, ffn_up, ffn_down;

  void free_dev() noexcept {
    if (d_attn_norm) cudaFree(d_attn_norm);
    if (d_attn_post_norm) cudaFree(d_attn_post_norm);
    if (d_attn_q_norm) cudaFree(d_attn_q_norm);
    if (d_attn_k_norm) cudaFree(d_attn_k_norm);
    if (d_ffn_norm) cudaFree(d_ffn_norm);
    if (d_ffn_post_norm) cudaFree(d_ffn_post_norm);
    d_attn_norm = d_attn_post_norm = d_attn_q_norm = d_attn_k_norm = d_ffn_norm = d_ffn_post_norm = nullptr;
    wq.free_device(); wk.free_device(); wv.free_device(); wgate.free_device();
    wo.free_device(); ffn_gate.free_device(); ffn_up.free_device(); ffn_down.free_device();
  }
};

struct DeviceLayerKv {
  bool is_global = false;
  int max_slots = 0;
  int storage_kind = 0;  // 0=BF16, 1=FractionalQ4, 2=Q4_1
  void* d_k = nullptr;
  void* d_v = nullptr;
  std::size_t bytes = 0;

  void free_dev() noexcept {
    if (d_k) cudaFree(d_k);
    if (d_v) cudaFree(d_v);
    d_k = d_v = nullptr;
    bytes = 0;
  }
};

struct DeviceDFlash2Layer {
  float* d_attn_norm = nullptr;
  float* d_attn_q_norm = nullptr;
  float* d_attn_k_norm = nullptr;
  float* d_ffn_norm = nullptr;
  float* d_attn_conv_base = nullptr;
  float* d_ffn_conv_base = nullptr;
  DeviceMatrix attn_conv_proj, ffn_conv_proj;
  DeviceMatrix wq, wk, wv, wo, ffn_gate, ffn_up, ffn_down;
  std::uint16_t* d_k_ctx = nullptr;  // BF16 injected context KV [max_slots, kv_dim]
  std::uint16_t* d_v_ctx = nullptr;

  void free_dev() noexcept {
    if (d_attn_norm) cudaFree(d_attn_norm);
    if (d_attn_q_norm) cudaFree(d_attn_q_norm);
    if (d_attn_k_norm) cudaFree(d_attn_k_norm);
    if (d_ffn_norm) cudaFree(d_ffn_norm);
    if (d_attn_conv_base) cudaFree(d_attn_conv_base);
    if (d_ffn_conv_base) cudaFree(d_ffn_conv_base);
    if (d_k_ctx) cudaFree(d_k_ctx);
    if (d_v_ctx) cudaFree(d_v_ctx);
    d_attn_norm = d_attn_q_norm = d_attn_k_norm = d_ffn_norm = d_attn_conv_base = d_ffn_conv_base = nullptr;
    d_k_ctx = d_v_ctx = nullptr;
    attn_conv_proj.free_device(); ffn_conv_proj.free_device();
    wq.free_device(); wk.free_device(); wv.free_device(); wo.free_device();
    ffn_gate.free_device(); ffn_up.free_device(); ffn_down.free_device();
  }
};

std::int32_t sample_logits_host(std::span<const float> logits, const ingine::model::Sampling& s, std::mt19937_64& rng) {
  const int V = static_cast<int>(logits.size());
  std::vector<float> work(logits.begin(), logits.end());
  for (std::int32_t ban : s.banned_tokens) {
    if (ban >= 0 && ban < V) work[static_cast<std::size_t>(ban)] = -1e30f;
  }
  if (s.temperature <= 0.0f) {
    int best = 0;
    for (int i = 1; i < V; ++i) {
      if (work[static_cast<std::size_t>(i)] > work[static_cast<std::size_t>(best)]) best = i;
    }
    return best;
  }
  const float inv_t = 1.0f / s.temperature;
  float mx = work[0];
  for (int i = 1; i < V; ++i) mx = std::max(mx, work[static_cast<std::size_t>(i)]);
  std::vector<std::pair<float, int>> items;
  items.reserve(static_cast<std::size_t>(V));
  for (int i = 0; i < V; ++i) {
    const float p = std::exp((work[static_cast<std::size_t>(i)] - mx) * inv_t);
    items.emplace_back(p, i);
  }
  int k = (s.top_k > 0 && s.top_k < V) ? s.top_k : V;
  if (k < V) {
    std::partial_sort(items.begin(), items.begin() + k, items.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    items.resize(static_cast<std::size_t>(k));
  } else {
    std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
  }
  double total = 0.0;
  for (const auto& [p, _] : items) total += double(p);
  if (total <= 0.0) return items[0].second;
  if (s.top_p > 0.0f && s.top_p < 1.0f) {
    double cum = 0.0;
    std::size_t cut = 0;
    for (; cut < items.size(); ++cut) {
      cum += double(items[cut].first) / total;
      if (cum >= double(s.top_p)) {
        ++cut;
        break;
      }
    }
    items.resize(std::max<std::size_t>(1, cut));
    total = 0.0;
    for (const auto& [p, _] : items) total += double(p);
  }
  std::uniform_real_distribution<double> uni(0.0, total);
  double r = uni(rng);
  for (const auto& [p, id] : items) {
    r -= double(p);
    if (r <= 0.0) return id;
  }
  return items.back().second;
}

}  // namespace

struct MuseGlimmerGpuEngine::Impl {
  MuseGlimmerGpuLoadOptions opts;
  MuseGlimmerConfig cfg;
  PreflightQuantSummary preflight;
  MuseGlimmerGpuLoadStats stats;
  mutable std::mutex mu;

  cudaStream_t stream = nullptr;
  int device_id = 0;

  // Backbone device weights
  DeviceMatrix d_token_embd;
  DeviceMatrix d_lm_head;
  float* d_output_norm = nullptr;
  std::vector<DeviceLayerWeights> d_layers;
  std::vector<DeviceLayerKv> d_kv;

  // Scratch buffers sized for max_m = max(prefill_chunk, dflash2_block_size)
  int max_m = 64;
  std::int32_t* d_tokens = nullptr;
  std::int32_t* d_argmax = nullptr;
  float* d_x = nullptr;           // [max_m, H]
  float* d_norm = nullptr;        // [max_m, H]
  float* d_act_q = nullptr;       // [max_m, max(H, I, q_dim)]
  float* d_q = nullptr;           // [max_m, q_dim]
  float* d_k = nullptr;           // [max_m, kv_dim]
  float* d_v = nullptr;           // [max_m, kv_dim]
  float* d_gate = nullptr;        // [max_m, q_dim]
  float* d_attn_out = nullptr;    // [max_m, q_dim]
  float* d_proj = nullptr;        // [max_m, H]
  float* d_ffn_gate = nullptr;    // [max_m, I]
  float* d_ffn_up = nullptr;      // [max_m, I]
  float* d_ffn_mid = nullptr;     // [max_m, I]
  float* d_logits = nullptr;      // [max_m, vocab_size]
  float* d_lora_scratch = nullptr;  // [max_m, 256]

  // Optional DFlash-2 drafter on GPU
  bool has_dflash2 = false;
  MuseGlimmerDFlash2Config df_cfg;
  std::unique_ptr<MuseGlimmerDFlash2Weights> df_host;  // keeps selector codebooks accessible for Viterbi
  DeviceMatrix d_df_fc;
  float* d_df_hidden_norm = nullptr;
  float* d_df_output_norm = nullptr;
  DeviceMatrix d_df_sel_hidden;
  std::vector<DeviceDFlash2Layer> d_df_layers;
  int df_ctx_max_slots = 0;
  int df_injected_len = 0;
  float* d_df_concat = nullptr;   // [max_m, fc_in_dim]
  float* d_df_inp_g = nullptr;    // [max_m, H]
  float* d_df_x = nullptr;        // [block_size, H]
  float* d_df_norm = nullptr;     // [block_size, H]
  float* d_df_conv_dyn = nullptr; // [block_size, conv_proj_dim]
  float* d_df_conv_out = nullptr; // [block_size, H]
  float* d_df_q = nullptr;        // [block_size, df_q_dim]
  float* d_df_k = nullptr;        // [max(max_m, block_size), df_kv_dim]
  float* d_df_v = nullptr;        // [max(max_m, block_size), df_kv_dim]
  float* d_df_attn = nullptr;     // [block_size, df_q_dim]
  float* d_df_res = nullptr;      // [block_size, H]
  float* d_df_sel_gate = nullptr; // [block_size, selector_rank]
  std::int32_t* d_df_topk_ids = nullptr;  // [block_size, 32]
  float* d_df_topk_vals = nullptr;        // [block_size, 32]
  DFlash2BypassController bypass_ctrl;
  std::optional<double> last_drafter_tok_s;

  // Optional mmproj Vision adapter
  bool has_mmproj = false;
  std::unique_ptr<MuseGlimmerVisionWeights> vision_host;
  std::optional<double> last_vision_tok_s;

  // Optional LoRA + Plato's Key hooks
  std::optional<MuseGlimmerAdapterHooks> adapter_hooks = std::nullopt;
  std::vector<DeviceLayerLora> d_loras;

  // Clean elementwise add kernel launcher declared below
  static void vec_add_inplace(float* dst, const float* src, int n, cudaStream_t st);

  // Session / prefix cache tracking & ModelBackend metadata
  ingine::model::BackendCapabilities caps;
  ingine::model::WorkerProfile profile;
  ingine::model::BackendStateIdentity state_id;
  int seq_len = 0;
  std::vector<std::int32_t> cached_tokens;
  int last_reasoning_tokens_burned = 0;
  bool last_empty_content_triggered = false;

  ~Impl() { free_all(); }

  void free_loras() noexcept {
    for (auto& L : d_loras) L.free_dev();
    d_loras.clear();
  }

  void free_all() noexcept {
    cudaSetDevice(device_id);
    if (stream) cudaStreamSynchronize(stream);
    free_loras();
    d_token_embd.free_device();
    d_lm_head.free_device();
    if (d_output_norm) cudaFree(d_output_norm);
    for (auto& L : d_layers) L.free_dev();
    for (auto& kv : d_kv) kv.free_dev();
    auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    cf(d_tokens); cf(d_argmax); cf(d_x); cf(d_norm); cf(d_act_q);
    cf(d_q); cf(d_k); cf(d_v); cf(d_gate); cf(d_attn_out); cf(d_proj);
    cf(d_ffn_gate); cf(d_ffn_up); cf(d_ffn_mid); cf(d_logits); cf(d_lora_scratch);

    d_df_fc.free_device();
    d_df_sel_hidden.free_device();
    cf(d_df_hidden_norm); cf(d_df_output_norm);
    for (auto& L : d_df_layers) L.free_dev();
    cf(d_df_concat); cf(d_df_inp_g); cf(d_df_x); cf(d_df_norm); cf(d_df_conv_dyn); cf(d_df_conv_out);
    cf(d_df_q); cf(d_df_k); cf(d_df_v); cf(d_df_attn); cf(d_df_res); cf(d_df_sel_gate);
    cf(d_df_topk_ids); cf(d_df_topk_vals);

    if (stream) {
      cudaStreamDestroy(stream);
      stream = nullptr;
    }
  }

  void upload_loras(const MuseGlimmerAdapterHooks* hooks) {
    free_loras();
    if (!hooks || hooks->layer_loras.empty()) return;
    d_loras.resize(static_cast<std::size_t>(cfg.num_hidden_layers));
    std::uint64_t dummy = 0;
    auto up = [&](const std::optional<LoraMatrixDelta>& src, DeviceLayerLora::DevDelta& dst) {
      if (!src || src->rank <= 0) return;
      dst.rank = src->rank;
      dst.in_dim = src->in_dim;
      dst.out_dim = src->out_dim;
      dst.scale = src->scale;
      dst.d_a = upload_f32_vec(src->a, stream, dummy);
      dst.d_b = upload_f32_vec(src->b, stream, dummy);
    };
    for (int il = 0; il < cfg.num_hidden_layers && static_cast<std::size_t>(il) < hooks->layer_loras.size(); ++il) {
      const auto& S = hooks->layer_loras[static_cast<std::size_t>(il)];
      auto& D = d_loras[static_cast<std::size_t>(il)];
      up(S.q_proj, D.q_proj); up(S.k_proj, D.k_proj); up(S.v_proj, D.v_proj); up(S.gate_proj, D.gate_proj);
      up(S.o_proj, D.o_proj); up(S.ffn_gate, D.ffn_gate); up(S.ffn_up, D.ffn_up); up(S.ffn_down, D.ffn_down);
    }
    cuda_check(cudaStreamSynchronize(stream), "sync lora upload");
  }

  void apply_lora_if_present(const DeviceLayerLora::DevDelta& d, const float* x, float* y, int m) {
    if (d.rank <= 0 || !d.d_a || !d.d_b) return;
    launch_muse_lora_add(x, d.d_a, d.d_b, d_lora_scratch, y, m, d.in_dim, d.rank, d.out_dim, d.scale, stream);
  }

  // Executes one chunk of `m` tokens (or precomputed visual+text embeddings if `override_embeds` non-null)
  // starting at `pos0 = seq_len`. Captures DFlash-2 tap features into `d_df_concat` if `has_dflash2`.
  void run_backbone_chunk(std::span<const std::int32_t> toks, const float* host_override_embeds, bool need_all_logits) {
    const int m = static_cast<int>(toks.size());
    if (m <= 0 || m > max_m) throw std::invalid_argument("muse_glimmer_gpu: chunk size out of bounds");
    if (seq_len + m > opts.max_ctx) throw std::invalid_argument("muse_glimmer_gpu: context exceeds max_ctx");

    const int H = cfg.hidden_size;
    const int I = cfg.intermediate_size;
    const int q_dim = cfg.q_dim();
    const int kv_dim = cfg.kv_dim();
    const int pos0 = seq_len;

    if (host_override_embeds) {
      cuda_check(cudaMemcpyAsync(d_x, host_override_embeds, static_cast<std::size_t>(m) * H * sizeof(float),
                                 cudaMemcpyHostToDevice, stream),
                 "copy override embeds");
      launch_muse_rmsnorm(d_x, nullptr, d_x, m, H, cfg.rms_norm_eps, stream);
    } else {
      cuda_check(cudaMemcpyAsync(d_tokens, toks.data(), static_cast<std::size_t>(m) * sizeof(std::int32_t),
                                 cudaMemcpyHostToDevice, stream),
                 "copy tokens");
      launch_muse_embed_rmsnorm(d_token_embd, d_tokens, d_x, m, cfg.rms_norm_eps, stream);
    }

    const int n_df_taps = has_dflash2 ? static_cast<int>(df_cfg.target_layer_output_ids.size()) : 0;

    for (int il = 0; il < cfg.num_hidden_layers; ++il) {
      const auto& Lw = d_layers[static_cast<std::size_t>(il)];
      auto& Lkv = d_kv[static_cast<std::size_t>(il)];
      const DeviceLayerLora* ll = (static_cast<std::size_t>(il) < d_loras.size()) ? &d_loras[static_cast<std::size_t>(il)] : nullptr;

      // 1. Pre-attn RMSNorm + optional QAT dynamic INT8 act quant
      launch_muse_rmsnorm(d_x, Lw.d_attn_norm, d_norm, m, H, cfg.rms_norm_eps, stream);
      const float* attn_in = d_norm;
      if (opts.use_dynamic_int8_act) {
        launch_muse_int8_act_quant(d_norm, d_act_q, m, H, stream);
        attn_in = d_act_q;
      }

      // 2. Q, K, V, Gate projections + optional LoRA
      launch_muse_matmul_f32(Lw.wq, attn_in, d_q, m, stream);
      launch_muse_matmul_f32(Lw.wk, attn_in, d_k, m, stream);
      launch_muse_matmul_f32(Lw.wv, attn_in, d_v, m, stream);
      launch_muse_matmul_f32(Lw.wgate, attn_in, d_gate, m, stream);
      if (ll) {
        apply_lora_if_present(ll->q_proj, attn_in, d_q, m);
        apply_lora_if_present(ll->k_proj, attn_in, d_k, m);
        apply_lora_if_present(ll->v_proj, attn_in, d_v, m);
        apply_lora_if_present(ll->gate_proj, attn_in, d_gate, m);
      }

      // 3. Per-head QK-Norm (attn_q_norm = 3.87) + Local-RoPE / Global-NoPE
      launch_muse_qk_norm_rope(d_q, d_k, Lw.d_attn_q_norm, Lw.d_attn_k_norm, m, pos0, cfg.num_attention_heads,
                               cfg.num_key_value_heads, cfg.head_dim, cfg.rms_norm_eps, cfg.rope_base_for_layer(il),
                               cfg.rope_interleaved, stream);

      // 4. Hybrid KV store + causal GQA SDPA (local ring has +prefill_chunk headroom so chunk never aliases!)
      launch_muse_kv_store(d_k, d_v, Lkv.d_k, Lkv.d_v, m, pos0, Lkv.max_slots, kv_dim, Lkv.is_global,
                           Lkv.storage_kind, stream);
      launch_muse_sdpa_hybrid(d_q, Lkv.d_k, Lkv.d_v, d_attn_out, m, pos0, Lkv.max_slots, cfg.sliding_window,
                              Lkv.is_global, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                              Lkv.storage_kind, stream);

      // 5. Sigmoid attention output gate + o_proj + post-norm(1e-8) residual add
      launch_muse_attn_sigmoid_gate(d_attn_out, d_gate, m * q_dim, stream);
      const float* o_in = d_attn_out;
      if (opts.use_dynamic_int8_act) {
        launch_muse_int8_act_quant(d_attn_out, d_act_q, m, q_dim, stream);
        o_in = d_act_q;
      }
      launch_muse_matmul_f32(Lw.wo, o_in, d_proj, m, stream);
      if (ll) apply_lora_if_present(ll->o_proj, o_in, d_proj, m);
      launch_muse_post_rmsnorm_add(d_proj, Lw.d_attn_post_norm, d_x, m, H, cfg.post_norm_eps, stream);

      // 6. Pre-FFN RMSNorm + SwiGLU FFN + post-norm(1e-8) residual add
      launch_muse_rmsnorm(d_x, Lw.d_ffn_norm, d_norm, m, H, cfg.rms_norm_eps, stream);
      const float* ffn_in = d_norm;
      if (opts.use_dynamic_int8_act) {
        launch_muse_int8_act_quant(d_norm, d_act_q, m, H, stream);
        ffn_in = d_act_q;
      }
      launch_muse_matmul_f32(Lw.ffn_gate, ffn_in, d_ffn_gate, m, stream);
      launch_muse_matmul_f32(Lw.ffn_up, ffn_in, d_ffn_up, m, stream);
      if (ll) {
        apply_lora_if_present(ll->ffn_gate, ffn_in, d_ffn_gate, m);
        apply_lora_if_present(ll->ffn_up, ffn_in, d_ffn_up, m);
      }
      launch_muse_swiglu(d_ffn_gate, d_ffn_up, d_ffn_mid, m * I, stream);
      const float* down_in = d_ffn_mid;
      if (opts.use_dynamic_int8_act) {
        launch_muse_int8_act_quant(d_ffn_mid, d_act_q, m, I, stream);
        down_in = d_act_q;
      }
      launch_muse_matmul_f32(Lw.ffn_down, down_in, d_proj, m, stream);
      if (ll) apply_lora_if_present(ll->ffn_down, down_in, d_proj, m);
      launch_muse_post_rmsnorm_add(d_proj, Lw.d_ffn_post_norm, d_x, m, H, cfg.post_norm_eps, stream);

      // 7. Capture DFlash-2 target features [m, n_df_taps * H] on GPU
      if (has_dflash2) {
        for (int ti = 0; ti < n_df_taps; ++ti) {
          if (df_cfg.target_layer_output_ids[static_cast<std::size_t>(ti)] == il) {
            const std::size_t dst_pitch = static_cast<std::size_t>(n_df_taps) * H * sizeof(float);
            const std::size_t src_pitch = static_cast<std::size_t>(H) * sizeof(float);
            cuda_check(cudaMemcpy2DAsync(d_df_concat + static_cast<std::size_t>(ti) * H, dst_pitch, d_x, src_pitch,
                                         src_pitch, static_cast<std::size_t>(m), cudaMemcpyDeviceToDevice, stream),
                       "capture dflash2 tap");
          }
        }
      }

      // 8. Optional Plato's Key residual tap callback
      if (adapter_hooks && adapter_hooks->on_residual_tap) {
        const auto& taps = adapter_hooks->plato_tap_layers;
        if (std::find(taps.begin(), taps.end(), il) != taps.end()) {
          std::vector<float> h_tap(static_cast<std::size_t>(m) * H);
          cuda_check(cudaMemcpyAsync(h_tap.data(), d_x, h_tap.size() * sizeof(float), cudaMemcpyDeviceToHost, stream),
                     "d2h plato tap");
          cuda_check(cudaStreamSynchronize(stream), "sync plato tap");
          adapter_hooks->on_residual_tap(MuseGlimmerResidualTap{il, m, H, h_tap});
        }
      }
    }

    seq_len += m;

    // 9. Inject captured target features into DFlash-2 context KV ring on GPU
    if (has_dflash2) {
      inject_dflash2_gpu(m, pos0);
    }

    // 10. Final RMSNorm + lm_head + output_multiplier + tanh softcap(20.0)
    const int logit_m = need_all_logits ? m : 1;
    const float* final_x = need_all_logits ? d_x : (d_x + static_cast<std::size_t>(m - 1) * H);
    launch_muse_rmsnorm(final_x, d_output_norm, d_norm, logit_m, H, cfg.rms_norm_eps, stream);
    const float* head_in = d_norm;
    if (opts.use_dynamic_int8_act) {
      launch_muse_int8_act_quant(d_norm, d_act_q, logit_m, H, stream);
      head_in = d_act_q;
    }
    launch_muse_matmul_f32(d_lm_head, head_in, d_logits, logit_m, stream);
    launch_muse_logit_softcap(d_logits, logit_m * cfg.vocab_size, cfg.output_multiplier, cfg.final_logit_softcapping,
                              stream);
  }

  void inject_dflash2_gpu(int m, int pos0) {
    const int H = df_cfg.hidden_size;
    const int df_kv_dim = df_cfg.num_key_value_heads * df_cfg.head_dim;
    launch_muse_matmul_f32(d_df_fc, d_df_concat, d_df_inp_g, m, stream);
    launch_muse_rmsnorm(d_df_inp_g, d_df_hidden_norm, d_df_inp_g, m, H, df_cfg.rms_norm_eps, stream);
    for (int il = 0; il < df_cfg.num_hidden_layers; ++il) {
      auto& L = d_df_layers[static_cast<std::size_t>(il)];
      launch_muse_matmul_f32(L.wk, d_df_inp_g, d_df_k, m, stream);
      launch_muse_matmul_f32(L.wv, d_df_inp_g, d_df_v, m, stream);
      // K-norm + RoPE on injected K (pass nullptr Q with n_qh=0; DFlash-2 uses half-split RoPE in both GGUF & HF)
      launch_muse_qk_norm_rope(nullptr, d_df_k, nullptr, L.d_attn_k_norm, m, pos0, 0, df_cfg.num_key_value_heads,
                               df_cfg.head_dim, df_cfg.rms_norm_eps, df_cfg.rope_theta, /*rope_interleaved=*/false,
                               stream);
      launch_muse_kv_store(d_df_k, d_df_v, L.d_k_ctx, L.d_v_ctx, m, pos0, df_ctx_max_slots, df_kv_dim,
                           /*is_global=*/false, /*storage_kind=BF16*/ 0, stream);
    }
    df_injected_len = pos0 + m;
  }

  std::vector<std::int32_t> draft_dflash2_full(std::int32_t anchor_token, int anchor_pos, int B);
};

// Clean elementwise add kernel for DFlash-2 residual updates (`dst[i] += src[i]`).
__global__ void k_vec_add_inplace(float* __restrict__ dst, const float* __restrict__ src, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] += src[i];
}

void MuseGlimmerGpuEngine::Impl::vec_add_inplace(float* dst, const float* src, int n, cudaStream_t st) {
  if (n <= 0) return;
  k_vec_add_inplace<<<(n + 255) / 256, 256, 0, st>>>(dst, src, n);
  cuda_check(cudaGetLastError(), "k_vec_add_inplace");
}

std::vector<std::int32_t> MuseGlimmerGpuEngine::Impl::draft_dflash2_full(std::int32_t anchor_token, int anchor_pos,
                                                                         int B) {
  auto& s = *this;
  const auto& dc = s.df_cfg;
  const int H = dc.hidden_size;
  const int I = dc.intermediate_size;
  const int V = s.cfg.vocab_size;
  const int top_k = std::min(dc.selector_top_k, V);
  const int rank = dc.selector_rank;

  std::vector<std::int32_t> block_toks(static_cast<std::size_t>(B), dc.mask_token_id);
  block_toks[0] = anchor_token;
  cuda_check(cudaMemcpyAsync(s.d_tokens, block_toks.data(), static_cast<std::size_t>(B) * sizeof(std::int32_t),
                             cudaMemcpyHostToDevice, s.stream),
             "dflash2 copy block toks");
  launch_muse_embed_rmsnorm(s.d_token_embd, s.d_tokens, s.d_df_x, B, /*eps=0 skips norm*/ 0.0f, s.stream);

  const int ctx_count = std::min(s.df_injected_len, std::min(anchor_pos, dc.sliding_window));
  const int ctx_start_pos = anchor_pos - ctx_count;
  const int ctx_start_slot = (ctx_count > 0) ? (ctx_start_pos % s.df_ctx_max_slots) : 0;

  for (int il = 0; il < dc.num_hidden_layers; ++il) {
    const auto& L = s.d_df_layers[static_cast<std::size_t>(il)];
    launch_muse_rmsnorm(s.d_df_x, L.d_attn_norm, s.d_df_norm, B, H, dc.rms_norm_eps, s.stream);
    launch_muse_matmul_f32(L.attn_conv_proj, s.d_df_norm, s.d_df_conv_dyn, B, s.stream);
    launch_dflash2_conv(s.d_df_norm, s.d_df_conv_dyn, L.d_attn_conv_base, s.d_df_conv_out, B, H, dc.conv_kernel_size,
                        dc.conv_group_size, /*side=*/0, s.stream);

    launch_muse_matmul_f32(L.wq, s.d_df_conv_out, s.d_df_q, B, s.stream);
    launch_muse_matmul_f32(L.wk, s.d_df_conv_out, s.d_df_k, B, s.stream);
    launch_muse_matmul_f32(L.wv, s.d_df_conv_out, s.d_df_v, B, s.stream);
    launch_muse_qk_norm_rope(s.d_df_q, s.d_df_k, L.d_attn_q_norm, L.d_attn_k_norm, B, anchor_pos,
                             dc.num_attention_heads, dc.num_key_value_heads, dc.head_dim, dc.rms_norm_eps,
                             dc.rope_theta, /*rope_interleaved=*/false, s.stream);
    launch_dflash2_sdpa(s.d_df_q, s.d_df_k, s.d_df_v, L.d_k_ctx, L.d_v_ctx, s.d_df_attn, B, ctx_count, ctx_start_slot,
                        s.df_ctx_max_slots, dc.num_attention_heads, dc.num_key_value_heads, dc.head_dim, s.stream);
    launch_muse_matmul_f32(L.wo, s.d_df_attn, s.d_df_res, B, s.stream);
    launch_dflash2_conv(s.d_df_res, s.d_df_conv_dyn, L.d_attn_conv_base, s.d_df_conv_out, B, H, dc.conv_kernel_size,
                        dc.conv_group_size, /*side=*/1, s.stream);
    vec_add_inplace(s.d_df_x, s.d_df_conv_out, B * H, s.stream);

    launch_muse_rmsnorm(s.d_df_x, L.d_ffn_norm, s.d_df_norm, B, H, dc.rms_norm_eps, s.stream);
    launch_muse_matmul_f32(L.ffn_conv_proj, s.d_df_norm, s.d_df_conv_dyn, B, s.stream);
    launch_dflash2_conv(s.d_df_norm, s.d_df_conv_dyn, L.d_ffn_conv_base, s.d_df_conv_out, B, H, dc.conv_kernel_size,
                        dc.conv_group_size, /*side=*/0, s.stream);
    launch_muse_matmul_f32(L.ffn_gate, s.d_df_conv_out, s.d_ffn_gate, B, s.stream);
    launch_muse_matmul_f32(L.ffn_up, s.d_df_conv_out, s.d_ffn_up, B, s.stream);
    launch_muse_swiglu(s.d_ffn_gate, s.d_ffn_up, s.d_ffn_mid, B * I, s.stream);
    launch_muse_matmul_f32(L.ffn_down, s.d_ffn_mid, s.d_df_res, B, s.stream);
    launch_dflash2_conv(s.d_df_res, s.d_df_conv_dyn, L.d_ffn_conv_base, s.d_df_conv_out, B, H, dc.conv_kernel_size,
                        dc.conv_group_size, /*side=*/1, s.stream);
    vec_add_inplace(s.d_df_x, s.d_df_conv_out, B * H, s.stream);
  }

  // Final norm + selector_hidden gate + shared target lm_head + target logit scale/softcap + GPU top-k for [1..B-1]
  launch_muse_rmsnorm(s.d_df_x, s.d_df_output_norm, s.d_df_norm, B, H, dc.rms_norm_eps, s.stream);
  launch_muse_matmul_f32(s.d_df_sel_hidden, s.d_df_norm, s.d_df_sel_gate, B, s.stream);
  launch_muse_matmul_f32(s.d_lm_head, s.d_df_norm + H, s.d_logits, B - 1, s.stream);
  launch_muse_logit_softcap(s.d_logits, (B - 1) * V, dc.logit_scale, dc.final_logit_softcapping, s.stream);
  launch_muse_topk(s.d_logits, s.d_df_topk_ids, s.d_df_topk_vals, B - 1, V, top_k, s.stream);

  std::vector<std::int32_t> h_topk_ids(static_cast<std::size_t>(B - 1) * top_k);
  std::vector<float> h_topk_vals(static_cast<std::size_t>(B - 1) * top_k);
  std::vector<float> h_gate(static_cast<std::size_t>(B) * rank);
  cuda_check(cudaMemcpyAsync(h_topk_ids.data(), s.d_df_topk_ids, h_topk_ids.size() * sizeof(std::int32_t),
                             cudaMemcpyDeviceToHost, s.stream),
             "d2h df topk ids");
  cuda_check(cudaMemcpyAsync(h_topk_vals.data(), s.d_df_topk_vals, h_topk_vals.size() * sizeof(float),
                             cudaMemcpyDeviceToHost, s.stream),
             "d2h df topk vals");
  cuda_check(cudaMemcpyAsync(h_gate.data(), s.d_df_sel_gate, h_gate.size() * sizeof(float), cudaMemcpyDeviceToHost, s.stream),
             "d2h df gate");
  cuda_check(cudaStreamSynchronize(s.stream), "sync df draft");

  // Candidate selector exact Viterbi DP over top-k at positions 1..B-1
  std::vector<std::vector<std::int32_t>> cand_ids(static_cast<std::size_t>(B), std::vector<std::int32_t>(static_cast<std::size_t>(top_k)));
  std::vector<std::vector<float>> cand_unary(static_cast<std::size_t>(B), std::vector<float>(static_cast<std::size_t>(top_k)));
  for (int b = 1; b < B; ++b) {
    for (int k = 0; k < top_k; ++k) {
      cand_ids[static_cast<std::size_t>(b)][static_cast<std::size_t>(k)] =
          h_topk_ids[static_cast<std::size_t>(b - 1) * top_k + k];
      cand_unary[static_cast<std::size_t>(b)][static_cast<std::size_t>(k)] =
          h_topk_vals[static_cast<std::size_t>(b - 1) * top_k + k];
    }
  }

  // DFlash-2 candidate selector: exact forward greedy chain walk over top-k lattice (matches dflash2.cpp / speculative.cpp).
  std::vector<std::int32_t> draft(static_cast<std::size_t>(B - 1), 0);
  std::vector<float> prev_emb(static_cast<std::size_t>(rank));
  std::vector<float> next_emb(static_cast<std::size_t>(rank));

  std::int32_t pred_tok = anchor_token;
  for (int b = 1; b < B; ++b) {
    dequant_matrix_rows_f32(s.df_host->selector_predecessor, pred_tok, 1, prev_emb.data());
    const float* gb = h_gate.data() + static_cast<std::size_t>(b) * rank;
    float best_v = -1e30f;
    int best_k = 0;
    for (int k = 0; k < top_k; ++k) {
      dequant_matrix_rows_f32(s.df_host->selector_successor, cand_ids[static_cast<std::size_t>(b)][static_cast<std::size_t>(k)], 1, next_emb.data());
      double pair = 0.0;
      for (int r = 0; r < rank; ++r) {
        pair += double(prev_emb[static_cast<std::size_t>(r)]) * double(gb[r]) * double(next_emb[static_cast<std::size_t>(r)]);
      }
      const float sc = cand_unary[static_cast<std::size_t>(b)][static_cast<std::size_t>(k)] + static_cast<float>(pair);
      if (sc > best_v) {
        best_v = sc;
        best_k = k;
      }
    }
    pred_tok = cand_ids[static_cast<std::size_t>(b)][static_cast<std::size_t>(best_k)];
    draft[static_cast<std::size_t>(b - 1)] = pred_tok;
  }
  return draft;
}

MuseGlimmerGpuEngine::MuseGlimmerGpuEngine(const MuseGlimmerGpuLoadOptions& opts) : impl_(std::make_unique<Impl>()) {
  const auto t0 = std::chrono::steady_clock::now();
  auto& s = *impl_;
  s.opts = opts;
  s.device_id = opts.device_id;
  s.bypass_ctrl = DFlash2BypassController(opts.dflash2_bypass_threshold_pct);
  cuda_check(cudaSetDevice(s.device_id), "cudaSetDevice");
  cudaDeviceProp prop{};
  cuda_check(cudaGetDeviceProperties(&prop, s.device_id), "cudaGetDeviceProperties");
  s.stats.device_arch = "sm_" + std::to_string(prop.major * 10 + prop.minor);
  cuda_check(cudaStreamCreate(&s.stream), "cudaStreamCreate");

  MuseGlimmerWeights host_w = MuseGlimmerWeights::load(opts.model_path, opts.run_kurtosis_preflight);
  s.cfg = host_w.config;
  s.preflight = host_w.preflight;

  const int H = s.cfg.hidden_size;
  const int I = s.cfg.intermediate_size;
  const int q_dim = s.cfg.q_dim();
  const int kv_dim = s.cfg.kv_dim();
  s.max_m = std::max(1, std::max(opts.prefill_chunk, opts.dflash2_block_size));

  // Upload backbone quantized weights directly to VRAM
  s.d_token_embd = upload_matrix_to_device(host_w.token_embd, s.stream);
  s.d_lm_head = upload_matrix_to_device(host_w.lm_head, s.stream);
  s.stats.backbone_vram_bytes += s.d_token_embd.bytes + s.d_lm_head.bytes;
  s.d_output_norm = upload_f32_vec(host_w.output_norm, s.stream, s.stats.backbone_vram_bytes);

  s.d_layers.resize(static_cast<std::size_t>(s.cfg.num_hidden_layers));
  for (int il = 0; il < s.cfg.num_hidden_layers; ++il) {
    const auto& HL = host_w.layers[static_cast<std::size_t>(il)];
    auto& DL = s.d_layers[static_cast<std::size_t>(il)];
    DL.d_attn_norm = upload_f32_vec(HL.attn_norm, s.stream, s.stats.backbone_vram_bytes);
    DL.d_attn_post_norm = upload_f32_vec(HL.attn_post_norm, s.stream, s.stats.backbone_vram_bytes);
    DL.d_attn_q_norm = upload_f32_vec(HL.attn_q_norm, s.stream, s.stats.backbone_vram_bytes);
    DL.d_attn_k_norm = upload_f32_vec(HL.attn_k_norm, s.stream, s.stats.backbone_vram_bytes);
    DL.d_ffn_norm = upload_f32_vec(HL.ffn_norm, s.stream, s.stats.backbone_vram_bytes);
    DL.d_ffn_post_norm = upload_f32_vec(HL.ffn_post_norm, s.stream, s.stats.backbone_vram_bytes);
    DL.wq = upload_matrix_to_device(HL.wq, s.stream);
    DL.wk = upload_matrix_to_device(HL.wk, s.stream);
    DL.wv = upload_matrix_to_device(HL.wv, s.stream);
    DL.wgate = upload_matrix_to_device(HL.wgate, s.stream);
    DL.wo = upload_matrix_to_device(HL.wo, s.stream);
    DL.ffn_gate = upload_matrix_to_device(HL.ffn_gate, s.stream);
    DL.ffn_up = upload_matrix_to_device(HL.ffn_up, s.stream);
    DL.ffn_down = upload_matrix_to_device(HL.ffn_down, s.stream);
    s.stats.backbone_vram_bytes += DL.wq.bytes + DL.wk.bytes + DL.wv.bytes + DL.wgate.bytes +
                                   DL.wo.bytes + DL.ffn_gate.bytes + DL.ffn_up.bytes + DL.ffn_down.bytes;
  }

  // Allocate 3:1 Hybrid KV Cache (local ring includes +max_m headroom to guarantee zero aliasing on batched prefill!)
  const int local_kind = (opts.kv_policy == HybridKvPolicy::LocalQ4GlobalBf16 ||
                          opts.kv_policy == HybridKvPolicy::GlobalQ4LocalQ4) ? 2 : 0;
  const int global_kind = (opts.kv_policy == HybridKvPolicy::GlobalQ4LocalBf16 ||
                           opts.kv_policy == HybridKvPolicy::GlobalQ4LocalQ4) ? 1 : 0;
  s.d_kv.resize(static_cast<std::size_t>(s.cfg.num_hidden_layers));
  for (int il = 0; il < s.cfg.num_hidden_layers; ++il) {
    auto& K = s.d_kv[static_cast<std::size_t>(il)];
    K.is_global = s.cfg.is_global_layer(il);
    K.storage_kind = K.is_global ? global_kind : local_kind;
    K.max_slots = K.is_global ? opts.max_ctx : std::min(opts.max_ctx, s.cfg.sliding_window + s.max_m);
    const std::size_t per_tok_bytes =
        (K.storage_kind == 0) ? (static_cast<std::size_t>(kv_dim) * 2u) : (static_cast<std::size_t>(kv_dim / 32) * 20u);
    const std::size_t buf_bytes = static_cast<std::size_t>(K.max_slots) * per_tok_bytes;
    cuda_check(cudaMalloc(&K.d_k, buf_bytes), "cudaMalloc kv k");
    cuda_check(cudaMalloc(&K.d_v, buf_bytes), "cudaMalloc kv v");
    cuda_check(cudaMemsetAsync(K.d_k, 0, buf_bytes, s.stream), "memset kv k");
    cuda_check(cudaMemsetAsync(K.d_v, 0, buf_bytes, s.stream), "memset kv v");
    K.bytes = 2u * buf_bytes;
    s.stats.kv_vram_bytes += K.bytes;
  }

  // Allocate scratch buffers
  auto alloc_f = [&](float*& ptr, std::size_t count) {
    const std::size_t nb = count * sizeof(float);
    cuda_check(cudaMalloc(&ptr, nb), "cudaMalloc scratch");
    s.stats.scratch_vram_bytes += nb;
  };
  cuda_check(cudaMalloc(&s.d_tokens, static_cast<std::size_t>(s.max_m) * sizeof(std::int32_t)), "d_tokens");
  cuda_check(cudaMalloc(&s.d_argmax, static_cast<std::size_t>(s.max_m) * sizeof(std::int32_t)), "d_argmax");
  alloc_f(s.d_x, static_cast<std::size_t>(s.max_m) * H);
  alloc_f(s.d_norm, static_cast<std::size_t>(s.max_m) * H);
  alloc_f(s.d_act_q, static_cast<std::size_t>(s.max_m) * std::max({H, I, q_dim}));
  alloc_f(s.d_q, static_cast<std::size_t>(s.max_m) * q_dim);
  alloc_f(s.d_k, static_cast<std::size_t>(s.max_m) * kv_dim);
  alloc_f(s.d_v, static_cast<std::size_t>(s.max_m) * kv_dim);
  alloc_f(s.d_gate, static_cast<std::size_t>(s.max_m) * q_dim);
  alloc_f(s.d_attn_out, static_cast<std::size_t>(s.max_m) * q_dim);
  alloc_f(s.d_proj, static_cast<std::size_t>(s.max_m) * H);
  alloc_f(s.d_ffn_gate, static_cast<std::size_t>(s.max_m) * I);
  alloc_f(s.d_ffn_up, static_cast<std::size_t>(s.max_m) * I);
  alloc_f(s.d_ffn_mid, static_cast<std::size_t>(s.max_m) * I);
  alloc_f(s.d_logits, static_cast<std::size_t>(s.max_m) * s.cfg.vocab_size);
  alloc_f(s.d_lora_scratch, static_cast<std::size_t>(s.max_m) * 256u);

  // Optional DFlash-2 drafter upload
  if (!opts.dflash2_path.empty()) {
    s.df_host = std::make_unique<MuseGlimmerDFlash2Weights>(
        MuseGlimmerDFlash2Weights::load(opts.dflash2_path, s.cfg));
    s.df_cfg = s.df_host->config;
    s.has_dflash2 = true;
    s.d_df_fc = upload_matrix_to_device(s.df_host->fc, s.stream);
    s.d_df_sel_hidden = upload_matrix_to_device(s.df_host->selector_hidden, s.stream);
    s.stats.drafter_vram_bytes += s.d_df_fc.bytes + s.d_df_sel_hidden.bytes;
    s.d_df_hidden_norm = upload_f32_vec(s.df_host->hidden_norm, s.stream, s.stats.drafter_vram_bytes);
    s.d_df_output_norm = upload_f32_vec(s.df_host->output_norm, s.stream, s.stats.drafter_vram_bytes);

    s.df_ctx_max_slots = std::min(opts.max_ctx, s.df_cfg.sliding_window + s.max_m);
    const int df_kv_dim = s.df_cfg.num_key_value_heads * s.df_cfg.head_dim;
    const int df_q_dim = s.df_cfg.num_attention_heads * s.df_cfg.head_dim;
    const int B = s.df_cfg.block_size;

    s.d_df_layers.resize(static_cast<std::size_t>(s.df_cfg.num_hidden_layers));
    for (int il = 0; il < s.df_cfg.num_hidden_layers; ++il) {
      const auto& HL = s.df_host->layers[static_cast<std::size_t>(il)];
      auto& DL = s.d_df_layers[static_cast<std::size_t>(il)];
      DL.d_attn_norm = upload_f32_vec(HL.attn_norm, s.stream, s.stats.drafter_vram_bytes);
      DL.d_attn_q_norm = upload_f32_vec(HL.attn_q_norm, s.stream, s.stats.drafter_vram_bytes);
      DL.d_attn_k_norm = upload_f32_vec(HL.attn_k_norm, s.stream, s.stats.drafter_vram_bytes);
      DL.d_ffn_norm = upload_f32_vec(HL.ffn_norm, s.stream, s.stats.drafter_vram_bytes);
      DL.d_attn_conv_base = upload_f32_vec(HL.attn_conv_base, s.stream, s.stats.drafter_vram_bytes);
      DL.d_ffn_conv_base = upload_f32_vec(HL.ffn_conv_base, s.stream, s.stats.drafter_vram_bytes);
      DL.attn_conv_proj = upload_matrix_to_device(HL.attn_conv_proj, s.stream);
      DL.ffn_conv_proj = upload_matrix_to_device(HL.ffn_conv_proj, s.stream);
      DL.wq = upload_matrix_to_device(HL.wq, s.stream);
      DL.wk = upload_matrix_to_device(HL.wk, s.stream);
      DL.wv = upload_matrix_to_device(HL.wv, s.stream);
      DL.wo = upload_matrix_to_device(HL.wo, s.stream);
      DL.ffn_gate = upload_matrix_to_device(HL.ffn_gate, s.stream);
      DL.ffn_up = upload_matrix_to_device(HL.ffn_up, s.stream);
      DL.ffn_down = upload_matrix_to_device(HL.ffn_down, s.stream);
      s.stats.drafter_vram_bytes += DL.attn_conv_proj.bytes + DL.ffn_conv_proj.bytes + DL.wq.bytes + DL.wk.bytes +
                                    DL.wv.bytes + DL.wo.bytes + DL.ffn_gate.bytes + DL.ffn_up.bytes + DL.ffn_down.bytes;
      const std::size_t ctx_bytes = static_cast<std::size_t>(s.df_ctx_max_slots) * df_kv_dim * sizeof(std::uint16_t);
      cuda_check(cudaMalloc(&DL.d_k_ctx, ctx_bytes), "d_df_k_ctx");
      cuda_check(cudaMalloc(&DL.d_v_ctx, ctx_bytes), "d_df_v_ctx");
      cuda_check(cudaMemsetAsync(DL.d_k_ctx, 0, ctx_bytes, s.stream), "memset df k");
      cuda_check(cudaMemsetAsync(DL.d_v_ctx, 0, ctx_bytes, s.stream), "memset df v");
      s.stats.drafter_vram_bytes += 2u * ctx_bytes;
    }
    alloc_f(s.d_df_concat, static_cast<std::size_t>(s.max_m) * s.df_cfg.fc_in_dim());
    alloc_f(s.d_df_inp_g, static_cast<std::size_t>(s.max_m) * H);
    alloc_f(s.d_df_x, static_cast<std::size_t>(B) * H);
    alloc_f(s.d_df_norm, static_cast<std::size_t>(B) * H);
    alloc_f(s.d_df_conv_dyn, static_cast<std::size_t>(B) * s.df_cfg.conv_proj_dim());
    alloc_f(s.d_df_conv_out, static_cast<std::size_t>(B) * H);
    alloc_f(s.d_df_q, static_cast<std::size_t>(B) * df_q_dim);
    alloc_f(s.d_df_k, static_cast<std::size_t>(std::max(s.max_m, B)) * df_kv_dim);
    alloc_f(s.d_df_v, static_cast<std::size_t>(std::max(s.max_m, B)) * df_kv_dim);
    alloc_f(s.d_df_attn, static_cast<std::size_t>(B) * df_q_dim);
    alloc_f(s.d_df_res, static_cast<std::size_t>(B) * H);
    alloc_f(s.d_df_sel_gate, static_cast<std::size_t>(B) * s.df_cfg.selector_rank);
    cuda_check(cudaMalloc(&s.d_df_topk_ids, static_cast<std::size_t>(B) * 32u * sizeof(std::int32_t)), "d_df_topk_ids");
    alloc_f(s.d_df_topk_vals, static_cast<std::size_t>(B) * 32u);
  }

  // Optional mmproj Vision adapter
  if (!opts.mmproj_path.empty()) {
    s.vision_host = std::make_unique<MuseGlimmerVisionWeights>(MuseGlimmerVisionWeights::load(opts.mmproj_path));
    s.has_mmproj = true;
  }

  // Optional startup LoRA / Plato's Key hooks
  if (opts.adapter_hooks) {
    s.adapter_hooks = opts.adapter_hooks;
    s.upload_loras(&*s.adapter_hooks);
  }

  cuda_check(cudaStreamSynchronize(s.stream), "sync init");
  s.stats.load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

  // Populate ModelBackend capabilities, WorkerProfile, and BackendStateIdentity
  s.caps.family = ingine::model::ModelFamily::MuseGlimmer;
  s.caps.backend_name = "muse_glimmer-cuda";
  s.caps.architecture = s.cfg.architecture;
  s.caps.supports_text = true;
  s.caps.supports_images = s.has_mmproj;
  s.caps.supports_speculation = s.has_dflash2;
  s.caps.supports_prefix_cache = opts.prefix_cache;
  s.caps.supports_logit_capture = true;
  s.caps.supported_gears = {"dense"};
  s.caps.supported_kv_cache_modes = {"dense_bf16", "global_q4_local_bf16", "local_q4_global_bf16", "global_q4_local_q4"};
  s.caps.supported_quant_layouts = {"q4_k", "fractional_q4", "nvfp4", "bf16", "ingpack1"};
  s.caps.media_token_ids = {s.cfg.image_token_id, s.cfg.video_token_id};
  s.caps.vocab_size = s.cfg.vocab_size;
  s.caps.max_position_embeddings = s.cfg.max_position_embeddings;

  s.state_id.family = ingine::model::ModelFamily::MuseGlimmer;
  s.state_id.backend_name = "muse_glimmer-cuda";
  s.state_id.checkpoint.format =
      (s.preflight.format == WeightFormat::Gguf) ? ingine::model::CheckpointFormat::Gguf : ingine::model::CheckpointFormat::Safetensors;
  s.state_id.checkpoint.model_id = s.cfg.model_name;
  s.state_id.state_layout_id = "muse_glimmer_3to1_hybrid_v1";
  s.state_id.act_dtype = ingine::model::ActivationDtype::Fp32;
  s.state_id.weight_precision = to_string(s.preflight.format);
  s.state_id.kv_format = std::string(local_kv_quant_name(opts.kv_policy)) + "_" + global_kv_quant_name(opts.kv_policy);
  s.state_id.kv_cache_mode = to_string(opts.kv_policy);
  s.state_id.gear = "dense";
  s.state_id.max_ctx = opts.max_ctx;
  s.state_id.prefill_chunk = opts.prefill_chunk;
  s.state_id.spec_enabled = s.has_dflash2;
  s.state_id.media_enabled = s.has_mmproj;
  s.state_id.family_state_fingerprint = s.cfg.canonical_fingerprint();

  s.profile.family = ingine::model::ModelFamily::MuseGlimmer;
  s.profile.model_id = s.cfg.model_name;
}

MuseGlimmerGpuEngine::~MuseGlimmerGpuEngine() = default;

const ingine::model::BackendCapabilities& MuseGlimmerGpuEngine::capabilities() const { return impl_->caps; }
const ingine::model::WorkerProfile& MuseGlimmerGpuEngine::worker_profile() const { return impl_->profile; }
const ingine::model::BackendStateIdentity& MuseGlimmerGpuEngine::state_identity() const { return impl_->state_id; }
void MuseGlimmerGpuEngine::reset_session() {
  std::lock_guard<std::mutex> lk(impl_->mu);
  impl_->seq_len = 0;
  impl_->df_injected_len = 0;
  impl_->cached_tokens.clear();
}

std::string MuseGlimmerGpuEngine::model_id() const { return impl_->cfg.model_name; }
int MuseGlimmerGpuEngine::max_model_len() const { return impl_->opts.max_ctx; }
bool MuseGlimmerGpuEngine::supports_images() const { return impl_->has_mmproj; }
std::string MuseGlimmerGpuEngine::device_arch() const { return impl_->stats.device_arch; }
const MuseGlimmerConfig& MuseGlimmerGpuEngine::config() const noexcept { return impl_->cfg; }
const MuseGlimmerGpuLoadStats& MuseGlimmerGpuEngine::load_stats() const noexcept { return impl_->stats; }

void MuseGlimmerGpuEngine::set_adapter_hooks(std::optional<MuseGlimmerAdapterHooks> hooks) {
  std::lock_guard<std::mutex> lk(impl_->mu);
  cuda_check(cudaSetDevice(impl_->device_id), "cudaSetDevice");
  impl_->adapter_hooks = std::move(hooks);
  impl_->upload_loras(impl_->adapter_hooks ? &*impl_->adapter_hooks : nullptr);
}

VisionEncodeOutput MuseGlimmerGpuEngine::encode_image(std::span<const std::uint8_t> rgb, int width, int height) {
  std::lock_guard<std::mutex> lk(impl_->mu);
  if (!impl_->has_mmproj || !impl_->vision_host) {
    throw std::runtime_error("muse_glimmer_gpu: mmproj vision adapter is not loaded");
  }
  const auto t0 = std::chrono::steady_clock::now();
  VisionEncodeOutput out = muse_glimmer_vision_encode_cpu(*impl_->vision_host, rgb, width, height);
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (sec > 0.0 && out.num_visual_tokens > 0) {
    impl_->last_vision_tok_s = std::round((double(out.num_visual_tokens) / sec) * 100.0) / 100.0;
  }
  return out;
}

std::vector<float> MuseGlimmerGpuEngine::forward_logits_gpu(std::span<const std::int32_t> tokens, bool reset_kv,
                                                            bool all_logits) {
  std::lock_guard<std::mutex> lk(impl_->mu);
  auto& s = *impl_;
  cuda_check(cudaSetDevice(s.device_id), "cudaSetDevice");
  if (reset_kv) {
    s.seq_len = 0;
    s.df_injected_len = 0;
    s.cached_tokens.clear();
  }
  const int n = static_cast<int>(tokens.size());
  std::vector<float> out_logits;
  if (all_logits) out_logits.reserve(static_cast<std::size_t>(n) * s.cfg.vocab_size);

  for (int off = 0; off < n; off += s.opts.prefill_chunk) {
    const int chunk = std::min(s.opts.prefill_chunk, n - off);
    const bool is_last = (off + chunk == n);
    s.run_backbone_chunk(tokens.subspan(static_cast<std::size_t>(off), static_cast<std::size_t>(chunk)), nullptr,
                         all_logits);
    if (all_logits || is_last) {
      const int m_out = all_logits ? chunk : 1;
      const std::size_t prev = out_logits.size();
      out_logits.resize(prev + static_cast<std::size_t>(m_out) * s.cfg.vocab_size);
      cuda_check(cudaMemcpyAsync(out_logits.data() + prev, s.d_logits,
                                 static_cast<std::size_t>(m_out) * s.cfg.vocab_size * sizeof(float),
                                 cudaMemcpyDeviceToHost, s.stream),
                 "d2h forward_logits");
      cuda_check(cudaStreamSynchronize(s.stream), "sync forward_logits");
    }
  }
  s.cached_tokens.insert(s.cached_tokens.end(), tokens.begin(), tokens.end());
  return out_logits;
}

ingine::model::GenerateStats MuseGlimmerGpuEngine::generate(
    std::span<const std::int32_t> prompt, int max_new_tokens, const ingine::model::Sampling& sampling,
    std::span<const std::int32_t> stop_ids, const std::function<bool(std::span<const std::int32_t>)>& on_tokens) {
  ingine::model::Prompt p;
  p.ids = prompt;
  return generate(p, max_new_tokens, sampling, stop_ids, on_tokens);
}

ingine::model::GenerateStats MuseGlimmerGpuEngine::generate(
    const ingine::model::Prompt& prompt, int max_new_tokens, const ingine::model::Sampling& sampling,
    std::span<const std::int32_t> stop_ids, const std::function<bool(std::span<const std::int32_t>)>& on_tokens) {
  std::lock_guard<std::mutex> lk(impl_->mu);
  auto& s = *impl_;
  cuda_check(cudaSetDevice(s.device_id), "cudaSetDevice");

  ingine::model::GenerateStats st;
  const int n_prompt = static_cast<int>(prompt.ids.size());
  if (n_prompt <= 0) throw std::invalid_argument("muse_glimmer_gpu: empty prompt");
  if (n_prompt + max_new_tokens > s.opts.max_ctx) {
    max_new_tokens = s.opts.max_ctx - n_prompt;
    if (max_new_tokens <= 0) throw std::invalid_argument("muse_glimmer_gpu: prompt exceeds max_ctx");
  }
  st.prompt_tokens = n_prompt;

  // Prefix cache check (only when text-only and enabled)
  int reused = 0;
  if (s.opts.prefix_cache && !prompt.bypass_prefix_cache && prompt.images.empty() && !s.cached_tokens.empty()) {
    const int limit = std::min(n_prompt - 1, static_cast<int>(s.cached_tokens.size()));
    while (reused < limit && s.cached_tokens[static_cast<std::size_t>(reused)] == prompt.ids[static_cast<std::size_t>(reused)]) {
      ++reused;
    }
  }
  if (reused > 0) {
    s.seq_len = reused;
    s.df_injected_len = std::min(s.df_injected_len, reused);
    s.cached_tokens.resize(static_cast<std::size_t>(reused));
    st.reused_tokens = reused;
    st.reuse = ingine::model::Reuse::Extend;
  } else {
    s.seq_len = 0;
    s.df_injected_len = 0;
    s.cached_tokens.clear();
  }

  const auto tp0 = std::chrono::steady_clock::now();
  // Optional vision encoding & embedding splice when PromptImages are attached
  std::vector<float> full_embeds;
  if (!prompt.images.empty()) {
    if (!s.has_mmproj || !s.vision_host) {
      throw std::invalid_argument("muse_glimmer_gpu: prompt contains images but mmproj is not loaded");
    }
    const int H = s.cfg.hidden_size;
    full_embeds.assign(static_cast<std::size_t>(n_prompt) * H, 0.0f);
    // Gather text embeddings on GPU first, then splice visual tokens on host
    for (int off = 0; off < n_prompt; off += s.opts.prefill_chunk) {
      const int ch = std::min(s.opts.prefill_chunk, n_prompt - off);
      std::vector<std::int32_t> safe_ids(static_cast<std::size_t>(ch), s.cfg.pad_token_id);
      for (int i = 0; i < ch; ++i) {
        const std::int32_t id = prompt.ids[static_cast<std::size_t>(off + i)];
        safe_ids[static_cast<std::size_t>(i)] = (id >= 0 && id < s.cfg.vocab_size) ? id : s.cfg.pad_token_id;
      }
      cuda_check(cudaMemcpyAsync(s.d_tokens, safe_ids.data(), static_cast<std::size_t>(ch) * sizeof(std::int32_t),
                                 cudaMemcpyHostToDevice, s.stream),
                 "copy text ids for vision splice");
      launch_muse_embed_rmsnorm(s.d_token_embd, s.d_tokens, s.d_x, ch, /*eps=0 raw emb*/ 0.0f, s.stream);
      cuda_check(cudaMemcpyAsync(full_embeds.data() + static_cast<std::size_t>(off) * H, s.d_x,
                                 static_cast<std::size_t>(ch) * H * sizeof(float), cudaMemcpyDeviceToHost, s.stream),
                 "d2h text emb");
      cuda_check(cudaStreamSynchronize(s.stream), "sync text emb");
    }
    const auto tv0 = std::chrono::steady_clock::now();
    for (const auto& img : prompt.images) {
      VisionEncodeOutput vo = muse_glimmer_vision_encode_cpu(*s.vision_host, *img.rgb, img.width, img.height);
      const int copy_n = std::min(vo.num_visual_tokens, std::max(0, n_prompt - img.pos));
      std::memcpy(full_embeds.data() + static_cast<std::size_t>(img.pos) * H, vo.embeddings.data(),
                  static_cast<std::size_t>(copy_n) * H * sizeof(float));
      st.image_tokens += copy_n;
      ++st.images_encoded;
    }
    st.vision_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - tv0).count();
    if (st.vision_seconds > 0.0 && st.image_tokens > 0) {
      s.last_vision_tok_s = std::round((double(st.image_tokens) / st.vision_seconds) * 100.0) / 100.0;
    }
  }

  for (int off = reused; off < n_prompt; off += s.opts.prefill_chunk) {
    const int ch = std::min(s.opts.prefill_chunk, n_prompt - off);
    const float* ov = full_embeds.empty() ? nullptr : (full_embeds.data() + static_cast<std::size_t>(off) * s.cfg.hidden_size);
    s.run_backbone_chunk(prompt.ids.subspan(static_cast<std::size_t>(off), static_cast<std::size_t>(ch)), ov, false);
  }
  s.cached_tokens.insert(s.cached_tokens.end(), prompt.ids.begin() + reused, prompt.ids.end());

  std::vector<float> h_logits(static_cast<std::size_t>(s.cfg.vocab_size));
  cuda_check(cudaMemcpyAsync(h_logits.data(), s.d_logits, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, s.stream),
             "d2h first logits");
  cuda_check(cudaStreamSynchronize(s.stream), "sync prefill");
  st.prefill_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();

  if (sampling.capture_first_logits) st.first_step_logits = h_logits;

  auto is_stop = [&](std::int32_t tok) {
    return std::find(stop_ids.begin(), stop_ids.end(), tok) != stop_ids.end();
  };

  std::mt19937_64 rng(sampling.seed.value_or(0x4D5553453135ULL));
  std::int32_t next_tok = !sampling.forced.empty() ? sampling.forced[0] : sample_logits_host(h_logits, sampling, rng);

  const auto td0 = std::chrono::steady_clock::now();
  int emitted = 1;
  st.generated_tokens = 1;
  bool keep_going = on_tokens(std::span<const std::int32_t>(&next_tok, 1));
  if (is_stop(next_tok)) keep_going = false;

  const bool greedy = (sampling.temperature <= 0.0f && sampling.banned_tokens.empty() && sampling.forced.empty());

  while (keep_going && emitted < max_new_tokens && s.seq_len < s.opts.max_ctx) {
    // DFlash-2 lossless greedy speculative decode when enabled, greedy, and NOT auto-bypassed (<15% guard)
    const bool use_dflash = s.has_dflash2 && greedy && !s.bypass_ctrl.should_bypass() &&
                            (max_new_tokens - emitted) >= 2 && (s.opts.max_ctx - s.seq_len) >= 4;
    if (use_dflash) {
      const int B = std::min({s.df_cfg.block_size, s.opts.dflash2_block_size, max_new_tokens - emitted + 1,
                              s.opts.max_ctx - s.seq_len});
      if (B >= 2) {
        const int anchor_pos = s.seq_len;
        const std::vector<std::int32_t> draft = s.draft_dflash2_full(next_tok, anchor_pos, B);
        std::vector<std::int32_t> verify_ids(static_cast<std::size_t>(B));
        verify_ids[0] = next_tok;
        for (int i = 0; i < B - 1; ++i) verify_ids[static_cast<std::size_t>(i + 1)] = draft[static_cast<std::size_t>(i)];

        // Single parallel verify forward pass over [anchor, draft_0 .. draft_{B-2}]
        s.run_backbone_chunk(verify_ids, nullptr, /*need_all_logits=*/true);
        launch_muse_argmax(s.d_logits, s.d_argmax, B, s.cfg.vocab_size, s.stream);
        std::vector<std::int32_t> target_preds(static_cast<std::size_t>(B));
        cuda_check(cudaMemcpyAsync(target_preds.data(), s.d_argmax, static_cast<std::size_t>(B) * sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, s.stream),
                   "d2h verify argmax");
        cuda_check(cudaStreamSynchronize(s.stream), "sync verify argmax");

        int accepted = 0;
        std::vector<std::int32_t> emit_batch;
        emit_batch.reserve(static_cast<std::size_t>(B));
        for (int i = 0; i < B - 1; ++i) {
          if (target_preds[static_cast<std::size_t>(i)] == draft[static_cast<std::size_t>(i)]) {
            emit_batch.push_back(draft[static_cast<std::size_t>(i)]);
            ++accepted;
          } else {
            emit_batch.push_back(target_preds[static_cast<std::size_t>(i)]);
            break;
          }
        }
        if (accepted == B - 1) {
          // Bonus token from position B-1!
          emit_batch.push_back(target_preds[static_cast<std::size_t>(B - 1)]);
        }

        // Exact KV rollback to anchor_pos + 1 + accepted (so rejected draft tokens NEVER pollute KV/DFlash cache!)
        s.seq_len = anchor_pos + 1 + accepted;
        s.df_injected_len = std::min(s.df_injected_len, s.seq_len);
        for (int i = 0; i <= accepted; ++i) s.cached_tokens.push_back(verify_ids[static_cast<std::size_t>(i)]);

        s.bypass_ctrl.record_round(B - 1, accepted);
        ++st.spec_rounds;
        st.spec_accepted += accepted;

        // Trim emit_batch to stop_ids / max_new_tokens
        std::vector<std::int32_t> final_emit;
        for (std::int32_t tok : emit_batch) {
          if (emitted >= max_new_tokens) break;
          final_emit.push_back(tok);
          ++emitted;
          if (is_stop(tok)) {
            keep_going = false;
            break;
          }
        }
        st.generated_tokens = emitted;
        if (!final_emit.empty()) {
          if (!on_tokens(final_emit)) keep_going = false;
          next_tok = final_emit.back();
        }
        continue;
      }
    }

    // Standard 1-token decode step (exact 0-ULP parity path)
    s.run_backbone_chunk(std::span<const std::int32_t>(&next_tok, 1), nullptr, false);
    s.cached_tokens.push_back(next_tok);
    if (!sampling.forced.empty() && static_cast<std::size_t>(emitted) < sampling.forced.size()) {
      next_tok = sampling.forced[static_cast<std::size_t>(emitted)];
    } else if (greedy) {
      launch_muse_argmax(s.d_logits, s.d_argmax, 1, s.cfg.vocab_size, s.stream);
      cuda_check(cudaMemcpyAsync(&next_tok, s.d_argmax, sizeof(std::int32_t), cudaMemcpyDeviceToHost, s.stream),
                 "d2h argmax");
      cuda_check(cudaStreamSynchronize(s.stream), "sync argmax");
    } else {
      cuda_check(cudaMemcpyAsync(h_logits.data(), s.d_logits, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost,
                                 s.stream),
                 "d2h logits");
      cuda_check(cudaStreamSynchronize(s.stream), "sync logits");
      next_tok = sample_logits_host(h_logits, sampling, rng);
    }
    ++emitted;
    st.generated_tokens = emitted;
    if (!on_tokens(std::span<const std::int32_t>(&next_tok, 1))) keep_going = false;
    if (is_stop(next_tok)) keep_going = false;
  }

  st.decode_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
  if (st.spec_rounds > 0 && st.decode_seconds > 0.0 && st.generated_tokens > 1) {
    s.last_drafter_tok_s = std::round((double(st.generated_tokens - 1) / st.decode_seconds) * 100.0) / 100.0;
  }
  return st;
}

MuseGlimmerTelemetry MuseGlimmerGpuEngine::telemetry() const {
  std::lock_guard<std::mutex> lk(impl_->mu);
  const auto& s = *impl_;
  MuseGlimmerTelemetry t;
  t.kv_policy = s.opts.kv_policy;
  t.layers_total = s.cfg.num_hidden_layers;
  t.global_layers = s.cfg.num_global_layers;
  t.sliding_window = s.cfg.sliding_window;
  t.kv_mem_saved_pct = compute_hybrid_kv_saved_pct(t.kv_policy, t.layers_total, t.global_layers, t.sliding_window,
                                                   s.opts.max_ctx);

  t.drafter_enabled = s.has_dflash2;
  t.drafter_active = s.has_dflash2 && !s.bypass_ctrl.should_bypass();
  t.drafter_block_size = s.has_dflash2 ? s.df_cfg.block_size : s.opts.dflash2_block_size;
  t.drafter_acceptance_pct = s.bypass_ctrl.acceptance_pct();
  t.drafter_auto_bypass_threshold_pct = s.bypass_ctrl.threshold_pct();
  t.drafter_bypass_reason = s.bypass_ctrl.bypass_reason();
  t.drafter_tok_per_s = s.last_drafter_tok_s;

  t.vision_loaded = s.has_mmproj;
  if (s.has_mmproj && s.vision_host) {
    t.vision_vram_mib = std::round(s.vision_host->weight_mib * 100.0) / 100.0;
    t.vision_mm2_erank = s.vision_host->mm2_erank;
    t.vision_image_prefill_tok_s = s.last_vision_tok_s;
  }

  t.format = s.preflight.format;
  t.gguf_version = s.preflight.gguf_version;
  t.quant_mix = s.preflight.quant_mix;
  t.regime = s.preflight.regime;
  t.median_eff_kurtosis = s.preflight.median_eff_kurtosis;
  t.p999_over_med = s.preflight.p999_over_med;
  const std::uint64_t total_vram = s.stats.backbone_vram_bytes + s.stats.drafter_vram_bytes +
                                   s.stats.kv_vram_bytes + s.stats.scratch_vram_bytes;
  t.vram_est_mib = std::round((double(total_vram) / (1024.0 * 1024.0)) * 100.0) / 100.0;
  t.warnings = s.preflight.warnings;

  t.reasoning_budget_tokens = (s.opts.reasoning_budget_tokens > 0)
                                  ? std::optional<int>(s.opts.reasoning_budget_tokens)
                                  : std::nullopt;
  t.tokens_burned = s.last_reasoning_tokens_burned;
  t.empty_content_triggered = s.last_empty_content_triggered;
  if (s.adapter_hooks) t.microkernel_routed = s.adapter_hooks->microkernel_routed;
  return t;
}

std::string MuseGlimmerGpuEngine::telemetry_json() const {
  return telemetry().to_json().dump();
}

void register_muse_glimmer_cuda_backend() {
  static std::once_flag once;
  std::call_once(once, [] {
    ingine::model::BackendRegistry::instance().register_backend(ingine::model::BackendRegistration{
        ingine::model::ModelFamily::MuseGlimmer, "muse_glimmer-cuda",
        [](const ingine::model::RuntimeOptions& opts) -> std::unique_ptr<ingine::model::ModelBackend> {
          MuseGlimmerGpuLoadOptions lo;
          lo.model_path = opts.model_dir;
          lo.dflash2_path = opts.dflash2_dir;
          lo.mmproj_path = opts.mmproj_path;
          lo.max_ctx = opts.max_ctx > 0 ? opts.max_ctx : 8192;
          lo.prefill_chunk = opts.prefill_chunk > 0 ? std::min(opts.prefill_chunk, 256) : 64;
          lo.device_id = opts.device_ids.empty() ? 0 : opts.device_ids[0];
          if (!opts.kv_hybrid_policy.empty()) lo.kv_policy = parse_hybrid_kv_policy(opts.kv_hybrid_policy);
          lo.reasoning_budget_tokens = opts.reasoning_budget_tokens;
          lo.prefix_cache = opts.prefix_cache;
          if (const char* env_act = std::getenv("INGINE_MUSE_GLIMMER_INT8_ACT"); env_act && env_act[0] == '1') {
            lo.use_dynamic_int8_act = true;
          }
          return std::make_unique<MuseGlimmerGpuEngine>(lo);
        }});
  });
}

}  // namespace ingine::backends::muse_glimmer
