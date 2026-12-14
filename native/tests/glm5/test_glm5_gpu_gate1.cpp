#include "common/home_path.h"
#include "glm5/glm5_config.h"
#include "glm5/glm5_cuda_ops.h"
#include "glm5/glm5_cuda_runner.h"
#include "glm5/glm5_gate1_metrics.h"
#include "glm5/glm5_gguf.h"
#include "glm5/glm5_ref_cpu.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ingine::glm5;

namespace {

volatile std::sig_atomic_t g_stop_signal = 0;

void handle_stop_signal(int sig) { g_stop_signal = sig; }

void install_signal_handlers() {
  struct sigaction sa {};
  sa.sa_handler = handle_stop_signal;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;
  ::sigaction(SIGTERM, &sa, nullptr);
  ::sigaction(SIGINT, &sa, nullptr);
}

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const std::string& msg) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::cerr << "FAIL: " << msg << "\n";
  }
}

#define CUDA_OK(expr)                                                               \
  do {                                                                              \
    cudaError_t err_ = (expr);                                                      \
    if (err_ != cudaSuccess) {                                                      \
      throw std::runtime_error(std::string(#expr) + " failed: " + cudaGetErrorString(err_)); \
    }                                                                               \
  } while (0)

template <typename T>
struct DevVec {
  T* ptr = nullptr;
  std::size_t n = 0;
  DevVec() = default;
  explicit DevVec(std::size_t count) : n(count) {
    if (n > 0) CUDA_OK(cudaMalloc(&ptr, n * sizeof(T)));
  }
  explicit DevVec(const std::vector<T>& host) : DevVec(host.size()) {
    if (n > 0) CUDA_OK(cudaMemcpy(ptr, host.data(), n * sizeof(T), cudaMemcpyHostToDevice));
  }
  DevVec(const DevVec&) = delete;
  DevVec& operator=(const DevVec&) = delete;
  ~DevVec() {
    if (ptr) cudaFree(ptr);
  }
  std::vector<T> download() const {
    std::vector<T> out(n);
    if (n > 0) CUDA_OK(cudaMemcpy(out.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
    return out;
  }
};

struct TempDirGuard {
  std::filesystem::path dir;
  explicit TempDirGuard(std::string_view suffix)
      : dir(std::filesystem::temp_directory_path() /
            ("ingine_" + std::string(suffix) + "_" + std::to_string(static_cast<long>(::getpid())))) {
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
  }
  ~TempDirGuard() { std::filesystem::remove_all(dir); }
};

nlohmann::ordered_json json_f64_or_null(double v) {
  return std::isfinite(v) ? nlohmann::ordered_json(v) : nlohmann::ordered_json(nullptr);
}

std::vector<std::pair<std::string, std::size_t>> synth_8tok_seam_specs(const Glm5Config& cfg) {
  constexpr int T = 8;
  const std::size_t t = static_cast<std::size_t>(T);
  const std::size_t H = static_cast<std::size_t>(cfg.n_embd);
  const std::size_t hc = static_cast<std::size_t>(cfg.hc_mult);
  const std::size_t n_pools = static_cast<std::size_t>(T / cfg.idx_kpool);
  return {
      {"hc_init", t * hc * H},
      {"hc_pre_attn-0", t * hc},
      {"hc_comb_attn-0", t * hc * hc},
      {"kda_g1-0", t * static_cast<std::size_t>(cfg.kda_inner_dim())},
      {"kda_scan_out-0", t * static_cast<std::size_t>(cfg.kda_inner_dim())},
      {"kda_out-0", t * H},
      {"ffn_out-0", t * H},
      {"q_absorbed-3", t * static_cast<std::size_t>(cfg.n_head) * static_cast<std::size_t>(cfg.kv_lora_rank)},
      {"indexer_pool_k-3", n_pools * static_cast<std::size_t>(cfg.idx_key_dim)},
      {"indexer_score-3", t * n_pools},
      {"kqv_out-3", t * static_cast<std::size_t>(cfg.n_head) * static_cast<std::size_t>(cfg.v_head_dim)},
      {"attn_out-3", t * H},
      {"ffn_moe_weights-3", t * static_cast<std::size_t>(cfg.n_expert_used)},
      {"ffn_out-3", t * H},
      {"l_out-5", t * hc * H},
      {"result_norm", t * H},
      {"result_output", t * static_cast<std::size_t>(cfg.vocab_size)},
  };
}

nlohmann::ordered_json negative_control_json(const Glm5NegativeControlResult& r) {
  return nlohmann::ordered_json{
      {"passed", r.passed},
      {"non_empty", r.non_empty},
      {"same_size", r.same_size},
      {"baseline_finite", r.baseline_finite},
      {"perturbed_finite", r.perturbed_finite},
      {"shift_finite", r.shift_finite},
      {"baseline_size", r.baseline_size},
      {"perturbed_size", r.perturbed_size},
      {"max_abs_shift", json_f64_or_null(r.max_abs_shift)},
      {"min_shift", r.min_shift},
      {"reason", r.reason},
  };
}

struct DetRng {
  std::uint64_t state;
  explicit DetRng(std::uint64_t seed) : state(seed) {}
  std::uint64_t next_u64() {
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  float uniform(float lo, float hi) {
    const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    return static_cast<float>(lo + (hi - lo) * u);
  }
  std::vector<float> vec(std::size_t n, float lo = -0.5f, float hi = 0.5f) {
    std::vector<float> v(n);
    for (float& x : v) x = uniform(lo, hi);
    return v;
  }
};

double sigmoid_d(double x) { return 1.0 / (1.0 + std::exp(-x)); }
float silu_d_cast(double x) { return static_cast<float>(x * sigmoid_d(x)); }

nlohmann::ordered_json residency_json(const ingine::model::ResidencyReport& r) {
  constexpr double kGB = 1e9;
  constexpr double kGiB = 1073741824.0;
  return nlohmann::ordered_json{
      {"device_bytes", r.device_bytes},
      {"device_gb", static_cast<double>(r.device_bytes) / kGB},
      {"device_gib", static_cast<double>(r.device_bytes) / kGiB},
      {"weights_device_bytes", r.weights_device_bytes},
      {"state_device_bytes", r.state_device_bytes},
      {"scratch_device_bytes", r.cache_device_bytes},
      {"process_rss_bytes", r.process_rss_bytes},
      {"process_rss_gib", static_cast<double>(r.process_rss_bytes) / kGiB},
  };
}

nlohmann::ordered_json parity_json(const Glm5LogitParityMetrics& m) {
  nlohmann::ordered_json mm = nlohmann::ordered_json::array();
  for (const auto& item : m.mismatches) {
    mm.push_back(nlohmann::ordered_json{
        {"pos", item.pos},
        {"got_argmax", item.got_argmax},
        {"want_argmax", item.want_argmax},
        {"want_top1_margin", item.want_top1_margin},
        {"got_margin", item.got_margin},
        {"kl", item.kl},
    });
  }
  return nlohmann::ordered_json{
      {"n_tokens", m.n_tokens},
      {"vocab_size", m.vocab_size},
      {"non_finite_count", m.non_finite_count},
      {"max_abs_diff", m.max_abs_diff},
      {"median_col_max_abs", m.median_col_max_abs},
      {"p99_col_max_abs", m.p99_col_max_abs},
      {"kl_p50", m.kl_p50},
      {"kl_p99", m.kl_p99},
      {"kl_max", m.kl_max},
      {"top1_matches", m.top1_matches},
      {"top1_agreement", m.top1_agreement},
      {"min_cosine", m.min_cosine},
      {"mean_cosine", m.mean_cosine},
      {"mismatches", mm},
  };
}

// Corrupts 4096 bytes near the middle of shard 0's payload (preserving GGUF headers/magic).
void corrupt_4kb_midfile(const std::filesystem::path& path, const Glm5GgufSet& orig_set) {
  const auto& sh0 = orig_set.shards().at(0);
  const std::uint64_t payload_bytes = sh0.file_size() - sh0.data_start();
  if (payload_bytes == 0) throw std::runtime_error("corrupt_4kb_midfile: empty GGUF payload");
  const std::uint64_t corrupt_bytes = std::min<std::uint64_t>(4096, std::max<std::uint64_t>(1, payload_bytes / 2));
  const std::uint64_t corrupt_off = sh0.data_start() + (payload_bytes / 2);
  std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
  if (!f) throw std::runtime_error("corrupt_4kb_midfile: cannot open " + path.string());
  f.seekp(static_cast<std::streamoff>(corrupt_off), std::ios::beg);
  std::vector<char> ones(static_cast<std::size_t>(corrupt_bytes), 0x3f);
  f.write(ones.data(), static_cast<std::streamsize>(ones.size()));
  f.flush();
  if (!f) throw std::runtime_error("corrupt_4kb_midfile: write/flush failed on " + path.string());
}

nlohmann::ordered_json run_suite1_units(Glm5SuiteRunState* state = nullptr) {
  const int failures_before = g_failures;
  nlohmann::ordered_json rep;
  constexpr double kUnitTol = 1e-4;

  // 1a. RMSNorm & LayerNorm
  {
    DetRng rng(101);
    const int n_rows = 16;
    const int dim = 256;
    const float eps = 1e-5f;
    const auto x = rng.vec(n_rows * dim);
    const auto w = rng.vec(dim, 0.8f, 1.2f);
    const auto b = rng.vec(dim, -0.2f, 0.2f);

    std::vector<float> ref_rms(n_rows * dim), ref_ln(n_rows * dim);
    for (int r = 0; r < n_rows; ++r) {
      double ss = 0.0, sum = 0.0;
      for (int i = 0; i < dim; ++i) {
        const double v = x[r * dim + i];
        ss += v * v;
        sum += v;
      }
      const double inv_rms = 1.0 / std::sqrt(ss / dim + eps);
      const double mu = sum / dim;
      double var = 0.0;
      for (int i = 0; i < dim; ++i) {
        const double d = static_cast<double>(x[r * dim + i]) - mu;
        var += d * d;
      }
      const double inv_ln = 1.0 / std::sqrt(var / dim + eps);
      for (int i = 0; i < dim; ++i) {
        ref_rms[r * dim + i] = static_cast<float>(static_cast<double>(x[r * dim + i]) * inv_rms) * w[i];
        ref_ln[r * dim + i] = static_cast<float>((static_cast<double>(x[r * dim + i]) - mu) * inv_ln) * w[i] + b[i];
      }
    }

    DevVec<float> dx(x), dw(w), db(b), dy_rms(n_rows * dim), dy_ln(n_rows * dim);
    glm5_cuda_rmsnorm(dx.ptr, dw.ptr, dy_rms.ptr, dim, n_rows, eps, nullptr);
    glm5_cuda_layernorm(dx.ptr, dw.ptr, db.ptr, dy_ln.ptr, dim, n_rows, eps, nullptr);
    CUDA_OK(cudaDeviceSynchronize());

    const double d_rms = compute_max_abs_diff(dy_rms.download(), ref_rms);
    const double d_ln = compute_max_abs_diff(dy_ln.download(), ref_ln);
    check(d_rms < kUnitTol, "unit rmsnorm max |diff| < 1e-4");
    check(d_ln < kUnitTol, "unit layernorm max |diff| < 1e-4");
    rep["rmsnorm_max_abs"] = d_rms;
    rep["layernorm_max_abs"] = d_ln;
  }

  // 1b. mHC Sinkhorn (iters=3, 5, 20) + mix + post + head_mean
  {
    DetRng rng(202);
    const int T = 8, hc = 4, H = 128, hc_mix = (2 + hc) * hc;
    const float hc_eps = 1e-6f;
    const auto R = rng.vec(T * hc * H);
    const auto block_out = rng.vec(T * H);
    const auto mixes = rng.vec(T * hc_mix);
    const auto scale = rng.vec(3, 0.8f, 1.2f);
    const auto base = rng.vec(hc_mix, -0.1f, 0.1f);

    double worst_hc = 0.0;
    for (int iters : {3, 5, 20}) {
      std::vector<float> ref_pre(T * hc), ref_post(T * hc), ref_comb(T * hc * hc);
      std::vector<float> ref_mixed(T * H, 0.0f), ref_Rout(T * hc * H, 0.0f), ref_head(T * H, 0.0f);
      for (int t = 0; t < T; ++t) {
        const float* mt = mixes.data() + t * hc_mix;
        for (int s = 0; s < hc; ++s) {
          ref_pre[t * hc + s] = static_cast<float>(sigmoid_d(mt[s] * scale[0] + base[s])) + hc_eps;
          for (int e = 0; e < H; ++e) ref_mixed[t * H + e] += R[(t * hc + s) * H + e] * ref_pre[t * hc + s];
        }
        for (int d = 0; d < hc; ++d) {
          ref_post[t * hc + d] = 2.0f * static_cast<float>(sigmoid_d(mt[hc + d] * scale[1] + base[hc + d]));
        }
        std::vector<float> c(hc * hc);
        for (int i = 0; i < hc * hc; ++i) c[i] = mt[2 * hc + i] * scale[2] + base[2 * hc + i];
        for (int s = 0; s < hc; ++s) {
          double mx = c[0 + hc * s];
          for (int d = 1; d < hc; ++d) mx = std::max(mx, static_cast<double>(c[d + hc * s]));
          double sum = 0.0;
          std::vector<double> ev(hc);
          for (int d = 0; d < hc; ++d) {
            ev[d] = std::exp(static_cast<double>(c[d + hc * s]) - mx);
            sum += ev[d];
          }
          for (int d = 0; d < hc; ++d) c[d + hc * s] = static_cast<float>(ev[d] / sum) + hc_eps;
        }
        auto nd = [&] {
          for (int d = 0; d < hc; ++d) {
            float s0 = 0.0f;
            for (int s = 0; s < hc; ++s) s0 += c[d + hc * s];
            for (int s = 0; s < hc; ++s) c[d + hc * s] /= (s0 + hc_eps);
          }
        };
        auto ns = [&] {
          for (int s = 0; s < hc; ++s) {
            float s0 = 0.0f;
            for (int d = 0; d < hc; ++d) s0 += c[d + hc * s];
            for (int d = 0; d < hc; ++d) c[d + hc * s] /= (s0 + hc_eps);
          }
        };
        nd();
        for (int it = 1; it < iters; ++it) {
          ns();
          nd();
        }
        std::copy(c.begin(), c.end(), ref_comb.begin() + t * hc * hc);
        for (int d = 0; d < hc; ++d) {
          for (int e = 0; e < H; ++e) {
            float acc = block_out[t * H + e] * ref_post[t * hc + d];
            for (int s = 0; s < hc; ++s) acc += c[d + hc * s] * R[(t * hc + s) * H + e];
            ref_Rout[(t * hc + d) * H + e] = acc;
          }
        }
        for (int e = 0; e < H; ++e) {
          float sum = 0.0f;
          for (int s = 0; s < hc; ++s) sum += ref_Rout[(t * hc + s) * H + e];
          ref_head[t * H + e] = sum / static_cast<float>(hc);
        }
      }

      DevVec<float> dR(R), d_bo(block_out), d_mix(mixes), d_sc(scale), d_bs(base);
      DevVec<float> d_pre(T * hc), d_post(T * hc), d_comb(T * hc * hc), d_mixed(T * H), d_Rout(T * hc * H), d_head(T * H);
      glm5_cuda_hc_pre_params(d_mix.ptr, d_sc.ptr, d_bs.ptr, d_pre.ptr, d_post.ptr, d_comb.ptr, T, hc, iters, hc_eps,
                              nullptr);
      glm5_cuda_hc_mix_input(dR.ptr, d_pre.ptr, d_mixed.ptr, T, hc, H, nullptr);
      glm5_cuda_hc_post(d_bo.ptr, dR.ptr, d_post.ptr, d_comb.ptr, d_Rout.ptr, T, hc, H, nullptr);
      glm5_cuda_hc_head_mean(d_Rout.ptr, d_head.ptr, T, hc, H, nullptr);
      CUDA_OK(cudaDeviceSynchronize());

      worst_hc = std::max(worst_hc, compute_max_abs_diff(d_comb.download(), ref_comb));
      worst_hc = std::max(worst_hc, compute_max_abs_diff(d_mixed.download(), ref_mixed));
      worst_hc = std::max(worst_hc, compute_max_abs_diff(d_Rout.download(), ref_Rout));
      worst_hc = std::max(worst_hc, compute_max_abs_diff(d_head.download(), ref_head));
    }
    check(worst_hc < kUnitTol, "unit mHC (iters 3,5,20) max |diff| < 1e-4");
    rep["mhc_max_abs"] = worst_hc;
  }

  // 1c. Stateful conv1d_silu + kda_g1 (dt saturation) + kda_scan_stateful (dk=32 and dk=128)
  {
    DetRng rng(303);
    const int T = 12, d_conv = 4;
    const auto test_kda_dk = [&](int nh, int dk) {
      const int d_inner = nh * dk;
      const auto xp = rng.vec(T * d_inner);
      const auto cw = rng.vec(d_inner * d_conv);
      std::vector<float> ref_conv(T * d_inner);
      for (int t = 0; t < T; ++t) {
        for (int c = 0; c < d_inner; ++c) {
          double acc = 0.0;
          for (int tap = 0; tap < d_conv; ++tap) {
            const int src = t - (d_conv - 1) + tap;
            if (src >= 0) acc += static_cast<double>(cw[c * d_conv + tap]) * static_cast<double>(xp[src * d_inner + c]);
          }
          ref_conv[t * d_inner + c] = silu_d_cast(static_cast<float>(acc));
        }
      }

      DevVec<float> dxp(xp), dcw(cw), d_st((d_conv - 1) * d_inner), d_out_b(T * d_inner);
      CUDA_OK(cudaMemset(d_st.ptr, 0, d_st.n * sizeof(float)));
      glm5_cuda_conv1d_silu_stateful(dxp.ptr, dcw.ptr, d_st.ptr, d_out_b.ptr, T, d_inner, d_conv, nullptr);
      CUDA_OK(cudaDeviceSynchronize());
      const auto conv_batched = d_out_b.download();

      CUDA_OK(cudaMemset(d_st.ptr, 0, d_st.n * sizeof(float)));
      std::vector<float> conv_stream;
      conv_stream.reserve(T * d_inner);
      for (int t = 0; t < T; ++t) {
        DevVec<float> dx_one(std::vector<float>(xp.begin() + t * d_inner, xp.begin() + (t + 1) * d_inner));
        DevVec<float> do_one(d_inner);
        glm5_cuda_conv1d_silu_stateful(dx_one.ptr, dcw.ptr, d_st.ptr, do_one.ptr, 1, d_inner, d_conv, nullptr);
        CUDA_OK(cudaDeviceSynchronize());
        const auto got_one = do_one.download();
        conv_stream.insert(conv_stream.end(), got_one.begin(), got_one.end());
      }
      check(compute_max_abs_diff(conv_batched, ref_conv) < kUnitTol, "unit conv1d_silu matches FP64");
      check(bitwise_equal_f32(conv_batched, conv_stream), "unit conv1d_silu batched vs T=1 streaming is bitwise");

      // KDA g1 with +8 spikes hitting -5.0 bound + scan_stateful
      const auto q = rng.vec(T * d_inner);
      const auto k = rng.vec(T * d_inner);
      const auto v = rng.vec(T * d_inner);
      const auto g1_raw = rng.vec(T * d_inner, -1.0f, 1.0f);
      auto dt_bias = rng.vec(d_inner, -0.2f, 0.2f);
      for (int i = 0; i < d_inner; i += 8) dt_bias[i] += 8.0f;
      std::vector<float> ssm_a(nh);
      for (int h = 0; h < nh; ++h) ssm_a[h] = -std::exp(0.5f + 0.05f * static_cast<float>(h % 10));
      const auto beta_raw = rng.vec(T * nh);

      std::vector<float> ref_g1(T * d_inner), ref_beta(T * nh), ref_o(T * d_inner);
      for (int t = 0; t < T; ++t) {
        for (int h = 0; h < nh; ++h) {
          ref_beta[t * nh + h] = static_cast<float>(sigmoid_d(beta_raw[t * nh + h]));
          for (int i = 0; i < dk; ++i) {
            const int col = h * dk + i;
            const double pre = -(static_cast<double>(g1_raw[t * d_inner + col]) + dt_bias[col]) * ssm_a[h];
            ref_g1[t * d_inner + col] = -5.0f * static_cast<float>(sigmoid_d(pre));
          }
        }
      }
      const double scale = 1.0 / std::sqrt(static_cast<double>(dk));
      for (int h = 0; h < nh; ++h) {
        std::vector<double> S(dk * dk, 0.0), delta(dk);
        for (int t = 0; t < T; ++t) {
          const int off = (t * nh + h) * dk;
          for (int i = 0; i < dk; ++i) {
            const double dec = std::exp(static_cast<double>(ref_g1[off + i]));
            for (int j = 0; j < dk; ++j) S[i * dk + j] *= dec;
          }
          for (int j = 0; j < dk; ++j) {
            double dot = 0.0;
            for (int i = 0; i < dk; ++i) dot += S[i * dk + j] * k[off + i];
            delta[j] = (static_cast<double>(v[off + j]) - dot) * ref_beta[t * nh + h];
          }
          for (int i = 0; i < dk; ++i) {
            for (int j = 0; j < dk; ++j) S[i * dk + j] += static_cast<double>(k[off + i]) * delta[j];
          }
          for (int j = 0; j < dk; ++j) {
            double dot = 0.0;
            for (int i = 0; i < dk; ++i) dot += S[i * dk + j] * q[off + i];
            ref_o[off + j] = static_cast<float>(dot * scale);
          }
        }
      }

      DevVec<float> dq(q), dk_v(k), dv(v), dg1_r(g1_raw), ddt(dt_bias), dsa(ssm_a), dg1(T * d_inner), dbeta(beta_raw);
      DevVec<float> dS(nh * dk * dk), do_b(T * d_inner);
      glm5_cuda_kda_g1(dg1_r.ptr, ddt.ptr, dsa.ptr, dg1.ptr, T, nh, dk, -5.0f, nullptr);
      glm5_cuda_sigmoid_inplace(dbeta.ptr, T * nh, nullptr);
      CUDA_OK(cudaMemset(dS.ptr, 0, dS.n * sizeof(float)));
      glm5_cuda_kda_scan_stateful(dq.ptr, dk_v.ptr, dv.ptr, dg1.ptr, dbeta.ptr, dS.ptr, do_b.ptr, T, nh, dk, nullptr);
      CUDA_OK(cudaDeviceSynchronize());
      const auto g1_got = dg1.download();
      const auto o_batched = do_b.download();

      CUDA_OK(cudaMemset(dS.ptr, 0, dS.n * sizeof(float)));
      std::vector<float> o_stream;
      o_stream.reserve(T * d_inner);
      for (int t = 0; t < T; ++t) {
        DevVec<float> dq1(std::vector<float>(q.begin() + t * d_inner, q.begin() + (t + 1) * d_inner));
        DevVec<float> dk1(std::vector<float>(k.begin() + t * d_inner, k.begin() + (t + 1) * d_inner));
        DevVec<float> dv1(std::vector<float>(v.begin() + t * d_inner, v.begin() + (t + 1) * d_inner));
        DevVec<float> dg1_1(std::vector<float>(g1_got.begin() + t * d_inner, g1_got.begin() + (t + 1) * d_inner));
        DevVec<float> db1(std::vector<float>(ref_beta.begin() + t * nh, ref_beta.begin() + (t + 1) * nh));
        DevVec<float> do1(d_inner);
        glm5_cuda_kda_scan_stateful(dq1.ptr, dk1.ptr, dv1.ptr, dg1_1.ptr, db1.ptr, dS.ptr, do1.ptr, 1, nh, dk, nullptr);
        CUDA_OK(cudaDeviceSynchronize());
        const auto got1 = do1.download();
        o_stream.insert(o_stream.end(), got1.begin(), got1.end());
      }
      const double dg = compute_max_abs_diff(g1_got, ref_g1);
      const double dscan = compute_max_abs_diff(o_batched, ref_o);
      check(dg < kUnitTol, "unit kda_g1 max |diff| < 1e-4");
      check(dscan < kUnitTol, "unit kda_scan_stateful max |diff| < 1e-4");
      check(bitwise_equal_f32(o_batched, o_stream), "unit kda_scan_stateful batched vs T=1 streaming is bitwise");
      return dscan;
    };

    rep["kda_scan_dk32_max_abs"] = test_kda_dk(8, 32);
    rep["kda_scan_dk128_max_abs"] = test_kda_dk(4, 128);
  }

  // 1d. DSA pool_keys + score + select (kpool=4, topk=8 => discard, tail ON) + mla_sparse_attn across chunks
  {
    DetRng rng(404);
    const int T = 14, nh = 4, kv_lora = 32, mla_k = 32, mla_v = 32;
    const int idx_h = 4, idx_d = 16, kpool = 4, idx_top_k = 8;
    const int total_pools = T / kpool;  // 3 pools (12 tokens) + 2 tail tokens
    const int max_cells = (idx_top_k / kpool) * kpool + kpool;

    const auto q_abs = rng.vec(T * nh * kv_lora);
    const auto kv_cmpr = rng.vec(T * kv_lora);
    const auto wv_b = rng.vec(nh * mla_v * kv_lora);
    const auto iq = rng.vec(T * idx_h * idx_d);
    const auto ik = rng.vec(T * idx_d);
    const auto ig = rng.vec(T * idx_d);
    const auto ape = rng.vec(kpool * idx_d);
    const auto weights = rng.vec(T * idx_h);

    std::vector<float> ref_pooled(total_pools * idx_d);
    for (int p = 0; p < total_pools; ++p) {
      for (int d = 0; d < idx_d; ++d) {
        double mx = -1e300;
        std::vector<double> l(kpool);
        for (int m = 0; m < kpool; ++m) {
          l[m] = static_cast<double>(ig[(p * kpool + m) * idx_d + d]) + ape[m * idx_d + d];
          mx = std::max(mx, l[m]);
        }
        double se = 0.0;
        for (int m = 0; m < kpool; ++m) {
          l[m] = std::exp(l[m] - mx);
          se += l[m];
        }
        double avg = 0.0;
        for (int m = 0; m < kpool; ++m) avg += static_cast<double>(ik[(p * kpool + m) * idx_d + d]) * (l[m] / se);
        ref_pooled[p * idx_d + d] = static_cast<float>(avg);
      }
    }

    std::vector<float> ref_kqv(T * nh * mla_v, 0.0f);
    const double kq_scale = 1.0 / static_cast<double>(std::sqrt(static_cast<float>(mla_k)));
    for (int t = 0; t < T; ++t) {
      const int n_vis = (t + 1) / kpool;
      std::vector<int> cells;
      if (n_vis > 0) {
        std::vector<std::pair<double, int>> sc(n_vis);
        for (int p = 0; p < n_vis; ++p) {
          double tot = 0.0;
          for (int h = 0; h < idx_h; ++h) {
            double dot = 0.0;
            for (int d = 0; d < idx_d; ++d) {
              dot += static_cast<double>(iq[(t * idx_h + h) * idx_d + d]) * ref_pooled[p * idx_d + d];
            }
            tot += std::max(dot, 0.0) * weights[t * idx_h + h];
          }
          sc[p] = {static_cast<float>(tot), p};
        }
        std::stable_sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        const int take = std::min(n_vis, idx_top_k / kpool);
        for (int i = 0; i < take; ++i) {
          for (int m = 0; m < kpool; ++m) cells.push_back(sc[i].second * kpool + m);
        }
      }
      for (int c = n_vis * kpool; c <= t; ++c) cells.push_back(c);

      for (int h = 0; h < nh; ++h) {
        std::vector<double> al(cells.size());
        double ml = -1e300;
        for (std::size_t j = 0; j < cells.size(); ++j) {
          double dot = 0.0;
          for (int r = 0; r < kv_lora; ++r) {
            dot += static_cast<double>(q_abs[(t * nh + h) * kv_lora + r]) * kv_cmpr[cells[j] * kv_lora + r];
          }
          al[j] = dot * kq_scale;
          ml = std::max(ml, al[j]);
        }
        double se = 0.0;
        for (double& x : al) {
          x = std::exp(x - ml);
          se += x;
        }
        std::vector<double> ctx(kv_lora, 0.0);
        for (std::size_t j = 0; j < cells.size(); ++j) {
          const double pr = al[j] / se;
          for (int r = 0; r < kv_lora; ++r) ctx[r] += pr * kv_cmpr[cells[j] * kv_lora + r];
        }
        for (int v = 0; v < mla_v; ++v) {
          double acc = 0.0;
          for (int r = 0; r < kv_lora; ++r) acc += static_cast<double>(wv_b[(h * mla_v + v) * kv_lora + r]) * ctx[r];
          ref_kqv[(t * nh + h) * mla_v + v] = static_cast<float>(acc);
        }
      }
    }

    auto run_dsa_chunks = [&](std::span<const int> chunks) {
      DevVec<float> dc_kv(T * kv_lora), dik_c(T * idx_d), dig_c(T * idx_d), dpool(total_pools * idx_d);
      DevVec<float> dwv(wv_b), dape(ape);
      CUDA_OK(cudaMemset(dc_kv.ptr, 0, dc_kv.n * sizeof(float)));
      CUDA_OK(cudaMemset(dik_c.ptr, 0, dik_c.n * sizeof(float)));
      CUDA_OK(cudaMemset(dig_c.ptr, 0, dig_c.n * sizeof(float)));
      CUDA_OK(cudaMemset(dpool.ptr, 0, dpool.n * sizeof(float)));

      std::vector<float> out_all;
      int pos0 = 0;
      for (int cT : chunks) {
        const std::vector<float> q_abs_c(q_abs.begin() + pos0 * nh * kv_lora,
                                         q_abs.begin() + (pos0 + cT) * nh * kv_lora);
        const std::vector<float> kv_c(kv_cmpr.begin() + pos0 * kv_lora, kv_cmpr.begin() + (pos0 + cT) * kv_lora);
        const std::vector<float> iq_c(iq.begin() + pos0 * idx_h * idx_d, iq.begin() + (pos0 + cT) * idx_h * idx_d);
        const std::vector<float> ik_c(ik.begin() + pos0 * idx_d, ik.begin() + (pos0 + cT) * idx_d);
        const std::vector<float> ig_c(ig.begin() + pos0 * idx_d, ig.begin() + (pos0 + cT) * idx_d);
        const std::vector<float> w_c(weights.begin() + pos0 * idx_h, weights.begin() + (pos0 + cT) * idx_h);

        DevVec<float> dq_abs(q_abs_c), dkv_c(kv_c), diq_c(iq_c), dik_in(ik_c), dig_in(ig_c), dw_c(w_c);
        const int tp = (pos0 + cT) / kpool;
        DevVec<float> dsc(std::max(1, cT * tp));
        DevVec<std::uint8_t> dused(std::max(1, cT * tp));
        DevVec<std::int32_t> dcc(cT), dci(cT * max_cells);
        DevVec<float> dal(cT * nh * max_cells), dkqv(cT * nh * mla_v);

        glm5_cuda_dsa_append_cache(dkv_c.ptr, dik_in.ptr, dig_in.ptr, dc_kv.ptr, dik_c.ptr, dig_c.ptr, pos0, cT,
                                   kv_lora, idx_d, nullptr);
        const int fp = pos0 / kpool;
        glm5_cuda_dsa_pool_keys(dik_c.ptr, dig_c.ptr, dape.ptr, dpool.ptr, fp, tp - fp, kpool, idx_d, nullptr);
        const float* sc_p = tp > 0 ? dsc.ptr : nullptr;
        std::uint8_t* us_p = tp > 0 ? dused.ptr : nullptr;
        glm5_cuda_dsa_score_pools(diq_c.ptr, dpool.ptr, dw_c.ptr, dsc.ptr, cT, tp, idx_h, idx_d, nullptr);
        glm5_cuda_dsa_select_cells(sc_p, us_p, dcc.ptr, dci.ptr, pos0, cT, tp, kpool, idx_top_k, true, max_cells,
                                   nullptr);
        glm5_cuda_mla_sparse_attn(dq_abs.ptr, dc_kv.ptr, dwv.ptr, dcc.ptr, dci.ptr, dal.ptr, dkqv.ptr, cT, nh,
                                  kv_lora, mla_k, mla_v, max_cells, nullptr);
        CUDA_OK(cudaDeviceSynchronize());
        const auto got_c = dkqv.download();
        out_all.insert(out_all.end(), got_c.begin(), got_c.end());
        pos0 += cT;
      }
      return out_all;
    };

    const auto dsa_batched = run_dsa_chunks(std::vector<int>{14});
    const auto dsa_chunked = run_dsa_chunks(std::vector<int>{5, 4, 5});
    const double d_dsa = compute_max_abs_diff(dsa_batched, ref_kqv);
    check(d_dsa < kUnitTol, "unit DSA+MLA sparse attention max |diff| < 1e-4");
    check(bitwise_equal_f32(dsa_batched, dsa_chunked),
          "unit DSA+MLA chunked across pool boundary matches batched bitwise");
    rep["dsa_sparse_mla_max_abs"] = d_dsa;
  }

  // 1e. SwiGLU clamp + MoE route (noaux_tc + 2^-14 floor) & experts
  {
    DetRng rng(505);
    const int n = 256;
    std::vector<float> gate = rng.vec(n, -20.0f, 20.0f), up = rng.vec(n, -20.0f, 20.0f), ref_sw(n);
    gate[0] = 15.0f;
    up[0] = 15.0f;
    gate[1] = -15.0f;
    up[1] = -15.0f;
    for (int i = 0; i < n; ++i) {
      const float g = std::min(gate[i], 10.0f);
      const float u = std::clamp(up[i], -10.0f, 10.0f);
      ref_sw[i] = silu_d_cast(g) * u;
    }
    DevVec<float> dg(gate), du(up), dout(n);
    glm5_cuda_swiglu_clamp(dg.ptr, du.ptr, dout.ptr, n, 10.0f, nullptr);
    CUDA_OK(cudaDeviceSynchronize());
    const double d_sw = compute_max_abs_diff(dout.download(), ref_sw);
    check(d_sw < kUnitTol, "unit swiglu_clamp max |diff| < 1e-4");
    rep["swiglu_clamp_max_abs"] = d_sw;

    const int T = 4, H = 64, ne = 32, k_used = 8, ff_exp = 64;
    const auto x = rng.vec(T * H), logits = rng.vec(T * ne), bias = rng.vec(ne, -0.1f, 0.1f);
    const auto g_exps = rng.vec(ne * ff_exp * H), u_exps = rng.vec(ne * ff_exp * H), d_exps = rng.vec(ne * H * ff_exp);
    std::vector<float> ref_moe(T * H, 0.0f);
    for (int t = 0; t < T; ++t) {
      std::vector<double> probs(ne);
      std::vector<std::pair<double, int>> sc(ne);
      for (int e = 0; e < ne; ++e) {
        probs[e] = static_cast<float>(sigmoid_d(logits[t * ne + e]));
        sc[e] = {static_cast<float>(probs[e] + bias[e]), e};
      }
      std::stable_sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
      std::vector<double> w(k_used);
      double wsum = 0.0;
      for (int i = 0; i < k_used; ++i) {
        w[i] = probs[sc[i].second];
        wsum += w[i];
      }
      const float denom = static_cast<float>(std::max(wsum, 6.103515625e-5));
      for (int i = 0; i < k_used; ++i) w[i] = (static_cast<float>(w[i]) / denom) * 2.5f;

      for (int i = 0; i < k_used; ++i) {
        const int e = sc[i].second;
        std::vector<float> eh(ff_exp);
        for (int f = 0; f < ff_exp; ++f) {
          double ag = 0.0, au = 0.0;
          for (int j = 0; j < H; ++j) {
            ag += static_cast<double>(g_exps[(e * ff_exp + f) * H + j]) * x[t * H + j];
            au += static_cast<double>(u_exps[(e * ff_exp + f) * H + j]) * x[t * H + j];
          }
          eh[f] = silu_d_cast(std::min(static_cast<float>(ag), 10.0f)) *
                  std::clamp(static_cast<float>(au), -10.0f, 10.0f);
        }
        for (int o = 0; o < H; ++o) {
          double ad = 0.0;
          for (int f = 0; f < ff_exp; ++f) ad += static_cast<double>(d_exps[(e * H + o) * ff_exp + f]) * eh[f];
          ref_moe[t * H + o] += static_cast<float>(w[i] * static_cast<float>(ad));
        }
      }
    }

    DevVec<float> dx(x), dl(logits), db(bias), dp(T * ne), dpb(T * ne), dtw(T * k_used);
    DevVec<std::int32_t> dti(T * k_used);
    DevVec<float> dge(g_exps), due(u_exps), dde(d_exps), deh(T * k_used * ff_exp), dmoe(T * H);
    glm5_cuda_moe_route(dl.ptr, db.ptr, dp.ptr, dpb.ptr, dti.ptr, dtw.ptr, T, ne, k_used, true, 2.5f, nullptr);
    glm5_cuda_moe_gate_up_swiglu(dx.ptr, dti.ptr, dge.ptr, due.ptr, deh.ptr, T, H, k_used, ff_exp, 10.0f, nullptr);
    glm5_cuda_moe_down_accum(deh.ptr, dti.ptr, dtw.ptr, dde.ptr, dmoe.ptr, T, H, k_used, ff_exp, nullptr);
    CUDA_OK(cudaDeviceSynchronize());
    const double d_moe = compute_max_abs_diff(dmoe.download(), ref_moe);
    check(d_moe < kUnitTol, "unit moe_route + experts max |diff| < 1e-4");
    rep["moe_max_abs"] = d_moe;
  }

  const bool suite_passed = (g_failures == failures_before);
  if (state != nullptr) {
    state->ran = true;
    state->skipped = false;
    state->passed = suite_passed;
  }
  rep["skipped"] = false;
  rep["passed"] = suite_passed;
  rep["failures"] = g_failures - failures_before;
  return rep;
}

nlohmann::ordered_json run_suite2_synth(const std::filesystem::path& maya_dir, const Glm5Gate1Thresholds& thr,
                                        bool require_synth, Glm5SuiteRunState* state = nullptr) {
  const int failures_before = g_failures;
  const std::filesystem::path gguf_path = maya_dir / "data" / "glm5-synth.gguf";
  const std::filesystem::path dumps8_dir = maya_dir / "data" / "glm5-synth-dumps";
  const std::filesystem::path dumps12_dir = maya_dir / "data" / "glm5-synth-dumps12";

  std::filesystem::path missing;
  if (!std::filesystem::is_regular_file(gguf_path)) {
    missing = gguf_path;
  } else if (!std::filesystem::is_regular_file(dumps8_dir / "result_output.f32")) {
    missing = dumps8_dir / "result_output.f32";
  } else if (!std::filesystem::is_regular_file(dumps12_dir / "result_output.f32")) {
    missing = dumps12_dir / "result_output.f32";
  } else {
    for (const char* seam : {"hc_init", "hc_pre_attn-0", "hc_comb_attn-0", "kda_g1-0", "kda_scan_out-0", "kda_out-0",
                             "ffn_out-0", "q_absorbed-3", "indexer_pool_k-3", "indexer_score-3", "kqv_out-3",
                             "attn_out-3", "ffn_moe_weights-3", "ffn_out-3", "l_out-5", "result_norm",
                             "result_output"}) {
      const auto p = dumps8_dir / (std::string(seam) + ".f32");
      if (!std::filesystem::is_regular_file(p)) {
        missing = p;
        break;
      }
    }
  }
  if (!missing.empty()) {
    if (require_synth) {
      check(false, "required glm5-synth fixture or oracle dump missing: " + missing.string());
    } else {
      std::printf("glm5_gpu_gate1: skip suite2_synth (missing fixture: %s; set INGINE_GLM5_MAYA_DIR or GLM5_MAYA_DIR)\n",
                  missing.string().c_str());
    }
    if (state != nullptr) {
      state->ran = false;
      state->skipped = true;
      state->passed = false;
    }
    return nlohmann::ordered_json{
        {"skipped", true},
        {"required", require_synth},
        {"passed", false},
        {"failures", g_failures - failures_before},
        {"reason", "missing required glm5-synth.gguf or oracle dumps: " + missing.string()},
    };
  }

  const Glm5GgufSet set(gguf_path);
  const Glm5Config cfg = Glm5Config::from_gguf_metadata(set.metadata());
  Glm5CudaRunner runner(cfg, set, 64);

  const std::vector<std::int32_t> p8 = {1, 2, 3, 4, 5, 6, 7, 8};
  Glm5ForwardTrace gpu_trace;
  const std::vector<float> gpu_logits8 = runner.forward_chunk(p8, &gpu_trace);
  const std::vector<float> oracle8 =
      read_f32_file_strict(dumps8_dir / "result_output.f32", 8 * static_cast<std::size_t>(cfg.vocab_size));
  const std::vector<float> cpu_logits8 = glm5_forward_cpu(cfg, set, p8);

  double worst_seam = 0.0;
  nlohmann::ordered_json seam_diffs;
  for (const auto& [seam, want_elems] : synth_8tok_seam_specs(cfg)) {
    const auto want = read_f32_file_strict(dumps8_dir / (seam + ".f32"), want_elems);
    const auto it = gpu_trace.seams.find(seam);
    const double d = (it != gpu_trace.seams.end() && it->second.size() == want_elems)
                         ? compute_max_abs_diff(it->second, want)
                         : std::numeric_limits<double>::infinity();
    worst_seam = std::max(worst_seam, d);
    seam_diffs[seam] = json_f64_or_null(d);
    check(std::isfinite(d) && d < thr.synth_seam_max_abs, "synth GPU seam " + seam + " max |diff| < 1e-4");
  }

  const auto m_oracle8 = compute_logit_parity(gpu_logits8, oracle8, 8, cfg.vocab_size);
  const auto m_cpu8 = compute_logit_parity(gpu_logits8, cpu_logits8, 8, cfg.vocab_size);
  check(evaluate_gate1_logit_parity(m_oracle8, thr.kl_p99_max, 1.0), "synth 8-tok GPU vs oracle dump passes Gate 1");
  check(evaluate_gate1_logit_parity(m_cpu8, thr.kl_p99_max, 1.0), "synth 8-tok GPU vs live CPU ref passes Gate 1");

  // Incremental 4-step greedy continuation from {1..8} -> {98, 162, 57, 401}
  std::vector<float> logits12_inc = gpu_logits8;
  std::vector<std::int32_t> chain = p8;
  for (int step = 0; step < 4; ++step) {
    const float* last_row = logits12_inc.data() + (chain.size() - 1) * cfg.vocab_size;
    std::int32_t best = 0;
    for (int v = 1; v < cfg.vocab_size; ++v) {
      if (last_row[v] > last_row[best]) best = v;
    }
    chain.push_back(best);
    const auto next_logits = runner.forward_chunk(std::vector<std::int32_t>{best});
    logits12_inc.insert(logits12_inc.end(), next_logits.begin(), next_logits.end());
  }
  const std::vector<std::int32_t> want_chain = {1, 2, 3, 4, 5, 6, 7, 8, 98, 162, 57, 401};
  check(chain == want_chain, "synth GPU greedy continuation matches {98, 162, 57, 401}");

  const std::vector<float> oracle12 =
      read_f32_file_strict(dumps12_dir / "result_output.f32", 12 * static_cast<std::size_t>(cfg.vocab_size));
  const auto m_oracle12 = compute_logit_parity(logits12_inc, oracle12, 12, cfg.vocab_size);
  check(evaluate_gate1_logit_parity(m_oracle12, thr.kl_p99_max, 1.0), "synth 12-tok GPU vs dump12 passes Gate 1");

  // Batched vs Chunked (5+4+3) vs 12 x T=1 Streaming
  runner.reset();
  const auto b12 = runner.forward_chunk(want_chain);

  runner.reset();
  std::vector<float> c12;
  for (const auto& ch : {std::vector<std::int32_t>{1, 2, 3, 4, 5}, std::vector<std::int32_t>{6, 7, 8, 98},
                         std::vector<std::int32_t>{162, 57, 401}}) {
    const auto part = runner.forward_chunk(ch);
    c12.insert(c12.end(), part.begin(), part.end());
  }

  runner.reset();
  std::vector<float> s12;
  for (std::int32_t tok : want_chain) {
    const auto one = runner.forward_chunk(std::vector<std::int32_t>{tok});
    s12.insert(s12.end(), one.begin(), one.end());
  }
  const double d_b_c = compute_max_abs_diff(b12, c12);
  const double d_b_s = compute_max_abs_diff(b12, s12);
  check(d_b_c <= thr.stream_vs_batch_max_abs && d_b_s <= thr.stream_vs_batch_max_abs,
        "synth batched vs chunked vs streaming <= 1e-5");
  check(bitwise_equal_f32(b12, c12) && bitwise_equal_f32(b12, s12),
        "synth batched vs chunked vs streaming is bitwise identical");

  // State determinism (A -> reset -> B -> reset -> A) + non-reset finite negative control
  runner.reset();
  const auto det_a1 = runner.forward_chunk(p8);
  runner.reset();
  const std::vector<std::int32_t> pb = {15, 16, 17, 18, 19, 20, 21, 22};
  (void)runner.forward_chunk(pb);
  const auto det_a_dirty = runner.forward_chunk(p8);
  runner.reset();
  const auto det_a2 = runner.forward_chunk(p8);
  const bool det_bitwise = bitwise_equal_f32(det_a1, det_a2);
  const Glm5NegativeControlResult dirty_ctrl =
      evaluate_negative_control_shift(det_a_dirty, det_a1, thr.mutation_min_shift);
  check(det_bitwise, "synth state determinism A->reset->B->reset->A is bitwise identical");
  check(dirty_ctrl.passed, "synth dirty non-reset state shifts finite same-sized logits > 1e-2");

  // 4 KB mid-file weight corruption finite negative control
  TempDirGuard tg("glm5_gate1_synth_mut");
  const std::filesystem::path mut_gguf = tg.dir / "glm5-synth.gguf";
  std::filesystem::copy_file(gguf_path, mut_gguf, std::filesystem::copy_options::overwrite_existing);
  corrupt_4kb_midfile(mut_gguf, set);
  const Glm5GgufSet mut_set(mut_gguf);
  Glm5CudaRunner mut_runner(cfg, mut_set, 64);
  const auto mut_logits = mut_runner.forward_chunk(p8);
  const Glm5NegativeControlResult mut_ctrl =
      evaluate_negative_control_shift(mut_logits, gpu_logits8, thr.mutation_min_shift);
  check(mut_ctrl.passed, "synth 4 KB mid-file weight corruption shifts finite same-sized logits > 1e-2");

  const bool suite_passed = (g_failures == failures_before);
  if (state != nullptr) {
    state->ran = true;
    state->skipped = false;
    state->passed = suite_passed;
  }

  return nlohmann::ordered_json{
      {"skipped", false},
      {"required", true},
      {"passed", suite_passed},
      {"failures", g_failures - failures_before},
      {"worst_seam_max_abs", json_f64_or_null(worst_seam)},
      {"seam_diffs", seam_diffs},
      {"parity_vs_oracle8", parity_json(m_oracle8)},
      {"parity_vs_cpu8", parity_json(m_cpu8)},
      {"parity_vs_oracle12", parity_json(m_oracle12)},
      {"greedy_chain_match", chain == want_chain},
      {"batched_vs_chunked_max_abs", json_f64_or_null(d_b_c)},
      {"batched_vs_streaming_max_abs", json_f64_or_null(d_b_s)},
      {"state_determinism_bitwise", det_bitwise},
      {"non_reset_dirty_shift", json_f64_or_null(dirty_ctrl.max_abs_shift)},
      {"non_reset_dirty_control", negative_control_json(dirty_ctrl)},
      {"corrupt_4kb_shift", json_f64_or_null(mut_ctrl.max_abs_shift)},
      {"corrupt_4kb_control", negative_control_json(mut_ctrl)},
      {"residency", residency_json(runner.residency_report())},
  };
}

nlohmann::ordered_json run_suite3_big(const std::filesystem::path& maya_dir, const std::filesystem::path& big_gguf,
                                      const std::filesystem::path& oracle_route_trace_manifest,
                                      const std::string& expected_oracle_trace_sha256, bool require_big,
                                      const Glm5Gate1Thresholds& thr, Glm5SuiteRunState* state = nullptr) {
  const int failures_before = g_failures;
  const std::filesystem::path big_dump = maya_dir / "data" / "glm5-big-dumps" / "result_output.f32";
  if (!std::filesystem::is_regular_file(big_gguf) || !std::filesystem::is_regular_file(big_dump)) {
    if (require_big) {
      check(false, "required glm5-big fixture or dump missing: " + big_gguf.string());
    }
    if (state != nullptr) {
      state->ran = false;
      state->skipped = true;
      state->passed = false;
    }
    return nlohmann::ordered_json{
        {"skipped", true},
        {"required", require_big},
        {"passed", false},
        {"failures", g_failures - failures_before},
        {"reason", "missing glm5-big.gguf or glm5-big-dumps/result_output.f32"},
        {"big_gguf", big_gguf.string()},
    };
  }

  const Glm5GgufSet set(big_gguf);
  const Glm5Config cfg = Glm5Config::from_gguf_metadata(set.metadata());
  Glm5CudaRunner runner(cfg, set, 1024);

  std::vector<std::int32_t> tokens512(512);
  for (int i = 0; i < 512; ++i) tokens512[static_cast<std::size_t>(i)] = (i % 511) + 1;

  const auto want512 = read_f32_file_strict(big_dump, 512 * static_cast<std::size_t>(cfg.vocab_size));
  const std::string big_gguf_sha256 = sha256_to_hex(sha256_file(big_gguf));

  std::filesystem::path trace_manifest_path = oracle_route_trace_manifest;
  if (trace_manifest_path.empty()) {
#ifdef GLM5_TEST_FIXTURES_DIR
    const std::filesystem::path repo_fixture =
        std::filesystem::path(GLM5_TEST_FIXTURES_DIR) / "glm5_big_oracle_routes" / "manifest.json";
    if (std::filesystem::is_regular_file(repo_fixture)) {
      trace_manifest_path = repo_fixture;
    } else {
      trace_manifest_path = maya_dir / "data" / "glm5-big-dumps" / "oracle_route_trace" / "manifest.json";
    }
#else
    trace_manifest_path = maya_dir / "data" / "glm5-big-dumps" / "oracle_route_trace" / "manifest.json";
#endif
  }

  Glm5OracleRouteTrace oracle_trace;
  bool oracle_trace_ok = false;
  std::string oracle_trace_error;
  try {
    const std::string pin_trace_sha256 =
        resolve_oracle_trace_manifest_pin(big_gguf_sha256, expected_oracle_trace_sha256);
    oracle_trace = load_and_verify_oracle_route_trace(trace_manifest_path, cfg, big_gguf_sha256, tokens512, want512,
                                                      pin_trace_sha256);
    oracle_trace_ok = true;
  } catch (const std::exception& e) {
    oracle_trace_error = e.what();
  }
  check(oracle_trace_ok, "glm5-big hash-bound companion oracle route trace verified against fixture and golden");

  const auto got_b512 = runner.forward_chunk(tokens512);
  const auto m512 = compute_logit_parity(got_b512, want512, 512, cfg.vocab_size);
  check(evaluate_gate1_logit_parity(m512, thr.kl_p99_max, thr.top1_min),
        "glm5-big 512-tok GPU vs f64 oracle dump passes KL p99 < 1e-5 and top-1 >= 99%");

  nlohmann::ordered_json boundary_traces = nlohmann::ordered_json::array();
  if (!m512.mismatches.empty()) {
    int max_mm_pos = -1;
    for (const auto& mm : m512.mismatches) {
      max_mm_pos = std::max(max_mm_pos, mm.pos);
    }
    const int prefix_len = max_mm_pos + 1;
    const auto prefix_toks = std::span<const std::int32_t>(tokens512.data(), static_cast<std::size_t>(prefix_len));

    Glm5ForwardTrace ref_trace;
    const auto ref_logits_prefix = glm5_forward_cpu(cfg, set, prefix_toks, &ref_trace);
    const std::size_t prefix_logit_elems = static_cast<std::size_t>(prefix_len) * static_cast<std::size_t>(cfg.vocab_size);
    const auto m_ref_vs_dump =
        compute_logit_parity(ref_logits_prefix, std::span<const float>(want512.data(), prefix_logit_elems), prefix_len,
                             cfg.vocab_size);
    check(m_ref_vs_dump.non_finite_count == 0 && m_ref_vs_dump.kl_p99 < thr.kl_p99_max,
          "glm5-big CPU reference mismatch prefix matches oracle dump within KL < 1e-5");

    runner.reset();
    Glm5ForwardTrace gpu_trace;
    const auto gpu_logits_prefix = runner.forward_chunk(prefix_toks, &gpu_trace);
    check(bitwise_equal_f32(gpu_logits_prefix, std::span<const float>(got_b512.data(), prefix_logit_elems)),
          "glm5-big mismatch-trace GPU prefix reproduces full 512-tok logits bitwise");

    if (!oracle_trace_ok) {
      check(false, "glm5-big top-1 mismatch cannot be qualified without verified companion oracle route trace");
    } else {
      for (const auto& mm : m512.mismatches) {
        const float* ref_row =
            ref_logits_prefix.data() + static_cast<std::size_t>(mm.pos) * static_cast<std::size_t>(cfg.vocab_size);
        std::int32_t cpp_ref_argmax = 0;
        for (int v = 1; v < cfg.vocab_size; ++v) {
          if (ref_row[v] > ref_row[cpp_ref_argmax]) cpp_ref_argmax = v;
        }
        const auto gpu_row = std::span<const float>(
            gpu_logits_prefix.data() + static_cast<std::size_t>(mm.pos) * static_cast<std::size_t>(cfg.vocab_size),
            static_cast<std::size_t>(cfg.vocab_size));
        const auto cpp_row = std::span<const float>(
            ref_logits_prefix.data() + static_cast<std::size_t>(mm.pos) * static_cast<std::size_t>(cfg.vocab_size),
            static_cast<std::size_t>(cfg.vocab_size));
        const auto qual_rec = qualify_suite3_mismatch(cfg, mm, oracle_trace, gpu_trace, prefix_len, &ref_trace,
                                                      cpp_ref_argmax, thr.router_boundary_margin_max,
                                                      gpu_row, cpp_row, thr.kl_p99_max);
        check(qual_rec.qualified,
              "glm5-big top-1 mismatch at pos " + std::to_string(mm.pos) +
                  " qualified by hash-bound oracle route boundary < 1e-4");
        boundary_traces.push_back(mismatch_qualification_json(qual_rec));
      }
    }
  }

  // Streaming & chunked vs batched at prefixes 100, 250, 511 (and 512)
  runner.reset();
  std::vector<float> got_c512;
  got_c512.reserve(got_b512.size());
  for (const auto& range : {std::pair{0, 100}, std::pair{100, 250}, std::pair{250, 511}, std::pair{511, 512}}) {
    const auto part = runner.forward_chunk(
        std::span<const std::int32_t>(tokens512.data() + range.first, static_cast<std::size_t>(range.second - range.first)));
    got_c512.insert(got_c512.end(), part.begin(), part.end());
  }

  runner.reset();
  std::vector<float> got_s512;
  got_s512.reserve(got_b512.size());
  for (int i = 0; i < 512; ++i) {
    const auto one = runner.forward_chunk(std::span<const std::int32_t>(tokens512.data() + i, 1));
    got_s512.insert(got_s512.end(), one.begin(), one.end());
  }

  auto prefix_diff = [&](const std::vector<float>& other, int n_tok) {
    const std::size_t elems = static_cast<std::size_t>(n_tok) * cfg.vocab_size;
    return compute_max_abs_diff(std::span<const float>(got_b512.data(), elems),
                                std::span<const float>(other.data(), elems));
  };
  const double d_c100 = prefix_diff(got_c512, 100);
  const double d_c250 = prefix_diff(got_c512, 250);
  const double d_c511 = prefix_diff(got_c512, 511);
  const double d_s100 = prefix_diff(got_s512, 100);
  const double d_s250 = prefix_diff(got_s512, 250);
  const double d_s511 = prefix_diff(got_s512, 511);
  const bool stream_ok = d_c100 <= thr.stream_vs_batch_max_abs && d_c250 <= thr.stream_vs_batch_max_abs &&
                         d_c511 <= thr.stream_vs_batch_max_abs && d_s100 <= thr.stream_vs_batch_max_abs &&
                         d_s250 <= thr.stream_vs_batch_max_abs && d_s511 <= thr.stream_vs_batch_max_abs;
  check(stream_ok, "glm5-big streaming & chunked vs batched <= 1e-5 at prefixes 100/250/511");
  check(bitwise_equal_f32(got_b512, got_c512) && bitwise_equal_f32(got_b512, got_s512),
        "glm5-big streaming & chunked vs batched is bitwise identical");

  // State determinism (A -> reset -> B -> reset -> A) + dirty non-reset finite negative control
  const std::vector<std::int32_t> seg_a(tokens512.begin(), tokens512.begin() + 64);
  const std::vector<std::int32_t> seg_b(tokens512.begin() + 64, tokens512.begin() + 128);
  runner.reset();
  const auto det1 = runner.forward_chunk(seg_a);
  runner.reset();
  (void)runner.forward_chunk(seg_b);
  const auto det_dirty = runner.forward_chunk(seg_a);
  runner.reset();
  const auto det2 = runner.forward_chunk(seg_a);
  const bool det_ok = bitwise_equal_f32(det1, det2);
  const Glm5NegativeControlResult dirty_ctrl =
      evaluate_negative_control_shift(det_dirty, det1, thr.mutation_min_shift);
  check(det_ok, "glm5-big state determinism A->reset->B->reset->A is bitwise identical");
  check(dirty_ctrl.passed, "glm5-big dirty non-reset state shifts finite same-sized logits > 1e-2");

  // 4 KB mid-file weight corruption finite negative control
  TempDirGuard tg("glm5_gate1_big_mut");
  const std::filesystem::path mut_big = tg.dir / "glm5-big.gguf";
  std::filesystem::copy_file(big_gguf, mut_big, std::filesystem::copy_options::overwrite_existing);
  corrupt_4kb_midfile(mut_big, set);
  const Glm5GgufSet mut_set(mut_big);
  Glm5CudaRunner mut_runner(cfg, mut_set, 64);
  const std::vector<std::int32_t> seg16(tokens512.begin(), tokens512.begin() + 16);
  const auto mut_logits16 = mut_runner.forward_chunk(seg16);
  const Glm5NegativeControlResult mut_ctrl = evaluate_negative_control_shift(
      mut_logits16, std::span<const float>(got_b512.data(), static_cast<std::size_t>(16) * cfg.vocab_size),
      thr.mutation_min_shift);
  check(mut_ctrl.passed, "glm5-big 4 KB mid-file weight corruption shifts finite same-sized logits > 1e-2");

  const bool suite_passed = (g_failures == failures_before);
  if (state != nullptr) {
    state->ran = true;
    state->skipped = false;
    state->passed = suite_passed;
  }

  return nlohmann::ordered_json{
      {"skipped", false},
      {"required", true},
      {"passed", suite_passed},
      {"failures", g_failures - failures_before},
      {"oracle_route_trace",
       oracle_trace_ok
           ? oracle_route_trace_json(oracle_trace)
           : nlohmann::ordered_json{{"verified", false},
                                    {"manifest_path", trace_manifest_path.string()},
                                    {"error", oracle_trace_error}}},
      {"parity_512", parity_json(m512)},
      {"router_boundary_traces", boundary_traces},
      {"chunked_vs_batched_prefix_max_abs", {{"p100", d_c100}, {"p250", d_c250}, {"p511", d_c511}}},
      {"streaming_vs_batched_prefix_max_abs", {{"p100", d_s100}, {"p250", d_s250}, {"p511", d_s511}}},
      {"streaming_bitwise_equal", bitwise_equal_f32(got_b512, got_s512)},
      {"state_determinism_bitwise", det_ok},
      {"non_reset_dirty_shift", json_f64_or_null(dirty_ctrl.max_abs_shift)},
      {"non_reset_dirty_control", negative_control_json(dirty_ctrl)},
      {"corrupt_4kb_shift", json_f64_or_null(mut_ctrl.max_abs_shift)},
      {"corrupt_4kb_control", negative_control_json(mut_ctrl)},
      {"residency", residency_json(runner.residency_report())},
  };
}

}  // namespace

int main(int argc, char** argv) {
  install_signal_handlers();

  std::filesystem::path maya_dir = ingine::test::home_path("dev_genius/engines/atlas-v6-refs/project-maya");
  if (const char* env = std::getenv("INGINE_GLM5_MAYA_DIR"); env != nullptr && *env) {
    maya_dir = env;
  } else if (const char* env2 = std::getenv("GLM5_MAYA_DIR"); env2 != nullptr && *env2) {
    maya_dir = env2;
  }
  std::filesystem::path big_gguf;
  if (const char* env = std::getenv("INGINE_GLM5_BIG_GGUF"); env != nullptr && *env) big_gguf = env;
  std::filesystem::path oracle_route_trace_manifest;
  std::string expected_oracle_trace_sha256;
  std::filesystem::path json_out;
  bool require_gpu = false;
  bool require_big = false;
  bool explicit_maya_dir = false;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--maya-dir" && i + 1 < argc) {
      maya_dir = argv[++i];
      explicit_maya_dir = true;
    } else if (arg == "--big-gguf" && i + 1 < argc) {
      big_gguf = argv[++i];
    } else if (arg == "--oracle-route-trace" && i + 1 < argc) {
      oracle_route_trace_manifest = argv[++i];
    } else if (arg == "--expected-oracle-trace-sha256" && i + 1 < argc) {
      expected_oracle_trace_sha256 = argv[++i];
    } else if (arg == "--json-out" && i + 1 < argc) {
      json_out = argv[++i];
    } else if (arg == "--require-gpu") {
      require_gpu = true;
    } else if (arg == "--require-big") {
      require_big = true;
    } else {
      std::fprintf(stderr,
                   "Usage: %s [--maya-dir DIR] [--big-gguf PATH] [--oracle-route-trace MANIFEST] "
                   "[--expected-oracle-trace-sha256 HEX] [--json-out PATH] [--require-gpu] [--require-big]\n",
                   argv[0]);
      return 2;
    }
  }
  if (big_gguf.empty()) big_gguf = maya_dir / "data" / "glm5-big.gguf";
  const bool qualification_mode = require_gpu || require_big;

  int dev_count = 0;
  const cudaError_t dev_err = cudaGetDeviceCount(&dev_count);
  if (dev_err != cudaSuccess || dev_count <= 0) {
    std::printf("glm5_gpu_gate1: skip (no usable CUDA device)\n");
    if (!json_out.empty()) {
      (void)write_json_atomic(json_out, nlohmann::ordered_json{
                                            {"gate", "glm5_gpu_gate1"},
                                            {"status", qualification_mode ? "failed_no_gpu" : "skipped_no_gpu"},
                                            {"passed", false},
                                            {"qualified", false},
                                            {"all_three_suites_ran", false},
                                        });
    }
    return qualification_mode ? 1 : 77;
  }

  CUDA_OK(cudaSetDevice(0));
  cudaDeviceProp prop{};
  CUDA_OK(cudaGetDeviceProperties(&prop, 0));

  const Glm5Gate1Thresholds thr;
  Glm5SuiteRunState s1_state, s2_state, s3_state;
  nlohmann::ordered_json suite1, suite2, suite3;
  try {
    suite1 = run_suite1_units(&s1_state);
    if (g_stop_signal != 0) throw std::runtime_error("interrupted by signal");
    suite2 = run_suite2_synth(maya_dir, thr, qualification_mode || explicit_maya_dir, &s2_state);
    if (g_stop_signal != 0) throw std::runtime_error("interrupted by signal");
    suite3 = run_suite3_big(maya_dir, big_gguf, oracle_route_trace_manifest, expected_oracle_trace_sha256,
                            qualification_mode, thr, &s3_state);
  } catch (const std::exception& e) {
    ++g_failures;
    std::cerr << "FAIL (exception): " << e.what() << "\n";
  }

  const Glm5Gate1QualificationSummary qual =
      evaluate_gate1_qualification(s1_state, s2_state, s3_state, g_failures, static_cast<int>(g_stop_signal));
  const bool partial_ok =
      !qualification_mode && !explicit_maya_dir && g_failures == 0 && g_stop_signal == 0 &&
      (s2_state.skipped || s3_state.skipped);
  const std::string status = qual.qualified ? "passed" : (partial_ok ? "incomplete_missing_suite3_big" : "failed");

  if (!json_out.empty()) {
    nlohmann::ordered_json doc = {
        {"gate", "glm5_gpu_gate1"},
        {"status", status},
        {"passed", qual.qualified},
        {"qualified", qual.qualified},
        {"all_three_suites_ran", qual.all_three_suites_ran},
        {"qualification_reason", qual.reason},
        {"checks", g_checks},
        {"failures", g_failures},
        {"device",
         {
             {"name", prop.name},
             {"sm_major", prop.major},
             {"sm_minor", prop.minor},
             {"total_global_mem_bytes", prop.totalGlobalMem},
         }},
        {"suite1_units", suite1},
        {"suite2_synth", suite2},
        {"suite3_big", suite3},
    };
    if (!write_json_atomic(json_out, doc)) {
      ++g_failures;
      std::cerr << "FAIL: unable to write JSON report to " << json_out << "\n";
    }
  }

  std::printf("glm5_gpu_gate1: %d checks, %d failures, qualified=%s (gpu=%s sm_%d%d)\n", g_checks, g_failures,
              qual.qualified ? "true" : "false", prop.name, prop.major, prop.minor);
  if (qual.qualified && g_failures == 0) return 0;
  if (partial_ok) return 77;
  return 1;
}
