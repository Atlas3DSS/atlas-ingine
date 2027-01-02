// Phase 1 CUDA kernel parity tests for Qwen3.8-Flash-Next (qwen4exp, #849).
// Verifies every qwen4exp CUDA kernel (GGML linear F32/F16/BF16/Q8_0/Q4_K/Q5_K/Q6_K,
// Elastic NVFP4/ATLAS3/ATLAS2 linear, Hyper-Connections, PLE dilated conv+gate,
// sigmoid-gated GDN, QSA block-4 indexer + gated GQA, Top-K Softmax router, SwiGLU + shared expert)
// bit-closely against the FP64-accumulated CPU reference in qwen4exp_cpu_ops.
// Skips cleanly with exit code 77 when no CUDA device is visible.
#include "backends/qwen4exp/qwen4exp_config.h"
#include "backends/qwen4exp/qwen4exp_cpu_ops.h"
#include "backends/qwen4exp/qwen4exp_cuda_ops.h"
#include "backends/qwen4exp/qwen4exp_gguf.h"
#include "core/device.h"
#include "ingine/qsa_sidecar.h"
#include "ingine/thermal_kv_multi.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using namespace ingine::backends::qwen4exp;

#define CHECK(cond)                                                                         \
  do {                                                                                      \
    if (!(cond)) {                                                                          \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond);         \
      std::exit(1);                                                                         \
    }                                                                                       \
  } while (0)

template <typename T>
struct DevVec {
  T* p = nullptr;
  std::size_t n = 0;
  DevVec() = default;
  explicit DevVec(std::size_t count) : n(count) {
    if (n > 0) CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
  }
  explicit DevVec(const std::vector<T>& host) : DevVec(host.size()) {
    if (n > 0) CUDA_CHECK(cudaMemcpy(p, host.data(), n * sizeof(T), cudaMemcpyHostToDevice));
  }
  ~DevVec() {
    if (p) cudaFree(p);
  }
  DevVec(const DevVec&) = delete;
  DevVec& operator=(const DevVec&) = delete;
  std::vector<T> to_host() const {
    std::vector<T> out(n);
    if (n > 0) CUDA_CHECK(cudaMemcpy(out.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return out;
  }
};

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  CHECK(!a.empty() && a.size() == b.size());
  float m = 0.0f;
  for (std::size_t i = 0; i < a.size(); ++i) {
    CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
    const float d = std::fabs(a[i] - b[i]);
    CHECK(std::isfinite(d));
    if (d > m) m = d;
  }
  return m;
}

std::vector<float> rand_f32(std::mt19937& rng, std::size_t n, float scale = 0.25f) {
  std::normal_distribution<float> dist(0.0f, scale);
  std::vector<float> v(n);
  for (float& x : v) x = dist(rng);
  return v;
}

std::uint16_t f32_to_fp16(float x) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &x, 4);
  const std::uint32_t sign = (bits >> 16) & 0x8000u;
  const int exp = static_cast<int>((bits >> 23) & 0xffu) - 127 + 15;
  const std::uint32_t mant = (bits >> 13) & 0x03ffu;
  if (exp <= 0) return static_cast<std::uint16_t>(sign);
  if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
  return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | mant);
}

void test_ggml_and_elastic_linear(std::mt19937& rng, cudaStream_t stream) {
  const int out_f = 64;
  const int in_f = 512;  // divisible by 256 (Q4_K/Q5_K/Q6_K) and 32 (Q8_0/ATLAS3)
  const auto x = rand_f32(rng, static_cast<std::size_t>(in_f), 0.3f);
  DevVec<float> dx(x), dy(out_f);

  // Test GGML types: F32(0), F16(1), Q4_0(2), Q5_1(7), Q8_0(8), Q4_K(12), Q5_K(13), Q6_K(14), BF16(30)
  const std::vector<std::uint32_t> types = {0, 1, 2, 7, 8, 12, 13, 14, 30};
  std::uniform_int_distribution<int> byte_dist(0, 255);
  for (std::uint32_t tid : types) {
    GgmlBlockGeometry geom{};
    CHECK(ggml_block_geometry(tid, geom));
    const std::size_t nb = static_cast<std::size_t>(in_f) / geom.block_elems;
    const std::size_t rb = nb * geom.block_bytes;
    std::vector<std::uint8_t> raw(static_cast<std::size_t>(out_f) * rb);
    for (auto& b : raw) b = static_cast<std::uint8_t>(byte_dist(rng));
    // Sanitize FP16/BF16/F32 scale/value fields so weights have realistic O(1) scale without NaN/Inf.
    const std::uint16_t safe_d = f32_to_fp16(0.0625f);
    const std::uint16_t safe_dk = f32_to_fp16(0.004f);
    for (int r = 0; r < out_f; ++r) {
      std::uint8_t* rowp = raw.data() + static_cast<std::size_t>(r) * rb;
      if (tid == 0) {
        auto rf = rand_f32(rng, in_f, 0.2f);
        std::memcpy(rowp, rf.data(), rb);
      } else if (tid == 1 || tid == 30) {
        auto rf = rand_f32(rng, in_f, 0.2f);
        for (int c = 0; c < in_f; ++c) {
          std::uint16_t h = (tid == 1) ? f32_to_fp16(rf[c]) : static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(rf[c]) >> 16);
          rowp[2 * c] = static_cast<std::uint8_t>(h & 0xffu);
          rowp[2 * c + 1] = static_cast<std::uint8_t>(h >> 8);
        }
      } else if (tid == 2 || tid == 8) {
        const std::uint16_t sd = (tid == 8) ? safe_dk : safe_d;
        for (std::size_t b = 0; b < nb; ++b) {
          rowp[b * geom.block_bytes + 0] = static_cast<std::uint8_t>(sd & 0xffu);
          rowp[b * geom.block_bytes + 1] = static_cast<std::uint8_t>(sd >> 8);
        }
      } else if (tid == 7 || tid == 12 || tid == 13) {
        const std::uint16_t sd = (tid == 7) ? safe_d : safe_dk;
        for (std::size_t b = 0; b < nb; ++b) {
          rowp[b * geom.block_bytes + 0] = static_cast<std::uint8_t>(sd & 0xffu);
          rowp[b * geom.block_bytes + 1] = static_cast<std::uint8_t>(sd >> 8);
          rowp[b * geom.block_bytes + 2] = static_cast<std::uint8_t>(sd & 0xffu);
          rowp[b * geom.block_bytes + 3] = static_cast<std::uint8_t>(sd >> 8);
        }
      } else if (tid == 14) {
        for (std::size_t b = 0; b < nb; ++b) {
          rowp[b * geom.block_bytes + 208] = static_cast<std::uint8_t>(safe_dk & 0xffu);
          rowp[b * geom.block_bytes + 209] = static_cast<std::uint8_t>(safe_dk >> 8);
        }
      }
    }

    std::vector<float> w_f32(static_cast<std::size_t>(out_f) * in_f);
    for (int r = 0; r < out_f; ++r) {
      dequantize_row_to_f32(tid, std::span<const std::uint8_t>(raw.data() + static_cast<std::size_t>(r) * rb, rb),
                            std::span<float>(w_f32.data() + static_cast<std::size_t>(r) * in_f, in_f));
    }
    std::vector<float> y_cpu(out_f);
    matvec_f32(w_f32, x, out_f, in_f, y_cpu);

    DevVec<std::uint8_t> dw(raw);
    ggml_linear_f32_cuda(tid, dw.p, dx.p, dy.p, 1, out_f, in_f, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto y_gpu = dy.to_host();
    const float diff = max_abs_diff(y_cpu, y_gpu);
    float ref_max = 1.0f;
    for (float v : y_cpu) ref_max = std::max(ref_max, std::fabs(v));
    std::printf("  ggml tid=%u(%s) max_abs=%.3e ref_max=%.3e rel=%.3e\n", tid, ggml_type_name(tid), diff, ref_max,
                diff / ref_max);
    CHECK(diff < 5e-4f * ref_max);
  }

  // Test Elastic NVFP4 / ATLAS3 / ATLAS2 linear against exact CPU dequant!
  static constexpr float kE2M1[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                                      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  static constexpr float kA2[4] = {-1.5f, -0.453125f, 0.453125f, 1.5f};
  static constexpr float kA3[8] = {-2.0f, -1.25f, -0.703125f, -0.2265625f, 0.2265625f, 0.703125f, 1.25f, 2.0f};
  auto decode_e4m3 = [](std::uint8_t bits) -> float {
    const std::uint8_t s = (bits >> 7) & 1u, e = (bits >> 3) & 0x0fu, m = bits & 7u;
    const float v = (e == 0) ? std::ldexp(float(m) * 0.125f, -6) : std::ldexp(1.0f + float(m) * 0.125f, int(e) - 7);
    return s ? -v : v;
  };
  const int nb16 = in_f / 16;
  std::vector<std::uint8_t> scales(static_cast<std::size_t>(out_f) * nb16, 0x38u);  // 1.0 in E4M3FN
  const float factor = 0.125f;
  DevVec<std::uint8_t> dscales(scales);

  for (ElasticWeightFormat fmt : {ElasticWeightFormat::Nvfp4, ElasticWeightFormat::Atlas3, ElasticWeightFormat::Atlas2}) {
    const std::size_t row_bytes = (fmt == ElasticWeightFormat::Nvfp4)
                                      ? static_cast<std::size_t>(in_f / 2)
                                      : (fmt == ElasticWeightFormat::Atlas3 ? static_cast<std::size_t>(in_f * 3 / 8)
                                                                            : static_cast<std::size_t>(in_f / 4));
    std::vector<std::uint8_t> codes(static_cast<std::size_t>(out_f) * row_bytes);
    for (auto& b : codes) b = static_cast<std::uint8_t>(byte_dist(rng));

    std::vector<float> w_f32(static_cast<std::size_t>(out_f) * in_f);
    for (int r = 0; r < out_f; ++r) {
      const std::uint8_t* cp = codes.data() + static_cast<std::size_t>(r) * row_bytes;
      const std::uint8_t* sp = scales.data() + static_cast<std::size_t>(r) * nb16;
      float* dst = w_f32.data() + static_cast<std::size_t>(r) * in_f;
      for (int b = 0; b < nb16; ++b) {
        const float sc = decode_e4m3(sp[b]) * factor;
        if (fmt == ElasticWeightFormat::Nvfp4) {
          for (int i = 0; i < 8; ++i) {
            const std::uint8_t pb = cp[b * 8 + i];
            dst[b * 16 + 2 * i] = kE2M1[pb & 0x0fu] * sc;
            dst[b * 16 + 2 * i + 1] = kE2M1[pb >> 4] * sc;
          }
        } else if (fmt == ElasticWeightFormat::Atlas3) {
          const std::uint8_t* blk = cp + (b / 2) * 12;
          const int half = b & 1;
          std::uint32_t lo = 0;
          std::uint16_t hi = 0;
          std::memcpy(&lo, blk + half * 4, 4);
          std::memcpy(&hi, blk + 8 + half * 2, 2);
          for (int i = 0; i < 16; ++i) {
            const std::uint32_t c = ((lo >> (2 * i)) & 3u) | (((hi >> i) & 1u) << 2);
            dst[b * 16 + i] = kA3[c] * sc;
          }
        } else {
          std::uint32_t w = 0;
          std::memcpy(&w, cp + b * 4, 4);
          for (int i = 0; i < 16; ++i) dst[b * 16 + i] = kA2[(w >> (2 * i)) & 3u] * sc;
        }
      }
    }
    std::vector<float> y_cpu(out_f);
    matvec_f32(w_f32, x, out_f, in_f, y_cpu);
    DevVec<std::uint8_t> dcodes(codes);
    elastic_linear_f32_cuda(fmt, dcodes.p, dscales.p, nullptr, factor, dx.p, dy.p, 1, out_f, in_f, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CHECK(max_abs_diff(y_cpu, dy.to_host()) < 2e-4f);
  }

  // Test vectorized FP8 E4M3FN LUT linear kernel across all 254 non-NaN E4M3FN byte values!
  {
    std::vector<std::uint8_t> w_fp8(static_cast<std::size_t>(out_f) * in_f);
    for (std::size_t i = 0; i < w_fp8.size(); ++i) {
      std::uint8_t b = static_cast<std::uint8_t>(i & 0xffu);
      if (b == 0x7fu || b == 0xffu) b = 0x38u;  // skip NaN encodings
      w_fp8[i] = b;
    }
    const float w_scale = 0.03125f;
    std::vector<float> w_f32(w_fp8.size());
    for (std::size_t i = 0; i < w_fp8.size(); ++i) w_f32[i] = decode_e4m3(w_fp8[i]) * w_scale;
    std::vector<float> y_cpu(out_f);
    matvec_f32(w_f32, x, out_f, in_f, y_cpu);
    DevVec<std::uint8_t> dw(w_fp8);
    fp8_linear_f32_cuda(dw.p, w_scale, dx.p, dy.p, 1, out_f, in_f, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const float fp8_diff = max_abs_diff(y_cpu, dy.to_host());
    float ref_max = 1.0f;
    for (float v : y_cpu) ref_max = std::max(ref_max, std::fabs(v));
    CHECK(fp8_diff < 2e-4f * ref_max);
  }

  // Test fused device-indexed Top-K Elastic MoE (matched + mixed formats) vs sequential elastic_linear + swiglu + axpy!
  {
    const int E = 12, top_k = 4, H_m = 256, ff_e = 128;
    const auto xm = rand_f32(rng, H_m, 0.3f);
    std::vector<std::int32_t> exps = {7, 2, 11, 0};
    std::vector<float> ew = {0.42f, 0.28f, 0.19f, 0.11f};
    DevVec<float> dxm(xm), dew(ew), d_out_fused(H_m), d_out_seq(H_m);
    DevVec<std::int32_t> dexps(exps);
    DevVec<float> d_act_topk(static_cast<std::size_t>(top_k) * ff_e);
    DevVec<float> d_g(ff_e), d_u(ff_e), d_act(ff_e), d_eo(H_m);

    auto row_b = [](ElasticWeightFormat f, int in_d) -> std::size_t {
      return (f == ElasticWeightFormat::Nvfp4)
                 ? static_cast<std::size_t>(in_d / 2)
                 : (f == ElasticWeightFormat::Atlas3 ? static_cast<std::size_t>(in_d * 3 / 8)
                                                     : static_cast<std::size_t>(in_d / 4));
    };
    const std::vector<std::tuple<ElasticWeightFormat, ElasticWeightFormat, ElasticWeightFormat>> combos = {
        {ElasticWeightFormat::Nvfp4, ElasticWeightFormat::Nvfp4, ElasticWeightFormat::Nvfp4},
        {ElasticWeightFormat::Atlas3, ElasticWeightFormat::Atlas3, ElasticWeightFormat::Atlas3},
        {ElasticWeightFormat::Atlas2, ElasticWeightFormat::Atlas2, ElasticWeightFormat::Atlas2},
        {ElasticWeightFormat::Nvfp4, ElasticWeightFormat::Atlas2, ElasticWeightFormat::Atlas3},
    };
    for (const auto& [gf, uf, df] : combos) {
      const std::size_t gc_s = static_cast<std::size_t>(ff_e) * row_b(gf, H_m);
      const std::size_t gs_s = static_cast<std::size_t>(ff_e) * (H_m / 16);
      const std::size_t uc_s = static_cast<std::size_t>(ff_e) * row_b(uf, H_m);
      const std::size_t us_s = static_cast<std::size_t>(ff_e) * (H_m / 16);
      const std::size_t dc_s = static_cast<std::size_t>(H_m) * row_b(df, ff_e);
      const std::size_t ds_s = static_cast<std::size_t>(H_m) * (ff_e / 16);

      auto rand_u8 = [&](std::size_t n) {
        std::vector<std::uint8_t> v(n);
        for (auto& b : v) b = static_cast<std::uint8_t>(byte_dist(rng));
        return v;
      };
      auto rand_e4m3 = [&](std::size_t n) {
        std::uniform_int_distribution<int> de(2, 9), dm(0, 7);
        std::vector<std::uint8_t> v(n);
        for (auto& b : v) b = static_cast<std::uint8_t>((de(rng) << 3) | dm(rng));
        return v;
      };
      auto gc = rand_u8(E * gc_s), gs = rand_e4m3(E * gs_s);
      auto uc = rand_u8(E * uc_s), us = rand_e4m3(E * us_s);
      auto dc = rand_u8(E * dc_s), ds = rand_e4m3(E * ds_s);
      std::vector<float> gs2(E), us2(E), ds2(E);
      for (int e = 0; e < E; ++e) {
        gs2[e] = 0.04f + 0.005f * float(e);
        us2[e] = 0.05f + 0.004f * float(e);
        ds2[e] = 0.03f + 0.006f * float(e);
      }
      DevVec<std::uint8_t> dgc(gc), dgs(gs), duc(uc), dus(us), ddc(dc), dds(ds);
      DevVec<float> dgs2(gs2), dus2(us2), dds2(ds2);

      // Fused Top-K path (2 launches, 0 host syncs)
      elastic_moe_gate_up_swiglu_topk_f32_cuda(gf, dgc.p, dgs.p, dgs2.p, gc_s, gs_s, uf, duc.p, dus.p, dus2.p, uc_s,
                                               us_s, dexps.p, dxm.p, d_act_topk.p, top_k, E, ff_e, H_m, stream);
      elastic_moe_down_reduce_topk_f32_cuda(df, ddc.p, dds.p, dds2.p, dc_s, ds_s, dexps.p, dew.p, d_act_topk.p,
                                            d_out_fused.p, top_k, E, H_m, ff_e, stream);

      // Reference sequential loop (5 * top_k launches)
      CUDA_CHECK(cudaMemsetAsync(d_out_seq.p, 0, static_cast<std::size_t>(H_m) * sizeof(float), stream));
      for (int k = 0; k < top_k; ++k) {
        const std::size_t e = static_cast<std::size_t>(exps[k]);
        elastic_linear_f32_cuda(gf, dgc.p + e * gc_s, dgs.p + e * gs_s, nullptr, gs2[e], dxm.p, d_g.p, 1, ff_e, H_m,
                                stream);
        elastic_linear_f32_cuda(uf, duc.p + e * uc_s, dus.p + e * us_s, nullptr, us2[e], dxm.p, d_u.p, 1, ff_e, H_m,
                                stream);
        swiglu_mul_f32_cuda(d_g.p, d_u.p, d_act.p, ff_e, stream);
        elastic_linear_f32_cuda(df, ddc.p + e * dc_s, dds.p + e * ds_s, nullptr, ds2[e], d_act.p, d_eo.p, 1, H_m, ff_e,
                                stream);
        axpy_f32_cuda(d_out_seq.p, d_eo.p, ew[k], H_m, stream);
      }
      CUDA_CHECK(cudaStreamSynchronize(stream));
      const float moe_diff = max_abs_diff(d_out_seq.to_host(), d_out_fused.to_host());
      CHECK(moe_diff < 1e-6f);
    }
  }
  std::printf("PASS test_ggml_and_elastic_linear (9 GGML + 3 Elastic + FP8 LUT + Fused Top-K MoE verified)\n");
}

void test_hc_ple_gdn_qsa_moe(std::mt19937& rng, cudaStream_t stream) {
  const auto mini = Qwen4ExpMiniModelCpu::make_synthetic(99u, /*top_k_budget=*/8);
  const auto& c = mini.config();
  const int H = c.hidden_size, hc = c.hc_mult, hc_dim = c.hc_dim(), hc_lr = c.hc_low_rank;

  // 1. Hyper-Connections mix + combine
  {
    const auto x = rand_f32(rng, hc_dim), wn = rand_f32(rng, hc_dim, 1.0f), wd = rand_f32(rng, hc_lr * hc_dim),
               wu = rand_f32(rng, hc_dim * hc_lr), wi = rand_f32(rng, hc * hc_dim), bo = rand_f32(rng, H);
    std::vector<float> m_cpu(H), inj_cpu(hc), comb_cpu(hc_dim);
    hc_mix_f32(x, wn, wd, wu, wi, hc, H, hc_lr, c.rms_norm_eps, m_cpu, inj_cpu);
    hc_combine_f32(x, bo, inj_cpu, hc, H, comb_cpu);

    DevVec<float> dx(x), dwn(wn), dwd(wd), dwu(wu), dwi(wi), dbo(bo);
    DevVec<float> dxn(hc_dim), dlo(hc_lr), dgate(hc_dim), dm(H), dinj(hc), dcomb(hc_dim);
    grouped_rmsnorm_f32_cuda(dx.p, dwn.p, dxn.p, hc, H, c.rms_norm_eps, stream);
    ggml_linear_f32_cuda(0, dwd.p, dxn.p, dlo.p, 1, hc_lr, hc_dim, stream);
    hc_silu_scale_inplace_f32_cuda(dlo.p, hc_lr, hc, stream);
    ggml_linear_f32_cuda(0, dwu.p, dlo.p, dgate.p, 1, hc_dim, hc_lr, stream);
    hc_gate_collapse_f32_cuda(dxn.p, dgate.p, dm.p, hc, H, stream);
    ggml_linear_f32_cuda(0, dwi.p, dxn.p, dinj.p, 1, hc, hc_dim, stream);
    hc_combine_f32_cuda(dx.p, dbo.p, dinj.p, dcomb.p, hc, H, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CHECK(max_abs_diff(m_cpu, dm.to_host()) < 2e-5f);
    CHECK(max_abs_diff(inj_cpu, dinj.to_host()) < 2e-5f);
    CHECK(max_abs_diff(comb_cpu, dcomb.to_host()) < 2e-5f);
  }

  // 2. PLE step across 5 consecutive tokens (exercises dilated conv history!)
  {
    const auto wk = rand_f32(rng, hc_dim * H), wv = rand_f32(rng, H * H), wnk = rand_f32(rng, hc_dim, 1.0f),
               wnq = rand_f32(rng, hc_dim, 1.0f), wnc = rand_f32(rng, hc_dim, 1.0f),
               wconv = rand_f32(rng, hc_dim * c.ple_conv_kernel);
    std::vector<float> cpu_st(static_cast<std::size_t>(c.ple_conv_history_cols()) * hc_dim, 0.0f);
    DevVec<float> dwk(wk), dwv(wv), dwnk(wnk), dwnq(wnq), dwnc(wnc), dwconv(wconv), dst(cpu_st);
    DevVec<float> dkey_raw(hc_dim), dval(H), dkey(hc_dim), dq(hc_dim), dgated(hc_dim), dnorm(hc_dim), dout(hc_dim);
    for (int step = 0; step < 5; ++step) {
      const auto hin = rand_f32(rng, hc_dim), pemb = rand_f32(rng, H);
      std::vector<float> hout_cpu(hc_dim);
      ple_step_f32(c, hin, pemb, wk, wv, wnk, wnq, wnc, wconv, cpu_st, hout_cpu);

      DevVec<float> dhin(hin), dpemb(pemb);
      ggml_linear_f32_cuda(0, dwk.p, dpemb.p, dkey_raw.p, 1, hc_dim, H, stream);
      ggml_linear_f32_cuda(0, dwv.p, dpemb.p, dval.p, 1, H, H, stream);
      grouped_rmsnorm_f32_cuda(dkey_raw.p, dwnk.p, dkey.p, hc, H, c.rms_norm_eps, stream);
      grouped_rmsnorm_f32_cuda(dhin.p, dwnq.p, dq.p, hc, H, c.rms_norm_eps, stream);
      ple_gate_value_f32_cuda(dkey.p, dq.p, dval.p, dgated.p, hc, H, stream);
      grouped_rmsnorm_f32_cuda(dgated.p, dwnc.p, dnorm.p, hc, H, c.rms_norm_eps, stream);
      ple_conv_residual_step_f32_cuda(dhin.p, dgated.p, dnorm.p, dwconv.p, dst.p, dout.p, hc_dim, c.ple_conv_kernel,
                                      c.ple_ngram_size, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      CHECK(max_abs_diff(hout_cpu, dout.to_host()) < 5e-5f);
    }
    CHECK(max_abs_diff(cpu_st, dst.to_host()) < 5e-5f);
  }

  // 3. GDN sigmoid step across 5 tokens
  {
    const int kh = 4, vh = 8, hd = 32, ck = 4;
    const int conv_dim = 2 * kh * hd + vh * hd;
    const auto wconv = rand_f32(rng, conv_dim * ck), dtb = rand_f32(rng, vh), normw = rand_f32(rng, hd, 1.0f);
    std::vector<float> ssm_a(vh, -0.5f);
    std::vector<float> cst(ck * conv_dim, 0.0f), rst(vh * hd * hd, 0.0f);
    DevVec<float> dwconv(wconv), ddtb(dtb), da(ssm_a), dnw(normw), dcst(cst), drst(rst), dtmp(conv_dim), dout(vh * hd);
    for (int step = 0; step < 5; ++step) {
      const auto qkv = rand_f32(rng, conv_dim), z = rand_f32(rng, vh * hd), al = rand_f32(rng, vh), be = rand_f32(rng, vh);
      std::vector<float> o_cpu(vh * hd);
      gdn_step_sigmoid_f32(qkv, z, al, be, wconv, dtb, ssm_a, normw, 1e-6f, ck, kh, vh, hd, cst, rst, o_cpu);
      DevVec<float> dqkv(qkv), dz(z), dal(al), dbe(be);
      gdn_step_sigmoid_f32_cuda(dqkv.p, dz.p, dal.p, dbe.p, dwconv.p, ddtb.p, da.p, dnw.p, 1e-6f, ck, kh, vh, hd,
                                dcst.p, drst.p, dtmp.p, dout.p, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      CHECK(max_abs_diff(o_cpu, dout.to_host()) < 1e-4f);
    }
  }

  // 4. Full Attn + QSA indexer across 14 tokens (exercises dense + sparse top-k!)
  {
    const int nh = 4, nkvh = 2, hd = 32, rot = 16, idx_h = 2, idx_d = 32, cr = 4, topk = 8, max_ctx = 32;
    const auto qnw = rand_f32(rng, hd, 1.0f), knw = rand_f32(rng, hd, 1.0f), iqnw = rand_f32(rng, idx_d, 1.0f),
               iknw = rand_f32(rng, idx_d, 1.0f);
    std::vector<float> k_cpu, v_cpu, ik_cpu;
    DevVec<float> dqnw(qnw), dknw(knw), diqnw(iqnw), diknw(iknw);
    DevVec<float> dkc(max_ctx * nkvh * hd), dvc(max_ctx * nkvh * hd), dikc(max_ctx * idx_d);
    DevVec<float> dq_sc(nh * hd), dg_sc(nh * hd), dout(nh * hd), dscores(max_ctx);
    for (int pos = 0; pos < 14; ++pos) {
      const auto qg = rand_f32(rng, nh * 2 * hd), kr = rand_f32(rng, nkvh * hd), vr = rand_f32(rng, nkvh * hd);
      const auto iq = rand_f32(rng, idx_h * idx_d), ik = rand_f32(rng, idx_d);
      const auto sel = qsa_select_positions_f32(iq, ik, iqnw, iknw, 1e-6f, 1e7f, rot, idx_h, idx_d, cr, topk, pos, ik_cpu);
      std::vector<float> o_cpu(nh * hd);
      full_attn_qsa_step_f32(qg, kr, vr, qnw, knw, 1e-6f, 1e7f, nh, nkvh, hd, rot, pos, sel, k_cpu, v_cpu, o_cpu);

      DevVec<float> dqg(qg), dkr(kr), dvr(vr), diq(iq), dik(ik);
      qsa_indexer_append_and_score_f32_cuda(diq.p, dik.p, diqnw.p, diknw.p, 1e-6f, 1e7f, rot, idx_h, idx_d, cr, pos,
                                           dikc.p, dscores.p, stream);
      std::vector<int32_t> sel_i32(sel.begin(), sel.end());
      DevVec<int32_t> dsel(sel_i32);
      full_attn_qsa_step_f32_cuda(dqg.p, dkr.p, dvr.p, dqnw.p, dknw.p, 1e-6f, 1e7f, nh, nkvh, hd, rot, pos, dsel.p,
                                  static_cast<int>(sel_i32.size()), dkc.p, dvc.p, dq_sc.p, dg_sc.p, dout.p, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      CHECK(max_abs_diff(o_cpu, dout.to_host()) < 2e-4f);
    }
  }

  // 5. Top-10 Softmax router + shared expert gate add
  {
    const auto rlog = rand_f32(rng, 512, 1.5f);
    const auto cpu_ch = route_top_k_softmax(rlog, 10, 1.0f);
    DevVec<float> drlog(rlog), dw(10);
    DevVec<int32_t> dexp(10);
    route_top_k_softmax_f32_cuda(drlog.p, 512, 10, 1.0f, dexp.p, dw.p, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto gexp = dexp.to_host();
    const auto gw = dw.to_host();
    for (int k = 0; k < 10; ++k) {
      CHECK(gexp[k] == cpu_ch[k].expert);
      CHECK(std::fabs(gw[k] - cpu_ch[k].weight) < 1e-6f);
    }
  }

  std::printf("PASS test_hc_ple_gdn_qsa_moe\n");
}

void test_qsa_select_top_k_gpu(std::mt19937& rng, cudaStream_t stream) {
  auto cpu_qsa_select = [](const std::vector<float>& bscores, int cr, int pos, int width) {
    const int n_kv = pos + 1;
    if (n_kv <= width) {
      std::vector<std::int32_t> all(static_cast<std::size_t>(n_kv));
      std::iota(all.begin(), all.end(), 0);
      return all;
    }
    const int n_blocks = n_kv / cr;
    const int tail_start = n_blocks * cr;
    std::vector<std::pair<float, int>> scored;
    scored.reserve(static_cast<std::size_t>(n_kv));
    for (int p = 0; p < n_kv; ++p) {
      const float sc = (p >= tail_start) ? 1e9f : bscores[static_cast<std::size_t>(p / cr)];
      scored.emplace_back(sc, p);
    }
    std::stable_sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
      if (a.first != b.first) return a.first > b.first;
      return a.second < b.second;
    });
    std::vector<std::int32_t> sel(static_cast<std::size_t>(width));
    for (int i = 0; i < width; ++i) sel[static_cast<std::size_t>(i)] = scored[static_cast<std::size_t>(i)].second;
    std::sort(sel.begin(), sel.end());
    return sel;
  };

  auto check_case = [&](const std::vector<float>& bscores, int cr, int pos, int width) {
    const int n_blocks = (pos + 1) / cr;
    const auto cpu_sel = cpu_qsa_select(bscores, cr, pos, width);
    DevVec<float> d_scores(bscores);
    DevVec<std::int32_t> d_sel(cpu_sel.size());
    qsa_select_top_k_positions_cuda(d_scores.p, n_blocks, cr, pos, width, d_sel.p, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto gpu_sel = d_sel.to_host();
    CHECK(gpu_sel == cpu_sel);
  };

  // 1. Dense fallback + varied tail_len (0..3) and rem % cr (0..3)
  {
    const std::vector<std::tuple<int, int, int>> cases = {
        {4, 7, 11},    // dense
        {4, 13, 11},   // n_blocks=3, tail=2, rem=9 (rem%4=1)
        {4, 14, 11},   // n_blocks=3, tail=3, rem=8 (rem%4=0)
        {4, 15, 11},   // n_blocks=4, tail=0, rem=11 (rem%4=3)
        {4, 16, 11},   // n_blocks=4, tail=1, rem=10 (rem%4=2)
        {4, 65, 21},   // n_blocks=16, tail=2, rem=19 (rem%4=3)
        {4, 1025, 67}, // n_blocks=256, tail=2, rem=65 (rem%4=1)
        {4, 1029, 71}, // n_blocks=257, tail=2, rem=69 (crosses 256-block chunk boundary!)
    };
    for (const auto& [cr, pos, width] : cases) {
      const int nb = (pos + 1) / cr;
      auto scores = rand_f32(rng, static_cast<std::size_t>(std::max(1, nb)), 5.0f);
      check_case(scores, cr, pos, width);
    }
  }

  // 2. Heavy ties across multiple 256-block scan tiles including -0.0f vs +0.0f and negative values!
  {
    const int cr = 4;
    const int pos = 1201;  // n_blocks=300, tail=2
    const int nb = (pos + 1) / cr;
    std::vector<float> scores(static_cast<std::size_t>(nb));
    std::uniform_int_distribution<int> d_val(0, 3);
    for (int b = 0; b < nb; ++b) {
      const int v = d_val(rng);
      scores[static_cast<std::size_t>(b)] = (v == 0) ? -2.5f : (v == 1 ? -0.0f : (v == 2 ? 0.0f : 3.25f));
    }
    for (int width : {15, 16, 17, 18, 255, 256, 257, 258, 601}) {
      check_case(scores, cr, pos, width);
    }
    // All equal negative scores
    std::vector<float> all_neg(static_cast<std::size_t>(nb), -7.5f);
    for (int width : {11, 12, 13, 14}) {
      check_case(all_neg, cr, pos, width);
    }
  }

  // 3. Production 64K scale (n_blocks = 16384, width = 2051) with mixed random + injected ties!
  {
    const int cr = 4;
    const int pos = 65535;
    const int nb = (pos + 1) / cr;
    auto scores = rand_f32(rng, static_cast<std::size_t>(nb), 10.0f);
    // Inject deliberate ties near the top-K boundary
    for (int b = 0; b < nb; b += 37) scores[static_cast<std::size_t>(b)] = 12.5f;
    check_case(scores, cr, pos, 2051);
    check_case(scores, cr, 65534, 2051);  // tail_len=3, rem=2048
    check_case(scores, cr, 65533, 2051);  // tail_len=2, rem=2049 (rem%4=1)
  }

  std::printf("PASS test_qsa_select_top_k_gpu (bit-exact vs CPU stable_sort up to 64K)\n");
}

void test_bf16_kv_and_long_rope(std::mt19937& rng, cudaStream_t stream) {
  // Part A: BF16 KV + BF16 idx_k attention vs FP32 reference across 16 tokens (dense -> sparse QSA)
  {
    const int nh = 4, nkvh = 2, hd = 32, rot = 16, idx_h = 2, idx_d = 32, cr = 4, topk = 8, max_ctx = 32;
    const auto qnw = rand_f32(rng, hd, 1.0f), knw = rand_f32(rng, hd, 1.0f), iqnw = rand_f32(rng, idx_d, 1.0f),
               iknw = rand_f32(rng, idx_d, 1.0f);
    std::vector<float> k_cpu, v_cpu, ik_cpu;
    DevVec<float> dqnw(qnw), dknw(knw), diqnw(iqnw), diknw(iknw);
    DevVec<__nv_bfloat16> dkc_bf16(max_ctx * nkvh * hd), dvc_bf16(max_ctx * nkvh * hd), dikc_bf16(max_ctx * idx_d);
    DevVec<float> dikc_f32(max_ctx * idx_d);
    DevVec<float> dq_sc(nh * hd), dg_sc(nh * hd), dout(nh * hd), dscores_bf16(max_ctx), dscores_f32(max_ctx);
    DevVec<std::int32_t> dsel_gpu(topk + cr - 1);

    float max_attn_diff = 0.0f;
    float max_score_rel = 0.0f;
    for (int pos = 0; pos < 16; ++pos) {
      const auto qg = rand_f32(rng, nh * 2 * hd), kr = rand_f32(rng, nkvh * hd), vr = rand_f32(rng, nkvh * hd);
      const auto iq = rand_f32(rng, idx_h * idx_d), ik = rand_f32(rng, idx_d);
      const auto sel = qsa_select_positions_f32(iq, ik, iqnw, iknw, 1e-6f, 1e7f, rot, idx_h, idx_d, cr, topk, pos, ik_cpu);
      std::vector<float> o_cpu(nh * hd);
      full_attn_qsa_step_f32(qg, kr, vr, qnw, knw, 1e-6f, 1e7f, nh, nkvh, hd, rot, pos, sel, k_cpu, v_cpu, o_cpu);

      DevVec<float> dqg(qg), dkr(kr), dvr(vr), diq(iq), dik(ik);
      const int n_blocks = (pos + 1) / cr;
      qsa_indexer_append_and_score_f32_cuda(diq.p, dik.p, diqnw.p, diknw.p, 1e-6f, 1e7f, rot, idx_h, idx_d, cr, pos,
                                           dikc_f32.p, n_blocks > 0 ? dscores_f32.p : nullptr, stream);
      qsa_indexer_append_and_score_bf16_cuda(diq.p, dik.p, diqnw.p, diknw.p, 1e-6f, 1e7f, rot, idx_h, idx_d, cr, pos,
                                            dikc_bf16.p, n_blocks > 0 ? dscores_bf16.p : nullptr, stream);

      // Verify BF16 attention with identical selected positions against FP32 CPU reference
      std::vector<std::int32_t> sel_i32(sel.begin(), sel.end());
      DevVec<std::int32_t> dsel(sel_i32);
      full_attn_qsa_step_bf16_cuda(dqg.p, dkr.p, dvr.p, dqnw.p, dknw.p, 1e-6f, 1e7f, nh, nkvh, hd, rot, pos, dsel.p,
                                   static_cast<int>(sel_i32.size()), dkc_bf16.p, dvc_bf16.p, dq_sc.p, dg_sc.p, dout.p,
                                   stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      max_attn_diff = std::max(max_attn_diff, max_abs_diff(o_cpu, dout.to_host()));

      // Also verify full zero-sync GPU path (BF16 idx_k -> GPU top-K -> BF16 KV attention) produces finite results
      if (pos + 1 > topk + cr - 1) {
        qsa_select_top_k_positions_cuda(dscores_bf16.p, n_blocks, cr, pos, topk + cr - 1, dsel_gpu.p, stream);
        full_attn_qsa_step_bf16_cuda(dqg.p, dkr.p, dvr.p, dqnw.p, dknw.p, 1e-6f, 1e7f, nh, nkvh, hd, rot, pos,
                                     dsel_gpu.p, topk + cr - 1, dkc_bf16.p, dvc_bf16.p, dq_sc.p, dg_sc.p, dout.p,
                                     stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (float v : dout.to_host()) CHECK(std::isfinite(v));
      }

      if (n_blocks > 0) {
        const auto s32 = dscores_f32.to_host();
        const auto sb16 = dscores_bf16.to_host();
        float smax = 1.0f;
        for (int b = 0; b < n_blocks; ++b) smax = std::max(smax, std::fabs(s32[static_cast<std::size_t>(b)]));
        for (int b = 0; b < n_blocks; ++b) {
          max_score_rel = std::max(max_score_rel,
                                   std::fabs(s32[static_cast<std::size_t>(b)] - sb16[static_cast<std::size_t>(b)]) / smax);
        }
      }
    }
    std::printf("  BF16 KV attn max_abs=%.3e idx_score_rel=%.3e\n", max_attn_diff, max_score_rel);
    CHECK(max_attn_diff < 1e-2f);
    CHECK(max_score_rel < 2e-2f);
  }

  // Part B: FP64 mod-2*pi RoPE accuracy at rope_pos = 5,000,000+ (verifies optional rope_pos override & no FP32 collapse)
  {
    const int nh = 2, nkvh = 1, hd = 32, rot = 16;
    const float eps = 1e-6f, theta = 1e7f;
    const std::int64_t base_rope_pos = 5000000ll;
    const auto qnw = rand_f32(rng, hd, 1.0f), knw = rand_f32(rng, hd, 1.0f);
    DevVec<float> dqnw(qnw), dknw(knw), dq_sc(nh * hd), dg_sc(nh * hd), dout(nh * hd);
    DevVec<__nv_bfloat16> dkc(4 * nkvh * hd), dvc(4 * nkvh * hd);

    auto apply_rope_fp64_cpu = [&](std::vector<float>& v, int n_heads, std::int64_t rpos) {
      constexpr double kTwoPi = 6.283185307179586476925286766559;
      const int half = rot / 2;
      for (int h = 0; h < n_heads; ++h) {
        float* ptr = v.data() + static_cast<std::size_t>(h) * hd;
        for (int j = 0; j < half; ++j) {
          const double exp_v = -2.0 * double(j) / double(rot);
          const double angle = std::fmod(double(rpos) * std::pow(double(theta), exp_v), kTwoPi);
          const float c = static_cast<float>(std::cos(angle));
          const float s = static_cast<float>(std::sin(angle));
          const float x0 = ptr[j], x1 = ptr[j + half];
          ptr[j] = x0 * c - x1 * s;
          ptr[j + half] = x1 * c + x0 * s;
        }
      }
    };

    std::vector<std::vector<float>> k_hist, v_hist;
    for (int t = 0; t < 3; ++t) {
      const auto qg = rand_f32(rng, nh * 2 * hd), kr = rand_f32(rng, nkvh * hd), vr = rand_f32(rng, nkvh * hd);
      DevVec<float> dqg(qg), dkr(kr), dvr(vr);
      full_attn_qsa_step_bf16_cuda(dqg.p, dkr.p, dvr.p, dqnw.p, dknw.p, eps, theta, nh, nkvh, hd, rot, t, nullptr, 0,
                                   dkc.p, dvc.p, dq_sc.p, dg_sc.p, dout.p, stream, base_rope_pos + t);
      CUDA_CHECK(cudaStreamSynchronize(stream));

      // CPU FP64-reduced reference
      std::vector<float> q(nh * hd), g(nh * hd), k(nkvh * hd);
      for (int h = 0; h < nh; ++h) {
        std::copy_n(qg.data() + h * 2 * hd, hd, q.data() + h * hd);
        std::copy_n(qg.data() + h * 2 * hd + hd, hd, g.data() + h * hd);
        auto qs = std::span<float>(q.data() + h * hd, hd);
        rmsnorm_f32(qs, qnw, eps, qs);
      }
      rmsnorm_f32(kr, knw, eps, k);
      apply_rope_fp64_cpu(q, nh, base_rope_pos + t);
      apply_rope_fp64_cpu(k, nkvh, base_rope_pos + t);
      k_hist.push_back(k);
      v_hist.push_back(vr);

      std::vector<float> o_cpu(nh * hd, 0.0f);
      const float sc = 1.0f / std::sqrt(float(hd));
      for (int h = 0; h < nh; ++h) {
        std::vector<double> scores(static_cast<std::size_t>(t + 1));
        double mx = -1e30;
        for (int p = 0; p <= t; ++p) {
          double dot = 0.0;
          for (int d = 0; d < hd; ++d) dot += double(q[h * hd + d]) * double(k_hist[p][d]);
          scores[p] = dot * sc;
          mx = std::max(mx, scores[p]);
        }
        double denom = 0.0;
        for (double& s : scores) {
          s = std::exp(s - mx);
          denom += s;
        }
        for (int d = 0; d < hd; ++d) {
          double acc = 0.0;
          for (int p = 0; p <= t; ++p) acc += (scores[p] / denom) * double(v_hist[p][d]);
          const float sig = 1.0f / (1.0f + std::exp(-g[h * hd + d]));
          o_cpu[h * hd + d] = static_cast<float>(acc) * sig;
        }
      }
      CHECK(max_abs_diff(o_cpu, dout.to_host()) < 1e-2f);
    }
  }
  std::printf("PASS test_bf16_kv_and_long_rope (BF16 KV/idx_k + 5M FP64-fmod RoPE verified)\n");
}

void test_batched_prefill_kernels_parity(std::mt19937& rng, cudaStream_t stream) {
  for (int M : {17, 64}) {
    // 1. Batched linear kernels (GGML F32/BF16, FP8, Elastic NVFP4/ATLAS3/ATLAS2)
    {
      const int out_f = 48, in_f = 128;
      const auto x = rand_f32(rng, static_cast<std::size_t>(M) * in_f, 0.3f);
      const auto w = rand_f32(rng, static_cast<std::size_t>(out_f) * in_f, 0.2f);
      DevVec<float> dx(x), dw(w), dy_batched(M * out_f), dy_seq(M * out_f);
      ggml_linear_f32_cuda(0, dw.p, dx.p, dy_batched.p, M, out_f, in_f, stream);
      for (int t = 0; t < M; ++t) {
        ggml_linear_f32_cuda(0, dw.p, dx.p + t * in_f, dy_seq.p + t * out_f, 1, out_f, in_f, stream);
      }
      CUDA_CHECK(cudaStreamSynchronize(stream));
      CHECK(max_abs_diff(dy_seq.to_host(), dy_batched.to_host()) < 1e-6f);

      std::uniform_int_distribution<int> bd(0, 255);
      std::vector<std::uint8_t> w_fp8(static_cast<std::size_t>(out_f) * in_f);
      for (auto& b : w_fp8) {
        b = static_cast<std::uint8_t>(bd(rng));
        if (b == 0x7fu || b == 0xffu) b = 0x38u;
      }
      DevVec<std::uint8_t> dw8(w_fp8);
      fp8_linear_f32_cuda(dw8.p, 0.05f, dx.p, dy_batched.p, M, out_f, in_f, stream);
      for (int t = 0; t < M; ++t) {
        fp8_linear_f32_cuda(dw8.p, 0.05f, dx.p + t * in_f, dy_seq.p + t * out_f, 1, out_f, in_f, stream);
      }
      CUDA_CHECK(cudaStreamSynchronize(stream));
      CHECK(max_abs_diff(dy_seq.to_host(), dy_batched.to_host()) < 1e-6f);
    }

    // 2. Batched HC ops (repeat, grouped_rmsnorm, silu_scale, gate_collapse, combine)
    {
      const int hc = 4, H = 64, hc_dim = hc * H;
      const auto emb = rand_f32(rng, static_cast<std::size_t>(M) * H);
      const auto wn = rand_f32(rng, hc_dim, 1.0f);
      const auto gate = rand_f32(rng, static_cast<std::size_t>(M) * hc_dim);
      const auto bo = rand_f32(rng, static_cast<std::size_t>(M) * H);
      const auto inj = rand_f32(rng, static_cast<std::size_t>(M) * hc);
      DevVec<float> demb(emb), dwn(wn), dgate(gate), dbo(bo), dinj(inj);
      DevVec<float> dr_b(M * hc_dim), dr_s(M * hc_dim), dxn_b(M * hc_dim), dxn_s(M * hc_dim);
      DevVec<float> dm_b(M * H), dm_s(M * H), dc_b(M * hc_dim), dc_s(M * hc_dim);

      hc_init_repeat_batched_f32_cuda(demb.p, dr_b.p, M, hc, H, stream);
      grouped_rmsnorm_batched_f32_cuda(dr_b.p, dwn.p, dxn_b.p, M, hc, H, 1e-6f, stream);
      hc_gate_collapse_batched_f32_cuda(dxn_b.p, dgate.p, dm_b.p, M, hc, H, stream);
      hc_combine_batched_f32_cuda(dr_b.p, dbo.p, dinj.p, dc_b.p, M, hc, H, stream);

      for (int t = 0; t < M; ++t) {
        hc_init_repeat_f32_cuda(demb.p + t * H, dr_s.p + t * hc_dim, hc, H, stream);
        grouped_rmsnorm_f32_cuda(dr_s.p + t * hc_dim, dwn.p, dxn_s.p + t * hc_dim, hc, H, 1e-6f, stream);
        hc_gate_collapse_f32_cuda(dxn_s.p + t * hc_dim, dgate.p + t * hc_dim, dm_s.p + t * H, hc, H, stream);
        hc_combine_f32_cuda(dr_s.p + t * hc_dim, dbo.p + t * H, dinj.p + t * hc, dc_s.p + t * hc_dim, hc, H, stream);
      }
      CUDA_CHECK(cudaStreamSynchronize(stream));
      CHECK(max_abs_diff(dr_s.to_host(), dr_b.to_host()) < 1e-6f);
      CHECK(max_abs_diff(dxn_s.to_host(), dxn_b.to_host()) < 1e-6f);
      CHECK(max_abs_diff(dm_s.to_host(), dm_b.to_host()) < 1e-6f);
      CHECK(max_abs_diff(dc_s.to_host(), dc_b.to_host()) < 1e-6f);
    }

    // 3. Batched PLE gate_value + dilated causal conv1d residual (output AND final state parity!)
    {
      const int hc = 2, H = 32, hc_dim = hc * H, kern = 4, dil = 3, hist = (kern - 1) * dil;
      const auto hin = rand_f32(rng, static_cast<std::size_t>(M) * hc_dim);
      const auto key = rand_f32(rng, static_cast<std::size_t>(M) * hc_dim);
      const auto qry = rand_f32(rng, static_cast<std::size_t>(M) * hc_dim);
      const auto val = rand_f32(rng, static_cast<std::size_t>(M) * H);
      const auto norm = rand_f32(rng, static_cast<std::size_t>(M) * hc_dim);
      const auto wconv = rand_f32(rng, hc_dim * kern);
      const auto init_st = rand_f32(rng, hist * hc_dim);  // non-zero initial conv history!

      DevVec<float> dhin(hin), dkey(key), dqry(qry), dval(val), dnorm(norm), dwconv(wconv);
      DevVec<float> dst_b(init_st), dst_s(init_st);
      DevVec<float> dg_b(M * hc_dim), dg_s(M * hc_dim), do_b(M * hc_dim), do_s(M * hc_dim);

      ple_gate_value_batched_f32_cuda(dkey.p, dqry.p, dval.p, dg_b.p, M, hc, H, stream);
      ple_conv_residual_prefill_f32_cuda(dhin.p, dg_b.p, dnorm.p, dwconv.p, dst_b.p, do_b.p, M, hc_dim, kern, dil,
                                         stream);

      for (int t = 0; t < M; ++t) {
        ple_gate_value_f32_cuda(dkey.p + t * hc_dim, dqry.p + t * hc_dim, dval.p + t * H, dg_s.p + t * hc_dim, hc, H,
                                stream);
        ple_conv_residual_step_f32_cuda(dhin.p + t * hc_dim, dg_s.p + t * hc_dim, dnorm.p + t * hc_dim, dwconv.p,
                                        dst_s.p, do_s.p + t * hc_dim, hc_dim, kern, dil, stream);
      }
      CUDA_CHECK(cudaStreamSynchronize(stream));
      CHECK(max_abs_diff(dg_s.to_host(), dg_b.to_host()) < 1e-6f);
      CHECK(max_abs_diff(do_s.to_host(), do_b.to_host()) < 1e-6f);
      CHECK(max_abs_diff(dst_s.to_host(), dst_b.to_host()) < 1e-6f);
    }

    // 4. Batched GDN prefill vs M sequential single-token steps (output + conv_state + recurrent_state!)
    {
      const int kh = 4, vh = 8, hd = 32, ck = 4;
      const int conv_dim = 2 * kh * hd + vh * hd;
      const int v_dim = vh * hd;
      const auto qkv = rand_f32(rng, static_cast<std::size_t>(M) * conv_dim);
      const auto z = rand_f32(rng, static_cast<std::size_t>(M) * v_dim);
      const auto al = rand_f32(rng, static_cast<std::size_t>(M) * vh);
      const auto be = rand_f32(rng, static_cast<std::size_t>(M) * vh);
      const auto wconv = rand_f32(rng, conv_dim * ck);
      const auto dtb = rand_f32(rng, vh);
      const auto nw = rand_f32(rng, hd, 1.0f);
      std::vector<float> ssm_a(vh, -0.5f);
      const auto cst0 = rand_f32(rng, ck * conv_dim, 0.1f);
      const auto rst0 = rand_f32(rng, vh * hd * hd, 0.05f);

      DevVec<float> dqkv(qkv), dz(z), dal(al), dbe(be), dwconv(wconv), ddtb(dtb), da(ssm_a), dnw(nw);
      DevVec<float> dcst_b(cst0), drst_b(rst0), dtmp_b(M * conv_dim), dout_b(M * v_dim);
      DevVec<float> dcst_s(cst0), drst_s(rst0), dtmp_s(conv_dim), dout_s(M * v_dim);

      gdn_prefill_sigmoid_f32_cuda(dqkv.p, dz.p, dal.p, dbe.p, dwconv.p, ddtb.p, da.p, dnw.p, 1e-6f, M, ck, kh, vh, hd,
                                   dcst_b.p, drst_b.p, dtmp_b.p, dout_b.p, stream);
      for (int t = 0; t < M; ++t) {
        gdn_step_sigmoid_f32_cuda(dqkv.p + t * conv_dim, dz.p + t * v_dim, dal.p + t * vh, dbe.p + t * vh, dwconv.p,
                                  ddtb.p, da.p, dnw.p, 1e-6f, ck, kh, vh, hd, dcst_s.p, drst_s.p, dtmp_s.p,
                                  dout_s.p + t * v_dim, stream);
      }
      CUDA_CHECK(cudaStreamSynchronize(stream));
      CHECK(max_abs_diff(dout_s.to_host(), dout_b.to_host()) < 1e-5f);
      CHECK(max_abs_diff(dcst_s.to_host(), dcst_b.to_host()) < 1e-6f);
      CHECK(max_abs_diff(drst_s.to_host(), drst_b.to_host()) < 1e-5f);
    }

    // 5. Batched FullAttn + QSA prefill (BOTH FP32 KV and BF16 KV!) crossing dense->sparse inside the chunk
    {
      const int nh = 4, nkvh = 2, hd = 32, rot = 16, idx_h = 2, idx_d = 32, cr = 4, topk = 8;
      const int sparse_w = topk + cr - 1;  // 11 < M (both 17 and 64 straddle dense->sparse!)
      const int max_ctx = M + 4;
      const auto qnw = rand_f32(rng, hd, 1.0f), knw = rand_f32(rng, hd, 1.0f);
      const auto iqnw = rand_f32(rng, idx_d, 1.0f), iknw = rand_f32(rng, idx_d, 1.0f);
      const auto qg = rand_f32(rng, static_cast<std::size_t>(M) * nh * 2 * hd);
      const auto kr = rand_f32(rng, static_cast<std::size_t>(M) * nkvh * hd);
      const auto vr = rand_f32(rng, static_cast<std::size_t>(M) * nkvh * hd);
      const auto iq = rand_f32(rng, static_cast<std::size_t>(M) * idx_h * idx_d);
      const auto ik = rand_f32(rng, static_cast<std::size_t>(M) * idx_d);

      DevVec<float> dqnw(qnw), dknw(knw), diqnw(iqnw), diknw(iknw), dqg(qg), dkr(kr), dvr(vr), diq(iq), dik(ik);
      DevVec<float> dq_sc(M * nh * hd), dg_sc(M * nh * hd), dbscores(max_ctx);
      DevVec<std::int32_t> dsel_tab(M * sparse_w), dsel_one(sparse_w);

      // 5a. FP32 KV + idx_k prefill vs sequential
      {
        DevVec<float> dkc_b(max_ctx * nkvh * hd), dvc_b(max_ctx * nkvh * hd), dikc_b(max_ctx * idx_d);
        DevVec<float> dkc_s(max_ctx * nkvh * hd), dvc_s(max_ctx * nkvh * hd), dikc_s(max_ctx * idx_d);
        DevVec<float> dout_b(M * nh * hd), dout_s(M * nh * hd);

        qsa_indexer_prefill_select_f32_cuda(diq.p, dik.p, diqnw.p, diknw.p, 1e-6f, 1e7f, rot, idx_h, idx_d, cr, topk, M,
                                            0, dikc_b.p, dbscores.p, dsel_tab.p, sparse_w, stream);
        full_attn_qsa_prefill_f32_cuda(dqg.p, dkr.p, dvr.p, dqnw.p, dknw.p, 1e-6f, 1e7f, nh, nkvh, hd, rot, M, 0,
                                       dsel_tab.p, sparse_w, sparse_w, dkc_b.p, dvc_b.p, dq_sc.p, dg_sc.p, dout_b.p,
                                       stream);
        for (int t = 0; t < M; ++t) {
          const bool sp = (t + 1 > sparse_w);
          qsa_indexer_append_and_score_f32_cuda(diq.p + t * idx_h * idx_d, dik.p + t * idx_d, diqnw.p, diknw.p, 1e-6f,
                                               1e7f, rot, idx_h, idx_d, cr, t, dikc_s.p, sp ? dbscores.p : nullptr,
                                               stream);
          if (sp) {
            qsa_select_top_k_positions_cuda(dbscores.p, (t + 1) / cr, cr, t, sparse_w, dsel_one.p, stream);
          }
          full_attn_qsa_step_f32_cuda(dqg.p + t * nh * 2 * hd, dkr.p + t * nkvh * hd, dvr.p + t * nkvh * hd, dqnw.p,
                                      dknw.p, 1e-6f, 1e7f, nh, nkvh, hd, rot, t, sp ? dsel_one.p : nullptr,
                                      sp ? sparse_w : 0, dkc_s.p, dvc_s.p, dq_sc.p, dg_sc.p, dout_s.p + t * nh * hd,
                                      stream);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CHECK(max_abs_diff(dout_s.to_host(), dout_b.to_host()) < 1e-6f);
      }

      // 5b. BF16 KV + idx_k prefill vs sequential
      {
        DevVec<__nv_bfloat16> dkc_b(max_ctx * nkvh * hd), dvc_b(max_ctx * nkvh * hd), dikc_b(max_ctx * idx_d);
        DevVec<__nv_bfloat16> dkc_s(max_ctx * nkvh * hd), dvc_s(max_ctx * nkvh * hd), dikc_s(max_ctx * idx_d);
        DevVec<float> dout_b(M * nh * hd), dout_s(M * nh * hd);

        qsa_indexer_prefill_select_bf16_cuda(diq.p, dik.p, diqnw.p, diknw.p, 1e-6f, 1e7f, rot, idx_h, idx_d, cr, topk,
                                             M, 0, dikc_b.p, dbscores.p, dsel_tab.p, sparse_w, stream);
        full_attn_qsa_prefill_bf16_cuda(dqg.p, dkr.p, dvr.p, dqnw.p, dknw.p, 1e-6f, 1e7f, nh, nkvh, hd, rot, M, 0,
                                        dsel_tab.p, sparse_w, sparse_w, dkc_b.p, dvc_b.p, dq_sc.p, dg_sc.p, dout_b.p,
                                        stream);
        for (int t = 0; t < M; ++t) {
          const bool sp = (t + 1 > sparse_w);
          qsa_indexer_append_and_score_bf16_cuda(diq.p + t * idx_h * idx_d, dik.p + t * idx_d, diqnw.p, diknw.p, 1e-6f,
                                                1e7f, rot, idx_h, idx_d, cr, t, dikc_s.p, sp ? dbscores.p : nullptr,
                                                stream);
          if (sp) {
            qsa_select_top_k_positions_cuda(dbscores.p, (t + 1) / cr, cr, t, sparse_w, dsel_one.p, stream);
          }
          full_attn_qsa_step_bf16_cuda(dqg.p + t * nh * 2 * hd, dkr.p + t * nkvh * hd, dvr.p + t * nkvh * hd, dqnw.p,
                                       dknw.p, 1e-6f, 1e7f, nh, nkvh, hd, rot, t, sp ? dsel_one.p : nullptr,
                                       sp ? sparse_w : 0, dkc_s.p, dvc_s.p, dq_sc.p, dg_sc.p, dout_s.p + t * nh * hd,
                                       stream);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CHECK(max_abs_diff(dout_s.to_host(), dout_b.to_host()) < 1e-6f);
      }
    }

    // 6. Batched Router + Batched Fused Elastic MoE + Batched Shared Expert
    {
      const int E = 16, top_k = 4, H = 64, ff_e = 64;
      const auto rlog = rand_f32(rng, static_cast<std::size_t>(M) * E, 1.5f);
      const auto x = rand_f32(rng, static_cast<std::size_t>(M) * H, 0.3f);
      const auto sh_out = rand_f32(rng, static_cast<std::size_t>(M) * H, 0.3f);
      const auto sh_gw = rand_f32(rng, H, 0.3f);
      DevVec<float> drlog(rlog), dx(x), dsh_out(sh_out), dsh_gw(sh_gw);
      DevVec<std::int32_t> dexp_b(M * top_k), dexp_s(M * top_k);
      DevVec<float> dw_b(M * top_k), dw_s(M * top_k);

      route_top_k_softmax_batched_f32_cuda(drlog.p, M, E, top_k, 1.0f, dexp_b.p, dw_b.p, stream);
      for (int t = 0; t < M; ++t) {
        route_top_k_softmax_f32_cuda(drlog.p + t * E, E, top_k, 1.0f, dexp_s.p + t * top_k, dw_s.p + t * top_k, stream);
      }
      CUDA_CHECK(cudaStreamSynchronize(stream));
      CHECK(dexp_b.to_host() == dexp_s.to_host());
      CHECK(max_abs_diff(dw_s.to_host(), dw_b.to_host()) < 1e-6f);

      std::uniform_int_distribution<int> bd(0, 255), de(2, 9), dm(0, 7);
      auto rand_u8 = [&](std::size_t n) {
        std::vector<std::uint8_t> v(n);
        for (auto& b : v) b = static_cast<std::uint8_t>(bd(rng));
        return v;
      };
      auto rand_e4m3 = [&](std::size_t n) {
        std::vector<std::uint8_t> v(n);
        for (auto& b : v) b = static_cast<std::uint8_t>((de(rng) << 3) | dm(rng));
        return v;
      };
      // Test mixed formats (NVFP4 gate, ATLAS2 up, ATLAS3 down)
      const std::size_t gc_s = static_cast<std::size_t>(ff_e) * (H / 2);
      const std::size_t gs_s = static_cast<std::size_t>(ff_e) * (H / 16);
      const std::size_t uc_s = static_cast<std::size_t>(ff_e) * (H / 4);
      const std::size_t us_s = static_cast<std::size_t>(ff_e) * (H / 16);
      const std::size_t dc_s = static_cast<std::size_t>(H) * (ff_e * 3 / 8);
      const std::size_t ds_s = static_cast<std::size_t>(H) * (ff_e / 16);
      DevVec<std::uint8_t> dgc(rand_u8(E * gc_s)), dgs(rand_e4m3(E * gs_s));
      DevVec<std::uint8_t> duc(rand_u8(E * uc_s)), dus(rand_e4m3(E * us_s));
      DevVec<std::uint8_t> ddc(rand_u8(E * dc_s)), dds(rand_e4m3(E * ds_s));
      std::vector<float> s2(E, 0.05f);
      DevVec<float> ds2(s2), dact_b(M * top_k * ff_e), dact_s(top_k * ff_e), dout_b(M * H), dout_s(M * H);

      elastic_moe_gate_up_swiglu_topk_batched_f32_cuda(ElasticWeightFormat::Nvfp4, dgc.p, dgs.p, ds2.p, gc_s, gs_s,
                                                       ElasticWeightFormat::Atlas2, duc.p, dus.p, ds2.p, uc_s, us_s,
                                                       dexp_b.p, dx.p, dact_b.p, M, top_k, E, ff_e, H, stream);
      elastic_moe_down_reduce_topk_batched_f32_cuda(ElasticWeightFormat::Atlas3, ddc.p, dds.p, ds2.p, dc_s, ds_s,
                                                    dexp_b.p, dw_b.p, dact_b.p, dout_b.p, M, top_k, E, H, ff_e, stream);
      shared_expert_gate_add_batched_f32_cuda(dout_b.p, dsh_out.p, dsh_gw.p, dx.p, M, H, stream);

      for (int t = 0; t < M; ++t) {
        elastic_moe_gate_up_swiglu_topk_f32_cuda(ElasticWeightFormat::Nvfp4, dgc.p, dgs.p, ds2.p, gc_s, gs_s,
                                                 ElasticWeightFormat::Atlas2, duc.p, dus.p, ds2.p, uc_s, us_s,
                                                 dexp_s.p + t * top_k, dx.p + t * H, dact_s.p, top_k, E, ff_e, H,
                                                 stream);
        elastic_moe_down_reduce_topk_f32_cuda(ElasticWeightFormat::Atlas3, ddc.p, dds.p, ds2.p, dc_s, ds_s,
                                              dexp_s.p + t * top_k, dw_s.p + t * top_k, dact_s.p, dout_s.p + t * H,
                                              top_k, E, H, ff_e, stream);
        shared_expert_gate_add_f32_cuda(dout_s.p + t * H, dsh_out.p + t * H, dsh_gw.p, dx.p + t * H, H, stream);
      }
      CUDA_CHECK(cudaStreamSynchronize(stream));
      CHECK(max_abs_diff(dout_s.to_host(), dout_b.to_host()) < 1e-6f);
    }
  }
  std::printf("PASS test_batched_prefill_kernels_parity (M=17 and M=64 vs M=1 sequential)\n");
}

std::uint16_t f32_to_bf16_rne_cpu(float x) noexcept {
  std::uint32_t u = std::bit_cast<std::uint32_t>(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
  const std::uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return static_cast<std::uint16_t>(u >> 16);
}

float bf16_to_f32_cpu(std::uint16_t h) noexcept {
  return std::bit_cast<float>(static_cast<std::uint32_t>(h) << 16);
}

float decode_e4m3fn_cpu(std::uint8_t bits) noexcept {
  const bool sign = (bits & 0x80u) != 0u;
  const std::uint32_t exp = (bits >> 3) & 0x0fu;
  const std::uint32_t mant = bits & 0x07u;
  if (exp == 15u && mant == 7u) return std::bit_cast<float>(0x7fc00000u);
  if (exp == 0u) {
    const float v = std::ldexp(static_cast<float>(mant), -9);
    return sign ? -v : v;
  }
  const std::uint32_t u = (sign ? 0x80000000u : 0u) | ((120u + exp) << 23) | (mant << 20);
  return std::bit_cast<float>(u);
}

void test_tc_bf16_dequant_lt_parity(std::mt19937& rng, cudaStream_t stream) {
  // 1. Exact RNE F32 <-> BF16 conversion roundtrip (including non-multiple-of-4 tail)
  {
    const auto vals = rand_f32(rng, 1027, 2.5f);
    DevVec<float> df(vals), dr(vals.size());
    DevVec<__nv_bfloat16> db(vals.size());
    qwen4exp_f32_to_bf16_cuda(df.p, db.p, vals.size(), stream);
    qwen4exp_bf16_to_f32_cuda(db.p, dr.p, vals.size(), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<std::uint16_t> hb(vals.size());
    CUDA_CHECK(cudaMemcpy(hb.data(), db.p, hb.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));
    const auto hr = dr.to_host();
    for (std::size_t i = 0; i < vals.size(); ++i) {
      const std::uint16_t expected_b = f32_to_bf16_rne_cpu(vals[i]);
      CHECK(hb[i] == expected_b);
      CHECK(std::bit_cast<std::uint32_t>(hr[i]) == std::bit_cast<std::uint32_t>(bf16_to_f32_cpu(expected_b)));
    }
  }

  // 2. Unaligned scalar fallback check on FP8 -> BF16 dequant (out_f=7, in_f=19)
  {
    std::uniform_int_distribution<int> bd(0, 255);
    constexpr int kOut = 7, kIn = 19;
    std::vector<std::uint8_t> w8(kOut * kIn);
    for (auto& b : w8) {
      b = static_cast<std::uint8_t>(bd(rng));
      if (b == 0x7fu || b == 0xffu) b = 0x38u;
    }
    DevVec<std::uint8_t> dw8(w8);
    DevVec<__nv_bfloat16> dbf(w8.size());
    qwen4exp_dequant_fp8_to_bf16_cuda(dw8.p, kOut, kIn, dbf.p, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<std::uint16_t> hbf(w8.size());
    CUDA_CHECK(cudaMemcpy(hbf.data(), dbf.p, hbf.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < w8.size(); ++i) {
      CHECK(hbf[i] == f32_to_bf16_rne_cpu(decode_e4m3fn_cpu(w8[i])));
    }
  }

  // 3. TensorCore cuBLASLt 16-bit dequant parity vs exact FP32 linear (FP8 + NVFP4/ATLAS3/ATLAS2)
  //    FP16->FP32 runs on ALL GPUs (sm_70 Volta through sm_120a Blackwell); BF16->FP32 runs on sm_80+.
  constexpr int kM = 37, kOut = 96, kIn = 256;
  const auto x = rand_f32(rng, static_cast<std::size_t>(kM) * kIn, 0.35f);
  DevVec<float> dx(x), dy_ref(static_cast<std::size_t>(kM) * kOut), dy_tc(static_cast<std::size_t>(kM) * kOut);
  DevVec<__nv_bfloat16> dx_bf(x.size()), dw_bf(static_cast<std::size_t>(kOut) * kIn);
  DevVec<__half> dx_f16(x.size()), dw_f16(static_cast<std::size_t>(kOut) * kIn);
  qwen4exp_f32_to_bf16_cuda(dx.p, dx_bf.p, x.size(), stream);
  qwen4exp_f32_to_fp16_cuda(dx.p, dx_f16.p, x.size(), stream);

  Qwen4ExpLtGemm lt_gemm(std::size_t(8) << 20);
  const bool prefer_fp16 = lt_gemm.prefers_fp16();
  auto check_gemm_rel = [&](const char* dtype_tag, const char* label, float tol) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto yref = dy_ref.to_host();
    const auto ytc = dy_tc.to_host();
    float ref_max = 1e-6f;
    for (float v : yref) ref_max = std::max(ref_max, std::fabs(v));
    const float abs_d = max_abs_diff(yref, ytc);
    const float rel_d = abs_d / ref_max;
    std::printf("  TC %s-dequant %-6s (M=%d,N=%d,K=%d): max_abs=%.3e rel=%.4f\n", dtype_tag, label, kM, kOut, kIn,
                abs_d, rel_d);
    CHECK(rel_d < tol);
  };

  std::uniform_int_distribution<int> bd(0, 255), de(2, 9), dm(0, 7);

  // 3a. FP8
  {
    std::vector<std::uint8_t> w8(static_cast<std::size_t>(kOut) * kIn);
    for (auto& b : w8) {
      b = static_cast<std::uint8_t>(bd(rng));
      if (b == 0x7fu || b == 0xffu) b = 0x38u;
    }
    DevVec<std::uint8_t> dw8(w8);
    const float w_scale = 0.125f;
    qwen4exp_dequant_fp8_to_bf16_cuda(dw8.p, kOut, kIn, dw_bf.p, stream);
    qwen4exp_dequant_fp8_to_fp16_cuda(dw8.p, kOut, kIn, dw_f16.p, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<std::uint16_t> hbf(w8.size());
    CUDA_CHECK(cudaMemcpy(hbf.data(), dw_bf.p, hbf.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < w8.size(); ++i) {
      CHECK(hbf[i] == f32_to_bf16_rne_cpu(decode_e4m3fn_cpu(w8[i])));
    }
    fp8_linear_f32_cuda(dw8.p, w_scale, dx.p, dy_ref.p, kM, kOut, kIn, stream);
    CHECK(lt_gemm.try_run_fp16(dw_f16.p, dx_f16.p, dy_tc.p, kM, kOut, kIn, w_scale, stream));
    check_gemm_rel("FP16", "FP8", 5e-3f);
    if (!prefer_fp16) {
      CHECK(lt_gemm.try_run(dw_bf.p, dx_bf.p, dy_tc.p, kM, kOut, kIn, w_scale, stream));
      check_gemm_rel("BF16", "FP8", 1.5e-2f);
    } else if (lt_gemm.try_run(dw_bf.p, dx_bf.p, dy_tc.p, kM, kOut, kIn, w_scale, stream)) {
      check_gemm_rel("BF16", "FP8", 1.5e-2f);
    }
  }

  // 3b. Elastic NVFP4 / ATLAS3 / ATLAS2
  static constexpr float kE2M1Cpu[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                                         -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  static constexpr float kAtlas3Cpu[8] = {-2.0f, -1.25f, -0.703125f, -0.2265625f, 0.2265625f, 0.703125f, 1.25f, 2.0f};
  static constexpr float kAtlas2Cpu[4] = {-1.5f, -0.453125f, 0.453125f, 1.5f};

  std::vector<std::uint8_t> h_sc(static_cast<std::size_t>(kOut) * (kIn / 16));
  for (auto& b : h_sc) b = static_cast<std::uint8_t>((de(rng) << 3) | dm(rng));
  DevVec<std::uint8_t> d_sc(h_sc);
  const float factor = 0.25f;

  const std::tuple<ElasticWeightFormat, const char*, std::size_t> fmts[] = {
      {ElasticWeightFormat::Nvfp4, "NVFP4", static_cast<std::size_t>(kOut) * (kIn / 2)},
      {ElasticWeightFormat::Atlas3, "ATLAS3", static_cast<std::size_t>(kOut) * (kIn * 3 / 8)},
      {ElasticWeightFormat::Atlas2, "ATLAS2", static_cast<std::size_t>(kOut) * (kIn / 4)},
  };
  for (const auto& [fmt, label, code_bytes] : fmts) {
    std::vector<std::uint8_t> h_c(code_bytes);
    for (auto& b : h_c) b = static_cast<std::uint8_t>(bd(rng));
    DevVec<std::uint8_t> d_c(h_c);

    qwen4exp_dequant_elastic_to_bf16_cuda(fmt, d_c.p, d_sc.p, kOut, kIn, dw_bf.p, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<std::uint16_t> hbf(static_cast<std::size_t>(kOut) * kIn);
    CUDA_CHECK(cudaMemcpy(hbf.data(), dw_bf.p, hbf.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));

    const int nb = kIn / 16;
    for (int r = 0; r < kOut; ++r) {
      for (int b = 0; b < nb; ++b) {
        const float sc = decode_e4m3fn_cpu(h_sc[static_cast<std::size_t>(r) * nb + b]);
        float w16[16];
        if (fmt == ElasticWeightFormat::Nvfp4) {
          const std::uint8_t* p = h_c.data() + static_cast<std::size_t>(r) * (kIn / 2) + static_cast<std::size_t>(b) * 8;
          for (int i = 0; i < 8; ++i) {
            w16[2 * i] = kE2M1Cpu[p[i] & 0x0fu] * sc;
            w16[2 * i + 1] = kE2M1Cpu[p[i] >> 4] * sc;
          }
        } else if (fmt == ElasticWeightFormat::Atlas3) {
          const std::size_t row_b = static_cast<std::size_t>(kIn) * 3u / 8u;
          const int pair = b >> 1;
          const int half = b & 1;
          const std::uint8_t* blk = h_c.data() + static_cast<std::size_t>(r) * row_b + static_cast<std::size_t>(pair) * 12u;
          std::uint32_t lo = 0;
          std::uint16_t hi = 0;
          std::memcpy(&lo, blk + half * 4, 4);
          std::memcpy(&hi, blk + 8 + half * 2, 2);
          for (int i = 0; i < 16; ++i) {
            const std::uint32_t code = ((lo >> (2 * i)) & 3u) | (((hi >> i) & 1u) << 2);
            w16[i] = kAtlas3Cpu[code] * sc;
          }
        } else {
          const std::uint8_t* p = h_c.data() + static_cast<std::size_t>(r) * (kIn / 4) + static_cast<std::size_t>(b) * 4;
          std::uint32_t packed = 0;
          std::memcpy(&packed, p, 4);
          for (int i = 0; i < 16; ++i) {
            w16[i] = kAtlas2Cpu[(packed >> (2 * i)) & 3u] * sc;
          }
        }
        for (int i = 0; i < 16; ++i) {
          const std::size_t idx = static_cast<std::size_t>(r) * kIn + static_cast<std::size_t>(b) * 16 + i;
          CHECK(hbf[idx] == f32_to_bf16_rne_cpu(w16[i]));
        }
      }
    }

    qwen4exp_dequant_elastic_to_fp16_cuda(fmt, d_c.p, d_sc.p, kOut, kIn, dw_f16.p, stream);
    elastic_linear_f32_cuda(fmt, d_c.p, d_sc.p, nullptr, factor, dx.p, dy_ref.p, kM, kOut, kIn, stream);
    CHECK(lt_gemm.try_run_fp16(dw_f16.p, dx_f16.p, dy_tc.p, kM, kOut, kIn, factor, stream));
    check_gemm_rel("FP16", label, 5e-3f);
    if (!prefer_fp16) {
      CHECK(lt_gemm.try_run(dw_bf.p, dx_bf.p, dy_tc.p, kM, kOut, kIn, factor, stream));
      check_gemm_rel("BF16", label, 1.5e-2f);
    }
  }
  lt_gemm.destroy();
  std::printf("PASS test_tc_bf16_dequant_lt_parity (F32<->BF16/FP16 + FP8/NVFP4/ATLAS3/ATLAS2 cuBLASLt)\n");
}

void test_grouped_elastic_moe_parity(std::mt19937& rng, cudaStream_t stream) {
  constexpr int kM = 32, kTopK = 10, kE = 64, kH = 256, kFfe = 128;

  // Deliberately skewed routing: hot experts [0..3] get 15..25 tokens (multiple kTM=8 tiles),
  // warm experts get 1..7 tokens, and cold experts get 0 tokens (empty-expert early exit).
  std::vector<std::int32_t> h_exp(static_cast<std::size_t>(kM) * kTopK);
  std::vector<float> h_w(static_cast<std::size_t>(kM) * kTopK);
  std::uniform_real_distribution<float> wdist(0.05f, 0.35f);
  std::uniform_int_distribution<int> warm_dist(4, 39);
  for (int t = 0; t < kM; ++t) {
    std::vector<int> chosen;
    chosen.reserve(kTopK);
    if (t < 25) chosen.push_back(0);
    if (t < 19) chosen.push_back(1);
    if (t % 2 == 0) chosen.push_back(2);  // 16 tokens -> exact 2 tiles
    if (t % 2 == 1) chosen.push_back(3);  // 16 tokens -> exact 2 tiles
    while (static_cast<int>(chosen.size()) < kTopK) {
      const int cand = warm_dist(rng);
      if (std::find(chosen.begin(), chosen.end(), cand) == chosen.end()) chosen.push_back(cand);
    }
    float wsum = 0.0f;
    for (int k = 0; k < kTopK; ++k) {
      h_exp[static_cast<std::size_t>(t) * kTopK + k] = chosen[static_cast<std::size_t>(k)];
      h_w[static_cast<std::size_t>(t) * kTopK + k] = wdist(rng);
      wsum += h_w[static_cast<std::size_t>(t) * kTopK + k];
    }
    for (int k = 0; k < kTopK; ++k) h_w[static_cast<std::size_t>(t) * kTopK + k] /= wsum;
  }

  const auto h_x = rand_f32(rng, static_cast<std::size_t>(kM) * kH, 0.3f);
  std::vector<float> h_s2(kE);
  std::uniform_real_distribution<float> s2dist(0.02f, 0.2f);
  for (float& s : h_s2) s = s2dist(rng);

  DevVec<std::int32_t> dexp(h_exp), doffsets(kE + 1), dsorted(kM * kTopK);
  DevVec<float> dw(h_w), dx(h_x), ds2(h_s2);
  DevVec<float> dact_ref(static_cast<std::size_t>(kM) * kTopK * kFfe);
  DevVec<float> dact_grp(static_cast<std::size_t>(kM) * kTopK * kFfe);
  DevVec<float> ddown_out(static_cast<std::size_t>(kM) * kTopK * kH);
  DevVec<float> dout_ref(static_cast<std::size_t>(kM) * kH);
  DevVec<float> dout_grp(static_cast<std::size_t>(kM) * kH);

  // Verify counting-sort bucketing invariants first
  moe_group_tokens_by_expert_cuda(dexp.p, kM, kTopK, kE, doffsets.p, dsorted.p, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const auto offsets = doffsets.to_host();
  const auto sorted = dsorted.to_host();
  CHECK(offsets[0] == 0);
  CHECK(offsets[kE] == kM * kTopK);
  std::vector<int> seen(static_cast<std::size_t>(kM) * kTopK, 0);
  int empty_experts = 0;
  for (int e = 0; e < kE; ++e) {
    CHECK(offsets[static_cast<std::size_t>(e)] <= offsets[static_cast<std::size_t>(e + 1)]);
    if (offsets[static_cast<std::size_t>(e)] == offsets[static_cast<std::size_t>(e + 1)]) ++empty_experts;
    for (int i = offsets[static_cast<std::size_t>(e)]; i < offsets[static_cast<std::size_t>(e + 1)]; ++i) {
      const int tk = sorted[static_cast<std::size_t>(i)];
      CHECK(tk >= 0 && tk < kM * kTopK);
      CHECK(h_exp[static_cast<std::size_t>(tk)] == e);
      seen[static_cast<std::size_t>(tk)]++;
    }
  }
  for (int c : seen) CHECK(c == 1);
  CHECK(empty_experts >= 20);  // experts 40..63 are guaranteed empty

  std::uniform_int_distribution<int> bd(0, 255), de(2, 9), dm(0, 7);
  auto rand_u8 = [&](std::size_t n) {
    std::vector<std::uint8_t> v(n);
    for (auto& b : v) b = static_cast<std::uint8_t>(bd(rng));
    return v;
  };
  auto rand_e4m3 = [&](std::size_t n) {
    std::vector<std::uint8_t> v(n);
    for (auto& b : v) b = static_cast<std::uint8_t>((de(rng) << 3) | dm(rng));
    return v;
  };
  auto code_stride = [](ElasticWeightFormat fmt, int out_f, int in_f) -> std::size_t {
    if (fmt == ElasticWeightFormat::Nvfp4) return static_cast<std::size_t>(out_f) * (in_f / 2);
    if (fmt == ElasticWeightFormat::Atlas3) return static_cast<std::size_t>(out_f) * (in_f * 3 / 8);
    return static_cast<std::size_t>(out_f) * (in_f / 4);
  };

  struct FmtCombo {
    const char* name;
    ElasticWeightFormat g, u, d;
  };
  const FmtCombo combos[] = {
      {"NVFP4/NVFP4/NVFP4", ElasticWeightFormat::Nvfp4, ElasticWeightFormat::Nvfp4, ElasticWeightFormat::Nvfp4},
      {"ATLAS3/ATLAS3/ATLAS3", ElasticWeightFormat::Atlas3, ElasticWeightFormat::Atlas3, ElasticWeightFormat::Atlas3},
      {"ATLAS2/ATLAS2/ATLAS2", ElasticWeightFormat::Atlas2, ElasticWeightFormat::Atlas2, ElasticWeightFormat::Atlas2},
      {"NVFP4/ATLAS2/ATLAS3", ElasticWeightFormat::Nvfp4, ElasticWeightFormat::Atlas2, ElasticWeightFormat::Atlas3},
  };

  for (const auto& cb : combos) {
    const std::size_t gc_s = code_stride(cb.g, kFfe, kH);
    const std::size_t uc_s = code_stride(cb.u, kFfe, kH);
    const std::size_t dc_s = code_stride(cb.d, kH, kFfe);
    const std::size_t gs_s = static_cast<std::size_t>(kFfe) * (kH / 16);
    const std::size_t us_s = static_cast<std::size_t>(kFfe) * (kH / 16);
    const std::size_t ds_s = static_cast<std::size_t>(kH) * (kFfe / 16);

    DevVec<std::uint8_t> dgc(rand_u8(kE * gc_s)), dgs(rand_e4m3(kE * gs_s));
    DevVec<std::uint8_t> duc(rand_u8(kE * uc_s)), dus(rand_e4m3(kE * us_s));
    DevVec<std::uint8_t> ddc(rand_u8(kE * dc_s)), dds(rand_e4m3(kE * ds_s));

    elastic_moe_gate_up_swiglu_topk_batched_f32_cuda(cb.g, dgc.p, dgs.p, ds2.p, gc_s, gs_s, cb.u, duc.p, dus.p, ds2.p,
                                                     uc_s, us_s, dexp.p, dx.p, dact_ref.p, kM, kTopK, kE, kFfe, kH,
                                                     stream);
    elastic_moe_down_reduce_topk_batched_f32_cuda(cb.d, ddc.p, dds.p, ds2.p, dc_s, ds_s, dexp.p, dw.p, dact_ref.p,
                                                  dout_ref.p, kM, kTopK, kE, kH, kFfe, stream);

    moe_group_tokens_by_expert_cuda(dexp.p, kM, kTopK, kE, doffsets.p, dsorted.p, stream);
    elastic_moe_gate_up_swiglu_grouped_f32_cuda(cb.g, dgc.p, dgs.p, ds2.p, gc_s, gs_s, cb.u, duc.p, dus.p, ds2.p, uc_s,
                                                us_s, doffsets.p, dsorted.p, dx.p, dact_grp.p, kTopK, kE, kFfe, kH,
                                                stream);
    elastic_moe_down_grouped_f32_cuda(cb.d, ddc.p, dds.p, ds2.p, dc_s, ds_s, doffsets.p, dsorted.p, dact_grp.p,
                                      ddown_out.p, kE, kH, kFfe, stream);
    moe_weighted_reduce_topk_f32_cuda(dexp.p, dw.p, ddown_out.p, dout_grp.p, kM, kTopK, kE, kH, stream);

    CUDA_CHECK(cudaStreamSynchronize(stream));
    const float act_diff = max_abs_diff(dact_ref.to_host(), dact_grp.to_host());
    const float out_diff = max_abs_diff(dout_ref.to_host(), dout_grp.to_host());
    std::printf("  Grouped MoE %-20s: act_diff=%.3e out_diff=%.3e\n", cb.name, act_diff, out_diff);
    CHECK(act_diff < 1e-6f);
    CHECK(out_diff < 1e-6f);
  }
  std::printf("PASS test_grouped_elastic_moe_parity (M=32, top_k=10, E=64, 4 format triples)\n");
}

void test_thermal_bf16_kernels_parity(std::mt19937& rng, cudaStream_t stream) {
  constexpr int kNumKvHeads = 2;
  constexpr int kHeadDim = 256;
  constexpr int kRotaryDim = 64;
  constexpr int kKvStride = kNumKvHeads * kHeadDim;
  constexpr float kTheta = 10000000.0f;

  const std::vector<std::int64_t> positions = {0, 1, 63, 4096, 65535, 262144, 1000000, 5000000, 20000000};
  const int N = static_cast<int>(positions.size());
  const auto h_k_pre = rand_f32(rng, static_cast<std::size_t>(N) * kKvStride, 1.0f);
  const auto h_v = rand_f32(rng, static_cast<std::size_t>(N) * kKvStride, 1.0f);

  DevVec<float> dk_pre(h_k_pre), dv(h_v), dk_unrot(h_k_pre.size());
  DevVec<__nv_bfloat16> dkc(h_k_pre.size()), dvc(h_v.size()), dkc2(h_k_pre.size());
  DevVec<std::int64_t> dpos(positions);

  // 1. rotate_f32_to_kv_bf16 vs CPU FP64 apply_partial_rope_neox_f32
  qwen4exp_rotate_f32_to_kv_bf16_cuda(dk_pre.p, dv.p, dpos.p, N, kNumKvHeads, kHeadDim, kRotaryDim, kTheta, dkc.p,
                                      dvc.p, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  std::vector<std::uint16_t> h_kc_gpu(h_k_pre.size()), h_vc_gpu(h_v.size());
  CUDA_CHECK(cudaMemcpy(h_kc_gpu.data(), dkc.p, h_kc_gpu.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_vc_gpu.data(), dvc.p, h_vc_gpu.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));

  float max_rot_diff = 0.0f;
  for (int r = 0; r < N; ++r) {
    std::vector<float> ref(h_k_pre.begin() + r * kKvStride, h_k_pre.begin() + (r + 1) * kKvStride);
    ingine::thermal_multi::apply_partial_rope_neox_f32(ref.data(), kNumKvHeads, kHeadDim, kRotaryDim,
                                                       positions[static_cast<std::size_t>(r)],
                                                       static_cast<double>(kTheta), false);
    for (int h = 0; h < kNumKvHeads; ++h) {
      for (int d = 0; d < kHeadDim; ++d) {
        const std::size_t idx = static_cast<std::size_t>(r * kKvStride + h * kHeadDim + d);
        const std::uint16_t ref_bf = f32_to_bf16_rne_cpu(ref[static_cast<std::size_t>(h * kHeadDim + d)]);
        max_rot_diff = std::max(max_rot_diff, std::fabs(bf16_to_f32_cpu(h_kc_gpu[idx]) - bf16_to_f32_cpu(ref_bf)));
        if (d >= kRotaryDim) CHECK(h_kc_gpu[idx] == ref_bf);
        CHECK(h_vc_gpu[idx] == f32_to_bf16_rne_cpu(h_v[idx]));
      }
    }
  }
  CHECK(max_rot_diff < 1e-5f);

  // 2. unrotate_k_bf16_to_f32 (full slice and non-zero slot_begin=3 slice)
  qwen4exp_unrotate_k_bf16_to_f32_cuda(dkc.p, dpos.p, 0, N, kNumKvHeads, kHeadDim, kRotaryDim, kTheta, dk_unrot.p,
                                       stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const float unrot_err = max_abs_diff(h_k_pre, dk_unrot.to_host());
  CHECK(unrot_err < 0.03f);

  constexpr int kBegin = 3;
  const int sub_n = N - kBegin;
  std::vector<std::int64_t> sub_pos(positions.begin() + kBegin, positions.end());
  DevVec<std::int64_t> dsub_pos(sub_pos);
  DevVec<float> dk_sub_unrot(static_cast<std::size_t>(sub_n) * kKvStride);
  qwen4exp_unrotate_k_bf16_to_f32_cuda(dkc.p, dsub_pos.p, kBegin, sub_n, kNumKvHeads, kHeadDim, kRotaryDim, kTheta,
                                       dk_sub_unrot.p, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  std::vector<float> h_k_sub(h_k_pre.begin() + kBegin * kKvStride, h_k_pre.end());
  CHECK(max_abs_diff(h_k_sub, dk_sub_unrot.to_host()) < 0.03f);

  // 3. rerotate_copy_k_bf16 with reversed src_slots: delta==0 is 0-bit-diff; delta!=0 shifts cleanly & NoPE 0-bit-diff
  std::vector<int> src_slots(static_cast<std::size_t>(N));
  std::vector<std::int64_t> deltas(static_cast<std::size_t>(N));
  for (int r = 0; r < N; ++r) {
    const int s = N - 1 - r;
    src_slots[static_cast<std::size_t>(r)] = s;
    deltas[static_cast<std::size_t>(r)] = (r < 2) ? 0 : (static_cast<std::int64_t>(r) - positions[static_cast<std::size_t>(s)]);
  }
  DevVec<int> dslots(src_slots);
  DevVec<std::int64_t> ddeltas(deltas);
  qwen4exp_rerotate_copy_k_bf16_cuda(dkc.p, dslots.p, ddeltas.p, N, kNumKvHeads, kHeadDim, kRotaryDim, kTheta, dkc2.p,
                                     stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  std::vector<std::uint16_t> h_kc2(h_k_pre.size());
  CUDA_CHECK(cudaMemcpy(h_kc2.data(), dkc2.p, h_kc2.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));

  float max_rerot_err = 0.0f;
  for (int r = 0; r < N; ++r) {
    const int s = src_slots[static_cast<std::size_t>(r)];
    std::vector<float> direct(h_k_pre.begin() + s * kKvStride, h_k_pre.begin() + (s + 1) * kKvStride);
    const std::int64_t target_p = (r < 2) ? positions[static_cast<std::size_t>(s)] : static_cast<std::int64_t>(r);
    ingine::thermal_multi::apply_partial_rope_neox_f32(direct.data(), kNumKvHeads, kHeadDim, kRotaryDim, target_p,
                                                       static_cast<double>(kTheta), false);
    for (int h = 0; h < kNumKvHeads; ++h) {
      for (int d = 0; d < kHeadDim; ++d) {
        const std::size_t dst_idx = static_cast<std::size_t>(r * kKvStride + h * kHeadDim + d);
        const std::size_t src_idx = static_cast<std::size_t>(s * kKvStride + h * kHeadDim + d);
        if (r < 2 || d >= kRotaryDim) CHECK(h_kc2[dst_idx] == h_kc_gpu[src_idx]);
        max_rerot_err = std::max(max_rerot_err,
                                 std::fabs(bf16_to_f32_cpu(h_kc2[dst_idx]) - direct[static_cast<std::size_t>(h * kHeadDim + d)]));
      }
    }
  }
  CHECK(max_rerot_err < 0.04f);

  // 4. gather_rows_bf16 for both V (row_elems=512) and QSA idx_k (row_elems=128)
  for (int row_elems : {512, 128}) {
    std::vector<std::uint16_t> h_src(static_cast<std::size_t>(N) * row_elems);
    for (std::size_t i = 0; i < h_src.size(); ++i) h_src[i] = static_cast<std::uint16_t>((i * 131u + 17u) & 0xffffu);
    DevVec<__nv_bfloat16> dsrc(h_src.size()), ddst(h_src.size());
    CUDA_CHECK(cudaMemcpy(dsrc.p, h_src.data(), h_src.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice));
    qwen4exp_gather_rows_bf16_cuda(dsrc.p, dslots.p, N, row_elems, ddst.p, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<std::uint16_t> h_dst(h_src.size());
    CUDA_CHECK(cudaMemcpy(h_dst.data(), ddst.p, h_dst.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));
    for (int r = 0; r < N; ++r) {
      const int s = src_slots[static_cast<std::size_t>(r)];
      for (int d = 0; d < row_elems; ++d) {
        CHECK(h_dst[static_cast<std::size_t>(r) * row_elems + d] == h_src[static_cast<std::size_t>(s) * row_elems + d]);
      }
    }
  }

  // 5. full_attn_qsa_prefill_bf16_cuda pre-RoPE Q tap + qsa_indexer_prefill_select_bf16_cuda slot_rope_pos_dev
  {
    constexpr int kNh = 4, kNkvh = 2, kHd = 32, kRot = 16;
    constexpr int kIdxH = 2, kIdxD = 32, kCr = 4, kTopK = 8;
    constexpr int kSparseW = kTopK + kCr - 1;  // 11
    constexpr int kM = 16;
    constexpr std::int64_t kHugePos = 5000000ll;
    // Non-contiguous slot_rope_pos: 4 sink slots [0..3], followed by slots at 5,000,000..5,000,011
    std::vector<std::int64_t> slot_rpos(kM);
    for (int t = 0; t < kM; ++t) slot_rpos[static_cast<std::size_t>(t)] = (t < 4) ? t : (kHugePos + (t - 4));

    const auto qnw = rand_f32(rng, kHd, 1.0f), knw = rand_f32(rng, kHd, 1.0f);
    const auto iqnw = rand_f32(rng, kIdxD, 1.0f), iknw = rand_f32(rng, kIdxD, 1.0f);
    const auto qg = rand_f32(rng, static_cast<std::size_t>(kM) * kNh * 2 * kHd, 0.3f);
    const auto kr = rand_f32(rng, static_cast<std::size_t>(kM) * kNkvh * kHd, 0.3f);
    const auto vr = rand_f32(rng, static_cast<std::size_t>(kM) * kNkvh * kHd, 0.3f);
    const auto iq = rand_f32(rng, static_cast<std::size_t>(kM) * kIdxH * kIdxD, 0.3f);
    const auto ik = rand_f32(rng, static_cast<std::size_t>(kM) * kIdxD, 0.3f);

    DevVec<float> dqnw(qnw), dknw(knw), diqnw(iqnw), diknw(iknw), dqg(qg), dkr(kr), dvr(vr), diq(iq), dik(ik);
    DevVec<__nv_bfloat16> dkc_q(kM * kNkvh * kHd), dvc_q(kM * kNkvh * kHd), dikc_q(kM * kIdxD);
    DevVec<float> dq_sc(kM * kNh * kHd), dg_sc(kM * kNh * kHd), dout_q(kM * kNh * kHd);
    DevVec<float> dqtap(kM * kNh * kHd), dbscores(kM);
    DevVec<std::int32_t> dsel_tab(kM * kSparseW);
    DevVec<std::int64_t> dslot_rpos(slot_rpos);

    qsa_indexer_prefill_select_bf16_cuda(diq.p, dik.p, diqnw.p, diknw.p, 1e-6f, kTheta, kRot, kIdxH, kIdxD, kCr, kTopK,
                                         kM, 0, dikc_q.p, dbscores.p, dsel_tab.p, kSparseW, stream, kHugePos,
                                         dslot_rpos.p);
    full_attn_qsa_prefill_bf16_cuda(dqg.p, dkr.p, dvr.p, dqnw.p, dknw.p, 1e-6f, kTheta, kNh, kNkvh, kHd, kRot, kM, 0,
                                    dsel_tab.p, kSparseW, kSparseW, dkc_q.p, dvc_q.p, dq_sc.p, dg_sc.p, dout_q.p,
                                    stream, kHugePos, dqtap.p);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const auto h_qtap = dqtap.to_host();
    const auto h_out = dout_q.to_host();
    const auto h_sel = dsel_tab.to_host();
    for (float v : h_out) CHECK(std::isfinite(v));

    // Verify q_pre_rope_out matches post-q_norm strictly pre-RoPE CPU reference
    std::vector<float> q_ref(static_cast<std::size_t>(kM) * kNh * kHd);
    for (int t = 0; t < kM; ++t) {
      for (int h = 0; h < kNh; ++h) {
        const float* src = qg.data() + (static_cast<std::size_t>(t) * kNh + h) * 2 * kHd;
        float* dst = q_ref.data() + (static_cast<std::size_t>(t) * kNh + h) * kHd;
        std::copy_n(src, kHd, dst);
        auto qs = std::span<float>(dst, kHd);
        rmsnorm_f32(qs, qnw, 1e-6f, qs);
      }
    }
    const float qtap_diff = max_abs_diff(q_ref, h_qtap);
    CHECK(qtap_diff < 1e-5f);

    // Verify sparse rows (pos + 1 > kSparseW) have valid ascending selected positions in [0..t]
    for (int t = kSparseW; t < kM; ++t) {
      for (int j = 0; j < kSparseW; ++j) {
        const int p = h_sel[static_cast<std::size_t>(t) * kSparseW + j];
        CHECK(p >= 0 && p <= t);
        if (j > 0) CHECK(p > h_sel[static_cast<std::size_t>(t) * kSparseW + j - 1]);
      }
    }

    // Verify qsa_indexer_append_and_score_bf16_cuda with non-contiguous slot_rope_pos_dev matches CPU FP64 math
    const int last_pos = kM - 1;
    const std::int64_t q_rpos = slot_rpos[static_cast<std::size_t>(last_pos)];
    qsa_indexer_append_and_score_bf16_cuda(diq.p + last_pos * kIdxH * kIdxD, dik.p + last_pos * kIdxD, diqnw.p,
                                           diknw.p, 1e-6f, kTheta, kRot, kIdxH, kIdxD, kCr, last_pos, dikc_q.p,
                                           dbscores.p, stream, q_rpos, dslot_rpos.p);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto gpu_scores = dbscores.to_host();
    const int n_blocks = (last_pos + 1) / kCr;
    float max_score_ref = 1.0f;
    std::vector<float> cpu_scores(static_cast<std::size_t>(n_blocks), 0.0f);
    for (int b = 0; b < n_blocks; ++b) {
      std::vector<float> k_pool(kIdxD, 0.0f);
      for (int off = 0; off < kCr; ++off) {
        const int s = b * kCr + off;
        for (int d = 0; d < kIdxD; ++d) {
          k_pool[static_cast<std::size_t>(d)] +=
              bf16_to_f32_cpu(f32_to_bf16_rne_cpu(ik[static_cast<std::size_t>(s) * kIdxD + d]));
        }
      }
      for (float& v : k_pool) v /= static_cast<float>(kCr);
      rmsnorm_f32(k_pool, iknw, 1e-6f, k_pool);
      ingine::thermal_multi::apply_partial_rope_neox_f32(k_pool.data(), 1, kIdxD, kRot,
                                                         slot_rpos[static_cast<std::size_t>(b * kCr)],
                                                         static_cast<double>(kTheta), false);
      float bsum = 0.0f;
      for (int h = 0; h < kIdxH; ++h) {
        std::vector<float> qh(iq.begin() + (last_pos * kIdxH + h) * kIdxD,
                              iq.begin() + (last_pos * kIdxH + h + 1) * kIdxD);
        rmsnorm_f32(qh, iqnw, 1e-6f, qh);
        ingine::thermal_multi::apply_partial_rope_neox_f32(qh.data(), 1, kIdxD, kRot, q_rpos,
                                                           static_cast<double>(kTheta), false);
        float dot = 0.0f;
        for (int d = 0; d < kIdxD; ++d) dot += qh[static_cast<std::size_t>(d)] * k_pool[static_cast<std::size_t>(d)];
        if (dot > 0.0f) bsum += dot;
      }
      cpu_scores[static_cast<std::size_t>(b)] = bsum;
      max_score_ref = std::max(max_score_ref, std::fabs(bsum));
    }
    for (int b = 0; b < n_blocks; ++b) {
      const float err = std::fabs(gpu_scores[static_cast<std::size_t>(b)] - cpu_scores[static_cast<std::size_t>(b)]);
      CHECK(err / max_score_ref < 1e-4f);
    }
  }

  std::printf("PASS test_thermal_bf16_kernels_parity (0..20M RoPE rotate/unrotate/rerotate/gather + Q-tap + QSA slot_rope_pos)\n");
}

void test_prefill_optimizations_parity_and_bench(std::mt19937& rng, cudaStream_t stream) {
  // 1. SMEM GDN prefill (production head_dim=128, num_k_heads=16, num_v_heads=48, M=64) vs single-step gdn_step_sigmoid
  {
    constexpr int kM = 64, kKh = 16, kVh = 48, kHd = 128, kCk = 4;
    const int conv_dim = 2 * kKh * kHd + kVh * kHd;
    const int v_dim = kVh * kHd;
    const auto qkv = rand_f32(rng, static_cast<std::size_t>(kM) * conv_dim, 0.2f);
    const auto z = rand_f32(rng, static_cast<std::size_t>(kM) * v_dim, 0.25f);
    const auto al = rand_f32(rng, static_cast<std::size_t>(kM) * kVh, 0.25f);
    const auto be = rand_f32(rng, static_cast<std::size_t>(kM) * kVh, 0.25f);
    const auto wconv = rand_f32(rng, static_cast<std::size_t>(conv_dim) * kCk, 0.2f);
    const auto dtb = rand_f32(rng, kVh, 0.1f);
    const auto nw = rand_f32(rng, kHd, 1.0f);
    std::vector<float> ssm_a(kVh, -0.5f);
    const auto cst0 = rand_f32(rng, static_cast<std::size_t>(kCk) * conv_dim, 0.1f);
    const auto rst0 = rand_f32(rng, static_cast<std::size_t>(kVh) * kHd * kHd, 0.05f);

    DevVec<float> dqkv(qkv), dz(z), dal(al), dbe(be), dwconv(wconv), ddtb(dtb), da(ssm_a), dnw(nw);
    DevVec<float> dcst_b(cst0), drst_b(rst0), dtmp_b(static_cast<std::size_t>(kM) * conv_dim),
        dout_b(static_cast<std::size_t>(kM) * v_dim);
    DevVec<float> dcst_s(cst0), drst_s(rst0), dtmp_s(conv_dim), dout_s(static_cast<std::size_t>(kM) * v_dim);

    gdn_prefill_sigmoid_f32_cuda(dqkv.p, dz.p, dal.p, dbe.p, dwconv.p, ddtb.p, da.p, dnw.p, 1e-6f, kM, kCk, kKh, kVh,
                                 kHd, dcst_b.p, drst_b.p, dtmp_b.p, dout_b.p, stream);
    for (int t = 0; t < kM; ++t) {
      gdn_step_sigmoid_f32_cuda(dqkv.p + static_cast<std::size_t>(t) * conv_dim,
                                dz.p + static_cast<std::size_t>(t) * v_dim, dal.p + static_cast<std::size_t>(t) * kVh,
                                dbe.p + static_cast<std::size_t>(t) * kVh, dwconv.p, ddtb.p, da.p, dnw.p, 1e-6f, kCk,
                                kKh, kVh, kHd, dcst_s.p, drst_s.p, dtmp_s.p,
                                dout_s.p + static_cast<std::size_t>(t) * v_dim, stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const float out_diff = max_abs_diff(dout_s.to_host(), dout_b.to_host());
    const float cst_diff = max_abs_diff(dcst_s.to_host(), dcst_b.to_host());
    const float rst_diff = max_abs_diff(drst_s.to_host(), drst_b.to_host());
    std::printf("  SMEM GDN prefill (M=%d, vh=%d, hd=%d): out_diff=%.3e conv_diff=%.3e rec_diff=%.3e\n", kM, kVh, kHd,
                out_diff, cst_diff, rst_diff);
    CHECK(out_diff == 0.0f);
    CHECK(cst_diff == 0.0f);
    CHECK(rst_diff == 0.0f);
  }

  // 2. Batched QSA prefill (M=64, pos_offset=2060, sparse_width=2051 + non-contiguous slot_rope_pos_dev at 5M)
  //    vs legacy per-token path: verify 0 index diffs across BOTH BF16 and F32!
  {
    constexpr int kM = 64, kPosOff = 2060, kCr = 4, kTopK = 2048, kSparseW = kTopK + kCr - 1;
    constexpr int kIdxH = 4, kIdxD = 128, kRot = 64;
    constexpr int kTotalCtx = kPosOff + kM;
    constexpr int kMaxBlocks = kTotalCtx / kCr;
    constexpr float kTheta = 10000000.0f;
    constexpr std::int64_t kHugePos = 5000000ll;

    const auto iqnw = rand_f32(rng, kIdxD, 1.0f);
    const auto iknw = rand_f32(rng, kIdxD, 1.0f);
    const auto ik_hist = rand_f32(rng, static_cast<std::size_t>(kPosOff) * kIdxD, 0.35f);
    const auto iq_chunk = rand_f32(rng, static_cast<std::size_t>(kM) * kIdxH * kIdxD, 0.35f);
    const auto ik_chunk = rand_f32(rng, static_cast<std::size_t>(kM) * kIdxD, 0.35f);

    // Non-contiguous slot_rope_pos: 64 sinks [0..63], parked gap, then 5,000,000+ slots!
    std::vector<std::int64_t> slot_rpos(static_cast<std::size_t>(kTotalCtx));
    for (int p = 0; p < kTotalCtx; ++p) {
      slot_rpos[static_cast<std::size_t>(p)] = (p < 64) ? static_cast<std::int64_t>(p) : (kHugePos + (p - 64));
    }
    const std::int64_t chunk_rope_0 = slot_rpos[static_cast<std::size_t>(kPosOff)];

    DevVec<float> diqnw(iqnw), diknw(iknw), diq(iq_chunk), dik(ik_chunk);
    DevVec<std::int64_t> dsrpos(slot_rpos);
    DevVec<float> dbscores(static_cast<std::size_t>(kMaxBlocks));
    const std::size_t work_floats = qsa_indexer_prefill_work_floats(kM, kMaxBlocks, kIdxH, kIdxD);
    DevVec<float> dqsa_work(work_floats);
    DevVec<std::int32_t> dsel_leg(static_cast<std::size_t>(kM) * kSparseW);
    DevVec<std::int32_t> dsel_bat(static_cast<std::size_t>(kM) * kSparseW);

    // 2a. BF16 idx_k_cache + non-contiguous slot_rope_pos_dev at 5M
    {
      DevVec<float> dik_hist_f32(ik_hist);
      DevVec<__nv_bfloat16> dikc_leg(static_cast<std::size_t>(kTotalCtx) * kIdxD);
      DevVec<__nv_bfloat16> dikc_bat(static_cast<std::size_t>(kTotalCtx) * kIdxD);
      qwen4exp_f32_to_bf16_cuda(dik_hist_f32.p, dikc_leg.p, ik_hist.size(), stream);
      qwen4exp_f32_to_bf16_cuda(dik_hist_f32.p, dikc_bat.p, ik_hist.size(), stream);

      qsa_indexer_prefill_select_bf16_cuda(diq.p, dik.p, diqnw.p, diknw.p, 1e-6f, kTheta, kRot, kIdxH, kIdxD, kCr,
                                           kTopK, kM, kPosOff, dikc_leg.p, dbscores.p, dsel_leg.p, kSparseW, stream,
                                           chunk_rope_0, dsrpos.p, nullptr, 0);
      qsa_indexer_prefill_select_bf16_cuda(diq.p, dik.p, diqnw.p, diknw.p, 1e-6f, kTheta, kRot, kIdxH, kIdxD, kCr,
                                           kTopK, kM, kPosOff, dikc_bat.p, dbscores.p, dsel_bat.p, kSparseW, stream,
                                           chunk_rope_0, dsrpos.p, dqsa_work.p, work_floats);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      const auto h_leg = dsel_leg.to_host();
      const auto h_bat = dsel_bat.to_host();
      int idx_diffs = 0;
      for (std::size_t i = 0; i < h_leg.size(); ++i) {
        if (h_leg[i] != h_bat[i]) ++idx_diffs;
      }
      std::printf("  Batched QSA BF16 (M=%d, pos=%d, width=%d, 5M slot_rope_pos): index_diffs=%d\n", kM, kPosOff,
                  kSparseW, idx_diffs);
      CHECK(idx_diffs == 0);
    }

    // 2b. F32 idx_k_cache + contiguous huge rope_pos_offset
    {
      DevVec<float> dikc_leg(static_cast<std::size_t>(kTotalCtx) * kIdxD);
      DevVec<float> dikc_bat(static_cast<std::size_t>(kTotalCtx) * kIdxD);
      CUDA_CHECK(cudaMemcpyAsync(dikc_leg.p, ik_hist.data(), ik_hist.size() * sizeof(float), cudaMemcpyHostToDevice,
                                 stream));
      CUDA_CHECK(cudaMemcpyAsync(dikc_bat.p, ik_hist.data(), ik_hist.size() * sizeof(float), cudaMemcpyHostToDevice,
                                 stream));

      qsa_indexer_prefill_select_f32_cuda(diq.p, dik.p, diqnw.p, diknw.p, 1e-6f, kTheta, kRot, kIdxH, kIdxD, kCr, kTopK,
                                          kM, kPosOff, dikc_leg.p, dbscores.p, dsel_leg.p, kSparseW, stream, kHugePos,
                                          nullptr, 0);
      qsa_indexer_prefill_select_f32_cuda(diq.p, dik.p, diqnw.p, diknw.p, 1e-6f, kTheta, kRot, kIdxH, kIdxD, kCr, kTopK,
                                          kM, kPosOff, dikc_bat.p, dbscores.p, dsel_bat.p, kSparseW, stream, kHugePos,
                                          dqsa_work.p, work_floats);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      const auto h_leg = dsel_leg.to_host();
      const auto h_bat = dsel_bat.to_host();
      int idx_diffs = 0;
      for (std::size_t i = 0; i < h_leg.size(); ++i) {
        if (h_leg[i] != h_bat[i]) ++idx_diffs;
      }
      std::printf("  Batched QSA F32  (M=%d, pos=%d, width=%d, 5M rope_pos):      index_diffs=%d\n", kM, kPosOff,
                  kSparseW, idx_diffs);
      CHECK(idx_diffs == 0);
    }
  }

  // 3. Fast warp-per-head hd256 GQA prefill (M=32, num_heads=24, num_kv_heads=2, head_dim=256, causal & QSA-sparse)
  //    vs single-step full_attn_qsa_step (baseline 256-thread decode kernel) and CPU reference!
  {
    constexpr int kM = 32, kNh = 24, kNkvh = 2, kHd = 256, kRot = 64;
    constexpr int kCr = 4, kTopK = 16, kSparseW = kTopK + kCr - 1;  // 19 < 32: straddles causal + QSA-sparse!
    constexpr int kIdxH = 4, kIdxD = 128;
    constexpr float kTheta = 10000000.0f;

    const auto qnw = rand_f32(rng, kHd, 1.0f), knw = rand_f32(rng, kHd, 1.0f);
    const auto iqnw = rand_f32(rng, kIdxD, 1.0f), iknw = rand_f32(rng, kIdxD, 1.0f);
    const auto qg = rand_f32(rng, static_cast<std::size_t>(kM) * kNh * 2 * kHd, 0.25f);
    const auto kr = rand_f32(rng, static_cast<std::size_t>(kM) * kNkvh * kHd, 0.25f);
    const auto vr = rand_f32(rng, static_cast<std::size_t>(kM) * kNkvh * kHd, 0.25f);
    const auto iq = rand_f32(rng, static_cast<std::size_t>(kM) * kIdxH * kIdxD, 0.25f);
    const auto ik = rand_f32(rng, static_cast<std::size_t>(kM) * kIdxD, 0.25f);

    DevVec<float> dqnw(qnw), dknw(knw), diqnw(iqnw), diknw(iknw), dqg(qg), dkr(kr), dvr(vr), diq(iq), dik(ik);
    DevVec<float> dq_sc(static_cast<std::size_t>(kM) * kNh * kHd), dg_sc(static_cast<std::size_t>(kM) * kNh * kHd);
    DevVec<float> dbscores(kM);
    const std::size_t qsa_wf = qsa_indexer_prefill_work_floats(kM, kM / kCr, kIdxH, kIdxD);
    DevVec<float> dqsa_work(qsa_wf);
    DevVec<std::int32_t> dsel_tab(static_cast<std::size_t>(kM) * kSparseW);

    // 3a. FP32 KV causal + QSA-sparse vs CPU FP64-accumulated reference AND baseline single-step decode kernel!
    {
      DevVec<float> dkc_b(static_cast<std::size_t>(kM) * kNkvh * kHd),
          dvc_b(static_cast<std::size_t>(kM) * kNkvh * kHd);
      DevVec<float> dkc_s(static_cast<std::size_t>(kM) * kNkvh * kHd),
          dvc_s(static_cast<std::size_t>(kM) * kNkvh * kHd);
      DevVec<float> dikc(static_cast<std::size_t>(kM) * kIdxD);
      DevVec<float> dout_causal(static_cast<std::size_t>(kM) * kNh * kHd);
      DevVec<float> dout_sparse(static_cast<std::size_t>(kM) * kNh * kHd);
      DevVec<float> dout_ref_causal(static_cast<std::size_t>(kM) * kNh * kHd);
      DevVec<float> dout_ref_sparse(static_cast<std::size_t>(kM) * kNh * kHd);

      // Causal (dense) hd256 prefill vs baseline single-step decode kernel + CPU oracle
      full_attn_qsa_prefill_f32_cuda(dqg.p, dkr.p, dvr.p, dqnw.p, dknw.p, 1e-6f, kTheta, kNh, kNkvh, kHd, kRot, kM, 0,
                                     nullptr, 0, 0, dkc_b.p, dvc_b.p, dq_sc.p, dg_sc.p, dout_causal.p, stream);
      for (int t = 0; t < kM; ++t) {
        full_attn_qsa_step_f32_cuda(dqg.p + static_cast<std::size_t>(t) * kNh * 2 * kHd,
                                    dkr.p + static_cast<std::size_t>(t) * kNkvh * kHd,
                                    dvr.p + static_cast<std::size_t>(t) * kNkvh * kHd, dqnw.p, dknw.p, 1e-6f, kTheta,
                                    kNh, kNkvh, kHd, kRot, t, nullptr, 0, dkc_s.p, dvc_s.p, dq_sc.p, dg_sc.p,
                                    dout_ref_causal.p + static_cast<std::size_t>(t) * kNh * kHd, stream);
      }
      // QSA-sparse hd256 prefill vs baseline single-step decode kernel
      qsa_indexer_prefill_select_f32_cuda(diq.p, dik.p, diqnw.p, diknw.p, 1e-6f, kTheta, kRot, kIdxH, kIdxD, kCr, kTopK,
                                          kM, 0, dikc.p, dbscores.p, dsel_tab.p, kSparseW, stream, -1, dqsa_work.p,
                                          qsa_wf);
      full_attn_qsa_prefill_f32_cuda(dqg.p, dkr.p, dvr.p, dqnw.p, dknw.p, 1e-6f, kTheta, kNh, kNkvh, kHd, kRot, kM, 0,
                                     dsel_tab.p, kSparseW, kSparseW, dkc_b.p, dvc_b.p, dq_sc.p, dg_sc.p, dout_sparse.p,
                                     stream);
      for (int t = 0; t < kM; ++t) {
        const bool sp = (t + 1 > kSparseW);
        full_attn_qsa_step_f32_cuda(dqg.p + static_cast<std::size_t>(t) * kNh * 2 * kHd,
                                    dkr.p + static_cast<std::size_t>(t) * kNkvh * kHd,
                                    dvr.p + static_cast<std::size_t>(t) * kNkvh * kHd, dqnw.p, dknw.p, 1e-6f, kTheta,
                                    kNh, kNkvh, kHd, kRot, t, sp ? (dsel_tab.p + t * kSparseW) : nullptr,
                                    sp ? kSparseW : 0, dkc_s.p, dvc_s.p, dq_sc.p, dg_sc.p,
                                    dout_ref_sparse.p + static_cast<std::size_t>(t) * kNh * kHd, stream);
      }
      CUDA_CHECK(cudaStreamSynchronize(stream));
      const auto h_causal = dout_causal.to_host();
      const auto h_ref_c = dout_ref_causal.to_host();
      const auto h_sparse = dout_sparse.to_host();
      const auto h_ref_s = dout_ref_sparse.to_host();
      const float diff_c = max_abs_diff(h_ref_c, h_causal);
      const float diff_s = max_abs_diff(h_ref_s, h_sparse);

      // Also verify last causal token against CPU FP64-accumulated full_attn_qsa_step_f32 oracle!
      std::vector<float> k_cpu, v_cpu, o_cpu(static_cast<std::size_t>(kNh) * kHd);
      for (int t = 0; t < kM; ++t) {
        std::vector<int> dense_sel(static_cast<std::size_t>(t + 1));
        std::iota(dense_sel.begin(), dense_sel.end(), 0);
        full_attn_qsa_step_f32(
            std::span<const float>(qg.data() + static_cast<std::size_t>(t) * kNh * 2 * kHd, kNh * 2 * kHd),
            std::span<const float>(kr.data() + static_cast<std::size_t>(t) * kNkvh * kHd, kNkvh * kHd),
            std::span<const float>(vr.data() + static_cast<std::size_t>(t) * kNkvh * kHd, kNkvh * kHd), qnw, knw, 1e-6f,
            kTheta, kNh, kNkvh, kHd, kRot, t, dense_sel, k_cpu, v_cpu, o_cpu);
      }
      std::vector<float> gpu_last(h_causal.begin() + static_cast<std::size_t>(kM - 1) * kNh * kHd, h_causal.end());
      const float diff_cpu = max_abs_diff(o_cpu, gpu_last);
      std::printf("  Fast hd256 GQA F32  (M=%d, nh=%d, nkvh=%d): causal_diff=%.3e sparse_diff=%.3e cpu_ref=%.3e\n", kM,
                  kNh, kNkvh, diff_c, diff_s, diff_cpu);
      CHECK(diff_c < 1e-5f);
      CHECK(diff_s < 1e-5f);
      CHECK(diff_cpu < 1e-4f);
    }

    // 3b. BF16 KV causal + QSA-sparse + small-m (m=1, m=3) dispatch vs baseline single-step decode kernel!
    {
      DevVec<__nv_bfloat16> dkc_b(static_cast<std::size_t>(kM) * kNkvh * kHd),
          dvc_b(static_cast<std::size_t>(kM) * kNkvh * kHd);
      DevVec<__nv_bfloat16> dkc_s(static_cast<std::size_t>(kM) * kNkvh * kHd),
          dvc_s(static_cast<std::size_t>(kM) * kNkvh * kHd);
      DevVec<__nv_bfloat16> dikc(static_cast<std::size_t>(kM) * kIdxD);
      DevVec<float> dout_sparse(static_cast<std::size_t>(kM) * kNh * kHd);
      DevVec<float> dout_ref_sparse(static_cast<std::size_t>(kM) * kNh * kHd);
      DevVec<float> dout_m1(static_cast<std::size_t>(kNh) * kHd);

      qsa_indexer_prefill_select_bf16_cuda(diq.p, dik.p, diqnw.p, diknw.p, 1e-6f, kTheta, kRot, kIdxH, kIdxD, kCr,
                                           kTopK, kM, 0, dikc.p, dbscores.p, dsel_tab.p, kSparseW, stream, -1, nullptr,
                                           dqsa_work.p, qsa_wf);
      full_attn_qsa_prefill_bf16_cuda(dqg.p, dkr.p, dvr.p, dqnw.p, dknw.p, 1e-6f, kTheta, kNh, kNkvh, kHd, kRot, kM, 0,
                                      dsel_tab.p, kSparseW, kSparseW, dkc_b.p, dvc_b.p, dq_sc.p, dg_sc.p, dout_sparse.p,
                                      stream);
      for (int t = 0; t < kM; ++t) {
        const bool sp = (t + 1 > kSparseW);
        full_attn_qsa_step_bf16_cuda(dqg.p + static_cast<std::size_t>(t) * kNh * 2 * kHd,
                                     dkr.p + static_cast<std::size_t>(t) * kNkvh * kHd,
                                     dvr.p + static_cast<std::size_t>(t) * kNkvh * kHd, dqnw.p, dknw.p, 1e-6f, kTheta,
                                     kNh, kNkvh, kHd, kRot, t, sp ? (dsel_tab.p + t * kSparseW) : nullptr,
                                     sp ? kSparseW : 0, dkc_s.p, dvc_s.p, dq_sc.p, dg_sc.p,
                                     dout_ref_sparse.p + static_cast<std::size_t>(t) * kNh * kHd, stream);
      }
      // Also exercise m=1 (1-warp/CTA) path on token t=kM-1 over existing cache
      full_attn_qsa_prefill_bf16_cuda(dqg.p + static_cast<std::size_t>(kM - 1) * kNh * 2 * kHd,
                                      dkr.p + static_cast<std::size_t>(kM - 1) * kNkvh * kHd,
                                      dvr.p + static_cast<std::size_t>(kM - 1) * kNkvh * kHd, dqnw.p, dknw.p, 1e-6f,
                                      kTheta, kNh, kNkvh, kHd, kRot, 1, kM - 1, dsel_tab.p + (kM - 1) * kSparseW,
                                      kSparseW, kSparseW, dkc_b.p, dvc_b.p, dq_sc.p, dg_sc.p, dout_m1.p, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      const auto h_sp = dout_sparse.to_host();
      const auto h_rs = dout_ref_sparse.to_host();
      const float diff_bf16 = max_abs_diff(h_rs, h_sp);
      std::vector<float> h_rs_last(h_rs.begin() + static_cast<std::size_t>(kM - 1) * kNh * kHd, h_rs.end());
      const float diff_m1 = max_abs_diff(h_rs_last, dout_m1.to_host());
      std::printf("  Fast hd256 GQA BF16 (M=%d, nh=%d, nkvh=%d): sparse_diff=%.3e m1_diff=%.3e\n", kM, kNh, kNkvh,
                  diff_bf16, diff_m1);
      CHECK(diff_bf16 < 1e-5f);
      CHECK(diff_m1 < 1e-5f);
    }
  }

  // 4. Grouped Elastic MoE kTM=16 + float4 loads (M=64, top_k=10, E=64) vs ungrouped batched
  {
    constexpr int kM = 64, kTopK = 10, kE = 64, kH = 256, kFfe = 128;
    std::vector<std::int32_t> h_exp(static_cast<std::size_t>(kM) * kTopK);
    std::vector<float> h_w(static_cast<std::size_t>(kM) * kTopK);
    std::uniform_real_distribution<float> wdist(0.05f, 0.35f);
    std::uniform_int_distribution<int> warm_dist(4, 47);
    for (int t = 0; t < kM; ++t) {
      std::vector<int> chosen;
      chosen.reserve(kTopK);
      if (t < 49) chosen.push_back(0);      // 49 tokens -> 3 full kTM=16 tiles + 1-token tail
      if (t < 32) chosen.push_back(1);      // 32 tokens -> 2 exact kTM=16 tiles
      if (t % 2 == 0) chosen.push_back(2);  // 32 tokens -> 2 exact kTM=16 tiles
      if (t < 17) chosen.push_back(3);      // 17 tokens -> 1 full kTM=16 tile + 1-token tail
      while (static_cast<int>(chosen.size()) < kTopK) {
        const int cand = warm_dist(rng);
        if (std::find(chosen.begin(), chosen.end(), cand) == chosen.end()) chosen.push_back(cand);
      }
      float wsum = 0.0f;
      for (int k = 0; k < kTopK; ++k) {
        h_exp[static_cast<std::size_t>(t) * kTopK + k] = chosen[static_cast<std::size_t>(k)];
        h_w[static_cast<std::size_t>(t) * kTopK + k] = wdist(rng);
        wsum += h_w[static_cast<std::size_t>(t) * kTopK + k];
      }
      for (int k = 0; k < kTopK; ++k) h_w[static_cast<std::size_t>(t) * kTopK + k] /= wsum;
    }
    const auto h_x = rand_f32(rng, static_cast<std::size_t>(kM) * kH, 0.3f);
    std::vector<float> h_s2(kE, 0.07f);
    DevVec<std::int32_t> dexp(h_exp), doffsets(kE + 1), dsorted(kM * kTopK);
    DevVec<float> dw(h_w), dx(h_x), ds2(h_s2);
    DevVec<float> dact_ref(static_cast<std::size_t>(kM) * kTopK * kFfe),
        dact_grp(static_cast<std::size_t>(kM) * kTopK * kFfe);
    DevVec<float> ddown_out(static_cast<std::size_t>(kM) * kTopK * kH);
    DevVec<float> dout_ref(static_cast<std::size_t>(kM) * kH), dout_grp(static_cast<std::size_t>(kM) * kH);

    std::uniform_int_distribution<int> bd(0, 255), de(2, 9), dm(0, 7);
    auto rand_u8 = [&](std::size_t n) {
      std::vector<std::uint8_t> v(n);
      for (auto& b : v) b = static_cast<std::uint8_t>(bd(rng));
      return v;
    };
    auto rand_e4m3 = [&](std::size_t n) {
      std::vector<std::uint8_t> v(n);
      for (auto& b : v) b = static_cast<std::uint8_t>((de(rng) << 3) | dm(rng));
      return v;
    };
    auto code_stride = [](ElasticWeightFormat fmt, int out_f, int in_f) -> std::size_t {
      if (fmt == ElasticWeightFormat::Nvfp4) return static_cast<std::size_t>(out_f) * (in_f / 2);
      if (fmt == ElasticWeightFormat::Atlas3) return static_cast<std::size_t>(out_f) * (in_f * 3 / 8);
      return static_cast<std::size_t>(out_f) * (in_f / 4);
    };
    struct Combo {
      const char* name;
      ElasticWeightFormat g, u, d;
    };
    const Combo combos[] = {
        {"NVFP4/NVFP4/NVFP4", ElasticWeightFormat::Nvfp4, ElasticWeightFormat::Nvfp4, ElasticWeightFormat::Nvfp4},
        {"ATLAS3/ATLAS3/ATLAS3", ElasticWeightFormat::Atlas3, ElasticWeightFormat::Atlas3, ElasticWeightFormat::Atlas3},
        {"ATLAS2/ATLAS2/ATLAS2", ElasticWeightFormat::Atlas2, ElasticWeightFormat::Atlas2, ElasticWeightFormat::Atlas2},
        {"NVFP4/ATLAS2/ATLAS3", ElasticWeightFormat::Nvfp4, ElasticWeightFormat::Atlas2, ElasticWeightFormat::Atlas3},
    };
    for (const auto& cb : combos) {
      const std::size_t gc_s = code_stride(cb.g, kFfe, kH), uc_s = code_stride(cb.u, kFfe, kH),
                        dc_s = code_stride(cb.d, kH, kFfe);
      const std::size_t gs_s = static_cast<std::size_t>(kFfe) * (kH / 16),
                        us_s = static_cast<std::size_t>(kFfe) * (kH / 16),
                        ds_s = static_cast<std::size_t>(kH) * (kFfe / 16);
      DevVec<std::uint8_t> dgc(rand_u8(kE * gc_s)), dgs(rand_e4m3(kE * gs_s));
      DevVec<std::uint8_t> duc(rand_u8(kE * uc_s)), dus(rand_e4m3(kE * us_s));
      DevVec<std::uint8_t> ddc(rand_u8(kE * dc_s)), dds(rand_e4m3(kE * ds_s));

      elastic_moe_gate_up_swiglu_topk_batched_f32_cuda(cb.g, dgc.p, dgs.p, ds2.p, gc_s, gs_s, cb.u, duc.p, dus.p, ds2.p,
                                                       uc_s, us_s, dexp.p, dx.p, dact_ref.p, kM, kTopK, kE, kFfe, kH,
                                                       stream);
      elastic_moe_down_reduce_topk_batched_f32_cuda(cb.d, ddc.p, dds.p, ds2.p, dc_s, ds_s, dexp.p, dw.p, dact_ref.p,
                                                    dout_ref.p, kM, kTopK, kE, kH, kFfe, stream);
      moe_group_tokens_by_expert_cuda(dexp.p, kM, kTopK, kE, doffsets.p, dsorted.p, stream);
      elastic_moe_gate_up_swiglu_grouped_f32_cuda(cb.g, dgc.p, dgs.p, ds2.p, gc_s, gs_s, cb.u, duc.p, dus.p, ds2.p,
                                                  uc_s, us_s, doffsets.p, dsorted.p, dx.p, dact_grp.p, kTopK, kE, kFfe,
                                                  kH, stream);
      elastic_moe_down_grouped_f32_cuda(cb.d, ddc.p, dds.p, ds2.p, dc_s, ds_s, doffsets.p, dsorted.p, dact_grp.p,
                                        ddown_out.p, kE, kH, kFfe, stream);
      moe_weighted_reduce_topk_f32_cuda(dexp.p, dw.p, ddown_out.p, dout_grp.p, kM, kTopK, kE, kH, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      const float act_d = max_abs_diff(dact_ref.to_host(), dact_grp.to_host());
      const float out_d = max_abs_diff(dout_ref.to_host(), dout_grp.to_host());
      std::printf("  Grouped MoE kTM=16 (M=%d) %-20s: act_diff=%.3e out_diff=%.3e\n", kM, cb.name, act_d, out_d);
      CHECK(act_d <= 1e-6f);
      CHECK(out_d <= 1e-6f);
    }
  }

  // 4b. TensorCore WMMA BF16-dequant Grouped Elastic MoE parity (all 4 format triples):
  //     - Ragged M=64, E=64, top_k=10, H=256, ff_e=128 (exercises tile_m <16, =16, 17..31, =32, >32, and empty experts)
  //     - Boundary N % 64 != 0 shape (M=40, E=16, top_k=4, H=160, ff_e=80)
  //     - Production qwen4exp shape (M=1024, top_k=10, E=512, H=2560, ff_e=640)
  {
    auto fill_rand_u8_fast = [](std::vector<std::uint8_t>& v, std::uint64_t seed) {
      std::uint64_t s = seed ? seed : 0x9e3779b97f4a7c15ull;
      auto next64 = [&]() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 0x2545f4914f6cdd1dull;
      };
      const std::size_t n8 = v.size() / 8;
      auto* p64 = reinterpret_cast<std::uint64_t*>(v.data());
      for (std::size_t i = 0; i < n8; ++i) p64[i] = next64();
      for (std::size_t i = n8 * 8; i < v.size(); ++i) v[i] = static_cast<std::uint8_t>(next64() & 0xffu);
    };
    auto fill_rand_e4m3_fast = [](std::vector<std::uint8_t>& v, std::uint64_t seed) {
      std::uint64_t s = seed ? seed : 0xd1b54a32d192ed03ull;
      auto next64 = [&]() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 0x2545f4914f6cdd1dull;
      };
      // Positive E4M3FN scales in exponent [2..9] (0x10..0x4f, safe finite dynamic range).
      const std::size_t n = v.size();
      std::size_t i = 0;
      for (; i + 8 <= n; i += 8) {
        std::uint64_t r = next64();
        for (int j = 0; j < 8; ++j) {
          const std::uint8_t b = static_cast<std::uint8_t>((r >> (8 * j)) & 0x3fu);
          v[i + static_cast<std::size_t>(j)] = static_cast<std::uint8_t>(0x10u + b);
        }
      }
      for (; i < n; ++i) v[i] = static_cast<std::uint8_t>(0x10u + (next64() & 0x3fu));
    };
    auto code_stride = [](ElasticWeightFormat fmt, int out_f, int in_f) -> std::size_t {
      if (fmt == ElasticWeightFormat::Nvfp4) return static_cast<std::size_t>(out_f) * (in_f / 2);
      if (fmt == ElasticWeightFormat::Atlas3) return static_cast<std::size_t>(out_f) * (in_f * 3 / 8);
      return static_cast<std::size_t>(out_f) * (in_f / 4);
    };
    auto rel_err_checked = [](const std::vector<float>& ref, const std::vector<float>& got, float& max_abs_out) {
      CHECK(!ref.empty() && ref.size() == got.size());
      float max_abs = 0.0f;
      float ref_max = 1e-6f;
      for (std::size_t i = 0; i < ref.size(); ++i) {
        CHECK(std::isfinite(ref[i]) && std::isfinite(got[i]));
        max_abs = std::max(max_abs, std::fabs(ref[i] - got[i]));
        ref_max = std::max(ref_max, std::fabs(ref[i]));
      }
      max_abs_out = max_abs;
      return max_abs / ref_max;
    };
    struct TcCombo {
      const char* name;
      ElasticWeightFormat g, u, d;
    };
    const TcCombo combos[] = {
        {"NVFP4/NVFP4/NVFP4", ElasticWeightFormat::Nvfp4, ElasticWeightFormat::Nvfp4, ElasticWeightFormat::Nvfp4},
        {"ATLAS3/ATLAS3/ATLAS3", ElasticWeightFormat::Atlas3, ElasticWeightFormat::Atlas3, ElasticWeightFormat::Atlas3},
        {"ATLAS2/ATLAS2/ATLAS2", ElasticWeightFormat::Atlas2, ElasticWeightFormat::Atlas2, ElasticWeightFormat::Atlas2},
        {"NVFP4/ATLAS2/ATLAS3", ElasticWeightFormat::Nvfp4, ElasticWeightFormat::Atlas2, ElasticWeightFormat::Atlas3},
    };

    auto run_tc_parity_case = [&](const char* tag, int kM, int kTopK, int kE, int kH, int kFfe,
                                  const std::vector<std::int32_t>& h_exp, const std::vector<float>& h_w,
                                  std::uint64_t seed_base) {
      const auto h_x = rand_f32(rng, static_cast<std::size_t>(kM) * kH, 0.25f);
      std::vector<float> h_s2(static_cast<std::size_t>(kE));
      for (int e = 0; e < kE; ++e) h_s2[static_cast<std::size_t>(e)] = 0.02f + 0.0003f * static_cast<float>(e % 64);

      DevVec<std::int32_t> dexp(h_exp), doffsets(static_cast<std::size_t>(kE) + 1),
          dsorted(static_cast<std::size_t>(kM) * kTopK);
      DevVec<float> dw(h_w), dx(h_x), ds2(h_s2);
      DevVec<float> dact_ref(static_cast<std::size_t>(kM) * kTopK * kFfe);
      DevVec<float> dact_tc(static_cast<std::size_t>(kM) * kTopK * kFfe);
      DevVec<float> ddown_ref(static_cast<std::size_t>(kM) * kTopK * kH);
      DevVec<float> ddown_tc(static_cast<std::size_t>(kM) * kTopK * kH);
      DevVec<float> dout_ref(static_cast<std::size_t>(kM) * kH);
      DevVec<float> dout_tc(static_cast<std::size_t>(kM) * kH);

      moe_group_tokens_by_expert_cuda(dexp.p, kM, kTopK, kE, doffsets.p, dsorted.p, stream);

      std::uint64_t cseed = seed_base;
      for (const auto& cb : combos) {
        const std::size_t gc_s = code_stride(cb.g, kFfe, kH);
        const std::size_t uc_s = code_stride(cb.u, kFfe, kH);
        const std::size_t dc_s = code_stride(cb.d, kH, kFfe);
        const std::size_t gs_s = static_cast<std::size_t>(kFfe) * (kH / 16);
        const std::size_t us_s = static_cast<std::size_t>(kFfe) * (kH / 16);
        const std::size_t ds_s = static_cast<std::size_t>(kH) * (kFfe / 16);

        std::vector<std::uint8_t> hgc(static_cast<std::size_t>(kE) * gc_s);
        std::vector<std::uint8_t> hgs(static_cast<std::size_t>(kE) * gs_s);
        std::vector<std::uint8_t> huc(static_cast<std::size_t>(kE) * uc_s);
        std::vector<std::uint8_t> hus(static_cast<std::size_t>(kE) * us_s);
        std::vector<std::uint8_t> hdc(static_cast<std::size_t>(kE) * dc_s);
        std::vector<std::uint8_t> hds(static_cast<std::size_t>(kE) * ds_s);
        fill_rand_u8_fast(hgc, cseed + 1);
        fill_rand_e4m3_fast(hgs, cseed + 2);
        fill_rand_u8_fast(huc, cseed + 3);
        fill_rand_e4m3_fast(hus, cseed + 4);
        fill_rand_u8_fast(hdc, cseed + 5);
        fill_rand_e4m3_fast(hds, cseed + 6);
        cseed += 17;

        DevVec<std::uint8_t> dgc(hgc), dgs(hgs), duc(huc), dus(hus), ddc(hdc), dds(hds);

        // FP32 exact grouped reference
        elastic_moe_gate_up_swiglu_grouped_f32_cuda(cb.g, dgc.p, dgs.p, ds2.p, gc_s, gs_s, cb.u, duc.p, dus.p, ds2.p,
                                                    uc_s, us_s, doffsets.p, dsorted.p, dx.p, dact_ref.p, kTopK, kE,
                                                    kFfe, kH, stream);
        elastic_moe_down_grouped_f32_cuda(cb.d, ddc.p, dds.p, ds2.p, dc_s, ds_s, doffsets.p, dsorted.p, dact_ref.p,
                                          ddown_ref.p, kE, kH, kFfe, stream);
        moe_weighted_reduce_topk_f32_cuda(dexp.p, dw.p, ddown_ref.p, dout_ref.p, kM, kTopK, kE, kH, stream);

        // TensorCore WMMA BF16-dequant grouped path
        elastic_moe_gate_up_swiglu_grouped_tc_f32_cuda(cb.g, dgc.p, dgs.p, ds2.p, gc_s, gs_s, cb.u, duc.p, dus.p, ds2.p,
                                                       uc_s, us_s, doffsets.p, dsorted.p, dx.p, dact_tc.p, kTopK, kE,
                                                       kFfe, kH, stream);
        elastic_moe_down_grouped_tc_f32_cuda(cb.d, ddc.p, dds.p, ds2.p, dc_s, ds_s, doffsets.p, dsorted.p, dact_tc.p,
                                             ddown_tc.p, kE, kH, kFfe, stream);
        moe_weighted_reduce_topk_f32_cuda(dexp.p, dw.p, ddown_tc.p, dout_tc.p, kM, kTopK, kE, kH, stream);

        CUDA_CHECK(cudaStreamSynchronize(stream));
        float act_abs = 0.0f, out_abs = 0.0f;
        const float act_rel = rel_err_checked(dact_ref.to_host(), dact_tc.to_host(), act_abs);
        const float out_rel = rel_err_checked(dout_ref.to_host(), dout_tc.to_host(), out_abs);
        std::printf("  TC WMMA MoE [%s] %-20s: act_rel=%.5f (abs=%.3e) out_rel=%.5f (abs=%.3e)\n", tag, cb.name,
                    act_rel, act_abs, out_rel, out_abs);
        CHECK(act_rel <= 0.015f);
        CHECK(out_rel <= 0.015f);
      }
    };

    // Case 1: Ragged M=64, top_k=10, E=64, H=256, ff_e=128
    // Covers tile_m <16 (e=4: 7), =16 (e=3: 16), 17..31 (e=2: 23), =32 (e=1: 32), >32 (e=0: 49), and empty experts (48..63)!
    {
      constexpr int kM = 64, kTopK = 10, kE = 64, kH = 256, kFfe = 128;
      std::vector<std::int32_t> h_exp(static_cast<std::size_t>(kM) * kTopK);
      std::vector<float> h_w(static_cast<std::size_t>(kM) * kTopK);
      std::uniform_real_distribution<float> wdist(0.05f, 0.35f);
      std::uniform_int_distribution<int> warm_dist(5, 47);
      for (int t = 0; t < kM; ++t) {
        std::vector<int> chosen;
        chosen.reserve(kTopK);
        if (t < 49) chosen.push_back(0);  // 49 tokens -> BM=32 + 17 (>32, 2nd tile has has_m1=true)
        if (t < 32) chosen.push_back(1);  // 32 tokens -> exact BM=32
        if (t < 23) chosen.push_back(2);  // 23 tokens -> 17..31 (1 tile, has_m1=true)
        if (t < 16) chosen.push_back(3);  // 16 tokens -> exact 16 (has_m1=false)
        if (t < 7) chosen.push_back(4);   // 7 tokens  -> <16 (has_m1=false)
        while (static_cast<int>(chosen.size()) < kTopK) {
          const int cand = warm_dist(rng);
          if (std::find(chosen.begin(), chosen.end(), cand) == chosen.end()) chosen.push_back(cand);
        }
        float wsum = 0.0f;
        for (int k = 0; k < kTopK; ++k) {
          h_exp[static_cast<std::size_t>(t) * kTopK + k] = chosen[static_cast<std::size_t>(k)];
          h_w[static_cast<std::size_t>(t) * kTopK + k] = wdist(rng);
          wsum += h_w[static_cast<std::size_t>(t) * kTopK + k];
        }
        for (int k = 0; k < kTopK; ++k) h_w[static_cast<std::size_t>(t) * kTopK + k] /= wsum;
      }
      run_tc_parity_case("M=64 ragged", kM, kTopK, kE, kH, kFfe, h_exp, h_w, 1001ull);
    }

    // Case 2: Non-64-multiple boundary tile (H=160, ff_e=80 -> N % 64 != 0, N % 16 == 0, K % 32 == 0)
    {
      constexpr int kM = 40, kTopK = 4, kE = 16, kH = 160, kFfe = 80;
      std::vector<std::int32_t> h_exp(static_cast<std::size_t>(kM) * kTopK);
      std::vector<float> h_w(static_cast<std::size_t>(kM) * kTopK);
      std::uniform_real_distribution<float> wdist(0.1f, 0.4f);
      std::uniform_int_distribution<int> edist(2, 11);
      for (int t = 0; t < kM; ++t) {
        std::vector<int> chosen;
        if (t < 35) chosen.push_back(0);
        if (t < 19) chosen.push_back(1);
        while (static_cast<int>(chosen.size()) < kTopK) {
          const int cand = edist(rng);
          if (std::find(chosen.begin(), chosen.end(), cand) == chosen.end()) chosen.push_back(cand);
        }
        float wsum = 0.0f;
        for (int k = 0; k < kTopK; ++k) {
          h_exp[static_cast<std::size_t>(t) * kTopK + k] = chosen[static_cast<std::size_t>(k)];
          h_w[static_cast<std::size_t>(t) * kTopK + k] = wdist(rng);
          wsum += h_w[static_cast<std::size_t>(t) * kTopK + k];
        }
        for (int k = 0; k < kTopK; ++k) h_w[static_cast<std::size_t>(t) * kTopK + k] /= wsum;
      }
      run_tc_parity_case("M=40 N%64!=0", kM, kTopK, kE, kH, kFfe, h_exp, h_w, 2002ull);
    }

    // Case 3: Production qwen4exp shape M=1024, top_k=10, E=512, H=2560, ff_e=640 (all 4 format triples!)
    {
      constexpr int kM = 1024, kTopK = 10, kE = 512, kH = 2560, kFfe = 640;
      std::vector<std::int32_t> h_exp(static_cast<std::size_t>(kM) * kTopK);
      std::vector<float> h_w(static_cast<std::size_t>(kM) * kTopK);
      std::uniform_real_distribution<float> wdist(0.05f, 0.25f);
      std::uniform_int_distribution<int> edist(0, kE - 1);
      for (int t = 0; t < kM; ++t) {
        float wsum = 0.0f;
        for (int k = 0; k < kTopK; ++k) {
          int cand = (t < 80 && k == 0) ? 0 : edist(rng);
          // Avoid duplicate expert within the same token's top-k.
          bool dup = true;
          while (dup) {
            dup = false;
            for (int j = 0; j < k; ++j) {
              if (h_exp[static_cast<std::size_t>(t) * kTopK + j] == cand) {
                dup = true;
                cand = (cand + 1) % kE;
                break;
              }
            }
          }
          h_exp[static_cast<std::size_t>(t) * kTopK + k] = cand;
          h_w[static_cast<std::size_t>(t) * kTopK + k] = wdist(rng);
          wsum += h_w[static_cast<std::size_t>(t) * kTopK + k];
        }
        for (int k = 0; k < kTopK; ++k) h_w[static_cast<std::size_t>(t) * kTopK + k] /= wsum;
      }
      run_tc_parity_case("M=1024 prod", kM, kTopK, kE, kH, kFfe, h_exp, h_w, 3003ull);
    }
  }

  // 5. Production-geometry micro-kernel timing (M=256 on active GPU)
  {
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    auto time_ms = [&](auto&& fn, int iters) -> float {
      fn();
      CUDA_CHECK(cudaStreamSynchronize(stream));
      CUDA_CHECK(cudaEventRecord(ev0, stream));
      for (int i = 0; i < iters; ++i) fn();
      CUDA_CHECK(cudaEventRecord(ev1, stream));
      CUDA_CHECK(cudaEventSynchronize(ev1));
      float ms = 0.0f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
      return ms / static_cast<float>(iters);
    };

    constexpr int kBM = 256;
    // 5a. GDN SMEM prefill vs 256x step (vh=48, kh=16, hd=128)
    {
      constexpr int kKh = 16, kVh = 48, kHd = 128, kCk = 4;
      const int cdim = 2 * kKh * kHd + kVh * kHd, vdim = kVh * kHd;
      DevVec<float> dqkv(static_cast<std::size_t>(kBM) * cdim), dz(static_cast<std::size_t>(kBM) * vdim);
      DevVec<float> dal(static_cast<std::size_t>(kBM) * kVh), dbe(static_cast<std::size_t>(kBM) * kVh);
      DevVec<float> dwc(static_cast<std::size_t>(cdim) * kCk), ddtb(kVh), da(kVh), dnw(kHd);
      DevVec<float> dcst(static_cast<std::size_t>(kCk) * cdim), drst(static_cast<std::size_t>(kVh) * kHd * kHd);
      DevVec<float> dtmp(static_cast<std::size_t>(kBM) * cdim), dout(static_cast<std::size_t>(kBM) * vdim);
      CUDA_CHECK(cudaMemsetAsync(dqkv.p, 0, dqkv.n * sizeof(float), stream));
      CUDA_CHECK(cudaMemsetAsync(dz.p, 0, dz.n * sizeof(float), stream));
      CUDA_CHECK(cudaMemsetAsync(dal.p, 0, dal.n * sizeof(float), stream));
      CUDA_CHECK(cudaMemsetAsync(dbe.p, 0, dbe.n * sizeof(float), stream));
      CUDA_CHECK(cudaMemsetAsync(dwc.p, 0, dwc.n * sizeof(float), stream));
      CUDA_CHECK(cudaMemsetAsync(ddtb.p, 0, ddtb.n * sizeof(float), stream));
      CUDA_CHECK(cudaMemsetAsync(da.p, 0, da.n * sizeof(float), stream));
      CUDA_CHECK(cudaMemsetAsync(dnw.p, 0, dnw.n * sizeof(float), stream));
      CUDA_CHECK(cudaMemsetAsync(dcst.p, 0, dcst.n * sizeof(float), stream));
      CUDA_CHECK(cudaMemsetAsync(drst.p, 0, drst.n * sizeof(float), stream));
      const float gdn_smem_ms = time_ms(
          [&]() {
            gdn_prefill_sigmoid_f32_cuda(dqkv.p, dz.p, dal.p, dbe.p, dwc.p, ddtb.p, da.p, dnw.p, 1e-6f, kBM, kCk, kKh,
                                         kVh, kHd, dcst.p, drst.p, dtmp.p, dout.p, stream);
          },
          5);
      const float gdn_step_ms = time_ms(
          [&]() {
            for (int t = 0; t < kBM; ++t) {
              gdn_step_sigmoid_f32_cuda(dqkv.p + static_cast<std::size_t>(t) * cdim,
                                        dz.p + static_cast<std::size_t>(t) * vdim, dal.p + t * kVh, dbe.p + t * kVh,
                                        dwc.p, ddtb.p, da.p, dnw.p, 1e-6f, kCk, kKh, kVh, kHd, dcst.p, drst.p, dtmp.p,
                                        dout.p + static_cast<std::size_t>(t) * vdim, stream);
            }
          },
          2);
      std::printf("  [bench M=256] GDN (vh=48,hd=128): smem=%.3f ms vs step=%.3f ms (%.2fx)\n", gdn_smem_ms, gdn_step_ms,
                  gdn_step_ms / std::max(gdn_smem_ms, 1e-6f));
    }

    // 5b. QSA BF16 batched vs legacy per-token (idx_h=4, idx_d=128, pos_offset=16384 -> 4160 blocks)
    {
      constexpr int kPosOff = 16384, kCr = 4, kTopK = 2048, kSparseW = kTopK + kCr - 1;
      constexpr int kIdxH = 4, kIdxD = 128, kRot = 64;
      const int total_ctx = kPosOff + kBM;
      const int max_blk = total_ctx / kCr;
      DevVec<float> diq(static_cast<std::size_t>(kBM) * kIdxH * kIdxD), dik(static_cast<std::size_t>(kBM) * kIdxD);
      DevVec<float> diqnw(kIdxD), diknw(kIdxD), dbscores(max_blk);
      DevVec<__nv_bfloat16> dikc(static_cast<std::size_t>(total_ctx) * kIdxD);
      DevVec<std::int32_t> dsel(static_cast<std::size_t>(kBM) * kSparseW);
      const std::size_t wf = qsa_indexer_prefill_work_floats(kBM, max_blk, kIdxH, kIdxD);
      DevVec<float> dwork(wf);
      CUDA_CHECK(cudaMemsetAsync(diq.p, 0, diq.n * sizeof(float), stream));
      CUDA_CHECK(cudaMemsetAsync(dik.p, 0, dik.n * sizeof(float), stream));
      CUDA_CHECK(cudaMemsetAsync(diqnw.p, 0, diqnw.n * sizeof(float), stream));
      CUDA_CHECK(cudaMemsetAsync(diknw.p, 0, diknw.n * sizeof(float), stream));
      CUDA_CHECK(cudaMemsetAsync(dikc.p, 0, dikc.n * sizeof(__nv_bfloat16), stream));
      const float qsa_bat_ms = time_ms(
          [&]() {
            qsa_indexer_prefill_select_bf16_cuda(diq.p, dik.p, diqnw.p, diknw.p, 1e-6f, 1e7f, kRot, kIdxH, kIdxD, kCr,
                                                 kTopK, kBM, kPosOff, dikc.p, dbscores.p, dsel.p, kSparseW, stream, -1,
                                                 nullptr, dwork.p, wf);
          },
          5);
      const float qsa_leg_ms = time_ms(
          [&]() {
            qsa_indexer_prefill_select_bf16_cuda(diq.p, dik.p, diqnw.p, diknw.p, 1e-6f, 1e7f, kRot, kIdxH, kIdxD, kCr,
                                                 kTopK, kBM, kPosOff, dikc.p, dbscores.p, dsel.p, kSparseW, stream, -1,
                                                 nullptr, nullptr, 0);
          },
          2);
      std::printf("  [bench M=256] QSA BF16 (ctx=16K,w=2051): batched=%.3f ms vs legacy=%.3f ms (%.2fx)\n", qsa_bat_ms,
                  qsa_leg_ms, qsa_leg_ms / std::max(qsa_bat_ms, 1e-6f));
    }

    // 5c. Fast hd256 GQA BF16 (nh=24, nkvh=2, hd=256, n_sel=2051)
    {
      constexpr int kNh = 24, kNkvh = 2, kHd = 256, kRot = 64, kSparseW = 2051, kPosOff = 4096;
      const int total_ctx = kPosOff + kBM;
      std::vector<std::int32_t> hsel(static_cast<std::size_t>(kBM) * kSparseW);
      for (int t = 0; t < kBM; ++t) {
        for (int j = 0; j < kSparseW; ++j) hsel[static_cast<std::size_t>(t) * kSparseW + j] = j * 2;
      }
      DevVec<std::int32_t> dsel(hsel);
      DevVec<float> dqg(static_cast<std::size_t>(kBM) * kNh * 2 * kHd);
      DevVec<float> dkr(static_cast<std::size_t>(kBM) * kNkvh * kHd), dvr(static_cast<std::size_t>(kBM) * kNkvh * kHd);
      DevVec<float> dqnw(kHd), dknw(kHd), dqs(static_cast<std::size_t>(kBM) * kNh * kHd),
          dgs(static_cast<std::size_t>(kBM) * kNh * kHd), dout(static_cast<std::size_t>(kBM) * kNh * kHd);
      DevVec<__nv_bfloat16> dkc(static_cast<std::size_t>(total_ctx) * kNkvh * kHd),
          dvc(static_cast<std::size_t>(total_ctx) * kNkvh * kHd);
      CUDA_CHECK(cudaMemsetAsync(dqg.p, 0, dqg.n * sizeof(float), stream));
      CUDA_CHECK(cudaMemsetAsync(dkr.p, 0, dkr.n * sizeof(float), stream));
      CUDA_CHECK(cudaMemsetAsync(dvr.p, 0, dvr.n * sizeof(float), stream));
      CUDA_CHECK(cudaMemsetAsync(dqnw.p, 0, dqnw.n * sizeof(float), stream));
      CUDA_CHECK(cudaMemsetAsync(dknw.p, 0, dknw.n * sizeof(float), stream));
      CUDA_CHECK(cudaMemsetAsync(dkc.p, 0, dkc.n * sizeof(__nv_bfloat16), stream));
      CUDA_CHECK(cudaMemsetAsync(dvc.p, 0, dvc.n * sizeof(__nv_bfloat16), stream));
      const float gqa_ms = time_ms(
          [&]() {
            full_attn_qsa_prefill_bf16_cuda(dqg.p, dkr.p, dvr.p, dqnw.p, dknw.p, 1e-6f, 1e7f, kNh, kNkvh, kHd, kRot,
                                            kBM, kPosOff, dsel.p, kSparseW, kSparseW, dkc.p, dvc.p, dqs.p, dgs.p,
                                            dout.p, stream);
          },
          5);
      std::printf("  [bench M=256] Fast hd256 GQA BF16 (nh=24,nkvh=2,w=2051): %.3f ms\n", gqa_ms);
    }

    // 5d. Grouped Elastic MoE micro-benchmarks: ungrouped vs FP32 grouped kTM=16 vs TC WMMA grouped
    //     at BOTH M=256 AND production M=1024 (E=512, top_k=10, H=2560, ff_e=640, NVFP4) + sub-kernel breakdown!
    {
      constexpr int kE = 512, kTopK = 10, kH = 2560, kFfe = 640;
      const std::size_t gc_s = static_cast<std::size_t>(kFfe) * (kH / 2);
      const std::size_t gs_s = static_cast<std::size_t>(kFfe) * (kH / 16);
      const std::size_t dc_s = static_cast<std::size_t>(kH) * (kFfe / 2);
      const std::size_t ds_s = static_cast<std::size_t>(kH) * (kFfe / 16);
      DevVec<float> ds2(std::vector<float>(kE, 0.05f));
      DevVec<std::uint8_t> dgc(static_cast<std::size_t>(kE) * gc_s), dgs(static_cast<std::size_t>(kE) * gs_s);
      DevVec<std::uint8_t> duc(static_cast<std::size_t>(kE) * gc_s), dus(static_cast<std::size_t>(kE) * gs_s);
      DevVec<std::uint8_t> ddc(static_cast<std::size_t>(kE) * dc_s), dds(static_cast<std::size_t>(kE) * ds_s);
      CUDA_CHECK(cudaMemsetAsync(dgc.p, 0x33, dgc.n, stream));
      CUDA_CHECK(cudaMemsetAsync(dgs.p, 0x38, dgs.n, stream));
      CUDA_CHECK(cudaMemsetAsync(duc.p, 0x33, duc.n, stream));
      CUDA_CHECK(cudaMemsetAsync(dus.p, 0x38, dus.n, stream));
      CUDA_CHECK(cudaMemsetAsync(ddc.p, 0x33, ddc.n, stream));
      CUDA_CHECK(cudaMemsetAsync(dds.p, 0x38, dds.n, stream));
      DevVec<std::int32_t> doff(kE + 1);

      for (int bm : {256, 1024}) {
        std::vector<std::int32_t> hexp(static_cast<std::size_t>(bm) * kTopK);
        std::vector<float> hw(static_cast<std::size_t>(bm) * kTopK, 0.1f);
        std::uniform_int_distribution<int> ed(0, kE - 1);
        for (auto& e : hexp) e = ed(rng);
        DevVec<std::int32_t> dexp(hexp), dsorted(static_cast<std::size_t>(bm) * kTopK);
        DevVec<float> dw(hw), dx(static_cast<std::size_t>(bm) * kH);
        DevVec<float> dact(static_cast<std::size_t>(bm) * kTopK * kFfe);
        DevVec<float> ddown(static_cast<std::size_t>(bm) * kTopK * kH), dout(static_cast<std::size_t>(bm) * kH);
        CUDA_CHECK(cudaMemsetAsync(dx.p, 0, dx.n * sizeof(float), stream));

        const int tc_iters = (bm == 1024) ? 5 : 8;
        const int grp_iters = (bm == 1024) ? 3 : 5;
        const int ung_iters = (bm == 1024) ? 2 : 3;

        const float moe_tc_ms = time_ms(
            [&]() {
              moe_group_tokens_by_expert_cuda(dexp.p, bm, kTopK, kE, doff.p, dsorted.p, stream);
              elastic_moe_gate_up_swiglu_grouped_tc_f32_cuda(
                  ElasticWeightFormat::Nvfp4, dgc.p, dgs.p, ds2.p, gc_s, gs_s, ElasticWeightFormat::Nvfp4, duc.p, dus.p,
                  ds2.p, gc_s, gs_s, doff.p, dsorted.p, dx.p, dact.p, kTopK, kE, kFfe, kH, stream);
              elastic_moe_down_grouped_tc_f32_cuda(ElasticWeightFormat::Nvfp4, ddc.p, dds.p, ds2.p, dc_s, ds_s, doff.p,
                                                   dsorted.p, dact.p, ddown.p, kE, kH, kFfe, stream);
              moe_weighted_reduce_topk_f32_cuda(dexp.p, dw.p, ddown.p, dout.p, bm, kTopK, kE, kH, stream);
            },
            tc_iters);
        const float grp_sort_ms = time_ms(
            [&]() { moe_group_tokens_by_expert_cuda(dexp.p, bm, kTopK, kE, doff.p, dsorted.p, stream); }, 10);
        const float tc_gu_ms = time_ms(
            [&]() {
              elastic_moe_gate_up_swiglu_grouped_tc_f32_cuda(
                  ElasticWeightFormat::Nvfp4, dgc.p, dgs.p, ds2.p, gc_s, gs_s, ElasticWeightFormat::Nvfp4, duc.p, dus.p,
                  ds2.p, gc_s, gs_s, doff.p, dsorted.p, dx.p, dact.p, kTopK, kE, kFfe, kH, stream);
            },
            tc_iters);
        const float tc_dn_ms = time_ms(
            [&]() {
              elastic_moe_down_grouped_tc_f32_cuda(ElasticWeightFormat::Nvfp4, ddc.p, dds.p, ds2.p, dc_s, ds_s, doff.p,
                                                   dsorted.p, dact.p, ddown.p, kE, kH, kFfe, stream);
            },
            tc_iters);
        const float red_ms = time_ms(
            [&]() { moe_weighted_reduce_topk_f32_cuda(dexp.p, dw.p, ddown.p, dout.p, bm, kTopK, kE, kH, stream); }, 10);
        const float moe_grp_ms = time_ms(
            [&]() {
              moe_group_tokens_by_expert_cuda(dexp.p, bm, kTopK, kE, doff.p, dsorted.p, stream);
              elastic_moe_gate_up_swiglu_grouped_f32_cuda(ElasticWeightFormat::Nvfp4, dgc.p, dgs.p, ds2.p, gc_s, gs_s,
                                                          ElasticWeightFormat::Nvfp4, duc.p, dus.p, ds2.p, gc_s, gs_s,
                                                          doff.p, dsorted.p, dx.p, dact.p, kTopK, kE, kFfe, kH, stream);
              elastic_moe_down_grouped_f32_cuda(ElasticWeightFormat::Nvfp4, ddc.p, dds.p, ds2.p, dc_s, ds_s, doff.p,
                                                dsorted.p, dact.p, ddown.p, kE, kH, kFfe, stream);
              moe_weighted_reduce_topk_f32_cuda(dexp.p, dw.p, ddown.p, dout.p, bm, kTopK, kE, kH, stream);
            },
            grp_iters);
        const float moe_ung_ms = time_ms(
            [&]() {
              elastic_moe_gate_up_swiglu_topk_batched_f32_cuda(ElasticWeightFormat::Nvfp4, dgc.p, dgs.p, ds2.p, gc_s,
                                                               gs_s, ElasticWeightFormat::Nvfp4, duc.p, dus.p, ds2.p,
                                                               gc_s, gs_s, dexp.p, dx.p, dact.p, bm, kTopK, kE, kFfe,
                                                               kH, stream);
              elastic_moe_down_reduce_topk_batched_f32_cuda(ElasticWeightFormat::Nvfp4, ddc.p, dds.p, ds2.p, dc_s, ds_s,
                                                            dexp.p, dw.p, dact.p, dout.p, bm, kTopK, kE, kH, kFfe,
                                                            stream);
            },
            ung_iters);
        std::printf(
            "  [bench M=%4d] MoE NVFP4 (E=512,k=10,H=2560,ff=640): tc_wmma=%.3f ms vs fp32_grp=%.3f ms (%.2fx) vs "
            "ungrouped=%.3f ms (%.2fx)\n",
            bm, moe_tc_ms, moe_grp_ms, moe_grp_ms / std::max(moe_tc_ms, 1e-6f), moe_ung_ms,
            moe_ung_ms / std::max(moe_tc_ms, 1e-6f));
        std::printf("                 breakdown: group=%.3f ms  tc_gate_up=%.3f ms  tc_down=%.3f ms  reduce=%.3f ms\n",
                    grp_sort_ms, tc_gu_ms, tc_dn_ms, red_ms);
      }
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
  }

  std::printf("PASS test_prefill_optimizations_parity_and_bench\n");
}

void test_pooled_qsa_rings_fused_pairs_and_kv_q4(std::mt19937& rng, cudaStream_t stream) {
  const bool under_san = (std::getenv("INGINE_UNDER_SANITIZER") != nullptr);

  // 1. Fused FP8 & Elastic (NVFP4/ATLAS3/ATLAS2) pair linears: 0-ULP bit-exact vs 2 separate calls.
  {
    constexpr int kIn = 512;
    constexpr int kOutA = 128;
    constexpr int kOutB = 64;
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::vector<std::uint8_t> wa(static_cast<std::size_t>(kOutA) * kIn);
    std::vector<std::uint8_t> wb(static_cast<std::size_t>(kOutB) * kIn);
    for (auto& b : wa) b = static_cast<std::uint8_t>(byte_dist(rng) & 0x77);
    for (auto& b : wb) b = static_cast<std::uint8_t>(byte_dist(rng) & 0x77);
    DevVec<std::uint8_t> dwa(wa), dwb(wb);
    for (int m : {1, 12}) {
      const auto x = rand_f32(rng, static_cast<std::size_t>(m) * kIn, 0.35f);
      DevVec<float> dx(x), dya_ref(static_cast<std::size_t>(m) * kOutA), dyb_ref(static_cast<std::size_t>(m) * kOutB),
          dya_f(static_cast<std::size_t>(m) * kOutA), dyb_f(static_cast<std::size_t>(m) * kOutB);
      fp8_linear_f32_cuda(dwa.p, 0.125f, dx.p, dya_ref.p, m, kOutA, kIn, stream);
      fp8_linear_f32_cuda(dwb.p, 0.25f, dx.p, dyb_ref.p, m, kOutB, kIn, stream);
      fp8_linear_pair_f32_cuda(dwa.p, 0.125f, kOutA, dwb.p, 0.25f, kOutB, dx.p, dya_f.p, dyb_f.p, m, kIn, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      const auto ya0 = dya_ref.to_host(), ya1 = dya_f.to_host();
      const auto yb0 = dyb_ref.to_host(), yb1 = dyb_f.to_host();
      CHECK(std::memcmp(ya0.data(), ya1.data(), ya0.size() * sizeof(float)) == 0);
      CHECK(std::memcmp(yb0.data(), yb1.data(), yb0.size() * sizeof(float)) == 0);
    }

    for (ElasticWeightFormat fmt :
         {ElasticWeightFormat::Nvfp4, ElasticWeightFormat::Atlas3, ElasticWeightFormat::Atlas2}) {
      const std::size_t code_row_bytes =
          (fmt == ElasticWeightFormat::Nvfp4)
              ? static_cast<std::size_t>(kIn / 2)
              : (fmt == ElasticWeightFormat::Atlas3 ? static_cast<std::size_t>((kIn / 32) * 12)
                                                    : static_cast<std::size_t>(kIn / 4));
      const std::size_t scale_row_bytes =
          (fmt == ElasticWeightFormat::Atlas3) ? static_cast<std::size_t>(kIn / 32) : static_cast<std::size_t>(kIn / 16);
      std::vector<std::uint8_t> ca(static_cast<std::size_t>(kOutA) * code_row_bytes);
      std::vector<std::uint8_t> cb(static_cast<std::size_t>(kOutB) * code_row_bytes);
      std::vector<std::uint8_t> sa(static_cast<std::size_t>(kOutA) * scale_row_bytes);
      std::vector<std::uint8_t> sb(static_cast<std::size_t>(kOutB) * scale_row_bytes);
      for (auto& v : ca) v = static_cast<std::uint8_t>(byte_dist(rng));
      for (auto& v : cb) v = static_cast<std::uint8_t>(byte_dist(rng));
      for (auto& v : sa) v = static_cast<std::uint8_t>(0x30 + (byte_dist(rng) & 0x1f));
      for (auto& v : sb) v = static_cast<std::uint8_t>(0x30 + (byte_dist(rng) & 0x1f));
      DevVec<std::uint8_t> dca(ca), dcb(cb), dsa(sa), dsb(sb);
      for (int m : {1, 8}) {
        const auto x = rand_f32(rng, static_cast<std::size_t>(m) * kIn, 0.35f);
        DevVec<float> dx(x), dya_ref(static_cast<std::size_t>(m) * kOutA), dyb_ref(static_cast<std::size_t>(m) * kOutB),
            dya_f(static_cast<std::size_t>(m) * kOutA), dyb_f(static_cast<std::size_t>(m) * kOutB);
        elastic_linear_f32_cuda(fmt, dca.p, dsa.p, nullptr, 0.05f, dx.p, dya_ref.p, m, kOutA, kIn, stream);
        elastic_linear_f32_cuda(fmt, dcb.p, dsb.p, nullptr, 0.08f, dx.p, dyb_ref.p, m, kOutB, kIn, stream);
        elastic_linear_pair_f32_cuda(fmt, dca.p, dsa.p, 0.05f, kOutA, dcb.p, dsb.p, 0.08f, kOutB, dx.p, dya_f.p,
                                     dyb_f.p, m, kIn, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto ya0 = dya_ref.to_host(), ya1 = dya_f.to_host();
        const auto yb0 = dyb_ref.to_host(), yb1 = dyb_f.to_host();
        CHECK(std::memcmp(ya0.data(), ya1.data(), ya0.size() * sizeof(float)) == 0);
        CHECK(std::memcmp(yb0.data(), yb1.data(), yb0.size() * sizeof(float)) == 0);
      }
    }
  }

  // 2. 3-stream zero-copy dilated PLE conv1d ring: 0-ULP bit-exact vs shifting kernel over mixed chunks.
  {
    constexpr int kHcDim = 256;
    constexpr int kKern = 4;
    constexpr int kDil = 3;
    constexpr int kHist = (kKern - 1) * kDil;
    const std::vector<int> chunks = {1, 1, 1, 7, 1, 13, 2, 1, 5};
    int total_m = 0;
    for (int cm : chunks) total_m += cm;
    const auto h_in = rand_f32(rng, static_cast<std::size_t>(total_m) * kHcDim, 0.4f);
    const auto gated = rand_f32(rng, static_cast<std::size_t>(total_m) * kHcDim, 0.4f);
    const auto normed = rand_f32(rng, static_cast<std::size_t>(total_m) * kHcDim, 0.4f);
    const auto w_conv = rand_f32(rng, static_cast<std::size_t>(kHcDim) * kKern, 0.3f);
    DevVec<float> dh_in(h_in), dgated(gated), dnormed(normed), dw(w_conv);
    DevVec<float> dst_ref(static_cast<std::size_t>(kHist) * kHcDim);
    DevVec<float> dst_ring(static_cast<std::size_t>(kHist) * kHcDim);
    CUDA_CHECK(cudaMemsetAsync(dst_ref.p, 0, dst_ref.n * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(dst_ring.p, 0, dst_ring.n * sizeof(float), stream));
    DevVec<float> dout_ref(static_cast<std::size_t>(total_m) * kHcDim);
    DevVec<float> dout_ring(static_cast<std::size_t>(total_m) * kHcDim);

    std::int64_t pos = 0;
    for (int cm : chunks) {
      const std::size_t off = static_cast<std::size_t>(pos) * kHcDim;
      ple_conv_residual_prefill_f32_cuda(dh_in.p + off, dgated.p + off, dnormed.p + off, dw.p, dst_ref.p,
                                         dout_ref.p + off, cm, kHcDim, kKern, kDil, stream);
      ple_conv_residual_ring_prefill_f32_cuda(dh_in.p + off, dgated.p + off, dnormed.p + off, dw.p, dst_ring.p,
                                              dout_ring.p + off, cm, kHcDim, kKern, kDil, pos, stream);
      pos += cm;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto o0 = dout_ref.to_host(), o1 = dout_ring.to_host();
    CHECK(std::memcmp(o0.data(), o1.data(), o0.size() * sizeof(float)) == 0);
  }

  // 3. Coalesced zero-copy 3-tap GDN conv1d ring + full GDN sigmoid prefill: 0-ULP bit-exact over mixed chunks.
  {
    constexpr int kKern = 4;
    constexpr int kNkh = 4;
    constexpr int kNvh = 8;
    constexpr int kHd = 64;
    constexpr int kConvDim = 2 * kNkh * kHd + kNvh * kHd;
    constexpr int kVDim = kNvh * kHd;
    const std::vector<int> chunks = {1, 1, 1, 5, 1, 19, 1, 3};
    int total_m = 0;
    for (int cm : chunks) total_m += cm;
    const auto qkv = rand_f32(rng, static_cast<std::size_t>(total_m) * kConvDim, 0.3f);
    const auto z = rand_f32(rng, static_cast<std::size_t>(total_m) * kVDim, 0.3f);
    const auto alpha = rand_f32(rng, static_cast<std::size_t>(total_m) * kNvh, 0.2f);
    const auto beta = rand_f32(rng, static_cast<std::size_t>(total_m) * kNvh, 0.2f);
    const auto w_conv = rand_f32(rng, static_cast<std::size_t>(kConvDim) * kKern, 0.25f);
    const auto dt_bias = rand_f32(rng, kNvh, 0.1f);
    std::vector<float> a_neg(kNvh, -0.5f);
    std::vector<float> norm_w(kHd, 1.0f);
    DevVec<float> dqkv(qkv), dz(z), dalpha(alpha), dbeta(beta), dwc(w_conv), ddt(dt_bias), da(a_neg), dnw(norm_w);
    DevVec<float> dc_ref(static_cast<std::size_t>(kKern) * kConvDim);
    DevVec<float> dc_ring(static_cast<std::size_t>(kKern) * kConvDim);
    DevVec<float> dr_ref(static_cast<std::size_t>(kNvh) * kHd * kHd);
    DevVec<float> dr_ring(static_cast<std::size_t>(kNvh) * kHd * kHd);
    DevVec<float> dtmp(static_cast<std::size_t>(total_m) * kConvDim);
    DevVec<float> dout_ref(static_cast<std::size_t>(total_m) * kVDim);
    DevVec<float> dout_ring(static_cast<std::size_t>(total_m) * kVDim);
    CUDA_CHECK(cudaMemsetAsync(dc_ref.p, 0, dc_ref.n * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(dc_ring.p, 0, dc_ring.n * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(dr_ref.p, 0, dr_ref.n * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(dr_ring.p, 0, dr_ring.n * sizeof(float), stream));

    int off = 0;
    for (int cm : chunks) {
      gdn_prefill_sigmoid_f32_cuda(
          dqkv.p + static_cast<std::size_t>(off) * kConvDim, dz.p + static_cast<std::size_t>(off) * kVDim,
          dalpha.p + static_cast<std::size_t>(off) * kNvh, dbeta.p + static_cast<std::size_t>(off) * kNvh, dwc.p,
          ddt.p, da.p, dnw.p, 1e-6f, cm, kKern, kNkh, kNvh, kHd, dc_ref.p, dr_ref.p, dtmp.p,
          dout_ref.p + static_cast<std::size_t>(off) * kVDim, stream, /*use_conv_ring=*/false);
      gdn_prefill_sigmoid_f32_cuda(
          dqkv.p + static_cast<std::size_t>(off) * kConvDim, dz.p + static_cast<std::size_t>(off) * kVDim,
          dalpha.p + static_cast<std::size_t>(off) * kNvh, dbeta.p + static_cast<std::size_t>(off) * kNvh, dwc.p,
          ddt.p, da.p, dnw.p, 1e-6f, cm, kKern, kNkh, kNvh, kHd, dc_ring.p, dr_ring.p, dtmp.p,
          dout_ring.p + static_cast<std::size_t>(off) * kVDim, stream, /*use_conv_ring=*/true);
      off += cm;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto g0 = dout_ref.to_host(), g1 = dout_ring.to_host();
    const auto r0 = dr_ref.to_host(), r1 = dr_ring.to_host();
    CHECK(std::memcmp(g0.data(), g1.data(), g0.size() * sizeof(float)) == 0);
    CHECK(std::memcmp(r0.data(), r1.data(), r0.size() * sizeof(float)) == 0);
  }

  // 4. Immediate 4-token pooled QSA indexer + k-only below sparse_width + rewind clamp (BF16 & FP32).
  {
    constexpr int kIdxHeads = 4;
    constexpr int kIdxDim = 64;
    constexpr int kRotDim = 64;
    constexpr int kCr = 4;
    constexpr int kTopK = 16;  // sparse_width = 19
    constexpr int kSparseW = kTopK + kCr - 1;
    const std::vector<int> chunks = {5, 6, 8, 1, 13, 1, 1, 4};  // 19 below/at sparse_width, then sparse
    int total_m = 0;
    for (int cm : chunks) total_m += cm;
    const auto q_all = rand_f32(rng, static_cast<std::size_t>(total_m) * kIdxHeads * kIdxDim, 0.35f);
    const auto k_all = rand_f32(rng, static_cast<std::size_t>(total_m) * kIdxDim, 0.35f);
    std::vector<float> qn(kIdxDim, 1.0f), kn(kIdxDim, 1.0f);
    DevVec<float> dq(q_all), dk(k_all), dqn(qn), dkn(kn);
    const int max_blks = total_m / kCr;
    const std::size_t work_floats = qsa_indexer_prefill_work_floats(16, max_blks, kIdxHeads, kIdxDim);
    DevVec<float> dwork(work_floats), dbscores(static_cast<std::size_t>(max_blks + 1));
    DevVec<float> dpool(static_cast<std::size_t>(max_blks) * kIdxDim);
    DevVec<std::int32_t> dsel_ref(static_cast<std::size_t>(total_m) * kSparseW);
    DevVec<std::int32_t> dsel_pool(static_cast<std::size_t>(total_m) * kSparseW);
    CUDA_CHECK(cudaMemsetAsync(dsel_ref.p, 0, dsel_ref.n * sizeof(std::int32_t), stream));
    CUDA_CHECK(cudaMemsetAsync(dsel_pool.p, 0, dsel_pool.n * sizeof(std::int32_t), stream));

    // BF16 cache test
    {
      DevVec<__nv_bfloat16> dk_ref(static_cast<std::size_t>(total_m) * kIdxDim);
      DevVec<__nv_bfloat16> dk_pool(static_cast<std::size_t>(total_m) * kIdxDim);
      int valid_blks = 0;
      int pos = 0;
      for (int cm : chunks) {
        const float* q_ptr_pool = (pos + cm > kSparseW) ? (dq.p + static_cast<std::size_t>(pos) * kIdxHeads * kIdxDim) : nullptr;
        qsa_indexer_prefill_select_bf16_cuda(
            dq.p + static_cast<std::size_t>(pos) * kIdxHeads * kIdxDim,
            dk.p + static_cast<std::size_t>(pos) * kIdxDim, dqn.p, dkn.p, 1e-6f, 10000.0f, kRotDim, kIdxHeads, kIdxDim,
            kCr, kTopK, cm, pos, dk_ref.p, dbscores.p, dsel_ref.p + static_cast<std::size_t>(pos) * kSparseW, kSparseW,
            stream, -1, nullptr, dwork.p, work_floats);
        qsa_indexer_pooled_prefill_select_bf16_cuda(
            q_ptr_pool, dk.p + static_cast<std::size_t>(pos) * kIdxDim, dqn.p, dkn.p, 1e-6f, 10000.0f, kRotDim,
            kIdxHeads, kIdxDim, kCr, kTopK, cm, pos, dk_pool.p, dpool.p, &valid_blks, dbscores.p,
            dsel_pool.p + static_cast<std::size_t>(pos) * kSparseW, kSparseW, stream, -1, nullptr, dwork.p, work_floats);
        pos += cm;
        CHECK(valid_blks == pos / kCr);
      }
      CUDA_CHECK(cudaStreamSynchronize(stream));
      CHECK(dsel_ref.to_host() == dsel_pool.to_host());
      // Rewind clamp check: rewinding to pos=4 with m=1 must clamp valid_blks down to 1.
      qsa_indexer_pooled_prefill_select_bf16_cuda(nullptr, dk.p + 4 * kIdxDim, dqn.p, dkn.p, 1e-6f, 10000.0f, kRotDim,
                                                  kIdxHeads, kIdxDim, kCr, kTopK, 1, 4, dk_pool.p, dpool.p, &valid_blks,
                                                  dbscores.p, dsel_pool.p, kSparseW, stream, -1, nullptr, dwork.p,
                                                  work_floats);
      CHECK(valid_blks == 1);
    }

    // FP32 cache test
    {
      CUDA_CHECK(cudaMemsetAsync(dsel_ref.p, 0, dsel_ref.n * sizeof(std::int32_t), stream));
      CUDA_CHECK(cudaMemsetAsync(dsel_pool.p, 0, dsel_pool.n * sizeof(std::int32_t), stream));
      DevVec<float> dk_ref(static_cast<std::size_t>(total_m) * kIdxDim);
      DevVec<float> dk_pool(static_cast<std::size_t>(total_m) * kIdxDim);
      int valid_blks = 0;
      int pos = 0;
      for (int cm : chunks) {
        const float* q_ptr_pool = (pos + cm > kSparseW) ? (dq.p + static_cast<std::size_t>(pos) * kIdxHeads * kIdxDim) : nullptr;
        qsa_indexer_prefill_select_f32_cuda(
            dq.p + static_cast<std::size_t>(pos) * kIdxHeads * kIdxDim,
            dk.p + static_cast<std::size_t>(pos) * kIdxDim, dqn.p, dkn.p, 1e-6f, 10000.0f, kRotDim, kIdxHeads, kIdxDim,
            kCr, kTopK, cm, pos, dk_ref.p, dbscores.p, dsel_ref.p + static_cast<std::size_t>(pos) * kSparseW, kSparseW,
            stream, -1, dwork.p, work_floats);
        qsa_indexer_pooled_prefill_select_f32_cuda(
            q_ptr_pool, dk.p + static_cast<std::size_t>(pos) * kIdxDim, dqn.p, dkn.p, 1e-6f, 10000.0f, kRotDim,
            kIdxHeads, kIdxDim, kCr, kTopK, cm, pos, dk_pool.p, dpool.p, &valid_blks, dbscores.p,
            dsel_pool.p + static_cast<std::size_t>(pos) * kSparseW, kSparseW, stream, -1, dwork.p, work_floats);
        pos += cm;
        CHECK(valid_blks == pos / kCr);
      }
      CUDA_CHECK(cudaStreamSynchronize(stream));
      CHECK(dsel_ref.to_host() == dsel_pool.to_host());
    }
  }

  // 5. Split-K FlashDecoding (head_dim=256, BF16) + 4-bit Q4_0 K/V sparse top-512 gather parity.
  {
    constexpr int kHeads = 32;
    constexpr int kKvHeads = 2;
    constexpr int kHd = 256;
    constexpr int kRot = 64;
    constexpr int kPrefill = 2080;
    constexpr int kSparseW = 2051;  // 512 blocks * 4 + 3 tail
    CHECK(qwen4exp_kv_q4_head_bytes(kHd) == 144u);
    CHECK(qwen4exp_kv_q4_row_bytes(kKvHeads, kHd) == 288u);

    const int n_prefill = under_san ? 288 : kPrefill;
    const int sparse_w = under_san ? 195 : kSparseW;
    const int total_tok = n_prefill + 1;
    const auto qg = rand_f32(rng, static_cast<std::size_t>(total_tok) * kHeads * 2 * kHd, 0.25f);
    const auto kr = rand_f32(rng, static_cast<std::size_t>(total_tok) * kKvHeads * kHd, 0.25f);
    const auto vr = rand_f32(rng, static_cast<std::size_t>(total_tok) * kKvHeads * kHd, 0.25f);
    std::vector<float> qn(kHd, 1.0f), kn(kHd, 1.0f);
    std::vector<std::int32_t> sel(static_cast<std::size_t>(sparse_w));
    for (int i = 0; i < sparse_w - 1; ++i) sel[static_cast<std::size_t>(i)] = i;
    sel[static_cast<std::size_t>(sparse_w - 1)] = n_prefill;  // include current decode token

    DevVec<float> dqg(qg), dkr(kr), dvr(vr), dqn(qn), dkn(kn);
    DevVec<std::int32_t> dsel(sel);
    DevVec<__nv_bfloat16> dk_bf16(static_cast<std::size_t>(total_tok) * kKvHeads * kHd);
    DevVec<__nv_bfloat16> dv_bf16(static_cast<std::size_t>(total_tok) * kKvHeads * kHd);
    const std::size_t q4_row = qwen4exp_kv_q4_row_bytes(kKvHeads, kHd);
    DevVec<std::uint8_t> dk_q4(static_cast<std::size_t>(total_tok) * q4_row);
    DevVec<std::uint8_t> dv_q4(static_cast<std::size_t>(total_tok) * q4_row);
    DevVec<float> dq_sc(static_cast<std::size_t>(total_tok) * kHeads * kHd);
    DevVec<float> dg_sc(static_cast<std::size_t>(total_tok) * kHeads * kHd);
    DevVec<float> dout_bf16_ref(static_cast<std::size_t>(total_tok) * kHeads * kHd);
    DevVec<float> dout_bf16_sk(static_cast<std::size_t>(kHeads) * kHd);
    DevVec<float> dout_q4_pre(static_cast<std::size_t>(total_tok) * kHeads * kHd);
    DevVec<float> dout_q4_dec(static_cast<std::size_t>(kHeads) * kHd);
    DevVec<float> dsplit(qsa_decode_splitk_scratch_floats(kHeads));

    // Populate KV caches with prefill tokens [0..n_prefill)
    full_attn_qsa_prefill_bf16_cuda(dqg.p, dkr.p, dvr.p, dqn.p, dkn.p, 1e-6f, 10000.0f, kHeads, kKvHeads, kHd, kRot,
                                    n_prefill, 0, nullptr, 0, 0, dk_bf16.p, dv_bf16.p, dq_sc.p, dg_sc.p,
                                    dout_bf16_ref.p, stream);
    full_attn_qsa_prefill_q4_cuda(dqg.p, dkr.p, dvr.p, dqn.p, dkn.p, 1e-6f, 10000.0f, kHeads, kKvHeads, kHd, kRot,
                                  n_prefill, 0, nullptr, 0, 0, dk_q4.p, dv_q4.p, dq_sc.p, dg_sc.p, dout_q4_pre.p,
                                  stream);

    // Decode step at pos = n_prefill with sparse selection table
    const std::size_t q_off = static_cast<std::size_t>(n_prefill) * kHeads * 2 * kHd;
    const std::size_t kv_off = static_cast<std::size_t>(n_prefill) * kKvHeads * kHd;
    const std::size_t o_off = static_cast<std::size_t>(n_prefill) * kHeads * kHd;
    full_attn_qsa_prefill_bf16_cuda(dqg.p + q_off, dkr.p + kv_off, dvr.p + kv_off, dqn.p, dkn.p, 1e-6f, 10000.0f,
                                    kHeads, kKvHeads, kHd, kRot, 1, n_prefill, dsel.p, sparse_w, sparse_w, dk_bf16.p,
                                    dv_bf16.p, dq_sc.p, dg_sc.p, dout_bf16_ref.p + o_off, stream, -1, nullptr, nullptr,
                                    0);
    full_attn_qsa_prefill_bf16_cuda(dqg.p + q_off, dkr.p + kv_off, dvr.p + kv_off, dqn.p, dkn.p, 1e-6f, 10000.0f,
                                    kHeads, kKvHeads, kHd, kRot, 1, n_prefill, dsel.p, sparse_w, sparse_w, dk_bf16.p,
                                    dv_bf16.p, dq_sc.p, dg_sc.p, dout_bf16_sk.p, stream, -1, nullptr, dsplit.p,
                                    dsplit.n);
    full_attn_qsa_prefill_q4_cuda(dqg.p + q_off, dkr.p + kv_off, dvr.p + kv_off, dqn.p, dkn.p, 1e-6f, 10000.0f, kHeads,
                                  kKvHeads, kHd, kRot, 1, n_prefill, dsel.p, sparse_w, sparse_w, dk_q4.p, dv_q4.p,
                                  dq_sc.p, dg_sc.p, dout_q4_dec.p, stream, -1, dsplit.p, dsplit.n);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const auto h_all_ref = dout_bf16_ref.to_host();
    std::vector<float> h_dec_ref(h_all_ref.begin() + static_cast<std::ptrdiff_t>(o_off), h_all_ref.end());
    const auto h_dec_sk = dout_bf16_sk.to_host();
    const auto h_dec_q4 = dout_q4_dec.to_host();
    const float sk_diff = max_abs_diff(h_dec_ref, h_dec_sk);
    CHECK(sk_diff < 1e-5f);

    double dot = 0.0, n0 = 0.0, n1 = 0.0;
    for (std::size_t i = 0; i < h_dec_ref.size(); ++i) {
      CHECK(std::isfinite(h_dec_q4[i]));
      dot += static_cast<double>(h_dec_ref[i]) * static_cast<double>(h_dec_q4[i]);
      n0 += static_cast<double>(h_dec_ref[i]) * static_cast<double>(h_dec_ref[i]);
      n1 += static_cast<double>(h_dec_q4[i]) * static_cast<double>(h_dec_q4[i]);
    }
    const double cos_q4 = dot / std::sqrt(std::max(n0 * n1, 1e-30));
    CHECK(cos_q4 > 0.99);
    std::printf("  [OK] Pooled QSA + 3-stream PLE ring + 3-tap GDN ring + fused pairs + Split-K (diff=%.2e) + Q4_0 KV (cos=%.5f)\n",
                sk_diff, cos_q4);

    // 6. Paired 177B-geometry SM 7.0 microbenchmarks (skipped under compute-sanitizer).
    if (!under_san) {
      cudaEvent_t ev0 = nullptr, ev1 = nullptr;
      CUDA_CHECK(cudaEventCreate(&ev0));
      CUDA_CHECK(cudaEventCreate(&ev1));
      auto bench_us = [&](auto&& fn, int iters) {
        fn();
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaEventRecord(ev0, stream));
        for (int i = 0; i < iters; ++i) fn();
        CUDA_CHECK(cudaEventRecord(ev1, stream));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        return (ms * 1000.0f) / static_cast<float>(iters);
      };

      // (a) QSA Decode Split-K BF16 & Q4_0 vs single-warp BF16 (32H, 2KV, hd=256, n_sel=2051)
      const float attn_bf16_1w = bench_us(
          [&]() {
            full_attn_qsa_prefill_bf16_cuda(dqg.p + q_off, dkr.p + kv_off, dvr.p + kv_off, dqn.p, dkn.p, 1e-6f,
                                            10000.0f, kHeads, kKvHeads, kHd, kRot, 1, n_prefill, dsel.p, sparse_w,
                                            sparse_w, dk_bf16.p, dv_bf16.p, dq_sc.p, dg_sc.p, dout_bf16_sk.p, stream,
                                            -1, nullptr, nullptr, 0);
          },
          50);
      const float attn_bf16_sk = bench_us(
          [&]() {
            full_attn_qsa_prefill_bf16_cuda(dqg.p + q_off, dkr.p + kv_off, dvr.p + kv_off, dqn.p, dkn.p, 1e-6f,
                                            10000.0f, kHeads, kKvHeads, kHd, kRot, 1, n_prefill, dsel.p, sparse_w,
                                            sparse_w, dk_bf16.p, dv_bf16.p, dq_sc.p, dg_sc.p, dout_bf16_sk.p, stream,
                                            -1, nullptr, dsplit.p, dsplit.n);
          },
          50);
      const float attn_q4_sk = bench_us(
          [&]() {
            full_attn_qsa_prefill_q4_cuda(dqg.p + q_off, dkr.p + kv_off, dvr.p + kv_off, dqn.p, dkn.p, 1e-6f, 10000.0f,
                                          kHeads, kKvHeads, kHd, kRot, 1, n_prefill, dsel.p, sparse_w, sparse_w,
                                          dk_q4.p, dv_q4.p, dq_sc.p, dg_sc.p, dout_q4_dec.p, stream, -1, dsplit.p,
                                          dsplit.n);
          },
          50);
      std::printf(
          "  [bench qwen4exp QSA decode 32H/2KV/hd256 top-512(2051)] bf16_1w=%.1f us  bf16_splitk=%.1f us (%.2fx)  q4_splitk=%.1f us (%.2fx)\n",
          attn_bf16_1w, attn_bf16_sk, attn_bf16_1w / std::max(attn_bf16_sk, 1e-3f), attn_q4_sk,
          attn_bf16_1w / std::max(attn_q4_sk, 1e-3f));

      // (b) QSA 4-token pooled indexer at 32K context (pos=32768, m=1, idx_h=4, idx_d=128, cr=4 -> 8192 blocks)
      {
        constexpr int kCtx = 32768;
        constexpr int kIH = 4;
        constexpr int kID = 128;
        constexpr int kCrB = 4;
        constexpr int kTopB = 512;
        constexpr int kSW = kTopB + kCrB - 1;
        constexpr int kBlks = (kCtx + 1) / kCrB;
        DevVec<float> dq1(kIH * kID), dk1(kID), dqn1(std::vector<float>(kID, 1.0f)), dkn1(std::vector<float>(kID, 1.0f));
        CUDA_CHECK(cudaMemsetAsync(dq1.p, 0, dq1.n * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(dk1.p, 0, dk1.n * sizeof(float), stream));
        DevVec<__nv_bfloat16> dk_cache(static_cast<std::size_t>(kCtx + 4) * kID);
        CUDA_CHECK(cudaMemsetAsync(dk_cache.p, 0, dk_cache.n * sizeof(__nv_bfloat16), stream));
        DevVec<float> dpool32(static_cast<std::size_t>(kBlks + 2) * kID);
        CUDA_CHECK(cudaMemsetAsync(dpool32.p, 0, dpool32.n * sizeof(float), stream));
        const std::size_t wf = qsa_indexer_prefill_work_floats(1, kBlks + 2, kIH, kID);
        DevVec<float> dw32(wf), dbs32(kBlks + 2);
        DevVec<std::int32_t> ds32(kSW);
        int vb = kBlks;
        const float idx_full = bench_us(
            [&]() {
              qsa_indexer_prefill_select_bf16_cuda(dq1.p, dk1.p, dqn1.p, dkn1.p, 1e-6f, 10000.0f, 64, kIH, kID, kCrB,
                                                   kTopB, 1, kCtx, dk_cache.p, dbs32.p, ds32.p, kSW, stream, -1,
                                                   nullptr, dw32.p, wf);
            },
            30);
        const float idx_pool = bench_us(
            [&]() {
              vb = kBlks;
              qsa_indexer_pooled_prefill_select_bf16_cuda(dq1.p, dk1.p, dqn1.p, dkn1.p, 1e-6f, 10000.0f, 64, kIH, kID,
                                                          kCrB, kTopB, 1, kCtx, dk_cache.p, dpool32.p, &vb, dbs32.p,
                                                          ds32.p, kSW, stream, -1, nullptr, dw32.p, wf);
            },
            30);
        std::printf("  [bench qwen4exp QSA indexer 32K m=1] full_recompute=%.1f us  pooled_cache=%.1f us (%.2fx)\n",
                    idx_full, idx_pool, idx_full / std::max(idx_pool, 1e-3f));
      }

      // (c) Fused ple.kv_proj & ssm_alpha/beta (FP8, 177B geometry H=2560, PLE=256->10240)
      {
        constexpr int kPleIn = 256, kPleOut = 10240;
        DevVec<std::uint8_t> wpa(static_cast<std::size_t>(kPleOut) * kPleIn), wpb(static_cast<std::size_t>(kPleOut) * kPleIn);
        CUDA_CHECK(cudaMemsetAsync(wpa.p, 0x30, wpa.n, stream));
        CUDA_CHECK(cudaMemsetAsync(wpb.p, 0x30, wpb.n, stream));
        DevVec<float> xp(kPleIn), ypa(kPleOut), ypb(kPleOut);
        CUDA_CHECK(cudaMemsetAsync(xp.p, 0, xp.n * sizeof(float), stream));
        const float ple_2 = bench_us(
            [&]() {
              fp8_linear_f32_cuda(wpa.p, 0.1f, xp.p, ypa.p, 1, kPleOut, kPleIn, stream);
              fp8_linear_f32_cuda(wpb.p, 0.1f, xp.p, ypb.p, 1, kPleOut, kPleIn, stream);
            },
            50);
        const float ple_f = bench_us(
            [&]() {
              fp8_linear_pair_f32_cuda(wpa.p, 0.1f, kPleOut, wpb.p, 0.1f, kPleOut, xp.p, ypa.p, ypb.p, 1, kPleIn,
                                       stream);
            },
            50);
        std::printf("  [bench qwen4exp ple.kv_proj FP8 m=1 256->2x10240] 2calls=%.1f us  fused=%.1f us (%.2fx)\n",
                    ple_2, ple_f, ple_2 / std::max(ple_f, 1e-3f));

        constexpr int kH = 2560, kBa = 32;
        DevVec<std::uint8_t> wba(static_cast<std::size_t>(kBa) * kH), wbb(static_cast<std::size_t>(kBa) * kH);
        CUDA_CHECK(cudaMemsetAsync(wba.p, 0x30, wba.n, stream));
        CUDA_CHECK(cudaMemsetAsync(wbb.p, 0x30, wbb.n, stream));
        DevVec<float> xh(kH), yba(kBa), ybb(kBa);
        CUDA_CHECK(cudaMemsetAsync(xh.p, 0, xh.n * sizeof(float), stream));
        const float ba_2 = bench_us(
            [&]() {
              fp8_linear_f32_cuda(wba.p, 0.1f, xh.p, yba.p, 1, kBa, kH, stream);
              fp8_linear_f32_cuda(wbb.p, 0.1f, xh.p, ybb.p, 1, kBa, kH, stream);
            },
            50);
        const float ba_f = bench_us(
            [&]() {
              fp8_linear_pair_f32_cuda(wba.p, 0.1f, kBa, wbb.p, 0.1f, kBa, xh.p, yba.p, ybb.p, 1, kH, stream);
            },
            50);
        std::printf("  [bench qwen4exp in_proj_ba FP8 m=1 2560->2x32] 2calls=%.1f us  fused=%.1f us (%.2fx)\n",
                    ba_2, ba_f, ba_2 / std::max(ba_f, 1e-3f));
      }

      // (d) 3-stream PLE conv1d ring & 3-tap GDN conv1d ring (177B geometry: hc_dim=10240, conv_dim=8192)
      {
        constexpr int kHc = 10240, kK = 4, kD = 3, kHi = (kK - 1) * kD;
        for (int bm : {1, 512}) {
          DevVec<float> hi(static_cast<std::size_t>(bm) * kHc), gt(static_cast<std::size_t>(bm) * kHc),
              nm(static_cast<std::size_t>(bm) * kHc), ho(static_cast<std::size_t>(bm) * kHc),
              wp(static_cast<std::size_t>(kHc) * kK), st(static_cast<std::size_t>(kHi) * kHc);
          CUDA_CHECK(cudaMemsetAsync(hi.p, 0, hi.n * sizeof(float), stream));
          CUDA_CHECK(cudaMemsetAsync(gt.p, 0, gt.n * sizeof(float), stream));
          CUDA_CHECK(cudaMemsetAsync(nm.p, 0, nm.n * sizeof(float), stream));
          CUDA_CHECK(cudaMemsetAsync(wp.p, 0, wp.n * sizeof(float), stream));
          CUDA_CHECK(cudaMemsetAsync(st.p, 0, st.n * sizeof(float), stream));
          const float sh_us = bench_us(
              [&]() { ple_conv_residual_prefill_f32_cuda(hi.p, gt.p, nm.p, wp.p, st.p, ho.p, bm, kHc, kK, kD, stream); },
              bm == 1 ? 80 : 30);
          std::int64_t rp = 0;
          const float rg_us = bench_us(
              [&]() {
                ple_conv_residual_ring_prefill_f32_cuda(hi.p, gt.p, nm.p, wp.p, st.p, ho.p, bm, kHc, kK, kD, rp, stream);
                rp += bm;
              },
              bm == 1 ? 80 : 30);
          std::printf("  [bench qwen4exp PLE conv1d hc=10240 m=%3d] shift=%.1f us  ring3=%.1f us (%.2fx)\n",
                      bm, sh_us, rg_us, sh_us / std::max(rg_us, 1e-3f));
        }

        constexpr int kCd = 8192;
        for (int bm : {1, 512}) {
          DevVec<float> xq(static_cast<std::size_t>(bm) * kCd), xo(static_cast<std::size_t>(bm) * kCd),
              wc(static_cast<std::size_t>(kCd) * kK), sc(static_cast<std::size_t>(kK) * kCd),
              z0(static_cast<std::size_t>(bm) * 4096), a0(static_cast<std::size_t>(bm) * 32),
              b0(static_cast<std::size_t>(bm) * 32), d0(32), an(32), nw(128), rc(static_cast<std::size_t>(32) * 128 * 128),
              go(static_cast<std::size_t>(bm) * 4096);
          CUDA_CHECK(cudaMemsetAsync(xq.p, 0, xq.n * sizeof(float), stream));
          CUDA_CHECK(cudaMemsetAsync(wc.p, 0, wc.n * sizeof(float), stream));
          CUDA_CHECK(cudaMemsetAsync(sc.p, 0, sc.n * sizeof(float), stream));
          CUDA_CHECK(cudaMemsetAsync(z0.p, 0, z0.n * sizeof(float), stream));
          CUDA_CHECK(cudaMemsetAsync(a0.p, 0, a0.n * sizeof(float), stream));
          CUDA_CHECK(cudaMemsetAsync(b0.p, 0, b0.n * sizeof(float), stream));
          CUDA_CHECK(cudaMemsetAsync(d0.p, 0, d0.n * sizeof(float), stream));
          CUDA_CHECK(cudaMemsetAsync(an.p, 0, an.n * sizeof(float), stream));
          CUDA_CHECK(cudaMemsetAsync(nw.p, 0, nw.n * sizeof(float), stream));
          CUDA_CHECK(cudaMemsetAsync(rc.p, 0, rc.n * sizeof(float), stream));
          const float gsh_us = bench_us(
              [&]() {
                gdn_prefill_sigmoid_f32_cuda(xq.p, z0.p, a0.p, b0.p, wc.p, d0.p, an.p, nw.p, 1e-6f, bm, kK, 16, 32, 128,
                                             sc.p, rc.p, xo.p, go.p, stream, false);
              },
              bm == 1 ? 40 : 10);
          CUDA_CHECK(cudaMemsetAsync(sc.p, 0, sc.n * sizeof(float), stream));
          const float grg_us = bench_us(
              [&]() {
                gdn_prefill_sigmoid_f32_cuda(xq.p, z0.p, a0.p, b0.p, wc.p, d0.p, an.p, nw.p, 1e-6f, bm, kK, 16, 32, 128,
                                             sc.p, rc.p, xo.p, go.p, stream, true);
              },
              bm == 1 ? 40 : 10);
          const float conv_only_us = bench_us(
              [&]() { gdn_conv1d_silu_ring_prefill_f32_cuda(xq.p, wc.p, sc.p, xo.p, bm, kCd, kK, stream); },
              bm == 1 ? 80 : 30);
          std::printf("  [bench qwen4exp GDN+conv cd=8192 m=%3d] shift=%.1f us  ring=%.1f us (%.2fx) [conv_ring_only=%.1f us]\n",
                      bm, gsh_us, grg_us, gsh_us / std::max(grg_us, 1e-3f), conv_only_us);
        }
      }

      CUDA_CHECK(cudaEventDestroy(ev0));
      CUDA_CHECK(cudaEventDestroy(ev1));
    }
  }
  // [B3] Public ring conv1d input guards (in-place aliasing for m > 1, negative ring_pos, bad kern/dil).
  {
    DevVec<float> dummy(128);
    auto expect_invalid = [](auto&& fn) {
      bool threw = false;
      try {
        fn();
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      CHECK(threw);
    };
    expect_invalid([&]() {
      ple_conv_residual_ring_prefill_f32_cuda(dummy.p, dummy.p, dummy.p, dummy.p, dummy.p, dummy.p, 2, 16, 4, 3, 0,
                                              stream);
    });
    expect_invalid([&]() {
      ple_conv_residual_ring_prefill_f32_cuda(dummy.p, dummy.p, dummy.p, dummy.p, dummy.p, dummy.p + 32, 1, 16, 4, 3,
                                              -1, stream);
    });
    expect_invalid([&]() {
      ple_conv_residual_ring_prefill_f32_cuda(dummy.p, dummy.p, dummy.p, dummy.p, dummy.p, dummy.p + 32, 1, 16, 0, 3,
                                              0, stream);
    });
    expect_invalid([&]() {
      ple_conv_residual_ring_prefill_f32_cuda(dummy.p, dummy.p, dummy.p, dummy.p, dummy.p, dummy.p + 32, 1, 16, 4, 0,
                                              0, stream);
    });
    expect_invalid([&]() {
      gdn_conv1d_silu_ring_prefill_f32_cuda(dummy.p, dummy.p, dummy.p, dummy.p, 2, 16, 4, stream);
    });
  }
  std::printf("PASS test_pooled_qsa_rings_fused_pairs_and_kv_q4\n");
}

void test_qwen4_35b_stage2a_cuda_ops(std::mt19937& rng, cudaStream_t stream) {
  auto rand_e4m3 = [&](std::size_t n) {
    std::uniform_int_distribution<int> d_s(0, 1), d_e(2, 9), d_m(0, 7);
    std::vector<std::uint8_t> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = static_cast<std::uint8_t>((d_s(rng) << 7) | (d_e(rng) << 3) | d_m(rng));
    return v;
  };

  // 1. 128x128 block-FP8 linear parity (aligned 256x512 AND non-multiple 192x320).
  for (auto [out_f, in_f, m] : std::vector<std::tuple<int, int, int>>{{256, 512, 3}, {192, 320, 2}}) {
    const int sr = (out_f + 127) / 128;
    const int sc = (in_f + 127) / 128;
    const auto w = rand_e4m3(static_cast<std::size_t>(out_f * in_f));
    const auto s = rand_f32(rng, static_cast<std::size_t>(sr * sc), 0.1f);
    const auto x = rand_f32(rng, static_cast<std::size_t>(m * in_f), 0.5f);
    std::vector<float> y_cpu(static_cast<std::size_t>(m * out_f), 0.0f);
    for (int t = 0; t < m; ++t) {
      fp8_block_matvec_f32(w, s, std::span<const float>(x.data() + t * in_f, in_f), out_f, in_f, 128, 128,
                           std::span<float>(y_cpu.data() + t * out_f, out_f));
    }
    DevVec<std::uint8_t> d_w(w);
    DevVec<float> d_s(s), d_x(x), d_y(static_cast<std::size_t>(m * out_f));
    fp8_block_linear_f32_cuda(d_w.p, d_s.p, d_x.p, d_y.p, m, out_f, in_f, 128, 128, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CHECK(max_abs_diff(y_cpu, d_y.to_host()) < 2e-5f);
  }

  // 2. 128x128 block-FP8 MoE Top-K batched AND Grouped parity vs CPU reference!
  {
    const int m = 10, E = 8, top_k = 2, ff_e = 128, H = 256, bn = 128, bk = 128;
    const std::size_t g_w_stride = static_cast<std::size_t>(ff_e * H);
    const std::size_t g_s_elems = static_cast<std::size_t>(((ff_e + bn - 1) / bn) * ((H + bk - 1) / bk));
    const std::size_t d_w_stride = static_cast<std::size_t>(H * ff_e);
    const std::size_t d_s_elems = static_cast<std::size_t>(((H + bn - 1) / bn) * ((ff_e + bk - 1) / bk));
    const auto gw = rand_e4m3(E * g_w_stride), uw = rand_e4m3(E * g_w_stride), dw = rand_e4m3(E * d_w_stride);
    const auto gs = rand_f32(rng, E * g_s_elems, 0.05f), us = rand_f32(rng, E * g_s_elems, 0.05f),
               ds = rand_f32(rng, E * d_s_elems, 0.05f);
    const auto x = rand_f32(rng, static_cast<std::size_t>(m * H), 0.3f);
    std::vector<std::int32_t> eids(static_cast<std::size_t>(m * top_k));
    std::vector<float> ews(static_cast<std::size_t>(m * top_k));
    for (int t = 0; t < m; ++t) {
      eids[t * top_k + 0] = t % E;
      eids[t * top_k + 1] = (t * 3 + 1) % E;
      ews[t * top_k + 0] = 0.65f;
      ews[t * top_k + 1] = 0.35f;
    }

    std::vector<float> cpu_out(static_cast<std::size_t>(m * H), 0.0f);
    std::vector<float> tmp_g(ff_e), tmp_u(ff_e), tmp_a(ff_e), tmp_d(H);
    for (int t = 0; t < m; ++t) {
      const std::span<const float> xt(x.data() + t * H, H);
      for (int k = 0; k < top_k; ++k) {
        const int e = eids[t * top_k + k];
        fp8_block_matvec_f32(std::span<const std::uint8_t>(gw.data() + e * g_w_stride, g_w_stride),
                             std::span<const float>(gs.data() + e * g_s_elems, g_s_elems), xt, ff_e, H, bn, bk, tmp_g);
        fp8_block_matvec_f32(std::span<const std::uint8_t>(uw.data() + e * g_w_stride, g_w_stride),
                             std::span<const float>(us.data() + e * g_s_elems, g_s_elems), xt, ff_e, H, bn, bk, tmp_u);
        for (int i = 0; i < ff_e; ++i) tmp_a[i] = (tmp_g[i] / (1.0f + std::exp(-tmp_g[i]))) * tmp_u[i];
        fp8_block_matvec_f32(std::span<const std::uint8_t>(dw.data() + e * d_w_stride, d_w_stride),
                             std::span<const float>(ds.data() + e * d_s_elems, d_s_elems), tmp_a, H, ff_e, bn, bk,
                             tmp_d);
        for (int i = 0; i < H; ++i) cpu_out[t * H + i] += ews[t * top_k + k] * tmp_d[i];
      }
    }

    DevVec<std::uint8_t> d_gw(gw), d_uw(uw), d_dw(dw);
    DevVec<float> d_gs(gs), d_us(us), d_ds(ds), d_x(x), d_ew(ews);
    DevVec<std::int32_t> d_eid(eids), d_off(E + 1), d_stk(m * top_k);
    DevVec<float> d_act(m * top_k * ff_e), d_out_topk(m * H), d_down_grp(m * top_k * H), d_out_grp(m * H);

    fp8_block_moe_gate_up_swiglu_topk_batched_f32_cuda(d_gw.p, d_gs.p, g_w_stride, g_s_elems, d_uw.p, d_us.p,
                                                       g_w_stride, g_s_elems, d_eid.p, d_x.p, d_act.p, m, top_k, E,
                                                       ff_e, H, bn, bk, stream);
    fp8_block_moe_down_reduce_topk_batched_f32_cuda(d_dw.p, d_ds.p, d_w_stride, d_s_elems, d_eid.p, d_ew.p, d_act.p,
                                                    d_out_topk.p, m, top_k, E, H, ff_e, bn, bk, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CHECK(max_abs_diff(cpu_out, d_out_topk.to_host()) < 1e-4f);

    moe_group_tokens_by_expert_cuda(d_eid.p, m, top_k, E, d_off.p, d_stk.p, stream);
    fp8_block_moe_gate_up_swiglu_grouped_f32_cuda(d_gw.p, d_gs.p, g_w_stride, g_s_elems, d_uw.p, d_us.p, g_w_stride,
                                                  g_s_elems, d_off.p, d_stk.p, d_x.p, d_act.p, top_k, E, ff_e, H, bn,
                                                  bk, stream);
    fp8_block_moe_down_grouped_f32_cuda(d_dw.p, d_ds.p, d_w_stride, d_s_elems, d_off.p, d_stk.p, d_act.p, d_down_grp.p,
                                        E, H, ff_e, bn, bk, stream);
    moe_weighted_reduce_topk_f32_cuda(d_eid.p, d_ew.p, d_down_grp.p, d_out_grp.p, m, top_k, E, H, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CHECK(max_abs_diff(d_out_topk.to_host(), d_out_grp.to_host()) < 2e-5f);
  }

  // 3. GDN repeat_interleave=true GPU vs CPU parity + divergence vs legacy repeat_interleave=false.
  {
    const int m = 4, k_h = 4, v_h = 8, hd = 16, kern = 4;
    const int conv_dim = 2 * k_h * hd + v_h * hd;
    const auto qkv = rand_f32(rng, m * conv_dim, 0.3f);
    const auto z = rand_f32(rng, m * v_h * hd, 0.3f);
    const auto alpha = rand_f32(rng, m * v_h, 0.2f);
    const auto beta = rand_f32(rng, m * v_h, 0.2f);
    const auto cw = rand_f32(rng, conv_dim * kern, 0.2f);
    const auto dtb = rand_f32(rng, v_h, 0.1f);
    std::vector<float> aneg(v_h, -0.4f);
    const auto snorm = rand_f32(rng, hd, 0.5f);

    std::vector<float> cs_cpu, rs_cpu, out_cpu(m * v_h * hd);
    for (int t = 0; t < m; ++t) {
      gdn_step_sigmoid_f32(std::span<const float>(qkv.data() + t * conv_dim, conv_dim),
                           std::span<const float>(z.data() + t * v_h * hd, v_h * hd),
                           std::span<const float>(alpha.data() + t * v_h, v_h),
                           std::span<const float>(beta.data() + t * v_h, v_h), cw, dtb, aneg, snorm, 1e-6f, kern, k_h,
                           v_h, hd, cs_cpu, rs_cpu, std::span<float>(out_cpu.data() + t * v_h * hd, v_h * hd), true);
    }

    DevVec<float> d_qkv(qkv), d_z(z), d_a(alpha), d_b(beta), d_cw(cw), d_dtb(dtb), d_an(aneg), d_sn(snorm);
    DevVec<float> d_cs(kern * conv_dim), d_rs(v_h * hd * hd), d_tmp(m * conv_dim), d_out_ri(m * v_h * hd),
        d_out_mod(m * v_h * hd);
    CUDA_CHECK(cudaMemsetAsync(d_cs.p, 0, d_cs.n * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(d_rs.p, 0, d_rs.n * sizeof(float), stream));
    gdn_prefill_sigmoid_f32_cuda(d_qkv.p, d_z.p, d_a.p, d_b.p, d_cw.p, d_dtb.p, d_an.p, d_sn.p, 1e-6f, m, kern, k_h,
                                 v_h, hd, d_cs.p, d_rs.p, d_tmp.p, d_out_ri.p, stream, false, true);
    CUDA_CHECK(cudaMemsetAsync(d_cs.p, 0, d_cs.n * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(d_rs.p, 0, d_rs.n * sizeof(float), stream));
    gdn_prefill_sigmoid_f32_cuda(d_qkv.p, d_z.p, d_a.p, d_b.p, d_cw.p, d_dtb.p, d_an.p, d_sn.p, 1e-6f, m, kern, k_h,
                                 v_h, hd, d_cs.p, d_rs.p, d_tmp.p, d_out_mod.p, stream, false, false);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CHECK(max_abs_diff(out_cpu, d_out_ri.to_host()) < 1e-4f);
    CHECK(max_abs_diff(d_out_ri.to_host(), d_out_mod.to_host()) > 1e-3f);
  }

  // 4. QSA exact_tail_only (-1 padding) in pooled prefill selector + full_attn_qsa_prefill_f32_cuda!
  {
    const int S = 20, idx_h = 2, idx_d = 16, cr = 4, budget = 8, sparse_w = budget + cr - 1;
    const auto q_all = rand_f32(rng, S * idx_h * idx_d, 0.4f);
    const auto k_all = rand_f32(rng, S * idx_d, 0.4f);
    const auto qn = rand_f32(rng, idx_d, 0.5f), kn = rand_f32(rng, idx_d, 0.5f);

    std::vector<float> cpu_k_cache;
    std::vector<int> cpu_pos_19;
    for (int p = 0; p < S; ++p) {
      auto sel = qsa_select_positions_f32(std::span<const float>(q_all.data() + p * idx_h * idx_d, idx_h * idx_d),
                                          std::span<const float>(k_all.data() + p * idx_d, idx_d), qn, kn, 1e-6f,
                                          10000000.0f, 8, idx_h, idx_d, cr, budget, p, cpu_k_cache, true);
      if (p == S - 1) cpu_pos_19 = std::move(sel);
    }
    CHECK(cpu_pos_19.size() == 8u);

    DevVec<float> d_q(q_all), d_k(k_all), d_qn(qn), d_kn(kn), d_kc(S * idx_d), d_kp((S / cr) * idx_d),
        d_bs(S), d_work(qsa_indexer_prefill_work_floats(S, S / cr, idx_h, idx_d));
    DevVec<std::int32_t> d_sel(S * sparse_w);
    int valid_blks = 0;
    qsa_indexer_pooled_prefill_select_f32_cuda(d_q.p, d_k.p, d_qn.p, d_kn.p, 1e-6f, 10000000.0f, 8, idx_h, idx_d, cr,
                                               budget, S, 0, d_kc.p, d_kp.p, &valid_blks, d_bs.p, d_sel.p, sparse_w,
                                               stream, -1, d_work.p, d_work.n, true, 0, 0);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto h_sel = d_sel.to_host();
    const std::int32_t* row19 = h_sel.data() + (S - 1) * sparse_w;
    for (int i = 0; i < 8; ++i) CHECK(row19[i] == cpu_pos_19[static_cast<std::size_t>(i)]);
    for (int i = 8; i < sparse_w; ++i) CHECK(row19[i] == -1);
  }
  // 5. [A2] Unified bounded sink+local clamping when sink + local > top_k (zero dropped tail tokens + sidecar parity).
  {
    const int idx_h = 2, idx_d = 16, cr = 4;
    struct ClampCase {
      int S;
      int budget;
      int sink;
      int local;
      int expect_sink_blks;
      int expect_local_blks;
    };
    const std::vector<ClampCase> cases = {
        {40, 16, 24, 24, 3, 1},  // divisible S=40: sink+local=48 > top_k=16 -> clamped to 3+1=4 blocks
        {43, 16, 24, 24, 3, 1},  // non-divisible S=43 (tail=3): all 3 tail tokens {40,41,42} must survive
        {23, 4, 8, 8, 0, 1},     // budget=1 block with local>0 -> sink=0, local=1 + all 3 tail tokens {20,21,22}
        {43, 16, 24, 0, 4, 0},   // sink-only > budget -> sink=4, local=0 + all 3 tail tokens {40,41,42}
        {43, 16, 0, 0, 0, 0},    // native Qwen4 (sink=0, local=0) -> 4 top-K blocks + 3 tail tokens
    };
    for (const auto& cc : cases) {
      const int S = cc.S;
      const int n_blks = S / cr;
      const int tail_start = n_blks * cr;
      const int tail_len = S - tail_start;
      const int k_blks = std::max(1, cc.budget / cr);
      const int sparse_w = cc.budget + cr - 1;

      const auto q_all = rand_f32(rng, S * idx_h * idx_d, 0.4f);
      const auto k_all = rand_f32(rng, S * idx_d, 0.4f);
      const auto qn = rand_f32(rng, idx_d, 0.5f), kn = rand_f32(rng, idx_d, 0.5f);

      DevVec<float> d_q(q_all), d_k(k_all), d_qn(qn), d_kn(kn), d_kc(S * idx_d), d_kp(n_blks * idx_d),
          d_bs(n_blks), d_work(qsa_indexer_prefill_work_floats(S, n_blks, idx_h, idx_d));
      DevVec<std::int32_t> d_sel(S * sparse_w);
      int valid_blks = 0;
      qsa_indexer_pooled_prefill_select_f32_cuda(d_q.p, d_k.p, d_qn.p, d_kn.p, 1e-6f, 10000000.0f, 8, idx_h, idx_d, cr,
                                                 cc.budget, S, 0, d_kc.p, d_kp.p, &valid_blks, d_bs.p, d_sel.p,
                                                 sparse_w, stream, -1, d_work.p, d_work.n, true, cc.sink, cc.local);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      const auto h_sel = d_sel.to_host();
      const std::int32_t* row = h_sel.data() + (S - 1) * sparse_w;

      std::vector<int> valid_pos;
      for (int i = 0; i < sparse_w; ++i) {
        if (row[i] < 0) {
          for (int j = i; j < sparse_w; ++j) CHECK(row[j] == -1);
          break;
        }
        valid_pos.push_back(row[i]);
      }
      // Strictly ascending, bounded within [0, S), exact total count = k_blks * cr + tail_len <= sparse_w.
      CHECK(static_cast<int>(valid_pos.size()) == k_blks * cr + tail_len);
      for (std::size_t i = 0; i < valid_pos.size(); ++i) {
        CHECK(valid_pos[i] >= 0 && valid_pos[i] < S);
        if (i > 0) CHECK(valid_pos[i] > valid_pos[i - 1]);
      }
      // Every leading sink block, trailing local block, and incomplete tail token must be present.
      for (int b = 0; b < cc.expect_sink_blks; ++b) {
        for (int off = 0; off < cr; ++off) {
          CHECK(std::binary_search(valid_pos.begin(), valid_pos.end(), b * cr + off));
        }
      }
      for (int b = n_blks - cc.expect_local_blks; b < n_blks; ++b) {
        for (int off = 0; off < cr; ++off) {
          CHECK(std::binary_search(valid_pos.begin(), valid_pos.end(), b * cr + off));
        }
      }
      for (int t = 0; t < tail_len; ++t) {
        CHECK(std::binary_search(valid_pos.begin(), valid_pos.end(), tail_start + t));
      }
      // When tail_len == 0, block set matches qsa_sidecar CPU selector 100% identically.
      if (tail_len == 0) {
        const std::vector<float> dummy_scores(static_cast<std::size_t>(n_blks), 0.0f);
        const auto cpu_sidecar =
            ingine::select_qsa_pages_cpu(dummy_scores.data(), n_blks, cr, S, cc.budget, cc.sink, cc.local);
        CHECK(cpu_sidecar.sink_blocks == cc.expect_sink_blks);
        CHECK(cpu_sidecar.local_blocks == cc.expect_local_blks);
        std::vector<int> gpu_blks;
        for (std::size_t i = 0; i < valid_pos.size(); i += static_cast<std::size_t>(cr)) {
          gpu_blks.push_back(valid_pos[i] / cr);
        }
        CHECK(gpu_blks == cpu_sidecar.block_ids);
      }
    }
  }
  std::printf("PASS test_qwen4_35b_stage2a_cuda_ops\n");
}

void test_top8_router_qsa_policy_and_gdn_tc_prefill_parity(std::mt19937& rng, cudaStream_t stream) {
  // 1. Single-warp top-8-before-softmax MoE router (E <= 256, top_k == 8) vs reference semantics
  //    including +/-0.0f, exact ties, extreme range, <= -1e30f, -INF, NaN, and +INF (-1 sentinel & NaN weight parity).
  for (int E : {8, 128, 256}) {
    constexpr int kM = 64;
    constexpr int kTopK = 8;
    std::vector<float> rlog = rand_f32(rng, static_cast<std::size_t>(kM) * E, 3.0f);
    for (int e = 0; e < E; ++e) rlog[static_cast<std::size_t>(1) * E + e] = (e & 1) ? -0.0f : +0.0f;
    for (int e = 0; e < E; ++e) rlog[static_cast<std::size_t>(2) * E + e] = -42.5f;
    for (int e = 0; e < E; ++e) rlog[static_cast<std::size_t>(3) * E + e] = -500.0f + float(e % 16) * 60.0f;
    for (int e = 0; e < std::min(E, 20); ++e) rlog[static_cast<std::size_t>(4) * E + e] = 17.25f;
    // Row 5: only 5 finite logits (> -1e30f), rest -INF -> slots 5..7 must be (-1, 0.0f).
    std::fill(rlog.begin() + static_cast<std::size_t>(5) * E, rlog.begin() + static_cast<std::size_t>(6) * E, -INFINITY);
    for (int i = 0; i < 5; ++i) rlog[static_cast<std::size_t>(5) * E + i] = 1.0f + float(i);
    // Row 6: 4 finite logits + -1e30f + NaN -> ids match {2,4,1,3,-1,-1,-1,-1}, all 8 weights NaN (matches ref).
    std::fill(rlog.begin() + static_cast<std::size_t>(6) * E, rlog.begin() + static_cast<std::size_t>(7) * E, -1e30f);
    rlog[static_cast<std::size_t>(6) * E + 0] = std::numeric_limits<float>::quiet_NaN();
    rlog[static_cast<std::size_t>(6) * E + 1] = 3.0f;
    rlog[static_cast<std::size_t>(6) * E + 2] = 5.0f;
    rlog[static_cast<std::size_t>(6) * E + 3] = 2.0f;
    rlog[static_cast<std::size_t>(6) * E + 4] = 4.0f;
    // Row 7: +INF at id 3 + finite logits -> id 3 selected first, all 8 weights NaN (matches ref).
    std::fill(rlog.begin() + static_cast<std::size_t>(7) * E, rlog.begin() + static_cast<std::size_t>(8) * E, -1e30f);
    rlog[static_cast<std::size_t>(7) * E + 1] = 1.0f;
    rlog[static_cast<std::size_t>(7) * E + 2] = 4.0f;
    rlog[static_cast<std::size_t>(7) * E + 3] = INFINITY;
    rlog[static_cast<std::size_t>(7) * E + 4] = 2.0f;
    // Row 8: all -INF -> ids all -1, all 8 weights NaN (matches ref).
    std::fill(rlog.begin() + static_cast<std::size_t>(8) * E, rlog.begin() + static_cast<std::size_t>(9) * E, -INFINITY);
    // Row 9: all exactly -1e30f -> ids all -1, all 8 weights scale/8 (matches ref).
    std::fill(rlog.begin() + static_cast<std::size_t>(9) * E, rlog.begin() + static_cast<std::size_t>(10) * E, -1e30f);

    DevVec<float> drlog(rlog), dw(static_cast<std::size_t>(kM) * kTopK);
    DevVec<std::int32_t> dexp(static_cast<std::size_t>(kM) * kTopK);
    route_top_k_softmax_batched_f32_cuda(drlog.p, kM, E, kTopK, 1.0f, dexp.p, dw.p, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto gexp = dexp.to_host();
    const auto gw = dw.to_host();

    float max_w_diff = 0.0f;
    for (int t = 0; t < kM; ++t) {
      if (t >= 5 && t <= 9) {
        // Mirror route_top_k_softmax_batched_kernel reference semantics exactly for non-finite / sparse rows.
        const float* lt = rlog.data() + static_cast<std::size_t>(t) * E;
        float max_v = -1e30f;
        for (int i = 0; i < E; ++i) max_v = std::fmax(max_v, lt[i]);
        double sum_e = 0.0;
        for (int i = 0; i < E; ++i) sum_e += std::exp(static_cast<double>(lt[i] - max_v));
        int best_id[kTopK];
        float best_val[kTopK];
        for (int k = 0; k < kTopK; ++k) {
          best_id[k] = -1;
          best_val[k] = -1e30f;
        }
        for (int i = 0; i < E; ++i) {
          const float v = lt[i];
          if (v > best_val[kTopK - 1]) {
            int pos = kTopK - 1;
            while (pos > 0 && v > best_val[pos - 1]) {
              best_val[pos] = best_val[pos - 1];
              best_id[pos] = best_id[pos - 1];
              --pos;
            }
            best_val[pos] = v;
            best_id[pos] = i;
          }
        }
        double top_sum = 0.0;
        double probs[kTopK];
        for (int k = 0; k < kTopK; ++k) {
          probs[k] = std::exp(static_cast<double>(best_val[k] - max_v)) / sum_e;
          top_sum += probs[k];
        }
        const double denom = top_sum > 1e-12 ? top_sum : 1e-12;
        for (int k = 0; k < kTopK; ++k) {
          const int got_e = gexp[static_cast<std::size_t>(t) * kTopK + k];
          const float got_w = gw[static_cast<std::size_t>(t) * kTopK + k];
          const float ref_w = static_cast<float>(probs[k] / denom);
          CHECK(got_e == best_id[k]);
          if (std::isnan(ref_w)) {
            CHECK(std::isnan(got_w));
          } else {
            CHECK(std::fabs(got_w - ref_w) < 1e-5f);
          }
        }
        continue;
      }
      std::vector<float> row(rlog.begin() + static_cast<std::size_t>(t) * E,
                             rlog.begin() + static_cast<std::size_t>(t + 1) * E);
      const auto ref = route_top_k_softmax(row, kTopK, 1.0f);
      for (int k = 0; k < kTopK; ++k) {
        CHECK(gexp[static_cast<std::size_t>(t) * kTopK + k] == ref[static_cast<std::size_t>(k)].expert);
        max_w_diff = std::max(max_w_diff, std::fabs(gw[static_cast<std::size_t>(t) * kTopK + k] -
                                                    ref[static_cast<std::size_t>(k)].weight));
      }
    }
    CHECK(max_w_diff < 1e-5f);
  }
  std::printf("PASS top8_router_parity (E=8/128/256 top_k=8, ties/zeros/NaN/+INF/-INF/-1e30)\n");

  // 2. Fused 12+10+10-bit __match_any_sync QSA policy selector vs exact CPU stable_sort oracle
  //    Covers sink+local pinning, cross-warp exact ties, +/-0.0f, -INF, incomplete tail, and -1 padding.
  {
    struct PolicyCase {
      int n_blocks;
      int cr;
      int tail_len;
      int top_k_budget;
      int sink_tokens;
      int local_tokens;
      bool inject_nans;
    };
    const std::vector<PolicyCase> cases = {
        {16, 4, 2, 32, 8, 8, false},       // n_blocks=16 > k_budget=8, sink=2, local=2, mid_k=4, tail=2
        {8, 4, 3, 2, 0, 0, true},          // pad_width=5 < 7 candidate outputs (tests truncation clamp + NaN->key 0)
        {257, 4, 3, 64, 16, 12, true},     // non-multiple-of-256 block count + sink/local + tail=3 + NaN scores
        {2048, 4, 1, 256, 32, 64, false},  // multi-pass chunk loop + cross-warp ties + tail=1
        {4096, 4, 0, 512, 16, 32, false},  // full 4K blocks + exact divisible tail=0
    };
    for (const auto& pc : cases) {
      const int pos = pc.n_blocks * pc.cr + pc.tail_len - 1;
      const int pad_width = pc.top_k_budget + pc.cr - 1;
      std::vector<float> scores = rand_f32(rng, static_cast<std::size_t>(pc.n_blocks), 1.5f);
      // Inject dense exact ties spanning multiple warps, +/-0.0f, -INF, and optional NaN scores.
      for (int b = 0; b < pc.n_blocks; ++b) {
        if (pc.inject_nans && (b % 5 == 0)) scores[static_cast<std::size_t>(b)] = std::numeric_limits<float>::quiet_NaN();
        else if (b % 7 == 0) scores[static_cast<std::size_t>(b)] = 3.25f;
        else if (b % 11 == 0) scores[static_cast<std::size_t>(b)] = (b & 1) ? -0.0f : +0.0f;
        else if (b % 13 == 0) scores[static_cast<std::size_t>(b)] = -INFINITY;
      }

      // Exact CPU oracle mirroring qsa_select_policy_device_body contract (NaN maps to lowest key 0).
      const int k_budget_blks = std::max(1, pc.top_k_budget / pc.cr);
      const int req_sink = (pc.sink_tokens > 0) ? ((pc.sink_tokens + pc.cr - 1) / pc.cr) : 0;
      const int req_local = (pc.local_tokens > 0) ? ((pc.local_tokens + pc.cr - 1) / pc.cr) : 0;
      const int max_sink = (req_local > 0) ? std::max(0, k_budget_blks - 1) : k_budget_blks;
      const int sink_blks = std::min(pc.n_blocks, std::min(req_sink, max_sink));
      const int allowed_local = std::max(0, std::min(k_budget_blks, pc.n_blocks) - sink_blks);
      const int local_blks = std::min(req_local, allowed_local);
      const int cand_begin = sink_blks;
      const int cand_end = pc.n_blocks - local_blks;
      const int k_need = std::min(std::max(0, cand_end - cand_begin), std::max(0, k_budget_blks - sink_blks - local_blks));

      auto score_key = [](float x) -> std::uint32_t {
        if (std::isnan(x)) return 0u;
        if (x == 0.0f) x = 0.0f;
        std::uint32_t u = 0;
        std::memcpy(&u, &x, sizeof(u));
        return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
      };
      std::vector<int> cand;
      for (int b = cand_begin; b < cand_end; ++b) cand.push_back(b);
      std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) {
        const std::uint32_t ka = score_key(scores[static_cast<std::size_t>(a)]);
        const std::uint32_t kb = score_key(scores[static_cast<std::size_t>(b)]);
        if (ka != kb) return ka > kb;
        return a < b;
      });
      cand.resize(static_cast<std::size_t>(k_need));
      std::sort(cand.begin(), cand.end());

      std::vector<std::int32_t> expected;
      expected.reserve(static_cast<std::size_t>(pad_width));
      auto push_clamped = [&](std::int32_t v) {
        if (static_cast<int>(expected.size()) < pad_width) expected.push_back(v);
      };
      for (int b = 0; b < sink_blks; ++b)
        for (int off = 0; off < pc.cr; ++off) push_clamped(b * pc.cr + off);
      for (int b : cand)
        for (int off = 0; off < pc.cr; ++off) push_clamped(b * pc.cr + off);
      for (int b = cand_end; b < pc.n_blocks; ++b)
        for (int off = 0; off < pc.cr; ++off) push_clamped(b * pc.cr + off);
      for (int t = 0; t < pc.tail_len; ++t) push_clamped(pc.n_blocks * pc.cr + t);
      while (static_cast<int>(expected.size()) < pad_width) expected.push_back(-1);

      DevVec<float> d_sc(scores);
      DevVec<std::int32_t> d_out(static_cast<std::size_t>(pad_width));
      qsa_select_policy_positions_cuda(d_sc.p, pc.n_blocks, pc.cr, pos, pc.top_k_budget, pad_width, pc.sink_tokens,
                                       pc.local_tokens, d_out.p, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      const auto got = d_out.to_host();
      CHECK(got == expected);
    }
  }
  std::printf("PASS qsa_policy_selector_parity (16/257/2048/4096 blks, sink+local+ties)\n");

  // 3. L2-striped BF16 TC GDN prefill (num_k_heads=16, num_v_heads=32, head_dim=128) vs single-step oracle
  //    Covers exact chunk (M=64), chunk+scalar tail (M=100), cross-stripe (M=1088), INGINE_QWEN4EXP_GDN_TC=0
  //    exact FP32 kill-switch, and m > 65535 L2-norm grid safety.
  const bool tc_supported = gdn_tc_prefill_supported_cuda();
  const char* orig_tc_env = std::getenv("INGINE_QWEN4EXP_GDN_TC");
  const std::string saved_tc_env = orig_tc_env ? orig_tc_env : "";
  const bool had_orig_tc_env = (orig_tc_env != nullptr);
  ::setenv("INGINE_QWEN4EXP_GDN_TC", "1", 1);
  for (bool repeat_interleave : {true, false}) {
    for (int M : {64, 100, 1088}) {
      constexpr int kKh = 16, kVh = 32, kHd = 128, kCk = 4;
      const int conv_dim = 2 * kKh * kHd + kVh * kHd;
      const int v_dim = kVh * kHd;
      const auto qkv = rand_f32(rng, static_cast<std::size_t>(M) * conv_dim, 0.25f);
      const auto z = rand_f32(rng, static_cast<std::size_t>(M) * v_dim, 0.3f);
      const auto al = rand_f32(rng, static_cast<std::size_t>(M) * kVh, 0.25f);
      const auto be = rand_f32(rng, static_cast<std::size_t>(M) * kVh, 0.25f);
      const auto wconv = rand_f32(rng, static_cast<std::size_t>(conv_dim) * kCk, 0.2f);
      const auto dtb = rand_f32(rng, kVh, 0.1f);
      const auto nw = rand_f32(rng, kHd, 1.0f);
      std::vector<float> ssm_a(kVh, -0.5f);
      const auto cst0 = rand_f32(rng, static_cast<std::size_t>(kCk) * conv_dim, 0.1f);
      const auto rst0 = rand_f32(rng, static_cast<std::size_t>(kVh) * kHd * kHd, 0.05f);

      DevVec<float> dqkv(qkv), dz(z), dal(al), dbe(be), dwconv(wconv), ddtb(dtb), da(ssm_a), dnw(nw);
      DevVec<float> dcst_b(cst0), drst_b(rst0), dtmp_b(static_cast<std::size_t>(M) * conv_dim),
          dout_b(static_cast<std::size_t>(M) * v_dim);
      DevVec<float> dcst_s(cst0), drst_s(rst0), dtmp_s(conv_dim), dout_s(static_cast<std::size_t>(M) * v_dim);

      const std::uint64_t tc_before = gdn_tc_prefill_launch_count_cuda();
      gdn_prefill_sigmoid_f32_cuda(dqkv.p, dz.p, dal.p, dbe.p, dwconv.p, ddtb.p, da.p, dnw.p, 1e-6f, M, kCk, kKh, kVh,
                                   kHd, dcst_b.p, drst_b.p, dtmp_b.p, dout_b.p, stream, false, repeat_interleave);
      const std::uint64_t tc_after = gdn_tc_prefill_launch_count_cuda();
      for (int t = 0; t < M; ++t) {
        gdn_step_sigmoid_f32_cuda(dqkv.p + static_cast<std::size_t>(t) * conv_dim,
                                  dz.p + static_cast<std::size_t>(t) * v_dim, dal.p + static_cast<std::size_t>(t) * kVh,
                                  dbe.p + static_cast<std::size_t>(t) * kVh, dwconv.p, ddtb.p, da.p, dnw.p, 1e-6f, kCk,
                                  kKh, kVh, kHd, dcst_s.p, drst_s.p, dtmp_s.p,
                                  dout_s.p + static_cast<std::size_t>(t) * v_dim, stream, repeat_interleave);
      }
      CUDA_CHECK(cudaStreamSynchronize(stream));
      const auto h_ref = dout_s.to_host();
      const auto h_got = dout_b.to_host();
      const float out_diff = max_abs_diff(h_ref, h_got);
      double num_sq = 0.0, den_sq = 0.0;
      for (std::size_t i = 0; i < h_ref.size(); ++i) {
        const double d = static_cast<double>(h_got[i]) - static_cast<double>(h_ref[i]);
        num_sq += d * d;
        den_sq += static_cast<double>(h_ref[i]) * static_cast<double>(h_ref[i]);
      }
      const float out_rel = static_cast<float>(std::sqrt(num_sq / std::max(den_sq, 1e-24)));
      const float cst_diff = max_abs_diff(dcst_s.to_host(), dcst_b.to_host());
      const float rst_diff = max_abs_diff(drst_s.to_host(), drst_b.to_host());
      std::printf("  GDN prefill (M=%d, repeat_interleave=%d, tc=%d): out_rel=%.3e out_abs=%.3e conv_diff=%.3e rec_diff=%.3e\n",
                  M, int(repeat_interleave), int(tc_after > tc_before), out_rel, out_diff, cst_diff, rst_diff);
      if (tc_supported) {
        CHECK(tc_after == tc_before + 1u);
      } else {
        CHECK(tc_after == tc_before);
      }
      CHECK(cst_diff == 0.0f);
      CHECK(out_rel < 1e-2f);
      CHECK(out_diff < 5e-2f);
      CHECK(rst_diff < 5e-3f);

      if (repeat_interleave && M == 64) {
        // Verify CUDA graph capture forces scalar FP32 fallback (zero TC launches / no cudaMallocAsync in graph).
        cudaStream_t cap_stream = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking));
        DevVec<float> dcst_cap(cst0), drst_cap(rst0), dtmp_cap(static_cast<std::size_t>(M) * conv_dim),
            dout_cap(static_cast<std::size_t>(M) * v_dim);
        cudaGraph_t gdn_graph = nullptr;
        cudaGraphExec_t gdn_exec = nullptr;
        const std::uint64_t tc_cap_before = gdn_tc_prefill_launch_count_cuda();
        CUDA_CHECK(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal));
        gdn_prefill_sigmoid_f32_cuda(dqkv.p, dz.p, dal.p, dbe.p, dwconv.p, ddtb.p, da.p, dnw.p, 1e-6f, M, kCk, kKh, kVh,
                                     kHd, dcst_cap.p, drst_cap.p, dtmp_cap.p, dout_cap.p, cap_stream, false, true);
        CUDA_CHECK(cudaStreamEndCapture(cap_stream, &gdn_graph));
        const std::uint64_t tc_cap_after = gdn_tc_prefill_launch_count_cuda();
        CUDA_CHECK(cudaGraphInstantiate(&gdn_exec, gdn_graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphLaunch(gdn_exec, cap_stream));
        CUDA_CHECK(cudaStreamSynchronize(cap_stream));
        CUDA_CHECK(cudaGraphExecDestroy(gdn_exec));
        CUDA_CHECK(cudaGraphDestroy(gdn_graph));
        CUDA_CHECK(cudaStreamDestroy(cap_stream));
        CHECK(tc_cap_after == tc_cap_before);
        const float cap_out_diff = max_abs_diff(h_ref, dout_cap.to_host());
        const float cap_rst_diff = max_abs_diff(drst_s.to_host(), drst_cap.to_host());
        std::printf("  GDN prefill CUDA-graph capture fallback (M=64): out_abs=%.3e rec_diff=%.3e\n", cap_out_diff,
                    cap_rst_diff);
        CHECK(cap_out_diff < 1e-5f);
        CHECK(cap_rst_diff < 1e-5f);
      }

      if (repeat_interleave && M == 100) {
        // Verify INGINE_QWEN4EXP_GDN_TC=0 forces exact FP32 scalar recurrence parity with single-step oracle.
        ::setenv("INGINE_QWEN4EXP_GDN_TC", "0", 1);
        DevVec<float> dcst_off(cst0), drst_off(rst0), dout_off(static_cast<std::size_t>(M) * v_dim);
        const std::uint64_t tc_off_before = gdn_tc_prefill_launch_count_cuda();
        gdn_prefill_sigmoid_f32_cuda(dqkv.p, dz.p, dal.p, dbe.p, dwconv.p, ddtb.p, da.p, dnw.p, 1e-6f, M, kCk, kKh, kVh,
                                     kHd, dcst_off.p, drst_off.p, dtmp_b.p, dout_off.p, stream, false, true);
        const std::uint64_t tc_off_after = gdn_tc_prefill_launch_count_cuda();
        CUDA_CHECK(cudaStreamSynchronize(stream));
        ::setenv("INGINE_QWEN4EXP_GDN_TC", "1", 1);
        CHECK(tc_off_after == tc_off_before);
        const float off_out_diff = max_abs_diff(h_ref, dout_off.to_host());
        const float off_rst_diff = max_abs_diff(drst_s.to_host(), drst_off.to_host());
        std::printf("  GDN prefill INGINE_QWEN4EXP_GDN_TC=0 (M=100): out_abs=%.3e rec_diff=%.3e\n", off_out_diff,
                    off_rst_diff);
        CHECK(off_out_diff < 1e-5f);
        CHECK(off_rst_diff < 1e-5f);
      }
    }
  }
  if (had_orig_tc_env) ::setenv("INGINE_QWEN4EXP_GDN_TC", saved_tc_env.c_str(), 1);
  else ::unsetenv("INGINE_QWEN4EXP_GDN_TC");

  // 4. L2-norm gridDim.x > 65535 safety check (m=70000 vs split 35000+35000).
  {
    constexpr int kM = 70000, kHalf = 35000, kKh = 1, kVh = 2, kHd = 4, kCk = 4;
    const int conv_dim = 2 * kKh * kHd + kVh * kHd;
    const int v_dim = kVh * kHd;
    const auto qkv = rand_f32(rng, static_cast<std::size_t>(kM) * conv_dim, 0.2f);
    const auto z = rand_f32(rng, static_cast<std::size_t>(kM) * v_dim, 0.2f);
    const auto al = rand_f32(rng, static_cast<std::size_t>(kM) * kVh, 0.2f);
    const auto be = rand_f32(rng, static_cast<std::size_t>(kM) * kVh, 0.2f);
    const auto wconv = rand_f32(rng, static_cast<std::size_t>(conv_dim) * kCk, 0.2f);
    const auto dtb = rand_f32(rng, kVh, 0.1f);
    const auto nw = rand_f32(rng, kHd, 1.0f);
    std::vector<float> ssm_a(kVh, -0.5f);
    std::vector<float> cst0(static_cast<std::size_t>(kCk) * conv_dim, 0.0f);
    std::vector<float> rst0(static_cast<std::size_t>(kVh) * kHd * kHd, 0.0f);

    DevVec<float> dqkv(qkv), dz(z), dal(al), dbe(be), dwconv(wconv), ddtb(dtb), da(ssm_a), dnw(nw);
    DevVec<float> dcst1(cst0), drst1(rst0), dtmp1(static_cast<std::size_t>(kM) * conv_dim),
        dout1(static_cast<std::size_t>(kM) * v_dim);
    DevVec<float> dcst2(cst0), drst2(rst0), dtmp2(static_cast<std::size_t>(kHalf) * conv_dim),
        dout2(static_cast<std::size_t>(kM) * v_dim);

    gdn_prefill_sigmoid_f32_cuda(dqkv.p, dz.p, dal.p, dbe.p, dwconv.p, ddtb.p, da.p, dnw.p, 1e-6f, kM, kCk, kKh, kVh,
                                 kHd, dcst1.p, drst1.p, dtmp1.p, dout1.p, stream, false, true);
    gdn_prefill_sigmoid_f32_cuda(dqkv.p, dz.p, dal.p, dbe.p, dwconv.p, ddtb.p, da.p, dnw.p, 1e-6f, kHalf, kCk, kKh, kVh,
                                 kHd, dcst2.p, drst2.p, dtmp2.p, dout2.p, stream, false, true);
    gdn_prefill_sigmoid_f32_cuda(dqkv.p + static_cast<std::size_t>(kHalf) * conv_dim,
                                 dz.p + static_cast<std::size_t>(kHalf) * v_dim,
                                 dal.p + static_cast<std::size_t>(kHalf) * kVh,
                                 dbe.p + static_cast<std::size_t>(kHalf) * kVh, dwconv.p, ddtb.p, da.p, dnw.p, 1e-6f,
                                 kHalf, kCk, kKh, kVh, kHd, dcst2.p, drst2.p, dtmp2.p,
                                 dout2.p + static_cast<std::size_t>(kHalf) * v_dim, stream, false, true);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CHECK(max_abs_diff(dout1.to_host(), dout2.to_host()) < 1e-5f);
    CHECK(max_abs_diff(drst1.to_host(), drst2.to_host()) < 1e-5f);
    CHECK(max_abs_diff(dcst1.to_host(), dcst2.to_host()) == 0.0f);
  }
  std::printf("PASS gdn_tc_prefill_parity (M=64/100/1088, TC=0 opt-out, M=70000 grid)\n");
}

}  // namespace

int main() {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    std::printf("skip: no CUDA device available\n");
    return 77;
  }
  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));
  std::mt19937 rng(20261126u);
  test_ggml_and_elastic_linear(rng, stream);
  test_hc_ple_gdn_qsa_moe(rng, stream);
  test_qsa_select_top_k_gpu(rng, stream);
  test_bf16_kv_and_long_rope(rng, stream);
  test_batched_prefill_kernels_parity(rng, stream);
  test_tc_bf16_dequant_lt_parity(rng, stream);
  test_grouped_elastic_moe_parity(rng, stream);
  test_thermal_bf16_kernels_parity(rng, stream);
  test_prefill_optimizations_parity_and_bench(rng, stream);
  test_pooled_qsa_rings_fused_pairs_and_kv_q4(rng, stream);
  test_qwen4_35b_stage2a_cuda_ops(rng, stream);
  test_top8_router_qsa_policy_and_gdn_tc_prefill_parity(rng, stream);
  CUDA_CHECK(cudaStreamDestroy(stream));
  std::printf("qwen4exp_cuda_ops: PASS\n");
  return 0;
}
