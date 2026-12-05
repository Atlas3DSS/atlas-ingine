// Oracle & end-to-end synthetic 48-visit parity tests for ingine_portable (CUDA-free).
#include "common/scalar_oracle.h"
#include "core/act.h"
#include "core/hal.h"
#include "core/ops.h"
#include "core/safetensors.h"
#include "portable/portable_dflash2.h"
#include "portable/portable_model.h"
#include "portable/portable_ops.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <numeric>
#include <thread>
#include <vector>

namespace {

using ingine::DeviceBuffer;
using ingine::DType;
using ingine::portable::PortableConfig;
using ingine::portable::PortableDenseMatrix;
using ingine::portable::PortableEngine;
using ingine::portable::PortableGenerateStats;
using ingine::portable::PortableKvCheckpointInfo;
using ingine::portable::PortableKvFormat;
using ingine::portable::PortableKvLoadResult;
using ingine::portable::PortableLayerWeights;
using ingine::portable::PortableProducerIdentity;
using ingine::portable::PortableSampling;
using ingine::portable::PortableState;
using ingine::portable::PortableWeights;
namespace detail = ingine::portable::detail;
namespace model = ingine::model;
namespace ops = ingine::ops;

int g_failures = 0;

#define CHECK(cond)                                                                           \
  do {                                                                                        \
    if (!(cond)) {                                                                            \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond);           \
      ++g_failures;                                                                           \
    }                                                                                         \
  } while (0)

#define CHECK_NEAR(a, b, tol)                                                                 \
  do {                                                                                        \
    const double a_ = static_cast<double>(a);                                                 \
    const double b_ = static_cast<double>(b);                                                 \
    if (!std::isfinite(a_) || !std::isfinite(b_) || std::fabs(a_ - b_) > (tol)) {             \
      std::fprintf(stderr, "%s:%d: check near failed: %s=%.8g vs %s=%.8g (tol=%.3g)\n",       \
                   __FILE__, __LINE__, #a, a_, #b, b_, static_cast<double>(tol));             \
      ++g_failures;                                                                           \
    }                                                                                         \
  } while (0)

bool throws_ex(const std::function<void()>& fn) {
  try {
    fn();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

struct XorRng {
  std::uint64_t s = 0x9e3779b97f4a7c15ull;
  explicit XorRng(std::uint64_t seed) : s(seed ? seed : 1) {}
  std::uint64_t next() {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 0x2545F4914F6CDD1Dull;
  }
  float uniform(float lo, float hi) {
    const double u = static_cast<double>(next() >> 11) / static_cast<double>(1ull << 53);
    return static_cast<float>(lo + (hi - lo) * u);
  }
  std::uint8_t byte() { return static_cast<std::uint8_t>(next() & 0xffu); }
};

void test_fp8_roundtrip() {
  for (int i = 0; i < 256; ++i) {
    const std::uint8_t b = static_cast<std::uint8_t>(i);
    if ((b & 0x7fu) == 0x7fu) continue;  // E4M3FN NaN
    const float v = ops::decode_fp8_e4m3fn(b);
    const std::uint8_t enc = detail::float_to_fp8_e4m3fn_sat(v);
    if ((b & 0x7fu) == 0x00u) {
      CHECK(enc == b);  // preserves signed zero
    } else {
      CHECK(enc == b);
    }
  }
  CHECK(detail::float_to_fp8_e4m3fn_sat(1000.0f) == 0x7eu);
  CHECK(detail::float_to_fp8_e4m3fn_sat(-1000.0f) == 0xfeu);
  CHECK(detail::float_to_fp8_e4m3fn_sat(std::numeric_limits<float>::quiet_NaN()) == 0x7fu);
}

void test_q4_kv_oracle() {
  XorRng rng(101);
  constexpr int H = model::KV_DIM;
  std::vector<float> row(H);
  for (int iter = 0; iter < 8; ++iter) {
    for (int i = 0; i < H; ++i) row[i] = detail::act_round(rng.uniform(-4.5f, 4.5f));
    std::uint8_t packed[model::KV_Q4_ROW_BYTES]{};
    std::vector<float> dq1(H), dq2(H);
    detail::quantize_q4_0_kv_row(row.data(), packed, dq1.data());
    detail::dequantize_q4_0_kv_row(packed, dq2.data());
    for (int i = 0; i < H; ++i) {
      CHECK(dq1[i] == dq2[i]);
      CHECK(std::fabs(dq1[i] - row[i]) <= 1.25f);
    }
  }
}

void test_mix_and_gates_and_router_oracle() {
  XorRng rng(202);
  constexpr int H = model::HIDDEN;
  constexpr int M = 3;
  constexpr int Q = 2;

  std::vector<float> b0(M * H), b1(M * H), base(M * H), write(M * H);
  std::vector<float> queries(Q * H), norm_w(Q * H), out_f32(Q * M * H), part_out(M * H);
  std::vector<std::uint16_t> out_act(Q * M * H);
  for (auto& v : b0) v = rng.uniform(-1.0f, 1.0f);
  for (auto& v : b1) v = rng.uniform(-1.0f, 1.0f);
  for (auto& v : base) v = rng.uniform(-1.0f, 1.0f);
  for (auto& v : write) v = rng.uniform(-1.0f, 1.0f);
  for (auto& v : queries) v = rng.uniform(-0.5f, 0.5f);
  for (auto& v : norm_w) v = rng.uniform(0.5f, 1.5f);

  const std::array<const float*, 2> blocks = {b0.data(), b1.data()};
  detail::portable_mix(blocks, base.data(), write.data(), part_out.data(), queries.data(), Q,
                       norm_w.data(), M, out_act.data(), out_f32.data());

  // Independent FP64 oracle for portable_mix
  for (int m = 0; m < M; ++m) {
    std::vector<double> nw(H);
    for (int c = 0; c < H; ++c) {
      nw[c] = static_cast<double>(base[m * H + c]) + static_cast<double>(write[m * H + c]);
      CHECK_NEAR(part_out[m * H + c], nw[c], 1e-6);
    }
    std::array<std::vector<double>, 3> norm_st;
    for (int i = 0; i < 3; ++i) {
      norm_st[i].resize(H);
      double ss = 0.0;
      for (int c = 0; c < H; ++c) {
        const double val = (i == 0) ? b0[m * H + c] : (i == 1) ? b1[m * H + c] : nw[c];
        norm_st[i][c] = val;
        ss += val * val;
      }
      const double rinv = 1.0 / std::sqrt(ss / H + static_cast<double>(model::EPS));
      for (int c = 0; c < H; ++c) norm_st[i][c] *= rinv;
    }
    for (int q = 0; q < Q; ++q) {
      double lg[3]{};
      double mx = -1e30;
      for (int i = 0; i < 3; ++i) {
        double d = 0.0;
        for (int c = 0; c < H; ++c) d += static_cast<double>(queries[q * H + c]) * norm_st[i][c];
        lg[i] = d / 48.0;
        mx = std::max(mx, lg[i]);
      }
      double den = 0.0;
      for (int i = 0; i < 3; ++i) {
        lg[i] = std::exp(lg[i] - mx);
        den += lg[i];
      }
      std::vector<double> mixed(H, 0.0);
      double ss_m = 0.0;
      for (int c = 0; c < H; ++c) {
        for (int i = 0; i < 3; ++i) mixed[c] += (lg[i] / den) * norm_st[i][c];
        ss_m += mixed[c] * mixed[c];
        CHECK_NEAR(out_f32[(q * M + m) * H + c], mixed[c], 1e-5);
      }
      const double rinv_m = 1.0 / std::sqrt(ss_m / H + static_cast<double>(model::EPS));
      for (int c = 0; c < H; ++c) {
        const double expect = mixed[c] * rinv_m * static_cast<double>(norm_w[q * H + c]);
        CHECK_NEAR(detail::act_to_float(out_act[(q * M + m) * H + c]), ingine::act::host_round(static_cast<float>(expect)), 2e-2);
      }
    }
  }

  // Message gates check (1 group)
  constexpr int Rk = model::GATE_RANK;
  std::vector<float> msg(M * H);
  for (auto& v : msg) v = rng.uniform(-1.0f, 1.0f);
  std::vector<std::uint16_t> wd(Rk * 2 * H), wf(H * Rk), wg(H * Rk), gate_out(M * H);
  for (auto& v : wd) v = detail::float_to_act(rng.uniform(-0.08f, 0.08f));
  for (auto& v : wf) v = detail::float_to_act(rng.uniform(-0.08f, 0.08f));
  for (auto& v : wg) v = detail::float_to_act(rng.uniform(-0.08f, 0.08f));

  detail::portable_message_gates(out_f32.data(), false, msg.data(), 1, M, wd.data(), wf.data(), wg.data(),
                                 norm_w.data(), gate_out.data());
  for (int m = 0; m < M; ++m) {
    const float* hm = out_f32.data() + m * H;
    const float* mm = msg.data() + m * H;
    double ssh = 0.0, ssm = 0.0;
    for (int c = 0; c < H; ++c) {
      ssh += double(hm[c]) * double(hm[c]);
      ssm += double(mm[c]) * double(mm[c]);
    }
    const double rh = 1.0 / std::sqrt(ssh / H + double(model::EPS));
    const double rm = 1.0 / std::sqrt(ssm / H + double(model::EPS));
    std::vector<double> cat(2 * H);
    for (int c = 0; c < H; ++c) {
      cat[c] = double(detail::act_round(static_cast<float>(double(hm[c]) * rh)));
      cat[H + c] = double(detail::act_round(static_cast<float>(double(mm[c]) * rm)));
    }
    std::vector<double> gv(Rk, 0.0);
    for (int r = 0; r < Rk; ++r) {
      double acc = 0.0;
      for (int c = 0; c < 2 * H; ++c) acc += double(detail::act_to_float(wd[r * 2 * H + c])) * cat[c];
      gv[r] = double(detail::act_round(static_cast<float>(acc)));
    }
    std::vector<double> gated(H, 0.0);
    double ssg = 0.0;
    for (int c = 0; c < H; ++c) {
      double df = 0.0, dg = 0.0;
      for (int r = 0; r < Rk; ++r) {
        df += double(detail::act_to_float(wf[c * Rk + r])) * gv[r];
        dg += double(detail::act_to_float(wg[c * Rk + r])) * gv[r];
      }
      gated[c] = (1.0 - std::tanh(df)) * double(hm[c]) + std::tanh(dg) * double(mm[c]);
      ssg += gated[c] * gated[c];
    }
    const double ro = 1.0 / std::sqrt(ssg / H + double(model::EPS));
    for (int c = 0; c < H; ++c) {
      const double want = gated[c] * ro * double(norm_w[c]);
      CHECK_NEAR(detail::act_to_float(gate_out[m * H + c]), want, 3e-2);
    }
  }

  // Router check (tie breaking + ROUTE_SCALE)
  constexpr int NE = 16;
  std::vector<std::uint16_t> rw(NE * H);
  std::vector<float> rbias(NE, 0.0f);
  for (auto& v : rw) v = detail::float_to_act(rng.uniform(-0.05f, 0.05f));
  for (int e = 0; e < NE; ++e) rbias[e] = rng.uniform(-0.1f, 0.1f);
  std::vector<std::int32_t> r_idx(M * model::TOP_K);
  std::vector<float> r_wts(M * model::TOP_K);
  detail::portable_router(out_act.data(), M, NE, rw.data(), rbias.data(), r_idx.data(), r_wts.data());
  for (int m = 0; m < M; ++m) {
    float wsum = 0.0f;
    for (int k = 0; k < model::TOP_K; ++k) {
      CHECK(r_idx[m * model::TOP_K + k] >= 0 && r_idx[m * model::TOP_K + k] < NE);
      wsum += r_wts[m * model::TOP_K + k];
    }
    CHECK_NEAR(wsum, model::ROUTE_SCALE, 1e-4);
  }
}

void test_attn_step_oracle() {
  XorRng rng(303);
  PortableLayerWeights full_lw;
  full_lw.idx = 5;
  full_lw.full = true;
  full_lw.q_scale.assign(model::HEADS * model::HEAD_DIM, 0.5f);
  full_lw.r_scale.assign(model::HEADS * model::D_REL, 0.5f);
  full_lw.rel_proj.resize(model::D_REL * model::REL_EXTENT);
  for (auto& v : full_lw.rel_proj) v = rng.uniform(-0.2f, 0.2f);
  full_lw.k_static.resize(4 * model::KV_DIM);
  full_lw.v_static.resize(4 * model::KV_DIM);
  for (auto& v : full_lw.k_static) v = rng.uniform(-0.2f, 0.2f);
  for (auto& v : full_lw.v_static) v = rng.uniform(-0.2f, 0.2f);

  const int R = model::proj_rows(true);
  constexpr int M = 4;
  std::vector<float> proj(M * R);
  for (auto& v : proj) v = detail::act_round(rng.uniform(-0.5f, 0.5f));

  // Verify prefill(4) == 4x decode_step(1) for both Act and Fp8 full KV
  for (PortableKvFormat fmt : {PortableKvFormat::Act, PortableKvFormat::Fp8, PortableKvFormat::Q4_0}) {
    PortableState st_batch, st_seq;
    for (PortableState* st : {&st_batch, &st_seq}) {
      st->max_ctx = 16;
      st->kv_last_full = true;
      st->kv_format = fmt;
      st->k_ring.assign(static_cast<std::size_t>(model::NUM_SLIDING_VISITS) * model::WINDOW * model::KV_DIM, 0u);
      st->v_ring.assign(static_cast<std::size_t>(model::NUM_SLIDING_VISITS) * model::WINDOW * model::KV_DIM, 0u);
      st->ring_pos.assign(static_cast<std::size_t>(model::NUM_SLIDING_VISITS) * model::WINDOW, -1);
      const std::size_t fb = static_cast<std::size_t>(st->num_full_slots()) * st->max_ctx * st->full_row_bytes();
      st->k_full.assign(fb, 0u);
      st->v_full.assign(fb, 0u);
      st->conv_k.assign(static_cast<std::size_t>(model::NUM_VISITS) * 3 * model::KV_DIM, 0.0f);
      st->conv_v.assign(static_cast<std::size_t>(model::NUM_VISITS) * 3 * model::KV_DIM, 0.0f);
    }

    const int visit_full5 = 5;  // VISITS[5] is layer 5 (full)
    std::vector<std::uint16_t> out_batch(M * 3072), out_seq(M * 3072);
    detail::portable_attn_step(full_lw, visit_full5, st_batch, proj.data(), R, M, 0, out_batch.data(), 1);
    for (int t = 0; t < M; ++t) {
      detail::portable_attn_step(full_lw, visit_full5, st_seq, proj.data() + t * R, R, 1, t,
                                 out_seq.data() + t * 3072, 1);
    }
    for (int i = 0; i < M * 3072; ++i) {
      CHECK(out_batch[i] == out_seq[i]);
    }
  }
}

PortableDenseMatrix make_fp8_matrix(XorRng& rng, int rows, int cols, float scale_mag) {
  PortableDenseMatrix d;
  d.rows = rows;
  d.cols = cols;
  d.is_fp8 = true;
  const std::size_t total = static_cast<std::size_t>(rows) * cols;
  std::vector<std::uint8_t> w(total);
  std::vector<float> s(rows);
  std::array<std::uint8_t, 16> codes{};
  for (int i = 0; i < 16; ++i) {
    const float val = -1.5f + 0.2f * static_cast<float>(i);
    codes[i] = detail::float_to_fp8_e4m3fn_sat(val);
  }
  std::size_t idx = 0;
  while (idx + 8 <= total) {
    std::uint64_t r = rng.next();
    for (int k = 0; k < 8; ++k) {
      w[idx + k] = codes[r & 0xfu];
      r >>= 8;
    }
    idx += 8;
  }
  while (idx < total) {
    w[idx++] = codes[rng.next() & 0xfu];
  }
  for (auto& v : s) v = rng.uniform(scale_mag * 0.5f, scale_mag);
  d.fp8_weights = DeviceBuffer(w.size());
  d.fp8_weights.copy_from_host(w.data(), w.size());
  d.fp8_scales = DeviceBuffer(s.size() * sizeof(float));
  d.fp8_scales.copy_from_host(s.data(), s.size() * sizeof(float));
  return d;
}

PortableWeights make_synthetic_weights(XorRng& rng, int vocab, int num_experts) {
  constexpr int H = model::HIDDEN;
  constexpr int I = model::INTER;

  PortableWeights w;
  w.vocab_size = vocab;
  w.unpadded_vocab_size = vocab;
  w.num_experts = num_experts;
  w.embed_is_q4 = true;
  w.embed_q4.resize(static_cast<std::size_t>(vocab) * model::EMBED_Q4_ROW_BYTES);
  for (int v = 0; v < vocab; ++v) {
    std::uint8_t* row = w.embed_q4.data() + static_cast<std::size_t>(v) * model::EMBED_Q4_ROW_BYTES;
    const int blocks = H / 32;
    std::memset(row, 0, blocks * 16);
    for (int b = 0; b < blocks * 16; ++b) row[b] = static_cast<std::uint8_t>(rng.byte());
    for (int blk = 0; blk < blocks; ++blk) {
      const std::uint16_t d16 = ingine::act::host_float_to_fp16_bits(rng.uniform(0.01f, 0.04f));
      std::memcpy(row + blocks * 16 + blk * 2, &d16, 2);
    }
  }
  w.embed_norm.assign(H, 1.0f);
  w.message_queries.resize(12 * 4 * H);
  for (auto& v : w.message_queries) v = rng.uniform(-0.05f, 0.05f);
  w.final_query.assign(H, 0.02f);
  w.final_norm.assign(H, 1.0f);

  w.layers.reserve(model::LAYERS);
  for (int l = 0; l < model::LAYERS; ++l) {
    PortableLayerWeights lw;
    lw.idx = l;
    lw.full = model::is_full_layer(l);
    lw.loop = model::is_loop_layer(l);
    lw.q_scale.assign(model::HEADS * model::HEAD_DIM, 0.25f);
    lw.r_scale.assign(model::HEADS * model::D_REL, 0.25f);
    lw.rel_proj.assign(model::D_REL * model::REL_EXTENT, 0.01f);
    if (lw.full) {
      lw.k_static.assign(4 * model::KV_DIM, 0.01f);
      lw.v_static.assign(4 * model::KV_DIM, 0.01f);
    } else {
      lw.k_conv.assign(model::KV_DIM * 4, 0.01f);
      lw.v_conv.assign(model::KV_DIM * 4, 0.01f);
    }
    lw.attn_conv.assign(H * 4, 0.01f);
    lw.mlp_conv.assign(H * 4, 0.01f);
    lw.router_act.resize(static_cast<std::size_t>(num_experts) * H);
    for (auto& b : lw.router_act) b = detail::float_to_act(rng.uniform(-0.02f, 0.02f));
    lw.router_bias.assign(num_experts, 0.0f);
    if (l > 0) lw.attn_query.assign((lw.full ? 3 : 1) * H, 0.01f);
    lw.mlp_query.assign(H, 0.01f);

    if (lw.full) {
      lw.attn_norm3.assign(3 * H, 1.0f);
      lw.attn_norm_mix = lw.attn_norm3;
    } else {
      lw.attn_norm3.assign(3 * H, 1.0f);
      lw.attn_norm_mix.assign(H, 1.0f);
    }
    lw.mlp_norm1.assign(H, 1.0f);

    if (lw.loop) {
      constexpr int Rk = model::GATE_RANK;
      lw.qkv_gate_down.assign(static_cast<std::size_t>(3) * Rk * (2 * H), detail::float_to_act(0.002f));
      lw.qkv_gate_forget16.assign(static_cast<std::size_t>(3) * H * Rk, detail::float_to_act(0.002f));
      lw.qkv_gate_gain16.assign(static_cast<std::size_t>(3) * H * Rk, detail::float_to_act(0.002f));
      lw.mlp_gate_down.assign(static_cast<std::size_t>(Rk) * (2 * H), detail::float_to_act(0.002f));
      lw.mlp_gate_forget16.assign(static_cast<std::size_t>(H) * Rk, detail::float_to_act(0.002f));
      lw.mlp_gate_gain16.assign(static_cast<std::size_t>(H) * Rk, detail::float_to_act(0.002f));
    }

    if (!lw.full && !lw.loop) {
      lw.wproj_all = make_fp8_matrix(rng, model::PROJ_ROWS_SLIDING, H, 0.01f);
    } else {
      if (!lw.full) lw.wproj_all = make_fp8_matrix(rng, model::PROJ_ROWS_SLIDING, H, 0.01f);
      lw.wproj_qgrs = make_fp8_matrix(rng, model::SEG_BEGIN[model::SEG_K], H, 0.01f);
      lw.wproj_k = make_fp8_matrix(rng, model::SEG_ROWS[model::SEG_K], H, 0.01f);
      lw.wproj_v = make_fp8_matrix(rng, model::SEG_ROWS[model::SEG_V], H, 0.01f);
      if (lw.full) {
        lw.wproj_kdyn = make_fp8_matrix(rng, model::SEG_ROWS[model::SEG_K_DYN], H, 0.01f);
        lw.wproj_vdyn = make_fp8_matrix(rng, model::SEG_ROWS[model::SEG_V_DYN], H, 0.01f);
      }
    }
    lw.wo = make_fp8_matrix(rng, H, 3072, 0.01f);

    lw.experts.w13_bits = 2;
    lw.experts.w2_bits = 3;
    const std::size_t w13_c = static_cast<std::size_t>(num_experts) * ((2 * I) / 16) * (H / 16) * (32 * 2);
    const std::size_t w2_c = static_cast<std::size_t>(num_experts) * (H / 16) * (I / 16) * (32 * 3);
    lw.experts.w13_codes.resize(w13_c);
    lw.experts.w2_codes.resize(w2_c);
    for (std::size_t j = 0; j < w13_c; j += 17) lw.experts.w13_codes[j] = rng.byte();
    for (std::size_t j = 0; j < w2_c; j += 17) lw.experts.w2_codes[j] = rng.byte();
    const std::uint16_t sc16 = ingine::act::host_float_to_fp16_bits(0.02f);
    lw.experts.w13_rin.assign(static_cast<std::size_t>(num_experts) * H, sc16);
    lw.experts.w13_rout.assign(static_cast<std::size_t>(num_experts) * (2 * I), sc16);
    lw.experts.w2_rin.assign(static_cast<std::size_t>(num_experts) * I, sc16);
    lw.experts.w2_rout.assign(static_cast<std::size_t>(num_experts) * H, sc16);

    w.layers.push_back(std::move(lw));
  }

  w.unembed_slabs.push_back(make_fp8_matrix(rng, vocab, H, 0.02f));
  std::fill(w.config_sha256.begin(), w.config_sha256.end(), 0x5au);
  return w;
}

void test_synthetic_48visit_engine_and_ckpt() {
  XorRng rng(404);
  constexpr int V = 64;
  constexpr int NE = 8;
  PortableWeights w = make_synthetic_weights(rng, V, NE);

  PortableConfig cfg_lf;
  cfg_lf.max_ctx = 32;
  cfg_lf.kv_last_full = true;
  cfg_lf.kv_format = PortableKvFormat::Fp8;
  cfg_lf.num_threads = 2;

  auto engine = PortableEngine::create_for_test(std::move(w), cfg_lf);
  PortableState st_pre = engine->make_state();
  PortableState st_dec = engine->make_state();

  // #829 last_full 50% full-KV memory check (4 slots vs 8 slots)
  PortableState st_all = engine->make_state();
  {
    PortableConfig cfg_all = cfg_lf;
    cfg_all.kv_last_full = false;
    PortableWeights w2;
    w2.vocab_size = V;
    w2.unpadded_vocab_size = V;
    w2.embed_norm.assign(model::HIDDEN, 1.0f);
    auto e2 = PortableEngine::create_for_test(std::move(w2), cfg_all);
    st_all = e2->make_state();
    CHECK(st_pre.num_full_slots() == 4);
    CHECK(st_all.num_full_slots() == 8);
    CHECK(st_pre.k_full.size() * 2u == st_all.k_full.size());
    CHECK(st_pre.v_full.size() * 2u == st_all.v_full.size());
    CHECK(st_pre.allocated_bytes() < st_all.allocated_bytes());
  }

  const std::vector<std::int32_t> prompt = {1, 5, 13, 21, 34, 55};
  std::vector<float> logits_pre(V), logits_dec(V);
  engine->prefill(st_pre, prompt, 0, logits_pre.data());
  for (int t = 0; t < static_cast<int>(prompt.size()); ++t) {
    engine->decode_step(st_dec, prompt[t], t, t + 1 == static_cast<int>(prompt.size()) ? logits_dec.data() : nullptr);
  }
  CHECK(st_pre.length == 6 && st_dec.length == 6);
  for (int v = 0; v < V; ++v) {
    CHECK(std::isfinite(logits_pre[v]) && std::isfinite(logits_dec[v]));
    CHECK_NEAR(logits_pre[v], logits_dec[v], 2e-2);
  }

  // INGCKPT1 round-trip bit-exact continuation + loud mismatch rejection
  const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "ingine_portable_ckpt_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);
  const std::filesystem::path ckpt_path = tmp_dir / "state.ingckpt";
  const PortableProducerIdentity producer = engine->producer_identity(st_dec);
  CHECK(producer.valid);
  CHECK(producer.prefill_chunk == ingine::portable::kDefaultPrefillChunk);
  engine->save_kv_checkpoint(st_dec, prompt, ckpt_path);

  const PortableKvCheckpointInfo info = ingine::portable::inspect_portable_kv_checkpoint(ckpt_path);
  CHECK(info.pos == 6);
  CHECK(info.kv_last_full == true);
  CHECK(info.num_full_slots == 4);
  CHECK(info.kv_format == PortableKvFormat::Fp8);
  CHECK(info.has_logits == true);
  CHECK(info.has_producer_identity == true);
  CHECK(info.producer_dense_fp8 == true);
  CHECK(info.producer_prefill_chunk == ingine::portable::kDefaultPrefillChunk);
  CHECK(info.model_sha256 == engine->weights().config_sha256);
  CHECK(info.producer_sha256 == producer.producer_sha256);

  PortableState st_reloaded = engine->make_state();
  const int loaded_pos = engine->load_kv_checkpoint(st_reloaded, prompt, ckpt_path);
  CHECK(loaded_pos == 6);
  CHECK(st_reloaded.length == 6);
  CHECK(st_reloaded.history_tokens == prompt);

  // Next decode token from uninterrupted st_dec vs st_reloaded must be bit-identical
  std::vector<float> next_unint(V), next_reload(V);
  engine->decode_step(st_dec, 7, 6, next_unint.data());
  engine->decode_step(st_reloaded, 7, 6, next_reload.data());
  for (int v = 0; v < V; ++v) {
    CHECK(next_unint[v] == next_reload[v]);
  }

  // Reject mismatches loudly & support checked cold-restart fallback without mutating state
  {
    PortableState st_bad = engine->make_state();
    std::vector<std::int32_t> bad_prompt = prompt;
    bad_prompt[2] = 9;
    const PortableKvLoadResult cold_prompt = engine->try_load_kv_checkpoint(st_bad, bad_prompt, ckpt_path);
    CHECK(!cold_prompt.loaded && cold_prompt.pos == 0 && st_bad.length == 0);
    CHECK(throws_ex([&]() { (void)engine->load_kv_checkpoint(st_bad, bad_prompt, ckpt_path); }));

    PortableProducerIdentity bad_prod = producer;
    bad_prod.producer_sha256[0] ^= 0xffu;
    const PortableKvLoadResult cold_prod =
        ingine::portable::load_portable_kv_checkpoint_checked(st_bad, prompt, ckpt_path, bad_prod);
    CHECK(!cold_prod.loaded && cold_prod.pos == 0 && st_bad.length == 0);
    CHECK(throws_ex([&]() { (void)ingine::portable::load_portable_kv_checkpoint(st_bad, prompt, ckpt_path, bad_prod); }));

    PortableState st_bad_fmt = engine->make_state();
    st_bad_fmt.kv_format = PortableKvFormat::Q4_0;
    CHECK(throws_ex([&]() { (void)engine->load_kv_checkpoint(st_bad_fmt, prompt, ckpt_path); }));

    const std::filesystem::path bad_ckpt = tmp_dir / "corrupt.ingckpt";
    {
      std::FILE* f = std::fopen(bad_ckpt.string().c_str(), "wb");
      const char garbage[] = "BADMAGIC1234";
      std::fwrite(garbage, 1, sizeof(garbage), f);
      std::fclose(f);
    }
    CHECK(throws_ex([&]() { (void)ingine::portable::inspect_portable_kv_checkpoint(bad_ckpt); }));
  }

  std::filesystem::remove_all(tmp_dir);
}

void test_portable_sampling() {
  std::vector<float> logits = {1.0f, 3.0f, 3.0f, 0.5f, 2.0f};
  PortableSampling s_greedy;
  s_greedy.temperature = 0.0f;
  std::uint64_t ctr = 0;
  CHECK(detail::portable_sample(logits.data(), 5, s_greedy, ctr) == 1);  // lowest id wins tie

  s_greedy.banned_tokens = {1};
  CHECK(detail::portable_sample(logits.data(), 5, s_greedy, ctr) == 2);

  PortableSampling s_stoch;
  s_stoch.temperature = 0.8f;
  s_stoch.top_k = 3;
  s_stoch.top_p = 0.9f;
  s_stoch.seed = 12345;
  std::uint64_t c1 = 0, c2 = 0;
  const std::int32_t t1 = detail::portable_sample(logits.data(), 5, s_stoch, c1);
  const std::int32_t t2 = detail::portable_sample(logits.data(), 5, s_stoch, c2);
  CHECK(t1 == t2 && c1 == 1 && c2 == 1);
  CHECK(t1 >= 0 && t1 < 5);
}

void write_file_bytes(const std::filesystem::path& path, const void* data, std::size_t size) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  CHECK(static_cast<bool>(out));
  if (size > 0) {
    out.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
  }
  out.flush();
  CHECK(static_cast<bool>(out));
}

std::vector<std::uint8_t> read_file_bytes(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  CHECK(static_cast<bool>(in));
  const std::ifstream::pos_type sz = in.tellg();
  std::vector<std::uint8_t> buf(static_cast<std::size_t>(sz));
  in.seekg(0, std::ios::beg);
  if (sz > 0) in.read(reinterpret_cast<char*>(buf.data()), sz);
  return buf;
}

void test_swa_ring_boundary_parity() {
  // 1. Exact reproducer for sliding-window ring clobber at pos0 = 1024, M = 2:
  // pos 1 sits at slot (1 % 1024 = 1), which is within WIN = 1024 for p = 1024 (dist = 1023),
  // before p = 1025 overwrites slot (1025 % 1024 = 1).
  {
    PortableLayerWeights swa_lw;
    swa_lw.idx = 0;  // VISITS[0] is sliding (!full), ring_idx = 0
    swa_lw.full = false;
    swa_lw.q_scale.assign(model::HEADS * model::HEAD_DIM, 1.0f);
    swa_lw.r_scale.assign(model::HEADS * model::D_REL, 0.0f);
    swa_lw.rel_proj.assign(model::D_REL * model::REL_EXTENT, 0.0f);
    swa_lw.k_conv.assign(model::KV_DIM * 4, 0.0f);
    swa_lw.v_conv.assign(model::KV_DIM * 4, 0.0f);

    const int R = model::proj_rows(false);
    constexpr int M = 2;
    std::vector<float> proj(M * R, 0.0f);
    for (int m = 0; m < M; ++m) {
      float* pm = proj.data() + static_cast<std::size_t>(m) * R;
      std::fill(pm + model::SEG_BEGIN[model::SEG_SINK],
                pm + model::SEG_BEGIN[model::SEG_SINK] + model::SEG_ROWS[model::SEG_SINK], -20.0f);
    }

    auto init_ring_state = []() {
      PortableState st;
      st.max_ctx = 2048;
      st.kv_last_full = true;
      st.kv_format = PortableKvFormat::Fp8;
      st.k_ring.assign(static_cast<std::size_t>(model::NUM_SLIDING_VISITS) * model::WINDOW * model::KV_DIM, 0u);
      st.v_ring.assign(static_cast<std::size_t>(model::NUM_SLIDING_VISITS) * model::WINDOW * model::KV_DIM, 0u);
      st.ring_pos.assign(static_cast<std::size_t>(model::NUM_SLIDING_VISITS) * model::WINDOW, -1);
      st.conv_k.assign(static_cast<std::size_t>(model::NUM_VISITS) * 3 * model::KV_DIM, 0.0f);
      st.conv_v.assign(static_cast<std::size_t>(model::NUM_VISITS) * 3 * model::KV_DIM, 0.0f);
      std::int64_t* rpos = st.ring_pos_at(0);
      for (int p = 0; p < model::WINDOW; ++p) {
        rpos[p] = p;
      }
      // Populate only historical pos = 1 with nonzero value across all channels
      std::uint16_t* vr1 = st.v_ring_at(0) + static_cast<std::size_t>(1) * model::KV_DIM;
      const std::uint16_t one = detail::float_to_act(1.0f);
      std::fill(vr1, vr1 + model::KV_DIM, one);
      return st;
    };

    PortableState st_batch = init_ring_state();
    PortableState st_seq = init_ring_state();
    std::vector<std::uint16_t> out_batch(M * 3072), out_seq(M * 3072);
    detail::portable_attn_step(swa_lw, 0, st_batch, proj.data(), R, M, model::WINDOW, out_batch.data(), 2);
    for (int t = 0; t < M; ++t) {
      detail::portable_attn_step(swa_lw, 0, st_seq, proj.data() + static_cast<std::size_t>(t) * R, R, 1,
                                 model::WINDOW + t, out_seq.data() + static_cast<std::size_t>(t) * 3072, 1);
    }

    int nonzero_pos1024 = 0;
    int diffs = 0;
    for (int i = 0; i < M * 3072; ++i) {
      if (i < 3072 && detail::act_to_float(out_batch[i]) != 0.0f) ++nonzero_pos1024;
      if (out_batch[i] != out_seq[i]) ++diffs;
    }
    CHECK(nonzero_pos1024 == 3072);
    CHECK(diffs == 0);
    CHECK(st_batch.k_ring == st_seq.k_ring);
    CHECK(st_batch.v_ring == st_seq.v_ring);
    CHECK(st_batch.ring_pos == st_seq.ring_pos);
    CHECK(st_batch.conv_k == st_seq.conv_k);
    CHECK(st_batch.conv_v == st_seq.conv_v);
  }

  // 2. Randomized multi-chunk wrap around WIN = 1024 (M = 8 at 1020, then M = 6 at 1028 vs 14x serial M = 1)
  {
    XorRng rng(707);
    PortableLayerWeights swa_lw;
    swa_lw.idx = 0;
    swa_lw.full = false;
    swa_lw.q_scale.resize(model::HEADS * model::HEAD_DIM);
    swa_lw.r_scale.resize(model::HEADS * model::D_REL);
    swa_lw.rel_proj.resize(model::D_REL * model::REL_EXTENT);
    swa_lw.k_conv.resize(model::KV_DIM * 4);
    swa_lw.v_conv.resize(model::KV_DIM * 4);
    for (float& v : swa_lw.q_scale) v = rng.uniform(-0.5f, 0.5f);
    for (float& v : swa_lw.r_scale) v = rng.uniform(-0.5f, 0.5f);
    for (float& v : swa_lw.rel_proj) v = detail::act_round(rng.uniform(-0.2f, 0.2f));
    for (float& v : swa_lw.k_conv) v = detail::act_round(rng.uniform(-0.3f, 0.3f));
    for (float& v : swa_lw.v_conv) v = detail::act_round(rng.uniform(-0.3f, 0.3f));

    auto make_populated_ring = [&]() {
      XorRng hrng(808);
      PortableState st;
      st.max_ctx = 2048;
      st.kv_last_full = true;
      st.kv_format = PortableKvFormat::Fp8;
      st.k_ring.assign(static_cast<std::size_t>(model::NUM_SLIDING_VISITS) * model::WINDOW * model::KV_DIM, 0u);
      st.v_ring.assign(static_cast<std::size_t>(model::NUM_SLIDING_VISITS) * model::WINDOW * model::KV_DIM, 0u);
      st.ring_pos.assign(static_cast<std::size_t>(model::NUM_SLIDING_VISITS) * model::WINDOW, -1);
      st.conv_k.assign(static_cast<std::size_t>(model::NUM_VISITS) * 3 * model::KV_DIM, 0.0f);
      st.conv_v.assign(static_cast<std::size_t>(model::NUM_VISITS) * 3 * model::KV_DIM, 0.0f);
      std::uint16_t* kr = st.k_ring_at(0);
      std::uint16_t* vr = st.v_ring_at(0);
      std::int64_t* rp = st.ring_pos_at(0);
      for (int p = 0; p < 1020; ++p) {
        rp[p] = p;
        for (int c = 0; c < model::KV_DIM; ++c) {
          kr[static_cast<std::size_t>(p) * model::KV_DIM + c] = detail::float_to_act(hrng.uniform(-0.4f, 0.4f));
          vr[static_cast<std::size_t>(p) * model::KV_DIM + c] = detail::float_to_act(hrng.uniform(-0.4f, 0.4f));
        }
      }
      for (float& v : st.conv_k) v = detail::act_round(hrng.uniform(-0.2f, 0.2f));
      for (float& v : st.conv_v) v = detail::act_round(hrng.uniform(-0.2f, 0.2f));
      return st;
    };

    const int R = model::proj_rows(false);
    constexpr int T = 14;
    std::vector<float> proj(static_cast<std::size_t>(T) * R);
    for (float& v : proj) v = detail::act_round(rng.uniform(-0.5f, 0.5f));

    PortableState st_batch = make_populated_ring();
    PortableState st_seq = make_populated_ring();
    std::vector<std::uint16_t> out_batch(T * 3072), out_seq(T * 3072);

    detail::portable_attn_step(swa_lw, 0, st_batch, proj.data(), R, 8, 1020, out_batch.data(), 4);
    detail::portable_attn_step(swa_lw, 0, st_batch, proj.data() + static_cast<std::size_t>(8) * R, R, 6, 1028,
                               out_batch.data() + 8 * 3072, 4);
    for (int t = 0; t < T; ++t) {
      detail::portable_attn_step(swa_lw, 0, st_seq, proj.data() + static_cast<std::size_t>(t) * R, R, 1, 1020 + t,
                                 out_seq.data() + static_cast<std::size_t>(t) * 3072, 1);
    }

    int diffs = 0;
    for (int i = 0; i < T * 3072; ++i) {
      if (out_batch[i] != out_seq[i]) ++diffs;
    }
    CHECK(diffs == 0);
    CHECK(st_batch.k_ring == st_seq.k_ring);
    CHECK(st_batch.v_ring == st_seq.v_ring);
    CHECK(st_batch.ring_pos == st_seq.ring_pos);
    CHECK(st_batch.conv_k == st_seq.conv_k);
    CHECK(st_batch.conv_v == st_seq.conv_v);
  }
}

void test_checkpoint_producer_and_weight_mismatch() {
  constexpr int V = 64;
  constexpr int NE = 8;
  const std::vector<std::int32_t> prompt_save = {1, 5};
  const std::vector<std::int32_t> prompt_full = {1, 5, 13};

  PortableConfig cfg;
  cfg.max_ctx = 32;
  cfg.kv_last_full = true;
  cfg.kv_format = PortableKvFormat::Fp8;
  cfg.num_threads = 2;
  CHECK(cfg.prefill_chunk == 8);

  const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "ingine_portable_prod_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);
  const std::filesystem::path ckpt_path = tmp_dir / "prod.ingckpt";

  XorRng rng_a(909);
  PortableWeights wa = make_synthetic_weights(rng_a, V, NE);
  auto eng_a = PortableEngine::create_for_test(std::move(wa), cfg);
  PortableState st_a = eng_a->make_state();
  std::vector<float> logits(V);
  CHECK(eng_a->prefill(st_a, prompt_save, 0, logits.data()));
  eng_a->save_kv_checkpoint(st_a, prompt_save, ckpt_path);
  const PortableProducerIdentity prod_a = eng_a->producer_identity(st_a);
  CHECK(prod_a.valid && prod_a.prefill_chunk == 8 && prod_a.dense_fp8);

  const PortableKvCheckpointInfo info = ingine::portable::inspect_portable_kv_checkpoint(ckpt_path);
  CHECK(info.has_producer_identity && info.producer_prefill_chunk == 8 && info.producer_dense_fp8);

  // Positive same-producer resume
  {
    PortableState st_ok = eng_a->make_state();
    const PortableKvLoadResult res = eng_a->try_load_kv_checkpoint(st_ok, prompt_full, ckpt_path);
    CHECK(res.loaded && res.pos == 2 && st_ok.length == 2);
  }

  // 1. In-memory weight-only mutation (expert code byte flipped) with IDENTICAL config_sha256
  {
    XorRng rng_b(909);
    PortableWeights wb = make_synthetic_weights(rng_b, V, NE);
    wb.layers[0].experts.w13_codes[0] ^= 0x01u;
    auto eng_b = PortableEngine::create_for_test(std::move(wb), cfg);
    CHECK(eng_b->weights().config_sha256 == eng_a->weights().config_sha256);
    CHECK(eng_b->weights().package_sha256 != eng_a->weights().package_sha256);
    PortableState st_b = eng_b->make_state();
    const PortableKvLoadResult cold = eng_b->try_load_kv_checkpoint(st_b, prompt_full, ckpt_path);
    CHECK(!cold.loaded && cold.pos == 0 && st_b.length == 0 && !cold.reject_reason.empty());
    CHECK(throws_ex([&]() { (void)eng_b->load_kv_checkpoint(st_b, prompt_full, ckpt_path); }));
  }

  // 2. In-memory FP8 dense/unembed weight-only mutation with IDENTICAL config_sha256
  {
    XorRng rng_c(909);
    PortableWeights wc = make_synthetic_weights(rng_c, V, NE);
    PortableDenseMatrix mutated_unembed;
    ingine::portable::PortableDenseMatrix& orig_u = wc.unembed_slabs[0];
    mutated_unembed.rows = orig_u.rows;
    mutated_unembed.cols = orig_u.cols;
    mutated_unembed.is_fp8 = true;
    const std::size_t n_w = static_cast<std::size_t>(mutated_unembed.rows) * mutated_unembed.cols;
    std::vector<std::uint8_t> raw_w(n_w);
    std::vector<float> raw_s(mutated_unembed.rows);
    orig_u.fp8_weights.copy_to_host(raw_w.data(), n_w);
    orig_u.fp8_scales.copy_to_host(raw_s.data(), raw_s.size() * sizeof(float));
    raw_w[7] ^= 0x01u;
    mutated_unembed.fp8_weights = DeviceBuffer(n_w);
    mutated_unembed.fp8_weights.copy_from_host(raw_w.data(), n_w);
    mutated_unembed.fp8_scales = DeviceBuffer(raw_s.size() * sizeof(float));
    mutated_unembed.fp8_scales.copy_from_host(raw_s.data(), raw_s.size() * sizeof(float));
    wc.unembed_slabs[0] = std::move(mutated_unembed);

    auto eng_c = PortableEngine::create_for_test(std::move(wc), cfg);
    CHECK(eng_c->weights().config_sha256 == eng_a->weights().config_sha256);
    CHECK(eng_c->weights().package_sha256 != eng_a->weights().package_sha256);
    PortableState st_c = eng_c->make_state();
    const PortableKvLoadResult cold = eng_c->try_load_kv_checkpoint(st_c, prompt_full, ckpt_path);
    CHECK(!cold.loaded && cold.pos == 0 && st_c.length == 0);
  }

  // 3. Prefill chunk mismatch (chunk 4 vs 8) must cold-restart rather than resume
  {
    XorRng rng_d(909);
    PortableWeights wd = make_synthetic_weights(rng_d, V, NE);
    PortableConfig cfg4 = cfg;
    cfg4.prefill_chunk = 4;
    auto eng_4 = PortableEngine::create_for_test(std::move(wd), cfg4);
    PortableState st_4 = eng_4->make_state();
    const PortableKvLoadResult cold = eng_4->try_load_kv_checkpoint(st_4, prompt_full, ckpt_path);
    CHECK(!cold.loaded && cold.pos == 0 && st_4.length == 0);
    CHECK(throws_ex([&]() { (void)eng_4->load_kv_checkpoint(st_4, prompt_full, ckpt_path); }));
  }

  // 4. Legacy header without producer identity (bytes 144..191 zeroed) must cold-restart
  {
    const std::filesystem::path legacy_ckpt = tmp_dir / "legacy.ingckpt";
    std::vector<std::uint8_t> bytes = read_file_bytes(ckpt_path);
    CHECK(bytes.size() >= 200u);
    std::fill(bytes.begin() + 144, bytes.begin() + 192, 0u);
    write_file_bytes(legacy_ckpt, bytes.data(), bytes.size());

    const PortableKvCheckpointInfo leg_info = ingine::portable::inspect_portable_kv_checkpoint(legacy_ckpt);
    CHECK(!leg_info.has_producer_identity);
    PortableState st_leg = eng_a->make_state();
    const PortableKvLoadResult cold = eng_a->try_load_kv_checkpoint(st_leg, prompt_full, legacy_ckpt);
    CHECK(!cold.loaded && cold.pos == 0 && st_leg.length == 0);
  }

  // 5. On-disk Safetensors model package digest: identical JSON configs + 1-byte weight flip inside .safetensors
  {
    const std::filesystem::path pkg_dir = tmp_dir / "pkg_disk";
    std::filesystem::create_directories(pkg_dir);
    const std::string cfg_str = "{\"vocab_size\":64}";
    const std::string qcfg_str = "{\"quant\":\"exl3\"}";
    const std::string idx_str = "{\"weight_map\":{\"t_u8\":\"model.safetensors\",\"t_f32\":\"model.safetensors\"}}";
    write_file_bytes(pkg_dir / "config.json", cfg_str.data(), cfg_str.size());
    write_file_bytes(pkg_dir / "hf_quant_config.json", qcfg_str.data(), qcfg_str.size());
    write_file_bytes(pkg_dir / "model.safetensors.index.json", idx_str.data(), idx_str.size());

    std::vector<std::uint8_t> st_payload(32, 0x33u);
    const nlohmann::json st_hdr = {
        {"t_u8", {{"dtype", "U8"}, {"shape", {16}}, {"data_offsets", {0, 16}}}},
        {"t_f32", {{"dtype", "F32"}, {"shape", {4}}, {"data_offsets", {16, 32}}}},
    };
    const std::string st_hdr_str = st_hdr.dump();
    const std::uint64_t hdr_len = static_cast<std::uint64_t>(st_hdr_str.size());
    const std::filesystem::path st_path = pkg_dir / "model.safetensors";
    {
      std::ofstream out(st_path, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
      out.write(st_hdr_str.data(), static_cast<std::streamsize>(st_hdr_str.size()));
      out.write(reinterpret_cast<const char*>(st_payload.data()), static_cast<std::streamsize>(st_payload.size()));
    }

    ingine::SafetensorsModel sm1(pkg_dir);
    const std::array<std::uint8_t, 32> pkg_sha1 = ingine::portable::compute_portable_model_package_sha256(
        sm1, cfg_str, qcfg_str, idx_str, {}, 2);
    PortableProducerIdentity prod1 = prod_a;
    prod1.package_sha256 = pkg_sha1;
    prod1.producer_sha256 = ingine::portable::compute_portable_producer_sha256(prod1);

    const std::filesystem::path pkg_ckpt = tmp_dir / "pkg_disk.ingckpt";
    ingine::portable::save_portable_kv_checkpoint(st_a, prompt_save, pkg_ckpt, prod1);

    // Flip 1 single byte in the .safetensors weight payload without altering any JSON files
    std::vector<std::uint8_t> st_bytes = read_file_bytes(st_path);
    st_bytes.back() ^= 0x01u;
    write_file_bytes(st_path, st_bytes.data(), st_bytes.size());

    ingine::SafetensorsModel sm2(pkg_dir);
    const std::array<std::uint8_t, 32> pkg_sha2 = ingine::portable::compute_portable_model_package_sha256(
        sm2, cfg_str, qcfg_str, idx_str, {}, 2);
    CHECK(pkg_sha2 != pkg_sha1);
    PortableProducerIdentity prod2 = prod_a;
    prod2.package_sha256 = pkg_sha2;
    prod2.producer_sha256 = ingine::portable::compute_portable_producer_sha256(prod2);
    CHECK(prod2.producer_sha256 != prod1.producer_sha256);

    PortableState st_disk = eng_a->make_state();
    const PortableKvLoadResult cold =
        ingine::portable::load_portable_kv_checkpoint_checked(st_disk, prompt_full, pkg_ckpt, prod2);
    CHECK(!cold.loaded && cold.pos == 0 && st_disk.length == 0);
    CHECK(throws_ex([&]() { (void)ingine::portable::load_portable_kv_checkpoint(st_disk, prompt_full, pkg_ckpt, prod2); }));
  }

  std::filesystem::remove_all(tmp_dir);
}

void test_prefill_cancel_and_no_unfinished_save() {
  constexpr int V = 288;
  constexpr int NE = 8;
  const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "ingine_portable_cancel_test";
  std::filesystem::remove_all(tmp_dir);
  const std::filesystem::path chat_dir = tmp_dir / "chat_pkg";
  std::filesystem::create_directories(chat_dir);

  // Build minimal valid ChatFormat (all 256 GPT-2 byte tokens + 12 required added_tokens + Jinja template)
  {
    nlohmann::ordered_json vocab = nlohmann::ordered_json::object();
    int next_cp = 256;
    for (int b = 0; b < 256; ++b) {
      const bool visible = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
      const int cp = visible ? b : next_cp++;
      std::string sym;
      if (cp < 0x80) {
        sym.push_back(static_cast<char>(cp));
      } else {
        sym.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        sym.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
      }
      vocab[sym] = b;
    }
    int next_id = 256;
    const std::vector<std::string> specials = {
        "<|message_model|>",
        "<|message_user|>",
        "<|message_system|>",
        "<|message_tool|>",
        "<|content_text|>",
        "<|content_thinking|>",
        "<|content_invoke_tool_json|>",
        "<|content_invoke_tool_text|>",
        "<|content_tool_error|>",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
        "<|endoftext|>",
    };
    nlohmann::ordered_json added = nlohmann::ordered_json::array();
    for (const auto& sp : specials) {
      added.push_back({{"id", next_id++},
                       {"content", sp},
                       {"single_word", false},
                       {"lstrip", false},
                       {"rstrip", false},
                       {"normalized", false},
                       {"special", true}});
    }
    const char* kSplitRegex =
        "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        "|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
    const nlohmann::ordered_json tok_json = {
        {"normalizer", nullptr},
        {"pre_tokenizer",
         {{"type", "Sequence"},
          {"pretokenizers",
           nlohmann::ordered_json::array(
               {{{"type", "Split"}, {"pattern", {{"Regex", kSplitRegex}}}, {"behavior", "Isolated"}, {"invert", false}},
                {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}}})}}},
        {"decoder", {{"type", "ByteLevel"}}},
        {"added_tokens", added},
        {"model",
         {{"type", "BPE"},
          {"ignore_merges", true},
          {"byte_fallback", false},
          {"dropout", nullptr},
          {"continuing_subword_prefix", ""},
          {"end_of_word_suffix", ""},
          {"vocab", vocab},
          {"merges", nlohmann::ordered_json::array()}}},
    };
    const std::string tok_str = tok_json.dump();
    write_file_bytes(chat_dir / "tokenizer.json", tok_str.data(), tok_str.size());
    const std::string tpl =
        "{%- for m in messages -%}<|message_{{ m.role }}|><|content_text|>{{ m.content }}<|end_message|>{%- endfor -%}"
        "{%- if add_generation_prompt -%}<|message_model|>{%- if not enable_thinking -%}<|content_text|>{%- endif -%}{%- endif -%}";
    write_file_bytes(chat_dir / "chat_template.jinja", tpl.data(), tpl.size());
  }

  ingine::text::ChatFormat chat = ingine::text::ChatFormat::load(chat_dir);
  XorRng rng(1010);
  PortableWeights w = make_synthetic_weights(rng, V, NE);
  PortableConfig cfg;
  cfg.max_ctx = 64;
  cfg.prefill_chunk = 2;
  cfg.num_threads = 2;
  auto engine = PortableEngine::create_for_test(std::move(w), cfg, std::move(chat));

  // 1. Pre-set cancel_flag cancels generate_chat immediately without saving unfinished checkpoint
  const std::filesystem::path new_ckpt = tmp_dir / "never_written.ingckpt";
  const nlohmann::ordered_json msgs_short = nlohmann::ordered_json::array({{{"role", "user"}, {"content", "a"}}});
  PortableSampling samp;
  {
    PortableState st = engine->make_state();
    std::atomic<bool> cancel{true};
    const PortableGenerateStats st_cancel =
        engine->generate_chat(st, msgs_short, "none", 2, samp, {}, &cancel, new_ckpt);
    CHECK(st_cancel.finish_reason == "canceled");
    CHECK(st_cancel.generated_tokens == 0);
    CHECK(!st_cancel.checkpoint_saved);
    CHECK(!std::filesystem::exists(new_ckpt));
  }

  // 2. Bounded mid-prefill cancellation in prefill() via background signal
  {
    PortableState st_mid = engine->make_state();
    const std::vector<std::int32_t> long_prompt(16, 1);
    std::atomic<bool> cancel{false};
    std::thread stopper([&]() {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      cancel.store(true, std::memory_order_relaxed);
    });
    const bool ok = engine->prefill(st_mid, long_prompt, 0, nullptr, &cancel);
    stopper.join();
    CHECK(!ok);
    CHECK(st_mid.length < static_cast<int>(long_prompt.size()));
    CHECK(st_mid.length == 0 || (st_mid.length % cfg.prefill_chunk) == 0);
  }

  // 3. Valid completed turn writes checkpoint, then mid-prefill and decode cancellations preserve it untouched
  PortableSampling samp_ascii = samp;
  for (int t = 0; t < V; ++t) {
    if (t < static_cast<int>('a') || t > static_cast<int>('z')) {
      samp_ascii.banned_tokens.push_back(t);
    }
  }
  const std::filesystem::path saved_ckpt = tmp_dir / "chat_saved.ingckpt";
  {
    PortableState st1 = engine->make_state();
    const PortableGenerateStats ok1 = engine->generate_chat(st1, msgs_short, "none", 1, samp_ascii, {}, nullptr, saved_ckpt);
    CHECK(ok1.checkpoint_saved);
    CHECK(std::filesystem::exists(saved_ckpt));
  }
  const std::vector<std::uint8_t> saved_before = read_file_bytes(saved_ckpt);

  {
    PortableState st_mid_chat = engine->make_state();
    const nlohmann::ordered_json msgs_mid =
        nlohmann::ordered_json::array({{{"role", "user"}, {"content", "abcdefgh"}}});
    std::atomic<bool> cancel_mid{false};
    std::thread stopper_chat([&]() {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
      cancel_mid.store(true, std::memory_order_relaxed);
    });
    const PortableGenerateStats canc_mid =
        engine->generate_chat(st_mid_chat, msgs_mid, "none", 2, samp, {}, &cancel_mid, saved_ckpt);
    stopper_chat.join();
    CHECK(canc_mid.finish_reason == "canceled");
    CHECK(!canc_mid.checkpoint_saved);
    CHECK(st_mid_chat.length == 0 || (st_mid_chat.length % cfg.prefill_chunk) == 0);
  }

  {
    PortableState st2 = engine->make_state();
    std::atomic<bool> cancel2{false};
    const nlohmann::ordered_json msgs2 = nlohmann::ordered_json::array({{{"role", "user"}, {"content", "b"}}});
    const PortableGenerateStats canc2 = engine->generate_chat(
        st2, msgs2, "none", 2, samp_ascii, [](const ingine::text::Delta&, double) { return false; }, &cancel2, saved_ckpt);
    CHECK(canc2.finish_reason == "canceled");
    CHECK(!canc2.checkpoint_saved);
  }
  const std::vector<std::uint8_t> saved_after = read_file_bytes(saved_ckpt);
  CHECK(saved_before == saved_after);

  std::filesystem::remove_all(tmp_dir);
}

void test_moe_w13_w2_no_aliasing_and_q4_multislab() {
  // Regression test for cross-stream d_moe_w13 vs d_moe_w2 overwrite hazard on Vulkan,
  // plus Q4_0 embedding + multi-slab FP8 unembed coverage.
  constexpr int H = model::HIDDEN;
  constexpr int I = model::INTER;
  constexpr int V = 64;
  constexpr int NE = 8;

  auto make_q4_multislab_weights = [&](float sc13_val, float sc2_val) {
    XorRng rng(707);
    PortableWeights w = make_synthetic_weights(rng, V, NE);
    w.embed_is_q4 = true;
    w.embed_act.clear();
    w.embed_q4.resize(static_cast<std::size_t>(V) * model::EMBED_Q4_ROW_BYTES, 0u);
    const std::uint16_t q4_sc = ingine::act::host_float_to_fp16_bits(0.05f);
    for (int t = 0; t < V; ++t) {
      std::uint8_t* row = w.embed_q4.data() + static_cast<std::size_t>(t) * model::EMBED_Q4_ROW_BYTES;
      for (int b = 0; b < H / 2; ++b) {
        row[b] = static_cast<std::uint8_t>(((t * 13 + b * 7) & 0x0fu) | ((((t * 5 + b * 11) & 0x0fu)) << 4));
      }
      for (int g = 0; g < H / 32; ++g) {
        std::memcpy(row + (H / 2) + g * 2, &q4_sc, 2);
      }
    }
    // Split unembed into 2 slabs (32 + 32 rows) to match real multi-slab unembed path.
    w.unembed_slabs.clear();
    w.unembed_slabs.push_back(make_fp8_matrix(rng, 32, H, 0.05f));
    w.unembed_slabs.push_back(make_fp8_matrix(rng, 32, H, 0.05f));

    const std::uint16_t sc13 = ingine::act::host_float_to_fp16_bits(sc13_val);
    const std::uint16_t sc2 = ingine::act::host_float_to_fp16_bits(sc2_val);
    for (int l = 0; l < model::LAYERS; ++l) {
      auto& ex = w.layers[l].experts;
      for (std::size_t j = 0; j < ex.w13_codes.size(); ++j) {
        ex.w13_codes[j] = static_cast<std::uint8_t>((j * 37u + static_cast<std::size_t>(l)) & 0xffu);
      }
      for (std::size_t j = 0; j < ex.w2_codes.size(); ++j) {
        ex.w2_codes[j] = static_cast<std::uint8_t>((j * 91u + static_cast<std::size_t>(l) + 77u) & 0xffu);
      }
      ex.w13_rin.assign(static_cast<std::size_t>(NE) * H, sc13);
      ex.w13_rout.assign(static_cast<std::size_t>(NE) * (2 * I), sc13);
      ex.w2_rin.assign(static_cast<std::size_t>(NE) * I, sc2);
      ex.w2_rout.assign(static_cast<std::size_t>(NE) * H, sc2);
    }
    return w;
  };

  PortableConfig cfg;
  cfg.max_ctx = 16;
  cfg.num_threads = 2;
  const std::vector<std::int32_t> prompt = {1, 5, 13};

  // A_zero: w13=0, w2=0. A_w2only: w13=0, w2=0.5.
  // If w2 overwrites w13 before exl3_moe_up runs, A_w2only produces huge spurious MoE activations.
  std::vector<float> logits_zero(V), logits_w2only(V), logits_active(V);
  {
    auto eng = PortableEngine::create_for_test(make_q4_multislab_weights(0.0f, 0.0f), cfg);
    PortableState st = eng->make_state();
    CHECK(eng->prefill(st, prompt, 0, logits_zero.data()));
  }
  {
    auto eng = PortableEngine::create_for_test(make_q4_multislab_weights(0.0f, 0.5f), cfg);
    PortableState st = eng->make_state();
    CHECK(eng->prefill(st, prompt, 0, logits_w2only.data()));
  }
  {
    auto eng = PortableEngine::create_for_test(make_q4_multislab_weights(0.5f, 0.1f), cfg);
    PortableState st = eng->make_state();
    CHECK(eng->prefill(st, prompt, 0, logits_active.data()));
  }

  double max_alias_err = 0.0;
  double max_active_diff = 0.0;
  for (int v = 0; v < V; ++v) {
    CHECK(std::isfinite(logits_zero[v]) && std::isfinite(logits_w2only[v]) && std::isfinite(logits_active[v]));
    max_alias_err = std::max(max_alias_err, std::fabs(static_cast<double>(logits_w2only[v]) - logits_zero[v]));
    max_active_diff = std::max(max_active_diff, std::fabs(static_cast<double>(logits_active[v]) - logits_zero[v]));
  }
  CHECK(max_alias_err <= 1e-6);
  CHECK(max_active_diff > 1.0);
  std::printf("moe_w13_w2_no_aliasing max_alias_err=%.6g max_active_diff=%.6f\n", max_alias_err, max_active_diff);
}

void test_sha256_streaming_and_stage_timings() {
  // Verify streaming chunked tensor digest matches exact single-pass tensor digest on multi-MiB payloads
  // (exercises both scalar and ARMv8 HWCAP_SHA2 paths identically).
  const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "ingine_sha_stream_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  const std::size_t payload_bytes = (3u << 20) + 137u;  // > 1 MiB sub-block boundary + unaligned tail
  std::vector<std::uint8_t> payload(payload_bytes);
  for (std::size_t i = 0; i < payload_bytes; ++i) {
    payload[i] = static_cast<std::uint8_t>((i * 131u + (i >> 8) * 17u + 29u) & 0xffu);
  }
  const std::array<std::int64_t, 1> shape{static_cast<std::int64_t>(payload_bytes)};
  const auto mem_sha = ingine::portable::compute_portable_tensor_sha256("blob.w", "U8", shape, payload.data(), payload_bytes);

  const std::string hdr = std::string("{\"blob.w\":{\"dtype\":\"U8\",\"shape\":[") + std::to_string(payload_bytes) +
                          "],\"data_offsets\":[0," + std::to_string(payload_bytes) + "]}}";
  const std::uint64_t hdr_len = static_cast<std::uint64_t>(hdr.size());
  const std::filesystem::path st_path = tmp_dir / "model.safetensors";
  {
    std::ofstream out(st_path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&hdr_len), 8);
    out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
  }

  ingine::SafetensorsModel sm(st_path);
  std::uint64_t last_done = 0u;
  std::uint64_t last_total = 0u;
  int progress_events = 0;
  const auto pkg_from_disk = ingine::portable::compute_portable_model_package_sha256(
      sm, std::string("{}"), std::string("{}"), std::nullopt, {}, 2,
      [&](std::uint64_t done, std::uint64_t total) {
        CHECK(done >= last_done);
        CHECK(done <= total);
        last_done = done;
        last_total = total;
        ++progress_events;
      });
  CHECK(progress_events >= 2 && last_done == payload_bytes && last_total == payload_bytes);
  const std::map<std::string, std::array<std::uint8_t, 32>> pre = {{"blob.w", mem_sha}};
  const auto pkg_from_mem = ingine::portable::compute_portable_model_package_sha256(
      sm, std::string("{}"), std::string("{}"), std::nullopt, pre, 1);
  CHECK(pkg_from_disk == pkg_from_mem);

  std::filesystem::remove_all(tmp_dir);
}

void test_split_kv_attn_m1_parity() {
  if (!ops::has_portable_attn_m1_gpu_ops()) return;
  XorRng rng(7741);
  ingine::hal::Stream stream(0);

  for (bool is_full : {false, true}) {
    for (int kv_fmt_i : {0, 1}) {
      if (!is_full && kv_fmt_i == 1) continue;  // sliding always uses Act16 ring
      for (int pos : {40, 140}) {
        PortableLayerWeights lw;
        lw.idx = is_full ? 5 : 0;
        lw.full = is_full;
        lw.loop = false;
        lw.q_scale.resize(24 * 128);
        for (float& x : lw.q_scale) x = rng.uniform(0.5f, 1.5f);
        lw.r_scale.resize(24 * 16);
        for (float& x : lw.r_scale) x = rng.uniform(0.5f, 1.5f);
        lw.rel_proj.resize(16 * 1024);
        lw.rel_proj_rounded.resize(16 * 1024);
        for (std::size_t i = 0; i < lw.rel_proj.size(); ++i) {
          lw.rel_proj[i] = rng.uniform(-0.3f, 0.3f);
          lw.rel_proj_rounded[i] = detail::act_round(lw.rel_proj[i]);
        }
        if (is_full) {
          lw.k_static.resize(4 * 1024);
          lw.v_static.resize(4 * 1024);
          for (float& x : lw.k_static) x = rng.uniform(-0.5f, 0.5f);
          for (float& x : lw.v_static) x = rng.uniform(-0.5f, 0.5f);
        } else {
          lw.k_conv.resize(1024 * 4);
          lw.v_conv.resize(1024 * 4);
          for (float& x : lw.k_conv) x = rng.uniform(-0.5f, 0.5f);
          for (float& x : lw.v_conv) x = rng.uniform(-0.5f, 0.5f);
        }

        PortableState st;
        st.max_ctx = 256;
        st.kv_last_full = true;
        st.kv_format = (kv_fmt_i == 1) ? PortableKvFormat::Fp8 : PortableKvFormat::Act;
        st.k_ring.assign(static_cast<std::size_t>(model::NUM_SLIDING_VISITS) * model::WINDOW * model::KV_DIM, 0u);
        st.v_ring.assign(static_cast<std::size_t>(model::NUM_SLIDING_VISITS) * model::WINDOW * model::KV_DIM, 0u);
        st.ring_pos.assign(static_cast<std::size_t>(model::NUM_SLIDING_VISITS) * model::WINDOW, -1);
        const std::size_t full_b = static_cast<std::size_t>(st.num_full_slots()) * st.max_ctx * st.full_row_bytes();
        st.k_full.assign(full_b, 0u);
        st.v_full.assign(full_b, 0u);
        st.conv_k.assign(static_cast<std::size_t>(model::NUM_VISITS) * 3 * model::KV_DIM, 0.0f);
        st.conv_v.assign(static_cast<std::size_t>(model::NUM_VISITS) * 3 * model::KV_DIM, 0.0f);

        const int visit = is_full ? 5 : 0;
        for (int i = 0; i < 3 * model::KV_DIM; ++i) {
          st.conv_k_at(visit)[i] = rng.uniform(-0.5f, 0.5f);
          st.conv_v_at(visit)[i] = rng.uniform(-0.5f, 0.5f);
        }
        if (is_full) {
          const int fslot = st.full_slot(visit);
          std::uint8_t* kf = st.k_full_at(fslot);
          std::uint8_t* vf = st.v_full_at(fslot);
          for (int p = 0; p < pos; ++p) {
            for (int c = 0; c < model::KV_DIM; ++c) {
              const float kv = rng.uniform(-1.0f, 1.0f);
              const float vv = rng.uniform(-1.0f, 1.0f);
              if (kv_fmt_i == 1) {
                kf[p * model::KV_DIM + c] = detail::float_to_fp8_e4m3fn_sat(kv);
                vf[p * model::KV_DIM + c] = detail::float_to_fp8_e4m3fn_sat(vv);
              } else {
                const std::uint16_t kb = detail::float_to_act(kv);
                const std::uint16_t vb = detail::float_to_act(vv);
                std::memcpy(kf + (p * model::KV_DIM + c) * 2, &kb, 2);
                std::memcpy(vf + (p * model::KV_DIM + c) * 2, &vb, 2);
              }
            }
          }
        } else {
          const int ridx = model::RING_INDEX[visit];
          std::uint16_t* kr = st.k_ring_at(ridx);
          std::uint16_t* vr = st.v_ring_at(ridx);
          std::int64_t* rp = st.ring_pos_at(ridx);
          for (int p = 0; p < pos; ++p) {
            rp[p] = p;
            for (int c = 0; c < model::KV_DIM; ++c) {
              kr[p * model::KV_DIM + c] = detail::float_to_act(rng.uniform(-1.0f, 1.0f));
              vr[p * model::KV_DIM + c] = detail::float_to_act(rng.uniform(-1.0f, 1.0f));
            }
          }
        }

        const int R = model::proj_rows(is_full);
        std::vector<float> proj(static_cast<std::size_t>(R));
        for (float& x : proj) x = detail::act_round(rng.uniform(-0.8f, 0.8f));

        // Upload GPU inputs BEFORE CPU step mutates st.conv_k/v and KV row at `pos`.
        DeviceBuffer d_proj(proj.size() * sizeof(float));
        d_proj.copy_from_host(proj.data(), d_proj.bytes);
        DeviceBuffer d_qs(lw.q_scale.size() * sizeof(float));
        d_qs.copy_from_host(lw.q_scale.data(), d_qs.bytes);
        DeviceBuffer d_rs(lw.r_scale.size() * sizeof(float));
        d_rs.copy_from_host(lw.r_scale.data(), d_rs.bytes);
        DeviceBuffer d_rp(lw.rel_proj_rounded.size() * sizeof(float));
        d_rp.copy_from_host(lw.rel_proj_rounded.data(), d_rp.bytes);
        DeviceBuffer d_kcw(4 * 1024 * sizeof(float));
        DeviceBuffer d_vcw(4 * 1024 * sizeof(float));
        d_kcw.copy_from_host(is_full ? lw.k_static.data() : lw.k_conv.data(), d_kcw.bytes);
        d_vcw.copy_from_host(is_full ? lw.v_static.data() : lw.v_conv.data(), d_vcw.bytes);
        DeviceBuffer d_ck(3 * model::KV_DIM * sizeof(float));
        DeviceBuffer d_cv(3 * model::KV_DIM * sizeof(float));
        d_ck.copy_from_host(st.conv_k_at(visit), d_ck.bytes);
        d_cv.copy_from_host(st.conv_v_at(visit), d_cv.bytes);

        const std::size_t slot_b = is_full ? (static_cast<std::size_t>(st.max_ctx) * st.full_row_bytes())
                                           : (static_cast<std::size_t>(model::WINDOW) * model::KV_DIM * 2u);
        DeviceBuffer d_kc(slot_b), d_vc(slot_b), d_rpos(model::WINDOW * sizeof(std::int32_t));
        if (is_full) {
          const int fslot = st.full_slot(visit);
          d_kc.copy_from_host(st.k_full_at(fslot), slot_b);
          d_vc.copy_from_host(st.v_full_at(fslot), slot_b);
        } else {
          const int ridx = model::RING_INDEX[visit];
          d_kc.copy_from_host(st.k_ring_at(ridx), slot_b);
          d_vc.copy_from_host(st.v_ring_at(ridx), slot_b);
          std::vector<std::int32_t> rp32(model::WINDOW);
          for (int i = 0; i < model::WINDOW; ++i) rp32[i] = static_cast<std::int32_t>(st.ring_pos_at(ridx)[i]);
          d_rpos.copy_from_host(rp32.data(), d_rpos.bytes);
        }
        DeviceBuffer d_sq(24 * 128 * sizeof(float)), d_sr(24 * 1024 * sizeof(float)), d_out(24 * 128 * 2);

        // CPU oracle
        std::vector<std::uint16_t> out_cpu(24 * 128, 0u);
        detail::portable_attn_step(lw, visit, st, proj.data(), R, 1, pos, out_cpu.data(), 1, nullptr, nullptr);

        // GPU Split-KV path
        ops::PortableAttnM1Args at{};
        at.proj_f32 = static_cast<const float*>(d_proj.p);
        at.q_scale = static_cast<const float*>(d_qs.p);
        at.r_scale = static_cast<const float*>(d_rs.p);
        at.rel_proj = static_cast<const float*>(d_rp.p);
        at.k_cw = static_cast<const float*>(d_kcw.p);
        at.v_cw = static_cast<const float*>(d_vcw.p);
        at.conv_k_state = static_cast<float*>(d_ck.p);
        at.conv_v_state = static_cast<float*>(d_cv.p);
        at.k_cache_slot = d_kc.p;
        at.v_cache_slot = d_vc.p;
        at.kv_slot_bytes = slot_b;
        at.ring_pos_slot = is_full ? nullptr : static_cast<std::int32_t*>(d_rpos.p);
        at.scratch_q = static_cast<float*>(d_sq.p);
        at.scratch_rel = static_cast<float*>(d_sr.p);
        at.out_act = d_out.p;
        at.is_full = is_full;
        at.kv_format = static_cast<std::uint32_t>(kv_fmt_i);
        at.act_dtype = ingine::kActIsFP16 ? DType::FP16 : DType::BF16;
        at.pos = static_cast<std::uint32_t>(pos);
        at.tau = is_full ? (1.0f + 0.1f * std::log(std::max(static_cast<float>(pos + 1) / 8192.0f, 1.0f))) : 1.0f;
        at.q_off = static_cast<std::uint32_t>(model::SEG_BEGIN[model::SEG_Q]);
        at.gate_off = static_cast<std::uint32_t>(model::SEG_BEGIN[model::SEG_GATE]);
        at.rel_off = static_cast<std::uint32_t>(model::SEG_BEGIN[model::SEG_REL]);
        at.sink_off = static_cast<std::uint32_t>(model::SEG_BEGIN[model::SEG_SINK]);
        at.k_off = static_cast<std::uint32_t>(model::SEG_BEGIN[model::SEG_K]);
        at.v_off = static_cast<std::uint32_t>(model::SEG_BEGIN[model::SEG_V]);
        at.kdyn_off = is_full ? static_cast<std::uint32_t>(model::SEG_BEGIN[model::SEG_K_DYN]) : 0u;
        at.vdyn_off = is_full ? static_cast<std::uint32_t>(model::SEG_BEGIN[model::SEG_V_DYN]) : 0u;
        ops::run_portable_attn_m1(at, stream.handle());
        stream.synchronize();

        std::vector<std::uint16_t> out_gpu(24 * 128, 0u);
        d_out.copy_to_host(out_gpu.data(), d_out.bytes);
        float max_diff = 0.0f;
        for (std::size_t i = 0; i < out_cpu.size(); ++i) {
          const float d = std::fabs(detail::act_to_float(out_cpu[i]) - detail::act_to_float(out_gpu[i]));
          if (d > max_diff) max_diff = d;
        }
        std::printf("split_kv_attn_parity[full=%d kv=%d pos=%d]: max_diff=%.6g\n",
                    is_full ? 1 : 0, kv_fmt_i, pos, max_diff);
        CHECK(max_diff <= 1.0e-2f);
      }
    }
  }
}

bool f32_buffers_bit_exact_finite(const float* a, const float* b, std::size_t n, const char* label) {
  for (std::size_t i = 0; i < n; ++i) {
    std::uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a[i], sizeof(ua));
    std::memcpy(&ub, &b[i], sizeof(ub));
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
      std::printf("  NON-FINITE in %s at idx=%zu: a_bits=0x%08x b_bits=0x%08x\n", label, i, ua, ub);
      return false;
    }
    if (ua != ub) {
      std::printf("  BIT DIFF in %s at idx=%zu: a=%.8g (0x%08x) b=%.8g (0x%08x)\n",
                  label, i, a[i], ua, b[i], ub);
      return false;
    }
  }
  return true;
}

void test_verify_rollback_wraparound_parity() {
  constexpr int V = 64;
  constexpr int NE = 16;
  XorRng rng(10341034);
  PortableWeights w = make_synthetic_weights(rng, V, NE);
  PortableConfig cfg;
  cfg.max_ctx = 1200;
  cfg.kv_last_full = false;
  cfg.kv_format = PortableKvFormat::Fp8;
  cfg.num_threads = 2;
  auto eng = PortableEngine::create_for_test(std::move(w), cfg);

  // Seed a wrapped-around state at pos0 = 1050 (> WINDOW=1024) with non-zero KV and conv states.
  constexpr int pos0 = 1050;
  PortableState st0 = eng->make_state(cfg.max_ctx);
  st0.length = pos0;
  st0.history_tokens.resize(pos0, 1);
  for (int r = 0; r < model::NUM_SLIDING_VISITS; ++r) {
    auto* rk = st0.k_ring_at(r);
    auto* rv = st0.v_ring_at(r);
    auto* rp = st0.ring_pos_at(r);
    for (int s = 0; s < model::WINDOW; ++s) {
      // Slots 0..(pos0-1025) hold positions 1024..(pos0-1); slots (pos0-1024)..1023 hold (pos0-1024)..1023.
      const int p = (s < (pos0 - model::WINDOW)) ? (model::WINDOW + s) : s;
      rp[s] = p;
      for (int c = 0; c < model::KV_DIM; ++c) {
        rk[static_cast<std::size_t>(s) * model::KV_DIM + c] = detail::float_to_act(rng.uniform(-0.5f, 0.5f));
        rv[static_cast<std::size_t>(s) * model::KV_DIM + c] = detail::float_to_act(rng.uniform(-0.5f, 0.5f));
      }
    }
  }
  for (auto& b : st0.k_full) b = static_cast<std::uint8_t>(rng.byte() & 0x3fu);
  for (auto& b : st0.v_full) b = static_cast<std::uint8_t>(rng.byte() & 0x3fu);
  for (auto& f : st0.conv_k) f = detail::act_round(rng.uniform(-0.25f, 0.25f));
  for (auto& f : st0.conv_v) f = detail::act_round(rng.uniform(-0.25f, 0.25f));
  for (auto& f : st0.conv_attn) f = detail::act_round(rng.uniform(-0.25f, 0.25f));
  for (auto& f : st0.conv_mlp) f = detail::act_round(rng.uniform(-0.25f, 0.25f));

  PortableState st_seq = st0;
  PortableState st_spec = st0;

  // Run 3 speculative verify_block(M=8) + rollback_verify rounds (n_keep = 3, 5, 2) with mismatched drafts!
  const int n_keeps[3] = {3, 5, 2};
  std::vector<std::int32_t> accepted_seq;
  std::vector<std::vector<float>> spec_logits_seq;
  ingine::portable::PortableVerifySnapshot snap;
  std::vector<float> all_logits(8u * V);
  std::vector<std::uint16_t> taps(8u * 4u * model::HIDDEN);

  eng->invalidate_gpu_kv_cache();
  for (int rnd = 0; rnd < 3; ++rnd) {
    std::array<std::int32_t, 8> blk{};
    for (int m = 0; m < 8; ++m) blk[m] = static_cast<std::int32_t>((rnd * 17 + m * 5 + 3) % V);
    const int pcur = st_spec.length;
    CHECK(eng->verify_block(st_spec, blk, pcur, all_logits.data(), taps.data(), snap, /*track_thermal_heat=*/true));
    const int nk = n_keeps[rnd];
    for (int m = 0; m < nk; ++m) {
      accepted_seq.push_back(blk[m]);
      spec_logits_seq.emplace_back(all_logits.begin() + static_cast<std::ptrdiff_t>(m) * V,
                                   all_logits.begin() + static_cast<std::ptrdiff_t>(m + 1) * V);
    }
    eng->rollback_verify(st_spec, snap, nk, all_logits.data() + static_cast<std::size_t>(nk - 1) * V);
    CHECK(st_spec.has_logits);
  }

  // Now run exact M=1 decode_step on st_seq over the exact same accepted tokens!
  eng->invalidate_gpu_kv_cache();
  bool all_steps_bit_exact = true;
  std::vector<float> seq_logits(V);
  for (std::size_t i = 0; i < accepted_seq.size(); ++i) {
    eng->decode_step(st_seq, accepted_seq[i], st_seq.length, seq_logits.data());
    if (!f32_buffers_bit_exact_finite(spec_logits_seq[i].data(), seq_logits.data(),
                                      static_cast<std::size_t>(V), "verify_rollback_step_logits")) {
      std::printf("  verify_rollback_wraparound step=%zu (pos=%d) FAILED bit-exact finite check\n",
                  i, st_seq.length - 1);
      all_steps_bit_exact = false;
    }
  }
  const bool last_logits_eq =
      st_spec.has_logits && st_seq.has_logits &&
      st_spec.last_logits.size() == st_seq.last_logits.size() &&
      f32_buffers_bit_exact_finite(st_spec.last_logits.data(), st_seq.last_logits.data(),
                                   st_seq.last_logits.size(), "st_last_logits");
  const bool conv_eq =
      f32_buffers_bit_exact_finite(st_spec.conv_k.data(), st_seq.conv_k.data(), st_seq.conv_k.size(), "conv_k") &&
      f32_buffers_bit_exact_finite(st_spec.conv_v.data(), st_seq.conv_v.data(), st_seq.conv_v.size(), "conv_v") &&
      f32_buffers_bit_exact_finite(st_spec.conv_attn.data(), st_seq.conv_attn.data(), st_seq.conv_attn.size(), "conv_attn") &&
      f32_buffers_bit_exact_finite(st_spec.conv_mlp.data(), st_seq.conv_mlp.data(), st_seq.conv_mlp.size(), "conv_mlp");
  std::printf("verify_rollback_wraparound_parity: steps_bit_exact=%d last_logits_eq=%d k_ring_eq=%d rpos_eq=%d conv_eq=%d\n",
              all_steps_bit_exact ? 1 : 0,
              last_logits_eq ? 1 : 0,
              st_spec.k_ring == st_seq.k_ring ? 1 : 0,
              st_spec.ring_pos == st_seq.ring_pos ? 1 : 0,
              conv_eq ? 1 : 0);
  CHECK(all_steps_bit_exact);
  CHECK(last_logits_eq);
  CHECK(st_spec.k_ring == st_seq.k_ring);
  CHECK(st_spec.v_ring == st_seq.v_ring);
  CHECK(st_spec.ring_pos == st_seq.ring_pos);
  CHECK(conv_eq);

  // Verify rolled-back state's saved/reloaded checkpoint preserves bit-exact last_logits for exact-prefix reuse,
  // and that rollback_verify(..., accepted_last_logits=nullptr) invalidates has_logits so stale logits are never reused.
  const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "ingine_1034_rb_ckpt";
  std::filesystem::create_directories(tmp_dir);
  const std::filesystem::path ckpt_ok = tmp_dir / "rolled_ok.ingckpt";
  const std::filesystem::path ckpt_inv = tmp_dir / "rolled_inv.ingckpt";
  eng->save_kv_checkpoint(st_spec, st_spec.history_tokens, ckpt_ok);
  PortableState st_reloaded = eng->make_state(cfg.max_ctx);
  const int loaded_pos = eng->load_kv_checkpoint(st_reloaded, st_spec.history_tokens, ckpt_ok);
  CHECK(loaded_pos == st_seq.length);
  CHECK(st_reloaded.has_logits);
  CHECK(f32_buffers_bit_exact_finite(st_reloaded.last_logits.data(), st_seq.last_logits.data(),
                                     st_seq.last_logits.size(), "reloaded_last_logits"));

  PortableState st_inv = st0;
  eng->invalidate_gpu_kv_cache();
  std::array<std::int32_t, 8> blk_inv{3, 8, 13, 18, 23, 28, 33, 38};
  CHECK(eng->verify_block(st_inv, blk_inv, st_inv.length, all_logits.data(), taps.data(), snap, true));
  eng->rollback_verify(st_inv, snap, 3, nullptr);
  CHECK(!st_inv.has_logits);
  eng->save_kv_checkpoint(st_inv, st_inv.history_tokens, ckpt_inv);
  PortableState st_inv_reload = eng->make_state(cfg.max_ctx);
  const PortableKvLoadResult exact_reuse = eng->try_load_kv_checkpoint(st_inv_reload, st_inv.history_tokens, ckpt_inv);
  CHECK(!exact_reuse.loaded);
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
}

void test_speculative_stop_prefix_and_prefill_cache() {
  constexpr int V = 64;
  constexpr int NE = 16;
  XorRng rng(10349999);
  PortableWeights w = make_synthetic_weights(rng, V, NE);
  // Give each token v an orthogonal block in embed_act and wire unembed row (v + 1) % V to that block
  // so greedy decoding follows a deterministic non-repeating sequence (guaranteeing a mid-run stop token).
  constexpr int H = model::HIDDEN;
  constexpr int kBlk = H / V;  // 36
  w.embed_is_q4 = false;
  w.embed_q4.clear();
  w.embed_act.assign(static_cast<std::size_t>(V) * H, detail::float_to_act(0.0f));
  for (int v = 0; v < V; ++v) {
    for (int d = 0; d < kBlk; ++d) {
      w.embed_act[static_cast<std::size_t>(v) * H + static_cast<std::size_t>(v) * kBlk + d] =
          detail::float_to_act(2.0f);
    }
  }
  {
    PortableDenseMatrix um;
    um.rows = V;
    um.cols = H;
    um.is_fp8 = true;
    um.fp8_weights = DeviceBuffer(static_cast<std::size_t>(V) * H);
    um.fp8_scales = DeviceBuffer(static_cast<std::size_t>(V) * sizeof(float));
    auto* uw = static_cast<std::uint8_t*>(um.fp8_weights.p);
    auto* us = static_cast<float*>(um.fp8_scales.p);
    std::memset(uw, 0, um.fp8_weights.bytes);
    const std::uint8_t fp8_one = detail::float_to_fp8_e4m3fn_sat(1.0f);
    for (int v = 0; v < V; ++v) {
      const int next_v = (v + 1) % V;
      us[next_v] = 1.0f;
      for (int d = 0; d < kBlk; ++d) {
        uw[static_cast<std::size_t>(next_v) * H + static_cast<std::size_t>(v) * kBlk + d] = fp8_one;
      }
    }
    um.fp8_weights.flush_host_writes(um.fp8_weights.bytes);
    um.fp8_scales.flush_host_writes(um.fp8_scales.bytes);
    w.unembed_slabs.clear();
    w.unembed_slabs.push_back(std::move(um));
  }
  PortableConfig cfg;
  cfg.max_ctx = 128;
  cfg.kv_last_full = false;
  cfg.kv_format = PortableKvFormat::Fp8;
  cfg.num_threads = 2;
  auto eng = PortableEngine::create_for_test(std::move(w), cfg);

  const std::vector<std::int32_t> prompt = {1, 5, 9, 13, 17, 21, 25, 29};
  auto argmax = [&](const std::vector<float>& logits) -> std::int32_t {
    int best = 0;
    for (int i = 1; i < V; ++i) {
      if (logits[static_cast<std::size_t>(i)] > logits[static_cast<std::size_t>(best)]) best = i;
    }
    return best;
  };

  // 1. Compute full 12-token serial greedy trajectory so we can place a stop token mid-accepted-run.
  PortableState st_full = eng->make_state(cfg.max_ctx);
  std::vector<float> logits(V, 0.0f);
  eng->prefill(st_full, prompt, 0, logits.data());
  std::vector<std::int32_t> full_seq;
  full_seq.push_back(argmax(logits));
  for (int i = 1; i < 12; ++i) {
    eng->decode_step(st_full, full_seq.back(), st_full.length, logits.data());
    full_seq.push_back(argmax(logits));
  }
  // Pick a stop token whose first appearance in full_seq is at stop_idx in [2, 6], so round 1
  // (anchor=full_seq[0], M=8 block=full_seq[0..7]) hits the stop strictly mid-accepted-run
  // while scripted drafts after stop_idx also match the target's post-stop continuation.
  int stop_idx = -1;
  for (int i = 2; i <= 6; ++i) {
    if (std::find(full_seq.begin(), full_seq.begin() + i, full_seq[static_cast<std::size_t>(i)]) ==
        full_seq.begin() + i) {
      stop_idx = i;
      break;
    }
  }
  CHECK(stop_idx >= 2 && stop_idx <= 6);
  const std::int32_t stop_tok = full_seq[static_cast<std::size_t>(std::max(0, stop_idx))];
  const std::array<std::int32_t, 1> stop_ids = {stop_tok};

  // Serial M=1 reference with stop_ids = {stop_tok}.
  PortableState st_seq = eng->make_state(cfg.max_ctx);
  eng->invalidate_gpu_kv_cache();
  eng->prefill(st_seq, prompt, 0, logits.data());
  std::vector<std::int32_t> seq_tokens;
  {
    std::int32_t tok = argmax(logits);
    seq_tokens.push_back(tok);
    while (static_cast<int>(seq_tokens.size()) < 12 && tok != stop_tok) {
      eng->decode_step(st_seq, tok, st_seq.length, logits.data());
      tok = argmax(logits);
      seq_tokens.push_back(tok);
    }
  }
  CHECK(static_cast<int>(seq_tokens.size()) == stop_idx + 1 && seq_tokens.back() == stop_tok);
  CHECK(st_seq.length == static_cast<int>(prompt.size()) + stop_idx);

  // Scripted drafter that proposes the exact full_seq[1..7] block (including post-stop matching tokens).
  auto drafter = ingine::portable::PortableDFlash2Drafter::create_scripted_for_test(
      V, [&](std::int32_t /*anchor*/, int P) {
        std::array<std::int32_t, 7> out{};
        const int gen_off = std::max(0, P - static_cast<int>(prompt.size()));
        for (int i = 0; i < 7; ++i) {
          const std::size_t idx = static_cast<std::size_t>(gen_off + 1 + i);
          out[static_cast<std::size_t>(i)] = (idx < full_seq.size()) ? full_seq[idx] : 0;
        }
        return out;
      });

  // 2. Run production generate_speculative_greedy with stop_ids and verify tokens, accepted_drafts, and exact state.
  PortableState st_spec = eng->make_state(cfg.max_ctx);
  const auto sr = ingine::portable::generate_speculative_greedy(
      *eng, st_spec, *drafter, prompt, /*max_new_tokens=*/12, stop_ids);
  CHECK(sr.tokens == seq_tokens);
  CHECK(sr.accepted_drafts == stop_idx - 1);  // Only full_seq[1..stop_idx-1] committed before stop_tok
  CHECK(st_spec.length == st_seq.length);
  CHECK(st_spec.history_tokens == st_seq.history_tokens);
  CHECK(st_spec.has_logits && st_seq.has_logits);
  CHECK(f32_buffers_bit_exact_finite(st_spec.last_logits.data(), st_seq.last_logits.data(),
                                     st_seq.last_logits.size(), "stop_prefix_last_logits"));
  CHECK(st_spec.k_ring == st_seq.k_ring);
  CHECK(st_spec.v_ring == st_seq.v_ring);
  CHECK(st_spec.ring_pos == st_seq.ring_pos);
  CHECK(f32_buffers_bit_exact_finite(st_spec.conv_k.data(), st_seq.conv_k.data(), st_seq.conv_k.size(), "stop_conv_k"));
  CHECK(f32_buffers_bit_exact_finite(st_spec.conv_v.data(), st_seq.conv_v.data(), st_seq.conv_v.size(), "stop_conv_v"));
  CHECK(f32_buffers_bit_exact_finite(st_spec.conv_attn.data(), st_seq.conv_attn.data(), st_seq.conv_attn.size(), "stop_conv_attn"));
  CHECK(f32_buffers_bit_exact_finite(st_spec.conv_mlp.data(), st_seq.conv_mlp.data(), st_seq.conv_mlp.size(), "stop_conv_mlp"));

  // 3. Validate SpecPrefillCache: single-source state.last_logits + malformed rejections without state mutation.
  PortableState st_pre = eng->make_state(cfg.max_ctx);
  std::vector<float> pre_logits(V, 0.0f);
  std::vector<std::uint16_t> pre_taps;
  eng->invalidate_gpu_kv_cache();
  CHECK(eng->prefill_with_taps(st_pre, prompt, 0, pre_logits.data(), &pre_taps, /*track_thermal_heat=*/true));
  CHECK(st_pre.has_logits);
  CHECK(f32_buffers_bit_exact_finite(st_pre.last_logits.data(), pre_logits.data(),
                                     static_cast<std::size_t>(V), "prefill_state_last_logits"));

  ingine::portable::SpecPrefillCache valid_cache;
  valid_cache.state = &st_pre;
  valid_cache.taps_act = pre_taps;
  PortableState st_cached = eng->make_state(cfg.max_ctx);
  const auto sr_cached = ingine::portable::generate_speculative_greedy(
      *eng, st_cached, *drafter, prompt, /*max_new_tokens=*/12, stop_ids, &valid_cache);
  CHECK(sr_cached.tokens == seq_tokens);
  CHECK(sr_cached.accepted_drafts == stop_idx - 1);
  CHECK(st_cached.length == st_seq.length);
  CHECK(st_cached.history_tokens == st_seq.history_tokens);
  CHECK(f32_buffers_bit_exact_finite(st_cached.last_logits.data(), st_seq.last_logits.data(),
                                     st_seq.last_logits.size(), "cached_last_logits"));

  // Budget=1 cached vs uncached parity using state.last_logits as single source of truth.
  {
    PortableState st_u1 = eng->make_state(cfg.max_ctx);
    PortableState st_c1 = eng->make_state(cfg.max_ctx);
    const auto r_u1 = ingine::portable::generate_speculative_greedy(*eng, st_u1, *drafter, prompt, 1);
    const auto r_c1 = ingine::portable::generate_speculative_greedy(*eng, st_c1, *drafter, prompt, 1, {}, &valid_cache);
    CHECK(r_u1.tokens.size() == 1u && r_c1.tokens == r_u1.tokens);
    CHECK(r_c1.tokens[0] == argmax(st_pre.last_logits));
    CHECK(st_c1.length == st_u1.length && st_c1.history_tokens == st_u1.history_tokens);
  }

  // Null state
  {
    auto bad = valid_cache;
    bad.state = nullptr;
    CHECK(throws_ex([&]() {
      (void)ingine::portable::generate_speculative_greedy(*eng, st_cached, *drafter, prompt, 12, stop_ids, &bad);
    }));
  }
  // Mismatched prompt history
  {
    PortableState bad_st = st_pre;
    bad_st.history_tokens[2] ^= 1;
    auto bad = valid_cache;
    bad.state = &bad_st;
    CHECK(throws_ex([&]() {
      (void)ingine::portable::generate_speculative_greedy(*eng, st_cached, *drafter, prompt, 12, stop_ids, &bad);
    }));
  }
  // Mismatched state length
  {
    PortableState bad_st = st_pre;
    bad_st.length -= 1;
    auto bad = valid_cache;
    bad.state = &bad_st;
    CHECK(throws_ex([&]() {
      (void)ingine::portable::generate_speculative_greedy(*eng, st_cached, *drafter, prompt, 12, stop_ids, &bad);
    }));
  }
  // Missing has_logits on cached state (must throw before mutating caller state)
  {
    PortableState bad_st = st_pre;
    bad_st.has_logits = false;
    auto bad = valid_cache;
    bad.state = &bad_st;
    const int saved_len = st_cached.length;
    CHECK(throws_ex([&]() {
      (void)ingine::portable::generate_speculative_greedy(*eng, st_cached, *drafter, prompt, 1, {}, &bad);
    }));
    CHECK(st_cached.length == saved_len);
  }
  // Wrong last_logits size on cached state
  {
    PortableState bad_st = st_pre;
    bad_st.last_logits.pop_back();
    auto bad = valid_cache;
    bad.state = &bad_st;
    CHECK(throws_ex([&]() {
      (void)ingine::portable::generate_speculative_greedy(*eng, st_cached, *drafter, prompt, 1, {}, &bad);
    }));
  }
  // Truncated taps span
  {
    auto bad = valid_cache;
    bad.taps_act = std::span<const std::uint16_t>(pre_taps.data(), pre_taps.size() - 1u);
    CHECK(throws_ex([&]() {
      (void)ingine::portable::generate_speculative_greedy(*eng, st_cached, *drafter, prompt, 12, stop_ids, &bad);
    }));
  }

  // 4. kv_last_full=true parity between cached and uncached: budget=1 and budget=2 (M=1 verify) both succeed
  //    identically; budget=3 (actual M=2 verify) throws on both cached and uncached.
  {
    XorRng rng_lf(10349999);
    PortableWeights w_lf = make_synthetic_weights(rng_lf, V, NE);
    PortableConfig cfg_lf = cfg;
    cfg_lf.kv_last_full = true;
    auto eng_lf = PortableEngine::create_for_test(std::move(w_lf), cfg_lf);

    PortableState st_pre_lf = eng_lf->make_state(cfg_lf.max_ctx);
    std::vector<float> pre_logits_lf(V, 0.0f);
    std::vector<std::uint16_t> pre_taps_lf;
    CHECK(eng_lf->prefill_with_taps(st_pre_lf, prompt, 0, pre_logits_lf.data(), &pre_taps_lf,
                                    /*track_thermal_heat=*/true));
    ingine::portable::SpecPrefillCache cache_lf;
    cache_lf.state = &st_pre_lf;
    cache_lf.taps_act = pre_taps_lf;

    // budget=1: no verify
    PortableState st_lf_u1 = eng_lf->make_state(cfg_lf.max_ctx);
    PortableState st_lf_c1 = eng_lf->make_state(cfg_lf.max_ctx);
    const auto r_lf_u1 = ingine::portable::generate_speculative_greedy(*eng_lf, st_lf_u1, *drafter, prompt, 1);
    const auto r_lf_c1 =
        ingine::portable::generate_speculative_greedy(*eng_lf, st_lf_c1, *drafter, prompt, 1, {}, &cache_lf);
    CHECK(r_lf_u1.tokens.size() == 1u && r_lf_c1.tokens == r_lf_u1.tokens);
    CHECK(st_lf_c1.length == st_lf_u1.length && st_lf_c1.history_tokens == st_lf_u1.history_tokens);

    // budget=2: single M=1 verify allowed under kv_last_full=true
    PortableState st_lf_u2 = eng_lf->make_state(cfg_lf.max_ctx);
    PortableState st_lf_c2 = eng_lf->make_state(cfg_lf.max_ctx);
    const auto r_lf_u2 = ingine::portable::generate_speculative_greedy(*eng_lf, st_lf_u2, *drafter, prompt, 2);
    const auto r_lf_c2 =
        ingine::portable::generate_speculative_greedy(*eng_lf, st_lf_c2, *drafter, prompt, 2, {}, &cache_lf);
    CHECK(r_lf_u2.tokens.size() == 2u && r_lf_c2.tokens == r_lf_u2.tokens);
    CHECK(st_lf_c2.length == static_cast<int>(prompt.size()) + 1 && st_lf_u2.length == st_lf_c2.length);
    CHECK(st_lf_c2.history_tokens == st_lf_u2.history_tokens);
    CHECK(f32_buffers_bit_exact_finite(st_lf_c2.last_logits.data(), st_lf_u2.last_logits.data(),
                                       st_lf_u2.last_logits.size(), "kv_last_full_b2_last_logits"));

    // budget=3: actual M=2 verify throws under kv_last_full=true on both uncached and cached
    PortableState st_lf_u3 = eng_lf->make_state(cfg_lf.max_ctx);
    PortableState st_lf_c3 = eng_lf->make_state(cfg_lf.max_ctx);
    CHECK(throws_ex([&]() {
      (void)ingine::portable::generate_speculative_greedy(*eng_lf, st_lf_u3, *drafter, prompt, 3);
    }));
    CHECK(throws_ex([&]() {
      (void)ingine::portable::generate_speculative_greedy(*eng_lf, st_lf_c3, *drafter, prompt, 3, {}, &cache_lf);
    }));
  }
  std::printf("speculative_stop_prefix_and_prefill_cache: PASSED\n");
}

}  // namespace

int main(int argc, char** argv) {
  const ingine::hal::DeviceCaps caps = ingine::hal::query_device_caps(0);
  std::printf("portable_model_parity backend=%s device=%s\n",
              ingine::hal::backend_name(caps.backend), caps.name.c_str());

  if (argc > 1 && std::string(argv[1]) == "--wraparound-only") {
    test_verify_rollback_wraparound_parity();
    test_speculative_stop_prefix_and_prefill_cache();
    return g_failures == 0 ? 0 : 1;
  }

  test_fp8_roundtrip();
  test_q4_kv_oracle();
  test_mix_and_gates_and_router_oracle();
  test_attn_step_oracle();
  test_split_kv_attn_m1_parity();
  test_synthetic_48visit_engine_and_ckpt();
  test_portable_sampling();
  test_swa_ring_boundary_parity();
  test_checkpoint_producer_and_weight_mismatch();
  test_prefill_cancel_and_no_unfinished_save();
  test_moe_w13_w2_no_aliasing_and_q4_multislab();
  test_sha256_streaming_and_stage_timings();
  test_verify_rollback_wraparound_parity();
  test_speculative_stop_prefix_and_prefill_cache();

  if (g_failures != 0) {
    std::fprintf(stderr, "portable_model_parity FAILED (%d checks)\n", g_failures);
    return 1;
  }
  std::printf("portable_model_parity PASSED\n");
  return 0;
}
