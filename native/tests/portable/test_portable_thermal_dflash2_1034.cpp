// #1034 Hook B (thermal_dflash2_compact_512) Portable/Vulkan Unit, 128/128 Bit-Exact Parity, and
// Live Mobile A/B Benchmark Gate.
//
// Modes:
//   1. Default (no --model): self-contained unit tests for thermal_select_pages, q4_row_gemm_m8
//      bit-exactness vs M=1 q4_row_gemv_vec4, and synthetic M=8 verify + rollback exactness.
//   2. Live model gate (--model <dir> --dflash2 <dir>): runs matched greedy M=1 baseline vs
//      #1034 Hook B (thermal_dflash2_compact_512) and optional stock DFlash2 (2048 window),
//      asserting strict 128/128 bit-exact greedy token parity and logging wall-clock tok/s,
//      tau, stage breakdown, and /proc/self/smaps_rollup memory footprint.
#include "core/act.h"
#include "core/arena.h"
#include "core/ops.h"
#include "portable/portable_dflash2.h"
#include "portable/portable_model.h"
#include "portable/portable_ops.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ingine;
using namespace ingine::portable;

namespace {

std::int32_t greedy_argmax(const float* logits, int V) noexcept {
  int best = 0;
  float bv = logits[0];
  for (int i = 1; i < V; ++i) {
    if (logits[i] > bv) {
      bv = logits[i];
      best = i;
    }
  }
  return best;
}

std::vector<std::int32_t> oracle_select_pages(const std::vector<float>& heat, int P, int ctx, int budget_pages,
                                              int sink_pages, int recent_pages, int window_limit,
                                              bool include_block_pages) {
  constexpr int kPage = 16;
  constexpr int kBlk = 8;
  const int eff_P = include_block_pages ? (P + kBlk) : P;
  int p_begin = 0;
  if (ctx > 0 && eff_P > ctx) p_begin = std::max(p_begin, (eff_P - ctx + kPage - 1) / kPage);
  if (window_limit > 0 && P > window_limit) p_begin = std::max(p_begin, (P - window_limit + kPage - 1) / kPage);
  const int p_end = (eff_P > 0) ? ((eff_P + kPage - 1) / kPage) : 0;
  p_begin = std::min(p_begin, p_end);
  const int total = std::max(0, p_end - p_begin);

  std::vector<std::int32_t> out(static_cast<std::size_t>(budget_pages), -1);
  if (total <= budget_pages) {
    for (int i = 0; i < total; ++i) out[static_cast<std::size_t>(i)] = p_begin + i;
    return out;
  }
  std::vector<std::int32_t> picked;
  const int n_sink = (p_begin == 0) ? std::min(std::max(0, sink_pages), std::max(0, budget_pages - 1)) : 0;
  const int s_end = std::min(p_end, p_begin + n_sink);
  for (int p = p_begin; p < s_end; ++p) picked.push_back(p);
  const int n_recent = std::min(std::max(0, recent_pages), std::max(1, budget_pages - n_sink));
  const int r_begin = std::max(s_end, p_end - n_recent);
  for (int p = r_begin; p < p_end; ++p) picked.push_back(p);

  const int k_mid = std::max(0, budget_pages - static_cast<int>(picked.size()));
  std::vector<std::pair<float, int>> mid;
  for (int p = s_end; p < r_begin; ++p) {
    const float h = (p >= 0 && p < static_cast<int>(heat.size())) ? heat[static_cast<std::size_t>(p)] : 0.0f;
    mid.emplace_back(h, p);
  }
  std::sort(mid.begin(), mid.end(), [](const auto& a, const auto& b) {
    if (a.first != b.first) return a.first > b.first;
    return a.second > b.second;
  });
  for (int i = 0; i < k_mid && i < static_cast<int>(mid.size()); ++i) picked.push_back(mid[static_cast<std::size_t>(i)].second);
  std::sort(picked.begin(), picked.end());
  for (int i = 0; i < static_cast<int>(picked.size()) && i < budget_pages; ++i) out[static_cast<std::size_t>(i)] = picked[static_cast<std::size_t>(i)];
  return out;
}

void test_thermal_page_selection() {
  struct Case {
    const char* name;
    int P, ctx, budget, sinks, recents, win;
    bool ties;
  };
  const Case cases[] = {
      {"short_P_le_budget", 192, 65536, 16, 2, 4, 65528, false},
      {"exact_boundary_4k", 4096, 65536, 32, 2, 8, 65528, false},
      {"mid_16k_sparse_needles", 16387, 65536, 64, 2, 8, 65528, false},
      {"long_64k_ties", 65000, 65536, 128, 2, 8, 65528, true},
      {"window_2048_subbudget", 32768, 65536, 32, 2, 8, 2048, false},
      {"wraparound_ctx", 70000, 65536, 64, 2, 8, 65528, false},
  };
  const int max_pages = 8192;
  for (const Case& tc : cases) {
    std::mt19937 rng(1034u + static_cast<unsigned>(tc.P));
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> heat(static_cast<std::size_t>(max_pages), 0.0f);
    for (int i = 0; i < max_pages; ++i) {
      heat[static_cast<std::size_t>(i)] = tc.ties ? static_cast<float>(rng() % 5) : (dist(rng) * 0.05f);
    }
    if (tc.P > 512) {
      heat[35] = 42.5f;
      heat[111] = 19.25f;
      heat[std::min(max_pages - 1, (tc.P / 16) / 2)] = 88.0f;
    }
    const auto got = PortableDFlash2Drafter::select_thermal_pages(
        heat, tc.P, tc.ctx, tc.budget, tc.sinks, tc.recents, tc.win, false);
    const auto ref = oracle_select_pages(heat, tc.P, tc.ctx, tc.budget, tc.sinks, tc.recents, tc.win, false);
    if (got != ref) {
      throw std::runtime_error(std::string("thermal_select_pages mismatch on ") + tc.name);
    }
    std::printf("PASS unit thermal_select_pages [%s] (%d pages)\n", tc.name, tc.budget);
  }
}

// Compare two float buffers for IEEE-754 bit-exactness while explicitly rejecting NaNs/Infs.
void require_bit_exact_f32(const float* got, const float* ref, int n, const std::string& label) {
  for (int i = 0; i < n; ++i) {
    const float g = got[i];
    const float r = ref[i];
    std::uint32_t ug = 0, ur = 0;
    std::memcpy(&ug, &g, sizeof(ug));
    std::memcpy(&ur, &r, sizeof(ur));
    if (!std::isfinite(g) || !std::isfinite(r)) {
      throw std::runtime_error(label + ": non-finite value at idx=" + std::to_string(i) +
                               " (got_bits=" + std::to_string(ug) + ", ref_bits=" + std::to_string(ur) + ")");
    }
    if (ug != ur) {
      throw std::runtime_error(label + ": bit mismatch at idx=" + std::to_string(i) +
                               " got=" + std::to_string(g) + " (bits=" + std::to_string(ug) +
                               ") ref=" + std::to_string(r) + " (bits=" + std::to_string(ur) + ")");
    }
  }
}

void test_q4_gemm_m8_bit_exact() {
  hal::Stream stream;
  const int rows = 576;
  const int cols = 2304;
  const int cols32 = cols / 32;
  std::mt19937 rng(20261034u);
  std::uniform_real_distribution<float> dist(-1.2f, 1.2f);

  const std::size_t nib_b = static_cast<std::size_t>(rows) * (cols / 2);
  const std::size_t sc_b = static_cast<std::size_t>(rows) * cols32 * sizeof(std::uint16_t);
  DeviceBuffer d_nib(nib_b);
  DeviceBuffer d_sc(sc_b);
  auto* nib = static_cast<std::uint8_t*>(d_nib.p);
  auto* sc = static_cast<std::uint16_t*>(d_sc.p);
  for (std::size_t i = 0; i < nib_b; ++i) nib[i] = static_cast<std::uint8_t>(rng() & 0xffu);
  for (std::size_t i = 0; i < static_cast<std::size_t>(rows) * cols32; ++i) {
    sc[i] = act::host_float_to_fp16_bits(std::fabs(dist(rng)) * 0.25f);
  }
  d_nib.flush_host_writes(nib_b);
  d_sc.flush_host_writes(sc_b);

  for (int M : {2, 7, 8, 11}) {
    const std::size_t x_b = static_cast<std::size_t>(M) * cols * sizeof(std::uint16_t);
    const std::size_t y_b = static_cast<std::size_t>(M) * rows * sizeof(float);
    DeviceBuffer d_x(x_b);
    DeviceBuffer d_y_batch(y_b);
    DeviceBuffer d_y_m1(static_cast<std::size_t>(rows) * sizeof(float));
    auto* xp = static_cast<std::uint16_t*>(d_x.p);
    for (int i = 0; i < M * cols; ++i) xp[i] = detail::float_to_act(dist(rng));
    d_x.flush_host_writes(x_b);

    ops::Q4RowGemvDesc bd;
    bd.M = M;
    bd.rows = rows;
    bd.cols = cols;
    bd.x_stride = cols;
    bd.k_stride = cols;
    bd.y_stride = rows;
    bd.input_dtype = kActDType;
    bd.output_dtype = DType::FP32;
    bd.fp32_output_rounding = kActIsFP16 ? ops::ActRounding::Fp16RnSat : ops::ActRounding::Bf16Rn;
    ops::Q4RowGemvArgs ba{d_x.p, d_nib.p, static_cast<const std::uint16_t*>(d_sc.p), d_y_batch.p};
    ops::run_q4_row_gemv(bd, ba, stream.handle());
    stream.synchronize();
    d_y_batch.invalidate_host_reads(y_b);

    for (int m = 0; m < M; ++m) {
      ops::Q4RowGemvDesc md = bd;
      md.M = 1;
      ops::Q4RowGemvArgs ma{
          static_cast<const std::uint16_t*>(d_x.p) + static_cast<std::size_t>(m) * cols,
          d_nib.p, static_cast<const std::uint16_t*>(d_sc.p), d_y_m1.p};
      ops::run_q4_row_gemv(md, ma, stream.handle());
      stream.synchronize();
      d_y_m1.invalidate_host_reads(static_cast<std::size_t>(rows) * sizeof(float));

      const auto* yb = static_cast<const float*>(d_y_batch.p) + static_cast<std::size_t>(m) * rows;
      const auto* y1 = static_cast<const float*>(d_y_m1.p);
      require_bit_exact_f32(yb, y1, rows, "q4_row_gemm_m8 M=" + std::to_string(M) + " m=" + std::to_string(m));
    }
    std::printf("PASS unit q4_row_gemm_m8 [M=%d] bit-exact (finite + IEEE-754 bits equal)\n", M);
  }

  // Quick micro-benchmark of wproj shape [8088, 2304] M=1 vs M=8 (20 iters each)
  {
    const int br = 8088, bc = 2304, bc32 = bc / 32;
    DeviceBuffer bn(static_cast<std::size_t>(br) * (bc / 2));
    DeviceBuffer bs(static_cast<std::size_t>(br) * bc32 * 2);
    DeviceBuffer bx(static_cast<std::size_t>(8) * bc * 2);
    DeviceBuffer by(static_cast<std::size_t>(8) * br * 4);
    std::memset(bn.p, 0x55, bn.bytes);
    std::memset(bs.p, 0x3c, bs.bytes);
    std::memset(bx.p, 0x3f, bx.bytes);
    bn.flush_host_writes(bn.bytes);
    bs.flush_host_writes(bs.bytes);
    bx.flush_host_writes(bx.bytes);
    for (int bm : {1, 8}) {
      ops::Q4RowGemvDesc d;
      d.M = bm;
      d.rows = br;
      d.cols = bc;
      d.x_stride = bc;
      d.k_stride = bc;
      d.y_stride = br;
      d.input_dtype = kActDType;
      d.output_dtype = DType::FP32;
      d.fp32_output_rounding = kActIsFP16 ? ops::ActRounding::Fp16RnSat : ops::ActRounding::Bf16Rn;
      ops::Q4RowGemvArgs a{bx.p, bn.p, static_cast<const std::uint16_t*>(bs.p), by.p};
      for (int w = 0; w < 3; ++w) ops::run_q4_row_gemv(d, a, stream.handle());
      stream.synchronize();
      const auto t0 = std::chrono::steady_clock::now();
      for (int it = 0; it < 20; ++it) ops::run_q4_row_gemv(d, a, stream.handle());
      stream.synchronize();
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 20.0;
      const double gb_s = (static_cast<double>(bn.bytes + bs.bytes) / 1e9) / (ms / 1e3);
      std::printf("BENCH q4_wproj[8088x2304] M=%d: %.3f ms/call (48 visits=%.1f ms, eff_w_bw=%.1f GB/s)\n",
                  bm, ms, ms * 48.0, gb_s);
    }
  }

  // Bit-exactness + micro-benchmark EXL3 MoE up+down (H=2304, I=1024, bits=2&3, top_k=8) for M=1..8 (U=28 unique)
  for (int bits : {2, 3}) {
    const int H = 2304, I = 1024, top_k = 8, U = 28;
    const std::size_t w13_cs = static_cast<std::size_t>((2 * I) / 16) * (H / 16) * (32 * bits);
    const std::size_t w13_ri = static_cast<std::size_t>(H) * 2;
    const std::size_t w13_ro = static_cast<std::size_t>(2 * I) * 2;
    const std::size_t w2_cs = static_cast<std::size_t>(H / 16) * (I / 16) * (32 * bits);
    const std::size_t w2_ri = static_cast<std::size_t>(I) * 2;
    const std::size_t w2_ro = static_cast<std::size_t>(H) * 2;
    const std::size_t p2_off = (w13_cs + w13_ri + w13_ro + 63) & ~std::size_t(63);
    const std::size_t comb_b = p2_off + w2_cs + w2_ri + w2_ro + 64;
    std::vector<DeviceBuffer> slabs;
    slabs.reserve(U);
    for (int u = 0; u < U; ++u) {
      slabs.emplace_back(comb_b);
      auto* bp = static_cast<std::uint8_t*>(slabs.back().p);
      for (std::size_t i = 0; i < w13_cs; ++i) bp[i] = static_cast<std::uint8_t>((u * 31u + i * 17u) & 0xffu);
      auto* ri1 = reinterpret_cast<std::uint16_t*>(bp + w13_cs);
      for (int i = 0; i < H; ++i) ri1[i] = act::host_float_to_fp16_bits(((i + u) & 1) ? 0.5f : -0.5f);
      auto* ro1 = reinterpret_cast<std::uint16_t*>(bp + w13_cs + w13_ri);
      for (int i = 0; i < 2 * I; ++i) ro1[i] = act::host_float_to_fp16_bits(0.125f * (1.0f + float((i + u) % 3)));
      for (std::size_t i = 0; i < w2_cs; ++i) bp[p2_off + i] = static_cast<std::uint8_t>((u * 19u + i * 29u) & 0xffu);
      auto* ri2 = reinterpret_cast<std::uint16_t*>(bp + p2_off + w2_cs);
      for (int i = 0; i < I; ++i) ri2[i] = act::host_float_to_fp16_bits(((i + u) & 1) ? 0.5f : -0.5f);
      auto* ro2 = reinterpret_cast<std::uint16_t*>(bp + p2_off + w2_cs + w2_ri);
      for (int i = 0; i < H; ++i) ro2[i] = act::host_float_to_fp16_bits(0.125f * (1.0f + float((i + u) % 5)));
      slabs.back().flush_host_writes(comb_b);
    }
    DeviceBuffer bx(static_cast<std::size_t>(8) * H * 2);
    DeviceBuffer bact(static_cast<std::size_t>(64) * I * 2);
    DeviceBuffer bact_m1(static_cast<std::size_t>(8) * I * 2);
    DeviceBuffer bwts(static_cast<std::size_t>(64) * 4);
    DeviceBuffer bout(static_cast<std::size_t>(8) * H * 4);
    DeviceBuffer bout_m1(static_cast<std::size_t>(H) * 4);
    DeviceBuffer bcw(static_cast<std::size_t>(H) * 16);
    DeviceBuffer bcs(static_cast<std::size_t>(3) * H * 4);
    auto* x16 = static_cast<std::uint16_t*>(bx.p);
    for (int i = 0; i < 8 * H; ++i) x16[i] = detail::float_to_act(dist(rng) * 0.5f);
    auto* wf = static_cast<float*>(bwts.p);
    for (int i = 0; i < 64; ++i) wf[i] = 0.125f + 0.01f * float(i % 7);
    std::memset(bcw.p, 0, bcw.bytes);
    std::memset(bcs.p, 0, bcs.bytes);
    bx.flush_host_writes(bx.bytes);
    bwts.flush_host_writes(bwts.bytes);
    bcw.flush_host_writes(bcw.bytes);
    bcs.flush_host_writes(bcs.bytes);

    // Build skewed realistic routing for M=8: cnt=1,2,3,4,5,6 all exercised across U=28 experts!
    const int ns8 = 8 * top_k;
    std::vector<ops::Exl3ExpertSlice> s13_8(ns8), s2_8(ns8);
    for (int m = 0; m < 8; ++m) {
      for (int k = 0; k < top_k; ++k) {
        const int s = m * top_k + k;
        // Expert 0 hit by all 8 tokens (splits 4+4), expert 1 by 3, expert 2 by 2, rest spread across 3..27
        int u = 0;
        if (k == 0) u = 0;
        else if (k == 1) u = (m < 3) ? 1 : (3 + m);
        else if (k == 2) u = (m < 2) ? 2 : (11 + m);
        else u = (m * 3 + k * 5) % U;
        auto* p = static_cast<std::uint8_t*>(slabs[u].p);
        s13_8[s] = {p, p + w13_cs, p + w13_cs + w13_ri};
        auto* p2 = p + p2_off;
        s2_8[s] = {p2, p2 + w2_cs, p2 + w2_cs + w2_ri};
      }
    }
    ops::Exl3MoeUpDesc ud8{bits, 8, H, I, U, top_k, kActDType, 30.0f, 30.0f};
    ops::Exl3MoeDownDesc dd8{bits, 8, H, I, U, top_k, kActDType, false};
    ops::run_exl3_moe_up_direct(ud8, bx.p, s13_8, bact.p, stream.handle());
    ops::run_exl3_moe_down_direct(dd8, bact.p, static_cast<const float*>(bwts.p), s2_8,
                                  nullptr, nullptr, static_cast<float*>(bout.p), nullptr, stream.handle());
    stream.synchronize();
    bout.invalidate_host_reads(bout.bytes);

    for (int m = 0; m < 8; ++m) {
      std::vector<ops::Exl3ExpertSlice> s13_1(s13_8.begin() + m * top_k, s13_8.begin() + (m + 1) * top_k);
      std::vector<ops::Exl3ExpertSlice> s2_1(s2_8.begin() + m * top_k, s2_8.begin() + (m + 1) * top_k);
      ops::Exl3MoeUpDesc ud1{bits, 1, H, I, U, top_k, kActDType, 30.0f, 30.0f};
      ops::Exl3MoeDownDesc dd1{bits, 1, H, I, U, top_k, kActDType, false};
      ops::run_exl3_moe_up_direct(ud1, static_cast<const std::uint16_t*>(bx.p) + static_cast<std::size_t>(m) * H,
                                  s13_1, bact_m1.p, stream.handle());
      ops::run_exl3_moe_down_direct(dd1, bact_m1.p, static_cast<const float*>(bwts.p) + m * top_k, s2_1,
                                    nullptr, nullptr, static_cast<float*>(bout_m1.p), nullptr, stream.handle());
      stream.synchronize();
      bout_m1.invalidate_host_reads(bout_m1.bytes);
      const auto* yb = static_cast<const float*>(bout.p) + static_cast<std::size_t>(m) * H;
      const auto* y1 = static_cast<const float*>(bout_m1.p);
      require_bit_exact_f32(yb, y1, H, "exl3_moe_u4 bits=" + std::to_string(bits) + " m=" + std::to_string(m));
    }
    std::printf("PASS unit exl3_moe_u4 [bits=%d, M=8, U=%d] bit-exact (finite + IEEE-754 bits equal)\n", bits, U);

    if (bits == 2) {
      for (int bm : {1, 8}) {
        const int ns = bm * top_k;
        std::vector<ops::Exl3ExpertSlice> s13(s13_8.begin(), s13_8.begin() + ns);
        std::vector<ops::Exl3ExpertSlice> s2(s2_8.begin(), s2_8.begin() + ns);
        ops::Exl3MoeUpDesc ud{bits, bm, H, I, U, top_k, kActDType, 30.0f, 30.0f};
        ops::Exl3MoeDownDesc dd{bits, bm, H, I, U, top_k, kActDType, true};
        for (int w = 0; w < 2; ++w) {
          ops::run_exl3_moe_up_direct(ud, bx.p, s13, bact.p, stream.handle());
          ops::run_exl3_moe_down_direct(dd, bact.p, static_cast<const float*>(bwts.p), s2,
                                        static_cast<const float*>(bcw.p), static_cast<float*>(bcs.p),
                                        static_cast<float*>(bout.p), nullptr, stream.handle());
        }
        stream.synchronize();
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 10; ++it) ops::run_exl3_moe_up_direct(ud, bx.p, s13, bact.p, stream.handle());
        stream.synchronize();
        const double up_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 10.0;
        const auto t1 = std::chrono::steady_clock::now();
        for (int it = 0; it < 10; ++it) {
          ops::run_exl3_moe_down_direct(dd, bact.p, static_cast<const float*>(bwts.p), s2,
                                        static_cast<const float*>(bcw.p), static_cast<float*>(bcs.p),
                                        static_cast<float*>(bout.p), nullptr, stream.handle());
        }
        stream.synchronize();
        const double dn_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count() / 10.0;
        std::printf("BENCH exl3_moe_u4[2b,U=%d] M=%d (%d slots): up=%.3f dn=%.3f tot=%.3f ms/visit (48 visits=%.1f ms)\n",
                    U, bm, ns, up_ms, dn_ms, up_ms + dn_ms, (up_ms + dn_ms) * 48.0);
      }
    }
  }
}

nlohmann::json read_smaps_rollup() {
  nlohmann::json j = nlohmann::json::object();
  std::ifstream in("/proc/self/smaps_rollup");
  if (!in) return j;
  std::string line;
  while (std::getline(in, line)) {
    const auto colon = line.find(':');
    if (colon == std::string::npos) continue;
    const std::string key = line.substr(0, colon);
    if (key == "Rss" || key == "Pss" || key == "Anonymous" || key == "AnonHugePages" ||
        key == "Shared_Clean" || key == "Shared_Dirty" || key == "Swap") {
      std::istringstream iss(line.substr(colon + 1));
      long long kb = 0;
      if (iss >> kb) j[key + "_kb"] = kb;
    }
  }
  return j;
}

std::string build_needle_prompt(int approx_tokens) {
  if (approx_tokens <= 0) {
    return "Write a concise C++17 function implementing an iterative binary search over a sorted std::vector<int>, "
           "including edge-case handling and a brief complexity note.";
  }
  std::ostringstream ss;
  ss << "You are auditing a distributed telemetry specification. Read all sections carefully.\n\n";
  // Filler blocks (~42 tokens each): place 10 blocks (~420 tokens) BEFORE the needle so the needle
  // sits outside both sink_pages (0..31) and stock DFlash2's 2048-token local window!
  const int n_blocks = std::max(0, (approx_tokens - 160) / 42);
  const int n_before = std::min(10, n_blocks / 4);
  for (int i = 0; i < n_before; ++i) {
    ss << "[LOG-BLOCK-" << (1000 + i) << "] Worker node-" << (i % 17)
       << " processed batch " << (i * 13 + 7)
       << " with median latency " << (12 + (i % 19))
       << " ms, queue depth " << (i % 9)
       << ", buffer occupancy " << (30 + (i % 55))
       << " percent, status OK.\n";
  }
  ss << "\n[SECTION-0001 CRITICAL PINNED SPEC]\n"
     << "The primary checksum salt is ATLAS-THERMAL-1034-Q7M9.\n"
     << "The fallback retry backoff schedule in milliseconds is [125, 250, 500, 1000, 2000].\n"
     << "The shard quorum formula is floor(N/2) + 1 with mandatory fencing epoch monotonic_id.\n\n";
  for (int i = n_before; i < n_blocks; ++i) {
    ss << "[LOG-BLOCK-" << (1000 + i) << "] Worker node-" << (i % 17)
       << " processed batch " << (i * 13 + 7)
       << " with median latency " << (12 + (i % 19))
       << " ms, queue depth " << (i % 9)
       << ", buffer occupancy " << (30 + (i % 55))
       << " percent, status OK.\n";
  }
  ss << "\nQuestion: Quote the exact primary checksum salt, the exact fallback retry backoff schedule in ms, "
     << "and the exact shard quorum formula from SECTION-0001, then write a short C++ helper function that "
     << "computes the shard quorum and returns the backoff delay for attempt index k.";
  return ss.str();
}

struct ArmReport {
  std::string name;
  std::vector<std::int32_t> tokens;
  int prompt_tokens = 0;
  int generated_tokens = 0;
  int exact_matches = 0;
  int first_diff_idx = -1;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  double decode_tok_s = 0.0;
  double tau = 1.0;
  int rounds = 0;
  int accepted_drafts = 0;
  double draft_ms = 0.0;
  double commit_ms = 0.0;
  double verify_ms = 0.0;
  double rollback_ms = 0.0;
  PortableStageTimings stages;
  std::uint64_t expert_hits = 0;
  std::uint64_t expert_misses = 0;
  std::uint64_t expert_disk_bytes = 0;
  nlohmann::json smaps;
};

ArmReport run_baseline_arm(PortableEngine& engine, PortableState& st,
                           std::span<const std::int32_t> prompt_tokens, int max_new_tokens,
                           std::span<const std::int32_t> stop_ids,
                           const SpecPrefillCache* prefill_cache = nullptr) {
  auto elapsed_ms = [](std::chrono::steady_clock::time_point t0) -> double {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };
  auto is_stop = [&](std::int32_t tok) {
    return std::find(stop_ids.begin(), stop_ids.end(), tok) != stop_ids.end();
  };
  ArmReport r;
  r.name = "baseline";
  r.prompt_tokens = static_cast<int>(prompt_tokens.size());
  const int V = engine.weights().unpadded_vocab_size;
  std::vector<float> logits(static_cast<std::size_t>(V));

  if (prefill_cache && prefill_cache->state && prefill_cache->state->has_logits &&
      prefill_cache->state->last_logits.size() == static_cast<std::size_t>(V)) {
    st = *prefill_cache->state;
    engine.invalidate_gpu_kv_cache();
    std::memcpy(logits.data(), prefill_cache->state->last_logits.data(), static_cast<std::size_t>(V) * sizeof(float));
    r.prefill_ms = prefill_cache->prefill_ms;
  } else {
    st.reset();
    engine.invalidate_gpu_kv_cache();
    const auto t_pre0 = std::chrono::steady_clock::now();
    engine.prefill(st, prompt_tokens, 0, logits.data());
    r.prefill_ms = elapsed_ms(t_pre0);
  }

  std::int32_t tok = greedy_argmax(logits.data(), V);
  r.tokens.push_back(tok);
  const auto ec0 = engine.expert_cache_stats();
  if (static_cast<int>(r.tokens.size()) < max_new_tokens && !is_stop(tok)) {
    const auto t_dec0 = std::chrono::steady_clock::now();
    while (static_cast<int>(r.tokens.size()) < max_new_tokens) {
      engine.decode_step(st, tok, st.length, logits.data(), &r.stages);
      tok = greedy_argmax(logits.data(), V);
      r.tokens.push_back(tok);
      ++r.rounds;
      if (is_stop(tok)) break;
    }
    r.decode_ms = elapsed_ms(t_dec0);
  }
  const auto ec1 = engine.expert_cache_stats();
  r.expert_hits = ec1.hits - ec0.hits;
  r.expert_misses = ec1.misses - ec0.misses;
  r.expert_disk_bytes = ec1.disk_read_bytes - ec0.disk_read_bytes;
  r.generated_tokens = static_cast<int>(r.tokens.size());
  const int decode_toks = std::max(0, r.generated_tokens - 1);
  r.decode_tok_s = (r.decode_ms > 0.0) ? (1000.0 * static_cast<double>(decode_toks) / r.decode_ms) : 0.0;
  r.tau = 1.0;
  r.smaps = read_smaps_rollup();
  return r;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string model_dir;
    std::string dflash2_dir;
    std::string arms_csv = "baseline,compact512";
    std::string drafter_quant = "q4";
    std::string json_out;
    int max_new = 128;
    int max_ctx = 4096;
    int prompt_tokens_target = 0;
    int dense_q4 = 1;
    int expert_cache_mb = 512;
    int num_threads = 0;
    int shortlist_rows = 16384;
    int strict_parity = 1;

    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      auto need = [&](const char* flag) -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument(std::string("missing value for ") + flag);
        return argv[++i];
      };
      if (a == "--model") model_dir = need("--model");
      else if (a == "--dflash2") dflash2_dir = need("--dflash2");
      else if (a == "--arms") arms_csv = need("--arms");
      else if (a == "--drafter-quant") drafter_quant = need("--drafter-quant");
      else if (a == "--json-out") json_out = need("--json-out");
      else if (a == "--max-new") max_new = std::stoi(need("--max-new"));
      else if (a == "--ctx") max_ctx = std::stoi(need("--ctx"));
      else if (a == "--prompt-tokens") prompt_tokens_target = std::stoi(need("--prompt-tokens"));
      else if (a == "--dense-q4") dense_q4 = std::stoi(need("--dense-q4"));
      else if (a == "--expert-cache-mb") expert_cache_mb = std::stoi(need("--expert-cache-mb"));
      else if (a == "--threads") num_threads = std::stoi(need("--threads"));
      else if (a == "--shortlist-rows") shortlist_rows = std::stoi(need("--shortlist-rows"));
      else if (a == "--strict-parity") strict_parity = std::stoi(need("--strict-parity"));
      else if (a == "--unit-only") {
        model_dir.clear();
        dflash2_dir.clear();
      } else {
        throw std::invalid_argument("unknown argument: " + a);
      }
    }

    // Always run unit tests first!
    test_thermal_page_selection();
    test_q4_gemm_m8_bit_exact();

    if (model_dir.empty()) {
      std::printf("portable_thermal_dflash2_1034: ALL UNIT TESTS PASSED\n");
      return 0;
    }
    if (dflash2_dir.empty()) {
      throw std::invalid_argument("--dflash2 <dir> is required when --model is specified");
    }

    PortableConfig pcfg;
    pcfg.max_ctx = max_ctx;
    pcfg.kv_last_full = false;  // Required for strict bit-exact M>1 speculative verify parity across loop passes
    pcfg.kv_format = PortableKvFormat::Fp8;
    pcfg.prefill_chunk = 8;
    pcfg.expert_cache_mb = static_cast<std::size_t>(expert_cache_mb);
    pcfg.num_threads = num_threads;
    pcfg.dense_q4 = (dense_q4 != 0);

    std::printf("Loading target model from %s (dense_q4=%d, ctx=%d, expert_cache=%d MB)...\n",
                model_dir.c_str(), dense_q4, max_ctx, expert_cache_mb);
    std::fflush(stdout);
    const auto t_l0 = std::chrono::steady_clock::now();
    auto engine = PortableEngine::load(model_dir, pcfg);
    const double target_load_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_l0).count();
    std::printf("Target loaded in %.2f s: backend=%s device=%s\n",
                target_load_s, engine->backend_name().c_str(), engine->device_name().c_str());

    // Render prompt via model's ChatFormat (no-thinking greedy prompt so all 128 tokens are direct answer)
    const std::string prompt_text = build_needle_prompt(prompt_tokens_target);
    nlohmann::ordered_json msgs = nlohmann::ordered_json::array();
    msgs.push_back({{"role", "user"}, {"content", prompt_text}});
    text::ChatOptions copts;
    copts.enable_thinking = false;
    copts.reasoning_effort = "none";
    const text::RenderedPrompt rendered = engine->chat_format().render(msgs, nlohmann::ordered_json(nullptr), copts);
    const std::vector<std::int32_t>& prompt_ids = rendered.ids;
    std::printf("Rendered prompt: %zu tokens (max_new=%d, max_ctx=%d)\n",
                prompt_ids.size(), max_new, max_ctx);
    if (static_cast<int>(prompt_ids.size()) + max_new + 16 > max_ctx) {
      throw std::runtime_error("prompt + max_new exceeds --ctx; raise --ctx");
    }

    auto st = engine->make_state(max_ctx);
    const std::vector<std::int32_t> stop_ids;  // Empty stop_ids -> force exact max_new (128) tokens for parity!

    // Parse requested arms
    std::vector<std::string> arms;
    {
      std::stringstream ss(arms_csv);
      std::string item;
      while (std::getline(ss, item, ',')) {
        if (!item.empty()) arms.push_back(item);
      }
    }

    std::vector<ArmReport> reports;
    std::vector<std::int32_t> baseline_tokens;
    double baseline_tok_s = 0.0;

    // For long prompts (>= 512 tokens), prefill the 27B target ONCE with 4-tap + thermal heat capture
    // and clone the exact prefill state into each arm so all arms start from bit-identical prefill KV.
    PortableState prefill_st;
    std::vector<float> prefill_logits;
    std::vector<std::uint16_t> prefill_taps;
    SpecPrefillCache prefill_cache;
    const SpecPrefillCache* prefill_cache_ptr = nullptr;
    if (prompt_ids.size() >= 512u) {
      std::printf("\n--- Shared long-context prefill (%zu tokens, capturing 4 taps + thermal heat) ---\n",
                  prompt_ids.size());
      std::fflush(stdout);
      prefill_st = engine->make_state(max_ctx);
      prefill_logits.assign(static_cast<std::size_t>(engine->weights().unpadded_vocab_size), 0.0f);
      const auto tp0 = std::chrono::steady_clock::now();
      engine->prefill_with_taps(prefill_st, prompt_ids, 0, prefill_logits.data(), &prefill_taps,
                                /*track_thermal_heat=*/true);
      prefill_cache.prefill_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
      prefill_cache.state = &prefill_st;
      prefill_cache.taps_act = prefill_taps;
      prefill_cache_ptr = &prefill_cache;
      // Print top-5 hottest thermal pages to verify causal L5/11/17/23 heat tracked the remote needle!
      std::vector<std::pair<float, int>> hot;
      for (int p = 0; p < static_cast<int>(prefill_st.thermal_heat.size()); ++p) {
        if (prefill_st.thermal_heat[static_cast<std::size_t>(p)] > 0.0f) {
          hot.emplace_back(prefill_st.thermal_heat[static_cast<std::size_t>(p)], p);
        }
      }
      std::sort(hot.begin(), hot.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
      std::printf("Shared prefill done in %.1f ms (%.1f tok/s); top thermal pages:",
                  prefill_cache.prefill_ms,
                  1000.0 * static_cast<double>(prompt_ids.size()) / prefill_cache.prefill_ms);
      for (int k = 0; k < 8 && k < static_cast<int>(hot.size()); ++k) {
        std::printf(" p%d(%.2f)", hot[static_cast<std::size_t>(k)].second, hot[static_cast<std::size_t>(k)].first);
      }
      std::printf("\n");
      std::fflush(stdout);
    }

    // Keep at most ONE drafter resident at a time to stay safely under Android lmkd RSS limits.
    std::unique_ptr<PortableDFlash2Drafter> active_drafter;
    std::string active_drafter_arm;

    for (const std::string& arm : arms) {
      if (arm == "baseline") {
        std::printf("\n--- Running arm: baseline (M=1 autoregressive greedy) ---\n");
        std::fflush(stdout);
        ArmReport r = run_baseline_arm(*engine, st, prompt_ids, max_new, stop_ids, prefill_cache_ptr);
        if (baseline_tokens.empty()) {
          baseline_tokens = r.tokens;
          baseline_tok_s = r.decode_tok_s;
        }
        r.exact_matches = static_cast<int>(r.tokens.size());
        std::printf("ARM baseline: prompt=%d gen=%d prefill=%.1f ms decode=%.1f ms speed=%.3f tok/s | ec hits=%llu miss=%llu\n",
                    r.prompt_tokens, r.generated_tokens, r.prefill_ms, r.decode_ms, r.decode_tok_s,
                    static_cast<unsigned long long>(r.expert_hits),
                    static_cast<unsigned long long>(r.expert_misses));
        std::fflush(stdout);
        reports.push_back(std::move(r));
      } else if (arm == "compact512" || arm == "compact1024" || arm == "stock2048") {
        const bool is_stock = (arm == "stock2048");
        const int budget = is_stock ? 0 : (arm == "compact1024" ? 1024 : 512);
        PortableDFlash2Config dcfg;
        dcfg.max_ctx = max_ctx;
        dcfg.shortlist_rows = shortlist_rows;
        dcfg.thermal_budget = budget;
        dcfg.thermal_rope_mode = "compact";
        dcfg.quant_q4 = (drafter_quant == "q4");
        dcfg.num_threads = num_threads;

        if (!active_drafter || active_drafter_arm != arm) {
          active_drafter.reset();
          active_drafter_arm.clear();
          const auto td0 = std::chrono::steady_clock::now();
          active_drafter = PortableDFlash2Drafter::load(dflash2_dir, *engine, dcfg);
          active_drafter_arm = arm;
          const double dload_s =
              std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
          std::printf("Loaded DFlash2 (%s, quant=%s) in %.2f s: weights=%.1f MiB, kv=%.1f MiB\n",
                      arm.c_str(), drafter_quant.c_str(), dload_s,
                      static_cast<double>(active_drafter->resident_weight_bytes()) / (1024.0 * 1024.0),
                      static_cast<double>(active_drafter->resident_kv_bytes()) / (1024.0 * 1024.0));
          std::fflush(stdout);
        }

        std::printf("\n--- Running arm: %s (budget=%d, quant=%s) ---\n",
                    arm.c_str(), budget, drafter_quant.c_str());
        std::fflush(stdout);
        const SpecGenerateResult sr = generate_speculative_greedy(
            *engine, st, *active_drafter, prompt_ids, max_new, stop_ids, prefill_cache_ptr);
        ArmReport r;
        r.name = arm;
        r.tokens = sr.tokens;
        r.prompt_tokens = sr.prompt_tokens;
        r.generated_tokens = sr.generated_tokens;
        r.prefill_ms = sr.prefill_ms;
        r.decode_ms = sr.decode_ms;
        r.decode_tok_s = sr.decode_tok_s;
        r.tau = sr.tau;
        r.rounds = sr.rounds;
        r.accepted_drafts = sr.accepted_drafts;
        r.draft_ms = sr.draft_ms;
        r.commit_ms = sr.commit_ms;
        r.verify_ms = sr.verify_ms;
        r.rollback_ms = sr.rollback_ms;
        r.stages = sr.verify_stages;
        r.expert_hits = sr.expert_hits;
        r.expert_misses = sr.expert_misses;
        r.expert_disk_bytes = sr.expert_disk_bytes;
        r.smaps = read_smaps_rollup();
        std::printf("ARM %s: prompt=%d gen=%d tau=%.3f rounds=%d decode=%.1f ms speed=%.3f tok/s | ec hits=%llu miss=%llu\n",
                    r.name.c_str(), r.prompt_tokens, r.generated_tokens, r.tau, r.rounds, r.decode_ms, r.decode_tok_s,
                    static_cast<unsigned long long>(r.expert_hits),
                    static_cast<unsigned long long>(r.expert_misses));
        std::fflush(stdout);
        reports.push_back(std::move(r));
      } else {
        throw std::invalid_argument("unknown arm: " + arm);
      }
    }

    // Score exact token parity against baseline (even if baseline ran second in an order-balanced run)
    if (baseline_tokens.empty()) {
      for (const auto& r : reports) {
        if (r.name == "baseline") {
          baseline_tokens = r.tokens;
          baseline_tok_s = r.decode_tok_s;
          break;
        }
      }
    }
    bool all_parity_ok = true;
    for (auto& r : reports) {
      if (!baseline_tokens.empty()) {
        int matches = 0;
        int first_diff = -1;
        const int n = std::min(static_cast<int>(r.tokens.size()), static_cast<int>(baseline_tokens.size()));
        for (int i = 0; i < n; ++i) {
          if (r.tokens[static_cast<std::size_t>(i)] == baseline_tokens[static_cast<std::size_t>(i)]) {
            ++matches;
          } else if (first_diff < 0) {
            first_diff = i;
          }
        }
        r.exact_matches = matches;
        r.first_diff_idx = first_diff;
        if (matches != static_cast<int>(baseline_tokens.size()) || r.tokens.size() != baseline_tokens.size()) {
          all_parity_ok = false;
        }
      }
      const double speedup = (baseline_tok_s > 0.0) ? (r.decode_tok_s / baseline_tok_s) : 0.0;
      std::printf(
          "SUMMARY arm=%-11s parity=%d/%zu (first_diff=%d) speed=%.3f tok/s (%.2fx) tau=%.3f rounds=%d "
          "prefill=%.1fms decode=%.1fms [draft=%.1f commit=%.1f verify=%.1f rollback=%.1f]\n"
          "  STAGES den=%.1f fet=%.1f up=%.1f gpu=%.1f unemb=%.1f misc=%.1f | ec hits=%llu miss=%llu disk=%.1fMB\n",
          r.name.c_str(), r.exact_matches, baseline_tokens.size(), r.first_diff_idx,
          r.decode_tok_s, speedup, r.tau, r.rounds, r.prefill_ms, r.decode_ms,
          r.draft_ms, r.commit_ms, r.verify_ms, r.rollback_ms,
          r.stages.dense_ms, r.stages.moe_fetch_ms, r.stages.moe_upload_ms,
          r.stages.moe_gpu_ms, r.stages.unembed_ms, r.stages.misc_ms,
          static_cast<unsigned long long>(r.expert_hits),
          static_cast<unsigned long long>(r.expert_misses),
          static_cast<double>(r.expert_disk_bytes) / 1e6);
    }

    if (!json_out.empty()) {
      nlohmann::json out;
      out["backend"] = engine->backend_name();
      out["device"] = engine->device_name();
      out["dense_q4"] = (dense_q4 != 0);
      out["kv_last_full"] = pcfg.kv_last_full;
      out["expert_cache_mb"] = expert_cache_mb;
      out["drafter_quant"] = drafter_quant;
      out["max_ctx"] = max_ctx;
      out["max_new"] = max_new;
      out["prompt_tokens"] = static_cast<int>(prompt_ids.size());
      out["all_parity_ok"] = all_parity_ok;
      if (active_drafter) {
        out["drafter_weight_bytes"] = active_drafter->resident_weight_bytes();
        out["drafter_kv_bytes"] = active_drafter->resident_kv_bytes();
      }
      out["arms"] = nlohmann::json::array();
      for (const auto& r : reports) {
        nlohmann::json aj;
        aj["name"] = r.name;
        aj["prompt_tokens"] = r.prompt_tokens;
        aj["generated_tokens"] = r.generated_tokens;
        aj["exact_matches"] = r.exact_matches;
        aj["first_diff_idx"] = r.first_diff_idx;
        aj["prefill_ms"] = r.prefill_ms;
        aj["decode_ms"] = r.decode_ms;
        aj["decode_tok_s"] = r.decode_tok_s;
        aj["tau"] = r.tau;
        aj["rounds"] = r.rounds;
        aj["accepted_drafts"] = r.accepted_drafts;
        aj["draft_ms"] = r.draft_ms;
        aj["commit_ms"] = r.commit_ms;
        aj["verify_ms"] = r.verify_ms;
        aj["rollback_ms"] = r.rollback_ms;
        aj["stages"] = {
            {"dense_ms", r.stages.dense_ms},
            {"moe_fetch_ms", r.stages.moe_fetch_ms},
            {"moe_upload_ms", r.stages.moe_upload_ms},
            {"moe_gpu_ms", r.stages.moe_gpu_ms},
            {"unembed_ms", r.stages.unembed_ms},
            {"misc_ms", r.stages.misc_ms},
        };
        aj["expert_hits"] = r.expert_hits;
        aj["expert_misses"] = r.expert_misses;
        aj["expert_disk_bytes"] = r.expert_disk_bytes;
        aj["smaps_rollup"] = r.smaps;
        aj["tokens"] = r.tokens;
        out["arms"].push_back(std::move(aj));
      }
      std::ofstream os(json_out);
      os << out.dump(2) << "\n";
    }

    if (strict_parity && !baseline_tokens.empty() && !all_parity_ok) {
      std::fprintf(stderr, "FAIL: strict bit-exact greedy parity violated!\n");
      return 2;
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ERROR: %s\n", e.what());
    return 1;
  }
}
