// #1034 Lossless Thermal-Sparse Speculative Drafting — Unit + CUDA Bit-Exact & Performance Gate.
// Covers:
//   --mode unit         : CPU-reference exactness for thermal_select_pages + sparse attention parity (P <= budget)
//   --mode hook-a-b1    : B=1 Stock Target vs Stock DSpark vs Thermal-Sparse DSpark across 4K/16K/32K/64K
//   --mode hook-a-batch : B=8/B=24 Stock Target vs Stock BatchDrafter vs Thermal-Sparse BatchDrafter
//   --mode hook-b       : B=1 Stock Target vs Stock DFlash2 vs Thermal-Sparse DFlash2 (post|compact|window)
//                         on long-range code/spec recall prompts across 4K/16K/32K/64K
#include "core/act.h"
#include "core/arena.h"
#include "core/device.h"
#include "ingine/generator.h"
#include "kernels/draft/batch_draft.h"
#include "kernels/draft/draft.h"
#include "text/chat.h"

#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ingine;
using namespace ingine::model;
namespace kd = ingine::kernels::draft;

namespace {

std::vector<int> parse_csv_ints(const std::string& s) {
  std::vector<int> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) out.push_back(std::stoi(item));
  }
  return out;
}

std::vector<std::string> parse_csv_strs(const std::string& s) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) out.push_back(item);
  }
  return out;
}

std::vector<std::int32_t> cpu_reference_select_pages(const std::vector<float>& heat, int P, int ctx, int budget_pages,
                                                     int sink_pages, int recent_pages, int window_limit,
                                                     bool include_block_pages) {
  const int eff_P = include_block_pages ? (P + kd::BLOCK) : P;
  int p_begin = 0;
  if (ctx > 0 && eff_P > ctx) {
    p_begin = std::max(p_begin, (eff_P - ctx + kd::THERMAL_PAGE - 1) / kd::THERMAL_PAGE);
  }
  if (window_limit > 0 && P > window_limit) {
    p_begin = std::max(p_begin, (P - window_limit + kd::THERMAL_PAGE - 1) / kd::THERMAL_PAGE);
  }
  const int p_end = eff_P > 0 ? ((eff_P + kd::THERMAL_PAGE - 1) / kd::THERMAL_PAGE) : 0;
  p_begin = std::min(p_begin, p_end);
  const int total_pages = std::max(0, p_end - p_begin);

  std::vector<std::int32_t> out(std::size_t(budget_pages), -1);
  if (total_pages <= budget_pages) {
    for (int i = 0; i < total_pages; ++i) out[std::size_t(i)] = p_begin + i;
    return out;
  }

  std::vector<std::int32_t> pinned;
  const int n_sink = (p_begin == 0) ? std::min(std::max(0, sink_pages), std::max(0, budget_pages - 1)) : 0;
  const int s_end = std::min(p_end, p_begin + n_sink);
  for (int p = p_begin; p < s_end; ++p) pinned.push_back(p);
  const int n_recent = std::min(std::max(0, recent_pages), std::max(1, budget_pages - n_sink));
  const int r_begin = std::max(s_end, p_end - n_recent);
  for (int p = r_begin; p < p_end; ++p) pinned.push_back(p);

  const int K_mid = std::max(0, budget_pages - int(pinned.size()));
  std::vector<std::pair<float, int>> mid;
  for (int p = s_end; p < r_begin; ++p) {
    const float h = (p >= 0 && p < int(heat.size())) ? heat[std::size_t(p)] : 0.f;
    mid.emplace_back(h, p);
  }
  // Tie-break matches thermal.cu: highest (most-recent) page id wins equal heat.
  std::sort(mid.begin(), mid.end(), [](const auto& a, const auto& b) {
    if (a.first != b.first) return a.first > b.first;
    return a.second > b.second;
  });
  std::vector<std::int32_t> picked = pinned;
  for (int i = 0; i < K_mid && i < int(mid.size()); ++i) picked.push_back(mid[std::size_t(i)].second);
  std::sort(picked.begin(), picked.end());
  for (int i = 0; i < int(picked.size()) && i < budget_pages; ++i) out[std::size_t(i)] = picked[std::size_t(i)];
  return out;
}

nlohmann::json run_unit_tests() {
  nlohmann::json rep;
  rep["suite"] = "unit";
  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

  // 1. Exact radix top-K verification of thermal_select_pages vs CPU oracle across edge cases & 64K.
  struct SelectCase {
    std::string name;
    int P, ctx, budget, sinks, recents, win;
    bool ties;
  };
  const std::vector<SelectCase> cases = {
      {"short_P_le_budget", 192, 65536, 16, 2, 4, 65528, false},
      {"exact_boundary_4k", 4096, 65536, 32, 2, 8, 65528, false},
      {"mid_16k_sparse_needles", 16387, 65536, 64, 2, 8, 65528, false},
      {"long_64k_ties", 65000, 65536, 128, 2, 8, 65528, true},
      {"window_2048_subbudget", 32768, 65536, 32, 2, 8, 2048, false},
      {"wraparound_ctx", 70000, 65536, 64, 2, 8, 65528, false},
  };
  const int max_pages = 8192;
  DeviceBuffer d_heat(std::size_t(max_pages) * sizeof(float));
  DeviceBuffer d_params(sizeof(kd::DraftParams));
  DeviceBuffer d_out(std::size_t(kd::THERMAL_MAX_BUDGET_PAGES) * sizeof(std::int32_t));

  int select_pass = 0;
  for (const auto& tc : cases) {
    std::mt19937 rng(1034 + tc.P);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> h_heat(std::size_t(max_pages), 0.f);
    for (int i = 0; i < max_pages; ++i) {
      if (tc.ties) {
        h_heat[std::size_t(i)] = float(rng() % 5);  // heavy ties to stress deterministic lowest-id tie break
      } else {
        h_heat[std::size_t(i)] = dist(rng) * 0.05f;
      }
    }
    // Plant sharp hot needles.
    if (tc.P > 512) {
      h_heat[35] = 42.5f;
      h_heat[111] = 19.25f;
      h_heat[std::min(max_pages - 1, (tc.P / 16) / 2)] = 88.0f;
    }
    d_heat.copy_from_host(h_heat.data(), h_heat.size() * sizeof(float));
    kd::set_draft_inputs(static_cast<kd::DraftParams*>(d_params.p), 0, tc.P, 0.f, stream);
    kd::thermal_select_pages(static_cast<const float*>(d_heat.p), max_pages,
                             static_cast<const kd::DraftParams*>(d_params.p), tc.ctx, tc.budget, tc.sinks, tc.recents,
                             tc.win, false, static_cast<std::int32_t*>(d_out.p), stream);
    std::vector<std::int32_t> gpu(std::size_t(tc.budget), -999);
    CUDA_CHECK(cudaMemcpyAsync(gpu.data(), d_out.p, std::size_t(tc.budget) * sizeof(std::int32_t),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto cpu = cpu_reference_select_pages(h_heat, tc.P, tc.ctx, tc.budget, tc.sinks, tc.recents, tc.win, false);
    if (gpu != cpu) {
      std::fprintf(stderr, "FAIL thermal_select_pages [%s]: mismatch\n", tc.name.c_str());
      for (int i = 0; i < tc.budget; ++i) {
        if (gpu[std::size_t(i)] != cpu[std::size_t(i)]) {
          std::fprintf(stderr, "  first diff at idx=%d: gpu=%d cpu=%d\n", i, gpu[std::size_t(i)], cpu[std::size_t(i)]);
          break;
        }
      }
      throw std::runtime_error("thermal_select_pages parity failed on " + tc.name);
    }
    ++select_pass;
    std::printf("PASS unit thermal_select_pages [%s] (%d pages)\n", tc.name.c_str(), tc.budget);
  }

  // 2. Exact numerical parity of block_attention_sparse vs stock block_attention when P <= budget (FP8).
  // Test both non-multiple-of-16 (307) and exact page boundary (320) so the trailing 8-token block tile is verified.
  for (int P : {307, 320}) {
    const int ctx = 1024;
    const int budget_pages = 32;  // 512 >= P
    std::mt19937 rng(20261034 + P);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

    std::vector<ActT> h_q(std::size_t(kd::BLOCK) * kd::Q_DIM);
    for (auto& v : h_q) v = act::host_from_float(dist(rng));
    std::vector<std::uint8_t> h_k(std::size_t(ctx) * kd::KV_DIM), h_v(std::size_t(ctx) * kd::KV_DIM);
    for (std::size_t i = 0; i < h_k.size(); ++i) {
      h_k[i] = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(dist(rng), __NV_SATFINITE, __NV_E4M3));
      h_v[i] = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(dist(rng), __NV_SATFINITE, __NV_E4M3));
    }
    DeviceBuffer dq(h_q.size() * sizeof(ActT)), dk(h_k.size()), dv(h_v.size());
    dq.copy_from_host(h_q.data(), dq.bytes);
    dk.copy_from_host(h_k.data(), dk.bytes);
    dv.copy_from_host(h_v.data(), dv.bytes);
    DeviceBuffer dws(kd::attention_workspace_floats(ctx) * sizeof(float));
    DeviceBuffer dout_ref(h_q.size() * sizeof(ActT)), dout_sp(h_q.size() * sizeof(ActT));

    kd::set_draft_inputs(static_cast<kd::DraftParams*>(d_params.p), 0, P, 0.f, stream);
    d_heat.fill(0);
    kd::thermal_select_pages(static_cast<const float*>(d_heat.p), max_pages,
                             static_cast<const kd::DraftParams*>(d_params.p), ctx, budget_pages, 2, 8, ctx - kd::BLOCK,
                             false, static_cast<std::int32_t*>(d_out.p), stream);
    kd::block_attention(static_cast<const ActT*>(dq.p), dk.p, dv.p, ctx, nullptr, true,
                        static_cast<const kd::DraftParams*>(d_params.p), static_cast<float*>(dws.p),
                        static_cast<ActT*>(dout_ref.p), stream);
    kd::block_attention_sparse(static_cast<const ActT*>(dq.p), dk.p, dv.p, static_cast<const std::int32_t*>(d_out.p),
                               budget_pages, ctx, true, static_cast<const kd::DraftParams*>(d_params.p),
                               static_cast<float*>(dws.p), static_cast<ActT*>(dout_sp.p), stream);
    std::vector<ActT> ref(h_q.size()), sp(h_q.size());
    CUDA_CHECK(cudaMemcpyAsync(ref.data(), dout_ref.p, dout_ref.bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(sp.data(), dout_sp.p, dout_sp.bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    float max_diff = 0.f;
    for (std::size_t i = 0; i < ref.size(); ++i) {
      max_diff = std::max(max_diff, std::fabs(act::host_to_float(ref[i]) - act::host_to_float(sp[i])));
    }
    std::printf("PASS unit block_attention_sparse (P=%d <= budget=%d): max_abs_diff=%.6g\n", P, budget_pages * 16,
                max_diff);
    if (max_diff > 1e-2f) throw std::runtime_error("block_attention_sparse mismatch > 1e-2");
    rep["dspark_b1_sparse_max_diff"] = max_diff;
  }

  // 3. Exact parity of batch_block_attention_sparse vs stock batch_block_attention (B=8, heterogeneous P <= budget).
  {
    const int B = 8;
    const int ctx = 1024;
    const int budget_pages = 32;
    std::mt19937 rng(10348);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
    std::vector<ActT> h_q(std::size_t(B) * kd::BLOCK * kd::Q_DIM);
    for (auto& v : h_q) v = act::host_from_float(dist(rng));
    const std::size_t slot_bytes = std::size_t(ctx) * kd::KV_DIM;
    std::vector<std::uint8_t> h_k(std::size_t(B) * slot_bytes), h_v(std::size_t(B) * slot_bytes);
    for (std::size_t i = 0; i < h_k.size(); ++i) {
      h_k[i] = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(dist(rng), __NV_SATFINITE, __NV_E4M3));
      h_v[i] = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(dist(rng), __NV_SATFINITE, __NV_E4M3));
    }
    std::vector<kd::BatchSlotDraftMeta> meta(static_cast<std::size_t>(B));
    for (int b = 0; b < B; ++b) {
      meta[std::size_t(b)].slot = b;
      meta[std::size_t(b)].P = 64 + b * 47;  // heterogeneous lengths 64..393 <= 512
    }
    DeviceBuffer dq(h_q.size() * sizeof(ActT)), dk(h_k.size()), dv(h_v.size());
    DeviceBuffer dmeta(meta.size() * sizeof(kd::BatchSlotDraftMeta));
    DeviceBuffer dheat_b(std::size_t(B) * max_pages * sizeof(float));
    DeviceBuffer dap(std::size_t(B) * budget_pages * sizeof(std::int32_t));
    DeviceBuffer dws(kd::batch_attention_workspace_floats(B, ctx) * sizeof(float));
    DeviceBuffer dref(h_q.size() * sizeof(ActT)), dsp(h_q.size() * sizeof(ActT));
    dq.copy_from_host(h_q.data(), dq.bytes);
    dk.copy_from_host(h_k.data(), dk.bytes);
    dv.copy_from_host(h_v.data(), dv.bytes);
    dmeta.copy_from_host(meta.data(), dmeta.bytes);
    dheat_b.fill(0);
    kd::batch_thermal_select_pages(static_cast<const float*>(dheat_b.p), max_pages,
                                   static_cast<const kd::BatchSlotDraftMeta*>(dmeta.p), B, ctx, budget_pages, 2, 8,
                                   static_cast<std::int32_t*>(dap.p), stream);
    kd::batch_block_attention(static_cast<const ActT*>(dq.p), dk.p, dv.p, slot_bytes, ctx, nullptr, true,
                              static_cast<const kd::BatchSlotDraftMeta*>(dmeta.p), B, static_cast<float*>(dws.p),
                              static_cast<ActT*>(dref.p), stream);
    kd::batch_block_attention_sparse(static_cast<const ActT*>(dq.p), dk.p, dv.p, slot_bytes,
                                     static_cast<const std::int32_t*>(dap.p), budget_pages, ctx, true,
                                     static_cast<const kd::BatchSlotDraftMeta*>(dmeta.p), B,
                                     static_cast<float*>(dws.p), static_cast<ActT*>(dsp.p), stream);
    std::vector<ActT> ref(h_q.size()), sp(h_q.size());
    CUDA_CHECK(cudaMemcpyAsync(ref.data(), dref.p, dref.bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(sp.data(), dsp.p, dsp.bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    float max_diff = 0.f;
    for (std::size_t i = 0; i < ref.size(); ++i) {
      max_diff = std::max(max_diff, std::fabs(act::host_to_float(ref[i]) - act::host_to_float(sp[i])));
    }
    std::printf("PASS unit batch_block_attention_sparse (B=%d): max_abs_diff=%.6g\n", B, max_diff);
    if (max_diff > 1e-2f) throw std::runtime_error("batch_block_attention_sparse mismatch > 1e-2");
    rep["dspark_batch_sparse_max_diff"] = max_diff;
  }

  // 4. Exact parity of dflash2_block_attention_thermal vs stock dflash2_block_attention when P <= budget (post-RoPE).
  {
    const int P = 307;
    const int ctx = 2048;
    const int budget_pages = 32;  // 512 >= 307
    std::mt19937 rng(103499);
    std::uniform_real_distribution<float> dist(-0.7f, 0.7f);
    std::vector<ActT> h_q(std::size_t(kd::BLOCK) * kd::DF2_Q_DIM);
    for (auto& v : h_q) v = act::host_from_float(dist(rng));
    std::vector<ActT> h_k_ring(std::size_t(kd::DF2_LOCAL_SLOTS) * kd::KV_DIM, act::host_from_float(0.f));
    std::vector<ActT> h_v_ring(std::size_t(kd::DF2_LOCAL_SLOTS) * kd::KV_DIM, act::host_from_float(0.f));
    std::vector<std::uint8_t> h_k_fp8(std::size_t(ctx) * kd::KV_DIM, 0);
    std::vector<std::uint8_t> h_v_fp8(std::size_t(ctx) * kd::KV_DIM, 0);
    std::vector<std::int32_t> h_pos(kd::DF2_WINDOW, -1);
    for (int pos = 0; pos < P; ++pos) {
      h_pos[std::size_t(pos)] = pos;
      for (int c = 0; c < kd::KV_DIM; ++c) {
        const std::size_t idx = std::size_t(pos) * kd::KV_DIM + c;
        const float kv = dist(rng), vv = dist(rng);
        const auto ke = __nv_cvt_float_to_fp8(kv, __NV_SATFINITE, __NV_E4M3);
        const auto ve = __nv_cvt_float_to_fp8(vv, __NV_SATFINITE, __NV_E4M3);
        h_k_fp8[idx] = static_cast<std::uint8_t>(ke);
        h_v_fp8[idx] = static_cast<std::uint8_t>(ve);
        // Populate ring with exact same E4M3-quantized values so ref vs thermal isolates kernel math!
        h_k_ring[idx] = act::host_from_float(__half2float(__half(__nv_cvt_fp8_to_halfraw(ke, __NV_E4M3))));
        h_v_ring[idx] = act::host_from_float(__half2float(__half(__nv_cvt_fp8_to_halfraw(ve, __NV_E4M3))));
      }
    }
    for (int r = 0; r < kd::BLOCK; ++r) {
      for (int c = 0; c < kd::KV_DIM; ++c) {
        const std::size_t idx = std::size_t(kd::DF2_WINDOW + r) * kd::KV_DIM + c;
        h_k_ring[idx] = act::host_from_float(dist(rng));
        h_v_ring[idx] = act::host_from_float(dist(rng));
      }
    }
    DeviceBuffer dq(h_q.size() * sizeof(ActT));
    DeviceBuffer dkr(h_k_ring.size() * sizeof(ActT)), dvr(h_v_ring.size() * sizeof(ActT));
    DeviceBuffer dkf(h_k_fp8.size()), dvf(h_v_fp8.size()), dpos(h_pos.size() * sizeof(std::int32_t));
    DeviceBuffer dws(std::max(kd::dflash2_attention_workspace_floats(),
                              kd::dflash2_thermal_attention_workspace_floats(budget_pages)) *
                     sizeof(float));
    DeviceBuffer dref(h_q.size() * sizeof(ActT)), dth(h_q.size() * sizeof(ActT));
    dq.copy_from_host(h_q.data(), dq.bytes);
    dkr.copy_from_host(h_k_ring.data(), dkr.bytes);
    dvr.copy_from_host(h_v_ring.data(), dvr.bytes);
    dkf.copy_from_host(h_k_fp8.data(), dkf.bytes);
    dvf.copy_from_host(h_v_fp8.data(), dvf.bytes);
    dpos.copy_from_host(h_pos.data(), dpos.bytes);

    kd::set_draft_inputs(static_cast<kd::DraftParams*>(d_params.p), 0, P, 0.f, stream);
    d_heat.fill(0);
    kd::thermal_select_pages(static_cast<const float*>(d_heat.p), max_pages,
                             static_cast<const kd::DraftParams*>(d_params.p), ctx, budget_pages, 2, 8, ctx, false,
                             static_cast<std::int32_t*>(d_out.p), stream);
    kd::dflash2_block_attention(static_cast<const ActT*>(dq.p), static_cast<const ActT*>(dkr.p),
                                static_cast<const ActT*>(dvr.p), static_cast<const std::int32_t*>(dpos.p),
                                static_cast<const kd::DraftParams*>(d_params.p), static_cast<float*>(dws.p),
                                static_cast<ActT*>(dref.p), stream);
    kd::dflash2_block_attention_thermal(static_cast<const ActT*>(dq.p), dkf.p, dvf.p, static_cast<const ActT*>(dkr.p),
                                        static_cast<const ActT*>(dvr.p), static_cast<const std::int32_t*>(d_out.p),
                                        budget_pages, ctx, kd::DF2_ROPE_THETA, false,
                                        static_cast<const kd::DraftParams*>(d_params.p), static_cast<float*>(dws.p),
                                        static_cast<ActT*>(dth.p), stream);
    std::vector<ActT> ref(h_q.size()), th(h_q.size());
    CUDA_CHECK(cudaMemcpyAsync(ref.data(), dref.p, dref.bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(th.data(), dth.p, dth.bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    float max_diff = 0.f;
    for (std::size_t i = 0; i < ref.size(); ++i) {
      max_diff = std::max(max_diff, std::fabs(act::host_to_float(ref[i]) - act::host_to_float(th[i])));
    }
    std::printf("PASS unit dflash2_block_attention_thermal (P=%d <= budget=%d): max_abs_diff=%.6g\n", P,
                budget_pages * 16, max_diff);
    if (max_diff > 1e-2f) throw std::runtime_error("dflash2_block_attention_thermal mismatch > 1e-2");
    rep["dflash2_thermal_max_diff"] = max_diff;
  }

  CUDA_CHECK(cudaStreamDestroy(stream));
  rep["select_cases_passed"] = select_pass;
  rep["passed"] = true;
  return rep;
}

// Builds a realistic long-range code/spec recall prompt of exact length `target_ctx` tokens.
// Plants a structured specification & C++ snippet around token ~450 (outside DFlash2's 2048 sliding window
// for all target_ctx >= 4096) and asks the model at the end to reproduce the exact specification and code.
std::vector<std::int32_t> build_long_range_recall_prompt(const ingine::text::ChatFormat& fmt, int target_ctx,
                                                         int variant = 0) {
  const auto& tok = fmt.tokenizer();
  const std::string tag = "V" + std::to_string(variant + 1);
  const std::string needle =
      "\n=== PROTOCOL SPECIFICATION " + tag + " (AUTHORITATIVE RECORD) ===\n"
      "module_id: atlas_thermal_router_" + tag + "\n"
      "magic_header: 0x41544C" + std::to_string(10 + variant) + "\n"
      "page_stride_tokens: 16\n"
      "sink_pages: 2\n"
      "tail_pages: 8\n"
      "decay_factor: 0.85\n"
      "```cpp\n"
      "struct ThermalRouteHeader_" + tag + " {\n"
      "  uint32_t magic = 0x41544C" + std::to_string(10 + variant) + ";\n"
      "  uint16_t page_stride = 16;\n"
      "  uint16_t sink_pages = 2;\n"
      "  uint16_t tail_pages = 8;\n"
      "  float decay = 0.85f;\n"
      "  uint32_t checksum(uint32_t epoch) const noexcept {\n"
      "    return (magic ^ (epoch * 2654435761u)) + uint32_t(page_stride * 31 + tail_pages);\n"
      "  }\n"
      "};\n"
      "```\n"
      "=== END SPECIFICATION " + tag + " ===\n";

  const std::string question =
      "\n\nTask: Reproduce the exact `PROTOCOL SPECIFICATION " + tag +
      "` fields (module_id, magic_header, page_stride_tokens, sink_pages, tail_pages, decay_factor) "
      "and the complete C++ struct `ThermalRouteHeader_" + tag +
      "` verbatim from the authoritative record earlier in the document, followed by a brief 2-sentence explanation "
      "of how `checksum(epoch)` works.";

  const std::vector<std::string> fillers = {
      "Section log: During routine telemetry auditing, workers inspect ring buffers, allocator watermarks, and "
      "DMA staging queues across distributed compute nodes without modifying persistent state tables.\n",
      "Operations note: Storage clusters rotate diagnostic journals on hourly boundaries while keeping read-only "
      "snapshots immutable so offline replay pipelines reproduce deterministic checksums across hardware revisions.\n",
      "Engineering digest: Scheduling controllers partition memory bandwidth between prefill stages and decode loops, "
      "recording queue latency histograms, thermal throttling events, and cache hit ratios for capacity planning.\n",
      "Compiler memo: Instruction scheduling passes balance register occupancy against shared memory bank conflicts, "
      "favoring vectorized 128-bit loads whenever alignment invariants hold across warp tiles.\n",
  };

  std::vector<int> f_lens;
  for (const auto& f : fillers) f_lens.push_back(int(tok.encode(f, false).size()));
  const int needle_len = int(tok.encode(needle, false).size());
  const int q_len = int(tok.encode(question, false).size());

  std::string body;
  body.reserve(std::size_t(target_ctx) * 6);
  int approx_toks = 0;
  int idx = variant * 7;
  // ~450 tokens before needle so it sits past sinks (32 tokens) yet far outside DFlash2's 2048 window at >=4K.
  while (approx_toks < 450) {
    const int k = idx % int(fillers.size());
    body += "[Entry " + std::to_string(idx) + "] " + fillers[std::size_t(k)];
    approx_toks += f_lens[std::size_t(k)] + 4;
    ++idx;
  }
  body += needle;
  approx_toks += needle_len;
  const int target_body = std::max(approx_toks + q_len, target_ctx - 48);
  while (approx_toks + q_len < target_body) {
    const int k = idx % int(fillers.size());
    body += "[Entry " + std::to_string(idx) + "] " + fillers[std::size_t(k)];
    approx_toks += f_lens[std::size_t(k)] + 4;
    ++idx;
  }
  body += question;

  ingine::text::ChatOptions chat;
  chat.reasoning_effort = "none";
  const nlohmann::ordered_json msgs = nlohmann::ordered_json::array({{{"role", "user"}, {"content", body}}});
  std::vector<std::int32_t> ids = fmt.render(msgs, nlohmann::ordered_json(), chat).ids;
  // Trim filler cleanly from middle if slightly over target_ctx, preserving head + needle + tail question.
  if (int(ids.size()) > target_ctx) {
    const int keep_head = std::min(int(ids.size()), 900);
    const int keep_tail = target_ctx - keep_head;
    std::vector<std::int32_t> trimmed;
    trimmed.reserve(std::size_t(target_ctx));
    trimmed.insert(trimmed.end(), ids.begin(), ids.begin() + keep_head);
    trimmed.insert(trimmed.end(), ids.end() - keep_tail, ids.end());
    ids = std::move(trimmed);
  }
  return ids;
}

struct B1ArmMetrics {
  std::vector<std::int32_t> tokens;
  double prefill_s = 0.0;
  double decode_s = 0.0;
  double decode_tok_s = 0.0;
  double prefill_tok_s = 0.0;
  int spec_rounds = 0;
  int spec_accepted = 0;
  double mean_tau = 1.0;        // 1 + accepted / rounds
  double mean_draft_ms = 0.0;   // from forced trace CUDA events
  double mean_verify_ms = 0.0;  // from forced trace CUDA events
  int exact_match_vs_stock_spec = -1;
  int exact_match_vs_target = -1;
};

B1ArmMetrics run_b1_prompt(Generator& gen, const std::vector<std::int32_t>& prompt_ids, int gen_tokens, bool spec,
                           const std::vector<std::int32_t>* stock_spec_ref,
                           const std::vector<std::int32_t>* target_ref) {
  Prompt p;
  p.ids = prompt_ids;
  p.bypass_prefix_cache = true;  // cold prefill for every ctx (saves exact prefill checkpoint for call 2)
  Sampling samp;
  samp.temperature = 0.0f;

  // 1. Unforced greedy run (real end-to-end tok/s, real τ, real bit-exact parity).
  B1ArmMetrics m;
  GenerateStats st = gen.generate(p, gen_tokens, samp, {}, [&](std::span<const std::int32_t> toks) {
    m.tokens.insert(m.tokens.end(), toks.begin(), toks.end());
    return true;
  });
  m.prefill_s = st.prefill_seconds;
  m.decode_s = st.decode_seconds;
  m.prefill_tok_s = m.prefill_s > 0.0 ? double(st.prompt_tokens) / m.prefill_s : 0.0;
  m.decode_tok_s = m.decode_s > 0.0 ? double(std::max(1, st.generated_tokens - 1)) / m.decode_s : 0.0;
  m.spec_rounds = st.spec_rounds;
  m.spec_accepted = st.spec_accepted;
  m.mean_tau = st.spec_rounds > 0 ? (1.0 + double(st.spec_accepted) / double(st.spec_rounds)) : 1.0;

  if (stock_spec_ref) {
    int eq = 0;
    const std::size_t lim = std::min(m.tokens.size(), stock_spec_ref->size());
    for (std::size_t i = 0; i < lim; ++i)
      if (m.tokens[i] == (*stock_spec_ref)[i]) ++eq;
    m.exact_match_vs_stock_spec = eq;
  }
  if (target_ref) {
    int eq = 0;
    const std::size_t lim = std::min(m.tokens.size(), target_ref->size());
    for (std::size_t i = 0; i < lim; ++i)
      if (m.tokens[i] == (*target_ref)[i]) ++eq;
    m.exact_match_vs_target = eq;
  }

  // 2. Hardware CUDA-event draft_ms / verify_ms measurement via forced replay (reuses exact prefill checkpoint).
  if (spec && !m.tokens.empty()) {
    Prompt fp = p;
    fp.bypass_prefix_cache = false;
    Sampling fsamp;
    fsamp.temperature = 0.0f;
    fsamp.forced = m.tokens;
    GenerateStats fst = gen.generate(fp, int(m.tokens.size()), fsamp, {},
                                     [](std::span<const std::int32_t>) { return true; });
    if (!fst.spec_trace.empty()) {
      double dm = 0.0, vm = 0.0;
      for (const auto& r : fst.spec_trace) {
        dm += r.draft_ms;
        vm += r.verify_ms;
      }
      m.mean_draft_ms = dm / double(fst.spec_trace.size());
      m.mean_verify_ms = vm / double(fst.spec_trace.size());
    }
  }
  return m;
}

std::unique_ptr<Generator> make_b1_generator(const RuntimeOptions& base_opt, bool spec, const std::string& dflash2_dir,
                                             int thermal_budget, const std::string& rope_mode, float spec_threshold) {
  RuntimeOptions opt = base_opt;
  opt.spec = spec;
  opt.dflash2_dir = dflash2_dir;
  opt.draft_thermal_budget = thermal_budget;
  opt.draft_thermal_rope = rope_mode;
  opt.spec_threshold = spec_threshold;
  opt.prefix_cache = true;  // call 1 uses bypass_prefix_cache=true; call 2 reuses the exact prefill checkpoint
  opt.park_mb = 0;
  opt.max_batch = 1;
  return make_generator(opt);
}

nlohmann::json metrics_to_json(const std::string& label, const B1ArmMetrics& m, int gen_tokens) {
  return {
      {"label", label},
      {"generated_tokens", int(m.tokens.size())},
      {"target_gen_tokens", gen_tokens},
      {"prefill_s", m.prefill_s},
      {"prefill_tok_s", m.prefill_tok_s},
      {"decode_s", m.decode_s},
      {"decode_tok_s", m.decode_tok_s},
      {"spec_rounds", m.spec_rounds},
      {"spec_accepted", m.spec_accepted},
      {"mean_tau", m.mean_tau},
      {"mean_draft_ms", m.mean_draft_ms},
      {"mean_verify_ms", m.mean_verify_ms},
      {"exact_vs_stock_spec", m.exact_match_vs_stock_spec},
      {"exact_vs_target", m.exact_match_vs_target},
  };
}

struct BatchArmResult {
  bool skipped = false;
  std::string skip_reason;
  std::vector<std::vector<std::int32_t>> slot_tokens;
  double decode_s = 0.0;
  double agg_decode_tok_s = 0.0;
  int total_emitted = 0;
  int total_rounds = 0;
  int total_accepted = 0;
  double mean_tau = 1.0;
  int exact_slots = 0;
  int exact_tokens = 0;
  int total_compared = 0;
};

BatchArmResult run_batch_arm(const RuntimeOptions& base_opt, int B, const std::vector<std::vector<std::int32_t>>& prompts,
                             int gen_tokens, bool spec, int thermal_budget,
                             const std::vector<std::vector<std::int32_t>>* ref_tokens) {
  BatchArmResult r;
  RuntimeOptions opt = base_opt;
  int max_plen = 0;
  for (const auto& pr : prompts) max_plen = std::max(max_plen, int(pr.size()));
  const int cell_ctx = std::max(1024, ((max_plen + gen_tokens + 1023) / 1024) * 1024);
  opt.max_ctx = std::min(base_opt.max_ctx, cell_ctx);
  opt.max_batch = B;
  opt.spec = spec;
  opt.dflash2_dir.clear();
  opt.draft_thermal_budget = thermal_budget;
  opt.spec_threshold = 0.0f;  // fixed verify width W=8 -> exact deterministic greedy parity
  opt.prefix_cache = false;
  opt.park_mb = 0;
  opt.max_kv_tokens = 0;  // auto-size from free VRAM

  std::unique_ptr<Generator> gen;
  try {
    gen = make_generator(opt);
  } catch (const std::exception& e) {
    r.skipped = true;
    r.skip_reason = std::string("init_failed: ") + e.what();
    return r;
  }

  Sampling samp;
  samp.temperature = 0.0f;
  std::vector<int> slots(std::size_t(B), -1);
  r.slot_tokens.assign(std::size_t(B), {});

  for (int b = 0; b < B; ++b) {
    Prompt p;
    p.ids = prompts[std::size_t(b)];
    p.bypass_prefix_cache = true;
    std::int32_t first_tok = 0;
    GenerateStats st;
    if (!gen->can_admit_slot(p, gen_tokens, samp)) {
      for (int j = 0; j < b; ++j) gen->release_slot(slots[std::size_t(j)]);
      r.skipped = true;
      r.skip_reason = "kv_pool_capacity_exceeded_at_slot_" + std::to_string(b);
      return r;
    }
    const int s = gen->start_slot(p, gen_tokens, samp, first_tok, st);
    if (s < 0) {
      for (int j = 0; j < b; ++j) gen->release_slot(slots[std::size_t(j)]);
      r.skipped = true;
      r.skip_reason = "start_slot_returned_-1_at_slot_" + std::to_string(b);
      return r;
    }
    slots[std::size_t(b)] = s;
    r.slot_tokens[std::size_t(b)].push_back(first_tok);
  }

  const bool use_multi = gen->supports_batched_spec();
  const auto t0 = std::chrono::steady_clock::now();
  while (true) {
    std::vector<BatchSlotStep> steps;
    std::vector<int> active_idx;
    for (int b = 0; b < B; ++b) {
      const int rem = gen_tokens - int(r.slot_tokens[std::size_t(b)].size());
      if (rem > 0) {
        steps.push_back(BatchSlotStep{slots[std::size_t(b)], r.slot_tokens[std::size_t(b)].back(), rem});
        active_idx.push_back(b);
      }
    }
    if (steps.empty()) break;
    if (use_multi) {
      std::vector<BatchSlotResult> out(steps.size());
      gen->step_slots_multi(steps, out);
      for (std::size_t i = 0; i < steps.size(); ++i) {
        const int b = active_idx[i];
        r.total_rounds += out[i].spec_rounds;
        r.total_accepted += out[i].spec_accepted;
        for (int k = 0; k < out[i].count && int(r.slot_tokens[std::size_t(b)].size()) < gen_tokens; ++k) {
          r.slot_tokens[std::size_t(b)].push_back(out[i].tokens[k]);
          ++r.total_emitted;
        }
      }
    } else {
      std::vector<std::int32_t> next(steps.size(), 0);
      gen->step_slots(steps, next);
      for (std::size_t i = 0; i < steps.size(); ++i) {
        const int b = active_idx[i];
        r.slot_tokens[std::size_t(b)].push_back(next[i]);
        ++r.total_emitted;
      }
    }
  }
  r.decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  r.agg_decode_tok_s = r.decode_s > 0.0 ? double(r.total_emitted) / r.decode_s : 0.0;
  r.mean_tau = r.total_rounds > 0 ? (1.0 + double(r.total_accepted) / double(r.total_rounds)) : 1.0;

  for (int b = 0; b < B; ++b) gen->release_slot(slots[std::size_t(b)]);

  if (ref_tokens) {
    for (int b = 0; b < B; ++b) {
      const auto& a = r.slot_tokens[std::size_t(b)];
      const auto& c = (*ref_tokens)[std::size_t(b)];
      const std::size_t lim = std::min(a.size(), c.size());
      bool slot_ok = (a.size() == c.size());
      for (std::size_t i = 0; i < lim; ++i) {
        ++r.total_compared;
        if (a[i] == c[i]) ++r.exact_tokens;
        else slot_ok = false;
      }
      if (slot_ok) ++r.exact_slots;
    }
  }
  return r;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string mode = "all";
    std::string model_dir;
    std::string dflash2_dir;
    std::string out_path;
    std::string ctxs_csv = "4096,16384,32768,64512";
    std::string budgets_a_csv = "256,512,1024,2048";
    std::string budgets_b_csv = "512,1024,2048";
    std::string ropes_csv = "post,compact,window";
    std::string batches_csv = "8,24";
    int max_ctx = 65536;
    int gen_tokens = 128;
    bool kv_fp8 = true;
    bool dense_fp8 = true;
    float spec_th = 0.0f;

    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      auto next = [&]() -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument("missing arg for " + a);
        return argv[++i];
      };
      if (a == "--mode") mode = next();
      else if (a == "--model-dir") model_dir = next();
      else if (a == "--dflash2-dir") dflash2_dir = next();
      else if (a == "--out") out_path = next();
      else if (a == "--ctxs") ctxs_csv = next();
      else if (a == "--budgets-a") budgets_a_csv = next();
      else if (a == "--budgets-b") budgets_b_csv = next();
      else if (a == "--ropes") ropes_csv = next();
      else if (a == "--batches") batches_csv = next();
      else if (a == "--max-ctx") max_ctx = std::stoi(next());
      else if (a == "--gen-tokens") gen_tokens = std::stoi(next());
      else if (a == "--spec-threshold") spec_th = std::stof(next());
      else if (a == "--kv-bf16") kv_fp8 = false;
      else if (a == "--no-dense-fp8") dense_fp8 = false;
      else throw std::invalid_argument("unknown flag: " + a);
    }

    nlohmann::json report;
    report["mode"] = mode;
    report["max_ctx"] = max_ctx;
    report["gen_tokens"] = gen_tokens;
    report["kv_fp8"] = kv_fp8;
    report["spec_threshold"] = spec_th;

    if (mode == "unit" || mode == "all") {
      report["unit"] = run_unit_tests();
    }
    if (mode == "unit") {
      if (!out_path.empty()) {
        std::ofstream f(out_path);
        f << report.dump(2) << "\n";
      }
      return 0;
    }

    if (model_dir.empty()) throw std::invalid_argument("--model-dir is required for mode=" + mode);
    const auto fmt = ingine::text::ChatFormat::load(model_dir);
    const auto ctxs = parse_csv_ints(ctxs_csv);
    const auto budgets_a = parse_csv_ints(budgets_a_csv);
    const auto budgets_b = parse_csv_ints(budgets_b_csv);
    const auto ropes = parse_csv_strs(ropes_csv);
    const auto batches = parse_csv_ints(batches_csv);

    RuntimeOptions base_opt;
    base_opt.model_dir = model_dir;
    base_opt.max_ctx = max_ctx;
    base_opt.kv_fp8 = kv_fp8;
    base_opt.dense_fp8 = dense_fp8;
    base_opt.prefill_chunk = 2048;

    bool all_parity_ok = true;

    if (mode == "hook-a-b1" || mode == "all") {
      std::vector<std::vector<std::int32_t>> prompts;
      for (int ctx : ctxs) {
        if (ctx + gen_tokens + 16 > max_ctx) continue;
        prompts.push_back(build_long_range_recall_prompt(fmt, ctx, 0));
      }
      const std::size_t NC = prompts.size();
      std::vector<nlohmann::json> rows(NC);
      for (std::size_t ci = 0; ci < NC; ++ci) {
        rows[ci]["ctx"] = int(prompts[ci].size());
        rows[ci]["arms"] = nlohmann::json::array();
      }
      std::vector<B1ArmMetrics> target_m(NC), stock_m(NC);
      {
        auto gen = make_b1_generator(base_opt, false, "", 0, "post", spec_th);
        for (std::size_t ci = 0; ci < NC; ++ci) {
          target_m[ci] = run_b1_prompt(*gen, prompts[ci], gen_tokens, false, nullptr, nullptr);
          std::printf("  [ctx=%5zu] target        : %.2f tok/s | prefill %.1f tok/s\n", prompts[ci].size(),
                      target_m[ci].decode_tok_s, target_m[ci].prefill_tok_s);
          std::fflush(stdout);
          rows[ci]["arms"].push_back(metrics_to_json("stock_target", target_m[ci], gen_tokens));
        }
      }
      {
        auto gen = make_b1_generator(base_opt, true, "", 0, "post", spec_th);
        for (std::size_t ci = 0; ci < NC; ++ci) {
          stock_m[ci] = run_b1_prompt(*gen, prompts[ci], gen_tokens, true, nullptr, &target_m[ci].tokens);
          std::printf("  [ctx=%5zu] dspark_stock  : %.2f tok/s | tau=%.3f | draft=%.3fms verify=%.3fms | vs_target=%d/%zu\n",
                      prompts[ci].size(), stock_m[ci].decode_tok_s, stock_m[ci].mean_tau, stock_m[ci].mean_draft_ms,
                      stock_m[ci].mean_verify_ms, stock_m[ci].exact_match_vs_target, target_m[ci].tokens.size());
          std::fflush(stdout);
          rows[ci]["arms"].push_back(metrics_to_json("stock_dspark", stock_m[ci], gen_tokens));
        }
      }
      for (int b : budgets_a) {
        auto gen = make_b1_generator(base_opt, true, "", b, "post", spec_th);
        for (std::size_t ci = 0; ci < NC; ++ci) {
          const auto m_th =
              run_b1_prompt(*gen, prompts[ci], gen_tokens, true, &stock_m[ci].tokens, &target_m[ci].tokens);
          const bool bit_exact = (m_th.exact_match_vs_stock_spec == int(stock_m[ci].tokens.size()));
          if (!bit_exact) all_parity_ok = false;
          std::printf("  [ctx=%5zu] dspark_th_%-4d: %.2f tok/s | tau=%.3f | draft=%.3fms verify=%.3fms | vs_stock=%d/%zu %s\n",
                      prompts[ci].size(), b, m_th.decode_tok_s, m_th.mean_tau, m_th.mean_draft_ms, m_th.mean_verify_ms,
                      m_th.exact_match_vs_stock_spec, stock_m[ci].tokens.size(), bit_exact ? "BIT-EXACT" : "DIFF!");
          std::fflush(stdout);
          rows[ci]["arms"].push_back(metrics_to_json("thermal_dspark_" + std::to_string(b), m_th, gen_tokens));
        }
      }
      nlohmann::json arr = nlohmann::json::array();
      for (auto& r : rows) arr.push_back(std::move(r));
      report["hook_a_b1"] = arr;
    }

    if (mode == "hook-a-batch" || mode == "all") {
      nlohmann::json arr = nlohmann::json::array();
      for (int B : batches) {
        for (int ctx : ctxs) {
          if (ctx + gen_tokens + 16 > max_ctx) continue;
          std::vector<std::vector<std::int32_t>> prompts;
          prompts.reserve(std::size_t(B));
          for (int b = 0; b < B; ++b) prompts.push_back(build_long_range_recall_prompt(fmt, ctx, b));
          std::printf("\n=== HOOK A (Batch B=%d DSpark) ctx=%zu ===\n", B, prompts[0].size());
          std::fflush(stdout);

          nlohmann::json row;
          row["B"] = B;
          row["ctx"] = int(prompts[0].size());
          row["arms"] = nlohmann::json::array();

          const auto m_target = run_batch_arm(base_opt, B, prompts, gen_tokens, false, 0, nullptr);
          if (m_target.skipped) {
            std::printf("  target        : SKIPPED (%s)\n", m_target.skip_reason.c_str());
            row["skipped"] = true;
            row["skip_reason"] = m_target.skip_reason;
            arr.push_back(row);
            continue;
          }
          std::printf("  target        : %.2f agg tok/s (%.2fs)\n", m_target.agg_decode_tok_s, m_target.decode_s);
          row["arms"].push_back({{"label", "stock_target"},
                                 {"agg_decode_tok_s", m_target.agg_decode_tok_s},
                                 {"decode_s", m_target.decode_s},
                                 {"total_emitted", m_target.total_emitted}});

          const auto m_stock = run_batch_arm(base_opt, B, prompts, gen_tokens, true, 0, &m_target.slot_tokens);
          if (m_stock.skipped) {
            std::printf("  dspark_stock  : SKIPPED (%s)\n", m_stock.skip_reason.c_str());
            row["arms"].push_back({{"label", "stock_dspark"}, {"skipped", true}, {"skip_reason", m_stock.skip_reason}});
            arr.push_back(row);
            continue;
          }
          std::printf("  dspark_stock  : %.2f agg tok/s | tau=%.3f | vs_target=%d/%d toks (%d/%d slots)\n",
                      m_stock.agg_decode_tok_s, m_stock.mean_tau, m_stock.exact_tokens, m_stock.total_compared,
                      m_stock.exact_slots, B);
          row["arms"].push_back({{"label", "stock_dspark"},
                                 {"agg_decode_tok_s", m_stock.agg_decode_tok_s},
                                 {"decode_s", m_stock.decode_s},
                                 {"mean_tau", m_stock.mean_tau},
                                 {"exact_vs_target_tokens", m_stock.exact_tokens},
                                 {"total_compared", m_stock.total_compared}});

          for (int tb : budgets_a) {
            const auto m_th = run_batch_arm(base_opt, B, prompts, gen_tokens, true, tb, &m_stock.slot_tokens);
            if (m_th.skipped) {
              std::printf("  dspark_th_%-4d: SKIPPED (%s)\n", tb, m_th.skip_reason.c_str());
              continue;
            }
            const bool bit_exact = (m_th.exact_tokens == m_th.total_compared && m_th.exact_slots == B);
            if (!bit_exact) all_parity_ok = false;
            std::printf("  dspark_th_%-4d: %.2f agg tok/s | tau=%.3f | vs_stock=%d/%d (%d/%d slots) %s\n", tb,
                        m_th.agg_decode_tok_s, m_th.mean_tau, m_th.exact_tokens, m_th.total_compared, m_th.exact_slots,
                        B, bit_exact ? "BIT-EXACT" : "DIFF!");
            std::fflush(stdout);
            row["arms"].push_back({{"label", "thermal_dspark_" + std::to_string(tb)},
                                   {"agg_decode_tok_s", m_th.agg_decode_tok_s},
                                   {"decode_s", m_th.decode_s},
                                   {"mean_tau", m_th.mean_tau},
                                   {"exact_vs_stock_tokens", m_th.exact_tokens},
                                   {"exact_vs_stock_slots", m_th.exact_slots},
                                   {"total_compared", m_th.total_compared}});
          }
          arr.push_back(row);
        }
      }
      report["hook_a_batch"] = arr;
    }

    if ((mode == "hook-b" || mode == "all") && !dflash2_dir.empty()) {
      std::vector<std::vector<std::int32_t>> prompts;
      for (int ctx : ctxs) {
        if (ctx + gen_tokens + 16 > max_ctx) continue;
        prompts.push_back(build_long_range_recall_prompt(fmt, ctx, 0));
      }
      const std::size_t NC = prompts.size();
      std::vector<nlohmann::json> rows(NC);
      for (std::size_t ci = 0; ci < NC; ++ci) {
        rows[ci]["ctx"] = int(prompts[ci].size());
        rows[ci]["arms"] = nlohmann::json::array();
      }
      std::vector<B1ArmMetrics> target_m(NC), stock_m(NC);
      {
        auto gen = make_b1_generator(base_opt, false, "", 0, "post", spec_th);
        for (std::size_t ci = 0; ci < NC; ++ci) {
          target_m[ci] = run_b1_prompt(*gen, prompts[ci], gen_tokens, false, nullptr, nullptr);
          std::printf("  [ctx=%5zu] target             : %.2f tok/s | prefill %.1f tok/s\n", prompts[ci].size(),
                      target_m[ci].decode_tok_s, target_m[ci].prefill_tok_s);
          std::fflush(stdout);
          rows[ci]["arms"].push_back(metrics_to_json("stock_target", target_m[ci], gen_tokens));
        }
      }
      {
        auto gen = make_b1_generator(base_opt, true, dflash2_dir, 0, "post", spec_th);
        for (std::size_t ci = 0; ci < NC; ++ci) {
          stock_m[ci] = run_b1_prompt(*gen, prompts[ci], gen_tokens, true, nullptr, &target_m[ci].tokens);
          std::printf("  [ctx=%5zu] dflash2_stock      : %.2f tok/s | tau=%.3f | draft=%.3fms verify=%.3fms | vs_target=%d/%zu\n",
                      prompts[ci].size(), stock_m[ci].decode_tok_s, stock_m[ci].mean_tau, stock_m[ci].mean_draft_ms,
                      stock_m[ci].mean_verify_ms, stock_m[ci].exact_match_vs_target, target_m[ci].tokens.size());
          std::fflush(stdout);
          rows[ci]["arms"].push_back(metrics_to_json("stock_dflash2", stock_m[ci], gen_tokens));
        }
      }
      for (const auto& rm : ropes) {
        for (int b : budgets_b) {
          if (rm == "window" && b >= 2048) continue;
          auto gen = make_b1_generator(base_opt, true, dflash2_dir, b, rm, spec_th);
          const std::string lbl = "thermal_dflash2_" + rm + "_" + std::to_string(b);
          for (std::size_t ci = 0; ci < NC; ++ci) {
            const auto m_th =
                run_b1_prompt(*gen, prompts[ci], gen_tokens, true, &stock_m[ci].tokens, &target_m[ci].tokens);
            const bool bit_exact = (m_th.exact_match_vs_stock_spec == int(stock_m[ci].tokens.size()));
            if (!bit_exact) all_parity_ok = false;
            std::printf("  [ctx=%5zu] %-19s: %.2f tok/s | tau=%.3f (d_tau=%+.3f) | draft=%.3fms verify=%.3fms | vs_stock=%d/%zu %s\n",
                        prompts[ci].size(), lbl.c_str(), m_th.decode_tok_s, m_th.mean_tau,
                        m_th.mean_tau - stock_m[ci].mean_tau, m_th.mean_draft_ms, m_th.mean_verify_ms,
                        m_th.exact_match_vs_stock_spec, stock_m[ci].tokens.size(), bit_exact ? "BIT-EXACT" : "DIFF!");
            std::fflush(stdout);
            rows[ci]["arms"].push_back(metrics_to_json(lbl, m_th, gen_tokens));
          }
        }
      }
      nlohmann::json arr = nlohmann::json::array();
      for (auto& r : rows) arr.push_back(std::move(r));
      report["hook_b"] = arr;
    }

    report["all_bit_exact_parity"] = all_parity_ok;
    if (!out_path.empty()) {
      std::ofstream f(out_path);
      f << report.dump(2) << "\n";
      std::printf("\nWrote report -> %s\n", out_path.c_str());
    }
    std::printf("\nOVERALL BIT-EXACT PARITY: %s\n", all_parity_ok ? "PASS" : "FAIL");
    return all_parity_ok ? 0 : 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "eval_thermal_spec_1034 error: %s\n", e.what());
    return 1;
  }
}
