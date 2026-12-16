// Real CUDA GPU verification suite for Paged Experts + Next-Layer Pre-Copy + Paper 2 Warm Residency (#815):
//   1. GPU vs CPU bit-exact kernel oracle over 2,000 steps (decide + precopy_plan SigmoidBias/Softmax + UVA gather)
//   2. CUDA-graph capture + 250-step multi-replay with concurrent side-stream pre-copy + intentional 300k-cycle
//      GPU side_sleep between plan and copy (verifies zero slot-clobber race and byte-exact slot payloads)
//   3. End-to-end 24-layer 128-expert synthetic NVFP4 Runtime decode (CUDA-graph replayed + 200k-cycle side_sleep)
//      and multi-token prefill parity: exact 0.0 max abs logit diff vs unpaged Runtime + byte-for-byte
//      verify_all_slots_match_host (real mixed ATLAS2/ATLAS3/NVFP4 parity is verified in eval_paged_experts_815)
//   4. Fail-closed guard & bounds/alignment tests: --spec / --dflash2-dir rejection, non-Inkling make_generator
//      rejection across all 5 families, prepare_decode_slice bounds checks, and unaligned H predict_logits fallback.
#include "common/test_util.h"
#include "core/device.h"
#include "core/gpu_compat.h"
#include "core/host_memory.h"
#include "ingine/generator.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/moe.h"
#include "kernels/moe/paged_experts.h"
#include "model/paged_expert_cache.h"
#include "model/paged_expert_policy.h"
#include "model/prefill.h"
#include "model/runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace ingine;
using namespace ingine::model;
namespace moe = ingine::kernels::moe;
using ingine::test::bf16_to_float;
using ingine::test::float_to_bf16;
using ingine::test::Rng;

namespace {

#define CHECK(cond)                                                                                   \
  do {                                                                                                \
    if (!(cond)) {                                                                                    \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                            \
      std::exit(1);                                                                                   \
    }                                                                                                 \
  } while (0)

// ----------------------------------------------------------------------------------------------- Test 1: Kernel Oracle
void test_gpu_kernel_oracle_and_uva_gather() {
  cudaStream_t stream = nullptr;
  INGINE_TEST_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

  const int E = 128, K = 24, T = 8, top_k = 8;
  // 3 paged tensors exercising 16-byte (float4), 4-byte (int32/float), and 2-byte (int16) copy paths!
  const std::size_t rb0 = 4096;  // 16-byte aligned
  const std::size_t rb1 = 4;     // 4-byte scalar factor
  const std::size_t rb2 = 6;     // 2-byte aligned non-multiple-of-4
  const std::size_t host_bytes = 256 + E * rb0 + 256 + E * rb1 + 256 + E * rb2;

  HostRegion host_reg(host_bytes);
  host_reg.register_with_cuda();
  CHECK(host_reg.registered() && host_reg.device_ptr() != nullptr);
  auto* hb = reinterpret_cast<std::uint8_t*>(host_reg.data());
  const std::size_t off0 = 0;
  const std::size_t off1 = (E * rb0 + 255) / 256 * 256;
  const std::size_t off2 = (off1 + E * rb1 + 255) / 256 * 256;

  // Fill every expert with unique deterministic byte patterns.
  for (int e = 0; e < E; ++e) {
    for (std::size_t i = 0; i < rb0; ++i) hb[off0 + e * rb0 + i] = std::uint8_t((e * 131 + i * 17 + 7) & 0xffu);
    const std::uint32_t fv = 0x3f000000u + static_cast<std::uint32_t>(e * 997);
    std::memcpy(hb + off1 + e * rb1, &fv, 4);
    for (std::size_t i = 0; i < rb2; ++i) hb[off2 + e * rb2 + i] = std::uint8_t((e * 53 + i * 29 + 3) & 0xffu);
  }

  DeviceBuffer g0(K * rb0), g1(K * rb1), g2(K * rb2);
  moe::PagedTensorTable tbl{};
  tbl.count = 3;
  const auto huva = reinterpret_cast<std::uint64_t>(host_reg.device_ptr());
  tbl.host_ptrs[0] = huva + off0; tbl.gpu_ptrs[0] = reinterpret_cast<std::uint64_t>(g0.p); tbl.row_bytes[0] = rb0;
  tbl.host_ptrs[1] = huva + off1; tbl.gpu_ptrs[1] = reinterpret_cast<std::uint64_t>(g1.p); tbl.row_bytes[1] = rb1;
  tbl.host_ptrs[2] = huva + off2; tbl.gpu_ptrs[2] = reinterpret_cast<std::uint64_t>(g2.p); tbl.row_bytes[2] = rb2;

  DeviceBuffer d_topk(T * 4), d_step(8), d_se(K * 4), d_es(E * 4), d_lu(K * 8);
  DeviceBuffer d_src(K * 4), d_dst(K * 4), d_cnt(4), d_run(T * 4), d_stats(3 * 8);
  DeviceBuffer d_logits(E * 4), d_bias(E * 4), d_last(K * 4), d_stamp(8), d_pcounts(4 * 8);

  std::mt19937 rng(81501u);
  std::normal_distribution<float> nd(0.0f, 1.4f);
  std::vector<float> h_bias(E);
  for (int e = 0; e < E; ++e) h_bias[e] = 0.25f * nd(rng);
  d_bias.copy_from_host(h_bias.data(), E * 4);

  for (int mode_i = 0; mode_i < 2; ++mode_i) {
    const PagedRoutingMode mode = (mode_i == 0) ? PagedRoutingMode::SigmoidBias : PagedRoutingMode::Softmax;
    std::vector<float> zs(E, 0.0f);
    const auto init = plan_initial_residency(zs, E, K, false);
    PagedResidencyModel ref(E, K);
    ref.seed(init);

    d_step.copy_from_host(&init.initial_step, 8);
    d_se.copy_from_host(init.slot_expert.data(), K * 4);
    d_es.copy_from_host(init.expert_slot.data(), E * 4);
    d_lu.copy_from_host(init.slot_lastuse.data(), K * 8);
    std::vector<std::int32_t> neg1(K, -1);
    d_last.copy_from_host(neg1.data(), K * 4);
    d_stamp.copy_from_host(&init.initial_step, 8);
    d_stats.fill(0);
    d_pcounts.fill(0);
    // Initial gather
    std::vector<std::int32_t> dst0(K);
    std::iota(dst0.begin(), dst0.end(), 0);
    d_src.copy_from_host(init.slot_expert.data(), K * 4);
    d_dst.copy_from_host(dst0.data(), K * 4);
    d_cnt.copy_from_host(&K, 4);
    INGINE_TEST_CUDA(cudaDeviceSynchronize());
    moe::paged_experts_gather(tbl, static_cast<const std::int32_t*>(d_src.p),
                              static_cast<const std::int32_t*>(d_dst.p), static_cast<const std::int32_t*>(d_cnt.p), 32,
                              stream);

    for (int step = 0; step < 1000; ++step) {
      std::vector<float> h_logits(E);
      for (int e = 0; e < E; ++e) h_logits[e] = nd(rng);
      INGINE_TEST_CUDA(cudaMemcpyAsync(d_logits.p, h_logits.data(), E * 4, cudaMemcpyHostToDevice, stream));

      const auto r_pre = ref.precopy_plan(h_logits, &h_bias, mode, top_k, 0.0f, 3);
      moe::paged_experts_precopy_plan(
          static_cast<const float*>(d_logits.p), static_cast<const float*>(d_bias.p), mode_i, top_k, 0.0f, 3, E, K,
          static_cast<const std::int64_t*>(d_step.p), static_cast<std::int32_t*>(d_se.p),
          static_cast<std::int32_t*>(d_es.p), static_cast<std::int64_t*>(d_lu.p), static_cast<std::int32_t*>(d_src.p),
          static_cast<std::int32_t*>(d_dst.p), static_cast<std::int32_t*>(d_cnt.p),
          static_cast<std::int32_t*>(d_last.p), static_cast<std::int64_t*>(d_stamp.p),
          static_cast<std::uint64_t*>(d_pcounts.p), stream);
      moe::paged_experts_gather(tbl, static_cast<const std::int32_t*>(d_src.p),
                                static_cast<const std::int32_t*>(d_dst.p), static_cast<const std::int32_t*>(d_cnt.p),
                                16, stream);

      std::vector<int> pool(E);
      std::iota(pool.begin(), pool.end(), 0);
      std::shuffle(pool.begin(), pool.end(), rng);
      std::vector<std::int32_t> h_topk(pool.begin(), pool.begin() + T);
      INGINE_TEST_CUDA(cudaMemcpyAsync(d_topk.p, h_topk.data(), T * 4, cudaMemcpyHostToDevice, stream));

      const auto r_dec = ref.decide(h_topk);
      moe::paged_experts_decide(
          static_cast<const std::int32_t*>(d_topk.p), T, E, K, static_cast<std::int64_t*>(d_step.p),
          static_cast<std::int32_t*>(d_se.p), static_cast<std::int32_t*>(d_es.p),
          static_cast<std::int64_t*>(d_lu.p), static_cast<std::int32_t*>(d_src.p),
          static_cast<std::int32_t*>(d_dst.p), static_cast<std::int32_t*>(d_cnt.p),
          static_cast<std::int32_t*>(d_run.p), static_cast<std::uint64_t*>(d_stats.p), stream);
      moe::paged_experts_gather(tbl, static_cast<const std::int32_t*>(d_src.p),
                                static_cast<const std::int32_t*>(d_dst.p), static_cast<const std::int32_t*>(d_cnt.p),
                                64, stream);

      if ((step % 100) == 99) {
        INGINE_TEST_CUDA(cudaStreamSynchronize(stream));
        std::vector<std::int32_t> g_se(K), g_es(E), g_run(T);
        std::vector<std::int64_t> g_lu(K);
        std::int64_t g_step = 0;
        std::uint64_t g_st[3]{}, g_pc[4]{};
        d_se.copy_to_host(g_se.data(), K * 4);
        d_es.copy_to_host(g_es.data(), E * 4);
        d_lu.copy_to_host(g_lu.data(), K * 8);
        d_run.copy_to_host(g_run.data(), T * 4);
        d_step.copy_to_host(&g_step, 8);
        d_stats.copy_to_host(g_st, sizeof(g_st));
        d_pcounts.copy_to_host(g_pc, sizeof(g_pc));

        CHECK(g_step == ref.step());
        CHECK(g_se == ref.slot_expert());
        CHECK(g_es == ref.expert_slot());
        CHECK(g_lu == ref.slot_lastuse());
        CHECK(g_run == r_dec.run_ids);
        CHECK(g_st[0] == ref.hits() && g_st[1] == ref.misses() && g_st[2] == ref.demand_copies());
        for (int c = 0; c < 4; ++c) CHECK(g_pc[c] == ref.precopy_counts()[std::size_t(c)]);

        // Verify byte-for-byte slot payloads across all 3 tensors (16B, 4B, 2B copy paths).
        std::vector<std::uint8_t> b0(K * rb0), b1(K * rb1), b2(K * rb2);
        g0.copy_to_host(b0.data(), b0.size());
        g1.copy_to_host(b1.data(), b1.size());
        g2.copy_to_host(b2.data(), b2.size());
        for (int s = 0; s < K; ++s) {
          const int e = g_se[s];
          CHECK(e >= 0 && e < E);
          CHECK(std::memcmp(b0.data() + s * rb0, hb + off0 + e * rb0, rb0) == 0);
          CHECK(std::memcmp(b1.data() + s * rb1, hb + off1 + e * rb1, rb1) == 0);
          CHECK(std::memcmp(b2.data() + s * rb2, hb + off2 + e * rb2, rb2) == 0);
        }
      }
      (void)r_pre;
    }
  }
  INGINE_TEST_CUDA(cudaStreamDestroy(stream));
  std::printf("[PASS] test_gpu_kernel_oracle_and_uva_gather (2,000 GPU steps bit-exact vs CPU oracle + byte-exact 16B/4B/2B gather)\n");
}

// ------------------------------------------------------------------------- Test 2: CUDA Graph + Concurrent Side-Sleep
void test_cuda_graph_concurrent_precopy_race_free() {
  cudaStream_t main_s = nullptr, side_s = nullptr;
  cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
  INGINE_TEST_CUDA(cudaStreamCreateWithFlags(&main_s, cudaStreamNonBlocking));
  INGINE_TEST_CUDA(cudaStreamCreateWithFlags(&side_s, cudaStreamNonBlocking));
  INGINE_TEST_CUDA(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
  INGINE_TEST_CUDA(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));

  const int E = 128, K = 16, T = 8, top_k = 8;
  const std::size_t rb = 8192;
  HostRegion host_reg(E * rb);
  host_reg.register_with_cuda();
  auto* hb = reinterpret_cast<std::uint8_t*>(host_reg.data());
  for (int e = 0; e < E; ++e) {
    for (std::size_t i = 0; i < rb; ++i) hb[e * rb + i] = std::uint8_t((e * 73 + i * 19 + 11) & 0xffu);
  }

  // Two distinct layers (L0, L1): visit 0 runs L0 & forks pre-copy into L1 with 300k-cycle GPU spin;
  // visit 1 joins L1 pre-copy before deciding & gathering L1 — all captured in ONE CUDA graph!
  DeviceBuffer g_l0(K * rb), g_l1(K * rb);
  auto make_tbl = [&](void* gp) {
    moe::PagedTensorTable t{};
    t.count = 1;
    t.host_ptrs[0] = reinterpret_cast<std::uint64_t>(host_reg.device_ptr());
    t.gpu_ptrs[0] = reinterpret_cast<std::uint64_t>(gp);
    t.row_bytes[0] = rb;
    return t;
  };
  const auto tbl0 = make_tbl(g_l0.p), tbl1 = make_tbl(g_l1.p);

  struct LDev {
    DeviceBuffer step{8}, se{K * 4}, es{E * 4}, lu{K * 8}, src{K * 4}, dst{K * 4}, cnt{4}, run{T * 4};
    DeviceBuffer psrc{K * 4}, pdst{K * 4}, pcnt{4}, plast{K * 4}, pstamp{8}, pcounts{4 * 8};
  } l0, l1;
  DeviceBuffer d_topk0(T * 4), d_topk1(T * 4), d_logits1(E * 4), d_bias1(E * 4);
  d_bias1.fill(0);

  auto init_layer = [&](LDev& ld, const moe::PagedTensorTable& tbl) {
    std::vector<float> z(E, 0.0f);
    const auto ini = plan_initial_residency(z, E, K, false);
    ld.step.copy_from_host(&ini.initial_step, 8);
    ld.se.copy_from_host(ini.slot_expert.data(), K * 4);
    ld.es.copy_from_host(ini.expert_slot.data(), E * 4);
    ld.lu.copy_from_host(ini.slot_lastuse.data(), K * 8);
    std::vector<std::int32_t> neg1(K, -1), dst0(K);
    std::iota(dst0.begin(), dst0.end(), 0);
    ld.plast.copy_from_host(neg1.data(), K * 4);
    ld.pstamp.copy_from_host(&ini.initial_step, 8);
    ld.pcounts.fill(0);
    ld.src.copy_from_host(ini.slot_expert.data(), K * 4);
    ld.dst.copy_from_host(dst0.data(), K * 4);
    ld.cnt.copy_from_host(&K, 4);
    INGINE_TEST_CUDA(cudaDeviceSynchronize());
    moe::paged_experts_gather(tbl, static_cast<const std::int32_t*>(ld.src.p),
                              static_cast<const std::int32_t*>(ld.dst.p), static_cast<const std::int32_t*>(ld.cnt.p),
                              32, main_s);
  };
  init_layer(l0, tbl0);
  init_layer(l1, tbl1);
  INGINE_TEST_CUDA(cudaStreamSynchronize(main_s));

  // Capture fork + side-stream precopy_plan + 300k-cycle sleep + narrow gather + join inside one CUDA graph!
  cudaGraph_t graph = nullptr;
  INGINE_TEST_CUDA(cudaStreamBeginCapture(main_s, cudaStreamCaptureModeThreadLocal));
  moe::paged_experts_decide(static_cast<const std::int32_t*>(d_topk0.p), T, E, K, static_cast<std::int64_t*>(l0.step.p),
                            static_cast<std::int32_t*>(l0.se.p), static_cast<std::int32_t*>(l0.es.p),
                            static_cast<std::int64_t*>(l0.lu.p), static_cast<std::int32_t*>(l0.src.p),
                            static_cast<std::int32_t*>(l0.dst.p), static_cast<std::int32_t*>(l0.cnt.p),
                            static_cast<std::int32_t*>(l0.run.p), nullptr, main_s);
  moe::paged_experts_gather(tbl0, static_cast<const std::int32_t*>(l0.src.p), static_cast<const std::int32_t*>(l0.dst.p),
                            static_cast<const std::int32_t*>(l0.cnt.p), 32, main_s);
  INGINE_TEST_CUDA(cudaEventRecord(ev_fork, main_s));
  INGINE_TEST_CUDA(cudaStreamWaitEvent(side_s, ev_fork, 0));
  moe::paged_experts_precopy_plan(
      static_cast<const float*>(d_logits1.p), static_cast<const float*>(d_bias1.p), 0, top_k, 0.0f, 3, E, K,
      static_cast<const std::int64_t*>(l1.step.p), static_cast<std::int32_t*>(l1.se.p),
      static_cast<std::int32_t*>(l1.es.p), static_cast<std::int64_t*>(l1.lu.p), static_cast<std::int32_t*>(l1.psrc.p),
      static_cast<std::int32_t*>(l1.pdst.p), static_cast<std::int32_t*>(l1.pcnt.p),
      static_cast<std::int32_t*>(l1.plast.p), static_cast<std::int64_t*>(l1.pstamp.p),
      static_cast<std::uint64_t*>(l1.pcounts.p), side_s);
  moe::paged_experts_sleep_cycles(300000ull, side_s);  // deliberate spin between plan and copy!
  moe::paged_experts_gather(tbl1, static_cast<const std::int32_t*>(l1.psrc.p),
                            static_cast<const std::int32_t*>(l1.pdst.p), static_cast<const std::int32_t*>(l1.pcnt.p),
                            16, side_s);
  INGINE_TEST_CUDA(cudaEventRecord(ev_join, side_s));
  INGINE_TEST_CUDA(cudaStreamWaitEvent(main_s, ev_join, 0));
  moe::paged_experts_decide(static_cast<const std::int32_t*>(d_topk1.p), T, E, K, static_cast<std::int64_t*>(l1.step.p),
                            static_cast<std::int32_t*>(l1.se.p), static_cast<std::int32_t*>(l1.es.p),
                            static_cast<std::int64_t*>(l1.lu.p), static_cast<std::int32_t*>(l1.src.p),
                            static_cast<std::int32_t*>(l1.dst.p), static_cast<std::int32_t*>(l1.cnt.p),
                            static_cast<std::int32_t*>(l1.run.p), nullptr, main_s);
  moe::paged_experts_gather(tbl1, static_cast<const std::int32_t*>(l1.src.p), static_cast<const std::int32_t*>(l1.dst.p),
                            static_cast<const std::int32_t*>(l1.cnt.p), 32, main_s);
  INGINE_TEST_CUDA(cudaStreamEndCapture(main_s, &graph));
  cudaGraphExec_t exec = nullptr;
  INGINE_TEST_CUDA(cudaGraphInstantiate(&exec, graph, 0));
  INGINE_TEST_CUDA(cudaGraphDestroy(graph));

  std::mt19937 rng(81502u);
  std::normal_distribution<float> nd(0.0f, 1.5f);
  std::vector<float> z(E, 0.0f);
  PagedResidencyModel ref1(E, K);
  ref1.seed(plan_initial_residency(z, E, K, false));
  std::vector<float> zb(E, 0.0f);

  // Replay graph 250 times with zero host sync inside graph!
  for (int st = 0; st < 250; ++st) {
    std::vector<int> p0(E), p1(E);
    std::iota(p0.begin(), p0.end(), 0);
    std::iota(p1.begin(), p1.end(), 0);
    std::shuffle(p0.begin(), p0.end(), rng);
    std::shuffle(p1.begin(), p1.end(), rng);
    std::vector<std::int32_t> tk0(p0.begin(), p0.begin() + T), tk1(p1.begin(), p1.begin() + T);
    std::vector<float> lg1(E);
    for (int e = 0; e < E; ++e) lg1[e] = nd(rng);
    INGINE_TEST_CUDA(cudaMemcpyAsync(d_topk0.p, tk0.data(), T * 4, cudaMemcpyHostToDevice, main_s));
    INGINE_TEST_CUDA(cudaMemcpyAsync(d_topk1.p, tk1.data(), T * 4, cudaMemcpyHostToDevice, main_s));
    INGINE_TEST_CUDA(cudaMemcpyAsync(d_logits1.p, lg1.data(), E * 4, cudaMemcpyHostToDevice, main_s));
    INGINE_TEST_CUDA(cudaGraphLaunch(exec, main_s));

    (void)ref1.precopy_plan(lg1, &zb, PagedRoutingMode::SigmoidBias, top_k, 0.0f, 3);
    (void)ref1.decide(tk1);
  }
  INGINE_TEST_CUDA(cudaStreamSynchronize(main_s));

  std::vector<std::int32_t> g_se1(K), g_es1(E);
  std::vector<std::uint8_t> buf1(K * rb);
  l1.se.copy_to_host(g_se1.data(), K * 4);
  l1.es.copy_to_host(g_es1.data(), E * 4);
  g_l1.copy_to_host(buf1.data(), buf1.size());
  CHECK(g_se1 == ref1.slot_expert() && g_es1 == ref1.expert_slot());
  for (int s = 0; s < K; ++s) {
    CHECK(std::memcmp(buf1.data() + s * rb, hb + g_se1[s] * rb, rb) == 0);
  }

  INGINE_TEST_CUDA(cudaGraphExecDestroy(exec));
  INGINE_TEST_CUDA(cudaEventDestroy(ev_fork));
  INGINE_TEST_CUDA(cudaEventDestroy(ev_join));
  INGINE_TEST_CUDA(cudaStreamDestroy(main_s));
  INGINE_TEST_CUDA(cudaStreamDestroy(side_s));
  std::printf("[PASS] test_cuda_graph_concurrent_precopy_race_free (250 graph replays + 300k-cycle side_sleep, 0 races)\n");
}

// ------------------------------------------------------------------- Test 3: End-to-End Synthetic Runtime 0.0 Parity
struct SynthGen {
  Rng rng{81577};
  std::vector<DeviceBuffer>& st;
  cudaStream_t stream;

  void* up(const void* host, std::size_t bytes) {
    st.emplace_back(bytes);
    st.back().copy_from_host(host, bytes);
    return st.back().p;
  }
  Tensor f32(std::initializer_list<std::int32_t> shape, double sd, double mean = 0) {
    std::size_t n = 1;
    for (auto d : shape) n *= std::size_t(d);
    std::vector<float> h(n);
    for (auto& x : h) x = float(mean + rng.normal() * sd);
    return rm(up(h.data(), n * 4), DType::FP32, shape);
  }
  Tensor bf16(std::initializer_list<std::int32_t> shape, double sd) {
    std::size_t n = 1;
    for (auto d : shape) n *= std::size_t(d);
    std::vector<ActT> h(n);
    for (auto& x : h) x = float_to_bf16(float(rng.normal() * sd));
    return rm(up(h.data(), n * 2), kActDType, shape);
  }
  Dense fp8(int rows, int cols, double sd) {
    const Tensor b = bf16({rows, cols}, sd);
    st.emplace_back(std::size_t(rows) * cols);
    void* q = st.back().p;
    st.emplace_back(std::size_t(rows) * 4);
    float* s = static_cast<float*>(st.back().p);
    kernels::dense::fp8_rows(static_cast<const ActT*>(b.data), rows, cols, q, s, stream);
    INGINE_TEST_CUDA(cudaStreamSynchronize(stream));
    return Dense{rm(q, DType::FP8_E4M3FN, {rows, cols}), rm(s, DType::FP32, {rows})};
  }
  Tensor bytes(std::initializer_list<std::int32_t> shape, DType dt, int lo, int hi) {
    std::size_t n = 1;
    for (auto d : shape) n *= std::size_t(d);
    std::vector<std::uint8_t> h(n);
    for (auto& x : h) x = std::uint8_t(lo + int(rng.next() % std::uint64_t(hi - lo + 1)));
    return rm(up(h.data(), n), dt, shape);
  }
};

// Full 128-expert synthetic model (shared 128-expert NVFP4 bank across layers = ~573 MB VRAM,
// distinct per-layer routers & biases so routing spans all 128 experts and stresses LRU eviction + pre-copy!).
Weights make_full_128e_synthetic_weights(cudaStream_t stream, std::uint64_t seed) {
  Weights w;
  w.storage.reserve(1024);
  SynthGen g{Rng(seed), w.storage, stream};
  w.dense_fp8 = true;
  Experts shared_ex;
  shared_ex.fmt = ExpertFormat::NVFP4;
  shared_ex.w13_fmt = ExpertFormat::NVFP4;
  shared_ex.w2_fmt = ExpertFormat::NVFP4;
  shared_ex.w13 = g.bytes({EXPERTS, 2 * INTER, HIDDEN / 2}, DType::U8, 0, 255);
  shared_ex.w13_scale = g.bytes({EXPERTS, 2 * INTER, HIDDEN / 16}, DType::FP8_E4M3FN, 0x30, 0x48);
  shared_ex.w2 = g.bytes({EXPERTS, HIDDEN, INTER / 2}, DType::U8, 0, 255);
  shared_ex.w2_scale = g.bytes({EXPERTS, HIDDEN, INTER / 16}, DType::FP8_E4M3FN, 0x30, 0x48);
  shared_ex.w13_factor = g.f32({EXPERTS}, 0.0005, 0.004);
  shared_ex.w2_factor = g.f32({EXPERTS}, 0.0005, 0.004);

  const Dense wproj[2] = {g.fp8(PROJ_ROWS_SLIDING, HIDDEN, 0.02), g.fp8(PROJ_ROWS_FULL, HIDDEN, 0.02)};
  const Dense wo = g.fp8(HIDDEN, HEADS * HEAD_DIM, 0.02);
  const Tensor ones3 = g.f32({3, HIDDEN}, 0.05, 1.0), ones1 = g.f32({1, HIDDEN}, 0.05, 1.0);
  const Tensor q_scale = g.f32({HEADS, HEAD_DIM}, 0.05, 1.0);
  const Tensor r_scale = g.f32({HEADS, D_REL}, 0.05, 1.0);
  const Tensor rel_proj = g.f32({D_REL, REL_EXTENT}, 0.02);
  const Tensor k_static = g.f32({CONV_K, KV_DIM}, 0.05), v_static = g.f32({CONV_K, KV_DIM}, 0.05);
  const Tensor k_conv = g.f32({KV_DIM, CONV_K}, 0.05), v_conv = g.f32({KV_DIM, CONV_K}, 0.05);
  const Tensor attn_conv = g.f32({HIDDEN, CONV_K}, 0.05), mlp_conv = g.f32({HIDDEN, CONV_K}, 0.05);
  const Tensor qkv_down = g.bf16({3, GATE_RANK, 2 * HIDDEN}, 0.02);
  const Tensor qkv_f = g.f32({3, HIDDEN, GATE_RANK}, 0.02), qkv_g = g.f32({3, HIDDEN, GATE_RANK}, 0.02);
  const Tensor qkv_f16 = g.bf16({3, HIDDEN, GATE_RANK}, 0.02), qkv_g16 = g.bf16({3, HIDDEN, GATE_RANK}, 0.02);
  const Tensor mlp_down = g.bf16({1, GATE_RANK, 2 * HIDDEN}, 0.02);
  const Tensor mlp_f = g.f32({1, HIDDEN, GATE_RANK}, 0.02), mlp_g = g.f32({1, HIDDEN, GATE_RANK}, 0.02);
  const Tensor mlp_f16 = g.bf16({1, HIDDEN, GATE_RANK}, 0.02), mlp_g16 = g.bf16({1, HIDDEN, GATE_RANK}, 0.02);

  for (int l = 0; l < LAYERS; ++l) {
    Layer ly;
    ly.idx = l;
    ly.full = is_full_layer(l);
    ly.loop = is_loop_layer(l);
    ly.wproj = wproj[ly.full ? 1 : 0];
    ly.wo = wo;
    ly.q_scale = q_scale;
    ly.r_scale = r_scale;
    ly.rel_proj = rel_proj;
    ly.k_static = k_static;
    ly.v_static = v_static;
    ly.k_conv = k_conv;
    ly.v_conv = v_conv;
    ly.attn_conv = attn_conv;
    ly.mlp_conv = mlp_conv;
    ly.attn_norm3 = ones3;
    ly.attn_norm_mix = ly.full ? ones3 : ones1;
    ly.mlp_norm1 = ones1;
    ly.attn_query = g.f32({ly.full ? 3 : 1, HIDDEN}, 0.05);
    ly.mlp_query = g.f32({1, HIDDEN}, 0.05);
    // Distinct per-layer router weights & biases so routing varies widely across all 128 experts!
    ly.router_bf16 = g.bf16({EXPERTS, HIDDEN}, 0.15);
    ly.router = g.f32({EXPERTS, HIDDEN}, 0.15);
    ly.router_bias = g.f32({EXPERTS}, 0.25, 0.0);
    if (ly.loop) {
      ly.qkv_gate_down = qkv_down;
      ly.qkv_gate_forget = qkv_f;
      ly.qkv_gate_gain = qkv_g;
      ly.qkv_gate_forget16 = qkv_f16;
      ly.qkv_gate_gain16 = qkv_g16;
      ly.mlp1_gate_down = mlp_down;
      ly.mlp1_gate_forget = mlp_f;
      ly.mlp1_gate_gain = mlp_g;
      ly.mlp1_gate_forget16 = mlp_f16;
      ly.mlp1_gate_gain16 = mlp_g16;
    }
    ly.experts = shared_ex;
    w.expert_formats[std::size_t(l)] = ExpertFormat::NVFP4;
    w.w2_expert_formats[std::size_t(l)] = ExpertFormat::NVFP4;
    w.layers.push_back(std::move(ly));
  }
  w.message_queries = g.f32({12, 4, HIDDEN}, 0.05);
  // Sparse small vocab embedding (4096 rows populated, rest zeroed).
  const std::size_t emb_bytes = std::size_t(VOCAB) * HIDDEN * 2;
  w.storage.emplace_back(emb_bytes);
  w.storage.back().fill(0);
  std::vector<ActT> emb_small(std::size_t(4096) * HIDDEN);
  for (auto& x : emb_small) x = float_to_bf16(float(g.rng.normal() * 0.05));
  INGINE_TEST_CUDA(cudaMemcpy(w.storage.back().p, emb_small.data(), emb_small.size() * 2, cudaMemcpyHostToDevice));
  w.embed = rm(w.storage.back().p, kActDType, {VOCAB, HIDDEN});
  w.embed_norm = g.f32({HIDDEN}, 0.05, 1.0);
  w.final_query = g.f32({1, HIDDEN}, 0.05);
  w.final_norm = g.f32({HIDDEN}, 0.05, 1.0);
  // Unembed FP8 [UNPADDED_VOCAB, HIDDEN]
  const std::size_t uq_bytes = std::size_t(UNPADDED_VOCAB) * HIDDEN;
  w.storage.emplace_back(uq_bytes);
  w.storage.back().fill(0);
  void* uq = w.storage.back().p;
  w.storage.emplace_back(std::size_t(UNPADDED_VOCAB) * 4);
  w.storage.back().fill(0);
  void* us = w.storage.back().p;
  const Dense u_small = g.fp8(4096, HIDDEN, 0.02);
  INGINE_TEST_CUDA(cudaMemcpy(uq, u_small.w.data, std::size_t(4096) * HIDDEN, cudaMemcpyDeviceToDevice));
  INGINE_TEST_CUDA(cudaMemcpy(us, u_small.scale.data, std::size_t(4096) * 4, cudaMemcpyDeviceToDevice));
  w.unembed = Dense{rm(uq, DType::FP8_E4M3FN, {UNPADDED_VOCAB, HIDDEN}), rm(us, DType::FP32, {UNPADDED_VOCAB})};
  return w;
}

void test_end_to_end_runtime_decode_and_prefill_parity() {
  cudaStream_t init_s = nullptr;
  INGINE_TEST_CUDA(cudaStreamCreateWithFlags(&init_s, cudaStreamNonBlocking));

  RuntimeOptions opts;
  opts.max_ctx = 256;
  opts.prefill_chunk = 64;
  opts.dense_fp8 = true;
  opts.kv_fp8 = false;
  opts.spec = false;

  // 1. Unpaged reference Runtime
  Weights w_ref = make_full_128e_synthetic_weights(init_s, 81577);
  Runtime rt_ref(opts, std::move(w_ref), Ablation{});

  const std::vector<std::int32_t> prompt_toks = {11, 42, 107, 255, 513, 777, 1024, 1500, 2001, 2345, 3000, 3999};
  const std::vector<std::int32_t> decode_toks = {7, 88, 199, 312, 640, 911, 1337, 2048};

  // Run prefill + 8 decode steps on unpaged reference
  Prefiller pf_ref(rt_ref.weights(), rt_ref.ablation(), opts.prefill_chunk, rt_ref.stream());
  DeviceBuffer pf_in(prompt_toks.size() * 4), pf_logits_ref(UNPADDED_VOCAB * 4);
  pf_in.copy_from_host(prompt_toks.data(), prompt_toks.size() * 4);
  pf_ref.run(rt_ref.state(), static_cast<const std::int32_t*>(pf_in.p), int(prompt_toks.size()), 0,
             static_cast<float*>(pf_logits_ref.p), nullptr, {}, nullptr, nullptr);
  INGINE_TEST_CUDA(cudaStreamSynchronize(rt_ref.stream()));
  std::vector<float> ref_pf_h(4096);
  INGINE_TEST_CUDA(cudaMemcpy(ref_pf_h.data(), pf_logits_ref.p, 4096 * 4, cudaMemcpyDeviceToHost));

  std::vector<std::vector<float>> ref_dec_logits;
  for (int i = 0; i < int(decode_toks.size()); ++i) {
    const float* d_lg = rt_ref.decode_logits(decode_toks[std::size_t(i)], int(prompt_toks.size()) + i);
    INGINE_TEST_CUDA(cudaStreamSynchronize(rt_ref.stream()));
    std::vector<float> h(4096);
    INGINE_TEST_CUDA(cudaMemcpy(h.data(), d_lg, 4096 * 4, cudaMemcpyDeviceToHost));
    ref_dec_logits.push_back(std::move(h));
  }

  // 2. Paged Runtime: test BOTH (a) K=16 pre-copy OFF and (b) K=16 pre-copy ON + 200k-cycle side_sleep!
  //    Both capture full decode CUDA graphs (`needs_eager_step() == false`)!
  for (int arm = 0; arm < 2; ++arm) {
    Weights w_pg = make_full_128e_synthetic_weights(init_s, 81577);
    PagedExpertsConfig pcfg;
    pcfg.enabled = true;
    pcfg.slots_per_layer = 16;  // only 16/128 experts resident per layer -> heavy paging every step!
    pcfg.precopy = (arm == 1);
    pcfg.precopy_max_copies = 3;
    pcfg.precopy_margin = 0.0f;
    auto pec = PagedExpertCache::create_from_weights(w_pg, pcfg, init_s);
    if (arm == 1) pec->set_debug_side_sleep_cycles(200000ull);  // stress fork/join ordering inside CUDA graph!
    w_pg.paged_experts = pec;
    // Clear resident weight pointers on Layers to prove decode/prefill NEVER touches unpaged GPU weights!
    for (Layer& ly : w_pg.layers) {
      ly.experts.w13 = Tensor{};
      ly.experts.w13_scale = Tensor{};
      ly.experts.w2 = Tensor{};
      ly.experts.w2_scale = Tensor{};
    }

    Runtime rt_pg(opts, std::move(w_pg), Ablation{});
    CHECK(!rt_pg.needs_eager_step());  // MUST capture full CUDA graph!

    // Prefill parity
    Prefiller pf_pg(rt_pg.weights(), rt_pg.ablation(), opts.prefill_chunk, rt_pg.stream());
    DeviceBuffer pf_logits_pg(UNPADDED_VOCAB * 4);
    pf_pg.run(rt_pg.state(), static_cast<const std::int32_t*>(pf_in.p), int(prompt_toks.size()), 0,
              static_cast<float*>(pf_logits_pg.p), nullptr, {}, nullptr, nullptr);
    INGINE_TEST_CUDA(cudaStreamSynchronize(rt_pg.stream()));
    std::vector<float> pg_pf_h(4096);
    INGINE_TEST_CUDA(cudaMemcpy(pg_pf_h.data(), pf_logits_pg.p, 4096 * 4, cudaMemcpyDeviceToHost));
    float max_pf_diff = 0.0f;
    for (int k = 0; k < 4096; ++k) max_pf_diff = std::max(max_pf_diff, std::fabs(ref_pf_h[k] - pg_pf_h[k]));
    std::printf("  [arm=%d] prefill max_abs_diff = %.6e\n", arm, max_pf_diff);
    CHECK(max_pf_diff == 0.0f);

    // Multi-step graph-replayed decode parity
    float max_dec_diff = 0.0f;
    for (int i = 0; i < int(decode_toks.size()); ++i) {
      const float* d_lg = rt_pg.decode_logits(decode_toks[std::size_t(i)], int(prompt_toks.size()) + i);
      INGINE_TEST_CUDA(cudaStreamSynchronize(rt_pg.stream()));
      std::vector<float> h(4096);
      INGINE_TEST_CUDA(cudaMemcpy(h.data(), d_lg, 4096 * 4, cudaMemcpyDeviceToHost));
      for (int k = 0; k < 4096; ++k) {
        max_dec_diff = std::max(max_dec_diff, std::fabs(ref_dec_logits[std::size_t(i)][k] - h[k]));
      }
    }
    std::printf("  [arm=%d] decode (8 steps, graph-replayed) max_abs_diff = %.6e\n", arm, max_dec_diff);
    CHECK(max_dec_diff == 0.0f);

    // Byte-for-byte slot vs pinned host verification across all 24 layers!
    pec->verify_all_slots_match_host(rt_pg.stream());
    const PagedExpertStats st = pec->read_stats(rt_pg.stream());
    CHECK(st.routed_hits + st.routed_misses > 0);
    if (arm == 1) CHECK(st.precopy_planned > 0);

    // [A1] Verify prepare_decode_slice bounds checks (K=16 -> max tok_m=2; tok_m=0 and tok_m=3 must throw).
    if (arm == 0) {
      DeviceBuffer dummy_idx(std::size_t(3 * TOP_K) * sizeof(std::int32_t));
      dummy_idx.fill(0);
      bool threw_zero = false;
      try {
        (void)pec->prepare_decode_slice(0, static_cast<const int*>(dummy_idx.p), 0, rt_pg.stream());
      } catch (const std::invalid_argument&) {
        threw_zero = true;
      }
      CHECK(threw_zero);
      bool threw_oob = false;
      try {
        (void)pec->prepare_decode_slice(0, static_cast<const int*>(dummy_idx.p), (16 / TOP_K) + 1, rt_pg.stream());
      } catch (const std::invalid_argument&) {
        threw_oob = true;
      }
      CHECK(threw_oob);
    }
    std::printf("[PASS] end-to-end synthetic Runtime parity arm=%s: prefill_diff=%.1f decode_diff=%.1f | %s\n",
                arm == 0 ? "paged-lru" : "paged-lru+precopy+sleep", max_pf_diff, max_dec_diff,
                pec->summary(rt_pg.stream()).c_str());
  }

  INGINE_TEST_CUDA(cudaStreamDestroy(init_s));
}

// ------------------------------------------------ Test 4: [B1] Fail-Closed Guards + [A2] Unaligned predict_logits
void test_fail_closed_guards_and_alignment() {
  // 1. [B1] Runtime::Runtime must fail closed on enable_paged_experts + --spec or --dflash2-dir.
  for (int mode = 0; mode < 2; ++mode) {
    RuntimeOptions opts;
    opts.enable_paged_experts = true;
    opts.paged_experts_slots = 32;
    if (mode == 0) opts.spec = true;
    else opts.dflash2_dir = "/tmp/nonexistent_dflash2_815";
    bool threw = false;
    std::string msg;
    try {
      Runtime rt(opts, Weights{}, Ablation{});
      (void)rt;
    } catch (const std::invalid_argument& e) {
      threw = true;
      msg = e.what();
    }
    CHECK(threw && msg.find("--spec") != std::string::npos);

    // Also verify make_generator rejects --spec / --dflash2-dir fail-closed before weight load.
    bool gen_threw = false;
    std::string gen_msg;
    try {
      auto gen = make_generator(opts);
      (void)gen;
    } catch (const std::invalid_argument& e) {
      gen_threw = true;
      gen_msg = e.what();
    }
    CHECK(gen_threw && gen_msg.find("--spec") != std::string::npos);
  }

  // 2. [B1] make_generator must fail closed on enable_paged_experts for ALL 5 non-Inkling families.
  const std::vector<std::string> non_inkling_tags = {
      "qwen3_5", "qwen4exp", "deepseek_v41", "glm5_next", "embedding_gemma2",
  };
  namespace fs = std::filesystem;
  const fs::path tmp_root = fs::temp_directory_path() / "test_paged_experts_815_families";
  std::error_code ec;
  fs::remove_all(tmp_root, ec);
  for (const std::string& tag : non_inkling_tags) {
    const fs::path dir = tmp_root / tag;
    fs::create_directories(dir);
    {
      std::ofstream out(dir / "config.json");
      out << "{\"model_type\": \"" << tag << "\"}\n";
    }
    RuntimeOptions opts;
    opts.model_dir = dir;
    opts.enable_paged_experts = true;
    opts.paged_experts_slots = 32;
    bool threw = false;
    std::string msg;
    try {
      auto gen = make_generator(opts);
      (void)gen;
    } catch (const std::invalid_argument& e) {
      threw = true;
      msg = e.what();
    }
    CHECK(threw && msg.find("Inkling-2-Mini") != std::string::npos);
  }
  fs::remove_all(tmp_root, ec);

  // 3. [A2] paged_experts_predict_logits alignment guard: verify BOTH aligned H=2304 and unaligned odd H=19.
  cudaStream_t s = nullptr;
  INGINE_TEST_CUDA(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  std::mt19937 rng(81504u);
  std::normal_distribution<float> nd(0.0f, 0.5f);
  for (int H : {2304, 19}) {
    const int E = (H == 2304) ? 128 : 17;
    std::vector<ActT> hx(static_cast<std::size_t>(H));
    std::vector<ActT> hw(static_cast<std::size_t>(E) * static_cast<std::size_t>(H));
    for (ActT& v : hx) v = float_to_bf16(nd(rng));
    for (ActT& v : hw) v = float_to_bf16(nd(rng));

    DeviceBuffer dx(hx.size() * sizeof(ActT));
    DeviceBuffer dw(hw.size() * sizeof(ActT));
    DeviceBuffer dout(static_cast<std::size_t>(E) * sizeof(float));
    INGINE_TEST_CUDA(cudaMemcpyAsync(dx.p, hx.data(), hx.size() * sizeof(ActT), cudaMemcpyHostToDevice, s));
    INGINE_TEST_CUDA(cudaMemcpyAsync(dw.p, hw.data(), hw.size() * sizeof(ActT), cudaMemcpyHostToDevice, s));
    moe::paged_experts_predict_logits(static_cast<const ActT*>(dx.p), static_cast<const ActT*>(dw.p), E, H,
                                      static_cast<float*>(dout.p), 8, s);
    INGINE_TEST_CUDA(cudaStreamSynchronize(s));
    std::vector<float> got(static_cast<std::size_t>(E), 0.0f);
    dout.copy_to_host(got.data(), got.size() * sizeof(float));

    float max_err = 0.0f;
    for (int e = 0; e < E; ++e) {
      float ref = 0.0f;
      for (int c = 0; c < H; ++c) {
        ref += bf16_to_float(hw[static_cast<std::size_t>(e) * H + c]) * bf16_to_float(hx[static_cast<std::size_t>(c)]);
      }
      max_err = std::max(max_err, std::fabs(ref - got[static_cast<std::size_t>(e)]));
    }
    CHECK(max_err < 1e-3f);
  }
  INGINE_TEST_CUDA(cudaStreamDestroy(s));
  std::printf("[PASS] test_fail_closed_guards_and_alignment (--spec, --dflash2-dir, 5 non-Inkling families, aligned H=2304 & unaligned H=19)\n");
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  bool kernels_only = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string_view(argv[i]) == "--kernels-only") kernels_only = true;
  }
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
    std::printf("No CUDA GPU available; skipping GPU test.\n");
    return 77;
  }
  test_gpu_kernel_oracle_and_uva_gather();
  test_cuda_graph_concurrent_precopy_race_free();
  if (!kernels_only) {
    test_end_to_end_runtime_decode_and_prefill_parity();
  }
  test_fail_closed_guards_and_alignment();
  std::printf("ALL Paged Experts GPU tests PASSED.\n");
  return 0;
}
