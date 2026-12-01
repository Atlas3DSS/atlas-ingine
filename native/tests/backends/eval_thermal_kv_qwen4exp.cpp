// DEV / UNSEALED Phase 2b evaluator & GPU unit check for Qwen3.8-Flash-Next (qwen4exp) Thermal KV / DeepMetal v3.
// Strictly uses Qwen's own tokenizer & fresh-seed dev prompts (craig-work C18 rule: NEVER Inkling packs).
// Modes:
//   --mode unit         : Pure CUDA kernel parity for qwen4exp thermal BF16 KV + QSA idx_k kernels,
//                         full_attn_qsa_prefill_bf16 at rope_pos=5M with pre-RoPE Q tap & slot_rope_pos_dev,
//                         TensorCore BF16-dequant cuBLASLt dense prefill (FP8/NVFP4/ATLAS3/ATLAS2),
//                         and grouped-expert tiled MoE prefill (no model weights needed).
//   --mode dev-rope-ab  : Real Qwen3.8-Flash-Next (177B MoE, 36 GDN + 12 FullAttn+QSA + L1 PLE) dev A/B comparing
//                         SparseRopeMode::RawLogicalPos vs CompactSlotPos across 64K -> 262K -> 512K -> 5M+
//                         inside bounded VRAM with DeepMetal v3 Q4_0 Host-RAM parking (including QSA idx_k).
#include "backends/qwen4exp/qwen4exp_cuda_ops.h"
#include "backends/qwen4exp/qwen4exp_gpu.h"
#include "ingine/thermal_kv_multi.h"
#include "text/chat.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace {

using namespace ingine::backends::qwen4exp;
using namespace ingine::thermal_multi;
using Json = nlohmann::ordered_json;

#define CHECK_CUDA(expr)                                                                               \
  do {                                                                                                 \
    cudaError_t _err = (expr);                                                                         \
    if (_err != cudaSuccess) {                                                                         \
      std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_err)); \
      std::exit(2);                                                                                    \
    }                                                                                                  \
  } while (0)

std::uint16_t f32_to_bf16_bits(float v) noexcept {
  std::uint32_t u = 0;
  std::memcpy(&u, &v, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
  const std::uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<std::uint16_t>(u >> 16);
}

float bf16_bits_to_f32(std::uint16_t h) noexcept {
  const std::uint32_t u = static_cast<std::uint32_t>(h) << 16;
  float v = 0.0f;
  std::memcpy(&v, &u, 4);
  return v;
}

std::vector<std::string> split_csv(const std::string& s) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) out.push_back(item);
  }
  return out;
}

void cpu_rmsnorm_inplace(float* x, const float* w, int n, float eps) noexcept {
  double ss = 0.0;
  for (int i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
  const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n)) + eps);
  for (int i = 0; i < n; ++i) x[i] = x[i] * inv * w[i];
}

int run_gpu_unit_suite(int device_id) {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    std::printf("skip: no CUDA device visible\n");
    return 77;
  }
  CHECK_CUDA(cudaSetDevice(device_id));
  cudaDeviceProp prop{};
  CHECK_CUDA(cudaGetDeviceProperties(&prop, device_id));
  std::printf("[unit] GPU=%s sm_%d%d\n", prop.name, prop.major, prop.minor);

  constexpr int kNumKvHeads = 2;
  constexpr int kHeadDim = 256;
  constexpr int kRotaryDim = 64;
  constexpr int kKvStride = kNumKvHeads * kHeadDim;  // 512
  constexpr int kIdxDim = 128;
  constexpr float kTheta = 10000000.0f;

  // Test positions spanning in-distribution, native 262K boundary, 1M, 5M, and 20M (past FP32 2^24!).
  const std::vector<std::int64_t> positions = {0, 1, 63, 4096, 65535, 262144, 1000000, 5000000, 20000000};
  const int N = static_cast<int>(positions.size());

  std::mt19937 rng(20261129u);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::vector<float> h_k_pre(static_cast<std::size_t>(N) * kKvStride);
  std::vector<float> h_v(static_cast<std::size_t>(N) * kKvStride);
  for (float& x : h_k_pre) x = dist(rng);
  for (float& x : h_v) x = dist(rng);

  float *d_k_pre = nullptr, *d_v = nullptr, *d_k_unrot = nullptr;
  __nv_bfloat16 *d_kc = nullptr, *d_vc = nullptr, *d_kc2 = nullptr;
  std::int64_t *d_pos = nullptr, *d_delta = nullptr;
  int* d_slots = nullptr;

  CHECK_CUDA(cudaMalloc(&d_k_pre, h_k_pre.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_v, h_v.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_k_unrot, h_k_pre.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_kc, h_k_pre.size() * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_vc, h_v.size() * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_kc2, h_k_pre.size() * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_pos, positions.size() * sizeof(std::int64_t)));
  CHECK_CUDA(cudaMalloc(&d_delta, positions.size() * sizeof(std::int64_t)));
  CHECK_CUDA(cudaMalloc(&d_slots, positions.size() * sizeof(int)));

  CHECK_CUDA(cudaMemcpy(d_k_pre, h_k_pre.data(), h_k_pre.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_pos, positions.data(), positions.size() * sizeof(std::int64_t), cudaMemcpyHostToDevice));

  // 1. rotate_f32_to_kv_bf16 vs CPU FP64 apply_partial_rope_neox_f32
  qwen4exp_rotate_f32_to_kv_bf16_cuda(d_k_pre, d_v, d_pos, N, kNumKvHeads, kHeadDim, kRotaryDim, kTheta, d_kc, d_vc,
                                      nullptr);
  CHECK_CUDA(cudaDeviceSynchronize());

  std::vector<std::uint16_t> h_kc_gpu(h_k_pre.size()), h_vc_gpu(h_v.size());
  CHECK_CUDA(cudaMemcpy(h_kc_gpu.data(), d_kc, h_kc_gpu.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(h_vc_gpu.data(), d_vc, h_vc_gpu.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));

  float max_rot_diff = 0.0f;
  int nope_bit_diffs = 0;
  int v_bit_diffs = 0;
  for (int r = 0; r < N; ++r) {
    std::vector<float> ref(h_k_pre.begin() + r * kKvStride, h_k_pre.begin() + (r + 1) * kKvStride);
    apply_partial_rope_neox_f32(ref.data(), kNumKvHeads, kHeadDim, kRotaryDim, positions[static_cast<std::size_t>(r)],
                                static_cast<double>(kTheta), false);
    for (int h = 0; h < kNumKvHeads; ++h) {
      for (int d = 0; d < kHeadDim; ++d) {
        const std::size_t idx = static_cast<std::size_t>(r * kKvStride + h * kHeadDim + d);
        const std::uint16_t ref_bf = f32_to_bf16_bits(ref[static_cast<std::size_t>(h * kHeadDim + d)]);
        const float diff = std::fabs(bf16_bits_to_f32(h_kc_gpu[idx]) - bf16_bits_to_f32(ref_bf));
        max_rot_diff = std::max(max_rot_diff, diff);
        if (d >= kRotaryDim && h_kc_gpu[idx] != ref_bf) ++nope_bit_diffs;
        if (h_vc_gpu[idx] != f32_to_bf16_bits(h_v[idx])) ++v_bit_diffs;
      }
    }
  }
  if (max_rot_diff > 1e-5f || nope_bit_diffs != 0 || v_bit_diffs != 0) {
    std::fprintf(stderr, "FAIL rotate_f32_to_kv_bf16: max_rot_diff=%g nope_bit_diffs=%d v_bit_diffs=%d\n", max_rot_diff,
                 nope_bit_diffs, v_bit_diffs);
    return 1;
  }
  std::printf("  [OK] rotate_f32_to_kv_bf16 (0..20M pos): max_diff=%.3e nope_bit_diffs=0 v_bit_diffs=0\n", max_rot_diff);

  // 2. unrotate_k_bf16_to_f32 roundtrip back to pre-RoPE K
  qwen4exp_unrotate_k_bf16_to_f32_cuda(d_kc, d_pos, 0, N, kNumKvHeads, kHeadDim, kRotaryDim, kTheta, d_k_unrot,
                                       nullptr);
  CHECK_CUDA(cudaDeviceSynchronize());
  std::vector<float> h_unrot(h_k_pre.size());
  CHECK_CUDA(cudaMemcpy(h_unrot.data(), d_k_unrot, h_unrot.size() * sizeof(float), cudaMemcpyDeviceToHost));
  float max_unrot_err = 0.0f;
  for (std::size_t i = 0; i < h_unrot.size(); ++i) {
    if (!std::isfinite(h_unrot[i])) {
      std::fprintf(stderr, "FAIL unrotate_k_bf16_to_f32 nonfinite at %zu\n", i);
      return 1;
    }
    max_unrot_err = std::max(max_unrot_err, std::fabs(h_unrot[i] - h_k_pre[i]));
  }
  if (max_unrot_err > 0.03f) {
    std::fprintf(stderr, "FAIL unrotate_k_bf16_to_f32 roundtrip err=%g > 0.03\n", max_unrot_err);
    return 1;
  }
  std::printf("  [OK] unrotate_k_bf16_to_f32 roundtrip (up to 20M pos): max_abs_err=%.5f\n", max_unrot_err);

  // 3. rerotate_copy_k_bf16 + gather_rows_bf16 (V=512 and QSA idx_k=128)
  std::vector<int> slots(static_cast<std::size_t>(N));
  std::vector<std::int64_t> deltas(static_cast<std::size_t>(N));
  for (int r = 0; r < N; ++r) {
    const int s = N - 1 - r;
    slots[static_cast<std::size_t>(r)] = s;
    deltas[static_cast<std::size_t>(r)] =
        (r < 2) ? 0 : (static_cast<std::int64_t>(r) - positions[static_cast<std::size_t>(s)]);
  }
  CHECK_CUDA(cudaMemcpy(d_slots, slots.data(), slots.size() * sizeof(int), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_delta, deltas.data(), deltas.size() * sizeof(std::int64_t), cudaMemcpyHostToDevice));
  qwen4exp_rerotate_copy_k_bf16_cuda(d_kc, d_slots, d_delta, N, kNumKvHeads, kHeadDim, kRotaryDim, kTheta, d_kc2,
                                     nullptr);
  CHECK_CUDA(cudaDeviceSynchronize());
  std::vector<std::uint16_t> h_kc2(h_k_pre.size());
  CHECK_CUDA(cudaMemcpy(h_kc2.data(), d_kc2, h_kc2.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));

  int zero_delta_bit_diffs = 0;
  int shifted_nope_bit_diffs = 0;
  float max_compact_err = 0.0f;
  for (int r = 0; r < N; ++r) {
    const int s = slots[static_cast<std::size_t>(r)];
    std::vector<float> direct(h_k_pre.begin() + s * kKvStride, h_k_pre.begin() + (s + 1) * kKvStride);
    const std::int64_t target_p = (r < 2) ? positions[static_cast<std::size_t>(s)] : static_cast<std::int64_t>(r);
    apply_partial_rope_neox_f32(direct.data(), kNumKvHeads, kHeadDim, kRotaryDim, target_p, static_cast<double>(kTheta),
                                false);
    for (int h = 0; h < kNumKvHeads; ++h) {
      for (int d = 0; d < kHeadDim; ++d) {
        const std::size_t dst_idx = static_cast<std::size_t>(r * kKvStride + h * kHeadDim + d);
        const std::size_t src_idx = static_cast<std::size_t>(s * kKvStride + h * kHeadDim + d);
        if (r < 2 && h_kc2[dst_idx] != h_kc_gpu[src_idx]) ++zero_delta_bit_diffs;
        if (d >= kRotaryDim && h_kc2[dst_idx] != h_kc_gpu[src_idx]) ++shifted_nope_bit_diffs;
        max_compact_err = std::max(
            max_compact_err,
            std::fabs(bf16_bits_to_f32(h_kc2[dst_idx]) - direct[static_cast<std::size_t>(h * kHeadDim + d)]));
      }
    }
  }
  if (zero_delta_bit_diffs != 0 || shifted_nope_bit_diffs != 0 || max_compact_err > 0.04f) {
    std::fprintf(stderr, "FAIL rerotate_copy_k_bf16: zero_delta=%d nope=%d compact_err=%g\n", zero_delta_bit_diffs,
                 shifted_nope_bit_diffs, max_compact_err);
    return 1;
  }
  std::printf("  [OK] rerotate_copy_k_bf16: zero_delta_bit_diffs=0 shifted_nope_bit_diffs=0 compact_err=%.5f\n",
              max_compact_err);

  for (int row_elems : {kKvStride, kIdxDim}) {
    std::vector<std::uint16_t> h_src(static_cast<std::size_t>(N) * static_cast<std::size_t>(row_elems));
    for (std::size_t i = 0; i < h_src.size(); ++i) h_src[i] = static_cast<std::uint16_t>((i * 257u + 31u) & 0xffffu);
    __nv_bfloat16 *d_gsrc = nullptr, *d_gdst = nullptr;
    CHECK_CUDA(cudaMalloc(&d_gsrc, h_src.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_gdst, h_src.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemcpy(d_gsrc, h_src.data(), h_src.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice));
    qwen4exp_gather_rows_bf16_cuda(d_gsrc, d_slots, N, row_elems, d_gdst, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<std::uint16_t> h_dst(h_src.size());
    CHECK_CUDA(cudaMemcpy(h_dst.data(), d_gdst, h_dst.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));
    cudaFree(d_gsrc);
    cudaFree(d_gdst);
    for (int r = 0; r < N; ++r) {
      const int s = slots[static_cast<std::size_t>(r)];
      for (int d = 0; d < row_elems; ++d) {
        if (h_dst[static_cast<std::size_t>(r) * static_cast<std::size_t>(row_elems) + d] !=
            h_src[static_cast<std::size_t>(s) * static_cast<std::size_t>(row_elems) + d]) {
          std::fprintf(stderr, "FAIL gather_rows_bf16 (row_elems=%d) at row=%d d=%d\n", row_elems, r, d);
          return 1;
        }
      }
    }
  }
  std::printf("  [OK] gather_rows_bf16 (V=512 and QSA idx_k=128): bit_diffs=0\n");

  cudaFree(d_k_pre);
  cudaFree(d_v);
  cudaFree(d_k_unrot);
  cudaFree(d_kc);
  cudaFree(d_vc);
  cudaFree(d_kc2);
  cudaFree(d_pos);
  cudaFree(d_delta);
  cudaFree(d_slots);

  // 4. FullAttn + QSA prefill at rope_pos = 5,000,000 + pre-RoPE Q tap + non-contiguous slot_rope_pos_dev
  {
    constexpr int kNh = 24, kIdxH = 4, kCr = 4, kTopK = 8, kSparseW = kTopK + kCr - 1;
    constexpr int kSeq = 16;
    constexpr std::int64_t kHugePos = 5000000ll;
    std::vector<std::int64_t> slot_rpos(kSeq);
    for (int t = 0; t < kSeq; ++t) slot_rpos[static_cast<std::size_t>(t)] = (t < 4) ? t : (kHugePos + (t - 4));

    std::vector<float> h_qg(static_cast<std::size_t>(kSeq) * kNh * kHeadDim * 2);
    std::vector<float> h_kr(static_cast<std::size_t>(kSeq) * kKvStride);
    std::vector<float> h_vr(static_cast<std::size_t>(kSeq) * kKvStride);
    std::vector<float> h_iq(static_cast<std::size_t>(kSeq) * kIdxH * kIdxDim);
    std::vector<float> h_ik(static_cast<std::size_t>(kSeq) * kIdxDim);
    std::vector<float> h_qnw(kHeadDim), h_knw(kHeadDim), h_iqnw(kIdxDim), h_iknw(kIdxDim);
    for (float& x : h_qg) x = dist(rng) * 0.25f;
    for (float& x : h_kr) x = dist(rng) * 0.25f;
    for (float& x : h_vr) x = dist(rng) * 0.25f;
    for (float& x : h_iq) x = dist(rng) * 0.25f;
    for (float& x : h_ik) x = dist(rng) * 0.25f;
    for (float& x : h_qnw) x = 1.0f + 0.1f * dist(rng);
    for (float& x : h_knw) x = 1.0f + 0.1f * dist(rng);
    for (float& x : h_iqnw) x = 1.0f + 0.1f * dist(rng);
    for (float& x : h_iknw) x = 1.0f + 0.1f * dist(rng);

    float *d_qg = nullptr, *d_kr = nullptr, *d_vr = nullptr, *d_iq = nullptr, *d_ik = nullptr;
    float *d_qnw = nullptr, *d_knw = nullptr, *d_iqnw = nullptr, *d_iknw = nullptr;
    float *d_qt = nullptr, *d_gt = nullptr, *d_out = nullptr, *d_qtap = nullptr, *d_bscores = nullptr;
    float* d_qsa_work = nullptr;
    __nv_bfloat16 *d_katt = nullptr, *d_vatt = nullptr, *d_idxk = nullptr;
    std::int32_t *d_sel = nullptr, *d_sel_leg = nullptr;
    std::int64_t* d_srpos = nullptr;
    const std::size_t qsa_wf = qsa_indexer_prefill_work_floats(kSeq, kSeq / kCr, kIdxH, kIdxDim);

    CHECK_CUDA(cudaMalloc(&d_qg, h_qg.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_kr, h_kr.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_vr, h_vr.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_iq, h_iq.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ik, h_ik.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_qnw, h_qnw.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_knw, h_knw.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_iqnw, h_iqnw.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_iknw, h_iknw.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_qt, static_cast<std::size_t>(kSeq) * kNh * kHeadDim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_gt, static_cast<std::size_t>(kSeq) * kNh * kHeadDim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out, static_cast<std::size_t>(kSeq) * kNh * kHeadDim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_qtap, static_cast<std::size_t>(kSeq) * kNh * kHeadDim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_bscores, static_cast<std::size_t>(kSeq) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_qsa_work, qsa_wf * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_katt, h_kr.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_vatt, h_vr.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_idxk, h_ik.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_sel, static_cast<std::size_t>(kSeq) * kSparseW * sizeof(std::int32_t)));
    CHECK_CUDA(cudaMalloc(&d_sel_leg, static_cast<std::size_t>(kSeq) * kSparseW * sizeof(std::int32_t)));
    CHECK_CUDA(cudaMalloc(&d_srpos, slot_rpos.size() * sizeof(std::int64_t)));

    CHECK_CUDA(cudaMemcpy(d_qg, h_qg.data(), h_qg.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kr, h_kr.data(), h_kr.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_vr, h_vr.data(), h_vr.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ik, h_ik.data(), h_ik.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_qnw, h_qnw.data(), h_qnw.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_knw, h_knw.data(), h_knw.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_iqnw, h_iqnw.data(), h_iqnw.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_iknw, h_iknw.data(), h_iknw.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_srpos, slot_rpos.data(), slot_rpos.size() * sizeof(std::int64_t), cudaMemcpyHostToDevice));

    // Compare batched QSA prefill path against legacy per-token path at rope_pos=5M with non-contiguous slot_rope_pos!
    qsa_indexer_prefill_select_bf16_cuda(d_iq, d_ik, d_iqnw, d_iknw, 1e-6f, kTheta, kRotaryDim, kIdxH, kIdxDim, kCr,
                                         kTopK, kSeq, 0, d_idxk, d_bscores, d_sel_leg, kSparseW, nullptr, kHugePos,
                                         d_srpos, nullptr, 0);
    qsa_indexer_prefill_select_bf16_cuda(d_iq, d_ik, d_iqnw, d_iknw, 1e-6f, kTheta, kRotaryDim, kIdxH, kIdxDim, kCr,
                                         kTopK, kSeq, 0, d_idxk, d_bscores, d_sel, kSparseW, nullptr, kHugePos, d_srpos,
                                         d_qsa_work, qsa_wf);
    full_attn_qsa_prefill_bf16_cuda(d_qg, d_kr, d_vr, d_qnw, d_knw, 1e-6f, kTheta, kNh, kNumKvHeads, kHeadDim,
                                    kRotaryDim, kSeq, 0, d_sel, kSparseW, kSparseW, d_katt, d_vatt, d_qt, d_gt, d_out,
                                    nullptr, kHugePos, d_qtap);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> h_out(static_cast<std::size_t>(kSeq) * kNh * kHeadDim);
    std::vector<float> h_qtap(static_cast<std::size_t>(kSeq) * kNh * kHeadDim);
    std::vector<std::int32_t> h_sel(static_cast<std::size_t>(kSeq) * kSparseW);
    std::vector<std::int32_t> h_sel_leg(static_cast<std::size_t>(kSeq) * kSparseW);
    CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_qtap.data(), d_qtap, h_qtap.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_sel.data(), d_sel, h_sel.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_sel_leg.data(), d_sel_leg, h_sel_leg.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost));

    for (float v : h_out) {
      if (!std::isfinite(v)) {
        std::fprintf(stderr, "FAIL full_attn_qsa_prefill_bf16 nonfinite at rope_pos=5M\n");
        return 1;
      }
    }
    float max_qtap_err = 0.0f;
    for (int t = 0; t < kSeq; ++t) {
      for (int h = 0; h < kNh; ++h) {
        std::vector<float> q_ref(h_qg.begin() + (t * kNh + h) * 2 * kHeadDim,
                                 h_qg.begin() + (t * kNh + h) * 2 * kHeadDim + kHeadDim);
        cpu_rmsnorm_inplace(q_ref.data(), h_qnw.data(), kHeadDim, 1e-6f);
        for (int d = 0; d < kHeadDim; ++d) {
          const float gv = h_qtap[static_cast<std::size_t>(t * kNh + h) * kHeadDim + d];
          max_qtap_err = std::max(max_qtap_err, std::fabs(gv - q_ref[static_cast<std::size_t>(d)]));
        }
      }
    }
    int qsa_batched_diffs = 0;
    for (int t = kSparseW; t < kSeq; ++t) {
      for (int j = 0; j < kSparseW; ++j) {
        const std::size_t idx = static_cast<std::size_t>(t) * kSparseW + j;
        const int p = h_sel[idx];
        if (p != h_sel_leg[idx]) ++qsa_batched_diffs;
        if (p < 0 || p > t || (j > 0 && p <= h_sel[idx - 1])) {
          std::fprintf(stderr, "FAIL qsa_indexer_prefill_select_bf16 invalid selection at t=%d j=%d p=%d\n", t, j, p);
          return 1;
        }
      }
    }
    cudaFree(d_qg); cudaFree(d_kr); cudaFree(d_vr); cudaFree(d_iq); cudaFree(d_ik);
    cudaFree(d_qnw); cudaFree(d_knw); cudaFree(d_iqnw); cudaFree(d_iknw);
    cudaFree(d_qt); cudaFree(d_gt); cudaFree(d_out); cudaFree(d_qtap); cudaFree(d_bscores); cudaFree(d_qsa_work);
    cudaFree(d_katt); cudaFree(d_vatt); cudaFree(d_idxk); cudaFree(d_sel); cudaFree(d_sel_leg); cudaFree(d_srpos);

    if (max_qtap_err > 1e-5f || qsa_batched_diffs != 0) {
      std::fprintf(stderr, "FAIL full_attn_qsa_prefill_bf16 pre-RoPE Q tap err=%g qsa_batched_diffs=%d\n",
                   max_qtap_err, qsa_batched_diffs);
      return 1;
    }
    std::printf("  [OK] full_attn_qsa_prefill_bf16 + batched QSA slot_rope_pos (rope_pos=5M): max_qtap_err=%.3e batched_diffs=0\n",
                max_qtap_err);
  }

  // 5. TensorCore cuBLASLt BF16-dequant parity vs FP32 linear (FP8, NVFP4, ATLAS3, ATLAS2)
  {
    constexpr int kTcM = 37, kTcN = 256, kTcK = 512;
    std::vector<float> htx(static_cast<std::size_t>(kTcM) * kTcK);
    for (float& v : htx) v = dist(rng) * 0.4f;
    std::vector<std::uint8_t> hfp8(static_cast<std::size_t>(kTcN) * kTcK);
    std::vector<std::uint8_t> hnv(static_cast<std::size_t>(kTcN) * (kTcK / 2));
    std::vector<std::uint8_t> hc3(static_cast<std::size_t>(kTcN) * (kTcK * 3 / 8));
    std::vector<std::uint8_t> hc2(static_cast<std::size_t>(kTcN) * (kTcK / 4));
    std::vector<std::uint8_t> hsc(static_cast<std::size_t>(kTcN) * (kTcK / 16));
    for (auto& b : hfp8) b = static_cast<std::uint8_t>((rng() & 0x7eu) | 0x20u);
    for (auto& b : hnv) b = static_cast<std::uint8_t>(rng() & 0xffu);
    for (auto& b : hc3) b = static_cast<std::uint8_t>(rng() & 0xffu);
    for (auto& b : hc2) b = static_cast<std::uint8_t>(rng() & 0xffu);
    for (auto& b : hsc) b = static_cast<std::uint8_t>(0x30u + (rng() & 0x0fu));

    float *dtx = nullptr, *dref = nullptr, *dtc = nullptr;
    __nv_bfloat16 *dtx_bf = nullptr, *dw_bf = nullptr;
    std::uint8_t *d_fp8 = nullptr, *d_nv = nullptr, *d_c3 = nullptr, *d_c2 = nullptr, *d_sc = nullptr;
    CHECK_CUDA(cudaMalloc(&dtx, htx.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dref, static_cast<std::size_t>(kTcM) * kTcN * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dtc, static_cast<std::size_t>(kTcM) * kTcN * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dtx_bf, htx.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&dw_bf, static_cast<std::size_t>(kTcN) * kTcK * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_fp8, hfp8.size()));
    CHECK_CUDA(cudaMalloc(&d_nv, hnv.size()));
    CHECK_CUDA(cudaMalloc(&d_c3, hc3.size()));
    CHECK_CUDA(cudaMalloc(&d_c2, hc2.size()));
    CHECK_CUDA(cudaMalloc(&d_sc, hsc.size()));
    CHECK_CUDA(cudaMemcpy(dtx, htx.data(), htx.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_fp8, hfp8.data(), hfp8.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_nv, hnv.data(), hnv.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_c3, hc3.data(), hc3.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_c2, hc2.data(), hc2.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sc, hsc.data(), hsc.size(), cudaMemcpyHostToDevice));

    qwen4exp_f32_to_bf16_cuda(dtx, dtx_bf, htx.size(), nullptr);
    Qwen4ExpLtGemm lt_gemm(std::size_t(8) << 20);
    std::vector<float> yref(static_cast<std::size_t>(kTcM) * kTcN), ytc(static_cast<std::size_t>(kTcM) * kTcN);

    auto check_tc = [&](const char* label, float alpha) -> bool {
      if (!lt_gemm.try_run(dw_bf, dtx_bf, dtc, kTcM, kTcN, kTcK, alpha, nullptr)) {
        std::fprintf(stderr, "FAIL Qwen4ExpLtGemm::try_run returned false for %s\n", label);
        return false;
      }
      CHECK_CUDA(cudaDeviceSynchronize());
      CHECK_CUDA(cudaMemcpy(yref.data(), dref, yref.size() * sizeof(float), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(ytc.data(), dtc, ytc.size() * sizeof(float), cudaMemcpyDeviceToHost));
      float max_abs = 0.0f, ref_max = 1e-6f;
      for (std::size_t i = 0; i < yref.size(); ++i) {
        max_abs = std::max(max_abs, std::fabs(yref[i] - ytc[i]));
        ref_max = std::max(ref_max, std::fabs(yref[i]));
      }
      const float rel = max_abs / ref_max;
      if (rel > 0.015f) {
        std::fprintf(stderr, "FAIL TC BF16 parity %s: max_abs=%g ref_max=%g rel=%g\n", label, max_abs, ref_max, rel);
        return false;
      }
      std::printf("  [OK] TC BF16-dequant parity %-6s (M=37,N=256,K=512): max_abs=%.3e rel=%.4f\n", label, max_abs, rel);
      return true;
    };

    bool tc_ok = true;
    fp8_linear_f32_cuda(d_fp8, 0.125f, dtx, dref, kTcM, kTcN, kTcK, nullptr);
    qwen4exp_dequant_fp8_to_bf16_cuda(d_fp8, kTcN, kTcK, dw_bf, nullptr);
    tc_ok &= check_tc("FP8", 0.125f);

    elastic_linear_f32_cuda(ElasticWeightFormat::Nvfp4, d_nv, d_sc, nullptr, 0.25f, dtx, dref, kTcM, kTcN, kTcK, nullptr);
    qwen4exp_dequant_elastic_to_bf16_cuda(ElasticWeightFormat::Nvfp4, d_nv, d_sc, kTcN, kTcK, dw_bf, nullptr);
    tc_ok &= check_tc("NVFP4", 0.25f);

    elastic_linear_f32_cuda(ElasticWeightFormat::Atlas3, d_c3, d_sc, nullptr, 0.25f, dtx, dref, kTcM, kTcN, kTcK, nullptr);
    qwen4exp_dequant_elastic_to_bf16_cuda(ElasticWeightFormat::Atlas3, d_c3, d_sc, kTcN, kTcK, dw_bf, nullptr);
    tc_ok &= check_tc("ATLAS3", 0.25f);

    elastic_linear_f32_cuda(ElasticWeightFormat::Atlas2, d_c2, d_sc, nullptr, 0.25f, dtx, dref, kTcM, kTcN, kTcK, nullptr);
    qwen4exp_dequant_elastic_to_bf16_cuda(ElasticWeightFormat::Atlas2, d_c2, d_sc, kTcN, kTcK, dw_bf, nullptr);
    tc_ok &= check_tc("ATLAS2", 0.25f);

    lt_gemm.destroy();
    cudaFree(dtx); cudaFree(dref); cudaFree(dtc); cudaFree(dtx_bf); cudaFree(dw_bf);
    cudaFree(d_fp8); cudaFree(d_nv); cudaFree(d_c3); cudaFree(d_c2); cudaFree(d_sc);
    if (!tc_ok) return 1;
  }

  // 6. Grouped-expert tiled AllResident Elastic MoE parity vs ungrouped batched MoE
  {
    constexpr int kM = 32, kTopK = 10, kE = 64, kH = 256, kFfe = 128;
    std::vector<std::int32_t> h_exp(static_cast<std::size_t>(kM) * kTopK);
    std::vector<float> h_w(static_cast<std::size_t>(kM) * kTopK);
    std::uniform_int_distribution<int> warm(4, 39);
    std::uniform_real_distribution<float> wd(0.05f, 0.35f);
    for (int t = 0; t < kM; ++t) {
      std::vector<int> chosen;
      if (t < 24) chosen.push_back(0);
      if (t < 19) chosen.push_back(1);
      if (t % 2 == 0) chosen.push_back(2);
      while (static_cast<int>(chosen.size()) < kTopK) {
        const int cand = warm(rng);
        if (std::find(chosen.begin(), chosen.end(), cand) == chosen.end()) chosen.push_back(cand);
      }
      float ws = 0.0f;
      for (int k = 0; k < kTopK; ++k) {
        h_exp[static_cast<std::size_t>(t) * kTopK + k] = chosen[static_cast<std::size_t>(k)];
        h_w[static_cast<std::size_t>(t) * kTopK + k] = wd(rng);
        ws += h_w[static_cast<std::size_t>(t) * kTopK + k];
      }
      for (int k = 0; k < kTopK; ++k) h_w[static_cast<std::size_t>(t) * kTopK + k] /= ws;
    }
    std::vector<float> h_x(static_cast<std::size_t>(kM) * kH), h_s2(kE, 0.08f);
    for (float& v : h_x) v = dist(rng) * 0.25f;

    const std::size_t gc_s = static_cast<std::size_t>(kFfe) * (kH / 2);
    const std::size_t uc_s = static_cast<std::size_t>(kFfe) * (kH / 4);
    const std::size_t dc_s = static_cast<std::size_t>(kH) * (kFfe * 3 / 8);
    const std::size_t gs_s = static_cast<std::size_t>(kFfe) * (kH / 16);
    const std::size_t us_s = static_cast<std::size_t>(kFfe) * (kH / 16);
    const std::size_t ds_s = static_cast<std::size_t>(kH) * (kFfe / 16);
    std::vector<std::uint8_t> hgc(kE * gc_s), huc(kE * uc_s), hdc(kE * dc_s);
    std::vector<std::uint8_t> hgs(kE * gs_s), hus(kE * us_s), hds(kE * ds_s);
    for (auto& b : hgc) b = static_cast<std::uint8_t>(rng() & 0xffu);
    for (auto& b : huc) b = static_cast<std::uint8_t>(rng() & 0xffu);
    for (auto& b : hdc) b = static_cast<std::uint8_t>(rng() & 0xffu);
    for (auto& b : hgs) b = static_cast<std::uint8_t>(0x30u + (rng() & 0x0fu));
    for (auto& b : hus) b = static_cast<std::uint8_t>(0x30u + (rng() & 0x0fu));
    for (auto& b : hds) b = static_cast<std::uint8_t>(0x30u + (rng() & 0x0fu));

    std::int32_t *d_exp = nullptr, *d_off = nullptr, *d_stk = nullptr;
    float *d_w = nullptr, *d_x = nullptr, *d_s2 = nullptr;
    float *d_act_r = nullptr, *d_act_g = nullptr, *d_down_g = nullptr, *d_out_r = nullptr, *d_out_g = nullptr;
    std::uint8_t *d_gc = nullptr, *d_gs = nullptr, *d_uc = nullptr, *d_us = nullptr, *d_dc = nullptr, *d_ds = nullptr;

    CHECK_CUDA(cudaMalloc(&d_exp, h_exp.size() * sizeof(std::int32_t)));
    CHECK_CUDA(cudaMalloc(&d_off, static_cast<std::size_t>(kE + 1) * sizeof(std::int32_t)));
    CHECK_CUDA(cudaMalloc(&d_stk, h_exp.size() * sizeof(std::int32_t)));
    CHECK_CUDA(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_s2, h_s2.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_act_r, static_cast<std::size_t>(kM) * kTopK * kFfe * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_act_g, static_cast<std::size_t>(kM) * kTopK * kFfe * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_down_g, static_cast<std::size_t>(kM) * kTopK * kH * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_r, static_cast<std::size_t>(kM) * kH * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_g, static_cast<std::size_t>(kM) * kH * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_gc, hgc.size())); CHECK_CUDA(cudaMalloc(&d_gs, hgs.size()));
    CHECK_CUDA(cudaMalloc(&d_uc, huc.size())); CHECK_CUDA(cudaMalloc(&d_us, hus.size()));
    CHECK_CUDA(cudaMalloc(&d_dc, hdc.size())); CHECK_CUDA(cudaMalloc(&d_ds, hds.size()));

    CHECK_CUDA(cudaMemcpy(d_exp, h_exp.data(), h_exp.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s2, h_s2.data(), h_s2.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_gc, hgc.data(), hgc.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_gs, hgs.data(), hgs.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_uc, huc.data(), huc.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_us, hus.data(), hus.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dc, hdc.data(), hdc.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ds, hds.data(), hds.size(), cudaMemcpyHostToDevice));

    elastic_moe_gate_up_swiglu_topk_batched_f32_cuda(ElasticWeightFormat::Nvfp4, d_gc, d_gs, d_s2, gc_s, gs_s,
                                                     ElasticWeightFormat::Atlas2, d_uc, d_us, d_s2, uc_s, us_s, d_exp,
                                                     d_x, d_act_r, kM, kTopK, kE, kFfe, kH, nullptr);
    elastic_moe_down_reduce_topk_batched_f32_cuda(ElasticWeightFormat::Atlas3, d_dc, d_ds, d_s2, dc_s, ds_s, d_exp, d_w,
                                                  d_act_r, d_out_r, kM, kTopK, kE, kH, kFfe, nullptr);

    moe_group_tokens_by_expert_cuda(d_exp, kM, kTopK, kE, d_off, d_stk, nullptr);
    elastic_moe_gate_up_swiglu_grouped_f32_cuda(ElasticWeightFormat::Nvfp4, d_gc, d_gs, d_s2, gc_s, gs_s,
                                                ElasticWeightFormat::Atlas2, d_uc, d_us, d_s2, uc_s, us_s, d_off, d_stk,
                                                d_x, d_act_g, kTopK, kE, kFfe, kH, nullptr);
    elastic_moe_down_grouped_f32_cuda(ElasticWeightFormat::Atlas3, d_dc, d_ds, d_s2, dc_s, ds_s, d_off, d_stk, d_act_g,
                                      d_down_g, kE, kH, kFfe, nullptr);
    moe_weighted_reduce_topk_f32_cuda(d_exp, d_w, d_down_g, d_out_g, kM, kTopK, kE, kH, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> h_ar(static_cast<std::size_t>(kM) * kTopK * kFfe);
    std::vector<float> h_ag(h_ar.size());
    std::vector<float> h_or(static_cast<std::size_t>(kM) * kH);
    std::vector<float> h_og(h_or.size());
    CHECK_CUDA(cudaMemcpy(h_ar.data(), d_act_r, h_ar.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_ag.data(), d_act_g, h_ag.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_or.data(), d_out_r, h_or.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_og.data(), d_out_g, h_og.size() * sizeof(float), cudaMemcpyDeviceToHost));

    float act_diff = 0.0f, out_diff = 0.0f;
    for (std::size_t i = 0; i < h_ar.size(); ++i) act_diff = std::max(act_diff, std::fabs(h_ar[i] - h_ag[i]));
    for (std::size_t i = 0; i < h_or.size(); ++i) out_diff = std::max(out_diff, std::fabs(h_or[i] - h_og[i]));

    cudaFree(d_exp); cudaFree(d_off); cudaFree(d_stk); cudaFree(d_w); cudaFree(d_x); cudaFree(d_s2);
    cudaFree(d_act_r); cudaFree(d_act_g); cudaFree(d_down_g); cudaFree(d_out_r); cudaFree(d_out_g);
    cudaFree(d_gc); cudaFree(d_gs); cudaFree(d_uc); cudaFree(d_us); cudaFree(d_dc); cudaFree(d_ds);

    if (act_diff > 1e-6f || out_diff > 1e-6f) {
      std::fprintf(stderr, "FAIL grouped Elastic MoE parity: act_diff=%g out_diff=%g\n", act_diff, out_diff);
      return 1;
    }
    std::printf("  [OK] grouped Elastic MoE parity (M=32, top_k=10, E=64): act_diff=%.3e out_diff=%.3e\n", act_diff,
                out_diff);
  }

  // 7. SMEM GDN prefill (hd=128, vh=48, M=64) bit-exact parity vs single-step gdn_step_sigmoid_f32_cuda
  {
    constexpr int kM = 64, kKh = 16, kVh = 48, kHd = 128, kCk = 4;
    const int cdim = 2 * kKh * kHd + kVh * kHd;
    const int vdim = kVh * kHd;
    std::vector<float> h_qkv(static_cast<std::size_t>(kM) * cdim), h_z(static_cast<std::size_t>(kM) * vdim);
    std::vector<float> h_al(static_cast<std::size_t>(kM) * kVh), h_be(static_cast<std::size_t>(kM) * kVh);
    std::vector<float> h_wc(static_cast<std::size_t>(cdim) * kCk), h_dtb(kVh), h_a(kVh, -0.5f), h_nw(kHd);
    std::vector<float> h_cst(static_cast<std::size_t>(kCk) * cdim), h_rst(static_cast<std::size_t>(kVh) * kHd * kHd);
    for (float& x : h_qkv) x = dist(rng) * 0.2f;
    for (float& x : h_z) x = dist(rng) * 0.25f;
    for (float& x : h_al) x = dist(rng) * 0.2f;
    for (float& x : h_be) x = dist(rng) * 0.2f;
    for (float& x : h_wc) x = dist(rng) * 0.2f;
    for (float& x : h_dtb) x = dist(rng) * 0.1f;
    for (float& x : h_nw) x = 1.0f + 0.1f * dist(rng);
    for (float& x : h_cst) x = dist(rng) * 0.1f;
    for (float& x : h_rst) x = dist(rng) * 0.05f;

    float *d_qkv = nullptr, *d_z = nullptr, *d_al = nullptr, *d_be = nullptr, *d_wc = nullptr;
    float *d_dtb = nullptr, *d_a = nullptr, *d_nw = nullptr;
    float *d_cst_b = nullptr, *d_rst_b = nullptr, *d_tmp_b = nullptr, *d_out_b = nullptr;
    float *d_cst_s = nullptr, *d_rst_s = nullptr, *d_tmp_s = nullptr, *d_out_s = nullptr;
    CHECK_CUDA(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_z, h_z.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_al, h_al.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_be, h_be.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_wc, h_wc.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dtb, h_dtb.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_a, h_a.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_nw, h_nw.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_cst_b, h_cst.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_rst_b, h_rst.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_tmp_b, h_qkv.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_b, h_z.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_cst_s, h_cst.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_rst_s, h_rst.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_tmp_s, static_cast<std::size_t>(cdim) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_s, h_z.size() * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_z, h_z.data(), h_z.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_al, h_al.data(), h_al.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_be, h_be.data(), h_be.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wc, h_wc.data(), h_wc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dtb, h_dtb.data(), h_dtb.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_cst_b, h_cst.data(), h_cst.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_rst_b, h_rst.data(), h_rst.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_cst_s, h_cst.data(), h_cst.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_rst_s, h_rst.data(), h_rst.size() * sizeof(float), cudaMemcpyHostToDevice));

    gdn_prefill_sigmoid_f32_cuda(d_qkv, d_z, d_al, d_be, d_wc, d_dtb, d_a, d_nw, 1e-6f, kM, kCk, kKh, kVh, kHd,
                                 d_cst_b, d_rst_b, d_tmp_b, d_out_b, nullptr);
    for (int t = 0; t < kM; ++t) {
      gdn_step_sigmoid_f32_cuda(d_qkv + static_cast<std::size_t>(t) * cdim, d_z + static_cast<std::size_t>(t) * vdim,
                                d_al + static_cast<std::size_t>(t) * kVh, d_be + static_cast<std::size_t>(t) * kVh, d_wc,
                                d_dtb, d_a, d_nw, 1e-6f, kCk, kKh, kVh, kHd, d_cst_s, d_rst_s, d_tmp_s,
                                d_out_s + static_cast<std::size_t>(t) * vdim, nullptr);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> ob(h_z.size()), os(h_z.size()), rb(h_rst.size()), rs(h_rst.size());
    CHECK_CUDA(cudaMemcpy(ob.data(), d_out_b, ob.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(os.data(), d_out_s, os.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(rb.data(), d_rst_b, rb.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(rs.data(), d_rst_s, rs.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float out_d = 0.0f, rst_d = 0.0f;
    for (std::size_t i = 0; i < ob.size(); ++i) out_d = std::max(out_d, std::fabs(ob[i] - os[i]));
    for (std::size_t i = 0; i < rb.size(); ++i) rst_d = std::max(rst_d, std::fabs(rb[i] - rs[i]));
    cudaFree(d_qkv); cudaFree(d_z); cudaFree(d_al); cudaFree(d_be); cudaFree(d_wc);
    cudaFree(d_dtb); cudaFree(d_a); cudaFree(d_nw);
    cudaFree(d_cst_b); cudaFree(d_rst_b); cudaFree(d_tmp_b); cudaFree(d_out_b);
    cudaFree(d_cst_s); cudaFree(d_rst_s); cudaFree(d_tmp_s); cudaFree(d_out_s);
    if (out_d != 0.0f || rst_d != 0.0f) {
      std::fprintf(stderr, "FAIL SMEM GDN parity: out_diff=%g rst_diff=%g\n", out_d, rst_d);
      return 1;
    }
    std::printf("  [OK] SMEM GDN prefill parity (M=64, vh=48, hd=128): out_diff=%.3e rst_diff=%.3e\n", out_d, rst_d);
  }

  // 8. TensorCore WMMA BF16-dequant Grouped Elastic MoE parity (4 format triples at M=64 ragged + M=1024 production)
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
      const std::size_t n = v.size();
      std::size_t i = 0;
      for (; i + 8 <= n; i += 8) {
        const std::uint64_t r = next64();
        for (int j = 0; j < 8; ++j) {
          v[i + static_cast<std::size_t>(j)] = static_cast<std::uint8_t>(0x10u + ((r >> (8 * j)) & 0x3fu));
        }
      }
      for (; i < n; ++i) v[i] = static_cast<std::uint8_t>(0x10u + (next64() & 0x3fu));
    };
    auto code_stride = [](ElasticWeightFormat fmt, int out_f, int in_f) -> std::size_t {
      if (fmt == ElasticWeightFormat::Nvfp4) return static_cast<std::size_t>(out_f) * (in_f / 2);
      if (fmt == ElasticWeightFormat::Atlas3) return static_cast<std::size_t>(out_f) * (in_f * 3 / 8);
      return static_cast<std::size_t>(out_f) * (in_f / 4);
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

    auto verify_tc_case = [&](const char* tag, int kM, int kTopK, int kE, int kH, int kFfe, bool ragged,
                              std::uint64_t seed_base) -> bool {
      std::vector<std::int32_t> h_exp(static_cast<std::size_t>(kM) * kTopK);
      std::vector<float> h_w(static_cast<std::size_t>(kM) * kTopK);
      std::uniform_real_distribution<float> wd(0.05f, 0.35f);
      std::uniform_int_distribution<int> ed(ragged ? 5 : 0, ragged ? (kE - 17) : (kE - 1));
      for (int t = 0; t < kM; ++t) {
        std::vector<int> chosen;
        chosen.reserve(static_cast<std::size_t>(kTopK));
        if (ragged) {
          if (t < 49) chosen.push_back(0);
          if (t < 32) chosen.push_back(1);
          if (t < 23) chosen.push_back(2);
          if (t < 16) chosen.push_back(3);
          if (t < 7) chosen.push_back(4);
        } else if (t < 80) {
          chosen.push_back(0);
        }
        while (static_cast<int>(chosen.size()) < kTopK) {
          const int cand = ed(rng);
          if (std::find(chosen.begin(), chosen.end(), cand) == chosen.end()) chosen.push_back(cand);
        }
        float ws = 0.0f;
        for (int k = 0; k < kTopK; ++k) {
          h_exp[static_cast<std::size_t>(t) * kTopK + k] = chosen[static_cast<std::size_t>(k)];
          h_w[static_cast<std::size_t>(t) * kTopK + k] = wd(rng);
          ws += h_w[static_cast<std::size_t>(t) * kTopK + k];
        }
        for (int k = 0; k < kTopK; ++k) h_w[static_cast<std::size_t>(t) * kTopK + k] /= ws;
      }
      std::vector<float> h_x(static_cast<std::size_t>(kM) * kH);
      for (float& v : h_x) v = dist(rng) * 0.25f;
      std::vector<float> h_s2(static_cast<std::size_t>(kE));
      for (int e = 0; e < kE; ++e) h_s2[static_cast<std::size_t>(e)] = 0.02f + 0.0003f * static_cast<float>(e % 64);

      std::int32_t *d_exp = nullptr, *d_off = nullptr, *d_stk = nullptr;
      float *d_w = nullptr, *d_x = nullptr, *d_s2 = nullptr;
      float *d_act_r = nullptr, *d_act_t = nullptr, *d_down_r = nullptr, *d_down_t = nullptr;
      float *d_out_r = nullptr, *d_out_t = nullptr;
      CHECK_CUDA(cudaMalloc(&d_exp, h_exp.size() * sizeof(std::int32_t)));
      CHECK_CUDA(cudaMalloc(&d_off, static_cast<std::size_t>(kE + 1) * sizeof(std::int32_t)));
      CHECK_CUDA(cudaMalloc(&d_stk, h_exp.size() * sizeof(std::int32_t)));
      CHECK_CUDA(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&d_s2, h_s2.size() * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&d_act_r, static_cast<std::size_t>(kM) * kTopK * kFfe * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&d_act_t, static_cast<std::size_t>(kM) * kTopK * kFfe * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&d_down_r, static_cast<std::size_t>(kM) * kTopK * kH * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&d_down_t, static_cast<std::size_t>(kM) * kTopK * kH * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&d_out_r, static_cast<std::size_t>(kM) * kH * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&d_out_t, static_cast<std::size_t>(kM) * kH * sizeof(float)));
      CHECK_CUDA(cudaMemcpy(d_exp, h_exp.data(), h_exp.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(d_s2, h_s2.data(), h_s2.size() * sizeof(float), cudaMemcpyHostToDevice));
      moe_group_tokens_by_expert_cuda(d_exp, kM, kTopK, kE, d_off, d_stk, nullptr);

      std::vector<float> h_ar(static_cast<std::size_t>(kM) * kTopK * kFfe), h_at(h_ar.size());
      std::vector<float> h_or(static_cast<std::size_t>(kM) * kH), h_ot(h_or.size());
      bool ok = true;
      std::uint64_t cseed = seed_base;
      for (const auto& cb : combos) {
        const std::size_t gc_s = code_stride(cb.g, kFfe, kH), uc_s = code_stride(cb.u, kFfe, kH),
                          dc_s = code_stride(cb.d, kH, kFfe);
        const std::size_t gs_s = static_cast<std::size_t>(kFfe) * (kH / 16);
        const std::size_t us_s = static_cast<std::size_t>(kFfe) * (kH / 16);
        const std::size_t ds_s = static_cast<std::size_t>(kH) * (kFfe / 16);
        std::vector<std::uint8_t> hgc(static_cast<std::size_t>(kE) * gc_s), hgs(static_cast<std::size_t>(kE) * gs_s);
        std::vector<std::uint8_t> huc(static_cast<std::size_t>(kE) * uc_s), hus(static_cast<std::size_t>(kE) * us_s);
        std::vector<std::uint8_t> hdc(static_cast<std::size_t>(kE) * dc_s), hds(static_cast<std::size_t>(kE) * ds_s);
        fill_rand_u8_fast(hgc, cseed + 1);
        fill_rand_e4m3_fast(hgs, cseed + 2);
        fill_rand_u8_fast(huc, cseed + 3);
        fill_rand_e4m3_fast(hus, cseed + 4);
        fill_rand_u8_fast(hdc, cseed + 5);
        fill_rand_e4m3_fast(hds, cseed + 6);
        cseed += 19;

        std::uint8_t *d_gc = nullptr, *d_gs = nullptr, *d_uc = nullptr, *d_us = nullptr, *d_dc = nullptr, *d_ds = nullptr;
        CHECK_CUDA(cudaMalloc(&d_gc, hgc.size())); CHECK_CUDA(cudaMalloc(&d_gs, hgs.size()));
        CHECK_CUDA(cudaMalloc(&d_uc, huc.size())); CHECK_CUDA(cudaMalloc(&d_us, hus.size()));
        CHECK_CUDA(cudaMalloc(&d_dc, hdc.size())); CHECK_CUDA(cudaMalloc(&d_ds, hds.size()));
        CHECK_CUDA(cudaMemcpy(d_gc, hgc.data(), hgc.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_gs, hgs.data(), hgs.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_uc, huc.data(), huc.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_us, hus.data(), hus.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_dc, hdc.data(), hdc.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ds, hds.data(), hds.size(), cudaMemcpyHostToDevice));

        elastic_moe_gate_up_swiglu_grouped_f32_cuda(cb.g, d_gc, d_gs, d_s2, gc_s, gs_s, cb.u, d_uc, d_us, d_s2, uc_s,
                                                    us_s, d_off, d_stk, d_x, d_act_r, kTopK, kE, kFfe, kH, nullptr);
        elastic_moe_down_grouped_f32_cuda(cb.d, d_dc, d_ds, d_s2, dc_s, ds_s, d_off, d_stk, d_act_r, d_down_r, kE, kH,
                                          kFfe, nullptr);
        moe_weighted_reduce_topk_f32_cuda(d_exp, d_w, d_down_r, d_out_r, kM, kTopK, kE, kH, nullptr);

        elastic_moe_gate_up_swiglu_grouped_tc_f32_cuda(cb.g, d_gc, d_gs, d_s2, gc_s, gs_s, cb.u, d_uc, d_us, d_s2, uc_s,
                                                       us_s, d_off, d_stk, d_x, d_act_t, kTopK, kE, kFfe, kH, nullptr);
        elastic_moe_down_grouped_tc_f32_cuda(cb.d, d_dc, d_ds, d_s2, dc_s, ds_s, d_off, d_stk, d_act_t, d_down_t, kE,
                                             kH, kFfe, nullptr);
        moe_weighted_reduce_topk_f32_cuda(d_exp, d_w, d_down_t, d_out_t, kM, kTopK, kE, kH, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());

        CHECK_CUDA(cudaMemcpy(h_ar.data(), d_act_r, h_ar.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_at.data(), d_act_t, h_at.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_or.data(), d_out_r, h_or.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_ot.data(), d_out_t, h_ot.size() * sizeof(float), cudaMemcpyDeviceToHost));

        cudaFree(d_gc); cudaFree(d_gs); cudaFree(d_uc); cudaFree(d_us); cudaFree(d_dc); cudaFree(d_ds);

        float act_abs = 0.0f, act_rmax = 1e-6f, out_abs = 0.0f, out_rmax = 1e-6f;
        for (std::size_t i = 0; i < h_ar.size(); ++i) {
          if (!std::isfinite(h_at[i])) {
            std::fprintf(stderr, "FAIL TC WMMA MoE [%s] %s nonfinite act_out at %zu\n", tag, cb.name, i);
            ok = false;
            break;
          }
          act_abs = std::max(act_abs, std::fabs(h_ar[i] - h_at[i]));
          act_rmax = std::max(act_rmax, std::fabs(h_ar[i]));
        }
        for (std::size_t i = 0; i < h_or.size(); ++i) {
          if (!std::isfinite(h_ot[i])) {
            std::fprintf(stderr, "FAIL TC WMMA MoE [%s] %s nonfinite out at %zu\n", tag, cb.name, i);
            ok = false;
            break;
          }
          out_abs = std::max(out_abs, std::fabs(h_or[i] - h_ot[i]));
          out_rmax = std::max(out_rmax, std::fabs(h_or[i]));
        }
        const float act_rel = act_abs / act_rmax;
        const float out_rel = out_abs / out_rmax;
        if (act_rel > 0.015f || out_rel > 0.015f) {
          std::fprintf(stderr, "FAIL TC WMMA MoE [%s] %s: act_rel=%g out_rel=%g > 0.015\n", tag, cb.name, act_rel,
                       out_rel);
          ok = false;
        } else {
          std::printf("  [OK] TC WMMA MoE [%s] %-20s: act_rel=%.5f out_rel=%.5f\n", tag, cb.name, act_rel, out_rel);
        }
        if (!ok) break;
      }

      cudaFree(d_exp); cudaFree(d_off); cudaFree(d_stk); cudaFree(d_w); cudaFree(d_x); cudaFree(d_s2);
      cudaFree(d_act_r); cudaFree(d_act_t); cudaFree(d_down_r); cudaFree(d_down_t); cudaFree(d_out_r); cudaFree(d_out_t);
      return ok;
    };

    if (!verify_tc_case("M=64 ragged", 64, 10, 64, 256, 128, true, 4001ull)) return 1;
    if (!verify_tc_case("M=1024 prod", 1024, 10, 512, 2560, 640, false, 5001ull)) return 1;
  }

  std::printf("PASS eval_thermal_kv_qwen4exp --mode unit\n");
  return 0;
}

// Build fresh-seed filler tokens strictly using Qwen's own tokenizer (NEVER Inkling token IDs!).
std::vector<std::int32_t> build_qwen_filler_pool(const ingine::text::Tokenizer& tok, std::uint64_t seed) {
  static const char* kTopics[] = {
      "coastal tidal gauge telemetry", "alpine glacial core stratigraphy", "orbital magnetometer calibration",
      "benthic sediment spectroscopy", "boreal peatland carbon flux", "seismograph array triangulation",
      "photovoltaic inverter harmonics", "ceramic kiln thermal gradient", "hydrological watershed runoff",
      "wind tunnel boundary layer", "acoustical chamber reverberation", "geothermal brine mineral assay",
      "botanical herbarium indexing", "estuarine salinity stratification", "lichen growth chronology",
      "synchrotron beamline optics",
  };
  static const char* kRegions[] = {
      "North Sector", "East Basin", "South Ridge", "West Shelf", "High Plateau", "Central Valley",
      "Outer Archipelago", "Subpolar Trench",
  };
  std::mt19937_64 rng(seed ^ 0x517cc1b727220a95ULL);
  std::vector<std::int32_t> pool;
  pool.reserve(32768);
  for (int i = 0; i < 420; ++i) {
    const char* topic = kTopics[rng() % (sizeof(kTopics) / sizeof(kTopics[0]))];
    const char* region = kRegions[rng() % (sizeof(kRegions) / sizeof(kRegions[0]))];
    const int log_num = 10000 + static_cast<int>(rng() % 89000);
    const int station = 10 + static_cast<int>(rng() % 89);
    const double val_a = 10.0 + static_cast<double>(rng() % 9000) / 100.0;
    const double val_b = 0.1 + static_cast<double>(rng() % 450) / 100.0;
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "Field Log %d (%s, Station %d): Routine %s survey recorded mean index %.2f with variance %.2f. "
                  "Standard archival notes confirm nominal instrument drift and stable baseline conditions across "
                  "all auxiliary channels for this observation cycle.\n",
                  log_num, region, station, topic, val_a, val_b);
    const auto ids = tok.encode(buf, false);
    pool.insert(pool.end(), ids.begin(), ids.end());
  }
  return pool;
}

void extract_qwen_chat_wrapper(const ingine::text::ChatFormat& fmt, std::vector<std::int32_t>& user_prefix,
                               std::vector<std::int32_t>& assistant_suffix) {
  ingine::text::ChatOptions copts;
  copts.enable_thinking = false;
  const std::string sentinel = "QWEN4EXP_THERMAL_SENTINEL_73915";
  const auto rendered = fmt.render(Json::array({{{"role", "user"}, {"content", sentinel}}}), Json::array(), copts);
  const auto marker = fmt.tokenizer().encode(sentinel, false);
  auto it = std::search(rendered.ids.begin(), rendered.ids.end(), marker.begin(), marker.end());
  if (it == rendered.ids.end()) {
    throw std::runtime_error("failed to locate sentinel inside Qwen4Exp ChatFormat render");
  }
  user_prefix.assign(rendered.ids.begin(), it);
  assistant_suffix.assign(it + static_cast<std::ptrdiff_t>(marker.size()), rendered.ids.end());
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
#if defined(__GLIBC__)
  // Keep 2 MiB DeepMetalMultiStore page payloads directly mmap/munmap'd across worker threads
  // so glibc dynamic M_MMAP_THRESHOLD inflation cannot trap multi-GiB freed stores between arms.
  mallopt(M_MMAP_THRESHOLD, 128 * 1024);
#endif
  std::string mode = "unit";
  std::filesystem::path model_dir;
  std::string ctxs_csv = "65536,262144,524288";
  std::string modes_csv = "raw_pos,compact_pos";
  std::string devices_csv;
  std::string out_json;
  int device_id = 0;
  int split_layer = 0;
  int vram_max = 20480;
  int vram_target = 14336;
  int max_ctx = 24576;
  int prefill_chunk = 128;
  int n_sinks = 64;
  int recent_tail = 4096;
  int micro_page = 256;
  int top_k = 8;
  int decode_tokens = 48;
  double needle_depth = 0.25;
  bool nope_only = false;
  bool tc_prefill = true;
  bool async_compaction = true;
  bool h256_kv = false;
  std::uint64_t seed = 20261129ULL;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--mode" && i + 1 < argc) mode = argv[++i];
    else if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
    else if (a == "--ctxs" && i + 1 < argc) ctxs_csv = argv[++i];
    else if (a == "--modes" && i + 1 < argc) modes_csv = argv[++i];
    else if (a == "--output" && i + 1 < argc) out_json = argv[++i];
    else if (a == "--device" && i + 1 < argc) device_id = std::atoi(argv[++i]);
    else if (a == "--devices" && i + 1 < argc) devices_csv = argv[++i];
    else if (a == "--split-layer" && i + 1 < argc) split_layer = std::atoi(argv[++i]);
    else if (a == "--vram-max" && i + 1 < argc) vram_max = std::atoi(argv[++i]);
    else if (a == "--vram-target" && i + 1 < argc) vram_target = std::atoi(argv[++i]);
    else if (a == "--max-ctx" && i + 1 < argc) max_ctx = std::atoi(argv[++i]);
    else if (a == "--prefill-chunk" && i + 1 < argc) prefill_chunk = std::atoi(argv[++i]);
    else if (a == "--sinks" && i + 1 < argc) n_sinks = std::atoi(argv[++i]);
    else if (a == "--recent-tail" && i + 1 < argc) recent_tail = std::atoi(argv[++i]);
    else if (a == "--micro-page" && i + 1 < argc) micro_page = std::atoi(argv[++i]);
    else if (a == "--top-k" && i + 1 < argc) top_k = std::atoi(argv[++i]);
    else if (a == "--decode-tokens" && i + 1 < argc) decode_tokens = std::atoi(argv[++i]);
    else if (a == "--needle-depth" && i + 1 < argc) needle_depth = std::atof(argv[++i]);
    else if (a == "--seed" && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 10);
    else if (a == "--nope-only") nope_only = true;
    else if (a == "--tc-prefill") tc_prefill = true;
    else if (a == "--no-tc-prefill") tc_prefill = false;
    else if (a == "--async-compaction") async_compaction = true;
    else if (a == "--sync-compaction") async_compaction = false;
    else if (a == "--h256-kv") h256_kv = true;
    else if (a == "--no-h256-kv") h256_kv = false;
  }

  if (mode == "unit") {
    return run_gpu_unit_suite(device_id);
  }
  if (mode != "dev-rope-ab") {
    std::fprintf(stderr, "Unknown --mode '%s' (expected unit or dev-rope-ab)\n", mode.c_str());
    return 2;
  }
  if (model_dir.empty()) {
    std::fprintf(stderr, "dev-rope-ab requires --model-dir <qwen4exp_dir>\n");
    return 2;
  }

  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    std::printf("skip: no CUDA device visible\n");
    return 77;
  }

  std::vector<int> device_ids;
  if (!devices_csv.empty()) {
    for (const auto& s : split_csv(devices_csv)) device_ids.push_back(std::atoi(s.c_str()));
  }
  const int primary_dev = device_ids.empty() ? device_id : device_ids[0];
  cudaDeviceProp prop{};
  CHECK_CUDA(cudaGetDeviceProperties(&prop, primary_dev));

  const std::string dev_label = devices_csv.empty() ? std::to_string(primary_dev) : devices_csv;
  std::printf("===========================================================================\n");
  std::printf("DEV / UNSEALED Qwen3.8-Flash-Next (qwen4exp) Thermal KV RoPE A/B\n");
  std::printf("  GPU0: %s (sm_%d%d), devices=%s, model_dir=%s\n", prop.name, prop.major, prop.minor, dev_label.c_str(),
              model_dir.c_str());
  std::printf("  vram_max=%d vram_target=%d max_ctx=%d chunk=%d tc_prefill=%d top_k=%d nope_only=%d seed=%llu\n",
              vram_max, vram_target, max_ctx, prefill_chunk, tc_prefill ? 1 : 0, top_k, nope_only ? 1 : 0,
              static_cast<unsigned long long>(seed));
  std::printf("  Policy: own Qwen tokenizer + fresh-seed dev prompt (craig-work C18)\n");
  std::printf("===========================================================================\n");

  const auto fmt = ingine::text::ChatFormat::load(model_dir);
  std::vector<std::int32_t> user_prefix, assistant_suffix;
  extract_qwen_chat_wrapper(fmt, user_prefix, assistant_suffix);
  const auto filler_pool = build_qwen_filler_pool(fmt.tokenizer(), seed);

  // Fresh-seed needle + query strictly tokenized with Qwen's own tokenizer.
  const std::string vault_code = "KESTREL-942";
  const std::string token_code = "AMBER-QUARTZ-5193";
  const std::string intro_text =
      "You are reading a long archival log followed by one factual question at the end. "
      "Answer strictly from the archival records with exact alphanumeric codes.\n\n";
  const std::string needle_text =
      "\nARCHIVAL RECORD [MERIDIAN-7841]: Project Meridian assigned Lead Engineer Dr. Helena Voss to "
      "calibration vault " + vault_code + " with verification token " + token_code + ".\n\n";
  const std::string query_text =
      "\n\nQuestion: In ARCHIVAL RECORD [MERIDIAN-7841] for Project Meridian and Lead Engineer Dr. Helena Voss, "
      "what is the exact calibration vault and verification token? Reply concisely with both exact codes.";

  const auto intro_ids = fmt.tokenizer().encode(intro_text, false);
  const auto needle_ids = fmt.tokenizer().encode(needle_text, false);
  const auto query_body_ids = fmt.tokenizer().encode(query_text, false);
  std::vector<std::int32_t> query_ids;
  query_ids.reserve(query_body_ids.size() + assistant_suffix.size());
  query_ids.insert(query_ids.end(), query_body_ids.begin(), query_body_ids.end());
  query_ids.insert(query_ids.end(), assistant_suffix.begin(), assistant_suffix.end());

  Qwen4ExpGpuLoadOptions lopt;
  lopt.model_dir = model_dir;
  lopt.max_ctx = max_ctx;
  lopt.device_id = primary_dev;
  lopt.device_ids = device_ids;
  lopt.split_layer = split_layer;
  lopt.verify_pins = false;
  lopt.prefix_cache = false;
  lopt.kv_bf16 = true;
  lopt.prefill_chunk = prefill_chunk;
  lopt.use_tc_prefill = tc_prefill;

  Qwen4ExpGpuBackend backend(lopt);
  auto* sess = dynamic_cast<Qwen4ExpGpuSession*>(backend.acquire_session(0));
  if (!sess) {
    std::fprintf(stderr, "failed to acquire Qwen4ExpGpuSession\n");
    return 2;
  }
  const auto& ls = backend.load_stats();
  std::printf("[load] schema=%s tc_prefill=%d all_experts_resident=%d dense=%.2f GiB experts=%.2f GiB "
              "kv_state=%.2f GiB scratch=%.2f GiB load=%.1fs\n",
              backend.state_identity().checkpoint.schema_variant.c_str(), tc_prefill ? 1 : 0,
              ls.all_experts_resident ? 1 : 0, double(ls.dense_device_bytes) / double(1ull << 30),
              double(ls.expert_device_bytes) / double(1ull << 30),
              double(ls.kv_state_device_bytes) / double(1ull << 30),
              double(ls.scratch_device_bytes) / double(1ull << 30), ls.load_ms / 1000.0);

  ThermalKvGeometry geom = ThermalKvGeometry::qwen4exp_flash_next();
  const auto& mc = backend.config();
  geom.num_full_layers = mc.num_full_layers;
  geom.num_q_heads = mc.num_attention_heads;
  geom.num_kv_heads = mc.num_key_value_heads;
  geom.head_dim = mc.head_dim;
  geom.rotary_dim = mc.rotary_dim;
  geom.rope_theta = static_cast<double>(mc.rope_theta);
  geom.native_max_ctx = mc.max_position_embeddings;
  geom.aux_idx_dim = (mc.indexer_key_length > 0 && mc.indexer_key_length % 32 == 0) ? mc.indexer_key_length : 0;
  geom.micro_page_tokens = micro_page;
  geom.hadamard_h256_kv = h256_kv;

  std::vector<int> ctxs;
  for (const auto& s : split_csv(ctxs_csv)) ctxs.push_back(std::atoi(s.c_str()));
  struct ModeSpec {
    std::string label;
    SparseRopeMode rmode = SparseRopeMode::RawLogicalPos;
    bool uncompacted = false;
  };
  std::vector<ModeSpec> modes;
  for (const auto& s : split_csv(modes_csv)) {
    if (s == "uncompacted" || s == "full") {
      modes.push_back(ModeSpec{"uncompacted", SparseRopeMode::RawLogicalPos, true});
    } else {
      const SparseRopeMode rm = parse_sparse_rope_mode(s);
      modes.push_back(ModeSpec{to_string(rm), rm, false});
    }
  }

  std::vector<std::int32_t> stop_ids = fmt.stop_ids();
  if (stop_ids.empty()) {
    stop_ids = {248044, 248046};
  }

  Json report;
  report["dev_only"] = true;
  report["sealed"] = false;
  report["model_family"] = "qwen4exp";
  report["policy_note"] =
      "DEV / UNSEALED engineering A/B using Qwen4Exp native tokenizer & fresh-seed prompt (craig-work C18)";
  report["gpu_name"] = prop.name;
  report["sm"] = std::to_string(prop.major) + "." + std::to_string(prop.minor);
  report["device_ids"] = ls.device_ids;
  report["model_dir"] = model_dir.string();
  report["schema_variant"] = backend.state_identity().checkpoint.schema_variant;
  report["all_experts_resident"] = ls.all_experts_resident;
  report["use_tc_prefill"] = tc_prefill;
  report["async_compaction"] = async_compaction;
  report["hadamard_h256_kv"] = h256_kv;
  report["prefill_chunk"] = prefill_chunk;
  report["vram_max_tokens"] = vram_max;
  report["vram_target_tokens"] = vram_target;
  report["max_ctx"] = max_ctx;
  report["rehydrate_top_k"] = top_k;
  report["aux_idx_dim"] = geom.aux_idx_dim;
  report["nope_only_scoring"] = nope_only;
  report["seed"] = seed;
  report["runs"] = Json::array();

  for (int target_ctx : ctxs) {
    // Build exact `target_ctx`-token document with needle at `needle_depth`.
    std::vector<std::int32_t> doc_ids;
    doc_ids.reserve(static_cast<std::size_t>(target_ctx));
    doc_ids.insert(doc_ids.end(), user_prefix.begin(), user_prefix.end());
    doc_ids.insert(doc_ids.end(), intro_ids.begin(), intro_ids.end());

    const int needle_target = std::max<int>(static_cast<int>(doc_ids.size()) + micro_page,
                                            static_cast<int>(static_cast<double>(target_ctx) * needle_depth));
    std::size_t fp = 0;
    while (static_cast<int>(doc_ids.size()) < needle_target) {
      doc_ids.push_back(filler_pool[fp % filler_pool.size()]);
      ++fp;
    }
    const std::int64_t needle_pos_begin = static_cast<std::int64_t>(doc_ids.size());
    doc_ids.insert(doc_ids.end(), needle_ids.begin(), needle_ids.end());
    const std::int64_t needle_pos_end = static_cast<std::int64_t>(doc_ids.size());
    while (static_cast<int>(doc_ids.size()) < target_ctx) {
      doc_ids.push_back(filler_pool[fp % filler_pool.size()]);
      ++fp;
    }
    doc_ids.resize(static_cast<std::size_t>(target_ctx));

    for (const ModeSpec& ms : modes) {
      if (ms.uncompacted && target_ctx + static_cast<int>(query_ids.size()) + decode_tokens > max_ctx) {
        std::printf("[ctx=%7d mode=%-11s] SKIP (exceeds max_ctx=%d)\n", target_ctx, ms.label.c_str(), max_ctx);
        continue;
      }
      Qwen4ExpThermalConfig cfg;
      cfg.rope_mode = ms.rmode;
      cfg.vram_max_tokens = ms.uncompacted ? (max_ctx - static_cast<int>(query_ids.size()) - decode_tokens) : vram_max;
      cfg.vram_target_tokens = ms.uncompacted ? std::max(micro_page, cfg.vram_max_tokens - micro_page) : vram_target;
      cfg.n_sinks = n_sinks;
      cfg.recent_tail = recent_tail;
      cfg.micro_page_tokens = micro_page;
      cfg.rehydrate_top_k = ms.uncompacted ? 0 : top_k;
      cfg.async_compaction = async_compaction;
      cfg.retrieval.nope_only_scoring = nope_only;

      DeepMetalMultiStore store(geom, cfg.host_ram_cap_bytes);
      Qwen4ExpThermalStats stats;
      backend.stream_prefill_thermal(*sess, doc_ids, cfg, store, stats, true);

      std::vector<std::int32_t> out_toks;
      backend.rehydrate_and_generate_thermal(*sess, query_ids, decode_tokens, stop_ids, cfg, store, out_toks, stats);

      const std::string answer = fmt.tokenizer().decode(out_toks);
      const bool vault_hit = (answer.find(vault_code) != std::string::npos);
      const bool token_hit = (answer.find(token_code) != std::string::npos);

      bool needle_page_hit = false;
      int needle_rank = -1;
      int needle_hop = 0;
      for (std::size_t hi = 0; hi < stats.retrieved_hits.size(); ++hi) {
        const auto& h = stats.retrieved_hits[hi];
        if (h.logical_start < needle_pos_end && h.logical_end > needle_pos_begin) {
          needle_page_hit = true;
          needle_rank = static_cast<int>(hi) + 1;
          needle_hop = h.hop_pass;
          break;
        }
      }

      const double stream_tok_s = stats.stream_prefill_ms > 0.0
                                      ? (double(stats.logical_tokens_streamed) / (stats.stream_prefill_ms / 1000.0))
                                      : 0.0;
      const double decode_tok_s = stats.decode_ms > 0.0
                                      ? (double(out_toks.size()) / (stats.decode_ms / 1000.0))
                                      : 0.0;

      std::printf("[ctx=%7d mode=%-11s] stream=%.0f tok/s (compact=%.1fms/%d bg=%.1fms wait=%.1fms) rehyd=%dp/%dtk needle_ret=%s(r=%d,h=%d) "
                  "vault=%s token=%s finite=%d/%d dec=%.1f tok/s ram=%.1fMiB\n",
                  target_ctx, ms.label.c_str(), stream_tok_s, stats.compact_ms, stats.compactions,
                  stats.async_park_ms, stats.async_wait_ms,
                  stats.pages_rehydrated, stats.tokens_rehydrated, needle_page_hit ? "YES" : "NO", needle_rank,
                  needle_hop, vault_hit ? "PASS" : "FAIL", token_hit ? "PASS" : "FAIL", stats.finite_decode_steps,
                  stats.finite_decode_steps + stats.nonfinite_decode_steps, decode_tok_s,
                  double(stats.parked_ram_bytes) / double(1ull << 20));
      std::printf("    answer: %s\n", answer.c_str());

      report["runs"].push_back({
          {"ctx", target_ctx},
          {"rope_mode", ms.label},
          {"needle_pos_begin", needle_pos_begin},
          {"needle_pos_end", needle_pos_end},
          {"compactions", stats.compactions},
          {"pages_parked", stats.pages_parked},
          {"pages_rehydrated", stats.pages_rehydrated},
          {"tokens_rehydrated", stats.tokens_rehydrated},
          {"needle_page_retrieved", needle_page_hit},
          {"needle_rank", needle_rank},
          {"needle_hop_pass", needle_hop},
          {"vault_hit", vault_hit},
          {"token_hit", token_hit},
          {"exact_both_hit", vault_hit && token_hit},
          {"finite_decode_steps", stats.finite_decode_steps},
          {"nonfinite_decode_steps", stats.nonfinite_decode_steps},
          {"stream_prefill_ms", stats.stream_prefill_ms},
          {"stream_prefill_tok_s", stream_tok_s},
          {"compact_ms", stats.compact_ms},
          {"async_park_ms", stats.async_park_ms},
          {"async_wait_ms", stats.async_wait_ms},
          {"query_probe_ms", stats.query_probe_ms},
          {"retrieve_ms", stats.retrieve_ms},
          {"rehydrate_splice_ms", stats.rehydrate_splice_ms},
          {"query_answer_prefill_ms", stats.query_answer_prefill_ms},
          {"decode_ms", stats.decode_ms},
          {"decode_tok_s", decode_tok_s},
          {"active_vram_tokens", stats.active_vram_tokens},
          {"parked_ram_tokens", stats.parked_ram_tokens},
          {"parked_ram_bytes", stats.parked_ram_bytes},
          {"kv_compression_ratio", stats.footprint.kv_compression_ratio},
          {"generated_tokens", out_toks.size()},
          {"generated_text", answer},
      });
      if (!out_json.empty()) {
        std::ofstream f(out_json);
        f << report.dump(2) << "\n";
      }
      store.clear();
#if defined(__GLIBC__)
      malloc_trim(0);
#endif
    }
  }

  if (!out_json.empty()) {
    std::ofstream f(out_json);
    f << report.dump(2) << "\n";
    std::printf("[report] wrote %s\n", out_json.c_str());
  }
  std::printf("eval_thermal_kv_qwen4exp: DONE\n");
  return 0;
}
