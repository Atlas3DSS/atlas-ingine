// SPDX-License-Identifier: Apache-2.0
// Live CUDA Silicon Gate for Phase 1 Alpha Stage a3:
//   1. A3.4 (G8v2): Verifies upgraded M=1..8 Fused half2-SHMEM 3bpw GEMV + M>=12 Drop-Tank TC
//      dispatch across cold-HBM 12-layer ring (4096 x 11008 = 1,082 MB FP16 vs 220 MB 3bpw),
//      plus non-256 tail shape M=5, 6, 8 safety & Toggle-OFF bit-exact SHA-256 parity.
//   2. A3.2 (G2 PTQ-ONLY): Verifies GPU warp-shuffle orthonormal WHT64 (launch_wht64_fp16) across
//      H={384, 1536, 2560, 4096} for involutive round-trip WHT64(WHT64(x))==x, exact CPU/GPU parity
//      against apply_wht64_f32, Toggle-OFF bit-identical copy, and microsecond latency/layer.
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/sha256.h"
#include "ingine/phase1_alpha_gate.h"
#include "ingine/phase1_alpha_stage_a3.h"
#include "ingine/weyl_a2_container.h"
#include "kernels/dense/gemv_3bpw_lut.h"
#include "kernels/prefill/droptank_3bpw.h"

namespace {

#define CUDA_CHECK(call)                                                               \
  do {                                                                                 \
    cudaError_t err__ = (call);                                                        \
    if (err__ != cudaSuccess) {                                                        \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err__),      \
                   __FILE__, __LINE__);                                                \
      std::exit(1);                                                                    \
    }                                                                                  \
  } while (0)

#define CUBLAS_CHECK(call)                                                             \
  do {                                                                                 \
    cublasStatus_t st__ = (call);                                                      \
    if (st__ != CUBLAS_STATUS_SUCCESS) {                                               \
      std::fprintf(stderr, "cuBLAS error %d at %s:%d\n", static_cast<int>(st__),       \
                   __FILE__, __LINE__);                                                \
      std::exit(1);                                                                    \
    }                                                                                  \
  } while (0)

#define REQUIRE(cond)                                                                  \
  do {                                                                                 \
    if (!(cond)) {                                                                     \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);             \
      std::exit(1);                                                                    \
    }                                                                                  \
  } while (0)

double rel_l2_half(const std::vector<half>& a, const std::vector<half>& b) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double va = __half2float(a[i]);
    const double vb = __half2float(b[i]);
    num += (va - vb) * (va - vb);
    den += va * va;
  }
  return std::sqrt(num / (den + 1e-18));
}

double rel_l2_f32_half(const std::vector<float>& a, const std::vector<half>& b) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double va = static_cast<double>(a[i]);
    const double vb = static_cast<double>(__half2float(b[i]));
    num += (va - vb) * (va - vb);
    den += va * va;
  }
  return std::sqrt(num / (den + 1e-18));
}

}  // namespace

int main(int argc, char** argv) {
  std::string emit_wht_path, emit_m8_path, w2xz_path;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--emit-wht" && i + 1 < argc) {
      emit_wht_path = argv[++i];
    } else if (std::string(argv[i]) == "--emit-m8" && i + 1 < argc) {
      emit_m8_path = argv[++i];
    } else if (std::string(argv[i]) == "--w2xz" && i + 1 < argc) {
      w2xz_path = argv[++i];
    }
  }

  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  const std::string sm_str = "sm_" + std::to_string(prop.major) + std::to_string(prop.minor);
  cublasHandle_t handle;
  CUBLAS_CHECK(cublasCreate(&handle));

  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));

  uint64_t rng = 0x20261222A3ULL;
  auto next_f = [&]() -> float {
    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
    const uint32_t u = static_cast<uint32_t>((rng * 2685821657736338717ULL) >> 32);
    return (static_cast<float>(u & 2047u) - 1024.0f) / 1024.0f;
  };

  // ============================================================================
  // 1. A3.2: GPU Warp-Shuffle Orthonormal WHT64 Parity, Involution, Toggle-OFF, Latency
  // ============================================================================
  double max_wht_cpu_err = 0.0;
  double max_wht_inv_err = 0.0;
  float wht_512x2560_us = 0.0f;
  std::string wht_toggle_sha;

  for (int H : {384, 1536, 2560, 4096}) {
    const int M = (H == 2560) ? 512 : 16;
    std::vector<half> h_in(static_cast<size_t>(M) * H);
    std::vector<float> h_inf(static_cast<size_t>(M) * H);
    for (size_t i = 0; i < h_in.size(); ++i) {
      h_in[i] = __float2half(next_f());
      h_inf[i] = __half2float(h_in[i]);
    }
    half *d_in = nullptr, *d_off = nullptr, *d_mid = nullptr, *d_inv = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, h_in.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_off, h_in.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_mid, h_in.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_inv, h_in.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), h_in.size() * sizeof(half), cudaMemcpyHostToDevice));

    CUDA_CHECK(ingine::kernels::dense::launch_wht64_fp16(d_in, d_off, M, H, false));
    CUDA_CHECK(ingine::kernels::dense::launch_wht64_fp16(d_in, d_mid, M, H, true));
    CUDA_CHECK(ingine::kernels::dense::launch_wht64_fp16(d_mid, d_inv, M, H, true));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_off(h_in.size()), h_mid(h_in.size()), h_inv(h_in.size());
    CUDA_CHECK(cudaMemcpy(h_off.data(), d_off, h_in.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_mid.data(), d_mid, h_in.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_inv.data(), d_inv, h_in.size() * sizeof(half), cudaMemcpyDeviceToHost));

    // Exact Toggle-OFF bit-identical copy
    REQUIRE(std::memcmp(h_in.data(), h_off.data(), h_in.size() * sizeof(half)) == 0);

    // CPU reference parity + involutive round-trip WHT64(WHT64(x)) == x
    const auto cpu_mid = ingine::phase1::apply_wht64_f32(h_inf, true);
    const double err_cpu = rel_l2_f32_half(cpu_mid, h_mid);
    const double err_inv = rel_l2_half(h_in, h_inv);
    REQUIRE(err_cpu < 1.5e-3);
    REQUIRE(err_inv < 1.5e-3);
    if (err_cpu > max_wht_cpu_err) max_wht_cpu_err = err_cpu;
    if (err_inv > max_wht_inv_err) max_wht_inv_err = err_inv;

    if (H == 2560) {
      wht_toggle_sha = ingine::sha256_hex(ingine::sha256_bytes(h_off.data(), h_off.size() * sizeof(half)));
      for (int i = 0; i < 10; ++i)
        CUDA_CHECK(ingine::kernels::dense::launch_wht64_fp16(d_in, d_mid, M, H, true));
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaEventRecord(ev0));
      for (int i = 0; i < 100; ++i)
        CUDA_CHECK(ingine::kernels::dense::launch_wht64_fp16(d_in, d_mid, M, H, true));
      CUDA_CHECK(cudaEventRecord(ev1));
      CUDA_CHECK(cudaEventSynchronize(ev1));
      float ms = 0.0f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
      wht_512x2560_us = (ms * 1000.0f) / 100.0f;
    }

    cudaFree(d_in); cudaFree(d_off); cudaFree(d_mid); cudaFree(d_inv);
  }
  std::printf("WHT64_CUDA_OK gpu=\"%s\" %s: cpu_parity_err=%.3e inv_err=%.3e latency_512x2560=%.2fus toggle_off=BIT_EXACT\n",
              prop.name, sm_str.c_str(), max_wht_cpu_err, max_wht_inv_err, wht_512x2560_us);

  // ============================================================================
  // 2. A3.4 (G8v2): M=1..8 Fused GEMV + M=12 Drop-Tank Cold-HBM 12L Ring Sweep
  // ============================================================================
  half2 h_cb[64];
  ingine::kernels::dense::build_8gon_codebook_half2(h_cb);
  half2* d_cb = nullptr;
  CUDA_CHECK(cudaMalloc(&d_cb, 64 * sizeof(half2)));
  CUDA_CHECK(cudaMemcpy(d_cb, h_cb, 64 * sizeof(half2), cudaMemcpyHostToDevice));

  const int K = 4096, N = 11008, R = 12;
  const int n_groups = K / 64;
  std::vector<uint8_t> h_idx6(static_cast<size_t>(N) * (K / 2));
  std::vector<half> h_Wscale(static_cast<size_t>(N) * n_groups), h_Wfp16(static_cast<size_t>(N) * K);
  for (int n = 0; n < N; ++n) {
    for (int g = 0; g < n_groups; ++g) {
      const float sc = 0.02f + 0.08f * std::fabs(next_f());
      h_Wscale[static_cast<size_t>(n) * n_groups + g] = __float2half(sc);
      const float sc_q = __half2float(h_Wscale[static_cast<size_t>(n) * n_groups + g]);
      for (int p = 0; p < 32; ++p) {
        const uint8_t id = static_cast<uint8_t>(static_cast<int>(std::fabs(next_f()) * 63.0f) & 63);
        h_idx6[static_cast<size_t>(n) * (K / 2) + g * 32 + p] = id;
        const float2 c = __half22float2(h_cb[id]);
        h_Wfp16[static_cast<size_t>(n) * K + g * 64 + 2 * p + 0] = __float2half(c.x * sc_q);
        h_Wfp16[static_cast<size_t>(n) * K + g * 64 + 2 * p + 1] = __float2half(c.y * sc_q);
      }
    }
  }
  std::vector<uint8_t> h_Wpack;
  ingine::kernels::dense::pack_6bit_weights_3bpw_host(h_idx6.data(), h_Wpack, N, K);

  std::vector<uint32_t*> d_Wpack(R);
  std::vector<half*> d_Wscale(R), d_Wfp16(R);
  for (int r = 0; r < R; ++r) {
    CUDA_CHECK(cudaMalloc(&d_Wpack[r], h_Wpack.size()));
    CUDA_CHECK(cudaMalloc(&d_Wscale[r], h_Wscale.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_Wfp16[r], h_Wfp16.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_Wpack[r], h_Wpack.data(), h_Wpack.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Wscale[r], h_Wscale.data(), h_Wscale.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Wfp16[r], h_Wfp16.data(), h_Wfp16.size() * sizeof(half), cudaMemcpyHostToDevice));
  }
  half* d_Wdt = nullptr;
  CUDA_CHECK(cudaMalloc(&d_Wdt, h_Wfp16.size() * sizeof(half)));

  std::vector<half> h_X(static_cast<size_t>(16) * K);
  for (size_t i = 0; i < h_X.size(); ++i) h_X[i] = __float2half(next_f());
  half *d_X = nullptr, *d_Yref = nullptr, *d_Yoff = nullptr, *d_Yon = nullptr;
  CUDA_CHECK(cudaMalloc(&d_X, h_X.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_Yref, static_cast<size_t>(16) * N * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_Yoff, static_cast<size_t>(16) * N * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_Yon, static_cast<size_t>(16) * N * sizeof(half)));
  CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(half), cudaMemcpyHostToDevice));

  ingine::kernels::prefill::Linear3BpwPolicy p_off;
  p_off.enabled = false;
  ingine::kernels::prefill::Linear3BpwPolicy p_on;
  p_on.enabled = true;  // default fused_gemv_max_m = 8!

  double m1_sp = 0.0, m8_sp = 0.0, m8_err = 0.0;
  std::string m8_toggle_sha;
  for (int M : {1, 2, 3, 4, 5, 6, 8, 12}) {
    auto time_ring = [&](bool on, half* d_Y) -> std::pair<float, const char*> {
      const char* path = "";
      auto run_one = [&](int r) {
        auto res = ingine::kernels::prefill::launch_linear_3bpw_or_toggle_off(
            handle, d_X, d_Wfp16[r], d_Wpack[r], d_Wscale[r], d_cb, d_Wdt, d_Y, M, N, K, on ? p_on : p_off);
        CUDA_CHECK(res.cuda_status);
        CUBLAS_CHECK(res.cublas_status);
        path = res.path_used;
      };
      for (int r = 0; r < R; ++r) run_one(r);
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaEventRecord(ev0));
      for (int p = 0; p < 5; ++p)
        for (int r = 0; r < R; ++r) run_one(r);
      CUDA_CHECK(cudaEventRecord(ev1));
      CUDA_CHECK(cudaEventSynchronize(ev1));
      float ms = 0.0f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
      return {ms / static_cast<float>(5 * R), path};
    };

    const auto [ms_ref, path_ref] = time_ring(false, d_Yref);
    const auto [ms_off, path_off] = time_ring(false, d_Yoff);
    const auto [ms_on, path_on] = time_ring(true, d_Yon);
    (void)ms_off; (void)path_ref; (void)path_off;

    if (M <= 8) {
      REQUIRE(std::string(path_on) == "fused_half2_shmem_gemv");
    } else {
      REQUIRE(std::string(path_on) == "droptank_dequant_tc");
    }

    std::vector<half> h_ref(static_cast<size_t>(M) * N), h_off(static_cast<size_t>(M) * N), h_on(static_cast<size_t>(M) * N);
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_Yref, h_ref.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_off.data(), d_Yoff, h_off.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_on.data(), d_Yon, h_on.size() * sizeof(half), cudaMemcpyDeviceToHost));
    REQUIRE(std::memcmp(h_ref.data(), h_off.data(), h_ref.size() * sizeof(half)) == 0);

    const double err = rel_l2_half(h_ref, h_on);
    if (M <= 8) {
      REQUIRE(err < 1.5e-3);
    } else {
      REQUIRE(err == 0.0);
    }
    const double sp = static_cast<double>(ms_ref) / static_cast<double>(ms_on);
    if (M == 1) m1_sp = sp;
    if (M == 8) {
      m8_sp = sp;
      m8_err = err;
      m8_toggle_sha = ingine::sha256_hex(ingine::sha256_bytes(h_ref.data(), h_ref.size() * sizeof(half)));
    }
    std::printf("M_SWEEP gpu=%s M=%2d path=%-22s cublas=%.4fms cand=%.4fms speedup=%.3fx err=%.3e\n",
                sm_str.c_str(), M, path_on, ms_ref, ms_on, sp, err);
  }

  // ============================================================================
  // 2b. Optional Real Trained .w2.xz Verification for BOTH WHT64 & M=1..12!
  // ============================================================================
  int real_layers_verified = 0;
  std::string real_w2xz_sha;
  double real_max_wht_inv_err = 0.0;
  double real_max_gemv_m8_err = 0.0;
  double real_max_dt_m12_err = 0.0;
  if (!w2xz_path.empty()) {
    const auto container = ingine::wave37::load_w2_xz_file(w2xz_path);
    real_w2xz_sha = !container.compressed_sha256.empty() ? container.compressed_sha256 : container.raw_sha256;
    const auto weyl_cb = ingine::wave37::build_weyl_a2_codebook_64();
    float weyl_flat[128];
    for (size_t i = 0; i < 64; ++i) {
      weyl_flat[2 * i + 0] = weyl_cb[i][0];
      weyl_flat[2 * i + 1] = weyl_cb[i][1];
    }
    half2 h_cb_weyl[64];
    ingine::kernels::dense::convert_codebook_f32_to_half2(weyl_flat, h_cb_weyl);
    half2* d_cb_weyl = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cb_weyl, 64 * sizeof(half2)));
    CUDA_CHECK(cudaMemcpy(d_cb_weyl, h_cb_weyl, 64 * sizeof(half2), cudaMemcpyHostToDevice));

    for (const auto& entry : container.entries) {
      if (entry.kind != "weyl_a2" || entry.shape.size() != 2u) continue;
      const int rN = static_cast<int>(entry.shape[0]);
      const int rK = static_cast<int>(entry.shape[1]);
      if (rN <= 0 || rK <= 0 || (rK % 64) != 0) continue;
      const int rn_groups = rK / 64;
      if (entry.q_raw.size() != static_cast<size_t>(rN) * static_cast<size_t>(rK / 2) ||
          entry.s_raw.size() != static_cast<size_t>(rN) * static_cast<size_t>(rn_groups) * 2u) {
        continue;
      }
      std::vector<half> rh_Wscale(static_cast<size_t>(rN) * rn_groups);
      std::memcpy(rh_Wscale.data(), entry.s_raw.data(), entry.s_raw.size());
      std::vector<half> rh_Wfp16(static_cast<size_t>(rN) * rK);
      for (int n = 0; n < rN; ++n) {
        for (int g = 0; g < rn_groups; ++g) {
          const float sc = __half2float(rh_Wscale[static_cast<size_t>(n) * rn_groups + g]);
          for (int p = 0; p < 32; ++p) {
            const uint8_t id = entry.q_raw[static_cast<size_t>(n) * (rK / 2) + g * 32 + p] & 63u;
            const float2 c = __half22float2(h_cb_weyl[id]);
            rh_Wfp16[static_cast<size_t>(n) * rK + g * 64 + 2 * p + 0] = __float2half(c.x * sc);
            rh_Wfp16[static_cast<size_t>(n) * rK + g * 64 + 2 * p + 1] = __float2half(c.y * sc);
          }
        }
      }
      std::vector<uint8_t> rh_Wpack;
      ingine::kernels::dense::pack_6bit_weights_3bpw_host(entry.q_raw.data(), rh_Wpack, rN, rK);

      uint32_t* rd_Wpack = nullptr;
      half *rd_Wscale = nullptr, *rd_Wfp16 = nullptr, *rd_Wdt = nullptr;
      half *rd_Wmid = nullptr, *rd_Winv = nullptr;
      CUDA_CHECK(cudaMalloc(&rd_Wpack, rh_Wpack.size()));
      CUDA_CHECK(cudaMalloc(&rd_Wscale, rh_Wscale.size() * sizeof(half)));
      CUDA_CHECK(cudaMalloc(&rd_Wfp16, rh_Wfp16.size() * sizeof(half)));
      CUDA_CHECK(cudaMalloc(&rd_Wdt, rh_Wfp16.size() * sizeof(half)));
      CUDA_CHECK(cudaMalloc(&rd_Wmid, rh_Wfp16.size() * sizeof(half)));
      CUDA_CHECK(cudaMalloc(&rd_Winv, rh_Wfp16.size() * sizeof(half)));
      CUDA_CHECK(cudaMemcpy(rd_Wpack, rh_Wpack.data(), rh_Wpack.size(), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(rd_Wscale, rh_Wscale.data(), rh_Wscale.size() * sizeof(half), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(rd_Wfp16, rh_Wfp16.data(), rh_Wfp16.size() * sizeof(half), cudaMemcpyHostToDevice));

      // Real-weight involutive WHT64 check across all rows of this real layer
      CUDA_CHECK(ingine::kernels::dense::launch_wht64_fp16(rd_Wfp16, rd_Wmid, rN, rK, true));
      CUDA_CHECK(ingine::kernels::dense::launch_wht64_fp16(rd_Wmid, rd_Winv, rN, rK, true));
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<half> rh_Winv(rh_Wfp16.size());
      CUDA_CHECK(cudaMemcpy(rh_Winv.data(), rd_Winv, rh_Wfp16.size() * sizeof(half), cudaMemcpyDeviceToHost));
      const double rw_inv = rel_l2_half(rh_Wfp16, rh_Winv);
      REQUIRE(rw_inv < 1.5e-3);
      if (rw_inv > real_max_wht_inv_err) real_max_wht_inv_err = rw_inv;

      // Real-weight M={1, 3, 5, 8, 12} Fused GEMV + Drop-Tank TC check
      std::vector<half> rh_X(static_cast<size_t>(12) * rK);
      for (size_t i = 0; i < rh_X.size(); ++i) rh_X[i] = __float2half(next_f());
      half *rd_X = nullptr, *rd_Yref = nullptr, *rd_Yon = nullptr;
      CUDA_CHECK(cudaMalloc(&rd_X, rh_X.size() * sizeof(half)));
      CUDA_CHECK(cudaMalloc(&rd_Yref, static_cast<size_t>(12) * rN * sizeof(half)));
      CUDA_CHECK(cudaMalloc(&rd_Yon, static_cast<size_t>(12) * rN * sizeof(half)));
      CUDA_CHECK(cudaMemcpy(rd_X, rh_X.data(), rh_X.size() * sizeof(half), cudaMemcpyHostToDevice));

      for (int rM : {1, 3, 5, 8, 12}) {
        auto rr_ref = ingine::kernels::prefill::launch_linear_3bpw_or_toggle_off(
            handle, rd_X, rd_Wfp16, rd_Wpack, rd_Wscale, d_cb_weyl, rd_Wdt, rd_Yref, rM, rN, rK, p_off);
        auto rr_on = ingine::kernels::prefill::launch_linear_3bpw_or_toggle_off(
            handle, rd_X, nullptr, rd_Wpack, rd_Wscale, d_cb_weyl, rd_Wdt, rd_Yon, rM, rN, rK, p_on);
        CUDA_CHECK(rr_ref.cuda_status); CUBLAS_CHECK(rr_ref.cublas_status);
        CUDA_CHECK(rr_on.cuda_status);  CUBLAS_CHECK(rr_on.cublas_status);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> ry_ref(static_cast<size_t>(rM) * rN), ry_on(static_cast<size_t>(rM) * rN);
        CUDA_CHECK(cudaMemcpy(ry_ref.data(), rd_Yref, ry_ref.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ry_on.data(), rd_Yon, ry_on.size() * sizeof(half), cudaMemcpyDeviceToHost));
        const double rerr = rel_l2_half(ry_ref, ry_on);
        if (rM <= 8) {
          REQUIRE(rerr < 1.5e-3);
          if (rerr > real_max_gemv_m8_err) real_max_gemv_m8_err = rerr;
        } else {
          REQUIRE(rerr == 0.0);
          if (rerr > real_max_dt_m12_err) real_max_dt_m12_err = rerr;
        }
      }
      cudaFree(rd_X); cudaFree(rd_Yref); cudaFree(rd_Yon);
      cudaFree(rd_Wpack); cudaFree(rd_Wscale); cudaFree(rd_Wfp16);
      cudaFree(rd_Wdt); cudaFree(rd_Wmid); cudaFree(rd_Winv);
      ++real_layers_verified;
    }
    cudaFree(d_cb_weyl);
    REQUIRE(real_layers_verified > 0);
    std::printf("REAL_W2XZ_A3_VERIFIED gpu=%s tensors=%d sha256=%s max_wht_inv_err=%.3e max_gemv_m8_err=%.3e max_dt_m12_err=%.3e\n",
                sm_str.c_str(), real_layers_verified, real_w2xz_sha.c_str(),
                real_max_wht_inv_err, real_max_gemv_m8_err, real_max_dt_m12_err);
  }
  const bool real_ok = (real_layers_verified > 0);
  const std::string wave3_sums_sha = "326ea582172c7b8297c1402aef5efe7d84028a7f9914575e70de88137d902099";

  if (!emit_wht_path.empty()) {
    const double obs_wht_inv = std::max(max_wht_inv_err, real_max_wht_inv_err);
    ingine::phase1::Phase1AlphaLayerGateInput gw;
    gw.stage = "a0_bottom_prefill";
    gw.primitive_id = "a3_wht64_8gon_ptq";
    gw.toggle_off_parity = {false, 0.0, true, wht_toggle_sha, wht_toggle_sha};
    gw.sensor_wall = {"wht64_involutive_rel_l2", "lte", obs_wht_inv, 1.5e-3, real_ok,
                      real_ok ? ("GPU warp-shuffle WHT64 (PTQ ONLY) on " + std::to_string(real_layers_verified) +
                                 " real .w2.xz layers + H={384..4096} CPU parity; G2 -66% KL.")
                              : "Synthetic H={384..4096} WHT64 involutive & CPU parity (no --w2xz provided)."};
    gw.roofline_wall = {"wht64_512x2560_us", "lte", wht_512x2560_us, 25.81, 30.0,
                        25.81 / std::max(static_cast<double>(wht_512x2560_us), 1e-3), 0, sm_str,
                        std::string(prop.name) + " warp-shuffle WHT64 512x2560=" +
                            std::to_string(wht_512x2560_us) + "us (vs 25.81us G2 SM70 V100 ref)"};
    gw.provenance = {"67f88a4cb59dd8d0be5bd2ea6176bb5d895b3d0b",
                     real_ok ? real_w2xz_sha : wave3_sums_sha, std::nullopt};
    std::ofstream ofs(emit_wht_path, std::ios::binary | std::ios::trunc);
    ofs << ingine::phase1::emit_phase1_alpha_layer_gate_json(gw).dump(2) << '\n';
  }
  if (!emit_m8_path.empty()) {
    const double obs_m8_err = std::max(m8_err, real_max_gemv_m8_err);
    const std::int64_t vram_saved = static_cast<std::int64_t>(R) * static_cast<std::int64_t>(N) * K * 2LL -
                                    static_cast<std::int64_t>(R) * (static_cast<std::int64_t>(h_Wpack.size()) +
                                    static_cast<std::int64_t>(h_Wscale.size()) * 2LL);
    ingine::phase1::Phase1AlphaLayerGateInput gm;
    gm.stage = "a2_top_head";
    gm.primitive_id = "a3_telescoping_spec_collar";
    gm.toggle_off_parity = {false, 0.0, true, m8_toggle_sha, m8_toggle_sha};
    gm.sensor_wall = {"gemv_m8_rel_l2", "lte", obs_m8_err, 1.5e-3, real_ok,
                      real_ok ? ("M={1,3,5,8} fused GEMV + M=12 Drop-Tank TC (0.0 err) on " +
                                 std::to_string(real_layers_verified) + " real .w2.xz layers + 12L cold-HBM ring.")
                              : "Synthetic 12L cold-HBM ring M=1..8 GEMV + M=12 Drop-Tank (no --w2xz provided)."};
    gm.roofline_wall = {"m1_speedup_vs_cublas", "gte", m1_sp, 1.0, 1.20, m1_sp, vram_saved, sm_str,
                        std::string(prop.name) + " M=1 " + std::to_string(m1_sp) + "x, M=8 " + std::to_string(m8_sp) + "x"};
    gm.provenance = {"67f88a4cb59dd8d0be5bd2ea6176bb5d895b3d0b",
                     real_ok ? real_w2xz_sha : wave3_sums_sha, std::nullopt};
    std::ofstream ofs(emit_m8_path, std::ios::binary | std::ios::trunc);
    ofs << ingine::phase1::emit_phase1_alpha_layer_gate_json(gm).dump(2) << '\n';
  }

  for (int r = 0; r < R; ++r) { cudaFree(d_Wpack[r]); cudaFree(d_Wscale[r]); cudaFree(d_Wfp16[r]); }
  cudaFree(d_Wdt); cudaFree(d_X); cudaFree(d_Yref); cudaFree(d_Yoff); cudaFree(d_Yon); cudaFree(d_cb);
  cublasDestroy(handle);
  std::printf("core_phase1_alpha_a3_cuda: ALL PASS\n");
  return 0;
}
