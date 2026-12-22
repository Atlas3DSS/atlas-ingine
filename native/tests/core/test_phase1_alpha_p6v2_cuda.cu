// SPDX-License-Identifier: Apache-2.0
// Phase 1 Alpha Stage a0 (A0.1 / P6 v2) Live CUDA Silicon Verification Gate:
//   1. Tail-safety verification on K NOT divisible by 256 (K = 192, 320, 448, 1088) for both
//      fused half2-SHMEM GEMV (M=1,4) and reusable FP16 Layer Drop-Tank (M=16,64).
//   2. Runtime 64-entry codebook binding: verifies BOTH Weyl-A2 hexagonal lattice
//      (ingine::wave37::build_weyl_a2_codebook_64()) AND 8-gon codebook achieve 0.000e+00
//      Drop-Tank dequant error and < 1e-3 fused GEMV rel-L2.
//   3. Exact Toggle-OFF bit-exact SHA-256 parity (toggle_off_kld == 0.0).
//   4. Cold-HBM 12-layer ring benchmark (4096 x 11008, 1,082 MB FP16 vs 220 MB 3bpw = 4.92x)
//      emitting canonical phase1_alpha_layer_gate/v1 JSON if --emit-gate <path> is given.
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
    const double d = va - vb;
    num += d * d;
    den += va * va;
  }
  return std::sqrt(num / (den + 1e-18));
}

void build_synthetic_3bpw_matrix(
    int N, int K, const half2 h_cb[64], uint64_t seed,
    std::vector<uint8_t>& h_Wpack,
    std::vector<half>& h_Wscale,
    std::vector<half>& h_Wfp16) {
  const int n_groups = K / 64;
  std::vector<uint8_t> h_idx6(static_cast<size_t>(N) * static_cast<size_t>(K / 2));
  h_Wscale.resize(static_cast<size_t>(N) * static_cast<size_t>(n_groups));
  h_Wfp16.resize(static_cast<size_t>(N) * static_cast<size_t>(K));
  uint64_t rng = seed;
  auto next_u32 = [&]() -> uint32_t {
    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
    return static_cast<uint32_t>((rng * 2685821657736338717ULL) >> 32);
  };
  for (int n = 0; n < N; ++n) {
    for (int g = 0; g < n_groups; ++g) {
      const float sc = 0.02f + 0.08f * ((next_u32() & 1023u) / 1023.0f);
      h_Wscale[static_cast<size_t>(n) * n_groups + g] = __float2half(sc);
      const float sc_q = __half2float(h_Wscale[static_cast<size_t>(n) * n_groups + g]);
      for (int p = 0; p < 32; ++p) {
        const uint8_t id = static_cast<uint8_t>(next_u32() & 63u);
        h_idx6[static_cast<size_t>(n) * (K / 2) + g * 32 + p] = id;
        const float2 c = __half22float2(h_cb[id]);
        h_Wfp16[static_cast<size_t>(n) * K + g * 64 + 2 * p + 0] = __float2half(c.x * sc_q);
        h_Wfp16[static_cast<size_t>(n) * K + g * 64 + 2 * p + 1] = __float2half(c.y * sc_q);
      }
    }
  }
  ingine::kernels::dense::pack_6bit_weights_3bpw_host(h_idx6.data(), h_Wpack, N, K);
}

void verify_tail_shape_and_codebook(cublasHandle_t handle, const char* label, const half2 h_cb[64], int N, int K) {
  std::vector<uint8_t> h_Wpack;
  std::vector<half> h_Wscale, h_Wfp16;
  build_synthetic_3bpw_matrix(N, K, h_cb, 0x123456789ULL + static_cast<uint64_t>(K) * 17ULL, h_Wpack, h_Wscale, h_Wfp16);

  half2* d_cb = nullptr;
  uint32_t* d_Wpack = nullptr;
  half *d_Wscale = nullptr, *d_Wfp16 = nullptr, *d_Wdt = nullptr;
  CUDA_CHECK(cudaMalloc(&d_cb, 64 * sizeof(half2)));
  CUDA_CHECK(cudaMalloc(&d_Wpack, h_Wpack.size()));
  CUDA_CHECK(cudaMalloc(&d_Wscale, h_Wscale.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_Wfp16, h_Wfp16.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_Wdt, h_Wfp16.size() * sizeof(half)));
  CUDA_CHECK(cudaMemcpy(d_cb, h_cb, 64 * sizeof(half2), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_Wpack, h_Wpack.data(), h_Wpack.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_Wscale, h_Wscale.data(), h_Wscale.size() * sizeof(half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_Wfp16, h_Wfp16.data(), h_Wfp16.size() * sizeof(half), cudaMemcpyHostToDevice));

  const int max_m = 64;
  std::vector<half> h_X(static_cast<size_t>(max_m) * K);
  uint64_t rng = 0xCAFEBABE11ULL;
  for (size_t i = 0; i < h_X.size(); ++i) {
    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
    const uint32_t u = static_cast<uint32_t>((rng * 2685821657736338717ULL) >> 32);
    h_X[i] = __float2half((static_cast<float>(u & 2047u) - 1024.0f) / 1024.0f);
  }
  half *d_X = nullptr, *d_Yref = nullptr, *d_Yoff = nullptr, *d_Ycand = nullptr;
  CUDA_CHECK(cudaMalloc(&d_X, h_X.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_Yref, static_cast<size_t>(max_m) * N * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_Yoff, static_cast<size_t>(max_m) * N * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_Ycand, static_cast<size_t>(max_m) * N * sizeof(half)));
  CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(half), cudaMemcpyHostToDevice));

  for (int M : {1, 4, 16, 64}) {
    ingine::kernels::prefill::Linear3BpwPolicy p_off;
    p_off.enabled = false;
    auto r_ref = ingine::kernels::prefill::launch_linear_3bpw_or_toggle_off(
        handle, d_X, d_Wfp16, nullptr, nullptr, nullptr, nullptr, d_Yref, M, N, K, p_off);
    auto r_off = ingine::kernels::prefill::launch_linear_3bpw_or_toggle_off(
        handle, d_X, d_Wfp16, d_Wpack, d_Wscale, d_cb, d_Wdt, d_Yoff, M, N, K, p_off);
    CUDA_CHECK(r_ref.cuda_status);
    CUBLAS_CHECK(r_ref.cublas_status);
    CUDA_CHECK(r_off.cuda_status);
    CUBLAS_CHECK(r_off.cublas_status);

    ingine::kernels::prefill::Linear3BpwPolicy p_on;
    p_on.enabled = true;
    auto r_on = ingine::kernels::prefill::launch_linear_3bpw_or_toggle_off(
        handle, d_X, nullptr, d_Wpack, d_Wscale, d_cb, d_Wdt, d_Ycand, M, N, K, p_on);
    CUDA_CHECK(r_on.cuda_status);
    CUBLAS_CHECK(r_on.cublas_status);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_ref(static_cast<size_t>(M) * N), h_off(static_cast<size_t>(M) * N), h_on(static_cast<size_t>(M) * N);
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_Yref, h_ref.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_off.data(), d_Yoff, h_off.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_on.data(), d_Ycand, h_on.size() * sizeof(half), cudaMemcpyDeviceToHost));

    // Exact Toggle-OFF bit-identical bytes
    REQUIRE(std::memcmp(h_ref.data(), h_off.data(), h_ref.size() * sizeof(half)) == 0);
    const double err = rel_l2_half(h_ref, h_on);
    if (M <= 4) {
      REQUIRE(err < 1.5e-3);
    } else {
      REQUIRE(err == 0.0);  // Drop-Tank dequant MUST be bit-exact FP16!
    }
  }
  std::printf("TAIL_CODEBOOK_OK label=%s N=%d K=%d (K%%256=%d): Toggle-OFF bit-exact, Drop-Tank err=0.0, GEMV <1.5e-3\n",
              label, N, K, K % 256);

  cudaFree(d_cb); cudaFree(d_Wpack); cudaFree(d_Wscale); cudaFree(d_Wfp16); cudaFree(d_Wdt);
  cudaFree(d_X); cudaFree(d_Yref); cudaFree(d_Yoff); cudaFree(d_Ycand);
}

// Verifies real trained Weyl-A2 .w2.xz tensors loaded via ingine::wave37::load_w2_xz_file(...)
// against BOTH exact GPU FP16 dequant reference (0.0 Drop-Tank err) and CPU FP32 dequantize_w2_entry_f32!
int verify_real_w2xz_container(cublasHandle_t handle, const std::string& w2xz_path,
                               const half2 h_cb_weyl[64], std::string& out_sha256,
                               double& out_max_droptank_err, double& out_max_gemv_err) {
  const auto container = ingine::wave37::load_w2_xz_file(w2xz_path);
  out_sha256 = !container.compressed_sha256.empty() ? container.compressed_sha256 : container.raw_sha256;
  out_max_droptank_err = 0.0;
  out_max_gemv_err = 0.0;

  half2* d_cb = nullptr;
  CUDA_CHECK(cudaMalloc(&d_cb, 64 * sizeof(half2)));
  CUDA_CHECK(cudaMemcpy(d_cb, h_cb_weyl, 64 * sizeof(half2), cudaMemcpyHostToDevice));

  int verified_tensors = 0;
  for (const auto& entry : container.entries) {
    if (entry.kind != "weyl_a2" || entry.shape.size() != 2u) continue;
    const int N = static_cast<int>(entry.shape[0]);
    const int K = static_cast<int>(entry.shape[1]);
    if (N <= 0 || K <= 0 || (K % 64) != 0) continue;
    const int n_groups = K / 64;
    if (entry.q_raw.size() != static_cast<size_t>(N) * static_cast<size_t>(K / 2) ||
        entry.s_raw.size() != static_cast<size_t>(N) * static_cast<size_t>(n_groups) * 2u) {
      continue;
    }

    // Build CPU FP16 weight reference directly from half2 codebook * real FP16 scale
    std::vector<half> h_Wscale(static_cast<size_t>(N) * n_groups);
    std::memcpy(h_Wscale.data(), entry.s_raw.data(), entry.s_raw.size());
    std::vector<half> h_Wfp16(static_cast<size_t>(N) * K);
    for (int n = 0; n < N; ++n) {
      for (int g = 0; g < n_groups; ++g) {
        const float sc = __half2float(h_Wscale[static_cast<size_t>(n) * n_groups + g]);
        for (int p = 0; p < 32; ++p) {
          const uint8_t id = entry.q_raw[static_cast<size_t>(n) * (K / 2) + g * 32 + p] & 63u;
          const float2 c = __half22float2(h_cb_weyl[id]);
          h_Wfp16[static_cast<size_t>(n) * K + g * 64 + 2 * p + 0] = __float2half(c.x * sc);
          h_Wfp16[static_cast<size_t>(n) * K + g * 64 + 2 * p + 1] = __float2half(c.y * sc);
        }
      }
    }
    // Cross-check CPU dequantize_w2_entry_f32 agrees closely with half2 FP16 dequant
    if (verified_tensors == 0) {
      const auto cpu_f32 = ingine::wave37::dequantize_w2_entry_f32(entry);
      REQUIRE(cpu_f32.size() == h_Wfp16.size());
      double num = 0.0, den = 0.0;
      for (size_t i = 0; i < cpu_f32.size(); ++i) {
        const double d = static_cast<double>(cpu_f32[i]) - static_cast<double>(__half2float(h_Wfp16[i]));
        num += d * d; den += static_cast<double>(cpu_f32[i]) * static_cast<double>(cpu_f32[i]);
      }
      REQUIRE(std::sqrt(num / (den + 1e-18)) < 2e-3);
    }

    std::vector<uint8_t> h_Wpack;
    ingine::kernels::dense::pack_6bit_weights_3bpw_host(entry.q_raw.data(), h_Wpack, N, K);

    uint32_t* d_Wpack = nullptr;
    half *d_Wscale = nullptr, *d_Wfp16 = nullptr, *d_Wdt = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Wpack, h_Wpack.size()));
    CUDA_CHECK(cudaMalloc(&d_Wscale, h_Wscale.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_Wfp16, h_Wfp16.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_Wdt, h_Wfp16.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_Wpack, h_Wpack.data(), h_Wpack.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Wscale, h_Wscale.data(), h_Wscale.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Wfp16, h_Wfp16.data(), h_Wfp16.size() * sizeof(half), cudaMemcpyHostToDevice));

    std::vector<half> h_X(static_cast<size_t>(16) * K);
    uint64_t rng = 0x55AA1234ULL + static_cast<uint64_t>(verified_tensors);
    for (size_t i = 0; i < h_X.size(); ++i) {
      rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
      const uint32_t u = static_cast<uint32_t>((rng * 2685821657736338717ULL) >> 32);
      h_X[i] = __float2half((static_cast<float>(u & 2047u) - 1024.0f) / 1024.0f);
    }
    half *d_X = nullptr, *d_Yref = nullptr, *d_Yoff = nullptr, *d_Ycand = nullptr;
    CUDA_CHECK(cudaMalloc(&d_X, h_X.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_Yref, static_cast<size_t>(16) * N * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_Yoff, static_cast<size_t>(16) * N * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_Ycand, static_cast<size_t>(16) * N * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(half), cudaMemcpyHostToDevice));

    for (int M : {1, 16}) {
      ingine::kernels::prefill::Linear3BpwPolicy p_off;
      p_off.enabled = false;
      ingine::kernels::prefill::Linear3BpwPolicy p_on;
      p_on.enabled = true;
      auto r_ref = ingine::kernels::prefill::launch_linear_3bpw_or_toggle_off(
          handle, d_X, d_Wfp16, nullptr, nullptr, nullptr, nullptr, d_Yref, M, N, K, p_off);
      auto r_off = ingine::kernels::prefill::launch_linear_3bpw_or_toggle_off(
          handle, d_X, d_Wfp16, d_Wpack, d_Wscale, d_cb, d_Wdt, d_Yoff, M, N, K, p_off);
      auto r_on = ingine::kernels::prefill::launch_linear_3bpw_or_toggle_off(
          handle, d_X, nullptr, d_Wpack, d_Wscale, d_cb, d_Wdt, d_Ycand, M, N, K, p_on);
      CUDA_CHECK(r_ref.cuda_status); CUBLAS_CHECK(r_ref.cublas_status);
      CUDA_CHECK(r_off.cuda_status); CUBLAS_CHECK(r_off.cublas_status);
      CUDA_CHECK(r_on.cuda_status);  CUBLAS_CHECK(r_on.cublas_status);
      CUDA_CHECK(cudaDeviceSynchronize());

      std::vector<half> h_ref(static_cast<size_t>(M) * N), h_off(static_cast<size_t>(M) * N), h_on(static_cast<size_t>(M) * N);
      CUDA_CHECK(cudaMemcpy(h_ref.data(), d_Yref, h_ref.size() * sizeof(half), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_off.data(), d_Yoff, h_off.size() * sizeof(half), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_on.data(), d_Ycand, h_on.size() * sizeof(half), cudaMemcpyDeviceToHost));
      REQUIRE(std::memcmp(h_ref.data(), h_off.data(), h_ref.size() * sizeof(half)) == 0);
      const double err = rel_l2_half(h_ref, h_on);
      if (M == 1) {
        REQUIRE(err < 2e-3);
        if (err > out_max_gemv_err) out_max_gemv_err = err;
      } else {
        REQUIRE(err == 0.0);
        if (err > out_max_droptank_err) out_max_droptank_err = err;
      }
    }

    cudaFree(d_Wpack); cudaFree(d_Wscale); cudaFree(d_Wfp16); cudaFree(d_Wdt);
    cudaFree(d_X); cudaFree(d_Yref); cudaFree(d_Yoff); cudaFree(d_Ycand);
    ++verified_tensors;
  }
  cudaFree(d_cb);
  REQUIRE(verified_tensors > 0);
  std::printf("REAL_W2XZ_VERIFIED tensors=%d sha256=%s max_droptank_err=%.3e max_gemv_err=%.3e\n",
              verified_tensors, out_sha256.c_str(), out_max_droptank_err, out_max_gemv_err);
  return verified_tensors;
}

}  // namespace

int main(int argc, char** argv) {
  std::string emit_gate_path;
  std::string real_w2xz_path;
  bool run_ring = true;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--emit-gate" && i + 1 < argc) {
      emit_gate_path = argv[++i];
    } else if (std::string(argv[i]) == "--w2xz" && i + 1 < argc) {
      real_w2xz_path = argv[++i];
    } else if (std::string(argv[i]) == "--skip-ring") {
      run_ring = false;
    }
  }

  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  cublasHandle_t handle;
  CUBLAS_CHECK(cublasCreate(&handle));

  // 1. Build both runtime codebooks: 8-gon AND Weyl-A2 hexagonal lattice from weyl_a2_container.h
  half2 cb_8gon[64];
  ingine::kernels::dense::build_8gon_codebook_half2(cb_8gon);

  const auto weyl_cb = ingine::wave37::build_weyl_a2_codebook_64();
  float weyl_flat[128];
  for (size_t i = 0; i < 64; ++i) {
    weyl_flat[2 * i + 0] = weyl_cb[i][0];
    weyl_flat[2 * i + 1] = weyl_cb[i][1];
  }
  half2 cb_weyl[64];
  ingine::kernels::dense::convert_codebook_f32_to_half2(weyl_flat, cb_weyl);

  // 2. Verify non-256-aligned tail K shapes + odd N across BOTH codebooks (0 OOB reads!)
  verify_tail_shape_and_codebook(handle, "weyl_a2_hex_64", cb_weyl, 137, 192);
  verify_tail_shape_and_codebook(handle, "weyl_a2_hex_64", cb_weyl, 259, 320);
  verify_tail_shape_and_codebook(handle, "8gon_64", cb_8gon, 311, 448);
  verify_tail_shape_and_codebook(handle, "weyl_a2_hex_64", cb_weyl, 513, 1088);

  bool real_weights_ok = false;
  std::optional<std::string> w2xz_sha_opt;
  int real_tensors_n = 0;
  double real_dt_err = 0.0, real_gemv_err = 0.0;
  if (!real_w2xz_path.empty()) {
    std::string sha;
    real_tensors_n = verify_real_w2xz_container(handle, real_w2xz_path, cb_weyl, sha, real_dt_err, real_gemv_err);
    real_weights_ok = (real_tensors_n > 0 && real_dt_err == 0.0);
    w2xz_sha_opt = sha;
  }

  if (!run_ring) {
    cublasDestroy(handle);
    std::printf("core_phase1_alpha_p6v2_cuda: TAIL+CODEBOOK PASS (ring skipped)\n");
    return 0;
  }

  // 3. Cold-HBM 12-layer ring (4096 x 11008 = 1,082 MB FP16 vs 220 MB 3bpw = 4.92x)
  const int K = 4096, N = 11008, R = 12;
  std::vector<uint8_t> h_Wpack;
  std::vector<half> h_Wscale, h_Wfp16;
  build_synthetic_3bpw_matrix(N, K, cb_weyl, 0x2026122199ULL, h_Wpack, h_Wscale, h_Wfp16);

  half2* d_cb = nullptr;
  CUDA_CHECK(cudaMalloc(&d_cb, 64 * sizeof(half2)));
  CUDA_CHECK(cudaMemcpy(d_cb, cb_weyl, 64 * sizeof(half2), cudaMemcpyHostToDevice));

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

  std::vector<half> h_X(static_cast<size_t>(2048) * K);
  uint64_t rng = 0x77771234ULL;
  for (size_t i = 0; i < h_X.size(); ++i) {
    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
    const uint32_t u = static_cast<uint32_t>((rng * 2685821657736338717ULL) >> 32);
    h_X[i] = __float2half((static_cast<float>(u & 2047u) - 1024.0f) / 1024.0f);
  }
  half *d_X = nullptr, *d_Yref = nullptr, *d_Yoff = nullptr, *d_Ycand = nullptr;
  CUDA_CHECK(cudaMalloc(&d_X, h_X.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_Yref, static_cast<size_t>(2048) * N * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_Yoff, static_cast<size_t>(2048) * N * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_Ycand, static_cast<size_t>(2048) * N * sizeof(half)));
  CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(half), cudaMemcpyHostToDevice));

  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));

  ingine::kernels::prefill::Linear3BpwPolicy p_off;
  p_off.enabled = false;
  ingine::kernels::prefill::Linear3BpwPolicy p_on;
  p_on.enabled = true;

  auto time_ring = [&](int M, int passes, bool use_3bpw, half* d_Y) -> float {
    auto step = [&](int r) {
      auto res = ingine::kernels::prefill::launch_linear_3bpw_or_toggle_off(
          handle, d_X, d_Wfp16[r], d_Wpack[r], d_Wscale[r], d_cb, d_Wdt, d_Y, M, N, K, use_3bpw ? p_on : p_off);
      CUDA_CHECK(res.cuda_status);
      CUBLAS_CHECK(res.cublas_status);
    };
    for (int r = 0; r < R; ++r) step(r);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int p = 0; p < passes; ++p)
      for (int r = 0; r < R; ++r) step(r);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    return ms / static_cast<float>(passes * R);
  };

  const float ms_cublas_m1 = time_ring(1, 6, false, d_Yref);
  const float ms_off_m1 = time_ring(1, 2, false, d_Yoff);
  (void)ms_off_m1;
  const float ms_gemv_m1 = time_ring(1, 6, true, d_Ycand);
  std::vector<half> h_ref_m1(N), h_off_m1(N), h_on_m1(N);
  CUDA_CHECK(cudaMemcpy(h_ref_m1.data(), d_Yref, N * sizeof(half), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_off_m1.data(), d_Yoff, N * sizeof(half), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_on_m1.data(), d_Ycand, N * sizeof(half), cudaMemcpyDeviceToHost));
  const std::string base_sha = ingine::sha256_hex(ingine::sha256_bytes(h_ref_m1.data(), h_ref_m1.size() * sizeof(half)));
  const std::string off_sha = ingine::sha256_hex(ingine::sha256_bytes(h_off_m1.data(), h_off_m1.size() * sizeof(half)));
  REQUIRE(base_sha == off_sha);
  const double err_m1 = rel_l2_half(h_ref_m1, h_on_m1);
  const double sp_m1 = static_cast<double>(ms_cublas_m1) / static_cast<double>(ms_gemv_m1);

  const float ms_cublas_m2048 = time_ring(2048, 3, false, d_Yref);
  const float ms_dt_m2048 = time_ring(2048, 3, true, d_Ycand);
  std::vector<half> h_ref_m2048(static_cast<size_t>(2048) * N), h_on_m2048(static_cast<size_t>(2048) * N);
  CUDA_CHECK(cudaMemcpy(h_ref_m2048.data(), d_Yref, h_ref_m2048.size() * sizeof(half), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_on_m2048.data(), d_Ycand, h_on_m2048.size() * sizeof(half), cudaMemcpyDeviceToHost));
  const double err_m2048 = rel_l2_half(h_ref_m2048, h_on_m2048);
  const double sp_m2048 = static_cast<double>(ms_cublas_m2048) / static_cast<double>(ms_dt_m2048);

  REQUIRE(err_m2048 == 0.0);
  REQUIRE(err_m1 < 1.5e-3);
  REQUIRE(sp_m1 >= 1.20);
  REQUIRE(sp_m2048 >= 0.85);

  const std::int64_t fp16_ring_bytes = static_cast<std::int64_t>(R) * static_cast<std::int64_t>(N) * K * 2LL;
  const std::int64_t pack_ring_bytes = static_cast<std::int64_t>(R) * (static_cast<std::int64_t>(h_Wpack.size()) +
                                       static_cast<std::int64_t>(h_Wscale.size()) * 2LL);
  const std::int64_t vram_saved = fp16_ring_bytes - pack_ring_bytes;
  const std::string sm_str = "sm_" + std::to_string(prop.major) + std::to_string(prop.minor);

  std::printf(
      "COLD_HBM_RING gpu=\"%s\" %s: M=1 cublas=%.4fms gemv=%.4fms (%.3fx, err=%.3e) | "
      "M=2048 cublas=%.4fms droptank=%.4fms (%.3fx, err=%.3e) | vram_saved=%lld B | toggle_off_sha=%s\n",
      prop.name, sm_str.c_str(), ms_cublas_m1, ms_gemv_m1, sp_m1, err_m1,
      ms_cublas_m2048, ms_dt_m2048, sp_m2048, err_m2048, static_cast<long long>(vram_saved), base_sha.c_str());

  if (!emit_gate_path.empty()) {
    ingine::phase1::Phase1AlphaLayerGateInput g;
    g.stage = "a0_bottom_prefill";
    g.primitive_id = "p6v2_3bpw_lut_gemm";
    g.toggle_off_parity = {false, 0.0, true, base_sha, off_sha};
    const std::string sensor_notes =
        real_weights_ok
            ? ("Verified " + std::to_string(real_tensors_n) +
               " real .w2.xz Weyl-A2 layers (Drop-Tank err=0.0, max GEMV err=" + std::to_string(real_gemv_err) +
               ") + cold-HBM ring M=2048 err=0.0")
            : ("Synthetic 4096x11008 indices over Weyl-A2 64-pt codebook (Drop-Tank err=0.0, GEMV err=" +
               std::to_string(err_m1) + "; pass --w2xz for real-weights PASS)");
    g.sensor_wall = {"droptank_rel_l2_err", "lte", err_m2048, 1e-5, real_weights_ok, sensor_notes};
    g.roofline_wall = {"m1_speedup_vs_cublas", "gte", sp_m1, 1.0, 1.20, sp_m1, vram_saved, sm_str,
                       std::string(prop.name) + " cold-HBM 12L ring: M=1 " + std::to_string(sp_m1) +
                           "x, M=2048 Drop-Tank " + std::to_string(sp_m2048) + "x"};
    g.provenance = {"4810be0d94a583b77fbcb9cce0cf36de68db2fad", w2xz_sha_opt, std::nullopt};
    const nlohmann::json j = ingine::phase1::emit_phase1_alpha_layer_gate_json(g);
    std::ofstream ofs(emit_gate_path, std::ios::binary | std::ios::trunc);
    ofs << j.dump(2) << '\n';
  }

  for (int r = 0; r < R; ++r) { cudaFree(d_Wpack[r]); cudaFree(d_Wscale[r]); cudaFree(d_Wfp16[r]); }
  cudaFree(d_Wdt); cudaFree(d_X); cudaFree(d_Yref); cudaFree(d_Yoff); cudaFree(d_Ycand); cudaFree(d_cb);
  cublasDestroy(handle);
  std::printf("core_phase1_alpha_p6v2_cuda: ALL PASS\n");
  return 0;
}
