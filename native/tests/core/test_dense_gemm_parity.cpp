// HAL + Ops DenseGemm parity test: C[M, N] = A[M, K] * B[N, K]^T across CPU, Vulkan, KleidiAI (ARM64),
// and CUDA against an independent FP64 scalar reference (with zero direct CUDA/Vulkan headers in the test TU).
#include "common/scalar_oracle.h"
#include "core/act.h"
#include "core/arena.h"
#include "core/hal.h"
#include "core/ops.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

using namespace ingine;
using namespace ingine::test;

namespace {

bool check_gemm_case(int M, int N, int K, int lda, int ldb, int ldc, DType in_dtype, DType out_dtype,
                     bool force_fallback, hal::Stream& stream) {
  const bool in_fp16 = (in_dtype == DType::FP16);
  const bool out_fp16 = (out_dtype == DType::FP16);
  const bool out_bf16 = (out_dtype == DType::BF16);

  Rng rng(0xD3E5E000ull ^ (static_cast<std::uint64_t>(M) << 24) ^ (static_cast<std::uint64_t>(N) << 12) ^
          static_cast<std::uint64_t>(K) ^ (in_fp16 ? 1ull : 0ull) ^ (out_fp16 ? 2ull : 0ull));

  std::vector<std::uint16_t> a16(static_cast<std::size_t>(M) * lda, 0x3c00u);
  std::vector<std::uint16_t> b16(static_cast<std::size_t>(N) * ldb, 0x3c00u);
  for (int m = 0; m < M; ++m) {
    const auto row = randn_bf16(rng, static_cast<std::size_t>(K), 0.75, in_fp16);
    for (int k = 0; k < K; ++k) {
      a16[static_cast<std::size_t>(m) * lda + k] = float_to_act_bits(row[k], in_fp16);
    }
  }
  for (int n = 0; n < N; ++n) {
    const auto row = randn_bf16(rng, static_cast<std::size_t>(K), 0.75, in_fp16);
    for (int k = 0; k < K; ++k) {
      b16[static_cast<std::size_t>(n) * ldb + k] = float_to_act_bits(row[k], in_fp16);
    }
  }

  std::vector<double> ref_unrounded(static_cast<std::size_t>(M) * N, 0.0);
  std::vector<double> ref_rounded(static_cast<std::size_t>(M) * N, 0.0);
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      double acc = 0.0;
      for (int k = 0; k < K; ++k) {
        const double av = static_cast<double>(
            act_bits_to_float(a16[static_cast<std::size_t>(m) * lda + k], in_fp16));
        const double bv = static_cast<double>(
            act_bits_to_float(b16[static_cast<std::size_t>(n) * ldb + k], in_fp16));
        acc += av * bv;
      }
      const std::size_t idx = static_cast<std::size_t>(m) * N + n;
      ref_unrounded[idx] = acc;
      if (out_fp16) ref_rounded[idx] = static_cast<double>(round_fp16_sat_scalar(static_cast<float>(acc)));
      else if (out_bf16) ref_rounded[idx] = static_cast<double>(round_bf16_scalar(static_cast<float>(acc)));
      else ref_rounded[idx] = static_cast<double>(static_cast<float>(acc));
    }
  }

  const std::size_t out_elem_bytes = dtype_size(out_dtype);
  const std::size_t out_bytes = static_cast<std::size_t>(M) * ldc * out_elem_bytes;

  DeviceBuffer d_a(a16.size() * sizeof(std::uint16_t));
  DeviceBuffer d_b(b16.size() * sizeof(std::uint16_t));
  DeviceBuffer d_c(out_bytes);
  hal::memcpy_h2d_async(d_a.p, a16.data(), a16.size() * sizeof(std::uint16_t), stream.handle());
  hal::memcpy_h2d_async(d_b.p, b16.data(), b16.size() * sizeof(std::uint16_t), stream.handle());

  constexpr std::uint32_t kSentinelF32 = 0x422a0000u;  // 42.5f
  constexpr std::uint16_t kSentinel16 = 0x5140u;
  if (out_dtype == DType::FP32) {
    std::vector<std::uint32_t> init(static_cast<std::size_t>(M) * ldc, kSentinelF32);
    hal::memcpy_h2d_async(d_c.p, init.data(), out_bytes, stream.handle());
  } else {
    std::vector<std::uint16_t> init(static_cast<std::size_t>(M) * ldc, kSentinel16);
    hal::memcpy_h2d_async(d_c.p, init.data(), out_bytes, stream.handle());
  }

  ops::DenseGemmDesc desc;
  desc.M = M;
  desc.N = N;
  desc.K = K;
  desc.lda = lda;
  desc.ldb = ldb;
  desc.ldc = ldc;
  desc.input_dtype = in_dtype;
  desc.output_dtype = out_dtype;
  desc.accumulator_dtype = DType::FP32;

  const ops::DenseGemmArgs args{d_a.p, d_b.p, d_c.p};

  auto run_once = [&](std::vector<std::uint8_t>& raw_out, ops::DispatchPath& path_out) {
    path_out = ops::run_dense_gemm(desc, args, stream.handle(), /*allow_fallback=*/true, force_fallback);
    raw_out.assign(out_bytes, 0u);
    hal::memcpy_d2h_async(raw_out.data(), d_c.p, out_bytes, stream.handle());
    hal::Event done;
    done.record(stream.handle());
    done.synchronize();
  };

  ops::DispatchPath p1{}, p2{};
  std::vector<std::uint8_t> raw1, raw2;
  run_once(raw1, p1);
  run_once(raw2, p2);

  bool ok = (p1 == p2 && raw1 == raw2);
  if (force_fallback) {
    ok &= (p1 == ops::DispatchPath::PortableFallback);
  }

  std::vector<float> got(static_cast<std::size_t>(M) * N, 0.0f);
  bool sentinel_ok = true;
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      const std::size_t src_idx = static_cast<std::size_t>(m) * ldc + n;
      if (out_dtype == DType::FP32) {
        float v = 0.f;
        std::memcpy(&v, raw1.data() + src_idx * sizeof(float), sizeof(float));
        got[static_cast<std::size_t>(m) * N + n] = v;
      } else {
        std::uint16_t bits = 0;
        std::memcpy(&bits, raw1.data() + src_idx * sizeof(std::uint16_t), sizeof(std::uint16_t));
        got[static_cast<std::size_t>(m) * N + n] = act_bits_to_float(bits, out_fp16);
      }
    }
    for (int n = N; n < ldc; ++n) {
      const std::size_t src_idx = static_cast<std::size_t>(m) * ldc + n;
      if (out_dtype == DType::FP32) {
        std::uint32_t w = 0;
        std::memcpy(&w, raw1.data() + src_idx * sizeof(std::uint32_t), sizeof(w));
        if (w != kSentinelF32) sentinel_ok = false;
      } else {
        std::uint16_t w = 0;
        std::memcpy(&w, raw1.data() + src_idx * sizeof(std::uint16_t), sizeof(w));
        if (w != kSentinel16) sentinel_ok = false;
      }
    }
  }
  ok &= sentinel_ok;

  char msg[160];
  std::snprintf(msg, sizeof(msg), "dense_gemm[%s %s->%s M=%d N=%d K=%d ldc=%d]",
                p1 == ops::DispatchPath::Native ? "Native" : "PortableFallback",
                dtype_name(in_dtype), dtype_name(out_dtype), M, N, K, ldc);
  const double rel_tol = out_bf16 ? (1.0 / 64.0) : (out_fp16 ? (1.0 / 256.0) : 1e-4);
  const OracleCheck chk{msg, rel_tol, 1e-4, 0.02};
  ok &= chk(got, ref_unrounded, out_dtype == DType::FP32 ? nullptr : &ref_rounded);
  return ok;
}

}  // namespace

int main() {
  hal::DeviceCaps caps{};
  try {
    caps = hal::query_device_caps(0);
    (void)hal::query_memory_info();
  } catch (const std::exception& e) {
    std::printf("skip: HAL device unavailable (%s)\n", e.what());
    return kSkip;
  }

  hal::Stream stream;
  bool ok = true;

  for (bool fallback : {false, true}) {
    ok &= check_gemm_case(1, 12, 32, 32, 32, 12, DType::BF16, DType::FP32, fallback, stream);
    ok &= check_gemm_case(1, 12, 32, 32, 32, 12, DType::BF16, DType::BF16, fallback, stream);
    ok &= check_gemm_case(1, 12, 32, 32, 32, 12, DType::FP16, DType::FP32, fallback, stream);
    ok &= check_gemm_case(1, 12, 32, 32, 32, 12, DType::FP16, DType::FP16, fallback, stream);

    ok &= check_gemm_case(4, 37, 64, 72, 68, 42, DType::BF16, DType::FP32, fallback, stream);
    ok &= check_gemm_case(4, 37, 64, 72, 68, 42, DType::BF16, DType::BF16, fallback, stream);
    ok &= check_gemm_case(4, 37, 64, 72, 68, 42, DType::FP16, DType::FP32, fallback, stream);
    ok &= check_gemm_case(4, 37, 64, 72, 68, 42, DType::FP16, DType::FP16, fallback, stream);

    // Odd M, N, and K dimensions exercising tail handling across KleidiAI/NEON/portable fallback.
    ok &= check_gemm_case(9, 29, 33, 36, 35, 31, DType::BF16, DType::BF16, fallback, stream);
  }

  // Descriptor and null-pointer rejection checks.
  {
    ops::DenseGemmDesc bad;
    bad.M = 4;
    bad.N = 4;
    bad.K = 8;
    bad.lda = 8;
    bad.ldb = 8;
    bad.ldc = 2;  // invalid: < N
    bool rejected = false;
    try {
      (void)ops::resolve_dense_gemm(bad, true);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    ok &= rejected;

    ops::DenseGemmDesc valid;
    valid.M = 2;
    valid.N = 2;
    valid.K = 4;
    valid.lda = 4;
    valid.ldb = 4;
    valid.ldc = 2;
    bool null_rejected = false;
    try {
      (void)ops::run_dense_gemm(valid, ops::DenseGemmArgs{nullptr, nullptr, nullptr}, stream.handle(), true, true);
    } catch (const std::invalid_argument&) {
      null_rejected = true;
    }
    ok &= null_rejected;
  }

  std::printf("\n%s (%s, kleidiai=%d)\n", ok ? "ALL PASSED" : "FAILED",
              hal::backend_name(caps.backend), int(caps.kleidiai_enabled));
  return ok ? 0 : 1;
}
