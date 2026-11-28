// Parity test for per-row FP8 E4M3FN GEMV (`fp8_row_gemv`) used by Inkling-2-Mini EXL3 9 GB
// dense attention/lm_head projections across CPU, Vulkan (Lavapipe/Adreno), and CUDA fallback.

#include "common/scalar_oracle.h"
#include "core/act.h"
#include "core/arena.h"
#include "core/hal.h"
#include "core/ops.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

namespace act = ingine::act;
using ingine::DeviceBuffer;
using ingine::DType;
using ingine::test::act_bits_to_float;
using ingine::test::e4m3_to_float;
using ingine::test::float_to_act_bits;
using ingine::test::float_to_e4m3;
using ingine::test::kSkip;
using ingine::test::OracleCheck;
using ingine::test::randn;
using ingine::test::Rng;
using ingine::test::round_bf16_scalar;
using ingine::test::round_fp16_sat_scalar;
namespace hal = ingine::hal;
namespace ops = ingine::ops;

const char* dt_label(DType dt) {
  switch (dt) {
    case DType::FP32: return "fp32";
    case DType::BF16: return "bf16";
    case DType::FP16: return "fp16";
    default: return "other";
  }
}

bool check_e4m3fn_scalar_edge_cases() {
  bool ok = true;
  ok &= (ops::decode_fp8_e4m3fn(0x00u) == 0.0f);
  std::uint32_t neg0 = 0;
  const float fneg0 = ops::decode_fp8_e4m3fn(0x80u);
  std::memcpy(&neg0, &fneg0, 4);
  ok &= (neg0 == 0x80000000u);
  ok &= (std::fabs(ops::decode_fp8_e4m3fn(0x01u) - std::ldexp(1.0f, -9)) == 0.0f);
  ok &= (std::fabs(ops::decode_fp8_e4m3fn(0x07u) - std::ldexp(7.0f, -9)) == 0.0f);
  ok &= (std::fabs(ops::decode_fp8_e4m3fn(0x08u) - std::ldexp(1.0f, -6)) == 0.0f);
  ok &= (std::fabs(ops::decode_fp8_e4m3fn(0x38u) - 1.0f) == 0.0f);
  ok &= (std::fabs(ops::decode_fp8_e4m3fn(0x7eu) - 448.0f) == 0.0f);
  ok &= (std::fabs(ops::decode_fp8_e4m3fn(0xfeu) + 448.0f) == 0.0f);
  ok &= (ops::decode_fp8_e4m3fn(0x7fu) == 0.0f);
  ok &= (ops::decode_fp8_e4m3fn(0xffu) == 0.0f);
  for (int b = 0; b < 256; ++b) {
    const std::uint8_t code = static_cast<std::uint8_t>(b);
    const float ref = e4m3_to_float(code);
    const float got = ops::decode_fp8_e4m3fn(code);
    if (std::isnan(ref)) ok &= (got == 0.0f);
    else ok &= (got == ref);
  }
  std::printf("%s E4M3FN scalar decode edge cases\n", ok ? "PASS" : "FAIL");
  return ok;
}

bool check_gemv_case(Rng& rng, int M, int rows, int cols, int x_stride, int k_stride, int y_stride,
                     DType in_dt, DType out_dt, bool force_fallback, hal::Stream& stream) {
  std::vector<float> x_vals = randn(rng, static_cast<std::size_t>(M) * x_stride, 0.7);
  for (float& v : x_vals) {
    if (in_dt == DType::BF16) v = round_bf16_scalar(v);
    else if (in_dt == DType::FP16) v = round_fp16_sat_scalar(v);
  }
  std::vector<std::uint8_t> weights(static_cast<std::size_t>(rows) * k_stride, 0u);
  for (int r = 0; r < rows; ++r) {
    for (int k = 0; k < cols; ++k) {
      const float wf = static_cast<float>(rng.normal() * 8.0);
      weights[static_cast<std::size_t>(r) * k_stride + k] = float_to_e4m3(wf);
    }
  }
  // Inject explicit subnormals, max finite, and NaN codes on row 0 when cols >= 8.
  if (cols >= 8) {
    weights[0] = 0x01u;
    weights[1] = 0x07u;
    weights[2] = 0x7eu;
    weights[3] = 0xfeu;
    weights[4] = 0x7fu;
    weights[5] = 0xffu;
    weights[6] = 0x80u;
    weights[7] = 0x38u;
  }

  std::vector<float> scales(static_cast<std::size_t>(rows));
  for (float& s : scales) s = static_cast<float>(rng.uniform(0.001, 0.02));

  const std::size_t in_elem_sz = (in_dt == DType::FP32) ? 4u : 2u;
  const std::size_t out_elem_sz = (out_dt == DType::FP32) ? 4u : 2u;
  std::vector<std::uint8_t> x_bytes(x_vals.size() * in_elem_sz);
  if (in_dt == DType::FP32) {
    std::memcpy(x_bytes.data(), x_vals.data(), x_bytes.size());
  } else {
    const bool fp16 = (in_dt == DType::FP16);
    for (std::size_t i = 0; i < x_vals.size(); ++i) {
      const std::uint16_t b = float_to_act_bits(x_vals[i], fp16);
      std::memcpy(x_bytes.data() + i * 2, &b, 2);
    }
  }

  DeviceBuffer d_x(x_bytes.size()), d_w(weights.size()), d_s(scales.size() * sizeof(float)),
      d_y(static_cast<std::size_t>(M) * y_stride * out_elem_sz);
  d_x.copy_from_host(x_bytes.data(), x_bytes.size());
  d_w.copy_from_host(weights.data(), weights.size());
  d_s.copy_from_host(scales.data(), scales.size() * sizeof(float));
  d_y.fill(0x5a);

  ops::Fp8RowGemvDesc desc;
  desc.M = M;
  desc.rows = rows;
  desc.cols = cols;
  desc.x_stride = x_stride;
  desc.k_stride = k_stride;
  desc.y_stride = y_stride;
  desc.input_dtype = in_dt;
  desc.output_dtype = out_dt;

  ops::Fp8RowGemvArgs args{d_x.p, d_w.p, static_cast<const float*>(d_s.p), d_y.p};
  const ops::DispatchPath path = ops::run_fp8_row_gemv(desc, args, stream.handle(), true, force_fallback);
  stream.synchronize();

  std::vector<std::uint8_t> raw_y(static_cast<std::size_t>(M) * y_stride * out_elem_sz);
  d_y.copy_to_host(raw_y.data(), raw_y.size());

  bool sentinel_ok = true;
  std::vector<float> got(static_cast<std::size_t>(M) * rows, 0.0f);
  for (int m = 0; m < M; ++m) {
    for (int r = 0; r < rows; ++r) {
      const std::size_t off = (static_cast<std::size_t>(m) * y_stride + r) * out_elem_sz;
      if (out_dt == DType::FP32) {
        std::memcpy(&got[static_cast<std::size_t>(m) * rows + r], raw_y.data() + off, sizeof(float));
      } else {
        std::uint16_t b = 0;
        std::memcpy(&b, raw_y.data() + off, 2);
        got[static_cast<std::size_t>(m) * rows + r] = act_bits_to_float(b, out_dt == DType::FP16);
      }
    }
    for (int r = rows; r < y_stride; ++r) {
      const std::size_t off = (static_cast<std::size_t>(m) * y_stride + r) * out_elem_sz;
      for (std::size_t byte_i = 0; byte_i < out_elem_sz; ++byte_i) {
        if (raw_y[off + byte_i] != 0x5au) sentinel_ok = false;
      }
    }
  }

  std::vector<double> ref(static_cast<std::size_t>(M) * rows);
  std::vector<double> ref_rnd(ref.size());
  for (int m = 0; m < M; ++m) {
    for (int r = 0; r < rows; ++r) {
      double acc = 0.0;
      for (int k = 0; k < cols; ++k) {
        const double wv = double(ops::decode_fp8_e4m3fn(weights[static_cast<std::size_t>(r) * k_stride + k]));
        acc += wv * double(x_vals[static_cast<std::size_t>(m) * x_stride + k]);
      }
      const double yv = acc * double(scales[r]);
      ref[static_cast<std::size_t>(m) * rows + r] = yv;
      if (out_dt == DType::BF16) ref_rnd[static_cast<std::size_t>(m) * rows + r] = double(round_bf16_scalar(float(yv)));
      else if (out_dt == DType::FP16) ref_rnd[static_cast<std::size_t>(m) * rows + r] = double(round_fp16_sat_scalar(float(yv)));
      else ref_rnd[static_cast<std::size_t>(m) * rows + r] = yv;
    }
  }

  char msg[160];
  std::snprintf(msg, sizeof(msg), "fp8_row_gemv[%s %s->%s M=%d %dx%d ys=%d]",
                path == ops::DispatchPath::Native ? "Native" : "PortableFallback",
                dt_label(in_dt), dt_label(out_dt), M, rows, cols, y_stride);
  const double rel_tol = (out_dt == DType::BF16) ? (1.0 / 64.0) : (out_dt == DType::FP16 ? 1.0 / 256.0 : 1e-4);
  bool ok = sentinel_ok;
  ok &= OracleCheck{msg, rel_tol, 1e-4, 0.02}(got, ref, out_dt == DType::FP32 ? nullptr : &ref_rnd);
  if (force_fallback) ok &= (path == ops::DispatchPath::PortableFallback);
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
  Rng rng(20261126ull);
  bool ok = true;

  ok &= check_e4m3fn_scalar_edge_cases();
  ok &= check_gemv_case(rng, 1, 64, 131, 136, 136, 72, DType::BF16, DType::BF16, false, stream);
  ok &= check_gemv_case(rng, 4, 64, 131, 136, 136, 72, DType::FP16, DType::FP16, false, stream);
  ok &= check_gemv_case(rng, 2, 37, 97, 100, 100, 40, DType::FP32, DType::FP32, false, stream);
  // Odd row count with 16-bit output exercises explicit PortableFallback on Vulkan.
  ok &= check_gemv_case(rng, 2, 13, 65, 65, 65, 13, DType::BF16, DType::BF16, false, stream);
  ok &= check_gemv_case(rng, 1, 2304, 2304, 2304, 2304, 2304, DType::BF16, DType::BF16, false, stream);
  ok &= check_gemv_case(rng, 1, 3072, 2304, 2304, 2304, 3072, DType::BF16, DType::FP32, false, stream);
  ok &= check_gemv_case(rng, 1, 2304, 3072, 3072, 3072, 2304, DType::BF16, DType::FP32, false, stream);
  ok &= check_gemv_case(rng, 2, 64, 131, 136, 136, 72, DType::BF16, DType::BF16, true, stream);

  // Concurrent batched multi-segment FP8 GEMV with y_row_off and GPU BF16-rounded FP32 output.
  {
    const int M = 2, cols = 2304, rA = 256, rB = 128, R = rA + rB;
    std::vector<float> xv = randn(rng, static_cast<std::size_t>(M) * cols, 0.7);
    std::vector<std::uint16_t> x16(xv.size());
    for (std::size_t i = 0; i < xv.size(); ++i) {
      xv[i] = round_bf16_scalar(xv[i]);
      x16[i] = float_to_act_bits(xv[i], false);
    }
    std::vector<std::uint8_t> wA(static_cast<std::size_t>(rA) * cols), wB(static_cast<std::size_t>(rB) * cols);
    for (auto& b : wA) b = float_to_e4m3(static_cast<float>(rng.normal() * 6.0));
    for (auto& b : wB) b = float_to_e4m3(static_cast<float>(rng.normal() * 6.0));
    std::vector<float> sA(rA), sB(rB);
    for (float& s : sA) s = static_cast<float>(rng.uniform(0.002, 0.02));
    for (float& s : sB) s = static_cast<float>(rng.uniform(0.002, 0.02));

    DeviceBuffer d_x(x16.size() * 2), d_wA(wA.size()), d_wB(wB.size()),
        d_sA(sA.size() * 4), d_sB(sB.size() * 4), d_y(static_cast<std::size_t>(M) * R * 4);
    d_x.copy_from_host(x16.data(), x16.size() * 2);
    d_wA.copy_from_host(wA.data(), wA.size());
    d_wB.copy_from_host(wB.data(), wB.size());
    d_sA.copy_from_host(sA.data(), sA.size() * 4);
    d_sB.copy_from_host(sB.data(), sB.size() * 4);
    d_y.fill(0);

    ops::Fp8RowGemvDesc dA{M, rA, cols, cols, cols, R, 0, DType::BF16, DType::FP32, ops::ActRounding::Bf16Rn, false};
    ops::Fp8RowGemvDesc dB{M, rB, cols, cols, cols, R, rA, DType::BF16, DType::FP32, ops::ActRounding::Bf16Rn, true};
    ops::run_fp8_row_gemv(dA, ops::Fp8RowGemvArgs{d_x.p, d_wA.p, static_cast<const float*>(d_sA.p), d_y.p}, stream.handle());
    ops::run_fp8_row_gemv(dB, ops::Fp8RowGemvArgs{d_x.p, d_wB.p, static_cast<const float*>(d_sB.p), d_y.p}, stream.handle());
    stream.synchronize();

    std::vector<float> got(static_cast<std::size_t>(M) * R);
    d_y.copy_to_host(got.data(), got.size() * 4);
    std::vector<double> ref(got.size()), ref_rnd(got.size());
    for (int m = 0; m < M; ++m) {
      for (int r = 0; r < R; ++r) {
        const std::uint8_t* wr = (r < rA) ? (wA.data() + static_cast<std::size_t>(r) * cols)
                                          : (wB.data() + static_cast<std::size_t>(r - rA) * cols);
        const float sc = (r < rA) ? sA[r] : sB[r - rA];
        double acc = 0.0;
        for (int k = 0; k < cols; ++k) acc += double(ops::decode_fp8_e4m3fn(wr[k])) * double(xv[static_cast<std::size_t>(m) * cols + k]);
        const double yv = acc * double(sc);
        ref[static_cast<std::size_t>(m) * R + r] = yv;
        ref_rnd[static_cast<std::size_t>(m) * R + r] = double(round_bf16_scalar(float(yv)));
      }
    }
    ok &= OracleCheck{"fp8_row_gemv[batched_y_row_off_bf16rnd M=2 384x2304]", 1.0 / 64.0, 1e-4, 0.02}(got, ref, &ref_rnd);
  }

  // Q4_0 row GEMV (native uvec4 subgroup shader vs FP64 oracle): BF16/FP16 inputs, 2304 & 3072 cols, batched y_row_off.
  {
    auto check_q4_case = [&](int M, int rA, int rB, int cols, DType in_dt, DType out_dt, ops::ActRounding rnd) -> bool {
      const int R = rA + rB;
      const int cols32 = cols / 32;
      std::vector<float> xv = randn(rng, static_cast<std::size_t>(M) * cols, 0.7);
      std::vector<std::uint16_t> x16(xv.size());
      for (std::size_t i = 0; i < xv.size(); ++i) {
        if (in_dt == DType::FP16) {
          x16[i] = float_to_act_bits(xv[i], true);
          xv[i] = act::host_fp16_bits_to_float(x16[i]);
        } else {
          xv[i] = round_bf16_scalar(xv[i]);
          x16[i] = float_to_act_bits(xv[i], false);
        }
      }
      auto fill_q4 = [&](int rows, std::vector<std::uint8_t>& nib, std::vector<std::uint16_t>& sc) {
        nib.resize(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 2));
        sc.resize(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols32));
        for (auto& b : nib) b = static_cast<std::uint8_t>(rng.next() & 0xffu);
        for (auto& s : sc) s = act::host_float_to_fp16_bits(static_cast<float>(rng.uniform(0.002, 0.05)));
      };
      std::vector<std::uint8_t> nA, nB;
      std::vector<std::uint16_t> sA, sB;
      fill_q4(rA, nA, sA);
      fill_q4(rB, nB, sB);

      const std::size_t y_elem = (out_dt == DType::FP32) ? 4u : 2u;
      DeviceBuffer d_x(x16.size() * 2), d_nA(nA.size()), d_nB(nB.size()),
          d_sA(sA.size() * 2), d_sB(sB.size() * 2), d_y(static_cast<std::size_t>(M) * R * y_elem);
      d_x.copy_from_host(x16.data(), x16.size() * 2);
      d_nA.copy_from_host(nA.data(), nA.size());
      d_nB.copy_from_host(nB.data(), nB.size());
      d_sA.copy_from_host(sA.data(), sA.size() * 2);
      d_sB.copy_from_host(sB.data(), sB.size() * 2);
      d_y.fill(0);

      ops::Q4RowGemvDesc dA{M, rA, cols, cols, cols, R, 0, in_dt, out_dt, rnd, false};
      ops::Q4RowGemvDesc dB{M, rB, cols, cols, cols, R, rA, in_dt, out_dt, rnd, true};
      const auto pA = ops::run_q4_row_gemv(
          dA, ops::Q4RowGemvArgs{d_x.p, d_nA.p, static_cast<const std::uint16_t*>(d_sA.p), d_y.p}, stream.handle());
      const auto pB = ops::run_q4_row_gemv(
          dB, ops::Q4RowGemvArgs{d_x.p, d_nB.p, static_cast<const std::uint16_t*>(d_sB.p), d_y.p}, stream.handle());
      stream.synchronize();

      std::vector<float> got(static_cast<std::size_t>(M) * R);
      if (out_dt == DType::FP32) {
        d_y.copy_to_host(got.data(), got.size() * 4);
      } else {
        std::vector<std::uint16_t> y16(got.size());
        d_y.copy_to_host(y16.data(), y16.size() * 2);
        for (std::size_t i = 0; i < y16.size(); ++i) {
          got[i] = (out_dt == DType::FP16) ? act::host_fp16_bits_to_float(y16[i]) : act::host_bf16_bits_to_float(y16[i]);
        }
      }

      std::vector<double> ref(got.size()), ref_rnd(got.size());
      for (int m = 0; m < M; ++m) {
        for (int r = 0; r < R; ++r) {
          const std::uint8_t* nr = (r < rA) ? (nA.data() + static_cast<std::size_t>(r) * (cols / 2))
                                            : (nB.data() + static_cast<std::size_t>(r - rA) * (cols / 2));
          const std::uint16_t* sr = (r < rA) ? (sA.data() + static_cast<std::size_t>(r) * cols32)
                                             : (sB.data() + static_cast<std::size_t>(r - rA) * cols32);
          double acc = 0.0;
          for (int b = 0; b < cols32; ++b) {
            const double sc = double(act::host_fp16_bits_to_float(sr[b]));
            for (int i = 0; i < 16; ++i) {
              const std::uint8_t byte = nr[static_cast<std::size_t>(b) * 16u + i];
              const double w0 = (double(byte & 0xfu) - 8.0) * sc;
              const double w1 = (double(byte >> 4u) - 8.0) * sc;
              acc += w0 * double(xv[static_cast<std::size_t>(m) * cols + b * 32 + 2 * i]);
              acc += w1 * double(xv[static_cast<std::size_t>(m) * cols + b * 32 + 2 * i + 1]);
            }
          }
          ref[static_cast<std::size_t>(m) * R + r] = acc;
          if (out_dt == DType::BF16 || rnd == ops::ActRounding::Bf16Rn) {
            ref_rnd[static_cast<std::size_t>(m) * R + r] = double(round_bf16_scalar(float(acc)));
          } else if (out_dt == DType::FP16 || rnd == ops::ActRounding::Fp16RnSat) {
            ref_rnd[static_cast<std::size_t>(m) * R + r] =
                double(act::host_fp16_bits_to_float(act::host_float_to_fp16_bits(float(acc))));
          } else {
            ref_rnd[static_cast<std::size_t>(m) * R + r] = acc;
          }
        }
      }
      char msg[160];
      std::snprintf(msg, sizeof(msg), "q4_row_gemv[%s %s->%s M=%d (%d+%d)x%d]",
                    (pA == ops::DispatchPath::Native && pB == ops::DispatchPath::Native) ? "Native" : "Fallback",
                    dt_label(in_dt), dt_label(out_dt), M, rA, rB, cols);
      const double rel_tol = (out_dt == DType::BF16 || rnd == ops::ActRounding::Bf16Rn)
                                 ? (1.0 / 64.0)
                                 : ((out_dt == DType::FP16 || rnd == ops::ActRounding::Fp16RnSat) ? (1.0 / 256.0) : 1e-4);
      return OracleCheck{msg, rel_tol, 1e-4, 0.02}(got, ref, (out_dt == DType::FP32 && rnd == ops::ActRounding::None) ? nullptr : &ref_rnd);
    };

    ok &= check_q4_case(1, 256, 128, 2304, DType::BF16, DType::FP32, ops::ActRounding::Bf16Rn);
    ok &= check_q4_case(2, 128, 64, 3072, DType::BF16, DType::FP32, ops::ActRounding::Bf16Rn);
    ok &= check_q4_case(1, 128, 32, 2304, DType::FP16, DType::FP16, ops::ActRounding::None);
    ok &= check_q4_case(1, 33, 17, 2304, DType::BF16, DType::FP32, ops::ActRounding::None);
  }

  std::printf("\n%s (%s)\n", ok ? "ALL PASSED" : "FAILED", hal::backend_name(caps.backend));
  return ok ? 0 : 1;
}
