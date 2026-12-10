// Parity test for Inkling-2-Mini EXL3 2/3-bit ops (`exl3_dequant`, `exl3_moe_up`, `exl3_moe_down`)
// and on-disk EXL3 checkpoint inspection/streaming-budget gate.
// 100% CUDA-free when built with CPU or VULKAN backends.

#include "common/scalar_oracle.h"
#include "core/arena.h"
#include "core/exl3_checkpoint.h"
#include "core/hal.h"
#include "core/ops.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <vector>

namespace {

using ingine::DeviceBuffer;
using ingine::DType;
using ingine::test::act_bits_to_float;
using ingine::test::float_to_act_bits;
using ingine::test::float_to_fp16_bits;
using ingine::test::fp16_bits_to_float;
using ingine::test::kSkip;
using ingine::test::OracleCheck;
using ingine::test::randn;
using ingine::test::Rng;
using ingine::test::round_bf16_scalar;
using ingine::test::round_fp16_sat_scalar;
namespace hal = ingine::hal;
namespace ops = ingine::ops;

float mcg_ref(std::uint32_t st16) {
  const std::uint32_t p = st16 * 0xCBAC1FEDu;
  const std::uint32_t u = (p & 0x8fff8fffu) ^ 0x3b603b60u;
  const float lo = fp16_bits_to_float(static_cast<std::uint16_t>(u & 0xffffu));
  const float hi = fp16_bits_to_float(static_cast<std::uint16_t>(u >> 16));
  return fp16_bits_to_float(float_to_fp16_bits(lo + hi, /*clamp_finite=*/true));
}

void fwht128_ref(double* x) {
  for (int h = 1; h < 128; h <<= 1) {
    for (int i = 0; i < 128; i += 2 * h) {
      for (int j = i; j < i + h; ++j) {
        const double a = x[j], b = x[j + h];
        x[j] = a + b;
        x[j + h] = a - b;
      }
    }
  }
  const double inv = 1.0 / std::sqrt(128.0);
  for (int i = 0; i < 128; ++i) x[i] *= inv;
}

struct Exl3Fixture {
  int bits = 2;
  int num_experts = 1;
  int rows = 0;
  int cols = 0;
  std::vector<std::uint8_t> codes;
  std::vector<std::uint16_t> rin;
  std::vector<std::uint16_t> rout;
  std::vector<double> ref_weights;  // [num_experts, rows, cols]
};

Exl3Fixture make_exl3_fixture(Rng& rng, int bits, int num_experts, int rows, int cols) {
  Exl3Fixture f;
  f.bits = bits;
  f.num_experts = num_experts;
  f.rows = rows;
  f.cols = cols;
  const int nt = rows / 16;
  const int kt = cols / 16;
  const int tb = 32 * bits;
  const int nw = 8 * bits;

  f.codes.resize(static_cast<std::size_t>(num_experts) * nt * kt * tb);
  for (auto& c : f.codes) c = static_cast<std::uint8_t>(rng.next());
  f.rin.resize(static_cast<std::size_t>(num_experts) * cols);
  f.rout.resize(static_cast<std::size_t>(num_experts) * rows);
  for (auto& r : f.rin) r = float_to_fp16_bits(static_cast<float>(rng.uniform(-0.15, 0.15)), true);
  for (auto& r : f.rout) r = float_to_fp16_bits(static_cast<float>(rng.uniform(-0.15, 0.15)), true);

  f.ref_weights.resize(static_cast<std::size_t>(num_experts) * rows * cols);
  for (int e = 0; e < num_experts; ++e) {
    std::vector<double> mat(static_cast<std::size_t>(rows) * cols, 0.0);
    for (int n_t = 0; n_t < nt; ++n_t) {
      for (int k_t = 0; k_t < kt; ++k_t) {
        const std::uint8_t* tp =
            f.codes.data() + ((static_cast<std::size_t>(e) * nt + n_t) * kt + k_t) * tb;
        std::uint32_t words[24]{};
        std::memcpy(words, tp, static_cast<std::size_t>(tb));
        for (int lane = 0; lane < 32; ++lane) {
          for (int half = 0; half < 2; ++half) {
            const int t_off = lane * 8 + half * 4;
            const int b0 = (t_off + 257) * bits - 16;
            const int w0 = (b0 >> 5) % nw;
            const int w1 = (w0 + 1) % nw;
            const int sh = b0 & 31;
            const std::uint64_t pair =
                (static_cast<std::uint64_t>(words[w0]) << 32) | static_cast<std::uint64_t>(words[w1]);
            const std::uint32_t win = static_cast<std::uint32_t>((pair << sh) >> 32);
            for (int m = 0; m < 4; ++m) {
              const std::uint32_t st = (win >> (16 - m * bits)) & 0xffffu;
              const int j = half * 4 + m;
              const int kr = (lane & 3) * 2 + (j & 1) + ((j & 2) ? 8 : 0);
              const int nc = (lane >> 2) + ((j & 4) ? 8 : 0);
              mat[static_cast<std::size_t>(n_t * 16 + nc) * cols + (k_t * 16 + kr)] = double(mcg_ref(st));
            }
          }
        }
      }
    }
    for (int r = 0; r < rows; ++r) {
      for (int cb = 0; cb < cols; cb += 128) {
        fwht128_ref(&mat[static_cast<std::size_t>(r) * cols + cb]);
        for (int i = 0; i < 128; ++i) {
          mat[static_cast<std::size_t>(r) * cols + cb + i] *=
              double(fp16_bits_to_float(f.rin[static_cast<std::size_t>(e) * cols + cb + i]));
        }
      }
    }
    for (int c = 0; c < cols; ++c) {
      for (int rb = 0; rb < rows; rb += 128) {
        double col[128];
        for (int i = 0; i < 128; ++i) col[i] = mat[static_cast<std::size_t>(rb + i) * cols + c];
        fwht128_ref(col);
        for (int i = 0; i < 128; ++i) {
          f.ref_weights[(static_cast<std::size_t>(e) * rows + rb + i) * cols + c] =
              col[i] * double(fp16_bits_to_float(f.rout[static_cast<std::size_t>(e) * rows + rb + i]));
        }
      }
    }
  }
  return f;
}

double round_for_dtype(double v, DType dt) {
  if (dt == DType::BF16) return double(round_bf16_scalar(static_cast<float>(v)));
  if (dt == DType::FP16) return double(round_fp16_sat_scalar(static_cast<float>(v)));
  return v;
}

std::vector<std::uint8_t> pack_typed_host(const std::vector<float>& vals, DType dt) {
  if (dt == DType::FP32) {
    std::vector<std::uint8_t> bytes(vals.size() * sizeof(float));
    std::memcpy(bytes.data(), vals.data(), bytes.size());
    return bytes;
  }
  const bool fp16 = (dt == DType::FP16);
  std::vector<std::uint8_t> bytes(vals.size() * sizeof(std::uint16_t));
  for (std::size_t i = 0; i < vals.size(); ++i) {
    const std::uint16_t b = float_to_act_bits(vals[i], fp16);
    std::memcpy(bytes.data() + i * 2, &b, 2);
  }
  return bytes;
}

std::vector<float> unpack_typed_host(const std::vector<std::uint8_t>& bytes, DType dt) {
  if (dt == DType::FP32) {
    std::vector<float> vals(bytes.size() / sizeof(float));
    std::memcpy(vals.data(), bytes.data(), bytes.size());
    return vals;
  }
  const bool fp16 = (dt == DType::FP16);
  std::vector<float> vals(bytes.size() / sizeof(std::uint16_t));
  for (std::size_t i = 0; i < vals.size(); ++i) {
    std::uint16_t b = 0;
    std::memcpy(&b, bytes.data() + i * 2, 2);
    vals[i] = act_bits_to_float(b, fp16);
  }
  return vals;
}

const char* dt_label(DType dt) {
  switch (dt) {
    case DType::FP32: return "fp32";
    case DType::BF16: return "bf16";
    case DType::FP16: return "fp16";
    default: return "other";
  }
}

bool check_dequant_case(const Exl3Fixture& f, const std::vector<std::int32_t>& selected,
                        DType out_dtype, bool force_fallback, std::size_t max_slice,
                        hal::Stream& stream) {
  const std::size_t out_elem_sz = (out_dtype == DType::FP32) ? 4u : 2u;
  const std::size_t out_bytes =
      selected.size() * static_cast<std::size_t>(f.rows) * f.cols * out_elem_sz;

  DeviceBuffer d_codes(f.codes.size()), d_rin(f.rin.size() * 2), d_rout(f.rout.size() * 2),
      d_exp(selected.size() * sizeof(std::int32_t)), d_out(out_bytes);
  d_codes.copy_from_host(f.codes.data(), f.codes.size());
  d_rin.copy_from_host(f.rin.data(), f.rin.size() * 2);
  d_rout.copy_from_host(f.rout.data(), f.rout.size() * 2);
  d_exp.copy_from_host(selected.data(), selected.size() * sizeof(std::int32_t));
  d_out.fill(0);

  ops::Exl3DequantDesc desc;
  desc.bits = f.bits;
  desc.num_experts = f.num_experts;
  desc.num_selected = static_cast<int>(selected.size());
  desc.rows = f.rows;
  desc.cols = f.cols;
  desc.output_dtype = out_dtype;
  desc.max_storage_slice_bytes = max_slice;

  ops::Exl3DequantArgs args{d_codes.p, d_rin.p, d_rout.p,
                            static_cast<const std::int32_t*>(d_exp.p), d_out.p};
  const ops::DispatchPath path = ops::run_exl3_dequant(desc, args, stream.handle(), true, force_fallback);
  stream.synchronize();

  std::vector<std::uint8_t> raw_out(out_bytes);
  d_out.copy_to_host(raw_out.data(), raw_out.size());
  const std::vector<float> got = unpack_typed_host(raw_out, out_dtype);

  const std::size_t mat_elems = static_cast<std::size_t>(f.rows) * f.cols;
  std::vector<double> ref(selected.size() * mat_elems);
  std::vector<double> ref_rnd(selected.size() * mat_elems);
  for (std::size_t s = 0; s < selected.size(); ++s) {
    const std::size_t src_off = static_cast<std::size_t>(selected[s]) * mat_elems;
    for (std::size_t i = 0; i < mat_elems; ++i) {
      const double v = f.ref_weights[src_off + i];
      ref[s * mat_elems + i] = v;
      ref_rnd[s * mat_elems + i] = round_for_dtype(v, out_dtype);
    }
  }

  char msg[160];
  std::snprintf(msg, sizeof(msg), "exl3_dequant[%s bits=%d %dx%d sel=%zu %s slice=%zu]",
                path == ops::DispatchPath::Native ? "Native" : "PortableFallback",
                f.bits, f.rows, f.cols, selected.size(), dt_label(out_dtype), max_slice);
  const double rel_tol = (out_dtype == DType::BF16) ? (1.0 / 64.0) : (out_dtype == DType::FP16 ? 1.0 / 256.0 : 1e-4);
  const OracleCheck chk{msg, rel_tol, 1e-4, 0.02};
  bool ok = chk(got, ref, out_dtype == DType::FP32 ? nullptr : &ref_rnd);
  if (force_fallback) ok &= (path == ops::DispatchPath::PortableFallback);
  return ok;
}

std::vector<std::int32_t> make_routing(Rng& rng, int M, int num_experts, int top_k) {
  std::vector<std::int32_t> idx;
  for (int m = 0; m < M; ++m) {
    std::vector<std::int32_t> perm(static_cast<std::size_t>(num_experts));
    std::iota(perm.begin(), perm.end(), 0);
    for (int i = num_experts - 1; i > 0; --i) {
      std::swap(perm[i], perm[rng.next() % static_cast<std::uint64_t>(i + 1)]);
    }
    idx.insert(idx.end(), perm.begin(), perm.begin() + top_k);
  }
  return idx;
}

bool check_moe_up_case(Rng& rng, int bits, int M, int H, int I, int num_experts, int top_k,
                       DType io_dtype, bool force_fallback, hal::Stream& stream) {
  const Exl3Fixture w13 = make_exl3_fixture(rng, bits, num_experts, 2 * I, H);
  std::vector<float> x_vals = randn(rng, static_cast<std::size_t>(M) * H, 0.8);
  for (float& v : x_vals) v = static_cast<float>(round_for_dtype(v, io_dtype));
  const std::vector<std::uint8_t> x_bytes = pack_typed_host(x_vals, io_dtype);
  const std::vector<std::int32_t> idx = make_routing(rng, M, num_experts, top_k);

  const std::size_t io_elem_sz = (io_dtype == DType::FP32) ? 4u : 2u;
  const std::size_t out_bytes = static_cast<std::size_t>(M) * top_k * I * io_elem_sz;
  DeviceBuffer d_x(x_bytes.size()), d_idx(idx.size() * sizeof(std::int32_t)),
      d_codes(w13.codes.size()), d_rin(w13.rin.size() * 2), d_rout(w13.rout.size() * 2), d_out(out_bytes);
  d_x.copy_from_host(x_bytes.data(), x_bytes.size());
  d_idx.copy_from_host(idx.data(), idx.size() * sizeof(std::int32_t));
  d_codes.copy_from_host(w13.codes.data(), w13.codes.size());
  d_rin.copy_from_host(w13.rin.data(), w13.rin.size() * 2);
  d_rout.copy_from_host(w13.rout.data(), w13.rout.size() * 2);
  d_out.fill(0);

  ops::Exl3MoeUpDesc desc;
  desc.bits = bits;
  desc.M = M;
  desc.hidden_size = H;
  desc.inter_size = I;
  desc.num_experts = num_experts;
  desc.top_k = top_k;
  desc.io_dtype = io_dtype;
  desc.gate_softcap = 4.0f;
  desc.up_softcap = 25.0f;

  ops::Exl3MoeUpArgs args{d_x.p, static_cast<const std::int32_t*>(d_idx.p),
                          d_codes.p, d_rin.p, d_rout.p, d_out.p};
  const ops::DispatchPath path = ops::run_exl3_moe_up(desc, args, stream.handle(), true, force_fallback);
  stream.synchronize();

  std::vector<std::uint8_t> raw_out(out_bytes);
  d_out.copy_to_host(raw_out.data(), raw_out.size());
  const std::vector<float> got = unpack_typed_host(raw_out, io_dtype);

  std::vector<double> ref(static_cast<std::size_t>(M) * top_k * I);
  std::vector<double> ref_rnd(ref.size());
  for (int m = 0; m < M; ++m) {
    for (int k = 0; k < top_k; ++k) {
      const int e = idx[static_cast<std::size_t>(m) * top_k + k];
      for (int i = 0; i < I; ++i) {
        double acc_g = 0.0, acc_u = 0.0;
        const double* row_g = &w13.ref_weights[(static_cast<std::size_t>(e) * 2 * I + i) * H];
        const double* row_u = &w13.ref_weights[(static_cast<std::size_t>(e) * 2 * I + I + i) * H];
        for (int h = 0; h < H; ++h) {
          const double xh = double(x_vals[static_cast<std::size_t>(m) * H + h]);
          acc_g += row_g[h] * xh;
          acc_u += row_u[h] * xh;
        }
        const double g = round_for_dtype(acc_g, io_dtype);
        const double u = round_for_dtype(acc_u, io_dtype);
        const double a = (std::tanh(g / 4.0) * 4.0) / (1.0 + std::exp(-g)) * (std::tanh(u / 25.0) * 25.0);
        const std::size_t o = (static_cast<std::size_t>(m) * top_k + k) * I + i;
        ref[o] = a;
        ref_rnd[o] = round_for_dtype(a, io_dtype);
      }
    }
  }

  char msg[160];
  std::snprintf(msg, sizeof(msg), "exl3_moe_up[%s bits=%d M=%d H=%d I=%d %s]",
                path == ops::DispatchPath::Native ? "Native" : "PortableFallback",
                bits, M, H, I, dt_label(io_dtype));
  const double rel_tol = (io_dtype == DType::BF16) ? (1.0 / 64.0) : (io_dtype == DType::FP16 ? 1.0 / 256.0 : 1e-4);
  const OracleCheck chk{msg, rel_tol, 1e-4, 0.02};
  bool ok = chk(got, ref, io_dtype == DType::FP32 ? nullptr : &ref_rnd);
  if (force_fallback) ok &= (path == ops::DispatchPath::PortableFallback);
  return ok;
}

bool check_moe_down_case(Rng& rng, int bits, int M, int H, int I, int num_experts, int top_k,
                         DType act_dtype, bool apply_short_conv, bool force_fallback, hal::Stream& stream) {
  const Exl3Fixture w2 = make_exl3_fixture(rng, bits, num_experts, H, I);
  std::vector<float> act_vals = randn(rng, static_cast<std::size_t>(M) * top_k * I, 0.5);
  for (float& v : act_vals) v = static_cast<float>(round_for_dtype(v, act_dtype));
  const std::vector<std::uint8_t> act_bytes = pack_typed_host(act_vals, act_dtype);
  const std::vector<std::int32_t> idx = make_routing(rng, M, num_experts, top_k);

  std::vector<float> r_wts(static_cast<std::size_t>(M) * top_k);
  for (int m = 0; m < M; ++m) {
    float s = 0.0f;
    for (int k = 0; k < top_k; ++k) {
      r_wts[m * top_k + k] = static_cast<float>(rng.uniform(0.1, 1.0));
      s += r_wts[m * top_k + k];
    }
    for (int k = 0; k < top_k; ++k) r_wts[m * top_k + k] /= s;
  }

  std::vector<float> conv_w = randn(rng, static_cast<std::size_t>(H) * 4, 0.4);
  std::vector<float> conv_st0 = randn(rng, static_cast<std::size_t>(3) * H, 0.3);

  const std::size_t out_bytes = static_cast<std::size_t>(M) * H * sizeof(float);
  DeviceBuffer d_act(act_bytes.size()), d_idx(idx.size() * sizeof(std::int32_t)),
      d_rw(r_wts.size() * sizeof(float)), d_codes(w2.codes.size()), d_rin(w2.rin.size() * 2),
      d_rout(w2.rout.size() * 2), d_cw(conv_w.size() * sizeof(float)),
      d_st(conv_st0.size() * sizeof(float)), d_out(out_bytes), d_hist(out_bytes);
  d_act.copy_from_host(act_bytes.data(), act_bytes.size());
  d_idx.copy_from_host(idx.data(), idx.size() * sizeof(std::int32_t));
  d_rw.copy_from_host(r_wts.data(), r_wts.size() * sizeof(float));
  d_codes.copy_from_host(w2.codes.data(), w2.codes.size());
  d_rin.copy_from_host(w2.rin.data(), w2.rin.size() * 2);
  d_rout.copy_from_host(w2.rout.data(), w2.rout.size() * 2);
  d_cw.copy_from_host(conv_w.data(), conv_w.size() * sizeof(float));
  d_st.copy_from_host(conv_st0.data(), conv_st0.size() * sizeof(float));
  d_out.fill(0);
  d_hist.fill(0);

  ops::Exl3MoeDownDesc desc;
  desc.bits = bits;
  desc.M = M;
  desc.hidden_size = H;
  desc.inter_size = I;
  desc.num_experts = num_experts;
  desc.top_k = top_k;
  desc.act_dtype = act_dtype;
  desc.apply_short_conv = apply_short_conv;

  ops::Exl3MoeDownArgs args{
      d_act.p,
      static_cast<const std::int32_t*>(d_idx.p),
      static_cast<const float*>(d_rw.p),
      d_codes.p,
      d_rin.p,
      d_rout.p,
      apply_short_conv ? static_cast<const float*>(d_cw.p) : nullptr,
      apply_short_conv ? static_cast<float*>(d_st.p) : nullptr,
      static_cast<float*>(d_out.p),
      static_cast<float*>(d_hist.p),
  };
  const ops::DispatchPath path = ops::run_exl3_moe_down(desc, args, stream.handle(), true, force_fallback);
  stream.synchronize();

  std::vector<float> got_out(static_cast<std::size_t>(M) * H);
  std::vector<float> got_hist(static_cast<std::size_t>(M) * H);
  std::vector<float> got_st(static_cast<std::size_t>(3) * H);
  d_out.copy_to_host(got_out.data(), out_bytes);
  d_hist.copy_to_host(got_hist.data(), out_bytes);
  d_st.copy_to_host(got_st.data(), conv_st0.size() * sizeof(float));

  std::vector<double> ref_hist(static_cast<std::size_t>(M) * H, 0.0);
  for (int m = 0; m < M; ++m) {
    for (int c = 0; c < H; ++c) {
      double s = 0.0;
      for (int k = 0; k < top_k; ++k) {
        const int e = idx[static_cast<std::size_t>(m) * top_k + k];
        const double* row = &w2.ref_weights[(static_cast<std::size_t>(e) * H + c) * I];
        double y = 0.0;
        for (int i = 0; i < I; ++i) {
          y += row[i] * double(act_vals[(static_cast<std::size_t>(m) * top_k + k) * I + i]);
        }
        s += double(r_wts[m * top_k + k]) * round_for_dtype(y, act_dtype);
      }
      ref_hist[static_cast<std::size_t>(m) * H + c] = s;
    }
  }

  std::vector<double> ref_out(ref_hist.size());
  std::vector<double> ref_st(static_cast<std::size_t>(3) * H);
  if (apply_short_conv) {
    const double inv_s5 = 1.0 / std::sqrt(5.0);
    for (int c = 0; c < H; ++c) {
      std::vector<double> ext(static_cast<std::size_t>(M + 3));
      for (int j = 0; j < 3; ++j) ext[j] = double(conv_st0[j * H + c]);
      for (int m = 0; m < M; ++m) ext[3 + m] = ref_hist[static_cast<std::size_t>(m) * H + c];
      for (int m = 0; m < M; ++m) {
        double a = 0.0;
        for (int j = 0; j < 4; ++j) a += double(conv_w[c * 4 + j]) * ext[m + j];
        ref_out[static_cast<std::size_t>(m) * H + c] = (a + ext[m + 3]) * inv_s5;
      }
      for (int j = 0; j < 3; ++j) ref_st[j * H + c] = ext[M + j];
    }
  } else {
    ref_out = ref_hist;
    for (std::size_t i = 0; i < ref_st.size(); ++i) ref_st[i] = double(conv_st0[i]);
  }

  char msg[160];
  std::snprintf(msg, sizeof(msg), "exl3_moe_down[%s bits=%d M=%d H=%d I=%d %s conv=%d]",
                path == ops::DispatchPath::Native ? "Native" : "PortableFallback",
                bits, M, H, I, dt_label(act_dtype), int(apply_short_conv));
  bool ok = OracleCheck{msg, 1e-3, 1e-4, 0.02}(got_hist, ref_hist);
  ok &= OracleCheck{"exl3_moe_down_out", 1e-3, 1e-4, 0.02}(got_out, ref_out);
  ok &= OracleCheck{"exl3_moe_down_state", 1e-4, 1e-4, 0.02}(got_st, ref_st);
  if (force_fallback) ok &= (path == ops::DispatchPath::PortableFallback);
  return ok;
}

bool check_real_checkpoint_if_present(const hal::DeviceCaps& caps) {
  const char* env_dir = std::getenv("INGINE_TEST_EXL3_CKPT_DIR");
  if (!env_dir || env_dir[0] == '\0') {
    std::printf("INFO INGINE_TEST_EXL3_CKPT_DIR unset - skipped real EXL3 9G checkpoint check\n");
    return true;
  }
  const std::filesystem::path ckpt_dir = env_dir;
  if (!std::filesystem::is_directory(ckpt_dir)) {
    std::printf("INFO real EXL3 9G checkpoint not on filesystem (%s) - skipped directory check\n",
                ckpt_dir.string().c_str());
    return true;
  }
  const auto summary = ingine::model::inspect_exl3_checkpoint_dir(ckpt_dir);
  bool ok = (summary.num_layers == 24 && summary.hidden_size == 2304 && summary.inter_size == 1152 &&
             summary.num_experts == 128 && summary.top_k == 8 && summary.exl3_2_count == 20 &&
             summary.exl3_3_count == 28 && summary.fp8_row_count == 177 && summary.q4_0_count == 1);
  if (caps.max_storage_buffer_range > 0) {
    ok &= (summary.max_single_expert_bytes <= caps.max_storage_buffer_range);
    ok &= (summary.max_layer_expert_tensor_bytes > caps.max_storage_buffer_range);
  }
  std::string reason;
  ok &= ingine::model::fits_mobile_streaming_budget(
      summary, 3500ull << 20, 512ull << 20, 900ull << 20, &reason);
  ok &= !ingine::model::fits_mobile_streaming_budget(
      summary, 1500ull << 20, 512ull << 20, 900ull << 20, &reason);
  std::printf("%s inspect_exl3_checkpoint_dir(%s): tensors=%zu exl3_2=%d exl3_3=%d fp8=%d dense=%.1fMiB moe=%.1fMiB vision=%.1fMiB max_expert=%.2fMiB\n",
              ok ? "PASS" : "FAIL", ckpt_dir.string().c_str(), summary.tensor_count,
              summary.exl3_2_count, summary.exl3_3_count, summary.fp8_row_count,
              double(summary.dense_core_bytes) / (1024.0 * 1024.0),
              double(summary.moe_experts_bytes) / (1024.0 * 1024.0),
              double(summary.vision_bytes) / (1024.0 * 1024.0),
              double(summary.max_single_expert_bytes) / (1024.0 * 1024.0));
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
  Rng rng(20261125ull);
  bool ok = true;

  // Dequant: 2-bit and 3-bit across FP32, BF16, FP16 + forced per-expert buffer slicing + fallback.
  {
    const Exl3Fixture f2 = make_exl3_fixture(rng, 2, 4, 128, 256);
    const Exl3Fixture f3 = make_exl3_fixture(rng, 3, 4, 256, 128);
    const std::vector<std::int32_t> sel = {3, 1};
    const std::size_t one_exp_bytes_2 = static_cast<std::size_t>(128 / 16) * (256 / 16) * (32 * 2);

    ok &= check_dequant_case(f2, sel, DType::FP32, false, 128u << 20, stream);
    ok &= check_dequant_case(f2, sel, DType::BF16, false, 128u << 20, stream);
    ok &= check_dequant_case(f2, sel, DType::FP16, false, 128u << 20, stream);
    ok &= check_dequant_case(f2, sel, DType::BF16, false, one_exp_bytes_2, stream);  // forced slice!
    ok &= check_dequant_case(f2, sel, DType::BF16, true, 128u << 20, stream);

    ok &= check_dequant_case(f3, sel, DType::FP32, false, 128u << 20, stream);
    ok &= check_dequant_case(f3, sel, DType::BF16, false, 128u << 20, stream);
    ok &= check_dequant_case(f3, sel, DType::FP16, false, 128u << 20, stream);
    ok &= check_dequant_case(f3, sel, DType::FP16, true, 128u << 20, stream);
  }

  // Fused moe_up: 2-bit and 3-bit, M=1 & M=3, BF16 & FP16 & FP32 + Inkling shape.
  ok &= check_moe_up_case(rng, 2, 1, 256, 128, 4, 2, DType::BF16, false, stream);
  ok &= check_moe_up_case(rng, 2, 3, 256, 128, 4, 2, DType::FP16, false, stream);
  ok &= check_moe_up_case(rng, 3, 2, 256, 128, 4, 2, DType::FP32, false, stream);
  ok &= check_moe_up_case(rng, 3, 2, 256, 128, 4, 2, DType::BF16, true, stream);
  ok &= check_moe_up_case(rng, 2, 1, 2304, 1152, 2, 2, DType::BF16, false, stream);

  // moe_down: 2-bit and 3-bit, M=1 & M=3, with & without short conv, plus Inkling shape.
  ok &= check_moe_down_case(rng, 3, 1, 256, 128, 4, 2, DType::BF16, true, false, stream);
  ok &= check_moe_down_case(rng, 3, 3, 256, 128, 4, 2, DType::FP16, true, false, stream);
  ok &= check_moe_down_case(rng, 2, 2, 256, 128, 4, 2, DType::BF16, false, false, stream);
  ok &= check_moe_down_case(rng, 3, 2, 256, 128, 4, 2, DType::BF16, true, true, stream);
  ok &= check_moe_down_case(rng, 3, 1, 2304, 1152, 2, 2, DType::BF16, true, false, stream);

  ok &= check_real_checkpoint_if_present(caps);

  // Real Inkling-2-Mini W13 top-8 shape: 8 selected 2-bit 2304x2304 experts under 128 MiB limit.
  {
    const Exl3Fixture f_w13 = make_exl3_fixture(rng, 2, 8, 2304, 2304);
    const std::vector<std::int32_t> sel8 = {7, 5, 3, 1, 6, 4, 2, 0};
    const std::size_t mat_elems = static_cast<std::size_t>(f_w13.rows) * f_w13.cols;
    DeviceBuffer d_codes(f_w13.codes.size()), d_rin(f_w13.rin.size() * 2),
        d_rout(f_w13.rout.size() * 2), d_exp(sel8.size() * sizeof(std::int32_t));
    d_codes.copy_from_host(f_w13.codes.data(), f_w13.codes.size());
    d_rin.copy_from_host(f_w13.rin.data(), f_w13.rin.size() * 2);
    d_rout.copy_from_host(f_w13.rout.data(), f_w13.rout.size() * 2);
    d_exp.copy_from_host(sel8.data(), sel8.size() * sizeof(std::int32_t));

    auto run_top8_w13 = [&](DType out_dtype) {
      const std::size_t elem_sz = (out_dtype == DType::FP32) ? 4u : 2u;
      const std::size_t one_bytes = mat_elems * elem_sz;
      const std::size_t total_bytes = sel8.size() * one_bytes;
      DeviceBuffer d_out(total_bytes);
      d_out.fill(0);

      ops::Exl3DequantDesc desc;
      desc.bits = f_w13.bits;
      desc.num_experts = f_w13.num_experts;
      desc.num_selected = static_cast<int>(sel8.size());
      desc.rows = f_w13.rows;
      desc.cols = f_w13.cols;
      desc.output_dtype = out_dtype;
      desc.max_storage_slice_bytes = 128u << 20;

      ops::Exl3DequantArgs args{d_codes.p, d_rin.p, d_rout.p,
                                static_cast<const std::int32_t*>(d_exp.p), d_out.p};
      const ops::OpResolution expected_res = ops::resolve_exl3_dequant(desc, true);
      const ops::DispatchPath path = ops::run_exl3_dequant(desc, args, stream.handle(), true, false);
      stream.synchronize();
      bool dt_ok = expected_res.supported && (path == expected_res.path);
      if (caps.backend == hal::BackendKind::Vulkan || caps.backend == hal::BackendKind::Cpu) {
        dt_ok &= (path == ops::DispatchPath::Native);
      }
      if (!dt_ok) {
        std::printf("FAIL exl3_dequant_top8 dispatch path mismatch (backend=%s got=%s expected=%s)\n",
                    hal::backend_name(caps.backend),
                    path == ops::DispatchPath::Native ? "Native" : "PortableFallback",
                    expected_res.path == ops::DispatchPath::Native ? "Native" : "PortableFallback");
      }

      std::vector<std::uint8_t> raw_all(total_bytes);
      d_out.copy_to_host(raw_all.data(), raw_all.size());
      const double rel_tol = (out_dtype == DType::BF16) ? (1.0 / 64.0) : 1e-4;
      std::vector<double> ref_one(mat_elems);
      std::vector<double> ref_rnd(mat_elems);
      for (std::size_t s = 0; s < sel8.size(); ++s) {
        std::vector<std::uint8_t> raw_one(
            raw_all.begin() + static_cast<std::ptrdiff_t>(s * one_bytes),
            raw_all.begin() + static_cast<std::ptrdiff_t>((s + 1) * one_bytes));
        const std::vector<float> got_one = unpack_typed_host(raw_one, out_dtype);
        const std::size_t src_off = static_cast<std::size_t>(sel8[s]) * mat_elems;
        for (std::size_t i = 0; i < mat_elems; ++i) {
          const double v = f_w13.ref_weights[src_off + i];
          ref_one[i] = v;
          ref_rnd[i] = round_for_dtype(v, out_dtype);
        }
        char msg[160];
        std::snprintf(msg, sizeof(msg), "exl3_dequant_top8[%s bits=2 2304x2304 sel=%zu/8 %s slice=128MiB]",
                      path == ops::DispatchPath::Native ? "Native" : "Fallback",
                      s + 1, dt_label(out_dtype));
        const OracleCheck chk{msg, rel_tol, 1e-4, 0.02};
        dt_ok &= chk(got_one, ref_one, out_dtype == DType::FP32 ? nullptr : &ref_rnd);
      }
      return dt_ok;
    };

    ok &= run_top8_w13(DType::BF16);
    ok &= run_top8_w13(DType::FP32);
  }

  // Direct per-slot disjoint-buffer parity for run_exl3_moe_up_direct & run_exl3_moe_down_direct
  // (exercises zero-copy Vulkan LRU slab addressing & concurrent barrier-free slot dispatches).
  {
    const int M = 1, H = 2304, I = 1152, top_k = 4, bits_up = 2, bits_dn = 3;
    const Exl3Fixture w13 = make_exl3_fixture(rng, bits_up, top_k, 2 * I, H);
    const Exl3Fixture w2 = make_exl3_fixture(rng, bits_dn, top_k, H, I);
    std::vector<float> xv = randn(rng, H, 0.7);
    for (float& v : xv) v = static_cast<float>(round_for_dtype(v, DType::BF16));
    const std::vector<std::uint8_t> x_bytes = pack_typed_host(xv, DType::BF16);
    std::vector<float> rw(top_k);
    for (int k = 0; k < top_k; ++k) rw[k] = static_cast<float>(rng.uniform(0.1, 0.5));
    std::vector<float> cw = randn(rng, static_cast<std::size_t>(H) * 4, 0.3);
    std::vector<float> cs = randn(rng, static_cast<std::size_t>(3) * H, 0.3);
    const std::vector<std::int32_t> idx_packed = {0, 1, 2, 3};

    // Disjoint per-expert DeviceBuffers (simulating distinct Vulkan LRU slabs).
    const std::size_t c13_s = w13.codes.size() / top_k;
    const std::size_t c2_s = w2.codes.size() / top_k;
    std::vector<DeviceBuffer> sl_c13, sl_r13i, sl_r13o, sl_c2, sl_r2i, sl_r2o;
    std::vector<ops::Exl3ExpertSlice> up_slices(top_k), dn_slices(top_k);
    for (int k = 0; k < top_k; ++k) {
      sl_c13.emplace_back(c13_s);
      sl_c13.back().copy_from_host(w13.codes.data() + k * c13_s, c13_s);
      sl_r13i.emplace_back(static_cast<std::size_t>(H) * 2);
      sl_r13i.back().copy_from_host(w13.rin.data() + static_cast<std::size_t>(k) * H, static_cast<std::size_t>(H) * 2);
      sl_r13o.emplace_back(static_cast<std::size_t>(2 * I) * 2);
      sl_r13o.back().copy_from_host(w13.rout.data() + static_cast<std::size_t>(k) * (2 * I), static_cast<std::size_t>(2 * I) * 2);
      up_slices[k] = {sl_c13.back().p, sl_r13i.back().p, sl_r13o.back().p};

      sl_c2.emplace_back(c2_s);
      sl_c2.back().copy_from_host(w2.codes.data() + k * c2_s, c2_s);
      sl_r2i.emplace_back(static_cast<std::size_t>(I) * 2);
      sl_r2i.back().copy_from_host(w2.rin.data() + static_cast<std::size_t>(k) * I, static_cast<std::size_t>(I) * 2);
      sl_r2o.emplace_back(static_cast<std::size_t>(H) * 2);
      sl_r2o.back().copy_from_host(w2.rout.data() + static_cast<std::size_t>(k) * H, static_cast<std::size_t>(H) * 2);
      dn_slices[k] = {sl_c2.back().p, sl_r2i.back().p, sl_r2o.back().p};
    }

    DeviceBuffer d_x(x_bytes.size()), d_idx(idx_packed.size() * 4), d_rw(rw.size() * 4),
        d_cw(cw.size() * 4), d_cs_ref(cs.size() * 4), d_cs_dir(cs.size() * 4),
        d_act_ref(static_cast<std::size_t>(top_k) * I * 2), d_act_dir(static_cast<std::size_t>(top_k) * I * 2),
        d_out_ref(static_cast<std::size_t>(H) * 4), d_out_dir(static_cast<std::size_t>(H) * 4),
        d_c13_all(w13.codes.size()), d_r13i_all(w13.rin.size() * 2), d_r13o_all(w13.rout.size() * 2),
        d_c2_all(w2.codes.size()), d_r2i_all(w2.rin.size() * 2), d_r2o_all(w2.rout.size() * 2);
    d_x.copy_from_host(x_bytes.data(), x_bytes.size());
    d_idx.copy_from_host(idx_packed.data(), idx_packed.size() * 4);
    d_rw.copy_from_host(rw.data(), rw.size() * 4);
    d_cw.copy_from_host(cw.data(), cw.size() * 4);
    d_cs_ref.copy_from_host(cs.data(), cs.size() * 4);
    d_cs_dir.copy_from_host(cs.data(), cs.size() * 4);
    d_c13_all.copy_from_host(w13.codes.data(), w13.codes.size());
    d_r13i_all.copy_from_host(w13.rin.data(), w13.rin.size() * 2);
    d_r13o_all.copy_from_host(w13.rout.data(), w13.rout.size() * 2);
    d_c2_all.copy_from_host(w2.codes.data(), w2.codes.size());
    d_r2i_all.copy_from_host(w2.rin.data(), w2.rin.size() * 2);
    d_r2o_all.copy_from_host(w2.rout.data(), w2.rout.size() * 2);

    ops::Exl3MoeUpDesc up_d{bits_up, M, H, I, top_k, top_k, DType::BF16, 4.0f, 25.0f};
    ops::Exl3MoeDownDesc dn_d{bits_dn, M, H, I, top_k, top_k, DType::BF16, true};
    ops::run_exl3_moe_up(up_d, {d_x.p, static_cast<const std::int32_t*>(d_idx.p), d_c13_all.p, d_r13i_all.p, d_r13o_all.p, d_act_ref.p}, stream.handle());
    ops::run_exl3_moe_down(dn_d, {d_act_ref.p, static_cast<const std::int32_t*>(d_idx.p), static_cast<const float*>(d_rw.p), d_c2_all.p, d_r2i_all.p, d_r2o_all.p, static_cast<const float*>(d_cw.p), static_cast<float*>(d_cs_ref.p), static_cast<float*>(d_out_ref.p), nullptr}, stream.handle());
    ops::run_exl3_moe_up_direct(up_d, d_x.p, up_slices, d_act_dir.p, stream.handle());
    ops::run_exl3_moe_down_direct(dn_d, d_act_dir.p, static_cast<const float*>(d_rw.p), dn_slices, static_cast<const float*>(d_cw.p), static_cast<float*>(d_cs_dir.p), static_cast<float*>(d_out_dir.p), nullptr, stream.handle());
    stream.synchronize();

    std::vector<float> out_ref(H), out_dir(H);
    d_out_ref.copy_to_host(out_ref.data(), out_ref.size() * 4);
    d_out_dir.copy_to_host(out_dir.data(), out_dir.size() * 4);
    float max_diff = 0.0f;
    for (int i = 0; i < H; ++i) max_diff = std::max(max_diff, std::fabs(out_ref[i] - out_dir[i]));
    const bool dir_ok = (max_diff == 0.0f);
    std::printf("%s exl3_moe_direct_disjoint_slabs[bits=2/3 top_k=4 2304x1152]: max_abs_diff=%.6g\n",
                dir_ok ? "PASS" : "FAIL", max_diff);
    ok &= dir_ok;

    // Combined single-slab per-expert parity for batched direct8 (d8) shaders (top_k=8, 2304x1152):
    // packs [w13_codes|w13_rin|w13_rout|w2_codes|w2_rin|w2_rout] per expert inside shared 256B-aligned slabs.
    {
      const int top_k8 = 8;
      const Exl3Fixture w13_8 = make_exl3_fixture(rng, bits_up, top_k8, 2 * I, H);
      const Exl3Fixture w2_8 = make_exl3_fixture(rng, bits_dn, top_k8, H, I);
      std::vector<float> rw8(top_k8);
      for (int k = 0; k < top_k8; ++k) rw8[k] = static_cast<float>(rng.uniform(0.1, 0.5));
      const std::vector<std::int32_t> idx8 = {0, 1, 2, 3, 4, 5, 6, 7};
      auto a256 = [](std::size_t n) { return (n + 255u) & ~std::size_t(255u); };
      const std::size_t c13_s8 = w13_8.codes.size() / top_k8;
      const std::size_t r13i_s = static_cast<std::size_t>(H) * 2;
      const std::size_t r13o_s = static_cast<std::size_t>(2 * I) * 2;
      const std::size_t c2_s8 = w2_8.codes.size() / top_k8;
      const std::size_t r2i_s = static_cast<std::size_t>(I) * 2;
      const std::size_t r2o_s = static_cast<std::size_t>(H) * 2;
      const std::size_t o_r13i = a256(c13_s8);
      const std::size_t o_r13o = a256(o_r13i + r13i_s);
      const std::size_t o_c2 = a256(o_r13o + r13o_s);
      const std::size_t o_r2i = a256(o_c2 + c2_s8);
      const std::size_t o_r2o = a256(o_r2i + r2i_s);
      const std::size_t slot_sz = a256(o_r2o + r2o_s);
      // Put 4 experts in slab A and 4 experts in slab B (exact production multi-slab layout!)
      std::vector<std::uint8_t> h_slab_a(slot_sz * 4, 0), h_slab_b(slot_sz * 4, 0);
      DeviceBuffer slab_a(slot_sz * 4), slab_b(slot_sz * 4);
      std::vector<ops::Exl3ExpertSlice> up8(top_k8), dn8(top_k8);
      for (int k = 0; k < top_k8; ++k) {
        std::vector<std::uint8_t>& hsl = (k < 4) ? h_slab_a : h_slab_b;
        DeviceBuffer& sl = (k < 4) ? slab_a : slab_b;
        const std::size_t boff = static_cast<std::size_t>(k & 3) * slot_sz;
        std::uint8_t* hbase = hsl.data() + boff;
        std::memcpy(hbase, w13_8.codes.data() + k * c13_s8, c13_s8);
        std::memcpy(hbase + o_r13i, w13_8.rin.data() + static_cast<std::size_t>(k) * H, r13i_s);
        std::memcpy(hbase + o_r13o, w13_8.rout.data() + static_cast<std::size_t>(k) * (2 * I), r13o_s);
        std::memcpy(hbase + o_c2, w2_8.codes.data() + k * c2_s8, c2_s8);
        std::memcpy(hbase + o_r2i, w2_8.rin.data() + static_cast<std::size_t>(k) * I, r2i_s);
        std::memcpy(hbase + o_r2o, w2_8.rout.data() + static_cast<std::size_t>(k) * H, r2o_s);
        auto* dbase = static_cast<std::uint8_t*>(sl.p) + boff;
        up8[k] = {dbase, dbase + o_r13i, dbase + o_r13o};
        dn8[k] = {dbase + o_c2, dbase + o_r2i, dbase + o_r2o};
      }
      slab_a.copy_from_host(h_slab_a.data(), h_slab_a.size());
      slab_b.copy_from_host(h_slab_b.data(), h_slab_b.size());
      DeviceBuffer d_idx8(idx8.size() * 4), d_rw8(rw8.size() * 4),
          d_cs8_ref(cs.size() * 4), d_cs8_dir(cs.size() * 4),
          d_act8_ref(static_cast<std::size_t>(top_k8) * I * 2), d_act8_dir(static_cast<std::size_t>(top_k8) * I * 2),
          d_out8_ref(static_cast<std::size_t>(H) * 4), d_out8_dir(static_cast<std::size_t>(H) * 4),
          d_c13_8(w13_8.codes.size()), d_r13i_8(w13_8.rin.size() * 2), d_r13o_8(w13_8.rout.size() * 2),
          d_c2_8(w2_8.codes.size()), d_r2i_8(w2_8.rin.size() * 2), d_r2o_8(w2_8.rout.size() * 2);
      d_idx8.copy_from_host(idx8.data(), idx8.size() * 4);
      d_rw8.copy_from_host(rw8.data(), rw8.size() * 4);
      d_cs8_ref.copy_from_host(cs.data(), cs.size() * 4);
      d_cs8_dir.copy_from_host(cs.data(), cs.size() * 4);
      d_c13_8.copy_from_host(w13_8.codes.data(), w13_8.codes.size());
      d_r13i_8.copy_from_host(w13_8.rin.data(), w13_8.rin.size() * 2);
      d_r13o_8.copy_from_host(w13_8.rout.data(), w13_8.rout.size() * 2);
      d_c2_8.copy_from_host(w2_8.codes.data(), w2_8.codes.size());
      d_r2i_8.copy_from_host(w2_8.rin.data(), w2_8.rin.size() * 2);
      d_r2o_8.copy_from_host(w2_8.rout.data(), w2_8.rout.size() * 2);

      ops::Exl3MoeUpDesc up8_d{bits_up, M, H, I, top_k8, top_k8, DType::BF16, 4.0f, 25.0f};
      ops::Exl3MoeDownDesc dn8_d{bits_dn, M, H, I, top_k8, top_k8, DType::BF16, true};
      ops::run_exl3_moe_up(up8_d, {d_x.p, static_cast<const std::int32_t*>(d_idx8.p), d_c13_8.p, d_r13i_8.p, d_r13o_8.p, d_act8_ref.p}, stream.handle());
      ops::run_exl3_moe_down(dn8_d, {d_act8_ref.p, static_cast<const std::int32_t*>(d_idx8.p), static_cast<const float*>(d_rw8.p), d_c2_8.p, d_r2i_8.p, d_r2o_8.p, static_cast<const float*>(d_cw.p), static_cast<float*>(d_cs8_ref.p), static_cast<float*>(d_out8_ref.p), nullptr}, stream.handle());
      ops::run_exl3_moe_up_direct(up8_d, d_x.p, up8, d_act8_dir.p, stream.handle());
      ops::run_exl3_moe_down_direct(dn8_d, d_act8_dir.p, static_cast<const float*>(d_rw8.p), dn8, static_cast<const float*>(d_cw.p), static_cast<float*>(d_cs8_dir.p), static_cast<float*>(d_out8_dir.p), nullptr, stream.handle());
      stream.synchronize();

      std::vector<float> o8_ref(H), o8_dir(H);
      d_out8_ref.copy_to_host(o8_ref.data(), o8_ref.size() * 4);
      d_out8_dir.copy_to_host(o8_dir.data(), o8_dir.size() * 4);
      float max_diff8 = 0.0f;
      bool finite8 = true;
      for (int i = 0; i < H; ++i) {
        if (!std::isfinite(o8_ref[i]) || !std::isfinite(o8_dir[i])) {
          finite8 = false;
          break;
        }
        max_diff8 = std::max(max_diff8, std::fabs(o8_ref[i] - o8_dir[i]));
      }
      // d8 kernels accumulate K across K_SPLIT=4 parallel lanes before FP32 reduction,
      // introducing <= ~2e-5 FP32 summation-order difference vs the K_SPLIT=1 reference.
      const bool d8_ok = finite8 && (max_diff8 <= 1e-4f);
      std::printf("%s exl3_moe_direct8_combined_slabs[bits=2/3 top_k=8 2304x1152]: finite=%d max_abs_diff=%.6g\n",
                  d8_ok ? "PASS" : "FAIL", finite8 ? 1 : 0, max_diff8);
      ok &= d8_ok;
    }
  }

  std::printf("\n%s (%s)\n", ok ? "ALL PASSED" : "FAILED", hal::backend_name(caps.backend));
  return ok ? 0 : 1;
}
