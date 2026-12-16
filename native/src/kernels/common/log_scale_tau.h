// Inkling full-attention log scaling tau(p) = 1 + 0.1 * log(max((p + 1) / 8192, 1)), FP64 form.
//
// The kernels' default form evaluates the argument as float(p + 1) / 8192 in FP32. FP32 holds every integer only
// up to 2^24 = 16,777,216, so beyond that adjacent positions feed the same argument (and odd p + 1 is rounded
// to a neighbour). This form keeps the position exact in FP64 (every integer up to 2^53) and rounds once at the
// end, giving the correctly rounded tau.
//
// The difference is small. Up to position 8191 both forms give exactly 1. Past it they differ by at most 1 ulp
// of tau at every position through 28M (sm_70 device code: the default form is within 1.1 ulp of the exact
// value, this form within 0.5), and at 2^24 tau moves by about 0.05 ulp per position, so most adjacent positions
// share one float tau in either form. The default form is therefore accurate enough past 2^24; this form
// exists to reproduce, bit for bit, outputs that were computed with it.
//
// It is selected per call (AttnPrepParams::tau_fp64, attn::DecodeArgs::tau_fp64) and is off by default, because
// a last-bit change of tau at any position past 8191 can change existing outputs.
#pragma once

#include <cmath>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define INGINE_TAU_HD __host__ __device__
#else
#define INGINE_TAU_HD
#endif

namespace ingine::kernels {

// Exact FP64 argument of the log: (p + 1) / 8192, clamped below at 1.
INGINE_TAU_HD inline double log_scale_arg_fp64(long long pos) {
  const double scaled = double(pos + 1LL) * (1.0 / 8192.0);
  return scaled > 1.0 ? scaled : 1.0;
}

INGINE_TAU_HD inline float log_scale_tau_fp64(long long pos) {
  return static_cast<float>(1.0 + 0.1 * log(log_scale_arg_fp64(pos)));
}

}  // namespace ingine::kernels

#undef INGINE_TAU_HD
