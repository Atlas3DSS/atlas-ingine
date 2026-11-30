// Inkling full-attention log scaling tau(p) = 1 + 0.1 * log(max((p + 1) / 8192, 1)), FP64 form.
//
// The kernels' default form evaluates the argument as float(p + 1) / 8192 in FP32. FP32 holds every integer only
// up to 2^24 = 16,777,216, so beyond that adjacent positions feed the same argument (and odd p + 1 is rounded
// to a neighbour). This form keeps the position exact in FP64 (every integer up to 2^53) and rounds once at the
// end. It is selected per call (AttnPrepParams::tau_fp64, attn::DecodeArgs::tau_fp64) and is off by default:
// the two forms can differ in the last bit of tau at any position past 8191, which would change existing outputs.
#pragma once

#include <cmath>

#ifdef __CUDACC__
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
