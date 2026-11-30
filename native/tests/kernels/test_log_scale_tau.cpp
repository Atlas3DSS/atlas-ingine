// CPU test of the FP64 log-scaling form the kernels select with tau_fp64 (kernels/common/log_scale_tau.h).
// Past 2^24 the default FP32 argument float(p + 1) can no longer hold every position: adjacent positions
// collapse onto one value. The FP64 form must keep every position exact and distinct there, and return the
// correctly rounded tau.
#include "kernels/common/log_scale_tau.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

namespace {

int g_checks = 0;

#define CHECK(cond)                                                                         \
  do {                                                                                      \
    ++g_checks;                                                                             \
    if (!(cond)) {                                                                          \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond);         \
      std::exit(1);                                                                         \
    }                                                                                       \
  } while (0)

// The kernels' default FP32 argument, kept out of constant folding.
float fp32_arg(std::int64_t pos) {
  const volatile float p1 = float(pos + 1);
  return std::fmax(p1 * (1.f / 8192.f), 1.f);
}

}  // namespace

int main() {
  using ingine::kernels::log_scale_arg_fp64;
  using ingine::kernels::log_scale_tau_fp64;
  const std::int64_t p24 = std::int64_t(1) << 24;  // 16,777,216

  // Below the knee tau is exactly 1 in both forms.
  for (std::int64_t p : {std::int64_t(0), std::int64_t(1), std::int64_t(4095), std::int64_t(8190), std::int64_t(8191)}) {
    CHECK(log_scale_arg_fp64(p) == 1.0);
    CHECK(log_scale_tau_fp64(p) == 1.0f);
  }
  CHECK(log_scale_arg_fp64(8192) > 1.0);

  // FP32 collapses adjacent positions around and past 2^24; FP64 keeps each one exact and strictly increasing.
  int fp32_collisions = 0;
  for (std::int64_t p = p24 - 8; p < p24 + 4096; ++p) {
    const double a0 = log_scale_arg_fp64(p), a1 = log_scale_arg_fp64(p + 1);
    CHECK(a0 * 8192.0 == double(p + 1));  // (p + 1) / 8192 is exact in FP64: no information lost
    CHECK(a1 > a0);
    if (fp32_arg(p) == fp32_arg(p + 1)) ++fp32_collisions;
  }
  CHECK(fp32_collisions >= 2048);  // every other adjacent pair collides in [2^24, 2^25)
  CHECK(fp32_arg(p24 - 1) == fp32_arg(p24));        // float(2^24) == float(2^24 + 1)
  CHECK(log_scale_arg_fp64(p24 - 1) != log_scale_arg_fp64(p24));

  // Same at the scales of the long-context runs (20M and 28M) and near the int32 position limit.
  for (std::int64_t base : {std::int64_t(20000000), std::int64_t(28000000), std::int64_t(1) << 30}) {
    int collisions = 0;
    for (std::int64_t p = base - 64; p < base + 64; ++p) {
      CHECK(log_scale_arg_fp64(p) * 8192.0 == double(p + 1));
      CHECK(log_scale_arg_fp64(p + 1) > log_scale_arg_fp64(p));
      if (fp32_arg(p) == fp32_arg(p + 1)) ++collisions;
    }
    CHECK(collisions > 0);
  }

  // tau is the correctly rounded FP64 value of 1 + 0.1 * log((p + 1) / 8192): within half an FP32 ulp of a
  // long double reference, non-decreasing, and strictly larger across a span FP32 can resolve.
  float prev = 0.0f;
  for (std::int64_t p : {std::int64_t(8192), std::int64_t(65536), std::int64_t(1000000), p24 - 1, p24, p24 + 1,
                         std::int64_t(20000000), std::int64_t(28000000), (std::int64_t(1) << 30)}) {
    const long double ref = 1.0L + 0.1L * std::log(static_cast<long double>(p + 1) / 8192.0L);
    const float tau = log_scale_tau_fp64(p);
    const float ulp = std::nextafter(tau, 2.0f * tau) - tau;
    CHECK(std::fabs(static_cast<long double>(tau) - ref) <= 0.5L * ulp + 1e-12L);
    CHECK(tau >= prev);
    prev = tau;
  }
  CHECK(log_scale_tau_fp64(p24 + 4096) > log_scale_tau_fp64(p24));
  CHECK(log_scale_tau_fp64(28000000) > log_scale_tau_fp64(20000000));

  std::printf("PASS kernels_log_scale_tau (%d checks; %d FP32 adjacent-position collisions in [2^24-8, 2^24+4096))\n",
              g_checks, fp32_collisions);
  return 0;
}
