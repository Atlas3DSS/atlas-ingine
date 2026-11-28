#include "core/kleidiai_gemm.h"

#include "core/act.h"
#include "core/arm64_caps.h"

#include <cstring>
#include <limits>
#include <vector>

#if defined(INGINE_HAVE_KLEIDIAI) && INGINE_HAVE_KLEIDIAI && defined(__aarch64__)
#include "kai/ukernels/matmul/kai_matmul_pack_lhs.h"
#include "kai/ukernels/matmul/kai_matmul_pack_rhs.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_bf16p_bf16p/kai_matmul_clamp_f32_bf16p1x4_bf16p12x4b_1x36_neon_dot.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_bf16p_bf16p/kai_matmul_clamp_f32_bf16p8x4_bf16p12x4b_8x12_neon_mmla.h"
#endif

namespace ingine::ops {

bool kleidiai_bf16_gemm_available() noexcept {
#if defined(INGINE_HAVE_KLEIDIAI) && INGINE_HAVE_KLEIDIAI && defined(__aarch64__)
  return hal::query_arm64_caps().bf16;
#else
  return false;
#endif
}

bool run_kleidiai_bf16_gemm(const DenseGemmDesc& desc, const void* a_host, const void* b_host, void* c_host) {
#if defined(INGINE_HAVE_KLEIDIAI) && INGINE_HAVE_KLEIDIAI && defined(__aarch64__)
  if (!kleidiai_bf16_gemm_available() || desc.input_dtype != DType::BF16 ||
      (desc.output_dtype != DType::BF16 && desc.output_dtype != DType::FP32)) {
    return false;
  }

  const std::size_t M = static_cast<std::size_t>(desc.M);
  const std::size_t N = static_cast<std::size_t>(desc.N);
  const std::size_t K = static_cast<std::size_t>(desc.K);
  const std::size_t lda = static_cast<std::size_t>(desc.lda);
  const std::size_t ldb = static_cast<std::size_t>(desc.ldb);
  const std::size_t ldc = static_cast<std::size_t>(desc.ldc);

  // Pack NxK BF16 RHS into bf16p12x4b (12x4 blocked layout with zero FP32 bias).
  const auto pack_rhs = kai_matmul_pack_rhs_nxk_x16p12x4bx32_x16_x32_neon();
  kai_matmul_pack_rhs_uker_config rhs_cfg{};
  const kai_matmul_pack_rhs_uker_rhs_packed_dim_args rhs_shape{N, K};
  const auto rhs_packed_stride = pack_rhs.get_rhs_packed_stride(&rhs_cfg, &rhs_shape);
  const std::size_t rhs_packed_bytes = pack_rhs.get_rhs_packed_size(&rhs_cfg, &rhs_shape, &rhs_packed_stride);
  std::vector<std::uint8_t> rhs_packed(rhs_packed_bytes, 0);

  kai_matmul_pack_rhs_uker_args rhs_args{};
  rhs_args.flags = 0;
  rhs_args.shape = {N, K};
  rhs_args.operand.rhs.ptr = b_host;
  rhs_args.operand.rhs.stride.n = ldb * sizeof(std::uint16_t);
  rhs_args.operand.rhs.stride.k = sizeof(std::uint16_t);
  rhs_args.operand.rhs_packed.ptr = rhs_packed.data();
  rhs_args.operand.rhs_packed.stride = rhs_packed_stride;
  rhs_args.operand.bias_n.ptr = nullptr;
  pack_rhs.run(&rhs_cfg, &rhs_args);

  std::vector<float> out_f32(M * N, 0.0f);
  const float neg_inf = -std::numeric_limits<float>::infinity();
  const float pos_inf = std::numeric_limits<float>::infinity();

  if (M == 1) {
    const std::size_t k_padded = (K + 3u) & ~std::size_t(3u);
    std::vector<std::uint16_t> lhs_packed(k_padded, 0);
    std::memcpy(lhs_packed.data(), a_host, K * sizeof(std::uint16_t));
    kai_run_matmul_clamp_f32_bf16p1x4_bf16p12x4b_1x36_neon_dot(
        M, N, K, lhs_packed.data(), rhs_packed.data(), out_f32.data(),
        N * sizeof(float), sizeof(float), neg_inf, pos_inf);
  } else {
    (void)lda;
    const auto pack_lhs = kai_matmul_pack_lhs_mxk_x16p8x4_x16_neon();
    kai_matmul_pack_lhs_uker_config lhs_cfg{};
    const kai_matmul_pack_lhs_uker_lhs_packed_dim_args lhs_shape{M, K};
    const auto lhs_packed_stride = pack_lhs.get_lhs_packed_stride(&lhs_cfg, &lhs_shape);
    const std::size_t lhs_packed_bytes = pack_lhs.get_lhs_packed_size(&lhs_cfg, &lhs_shape, &lhs_packed_stride);
    std::vector<std::uint8_t> lhs_packed(lhs_packed_bytes, 0);

    kai_matmul_pack_lhs_uker_args lhs_args{};
    lhs_args.flags = 0;
    lhs_args.shape = {M, K};
    lhs_args.operand.lhs.ptr = a_host;
    lhs_args.operand.lhs.stride.m = lda * sizeof(std::uint16_t);
    lhs_args.operand.lhs_packed.ptr = lhs_packed.data();
    lhs_args.operand.lhs_packed.stride = lhs_packed_stride;
    pack_lhs.run(&lhs_cfg, &lhs_args);

    kai_run_matmul_clamp_f32_bf16p8x4_bf16p12x4b_8x12_neon_mmla(
        M, N, K, lhs_packed.data(), rhs_packed.data(), out_f32.data(),
        N * sizeof(float), sizeof(float), neg_inf, pos_inf);
  }

  if (desc.output_dtype == DType::FP32) {
    auto* dst = static_cast<float*>(c_host);
    for (std::size_t m = 0; m < M; ++m) {
      std::memcpy(dst + m * ldc, out_f32.data() + m * N, N * sizeof(float));
    }
  } else {
    auto* dst = static_cast<std::uint16_t*>(c_host);
    for (std::size_t m = 0; m < M; ++m) {
      for (std::size_t n = 0; n < N; ++n) {
        dst[m * ldc + n] = act::host_float_to_bf16_bits(out_f32[m * N + n]);
      }
    }
  }
  return true;
#else
  (void)desc;
  (void)a_host;
  (void)b_host;
  (void)c_host;
  return false;
#endif
}

}  // namespace ingine::ops
