// ARM64 KleidiAI BF16 GEMM/GEMV acceleration helper (runtime-guarded by FEAT_BF16 HWCAP).
#pragma once

#include "core/ops.h"

namespace ingine::ops {

bool kleidiai_bf16_gemm_available() noexcept;

// Runs C[M, N] = A[M, K] * B[N, K]^T via Arm KleidiAI BF16 NEON MMLA/DOT kernels on host pointers.
// Returns false if KleidiAI BF16 is unavailable on this CPU/build or if desc is unsupported.
bool run_kleidiai_bf16_gemm(const DenseGemmDesc& desc, const void* a_host, const void* b_host, void* c_host);

}  // namespace ingine::ops
