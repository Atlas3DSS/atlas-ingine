#include "kernels/draft/gemm.h"

#include "core/device.h"

#if defined(INGINE_BACKEND_HIP) && INGINE_BACKEND_HIP
#ifndef HIPBLAS_V2
#define HIPBLAS_V2
#endif
#include <hipblas/hipblas.h>
#elif defined(INGINE_BACKEND_CUDA) && INGINE_BACKEND_CUDA
#include <cublasLt.h>
#endif

#include <map>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ingine::kernels::draft {
namespace {

#if defined(INGINE_BACKEND_HIP) && INGINE_BACKEND_HIP

void hipblas_check(hipblasStatus_t s, const char* what) {
  if (s != HIPBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string("hipBLAS ") + what + " failed: " + std::to_string(int(s)));
  }
}

inline constexpr hipDataType kHipActType = kActIsFP16 ? HIP_R_16F : HIP_R_16BF;

#else

void lt_check(cublasStatus_t s, const char* what) {
  if (s != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string("cuBLASLt ") + what + " failed: " + std::to_string(int(s)));
  }
}

#endif

}  // namespace

#if defined(INGINE_BACKEND_HIP) && INGINE_BACKEND_HIP

struct Bf16Gemm::Impl {
  hipblasHandle_t blas_handle = nullptr;
};

Bf16Gemm::Bf16Gemm(std::size_t workspace_bytes) : impl_(new Impl) {
  (void)workspace_bytes;
  try {
    hipblas_check(hipblasCreate(&impl_->blas_handle), "create");
    // Enforce deterministic non-atomic GEMM reductions on HIP across repeated drafter commits.
    (void)hipblasSetAtomicsMode(impl_->blas_handle, HIPBLAS_ATOMICS_NOT_ALLOWED);
  } catch (...) {
    if (impl_->blas_handle) hipblasDestroy(impl_->blas_handle);
    delete impl_;
    throw;
  }
}

Bf16Gemm::~Bf16Gemm() {
  if (impl_->blas_handle) hipblasDestroy(impl_->blas_handle);
  delete impl_;
}

void Bf16Gemm::run(const ActT* a, int n, const ActT* w, int N, int K, ActT* c, cudaStream_t stream) {
  if (n <= 0) return;
  const float alpha = 1.f, beta = 0.f;

  hipblas_check(hipblasSetStream(impl_->blas_handle, stream), "setStream");
  hipblas_check(hipblasGemmEx(impl_->blas_handle, HIPBLAS_OP_T, HIPBLAS_OP_N, N, n, K, &alpha, w, kHipActType, K, a,
                              kHipActType, K, &beta, c, kHipActType, N, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT),
                "GemmEx");
}

#else

struct Bf16Gemm::Impl {
  struct Plan {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    cublasLtMatmulAlgo_t algo{};
  };

  cublasLtHandle_t handle = nullptr;
  void* workspace = nullptr;
  std::size_t workspace_bytes = 0;
  std::map<std::tuple<int, int, int>, Plan> plans;

  Plan& plan(int n, int N, int K) {
    const auto key = std::make_tuple(n, N, K);
    if (auto it = plans.find(key); it != plans.end()) return it->second;
    Plan p;
    lt_check(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "matmul desc");
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    lt_check(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)), "transa");
    lt_check(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)), "transb");
    lt_check(cublasLtMatrixLayoutCreate(&p.a, kCublasActType, K, N, K), "layout w");
    lt_check(cublasLtMatrixLayoutCreate(&p.b, kCublasActType, K, n, K), "layout a");
    lt_check(cublasLtMatrixLayoutCreate(&p.c, kCublasActType, N, n, N), "layout c");
    cublasLtMatmulPreference_t pref = nullptr;
    lt_check(cublasLtMatmulPreferenceCreate(&pref), "preference");
    lt_check(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes,
                                                  sizeof(workspace_bytes)),
             "workspace preference");
    cublasLtMatmulHeuristicResult_t result{};
    int found = 0;
    const cublasStatus_t s = cublasLtMatmulAlgoGetHeuristic(handle, p.op, p.a, p.b, p.c, p.c, pref, 1, &result, &found);
    cublasLtMatmulPreferenceDestroy(pref);
    if (s != CUBLAS_STATUS_SUCCESS || found == 0) {
      cublasLtMatrixLayoutDestroy(p.a);
      cublasLtMatrixLayoutDestroy(p.b);
      cublasLtMatrixLayoutDestroy(p.c);
      cublasLtMatmulDescDestroy(p.op);
      throw std::runtime_error("cuBLASLt: no activation-type algorithm for [" + std::to_string(n) + ", " +
                               std::to_string(K) + "] x [" + std::to_string(K) + ", " + std::to_string(N) + "]");
    }
    p.algo = result.algo;
    return plans.emplace(key, p).first->second;
  }
};

Bf16Gemm::Bf16Gemm(std::size_t workspace_bytes) : impl_(new Impl) {
  impl_->workspace_bytes = workspace_bytes;
  try {
    lt_check(cublasLtCreate(&impl_->handle), "create");
    CUDA_CHECK(cudaMalloc(&impl_->workspace, impl_->workspace_bytes));
  } catch (...) {
    if (impl_->handle != nullptr) cublasLtDestroy(impl_->handle);
    delete impl_;
    throw;
  }
}

Bf16Gemm::~Bf16Gemm() {
  for (auto& [key, p] : impl_->plans) {
    cublasLtMatrixLayoutDestroy(p.a);
    cublasLtMatrixLayoutDestroy(p.b);
    cublasLtMatrixLayoutDestroy(p.c);
    cublasLtMatmulDescDestroy(p.op);
  }
  if (impl_->workspace != nullptr) cudaFree(impl_->workspace);
  if (impl_->handle != nullptr) cublasLtDestroy(impl_->handle);
  delete impl_;
}

// Row-major c [n, N] = a [n, K] w[N, K]^T is column-major c^T [N, n] = op(w) a^T with w seen as a
// column-major [K, N] matrix (transposed) and a as column-major [K, n].
void Bf16Gemm::run(const ActT* a, int n, const ActT* w, int N, int K, ActT* c, cudaStream_t stream) {
  if (n <= 0) return;
  Impl::Plan& p = impl_->plan(n, N, K);
  const float alpha = 1.f, beta = 0.f;
  lt_check(cublasLtMatmul(impl_->handle, p.op, &alpha, w, p.a, a, p.b, &beta, c, p.c, c, p.c, &p.algo,
                          impl_->workspace, impl_->workspace_bytes, stream),
           "matmul");
}

#endif

}  // namespace ingine::kernels::draft
