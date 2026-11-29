// Lightweight persona/mech-interp helpers in the dense kernel area:
//   - residual_steer: probe-only additive steering on FP32 residual write buffers [M, H] (d_2027 guarded)
//   - tap_ffn_inp:    read-only capture of the primary MoE operand xm [M, H] for parity checks
#include "kernels/dense/dense.cuh"
#include "kernels/dense/dense.h"

#include "core/device.h"

namespace ingine::kernels::dense {
namespace {

__global__ void residual_steer_kernel(float* __restrict__ y, int M,
                                      const persona::ResidualSteerSite* __restrict__ site) {
  if (!site) return;
  const float scale = site->scale;
  const float* vec = site->vec;
  if (scale == 0.0f || !vec) return;
  const int m = blockIdx.x;
  if (m >= M) return;
  float* row = y + std::size_t(m) * H;
  for (int c = threadIdx.x; c < H; c += blockDim.x) {
    if (c == persona::kForbiddenCoord) continue;  // standing invariant: d_2027 is never perturbed
    const float v = vec[c];
    if (v != 0.0f) {
      row[c] = __fadd_rn(row[c], __fmul_rn(scale, v));
    }
  }
}

__global__ void tap_ffn_inp_kernel(const ActT* __restrict__ xm, int M,
                                   const persona::FfnInpTapVisit* __restrict__ tap,
                                   const std::int64_t* __restrict__ pos_dev, int pos0) {
  if (!tap || !tap->enabled || (!tap->out && !tap->last_out)) return;
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tok_pos = pos_dev ? int(pos_dev[0]) + m : pos0 + m;
  const ActT* src = xm + std::size_t(m) * H;
  if (tap->out && tok_pos >= 0 && tok_pos < tap->max_pos) {
    float* dst = tap->out + std::size_t(tok_pos) * H;
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
      dst[c] = act::to_float(src[c]);
    }
  }
  if (tap->last_out && m == M - 1) {
    float* dst = tap->last_out;
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
      dst[c] = act::to_float(src[c]);
    }
  }
}

__device__ __forceinline__ float warp_sum_f32(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float block_sum_256_f32(float v, float* warp_sums) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  v = warp_sum_f32(v);
  if (lane == 0) warp_sums[warp] = v;
  __syncthreads();
  float out = 0.0f;
  if (warp == 0) {
    out = (lane < 8) ? warp_sums[lane] : 0.0f;
    for (int offset = 4; offset > 0; offset >>= 1) {
      out += __shfl_down_sync(0xffffffffu, out, offset);
    }
    if (lane == 0) warp_sums[0] = out;
  }
  __syncthreads();
  return warp_sums[0];
}

__global__ void anti_cart_project_kernel(float* __restrict__ y, int M,
                                         const persona::AntiCartSite* __restrict__ site) {
  if (!site) return;
  const float beta = site->beta;
  const float* u_bad = site->u_bad;
  int rank = site->rank;
  if (beta == 0.0f || rank <= 0 || !u_bad) return;  // exact 0.0 bit-identical no-op skip
  if (rank > persona::kAntiCartMaxRank) rank = persona::kAntiCartMaxRank;
  const int m = blockIdx.x;
  if (m >= M) return;

  float* row = y + std::size_t(m) * H;
  const float* mu = site->mu_good;

  __shared__ float warp_sums[8];
  __shared__ float coeffs[persona::kAntiCartMaxRank];

  if (site->stats_centered_sq) {
    float c_acc = 0.0f;
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
      if (c == persona::kForbiddenCoord) continue;
      const float hc = mu ? __fadd_rn(row[c], -mu[c]) : row[c];
      c_acc = __fmaf_rn(hc, hc, c_acc);
    }
    const float c_tot = block_sum_256_f32(c_acc, warp_sums);
    if (threadIdx.x == 0) atomicAdd(site->stats_centered_sq, c_tot);
  }

  for (int r = 0; r < rank; ++r) {
    const float* u_row = u_bad + std::size_t(r) * H;
    float acc = 0.0f;
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
      if (c == persona::kForbiddenCoord) continue;  // standing invariant: d_2027 excluded from projection
      const float hc = mu ? __fadd_rn(row[c], -mu[c]) : row[c];
      acc = __fmaf_rn(hc, u_row[c], acc);
    }
    const float dot = block_sum_256_f32(acc, warp_sums);
    if (threadIdx.x == 0) coeffs[r] = dot;
    __syncthreads();
  }

  float rem_acc = 0.0f;
  for (int c = threadIdx.x; c < H; c += blockDim.x) {
    if (c == persona::kForbiddenCoord) continue;  // standing invariant: d_2027 is never perturbed
    float proj = 0.0f;
    for (int r = 0; r < rank; ++r) {
      proj = __fmaf_rn(coeffs[r], u_bad[std::size_t(r) * H + c], proj);
    }
    if (proj != 0.0f) {
      const float delta = __fmul_rn(beta, proj);
      row[c] = __fadd_rn(row[c], -delta);
      rem_acc = __fmaf_rn(delta, delta, rem_acc);
    }
  }

  if (site->stats_removed_sq) {
    const float rem_tot = block_sum_256_f32(rem_acc, warp_sums);
    if (threadIdx.x == 0) atomicAdd(site->stats_removed_sq, rem_tot);
  }
  if (site->stats_tokens && threadIdx.x == 0) {
    atomicAdd(site->stats_tokens, 1u);
  }
}

__global__ void tap_mlp_write_kernel(const float* __restrict__ y, int M,
                                     const persona::MlpWriteTapVisit* __restrict__ tap, int pos0) {
  if (!tap || !tap->enabled || !tap->out) return;
  const int m = tap->target_pos - pos0;
  if (m < 0 || m >= M) return;
  const float* src = y + std::size_t(m) * H;
  for (int c = threadIdx.x; c < H; c += blockDim.x) {
    tap->out[c] = src[c];
  }
  if (threadIdx.x == 0 && tap->captured_pos) {
    tap->captured_pos[0] = tap->target_pos;
  }
}

}  // namespace

void residual_steer(float* y, int M, const persona::ResidualSteerSite* site, cudaStream_t stream) {
  if (!site || M <= 0) return;
  residual_steer_kernel<<<M, 256, 0, stream>>>(y, M, site);
  CUDA_CHECK(cudaGetLastError());
}

void tap_ffn_inp(const ActT* xm, int M, const persona::FfnInpTapVisit* tap, const std::int64_t* pos_dev, int pos0,
                 cudaStream_t stream) {
  if (!tap || M <= 0) return;
  tap_ffn_inp_kernel<<<M, 256, 0, stream>>>(xm, M, tap, pos_dev, pos0);
  CUDA_CHECK(cudaGetLastError());
}

void anti_cart_project(float* y, int M, const persona::AntiCartSite* site, cudaStream_t stream) {
  if (!site || M <= 0) return;
  anti_cart_project_kernel<<<M, 256, 0, stream>>>(y, M, site);
  CUDA_CHECK(cudaGetLastError());
}

void tap_mlp_write(const float* y, int M, const persona::MlpWriteTapVisit* tap, int pos0, cudaStream_t stream) {
  if (!tap || M <= 0) return;
  tap_mlp_write_kernel<<<1, 256, 0, stream>>>(y, M, tap, pos0);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace ingine::kernels::dense
