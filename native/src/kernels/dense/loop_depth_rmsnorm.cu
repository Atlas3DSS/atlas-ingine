// SPDX-License-Identifier: Apache-2.0
#include "kernels/dense/loop_depth_rmsnorm.h"

#include <cmath>

namespace ingine::kernels::dense {

namespace {

__global__ void loop_depth_rmsnorm_fp16_kernel(
    const half* __restrict__ x,
    const half* __restrict__ gamma_row,
    half* __restrict__ out,
    int H,
    float eps) {
  const int row = blockIdx.x;
  const half* xr = x + static_cast<size_t>(row) * static_cast<size_t>(H);
  half* yr = out + static_cast<size_t>(row) * static_cast<size_t>(H);

  float local_sq = 0.0f;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    const float v = __half2float(xr[i]);
    local_sq = fmaf(v, v, local_sq);
  }

  // Warp reduction + shared cross-warp reduction
  for (int off = 16; off > 0; off >>= 1) {
    local_sq += __shfl_down_sync(0xFFFFFFFFu, local_sq, off);
  }
  __shared__ float s_warp[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) s_warp[warp] = local_sq;
  __syncthreads();

  float total_sq = 0.0f;
  if (warp == 0) {
    const int n_warps = blockDim.x >> 5;
    total_sq = (lane < n_warps) ? s_warp[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) {
      total_sq += __shfl_down_sync(0xFFFFFFFFu, total_sq, off);
    }
    if (lane == 0) s_warp[0] = rsqrtf(total_sq / static_cast<float>(H) + eps);
  }
  __syncthreads();

  const float inv_rms = s_warp[0];
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    const float v = __half2float(xr[i]) * inv_rms * __half2float(gamma_row[i]);
    yr[i] = __float2half(v);
  }
}

__global__ void blend_init_rank4_fp16_kernel(
    const half* __restrict__ h,
    const half* __restrict__ u_slot,  // [H, 4]
    const half* __restrict__ v_slot,  // [4, H]
    half* __restrict__ out,
    int H,
    float scale) {
  const int row = blockIdx.x;
  const half* hr = h + static_cast<size_t>(row) * static_cast<size_t>(H);
  half* yr = out + static_cast<size_t>(row) * static_cast<size_t>(H);

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int j = threadIdx.x; j < H; j += blockDim.x) {
    const float hv = __half2float(hr[j]);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      acc[r] = fmaf(__half2float(v_slot[static_cast<size_t>(r) * H + j]), hv, acc[r]);
    }
  }

  __shared__ float s_warp[4][8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    float val = acc[r];
    for (int off = 16; off > 0; off >>= 1) {
      val += __shfl_down_sync(0xFFFFFFFFu, val, off);
    }
    if (lane == 0) s_warp[r][warp] = val;
  }
  __syncthreads();

  __shared__ float s_proj[4];
  if (warp == 0) {
    const int n_warps = blockDim.x >> 5;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      float val = (lane < n_warps) ? s_warp[r][lane] : 0.0f;
      for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, off);
      }
      if (lane == 0) s_proj[r] = val * scale;
    }
  }
  __syncthreads();

  const float p0 = s_proj[0], p1 = s_proj[1], p2 = s_proj[2], p3 = s_proj[3];
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    const half* ur = u_slot + static_cast<size_t>(i) * 4u;
    float d = fmaf(__half2float(ur[0]), p0, 0.0f);
    d = fmaf(__half2float(ur[1]), p1, d);
    d = fmaf(__half2float(ur[2]), p2, d);
    d = fmaf(__half2float(ur[3]), p3, d);
    yr[i] = __float2half(__half2float(hr[i]) + d);
  }
}

}  // namespace

cudaError_t launch_loop_depth_rmsnorm_fp16(
    const half* d_x,
    const half* d_gamma_slots,
    half* d_out,
    int M,
    int H,
    int depth_slot,
    int max_depths,
    float eps,
    bool separate_slot_enabled,
    cudaStream_t stream) {
  if (d_x == nullptr || d_gamma_slots == nullptr || d_out == nullptr ||
      M <= 0 || H <= 0 || max_depths <= 0 || eps <= 0.0f) {
    return cudaErrorInvalidValue;
  }
  // Toggle-OFF or Pass-1 ALWAYS selects slot 0 -> exact 0.000000 KLD & pass1_invariance_diff == 0.0
  int eff_slot = 0;
  if (separate_slot_enabled && depth_slot > 0) {
    eff_slot = (depth_slot < max_depths) ? depth_slot : (max_depths - 1);
  }
  const half* gamma_row = d_gamma_slots + static_cast<size_t>(eff_slot) * static_cast<size_t>(H);
  loop_depth_rmsnorm_fp16_kernel<<<M, 256, 0, stream>>>(d_x, gamma_row, d_out, H, eps);
  return cudaGetLastError();
}

cudaError_t launch_blend_init_rank4_fp16(
    const half* d_h,
    const half* d_u_slots,
    const half* d_v_slots,
    half* d_out,
    int M,
    int H,
    int slot,
    float scale,
    bool enabled,
    cudaStream_t stream) {
  if (d_h == nullptr || d_out == nullptr || M <= 0 || H <= 0) {
    return cudaErrorInvalidValue;
  }
  if (!enabled || slot < 0 || slot >= 4 || scale == 0.0f) {
    if (d_out == d_h) return cudaSuccess;
    return cudaMemcpyAsync(d_out, d_h, static_cast<size_t>(M) * static_cast<size_t>(H) * sizeof(half),
                           cudaMemcpyDeviceToDevice, stream);
  }
  if (d_u_slots == nullptr || d_v_slots == nullptr) {
    return cudaErrorInvalidValue;
  }
  const half* u_slot = d_u_slots + static_cast<size_t>(slot) * static_cast<size_t>(H) * 4u;
  const half* v_slot = d_v_slots + static_cast<size_t>(slot) * 4u * static_cast<size_t>(H);
  blend_init_rank4_fp16_kernel<<<M, 256, 0, stream>>>(d_h, u_slot, v_slot, d_out, H, scale);
  return cudaGetLastError();
}

}  // namespace ingine::kernels::dense
