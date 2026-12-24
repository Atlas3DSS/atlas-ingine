// SPDX-License-Identifier: Apache-2.0 OR MIT
//
// slab_nomad.cu — INT-004 Hardened 960 B SMEM 12D Axis-Aligned Slab/Hyperplane
// Sinai-Luby Nomad CUDA Warp Kernel (Toggle-OFF = 0.0, NG-POP-08 Fail-Closed,
// Multi-Pass Overlapping-Slab Projection, Bit-Matched to atlas_slab_nomad_run_cpu).
#include "ingine/atlas_slab_nomad.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace {

__device__ __forceinline__ uint32_t dev_xorshift32(uint32_t& s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

__device__ __forceinline__ float dev_rand_u01(uint32_t& s) {
  return static_cast<float>(dev_xorshift32(s) & 0x00FFFFFFu) / 16777216.0f;
}

__device__ __forceinline__ float dev_eval_12d_obj(const float x[ATLAS_SLAB_D_DIM],
                                                  const AtlasSlabCut* cuts,
                                                  int32_t n_cuts) {
  float d_opt = 0.0f;
  for (int d = 0; d < ATLAS_SLAB_D_DIM; ++d) {
    float diff = x[d] - 0.78f;
    d_opt += diff * diff;
  }
  float val = sqrtf(d_opt / static_cast<float>(ATLAS_SLAB_D_DIM));
  for (int32_t c = 0; c < n_cuts; ++c) {
    int32_t ax = cuts[c].axis;
    if (ax >= 0 && ax < ATLAS_SLAB_D_DIM) {
      if (fabsf(x[ax] - cuts[c].center) < cuts[c].half_w) {
        val += 0.35f;
      }
    }
  }
  return val;
}

// Shared memory: 16 AtlasSlabCuts * 60B = 960 B (< 2 KB SMEM invariant verified at compile time).
__global__ void atlas_slab_nomad_warp_kernel(const AtlasSlabCut* __restrict__ g_cuts,
                                             int32_t n_cuts,
                                             int32_t mode,
                                             int32_t n_steps,
                                             uint32_t seed,
                                             float* __restrict__ out_best_val,
                                             int32_t* __restrict__ out_bounces,
                                             int32_t* __restrict__ out_wall_leaks,
                                             int32_t* __restrict__ out_trap_hits) {
  __shared__ AtlasSlabCut s_cuts[ATLAS_SLAB_MAX_CUTS];
  static_assert(sizeof(s_cuts) == 960u, "Slab Nomad SMEM must remain strictly 960 B (< 2 KB)");

  const int tid = threadIdx.x;
  const int32_t eff_cuts = (n_cuts < 0) ? 0 : ((n_cuts > ATLAS_SLAB_MAX_CUTS) ? ATLAS_SLAB_MAX_CUTS : n_cuts);
  if (tid < eff_cuts && g_cuts != nullptr) {
    s_cuts[tid] = g_cuts[tid];
  }
  __syncthreads();

  uint32_t rng = seed ^ (static_cast<uint32_t>(blockIdx.x * 64 + tid + 1) * 2654435761u);
  float x[ATLAS_SLAB_D_DIM];
  float v[ATLAS_SLAB_D_DIM];
  float vnorm = 0.0f;
  for (int d = 0; d < ATLAS_SLAB_D_DIM; ++d) {
    x[d] = dev_rand_u01(rng) * 2.0f - 1.0f;
    v[d] = dev_rand_u01(rng) * 2.0f - 1.0f;
    vnorm += v[d] * v[d];
  }
  vnorm = sqrtf(vnorm + 1e-8f);
  for (int d = 0; d < ATLAS_SLAB_D_DIM; ++d) v[d] /= vnorm;

  float best_v = 1e9f;
  int32_t bounces = 0;
  int32_t leaks = 0;
  int32_t trap_hits = 0;
  const float step_sz = 0.14f;

  for (int32_t st = 0; st < n_steps; ++st) {
    if (mode == ATLAS_SLAB_MODE_UNIFORM_RANDOM) {
      for (int d = 0; d < ATLAS_SLAB_D_DIM; ++d) x[d] = dev_rand_u01(rng) * 2.0f - 1.0f;
    } else {
      if (st > 0 && (st % 24) == 0) {
        float vn = 0.0f;
        for (int d = 0; d < ATLAS_SLAB_D_DIM; ++d) {
          v[d] = dev_rand_u01(rng) * 2.0f - 1.0f;
          vn += v[d] * v[d];
        }
        vn = sqrtf(vn + 1e-8f);
        for (int d = 0; d < ATLAS_SLAB_D_DIM; ++d) v[d] /= vn;
      }
      for (int d = 0; d < ATLAS_SLAB_D_DIM; ++d) {
        float nx = x[d] + step_sz * v[d];
        if (nx > 1.0f) {
          nx = 2.0f - nx;
          v[d] = -v[d];
        }
        if (nx < -1.0f) {
          nx = -2.0f - nx;
          v[d] = -v[d];
        }
        if (nx > 1.0f || nx < -1.0f) leaks++;
        x[d] = nx;
      }
      if (mode == ATLAS_SLAB_MODE_LEGACY_SPHERE_BANNED) {
        for (int32_t c = 0; c < eff_cuts; ++c) {
          float dist2 = 0.0f;
          for (int d = 0; d < ATLAS_SLAB_D_DIM; ++d) {
            float df = x[d] - s_cuts[c].pt[d];
            dist2 += df * df;
          }
          float r = s_cuts[c].half_w;
          if (dist2 < r * r && dist2 > 1e-12f) {
            float inv_d = 1.0f / sqrtf(dist2);
            float dot = 0.0f;
            for (int d = 0; d < ATLAS_SLAB_D_DIM; ++d) dot += v[d] * ((x[d] - s_cuts[c].pt[d]) * inv_d);
            for (int d = 0; d < ATLAS_SLAB_D_DIM; ++d) {
              float n_d = (x[d] - s_cuts[c].pt[d]) * inv_d;
              if (dot < 0.0f) v[d] -= 2.0f * dot * n_d;
              x[d] = s_cuts[c].pt[d] + n_d * (r + 1e-3f);
            }
            bounces++;
          }
        }
      } else if (mode == ATLAS_SLAB_MODE_AXIS_SLAB) {
        // Hardened multi-pass overlapping-slab reflection matching CPU reference bit-for-bit.
        for (int pass = 0; pass < ATLAS_SLAB_OVERLAP_PASSES; ++pass) {
          int moved = 0;
          for (int32_t c = 0; c < eff_cuts; ++c) {
            int32_t ax = s_cuts[c].axis;
            if (ax >= 0 && ax < ATLAS_SLAB_D_DIM) {
              float delta = x[ax] - s_cuts[c].center;
              float hw = s_cuts[c].half_w;
              if (fabsf(delta) < hw) {
                float sign = (delta >= 0.0f) ? 1.0f : -1.0f;
                float cand = s_cuts[c].center + sign * (hw + 1e-3f);
                if (cand > 1.0f || cand < -1.0f) {
                  float alt = s_cuts[c].center - sign * (hw + 1e-3f);
                  if (alt >= -1.0f && alt <= 1.0f) {
                    cand = alt;
                    sign = -sign;
                  } else {
                    cand = (cand > 1.0f) ? 1.0f : -1.0f;
                  }
                }
                x[ax] = cand;
                if (v[ax] * sign < 0.0f) v[ax] = -v[ax];
                bounces++;
                moved = 1;
              }
            }
          }
          if (!moved) break;
        }
      }
    }
    int in_trap = 0;
    for (int32_t c = 0; c < eff_cuts; ++c) {
      int32_t ax = s_cuts[c].axis;
      if (ax >= 0 && ax < ATLAS_SLAB_D_DIM && fabsf(x[ax] - s_cuts[c].center) < s_cuts[c].half_w) {
        in_trap = 1;
        break;
      }
    }
    trap_hits += in_trap;
    float val = dev_eval_12d_obj(x, s_cuts, eff_cuts);
    if (val < best_v) best_v = val;
  }

  const int gid = blockIdx.x * blockDim.x + tid;
  out_best_val[gid] = best_v;
  out_bounces[gid] = bounces;
  out_wall_leaks[gid] = leaks;
  out_trap_hits[gid] = trap_hits;
}

}  // namespace

extern "C" int atlas_slab_nomad_run_cuda(const AtlasSlabCut* h_cuts,
                                         int32_t n_cuts,
                                         const AtlasSlabNomadConfig* cfg,
                                         AtlasSlabNomadOut* out) {
  if (cfg == nullptr || out == nullptr) return -1;
  for (int i = 0; i < ATLAS_SLAB_WARP_THREADS; ++i) {
    out->best_val[i] = 0.0f;
    out->bounces[i] = 0;
    out->wall_leaks[i] = 0;
    out->trap_hits[i] = 0;
  }
  out->us_per_warp = 0.0;
  out->bypassed_off = 0;

  // STRICT Toggle-OFF = 0.0 bypass: zero CUDA allocations or launches.
  if (cfg->toggle_enable == 0u) {
    out->bypassed_off = 1;
    return 0;
  }
  if (n_cuts < 0 || n_cuts > ATLAS_SLAB_MAX_CUTS) return -2;
  if (n_cuts > 0 && h_cuts == nullptr) return -3;
  if (cfg->n_steps <= 0 || cfg->n_steps > 100000) return -4;
  if (cfg->mode == ATLAS_SLAB_MODE_LEGACY_SPHERE_BANNED && cfg->allow_ng_pop_08_ablation_test == 0u) {
    return -8;
  }
  if (cfg->mode < 0 || cfg->mode > 2) return -5;

  AtlasSlabCut* d_cuts = nullptr;
  float* d_best = nullptr;
  int32_t* d_bnc = nullptr;
  int32_t* d_lk = nullptr;
  int32_t* d_tr = nullptr;

  auto cleanup = [&]() {
    if (d_cuts) cudaFree(d_cuts);
    if (d_best) cudaFree(d_best);
    if (d_bnc) cudaFree(d_bnc);
    if (d_lk) cudaFree(d_lk);
    if (d_tr) cudaFree(d_tr);
  };

  if (n_cuts > 0) {
    if (cudaMalloc(&d_cuts, sizeof(AtlasSlabCut) * static_cast<size_t>(n_cuts)) != cudaSuccess) {
      cleanup();
      return -10;
    }
    if (cudaMemcpy(d_cuts, h_cuts, sizeof(AtlasSlabCut) * static_cast<size_t>(n_cuts), cudaMemcpyHostToDevice) !=
        cudaSuccess) {
      cleanup();
      return -11;
    }
  }
  if (cudaMalloc(&d_best, sizeof(float) * ATLAS_SLAB_WARP_THREADS) != cudaSuccess ||
      cudaMalloc(&d_bnc, sizeof(int32_t) * ATLAS_SLAB_WARP_THREADS) != cudaSuccess ||
      cudaMalloc(&d_lk, sizeof(int32_t) * ATLAS_SLAB_WARP_THREADS) != cudaSuccess ||
      cudaMalloc(&d_tr, sizeof(int32_t) * ATLAS_SLAB_WARP_THREADS) != cudaSuccess) {
    cleanup();
    return -12;
  }

  // Warmup + timed 20-iter measurement
  atlas_slab_nomad_warp_kernel<<<1, ATLAS_SLAB_WARP_THREADS>>>(
      d_cuts, n_cuts, cfg->mode, cfg->n_steps, cfg->seed, d_best, d_bnc, d_lk, d_tr);
  cudaDeviceSynchronize();

  cudaEvent_t ev0 = nullptr;
  cudaEvent_t ev1 = nullptr;
  cudaEventCreate(&ev0);
  cudaEventCreate(&ev1);
  cudaEventRecord(ev0);
  for (int r = 0; r < 20; ++r) {
    atlas_slab_nomad_warp_kernel<<<1, ATLAS_SLAB_WARP_THREADS>>>(
        d_cuts, n_cuts, cfg->mode, cfg->n_steps, cfg->seed + static_cast<uint32_t>(r), d_best, d_bnc, d_lk, d_tr);
  }
  cudaEventRecord(ev1);
  cudaEventSynchronize(ev1);
  float ms = 0.0f;
  cudaEventElapsedTime(&ms, ev0, ev1);
  out->us_per_warp = static_cast<double>(ms) * 1000.0 / 20.0;
  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);

  // Final deterministic capture with exact cfg->seed
  atlas_slab_nomad_warp_kernel<<<1, ATLAS_SLAB_WARP_THREADS>>>(
      d_cuts, n_cuts, cfg->mode, cfg->n_steps, cfg->seed, d_best, d_bnc, d_lk, d_tr);
  cudaDeviceSynchronize();

  const cudaError_t cerr = cudaGetLastError();
  if (cerr == cudaSuccess) {
    cudaMemcpy(out->best_val, d_best, sizeof(float) * ATLAS_SLAB_WARP_THREADS, cudaMemcpyDeviceToHost);
    cudaMemcpy(out->bounces, d_bnc, sizeof(int32_t) * ATLAS_SLAB_WARP_THREADS, cudaMemcpyDeviceToHost);
    cudaMemcpy(out->wall_leaks, d_lk, sizeof(int32_t) * ATLAS_SLAB_WARP_THREADS, cudaMemcpyDeviceToHost);
    cudaMemcpy(out->trap_hits, d_tr, sizeof(int32_t) * ATLAS_SLAB_WARP_THREADS, cudaMemcpyDeviceToHost);
  }
  cleanup();
  return static_cast<int>(cerr);
}
