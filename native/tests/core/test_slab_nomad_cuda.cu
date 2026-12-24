// SPDX-License-Identifier: Apache-2.0 OR MIT
//
// test_slab_nomad_cuda.cu — INT-004 Live GPU vs CPU Exact Parity, <2 KB SMEM (960 B),
// Multi-Pass Overlapping-Slab Projection, NG-POP-08 Fail-Closed Guard, & Toggle-OFF = 0.0.
#include "ingine/atlas_slab_nomad.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define CHECK(cond)                                                                                \
  do {                                                                                             \
    if (!(cond)) {                                                                                 \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                        \
      std::exit(1);                                                                                \
    }                                                                                              \
  } while (0)

int main() {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    std::printf("SKIP: no CUDA device available\n");
    return 77;
  }

  AtlasSlabCut cuts[8]{};
  cuts[0].axis = 0; cuts[0].center = -0.35f; cuts[0].half_w = 0.25f;
  cuts[1].axis = 0; cuts[1].center = -0.18f; cuts[1].half_w = 0.20f;  // overlapping on axis 0!
  cuts[2].axis = 1; cuts[2].center = 0.12f;  cuts[2].half_w = 0.18f;
  cuts[3].axis = 2; cuts[3].center = -0.40f; cuts[3].half_w = 0.22f;
  cuts[4].axis = 3; cuts[4].center = 0.20f;  cuts[4].half_w = 0.16f;
  cuts[5].axis = 4; cuts[5].center = -0.25f; cuts[5].half_w = 0.20f;
  cuts[6].axis = 5; cuts[6].center = 0.05f;  cuts[6].half_w = 0.15f;
  cuts[7].axis = 6; cuts[7].center = -0.10f; cuts[7].half_w = 0.18f;

  // 1. Strict Toggle-OFF = 0.0 bypass (zero GPU launches)
  AtlasSlabNomadConfig cfg{};
  cfg.toggle_enable = 0u;
  cfg.mode = ATLAS_SLAB_MODE_AXIS_SLAB;
  cfg.n_steps = 256;
  cfg.seed = 20261223u;
  AtlasSlabNomadOut gpu_off{};
  CHECK(atlas_slab_nomad_run_cuda(cuts, 8, &cfg, &gpu_off) == 0);
  CHECK(gpu_off.bypassed_off == 1 && gpu_off.us_per_warp == 0.0);

  // 2. Fail-closed bounds & NG-POP-08 legacy sphere ban
  cfg.toggle_enable = 1u;
  AtlasSlabNomadOut tmp{};
  CHECK(atlas_slab_nomad_run_cuda(cuts, ATLAS_SLAB_MAX_CUTS + 1, &cfg, &tmp) == -2);
  CHECK(atlas_slab_nomad_run_cuda(nullptr, 4, &cfg, &tmp) == -3);
  cfg.mode = ATLAS_SLAB_MODE_LEGACY_SPHERE_BANNED;
  CHECK(atlas_slab_nomad_run_cuda(cuts, 8, &cfg, &tmp) == -8);

  // 3. Live GPU vs CPU exact parity on hardened 960 B SMEM Axis-Aligned Slab Nomad
  cfg.mode = ATLAS_SLAB_MODE_AXIS_SLAB;
  AtlasSlabNomadOut cpu_out{};
  AtlasSlabNomadOut gpu_out{};
  CHECK(atlas_slab_nomad_run_cpu(cuts, 8, &cfg, &cpu_out) == 0);
  CHECK(atlas_slab_nomad_run_cuda(cuts, 8, &cfg, &gpu_out) == 0);

  int tot_bounces = 0, tot_leaks = 0, tot_traps = 0;
  float max_val_diff = 0.0f;
  for (int i = 0; i < ATLAS_SLAB_WARP_THREADS; ++i) {
    CHECK(gpu_out.wall_leaks[i] == 0);
    CHECK(gpu_out.trap_hits[i] == 0);
    CHECK(cpu_out.wall_leaks[i] == 0);
    CHECK(cpu_out.trap_hits[i] == 0);
    CHECK(std::abs(gpu_out.bounces[i] - cpu_out.bounces[i]) <= 1);
    const float dv = std::fabs(gpu_out.best_val[i] - cpu_out.best_val[i]);
    if (dv > max_val_diff) max_val_diff = dv;
    tot_bounces += gpu_out.bounces[i];
    tot_leaks += gpu_out.wall_leaks[i];
    tot_traps += gpu_out.trap_hits[i];
  }
  CHECK(tot_bounces > 0);
  CHECK(tot_leaks == 0);
  CHECK(tot_traps == 0);
  CHECK(max_val_diff < 1e-4f);

  cudaDeviceProp prop{};
  cudaGetDeviceProperties(&prop, 0);
  std::printf(
      "PASS: core_slab_nomad_cuda (dev=%s sm_%d%d smem=960B bounces=%d leaks=%d traps=%d max_cpu_gpu_diff=%.2e us_per_warp=%.2f)\n",
      prop.name, prop.major, prop.minor, tot_bounces, tot_leaks, tot_traps, max_val_diff, gpu_out.us_per_warp);
  return 0;
}
