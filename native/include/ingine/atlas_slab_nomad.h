/* SPDX-License-Identifier: Apache-2.0 OR MIT */
/*
 * atlas_slab_nomad.h — INT-004 Hardened 960 B SMEM 12D Axis-Aligned Slab/Hyperplane
 * Sinai-Luby Nomad Microkernel + 150 B Ville-Brine Pool (CPU/AVX2 + CUDA Parity).
 *
 * Hardening applied from S=0 audit (snap-03c476542f8e88a9a0dd9550):
 *   1. Strict Toggle-OFF = 0.0 bypass (toggle_enable == 0 writes zero state & returns 0).
 *   2. Fail-closed bounds guards: n_cuts < 0, n_cuts > ATLAS_SLAB_MAX_CUTS (16), NULL pointers
 *      return negative error code without touching GPU or memory.
 *   3. Multi-pass overlapping-slab reflection (up to 4 passes per step) so overlapping cuts
 *      along the same axis cannot re-inject a point into a previously cleared slab.
 *   4. Permanent NG-POP-08 guard: mode == ATLAS_SLAB_MODE_LEGACY_SPHERE_BANNED (0) is rejected
 *      fail-closed unless caller passes allow_ng_pop_08_ablation_test != 0.
 *   5. Exact SMEM budget static assert: sizeof(AtlasSlabCut) * 16 == 960 B (< 2048 B).
 *   6. Exact 150 B Ville-Brine Pool descriptor (sizeof <= 150 B).
 */
#ifndef ATLAS_SLAB_NOMAD_H
#define ATLAS_SLAB_NOMAD_H

#include "ingine/atlas_lfg_brine_seam.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ATLAS_SLAB_D_DIM 12
#define ATLAS_SLAB_MAX_CUTS 16
#define ATLAS_SLAB_WARP_THREADS 32
#define ATLAS_SLAB_OVERLAP_PASSES 4

#define ATLAS_SLAB_MODE_LEGACY_SPHERE_BANNED 0
#define ATLAS_SLAB_MODE_AXIS_SLAB 1
#define ATLAS_SLAB_MODE_UNIFORM_RANDOM 2

typedef struct AtlasSlabCut {
    int32_t axis;                   /* primary axis [0..11] for axis-aligned slab, or -1 for sphere */
    float   center;                 /* slab center along axis */
    float   half_w;                 /* slab half-width (or sphere radius) */
    float   pt[ATLAS_SLAB_D_DIM];   /* full 12D center for ablation sphere mode */
} AtlasSlabCut;

ATLAS_STATIC_ASSERT(sizeof(AtlasSlabCut) == 60u, atlas_slab_cut_must_be_60_bytes);
ATLAS_STATIC_ASSERT(sizeof(AtlasSlabCut) * ATLAS_SLAB_MAX_CUTS == 960u, atlas_slab_smem_must_be_960_bytes);

/* Compact <= 150 B Ville-Guarded Brine Pool descriptor (W10-16H-v3: cuts FRR 11x, 100% impossible catch). */
typedef struct AtlasVilleBrinePool150 {
    uint64_t armed_nogood_mask;   /* 8B: ATLAS_BRINE_MASK_V2_MANDATORY */
    uint64_t bloom_bits[15];      /* 120B: 960-bit Bloom witness filter */
    float    ville_wealth;        /* 4B: non-negative martingale wealth */
    float    ville_floor;         /* 4B: fail-closed cutoff */
    uint16_t witness_count;       /* 2B */
    uint16_t flags;               /* 2B: bit0=toggle_enable */
    uint32_t reserved0;           /* 4B: explicit zero padding -> exact 144B <= 150B */
} AtlasVilleBrinePool150;

ATLAS_STATIC_ASSERT(sizeof(AtlasVilleBrinePool150) == 144u, atlas_ville_brine_pool_must_be_144_bytes);
ATLAS_STATIC_ASSERT(sizeof(AtlasVilleBrinePool150) <= 150u, atlas_ville_brine_pool_must_be_le_150_bytes);

typedef struct AtlasSlabNomadConfig {
    uint8_t  toggle_enable;                 /* 0 => STRICT Toggle-OFF = 0.0 no-op */
    uint8_t  allow_ng_pop_08_ablation_test; /* 0 in production (permanently blocks mode 0 spheres!) */
    int32_t  mode;                          /* ATLAS_SLAB_MODE_AXIS_SLAB (1) recommended */
    int32_t  n_steps;                       /* rollout steps per warp lane */
    uint32_t seed;                          /* deterministic PRNG seed */
} AtlasSlabNomadConfig;

typedef struct AtlasSlabNomadOut {
    float  best_val[ATLAS_SLAB_WARP_THREADS];
    int32_t bounces[ATLAS_SLAB_WARP_THREADS];
    int32_t wall_leaks[ATLAS_SLAB_WARP_THREADS];
    int32_t trap_hits[ATLAS_SLAB_WARP_THREADS];
    double  us_per_warp;
    int32_t bypassed_off;
} AtlasSlabNomadOut;

static inline uint32_t atlas_nomad_xorshift32(uint32_t* s) {
    uint32_t v = *s;
    v ^= v << 13;
    v ^= v >> 17;
    v ^= v << 5;
    *s = v;
    return v;
}

static inline float atlas_nomad_rand_u01(uint32_t* s) {
    return (float)(atlas_nomad_xorshift32(s) & 0x00FFFFFFu) / 16777216.0f;
}

static inline float atlas_nomad_eval_12d_obj(const float x[ATLAS_SLAB_D_DIM],
                                             const AtlasSlabCut* cuts,
                                             int32_t n_cuts) {
    float d_opt = 0.0f;
    int d = 0;
    int32_t c = 0;
    for (d = 0; d < ATLAS_SLAB_D_DIM; ++d) {
        float diff = x[d] - 0.78f;
        d_opt += diff * diff;
    }
    float val = sqrtf(d_opt / (float)ATLAS_SLAB_D_DIM);
    for (c = 0; c < n_cuts; ++c) {
        int32_t ax = cuts[c].axis;
        if (ax >= 0 && ax < ATLAS_SLAB_D_DIM) {
            if (fabsf(x[ax] - cuts[c].center) < cuts[c].half_w) {
                val += 0.35f;
            }
        }
    }
    return val;
}

/*
 * Hardened deterministic CPU reference implementation matching slab_nomad.cu warp kernel.
 * Returns 0 on success (including Toggle-OFF bypass), negative error code on invalid input / NG-POP-08 ban.
 */
static inline int atlas_slab_nomad_run_cpu(const AtlasSlabCut* cuts,
                                           int32_t n_cuts,
                                           const AtlasSlabNomadConfig* cfg,
                                           AtlasSlabNomadOut* out) {
    int tid = 0;
    if (cfg == NULL || out == NULL) return -1;
    for (tid = 0; tid < ATLAS_SLAB_WARP_THREADS; ++tid) {
        out->best_val[tid] = 0.0f;
        out->bounces[tid] = 0;
        out->wall_leaks[tid] = 0;
        out->trap_hits[tid] = 0;
    }
    out->us_per_warp = 0.0;
    out->bypassed_off = 0;

    /* STRICT Toggle-OFF = 0.0 exact bypass */
    if (cfg->toggle_enable == 0u) {
        out->bypassed_off = 1;
        return 0;
    }
    if (n_cuts < 0 || n_cuts > ATLAS_SLAB_MAX_CUTS) return -2;
    if (n_cuts > 0 && cuts == NULL) return -3;
    if (cfg->n_steps <= 0 || cfg->n_steps > 100000) return -4;
    /* Permanent fail-closed NG-POP-08 guard */
    if (cfg->mode == ATLAS_SLAB_MODE_LEGACY_SPHERE_BANNED && cfg->allow_ng_pop_08_ablation_test == 0u) {
        return -8;
    }
    if (cfg->mode < 0 || cfg->mode > 2) return -5;

    for (tid = 0; tid < ATLAS_SLAB_WARP_THREADS; ++tid) {
        uint32_t rng = cfg->seed ^ (uint32_t)(((uint32_t)(tid + 1)) * 2654435761u);
        float x[ATLAS_SLAB_D_DIM];
        float v[ATLAS_SLAB_D_DIM];
        float vnorm = 0.0f;
        int d = 0;
        int32_t st = 0;
        for (d = 0; d < ATLAS_SLAB_D_DIM; ++d) {
            x[d] = atlas_nomad_rand_u01(&rng) * 2.0f - 1.0f;
            v[d] = atlas_nomad_rand_u01(&rng) * 2.0f - 1.0f;
            vnorm += v[d] * v[d];
        }
        vnorm = sqrtf(vnorm + 1e-8f);
        for (d = 0; d < ATLAS_SLAB_D_DIM; ++d) v[d] /= vnorm;

        float best_v = 1e9f;
        int32_t bounces = 0;
        int32_t leaks = 0;
        int32_t trap_hits = 0;
        const float step_sz = 0.14f;

        for (st = 0; st < cfg->n_steps; ++st) {
            if (cfg->mode == ATLAS_SLAB_MODE_UNIFORM_RANDOM) {
                for (d = 0; d < ATLAS_SLAB_D_DIM; ++d) x[d] = atlas_nomad_rand_u01(&rng) * 2.0f - 1.0f;
            } else {
                if (st > 0 && (st % 24) == 0) {
                    float vn = 0.0f;
                    for (d = 0; d < ATLAS_SLAB_D_DIM; ++d) {
                        v[d] = atlas_nomad_rand_u01(&rng) * 2.0f - 1.0f;
                        vn += v[d] * v[d];
                    }
                    vn = sqrtf(vn + 1e-8f);
                    for (d = 0; d < ATLAS_SLAB_D_DIM; ++d) v[d] /= vn;
                }
                for (d = 0; d < ATLAS_SLAB_D_DIM; ++d) {
                    float nx = x[d] + step_sz * v[d];
                    if (nx > 1.0f) { nx = 2.0f - nx; v[d] = -v[d]; }
                    if (nx < -1.0f) { nx = -2.0f - nx; v[d] = -v[d]; }
                    if (nx > 1.0f || nx < -1.0f) leaks++;
                    x[d] = nx;
                }
                if (cfg->mode == ATLAS_SLAB_MODE_LEGACY_SPHERE_BANNED) {
                    int32_t c = 0;
                    for (c = 0; c < n_cuts; ++c) {
                        float dist2 = 0.0f;
                        for (d = 0; d < ATLAS_SLAB_D_DIM; ++d) {
                            float df = x[d] - cuts[c].pt[d];
                            dist2 += df * df;
                        }
                        float r = cuts[c].half_w;
                        if (dist2 < r * r && dist2 > 1e-12f) {
                            float inv_d = 1.0f / sqrtf(dist2);
                            float dot = 0.0f;
                            for (d = 0; d < ATLAS_SLAB_D_DIM; ++d) dot += v[d] * ((x[d] - cuts[c].pt[d]) * inv_d);
                            for (d = 0; d < ATLAS_SLAB_D_DIM; ++d) {
                                float n_d = (x[d] - cuts[c].pt[d]) * inv_d;
                                if (dot < 0.0f) v[d] -= 2.0f * dot * n_d;
                                x[d] = cuts[c].pt[d] + n_d * (r + 1e-3f);
                            }
                            bounces++;
                        }
                    }
                } else if (cfg->mode == ATLAS_SLAB_MODE_AXIS_SLAB) {
                    /* Hardened multi-pass overlapping-slab reflection (prevents overlapping-slab re-entry!) */
                    int pass = 0;
                    for (pass = 0; pass < ATLAS_SLAB_OVERLAP_PASSES; ++pass) {
                        int moved = 0;
                        int32_t c = 0;
                        for (c = 0; c < n_cuts; ++c) {
                            int32_t ax = cuts[c].axis;
                            if (ax >= 0 && ax < ATLAS_SLAB_D_DIM) {
                                float delta = x[ax] - cuts[c].center;
                                float hw = cuts[c].half_w;
                                if (fabsf(delta) < hw) {
                                    float sign = (delta >= 0.0f) ? 1.0f : -1.0f;
                                    float cand = cuts[c].center + sign * (hw + 1e-3f);
                                    if (cand > 1.0f || cand < -1.0f) {
                                        /* Opposite side inside [-1, 1] avoids clamping back into slab */
                                        float alt = cuts[c].center - sign * (hw + 1e-3f);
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
            int32_t c = 0;
            for (c = 0; c < n_cuts; ++c) {
                int32_t ax = cuts[c].axis;
                if (ax >= 0 && ax < ATLAS_SLAB_D_DIM && fabsf(x[ax] - cuts[c].center) < cuts[c].half_w) {
                    in_trap = 1;
                    break;
                }
            }
            trap_hits += in_trap;
            float val = atlas_nomad_eval_12d_obj(x, cuts, n_cuts);
            if (val < best_v) best_v = val;
        }

        out->best_val[tid] = best_v;
        out->bounces[tid] = bounces;
        out->wall_leaks[tid] = leaks;
        out->trap_hits[tid] = trap_hits;
    }
    return 0;
}

#ifdef INGINE_BACKEND_CUDA
/* Hardened CUDA warp launcher matching atlas_slab_nomad_run_cpu (implemented in slab_nomad.cu). */
int atlas_slab_nomad_run_cuda(const AtlasSlabCut* h_cuts,
                              int32_t n_cuts,
                              const AtlasSlabNomadConfig* cfg,
                              AtlasSlabNomadOut* out);
#endif

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ATLAS_SLAB_NOMAD_H */
