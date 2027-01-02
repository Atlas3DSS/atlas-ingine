/* SPDX-License-Identifier: Apache-2.0 */
/*
 * atlas_rnpd_juncture.h — Draft Pure-C99/C11/C++20 Wire ABI for Range-Nullspace +
 * Reflected Projected Diffusion with Zone-Matched Covariance (atlas_rnpd_juncture/v1).
 *
 * Proposed sibling to Atlas3DSS/atlas-ingine native/include/ingine/atlas_lfg_brine_seam.h
 * (keeps frozen 64B AtlasLfgBrineFrame untouched; reserves active_port_flags bits 9..11).
 *
 * Hard invariants:
 *   1. Exact 64B wire sizes & zero implicit padding on all 41 fields verified at compile time.
 *   2. Portable C99/C11/C++20 (no C99-illegal _Alignas; endian-safe memcpy wire codecs).
 *   3. Fail-closed envelope validation & Q3 M92 precedence matching rnpd/abi.py bit-for-bit.
 *   4. certifies_zero_unknowns MUST be 0 (false); NG-POP-08 legacy spheres permanently banned.
 *   5. Zero dynamic allocation, zero external API calls, zero pickle.
 */
#ifndef ATLAS_RNPD_JUNCTURE_H
#define ATLAS_RNPD_JUNCTURE_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ATLAS_RNPD_ABI_VERSION 1u
#define ATLAS_RNPD_MAGIC_FRAME 0x31504E52u /* "RNP1" little-endian */
#define ATLAS_RNPD_MAGIC_DESC  0x31424352u /* "RCB1" little-endian */

/* Proposed reservations in AtlasLfgBrineFrame.active_port_flags (bits 9..11). */
#ifndef ATLAS_PORT_RNPD_ENGINE
#define ATLAS_PORT_RNPD_ENGINE      (1u << 9)
#endif
#ifndef ATLAS_PORT_PERSONA_CUBOIDS
#define ATLAS_PORT_PERSONA_CUBOIDS  (1u << 10)
#endif
#ifndef ATLAS_PORT_BOTANICA_CUBOIDS
#define ATLAS_PORT_BOTANICA_CUBOIDS (1u << 11)
#endif

/* Portable 64-byte alignment macro (omitted under strict ISO C99 -pedantic). */
#if defined(__cplusplus) && __cplusplus >= 201103L
#define ATLAS_RNPD_ALIGNAS_64 alignas(64)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define ATLAS_RNPD_ALIGNAS_64 _Alignas(64)
#elif !defined(__STRICT_ANSI__) && (defined(__GNUC__) || defined(__clang__))
#define ATLAS_RNPD_ALIGNAS_64 __attribute__((aligned(64)))
#elif defined(_MSC_VER)
#define ATLAS_RNPD_ALIGNAS_64 __declspec(align(64))
#else
#define ATLAS_RNPD_ALIGNAS_64
#endif

/* Portable compile-time static assertion across C99, C11, and C++11+. */
#if defined(__cplusplus) && __cplusplus >= 201103L
#define ATLAS_RNPD_STATIC_ASSERT(cond, name) static_assert((cond), #name)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define ATLAS_RNPD_STATIC_ASSERT(cond, name) _Static_assert((cond), #name)
#else
#define ATLAS_RNPD_STATIC_ASSERT(cond, name) typedef char atlas_rnpd_sa_##name[(cond) ? 1 : -1]
#endif

typedef enum AtlasRnpdM92Mode {
    ATLAS_RNPD_M92_NEITHER     = 0u,
    ATLAS_RNPD_M92_NOGOOD_ONLY = 1u,
    ATLAS_RNPD_M92_GREEDY_ONLY = 2u,
    ATLAS_RNPD_M92_BOTH        = 3u
} AtlasRnpdM92Mode;

typedef enum AtlasRnpdDomainId {
    ATLAS_RNPD_DOMAIN_GENERIC        = 0u,
    ATLAS_RNPD_DOMAIN_PERSONA_SKIN   = 1u,
    ATLAS_RNPD_DOMAIN_PERSONA_EYE    = 2u,
    ATLAS_RNPD_DOMAIN_BOTANICA_LEAF  = 3u,
    ATLAS_RNPD_DOMAIN_BOTANICA_MORPH = 4u
} AtlasRnpdDomainId;

typedef enum AtlasRnpdSamplerMode {
    ATLAS_RNPD_SAMPLER_ONE_STEP = 0u,
    ATLAS_RNPD_SAMPLER_DDNM_SDE = 1u,
    ATLAS_RNPD_SAMPLER_FLOW_ODE = 2u,
    ATLAS_RNPD_SAMPLER_FLOW_SDE = 3u
} AtlasRnpdSamplerMode;

typedef enum AtlasRnpdDtypeId {
    ATLAS_RNPD_DTYPE_F32  = 0u,
    ATLAS_RNPD_DTYPE_F64  = 1u,
    ATLAS_RNPD_DTYPE_F16  = 2u,
    ATLAS_RNPD_DTYPE_BF16 = 3u,
    ATLAS_RNPD_DTYPE_I32  = 4u
} AtlasRnpdDtypeId;

typedef enum AtlasRnpdCovMode {
    ATLAS_RNPD_COV_ISOTROPIC_OFF    = 0u,
    ATLAS_RNPD_COV_NULL_FACTOR_Q_SD = 1u,
    ATLAS_RNPD_COV_FULL_SIGMA_ZONE  = 2u,
    ATLAS_RNPD_COV_DIAG_ZONE        = 3u
} AtlasRnpdCovMode;

/* AtlasRnpdJunctureFrame.flags bitmask */
#define ATLAS_RNPD_FLAG_IN_M08_BUBBLE     (1u << 0)
#define ATLAS_RNPD_FLAG_ALLOW_BASE_COMMIT (1u << 1)
#define ATLAS_RNPD_FLAG_PASSIVITY_OK      (1u << 2)
#define ATLAS_RNPD_FLAG_LATTICE_GATE_OK   (1u << 3)
#define ATLAS_RNPD_FLAG_COV_SPD_OK        (1u << 4)
#define ATLAS_RNPD_FLAG_RANGE_EXACT_OK    (1u << 5)
#define ATLAS_RNPD_FLAG_BARRIER_OK        (1u << 6)
#define ATLAS_RNPD_FLAG_BRINE_LOGGED      (1u << 7)

/* AtlasRnpdCuboidDesc.barrier_flags bitmask */
#define ATLAS_RNPD_BARRIER_NULL_BOX          (1u << 0)
#define ATLAS_RNPD_BARRIER_HALFSPACE         (1u << 1)
#define ATLAS_RNPD_BARRIER_AXIS_SLAB         (1u << 2)
#define ATLAS_RNPD_BARRIER_PASSIVITY_SIMPLEX (1u << 3)
#define ATLAS_RNPD_BARRIER_PREDICATE         (1u << 4)
#define ATLAS_RNPD_BARRIER_NG_POP_08_BANNED  (1u << 5)
#define ATLAS_RNPD_BARRIER_KNOWN_MASK        0x3Fu

/* AtlasRnpdCuboidDesc.validity_flags bitmask */
#define ATLAS_RNPD_VALID_MASK          (1u << 0)
#define ATLAS_RNPD_VALID_CONFIDENCE    (1u << 1)
#define ATLAS_RNPD_VALID_RTA_SUM_1     (1u << 2)
#define ATLAS_RNPD_VALID_NONNEG        (1u << 3)
#define ATLAS_RNPD_VALID_SEAM_MASK     (1u << 4)
#define ATLAS_RNPD_VALID_EYE_SUBCUBOID (1u << 5)
#define ATLAS_RNPD_VALID_KNOWN_MASK    0x3Fu

/* Exact 64-byte sibling juncture frame (format <IHBBBBBBIIIIIIIffffQ, 20 fields). */
typedef struct AtlasRnpdJunctureFrame {
    ATLAS_RNPD_ALIGNAS_64 uint32_t magic; /* 0..3: 0x31504E52 ("RNP1" LE) */
    uint16_t abi_version;                 /* 4..5: 1 */
    uint8_t  toggle_enable;               /* 6:    0=OFF exact baseline, 1=RNPD */
    uint8_t  m92_mode;                    /* 7:    AtlasRnpdM92Mode (0..3) */
    uint8_t  domain_id;                   /* 8:    AtlasRnpdDomainId */
    uint8_t  sampler_mode;                /* 9:    AtlasRnpdSamplerMode */
    uint8_t  certifies_zero_unknowns;     /* 10:   MUST be 0 */
    uint8_t  flags;                       /* 11:   ATLAS_RNPD_FLAG_* */
    uint32_t state_epoch_id;              /* 12..15 */
    uint32_t step_index;                  /* 16..19 */
    uint32_t step_total;                  /* 20..23 */
    uint32_t state_dim;                   /* 24..27 */
    uint32_t range_rank;                  /* 28..31 */
    uint32_t bounce_count;                /* 32..35 */
    uint32_t brine_reject_count;          /* 36..39 */
    float    max_range_drift;             /* 40..43 */
    float    max_barrier_violation;       /* 44..47 */
    float    local_time_l2;               /* 48..51 */
    float    toggle_off_max_diff;         /* 52..55 */
    uint64_t seam_break_mask;             /* 56..63 */
} AtlasRnpdJunctureFrame;

/* Exact 64-byte cuboid payload descriptor (format <IHBBBBBBIIIIIHHffffIQ, 21 fields). */
typedef struct AtlasRnpdCuboidDesc {
    ATLAS_RNPD_ALIGNAS_64 uint32_t magic; /* 0..3: 0x31424352 ("RCB1" LE) */
    uint16_t abi_version;                 /* 4..5: 1 */
    uint8_t  domain_id;                   /* 6:    AtlasRnpdDomainId */
    uint8_t  dtype_id;                    /* 7:    AtlasRnpdDtypeId */
    uint8_t  cov_mode;                    /* 8:    AtlasRnpdCovMode */
    uint8_t  barrier_flags;               /* 9:    ATLAS_RNPD_BARRIER_* */
    uint8_t  ndim;                        /* 10:   1..4 */
    uint8_t  reserved_u8;                 /* 11:   MUST be 0 */
    uint32_t cell_id;                     /* 12..15 */
    uint32_t n_elements;                  /* 16..19 */
    uint32_t state_dim;                   /* 20..23 */
    uint32_t range_rank;                  /* 24..27 */
    uint32_t row_stride_elems;            /* 28..31 */
    uint16_t spectral_bands;              /* 32..33 */
    uint16_t n_barriers;                  /* 34..35 */
    float    wl_min_nm;                   /* 36..39 */
    float    wl_max_nm;                   /* 40..43 */
    float    passivity_lo;                /* 44..47 */
    float    passivity_hi;                /* 48..51 */
    uint32_t validity_flags;              /* 52..55 */
    uint64_t seam_break_mask;             /* 56..63 */
} AtlasRnpdCuboidDesc;

/* Compile-time verification of exact wire sizes & every field offset (43 assertions). */
ATLAS_RNPD_STATIC_ASSERT(sizeof(AtlasRnpdJunctureFrame) == 64u, frame_size_64);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdJunctureFrame, magic) == 0u, f_off_magic);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdJunctureFrame, abi_version) == 4u, f_off_abi);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdJunctureFrame, toggle_enable) == 6u, f_off_toggle);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdJunctureFrame, m92_mode) == 7u, f_off_m92);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdJunctureFrame, domain_id) == 8u, f_off_domain);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdJunctureFrame, sampler_mode) == 9u, f_off_sampler);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdJunctureFrame, certifies_zero_unknowns) == 10u, f_off_cert);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdJunctureFrame, flags) == 11u, f_off_flags);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdJunctureFrame, state_epoch_id) == 12u, f_off_epoch);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdJunctureFrame, step_index) == 16u, f_off_step_idx);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdJunctureFrame, step_total) == 20u, f_off_step_tot);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdJunctureFrame, state_dim) == 24u, f_off_dim);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdJunctureFrame, range_rank) == 28u, f_off_rank);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdJunctureFrame, bounce_count) == 32u, f_off_bounce);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdJunctureFrame, brine_reject_count) == 36u, f_off_brine);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdJunctureFrame, max_range_drift) == 40u, f_off_drift);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdJunctureFrame, max_barrier_violation) == 44u, f_off_viol);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdJunctureFrame, local_time_l2) == 48u, f_off_lt);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdJunctureFrame, toggle_off_max_diff) == 52u, f_off_offdiff);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdJunctureFrame, seam_break_mask) == 56u, f_off_seam);

ATLAS_RNPD_STATIC_ASSERT(sizeof(AtlasRnpdCuboidDesc) == 64u, desc_size_64);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdCuboidDesc, magic) == 0u, d_off_magic);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdCuboidDesc, abi_version) == 4u, d_off_abi);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdCuboidDesc, domain_id) == 6u, d_off_domain);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdCuboidDesc, dtype_id) == 7u, d_off_dtype);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdCuboidDesc, cov_mode) == 8u, d_off_cov);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdCuboidDesc, barrier_flags) == 9u, d_off_barriers);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdCuboidDesc, ndim) == 10u, d_off_ndim);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdCuboidDesc, reserved_u8) == 11u, d_off_res);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdCuboidDesc, cell_id) == 12u, d_off_cell);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdCuboidDesc, n_elements) == 16u, d_off_nelem);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdCuboidDesc, state_dim) == 20u, d_off_dim);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdCuboidDesc, range_rank) == 24u, d_off_rank);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdCuboidDesc, row_stride_elems) == 28u, d_off_stride);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdCuboidDesc, spectral_bands) == 32u, d_off_bands);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdCuboidDesc, n_barriers) == 34u, d_off_nbar);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdCuboidDesc, wl_min_nm) == 36u, d_off_wlmin);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdCuboidDesc, wl_max_nm) == 40u, d_off_wlmax);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdCuboidDesc, passivity_lo) == 44u, d_off_plo);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdCuboidDesc, passivity_hi) == 48u, d_off_phi);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdCuboidDesc, validity_flags) == 52u, d_off_vflags);
ATLAS_RNPD_STATIC_ASSERT(offsetof(AtlasRnpdCuboidDesc, seam_break_mask) == 56u, d_off_seam);

/* Endian-safe unaligned wire helpers. */
static inline void atlas_rnpd_put_u16_le(uint8_t* p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static inline void atlas_rnpd_put_u32_le(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline void atlas_rnpd_put_u64_le(uint8_t* p, uint64_t v) {
    atlas_rnpd_put_u32_le(p, (uint32_t)(v & 0xFFFFFFFFull));
    atlas_rnpd_put_u32_le(p + 4, (uint32_t)((v >> 32) & 0xFFFFFFFFull));
}

static inline void atlas_rnpd_put_f32_le(uint8_t* p, float f) {
    uint32_t bits = 0u;
    memcpy(&bits, &f, sizeof(bits));
    atlas_rnpd_put_u32_le(p, bits);
}

static inline uint16_t atlas_rnpd_get_u16_le(const uint8_t* p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t atlas_rnpd_get_u32_le(const uint8_t* p) {
    return ((uint32_t)p[0]) | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline uint64_t atlas_rnpd_get_u64_le(const uint8_t* p) {
    return ((uint64_t)atlas_rnpd_get_u32_le(p)) |
           (((uint64_t)atlas_rnpd_get_u32_le(p + 4)) << 32);
}

static inline float atlas_rnpd_get_f32_le(const uint8_t* p) {
    uint32_t bits = atlas_rnpd_get_u32_le(p);
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline void atlas_rnpd_frame_to_le64(const AtlasRnpdJunctureFrame* f, uint8_t out[64]) {
    atlas_rnpd_put_u32_le(out + 0,  f->magic);
    atlas_rnpd_put_u16_le(out + 4,  f->abi_version);
    out[6]  = f->toggle_enable;
    out[7]  = f->m92_mode;
    out[8]  = f->domain_id;
    out[9]  = f->sampler_mode;
    out[10] = f->certifies_zero_unknowns;
    out[11] = f->flags;
    atlas_rnpd_put_u32_le(out + 12, f->state_epoch_id);
    atlas_rnpd_put_u32_le(out + 16, f->step_index);
    atlas_rnpd_put_u32_le(out + 20, f->step_total);
    atlas_rnpd_put_u32_le(out + 24, f->state_dim);
    atlas_rnpd_put_u32_le(out + 28, f->range_rank);
    atlas_rnpd_put_u32_le(out + 32, f->bounce_count);
    atlas_rnpd_put_u32_le(out + 36, f->brine_reject_count);
    atlas_rnpd_put_f32_le(out + 40, f->max_range_drift);
    atlas_rnpd_put_f32_le(out + 44, f->max_barrier_violation);
    atlas_rnpd_put_f32_le(out + 48, f->local_time_l2);
    atlas_rnpd_put_f32_le(out + 52, f->toggle_off_max_diff);
    atlas_rnpd_put_u64_le(out + 56, f->seam_break_mask);
}

static inline void atlas_rnpd_frame_from_le64(const uint8_t in[64], AtlasRnpdJunctureFrame* f) {
    f->magic                   = atlas_rnpd_get_u32_le(in + 0);
    f->abi_version             = atlas_rnpd_get_u16_le(in + 4);
    f->toggle_enable           = in[6];
    f->m92_mode                = in[7];
    f->domain_id               = in[8];
    f->sampler_mode            = in[9];
    f->certifies_zero_unknowns = in[10];
    f->flags                   = in[11];
    f->state_epoch_id          = atlas_rnpd_get_u32_le(in + 12);
    f->step_index              = atlas_rnpd_get_u32_le(in + 16);
    f->step_total              = atlas_rnpd_get_u32_le(in + 20);
    f->state_dim               = atlas_rnpd_get_u32_le(in + 24);
    f->range_rank              = atlas_rnpd_get_u32_le(in + 28);
    f->bounce_count            = atlas_rnpd_get_u32_le(in + 32);
    f->brine_reject_count      = atlas_rnpd_get_u32_le(in + 36);
    f->max_range_drift         = atlas_rnpd_get_f32_le(in + 40);
    f->max_barrier_violation   = atlas_rnpd_get_f32_le(in + 44);
    f->local_time_l2           = atlas_rnpd_get_f32_le(in + 48);
    f->toggle_off_max_diff     = atlas_rnpd_get_f32_le(in + 52);
    f->seam_break_mask         = atlas_rnpd_get_u64_le(in + 56);
}

static inline void atlas_rnpd_desc_to_le64(const AtlasRnpdCuboidDesc* d, uint8_t out[64]) {
    atlas_rnpd_put_u32_le(out + 0,  d->magic);
    atlas_rnpd_put_u16_le(out + 4,  d->abi_version);
    out[6]  = d->domain_id;
    out[7]  = d->dtype_id;
    out[8]  = d->cov_mode;
    out[9]  = d->barrier_flags;
    out[10] = d->ndim;
    out[11] = d->reserved_u8;
    atlas_rnpd_put_u32_le(out + 12, d->cell_id);
    atlas_rnpd_put_u32_le(out + 16, d->n_elements);
    atlas_rnpd_put_u32_le(out + 20, d->state_dim);
    atlas_rnpd_put_u32_le(out + 24, d->range_rank);
    atlas_rnpd_put_u32_le(out + 28, d->row_stride_elems);
    atlas_rnpd_put_u16_le(out + 32, d->spectral_bands);
    atlas_rnpd_put_u16_le(out + 34, d->n_barriers);
    atlas_rnpd_put_f32_le(out + 36, d->wl_min_nm);
    atlas_rnpd_put_f32_le(out + 40, d->wl_max_nm);
    atlas_rnpd_put_f32_le(out + 44, d->passivity_lo);
    atlas_rnpd_put_f32_le(out + 48, d->passivity_hi);
    atlas_rnpd_put_u32_le(out + 52, d->validity_flags);
    atlas_rnpd_put_u64_le(out + 56, d->seam_break_mask);
}

static inline void atlas_rnpd_desc_from_le64(const uint8_t in[64], AtlasRnpdCuboidDesc* d) {
    d->magic            = atlas_rnpd_get_u32_le(in + 0);
    d->abi_version      = atlas_rnpd_get_u16_le(in + 4);
    d->domain_id        = in[6];
    d->dtype_id         = in[7];
    d->cov_mode         = in[8];
    d->barrier_flags    = in[9];
    d->ndim             = in[10];
    d->reserved_u8      = in[11];
    d->cell_id          = atlas_rnpd_get_u32_le(in + 12);
    d->n_elements       = atlas_rnpd_get_u32_le(in + 16);
    d->state_dim        = atlas_rnpd_get_u32_le(in + 20);
    d->range_rank       = atlas_rnpd_get_u32_le(in + 24);
    d->row_stride_elems = atlas_rnpd_get_u32_le(in + 28);
    d->spectral_bands   = atlas_rnpd_get_u16_le(in + 32);
    d->n_barriers       = atlas_rnpd_get_u16_le(in + 34);
    d->wl_min_nm        = atlas_rnpd_get_f32_le(in + 36);
    d->wl_max_nm        = atlas_rnpd_get_f32_le(in + 40);
    d->passivity_lo     = atlas_rnpd_get_f32_le(in + 44);
    d->passivity_hi     = atlas_rnpd_get_f32_le(in + 48);
    d->validity_flags   = atlas_rnpd_get_u32_le(in + 52);
    d->seam_break_mask  = atlas_rnpd_get_u64_le(in + 56);
}

static inline uint32_t atlas_rnpd_dtype_bytes(uint8_t dtype_id) {
    switch (dtype_id) {
        case ATLAS_RNPD_DTYPE_F32:  return 4u;
        case ATLAS_RNPD_DTYPE_F64:  return 8u;
        case ATLAS_RNPD_DTYPE_F16:  return 2u;
        case ATLAS_RNPD_DTYPE_BF16: return 2u;
        case ATLAS_RNPD_DTYPE_I32:  return 4u;
        default:                    return 0u;
    }
}

/* Returns 0 on valid frame, negative fail-closed error code otherwise. */
static inline int atlas_rnpd_validate_frame(const AtlasRnpdJunctureFrame* f) {
    if (f == NULL) return -1;
    if (f->magic != ATLAS_RNPD_MAGIC_FRAME) return -2;
    if (f->abi_version != ATLAS_RNPD_ABI_VERSION) return -3;
    if (f->certifies_zero_unknowns != 0u) return -4;
    if (f->toggle_enable > 1u) return -5;
    if (f->m92_mode > (uint8_t)ATLAS_RNPD_M92_BOTH) return -6;
    if (f->domain_id > (uint8_t)ATLAS_RNPD_DOMAIN_BOTANICA_MORPH) return -7;
    if (f->sampler_mode > (uint8_t)ATLAS_RNPD_SAMPLER_FLOW_SDE) return -8;
    if (!isfinite(f->max_range_drift) || f->max_range_drift < 0.0f) return -9;
    if (!isfinite(f->max_barrier_violation) || f->max_barrier_violation < 0.0f) return -10;
    if (!isfinite(f->local_time_l2) || f->local_time_l2 < 0.0f) return -11;
    if (!isfinite(f->toggle_off_max_diff) || f->toggle_off_max_diff < 0.0f) return -12;
    if (f->toggle_enable == 0u && f->toggle_off_max_diff != 0.0f) return -13;
    if (f->toggle_enable == 0u && f->m92_mode != (uint8_t)ATLAS_RNPD_M92_NEITHER) return -14;
    if ((f->flags & ATLAS_RNPD_FLAG_ALLOW_BASE_COMMIT) != 0u) {
        if (f->toggle_enable == 0u ||
            f->m92_mode != (uint8_t)ATLAS_RNPD_M92_GREEDY_ONLY ||
            (f->flags & ATLAS_RNPD_FLAG_IN_M08_BUBBLE) != 0u) {
            return -15;
        }
    }
    if (f->state_dim == 0u || f->range_rank > f->state_dim) return -16;
    if (f->step_total == 0u || f->step_index > f->step_total) return -17;
    if (f->m92_mode == (uint8_t)ATLAS_RNPD_M92_BOTH &&
        (f->flags & ATLAS_RNPD_FLAG_IN_M08_BUBBLE) == 0u) return -18;
    return 0;
}

/* Returns 0 on valid descriptor, negative fail-closed error code otherwise. */
static inline int atlas_rnpd_validate_desc(const AtlasRnpdCuboidDesc* d, uint64_t* out_required_scalars) {
    if (d == NULL) return -1;
    if (d->magic != ATLAS_RNPD_MAGIC_DESC) return -2;
    if (d->abi_version != ATLAS_RNPD_ABI_VERSION) return -3;
    if (d->reserved_u8 != 0u) return -4;
    if (d->domain_id > (uint8_t)ATLAS_RNPD_DOMAIN_BOTANICA_MORPH) return -5;
    uint32_t elem_b = atlas_rnpd_dtype_bytes(d->dtype_id);
    if (elem_b == 0u) return -6;
    if (d->cov_mode > (uint8_t)ATLAS_RNPD_COV_DIAG_ZONE) return -7;
    if ((d->barrier_flags & ~ATLAS_RNPD_BARRIER_KNOWN_MASK) != 0u) return -8;
    if ((d->barrier_flags & ATLAS_RNPD_BARRIER_NG_POP_08_BANNED) != 0u) return -9;
    if ((d->validity_flags & ~ATLAS_RNPD_VALID_KNOWN_MASK) != 0u) return -10;
    if (d->domain_id == (uint8_t)ATLAS_RNPD_DOMAIN_PERSONA_EYE &&
        (d->validity_flags & ATLAS_RNPD_VALID_EYE_SUBCUBOID) == 0u) {
        return -11;
    }
    if (!isfinite(d->wl_min_nm) || !isfinite(d->wl_max_nm) ||
        !isfinite(d->passivity_lo) || !isfinite(d->passivity_hi)) {
        return -12;
    }
    if (d->passivity_lo > d->passivity_hi) return -13;
    if (d->n_elements == 0u || d->state_dim == 0u) return -14;
    if (d->range_rank > d->state_dim) return -15;
    if (d->ndim < 1u || d->ndim > 4u) return -16;
    uint64_t stride = (d->row_stride_elems != 0u) ? (uint64_t)d->row_stride_elems : (uint64_t)d->state_dim;
    if (stride < (uint64_t)d->state_dim) return -17;
    /* Overflow-safe check for ((n_elements - 1) * stride + state_dim) * elem_b <= (1 << 62). */
    uint64_t n_minus_1 = (uint64_t)(d->n_elements - 1u);
    uint64_t max_scalars = ((uint64_t)1ull << 62) / (uint64_t)elem_b;
    if (stride > 0u && n_minus_1 > (max_scalars - (uint64_t)d->state_dim) / stride) {
        return -18;
    }
    uint64_t req = n_minus_1 * stride + (uint64_t)d->state_dim;
    if (d->domain_id == (uint8_t)ATLAS_RNPD_DOMAIN_BOTANICA_LEAF &&
        (d->spectral_bands == 0u || d->ndim != 3u ||
         d->state_dim != (uint32_t)d->spectral_bands * 3u)) return -23;
    if (d->spectral_bands == 0u) {
        if (d->wl_min_nm != 0.0f || d->wl_max_nm != 0.0f) return -19;
    } else {
        if (d->wl_min_nm <= 0.0f || d->wl_max_nm < d->wl_min_nm) return -20;
        if (d->spectral_bands > 1u && d->wl_max_nm <= d->wl_min_nm) return -21;
    }
    if (d->domain_id == (uint8_t)ATLAS_RNPD_DOMAIN_PERSONA_SKIN &&
        d->dtype_id == (uint8_t)ATLAS_RNPD_DTYPE_F32 && d->state_dim == 24u &&
        (d->validity_flags & ATLAS_RNPD_VALID_CONFIDENCE) == 0u) return -22;
    if (out_required_scalars != NULL) {
        *out_required_scalars = req;
    }
    return 0;
}

/* Validates frame, desc, cross-header agreement, and buffer capacity.
 * The caller validates sidecars before asserting has_sidecar_binding. For
 * Persona f32[N,24], compare the contiguous f32[N] confidence copy bytewise
 * with column 23 in sparse vertex order, including the sign of zero.
 * For leaf [N,B,3] verify the actual extents, R/T/A order and B wavelengths. */
static inline int atlas_rnpd_validate_pair(const AtlasRnpdJunctureFrame* f,
                                           const AtlasRnpdCuboidDesc* d,
                                           uint64_t buffer_scalars,
                                           int has_sidecar_binding) {
    uint64_t req = 0u;
    int rc = atlas_rnpd_validate_frame(f);
    if (rc != 0) return rc;
    rc = atlas_rnpd_validate_desc(d, &req);
    if (rc != 0) return rc - 100;
    if (f->domain_id != d->domain_id) return -201;
    if (f->state_dim != d->state_dim) return -202;
    if (f->range_rank != d->range_rank) return -203;
    if (f->seam_break_mask != d->seam_break_mask) return -204;
    if (buffer_scalars < req) return -206;
    if (!has_sidecar_binding) {
        if ((d->validity_flags & (ATLAS_RNPD_VALID_MASK | ATLAS_RNPD_VALID_CONFIDENCE)) != 0u ||
            d->spectral_bands > 0u) {
            return -205;
        }
    }
    if (f->toggle_enable != 0u) {
        if (d->cov_mode == (uint8_t)ATLAS_RNPD_COV_ISOTROPIC_OFF) return -207;
        if ((d->barrier_flags != 0u) != (d->n_barriers != 0u)) return -208;
    }
    return 0;
}

typedef struct AtlasRnpdM92Decision {
    uint8_t  m92_mode;
    uint8_t  in_m08_bubble;
    uint8_t  allow_base_commit;
    uint8_t  reserved0;
    uint32_t next_state_epoch_id;
} AtlasRnpdM92Decision;

/* Exact Q3 fail-closed M92 precedence evaluator (bit-for-bit parity with rnpd/abi.py). */
static inline AtlasRnpdM92Decision atlas_rnpd_apply_m92_policy(uint8_t envelope_ok,
                                                               uint8_t toggle_enable,
                                                               uint8_t absent_cell,
                                                               uint8_t m08_conflict,
                                                               uint8_t nogood_violation,
                                                               uint8_t prev_in_m08_bubble,
                                                               uint32_t prev_state_epoch_id,
                                                               uint8_t paired_epoch_matches,
                                                               uint8_t param_bucket_le_4b,
                                                               uint8_t cec_pass) {
    AtlasRnpdM92Decision out;
    out.reserved0 = 0u;
    out.next_state_epoch_id = prev_state_epoch_id;
    out.in_m08_bubble = (prev_in_m08_bubble != 0u) ? 1u : 0u;
    out.allow_base_commit = 0u;

    if (envelope_ok == 0u) {
        out.m92_mode = (uint8_t)ATLAS_RNPD_M92_NOGOOD_ONLY;
        return out;
    }
    if (toggle_enable == 0u || absent_cell != 0u) {
        out.m92_mode = (uint8_t)ATLAS_RNPD_M92_NEITHER;
        return out;
    }
    if (m08_conflict != 0u) {
        if (prev_in_m08_bubble == 0u) {
            out.next_state_epoch_id = (prev_state_epoch_id == 0xFFFFFFFFu) ? 1u : (prev_state_epoch_id + 1u);
        }
        out.in_m08_bubble = 1u;
        out.m92_mode = (uint8_t)ATLAS_RNPD_M92_BOTH;
        return out;
    }
    if (nogood_violation != 0u) {
        out.m92_mode = (uint8_t)ATLAS_RNPD_M92_NOGOOD_ONLY;
        return out;
    }
    out.m92_mode = (uint8_t)ATLAS_RNPD_M92_GREEDY_ONLY;
    if (prev_in_m08_bubble == 0u && paired_epoch_matches != 0u &&
        param_bucket_le_4b != 0u && cec_pass != 0u) {
        out.allow_base_commit = 1u;
    }
    return out;
}

#ifdef __cplusplus
}
#endif

#endif /* ATLAS_RNPD_JUNCTURE_H */
