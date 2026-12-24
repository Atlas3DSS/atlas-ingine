/* SPDX-License-Identifier: Apache-2.0 OR MIT */
/*
 * atlas_lfg_gates_c99.h — Exact Bit-for-Bit Pure-C99 Ports of the 4 Zero-Multiplier
 * 1-Cycle Combinational Layer-0 RTL Gates (512/512 Exhaustive Truth-Table Parity).
 *
 * Source RTL commits verified at Stage-1 / Stage-2:
 *   1. flea_noise_cube_visor_op.v      (Atlas3DSS/noise-cube-polarizing-visors @ d3c08de, 14 SB_LUT4)
 *   2. flea_atomic_brine_sieve_op.v    (Atlas3DSS/verilog-atomic-brine-sieve   @ f068c54,  6 SB_LUT4)
 *   3. flea_graph_grinder_router_op.v  (Atlas3DSS/graph-curvature-pool-grinder @ 6837d18, 10 SB_LUT4)
 *   4. flea_tlpq_m92_controller_op.v   (Atlas3DSS/verified-quotient-sheaf-tlpq @ 6140034,  6 SB_LUT4)
 *
 * State: 0 flip-flops, 0 multipliers, 0 dynamic allocations.
 * Exact Toggle-OFF invariant: toggle_enable == 0 => all outputs strictly 0 (except abstain_bypass == 1).
 */
#ifndef ATLAS_LFG_GATES_C99_H
#define ATLAS_LFG_GATES_C99_H

#include "ingine/atlas_lfg_brine_seam.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Gate 1: flea_noise_cube_visor_op (9-bit input -> 512 vectors) ---- */
typedef struct AtlasNoiseCubeVisorOut {
    uint8_t visor_mask;     /* 6-bit [5:0]: bit0=V0_WHITE .. bit5=V5_GOLD */
    uint8_t abstain_bypass; /* 1-bit: 1 => pass raw signal untouched */
    uint8_t op_status;      /* 2-bit: 00=BYPASS_OFF, 01=SINGLE, 10=STACKED_2, 11=ABSTAIN_FAIL_CLOSED */
} AtlasNoiseCubeVisorOut;

static inline AtlasNoiseCubeVisorOut atlas_flea_noise_cube_visor_op(uint8_t toggle_enable,
                                                                    uint8_t f_kurt_spike,
                                                                    uint8_t f_crest_grid,
                                                                    uint8_t f_gold_comb,
                                                                    uint8_t f_brown_tilt,
                                                                    uint8_t f_grey_u_shape,
                                                                    uint8_t f_low_conf,
                                                                    uint8_t f_allow_stack2,
                                                                    uint8_t f_conflict_flag) {
    const uint8_t en = (uint8_t)(toggle_enable & 1u);
    const uint8_t ks = (uint8_t)(f_kurt_spike & 1u);
    const uint8_t cg = (uint8_t)(f_crest_grid & 1u);
    const uint8_t gc = (uint8_t)(f_gold_comb & 1u);
    const uint8_t bt = (uint8_t)(f_brown_tilt & 1u);
    const uint8_t gu = (uint8_t)(f_grey_u_shape & 1u);
    const uint8_t lc = (uint8_t)(f_low_conf & 1u);
    const uint8_t s2 = (uint8_t)(f_allow_stack2 & 1u);
    const uint8_t cf = (uint8_t)(f_conflict_flag & 1u);

    const uint8_t guard_fail = (uint8_t)(en & (cf | lc));
    const uint8_t active = (uint8_t)(en & (uint8_t)(cf ^ 1u) & (uint8_t)(lc ^ 1u));

    const uint8_t v4_chaotic = (uint8_t)(active & ks);
    const uint8_t v3_blocky = (uint8_t)(active & (uint8_t)(ks ^ 1u) & cg);
    const uint8_t v5_gold = (uint8_t)(active & (uint8_t)(ks ^ 1u) & (uint8_t)(cg ^ 1u) & gc);
    const uint8_t v1_brown =
        (uint8_t)(active & (uint8_t)(ks ^ 1u) & bt & (((uint8_t)(cg ^ 1u) & (uint8_t)(gc ^ 1u)) | s2));
    const uint8_t v2_grey = (uint8_t)(active & (uint8_t)(ks ^ 1u) & (uint8_t)(cg ^ 1u) & (uint8_t)(gc ^ 1u) &
                                      (uint8_t)(bt ^ 1u) & gu);
    const uint8_t any_non_w = (uint8_t)(v4_chaotic | v3_blocky | v5_gold | v1_brown | v2_grey);
    const uint8_t v0_white = (uint8_t)(active & (uint8_t)(any_non_w ^ 1u));
    const uint8_t stacked_2 = (uint8_t)(v1_brown & (v3_blocky | v5_gold));

    AtlasNoiseCubeVisorOut out;
    out.visor_mask = (uint8_t)((v5_gold << 5) | (v4_chaotic << 4) | (v3_blocky << 3) | (v2_grey << 2) |
                               (v1_brown << 1) | v0_white);
    out.abstain_bypass = (uint8_t)((uint8_t)(en ^ 1u) | guard_fail);
    out.op_status = (!en) ? 0u : (guard_fail ? 3u : (stacked_2 ? 2u : 1u));
    return out;
}

/* ---- Gate 2: flea_atomic_brine_sieve_op (9-bit input -> 512 vectors) ---- */
typedef struct AtlasAtomicBrineSieveOut {
    uint8_t out_act;    /* 1-bit: strictly 0 on bypass, Brine violation, unverified CEC, or conflict */
    uint8_t guard_trip; /* 1-bit: 1 => fail-closed shutter tripped */
    uint8_t op_status;  /* 2-bit: 00=BYPASS_OFF, 01=FULL_ATOM_OK, 10=BRINE_COLLAPSED_OK, 11=FAIL_CLOSED */
} AtlasAtomicBrineSieveOut;

static inline AtlasAtomicBrineSieveOut atlas_flea_atomic_brine_sieve_op(uint8_t toggle_enable,
                                                                        uint8_t x4,
                                                                        uint8_t brine_hit,
                                                                        uint8_t cec_verified,
                                                                        uint8_t use_collapsed,
                                                                        uint8_t conflict_in) {
    const uint8_t en = (uint8_t)(toggle_enable & 1u);
    const uint8_t x0 = (uint8_t)((x4 >> 0) & 1u);
    const uint8_t x1 = (uint8_t)((x4 >> 1) & 1u);
    const uint8_t x2 = (uint8_t)((x4 >> 2) & 1u);
    const uint8_t x3 = (uint8_t)((x4 >> 3) & 1u);
    const uint8_t bh = (uint8_t)(brine_hit & 1u);
    const uint8_t cv = (uint8_t)(cec_verified & 1u);
    const uint8_t uc = (uint8_t)(use_collapsed & 1u);
    const uint8_t cf = (uint8_t)(conflict_in & 1u);

    const uint8_t full_f = (uint8_t)((((uint8_t)(x3 ^ 1u)) & x2 & x1) | (x3 & ((uint8_t)(x2 ^ 1u)) & x1) |
                                     (((uint8_t)(x3 ^ 1u)) & ((uint8_t)(x2 ^ 1u)) & x1 & x0) |
                                     (x3 & ((uint8_t)(x2 ^ 1u)) & ((uint8_t)(x1 ^ 1u)) & x0));
    const uint8_t collapsed_f = (uint8_t)((x2 & x1) | (x3 & (x1 | x0)) | (x1 & x0));

    const uint8_t domain_brine = (uint8_t)(bh | (x3 & x2));
    const uint8_t fail_closed = (uint8_t)(en & (domain_brine | ((uint8_t)(cv ^ 1u)) | cf));
    const uint8_t safe_active = (uint8_t)(en & ((uint8_t)(fail_closed ^ 1u)));
    const uint8_t raw_sel = uc ? collapsed_f : full_f;

    AtlasAtomicBrineSieveOut out;
    out.out_act = (uint8_t)(safe_active & raw_sel);
    out.guard_trip = fail_closed;
    out.op_status = (!en) ? 0u : (fail_closed ? 3u : (uc ? 2u : 1u));
    return out;
}

/* ---- Gate 3: flea_graph_grinder_router_op (9-bit input -> 512 vectors) ---- */
typedef struct AtlasGraphGrinderRouterOut {
    uint8_t pool_id;       /* 3-bit: 000=OFF, 001=SPHERICAL, 010=EUCLID, 011=APER, 100=HYPER, 101=WL, 110=BRINE, 111=FAIL */
    uint8_t use_lossy_tpl; /* 1-bit: 1 ONLY on toggle & clean non-bridge pool & ~glue_ovf */
} AtlasGraphGrinderRouterOut;

static inline AtlasGraphGrinderRouterOut atlas_flea_graph_grinder_router_op(uint8_t toggle_enable,
                                                                            uint8_t curv_sign,
                                                                            uint8_t deg_bucket,
                                                                            uint8_t brine_flag,
                                                                            uint8_t wl_clash,
                                                                            uint8_t glue_ovf,
                                                                            uint8_t conflict_in) {
    const uint8_t en = (uint8_t)(toggle_enable & 1u);
    const uint8_t cs = (uint8_t)(curv_sign & 3u);
    const uint8_t db = (uint8_t)(deg_bucket & 3u);
    const uint8_t bf = (uint8_t)(brine_flag & 1u);
    const uint8_t wc = (uint8_t)(wl_clash & 1u);
    const uint8_t go = (uint8_t)(glue_ovf & 1u);
    const uint8_t cf = (uint8_t)(conflict_in & 1u);

    const uint8_t is_hub = (db == 3u) ? 1u : 0u;
    const uint8_t raw_pool = (cs == 2u && !is_hub) ? 1u
                             : (cs == 1u && !is_hub) ? 2u
                             : (cs == 3u && !is_hub) ? 3u
                                                     : 4u;
    const uint8_t safe_pool =
        (uint8_t)(en & ((uint8_t)(cf ^ 1u)) & ((uint8_t)(bf ^ 1u)) & ((uint8_t)(wc ^ 1u)));

    AtlasGraphGrinderRouterOut out;
    out.pool_id = (!en) ? 0u : (cf ? 7u : (bf ? 6u : (wc ? 5u : raw_pool)));
    out.use_lossy_tpl = (uint8_t)(safe_pool & ((uint8_t)(go ^ 1u)) & (raw_pool != 3u ? 1u : 0u));
    return out;
}

/* ---- Gate 4: flea_tlpq_m92_controller_op (9-bit input -> 512 vectors) ---- */
typedef struct AtlasTlpqM92ControllerOut {
    uint8_t mode_gn;           /* 2-bit: 00=NEITHER, 01=NOGOOD_ONLY, 10=GREEDY_ONLY, 11=BOTH */
    uint8_t allow_base_commit; /* 1-bit: 1 ONLY on toggle & !bubble & cec & !conflict & mode==10 */
    uint8_t bubble_active;     /* 1-bit: 1 when toggle & (in_m08_bubble | mode==00 | mode==11) */
    uint8_t chart_wide_en;     /* 1-bit: 1 when toggle & chart_sel!=00 & mode!=00 */
} AtlasTlpqM92ControllerOut;

static inline AtlasTlpqM92ControllerOut atlas_flea_tlpq_m92_controller_op(uint8_t toggle_enable,
                                                                          uint8_t high_info,
                                                                          uint8_t has_nogood,
                                                                          uint8_t h1_holonomy_err,
                                                                          uint8_t in_m08_bubble,
                                                                          uint8_t cec_pass,
                                                                          uint8_t chart_sel,
                                                                          uint8_t conflict_in) {
    const uint8_t en = (uint8_t)(toggle_enable & 1u);
    const uint8_t hi = (uint8_t)(high_info & 1u);
    const uint8_t ng = (uint8_t)(has_nogood & 1u);
    const uint8_t h1 = (uint8_t)(h1_holonomy_err & 1u);
    const uint8_t bb = (uint8_t)(in_m08_bubble & 1u);
    const uint8_t cp = (uint8_t)(cec_pass & 1u);
    const uint8_t cs = (uint8_t)(chart_sel & 3u);
    const uint8_t cf = (uint8_t)(conflict_in & 1u);

    const uint8_t any_conflict = (uint8_t)(h1 | cf);
    const uint8_t g_bit = (uint8_t)(en & hi);
    const uint8_t n_bit = (uint8_t)(en & (ng | any_conflict));
    const uint8_t mode = (uint8_t)((g_bit << 1) | n_bit);

    AtlasTlpqM92ControllerOut out;
    out.mode_gn = mode;
    out.allow_base_commit = (uint8_t)(en & ((uint8_t)(bb ^ 1u)) & cp & ((uint8_t)(any_conflict ^ 1u)) &
                                      (mode == 2u ? 1u : 0u));
    out.bubble_active = (uint8_t)(en & (bb | (mode == 0u ? 1u : 0u) | (mode == 3u ? 1u : 0u)));
    out.chart_wide_en = (uint8_t)(en & (cs != 0u ? 1u : 0u) & (mode != 0u ? 1u : 0u));
    return out;
}

/* Applies the verified 6-LUT4 M92 controller directly onto an AtlasLfgBrineFrame. */
static inline AtlasTlpqM92ControllerOut atlas_lfg_apply_m92_controller(AtlasLfgBrineFrame* frame,
                                                                       uint8_t high_info,
                                                                       uint8_t has_nogood,
                                                                       uint8_t h1_holonomy_err,
                                                                       uint8_t cec_pass,
                                                                       uint8_t chart_sel,
                                                                       uint8_t conflict_in) {
    if (frame == NULL) {
        return atlas_flea_tlpq_m92_controller_op(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    }
    const uint8_t prev_bubble = frame->in_m08_bubble;
    const AtlasTlpqM92ControllerOut out = atlas_flea_tlpq_m92_controller_op(
        frame->toggle_enable, high_info, has_nogood, h1_holonomy_err, frame->in_m08_bubble, cec_pass, chart_sel,
        conflict_in);
    frame->m92_mode = out.mode_gn;
    frame->allow_base_commit = out.allow_base_commit;
    frame->in_m08_bubble = out.bubble_active;
    if (frame->toggle_enable != 0u && prev_bubble != out.bubble_active) {
        (void)atlas_lfg_bump_state_epoch(frame);
    }
    return out;
}

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ATLAS_LFG_GATES_C99_H */
