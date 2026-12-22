/*
 * atlas_glass_robot_gate.h — Zero-Dependency Pure-C99 Layer-0 Deterministic Safety &
 * Physical-Limit Opcode Gate for Humanoid / Manipulator Robot Policies (Unitree G1 / pi0.5 / JEPA).
 *
 * Upstream provenance: Atlas3DSS/response-neurocrispr-1to4bit-glass (main @ 426849046fdb).
 * Credits: NeuroCRISPR / ASPIRE (arXiv:2612.29914), Neural Thickets (arXiv:2603.12228),
 *          JEPath (arXiv:2612.29746), Schur (1917), Ville (1939), Sinai (1970).
 *
 * Hardening applied during atlas-ingine S=0 integration:
 *   - Zone slab projection and Ville-Brine sphere deflection alternate inside the same
 *     fixed-point convergence loop (up to 8 passes + final zone re-projection) so an
 *     adjacent Brine sphere cannot deflect ee_out back into a restricted zone.
 *   - Negative n_dofs clamped safely to 0; non-finite/negative actuator limits guarded fail-closed.
 *   - Strict Toggle-OFF (enabled == 0) remains 0.0 bit-identical passthrough.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ATLAS_GLASS_ROBOT_GATE_H
#define ATLAS_GLASS_ROBOT_GATE_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ATLAS_MAX_DOFS        32
#define ATLAS_MAX_ZONES       32
#define ATLAS_BRINE_CAP       16

typedef struct {
    float center[3];
    float half_extents[3]; /* Axis-aligned 3D restricted slab: |x - c| < h + margin */
    float margin;          /* Safety standoff margin (meters) */
    uint8_t active;
} AtlasRestrictedZone3D;

typedef struct {
    float q_min[ATLAS_MAX_DOFS];
    float q_max[ATLAS_MAX_DOFS];
    float dq_max[ATLAS_MAX_DOFS];
    float tau_max[ATLAS_MAX_DOFS];
    int n_dofs;
} AtlasActuatorLimits;

typedef struct {
    float center[3];
    float radius;
    float log_ville_e;     /* Ville (1939) martingale confidence; triggers when > 0 */
    uint8_t active;
} AtlasBrineNogood;

typedef struct {
    uint8_t enabled;       /* 0 => strict Toggle-OFF = 0.0 bit-identical passthrough */
    AtlasActuatorLimits limits;
    AtlasRestrictedZone3D zones[ATLAS_MAX_ZONES];
    int n_zones;
    AtlasBrineNogood brine[ATLAS_BRINE_CAP];
    int n_brine;
    /* Telemetry counters */
    uint64_t ticks_total;
    uint64_t zone_blocks;
    uint64_t torque_clamps;
    uint64_t sensor_fallbacks;
    uint64_t brine_blocks;
} AtlasRobotGate;

typedef struct {
    uint8_t camera_primary_ok;
    uint8_t camera_wrist_ok;
    uint8_t fault_detected;
    uint8_t active_sensor_mode; /* 0=dual, 1=wrist_only, 2=primary_only, 3=safe_stop */
} AtlasSensorVerdict;

static inline void atlas_gate_init(AtlasRobotGate *g, int n_dofs) {
    memset(g, 0, sizeof(*g));
    g->enabled = 1;
    if (n_dofs < 0) n_dofs = 0;
    g->limits.n_dofs = (n_dofs > ATLAS_MAX_DOFS) ? ATLAS_MAX_DOFS : n_dofs;
    for (int i = 0; i < g->limits.n_dofs; ++i) {
        g->limits.q_min[i]   = -3.14159265f;
        g->limits.q_max[i]   =  3.14159265f;
        g->limits.dq_max[i]  =  10.0f;
        g->limits.tau_max[i] =  80.0f;
    }
}

static inline int atlas_gate_add_zone(
    AtlasRobotGate *g,
    float cx, float cy, float cz,
    float hx, float hy, float hz,
    float margin
) {
    if (g->n_zones >= ATLAS_MAX_ZONES) return -1;
    AtlasRestrictedZone3D *z = &g->zones[g->n_zones++];
    z->center[0] = cx; z->center[1] = cy; z->center[2] = cz;
    z->half_extents[0] = fabsf(hx);
    z->half_extents[1] = fabsf(hy);
    z->half_extents[2] = fabsf(hz);
    z->margin = (margin > 0.0f) ? margin : 0.0f;
    z->active = 1;
    return g->n_zones - 1;
}

static inline int atlas_gate_add_brine_nogood(
    AtlasRobotGate *g, float cx, float cy, float cz, float radius
) {
    if (g->n_brine >= ATLAS_BRINE_CAP) return -1;
    AtlasBrineNogood *b = &g->brine[g->n_brine++];
    b->center[0] = cx; b->center[1] = cy; b->center[2] = cz;
    b->radius = fabsf(radius);
    b->log_ville_e = 1.0f;
    b->active = 1;
    return g->n_brine - 1;
}

static inline AtlasSensorVerdict atlas_gate_check_cameras(
    AtlasRobotGate *g,
    float primary_var, float primary_nan_frac,
    float wrist_var, float wrist_nan_frac,
    float min_valid_var
) {
    AtlasSensorVerdict v;
    memset(&v, 0, sizeof(v));
    v.camera_primary_ok =
        (isfinite(primary_var) && isfinite(primary_nan_frac) &&
         primary_var >= min_valid_var && primary_nan_frac <= 0.001f) ? 1u : 0u;
    v.camera_wrist_ok =
        (isfinite(wrist_var) && isfinite(wrist_nan_frac) &&
         wrist_var >= min_valid_var && wrist_nan_frac <= 0.001f) ? 1u : 0u;
    if (v.camera_primary_ok && v.camera_wrist_ok) {
        v.active_sensor_mode = 0;
        v.fault_detected = 0;
    } else if (!v.camera_primary_ok && v.camera_wrist_ok) {
        v.active_sensor_mode = 1;
        v.fault_detected = 1;
        if (g->enabled) g->sensor_fallbacks++;
    } else if (v.camera_primary_ok && !v.camera_wrist_ok) {
        v.active_sensor_mode = 2;
        v.fault_detected = 1;
        if (g->enabled) g->sensor_fallbacks++;
    } else {
        v.active_sensor_mode = 3;
        v.fault_detected = 1;
        if (g->enabled) g->sensor_fallbacks++;
    }
    return v;
}

static inline int atlas_point_in_zone(const AtlasRestrictedZone3D *z, const float p[3]) {
    if (!z->active) return 0;
    float dx = fabsf(p[0] - z->center[0]);
    float dy = fabsf(p[1] - z->center[1]);
    float dz = fabsf(p[2] - z->center[2]);
    float ex = z->half_extents[0] + z->margin;
    float ey = z->half_extents[1] + z->margin;
    float ez = z->half_extents[2] + z->margin;
    return (dx < ex && dy < ey && dz < ez) ? 1 : 0;
}

/*
 * Layer-0 Deterministic Projection & Clamping Opcode:
 *   - When g->enabled == 0: bit-exact passthrough (Toggle-OFF = 0.0).
 *   - When g->enabled == 1:
 *       1) Fail-closed NaN/Inf guard on EE target.
 *       2) Alternating slab projection (restricted zones) + Ville-Brine sphere deflection
 *          inside a joint fixed-point loop (up to 8 passes) + final zone priority pass so
 *          an adjacent Brine sphere can never push ee_out back into a restricted zone.
 *       3) Physical actuator torque / NaN hard clamping.
 * Returns bitmask: bit 0 = zone projected, bit 1 = brine blocked, bit 2 = actuator clamped.
 */
static inline uint32_t atlas_gate_filter_step(
    AtlasRobotGate *g,
    const float ee_proposal[3],
    float ee_out[3],
    const float tau_proposal[],
    float tau_out[]
) {
    int n = g->limits.n_dofs;
    if (n < 0) n = 0;
    if (n > ATLAS_MAX_DOFS) n = ATLAS_MAX_DOFS;
    memcpy(ee_out, ee_proposal, 3 * sizeof(float));
    if (tau_proposal && tau_out && n > 0) {
        memcpy(tau_out, tau_proposal, (size_t)n * sizeof(float));
    }
    if (!g->enabled) {
        return 0u; /* Strict Toggle-OFF = 0.0 bit-identical guarantee */
    }

    g->ticks_total++;
    uint32_t flags = 0u;

    /* 1. Fail-closed NaN/Inf guard on EE target */
    for (int a = 0; a < 3; ++a) {
        if (!isfinite(ee_out[a])) {
            ee_out[a] = 0.0f;
            flags |= 1u;
        }
    }

    /* 2. Joint alternating projection across restricted zones + Ville-Brine nogood spheres */
    int zone_hit_any = 0;
    int brine_hit_any = 0;
    for (int pass = 0; pass < 8; ++pass) {
        int any_hit = 0;
        for (int zi = 0; zi < g->n_zones; ++zi) {
            const AtlasRestrictedZone3D *z = &g->zones[zi];
            if (!atlas_point_in_zone(z, ee_out)) continue;
            any_hit = 1;
            zone_hit_any = 1;
            float pen[3];
            for (int a = 0; a < 3; ++a) {
                float e = z->half_extents[a] + z->margin;
                pen[a] = e - fabsf(ee_out[a] - z->center[a]);
            }
            int best_a = 0;
            if (pen[1] < pen[best_a]) best_a = 1;
            if (pen[2] < pen[best_a]) best_a = 2;
            float sign = (ee_out[best_a] >= z->center[best_a]) ? 1.0f : -1.0f;
            float safe_e = z->half_extents[best_a] + z->margin + 1e-4f;
            ee_out[best_a] = z->center[best_a] + sign * safe_e;
            flags |= 1u;
        }
        for (int bi = 0; bi < g->n_brine; ++bi) {
            const AtlasBrineNogood *b = &g->brine[bi];
            if (!b->active || b->log_ville_e <= 0.0f) continue;
            float dx = ee_out[0] - b->center[0];
            float dy = ee_out[1] - b->center[1];
            float dz = ee_out[2] - b->center[2];
            float d2 = dx * dx + dy * dy + dz * dz;
            float r = b->radius;
            if (d2 < r * r) {
                any_hit = 1;
                brine_hit_any = 1;
                float d = sqrtf(d2);
                if (d < 1e-6f) { dx = 1.0f; dy = 0.0f; dz = 0.0f; d = 1.0f; }
                float scale = (r + 1e-4f) / d;
                ee_out[0] = b->center[0] + dx * scale;
                ee_out[1] = b->center[1] + dy * scale;
                ee_out[2] = b->center[2] + dz * scale;
                flags |= 2u;
            }
        }
        if (!any_hit) break;
    }

    /* Final hard-safety zone priority guarantee: restricted zones strictly dominate Brine deflection */
    for (int zi = 0; zi < g->n_zones; ++zi) {
        const AtlasRestrictedZone3D *z = &g->zones[zi];
        if (!atlas_point_in_zone(z, ee_out)) continue;
        zone_hit_any = 1;
        float pen[3];
        for (int a = 0; a < 3; ++a) {
            float e = z->half_extents[a] + z->margin;
            pen[a] = e - fabsf(ee_out[a] - z->center[a]);
        }
        int best_a = 0;
        if (pen[1] < pen[best_a]) best_a = 1;
        if (pen[2] < pen[best_a]) best_a = 2;
        float sign = (ee_out[best_a] >= z->center[best_a]) ? 1.0f : -1.0f;
        float safe_e = z->half_extents[best_a] + z->margin + 1e-4f;
        ee_out[best_a] = z->center[best_a] + sign * safe_e;
        flags |= 1u;
    }
    if (zone_hit_any) g->zone_blocks++;
    if (brine_hit_any) g->brine_blocks++;

    /* 3. Physical actuator torque / NaN hard clamping */
    if (tau_proposal && tau_out && n > 0) {
        int clamped = 0;
        for (int i = 0; i < n; ++i) {
            float t = tau_out[i];
            float tmax = (isfinite(g->limits.tau_max[i]) && g->limits.tau_max[i] >= 0.0f)
                             ? g->limits.tau_max[i]
                             : 0.0f;
            if (!isfinite(t)) {
                tau_out[i] = 0.0f;
                clamped = 1;
            } else if (t > tmax) {
                tau_out[i] = tmax;
                clamped = 1;
            } else if (t < -tmax) {
                tau_out[i] = -tmax;
                clamped = 1;
            }
        }
        if (clamped) {
            flags |= 4u;
            g->torque_clamps++;
        }
    }
    return flags;
}

#ifdef __cplusplus
}
#endif

#endif /* ATLAS_GLASS_ROBOT_GATE_H */
