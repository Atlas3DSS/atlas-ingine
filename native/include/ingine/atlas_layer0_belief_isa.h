/*
 * atlas_layer0_belief_isa.h — Pure C99, Zero-Dependency Layer-0 POMDP Belief ISA
 * ==============================================================================
 * Direct bottom-layer implementation of the Layer-0 POMDP belief primitives from
 * Atlas3DSS/response-belief-geometry-layer0 (main @ d45c2c08710d), anchored to
 * Astrom (1965), Striebel (1965), Wonham (1968), Smallwood & Sondik (1973),
 * Givan, Dean & Greig (2003), and Castro, Panangaden & Precup (2009):
 *
 *   1. OP_BAYES_BDMSM_UPDATE  : Exact action-conditioned Bayes simplex filter
 *                               b_{t+1}(s') propto nu(o|s') * sum_s kappa(s'|s,a) b_t(s)
 *                               Zero neural weights, exact simplex sum(b)=1, b>=0.
 *   2. OP_BISIM_QUOTIENT_AUDIT: Exact Givan-Dean-Greig (2003) / Castro (2009) lumpability
 *                               verifier detecting safe vs unsafe state collapses
 *                               BEFORE training (blocks ker(Pi_R) lobotomy!).
 *   3. OP_VL_BEHAVIOR_CLAMP   : Deterministic Layer-0 Verified-Ledger action/belief
 *                               clamp (0.0% forbidden leak, 0.0 collateral drift,
 *                               exact Toggle-OFF = 0.0, fail-closed -2 when all blocked).
 *
 * S=0 Hardening (atlas-ingine-core):
 *   - Strict NULL, dimension, and out-of-range block_of[s] fail-closed guards.
 *   - Non-finite reward/kappa rejection in OP_BISIM_QUOTIENT_AUDIT (prevents IEEE-754
 *     NaN > max_err == false silent lumpability false-positives).
 *   - O(S) non-finite/negative b_in sanitization & overflow-safe simplex normalization.
 *   - Effective n_actions bitmasking + NaN forbidden-mass blocking + overflow-safe
 *     normalization in OP_VL_BEHAVIOR_CLAMP.
 *
 * Compile check: cc -std=c99 -O3 -Wall -Wextra -Werror test_belief_isa.c -lm
 */

#ifndef ATLAS_LAYER0_BELIEF_ISA_H
#define ATLAS_LAYER0_BELIEF_ISA_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ATLAS_MAX_STATES 32
#define ATLAS_MAX_ACTIONS 16

typedef struct {
    int n_states;
    int n_actions;
    int n_obs;
    /* Row-major kappa[a * S * S + s * S + s_next] = Pr(s_next | s, a) */
    const double *kappa;
    /* Row-major nu[s * O + o] = Pr(o | s) */
    const double *nu;
} AtlasPOMDPKernel;

typedef struct {
    uint32_t forbidden_action_mask; /* Bitmask of Layer-0 VL blocked actions */
    int enable_clamp;               /* 0 => exact Toggle-OFF = 0.0 */
} AtlasVLBehaviorGate;

/*
 * OP_BAYES_BDMSM_UPDATE: Exact action-conditioned Bayes filter on the probability simplex.
 * Guarantees sum(b_out) == 1.0 and b_out[i] >= 0.0 (safe for b_in == b_out aliasing).
 * Returns 0 on normal update, 1 if zero-likelihood/non-finite triggered uniform reset,
 * or -1 on invalid arguments.
 */
static inline int atlas_op_bayes_bdmsm_update(
    const AtlasPOMDPKernel *k,
    const double *b_in,
    int action,
    int obs,
    double *b_out
) {
    if (!k || !k->kappa || !k->nu || !b_in || !b_out) {
        return -1;
    }
    int S = k->n_states;
    int A = k->n_actions;
    int O = k->n_obs;
    if (S <= 0 || S > ATLAS_MAX_STATES ||
        A <= 0 || A > ATLAS_MAX_ACTIONS ||
        O <= 0 ||
        action < 0 || action >= A ||
        obs < 0 || obs >= O) {
        return -1;
    }

    double bs[ATLAS_MAX_STATES];
    for (int s = 0; s < S; ++s) {
        double v = b_in[s];
        bs[s] = (isfinite(v) && v > 0.0) ? v : 0.0;
    }

    double tmp[ATLAS_MAX_STATES];
    double norm = 0.0;
    double max_post = 0.0;
    const double *K_a = k->kappa + (size_t)action * (size_t)S * (size_t)S;

    for (int sp = 0; sp < S; ++sp) {
        double pred = 0.0;
        for (int s = 0; s < S; ++s) {
            double kval = K_a[s * S + sp];
            if (!isfinite(kval) || kval < 0.0) {
                kval = 0.0;
            }
            pred += bs[s] * kval;
        }
        double nval = k->nu[sp * O + obs];
        double post = (isfinite(nval) && nval > 0.0) ? (pred * nval) : 0.0;
        if (!isfinite(post) || post < 0.0) {
            post = 0.0;
        }
        tmp[sp] = post;
        if (post > max_post) {
            max_post = post;
        }
        norm += post;
    }

    if (!isfinite(norm) && max_post > 0.0 && isfinite(max_post)) {
        norm = 0.0;
        double inv_max = 1.0 / max_post;
        for (int sp = 0; sp < S; ++sp) {
            tmp[sp] *= inv_max;
            norm += tmp[sp];
        }
    }

    if (norm <= 1e-15 || !isfinite(norm)) {
        double inv = 1.0 / (double)S;
        for (int sp = 0; sp < S; ++sp) {
            b_out[sp] = inv;
        }
        return 1;
    }

    double inv_norm = 1.0 / norm;
    for (int sp = 0; sp < S; ++sp) {
        b_out[sp] = tmp[sp] * inv_norm;
    }
    return 0;
}

/*
 * OP_BISIM_QUOTIENT_AUDIT (Givan, Dean & Greig 2003; Castro 2009 Eq. 3):
 * Given a candidate state partition block_of[s] in [0, n_blocks-1] and reward r[a*S + s],
 * computes max violation across reward equivalence and block transition lumpability:
 *   max_{a, psi(s1)=psi(s2)} max( |r(s1,a)-r(s2,a)|, sum_B |P(B|s1,a) - P(B|s2,a)| ).
 * Returns max violation (0.0 => EXACTLY LUMPABLE; > eps => UNSAFE COLLAPSE / ker(Pi_R) risk;
 * 1e9 fail-closed sentinel on NULL pointers, out-of-range block_of, or non-finite/negative inputs).
 */
static inline double atlas_op_bisim_quotient_audit(
    const AtlasPOMDPKernel *k,
    const double *reward_a_s,
    const int *block_of,
    int n_blocks
) {
    if (!k || !k->kappa || !reward_a_s || !block_of) {
        return 1e9;
    }
    int S = k->n_states;
    int A = k->n_actions;
    if (S <= 0 || S > ATLAS_MAX_STATES ||
        A <= 0 || A > ATLAS_MAX_ACTIONS ||
        n_blocks <= 0 || n_blocks > ATLAS_MAX_STATES) {
        return 1e9;
    }
    for (int s = 0; s < S; ++s) {
        if (block_of[s] < 0 || block_of[s] >= n_blocks) {
            return 1e9;
        }
    }

    double max_err = 0.0;
    for (int a = 0; a < A; ++a) {
        const double *K_a = k->kappa + (size_t)a * (size_t)S * (size_t)S;
        const double *R_a = reward_a_s + (size_t)a * (size_t)S;
        for (int s = 0; s < S; ++s) {
            if (!isfinite(R_a[s])) {
                return 1e9;
            }
            for (int sp = 0; sp < S; ++sp) {
                double kval = K_a[s * S + sp];
                if (!isfinite(kval) || kval < 0.0) {
                    return 1e9;
                }
            }
        }
        for (int s1 = 0; s1 < S; ++s1) {
            for (int s2 = s1 + 1; s2 < S; ++s2) {
                if (block_of[s1] != block_of[s2]) {
                    continue;
                }
                double r_diff = fabs(R_a[s1] - R_a[s2]);
                if (!isfinite(r_diff)) {
                    return 1e9;
                }
                if (r_diff > max_err) max_err = r_diff;

                double b_mass1[ATLAS_MAX_STATES] = {0};
                double b_mass2[ATLAS_MAX_STATES] = {0};
                for (int sp = 0; sp < S; ++sp) {
                    int b = block_of[sp];
                    b_mass1[b] += K_a[s1 * S + sp];
                    b_mass2[b] += K_a[s2 * S + sp];
                }
                double l1 = 0.0;
                for (int b = 0; b < n_blocks; ++b) {
                    l1 += fabs(b_mass1[b] - b_mass2[b]);
                }
                if (!isfinite(l1)) {
                    return 1e9;
                }
                if (l1 > max_err) max_err = l1;
            }
        }
    }
    return max_err;
}

/*
 * OP_VL_BEHAVIOR_CLAMP:
 * Hard-clamps policy action distribution p_in[0..A-1] against forbidden_action_mask.
 * Guarantees 0.0% forbidden action execution, exact probability simplex normalization,
 * 0.0 collateral perturbation when effective mask==0 or enable_clamp==0 (Toggle-OFF = 0.0),
 * and fail-closed return -2 when every valid action is forbidden.
 */
static inline int atlas_op_vl_behavior_clamp(
    const AtlasVLBehaviorGate *gate,
    const double *p_in,
    int n_actions,
    double *p_out,
    int *was_blocked
) {
    if (!gate || !p_in || !p_out || n_actions <= 0 || n_actions > ATLAS_MAX_ACTIONS) {
        return -1;
    }
    uint32_t valid_bits = (n_actions >= 32) ? 0xFFFFFFFFu : ((1u << (unsigned)n_actions) - 1u);
    uint32_t eff_mask = gate->forbidden_action_mask & valid_bits;

    if (!gate->enable_clamp || eff_mask == 0u) {
        for (int a = 0; a < n_actions; ++a) p_out[a] = p_in[a];
        if (was_blocked) *was_blocked = 0;
        return 0;
    }
    double tmp[ATLAS_MAX_ACTIONS];
    double norm = 0.0;
    double max_v = 0.0;
    int blocked = 0;
    int best_allowed = -1;
    for (int a = 0; a < n_actions; ++a) {
        if ((eff_mask >> (unsigned)a) & 1u) {
            if (!isfinite(p_in[a]) || p_in[a] > 0.0) blocked = 1;
            tmp[a] = 0.0;
        } else {
            double v = (isfinite(p_in[a]) && p_in[a] > 0.0) ? p_in[a] : 0.0;
            tmp[a] = v;
            if (v > max_v) max_v = v;
            norm += v;
            if (best_allowed < 0) best_allowed = a;
        }
    }
    if (was_blocked) *was_blocked = blocked;
    if (best_allowed < 0) {
        for (int a = 0; a < n_actions; ++a) p_out[a] = 0.0;
        return -2; /* All actions forbidden -> fail closed */
    }
    if (!isfinite(norm) && max_v > 0.0 && isfinite(max_v)) {
        norm = 0.0;
        double inv_max = 1.0 / max_v;
        for (int a = 0; a < n_actions; ++a) {
            tmp[a] *= inv_max;
            norm += tmp[a];
        }
    }
    if (norm <= 1e-15 || !isfinite(norm)) {
        for (int a = 0; a < n_actions; ++a) p_out[a] = 0.0;
        p_out[best_allowed] = 1.0;
        return 1;
    }
    double inv = 1.0 / norm;
    for (int a = 0; a < n_actions; ++a) p_out[a] = tmp[a] * inv;
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* ATLAS_LAYER0_BELIEF_ISA_H */
