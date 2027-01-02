/* SPDX-License-Identifier: Apache-2.0 OR MIT */
/*
 * atlas_lfg_brine_seam.h — Pure-C99/C11/C++20 Unified LFG Flip-On & Ephemeral
 * Brine Seam ABI + Dynamic (t, l, p, q) Moving-Knee Table (atlas_lfg_brine_seam/v1).
 *
 * Clean-room dual-licensed (Apache-2.0 OR MIT) so identical verified C99/C++20
 * atomics serve both Atlas3DSS/atlas-ingine and Atlas3DSS/project-maya.
 *
 * Hard invariants:
 *   1. Exact ABI sizes verified at compile time:
 *        sizeof(AtlasLfgBrineFrame)    == 64 (64B cache-line aligned)
 *        sizeof(AtlasDynamicKneeKey)   == 16
 *        sizeof(AtlasDynamicKneeEntry) == 32
 *   2. Strict default-OFF reversibility: toggle_enable == 0 executes unmodified
 *      base path with 0.0 KLD / 0-ULP logit parity.
 *   3. Safety boundary: weight/activation interventions strictly <= 4B
 *      (model_param_bucket <= ATLAS_PARAM_BUCKET_LE_4B); >= 27B frozen.
 *   4. Permanent fail-closed Brine ban bitmask covering NG-POP-01..10 plus
 *      PokerMask, Vol-LR, OP_ROLL@Aux000, and zero-shot DuoAttention.
 *   5. Zero dynamic allocation, zero external API calls, zero pickle.
 */
#ifndef ATLAS_LFG_BRINE_SEAM_H
#define ATLAS_LFG_BRINE_SEAM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ATLAS_LFG_BRINE_ABI_VERSION 1u
#define ATLAS_DYNAMIC_KNEE_TABLE_VERSION 1u
#define ATLAS_DYNAMIC_KNEE_MAX_OVERRIDES 64u
#define ATLAS_LFG_MAX_RETRIES_CEILING 4u

/* Portable 64-byte cache-line alignment macro for C99/C11/C++11+. */
#if defined(__cplusplus)
#define ATLAS_ALIGNAS_64 alignas(64)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define ATLAS_ALIGNAS_64 _Alignas(64)
#elif defined(__GNUC__) || defined(__clang__)
#define ATLAS_ALIGNAS_64 __attribute__((aligned(64)))
#elif defined(_MSC_VER)
#define ATLAS_ALIGNAS_64 __declspec(align(64))
#else
#define ATLAS_ALIGNAS_64
#endif

/* Portable compile-time assertion for C99, C11, and C++11+. */
#if defined(__cplusplus)
#define ATLAS_STATIC_ASSERT(cond, name) static_assert((cond), #name)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define ATLAS_STATIC_ASSERT(cond, name) _Static_assert((cond), #name)
#else
#define ATLAS_STATIC_ASSERT(cond, name) typedef char atlas_static_assert_##name[(cond) ? 1 : -1]
#endif

/* Belnap M92 2-bit epistemic control state (mirrors flea_tlpq_m92_controller_op.v). */
typedef enum AtlasM92Mode {
    ATLAS_M92_NEITHER     = 0u, /* 00: blind-spot / OOV / Toggle-OFF -> abstain, 0 edits */
    ATLAS_M92_NOGOOD_ONLY = 1u, /* 01: Brine/AC-3/glare witness -> prune/reject */
    ATLAS_M92_GREEDY_ONLY = 2u, /* 10: verified VL support, 0 conflicts -> fast commit */
    ATLAS_M92_BOTH        = 3u  /* 11: conflict or greedy-vs-nogood -> isolate in M08 bubble */
} AtlasM92Mode;

/* Model parameter-scale safety bucket (interventions strictly <= 4B). */
typedef enum AtlasParamBucket {
    ATLAS_PARAM_BUCKET_LE_1B  = 0u,
    ATLAS_PARAM_BUCKET_LE_4B  = 1u,
    ATLAS_PARAM_BUCKET_LE_9B  = 2u,
    ATLAS_PARAM_BUCKET_GE_27B = 3u
} AtlasParamBucket;

/* Context / decode horizon bucket `t` for (t, l, p, q) dynamic knees. */
typedef enum AtlasContextBand {
    ATLAS_CTX_BAND_SHORT  = 0u, /* <= 2,048 tokens */
    ATLAS_CTX_BAND_MEDIUM = 1u, /* 2,049 .. 8,192 tokens */
    ATLAS_CTX_BAND_LONG   = 2u, /* 8,193 .. 65,536 tokens */
    ATLAS_CTX_BAND_ULTRA  = 3u  /* > 65,536 tokens (up to 2M+) */
} AtlasContextBand;

/* Hardware architecture profile `p` for (t, l, p, q) dynamic knees. */
typedef enum AtlasHwArchId {
    ATLAS_HW_CPU_GENERIC = 0u,
    ATLAS_HW_CPU_AVX2    = 1u,
    ATLAS_HW_CUDA_SM70   = 2u, /* Tesla V100 */
    ATLAS_HW_CUDA_SM86   = 3u, /* RTX 3090 */
    ATLAS_HW_CUDA_SM89   = 4u, /* RTX 4090 */
    ATLAS_HW_CUDA_SM120  = 5u, /* RTX PRO 6000 Blackwell */
    ATLAS_HW_HIP_ROCM    = 6u,
    ATLAS_HW_SYCL_XPU    = 7u
} AtlasHwArchId;

/* Quantization / weight regime `q` for (t, l, p, q) dynamic knees. */
typedef enum AtlasQuantRegime {
    ATLAS_QUANT_BF16     = 0u,
    ATLAS_QUANT_FP8      = 1u,
    ATLAS_QUANT_NVFP4    = 2u,
    ATLAS_QUANT_3BPW_PTQ = 3u,
    ATLAS_QUANT_3BPW_QAT = 4u,
    ATLAS_QUANT_KVARN_3B = 5u
} AtlasQuantRegime;

/* Model architecture family for (t, l, p, q) dynamic knees. */
typedef enum AtlasModelFamilyId {
    ATLAS_FAMILY_DENSE_GQA       = 0u,
    ATLAS_FAMILY_HYBRID_GDN_3TO1 = 1u, /* Qwen3.5 / Qwen3.8 / Qwen4 */
    ATLAS_FAMILY_SW_GLOBAL_5TO1  = 2u, /* Gemma-4-E4B */
    ATLAS_FAMILY_MOE_SPARSE      = 3u  /* Inkling / Qwen4-MoE / DeepSeek */
} AtlasModelFamilyId;

/* Permanent fail-closed Brine ban bitmask bits (LFG-v1 + LFG-v2 + W10-24D/25/26B + A3.1). */
#define ATLAS_BRINE_BIT_LFG_01           (1ull << 0)
#define ATLAS_BRINE_BIT_LFG_02           (1ull << 1)
#define ATLAS_BRINE_BIT_LFG_03           (1ull << 2)
#define ATLAS_BRINE_BIT_LFG_04           (1ull << 3)
#define ATLAS_BRINE_BIT_LFG_05           (1ull << 4)
#define ATLAS_BRINE_BIT_LFG_06           (1ull << 5)
#define ATLAS_BRINE_BIT_LFG_07           (1ull << 6)
#define ATLAS_BRINE_BIT_NG_POP_01        (1ull << 8)  /* 0xFE escape pre-BPE */
#define ATLAS_BRINE_BIT_NG_POP_02        (1ull << 9)  /* high-LR B=1 / hot-LR duty cycle */
#define ATLAS_BRINE_BIT_NG_POP_03        (1ull << 10) /* L=2048 B=1 compact trunk */
#define ATLAS_BRINE_BIT_NG_POP_04        (1ull << 11) /* >=32.5M dense trunk MDL rent */
#define ATLAS_BRINE_BIT_NG_POP_05        (1ull << 12) /* DINOv3 [CLS] future anchor / phase-avg SO(2) */
#define ATLAS_BRINE_BIT_NG_POP_06        (1ull << 13) /* naive x[0]=-x[0] Nomad bounce */
#define ATLAS_BRINE_BIT_NG_POP_07        (1ull << 14) /* surprise-gated online SGD / Dicke LR spikes */
#define ATLAS_BRINE_BIT_NG_POP_08        (1ull << 15) /* fixed r<=0.20 12D spheres */
#define ATLAS_BRINE_BIT_NG_POP_09        (1ull << 16) /* no-RoPE constant-pause SPS Pred Tower */
#define ATLAS_BRINE_BIT_NG_POP_10        (1ull << 17) /* unpeeled multi-leaf k>1 carry */
#define ATLAS_BRINE_BIT_POKERMASK        (1ull << 18) /* W10-24D dead-card bitmap header */
#define ATLAS_BRINE_BIT_VOL_LR           (1ull << 19) /* W10-25 myopic 3-bit per-block LR picker */
#define ATLAS_BRINE_BIT_OP_ROLL_AUX000   (1ull << 20) /* W10-26B OP_ROLL under pass1_aux==0 */
#define ATLAS_BRINE_BIT_DUOATTENTION     (1ull << 21) /* A3.1 zero-shot DuoAttention on 3:1 hybrid */

#define ATLAS_BRINE_MASK_V1_MANDATORY \
    (ATLAS_BRINE_BIT_LFG_01 | ATLAS_BRINE_BIT_LFG_02 | ATLAS_BRINE_BIT_LFG_03 | ATLAS_BRINE_BIT_LFG_04 | \
     ATLAS_BRINE_BIT_LFG_05 | ATLAS_BRINE_BIT_LFG_06 | ATLAS_BRINE_BIT_LFG_07)

#define ATLAS_BRINE_MASK_V2_MANDATORY \
    (ATLAS_BRINE_MASK_V1_MANDATORY | \
     ATLAS_BRINE_BIT_NG_POP_01 | ATLAS_BRINE_BIT_NG_POP_02 | ATLAS_BRINE_BIT_NG_POP_03 | \
     ATLAS_BRINE_BIT_NG_POP_04 | ATLAS_BRINE_BIT_NG_POP_05 | ATLAS_BRINE_BIT_NG_POP_06 | \
     ATLAS_BRINE_BIT_NG_POP_07 | ATLAS_BRINE_BIT_NG_POP_08 | ATLAS_BRINE_BIT_NG_POP_09 | \
     ATLAS_BRINE_BIT_NG_POP_10 | ATLAS_BRINE_BIT_POKERMASK | ATLAS_BRINE_BIT_VOL_LR | \
     ATLAS_BRINE_BIT_OP_ROLL_AUX000 | ATLAS_BRINE_BIT_DUOATTENTION)

/* Reserved integration port flags inside AtlasLfgBrineFrame.active_port_flags. */
#define ATLAS_PORT_INT001_BESTFIT     (1u << 0)
#define ATLAS_PORT_INT002_GDN_VILLE   (1u << 1)
#define ATLAS_PORT_INT003_RETE_SCHMIT (1u << 2)
#define ATLAS_PORT_INT004_SLAB_NOMAD  (1u << 3)
#define ATLAS_PORT_INT005_RK_SPS      (1u << 4)
#define ATLAS_PORT_INT006_OPTICS_SSK  (1u << 5)
#define ATLAS_PORT_RTL4_GATES         (1u << 6)
#define ATLAS_PORT_L3_SWA128          (1u << 7)
#define ATLAS_PORT_OMNI_AITK          (1u << 8)
#ifndef ATLAS_PORT_RNPD_ENGINE
#define ATLAS_PORT_RNPD_ENGINE        (1u << 9)
#endif
#ifndef ATLAS_PORT_PERSONA_CUBOIDS
#define ATLAS_PORT_PERSONA_CUBOIDS    (1u << 10)
#endif
#ifndef ATLAS_PORT_BOTANICA_CUBOIDS
#define ATLAS_PORT_BOTANICA_CUBOIDS   (1u << 11)
#endif

/* Unified 1-bit reversible Ephemeral Brine control frame (EXACT 64B, 64B cache-line aligned). */
typedef struct AtlasLfgBrineFrame {
    ATLAS_ALIGNAS_64 uint32_t abi_version; /* 0..3:   1 = atlas_lfg_brine_seam/v1 */
    uint8_t  toggle_enable;      /* 4:      0 => STRICT Toggle-OFF = 0.0 unmodified bypass */
    uint8_t  m92_mode;           /* 5:      AtlasM92Mode (2-bit: 00/01/10/11) */
    uint8_t  in_m08_bubble;      /* 6:      1 => isolated counterfactual fiber; base commit FORBIDDEN */
    uint8_t  allow_base_commit;  /* 7:      1 ONLY when toggle & !bubble & cec_pass & mode==10 */
    uint32_t model_param_bucket; /* 8..11:  AtlasParamBucket (weight edits banned if >= 2) */
    uint32_t state_epoch_id;     /* 12..15: Monotonic GDN/KV epoch fence (W11-02B) */
    uint64_t active_leaf_sha64;  /* 16..23: 0 => peeled/base only (NG-POP-10: max k=1 leaf) */
    uint64_t active_brine_mask;  /* 24..31: Active fail-closed nogood ban mask */
    uint32_t r_to_w_regressions; /* 32..35: Live runtime counter (never hardcoded literal) */
    uint32_t r_to_w_prevented;   /* 36..39: Monotonic M49 rejections preserving incumbent */
    uint32_t w_to_r_commits;     /* 40..43: Verified monotonic upgrades */
    uint32_t knee_table_ver;     /* 44..47: Active AtlasDynamicKneeTable schema version */
    uint64_t ledger_head_sha64;  /* 48..55: Active SQLite Verified Ledger Merkle head prefix */
    uint32_t active_port_flags;  /* 56..59: Active reserved integration ports (ATLAS_PORT_*) */
    uint32_t reserved0;          /* 60..63: Must be 0 in v1 */
} AtlasLfgBrineFrame;

/* Dynamic (t, l, p, q) moving-knee lookup key (EXACT 16B). */
typedef struct AtlasDynamicKneeKey {
    uint32_t t_context_band;    /* 0..3:   AtlasContextBand */
    uint16_t l_layer_norm_q8;   /* 4..5:   Normalized depth floor(255 * layer / n_layers) */
    uint16_t p_hw_arch_id;      /* 6..7:   AtlasHwArchId */
    uint16_t q_quant_regime;    /* 8..9:   AtlasQuantRegime */
    uint16_t model_family_id;   /* 10..11: AtlasModelFamilyId */
    uint32_t model_hidden_size; /* 12..15: Model hidden dim H (replaces hardcoded H < 2048) */
} AtlasDynamicKneeKey;

/* Resolved operating knee returned by Bucket-B relational table (EXACT 32B). */
typedef struct AtlasDynamicKneeEntry {
    uint8_t  valid;               /* 0:      0 => fail-closed safe base fallback */
    uint8_t  mlp_only_3bpw;       /* 1:      Replaces hardcoded H < 2048 -> mlp_only branch */
    uint8_t  fused_gemv_max_m;    /* 2:      Replaces static SM120=6 / SM86=4 cap */
    uint8_t  allow_skip_ffn;      /* 3:      Normalized depth lock (replaces hardcoded [2..5]) */
    uint8_t  kvarn_sink_tokens;   /* 4:      Default 8, tunable by (t, model_family) */
    uint8_t  kvarn_recent_tokens; /* 5:      Default 64, tunable by (t, model_family) */
    uint8_t  k_draft_cap;         /* 6:      Dynamic Ville prose clamp ceiling (0 on open prose) */
    uint8_t  schmitt_state;       /* 7:      2D Schmitt deadband state (0=OFF, 1=HOLD, 2=ACTIVE) */
    float    skip_maxp_thresh;    /* 8..11:  Replaces hardcoded 0.70 / 0.85 */
    float    imply_ent_thresh;    /* 12..15: Replaces hardcoded 5.60 / 6.00 */
    uint16_t thermal_q_tail;      /* 16..17: Replaces hardcoded q_tail=24 vs 256 */
    uint16_t thermal_top_k;       /* 18..19: Replaces hardcoded rehydrate_top_k=8 */
    float    min_idf_ratio;       /* 20..23: Replaces hardcoded 0.45 */
    float    rlg_z4_max;          /* 24..27: Replaces hardcoded 25.0 */
    uint16_t max_retries;         /* 28..29: Replaces hardcoded kLfgDefaultMaxRetries=2 */
    uint16_t reserved_u16;        /* 30..31: Must be 0 in v1 */
} AtlasDynamicKneeEntry;

ATLAS_STATIC_ASSERT(sizeof(AtlasLfgBrineFrame) == 64u, atlas_lfg_brine_frame_must_be_64_bytes);
ATLAS_STATIC_ASSERT(sizeof(AtlasDynamicKneeKey) == 16u, atlas_dynamic_knee_key_must_be_16_bytes);
ATLAS_STATIC_ASSERT(sizeof(AtlasDynamicKneeEntry) == 32u, atlas_dynamic_knee_entry_must_be_32_bytes);

/* Wildcard sentinel for read-only override rows inside AtlasDynamicKneeTable. */
#define ATLAS_KNEE_WILDCARD_U16 0xFFFFu
#define ATLAS_KNEE_WILDCARD_U32 0xFFFFFFFFu

typedef struct AtlasDynamicKneeRule {
    AtlasDynamicKneeKey   match;
    AtlasDynamicKneeEntry value;
} AtlasDynamicKneeRule;

typedef struct AtlasDynamicKneeTable {
    uint32_t             version;
    uint32_t             rule_count;
    AtlasDynamicKneeRule rules[ATLAS_DYNAMIC_KNEE_MAX_OVERRIDES];
} AtlasDynamicKneeTable;

/* Initializes a strict Toggle-OFF frame (toggle_enable=0, mandatory v2 Brine bans armed). */
static inline AtlasLfgBrineFrame atlas_lfg_brine_frame_init_off(uint32_t model_param_bucket) {
    AtlasLfgBrineFrame f;
    f.abi_version = ATLAS_LFG_BRINE_ABI_VERSION;
    f.toggle_enable = 0u;
    f.m92_mode = (uint8_t)ATLAS_M92_NEITHER;
    f.in_m08_bubble = 0u;
    f.allow_base_commit = 0u;
    f.model_param_bucket = model_param_bucket;
    f.state_epoch_id = 0u;
    f.active_leaf_sha64 = 0ull;
    f.active_brine_mask = ATLAS_BRINE_MASK_V2_MANDATORY;
    f.r_to_w_regressions = 0u;
    f.r_to_w_prevented = 0u;
    f.w_to_r_commits = 0u;
    f.knee_table_ver = ATLAS_DYNAMIC_KNEE_TABLE_VERSION;
    f.ledger_head_sha64 = 0ull;
    f.active_port_flags = 0u;
    f.reserved0 = 0u;
    return f;
}

/* Returns 1 iff weight/activation interventions are permitted (strictly toggle ON AND <= 4B). */
static inline int atlas_lfg_can_edit_weights(const AtlasLfgBrineFrame* frame) {
    if (frame == NULL) return 0;
    return (frame->toggle_enable != 0u) &&
           (frame->model_param_bucket <= (uint32_t)ATLAS_PARAM_BUCKET_LE_4B) &&
           (frame->abi_version == ATLAS_LFG_BRINE_ABI_VERSION);
}

/* Returns 1 iff requested_feature_bits collides with any active fail-closed Brine ban bit. */
static inline int atlas_lfg_brine_mask_has_violation(const AtlasLfgBrineFrame* frame,
                                                     uint64_t requested_feature_bits) {
    const uint64_t armed = (frame != NULL) ? (frame->active_brine_mask | ATLAS_BRINE_MASK_V2_MANDATORY)
                                           : ATLAS_BRINE_MASK_V2_MANDATORY;
    return (requested_feature_bits & armed) != 0ull;
}

/* Advances monotonic GDN/KV state epoch fence on every leaf swap or M08 bubble entry/exit (W11-02B). */
static inline uint32_t atlas_lfg_bump_state_epoch(AtlasLfgBrineFrame* frame) {
    if (frame == NULL) return 0u;
    frame->state_epoch_id += 1u;
    if (frame->state_epoch_id == 0u) frame->state_epoch_id = 1u;
    return frame->state_epoch_id;
}

/* Returns 1 iff cached GDN/KV state matches the active epoch (0 => must rollback/invalidate before verify). */
static inline int atlas_lfg_state_epoch_matches(const AtlasLfgBrineFrame* frame, uint32_t cached_epoch_id) {
    if (frame == NULL) return 0;
    return frame->state_epoch_id == cached_epoch_id;
}

/* Initializes an empty read-only Bucket-B override table. */
static inline void atlas_dynamic_knee_table_init(AtlasDynamicKneeTable* tbl) {
    if (tbl == NULL) return;
    tbl->version = ATLAS_DYNAMIC_KNEE_TABLE_VERSION;
    tbl->rule_count = 0u;
}

/* Appends a deterministic override rule (returns 1 on success, 0 if full or invalid). */
static inline int atlas_dynamic_knee_table_add_rule(AtlasDynamicKneeTable* tbl,
                                                    const AtlasDynamicKneeKey* match,
                                                    const AtlasDynamicKneeEntry* value) {
    if (tbl == NULL || match == NULL || value == NULL) return 0;
    if (tbl->rule_count >= ATLAS_DYNAMIC_KNEE_MAX_OVERRIDES) return 0;
    if (value->max_retries > ATLAS_LFG_MAX_RETRIES_CEILING) return 0;
    tbl->rules[tbl->rule_count].match = *match;
    tbl->rules[tbl->rule_count].value = *value;
    tbl->rules[tbl->rule_count].value.valid = 1u;
    tbl->rules[tbl->rule_count].value.reserved_u16 = 0u;
    tbl->rule_count += 1u;
    return 1;
}

static inline int atlas_knee_key_matches_rule(const AtlasDynamicKneeKey* q, const AtlasDynamicKneeKey* r) {
    if (r->t_context_band != ATLAS_KNEE_WILDCARD_U32 && r->t_context_band != q->t_context_band) return 0;
    if (r->l_layer_norm_q8 != ATLAS_KNEE_WILDCARD_U16 && r->l_layer_norm_q8 != q->l_layer_norm_q8) return 0;
    if (r->p_hw_arch_id != ATLAS_KNEE_WILDCARD_U16 && r->p_hw_arch_id != q->p_hw_arch_id) return 0;
    if (r->q_quant_regime != ATLAS_KNEE_WILDCARD_U16 && r->q_quant_regime != q->q_quant_regime) return 0;
    if (r->model_family_id != ATLAS_KNEE_WILDCARD_U16 && r->model_family_id != q->model_family_id) return 0;
    if (r->model_hidden_size != ATLAS_KNEE_WILDCARD_U32 && r->model_hidden_size != q->model_hidden_size) return 0;
    return 1;
}

/*
 * Built-in Bucket-B (t, l, p, q) relational knee resolver replacing all 20 frozen static constants
 * catalogued in Stage-1 (STAGE1_ATOMIC_DECOMPOSITION_REPORT.md sec 3).
 *
 * When `override_table != NULL`, the last matching rule in `override_table` takes precedence;
 * otherwise deterministic silicon-calibrated Bucket-B defaults apply with zero ML and zero heap.
 */
static inline AtlasDynamicKneeEntry atlas_dynamic_knee_lookup(const AtlasDynamicKneeKey* key,
                                                              const AtlasDynamicKneeTable* override_table) {
    AtlasDynamicKneeEntry e;
    e.valid = 0u;
    e.mlp_only_3bpw = 0u;
    e.fused_gemv_max_m = 4u;
    e.allow_skip_ffn = 0u;
    e.kvarn_sink_tokens = 8u;
    e.kvarn_recent_tokens = 64u;
    e.k_draft_cap = 8u;
    e.schmitt_state = 0u;
    e.skip_maxp_thresh = 0.75f;
    e.imply_ent_thresh = 5.80f;
    e.thermal_q_tail = 256u;
    e.thermal_top_k = 8u;
    e.min_idf_ratio = 0.45f;
    e.rlg_z4_max = 25.0f;
    e.max_retries = 2u;
    e.reserved_u16 = 0u;

    if (key == NULL) return e;

    /* 1. Narrow-hidden 3bpw PTQ guard (replaces hardcoded H < 2048 in qwen38_dense_gpu.cu:6513). */
    e.mlp_only_3bpw =
        ((key->model_hidden_size > 0u) && (key->model_hidden_size < 2048u) &&
         (key->q_quant_regime == (uint16_t)ATLAS_QUANT_3BPW_PTQ))
            ? 1u
            : 0u;

    /* 2. Hardware-profiled fused GEMV M-cap and collar thresholds (replaces SM120/SM86/SM70 constants). */
    switch ((AtlasHwArchId)key->p_hw_arch_id) {
        case ATLAS_HW_CUDA_SM120:
            e.fused_gemv_max_m = 6u;
            e.skip_maxp_thresh = 0.70f;
            e.imply_ent_thresh = 5.60f;
            break;
        case ATLAS_HW_CUDA_SM89:
            e.fused_gemv_max_m = 6u;
            e.skip_maxp_thresh = 0.72f;
            e.imply_ent_thresh = 5.70f;
            break;
        case ATLAS_HW_CUDA_SM86:
            e.fused_gemv_max_m = 4u;
            e.skip_maxp_thresh = 0.75f;
            e.imply_ent_thresh = 5.80f;
            break;
        case ATLAS_HW_CUDA_SM70:
            e.fused_gemv_max_m = 2u;
            e.skip_maxp_thresh = 0.85f;
            e.imply_ent_thresh = 6.00f;
            break;
        default:
            e.fused_gemv_max_m = 1u;
            e.skip_maxp_thresh = 0.85f;
            e.imply_ent_thresh = 6.00f;
            break;
    }

    /* 3. Normalized middle-layer FFN-skip band [25%..69%] (maps [2..5] on 8L and scales cleanly to 24L/32L/42L). */
    e.allow_skip_ffn = (key->l_layer_norm_q8 >= 64u && key->l_layer_norm_q8 <= 176u) ? 1u : 0u;

    /* 4. Context-band thermal retrieval tail & KVarN sink/recent window. */
    if (key->t_context_band >= (uint32_t)ATLAS_CTX_BAND_LONG) {
        e.thermal_q_tail = 24u;
    } else {
        e.thermal_q_tail = 256u;
    }
    if (key->model_family_id == (uint16_t)ATLAS_FAMILY_SW_GLOBAL_5TO1) {
        /* Gemma-4 5:1 sliding-window W=512: keep sink=8, recent=64 cleanly inside W. */
        e.kvarn_sink_tokens = 8u;
        e.kvarn_recent_tokens = 64u;
    } else {
        e.kvarn_sink_tokens = 8u;
        e.kvarn_recent_tokens = 64u;
    }

    /* 5. Hybrid speculative ladder cap (W3.5-B: {5,8,12} on 3:1 Hybrid, {1,3,5,12} on Dense/MoE). */
    if (key->model_family_id == (uint16_t)ATLAS_FAMILY_HYBRID_GDN_3TO1) {
        e.k_draft_cap = (key->t_context_band >= (uint32_t)ATLAS_CTX_BAND_LONG) ? 12u : 8u;
    } else {
        e.k_draft_cap = 5u;
    }

    e.valid = 1u;

    /* Apply optional read-only Bucket-B override table (last match wins, zero malloc). */
    if (override_table != NULL && override_table->version == ATLAS_DYNAMIC_KNEE_TABLE_VERSION) {
        const uint32_t n = (override_table->rule_count <= ATLAS_DYNAMIC_KNEE_MAX_OVERRIDES)
                               ? override_table->rule_count
                               : ATLAS_DYNAMIC_KNEE_MAX_OVERRIDES;
        uint32_t i = 0u;
        for (i = 0u; i < n; ++i) {
            if (atlas_knee_key_matches_rule(key, &override_table->rules[i].match)) {
                e = override_table->rules[i].value;
                e.valid = 1u;
                e.reserved_u16 = 0u;
            }
        }
    }

    return e;
}

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ATLAS_LFG_BRINE_SEAM_H */
