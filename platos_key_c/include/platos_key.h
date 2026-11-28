/*
 * platos_key.h - Zero-dependency, pure-C11 Universal Plato's Key Loader,
 *                .safetensors Parser, SHA-256 Verifier, d_2027 Guard,
 *                VPKE v1 Wire Codec, and Exact Affine Projector.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Single-header stb-style library:
 *   - Include normally anywhere for declarations.
 *   - In ONE translation unit, define `PLATOS_KEY_IMPLEMENTATION` before
 *     including this header to emit the implementation.
 *
 * Dependencies:
 *   - Hosted C11 stdlib + math.h ONLY (zero Python, zero third-party libs).
 *   - Define `PLATOS_KEY_NO_STDIO` to omit FILE*-based path helpers.
 *   - Define `PLATOS_KEY_WASM_FREESTANDING` for freestanding wasm32-unknown-unknown
 *     builds with `-nostdlib` (zero libc/WASI required).
 *
 * Supported .safetensors layouts:
 *   1. platos_key_v1 / platos_key_v2: R [d_in, d_out], optional donor_mean,
 *      target_mean, scale, per_layer_scale (+ layer_dims_json), pooled.* /
 *      pooled_*, branch.<name>.*, prefix_embeds, suffix_embeds, sink_embedding.
 *   2. platos_key_svd_v1: U_r [d_in, rank] + V_r [rank, d_out] (+ means/scale).
 *   3. affine_W_yue2: W_yue2 [d_in, d_out] (+ optional b_yue2 / b).
 *   4. affine_W: W [d_in, d_out] (+ optional b).
 *   - Fail-closed rejection of anti-cartridge `U_bad` layouts, malformed JSON,
 *     out-of-bounds offsets, integer overflows, SHA-256 mismatches, non-finite
 *     parameters/inputs/outputs, and non-zero Inkling d_2027 sink coordinates.
 *
 * Exact affine formula (default FP64 accumulation, 0-ULP FP32 parity):
 *   y = target_mean + (scale * ((x - donor_mean) @ R)) * col_scale
 */
#ifndef PLATOS_KEY_H
#define PLATOS_KEY_H

#include <float.h>
#include <limits.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Export visibility */
#if defined(PLATOS_KEY_STATIC)
#  define PK_API static
#elif defined(_WIN32) || defined(__CYGWIN__)
#  if defined(PLATOS_KEY_BUILD_SHARED)
#    define PK_API __declspec(dllexport)
#  elif defined(PLATOS_KEY_USE_SHARED)
#    define PK_API __declspec(dllimport)
#  else
#    define PK_API
#  endif
#elif defined(__GNUC__) && __GNUC__ >= 4
#  if defined(PLATOS_KEY_BUILD_SHARED) || defined(__wasm__)
#    define PK_API __attribute__((visibility("default")))
#  else
#    define PK_API
#  endif
#else
#  define PK_API
#endif

#define PK_ABI_VERSION                1u
#define PK_VERSION_STRING             "1.0.0"

#define PK_INKLING_HIDDEN_SIZE        2304u
#define PK_INKLING_NUM_TAPS           4u
#define PK_INKLING_FORBIDDEN_COORD    2027u

#define PK_DEFAULT_MAX_HEADER_BYTES   (16u * 1024u * 1024u)
#define PK_VPKE_VERSION               1u
#define PK_VPKE_SCHEMA_VERSION        "voltron-plato-cond-packet/v1"
#define PK_VPKE_DEFAULT_MAX_BYTES     (2u * 1024u * 1024u)

typedef enum pk_status {
    PK_OK                          =   0,
    PK_ERR_INVALID_ARG             =  -1,
    PK_ERR_IO                      =  -2,
    PK_ERR_OOM                     =  -3,
    PK_ERR_TRUNCATED               =  -4,
    PK_ERR_BAD_HEADER              =  -5,
    PK_ERR_BAD_JSON                =  -6,
    PK_ERR_BOUNDS                  =  -7,
    PK_ERR_OVERFLOW                =  -8,
    PK_ERR_UNSUPPORTED_DTYPE       =  -9,
    PK_ERR_UNSUPPORTED_LAYOUT      = -10,
    PK_ERR_DIM_MISMATCH            = -11,
    PK_ERR_SHA256_MISMATCH         = -12,
    PK_ERR_NON_FINITE              = -13,
    PK_ERR_FORBIDDEN_COORD_NONZERO = -14,
    PK_ERR_METADATA_CONFLICT       = -15,
    PK_ERR_VPKE_MAGIC              = -16,
    PK_ERR_VPKE_VERSION            = -17,
    PK_ERR_VPKE_SIZE_LIMIT         = -18,
    PK_ERR_VPKE_SHA256             = -19,
    PK_ERR_NOT_FOUND               = -20,
    PK_ERR_BUFFER_TOO_SMALL        = -21
} pk_status_t;

typedef enum pk_dtype {
    PK_DTYPE_UNKNOWN = 0,
    PK_DTYPE_F16     = 1,
    PK_DTYPE_BF16    = 2,
    PK_DTYPE_F32     = 3,
    PK_DTYPE_F64     = 4,
    PK_DTYPE_OTHER   = 5
} pk_dtype_t;

typedef enum pk_layout {
    PK_LAYOUT_UNKNOWN       = 0,
    PK_LAYOUT_RIDGE_R       = 1,
    PK_LAYOUT_SVD_UR_VR     = 2,
    PK_LAYOUT_AFFINE_W_YUE2 = 3,
    PK_LAYOUT_AFFINE_W      = 4
} pk_layout_t;

typedef enum pk_sink_mode {
    PK_SINK_REPLACE_TOKEN0 = 0,
    PK_SINK_PREPEND        = 1
} pk_sink_mode_t;

typedef enum pk_pool_mode {
    PK_POOL_MEAN = 0,
    PK_POOL_LAST = 1
} pk_pool_mode_t;

typedef enum pk_padding_policy {
    PK_PAD_UNPADDED   = 0,
    PK_PAD_MULTIPLE   = 1,
    PK_PAD_MIN_LENGTH = 2,
    PK_PAD_FIXED      = 3
} pk_padding_policy_t;

typedef enum pk_bookend_drop_rule {
    PK_BOOKEND_KEEP_ALL          = 0,
    PK_BOOKEND_DROP_KREA2        = 1,
    PK_BOOKEND_DROP_QWEN_IMAGE21 = 2
} pk_bookend_drop_rule_t;

/* Projection flags */
enum {
    PK_FLAG_NONE              = 0u,
    PK_FLAG_ACCUM_FP32        = (1u << 0), /* Fast FP32 accumulation (default is exact FP64) */
    PK_FLAG_ZERO_MASK_D2027   = (1u << 1), /* Zero d_2027 before centering instead of rejecting */
    PK_FLAG_L2_NORMALIZE      = (1u << 2), /* Row-wise FP64 L2 normalization on output */
    PK_FLAG_INCLUDE_BOOKENDS  = (1u << 3), /* Prepend prefix_embeds and append suffix_embeds */
    PK_FLAG_APPLY_SINK        = (1u << 4), /* Apply sink_embedding if present in key */
    PK_FLAG_BOOKEND_DROP_AUTO = (1u << 5), /* Apply target_id post-drop bookend rule */
    PK_FLAG_NO_D2027_CHECK    = (1u << 6)  /* Opt-out ONLY if key does not enforce d_2027 */
};

typedef struct pk_error {
    pk_status_t code;
    char message[256];
} pk_error_t;

typedef struct pk_load_options {
    const char* expected_sha256;          /* Optional 64-hex expected file SHA-256 */
    const char* sidecar_json;             /* Optional inline sidecar JSON metadata */
    size_t sidecar_json_len;              /* 0 => strlen(sidecar_json) when non-NULL */
    uint32_t expected_in_dim;             /* 0 => accept any d_in */
    uint32_t max_header_bytes;            /* 0 => PK_DEFAULT_MAX_HEADER_BYTES (16 MiB) */
    int32_t borrow_memory;                /* pk_load_memory only: 1 => zero-copy borrow */
    int32_t skip_weight_finiteness_scan;  /* 0 => fail-closed scan of all weight values */
} pk_load_options_t;

typedef struct pk_info {
    pk_layout_t layout;
    pk_dtype_t weight_dtype;
    uint32_t d_in;
    uint32_t d_out;
    uint32_t svd_rank;
    uint32_t pooled_d_in;
    uint32_t pooled_d_out;
    uint32_t num_extra_branches;
    uint32_t prefix_tokens;
    uint32_t suffix_tokens;
    uint32_t num_tensors;
    uint32_t num_metadata;
    uint64_t file_size;
    double scale;
    int32_t has_donor_mean;
    int32_t has_target_mean;
    int32_t has_per_layer_scale;
    int32_t has_pooled_branch;
    int32_t has_sink_embedding;
    int32_t forbidden_coord_d2027_zero_masked;
    pk_sink_mode_t sink_mode;
    pk_pool_mode_t pooled_donor_pooling;
    char sha256[65];
    char format[64];
    char schema_version[96];
    char target_id[64];
    char tap_spec[64];
    char method[64];
    char donor_model[128];
    char target_model[128];
    char cartridge_id[128];
} pk_info_t;

typedef struct pk_tensor_info {
    const char* name;
    const char* dtype_str;
    pk_dtype_t dtype;
    uint32_t ndim;
    uint64_t shape[8];
    uint64_t data_begin; /* Relative to tensor data section */
    uint64_t data_end;
    uint64_t numel;
} pk_tensor_info_t;

typedef struct pk_target_info {
    const char* target_id;
    const char* wave;
    const char* encoder_repo;
    uint32_t dit_conditioning_dim;
    pk_padding_policy_t padding_policy;
    uint32_t pad_multiple;
    uint32_t min_seq_len;
    uint32_t max_seq_len;
    pk_bookend_drop_rule_t bookend_drop_rule;
    int32_t has_pooled_branch;
    uint32_t pooled_dim;
    int32_t source_layer;
} pk_target_info_t;

typedef struct pk_vpke_params {
    const char* target_id;          /* NULL => "z_image_turbo" */
    const char* target_encoder_id;  /* NULL => "Qwen/Qwen3-4B" */
    const char* donor_tap_spec;     /* Required, e.g. "concat_all4" */
    const char* key_version_sha256; /* Required, 64-hex key SHA-256 */
    int32_t source_layer;           /* e.g. -2 */
    uint32_t seq_len;
    uint32_t valid_len;             /* 0 => seq_len */
    uint32_t dim;
    uint32_t max_packet_bytes;      /* 0 => PK_VPKE_DEFAULT_MAX_BYTES (2 MiB) */
} pk_vpke_params_t;

typedef struct pk_vpke_header {
    char schema_version[64];
    char target_id[64];
    char target_encoder_id[128];
    char dtype[16];
    char layout[32];
    char donor_tap_spec[64];
    char key_version_sha256[65];
    char payload_sha256[65];
    char packet_sha256[65];
    int32_t source_layer;
    int32_t pre_cap_embedder;
    int32_t donor_forbidden_coord_d2027_zero_masked;
    uint32_t seq_len;
    uint32_t valid_len;
    uint32_t dim;
    uint32_t payload_nbytes;
    uint32_t header_nbytes;
    uint32_t total_nbytes;
} pk_vpke_header_t;

typedef struct pk_sha256_ctx {
    uint32_t state[8];
    uint8_t buf[64];
    uint64_t bit_len;
    size_t buf_len;
} pk_sha256_ctx_t;

typedef struct pk_key pk_key_t;

/* Version & diagnostics */
PK_API uint32_t pk_abi_version(void);
PK_API const char* pk_version_string(void);
PK_API const char* pk_status_string(pk_status_t status);
PK_API void* pk_alloc(size_t nbytes);
PK_API void pk_dealloc(void* ptr);

/* Built-in FIPS 180-4 SHA-256 */
PK_API void pk_sha256_init(pk_sha256_ctx_t* ctx);
PK_API void pk_sha256_update(pk_sha256_ctx_t* ctx, const void* data, size_t len);
PK_API void pk_sha256_final(pk_sha256_ctx_t* ctx, uint8_t digest[32]);
PK_API void pk_sha256_hex(const uint8_t digest[32], char hex_out[65]);
PK_API void pk_sha256_bytes(const void* data, size_t len, uint8_t digest_out[32], char hex_out[65]);

/* Bit-exact IEEE-754 FP16 / BF16 codecs */
PK_API float pk_fp16_to_f32(uint16_t bits);
PK_API uint16_t pk_f32_to_fp16_rne(float val);
PK_API float pk_bf16_to_f32(uint16_t bits);
PK_API uint16_t pk_f32_to_bf16_rne(float val);
PK_API int pk_fp16_is_finite(uint16_t bits);
PK_API int pk_all_fp16_finite(const uint8_t* le_bytes, size_t nbytes);
PK_API pk_status_t pk_f32_to_fp16_le_array(const float* src, size_t n, uint8_t* dst_le, int fail_on_nonfinite);
PK_API pk_status_t pk_fp16_le_to_f32_array(const uint8_t* src_le, size_t n, float* dst, int fail_on_nonfinite);

/* Key lifecycle */
PK_API pk_status_t pk_load_memory(const void* data, size_t len, const pk_load_options_t* opts,
                                  pk_key_t** out_key, pk_error_t* err);
#if !defined(PLATOS_KEY_NO_STDIO) && !defined(PLATOS_KEY_WASM_FREESTANDING)
PK_API pk_status_t pk_load_file(const char* path, const pk_load_options_t* opts,
                                pk_key_t** out_key, pk_error_t* err);
#endif
PK_API void pk_free(pk_key_t* key);

/* Introspection */
PK_API pk_status_t pk_get_info(const pk_key_t* key, pk_info_t* out_info);
PK_API const char* pk_get_metadata(const pk_key_t* key, const char* name);
PK_API pk_status_t pk_get_metadata_at(const pk_key_t* key, uint32_t index,
                                      const char** out_key, const char** out_val);
PK_API pk_status_t pk_get_tensor_info(const pk_key_t* key, uint32_t index, pk_tensor_info_t* out_info);
PK_API pk_status_t pk_find_tensor_info(const pk_key_t* key, const char* name, pk_tensor_info_t* out_info);
PK_API const char* pk_get_extra_branch_name(const pk_key_t* key, uint32_t index);
PK_API uint32_t pk_output_seq_len(const pk_key_t* key, uint32_t in_seq_len, uint32_t flags);

/* Fail-closed d_2027 sink-coord guard & Inkling tap extraction */
PK_API pk_status_t pk_verify_donor_d2027_zero(const float* taps_l4h, uint32_t seq_len,
                                              uint32_t hidden_dim, uint32_t num_taps,
                                              uint32_t forbidden_coord, pk_error_t* err);
PK_API pk_status_t pk_extract_tap_matrix_f32(const float* taps_l4h, uint32_t seq_len,
                                             const char* tap_spec, int check_d2027,
                                             float* out_x, pk_error_t* err);

/* Exact affine projection */
PK_API pk_status_t pk_project_f32(const pk_key_t* key, const float* in_x, uint32_t seq_len,
                                  uint32_t flags, float* out_y, uint32_t* out_seq_len, pk_error_t* err);
PK_API pk_status_t pk_project_f64(const pk_key_t* key, const double* in_x, uint32_t seq_len,
                                  uint32_t flags, double* out_y, uint32_t* out_seq_len, pk_error_t* err);
PK_API pk_status_t pk_project_to_fp16_le(const pk_key_t* key, const float* in_x, uint32_t seq_len,
                                         uint32_t flags, uint8_t* out_fp16_le, uint32_t* out_seq_len,
                                         pk_error_t* err);
PK_API pk_status_t pk_project_taps_f32(const pk_key_t* key, const float* taps_l4h, uint32_t seq_len,
                                       uint32_t flags, float* out_y, uint32_t* out_seq_len, pk_error_t* err);
PK_API pk_status_t pk_project_taps_to_fp16_le(const pk_key_t* key, const float* taps_l4h, uint32_t seq_len,
                                              uint32_t flags, uint8_t* out_fp16_le, uint32_t* out_seq_len,
                                              pk_error_t* err);
PK_API pk_status_t pk_project_pooled_f32(const pk_key_t* key, const float* in_x, uint32_t seq_len,
                                         uint32_t flags, float* out_y, pk_error_t* err);
PK_API pk_status_t pk_project_branch_f32(const pk_key_t* key, const char* branch_name,
                                         const float* in_x, uint32_t seq_len, uint32_t flags,
                                         float* out_y, pk_error_t* err);
PK_API void pk_l2_normalize_rows_f32(float* data, uint32_t batch, uint32_t dim);

/* Padding policies & built-in Wave A/B target registry */
PK_API pk_status_t pk_lookup_target(const char* target_id, pk_target_info_t* out_target);
PK_API pk_status_t pk_apply_padding_f32(const float* in_embeds, uint32_t seq_len, uint32_t dim,
                                        pk_padding_policy_t policy, uint32_t pad_multiple,
                                        uint32_t min_seq_len, uint32_t max_seq_len, float pad_value,
                                        float* out_embeds, uint32_t out_row_cap,
                                        uint8_t* out_valid_mask, uint32_t* out_seq_len, pk_error_t* err);

/* VPKE v1 Voltron Android LAN wire packet codec (byte-identical with Python/Kotlin) */
PK_API pk_status_t pk_vpke_pack_fp16(const uint8_t* fp16_payload_le, size_t payload_nbytes,
                                     const pk_vpke_params_t* params,
                                     uint8_t* out_buf, size_t out_cap, size_t* out_len,
                                     pk_vpke_header_t* out_hdr, pk_error_t* err);
PK_API pk_status_t pk_vpke_pack_f32(const float* embeds_f32, const pk_vpke_params_t* params,
                                    uint8_t* out_buf, size_t out_cap, size_t* out_len,
                                    pk_vpke_header_t* out_hdr, pk_error_t* err);
PK_API pk_status_t pk_vpke_unpack_verify(const uint8_t* packet, size_t packet_len,
                                         uint32_t max_packet_bytes, uint32_t expected_dim,
                                         pk_vpke_header_t* out_hdr,
                                         const uint8_t** out_payload_ptr, size_t* out_payload_nbytes,
                                         pk_error_t* err);
PK_API pk_status_t pk_vpke_unpack_f32(const uint8_t* packet, size_t packet_len,
                                      uint32_t max_packet_bytes, uint32_t expected_dim,
                                      pk_vpke_header_t* out_hdr,
                                      float* out_f32, size_t out_f32_cap, pk_error_t* err);

#ifdef __cplusplus
}
#endif

/* ============================================================================
 * IMPLEMENTATION
 * ============================================================================ */
#if defined(PLATOS_KEY_IMPLEMENTATION) && !defined(PLATOS_KEY_IMPLEMENTATION_INCLUDED)
#define PLATOS_KEY_IMPLEMENTATION_INCLUDED

#if defined(PLATOS_KEY_WASM_FREESTANDING)
#  ifndef PLATOS_KEY_NO_STDIO
#    define PLATOS_KEY_NO_STDIO 1
#  endif
#else
#  include <math.h>
#  include <stdlib.h>
#  include <string.h>
#  if !defined(PLATOS_KEY_NO_STDIO)
#    include <stdio.h>
#  endif
#endif

#if defined(__AVX2__) && defined(__FMA__)
#  include <immintrin.h>
#  define PK_HAS_AVX2 1
#elif defined(__SSE2__)
#  include <emmintrin.h>
#  define PK_HAS_SSE2 1
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
#  include <arm_neon.h>
#  define PK_HAS_NEON 1
#endif

/* Prevent silent FMA contraction in exact FP64 accumulation paths */
#if defined(__clang__)
#  pragma STDC FP_CONTRACT OFF
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ---------------- Freestanding libc shims (for -nostdlib wasm32) ---------------- */
#if defined(PLATOS_KEY_WASM_FREESTANDING)

#ifndef PK_WASM_HEAP_BYTES
#  define PK_WASM_HEAP_BYTES (64u * 1024u * 1024u)
#endif

typedef struct pk_wasm_block {
    size_t size;
    struct pk_wasm_block* next;
    int free_flag;
} pk_wasm_block_t;

static uint8_t g_pk_wasm_heap[PK_WASM_HEAP_BYTES] __attribute__((aligned(16)));
static pk_wasm_block_t* g_pk_wasm_head = NULL;

void* memcpy(void* dst, const void* src, size_t n) {
    uint8_t* d = (uint8_t*)dst;
    const uint8_t* s = (const uint8_t*)src;
    for (size_t i = 0; i < n; ++i) d[i] = s[i];
    return dst;
}

void* memset(void* dst, int v, size_t n) {
    uint8_t* d = (uint8_t*)dst;
    for (size_t i = 0; i < n; ++i) d[i] = (uint8_t)v;
    return dst;
}

static void* pk_memcpy(void* dst, const void* src, size_t n) { return memcpy(dst, src, n); }
static void* pk_memset(void* dst, int v, size_t n) { return memset(dst, v, n); }

static int pk_memcmp(const void* a, const void* b, size_t n) {
    const uint8_t* pa = (const uint8_t*)a;
    const uint8_t* pb = (const uint8_t*)b;
    for (size_t i = 0; i < n; ++i) {
        if (pa[i] != pb[i]) return (int)pa[i] - (int)pb[i];
    }
    return 0;
}

static size_t pk_strlen(const char* s) {
    size_t n = 0;
    while (s[n] != '\0') ++n;
    return n;
}

static int pk_strcmp(const char* a, const char* b) {
    while (*a && *a == *b) { ++a; ++b; }
    return (int)(unsigned char)*a - (int)(unsigned char)*b;
}

static int pk_strncmp(const char* a, const char* b, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i] || a[i] == '\0') return (int)(unsigned char)a[i] - (int)(unsigned char)b[i];
    }
    return 0;
}

static void* pk_malloc(size_t n) {
    if (n == 0) n = 1;
    if (n > SIZE_MAX - 15u) return NULL;
    size_t aligned = (n + 15u) & ~(size_t)15u;
    size_t hdr = (sizeof(pk_wasm_block_t) + 15u) & ~(size_t)15u;
    if (hdr >= PK_WASM_HEAP_BYTES || aligned > PK_WASM_HEAP_BYTES - hdr) return NULL;
    if (!g_pk_wasm_head) {
        g_pk_wasm_head = (pk_wasm_block_t*)(void*)g_pk_wasm_heap;
        g_pk_wasm_head->size = PK_WASM_HEAP_BYTES - hdr;
        g_pk_wasm_head->next = NULL;
        g_pk_wasm_head->free_flag = 1;
    }
    for (pk_wasm_block_t* cur = g_pk_wasm_head; cur; cur = cur->next) {
        if (cur->free_flag && cur->size >= aligned) {
            if ((cur->size - aligned) >= (hdr + 16u)) {
                uint8_t* next_addr = (uint8_t*)cur + hdr + aligned;
                pk_wasm_block_t* nxt = (pk_wasm_block_t*)(void*)next_addr;
                nxt->size = cur->size - aligned - hdr;
                nxt->next = cur->next;
                nxt->free_flag = 1;
                cur->size = aligned;
                cur->next = nxt;
            }
            cur->free_flag = 0;
            return (uint8_t*)cur + hdr;
        }
    }
    return NULL;
}

static void* pk_calloc(size_t count, size_t size) {
    if (count != 0 && size > SIZE_MAX / count) return NULL;
    size_t tot = count * size;
    void* p = pk_malloc(tot);
    if (p) pk_memset(p, 0, tot);
    return p;
}

static void pk_free_mem(void* p) {
    if (!p) return;
    size_t hdr = (sizeof(pk_wasm_block_t) + 15u) & ~(size_t)15u;
    pk_wasm_block_t* blk = (pk_wasm_block_t*)(void*)((uint8_t*)p - hdr);
    blk->free_flag = 1;
    for (pk_wasm_block_t* cur = g_pk_wasm_head; cur && cur->next; ) {
        if (cur->free_flag && cur->next->free_flag) {
            cur->size += hdr + cur->next->size;
            cur->next = cur->next->next;
        } else {
            cur = cur->next;
        }
    }
}

static void* pk_realloc(void* p, size_t n) {
    if (!p) return pk_malloc(n);
    if (n == 0) { pk_free_mem(p); return NULL; }
    if (n > SIZE_MAX - 15u) return NULL;
    size_t hdr = (sizeof(pk_wasm_block_t) + 15u) & ~(size_t)15u;
    pk_wasm_block_t* blk = (pk_wasm_block_t*)(void*)((uint8_t*)p - hdr);
    if (blk->size >= n) return p;
    void* np = pk_malloc(n);
    if (!np) return NULL;
    pk_memcpy(np, p, blk->size);
    pk_free_mem(p);
    return np;
}

static double pk_sqrt_f64(double x) { return __builtin_sqrt(x); }

#else /* Hosted C11 */

#  define pk_memcpy   memcpy
#  define pk_memset   memset
#  define pk_memcmp   memcmp
#  define pk_strlen   strlen
#  define pk_strcmp   strcmp
#  define pk_strncmp  strncmp
#  define pk_malloc   malloc
#  define pk_calloc   calloc
#  define pk_realloc  realloc
#  define pk_free_mem free
static double pk_sqrt_f64(double x) { return sqrt(x); }

#endif /* PLATOS_KEY_WASM_FREESTANDING */

/* ---------------- Internal helpers ---------------- */

static inline int pk_isfinite_f32(float v) {
    uint32_t u = 0;
    pk_memcpy(&u, &v, 4);
    return (u & 0x7f800000u) != 0x7f800000u;
}

static inline int pk_isfinite_f64(double v) {
    uint64_t u = 0;
    pk_memcpy(&u, &v, 8);
    return (u & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}

static inline uint16_t pk_read_u16_le(const uint8_t* p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t pk_read_u32_le(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline uint64_t pk_read_u64_le(const uint8_t* p) {
    return (uint64_t)pk_read_u32_le(p) | ((uint64_t)pk_read_u32_le(p + 4) << 32);
}

static inline float pk_read_f32_le(const uint8_t* p) {
    uint32_t u = pk_read_u32_le(p);
    float f = 0.0f;
    pk_memcpy(&f, &u, 4);
    return f;
}

static inline double pk_read_f64_le(const uint8_t* p) {
    uint64_t u = pk_read_u64_le(p);
    double d = 0.0;
    pk_memcpy(&d, &u, 8);
    return d;
}

static inline void pk_write_u16_le(uint8_t* p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
}

static inline void pk_write_u32_le(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
    p[2] = (uint8_t)((v >> 16) & 0xffu);
    p[3] = (uint8_t)((v >> 24) & 0xffu);
}

static void pk_copy_str(char* dst, size_t cap, const char* src) {
    if (!dst || cap == 0) return;
    if (!src) { dst[0] = '\0'; return; }
    size_t n = pk_strlen(src);
    if (n >= cap) n = cap - 1u;
    pk_memcpy(dst, src, n);
    dst[n] = '\0';
}

static pk_status_t pk_set_err(pk_error_t* err, pk_status_t code, const char* msg) {
    if (err) {
        err->code = code;
        pk_copy_str(err->message, sizeof(err->message), msg ? msg : pk_status_string(code));
    }
    return code;
}

static char* pk_strdup_len(const char* s, size_t n) {
    char* out = (char*)pk_malloc(n + 1u);
    if (!out) return NULL;
    if (n > 0) pk_memcpy(out, s, n);
    out[n] = '\0';
    return out;
}

static char pk_tolower_ascii(char c) {
    return (c >= 'A' && c <= 'Z') ? (char)(c - 'A' + 'a') : c;
}

static int pk_strcasecmp_ascii(const char* a, const char* b) {
    while (*a && *b) {
        char ca = pk_tolower_ascii(*a);
        char cb = pk_tolower_ascii(*b);
        if (ca != cb) return (int)(unsigned char)ca - (int)(unsigned char)cb;
        ++a;
        ++b;
    }
    return (int)(unsigned char)pk_tolower_ascii(*a) - (int)(unsigned char)pk_tolower_ascii(*b);
}

static int pk_normalize_sha256_hex(const char* in, char out[65]) {
    if (!in) return 0;
    size_t n = pk_strlen(in);
    if (n != 64u) return 0;
    for (size_t i = 0; i < 64u; ++i) {
        char c = in[i];
        if (c >= '0' && c <= '9') out[i] = c;
        else if (c >= 'a' && c <= 'f') out[i] = c;
        else if (c >= 'A' && c <= 'F') out[i] = (char)(c - 'A' + 'a');
        else return 0;
    }
    out[64] = '\0';
    return 1;
}

static int pk_add_u32_checked(uint32_t a, uint32_t b, uint32_t* out) {
    if (a > UINT32_MAX - b) return 0;
    *out = a + b;
    return 1;
}

static int pk_add_u64_checked(uint64_t a, uint64_t b, uint64_t* out) {
    if (a > UINT64_MAX - b) return 0;
    *out = a + b;
    return 1;
}

static int pk_mul_u64_checked(uint64_t a, uint64_t b, uint64_t* out) {
    uint64_t ah = a >> 32, al = a & 0xffffffffULL;
    uint64_t bh = b >> 32, bl = b & 0xffffffffULL;
    if (ah && bh) return 0;
    uint64_t mid = ah * bl + al * bh;
    if (mid > 0xffffffffULL) return 0;
    uint64_t lo = al * bl;
    uint64_t hi = mid << 32;
    if (lo > UINT64_MAX - hi) return 0;
    *out = lo + hi;
    return 1;
}

static int pk_mul_size_checked(size_t a, size_t b, size_t* out) {
    if (a == 0 || b == 0) { *out = 0; return 1; }
    if (a > SIZE_MAX / b) return 0;
    *out = a * b;
    return 1;
}

static int pk_mul3_size_checked(size_t a, size_t b, size_t c, size_t* out) {
    size_t ab = 0;
    if (!pk_mul_size_checked(a, b, &ab)) return 0;
    return pk_mul_size_checked(ab, c, out);
}

static int pk_dims_bytes_checked(uint32_t rows, uint32_t cols, size_t elem_size,
                                 size_t* out_elems, size_t* out_bytes) {
    size_t elems = 0;
    size_t bytes = 0;
    if (!pk_mul_size_checked((size_t)rows, (size_t)cols, &elems)) return 0;
    if (!pk_mul_size_checked(elems, elem_size, &bytes)) return 0;
    if (out_elems) *out_elems = elems;
    if (out_bytes) *out_bytes = bytes;
    return 1;
}

static int pk_align_up_u32_checked(uint32_t n, uint32_t mult, uint32_t* out) {
    if (mult == 0u) return 0;
    uint32_t rem = n % mult;
    if (rem == 0u) { *out = n; return 1; }
    return pk_add_u32_checked(n, mult - rem, out);
}

/* ---------------- Version & Allocator ---------------- */

PK_API uint32_t pk_abi_version(void) { return PK_ABI_VERSION; }
PK_API const char* pk_version_string(void) { return PK_VERSION_STRING; }
PK_API void* pk_alloc(size_t nbytes) { return pk_malloc(nbytes); }
PK_API void pk_dealloc(void* ptr) { pk_free_mem(ptr); }

PK_API const char* pk_status_string(pk_status_t status) {
    switch (status) {
        case PK_OK:                          return "ok";
        case PK_ERR_INVALID_ARG:             return "invalid argument";
        case PK_ERR_IO:                      return "I/O error";
        case PK_ERR_OOM:                     return "out of memory";
        case PK_ERR_TRUNCATED:               return "truncated input";
        case PK_ERR_BAD_HEADER:              return "invalid safetensors header";
        case PK_ERR_BAD_JSON:                return "malformed JSON";
        case PK_ERR_BOUNDS:                  return "tensor offsets out of bounds";
        case PK_ERR_OVERFLOW:                return "integer overflow";
        case PK_ERR_UNSUPPORTED_DTYPE:       return "unsupported tensor dtype";
        case PK_ERR_UNSUPPORTED_LAYOUT:      return "unsupported Plato's Key layout";
        case PK_ERR_DIM_MISMATCH:            return "dimension mismatch";
        case PK_ERR_SHA256_MISMATCH:         return "SHA-256 verification failed";
        case PK_ERR_NON_FINITE:              return "non-finite floating-point value";
        case PK_ERR_FORBIDDEN_COORD_NONZERO: return "forbidden Inkling coordinate d_2027 non-zero";
        case PK_ERR_METADATA_CONFLICT:       return "metadata consistency conflict";
        case PK_ERR_VPKE_MAGIC:              return "invalid VPKE packet magic";
        case PK_ERR_VPKE_VERSION:            return "unsupported VPKE packet version";
        case PK_ERR_VPKE_SIZE_LIMIT:         return "VPKE packet exceeds max byte cap";
        case PK_ERR_VPKE_SHA256:             return "VPKE payload SHA-256 mismatch";
        case PK_ERR_NOT_FOUND:               return "item not found";
        case PK_ERR_BUFFER_TOO_SMALL:        return "output buffer too small";
        default:                             return "unknown error";
    }
}

/* ---------------- Built-in FIPS 180-4 SHA-256 ---------------- */

static inline uint32_t pk_rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static void pk_sha256_transform(uint32_t state[8], const uint8_t block[64]) {
    static const uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               ((uint32_t)block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = pk_rotr32(w[i - 15], 7u) ^ pk_rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3);
        uint32_t s1 = pk_rotr32(w[i - 2], 17u) ^ pk_rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t s1 = pk_rotr32(e, 6u) ^ pk_rotr32(e, 11u) ^ pk_rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + s1 + ch + kK[i] + w[i];
        uint32_t s0 = pk_rotr32(a, 2u) ^ pk_rotr32(a, 13u) ^ pk_rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = s0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

PK_API void pk_sha256_init(pk_sha256_ctx_t* ctx) {
    if (!ctx) return;
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
    ctx->bit_len = 0;
    ctx->buf_len = 0;
}

PK_API void pk_sha256_update(pk_sha256_ctx_t* ctx, const void* data, size_t len) {
    if (!ctx || (!data && len > 0)) return;
    const uint8_t* p = (const uint8_t*)data;
    if (ctx->buf_len > 0) {
        size_t need = 64u - ctx->buf_len;
        size_t take = len < need ? len : need;
        pk_memcpy(ctx->buf + ctx->buf_len, p, take);
        ctx->buf_len += take;
        p += take;
        len -= take;
        if (ctx->buf_len == 64u) {
            pk_sha256_transform(ctx->state, ctx->buf);
            ctx->bit_len += 512u;
            ctx->buf_len = 0;
        }
    }
    while (len >= 64u) {
        pk_sha256_transform(ctx->state, p);
        ctx->bit_len += 512u;
        p += 64u;
        len -= 64u;
    }
    if (len > 0) {
        pk_memcpy(ctx->buf, p, len);
        ctx->buf_len = len;
    }
}

PK_API void pk_sha256_final(pk_sha256_ctx_t* ctx, uint8_t digest[32]) {
    if (!ctx || !digest) return;
    ctx->bit_len += (uint64_t)ctx->buf_len * 8u;
    ctx->buf[ctx->buf_len++] = 0x80u;
    if (ctx->buf_len > 56u) {
        pk_memset(ctx->buf + ctx->buf_len, 0, 64u - ctx->buf_len);
        pk_sha256_transform(ctx->state, ctx->buf);
        ctx->buf_len = 0;
    }
    pk_memset(ctx->buf + ctx->buf_len, 0, 56u - ctx->buf_len);
    for (int i = 0; i < 8; ++i) {
        ctx->buf[56 + i] = (uint8_t)((ctx->bit_len >> ((7 - i) * 8)) & 0xffu);
    }
    pk_sha256_transform(ctx->state, ctx->buf);
    for (int i = 0; i < 8; ++i) {
        digest[i * 4]     = (uint8_t)((ctx->state[i] >> 24) & 0xffu);
        digest[i * 4 + 1] = (uint8_t)((ctx->state[i] >> 16) & 0xffu);
        digest[i * 4 + 2] = (uint8_t)((ctx->state[i] >> 8) & 0xffu);
        digest[i * 4 + 3] = (uint8_t)(ctx->state[i] & 0xffu);
    }
}

PK_API void pk_sha256_hex(const uint8_t digest[32], char hex_out[65]) {
    static const char kHex[17] = "0123456789abcdef";
    if (!digest || !hex_out) return;
    for (int i = 0; i < 32; ++i) {
        hex_out[i * 2]     = kHex[digest[i] >> 4];
        hex_out[i * 2 + 1] = kHex[digest[i] & 0x0fu];
    }
    hex_out[64] = '\0';
}

PK_API void pk_sha256_bytes(const void* data, size_t len, uint8_t digest_out[32], char hex_out[65]) {
    uint8_t d[32];
    pk_sha256_ctx_t ctx;
    pk_sha256_init(&ctx);
    pk_sha256_update(&ctx, data, len);
    pk_sha256_final(&ctx, d);
    if (digest_out) pk_memcpy(digest_out, d, 32u);
    if (hex_out) pk_sha256_hex(d, hex_out);
}

/* ---------------- IEEE-754 FP16 / BF16 Codecs ---------------- */

PK_API float pk_fp16_to_f32(uint16_t bits) {
    uint32_t sign = (uint32_t)(bits & 0x8000u) << 16;
    uint32_t exp  = (uint32_t)((bits >> 10) & 0x1fu);
    uint32_t mant = (uint32_t)(bits & 0x03ffu);
    uint32_t fbits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            fbits = sign;
        } else {
            int32_t e = -14;
            uint32_t m = mant;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03ffu;
            fbits = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 0x1fu) {
        fbits = (mant == 0u) ? (sign | 0x7f800000u) : (sign | 0x7fc00000u | (mant << 13));
    } else {
        fbits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    pk_memcpy(&out, &fbits, 4u);
    return out;
}

PK_API uint16_t pk_f32_to_fp16_rne(float val) {
    uint32_t fbits = 0;
    pk_memcpy(&fbits, &val, 4u);
    uint32_t sign = (fbits >> 16) & 0x8000u;
    uint32_t exp  = (fbits >> 23) & 0xffu;
    uint32_t mant = fbits & 0x007fffffu;
    if (exp == 0xffu) {
        return (mant == 0u) ? (uint16_t)(sign | 0x7c00u)
                            : (uint16_t)(sign | 0x7e00u | (mant >> 13));
    }
    int32_t unbiased = (int32_t)exp - 127;
    if (unbiased > 15) return (uint16_t)(sign | 0x7c00u);
    if (unbiased >= -14) {
        uint32_t h_exp = (uint32_t)(unbiased + 15);
        uint32_t h_mant = mant >> 13;
        uint32_t rem = mant & 0x1fffu;
        int round_up = (rem > 0x1000u) || (rem == 0x1000u && (h_mant & 1u) != 0u);
        uint32_t out = sign | (h_exp << 10) | h_mant;
        if (round_up) out += 1u;
        return (uint16_t)out;
    }
    if (unbiased >= -25) {
        uint32_t full_mant = mant | 0x00800000u;
        uint32_t shift = (uint32_t)(-14 - unbiased + 13);
        uint32_t h_mant = full_mant >> shift;
        uint32_t mask = (1u << shift) - 1u;
        uint32_t half = 1u << (shift - 1u);
        uint32_t rem = full_mant & mask;
        int round_up = (rem > half) || (rem == half && (h_mant & 1u) != 0u);
        uint32_t out = sign | h_mant;
        if (round_up) out += 1u;
        return (uint16_t)out;
    }
    return (uint16_t)sign;
}

PK_API float pk_bf16_to_f32(uint16_t bits) {
    uint32_t u = (uint32_t)bits << 16;
    float out = 0.0f;
    pk_memcpy(&out, &u, 4u);
    return out;
}

PK_API uint16_t pk_f32_to_bf16_rne(float val) {
    uint32_t u = 0;
    pk_memcpy(&u, &val, 4u);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

PK_API int pk_fp16_is_finite(uint16_t bits) {
    return (bits & 0x7c00u) != 0x7c00u;
}

PK_API int pk_all_fp16_finite(const uint8_t* le_bytes, size_t nbytes) {
    if (!le_bytes && nbytes > 0) return 0;
    if ((nbytes & 1u) != 0u) return 0;
    for (size_t i = 0; i < nbytes; i += 2u) {
        if ((le_bytes[i + 1u] & 0x7cu) == 0x7cu) return 0;
    }
    return 1;
}

PK_API pk_status_t pk_f32_to_fp16_le_array(const float* src, size_t n, uint8_t* dst_le, int fail_on_nonfinite) {
    if ((!src || !dst_le) && n > 0) return PK_ERR_INVALID_ARG;
    for (size_t i = 0; i < n; ++i) {
        float v = src[i];
        if (fail_on_nonfinite && !pk_isfinite_f32(v)) return PK_ERR_NON_FINITE;
        uint16_t h = pk_f32_to_fp16_rne(v);
        if (fail_on_nonfinite && !pk_fp16_is_finite(h)) return PK_ERR_NON_FINITE;
        pk_write_u16_le(dst_le + i * 2u, h);
    }
    return PK_OK;
}

PK_API pk_status_t pk_fp16_le_to_f32_array(const uint8_t* src_le, size_t n, float* dst, int fail_on_nonfinite) {
    if ((!src_le || !dst) && n > 0) return PK_ERR_INVALID_ARG;
    for (size_t i = 0; i < n; ++i) {
        uint16_t h = pk_read_u16_le(src_le + i * 2u);
        if (fail_on_nonfinite && !pk_fp16_is_finite(h)) return PK_ERR_NON_FINITE;
        dst[i] = pk_fp16_to_f32(h);
    }
    return PK_OK;
}

/* ---------------- Internal Key Structures ---------------- */

typedef struct pk_kv {
    char* key;
    char* val;
} pk_kv_t;

typedef struct pk_tensor_rec {
    char* name;
    char* dtype_str;
    pk_dtype_t dtype;
    uint32_t elem_bytes;
    uint32_t ndim;
    uint64_t shape[8];
    uint64_t data_begin; /* Relative to data_ptr */
    uint64_t data_end;
    uint64_t numel;
} pk_tensor_rec_t;

typedef struct pk_branch {
    char* name; /* NULL for primary, "pooled" for pooled, else extra branch name */
    pk_layout_t layout;
    uint32_t d_in;
    uint32_t d_out;
    uint32_t svd_rank;
    /* Primary weight tensor view (R, W, W_yue2) or U_r + V_r for SVD */
    const pk_tensor_rec_t* mat_a;
    const pk_tensor_rec_t* mat_b; /* V_r for SVD only */
    double scale;
    double* donor_mean;   /* [d_in] (allocated, zeros if omitted) */
    double* target_mean;  /* [d_out] (allocated, zeros if omitted) */
    double* col_scale;    /* [d_out] optional expanded per_layer_scale (NULL if unused) */
    int32_t has_donor_mean;
    int32_t has_target_mean;
    int32_t has_per_layer_scale;
} pk_branch_t;

struct pk_key {
    uint8_t* owned_buf;
    const uint8_t* raw_buf;
    size_t file_size;
    const uint8_t* data_ptr;
    uint64_t data_len;

    pk_kv_t* meta;
    uint32_t num_meta;
    uint32_t cap_meta;

    pk_tensor_rec_t* tensors;
    uint32_t num_tensors;
    uint32_t cap_tensors;

    pk_branch_t primary;
    pk_branch_t pooled;
    int32_t has_pooled;
    pk_branch_t* extra_branches;
    uint32_t num_extra_branches;

    double* prefix_embeds;   /* [prefix_tokens * d_out] */
    uint32_t prefix_tokens;
    double* suffix_embeds;   /* [suffix_tokens * d_out] */
    uint32_t suffix_tokens;
    double* sink_embedding;  /* [d_out] */
    int32_t has_sink;
    pk_sink_mode_t sink_mode;
    pk_pool_mode_t pooled_donor_pooling;

    int32_t forbidden_coord_d2027_zero_masked;
    char sha256[65];
    char format[64];
    char schema_version[96];
    char target_id[64];
    char tap_spec[64];
    char method[64];
    char donor_model[128];
    char target_model[128];
    char cartridge_id[128];
};

/* ---------------- Strict RFC-8259 JSON Cursor ---------------- */

typedef struct pk_json {
    const char* s;
    size_t len;
    size_t pos;
    int depth;
} pk_json_t;

#define PK_JSON_MAX_DEPTH 32

static void pk_json_skip_ws(pk_json_t* j) {
    while (j->pos < j->len) {
        char c = j->s[j->pos];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++j->pos;
        else break;
    }
}

static int pk_json_peek(pk_json_t* j) {
    pk_json_skip_ws(j);
    return (j->pos < j->len) ? (unsigned char)j->s[j->pos] : -1;
}

static int pk_json_expect(pk_json_t* j, char c) {
    pk_json_skip_ws(j);
    if (j->pos >= j->len || j->s[j->pos] != c) return 0;
    ++j->pos;
    return 1;
}

static int pk_hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static int pk_json_parse_hex4(pk_json_t* j, uint32_t* out) {
    if (j->pos + 4u > j->len) return 0;
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
        int d = pk_hex_digit(j->s[j->pos + (size_t)i]);
        if (d < 0) return 0;
        v = (v << 4) | (uint32_t)d;
    }
    j->pos += 4u;
    *out = v;
    return 1;
}

static int pk_strbuf_push(char** buf, size_t* len, size_t* cap, char c) {
    if (*len + 1u >= *cap) {
        size_t ncap = (*cap == 0) ? 64u : (*cap * 2u);
        if (ncap <= *cap) return 0;
        char* nb = (char*)pk_realloc(*buf, ncap);
        if (!nb) return 0;
        *buf = nb;
        *cap = ncap;
    }
    (*buf)[(*len)++] = c;
    (*buf)[*len] = '\0';
    return 1;
}

static int pk_strbuf_push_utf8(char** buf, size_t* len, size_t* cap, uint32_t cp) {
    if (cp <= 0x7fu) {
        return pk_strbuf_push(buf, len, cap, (char)cp);
    } else if (cp <= 0x7ffu) {
        return pk_strbuf_push(buf, len, cap, (char)(0xc0u | (cp >> 6))) &&
               pk_strbuf_push(buf, len, cap, (char)(0x80u | (cp & 0x3fu)));
    } else if (cp <= 0xffffu) {
        return pk_strbuf_push(buf, len, cap, (char)(0xe0u | (cp >> 12))) &&
               pk_strbuf_push(buf, len, cap, (char)(0x80u | ((cp >> 6) & 0x3fu))) &&
               pk_strbuf_push(buf, len, cap, (char)(0x80u | (cp & 0x3fu)));
    } else if (cp <= 0x10ffffu) {
        return pk_strbuf_push(buf, len, cap, (char)(0xf0u | (cp >> 18))) &&
               pk_strbuf_push(buf, len, cap, (char)(0x80u | ((cp >> 12) & 0x3fu))) &&
               pk_strbuf_push(buf, len, cap, (char)(0x80u | ((cp >> 6) & 0x3fu))) &&
               pk_strbuf_push(buf, len, cap, (char)(0x80u | (cp & 0x3fu)));
    }
    return 0;
}

/* Strict RFC-3629 UTF-8 single-codepoint decoder (rejects overlongs, surrogates, >U+10FFFF). */
static int pk_utf8_decode_one(const uint8_t* s, size_t avail, size_t* out_consumed, uint32_t* out_cp) {
    if (!s || avail == 0u) return 0;
    uint8_t b0 = s[0];
    if (b0 < 0x80u) {
        *out_consumed = 1u;
        *out_cp = (uint32_t)b0;
        return 1;
    }
    if (b0 >= 0xc2u && b0 <= 0xdfu) {
        if (avail < 2u) return 0;
        uint8_t b1 = s[1];
        if ((b1 & 0xc0u) != 0x80u) return 0;
        *out_consumed = 2u;
        *out_cp = (((uint32_t)(b0 & 0x1fu)) << 6) | (uint32_t)(b1 & 0x3fu);
        return 1;
    }
    if (b0 >= 0xe0u && b0 <= 0xefu) {
        if (avail < 3u) return 0;
        uint8_t b1 = s[1], b2 = s[2];
        if ((b1 & 0xc0u) != 0x80u || (b2 & 0xc0u) != 0x80u) return 0;
        if (b0 == 0xe0u && b1 < 0xa0u) return 0; /* overlong */
        if (b0 == 0xedu && b1 >= 0xa0u) return 0; /* UTF-16 surrogate U+D800..U+DFFF */
        *out_consumed = 3u;
        *out_cp = (((uint32_t)(b0 & 0x0fu)) << 12) | (((uint32_t)(b1 & 0x3fu)) << 6) | (uint32_t)(b2 & 0x3fu);
        return 1;
    }
    if (b0 >= 0xf0u && b0 <= 0xf4u) {
        if (avail < 4u) return 0;
        uint8_t b1 = s[1], b2 = s[2], b3 = s[3];
        if ((b1 & 0xc0u) != 0x80u || (b2 & 0xc0u) != 0x80u || (b3 & 0xc0u) != 0x80u) return 0;
        if (b0 == 0xf0u && b1 < 0x90u) return 0; /* overlong */
        if (b0 == 0xf4u && b1 > 0x8fu) return 0; /* > U+10FFFF */
        *out_consumed = 4u;
        *out_cp = (((uint32_t)(b0 & 0x07u)) << 18) | (((uint32_t)(b1 & 0x3fu)) << 12) |
                  (((uint32_t)(b2 & 0x3fu)) << 6) | (uint32_t)(b3 & 0x3fu);
        return 1;
    }
    return 0;
}

typedef struct pk_strset {
    char** keys;
    size_t len;
    size_t cap;
} pk_strset_t;

static void pk_strset_free(pk_strset_t* set) {
    if (!set) return;
    for (size_t i = 0; i < set->len; ++i) pk_free_mem(set->keys[i]);
    pk_free_mem(set->keys);
    set->keys = NULL;
    set->len = 0;
    set->cap = 0;
}

/* Takes a copy of `key`; rejects duplicate keys with PK_ERR_BAD_JSON. */
static pk_status_t pk_strset_insert(pk_strset_t* set, const char* key) {
    for (size_t i = 0; i < set->len; ++i) {
        if (pk_strcmp(set->keys[i], key) == 0) return PK_ERR_BAD_JSON;
    }
    if (set->len == set->cap) {
        size_t ncap = set->cap ? set->cap * 2u : 16u;
        size_t bytes = 0;
        if (ncap <= set->cap || !pk_mul_size_checked(ncap, sizeof(char*), &bytes)) return PK_ERR_OOM;
        char** nk = (char**)pk_realloc(set->keys, bytes);
        if (!nk) return PK_ERR_OOM;
        set->keys = nk;
        set->cap = ncap;
    }
    char* dup = pk_strdup_len(key, pk_strlen(key));
    if (!dup) return PK_ERR_OOM;
    set->keys[set->len++] = dup;
    return PK_OK;
}

/* Allocates and returns a NUL-terminated decoded JSON string (caller frees).
 * Strictly enforces RFC-8259 UTF-8 validity and rejects embedded NUL (\u0000 / 0x00). */
static pk_status_t pk_json_read_string(pk_json_t* j, char** out_str, size_t* out_len) {
    if (!pk_json_expect(j, '"')) return PK_ERR_BAD_JSON;
    char* buf = (char*)pk_malloc(32u);
    if (!buf) return PK_ERR_OOM;
    buf[0] = '\0';
    size_t len = 0, cap = 32u;
    while (j->pos < j->len) {
        unsigned char c = (unsigned char)j->s[j->pos];
        if (c == '"') {
            ++j->pos;
            *out_str = buf;
            if (out_len) *out_len = len;
            return PK_OK;
        }
        if (c < 0x20u) {
            pk_free_mem(buf);
            return PK_ERR_BAD_JSON;
        }
        if (c == '\\') {
            ++j->pos;
            if (j->pos >= j->len) { pk_free_mem(buf); return PK_ERR_BAD_JSON; }
            char e = j->s[j->pos++];
            char outc = 0;
            switch (e) {
                case '"':  outc = '"';  break;
                case '\\': outc = '\\'; break;
                case '/':  outc = '/';  break;
                case 'b':  outc = '\b'; break;
                case 'f':  outc = '\f'; break;
                case 'n':  outc = '\n'; break;
                case 'r':  outc = '\r'; break;
                case 't':  outc = '\t'; break;
                case 'u': {
                    uint32_t u1 = 0;
                    if (!pk_json_parse_hex4(j, &u1)) { pk_free_mem(buf); return PK_ERR_BAD_JSON; }
                    uint32_t cp = u1;
                    if (u1 >= 0xd800u && u1 <= 0xdbffu) {
                        if (j->pos + 2u > j->len || j->s[j->pos] != '\\' || j->s[j->pos + 1u] != 'u') {
                            pk_free_mem(buf);
                            return PK_ERR_BAD_JSON;
                        }
                        j->pos += 2u;
                        uint32_t u2 = 0;
                        if (!pk_json_parse_hex4(j, &u2) || u2 < 0xdc00u || u2 > 0xdfffu) {
                            pk_free_mem(buf);
                            return PK_ERR_BAD_JSON;
                        }
                        cp = 0x10000u + (((u1 - 0xd800u) << 10) | (u2 - 0xdc00u));
                    } else if (u1 >= 0xdc00u && u1 <= 0xdfffu) {
                        pk_free_mem(buf);
                        return PK_ERR_BAD_JSON;
                    }
                    if (cp == 0u) {
                        /* Reject embedded NUL in C-string JSON identifiers and metadata */
                        pk_free_mem(buf);
                        return PK_ERR_BAD_JSON;
                    }
                    if (!pk_strbuf_push_utf8(&buf, &len, &cap, cp)) { pk_free_mem(buf); return PK_ERR_OOM; }
                    continue;
                }
                default:
                    pk_free_mem(buf);
                    return PK_ERR_BAD_JSON;
            }
            if (!pk_strbuf_push(&buf, &len, &cap, outc)) { pk_free_mem(buf); return PK_ERR_OOM; }
        } else if (c < 0x80u) {
            ++j->pos;
            if (!pk_strbuf_push(&buf, &len, &cap, (char)c)) { pk_free_mem(buf); return PK_ERR_OOM; }
        } else {
            size_t consumed = 0;
            uint32_t cp = 0;
            if (!pk_utf8_decode_one((const uint8_t*)(j->s + j->pos), j->len - j->pos, &consumed, &cp)) {
                pk_free_mem(buf);
                return PK_ERR_BAD_JSON;
            }
            for (size_t bi = 0; bi < consumed; ++bi) {
                if (!pk_strbuf_push(&buf, &len, &cap, j->s[j->pos + bi])) { pk_free_mem(buf); return PK_ERR_OOM; }
            }
            j->pos += consumed;
        }
    }
    pk_free_mem(buf);
    return PK_ERR_BAD_JSON;
}

static pk_status_t pk_json_read_u64(pk_json_t* j, uint64_t* out) {
    pk_json_skip_ws(j);
    if (j->pos >= j->len) return PK_ERR_BAD_JSON;
    char c = j->s[j->pos];
    if (c < '0' || c > '9') return PK_ERR_BAD_JSON;
    if (c == '0' && j->pos + 1u < j->len && j->s[j->pos + 1u] >= '0' && j->s[j->pos + 1u] <= '9') {
        return PK_ERR_BAD_JSON; /* RFC 8259 forbids leading zeros */
    }
    uint64_t v = 0;
    while (j->pos < j->len && j->s[j->pos] >= '0' && j->s[j->pos] <= '9') {
        uint64_t d = (uint64_t)(j->s[j->pos++] - '0');
        if (v > (UINT64_MAX - d) / 10u) return PK_ERR_OVERFLOW;
        v = v * 10u + d;
    }
    if (j->pos < j->len && (j->s[j->pos] == '.' || j->s[j->pos] == 'e' || j->s[j->pos] == 'E')) {
        return PK_ERR_BAD_JSON; /* Reject floats where strict integer is required */
    }
    *out = v;
    return PK_OK;
}

static pk_status_t pk_json_read_i64(pk_json_t* j, int64_t* out) {
    pk_json_skip_ws(j);
    if (j->pos >= j->len) return PK_ERR_BAD_JSON;
    int neg = 0;
    if (j->s[j->pos] == '-') { neg = 1; ++j->pos; }
    uint64_t mag = 0;
    pk_status_t st = pk_json_read_u64(j, &mag);
    if (st != PK_OK) return st;
    if (neg) {
        if (mag > (uint64_t)INT64_MAX + 1u) return PK_ERR_OVERFLOW;
        *out = (mag == (uint64_t)INT64_MAX + 1u) ? INT64_MIN : -(int64_t)mag;
    } else {
        if (mag > (uint64_t)INT64_MAX) return PK_ERR_OVERFLOW;
        *out = (int64_t)mag;
    }
    return PK_OK;
}

static pk_status_t pk_json_read_bool(pk_json_t* j, int32_t* out) {
    pk_json_skip_ws(j);
    if (j->pos + 4u <= j->len && pk_strncmp(j->s + j->pos, "true", 4u) == 0) {
        j->pos += 4u; *out = 1; return PK_OK;
    }
    if (j->pos + 5u <= j->len && pk_strncmp(j->s + j->pos, "false", 5u) == 0) {
        j->pos += 5u; *out = 0; return PK_OK;
    }
    return PK_ERR_BAD_JSON;
}

static pk_status_t pk_json_skip_value(pk_json_t* j) {
    if (j->depth >= PK_JSON_MAX_DEPTH) return PK_ERR_BAD_JSON;
    int ch = pk_json_peek(j);
    if (ch < 0) return PK_ERR_BAD_JSON;
    if (ch == '"') {
        char* tmp = NULL;
        pk_status_t st = pk_json_read_string(j, &tmp, NULL);
        pk_free_mem(tmp);
        return st;
    }
    if (ch == '{') {
        ++j->pos;
        ++j->depth;
        if (pk_json_peek(j) == '}') { ++j->pos; --j->depth; return PK_OK; }
        pk_strset_t seen = { NULL, 0, 0 };
        for (;;) {
            char* k = NULL;
            pk_status_t st = pk_json_read_string(j, &k, NULL);
            if (st != PK_OK) { pk_strset_free(&seen); --j->depth; return st; }
            st = pk_strset_insert(&seen, k);
            pk_free_mem(k);
            if (st != PK_OK) { pk_strset_free(&seen); --j->depth; return st; }
            if (!pk_json_expect(j, ':')) { pk_strset_free(&seen); --j->depth; return PK_ERR_BAD_JSON; }
            st = pk_json_skip_value(j);
            if (st != PK_OK) { pk_strset_free(&seen); --j->depth; return st; }
            int nx = pk_json_peek(j);
            if (nx == ',') { ++j->pos; continue; }
            if (nx == '}') { ++j->pos; pk_strset_free(&seen); --j->depth; return PK_OK; }
            pk_strset_free(&seen);
            --j->depth;
            return PK_ERR_BAD_JSON;
        }
    }
    if (ch == '[') {
        ++j->pos;
        ++j->depth;
        if (pk_json_peek(j) == ']') { ++j->pos; --j->depth; return PK_OK; }
        for (;;) {
            pk_status_t st = pk_json_skip_value(j);
            if (st != PK_OK) { --j->depth; return st; }
            int nx = pk_json_peek(j);
            if (nx == ',') { ++j->pos; continue; }
            if (nx == ']') { ++j->pos; --j->depth; return PK_OK; }
            --j->depth;
            return PK_ERR_BAD_JSON;
        }
    }
    if (ch == 't' && j->pos + 4u <= j->len && pk_strncmp(j->s + j->pos, "true", 4u) == 0) {
        j->pos += 4u; return PK_OK;
    }
    if (ch == 'f' && j->pos + 5u <= j->len && pk_strncmp(j->s + j->pos, "false", 5u) == 0) {
        j->pos += 5u; return PK_OK;
    }
    if (ch == 'n' && j->pos + 4u <= j->len && pk_strncmp(j->s + j->pos, "null", 4u) == 0) {
        j->pos += 4u; return PK_OK;
    }
    if (ch == '-' || (ch >= '0' && ch <= '9')) {
        if (j->s[j->pos] == '-') ++j->pos;
        if (j->pos >= j->len || j->s[j->pos] < '0' || j->s[j->pos] > '9') return PK_ERR_BAD_JSON;
        if (j->s[j->pos] == '0') {
            ++j->pos;
            if (j->pos < j->len && j->s[j->pos] >= '0' && j->s[j->pos] <= '9') return PK_ERR_BAD_JSON;
        } else {
            while (j->pos < j->len && j->s[j->pos] >= '0' && j->s[j->pos] <= '9') ++j->pos;
        }
        if (j->pos < j->len && j->s[j->pos] == '.') {
            ++j->pos;
            if (j->pos >= j->len || j->s[j->pos] < '0' || j->s[j->pos] > '9') return PK_ERR_BAD_JSON;
            while (j->pos < j->len && j->s[j->pos] >= '0' && j->s[j->pos] <= '9') ++j->pos;
        }
        if (j->pos < j->len && (j->s[j->pos] == 'e' || j->s[j->pos] == 'E')) {
            ++j->pos;
            if (j->pos < j->len && (j->s[j->pos] == '+' || j->s[j->pos] == '-')) ++j->pos;
            if (j->pos >= j->len || j->s[j->pos] < '0' || j->s[j->pos] > '9') return PK_ERR_BAD_JSON;
            while (j->pos < j->len && j->s[j->pos] >= '0' && j->s[j->pos] <= '9') ++j->pos;
        }
        return PK_OK;
    }
    return PK_ERR_BAD_JSON;
}

/* ---------------- Safetensors Metadata & Tensor Parsing ---------------- */

static int pk_parse_dtype(const char* s, pk_dtype_t* out_dt, uint32_t* out_elem_bytes) {
    if (!s) return 0;
    if (pk_strcmp(s, "F16") == 0)  { *out_dt = PK_DTYPE_F16;  *out_elem_bytes = 2u; return 1; }
    if (pk_strcmp(s, "BF16") == 0) { *out_dt = PK_DTYPE_BF16; *out_elem_bytes = 2u; return 1; }
    if (pk_strcmp(s, "F32") == 0)  { *out_dt = PK_DTYPE_F32;  *out_elem_bytes = 4u; return 1; }
    if (pk_strcmp(s, "F64") == 0)  { *out_dt = PK_DTYPE_F64;  *out_elem_bytes = 8u; return 1; }
    /* Recognize standard safetensors non-float dtypes for strict bounds validation */
    if (pk_strcmp(s, "BOOL") == 0 || pk_strcmp(s, "U8") == 0 || pk_strcmp(s, "I8") == 0 ||
        pk_strcmp(s, "F8_E4M3") == 0 || pk_strcmp(s, "F8_E5M2") == 0) {
        *out_dt = PK_DTYPE_OTHER; *out_elem_bytes = 1u; return 1;
    }
    if (pk_strcmp(s, "U16") == 0 || pk_strcmp(s, "I16") == 0) {
        *out_dt = PK_DTYPE_OTHER; *out_elem_bytes = 2u; return 1;
    }
    if (pk_strcmp(s, "U32") == 0 || pk_strcmp(s, "I32") == 0) {
        *out_dt = PK_DTYPE_OTHER; *out_elem_bytes = 4u; return 1;
    }
    if (pk_strcmp(s, "U64") == 0 || pk_strcmp(s, "I64") == 0) {
        *out_dt = PK_DTYPE_OTHER; *out_elem_bytes = 8u; return 1;
    }
    return 0;
}

static pk_status_t pk_key_add_meta(pk_key_t* key, char* k, char* v) {
    /* Fail closed on duplicate metadata keys */
    for (uint32_t i = 0; i < key->num_meta; ++i) {
        if (pk_strcmp(key->meta[i].key, k) == 0) {
            pk_free_mem(k);
            pk_free_mem(v);
            return PK_ERR_BAD_HEADER;
        }
    }
    if (key->num_meta == key->cap_meta) {
        if (key->cap_meta > UINT32_MAX / 2u) { pk_free_mem(k); pk_free_mem(v); return PK_ERR_OVERFLOW; }
        uint32_t ncap = key->cap_meta ? key->cap_meta * 2u : 32u;
        size_t bytes = 0;
        if (!pk_mul_size_checked((size_t)ncap, sizeof(pk_kv_t), &bytes)) {
            pk_free_mem(k); pk_free_mem(v); return PK_ERR_OVERFLOW;
        }
        pk_kv_t* nm = (pk_kv_t*)pk_realloc(key->meta, bytes);
        if (!nm) { pk_free_mem(k); pk_free_mem(v); return PK_ERR_OOM; }
        key->meta = nm;
        key->cap_meta = ncap;
    }
    key->meta[key->num_meta].key = k;
    key->meta[key->num_meta].val = v;
    key->num_meta++;
    return PK_OK;
}

static const pk_tensor_rec_t* pk_find_tensor_rec(const pk_key_t* key, const char* name) {
    for (uint32_t i = 0; i < key->num_tensors; ++i) {
        if (pk_strcmp(key->tensors[i].name, name) == 0) return &key->tensors[i];
    }
    return NULL;
}

static pk_status_t pk_key_add_tensor(pk_key_t* key, const pk_tensor_rec_t* rec) {
    if (pk_find_tensor_rec(key, rec->name) != NULL) return PK_ERR_BAD_HEADER; /* Reject duplicate tensor names */
    if (key->num_tensors == key->cap_tensors) {
        if (key->cap_tensors > UINT32_MAX / 2u) return PK_ERR_OVERFLOW;
        uint32_t ncap = key->cap_tensors ? key->cap_tensors * 2u : 16u;
        size_t bytes = 0;
        if (!pk_mul_size_checked((size_t)ncap, sizeof(pk_tensor_rec_t), &bytes)) return PK_ERR_OVERFLOW;
        pk_tensor_rec_t* nt = (pk_tensor_rec_t*)pk_realloc(key->tensors, bytes);
        if (!nt) return PK_ERR_OOM;
        key->tensors = nt;
        key->cap_tensors = ncap;
    }
    key->tensors[key->num_tensors++] = *rec;
    return PK_OK;
}

static pk_status_t pk_parse_metadata_object(pk_json_t* j, pk_key_t* key) {
    if (!pk_json_expect(j, '{')) return PK_ERR_BAD_JSON;
    if (pk_json_peek(j) == '}') { ++j->pos; return PK_OK; }
    for (;;) {
        char* mk = NULL;
        char* mv = NULL;
        pk_status_t st = pk_json_read_string(j, &mk, NULL);
        if (st != PK_OK) return st;
        if (!pk_json_expect(j, ':')) { pk_free_mem(mk); return PK_ERR_BAD_JSON; }
        st = pk_json_read_string(j, &mv, NULL);
        if (st != PK_OK) { pk_free_mem(mk); return st; }
        st = pk_key_add_meta(key, mk, mv);
        if (st != PK_OK) return st;
        int nx = pk_json_peek(j);
        if (nx == ',') { ++j->pos; continue; }
        if (nx == '}') { ++j->pos; return PK_OK; }
        return PK_ERR_BAD_JSON;
    }
}

static pk_status_t pk_parse_tensor_object(pk_json_t* j, char* name, uint64_t data_len,
                                          pk_tensor_rec_t* out, pk_error_t* err) {
    pk_memset(out, 0, sizeof(*out));
    out->name = name;
    if (!pk_json_expect(j, '{')) return pk_set_err(err, PK_ERR_BAD_JSON, "tensor descriptor must be JSON object");

    int has_dtype = 0, has_shape = 0, has_offsets = 0;
    if (pk_json_peek(j) == '}') {
        return pk_set_err(err, PK_ERR_BAD_HEADER, "empty tensor descriptor");
    }
    for (;;) {
        char* fk = NULL;
        pk_status_t st = pk_json_read_string(j, &fk, NULL);
        if (st != PK_OK) return pk_set_err(err, st, "malformed field key in tensor descriptor");
        if (!pk_json_expect(j, ':')) {
            pk_free_mem(fk);
            return pk_set_err(err, PK_ERR_BAD_JSON, "expected ':' in tensor descriptor");
        }
        if (pk_strcmp(fk, "dtype") == 0) {
            pk_free_mem(fk);
            if (has_dtype) return pk_set_err(err, PK_ERR_BAD_HEADER, "duplicate dtype field");
            st = pk_json_read_string(j, &out->dtype_str, NULL);
            if (st != PK_OK) return pk_set_err(err, st, "invalid dtype string");
            if (!pk_parse_dtype(out->dtype_str, &out->dtype, &out->elem_bytes)) {
                return pk_set_err(err, PK_ERR_UNSUPPORTED_DTYPE, "unsupported safetensors dtype");
            }
            has_dtype = 1;
        } else if (pk_strcmp(fk, "shape") == 0) {
            pk_free_mem(fk);
            if (has_shape) return pk_set_err(err, PK_ERR_BAD_HEADER, "duplicate shape field");
            if (!pk_json_expect(j, '[')) return pk_set_err(err, PK_ERR_BAD_JSON, "shape must be JSON array");
            out->ndim = 0;
            if (pk_json_peek(j) != ']') {
                for (;;) {
                    if (out->ndim >= 8u) return pk_set_err(err, PK_ERR_BAD_HEADER, "tensor ndim exceeds 8");
                    uint64_t dim = 0;
                    st = pk_json_read_u64(j, &dim);
                    if (st != PK_OK) return pk_set_err(err, st, "invalid non-negative integer in tensor shape");
                    if (dim > (uint64_t)INT64_MAX) return pk_set_err(err, PK_ERR_OVERFLOW, "tensor dim overflow");
                    out->shape[out->ndim++] = dim;
                    int nx = pk_json_peek(j);
                    if (nx == ',') { ++j->pos; continue; }
                    if (nx == ']') break;
                    return pk_set_err(err, PK_ERR_BAD_JSON, "expected ',' or ']' in shape array");
                }
            }
            ++j->pos; /* consume ']' */
            has_shape = 1;
        } else if (pk_strcmp(fk, "data_offsets") == 0) {
            pk_free_mem(fk);
            if (has_offsets) return pk_set_err(err, PK_ERR_BAD_HEADER, "duplicate data_offsets field");
            if (!pk_json_expect(j, '[')) return pk_set_err(err, PK_ERR_BAD_JSON, "data_offsets must be JSON array");
            uint64_t b = 0, e = 0;
            st = pk_json_read_u64(j, &b);
            if (st != PK_OK) return pk_set_err(err, st, "invalid start data_offset");
            if (!pk_json_expect(j, ',')) return pk_set_err(err, PK_ERR_BAD_JSON, "expected ',' in data_offsets");
            st = pk_json_read_u64(j, &e);
            if (st != PK_OK) return pk_set_err(err, st, "invalid end data_offset");
            if (!pk_json_expect(j, ']')) return pk_set_err(err, PK_ERR_BAD_JSON, "data_offsets must have exactly 2 elements");
            out->data_begin = b;
            out->data_end = e;
            has_offsets = 1;
        } else {
            pk_free_mem(fk);
            return pk_set_err(err, PK_ERR_BAD_HEADER, "unexpected field in safetensors tensor descriptor");
        }
        int nx = pk_json_peek(j);
        if (nx == ',') { ++j->pos; continue; }
        if (nx == '}') { ++j->pos; break; }
        return pk_set_err(err, PK_ERR_BAD_JSON, "expected ',' or '}' in tensor descriptor");
    }

    if (!has_dtype || !has_shape || !has_offsets) {
        return pk_set_err(err, PK_ERR_BAD_HEADER, "tensor descriptor missing dtype, shape, or data_offsets");
    }
    uint64_t numel = 1u;
    for (uint32_t d = 0; d < out->ndim; ++d) {
        if (!pk_mul_u64_checked(numel, out->shape[d], &numel)) {
            return pk_set_err(err, PK_ERR_OVERFLOW, "tensor numel overflow");
        }
    }
    out->numel = numel;
    uint64_t expected_bytes = 0;
    if (!pk_mul_u64_checked(numel, (uint64_t)out->elem_bytes, &expected_bytes)) {
        return pk_set_err(err, PK_ERR_OVERFLOW, "tensor byte size overflow");
    }
    if (out->data_end < out->data_begin || out->data_end > data_len) {
        return pk_set_err(err, PK_ERR_BOUNDS, "tensor data_offsets out of file bounds");
    }
    if ((out->data_end - out->data_begin) != expected_bytes) {
        return pk_set_err(err, PK_ERR_BOUNDS, "tensor byte span does not match shape * dtype");
    }
    return PK_OK;
}

typedef struct pk_span {
    uint64_t begin;
    uint64_t end;
} pk_span_t;

static int pk_span_gt(pk_span_t a, pk_span_t b) {
    return (a.begin > b.begin) || (a.begin == b.begin && a.end > b.end);
}

static void pk_span_sift_down(pk_span_t* a, size_t start, size_t end) {
    size_t root = start;
    while (root * 2u + 1u <= end) {
        size_t child = root * 2u + 1u;
        size_t swap = root;
        if (pk_span_gt(a[child], a[swap])) swap = child;
        if (child + 1u <= end && pk_span_gt(a[child + 1u], a[swap])) swap = child + 1u;
        if (swap == root) return;
        pk_span_t tmp = a[root];
        a[root] = a[swap];
        a[swap] = tmp;
        root = swap;
    }
}

static void pk_sort_spans(pk_span_t* a, size_t n) {
    if (n < 2u) return;
    size_t start = n / 2u;
    while (start > 0u) {
        --start;
        pk_span_sift_down(a, start, n - 1u);
    }
    size_t end = n - 1u;
    while (end > 0u) {
        pk_span_t tmp = a[end];
        a[end] = a[0];
        a[0] = tmp;
        --end;
        pk_span_sift_down(a, 0u, end);
    }
}

/* Require exact disjoint global payload coverage across all tensors (including empty tensors). */
static pk_status_t pk_validate_payload_coverage(const pk_key_t* key, pk_error_t* err) {
    if (key->num_tensors == 0u) {
        if (key->data_len != 0u) {
            return pk_set_err(err, PK_ERR_BOUNDS, "safetensors payload has uncovered bytes with zero tensors");
        }
        return PK_OK;
    }
    size_t n = (size_t)key->num_tensors;
    size_t bytes = 0;
    if (!pk_mul_size_checked(n, sizeof(pk_span_t), &bytes)) {
        return pk_set_err(err, PK_ERR_OVERFLOW, "tensor span table overflow");
    }
    pk_span_t* spans = (pk_span_t*)pk_malloc(bytes);
    if (!spans) return pk_set_err(err, PK_ERR_OOM, "out of memory validating tensor spans");
    for (size_t i = 0; i < n; ++i) {
        spans[i].begin = key->tensors[i].data_begin;
        spans[i].end = key->tensors[i].data_end;
    }
    pk_sort_spans(spans, n);
    if (spans[0].begin != 0u) {
        pk_free_mem(spans);
        return pk_set_err(err, PK_ERR_BOUNDS, "safetensors payload has leading uncovered gap");
    }
    for (size_t i = 1u; i < n; ++i) {
        if (spans[i].begin < spans[i - 1u].end) {
            pk_free_mem(spans);
            return pk_set_err(err, PK_ERR_BOUNDS, "safetensors tensor data_offsets overlap");
        }
        if (spans[i].begin > spans[i - 1u].end) {
            pk_free_mem(spans);
            return pk_set_err(err, PK_ERR_BOUNDS, "safetensors tensor data_offsets contain uncovered gap");
        }
    }
    uint64_t final_end = spans[n - 1u].end;
    pk_free_mem(spans);
    if (final_end != key->data_len) {
        return pk_set_err(err, PK_ERR_BOUNDS, "safetensors payload has uncovered trailing bytes");
    }
    return PK_OK;
}

static pk_status_t pk_parse_safetensors_header(pk_key_t* key, const char* hdr_ptr, size_t hdr_len, pk_error_t* err) {
    pk_json_t j;
    j.s = hdr_ptr;
    j.len = hdr_len;
    j.pos = 0;
    j.depth = 0;
    if (!pk_json_expect(&j, '{')) {
        return pk_set_err(err, PK_ERR_BAD_JSON, "safetensors header root must be a JSON object");
    }
    if (pk_json_peek(&j) == '}') {
        ++j.pos;
        pk_json_skip_ws(&j);
        if (j.pos != j.len) return pk_set_err(err, PK_ERR_BAD_JSON, "trailing garbage after safetensors header");
        return pk_validate_payload_coverage(key, err);
    }
    int seen_meta = 0;
    for (;;) {
        char* tname = NULL;
        pk_status_t st = pk_json_read_string(&j, &tname, NULL);
        if (st != PK_OK) return pk_set_err(err, st, "malformed key in safetensors header");
        if (!pk_json_expect(&j, ':')) {
            pk_free_mem(tname);
            return pk_set_err(err, PK_ERR_BAD_JSON, "expected ':' in safetensors header");
        }
        if (pk_strcmp(tname, "__metadata__") == 0) {
            pk_free_mem(tname);
            if (seen_meta) return pk_set_err(err, PK_ERR_BAD_HEADER, "duplicate __metadata__ object");
            seen_meta = 1;
            st = pk_parse_metadata_object(&j, key);
            if (st != PK_OK) return pk_set_err(err, st, "malformed __metadata__ object");
        } else {
            pk_tensor_rec_t rec;
            st = pk_parse_tensor_object(&j, tname, key->data_len, &rec, err);
            if (st != PK_OK) {
                pk_free_mem(rec.name);
                pk_free_mem(rec.dtype_str);
                return st;
            }
            st = pk_key_add_tensor(key, &rec);
            if (st != PK_OK) {
                pk_free_mem(rec.name);
                pk_free_mem(rec.dtype_str);
                return pk_set_err(err, st, st == PK_ERR_OOM ? "out of memory" : "duplicate tensor name in header");
            }
        }
        int nx = pk_json_peek(&j);
        if (nx == ',') { ++j.pos; continue; }
        if (nx == '}') { ++j.pos; break; }
        return pk_set_err(err, PK_ERR_BAD_JSON, "expected ',' or '}' in safetensors header");
    }
    pk_json_skip_ws(&j);
    if (j.pos != j.len) {
        return pk_set_err(err, PK_ERR_BAD_JSON, "trailing non-whitespace bytes after safetensors header JSON");
    }
    return pk_validate_payload_coverage(key, err);
}

/* ---------------- Tensor Decoding & Validation Helpers ---------------- */

static int pk_dtype_is_float(pk_dtype_t dt) {
    return dt == PK_DTYPE_F16 || dt == PK_DTYPE_BF16 || dt == PK_DTYPE_F32 || dt == PK_DTYPE_F64;
}

static pk_status_t pk_decode_tensor_to_f64(const pk_key_t* key, const pk_tensor_rec_t* t,
                                           double** out_arr, pk_error_t* err) {
    if (!pk_dtype_is_float(t->dtype)) {
        return pk_set_err(err, PK_ERR_UNSUPPORTED_DTYPE, "float tensor expected (F16, BF16, F32, or F64)");
    }
    if (t->numel > (uint64_t)(SIZE_MAX / sizeof(double))) {
        return pk_set_err(err, PK_ERR_OVERFLOW, "tensor element count exceeds addressable memory");
    }
    size_t n = (size_t)t->numel;
    double* out = (double*)pk_malloc(n > 0 ? n * sizeof(double) : sizeof(double));
    if (!out) return pk_set_err(err, PK_ERR_OOM, "out of memory decoding tensor");
    const uint8_t* raw = key->data_ptr + t->data_begin;
    if (t->dtype == PK_DTYPE_F16) {
        for (size_t i = 0; i < n; ++i) {
            uint16_t h = pk_read_u16_le(raw + i * 2u);
            if (!pk_fp16_is_finite(h)) { pk_free_mem(out); return pk_set_err(err, PK_ERR_NON_FINITE, "non-finite F16 tensor value"); }
            out[i] = (double)pk_fp16_to_f32(h);
        }
    } else if (t->dtype == PK_DTYPE_BF16) {
        for (size_t i = 0; i < n; ++i) {
            uint16_t b = pk_read_u16_le(raw + i * 2u);
            float f = pk_bf16_to_f32(b);
            if (!pk_isfinite_f32(f)) { pk_free_mem(out); return pk_set_err(err, PK_ERR_NON_FINITE, "non-finite BF16 tensor value"); }
            out[i] = (double)f;
        }
    } else if (t->dtype == PK_DTYPE_F32) {
        for (size_t i = 0; i < n; ++i) {
            float f = pk_read_f32_le(raw + i * 4u);
            if (!pk_isfinite_f32(f)) { pk_free_mem(out); return pk_set_err(err, PK_ERR_NON_FINITE, "non-finite F32 tensor value"); }
            out[i] = (double)f;
        }
    } else { /* F64 */
        for (size_t i = 0; i < n; ++i) {
            double d = pk_read_f64_le(raw + i * 8u);
            if (!pk_isfinite_f64(d)) { pk_free_mem(out); return pk_set_err(err, PK_ERR_NON_FINITE, "non-finite F64 tensor value"); }
            out[i] = d;
        }
    }
    *out_arr = out;
    return PK_OK;
}

static pk_status_t pk_scan_tensor_finite(const pk_key_t* key, const pk_tensor_rec_t* t, pk_error_t* err) {
    if (!pk_dtype_is_float(t->dtype)) {
        return pk_set_err(err, PK_ERR_UNSUPPORTED_DTYPE, "projection matrix must be F16, BF16, F32, or F64");
    }
    const uint8_t* raw = key->data_ptr + t->data_begin;
    size_t n = (size_t)t->numel;
    if (t->dtype == PK_DTYPE_F16) {
        for (size_t i = 0; i < n; ++i) {
            if ((raw[i * 2u + 1u] & 0x7cu) == 0x7cu) {
                return pk_set_err(err, PK_ERR_NON_FINITE, "non-finite F16 weight value");
            }
        }
    } else if (t->dtype == PK_DTYPE_BF16) {
        for (size_t i = 0; i < n; ++i) {
            uint16_t b = pk_read_u16_le(raw + i * 2u);
            if ((b & 0x7f80u) == 0x7f80u) {
                return pk_set_err(err, PK_ERR_NON_FINITE, "non-finite BF16 weight value");
            }
        }
    } else if (t->dtype == PK_DTYPE_F32) {
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = pk_read_u32_le(raw + i * 4u);
            if ((u & 0x7f800000u) == 0x7f800000u) {
                return pk_set_err(err, PK_ERR_NON_FINITE, "non-finite F32 weight value");
            }
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            uint64_t u = pk_read_u64_le(raw + i * 8u);
            if ((u & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) {
                return pk_set_err(err, PK_ERR_NON_FINITE, "non-finite F64 weight value");
            }
        }
    }
    return PK_OK;
}

static pk_status_t pk_parse_layer_dims_json(const char* raw_json, uint32_t** out_dims, uint32_t* out_count) {
    *out_dims = NULL;
    *out_count = 0;
    if (!raw_json || raw_json[0] == '\0') return PK_OK;
    pk_json_t j;
    j.s = raw_json;
    j.len = pk_strlen(raw_json);
    j.pos = 0;
    j.depth = 0;
    if (!pk_json_expect(&j, '[')) return PK_ERR_BAD_JSON;
    uint32_t* dims = NULL;
    uint32_t cnt = 0, cap = 0;
    if (pk_json_peek(&j) != ']') {
        for (;;) {
            uint64_t v = 0;
            pk_status_t st = pk_json_read_u64(&j, &v);
            if (st != PK_OK || v == 0 || v > UINT32_MAX) { pk_free_mem(dims); return PK_ERR_BAD_JSON; }
            if (cnt == cap) {
                uint32_t ncap = cap ? cap * 2u : 16u;
                uint32_t* nd = (uint32_t*)pk_realloc(dims, (size_t)ncap * sizeof(uint32_t));
                if (!nd) { pk_free_mem(dims); return PK_ERR_OOM; }
                dims = nd;
                cap = ncap;
            }
            dims[cnt++] = (uint32_t)v;
            int nx = pk_json_peek(&j);
            if (nx == ',') { ++j.pos; continue; }
            if (nx == ']') break;
            pk_free_mem(dims);
            return PK_ERR_BAD_JSON;
        }
    }
    ++j.pos;
    pk_json_skip_ws(&j);
    if (j.pos != j.len) { pk_free_mem(dims); return PK_ERR_BAD_JSON; }
    *out_dims = dims;
    *out_count = cnt;
    return PK_OK;
}

static void pk_free_branch(pk_branch_t* b) {
    if (!b) return;
    pk_free_mem(b->name);
    pk_free_mem(b->donor_mean);
    pk_free_mem(b->target_mean);
    pk_free_mem(b->col_scale);
    pk_memset(b, 0, sizeof(*b));
}

static pk_status_t pk_init_branch_from_prefix(const pk_key_t* key, const char* prefix, const char* bname,
                                              const char* layer_dims_json, int skip_weight_scan,
                                              pk_branch_t* br, pk_error_t* err) {
    pk_memset(br, 0, sizeof(*br));
    size_t plen = prefix ? pk_strlen(prefix) : 0u;
    if (plen > 96u) return pk_set_err(err, PK_ERR_BAD_HEADER, "branch prefix too long");
    char tname[160];

    /* Build prefixed tensor name */
#define PK_MKNAME(suffix) do { \
    size_t slen_ = pk_strlen(suffix); \
    if (plen + slen_ >= sizeof(tname)) return pk_set_err(err, PK_ERR_BAD_HEADER, "tensor name too long"); \
    if (plen > 0) pk_memcpy(tname, prefix, plen); \
    pk_memcpy(tname + plen, suffix, slen_ + 1u); \
} while (0)

    PK_MKNAME("R");
    const pk_tensor_rec_t* r_t = pk_find_tensor_rec(key, tname);
    PK_MKNAME("U_r");
    const pk_tensor_rec_t* u_t = pk_find_tensor_rec(key, tname);
    PK_MKNAME("V_r");
    const pk_tensor_rec_t* v_t = pk_find_tensor_rec(key, tname);
    PK_MKNAME("W_yue2");
    const pk_tensor_rec_t* wy_t = pk_find_tensor_rec(key, tname);
    PK_MKNAME("W");
    const pk_tensor_rec_t* w_t = pk_find_tensor_rec(key, tname);

    if (r_t) {
        if (r_t->ndim != 2u || r_t->shape[0] == 0 || r_t->shape[1] == 0 ||
            r_t->shape[0] > UINT32_MAX || r_t->shape[1] > UINT32_MAX) {
            return pk_set_err(err, PK_ERR_DIM_MISMATCH, "R must be positive 2D tensor");
        }
        br->layout = PK_LAYOUT_RIDGE_R;
        br->d_in = (uint32_t)r_t->shape[0];
        br->d_out = (uint32_t)r_t->shape[1];
        br->mat_a = r_t;
    } else if (u_t || v_t) {
        if (!u_t || !v_t) {
            return pk_set_err(err, PK_ERR_UNSUPPORTED_LAYOUT, "SVD layout requires both U_r and V_r");
        }
        if (u_t->ndim != 2u || v_t->ndim != 2u || u_t->shape[0] == 0 || u_t->shape[1] == 0 ||
            v_t->shape[1] == 0 || u_t->shape[1] != v_t->shape[0] ||
            u_t->shape[0] > UINT32_MAX || u_t->shape[1] > UINT32_MAX || v_t->shape[1] > UINT32_MAX) {
            return pk_set_err(err, PK_ERR_DIM_MISMATCH, "invalid SVD factor shapes U_r / V_r");
        }
        br->layout = PK_LAYOUT_SVD_UR_VR;
        br->d_in = (uint32_t)u_t->shape[0];
        br->svd_rank = (uint32_t)u_t->shape[1];
        br->d_out = (uint32_t)v_t->shape[1];
        br->mat_a = u_t;
        br->mat_b = v_t;
    } else if (wy_t) {
        if (wy_t->ndim != 2u || wy_t->shape[0] == 0 || wy_t->shape[1] == 0 ||
            wy_t->shape[0] > UINT32_MAX || wy_t->shape[1] > UINT32_MAX) {
            return pk_set_err(err, PK_ERR_DIM_MISMATCH, "W_yue2 must be positive 2D tensor");
        }
        br->layout = PK_LAYOUT_AFFINE_W_YUE2;
        br->d_in = (uint32_t)wy_t->shape[0];
        br->d_out = (uint32_t)wy_t->shape[1];
        br->mat_a = wy_t;
    } else if (w_t) {
        if (w_t->ndim != 2u || w_t->shape[0] == 0 || w_t->shape[1] == 0 ||
            w_t->shape[0] > UINT32_MAX || w_t->shape[1] > UINT32_MAX) {
            return pk_set_err(err, PK_ERR_DIM_MISMATCH, "W must be positive 2D tensor");
        }
        br->layout = PK_LAYOUT_AFFINE_W;
        br->d_in = (uint32_t)w_t->shape[0];
        br->d_out = (uint32_t)w_t->shape[1];
        br->mat_a = w_t;
    } else {
        return pk_set_err(err, PK_ERR_UNSUPPORTED_LAYOUT, "missing projection tensor (R, U_r+V_r, W_yue2, or W)");
    }

    if (!pk_dtype_is_float(br->mat_a->dtype) || (br->mat_b && !pk_dtype_is_float(br->mat_b->dtype))) {
        return pk_set_err(err, PK_ERR_UNSUPPORTED_DTYPE, "projection tensor dtype must be F16, BF16, F32, or F64");
    }
    if (!skip_weight_scan) {
        pk_status_t st = pk_scan_tensor_finite(key, br->mat_a, err);
        if (st != PK_OK) return st;
        if (br->mat_b) {
            st = pk_scan_tensor_finite(key, br->mat_b, err);
            if (st != PK_OK) return st;
        }
    }

    if (bname) {
        br->name = pk_strdup_len(bname, pk_strlen(bname));
        if (!br->name) return pk_set_err(err, PK_ERR_OOM, "out of memory");
    }

    /* donor_mean (optional, defaults to zeros) */
    PK_MKNAME("donor_mean");
    const pk_tensor_rec_t* dm_t = pk_find_tensor_rec(key, tname);
    if (dm_t) {
        if (dm_t->ndim != 1u || dm_t->shape[0] != (uint64_t)br->d_in) {
            pk_free_branch(br);
            return pk_set_err(err, PK_ERR_DIM_MISMATCH, "donor_mean shape mismatch");
        }
        pk_status_t st = pk_decode_tensor_to_f64(key, dm_t, &br->donor_mean, err);
        if (st != PK_OK) { pk_free_branch(br); return st; }
        br->has_donor_mean = 1;
    } else {
        br->donor_mean = (double*)pk_calloc((size_t)br->d_in, sizeof(double));
        if (!br->donor_mean) { pk_free_branch(br); return pk_set_err(err, PK_ERR_OOM, "out of memory"); }
    }

    /* target_mean (or b_yue2 / b for affine layouts) */
    PK_MKNAME("target_mean");
    const pk_tensor_rec_t* tm_t = pk_find_tensor_rec(key, tname);
    if (!tm_t && br->layout == PK_LAYOUT_AFFINE_W_YUE2) {
        PK_MKNAME("b_yue2");
        tm_t = pk_find_tensor_rec(key, tname);
    }
    if (!tm_t && (br->layout == PK_LAYOUT_AFFINE_W || br->layout == PK_LAYOUT_AFFINE_W_YUE2)) {
        PK_MKNAME("b");
        tm_t = pk_find_tensor_rec(key, tname);
    }
    if (tm_t) {
        if (tm_t->ndim != 1u || tm_t->shape[0] != (uint64_t)br->d_out) {
            pk_free_branch(br);
            return pk_set_err(err, PK_ERR_DIM_MISMATCH, "target_mean / bias shape mismatch");
        }
        pk_status_t st = pk_decode_tensor_to_f64(key, tm_t, &br->target_mean, err);
        if (st != PK_OK) { pk_free_branch(br); return st; }
        br->has_target_mean = 1;
    } else {
        br->target_mean = (double*)pk_calloc((size_t)br->d_out, sizeof(double));
        if (!br->target_mean) { pk_free_branch(br); return pk_set_err(err, PK_ERR_OOM, "out of memory"); }
    }

    /* scale (optional scalar or [1], defaults to 1.0) */
    br->scale = 1.0;
    PK_MKNAME("scale");
    const pk_tensor_rec_t* sc_t = pk_find_tensor_rec(key, tname);
    if (sc_t) {
        if (sc_t->numel != 1u) {
            pk_free_branch(br);
            return pk_set_err(err, PK_ERR_DIM_MISMATCH, "scale tensor must have exactly 1 element");
        }
        double* sc_arr = NULL;
        pk_status_t st = pk_decode_tensor_to_f64(key, sc_t, &sc_arr, err);
        if (st != PK_OK) { pk_free_branch(br); return st; }
        br->scale = sc_arr[0];
        pk_free_mem(sc_arr);
    }

    /* Optional per_layer_scale */
    PK_MKNAME("per_layer_scale");
    const pk_tensor_rec_t* pls_t = pk_find_tensor_rec(key, tname);
    if (pls_t) {
        if (pls_t->ndim != 1u || pls_t->shape[0] == 0 || pls_t->shape[0] > br->d_out) {
            pk_free_branch(br);
            return pk_set_err(err, PK_ERR_DIM_MISMATCH, "invalid per_layer_scale shape");
        }
        double* pls = NULL;
        pk_status_t st = pk_decode_tensor_to_f64(key, pls_t, &pls, err);
        if (st != PK_OK) { pk_free_branch(br); return st; }
        uint32_t n_layers = (uint32_t)pls_t->shape[0];
        uint32_t* ldims = NULL;
        uint32_t lcount = 0;
        if (layer_dims_json && layer_dims_json[0] != '\0') {
            st = pk_parse_layer_dims_json(layer_dims_json, &ldims, &lcount);
            if (st != PK_OK || lcount != n_layers) {
                pk_free_mem(pls); pk_free_mem(ldims); pk_free_branch(br);
                return pk_set_err(err, PK_ERR_DIM_MISMATCH, "layer_dims_json incompatible with per_layer_scale");
            }
        }
        br->col_scale = (double*)pk_malloc((size_t)br->d_out * sizeof(double));
        if (!br->col_scale) {
            pk_free_mem(pls); pk_free_mem(ldims); pk_free_branch(br);
            return pk_set_err(err, PK_ERR_OOM, "out of memory");
        }
        uint32_t off = 0;
        if (ldims) {
            for (uint32_t li = 0; li < n_layers; ++li) {
                if (ldims[li] > br->d_out - off) {
                    pk_free_mem(pls); pk_free_mem(ldims); pk_free_branch(br);
                    return pk_set_err(err, PK_ERR_DIM_MISMATCH, "layer_dims sum exceeds d_out");
                }
                for (uint32_t k = 0; k < ldims[li]; ++k) br->col_scale[off++] = pls[li];
            }
            if (off != br->d_out) {
                pk_free_mem(pls); pk_free_mem(ldims); pk_free_branch(br);
                return pk_set_err(err, PK_ERR_DIM_MISMATCH, "layer_dims sum != d_out");
            }
        } else {
            if (br->d_out % n_layers != 0u) {
                pk_free_mem(pls); pk_free_branch(br);
                return pk_set_err(err, PK_ERR_DIM_MISMATCH, "d_out not divisible by per_layer_scale length");
            }
            uint32_t chunk = br->d_out / n_layers;
            for (uint32_t li = 0; li < n_layers; ++li) {
                for (uint32_t k = 0; k < chunk; ++k) br->col_scale[off++] = pls[li];
            }
        }
        pk_free_mem(pls);
        pk_free_mem(ldims);
        br->has_per_layer_scale = 1;
    }

#undef PK_MKNAME
    return PK_OK;
}

static const char* pk_meta_first(const pk_key_t* key, const char* k1, const char* k2, const char* k3, const char* k4) {
    const char* keys[4] = { k1, k2, k3, k4 };
    for (int i = 0; i < 4; ++i) {
        if (!keys[i]) continue;
        const char* v = pk_get_metadata(key, keys[i]);
        if (v && v[0] != '\0') return v;
    }
    return NULL;
}

/* Validate optional sidecar JSON metadata against loaded key (fail-closed) */
static pk_status_t pk_validate_sidecar_json(pk_key_t* key, const char* json_text, size_t json_len, pk_error_t* err) {
    if (!json_text || json_len == 0u) {
        return pk_set_err(err, PK_ERR_BAD_JSON, "empty sidecar metadata JSON");
    }
    pk_json_t j;
    j.s = json_text;
    j.len = json_len;
    j.pos = 0;
    j.depth = 0;
    if (!pk_json_expect(&j, '{')) {
        return pk_set_err(err, PK_ERR_BAD_JSON, "sidecar metadata JSON root must be an object");
    }
    if (pk_json_peek(&j) == '}') {
        ++j.pos;
        pk_json_skip_ws(&j);
        return (j.pos == j.len) ? PK_OK : pk_set_err(err, PK_ERR_BAD_JSON, "trailing bytes in sidecar JSON");
    }
    pk_strset_t seen = { NULL, 0, 0 };
    for (;;) {
        char* k = NULL;
        pk_status_t st = pk_json_read_string(&j, &k, NULL);
        if (st != PK_OK) { pk_strset_free(&seen); return pk_set_err(err, st, "malformed key in sidecar JSON"); }
        st = pk_strset_insert(&seen, k);
        if (st != PK_OK) {
            pk_free_mem(k);
            pk_strset_free(&seen);
            return pk_set_err(err, st, st == PK_ERR_OOM ? "out of memory" : "duplicate key in sidecar JSON");
        }
        if (!pk_json_expect(&j, ':')) {
            pk_free_mem(k);
            pk_strset_free(&seen);
            return pk_set_err(err, PK_ERR_BAD_JSON, "expected ':' in sidecar JSON");
        }

        int ch = pk_json_peek(&j);
        if (ch == 'n' && j.pos + 4u <= j.len && pk_strncmp(j.s + j.pos, "null", 4u) == 0) {
            j.pos += 4u;
            pk_free_mem(k);
        } else if (pk_strcmp(k, "sha256") == 0 || pk_strcmp(k, "cartridge_sha256") == 0) {
            char* sv = NULL;
            st = pk_json_read_string(&j, &sv, NULL);
            pk_free_mem(k);
            if (st != PK_OK) { pk_strset_free(&seen); return pk_set_err(err, PK_ERR_METADATA_CONFLICT, "sidecar sha256 must be string"); }
            char norm[65];
            int ok = pk_normalize_sha256_hex(sv, norm);
            pk_free_mem(sv);
            if (!ok) { pk_strset_free(&seen); return pk_set_err(err, PK_ERR_METADATA_CONFLICT, "sidecar sha256 is not valid 64-char hex"); }
            if (pk_strcmp(norm, key->sha256) != 0) {
                pk_strset_free(&seen);
                return pk_set_err(err, PK_ERR_SHA256_MISMATCH, "sidecar SHA-256 does not match loaded safetensors");
            }
        } else if (pk_strcmp(k, "d_donor") == 0 || pk_strcmp(k, "d_in") == 0 ||
                   pk_strcmp(k, "d_target") == 0 || pk_strcmp(k, "d_out") == 0 ||
                   pk_strcmp(k, "svd_rank") == 0) {
            uint64_t val = 0;
            if (ch == '"') {
                char* sv = NULL;
                st = pk_json_read_string(&j, &sv, NULL);
                if (st == PK_OK) {
                    pk_json_t sub = { sv, pk_strlen(sv), 0, 0 };
                    st = pk_json_read_u64(&sub, &val);
                    if (st == PK_OK && sub.pos != sub.len) st = PK_ERR_BAD_JSON;
                }
                pk_free_mem(sv);
            } else {
                st = pk_json_read_u64(&j, &val);
            }
            if (st != PK_OK) { pk_free_mem(k); pk_strset_free(&seen); return pk_set_err(err, PK_ERR_METADATA_CONFLICT, "invalid sidecar dim integer"); }
            uint64_t actual = 0;
            int check = 1;
            if (pk_strcmp(k, "d_donor") == 0 || pk_strcmp(k, "d_in") == 0) actual = key->primary.d_in;
            else if (pk_strcmp(k, "d_target") == 0 || pk_strcmp(k, "d_out") == 0) actual = key->primary.d_out;
            else { actual = key->primary.svd_rank; check = (key->primary.svd_rank > 0); }
            pk_free_mem(k);
            if (check && val != actual) {
                pk_strset_free(&seen);
                return pk_set_err(err, PK_ERR_DIM_MISMATCH, "sidecar dimension contradicts safetensors shape");
            }
        } else if (pk_strcmp(k, "forbidden_coord_d2027_zero_masked") == 0) {
            int32_t bv = 0;
            st = pk_json_read_bool(&j, &bv);
            pk_free_mem(k);
            if (st != PK_OK) { pk_strset_free(&seen); return pk_set_err(err, PK_ERR_METADATA_CONFLICT, "forbidden_coord_d2027_zero_masked must be boolean"); }
            if (bv) key->forbidden_coord_d2027_zero_masked = 1;
        } else if (pk_strcmp(k, "cartridge_id") == 0) {
            char* sv = NULL;
            st = pk_json_read_string(&j, &sv, NULL);
            pk_free_mem(k);
            if (st != PK_OK) { pk_strset_free(&seen); return pk_set_err(err, PK_ERR_METADATA_CONFLICT, "cartridge_id must be string"); }
            if (key->cartridge_id[0] != '\0' && sv[0] != '\0' && pk_strcmp(key->cartridge_id, sv) != 0) {
                pk_free_mem(sv);
                pk_strset_free(&seen);
                return pk_set_err(err, PK_ERR_METADATA_CONFLICT, "sidecar cartridge_id contradicts embedded cartridge_id");
            }
            if (sv[0] != '\0') pk_copy_str(key->cartridge_id, sizeof(key->cartridge_id), sv);
            pk_free_mem(sv);
        } else {
            pk_free_mem(k);
            st = pk_json_skip_value(&j);
            if (st != PK_OK) { pk_strset_free(&seen); return pk_set_err(err, st, "malformed value in sidecar JSON"); }
        }

        int nx = pk_json_peek(&j);
        if (nx == ',') { ++j.pos; continue; }
        if (nx == '}') { ++j.pos; break; }
        pk_strset_free(&seen);
        return pk_set_err(err, PK_ERR_BAD_JSON, "expected ',' or '}' in sidecar JSON");
    }
    pk_strset_free(&seen);
    pk_json_skip_ws(&j);
    if (j.pos != j.len) return pk_set_err(err, PK_ERR_BAD_JSON, "trailing bytes in sidecar JSON");
    return PK_OK;
}

/* ---------------- Key Loading & Lifecycle ---------------- */

PK_API void pk_free(pk_key_t* key) {
    if (!key) return;
    pk_free_branch(&key->primary);
    if (key->has_pooled) pk_free_branch(&key->pooled);
    for (uint32_t i = 0; i < key->num_extra_branches; ++i) {
        pk_free_branch(&key->extra_branches[i]);
    }
    pk_free_mem(key->extra_branches);
    pk_free_mem(key->prefix_embeds);
    pk_free_mem(key->suffix_embeds);
    pk_free_mem(key->sink_embedding);
    for (uint32_t i = 0; i < key->num_meta; ++i) {
        pk_free_mem(key->meta[i].key);
        pk_free_mem(key->meta[i].val);
    }
    pk_free_mem(key->meta);
    for (uint32_t i = 0; i < key->num_tensors; ++i) {
        pk_free_mem(key->tensors[i].name);
        pk_free_mem(key->tensors[i].dtype_str);
    }
    pk_free_mem(key->tensors);
    pk_free_mem(key->owned_buf);
    pk_free_mem(key);
}

static pk_status_t pk_load_buffer_internal(uint8_t* owned_buf, const uint8_t* raw_buf, size_t len,
                                           const pk_load_options_t* opts, pk_key_t** out_key, pk_error_t* err) {
    if (!out_key) { pk_free_mem(owned_buf); return pk_set_err(err, PK_ERR_INVALID_ARG, "out_key is NULL"); }
    *out_key = NULL;
    if (!raw_buf || len < 8u) {
        pk_free_mem(owned_buf);
        return pk_set_err(err, PK_ERR_TRUNCATED, "safetensors buffer truncated (< 8 bytes)");
    }

    pk_key_t* key = (pk_key_t*)pk_calloc(1u, sizeof(pk_key_t));
    if (!key) { pk_free_mem(owned_buf); return pk_set_err(err, PK_ERR_OOM, "out of memory"); }
    key->owned_buf = owned_buf;
    key->raw_buf = raw_buf;
    key->file_size = len;

    /* Single-pass SHA-256 over the exact consumed bytes (zero TOCTOU) */
    pk_sha256_bytes(raw_buf, len, NULL, key->sha256);
    if (opts && opts->expected_sha256 && opts->expected_sha256[0] != '\0') {
        char norm[65];
        if (!pk_normalize_sha256_hex(opts->expected_sha256, norm)) {
            pk_free(key);
            return pk_set_err(err, PK_ERR_INVALID_ARG, "expected_sha256 must be a valid 64-char hex string");
        }
        if (pk_strcmp(norm, key->sha256) != 0) {
            pk_free(key);
            return pk_set_err(err, PK_ERR_SHA256_MISMATCH, "file SHA-256 does not match expected_sha256");
        }
    }

    /* Parse 8-byte LE header length with overflow-safe bounds checks */
    uint64_t hdr_len = pk_read_u64_le(raw_buf);
    uint64_t max_hdr = (opts && opts->max_header_bytes > 0) ? (uint64_t)opts->max_header_bytes
                                                            : (uint64_t)PK_DEFAULT_MAX_HEADER_BYTES;
    if (hdr_len < 2u || hdr_len > max_hdr || hdr_len > (uint64_t)(len - 8u)) {
        pk_free(key);
        return pk_set_err(err, PK_ERR_BAD_HEADER, "invalid safetensors header length");
    }
    key->data_ptr = raw_buf + 8u + (size_t)hdr_len;
    key->data_len = (uint64_t)len - 8u - hdr_len;

    pk_status_t st = pk_parse_safetensors_header(key, (const char*)(raw_buf + 8u), (size_t)hdr_len, err);
    if (st != PK_OK) { pk_free(key); return st; }

    /* Fail-closed rejection of negative-space anti-cartridge layouts (#965) */
    if (pk_find_tensor_rec(key, "U_bad") != NULL) {
        pk_free(key);
        return pk_set_err(err, PK_ERR_UNSUPPORTED_LAYOUT, "negative-space anti-cartridge (U_bad) rejected fail-closed");
    }

    int skip_scan = (opts && opts->skip_weight_finiteness_scan != 0) ? 1 : 0;
    const char* ldims_json = pk_get_metadata(key, "layer_dims_json");
    st = pk_init_branch_from_prefix(key, "", NULL, ldims_json, skip_scan, &key->primary, err);
    if (st != PK_OK) { pk_free(key); return st; }

    if (opts && opts->expected_in_dim > 0 && key->primary.d_in != opts->expected_in_dim) {
        pk_free(key);
        return pk_set_err(err, PK_ERR_DIM_MISMATCH, "key d_in does not match expected_in_dim");
    }

    /* Optional pooled branch ("pooled." or "pooled_") */
    if (pk_find_tensor_rec(key, "pooled.R") != NULL) {
        st = pk_init_branch_from_prefix(key, "pooled.", "pooled", NULL, skip_scan, &key->pooled, err);
        if (st != PK_OK) { pk_free(key); return st; }
        key->has_pooled = 1;
    } else if (pk_find_tensor_rec(key, "pooled_R") != NULL) {
        st = pk_init_branch_from_prefix(key, "pooled_", "pooled", NULL, skip_scan, &key->pooled, err);
        if (st != PK_OK) { pk_free(key); return st; }
        key->has_pooled = 1;
    }

    /* Optional extra named branches ("branch.<name>.R") */
    for (uint32_t i = 0; i < key->num_tensors; ++i) {
        const char* tn = key->tensors[i].name;
        size_t tlen = pk_strlen(tn);
        if (tlen > 9u && pk_strncmp(tn, "branch.", 7u) == 0 && pk_strcmp(tn + tlen - 2u, ".R") == 0) {
            size_t nlen = tlen - 9u;
            if (nlen == 0 || nlen > 80u) continue;
            char bname[96];
            char pref[112];
            pk_memcpy(bname, tn + 7u, nlen);
            bname[nlen] = '\0';
            pk_memcpy(pref, "branch.", 7u);
            pk_memcpy(pref + 7u, bname, nlen);
            pref[7u + nlen] = '.';
            pref[8u + nlen] = '\0';
            pk_branch_t* nb = (pk_branch_t*)pk_realloc(
                key->extra_branches, (size_t)(key->num_extra_branches + 1u) * sizeof(pk_branch_t));
            if (!nb) { pk_free(key); return pk_set_err(err, PK_ERR_OOM, "out of memory"); }
            key->extra_branches = nb;
            st = pk_init_branch_from_prefix(key, pref, bname, NULL, skip_scan,
                                            &key->extra_branches[key->num_extra_branches], err);
            if (st != PK_OK) { pk_free(key); return st; }
            key->num_extra_branches++;
        }
    }

    /* Optional prefix_embeds, suffix_embeds, sink_embedding */
    const pk_tensor_rec_t* pre_t = pk_find_tensor_rec(key, "prefix_embeds");
    if (pre_t) {
        if (pre_t->ndim != 2u || pre_t->shape[1] != (uint64_t)key->primary.d_out || pre_t->shape[0] > UINT32_MAX) {
            pk_free(key);
            return pk_set_err(err, PK_ERR_DIM_MISMATCH, "prefix_embeds shape incompatible with d_out");
        }
        st = pk_decode_tensor_to_f64(key, pre_t, &key->prefix_embeds, err);
        if (st != PK_OK) { pk_free(key); return st; }
        key->prefix_tokens = (uint32_t)pre_t->shape[0];
    }
    const pk_tensor_rec_t* suf_t = pk_find_tensor_rec(key, "suffix_embeds");
    if (suf_t) {
        if (suf_t->ndim != 2u || suf_t->shape[1] != (uint64_t)key->primary.d_out || suf_t->shape[0] > UINT32_MAX) {
            pk_free(key);
            return pk_set_err(err, PK_ERR_DIM_MISMATCH, "suffix_embeds shape incompatible with d_out");
        }
        st = pk_decode_tensor_to_f64(key, suf_t, &key->suffix_embeds, err);
        if (st != PK_OK) { pk_free(key); return st; }
        key->suffix_tokens = (uint32_t)suf_t->shape[0];
    }
    const pk_tensor_rec_t* sink_t = pk_find_tensor_rec(key, "sink_embedding");
    if (sink_t) {
        if (sink_t->numel != (uint64_t)key->primary.d_out) {
            pk_free(key);
            return pk_set_err(err, PK_ERR_DIM_MISMATCH, "sink_embedding numel incompatible with d_out");
        }
        st = pk_decode_tensor_to_f64(key, sink_t, &key->sink_embedding, err);
        if (st != PK_OK) { pk_free(key); return st; }
        key->has_sink = 1;
    }

    /* Populate normalized metadata summary fields */
    const char* def_fmt = "platos_key_v1";
    if (key->primary.layout == PK_LAYOUT_SVD_UR_VR) def_fmt = "platos_key_svd_v1";
    else if (key->primary.layout == PK_LAYOUT_AFFINE_W_YUE2) def_fmt = "omni946-inkling-yue2-key/v1";
    else if (key->primary.layout == PK_LAYOUT_AFFINE_W) def_fmt = "affine_wb";

    const char* v = NULL;
    v = pk_meta_first(key, "format", NULL, NULL, NULL);
    pk_copy_str(key->format, sizeof(key->format), v ? v : def_fmt);
    v = pk_meta_first(key, "schema_version", NULL, NULL, NULL);
    pk_copy_str(key->schema_version, sizeof(key->schema_version), v ? v : "");
    v = pk_meta_first(key, "target_id", NULL, NULL, NULL);
    pk_copy_str(key->target_id, sizeof(key->target_id), v ? v : "unknown");
    v = pk_meta_first(key, "tap_spec", "target_tap", NULL, NULL);
    pk_copy_str(key->tap_spec, sizeof(key->tap_spec), v ? v : "concat_all4");
    v = pk_meta_first(key, "method", "solver", NULL, NULL);
    pk_copy_str(key->method, sizeof(key->method), v ? v : "unknown");
    v = pk_meta_first(key, "donor_model_id", "donor_model", "source_model", "model_id");
    pk_copy_str(key->donor_model, sizeof(key->donor_model), v ? v : "");
    v = pk_meta_first(key, "target_model", NULL, NULL, NULL);
    pk_copy_str(key->target_model, sizeof(key->target_model), v ? v : "");
    v = pk_meta_first(key, "cartridge_id", NULL, NULL, NULL);
    pk_copy_str(key->cartridge_id, sizeof(key->cartridge_id), v ? v : "");

    v = pk_get_metadata(key, "sink_mode");
    key->sink_mode = (v && pk_strcmp(v, "prepend") == 0) ? PK_SINK_PREPEND : PK_SINK_REPLACE_TOKEN0;

    v = pk_get_metadata(key, "pooled_donor_pooling");
    key->pooled_donor_pooling = (v && pk_strcmp(v, "last") == 0) ? PK_POOL_LAST : PK_POOL_MEAN;

    v = pk_get_metadata(key, "forbidden_coord_d2027_zero_masked");
    if (v && (pk_strcasecmp_ascii(v, "true") == 0 || pk_strcmp(v, "1") == 0)) {
        key->forbidden_coord_d2027_zero_masked = 1;
    } else {
        const char* ds = pk_get_metadata(key, "deployment_spec");
        if (ds && ds[0] != '\0') {
            pk_json_t dj = { ds, pk_strlen(ds), 0, 0 };
            if (pk_json_expect(&dj, '{') && pk_json_peek(&dj) != '}') {
                for (;;) {
                    char* dk = NULL;
                    if (pk_json_read_string(&dj, &dk, NULL) != PK_OK) break;
                    if (!pk_json_expect(&dj, ':')) { pk_free_mem(dk); break; }
                    if (pk_strcmp(dk, "forbidden_coord_d2027_zero_masked") == 0) {
                        int32_t bv = 0;
                        if (pk_json_read_bool(&dj, &bv) == PK_OK && bv) key->forbidden_coord_d2027_zero_masked = 1;
                    } else if (pk_json_skip_value(&dj) != PK_OK) {
                        pk_free_mem(dk);
                        break;
                    }
                    pk_free_mem(dk);
                    int dnx = pk_json_peek(&dj);
                    if (dnx == ',') { ++dj.pos; continue; }
                    break;
                }
            }
        }
    }

    if (opts && (opts->sidecar_json != NULL || opts->sidecar_json_len > 0u)) {
        if (!opts->sidecar_json) {
            pk_free(key);
            return pk_set_err(err, PK_ERR_INVALID_ARG, "sidecar_json is NULL with non-zero sidecar_json_len");
        }
        size_t slen = (opts->sidecar_json_len > 0u) ? opts->sidecar_json_len : pk_strlen(opts->sidecar_json);
        if (slen == 0u) {
            pk_free(key);
            return pk_set_err(err, PK_ERR_BAD_JSON, "empty sidecar JSON");
        }
        st = pk_validate_sidecar_json(key, opts->sidecar_json, slen, err);
        if (st != PK_OK) { pk_free(key); return st; }
    }

    *out_key = key;
    return PK_OK;
}

PK_API pk_status_t pk_load_memory(const void* data, size_t len, const pk_load_options_t* opts,
                                  pk_key_t** out_key, pk_error_t* err) {
    if (!data || len < 8u) {
        if (out_key) *out_key = NULL;
        return pk_set_err(err, PK_ERR_TRUNCATED, "safetensors memory buffer is NULL or < 8 bytes");
    }
    if (opts && opts->borrow_memory) {
        return pk_load_buffer_internal(NULL, (const uint8_t*)data, len, opts, out_key, err);
    }
    uint8_t* copy = (uint8_t*)pk_malloc(len);
    if (!copy) {
        if (out_key) *out_key = NULL;
        return pk_set_err(err, PK_ERR_OOM, "out of memory copying safetensors buffer");
    }
    pk_memcpy(copy, data, len);
    return pk_load_buffer_internal(copy, copy, len, opts, out_key, err);
}

#if !defined(PLATOS_KEY_NO_STDIO) && !defined(PLATOS_KEY_WASM_FREESTANDING)
PK_API pk_status_t pk_load_file(const char* path, const pk_load_options_t* opts,
                                pk_key_t** out_key, pk_error_t* err) {
    if (!path || path[0] == '\0' || !out_key) {
        if (out_key) *out_key = NULL;
        return pk_set_err(err, PK_ERR_INVALID_ARG, "invalid path or out_key");
    }
    *out_key = NULL;
    FILE* f = NULL;
#if defined(_MSC_VER)
    if (fopen_s(&f, path, "rb") != 0) f = NULL;
#else
    f = fopen(path, "rb");
#endif
    if (!f) return pk_set_err(err, PK_ERR_IO, "cannot open safetensors file");

    /* Single-pass read to avoid TOCTOU and 32-bit long ftell limits */
    size_t cap = 65536u;
    if (fseek(f, 0, SEEK_END) == 0) {
        long sz = ftell(f);
        if (sz > 0) {
            size_t sz_u = (size_t)sz;
            if (sz_u < (SIZE_MAX / 2u)) cap = sz_u;
        }
        (void)fseek(f, 0, SEEK_SET);
    }
    uint8_t* buf = (uint8_t*)pk_malloc(cap > 0 ? cap : 65536u);
    if (!buf) { fclose(f); return pk_set_err(err, PK_ERR_OOM, "out of memory reading safetensors file"); }
    size_t len = 0;
    for (;;) {
        if (len == cap) {
            size_t ncap = (cap < 1048576u) ? (cap * 2u) : (cap + (cap / 2u));
            if (ncap <= cap) { pk_free_mem(buf); fclose(f); return pk_set_err(err, PK_ERR_OOM, "file too large"); }
            uint8_t* nb = (uint8_t*)pk_realloc(buf, ncap);
            if (!nb) { pk_free_mem(buf); fclose(f); return pk_set_err(err, PK_ERR_OOM, "out of memory growing buffer"); }
            buf = nb;
            cap = ncap;
        }
        size_t got = fread(buf + len, 1u, cap - len, f);
        len += got;
        if (got == 0) {
            if (ferror(f)) {
                pk_free_mem(buf);
                fclose(f);
                return pk_set_err(err, PK_ERR_IO, "read error on safetensors file");
            }
            break;
        }
    }
    fclose(f);
    return pk_load_buffer_internal(buf, buf, len, opts, out_key, err);
}
#endif

/* ---------------- Introspection ---------------- */

PK_API pk_status_t pk_get_info(const pk_key_t* key, pk_info_t* out_info) {
    if (!key || !out_info) return PK_ERR_INVALID_ARG;
    pk_memset(out_info, 0, sizeof(*out_info));
    out_info->layout = key->primary.layout;
    out_info->weight_dtype = key->primary.mat_a ? key->primary.mat_a->dtype : PK_DTYPE_UNKNOWN;
    out_info->d_in = key->primary.d_in;
    out_info->d_out = key->primary.d_out;
    out_info->svd_rank = key->primary.svd_rank;
    out_info->pooled_d_in = key->has_pooled ? key->pooled.d_in : 0u;
    out_info->pooled_d_out = key->has_pooled ? key->pooled.d_out : 0u;
    out_info->num_extra_branches = key->num_extra_branches;
    out_info->prefix_tokens = key->prefix_tokens;
    out_info->suffix_tokens = key->suffix_tokens;
    out_info->num_tensors = key->num_tensors;
    out_info->num_metadata = key->num_meta;
    out_info->file_size = (uint64_t)key->file_size;
    out_info->scale = key->primary.scale;
    out_info->has_donor_mean = key->primary.has_donor_mean;
    out_info->has_target_mean = key->primary.has_target_mean;
    out_info->has_per_layer_scale = key->primary.has_per_layer_scale;
    out_info->has_pooled_branch = key->has_pooled;
    out_info->has_sink_embedding = key->has_sink;
    out_info->forbidden_coord_d2027_zero_masked = key->forbidden_coord_d2027_zero_masked;
    out_info->sink_mode = key->sink_mode;
    out_info->pooled_donor_pooling = key->pooled_donor_pooling;
    pk_copy_str(out_info->sha256, sizeof(out_info->sha256), key->sha256);
    pk_copy_str(out_info->format, sizeof(out_info->format), key->format);
    pk_copy_str(out_info->schema_version, sizeof(out_info->schema_version), key->schema_version);
    pk_copy_str(out_info->target_id, sizeof(out_info->target_id), key->target_id);
    pk_copy_str(out_info->tap_spec, sizeof(out_info->tap_spec), key->tap_spec);
    pk_copy_str(out_info->method, sizeof(out_info->method), key->method);
    pk_copy_str(out_info->donor_model, sizeof(out_info->donor_model), key->donor_model);
    pk_copy_str(out_info->target_model, sizeof(out_info->target_model), key->target_model);
    pk_copy_str(out_info->cartridge_id, sizeof(out_info->cartridge_id), key->cartridge_id);
    return PK_OK;
}

PK_API const char* pk_get_metadata(const pk_key_t* key, const char* name) {
    if (!key || !name) return NULL;
    for (uint32_t i = 0; i < key->num_meta; ++i) {
        if (pk_strcmp(key->meta[i].key, name) == 0) return key->meta[i].val;
    }
    return NULL;
}

PK_API pk_status_t pk_get_metadata_at(const pk_key_t* key, uint32_t index,
                                      const char** out_key, const char** out_val) {
    if (!key || index >= key->num_meta) return PK_ERR_NOT_FOUND;
    if (out_key) *out_key = key->meta[index].key;
    if (out_val) *out_val = key->meta[index].val;
    return PK_OK;
}

static void pk_fill_tensor_info(const pk_tensor_rec_t* r, pk_tensor_info_t* out) {
    pk_memset(out, 0, sizeof(*out));
    out->name = r->name;
    out->dtype_str = r->dtype_str;
    out->dtype = r->dtype;
    out->ndim = r->ndim;
    for (uint32_t i = 0; i < r->ndim && i < 8u; ++i) out->shape[i] = r->shape[i];
    out->data_begin = r->data_begin;
    out->data_end = r->data_end;
    out->numel = r->numel;
}

PK_API pk_status_t pk_get_tensor_info(const pk_key_t* key, uint32_t index, pk_tensor_info_t* out_info) {
    if (!key || !out_info) return PK_ERR_INVALID_ARG;
    if (index >= key->num_tensors) return PK_ERR_NOT_FOUND;
    pk_fill_tensor_info(&key->tensors[index], out_info);
    return PK_OK;
}

PK_API pk_status_t pk_find_tensor_info(const pk_key_t* key, const char* name, pk_tensor_info_t* out_info) {
    if (!key || !name || !out_info) return PK_ERR_INVALID_ARG;
    const pk_tensor_rec_t* r = pk_find_tensor_rec(key, name);
    if (!r) return PK_ERR_NOT_FOUND;
    pk_fill_tensor_info(r, out_info);
    return PK_OK;
}

PK_API const char* pk_get_extra_branch_name(const pk_key_t* key, uint32_t index) {
    if (!key || index >= key->num_extra_branches) return NULL;
    return key->extra_branches[index].name;
}

/* ---------------- Built-in Wave A/B Target Registry ---------------- */

static const pk_target_info_t g_pk_targets[] = {
    { "z_image_turbo",     "wave_a", "Tongyi-MAI/Z-Image-Turbo",          2560u,  PK_PAD_UNPADDED,   1u,   1u, 512u, PK_BOOKEND_KEEP_ALL,          0,    0u, -2 },
    { "flux2_klein_4b",    "wave_a", "black-forest-labs/FLUX.2-klein-4B", 7680u,  PK_PAD_MIN_LENGTH, 1u, 512u, 512u, PK_BOOKEND_KEEP_ALL,          0,    0u,  9 },
    { "krea2",             "wave_a", "Qwen/Qwen3-VL-4B-Instruct",        30720u,  PK_PAD_UNPADDED,   1u,   1u, 512u, PK_BOOKEND_DROP_KREA2,        0,    0u,  2 },
    { "flux3_image_klein", "wave_a", "black-forest-labs/flux-3-image-klein", 20480u, PK_PAD_MULTIPLE, 80u, 80u, 560u, PK_BOOKEND_KEEP_ALL,         0,    0u,  4 },
    { "qwen_image_21",     "wave_a", "Qwen/Qwen-Image-2.1",               4096u,  PK_PAD_UNPADDED,   1u,   1u, 512u, PK_BOOKEND_DROP_QWEN_IMAGE21, 0,    0u, 36 },
    { "flux2_klein_9b",    "wave_b", "black-forest-labs/FLUX.2-klein-base-9B", 12288u, PK_PAD_MIN_LENGTH, 1u, 512u, 512u, PK_BOOKEND_KEEP_ALL,     0,    0u,  9 },
    { "flux2_dev",         "wave_b", "black-forest-labs/FLUX.2-dev",     15360u,  PK_PAD_MIN_LENGTH, 1u, 512u, 512u, PK_BOOKEND_KEEP_ALL,          0,    0u, 10 },
    { "p_image_oss",       "wave_b", "PrunaAI/P-Image-OSS",               5120u,  PK_PAD_UNPADDED,   1u,   1u, 512u, PK_BOOKEND_KEEP_ALL,          0,    0u, 13 },
    { "moss_image",        "wave_b", "OpenMOSS-Team/MOSS-Image-Base",     4096u,  PK_PAD_UNPADDED,   1u,   1u, 512u, PK_BOOKEND_KEEP_ALL,          0,    0u, 32 },
    { "flux1_schnell_dev", "wave_b", "black-forest-labs/FLUX.1-schnell",  4096u,  PK_PAD_UNPADDED,   1u,   1u, 512u, PK_BOOKEND_KEEP_ALL,          1,  768u, 24 },
    { "sdxl_base_turbo",   "wave_b", "stabilityai/stable-diffusion-xl-base-1.0", 2048u, PK_PAD_FIXED, 1u, 77u,  77u, PK_BOOKEND_KEEP_ALL,          1, 1280u, -2 }
};

PK_API pk_status_t pk_lookup_target(const char* target_id, pk_target_info_t* out_target) {
    if (!target_id || !out_target) return PK_ERR_INVALID_ARG;
    size_t n = sizeof(g_pk_targets) / sizeof(g_pk_targets[0]);
    for (size_t i = 0; i < n; ++i) {
        if (pk_strcmp(g_pk_targets[i].target_id, target_id) == 0) {
            *out_target = g_pk_targets[i];
            return PK_OK;
        }
    }
    return PK_ERR_NOT_FOUND;
}

static void pk_select_bookends(const pk_key_t* key, uint32_t flags,
                               const double** out_pre, uint32_t* out_pre_n,
                               const double** out_suf, uint32_t* out_suf_n) {
    *out_pre = NULL; *out_pre_n = 0;
    *out_suf = NULL; *out_suf_n = 0;
    if ((flags & PK_FLAG_INCLUDE_BOOKENDS) == 0u) return;

    const double* pre = key->prefix_embeds;
    uint32_t pre_n = key->prefix_tokens;
    const double* suf = key->suffix_embeds;
    uint32_t suf_n = key->suffix_tokens;

    if ((flags & PK_FLAG_BOOKEND_DROP_AUTO) != 0u) {
        pk_target_info_t ti;
        if (pk_lookup_target(key->target_id, &ti) == PK_OK) {
            if (ti.bookend_drop_rule == PK_BOOKEND_DROP_KREA2) {
                pre = NULL;
                pre_n = 0;
            } else if (ti.bookend_drop_rule == PK_BOOKEND_DROP_QWEN_IMAGE21 && pre && pre_n > 3u) {
                pre = pre + (size_t)(pre_n - 3u) * (size_t)key->primary.d_out;
                pre_n = 3u;
            }
        }
    }
    *out_pre = pre; *out_pre_n = pre_n;
    *out_suf = suf; *out_suf_n = suf_n;
}

static int pk_output_seq_len_checked(const pk_key_t* key, uint32_t in_seq_len, uint32_t flags, uint32_t* out_len) {
    if (!key || in_seq_len == 0u) return 0;
    uint32_t n = in_seq_len;
    if ((flags & PK_FLAG_APPLY_SINK) != 0u && key->has_sink && key->sink_mode == PK_SINK_PREPEND) {
        if (!pk_add_u32_checked(n, 1u, &n)) return 0;
    }
    const double *pre = NULL, *suf = NULL;
    uint32_t pre_n = 0, suf_n = 0;
    pk_select_bookends(key, flags, &pre, &pre_n, &suf, &suf_n);
    uint32_t tot = 0;
    if (!pk_add_u32_checked(pre_n, n, &tot)) return 0;
    if (!pk_add_u32_checked(tot, suf_n, &tot)) return 0;
    if (out_len) *out_len = tot;
    return 1;
}

PK_API uint32_t pk_output_seq_len(const pk_key_t* key, uint32_t in_seq_len, uint32_t flags) {
    uint32_t tot = 0;
    return pk_output_seq_len_checked(key, in_seq_len, flags, &tot) ? tot : 0u;
}

/* ---------------- Fail-Closed d_2027 Guard & Tap Extraction ---------------- */

PK_API pk_status_t pk_verify_donor_d2027_zero(const float* taps_l4h, uint32_t seq_len,
                                              uint32_t hidden_dim, uint32_t num_taps,
                                              uint32_t forbidden_coord, pk_error_t* err) {
    if (!taps_l4h || seq_len == 0 || num_taps == 0 || hidden_dim <= forbidden_coord) {
        return pk_set_err(err, PK_ERR_INVALID_ARG, "invalid donor taps arguments");
    }
    size_t total_elems = 0;
    size_t total_bytes = 0;
    if (!pk_mul3_size_checked((size_t)seq_len, (size_t)num_taps, (size_t)hidden_dim, &total_elems) ||
        !pk_mul_size_checked(total_elems, sizeof(float), &total_bytes)) {
        return pk_set_err(err, PK_ERR_OVERFLOW, "donor taps byte size overflow");
    }
    for (uint32_t t = 0; t < seq_len; ++t) {
        for (uint32_t s = 0; s < num_taps; ++s) {
            size_t idx = ((size_t)t * (size_t)num_taps + (size_t)s) * (size_t)hidden_dim + (size_t)forbidden_coord;
            float v = taps_l4h[idx];
            if (!pk_isfinite_f32(v) || v != 0.0f) {
                return pk_set_err(err, PK_ERR_FORBIDDEN_COORD_NONZERO,
                                  "forbidden Inkling coordinate d_2027 is non-zero or non-finite");
            }
        }
    }
    return PK_OK;
}

static int pk_tap_spec_slot(const char* tap_spec) {
    if (!tap_spec) return -1;
    if (pk_strcmp(tap_spec, "visit_5") == 0)         return 0;
    if (pk_strcmp(tap_spec, "visit_23") == 0)        return 1;
    if (pk_strcmp(tap_spec, "visit_41") == 0)        return 2;
    if (pk_strcmp(tap_spec, "final_xf_normed") == 0) return 3;
    return -1;
}

PK_API pk_status_t pk_extract_tap_matrix_f32(const float* taps_l4h, uint32_t seq_len,
                                             const char* tap_spec, int check_d2027,
                                             float* out_x, pk_error_t* err) {
    if (!taps_l4h || !tap_spec || !out_x || seq_len == 0) {
        return pk_set_err(err, PK_ERR_INVALID_ARG, "invalid arguments to pk_extract_tap_matrix_f32");
    }
    size_t total_elems = 0;
    size_t total_bytes = 0;
    if (!pk_mul3_size_checked((size_t)seq_len, (size_t)PK_INKLING_NUM_TAPS, (size_t)PK_INKLING_HIDDEN_SIZE, &total_elems) ||
        !pk_mul_size_checked(total_elems, sizeof(float), &total_bytes)) {
        return pk_set_err(err, PK_ERR_OVERFLOW, "donor taps byte size overflow");
    }
    if (check_d2027) {
        pk_status_t st = pk_verify_donor_d2027_zero(
            taps_l4h, seq_len, PK_INKLING_HIDDEN_SIZE, PK_INKLING_NUM_TAPS, PK_INKLING_FORBIDDEN_COORD, err);
        if (st != PK_OK) return st;
    }
    if (pk_strcmp(tap_spec, "concat_all4") == 0) {
        pk_memcpy(out_x, taps_l4h, total_bytes);
        return PK_OK;
    }
    int slot = pk_tap_spec_slot(tap_spec);
    if (slot < 0) {
        return pk_set_err(err, PK_ERR_INVALID_ARG, "unknown Inkling tap_spec");
    }
    for (uint32_t t = 0; t < seq_len; ++t) {
        const float* src = taps_l4h + ((size_t)t * (size_t)PK_INKLING_NUM_TAPS + (size_t)slot) * (size_t)PK_INKLING_HIDDEN_SIZE;
        float* dst = out_x + (size_t)t * (size_t)PK_INKLING_HIDDEN_SIZE;
        pk_memcpy(dst, src, (size_t)PK_INKLING_HIDDEN_SIZE * sizeof(float));
    }
    return PK_OK;
}

static int pk_is_forbidden_col(uint32_t col, uint32_t d_in) {
    if (d_in == PK_INKLING_NUM_TAPS * PK_INKLING_HIDDEN_SIZE) {
        return (col % PK_INKLING_HIDDEN_SIZE) == PK_INKLING_FORBIDDEN_COORD;
    }
    return col == PK_INKLING_FORBIDDEN_COORD;
}

/* ---------------- Row-Streaming Exact Matmul Kernels ---------------- */

static void pk_decode_row_f64(const uint8_t* data_ptr, const pk_tensor_rec_t* mat,
                              uint32_t row_idx, uint32_t cols, double* row_out) {
    const uint8_t* raw = data_ptr + mat->data_begin + (size_t)row_idx * (size_t)cols * (size_t)mat->elem_bytes;
    if (mat->dtype == PK_DTYPE_F16) {
        for (uint32_t j = 0; j < cols; ++j) row_out[j] = (double)pk_fp16_to_f32(pk_read_u16_le(raw + (size_t)j * 2u));
    } else if (mat->dtype == PK_DTYPE_BF16) {
        for (uint32_t j = 0; j < cols; ++j) row_out[j] = (double)pk_bf16_to_f32(pk_read_u16_le(raw + (size_t)j * 2u));
    } else if (mat->dtype == PK_DTYPE_F32) {
        for (uint32_t j = 0; j < cols; ++j) row_out[j] = (double)pk_read_f32_le(raw + (size_t)j * 4u);
    } else {
        for (uint32_t j = 0; j < cols; ++j) row_out[j] = pk_read_f64_le(raw + (size_t)j * 8u);
    }
}

static void pk_decode_row_f32(const uint8_t* data_ptr, const pk_tensor_rec_t* mat,
                              uint32_t row_idx, uint32_t cols, float* row_out) {
    const uint8_t* raw = data_ptr + mat->data_begin + (size_t)row_idx * (size_t)cols * (size_t)mat->elem_bytes;
    if (mat->dtype == PK_DTYPE_F16) {
        for (uint32_t j = 0; j < cols; ++j) row_out[j] = pk_fp16_to_f32(pk_read_u16_le(raw + (size_t)j * 2u));
    } else if (mat->dtype == PK_DTYPE_BF16) {
        for (uint32_t j = 0; j < cols; ++j) row_out[j] = pk_bf16_to_f32(pk_read_u16_le(raw + (size_t)j * 2u));
    } else if (mat->dtype == PK_DTYPE_F32) {
        for (uint32_t j = 0; j < cols; ++j) row_out[j] = pk_read_f32_le(raw + (size_t)j * 4u);
    } else {
        for (uint32_t j = 0; j < cols; ++j) row_out[j] = (float)pk_read_f64_le(raw + (size_t)j * 8u);
    }
}

/* Vectorized along j (columns) with exact non-FMA multiply-then-add in FP64 so i-reduction order
 * is bit-identical across scalar, SSE2, AVX2, and NEON! */
static void pk_axpy_f64_exact(double* acc, const double* row, double c, uint32_t cols) {
    uint32_t j = 0;
#if defined(PK_HAS_AVX2)
    __m256d vc = _mm256_set1_pd(c);
    for (; j + 4u <= cols; j += 4u) {
        __m256d vr = _mm256_loadu_pd(row + j);
        __m256d va = _mm256_loadu_pd(acc + j);
        /* Separate mul + add (no FMA) to match exact IEEE-754 FP64 order */
        __m256d vp = _mm256_mul_pd(vc, vr);
        _mm256_storeu_pd(acc + j, _mm256_add_pd(va, vp));
    }
#elif defined(PK_HAS_SSE2)
    __m128d vc = _mm_set1_pd(c);
    for (; j + 2u <= cols; j += 2u) {
        __m128d vr = _mm_loadu_pd(row + j);
        __m128d va = _mm_loadu_pd(acc + j);
        _mm_storeu_pd(acc + j, _mm_add_pd(va, _mm_mul_pd(vc, vr)));
    }
#elif defined(PK_HAS_NEON)
    float64x2_t vc = vdupq_n_f64(c);
    for (; j + 2u <= cols; j += 2u) {
        float64x2_t vr = vld1q_f64(row + j);
        float64x2_t va = vld1q_f64(acc + j);
        vst1q_f64(acc + j, vaddq_f64(va, vmulq_f64(vc, vr)));
    }
#endif
    for (; j < cols; ++j) {
        double prod = c * row[j];
        acc[j] = acc[j] + prod;
    }
}

static void pk_axpy_f32_fast(float* acc, const float* row, float c, uint32_t cols) {
    uint32_t j = 0;
#if defined(PK_HAS_AVX2)
    __m256 vc = _mm256_set1_ps(c);
    for (; j + 8u <= cols; j += 8u) {
        __m256 vr = _mm256_loadu_ps(row + j);
        __m256 va = _mm256_loadu_ps(acc + j);
        _mm256_storeu_ps(acc + j, _mm256_fmadd_ps(vc, vr, va));
    }
#elif defined(PK_HAS_SSE2)
    __m128 vc = _mm_set1_ps(c);
    for (; j + 4u <= cols; j += 4u) {
        __m128 vr = _mm_loadu_ps(row + j);
        __m128 va = _mm_loadu_ps(acc + j);
        _mm_storeu_ps(acc + j, _mm_add_ps(va, _mm_mul_ps(vc, vr)));
    }
#elif defined(PK_HAS_NEON)
    float32x4_t vc = vdupq_n_f32(c);
    for (; j + 4u <= cols; j += 4u) {
        float32x4_t vr = vld1q_f32(row + j);
        float32x4_t va = vld1q_f32(acc + j);
        vst1q_f32(acc + j, vfmaq_f32(va, vr, vc));
    }
#endif
    for (; j < cols; ++j) acc[j] += c * row[j];
}

/* Core branch projection: centered [seq_len, d_in] -> acc_out [seq_len, d_out] in FP64 */
static pk_status_t pk_branch_matmul_f64(const pk_key_t* key, const pk_branch_t* br,
                                        const double* centered, uint32_t seq_len,
                                        uint32_t flags, double* acc_out, pk_error_t* err) {
    uint32_t d_in = br->d_in;
    uint32_t d_out = br->d_out;
    size_t out_elems = 0;
    size_t out_bytes_f64 = 0;
    if (!pk_dims_bytes_checked(seq_len, d_out, sizeof(double), &out_elems, &out_bytes_f64)) {
        return pk_set_err(err, PK_ERR_OVERFLOW, "output tensor size overflow");
    }

    if ((flags & PK_FLAG_ACCUM_FP32) != 0u && br->layout != PK_LAYOUT_SVD_UR_VR) {
        size_t row32_bytes = 0;
        if (!pk_dims_bytes_checked(1u, d_out, sizeof(float), NULL, &row32_bytes)) {
            return pk_set_err(err, PK_ERR_OVERFLOW, "row buffer overflow");
        }
        float* acc32 = (float*)pk_calloc(out_elems, sizeof(float));
        float* row32 = (float*)pk_malloc(row32_bytes);
        if (!acc32 || !row32) {
            pk_free_mem(acc32); pk_free_mem(row32);
            return pk_set_err(err, PK_ERR_OOM, "out of memory");
        }
        for (uint32_t i = 0; i < d_in; ++i) {
            pk_decode_row_f32(key->data_ptr, br->mat_a, i, d_out, row32);
            for (uint32_t t = 0; t < seq_len; ++t) {
                float c = (float)centered[(size_t)t * (size_t)d_in + (size_t)i];
                if (c == 0.0f) continue;
                pk_axpy_f32_fast(acc32 + (size_t)t * (size_t)d_out, row32, c, d_out);
            }
        }
        for (size_t k = 0; k < out_elems; ++k) acc_out[k] = (double)acc32[k];
        pk_free_mem(acc32);
        pk_free_mem(row32);
    } else if (br->layout == PK_LAYOUT_SVD_UR_VR) {
        /* Exact factored FP64: Z = centered @ U_r [seq_len, r], then acc = Z @ V_r [seq_len, d_out] */
        uint32_t rank = br->svd_rank;
        size_t z_elems = 0, u_bytes = 0, v_bytes = 0;
        if (!pk_dims_bytes_checked(seq_len, rank, sizeof(double), &z_elems, NULL) ||
            !pk_dims_bytes_checked(1u, rank, sizeof(double), NULL, &u_bytes) ||
            !pk_dims_bytes_checked(1u, d_out, sizeof(double), NULL, &v_bytes)) {
            return pk_set_err(err, PK_ERR_OVERFLOW, "SVD intermediate overflow");
        }
        double* z = (double*)pk_calloc(z_elems, sizeof(double));
        double* u_row = (double*)pk_malloc(u_bytes);
        double* v_row = (double*)pk_malloc(v_bytes);
        if (!z || !u_row || !v_row) {
            pk_free_mem(z); pk_free_mem(u_row); pk_free_mem(v_row);
            return pk_set_err(err, PK_ERR_OOM, "out of memory");
        }
        for (uint32_t i = 0; i < d_in; ++i) {
            pk_decode_row_f64(key->data_ptr, br->mat_a, i, rank, u_row);
            for (uint32_t t = 0; t < seq_len; ++t) {
                double c = centered[(size_t)t * (size_t)d_in + (size_t)i];
                if (c == 0.0) continue;
                pk_axpy_f64_exact(z + (size_t)t * (size_t)rank, u_row, c, rank);
            }
        }
        pk_memset(acc_out, 0, out_bytes_f64);
        for (uint32_t r = 0; r < rank; ++r) {
            pk_decode_row_f64(key->data_ptr, br->mat_b, r, d_out, v_row);
            for (uint32_t t = 0; t < seq_len; ++t) {
                double c = z[(size_t)t * (size_t)rank + (size_t)r];
                if (c == 0.0) continue;
                pk_axpy_f64_exact(acc_out + (size_t)t * (size_t)d_out, v_row, c, d_out);
            }
        }
        pk_free_mem(z);
        pk_free_mem(u_row);
        pk_free_mem(v_row);
    } else {
        /* Exact streaming FP64: reads R sequentially row-by-row once across all tokens */
        size_t row64_bytes = 0;
        if (!pk_dims_bytes_checked(1u, d_out, sizeof(double), NULL, &row64_bytes)) {
            return pk_set_err(err, PK_ERR_OVERFLOW, "row buffer overflow");
        }
        double* row64 = (double*)pk_malloc(row64_bytes);
        if (!row64) return pk_set_err(err, PK_ERR_OOM, "out of memory");
        pk_memset(acc_out, 0, out_bytes_f64);
        for (uint32_t i = 0; i < d_in; ++i) {
            pk_decode_row_f64(key->data_ptr, br->mat_a, i, d_out, row64);
            for (uint32_t t = 0; t < seq_len; ++t) {
                double c = centered[(size_t)t * (size_t)d_in + (size_t)i];
                if (c == 0.0) continue;
                pk_axpy_f64_exact(acc_out + (size_t)t * (size_t)d_out, row64, c, d_out);
            }
        }
        pk_free_mem(row64);
    }

    /* Finalize y = target_mean + (scale * acc) [* col_scale] and verify finiteness */
    for (uint32_t t = 0; t < seq_len; ++t) {
        double* y = acc_out + (size_t)t * (size_t)d_out;
        if (br->col_scale) {
            for (uint32_t j = 0; j < d_out; ++j) {
                double v = br->target_mean[j] + (br->scale * y[j]) * br->col_scale[j];
                if (!pk_isfinite_f64(v)) return pk_set_err(err, PK_ERR_NON_FINITE, "non-finite projected output");
                y[j] = v;
            }
        } else {
            for (uint32_t j = 0; j < d_out; ++j) {
                double v = br->target_mean[j] + br->scale * y[j];
                if (!pk_isfinite_f64(v)) return pk_set_err(err, PK_ERR_NON_FINITE, "non-finite projected output");
                y[j] = v;
            }
        }
    }
    return PK_OK;
}

/* Prepare centered FP64 input matrix with fail-closed finiteness + d_2027 enforcement */
static pk_status_t pk_prepare_centered_f32(const pk_key_t* key, const pk_branch_t* br,
                                           const float* in_x, uint32_t seq_len, uint32_t flags,
                                           double** out_centered, pk_error_t* err) {
    uint32_t d_in = br->d_in;
    size_t c_bytes = 0;
    if (!pk_dims_bytes_checked(seq_len, d_in, sizeof(double), NULL, &c_bytes)) {
        return pk_set_err(err, PK_ERR_OVERFLOW, "input size overflow");
    }
    double* c = (double*)pk_malloc(c_bytes);
    if (!c) return pk_set_err(err, PK_ERR_OOM, "out of memory");

    int enforce_d2027 = key->forbidden_coord_d2027_zero_masked && (d_in > PK_INKLING_FORBIDDEN_COORD);
    int zero_mask = (flags & PK_FLAG_ZERO_MASK_D2027) != 0u;
    int strict_reject = enforce_d2027 && !zero_mask;
    if (!enforce_d2027 && (flags & PK_FLAG_NO_D2027_CHECK) == 0u && zero_mask && d_in > PK_INKLING_FORBIDDEN_COORD) {
        /* Explicit zero-mask flag on non-annotated key still masks d_2027 */
    }

    for (uint32_t t = 0; t < seq_len; ++t) {
        const float* xrow = in_x + (size_t)t * (size_t)d_in;
        double* crow = c + (size_t)t * (size_t)d_in;
        for (uint32_t i = 0; i < d_in; ++i) {
            float xv = xrow[i];
            if (!pk_isfinite_f32(xv)) {
                pk_free_mem(c);
                return pk_set_err(err, PK_ERR_NON_FINITE, "non-finite input value");
            }
            if ((strict_reject || zero_mask) && pk_is_forbidden_col(i, d_in)) {
                if (strict_reject && xv != 0.0f) {
                    pk_free_mem(c);
                    return pk_set_err(err, PK_ERR_FORBIDDEN_COORD_NONZERO,
                                      "forbidden Inkling coordinate d_2027 is non-zero");
                }
                if (zero_mask) xv = 0.0f;
            }
            crow[i] = (double)xv - br->donor_mean[i];
        }
    }
    *out_centered = c;
    return PK_OK;
}

static pk_status_t pk_prepare_centered_f64(const pk_key_t* key, const pk_branch_t* br,
                                           const double* in_x, uint32_t seq_len, uint32_t flags,
                                           double** out_centered, pk_error_t* err) {
    uint32_t d_in = br->d_in;
    size_t c_bytes = 0;
    if (!pk_dims_bytes_checked(seq_len, d_in, sizeof(double), NULL, &c_bytes)) {
        return pk_set_err(err, PK_ERR_OVERFLOW, "input size overflow");
    }
    double* c = (double*)pk_malloc(c_bytes);
    if (!c) return pk_set_err(err, PK_ERR_OOM, "out of memory");

    int enforce_d2027 = key->forbidden_coord_d2027_zero_masked && (d_in > PK_INKLING_FORBIDDEN_COORD);
    int zero_mask = (flags & PK_FLAG_ZERO_MASK_D2027) != 0u;
    int strict_reject = enforce_d2027 && !zero_mask;

    for (uint32_t t = 0; t < seq_len; ++t) {
        const double* xrow = in_x + (size_t)t * (size_t)d_in;
        double* crow = c + (size_t)t * (size_t)d_in;
        for (uint32_t i = 0; i < d_in; ++i) {
            double xv = xrow[i];
            if (!pk_isfinite_f64(xv)) {
                pk_free_mem(c);
                return pk_set_err(err, PK_ERR_NON_FINITE, "non-finite input value");
            }
            if ((strict_reject || zero_mask) && pk_is_forbidden_col(i, d_in)) {
                if (strict_reject && xv != 0.0) {
                    pk_free_mem(c);
                    return pk_set_err(err, PK_ERR_FORBIDDEN_COORD_NONZERO,
                                      "forbidden Inkling coordinate d_2027 is non-zero");
                }
                if (zero_mask) xv = 0.0;
            }
            crow[i] = xv - br->donor_mean[i];
        }
    }
    *out_centered = c;
    return PK_OK;
}

/* Assemble final FP64 sequence with optional sink_embedding & prefix/suffix bookends */
static pk_status_t pk_assemble_sequence_f64(const pk_key_t* key, const double* mapped, uint32_t seq_len,
                                            uint32_t flags, double** out_seq, uint32_t* out_len, pk_error_t* err) {
    uint32_t d_out = key->primary.d_out;
    uint32_t total_len = 0;
    if (!pk_output_seq_len_checked(key, seq_len, flags, &total_len)) {
        return pk_set_err(err, PK_ERR_OVERFLOW, "assembled sequence length overflow");
    }
    size_t total_bytes = 0;
    if (!pk_dims_bytes_checked(total_len, d_out, sizeof(double), NULL, &total_bytes)) {
        return pk_set_err(err, PK_ERR_OVERFLOW, "assembled sequence byte size overflow");
    }

    int apply_sink = ((flags & PK_FLAG_APPLY_SINK) != 0u && key->has_sink);
    const double *pre = NULL, *suf = NULL;
    uint32_t pre_n = 0, suf_n = 0;
    pk_select_bookends(key, flags, &pre, &pre_n, &suf, &suf_n);

    double* seq = (double*)pk_malloc(total_bytes);
    if (!seq) return pk_set_err(err, PK_ERR_OOM, "out of memory");
    size_t dst_row = 0;
    if (pre_n > 0 && pre) {
        pk_memcpy(seq + dst_row * (size_t)d_out, pre, (size_t)pre_n * (size_t)d_out * sizeof(double));
        dst_row += pre_n;
    }
    if (apply_sink) {
        pk_memcpy(seq + dst_row * (size_t)d_out, key->sink_embedding, (size_t)d_out * sizeof(double));
        dst_row += 1u;
        if (key->sink_mode == PK_SINK_PREPEND) {
            pk_memcpy(seq + dst_row * (size_t)d_out, mapped, (size_t)seq_len * (size_t)d_out * sizeof(double));
            dst_row += seq_len;
        } else if (seq_len > 1u) {
            pk_memcpy(seq + dst_row * (size_t)d_out, mapped + (size_t)d_out,
                      (size_t)(seq_len - 1u) * (size_t)d_out * sizeof(double));
            dst_row += (size_t)(seq_len - 1u);
        }
    } else {
        pk_memcpy(seq + dst_row * (size_t)d_out, mapped, (size_t)seq_len * (size_t)d_out * sizeof(double));
        dst_row += seq_len;
    }
    if (suf_n > 0 && suf) {
        pk_memcpy(seq + dst_row * (size_t)d_out, suf, (size_t)suf_n * (size_t)d_out * sizeof(double));
    }
    *out_seq = seq;
    *out_len = total_len;
    return PK_OK;
}

PK_API void pk_l2_normalize_rows_f32(float* data, uint32_t batch, uint32_t dim) {
    if (!data || batch == 0 || dim == 0) return;
    for (uint32_t b = 0; b < batch; ++b) {
        float* row = data + (size_t)b * (size_t)dim;
        double sum_sq = 0.0;
        for (uint32_t d = 0; d < dim; ++d) {
            double v = (double)row[d];
            sum_sq += v * v;
        }
        double norm = pk_sqrt_f64(sum_sq);
        if (norm > 1e-12) {
            double inv = 1.0 / norm;
            for (uint32_t d = 0; d < dim; ++d) row[d] = (float)((double)row[d] * inv);
        }
    }
}

static void pk_l2_normalize_rows_f64(double* data, uint32_t batch, uint32_t dim) {
    for (uint32_t b = 0; b < batch; ++b) {
        double* row = data + (size_t)b * (size_t)dim;
        double sum_sq = 0.0;
        for (uint32_t d = 0; d < dim; ++d) sum_sq += row[d] * row[d];
        double norm = pk_sqrt_f64(sum_sq);
        if (norm > 1e-12) {
            double inv = 1.0 / norm;
            for (uint32_t d = 0; d < dim; ++d) row[d] *= inv;
        }
    }
}

/* ---------------- Public Projection APIs ---------------- */

PK_API pk_status_t pk_project_f64(const pk_key_t* key, const double* in_x, uint32_t seq_len,
                                  uint32_t flags, double* out_y, uint32_t* out_seq_len, pk_error_t* err) {
    if (!key || !in_x || !out_y || seq_len == 0) {
        return pk_set_err(err, PK_ERR_INVALID_ARG, "invalid arguments to pk_project_f64");
    }
    uint32_t expected_rows = 0;
    size_t mapped_bytes = 0;
    size_t final_bytes = 0;
    if (!pk_output_seq_len_checked(key, seq_len, flags, &expected_rows) ||
        !pk_dims_bytes_checked(seq_len, key->primary.d_out, sizeof(double), NULL, &mapped_bytes) ||
        !pk_dims_bytes_checked(expected_rows, key->primary.d_out, sizeof(double), NULL, &final_bytes)) {
        return pk_set_err(err, PK_ERR_OVERFLOW, "projection size overflow");
    }

    double* centered = NULL;
    pk_status_t st = pk_prepare_centered_f64(key, &key->primary, in_x, seq_len, flags, &centered, err);
    if (st != PK_OK) return st;

    double* mapped = (double*)pk_malloc(mapped_bytes);
    if (!mapped) { pk_free_mem(centered); return pk_set_err(err, PK_ERR_OOM, "out of memory"); }

    st = pk_branch_matmul_f64(key, &key->primary, centered, seq_len, flags, mapped, err);
    pk_free_mem(centered);
    if (st != PK_OK) { pk_free_mem(mapped); return st; }

    int need_assemble = ((flags & PK_FLAG_INCLUDE_BOOKENDS) != 0u && (key->prefix_tokens > 0 || key->suffix_tokens > 0)) ||
                        ((flags & PK_FLAG_APPLY_SINK) != 0u && key->has_sink);
    uint32_t final_len = seq_len;
    if (need_assemble) {
        double* assembled = NULL;
        st = pk_assemble_sequence_f64(key, mapped, seq_len, flags, &assembled, &final_len, err);
        pk_free_mem(mapped);
        if (st != PK_OK) return st;
        if ((flags & PK_FLAG_L2_NORMALIZE) != 0u) pk_l2_normalize_rows_f64(assembled, final_len, key->primary.d_out);
        pk_memcpy(out_y, assembled, final_bytes);
        pk_free_mem(assembled);
    } else {
        if ((flags & PK_FLAG_L2_NORMALIZE) != 0u) pk_l2_normalize_rows_f64(mapped, seq_len, key->primary.d_out);
        pk_memcpy(out_y, mapped, mapped_bytes);
        pk_free_mem(mapped);
    }
    if (out_seq_len) *out_seq_len = final_len;
    return PK_OK;
}

PK_API pk_status_t pk_project_f32(const pk_key_t* key, const float* in_x, uint32_t seq_len,
                                  uint32_t flags, float* out_y, uint32_t* out_seq_len, pk_error_t* err) {
    if (!key || !in_x || !out_y || seq_len == 0) {
        return pk_set_err(err, PK_ERR_INVALID_ARG, "invalid arguments to pk_project_f32");
    }
    uint32_t expected_rows = 0;
    size_t mapped_bytes = 0;
    size_t final_elems = 0;
    if (!pk_output_seq_len_checked(key, seq_len, flags, &expected_rows) ||
        !pk_dims_bytes_checked(seq_len, key->primary.d_out, sizeof(double), NULL, &mapped_bytes) ||
        !pk_dims_bytes_checked(expected_rows, key->primary.d_out, sizeof(double), &final_elems, NULL)) {
        return pk_set_err(err, PK_ERR_OVERFLOW, "projection size overflow");
    }

    double* centered = NULL;
    pk_status_t st = pk_prepare_centered_f32(key, &key->primary, in_x, seq_len, flags, &centered, err);
    if (st != PK_OK) return st;

    double* mapped = (double*)pk_malloc(mapped_bytes);
    if (!mapped) { pk_free_mem(centered); return pk_set_err(err, PK_ERR_OOM, "out of memory"); }

    st = pk_branch_matmul_f64(key, &key->primary, centered, seq_len, flags, mapped, err);
    pk_free_mem(centered);
    if (st != PK_OK) { pk_free_mem(mapped); return st; }

    int need_assemble = ((flags & PK_FLAG_INCLUDE_BOOKENDS) != 0u && (key->prefix_tokens > 0 || key->suffix_tokens > 0)) ||
                        ((flags & PK_FLAG_APPLY_SINK) != 0u && key->has_sink);
    double* src_final = mapped;
    uint32_t final_len = seq_len;
    if (need_assemble) {
        double* assembled = NULL;
        st = pk_assemble_sequence_f64(key, mapped, seq_len, flags, &assembled, &final_len, err);
        pk_free_mem(mapped);
        if (st != PK_OK) return st;
        src_final = assembled;
    }

    for (size_t k = 0; k < final_elems; ++k) {
        float fv = (float)src_final[k];
        if (!pk_isfinite_f32(fv)) {
            pk_free_mem(src_final);
            return pk_set_err(err, PK_ERR_NON_FINITE, "FP32 overflow in projected output");
        }
        out_y[k] = fv;
    }
    pk_free_mem(src_final);

    if ((flags & PK_FLAG_L2_NORMALIZE) != 0u) {
        pk_l2_normalize_rows_f32(out_y, final_len, key->primary.d_out);
    }
    if (out_seq_len) *out_seq_len = final_len;
    return PK_OK;
}

PK_API pk_status_t pk_project_to_fp16_le(const pk_key_t* key, const float* in_x, uint32_t seq_len,
                                         uint32_t flags, uint8_t* out_fp16_le, uint32_t* out_seq_len,
                                         pk_error_t* err) {
    if (!key || !in_x || !out_fp16_le || seq_len == 0) {
        return pk_set_err(err, PK_ERR_INVALID_ARG, "invalid arguments to pk_project_to_fp16_le");
    }
    uint32_t expected_rows = 0;
    size_t elems = 0;
    size_t tmp_bytes = 0;
    if (!pk_output_seq_len_checked(key, seq_len, flags, &expected_rows) ||
        !pk_dims_bytes_checked(expected_rows, key->primary.d_out, sizeof(float), &elems, &tmp_bytes)) {
        return pk_set_err(err, PK_ERR_OVERFLOW, "output size overflow");
    }
    float* tmp = (float*)pk_malloc(tmp_bytes);
    if (!tmp) return pk_set_err(err, PK_ERR_OOM, "out of memory");
    uint32_t actual_rows = 0;
    pk_status_t st = pk_project_f32(key, in_x, seq_len, flags, tmp, &actual_rows, err);
    if (st != PK_OK) { pk_free_mem(tmp); return st; }
    st = pk_f32_to_fp16_le_array(tmp, elems, out_fp16_le, 1);
    pk_free_mem(tmp);
    if (st != PK_OK) return pk_set_err(err, st, "FP16 overflow/non-finite value in projected output");
    if (out_seq_len) *out_seq_len = actual_rows;
    return PK_OK;
}

PK_API pk_status_t pk_project_taps_f32(const pk_key_t* key, const float* taps_l4h, uint32_t seq_len,
                                       uint32_t flags, float* out_y, uint32_t* out_seq_len, pk_error_t* err) {
    if (!key || !taps_l4h || !out_y || seq_len == 0) {
        return pk_set_err(err, PK_ERR_INVALID_ARG, "invalid arguments to pk_project_taps_f32");
    }
    uint32_t expected_rows = 0;
    if (!pk_output_seq_len_checked(key, seq_len, flags, &expected_rows) ||
        !pk_dims_bytes_checked(expected_rows, key->primary.d_out, sizeof(double), NULL, NULL)) {
        return pk_set_err(err, PK_ERR_OVERFLOW, "output size overflow");
    }
    /* Always fail-closed on d_2027 across all 4 Inkling tap slots */
    pk_status_t st = pk_verify_donor_d2027_zero(
        taps_l4h, seq_len, PK_INKLING_HIDDEN_SIZE, PK_INKLING_NUM_TAPS, PK_INKLING_FORBIDDEN_COORD, err);
    if (st != PK_OK) return st;

    uint32_t expected_d = (pk_strcmp(key->tap_spec, "concat_all4") == 0)
        ? (PK_INKLING_NUM_TAPS * PK_INKLING_HIDDEN_SIZE) : PK_INKLING_HIDDEN_SIZE;
    if (key->primary.d_in != expected_d) {
        return pk_set_err(err, PK_ERR_DIM_MISMATCH, "key d_in does not match tap_spec width");
    }
    size_t feat_bytes = 0;
    if (!pk_dims_bytes_checked(seq_len, expected_d, sizeof(float), NULL, &feat_bytes)) {
        return pk_set_err(err, PK_ERR_OVERFLOW, "tap matrix overflow");
    }
    float* feat = (float*)pk_malloc(feat_bytes);
    if (!feat) return pk_set_err(err, PK_ERR_OOM, "out of memory");
    st = pk_extract_tap_matrix_f32(taps_l4h, seq_len, key->tap_spec, 0, feat, err);
    if (st != PK_OK) { pk_free_mem(feat); return st; }

    st = pk_project_f32(key, feat, seq_len, flags & ~PK_FLAG_ZERO_MASK_D2027, out_y, out_seq_len, err);
    pk_free_mem(feat);
    return st;
}

PK_API pk_status_t pk_project_taps_to_fp16_le(const pk_key_t* key, const float* taps_l4h, uint32_t seq_len,
                                              uint32_t flags, uint8_t* out_fp16_le, uint32_t* out_seq_len,
                                              pk_error_t* err) {
    if (!key || !taps_l4h || !out_fp16_le || seq_len == 0) {
        return pk_set_err(err, PK_ERR_INVALID_ARG, "invalid arguments to pk_project_taps_to_fp16_le");
    }
    uint32_t expected_rows = 0;
    size_t elems = 0;
    size_t tmp_bytes = 0;
    if (!pk_output_seq_len_checked(key, seq_len, flags, &expected_rows) ||
        !pk_dims_bytes_checked(expected_rows, key->primary.d_out, sizeof(float), &elems, &tmp_bytes)) {
        return pk_set_err(err, PK_ERR_OVERFLOW, "output size overflow");
    }
    float* tmp = (float*)pk_malloc(tmp_bytes);
    if (!tmp) return pk_set_err(err, PK_ERR_OOM, "out of memory");
    uint32_t actual_rows = 0;
    pk_status_t st = pk_project_taps_f32(key, taps_l4h, seq_len, flags, tmp, &actual_rows, err);
    if (st != PK_OK) { pk_free_mem(tmp); return st; }
    st = pk_f32_to_fp16_le_array(tmp, elems, out_fp16_le, 1);
    pk_free_mem(tmp);
    if (st != PK_OK) return pk_set_err(err, st, "FP16 overflow/non-finite value in projected output");
    if (out_seq_len) *out_seq_len = actual_rows;
    return PK_OK;
}

PK_API pk_status_t pk_project_pooled_f32(const pk_key_t* key, const float* in_x, uint32_t seq_len,
                                         uint32_t flags, float* out_y, pk_error_t* err) {
    if (!key || !in_x || !out_y || seq_len == 0) {
        return pk_set_err(err, PK_ERR_INVALID_ARG, "invalid arguments to pk_project_pooled_f32");
    }
    if (!key->has_pooled) return pk_set_err(err, PK_ERR_NOT_FOUND, "key has no pooled branch");
    const pk_branch_t* br = &key->pooled;
    uint32_t d_in = br->d_in;
    size_t acc_bytes = 0;
    if (!pk_dims_bytes_checked(seq_len, d_in, sizeof(float), NULL, NULL) ||
        !pk_dims_bytes_checked(1u, d_in, sizeof(double), NULL, NULL) ||
        !pk_dims_bytes_checked(1u, br->d_out, sizeof(double), NULL, &acc_bytes)) {
        return pk_set_err(err, PK_ERR_OVERFLOW, "pooled projection size overflow");
    }

    /* Validate d_2027 & finiteness on full sequence, then pool in FP64 (mean or last) */
    double* pooled_vec = (double*)pk_calloc((size_t)d_in, sizeof(double));
    if (!pooled_vec) return pk_set_err(err, PK_ERR_OOM, "out of memory");
    int enforce_d2027 = key->forbidden_coord_d2027_zero_masked && (d_in > PK_INKLING_FORBIDDEN_COORD);
    int zero_mask = (flags & PK_FLAG_ZERO_MASK_D2027) != 0u;
    int strict_reject = enforce_d2027 && !zero_mask;

    for (uint32_t t = 0; t < seq_len; ++t) {
        const float* row = in_x + (size_t)t * (size_t)d_in;
        for (uint32_t i = 0; i < d_in; ++i) {
            float xv = row[i];
            if (!pk_isfinite_f32(xv)) {
                pk_free_mem(pooled_vec);
                return pk_set_err(err, PK_ERR_NON_FINITE, "non-finite input value in pooled branch");
            }
            if ((strict_reject || zero_mask) && pk_is_forbidden_col(i, d_in)) {
                if (strict_reject && xv != 0.0f) {
                    pk_free_mem(pooled_vec);
                    return pk_set_err(err, PK_ERR_FORBIDDEN_COORD_NONZERO, "forbidden d_2027 non-zero");
                }
                if (zero_mask) xv = 0.0f;
            }
            if (key->pooled_donor_pooling == PK_POOL_MEAN) {
                pooled_vec[i] += (double)xv;
            } else if (t == seq_len - 1u) {
                pooled_vec[i] = (double)xv;
            }
        }
    }
    if (key->pooled_donor_pooling == PK_POOL_MEAN && seq_len > 1u) {
        double inv = 1.0 / (double)seq_len;
        for (uint32_t i = 0; i < d_in; ++i) pooled_vec[i] *= inv;
    }
    for (uint32_t i = 0; i < d_in; ++i) pooled_vec[i] -= br->donor_mean[i];

    double* acc = (double*)pk_malloc(acc_bytes);
    if (!acc) { pk_free_mem(pooled_vec); return pk_set_err(err, PK_ERR_OOM, "out of memory"); }
    pk_status_t st = pk_branch_matmul_f64(key, br, pooled_vec, 1u, flags, acc, err);
    pk_free_mem(pooled_vec);
    if (st != PK_OK) { pk_free_mem(acc); return st; }

    for (uint32_t j = 0; j < br->d_out; ++j) {
        float fv = (float)acc[j];
        if (!pk_isfinite_f32(fv)) { pk_free_mem(acc); return pk_set_err(err, PK_ERR_NON_FINITE, "FP32 overflow"); }
        out_y[j] = fv;
    }
    pk_free_mem(acc);
    if ((flags & PK_FLAG_L2_NORMALIZE) != 0u) pk_l2_normalize_rows_f32(out_y, 1u, br->d_out);
    return PK_OK;
}

PK_API pk_status_t pk_project_branch_f32(const pk_key_t* key, const char* branch_name,
                                         const float* in_x, uint32_t seq_len, uint32_t flags,
                                         float* out_y, pk_error_t* err) {
    if (!key || !branch_name || !in_x || !out_y || seq_len == 0) {
        return pk_set_err(err, PK_ERR_INVALID_ARG, "invalid arguments to pk_project_branch_f32");
    }
    const pk_branch_t* br = NULL;
    for (uint32_t i = 0; i < key->num_extra_branches; ++i) {
        if (pk_strcmp(key->extra_branches[i].name, branch_name) == 0) {
            br = &key->extra_branches[i];
            break;
        }
    }
    if (!br) return pk_set_err(err, PK_ERR_NOT_FOUND, "named branch not found");
    size_t tot = 0;
    size_t mapped_bytes = 0;
    if (!pk_dims_bytes_checked(seq_len, br->d_out, sizeof(double), &tot, &mapped_bytes)) {
        return pk_set_err(err, PK_ERR_OVERFLOW, "branch output size overflow");
    }
    double* centered = NULL;
    pk_status_t st = pk_prepare_centered_f32(key, br, in_x, seq_len, flags, &centered, err);
    if (st != PK_OK) return st;
    double* mapped = (double*)pk_malloc(mapped_bytes);
    if (!mapped) { pk_free_mem(centered); return pk_set_err(err, PK_ERR_OOM, "out of memory"); }
    st = pk_branch_matmul_f64(key, br, centered, seq_len, flags, mapped, err);
    pk_free_mem(centered);
    if (st != PK_OK) { pk_free_mem(mapped); return st; }
    for (size_t k = 0; k < tot; ++k) {
        float fv = (float)mapped[k];
        if (!pk_isfinite_f32(fv)) { pk_free_mem(mapped); return pk_set_err(err, PK_ERR_NON_FINITE, "FP32 overflow"); }
        out_y[k] = fv;
    }
    pk_free_mem(mapped);
    if ((flags & PK_FLAG_L2_NORMALIZE) != 0u) pk_l2_normalize_rows_f32(out_y, seq_len, br->d_out);
    return PK_OK;
}

/* ---------------- Padding Policy Helper ---------------- */

PK_API pk_status_t pk_apply_padding_f32(const float* in_embeds, uint32_t seq_len, uint32_t dim,
                                        pk_padding_policy_t policy, uint32_t pad_multiple,
                                        uint32_t min_seq_len, uint32_t max_seq_len, float pad_value,
                                        float* out_embeds, uint32_t out_row_cap,
                                        uint8_t* out_valid_mask, uint32_t* out_seq_len, pk_error_t* err) {
    if (!in_embeds || !out_embeds || seq_len == 0 || dim == 0) {
        return pk_set_err(err, PK_ERR_INVALID_ARG, "invalid arguments to pk_apply_padding_f32");
    }
    uint32_t eff_len = seq_len;
    if (max_seq_len > 0 && eff_len > max_seq_len) eff_len = max_seq_len;

    uint32_t target_len = eff_len;
    if (policy == PK_PAD_MULTIPLE) {
        uint32_t mult = pad_multiple > 0 ? pad_multiple : 1u;
        uint32_t rounded = 0u;
        if (!pk_align_up_u32_checked(eff_len, mult, &rounded)) {
            return pk_set_err(err, PK_ERR_OVERFLOW, "padded sequence length overflow");
        }
        target_len = (rounded < min_seq_len) ? min_seq_len : rounded;
    } else if (policy == PK_PAD_MIN_LENGTH) {
        target_len = (eff_len < min_seq_len) ? min_seq_len : eff_len;
    } else if (policy == PK_PAD_FIXED) {
        target_len = min_seq_len > 0 ? min_seq_len : 77u;
        if (eff_len > target_len) eff_len = target_len;
    } else if (policy != PK_PAD_UNPADDED) {
        return pk_set_err(err, PK_ERR_INVALID_ARG, "unknown padding policy");
    }
    size_t copy_bytes = 0;
    if (!pk_dims_bytes_checked(target_len, dim, sizeof(float), NULL, NULL) ||
        !pk_dims_bytes_checked(eff_len, dim, sizeof(float), NULL, &copy_bytes)) {
        return pk_set_err(err, PK_ERR_OVERFLOW, "padded buffer byte size overflow");
    }
    if (out_seq_len) *out_seq_len = target_len;
    if (target_len > out_row_cap) {
        return pk_set_err(err, PK_ERR_BUFFER_TOO_SMALL, "output buffer capacity smaller than padded length");
    }
    pk_memcpy(out_embeds, in_embeds, copy_bytes);
    for (uint32_t r = eff_len; r < target_len; ++r) {
        float* row = out_embeds + (size_t)r * (size_t)dim;
        for (uint32_t d = 0; d < dim; ++d) row[d] = pad_value;
    }
    if (out_valid_mask) {
        for (uint32_t r = 0; r < eff_len; ++r) out_valid_mask[r] = 1u;
        for (uint32_t r = eff_len; r < target_len; ++r) out_valid_mask[r] = 0u;
    }
    return PK_OK;
}

/* ---------------- VPKE v1 Binary Packet Wire Codec ---------------- */

typedef struct pk_outbuf {
    uint8_t* ptr;
    size_t len;
    size_t cap;
    int overflow;
    int bad_utf8;
} pk_outbuf_t;

static void pk_ob_put_bytes(pk_outbuf_t* ob, const void* data, size_t n) {
    if (ob->overflow || ob->bad_utf8) return;
    if (n > ob->cap - ob->len) { ob->overflow = 1; return; }
    pk_memcpy(ob->ptr + ob->len, data, n);
    ob->len += n;
}

static void pk_ob_put_char(pk_outbuf_t* ob, char c) { pk_ob_put_bytes(ob, &c, 1u); }
static void pk_ob_put_cstr(pk_outbuf_t* ob, const char* s) { pk_ob_put_bytes(ob, s, pk_strlen(s)); }

static void pk_ob_put_u64(pk_outbuf_t* ob, uint64_t v) {
    char tmp[32];
    int n = 0;
    do { tmp[n++] = (char)('0' + (v % 10u)); v /= 10u; } while (v > 0);
    while (n > 0) pk_ob_put_char(ob, tmp[--n]);
}

static void pk_ob_put_i64(pk_outbuf_t* ob, int64_t v) {
    if (v < 0) {
        pk_ob_put_char(ob, '-');
        uint64_t mag = (v == INT64_MIN) ? ((uint64_t)INT64_MAX + 1u) : (uint64_t)(-v);
        pk_ob_put_u64(ob, mag);
    } else {
        pk_ob_put_u64(ob, (uint64_t)v);
    }
}

static void pk_ob_put_u16_escape(pk_outbuf_t* ob, uint16_t u) {
    static const char kHex[17] = "0123456789abcdef";
    char esc[6] = {
        '\\', 'u',
        kHex[(u >> 12) & 0x0fu],
        kHex[(u >> 8) & 0x0fu],
        kHex[(u >> 4) & 0x0fu],
        kHex[u & 0x0fu]
    };
    pk_ob_put_bytes(ob, esc, 6u);
}

/* Canonical JSON string escaping matching Python json.dumps(..., ensure_ascii=True) byte-for-byte */
static void pk_ob_put_json_str(pk_outbuf_t* ob, const char* s) {
    pk_ob_put_char(ob, '"');
    if (s) {
        const uint8_t* p = (const uint8_t*)s;
        size_t slen = pk_strlen(s);
        size_t pos = 0;
        while (pos < slen && !ob->overflow && !ob->bad_utf8) {
            size_t consumed = 0;
            uint32_t cp = 0;
            if (!pk_utf8_decode_one(p + pos, slen - pos, &consumed, &cp)) {
                ob->bad_utf8 = 1;
                return;
            }
            pos += consumed;
            if (cp == '"')       pk_ob_put_cstr(ob, "\\\"");
            else if (cp == '\\') pk_ob_put_cstr(ob, "\\\\");
            else if (cp == '\b') pk_ob_put_cstr(ob, "\\b");
            else if (cp == '\f') pk_ob_put_cstr(ob, "\\f");
            else if (cp == '\n') pk_ob_put_cstr(ob, "\\n");
            else if (cp == '\r') pk_ob_put_cstr(ob, "\\r");
            else if (cp == '\t') pk_ob_put_cstr(ob, "\\t");
            else if (cp < 0x20u) {
                pk_ob_put_u16_escape(ob, (uint16_t)cp);
            } else if (cp < 0x7fu) {
                pk_ob_put_char(ob, (char)cp);
            } else if (cp <= 0xffffu) {
                pk_ob_put_u16_escape(ob, (uint16_t)cp);
            } else {
                uint32_t adj = cp - 0x10000u;
                uint16_t hi = (uint16_t)(0xd800u | (adj >> 10));
                uint16_t lo = (uint16_t)(0xdc00u | (adj & 0x3ffu));
                pk_ob_put_u16_escape(ob, hi);
                pk_ob_put_u16_escape(ob, lo);
            }
        }
    }
    pk_ob_put_char(ob, '"');
}

PK_API pk_status_t pk_vpke_pack_fp16(const uint8_t* fp16_payload_le, size_t payload_nbytes,
                                     const pk_vpke_params_t* params,
                                     uint8_t* out_buf, size_t out_cap, size_t* out_len,
                                     pk_vpke_header_t* out_hdr, pk_error_t* err) {
    if (!fp16_payload_le || !params || !out_len) {
        return pk_set_err(err, PK_ERR_INVALID_ARG, "invalid arguments to pk_vpke_pack_fp16");
    }
    if (params->seq_len == 0 || params->dim == 0) {
        return pk_set_err(err, PK_ERR_DIM_MISMATCH, "VPKE seq_len and dim must be >= 1");
    }
    uint32_t vlen = params->valid_len ? params->valid_len : params->seq_len;
    if (vlen == 0 || vlen > params->seq_len) {
        return pk_set_err(err, PK_ERR_DIM_MISMATCH, "VPKE valid_len out of range [1, seq_len]");
    }
    uint64_t expected_bytes = 0;
    if (!pk_mul_u64_checked((uint64_t)params->seq_len, (uint64_t)params->dim, &expected_bytes) ||
        !pk_mul_u64_checked(expected_bytes, 2u, &expected_bytes)) {
        return pk_set_err(err, PK_ERR_OVERFLOW, "VPKE payload byte count overflow");
    }
    if ((uint64_t)payload_nbytes != expected_bytes) {
        return pk_set_err(err, PK_ERR_DIM_MISMATCH, "VPKE payload byte count does not match seq_len * dim * 2");
    }
    if (!pk_all_fp16_finite(fp16_payload_le, payload_nbytes)) {
        return pk_set_err(err, PK_ERR_NON_FINITE, "non-finite FP16 value in VPKE payload");
    }

    const char* target_id = (params->target_id && params->target_id[0]) ? params->target_id : "z_image_turbo";
    const char* encoder_id = (params->target_encoder_id && params->target_encoder_id[0]) ? params->target_encoder_id : "Qwen/Qwen3-4B";
    const char* tap_spec = params->donor_tap_spec ? params->donor_tap_spec : "";
    const char* key_sha = params->key_version_sha256 ? params->key_version_sha256 : "";
    uint32_t max_bytes = params->max_packet_bytes ? params->max_packet_bytes : PK_VPKE_DEFAULT_MAX_BYTES;

    char payload_sha[65];
    pk_sha256_bytes(fp16_payload_le, payload_nbytes, NULL, payload_sha);

    /* Build canonical sorted-key JSON header (16 keys in exact ASCII order, matching Python ensure_ascii=True) */
    uint8_t hdr_stack[4096];
    pk_outbuf_t ob = { hdr_stack, 0, sizeof(hdr_stack), 0, 0 };
    pk_ob_put_cstr(&ob, "{\"dim\":");
    pk_ob_put_u64(&ob, params->dim);
    pk_ob_put_cstr(&ob, ",\"donor_forbidden_coord_d2027_zero_masked\":true");
    pk_ob_put_cstr(&ob, ",\"donor_tap_spec\":");
    pk_ob_put_json_str(&ob, tap_spec);
    pk_ob_put_cstr(&ob, ",\"dtype\":\"fp16\"");
    pk_ob_put_cstr(&ob, ",\"key_version_sha256\":");
    pk_ob_put_json_str(&ob, key_sha);
    pk_ob_put_cstr(&ob, ",\"layout\":\"row_major\"");
    pk_ob_put_cstr(&ob, ",\"payload_nbytes\":");
    pk_ob_put_u64(&ob, (uint64_t)payload_nbytes);
    pk_ob_put_cstr(&ob, ",\"payload_sha256\":");
    pk_ob_put_json_str(&ob, payload_sha);
    pk_ob_put_cstr(&ob, ",\"pre_cap_embedder\":true");
    pk_ob_put_cstr(&ob, ",\"schema_version\":");
    pk_ob_put_json_str(&ob, PK_VPKE_SCHEMA_VERSION);
    pk_ob_put_cstr(&ob, ",\"seq_len\":");
    pk_ob_put_u64(&ob, params->seq_len);
    pk_ob_put_cstr(&ob, ",\"shape\":[");
    pk_ob_put_u64(&ob, params->seq_len);
    pk_ob_put_char(&ob, ',');
    pk_ob_put_u64(&ob, params->dim);
    pk_ob_put_cstr(&ob, "],\"source_layer\":");
    pk_ob_put_i64(&ob, params->source_layer);
    pk_ob_put_cstr(&ob, ",\"target_encoder_id\":");
    pk_ob_put_json_str(&ob, encoder_id);
    pk_ob_put_cstr(&ob, ",\"target_id\":");
    pk_ob_put_json_str(&ob, target_id);
    pk_ob_put_cstr(&ob, ",\"valid_len\":");
    pk_ob_put_u64(&ob, vlen);
    pk_ob_put_char(&ob, '}');

    if (ob.bad_utf8) return pk_set_err(err, PK_ERR_BAD_JSON, "invalid UTF-8 in VPKE header string");
    if (ob.overflow) return pk_set_err(err, PK_ERR_BAD_HEADER, "VPKE header JSON exceeded 4 KiB");
    uint64_t total_len = 0;
    if (!pk_add_u64_checked(10u + (uint64_t)ob.len, (uint64_t)payload_nbytes, &total_len)) {
        return pk_set_err(err, PK_ERR_OVERFLOW, "VPKE packet size overflow");
    }
    if (total_len > (uint64_t)max_bytes) {
        return pk_set_err(err, PK_ERR_VPKE_SIZE_LIMIT, "VPKE packet size exceeds max_packet_bytes cap");
    }
    *out_len = (size_t)total_len;
    if (!out_buf || out_cap < (size_t)total_len) {
        return pk_set_err(err, PK_ERR_BUFFER_TOO_SMALL, "VPKE output buffer too small");
    }

    out_buf[0] = 'V'; out_buf[1] = 'P'; out_buf[2] = 'K'; out_buf[3] = 'E';
    pk_write_u16_le(out_buf + 4u, (uint16_t)PK_VPKE_VERSION);
    pk_write_u32_le(out_buf + 6u, (uint32_t)ob.len);
    pk_memcpy(out_buf + 10u, hdr_stack, ob.len);
    pk_memcpy(out_buf + 10u + ob.len, fp16_payload_le, payload_nbytes);

    if (out_hdr) {
        pk_memset(out_hdr, 0, sizeof(*out_hdr));
        pk_copy_str(out_hdr->schema_version, sizeof(out_hdr->schema_version), PK_VPKE_SCHEMA_VERSION);
        pk_copy_str(out_hdr->target_id, sizeof(out_hdr->target_id), target_id);
        pk_copy_str(out_hdr->target_encoder_id, sizeof(out_hdr->target_encoder_id), encoder_id);
        pk_copy_str(out_hdr->dtype, sizeof(out_hdr->dtype), "fp16");
        pk_copy_str(out_hdr->layout, sizeof(out_hdr->layout), "row_major");
        pk_copy_str(out_hdr->donor_tap_spec, sizeof(out_hdr->donor_tap_spec), tap_spec);
        pk_copy_str(out_hdr->key_version_sha256, sizeof(out_hdr->key_version_sha256), key_sha);
        pk_copy_str(out_hdr->payload_sha256, sizeof(out_hdr->payload_sha256), payload_sha);
        pk_sha256_bytes(out_buf, (size_t)total_len, NULL, out_hdr->packet_sha256);
        out_hdr->source_layer = params->source_layer;
        out_hdr->pre_cap_embedder = 1;
        out_hdr->donor_forbidden_coord_d2027_zero_masked = 1;
        out_hdr->seq_len = params->seq_len;
        out_hdr->valid_len = vlen;
        out_hdr->dim = params->dim;
        out_hdr->payload_nbytes = (uint32_t)payload_nbytes;
        out_hdr->header_nbytes = (uint32_t)ob.len;
        out_hdr->total_nbytes = (uint32_t)total_len;
    }
    return PK_OK;
}

PK_API pk_status_t pk_vpke_pack_f32(const float* embeds_f32, const pk_vpke_params_t* params,
                                    uint8_t* out_buf, size_t out_cap, size_t* out_len,
                                    pk_vpke_header_t* out_hdr, pk_error_t* err) {
    if (!embeds_f32 || !params || !out_len || params->seq_len == 0 || params->dim == 0) {
        return pk_set_err(err, PK_ERR_INVALID_ARG, "invalid arguments to pk_vpke_pack_f32");
    }
    size_t elems = 0, payload_bytes = 0;
    if (!pk_dims_bytes_checked(params->seq_len, params->dim, 2u, &elems, &payload_bytes) ||
        !pk_dims_bytes_checked(params->seq_len, params->dim, sizeof(float), NULL, NULL)) {
        return pk_set_err(err, PK_ERR_OVERFLOW, "VPKE payload size overflow");
    }
    uint8_t* fp16_buf = (uint8_t*)pk_malloc(payload_bytes);
    if (!fp16_buf) return pk_set_err(err, PK_ERR_OOM, "out of memory");
    pk_status_t st = pk_f32_to_fp16_le_array(embeds_f32, elems, fp16_buf, 1);
    if (st != PK_OK) {
        pk_free_mem(fp16_buf);
        return pk_set_err(err, st, "FP16 overflow/non-finite value in VPKE input");
    }
    st = pk_vpke_pack_fp16(fp16_buf, payload_bytes, params, out_buf, out_cap, out_len, out_hdr, err);
    pk_free_mem(fp16_buf);
    return st;
}

PK_API pk_status_t pk_vpke_unpack_verify(const uint8_t* packet, size_t packet_len,
                                         uint32_t max_packet_bytes, uint32_t expected_dim,
                                         pk_vpke_header_t* out_hdr,
                                         const uint8_t** out_payload_ptr, size_t* out_payload_nbytes,
                                         pk_error_t* err) {
    if (!packet) return pk_set_err(err, PK_ERR_INVALID_ARG, "packet pointer is NULL");
    uint32_t max_bytes = max_packet_bytes ? max_packet_bytes : PK_VPKE_DEFAULT_MAX_BYTES;
    if (packet_len > (size_t)max_bytes) {
        return pk_set_err(err, PK_ERR_VPKE_SIZE_LIMIT, "VPKE packet length exceeds max_packet_bytes cap");
    }
    if (packet_len < 10u || pk_memcmp(packet, "VPKE", 4u) != 0) {
        return pk_set_err(err, PK_ERR_VPKE_MAGIC, "invalid VPKE packet magic");
    }
    uint16_t ver = pk_read_u16_le(packet + 4u);
    uint32_t hlen = pk_read_u32_le(packet + 6u);
    if (ver != (uint16_t)PK_VPKE_VERSION) {
        return pk_set_err(err, PK_ERR_VPKE_VERSION, "unsupported VPKE packet version");
    }
    if (hlen < 2u || (size_t)hlen > packet_len - 10u) {
        return pk_set_err(err, PK_ERR_TRUNCATED, "truncated VPKE header");
    }

    pk_vpke_header_t hdr;
    pk_memset(&hdr, 0, sizeof(hdr));
    hdr.source_layer = -2;
    hdr.pre_cap_embedder = 1;

    int has_schema = 0, has_dtype = 0, has_layout = 0, has_shape = 0;
    int has_seq = 0, has_dim = 0, has_valid = 0, has_nbytes = 0, has_sha = 0;
    int has_pre_cap = 0, has_d2027 = 0;
    uint32_t shape_seq = 0u, shape_dim = 0u;
    char norm_expected[65];
    norm_expected[0] = '\0';

    pk_json_t j = { (const char*)(packet + 10u), (size_t)hlen, 0, 0 };
    if (!pk_json_expect(&j, '{')) return pk_set_err(err, PK_ERR_BAD_JSON, "VPKE header must be JSON object");
    if (pk_json_peek(&j) == '}') return pk_set_err(err, PK_ERR_BAD_HEADER, "empty VPKE header");

    pk_strset_t seen = { NULL, 0, 0 };
    for (;;) {
        char* k = NULL;
        pk_status_t st = pk_json_read_string(&j, &k, NULL);
        if (st != PK_OK) { pk_strset_free(&seen); return pk_set_err(err, st, "malformed key in VPKE header"); }
        st = pk_strset_insert(&seen, k);
        if (st != PK_OK) {
            pk_free_mem(k);
            pk_strset_free(&seen);
            return pk_set_err(err, st == PK_ERR_OOM ? PK_ERR_OOM : PK_ERR_BAD_HEADER,
                              st == PK_ERR_OOM ? "out of memory" : "duplicate key in VPKE header");
        }
        if (!pk_json_expect(&j, ':')) {
            pk_free_mem(k);
            pk_strset_free(&seen);
            return pk_set_err(err, PK_ERR_BAD_JSON, "expected ':' in VPKE header");
        }

        if (pk_strcmp(k, "schema_version") == 0 || pk_strcmp(k, "target_id") == 0 ||
            pk_strcmp(k, "target_encoder_id") == 0 || pk_strcmp(k, "dtype") == 0 ||
            pk_strcmp(k, "layout") == 0 || pk_strcmp(k, "donor_tap_spec") == 0 ||
            pk_strcmp(k, "key_version_sha256") == 0 || pk_strcmp(k, "payload_sha256") == 0) {
            char* sv = NULL;
            size_t sv_len = 0;
            st = pk_json_read_string(&j, &sv, &sv_len);
            if (st != PK_OK) { pk_free_mem(k); pk_strset_free(&seen); return pk_set_err(err, st, "VPKE header string parse error"); }
            if (pk_strcmp(k, "schema_version") == 0) {
                if (sv_len != pk_strlen(PK_VPKE_SCHEMA_VERSION) || pk_strcmp(sv, PK_VPKE_SCHEMA_VERSION) != 0) {
                    pk_free_mem(sv); pk_free_mem(k); pk_strset_free(&seen);
                    return pk_set_err(err, PK_ERR_BAD_HEADER, "unsupported VPKE schema_version");
                }
                pk_copy_str(hdr.schema_version, sizeof(hdr.schema_version), sv);
                has_schema = 1;
            } else if (pk_strcmp(k, "dtype") == 0) {
                if (sv_len != 4u || pk_strcmp(sv, "fp16") != 0) {
                    pk_free_mem(sv); pk_free_mem(k); pk_strset_free(&seen);
                    return pk_set_err(err, PK_ERR_UNSUPPORTED_DTYPE, "unsupported VPKE dtype (expected fp16)");
                }
                pk_copy_str(hdr.dtype, sizeof(hdr.dtype), sv);
                has_dtype = 1;
            } else if (pk_strcmp(k, "layout") == 0) {
                if (sv_len != 9u || pk_strcmp(sv, "row_major") != 0) {
                    pk_free_mem(sv); pk_free_mem(k); pk_strset_free(&seen);
                    return pk_set_err(err, PK_ERR_UNSUPPORTED_LAYOUT, "unsupported VPKE layout (expected row_major)");
                }
                pk_copy_str(hdr.layout, sizeof(hdr.layout), sv);
                has_layout = 1;
            } else if (pk_strcmp(k, "payload_sha256") == 0) {
                /* Validate full string length and hex digits BEFORE copying into fixed buffer */
                if (sv_len != 64u || !pk_normalize_sha256_hex(sv, norm_expected)) {
                    pk_free_mem(sv); pk_free_mem(k); pk_strset_free(&seen);
                    return pk_set_err(err, PK_ERR_VPKE_SHA256, "invalid payload_sha256 hex in VPKE header");
                }
                pk_copy_str(hdr.payload_sha256, sizeof(hdr.payload_sha256), norm_expected);
                has_sha = 1;
            } else if (pk_strcmp(k, "key_version_sha256") == 0) {
                if (sv_len >= sizeof(hdr.key_version_sha256)) {
                    pk_free_mem(sv); pk_free_mem(k); pk_strset_free(&seen);
                    return pk_set_err(err, PK_ERR_BAD_HEADER, "VPKE key_version_sha256 exceeds 64 chars");
                }
                pk_copy_str(hdr.key_version_sha256, sizeof(hdr.key_version_sha256), sv);
            } else if (pk_strcmp(k, "target_id") == 0) {
                pk_copy_str(hdr.target_id, sizeof(hdr.target_id), sv);
            } else if (pk_strcmp(k, "target_encoder_id") == 0) {
                pk_copy_str(hdr.target_encoder_id, sizeof(hdr.target_encoder_id), sv);
            } else {
                pk_copy_str(hdr.donor_tap_spec, sizeof(hdr.donor_tap_spec), sv);
            }
            pk_free_mem(sv);
        } else if (pk_strcmp(k, "shape") == 0) {
            if (!pk_json_expect(&j, '[')) {
                pk_free_mem(k); pk_strset_free(&seen);
                return pk_set_err(err, PK_ERR_BAD_HEADER, "VPKE shape must be a 2-element integer array");
            }
            uint64_t s0 = 0, s1 = 0;
            if (pk_json_read_u64(&j, &s0) != PK_OK || !pk_json_expect(&j, ',') ||
                pk_json_read_u64(&j, &s1) != PK_OK || !pk_json_expect(&j, ']') ||
                s0 == 0u || s1 == 0u || s0 > UINT32_MAX || s1 > UINT32_MAX) {
                pk_free_mem(k); pk_strset_free(&seen);
                return pk_set_err(err, PK_ERR_BAD_HEADER, "invalid VPKE shape array");
            }
            shape_seq = (uint32_t)s0;
            shape_dim = (uint32_t)s1;
            has_shape = 1;
        } else if (pk_strcmp(k, "seq_len") == 0 || pk_strcmp(k, "valid_len") == 0 ||
                   pk_strcmp(k, "dim") == 0 || pk_strcmp(k, "payload_nbytes") == 0) {
            uint64_t uv = 0;
            st = pk_json_read_u64(&j, &uv);
            if (st != PK_OK || uv > UINT32_MAX) {
                pk_free_mem(k); pk_strset_free(&seen);
                return pk_set_err(err, PK_ERR_BAD_HEADER, "invalid VPKE uint field");
            }
            if (pk_strcmp(k, "seq_len") == 0)        { hdr.seq_len = (uint32_t)uv; has_seq = 1; }
            else if (pk_strcmp(k, "valid_len") == 0) { hdr.valid_len = (uint32_t)uv; has_valid = 1; }
            else if (pk_strcmp(k, "dim") == 0)       { hdr.dim = (uint32_t)uv; has_dim = 1; }
            else                                     { hdr.payload_nbytes = (uint32_t)uv; has_nbytes = 1; }
        } else if (pk_strcmp(k, "source_layer") == 0) {
            int64_t iv = 0;
            st = pk_json_read_i64(&j, &iv);
            if (st != PK_OK || iv < INT32_MIN || iv > INT32_MAX) {
                pk_free_mem(k); pk_strset_free(&seen);
                return pk_set_err(err, PK_ERR_BAD_HEADER, "invalid source_layer");
            }
            hdr.source_layer = (int32_t)iv;
        } else if (pk_strcmp(k, "pre_cap_embedder") == 0) {
            st = pk_json_read_bool(&j, &hdr.pre_cap_embedder);
            if (st != PK_OK) { pk_free_mem(k); pk_strset_free(&seen); return pk_set_err(err, PK_ERR_BAD_HEADER, "invalid pre_cap_embedder"); }
            has_pre_cap = 1;
        } else if (pk_strcmp(k, "donor_forbidden_coord_d2027_zero_masked") == 0) {
            st = pk_json_read_bool(&j, &hdr.donor_forbidden_coord_d2027_zero_masked);
            if (st != PK_OK) { pk_free_mem(k); pk_strset_free(&seen); return pk_set_err(err, PK_ERR_BAD_HEADER, "invalid d2027 bool"); }
            has_d2027 = 1;
        } else {
            st = pk_json_skip_value(&j);
            if (st != PK_OK) { pk_free_mem(k); pk_strset_free(&seen); return pk_set_err(err, st, "malformed extra field in VPKE header"); }
        }
        pk_free_mem(k);
        int nx = pk_json_peek(&j);
        if (nx == ',') { ++j.pos; continue; }
        if (nx == '}') { ++j.pos; break; }
        pk_strset_free(&seen);
        return pk_set_err(err, PK_ERR_BAD_JSON, "expected ',' or '}' in VPKE header");
    }
    pk_strset_free(&seen);
    pk_json_skip_ws(&j);
    if (j.pos != j.len) return pk_set_err(err, PK_ERR_BAD_JSON, "trailing bytes in VPKE header JSON");

    if (!has_schema || !has_dtype || !has_layout || !has_shape || !has_seq || !has_dim || !has_nbytes || !has_sha) {
        return pk_set_err(err, PK_ERR_BAD_HEADER, "VPKE header missing required fields");
    }
    if (has_pre_cap && !hdr.pre_cap_embedder) {
        return pk_set_err(err, PK_ERR_BAD_HEADER, "VPKE pre_cap_embedder must be true");
    }
    if (has_d2027 && !hdr.donor_forbidden_coord_d2027_zero_masked) {
        return pk_set_err(err, PK_ERR_FORBIDDEN_COORD_NONZERO, "VPKE donor_forbidden_coord_d2027_zero_masked must be true");
    }
    if (!has_valid) hdr.valid_len = hdr.seq_len;
    if (hdr.seq_len == 0 || hdr.dim == 0 || hdr.valid_len == 0 || hdr.valid_len > hdr.seq_len) {
        return pk_set_err(err, PK_ERR_DIM_MISMATCH, "invalid VPKE seq_len/valid_len/dim");
    }
    if (shape_seq != hdr.seq_len || shape_dim != hdr.dim) {
        return pk_set_err(err, PK_ERR_DIM_MISMATCH, "VPKE shape array contradicts seq_len/dim");
    }
    if (expected_dim > 0 && hdr.dim != expected_dim) {
        return pk_set_err(err, PK_ERR_DIM_MISMATCH, "VPKE dim does not match expected_dim");
    }

    const uint8_t* payload = packet + 10u + (size_t)hlen;
    size_t payload_len = packet_len - 10u - (size_t)hlen;
    if (payload_len != (size_t)hdr.payload_nbytes) {
        return pk_set_err(err, PK_ERR_BOUNDS, "VPKE payload byte count mismatch");
    }
    uint64_t expected_bytes = 0;
    if (!pk_mul_u64_checked((uint64_t)hdr.seq_len, (uint64_t)hdr.dim, &expected_bytes) ||
        !pk_mul_u64_checked(expected_bytes, 2u, &expected_bytes) ||
        expected_bytes != (uint64_t)payload_len) {
        return pk_set_err(err, PK_ERR_DIM_MISMATCH, "VPKE payload bytes != seq_len * dim * 2");
    }

    char obs_sha[65];
    pk_sha256_bytes(payload, payload_len, NULL, obs_sha);
    if (pk_strcmp(obs_sha, norm_expected) != 0) {
        return pk_set_err(err, PK_ERR_VPKE_SHA256, "VPKE payload SHA-256 mismatch (tampered or corrupt)");
    }
    if (!pk_all_fp16_finite(payload, payload_len)) {
        return pk_set_err(err, PK_ERR_NON_FINITE, "decoded VPKE payload contains non-finite FP16 values");
    }

    hdr.header_nbytes = hlen;
    hdr.total_nbytes = (uint32_t)packet_len;
    pk_sha256_bytes(packet, packet_len, NULL, hdr.packet_sha256);

    if (out_hdr) *out_hdr = hdr;
    if (out_payload_ptr) *out_payload_ptr = payload;
    if (out_payload_nbytes) *out_payload_nbytes = payload_len;
    return PK_OK;
}

PK_API pk_status_t pk_vpke_unpack_f32(const uint8_t* packet, size_t packet_len,
                                      uint32_t max_packet_bytes, uint32_t expected_dim,
                                      pk_vpke_header_t* out_hdr,
                                      float* out_f32, size_t out_f32_cap, pk_error_t* err) {
    pk_vpke_header_t hdr;
    const uint8_t* payload = NULL;
    size_t payload_nbytes = 0;
    pk_status_t st = pk_vpke_unpack_verify(packet, packet_len, max_packet_bytes, expected_dim,
                                           &hdr, &payload, &payload_nbytes, err);
    if (st != PK_OK) return st;
    size_t elems = payload_nbytes / 2u;
    if (out_hdr) *out_hdr = hdr;
    if (!out_f32 || out_f32_cap < elems) {
        return pk_set_err(err, PK_ERR_BUFFER_TOO_SMALL, "output float buffer too small for VPKE payload");
    }
    return pk_fp16_le_to_f32_array(payload, elems, out_f32, 1);
}

#ifdef __cplusplus
}
#endif

#endif /* PLATOS_KEY_IMPLEMENTATION */
#endif /* PLATOS_KEY_H */
