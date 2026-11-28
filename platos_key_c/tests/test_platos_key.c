/*
 * test_platos_key.c - Comprehensive pure-C11 unit, adversarial/fuzz, SHA-256,
 *                     d_2027, VPKE v1, and numerical exactness test suite.
 * SPDX-License-Identifier: Apache-2.0
 */
#define PLATOS_KEY_IMPLEMENTATION
#include "platos_key.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        g_fail++; \
    } else { \
        g_pass++; \
    } \
} while (0)

/* Helper: construct a valid safetensors byte buffer in memory */
typedef struct {
    const char* name;
    const char* dtype;
    uint32_t ndim;
    uint64_t shape[4];
    const void* data;
    size_t nbytes;
} test_tensor_t;

static uint8_t* build_safetensors(const char* meta_json_inner, const test_tensor_t* ts, size_t nts, size_t* out_len) {
    char hdr[16384];
    size_t pos = 0;
    pos += (size_t)snprintf(hdr + pos, sizeof(hdr) - pos, "{");
    int need_comma = 0;
    if (meta_json_inner && meta_json_inner[0] != '\0') {
        pos += (size_t)snprintf(hdr + pos, sizeof(hdr) - pos, "\"__metadata__\":{%s}", meta_json_inner);
        need_comma = 1;
    }
    size_t data_off = 0;
    for (size_t i = 0; i < nts; ++i) {
        if (need_comma) pos += (size_t)snprintf(hdr + pos, sizeof(hdr) - pos, ",");
        need_comma = 1;
        pos += (size_t)snprintf(hdr + pos, sizeof(hdr) - pos, "\"%s\":{\"dtype\":\"%s\",\"shape\":[",
                                ts[i].name, ts[i].dtype);
        for (uint32_t d = 0; d < ts[i].ndim; ++d) {
            pos += (size_t)snprintf(hdr + pos, sizeof(hdr) - pos, "%s%llu", d ? "," : "", (unsigned long long)ts[i].shape[d]);
        }
        size_t end = data_off + ts[i].nbytes;
        pos += (size_t)snprintf(hdr + pos, sizeof(hdr) - pos, "],\"data_offsets\":[%zu,%zu]}", data_off, end);
        data_off = end;
    }
    pos += (size_t)snprintf(hdr + pos, sizeof(hdr) - pos, "}");
    /* Pad header with spaces to 8-byte alignment like HuggingFace safetensors */
    while ((pos & 7u) != 0u) hdr[pos++] = ' ';

    size_t total = 8u + pos + data_off;
    uint8_t* buf = (uint8_t*)malloc(total);
    if (!buf) return NULL;
    uint64_t hl = (uint64_t)pos;
    for (int i = 0; i < 8; ++i) buf[i] = (uint8_t)((hl >> (i * 8)) & 0xffu);
    memcpy(buf + 8u, hdr, pos);
    size_t cur = 8u + pos;
    for (size_t i = 0; i < nts; ++i) {
        if (ts[i].nbytes > 0) memcpy(buf + cur, ts[i].data, ts[i].nbytes);
        cur += ts[i].nbytes;
    }
    *out_len = total;
    return buf;
}

static void test_sha256_nist(void) {
    char hex[65];
    pk_sha256_bytes("", 0u, NULL, hex);
    CHECK(strcmp(hex, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") == 0, "SHA-256 empty");

    pk_sha256_bytes("abc", 3u, NULL, hex);
    CHECK(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0, "SHA-256 abc");

    const char* s448 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    pk_sha256_bytes(s448, strlen(s448), NULL, hex);
    CHECK(strcmp(hex, "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1") == 0, "SHA-256 448-bit");

    /* Streaming 1,000,000 'a's */
    pk_sha256_ctx_t ctx;
    pk_sha256_init(&ctx);
    char chunk[1000];
    memset(chunk, 'a', sizeof(chunk));
    for (int i = 0; i < 1000; ++i) pk_sha256_update(&ctx, chunk, sizeof(chunk));
    uint8_t dig[32];
    pk_sha256_final(&ctx, dig);
    pk_sha256_hex(dig, hex);
    CHECK(strcmp(hex, "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0") == 0, "SHA-256 1M 'a'");
}

static void test_fp16_bf16_exact(void) {
    /* Exhaustive round-trip of all 65,536 binary16 patterns */
    int exact_rt = 1;
    for (uint32_t b = 0; b < 65536u; ++b) {
        uint16_t h = (uint16_t)b;
        float f = pk_fp16_to_f32(h);
        uint16_t h2 = pk_f32_to_fp16_rne(f);
        if ((h & 0x7c00u) == 0x7c00u && (h & 0x03ffu) != 0u) {
            /* NaN stays NaN */
            if ((h2 & 0x7c00u) != 0x7c00u || (h2 & 0x03ffu) == 0u) { exact_rt = 0; break; }
        } else {
            if (h != h2) { exact_rt = 0; break; }
        }
    }
    CHECK(exact_rt, "exhaustive 65536 FP16->F32->FP16 round-trip exact");
    /* Ties-to-even check: 1.0 + 0.5 ULP (1.0 + 2^-11) -> rounds to even (1.0 == 0x3c00) */
    CHECK(pk_f32_to_fp16_rne(1.0f + ldexpf(1.0f, -11)) == 0x3c00u, "FP16 RNE tie-to-even down");
    /* 1.0 + 1.5 ULP (1.0 + 3*2^-11) -> rounds to even (0x3c02) */
    CHECK(pk_f32_to_fp16_rne(1.0f + 3.0f * ldexpf(1.0f, -11)) == 0x3c02u, "FP16 RNE tie-to-even up");
    /* Overflow -> +Inf (0x7c00), fail-closed finite check catches it */
    uint16_t ovf = pk_f32_to_fp16_rne(70000.0f);
    CHECK(ovf == 0x7c00u && !pk_fp16_is_finite(ovf), "FP16 overflow -> +Inf detected non-finite");
    /* BF16 round-trip for normal value */
    uint16_t b16 = pk_f32_to_bf16_rne(-3.5f);
    CHECK(pk_bf16_to_f32(b16) == -3.5f, "BF16 round-trip exact");
}

static void test_layouts_and_exact_projection(void) {
    /* 1) platos_key_v2 with F16 R, per_layer_scale, pooled.*, branch.extra.*, prefix/suffix, sink */
    float R_f[6] = { 1.0f, 2.0f, 3.0f, 4.0f, -1.0f, 0.5f }; /* [2, 3] */
    uint8_t R_f16[12];
    pk_f32_to_fp16_le_array(R_f, 6u, R_f16, 1);
    float dm_f[2] = { 0.25f, -0.5f };
    float tm_f[3] = { 10.0f, 20.0f, 30.0f };
    float sc_f[1] = { 2.0f };
    float pls_f[2] = { 0.5f, 3.0f }; /* layer_dims = [1, 2] */
    float pR_f[4] = { 0.5f, -0.5f, 1.0f, 2.0f }; /* [2, 2] */
    float pdm_f[2] = { 0.0f, 0.0f };
    float ptm_f[2] = { 1.0f, -1.0f };
    float psc_f[1] = { 1.5f };
    float bR_f[2] = { 3.0f, -2.0f }; /* [2, 1] */
    float bdm_f[2] = { 0.0f, 0.0f };
    float btm_f[1] = { 5.0f };
    float bsc_f[1] = { 1.0f };
    float pre_f[3] = { 100.0f, 101.0f, 102.0f }; /* [1, 3] */
    float suf_f[3] = { 200.0f, 201.0f, 202.0f }; /* [1, 3] */
    float sink_f[3] = { -9.0f, -8.0f, -7.0f };   /* [3] */

    test_tensor_t ts[] = {
        { "R", "F16", 2, {2, 3}, R_f16, sizeof(R_f16) },
        { "donor_mean", "F32", 1, {2}, dm_f, sizeof(dm_f) },
        { "target_mean", "F32", 1, {3}, tm_f, sizeof(tm_f) },
        { "scale", "F32", 1, {1}, sc_f, sizeof(sc_f) },
        { "per_layer_scale", "F32", 1, {2}, pls_f, sizeof(pls_f) },
        { "pooled.R", "F32", 2, {2, 2}, pR_f, sizeof(pR_f) },
        { "pooled.donor_mean", "F32", 1, {2}, pdm_f, sizeof(pdm_f) },
        { "pooled.target_mean", "F32", 1, {2}, ptm_f, sizeof(ptm_f) },
        { "pooled.scale", "F32", 1, {1}, psc_f, sizeof(psc_f) },
        { "branch.aux.R", "F32", 2, {2, 1}, bR_f, sizeof(bR_f) },
        { "branch.aux.donor_mean", "F32", 1, {2}, bdm_f, sizeof(bdm_f) },
        { "branch.aux.target_mean", "F32", 1, {1}, btm_f, sizeof(btm_f) },
        { "branch.aux.scale", "F32", 1, {1}, bsc_f, sizeof(bsc_f) },
        { "prefix_embeds", "F32", 2, {1, 3}, pre_f, sizeof(pre_f) },
        { "suffix_embeds", "F32", 2, {1, 3}, suf_f, sizeof(suf_f) },
        { "sink_embedding", "F32", 1, {3}, sink_f, sizeof(sink_f) }
    };
    size_t sz = 0;
    uint8_t* raw = build_safetensors(
        "\"format\":\"platos_key_v2\",\"layer_dims_json\":\"[1, 2]\",\"target_id\":\"p_image_oss\",\"sink_mode\":\"replace_token0\",\"pooled_donor_pooling\":\"mean\"",
        ts, sizeof(ts) / sizeof(ts[0]), &sz);
    CHECK(raw != NULL, "build v2 safetensors");

    char expected_sha[65];
    pk_sha256_bytes(raw, sz, NULL, expected_sha);

    pk_load_options_t opts;
    memset(&opts, 0, sizeof(opts));
    opts.expected_sha256 = expected_sha;
    opts.borrow_memory = 1;
    pk_key_t* key = NULL;
    pk_error_t err;
    pk_status_t st = pk_load_memory(raw, sz, &opts, &key, &err);
    CHECK(st == PK_OK && key != NULL, "load v2 with pinned sha256 + borrow_memory");

    pk_info_t info;
    pk_get_info(key, &info);
    CHECK(info.d_in == 2 && info.d_out == 3 && info.has_per_layer_scale == 1 && info.has_pooled_branch == 1 &&
          info.num_extra_branches == 1 && info.prefix_tokens == 1 && info.suffix_tokens == 1 && info.has_sink_embedding == 1,
          "v2 introspection fields exact");

    /* x = [[1.25, 0.5], [2.25, -1.5]] -> centered = [[1.0, 1.0], [2.0, -1.0]] */
    /* proj = [[5.0, 1.0, 3.5], [-2.0, 5.0, 5.5]] */
    /* scale=2, col_scale=[0.5, 3, 3] => (2*proj)*col_scale = [[5.0, 6.0, 21.0], [-2.0, 30.0, 33.0]] */
    /* + target_mean [10,20,30] => [[15.0, 26.0, 51.0], [8.0, 50.0, 63.0]] */
    float x[4] = { 1.25f, 0.5f, 2.25f, -1.5f };
    float y[6] = {0};
    uint32_t out_rows = 0;
    st = pk_project_f32(key, x, 2u, PK_FLAG_NONE, y, &out_rows, &err);
    CHECK(st == PK_OK && out_rows == 2u, "v2 primary project ok");
    CHECK(y[0] == 15.0f && y[1] == 26.0f && y[2] == 51.0f && y[3] == 8.0f && y[4] == 50.0f && y[5] == 63.0f,
          "v2 primary with per_layer_scale exact 0-ULP");

    /* With sink (replace_token0) + bookends: [pre, sink, y[1], suf] => 4 rows */
    float y_bk[12] = {0};
    st = pk_project_f32(key, x, 2u, PK_FLAG_INCLUDE_BOOKENDS | PK_FLAG_APPLY_SINK, y_bk, &out_rows, &err);
    CHECK(st == PK_OK && out_rows == 4u && y_bk[0] == 100.0f && y_bk[3] == -9.0f && y_bk[6] == 8.0f && y_bk[9] == 200.0f,
          "v2 sink replace_token0 + bookends exact");

    /* Pooled branch: mean(x) = [1.75, -0.5] -> @ [[0.5,-0.5],[1,2]] = [0.375, -1.875] * 1.5 + [1,-1] = [1.5625, -3.8125] */
    float yp[2] = {0};
    st = pk_project_pooled_f32(key, x, 2u, PK_FLAG_NONE, yp, &err);
    CHECK(st == PK_OK && yp[0] == 1.5625f && yp[1] == -3.8125f, "v2 pooled branch exact");

    /* Extra branch "aux" */
    float ya[2] = {0};
    st = pk_project_branch_f32(key, "aux", x, 2u, PK_FLAG_NONE, ya, &err);
    CHECK(st == PK_OK && ya[0] == 7.75f && ya[1] == 14.75f, "v2 extra branch exact");

    /* SHA-256 tamper rejection (flip 1 bit) */
    raw[sz - 1u] ^= 0x01u;
    pk_key_t* bad = NULL;
    st = pk_load_memory(raw, sz, &opts, &bad, &err);
    CHECK(st == PK_ERR_SHA256_MISMATCH && bad == NULL, "SHA-256 1-bit tamper rejected fail-closed");

    pk_free(key);
    free(raw);

    /* 2) SVD layout U_r [2, 2] + V_r [2, 2] + aliasing in_x == out_y + L2 norm */
    float U_f[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    float V_f[4] = { 0.5f, -1.0f, 1.5f, 2.0f };
    test_tensor_t ts_svd[] = {
        { "U_r", "F32", 2, {2, 2}, U_f, sizeof(U_f) },
        { "V_r", "F32", 2, {2, 2}, V_f, sizeof(V_f) }
    };
    raw = build_safetensors("\"format\":\"platos_key_svd_v1\"", ts_svd, 2u, &sz);
    st = pk_load_memory(raw, sz, NULL, &key, &err);
    CHECK(st == PK_OK && key != NULL, "load SVD U_r+V_r layout");
    /* U @ V = [[3.5, 3.0], [7.5, 5.0]]; x=[1, 2] -> y=[18.5, 13.0] */
    float xy[2] = { 1.0f, 2.0f };
    st = pk_project_f32(key, xy, 1u, PK_FLAG_NONE, xy, NULL, &err);
    CHECK(st == PK_OK && xy[0] == 18.5f && xy[1] == 13.0f, "SVD exact + in-place aliasing safe");
    pk_free(key);
    free(raw);

    /* 3) affine_W_yue2 + b_yue2 */
    float Wy_f[4] = { 2.0f, 0.0f, 0.0f, -3.0f };
    float by_f[2] = { 0.5f, 1.5f };
    test_tensor_t ts_y[] = {
        { "W_yue2", "F32", 2, {2, 2}, Wy_f, sizeof(Wy_f) },
        { "b_yue2", "F32", 1, {2}, by_f, sizeof(by_f) }
    };
    raw = build_safetensors("", ts_y, 2u, &sz);
    st = pk_load_memory(raw, sz, NULL, &key, &err);
    CHECK(st == PK_OK, "load affine_W_yue2 layout");
    float xy2[2] = { 3.0f, 4.0f }, yy2[2] = {0};
    st = pk_project_f32(key, xy2, 1u, PK_FLAG_NONE, yy2, NULL, &err);
    CHECK(st == PK_OK && yy2[0] == 6.5f && yy2[1] == -10.5f, "affine_W_yue2 exact");
    pk_free(key);
    free(raw);

    /* 4) Reject U_bad anti-cartridge fail-closed */
    float Ubad[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
    test_tensor_t ts_bad[] = { { "U_bad", "F32", 2, {2, 2}, Ubad, sizeof(Ubad) } };
    raw = build_safetensors("", ts_bad, 1u, &sz);
    st = pk_load_memory(raw, sz, NULL, &key, &err);
    CHECK(st == PK_ERR_UNSUPPORTED_LAYOUT && key == NULL, "anti-cartridge U_bad rejected fail-closed");
    free(raw);
}

static void test_d2027_enforcement(void) {
    /* Build a real-width 2304 -> 4 Inkling single-tap key with forbidden_coord_d2027_zero_masked=true */
    const uint32_t d_in = PK_INKLING_HIDDEN_SIZE;
    const uint32_t d_out = 4u;
    float* R = (float*)calloc((size_t)d_in * d_out, sizeof(float));
    R[0 * d_out + 0] = 2.0f;
    R[PK_INKLING_FORBIDDEN_COORD * d_out + 0] = 1000.0f; /* huge weight on d_2027 to expose any leak */
    test_tensor_t ts[] = { { "R", "F32", 2, {d_in, d_out}, R, (size_t)d_in * d_out * sizeof(float) } };
    size_t sz = 0;
    uint8_t* raw = build_safetensors("\"forbidden_coord_d2027_zero_masked\":\"true\",\"tap_spec\":\"visit_23\"", ts, 1u, &sz);
    free(R);

    pk_key_t* key = NULL;
    pk_error_t err;
    CHECK(pk_load_memory(raw, sz, NULL, &key, &err) == PK_OK, "load 2304-dim Inkling key");

    float* x = (float*)calloc(d_in, sizeof(float));
    float y[4] = {0};
    x[0] = 3.0f;
    x[PK_INKLING_FORBIDDEN_COORD] = 0.0f;
    CHECK(pk_project_f32(key, x, 1u, PK_FLAG_NONE, y, NULL, &err) == PK_OK && y[0] == 6.0f,
          "d_2027 == 0.0 passes");

    x[PK_INKLING_FORBIDDEN_COORD] = 1e-6f;
    CHECK(pk_project_f32(key, x, 1u, PK_FLAG_NONE, y, NULL, &err) == PK_ERR_FORBIDDEN_COORD_NONZERO,
          "non-zero d_2027 rejected fail-closed by default");

    /* Explicit PK_FLAG_ZERO_MASK_D2027 zeroes x[2027] before centering (matches ingine::PlatosKey::project_cpu) */
    CHECK(pk_project_f32(key, x, 1u, PK_FLAG_ZERO_MASK_D2027, y, NULL, &err) == PK_OK && y[0] == 6.0f,
          "PK_FLAG_ZERO_MASK_D2027 masks x[2027] cleanly");

    /* Tap verifier on [2, 4, 2304] */
    float* taps = (float*)calloc(2u * PK_INKLING_NUM_TAPS * d_in, sizeof(float));
    taps[(0u * 4u + 1u) * d_in + 0u] = 3.0f;
    float yt[8] = {0};
    CHECK(pk_project_taps_f32(key, taps, 2u, PK_FLAG_NONE, yt, NULL, &err) == PK_OK && yt[0] == 6.0f,
          "taps [2,4,2304] visit_23 clean d_2027 ok");
    taps[(1u * 4u + 3u) * d_in + PK_INKLING_FORBIDDEN_COORD] = -0.25f;
    CHECK(pk_project_taps_f32(key, taps, 2u, PK_FLAG_NONE, yt, NULL, &err) == PK_ERR_FORBIDDEN_COORD_NONZERO,
          "taps non-zero d_2027 in slot 3 rejected fail-closed");

    free(taps); free(x); pk_free(key); free(raw);
}

static void test_malformed_safetensors_fuzz(void) {
    pk_key_t* key = NULL;
    pk_error_t err;

    /* 1. Truncated < 8 bytes */
    uint8_t tiny[4] = {1, 2, 3, 4};
    CHECK(pk_load_memory(tiny, sizeof(tiny), NULL, &key, &err) == PK_ERR_TRUNCATED, "reject <8B");

    /* 2. Huge header_len overflow (UINT64_MAX) */
    uint8_t huge[16];
    memset(huge, 0xff, 8u);
    memset(huge + 8u, '{', 8u);
    CHECK(pk_load_memory(huge, sizeof(huge), NULL, &key, &err) == PK_ERR_BAD_HEADER, "reject UINT64_MAX header_len");

    /* 3. Malformed JSON */
    uint8_t badjson[32];
    memset(badjson, 0, sizeof(badjson));
    badjson[0] = 10;
    memcpy(badjson + 8, "{bad json!", 10);
    CHECK(pk_load_memory(badjson, 18, NULL, &key, &err) == PK_ERR_BAD_JSON, "reject malformed JSON");

    /* 4. Trailing non-whitespace garbage after header JSON */
    uint8_t trail[32];
    memset(trail, 0, sizeof(trail));
    trail[0] = 5;
    memcpy(trail + 8, "{}xxx", 5);
    CHECK(pk_load_memory(trail, 13, NULL, &key, &err) == PK_ERR_BAD_JSON, "reject trailing garbage");

    /* 5. Out-of-bounds data_offsets */
    const char* oob_hdr = "{\"R\":{\"dtype\":\"F32\",\"shape\":[1,1],\"data_offsets\":[0,9999]}}";
    size_t hl = strlen(oob_hdr);
    uint8_t* buf = (uint8_t*)calloc(8u + hl + 4u, 1u);
    pk_write_u32_le(buf, (uint32_t)hl);
    memcpy(buf + 8u, oob_hdr, hl);
    CHECK(pk_load_memory(buf, 8u + hl + 4u, NULL, &key, &err) == PK_ERR_BOUNDS, "reject out-of-bounds offsets");
    free(buf);

    /* 6. Shape numel integer overflow */
    const char* ovf_hdr = "{\"R\":{\"dtype\":\"F32\",\"shape\":[4294967296,4294967296],\"data_offsets\":[0,0]}}";
    hl = strlen(ovf_hdr);
    buf = (uint8_t*)calloc(8u + hl, 1u);
    pk_write_u32_le(buf, (uint32_t)hl);
    memcpy(buf + 8u, ovf_hdr, hl);
    CHECK(pk_load_memory(buf, 8u + hl, NULL, &key, &err) == PK_ERR_OVERFLOW, "reject shape numel overflow");
    free(buf);

    /* 7. Negative dim in shape */
    const char* neg_hdr = "{\"R\":{\"dtype\":\"F32\",\"shape\":[-2,2],\"data_offsets\":[0,16]}}";
    hl = strlen(neg_hdr);
    buf = (uint8_t*)calloc(8u + hl + 16u, 1u);
    pk_write_u32_le(buf, (uint32_t)hl);
    memcpy(buf + 8u, neg_hdr, hl);
    CHECK(pk_load_memory(buf, 8u + hl + 16u, NULL, &key, &err) == PK_ERR_BAD_JSON, "reject negative shape dim");
    free(buf);

    /* 8. NaN weight inside R rejected fail-closed */
    uint16_t nan_f16[4] = { 0x3c00u, 0x7e00u, 0x3c00u, 0x3c00u };
    test_tensor_t ts_nan[] = { { "R", "F16", 2, {2, 2}, nan_f16, sizeof(nan_f16) } };
    size_t sz = 0;
    uint8_t* raw = build_safetensors("", ts_nan, 1u, &sz);
    CHECK(pk_load_memory(raw, sz, NULL, &key, &err) == PK_ERR_NON_FINITE, "reject NaN weight fail-closed");
    free(raw);

    /* 9. Sidecar SHA-256 and d_in mismatch rejection */
    float ok_r[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
    test_tensor_t ts_ok[] = { { "R", "F32", 2, {2, 2}, ok_r, sizeof(ok_r) } };
    raw = build_safetensors("", ts_ok, 1u, &sz);
    pk_load_options_t opts;
    memset(&opts, 0, sizeof(opts));
    opts.sidecar_json = "{\"sha256\":\"0000000000000000000000000000000000000000000000000000000000000000\"}";
    CHECK(pk_load_memory(raw, sz, &opts, &key, &err) == PK_ERR_SHA256_MISMATCH, "reject sidecar SHA mismatch");
    opts.sidecar_json = "{\"d_in\":999}";
    CHECK(pk_load_memory(raw, sz, &opts, &key, &err) == PK_ERR_DIM_MISMATCH, "reject sidecar d_in mismatch");
    free(raw);
}

static void test_vpke_v1_codec(void) {
    float emb[8 * 64];
    for (int i = 0; i < 8 * 64; ++i) emb[i] = -1.0f + 2.0f * (float)i / (float)(8 * 64 - 1);

    pk_vpke_params_t p;
    memset(&p, 0, sizeof(p));
    p.target_id = "z_image_turbo";
    p.target_encoder_id = "Qwen/Qwen3-4B";
    p.donor_tap_spec = "concat_all4";
    p.key_version_sha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    p.source_layer = -2;
    p.seq_len = 8u;
    p.valid_len = 6u;
    p.dim = 64u;

    uint8_t pkt[8192];
    size_t pkt_len = 0;
    pk_vpke_header_t hdr_pack, hdr_unp;
    pk_error_t err;
    pk_status_t st = pk_vpke_pack_f32(emb, &p, pkt, sizeof(pkt), &pkt_len, &hdr_pack, &err);
    CHECK(st == PK_OK && pkt_len > 10u, "VPKE v1 pack ok");

    float dec[8 * 64];
    st = pk_vpke_unpack_f32(pkt, pkt_len, 0u, 64u, &hdr_unp, dec, 8u * 64u, &err);
    CHECK(st == PK_OK && hdr_unp.seq_len == 8u && hdr_unp.valid_len == 6u && hdr_unp.dim == 64u &&
          strcmp(hdr_pack.packet_sha256, hdr_unp.packet_sha256) == 0, "VPKE v1 unpack round-trip exact");

    /* Tamper 1 bit in payload -> fail-closed SHA-256 mismatch */
    pkt[pkt_len - 1u] ^= 0x01u;
    st = pk_vpke_unpack_f32(pkt, pkt_len, 0u, 64u, &hdr_unp, dec, 8u * 64u, &err);
    CHECK(st == PK_ERR_VPKE_SHA256, "VPKE v1 tamper rejected fail-closed");

    /* Size cap enforcement */
    p.max_packet_bytes = 256u;
    st = pk_vpke_pack_f32(emb, &p, pkt, sizeof(pkt), &pkt_len, NULL, &err);
    CHECK(st == PK_ERR_VPKE_SIZE_LIMIT, "VPKE v1 max_packet_bytes cap enforced");

    /* NaN rejection on pack */
    p.max_packet_bytes = 0u;
    emb[5] = NAN;
    st = pk_vpke_pack_f32(emb, &p, pkt, sizeof(pkt), &pkt_len, NULL, &err);
    CHECK(st == PK_ERR_NON_FINITE, "VPKE v1 NaN rejected on pack");
}

static uint8_t* build_raw_st(const char* hdr_bytes, size_t hdr_len, const uint8_t* payload, size_t payload_len, size_t* out_sz) {
    size_t tot = 8u + hdr_len + payload_len;
    uint8_t* buf = (uint8_t*)calloc(tot, 1u);
    pk_write_u32_le(buf, (uint32_t)hdr_len);
    pk_write_u32_le(buf + 4u, (uint32_t)((uint64_t)hdr_len >> 32));
    if (hdr_len > 0) memcpy(buf + 8u, hdr_bytes, hdr_len);
    if (payload_len > 0 && payload) memcpy(buf + 8u + hdr_len, payload, payload_len);
    *out_sz = tot;
    return buf;
}

static uint8_t* build_raw_vpke(const char* hdr_json, const uint8_t* payload, size_t payload_len, size_t* out_sz) {
    size_t hl = strlen(hdr_json);
    size_t tot = 10u + hl + payload_len;
    uint8_t* buf = (uint8_t*)calloc(tot, 1u);
    buf[0] = 'V'; buf[1] = 'P'; buf[2] = 'K'; buf[3] = 'E';
    pk_write_u16_le(buf + 4u, 1u);
    pk_write_u32_le(buf + 6u, (uint32_t)hl);
    memcpy(buf + 10u, hdr_json, hl);
    if (payload_len > 0 && payload) memcpy(buf + 10u + hl, payload, payload_len);
    *out_sz = tot;
    return buf;
}

static void test_p1_security_regressions(void) {
    pk_key_t* key = NULL;
    pk_error_t err;
    size_t sz = 0;

    /* ---- P1.1: Checked overflow/wrapping regressions ---- */
    uint32_t aligned = 0;
    CHECK(!pk_align_up_u32_checked(UINT32_MAX - 10u, 80u, &aligned), "align_up_u32 rejects wrap near UINT32_MAX");
    CHECK(pk_align_up_u32_checked(UINT32_MAX, 1u, &aligned) && aligned == UINT32_MAX, "align_up_u32 mult=1 exact");
    size_t elems = 0, bytes = 0;
    /* Element count fits in size_t, but byte multiplication by sizeof(double) overflows size_t */
    CHECK(!pk_dims_bytes_checked(UINT32_MAX, UINT32_MAX, sizeof(double), &elems, &bytes) ||
          sizeof(size_t) > 4u, "dims_bytes_checked rejects 32-bit overflow");
    CHECK(!pk_mul_size_checked((SIZE_MAX / sizeof(double)) + 1u, sizeof(double), &bytes),
          "mul_size_checked rejects element->byte overflow");

    /* Padding round-up wrap must NOT pass out_row_cap check and copy eff_len rows */
    float pad_in[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    float pad_out[16] = { 0 };
    uint32_t pad_out_len = 12345u;
    pk_status_t st = pk_apply_padding_f32(
        pad_in, UINT32_MAX - 10u, 2u, PK_PAD_MULTIPLE, 80u, 80u, 0u, 0.0f, pad_out, 100u, NULL, &pad_out_len, &err);
    CHECK(st == PK_ERR_OVERFLOW && pad_out_len == 12345u, "padding round-up wrap rejected before cap check");

    /* Bookend & sink totals wrapping UINT32_MAX */
    float ok_r[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
    float pre_e[4] = { 0.1f, 0.2f, 0.3f, 0.4f };
    float sink_e[2] = { 0.5f, 0.6f };
    test_tensor_t ts_bk[] = {
        { "R", "F32", 2, {2, 2}, ok_r, sizeof(ok_r) },
        { "prefix_embeds", "F32", 2, {2, 2}, pre_e, sizeof(pre_e) },
        { "sink_embedding", "F32", 1, {2}, sink_e, sizeof(sink_e) },
    };
    uint8_t* raw_bk = build_safetensors("\"sink_mode\":\"prepend\"", ts_bk, 3u, &sz);
    CHECK(pk_load_memory(raw_bk, sz, NULL, &key, &err) == PK_OK, "load bookend+sink key for overflow test");
    CHECK(pk_output_seq_len(key, UINT32_MAX, PK_FLAG_INCLUDE_BOOKENDS) == 0u,
          "pk_output_seq_len rejects UINT32_MAX + prefix wrap");
    CHECK(pk_output_seq_len(key, UINT32_MAX, PK_FLAG_APPLY_SINK) == 0u,
          "pk_output_seq_len rejects UINT32_MAX + prepend sink wrap");
    float dummy_x[2] = { 1.0f, 2.0f }, dummy_y[4] = { 0 };
    uint8_t dummy_f16[8] = { 0 };
    CHECK(pk_project_f32(key, dummy_x, UINT32_MAX, PK_FLAG_INCLUDE_BOOKENDS, dummy_y, NULL, &err) == PK_ERR_OVERFLOW,
          "pk_project_f32 rejects bookend total wrap before allocation");
    CHECK(pk_project_to_fp16_le(key, dummy_x, UINT32_MAX, PK_FLAG_APPLY_SINK, dummy_f16, NULL, &err) == PK_ERR_OVERFLOW,
          "pk_project_to_fp16_le rejects sink total wrap before allocation");
    pk_free(key);
    free(raw_bk);

    /* ---- P1.3: Safetensors global disjoint payload coverage (including empty tensors) ---- */
    uint8_t zeros32[32] = { 0 };
    /* Gap between tensors [0,16] and [20,28] */
    const char* h_gap = "{\"R\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]},\"donor_mean\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[20,28]}}";
    uint8_t* b = build_raw_st(h_gap, strlen(h_gap), zeros32, 28u, &sz);
    CHECK(pk_load_memory(b, sz, NULL, &key, &err) == PK_ERR_BOUNDS, "safetensors rejects inter-tensor gap");
    free(b);

    /* Overlapping tensors [0,16] and [8,16] */
    const char* h_ovl = "{\"R\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]},\"donor_mean\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[8,16]}}";
    b = build_raw_st(h_ovl, strlen(h_ovl), zeros32, 16u, &sz);
    CHECK(pk_load_memory(b, sz, NULL, &key, &err) == PK_ERR_BOUNDS, "safetensors rejects overlapping spans");
    free(b);

    /* Uncovered trailing bytes: [0,16] with 20B payload */
    const char* h_trl = "{\"R\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]}}";
    b = build_raw_st(h_trl, strlen(h_trl), zeros32, 20u, &sz);
    CHECK(pk_load_memory(b, sz, NULL, &key, &err) == PK_ERR_BOUNDS, "safetensors rejects uncovered trailing payload bytes");
    free(b);

    /* Leading uncovered gap: [4,20] with 20B payload */
    const char* h_lead = "{\"R\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[4,20]}}";
    b = build_raw_st(h_lead, strlen(h_lead), zeros32, 20u, &sz);
    CHECK(pk_load_memory(b, sz, NULL, &key, &err) == PK_ERR_BOUNDS, "safetensors rejects leading uncovered gap");
    free(b);

    /* Empty tensor strictly inside non-empty tensor [0,16] at [8,8] */
    const char* h_emp_in = "{\"R\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]},\"empty\":{\"dtype\":\"F32\",\"shape\":[0],\"data_offsets\":[8,8]}}";
    b = build_raw_st(h_emp_in, strlen(h_emp_in), zeros32, 16u, &sz);
    CHECK(pk_load_memory(b, sz, NULL, &key, &err) == PK_ERR_BOUNDS, "safetensors rejects empty tensor inside another tensor");
    free(b);

    /* Valid empty tensors at exact boundaries [0,0], [0,16], [16,16] */
    const char* h_emp_ok = "{\"e0\":{\"dtype\":\"F32\",\"shape\":[0],\"data_offsets\":[0,0]},\"R\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]},\"e1\":{\"dtype\":\"F32\",\"shape\":[0],\"data_offsets\":[16,16]}}";
    b = build_raw_st(h_emp_ok, strlen(h_emp_ok), zeros32, 16u, &sz);
    CHECK(pk_load_memory(b, sz, NULL, &key, &err) == PK_OK, "safetensors accepts boundary empty tensors with exact coverage");
    pk_free(key);
    free(b);

    /* Empty header {} with non-zero payload */
    b = build_raw_st("{}", 2u, zeros32, 4u, &sz);
    CHECK(pk_load_memory(b, sz, NULL, &key, &err) == PK_ERR_BOUNDS, "safetensors rejects {} header with trailing bytes");
    free(b);

    /* ---- P1.3: JSON NUL, invalid UTF-8, duplicate metadata/sidecar keys, empty & explicit-length sidecar ---- */
    const char* h_nul = "{\"R\\u0000evil\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]}}";
    b = build_raw_st(h_nul, strlen(h_nul), zeros32, 16u, &sz);
    CHECK(pk_load_memory(b, sz, NULL, &key, &err) == PK_ERR_BAD_JSON, "JSON rejects \\u0000 NUL in identifier");
    free(b);

    /* Invalid raw UTF-8 byte 0xFF inside metadata string */
    uint8_t h_badutf8[128];
    const char* pre_u8 = "{\"__metadata__\":{\"target_id\":\"a";
    const char* suf_u8 = "b\"},\"R\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]}}";
    size_t u8_len = strlen(pre_u8) + 1u + strlen(suf_u8);
    memcpy(h_badutf8, pre_u8, strlen(pre_u8));
    h_badutf8[strlen(pre_u8)] = 0xffu;
    memcpy(h_badutf8 + strlen(pre_u8) + 1u, suf_u8, strlen(suf_u8));
    b = build_raw_st((const char*)h_badutf8, u8_len, zeros32, 16u, &sz);
    CHECK(pk_load_memory(b, sz, NULL, &key, &err) == PK_ERR_BAD_JSON, "JSON rejects raw invalid UTF-8 byte 0xFF");
    free(b);

    /* Overlong 2-byte UTF-8 sequence 0xC0 0xAF inside metadata string */
    size_t ov_len = strlen(pre_u8) + 2u + strlen(suf_u8);
    memcpy(h_badutf8, pre_u8, strlen(pre_u8));
    h_badutf8[strlen(pre_u8)] = 0xc0u;
    h_badutf8[strlen(pre_u8) + 1u] = 0xafu;
    memcpy(h_badutf8 + strlen(pre_u8) + 2u, suf_u8, strlen(suf_u8));
    b = build_raw_st((const char*)h_badutf8, ov_len, zeros32, 16u, &sz);
    CHECK(pk_load_memory(b, sz, NULL, &key, &err) == PK_ERR_BAD_JSON, "JSON rejects overlong UTF-8 0xC0 0xAF");
    free(b);

    /* Duplicate metadata key rejected (no silent overwrite) */
    const char* h_dup_meta = "{\"__metadata__\":{\"target_id\":\"a\",\"target_id\":\"b\"},\"R\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]}}";
    b = build_raw_st(h_dup_meta, strlen(h_dup_meta), zeros32, 16u, &sz);
    CHECK(pk_load_memory(b, sz, NULL, &key, &err) == PK_ERR_BAD_HEADER, "duplicate __metadata__ key rejected");
    free(b);

    /* Sidecar: empty string rejected, duplicate key rejected, explicit length honored */
    test_tensor_t ts_ok2[] = { { "R", "F32", 2, {2, 2}, ok_r, sizeof(ok_r) } };
    uint8_t* raw_ok = build_safetensors("", ts_ok2, 1u, &sz);
    pk_load_options_t opts;
    memset(&opts, 0, sizeof(opts));
    opts.sidecar_json = "";
    opts.sidecar_json_len = 0u;
    CHECK(pk_load_memory(raw_ok, sz, &opts, &key, &err) == PK_ERR_BAD_JSON, "empty sidecar_json rejected fail-closed");

    opts.sidecar_json = "{\"d_in\":2,\"d_in\":2}";
    opts.sidecar_json_len = 0u;
    CHECK(pk_load_memory(raw_ok, sz, &opts, &key, &err) == PK_ERR_BAD_JSON, "duplicate sidecar JSON key rejected");

    const char* sc_explicit = "{\"d_in\":2}TRAILING_GARBAGE";
    opts.sidecar_json = sc_explicit;
    opts.sidecar_json_len = 10u; /* exact "{\"d_in\":2}" without touching trailing garbage */
    CHECK(pk_load_memory(raw_ok, sz, &opts, &key, &err) == PK_OK, "explicit sidecar_json_len honored");
    pk_free(key);
    free(raw_ok);

    /* ---- P1.5: VPKE strict validation & canonical Unicode escaping ---- */
    uint8_t fp16_2x2[8] = { 0x00, 0x3c, 0x00, 0x40, 0x00, 0x3c, 0x00, 0x40 };
    char sha_2x2[65];
    pk_sha256_bytes(fp16_2x2, sizeof(fp16_2x2), NULL, sha_2x2);
    pk_vpke_header_t vh;
    char jbuf[1024];

    /* 1) Overlong payload_sha256 (64 valid hex + trailing garbage) must NOT silently truncate */
    snprintf(jbuf, sizeof(jbuf),
             "{\"dim\":2,\"dtype\":\"fp16\",\"layout\":\"row_major\",\"payload_nbytes\":8,"
             "\"payload_sha256\":\"%sEXTRA\",\"schema_version\":\"voltron-plato-cond-packet/v1\","
             "\"seq_len\":2,\"shape\":[2,2],\"valid_len\":2}", sha_2x2);
    uint8_t* vp = build_raw_vpke(jbuf, fp16_2x2, sizeof(fp16_2x2), &sz);
    CHECK(pk_vpke_unpack_verify(vp, sz, 0u, 2u, &vh, NULL, NULL, &err) == PK_ERR_VPKE_SHA256,
          "VPKE rejects overlong payload_sha256 without truncation");
    free(vp);

    /* 2) Missing shape rejected */
    snprintf(jbuf, sizeof(jbuf),
             "{\"dim\":2,\"dtype\":\"fp16\",\"layout\":\"row_major\",\"payload_nbytes\":8,"
             "\"payload_sha256\":\"%s\",\"schema_version\":\"voltron-plato-cond-packet/v1\","
             "\"seq_len\":2,\"valid_len\":2}", sha_2x2);
    vp = build_raw_vpke(jbuf, fp16_2x2, sizeof(fp16_2x2), &sz);
    CHECK(pk_vpke_unpack_verify(vp, sz, 0u, 2u, &vh, NULL, NULL, &err) == PK_ERR_BAD_HEADER,
          "VPKE rejects missing shape field");
    free(vp);

    /* 3) Mismatched shape [99,2] rejected */
    snprintf(jbuf, sizeof(jbuf),
             "{\"dim\":2,\"dtype\":\"fp16\",\"layout\":\"row_major\",\"payload_nbytes\":8,"
             "\"payload_sha256\":\"%s\",\"schema_version\":\"voltron-plato-cond-packet/v1\","
             "\"seq_len\":2,\"shape\":[99,2],\"valid_len\":2}", sha_2x2);
    vp = build_raw_vpke(jbuf, fp16_2x2, sizeof(fp16_2x2), &sz);
    CHECK(pk_vpke_unpack_verify(vp, sz, 0u, 2u, &vh, NULL, NULL, &err) == PK_ERR_DIM_MISMATCH,
          "VPKE rejects mismatched shape array");
    free(vp);

    /* 4) Unsupported layout "col_major" rejected */
    snprintf(jbuf, sizeof(jbuf),
             "{\"dim\":2,\"dtype\":\"fp16\",\"layout\":\"col_major\",\"payload_nbytes\":8,"
             "\"payload_sha256\":\"%s\",\"schema_version\":\"voltron-plato-cond-packet/v1\","
             "\"seq_len\":2,\"shape\":[2,2],\"valid_len\":2}", sha_2x2);
    vp = build_raw_vpke(jbuf, fp16_2x2, sizeof(fp16_2x2), &sz);
    CHECK(pk_vpke_unpack_verify(vp, sz, 0u, 2u, &vh, NULL, NULL, &err) == PK_ERR_UNSUPPORTED_LAYOUT,
          "VPKE rejects unsupported layout");
    free(vp);

    /* 5) Duplicate key in VPKE header rejected */
    snprintf(jbuf, sizeof(jbuf),
             "{\"dim\":2,\"dim\":2,\"dtype\":\"fp16\",\"layout\":\"row_major\",\"payload_nbytes\":8,"
             "\"payload_sha256\":\"%s\",\"schema_version\":\"voltron-plato-cond-packet/v1\","
             "\"seq_len\":2,\"shape\":[2,2],\"valid_len\":2}", sha_2x2);
    vp = build_raw_vpke(jbuf, fp16_2x2, sizeof(fp16_2x2), &sz);
    CHECK(pk_vpke_unpack_verify(vp, sz, 0u, 2u, &vh, NULL, NULL, &err) == PK_ERR_BAD_HEADER,
          "VPKE rejects duplicate header key");
    free(vp);

    /* 6) Unicode target_id "café" & supplementary "café_🚀" emit Python-canonical \uXXXX escapes */
    pk_vpke_params_t up;
    memset(&up, 0, sizeof(up));
    up.target_id = "caf\xc3\xa9_\xf0\x9f\x9a\x80"; /* café_🚀 */
    up.target_encoder_id = "Qwen/Qwen3-4B";
    up.donor_tap_spec = "concat_all4";
    up.key_version_sha256 = sha_2x2;
    up.source_layer = -2;
    up.seq_len = 2u;
    up.valid_len = 2u;
    up.dim = 2u;
    uint8_t upkt[2048];
    size_t ulen = 0;
    st = pk_vpke_pack_fp16(fp16_2x2, sizeof(fp16_2x2), &up, upkt, sizeof(upkt), &ulen, &vh, &err);
    CHECK(st == PK_OK, "VPKE pack Unicode café_🚀 ok");
    uint32_t uhlen = pk_read_u32_le(upkt + 6u);
    char uhdr_str[1024];
    size_t copy_n = uhlen < sizeof(uhdr_str) - 1u ? (size_t)uhlen : sizeof(uhdr_str) - 1u;
    memcpy(uhdr_str, upkt + 10u, copy_n);
    uhdr_str[copy_n] = '\0';
    CHECK(strstr(uhdr_str, "\"target_id\":\"caf\\u00e9_\\ud83d\\ude80\"") != NULL,
          "VPKE header emits Python ensure_ascii=True \\u00e9 and surrogate pair \\ud83d\\ude80");
    pk_vpke_header_t vh_out;
    st = pk_vpke_unpack_verify(upkt, ulen, 0u, 2u, &vh_out, NULL, NULL, &err);
    CHECK(st == PK_OK && strcmp(vh_out.target_id, up.target_id) == 0,
          "VPKE unpack restores UTF-8 café_🚀 cleanly");

    /* 7) DEL (U+007F) must be escaped as \u007f to match Python json.dumps(..., ensure_ascii=True) byte-for-byte */
    up.target_id = "del\x7f_ok";
    st = pk_vpke_pack_fp16(fp16_2x2, sizeof(fp16_2x2), &up, upkt, sizeof(upkt), &ulen, &vh, &err);
    CHECK(st == PK_OK, "VPKE pack DEL U+007F ok");
    uhlen = pk_read_u32_le(upkt + 6u);
    copy_n = uhlen < sizeof(uhdr_str) - 1u ? (size_t)uhlen : sizeof(uhdr_str) - 1u;
    memcpy(uhdr_str, upkt + 10u, copy_n);
    uhdr_str[copy_n] = '\0';
    CHECK(strstr(uhdr_str, "\"target_id\":\"del\\u007f_ok\"") != NULL,
          "VPKE header escapes DEL U+007F as \\u007f matching Python ensure_ascii=True");
    CHECK(memchr(uhdr_str, 0x7f, copy_n) == NULL,
          "VPKE header emits zero raw 0x7F bytes");
    st = pk_vpke_unpack_verify(upkt, ulen, 0u, 2u, &vh_out, NULL, NULL, &err);
    CHECK(st == PK_OK && strcmp(vh_out.target_id, up.target_id) == 0,
          "VPKE unpack restores DEL U+007F cleanly");

    /* 8) Invalid UTF-8 in target_id rejected on pack */
    up.target_id = "bad\xffid";
    CHECK(pk_vpke_pack_fp16(fp16_2x2, sizeof(fp16_2x2), &up, upkt, sizeof(upkt), &ulen, NULL, &err) == PK_ERR_BAD_JSON,
          "VPKE pack rejects invalid UTF-8 string");
}

static void test_padding_and_registry(void) {
    pk_target_info_t ti;
    CHECK(pk_lookup_target("flux3_image_klein", &ti) == PK_OK && ti.pad_multiple == 80u && ti.dit_conditioning_dim == 20480u,
          "target registry lookup flux3_image_klein");
    CHECK(pk_lookup_target("sdxl_base_turbo", &ti) == PK_OK && ti.padding_policy == PK_PAD_FIXED && ti.pooled_dim == 1280u,
          "target registry lookup sdxl_base_turbo");

    float in[3 * 2] = { 1, 2, 3, 4, 5, 6 };
    float out[80 * 2];
    uint8_t mask[80];
    uint32_t out_len = 0;
    pk_error_t err;
    pk_status_t st = pk_apply_padding_f32(in, 3u, 2u, PK_PAD_MULTIPLE, 80u, 80u, 560u, 0.0f, out, 80u, mask, &out_len, &err);
    CHECK(st == PK_OK && out_len == 80u && mask[0] == 1 && mask[2] == 1 && mask[3] == 0 && out[5] == 6.0f && out[6] == 0.0f,
          "padding multiple_of_80 exact");
}

int main(void) {
    test_sha256_nist();
    test_fp16_bf16_exact();
    test_layouts_and_exact_projection();
    test_d2027_enforcement();
    test_malformed_safetensors_fuzz();
    test_vpke_v1_codec();
    test_p1_security_regressions();
    test_padding_and_registry();

    printf("test_platos_key: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
