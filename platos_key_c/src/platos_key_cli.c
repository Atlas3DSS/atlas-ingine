/*
 * platos_key_cli.c - Zero-dependency standalone native CLI for Plato's Key artifacts.
 *
 * Subcommands:
 *   inspect <key.safetensors> [--json]
 *   verify  <key.safetensors> [--sha256 <64-hex>] [--sidecar <meta.json>] [--expected-in-dim <N>]
 *   project <key.safetensors> --in <file> --out <file> [--seq-len N] [--taps]
 *           [--in-dtype f32|bf16] [--out-dtype f32|f16] [--bookends] [--bookend-drop-auto]
 *           [--sink] [--l2-norm] [--mask-d2027] [--fp32-accum] [--sha256 <hex>]
 *   pack-vpke --in <file> --out <packet.vpke> --seq-len <L> --dim <D>
 *             --key-sha256 <hex> --tap-spec <spec> [--in-dtype f32|f16] [--valid-len <V>]
 *             [--target-id <id>] [--target-encoder-id <enc>] [--source-layer <-2>]
 *   unpack-vpke <packet.vpke> [--out <file>] [--out-dtype f16|f32] [--expected-dim <D>] [--json]
 *   bench <key.safetensors> [--seq-len 64] [--iters 5] [--fp32-accum]
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#  define _POSIX_C_SOURCE 200809L
#endif

#define PLATOS_KEY_IMPLEMENTATION
#include "platos_key.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  if defined(_MSC_VER)
#    pragma warning(push)
#    pragma warning(disable: 5105) /* Windows SDK 10.0.19041 winbase.h macro bug under /std:c11 */
#  endif
#  include <windows.h>
#  if defined(_MSC_VER)
#    pragma warning(pop)
#  endif
#endif

static const char* layout_name(pk_layout_t l) {
    switch (l) {
        case PK_LAYOUT_RIDGE_R:       return "ridge_R";
        case PK_LAYOUT_SVD_UR_VR:     return "svd_Ur_Vr";
        case PK_LAYOUT_AFFINE_W_YUE2: return "affine_W_yue2";
        case PK_LAYOUT_AFFINE_W:      return "affine_W";
        default:                      return "unknown";
    }
}

static const char* dtype_name(pk_dtype_t d) {
    switch (d) {
        case PK_DTYPE_F16:  return "F16";
        case PK_DTYPE_BF16: return "BF16";
        case PK_DTYPE_F32:  return "F32";
        case PK_DTYPE_F64:  return "F64";
        default:            return "OTHER";
    }
}

static uint8_t* read_entire_file(const char* path, size_t* out_len) {
    FILE* f = NULL;
#if defined(_MSC_VER)
    if (fopen_s(&f, path, "rb") != 0) f = NULL;
#else
    f = fopen(path, "rb");
#endif
    if (!f) return NULL;
    size_t cap = 65536u;
    if (fseek(f, 0, SEEK_END) == 0) {
        long sz = ftell(f);
        if (sz > 0) {
            size_t sz_u = (size_t)sz;
            if (sz_u < (SIZE_MAX / 2u)) cap = sz_u;
        }
        (void)fseek(f, 0, SEEK_SET);
    }
    if (cap >= SIZE_MAX - 1u) { fclose(f); return NULL; }
    uint8_t* buf = (uint8_t*)malloc(cap + 1u);
    if (!buf) { fclose(f); return NULL; }
    size_t len = 0;
    for (;;) {
        if (len == cap) {
            size_t grow = cap < 1048576u ? cap : (cap / 2u);
            if (grow == 0 || cap > SIZE_MAX - 1u - grow) { free(buf); fclose(f); return NULL; }
            size_t ncap = cap + grow;
            uint8_t* nb = (uint8_t*)realloc(buf, ncap + 1u);
            if (!nb) { free(buf); fclose(f); return NULL; }
            buf = nb; cap = ncap;
        }
        size_t got = fread(buf + len, 1u, cap - len, f);
        len += got;
        if (got == 0) {
            if (ferror(f)) { free(buf); fclose(f); return NULL; }
            break;
        }
    }
    fclose(f);
    buf[len] = '\0';
    *out_len = len;
    return buf;
}

static int write_entire_file(const char* path, const void* data, size_t len) {
    FILE* f = NULL;
#if defined(_MSC_VER)
    if (fopen_s(&f, path, "wb") != 0) f = NULL;
#else
    f = fopen(path, "wb");
#endif
    if (!f) return 0;
    size_t w = (len > 0) ? fwrite(data, 1u, len, f) : 0u;
    int ok = (w == len) && (fflush(f) == 0);
    fclose(f);
    return ok;
}

static void print_json_escaped(const char* s) {
    putchar('"');
    if (s) {
        for (const unsigned char* p = (const unsigned char*)s; *p; ++p) {
            unsigned char c = *p;
            if (c == '"')       fputs("\\\"", stdout);
            else if (c == '\\') fputs("\\\\", stdout);
            else if (c == '\n') fputs("\\n", stdout);
            else if (c == '\r') fputs("\\r", stdout);
            else if (c == '\t') fputs("\\t", stdout);
            else if (c < 0x20u || c == 0x7fu) printf("\\u%04x", (unsigned)c);
            else putchar((int)c);
        }
    }
    putchar('"');
}

static void print_usage(void) {
    fprintf(stderr,
        "platos-key %s (C11 ABI v%u, zero dependencies)\n"
        "Usage:\n"
        "  platos-key inspect <key.safetensors> [--json]\n"
        "  platos-key verify  <key.safetensors> [--sha256 <hex>] [--sidecar <meta.json>] [--expected-in-dim N]\n"
        "  platos-key project <key.safetensors> --in <file> --out <file> [--seq-len N] [--taps]\n"
        "                     [--in-dtype f32|bf16] [--out-dtype f32|f16] [--bookends] [--bookend-drop-auto]\n"
        "                     [--sink] [--l2-norm] [--mask-d2027] [--fp32-accum] [--sha256 <hex>]\n"
        "  platos-key pack-vpke --in <file> --out <packet.vpke> --seq-len L --dim D\n"
        "                       --key-sha256 <hex> --tap-spec <spec> [--in-dtype f32|f16] [--valid-len V]\n"
        "                       [--target-id <id>] [--target-encoder-id <enc>] [--source-layer -2]\n"
        "  platos-key unpack-vpke <packet.vpke> [--out <file>] [--out-dtype f16|f32] [--expected-dim D] [--json]\n"
        "  platos-key bench <key.safetensors> [--seq-len 64] [--iters 5] [--fp32-accum]\n",
        pk_version_string(), pk_abi_version());
}

static int cmd_inspect(int argc, char** argv) {
    if (argc < 1) { print_usage(); return 2; }
    const char* path = argv[0];
    int as_json = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--json") == 0) as_json = 1;
        else { fprintf(stderr, "unknown option: %s\n", argv[i]); return 2; }
    }
    pk_key_t* key = NULL;
    pk_error_t err;
    pk_status_t st = pk_load_file(path, NULL, &key, &err);
    if (st != PK_OK) {
        fprintf(stderr, "error [%s]: %s\n", pk_status_string(st), err.message);
        return 1;
    }
    pk_info_t info;
    pk_get_info(key, &info);
    if (as_json) {
        printf("{\"format\":"); print_json_escaped(info.format);
        printf(",\"layout\":"); print_json_escaped(layout_name(info.layout));
        printf(",\"weight_dtype\":"); print_json_escaped(dtype_name(info.weight_dtype));
        printf(",\"sha256\":"); print_json_escaped(info.sha256);
        printf(",\"file_size\":%llu,\"d_in\":%u,\"d_out\":%u,\"svd_rank\":%u,\"scale\":%.17g",
               (unsigned long long)info.file_size, info.d_in, info.d_out, info.svd_rank, info.scale);
        printf(",\"target_id\":"); print_json_escaped(info.target_id);
        printf(",\"tap_spec\":"); print_json_escaped(info.tap_spec);
        printf(",\"method\":"); print_json_escaped(info.method);
        printf(",\"has_donor_mean\":%s,\"has_target_mean\":%s,\"has_per_layer_scale\":%s",
               info.has_donor_mean ? "true" : "false",
               info.has_target_mean ? "true" : "false",
               info.has_per_layer_scale ? "true" : "false");
        printf(",\"has_pooled_branch\":%s,\"pooled_d_out\":%u,\"num_extra_branches\":%u",
               info.has_pooled_branch ? "true" : "false", info.pooled_d_out, info.num_extra_branches);
        printf(",\"prefix_tokens\":%u,\"suffix_tokens\":%u,\"has_sink_embedding\":%s",
               info.prefix_tokens, info.suffix_tokens, info.has_sink_embedding ? "true" : "false");
        printf(",\"forbidden_coord_d2027_zero_masked\":%s,\"tensors\":[",
               info.forbidden_coord_d2027_zero_masked ? "true" : "false");
        for (uint32_t i = 0; i < info.num_tensors; ++i) {
            pk_tensor_info_t ti;
            pk_get_tensor_info(key, i, &ti);
            if (i > 0) putchar(',');
            printf("{\"name\":"); print_json_escaped(ti.name);
            printf(",\"dtype\":"); print_json_escaped(ti.dtype_str);
            printf(",\"shape\":[");
            for (uint32_t d = 0; d < ti.ndim; ++d) printf("%s%llu", d ? "," : "", (unsigned long long)ti.shape[d]);
            printf("]}");
        }
        printf("]}\n");
    } else {
        printf("file:       %s (%llu bytes)\n", path, (unsigned long long)info.file_size);
        printf("sha256:     %s\n", info.sha256);
        printf("format:     %s (layout=%s, weight_dtype=%s)\n", info.format, layout_name(info.layout), dtype_name(info.weight_dtype));
        printf("dims:       d_in=%u -> d_out=%u", info.d_in, info.d_out);
        if (info.svd_rank > 0) printf(" (svd_rank=%u)", info.svd_rank);
        printf(", scale=%.10g\n", info.scale);
        printf("target:     target_id=%s, tap_spec=%s, method=%s\n", info.target_id, info.tap_spec, info.method);
        printf("guards:     d_2027_zero_masked=%s\n", info.forbidden_coord_d2027_zero_masked ? "true" : "false");
        printf("components: donor_mean=%d target_mean=%d per_layer_scale=%d pooled=%d(d=%u) extra=%u prefix=%u suffix=%u sink=%d\n",
               info.has_donor_mean, info.has_target_mean, info.has_per_layer_scale,
               info.has_pooled_branch, info.pooled_d_out, info.num_extra_branches,
               info.prefix_tokens, info.suffix_tokens, info.has_sink_embedding);
        printf("tensors (%u):\n", info.num_tensors);
        for (uint32_t i = 0; i < info.num_tensors; ++i) {
            pk_tensor_info_t ti;
            pk_get_tensor_info(key, i, &ti);
            printf("  %-28s %-5s [", ti.name, ti.dtype_str);
            for (uint32_t d = 0; d < ti.ndim; ++d) printf("%s%llu", d ? ", " : "", (unsigned long long)ti.shape[d]);
            printf("] (%llu B)\n", (unsigned long long)(ti.data_end - ti.data_begin));
        }
    }
    pk_free(key);
    return 0;
}

static int cmd_verify(int argc, char** argv) {
    if (argc < 1) { print_usage(); return 2; }
    const char* path = argv[0];
    const char* sidecar_path = NULL;
    pk_load_options_t opts;
    memset(&opts, 0, sizeof(opts));
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--sha256") == 0 && i + 1 < argc) opts.expected_sha256 = argv[++i];
        else if (strcmp(argv[i], "--sidecar") == 0 && i + 1 < argc) sidecar_path = argv[++i];
        else if (strcmp(argv[i], "--expected-in-dim") == 0 && i + 1 < argc) opts.expected_in_dim = (uint32_t)strtoul(argv[++i], NULL, 10);
        else { fprintf(stderr, "unknown option: %s\n", argv[i]); return 2; }
    }
    uint8_t* sc_buf = NULL;
    size_t sc_len = 0;
    if (sidecar_path) {
        sc_buf = read_entire_file(sidecar_path, &sc_len);
        if (!sc_buf) { fprintf(stderr, "error: cannot read sidecar %s\n", sidecar_path); return 1; }
        if (sc_len == 0u) {
            fprintf(stderr, "VERIFY FAIL [%s]: empty sidecar file %s\n",
                    pk_status_string(PK_ERR_BAD_JSON), sidecar_path);
            free(sc_buf);
            return 1;
        }
        opts.sidecar_json = (const char*)sc_buf;
        opts.sidecar_json_len = sc_len;
    }
    pk_key_t* key = NULL;
    pk_error_t err;
    pk_status_t st = pk_load_file(path, &opts, &key, &err);
    free(sc_buf);
    if (st != PK_OK) {
        fprintf(stderr, "VERIFY FAIL [%s]: %s\n", pk_status_string(st), err.message);
        return 1;
    }
    pk_info_t info;
    pk_get_info(key, &info);
    printf("VERIFY PASS: %s sha256=%s layout=%s d_in=%u d_out=%u d2027_masked=%d\n",
           path, info.sha256, layout_name(info.layout), info.d_in, info.d_out, info.forbidden_coord_d2027_zero_masked);
    pk_free(key);
    return 0;
}

static int cmd_project(int argc, char** argv) {
    if (argc < 1) { print_usage(); return 2; }
    const char* key_path = argv[0];
    const char* in_path = NULL;
    const char* out_path = NULL;
    const char* in_dtype = "f32";
    const char* out_dtype = "f32";
    uint32_t seq_len = 0;
    int is_taps = 0;
    uint32_t flags = PK_FLAG_NONE;
    pk_load_options_t opts;
    memset(&opts, 0, sizeof(opts));

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--in") == 0 && i + 1 < argc) in_path = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--in-dtype") == 0 && i + 1 < argc) in_dtype = argv[++i];
        else if (strcmp(argv[i], "--out-dtype") == 0 && i + 1 < argc) out_dtype = argv[++i];
        else if (strcmp(argv[i], "--seq-len") == 0 && i + 1 < argc) seq_len = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--sha256") == 0 && i + 1 < argc) opts.expected_sha256 = argv[++i];
        else if (strcmp(argv[i], "--taps") == 0) is_taps = 1;
        else if (strcmp(argv[i], "--bookends") == 0) flags |= PK_FLAG_INCLUDE_BOOKENDS;
        else if (strcmp(argv[i], "--bookend-drop-auto") == 0) flags |= (PK_FLAG_INCLUDE_BOOKENDS | PK_FLAG_BOOKEND_DROP_AUTO);
        else if (strcmp(argv[i], "--sink") == 0) flags |= PK_FLAG_APPLY_SINK;
        else if (strcmp(argv[i], "--l2-norm") == 0) flags |= PK_FLAG_L2_NORMALIZE;
        else if (strcmp(argv[i], "--mask-d2027") == 0) flags |= PK_FLAG_ZERO_MASK_D2027;
        else if (strcmp(argv[i], "--fp32-accum") == 0) flags |= PK_FLAG_ACCUM_FP32;
        else { fprintf(stderr, "unknown option: %s\n", argv[i]); return 2; }
    }
    if (!in_path || !out_path) { fprintf(stderr, "project requires --in and --out\n"); return 2; }

    pk_key_t* key = NULL;
    pk_error_t err;
    pk_status_t st = pk_load_file(key_path, &opts, &key, &err);
    if (st != PK_OK) { fprintf(stderr, "load failed [%s]: %s\n", pk_status_string(st), err.message); return 1; }
    pk_info_t info;
    pk_get_info(key, &info);

    size_t in_bytes = 0;
    uint8_t* raw_in = read_entire_file(in_path, &in_bytes);
    if (!raw_in) { fprintf(stderr, "cannot read input %s\n", in_path); pk_free(key); return 1; }

    size_t row_elems = is_taps ? ((size_t)PK_INKLING_NUM_TAPS * (size_t)PK_INKLING_HIDDEN_SIZE) : (size_t)info.d_in;
    size_t elem_sz = (strcmp(in_dtype, "bf16") == 0) ? 2u : 4u;
    if (in_bytes == 0 || (in_bytes % (row_elems * elem_sz)) != 0u) {
        fprintf(stderr, "input byte size %zu not a multiple of row size %zu\n", in_bytes, row_elems * elem_sz);
        free(raw_in); pk_free(key); return 1;
    }
    uint32_t inferred_seq = (uint32_t)(in_bytes / (row_elems * elem_sz));
    if (seq_len == 0) seq_len = inferred_seq;
    if (seq_len != inferred_seq) {
        fprintf(stderr, "seq_len %u != inferred %u from input bytes\n", seq_len, inferred_seq);
        free(raw_in); pk_free(key); return 1;
    }

    size_t total_in = (size_t)seq_len * row_elems;
    float* in_f32 = (float*)malloc(total_in * sizeof(float));
    if (!in_f32) { free(raw_in); pk_free(key); return 1; }
    if (strcmp(in_dtype, "bf16") == 0) {
        for (size_t i = 0; i < total_in; ++i) {
            uint16_t b = (uint16_t)((uint16_t)raw_in[i * 2u] | ((uint16_t)raw_in[i * 2u + 1u] << 8));
            in_f32[i] = pk_bf16_to_f32(b);
        }
    } else {
        memcpy(in_f32, raw_in, total_in * sizeof(float));
    }
    free(raw_in);

    uint32_t out_rows = pk_output_seq_len(key, seq_len, flags);
    if (out_rows == 0u) {
        fprintf(stderr, "project failed [%s]: output sequence length overflow\n", pk_status_string(PK_ERR_OVERFLOW));
        free(in_f32); pk_free(key); return 1;
    }
    uint32_t actual_rows = 0;
    int write_ok = 0;
    if (strcmp(out_dtype, "f16") == 0) {
        size_t out_bytes = 0;
        if (!pk_dims_bytes_checked(out_rows, info.d_out, 2u, NULL, &out_bytes)) {
            fprintf(stderr, "project failed [%s]: output byte size overflow\n", pk_status_string(PK_ERR_OVERFLOW));
            free(in_f32); pk_free(key); return 1;
        }
        uint8_t* out_f16 = (uint8_t*)malloc(out_bytes);
        if (!out_f16) { free(in_f32); pk_free(key); return 1; }
        st = is_taps ? pk_project_taps_to_fp16_le(key, in_f32, seq_len, flags, out_f16, &actual_rows, &err)
                     : pk_project_to_fp16_le(key, in_f32, seq_len, flags, out_f16, &actual_rows, &err);
        if (st == PK_OK) write_ok = write_entire_file(out_path, out_f16, (size_t)actual_rows * (size_t)info.d_out * 2u);
        free(out_f16);
    } else {
        size_t out_bytes = 0;
        if (!pk_dims_bytes_checked(out_rows, info.d_out, sizeof(float), NULL, &out_bytes)) {
            fprintf(stderr, "project failed [%s]: output byte size overflow\n", pk_status_string(PK_ERR_OVERFLOW));
            free(in_f32); pk_free(key); return 1;
        }
        float* out_f32 = (float*)malloc(out_bytes);
        if (!out_f32) { free(in_f32); pk_free(key); return 1; }
        st = is_taps ? pk_project_taps_f32(key, in_f32, seq_len, flags, out_f32, &actual_rows, &err)
                     : pk_project_f32(key, in_f32, seq_len, flags, out_f32, &actual_rows, &err);
        if (st == PK_OK) write_ok = write_entire_file(out_path, out_f32, (size_t)actual_rows * (size_t)info.d_out * sizeof(float));
        free(out_f32);
    }
    free(in_f32);
    pk_free(key);
    if (st != PK_OK) { fprintf(stderr, "project failed [%s]: %s\n", pk_status_string(st), err.message); return 1; }
    if (!write_ok) { fprintf(stderr, "failed writing output %s\n", out_path); return 1; }
    printf("PROJECT OK: [%u, %u] (%s) -> %s\n", actual_rows, info.d_out, out_dtype, out_path);
    return 0;
}

static int cmd_pack_vpke(int argc, char** argv) {
    const char* in_path = NULL;
    const char* out_path = NULL;
    const char* in_dtype = "f32";
    pk_vpke_params_t params;
    memset(&params, 0, sizeof(params));
    params.source_layer = -2;
    for (int i = 0; i < argc; ++i) {
        if (strcmp(argv[i], "--in") == 0 && i + 1 < argc) in_path = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--in-dtype") == 0 && i + 1 < argc) in_dtype = argv[++i];
        else if (strcmp(argv[i], "--seq-len") == 0 && i + 1 < argc) params.seq_len = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--valid-len") == 0 && i + 1 < argc) params.valid_len = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--dim") == 0 && i + 1 < argc) params.dim = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--target-id") == 0 && i + 1 < argc) params.target_id = argv[++i];
        else if (strcmp(argv[i], "--target-encoder-id") == 0 && i + 1 < argc) params.target_encoder_id = argv[++i];
        else if (strcmp(argv[i], "--source-layer") == 0 && i + 1 < argc) params.source_layer = (int32_t)strtol(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--tap-spec") == 0 && i + 1 < argc) params.donor_tap_spec = argv[++i];
        else if (strcmp(argv[i], "--key-sha256") == 0 && i + 1 < argc) params.key_version_sha256 = argv[++i];
        else { fprintf(stderr, "unknown option: %s\n", argv[i]); return 2; }
    }
    if (!in_path || !out_path || !params.seq_len || !params.dim || !params.donor_tap_spec || !params.key_version_sha256) {
        fprintf(stderr, "pack-vpke missing required flags\n");
        return 2;
    }
    size_t in_bytes = 0;
    uint8_t* raw = read_entire_file(in_path, &in_bytes);
    if (!raw) { fprintf(stderr, "cannot read %s\n", in_path); return 1; }

    size_t out_cap = PK_VPKE_DEFAULT_MAX_BYTES;
    uint8_t* pkt = (uint8_t*)malloc(out_cap);
    if (!pkt) { free(raw); return 1; }
    size_t pkt_len = 0;
    pk_vpke_header_t hdr;
    pk_error_t err;
    pk_status_t st = PK_OK;
    if (strcmp(in_dtype, "f16") == 0) {
        st = pk_vpke_pack_fp16(raw, in_bytes, &params, pkt, out_cap, &pkt_len, &hdr, &err);
    } else {
        if (in_bytes != (size_t)params.seq_len * (size_t)params.dim * sizeof(float)) {
            fprintf(stderr, "input f32 byte count mismatch\n");
            free(pkt); free(raw); return 1;
        }
        st = pk_vpke_pack_f32((const float*)raw, &params, pkt, out_cap, &pkt_len, &hdr, &err);
    }
    free(raw);
    if (st != PK_OK) {
        fprintf(stderr, "pack-vpke failed [%s]: %s\n", pk_status_string(st), err.message);
        free(pkt); return 1;
    }
    int ok = write_entire_file(out_path, pkt, pkt_len);
    free(pkt);
    if (!ok) { fprintf(stderr, "failed writing %s\n", out_path); return 1; }
    printf("VPKE PACK OK: bytes=%zu packet_sha256=%s payload_sha256=%s\n",
           pkt_len, hdr.packet_sha256, hdr.payload_sha256);
    return 0;
}

static int cmd_unpack_vpke(int argc, char** argv) {
    if (argc < 1) { print_usage(); return 2; }
    const char* pkt_path = argv[0];
    const char* out_path = NULL;
    const char* out_dtype = "f16";
    uint32_t expected_dim = 0;
    int as_json = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--out-dtype") == 0 && i + 1 < argc) out_dtype = argv[++i];
        else if (strcmp(argv[i], "--expected-dim") == 0 && i + 1 < argc) expected_dim = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--json") == 0) as_json = 1;
        else { fprintf(stderr, "unknown option: %s\n", argv[i]); return 2; }
    }
    size_t pkt_len = 0;
    uint8_t* pkt = read_entire_file(pkt_path, &pkt_len);
    if (!pkt) { fprintf(stderr, "cannot read %s\n", pkt_path); return 1; }
    pk_vpke_header_t hdr;
    const uint8_t* payload = NULL;
    size_t payload_len = 0;
    pk_error_t err;
    pk_status_t st = pk_vpke_unpack_verify(pkt, pkt_len, 0u, expected_dim, &hdr, &payload, &payload_len, &err);
    if (st != PK_OK) {
        fprintf(stderr, "VPKE VERIFY FAIL [%s]: %s\n", pk_status_string(st), err.message);
        free(pkt); return 1;
    }
    if (out_path) {
        int ok = 0;
        if (strcmp(out_dtype, "f32") == 0) {
            size_t elems = payload_len / 2u;
            float* f32 = (float*)malloc(elems * sizeof(float));
            if (f32 && pk_fp16_le_to_f32_array(payload, elems, f32, 1) == PK_OK) {
                ok = write_entire_file(out_path, f32, elems * sizeof(float));
            }
            free(f32);
        } else {
            ok = write_entire_file(out_path, payload, payload_len);
        }
        if (!ok) { fprintf(stderr, "failed writing %s\n", out_path); free(pkt); return 1; }
    }
    if (as_json) {
        printf("{\"schema_version\":"); print_json_escaped(hdr.schema_version);
        printf(",\"target_id\":"); print_json_escaped(hdr.target_id);
        printf(",\"seq_len\":%u,\"valid_len\":%u,\"dim\":%u,\"total_nbytes\":%u,\"payload_nbytes\":%u",
               hdr.seq_len, hdr.valid_len, hdr.dim, hdr.total_nbytes, hdr.payload_nbytes);
        printf(",\"payload_sha256\":"); print_json_escaped(hdr.payload_sha256);
        printf(",\"packet_sha256\":"); print_json_escaped(hdr.packet_sha256);
        printf("}\n");
    } else {
        printf("VPKE VERIFY PASS: target=%s shape=[%u,%u] valid_len=%u total=%u B packet_sha256=%s\n",
               hdr.target_id, hdr.seq_len, hdr.dim, hdr.valid_len, hdr.total_nbytes, hdr.packet_sha256);
    }
    free(pkt);
    return 0;
}

static double now_ms(void) {
#if defined(_WIN32)
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart * 1000.0 / (double)freq.QuadPart;
#elif defined(CLOCK_MONOTONIC)
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#else
    return (double)clock() * 1000.0 / (double)CLOCKS_PER_SEC;
#endif
}

static int cmd_bench(int argc, char** argv) {
    if (argc < 1) { print_usage(); return 2; }
    const char* path = argv[0];
    uint32_t seq_len = 64u;
    int iters = 5;
    uint32_t flags = PK_FLAG_NONE;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--seq-len") == 0 && i + 1 < argc) seq_len = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = atoi(argv[++i]);
        else if (strcmp(argv[i], "--fp32-accum") == 0) flags |= PK_FLAG_ACCUM_FP32;
        else { fprintf(stderr, "unknown option: %s\n", argv[i]); return 2; }
    }
    double t0 = now_ms();
    pk_key_t* key = NULL;
    pk_error_t err;
    pk_status_t st = pk_load_file(path, NULL, &key, &err);
    double load_ms = now_ms() - t0;
    if (st != PK_OK) { fprintf(stderr, "load failed [%s]: %s\n", pk_status_string(st), err.message); return 1; }
    pk_info_t info;
    pk_get_info(key, &info);

    float* x = (float*)calloc((size_t)seq_len * (size_t)info.d_in, sizeof(float));
    float* y = (float*)calloc((size_t)seq_len * (size_t)info.d_out, sizeof(float));
    if (!x || !y) { free(x); free(y); pk_free(key); return 1; }
    for (size_t i = 0; i < (size_t)seq_len * (size_t)info.d_in; ++i) {
        uint32_t col = (uint32_t)(i % (size_t)info.d_in);
        if (info.forbidden_coord_d2027_zero_masked && pk_is_forbidden_col(col, info.d_in)) x[i] = 0.0f;
        else x[i] = (float)((int)(i % 97u) - 48) * 0.01f;
    }
    double best_ms = 1e30, sum_ms = 0.0;
    for (int it = 0; it < iters; ++it) {
        double p0 = now_ms();
        st = pk_project_f32(key, x, seq_len, flags, y, NULL, &err);
        double dt = now_ms() - p0;
        if (st != PK_OK) { fprintf(stderr, "bench project failed: %s\n", err.message); break; }
        if (dt < best_ms) best_ms = dt;
        sum_ms += dt;
    }
    printf("BENCH %s: load+sha256=%.2f ms | [%u x %u -> %u] mode=%s iters=%d best=%.2f ms avg=%.2f ms\n",
           path, load_ms, seq_len, info.d_in, info.d_out,
           (flags & PK_FLAG_ACCUM_FP32) ? "fp32" : "fp64", iters, best_ms, sum_ms / (double)iters);
    free(x); free(y); pk_free(key);
    return (st == PK_OK) ? 0 : 1;
}

int main(int argc, char** argv) {
    if (argc < 2) { print_usage(); return 2; }
    const char* cmd = argv[1];
    if (strcmp(cmd, "inspect") == 0)     return cmd_inspect(argc - 2, argv + 2);
    if (strcmp(cmd, "verify") == 0)      return cmd_verify(argc - 2, argv + 2);
    if (strcmp(cmd, "project") == 0)     return cmd_project(argc - 2, argv + 2);
    if (strcmp(cmd, "pack-vpke") == 0)   return cmd_pack_vpke(argc - 2, argv + 2);
    if (strcmp(cmd, "unpack-vpke") == 0) return cmd_unpack_vpke(argc - 2, argv + 2);
    if (strcmp(cmd, "bench") == 0)       return cmd_bench(argc - 2, argv + 2);
    if (strcmp(cmd, "--version") == 0 || strcmp(cmd, "-v") == 0) {
        printf("platos-key %s (abi=%u)\n", pk_version_string(), pk_abi_version());
        return 0;
    }
    print_usage();
    return 2;
}
