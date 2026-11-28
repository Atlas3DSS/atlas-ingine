/*
 * test_jni_bridge.c - Host ASan/UBSan regression suite for bindings/kotlin/platos_key_jni.c.
 *
 * Tests P1.4 findings directly against a minimal mock JNIEnv:
 *   1. Failed GetStringUTFChars (NULL return) handled immediately without UB/crash.
 *   2. Stale/double-closed handles fail closed with "invalid_or_closed_handle".
 *   3. Concurrent nativeClose() during in-flight nativeProjectTapsToFp16() causes zero UAF.
 *   4. jsize / INT32_MAX overflow checked before allocation or projection.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include "../bindings/kotlin/platos_key_jni.c"

#include <stdio.h>

static int g_pass = 0;
static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; fprintf(stderr, "FAIL: %s (line %d)\n", (msg), __LINE__); } \
} while (0)

typedef struct mock_jstring {
    const char* utf;
    int fail_get;
    int release_count;
} mock_jstring_t;

typedef struct mock_jfloat_array {
    float* data;
    jsize len;
} mock_jfloat_array_t;

typedef struct mock_jbyte_array {
    uint8_t* data;
    jsize len;
} mock_jbyte_array_t;

static const char* mock_get_str(JNIEnv* env, jstring s, jboolean* is_copy) {
    (void)env;
    if (is_copy) *is_copy = JNI_FALSE;
    mock_jstring_t* ms = (mock_jstring_t*)s;
    if (!ms || ms->fail_get) return NULL;
    return ms->utf;
}

static void mock_rel_str(JNIEnv* env, jstring s, const char* utf) {
    (void)env; (void)utf;
    mock_jstring_t* ms = (mock_jstring_t*)s;
    if (ms) ms->release_count++;
}

static jsize mock_arr_len(JNIEnv* env, jarray a) {
    (void)env;
    mock_jfloat_array_t* fa = (mock_jfloat_array_t*)a;
    return fa ? fa->len : 0;
}

static void mock_get_float_region(JNIEnv* env, jfloatArray a, jsize start, jsize len, jfloat* buf) {
    (void)env;
    mock_jfloat_array_t* fa = (mock_jfloat_array_t*)a;
    if (fa && fa->data && start >= 0 && len > 0) memcpy(buf, fa->data + start, (size_t)len * sizeof(float));
}

static jboolean mock_exc_check(JNIEnv* env) {
    (void)env;
    return JNI_FALSE;
}

static jbyteArray mock_new_byte_array(JNIEnv* env, jsize len) {
    (void)env;
    mock_jbyte_array_t* ba = (mock_jbyte_array_t*)calloc(1u, sizeof(mock_jbyte_array_t));
    ba->data = (uint8_t*)calloc((size_t)len, 1u);
    ba->len = len;
    return (jbyteArray)ba;
}

static void mock_set_byte_region(JNIEnv* env, jbyteArray a, jsize start, jsize len, const jbyte* buf) {
    (void)env;
    mock_jbyte_array_t* ba = (mock_jbyte_array_t*)a;
    if (ba && ba->data && start >= 0 && len > 0) memcpy(ba->data + start, buf, (size_t)len);
}

static jstring mock_new_str(JNIEnv* env, const char* bytes) {
    (void)env;
    mock_jstring_t* ms = (mock_jstring_t*)calloc(1u, sizeof(mock_jstring_t));
    ms->utf = bytes;
    return (jstring)ms;
}

static struct JNINativeInterface g_mock_vtable;
static JNIEnv g_mock_env_ptr;

typedef struct worker_ctx {
    jlong handle;
    jfloatArray arr;
} worker_ctx_t;

static void* proj_worker(void* arg) {
    worker_ctx_t* ctx = (worker_ctx_t*)arg;
    for (int i = 0; i < 8; ++i) {
        jbyteArray out = Java_com_atlas3d_inkling_mobile_runtime_VoltronPlatoKeyNative_nativeProjectTapsToFp16(
            &g_mock_env_ptr, NULL, ctx->handle, ctx->arr, 1, JNI_FALSE, 1);
        if (out) {
            mock_jbyte_array_t* ba = (mock_jbyte_array_t*)out;
            free(ba->data);
            free(ba);
        }
    }
    return NULL;
}

int main(int argc, char** argv) {
    memset(&g_mock_vtable, 0, sizeof(g_mock_vtable));
    g_mock_vtable.GetStringUTFChars = mock_get_str;
    g_mock_vtable.ReleaseStringUTFChars = mock_rel_str;
    g_mock_vtable.GetArrayLength = mock_arr_len;
    g_mock_vtable.GetFloatArrayRegion = mock_get_float_region;
    g_mock_vtable.ExceptionCheck = mock_exc_check;
    g_mock_vtable.NewByteArray = mock_new_byte_array;
    g_mock_vtable.SetByteArrayRegion = mock_set_byte_region;
    g_mock_vtable.NewStringUTF = mock_new_str;
    g_mock_env_ptr = &g_mock_vtable;

    /* 1. Failed GetStringUTFChars on path */
    mock_jstring_t bad_path = { "/tmp/unused", 1, 0 };
    jlong h0 = Java_com_atlas3d_inkling_mobile_runtime_VoltronPlatoKeyNative_nativeOpen(
        &g_mock_env_ptr, NULL, (jstring)&bad_path, NULL);
    CHECK(h0 == 0 && bad_path.release_count == 0 && strstr(g_jni_last_err, "GetStringUTFChars") != NULL,
          "JNI handles failed GetStringUTFChars(path) immediately");

    /* 2. Failed GetStringUTFChars on expectedSha256 releases path cleanly */
    mock_jstring_t ok_path = { "/tmp/nonexistent", 0, 0 };
    mock_jstring_t bad_sha = { "abc", 1, 0 };
    h0 = Java_com_atlas3d_inkling_mobile_runtime_VoltronPlatoKeyNative_nativeOpen(
        &g_mock_env_ptr, NULL, (jstring)&ok_path, (jstring)&bad_sha);
    CHECK(h0 == 0 && ok_path.release_count == 1 && bad_sha.release_count == 0,
          "JNI handles failed GetStringUTFChars(sha) and releases path");

    /* 3. Create a minimal valid 2304->4 safetensors file in /tmp if no key arg supplied */
    const char* key_path = (argc > 1) ? argv[1] : "/tmp/test_jni_platos_key.safetensors";
    int created_tmp = 0;
    if (argc <= 1) {
        const uint32_t d_in = PK_INKLING_HIDDEN_SIZE;
        const uint32_t d_out = 4u;
        float* R = (float*)calloc((size_t)d_in * d_out, sizeof(float));
        R[0] = 1.5f;
        const char* hdr = "{\"__metadata__\":{\"tap_spec\":\"visit_23\",\"forbidden_coord_d2027_zero_masked\":\"true\"},"
                          "\"R\":{\"dtype\":\"F32\",\"shape\":[2304,4],\"data_offsets\":[0,36864]}}";
        size_t hl = strlen(hdr);
        FILE* f = fopen(key_path, "wb");
        uint8_t lb[8] = {0};
        pk_write_u32_le(lb, (uint32_t)hl);
        fwrite(lb, 1u, 8u, f);
        fwrite(hdr, 1u, hl, f);
        fwrite(R, sizeof(float), (size_t)d_in * d_out, f);
        fclose(f);
        free(R);
        created_tmp = 1;
    }

    mock_jstring_t jpath = { key_path, 0, 0 };
    jlong h = Java_com_atlas3d_inkling_mobile_runtime_VoltronPlatoKeyNative_nativeOpen(
        &g_mock_env_ptr, NULL, (jstring)&jpath, NULL);
    CHECK(h > 0 && jpath.release_count == 1, "JNI nativeOpen succeeds");

    /* 4. Valid taps projection + jsize overflow check */
    float* taps = (float*)calloc((size_t)PK_INKLING_NUM_TAPS * PK_INKLING_HIDDEN_SIZE, sizeof(float));
    taps[1u * PK_INKLING_HIDDEN_SIZE + 0u] = 2.0f;
    mock_jfloat_array_t jfa = { taps, (jsize)(PK_INKLING_NUM_TAPS * PK_INKLING_HIDDEN_SIZE) };
    jbyteArray out = Java_com_atlas3d_inkling_mobile_runtime_VoltronPlatoKeyNative_nativeProjectTapsToFp16(
        &g_mock_env_ptr, NULL, h, (jfloatArray)&jfa, 1, JNI_FALSE, 1);
    CHECK(out != NULL, "JNI valid projection succeeds");
    if (out) {
        mock_jbyte_array_t* ba = (mock_jbyte_array_t*)out;
        CHECK(ba->len == 8, "JNI output byte length exact (4 * 2B)");
        free(ba->data);
        free(ba);
    }

    /* jsize overflow: seqLen = 500000 -> expected_taps = 500000 * 9216 > INT32_MAX */
    jbyteArray ov = Java_com_atlas3d_inkling_mobile_runtime_VoltronPlatoKeyNative_nativeProjectTapsToFp16(
        &g_mock_env_ptr, NULL, h, (jfloatArray)&jfa, 500000, JNI_FALSE, 1);
    CHECK(ov == NULL && strstr(g_jni_last_err, "overflow") != NULL,
          "JNI rejects seqLen overflowing signed jsize before allocation");

    /* 5. Concurrent nativeClose during in-flight nativeProjectTapsToFp16 */
    pthread_t th;
    worker_ctx_t wctx = { h, (jfloatArray)&jfa };
    pthread_create(&th, NULL, proj_worker, &wctx);
    Java_com_atlas3d_inkling_mobile_runtime_VoltronPlatoKeyNative_nativeClose(&g_mock_env_ptr, NULL, h);
    pthread_join(th, NULL);
    /* Double-close & stale handle use fail closed cleanly */
    Java_com_atlas3d_inkling_mobile_runtime_VoltronPlatoKeyNative_nativeClose(&g_mock_env_ptr, NULL, h);
    jbyteArray stale = Java_com_atlas3d_inkling_mobile_runtime_VoltronPlatoKeyNative_nativeProjectTapsToFp16(
        &g_mock_env_ptr, NULL, h, (jfloatArray)&jfa, 1, JNI_FALSE, 1);
    CHECK(stale == NULL && strcmp(g_jni_last_err, "invalid_or_closed_handle") == 0,
          "JNI rejects stale handle after close fail-closed");

    free(taps);
    if (created_tmp) remove(key_path);
    printf("test_jni_bridge: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
