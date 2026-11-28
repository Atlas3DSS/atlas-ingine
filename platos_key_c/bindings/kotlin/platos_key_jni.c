/*
 * platos_key_jni.c - Pure-C11 Android JNI bridge over platos_key.h (zero C++ STL).
 *
 * Thread-safety & lifecycle invariants:
 *   - Opaque 64-bit handles ((generation << 16) | slot) live in a mutex-guarded
 *     table with per-slot in-flight reference counting so concurrent nativeClose()
 *     never frees a pk_key_t while nativeProjectTapsToFp16() is using it, and
 *     stale/double-closed handles fail closed cleanly.
 *   - All JNI string allocations and array sizes are checked against NULL and
 *     signed jsize (INT32_MAX) limits before allocation or projection.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include <jni.h>
#include <limits.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define PLATOS_KEY_IMPLEMENTATION
#include "platos_key.h"

static _Thread_local char g_jni_last_err[256];

static void jni_set_err(const char* msg) {
    if (!msg) {
        g_jni_last_err[0] = '\0';
        return;
    }
    size_t n = strlen(msg);
    if (n >= sizeof(g_jni_last_err)) n = sizeof(g_jni_last_err) - 1u;
    memcpy(g_jni_last_err, msg, n);
    g_jni_last_err[n] = '\0';
}

typedef struct pk_jni_slot {
    pk_key_t* key;
    uint64_t generation;
    uint32_t in_flight;
    int in_use;
    int closing;
} pk_jni_slot_t;

#define PK_JNI_MAX_SLOTS 256u
static pthread_mutex_t g_jni_table_mu = PTHREAD_MUTEX_INITIALIZER;
static pk_jni_slot_t g_jni_slots[PK_JNI_MAX_SLOTS];
static uint64_t g_jni_next_gen = 1u;

static jlong jni_table_insert(pk_key_t* key) {
    pthread_mutex_lock(&g_jni_table_mu);
    for (uint32_t i = 0; i < PK_JNI_MAX_SLOTS; ++i) {
        if (!g_jni_slots[i].in_use) {
            uint64_t gen = g_jni_next_gen++;
            if (gen == 0 || gen > 0x00007FFFFFFFFFFFULL) {
                g_jni_next_gen = 1u;
                gen = g_jni_next_gen++;
            }
            g_jni_slots[i].key = key;
            g_jni_slots[i].generation = gen;
            g_jni_slots[i].in_flight = 0u;
            g_jni_slots[i].in_use = 1;
            g_jni_slots[i].closing = 0;
            pthread_mutex_unlock(&g_jni_table_mu);
            return (jlong)((gen << 16) | (uint64_t)i);
        }
    }
    pthread_mutex_unlock(&g_jni_table_mu);
    return 0;
}

static pk_key_t* jni_table_acquire(jlong handle, uint32_t* out_slot, uint64_t* out_gen) {
    if (handle <= 0) return NULL;
    uint64_t h = (uint64_t)handle;
    uint32_t idx = (uint32_t)(h & 0xFFFFu);
    uint64_t gen = h >> 16;
    if (idx >= PK_JNI_MAX_SLOTS || gen == 0) return NULL;

    pthread_mutex_lock(&g_jni_table_mu);
    pk_jni_slot_t* s = &g_jni_slots[idx];
    if (!s->in_use || s->closing || s->generation != gen || !s->key || s->in_flight == UINT32_MAX) {
        pthread_mutex_unlock(&g_jni_table_mu);
        return NULL;
    }
    s->in_flight++;
    pk_key_t* key = s->key;
    pthread_mutex_unlock(&g_jni_table_mu);
    *out_slot = idx;
    *out_gen = gen;
    return key;
}

static void jni_table_release(uint32_t slot, uint64_t gen) {
    pk_key_t* to_free = NULL;
    pthread_mutex_lock(&g_jni_table_mu);
    pk_jni_slot_t* s = &g_jni_slots[slot];
    if (s->in_use && s->generation == gen && s->in_flight > 0u) {
        s->in_flight--;
        if (s->closing && s->in_flight == 0u) {
            to_free = s->key;
            s->key = NULL;
            s->in_use = 0;
            s->closing = 0;
            s->generation = 0;
        }
    }
    pthread_mutex_unlock(&g_jni_table_mu);
    if (to_free) pk_free(to_free);
}

static void jni_table_close(jlong handle) {
    if (handle <= 0) return;
    uint64_t h = (uint64_t)handle;
    uint32_t idx = (uint32_t)(h & 0xFFFFu);
    uint64_t gen = h >> 16;
    if (idx >= PK_JNI_MAX_SLOTS || gen == 0) return;

    pk_key_t* to_free = NULL;
    pthread_mutex_lock(&g_jni_table_mu);
    pk_jni_slot_t* s = &g_jni_slots[idx];
    if (s->in_use && s->generation == gen && !s->closing) {
        s->closing = 1;
        if (s->in_flight == 0u) {
            to_free = s->key;
            s->key = NULL;
            s->in_use = 0;
            s->closing = 0;
            s->generation = 0;
        }
    }
    pthread_mutex_unlock(&g_jni_table_mu);
    if (to_free) pk_free(to_free);
}

JNIEXPORT jlong JNICALL
Java_com_atlas3d_inkling_mobile_runtime_VoltronPlatoKeyNative_nativeOpen(
    JNIEnv* env, jobject thiz, jstring jPath, jstring jExpectedSha256) {
    (void)thiz;
    jni_set_err("");
    if (!jPath) { jni_set_err("null path"); return 0; }

    const char* path = (*env)->GetStringUTFChars(env, jPath, NULL);
    if (!path) {
        jni_set_err("GetStringUTFChars failed for path");
        return 0;
    }

    const char* sha = NULL;
    if (jExpectedSha256) {
        sha = (*env)->GetStringUTFChars(env, jExpectedSha256, NULL);
        if (!sha) {
            (*env)->ReleaseStringUTFChars(env, jPath, path);
            jni_set_err("GetStringUTFChars failed for expectedSha256");
            return 0;
        }
    }

    pk_load_options_t opts;
    memset(&opts, 0, sizeof(opts));
    if (sha && sha[0] != '\0') opts.expected_sha256 = sha;

    pk_key_t* key = NULL;
    pk_error_t err;
    pk_status_t st = pk_load_file(path, &opts, &key, &err);
    (*env)->ReleaseStringUTFChars(env, jPath, path);
    if (sha) (*env)->ReleaseStringUTFChars(env, jExpectedSha256, sha);
    if (st != PK_OK) {
        jni_set_err(err.message);
        return 0;
    }
    jlong handle = jni_table_insert(key);
    if (handle == 0) {
        pk_free(key);
        jni_set_err("jni_handle_table_full");
        return 0;
    }
    return handle;
}

JNIEXPORT jbyteArray JNICALL
Java_com_atlas3d_inkling_mobile_runtime_VoltronPlatoKeyNative_nativeProjectTapsToFp16(
    JNIEnv* env, jobject thiz, jlong handle, jfloatArray jTaps, jint seqLen,
    jboolean includeBookends, jint numThreads) {
    (void)thiz; (void)numThreads;
    jni_set_err("");
    if (!jTaps || seqLen < 1) {
        jni_set_err("invalid_arguments");
        return NULL;
    }

    uint32_t slot = 0;
    uint64_t gen = 0;
    pk_key_t* key = jni_table_acquire(handle, &slot, &gen);
    if (!key) {
        jni_set_err("invalid_or_closed_handle");
        return NULL;
    }

    jbyteArray out = NULL;
    float* taps = NULL;
    uint8_t* fp16 = NULL;

    uint64_t expected_taps = (uint64_t)(uint32_t)seqLen * (uint64_t)PK_INKLING_NUM_TAPS * (uint64_t)PK_INKLING_HIDDEN_SIZE;
    jsize len = (*env)->GetArrayLength(env, jTaps);
    if (len <= 0 || expected_taps > (uint64_t)INT32_MAX || (uint64_t)len != expected_taps ||
        expected_taps > (uint64_t)(SIZE_MAX / sizeof(float))) {
        jni_set_err("donor_taps_length_mismatch_or_overflow");
        goto cleanup;
    }

    pk_info_t info;
    if (pk_get_info(key, &info) != PK_OK) {
        jni_set_err("pk_get_info_failed");
        goto cleanup;
    }

    uint32_t flags = (includeBookends == JNI_TRUE) ? PK_FLAG_INCLUDE_BOOKENDS : PK_FLAG_NONE;
    uint32_t out_rows = pk_output_seq_len(key, (uint32_t)seqLen, flags);
    if (out_rows == 0) {
        jni_set_err("output_seq_len_overflow");
        goto cleanup;
    }

    uint64_t out_bytes64 = (uint64_t)out_rows * (uint64_t)info.d_out * 2ULL;
    if (out_bytes64 == 0 || out_bytes64 > (uint64_t)INT32_MAX || out_bytes64 > (uint64_t)SIZE_MAX) {
        jni_set_err("output_byte_size_exceeds_jsize");
        goto cleanup;
    }

    taps = (float*)malloc((size_t)expected_taps * sizeof(float));
    if (!taps) { jni_set_err("oom"); goto cleanup; }
    (*env)->GetFloatArrayRegion(env, jTaps, 0, len, taps);
    if ((*env)->ExceptionCheck(env)) {
        jni_set_err("GetFloatArrayRegion_exception");
        goto cleanup;
    }

    fp16 = (uint8_t*)malloc((size_t)out_bytes64);
    if (!fp16) { jni_set_err("oom"); goto cleanup; }

    pk_error_t err;
    uint32_t actual = 0;
    pk_status_t st = pk_project_taps_to_fp16_le(key, taps, (uint32_t)seqLen, flags, fp16, &actual, &err);
    if (st != PK_OK) {
        jni_set_err(err.message);
        goto cleanup;
    }
    if (actual != out_rows) {
        jni_set_err("output_row_count_mismatch");
        goto cleanup;
    }

    jsize n = (jsize)out_bytes64;
    out = (*env)->NewByteArray(env, n);
    if (!out) {
        jni_set_err("NewByteArray_failed");
        goto cleanup;
    }
    (*env)->SetByteArrayRegion(env, out, 0, n, (const jbyte*)fp16);
    if ((*env)->ExceptionCheck(env)) {
        out = NULL;
        jni_set_err("SetByteArrayRegion_exception");
    }

cleanup:
    free(taps);
    free(fp16);
    jni_table_release(slot, gen);
    return out;
}

JNIEXPORT jstring JNICALL
Java_com_atlas3d_inkling_mobile_runtime_VoltronPlatoKeyNative_nativeGetLastError(
    JNIEnv* env, jobject thiz) {
    (void)thiz;
    return (*env)->NewStringUTF(env, g_jni_last_err);
}

JNIEXPORT void JNICALL
Java_com_atlas3d_inkling_mobile_runtime_VoltronPlatoKeyNative_nativeClose(
    JNIEnv* env, jobject thiz, jlong handle) {
    (void)env; (void)thiz;
    jni_table_close(handle);
}
