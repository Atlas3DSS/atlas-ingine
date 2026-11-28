# platos_key_c — Zero-Dependency Pure-C11 Universal Plato's Key Loader

Single-header pure-C11 core ([`include/platos_key.h`](include/platos_key.h)), C ABI shared library (`libplatos_key`), standalone CLI (`platos-key`), and stdlib-only host bindings for loading, verifying, projecting, and framing Plato's Key `.safetensors` artifacts with zero Python and zero third-party dependencies.

## Scope & Guarantees

- **Zero dependencies**: ISO C11 standard library + `math.h` only (and zero libc/WASI in freestanding `wasm32` mode via `-DPLATOS_KEY_WASM_FREESTANDING=1`).
- **Strict `.safetensors` parser**: 8-byte little-endian header length + strict RFC-8259 JSON parser (whitespace-padded headers allowed, trailing garbage rejected, nesting depth capped at 32, overflow-checked `shape` products and `data_offsets`, duplicate tensor rejection, full finiteness scan on load).
- **Single-pass zero-TOCTOU SHA-256**: built-in FIPS 180-4 SHA-256 computed over the exact bytes parsed; optional pinned `expected_sha256` and optional sidecar JSON consistency checks fail closed.
- **Universal layout support**:
  - `platos_key_v1` / `platos_key_v2`: `R [d_in, d_out]`, optional `donor_mean`, `target_mean`, `scale`, `per_layer_scale` + `layer_dims_json`, `pooled.*` / `pooled_*`, `branch.<name>.*`, `prefix_embeds`, `suffix_embeds`, `sink_embedding` (`replace_token0` / `prepend`).
  - `platos_key_svd_v1`: factored `U_r [d_in, r]` + `V_r [r, d_out]` evaluated in O((d_in + d_out) * r) FP64 without materializing dense `R`.
  - `affine_W_yue2`: `W_yue2 [d_in, d_out]` + optional `b_yue2` / `b`.
  - `affine_W`: `W [d_in, d_out]` + optional `b`.
  - Negative-space anti-cartridges (`U_bad`) are rejected fail-closed.
- **Fail-closed `d_2027` guard**: Inkling keys with `forbidden_coord_d2027_zero_masked=true` reject any non-zero or non-finite coordinate at `d_2027` (all 4 slots for `d_in=9216`) by default; `PK_FLAG_ZERO_MASK_D2027` supports in-flight zero-masking for server parity with `native/src/core/platos_key.cpp`.
- **Exact row-streaming affine projection**: streams `R` sequentially row-by-row from the loaded buffer (zero duplicate FP32/FP64 weight matrix allocation) with exact non-contracted FP64 accumulation (`0-ULP` FP32 and byte-identical FP16 parity against `platos_key_schema.py` and `VoltronPlatoKeyProjector.kt`), plus optional `PK_FLAG_ACCUM_FP32` SIMD fast path (SSE2 / AVX2+FMA / ARM64 NEON).
- **VPKE v1 wire codec**: canonical sorted-key JSON header + little-endian FP16 payload with SHA-256 and `<= 2 MiB` enforcement, byte-identical to Python `pack_voltron_cond_packet` and Kotlin `VoltronPlatoKeyPacket.pack`.

## Measured Artifacts & Parity (Linux x86_64, Windows MSVC x64, Android NDK 27, WASM32)

| Target | Artifact | Size | Deps | Verification |
|---|---|---:|---|---|
| Linux x86_64 (GCC 13.3 `-O2`) | `libplatos_key.so` (stripped) | `91 KB` (`96 KB` unstripped) | `libc`, `libm` | 84/84 C11 + ASan/UBSan + AVX2 tests; 0-ULP FP32 + byte-identical FP16 on 5 real keys |
| Linux x86_64 CLI | `platos-key` (stripped) | `103 KB` (`109 KB` unstripped) | `libc`, `libm` | `inspect`, `verify`, `project`, `pack-vpke`, `unpack-vpke`, `bench` |
| Windows x64 (MSVC `19.29.30159` `/std:c11 /O2 /W4 /WX`) | `platos_key.dll` + `platos-key.exe` | `198 KB` DLL / `243 KB` CLI | UCRT / Win32 | 44 `pk_*` exports; 84/84 `test_platos_key.exe` PASS natively on Windows |
| Android NDK 27 `arm64-v8a` | `libplatos_key_android_arm64.so` | `81 KB` stripped | `libc`, `libm` | Clean `-Wall -Wextra -Werror -Wpedantic`; JNI bridge `84 KB` (4 `Java_*` exports; 7/7 ASan/UBSan) |
| Android NDK 27 `armv7a` / `x86_64` / `riscv64` | `libplatos_key_android_*.so` | `74–89 KB` stripped | `libc`, `libm` | Clean `-Wall -Wextra -Werror -Wpedantic` |
| Freestanding `wasm32` (Clang 18 `-Oz -nostdlib`) | `libplatos_key.wasm` | `53,051 B` (`52 KB`) | **0 imports** | Live-executed in Node/V8 (`tests/test_wasm32.mjs`) incl. 32-bit overflow guards |

Real-key single-thread AVX2 benchmark (`inkling_to_z_image_turbo_platos_key.safetensors`, `46 MiB`, `[64 x 9216 -> 2560]`):
- Load + SHA-256 + full 23.6M FP16 weight finiteness scan: `173 ms`
- Exact FP64 projection (`0-ULP` FP32): `268 ms` best
- Fast FP32 AVX2+FMA projection: `169 ms` best

## Build & Cross-Compilation

```sh
# Linux x86_64 / aarch64 (shared + static + CLI + tests)
make all test size-check

# CMake (Linux, macOS .dylib, Windows MSVC/MinGW .dll, Android NDK)
cmake -S . -B build-cmake -DCMAKE_BUILD_TYPE=Release
cmake --build build-cmake -j
ctest --test-dir build-cmake --output-on-failure

# Windows MSVC (Developer Command Prompt)
cl /std:c11 /O2 /W4 /WX /LD /DPLATOS_KEY_BUILD_SHARED=1 /Iinclude src\platos_key_lib.c /Fe:platos_key.dll

# Windows MinGW-w64
x86_64-w64-mingw32-gcc -std=c11 -O2 -Wall -Wextra -Werror -shared -DPLATOS_KEY_BUILD_SHARED=1 -Iinclude src/platos_key_lib.c -o platos_key.dll -lm

# macOS (.dylib)
clang -std=c11 -O2 -Wall -Wextra -Werror -fvisibility=hidden -dynamiclib -DPLATOS_KEY_BUILD_SHARED=1 -Iinclude src/platos_key_lib.c -o libplatos_key.dylib

# Android NDK (arm64-v8a)
make android-arm64

# Freestanding WebAssembly (wasm32, zero libc/WASI imports)
make wasm32 && node tests/test_wasm32.mjs build/libplatos_key.wasm

# Real-key 0-ULP parity + VPKE byte-identical + zero-dep Python shim check
make parity
```

## Minimal Host Bindings

- **Python / ComfyUI / Diffusers / Blender** (stdlib-only `ctypes`, zero `numpy`/`safetensors`/`torch`):
  - [`bindings/python/platos_key_ctypes.py`](bindings/python/platos_key_ctypes.py)
  - [`../modules/zero_gradient_omni_modal_grafting/loaders/platos_key_c_shim.py`](../modules/zero_gradient_omni_modal_grafting/loaders/platos_key_c_shim.py) (safe PEP-3118 pinned `array('f')` `project()` + explicit `unsafe_project_raw_cpu_ptr()` for raw host CPU pointers)
- **C++17 RAII**: [`bindings/cpp/platos_key.hpp`](bindings/cpp/platos_key.hpp)
- **Rust (`std` only)**: [`bindings/rust/platos_key_ffi.rs`](bindings/rust/platos_key_ffi.rs)
- **Android Kotlin / JNI (pure C11)**: [`bindings/kotlin/platos_key_jni.c`](bindings/kotlin/platos_key_jni.c)
- **Godot / C# P/Invoke**: [`bindings/godot/PlatosKey.cs`](bindings/godot/PlatosKey.cs)

## Future Optional GPU / WebGPU / Adreno Dispatch

Phase 1 stays strictly zero-dependency pure-C11/SIMD. If we later add optional zero-Python GPU dispatch for wide multi-layer projections (e.g., Krea-2 `[9216, 30720]` or FLUX.3 `[9216, 20480]`) across WebGPU, Adreno OpenCL, and Apple Metal without heavy SDK runtimes, [`tinygrad`](https://github.com/tinygrad/tinygrad) minimal cstyle/WGSL/OpenCL/Metal kernel renderers provide a compact reference architecture.
