# Arm KleidiAI v1.32.0 microkernel integration for AArch64 (Android arm64-v8a / Linux aarch64).
set(INGINE_KLEIDIAI_TARGET "")

set(_ingine_is_aarch64 OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64|arm64-v8a)$" OR
   CMAKE_ANDROID_ARCH_ABI STREQUAL "arm64-v8a")
  set(_ingine_is_aarch64 ON)
endif()

if(INGINE_ENABLE_KLEIDIAI AND _ingine_is_aarch64)
  set(_kai_dir "${INGINE_KLEIDIAI_SOURCE_DIR}")
  if(NOT _kai_dir)
    get_filename_component(_default_kai_dir
      "${PROJECT_SOURCE_DIR}/../../inkling-android/native/build-g1-android/_deps/kleidiai-src" ABSOLUTE)
    if(EXISTS "${_default_kai_dir}/kai/kai_common.h")
      set(_kai_dir "${_default_kai_dir}")
    endif()
  endif()

  if(NOT _kai_dir OR NOT EXISTS "${_kai_dir}/kai/kai_common.h")
    message(FATAL_ERROR
      "INGINE_ENABLE_KLEIDIAI=ON on AArch64 requires INGINE_KLEIDIAI_SOURCE_DIR pointing to KleidiAI v1.32.0 (missing kai/kai_common.h in '${_kai_dir}').")
  endif()

  set(_kai_bf16_sources
    ${_kai_dir}/kai/ukernels/matmul/pack/kai_matmul_pack_lhs_mxk_x16p8x4_x16_neon.c
    ${_kai_dir}/kai/ukernels/matmul/pack/kai_matmul_pack_rhs_nxk_x16p12x4bx32_x16_x32_neon.c
    ${_kai_dir}/kai/ukernels/matmul/matmul_clamp_f32_bf16p_bf16p/kai_matmul_clamp_f32_bf16p8x4_bf16p12x4b_8x12_neon_mmla.c
    ${_kai_dir}/kai/ukernels/matmul/matmul_clamp_f32_bf16p_bf16p/kai_matmul_clamp_f32_bf16p1x4_bf16p12x4b_1x36_neon_dot.c
  )

  add_library(ingine_kleidiai STATIC ${_kai_bf16_sources})
  set_target_properties(ingine_kleidiai PROPERTIES
    C_STANDARD 99
    C_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
  )
  target_include_directories(ingine_kleidiai PUBLIC ${_kai_dir})
  target_compile_options(ingine_kleidiai PRIVATE
    $<$<COMPILE_LANGUAGE:C>:-march=armv8.2-a+fp16+bf16 -Wno-overlength-strings>
  )
  target_compile_definitions(ingine_kleidiai PUBLIC INGINE_HAVE_KLEIDIAI=1)
  set(INGINE_KLEIDIAI_TARGET ingine_kleidiai)
  message(STATUS "KleidiAI AArch64 BF16 microkernels enabled from ${_kai_dir}")
elseif(INGINE_ENABLE_KLEIDIAI)
  message(STATUS "INGINE_ENABLE_KLEIDIAI=ON ignored on non-AArch64 target (${CMAKE_SYSTEM_PROCESSOR})")
endif()
