# Vulkan compute backend build configuration (cross-platform Linux/Lavapipe and Android arm64-v8a).
# Loads libvulkan dynamically at runtime (VK_NO_PROTOTYPES); requires only Vulkan headers + glslc at build time.
find_package(Python3 COMPONENTS Interpreter REQUIRED)

set(_ingine_ndk_fallback "$ENV{ANDROID_NDK_HOME}")
if(NOT _ingine_ndk_fallback)
  set(_ingine_ndk_fallback "$ENV{ANDROID_NDK_ROOT}")
endif()

find_path(INGINE_VULKAN_INCLUDE_DIR
  NAMES vulkan/vulkan.h
  HINTS
    ${CMAKE_SYSROOT}/usr/include
    ${_ingine_ndk_fallback}/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/include
    /usr/include
    /usr/local/include
  NO_CMAKE_FIND_ROOT_PATH
)
if(NOT INGINE_VULKAN_INCLUDE_DIR)
  message(FATAL_ERROR
    "INGINE_BACKEND=VULKAN could not locate <vulkan/vulkan.h>. Set -DINGINE_VULKAN_INCLUDE_DIR=<dir> or ANDROID_NDK_HOME.")
endif()

# Never pass an NDK/system libc sysroot via -I on host builds (it shadows glibc <features.h>).
# Stage an isolated directory containing only vulkan/ (and vk_video/ if present) when mixed.
if(EXISTS "${INGINE_VULKAN_INCLUDE_DIR}/features.h" OR EXISTS "${INGINE_VULKAN_INCLUDE_DIR}/sys/cdefs.h")
  set(INGINE_VULKAN_TARGET_INCLUDE_DIR "${CMAKE_BINARY_DIR}/generated_vulkan_include")
  file(MAKE_DIRECTORY "${INGINE_VULKAN_TARGET_INCLUDE_DIR}")
  file(COPY "${INGINE_VULKAN_INCLUDE_DIR}/vulkan" DESTINATION "${INGINE_VULKAN_TARGET_INCLUDE_DIR}")
  if(EXISTS "${INGINE_VULKAN_INCLUDE_DIR}/vk_video")
    file(COPY "${INGINE_VULKAN_INCLUDE_DIR}/vk_video" DESTINATION "${INGINE_VULKAN_TARGET_INCLUDE_DIR}")
  endif()
else()
  set(INGINE_VULKAN_TARGET_INCLUDE_DIR "${INGINE_VULKAN_INCLUDE_DIR}")
endif()

find_program(INGINE_GLSLC
  NAMES glslc
  HINTS
    ${_ingine_ndk_fallback}/shader-tools/linux-x86_64
  PATH_SUFFIXES bin shader-tools/linux-x86_64
  NO_CMAKE_FIND_ROOT_PATH
)
if(NOT INGINE_GLSLC)
  message(FATAL_ERROR
    "INGINE_BACKEND=VULKAN could not locate glslc. Set -DINGINE_GLSLC=<path> or ANDROID_NDK_HOME.")
endif()

set(INGINE_VULKAN_SHADER_OUT_DIR "${CMAKE_BINARY_DIR}/generated_shaders")
file(MAKE_DIRECTORY "${INGINE_VULKAN_SHADER_OUT_DIR}")

function(ingine_compile_vulkan_shader shader_name symbol_name out_header_var)
  set(_src "${PROJECT_SOURCE_DIR}/src/kernels/vulkan/${shader_name}.comp")
  set(_spv "${INGINE_VULKAN_SHADER_OUT_DIR}/${shader_name}.spv")
  set(_hdr "${INGINE_VULKAN_SHADER_OUT_DIR}/${shader_name}_spv.h")
  add_custom_command(
    OUTPUT "${_spv}" "${_hdr}"
    COMMAND "${INGINE_GLSLC}" --target-env=vulkan1.1 -O "${_src}" -o "${_spv}"
    COMMAND Python3::Interpreter "${PROJECT_SOURCE_DIR}/scripts/spv_to_header.py" "${_spv}" "${_hdr}" "${symbol_name}"
    DEPENDS "${_src}" "${PROJECT_SOURCE_DIR}/scripts/spv_to_header.py"
    COMMENT "Compiling Vulkan compute shader ${shader_name}.comp -> ${shader_name}_spv.h"
    VERBATIM
  )
  set(${out_header_var} "${_hdr}" PARENT_SCOPE)
endfunction()

ingine_compile_vulkan_shader(decode_q4 kDecodeQ4Spv _decode_q4_hdr)
ingine_compile_vulkan_shader(embed_q4 kEmbedQ4Spv _embed_q4_hdr)
ingine_compile_vulkan_shader(exl3_dequant_row kExl3DequantRowSpv _exl3_dq_row_hdr)
ingine_compile_vulkan_shader(exl3_dequant_col kExl3DequantColSpv _exl3_dq_col_hdr)
ingine_compile_vulkan_shader(exl3_moe_pre_fwht kExl3MoePreFwhtSpv _exl3_moe_pre_fwht_hdr)
ingine_compile_vulkan_shader(exl3_moe_pre_fwht_d8 kExl3MoePreFwhtD8Spv _exl3_moe_pre_fwht_d8_hdr)
ingine_compile_vulkan_shader(exl3_moe_up kExl3MoeUpSpv _exl3_moe_up_hdr)
ingine_compile_vulkan_shader(exl3_moe_up_sg kExl3MoeUpSgSpv _exl3_moe_up_sg_hdr)
ingine_compile_vulkan_shader(exl3_moe_up_d8 kExl3MoeUpD8Spv _exl3_moe_up_d8_hdr)
ingine_compile_vulkan_shader(exl3_moe_up_u4 kExl3MoeUpU4Spv _exl3_moe_up_u4_hdr)
ingine_compile_vulkan_shader(exl3_moe_down kExl3MoeDownSpv _exl3_moe_down_hdr)
ingine_compile_vulkan_shader(exl3_moe_down_sg kExl3MoeDownSgSpv _exl3_moe_down_sg_hdr)
ingine_compile_vulkan_shader(exl3_moe_down_d8 kExl3MoeDownD8Spv _exl3_moe_down_d8_hdr)
ingine_compile_vulkan_shader(exl3_moe_down_reduce kExl3MoeDownReduceSpv _exl3_moe_down_reduce_hdr)
ingine_compile_vulkan_shader(fp8_row_gemv kFp8RowGemvSpv _fp8_row_gemv_hdr)
ingine_compile_vulkan_shader(fp8_row_gemv_vec4 kFp8RowGemvVec4Spv _fp8_row_gemv_vec4_hdr)
ingine_compile_vulkan_shader(q4_row_gemv_vec4 kQ4RowGemvVec4Spv _q4_row_gemv_vec4_hdr)
ingine_compile_vulkan_shader(q4_row_gemm_m8 kQ4RowGemmM8Spv _q4_row_gemm_m8_hdr)
ingine_compile_vulkan_shader(portable_sconv_m1 kPortableSconvM1Spv _portable_sconv_m1_hdr)
ingine_compile_vulkan_shader(portable_mix_m1 kPortableMixM1Spv _portable_mix_m1_hdr)
ingine_compile_vulkan_shader(portable_msg_gates_prep_m1 kPortableMsgGatesPrepM1Spv _portable_msg_gates_prep_m1_hdr)
ingine_compile_vulkan_shader(portable_msg_gates_down_m1 kPortableMsgGatesDownM1Spv _portable_msg_gates_down_m1_hdr)
ingine_compile_vulkan_shader(portable_msg_gates_up_m1 kPortableMsgGatesUpM1Spv _portable_msg_gates_up_m1_hdr)
ingine_compile_vulkan_shader(portable_rmsnorm_act_m1 kPortableRmsnormActM1Spv _portable_rmsnorm_act_m1_hdr)
ingine_compile_vulkan_shader(portable_router_m1 kPortableRouterM1Spv _portable_router_m1_hdr)
ingine_compile_vulkan_shader(portable_attn_qrel_m1 kPortableAttnQrelM1Spv _portable_attn_qrel_m1_hdr)
ingine_compile_vulkan_shader(portable_attn_kv_update_m1 kPortableAttnKvUpdateM1Spv _portable_attn_kv_update_m1_hdr)
ingine_compile_vulkan_shader(portable_attn_gqa_m1 kPortableAttnGqaM1Spv _portable_attn_gqa_m1_hdr)
ingine_compile_vulkan_shader(portable_attn_gqa_split_m1 kPortableAttnGqaSplitM1Spv _portable_attn_gqa_split_m1_hdr)
ingine_compile_vulkan_shader(portable_attn_gqa_reduce_m1 kPortableAttnGqaReduceM1Spv _portable_attn_gqa_reduce_m1_hdr)

add_custom_target(ingine_vulkan_shaders DEPENDS
  "${_decode_q4_hdr}"
  "${_embed_q4_hdr}"
  "${_exl3_dq_row_hdr}"
  "${_exl3_dq_col_hdr}"
  "${_exl3_moe_pre_fwht_hdr}"
  "${_exl3_moe_pre_fwht_d8_hdr}"
  "${_exl3_moe_up_hdr}"
  "${_exl3_moe_up_sg_hdr}"
  "${_exl3_moe_up_d8_hdr}"
  "${_exl3_moe_up_u4_hdr}"
  "${_exl3_moe_down_hdr}"
  "${_exl3_moe_down_sg_hdr}"
  "${_exl3_moe_down_d8_hdr}"
  "${_exl3_moe_down_reduce_hdr}"
  "${_fp8_row_gemv_hdr}"
  "${_fp8_row_gemv_vec4_hdr}"
  "${_q4_row_gemv_vec4_hdr}"
  "${_q4_row_gemm_m8_hdr}"
  "${_portable_sconv_m1_hdr}"
  "${_portable_mix_m1_hdr}"
  "${_portable_msg_gates_prep_m1_hdr}"
  "${_portable_msg_gates_down_m1_hdr}"
  "${_portable_msg_gates_up_m1_hdr}"
  "${_portable_rmsnorm_act_m1_hdr}"
  "${_portable_router_m1_hdr}"
  "${_portable_attn_qrel_m1_hdr}"
  "${_portable_attn_kv_update_m1_hdr}"
  "${_portable_attn_gqa_m1_hdr}"
  "${_portable_attn_gqa_split_m1_hdr}"
  "${_portable_attn_gqa_reduce_m1_hdr}"
)

message(STATUS "Vulkan backend headers: ${INGINE_VULKAN_INCLUDE_DIR}, glslc: ${INGINE_GLSLC}")
