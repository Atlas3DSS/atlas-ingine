ingine_add_test(NAME core_safetensors SOURCES test_safetensors.cpp LIBS ingine_core)
if(WIN32)
  ingine_add_test(NAME core_win_compat SOURCES test_win_compat.cpp)
endif()
ingine_add_test(NAME core_gguf SOURCES test_gguf.cpp LIBS ingine_core)
ingine_add_test(NAME core_safetensors_model SOURCES test_safetensors_model.cpp LIBS ingine_core
  LABELS model)
ingine_add_test(NAME core_oracle_precision_bf16 SOURCES test_scalar_oracle_precision.cpp)
target_compile_definitions(core_oracle_precision_bf16 PRIVATE
  INGINE_BACKEND_CUDA=0 INGINE_BACKEND_CPU=1 INGINE_BACKEND_VULKAN=0 INGINE_ACT_FP16=0)
ingine_add_test(NAME core_oracle_precision_fp16 SOURCES test_scalar_oracle_precision.cpp)
target_compile_definitions(core_oracle_precision_fp16 PRIVATE
  INGINE_BACKEND_CUDA=0 INGINE_BACKEND_CPU=1 INGINE_BACKEND_VULKAN=0 INGINE_ACT_FP16=1)
ingine_add_test(NAME core_small_card_888 SOURCES test_small_card_888.cpp LIBS ingine_core)
ingine_add_test(NAME core_wave37_contracts SOURCES test_wave37_contracts.cpp LIBS ingine_core)
ingine_add_test(NAME core_exp11_foldin SOURCES test_exp11_foldin.cpp LIBS ingine_core)
ingine_add_test(NAME core_platonic_catalog_and_ddb SOURCES test_platonic_catalog_and_ddb.cpp LIBS ingine_core)
ingine_add_test(NAME core_visual_diphthongs SOURCES test_visual_diphthongs.cpp LIBS ingine_core)
ingine_add_test(NAME core_robot_glass_gate SOURCES test_robot_glass_gate.cpp LIBS ingine_core)
ingine_add_test(NAME core_belief_isa SOURCES test_belief_isa.cpp LIBS ingine_core)
ingine_add_test(NAME core_residual_lattice_gate SOURCES test_residual_lattice_gate.cpp LIBS ingine_core)
ingine_add_test(NAME core_phase1_alpha_stage_a0 SOURCES test_phase1_alpha_stage_a0.cpp LIBS ingine_core)
ingine_add_test(NAME core_phase1_alpha_stage_a1_a2 SOURCES test_phase1_alpha_stage_a1_a2.cpp LIBS ingine_core)
ingine_add_test(NAME core_phase1_alpha_stage_a3 SOURCES test_phase1_alpha_stage_a3.cpp LIBS ingine_core)
ingine_add_test(NAME core_phase1_alpha_stage_a4 SOURCES test_phase1_alpha_stage_a4.cpp LIBS ingine_core)
ingine_add_test(NAME core_vendor_portability SOURCES test_vendor_portability.cpp LIBS ingine_core ORACLE)
ingine_add_test(NAME core_tinygrad_hcq_metal_host SOURCES test_tinygrad_hcq_metal_host.cpp LIBS ingine_core)
add_executable(core_mlx_uploader_host
  test_mlx_uploader_host.cpp
  ${PROJECT_SOURCE_DIR}/src/core/safetensors_upload_mlx.cpp
  ${PROJECT_SOURCE_DIR}/src/core/safetensors_io.cpp
  ${PROJECT_SOURCE_DIR}/src/core/weight_pack.cpp
  ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
  ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
)
ingine_internal_includes(core_mlx_uploader_host)
target_include_directories(core_mlx_uploader_host PRIVATE ${PROJECT_SOURCE_DIR}/tests)
target_compile_definitions(core_mlx_uploader_host PRIVATE INGINE_BACKEND_CUDA=0 INGINE_BACKEND_MLX=1)
target_link_libraries(core_mlx_uploader_host PRIVATE nlohmann_json::nlohmann_json Threads::Threads)
if(UNIX AND NOT APPLE)
  target_link_options(core_mlx_uploader_host PRIVATE -Wl,--wrap=pread)
endif()
add_test(NAME core_mlx_uploader_host COMMAND core_mlx_uploader_host)
if(UNIX AND NOT APPLE)
  add_executable(core_safetensors_odirect_efault
    test_safetensors_odirect_efault.cpp
    ${PROJECT_SOURCE_DIR}/src/core/safetensors_io.cpp
    ${PROJECT_SOURCE_DIR}/src/core/weight_pack.cpp
    ${PROJECT_SOURCE_DIR}/src/core/dtype.cpp
    ${PROJECT_SOURCE_DIR}/src/core/tensor.cpp
  )
  ingine_internal_includes(core_safetensors_odirect_efault)
  target_include_directories(core_safetensors_odirect_efault PRIVATE ${PROJECT_SOURCE_DIR}/tests)
  target_compile_definitions(core_safetensors_odirect_efault PRIVATE INGINE_BACKEND_CUDA=0 INGINE_BACKEND_CPU=1)
  target_link_libraries(core_safetensors_odirect_efault PRIVATE nlohmann_json::nlohmann_json Threads::Threads)
  target_link_options(core_safetensors_odirect_efault PRIVATE -Wl,--wrap=pread)
  add_test(NAME core_safetensors_odirect_efault COMMAND core_safetensors_odirect_efault)
  set_tests_properties(core_safetensors_odirect_efault PROPERTIES SKIP_RETURN_CODE 77)
endif()
if(INGINE_BACKEND STREQUAL "CUDA" OR INGINE_BACKEND STREQUAL "HIP")
  ingine_add_test(NAME core_arch_ops_cuda SOURCES test_arch_ops_device.cu LIBS ingine_core ${INGINE_GPU_RUNTIME_TARGET} GPU)
  if(INGINE_BACKEND STREQUAL "CUDA")
    target_compile_options(core_arch_ops_cuda PRIVATE
      "$<$<COMPILE_LANGUAGE:CUDA>:SHELL:--Werror cross-execution-space-call>")
  endif()
  ingine_add_test(NAME hal_embed_q4_parity SOURCES test_embed_q4_parity.cpp LIBS ingine_ops ingine_core ${INGINE_GPU_RUNTIME_TARGET}
                  GPU ORACLE)
  ingine_add_test(NAME hal_dense_gemm_parity SOURCES test_dense_gemm_parity.cpp LIBS ingine_ops ingine_core ${INGINE_GPU_RUNTIME_TARGET}
                  GPU ORACLE)
  ingine_add_test(NAME hal_exl3_moe_parity SOURCES test_exl3_moe_parity.cpp LIBS ingine_ops ingine_core ${INGINE_GPU_RUNTIME_TARGET}
                  GPU ORACLE)
  ingine_add_test(NAME hal_fp8_row_gemv_parity SOURCES test_fp8_row_gemv_parity.cpp LIBS ingine_ops ingine_core ${INGINE_GPU_RUNTIME_TARGET}
                  GPU ORACLE)
  ingine_add_test(NAME hal_embed_q4_capture SOURCES test_embed_q4_capture.cpp LIBS ingine_ops ingine_core ${INGINE_GPU_RUNTIME_TARGET}
                  GPU)
  ingine_add_test(NAME core_arena SOURCES test_arena.cpp LIBS ingine_core GPU)
  ingine_add_test(NAME core_paged_tier SOURCES test_paged_tier.cpp LIBS ingine_core GPU)
  ingine_add_test(NAME core_upload SOURCES test_upload.cpp LIBS ingine_core GPU)
  ingine_add_test(NAME core_baremetal_cpu SOURCES test_baremetal_cpu.cpp LIBS ingine_ops ingine_core ${INGINE_GPU_RUNTIME_TARGET}
                  GPU ORACLE)
  ingine_add_test(NAME core_baremetal_cuda SOURCES test_baremetal_cuda.cpp LIBS ingine_ops ingine_core
                  ingine_kernels_moe ${INGINE_GPU_RUNTIME_TARGET} GPU ORACLE)
  ingine_add_test(NAME core_weight_pack SOURCES test_weight_pack.cpp LIBS ingine_core ${INGINE_GPU_RUNTIME_TARGET} GPU)
  if(INGINE_BACKEND STREQUAL "CUDA")
    ingine_add_test(NAME core_phase1_alpha_p6v2_cuda SOURCES test_phase1_alpha_p6v2_cuda.cu
                    LIBS ingine_kernels_prefill ingine_kernels_dense ingine_core ${INGINE_GPU_RUNTIME_TARGET} ${INGINE_GPU_BLAS_TARGETS} CUDA::cublas
                    GPU)
    ingine_add_test(NAME core_phase1_alpha_a1_a2_cuda SOURCES test_phase1_alpha_a1_a2_cuda.cu
                    LIBS ingine_kernels_dense ingine_core ${INGINE_GPU_RUNTIME_TARGET}
                    GPU)
    ingine_add_test(NAME core_phase1_alpha_a3_cuda SOURCES test_phase1_alpha_a3_cuda.cu
                    LIBS ingine_kernels_prefill ingine_kernels_dense ingine_core ${INGINE_GPU_RUNTIME_TARGET} ${INGINE_GPU_BLAS_TARGETS} CUDA::cublas
                    GPU)
    ingine_add_test(NAME core_phase1_alpha_a4_cuda SOURCES test_phase1_alpha_a4_cuda.cu
                    LIBS ingine_kernels_prefill ingine_kernels_dense ingine_core ${INGINE_GPU_RUNTIME_TARGET} ${INGINE_GPU_BLAS_TARGETS} CUDA::cublas
                    GPU)
    ingine_add_test(NAME core_phase1_alpha_a5_cuda SOURCES test_phase1_alpha_a5_cuda.cu
                    LIBS ingine_kernels_prefill ingine_kernels_dense ingine_core ${INGINE_GPU_RUNTIME_TARGET} ${INGINE_GPU_BLAS_TARGETS} CUDA::cublas
                    GPU)
  endif()
else()
  ingine_add_test(NAME hal_embed_q4_parity SOURCES test_embed_q4_parity.cpp LIBS ingine_ops ingine_core ORACLE)
  ingine_add_test(NAME hal_dense_gemm_parity SOURCES test_dense_gemm_parity.cpp LIBS ingine_ops ingine_core ORACLE)
  ingine_add_test(NAME hal_exl3_moe_parity SOURCES test_exl3_moe_parity.cpp LIBS ingine_ops ingine_core ORACLE)
  ingine_add_test(NAME hal_fp8_row_gemv_parity SOURCES test_fp8_row_gemv_parity.cpp LIBS ingine_ops ingine_core ORACLE)
  ingine_add_test(NAME core_upload SOURCES test_upload.cpp LIBS ingine_core)
  ingine_add_test(NAME core_baremetal_cpu SOURCES test_baremetal_cpu.cpp LIBS ingine_ops ingine_core ORACLE)
  ingine_add_test(NAME core_weight_pack SOURCES test_weight_pack.cpp LIBS ingine_core)
endif()
