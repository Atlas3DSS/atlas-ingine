# CUDA-free GLM-5.3-Flash CPU backend scaffold (config, GGUF reader/validator, #821 contract adapter, chat/tool parser, FP64 CPU reference, Gate 1/2 metrics, mmap & quant codecs).
add_library(ingine_glm5_cpu STATIC
  glm5_backend.cpp
  glm5_config.cpp
  glm5_gguf.cpp
  glm5_parked_cache.cpp
  glm5_ref_cpu.cpp
  glm5_gate1_metrics.cpp
  glm5_gate2_metrics.cpp
  glm5_mmap.cpp
  glm5_quant_cpu.cpp
  glm5_expert_profile.cpp
  glm5_safetensors.cpp
)
ingine_internal_includes(ingine_glm5_cpu)
target_include_directories(ingine_glm5_cpu PUBLIC ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(ingine_glm5_cpu PUBLIC ingine_engine ingine_text nlohmann_json::nlohmann_json Threads::Threads PRIVATE ingine_jinja)

if(INGINE_BACKEND STREQUAL "CUDA")
  # Native CUDA kernels and stateful runner for GLM-5.3-Flash (Phase 1 Gate 1+, Phase 2 quantized/tiered, Phase 3 NVFP4 + TC + c=4 serve).
  add_library(ingine_glm5_cuda STATIC
    glm5_cuda_ops.cu
    glm5_cuda_quant.cu
    glm5_cuda_tc.cu
    glm5_expert_tier.cu
    glm5_cuda_runner.cu
    glm5_runtime_backend.cu
  )
  ingine_cuda_target(ingine_glm5_cuda)
  ingine_internal_includes(ingine_glm5_cuda)
  target_include_directories(ingine_glm5_cuda PUBLIC ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src)
  target_link_libraries(ingine_glm5_cuda PUBLIC ingine_glm5_cpu ingine_core CUDA::cudart CUDA::cublasLt)
endif()
