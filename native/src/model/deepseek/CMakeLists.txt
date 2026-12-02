# Pure-host (CPU-only, zero CUDA) implementation and #821 ModelBackend host adapter for DeepSeek-V4.1-Flash (#833).
add_library(ingine_model_deepseek_host STATIC
  config.cpp
  gguf_reader.cpp
  safetensors_reader.cpp
  engram.cpp
  scalar_ops.cpp
  block_cpu.cpp
  elastic_parked_cache.cpp
  backend.cpp
  tiered_weights.cpp
  phase2_eval.cpp
)
ingine_internal_includes(ingine_model_deepseek_host)
target_link_libraries(ingine_model_deepseek_host
  PUBLIC
    ingine_engine
    nlohmann_json::nlohmann_json
    ingine_text
  PRIVATE
    ingine_utf8proc
)
target_compile_features(ingine_model_deepseek_host PUBLIC cxx_std_20)

# Pure-CUDA SM70/SM86/SM89/SM120a kernels + GPU ModelBackend (#833).
if(INGINE_BACKEND STREQUAL "CUDA")
  add_library(ingine_model_deepseek_cuda STATIC
    cuda_ops.cu
    cuda_tc_gemm.cu
    gpu_backend.cu
  )
  ingine_internal_includes(ingine_model_deepseek_cuda)
  ingine_cuda_target(ingine_model_deepseek_cuda)
  target_link_libraries(ingine_model_deepseek_cuda
    PUBLIC
      ingine_model_deepseek_host
      ingine_core
      CUDA::cudart
      CUDA::cublasLt
  )
  target_compile_features(ingine_model_deepseek_cuda PUBLIC cxx_std_20)
endif()
