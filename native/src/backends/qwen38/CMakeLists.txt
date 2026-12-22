option(INGINE_ENABLE_SHIFTER_QUANT "Enable optional Shifter SQ4/E0M3 runtime in qwen38" OFF)
set(INGINE_SHIFTER_PREFIX "" CACHE PATH "Optional install prefix for shifter-quant headers/library")

add_library(ingine_qwen38_cpu STATIC
  qwen38_config.cpp
  qwen38_manifest.cpp
  qwen38_cpu_ops.cpp
  qwen38_block_cpu.cpp
  qwen38_parked_cache.cpp
  qwen38_backend.cpp
  qwen38_gate2_metrics.cpp
  qwen38_gate3_metrics.cpp
)

target_link_libraries(ingine_qwen38_cpu PUBLIC
  ingine_engine
  ingine_text
  nlohmann_json::nlohmann_json
)

ingine_internal_includes(ingine_qwen38_cpu)
if(MSVC)
  target_compile_options(ingine_qwen38_cpu PRIVATE /W3)
else()
  target_compile_options(ingine_qwen38_cpu PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(INGINE_BACKEND STREQUAL "CUDA")
  add_library(ingine_qwen38_cuda STATIC
    qwen38_cuda_ops.cu
    qwen38_kvarn_kv.cu
    qwen38_elastic_ops.cu
    qwen38_tc_sm120.cu
    qwen38_dense_gpu.cu
  )
  ingine_cuda_target(ingine_qwen38_cuda)
  ingine_internal_includes(ingine_qwen38_cuda)
  target_link_libraries(ingine_qwen38_cuda PUBLIC
    ingine_qwen38_cpu
    ingine_core
    ingine_kernels_dense
    CUDA::cudart
    CUDA::cublasLt
  )
  if(INGINE_ENABLE_SHIFTER_QUANT)
    if(NOT INGINE_SHIFTER_PREFIX OR NOT EXISTS "${INGINE_SHIFTER_PREFIX}/include/shifter_quant/cuda.h")
      message(FATAL_ERROR "INGINE_ENABLE_SHIFTER_QUANT=ON requires INGINE_SHIFTER_PREFIX pointing to shifter-quant install prefix")
    endif()
    find_library(SHIFTER_QUANT_LIBRARY NAMES shifter_quant PATHS "${INGINE_SHIFTER_PREFIX}/lib" NO_DEFAULT_PATH REQUIRED)
    target_compile_definitions(ingine_qwen38_cuda PUBLIC INGINE_HAS_SHIFTER_QUANT=1)
    target_include_directories(ingine_qwen38_cuda PUBLIC "${INGINE_SHIFTER_PREFIX}/include")
    target_link_libraries(ingine_qwen38_cuda PUBLIC "${SHIFTER_QUANT_LIBRARY}")
    target_link_options(ingine_qwen38_cuda INTERFACE "-Wl,-rpath,${INGINE_SHIFTER_PREFIX}/lib")
  endif()
endif()
