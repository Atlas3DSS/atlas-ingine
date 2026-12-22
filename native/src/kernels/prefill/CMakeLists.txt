add_library(ingine_kernels_prefill STATIC
  attention.cu
  droptank_3bpw.cu
  stage_a4_multilayer_decode.cu
  stage_a5_graph_executor.cu
  moe.cu
  wgemm.cu
  moe_decode_v70.cu
  rows.cu
  gemm.cpp
)
ingine_cuda_target(ingine_kernels_prefill)
ingine_internal_includes(ingine_kernels_prefill)
target_include_directories(ingine_kernels_prefill PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(ingine_kernels_prefill PUBLIC ingine_core ingine_kernels_common ingine_kernels_dense ${INGINE_GPU_RUNTIME_TARGET} ${INGINE_GPU_BLAS_TARGETS})
if(INGINE_BACKEND STREQUAL "CUDA")
  target_link_libraries(ingine_kernels_prefill PUBLIC CUDA::cublas)
endif()
