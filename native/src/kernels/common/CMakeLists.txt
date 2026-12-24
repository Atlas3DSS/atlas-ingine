add_library(ingine_kernels_common INTERFACE)
target_include_directories(ingine_kernels_common INTERFACE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(ingine_kernels_common INTERFACE ${INGINE_GPU_RUNTIME_TARGET})

if(INGINE_BACKEND STREQUAL "CUDA")
  add_library(ingine_kernels_slab_nomad STATIC slab_nomad.cu)
  target_include_directories(ingine_kernels_slab_nomad PUBLIC ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries(ingine_kernels_slab_nomad PUBLIC ${INGINE_GPU_RUNTIME_TARGET})
endif()
