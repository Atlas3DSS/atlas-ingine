add_library(ingine_muse_glimmer_cpu STATIC
  muse_glimmer_config.cpp
  muse_glimmer_weights.cpp
  muse_glimmer_cpu_ops.cpp
)

target_link_libraries(ingine_muse_glimmer_cpu PUBLIC
  ingine_core
  ingine_engine
  ingine_text
  nlohmann_json::nlohmann_json
)

ingine_internal_includes(ingine_muse_glimmer_cpu)
if(MSVC)
  target_compile_options(ingine_muse_glimmer_cpu PRIVATE /W3)
else()
  target_compile_options(ingine_muse_glimmer_cpu PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(INGINE_BACKEND STREQUAL "CUDA")
  add_library(ingine_muse_glimmer_cuda STATIC
    muse_glimmer_cuda_ops.cu
    muse_glimmer_gpu.cu
  )
  ingine_cuda_target(ingine_muse_glimmer_cuda)
  ingine_internal_includes(ingine_muse_glimmer_cuda)
  target_link_libraries(ingine_muse_glimmer_cuda PUBLIC
    ingine_muse_glimmer_cpu
    ingine_core
    CUDA::cudart
  )
endif()
