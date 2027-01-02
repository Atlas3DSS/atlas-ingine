# Adapted from fngine (github.com/satellitedown/fngine, Apache-2.0) for ingine.
if(INGINE_BACKEND STREQUAL "CUDA")
  add_library(ingine_core STATIC
    arena.cu
    arm64_caps.cpp
    decode_graph.cpp
    device.cu
    dtype.cpp
    exl3_checkpoint.cpp
    gguf.cpp
    hal_cuda.cpp
    host_memory.cpp
    paged_tier.cpp
    platos_key.cpp
    platos_key_cuda.cu
    safetensors_io.cpp
    safetensors_upload_cuda.cpp
    tensor.cpp
    vmm_buffer.cu
    weight_pack.cpp
  )
  ingine_cuda_target(ingine_core)
  target_compile_definitions(ingine_core PUBLIC
    INGINE_BACKEND_CUDA=1 INGINE_BACKEND_CPU=0 INGINE_BACKEND_HIP=0 INGINE_BACKEND_MLX=0 INGINE_BACKEND_SYCL=0 INGINE_BACKEND_VULKAN=0)
  target_link_libraries(ingine_core PUBLIC
    CUDA::cudart CUDA::cublasLt CUDA::nvtx3 Threads::Threads spdlog::spdlog nlohmann_json::nlohmann_json)

  add_library(ingine_ops STATIC
    cpu_kernels.cpp
    cpu_pool.cpp
    ops_fallback.cpp
    ops_cuda.cpp
  )
  ingine_internal_includes(ingine_ops)
  target_include_directories(ingine_ops PUBLIC ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries(ingine_ops PUBLIC ingine_core Threads::Threads)
elseif(INGINE_BACKEND STREQUAL "HIP")
  add_library(ingine_core STATIC
    arena_hip.cpp
    arm64_caps.cpp
    decode_graph_hip.cpp
    device_hip.cpp
    dtype.cpp
    exl3_checkpoint.cpp
    gguf.cpp
    hal_hip.cpp
    host_memory_hip.cpp
    paged_tier.cpp
    platos_key.cpp
    platos_key_hip.hip
    safetensors_io.cpp
    safetensors_upload_hip.cpp
    tensor.cpp
    weight_pack.cpp
  )
  ingine_hip_target(ingine_core)
  target_compile_definitions(ingine_core PUBLIC
    INGINE_BACKEND_CUDA=0 INGINE_BACKEND_CPU=0 INGINE_BACKEND_HIP=1 INGINE_BACKEND_MLX=0 INGINE_BACKEND_SYCL=0 INGINE_BACKEND_VULKAN=0)
  target_link_libraries(ingine_core PUBLIC
    hip::host roc::hipblas Threads::Threads spdlog::spdlog nlohmann_json::nlohmann_json)
  if(TARGET roc::hipblaslt)
    target_link_libraries(ingine_core PUBLIC roc::hipblaslt)
  endif()

  add_library(ingine_ops STATIC
    cpu_kernels.cpp
    cpu_pool.cpp
    ops_fallback.cpp
    ops_hip.cpp
    ${PROJECT_SOURCE_DIR}/src/kernels/dense/embed_q4_hip.hip
  )
  ingine_hip_target(ingine_ops)
  ingine_internal_includes(ingine_ops)
  target_include_directories(ingine_ops PUBLIC ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries(ingine_ops PUBLIC ingine_core Threads::Threads)
elseif(INGINE_BACKEND STREQUAL "MLX")
  set_source_files_properties(hal_mlx.cpp ops_mlx.cpp PROPERTIES LANGUAGE OBJCXX)
  add_library(ingine_core STATIC
    dtype.cpp
    exl3_checkpoint.cpp
    gguf.cpp
    hal_mlx.cpp
    platos_key.cpp
    safetensors_io.cpp
    safetensors_upload_mlx.cpp
    tensor.cpp
    weight_pack.cpp
  )
  target_compile_definitions(ingine_core PUBLIC
    INGINE_BACKEND_CUDA=0 INGINE_BACKEND_CPU=0 INGINE_BACKEND_HIP=0 INGINE_BACKEND_MLX=1 INGINE_BACKEND_SYCL=0 INGINE_BACKEND_VULKAN=0)
  target_link_libraries(ingine_core PUBLIC
    ${INGINE_METAL_FRAMEWORK} ${INGINE_FOUNDATION_FRAMEWORK} ${INGINE_COREGRAPHICS_FRAMEWORK}
    Threads::Threads spdlog::spdlog nlohmann_json::nlohmann_json)
  if(INGINE_HAVE_LIBMLX)
    target_compile_definitions(ingine_core PUBLIC INGINE_HAVE_LIBMLX=1)
    target_link_libraries(ingine_core PUBLIC mlx)
  endif()

  add_library(ingine_ops STATIC
    cpu_kernels.cpp
    cpu_pool.cpp
    ops_fallback.cpp
    ops_mlx.cpp
  )
  ingine_internal_includes(ingine_ops)
  target_include_directories(ingine_ops PUBLIC ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries(ingine_ops PUBLIC ingine_core Threads::Threads)
elseif(INGINE_BACKEND STREQUAL "SYCL")
  add_library(ingine_core STATIC
    dtype.cpp
    exl3_checkpoint.cpp
    gguf.cpp
    hal_sycl.cpp
    platos_key.cpp
    safetensors_io.cpp
    safetensors_upload_sycl.cpp
    tensor.cpp
    weight_pack.cpp
  )
  ingine_sycl_target(ingine_core)
  target_compile_definitions(ingine_core PUBLIC
    INGINE_BACKEND_CUDA=0 INGINE_BACKEND_CPU=0 INGINE_BACKEND_HIP=0 INGINE_BACKEND_MLX=0 INGINE_BACKEND_SYCL=1 INGINE_BACKEND_VULKAN=0)
  target_link_libraries(ingine_core PUBLIC
    Threads::Threads spdlog::spdlog nlohmann_json::nlohmann_json)

  add_library(ingine_ops STATIC
    cpu_kernels.cpp
    cpu_pool.cpp
    ops_fallback.cpp
    ops_sycl.cpp
  )
  ingine_sycl_target(ingine_ops)
  ingine_internal_includes(ingine_ops)
  target_include_directories(ingine_ops PUBLIC ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries(ingine_ops PUBLIC ingine_core Threads::Threads)
elseif(INGINE_BACKEND STREQUAL "VULKAN")
  add_library(ingine_core STATIC
    arm64_caps.cpp
    dtype.cpp
    exl3_checkpoint.cpp
    gguf.cpp
    hal_vulkan.cpp
    platos_key.cpp
    safetensors_io.cpp
    safetensors_upload_vulkan.cpp
    tensor.cpp
    weight_pack.cpp
  )
  target_compile_definitions(ingine_core PUBLIC
    INGINE_BACKEND_CUDA=0 INGINE_BACKEND_CPU=0 INGINE_BACKEND_HIP=0 INGINE_BACKEND_MLX=0 INGINE_BACKEND_SYCL=0 INGINE_BACKEND_VULKAN=1)
  target_include_directories(ingine_core PRIVATE ${INGINE_VULKAN_TARGET_INCLUDE_DIR})
  target_link_libraries(ingine_core PUBLIC
    Threads::Threads spdlog::spdlog nlohmann_json::nlohmann_json ${CMAKE_DL_LIBS})

  add_library(ingine_ops STATIC
    cpu_kernels.cpp
    cpu_pool.cpp
    kleidiai_gemm.cpp
    ops_fallback.cpp
    ops_vulkan.cpp
  )
  add_dependencies(ingine_ops ingine_vulkan_shaders)
  ingine_internal_includes(ingine_ops)
  target_include_directories(ingine_ops PUBLIC ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
  target_include_directories(ingine_ops PRIVATE ${INGINE_VULKAN_SHADER_OUT_DIR} ${INGINE_VULKAN_TARGET_INCLUDE_DIR})
  target_link_libraries(ingine_ops PUBLIC ingine_core Threads::Threads ${INGINE_KLEIDIAI_TARGET})
else()
  add_library(ingine_core STATIC
    arm64_caps.cpp
    dtype.cpp
    exl3_checkpoint.cpp
    gguf.cpp
    hal_cpu.cpp
    platos_key.cpp
    safetensors_io.cpp
    safetensors_upload_cpu.cpp
    tensor.cpp
    weight_pack.cpp
  )
  target_compile_definitions(ingine_core PUBLIC
    INGINE_BACKEND_CUDA=0 INGINE_BACKEND_CPU=1 INGINE_BACKEND_HIP=0 INGINE_BACKEND_MLX=0 INGINE_BACKEND_SYCL=0 INGINE_BACKEND_VULKAN=0)
  target_link_libraries(ingine_core PUBLIC
    Threads::Threads spdlog::spdlog nlohmann_json::nlohmann_json)

  add_library(ingine_ops STATIC
    cpu_kernels.cpp
    cpu_pool.cpp
    kleidiai_gemm.cpp
    ops_fallback.cpp
    ops_cpu.cpp
  )
  ingine_internal_includes(ingine_ops)
  target_include_directories(ingine_ops PUBLIC ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries(ingine_ops PUBLIC ingine_core Threads::Threads ${INGINE_KLEIDIAI_TARGET})
endif()

if(INGINE_KLEIDIAI_TARGET)
  target_compile_definitions(ingine_core PRIVATE INGINE_HAVE_KLEIDIAI=1)
endif()

target_sources(ingine_core PRIVATE
  atlas_learner.cpp
  belief_isa.cpp
  coprocessor_axiom0_seam.cpp
  direct_range_coder.cpp
  graph_peel.cpp
  jepa_seam.cpp
  phase1_alpha_gate.cpp
  phase1_alpha_stage_a1_a2.cpp
  phase1_alpha_stage_a3.cpp
  phase1_alpha_stage_a4.cpp
  platonic_catalog.cpp
  platonic_ddb_pop.cpp
  plovl_store.cpp
  polyphase_collar.cpp
  residual_lattice_gate.cpp
  robot_glass_gate.cpp
  stack_opt_runtime.cpp
  sealed_loop_kv.cpp
  speculative_cascade.cpp
  tenet_vm.cpp
  thermal_kv_multi.cpp
  visual_diphthongs.cpp
  wave37_contracts.cpp
  weyl_a2_container.cpp
  ${PROJECT_SOURCE_DIR}/src/model/qsa_sidecar.cpp
)
if(UNIX)
  target_link_libraries(ingine_core PUBLIC ${CMAKE_DL_LIBS})
endif()
if(INGINE_BACKEND STREQUAL "CUDA")
  target_sources(ingine_core PRIVATE ${PROJECT_SOURCE_DIR}/src/model/qsa_sidecar_cuda.cu)
endif()
ingine_internal_includes(ingine_core)
target_include_directories(ingine_core PUBLIC ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
if(INGINE_ACT_FP16)
  target_compile_definitions(ingine_core PUBLIC INGINE_ACT_FP16=1)
else()
  target_compile_definitions(ingine_core PUBLIC INGINE_ACT_FP16=0)
endif()
if(INGINE_FORCE_SIMT_MMA)
  target_compile_definitions(ingine_core PUBLIC INGINE_FORCE_SIMT_MMA=1)
endif()

# Standalone pure-CPU C-ABI shared library for opt-in JEPA conformance harnesses (ctypes / C).
add_library(ingine_jepa_seam SHARED jepa_seam.cpp)
ingine_internal_includes(ingine_jepa_seam)
target_include_directories(ingine_jepa_seam PUBLIC ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(ingine_jepa_seam PUBLIC nlohmann_json::nlohmann_json)
set_target_properties(ingine_jepa_seam PROPERTIES POSITION_INDEPENDENT_CODE ON)
