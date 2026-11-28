# ingine_portable: CUDA-free end-to-end Inkling-2-Mini engine (CPU/ARM64 KleidiAI + Vulkan compute).
add_library(ingine_portable STATIC
  portable_ops.cpp
  portable_kv_checkpoint.cpp
  portable_engine.cpp
)
ingine_internal_includes(ingine_portable)
target_include_directories(ingine_portable PUBLIC ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(ingine_portable PUBLIC
  ingine_core
  ingine_ops
  ingine_text
  nlohmann_json::nlohmann_json
  Threads::Threads
)
target_compile_options(ingine_portable PRIVATE
  -Wall -Wextra -Wpedantic
)
