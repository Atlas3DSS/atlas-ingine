# Embed draft_shortlist.bin for CUDA-free portable DFlash2 shortlist head (#1034).
set(_portable_shortlist_bin ${PROJECT_SOURCE_DIR}/src/kernels/draft/draft_shortlist.bin)
set(_portable_shortlist_cpp ${CMAKE_CURRENT_BINARY_DIR}/portable_draft_shortlist_data.cpp)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_portable_shortlist_bin})
file(READ ${_portable_shortlist_bin} _portable_shortlist_hex HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," _portable_shortlist_bytes "${_portable_shortlist_hex}")
file(WRITE ${_portable_shortlist_cpp}.tmp
  "// Generated from draft_shortlist.bin by src/portable/CMakeLists.txt.\n"
  "#include <cstdint>\n#include <span>\n"
  "namespace ingine::portable::detail {\nnamespace {\n"
  "alignas(4) const unsigned char kBytes[] = {${_portable_shortlist_bytes}};\n}\n"
  "std::span<const std::uint32_t> portable_draft_shortlist_ranks() {\n"
  "  return {reinterpret_cast<const std::uint32_t*>(kBytes), sizeof(kBytes) / 4};\n}\n}\n")
file(COPY_FILE ${_portable_shortlist_cpp}.tmp ${_portable_shortlist_cpp} ONLY_IF_DIFFERENT)

# ingine_portable: CUDA-free end-to-end Inkling-2-Mini engine (CPU/ARM64 KleidiAI + Vulkan compute).
add_library(ingine_portable STATIC
  portable_ops.cpp
  portable_kv_checkpoint.cpp
  portable_engine.cpp
  portable_dflash2.cpp
  portable_generator.cpp
  ${_portable_shortlist_cpp}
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
  $<$<CXX_COMPILER_ID:MSVC>:/W3>
  $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra -Wpedantic>
)
