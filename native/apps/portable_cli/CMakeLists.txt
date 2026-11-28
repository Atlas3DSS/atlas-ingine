add_executable(ingine-portable-cli main.cpp)
ingine_internal_includes(ingine-portable-cli)
target_link_libraries(ingine-portable-cli PRIVATE ingine_portable)
target_compile_options(ingine-portable-cli PRIVATE -Wall -Wextra -Wpedantic)
