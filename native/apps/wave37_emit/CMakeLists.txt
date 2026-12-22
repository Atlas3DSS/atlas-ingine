add_executable(ingine-wave37-emit main.cpp)
ingine_internal_includes(ingine-wave37-emit)
target_link_libraries(ingine-wave37-emit PRIVATE ingine_core nlohmann_json::nlohmann_json)
