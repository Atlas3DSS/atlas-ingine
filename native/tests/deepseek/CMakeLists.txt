# Pure-CPU unit tests for DeepSeek-V4.1-Flash (#833) — zero CUDA dependencies.
ingine_add_test(NAME deepseek_config_test
  SOURCES test_deepseek_config.cpp
  LIBS ingine_model_deepseek_host
  LABELS deepseek cpu)

ingine_add_test(NAME deepseek_gguf_test
  SOURCES test_deepseek_gguf.cpp
  LIBS ingine_model_deepseek_host
  LABELS deepseek cpu
  TIMEOUT 300)

ingine_add_test(NAME deepseek_text_test
  SOURCES test_deepseek_text.cpp
  LIBS ingine_model_deepseek_host
  LABELS deepseek cpu
  TIMEOUT 300)

ingine_add_test(NAME deepseek_engram_ops_test
  SOURCES test_deepseek_engram_ops.cpp
  LIBS ingine_model_deepseek_host
  LABELS deepseek cpu
  ORACLE)

ingine_add_test(NAME deepseek_backend_test
  SOURCES test_deepseek_backend.cpp
  LIBS ingine_model_deepseek_host ingine_engine
  LABELS deepseek backend cpu
  TIMEOUT 300)

ingine_add_test(NAME deepseek_phase1_cpu_prep
  SOURCES test_deepseek_phase1_cpu_prep.cpp
  LIBS ingine_model_deepseek_host ingine_engine nlohmann_json::nlohmann_json
  LABELS deepseek phase1 cpu
  ORACLE
  TIMEOUT 300)

if(INGINE_BUILD_LEGACY_EVALS)
  add_executable(deepseek_extract_gate1_slice extract_gate1_slice.cpp)
  ingine_internal_includes(deepseek_extract_gate1_slice)
  target_link_libraries(deepseek_extract_gate1_slice
    PRIVATE
      ingine_model_deepseek_host
      nlohmann_json::nlohmann_json)
  target_compile_features(deepseek_extract_gate1_slice PRIVATE cxx_std_20)
  target_compile_options(deepseek_extract_gate1_slice PRIVATE ${INGINE_ORACLE_FLAGS})
endif()

if(INGINE_BACKEND STREQUAL "CUDA")
  ingine_add_test(NAME deepseek_gpu_gate1
    SOURCES test_deepseek_gpu_gate1.cpp
    LIBS ingine_model_deepseek_cuda ingine_model_deepseek_host ingine_core nlohmann_json::nlohmann_json
    LABELS deepseek phase1
    GPU
    ORACLE
    TIMEOUT 900)
endif()

ingine_add_test(NAME deepseek_phase2_cpu_prep
  SOURCES test_deepseek_phase2_cpu_prep.cpp
  LIBS ingine_model_deepseek_host nlohmann_json::nlohmann_json
  LABELS deepseek phase2 cpu
  ORACLE
  TIMEOUT 300)

if(INGINE_BACKEND STREQUAL "CUDA")
  ingine_add_test(NAME deepseek_gpu_gate2
    SOURCES test_deepseek_gpu_gate2.cpp
    LIBS ingine_model_deepseek_cuda ingine_model_deepseek_host ingine_core nlohmann_json::nlohmann_json
    LABELS deepseek phase2
    GPU
    ORACLE
    TIMEOUT 3600)
endif()

ingine_add_test(NAME deepseek_ultron_harness_test
  SOURCES test_deepseek_ultron_harness.cpp
  LIBS ingine_model_deepseek_host ingine_serve ingine_engine httplib::httplib nlohmann_json::nlohmann_json
  LABELS deepseek serve cpu
  TIMEOUT 180)

ingine_add_test(NAME deepseek_plovl01_test
  SOURCES test_deepseek_plovl01.cpp
  LIBS ingine_model_deepseek_host ingine_serve ingine_engine ingine_core httplib::httplib nlohmann_json::nlohmann_json
  LABELS deepseek serve cpu
  TIMEOUT 180)

ingine_add_test(NAME deepseek_2106_agentx_cpu
  SOURCES test_deepseek_2106_agentx_cpu.cpp
  LIBS ingine_model_deepseek_host ingine_engine nlohmann_json::nlohmann_json
  LABELS deepseek cpu
  ORACLE
  TIMEOUT 300)

if(INGINE_BACKEND STREQUAL "CUDA")
  ingine_add_test(NAME deepseek_2106_agentx_gpu
    SOURCES test_deepseek_2106_agentx_gpu.cpp
    LIBS ingine_model_deepseek_cuda ingine_model_deepseek_host ingine_engine ingine_core CUDA::cudart nlohmann_json::nlohmann_json
    LABELS deepseek
    GPU
    ORACLE
    TIMEOUT 900)
endif()
