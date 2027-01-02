ingine_add_test(
  NAME backend_model_contract
  SOURCES test_model_backend.cpp
  LIBS ingine_qwen38_cpu ingine_engine nlohmann_json::nlohmann_json
  LABELS backend cpu
)

ingine_add_test(
  NAME qwen38_manifest
  SOURCES test_qwen38_manifest.cpp
  LIBS ingine_qwen38_cpu ingine_engine nlohmann_json::nlohmann_json
  LABELS backend qwen38 cpu
)

ingine_add_test(
  NAME qwen38_parked_cache_cpu
  SOURCES test_qwen38_parked_cache_cpu.cpp
  LIBS ingine_qwen38_cpu ingine_engine
  LABELS backend qwen38 cpu
)

ingine_add_test(
  NAME qwen38_text
  SOURCES test_qwen38_text.cpp
  LIBS ingine_qwen38_cpu ingine_text nlohmann_json::nlohmann_json
  LABELS backend qwen38 cpu
)

ingine_add_test(
  NAME qwen38_cpu_ops
  SOURCES test_qwen38_cpu_ops.cpp
  LIBS ingine_qwen38_cpu
  LABELS backend qwen38 cpu
  ORACLE
)

ingine_add_test(
  NAME qwen4exp_phase0
  SOURCES test_qwen4exp_phase0.cpp
  LIBS ingine_qwen4exp_cpu ingine_engine
  LABELS backend qwen4exp cpu
  ORACLE
  TIMEOUT 180
)

if(INGINE_BUILD_LEGACY_EVALS)
  add_executable(qwen4exp_oracle_dump qwen4exp_oracle_dump.cpp)
  ingine_internal_includes(qwen4exp_oracle_dump)
  target_link_libraries(qwen4exp_oracle_dump PRIVATE ingine_qwen4exp_cpu ingine_engine nlohmann_json::nlohmann_json)
  target_compile_options(qwen4exp_oracle_dump PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${INGINE_ORACLE_FLAGS}>)
endif()

if(INGINE_BACKEND STREQUAL "CUDA")
  ingine_add_test(
    NAME qwen4exp_cuda_ops
    SOURCES test_qwen4exp_cuda_ops.cpp
    LIBS ingine_qwen4exp_cuda ingine_qwen4exp_cpu ingine_core CUDA::cudart
    LABELS backend qwen4exp gpu
    GPU
    ORACLE
    TIMEOUT 180
  )

  ingine_add_test(
    NAME qwen4exp_gpu_e2e
    SOURCES test_qwen4exp_gpu_e2e.cpp
    LIBS ingine_model ingine_qwen4exp_cuda ingine_qwen4exp_cpu ingine_core CUDA::cudart
    LABELS backend qwen4exp gpu
    GPU
    ORACLE
    TIMEOUT 300
  )

  if(INGINE_BUILD_LEGACY_EVALS)
    add_executable(eval_thermal_kv_qwen4exp eval_thermal_kv_qwen4exp.cpp)
    ingine_internal_includes(eval_thermal_kv_qwen4exp)
    target_link_libraries(eval_thermal_kv_qwen4exp PRIVATE ingine_qwen4exp_cuda ingine_qwen4exp_cpu ingine_core ingine_text nlohmann_json::nlohmann_json CUDA::cudart CUDA::cublasLt)
  endif()
endif()

ingine_add_test(
  NAME backend_multifamily_tokenizer
  SOURCES test_multifamily_tokenizer.cpp
  LIBS ingine_text nlohmann_json::nlohmann_json
  LABELS backend text cpu
)

ingine_add_test(
  NAME qwen38_phase1a_cpu_prep
  SOURCES test_qwen38_phase1a_cpu_prep.cpp
  LIBS ingine_qwen38_cpu ingine_engine nlohmann_json::nlohmann_json
  LABELS backend qwen38 cpu
  ORACLE
)

ingine_add_test(
  NAME qwen38_phase1b_cpu_prep
  SOURCES test_qwen38_phase1b_cpu_prep.cpp
  LIBS ingine_qwen38_cpu ingine_engine nlohmann_json::nlohmann_json
  LABELS backend qwen38 cpu
)

if(INGINE_BACKEND STREQUAL "CUDA")
  ingine_add_test(
    NAME qwen38_gpu_gate1
    SOURCES test_qwen38_gpu_gate1.cpp
    LIBS ingine_qwen38_cuda ingine_qwen38_cpu ingine_core nlohmann_json::nlohmann_json
    LABELS backend qwen38 phase1a
    GPU
    ORACLE
    TIMEOUT 600
  )

  ingine_add_test(
    NAME qwen38_gpu_gate2
    SOURCES test_qwen38_gpu_gate2.cpp
    LIBS ingine_qwen38_cuda ingine_qwen38_cpu ingine_core nlohmann_json::nlohmann_json
    LABELS backend qwen38 phase1b
    GPU
    ORACLE
    TIMEOUT 900
  )
endif()

ingine_add_test(
  NAME qwen38_phase1c_cpu_prep
  SOURCES test_qwen38_phase1c_cpu_prep.cpp
  LIBS ingine_qwen38_cpu ingine_engine nlohmann_json::nlohmann_json
  LABELS backend qwen38 cpu
)

ingine_add_test(
  NAME qwen38_gate4_dispatch
  SOURCES test_qwen38_gate4_dispatch.cpp
  LIBS ingine_qwen38_cpu ingine_serve ingine_engine ingine_text nlohmann_json::nlohmann_json
  LABELS backend qwen38 serve cpu
  TIMEOUT 120
)

if(INGINE_BACKEND STREQUAL "CUDA")
  ingine_add_test(
    NAME qwen38_gpu_gate3
    SOURCES test_qwen38_gpu_gate3.cpp
    LIBS ingine_qwen38_cuda ingine_qwen38_cpu ingine_core nlohmann_json::nlohmann_json
    LABELS backend qwen38 phase1c
    GPU
    ORACLE
    TIMEOUT 600
  )

  ingine_add_test(
    NAME qwen38_gpu_883_bench
    SOURCES test_qwen38_gpu_883_bench.cpp
    LIBS ingine_qwen38_cuda ingine_qwen38_cpu ingine_core ingine_text nlohmann_json::nlohmann_json
    LABELS backend qwen38
    GPU
    TIMEOUT 600
  )

  ingine_add_test(
    NAME qwen38_phase2_gpu
    SOURCES test_qwen38_phase2_gpu.cpp
    LIBS ingine_qwen38_cuda ingine_qwen38_cpu ingine_core ingine_engine nlohmann_json::nlohmann_json
    LABELS backend qwen38 phase2
    GPU
    TIMEOUT 300
  )

  if(INGINE_BUILD_LEGACY_EVALS)
    add_executable(qwen38_elastic_eval test_qwen38_elastic_eval.cpp)
    ingine_internal_includes(qwen38_elastic_eval)
    target_link_libraries(qwen38_elastic_eval PRIVATE ingine_qwen38_cuda ingine_qwen38_cpu ingine_core ingine_text nlohmann_json::nlohmann_json)

    ingine_add_test(
      NAME qwen38_phase1_alpha_a6_cuda
      SOURCES test_phase1_alpha_a6_qwen35_cuda.cpp
      LIBS ingine_qwen38_cuda ingine_qwen38_cpu ingine_core ingine_text nlohmann_json::nlohmann_json CUDA::cudart
      LABELS backend qwen38 phase1_alpha
      GPU
      MODEL
      TIMEOUT 600
    )

    ingine_add_test(
      NAME qwen38_phase1_alpha_a8_cuda
      SOURCES test_phase1_alpha_a8_kvarn_cuda.cpp
      LIBS ingine_qwen38_cuda ingine_qwen38_cpu ingine_core ingine_text nlohmann_json::nlohmann_json CUDA::cudart
      LABELS backend qwen38 phase1_alpha
      GPU
      MODEL
      TIMEOUT 600
    )
  endif()

  ingine_add_test(
    NAME qwen38_phase1_alpha_a9_cuda
    SOURCES test_phase1_alpha_a9_compact_vram_cuda.cpp
    LIBS ingine_qwen38_cuda ingine_qwen38_cpu ingine_core ingine_text nlohmann_json::nlohmann_json CUDA::cudart
    LABELS backend qwen38 phase1_alpha
    GPU
    MODEL
    TIMEOUT 600
  )
endif()

ingine_add_test(
  NAME muse_glimmer_cpu
  SOURCES test_muse_glimmer_cpu.cpp
  LIBS ingine_muse_glimmer_cpu ingine_engine ingine_text nlohmann_json::nlohmann_json
  LABELS backend muse_glimmer cpu
  ORACLE
)

if(INGINE_BACKEND STREQUAL "CUDA")
  ingine_add_test(
    NAME muse_glimmer_gpu
    SOURCES test_muse_glimmer_gpu.cpp
    LIBS ingine_muse_glimmer_cuda ingine_muse_glimmer_cpu ingine_core ingine_engine nlohmann_json::nlohmann_json CUDA::cudart
    LABELS backend muse_glimmer gpu
    GPU
    ORACLE
    TIMEOUT 300
  )

  add_executable(eval_muse_glimmer eval_muse_glimmer.cpp)
  ingine_internal_includes(eval_muse_glimmer)
  target_link_libraries(eval_muse_glimmer PRIVATE ingine_muse_glimmer_cuda ingine_muse_glimmer_cpu ingine_core ingine_text ingine_engine nlohmann_json::nlohmann_json CUDA::cudart)
endif()
