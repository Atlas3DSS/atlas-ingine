if(TARGET ingine_model)
  ingine_add_test(NAME model_data SOURCES test_model_data.cpp LIBS ingine_model)
  ingine_add_test(NAME model_paged_experts_cpu SOURCES test_paged_experts_cpu.cpp LIBS nlohmann_json::nlohmann_json)
  ingine_add_test(NAME model_paged_experts_gpu SOURCES test_paged_experts_gpu.cpp LIBS ingine_model ${INGINE_GPU_RUNTIME_TARGET} GPU TIMEOUT 600)
  ingine_add_test(NAME model_thermal_kv_1021_cpu SOURCES test_thermal_kv_1021_cpu.cpp LIBS ingine_model)
  ingine_add_test(NAME model_qsa_sidecar_cpu SOURCES test_qsa_sidecar_cpu.cpp LIBS ingine_core nlohmann_json::nlohmann_json)
  if(INGINE_BACKEND STREQUAL "CUDA")
    ingine_add_test(NAME model_qsa_sidecar_gpu SOURCES test_qsa_sidecar_gpu.cpp
                    LIBS ingine_model ingine_qwen38_cuda ingine_text CUDA::cudart nlohmann_json::nlohmann_json GPU TIMEOUT 900)
  endif()
  ingine_add_test(NAME model_tp_p2p SOURCES test_tp_p2p.cpp LIBS ingine_model)
  # one real layer at a time (~1.1 GB of GPU memory)
  ingine_add_test(NAME model_layer SOURCES test_layer.cpp LIBS ingine_model GPU MODEL TIMEOUT 600)
  # the decode runtime (graphs, verify widths, rollback, pipelined steps, device-selected verify) and the Generator's
  # stop/cancel/budget exactness on a synthetic model (< 2 GB of GPU memory)
  ingine_add_test(NAME model_runtime SOURCES test_runtime.cpp LIBS ingine_model GPU TIMEOUT 600)
  # prompt checkpoints with speculative decoding on the full model (~22 GB of GPU memory)
  ingine_add_test(NAME model_reuse SOURCES test_reuse.cpp LIBS ingine_model GPU MODEL TIMEOUT 900)
  ingine_add_test(NAME model_dflash2_e2e SOURCES test_dflash2_e2e.cpp LIBS ingine_model ingine_text GPU MODEL TIMEOUT 900)
  ingine_add_test(NAME model_loopcd_e2e SOURCES test_loopcd_e2e.cpp LIBS ingine_model ingine_text GPU MODEL TIMEOUT 900)
  ingine_add_test(NAME model_gpu_elastic_kv_2m SOURCES test_gpu_elastic_kv_2m.cpp LIBS ingine_model ingine_text nlohmann_json::nlohmann_json GPU MODEL TIMEOUT 900)
  # Arm3 elastic tuning in the generator: Tier-3 NVMe spill output equals RAM-only, explicit active window (~20 GB)
  ingine_add_test(NAME model_gpu_elastic_kv_spill SOURCES test_gpu_elastic_kv_spill.cpp LIBS ingine_model ingine_text nlohmann_json::nlohmann_json GPU MODEL TIMEOUT 900)
  # opt-in FP64 log-scaling tau: default-path hash past position 8191, switch on/off, positions past 2^24 (~20 GB)
  ingine_add_test(NAME model_gpu_tau_fp64 SOURCES test_gpu_tau_fp64.cpp LIBS ingine_model GPU MODEL TIMEOUT 900)
  # Stage 3 (#826): verified root-prefix checkpoint, forks, exact-root, byte-capped pinned host-RAM parking,
  # LRU eviction, memory-pressure fallback, and restore-vs-recompute latency crossover
  ingine_add_test(NAME model_cache_stage3 SOURCES test_cache_stage3.cpp LIBS ingine_model ingine_text GPU MODEL TIMEOUT 1200)
  # Gate 1 (#888): Q5_K vs FP8 microbench, bidirectional disk checkpoint isolation, real GPU ExpertCache 0-ULP test
  ingine_add_test(NAME model_small_card_888_gate1 SOURCES test_small_card_888_gate1.cpp LIBS ingine_model ingine_text nlohmann_json::nlohmann_json GPU MODEL TIMEOUT 1200)
  if(UNIX AND NOT APPLE)
    # Test-only deterministic synchronization wrappers for Suite 2h-consumed-weight-toctou (mutates private embed_norm
    # immediately after SafetensorsModel::read returns its payload and records actual GPU norm[0] + content_sha256).
    if(INGINE_BACKEND STREQUAL "HIP")
      set(_s3_load_weights_sym
        "_ZN6ingine5model12load_weightsERKNSt10filesystem7__cxx114pathEbP12ihipStream_tRKNS0_13OffloadConfigE")
    else()
      set(_s3_load_weights_sym
        "_ZN6ingine5model12load_weightsERKNSt10filesystem7__cxx114pathEbP11CUstream_stRKNS0_13OffloadConfigE")
    endif()
    target_link_options(model_cache_stage3 PRIVATE
      -Wl,--wrap=_ZNK6ingine16SafetensorsModel4readESt17basic_string_viewIcSt11char_traitsIcEE
      -Wl,--wrap=${_s3_load_weights_sym})
  endif()
  # full-model parity against the Python engine's goldens (tools/goldens_model.py); ~20 GB of GPU memory
  if(TARGET ingine-validate)
    # Skip cleanly when the default Inkling checkpoint or gated original pack is absent.
    set(_validate ingine-validate --default-model-dir ${INGINE_TEST_MODEL_DIR} --golden ${PROJECT_SOURCE_DIR}/tests/golden/model --skip-missing-model --skip-missing-orig)
    add_test(NAME model_parity COMMAND ${_validate})
    # exact greedy continuations only where the goldens have no near ties (long and FP8-cache cases flip at ties)
    set(_greedy_cases --cases kv16_chat,kv16_t300 --min-top1 1)
    add_test(NAME model_parity_generate COMMAND ${_validate} --generate ${_greedy_cases})
    add_test(NAME model_parity_spec COMMAND ${_validate} --generate --spec ${_greedy_cases})
    # long greedy paths of the Generator teacher-forced through a plain width-1 runtime: plain decoding exact;
    # speculative decoding as a rate over the four FP8-cache paths (12,000 tokens): single positions move by
    # several logits between kernel widths (30,000 tokens over all golden cases: 13-14 above 0.5 logits, 3 above
    # 2, in old and new verify kernels alike), a real bug moves most tokens
    add_test(NAME model_path COMMAND ${_validate} --path 1500 --cases abl_kv8_t300)
    add_test(NAME model_path_spec COMMAND ${_validate} --path 3000 --spec --cases abl_kv8 --max-gap-rate 15)
    set_tests_properties(model_parity model_parity_generate model_parity_spec model_path model_path_spec PROPERTIES
      LABELS "gpu;model" RESOURCE_LOCK gpu SKIP_RETURN_CODE 77 TIMEOUT 3600)
  endif()
  # image input on the full model: colours and text of images, prompt caches with images, an image over several
  # prefill chunks (~22 GB of GPU memory)
  if(TARGET ingine_serve AND TARGET ingine_kernels_vision)
    ingine_add_test(NAME model_vision SOURCES test_vision_generate.cpp LIBS ingine_model ingine_serve
                    LABELS vision GPU MODEL TIMEOUT 900)
  endif()
  # Standalone Part 1 (--kv-q4) KL, VRAM, and 64K/128K/245K needle evaluator
  add_executable(eval_kv_q4 eval_kv_q4.cpp)
  target_link_libraries(eval_kv_q4 PRIVATE ingine_model ingine_text nlohmann_json::nlohmann_json)
  target_compile_definitions(eval_kv_q4 PRIVATE INGINE_GOLDEN_DIR="${PROJECT_SOURCE_DIR}/tests/golden")
  # Standalone #829 paired per_pass vs L11/L17 last_full evaluator (VRAM, multi-chunk NLL/KL, >1024 decode, ckpt isolation)
  add_executable(eval_kv_last_full eval_kv_last_full.cpp)
  target_link_libraries(eval_kv_last_full PRIVATE ingine_model ingine_text nlohmann_json::nlohmann_json)
  target_compile_definitions(eval_kv_last_full PRIVATE INGINE_GOLDEN_DIR="${PROJECT_SOURCE_DIR}/tests/golden")
  # Arm3 streaming evaluator of the published 20M-token repro (docs/evidence/long_context_videos). Its retrieval
  # (eval_thermal_kv_1021_retrieval.cpp) is an eval-only copy that is not linked into ingine_model; the CPU test
  # pins it to DeepMetalRamStore::retrieve_top_k_v3 at neutral options.
  find_package(Threads REQUIRED)
  add_executable(eval_thermal_kv_1021 eval_thermal_kv_1021.cpp eval_thermal_kv_1021_retrieval.cpp)
  target_link_libraries(eval_thermal_kv_1021 PRIVATE ingine_model ingine_text nlohmann_json::nlohmann_json Threads::Threads)
  ingine_add_test(NAME model_eval_thermal_kv_1021_retrieval_cpu
                  SOURCES test_eval_thermal_kv_1021_retrieval_cpu.cpp eval_thermal_kv_1021_retrieval.cpp
                  LIBS ingine_model Threads::Threads TIMEOUT 300)
  ingine_add_test(NAME model_thermal_kv_multi_cpu SOURCES test_thermal_kv_multi_cpu.cpp
                  LIBS ingine_model nlohmann_json::nlohmann_json)
  ingine_add_test(NAME model_thermal_kv_100m_overflow_cpu
                  SOURCES test_thermal_kv_100m_overflow_cpu.cpp eval_thermal_kv_1021_retrieval.cpp
                  LIBS ingine_model Threads::Threads TIMEOUT 300)
  # Standalone #1034 Thermal-Sparse Speculative Drafting unit + CUDA parity & speed gate
  add_executable(eval_thermal_spec_1034 eval_thermal_spec_1034.cpp)
  target_link_libraries(eval_thermal_spec_1034 PRIVATE ingine_model ingine_text nlohmann_json::nlohmann_json)
  # Standalone #815 Paged Experts + Next-Layer Pre-Copy + Paper 2 Domain-Warm LMSYS Section 6 benchmark & parity suite
  add_executable(eval_paged_experts_815 eval_paged_experts_815.cpp)
  target_link_libraries(eval_paged_experts_815 PRIVATE ingine_model ingine_text ingine_serve ${INGINE_GPU_RUNTIME_TARGET} nlohmann_json::nlohmann_json)
else()
  ingine_add_test(NAME model_data SOURCES test_model_data.cpp LIBS ingine_core)
  ingine_add_test(NAME model_qsa_sidecar_cpu SOURCES test_qsa_sidecar_cpu.cpp LIBS ingine_core nlohmann_json::nlohmann_json)
  ingine_add_test(NAME model_paged_experts_cpu SOURCES test_paged_experts_cpu.cpp LIBS nlohmann_json::nlohmann_json)
endif()

ingine_add_test(NAME model_validate_case_filter
                SOURCES test_validate_case_filter.cpp
                LIBS nlohmann_json::nlohmann_json)
target_include_directories(model_validate_case_filter PRIVATE ${PROJECT_SOURCE_DIR}/apps/validate)
