# Server tests (CPU only). serve_scheduler: the scheduler with a multi-token-per-round generator.
# serve_server: the HTTP API end to end against FakeGenerator (needs the tokenizer and chat template of
# INGINE_MODEL_DIR, skipped otherwise).
ingine_add_test(NAME serve_scheduler SOURCES test_scheduler.cpp LIBS ingine_engine LABELS serve TIMEOUT 60)
ingine_add_test(NAME serve_elastic_kv_policy SOURCES test_elastic_kv_policy.cpp LIBS ingine_engine LABELS serve TIMEOUT 60)
ingine_add_test(NAME serve_server SOURCES test_server.cpp LIBS ingine_serve LABELS serve TIMEOUT 300)
ingine_add_test(NAME serve_channel_stops_forbid_thinking SOURCES test_channel_stops_forbid_thinking.cpp LIBS ingine_serve LABELS serve TIMEOUT 120)
ingine_add_test(NAME serve_embeddings SOURCES test_embeddings.cpp LIBS ingine_serve LABELS serve TIMEOUT 120)
ingine_add_test(NAME serve_cache_baseline SOURCES test_cache_baseline.cpp LIBS ingine_serve LABELS serve TIMEOUT 300)
ingine_add_test(NAME serve_tandem_array SOURCES test_tandem_array.cpp LIBS ingine_serve LABELS serve TIMEOUT 120)
ingine_add_test(NAME serve_auto_scale_router SOURCES test_auto_scale_router.cpp LIBS ingine_serve LABELS serve TIMEOUT 120)
ingine_add_test(NAME serve_loop_detector SOURCES test_loop_detector.cpp LIBS ingine_serve LABELS serve TIMEOUT 120)
ingine_add_test(NAME serve_runtime_policy SOURCES test_runtime_policy.cpp LIBS ingine_serve LABELS serve TIMEOUT 120)
if(INGINE_BACKEND STREQUAL "CUDA")
  ingine_add_test(NAME serve_gpu_warm_start SOURCES test_gpu_warm_start.cpp LIBS ingine_serve ingine_model CUDA::cudart LABELS serve GPU MODEL TIMEOUT 600)
  ingine_add_test(NAME serve_gpu_embeddings SOURCES test_gpu_embeddings.cpp LIBS ingine_serve ingine_model CUDA::cudart LABELS serve GPU MODEL TIMEOUT 600)
  ingine_add_test(NAME serve_qwen4exp_qsa_widen SOURCES test_qwen4exp_http_widen.cpp LIBS ingine_serve ingine_model ingine_qwen4exp_cuda ingine_qwen4exp_cpu ingine_core CUDA::cudart LABELS serve qwen4exp gpu TIMEOUT 300)
  ingine_add_test(NAME serve_qwen4exp_ple_overlay SOURCES test_qwen4exp_http_ple_overlay.cpp LIBS ingine_serve ingine_model ingine_qwen4exp_cuda ingine_qwen4exp_cpu ingine_core CUDA::cudart LABELS serve qwen4exp gpu TIMEOUT 300)
endif()
