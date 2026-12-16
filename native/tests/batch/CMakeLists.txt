# Continuous-batching tests: CPU scheduler, prefix cache, HTTP 64-client server, GPU batched kernels, and full-model parity.
ingine_add_test(NAME batch_scheduler SOURCES test_batch_scheduler.cpp LIBS ingine_engine LABELS batch serve TIMEOUT 60)
ingine_add_test(NAME batch_prefix_cache SOURCES test_batch_prefix_cache.cpp LIBS ingine_core LABELS batch TIMEOUT 60)
ingine_add_test(NAME batch_cow_context_fork SOURCES test_cow_context_fork.cpp LIBS ingine_core LABELS batch TIMEOUT 60)
ingine_add_test(NAME batch_server SOURCES test_batch_server.cpp LIBS ingine_serve LABELS batch serve TIMEOUT 120)
if(INGINE_BACKEND STREQUAL "CUDA" OR INGINE_BACKEND STREQUAL "HIP")
  ingine_add_test(NAME batch_kernels SOURCES test_batch_kernels.cpp LIBS ingine_kernels_batch ingine_kernels_attn ingine_core
                  LABELS batch GPU TIMEOUT 300)
  if(TARGET ingine_model)
    ingine_add_test(NAME batch_parity SOURCES test_batch_parity.cpp LIBS ingine_model ingine_engine ingine_text
                    LABELS batch GPU MODEL TIMEOUT 900)
    ingine_add_test(NAME batch_prefix_parity SOURCES test_batch_prefix_parity.cpp LIBS ingine_model ingine_engine ingine_text
                    LABELS batch GPU MODEL TIMEOUT 900)
    ingine_add_test(NAME batch_spec_parity SOURCES test_batch_spec_parity.cpp LIBS ingine_model ingine_engine ingine_text
                    LABELS batch GPU MODEL TIMEOUT 1200)
    ingine_add_test(NAME batch_gguf_mixed SOURCES test_batch_gguf_mixed.cpp LIBS ingine_model ingine_engine ingine_text
                    LABELS batch GPU MODEL TIMEOUT 600)
    ingine_add_test(NAME batch_cow_gpu_parity SOURCES test_batch_cow_gpu_parity.cpp
                    LIBS ingine_model ingine_engine ingine_text nlohmann_json::nlohmann_json
                    LABELS batch GPU MODEL TIMEOUT 600)
  endif()
endif()
