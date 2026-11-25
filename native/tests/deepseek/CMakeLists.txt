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
