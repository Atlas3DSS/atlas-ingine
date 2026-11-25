# Pure-host (CPU-only, zero CUDA) implementation and #821 ModelBackend host adapter for DeepSeek-V4.1-Flash (#833).
add_library(ingine_model_deepseek_host STATIC
  config.cpp
  gguf_reader.cpp
  engram.cpp
  tokenizer.cpp
  chat_format.cpp
  scalar_ops.cpp
  backend.cpp
)
ingine_internal_includes(ingine_model_deepseek_host)
target_link_libraries(ingine_model_deepseek_host
  PUBLIC
    ingine_engine
    nlohmann_json::nlohmann_json
    ingine_text
  PRIVATE
    ingine_utf8proc
)
target_compile_features(ingine_model_deepseek_host PUBLIC cxx_std_20)
