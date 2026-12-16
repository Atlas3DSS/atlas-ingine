# ingine_serve: the OpenAI-compatible HTTP server (cpp-httplib, SSE) over the scheduler. CUDA-free.
add_library(ingine_serve STATIC
  anthropic.cpp
  auto_scale_router.cpp
  chat_server.cpp
  cli.cpp
  deictic_frame_stack.cpp
  dropin_pack.cpp
  http_transport.cpp
  lfg_bestfit.cpp
  openai.cpp
  tandem_array.cpp
  verified_ledger_bridge.cpp
)
ingine_internal_includes(ingine_serve)
target_link_libraries(ingine_serve
  PUBLIC ingine_engine ingine_text ingine_image ingine_eg2_cpu httplib::httplib nlohmann_json::nlohmann_json spdlog::spdlog Threads::Threads)
