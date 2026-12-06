// End-to-end CPU tests for WP-6 Tri-State Runtime Policy (Auto | ForceOn | ForceOff),
// strict 5-level precedence, #1339 zero-throwaway wall, fail-loud ForceOn (HTTP 400),
// bit-exact ForceOff 0-diff bypass, CSRF 403 on POST /v1/policy, and live ChatServer loop guard.
#include "engine/fake_generator.h"
#include "ingine/loop_detector.h"
#include "ingine/runtime_policy.h"
#include "serve/chat_server.h"
#include "text/chat.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using Json = nlohmann::ordered_json;
using ingine::engine::FakeGenerator;
using ingine::model::LoopAction;
using ingine::model::PolicyCapabilities;
using ingine::model::PolicyFeature;
using ingine::model::PolicyLayer;
using ingine::model::PolicyMode;
using ingine::model::PolicySource;
using ingine::model::ZeroThrowawayMetrics;
using ingine::serve::ChatServer;
using ingine::serve::ServerOptions;
using ingine::text::ChatFormat;

int g_failures = 0;

#define CHECK(cond)                                                               \
  do {                                                                            \
    if (!(cond)) {                                                                \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                               \
      throw std::runtime_error("check failed");                                   \
    }                                                                             \
  } while (0)

std::string utf8_from_cp(int cp) {
  std::string out;
  if (cp < 0x80) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
  return out;
}

std::string byte_to_symbol(int b) {
  static const auto map = [] {
    std::array<int, 256> m{};
    int next = 256;
    for (int i = 0; i < 256; ++i) {
      const bool vis = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || (i >= 174 && i <= 255);
      m[static_cast<std::size_t>(i)] = vis ? i : next++;
    }
    return m;
  }();
  return utf8_from_cp(map[static_cast<std::size_t>(b)]);
}

struct TempDirGuard {
  std::filesystem::path dir;
  explicit TempDirGuard(std::string_view prefix) {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    dir = std::filesystem::temp_directory_path() / (std::string(prefix) + "_" + std::to_string(stamp));
    std::filesystem::create_directories(dir);
  }
  ~TempDirGuard() {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }
};

constexpr std::string_view kQwen2Regex =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+"
    "|\\p{N}"
    "| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*"
    "|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

void write_minimal_qwen_fixture(const std::filesystem::path& dir) {
  nlohmann::json vocab = nlohmann::json::object();
  int next_id = 0;
  for (int b = 0; b < 256; ++b) vocab[byte_to_symbol(b)] = next_id++;
  const std::vector<std::pair<std::string, bool>> specials = {
      {"<|endoftext|>", true}, {"<|im_start|>", true}, {"<|im_end|>", true},
      {"<think>", false},      {"</think>", false},    {"<tool_call>", false},
      {"</tool_call>", false},
  };
  nlohmann::json added = nlohmann::json::array();
  for (const auto& [content, is_sp] : specials) {
    added.push_back({{"id", next_id++},
                     {"content", content},
                     {"special", is_sp},
                     {"single_word", false},
                     {"lstrip", false},
                     {"rstrip", false},
                     {"normalized", false}});
  }
  nlohmann::json root = {
      {"version", "1.0"},
      {"normalizer", nullptr},
      {"pre_tokenizer",
       {{"type", "Sequence"},
        {"pretokenizers",
         nlohmann::json::array(
             {{{"type", "Split"}, {"pattern", {{"Regex", kQwen2Regex}}}, {"behavior", "Isolated"}, {"invert", false}},
              {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"trim_offsets", true}, {"use_regex", false}}})}}},
      {"decoder", {{"type", "ByteLevel"}, {"add_prefix_space", true}, {"trim_offsets", true}, {"use_regex", true}}},
      {"added_tokens", added},
      {"model",
       {{"type", "BPE"},
        {"dropout", nullptr},
        {"unk_token", nullptr},
        {"continuing_subword_prefix", nullptr},
        {"end_of_word_suffix", nullptr},
        {"fuse_unk", false},
        {"byte_fallback", false},
        {"ignore_merges", true},
        {"vocab", vocab},
        {"merges", nlohmann::json::array()}}},
  };
  {
    std::ofstream f(dir / "tokenizer.json", std::ios::binary);
    f << root.dump();
  }
  {
    std::ofstream f(dir / "tokenizer_config.json", std::ios::binary);
    f << R"({"eos_token": "<|im_end|>", "bos_token": null, "model_max_length": 4096})";
  }
  {
    std::ofstream f(dir / "chat_template.jinja", std::ios::binary);
    f << "{%- for m in messages -%}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor -%}"
         "{%- if add_generation_prompt -%}<|im_start|>assistant\n"
         "{%- if enable_thinking is defined and enable_thinking is false -%}<think>\n\n</think>\n\n"
         "{%- else -%}<think>\n{%- endif -%}{%- endif -%}";
  }
}

void test_precedence_and_zero_throwaway_wall() {
  PolicyCapabilities caps;
  caps.supports_ngram_draft = true;
  caps.supports_verified_ledger = true;
  caps.supports_ple_overlay = true;
  caps.ple_overlay_loaded = true;
  caps.supports_loop_guard = true;
  caps.supports_kv_fork = true;
  caps.verifiable_request = true;
  caps.ngram_metrics = ZeroThrowawayMetrics{10.0, 10.0, 0.49, false, false};  // 0.49 < 0.50 -> PASS
  caps.ledger_metrics = ZeroThrowawayMetrics{10.0, 10.0, 0.50, false, false}; // 0.50 < 0.50 -> FALSE

  // 1. #1339 zero-throwaway wall exact boundary check.
  CHECK(ingine::model::passes_zero_throwaway_wall(caps.ngram_metrics));
  CHECK(!ingine::model::passes_zero_throwaway_wall(caps.ledger_metrics));
  const auto auto_res = ingine::model::resolve_all_policies(caps, {});
  CHECK(auto_res.enabled(PolicyFeature::LoopGuard));
  CHECK(auto_res.enabled(PolicyFeature::NgramDraft));
  CHECK(!auto_res.enabled(PolicyFeature::VerifiedLedger));
  CHECK(auto_res.enabled(PolicyFeature::PleOverlay));
  CHECK(auto_res.enabled(PolicyFeature::KvFork));

  // 2. Strict 5-level precedence: request_body > http_header > runtime_policy > cli_default > auto.
  for (PolicyFeature f : ingine::model::kAllPolicyFeatures) {
    PolicyLayer cli, rt, hdr, body;
    // Built-in auto
    auto r0 = ingine::model::resolve_feature_policy(f, caps, cli, rt, hdr, body);
    CHECK(r0.source == PolicySource::BuiltInAuto && !r0.human_override);

    // CLI overrides Auto
    cli.slot(f) = PolicyMode::ForceOff;
    auto r1 = ingine::model::resolve_feature_policy(f, caps, cli, rt, hdr, body);
    CHECK(r1.source == PolicySource::CliFlag && r1.requested_policy == PolicyMode::ForceOff && !r1.effective_enabled);

    // /v1/policy overrides CLI
    rt.slot(f) = PolicyMode::ForceOn;
    auto r2 = ingine::model::resolve_feature_policy(f, caps, cli, rt, hdr, body);
    CHECK(r2.source == PolicySource::RuntimePolicy && r2.requested_policy == PolicyMode::ForceOn && r2.effective_enabled);

    // HTTP header overrides /v1/policy
    hdr.slot(f) = PolicyMode::ForceOff;
    auto r3 = ingine::model::resolve_feature_policy(f, caps, cli, rt, hdr, body);
    CHECK(r3.source == PolicySource::HttpHeader && r3.requested_policy == PolicyMode::ForceOff && !r3.effective_enabled);

    // Request body overrides HTTP header (highest precedence!)
    body.slot(f) = PolicyMode::ForceOn;
    auto r4 = ingine::model::resolve_feature_policy(f, caps, cli, rt, hdr, body);
    CHECK(r4.source == PolicySource::RequestBody && r4.requested_policy == PolicyMode::ForceOn && r4.effective_enabled);
  }

  // 3. Fail-loud ForceOn on unsupported capability throws std::invalid_argument (zero silent fallback).
  PolicyCapabilities limited;
  limited.supports_ple_overlay = false;
  limited.supports_kv_fork = false;
  limited.model_family = "qwen4exp";
  PolicyLayer force_kv;
  force_kv.kv_fork = PolicyMode::ForceOn;
  bool threw = false;
  try {
    (void)ingine::model::resolve_feature_policy(PolicyFeature::KvFork, limited, {}, {}, {}, force_kv);
  } catch (const std::invalid_argument& e) {
    threw = std::string(e.what()).find("kv_fork") != std::string::npos;
  }
  CHECK(threw);

  // 4. Fail-loud ForceOn on ple_overlay when backend supports PLE overlays but NO overlay is loaded!
  PolicyCapabilities unloaded_ple;
  unloaded_ple.supports_ple_overlay = true;
  unloaded_ple.ple_overlay_loaded = false;
  unloaded_ple.model_family = "qwen4exp";
  PolicyLayer force_ple;
  force_ple.ple_overlay = PolicyMode::ForceOn;
  bool threw_unloaded = false;
  try {
    (void)ingine::model::resolve_feature_policy(PolicyFeature::PleOverlay, unloaded_ple, {}, {}, {}, force_ple);
  } catch (const std::invalid_argument& e) {
    threw_unloaded = std::string(e.what()).find("ple_overlay") != std::string::npos;
  }
  CHECK(threw_unloaded);

  // Once loaded, ForceOn succeeds cleanly and ForceOff guarantees 0-diff bypass.
  unloaded_ple.ple_overlay_loaded = true;
  const auto ple_on =
      ingine::model::resolve_feature_policy(PolicyFeature::PleOverlay, unloaded_ple, {}, {}, {}, force_ple);
  CHECK(ple_on.effective_enabled && ple_on.effective_mode == "forced_on");
  PolicyLayer off_ple;
  off_ple.ple_overlay = PolicyMode::ForceOff;
  const auto ple_off =
      ingine::model::resolve_feature_policy(PolicyFeature::PleOverlay, unloaded_ple, {}, {}, {}, off_ple);
  CHECK(!ple_off.effective_enabled && ple_off.effective_mode == "forced_off");

  std::printf("PASS test_precedence_and_zero_throwaway_wall\n");
}

void test_http_policy_endpoint_and_live_loop_guard() {
  TempDirGuard tmp("ingine_policy_http");
  write_minimal_qwen_fixture(tmp.dir);
  ChatFormat fmt = ChatFormat::load(tmp.dir);

  // Build a FakeGenerator responder driven by user message keyword:
  //   "LOOP"      -> emits exact repeating cycle "ABCD" x 12 + <|im_end|>
  //   "TOOLLOOP"  -> emits two consecutive identical canonical tool calls with reordered keys
  //   "TOOLOK"    -> emits two distinct tool calls
  //   "MULTITURN" -> emits one tool call matching prior history
  const std::string raw_loop_text = "ABCDABCDABCDABCDABCDABCDABCDABCDABCDABCDABCDABCD";
  auto responder = [&](std::span<const std::int32_t> prompt_ids) -> FakeGenerator::Output {
    const std::string p = fmt.tokenizer().decode(prompt_ids);
    if (p.find("TOOLLOOP") != std::string::npos) {
      return std::string(
          "<tool_call>\n<function=read_file>\n<parameter=b>\n2\n</parameter>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>"
          "<tool_call>\n<function=read_file>\n<parameter=a>\n1\n</parameter>\n<parameter=b>\n2\n</parameter>\n</function>\n</tool_call>"
          "<|im_end|>");
    }
    if (p.find("TOOLOK") != std::string::npos) {
      return std::string(
          "<tool_call>\n<function=read_file>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>"
          "<tool_call>\n<function=read_file>\n<parameter=path>\nb.py\n</parameter>\n</function>\n</tool_call>"
          "<|im_end|>");
    }
    if (p.find("MULTITURN") != std::string::npos) {
      return std::string(
          "<tool_call>\n<function=search>\n<parameter=q>\nsame\n</parameter>\n</function>\n</tool_call><|im_end|>");
    }
    if (p.find("LOOP") != std::string::npos) {
      return raw_loop_text + "<|im_end|>";
    }
    return std::string("Hello clean response.<|im_end|>");
  };

  FakeGenerator gen(fmt.tokenizer(), "Qwen3.8-Test-fake", 4096, responder);
  gen.set_model_family("qwen3_5");
  gen.set_supports_ple_overlay(false);  // unsupported -> ForceOn MUST return HTTP 400!
  gen.set_supports_kv_rollback(false);  // unsupported -> ForceOn kv_fork or loop_action=rollback MUST return HTTP 400!
  gen.set_supports_ngram_draft(false);

  // Verify ChatServer constructor fails loud when CLI forces an unsupported capability.
  {
    ServerOptions bad_opts;
    bad_opts.cli_policy_defaults.ple_overlay = PolicyMode::ForceOn;
    bool threw = false;
    try {
      ChatServer bad_srv(gen, fmt, bad_opts);
    } catch (const std::invalid_argument& e) {
      threw = std::string(e.what()).find("ple_overlay") != std::string::npos;
    }
    CHECK(threw);
  }

  ServerOptions opts;
  opts.cli_loop_guard_defaults.action = LoopAction::StopClean;
  ChatServer server(gen, fmt, opts);
  CHECK(server.bind("127.0.0.1", 0));
  server.start();
  httplib::Client cli("127.0.0.1", server.port());

  // 1. GET /v1/policy returns live capabilities & effective modes.
  {
    auto r = cli.Get("/v1/policy");
    CHECK(r && r->status == 200);
    const Json body = Json::parse(r->body);
    CHECK(body["effective"]["loop_guard"]["effective_mode"] == "auto_active");
    CHECK(body["effective"]["ple_overlay"]["supported"] == false);
    CHECK(body["capabilities"]["kv_fork"] == false);
  }

  // 2. CSRF fail-closed guard on POST /v1/policy -> HTTP 403.
  {
    httplib::Headers hdrs = {{"Origin", "https://attacker.example"}};
    auto r = cli.Post("/v1/policy", hdrs, R"({"loop_guard":"off"})", "application/json");
    CHECK(r && r->status == 403);
  }

  // 3. Fail-loud ForceOn on unsupported capability -> HTTP 400 and runtime state remains untouched!
  {
    auto r1 = cli.Post("/v1/policy", R"({"ple_overlay":"force_on"})", "application/json");
    CHECK(r1 && r1->status == 400);
    CHECK(r1->body.find("ple_overlay") != std::string::npos);

    auto r2 = cli.Post("/v1/policy", R"({"kv_fork":"on"})", "application/json");
    CHECK(r2 && r2->status == 400);

    auto r3 = cli.Post("/v1/policy", R"({"loop_action":"rollback"})", "application/json");
    CHECK(r3 && r3->status == 400);

    auto r_chk = cli.Get("/v1/policy");
    CHECK(r_chk && r_chk->status == 200);
    const Json b = Json::parse(r_chk->body);
    CHECK(b["effective"]["loop_guard"]["effective_mode"] == "auto_active");
    CHECK(b["loop_guard_config"]["action"] == "stop");
  }

  // 4. Live Layer-1 Exact Loop Stop vs ForceOff 0-Diff Bypass!
  {
    const std::string req_auto =
        Json{{"model", "test"},
             {"enable_thinking", false},
             {"messages", Json::array({{{"role", "user"}, {"content", "LOOP"}}})},
             {"max_tokens", 128}}
            .dump();
    auto r_auto = cli.Post("/v1/chat/completions", req_auto, "application/json");
    CHECK(r_auto && r_auto->status == 200);
    CHECK(r_auto->get_header_value("X-Ingine-Loop-Guard") == "auto_active");
    const Json b_auto = Json::parse(r_auto->body);
    CHECK(b_auto["choices"][0]["finish_reason"] == "loop_detected");
    CHECK(b_auto.contains("atlas_loop_event"));
    CHECK(b_auto["atlas_loop_event"]["layer"] == "token_period");
    CHECK(b_auto["atlas_loop_event"]["period"] == 4);
    CHECK(b_auto["atlas_loop_event"]["repeats"] == 5);
    CHECK(b_auto["choices"][0]["message"]["content"].get<std::string>().size() < raw_loop_text.size());

    // ForceOff via request body guarantees bit-exact 0-diff output!
    const std::string req_off =
        Json{{"model", "test"},
             {"enable_thinking", false},
             {"atlas_loop_guard", "off"},
             {"messages", Json::array({{{"role", "user"}, {"content", "LOOP"}}})},
             {"max_tokens", 128}}
            .dump();
    auto r_off = cli.Post("/v1/chat/completions", req_off, "application/json");
    CHECK(r_off && r_off->status == 200);
    CHECK(r_off->get_header_value("X-Ingine-Loop-Guard") == "forced_off");
    CHECK(r_off->get_header_value("X-Ingine-Loop-Guard-Source") == "request_body");
    CHECK(r_off->get_header_value("X-Ingine-Loop-Events") == "0");
    CHECK(r_off->get_header_value("X-Ingine-Policy-Override") == "true");
    const Json b_off = Json::parse(r_off->body);
    CHECK(b_off["choices"][0]["finish_reason"] == "stop");
    CHECK(!b_off.contains("atlas_loop_event"));
    CHECK(b_off["choices"][0]["message"]["content"] == raw_loop_text);
  }

  // 5. Live HTTP Precedence: /v1/policy=off < X-Ingine-Loop-Guard=on < body atlas_loop_guard=off!
  {
    auto rp = cli.Post("/v1/policy", R"({"loop_guard":"force_off"})", "application/json");
    CHECK(rp && rp->status == 200);

    const std::string req_base =
        Json{{"model", "test"}, {"enable_thinking", false}, {"messages", Json::array({{{"role", "user"}, {"content", "hello"}}})}}.dump();
    auto r_rt = cli.Post("/v1/chat/completions", req_base, "application/json");
    CHECK(r_rt && r_rt->status == 200);
    CHECK(r_rt->get_header_value("X-Ingine-Loop-Guard") == "forced_off");
    CHECK(r_rt->get_header_value("X-Ingine-Loop-Guard-Source") == "runtime_policy");

    httplib::Headers hdr_on = {{"X-Ingine-Loop-Guard", "on"}};
    auto r_hdr = cli.Post("/v1/chat/completions", hdr_on, req_base, "application/json");
    CHECK(r_hdr && r_hdr->status == 200);
    CHECK(r_hdr->get_header_value("X-Ingine-Loop-Guard") == "forced_on");
    CHECK(r_hdr->get_header_value("X-Ingine-Loop-Guard-Source") == "http_header");

    const std::string req_body_off =
        Json{{"model", "test"},
             {"enable_thinking", false},
             {"atlas_loop_guard", "off"},
             {"messages", Json::array({{{"role", "user"}, {"content", "hello"}}})}}
            .dump();
    auto r_body = cli.Post("/v1/chat/completions", hdr_on, req_body_off, "application/json");
    CHECK(r_body && r_body->status == 200);
    CHECK(r_body->get_header_value("X-Ingine-Loop-Guard") == "forced_off");
    CHECK(r_body->get_header_value("X-Ingine-Loop-Guard-Source") == "request_body");

    // Reset runtime overrides back to Auto.
    auto r_rst = cli.Post("/v1/policy", R"({"reset":true})", "application/json");
    CHECK(r_rst && r_rst->status == 200);
  }

  // 6. Per-request fail-loud ForceOn via header and JSON body -> HTTP 400!
  {
    httplib::Headers hdr_bad = {{"X-Ingine-Ple-Overlay", "force_on"}};
    const std::string req_base =
        Json{{"model", "test"}, {"enable_thinking", false}, {"messages", Json::array({{{"role", "user"}, {"content", "hello"}}})}}.dump();
    auto r_bad1 = cli.Post("/v1/chat/completions", hdr_bad, req_base, "application/json");
    CHECK(r_bad1 && r_bad1->status == 400);

    const std::string req_bad2 =
        Json{{"model", "test"},
             {"enable_thinking", false},
             {"atlas_policy", {{"ngram_draft", "on"}}},
             {"messages", Json::array({{{"role", "user"}, {"content", "hello"}}})}}
            .dump();
    auto r_bad2 = cli.Post("/v1/chat/completions", req_bad2, "application/json");
    CHECK(r_bad2 && r_bad2->status == 400);
  }

  // 7. Layer-2 Tool-Call Cycle (Non-Streaming + Streaming SSE + Multi-Turn) & Distinct Calls OK!
  {
    const std::string req_tl =
        Json{{"model", "test"}, {"enable_thinking", false}, {"messages", Json::array({{{"role", "user"}, {"content", "TOOLLOOP"}}})}}.dump();
    auto r_tl = cli.Post("/v1/chat/completions", req_tl, "application/json");
    CHECK(r_tl && r_tl->status == 200);
    const Json b_tl = Json::parse(r_tl->body);
    CHECK(b_tl["choices"][0]["finish_reason"] == "tool_loop_detected");
    CHECK(b_tl["atlas_loop_event"]["layer"] == "tool_cycle");
    CHECK(b_tl["atlas_loop_event"]["tool_name"] == "read_file");

    // Streaming SSE reports tool_loop_detected + atlas_loop_event!
    const std::string req_tl_sse =
        Json{{"model", "test"},
             {"enable_thinking", false},
             {"stream", true},
             {"messages", Json::array({{{"role", "user"}, {"content", "TOOLLOOP"}}})}}
            .dump();
    auto r_sse = cli.Post("/v1/chat/completions", req_tl_sse, "application/json");
    CHECK(r_sse && r_sse->status == 200);
    CHECK(r_sse->body.find("tool_loop_detected") != std::string::npos);
    CHECK(r_sse->body.find("atlas_loop_event") != std::string::npos);

    // Distinct tool calls succeed normally with finish_reason == "tool_calls"!
    const std::string req_ok =
        Json{{"model", "test"}, {"enable_thinking", false}, {"messages", Json::array({{{"role", "user"}, {"content", "TOOLOK"}}})}}.dump();
    auto r_ok = cli.Post("/v1/chat/completions", req_ok, "application/json");
    CHECK(r_ok && r_ok->status == 200);
    const Json b_ok = Json::parse(r_ok->body);
    CHECK(b_ok["choices"][0]["finish_reason"] == "tool_calls");

    // Multi-turn identical (call, result) x2 in messages[] + 3rd call -> tool_loop_detected!
    const std::string req_mt =
        Json{{"model", "test"},
             {"enable_thinking", false},
             {"messages",
              Json::array({
                  {{"role", "user"}, {"content", "MULTITURN"}},
                  {{"role", "assistant"},
                   {"content", ""},
                   {"tool_calls",
                    Json::array({{{"id", "c1"},
                                  {"type", "function"},
                                  {"function", {{"name", "search"}, {"arguments", R"({"q":"same"})"}}}}})}},
                  {{"role", "tool"}, {"tool_call_id", "c1"}, {"content", "empty"}},
                  {{"role", "assistant"},
                   {"content", ""},
                   {"tool_calls",
                    Json::array({{{"id", "c2"},
                                  {"type", "function"},
                                  {"function", {{"name", "search"}, {"arguments", R"({"q":"same"})"}}}}})}},
                  {{"role", "tool"}, {"tool_call_id", "c2"}, {"content", "empty"}},
              })}}
            .dump();
    auto r_mt = cli.Post("/v1/chat/completions", req_mt, "application/json");
    CHECK(r_mt && r_mt->status == 200);
    const Json b_mt = Json::parse(r_mt->body);
    CHECK(b_mt["choices"][0]["finish_reason"] == "tool_loop_detected");
    CHECK(b_mt["atlas_loop_event"]["repeats"] == 3);
  }

  // 8. BanToken action breaks loop by substituting escape token instead of repeating blindly!
  {
    const std::string req_ban =
        Json{{"model", "test"},
             {"enable_thinking", false},
             {"atlas_loop_guard", {{"mode", "on"}, {"action", "ban"}}},
             {"messages", Json::array({{{"role", "user"}, {"content", "LOOP"}}})},
             {"max_tokens", 128}}
            .dump();
    auto r_ban = cli.Post("/v1/chat/completions", req_ban, "application/json");
    CHECK(r_ban && r_ban->status == 200);
    const Json b_ban = Json::parse(r_ban->body);
    CHECK(b_ban["choices"][0]["message"]["content"] != raw_loop_text);
    CHECK(r_ban->get_header_value("X-Ingine-Loop-Action") == "ban");
  }

  // 9. GET /stats and GET /health expose live aggregate loop_guard & policy snapshots!
  {
    auto r_st = cli.Get("/stats");
    CHECK(r_st && r_st->status == 200);
    const Json st = Json::parse(r_st->body);
    CHECK(st["loop_guard"]["on"] == true);
    CHECK(st["loop_guard"]["detected"].get<int>() >= 3);
    CHECK(st["loop_guard"]["tool_blocked"].get<int>() >= 3);
    CHECK(st["policy"]["effective"]["loop_guard"]["effective_mode"] == "auto_active");

    auto r_h = cli.Get("/health");
    CHECK(r_h && r_h->status == 200);
    const Json h = Json::parse(r_h->body);
    CHECK(h["loop_guard"]["on"] == true);
    CHECK(h.contains("policy"));
  }

  server.stop();
  std::printf("PASS test_http_policy_endpoint_and_live_loop_guard\n");
}

void test_execution_bypass_ngram_and_ple_overlay() {
  TempDirGuard tmp("ingine_policy_exec_bypass");
  write_minimal_qwen_fixture(tmp.dir);
  ChatFormat fmt = ChatFormat::load(tmp.dir);

  auto responder = [&](std::span<const std::int32_t>) -> FakeGenerator::Output {
    return std::string("Execution policy check.<|im_end|>");
  };

  FakeGenerator gen(fmt.tokenizer(), "Qwen4Exp-Test-fake", 4096, responder);
  gen.set_model_family("qwen4exp");
  gen.set_supports_ngram_draft(true);
  gen.set_supports_ple_overlay(true, /*active=*/false);  // supported, NOT loaded yet!
  gen.set_supports_kv_rollback(false);

  ServerOptions opts;
  ChatServer server(gen, fmt, opts);
  CHECK(server.bind("127.0.0.1", 0));
  server.start();
  httplib::Client cli("127.0.0.1", server.port());

  // 1. ple_overlay=force_on while supports_ple_overlay=true && ple_overlay_loaded=false MUST fail loud (HTTP 400)!
  {
    auto r_pol = cli.Post("/v1/policy", R"({"ple_overlay":"force_on"})", "application/json");
    CHECK(r_pol && r_pol->status == 400);
    CHECK(r_pol->body.find("ple_overlay") != std::string::npos);

    const std::string req_ple =
        Json{{"model", "test"},
             {"enable_thinking", false},
             {"policy", {{"ple_overlay", "force_on"}}},
             {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
             {"max_tokens", 16}}
            .dump();
    auto r_chat = cli.Post("/v1/chat/completions", req_ple, "application/json");
    CHECK(r_chat && r_chat->status == 400);
    CHECK(r_chat->body.find("ple_overlay") != std::string::npos);
  }

  // 2. ngram_draft=force_off actually disables drafter execution (0 calls), while force_on invokes it!
  {
    gen.reset_policy_call_counters();
    const std::string req_off =
        Json{{"model", "test"},
             {"enable_thinking", false},
             {"policy", {{"ngram_draft", "force_off"}}},
             {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
             {"max_tokens", 16}}
            .dump();
    auto r_off = cli.Post("/v1/chat/completions", req_off, "application/json");
    CHECK(r_off && r_off->status == 200);
    CHECK(r_off->get_header_value("X-Ingine-Ngram-Policy") == "forced_off");
    CHECK(r_off->get_header_value("X-Ingine-Ngram-Active") == "false");
    CHECK(gen.ngram_draft_calls() == 0u);

    const std::string req_on =
        Json{{"model", "test"},
             {"enable_thinking", false},
             {"policy", {{"ngram_draft", "force_on"}}},
             {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
             {"max_tokens", 16}}
            .dump();
    auto r_on = cli.Post("/v1/chat/completions", req_on, "application/json");
    CHECK(r_on && r_on->status == 200);
    CHECK(r_on->get_header_value("X-Ingine-Ngram-Policy") == "forced_on");
    CHECK(r_on->get_header_value("X-Ingine-Ngram-Active") == "true");
    CHECK(gen.ngram_draft_calls() == 1u);
  }

  // 3. Once PLE overlay is loaded, ple_overlay=force_off bypasses PLE execution (0 calls), while force_on invokes it!
  {
    gen.set_supports_ple_overlay(true, /*active=*/true);
    gen.reset_policy_call_counters();

    const std::string req_ple_off =
        Json{{"model", "test"},
             {"enable_thinking", false},
             {"policy", {{"ple_overlay", "force_off"}}},
             {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
             {"max_tokens", 16}}
            .dump();
    auto r_off = cli.Post("/v1/chat/completions", req_ple_off, "application/json");
    CHECK(r_off && r_off->status == 200);
    CHECK(gen.ple_overlay_calls() == 0u);

    const std::string req_ple_on =
        Json{{"model", "test"},
             {"enable_thinking", false},
             {"policy", {{"ple_overlay", "force_on"}}},
             {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
             {"max_tokens", 16}}
            .dump();
    auto r_on = cli.Post("/v1/chat/completions", req_ple_on, "application/json");
    CHECK(r_on && r_on->status == 200);
    CHECK(gen.ple_overlay_calls() == 1u);
  }

  server.stop();
  std::printf("PASS test_execution_bypass_ngram_and_ple_overlay\n");
}

void test_delete_ple_overlay_clears_cli_force_on_without_500() {
  TempDirGuard tmp("ingine_policy_del_ple");
  write_minimal_qwen_fixture(tmp.dir);
  ChatFormat fmt = ChatFormat::load(tmp.dir);

  FakeGenerator gen(fmt.tokenizer(), "Qwen4Exp-Test-fake", 4096);
  gen.set_model_family("qwen4exp");
  gen.set_supports_ple_overlay(true, /*active=*/true);

  ServerOptions opts;
  opts.cli_policy_defaults.ple_overlay = PolicyMode::ForceOn;
  ChatServer server(gen, fmt, opts);
  CHECK(server.bind("127.0.0.1", 0));
  server.start();
  httplib::Client cli("127.0.0.1", server.port());

  auto r_pre = cli.Get("/v1/policy");
  CHECK(r_pre && r_pre->status == 200);
  CHECK(Json::parse(r_pre->body)["effective"]["ple_overlay"]["effective_mode"] == "forced_on");

  auto r_del = cli.Delete("/v1/ple-overlay");
  CHECK(r_del && r_del->status == 200);

  auto r_h = cli.Get("/health");
  CHECK(r_h && r_h->status == 200);
  auto r_s = cli.Get("/stats");
  CHECK(r_s && r_s->status == 200);
  auto r_p = cli.Get("/v1/policy");
  CHECK(r_p && r_p->status == 200);
  const Json pj = Json::parse(r_p->body);
  CHECK(pj["capabilities"]["ple_overlay_loaded"] == false);
  CHECK(pj["cli_defaults"]["ple_overlay"].is_null());
  CHECK(pj["effective"]["ple_overlay"]["effective_mode"] == "auto_idle");

  auto r_rst = cli.Post("/v1/policy", R"({"reset":true})", "application/json");
  CHECK(r_rst && r_rst->status == 200);
  auto r_bad = cli.Post("/v1/policy", R"({"ple_overlay":"force_on"})", "application/json");
  CHECK(r_bad && r_bad->status == 400);

  server.stop();
  std::printf("PASS test_delete_ple_overlay_clears_cli_force_on_without_500\n");
}

}  // namespace

int main() {
  try {
    test_precedence_and_zero_throwaway_wall();
    test_http_policy_endpoint_and_live_loop_guard();
    test_execution_bypass_ngram_and_ple_overlay();
    test_delete_ple_overlay_clears_cli_force_on_without_500();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAILED: %s\n", e.what());
    return 1;
  }
  if (g_failures > 0) return 1;
  std::printf("ALL runtime_policy tests PASSED\n");
  return 0;
}
