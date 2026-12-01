#include "engine/fake_generator.h"
#include "glm5/glm5_chat.h"
#include "serve/chat_server.h"
#include "serve/openai.h"
#include "text/chat.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <array>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

using Json = nlohmann::ordered_json;

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const std::string& msg) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::cerr << "FAIL: " << msg << "\n";
  }
}

std::string utf8_from_cp(std::int32_t cp) {
  std::string out;
  if (cp <= 0x7F) {
    out.push_back(static_cast<char>(cp));
  } else {
    out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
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

std::string make_glm_tokenizer_json() {
  constexpr std::string_view kChatGlm4Regex =
      "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}"
      "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
  nlohmann::json vocab = nlohmann::json::object();
  int next_id = 0;
  for (int b = 0; b < 256; ++b) vocab[byte_to_symbol(b)] = next_id++;
  nlohmann::json added = nlohmann::json::array();
  const std::vector<std::pair<std::string, bool>> specials = {
      {"<|endoftext|>", true}, {"[gMASK]", true},          {"<sop>", true},          {"<|system|>", true},
      {"<|user|>", true},      {"<|assistant|>", true},    {"<|observation|>", true},
      {"<think>", false},      {"</think>", false},        {"<tool_call>", false},   {"</tool_call>", false},
      {"<tool_response>", false}, {"</tool_response>", false},
      {"<arg_key>", false},    {"</arg_key>", false},      {"<arg_value>", false},   {"</arg_value>", false},
  };
  for (const auto& [c, sp] : specials) {
    added.push_back({{"id", next_id++},
                     {"content", c},
                     {"special", sp},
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
             {{{"type", "Split"}, {"pattern", {{"Regex", kChatGlm4Regex}}}, {"behavior", "Isolated"}, {"invert", false}},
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
  return root.dump();
}

std::vector<std::pair<std::string, Json>> parse_anthropic_sse(const std::string& raw) {
  std::vector<std::pair<std::string, Json>> events;
  std::string cur_ev;
  std::size_t pos = 0;
  while (pos < raw.size()) {
    std::size_t nl = raw.find('\n', pos);
    std::string line = (nl == std::string::npos) ? raw.substr(pos) : raw.substr(pos, nl - pos);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    pos = (nl == std::string::npos) ? raw.size() : nl + 1;
    if (line.starts_with("event: ")) cur_ev = line.substr(7);
    else if (line.starts_with("data: ")) events.emplace_back(cur_ev, Json::parse(line.substr(6)));
  }
  return events;
}

}  // namespace

int main() {
  const std::filesystem::path tmp = std::filesystem::temp_directory_path() / "glm5_anthropic_serve_test";
  std::filesystem::remove_all(tmp);
  std::filesystem::create_directories(tmp);
  {
    std::ofstream ofs(tmp / "tokenizer.json");
    ofs << make_glm_tokenizer_json();
  }

  const ingine::text::ChatFormat fmt = ingine::text::ChatFormat::load(tmp);
  check(fmt.kind() == ingine::text::ChatFormatKind::Glm5, "ChatFormat::load detects Glm5 from tokenizer.json");
  check(fmt.content_thinking_id() == *fmt.tokenizer().token_id("<think>"),
        "ChatFormat exposes content_thinking_id == <think> for Glm5");
  {
    const auto sys_pref = fmt.render_system_prefix("You are Claude Code.", ingine::text::ChatOptions{});
    check(sys_pref.root_prefix_tokens > 0 && sys_pref.ids.size() == static_cast<std::size_t>(sys_pref.root_prefix_tokens) &&
              sys_pref.text.find("You are Claude Code.") != std::string::npos &&
              sys_pref.text.find("<|user|>") == std::string::npos,
          "ChatFormat::render_system_prefix works cleanly for Glm5");
  }

  auto responder = [&](std::span<const std::int32_t> prompt_ids) -> std::variant<std::vector<std::int32_t>, std::string> {
    const std::string ptxt = fmt.decode(prompt_ids);
    if (ptxt.find("<|observation|>") != std::string::npos) {
      return fmt.tokenizer().encode("Got fixture content.</think>Done copying message.<|endoftext|>", true);
    }
    if (ptxt.find("STOP_TEST") != std::string::npos) {
      return fmt.tokenizer().encode("</think>before STOP_NOW after<|endoftext|>", true);
    }
    if (ptxt.ends_with("<think></think>")) {
      return fmt.tokenizer().encode("Direct non-thinking reply.<|endoftext|>", true);
    }
    return fmt.tokenizer().encode(
        "Check <arg_key> in think.</think>"
        "<tool_call>Read<arg_key>file_path</arg_key><arg_value>message.txt</arg_value></tool_call><|user|>",
        true);
  };

  auto gen = std::make_unique<ingine::engine::FakeGenerator>(
      fmt.tokenizer(), "glm-5.3-flash", 32768, responder, 0.0, /*loop_passes=*/1,
      ingine::model::KvCacheMode::PerPass, /*allow_last_full=*/false);
  gen->set_model_family("glm_flash");
  gen->set_supports_logit_masker(false);
  gen->set_supports_images(false);

  ingine::serve::ServerOptions opts;
  opts.model_id = "glm-5.3-flash";
  opts.max_queue = 8;
  opts.images.enabled = false;
  ingine::serve::ChatServer server(*gen, fmt, opts);
  check(server.bind("127.0.0.1", 0), "ChatServer binds loopback port");
  server.start();
  httplib::Client cli("127.0.0.1", server.port());
  cli.set_read_timeout(30);

  // 1. GET /v1/models?limit=1 (Hurdle readiness probe)
  {
    auto res = cli.Get("/v1/models?limit=1", httplib::Headers{{"x-api-key", "local-dummy"}});
    check(res && res->status == 200, "GET /v1/models?limit=1 returns 200");
    if (res && res->status == 200) {
      const Json j = Json::parse(res->body);
      check(j["object"] == "list" && j["data"].size() == 1 && j["data"][0]["id"] == "glm-5.3-flash",
            "GET /v1/models?limit=1 lists glm-5.3-flash");
    }
  }

  // 2. POST /v1/messages?beta=true (Claude Code 2.1.333 wire format: inline role=system + tools + SSE streaming + Turn 2 tool_result)
  const Json tools = Json::array({
      {{"name", "Read"},
       {"description", "Read a file"},
       {"input_schema",
        {{"type", "object"},
         {"properties", {{"file_path", {{"type", "string"}}}}},
         {"required", Json::array({"file_path"})}}}},
  });
  const Json turn1 = {
      {"model", "glm-5.3-flash"},
      {"max_tokens", 1024},
      {"stream", true},
      {"thinking", {{"type", "adaptive"}}},
      {"system", Json::array({{{"type", "text"}, {"text", "You are Claude Code."}, {"cache_control", {{"type", "ephemeral"}}}}})},
      {"tools", tools},
      {"messages",
       Json::array({
           {{"role", "user"}, {"content", Json::array({{{"type", "text"}, {"text", "Read message.txt"}}})}},
           {{"role", "system"}, {"content", Json::array({{{"type", "text"}, {"text", "Workspace reminder"}}})}},
       })},
  };
  std::string tool_use_id;
  int turn1_root_prefix = 0;
  std::string turn1_ns;
  {
    auto res = cli.Post("/v1/messages?beta=true", httplib::Headers{{"x-api-key", "local-dummy"}},
                        ingine::serve::dump(turn1), "application/json");
    check(res && res->status == 200, "Turn 1 SSE POST /v1/messages?beta=true returns 200");
    if (res && res->status == 200) {
      const auto evs = parse_anthropic_sse(res->body);
      check(!evs.empty() && evs.front().first == "message_start" && evs.back().first == "message_stop",
            "Turn 1 SSE framed by message_start..message_stop");
      std::string thinking, tool_name, partial_json, stop_reason;
      for (const auto& [ev, d] : evs) {
        if (ev == "content_block_delta" && d["delta"]["type"] == "thinking_delta") {
          thinking += d["delta"]["thinking"].get<std::string>();
        }
        if (ev == "content_block_start" && d["content_block"]["type"] == "tool_use") {
          tool_use_id = d["content_block"]["id"].get<std::string>();
          tool_name = d["content_block"]["name"].get<std::string>();
        }
        if (ev == "content_block_delta" && d["delta"]["type"] == "input_json_delta") {
          partial_json += d["delta"]["partial_json"].get<std::string>();
        }
        if (ev == "message_delta" && d["delta"].contains("stop_reason") && !d["delta"]["stop_reason"].is_null()) {
          stop_reason = d["delta"]["stop_reason"].get<std::string>();
        }
      }
      check(thinking == "Check <arg_key> in think.", "Turn 1 SSE preserves thinking with stray <arg_key>");
      check(tool_name == "Read" && !tool_use_id.empty(), "Turn 1 SSE emitted tool_use block for Read");
      check(Json::parse(partial_json)["file_path"] == "message.txt", "Turn 1 SSE tool_use JSON input valid");
      check(stop_reason == "tool_use", "Turn 1 SSE stop_reason == tool_use");
      const auto c1 = gen->calls().back();
      turn1_root_prefix = c1.root_prefix_tokens;
      turn1_ns = c1.cache_namespace;
      check(turn1_root_prefix > 0 && !c1.bypass_prefix_cache && turn1_ns.starts_with("anthropic:"),
            "Turn 1 passes positive root_prefix_tokens and scoped anthropic cache_namespace");
    }
  }

  // Turn 2: replay assistant thinking + tool_use and user tool_result
  {
    Json turn2 = turn1;
    turn2["stream"] = false;
    turn2["messages"] = Json::array({
        {{"role", "user"}, {"content", Json::array({{{"type", "text"}, {"text", "Read message.txt"}}})}},
        {{"role", "system"}, {"content", Json::array({{{"type", "text"}, {"text", "Workspace reminder"}}})}},
        {{"role", "assistant"},
         {"content",
          Json::array({
              {{"type", "thinking"}, {"thinking", "Check <arg_key> in think."}},
              {{"type", "tool_use"}, {"id", tool_use_id}, {"name", "Read"}, {"input", {{"file_path", "message.txt"}}}},
          })}},
        {{"role", "user"},
         {"content",
          Json::array({
              {{"type", "tool_result"}, {"tool_use_id", tool_use_id}, {"content", "Hello from fixture."}},
          })}},
    });
    auto res = cli.Post("/v1/messages?beta=true", httplib::Headers{{"x-api-key", "local-dummy"}},
                        ingine::serve::dump(turn2), "application/json");
    check(res && res->status == 200, "Turn 2 tool_result POST /v1/messages returns 200");
    if (res && res->status == 200) {
      const Json j = Json::parse(res->body);
      check(j["stop_reason"] == "end_turn", "Turn 2 stop_reason == end_turn");
      check(j["content"].size() == 2 && j["content"][0]["type"] == "thinking" && j["content"][1]["type"] == "text" &&
                j["content"][1]["text"] == "Done copying message.",
            "Turn 2 parsed thinking + final text reply");
      const auto c2 = gen->calls().back();
      check(c2.root_prefix_tokens == turn1_root_prefix && c2.cache_namespace == turn1_ns,
            "Turn 2 preserves identical root_prefix_tokens and cache_namespace for prefix reuse");
    }
  }

  // 3. POST /v1/messages stop_sequences -> stop_reason == "stop_sequence"
  {
    const Json stop_req = {
        {"model", "glm-5.3-flash"},
        {"max_tokens", 128},
        {"stop_sequences", Json::array({"STOP_NOW"})},
        {"messages", Json::array({{{"role", "user"}, {"content", "STOP_TEST"}}})},
    };
    auto res = cli.Post("/v1/messages", ingine::serve::dump(stop_req), "application/json");
    check(res && res->status == 200, "stop_sequences POST /v1/messages returns 200");
    if (res && res->status == 200) {
      const Json j = Json::parse(res->body);
      check(j["stop_reason"] == "stop_sequence" && j["stop_sequence"] == "STOP_NOW",
            "stop_sequences returns stop_reason=stop_sequence and stop_sequence=STOP_NOW");
    }
  }

  // 4. POST /v1/chat/completions Probe A: Together-style reasoning={enabled:false}
  {
    const Json oai = {
        {"model", "glm-5.3-flash"},
        {"max_tokens", 64},
        {"reasoning", {{"enabled", false}}},
        {"messages", Json::array({{{"role", "user"}, {"content", "One short sentence."}}})},
    };
    auto res = cli.Post("/v1/chat/completions", ingine::serve::dump(oai), "application/json");
    check(res && res->status == 200, "Probe A reasoning.enabled=false returns 200");
    if (res && res->status == 200) {
      const Json j = Json::parse(res->body);
      const auto& msg = j["choices"][0]["message"];
      check(msg["content"] == "Direct non-thinking reply." && msg["reasoning_content"].is_null() &&
                j["choices"][0]["finish_reason"] == "stop",
            "Probe A disables thinking cleanly and emits visible content");
      const auto c_probe = gen->calls().back();
      const auto& banned = c_probe.sampling.banned_tokens;
      check(std::find(banned.begin(), banned.end(), fmt.content_thinking_id()) != banned.end(),
            "Probe A reasoning.enabled=false bans <think> token via content_thinking_id");
    }
  }

  server.stop();
  std::filesystem::remove_all(tmp);
  std::printf("glm5_anthropic_serve: %d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
