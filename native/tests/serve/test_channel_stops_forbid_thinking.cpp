// End-to-end CPU unit tests for channel-scoped stop tokens inside <think>...</think>
// (adapted from satellitedown/cinference @ 01603a61, Apache-2.0) and fail-closed
// forbid_thinking (adapted from satellitedown/inkling-2-mini-abliterated-ingine @ 88ef6959,
// Apache-2.0). Zero external model weights required; Windows MSVC & Linux portable.
#include "engine/fake_generator.h"
#include "ingine/qsa_sidecar.h"
#include "ingine/stop_channel.h"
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
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using Json = nlohmann::ordered_json;
using ingine::engine::FakeGenerator;
using ingine::model::StopChannelConfig;
using ingine::model::StopChannelTracker;
using ingine::serve::ChatServer;
using ingine::text::ChatFormat;
using ingine::text::ChatFormatKind;
using ingine::text::ChatOptions;
using ingine::text::Completion;
using ingine::text::Delta;
using ingine::text::StreamParser;

int g_failures = 0;

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                              \
      throw std::runtime_error("check failed");                                  \
    }                                                                            \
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

constexpr std::string_view kChatGlm4Regex =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}"
    "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

void write_bpe_tokenizer(const std::filesystem::path& dir,
                         const std::vector<std::pair<std::string, bool>>& specials,
                         std::string_view split_regex = kQwen2Regex) {
  nlohmann::json vocab = nlohmann::json::object();
  int next_id = 0;
  for (int b = 0; b < 256; ++b) vocab[byte_to_symbol(b)] = next_id++;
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
             {{{"type", "Split"}, {"pattern", {{"Regex", split_regex}}}, {"behavior", "Isolated"}, {"invert", false}},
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
  std::ofstream f(dir / "tokenizer.json", std::ios::binary);
  f << root.dump();
}

void write_minimal_qwen_fixture(const std::filesystem::path& dir) {
  write_bpe_tokenizer(dir, {
                               {"<|endoftext|>", true},
                               {"<|im_start|>", true},
                               {"<|im_end|>", true},
                               {"<think>", false},
                               {"</think>", false},
                               {"<tool_call>", false},
                               {"</tool_call>", false},
                           });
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

void write_minimal_inkling_fixture(const std::filesystem::path& dir) {
  write_bpe_tokenizer(dir, {
                               {"<|endoftext|>", true},
                               {"<|message_model|>", true},
                               {"<|message_user|>", true},
                               {"<|message_system|>", true},
                               {"<|message_tool|>", true},
                               {"<|content_text|>", true},
                               {"<|content_thinking|>", true},
                               {"<|content_invoke_tool_json|>", true},
                               {"<|content_invoke_tool_text|>", true},
                               {"<|content_tool_error|>", true},
                               {"<|end_message|>", true},
                               {"<|content_model_end_sampling|>", true},
                           });
  {
    std::ofstream f(dir / "tokenizer_config.json", std::ios::binary);
    f << R"({"eos_token": "<|endoftext|>", "model_max_length": 4096})";
  }
  {
    std::ofstream f(dir / "chat_template.jinja", std::ios::binary);
    f << "{%- for m in messages -%}<|message_user|><|content_text|>{{ m.content }}<|end_message|>{%- endfor -%}";
  }
}

std::vector<Json> parse_sse(const std::string& body) {
  std::vector<Json> events;
  std::size_t pos = 0;
  while (pos < body.size()) {
    const std::size_t nl = body.find('\n', pos);
    const std::string line =
        (nl == std::string::npos) ? body.substr(pos) : body.substr(pos, nl - pos);
    pos = (nl == std::string::npos) ? body.size() : nl + 1;
    std::string trimmed = line;
    if (!trimmed.empty() && trimmed.back() == '\r') trimmed.pop_back();
    if (trimmed.rfind("data: ", 0) == 0) {
      const std::string payload = trimmed.substr(6);
      if (payload == "[DONE]") {
        events.push_back(Json("[DONE]"));
      } else {
        events.push_back(Json::parse(payload));
      }
    }
  }
  return events;
}

void test_stop_channel_tracker_unit() {
  constexpr std::int32_t kEos = 256;
  constexpr std::int32_t kImStart = 257;
  constexpr std::int32_t kImEnd = 258;
  constexpr std::int32_t kThink = 259;
  constexpr std::int32_t kEndThink = 260;
  const std::array<std::int32_t, 2> stops = {kEos, kImEnd};
  const StopChannelConfig cfg{kThink, kEndThink, kEos, kImStart};

  // Case 1: Active assistant turn starts inside <think> -> <|im_end|> suppressed until </think>.
  StopChannelTracker tr(cfg);
  const std::array<std::int32_t, 4> prompt_open = {kImStart, 10, kThink, 11};
  tr.prime(prompt_open);
  CHECK(tr.in_thinking());
  CHECK(!tr.should_stop(kImEnd, stops));   // quoted <|im_end|> inside <think> must NOT stop
  CHECK(tr.in_thinking());
  CHECK(!tr.should_stop(kEndThink, stops));
  CHECK(!tr.in_thinking());
  CHECK(tr.should_stop(kImEnd, stops));    // content-channel <|im_end|> MUST stop

  // Case 2: Hard EOS inside unclosed <think> MUST stop when in stop_ids, and NOT when stop_ids is empty.
  tr.prime(prompt_open);
  CHECK(tr.in_thinking());
  CHECK(!tr.should_stop(kEos, {}));
  CHECK(tr.should_stop(kEos, stops));

  // Case 3: Multi-turn prompt with stale unclosed <think> in earlier turn resets on <|im_start|>.
  const std::array<std::int32_t, 6> stale_prompt = {kImStart, kThink, 42, kImStart, 10, 11};
  tr.prime(stale_prompt);
  CHECK(!tr.in_thinking());
  CHECK(tr.should_stop(kImEnd, stops));

  // Case 4: Disabled config falls back strictly to stop_ids.
  StopChannelTracker disabled(StopChannelConfig{});
  disabled.prime(prompt_open);
  CHECK(!disabled.in_thinking());
  CHECK(disabled.should_stop(kImEnd, stops));
}

void test_qwen_parser_and_http_e2e() {
  TempDirGuard tmp("ingine_test_qwen_p0");
  write_minimal_qwen_fixture(tmp.dir);
  const ChatFormat fmt = ChatFormat::load(tmp.dir);
  CHECK(fmt.kind() == ChatFormatKind::Qwen3_5);
  CHECK(fmt.stop_channel_config().enabled());

  const auto think_id = fmt.tokenizer().token_id("<think>");
  CHECK(think_id.has_value());

  // 1. Parser: <|im_end|> quoted inside <think>...</think> must not end turn early.
  {
    const std::vector<std::int32_t> prefill = {*think_id};
    const auto toks = fmt.tokenizer().encode("check <|im_end|> token\n</think>\n\nDone!<|im_end|>extra", true);
    StreamParser p = fmt.parser(prefill);
    std::string r_stream, c_stream;
    for (std::int32_t t : toks) {
      if (p.finished()) break;
      for (const Delta& d : p.feed(t)) {
        r_stream += d.reasoning_content;
        c_stream += d.content;
      }
    }
    for (const Delta& d : p.finish()) {
      r_stream += d.reasoning_content;
      c_stream += d.content;
    }
    const Completion res = p.result();
    CHECK(!res.error.has_value());
    CHECK(res.finish_reason == "stop");
    CHECK(res.reasoning_content == "check  token\n");
    CHECK(res.content == "Done!");
    CHECK(r_stream == res.reasoning_content && c_stream == res.content);

    const Completion np = fmt.parse(toks, prefill);
    CHECK(np.reasoning_content == res.reasoning_content && np.content == res.content &&
          np.finish_reason == res.finish_reason && !np.error.has_value());
  }

  // 2. Parser: hard <|endoftext|> inside unclosed <think> MUST still terminate immediately.
  {
    const std::vector<std::int32_t> prefill = {*think_id};
    const auto toks = fmt.tokenizer().encode("unclosed<|endoftext|>after", true);
    const Completion res = fmt.parse(toks, prefill);
    CHECK(!res.error.has_value());
    CHECK(res.finish_reason == "stop");
    CHECK(res.reasoning_content == "unclosed");
    CHECK(res.content.empty());
  }

  // 3. Parser: Qwen fail-closed forbid_thinking when enable_thinking=false.
  {
    ChatOptions opts;
    opts.enable_thinking = false;
    const auto rendered = fmt.render(Json::array({{{"role", "user"}, {"content", "hi"}}}), nullptr, opts);
    const auto toks = fmt.tokenizer().encode("{\"ok\":1}<think>secret</think>{\"ok\":2}<|im_end|>", true);
    const Completion blocked = fmt.parse(toks, rendered.prefill_ids, {}, {}, /*forbid_thinking=*/true);
    CHECK(blocked.error.has_value());
    CHECK(blocked.error->find("forbidden thinking channel") != std::string::npos);
    CHECK(!blocked.finish_reason.has_value());
    CHECK(blocked.reasoning_content.empty());
    CHECK(blocked.content == "{\"ok\":1}");
  }

  // 4. End-to-end HTTP ChatServer + Scheduler + FakeGenerator (OpenAI non-stream, OpenAI SSE, Anthropic).
  {
    const std::string reply_quoted_stop =
        "step 1 quotes <|im_end|> mid-thought\n</think>\n\nFinal answer 42.<|im_end|>";
    FakeGenerator gen(fmt.tokenizer(), "qwen-test", 4096,
                      [&](std::span<const std::int32_t>) { return FakeGenerator::Output(reply_quoted_stop); });
    ingine::serve::ServerOptions opts;
    opts.max_queue = 4;
    opts.max_model_len = 4096;
    ChatServer srv(gen, fmt, opts);
    CHECK(srv.bind("127.0.0.1", 0));
    srv.start();
    httplib::Client cli("127.0.0.1", srv.port());
    cli.set_read_timeout(15, 0);

    // 4a. Non-streaming OpenAI with thinking enabled: quoted <|im_end|> inside <think> completes cleanly.
    const Json req_body = {
        {"model", "qwen-test"},
        {"messages", Json::array({{{"role", "user"}, {"content", "Explain <|im_end|>"}}})},
        {"enable_thinking", true},
    };
    auto r1 = cli.Post("/v1/chat/completions", req_body.dump(), "application/json");
    CHECK(r1 && r1->status == 200);
    const Json j1 = Json::parse(r1->body);
    CHECK(j1["choices"][0]["finish_reason"] == "stop");
    CHECK(j1["choices"][0]["message"]["content"] == "Final answer 42.");
    CHECK(j1["choices"][0]["message"]["reasoning_content"] == "step 1 quotes  mid-thought\n");

    // 4b. Streaming OpenAI with thinking enabled: quoted <|im_end|> does not prematurely close stream.
    Json req_stream = req_body;
    req_stream["stream"] = true;
    auto r2 = cli.Post("/v1/chat/completions", req_stream.dump(), "application/json");
    CHECK(r2 && r2->status == 200);
    const auto evs = parse_sse(r2->body);
    CHECK(!evs.empty() && evs.back() == "[DONE]");
    std::string sse_content, sse_reason, sse_finish;
    for (const Json& ev : evs) {
      if (!ev.is_object() || !ev.contains("choices") || ev["choices"].empty()) continue;
      const Json& ch = ev["choices"][0];
      if (ch["finish_reason"].is_string()) sse_finish = ch["finish_reason"].get<std::string>();
      const Json& delta = ch["delta"];
      if (delta.contains("content") && delta["content"].is_string()) sse_content += delta["content"].get<std::string>();
      if (delta.contains("reasoning_content") && delta["reasoning_content"].is_string()) {
        sse_reason += delta["reasoning_content"].get<std::string>();
      }
    }
    CHECK(sse_finish == "stop");
    CHECK(sse_content == "Final answer 42.");
    CHECK(sse_reason == "step 1 quotes  mid-thought\n");

    srv.stop();
  }

  // 5. End-to-end HTTP fail-closed forbid_thinking on Qwen (OpenAI non-stream, OpenAI SSE, Anthropic /v1/messages).
  {
    const std::string rogue_reply = "{\"a\":1}<think>leaked reasoning</think>{\"a\":2}<|im_end|>";
    FakeGenerator gen(fmt.tokenizer(), "qwen-test", 4096,
                      [&](std::span<const std::int32_t>) { return FakeGenerator::Output(rogue_reply); });
    ingine::serve::ServerOptions opts;
    opts.max_queue = 4;
    opts.max_model_len = 4096;
    ChatServer srv(gen, fmt, opts);
    CHECK(srv.bind("127.0.0.1", 0));
    srv.start();
    httplib::Client cli("127.0.0.1", srv.port());
    cli.set_read_timeout(15, 0);

    // 5a. OpenAI non-streaming enable_thinking=false -> HTTP 500
    const Json oai_req = {
        {"model", "qwen-test"},
        {"messages", Json::array({{{"role", "user"}, {"content", "Return JSON"}}})},
        {"enable_thinking", false},
    };
    auto ro = cli.Post("/v1/chat/completions", oai_req.dump(), "application/json");
    CHECK(ro && ro->status == 500);
    const Json jo = Json::parse(ro->body);
    CHECK(jo["error"]["message"].get<std::string>().find("forbidden thinking channel") != std::string::npos);

    // 5b. OpenAI streaming enable_thinking=false -> SSE error before [DONE], zero reasoning, zero second block
    Json oai_stream = oai_req;
    oai_stream["stream"] = true;
    auto ros = cli.Post("/v1/chat/completions", oai_stream.dump(), "application/json");
    CHECK(ros && ros->status == 200);
    const auto evs = parse_sse(ros->body);
    CHECK(evs.size() >= 2 && evs.back() == "[DONE]");
    CHECK(evs[evs.size() - 2].contains("error"));
    std::string streamed;
    for (std::size_t i = 0; i + 2 < evs.size(); ++i) {
      if (!evs[i].contains("choices") || evs[i]["choices"].empty()) continue;
      CHECK(evs[i]["choices"][0]["finish_reason"].is_null());
      const Json& delta = evs[i]["choices"][0]["delta"];
      CHECK(!delta.contains("reasoning_content"));
      if (delta.contains("content") && delta["content"].is_string()) streamed += delta["content"].get<std::string>();
    }
    CHECK(streamed == "{\"a\":1}");

    // 5c. Anthropic /v1/messages thinking.type=disabled -> HTTP 500 fail-closed
    const Json anth_req = {
        {"model", "qwen-test"},
        {"max_tokens", 64},
        {"thinking", {{"type", "disabled"}}},
        {"messages", Json::array({{{"role", "user"}, {"content", "Return JSON"}}})},
    };
    auto ra = cli.Post("/v1/messages", anth_req.dump(), "application/json");
    CHECK(ra && ra->status == 500);
    const Json ja = Json::parse(ra->body);
    CHECK(ja["error"]["message"].get<std::string>().find("forbidden thinking channel") != std::string::npos);

    // 5d. Anthropic /v1/messages stream=true with thinking.type=disabled -> SSE error event,
    // zero thinking_delta, zero post-violation content, and no message_stop.
    Json anth_stream = anth_req;
    anth_stream["stream"] = true;
    auto ras = cli.Post("/v1/messages", anth_stream.dump(), "application/json");
    CHECK(ras && ras->status == 200);
    CHECK(ras->body.find("event: error\n") != std::string::npos);
    CHECK(ras->body.find("forbidden thinking channel") != std::string::npos);
    CHECK(ras->body.find("thinking_delta") == std::string::npos);
    CHECK(ras->body.find("secret") == std::string::npos);
    CHECK(ras->body.find("\"a\":2") == std::string::npos);
    CHECK(ras->body.find("event: message_stop") == std::string::npos);

    srv.stop();
  }

  // 6. QSA widen detokenizer rejects a sparse candidate that enters forbidden <think> and widens to dense.
  {
    FakeGenerator gen(fmt.tokenizer(), "qwen-widen-test", 4096);
    gen.set_qsa_widen_responder(
        [](std::span<const std::int32_t>, int budget) -> FakeGenerator::Output {
          if (budget != ingine::kQsaBudgetDense) {
            return std::string("{\"a\":1}<think>secret</think>{\"a\":2}<|im_end|>");
          }
          return std::string("Clean dense answer<|im_end|>");
        },
        "128,dense");
    ingine::serve::ServerOptions opts;
    opts.max_queue = 4;
    opts.max_model_len = 4096;
    ChatServer srv(gen, fmt, opts);
    CHECK(srv.bind("127.0.0.1", 0));
    srv.start();
    httplib::Client cli("127.0.0.1", srv.port());
    cli.set_read_timeout(15, 0);

    const Json req_body = {
        {"model", "qwen-widen-test"},
        {"messages", Json::array({{{"role", "user"}, {"content", "Answer cleanly"}}})},
        {"enable_thinking", false},
        {"qsa_widen", {{"verifiable", true}, {"verifier", {{"mode", "non_empty"}}}, {"schedule", "128,dense"}}},
    };
    auto r = cli.Post("/v1/chat/completions", req_body.dump(), "application/json");
    CHECK(r && r->status == 200);
    CHECK(r->get_header_value("X-Ingine-Qsa-Widen-Fires") == "1");
    CHECK(r->get_header_value("X-Ingine-Qsa-Widen-Final-Budget") == "dense");
    const Json j = Json::parse(r->body);
    CHECK(j["choices"][0]["message"]["content"] == "Clean dense answer");
    CHECK(j["choices"][0]["message"]["reasoning_content"].is_null());
    srv.stop();
  }
}

void write_minimal_glm5_fixture(const std::filesystem::path& dir) {
  write_bpe_tokenizer(dir,
                      {
                          {"<|endoftext|>", true},
                          {"[gMASK]", true},
                          {"<sop>", true},
                          {"<|system|>", true},
                          {"<|user|>", true},
                          {"<|assistant|>", true},
                          {"<|observation|>", true},
                          {"<think>", false},
                          {"</think>", false},
                      },
                      kChatGlm4Regex);
  {
    std::ofstream f(dir / "tokenizer_config.json", std::ios::binary);
    f << R"({"eos_token": "<|endoftext|>", "model_max_length": 4096})";
  }
  {
    std::ofstream f(dir / "chat_template.jinja", std::ios::binary);
    f << "[gMASK]<sop>{%- for m in messages -%}<|{{ m.role }}|>{{ m.content }}{%- endfor -%}<|assistant|>";
  }
}

void test_glm5_turn_reset_id_stop_channel() {
  TempDirGuard tmp("ingine_test_glm5_p0");
  write_minimal_glm5_fixture(tmp.dir);
  const ChatFormat fmt = ChatFormat::load(tmp.dir);
  CHECK(fmt.kind() == ChatFormatKind::Glm5);
  const auto asst_id = fmt.tokenizer().token_id("<|assistant|>");
  const auto user_id = fmt.tokenizer().token_id("<|user|>");
  const auto think_id = fmt.tokenizer().token_id("<think>");
  const auto end_think_id = fmt.tokenizer().token_id("</think>");
  const auto eos_id = fmt.tokenizer().token_id("<|endoftext|>");
  CHECK(asst_id && user_id && think_id && end_think_id && eos_id);

  const StopChannelConfig cfg = fmt.stop_channel_config();
  CHECK(cfg.enabled());
  CHECK(cfg.think_open_id == *think_id);
  CHECK(cfg.think_close_id == *end_think_id);
  CHECK(cfg.hard_eos_id == *eos_id);
  CHECK(cfg.turn_reset_id == *asst_id);
  CHECK(fmt.content_thinking_id() == *think_id);

  const auto stops = fmt.stop_ids();
  // Prior turn had an unclosed <think>, followed by a new <|assistant|> turn without <think>:
  // turn_reset_id (<|assistant|>) must clear stale thinking state so outer <|user|> stops immediately.
  StopChannelTracker tr(cfg);
  const std::vector<std::int32_t> stale_multi_turn = {*asst_id, *think_id, 42, *user_id, 10, *asst_id, 11};
  tr.prime(stale_multi_turn);
  CHECK(!tr.in_thinking());
  CHECK(tr.should_stop(*user_id, stops));

  // Active turn starting with <|assistant|><think> suppresses <|user|> until </think>, while <|endoftext|> stops.
  const std::vector<std::int32_t> active_think = {*asst_id, *think_id, 42};
  tr.prime(active_think);
  CHECK(tr.in_thinking());
  CHECK(!tr.should_stop(*user_id, stops));
  CHECK(tr.should_stop(*eos_id, stops));
  tr.prime(active_think);
  CHECK(!tr.should_stop(*end_think_id, stops));
  CHECK(!tr.in_thinking());
  CHECK(tr.should_stop(*user_id, stops));
}

void test_inkling_forbid_thinking_standalone() {
  TempDirGuard tmp("ingine_test_inkling_p0");
  write_minimal_inkling_fixture(tmp.dir);
  const ChatFormat fmt = ChatFormat::load(tmp.dir);
  CHECK(fmt.kind() == ChatFormatKind::Inkling2);
  CHECK(!fmt.stop_channel_config().enabled());

  const auto prefill = fmt.no_thinking_prefill();
  const auto toks = fmt.tokenizer().encode(
      "{\"a\":1}<|end_message|><|message_model|><|content_thinking|>leaked<|end_message|>"
      "<|message_model|><|content_text|>{\"a\":2}<|end_message|><|content_model_end_sampling|>",
      true);
  const Completion blocked = fmt.parse(toks, prefill, {}, {}, /*forbid_thinking=*/true);
  CHECK(blocked.error.has_value());
  CHECK(!blocked.finish_reason.has_value());
  CHECK(blocked.content == "{\"a\":1}");
  CHECK(blocked.reasoning_content.empty());

  const Completion allowed = fmt.parse(toks, prefill, {}, {}, /*forbid_thinking=*/false);
  CHECK(!allowed.error.has_value());
  CHECK(allowed.finish_reason == "stop");
  CHECK(allowed.reasoning_content == "leaked");
  CHECK(allowed.content == "{\"a\":1}{\"a\":2}");
}

}  // namespace

int main() {
  test_stop_channel_tracker_unit();
  test_qwen_parser_and_http_e2e();
  test_glm5_turn_reset_id_stop_channel();
  test_inkling_forbid_thinking_standalone();
  std::printf("serve_channel_stops_forbid_thinking: PASS\n");
  return g_failures ? 1 : 0;
}
