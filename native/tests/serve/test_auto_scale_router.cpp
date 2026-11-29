// Self-contained CPU tests for the 4-Tier OPT-IN Invisible Auto-Scale Router (#1049 / #1051):
//   Tier 0: phone (local) -> Hop 1: desktop (FREE) -> Hop 2: home_server (FREE) -> Hop 3: dc (paid burst)
// Verifies:
//   1. URL & configuration validation.
//   2. STRICT DEFAULT-OFF privacy invariant: zero outbound HTTP calls even with trap URLs & hostile headers.
//   3. Single continuous OpenAI chat session scaling Phone -> Desktop -> Home Server -> DC -> back down to Phone,
//      with per-tier API key isolation and model override.
//   4. Paid DC opt-in gate (allow_paid_dc == false caps at free home_server with 0 DC hits).
//   5. Deterministic downward fallback chain (dc -> home_server -> desktop -> phone) on 503/500/unreachable.
//   6. Streaming SSE pass-through + pre-first-byte fallback to local phone + loop-prevention header.
//   7. Escalation when prompt exceeds local max_model_len (before local parse_request would 400).
#include "engine/fake_generator.h"
#include "serve/auto_scale_router.h"
#include "serve/chat_server.h"
#include "text/chat.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using Json = nlohmann::ordered_json;
using ingine::engine::FakeGenerator;
using ingine::serve::AutoScaleOptions;
using ingine::serve::AutoScaleTier;
using ingine::serve::ChatServer;
using ingine::serve::ServerOptions;
using ingine::text::ChatFormat;

#define CHECK(cond)                                                                         \
  do {                                                                                      \
    if (!(cond)) {                                                                          \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond);         \
      std::exit(1);                                                                         \
    }                                                                                       \
  } while (0)

struct TempDir {
  std::filesystem::path path;
  explicit TempDir(const char* tag) {
    path = std::filesystem::temp_directory_path() /
           (std::string("ingine_test_autoscale_") + tag + "_" + std::to_string(::getpid()));
    std::filesystem::remove_all(path);
    std::filesystem::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

void write_byte_bpe_tokenizer(const std::filesystem::path& path, const std::vector<std::string>& special_tokens,
                              int special_base_id) {
  constexpr std::string_view kO200kRegex =
      "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
      "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
      "|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
  std::vector<int> bs;
  for (int b = 33; b <= 126; ++b) bs.push_back(b);
  for (int b = 161; b <= 172; ++b) bs.push_back(b);
  for (int b = 174; b <= 255; ++b) bs.push_back(b);
  std::vector<int> cs = bs;
  int n = 0;
  for (int b = 0; b < 256; ++b) {
    if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
      bs.push_back(b);
      cs.push_back(256 + n);
      ++n;
    }
  }
  auto cp_to_utf8 = [](int cp) -> std::string {
    std::string s;
    if (cp < 0x80) {
      s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
      s.push_back(static_cast<char>(0xc0 | (cp >> 6)));
      s.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else {
      s.push_back(static_cast<char>(0xe0 | (cp >> 12)));
      s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
      s.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    }
    return s;
  };
  Json vocab = Json::object();
  for (std::size_t i = 0; i < bs.size(); ++i) vocab[cp_to_utf8(cs[i])] = static_cast<int>(i);
  for (int pad = 256; pad < special_base_id; ++pad) vocab["<|pad_" + std::to_string(pad) + "|>"] = pad;
  Json added = Json::array();
  for (std::size_t i = 0; i < special_tokens.size(); ++i) {
    added.push_back(Json{{"id", special_base_id + static_cast<int>(i)},
                         {"content", special_tokens[i]},
                         {"single_word", false},
                         {"lstrip", false},
                         {"rstrip", false},
                         {"normalized", false},
                         {"special", true}});
  }
  Json root{
      {"version", "1.0"},
      {"normalizer", nullptr},
      {"added_tokens", std::move(added)},
      {"pre_tokenizer",
       {{"type", "Sequence"},
        {"pretokenizers",
         Json::array({{{"type", "Split"},
                       {"pattern", {{"Regex", std::string(kO200kRegex)}}},
                       {"behavior", "Isolated"},
                       {"invert", false}},
                      {{"type", "ByteLevel"},
                       {"add_prefix_space", false},
                       {"trim_offsets", true},
                       {"use_regex", false}}})}}},
      {"decoder", {{"type", "ByteLevel"}, {"add_prefix_space", true}, {"trim_offsets", true}, {"use_regex", true}}},
      {"model",
       {{"type", "BPE"},
        {"dropout", nullptr},
        {"unk_token", nullptr},
        {"continuing_subword_prefix", nullptr},
        {"end_of_word_suffix", nullptr},
        {"fuse_unk", false},
        {"byte_fallback", false},
        {"ignore_merges", false},
        {"vocab", std::move(vocab)},
        {"merges", Json::array()}}},
  };
  std::ofstream out(path);
  CHECK(out.good());
  out << root.dump(2) << "\n";
}

void write_synthetic_inkling_dir(const std::filesystem::path& dir) {
  std::filesystem::create_directories(dir);
  write_byte_bpe_tokenizer(
      dir / "tokenizer.json",
      {"<|message_model|>", "<|message_user|>", "<|message_system|>", "<|message_tool|>", "<|content_text|>",
       "<|content_thinking|>", "<|content_invoke_tool_json|>", "<|content_invoke_tool_text|>", "<|content_tool_error|>",
       "<|end_message|>", "<|content_model_end_sampling|>", "<|endoftext|>"},
      300);
  std::ofstream tmpl(dir / "chat_template.jinja");
  CHECK(tmpl.good());
  tmpl << "{%- for message in messages -%}"
       << "{%- if message.role == 'system' -%}<|message_system|>{{ message.content }}<|end_message|>"
       << "{%- elif message.role == 'user' -%}<|message_user|>{{ message.content }}<|end_message|>"
       << "{%- elif message.role == 'assistant' -%}<|message_model|><|content_text|>{{ message.content }}<|end_message|>"
       << "{%- endif -%}"
       << "{%- endfor -%}";
}

// Lightweight mock OpenAI upstream tier server recording every call, auth header, model id, and message count.
struct MockTierServer {
  std::string tier_tag;
  std::atomic<int> hits{0};
  std::atomic<int> fail_status{0};
  // Special SSE test modes:
  //   0=normal, 1=empty 200 body, 2=invalid HTML 200 body,
  //   3=midstream drop (1 valid event, no [DONE]), 4=flood 200x16KiB chunks (backpressure/cancel),
  //   5=EOF after `data: [DONE]\n` without trailing blank line (zero dispatched SSE events!),
  //   6=complete first event + truncated `data: [DONE]\n` without trailing blank line,
  //   7=properly delimited control split across multiple chunks (including split `[DONE]` + blank line)
  std::atomic<int> sse_mode{0};
  std::atomic<int> sse_flood_chunks_sent{0};
  std::mutex mu;
  std::string last_auth;
  std::string last_model;
  std::string last_hop_hdr;
  int last_message_count = 0;
  httplib::Server server;
  int port = 0;
  std::thread thread;

  explicit MockTierServer(std::string tag) : tier_tag(std::move(tag)) {
    server.Post("/v1/chat/completions", [this](const httplib::Request& req, httplib::Response& res) {
      hits.fetch_add(1);
      const int fs = fail_status.load();
      if (fs != 0) {
        res.status = fs;
        res.set_content(R"({"error":{"message":"injected upstream error"}})", "application/json");
        return;
      }
      const Json body = Json::parse(req.body);
      {
        std::lock_guard<std::mutex> lk(mu);
        last_auth = req.has_header("Authorization") ? req.get_header_value("Authorization") : "";
        last_hop_hdr = req.has_header("X-Ingine-Auto-Scale-Hop") ? req.get_header_value("X-Ingine-Auto-Scale-Hop") : "";
        last_model = body.contains("model") && body["model"].is_string() ? body["model"].get<std::string>() : "";
        last_message_count =
            body.contains("messages") && body["messages"].is_array() ? static_cast<int>(body["messages"].size()) : 0;
      }
      const bool stream = body.contains("stream") && body["stream"].is_boolean() && body["stream"].get<bool>();
      const std::string reply = "[" + tier_tag + "] reply_msgs=" + std::to_string(last_message_count);
      if (stream) {
        const int mode = sse_mode.load();
        res.status = 200;
        if (mode == 1) {
          res.set_content("", "text/event-stream");
          return;
        }
        if (mode == 2) {
          res.set_content("<html><body>bad proxy</body></html>\n", "text/event-stream");
          return;
        }
        const std::string c1 =
            "data: " +
            Json{{"id", "chatcmpl-" + tier_tag},
                 {"object", "chat.completion.chunk"},
                 {"model", last_model},
                 {"choices", Json::array({{{"index", 0}, {"delta", {{"role", "assistant"}, {"content", reply}}}, {"finish_reason", nullptr}}})}}
                .dump() +
            "\n\n";
        if (mode == 3) {
          // Midstream drop: 1 valid event, closes without data: [DONE]
          res.set_content(c1, "text/event-stream");
          return;
        }
        if (mode == 5) {
          // EOF after terminal data line WITHOUT the blank line dispatching the event -> 0 SSE events!
          res.set_content("data: [DONE]\n", "text/event-stream");
          return;
        }
        if (mode == 6) {
          // Complete first event + truncated [DONE] missing its trailing blank line
          res.set_content(c1 + "data: [DONE]\n", "text/event-stream");
          return;
        }
        if (mode == 7) {
          // Properly delimited SSE control split across tiny chunks (retaining pending fields across chunks)
          res.set_chunked_content_provider("text/event-stream", [c1](std::size_t, httplib::DataSink& sink) {
            const std::vector<std::string> parts = {
                c1.substr(0, 12), c1.substr(12, c1.size() - 13), c1.substr(c1.size() - 1),
                "data: [DO", "NE]\n", "\n"};
            for (const std::string& p : parts) {
              if (!sink.write(p.data(), p.size())) return false;
            }
            sink.done();
            return true;
          });
          return;
        }
        if (mode == 4) {
          sse_flood_chunks_sent.store(0);
          res.set_chunked_content_provider("text/event-stream", [this, c1](std::size_t, httplib::DataSink& sink) {
            const std::string big_pad(16384, 'x');
            const std::string big_chunk =
                "data: " +
                Json{{"id", "chatcmpl-flood"},
                     {"object", "chat.completion.chunk"},
                     {"choices", Json::array({{{"index", 0}, {"delta", {{"content", big_pad}}}, {"finish_reason", nullptr}}})}}
                    .dump() +
                "\n\n";
            if (!sink.write(c1.data(), c1.size())) return false;
            sse_flood_chunks_sent.fetch_add(1);
            for (int i = 0; i < 200; ++i) {
              if (!sink.write(big_chunk.data(), big_chunk.size())) return false;
              sse_flood_chunks_sent.fetch_add(1);
              std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            const std::string done = "data: [DONE]\n\n";
            (void)sink.write(done.data(), done.size());
            sink.done();
            return true;
          });
          return;
        }
        const std::string c2 =
            "data: " +
            Json{{"id", "chatcmpl-" + tier_tag},
                 {"object", "chat.completion.chunk"},
                 {"model", last_model},
                 {"choices", Json::array({{{"index", 0}, {"delta", Json::object()}, {"finish_reason", "stop"}}})}}
                .dump() +
            "\n\ndata: [DONE]\n\n";
        res.set_content(c1 + c2, "text/event-stream");
      } else {
        res.status = 200;
        Json resp{{"id", "chatcmpl-" + tier_tag},
                  {"object", "chat.completion"},
                  {"model", last_model},
                  {"choices",
                   Json::array({{{"index", 0},
                                 {"message", {{"role", "assistant"}, {"content", reply}}},
                                 {"finish_reason", "stop"}}})},
                  {"usage", {{"prompt_tokens", 10}, {"completion_tokens", 4}, {"total_tokens", 14}}}};
        res.set_content(resp.dump(), "application/json");
      }
    });
    port = server.bind_to_any_port("127.0.0.1");
    CHECK(port > 0);
    thread = std::thread([this] { server.listen_after_bind(); });
    for (int i = 0; i < 100 && !server.is_running(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }

  ~MockTierServer() {
    server.stop();
    if (thread.joinable()) thread.join();
  }

  std::string url() const { return "http://127.0.0.1:" + std::to_string(port); }
};

struct HttpRes {
  int status = 0;
  httplib::Headers headers;
  std::string body;

  std::string header(const std::string& k) const {
    auto it = headers.find(k);
    return it == headers.end() ? std::string{} : it->second;
  }
};

HttpRes post_chat(int port, const Json& body, const httplib::Headers& extra = {}) {
  httplib::Client cli("127.0.0.1", port);
  cli.set_read_timeout(15, 0);
  auto r = cli.Post("/v1/chat/completions", extra, body.dump(), "application/json");
  CHECK(r != nullptr);
  return HttpRes{r->status, r->headers, r->body};
}

HttpRes get_health(int port) {
  httplib::Client cli("127.0.0.1", port);
  auto r = cli.Get("/health");
  CHECK(r != nullptr);
  return HttpRes{r->status, r->headers, r->body};
}

bool throws_invalid_arg(const std::function<void()>& fn) {
  try {
    fn();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

void test_url_and_config_validation() {
  const auto u1 = ingine::serve::parse_upstream_url("http://127.0.0.1:8003");
  CHECK(u1.scheme == "http" && u1.host == "127.0.0.1" && u1.port == 8003 && u1.base_path.empty());
  const auto u2 = ingine::serve::parse_upstream_url("http://10.0.0.5:8080/v1/");
  CHECK(u2.host == "10.0.0.5" && u2.port == 8080 && u2.base_path == "/v1");

  CHECK(throws_invalid_arg([] { (void)ingine::serve::parse_upstream_url("file:///etc/passwd"); }));
  CHECK(throws_invalid_arg([] { (void)ingine::serve::parse_upstream_url("ftp://127.0.0.1:21"); }));
  CHECK(throws_invalid_arg([] { (void)ingine::serve::parse_upstream_url("http://user:pass@127.0.0.1:8003"); }));
  CHECK(throws_invalid_arg([] { (void)ingine::serve::parse_upstream_url("http://127.0.0.1:8003\r\nX: y"); }));
  CHECK(throws_invalid_arg([] { (void)ingine::serve::parse_auto_scale_tier("mars"); }));

  AutoScaleOptions bad;
  bad.enabled = true;
  bad.desktop.base_url = "ftp://bad";
  CHECK(throws_invalid_arg([&] { ingine::serve::validate_auto_scale_options(bad); }));

  // Default options must be strictly OFF (including allow_paid_dc == false).
  AutoScaleOptions def;
  CHECK(!def.enabled && !def.allow_paid_dc && def.local_tier == AutoScaleTier::Phone);
  std::printf("PASS test_url_and_config_validation\n");
}

void test_default_off_zero_outbound(const ChatFormat& fmt) {
  MockTierServer desktop("desktop"), home("home_server"), dc("dc");

  FakeGenerator gen(fmt.tokenizer(), "phone-local", 4096,
                    [](std::span<const int32_t>) { return std::string("[phone] local_ok"); }, 0.0);
  ServerOptions opts;
  // STRICTLY DEFAULT OFF: even if URLs and allow_paid_dc were populated, enabled == false MUST make 0 calls!
  opts.auto_scale.enabled = false;
  opts.auto_scale.allow_paid_dc = true;
  opts.auto_scale.desktop.base_url = desktop.url();
  opts.auto_scale.home_server.base_url = home.url();
  opts.auto_scale.dc.base_url = dc.url();

  ChatServer srv(gen, fmt, opts);
  CHECK(srv.bind("127.0.0.1", 0));
  srv.start();

  const auto h = get_health(srv.port());
  CHECK(h.status == 200);
  const Json hj = Json::parse(h.body);
  CHECK(hj["auto_scale"]["enabled"] == false);

  // Send hostile escalation request attempting to force DC tier while disabled.
  const Json req{
      {"model", "phone-local"},
      {"messages", Json::array({{{"role", "user"}, {"content", "Perform a deep research comprehensive audit"}}})},
      {"reasoning_effort", "max"},
      {"ledger_escalate", true},
      {"auto_scale_tier", "dc"},
      {"max_tokens", 32}};
  const auto r = post_chat(srv.port(), req, {{"X-Ingine-Target-Tier", "dc"}, {"X-Ingine-Ledger-Escalate", "1"}});
  CHECK(r.status == 200);
  CHECK(r.header("x-ingine-tier") == "phone");
  CHECK(r.header("x-ingine-route-reason") == "auto_scale_disabled");
  CHECK(desktop.hits.load() == 0 && home.hits.load() == 0 && dc.hits.load() == 0);
  srv.stop();
  std::printf("PASS test_default_off_zero_outbound (0 outbound calls verified)\n");
}

void test_four_tier_continuous_session_and_step_down(const ChatFormat& fmt) {
  MockTierServer desktop("desktop"), home("home_server"), dc("dc");

  FakeGenerator gen(fmt.tokenizer(), "phone-s24u", 4096,
                    [](std::span<const int32_t>) { return std::string("[phone] local_answer"); }, 0.0);
  ServerOptions opts;
  opts.auto_scale.enabled = true;
  opts.auto_scale.allow_paid_dc = true;
  opts.auto_scale.local_tier = AutoScaleTier::Phone;
  opts.auto_scale.desktop = {desktop.url(), "desktop-secret", "rtx4090-model", 1000, 5000};
  opts.auto_scale.home_server = {home.url(), "home-secret", "quincy-model", 1000, 5000};
  opts.auto_scale.dc = {dc.url(), "dc-secret", "b300-model", 1000, 5000};

  ChatServer srv(gen, fmt, opts);
  CHECK(srv.bind("127.0.0.1", 0));
  srv.start();

  // ONE continuous OpenAI conversation history across all 5 turns.
  Json history = Json::array();

  // Turn 1: Easy -> Tier 0 Phone (local)
  history.push_back({{"role", "user"}, {"content", "What is 2+2?"}});
  {
    const auto r = post_chat(srv.port(), {{"model", "phone-s24u"}, {"messages", history}, {"max_tokens", 32}});
    CHECK(r.status == 200);
    CHECK(r.header("x-ingine-tier") == "phone");
    CHECK(r.header("x-ingine-route-reason") == "phone_simple_turn");
    CHECK(desktop.hits.load() == 0 && home.hits.load() == 0 && dc.hits.load() == 0);
    const Json j = Json::parse(r.body);
    history.push_back({{"role", "assistant"}, {"content", j["choices"][0]["message"]["content"]}});
  }

  // Turn 2: Medium reasoning -> Hop 1 FREE Desktop (RTX 4090)
  history.push_back({{"role", "user"}, {"content", "Write a fast C++ binary search with edge-case tests."}});
  {
    const auto r = post_chat(
        srv.port(),
        {{"model", "phone-s24u"}, {"messages", history}, {"reasoning_effort", "medium"}, {"max_tokens", 256}});
    CHECK(r.status == 200);
    CHECK(r.header("x-ingine-tier") == "desktop");
    CHECK(r.header("x-ingine-route-reason") == "desktop_reasoning_medium");
    CHECK(desktop.hits.load() == 1 && home.hits.load() == 0 && dc.hits.load() == 0);
    CHECK(desktop.last_auth == "Bearer desktop-secret");
    CHECK(desktop.last_model == "rtx4090-model");
    CHECK(desktop.last_hop_hdr == "1");
    CHECK(desktop.last_message_count == 3);
    const Json j = Json::parse(r.body);
    history.push_back({{"role", "assistant"}, {"content", j["choices"][0]["message"]["content"]}});
  }

  // Turn 3: Ledger escalate -> Hop 2 FREE Home Server (Quincy / PRO 6000)
  history.push_back({{"role", "user"}, {"content", "Cross-check against ledger state."}});
  {
    const auto r = post_chat(srv.port(), {{"model", "phone-s24u"}, {"messages", history}, {"max_tokens", 256}},
                             {{"X-Ingine-Ledger-Escalate", "1"}});
    CHECK(r.status == 200);
    CHECK(r.header("x-ingine-tier") == "home_server");
    CHECK(r.header("x-ingine-route-reason") == "home_server_ledger_escalate");
    CHECK(desktop.hits.load() == 1 && home.hits.load() == 1 && dc.hits.load() == 0);
    CHECK(home.last_auth == "Bearer home-secret");
    CHECK(home.last_model == "quincy-model");
    CHECK(home.last_message_count == 5);
    const Json j = Json::parse(r.body);
    history.push_back({{"role", "assistant"}, {"content", j["choices"][0]["message"]["content"]}});
  }

  // Turn 4: Max reasoning -> Hop 3 Paid Burst DC (NVIDIA B300)
  history.push_back({{"role", "user"}, {"content", "Produce an exhaustive formal proof of convergence."}});
  {
    const auto r = post_chat(
        srv.port(),
        {{"model", "phone-s24u"}, {"messages", history}, {"reasoning_effort", "max"}, {"max_tokens", 256}});
    CHECK(r.status == 200);
    CHECK(r.header("x-ingine-tier") == "dc");
    CHECK(r.header("x-ingine-route-reason") == "dc_reasoning_max");
    CHECK(desktop.hits.load() == 1 && home.hits.load() == 1 && dc.hits.load() == 1);
    CHECK(dc.last_auth == "Bearer dc-secret");
    CHECK(dc.last_model == "b300-model");
    CHECK(dc.last_message_count == 7);
    const Json j = Json::parse(r.body);
    history.push_back({{"role", "assistant"}, {"content", j["choices"][0]["message"]["content"]}});
  }

  // Turn 5: Simple follow-up -> automatically scales BACK DOWN to Tier 0 Phone!
  history.push_back({{"role", "user"}, {"content", "Thanks! Reply with OK."}});
  {
    const auto r = post_chat(srv.port(), {{"model", "phone-s24u"}, {"messages", history}, {"max_tokens", 32}});
    CHECK(r.status == 200);
    CHECK(r.header("x-ingine-tier") == "phone");
    CHECK(r.header("x-ingine-route-reason") == "phone_simple_turn");
    CHECK(desktop.hits.load() == 1 && home.hits.load() == 1 && dc.hits.load() == 1);
  }

  srv.stop();
  std::printf("PASS test_four_tier_continuous_session_and_step_down (phone->desktop->home_server->dc->phone)\n");
}

void test_paid_dc_gate_and_deterministic_fallbacks(const ChatFormat& fmt) {
  MockTierServer desktop("desktop"), home("home_server"), dc("dc");

  FakeGenerator gen(fmt.tokenizer(), "phone-s24u", 4096,
                    [](std::span<const int32_t>) { return std::string("[phone] fallback_ok"); }, 0.0);

  // Part A: allow_paid_dc == false caps DC demand at FREE home_server (0 DC hits).
  {
    ServerOptions opts;
    opts.auto_scale.enabled = true;
    opts.auto_scale.allow_paid_dc = false;
    opts.auto_scale.desktop = {desktop.url(), "", "", 1000, 5000};
    opts.auto_scale.home_server = {home.url(), "", "", 1000, 5000};
    opts.auto_scale.dc = {dc.url(), "", "", 1000, 5000};
    ChatServer srv(gen, fmt, opts);
    CHECK(srv.bind("127.0.0.1", 0));
    srv.start();

    const Json req{{"model", "phone-s24u"},
                   {"messages", Json::array({{{"role", "user"}, {"content", "Hardest problem"}}})},
                   {"reasoning_effort", "max"},
                   {"max_tokens", 64}};
    const auto r = post_chat(srv.port(), req);
    CHECK(r.status == 200);
    CHECK(r.header("x-ingine-tier") == "home_server");
    CHECK(r.header("x-ingine-requested-tier") == "dc");
    CHECK(r.header("x-ingine-route-reason").find("dc_paid_disabled_capped_home_server") != std::string::npos);
    CHECK(dc.hits.load() == 0 && home.hits.load() == 1);
    srv.stop();
  }

  // Part B: Deterministic downward fallback chain: dc(503) -> home_server -> desktop -> phone.
  {
    ServerOptions opts;
    opts.auto_scale.enabled = true;
    opts.auto_scale.allow_paid_dc = true;
    opts.auto_scale.desktop = {desktop.url(), "", "", 500, 3000};
    opts.auto_scale.home_server = {home.url(), "", "", 500, 3000};
    opts.auto_scale.dc = {dc.url(), "", "", 500, 3000};
    ChatServer srv(gen, fmt, opts);
    CHECK(srv.bind("127.0.0.1", 0));
    srv.start();

    const Json req{{"model", "phone-s24u"},
                   {"messages", Json::array({{{"role", "user"}, {"content", "Burst task"}}})},
                   {"reasoning_effort", "max"},
                   {"max_tokens", 32}};

    // 1) dc returns 503 -> falls back cleanly to home_server
    dc.fail_status.store(503);
    {
      const auto r = post_chat(srv.port(), req);
      CHECK(r.status == 200);
      CHECK(r.header("x-ingine-tier") == "home_server");
      CHECK(r.header("x-ingine-requested-tier") == "dc");
      CHECK(r.header("x-ingine-route-reason").find("dc_http_503") != std::string::npos);
    }

    // 2) dc returns 503 AND home_server returns 500 -> falls back cleanly to desktop
    home.fail_status.store(500);
    {
      const auto r = post_chat(srv.port(), req);
      CHECK(r.status == 200);
      CHECK(r.header("x-ingine-tier") == "desktop");
      CHECK(r.header("x-ingine-requested-tier") == "dc");
      CHECK(r.header("x-ingine-route-reason").find("home_server_http_500") != std::string::npos);
    }

    // 3) All 3 upstreams fail -> falls back cleanly to local phone!
    desktop.fail_status.store(502);
    {
      const auto r = post_chat(srv.port(), req);
      CHECK(r.status == 200);
      CHECK(r.header("x-ingine-tier") == "phone");
      CHECK(r.header("x-ingine-requested-tier") == "dc");
      CHECK(r.header("x-ingine-route-reason").find("fallback_to_phone_after_") != std::string::npos);
    }

    // 4) Loop prevention: X-Ingine-Auto-Scale-Hop forces local execution (no further outbound hits)
    desktop.fail_status.store(0);
    const int d_before = desktop.hits.load();
    const int h_before = home.hits.load();
    const int c_before = dc.hits.load();
    {
      const auto r = post_chat(srv.port(), req, {{"X-Ingine-Auto-Scale-Hop", "1"}});
      CHECK(r.status == 200);
      CHECK(r.header("x-ingine-tier") == "phone");
      CHECK(r.header("x-ingine-route-reason") == "local_upstream_hop");
      CHECK(desktop.hits.load() == d_before && home.hits.load() == h_before && dc.hits.load() == c_before);
    }

    srv.stop();
  }
  std::printf("PASS test_paid_dc_gate_and_deterministic_fallbacks\n");
}

void test_streaming_sse_and_exceeds_local_ctx(const ChatFormat& fmt) {
  MockTierServer desktop("desktop"), home("home_server");

  // Small local max_model_len = 128 so a ~180-token prompt escalates BEFORE local parse_request would reject it.
  FakeGenerator gen(fmt.tokenizer(), "phone-s24u", 128,
                    [](std::span<const int32_t>) { return std::string("[phone] sse_local"); }, 0.0);
  ServerOptions opts;
  opts.auto_scale.enabled = true;
  opts.auto_scale.desktop = {desktop.url(), "", "rtx4090-sse", 500, 3000};
  opts.auto_scale.home_server = {home.url(), "", "quincy-longctx", 500, 3000};

  ChatServer srv(gen, fmt, opts);
  CHECK(srv.bind("127.0.0.1", 0));
  srv.start();

  // 1) Streaming SSE routed to desktop
  {
    const Json req{{"model", "phone-s24u"},
                   {"messages", Json::array({{{"role", "user"}, {"content", "Stream me a solution"}}})},
                   {"reasoning_effort", "medium"},
                   {"stream", true},
                   {"max_tokens", 32}};
    const auto r = post_chat(srv.port(), req);
    CHECK(r.status == 200);
    CHECK(r.header("x-ingine-tier") == "desktop");
    CHECK(r.body.find("[desktop]") != std::string::npos);
    CHECK(r.body.find("data: [DONE]") != std::string::npos);
  }

  // 2) Streaming SSE fallback to local phone when desktop returns 503 before any SSE byte is committed
  desktop.fail_status.store(503);
  {
    const Json req{{"model", "phone-s24u"},
                   {"messages", Json::array({{{"role", "user"}, {"content", "Stream fallback test"}}})},
                   {"reasoning_effort", "medium"},
                   {"stream", true},
                   {"max_tokens", 32}};
    const auto r = post_chat(srv.port(), req);
    CHECK(r.status == 200);
    CHECK(r.header("x-ingine-tier") == "phone");
    CHECK(r.header("x-ingine-requested-tier") == "desktop");
    CHECK(r.body.find("data: [DONE]") != std::string::npos);
  }

  // 3) Benign low-char-count prompt whose ACTUAL tokenized length exceeds local max_model_len (128)
  //    (each single-byte word + space tokenizes into 2 byte-BPE tokens -> ~169 tokens in only ~300 chars,
  //     where chars/4 = 75 < 128 would have misrouted to phone_simple_turn and returned HTTP 400!).
  {
    std::string benign_prompt;
    for (int i = 0; i < 82; ++i) {
      if (i > 0) benign_prompt.push_back(' ');
      benign_prompt.push_back(static_cast<char>('a' + (i % 26)));
      benign_prompt.push_back(static_cast<char>('0' + (i % 10)));
    }
    CHECK(benign_prompt.size() < 320u);  // chars/4 < 80, strictly below local_max_model_len=128
    const Json req{{"model", "phone-s24u"},
                   {"messages", Json::array({{{"role", "user"}, {"content", benign_prompt}}})},
                   {"max_tokens", 32}};
    const auto r = post_chat(srv.port(), req);
    CHECK(r.status == 200);
    CHECK(r.header("x-ingine-tier") == "home_server");
    CHECK(r.header("x-ingine-route-reason") == "home_server_exceeds_local_ctx");
    CHECK(home.last_model == "quincy-longctx");
  }

  // 4) SSE upstream returning 200 text/event-stream with ZERO body bytes must fall back cleanly (not return empty 200!)
  desktop.fail_status.store(0);
  desktop.sse_mode.store(1);
  {
    const Json req{{"model", "phone-s24u"},
                   {"messages", Json::array({{{"role", "user"}, {"content", "Empty SSE fallback"}}})},
                   {"reasoning_effort", "medium"},
                   {"stream", true},
                   {"max_tokens", 16}};
    const auto r = post_chat(srv.port(), req);
    CHECK(r.status == 200);
    CHECK(r.header("x-ingine-tier") == "phone");
    CHECK(r.header("x-ingine-requested-tier") == "desktop");
    CHECK(r.header("x-ingine-route-reason").find("desktop_empty_sse") != std::string::npos);
    CHECK(r.body.find("data: [DONE]") != std::string::npos);
  }

  // 5) SSE upstream returning 200 text/event-stream with invalid non-SSE body must fall back cleanly
  desktop.sse_mode.store(2);
  {
    const Json req{{"model", "phone-s24u"},
                   {"messages", Json::array({{{"role", "user"}, {"content", "Invalid SSE fallback"}}})},
                   {"reasoning_effort", "medium"},
                   {"stream", true},
                   {"max_tokens", 16}};
    const auto r = post_chat(srv.port(), req);
    CHECK(r.status == 200);
    CHECK(r.header("x-ingine-tier") == "phone");
    CHECK(r.header("x-ingine-route-reason").find("desktop_invalid_sse") != std::string::npos);
    CHECK(r.body.find("data: [DONE]") != std::string::npos);
  }

  // 6) Midstream drop (1 valid SSE chunk then closes WITHOUT data: [DONE]) must NOT appear as clean completion
  desktop.sse_mode.store(3);
  {
    const Json req{{"model", "phone-s24u"},
                   {"messages", Json::array({{{"role", "user"}, {"content", "Midstream drop check"}}})},
                   {"reasoning_effort", "medium"},
                   {"stream", true},
                   {"max_tokens", 16}};
    httplib::Client cli("127.0.0.1", srv.port());
    cli.set_read_timeout(10, 0);
    std::string received;
    httplib::Request hreq;
    hreq.method = "POST";
    hreq.path = "/v1/chat/completions";
    hreq.body = req.dump();
    hreq.set_header("Content-Type", "application/json");
    hreq.content_receiver = [&](const char* data, std::size_t len, std::uint64_t, std::uint64_t) {
      received.append(data, len);
      return true;
    };
    auto r = cli.send(hreq);
    // Because the relay returns false without sink.done(), cpp-httplib omits the final 0-length chunk terminator,
    // causing an HTTP/1.1 client to report a transport/read error rather than a clean completion!
    CHECK(!r || received.find("data: [DONE]") == std::string::npos);
    CHECK(!r);  // strict transport-level error signaling on midstream drop
  }

  // 7) Bounded-queue backpressure + client-abort cancellation on high-volume upstream SSE flood
  desktop.sse_mode.store(4);
  {
    const Json req{{"model", "phone-s24u"},
                   {"messages", Json::array({{{"role", "user"}, {"content", "Flood abort check"}}})},
                   {"reasoning_effort", "medium"},
                   {"stream", true},
                   {"max_tokens", 16}};
    httplib::Client cli("127.0.0.1", srv.port());
    cli.set_read_timeout(10, 0);
    int recv_calls = 0;
    httplib::Request hreq;
    hreq.method = "POST";
    hreq.path = "/v1/chat/completions";
    hreq.body = req.dump();
    hreq.set_header("Content-Type", "application/json");
    hreq.content_receiver = [&](const char*, std::size_t, std::uint64_t, std::uint64_t) {
      ++recv_calls;
      return recv_calls < 2;  // abort downstream client immediately after first chunk
    };
    (void)cli.send(hreq);
    CHECK(recv_calls >= 1);
    // Give server a moment to propagate client abort to upstream and verify server stays healthy!
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    CHECK(desktop.sse_flood_chunks_sent.load() < 150);
    desktop.sse_mode.store(0);
    const auto health = get_health(srv.port());
    CHECK(health.status == 200);
  }

  // 8) SSE event-dispatch boundary checks:
  //    (a) EOF after `data: [DONE]\n` without trailing blank line (zero dispatched SSE events) -> falls back to phone
  desktop.sse_mode.store(5);
  {
    const Json req{{"model", "phone-s24u"},
                   {"messages", Json::array({{{"role", "user"}, {"content", "Unterminated single SSE line"}}})},
                   {"reasoning_effort", "medium"},
                   {"stream", true},
                   {"max_tokens", 16}};
    const auto r = post_chat(srv.port(), req);
    CHECK(r.status == 200);
    CHECK(r.header("x-ingine-tier") == "phone");
    CHECK(r.header("x-ingine-requested-tier") == "desktop");
    CHECK(r.header("x-ingine-route-reason").find("desktop_empty_sse") != std::string::npos);
    CHECK(r.body.find("data: [DONE]") != std::string::npos);
  }
  //    (b) Complete first event + truncated `data: [DONE]\n` without trailing blank line -> incomplete transfer
  desktop.sse_mode.store(6);
  {
    const Json req{{"model", "phone-s24u"},
                   {"messages", Json::array({{{"role", "user"}, {"content", "Truncated DONE event"}}})},
                   {"reasoning_effort", "medium"},
                   {"stream", true},
                   {"max_tokens", 16}};
    httplib::Client cli("127.0.0.1", srv.port());
    cli.set_read_timeout(10, 0);
    httplib::Request hreq;
    hreq.method = "POST";
    hreq.path = "/v1/chat/completions";
    hreq.body = req.dump();
    hreq.set_header("Content-Type", "application/json");
    hreq.content_receiver = [](const char*, std::size_t, std::uint64_t, std::uint64_t) { return true; };
    auto r = cli.send(hreq);
    CHECK(!r);  // strict incomplete transfer because [DONE] was never dispatched by a blank line
  }
  //    (c) Properly delimited control split across chunks (retaining pending fields across chunks) -> clean HTTP 200
  desktop.sse_mode.store(7);
  {
    const Json req{{"model", "phone-s24u"},
                   {"messages", Json::array({{{"role", "user"}, {"content", "Delimited split SSE control"}}})},
                   {"reasoning_effort", "medium"},
                   {"stream", true},
                   {"max_tokens", 16}};
    const auto r = post_chat(srv.port(), req);
    CHECK(r.status == 200);
    CHECK(r.header("x-ingine-tier") == "desktop");
    CHECK(r.body.find("[desktop]") != std::string::npos);
    CHECK(r.body.find("data: [DONE]\n\n") != std::string::npos);
  }

  srv.stop();
  std::printf("PASS test_streaming_sse_and_exceeds_local_ctx\n");
}

}  // namespace

int main() {
  TempDir tmp("main");
  write_synthetic_inkling_dir(tmp.path);
  const ChatFormat fmt = ChatFormat::load(tmp.path);

  test_url_and_config_validation();
  test_default_off_zero_outbound(fmt);
  test_four_tier_continuous_session_and_step_down(fmt);
  test_paid_dc_gate_and_deterministic_fallbacks(fmt);
  test_streaming_sse_and_exceeds_local_ctx(fmt);

  std::printf("ALL serve_auto_scale_router TESTS PASSED\n");
  return 0;
}
