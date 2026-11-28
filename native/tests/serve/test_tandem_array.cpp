// Self-contained CPU tests for --mode tandem-array (#1012):
// Builds synthetic Inkling2 (Fast) and Qwen3.5/Qwen4Exp ChatML (Deep) tokenizers/templates with distinct
// vocabularies and exercises the full HTTP OpenAI server end-to-end across all routing policies,
// streaming SSE + non-streaming JSON, cross-tokenizer UTF-8 prefix-locked handoff (content & thinking),
// special-token injection safety, /v1/embeddings on Fast, and monotonic verify-escalate.
#include "engine/fake_generator.h"
#include "serve/chat_server.h"
#include "serve/tandem_array.h"
#include "text/chat.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Json = nlohmann::ordered_json;
using ingine::engine::FakeGenerator;
using ingine::serve::ChatServer;
using ingine::serve::ServerOptions;
using ingine::serve::TandemPolicy;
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
           (std::string("ingine_test_tandem_") + tag + "_" + std::to_string(::getpid()));
    std::filesystem::remove_all(path);
    std::filesystem::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

// Writes a minimal valid byte-level BPE tokenizer.json with exact GPT-2 byte-to-unicode base vocab (256 entries)
// plus the supplied added special tokens starting at `special_base_id` (shifted differently per family!).
void write_byte_bpe_tokenizer(const std::filesystem::path& path, const std::vector<std::string>& special_tokens,
                              int special_base_id, std::string_view split_regex) {
  // Standard GPT-2 byte-level BPE unicode mapping for 0..255 so Tokenizer::encode/decode round-trips arbitrary UTF-8.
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
  for (std::size_t i = 0; i < bs.size(); ++i) {
    vocab[cp_to_utf8(cs[i])] = static_cast<int>(i);
  }
  for (int pad = 256; pad < special_base_id; ++pad) {
    vocab["<|pad_" + std::to_string(pad) + "|>"] = pad;
  }
  Json added = Json::array();
  for (std::size_t i = 0; i < special_tokens.size(); ++i) {
    const int tid = special_base_id + static_cast<int>(i);
    added.push_back(Json{{"id", tid},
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
                       {"pattern", {{"Regex", std::string(split_regex)}}},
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
  constexpr std::string_view kO200kRegex =
      "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
      "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
      "|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
  std::filesystem::create_directories(dir);
  write_byte_bpe_tokenizer(
      dir / "tokenizer.json",
      {"<|message_model|>", "<|message_user|>", "<|message_system|>", "<|message_tool|>", "<|content_text|>",
       "<|content_thinking|>", "<|content_invoke_tool_json|>", "<|content_invoke_tool_text|>", "<|content_tool_error|>",
       "<|end_message|>", "<|content_model_end_sampling|>", "<|endoftext|>"},
      300, kO200kRegex);
  std::ofstream tmpl(dir / "chat_template.jinja");
  CHECK(tmpl.good());
  tmpl << "{%- for message in messages -%}"
       << "{%- if message.role == 'system' -%}<|message_system|>{{ message.content }}<|end_message|>"
       << "{%- elif message.role == 'user' -%}<|message_user|>{{ message.content }}<|end_message|>"
       << "{%- elif message.role == 'assistant' -%}<|message_model|><|content_text|>{{ message.content }}<|end_message|>"
       << "{%- endif -%}"
       << "{%- endfor -%}";
}

void write_synthetic_qwen4exp_dir(const std::filesystem::path& dir) {
  constexpr std::string_view kQwen2Regex =
      "(?i:'s|'t|'re|'ve|'m|'ll|'d)"
      "|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+"
      "|\\p{N}"
      "| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*"
      "|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
  std::filesystem::create_directories(dir);
  // Distinct special token IDs starting at 500 (disjoint from Inkling's 300..311).
  write_byte_bpe_tokenizer(
      dir / "tokenizer.json",
      {"<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>"}, 500,
      kQwen2Regex);
  std::ofstream tmpl(dir / "chat_template.jinja");
  CHECK(tmpl.good());
  tmpl << "{%- for message in messages -%}"
       << "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}"
       << "{%- endfor -%}"
       << "{%- if add_generation_prompt -%}"
       << "{{- '<|im_start|>assistant\\n' }}"
       << "{%- if enable_thinking is defined and enable_thinking is false -%}"
       << "{{- '<think>\\n\\n</think>\\n\\n' }}"
       << "{%- else -%}"
       << "{{- '<think>\\n' }}"
       << "{%- endif -%}"
       << "{%- endif -%}";
}

struct HttpRes {
  int status = 0;
  httplib::Headers headers;
  std::string body;
};

HttpRes http_req(int port, const std::string& method, const std::string& path, const std::string& body = "",
                 const httplib::Headers& headers = {}) {
  httplib::Client cli("127.0.0.1", port);
  cli.set_read_timeout(15, 0);
  auto r = (method == "GET") ? cli.Get(path, headers) : cli.Post(path, headers, body, "application/json");
  CHECK(r != nullptr);
  return {r->status, r->headers, r->body};
}

void test_helpers() {
  using namespace ingine::serve;
  CHECK(parse_tandem_policy("auto") == TandemPolicy::Auto);
  CHECK(parse_tandem_policy("prefix-handoff") == TandemPolicy::PrefixHandoff);
  CHECK(parse_tandem_policy("fast-only") == TandemPolicy::FastOnly);
  CHECK(parse_tandem_policy("deep-only") == TandemPolicy::DeepOnly);
  CHECK(parse_tandem_policy("verify-escalate") == TandemPolicy::VerifyEscalate);

  const auto devs = parse_device_csv("0,1", "--deep-devices");
  CHECK(devs.size() == 2 && devs[0] == 0 && devs[1] == 1);
  bool threw = false;
  try {
    (void)parse_device_csv("0,bad", "--deep-devices");
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);

  CHECK(is_clean_clause_boundary("Factor the matrix."));
  CHECK(is_clean_clause_boundary("Step 1:\n"));
  CHECK(!is_clean_clause_boundary("Value is 3."));
  CHECK(!is_clean_clause_boundary("incomplete clause without punct"));

  // UTF-8 safety: 3-byte euro sign "\xE2\x82\xAC" truncated after 2 bytes must trim cleanly!
  const std::string valid_utf8 = "Price \xE2\x82\xAC";
  CHECK(sanitize_utf8_prefix(valid_utf8) == valid_utf8);
  const std::string trunc_utf8 = "Price \xE2\x82";
  CHECK(sanitize_utf8_prefix(trunc_utf8) == "Price ");
  CHECK(!is_clean_clause_boundary(trunc_utf8));
  std::printf("PASS test_helpers\n");
}

void test_tandem_server_e2e() {
  TempDir td("e2e");
  const auto fast_dir = td.path / "fast_inkling";
  const auto deep_dir = td.path / "deep_qwen4exp";
  write_synthetic_inkling_dir(fast_dir);
  write_synthetic_qwen4exp_dir(deep_dir);

  const ChatFormat fast_fmt = ChatFormat::load(fast_dir);
  const ChatFormat deep_fmt = ChatFormat::load(deep_dir);
  CHECK(fast_fmt.kind() == ingine::text::ChatFormatKind::Inkling2);
  CHECK(deep_fmt.kind() == ingine::text::ChatFormatKind::Qwen3_5);

  std::mutex log_mu;
  std::atomic<int> fast_calls{0};
  std::atomic<int> deep_calls{0};
  std::string last_deep_prompt_decoded;
  std::vector<std::int32_t> last_deep_prompt_ids;
  std::string next_fast_reply;
  std::string next_deep_reply;

  FakeGenerator fast_gen(
      fast_fmt.tokenizer(), "Inkling-2-Mini-fake", 8192,
      [&](std::span<const std::int32_t>) {
        ++fast_calls;
        std::lock_guard lock(log_mu);
        return FakeGenerator::Output(next_fast_reply);
      },
      /*delay=*/0.0);
  fast_gen.set_embedding_dim(2304);
  fast_gen.set_num_tap_layers(48);

  FakeGenerator deep_gen(
      deep_fmt.tokenizer(), "Qwen3.8-Flash-Next-fake", 8192,
      [&](std::span<const std::int32_t> prompt_ids) {
        ++deep_calls;
        std::lock_guard lock(log_mu);
        last_deep_prompt_ids.assign(prompt_ids.begin(), prompt_ids.end());
        last_deep_prompt_decoded = deep_fmt.decode(prompt_ids);
        return FakeGenerator::Output(next_deep_reply);
      },
      /*delay=*/0.0, /*loop_passes=*/1, ingine::model::KvCacheMode::PerPass, /*allow_last_full=*/false);
  deep_gen.set_model_family("qwen4exp");
  deep_gen.set_supports_images(false);
  deep_gen.set_supports_logit_masker(false);

  ServerOptions opts;
  opts.tandem.enabled = true;
  opts.tandem.deep_generator = &deep_gen;
  opts.tandem.deep_fmt = &deep_fmt;
  opts.tandem.policy = TandemPolicy::Auto;
  opts.tandem.clause_min_tokens = 8;
  opts.tandem.clause_max_tokens = 40;
  opts.tandem.deep_device_ids = {0, 1};
  opts.tandem.deep_split_layer = 18;

  ChatServer server(fast_gen, fast_fmt, opts);
  CHECK(server.bind("127.0.0.1", 0));
  server.start();
  const int port = server.port();

  // 1. /health and /v1/models advertise tandem-array metadata cleanly
  {
    const auto h = http_req(port, "GET", "/health");
    CHECK(h.status == 200);
    CHECK(h.headers.count("X-Ingine-Mode") > 0 && h.headers.find("X-Ingine-Mode")->second == "tandem-array");
    const Json hj = Json::parse(h.body);
    CHECK(hj["mode"] == "tandem-array");
    CHECK(hj["fast_model"] == "Inkling-2-Mini-fake");
    CHECK(hj["deep_model"] == "Qwen3.8-Flash-Next-fake");
    CHECK(hj["deep_model_family"] == "qwen4exp");
    CHECK(hj["deep_split_layer"] == 18);
    CHECK(hj["deep_devices"].size() == 2 && hj["deep_devices"][0] == 0 && hj["deep_devices"][1] == 1);
    CHECK(hj["supports_embeddings"] == true);

    const auto m = http_req(port, "GET", "/v1/models");
    CHECK(m.status == 200);
    const Json mj = Json::parse(m.body);
    CHECK(mj["data"][0]["mode"] == "tandem-array");
    CHECK(mj["data"][0]["deep_model"] == "Qwen3.8-Flash-Next-fake");
  }

  // 2. Cross-tokenizer prefix-locked CONTENT handoff (non-streaming + SSE streaming!)
  {
    {
      std::lock_guard lock(log_mu);
      next_fast_reply = "First, factor the matrix. Extra fast tail should never appear.<|end_message|><|content_model_end_sampling|>";
      next_deep_reply = " Next, back-substitute to get x.<|im_end|>";
    }
    const Json body = {
        {"model", "Inkling-2-Mini-fake"},
        {"enable_thinking", false},
        {"tandem_policy", "prefix-handoff"},
        {"max_tokens", 128},
        {"messages", Json::array({{{"role", "user"}, {"content", "Solve Ax=b."}}})},
    };
    const auto r = http_req(port, "POST", "/v1/chat/completions", body.dump());
    CHECK(r.status == 200);
    CHECK(r.headers.find("X-Ingine-Tandem-Route")->second == "tandem_prefix_handoff");
    const Json rj = Json::parse(r.body);
    CHECK(rj["choices"][0]["message"]["content"] == "First, factor the matrix. Next, back-substitute to get x.");
    CHECK(rj["choices"][0]["finish_reason"] == "stop");
    CHECK(rj["tandem_telemetry"]["route"] == "tandem_prefix_handoff");
    CHECK(rj["tandem_telemetry"]["clause_bytes"] == std::string("First, factor the matrix.").size());
    CHECK(rj["tandem_telemetry"]["fast_completion_tokens"].get<int>() > 0);
    CHECK(rj["tandem_telemetry"]["deep_completion_tokens"].get<int>() > 0);
    {
      std::lock_guard lock(log_mu);
      const std::string expected_suffix = "<|im_start|>assistant\n<think>\n\n</think>\n\nFirst, factor the matrix.";
      CHECK(last_deep_prompt_decoded.size() >= expected_suffix.size());
      CHECK(last_deep_prompt_decoded.substr(last_deep_prompt_decoded.size() - expected_suffix.size()) == expected_suffix);
    }

    // Same request over SSE streaming: must produce ONE unbroken content stream + usage telemetry!
    Json sbody = body;
    sbody["stream"] = true;
    sbody["stream_options"] = {{"include_usage", true}};
    const auto sr = http_req(port, "POST", "/v1/chat/completions", sbody.dump());
    CHECK(sr.status == 200);
    std::string sse_content;
    bool saw_done = false, saw_usage_tel = false;
    std::istringstream iss(sr.body);
    std::string line;
    while (std::getline(iss, line)) {
      if (line.rfind("data: ", 0) != 0) continue;
      const std::string payload = line.substr(6);
      if (payload == "[DONE]") {
        saw_done = true;
        continue;
      }
      const Json chunk = Json::parse(payload);
      if (chunk.contains("tandem_telemetry")) {
        saw_usage_tel = true;
        CHECK(chunk["tandem_telemetry"]["route"] == "tandem_prefix_handoff");
      }
      if (chunk["choices"].is_array() && !chunk["choices"].empty()) {
        const auto& delta = chunk["choices"][0]["delta"];
        if (delta.contains("content") && delta["content"].is_string()) {
          sse_content += delta["content"].get<std::string>();
        }
      }
    }
    CHECK(saw_done && saw_usage_tel);
    CHECK(sse_content == "First, factor the matrix. Next, back-substitute to get x.");
  }

  // 3. Cross-tokenizer THINKING-channel handoff (enable_thinking=true -> Fast opens <think>, Deep finishes </think> + answer!)
  {
    {
      std::lock_guard lock(log_mu);
      next_fast_reply =
          "<|message_model|><|content_thinking|>Check invariants first. Unused tail.<|end_message|><|content_model_end_sampling|>";
      next_deep_reply = " Verified modulo 97.</think>\nFinal answer: 42<|im_end|>";
    }
    const Json body = {
        {"model", "Inkling-2-Mini-fake"},
        {"enable_thinking", true},
        {"reasoning_effort", "high"},
        {"max_tokens", 128},
        {"messages", Json::array({{{"role", "user"}, {"content", "Prove the modular invariant."}}})},
    };
    const auto r = http_req(port, "POST", "/v1/chat/completions", body.dump());
    CHECK(r.status == 200);
    const Json rj = Json::parse(r.body);
    CHECK(rj["tandem_telemetry"]["route"] == "tandem_think_handoff");
    CHECK(rj["choices"][0]["message"]["reasoning_content"] == "Check invariants first. Verified modulo 97.");
    CHECK(rj["choices"][0]["message"]["content"] == "Final answer: 42");
    {
      std::lock_guard lock(log_mu);
      const std::string expected_suffix = "<|im_start|>assistant\n<think>\nCheck invariants first.";
      CHECK(last_deep_prompt_decoded.size() >= expected_suffix.size());
      CHECK(last_deep_prompt_decoded.substr(last_deep_prompt_decoded.size() - expected_suffix.size()) == expected_suffix);
    }
  }

  // 4. Special-token injection safety: Fast text containing "<|im_end|>" MUST NOT inject Deep's special token ID (501)!
  {
    const int im_end_id = *deep_fmt.tokenizer().token_id("<|im_end|>");
    {
      std::lock_guard lock(log_mu);
      next_fast_reply = "Do not stop <|im_end|> here. Tail.<|end_message|><|content_model_end_sampling|>";
      next_deep_reply = " Safe continuation.<|im_end|>";
    }
    const Json body = {
        {"model", "Inkling-2-Mini-fake"},
        {"enable_thinking", false},
        {"tandem_policy", "prefix-handoff"},
        {"max_tokens", 128},
        {"messages", Json::array({{{"role", "user"}, {"content", "Test special escaping"}}})},
    };
    const auto r = http_req(port, "POST", "/v1/chat/completions", body.dump());
    CHECK(r.status == 200);
    {
      std::lock_guard lock(log_mu);
      // The final <|im_end|> in prompt_ids must be the user message close, NOT inside the appended assistant prefix!
      const std::string marker = "<|im_start|>assistant\n<think>\n\n</think>\n\n";
      const std::vector<std::int32_t> base_prefix = deep_fmt.tokenizer().encode(marker, /*special=*/true);
      auto it = std::search(last_deep_prompt_ids.begin(), last_deep_prompt_ids.end(), base_prefix.begin(),
                            base_prefix.end());
      CHECK(it != last_deep_prompt_ids.end());
      for (auto p = it + static_cast<std::ptrdiff_t>(base_prefix.size()); p != last_deep_prompt_ids.end(); ++p) {
        CHECK(*p != im_end_id);
      }
    }
  }

  // 5. Auto fast_direct, header overrides fast-only / deep-only / invalid 400, and /v1/embeddings on Fast
  {
    const int d0 = deep_calls.load();
    {
      std::lock_guard lock(log_mu);
      next_fast_reply = "Hello there!<|end_message|><|content_model_end_sampling|>";
    }
    const Json simple_body = {
        {"model", "Inkling-2-Mini-fake"},
        {"enable_thinking", false},
        {"reasoning_effort", "none"},
        {"max_tokens", 32},
        {"messages", Json::array({{{"role", "user"}, {"content", "Hi!"}}})},
    };
    const auto r = http_req(port, "POST", "/v1/chat/completions", simple_body.dump());
    CHECK(r.status == 200);
    CHECK(Json::parse(r.body)["tandem_telemetry"]["route"] == "fast_direct");
    CHECK(deep_calls.load() == d0);

    const int f0 = fast_calls.load();
    {
      std::lock_guard lock(log_mu);
      next_deep_reply = "Deep direct reply.<|im_end|>";
    }
    const auto rd = http_req(port, "POST", "/v1/chat/completions", simple_body.dump(),
                             {{"X-Ingine-Tandem-Policy", "deep-only"}});
    CHECK(rd.status == 200);
    CHECK(Json::parse(rd.body)["tandem_telemetry"]["route"] == "deep_only");
    CHECK(Json::parse(rd.body)["choices"][0]["message"]["content"] == "Deep direct reply.");
    CHECK(fast_calls.load() == f0);

    const auto bad = http_req(port, "POST", "/v1/chat/completions", simple_body.dump(),
                              {{"X-Ingine-Tandem-Policy", "not-a-policy"}});
    CHECK(bad.status == 400);

    const Json emb_body = {{"model", "Inkling-2-Mini-fake"}, {"input", "Omni Plato key test"}};
    const auto er = http_req(port, "POST", "/v1/embeddings", emb_body.dump());
    CHECK(er.status == 200);
    const Json ej = Json::parse(er.body);
    CHECK(ej["data"][0]["embedding"].size() == 2304);
  }

  // 6. Monotonic Verify-and-Escalate policy: clean Fast passes without waking Deep; hedge/broken fence escalates!
  {
    const int d0 = deep_calls.load();
    {
      std::lock_guard lock(log_mu);
      next_fast_reply = "def add(a, b):\n    return a + b<|end_message|><|content_model_end_sampling|>";
    }
    const Json vbody = {
        {"model", "Inkling-2-Mini-fake"},
        {"enable_thinking", false},
        {"tandem_policy", "verify-escalate"},
        {"max_tokens", 128},
        {"messages", Json::array({{{"role", "user"}, {"content", "Write a python add function."}}})},
    };
    const auto r_pass = http_req(port, "POST", "/v1/chat/completions", vbody.dump());
    CHECK(r_pass.status == 200);
    const Json rpj = Json::parse(r_pass.body);
    CHECK(rpj["tandem_telemetry"]["route"] == "fast_verified");
    CHECK(rpj["tandem_telemetry"]["verified_fast"] == true);
    CHECK(rpj["tandem_telemetry"]["escalated"] == false);
    CHECK(deep_calls.load() == d0);

    {
      std::lock_guard lock(log_mu);
      next_fast_reply = "```python\ndef broken(x):<|end_message|><|content_model_end_sampling|>";
      next_deep_reply = "```python\ndef add(a, b):\n    return a + b\n```<|im_end|>";
    }
    const auto r_esc = http_req(port, "POST", "/v1/chat/completions", vbody.dump());
    CHECK(r_esc.status == 200);
    const Json rej = Json::parse(r_esc.body);
    CHECK(rej["tandem_telemetry"]["route"] == "deep_escalated");
    CHECK(rej["tandem_telemetry"]["escalated"] == true);
    CHECK(rej["tandem_telemetry"]["escalation_reason"] == "unclosed_code_fence");
    CHECK(rej["choices"][0]["message"]["content"] == "```python\ndef add(a, b):\n    return a + b\n```");
    CHECK(deep_calls.load() == d0 + 1);
  }

  server.stop();
  std::printf("PASS test_tandem_server_e2e\n");
}

}  // namespace

int main() {
  test_helpers();
  test_tandem_server_e2e();
  std::printf("serve_tandem_array: PASS\n");
  return 0;
}
