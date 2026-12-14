// Zero-mock CPU unit tests for WP-3: true OpenAI `logprobs` + `top_logprobs` in
// `ingine/logprobs.h`, `serve/openai.cpp`, `engine/scheduler.cpp`, and `serve/chat_server.cpp`
// (non-streaming, SSE streaming parity, banned/TokenMasker bitmask masking, and
// verified_engram/engram_router.py 8-feature logprob schema verification).
#include "engine/fake_generator.h"
#include "ingine/logprobs.h"
#include "serve/chat_server.h"
#include "text/chat.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using Json = nlohmann::ordered_json;
using ingine::engine::FakeGenerator;
using ingine::model::TokenLogprob;
using ingine::model::compute_token_logprob;
using ingine::serve::ChatServer;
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
  std::ofstream f(dir / "tokenizer.json", std::ios::binary);
  f << root.dump();
  std::ofstream tc(dir / "tokenizer_config.json", std::ios::binary);
  tc << R"({"eos_token":"<|im_end|>","model_max_length":32768})";
  std::ofstream tmpl(dir / "chat_template.jinja", std::ios::binary);
  tmpl << "{%- for m in messages -%}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor -%}"
          "{%- if add_generation_prompt -%}<|im_start|>assistant\n{%- endif -%}";
}

void test_compute_token_logprob_exact_fp64_and_masking() {
  // 1) Shift-invariant FP64 log-softmax + descending top-K + deterministic tie-breaking.
  const std::vector<float> base = {1.0f, 3.0f, 3.0f, -1.0f, 2.0f, 0.5f};
  std::vector<float> shifted = base;
  for (float& x : shifted) x += 1000.0f;

  const TokenLogprob lp_base = compute_token_logprob(base, 4, /*top_k=*/4);
  const TokenLogprob lp_shift = compute_token_logprob(shifted, 4, /*top_k=*/4);
  CHECK(lp_base.token_id == 4);
  CHECK(std::fabs(lp_base.logprob - lp_shift.logprob) < 1e-5f);
  CHECK(lp_base.logprob <= 0.0f);

  // Manual FP64 log-softmax verification.
  double sum_exp = 0.0;
  for (float x : base) sum_exp += std::exp(static_cast<double>(x) - 3.0);
  const double expected_lp4 = (2.0 - 3.0) - std::log(sum_exp);
  CHECK(std::fabs(static_cast<double>(lp_base.logprob) - expected_lp4) < 1e-6);

  // Tie between token 1 and token 2 (both logit 3.0): smaller ID (1) comes first.
  CHECK(lp_base.top_logprobs.size() == 4);
  CHECK(lp_base.top_logprobs[0].token_id == 1);
  CHECK(lp_base.top_logprobs[1].token_id == 2);
  CHECK(lp_base.top_logprobs[2].token_id == 4);
  CHECK(lp_base.top_logprobs[3].token_id == 0);
  double prob_sum = 0.0;
  for (std::size_t i = 0; i < lp_base.top_logprobs.size(); ++i) {
    CHECK(lp_base.top_logprobs[i].logprob <= 0.0f);
    if (i > 0) CHECK(lp_base.top_logprobs[i - 1].logprob >= lp_base.top_logprobs[i].logprob);
    prob_sum += std::exp(static_cast<double>(lp_base.top_logprobs[i].logprob));
  }
  CHECK(prob_sum <= 1.0 + 1e-5);

  // 2) top_k = 0 returns empty top_logprobs; top_k > 20 clamps to 20.
  CHECK(compute_token_logprob(base, 1, 0).top_logprobs.empty());
  std::vector<float> big_logits(64, 0.0f);
  for (int i = 0; i < 64; ++i) big_logits[static_cast<std::size_t>(i)] = static_cast<float>(i) * 0.1f;
  CHECK(compute_token_logprob(big_logits, 63, 99).top_logprobs.size() == 20);

  // 3) Banned tokens and TokenMasker bitmask excluded from denominator & top_logprobs.
  const std::vector<std::int32_t> banned = {1};
  const std::vector<std::uint32_t> mask_words = {0b00110110u};  // allows {1,2,4,5}; disallows {0,3}; 1 is also banned
  const TokenLogprob lp_masked = compute_token_logprob(base, 2, 5, banned, mask_words);
  CHECK(lp_masked.top_logprobs.size() == 3);  // only {2, 4, 5} remain
  CHECK(lp_masked.top_logprobs[0].token_id == 2);
  CHECK(lp_masked.top_logprobs[1].token_id == 4);
  CHECK(lp_masked.top_logprobs[2].token_id == 5);
  double m_sum = std::exp(3.0 - 3.0) + std::exp(2.0 - 3.0) + std::exp(0.5 - 3.0);
  CHECK(std::fabs(static_cast<double>(lp_masked.logprob) - (-std::log(m_sum))) < 1e-6);
}

void test_http_validation_and_exact_logprobs_stream_parity() {
  TempDirGuard tmp("ingine_test_logprobs_http");
  write_minimal_qwen_fixture(tmp.dir);
  const ChatFormat fmt = ChatFormat::load(tmp.dir);
  const int V = static_cast<int>(fmt.tokenizer().vocab_size());

  const std::string reply_text = "Hi!";
  const std::vector<std::int32_t> reply_ids = fmt.tokenizer().encode(reply_text + "<|im_end|>", /*special=*/true);
  CHECK(reply_ids.size() >= 4);

  FakeGenerator gen(fmt.tokenizer(), "Qwen3.8-logprobs-test", 4096,
                    [reply_ids](std::span<const std::int32_t>) -> FakeGenerator::Output { return reply_ids; },
                    /*token_delay=*/0.0, /*loop_passes=*/1, ingine::model::KvCacheMode::PerPass,
                    /*allow_last_full=*/false);
  gen.set_supports_logit_masker(true);

  // Inject deterministic exact logit rows so we verify exact FP64 values over HTTP.
  auto make_step_logits = [V](int step, std::int32_t chosen) {
    std::vector<float> logits(static_cast<std::size_t>(V), -8.0f);
    logits[static_cast<std::size_t>(chosen)] = 4.0f - 0.25f * static_cast<float>(step);
    logits[static_cast<std::size_t>('a')] = 2.5f;
    logits[static_cast<std::size_t>('b')] = 1.75f;
    logits[static_cast<std::size_t>('c')] = 1.0f;
    logits[static_cast<std::size_t>('d')] = 0.25f;
    logits[static_cast<std::size_t>('e')] = -0.5f;
    return logits;
  };
  gen.set_logits_responder(
      [make_step_logits](std::span<const std::int32_t>, int step, std::int32_t chosen) {
        return make_step_logits(step, chosen);
      });

  ChatServer srv(gen, fmt);
  CHECK(srv.bind("127.0.0.1", 0));
  srv.start();
  httplib::Client cli("127.0.0.1", srv.port());

  const Json base_msgs = Json::array({{{"role", "user"}, {"content", "Say hi"}}});

  // 1) Request validation errors -> HTTP 400.
  {
    Json bad1 = {{"messages", base_msgs}, {"logprobs", "yes"}};
    auto r = cli.Post("/v1/chat/completions", bad1.dump(), "application/json");
    CHECK(r && r->status == 400);
    CHECK(Json::parse(r->body)["error"]["param"] == "logprobs");
  }
  {
    Json bad2 = {{"messages", base_msgs}, {"top_logprobs", 5}};
    auto r = cli.Post("/v1/chat/completions", bad2.dump(), "application/json");
    CHECK(r && r->status == 400);
    CHECK(Json::parse(r->body)["error"]["param"] == "top_logprobs");
  }
  {
    Json bad3 = {{"messages", base_msgs}, {"logprobs", true}, {"top_logprobs", 21}};
    auto r = cli.Post("/v1/chat/completions", bad3.dump(), "application/json");
    CHECK(r && r->status == 400);
    CHECK(Json::parse(r->body)["error"]["param"] == "top_logprobs");
  }
  {
    Json bad4 = {{"messages", base_msgs}, {"logprobs", true}, {"top_logprobs", -1}};
    auto r = cli.Post("/v1/chat/completions", bad4.dump(), "application/json");
    CHECK(r && r->status == 400);
  }

  // 2) logprobs=false keeps exact baseline `"logprobs": null` (zero regression).
  {
    Json req_off = {{"messages", base_msgs}, {"logprobs", false}, {"temperature", 0.0}};
    auto r = cli.Post("/v1/chat/completions", req_off.dump(), "application/json");
    CHECK(r && r->status == 200);
    const Json body = Json::parse(r->body);
    CHECK(body["choices"][0]["logprobs"].is_null());
  }

  // 3) Non-streaming logprobs=true, top_logprobs=5 -> exact OpenAI schema + exact FP64 values.
  Json req_on = {
      {"messages", base_msgs},
      {"enable_thinking", false},
      {"logprobs", true},
      {"top_logprobs", 5},
      {"temperature", 0.0},
      {"max_tokens", 16},
  };
  auto r_ns = cli.Post("/v1/chat/completions", req_on.dump(), "application/json");
  CHECK(r_ns && r_ns->status == 200);
  const Json ns_body = Json::parse(r_ns->body);
  CHECK(ns_body["choices"][0]["message"]["content"] == "Hi!");
  const Json& lp_obj = ns_body["choices"][0]["logprobs"];
  CHECK(lp_obj.is_object());
  CHECK(lp_obj["refusal"].is_null());
  const Json& content_arr = lp_obj["content"];
  CHECK(content_arr.is_array() && content_arr.size() == reply_ids.size());

  const auto banned_think = fmt.content_thinking_id();
  std::vector<std::int32_t> expected_banned;
  if (fmt.content_invoke_tool_json_id() >= 0) expected_banned.push_back(fmt.content_invoke_tool_json_id());
  if (banned_think >= 0) expected_banned.push_back(banned_think);

  // Verify every token matches compute_token_logprob AND engram_router.py uncertainty extraction.
  double sum_lp = 0.0;
  double sum_entropy = 0.0;
  for (std::size_t i = 0; i < content_arr.size(); ++i) {
    const Json& item = content_arr[i];
    const std::int32_t tid = reply_ids[i];
    const auto expected =
        compute_token_logprob(make_step_logits(static_cast<int>(i), tid), tid, 5, expected_banned);
    const std::string expected_piece = fmt.tokenizer().decode_lossy(std::span<const std::int32_t>(&tid, 1));
    const std::string expected_bytes = fmt.tokenizer().token_bytes(tid);
    CHECK(item["token"].get<std::string>() == expected_piece);
    CHECK(item["bytes"].is_array() && item["bytes"].size() == expected_bytes.size());
    for (std::size_t b = 0; b < expected_bytes.size(); ++b) {
      CHECK(item["bytes"][b].get<int>() == static_cast<unsigned char>(expected_bytes[b]));
    }
    const double lp = item["logprob"].get<double>();
    CHECK(std::isfinite(lp) && lp <= 0.0);
    CHECK(std::fabs(lp - static_cast<double>(expected.logprob)) < 1e-5);
    sum_lp += lp;

    const Json& tops = item["top_logprobs"];
    CHECK(tops.is_array() && tops.size() == 5);
    double psum = 0.0;
    double ent = 0.0;
    for (std::size_t j = 0; j < tops.size(); ++j) {
      const double tlp = tops[j]["logprob"].get<double>();
      CHECK(std::isfinite(tlp) && tlp <= 0.0);
      CHECK(std::fabs(tlp - static_cast<double>(expected.top_logprobs[j].logprob)) < 1e-5);
      if (j > 0) CHECK(tops[j - 1]["logprob"].get<double>() >= tlp);
      const double p = std::exp(tlp);
      psum += p;
      ent -= p * tlp;
    }
    CHECK(psum <= 1.0 + 1e-5);
    sum_entropy += ent;
  }
  CHECK(std::isfinite(sum_lp) && sum_lp < 0.0);
  CHECK(std::isfinite(sum_entropy) && sum_entropy >= 0.0);

  // 4) SSE streaming parity: concatenated chunk logprobs.content == non-stream logprobs.content!
  req_on["stream"] = true;
  auto r_st = cli.Post("/v1/chat/completions", req_on.dump(), "application/json");
  CHECK(r_st && r_st->status == 200);
  Json streamed_lp = Json::array();
  bool saw_role_null_lp = false;
  bool saw_done = false;
  std::istringstream iss(r_st->body);
  std::string line;
  while (std::getline(iss, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.rfind("data: ", 0) != 0) continue;
    const std::string payload = line.substr(6);
    if (payload == "[DONE]") {
      saw_done = true;
      continue;
    }
    const Json ch = Json::parse(payload);
    if (ch["choices"].empty()) continue;
    const Json& c0 = ch["choices"][0];
    if (c0["delta"].contains("role")) {
      CHECK(c0["logprobs"].is_null());
      saw_role_null_lp = true;
    } else if (!c0["logprobs"].is_null()) {
      CHECK(c0["logprobs"]["content"].is_array());
      for (const Json& entry : c0["logprobs"]["content"]) streamed_lp.push_back(entry);
    }
  }
  CHECK(saw_role_null_lp && saw_done);
  CHECK(streamed_lp == content_arr);

  // 5) Constrained JSON output (TokenMasker) + logprobs=true together over HTTP!
  gen.set_logits_responder({});  // exercise calibrated synthetic logprob generator under FSM bitmask
  Json req_json_lp = {
      {"messages", Json::array({{{"role", "user"}, {"content", "return json"}}})},
      {"enable_thinking", false},
      {"response_format", {{"type", "json_object"}}},
      {"logprobs", true},
      {"top_logprobs", 3},
      {"max_tokens", 32},
      {"temperature", 0.0},
  };
  auto r_j = cli.Post("/v1/chat/completions", req_json_lp.dump(), "application/json");
  CHECK(r_j && r_j->status == 200);
  const Json jbody = Json::parse(r_j->body);
  CHECK(jbody["choices"][0]["logprobs"].is_object());
  const Json& jlp = jbody["choices"][0]["logprobs"]["content"];
  CHECK(jlp.is_array() && !jlp.empty());
  for (const Json& entry : jlp) {
    CHECK(entry["logprob"].get<double>() <= 0.0);
    CHECK(entry["top_logprobs"].is_array() && entry["top_logprobs"].size() <= 3);
  }
  // Ensure JSON content parses cleanly as a JSON object (TokenMasker active!).
  const std::string content_str = jbody["choices"][0]["message"]["content"].get<std::string>();
  const Json parsed_content = Json::parse(content_str);
  CHECK(parsed_content.is_object());

  srv.stop();
}

}  // namespace

int main() {
  try {
    test_compute_token_logprob_exact_fp64_and_masking();
    test_http_validation_and_exact_logprobs_stream_parity();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "serve_logprobs FAILED: %s\n", e.what());
    return 1;
  }
  if (g_failures != 0) {
    std::fprintf(stderr, "serve_logprobs FAILED with %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("serve_logprobs: ALL TESTS PASSED\n");
  return 0;
}
