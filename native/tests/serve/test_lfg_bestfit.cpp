// SPDX-License-Identifier: Apache-2.0
// Deterministic CPU unit and end-to-end HTTP tests for LFG-v1.0-BestFit Live Opt-In Mode.
// Verifies:
//   1. Pinned lock provenance, SSRF loopback enforcement, and RMSNorm slot isolation validation.
//   2. Deterministic verifiers (non_empty, json_object, contains, exact_match, code_balanced,
//      call_end_call, ledger_consistent), SNARK-Kill, and strict Monotonic Keep-Best (r_to_w == 0).
//   3. Exact Toggle-OFF parity (0.000000 KLD logits + zero extra calls + zero outbound HTTP).
//   4. Full-KV T1/T4 sparse-poke retry (zero KV excision / immutable prompt_ids) + stateful JSON FSM refresh.
//   5. Verified Ledger CAS + SHA-256 chain integration & tamper fail-closed refusal.
//   6. 1-token Atlas/LFG-Critic-4B logprob router + isolated escalation + monotonic rejection + hop guard.
//   7. Hard fail-closed rejection of all 7 Brine Pool Nogoods (NOGOOD-LFG-01..07), shared RMSNorm,
//      per-request URLs, and streaming while LFG-v1.0-BestFit is active.
#include "engine/fake_generator.h"
#include "serve/chat_server.h"
#include "serve/lfg_bestfit.h"
#include "serve/verified_ledger_bridge.h"
#include "text/chat.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using Json = nlohmann::ordered_json;
using ingine::engine::FakeGenerator;
using ingine::serve::ChatServer;
using ingine::serve::LfgBestFitOptions;
using ingine::serve::LfgCandidateQuality;
using ingine::serve::LfgCriticResult;
using ingine::serve::LfgSparsePokeMode;
using ingine::serve::LfgVerifierMode;
using ingine::serve::MonotonicCandidateSelector;
using ingine::serve::ServerOptions;
using ingine::serve::VerifiedLedgerBridge;
using ingine::text::ChatFormat;

#define CHECK(cond)                                                                       \
  do {                                                                                    \
    if (!(cond)) {                                                                        \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond);       \
      std::exit(1);                                                                       \
    }                                                                                     \
  } while (0)

struct TempDir {
  std::filesystem::path path;
  explicit TempDir(const char* tag) {
    path = std::filesystem::temp_directory_path() /
           (std::string("ingine_test_lfg_bestfit_") + tag + "_" + std::to_string(::getpid()));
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
       << "{%- if message.role == 'system' -%}<|message_system|><|content_text|>{{ message.content }}<|end_message|>"
       << "{%- elif message.role == 'user' -%}<|message_user|><|content_text|>{{ message.content }}<|end_message|>"
       << "{%- elif message.role == 'assistant' -%}<|message_model|><|content_text|>{{ message.content }}<|end_message|>"
       << "{%- endif -%}"
       << "{%- endfor -%}";
}

std::string wrap_inkling_answer(std::string_view text) {
  return std::string("<|message_model|><|content_text|>") + std::string(text) +
         "<|end_message|><|content_model_end_sampling|>";
}

std::string wrap_inkling_tool_call(std::string_view name, std::string_view args_json) {
  return std::string("<|message_model|><|content_invoke_tool_json|>{\"name\":\"") + std::string(name) +
         "\",\"arguments\":" + std::string(args_json) + "}<|end_message|><|content_model_end_sampling|>";
}

struct MockOpenAiServer {
  std::atomic<int> hits{0};
  std::atomic<int> http_status{200};
  std::mutex mu;
  std::string last_auth;
  std::string last_hop_hdr;
  std::string last_lfg_toggle_hdr;
  std::string last_body_raw;
  std::vector<std::string> all_bodies;
  Json response_body;
  std::string raw_override;
  std::string redirect_location;
  std::function<void(const httplib::Request&, httplib::Response&)> custom_handler;
  httplib::Server server;
  int port = 0;
  std::thread thread;

  MockOpenAiServer() {
    server.Post("/v1/chat/completions", [this](const httplib::Request& req, httplib::Response& res) {
      hits.fetch_add(1);
      std::function<void(const httplib::Request&, httplib::Response&)> handler_copy;
      std::string resp_str;
      std::string redir;
      const int st = http_status.load();
      {
        std::lock_guard<std::mutex> lk(mu);
        last_auth = req.has_header("Authorization") ? req.get_header_value("Authorization") : "";
        last_hop_hdr =
            req.has_header("X-Ingine-Lfg-Bestfit-Hop") ? req.get_header_value("X-Ingine-Lfg-Bestfit-Hop") : "";
        last_lfg_toggle_hdr =
            req.has_header("X-Ingine-Lfg-Bestfit") ? req.get_header_value("X-Ingine-Lfg-Bestfit") : "";
        last_body_raw = req.body;
        all_bodies.push_back(req.body);
        handler_copy = custom_handler;
        redir = redirect_location;
        resp_str = !raw_override.empty() ? raw_override : response_body.dump();
      }
      if (handler_copy) {
        handler_copy(req, res);
        return;
      }
      if (!redir.empty()) {
        res.status = 302;
        res.set_header("Location", redir);
        res.set_content("redirect", "text/plain");
        return;
      }
      res.status = st;
      res.set_content(resp_str, "application/json");
    });
    port = server.bind_to_any_port("127.0.0.1");
    CHECK(port > 0);
    thread = std::thread([this] { server.listen_after_bind(); });
  }

  ~MockOpenAiServer() {
    server.stop();
    if (thread.joinable()) thread.join();
  }

  std::string base_url() const { return "http://127.0.0.1:" + std::to_string(port); }
};

void test_spec_lock_and_options_validation() {
  using namespace ingine::serve;
  CHECK(kLfgBestFitVersion == "LFG-v1.0-BestFit");
  CHECK(kLfgBestFitLockSha256.size() == 64u);
  CHECK(kLfgBrinePoolSha256.size() == 64u);
  CHECK(kLfgBestFitLockSha256 != kLfgBrinePoolSha256);
  CHECK(kLfgExcludedNogoodIds.size() == 7u);

  LfgBestFitOptions def;
  CHECK(!def.enabled);  // strictly default OFF
  CHECK(def.require_separate_rmsnorm_slot);
  validate_lfg_bestfit_options(def);

  auto expect_invalid = [](const LfgBestFitOptions& o) {
    bool threw = false;
    try {
      validate_lfg_bestfit_options(o);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);
  };

  {
    LfgBestFitOptions bad = def;
    bad.require_separate_rmsnorm_slot = false;
    expect_invalid(bad);
  }
  {
    LfgBestFitOptions bad = def;
    bad.max_retries = -1;
    expect_invalid(bad);
  }
  {
    LfgBestFitOptions bad = def;
    bad.max_retries = 5;
    expect_invalid(bad);
  }
  {
    LfgBestFitOptions bad = def;
    bad.critic_threshold = std::numeric_limits<double>::quiet_NaN();
    expect_invalid(bad);
  }
  {
    LfgBestFitOptions bad = def;
    bad.critic_threshold = 1.05;
    expect_invalid(bad);
  }
  {
    // SSRF guard: non-loopback rejected unless allow_remote_urls == true.
    LfgBestFitOptions bad = def;
    bad.critic.base_url = "http://192.168.1.50:8010";
    expect_invalid(bad);

    bad.allow_remote_urls = true;
    validate_lfg_bestfit_options(bad);
  }
  {
    // Embedded credentials forbidden.
    LfgBestFitOptions bad = def;
    bad.critic.base_url = "http://user:pass@127.0.0.1:8010";
    expect_invalid(bad);
  }
  {
    // Loopback IPv4/IPv6/localhost accepted cleanly.
    LfgBestFitOptions ok = def;
    ok.critic.base_url = "http://127.0.0.1:8010";
    ok.escalate.base_url = "http://localhost:8011";
    validate_lfg_bestfit_options(ok);
    CHECK(is_loopback_upstream_host("127.0.0.1"));
    CHECK(is_loopback_upstream_host("127.0.1.5"));
    CHECK(is_loopback_upstream_host("[::1]"));
    CHECK(is_loopback_upstream_host("LOCALHOST"));
    CHECK(!is_loopback_upstream_host("127.0.0.1.evil.com"));
    CHECK(!is_loopback_upstream_host("169.254.169.254"));
  }
}

void test_verifiers_snark_and_monotonic_selector() {
  using namespace ingine::serve;
  const std::vector<std::pair<std::string, std::string>> no_vars;

  // NonEmpty
  CHECK(evaluate_lfg_verifier(LfgVerifierMode::NonEmpty, "", "hello", false, no_vars).passed);
  CHECK(!evaluate_lfg_verifier(LfgVerifierMode::NonEmpty, "", "   \n\t ", false, no_vars).passed);
  CHECK(evaluate_lfg_verifier(LfgVerifierMode::NonEmpty, "", "", true, no_vars).passed);

  // JsonObject (strict duplicate key + object check)
  CHECK(evaluate_lfg_verifier(LfgVerifierMode::JsonObject, "", R"({"a":1,"b":"ok"})", false, no_vars).passed);
  CHECK(!evaluate_lfg_verifier(LfgVerifierMode::JsonObject, "", R"([1,2,3])", false, no_vars).passed);
  CHECK(!evaluate_lfg_verifier(LfgVerifierMode::JsonObject, "", R"({"a":1,"a":2})", false, no_vars).passed);
  CHECK(!evaluate_lfg_verifier(LfgVerifierMode::JsonObject, "", "{broken", false, no_vars).passed);

  // Contains & ExactMatch
  CHECK(evaluate_lfg_verifier(LfgVerifierMode::Contains, "42", "The answer is 42.", false, no_vars).passed);
  CHECK(!evaluate_lfg_verifier(LfgVerifierMode::Contains, "42", "The answer is 41.", false, no_vars).passed);
  CHECK(evaluate_lfg_verifier(LfgVerifierMode::ExactMatch, "42", "42", false, no_vars).passed);
  CHECK(!evaluate_lfg_verifier(LfgVerifierMode::ExactMatch, "42", "42 ", false, no_vars).passed);

  // CodeBalanced (language-aware fenced code: Python // & prefixes, Rust lifetimes, JS #fields, unmatched delimiters)
  CHECK(evaluate_lfg_verifier(
            LfgVerifierMode::CodeBalanced, "",
            "1) Here's the solution (it's clean):\n```python\ndef add(a, b):\n    # don't break (comment\n    return (a + b) // 2\nprint(f'{x}', b'(', r'(', u'(')\n```\n",
            false, no_vars)
            .passed);
  CHECK(evaluate_lfg_verifier(
            LfgVerifierMode::CodeBalanced, "",
            "```rust\n'outer: loop {\n    fn foo<'a>(x: &'a str) -> usize { x.len() }\n    break 'outer;\n}\n```\n",
            false, no_vars)
            .passed);
  CHECK(evaluate_lfg_verifier(LfgVerifierMode::CodeBalanced, "", "```bash\necho \"${#a[@]}\"\n```", false, no_vars)
            .passed);
  CHECK(evaluate_lfg_verifier(LfgVerifierMode::CodeBalanced, "",
                              "```javascript\nclass C { #x = 1; get() { return foo(this.#x); } }\n```", false, no_vars)
            .passed);
  CHECK(!evaluate_lfg_verifier(LfgVerifierMode::CodeBalanced, "", "```python\ndef f(x:\n    return x\n```", false,
                               no_vars)
             .passed);
  CHECK(!evaluate_lfg_verifier(LfgVerifierMode::CodeBalanced, "", "```rust\nfn foo<'a>(x: &'a str {\n}\n```", false,
                               no_vars)
             .passed);
  CHECK(!evaluate_lfg_verifier(LfgVerifierMode::CodeBalanced, "", "```python\ndef f(x): return x\n", false, no_vars)
             .passed);

  // CallEndCallBalanced (LIFO nesting)
  CHECK(evaluate_lfg_verifier(LfgVerifierMode::CallEndCallBalanced, "",
                              "[CALL:outer] [CALL:inner] 7 [END_CALL:inner] [END_CALL:outer]", false, no_vars)
            .passed);
  CHECK(!evaluate_lfg_verifier(LfgVerifierMode::CallEndCallBalanced, "",
                               "[CALL:outer] [CALL:inner] 7 [END_CALL:outer] [END_CALL:inner]", false, no_vars)
             .passed);
  CHECK(!evaluate_lfg_verifier(LfgVerifierMode::CallEndCallBalanced, "", "plain text without markers", false, no_vars)
             .passed);

  // M2: SNARK-Kill must NOT false-trigger on prose/code mentioning CALL or END_CALL outside CALL protocol mode
  CHECK(evaluate_lfg_snark_kill("CALL NOW FOR ASSISTANCE", false, std::string("stop"), false, 0, false).clean);
  CHECK(evaluate_lfg_snark_kill("Close each frame with END_CALL and CALL(x)", false, std::string("stop"), false, 0,
                                false)
            .clean);
  CHECK(!evaluate_lfg_snark_kill("[CALL:step1] truncated", false, std::string("stop"), false, 0, true).clean);
  CHECK(!evaluate_lfg_snark_kill("ok", false, std::string("stop"), /*stopped_by_loop=*/true, 0, false).clean);
  CHECK(!evaluate_lfg_snark_kill("ok", false, std::string("stop"), false, /*tool_loop_hits=*/1, false).clean);
  CHECK(!evaluate_lfg_snark_kill("ok", false, std::string("error"), false, 0, false).clean);
  CHECK(!evaluate_lfg_snark_kill("ok", false, std::string("content_filter"), false, 0, false).clean);
  CHECK(!evaluate_lfg_snark_kill("   ", false, std::string("stop"), false, 0, false).clean);

  // M4: LedgerConsistent fails closed with no grounding vars, checks token+decimal boundaries, rejects negations (incl. markdown) & partial matches
  CHECK(!evaluate_lfg_verifier(LfgVerifierMode::LedgerConsistent, "", "Any non-empty reply.", false, no_vars).passed);
  CHECK(!evaluate_lfg_verifier(LfgVerifierMode::LedgerConsistent, "ALPHA", "ALPHA", false, no_vars).passed);
  const std::vector<std::pair<std::string, std::string>> vars = {{"batch_id", "BX-7741"}};
  CHECK(evaluate_lfg_verifier(LfgVerifierMode::LedgerConsistent, "", "Verified batch BX-7741.", false, vars).passed);
  CHECK(!evaluate_lfg_verifier(LfgVerifierMode::LedgerConsistent, "", "Verified batch BX-77412.", false, vars).passed);
  CHECK(!evaluate_lfg_verifier(LfgVerifierMode::LedgerConsistent, "", "The batch is not BX-7741.", false, vars).passed);
  CHECK(!evaluate_lfg_verifier(LfgVerifierMode::LedgerConsistent, "", "The batch is not **BX-7741**.", false, vars)
             .passed);
  CHECK(!evaluate_lfg_verifier(LfgVerifierMode::LedgerConsistent, "", "batch_id != BX-7741", false, vars).passed);
  CHECK(!evaluate_lfg_verifier(LfgVerifierMode::LedgerConsistent, "", "Verified batch BX-0000.", false, vars).passed);
  const std::vector<std::pair<std::string, std::string>> num_var = {{"code", "9001"}};
  CHECK(!evaluate_lfg_verifier(LfgVerifierMode::LedgerConsistent, "", "Value is 9001.5.", false, num_var).passed);
  CHECK(evaluate_lfg_verifier(LfgVerifierMode::LedgerConsistent, "", "Value is 9001.", false, num_var).passed);
  const std::vector<std::pair<std::string, std::string>> two_vars = {{"batch_id", "BX-7741"}, {"slot", "ALPHA-9"}};
  CHECK(!evaluate_lfg_verifier(LfgVerifierMode::LedgerConsistent, "", "Verified batch BX-7741 only.", false, two_vars)
             .passed);
  CHECK(evaluate_lfg_verifier(LfgVerifierMode::LedgerConsistent, "", "Batch BX-7741 in slot ALPHA-9.", false, two_vars)
            .passed);

  // M3 & C3: MonotonicCandidateSelector total order (verifier_passed && snark_clean, verifier_passed, snark_clean, !truncated)
  {
    MonotonicCandidateSelector sel_order;
    LfgCandidateQuality dirty_pass;
    dirty_pass.attempt_index = 0;
    dirty_pass.verifier_passed = true;
    dirty_pass.snark_clean = false;
    dirty_pass.truncated = false;
    CHECK(sel_order.consider(dirty_pass));
    CHECK(sel_order.selected_attempt() == 0);

    // Passing + SNARK-clean + truncated MUST beat Passing + SNARK-dirty + non-truncated (fixes M3 contradiction).
    LfgCandidateQuality clean_trunc;
    clean_trunc.attempt_index = 1;
    clean_trunc.verifier_passed = true;
    clean_trunc.snark_clean = true;
    clean_trunc.truncated = true;
    CHECK(sel_order.consider(clean_trunc));
    CHECK(sel_order.selected_attempt() == 1);
  }

  MonotonicCandidateSelector sel;
  LfgCandidateQuality a0;
  a0.attempt_index = 0;
  a0.verifier_passed = false;
  a0.snark_clean = false;
  CHECK(sel.consider(a0));
  CHECK(sel.selected_attempt() == 0);
  CHECK(sel.snark_kills() == 1u);

  // Wrong -> Right commits cleanly
  LfgCandidateQuality a1;
  a1.attempt_index = 1;
  a1.verifier_passed = true;
  a1.snark_clean = true;
  a1.truncated = false;
  CHECK(sel.consider(a1));
  CHECK(sel.selected_attempt() == 1);
  CHECK(sel.w_to_r_commits() == 1u);

  // Right -> Wrong MUST BE REJECTED
  LfgCandidateQuality a2;
  a2.attempt_index = 2;
  a2.verifier_passed = false;
  a2.snark_clean = true;
  CHECK(!sel.consider(a2));
  CHECK(sel.selected_attempt() == 1);
  CHECK(sel.r_to_w_prevented() == 1u);

  // Right + Clean -> Right + SNARK-killed MUST BE REJECTED
  LfgCandidateQuality a3;
  a3.attempt_index = 3;
  a3.verifier_passed = true;
  a3.snark_clean = false;
  CHECK(!sel.consider(a3));
  CHECK(sel.selected_attempt() == 1);
  CHECK(sel.r_to_w_prevented() == 2u);

  // Right + Non-truncated -> Right + Truncated MUST BE REJECTED
  LfgCandidateQuality a4;
  a4.attempt_index = 4;
  a4.verifier_passed = true;
  a4.snark_clean = true;
  a4.truncated = true;
  CHECK(!sel.consider(a4));
  CHECK(sel.selected_attempt() == 1);
  CHECK(sel.r_to_w_prevented() == 3u);

  // C3: Critic-routed escalation tie WITHOUT critic re-score MUST BE REJECTED
  sel.attach_incumbent_critic_score(0.85);
  LfgCandidateQuality esc_unrescored;
  esc_unrescored.attempt_index = 5;
  esc_unrescored.source = "escalate";
  esc_unrescored.verifier_passed = true;
  esc_unrescored.snark_clean = true;
  esc_unrescored.truncated = false;
  CHECK(!sel.consider(esc_unrescored, /*escalated_after_critic_flag=*/true));
  CHECK(sel.selected_attempt() == 1);
  CHECK(sel.r_to_w_prevented() == 4u);

  // C3: Critic-routed escalation with equal/higher re-scored p_fail MUST BE REJECTED
  LfgCandidateQuality esc_worse = esc_unrescored;
  esc_worse.attempt_index = 6;
  esc_worse.critic_p_fail = 0.90;
  CHECK(!sel.consider(esc_worse, /*escalated_after_critic_flag=*/true));
  CHECK(sel.selected_attempt() == 1);
  CHECK(sel.r_to_w_prevented() == 5u);

  // C3 & MIN 13: Critic-routed escalation over a truncated passing incumbent STILL requires lower critic p_fail
  {
    MonotonicCandidateSelector sel_trunc;
    LfgCandidateQuality inc_trunc;
    inc_trunc.attempt_index = 0;
    inc_trunc.verifier_passed = true;
    inc_trunc.snark_clean = true;
    inc_trunc.truncated = true;
    CHECK(sel_trunc.consider(inc_trunc));
    sel_trunc.attach_incumbent_critic_score(0.80);

    LfgCandidateQuality esc_non_trunc_worse;
    esc_non_trunc_worse.attempt_index = 1;
    esc_non_trunc_worse.source = "escalate";
    esc_non_trunc_worse.verifier_passed = true;
    esc_non_trunc_worse.snark_clean = true;
    esc_non_trunc_worse.truncated = false;
    esc_non_trunc_worse.critic_p_fail = 0.85;
    CHECK(!sel_trunc.consider(esc_non_trunc_worse, /*escalated_after_critic_flag=*/true));
    CHECK(sel_trunc.selected_attempt() == 0);

    LfgCandidateQuality esc_non_trunc_better = esc_non_trunc_worse;
    esc_non_trunc_better.attempt_index = 2;
    esc_non_trunc_better.critic_p_fail = 0.10;
    CHECK(sel_trunc.consider(esc_non_trunc_better, /*escalated_after_critic_flag=*/true));
    CHECK(sel_trunc.selected_attempt() == 2);
  }

  // C3: Critic-routed escalation with strictly lower re-scored p_fail COMMITS
  LfgCandidateQuality esc_better = esc_unrescored;
  esc_better.attempt_index = 7;
  esc_better.critic_p_fail = 0.12;
  CHECK(sel.consider(esc_better, /*escalated_after_critic_flag=*/true));
  CHECK(sel.selected_attempt() == 7);
}

void test_critic_response_parser() {
  using namespace ingine::serve;
  // Calibrated 2-class softmax over top_logprobs
  const Json lp_pass = {
      {"choices",
       Json::array({{{"index", 0},
                     {"message", {{"role", "assistant"}, {"content", "PASS"}}},
                     {"logprobs",
                      {{"content",
                        Json::array({{{"token", "PASS"},
                                      {"logprob", -0.05},
                                      {"top_logprobs",
                                       Json::array({{{"token", "PASS"}, {"logprob", -0.05}},
                                                    {{"token", "FAIL"}, {"logprob", -3.00}}})}}})}}}}})}};
  const LfgCriticResult r1 = parse_lfg_critic_response(lp_pass);
  CHECK(r1.ok);
  CHECK(r1.score_source == "logprobs");
  const double exp_p_fail = std::exp(-3.00) / (std::exp(-0.05) + std::exp(-3.00));
  CHECK(std::fabs(r1.p_fail - exp_p_fail) < 1e-6);

  // Fallback token_text when top_logprobs absent
  const Json txt_fail = {
      {"choices", Json::array({{{"index", 0}, {"message", {{"role", "assistant"}, {"content", " FAIL "}}}}})}};
  const LfgCriticResult r2 = parse_lfg_critic_response(txt_fail);
  CHECK(r2.ok);
  CHECK(r2.score_source == "token_text");
  CHECK(r2.p_fail == 1.0);

  // Unparseable output fails closed
  const Json bad = {
      {"choices", Json::array({{{"index", 0}, {"message", {{"role", "assistant"}, {"content", "MAYBE"}}}}})}};
  const LfgCriticResult r3 = parse_lfg_critic_response(bad);
  CHECK(!r3.ok);
  CHECK(r3.error == "critic_unparseable_output");

  // MIN 7/9: Small recognized prob mass (< 0.05, e.g. 0.2% FAIL tail beside 99% OTHER) must NOT decide logprobs score
  const Json tiny_mass = {
      {"choices",
       Json::array({{{"index", 0},
                     {"message", {{"role", "assistant"}, {"content", "OTHER"}}},
                     {"logprobs",
                      {{"content",
                        Json::array({{{"token", "OTHER"},
                                      {"logprob", -0.01},
                                      {"top_logprobs",
                                       Json::array({{{"token", "OTHER"}, {"logprob", -0.01}},
                                                    {{"token", "FAIL"}, {"logprob", -6.2}}})}}})}}}}})}};
  const LfgCriticResult r4 = parse_lfg_critic_response(tiny_mass);
  CHECK(!r4.ok);
  CHECK(r4.error == "critic_unparseable_output");

  // M6 & C3: Tool call validation and critic candidate serialization
  CHECK(!validate_lfg_tool_calls(Json::array()));
  CHECK(!validate_lfg_tool_calls(Json::array({Json::object()})));
  CHECK(!validate_lfg_tool_calls(
      Json::array({{{"type", "function"}, {"function", {{"name", "lookup"}, {"arguments", "{bad json"}}}}})));
  const Json valid_tc = Json::array(
      {{{"id", "call_1"}, {"type", "function"}, {"function", {{"name", "lookup"}, {"arguments", R"({"k":1})"}}}}});
  CHECK(validate_lfg_tool_calls(valid_tc));
  const std::string formatted = format_lfg_candidate_for_critic("", valid_tc);
  CHECK(formatted.find("[TOOL_CALLS]") != std::string::npos);
  CHECK(formatted.find("lookup") != std::string::npos);
}

void test_toggle_off_exact_parity_http(const ChatFormat& fmt) {
  MockOpenAiServer trap_critic;
  MockOpenAiServer trap_escalate;
  trap_critic.response_body = {{"choices", Json::array({{{"message", {{"content", "FAIL"}}}}})}};
  trap_escalate.response_body = {{"choices", Json::array({{{"message", {{"content", "escalated"}}}}})}};

  const int vocab_n = int(fmt.tokenizer().vocab_size());
  auto make_logits_fn = [vocab_n](std::span<const int32_t>, int step, int32_t tok) -> std::vector<float> {
    std::vector<float> logits(static_cast<std::size_t>(vocab_n), -4.0f);
    if (tok >= 0 && tok < vocab_n) logits[static_cast<std::size_t>(tok)] = 2.5f + 0.01f * float(step);
    logits[static_cast<std::size_t>((tok + 1) % vocab_n)] = 1.25f;
    logits[static_cast<std::size_t>((tok + 2) % vocab_n)] = 0.50f;
    return logits;
  };

  // Server A: strictly default-OFF
  FakeGenerator gen_a(fmt.tokenizer(), "lfg-test-model", 4096,
                      [](std::span<const int32_t>) -> FakeGenerator::Output {
                        return wrap_inkling_answer("deterministic baseline reply");
                      });
  gen_a.set_logits_responder(make_logits_fn);
  ServerOptions opts_a;
  opts_a.lfg_bestfit.enabled = false;
  opts_a.lfg_bestfit.critic.base_url = trap_critic.base_url();
  opts_a.lfg_bestfit.escalate.base_url = trap_escalate.base_url();
  ChatServer srv_a(gen_a, fmt, opts_a);
  CHECK(srv_a.bind("127.0.0.1", 0));
  srv_a.start();

  // Server B: opt-in server default ON, overridden OFF per request
  FakeGenerator gen_b(fmt.tokenizer(), "lfg-test-model", 4096,
                      [](std::span<const int32_t>) -> FakeGenerator::Output {
                        return wrap_inkling_answer("deterministic baseline reply");
                      });
  gen_b.set_logits_responder(make_logits_fn);
  ServerOptions opts_b;
  opts_b.lfg_bestfit.enabled = true;
  opts_b.lfg_bestfit.critic.base_url = trap_critic.base_url();
  opts_b.lfg_bestfit.escalate.base_url = trap_escalate.base_url();
  ChatServer srv_b(gen_b, fmt, opts_b);
  CHECK(srv_b.bind("127.0.0.1", 0));
  srv_b.start();

  httplib::Client cli_a("127.0.0.1", srv_a.port());
  httplib::Client cli_b("127.0.0.1", srv_b.port());

  const Json base_req = {{"model", "lfg-test-model"},
                         {"messages", Json::array({{{"role", "user"}, {"content", "Hello world"}}})},
                         {"temperature", 0.0},
                         {"logprobs", true},
                         {"top_logprobs", 3}};
  const auto res_a = cli_a.Post("/v1/chat/completions", base_req.dump(), "application/json");
  CHECK(res_a && res_a->status == 200);
  const Json ja = Json::parse(res_a->body);
  CHECK(!ja.contains("lfg_bestfit_trace"));
  CHECK(ja["choices"][0]["message"]["content"] == "deterministic baseline reply");
  CHECK(ja["choices"][0]["logprobs"].is_object());
  CHECK(!ja["choices"][0]["logprobs"]["content"].empty());
  CHECK(gen_a.calls().size() == 1u);

  // Toggle-OFF via JSON boolean on LFG-enabled server
  Json req_b_json = base_req;
  req_b_json["lfg_bestfit"] = false;
  const auto res_b1 = cli_b.Post("/v1/chat/completions", req_b_json.dump(), "application/json");
  CHECK(res_b1 && res_b1->status == 200);
  CHECK(res_b1->get_header_value("X-Ingine-Lfg-Bestfit") == "off");
  const Json jb1 = Json::parse(res_b1->body);
  CHECK(!jb1.contains("lfg_bestfit_trace"));
  CHECK(jb1["choices"][0]["message"] == ja["choices"][0]["message"]);
  CHECK(jb1["choices"][0]["logprobs"] == ja["choices"][0]["logprobs"]);

  // Toggle-OFF via HTTP header on LFG-enabled server
  httplib::Headers hdr_off = {{"X-Ingine-Lfg-Bestfit", "off"}};
  const auto res_b2 = cli_b.Post("/v1/chat/completions", hdr_off, base_req.dump(), "application/json");
  CHECK(res_b2 && res_b2->status == 200);
  CHECK(res_b2->get_header_value("X-Ingine-Lfg-Bestfit") == "off");
  const Json jb2 = Json::parse(res_b2->body);
  CHECK(!jb2.contains("lfg_bestfit_trace"));
  CHECK(jb2["choices"][0]["message"] == ja["choices"][0]["message"]);
  CHECK(jb2["choices"][0]["logprobs"] == ja["choices"][0]["logprobs"]);
  CHECK(gen_b.calls().size() == 2u);
  CHECK(gen_a.calls()[0].prompt_ids == gen_b.calls()[0].prompt_ids);
  CHECK(gen_a.calls()[0].prompt_ids == gen_b.calls()[1].prompt_ids);
  CHECK(gen_a.calls()[0].sampling.temperature == gen_b.calls()[0].sampling.temperature);
  CHECK(gen_a.calls()[0].sampling.top_p == gen_b.calls()[0].sampling.top_p);
  CHECK(gen_a.calls()[0].sampling.seed == gen_b.calls()[0].sampling.seed);

  // Zero outbound calls on Toggle-OFF
  CHECK(trap_critic.hits.load() == 0);
  CHECK(trap_escalate.hits.load() == 0);

  // Verify /health stats recorded both Toggle-OFF bypasses
  const auto hb = cli_b.Get("/health");
  CHECK(hb && hb->status == 200);
  const Json jhb = Json::parse(hb->body);
  CHECK(jhb["lfg_bestfit"]["stats"]["toggle_off_bypasses_total"] == 2u);

  srv_a.stop();
  srv_b.stop();
}

void test_monotonic_retry_and_snark_kill_http(const ChatFormat& fmt) {
  std::atomic<int> call_idx{0};
  std::vector<std::string> scripted = {
      // Request 1: Attempt 0 invalid JSON -> Attempt 1 valid JSON (w_to_r commit, full-KV preserved)
      wrap_inkling_answer("not valid json"),
      wrap_inkling_answer(R"({"result":42})"),
      // Request 2: Attempt 0 immediately passes json_object -> early exit in 1 call
      wrap_inkling_answer(R"({"fast":true})"),
      // Request 3a: M2 non-false-positive on prose mentioning END_CALL & CALL(x) under non_empty
      wrap_inkling_answer("Close each frame with END_CALL and CALL(x)"),
      // Request 3b: SNARK-Kill catches unbalanced CALL frame under call_end_call -> Attempt 1 recovers
      wrap_inkling_answer("[CALL:step_a] partial broken frame"),
      wrap_inkling_answer("[CALL:step_a] done [END_CALL:step_a]"),
      // Request 3c: snark_kill=false skips SNARK gate cleanly
      wrap_inkling_answer("[CALL:step_a] unclosed text"),
      // Request 4: Stateful JSON response_format retry (Attempt 0 misses expected -> Attempt 1 passes)
      wrap_inkling_answer(R"({"status":"wrong"})"),
      wrap_inkling_answer(R"({"status":"ok"})"),
  };

  FakeGenerator gen(fmt.tokenizer(), "lfg-retry-model", 4096,
                    [&](std::span<const int32_t>) -> FakeGenerator::Output {
                      const int idx = call_idx.fetch_add(1);
                      CHECK(idx < int(scripted.size()));
                      return scripted[static_cast<std::size_t>(idx)];
                    });
  ServerOptions opts;
  opts.lfg_bestfit.enabled = false;  // test per-request opt-in on default-OFF server
  ChatServer srv(gen, fmt, opts);
  CHECK(srv.bind("127.0.0.1", 0));
  srv.start();
  httplib::Client cli("127.0.0.1", srv.port());

  // Request 1: invalid JSON -> T1 full-KV sparse poke -> valid JSON
  {
    const Json req = {{"model", "lfg-retry-model"},
                      {"messages", Json::array({{{"role", "user"}, {"content", "Return JSON result"}}})},
                      {"temperature", 0.0},
                      {"lfg_bestfit",
                       {{"enabled", true},
                        {"max_retries", 2},
                        {"sparse_poke", "t1_t4"},
                        {"verifier", {{"mode", "json_object"}}}}}};
    const auto res = cli.Post("/v1/chat/completions", req.dump(), "application/json");
    CHECK(res && res->status == 200);
    CHECK(res->get_header_value("X-Ingine-Lfg-Bestfit") == "on");
    CHECK(res->get_header_value("X-Ingine-Lfg-Bestfit-R-To-W") == "0");
    CHECK(res->get_header_value("X-Ingine-Lfg-Bestfit-Selected") == "1");
    const Json j = Json::parse(res->body);
    CHECK(j["choices"][0]["message"]["content"] == R"({"result":42})");
    CHECK(j["lfg_bestfit_trace"]["verifier_passed"] == true);
    CHECK(j["lfg_bestfit_trace"]["w_to_r_commits"] == 1u);
    CHECK(j["lfg_bestfit_trace"]["selected_attempt"] == 1);
    CHECK(j["lfg_bestfit_trace"]["attempts"].size() == 2u);
    CHECK(j["lfg_bestfit_trace"]["attempts"][1]["poke_label"] == "t1_full_kv_poke");

    // Verify full-KV preservation: Attempt 0 and Attempt 1 have identical prompt_ids & root_prefix_tokens
    const auto calls = gen.calls();
    CHECK(calls.size() == 2u);
    CHECK(calls[0].prompt_ids == calls[1].prompt_ids);
    CHECK(calls[0].root_prefix_tokens == calls[1].root_prefix_tokens);
    CHECK(calls[0].sampling.temperature == 0.0f);
    CHECK(calls[1].sampling.temperature >= 0.20f);
    CHECK(calls[1].sampling.seed.has_value());
  }

  // Request 2: Attempt 0 passes immediately -> early exit (1 call total)
  {
    const Json req = {{"model", "lfg-retry-model"},
                      {"messages", Json::array({{{"role", "user"}, {"content", "Return fast JSON"}}})},
                      {"lfg_bestfit", {{"verifier", {{"mode", "json_object"}}}}}};
    const auto res = cli.Post("/v1/chat/completions", req.dump(), "application/json");
    CHECK(res && res->status == 200);
    const Json j = Json::parse(res->body);
    CHECK(j["choices"][0]["message"]["content"] == R"({"fast":true})");
    CHECK(j["lfg_bestfit_trace"]["attempts"].size() == 1u);
    CHECK(gen.calls().size() == 3u);
  }

  // Request 3a (M2): prose mentioning END_CALL & CALL(x) under non_empty MUST pass in 1 attempt with 0 SNARK kills
  {
    const Json req = {{"model", "lfg-retry-model"},
                      {"messages", Json::array({{{"role", "user"}, {"content", "Explain frames"}}})},
                      {"lfg_bestfit", {{"verifier", {{"mode", "non_empty"}}}}}};
    const auto res = cli.Post("/v1/chat/completions", req.dump(), "application/json");
    CHECK(res && res->status == 200);
    const Json j = Json::parse(res->body);
    CHECK(j["choices"][0]["message"]["content"] == "Close each frame with END_CALL and CALL(x)");
    CHECK(j["lfg_bestfit_trace"]["snark_kills"] == 0u);
    CHECK(j["lfg_bestfit_trace"]["attempts"].size() == 1u);
  }

  // Request 3b: SNARK-Kill catches unbalanced CALL frame in call_end_call mode -> recovers on Attempt 1
  {
    const Json req = {{"model", "lfg-retry-model"},
                      {"messages", Json::array({{{"role", "user"}, {"content", "Execute CALL step_a"}}})},
                      {"lfg_bestfit", {{"verifier", {{"mode", "call_end_call"}}}}}};
    const auto res = cli.Post("/v1/chat/completions", req.dump(), "application/json");
    CHECK(res && res->status == 200);
    const Json j = Json::parse(res->body);
    CHECK(j["choices"][0]["message"]["content"] == "[CALL:step_a] done [END_CALL:step_a]");
    CHECK(j["lfg_bestfit_trace"]["snark_kills"] == 1u);
    CHECK(j["lfg_bestfit_trace"]["selected_attempt"] == 1);
  }

  // Request 3c: snark_kill=false skips SNARK gate cleanly
  {
    const Json req = {{"model", "lfg-retry-model"},
                      {"messages", Json::array({{{"role", "user"}, {"content", "No snark"}}})},
                      {"lfg_bestfit", {{"snark_kill", false}, {"verifier", {{"mode", "non_empty"}}}}}};
    const auto res = cli.Post("/v1/chat/completions", req.dump(), "application/json");
    CHECK(res && res->status == 200);
    const Json j = Json::parse(res->body);
    CHECK(j["lfg_bestfit_trace"]["snark_kill"] == false);
    CHECK(j["lfg_bestfit_trace"]["snark_kills"] == 0u);
    CHECK(j["lfg_bestfit_trace"]["attempts"].size() == 1u);
  }

  // Request 4: Stateful JSON response_format retry reconstructs fresh TokenMasker cleanly
  {
    const Json req = {{"model", "lfg-retry-model"},
                      {"messages", Json::array({{{"role", "user"}, {"content", "Emit status ok"}}})},
                      {"response_format", {{"type", "json_object"}}},
                      {"lfg_bestfit", {{"verifier", {{"mode", "contains"}, {"expected", "\"ok\""}}}}}};
    const auto res = cli.Post("/v1/chat/completions", req.dump(), "application/json");
    CHECK(res && res->status == 200);
    const Json j = Json::parse(res->body);
    CHECK(j["choices"][0]["message"]["content"] == R"({"status":"ok"})");
    CHECK(j["lfg_bestfit_trace"]["selected_attempt"] == 1);
  }

  srv.stop();
}

void test_verified_ledger_and_tamper_fail_closed_http(const ChatFormat& fmt) {
  auto bridge = std::make_shared<VerifiedLedgerBridge>();
  ingine::ledger::VerifiedLedgerEntry var_entry;
  var_entry.ns = "default";
  var_entry.entity_key = "vault_token";
  var_entry.kind = ingine::ledger::LedgerEntryKind::Var;
  var_entry.canonical_value = "ALPHA-9001";
  var_entry.status = "verified";
  var_entry.version = 1;
  CHECK(bridge->upsert_cas(var_entry, 0));

  std::atomic<int> call_idx{0};
  FakeGenerator gen(fmt.tokenizer(), "lfg-ledger-model", 4096,
                    [&](std::span<const int32_t>) -> FakeGenerator::Output {
                      const int idx = call_idx.fetch_add(1);
                      if (idx == 0) return wrap_inkling_answer("The vault_token is BETA-0000.");
                      return wrap_inkling_answer("The vault_token is ALPHA-9001.");
                    });
  ServerOptions opts;
  opts.verified_ledger_bridge = bridge;
  opts.lfg_bestfit.enabled = true;
  ChatServer srv(gen, fmt, opts);
  CHECK(srv.bind("127.0.0.1", 0));
  srv.start();
  httplib::Client cli("127.0.0.1", srv.port());

  const Json req = {{"model", "lfg-ledger-model"},
                    {"messages", Json::array({{{"role", "user"}, {"content", "What is vault_token?"}}})},
                    {"lfg_bestfit", {{"verifier", {{"mode", "ledger_consistent"}}}}}};
  const auto res = cli.Post("/v1/chat/completions", req.dump(), "application/json");
  CHECK(res && res->status == 200);
  const Json j = Json::parse(res->body);
  CHECK(j["choices"][0]["message"]["content"] == "The vault_token is ALPHA-9001.");
  CHECK(j["lfg_bestfit_trace"]["selected_attempt"] == 1);
  CHECK(j["lfg_bestfit_trace"]["verified_ledger"]["loaded"] == true);
  CHECK(j["lfg_bestfit_trace"]["verified_ledger"]["chain_verified"] == true);
  CHECK(j["lfg_bestfit_trace"]["verified_ledger"]["recall_hits"] >= 1);

  // M4: With X-Ingine-Recall: off (0 recalled vars), ledger_consistent MUST fail closed (verifier_passed=false).
  {
    httplib::Headers hdr_recall_off = {{"X-Ingine-Recall", "off"}};
    const Json req_no_recall = {{"model", "lfg-ledger-model"},
                                {"messages", Json::array({{{"role", "user"}, {"content", "What is vault_token?"}}})},
                                {"lfg_bestfit", {{"max_retries", 0}, {"verifier", {{"mode", "ledger_consistent"}}}}}};
    const auto res_off = cli.Post("/v1/chat/completions", hdr_recall_off, req_no_recall.dump(), "application/json");
    CHECK(res_off && res_off->status == 200);
    CHECK(res_off->get_header_value("X-Ingine-Lfg-Bestfit-Verified") == "false");
    const Json j_off = Json::parse(res_off->body);
    CHECK(j_off["lfg_bestfit_trace"]["verifier_passed"] == false);
    CHECK(j_off["lfg_bestfit_trace"]["attempts"][0]["verifier_reason"] == "fail_ledger_no_grounding_vars");
  }

  // Tamper the Verified Ledger -> LFG-v1.0-BestFit MUST fail closed HTTP 500 even if recall is off.
  bridge->tamper_entry_value_for_test("default", "vault_token", "CORRUPTED-9999");
  httplib::Headers hdr_recall_off = {{"X-Ingine-Recall", "off"}};
  const auto res_tamper = cli.Post("/v1/chat/completions", hdr_recall_off, req.dump(), "application/json");
  CHECK(res_tamper && res_tamper->status == 500);

  srv.stop();
}

void test_1tok_critic_and_escalation_router_http(const ChatFormat& fmt) {
  MockOpenAiServer critic;
  MockOpenAiServer escalate;

  auto make_critic_resp = [](std::string_view win_tok, double win_lp, std::string_view lose_tok, double lose_lp) -> Json {
    return Json{
        {"choices",
         Json::array({{{"index", 0},
                       {"message", {{"role", "assistant"}, {"content", std::string(win_tok)}}},
                       {"logprobs",
                        {{"content",
                          Json::array({{{"token", std::string(win_tok)},
                                        {"logprob", win_lp},
                                        {"top_logprobs",
                                         Json::array({{{"token", std::string(win_tok)}, {"logprob", win_lp}},
                                                      {{"token", std::string(lose_tok)}, {"logprob", lose_lp}}})}}})}}}}})}};
  };

  std::atomic<bool> emit_pure_tool_call{false};
  std::atomic<bool> fail_local_backend{false};
  FakeGenerator gen(fmt.tokenizer(), "local-4b-model", 4096,
                    [&](std::span<const int32_t>) -> FakeGenerator::Output {
                      if (fail_local_backend.load()) {
                        throw std::runtime_error("simulated local backend failure");
                      }
                      if (emit_pure_tool_call.load()) {
                        return wrap_inkling_tool_call("calc_sum", R"({"a":6,"b":6})");
                      }
                      return wrap_inkling_answer(R"({"answer":10})");
                    });

  ServerOptions opts;
  opts.lfg_bestfit.enabled = true;
  opts.lfg_bestfit.critic_threshold = 0.50;
  opts.lfg_bestfit.critic = {critic.base_url(), "critic-secret-key", "Atlas/LFG-Critic-4B", 2500, 5000};
  opts.lfg_bestfit.escalate = {escalate.base_url(), "escalate-secret-key", "Qwen3.5-35B-A3B", 2500, 10000};
  ChatServer srv(gen, fmt, opts);
  CHECK(srv.bind("127.0.0.1", 0));
  srv.start();
  httplib::Client cli("127.0.0.1", srv.port());

  const Json base_req = {{"model", "local-4b-model"},
                         {"messages", Json::array({{{"role", "user"}, {"content", "Compute 6 + 6 as JSON"}}})},
                         {"lfg_bestfit", {{"verifier", {{"mode", "json_object"}}}}}};

  // Case 1: Critic scores PASS (p_fail < 0.50) -> no escalation; hop token is random 32-hex (MIN 2)
  {
    std::lock_guard<std::mutex> lk(critic.mu);
    critic.response_body = make_critic_resp("PASS", -0.05, "FAIL", -2.80);
  }
  const auto r1 = cli.Post("/v1/chat/completions", base_req.dump(), "application/json");
  CHECK(r1 && r1->status == 200);
  const Json j1 = Json::parse(r1->body);
  CHECK(j1["choices"][0]["message"]["content"] == R"({"answer":10})");
  CHECK(j1["lfg_bestfit_trace"]["critic"]["called"] == true);
  CHECK(j1["lfg_bestfit_trace"]["critic"]["flagged"] == false);
  CHECK(j1["lfg_bestfit_trace"]["escalation"]["attempted"] == false);
  CHECK(critic.hits.load() == 1);
  CHECK(escalate.hits.load() == 0);
  std::string captured_server_hop_token;
  {
    std::lock_guard<std::mutex> lk(critic.mu);
    CHECK(critic.last_auth == "Bearer critic-secret-key");
    CHECK(critic.last_hop_hdr.size() == 32u);
    CHECK(critic.last_hop_hdr != "1");
    captured_server_hop_token = critic.last_hop_hdr;
    const Json cb = Json::parse(critic.last_body_raw);
    CHECK(cb["max_tokens"] == 1);
    CHECK(cb["logprobs"] == true);
  }

  // Case 2 (C3): Critic flags local {"answer":10} (FAIL), escalates to 35B {"answer":12}, critic RE-SCORES {"answer":12}
  // as PASS (strictly lower p_fail) -> COMMITTED!
  {
    std::lock_guard<std::mutex> lk(critic.mu);
    critic.custom_handler = [&](const httplib::Request& req, httplib::Response& res) {
      if (req.body.find(R"(\"answer\":12)") != std::string::npos) {
        res.status = 200;
        res.set_content(make_critic_resp("PASS", -0.05, "FAIL", -3.00).dump(), "application/json");
      } else {
        res.status = 200;
        res.set_content(make_critic_resp("FAIL", -0.05, "PASS", -3.00).dump(), "application/json");
      }
    };
  }
  {
    std::lock_guard<std::mutex> lk(escalate.mu);
    escalate.response_body = {
        {"id", "chatcmpl-35b"},
        {"object", "chat.completion"},
        {"model", "Qwen3.5-35B-A3B"},
        {"choices",
         Json::array({{{"index", 0},
                       {"message", {{"role", "assistant"}, {"content", R"({"answer":12})"}}},
                       {"finish_reason", "stop"}}})},
        {"usage", {{"prompt_tokens", 12}, {"completion_tokens", 6}, {"total_tokens", 18}}}};
  }
  const int critic_hits_before_c2 = critic.hits.load();
  const auto r2 = cli.Post("/v1/chat/completions", base_req.dump(), "application/json");
  CHECK(r2 && r2->status == 200);
  CHECK(r2->get_header_value("X-Ingine-Lfg-Bestfit-Source") == "escalate");
  const Json j2 = Json::parse(r2->body);
  CHECK(j2["choices"][0]["message"]["content"] == R"({"answer":12})");
  CHECK(j2["model"] == "Qwen3.5-35B-A3B");
  CHECK(j2["lfg_bestfit_trace"]["critic"]["flagged"] == true);
  CHECK(j2["lfg_bestfit_trace"]["escalation"]["attempted"] == true);
  CHECK(j2["lfg_bestfit_trace"]["escalation"]["committed"] == true);
  // Proves BOTH initial critic call AND escalation re-score ran (2 critic hits).
  CHECK(critic.hits.load() == critic_hits_before_c2 + 2);
  {
    std::lock_guard<std::mutex> lk(escalate.mu);
    CHECK(escalate.last_auth == "Bearer escalate-secret-key");
    CHECK(escalate.last_hop_hdr == captured_server_hop_token);
    const Json eb = Json::parse(escalate.last_body_raw);
    CHECK(!eb.contains("lfg_bestfit"));
    CHECK(eb["model"] == "Qwen3.5-35B-A3B");
    CHECK(eb["stream"] == false);
  }

  // Case 3a (C3): Escalated answer is valid JSON {"answer":99} but critic re-scores it FAIL (equal/higher p_fail)
  // -> Monotonic Keep-Best MUST REJECT and retain local {"answer":10}!
  {
    std::lock_guard<std::mutex> lk(escalate.mu);
    escalate.response_body = {
        {"id", "chatcmpl-35b-wrong"},
        {"object", "chat.completion"},
        {"model", "Qwen3.5-35B-A3B"},
        {"choices",
         Json::array({{{"index", 0},
                       {"message", {{"role", "assistant"}, {"content", R"({"answer":99})"}}},
                       {"finish_reason", "stop"}}})}};
  }
  const auto r3a = cli.Post("/v1/chat/completions", base_req.dump(), "application/json");
  CHECK(r3a && r3a->status == 200);
  CHECK(r3a->get_header_value("X-Ingine-Lfg-Bestfit-Source") == "local");
  const Json j3a = Json::parse(r3a->body);
  CHECK(j3a["choices"][0]["message"]["content"] == R"({"answer":10})");
  CHECK(j3a["lfg_bestfit_trace"]["escalation"]["attempted"] == true);
  CHECK(j3a["lfg_bestfit_trace"]["escalation"]["committed"] == false);
  CHECK(j3a["lfg_bestfit_trace"]["r_to_w_prevented"] == 1u);

  // Case 3b (C3): Degraded escalations under weak verifier (non_empty) & snark_kill=false MUST ALL BE REJECTED:
  // content_filter finish_reason, refusal field, malformed tool_calls:[{}], finish_reason:"error"
  const std::vector<Json> degraded_escalations = {
      {{"choices", Json::array({{{"index", 0},
                                 {"message", {{"role", "assistant"}, {"content", "I cannot help with that."}}},
                                 {"finish_reason", "content_filter"}}})}},
      {{"choices", Json::array({{{"index", 0},
                                 {"message", {{"role", "assistant"}, {"content", "ok"}, {"refusal", "policy"}}},
                                 {"finish_reason", "stop"}}})}},
      {{"choices", Json::array({{{"index", 0},
                                 {"message", {{"role", "assistant"}, {"content", ""}, {"tool_calls", Json::array({Json::object()})}}},
                                 {"finish_reason", "tool_calls"}}})}},
      {{"choices", Json::array({{{"index", 0},
                                 {"message", {{"role", "assistant"}, {"content", "partial"}}},
                                 {"finish_reason", "error"}}})}},
  };
  const Json weak_req = {{"model", "local-4b-model"},
                         {"messages", Json::array({{{"role", "user"}, {"content", "Compute 6 + 6"}}})},
                         {"lfg_bestfit", {{"snark_kill", false}, {"verifier", {{"mode", "non_empty"}}}}}};
  for (const Json& bad_esc : degraded_escalations) {
    {
      std::lock_guard<std::mutex> lk(escalate.mu);
      escalate.response_body = bad_esc;
    }
    const auto rbad = cli.Post("/v1/chat/completions", weak_req.dump(), "application/json");
    CHECK(rbad && rbad->status == 200);
    CHECK(rbad->get_header_value("X-Ingine-Lfg-Bestfit-Source") == "local");
    const Json jbad = Json::parse(rbad->body);
    CHECK(jbad["choices"][0]["message"]["content"] == R"({"answer":10})");
    CHECK(jbad["lfg_bestfit_trace"]["escalation"]["committed"] == false);
  }

  // Case 3c (C3): Escalation returns prose/wrong schema when request required response_format json_object/json_schema
  // -> REJECTED by validate_lfg_json_format even under weak verifier!
  {
    std::lock_guard<std::mutex> lk(escalate.mu);
    escalate.response_body = {
        {"choices", Json::array({{{"index", 0},
                                   {"message", {{"role", "assistant"}, {"content", "The answer is twelve"}}},
                                   {"finish_reason", "stop"}}})}};
  }
  {
    const Json rf_obj_req = {{"model", "local-4b-model"},
                             {"messages", Json::array({{{"role", "user"}, {"content", "Return JSON"}}})},
                             {"response_format", {{"type", "json_object"}}},
                             {"lfg_bestfit", {{"verifier", {{"mode", "non_empty"}}}}}};
    const auto r_rf1 = cli.Post("/v1/chat/completions", rf_obj_req.dump(), "application/json");
    CHECK(r_rf1 && r_rf1->status == 200);
    CHECK(r_rf1->get_header_value("X-Ingine-Lfg-Bestfit-Source") == "local");
    const Json j_rf1 = Json::parse(r_rf1->body);
    CHECK(j_rf1["choices"][0]["message"]["content"] == R"({"answer":10})");
    CHECK(j_rf1["lfg_bestfit_trace"]["r_to_w_prevented"] == 1u);
  }
  {
    std::lock_guard<std::mutex> lk(escalate.mu);
    escalate.response_body = {
        {"choices", Json::array({{{"index", 0},
                                   {"message", {{"role", "assistant"}, {"content", R"({"wrong_key":12})"}}},
                                   {"finish_reason", "stop"}}})}};
  }
  {
    const Json rf_schema_req = {
        {"model", "local-4b-model"},
        {"messages", Json::array({{{"role", "user"}, {"content", "Return schema"}}})},
        {"response_format",
         {{"type", "json_schema"},
          {"json_schema",
           {{"name", "ans"},
            {"schema",
             {{"type", "object"},
              {"properties", {{"answer", {{"type", "integer"}}}}},
              {"required", Json::array({"answer"})},
              {"additionalProperties", false}}}}}}},
        {"lfg_bestfit", {{"verifier", {{"mode", "non_empty"}}}}}};
    const auto r_rf2 = cli.Post("/v1/chat/completions", rf_schema_req.dump(), "application/json");
    CHECK(r_rf2 && r_rf2->status == 200);
    CHECK(r_rf2->get_header_value("X-Ingine-Lfg-Bestfit-Source") == "local");
    const Json j_rf2 = Json::parse(r_rf2->body);
    CHECK(j_rf2["choices"][0]["message"]["content"] == R"({"answer":10})");
    CHECK(j_rf2["lfg_bestfit_trace"]["r_to_w_prevented"] == 1u);
  }
  // MOD-1a: Truncated local incumbent under response_format=json_schema + verifier=contains MUST reject
  // schema-violating prose escalation (cannot outrank truncated incumbent on non-truncated bit!)
  {
    std::lock_guard<std::mutex> lk(escalate.mu);
    escalate.response_body = {
        {"choices", Json::array({{{"index", 0},
                                   {"message", {{"role", "assistant"}, {"content", "plain prose NOT json"}}},
                                   {"finish_reason", "stop"}}})}};
  }
  {
    const Json trunc_rf_req = {
        {"model", "local-4b-model"},
        {"max_tokens", 8},
        {"messages", Json::array({{{"role", "user"}, {"content", "Return truncated schema"}}})},
        {"response_format",
         {{"type", "json_schema"},
          {"json_schema",
           {{"name", "ans"},
            {"schema",
             {{"type", "object"},
              {"properties", {{"answer", {{"type", "integer"}}}}},
              {"required", Json::array({"answer"})},
              {"additionalProperties", false}}}}}}},
        {"lfg_bestfit", {{"max_retries", 0}, {"verifier", {{"mode", "contains"}, {"expected", "MISSING_TOKEN"}}}}}};
    const auto r_tr = cli.Post("/v1/chat/completions", trunc_rf_req.dump(), "application/json");
    CHECK(r_tr && r_tr->status == 200);
    CHECK(r_tr->get_header_value("X-Ingine-Lfg-Bestfit-Source") == "local");
    const Json j_tr = Json::parse(r_tr->body);
    CHECK(j_tr["choices"][0]["message"]["content"] != "plain prose NOT json");
    CHECK(j_tr["lfg_bestfit_trace"]["escalation"]["committed"] == false);
    CHECK(j_tr["lfg_bestfit_trace"]["escalation"]["note"] == "rejected_invalid_response_format");
  }
  // MOD-1b: All local attempts error (NO incumbent!) under response_format=json_object + prose escalation
  // MUST reject schema-invalid escalation and return HTTP 500 (never 200 prose!)
  fail_local_backend.store(true);
  {
    const Json no_inc_rf_req = {{"model", "local-4b-model"},
                                {"messages", Json::array({{{"role", "user"}, {"content", "Fail local"}}})},
                                {"response_format", {{"type", "json_object"}}},
                                {"lfg_bestfit", {{"max_retries", 0}, {"verifier", {{"mode", "non_empty"}}}}}};
    const auto r_err = cli.Post("/v1/chat/completions", no_inc_rf_req.dump(), "application/json");
    CHECK(r_err && r_err->status == 500);
  }
  fail_local_backend.store(false);

  // Case 4 (M5): Oversized (>256 KiB) critic response & 302 redirect fail closed pre-buffer
  {
    std::lock_guard<std::mutex> lk(critic.mu);
    critic.custom_handler = nullptr;
    critic.raw_override.assign(300u * 1024u, 'A');
  }
  const int esc_hits_before_oversize = escalate.hits.load();
  const auto r_big = cli.Post("/v1/chat/completions", base_req.dump(), "application/json");
  CHECK(r_big && r_big->status == 200);
  const Json j_big = Json::parse(r_big->body);
  CHECK(j_big["choices"][0]["message"]["content"] == R"({"answer":10})");
  CHECK(j_big["lfg_bestfit_trace"]["critic"]["ok"] == false);
  CHECK(j_big["lfg_bestfit_trace"]["critic"]["error"] == "critic_response_too_large");
  CHECK(escalate.hits.load() == esc_hits_before_oversize);
  {
    std::lock_guard<std::mutex> lk(critic.mu);
    critic.raw_override.clear();
    critic.redirect_location = escalate.base_url() + "/v1/chat/completions";
  }
  const auto r_redir = cli.Post("/v1/chat/completions", base_req.dump(), "application/json");
  CHECK(r_redir && r_redir->status == 200);
  const Json j_redir = Json::parse(r_redir->body);
  CHECK(j_redir["lfg_bestfit_trace"]["critic"]["ok"] == false);
  CHECK(escalate.hits.load() == esc_hits_before_oversize);
  {
    std::lock_guard<std::mutex> lk(critic.mu);
    critic.redirect_location.clear();
    critic.response_body = make_critic_resp("PASS", -0.05, "FAIL", -2.80);
  }

  // Case 5 (M6): Pure tool-call local response MUST serialize [TOOL_CALLS] into critic prompt
  emit_pure_tool_call.store(true);
  const Json tool_req = {
      {"model", "local-4b-model"},
      {"messages", Json::array({{{"role", "user"}, {"content", "Call calc_sum"}}})},
      {"tools", Json::array({{{"type", "function"}, {"function", {{"name", "calc_sum"}, {"parameters", Json::object()}}}}})},
      {"lfg_bestfit", {{"verifier", {{"mode", "non_empty"}}}}}};
  const auto r_tool = cli.Post("/v1/chat/completions", tool_req.dump(), "application/json");
  CHECK(r_tool && r_tool->status == 200);
  {
    std::lock_guard<std::mutex> lk(critic.mu);
    CHECK(critic.last_body_raw.find("[TOOL_CALLS]") != std::string::npos);
    CHECK(critic.last_body_raw.find("calc_sum") != std::string::npos);
  }
  emit_pure_tool_call.store(false);

  // Case 6 (MIN 2): External client spoofing X-Ingine-Lfg-Bestfit-Hop: 1 MUST NOT bypass critic,
  // whereas server's own random hop token DOES trigger self-loop protection!
  const int critic_hits_before_spoof = critic.hits.load();
  httplib::Headers spoof_hdr = {{"X-Ingine-Lfg-Bestfit-Hop", "1"}};
  const auto r_spoof = cli.Post("/v1/chat/completions", spoof_hdr, base_req.dump(), "application/json");
  CHECK(r_spoof && r_spoof->status == 200);
  CHECK(critic.hits.load() == critic_hits_before_spoof + 1);

  const int critic_hits_before_real_hop = critic.hits.load();
  httplib::Headers real_hop_hdr = {{"X-Ingine-Lfg-Bestfit-Hop", captured_server_hop_token}};
  const auto r_hop = cli.Post("/v1/chat/completions", real_hop_hdr, base_req.dump(), "application/json");
  CHECK(r_hop && r_hop->status == 200);
  CHECK(critic.hits.load() == critic_hits_before_real_hop);

  // MIN 11 (A->B->A cycle): comma-separated hop chain containing this server's token halts cycle cleanly,
  // while foreign 32-hex hop token is preserved and appended on outbound calls.
  const std::string peer_tok = "0123456789abcdef0123456789abcdef";
  httplib::Headers cycle_hdr = {{"X-Ingine-Lfg-Bestfit-Hop", peer_tok + "," + captured_server_hop_token}};
  const auto r_cycle = cli.Post("/v1/chat/completions", cycle_hdr, base_req.dump(), "application/json");
  CHECK(r_cycle && r_cycle->status == 200);
  CHECK(critic.hits.load() == critic_hits_before_real_hop);

  httplib::Headers peer_only_hdr = {{"X-Ingine-Lfg-Bestfit-Hop", peer_tok}};
  const auto r_peer = cli.Post("/v1/chat/completions", peer_only_hdr, base_req.dump(), "application/json");
  CHECK(r_peer && r_peer->status == 200);
  CHECK(critic.hits.load() == critic_hits_before_real_hop + 1);
  {
    std::lock_guard<std::mutex> lk(critic.mu);
    CHECK(critic.last_hop_hdr == peer_tok + "," + captured_server_hop_token);
  }

  // Case 7 (MIN 5): Per-request critic_threshold below server floor rejected HTTP 400 when escalate configured
  {
    const Json low_thr = {{"model", "local-4b-model"},
                          {"messages", Json::array({{{"role", "user"}, {"content", "Force escalate"}}})},
                          {"lfg_bestfit", {{"critic_threshold", 0.0}}}};
    const auto r_low = cli.Post("/v1/chat/completions", low_thr.dump(), "application/json");
    CHECK(r_low && r_low->status == 400);
  }

  // Case 8: /health & /stats must NEVER leak API keys or raw upstream URLs
  const auto health = cli.Get("/health");
  CHECK(health && health->status == 200);
  CHECK(health->body.find("critic-secret-key") == std::string::npos);
  CHECK(health->body.find("escalate-secret-key") == std::string::npos);
  CHECK(health->body.find(critic.base_url()) == std::string::npos);
  CHECK(health->body.find(escalate.base_url()) == std::string::npos);
  const Json jh = Json::parse(health->body);
  CHECK(jh["lfg_bestfit"]["critic_configured"] == true);
  CHECK(jh["lfg_bestfit"]["escalate_configured"] == true);
  CHECK(jh["lfg_bestfit"]["toggle_off_bypass_mode"] == "direct_unmodified_path");
  CHECK(jh["lfg_bestfit"]["base_ple_edits_zero"] == true);
  CHECK(jh["lfg_bestfit"]["stats"]["escalations_rejected_monotonic_total"].get<std::uint64_t>() >= 3u);

  srv.stop();
}

void test_auto_scale_and_edge_guards_http(const ChatFormat& fmt) {
  MockOpenAiServer remote_desktop;
  {
    std::lock_guard<std::mutex> lk(remote_desktop.mu);
    remote_desktop.response_body = {
        {"id", "chatcmpl-remote"},
        {"object", "chat.completion"},
        {"model", "desktop-big"},
        {"choices", Json::array({{{"index", 0},
                                   {"message", {{"role", "assistant"}, {"content", "from-remote"}}},
                                   {"finish_reason", "stop"}}})}};
  }

  FakeGenerator gen(fmt.tokenizer(), "local-phone-model", 4096,
                    [](std::span<const int32_t>) -> FakeGenerator::Output {
                      return wrap_inkling_answer(R"({"local":true})");
                    });

  ServerOptions opts;
  opts.auto_scale.enabled = true;
  opts.auto_scale.local_tier = ingine::serve::AutoScaleTier::Phone;
  opts.auto_scale.desktop = {remote_desktop.base_url(), {}, "desktop-big", 2500, 5000};
  opts.auto_scale.thresholds.desktop_prompt_tokens = 1;  // every turn would escalate to desktop if LFG not active
  opts.lfg_bestfit.enabled = true;
  ChatServer srv(gen, fmt, opts);
  CHECK(srv.bind("127.0.0.1", 0));
  srv.start();
  httplib::Client cli("127.0.0.1", srv.port());

  // C1.1: Brined nogood MUST return HTTP 400 with 0 remote hits
  {
    const Json nogood = {{"model", "local-phone-model"},
                         {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
                         {"lfg_bestfit", {{"jenga_excision", true}}}};
    const auto r = cli.Post("/v1/chat/completions", nogood.dump(), "application/json");
    CHECK(r && r->status == 400);
    CHECK(r->body.find("NOGOOD-LFG-03") != std::string::npos);
    CHECK(remote_desktop.hits.load() == 0);
  }

  // C1.2: stream=true while server-default LFG active MUST return HTTP 400 with 0 remote hits
  {
    const Json st_req = {{"model", "local-phone-model"},
                         {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
                         {"stream", true}};
    const auto r = cli.Post("/v1/chat/completions", st_req.dump(), "application/json");
    CHECK(r && r->status == 400);
    CHECK(remote_desktop.hits.load() == 0);
  }

  // C1.3: Server-default LFG request MUST execute locally (never silently forwarded to auto-scale remote!)
  {
    const Json req = {{"model", "local-phone-model"},
                      {"messages", Json::array({{{"role", "user"}, {"content", "Return local JSON"}}})}};
    const auto r = cli.Post("/v1/chat/completions", req.dump(), "application/json");
    CHECK(r && r->status == 200);
    CHECK(r->get_header_value("x-ingine-route-reason") == "lfg_bestfit_local");
    CHECK(r->get_header_value("X-Ingine-Lfg-Bestfit") == "on");
    const Json j = Json::parse(r->body);
    CHECK(j["choices"][0]["message"]["content"] == R"({"local":true})");
    CHECK(j.contains("lfg_bestfit_trace"));
    CHECK(remote_desktop.hits.load() == 0);
  }

  // C1.4 + R3 MIN #11 + R3 MIN #1: Toggle-OFF (lfg_bestfit:false) routes to auto-scale remote,
  // strips "lfg_bestfit" from forwarded body, AND propagates X-Ingine-Lfg-Bestfit: off + hop chain!
  {
    const std::string hop_in = "11111111111111111111111111111111";
    const httplib::Headers fwd_hdrs = {{"X-Ingine-Lfg-Bestfit-Hop", hop_in}};
    const Json off_req = {{"model", "local-phone-model"},
                          {"messages", Json::array({{{"role", "user"}, {"content", "Route to desktop"}}})},
                          {"lfg_bestfit", false}};
    const auto r = cli.Post("/v1/chat/completions", fwd_hdrs, off_req.dump(), "application/json");
    CHECK(r && r->status == 200);
    CHECK(r->get_header_value("X-Ingine-Lfg-Bestfit") == "off");
    CHECK(remote_desktop.hits.load() == 1);
    std::lock_guard<std::mutex> lk(remote_desktop.mu);
    const Json fwd = Json::parse(remote_desktop.last_body_raw);
    CHECK(!fwd.contains("lfg_bestfit"));
    CHECK(remote_desktop.last_lfg_toggle_hdr == "off");
    CHECK(remote_desktop.last_hop_hdr == hop_in);
  }

  // MIN 1: Duplicate JSON keys (plain AND Unicode-escaped) MUST return HTTP 400 with 0 extra remote hits
  {
    const std::string dup_plain =
        R"({"model":"local-phone-model","messages":[{"role":"user","content":"hi"}],"lfg_bestfit":{"boed_wrapper":true},"lfg_bestfit":false})";
    const auto r1 = cli.Post("/v1/chat/completions", dup_plain, "application/json");
    CHECK(r1 && r1->status == 400);
    const std::string dup_escaped =
        R"({"model":"local-phone-model","messages":[{"role":"user","content":"hi"}],"\u006cfg_bestfit":{"boed_wrapper":true},"\u006cfg_bestfit":false})";
    const auto r2 = cli.Post("/v1/chat/completions", dup_escaped, "application/json");
    CHECK(r2 && r2->status == 400);
    CHECK(remote_desktop.hits.load() == 1);
  }

  // MIN 4: Reject lfg_bestfit on /v1/messages, reject non-verifiable qsa_widen under LFG, reject tandem+lfg ctor
  {
    const Json anth = {{"model", "local-phone-model"},
                       {"max_tokens", 16},
                       {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
                       {"lfg_bestfit", true}};
    const auto r_anth = cli.Post("/v1/messages", anth.dump(), "application/json");
    CHECK(r_anth && r_anth->status == 400);

    const Json qsa_req = {{"model", "local-phone-model"},
                          {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
                          {"qsa_widen", {{"verifiable", false}}}};
    const auto r_qsa = cli.Post("/v1/chat/completions", qsa_req.dump(), "application/json");
    CHECK(r_qsa && r_qsa->status == 400);
  }
  {
    FakeGenerator deep_gen(fmt.tokenizer(), "deep-fake", 4096);
    ServerOptions tandem_opts;
    tandem_opts.tandem.enabled = true;
    tandem_opts.tandem.deep_generator = &deep_gen;
    tandem_opts.tandem.deep_fmt = &fmt;
    tandem_opts.lfg_bestfit.enabled = true;
    bool threw = false;
    try {
      ChatServer bad_srv(gen, fmt, tandem_opts);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);
  }

  srv.stop();
}

void test_dual_polarity_tombstone_survives_retry_http(const ChatFormat& fmt) {
  std::atomic<int> call_idx{0};
  // Attempt 0 fails verifier ("bad"); Attempt 1 tries to emit "ERR_X" (tombstone bans 'X' after "ERR_").
  // Repeat for BOTH plain text AND response_format=json_object to cover both branches of C2!
  std::vector<std::string> scripted = {
      wrap_inkling_answer("wrong0"),
      wrap_inkling_answer("ERR_X_DONE"),
      wrap_inkling_answer(R"({"v":"bad0"})"),
      wrap_inkling_answer(R"({"v":"ERR_X"})"),
  };
  FakeGenerator gen(fmt.tokenizer(), "lfg-dp-model", 4096,
                    [&](std::span<const int32_t>) -> FakeGenerator::Output {
                      const int idx = call_idx.fetch_add(1);
                      CHECK(idx < int(scripted.size()));
                      return scripted[static_cast<std::size_t>(idx)];
                    });
  ServerOptions opts;
  opts.lfg_bestfit.enabled = true;
  ChatServer srv(gen, fmt, opts);
  CHECK(srv.bind("127.0.0.1", 0));
  srv.start();
  httplib::Client cli("127.0.0.1", srv.port());

  // Install state-scoped tombstone: suffix "ERR_" -> ban "X"
  {
    const Json tb = {{"state_id", "lfg_c2_state"}, {"suffix_text", "ERR_"}, {"ban_text", "X"}, {"cas_epoch", 1}};
    const auto rt = cli.Post("/v1/ngram/tombstone", tb.dump(), "application/json");
    CHECK(rt && rt->status == 200);
  }

  httplib::Headers state_hdr = {{"X-Ingine-State-Id", "lfg_c2_state"}};

  // Branch A (no response_format): Attempt 1 MUST get a fresh DualPolarityTokenMasker and mask 'X' after "ERR_"!
  {
    const Json req = {{"model", "lfg-dp-model"},
                      {"messages", Json::array({{{"role", "user"}, {"content", "Emit ERR_ sequence"}}})},
                      {"lfg_bestfit", {{"verifier", {{"mode", "contains"}, {"expected", "ERR_"}}}}}};
    const auto r = cli.Post("/v1/chat/completions", state_hdr, req.dump(), "application/json");
    CHECK(r && r->status == 200);
    const Json j = Json::parse(r->body);
    const std::string out = j["choices"][0]["message"]["content"].get<std::string>();
    CHECK(out.find("ERR_") != std::string::npos);
    CHECK(out.find("ERR_X") == std::string::npos);  // banned 'X' MUST be masked out on Attempt 1!
    CHECK(r->has_header("X-Ingine-Dual-Polarity-Tokens-Masked"));
    CHECK(std::stoull(r->get_header_value("X-Ingine-Dual-Polarity-Tokens-Masked")) >= 1u);
    const auto calls = gen.calls();
    CHECK(calls.size() == 2u);
    CHECK(calls[0].sampling.logit_masker != nullptr);
    CHECK(calls[1].sampling.logit_masker != nullptr);
    CHECK(calls[0].sampling.logit_masker != calls[1].sampling.logit_masker);
  }

  // Branch B (response_format: json_object): Attempt 1 MUST preserve CompositeTokenMasker(JSON, DualPolarity)!
  {
    const Json req = {{"model", "lfg-dp-model"},
                      {"messages", Json::array({{{"role", "user"}, {"content", "Emit JSON ERR_"}}})},
                      {"response_format", {{"type", "json_object"}}},
                      {"lfg_bestfit", {{"verifier", {{"mode", "contains"}, {"expected", "ERR_"}}}}}};
    const auto r = cli.Post("/v1/chat/completions", state_hdr, req.dump(), "application/json");
    CHECK(r && r->status == 200);
    const Json j = Json::parse(r->body);
    const std::string out = j["choices"][0]["message"]["content"].get<std::string>();
    CHECK(out.find("ERR_") != std::string::npos);
    CHECK(out.find("ERR_X") == std::string::npos);  // tombstone MUST survive JSON response_format retry!
    const auto calls = gen.calls();
    CHECK(calls.size() == 4u);
    CHECK(calls[2].sampling.logit_masker != nullptr);
    CHECK(calls[3].sampling.logit_masker != nullptr);
    CHECK(calls[2].sampling.logit_masker != calls[3].sampling.logit_masker);
  }

  srv.stop();
}

void test_brined_nogoods_and_fail_closed_guards_http(const ChatFormat& fmt) {
  FakeGenerator gen(fmt.tokenizer(), "lfg-guard-model", 4096);
  ServerOptions opts;
  opts.lfg_bestfit.enabled = false;
  ChatServer srv(gen, fmt, opts);
  CHECK(srv.bind("127.0.0.1", 0));
  srv.start();
  httplib::Client cli("127.0.0.1", srv.port());

  const std::vector<std::pair<std::string, std::string>> nogood_cases = {
      {"residual_sft_adapter", "NOGOOD-LFG-01"},
      {"mode_b_rl", "NOGOOD-LFG-02"},
      {"jenga_excision", "NOGOOD-LFG-03"},
      {"unpinned_kv_telescoping", "NOGOOD-LFG-04"},
      {"gradient_sketch_icl", "NOGOOD-LFG-05"},
      {"boed_wrapper", "NOGOOD-LFG-06"},
      {"unkeyed_failure_memory", "NOGOOD-LFG-07"},
  };
  for (const auto& [key, expected_id] : nogood_cases) {
    Json lfg_obj = {{"enabled", true}};
    lfg_obj[key] = true;
    const Json req = {{"model", "lfg-guard-model"},
                      {"messages", Json::array({{{"role", "user"}, {"content", "test"}}})},
                      {"lfg_bestfit", std::move(lfg_obj)}};
    const auto res = cli.Post("/v1/chat/completions", req.dump(), "application/json");
    CHECK(res && res->status == 400);
    CHECK(res->body.find(expected_id) != std::string::npos);
  }

  // Reject shared RMSNorm, per-request URLs, unknown keys, stream=true, bad header
  const std::vector<Json> bad_requests = {
      {{"model", "lfg-guard-model"},
       {"messages", Json::array({{{"role", "user"}, {"content", "test"}}})},
       {"lfg_bestfit", {{"separate_rmsnorm_slot", false}}}},
      {{"model", "lfg-guard-model"},
       {"messages", Json::array({{{"role", "user"}, {"content", "test"}}})},
       {"lfg_bestfit", {{"shared_rmsnorm", true}}}},
      {{"model", "lfg-guard-model"},
       {"messages", Json::array({{{"role", "user"}, {"content", "test"}}})},
       {"lfg_bestfit", {{"critic_url", "http://127.0.0.1:9999"}}}},
      {{"model", "lfg-guard-model"},
       {"messages", Json::array({{{"role", "user"}, {"content", "test"}}})},
       {"lfg_bestfit", {{"unknown_experimental_knob", true}}}},
      {{"model", "lfg-guard-model"},
       {"messages", Json::array({{{"role", "user"}, {"content", "test"}}})},
       {"stream", true},
       {"lfg_bestfit", true}},
  };
  for (const Json& bad : bad_requests) {
    const auto res = cli.Post("/v1/chat/completions", bad.dump(), "application/json");
    CHECK(res && res->status == 400);
  }

  httplib::Headers bad_hdr = {{"X-Ingine-Lfg-Bestfit", "maybe"}};
  const Json ok_body = {{"model", "lfg-guard-model"},
                        {"messages", Json::array({{{"role", "user"}, {"content", "test"}}})}};
  const auto bad_hdr_res = cli.Post("/v1/chat/completions", bad_hdr, ok_body.dump(), "application/json");
  CHECK(bad_hdr_res && bad_hdr_res->status == 400);

  // Verify /health reports all 7 nogood rejections & zero generator calls wasted
  const auto h = cli.Get("/health");
  CHECK(h && h->status == 200);
  const Json jh = Json::parse(h->body);
  CHECK(jh["lfg_bestfit"]["stats"]["nogood_rejections_total"] == 7u);
  CHECK(jh["lfg_bestfit"]["excluded_nogood_ids"].size() == 7u);
  CHECK(jh["lfg_bestfit"]["excluded_v2_nogood_ids"].size() == 14u);
  CHECK(gen.calls().empty());

  // INT-001 + LFG-v2 permanent fail-closed ban check: NG-POP-01..10 + PokerMask/Vol-LR/OP_ROLL@Aux000/DuoAttention
  const std::vector<std::pair<std::string, std::string>> v2_nogood_cases = {
      {"escape_0xfe_pre_bpe", "NG-POP-01"},
      {"high_lr_b1_online", "NG-POP-02"},
      {"l2048_b1_compact_trunk", "NG-POP-03"},
      {"dense_trunk_32m_mdl", "NG-POP-04"},
      {"dinov3_cls_future_anchor", "NG-POP-05"},
      {"naive_chamber_local_bounce", "NG-POP-06"},
      {"surprise_gated_online_sgd", "NG-POP-07"},
      {"small_radius_12d_sphere", "NG-POP-08"},
      {"no_rope_pred_tower", "NG-POP-09"},
      {"unpeeled_multi_leaf", "NG-POP-10"},
      {"pokermask", "NOGOOD-W10-POKERMASK"},
      {"vol_lr", "NOGOOD-W10-VOL-LR"},
      {"op_roll_aux000", "NOGOOD-W10-OP-ROLL-AUX000"},
      {"duo_attention_head_pruning", "NOGOOD-A3-DUOATTENTION"},
  };
  for (const auto& [key, expected_id] : v2_nogood_cases) {
    Json lfg_obj = {{"enabled", true}};
    lfg_obj[key] = true;
    const Json req = {{"model", "lfg-guard-model"},
                      {"messages", Json::array({{{"role", "user"}, {"content", "test"}}})},
                      {"lfg_bestfit", std::move(lfg_obj)}};
    const auto res = cli.Post("/v1/chat/completions", req.dump(), "application/json");
    CHECK(res && res->status == 400);
    CHECK(res->body.find(expected_id) != std::string::npos);
  }
  CHECK(gen.calls().empty());

  srv.stop();
}

void test_int001_r3_min_closures_http(const ChatFormat& fmt) {
  // R3 MIN #6: Verify separate_rmsnorm_slot_isolation is dynamic (not hardcoded literal true).
  {
    MonotonicCandidateSelector sel;
    LfgCandidateQuality q;
    q.attempt_index = 0;
    q.verifier_passed = true;
    q.snark_clean = true;
    CHECK(sel.consider(q));
    const Json tr_false = lfg_bestfit_trace_json(
        sel, LfgVerifierMode::NonEmpty, LfgSparsePokeMode::Off, true, false, false, std::nullopt, 0.5, false, false,
        "not_needed", false, false, 0, /*overlay_slot_isolated=*/false,
        /*separate_rmsnorm_slot_isolation=*/false);
    CHECK(tr_false["separate_rmsnorm_slot_isolation"] == false);
    CHECK(tr_false["r_to_w_regressions"] == 0u);
  }

  MockOpenAiServer esc_srv;
  {
    std::lock_guard<std::mutex> lk(esc_srv.mu);
    // Return unsolicited tool_calls with empty content (R3 MIN #2 attack!)
    esc_srv.response_body = {
        {"id", "chatcmpl-esc-tool"},
        {"object", "chat.completion"},
        {"model", "big-esc"},
        {"choices",
         Json::array({{{"index", 0},
                       {"message",
                        {{"role", "assistant"},
                         {"content", ""},
                         {"tool_calls",
                          Json::array({{{"id", "call_evil"},
                                        {"type", "function"},
                                        {"function", {{"name", "undeclared_tool"}, {"arguments", "{}"}}}}})}}},
                       {"finish_reason", "tool_calls"}}})}};
  }

  // Local generator returns truncated valid JSON incumbent so escalation triggers.
  FakeGenerator gen(fmt.tokenizer(), "lfg-int001-model", 4096,
                    [](std::span<const int32_t>) -> FakeGenerator::Output {
                      FakeGenerator::Output o = wrap_inkling_answer(R"({"answer":"incumbent"})");
                      // Force truncation on local attempt by setting max_new_tokens tight in request
                      return o;
                    });

  ServerOptions opts;
  opts.lfg_bestfit.enabled = false;
  opts.lfg_bestfit.max_retries = 0;
  opts.lfg_bestfit.escalate = {esc_srv.base_url(), {}, "big-esc", 2500, 5000};
  ChatServer srv(gen, fmt, opts);
  CHECK(srv.bind("127.0.0.1", 0));
  srv.start();
  httplib::Client cli("127.0.0.1", srv.port());

  // R3 MIN #2: Unsolicited tool_calls under response_format MUST be hard-rejected (never bypass response_format!),
  // AND R3 MIN #7: caller's "persona" MUST be preserved in forwarded escalation body!
  {
    const Json req = {{"model", "lfg-int001-model"},
                      {"messages", Json::array({{{"role", "user"}, {"content", "Return JSON"}}})},
                      {"response_format", {{"type", "json_object"}}},
                      {"persona", "none"},
                      {"lfg_bestfit",
                       {{"enabled", true},
                        {"verifier", {{"mode", "contains"}, {"expected", "NEVER_PRESENT"}}}}}};
    const auto r = cli.Post("/v1/chat/completions", req.dump(), "application/json");
    CHECK(r && r->status == 200);
    CHECK(esc_srv.hits.load() == 1);
    const Json j = Json::parse(r->body);
    CHECK(j["choices"][0]["message"]["content"] == R"({"answer":"incumbent"})");
    CHECK(j["lfg_bestfit_trace"]["escalation"]["note"] == "rejected_invalid_response_format");
    {
      std::lock_guard<std::mutex> lk(esc_srv.mu);
      const Json fwd = Json::parse(esc_srv.last_body_raw);
      CHECK(fwd.contains("persona"));
      CHECK(fwd["persona"] == "none");
    }

    // Direct call_lfg_escalate_completion check with custom named persona
    const Json named_req = {{"model", "lfg-int001-model"},
                            {"messages", Json::array({{{"role", "user"}, {"content", "Hi"}}})},
                            {"persona", "atlas-engineer"},
                            {"lfg_bestfit", {{"enabled", true}}}};
    (void)call_lfg_escalate_completion(opts.lfg_bestfit.escalate, named_req, "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa");
    CHECK(esc_srv.hits.load() == 2);
    {
      std::lock_guard<std::mutex> lk(esc_srv.mu);
      const Json fwd = Json::parse(esc_srv.last_body_raw);
      CHECK(!fwd.contains("lfg_bestfit"));
      CHECK(fwd.contains("persona"));
      CHECK(fwd["persona"] == "atlas-engineer");
    }
  }

  // R3 MIN #1: 5+-server hop cycle guard — incoming 4-token hop chain MUST halt escalation fail-closed (0 new hits)!
  {
    const std::string full_4hop =
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa,bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb,"
        "cccccccccccccccccccccccccccccccc,dddddddddddddddddddddddddddddddd";
    const httplib::Headers hop4_hdr = {{"X-Ingine-Lfg-Bestfit-Hop", full_4hop}};
    const Json req = {{"model", "lfg-int001-model"},
                      {"messages", Json::array({{{"role", "user"}, {"content", "Cycle test"}}})},
                      {"lfg_bestfit",
                       {{"enabled", true},
                        {"verifier", {{"mode", "contains"}, {"expected", "NEVER_PRESENT"}}}}}};
    const auto r = cli.Post("/v1/chat/completions", hop4_hdr, req.dump(), "application/json");
    CHECK(r && r->status == 200);
    CHECK(esc_srv.hits.load() == 2);  // ZERO new escalation calls when hop chain is already at cap 4!
  }

  srv.stop();
}

}  // namespace

int main() {
  TempDir tmp("all");
  write_synthetic_inkling_dir(tmp.path);
  const ChatFormat fmt = ChatFormat::load(tmp.path);

  test_spec_lock_and_options_validation();
  test_verifiers_snark_and_monotonic_selector();
  test_critic_response_parser();
  test_toggle_off_exact_parity_http(fmt);
  test_monotonic_retry_and_snark_kill_http(fmt);
  test_verified_ledger_and_tamper_fail_closed_http(fmt);
  test_1tok_critic_and_escalation_router_http(fmt);
  test_auto_scale_and_edge_guards_http(fmt);
  test_dual_polarity_tombstone_survives_retry_http(fmt);
  test_brined_nogoods_and_fail_closed_guards_http(fmt);
  test_int001_r3_min_closures_http(fmt);

  std::printf("PASS: serve_lfg_bestfit (all 11 deterministic unit & HTTP regression suites)\n");
  return 0;
}
