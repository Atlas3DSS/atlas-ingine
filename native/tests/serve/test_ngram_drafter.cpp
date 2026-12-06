// Zero-mock CPU unit tests for WP-2: model-agnostic lossless O(1) suffix-match n-gram
// speculative drafter (`ingine/ngram_drafter.h`), exact greedy & 0-KL rejection-sampling
// verification, auto-mode EWMA accept-rate cooloff, tokenizer-pinned corpus ring,
// multi-family capability validation, and ChatServer HTTP header/policy wiring.
#include "engine/fake_generator.h"
#include "ingine/model_backend.h"
#include "ingine/ngram_drafter.h"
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
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using Json = nlohmann::ordered_json;
using ingine::engine::FakeGenerator;
using ingine::model::BackendCapabilities;
using ingine::model::ModelFamily;
using ingine::model::NgramCorpusRing;
using ingine::model::NgramDraftConfig;
using ingine::model::NgramDraftPolicy;
using ingine::model::NgramVerifyResult;
using ingine::model::NgramVerifySampling;
using ingine::model::RuntimeOptions;
using ingine::model::SuffixNgramDrafter;
using ingine::model::inkling_default_capabilities;
using ingine::model::parse_ngram_draft_policy;
using ingine::model::to_string;
using ingine::model::validate_runtime_options_against_capabilities;
using ingine::model::verify_ngram_drafts;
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

void test_policy_parsing_and_config_validation() {
  CHECK(parse_ngram_draft_policy("off") == NgramDraftPolicy::ForceOff);
  CHECK(parse_ngram_draft_policy("force_off") == NgramDraftPolicy::ForceOff);
  CHECK(parse_ngram_draft_policy("AUTO") == NgramDraftPolicy::Auto);
  CHECK(parse_ngram_draft_policy("on") == NgramDraftPolicy::ForceOn);
  CHECK(parse_ngram_draft_policy("Force_On") == NgramDraftPolicy::ForceOn);
  CHECK(std::string_view(to_string(NgramDraftPolicy::ForceOff)) == "off");
  CHECK(std::string_view(to_string(NgramDraftPolicy::Auto)) == "auto");
  CHECK(std::string_view(to_string(NgramDraftPolicy::ForceOn)) == "on");

  bool threw = false;
  try {
    (void)parse_ngram_draft_policy("invalid_mode");
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);

  NgramDraftConfig bad;
  bad.min_n = 6;
  bad.max_n = 3;
  threw = false;
  try {
    bad.validate();
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);

  NgramDraftConfig ok;
  ok.policy = NgramDraftPolicy::Auto;
  ok.min_n = 3;
  ok.max_n = 5;
  ok.gamma = 5;
  ok.validate();
}

void test_o1_suffix_matching_and_prev_end() {
  NgramDraftConfig cfg;
  cfg.policy = NgramDraftPolicy::ForceOn;
  cfg.min_n = 3;
  cfg.max_n = 5;
  cfg.gamma = 4;

  // Contains two distinct continuations for [10,20,30]:
  //   earlier 5-gram [1,2,10,20,30] -> [101,102,103,104]
  //   later 3-gram   [9,8,10,20,30] -> [201,202,203,204]
  // Tail ends with [1,2,10,20,30] -> longest-first (n=5) MUST pick [101,102,103,104]!
  const std::vector<std::int32_t> prompt = {
      1, 2, 10, 20, 30, 101, 102, 103, 104,
      9, 8, 10, 20, 30, 201, 202, 203, 204,
      1, 2, 10, 20, 30,
  };
  SuffixNgramDrafter drafter(cfg);
  drafter.prime(prompt);

  std::array<std::int32_t, 8> out{};
  const int k = drafter.propose(4, out, /*active_concurrency=*/1);
  CHECK(k == 4);
  CHECK(out[0] == 101 && out[1] == 102 && out[2] == 103 && out[3] == 104);
  CHECK(drafter.telemetry().hits == 1);
  CHECK(drafter.telemetry().misses == 0);

  // Append [7,7,10,20,30]: the immediately preceding [10,20,30] at the prompt tail is now followed
  // by [7,7,10,20] (most-recent dynamic continuation, verifying online O(1) append updates).
  for (std::int32_t t : {7, 7, 10, 20, 30}) drafter.append(t);
  const int k2 = drafter.propose(4, out, 1);
  CHECK(k2 == 4);
  CHECK(out[0] == 7 && out[1] == 7 && out[2] == 10 && out[3] == 20);

  // Separate prompt ending with [7,7,10,20,30]: n=5 misses, n=3 hits the most recent earlier
  // [10,20,30] occurrence -> [201,202,203,204].
  const std::vector<std::int32_t> prompt2 = {
      1, 2, 10, 20, 30, 101, 102, 103, 104,
      9, 8, 10, 20, 30, 201, 202, 203, 204,
      7, 7, 10, 20, 30,
  };
  drafter.prime(prompt2);
  const int k3 = drafter.propose(4, out, 1);
  CHECK(k3 == 4);
  CHECK(out[0] == 201 && out[1] == 202 && out[2] == 203 && out[3] == 204);
}

void test_zero_throwaway_miss_bypass_and_force_off() {
  NgramDraftConfig cfg;
  cfg.policy = NgramDraftPolicy::Auto;
  cfg.min_n = 3;
  cfg.max_n = 5;
  cfg.gamma = 5;

  SuffixNgramDrafter drafter(cfg);
  std::vector<std::int32_t> unique_prompt;
  for (int i = 0; i < 64; ++i) unique_prompt.push_back(i);
  drafter.prime(unique_prompt);

  std::array<std::int32_t, 8> out{};
  for (int i = 64; i < 160; ++i) {
    const int k = drafter.propose(5, out, 1);
    CHECK(k == 0);  // ZERO-THROWAWAY: strictly 0 verify passes on non-matching stream!
    drafter.append(i);
  }
  const auto tel = drafter.telemetry();
  CHECK(tel.queries == 96);
  CHECK(tel.hits == 0);
  CHECK(tel.misses == 96);
  CHECK(tel.verify_rounds == 0);
  CHECK(tel.proposed_tokens == 0);

  // ForceOff gives complete 0-ULP bypass (queries == 0).
  NgramDraftConfig off_cfg;
  off_cfg.policy = NgramDraftPolicy::ForceOff;
  SuffixNgramDrafter off_drafter(off_cfg);
  const std::vector<std::int32_t> off_prompt = {1, 2, 3, 4, 5, 1, 2, 3};
  off_drafter.prime(off_prompt);
  CHECK(off_drafter.propose(4, out, 1) == 0);
  CHECK(off_drafter.telemetry().queries == 0);
}

void test_auto_mode_ewma_cooloff_and_force_on_override() {
  NgramDraftConfig auto_cfg;
  auto_cfg.policy = NgramDraftPolicy::Auto;
  auto_cfg.min_n = 3;
  auto_cfg.max_n = 3;
  auto_cfg.gamma = 4;
  auto_cfg.ewma_alpha = 0.5f;
  auto_cfg.min_accept_rate = 0.25f;
  auto_cfg.min_ewma_rounds = 4;
  auto_cfg.cooloff_steps = 5;
  auto_cfg.max_concurrency = 1;

  const std::vector<std::int32_t> rep = {10, 20, 30, 40, 50, 10, 20, 30};
  SuffixNgramDrafter auto_d(auto_cfg);
  auto_d.prime(rep);

  std::array<std::int32_t, 8> out{};
  // Concurrency > max_concurrency pauses in Auto mode.
  CHECK(auto_d.propose(4, out, /*active_concurrency=*/2) == 0);
  CHECK(auto_d.telemetry().concurrency_bypass_steps == 1);

  // 4 consecutive 0-accept verify rounds push EWMA below 0.25 -> triggers cooloff.
  for (int r = 0; r < 4; ++r) {
    CHECK(auto_d.propose(2, out, 1) == 2);
    auto_d.record_verification(2, 0);
  }
  CHECK(auto_d.telemetry().auto_cooloff_triggers >= 1);

  // Next 5 queries must be skipped by cooloff (0 wasted verify calls).
  for (int s = 0; s < 5; ++s) {
    CHECK(auto_d.propose(2, out, 1) == 0);
  }
  CHECK(auto_d.telemetry().auto_cooloff_steps == 5);

  // 6th query re-probes cleanly.
  CHECK(auto_d.propose(2, out, 1) == 2);

  // ForceOn overrides both cooloff and concurrency cap.
  NgramDraftConfig on_cfg = auto_cfg;
  on_cfg.policy = NgramDraftPolicy::ForceOn;
  SuffixNgramDrafter on_d(on_cfg);
  on_d.prime(rep);
  CHECK(on_d.propose(2, out, /*active_concurrency=*/8) == 2);
  for (int r = 0; r < 6; ++r) {
    CHECK(on_d.propose(2, out, 8) == 2);
    on_d.record_verification(2, 0);
  }
  CHECK(on_d.telemetry().auto_cooloff_triggers == 0);
  CHECK(on_d.telemetry().concurrency_bypass_steps == 0);
}

void test_corpus_ring_tokenizer_sha256_pin() {
  const std::vector<std::int32_t> corpus_toks = {500, 501, 502, 503, 700, 701, 702};
  auto ring = std::make_shared<NgramCorpusRing>("sha256_qwen_v1_deadbeef", corpus_toks, 3, 4, 4096);

  NgramDraftConfig good_cfg;
  good_cfg.policy = NgramDraftPolicy::ForceOn;
  good_cfg.min_n = 3;
  good_cfg.max_n = 4;
  good_cfg.gamma = 3;

  const std::vector<std::int32_t> query_prompt = {1, 2, 500, 501, 502, 503};
  SuffixNgramDrafter d_good(good_cfg, ring, "sha256_qwen_v1_deadbeef");
  d_good.prime(query_prompt);
  std::array<std::int32_t, 8> out{};
  CHECK(d_good.propose(3, out, 1) == 3);
  CHECK(out[0] == 700 && out[1] == 701 && out[2] == 702);
  CHECK(d_good.telemetry().hits == 1);

  // Cross-tokenizer mismatch MUST fail closed.
  SuffixNgramDrafter d_bad(good_cfg, ring, "sha256_different_tokenizer");
  d_bad.prime(query_prompt);
  CHECK(d_bad.propose(3, out, 1) == 0);
  CHECK(d_bad.telemetry().hits == 0);
  // Regression test for negative sentinel token IDs (< 0) in NgramCorpusRing:
  // keys or continuations crossing negative sentinels must never be indexed or emitted.
  {
    const std::string pin_a = "sha256_qwen_v1_deadbeef";
    const std::vector<std::int32_t> sentinel_corpus = {1, -1, 10, 20, 30, 40, -2, 50, 60, 70, 80};
    NgramCorpusRing sring(pin_a, sentinel_corpus, /*min_n=*/3, /*max_n=*/4, /*table_slots=*/256);
    std::array<std::int32_t, 4> sout{};

    // Query containing a negative sentinel returns 0 drafts.
    const std::vector<std::int32_t> q_neg = {-1, 10, 20};
    CHECK(sring.propose(q_neg, 3, 4, 4, sout, pin_a) == 0);

    // Query matching {10, 20, 30} emits {40} ONLY and halts before sentinel -2!
    const std::vector<std::int32_t> q_before_neg = {10, 20, 30};
    const int k_before = sring.propose(q_before_neg, 3, 4, 4, sout, pin_a);
    CHECK(k_before == 1);
    CHECK(sout[0] == 40);

    // Query matching {20, 30, 40} whose immediate continuation is -2 emits 0 drafts!
    const std::vector<std::int32_t> q_into_neg = {20, 30, 40};
    CHECK(sring.propose(q_into_neg, 3, 4, 4, sout, pin_a) == 0);

    // Clean segment after sentinel still proposes normally.
    const std::vector<std::int32_t> q_after = {50, 60, 70};
    const int k_after = sring.propose(q_after, 3, 4, 4, sout, pin_a);
    CHECK(k_after == 1);
    CHECK(sout[0] == 80);
  }
}

void test_lossless_greedy_bit_exact_parity() {
  constexpr int V = 32;
  // Deterministic target oracle that repeats a prompt motif, then diverges once, then repeats again.
  auto oracle_logits = [](const std::vector<std::int32_t>& history) -> std::vector<float> {
    std::vector<float> logits(V, -3.0f);
    const std::size_t n = history.size();
    std::int32_t target = static_cast<std::int32_t>((history.back() * 7 + static_cast<int>(n) * 3) % V);
    if (n >= 4) {
      // Strongly favor repeating a 4-token motif when [1,2,3,4] appeared earlier, except at n == 24 (partial accept).
      const std::int32_t a = history[n - 3];
      const std::int32_t b = history[n - 2];
      const std::int32_t c = history[n - 1];
      if (a == 4 && b == 5 && c == 6 && n != 24) target = 7;
      else if (a == 5 && b == 6 && c == 7 && n != 24) target = 8;
      else if (a == 6 && b == 7 && c == 8 && n != 24) target = 9;
      else if (a == 7 && b == 8 && c == 9 && n != 24) target = 4;
      else if (a == 8 && b == 9 && c == 4) target = 5;
      else if (a == 9 && b == 4 && c == 5) target = 6;
    }
    for (int v = 0; v < V; ++v) {
      logits[static_cast<std::size_t>(v)] = -2.0f + 0.05f * static_cast<float>((v * 13 + static_cast<int>(n)) % 17);
    }
    logits[static_cast<std::size_t>(target)] = 5.5f;
    return logits;
  };

  const std::vector<std::int32_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8, 9, 4, 5, 6};
  const std::vector<std::int32_t> banned = {29};
  constexpr int kMaxNew = 48;

  // Baseline plain 1-token greedy decode.
  std::vector<std::int32_t> plain_hist = prompt;
  std::vector<std::int32_t> plain_out;
  std::vector<ingine::model::TokenLogprob> plain_lps;
  for (int s = 0; s < kMaxNew; ++s) {
    const auto row = oracle_logits(plain_hist);
    int best = -1;
    float best_v = -1e30f;
    for (int v = 0; v < V; ++v) {
      if (v == 29) continue;
      if (best < 0 || row[static_cast<std::size_t>(v)] > best_v) {
        best_v = row[static_cast<std::size_t>(v)];
        best = v;
      }
    }
    plain_lps.push_back(ingine::model::compute_token_logprob(row, best, 4, banned));
    plain_out.push_back(best);
    plain_hist.push_back(best);
  }

  // Speculative n-gram decode with lossless verify + rollback.
  NgramDraftConfig cfg;
  cfg.policy = NgramDraftPolicy::ForceOn;
  cfg.min_n = 3;
  cfg.max_n = 4;
  cfg.gamma = 5;
  SuffixNgramDrafter drafter(cfg);
  drafter.prime(prompt);

  std::vector<std::int32_t> spec_hist = prompt;
  std::vector<std::int32_t> spec_out;
  std::vector<ingine::model::TokenLogprob> spec_lps;
  std::mt19937_64 rng(42);
  std::array<std::int32_t, 8> dbuf{};

  auto greedy_one = [&](const std::vector<float>& row) {
    int best = -1;
    float best_v = -1e30f;
    for (int v = 0; v < V; ++v) {
      if (v == 29) continue;
      if (best < 0 || row[static_cast<std::size_t>(v)] > best_v) {
        best_v = row[static_cast<std::size_t>(v)];
        best = v;
      }
    }
    return std::pair<std::int32_t, ingine::model::TokenLogprob>{
        best, ingine::model::compute_token_logprob(row, best, 4, banned)};
  };

  // Emit first token from prompt tip (ordinary 1-token step).
  {
    const auto row = oracle_logits(spec_hist);
    const auto [tok, lp] = greedy_one(row);
    spec_out.push_back(tok);
    spec_lps.push_back(lp);
    drafter.append(tok);
  }
  while (static_cast<int>(spec_out.size()) < kMaxNew) {
    const std::int32_t anchor = spec_out.back();
    const int rem = kMaxNew - static_cast<int>(spec_out.size());
    const int k = (rem >= 2) ? drafter.propose(std::min(rem - 1, 5), dbuf, 1) : 0;
    if (k <= 0) {
      // Zero-throwaway miss bypass: ordinary 1-token step, never calls verify_ngram_drafts.
      spec_hist.push_back(anchor);
      const auto row = oracle_logits(spec_hist);
      const auto [tok, lp] = greedy_one(row);
      spec_out.push_back(tok);
      spec_lps.push_back(lp);
      drafter.append(tok);
      continue;
    }
    // Evaluate W = 1 + k rows on speculative branch, then roll back rejected suffix.
    const std::size_t saved_len = spec_hist.size();
    std::vector<float> vlogits(static_cast<std::size_t>(1 + k) * V);
    spec_hist.push_back(anchor);
    {
      const auto r0 = oracle_logits(spec_hist);
      std::copy(r0.begin(), r0.end(), vlogits.begin());
    }
    for (int j = 0; j < k; ++j) {
      spec_hist.push_back(dbuf[static_cast<std::size_t>(j)]);
      const auto rj = oracle_logits(spec_hist);
      std::copy(rj.begin(), rj.end(), vlogits.begin() + static_cast<std::ptrdiff_t>((1 + j) * V));
    }

    NgramVerifySampling vs{};
    vs.temperature = 0.0f;
    vs.banned_tokens = banned;
    vs.want_logprobs = true;
    vs.top_logprobs = 4;
    const NgramVerifyResult vres =
        verify_ngram_drafts(std::span<const std::int32_t>(dbuf.data(), static_cast<std::size_t>(k)), vlogits, V, vs, rng);
    drafter.record_verification(k, vres.accepted);

    // Zero-copy rollback to saved_len + 1 + vres.accepted (leaving bonus/correction as next anchor).
    spec_hist.resize(saved_len + static_cast<std::size_t>(1 + vres.accepted));
    for (int j = 0; j < vres.count && static_cast<int>(spec_out.size()) < kMaxNew; ++j) {
      spec_out.push_back(vres.emitted[static_cast<std::size_t>(j)]);
      spec_lps.push_back(vres.logprobs[static_cast<std::size_t>(j)]);
      drafter.append(vres.emitted[static_cast<std::size_t>(j)]);
    }
  }

  CHECK(drafter.telemetry().verify_rounds > 0);
  CHECK(drafter.telemetry().accepted_tokens > 0);
  CHECK(spec_out == plain_out);
  CHECK(spec_lps.size() == plain_lps.size());
  for (std::size_t i = 0; i < plain_lps.size(); ++i) {
    CHECK(spec_lps[i].token_id == plain_lps[i].token_id);
    CHECK(std::fabs(spec_lps[i].logprob - plain_lps[i].logprob) < 1e-6f);
  }
}

void test_lossless_sampled_rejection_zero_kl() {
  // Exact 0-KL verification: for point-mass draft q(d)=1, accepting with prob p(d)
  // and otherwise sampling residual p(v)/(1-p(d)) for v != d MUST produce exact target marginal p(v).
  constexpr int V = 4;
  const std::vector<float> row0 = {-0.2f, 0.7f, 1.3f, -0.5f};
  const std::vector<float> row1 = {0.1f, -0.3f, 0.9f, 0.4f};
  std::vector<float> verify_logits;
  verify_logits.insert(verify_logits.end(), row0.begin(), row0.end());
  verify_logits.insert(verify_logits.end(), row1.begin(), row1.end());

  constexpr float temp = 0.85f;
  std::array<double, V> exact_p{};
  {
    double max_l = -1e30;
    for (int v = 0; v < V; ++v) max_l = std::max(max_l, static_cast<double>(row0[v]) / temp);
    double z = 0.0;
    for (int v = 0; v < V; ++v) {
      exact_p[v] = std::exp(static_cast<double>(row0[v]) / temp - max_l);
      z += exact_p[v];
    }
    for (int v = 0; v < V; ++v) exact_p[v] /= z;
  }

  NgramVerifySampling vs{};
  vs.temperature = temp;
  vs.top_k = 0;
  vs.top_p = 1.0f;

  constexpr int kDraws = 120000;
  std::mt19937_64 rng(20261205ULL);
  for (std::int32_t draft_tok : {0, 2}) {
    std::array<std::int64_t, V> counts{};
    const std::array<std::int32_t, 1> drafts = {draft_tok};
    for (int i = 0; i < kDraws; ++i) {
      const NgramVerifyResult res = verify_ngram_drafts(drafts, verify_logits, V, vs, rng);
      CHECK(res.count >= 1);
      const std::int32_t tok0 = res.emitted[0];
      CHECK(tok0 >= 0 && tok0 < V);
      counts[static_cast<std::size_t>(tok0)]++;
    }
    for (int v = 0; v < V; ++v) {
      const double emp = static_cast<double>(counts[static_cast<std::size_t>(v)]) / static_cast<double>(kDraws);
      CHECK(std::fabs(emp - exact_p[static_cast<std::size_t>(v)]) < 0.008);
    }
  }
}

void test_capabilities_validation_all_five_families() {
  // All 4 non-Inkling generative families: supports_speculation=false, supports_ngram_draft=true.
  for (ModelFamily fam : {ModelFamily::Qwen3_5, ModelFamily::Qwen4Exp, ModelFamily::GlmFlash, ModelFamily::DeepSeekV4}) {
    BackendCapabilities caps;
    caps.family = fam;
    caps.backend_name = ingine::model::to_string(fam);
    caps.supports_text = true;
    caps.supports_speculation = false;
    caps.supports_ngram_draft = true;
    caps.max_supported_batch = 1;
    caps.max_position_embeddings = 32768;

    // 1) --ngram-draft auto / on -> allowed.
    RuntimeOptions opt;
    opt.max_ctx = 4096;
    opt.ngram_draft.policy = NgramDraftPolicy::Auto;
    validate_runtime_options_against_capabilities(caps, opt);

    // 2) --spec + --ngram-draft on -> allowed (unconditional --spec throw removed when using --ngram-draft).
    opt.spec = true;
    opt.ngram_draft.policy = NgramDraftPolicy::ForceOn;
    validate_runtime_options_against_capabilities(caps, opt);

    // 3) Bare --spec without --ngram-draft -> still rejected fail-closed.
    opt.ngram_draft.policy = NgramDraftPolicy::ForceOff;
    bool threw = false;
    try {
      validate_runtime_options_against_capabilities(caps, opt);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);
  }

  // Inkling-2-Mini supports both neural spec and suffix n-gram draft.
  const BackendCapabilities ink = inkling_default_capabilities();
  CHECK(ink.supports_speculation && ink.supports_ngram_draft);
  {
    RuntimeOptions opt;
    opt.max_ctx = 4096;
    opt.ngram_draft.policy = NgramDraftPolicy::Auto;
    validate_runtime_options_against_capabilities(ink, opt);
  }

  // Encoder-only EmbeddingGemma2 rejects --ngram-draft fail-closed.
  BackendCapabilities eg2;
  eg2.family = ModelFamily::EmbeddingGemma2;
  eg2.backend_name = "embeddinggemma2-cuda";
  eg2.supports_text = true;
  eg2.supports_speculation = false;
  eg2.supports_ngram_draft = false;
  eg2.max_supported_batch = 1;
  eg2.max_position_embeddings = 8192;
  {
    RuntimeOptions opt;
    opt.max_ctx = 4096;
    opt.ngram_draft.policy = NgramDraftPolicy::ForceOn;
    bool threw = false;
    try {
      validate_runtime_options_against_capabilities(eg2, opt);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);
  }
}

void test_http_ngram_draft_headers_and_policy_override() {
  TempDirGuard tmp("ingine_test_ngram_http");
  write_minimal_qwen_fixture(tmp.dir);
  const ChatFormat fmt = ChatFormat::load(tmp.dir);

  FakeGenerator gen(fmt.tokenizer(), "Qwen3.8-27B-ngram-test", 4096,
                    [](std::span<const std::int32_t>) -> FakeGenerator::Output {
                      return std::string("alpha beta gamma alpha beta gamma alpha beta gamma<|im_end|>");
                    },
                    /*token_delay=*/0.0, /*loop_passes=*/1, ingine::model::KvCacheMode::PerPass,
                    /*allow_last_full=*/false);
  NgramDraftConfig cfg;
  cfg.policy = NgramDraftPolicy::Auto;
  cfg.min_n = 3;
  cfg.max_n = 5;
  cfg.gamma = 5;
  gen.set_ngram_draft_config(cfg);

  ChatServer srv(gen, fmt);
  CHECK(srv.bind("127.0.0.1", 0));
  srv.start();
  httplib::Client cli("127.0.0.1", srv.port());

  // /health and /v1/models expose ngram_draft policy.
  auto h = cli.Get("/health");
  CHECK(h && h->status == 200);
  CHECK(h->get_header_value("X-Ingine-Ngram-Draft") == "auto");
  CHECK(Json::parse(h->body)["ngram_draft"] == "auto");

  auto m = cli.Get("/v1/models");
  CHECK(m && m->status == 200);
  CHECK(Json::parse(m->body)["data"][0]["ngram_draft"] == "auto");

  // Repetitive prompt + reply exercises SuffixNgramDrafter and emits telemetry headers.
  Json req_body = {
      {"model", "Qwen3.8-27B-ngram-test"},
      {"messages", Json::array({{{"role", "user"}, {"content", "alpha beta gamma alpha beta gamma"}}})},
      {"max_tokens", 64},
      {"temperature", 0.0},
  };
  auto r1 = cli.Post("/v1/chat/completions", req_body.dump(), "application/json");
  CHECK(r1 && r1->status == 200);
  CHECK(r1->get_header_value("X-Ingine-Ngram-Draft") == "auto");
  CHECK(r1->has_header("X-Ingine-Ngram-Draft-Rounds"));
  CHECK(std::stoi(r1->get_header_value("X-Ingine-Ngram-Draft-Accepted")) > 0);

  // Per-request JSON override to "off" suppresses drafting cleanly.
  req_body["ngram_draft"] = "off";
  auto r2 = cli.Post("/v1/chat/completions", req_body.dump(), "application/json");
  CHECK(r2 && r2->status == 200);
  CHECK(r2->get_header_value("X-Ingine-Ngram-Draft") == "off");
  CHECK(!r2->has_header("X-Ingine-Ngram-Draft-Rounds"));

  // Per-request HTTP header override X-Ingine-Ngram-Draft: on.
  req_body.erase("ngram_draft");
  httplib::Headers hdrs = {{"X-Ingine-Ngram-Draft", "on"}};
  auto r3 = cli.Post("/v1/chat/completions", hdrs, req_body.dump(), "application/json");
  CHECK(r3 && r3->status == 200);
  CHECK(r3->get_header_value("X-Ingine-Ngram-Draft") == "on");

  // Invalid policy -> HTTP 400.
  req_body["ngram_draft"] = "bogus";
  auto r4 = cli.Post("/v1/chat/completions", req_body.dump(), "application/json");
  CHECK(r4 && r4->status == 400);

  // Regression test for Finding 3 (wait_final_stats): early finish_reason="stop" (<|im_end|>
  // before max_tokens) MUST ALWAYS emit X-Ingine-Ngram-Draft-Rounds and -Accepted headers with 0 race.
  // enable_thinking=false ensures StreamParser is in text mode so <|im_end|> triggers saw_stop_token_.
  req_body.erase("ngram_draft");
  req_body["enable_thinking"] = false;
  req_body["max_tokens"] = 128;  // reply ends early at <|im_end|> (~51 tokens -> finish_reason="stop")
  for (int trial = 0; trial < 12; ++trial) {
    auto rs = cli.Post("/v1/chat/completions", req_body.dump(), "application/json");
    CHECK(rs && rs->status == 200);
    const Json sb = Json::parse(rs->body);
    CHECK(sb["choices"][0]["finish_reason"] == "stop");
    CHECK(sb["choices"][0]["message"]["content"] ==
          "alpha beta gamma alpha beta gamma alpha beta gamma");
    CHECK(rs->get_header_value("X-Ingine-Ngram-Draft") == "auto");
    CHECK(rs->has_header("X-Ingine-Ngram-Draft-Rounds"));
    CHECK(rs->has_header("X-Ingine-Ngram-Draft-Accepted"));
    CHECK(std::stoi(rs->get_header_value("X-Ingine-Ngram-Draft-Rounds")) > 0);
    CHECK(std::stoi(rs->get_header_value("X-Ingine-Ngram-Draft-Accepted")) > 0);
  }

  srv.stop();
}

}  // namespace

int main() {
  try {
    test_policy_parsing_and_config_validation();
    test_o1_suffix_matching_and_prev_end();
    test_zero_throwaway_miss_bypass_and_force_off();
    test_auto_mode_ewma_cooloff_and_force_on_override();
    test_corpus_ring_tokenizer_sha256_pin();
    test_lossless_greedy_bit_exact_parity();
    test_lossless_sampled_rejection_zero_kl();
    test_capabilities_validation_all_five_families();
    test_http_ngram_draft_headers_and_policy_override();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "serve_ngram_drafter FAILED: %s\n", e.what());
    return 1;
  }
  if (g_failures != 0) {
    std::fprintf(stderr, "serve_ngram_drafter FAILED with %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("serve_ngram_drafter: ALL 9 TESTS PASSED\n");
  return 0;
}
