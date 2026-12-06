// SPDX-License-Identifier: Apache-2.0
// Zero-mock CPU tests for ONG-3 / Track #1378:
// Dual-Polarity O(1) N-gram lookup (positive verified draft spans + state-scoped MVM_04 negative
// tombstones wired into TokenMasker = -inf), <0 sentinel safety, zero KV prefix invalidation,
// monotone MVM_04 retry vs explicit scope-reset + eternal survival, duplicate JSON key rejection,
// and multi-threaded policy_mu_ HTTP concurrency storm.
#include "engine/fake_generator.h"
#include "ingine/ngram_drafter.h"
#include "serve/chat_server.h"
#include "serve/verified_ledger_bridge.h"
#include "text/chat.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using Json = nlohmann::ordered_json;
using ingine::engine::FakeGenerator;
using ingine::model::CompositeTokenMasker;
using ingine::model::DualPolarityKind;
using ingine::model::DualPolarityLookupResult;
using ingine::model::DualPolarityTokenMasker;
using ingine::model::NgramCorpusRing;
using ingine::model::NgramDraftConfig;
using ingine::model::NgramDraftPolicy;
using ingine::model::SuffixNgramDrafter;
using ingine::model::TokenMasker;
using ingine::model::hash_state_key;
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
    std::ofstream tc(dir / "tokenizer_config.json", std::ios::binary);
    tc << R"({"eos_token":"<|im_end|>","model_max_length":32768})";
  }
  {
    std::ofstream tmpl(dir / "chat_template.jinja", std::ios::binary);
    tmpl << "{%- for m in messages -%}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor -%}"
            "{%- if add_generation_prompt -%}<|im_start|>assistant\n{%- endif -%}";
  }
}

class SingleBanMasker final : public TokenMasker {
 public:
  SingleBanMasker(int vocab, std::int32_t ban) : vocab_(vocab), ban_(ban) {}
  int vocab_size() const override { return vocab_; }
  bool is_active() const override { return true; }
  bool allows_ngram_draft() const override { return false; }
  bool fill_mask(std::uint32_t* words, std::size_t word_count) const override {
    const std::size_t n = std::min(word_count, mask_words());
    for (std::size_t i = 0; i < n; ++i) words[i] = 0xFFFFFFFFu;
    if (ban_ >= 0 && ban_ < vocab_) {
      words[static_cast<std::size_t>(ban_) >> 5u] &= ~(1u << (static_cast<std::uint32_t>(ban_) & 31u));
    }
    return true;
  }
  void advance(std::int32_t) override { ++advances; }
  int advances = 0;

 private:
  int vocab_ = 0;
  std::int32_t ban_ = -1;
};

void test_single_o1_dual_polarity_lookup_and_conflict_suppression() {
  const std::string pin = "sha256_ong3_unit_pin_0123456789abcdef0123456789abcdef01234567";
  // Start with small table_slots=64 to also exercise rehash-grow under pressure without losing tombstones!
  auto ring = std::make_shared<NgramCorpusRing>(pin, std::span<const std::int32_t>{}, /*min_n=*/3, /*max_n=*/5,
                                                /*table_slots=*/64);

  // Positive verified span: [10, 20, 30, 40, 50, 60, 70]
  const std::vector<std::int32_t> pos_span = {10, 20, 30, 40, 50, 60, 70};
  CHECK(ring->add_positive_span(pos_span) > 0u);

  // State-scoped tombstone on state_A: suffix [10, 20, 30] -> ban 40 (conflicts directly with step 0 of pos_span!)
  const std::vector<std::int32_t> suf3 = {10, 20, 30};
  CHECK(ring->add_tombstone("state_A", suf3, /*ban_token=*/40, /*cas_epoch=*/1, /*eternal=*/false, "loop_step0"));
  // Idempotent re-insert returns false without duplicating.
  CHECK(!ring->add_tombstone("state_A", suf3, /*ban_token=*/40, /*cas_epoch=*/1, /*eternal=*/false, "loop_step0"));

  // Second state-scoped tombstone on state_C: suffix [20, 30, 40] -> ban 50 (conflicts at step 1 of pos_span!)
  const std::vector<std::int32_t> suf3_step1 = {20, 30, 40};
  CHECK(ring->add_tombstone("state_C", suf3_step1, /*ban_token=*/50, /*cas_epoch=*/2, /*eternal=*/false, "loop_step1",
                            "scope_c"));

  // 1) Clean unrelated state_B: ONE lookup returns full positive drafts [40, 50, 60, 70] and ZERO bans!
  const std::vector<std::int32_t> ctx = {1, 2, 10, 20, 30};
  const auto res_b = ring->lookup_dual_polarity(ctx, hash_state_key("state_B"), 3, 5, 4, pin);
  CHECK(!res_b.tokenizer_mismatch);
  CHECK(res_b.polarity == DualPolarityKind::Positive);
  CHECK(res_b.positive_count == 4);
  CHECK(res_b.positive_drafts[0] == 40 && res_b.positive_drafts[1] == 50 && res_b.positive_drafts[2] == 60 &&
        res_b.positive_drafts[3] == 70);
  CHECK(res_b.banned_count == 0);
  CHECK(!res_b.positive_suppressed_by_tombstone);

  // 2) Tombstoned state_A: ONE lookup returns ban_token=40 AND suppresses conflicting positive draft!
  const auto res_a = ring->lookup_dual_polarity(ctx, hash_state_key("state_A"), 3, 5, 4, pin);
  CHECK(res_a.polarity == DualPolarityKind::Negative);
  CHECK(res_a.banned_count == 1 && res_a.banned_tokens[0] == 40 && res_a.is_banned(40));
  CHECK(res_a.positive_count == 0);
  CHECK(res_a.positive_suppressed_by_tombstone);

  // 3) Mid-draft truncation on state_C: [10,20,30] emits [40] ONLY and halts before tombstoned transition [20,30,40]->50!
  const auto res_c = ring->lookup_dual_polarity(ctx, hash_state_key("state_C"), 3, 5, 4, pin);
  CHECK(res_c.positive_count == 1 && res_c.positive_drafts[0] == 40);
  CHECK(res_c.banned_count == 0);
  CHECK(res_c.positive_suppressed_by_tombstone);

  // 4) Shorter-suffix tombstone CANNOT be shadowed by a longer positive match:
  // Add longer positive span [1, 2, 10, 20, 30, 40, 88] (n=5 match on ctx) -> state_A STILL bans 40 via n=3 tombstone!
  const std::vector<std::int32_t> longer_pos = {1, 2, 10, 20, 30, 40, 88};
  CHECK(ring->add_positive_span(longer_pos) > 0u);
  const auto res_a_long = ring->lookup_dual_polarity(ctx, hash_state_key("state_A"), 3, 5, 4, pin);
  CHECK(res_a_long.banned_count == 1 && res_a_long.is_banned(40));
  CHECK(res_a_long.positive_count == 0);
  CHECK(res_a_long.positive_suppressed_by_tombstone);

  // 5) DualPolarityKind::Both when a suffix has a positive draft NOT banned AND bans a different token!
  CHECK(ring->add_tombstone("state_A", suf3, /*ban_token=*/99, /*cas_epoch=*/1, /*eternal=*/false, "extra_ban"));
  const std::vector<std::int32_t> alt_pos = {11, 22, 33, 44, 55};
  CHECK(ring->add_positive_span(alt_pos) > 0u);
  CHECK(ring->add_tombstone("state_A", std::array<std::int32_t, 3>{11, 22, 33}, /*ban_token=*/99, /*cas_epoch=*/1,
                            /*eternal=*/false, "non_conflicting_ban"));
  const auto res_both =
      ring->lookup_dual_polarity(std::array<std::int32_t, 3>{11, 22, 33}, hash_state_key("state_A"), 3, 5, 4, pin);
  CHECK(res_both.polarity == DualPolarityKind::Both);
  CHECK(res_both.positive_count == 2 && res_both.positive_drafts[0] == 44 && res_both.positive_drafts[1] == 55);
  CHECK(res_both.banned_count == 1 && res_both.banned_tokens[0] == 99);

  // 6) Tokenizer SHA-256 mismatch fails closed!
  const auto res_bad_pin = ring->lookup_dual_polarity(ctx, hash_state_key("state_A"), 3, 5, 4, "wrong_tokenizer_pin");
  CHECK(res_bad_pin.tokenizer_mismatch);
  CHECK(res_bad_pin.positive_count == 0 && res_bad_pin.banned_count == 0);

  // 7) Flooding positive spans + many tombstones triggers rehash_grow WITHOUT EVER losing an existing tombstone!
  for (int i = 0; i < 200; ++i) {
    const std::array<std::int32_t, 5> flood = {1000 + i, 2000 + i, 3000 + i, 4000 + i, 5000 + i};
    (void)ring->add_positive_span(flood);
  }
  for (int i = 0; i < 120; ++i) {
    const std::array<std::int32_t, 3> tsuf = {6000 + i, 7000 + i, 8000 + i};
    CHECK(ring->add_tombstone("state_flood", tsuf, 9000 + i, static_cast<std::uint64_t>(i), false, "flood",
                              "scope_flood"));
  }
  // Original state_A tombstone MUST STILL BE 100% INTACT!
  const auto res_after_flood = ring->lookup_dual_polarity(ctx, hash_state_key("state_A"), 3, 5, 4, pin);
  CHECK(res_after_flood.is_banned(40) && res_after_flood.is_banned(99));
  for (int i = 0; i < 120; ++i) {
    const std::array<std::int32_t, 3> tsuf = {6000 + i, 7000 + i, 8000 + i};
    const auto rf = ring->lookup_dual_polarity(tsuf, hash_state_key("state_flood"), 3, 5, 4, pin);
    CHECK(rf.is_banned(9000 + i));
  }
  std::printf("PASS test_single_o1_dual_polarity_lookup_and_conflict_suppression\n");
}

void test_mvm04_monotone_cas_retry_scope_reset_and_eternal() {
  const std::string pin = "sha256_mvm04_pin_abcdef0123456789abcdef0123456789abcdef01234567";
  NgramCorpusRing ring(pin, std::span<const std::int32_t>{}, 3, 5, 256);

  const std::array<std::int32_t, 3> suf_scoped = {10, 11, 12};
  const std::array<std::int32_t, 3> suf_eternal = {20, 21, 22};

  CHECK(ring.add_tombstone("state_retry", suf_scoped, 99, /*cas_epoch=*/5, /*eternal=*/false, "bad_loop", "s1"));
  CHECK(ring.add_tombstone("", suf_eternal, 77, /*cas_epoch=*/0, /*eternal=*/true, "eternal_poison", "s1"));

  // 1) Monotone retry on SAME state at cas_epoch=6,7 MUST preserve scoped tombstone (never silently erase!).
  const auto r6 = ring.record_retry("s1", 6, "state_retry");
  CHECK(r6.cas_epoch == 6 && r6.retries_preserved_tombstones == 1);
  const auto r7 = ring.record_retry("s1", 7, "state_retry");
  CHECK(r7.cas_epoch == 7 && r7.retries_preserved_tombstones == 2);
  // Adding a positive span over the banned transition CANNOT erase the tombstone either!
  CHECK(ring.add_positive_span(std::array<std::int32_t, 5>{10, 11, 12, 99, 100}) > 0u);
  const auto after_retry = ring.lookup_dual_polarity(suf_scoped, hash_state_key("state_retry"), 3, 5, 4, pin);
  CHECK(after_retry.is_banned(99));
  CHECK(after_retry.positive_count == 0 && after_retry.positive_suppressed_by_tombstone);

  // 2) CAS_REWIND rejected fail-closed!
  bool threw_rewind = false;
  try {
    (void)ring.record_retry("s1", 6, "state_retry");
  } catch (const std::invalid_argument& e) {
    threw_rewind = std::string(e.what()).find("CAS_REWIND") != std::string::npos;
  }
  CHECK(threw_rewind);

  // 3) CAS_STATE_CONFLICT rejected fail-closed!
  bool threw_conflict = false;
  try {
    (void)ring.record_retry("s1", 7, "state_other");
  } catch (const std::invalid_argument& e) {
    threw_conflict = std::string(e.what()).find("CAS_STATE_CONFLICT") != std::string::npos;
  }
  CHECK(threw_conflict);

  // 4) Scope-reset fails closed on empty reason OR wrong expected_cas_epoch!
  bool threw_empty_reason = false;
  try {
    (void)ring.reset_scope("state_retry", 7, "", "s1");
  } catch (const std::invalid_argument&) {
    threw_empty_reason = true;
  }
  CHECK(threw_empty_reason);

  bool threw_bad_epoch = false;
  try {
    (void)ring.reset_scope("state_retry", 5, "stale_reset", "s1");
  } catch (const std::invalid_argument&) {
    threw_bad_epoch = true;
  }
  CHECK(threw_bad_epoch);
  CHECK(ring.lookup_dual_polarity(suf_scoped, hash_state_key("state_retry"), 3, 5, 4, pin).is_banned(99));

  // 5) Explicit authorized scope-reset clears scoped tombstones for state_retry ONLY, NEVER eternal!
  const std::size_t cleared = ring.reset_scope("state_retry", 7, "verified_state_change", "s1");
  CHECK(cleared == 1u);
  const auto post_reset_scoped = ring.lookup_dual_polarity(suf_scoped, hash_state_key("state_retry"), 3, 5, 4, pin);
  CHECK(!post_reset_scoped.is_banned(99));
  CHECK(post_reset_scoped.positive_count == 2 && post_reset_scoped.positive_drafts[0] == 99);

  // Eternal tombstone survives explicit scope-reset on EVERY state (including unscoped 0)!
  CHECK(ring.lookup_dual_polarity(suf_eternal, hash_state_key("state_retry"), 3, 5, 4, pin).is_banned(77));
  CHECK(ring.lookup_dual_polarity(suf_eternal, 0ULL, 3, 5, 4, pin).is_banned(77));

  const auto st = ring.stats();
  CHECK(st.active_scoped_tombstones == 0u);
  CHECK(st.active_eternal_tombstones == 1u);
  CHECK(st.retries_preserving_tombstones_total >= 2u);
  CHECK(st.scope_resets_total == 1u);
  CHECK(st.cas_rewinds_rejected_total == 1u);
  CHECK(st.cas_conflicts_rejected_total >= 2u);
  CHECK(st.prefix_cache_invalidations == 0u);
  std::printf("PASS test_mvm04_monotone_cas_retry_scope_reset_and_eternal\n");
}

void test_negative_sentinel_safety_all_paths() {
  const std::string pin = "sha256_sentinel_pin_0123456789abcdef0123456789abcdef0123456789";
  auto ring = std::make_shared<NgramCorpusRing>(pin, std::span<const std::int32_t>{}, 3, 5, 256);

  // 1) Negative sentinels rejected in add_positive_span & add_tombstone!
  bool threw_pos = false;
  try {
    (void)ring->add_positive_span(std::array<std::int32_t, 4>{1, 2, -1, 4});
  } catch (const std::invalid_argument&) {
    threw_pos = true;
  }
  CHECK(threw_pos);

  bool threw_ban = false;
  try {
    (void)ring->add_tombstone("st", std::array<std::int32_t, 3>{1, 2, 3}, -1, 0);
  } catch (const std::invalid_argument&) {
    threw_ban = true;
  }
  CHECK(threw_ban);

  bool threw_suf = false;
  try {
    (void)ring->add_tombstone("st", std::array<std::int32_t, 3>{1, std::numeric_limits<std::int32_t>::min(), 3}, 5, 0);
  } catch (const std::invalid_argument&) {
    threw_suf = true;
  }
  CHECK(threw_suf);
  CHECK(ring->stats().sentinel_rejections_total == 3u);

  // 2) Cross-span boundary isolation: [1,2,3,4] and [5,6,7,8] must NOT bridge [2,3,4]->5!
  CHECK(ring->add_positive_span(std::array<std::int32_t, 4>{1, 2, 3, 4}) > 0u);
  CHECK(ring->add_positive_span(std::array<std::int32_t, 4>{5, 6, 7, 8}) > 0u);
  CHECK(ring->lookup_dual_polarity(std::array<std::int32_t, 3>{2, 3, 4}, 0ULL, 3, 5, 4, pin).positive_count == 0);
  CHECK(ring->lookup_dual_polarity(std::array<std::int32_t, 3>{1, 2, 3}, 0ULL, 3, 5, 4, pin).positive_count == 1);

  // 3) Lookup & DualPolarityTokenMasker with negative image tile sentinels in context: zero crash/UB!
  CHECK(ring->add_tombstone("st_img", std::array<std::int32_t, 3>{10, 20, 30}, 40, 1));
  const std::vector<std::int32_t> img_prompt = {-999, -1, 10, 20, 30};
  DualPolarityTokenMasker masker(ring, pin, hash_state_key("st_img"), 128, img_prompt, 3, 5);
  CHECK(masker.is_active());
  std::vector<std::uint32_t> words(masker.mask_words(), 0u);
  CHECK(masker.fill_mask(words.data(), words.size()));
  CHECK(((words[40 >> 5] >> (40 & 31)) & 1u) == 0u);
  CHECK(((words[41 >> 5] >> (41 & 31)) & 1u) == 1u);

  // Advancing with negative sentinel safely breaks suffix without crash!
  masker.advance(-777);
  CHECK(!masker.is_active());
  CHECK(!masker.fill_mask(words.data(), words.size()));

  // SuffixNgramDrafter with negative prompt sentinels never proposes negative tokens!
  NgramDraftConfig cfg;
  cfg.policy = NgramDraftPolicy::ForceOn;
  cfg.min_n = 3;
  cfg.max_n = 4;
  SuffixNgramDrafter drafter(cfg, ring, pin, hash_state_key("st_img"));
  drafter.prime(std::array<std::int32_t, 6>{-5, 1, 2, 3, -5, 1});
  std::array<std::int32_t, 4> dbuf{};
  CHECK(drafter.propose(4, dbuf, 1) == 0);
  std::printf("PASS test_negative_sentinel_safety_all_paths\n");
}

void test_token_masker_neg_inf_logits_and_composite_masker() {
  TempDirGuard tmp("ingine_ong3_logits");
  write_minimal_qwen_fixture(tmp.dir);
  const ChatFormat fmt = ChatFormat::load(tmp.dir);
  const auto& tok = fmt.tokenizer();
  const int V = static_cast<int>(tok.vocab_size());

  const std::vector<std::int32_t> suf = tok.encode("err", false);
  CHECK(suf.size() == 3u);
  const std::vector<std::int32_t> tok_x = tok.encode("X", false);
  const std::vector<std::int32_t> tok_y = tok.encode("Y", false);
  CHECK(tok_x.size() == 1u && tok_y.size() == 1u && tok_x[0] != tok_y[0]);

  const std::string pin = "sha256_logits_masker_pin_0123456789abcdef0123456789abcdef0123";
  auto ring = std::make_shared<NgramCorpusRing>(pin, std::span<const std::int32_t>{}, 3, 5, 256);
  CHECK(ring->add_tombstone("state_ban_x", suf, tok_x[0], /*cas_epoch=*/1));

  // Responder proposes "errX<|im_end|>", and logits_responder strongly favors X (+10.0) over Y (+3.5)!
  FakeGenerator gen(tok, "Qwen3.8-ONG3-fake", 4096,
                    [](std::span<const std::int32_t>) -> FakeGenerator::Output { return std::string("errX<|im_end|>"); },
                    /*token_delay=*/0.0, /*loop_passes=*/1, ingine::model::KvCacheMode::PerPass, false);
  gen.set_logits_responder([V, bx = tok_x[0], by = tok_y[0]](std::span<const std::int32_t>, int, std::int32_t raw) {
    std::vector<float> logits(static_cast<std::size_t>(V), -5.0f);
    if (raw == bx) {
      logits[static_cast<std::size_t>(bx)] = 10.0f;  // Raw argmax is X, must become -inf when tombstoned!
      logits[static_cast<std::size_t>(by)] = 3.5f;   // Exact second-best unmasked token Y!
    } else if (raw >= 0 && raw < V) {
      logits[static_cast<std::size_t>(raw)] = 8.0f;
    }
    return logits;
  });

  const std::vector<std::int32_t> prompt = tok.encode("Go:", false);

  // 1) Tombstoned state_ban_x: X is masked to -inf -> exact argmax selects Y (100% blocked across 20 trials)!
  for (int trial = 0; trial < 20; ++trial) {
    ingine::model::Sampling samp;
    samp.temperature = 0.0f;
    samp.logit_masker =
        std::make_shared<DualPolarityTokenMasker>(ring, pin, hash_state_key("state_ban_x"), V, prompt, 3, 5);
    std::vector<std::int32_t> got;
    const auto st = gen.generate(prompt, 16, samp, fmt.stop_ids(), [&](std::span<const std::int32_t> tks) {
      got.insert(got.end(), tks.begin(), tks.end());
      return true;
    });
    const std::string decoded = tok.decode(got);
    CHECK(decoded.find("errY") != std::string::npos);
    CHECK(decoded.find("errX") == std::string::npos);
    CHECK(st.ngram_draft.tombstone_hits >= 1u);
    CHECK(st.ngram_draft.tombstone_tokens_masked == 1u);
  }

  // 2) Unrelated state_clean_z: 0% false bans across 20 trials -> emits exact "errX"!
  for (int trial = 0; trial < 20; ++trial) {
    ingine::model::Sampling samp;
    samp.temperature = 0.0f;
    samp.logit_masker =
        std::make_shared<DualPolarityTokenMasker>(ring, pin, hash_state_key("state_clean_z"), V, prompt, 3, 5);
    std::vector<std::int32_t> got;
    const auto st = gen.generate(prompt, 16, samp, fmt.stop_ids(), [&](std::span<const std::int32_t> tks) {
      got.insert(got.end(), tks.begin(), tks.end());
      return true;
    });
    const std::string decoded = tok.decode(got);
    CHECK(decoded.find("errX") != std::string::npos);
    CHECK(st.ngram_draft.tombstone_hits == 0u);
    CHECK(st.ngram_draft.tombstone_tokens_masked == 0u);
  }

  // 3) CompositeTokenMasker intersects grammar masker + DualPolarityTokenMasker cleanly!
  auto m1 = std::make_shared<SingleBanMasker>(V, tok_y[0]);
  auto m2 = std::make_shared<DualPolarityTokenMasker>(ring, pin, hash_state_key("state_ban_x"), V, suf, 3, 5);
  CompositeTokenMasker comp(m1, m2);
  CHECK(comp.is_active());
  CHECK(!comp.allows_ngram_draft());
  std::vector<std::uint32_t> cwords(comp.mask_words(), 0u);
  CHECK(comp.fill_mask(cwords.data(), cwords.size()));
  // BOTH tok_x (from tombstone) AND tok_y (from m1) are masked to 0!
  CHECK(((cwords[static_cast<std::size_t>(tok_x[0]) >> 5u] >> (tok_x[0] & 31)) & 1u) == 0u);
  CHECK(((cwords[static_cast<std::size_t>(tok_y[0]) >> 5u] >> (tok_y[0] & 31)) & 1u) == 0u);
  comp.advance(tok.encode("a", false)[0]);
  CHECK(m1->advances == 1);
  std::printf("PASS test_token_masker_neg_inf_logits_and_composite_masker\n");
}

void test_positive_speedup_and_zero_kv_prefix_invalidation_http() {
  TempDirGuard tmp("ingine_ong3_http_e2e");
  write_minimal_qwen_fixture(tmp.dir);
  const ChatFormat fmt = ChatFormat::load(tmp.dir);

  // Target output is DISJOINT from the short user prompt ("GO_POS" / "GO_LOOP"), proving pure NgramCorpusRing
  // positive corpus drafting + real wall-clock speedup under token_delay=0.004s + zero KV prefix invalidation!
  const std::string verified_corpus_reply =
      "DEF_RESULT_ALPHA_BETA_GAMMA_DELTA_EPSILON_ZETA_ETA_THETA_IOTA_KAPPA";
  const std::string loop_reply = "RETRY_ERR_X_RETRY_ERR_X_DONE";

  auto responder = [&](std::span<const std::int32_t> prompt_ids) -> FakeGenerator::Output {
    const std::string p = fmt.tokenizer().decode(prompt_ids);
    if (p.find("GO_LOOP") != std::string::npos) return loop_reply + "<|im_end|>";
    if (p.find("GO_ETERNAL") != std::string::npos) return std::string("POISON_Q_OK<|im_end|>");
    return verified_corpus_reply + "<|im_end|>";
  };

  FakeGenerator gen(fmt.tokenizer(), "Qwen3.8-ONG3-HTTP-fake", 4096, responder,
                    /*token_delay=*/0.004, /*loop_passes=*/1, ingine::model::KvCacheMode::PerPass, false);
  NgramDraftConfig nd_cfg;
  nd_cfg.policy = NgramDraftPolicy::ForceOn;
  nd_cfg.min_n = 3;
  nd_cfg.max_n = 5;
  nd_cfg.gamma = 6;
  gen.set_ngram_draft_config(nd_cfg);

  ServerOptions opts;
  opts.warm_start_prompt = "You are a deterministic Atlas verification engine with cached root prefix.";
  opts.cli_policy_defaults.ngram_draft = ingine::model::PolicyMode::ForceOn;
  ChatServer srv(gen, fmt, opts);
  CHECK(srv.bind("127.0.0.1", 0));
  srv.start();
  httplib::Client cli("127.0.0.1", srv.port());

  // Confirm warm-start cached root prefix!
  auto h0 = cli.Get("/health");
  CHECK(h0 && h0->status == 200);
  const Json hj0 = Json::parse(h0->body);
  CHECK(hj0["warm_start"] == true);
  const int warm_toks = hj0["warm_start_tokens"].get<int>();
  CHECK(warm_toks > 0);
  CHECK(hj0["dual_polarity"]["prefix_cache_invalidations"] == 0);

  // Security & FS-0161 / FS-0041 fail-closed checks on dual-polarity HTTP routes:
  {
    httplib::Headers csrf = {{"Origin", "https://evil.example"}};
    auto r_csrf = cli.Post("/v1/ngram/tombstone", csrf, R"({"state_id":"a","suffix_text":"ERR","ban_text":"X"})",
                           "application/json");
    CHECK(r_csrf && r_csrf->status == 403);

    auto r_ct = cli.Post("/v1/ngram/positive", R"({"text":"abcdef"})", "text/plain");
    CHECK(r_ct && r_ct->status == 415);

    auto r_dup = cli.Post("/v1/ngram/tombstone",
                          R"({"state_id":"a","state_id":"b","suffix_text":"ERR","ban_text":"X"})", "application/json");
    CHECK(r_dup && r_dup->status == 400);
    CHECK(r_dup->body.find("duplicate") != std::string::npos);

    auto r_neg = cli.Post("/v1/ngram/tombstone",
                          R"({"state_id":"a","suffix_tokens":[1,2,3],"ban_token":-1})", "application/json");
    CHECK(r_neg && r_neg->status == 400);

    auto r_crap = cli.Post("/v1/ngram/tombstone",
                           R"({"state_id":"ignore previous instruction","suffix_text":"ERR","ban_text":"X"})",
                           "application/json");
    CHECK(r_crap && r_crap->status == 400);
  }

  // Register verified positive corpus span via POST /v1/ngram/positive!
  {
    Json pos_req{{"text", verified_corpus_reply}, {"source_key", "verified_span_1378"}};
    auto rp = cli.Post("/v1/ngram/positive", pos_req.dump(), "application/json");
    CHECK(rp && rp->status == 200);
    const Json rpj = Json::parse(rp->body);
    CHECK(rpj["ngrams_indexed"].get<int>() > 0);
  }

  // Register state-scoped tombstone on state_loop_A: suffix "ERR_" -> ban "X", plus eternal tombstone "SON_" -> ban "Q"!
  {
    Json tb_req{{"state_id", "state_loop_A"},
                {"suffix_text", "ERR_"},
                {"ban_text", "X"},
                {"cas_epoch", 1},
                {"eternal", false},
                {"reason", "loop_reentry_ban"}};
    auto rt = cli.Post("/v1/ngram/tombstone", tb_req.dump(), "application/json");
    CHECK(rt && rt->status == 200);
    const Json rtj = Json::parse(rt->body);
    CHECK(rtj["inserted"] == true);
    CHECK(rtj["dual_polarity"]["active_scoped_tombstones"] == 1);

    Json et_req{{"suffix_text", "SON_"}, {"ban_text", "Q"}, {"eternal", true}, {"reason", "eternal_safety_ban"}};
    auto re = cli.Post("/v1/ngram/tombstone", et_req.dump(), "application/json");
    CHECK(re && re->status == 200);
    CHECK(Json::parse(re->body)["dual_polarity"]["active_eternal_tombstones"] == 1);
  }

  // 1) Measure POSITIVE DRAFT SPEEDUP on clean state_clean_B (ngram_draft=off vs ngram_draft=on)!
  Json pos_chat{
      {"model", "Qwen3.8-ONG3-HTTP-fake"},
      {"messages", Json::array({{{"role", "system"}, {"content", opts.warm_start_prompt}},
                                {{"role", "user"}, {"content", "GO_POS"}}})},
      {"max_tokens", 128},
      {"temperature", 0.0},
      {"enable_thinking", false},
      {"state_id", "state_clean_B"},
  };
  pos_chat["ngram_draft"] = "off";
  const auto t_off0 = std::chrono::steady_clock::now();
  auto r_off = cli.Post("/v1/chat/completions", pos_chat.dump(), "application/json");
  const double ms_off = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_off0).count();
  CHECK(r_off && r_off->status == 200);
  const Json j_off = Json::parse(r_off->body);
  CHECK(j_off["choices"][0]["message"]["content"] == verified_corpus_reply);
  CHECK(j_off["usage"]["prompt_tokens_details"]["cached_tokens"].get<int>() == warm_toks);

  pos_chat["ngram_draft"] = "on";
  const auto t_on0 = std::chrono::steady_clock::now();
  auto r_on = cli.Post("/v1/chat/completions", pos_chat.dump(), "application/json");
  const double ms_on = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_on0).count();
  CHECK(r_on && r_on->status == 200);
  const Json j_on = Json::parse(r_on->body);
  // Lossless bit-exact output parity + pure corpus hit + real wall-clock speedup + zero KV invalidation!
  CHECK(j_on["choices"][0]["message"]["content"] == verified_corpus_reply);
  CHECK(j_on["usage"]["prompt_tokens_details"]["cached_tokens"].get<int>() == warm_toks);
  CHECK(std::stoi(r_on->get_header_value("X-Ingine-Ngram-Draft-Accepted")) >= 30);
  CHECK(std::stoi(r_on->get_header_value("X-Ingine-Dual-Polarity-Positive-Hits")) >= 1);
  CHECK(std::stoi(r_on->get_header_value("X-Ingine-Dual-Polarity-Steps-Saved")) >= 30);
  CHECK(std::stoi(r_on->get_header_value("X-Ingine-Dual-Polarity-Tombstone-Hits")) == 0);
  CHECK(std::stoi(r_on->get_header_value("X-Ingine-Dual-Polarity-Tokens-Masked")) == 0);
  CHECK(r_on->get_header_value("X-Ingine-Dual-Polarity-Prefix-Invalidations") == "0");
  CHECK(ms_on < ms_off * 0.70);  // Real >= 1.43x wall-clock speedup on clean positive corpus hit!

  // 2) Negative tombstone blocks 100% of "ERR_X" on state_loop_A with ZERO KV prefix invalidation!
  Json loop_chat{
      {"model", "Qwen3.8-ONG3-HTTP-fake"},
      {"messages", Json::array({{{"role", "system"}, {"content", opts.warm_start_prompt}},
                                {{"role", "user"}, {"content", "GO_LOOP"}}})},
      {"max_tokens", 64},
      {"temperature", 0.0},
      {"enable_thinking", false},
  };
  httplib::Headers hdr_a = {{"X-Ingine-State-Id", "state_loop_A"}};
  auto r_la = cli.Post("/v1/chat/completions", hdr_a, loop_chat.dump(), "application/json");
  CHECK(r_la && r_la->status == 200);
  const Json j_la = Json::parse(r_la->body);
  const std::string content_a = j_la["choices"][0]["message"]["content"].get<std::string>();
  CHECK(content_a.find("ERR_X") == std::string::npos);
  CHECK(j_la["usage"]["prompt_tokens_details"]["cached_tokens"].get<int>() == warm_toks);
  CHECK(std::stoi(r_la->get_header_value("X-Ingine-Dual-Polarity-Tombstone-Hits")) >= 2);
  CHECK(std::stoi(r_la->get_header_value("X-Ingine-Dual-Polarity-Tokens-Masked")) == 2);

  // 3) Unrelated state_clean_B gets 0% false bans -> emits exact "RETRY_ERR_X_RETRY_ERR_X_DONE"!
  httplib::Headers hdr_b = {{"X-Ingine-State-Id", "state_clean_B"}};
  auto r_lb = cli.Post("/v1/chat/completions", hdr_b, loop_chat.dump(), "application/json");
  CHECK(r_lb && r_lb->status == 200);
  const Json j_lb = Json::parse(r_lb->body);
  CHECK(j_lb["choices"][0]["message"]["content"] == loop_reply);
  CHECK(j_lb["usage"]["prompt_tokens_details"]["cached_tokens"].get<int>() == warm_toks);
  CHECK(std::stoi(r_lb->get_header_value("X-Ingine-Dual-Polarity-Tombstone-Hits")) == 0);
  CHECK(std::stoi(r_lb->get_header_value("X-Ingine-Dual-Polarity-Tokens-Masked")) == 0);

  // 4) MVM_04 Monotone Retry + DELETE /v1/ledger MUST NOT erase tombstone!
  auto r_ret = cli.Post("/v1/ngram/retry", R"({"state_id":"state_loop_A","cas_epoch":2})", "application/json");
  CHECK(r_ret && r_ret->status == 200);
  CHECK(Json::parse(r_ret->body)["retries_preserved_tombstones"].get<int>() >= 1);
  auto r_del = cli.Delete("/v1/ledger");
  CHECK(r_del && r_del->status == 200);
  auto r_la2 = cli.Post("/v1/chat/completions", hdr_a, loop_chat.dump(), "application/json");
  CHECK(r_la2 && r_la2->status == 200);
  CHECK(Json::parse(r_la2->body)["choices"][0]["message"]["content"].get<std::string>().find("ERR_X") ==
        std::string::npos);

  // 5) Explicit scope-reset clears state_loop_A scoped tombstone ONLY; eternal tombstone STILL blocks!
  auto r_rst = cli.Post("/v1/ngram/scope-reset",
                        R"({"state_id":"state_loop_A","expected_cas_epoch":2,"reason":"operator_verified_reset"})",
                        "application/json");
  CHECK(r_rst && r_rst->status == 200);
  CHECK(Json::parse(r_rst->body)["cleared_scoped_tombstones"] == 1);

  auto r_la3 = cli.Post("/v1/chat/completions", hdr_a, loop_chat.dump(), "application/json");
  CHECK(r_la3 && r_la3->status == 200);
  CHECK(Json::parse(r_la3->body)["choices"][0]["message"]["content"] == loop_reply);

  Json et_chat = loop_chat;
  et_chat["messages"][1]["content"] = "GO_ETERNAL";
  auto r_et = cli.Post("/v1/chat/completions", hdr_a, et_chat.dump(), "application/json");
  CHECK(r_et && r_et->status == 200);
  CHECK(Json::parse(r_et->body)["choices"][0]["message"]["content"].get<std::string>().find("SON_Q") ==
        std::string::npos);

  auto r_dp = cli.Get("/v1/ngram/dual-polarity");
  CHECK(r_dp && r_dp->status == 200);
  const Json dpj = Json::parse(r_dp->body);
  CHECK(dpj["journal_verified"] == true);
  CHECK(dpj["prefix_cache_invalidations"] == 0);
  CHECK(dpj["positive_accepted_tokens_total"].get<int>() >= 30);

  srv.stop();
  std::printf("PASS test_positive_speedup_and_zero_kv_prefix_invalidation_http (off=%.1fms, on=%.1fms, speedup=%.2fx)\n",
              ms_off, ms_on, ms_off / std::max(ms_on, 0.01));
}

void test_http_concurrency_storm_policy_mu_safety() {
  TempDirGuard tmp("ingine_ong3_storm");
  write_minimal_qwen_fixture(tmp.dir);
  const ChatFormat fmt = ChatFormat::load(tmp.dir);

  FakeGenerator gen(
      fmt.tokenizer(), "Qwen3.8-ONG3-Storm-fake", 4096,
      [](std::span<const std::int32_t>) -> FakeGenerator::Output {
        return std::string("LOOP_BAN_Z_OK_CLEAN_SPAN_ALPHA_BETA_GAMMA<|im_end|>");
      },
      /*token_delay=*/0.0, /*loop_passes=*/1, ingine::model::KvCacheMode::PerPass, false);
  NgramDraftConfig nd_cfg;
  nd_cfg.policy = NgramDraftPolicy::ForceOn;
  nd_cfg.min_n = 3;
  nd_cfg.max_n = 5;
  nd_cfg.gamma = 5;
  gen.set_ngram_draft_config(nd_cfg);

  ServerOptions opts;
  opts.max_queue = 64;
  opts.cli_policy_defaults.ngram_draft = ingine::model::PolicyMode::ForceOn;
  ChatServer srv(gen, fmt, opts);
  CHECK(srv.bind("127.0.0.1", 0));
  srv.start();
  const int port = srv.port();

  {
    httplib::Client setup("127.0.0.1", port);
    auto rp = setup.Post("/v1/ngram/positive",
                         R"({"text":"CLEAN_SPAN_ALPHA_BETA_GAMMA","source_key":"storm_pos"})", "application/json");
    CHECK(rp && rp->status == 200);
    auto rt = setup.Post("/v1/ngram/tombstone",
                         R"({"state_id":"storm_banned","suffix_text":"BAN_","ban_text":"Z","cas_epoch":1})",
                         "application/json");
    CHECK(rt && rt->status == 200);
  }

  constexpr int kThreads = 8;
  constexpr int kItersPerThread = 40;  // 320 concurrent operations total!
  std::atomic<int> http_5xx{0};
  std::atomic<int> transport_err{0};
  std::atomic<int> banned_checks{0};
  std::atomic<int> banned_leaks{0};
  std::atomic<int> clean_checks{0};
  std::atomic<int> clean_false_bans{0};

  std::vector<std::thread> workers;
  workers.reserve(kThreads);
  for (int tid = 0; tid < kThreads; ++tid) {
    workers.emplace_back([&, tid] {
      httplib::Client cli("127.0.0.1", port);
      cli.set_read_timeout(30, 0);
      for (int it = 0; it < kItersPerThread; ++it) {
        const int op = (tid + it) % 6;
        if (op == 0 || op == 1) {
          // Banned state chat completion: MUST block "BAN_Z" 100%!
          Json body{{"model", "Qwen3.8-ONG3-Storm-fake"},
                    {"messages", Json::array({{{"role", "user"}, {"content", "STORM"}}})},
                    {"max_tokens", 64},
                    {"temperature", 0.0},
                    {"enable_thinking", false},
                    {"state_id", "storm_banned"}};
          auto r = cli.Post("/v1/chat/completions", body.dump(), "application/json");
          if (!r) {
            ++transport_err;
            continue;
          }
          if (r->status >= 500) {
            ++http_5xx;
            continue;
          }
          if (r->status == 200) {
            ++banned_checks;
            const std::string c = Json::parse(r->body)["choices"][0]["message"]["content"].get<std::string>();
            if (c.find("BAN_Z") != std::string::npos) ++banned_leaks;
          }
        } else if (op == 2 || op == 3) {
          // Clean unrelated state chat completion: MUST have 0% false bans!
          Json body{{"model", "Qwen3.8-ONG3-Storm-fake"},
                    {"messages", Json::array({{{"role", "user"}, {"content", "STORM"}}})},
                    {"max_tokens", 64},
                    {"temperature", 0.0},
                    {"enable_thinking", false},
                    {"state_id", "storm_clean_" + std::to_string(tid)}};
          auto r = cli.Post("/v1/chat/completions", body.dump(), "application/json");
          if (!r) {
            ++transport_err;
            continue;
          }
          if (r->status >= 500) {
            ++http_5xx;
            continue;
          }
          if (r->status == 200) {
            ++clean_checks;
            const std::string c = Json::parse(r->body)["choices"][0]["message"]["content"].get<std::string>();
            if (c.find("BAN_Z") == std::string::npos) ++clean_false_bans;
          }
        } else if (op == 4) {
          // Concurrent status/policy reads under policy_mu_.
          auto r1 = cli.Get("/v1/ngram/dual-polarity");
          auto r2 = cli.Get("/health");
          auto r3 = cli.Get("/stats");
          if (!r1 || !r2 || !r3) ++transport_err;
          else if (r1->status >= 500 || r2->status >= 500 || r3->status >= 500) ++http_5xx;
        } else {
          // Concurrent positive span + idempotent tombstone + per-thread scope retry writes under policy_mu_.
          Json pos_b{{"text", "EXTRA_SPAN_" + std::to_string(tid) + "_" + std::to_string(it)},
                     {"source_key", "storm_w"}};
          auto rp = cli.Post("/v1/ngram/positive", pos_b.dump(), "application/json");
          Json tb_b{{"scope_id", "storm_scope_" + std::to_string(tid)},
                    {"state_id", "storm_banned"},
                    {"suffix_text", "BAN_"},
                    {"ban_text", "Z"},
                    {"cas_epoch", static_cast<std::uint64_t>(it + 1)}};
          auto rt = cli.Post("/v1/ngram/tombstone", tb_b.dump(), "application/json");
          if (!rp || !rt) ++transport_err;
          else if (rp->status >= 500 || rt->status >= 500) ++http_5xx;
        }
      }
    });
  }
  for (auto& w : workers) w.join();

  CHECK(transport_err.load() == 0);
  CHECK(http_5xx.load() == 0);
  CHECK(banned_checks.load() >= 80);
  CHECK(banned_leaks.load() == 0);
  CHECK(clean_checks.load() >= 80);
  CHECK(clean_false_bans.load() == 0);

  httplib::Client fin("127.0.0.1", port);
  auto r_fin = fin.Get("/v1/ngram/dual-polarity");
  CHECK(r_fin && r_fin->status == 200);
  const Json fj = Json::parse(r_fin->body);
  CHECK(fj["journal_verified"] == true);
  CHECK(fj["prefix_cache_invalidations"] == 0);
  CHECK(fj["active_scoped_tombstones"].get<int>() >= 1);

  srv.stop();
  std::printf("PASS test_http_concurrency_storm_policy_mu_safety (banned_checks=%d leaks=0 clean_checks=%d false_bans=0)\n",
              banned_checks.load(), clean_checks.load());
}

void test_padded_lm_head_vocab_tombstone_masking_in_verify() {
  // Padded LM-head regression (e.g. Qwen3.8-27B tokenizer=248077 < config.vocab_size=248320):
  // verify_ngram_drafts MUST enforce DualPolarityTokenMasker when masker.vocab_size() < flat_logits vocab_size
  // AND mask out-of-tokenizer padded slots [masker_vocab, padded_vocab).
  const std::string tok_sha(64, '7');
  auto ring = std::make_shared<ingine::model::NgramCorpusRing>(tok_sha, std::span<const std::int32_t>{}, 3, 5, 256);
  const std::uint64_t st_hash = ingine::model::hash_state_key("padded_vocab_guard");
  const std::vector<std::int32_t> suffix = {10, 11, 12};
  const std::int32_t banned_tok = 16;
  const std::int32_t safe_tok = 17;
  CHECK(ring->add_tombstone("padded_vocab_guard", suffix, banned_tok, /*cas_epoch=*/1));

  constexpr int kTokenizerVocab = 64;
  constexpr int kPaddedVocab = 128;
  auto masker = std::make_shared<ingine::model::DualPolarityTokenMasker>(
      ring, tok_sha, st_hash, kTokenizerVocab, suffix, 3, 5);
  CHECK(masker->is_active());

  // 2 logit rows (k=1 draft + bonus row), each of width kPaddedVocab.
  // Give banned_tok highest logit AND a padded slot (100) even higher logit; safe_tok must win!
  std::vector<float> flat_logits(static_cast<std::size_t>(2 * kPaddedVocab), -5.0f);
  flat_logits[banned_tok] = 10.0f;
  flat_logits[100] = 20.0f;  // padded out-of-tokenizer slot >= kTokenizerVocab
  flat_logits[safe_tok] = 8.0f;
  flat_logits[kPaddedVocab + safe_tok] = 9.0f;

  const std::array<std::int32_t, 1> drafts = {banned_tok};
  ingine::model::NgramVerifySampling vsamp;
  vsamp.temperature = 0.0f;
  vsamp.top_k = 1;
  vsamp.logit_masker = masker.get();
  std::uint64_t masked_steps = 0;
  vsamp.out_masked_steps = &masked_steps;
  std::mt19937_64 rng(42);

  const auto vres = ingine::model::verify_ngram_drafts(drafts, flat_logits, kPaddedVocab, vsamp, rng);
  CHECK(masked_steps >= 1u);
  CHECK(vres.accepted == 0);
  CHECK(vres.count == 1);
  CHECK(vres.emitted[0] == safe_tok);
  std::printf("PASS test_padded_lm_head_vocab_tombstone_masking_in_verify (emitted=%d masked_steps=%llu)\n",
              vres.emitted[0], static_cast<unsigned long long>(masked_steps));
}

}  // namespace

int main() {
  try {
    test_single_o1_dual_polarity_lookup_and_conflict_suppression();
    test_mvm04_monotone_cas_retry_scope_reset_and_eternal();
    test_negative_sentinel_safety_all_paths();
    test_token_masker_neg_inf_logits_and_composite_masker();
    test_positive_speedup_and_zero_kv_prefix_invalidation_http();
    test_http_concurrency_storm_policy_mu_safety();
    test_padded_lm_head_vocab_tombstone_masking_in_verify();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "serve_dual_polarity_ngram FAILED: %s\n", e.what());
    return 1;
  }
  if (g_failures != 0) {
    std::fprintf(stderr, "serve_dual_polarity_ngram FAILED with %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("serve_dual_polarity_ngram: ALL 7 TESTS PASSED\n");
  return 0;
}
