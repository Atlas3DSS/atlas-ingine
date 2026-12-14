// Unit & integration tests for WP-5 Exact Deterministic 3-Layer Loop Detector (loop_detector.h).
// Zero external model weights required; runs standalone on CPU.
#include "glm5/glm5_chat.h"
#include "ingine/loop_detector.h"
#include "text/chat.h"

#include <nlohmann/json.hpp>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using ingine::model::ExactTokenLoopDetector;
using ingine::model::ExactToolLoopDetector;
using ingine::model::LatentSimHashObserver;
using ingine::model::LoopAction;
using ingine::model::LoopDetectorConfig;
using ingine::model::LoopLayer;
using ingine::model::LoopStepDecision;
using ingine::model::LoopTokenContext;
using ingine::model::PolicyMode;
using ingine::model::TokenTextClassifier;
using ingine::text::ChatFormat;
using ingine::text::StreamParser;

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
         "{%- if add_generation_prompt -%}<|im_start|>assistant\n<think>\n{%- endif -%}";
  }
}

void write_minimal_glm5_fixture(const std::filesystem::path& dir) {
  write_bpe_tokenizer(dir,
                      {
                          {"<|endoftext|>", true},
                          {"<|user|>", true},
                          {"<|assistant|>", true},
                          {"<|system|>", true},
                          {"<|observation|>", true},
                          {"<think>", false},
                          {"</think>", false},
                          {"<tool_call>", false},
                          {"</tool_call>", false},
                          {"<arg_key>", false},
                          {"</arg_key>", false},
                          {"<arg_value>", false},
                          {"</arg_value>", false},
                      },
                      kChatGlm4Regex);
  {
    std::ofstream f(dir / "tokenizer_config.json", std::ios::binary);
    f << R"({"eos_token": "<|endoftext|>", "model_max_length": 4096})";
  }
}

void test_exact_periods_1_to_512() {
  const std::vector<int> periods = {1, 2, 3, 4, 5, 7, 8, 12, 16, 17, 32, 64, 65, 128, 256, 512};
  for (int p : periods) {
    LoopDetectorConfig cfg;
    cfg.mode = PolicyMode::Auto;
    cfg.action = LoopAction::StopClean;
    cfg.max_period = 512;
    ExactTokenLoopDetector det(cfg);

    // Emit a non-repeating prefix before the cycle so start_offset > 0 is tested accurately.
    const std::size_t prefix_len = 11;
    for (std::size_t i = 0; i < prefix_len; ++i) {
      const auto d = det.push(100000 + static_cast<std::int32_t>(i));
      CHECK(!d.triggered);
    }

    // Build an aperiodic base unit of length p with unique token IDs.
    std::vector<std::int32_t> unit(static_cast<std::size_t>(p));
    for (int j = 0; j < p; ++j) unit[static_cast<std::size_t>(j)] = 200000 + p * 1000 + j;

    int expected_r = ExactTokenLoopDetector::required_repeats(p, false, false, false, false);
    while (!ExactTokenLoopDetector::meets_min_span(p, expected_r, false, false, false)) ++expected_r;

    LoopStepDecision final_dec;
    for (int rep = 0; rep < expected_r; ++rep) {
      for (int j = 0; j < p; ++j) {
        const auto d = det.push(unit[static_cast<std::size_t>(j)]);
        const bool is_trigger_step = (rep == expected_r - 1 && j == p - 1);
        if (!is_trigger_step) {
          CHECK(!d.triggered);
        } else {
          CHECK(d.triggered);
          CHECK(d.should_stop);
          CHECK(d.witness.detected);
          CHECK(d.witness.layer == LoopLayer::TokenPeriod);
          CHECK(d.witness.action_taken == LoopAction::StopClean);
          CHECK(d.witness.period == p);
          CHECK(d.witness.start_offset == prefix_len);
          CHECK(d.witness.repeats == expected_r);
          CHECK(d.witness.next_predicted_token == unit[0]);
          CHECK(d.witness.finish_reason == "loop_detected");
          CHECK(d.witness.hash_sha256.size() == 64);
          CHECK(d.witness.hash_sha256 == ingine::model::loop_detail::sha256_hex_tokens(unit));
          final_dec = d;
        }
      }
    }
    CHECK(final_dec.triggered);
  }
  std::printf("PASS test_exact_periods_1_to_512 (%zu periods)\n", periods.size());
}

void test_zero_false_triggers_python_and_code_fences() {
  LoopDetectorConfig cfg;
  cfg.mode = PolicyMode::Auto;
  cfg.action = LoopAction::StopClean;
  cfg.max_period = 512;

  // 1. Code-fence / whitespace higher r_min thresholds:
  //    p=1 with 15 spaces inside a code fence MUST NOT trigger (requires 16), 16th DOES trigger.
  {
    ExactTokenLoopDetector det(cfg);
    const std::int32_t space_tok = 32;
    for (int i = 0; i < 15; ++i) {
      const auto d = det.push(space_tok, LoopTokenContext{false, true, true});
      CHECK(!d.triggered);
    }
    const auto d16 = det.push(space_tok, LoopTokenContext{false, true, true});
    CHECK(d16.triggered && d16.witness.period == 1 && d16.witness.repeats == 16);
  }

  // 2. p=4 repeated 7 times inside code fence MUST NOT trigger (requires 8); outside triggers at 5.
  {
    ExactTokenLoopDetector det_fence(cfg);
    for (int rep = 0; rep < 7; ++rep) {
      for (int k = 0; k < 4; ++k) {
        const auto d = det_fence.push(500 + k, LoopTokenContext{false, true, false});
        CHECK(!d.triggered);
      }
    }
    ExactTokenLoopDetector det_plain(cfg);
    bool triggered_at_5 = false;
    for (int rep = 0; rep < 5; ++rep) {
      for (int k = 0; k < 4; ++k) {
        const auto d = det_plain.push(500 + k, LoopTokenContext{false, false, false});
        if (rep == 4 && k == 3) triggered_at_5 = d.triggered;
        else CHECK(!d.triggered);
      }
    }
    CHECK(triggered_at_5);
  }

  // 3. Real Python idioms and real repository Python source file tokenized into word/symbol tokens:
  //    MUST achieve strictly 0% false triggers!
  const std::string python_corpus = R"PY(```python
def compute_matrix(rows, cols):
    result = []
    for i in range(rows):
        row = []
        for j in range(cols):
            if i == j:
                row.append(1.0)
            elif i < j:
                row.append(0.5)
            else:
                row.append(0.0)
        result.append(row)
    return result

class Point:
    def __init__(self, x=0, y=0, z=0):
        self.x = x
        self.y = y
        self.z = z

    def norm(self):
        return (self.x * self.x + self.y * self.y + self.z * self.z) ** 0.5

items = [
    ("alpha", 1, True),
    ("beta", 2, False),
    ("gamma", 3, True),
    ("delta", 4, False),
    ("epsilon", 5, True),
]
```
Here is the explanation:
- Step 1: allocate the matrix rows.
- Step 2: fill the diagonal entries with 1.0.
- Step 3: fill the upper triangle with 0.5.
- Step 4: fill the lower triangle with 0.0.
)PY";

  // Simple deterministic BPE-like word/symbol tokenizer over the Python corpus + dashboard/server.py.
  std::unordered_map<std::string, std::int32_t> vocab;
  auto intern = [&](std::string_view tok) -> std::int32_t {
    auto it = vocab.find(std::string(tok));
    if (it != vocab.end()) return it->second;
    const std::int32_t id = static_cast<std::int32_t>(vocab.size() + 1);
    vocab.emplace(std::string(tok), id);
    return id;
  };
  auto run_python_text = [&](std::string_view src) -> int {
    ExactTokenLoopDetector det(cfg);
    TokenTextClassifier cls;
    int triggers = 0;
    std::size_t i = 0;
    while (i < src.size()) {
      std::size_t j = i;
      if (src.compare(i, 3, "```") == 0) {
        j = i + 3;
      } else if (src[i] == ' ') {
        while (j < src.size() && src[j] == ' ' && (j - i) < 4) ++j;
      } else if (std::isalnum(static_cast<unsigned char>(src[i])) || src[i] == '_') {
        while (j < src.size() && (std::isalnum(static_cast<unsigned char>(src[j])) || src[j] == '_')) ++j;
      } else {
        j = i + 1;
      }
      const std::string_view piece = src.substr(i, j - i);
      const std::int32_t tid = intern(piece);
      const LoopTokenContext ctx = cls.classify(piece, false);
      const auto dec = det.push(tid, ctx);
      if (dec.triggered) ++triggers;
      i = j;
    }
    return triggers;
  };

  CHECK(run_python_text(python_corpus) == 0);

  // Also test on real repository Python file dashboard/server.py if accessible from INGINE_SOURCE_DIR.
  const std::filesystem::path dash_py = std::filesystem::path(INGINE_SOURCE_DIR).parent_path() / "dashboard" / "server.py";
  if (std::filesystem::is_regular_file(dash_py)) {
    std::ifstream in(dash_py, std::ios::binary);
    std::ostringstream ss;
    ss << "```python\n" << in.rdbuf() << "\n```\n";
    CHECK(run_python_text(ss.str()) == 0);
  }
  // A genuinely stuck 100-dash divider loop inside a code fence MUST still trigger.
  CHECK(run_python_text("```python\n# " + std::string(100, '-') + "\n```\n") >= 1);
  std::printf("PASS test_zero_false_triggers_python_and_code_fences (0%% false triggers)\n");
}

void test_think_channel_awareness_and_strict_5gram() {
  LoopDetectorConfig cfg;
  cfg.mode = PolicyMode::Auto;
  cfg.action = LoopAction::StopClean;

  // p=32: inside <think> triggers at r=2; outside <think> requires r=3!
  std::vector<std::int32_t> unit(32);
  for (int j = 0; j < 32; ++j) unit[static_cast<std::size_t>(j)] = 8000 + j;

  ExactTokenLoopDetector det_think(cfg);
  ExactTokenLoopDetector det_answer(cfg);
  bool think_hit_at_2 = false;
  bool answer_hit_at_2 = false;
  for (int rep = 0; rep < 2; ++rep) {
    for (int j = 0; j < 32; ++j) {
      const auto dt = det_think.push(unit[static_cast<std::size_t>(j)], LoopTokenContext{true, false, false});
      const auto da = det_answer.push(unit[static_cast<std::size_t>(j)], LoopTokenContext{false, false, false});
      if (dt.triggered) think_hit_at_2 = true;
      if (da.triggered) answer_hit_at_2 = true;
    }
  }
  CHECK(think_hit_at_2);
  CHECK(!answer_hit_at_2);
  // 3rd repeat in answer channel triggers!
  bool answer_hit_at_3 = false;
  for (int j = 0; j < 32; ++j) {
    if (det_answer.push(unit[static_cast<std::size_t>(j)], LoopTokenContext{false, false, false}).triggered) {
      answer_hit_at_3 = true;
    }
  }
  CHECK(answer_hit_at_3);

  // Strict #1165 5-gram ring catches non-consecutive 5-gram repeats >= 3 within 256 tokens.
  LoopDetectorConfig scfg;
  scfg.mode = PolicyMode::Auto;
  scfg.action = LoopAction::StopClean;
  scfg.strict_5gram = true;
  ExactTokenLoopDetector sdet(scfg);
  const std::array<std::int32_t, 5> gram = {11, 22, 33, 44, 55};
  bool hit = false;
  for (int rep = 0; rep < 3; ++rep) {
    for (std::int32_t t : gram) {
      if (sdet.push(t).triggered) hit = true;
    }
    // Insert unique filler tokens between occurrences so periods are NOT consecutive!
    for (int f = 0; f < 4; ++f) {
      if (sdet.push(9000 + rep * 100 + f).triggered) hit = true;
    }
  }
  CHECK(hit);

  // Regression test (Blocker 1): strict_5gram + rollback() must prune/rebuild five_gram_ring_ so
  // subsequent pushes never read pre-rollback indices out of bounds or false-trigger on discarded tokens.
  {
    LoopDetectorConfig rcfg;
    rcfg.mode = PolicyMode::Auto;
    rcfg.action = LoopAction::StopClean;
    rcfg.strict_5gram = true;
    ExactTokenLoopDetector rdet(rcfg);
    for (int i = 0; i < 35; ++i) CHECK(!rdet.push(1000 + i).triggered);
    for (std::int32_t t : std::array<std::int32_t, 5>{1, 2, 3, 4, 5}) CHECK(!rdet.push(t).triggered);
    CHECK(rdet.generated_count() == 40u);
    rdet.rollback(10u);
    CHECK(rdet.generated_count() == 10u);
    // Re-pushing the same 5-gram after rollback must be memory-safe (no OOB read) and must NOT count
    // the discarded post-rollback occurrence.
    for (std::int32_t t : std::array<std::int32_t, 5>{1, 2, 3, 4, 5}) CHECK(!rdet.push(t).triggered);
    // Two more distinct-gap occurrences after rollback now total 3 post-rollback occurrences -> triggers cleanly!
    bool post_rb_hit = false;
    for (int rep = 0; rep < 2; ++rep) {
      for (int f = 0; f < 3; ++f) rdet.push(5000 + rep * 10 + f);
      for (std::int32_t t : std::array<std::int32_t, 5>{1, 2, 3, 4, 5}) {
        if (rdet.push(t).triggered) post_rb_hit = true;
      }
    }
    CHECK(post_rb_hit);
  }
  std::printf("PASS test_think_channel_awareness_and_strict_5gram\n");
}

void test_actions_and_escalation_ladder() {
  // 1. TelemetryOnly: detects loop, NEVER stops, NEVER bans.
  {
    LoopDetectorConfig cfg;
    cfg.action = LoopAction::TelemetryOnly;
    ExactTokenLoopDetector det(cfg);
    LoopStepDecision hit;
    for (int i = 0; i < 8; ++i) hit = det.push(42);
    CHECK(hit.triggered && !hit.should_stop && !hit.ban_token.has_value() && hit.action == LoopAction::TelemetryOnly);
  }

  // 2. BanToken -> rapid re-entry escalates to RollbackAndFork (when backend supports rollback) or StopClean!
  {
    LoopDetectorConfig cfg;
    cfg.action = LoopAction::BanToken;
    cfg.backend_supports_rollback = true;
    cfg.max_bans_before_escalate = 3;
    cfg.reentry_window = 32;
    ExactTokenLoopDetector det(cfg);
    LoopStepDecision d1;
    for (int i = 0; i < 8; ++i) d1 = det.push(77);
    CHECK(d1.triggered && !d1.should_stop && d1.action == LoopAction::BanToken && d1.ban_token == 77);
    // Simulate re-entry immediately (1 more 77 within reentry_window) -> escalates to RollbackAndFork!
    const auto d2 = det.push(77);
    CHECK(d2.triggered && d2.should_rollback && d2.action == LoopAction::RollbackAndFork);
    CHECK(d2.rollback_to_generated_len == 1u);
    CHECK(d2.ban_token == 77);
    det.rollback(d2.rollback_to_generated_len);
    CHECK(det.generated_count() == 1u);
  }

  {
    LoopDetectorConfig cfg;
    cfg.action = LoopAction::BanToken;
    cfg.backend_supports_rollback = false;  // e.g. Qwen4Exp
    ExactTokenLoopDetector det(cfg);
    LoopStepDecision d1;
    for (int i = 0; i < 8; ++i) d1 = det.push(77);
    CHECK(d1.triggered && d1.action == LoopAction::BanToken && !d1.should_stop);
    // Re-entry without rollback capability escalates straight to StopClean ("loop_detected").
    const auto d2 = det.push(77);
    CHECK(d2.triggered && d2.should_stop && d2.action == LoopAction::StopClean);
    CHECK(d2.witness.finish_reason == "loop_detected");
  }

  // 3. EscalateSnark action emits EscalateSnark witness cleanly.
  {
    LoopDetectorConfig cfg;
    cfg.action = LoopAction::EscalateSnark;
    ExactTokenLoopDetector det(cfg);
    LoopStepDecision d;
    for (int i = 0; i < 8; ++i) d = det.push(99);
    CHECK(d.triggered && d.should_stop && d.action == LoopAction::EscalateSnark);
    CHECK(d.witness.action_taken == LoopAction::EscalateSnark);
  }

  // 3b. Backends without ban/rollback capability must never report phantom ban/rollback counts or actions.
  {
    LoopDetectorConfig cfg;
    cfg.action = LoopAction::BanToken;
    cfg.backend_supports_ban = false;
    cfg.backend_supports_rollback = false;
    ExactTokenLoopDetector det(cfg);
    LoopStepDecision d;
    for (int i = 0; i < 8; ++i) d = det.push(88);
    CHECK(d.triggered && d.should_stop && !d.should_rollback && !d.ban_token.has_value());
    CHECK(d.action == LoopAction::StopClean && d.witness.action_taken == LoopAction::StopClean);
    CHECK(det.bans_applied() == 0 && det.rollbacks_applied() == 0);
  }
  {
    LoopDetectorConfig cfg;
    cfg.action = LoopAction::RollbackAndFork;
    cfg.backend_supports_ban = true;
    cfg.backend_supports_rollback = false;
    ExactTokenLoopDetector det(cfg);
    LoopStepDecision d;
    for (int i = 0; i < 8; ++i) d = det.push(88);
    CHECK(d.triggered && d.should_stop && !d.should_rollback && !d.ban_token.has_value());
    CHECK(d.action == LoopAction::StopClean && d.witness.action_taken == LoopAction::StopClean);
    CHECK(det.bans_applied() == 0 && det.rollbacks_applied() == 0);
  }

  // 4. ForceOff guarantees 0 triggers even on 10,000 identical tokens.
  {
    LoopDetectorConfig cfg;
    cfg.mode = PolicyMode::ForceOff;
    cfg.action = LoopAction::StopClean;
    ExactTokenLoopDetector det(cfg);
    for (int i = 0; i < 10000; ++i) {
      const auto d = det.push(1);
      CHECK(!d.triggered && !d.should_stop);
    }
    CHECK(det.layer1_hits() == 0);
  }
  std::printf("PASS test_actions_and_escalation_ladder\n");
}

void test_layer2_tool_cycles_and_parsers() {
  // 1. Canonical JSON key ordering invariance: {"b": 2, "a": 1} == {"a":1,"b":2}
  const std::string h1 = ExactToolLoopDetector::canonical_call_hash("read_file", R"({"b": 2, "a": 1})");
  const std::string h2 = ExactToolLoopDetector::canonical_call_hash("read_file", R"({"a":1, "b":2})");
  const std::string h3 = ExactToolLoopDetector::canonical_call_hash("read_file", R"({"a":1, "b":3})");
  CHECK(h1 == h2 && h1.size() == 64);
  CHECK(h1 != h3);

  // 2. Multi-turn identical (call, result) >= 3 triggers tool_loop_detected; distinct args do not.
  {
    ExactToolLoopDetector tdet;
    tdet.prime_history("grep", R"({"q": "foo"})", "0 matches");
    tdet.prime_history("grep", R"({"q":"foo"})", "0 matches");
    const auto d_diff = tdet.observe("grep", R"({"q": "bar"})", 0);
    CHECK(!d_diff.triggered);
    const auto d_same = tdet.observe("grep", R"({ "q" : "foo" })", 1);
    CHECK(d_same.triggered && d_same.should_stop);
    CHECK(d_same.witness.layer == LoopLayer::ToolCycle);
    CHECK(d_same.witness.finish_reason == "tool_loop_detected");
    CHECK(d_same.witness.tool_name == "grep");
    CHECK(d_same.witness.repeats == 3);
  }

  // 3. StreamParser (Qwen XML tool calls) catches consecutive identical tool calls with reordered params.
  {
    TempDirGuard tmp("ingine_loop_qwen");
    write_minimal_qwen_fixture(tmp.dir);
    ChatFormat fmt = ChatFormat::load(tmp.dir);
    StreamParser sp = fmt.parser({}, {}, nullptr, false);
    const std::string dup_calls =
        "<tool_call>\n<function=search>\n<parameter=b>\n2\n</parameter>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>"
        "<tool_call>\n<function=search>\n<parameter=a>\n1\n</parameter>\n<parameter=b>\n2\n</parameter>\n</function>\n</tool_call>"
        "SHOULD_NEVER_BE_PARSED<|im_end|>";
    const auto ids = fmt.tokenizer().encode(dup_calls, true);
    for (std::int32_t tok : ids) {
      if (sp.finished()) break;
      (void)sp.feed(tok);
    }
    (void)sp.finish();
    const auto comp = sp.result();
    CHECK(comp.finish_reason.has_value() && *comp.finish_reason == "tool_loop_detected");
    CHECK(comp.loop_witness.has_value() && comp.loop_witness->layer == LoopLayer::ToolCycle);
    CHECK(comp.loop_witness->tool_name == "search");
    CHECK(comp.content.find("SHOULD_NEVER_BE_PARSED") == std::string::npos);
  }

  // 4. Glm5StreamParser catches consecutive identical tool calls with reordered <arg_key> pairs.
  {
    TempDirGuard tmp("ingine_loop_glm5");
    write_minimal_glm5_fixture(tmp.dir);
    ChatFormat fmt = ChatFormat::load(tmp.dir);
    StreamParser sp = fmt.parser({}, {}, nullptr, false);
    const std::string dup_glm5 =
        "<tool_call>lookup<arg_key>y</arg_key><arg_value>2</arg_value><arg_key>x</arg_key><arg_value>1</arg_value></tool_call>"
        "<tool_call>lookup<arg_key>x</arg_key><arg_value>1</arg_value><arg_key>y</arg_key><arg_value>2</arg_value></tool_call>"
        "TRAILING_AFTER_LOOP<|endoftext|>";
    const auto ids = fmt.tokenizer().encode(dup_glm5, true);
    for (std::int32_t tok : ids) {
      if (sp.finished()) break;
      (void)sp.feed(tok);
    }
    (void)sp.finish();
    const auto comp = sp.result();
    CHECK(comp.finish_reason.has_value() && *comp.finish_reason == "tool_loop_detected");
    CHECK(comp.loop_witness.has_value() && comp.loop_witness->layer == LoopLayer::ToolCycle);
    CHECK(comp.loop_witness->tool_name == "lookup");
    CHECK(comp.content.find("TRAILING_AFTER_LOOP") == std::string::npos);
  }
  std::printf("PASS test_layer2_tool_cycles_and_parsers\n");
}

void test_layer3_latent_simhash_observability_only() {
  // Off by default -> zero alerts.
  {
    LoopDetectorConfig cfg;
    cfg.enable_latent_simhash = false;
    LatentSimHashObserver obs(cfg);
    std::vector<float> h(128, 1.0f);
    for (int i = 0; i < 16; ++i) {
      const auto d = obs.observe(h, static_cast<std::size_t>(i));
      CHECK(!d.triggered && !d.should_stop);
    }
    CHECK(obs.alerts() == 0);
  }

  // Opt-in enabled -> observes identical/near-identical hidden states but NEVER sets should_stop or should_rollback!
  {
    LoopDetectorConfig cfg;
    cfg.enable_latent_simhash = true;
    cfg.simhash_hamming_threshold = 4;
    cfg.simhash_min_repeats = 4;
    LatentSimHashObserver obs(cfg);
    std::vector<float> h(128);
    for (int i = 0; i < 128; ++i) h[static_cast<std::size_t>(i)] = (i % 2 == 0) ? 1.0f : -0.75f;
    bool saw_alert = false;
    for (int step = 0; step < 10; ++step) {
      const auto d = obs.observe(h, static_cast<std::size_t>(step));
      CHECK(!d.should_stop);
      CHECK(!d.should_rollback);
      if (d.triggered) {
        saw_alert = true;
        CHECK(d.action == LoopAction::TelemetryOnly);
        CHECK(d.witness.layer == LoopLayer::LatentSimHash);
        CHECK(d.witness.simhash_hamming == 0);
      }
    }
    CHECK(saw_alert && obs.alerts() > 0);
  }
  std::printf("PASS test_layer3_latent_simhash_observability_only\n");
}

void test_o1_scaling_latency() {
  auto bench = [](int n_tokens) -> double {
    LoopDetectorConfig cfg;
    cfg.mode = PolicyMode::Auto;
    cfg.action = LoopAction::StopClean;
    cfg.max_period = 512;
    ExactTokenLoopDetector det(cfg);
    const auto t0 = std::chrono::steady_clock::now();
    std::uint64_t state = 0x123456789abcdef0ull;
    for (int i = 0; i < n_tokens; ++i) {
      state = ingine::model::loop_detail::splitmix64(state + static_cast<std::uint64_t>(i));
      const std::int32_t tok = static_cast<std::int32_t>(state & 0x1FFFFu);
      const auto d = det.push(tok);
      CHECK(!d.triggered);
    }
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    return us / static_cast<double>(n_tokens);
  };

  const double us_1k = bench(1000);
  const double us_100k = bench(100000);
  std::printf("PASS test_o1_scaling_latency (1k=%.4f us/tok, 100k=%.4f us/tok)\n", us_1k, us_100k);
  // Strictly O(1) and well under the 3 us/tok budget even on unoptimized/loaded CPUs.
  CHECK(us_100k < 3.0);
  CHECK(us_100k <= us_1k * 4.0 + 1.0);
}

}  // namespace

int main() {
  try {
    test_exact_periods_1_to_512();
    test_zero_false_triggers_python_and_code_fences();
    test_think_channel_awareness_and_strict_5gram();
    test_actions_and_escalation_ladder();
    test_layer2_tool_cycles_and_parsers();
    test_layer3_latent_simhash_observability_only();
    test_o1_scaling_latency();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAILED: %s\n", e.what());
    return 1;
  }
  if (g_failures > 0) return 1;
  std::printf("ALL loop_detector tests PASSED\n");
  return 0;
}
