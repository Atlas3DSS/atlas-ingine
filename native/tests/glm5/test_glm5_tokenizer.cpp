#include "common/home_path.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ingine::text;
using Json = nlohmann::json;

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

std::string bytes_to_gpt2_symbols(std::string_view s) {
  std::string out;
  for (unsigned char b : s) out += byte_to_symbol(b);
  return out;
}

std::string make_tokenizer_json(std::string_view regex, const std::vector<std::string>& extra_words,
                                const std::vector<std::string>& merges = {}, bool nfc_norm = false,
                                bool ignore_merges = true) {
  Json vocab = Json::object();
  int next_id = 0;
  for (int b = 0; b < 256; ++b) vocab[byte_to_symbol(b)] = next_id++;
  for (const std::string& w : extra_words) {
    const std::string sym = bytes_to_gpt2_symbols(w);
    if (!vocab.contains(sym)) vocab[sym] = next_id++;
  }

  Json added = Json::array();
  const std::vector<std::pair<std::string, bool>> specials = {
      {"<|endoftext|>", true}, {"<|user|>", true},     {"<|assistant|>", true}, {"<|observation|>", true},
      {"<think>", false},      {"</think>", false},    {"<tool_call>", false},  {"</tool_call>", false},
      {"<arg_key>", false},    {"</arg_key>", false},  {"<arg_value>", false},  {"</arg_value>", false},
  };
  for (const auto& [content, is_sp] : specials) {
    added.push_back({{"id", next_id++},
                     {"content", content},
                     {"special", is_sp},
                     {"single_word", false},
                     {"lstrip", false},
                     {"rstrip", false},
                     {"normalized", false}});
  }

  Json norm_val = nfc_norm ? Json{{"type", "NFC"}} : Json(nullptr);
  Json root = {
      {"version", "1.0"},
      {"normalizer", norm_val},
      {"pre_tokenizer",
       {{"type", "Sequence"},
        {"pretokenizers",
         Json::array(
             {{{"type", "Split"}, {"pattern", {{"Regex", regex}}}, {"behavior", "Isolated"}, {"invert", false}},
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
        {"ignore_merges", ignore_merges},
        {"vocab", vocab},
        {"merges", merges}}},
  };
  return root.dump();
}

}  // namespace

int main() {
  constexpr std::string_view kChatGlm4Regex =
      "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}"
      "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
  constexpr std::string_view kO200kRegex =
      "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
      "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
      "|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
  constexpr std::string_view kQwen2Regex =
      "(?i:'s|'t|'re|'ve|'m|'ll|'d)"
      "|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+"
      "|\\p{N}"
      "| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*"
      "|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

  // 1. Unified SplitMode::ChatGlm4 + NormalizerKind::None, digit grouping, contractions, and roundtrips.
  const std::vector<std::string> words = {"hello", " world", "987", "654", "321", "don", "'t", "It", "'s", "'re", "foo"};
  const Tokenizer glm_tok = Tokenizer::from_json(make_tokenizer_json(kChatGlm4Regex, words));
  check(glm_tok.split_mode() == Tokenizer::SplitMode::ChatGlm4 &&
            glm_tok.normalizer_kind() == Tokenizer::NormalizerKind::None,
        "detected SplitMode::ChatGlm4 + NormalizerKind::None");

  const auto dig_ids = glm_tok.encode("9876543210", false);
  check(dig_ids.size() == 4, "9876543210 encodes to 4 tokens (987,654,321,0)");
  check(glm_tok.token_bytes(dig_ids[0]) == "987" && glm_tok.token_bytes(dig_ids[1]) == "654" &&
            glm_tok.token_bytes(dig_ids[2]) == "321" && glm_tok.token_bytes(dig_ids[3]) == "0",
        "digit pieces match 3-digit grouping");

  const auto c_ids = glm_tok.encode("'sfoo", false);
  check(c_ids.size() == 2 && glm_tok.token_bytes(c_ids[0]) == "'s" && glm_tok.token_bytes(c_ids[1]) == "foo",
        "contraction-first splits 'sfoo into 's + foo");

  // 2. Combining marks & slash behavior differentiate ChatGlm4, O200k, and independent Nfc normalization.
  const std::string comb = "a\xCC\x81" "b";
  const Tokenizer comb_glm = Tokenizer::from_json(make_tokenizer_json(kChatGlm4Regex, {"a", "\xCC\x81" "b", comb}));
  const Tokenizer comb_glm_nfc =
      Tokenizer::from_json(make_tokenizer_json(kChatGlm4Regex, {"a", "\xCC\x81" "b", "\xC3\xA1" "b", comb}, {}, true));
  const Tokenizer comb_o200 = Tokenizer::from_json(make_tokenizer_json(kO200kRegex, {"a", "\xCC\x81" "b", comb}));
  check(comb_o200.split_mode() == Tokenizer::SplitMode::O200k, "O200k split mode preserved");
  check(comb_glm.encode(comb, false).size() == 2, "ChatGlm4+None excludes \\p{M} from \\p{L}+ (2 tokens)");
  check(comb_glm_nfc.normalizer_kind() == Tokenizer::NormalizerKind::Nfc &&
            comb_glm_nfc.encode(comb, false).size() == 1,
        "independent NFC composes a+U+0301+b into precomposed '\\xC3\\xA1b' (1 token)");
  check(comb_o200.encode(comb, false).size() == 1, "O200k+None includes \\p{M} in letters (1 token)");

  // Independent ignore_merges=false vs ignore_merges=true
  {
    const std::string b_a = bytes_to_gpt2_symbols("a");
    const std::string b_b = bytes_to_gpt2_symbols("b");
    const std::string b_c = bytes_to_gpt2_symbols("c");
    const std::string b_ab = bytes_to_gpt2_symbols("ab");
    const Tokenizer tok_nomerges =
        Tokenizer::from_json(make_tokenizer_json(kChatGlm4Regex, {"ab", "abc"}, {b_a + " " + b_b, b_ab + " " + b_c},
                                                 false, false));
    check(tok_nomerges.encode("ab", false).size() == 1, "ignore_merges=false still merges a+b when merge exists");
    check(tok_nomerges.encode("abcd", false).size() == 2, "ignore_merges=false merges abc + d -> 2 tokens");
  }

  // Slash after CR/LF: O200k absorbs '/' via [\r\n/]* whereas ChatGlm4 uses [\r\n]* so "!\n/a" -> "!\n" + "/a".
  const Tokenizer slash_glm = Tokenizer::from_json(make_tokenizer_json(kChatGlm4Regex, {"!\n", "/a", "!\n/", "a"}));
  const Tokenizer slash_o200 = Tokenizer::from_json(make_tokenizer_json(kO200kRegex, {"!\n", "/a", "!\n/", "a"}));
  const auto sg = slash_glm.encode("!\n/a", false);
  const auto so = slash_o200.encode("!\n/a", false);
  check(sg.size() == 2 && slash_glm.token_bytes(sg[0]) == "!\n" && slash_glm.token_bytes(sg[1]) == "/a",
        "ChatGlm4 does not fold '/' into symbol+[\\r\\n]*");
  check(so.size() == 2 && slash_o200.token_bytes(so[0]) == "!\n/" && slash_o200.token_bytes(so[1]) == "a",
        "O200k retains [\\r\\n/]* behavior");

  // Qwen2 synthetic split mode check (single-digit splitting + NFC)
  const Tokenizer qwen2_syn =
      Tokenizer::from_json(make_tokenizer_json(kQwen2Regex, {"123"}, {}, true, false));
  check(qwen2_syn.split_mode() == Tokenizer::SplitMode::Qwen2 &&
            qwen2_syn.normalizer_kind() == Tokenizer::NormalizerKind::Nfc,
        "detected SplitMode::Qwen2 + NormalizerKind::Nfc");
  check(qwen2_syn.encode("123", false).size() == 3, "Qwen2 splits digits individually (\\p{N})");

  // Lossless UTF-8 roundtrip across CJK, emoji, CRLF, contractions, special/added tags
  const std::vector<std::string> corpus = {
      "hello world",
      "9876543210 don't It's",
      "UTF-8: héllo wörld a\xCC\x81" "b",
      "CJK 你好世界 emoji 👍🏽",
      "tabs\tand\r\nnewlines   end",
      "<|user|>hi<|assistant|><think>hmm</think><tool_call>fn<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>",
  };
  for (const std::string& s : corpus) {
    const auto ids = glm_tok.encode(s, true);
    check(glm_tok.decode(ids) == s, "lossless roundtrip for: " + s);
  }

  // Added tokens metadata
  check(glm_tok.token_id("<|user|>").has_value() && glm_tok.is_special(*glm_tok.token_id("<|user|>")),
        "<|user|> is special");
  check(glm_tok.token_id("<tool_call>").has_value() && !glm_tok.is_special(*glm_tok.token_id("<tool_call>")) &&
            glm_tok.is_added(*glm_tok.token_id("<tool_call>")),
        "<tool_call> is non-special added token");

  // Unknown split regex must be rejected
  bool rejected = false;
  try {
    (void)Tokenizer::from_json(make_tokenizer_json(".*", words));
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  check(rejected, "unknown pre_tokenizer regex rejected");

  // 3. Retain real Qwen3.8-27B ID goldens under unified NormalizerKind::Nfc + SplitMode::Qwen2.
  {
    std::filesystem::path qwen_tok_path = ingine::test::home_path("dev_genius/models/Qwen3.8-27B-NVFP4-482ca0f/tokenizer.json");
    for (const char* alt : {"/mnt/storage/models/Qwen3.8-27B-atlas-11g-ingine/tokenizer.json",
                            "/mnt/nvme/models/Qwen3.8-27B-NVFP4/tokenizer.json"}) {
      if (!std::filesystem::is_regular_file(qwen_tok_path) && std::filesystem::is_regular_file(alt)) {
        qwen_tok_path = alt;
      }
    }
    const char* env = std::getenv("GLM5_QWEN_TOKENIZER_PATH");
    const bool env_set = (env != nullptr && *env != '\0');
    if (env_set) qwen_tok_path = env;
    if (env_set) {
      check(std::filesystem::is_regular_file(qwen_tok_path), "Qwen3.8 tokenizer.json exists for golden check");
    } else if (!std::filesystem::is_regular_file(qwen_tok_path)) {
      std::printf("[skip] Qwen3.8 tokenizer.json not installed; skipping external golden check\n");
    }
    if (std::filesystem::is_regular_file(qwen_tok_path)) {
      const Tokenizer qtok = Tokenizer::load(qwen_tok_path.parent_path());
      check(qtok.split_mode() == Tokenizer::SplitMode::Qwen2 &&
                qtok.normalizer_kind() == Tokenizer::NormalizerKind::Nfc,
            "Qwen3.8 tokenizer loads as SplitMode::Qwen2 + NormalizerKind::Nfc");
      struct QCase {
        const char* name;
        const char* text;
        bool special;
        std::vector<std::int32_t> expected;
      };
      const std::vector<QCase> qcases = {
          {"qwen_ascii_code",
           "def fib(n: int) -> int:\n    return n if n < 2 else fib(n-1) + fib(n-2)\n",
           false,
           {727, 15336, 1393, 25, 514, 8, 1411, 514, 25, 198, 262, 460, 307, 413, 307, 361,
            220, 17, 745, 15336, 1393, 12, 16, 8, 478, 15336, 1393, 12, 17, 8, 198}},
          {"qwen_cjk_emoji",
           "你好世界！Qwen3.8 🧪🔬 café Café",
           false,
           {109266, 96748, 6115, 48, 16451, 18, 13, 23, 10838, 100, 103, 9008, 242, 105, 50203, 63457}},
          {"qwen_nfc_decomposed",
           "Cafe\xcc\x81 e\xcc\x81 \xc3\xa9",
           false,
           {34, 2492, 933, 3825, 3825}},
          {"qwen_digits",
           "2026 123456 9 007",
           false,
           {17, 15, 17, 21, 220, 16, 17, 18, 19, 20, 21, 220, 24, 220, 15, 15, 22}},
          {"qwen_contractions",
           "I'm you're They'LL can't he'd she's we've",
           false,
           {40, 2688, 488, 2224, 2302, 6, 3950, 628, 914, 551, 4035, 1292, 579, 567, 2908}},
          {"qwen_punct_ws",
           "Hello, world!  \n\n  foo/bar\r\n  ",
           false,
           {9419, 11, 1814, 0, 18050, 220, 14785, 47849, 317, 256}},
          {"qwen_special",
           "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\nok</think>\n",
           true,
           {248045, 846, 198, 5834, 248046, 198, 248045, 74455, 198, 248068, 198, 547, 248069, 198}},
      };
      for (const auto& qc : qcases) {
        check(qtok.encode(qc.text, qc.special) == qc.expected, std::string("Qwen golden match: ") + qc.name);
      }
    }
  }

  std::printf("glm5_tokenizer: %d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
