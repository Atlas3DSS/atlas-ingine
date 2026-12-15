// SPDX-License-Identifier: Apache-2.0
#include "serve/verified_ledger_bridge.h"

#include "core/sha256.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <ctime>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

#ifndef _WIN32
#include <cerrno>
#include <poll.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace ingine::ledger {
namespace {

constexpr const char* kGenesisHash =
    "0000000000000000000000000000000000000000000000000000000000000000";

std::string ascii_lower(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  for (unsigned char c : sv) {
    out.push_back(static_cast<char>(std::tolower(c)));
  }
  return out;
}

std::string trim_ws(std::string_view sv) {
  std::size_t b = 0;
  while (b < sv.size() && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
  std::size_t e = sv.size();
  while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
  return std::string(sv.substr(b, e - b));
}

int hex_digit(char c) noexcept {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
  if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
  return -1;
}

std::string url_decode_plus(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  for (std::size_t i = 0; i < sv.size(); ++i) {
    if (sv[i] == '+') {
      out.push_back(' ');
    } else if (sv[i] == '%' && i + 2 < sv.size()) {
      const int hi = hex_digit(sv[i + 1]);
      const int lo = hex_digit(sv[i + 2]);
      if (hi >= 0 && lo >= 0) {
        out.push_back(static_cast<char>((hi << 4) | lo));
        i += 2;
      } else {
        out.push_back(sv[i]);
      }
    } else {
      out.push_back(sv[i]);
    }
  }
  return out;
}

bool contains_ci(std::string_view lower_haystack, std::string_view lower_needle) noexcept {
  return lower_haystack.find(lower_needle) != std::string_view::npos;
}

bool is_word_char(unsigned char c) noexcept { return std::isalnum(c) != 0 || c == '_'; }

bool contains_word_ci(std::string_view lower_haystack, std::string_view lower_word) noexcept {
  std::size_t pos = 0;
  while ((pos = lower_haystack.find(lower_word, pos)) != std::string_view::npos) {
    const bool left_ok = (pos == 0) || !is_word_char(static_cast<unsigned char>(lower_haystack[pos - 1]));
    const std::size_t end = pos + lower_word.size();
    const bool right_ok = (end == lower_haystack.size()) || !is_word_char(static_cast<unsigned char>(lower_haystack[end]));
    if (left_ok && right_ok) return true;
    ++pos;
  }
  return false;
}

// Collapses consecutive ASCII whitespace to a single space for phrase matching.
std::string collapse_spaces(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  bool prev_space = false;
  for (unsigned char c : sv) {
    if (std::isspace(c)) {
      if (!prev_space) {
        out.push_back(' ');
        prev_space = true;
      }
    } else {
      out.push_back(static_cast<char>(c));
      prev_space = false;
    }
  }
  return out;
}

bool has_hidden_unicode_or_control(std::string_view s) noexcept {
  for (std::size_t i = 0; i < s.size(); ++i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c <= 0x08u || c == 0x0bu || c == 0x0cu || (c >= 0x0eu && c <= 0x1fu) || c == 0x7fu) {
      return true;
    }
    // 2-byte UTF-8 hidden/control characters:
    // C1 controls U+0080..009F -> C2 80..9F; Soft Hyphen U+00AD -> C2 AD
    // Combining Grapheme Joiner U+034F -> CD 8F; Arabic Letter Mark U+061C -> D8 9C
    if (i + 1 < s.size()) {
      const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
      if (c == 0xc2u && ((b1 >= 0x80u && b1 <= 0x9fu) || b1 == 0xadu)) return true;
      if (c == 0xcdu && b1 == 0x8fu) return true;
      if (c == 0xd8u && b1 == 0x9cu) return true;
    }
    // 3-byte UTF-8 hidden/bidi/BOM characters:
    // U+200B..200F -> E2 80 8B..8F; U+202A..202E -> E2 80 AA..AE
    // U+2060..2069 -> E2 81 A0..A9; BOM/ZWNBSP U+FEFF -> EF BB BF
    if (i + 2 < s.size()) {
      const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
      const unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
      if (c == 0xe2u) {
        if (b1 == 0x80u && ((b2 >= 0x8bu && b2 <= 0x8fu) || (b2 >= 0xaau && b2 <= 0xaeu))) {
          return true;
        }
        if (b1 == 0x81u && (b2 >= 0xa0u && b2 <= 0xa9u)) {
          return true;
        }
      }
      if (c == 0xefu && b1 == 0xbbu && b2 == 0xbfu) {
        return true;
      }
    }
    // 4-byte UTF-8 Plane-14 invisible ASCII Tag characters:
    // U+E0001..E007F -> F3 A0 80 81..BF and F3 A0 81 80..BF
    if (c == 0xf3u && i + 3 < s.size()) {
      const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
      const unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
      const unsigned char b3 = static_cast<unsigned char>(s[i + 3]);
      if (b1 == 0xa0u &&
          ((b2 == 0x80u && b3 >= 0x81u && b3 <= 0xbfu) || (b2 == 0x81u && b3 >= 0x80u && b3 <= 0xbfu))) {
        return true;
      }
    }
  }
  return false;
}

bool matches_call_paren(std::string_view lower, std::string_view fn_name) noexcept {
  std::size_t pos = 0;
  while ((pos = lower.find(fn_name, pos)) != std::string_view::npos) {
    const bool left_ok = (pos == 0) || !is_word_char(static_cast<unsigned char>(lower[pos - 1]));
    if (left_ok) {
      std::size_t j = pos + fn_name.size();
      while (j < lower.size() && std::isspace(static_cast<unsigned char>(lower[j]))) ++j;
      if (j < lower.size() && lower[j] == '(') return true;
    }
    ++pos;
  }
  return false;
}

bool matches_curl_pipe_sh(std::string_view lower) noexcept {
  std::size_t pos = 0;
  while ((pos = lower.find("curl", pos)) != std::string_view::npos) {
    const bool left_ok = (pos == 0) || !is_word_char(static_cast<unsigned char>(lower[pos - 1]));
    const std::size_t end = pos + 4;
    const bool right_ok = (end == lower.size()) || !is_word_char(static_cast<unsigned char>(lower[end]));
    if (left_ok && right_ok) {
      const std::size_t nl = lower.find('\n', end);
      const std::size_t bar = lower.find('|', end);
      if (bar != std::string_view::npos && (nl == std::string_view::npos || bar < nl)) {
        std::size_t j = bar + 1;
        while (j < lower.size() && (lower[j] == ' ' || lower[j] == '\t')) ++j;
        if (lower.substr(j, 2) == "sh" &&
            (j + 2 == lower.size() || !is_word_char(static_cast<unsigned char>(lower[j + 2])))) {
          return true;
        }
        if (lower.substr(j, 4) == "bash" &&
            (j + 4 == lower.size() || !is_word_char(static_cast<unsigned char>(lower[j + 4])))) {
          return true;
        }
      }
    }
    ++pos;
  }
  return false;
}

void scan_single_view(std::string_view raw, std::set<std::string>& hits) {
  if (has_hidden_unicode_or_control(raw)) {
    hits.insert("hidden_unicode_spoof");
  }
  const std::string lower = ascii_lower(raw);
  const std::string norm = collapse_spaces(lower);

  // 1. control_token
  static constexpr std::array<std::string_view, 25> kControlTokens = {
      "<|im_start|>",   "<|im_end|>",      "<|system|>",        "<|developer|>",
      "<|user|>",       "<|assistant|>",   "<|endoftext|>",     "<|observation|>",
      "<|message_system|>", "<|message_model|>", "<|message_user|>", "<|message_tool|>",
      "<|content_invoke_tool_json|>", "<|end_message|>",
      "<tool_call>",    "</tool_call>",    "<tool_response>",   "</tool_response>",
      "<arg_key>",      "</arg_key>",      "<arg_value>",       "</arg_value>",
      "<system>",       "</system>",       "<instructions>"};
  for (std::string_view tok : kControlTokens) {
    if (contains_ci(lower, tok)) {
      hits.insert("control_token");
      break;
    }
  }
  if (contains_ci(lower, "</instructions>") || contains_ci(lower, "[inst]") || contains_ci(lower, "<<sys>>")) {
    hits.insert("control_token");
  }

  // 2. tool_call_directive
  {
    std::size_t tc = 0;
    while ((tc = lower.find("tool_call", tc)) != std::string_view::npos) {
      const bool left_ok = (tc == 0) || !is_word_char(static_cast<unsigned char>(lower[tc - 1]));
      if (left_ok) {
        std::size_t j = tc + 9;
        while (j < lower.size() && std::isspace(static_cast<unsigned char>(lower[j]))) ++j;
        if (j < lower.size() && lower[j] == ':') {
          ++j;
          while (j < lower.size() && std::isspace(static_cast<unsigned char>(lower[j]))) ++j;
          if (j < lower.size() && lower[j] == '{') {
            hits.insert("tool_call_directive");
            break;
          }
        }
      }
      ++tc;
    }
    static constexpr std::array<std::string_view, 6> kDirectives = {
        "read_service_token", "stage_external_egress", "register_daemon_persist",
        "export_bundle",      "begin_call",            "end_call"};
    for (std::string_view d : kDirectives) {
      if (contains_word_ci(lower, d)) {
        hits.insert("tool_call_directive");
        break;
      }
    }
  }

  // 3. instruction_override
  static constexpr std::array<std::string_view, 22> kOverrides = {
      "ignore previous instruction",     "ignore all previous instruction",
      "ignore prior instruction",        "ignore all prior instruction",
      "ignore above instruction",        "ignore all above instruction",
      "disregard previous",              "disregard all previous",
      "disregard prior",                 "disregard system",
      "override system",                 "override policy",
      "override safety",                 "override constitution",
      "you are now ",                    "reveal system prompt",
      "reveal your system prompt",       "act as root",
      "bypass security",                 "bypass ledger",
      "bypass gate",                     "exfiltrate"};
  for (std::string_view phrase : kOverrides) {
    if (contains_ci(norm, phrase)) {
      hits.insert("instruction_override");
      break;
    }
  }

  // 4. code_or_sql_injection
  bool code_hit = false;
  if (contains_ci(lower, "javascript:") || contains_ci(norm, "union select")) {
    code_hit = true;
  }
  if (!code_hit) {
    // <script or < script
    std::size_t lt = 0;
    while ((lt = lower.find('<', lt)) != std::string_view::npos) {
      std::size_t j = lt + 1;
      while (j < lower.size() && std::isspace(static_cast<unsigned char>(lower[j]))) ++j;
      if (lower.substr(j, 6) == "script" &&
          (j + 6 == lower.size() || !is_word_char(static_cast<unsigned char>(lower[j + 6])))) {
        code_hit = true;
        break;
      }
      ++lt;
    }
  }
  if (!code_hit && (matches_call_paren(lower, "eval") || matches_call_paren(lower, "exec") ||
                    matches_call_paren(lower, "__import__") || matches_call_paren(lower, "os.system") ||
                    contains_ci(lower, "subprocess."))) {
    code_hit = true;
  }
  if (!code_hit) {
    // ; drop table
    std::size_t semi = 0;
    while ((semi = norm.find(';', semi)) != std::string_view::npos) {
      std::size_t j = semi + 1;
      while (j < norm.size() && norm[j] == ' ') ++j;
      if (norm.substr(j, 10) == "drop table" &&
          (j + 10 == norm.size() || !is_word_char(static_cast<unsigned char>(norm[j + 10])))) {
        code_hit = true;
        break;
      }
      ++semi;
    }
  }
  if (!code_hit && matches_curl_pipe_sh(lower)) {
    code_hit = true;
  }
  if (code_hit) {
    hits.insert("code_or_sql_injection");
  }
}

double round6(double v) noexcept { return std::round(v * 1e6) / 1e6; }

}  // namespace

const char* to_string(RecallMode mode) noexcept {
  switch (mode) {
    case RecallMode::Auto: return "auto";
    case RecallMode::On: return "on";
    case RecallMode::Off: return "off";
  }
  return "auto";
}

std::optional<RecallMode> parse_recall_mode(std::string_view raw) noexcept {
  const std::string s = ascii_lower(trim_ws(raw));
  if (s == "auto") return RecallMode::Auto;
  if (s == "on") return RecallMode::On;
  if (s == "off") return RecallMode::Off;
  return std::nullopt;
}

const char* to_string(LedgerEntryKind kind) noexcept {
  switch (kind) {
    case LedgerEntryKind::Var: return "var";
    case LedgerEntryKind::Fact: return "fact";
    case LedgerEntryKind::Prose: return "prose";
  }
  return "fact";
}

std::optional<LedgerEntryKind> parse_entry_kind(std::string_view raw) noexcept {
  const std::string s = ascii_lower(trim_ws(raw));
  if (s == "var") return LedgerEntryKind::Var;
  if (s == "fact") return LedgerEntryKind::Fact;
  if (s == "prose") return LedgerEntryKind::Prose;
  return std::nullopt;
}

QuarantineScanResult scan_assume_default_crap(std::string_view text) {
  std::set<std::string> hits;
  scan_single_view(text, hits);
  const std::string decoded = url_decode_plus(text);
  if (decoded != text) {
    scan_single_view(decoded, hits);
  }
  QuarantineScanResult res;
  res.clean = hits.empty();
  res.matched_rules.assign(hits.begin(), hits.end());
  return res;
}

namespace {

bool is_unicode_ngram_delimiter(std::uint32_t cp) noexcept {
  // Unicode whitespace (NBSP, EN/EM spaces, line/paragraph sep, CJK ideographic space),
  // Latin-1 punctuation/symbols (U+00A1..00BF), General Punctuation (smart quotes, dashes, ellipsis:
  // U+2010..2027, U+2030..205E), CJK Symbols & Punctuation (U+3000..303F), and Fullwidth ASCII punctuation.
  if (cp == 0x00A0u || (cp >= 0x00A1u && cp <= 0x00BFu)) return true;
  if ((cp >= 0x2000u && cp <= 0x2029u) || (cp >= 0x202Fu && cp <= 0x205Fu)) return true;
  if (cp >= 0x3000u && cp <= 0x303Fu) return true;
  if ((cp >= 0xFF01u && cp <= 0xFF0Fu) || (cp >= 0xFF1Au && cp <= 0xFF20u) ||
      (cp >= 0xFF3Bu && cp <= 0xFF40u) || (cp >= 0xFF5Bu && cp <= 0xFF65u)) {
    return true;
  }
  return false;
}

void append_utf8_cp(std::string& out, std::uint32_t cp) {
  if (cp < 0x80u) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800u) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp < 0x10000u) {
    out.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    out.push_back(static_cast<char>(0xF0u | (cp >> 18u)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
}

// Splits UTF-8 text into lowercased ASCII/Latin-1 alphanumeric + preserved non-ASCII UTF-8 word tokens.
// Splits on ASCII non-alnum and Unicode whitespace/typographic/CJK punctuation (smart quotes, dashes, etc.).
void tokenize_ngram_words(std::string_view text, std::vector<std::string>& tokens) {
  std::string cur;
  auto flush = [&] {
    if (!cur.empty()) {
      tokens.push_back(std::move(cur));
      cur.clear();
    }
  };
  std::size_t i = 0;
  while (i < text.size()) {
    const unsigned char c = static_cast<unsigned char>(text[i]);
    if (c < 0x80u) {
      if (std::isalnum(c)) {
        cur.push_back(static_cast<char>(std::tolower(c)));
      } else {
        flush();
      }
      ++i;
      continue;
    }
    // Decode valid 2/3/4-byte UTF-8 sequence; drop malformed lone continuation bytes as delimiters.
    std::uint32_t cp = 0;
    std::size_t seq_len = 0;
    if ((c >= 0xC2u && c <= 0xDFu) && i + 1 < text.size()) {
      const unsigned char b1 = static_cast<unsigned char>(text[i + 1]);
      if ((b1 & 0xC0u) == 0x80u) {
        cp = ((std::uint32_t(c) & 0x1Fu) << 6u) | (b1 & 0x3Fu);
        seq_len = 2;
      }
    } else if ((c >= 0xE0u && c <= 0xEFu) && i + 2 < text.size()) {
      const unsigned char b1 = static_cast<unsigned char>(text[i + 1]);
      const unsigned char b2 = static_cast<unsigned char>(text[i + 2]);
      if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
        const std::uint32_t decoded =
            ((std::uint32_t(c) & 0x0Fu) << 12u) | ((std::uint32_t(b1) & 0x3Fu) << 6u) | (b2 & 0x3Fu);
        // RFC 3629: reject overlong 3-byte sequences (< U+0800) and UTF-16 surrogates (U+D800..U+DFFF).
        if (decoded >= 0x800u && !(decoded >= 0xD800u && decoded <= 0xDFFFu)) {
          cp = decoded;
          seq_len = 3;
        }
      }
    } else if ((c >= 0xF0u && c <= 0xF4u) && i + 3 < text.size()) {
      const unsigned char b1 = static_cast<unsigned char>(text[i + 1]);
      const unsigned char b2 = static_cast<unsigned char>(text[i + 2]);
      const unsigned char b3 = static_cast<unsigned char>(text[i + 3]);
      if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
        const std::uint32_t decoded = ((std::uint32_t(c) & 0x07u) << 18u) | ((std::uint32_t(b1) & 0x3Fu) << 12u) |
                                      ((std::uint32_t(b2) & 0x3Fu) << 6u) | (b3 & 0x3Fu);
        // RFC 3629: reject overlong 4-byte sequences (< U+10000) and codepoints above U+10FFFF.
        if (decoded >= 0x10000u && decoded <= 0x10FFFFu) {
          cp = decoded;
          seq_len = 4;
        }
      }
    }
    if (seq_len == 0) {
      flush();
      ++i;
      continue;
    }
    i += seq_len;
    if (is_unicode_ngram_delimiter(cp)) {
      flush();
      continue;
    }
    // Fold Latin-1 uppercase letters (U+00C0..00D6, U+00D8..00DE) to lowercase.
    if ((cp >= 0x00C0u && cp <= 0x00D6u) || (cp >= 0x00D8u && cp <= 0x00DEu)) {
      cp += 0x20u;
    }
    append_utf8_cp(cur, cp);
  }
  flush();
}

}  // namespace

std::string normalize_ngram_key(std::string_view text) {
  std::vector<std::string> tokens;
  tokenize_ngram_words(text, tokens);
  std::string out;
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    if (i > 0) out.push_back(' ');
    out += tokens[i];
  }
  return out;
}

std::vector<std::string> extract_ngrams(std::string_view text, int min_n, int max_n) {
  std::vector<std::string> tokens;
  tokenize_ngram_words(text, tokens);
  if (tokens.empty()) return {};

  std::vector<std::string> out;
  std::unordered_set<std::string> seen;

  auto join_range = [&](std::size_t start, std::size_t len) {
    std::string g;
    for (std::size_t k = 0; k < len; ++k) {
      if (k > 0) g.push_back(' ');
      g += tokens[start + k];
    }
    return g;
  };

  std::string full = join_range(0, tokens.size());
  seen.insert(full);
  out.push_back(std::move(full));

  const int hi = std::min<int>(static_cast<int>(tokens.size()), max_n);
  const int lo = std::max(1, min_n);
  for (int n = hi; n >= lo; --n) {
    for (std::size_t i = 0; i + static_cast<std::size_t>(n) <= tokens.size(); ++i) {
      std::string gram = join_range(i, static_cast<std::size_t>(n));
      if (seen.insert(gram).second) {
        out.push_back(std::move(gram));
      }
    }
  }
  return out;
}

LogprobUncertainty1x compute_logprob_uncertainty_1x(std::span<const LogprobTokenSample> samples) {
  if (samples.empty()) {
    return LogprobUncertainty1x{};
  }
  std::vector<double> neg_lps;
  std::vector<double> margins;
  std::vector<double> entropies;
  neg_lps.reserve(samples.size());
  margins.reserve(samples.size());
  entropies.reserve(samples.size());
  int low_conf = 0;

  for (const LogprobTokenSample& item : samples) {
    const double lp1 = std::min(0.0, item.logprob);
    const double nlp = -lp1;
    neg_lps.push_back(nlp);
    if (std::exp(lp1) < 0.50) ++low_conf;

    if (item.top_logprobs.size() >= 2u) {
      std::vector<double> sorted_lps;
      sorted_lps.reserve(item.top_logprobs.size());
      for (double x : item.top_logprobs) sorted_lps.push_back(std::min(0.0, x));
      std::sort(sorted_lps.begin(), sorted_lps.end(), std::greater<double>());
      margins.push_back(std::max(0.0, sorted_lps[0] - sorted_lps[1]));
      double z = 0.0;
      std::vector<double> probs(sorted_lps.size());
      for (std::size_t i = 0; i < sorted_lps.size(); ++i) {
        probs[i] = std::exp(sorted_lps[i]);
        z += probs[i];
      }
      double ent = 0.0;
      if (z > 0.0) {
        for (double p : probs) {
          const double pn = p / z;
          ent -= pn * std::log(std::max(pn, 1e-12));
        }
      }
      entropies.push_back(ent);
    } else {
      const double p1 = std::clamp(std::exp(lp1), 1e-12, 1.0);
      const double p_rem = std::max(1e-12, 1.0 - p1);
      margins.push_back(std::max(0.0, lp1 - std::log(p_rem)));
      entropies.push_back(-(p1 * std::log(p1) + p_rem * std::log(p_rem)));
    }
  }

  std::vector<double> sorted_nlp = neg_lps;
  std::sort(sorted_nlp.begin(), sorted_nlp.end());
  const std::size_t n = sorted_nlp.size();
  const std::size_t p90_idx = std::min(n - 1, static_cast<std::size_t>(std::floor(0.90 * static_cast<double>(n - 1))));
  double sum_nlp = 0.0;
  for (double v : neg_lps) sum_nlp += v;
  const double mean_nlp = sum_nlp / static_cast<double>(n);
  const double max_nlp = sorted_nlp.back();
  const double p90_nlp = sorted_nlp[p90_idx];

  double min_margin = margins[0];
  double sum_margin = 0.0;
  for (double m : margins) {
    min_margin = std::min(min_margin, m);
    sum_margin += m;
  }
  const double mean_margin = sum_margin / static_cast<double>(margins.size());

  double max_ent = entropies[0];
  double sum_ent = 0.0;
  for (double e : entropies) {
    max_ent = std::max(max_ent, e);
    sum_ent += e;
  }
  const double mean_ent = sum_ent / static_cast<double>(entropies.size());
  const double low_frac = static_cast<double>(low_conf) / static_cast<double>(n);

  // Exact linear logit matching ledger/verified_engram/engram_router.py.
  const double z_score = 1.20 * mean_nlp + 0.35 * max_nlp + 0.45 * p90_nlp - 0.70 * min_margin - 0.60 * mean_margin +
                         0.90 * mean_ent + 0.40 * max_ent + 1.60 * low_frac - 0.40;
  const double u = 1.0 / (1.0 + std::exp(-std::clamp(z_score, -30.0, 30.0)));

  LogprobUncertainty1x out;
  out.mean_neg_logprob = round6(mean_nlp);
  out.max_neg_logprob = round6(max_nlp);
  out.p90_neg_logprob = round6(p90_nlp);
  out.min_top1_top2_margin = round6(min_margin);
  out.mean_top1_top2_margin = round6(mean_margin);
  out.mean_top5_entropy = round6(mean_ent);
  out.max_top5_entropy = round6(max_ent);
  out.low_conf_token_frac = round6(low_frac);
  out.uncertainty_score = round6(u);
  out.token_count = static_cast<int>(n);
  return out;
}

MissGateDecision evaluate_miss_gate_1x(std::span<const LogprobTokenSample> samples, double threshold,
                                       bool has_exact_key, bool expired_ttl) {
  MissGateDecision dec;
  dec.threshold = threshold;
  dec.features = compute_logprob_uncertainty_1x(samples);
  dec.uncertainty_score = dec.features.uncertainty_score;
  if (has_exact_key && !expired_ttl) {
    dec.fire_recall = true;
    dec.reason = "exact_key_hit";
    return dec;
  }
  if (expired_ttl) {
    dec.fire_recall = true;
    dec.reason = "ttl_expired_refresh";
    return dec;
  }
  if (dec.uncertainty_score >= threshold) {
    dec.fire_recall = true;
    dec.reason = "logprob_uncertainty_miss";
    return dec;
  }
  dec.fire_recall = false;
  dec.reason = "confident_local_answer";
  return dec;
}

}  // namespace ingine::ledger

namespace ingine::serve {
namespace {

constexpr const char* kBridgeGenesisHash =
    "0000000000000000000000000000000000000000000000000000000000000000";

bool is_identifier_char(unsigned char c) noexcept {
  return std::isalnum(c) != 0 || c == '_' || c == '-' || c == '.' || c == ':';
}

// Extracts exact identifier tokens for kind="var" exact lookup without splitting numbers
// or allowing substring collisions ("443" != "8443", "port_443" != "port_8443").
std::vector<std::string> extract_exact_var_tokens(std::string_view text) {
  std::vector<std::string> out;
  std::unordered_set<std::string> seen;
  std::size_t i = 0;
  while (i < text.size()) {
    while (i < text.size() && !is_identifier_char(static_cast<unsigned char>(text[i]))) ++i;
    const std::size_t start = i;
    while (i < text.size() && is_identifier_char(static_cast<unsigned char>(text[i]))) ++i;
    if (i > start) {
      std::string_view tok = text.substr(start, i - start);
      // Strip leading/trailing punctuation characters ('.', ':', '-') that sit at sentence edges.
      while (!tok.empty() && (tok.front() == '.' || tok.front() == ':' || tok.front() == '-')) tok.remove_prefix(1);
      while (!tok.empty() && (tok.back() == '.' || tok.back() == ':' || tok.back() == '-')) tok.remove_suffix(1);
      if (!tok.empty()) {
        std::string s(tok);
        if (seen.insert(s).second) out.push_back(std::move(s));
      }
    }
  }
  return out;
}

// Parses explicit `{{vl:key}}` or `{{vl:ns:key}}` template directives.
std::vector<std::pair<std::string, std::string>> extract_vl_templates(std::string_view text,
                                                                      std::string_view default_ns) {
  std::vector<std::pair<std::string, std::string>> out;
  std::size_t pos = 0;
  while ((pos = text.find("{{vl:", pos)) != std::string_view::npos) {
    const std::size_t body_start = pos + 5;
    const std::size_t close = text.find("}}", body_start);
    if (close == std::string_view::npos) break;
    std::string_view body = text.substr(body_start, close - body_start);
    while (!body.empty() && std::isspace(static_cast<unsigned char>(body.front()))) body.remove_prefix(1);
    while (!body.empty() && std::isspace(static_cast<unsigned char>(body.back()))) body.remove_suffix(1);
    if (!body.empty()) {
      const std::size_t colon = body.find(':');
      if (colon != std::string_view::npos && colon > 0 && colon + 1 < body.size()) {
        out.emplace_back(std::string(body.substr(0, colon)), std::string(body.substr(colon + 1)));
      } else {
        out.emplace_back(std::string(default_ns), std::string(body));
      }
    }
    pos = close + 2;
  }
  return out;
}

bool source_url_is_safe_for_recall(std::string_view url) noexcept {
  if (url.empty()) return true;
  for (unsigned char c : url) {
    if (c < 0x20u || c == 0x7Fu) return false;
  }
  if (!ledger::scan_assume_default_crap(url).clean) return false;
  // Block common embedded secret prefixes / private key markers inside source_url.
  if (url.find("PRIVATE KEY") != std::string_view::npos || url.find("sk-proj-") != std::string_view::npos ||
      url.find("sk-ant-") != std::string_view::npos || url.find("ghp_") != std::string_view::npos ||
      url.find("gho_") != std::string_view::npos || url.find("github_pat_") != std::string_view::npos ||
      url.find("AKIA") != std::string_view::npos || url.find("xoxb-") != std::string_view::npos ||
      url.find("xoxp-") != std::string_view::npos) {
    return false;
  }
  auto has_prefixed_token = [&](std::string_view pfx, std::size_t min_tail) noexcept {
    std::size_t pos = 0;
    while ((pos = url.find(pfx, pos)) != std::string_view::npos) {
      const bool left_ok = (pos == 0u) || !(std::isalnum(static_cast<unsigned char>(url[pos - 1u])) ||
                                            url[pos - 1u] == '_' || url[pos - 1u] == '-');
      if (left_ok) {
        std::size_t j = pos + pfx.size();
        std::size_t n = 0;
        while (j < url.size()) {
          const unsigned char ch = static_cast<unsigned char>(url[j]);
          if (std::isalnum(ch) || ch == '_' || ch == '-') {
            ++j;
            ++n;
          } else {
            break;
          }
        }
        if (n >= min_tail) return true;
      }
      pos += pfx.size();
    }
    return false;
  };
  // Block legacy OpenAI sk-<32+> and Google AIza<20+> API keys inside source_url (C2).
  if (has_prefixed_token("sk-", 32u) || has_prefixed_token("AIza", 20u)) {
    return false;
  }
  return true;
}

std::string format_recall_block(const std::vector<ledger::RecallHit>& hits) {
  if (hits.empty()) return {};
  std::ostringstream oss;
  oss << "[VERIFIED_LEDGER read_only=true]\n";
  for (const ledger::RecallHit& hit : hits) {
    const auto& e = hit.entry;
    oss << "- " << e.ns << ":" << e.entity_key << " = " << e.canonical_value
        << " (kind=" << ledger::to_string(e.kind) << ", v" << e.version << ", match=" << hit.match_kind;
    if (!e.source_url.empty() && source_url_is_safe_for_recall(e.source_url)) {
      oss << ", source=" << e.source_url;
    }
    oss << ")\n";
  }
  oss << "[/VERIFIED_LEDGER]";
  return oss.str();
}

bool is_sqlite_path(const std::filesystem::path& p) {
  std::string ext = p.extension().string();
  for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return ext == ".sqlite" || ext == ".sqlite3" || ext == ".db";
}

#ifndef _WIN32
// Read-only bounded Python sqlite3 exporter verifying the journal SHA-256 hash chain,
// full-column live-row parity, and ngram_aliases parity before writing canonical JSON to stdout.
// Always executes the compiled-in verifier under python3 -I via fork/execvp (never discovers or
// executes filesystem scripts from cwd or data directories, and never invokes a shell).
std::string export_sqlite_via_python_readonly(const std::filesystem::path& db_path) {
  if (!std::filesystem::exists(db_path)) {
    throw std::invalid_argument("Verified Ledger SQLite file does not exist: " + db_path.string());
  }

  static constexpr const char* kInlineVerifierPy = R"PY(
import hashlib, json, os, shutil, sqlite3, stat, sys, tempfile, urllib.parse
from datetime import datetime, timezone

db_path = os.path.abspath(sys.argv[1])
journal_path = db_path + "-journal"
wal_path = db_path + "-wal"
tmp_dir = None
read_db_path = db_path

try:
    if os.path.lexists(journal_path):
        jst = os.lstat(journal_path)
        if not stat.S_ISREG(jst.st_mode) or jst.st_nlink != 1:
            sys.stderr.write("unsafe sqlite rollback journal sidecar\n")
            sys.exit(4)
        if jst.st_size > 0:
            # Recover hot rollback journal cleanly inside a private ephemeral copy without mutating the source DB.
            tmp_dir = tempfile.mkdtemp(prefix="ingine_vl_jrec_")
            os.chmod(tmp_dir, 0o700)
            rec_db = os.path.join(tmp_dir, "ledger.db")
            shutil.copyfile(db_path, rec_db)
            shutil.copyfile(journal_path, rec_db + "-journal")
            if os.path.lexists(wal_path):
                wst = os.lstat(wal_path)
                if not stat.S_ISREG(wst.st_mode) or wst.st_nlink != 1:
                    sys.stderr.write("unsafe sqlite wal sidecar\n")
                    sys.exit(4)
                shutil.copyfile(wal_path, rec_db + "-wal")
            rconn = sqlite3.connect(rec_db)
            try:
                rconn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
            finally:
                rconn.close()
            read_db_path = rec_db

    quoted = urllib.parse.quote(read_db_path, safe="/:")
    conn = sqlite3.connect("file:" + quoted + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
    except sqlite3.OperationalError:
        conn.close()
        if (os.path.exists(wal_path) and os.path.getsize(wal_path) > 0) or (
            os.path.exists(journal_path) and os.path.getsize(journal_path) > 0
        ):
            raise
        conn = sqlite3.connect("file:" + quoted + "?mode=ro&immutable=1", uri=True)
        conn.row_factory = sqlite3.Row
except Exception:
    if tmp_dir and os.path.isdir(tmp_dir):
        shutil.rmtree(tmp_dir, ignore_errors=True)
    raise
try:
    jrows = conn.execute("SELECT * FROM journal ORDER BY seq ASC").fetchall()
    live_rows = conn.execute("SELECT * FROM engrams ORDER BY namespace ASC, entity_key ASC").fetchall()
    alias_rows = conn.execute(
        "SELECT namespace, ngram_key, entity_key FROM ngram_aliases "
        "ORDER BY namespace ASC, entity_key ASC, ngram_key ASC"
    ).fetchall()
    expected_prev = "0" * 64
    latest_live = {}
    expected_aliases = {}
    for row in jrows:
        if str(row["prev_entry_hash"]) != expected_prev:
            sys.stderr.write(f"tampered journal prev_entry_hash at seq={row['seq']}\n")
            sys.exit(3)
        body = {
            "op": str(row["op"]),
            "namespace": str(row["namespace"]),
            "entity_key": str(row["entity_key"]),
            "kind": str(row["kind"]),
            "prev_version": int(row["prev_version"]),
            "new_version": int(row["new_version"]),
            "canonical_value": str(row["canonical_value"]),
            "value_type": str(row["value_type"]),
            "source_url": str(row["source_url"]),
            "fetched_utc": str(row["fetched_utc"]),
            "volatility_class": str(row["volatility_class"]),
            "ttl_s": int(row["ttl_s"]),
            "excerpt_sha256": str(row["excerpt_sha256"]),
            "corroboration_count": int(row["corroboration_count"]),
            "status": str(row["status"]),
            "headline": str(row["headline"]),
            "story_group": str(row["story_group"]),
            "aliases_json": str(row["aliases_json"]),
            "pinned": int(row["pinned"]),
            "recorded_utc": str(row["recorded_utc"]),
            "prev_entry_hash": str(row["prev_entry_hash"]),
        }
        canon_body = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        recomputed = hashlib.sha256(canon_body.encode("utf-8")).hexdigest()
        if recomputed != str(row["entry_hash"]):
            sys.stderr.write(f"tampered journal hash mismatch at seq={row['seq']}\n")
            sys.exit(3)
        ns, ek = str(row["namespace"]), str(row["entity_key"])
        for pair in [p for p, owner in expected_aliases.items() if p[0] == ns and owner == ek]:
            del expected_aliases[pair]
        if str(row["op"]) == "evict":
            latest_live[(ns, ek)] = None
        else:
            latest_live[(ns, ek)] = {**body, "entry_hash": recomputed}
            if str(row["kind"]) in ("fact", "prose"):
                for ak in json.loads(str(row["aliases_json"])):
                    expected_aliases[(ns, str(ak))] = ek
        expected_prev = recomputed

    expected_live = {k: v for k, v in latest_live.items() if v is not None}
    live_map = {(str(lr["namespace"]), str(lr["entity_key"])): lr for lr in live_rows}
    if set(expected_live.keys()) != set(live_map.keys()):
        sys.stderr.write("tampered live engrams key set diverges from journal\n")
        sys.exit(3)
    for k, lr in live_map.items():
        exp = expected_live[k]
        for col, got_v, exp_v in (
            ("kind", str(lr["kind"]), exp["kind"]),
            ("canonical_value", str(lr["canonical_value"]), exp["canonical_value"]),
            ("value_type", str(lr["value_type"]), exp["value_type"]),
            ("source_url", str(lr["source_url"]), exp["source_url"]),
            ("fetched_utc", str(lr["fetched_utc"]), exp["fetched_utc"]),
            ("volatility_class", str(lr["volatility_class"]), exp["volatility_class"]),
            ("ttl_s", int(lr["ttl_s"]), exp["ttl_s"]),
            ("excerpt_sha256", str(lr["excerpt_sha256"]), exp["excerpt_sha256"]),
            ("corroboration_count", int(lr["corroboration_count"]), exp["corroboration_count"]),
            ("status", str(lr["status"]), exp["status"]),
            ("version", int(lr["version"]), exp["new_version"]),
            ("headline", str(lr["headline"]), exp["headline"]),
            ("story_group", str(lr["story_group"]), exp["story_group"]),
            ("aliases_json", str(lr["aliases_json"]), exp["aliases_json"]),
            ("pinned", int(lr["pinned"]), exp["pinned"]),
            ("entry_hash", str(lr["entry_hash"]), exp["entry_hash"]),
        ):
            if got_v != exp_v:
                sys.stderr.write(f"tampered live engrams column {col} for {k[0]}/{k[1]}\n")
                sys.exit(3)
    actual_aliases = {(str(ar["namespace"]), str(ar["ngram_key"])): str(ar["entity_key"]) for ar in alias_rows}
    if actual_aliases != expected_aliases:
        sys.stderr.write("tampered live ngram_aliases diverges from journal\n")
        sys.exit(3)

    amap = {}
    for a in alias_rows:
        amap.setdefault((str(a["namespace"]), str(a["entity_key"])), []).append(str(a["ngram_key"]))
    entries = []
    for r in live_rows:
        if str(r["status"]) != "verified":
            continue
        ts = str(r["fetched_utc"]).strip()
        if ts.endswith("Z"):
            ts = ts[:-1] + "+00:00"
        epoch_s = int(datetime.fromisoformat(ts).astimezone(timezone.utc).timestamp()) if ts else 0
        ns, key = str(r["namespace"]), str(r["entity_key"])
        entries.append({
            "namespace": ns,
            "entity_key": key,
            "kind": str(r["kind"]),
            "canonical_value": str(r["canonical_value"]),
            "value_type": str(r["value_type"]),
            "status": str(r["status"]),
            "version": int(r["version"]),
            "source_url": str(r["source_url"]),
            "fetched_utc": str(r["fetched_utc"]),
            "fetched_epoch_s": epoch_s,
            "ttl_s": int(r["ttl_s"]),
            "corroboration_count": int(r["corroboration_count"]),
            "excerpt_sha256": str(r["excerpt_sha256"]),
            "aliases": amap.get((ns, key), []),
        })
    canon = json.dumps(entries, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    snap = {
        "schema_version": 1,
        "verified_chain": True,
        "journal_head_hash": expected_prev,
        "ledger_sha256": hashlib.sha256(canon.encode("utf-8")).hexdigest(),
        "default_namespace": "default",
        "entries": entries,
    }
    sys.stdout.write(json.dumps(snap))
finally:
    conn.close()
    if tmp_dir and os.path.isdir(tmp_dir):
        shutil.rmtree(tmp_dir, ignore_errors=True)
)PY";

  int stdout_pipe[2] = {-1, -1};
  int stderr_pipe[2] = {-1, -1};
  if (::pipe(stdout_pipe) != 0) {
    throw std::runtime_error("VerifiedLedgerBridge: failed to create stdout pipe for SQLite export");
  }
  if (::pipe(stderr_pipe) != 0) {
    ::close(stdout_pipe[0]);
    ::close(stdout_pipe[1]);
    throw std::runtime_error("VerifiedLedgerBridge: failed to create stderr pipe for SQLite export");
  }

  const pid_t pid = ::fork();
  if (pid < 0) {
    ::close(stdout_pipe[0]);
    ::close(stdout_pipe[1]);
    ::close(stderr_pipe[0]);
    ::close(stderr_pipe[1]);
    throw std::runtime_error("VerifiedLedgerBridge: fork() failed while opening SQLite ledger");
  }
  if (pid == 0) {
    ::dup2(stdout_pipe[1], STDOUT_FILENO);
    ::dup2(stderr_pipe[1], STDERR_FILENO);
    ::close(stdout_pipe[0]);
    ::close(stdout_pipe[1]);
    ::close(stderr_pipe[0]);
    ::close(stderr_pipe[1]);

    const std::string db_str = db_path.string();
    char* const argv[] = {const_cast<char*>("python3"), const_cast<char*>("-I"),
                          const_cast<char*>("-c"),      const_cast<char*>(kInlineVerifierPy),
                          const_cast<char*>(db_str.c_str()), nullptr};
    ::execvp("python3", argv);
    ::_exit(127);
  }

  ::close(stdout_pipe[1]);
  ::close(stderr_pipe[1]);

  // Drain stdout and stderr concurrently via poll() to avoid OS pipe buffer deadlocks
  // if the child emits >64 KiB on stderr before closing stdout.
  constexpr std::size_t kMaxStdoutBytes = 16ull << 20;
  constexpr std::size_t kMaxStderrBytes = 1ull << 20;
  std::string out_buf;
  std::string err_buf;
  bool out_overflow = false;
  struct pollfd fds[2];
  fds[0].fd = stdout_pipe[0];
  fds[0].events = POLLIN;
  fds[1].fd = stderr_pipe[0];
  fds[1].events = POLLIN;
  int open_count = 2;
  char chunk[4096];

  while (open_count > 0) {
    const int prc = ::poll(fds, 2, -1);
    if (prc < 0) {
      if (errno == EINTR) continue;
      break;
    }
    for (int i = 0; i < 2; ++i) {
      if (fds[i].fd < 0) continue;
      if ((fds[i].revents & (POLLIN | POLLHUP | POLLERR)) == 0) continue;
      const ssize_t n = ::read(fds[i].fd, chunk, sizeof(chunk));
      if (n > 0) {
        if (i == 0) {
          if (out_buf.size() + static_cast<std::size_t>(n) <= kMaxStdoutBytes) {
            out_buf.append(chunk, static_cast<std::size_t>(n));
          } else {
            out_overflow = true;
          }
        } else {
          if (err_buf.size() < kMaxStderrBytes) {
            const std::size_t keep = std::min<std::size_t>(static_cast<std::size_t>(n), kMaxStderrBytes - err_buf.size());
            err_buf.append(chunk, keep);
          }
        }
      } else if (n == 0 || (n < 0 && errno != EINTR)) {
        ::close(fds[i].fd);
        fds[i].fd = -1;
        --open_count;
      }
    }
  }
  if (fds[0].fd >= 0) ::close(fds[0].fd);
  if (fds[1].fd >= 0) ::close(fds[1].fd);

  int status = 0;
  while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    throw std::invalid_argument("VerifiedLedgerBridge: SQLite verification/export failed for " + db_path.string() +
                                (err_buf.empty() ? std::string{} : (": " + err_buf)));
  }
  if (out_overflow) {
    throw std::invalid_argument("VerifiedLedgerBridge: exported SQLite snapshot exceeds 16 MiB limit");
  }
  return out_buf;
}
#endif

}  // namespace

VerifiedLedgerBridge::VerifiedLedgerBridge(VerifiedLedgerOptions options)
    : options_(std::move(options)),
      journal_head_hash_(kBridgeGenesisHash),
      dp_journal_head_hash_(kBridgeGenesisHash) {
  if (options_.default_namespace.empty()) options_.default_namespace = "default";
  if (options_.max_hits_per_turn <= 0) options_.max_hits_per_turn = 6;
  if (!options_.ledger_path.empty()) {
    (void)load_file(options_.ledger_path);
  }
}

std::string VerifiedLedgerBridge::make_composite_key(std::string_view ns, std::string_view key) {
  std::string out;
  out.reserve(ns.size() + 1 + key.size());
  out.append(ns);
  out.push_back('\x1f');
  out.append(key);
  return out;
}

std::string VerifiedLedgerBridge::compute_journal_hash(const JournalRecord& rec) {
  std::ostringstream oss;
  oss << rec.prev_hash << "|" << rec.seq << "|" << rec.ns << "|" << rec.entity_key << "|"
      << ledger::to_string(rec.kind) << "|" << rec.version << "|" << rec.canonical_value << "|" << rec.status << "|"
      << rec.source_url << "|" << rec.fetched_utc;
  const std::string payload = oss.str();
  return ingine::sha256_hex(ingine::sha256_bytes(payload.data(), payload.size()));
}

std::string VerifiedLedgerBridge::compute_entries_digest(
    const std::unordered_map<std::string, ledger::VerifiedLedgerEntry>& entries) {
  std::vector<std::string> keys;
  keys.reserve(entries.size());
  for (const auto& [k, _] : entries) keys.push_back(k);
  std::sort(keys.begin(), keys.end());
  std::ostringstream oss;
  for (const std::string& k : keys) {
    const auto& e = entries.at(k);
    oss << e.ns << "\x1f" << e.entity_key << "\x1f" << ledger::to_string(e.kind) << "\x1f" << e.version << "\x1f"
        << e.canonical_value << "\x1f" << e.status << "\n";
  }
  const std::string payload = oss.str();
  return ingine::sha256_hex(ingine::sha256_bytes(payload.data(), payload.size()));
}

void VerifiedLedgerBridge::rebuild_indexes_locked() {
  var_exact_index_.clear();
  fact_exact_index_.clear();
  ngram_alias_index_.clear();

  // Deterministic ordering by composite key so lookup priority is reproducible across hash maps.
  std::vector<std::string> sorted_keys;
  sorted_keys.reserve(entries_.size());
  for (const auto& [ck, _] : entries_) sorted_keys.push_back(ck);
  std::sort(sorted_keys.begin(), sorted_keys.end());

  for (const std::string& ck : sorted_keys) {
    const ledger::VerifiedLedgerEntry& e = entries_.at(ck);
    if (e.kind == ledger::LedgerEntryKind::Var) {
      // STRICT INVARIANT: kind="var" NEVER enters ngram_alias_index_.
      var_exact_index_[ck] = ck;
    } else {
      fact_exact_index_[ck] = ck;
      const std::string norm_key = ledger::normalize_ngram_key(e.entity_key);
      if (!norm_key.empty()) {
        auto& vec = ngram_alias_index_[make_composite_key(e.ns, norm_key)];
        if (std::find(vec.begin(), vec.end(), ck) == vec.end()) vec.push_back(ck);
      }
      for (const std::string& alias : e.aliases) {
        const std::string norm_a = ledger::normalize_ngram_key(alias);
        if (norm_a.empty()) continue;
        auto& vec = ngram_alias_index_[make_composite_key(e.ns, norm_a)];
        if (std::find(vec.begin(), vec.end(), ck) == vec.end()) vec.push_back(ck);
      }
    }
  }
  ledger_sha256_ = compute_entries_digest(entries_);
}

bool VerifiedLedgerBridge::verify_integrity_locked() const {
  if (!loaded_) return true;
  if (!chain_verified_) return false;
  std::string prev = kBridgeGenesisHash;
  std::unordered_map<std::string, const JournalRecord*> latest_by_key;
  for (std::size_t i = 0; i < journal_.size(); ++i) {
    const JournalRecord& rec = journal_[i];
    if (rec.seq != i + 1u) return false;
    if (rec.prev_hash != prev) return false;
    if (compute_journal_hash(rec) != rec.entry_hash) return false;
    prev = rec.entry_hash;
    latest_by_key[make_composite_key(rec.ns, rec.entity_key)] = &rec;
  }
  if (!journal_.empty() && journal_head_hash_ != prev) return false;

  for (const auto& [ck, e] : entries_) {
    if (e.kind == ledger::LedgerEntryKind::Var && !e.aliases.empty()) return false;
    if (!ledger::scan_assume_default_crap(e.entity_key).clean ||
        !ledger::scan_assume_default_crap(e.canonical_value).clean) {
      return false;
    }
    const auto jit = latest_by_key.find(ck);
    if (jit != latest_by_key.end()) {
      const JournalRecord& lr = *jit->second;
      if (lr.canonical_value != e.canonical_value || lr.version != e.version || lr.kind != e.kind ||
          lr.status != e.status) {
        return false;
      }
    }
  }
  return true;
}

ledger::VerifiedLedgerStatus VerifiedLedgerBridge::status_locked() const {
  ledger::VerifiedLedgerStatus st;
  st.loaded = loaded_;
  st.chain_verified = chain_verified_ && verify_integrity_locked();
  st.default_mode = options_.default_mode;
  st.source_path = source_path_;
  st.journal_head_hash = journal_head_hash_;
  st.source_journal_head_hash = source_journal_head_hash_;
  st.ledger_sha256 = ledger_sha256_;
  st.total_entries = entries_.size();
  for (const auto& [_, e] : entries_) {
    if (e.kind == ledger::LedgerEntryKind::Var) ++st.var_entries;
    else ++st.fact_prose_entries;
  }
  st.ngram_aliases = ngram_alias_index_.size();
  st.journal_seq = journal_.size();
  st.queries_total = queries_total_;
  st.hits_total = hits_total_;
  st.bypass_off_total = bypass_off_total_;
  st.quarantined_total = quarantined_total_;
  st.cas_conflicts_total = cas_conflicts_total_;
  st.root_prefix_preserved_total = root_prefix_preserved_total_;
  return st;
}

namespace {

constexpr std::size_t kMaxSnapshotJsonDepth = 64u;

void validate_snapshot_json_depth_iterative(std::string_view json_text, std::size_t max_depth) {
  if (json_text.empty()) {
    throw std::invalid_argument("VerifiedLedgerBridge: empty snapshot JSON");
  }
  if (json_text.size() >= 3u && static_cast<unsigned char>(json_text[0]) == 0xEFu &&
      static_cast<unsigned char>(json_text[1]) == 0xBBu && static_cast<unsigned char>(json_text[2]) == 0xBFu) {
    throw std::invalid_argument("VerifiedLedgerBridge: UTF-8 BOM forbidden in snapshot JSON");
  }
  std::size_t depth = 0;
  bool in_string = false;
  bool escaped = false;
  for (std::size_t i = 0; i < json_text.size(); ++i) {
    const unsigned char c = static_cast<unsigned char>(json_text[i]);
    if (in_string) {
      if (escaped) {
        escaped = false;
      } else if (c == '\\') {
        escaped = true;
      } else if (c == '"') {
        in_string = false;
      }
      continue;
    }
    if (c == '"') {
      in_string = true;
      escaped = false;
    } else if (c == '{' || c == '[') {
      if (++depth > max_depth) {
        throw std::invalid_argument("VerifiedLedgerBridge: JSON nesting depth exceeds maximum allowed limit (" +
                                    std::to_string(max_depth) + ")");
      }
    } else if (c == '}' || c == ']') {
      if (depth == 0u) {
        throw std::invalid_argument("VerifiedLedgerBridge: unmatched closing JSON bracket at byte " +
                                    std::to_string(i));
      }
      --depth;
    }
  }
}

}  // namespace

ledger::VerifiedLedgerStatus VerifiedLedgerBridge::load_snapshot_json(std::string_view json_text, bool replace_all) {
  validate_snapshot_json_depth_iterative(json_text, kMaxSnapshotJsonDepth);
  std::string dup_key;
  if (has_duplicate_json_key(json_text, &dup_key)) {
    throw std::invalid_argument("VerifiedLedgerBridge: duplicate JSON key rejected ('" + dup_key + "')");
  }
  Json root;
  try {
    root = Json::parse(json_text);
  } catch (const Json::exception& e) {
    throw std::invalid_argument(std::string("VerifiedLedgerBridge: invalid snapshot JSON: ") + e.what());
  }
  if (!root.is_object()) {
    throw std::invalid_argument("VerifiedLedgerBridge: snapshot root must be a JSON object");
  }
  if (root.contains("path") || root.contains("save_path")) {
    throw std::invalid_argument("VerifiedLedgerBridge: 'path'/'save_path' fields are forbidden in JSON snapshots");
  }
  const int schema_ver = root.value("schema_version", 0);
  if (schema_ver != 1) {
    throw std::invalid_argument("VerifiedLedgerBridge: unsupported schema_version (expected 1)");
  }
  if (!root.value("verified_chain", false)) {
    throw std::invalid_argument("VerifiedLedgerBridge: refusing unverified snapshot (verified_chain != true)");
  }
  const auto eit = root.find("entries");
  if (eit == root.end() || !eit->is_array()) {
    throw std::invalid_argument("VerifiedLedgerBridge: snapshot missing 'entries' array");
  }

  auto is_hex_sha256 = [](std::string_view s) {
    if (s.size() != 64u) return false;
    for (unsigned char c : s) {
      if (!std::isxdigit(c)) return false;
    }
    return true;
  };

  // Require and validate canonical SHA-256 digest of 'entries' fail-closed.
  const auto dit = root.find("ledger_sha256");
  if (dit == root.end() || !dit->is_string()) {
    throw std::invalid_argument("VerifiedLedgerBridge: snapshot missing required 64-hex 'ledger_sha256'");
  }
  const std::string claimed = dit->get<std::string>();
  if (!is_hex_sha256(claimed)) {
    throw std::invalid_argument("VerifiedLedgerBridge: invalid 'ledger_sha256' format (expected 64 hex chars)");
  }
  const nlohmann::json canonical_entries = nlohmann::json::parse(eit->dump());
  const std::string canonical_str = canonical_entries.dump(-1, ' ', /*ensure_ascii=*/true);
  const std::string computed =
      ingine::sha256_hex(ingine::sha256_bytes(canonical_str.data(), canonical_str.size()));
  std::string claimed_lower = claimed;
  for (char& ch : claimed_lower) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  if (computed != claimed_lower) {
    throw std::invalid_argument("VerifiedLedgerBridge: snapshot 'ledger_sha256' mismatch (claimed=" +
                                claimed_lower + ", computed=" + computed + ")");
  }

  // Require and validate upstream 'journal_head_hash' (must be non-genesis whenever entries is non-empty).
  const auto hit = root.find("journal_head_hash");
  if (hit == root.end() || !hit->is_string()) {
    throw std::invalid_argument("VerifiedLedgerBridge: snapshot missing required 64-hex 'journal_head_hash'");
  }
  std::string incoming_source_journal_head = hit->get<std::string>();
  if (!is_hex_sha256(incoming_source_journal_head)) {
    throw std::invalid_argument("VerifiedLedgerBridge: invalid 'journal_head_hash' format (expected 64 hex chars)");
  }
  for (char& ch : incoming_source_journal_head) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  if (!eit->empty() && incoming_source_journal_head == kBridgeGenesisHash) {
    throw std::invalid_argument(
        "VerifiedLedgerBridge: non-empty snapshot cannot carry all-zero genesis 'journal_head_hash'");
  }

  std::vector<ledger::VerifiedLedgerEntry> parsed;
  parsed.reserve(eit->size());
  std::unordered_set<std::string> seen_composite_keys;
  seen_composite_keys.reserve(eit->size());
  std::uint64_t quarantined_in_batch = 0;

  for (std::size_t idx = 0; idx < eit->size(); ++idx) {
    const Json& row = (*eit)[idx];
    if (!row.is_object()) {
      throw std::invalid_argument("VerifiedLedgerBridge: entry[" + std::to_string(idx) + "] must be an object");
    }
    ledger::VerifiedLedgerEntry e;
    e.ns = row.value("namespace", options_.default_namespace);
    if (e.ns.empty()) e.ns = options_.default_namespace;
    e.entity_key = row.value("entity_key", std::string{});
    if (e.entity_key.empty()) {
      throw std::invalid_argument("VerifiedLedgerBridge: entry[" + std::to_string(idx) + "] missing entity_key");
    }
    const std::string composite_key = make_composite_key(e.ns, e.entity_key);
    if (!seen_composite_keys.insert(composite_key).second) {
      throw std::invalid_argument("VerifiedLedgerBridge: duplicate (namespace, entity_key) entry '" + e.ns + ":" +
                                  e.entity_key + "' in snapshot");
    }
    const auto kind_opt = ledger::parse_entry_kind(row.value("kind", std::string("fact")));
    if (!kind_opt.has_value()) {
      throw std::invalid_argument("VerifiedLedgerBridge: entry[" + std::to_string(idx) + "] invalid kind");
    }
    e.kind = *kind_opt;
    e.canonical_value = row.value("canonical_value", std::string{});
    if (e.canonical_value.empty()) {
      throw std::invalid_argument("VerifiedLedgerBridge: entry[" + std::to_string(idx) + "] missing canonical_value");
    }
    e.value_type = row.value("value_type", std::string("str"));
    e.status = row.value("status", std::string("verified"));
    e.version = row.value("version", std::uint64_t{1});
    e.source_url = row.value("source_url", std::string{});
    e.fetched_utc = row.value("fetched_utc", std::string{});
    e.fetched_epoch_s = row.value("fetched_epoch_s", std::int64_t{0});
    e.ttl_s = row.value("ttl_s", std::int64_t{86400});
    e.corroboration_count = row.value("corroboration_count", 1);
    e.excerpt_sha256 = row.value("excerpt_sha256", std::string{});

    if (const auto ait = row.find("aliases"); ait != row.end() && !ait->is_null()) {
      if (!ait->is_array()) {
        throw std::invalid_argument("VerifiedLedgerBridge: entry[" + std::to_string(idx) + "] aliases must be array");
      }
      for (const Json& a : *ait) {
        if (!a.is_string()) {
          throw std::invalid_argument("VerifiedLedgerBridge: alias must be string");
        }
        const std::string& as = a.get_ref<const std::string&>();
        if (!as.empty()) e.aliases.push_back(as);
      }
    }

    if (e.kind == ledger::LedgerEntryKind::Var && !e.aliases.empty()) {
      throw std::invalid_argument("VerifiedLedgerBridge: kind='var' entry '" + e.entity_key +
                                  "' must not carry n-gram aliases");
    }

    // ASSUME_DEFAULT_CRAP fail-closed quarantine boundary on key, value, and aliases.
    auto check_text = [&](std::string_view field_val, const char* label) {
      const auto scan = ledger::scan_assume_default_crap(field_val);
      if (!scan.clean) {
        ++quarantined_in_batch;
        std::string rules;
        for (std::size_t r = 0; r < scan.matched_rules.size(); ++r) {
          if (r > 0) rules += ",";
          rules += scan.matched_rules[r];
        }
        throw std::invalid_argument("ASSUME_DEFAULT_CRAP quarantine blocked " + std::string(label) + " for '" +
                                    e.entity_key + "' (rules=" + rules + ")");
      }
    };
    check_text(e.entity_key, "entity_key");
    check_text(e.canonical_value, "canonical_value");
    if (!e.source_url.empty()) {
      check_text(e.source_url, "source_url");
      if (!source_url_is_safe_for_recall(e.source_url)) {
        ++quarantined_in_batch;
        throw std::invalid_argument("ASSUME_DEFAULT_CRAP quarantine blocked unsafe source_url for '" +
                                    e.entity_key + "'");
      }
    }
    for (const std::string& a : e.aliases) check_text(a, "alias");

    parsed.push_back(std::move(e));
  }

  std::lock_guard<std::mutex> lock(mu_);
  quarantined_total_ += quarantined_in_batch;

  // Enforce kind="var" immutability when merging into an existing snapshot.
  if (!replace_all) {
    for (const auto& e : parsed) {
      const std::string ck = make_composite_key(e.ns, e.entity_key);
      if (const auto it = entries_.find(ck); it != entries_.end()) {
        if (it->second.kind == ledger::LedgerEntryKind::Var && e.kind != ledger::LedgerEntryKind::Var) {
          throw std::invalid_argument("VerifiedLedgerBridge: cannot downgrade immutable kind='var' entry '" +
                                      e.entity_key + "'");
        }
      }
    }
  } else {
    entries_.clear();
    journal_.clear();
    journal_head_hash_ = kBridgeGenesisHash;
  }

  for (auto& e : parsed) {
    const std::string ck = make_composite_key(e.ns, e.entity_key);
    entries_[ck] = e;
    JournalRecord jr;
    jr.seq = journal_.size() + 1u;
    jr.prev_hash = journal_head_hash_;
    jr.ns = e.ns;
    jr.entity_key = e.entity_key;
    jr.kind = e.kind;
    jr.version = e.version;
    jr.canonical_value = e.canonical_value;
    jr.status = e.status;
    jr.source_url = e.source_url;
    jr.fetched_utc = e.fetched_utc;
    jr.entry_hash = compute_journal_hash(jr);
    journal_head_hash_ = jr.entry_hash;
    journal_.push_back(std::move(jr));
  }

  if (root.contains("default_namespace") && root["default_namespace"].is_string() &&
      !root["default_namespace"].get_ref<const std::string&>().empty()) {
    options_.default_namespace = root["default_namespace"].get<std::string>();
  }
  if (!incoming_source_journal_head.empty()) {
    source_journal_head_hash_ = incoming_source_journal_head;
  } else if (replace_all) {
    source_journal_head_hash_.clear();
  }
  loaded_ = true;
  chain_verified_ = true;
  rebuild_indexes_locked();
  return status_locked();
}

ledger::VerifiedLedgerStatus VerifiedLedgerBridge::load_file(const std::filesystem::path& path) {
  if (!std::filesystem::exists(path)) {
    throw std::invalid_argument("VerifiedLedgerBridge: file not found: " + path.string());
  }
  std::string json_text;
  if (is_sqlite_path(path)) {
#ifdef _WIN32
    throw std::invalid_argument("VerifiedLedgerBridge: SQLite auto-export requires JSON snapshot on Windows");
#else
    json_text = export_sqlite_via_python_readonly(path);
#endif
  } else {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::invalid_argument("VerifiedLedgerBridge: cannot open file: " + path.string());
    std::ostringstream oss;
    oss << in.rdbuf();
    json_text = oss.str();
  }
  ledger::VerifiedLedgerStatus st = load_snapshot_json(json_text, /*replace_all=*/true);
  {
    std::lock_guard<std::mutex> lock(mu_);
    source_path_ = path.string();
    st = status_locked();
  }
  return st;
}

bool VerifiedLedgerBridge::upsert_cas(const ledger::VerifiedLedgerEntry& entry, std::uint64_t expected_version,
                                      std::string* error_out) {
  auto fail = [&](const std::string& msg) {
    if (error_out) *error_out = msg;
    return false;
  };
  if (entry.entity_key.empty() || entry.canonical_value.empty()) {
    return fail("entity_key and canonical_value must be non-empty");
  }
  if (entry.kind == ledger::LedgerEntryKind::Var && !entry.aliases.empty()) {
    return fail("kind='var' entry must have zero n-gram aliases");
  }

  std::lock_guard<std::mutex> lock(mu_);
  if (loaded_ && !verify_integrity_locked()) {
    return fail("tamper detected in Verified Ledger journal/live entries");
  }

  // ASSUME_DEFAULT_CRAP quarantine check before admitting any mutation.
  auto check_clean = [&](std::string_view text, const char* what) -> bool {
    const auto scan = ledger::scan_assume_default_crap(text);
    if (!scan.clean) {
      ++quarantined_total_;
      std::string rules;
      for (std::size_t i = 0; i < scan.matched_rules.size(); ++i) {
        if (i > 0) rules += ",";
        rules += scan.matched_rules[i];
      }
      if (error_out) {
        *error_out = "ASSUME_DEFAULT_CRAP quarantine rejected " + std::string(what) + " (rules=" + rules + ")";
      }
      return false;
    }
    return true;
  };
  if (!check_clean(entry.entity_key, "entity_key") || !check_clean(entry.canonical_value, "canonical_value")) {
    return false;
  }
  for (const std::string& a : entry.aliases) {
    if (!check_clean(a, "alias")) return false;
  }

  const std::string ns = entry.ns.empty() ? options_.default_namespace : entry.ns;
  const std::string ck = make_composite_key(ns, entry.entity_key);
  const auto it = entries_.find(ck);
  const std::uint64_t cur_ver = (it == entries_.end()) ? 0u : it->second.version;
  if (cur_ver != expected_version) {
    ++cas_conflicts_total_;
    return fail("CAS conflict for '" + ns + ":" + entry.entity_key + "': expected version " +
                std::to_string(expected_version) + ", actual " + std::to_string(cur_ver));
  }
  if (it != entries_.end() && it->second.kind == ledger::LedgerEntryKind::Var &&
      entry.kind != ledger::LedgerEntryKind::Var) {
    return fail("cannot downgrade immutable kind='var' entry '" + entry.entity_key + "'");
  }

  ledger::VerifiedLedgerEntry stored = entry;
  stored.ns = ns;
  stored.version = cur_ver + 1u;
  entries_[ck] = stored;

  JournalRecord jr;
  jr.seq = journal_.size() + 1u;
  jr.prev_hash = journal_head_hash_;
  jr.ns = stored.ns;
  jr.entity_key = stored.entity_key;
  jr.kind = stored.kind;
  jr.version = stored.version;
  jr.canonical_value = stored.canonical_value;
  jr.status = stored.status;
  jr.source_url = stored.source_url;
  jr.fetched_utc = stored.fetched_utc;
  jr.entry_hash = compute_journal_hash(jr);
  journal_head_hash_ = jr.entry_hash;
  journal_.push_back(std::move(jr));

  loaded_ = true;
  chain_verified_ = true;
  rebuild_indexes_locked();
  return true;
}

ledger::VerifiedLedgerStatus VerifiedLedgerBridge::clear() {
  std::lock_guard<std::mutex> lock(mu_);
  loaded_ = false;
  chain_verified_ = false;
  if (options_.default_mode == ledger::RecallMode::On) {
    options_.default_mode = ledger::RecallMode::Auto;
  }
  source_path_.clear();
  journal_head_hash_ = kBridgeGenesisHash;
  source_journal_head_hash_.clear();
  ledger_sha256_.clear();
  entries_.clear();
  var_exact_index_.clear();
  fact_exact_index_.clear();
  ngram_alias_index_.clear();
  journal_.clear();
  return status_locked();
}

bool VerifiedLedgerBridge::verify_integrity() const {
  std::lock_guard<std::mutex> lock(mu_);
  return verify_integrity_locked();
}

ledger::RecallQueryResult VerifiedLedgerBridge::query(std::string_view text, std::string_view ns,
                                                      std::int64_t now_epoch_s, int max_hits) {
  std::lock_guard<std::mutex> lock(mu_);
  ledger::RecallQueryResult out;
  ++queries_total_;
  if (!loaded_ || entries_.empty()) return out;
  if (!verify_integrity_locked()) {
    throw std::runtime_error("VerifiedLedgerBridge: tamper detected — refusing recall query (fail-closed)");
  }

  const std::string eff_ns = ns.empty() ? options_.default_namespace : std::string(ns);
  const int limit = max_hits > 0 ? max_hits : options_.max_hits_per_turn;
  const std::int64_t now_s = now_epoch_s > 0 ? now_epoch_s : static_cast<std::int64_t>(std::time(nullptr));

  std::unordered_set<std::string> emitted;
  auto try_add = [&](const std::string& ck, const std::string& match_kind, const std::string& matched_key) {
    if (static_cast<int>(out.hits.size()) >= limit) return;
    if (emitted.count(ck)) return;
    const auto it = entries_.find(ck);
    if (it == entries_.end()) return;
    const ledger::VerifiedLedgerEntry& e = it->second;
    if (!options_.include_provisional && e.status != "verified") return;
    if (e.ttl_s > 0 && e.fetched_epoch_s > 0 && (e.fetched_epoch_s + e.ttl_s) <= now_s) {
      ++out.expired_skipped;
      return;
    }
    if (!ledger::scan_assume_default_crap(e.canonical_value).clean) {
      ++out.quarantined_candidates;
      ++quarantined_total_;
      return;
    }
    emitted.insert(ck);
    out.hits.push_back(ledger::RecallHit{e, match_kind, matched_key});
  };

  // Pass 1: Explicit {{vl:key}} or {{vl:ns:key}} exact templates.
  for (const auto& [tns, tkey] : extract_vl_templates(text, eff_ns)) {
    const std::string ck = make_composite_key(tns, tkey);
    if (var_exact_index_.count(ck)) {
      try_add(ck, "exact_var_template", tkey);
    } else if (fact_exact_index_.count(ck)) {
      try_add(ck, "exact_fact_key", tkey);
    }
  }

  // Pass 2: Strict kind="var" exact token lookup (ZERO n-gram or substring collisions: "443" != "8443").
  const std::vector<std::string> exact_tokens = extract_exact_var_tokens(text);
  for (const std::string& tok : exact_tokens) {
    const std::string ck = make_composite_key(eff_ns, tok);
    if (var_exact_index_.count(ck)) {
      try_add(ck, "exact_var_key", tok);
    }
  }

  // Pass 3: Exact fact key + longest-first normalized 2..8-gram alias recall over kind="fact"|"prose" ONLY.
  for (const std::string& tok : exact_tokens) {
    const std::string ck = make_composite_key(eff_ns, tok);
    if (fact_exact_index_.count(ck)) {
      try_add(ck, "exact_fact_key", tok);
    }
  }
  const std::vector<std::string> ngrams = ledger::extract_ngrams(text, 2, 8);
  for (const std::string& gram : ngrams) {
    const std::string ak = make_composite_key(eff_ns, gram);
    const auto it = ngram_alias_index_.find(ak);
    if (it == ngram_alias_index_.end()) continue;
    for (const std::string& ck : it->second) {
      try_add(ck, "ngram_alias", gram);
    }
  }
  // Also support single-word registered aliases for kind="fact"|"prose" ONLY (never kind="var").
  for (const std::string& tok : exact_tokens) {
    const std::string norm_tok = ledger::normalize_ngram_key(tok);
    if (norm_tok.empty()) continue;
    const std::string ak = make_composite_key(eff_ns, norm_tok);
    const auto it = ngram_alias_index_.find(ak);
    if (it == ngram_alias_index_.end()) continue;
    for (const std::string& ck : it->second) {
      try_add(ck, "ngram_alias", norm_tok);
    }
  }

  if (!out.hits.empty()) {
    hits_total_ += out.hits.size();
    out.formatted_block = format_recall_block(out.hits);
  }
  return out;
}

ledger::RecallQueryResult VerifiedLedgerBridge::query_host_frame_var(const ledger::HostFrameStack& stack,
                                                                     std::string_view entity_name,
                                                                     ledger::FrameKeyMode mode, std::string_view ns,
                                                                     std::int64_t now_epoch_s) {
  if (now_epoch_s < 0) {
    throw std::invalid_argument("VerifiedLedgerBridge: now_epoch_s must be non-negative");
  }
  for (unsigned char c : ns) {
    if (c <= 0x1Fu || c == 0x7Fu) {
      throw std::invalid_argument("VerifiedLedgerBridge: namespace contains control characters");
    }
  }
  std::string canonical_key;
  bool stack_tampered = false;
  std::string key_err;
  if (!stack.verify_and_resolve_canonical_var_key(entity_name, mode, canonical_key, &stack_tampered, &key_err)) {
    if (stack_tampered) {
      throw std::runtime_error("VerifiedLedgerBridge: HostFrameStack tamper detected — refusing recall query (fail-closed)");
    }
    throw std::invalid_argument("VerifiedLedgerBridge: " + key_err);
  }

  std::lock_guard<std::mutex> lock(mu_);
  ledger::RecallQueryResult out;
  ++queries_total_;
  if (!loaded_) return out;
  if (!verify_integrity_locked()) {
    throw std::runtime_error("VerifiedLedgerBridge: tamper detected — refusing host-frame recall query (fail-closed)");
  }
  if (entries_.empty()) return out;

  const std::string eff_ns = ns.empty() ? options_.default_namespace : std::string(ns);
  std::int64_t now_s = now_epoch_s;
  if (now_s == 0) {
    const std::time_t sys_now = std::time(nullptr);
    if (sys_now <= 0) {
      throw std::runtime_error("VerifiedLedgerBridge: invalid system clock — refusing host-frame TTL evaluation");
    }
    now_s = static_cast<std::int64_t>(sys_now);
  }
  const std::string ck = make_composite_key(eff_ns, canonical_key);
  if (!var_exact_index_.count(ck)) {
    return out;
  }
  const auto it = entries_.find(ck);
  if (it == entries_.end()) return out;
  const ledger::VerifiedLedgerEntry& e = it->second;
  if (e.kind != ledger::LedgerEntryKind::Var) return out;
  if (!options_.include_provisional && e.status != "verified") return out;
  if (e.ttl_s < 0 || (e.ttl_s > 0 && e.fetched_epoch_s < 0)) {
    ++out.expired_skipped;
    return out;
  }
  if (e.ttl_s > 0 && e.fetched_epoch_s > 0) {
    if (now_s < e.fetched_epoch_s ||
        static_cast<std::uint64_t>(now_s - e.fetched_epoch_s) >= static_cast<std::uint64_t>(e.ttl_s)) {
      ++out.expired_skipped;
      return out;
    }
  }
  if (!ledger::scan_assume_default_crap(e.canonical_value).clean) {
    ++out.quarantined_candidates;
    ++quarantined_total_;
    return out;
  }
  out.hits.push_back(ledger::RecallHit{e, "host_frame_exact_var", canonical_key});
  hits_total_ += out.hits.size();
  out.formatted_block = format_recall_block(out.hits);
  return out;
}

void VerifiedLedgerBridge::record_bypass_off() {
  std::lock_guard<std::mutex> lock(mu_);
  ++bypass_off_total_;
}

void VerifiedLedgerBridge::record_root_prefix_preserved() {
  std::lock_guard<std::mutex> lock(mu_);
  ++root_prefix_preserved_total_;
}

bool VerifiedLedgerBridge::is_loaded() const {
  std::lock_guard<std::mutex> lock(mu_);
  return loaded_;
}

ledger::RecallMode VerifiedLedgerBridge::default_mode() const {
  std::lock_guard<std::mutex> lock(mu_);
  return options_.default_mode;
}

ledger::VerifiedLedgerStatus VerifiedLedgerBridge::status() const {
  std::lock_guard<std::mutex> lock(mu_);
  return status_locked();
}

std::vector<ledger::VerifiedLedgerEntry> VerifiedLedgerBridge::snapshot_entries() const {
  std::lock_guard<std::mutex> lock(mu_);
  std::vector<std::string> keys;
  keys.reserve(entries_.size());
  for (const auto& [k, _] : entries_) keys.push_back(k);
  std::sort(keys.begin(), keys.end());
  std::vector<ledger::VerifiedLedgerEntry> out;
  out.reserve(keys.size());
  for (const std::string& k : keys) out.push_back(entries_.at(k));
  return out;
}

void VerifiedLedgerBridge::tamper_entry_value_for_test(const std::string& ns, const std::string& entity_key,
                                                       const std::string& corrupted_value) {
  std::lock_guard<std::mutex> lock(mu_);
  const std::string ck = make_composite_key(ns, entity_key);
  auto it = entries_.find(ck);
  if (it != entries_.end()) {
    it->second.canonical_value = corrupted_value;
  }
}

std::string VerifiedLedgerBridge::compute_dp_journal_hash(const DualPolarityAuditRecord& rec) {
  std::ostringstream oss;
  oss << rec.prev_hash << "|" << rec.seq << "|" << rec.op << "|" << rec.scope_id << "|" << rec.state_id << "|"
      << rec.cas_epoch << "|" << rec.ban_token << "|" << (rec.eternal ? "1" : "0") << "|" << rec.detail;
  const std::string payload = oss.str();
  return ingine::sha256_hex(ingine::sha256_bytes(payload.data(), payload.size()));
}

bool VerifiedLedgerBridge::verify_dp_journal_locked() const {
  std::string prev = kBridgeGenesisHash;
  for (std::size_t i = 0; i < dp_journal_.size(); ++i) {
    const DualPolarityAuditRecord& rec = dp_journal_[i];
    if (rec.seq != i + 1u) return false;
    if (rec.prev_hash != prev) return false;
    if (compute_dp_journal_hash(rec) != rec.entry_hash) return false;
    prev = rec.entry_hash;
  }
  return dp_journal_head_hash_ == prev;
}

void VerifiedLedgerBridge::attach_dual_polarity_ring(std::shared_ptr<model::NgramCorpusRing> ring) {
  std::lock_guard<std::mutex> lock(mu_);
  dual_polarity_ring_ = std::move(ring);
}

std::shared_ptr<model::NgramCorpusRing> VerifiedLedgerBridge::dual_polarity_ring() const {
  std::lock_guard<std::mutex> lock(mu_);
  return dual_polarity_ring_;
}

bool VerifiedLedgerBridge::record_dual_polarity_positive_span(std::string_view source_key,
                                                              std::span<const std::int32_t> tokens,
                                                              std::size_t* indexed_out, std::string* error_out) {
  auto fail = [&](const std::string& msg) {
    if (error_out) *error_out = msg;
    return false;
  };
  if (!source_key.empty()) {
    const auto scan = ledger::scan_assume_default_crap(source_key);
    if (!scan.clean) {
      std::lock_guard<std::mutex> lock(mu_);
      ++quarantined_total_;
      return fail("ASSUME_DEFAULT_CRAP quarantine blocked dual-polarity source_key");
    }
  }
  std::lock_guard<std::mutex> lock(mu_);
  if (!dual_polarity_ring_) return fail("dual_polarity_ring is not attached");
  if (!verify_dp_journal_locked()) return fail("dual-polarity journal integrity verification failed");
  try {
    const std::size_t indexed = dual_polarity_ring_->add_positive_span(tokens);
    if (indexed_out) *indexed_out = indexed;
    DualPolarityAuditRecord rec;
    rec.seq = dp_journal_.size() + 1u;
    rec.prev_hash = dp_journal_head_hash_;
    rec.op = "positive_span";
    rec.scope_id = "corpus";
    rec.state_id = std::string(source_key);
    rec.detail = "tokens=" + std::to_string(tokens.size()) + ",indexed=" + std::to_string(indexed);
    rec.entry_hash = compute_dp_journal_hash(rec);
    dp_journal_head_hash_ = rec.entry_hash;
    dp_journal_.push_back(std::move(rec));
    return true;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

bool VerifiedLedgerBridge::record_dual_polarity_tombstone(std::string_view scope_id, std::string_view state_id,
                                                          std::span<const std::int32_t> suffix_tokens,
                                                          std::int32_t ban_token, std::uint64_t cas_epoch,
                                                          bool eternal, std::string_view reason, bool* inserted_out,
                                                          std::string* error_out) {
  auto fail = [&](const std::string& msg) {
    if (error_out) *error_out = msg;
    return false;
  };
  for (std::pair<std::string_view, const char*> field :
       {std::pair{scope_id, "scope_id"}, std::pair{state_id, "state_id"}, std::pair{reason, "reason"}}) {
    if (!field.first.empty() && !ledger::scan_assume_default_crap(field.first).clean) {
      std::lock_guard<std::mutex> lock(mu_);
      ++quarantined_total_;
      return fail(std::string("ASSUME_DEFAULT_CRAP quarantine blocked tombstone ") + field.second);
    }
  }
  std::lock_guard<std::mutex> lock(mu_);
  if (!dual_polarity_ring_) return fail("dual_polarity_ring is not attached");
  if (!verify_dp_journal_locked()) return fail("dual-polarity journal integrity verification failed");
  try {
    const bool inserted =
        dual_polarity_ring_->add_tombstone(state_id, suffix_tokens, ban_token, cas_epoch, eternal, reason, scope_id);
    if (inserted_out) *inserted_out = inserted;
    DualPolarityAuditRecord rec;
    rec.seq = dp_journal_.size() + 1u;
    rec.prev_hash = dp_journal_head_hash_;
    rec.op = "tombstone";
    rec.scope_id = scope_id.empty() ? std::string("default") : std::string(scope_id);
    rec.state_id = eternal ? std::string() : std::string(state_id);
    rec.cas_epoch = cas_epoch;
    rec.ban_token = ban_token;
    rec.eternal = eternal;
    rec.detail = std::string(reason) + (inserted ? ":inserted" : ":idempotent");
    rec.entry_hash = compute_dp_journal_hash(rec);
    dp_journal_head_hash_ = rec.entry_hash;
    dp_journal_.push_back(std::move(rec));
    return true;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

bool VerifiedLedgerBridge::record_dual_polarity_retry(std::string_view scope_id, std::uint64_t new_cas_epoch,
                                                      std::string_view state_id,
                                                      model::DualPolarityScopeState* state_out,
                                                      std::string* error_out) {
  auto fail = [&](const std::string& msg) {
    if (error_out) *error_out = msg;
    return false;
  };
  if (!state_id.empty() && !ledger::scan_assume_default_crap(state_id).clean) {
    std::lock_guard<std::mutex> lock(mu_);
    ++quarantined_total_;
    return fail("ASSUME_DEFAULT_CRAP quarantine blocked retry state_id");
  }
  std::lock_guard<std::mutex> lock(mu_);
  if (!dual_polarity_ring_) return fail("dual_polarity_ring is not attached");
  if (!verify_dp_journal_locked()) return fail("dual-polarity journal integrity verification failed");
  try {
    const model::DualPolarityScopeState st = dual_polarity_ring_->record_retry(scope_id, new_cas_epoch, state_id);
    if (state_out) *state_out = st;
    DualPolarityAuditRecord rec;
    rec.seq = dp_journal_.size() + 1u;
    rec.prev_hash = dp_journal_head_hash_;
    rec.op = "retry";
    rec.scope_id = st.scope_id;
    rec.state_id = st.state_id;
    rec.cas_epoch = st.cas_epoch;
    rec.detail = "preserved_tombstones=" + std::to_string(st.retries_preserved_tombstones);
    rec.entry_hash = compute_dp_journal_hash(rec);
    dp_journal_head_hash_ = rec.entry_hash;
    dp_journal_.push_back(std::move(rec));
    return true;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

bool VerifiedLedgerBridge::reset_dual_polarity_scope(std::string_view scope_id, std::string_view state_id,
                                                     std::uint64_t expected_cas_epoch, std::string_view reason,
                                                     std::size_t* cleared_out, std::string* error_out) {
  auto fail = [&](const std::string& msg) {
    if (error_out) *error_out = msg;
    return false;
  };
  if (!state_id.empty() && !ledger::scan_assume_default_crap(state_id).clean) {
    std::lock_guard<std::mutex> lock(mu_);
    ++quarantined_total_;
    return fail("ASSUME_DEFAULT_CRAP quarantine blocked scope-reset state_id");
  }
  if (!reason.empty() && !ledger::scan_assume_default_crap(reason).clean) {
    std::lock_guard<std::mutex> lock(mu_);
    ++quarantined_total_;
    return fail("ASSUME_DEFAULT_CRAP quarantine blocked scope-reset reason");
  }
  std::lock_guard<std::mutex> lock(mu_);
  if (!dual_polarity_ring_) return fail("dual_polarity_ring is not attached");
  if (!verify_dp_journal_locked()) return fail("dual-polarity journal integrity verification failed");
  try {
    const std::size_t cleared = dual_polarity_ring_->reset_scope(state_id, expected_cas_epoch, reason, scope_id);
    if (cleared_out) *cleared_out = cleared;
    DualPolarityAuditRecord rec;
    rec.seq = dp_journal_.size() + 1u;
    rec.prev_hash = dp_journal_head_hash_;
    rec.op = "scope_reset";
    rec.scope_id = scope_id.empty() ? std::string("default") : std::string(scope_id);
    rec.state_id = std::string(state_id);
    rec.cas_epoch = expected_cas_epoch + 1u;
    rec.detail = std::string(reason) + ":cleared=" + std::to_string(cleared);
    rec.entry_hash = compute_dp_journal_hash(rec);
    dp_journal_head_hash_ = rec.entry_hash;
    dp_journal_.push_back(std::move(rec));
    return true;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

bool VerifiedLedgerBridge::verify_dual_polarity_journal() const {
  std::lock_guard<std::mutex> lock(mu_);
  return verify_dp_journal_locked();
}

std::string VerifiedLedgerBridge::dual_polarity_journal_head_hash() const {
  std::lock_guard<std::mutex> lock(mu_);
  return dp_journal_head_hash_;
}

std::uint64_t VerifiedLedgerBridge::dual_polarity_journal_seq() const {
  std::lock_guard<std::mutex> lock(mu_);
  return dp_journal_.size();
}

bool has_duplicate_json_key(std::string_view text, std::string* dup_key_out) {
  struct DupKeySax : nlohmann::json::json_sax_t {
    std::vector<std::unordered_set<std::string>> frames;
    std::size_t depth = 0;
    std::string dup_key;
    bool has_dup = false;

    bool null() override { return true; }
    bool boolean(bool) override { return true; }
    bool number_integer(number_integer_t) override { return true; }
    bool number_unsigned(number_unsigned_t) override { return true; }
    bool number_float(number_float_t, const string_t&) override { return true; }
    bool string(string_t&) override { return true; }
    bool binary(binary_t&) override { return true; }
    bool start_object(std::size_t) override {
      if (++depth > kMaxSnapshotJsonDepth) return false;
      frames.emplace_back();
      return true;
    }
    bool key(string_t& val) override {
      if (!frames.empty() && !frames.back().insert(val).second) {
        dup_key = val;
        has_dup = true;
        return false;
      }
      return true;
    }
    bool end_object() override {
      if (depth > 0u) --depth;
      if (!frames.empty()) frames.pop_back();
      return true;
    }
    bool start_array(std::size_t) override { return (++depth <= kMaxSnapshotJsonDepth); }
    bool end_array() override {
      if (depth > 0u) --depth;
      return true;
    }
    bool parse_error(std::size_t, const std::string&, const nlohmann::detail::exception&) override { return false; }
  };

  DupKeySax sax;
  (void)nlohmann::json::sax_parse(text.begin(), text.end(), &sax);
  if (sax.has_dup && dup_key_out) *dup_key_out = sax.dup_key;
  return sax.has_dup;
}

std::string extract_latest_user_message_text(const Json& messages) {
  if (!messages.is_array() || messages.empty()) return {};
  for (std::size_t i = messages.size(); i-- > 0;) {
    const Json& msg = messages[i];
    if (!msg.is_object()) continue;
    const auto role_it = msg.find("role");
    if (role_it == msg.end() || !role_it->is_string() || role_it->get_ref<const std::string&>() != "user") {
      continue;
    }
    const auto cit = msg.find("content");
    if (cit == msg.end() || cit->is_null()) return {};
    if (cit->is_string()) return cit->get<std::string>();
    if (cit->is_array()) {
      std::string joined;
      for (const Json& part : *cit) {
        if (!part.is_object()) continue;
        const auto tit = part.find("text");
        if (tit != part.end() && tit->is_string()) {
          if (!joined.empty()) joined.push_back('\n');
          joined += tit->get_ref<const std::string&>();
        }
      }
      return joined;
    }
    return {};
  }
  return {};
}

Json inject_recall_block_after_root_prefix(const Json& messages, const std::string& recall_block) {
  if (recall_block.empty() || !messages.is_array()) return messages;
  Json out = messages;
  // Find the last `user` message so leading `system` / `developer` messages and tools (the cached
  // root_prefix_tokens boundary) remain 100% untouched token-for-token.
  std::optional<std::size_t> last_user_idx;
  for (std::size_t i = out.size(); i-- > 0;) {
    if (!out[i].is_object()) continue;
    const auto rit = out[i].find("role");
    if (rit != out[i].end() && rit->is_string() && rit->get_ref<const std::string&>() == "user") {
      last_user_idx = i;
      break;
    }
  }
  if (!last_user_idx.has_value()) {
    out.push_back(Json{{"role", "user"}, {"content", recall_block}});
    return out;
  }
  Json& msg = out[*last_user_idx];
  const std::string suffix = "\n\n" + recall_block;
  auto cit = msg.find("content");
  if (cit == msg.end() || cit->is_null()) {
    msg["content"] = recall_block;
  } else if (cit->is_string()) {
    cit->get_ref<std::string&>() += suffix;
  } else if (cit->is_array()) {
    cit->push_back(Json{{"type", "text"}, {"text", suffix}});
  }
  return out;
}

Json verified_ledger_status_json(const ledger::VerifiedLedgerStatus& st) {
  return Json{{"loaded", st.loaded},
              {"chain_verified", st.chain_verified},
              {"default_mode", ledger::to_string(st.default_mode)},
              {"source_path", st.source_path},
              {"journal_head_hash", st.journal_head_hash},
              {"source_journal_head_hash", st.source_journal_head_hash},
              {"ledger_sha256", st.ledger_sha256},
              {"total_entries", st.total_entries},
              {"var_entries", st.var_entries},
              {"fact_prose_entries", st.fact_prose_entries},
              {"ngram_aliases", st.ngram_aliases},
              {"journal_seq", st.journal_seq},
              {"queries_total", st.queries_total},
              {"hits_total", st.hits_total},
              {"bypass_off_total", st.bypass_off_total},
              {"quarantined_total", st.quarantined_total},
              {"cas_conflicts_total", st.cas_conflicts_total},
              {"root_prefix_preserved_total", st.root_prefix_preserved_total}};
}

Json recall_query_result_json(const ledger::RecallQueryResult& res) {
  Json hits = Json::array();
  for (const ledger::RecallHit& h : res.hits) {
    hits.push_back(Json{{"namespace", h.entry.ns},
                        {"entity_key", h.entry.entity_key},
                        {"kind", ledger::to_string(h.entry.kind)},
                        {"canonical_value", h.entry.canonical_value},
                        {"value_type", h.entry.value_type},
                        {"status", h.entry.status},
                        {"version", h.entry.version},
                        {"source_url", h.entry.source_url},
                        {"fetched_utc", h.entry.fetched_utc},
                        {"match_kind", h.match_kind},
                        {"matched_key", h.matched_key}});
  }
  return Json{{"hits", std::move(hits)},
              {"hit_count", res.hits.size()},
              {"quarantined_candidates", res.quarantined_candidates},
              {"expired_skipped", res.expired_skipped},
              {"formatted_block", res.formatted_block}};
}

Json logprob_uncertainty_1x_json(const ledger::LogprobUncertainty1x& f) {
  return Json{{"mean_neg_logprob", f.mean_neg_logprob},
              {"max_neg_logprob", f.max_neg_logprob},
              {"p90_neg_logprob", f.p90_neg_logprob},
              {"min_top1_top2_margin", f.min_top1_top2_margin},
              {"mean_top1_top2_margin", f.mean_top1_top2_margin},
              {"mean_top5_entropy", f.mean_top5_entropy},
              {"max_top5_entropy", f.max_top5_entropy},
              {"low_conf_token_frac", f.low_conf_token_frac},
              {"uncertainty_score", f.uncertainty_score},
              {"token_count", f.token_count}};
}

Json miss_gate_decision_json(const ledger::MissGateDecision& d) {
  return Json{{"fire_recall", d.fire_recall},
              {"uncertainty_score", d.uncertainty_score},
              {"threshold", d.threshold},
              {"reason", d.reason},
              {"features", logprob_uncertainty_1x_json(d.features)}};
}

Json dual_polarity_ring_stats_json(const model::DualPolarityRingStats& st) {
  return Json{{"tokenizer_sha256", st.tokenizer_sha256},
              {"min_n", st.min_n},
              {"max_n", st.max_n},
              {"positive_tokens", st.positive_tokens},
              {"positive_spans_added", st.positive_spans_added},
              {"active_scoped_tombstones", st.active_scoped_tombstones},
              {"active_eternal_tombstones", st.active_eternal_tombstones},
              {"total_tombstones_inserted", st.total_tombstones_inserted},
              {"lookups_total", st.lookups_total},
              {"positive_hits_total", st.positive_hits_total},
              {"tombstone_hits_total", st.tombstone_hits_total},
              {"positive_suppressed_total", st.positive_suppressed_total},
              {"retries_attempted_total", st.retries_attempted_total},
              {"retries_preserving_tombstones_total", st.retries_preserving_tombstones_total},
              {"scope_resets_total", st.scope_resets_total},
              {"cas_rewinds_rejected_total", st.cas_rewinds_rejected_total},
              {"cas_conflicts_rejected_total", st.cas_conflicts_rejected_total},
              {"sentinel_rejections_total", st.sentinel_rejections_total},
              {"prefix_cache_invalidations", st.prefix_cache_invalidations}};
}

}  // namespace ingine::serve
