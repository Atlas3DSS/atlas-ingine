#include "model/deepseek/tokenizer.h"

#include <nlohmann/json.hpp>
#include <utf8proc/utf8proc.h>

#include <algorithm>
#include <fstream>
#include <limits>
#include <sstream>

namespace ingine::model::deepseek {
namespace {

bool fail(std::string* err, const std::string& msg) {
  if (err) *err = msg;
  return false;
}

struct Cp {
  uint32_t cp = 0;
  size_t off = 0;
  size_t len = 0;
};

std::vector<Cp> decode_utf8(std::string_view s) {
  std::vector<Cp> out;
  out.reserve(s.size());
  size_t pos = 0;
  while (pos < s.size()) {
    utf8proc_int32_t cp = -1;
    utf8proc_ssize_t n = utf8proc_iterate(
        reinterpret_cast<const utf8proc_uint8_t*>(s.data() + pos),
        static_cast<utf8proc_ssize_t>(s.size() - pos), &cp);
    if (n <= 0 || cp < 0) {
      out.push_back({static_cast<uint8_t>(s[pos]), pos, 1});
      pos += 1;
    } else {
      out.push_back({static_cast<uint32_t>(cp), pos, static_cast<size_t>(n)});
      pos += static_cast<size_t>(n);
    }
  }
  return out;
}

std::string encode_utf8_cp(uint32_t cp) {
  uint8_t buf[4]{};
  utf8proc_ssize_t n = utf8proc_encode_char(static_cast<utf8proc_int32_t>(cp), buf);
  if (n <= 0) return {};
  return std::string(reinterpret_cast<const char*>(buf), static_cast<size_t>(n));
}

inline bool is_number(uint32_t cp) {
  int cat = utf8proc_category(static_cast<utf8proc_int32_t>(cp));
  return cat == UTF8PROC_CATEGORY_ND || cat == UTF8PROC_CATEGORY_NL || cat == UTF8PROC_CATEGORY_NO;
}

inline bool is_letter(uint32_t cp) {
  int cat = utf8proc_category(static_cast<utf8proc_int32_t>(cp));
  return cat == UTF8PROC_CATEGORY_LU || cat == UTF8PROC_CATEGORY_LL || cat == UTF8PROC_CATEGORY_LT ||
         cat == UTF8PROC_CATEGORY_LM || cat == UTF8PROC_CATEGORY_LO;
}

inline bool is_mark(uint32_t cp) {
  int cat = utf8proc_category(static_cast<utf8proc_int32_t>(cp));
  return cat == UTF8PROC_CATEGORY_MN || cat == UTF8PROC_CATEGORY_MC || cat == UTF8PROC_CATEGORY_ME;
}

inline bool is_punct_or_sym(uint32_t cp) {
  int cat = utf8proc_category(static_cast<utf8proc_int32_t>(cp));
  return (cat >= UTF8PROC_CATEGORY_PC && cat <= UTF8PROC_CATEGORY_PO) ||
         (cat >= UTF8PROC_CATEGORY_SM && cat <= UTF8PROC_CATEGORY_SO);
}

inline bool is_cjk_kana(uint32_t cp) {
  return (cp >= 0x4E00U && cp <= 0x9FA5U) || (cp >= 0x3040U && cp <= 0x309FU) ||
         (cp >= 0x30A0U && cp <= 0x30FFU);
}

inline bool is_ascii_alpha(uint32_t cp) {
  return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
}

inline bool is_ascii_punct_alt1(uint32_t cp) {
  if (cp < 0x21U || cp > 0x7EU) return false;
  return (cp >= 0x21U && cp <= 0x2FU) || (cp >= 0x3AU && cp <= 0x40U) ||
         (cp >= 0x5BU && cp <= 0x60U) || (cp >= 0x7BU && cp <= 0x7EU);
}

inline bool is_ws(uint32_t cp) {
  if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\v' || cp == '\f' || cp == '\r' ||
      cp == 0x85U || cp == 0xA0U) {
    return true;
  }
  int cat = utf8proc_category(static_cast<utf8proc_int32_t>(cp));
  return cat == UTF8PROC_CATEGORY_ZS || cat == UTF8PROC_CATEGORY_ZL || cat == UTF8PROC_CATEGORY_ZP;
}

// Returns match end index > i if Stage-3 regex matches starting at i, else i.
size_t match_stage3_at(const std::vector<Cp>& cps, size_t begin, size_t end, size_t i) {
  (void)begin;
  const uint32_t c0 = cps[i].cp;

  // Alt 1: [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+
  if (is_ascii_punct_alt1(c0) && i + 1 < end && is_ascii_alpha(cps[i + 1].cp)) {
    size_t j = i + 2;
    while (j < end && is_ascii_alpha(cps[j].cp)) ++j;
    return j;
  }

  // Alt 2: [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
  if (c0 != '\r' && c0 != '\n' && !is_letter(c0) && !is_punct_or_sym(c0) &&
      i + 1 < end && (is_letter(cps[i + 1].cp) || is_mark(cps[i + 1].cp))) {
    size_t j = i + 2;
    while (j < end && (is_letter(cps[j].cp) || is_mark(cps[j].cp))) ++j;
    return j;
  }
  if (is_letter(c0) || is_mark(c0)) {
    size_t j = i + 1;
    while (j < end && (is_letter(cps[j].cp) || is_mark(cps[j].cp))) ++j;
    return j;
  }

  // Alt 3:  ?[\p{P}\p{S}]+[\r\n]*
  if (c0 == ' ' && i + 1 < end && is_punct_or_sym(cps[i + 1].cp)) {
    size_t j = i + 2;
    while (j < end && is_punct_or_sym(cps[j].cp)) ++j;
    while (j < end && (cps[j].cp == '\r' || cps[j].cp == '\n')) ++j;
    return j;
  }
  if (is_punct_or_sym(c0)) {
    size_t j = i + 1;
    while (j < end && is_punct_or_sym(cps[j].cp)) ++j;
    while (j < end && (cps[j].cp == '\r' || cps[j].cp == '\n')) ++j;
    return j;
  }

  // Alt 4: \s*[\r\n]+
  if (is_ws(c0)) {
    int64_t last_nl = -1;
    size_t k = i;
    while (k < end && is_ws(cps[k].cp)) {
      if (cps[k].cp == '\r' || cps[k].cp == '\n') last_nl = static_cast<int64_t>(k);
      ++k;
    }
    if (last_nl >= 0) return static_cast<size_t>(last_nl) + 1;

    // Alt 5: \s+(?!\S)
    if (k == end) return k;
    if (k - i >= 2) return k - 1;

    // Alt 6: \s+
    return k;
  }

  return i;
}

}  // namespace

void DeepSeekTokenizer::init_byte_level_tables() {
  std::fill(std::begin(byte_token_id_), std::end(byte_token_id_), -1);
  unicode_to_byte_.clear();
  uint32_t next_extra = 256;
  for (int b = 0; b < 256; ++b) {
    bool keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    uint32_t cp = keep ? static_cast<uint32_t>(b) : next_extra++;
    byte_to_utf8_[b] = encode_utf8_cp(cp);
    unicode_to_byte_[cp] = static_cast<uint8_t>(b);
    auto it = vocab_.find(byte_to_utf8_[b]);
    if (it != vocab_.end()) byte_token_id_[b] = it->second;
  }
}

bool DeepSeekTokenizer::load_file(const std::string& path, std::string* err) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return fail(err, "Cannot open DeepSeek tokenizer file: " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return load_json(ss.str(), err);
}

bool DeepSeekTokenizer::load_json(const std::string& json_text, std::string* err) {
  nlohmann::json root;
  try {
    root = nlohmann::json::parse(json_text);
  } catch (const std::exception& e) {
    return fail(err, std::string("Invalid tokenizer JSON: ") + e.what());
  }
  if (!root.is_object() || !root.contains("model") || !root["model"].is_object()) {
    return fail(err, "tokenizer.json missing model object");
  }
  const auto& model = root["model"];
  if (!model.contains("vocab") || !model["vocab"].is_object() ||
      !model.contains("merges") || !model["merges"].is_array()) {
    return fail(err, "tokenizer.json missing vocab/merges");
  }

  loaded_ = false;
  vocab_.clear();
  merges_.clear();
  added_by_id_.clear();
  added_by_first_byte_.clear();
  id_to_piece_.clear();

  int32_t max_id = -1;
  vocab_.reserve(model["vocab"].size());
  for (const auto& [piece, val] : model["vocab"].items()) {
    int32_t id = val.get<int32_t>();
    vocab_.emplace(piece, id);
    max_id = std::max(max_id, id);
  }
  if (max_id < 0) return fail(err, "Empty vocab in tokenizer.json");

  if (root.contains("added_tokens") && root["added_tokens"].is_array()) {
    for (const auto& at_j : root["added_tokens"]) {
      AddedToken at;
      at.id = at_j.value("id", -1);
      at.content = at_j.value("content", std::string{});
      at.special = at_j.value("special", false);
      if (at.id < 0 || at.content.empty()) continue;
      max_id = std::max(max_id, at.id);
      added_by_id_[at.id] = at;
      added_by_first_byte_[static_cast<uint8_t>(at.content[0])].push_back(at);
    }
  }
  for (auto& [b, list] : added_by_first_byte_) {
    std::sort(list.begin(), list.end(), [](const AddedToken& a, const AddedToken& b2) {
      if (a.content.size() != b2.content.size()) return a.content.size() > b2.content.size();
      return a.id < b2.id;
    });
  }

  vocab_size_ = static_cast<size_t>(max_id) + 1;
  id_to_piece_.resize(vocab_size_);
  for (const auto& [piece, id] : vocab_) {
    if (id >= 0) id_to_piece_[static_cast<size_t>(id)] = piece;
  }

  merges_.reserve(model["merges"].size());
  int32_t rank = 0;
  for (const auto& m : model["merges"]) {
    std::string a, b;
    if (m.is_string()) {
      const std::string& s = m.get_ref<const std::string&>();
      size_t sp = s.find(' ');
      if (sp == std::string::npos) continue;
      a = s.substr(0, sp);
      b = s.substr(sp + 1);
    } else if (m.is_array() && m.size() == 2) {
      a = m[0].get<std::string>();
      b = m[1].get<std::string>();
    } else {
      continue;
    }
    auto ita = vocab_.find(a);
    auto itb = vocab_.find(b);
    auto itm = vocab_.find(a + b);
    if (ita != vocab_.end() && itb != vocab_.end() && itm != vocab_.end()) {
      uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(ita->second)) << 32U) |
                     static_cast<uint32_t>(itb->second);
      merges_.emplace(key, MergeResult{rank, itm->second});
    }
    ++rank;
  }

  init_byte_level_tables();
  for (int b = 0; b < 256; ++b) {
    if (byte_token_id_[b] < 0) {
      return fail(err, "Tokenizer missing ByteLevel byte token for byte " + std::to_string(b));
    }
  }

  loaded_ = true;
  return true;
}

std::vector<std::string> DeepSeekTokenizer::pretokenize_segment(std::string_view segment) {
  std::vector<std::string> out;
  if (segment.empty()) return out;

  const std::vector<Cp> cps = decode_utf8(segment);
  const size_t N = cps.size();

  struct Span { size_t b; size_t e; };
  std::vector<Span> stage1;
  // Stage 1: \p{N}{1,3} Isolated.
  for (size_t i = 0; i < N;) {
    if (is_number(cps[i].cp)) {
      size_t j = i;
      while (j < N && is_number(cps[j].cp) && (j - i) < 3) ++j;
      stage1.push_back({i, j});
      i = j;
    } else {
      size_t j = i;
      while (j < N && !is_number(cps[j].cp)) ++j;
      stage1.push_back({i, j});
      i = j;
    }
  }

  // Stage 2: [\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+ Isolated.
  std::vector<Span> stage2;
  for (Span sp : stage1) {
    for (size_t i = sp.b; i < sp.e;) {
      bool cjk = is_cjk_kana(cps[i].cp);
      size_t j = i + 1;
      while (j < sp.e && is_cjk_kana(cps[j].cp) == cjk) ++j;
      stage2.push_back({i, j});
      i = j;
    }
  }

  // Stage 3: main DeepSeek regex Isolated.
  for (Span sp : stage2) {
    for (size_t i = sp.b; i < sp.e;) {
      size_t next = match_stage3_at(cps, sp.b, sp.e, i);
      if (next > i) {
        size_t byte_b = cps[i].off;
        size_t byte_e = cps[next - 1].off + cps[next - 1].len;
        out.emplace_back(segment.substr(byte_b, byte_e - byte_b));
        i = next;
      } else {
        // Unmatched contiguous span kept intact by Isolated behavior.
        size_t j = i + 1;
        while (j < sp.e && match_stage3_at(cps, sp.b, sp.e, j) == j) ++j;
        size_t byte_b = cps[i].off;
        size_t byte_e = cps[j - 1].off + cps[j - 1].len;
        out.emplace_back(segment.substr(byte_b, byte_e - byte_b));
        i = j;
      }
    }
  }

  return out;
}

void DeepSeekTokenizer::bpe_encode_piece(std::string_view raw_piece,
                                         std::vector<int32_t>* out_ids) const {
  if (raw_piece.empty()) return;
  if (raw_piece.size() == 1) {
    out_ids->push_back(byte_token_id_[static_cast<uint8_t>(raw_piece[0])]);
    return;
  }

  std::vector<int32_t> sym;
  sym.reserve(raw_piece.size());
  for (unsigned char ch : raw_piece) {
    sym.push_back(byte_token_id_[ch]);
  }

  while (sym.size() >= 2) {
    int32_t best_rank = std::numeric_limits<int32_t>::max();
    int32_t best_merged = -1;
    size_t best_idx = sym.size();

    for (size_t i = 0; i + 1 < sym.size(); ++i) {
      uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(sym[i])) << 32U) |
                     static_cast<uint32_t>(sym[i + 1]);
      auto it = merges_.find(key);
      if (it != merges_.end() && it->second.rank < best_rank) {
        best_rank = it->second.rank;
        best_merged = it->second.merged_id;
        best_idx = i;
      }
    }
    if (best_merged < 0) break;

    // Collapse all non-overlapping occurrences of best pair (left-to-right),
    // matching BPE symbol pair contraction semantics.
    int32_t pair_a = sym[best_idx];
    int32_t pair_b = sym[best_idx + 1];
    size_t w = 0;
    for (size_t r = 0; r < sym.size();) {
      if (r + 1 < sym.size() && sym[r] == pair_a && sym[r + 1] == pair_b) {
        sym[w++] = best_merged;
        r += 2;
      } else {
        sym[w++] = sym[r++];
      }
    }
    sym.resize(w);
  }

  out_ids->insert(out_ids->end(), sym.begin(), sym.end());
}

void DeepSeekTokenizer::encode_segment(std::string_view segment,
                                       std::vector<int32_t>* out_ids) const {
  if (segment.empty()) return;
  std::vector<std::string> pieces = pretokenize_segment(segment);
  for (const auto& p : pieces) {
    bpe_encode_piece(p, out_ids);
  }
}

bool DeepSeekTokenizer::encode(std::string_view text,
                               std::vector<int32_t>* out_ids,
                               std::string* err,
                               bool add_special_tokens) const {
  (void)add_special_tokens;  // V4.1 prompts embed BOS explicitly when requested.
  if (!loaded_) return fail(err, "DeepSeekTokenizer::encode called before load");
  if (!out_ids) return fail(err, "DeepSeekTokenizer::encode: null output");
  out_ids->clear();
  if (text.empty()) return true;

  size_t pos = 0;
  size_t seg_start = 0;
  while (pos < text.size()) {
    auto it = added_by_first_byte_.find(static_cast<uint8_t>(text[pos]));
    int32_t matched_id = -1;
    size_t matched_len = 0;
    if (it != added_by_first_byte_.end()) {
      for (const auto& at : it->second) {
        if (pos + at.content.size() <= text.size() &&
            text.compare(pos, at.content.size(), at.content) == 0) {
          matched_id = at.id;
          matched_len = at.content.size();
          break;
        }
      }
    }
    if (matched_id >= 0) {
      if (pos > seg_start) encode_segment(text.substr(seg_start, pos - seg_start), out_ids);
      out_ids->push_back(matched_id);
      pos += matched_len;
      seg_start = pos;
    } else {
      ++pos;
    }
  }
  if (text.size() > seg_start) {
    encode_segment(text.substr(seg_start, text.size() - seg_start), out_ids);
  }
  return true;
}

bool DeepSeekTokenizer::is_special_id(int32_t id) const {
  auto it = added_by_id_.find(id);
  return it != added_by_id_.end() && it->second.special;
}

std::string DeepSeekTokenizer::decode(const int32_t* ids,
                                      size_t n,
                                      bool skip_special_tokens) const {
  std::string out;
  if (!loaded_ || !ids) return out;
  for (size_t i = 0; i < n; ++i) {
    int32_t id = ids[i];
    if (id < 0 || static_cast<size_t>(id) >= vocab_size_) continue;
    auto at_it = added_by_id_.find(id);
    if (at_it != added_by_id_.end()) {
      if (skip_special_tokens && at_it->second.special) continue;
      out.append(at_it->second.content);
      continue;
    }
    const std::string& piece = id_to_piece_[static_cast<size_t>(id)];
    for (const Cp& c : decode_utf8(piece)) {
      auto bt = unicode_to_byte_.find(c.cp);
      if (bt != unicode_to_byte_.end()) {
        out.push_back(static_cast<char>(bt->second));
      } else {
        out.append(piece, c.off, c.len);
      }
    }
  }
  return out;
}

}  // namespace ingine::model::deepseek
