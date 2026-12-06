// SPDX-License-Identifier: Apache-2.0
#include "serve/dropin_pack.h"

#include "core/sha256.h"
#include "engine/log.h"
#include "serve/verified_ledger_bridge.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <ctime>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#ifndef _WIN32
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#else
#include <fstream>
#endif

namespace ingine::serve {
namespace {

constexpr std::uint8_t kOng2Magic[8] = {'O', 'N', 'G', '2', '\0', '\0', '\0', 0x02};
constexpr std::uint8_t kPlovl01Magic[8] = {'P', 'L', 'O', 'V', 'L', '0', '1', '\0'};
constexpr std::size_t kMaxPleOverlayFileBytes = 16u * 1024u * 1024u;
constexpr const char* kGenesisHex =
    "0000000000000000000000000000000000000000000000000000000000000000";

std::string ascii_lower(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  for (unsigned char c : sv) out.push_back(static_cast<char>(std::tolower(c)));
  return out;
}

std::string trim_ws(std::string_view sv) {
  std::size_t b = 0;
  while (b < sv.size() && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
  std::size_t e = sv.size();
  while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
  return std::string(sv.substr(b, e - b));
}

bool ends_with_ci(std::string_view lower_s, std::string_view suffix) noexcept {
  return lower_s.size() >= suffix.size() && lower_s.substr(lower_s.size() - suffix.size()) == suffix;
}

std::string sanitize_inline_summary(std::string_view text, std::size_t max_chars) {
  std::string out;
  out.reserve(std::min(text.size(), max_chars));
  bool prev_sp = true;
  for (unsigned char c : text) {
    if (out.size() >= max_chars) break;
    if (c == '\r' || c == '\n' || c == '\t' || c == ' ') {
      if (!prev_sp) {
        out.push_back(' ');
        prev_sp = true;
      }
    } else if (c >= 0x20u && c != 0x7fu) {
      out.push_back(static_cast<char>(c));
      prev_sp = false;
    }
  }
  while (!out.empty() && out.back() == ' ') out.pop_back();
  return out;
}

bool is_ignored_dir_name(std::string_view name) noexcept {
  static constexpr std::array<std::string_view, 17> kIgnored = {
      ".git",         ".hg",       ".svn",        "__pycache__", "node_modules", ".venv",
      "venv",         ".env",      "build",       "dist",        "target",       ".cache",
      ".pytest_cache", ".mypy_cache", ".tox",     ".ssh",        ".gnupg"};
  for (std::string_view ig : kIgnored) {
    if (name == ig) return true;
  }
  return false;
}

bool is_binary_extension(std::string_view relpath) noexcept {
  const std::string lower = ascii_lower(relpath);
  static constexpr std::array<std::string_view, 40> kExts = {
      ".png",  ".jpg",  ".jpeg", ".gif",  ".webp", ".ico",  ".bmp",  ".pdf",   ".zip",   ".tar",
      ".gz",   ".bz2",  ".xz",   ".zst",  ".7z",   ".so",   ".dll",  ".dylib", ".exe",   ".o",
      ".a",    ".pyc",  ".pyo",  ".whl",  ".gguf", ".bin",  ".pt",   ".pth",   ".onnx",  ".wasm",
      ".mp3",  ".mp4",  ".wav",  ".avi",  ".mov",  ".ttf",  ".otf",  ".woff",  ".woff2", ".safetensors"};
  for (std::string_view ext : kExts) {
    if (ends_with_ci(lower, ext)) return true;
  }
  return false;
}

bool is_ambiguous_extension(std::string_view relpath) noexcept {
  const std::string lower = ascii_lower(relpath);
  static constexpr std::array<std::string_view, 7> kExts = {
      ".log", ".lock", ".csv", ".tsv", ".min.js", ".min.css", ".map"};
  for (std::string_view ext : kExts) {
    if (ends_with_ci(lower, ext)) return true;
  }
  return false;
}

bool is_sqlite_ext(std::string_view relpath) noexcept {
  const std::string lower = ascii_lower(relpath);
  return ends_with_ci(lower, ".sqlite") || ends_with_ci(lower, ".sqlite3") || ends_with_ci(lower, ".db");
}

bool is_ple_overlay_binary_ext(std::string_view relpath) noexcept {
  const std::string lower = ascii_lower(relpath);
  return ends_with_ci(lower, ".pleovl");
}

bool is_ple_overlay_json_name(std::string_view basename) noexcept {
  const std::string lower = ascii_lower(basename);
  return lower == "ple_overlay.json" || lower == "overlay.pleovl.json";
}

bool is_ong_ext(std::string_view relpath) noexcept {
  return ends_with_ci(ascii_lower(relpath), ".ong");
}

bool is_hex_sha256(std::string_view s) noexcept {
  if (s.size() != 64u) return false;
  for (unsigned char c : s) {
    if (!std::isxdigit(c)) return false;
  }
  return true;
}

// Strict SAX validator rejecting duplicate JSON object keys at any depth and non-finite floats (FS-0161).
class StrictJsonSax : public nlohmann::json::json_sax_t {
 public:
  std::string error;

  bool null() override { return true; }
  bool boolean(bool) override { return true; }
  bool number_integer(number_integer_t) override { return true; }
  bool number_unsigned(number_unsigned_t) override { return true; }
  bool number_float(number_float_t val, const string_t&) override {
    if (!std::isfinite(val)) {
      error = "non-finite float (NaN/Inf) forbidden in strict JSON";
      return false;
    }
    return true;
  }
  bool string(string_t&) override { return true; }
  bool binary(binary_t&) override { return true; }
  bool start_object(std::size_t) override {
    key_stack_.emplace_back();
    return true;
  }
  bool key(string_t& val) override {
    if (key_stack_.empty()) {
      error = "unexpected key outside object";
      return false;
    }
    if (!key_stack_.back().insert(val).second) {
      error = "duplicate JSON key '" + val + "' forbidden";
      return false;
    }
    return true;
  }
  bool end_object() override {
    if (!key_stack_.empty()) key_stack_.pop_back();
    return true;
  }
  bool start_array(std::size_t) override { return true; }
  bool end_array() override { return true; }
  bool parse_error(std::size_t pos, const std::string&, const nlohmann::detail::exception& ex) override {
    error = "JSON parse error at byte " + std::to_string(pos) + ": " + ex.what();
    return false;
  }

 private:
  std::vector<std::unordered_set<std::string>> key_stack_;
};

std::optional<std::vector<std::uint8_t>> decode_base64(std::string_view in) {
  static constexpr std::array<int, 128> kMap = [] {
    std::array<int, 128> m{};
    m.fill(-1);
    for (int i = 0; i < 26; ++i) m[static_cast<std::size_t>('A' + i)] = i;
    for (int i = 0; i < 26; ++i) m[static_cast<std::size_t>('a' + i)] = 26 + i;
    for (int i = 0; i < 10; ++i) m[static_cast<std::size_t>('0' + i)] = 52 + i;
    m[static_cast<std::size_t>('+')] = 62;
    m[static_cast<std::size_t>('/')] = 63;
    return m;
  }();
  std::vector<std::uint8_t> out;
  out.reserve((in.size() * 3u) / 4u);
  int val = 0;
  int valb = -8;
  for (unsigned char c : in) {
    if (std::isspace(c)) continue;
    if (c == '=') break;
    if (c >= 128u || kMap[c] < 0) return std::nullopt;
    val = (val << 6) + kMap[c];
    valb += 6;
    if (valb >= 0) {
      out.push_back(static_cast<std::uint8_t>((val >> valb) & 0xFF));
      valb -= 8;
    }
  }
  return out;
}

std::string utc_now_iso() {
  const std::time_t now = std::time(nullptr);
  std::tm utc{};
#ifdef _WIN32
  gmtime_s(&utc, &now);
#else
  gmtime_r(&now, &utc);
#endif
  char buf[32];
  std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &utc);
  return std::string(buf);
}

void record_decision(VoiIngressStats& voi, const DropinPackOptions& opts, const std::string& path, VoiTier tier,
                     const std::string& reason, std::uint64_t bytes) {
  ++voi.total_seen;
  if (tier == VoiTier::Green) {
    ++voi.green;
    voi.green_bytes += bytes;
  } else if (tier == VoiTier::Yellow) {
    ++voi.yellow;
    voi.yellow_bytes += bytes;
  } else {
    ++voi.red;
  }
  if (voi.decisions.size() < opts.max_decision_audit_rows) {
    voi.decisions.push_back(VoiDecisionRecord{path, tier, reason, bytes});
  }
  if (tier == VoiTier::Red) {
    engine::server_log().debug("dropin_pack VoI RED drop: path='{}' reason={} bytes={}", path, reason, bytes);
  }
}

enum class SafeReadStatus {
  Ok,
  Symlink,
  Hardlink,
  SpecialFile,
  TooLarge,
  IoError,
};

SafeReadStatus read_contained_regular_file(const std::filesystem::path& full_path, std::size_t max_bytes,
                                           std::string& out_bytes, std::uint64_t& out_size) {
  out_bytes.clear();
  out_size = 0;
#ifndef _WIN32
  const std::string pstr = full_path.string();
  struct stat lst{};
  if (::lstat(pstr.c_str(), &lst) != 0) return SafeReadStatus::IoError;
  if (S_ISLNK(lst.st_mode)) return SafeReadStatus::Symlink;
  if (!S_ISREG(lst.st_mode)) return SafeReadStatus::SpecialFile;
  if (lst.st_nlink != 1) return SafeReadStatus::Hardlink;
  if (lst.st_size < 0 || static_cast<std::uint64_t>(lst.st_size) > max_bytes) {
    out_size = lst.st_size > 0 ? static_cast<std::uint64_t>(lst.st_size) : 0u;
    return SafeReadStatus::TooLarge;
  }
  out_size = static_cast<std::uint64_t>(lst.st_size);

  const int fd = ::open(pstr.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
  if (fd < 0) {
    if (errno == ELOOP) return SafeReadStatus::Symlink;
    return SafeReadStatus::IoError;
  }
  struct stat fst{};
  if (::fstat(fd, &fst) != 0) {
    ::close(fd);
    return SafeReadStatus::IoError;
  }
  if (!S_ISREG(fst.st_mode)) {
    ::close(fd);
    return SafeReadStatus::SpecialFile;
  }
  if (fst.st_nlink != 1 || fst.st_dev != lst.st_dev || fst.st_ino != lst.st_ino) {
    ::close(fd);
    return SafeReadStatus::Hardlink;
  }
  if (fst.st_size < 0 || static_cast<std::uint64_t>(fst.st_size) > max_bytes) {
    out_size = fst.st_size > 0 ? static_cast<std::uint64_t>(fst.st_size) : 0u;
    ::close(fd);
    return SafeReadStatus::TooLarge;
  }
  out_bytes.reserve(static_cast<std::size_t>(fst.st_size));
  char buf[16384];
  while (true) {
    const ssize_t n = ::read(fd, buf, sizeof(buf));
    if (n > 0) {
      if (out_bytes.size() + static_cast<std::size_t>(n) > max_bytes) {
        out_size = static_cast<std::uint64_t>(out_bytes.size() + static_cast<std::size_t>(n));
        ::close(fd);
        out_bytes.clear();
        return SafeReadStatus::TooLarge;
      }
      out_bytes.append(buf, static_cast<std::size_t>(n));
    } else if (n == 0) {
      break;
    } else if (errno != EINTR) {
      ::close(fd);
      out_bytes.clear();
      return SafeReadStatus::IoError;
    }
  }
  ::close(fd);
  out_size = static_cast<std::uint64_t>(out_bytes.size());
  return SafeReadStatus::Ok;
#else
  std::error_code ec;
  const auto st = std::filesystem::symlink_status(full_path, ec);
  if (ec) return SafeReadStatus::IoError;
  if (st.type() == std::filesystem::file_type::symlink) return SafeReadStatus::Symlink;
  if (st.type() != std::filesystem::file_type::regular) return SafeReadStatus::SpecialFile;
  const auto fsz = std::filesystem::file_size(full_path, ec);
  if (ec) return SafeReadStatus::IoError;
  out_size = static_cast<std::uint64_t>(fsz);
  if (fsz > max_bytes) return SafeReadStatus::TooLarge;
  std::ifstream in(full_path, std::ios::binary);
  if (!in) return SafeReadStatus::IoError;
  out_bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  out_size = static_cast<std::uint64_t>(out_bytes.size());
  return SafeReadStatus::Ok;
#endif
}

struct VoITextDecision {
  VoiTier tier = VoiTier::Green;
  std::string reason = "clean_text_source";
  std::uint64_t line_count = 0;
};

VoITextDecision classify_clean_text_voi(std::string_view relpath, std::string_view text,
                                        std::uint64_t green_bytes_so_far, const DropinPackOptions& opts) {
  VoITextDecision out;
  std::size_t line_count = 0;
  std::size_t non_empty_lines = 0;
  std::size_t max_line_len = 0;
  std::unordered_set<std::string> unique_lines;
  std::size_t alnum_count = 0;
  std::size_t visible_count = 0;

  std::size_t pos = 0;
  while (pos <= text.size()) {
    const std::size_t nl = text.find('\n', pos);
    const std::size_t end = (nl == std::string_view::npos) ? text.size() : nl;
    const std::string_view line = text.substr(pos, end - pos);
    ++line_count;
    max_line_len = std::max(max_line_len, line.size());
    const std::string trimmed = trim_ws(line);
    if (!trimmed.empty()) {
      ++non_empty_lines;
      unique_lines.insert(trimmed);
    }
    if (nl == std::string_view::npos) break;
    pos = nl + 1;
  }
  out.line_count = static_cast<std::uint64_t>(line_count);

  for (unsigned char c : text) {
    if (!std::isspace(c)) {
      ++visible_count;
      if (std::isalnum(c)) ++alnum_count;
    }
  }

  // 1. Oversized text (or green budget cap reached) -> YELLOW pointer+summary only.
  if (text.size() > opts.max_green_file_bytes ||
      (green_bytes_so_far + text.size() > opts.max_green_total_bytes)) {
    out.tier = VoiTier::Yellow;
    out.reason = "oversized";
    return out;
  }

  // 2. Ambiguous / minified / low-signal structured dump -> YELLOW pointer+summary only.
  if (is_ambiguous_extension(relpath) || max_line_len > opts.max_green_line_len ||
      (visible_count >= 128u && (static_cast<double>(alnum_count) / static_cast<double>(visible_count)) < 0.20)) {
    out.tier = VoiTier::Yellow;
    out.reason = "ambiguous";
    return out;
  }

  // 3. High-repetition boilerplate/log flood -> YELLOW pointer+summary only (never floods L1 N-gram ring).
  if (text.size() >= 256u) {
    if (non_empty_lines >= 12u) {
      const double line_ratio = static_cast<double>(unique_lines.size()) / static_cast<double>(non_empty_lines);
      if (line_ratio < opts.min_unique_line_ratio) {
        out.tier = VoiTier::Yellow;
        out.reason = "high_repetition";
        return out;
      }
    }
    // Check word 3-gram uniqueness across single-paragraph or multi-line repeated text.
    std::vector<std::string> words;
    std::string cur;
    for (unsigned char c : text) {
      if (std::isalnum(c) || c == '_') {
        cur.push_back(static_cast<char>(std::tolower(c)));
      } else if (!cur.empty()) {
        words.push_back(std::move(cur));
        cur.clear();
        if (words.size() >= 2048u) break;
      }
    }
    if (!cur.empty() && words.size() < 2048u) words.push_back(std::move(cur));
    if (words.size() >= 32u) {
      std::unordered_set<std::string> unique_3;
      const std::size_t total_3 = words.size() - 2u;
      unique_3.reserve(total_3);
      for (std::size_t i = 0; i + 2u < words.size(); ++i) {
        unique_3.insert(words[i] + " " + words[i + 1u] + " " + words[i + 2u]);
      }
      const double tri_ratio = static_cast<double>(unique_3.size()) / static_cast<double>(total_3);
      if (tri_ratio < opts.min_unique_trigram_ratio) {
        out.tier = VoiTier::Yellow;
        out.reason = "high_repetition";
        return out;
      }
    }
  }

  out.tier = VoiTier::Green;
  out.reason = "clean_text_source";
  return out;
}

bool is_clean_kv_identifier(std::string_view s) noexcept {
  if (s.size() < 3u || s.size() > 48u) return false;
  if (!std::isalpha(static_cast<unsigned char>(s[0]))) return false;
  bool has_upper_or_under = false;
  for (unsigned char c : s) {
    if (std::isupper(c) || c == '_') has_upper_or_under = true;
    if (!(std::isalnum(c) || c == '_' || c == '.' || c == '-')) return false;
  }
  return has_upper_or_under;
}

bool is_var_scalar_value(std::string_view s) noexcept {
  if (s.empty() || s.size() > 48u) return false;
  for (unsigned char c : s) {
    if (!(std::isalnum(c) || c == '_' || c == '.' || c == '-' || c == ':')) return false;
  }
  return true;
}

struct LedgerDraftCollector {
  std::string default_ns;
  std::string fetched_utc;
  std::int64_t fetched_epoch_s = 0;
  std::map<std::pair<std::string, std::string>, ledger::VerifiedLedgerEntry> entries;
  std::uint64_t quarantined = 0;

  void add_entry(ledger::VerifiedLedgerEntry e) {
    if (e.ns.empty()) e.ns = default_ns;
    if (e.entity_key.empty() || e.canonical_value.empty()) return;
    if (e.kind == ledger::LedgerEntryKind::Var) e.aliases.clear();
    if (!ledger::scan_assume_default_crap(e.entity_key).clean ||
        !ledger::scan_assume_default_crap(e.canonical_value).clean) {
      ++quarantined;
      return;
    }
    std::vector<std::string> clean_aliases;
    for (const std::string& a : e.aliases) {
      if (a.empty()) continue;
      if (!ledger::scan_assume_default_crap(a).clean) {
        ++quarantined;
        continue;
      }
      if (std::find(clean_aliases.begin(), clean_aliases.end(), a) == clean_aliases.end()) {
        clean_aliases.push_back(a);
      }
    }
    e.aliases = std::move(clean_aliases);
    if (e.fetched_utc.empty()) e.fetched_utc = fetched_utc;
    if (e.fetched_epoch_s == 0) e.fetched_epoch_s = fetched_epoch_s;
    if (e.status.empty()) e.status = "verified";
    if (e.version == 0) e.version = 1;
    if (e.corroboration_count <= 0) e.corroboration_count = 1;

    const auto key = std::make_pair(e.ns, e.entity_key);
    auto it = entries.find(key);
    if (it != entries.end()) {
      // Preserve kind="var" immutability if already recorded as var.
      if (it->second.kind == ledger::LedgerEntryKind::Var && e.kind != ledger::LedgerEntryKind::Var) {
        return;
      }
    }
    entries[key] = std::move(e);
  }

  void extract_green_doc(const std::string& relpath, std::string_view text, const std::string& sha_hex) {
    // 1. File summary anchor (kind="fact") with normalized path, stem, and first heading aliases.
    std::string heading;
    std::string first_body;
    std::size_t pos = 0;
    int kv_added = 0;
    while (pos <= text.size()) {
      const std::size_t nl = text.find('\n', pos);
      const std::size_t end = (nl == std::string_view::npos) ? text.size() : nl;
      const std::string line = trim_ws(text.substr(pos, end - pos));
      if (!line.empty()) {
        if (heading.empty() && line[0] == '#') {
          std::size_t h = 0;
          while (h < line.size() && line[h] == '#') ++h;
          heading = trim_ws(std::string_view(line).substr(h));
        } else if (first_body.empty()) {
          first_body = sanitize_inline_summary(line, 180u);
        }
        // 2. Deterministic explicit KEY: VALUE or KEY = VALUE extraction (bounded per file).
        if (kv_added < 32 && line[0] != '#' && line.rfind("//", 0) != 0) {
          std::size_t sep = line.find('=');
          if (sep == std::string::npos) sep = line.find(':');
          if (sep != std::string::npos && sep >= 3u && sep + 1u < line.size()) {
            const std::string lhs = trim_ws(std::string_view(line).substr(0, sep));
            const std::string rhs = trim_ws(std::string_view(line).substr(sep + 1u));
            if (is_clean_kv_identifier(lhs) && !rhs.empty() && rhs.size() <= 96u) {
              ledger::VerifiedLedgerEntry kv;
              kv.ns = default_ns;
              kv.entity_key = lhs;
              kv.canonical_value = rhs;
              kv.source_url = "pack://" + relpath;
              kv.excerpt_sha256 = sha_hex;
              kv.ttl_s = 0;
              if (is_var_scalar_value(rhs)) {
                kv.kind = ledger::LedgerEntryKind::Var;
                kv.value_type = "str";
              } else {
                kv.kind = ledger::LedgerEntryKind::Fact;
                kv.value_type = "str";
                const std::string norm = ledger::normalize_ngram_key(lhs);
                if (!norm.empty()) kv.aliases.push_back(norm);
              }
              add_entry(std::move(kv));
              ++kv_added;
            }
          }
        }
      }
      if (nl == std::string_view::npos) break;
      pos = nl + 1u;
    }

    ledger::VerifiedLedgerEntry doc;
    doc.ns = default_ns;
    doc.entity_key = "doc:" + relpath;
    doc.kind = ledger::LedgerEntryKind::Fact;
    doc.value_type = "str";
    doc.source_url = "pack://" + relpath;
    doc.excerpt_sha256 = sha_hex;
    doc.ttl_s = 0;
    std::string val = !heading.empty() ? heading : (!first_body.empty() ? first_body : relpath);
    if (!heading.empty() && !first_body.empty() && first_body != heading) {
      val += " - " + first_body;
    }
    doc.canonical_value = sanitize_inline_summary(val, 240u);
    if (doc.canonical_value.empty()) doc.canonical_value = relpath;

    const std::string norm_rel = ledger::normalize_ngram_key(relpath);
    if (!norm_rel.empty()) doc.aliases.push_back(norm_rel);
    const std::string stem = std::filesystem::path(relpath).stem().string();
    const std::string norm_stem = ledger::normalize_ngram_key(stem);
    if (!norm_stem.empty() && norm_stem.size() >= 3u) doc.aliases.push_back(norm_stem);
    if (!heading.empty()) {
      const std::string norm_h = ledger::normalize_ngram_key(heading);
      if (!norm_h.empty() && norm_h.size() >= 3u) doc.aliases.push_back(norm_h);
    }
    add_entry(std::move(doc));
  }

  void add_yellow_pointer(const std::string& relpath, std::string_view text, const std::string& sha_hex,
                          std::uint64_t bytes, std::uint64_t lines, const std::string& reason) {
    const std::string preview = sanitize_inline_summary(text.substr(0, std::min<std::size_t>(text.size(), 512u)), 140u);
    ledger::VerifiedLedgerEntry ptr;
    ptr.ns = default_ns;
    ptr.entity_key = "ptr:" + relpath;
    ptr.kind = ledger::LedgerEntryKind::Fact;
    ptr.value_type = "yellow_pointer";
    ptr.source_url = "pack://" + relpath;
    ptr.excerpt_sha256 = sha_hex;
    ptr.ttl_s = 0;
    std::ostringstream oss;
    oss << "yellow_pointer path=" << relpath << " sha256=" << sha_hex.substr(0, 16) << " bytes=" << bytes
        << " lines=" << lines << " reason=" << reason;
    if (!preview.empty()) oss << " summary=" << preview;
    ptr.canonical_value = oss.str();

    const std::string norm_rel = ledger::normalize_ngram_key(relpath);
    if (!norm_rel.empty()) ptr.aliases.push_back(norm_rel);
    const std::string stem = std::filesystem::path(relpath).stem().string();
    const std::string norm_stem = ledger::normalize_ngram_key(stem);
    if (!norm_stem.empty() && norm_stem.size() >= 3u) ptr.aliases.push_back(norm_stem);
    add_entry(std::move(ptr));
  }

  std::string build_snapshot_json(const std::string& pack_sha256) const {
    PackJson arr = PackJson::array();
    for (const auto& [_, e] : entries) {
      PackJson aliases = PackJson::array();
      for (const std::string& a : e.aliases) aliases.push_back(a);
      arr.push_back(PackJson{{"namespace", e.ns},
                             {"entity_key", e.entity_key},
                             {"kind", ledger::to_string(e.kind)},
                             {"canonical_value", e.canonical_value},
                             {"value_type", e.value_type},
                             {"status", e.status},
                             {"version", e.version},
                             {"source_url", e.source_url},
                             {"fetched_utc", e.fetched_utc},
                             {"fetched_epoch_s", e.fetched_epoch_s},
                             {"ttl_s", e.ttl_s},
                             {"corroboration_count", e.corroboration_count},
                             {"excerpt_sha256", e.excerpt_sha256},
                             {"aliases", std::move(aliases)}});
    }
    const nlohmann::json canonical_entries = nlohmann::json::parse(arr.dump());
    const std::string canonical_str = canonical_entries.dump(-1, ' ', /*ensure_ascii=*/true);
    const std::string ledger_sha256 =
        ingine::sha256_hex(ingine::sha256_bytes(canonical_str.data(), canonical_str.size()));
    const std::string head_seed = "pack_journal|" + pack_sha256 + "|" + ledger_sha256;
    const std::string head_hash = arr.empty()
                                      ? std::string(kGenesisHex)
                                      : ingine::sha256_hex(ingine::sha256_bytes(head_seed.data(), head_seed.size()));
    PackJson snap{{"schema_version", 1},
                  {"verified_chain", true},
                  {"journal_head_hash", head_hash},
                  {"ledger_sha256", ledger_sha256},
                  {"default_namespace", default_ns},
                  {"entries", std::move(arr)}};
    return snap.dump();
  }
};

void build_l1_ring_and_probe(const std::vector<std::int32_t>& corpus_tokens, const std::string& tok_sha,
                             const DropinPackOptions& opts, PreparedDropinPack& out) {
  out.tokenizer_sha256 = tok_sha;
  if (corpus_tokens.empty()) return;
  auto ring = std::make_shared<model::NgramCorpusRing>(tok_sha, corpus_tokens, opts.ngram_min_n, opts.ngram_max_n,
                                                       opts.ngram_max_entries);
  std::uint64_t indexed_windows = 0;
  for (int n = opts.ngram_min_n; n <= opts.ngram_max_n; ++n) {
    for (std::size_t pos = static_cast<std::size_t>(n - 1); pos + 1u < corpus_tokens.size(); ++pos) {
      bool has_sentinel = (corpus_tokens[pos + 1u] < 0);
      for (int j = 0; !has_sentinel && j < n; ++j) {
        if (corpus_tokens[pos - static_cast<std::size_t>(j)] < 0) has_sentinel = true;
      }
      if (!has_sentinel) ++indexed_windows;
    }
  }
  out.l1_tokens = static_cast<std::uint64_t>(corpus_tokens.size());
  out.l1_entries = indexed_windows;

  // Deterministic ~100ns L1 lookup self-probe on the first valid non-sentinel n-gram window.
  std::vector<std::int32_t> probe_tail;
  const int probe_n = std::max(opts.ngram_min_n, std::min(opts.ngram_max_n, 4));
  for (std::size_t i = 0; i + static_cast<std::size_t>(probe_n) < corpus_tokens.size(); ++i) {
    bool ok = true;
    for (int k = 0; k <= probe_n; ++k) {
      if (corpus_tokens[i + static_cast<std::size_t>(k)] < 0) {
        ok = false;
        break;
      }
    }
    if (ok) {
      probe_tail.assign(corpus_tokens.begin() + static_cast<std::ptrdiff_t>(i),
                        corpus_tokens.begin() + static_cast<std::ptrdiff_t>(i + static_cast<std::size_t>(probe_n)));
      break;
    }
  }
  if (!probe_tail.empty() && out.l1_entries > 0u) {
    constexpr int kProbeIters = 100;
    std::array<std::int32_t, 8> draft{};
    int hits = 0;
    const auto tp0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kProbeIters; ++it) {
      const int k = ring->propose(probe_tail, opts.ngram_min_n, opts.ngram_max_n, 4, draft, tok_sha);
      if (k > 0) ++hits;
    }
    const auto tp1 = std::chrono::steady_clock::now();
    const double total_ns = static_cast<double>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(tp1 - tp0).count());
    out.l1_probe_lookup_ns = total_ns / static_cast<double>(kProbeIters);
    out.l1_probe_hit = (hits == kProbeIters);
  }
  out.l1_ring = std::move(ring);
}

void parse_ong_manifest_object(const PackJson& root, const text::Tokenizer& tokenizer, const DropinPackOptions& opts,
                               PreparedDropinPack& out, std::vector<std::int32_t>& corpus_tokens,
                               LedgerDraftCollector& l2_collect, ingine::Sha256& pack_hasher) {
  if (!root.is_object()) {
    throw std::invalid_argument("dropin_pack: .ong manifest root must be a JSON object");
  }
  bool valid_schema = false;
  if (const auto sit = root.find("schema"); sit != root.end() && sit->is_string() &&
      sit->get_ref<const std::string&>() == "open-ngram-pack-v2") {
    valid_schema = true;
  }
  if (const auto svit = root.find("schema_version"); svit != root.end() && svit->is_number_integer() &&
      svit->get<int>() == 2) {
    valid_schema = true;
  }
  if (!valid_schema) {
    throw std::invalid_argument("dropin_pack: unsupported .ong schema (expected schema='open-ngram-pack-v2' or schema_version=2)");
  }

  if (const auto pid = root.find("pack_id"); pid != root.end() && !pid->is_null()) {
    if (!pid->is_string()) throw std::invalid_argument("dropin_pack: 'pack_id' must be a string");
    out.pack_id = pid->get<std::string>();
  }
  if (const auto tpin = root.find("tokenizer_sha256"); tpin != root.end() && !tpin->is_null()) {
    if (!tpin->is_string()) throw std::invalid_argument("dropin_pack: 'tokenizer_sha256' must be a string");
    const std::string pinned = ascii_lower(tpin->get_ref<const std::string&>());
    if (!pinned.empty()) {
      if (!is_hex_sha256(pinned)) {
        throw std::invalid_argument("dropin_pack: invalid 'tokenizer_sha256' pin format");
      }
      if (!tokenizer.sha256().empty() && pinned != tokenizer.sha256()) {
        throw std::invalid_argument("dropin_pack: tokenizer_sha256 mismatch (pack=" + pinned + ", active=" +
                                    tokenizer.sha256() + ")");
      }
    }
  }

  if (const auto snit = root.find("snippets"); snit != root.end() && !snit->is_null()) {
    if (!snit->is_array()) throw std::invalid_argument("dropin_pack: 'snippets' must be an array");
    for (std::size_t idx = 0; idx < snit->size(); ++idx) {
      const PackJson& item = (*snit)[idx];
      std::string relpath = "snippet_" + std::to_string(idx);
      std::string text;
      if (item.is_string()) {
        text = item.get<std::string>();
      } else if (item.is_object()) {
        if (item.contains("path") && item["path"].is_string()) {
          relpath = item["path"].get<std::string>();
        }
        if (!item.contains("text") || !item["text"].is_string()) {
          throw std::invalid_argument("dropin_pack: snippet[" + std::to_string(idx) + "] missing string 'text'");
        }
        text = item["text"].get<std::string>();
      } else {
        throw std::invalid_argument("dropin_pack: snippet[" + std::to_string(idx) + "] must be object or string");
      }

      if (has_path_traversal(relpath)) {
        ++out.voi.red_traversal;
        record_decision(out.voi, opts, relpath, VoiTier::Red, "traversal", static_cast<std::uint64_t>(text.size()));
        continue;
      }
      if (is_secret_filename(relpath)) {
        ++out.voi.red_secrets;
        record_decision(out.voi, opts, relpath, VoiTier::Red, "secret", static_cast<std::uint64_t>(text.size()));
        continue;
      }
      if (text.size() > opts.max_yellow_file_bytes) {
        ++out.voi.red_too_large_hard_cap;
        record_decision(out.voi, opts, relpath, VoiTier::Red, "too_large_hard_cap",
                        static_cast<std::uint64_t>(text.size()));
        continue;
      }
      if (!is_valid_utf8_text(text)) {
        ++out.voi.red_binaries;
        record_decision(out.voi, opts, relpath, VoiTier::Red, "binary", static_cast<std::uint64_t>(text.size()));
        continue;
      }
      if (contains_secret_content(text)) {
        ++out.voi.red_secrets;
        record_decision(out.voi, opts, relpath, VoiTier::Red, "secret", static_cast<std::uint64_t>(text.size()));
        continue;
      }
      if (!ledger::scan_assume_default_crap(text).clean) {
        ++out.voi.red_quarantine_injection;
        ++l2_collect.quarantined;
        record_decision(out.voi, opts, relpath, VoiTier::Red, "quarantine_injection",
                        static_cast<std::uint64_t>(text.size()));
        continue;
      }

      const std::string sha_hex = ingine::sha256_hex(ingine::sha256_bytes(text.data(), text.size()));
      const VoITextDecision dec = classify_clean_text_voi(relpath, text, out.voi.green_bytes, opts);
      if (dec.tier == VoiTier::Yellow) {
        if (dec.reason == "oversized") ++out.voi.yellow_oversized;
        else if (dec.reason == "high_repetition") ++out.voi.yellow_high_repetition;
        else ++out.voi.yellow_ambiguous;
        record_decision(out.voi, opts, relpath, VoiTier::Yellow, dec.reason, static_cast<std::uint64_t>(text.size()));
        l2_collect.add_yellow_pointer(relpath, text, sha_hex, static_cast<std::uint64_t>(text.size()), dec.line_count,
                                      dec.reason);
        ++out.indexed_files;
        pack_hasher.update("Y:", 2);
        pack_hasher.update(relpath.data(), relpath.size());
        pack_hasher.update(sha_hex.data(), sha_hex.size());
        continue;
      }

      record_decision(out.voi, opts, relpath, VoiTier::Green, dec.reason, static_cast<std::uint64_t>(text.size()));
      const std::vector<std::int32_t> toks = tokenizer.encode(text, /*special=*/false);
      if (!toks.empty()) {
        if (!corpus_tokens.empty()) corpus_tokens.push_back(-1);  // strict snippet boundary sentinel
        corpus_tokens.insert(corpus_tokens.end(), toks.begin(), toks.end());
      }
      l2_collect.extract_green_doc(relpath, text, sha_hex);
      ++out.indexed_files;
      ++out.indexed_snippets;
      out.indexed_bytes += static_cast<std::uint64_t>(text.size());
      pack_hasher.update("G:", 2);
      pack_hasher.update(relpath.data(), relpath.size());
      pack_hasher.update(sha_hex.data(), sha_hex.size());
    }
  }

  if (const auto leit = root.find("ledger_entries"); leit != root.end() && !leit->is_null()) {
    if (!leit->is_array()) throw std::invalid_argument("dropin_pack: 'ledger_entries' must be an array");
    for (std::size_t i = 0; i < leit->size(); ++i) {
      const PackJson& row = (*leit)[i];
      if (!row.is_object()) {
        throw std::invalid_argument("dropin_pack: ledger_entries[" + std::to_string(i) + "] must be an object");
      }
      ledger::VerifiedLedgerEntry e;
      e.ns = row.value("namespace", opts.default_namespace);
      e.entity_key = row.value("entity_key", std::string{});
      e.canonical_value = row.value("canonical_value", std::string{});
      if (e.entity_key.empty() || e.canonical_value.empty()) {
        throw std::invalid_argument("dropin_pack: ledger_entries[" + std::to_string(i) +
                                    "] requires non-empty entity_key and canonical_value");
      }
      const auto kopt = ledger::parse_entry_kind(row.value("kind", std::string("fact")));
      if (!kopt.has_value()) {
        throw std::invalid_argument("dropin_pack: ledger_entries[" + std::to_string(i) + "] invalid kind");
      }
      e.kind = *kopt;
      e.value_type = row.value("value_type", std::string("str"));
      e.status = row.value("status", std::string("verified"));
      e.version = row.value("version", std::uint64_t{1});
      e.source_url = row.value("source_url", std::string("ong://manifest"));
      e.ttl_s = row.value("ttl_s", std::int64_t{0});
      if (row.contains("aliases") && row["aliases"].is_array()) {
        for (const PackJson& a : row["aliases"]) {
          if (a.is_string() && !a.get_ref<const std::string&>().empty()) {
            e.aliases.push_back(a.get<std::string>());
          }
        }
      }
      if (e.kind == ledger::LedgerEntryKind::Var && !e.aliases.empty()) {
        throw std::invalid_argument("dropin_pack: kind='var' ledger entry '" + e.entity_key +
                                    "' must have zero n-gram aliases");
      }
      l2_collect.add_entry(std::move(e));
    }
  }

  if (const auto pit = root.find("ple_overlay"); pit != root.end() && !pit->is_null()) {
    if (!pit->is_object()) throw std::invalid_argument("dropin_pack: 'ple_overlay' must be a JSON object");
    out.l3_present = true;
    out.l3_is_binary = false;
    out.l3_json = pit->dump();
    pack_hasher.update("L3J:", 4);
    pack_hasher.update(out.l3_json.data(), out.l3_json.size());
  } else if (const auto pbit = root.find("ple_overlay_b64"); pbit != root.end() && !pbit->is_null()) {
    if (!pbit->is_string()) throw std::invalid_argument("dropin_pack: 'ple_overlay_b64' must be a base64 string");
    const auto decoded = decode_base64(pbit->get_ref<const std::string&>());
    if (!decoded.has_value() || decoded->size() < 16u || std::memcmp(decoded->data(), kPlovl01Magic, 8u) != 0) {
      throw std::invalid_argument("dropin_pack: invalid base64 or PLOVL01 header in 'ple_overlay_b64'");
    }
    out.l3_present = true;
    out.l3_is_binary = true;
    out.l3_binary = *decoded;
    pack_hasher.update("L3B:", 4);
    pack_hasher.update(out.l3_binary.data(), out.l3_binary.size());
  }
}

void walk_directory_contained(const std::filesystem::path& root_real, const std::filesystem::path& cur_dir,
                              const std::string& rel_prefix, int depth, const text::Tokenizer& tokenizer,
                              const DropinPackOptions& opts, PreparedDropinPack& out,
                              std::vector<std::int32_t>& corpus_tokens, LedgerDraftCollector& l2_collect,
                              ingine::Sha256& pack_hasher) {
  if (depth > opts.max_depth) return;
  if (out.voi.total_seen >= opts.max_files_seen) return;

  std::vector<std::string> names;
#ifndef _WIN32
  DIR* dir = ::opendir(cur_dir.c_str());
  if (!dir) return;
  while (struct dirent* ent = ::readdir(dir)) {
    const std::string name(ent->d_name);
    if (name == "." || name == "..") continue;
    names.push_back(name);
  }
  ::closedir(dir);
#else
  std::error_code ec;
  for (const auto& entry : std::filesystem::directory_iterator(cur_dir, ec)) {
    names.push_back(entry.path().filename().string());
  }
#endif
  std::sort(names.begin(), names.end());

  for (const std::string& name : names) {
    if (out.voi.total_seen >= opts.max_files_seen) break;
    const std::string relpath = rel_prefix.empty() ? name : (rel_prefix + "/" + name);
    const std::filesystem::path child = cur_dir / name;

#ifndef _WIN32
    struct stat lst{};
    if (::lstat(child.c_str(), &lst) != 0) continue;
    if (S_ISLNK(lst.st_mode)) {
      ++out.voi.red_symlinks;
      record_decision(out.voi, opts, relpath, VoiTier::Red, "symlink", 0);
      continue;
    }
    if (S_ISDIR(lst.st_mode)) {
      if (is_ignored_dir_name(name)) {
        ++out.voi.red_ignored_dirs;
        record_decision(out.voi, opts, relpath, VoiTier::Red, "ignored_dir", 0);
        continue;
      }
      char resolved[PATH_MAX];
      if (::realpath(child.c_str(), resolved) == nullptr) {
        ++out.voi.red_traversal;
        record_decision(out.voi, opts, relpath, VoiTier::Red, "traversal", 0);
        continue;
      }
      const std::string root_s = root_real.string();
      const std::string child_s(resolved);
      const bool inside = (child_s == root_s) ||
                          (child_s.size() > root_s.size() && child_s.compare(0, root_s.size(), root_s) == 0 &&
                           (root_s.back() == '/' || child_s[root_s.size()] == '/'));
      if (!inside) {
        ++out.voi.red_traversal;
        record_decision(out.voi, opts, relpath, VoiTier::Red, "traversal", 0);
        continue;
      }
      walk_directory_contained(root_real, child, relpath, depth + 1, tokenizer, opts, out, corpus_tokens, l2_collect,
                               pack_hasher);
      continue;
    }
    if (!S_ISREG(lst.st_mode)) {
      ++out.voi.red_special_files;
      record_decision(out.voi, opts, relpath, VoiTier::Red, "special_file", 0);
      continue;
    }
    if (lst.st_nlink != 1) {
      ++out.voi.red_hardlinks;
      record_decision(out.voi, opts, relpath, VoiTier::Red, "hardlink",
                      lst.st_size > 0 ? static_cast<std::uint64_t>(lst.st_size) : 0u);
      continue;
    }
#else
    std::error_code ec;
    const auto st = std::filesystem::symlink_status(child, ec);
    if (ec) continue;
    if (st.type() == std::filesystem::file_type::symlink) {
      ++out.voi.red_symlinks;
      record_decision(out.voi, opts, relpath, VoiTier::Red, "symlink", 0);
      continue;
    }
    if (st.type() == std::filesystem::file_type::directory) {
      if (is_ignored_dir_name(name)) {
        ++out.voi.red_ignored_dirs;
        record_decision(out.voi, opts, relpath, VoiTier::Red, "ignored_dir", 0);
        continue;
      }
      walk_directory_contained(root_real, child, relpath, depth + 1, tokenizer, opts, out, corpus_tokens, l2_collect,
                               pack_hasher);
      continue;
    }
    if (st.type() != std::filesystem::file_type::regular) {
      ++out.voi.red_special_files;
      record_decision(out.voi, opts, relpath, VoiTier::Red, "special_file", 0);
      continue;
    }
#endif

    // Secret filename check BEFORE opening.
    if (is_secret_filename(relpath)) {
      ++out.voi.red_secrets;
      record_decision(out.voi, opts, relpath, VoiTier::Red, "secret", 0);
      continue;
    }

    // Optional L3 PLOVL01 binary or JSON overlay file inside the drop-in directory.
    if (is_ple_overlay_binary_ext(relpath)) {
      std::string raw_ple;
      std::uint64_t sz = 0;
      const SafeReadStatus rs = read_contained_regular_file(child, kMaxPleOverlayFileBytes, raw_ple, sz);
      if (rs == SafeReadStatus::Ok && raw_ple.size() >= 16u &&
          std::memcmp(raw_ple.data(), kPlovl01Magic, 8u) == 0 && !out.l3_present) {
        out.l3_present = true;
        out.l3_is_binary = true;
        out.l3_binary.assign(reinterpret_cast<const std::uint8_t*>(raw_ple.data()),
                             reinterpret_cast<const std::uint8_t*>(raw_ple.data()) + raw_ple.size());
        pack_hasher.update("L3B:", 4);
        pack_hasher.update(out.l3_binary.data(), out.l3_binary.size());
        record_decision(out.voi, opts, relpath, VoiTier::Green, "l3_ple_overlay_binary", sz);
      } else {
        ++out.voi.red_binaries;
        record_decision(out.voi, opts, relpath, VoiTier::Red, "binary", sz);
      }
      continue;
    }
    if (is_ple_overlay_json_name(name)) {
      std::string raw_ple;
      std::uint64_t sz = 0;
      const SafeReadStatus rs = read_contained_regular_file(child, kMaxPleOverlayFileBytes, raw_ple, sz);
      if (rs == SafeReadStatus::Ok && !out.l3_present) {
        try {
          validate_strict_json_no_duplicates(raw_ple);
          const PackJson pj = PackJson::parse(raw_ple);
          if (pj.is_object() && (pj.contains("edits") || pj.contains("entries"))) {
            out.l3_present = true;
            out.l3_is_binary = false;
            out.l3_json = std::move(raw_ple);
            pack_hasher.update("L3J:", 4);
            pack_hasher.update(out.l3_json.data(), out.l3_json.size());
            record_decision(out.voi, opts, relpath, VoiTier::Green, "l3_ple_overlay_json", sz);
            continue;
          }
        } catch (const std::exception&) {
        }
      }
      ++out.voi.red_binaries;
      record_decision(out.voi, opts, relpath, VoiTier::Red, "binary", sz);
      continue;
    }

    // Optional L2 SQLite Verified Ledger WAL file inside the drop-in directory (CS14 read-only verified).
    if (is_sqlite_ext(relpath)) {
      bool wal_safe = true;
#ifndef _WIN32
      for (const char* side : {"-wal", "-shm"}) {
        const std::string sp = child.string() + side;
        struct stat sst{};
        if (::lstat(sp.c_str(), &sst) == 0) {
          if (S_ISLNK(sst.st_mode) || !S_ISREG(sst.st_mode) || sst.st_nlink != 1) {
            wal_safe = false;
            break;
          }
        }
      }
#endif
      if (!wal_safe) {
        ++out.voi.red_symlinks;
        record_decision(out.voi, opts, relpath, VoiTier::Red, "symlink", 0);
        continue;
      }
      try {
        VerifiedLedgerBridge tmp_bridge;
        const auto st = tmp_bridge.load_file(child);
        if (st.loaded && st.chain_verified) {
          for (const auto& entry : tmp_bridge.snapshot_entries()) {
            l2_collect.add_entry(entry);
          }
          out.l2_sqlite_wal_loaded = true;
          ++out.indexed_files;
          pack_hasher.update("SQLITE:", 7);
          pack_hasher.update(relpath.data(), relpath.size());
          pack_hasher.update(st.ledger_sha256.data(), st.ledger_sha256.size());
          record_decision(out.voi, opts, relpath, VoiTier::Green, "l2_sqlite_wal_verified", 0);
          continue;
        }
      } catch (const std::exception&) {
      }
      ++out.voi.red_binaries;
      record_decision(out.voi, opts, relpath, VoiTier::Red, "binary", 0);
      continue;
    }

    // Binary filename extension check BEFORE opening.
    if (is_binary_extension(relpath)) {
      ++out.voi.red_binaries;
      record_decision(out.voi, opts, relpath, VoiTier::Red, "binary", 0);
      continue;
    }

    // Safe TOCTOU-free read capped at max_yellow_file_bytes.
    std::string raw;
    std::uint64_t fsize = 0;
    const SafeReadStatus rs = read_contained_regular_file(child, opts.max_yellow_file_bytes, raw, fsize);
    if (rs == SafeReadStatus::Symlink) {
      ++out.voi.red_symlinks;
      record_decision(out.voi, opts, relpath, VoiTier::Red, "symlink", fsize);
      continue;
    }
    if (rs == SafeReadStatus::Hardlink) {
      ++out.voi.red_hardlinks;
      record_decision(out.voi, opts, relpath, VoiTier::Red, "hardlink", fsize);
      continue;
    }
    if (rs == SafeReadStatus::SpecialFile) {
      ++out.voi.red_special_files;
      record_decision(out.voi, opts, relpath, VoiTier::Red, "special_file", fsize);
      continue;
    }
    if (rs == SafeReadStatus::TooLarge) {
      ++out.voi.red_too_large_hard_cap;
      record_decision(out.voi, opts, relpath, VoiTier::Red, "too_large_hard_cap", fsize);
      continue;
    }
    if (rs != SafeReadStatus::Ok) {
      ++out.voi.red_special_files;
      record_decision(out.voi, opts, relpath, VoiTier::Red, "io_error", fsize);
      continue;
    }

    if (!is_valid_utf8_text(raw)) {
      ++out.voi.red_binaries;
      record_decision(out.voi, opts, relpath, VoiTier::Red, "binary", fsize);
      continue;
    }
    if (contains_secret_content(raw)) {
      ++out.voi.red_secrets;
      record_decision(out.voi, opts, relpath, VoiTier::Red, "secret", fsize);
      continue;
    }
    if (!ledger::scan_assume_default_crap(raw).clean) {
      ++out.voi.red_quarantine_injection;
      ++l2_collect.quarantined;
      record_decision(out.voi, opts, relpath, VoiTier::Red, "quarantine_injection", fsize);
      continue;
    }

    const std::string sha_hex = ingine::sha256_hex(ingine::sha256_bytes(raw.data(), raw.size()));
    const VoITextDecision dec = classify_clean_text_voi(relpath, raw, out.voi.green_bytes, opts);
    if (dec.tier == VoiTier::Yellow) {
      if (dec.reason == "oversized") ++out.voi.yellow_oversized;
      else if (dec.reason == "high_repetition") ++out.voi.yellow_high_repetition;
      else ++out.voi.yellow_ambiguous;
      record_decision(out.voi, opts, relpath, VoiTier::Yellow, dec.reason, fsize);
      l2_collect.add_yellow_pointer(relpath, raw, sha_hex, fsize, dec.line_count, dec.reason);
      ++out.indexed_files;
      pack_hasher.update("Y:", 2);
      pack_hasher.update(relpath.data(), relpath.size());
      pack_hasher.update(sha_hex.data(), sha_hex.size());
      continue;
    }

    record_decision(out.voi, opts, relpath, VoiTier::Green, dec.reason, fsize);
    const std::vector<std::int32_t> toks = tokenizer.encode(raw, /*special=*/false);
    if (!toks.empty()) {
      if (!corpus_tokens.empty()) corpus_tokens.push_back(-1);  // strict file boundary sentinel
      corpus_tokens.insert(corpus_tokens.end(), toks.begin(), toks.end());
    }
    l2_collect.extract_green_doc(relpath, raw, sha_hex);
    ++out.indexed_files;
    ++out.indexed_snippets;
    out.indexed_bytes += fsize;
    pack_hasher.update("G:", 2);
    pack_hasher.update(relpath.data(), relpath.size());
    pack_hasher.update(sha_hex.data(), sha_hex.size());
  }
}

}  // namespace

void validate_strict_json_no_duplicates(std::string_view json_text) {
  StrictJsonSax sax;
  const bool ok = nlohmann::json::sax_parse(json_text.begin(), json_text.end(), &sax);
  if (!ok || !sax.error.empty()) {
    throw std::invalid_argument(sax.error.empty() ? "invalid strict JSON payload" : sax.error);
  }
}

bool has_path_traversal(std::string_view raw_path) noexcept {
  if (raw_path.empty()) return true;
  if (raw_path.find('\0') != std::string_view::npos) return true;
  std::size_t pos = 0;
  while (pos <= raw_path.size()) {
    std::size_t sep = raw_path.find_first_of("/\\", pos);
    const std::size_t end = (sep == std::string_view::npos) ? raw_path.size() : sep;
    if (raw_path.substr(pos, end - pos) == "..") return true;
    if (sep == std::string_view::npos) break;
    pos = sep + 1u;
  }
  return false;
}

bool is_secret_filename(std::string_view relpath) noexcept {
  const std::string lower = ascii_lower(relpath);
  const std::size_t slash = lower.find_last_of("/\\");
  const std::string_view base = (slash == std::string::npos) ? std::string_view(lower)
                                                             : std::string_view(lower).substr(slash + 1u);
  if (base == ".env" || base.rfind(".env.", 0) == 0 || base == ".netrc" || base == ".npmrc" || base == ".pypirc" ||
      base == "id_rsa" || base.rfind("id_rsa.", 0) == 0 || base == "id_ed25519" ||
      base.rfind("id_ed25519.", 0) == 0 || base.rfind("id_ecdsa", 0) == 0 || base.rfind("id_dsa", 0) == 0 ||
      base == "credentials" || base == "credentials.json" || base == "secrets.json" || base == "secrets.yaml" ||
      base == "secrets.yml" || base == ".htpasswd") {
    return true;
  }
  static constexpr std::array<std::string_view, 9> kSecretExts = {
      ".pem", ".key", ".p12", ".pfx", ".jks", ".kdbx", ".secret", ".secrets", ".netrc"};
  for (std::string_view ext : kSecretExts) {
    if (ends_with_ci(base, ext)) return true;
  }
  static constexpr std::array<std::string_view, 11> kSecretTokens = {
      "private_key", "secret_key", "api_key", "apikey", "access_token", "refresh_token",
      "auth_token",  "service_token", "client_secret", "aws_secret", "password"};
  for (std::string_view pat : kSecretTokens) {
    if (base.find(pat) != std::string_view::npos) return true;
  }
  if (lower.find("/.ssh/") != std::string::npos || lower.find("/.aws/") != std::string::npos ||
      lower.find("/.gnupg/") != std::string::npos) {
    return true;
  }
  return false;
}

bool contains_secret_content(std::string_view text) noexcept {
  if (text.find("-----BEGIN ") != std::string_view::npos && text.find("PRIVATE KEY-----") != std::string_view::npos) {
    return true;
  }
  auto has_prefixed_key = [&](std::string_view prefix, std::size_t min_tail, bool alnum_upper_only) {
    std::size_t pos = 0;
    while ((pos = text.find(prefix, pos)) != std::string_view::npos) {
      std::size_t j = pos + prefix.size();
      std::size_t n = 0;
      while (j < text.size()) {
        const unsigned char c = static_cast<unsigned char>(text[j]);
        const bool ok = alnum_upper_only ? (std::isupper(c) || std::isdigit(c))
                                         : (std::isalnum(c) || c == '_' || c == '-');
        if (!ok) break;
        ++j;
        ++n;
      }
      if (n >= min_tail) return true;
      pos += prefix.size();
    }
    return false;
  };
  if (has_prefixed_key("AKIA", 16u, true)) return true;
  if (has_prefixed_key("ASIA", 16u, true)) return true;
  if (has_prefixed_key("ghp_", 20u, false)) return true;
  if (has_prefixed_key("github_pat_", 20u, false)) return true;
  if (has_prefixed_key("sk-", 20u, false)) return true;
  if (has_prefixed_key("AIza", 30u, false)) return true;
  if (has_prefixed_key("xoxb-", 16u, false) || has_prefixed_key("xoxp-", 16u, false)) return true;
  return false;
}

bool is_valid_utf8_text(std::string_view bytes) noexcept {
  const std::size_t n = bytes.size();
  std::size_t i = 0;
  while (i < n) {
    const unsigned char c = static_cast<unsigned char>(bytes[i]);
    if (c == 0x00u) return false;  // NUL byte => binary
    if (c <= 0x7fu) {
      ++i;
      continue;
    }
    if ((c & 0xE0u) == 0xC0u) {
      if (i + 1u >= n || c < 0xC2u) return false;
      const unsigned char c1 = static_cast<unsigned char>(bytes[i + 1u]);
      if ((c1 & 0xC0u) != 0x80u) return false;
      i += 2u;
    } else if ((c & 0xF0u) == 0xE0u) {
      if (i + 2u >= n) return false;
      const unsigned char c1 = static_cast<unsigned char>(bytes[i + 1u]);
      const unsigned char c2 = static_cast<unsigned char>(bytes[i + 2u]);
      if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u) return false;
      if (c == 0xE0u && c1 < 0xA0u) return false;
      if (c == 0xEDu && c1 >= 0xA0u) return false;  // UTF-16 surrogates
      i += 3u;
    } else if ((c & 0xF8u) == 0xF0u) {
      if (i + 3u >= n || c > 0xF4u) return false;
      const unsigned char c1 = static_cast<unsigned char>(bytes[i + 1u]);
      const unsigned char c2 = static_cast<unsigned char>(bytes[i + 2u]);
      const unsigned char c3 = static_cast<unsigned char>(bytes[i + 3u]);
      if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u || (c3 & 0xC0u) != 0x80u) return false;
      if (c == 0xF0u && c1 < 0x90u) return false;
      if (c == 0xF4u && c1 > 0x8Fu) return false;
      i += 4u;
    } else {
      return false;
    }
  }
  return true;
}

PreparedDropinPack prepare_dropin_pack_from_inline_json(std::string_view json_text, const text::Tokenizer& tokenizer,
                                                        const DropinPackOptions& options) {
  const auto t0 = std::chrono::steady_clock::now();
  validate_strict_json_no_duplicates(json_text);
  const PackJson root = PackJson::parse(json_text);

  PreparedDropinPack out;
  out.source_type = "inline_ong";
  out.pack_id = "inline_ong";
  std::vector<std::int32_t> corpus_tokens;
  LedgerDraftCollector l2_collect{options.default_namespace, utc_now_iso(), static_cast<std::int64_t>(std::time(nullptr)),
                                  {}, 0};
  ingine::Sha256 pack_hasher;
  pack_hasher.update("INLINE_ONG:", 11);

  parse_ong_manifest_object(root, tokenizer, options, out, corpus_tokens, l2_collect, pack_hasher);

  out.pack_sha256 = ingine::sha256_hex(pack_hasher.finish());
  out.l2_quarantined_entries = l2_collect.quarantined;
  out.l2_has_entries = !l2_collect.entries.empty();
  out.l2_snapshot_json = l2_collect.build_snapshot_json(out.pack_sha256);
  build_l1_ring_and_probe(corpus_tokens, tokenizer.sha256(), options, out);
  out.index_elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return out;
}

PreparedDropinPack prepare_dropin_pack_from_path(const std::filesystem::path& path, const text::Tokenizer& tokenizer,
                                                 const DropinPackOptions& options) {
  const auto t0 = std::chrono::steady_clock::now();
  const std::string raw_str = path.string();
  if (has_path_traversal(raw_str)) {
    throw std::invalid_argument("FS-0075: pack path must not be empty or contain '..' traversal: '" + raw_str + "'");
  }

#ifndef _WIN32
  // Check every path prefix for intermediate symlink components (FS-0075).
  {
    std::filesystem::path acc;
    for (const auto& part : path) {
      if (part.empty() || part == ".") continue;
      acc /= part;
      if (acc == "/") continue;
      struct stat pst{};
      if (::lstat(acc.c_str(), &pst) == 0 && S_ISLNK(pst.st_mode)) {
        throw std::invalid_argument("FS-0075: pack path contains symlink component: '" + acc.string() + "'");
      }
    }
  }
  struct stat lst{};
  if (::lstat(raw_str.c_str(), &lst) != 0) {
    throw std::invalid_argument("dropin_pack: pack path does not exist: '" + raw_str + "'");
  }
  if (S_ISLNK(lst.st_mode)) {
    throw std::invalid_argument("FS-0075: pack root must not be a symlink: '" + raw_str + "'");
  }
  const bool is_dir = S_ISDIR(lst.st_mode);
  const bool is_reg = S_ISREG(lst.st_mode);
  if (!is_dir && !is_reg) {
    throw std::invalid_argument("FS-0075: pack root must be a regular file or directory (FIFO/socket/device forbidden): '" +
                                raw_str + "'");
  }
  if (is_reg && lst.st_nlink != 1) {
    throw std::invalid_argument("FS-0075: hardlinked pack file (st_nlink=" + std::to_string(lst.st_nlink) +
                                ") forbidden: '" + raw_str + "'");
  }
#else
  std::error_code ec;
  const auto st = std::filesystem::symlink_status(path, ec);
  if (ec || st.type() == std::filesystem::file_type::not_found) {
    throw std::invalid_argument("dropin_pack: pack path does not exist: '" + raw_str + "'");
  }
  if (st.type() == std::filesystem::file_type::symlink) {
    throw std::invalid_argument("FS-0075: pack root must not be a symlink: '" + raw_str + "'");
  }
  const bool is_dir = (st.type() == std::filesystem::file_type::directory);
  const bool is_reg = (st.type() == std::filesystem::file_type::regular);
  if (!is_dir && !is_reg) {
    throw std::invalid_argument("FS-0075: pack root must be a regular file or directory: '" + raw_str + "'");
  }
#endif

  PreparedDropinPack out;
  out.source_path = raw_str;
  out.pack_id = path.filename().string();
  if (out.pack_id.empty()) out.pack_id = "dropin_pack";

  std::vector<std::int32_t> corpus_tokens;
  LedgerDraftCollector l2_collect{options.default_namespace, utc_now_iso(), static_cast<std::int64_t>(std::time(nullptr)),
                                  {}, 0};
  ingine::Sha256 pack_hasher;

  if (is_dir) {
    out.source_type = "directory";
    pack_hasher.update("DIR:", 4);
    std::filesystem::path root_real = path;
#ifndef _WIN32
    char resolved[PATH_MAX];
    if (::realpath(raw_str.c_str(), resolved) == nullptr) {
      throw std::invalid_argument("FS-0075: failed to canonicalize pack directory: '" + raw_str + "'");
    }
    root_real = std::filesystem::path(resolved);
#endif
    walk_directory_contained(root_real, root_real, "", 0, tokenizer, options, out, corpus_tokens, l2_collect,
                             pack_hasher);
  } else {
    if (!is_ong_ext(raw_str)) {
      throw std::invalid_argument("dropin_pack: single-file --pack requires a .ong pack file: '" + raw_str + "'");
    }
    out.source_type = "ong_file";
    pack_hasher.update("ONG:", 4);
    std::string raw_bytes;
    std::uint64_t fsize = 0;
    const SafeReadStatus rs = read_contained_regular_file(path, options.max_ong_file_bytes, raw_bytes, fsize);
    if (rs == SafeReadStatus::Symlink) {
      throw std::invalid_argument("FS-0075: .ong pack must not be a symlink: '" + raw_str + "'");
    }
    if (rs == SafeReadStatus::Hardlink) {
      throw std::invalid_argument("FS-0075: .ong pack must not be hardlinked: '" + raw_str + "'");
    }
    if (rs == SafeReadStatus::SpecialFile) {
      throw std::invalid_argument("FS-0075: .ong pack must be a regular file: '" + raw_str + "'");
    }
    if (rs == SafeReadStatus::TooLarge) {
      throw std::invalid_argument("dropin_pack: .ong pack exceeds maximum allowed size");
    }
    if (rs != SafeReadStatus::Ok || raw_bytes.empty()) {
      throw std::invalid_argument("dropin_pack: failed to read .ong pack file: '" + raw_str + "'");
    }

    std::string_view manifest_view;
    if (raw_bytes.size() >= 8u && std::memcmp(raw_bytes.data(), kOng2Magic, 8u) == 0) {
      if (raw_bytes.size() < 44u) {
        throw std::invalid_argument("dropin_pack: truncated ONG2 binary header");
      }
      std::uint32_t manifest_len = 0;
      std::memcpy(&manifest_len, raw_bytes.data() + 8u, 4u);
      if (manifest_len == 0u || 44u + static_cast<std::size_t>(manifest_len) > raw_bytes.size()) {
        throw std::invalid_argument("dropin_pack: truncated ONG2 manifest payload");
      }
      manifest_view = std::string_view(raw_bytes.data() + 44u, manifest_len);
      const auto computed = ingine::sha256_bytes(manifest_view.data(), manifest_view.size());
      if (std::memcmp(computed.data(), raw_bytes.data() + 12u, 32u) != 0) {
        throw std::invalid_argument("dropin_pack: ONG2 manifest SHA-256 verification failed");
      }
      const std::size_t tail_off = 44u + static_cast<std::size_t>(manifest_len);
      if (tail_off < raw_bytes.size()) {
        if (tail_off + 4u > raw_bytes.size()) {
          throw std::invalid_argument("dropin_pack: truncated ONG2 trailing L3 overlay length");
        }
        std::uint32_t ple_len = 0;
        std::memcpy(&ple_len, raw_bytes.data() + tail_off, 4u);
        if (ple_len < 16u || tail_off + 4u + static_cast<std::size_t>(ple_len) != raw_bytes.size()) {
          throw std::invalid_argument("dropin_pack: invalid ONG2 trailing L3 overlay section size");
        }
        const auto* ple_ptr = reinterpret_cast<const std::uint8_t*>(raw_bytes.data() + tail_off + 4u);
        if (std::memcmp(ple_ptr, kPlovl01Magic, 8u) != 0) {
          throw std::invalid_argument("dropin_pack: invalid PLOVL01 magic in ONG2 trailing L3 section");
        }
        out.l3_present = true;
        out.l3_is_binary = true;
        out.l3_binary.assign(ple_ptr, ple_ptr + ple_len);
        pack_hasher.update("L3B:", 4);
        pack_hasher.update(out.l3_binary.data(), out.l3_binary.size());
      }
    } else {
      if (!is_valid_utf8_text(raw_bytes)) {
        throw std::invalid_argument("dropin_pack: .ong file is neither valid ONG2 binary nor valid UTF-8 JSON");
      }
      manifest_view = raw_bytes;
    }

    validate_strict_json_no_duplicates(manifest_view);
    const PackJson root = PackJson::parse(manifest_view);
    parse_ong_manifest_object(root, tokenizer, options, out, corpus_tokens, l2_collect, pack_hasher);
  }

  out.pack_sha256 = ingine::sha256_hex(pack_hasher.finish());
  out.l2_quarantined_entries = l2_collect.quarantined;
  out.l2_has_entries = !l2_collect.entries.empty();
  out.l2_snapshot_json = l2_collect.build_snapshot_json(out.pack_sha256);
  build_l1_ring_and_probe(corpus_tokens, tokenizer.sha256(), options, out);
  out.index_elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return out;
}

PackJson pack_runtime_status_json(const PackRuntimeStatus& st) {
  PackJson decs = PackJson::array();
  for (const auto& d : st.voi.decisions) {
    decs.push_back(PackJson{{"path", d.path},
                            {"tier", to_string(d.tier)},
                            {"reason", d.reason},
                            {"bytes", d.bytes}});
  }
  return PackJson{
      {"loaded", st.loaded},
      {"generation", st.generation},
      {"source_type", st.source_type},
      {"source_path", st.source_path},
      {"pack_id", st.pack_id},
      {"pack_sha256", st.pack_sha256},
      {"fs0075_enforced", st.fs0075_enforced},
      {"indexed_files", st.indexed_files},
      {"indexed_bytes", st.indexed_bytes},
      {"indexed_snippets", st.indexed_snippets},
      {"index_elapsed_ms", st.index_elapsed_ms},
      {"voi_ingress",
       {{"green", st.voi.green},
        {"yellow", st.voi.yellow},
        {"red", st.voi.red},
        {"total_seen", st.voi.total_seen},
        {"green_bytes", st.voi.green_bytes},
        {"yellow_bytes", st.voi.yellow_bytes},
        {"red_reasons",
         {{"symlink", st.voi.red_symlinks},
          {"hardlink", st.voi.red_hardlinks},
          {"special_file", st.voi.red_special_files},
          {"traversal", st.voi.red_traversal},
          {"ignored_dir", st.voi.red_ignored_dirs},
          {"binary", st.voi.red_binaries},
          {"secret", st.voi.red_secrets},
          {"quarantine_injection", st.voi.red_quarantine_injection},
          {"too_large_hard_cap", st.voi.red_too_large_hard_cap}}},
        {"yellow_reasons",
         {{"oversized", st.voi.yellow_oversized},
          {"high_repetition", st.voi.yellow_high_repetition},
          {"ambiguous", st.voi.yellow_ambiguous}}},
        {"decisions", std::move(decs)}}},
      {"ladder",
       {{"l1_ngram_ring",
         {{"active", st.l1_active},
          {"tokens", st.l1_tokens},
          {"entries", st.l1_entries},
          {"min_n", st.l1_min_n},
          {"max_n", st.l1_max_n},
          {"tokenizer_sha256", st.l1_tokenizer_sha256},
          {"probe_lookup_ns", st.l1_probe_lookup_ns},
          {"probe_hit", st.l1_probe_hit}}},
        {"l2_verified_ledger",
         {{"active", st.l2_active},
          {"owned_by_pack", st.l2_owned_by_pack},
          {"entries", st.l2_entries},
          {"var_entries", st.l2_var_entries},
          {"fact_prose_entries", st.l2_fact_prose_entries},
          {"ngram_aliases", st.l2_ngram_aliases},
          {"quarantined", st.l2_quarantined},
          {"sqlite_wal_loaded", st.l2_sqlite_wal_loaded},
          {"chain_verified", st.l2_chain_verified},
          {"ledger_sha256", st.l2_ledger_sha256},
          {"journal_head_hash", st.l2_journal_head_hash}}},
        {"l3_ple_overlay",
         {{"status", st.l3_status},
          {"active", st.l3_active},
          {"owned_by_pack", st.l3_owned_by_pack},
          {"supported_by_backend", st.l3_supported_by_backend},
          {"entry_count", st.l3_entry_count},
          {"overlay_bytes", st.l3_overlay_bytes}}}}},
  };
}

}  // namespace ingine::serve
