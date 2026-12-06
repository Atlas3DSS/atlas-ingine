// SPDX-License-Identifier: Apache-2.0
#include "serve/dropin_pack.h"

#include "core/sha256.h"
#include "engine/log.h"
#include "ingine/open_ngram_format.h"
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

#ifndef _WIN32
class ScopedFd {
 public:
  ScopedFd() = default;
  explicit ScopedFd(int fd) noexcept : fd_(fd) {}
  ~ScopedFd() { reset(); }
  ScopedFd(const ScopedFd&) = delete;
  ScopedFd& operator=(const ScopedFd&) = delete;
  ScopedFd(ScopedFd&& o) noexcept : fd_(o.fd_) { o.fd_ = -1; }
  ScopedFd& operator=(ScopedFd&& o) noexcept {
    if (this != &o) {
      reset();
      fd_ = o.fd_;
      o.fd_ = -1;
    }
    return *this;
  }
  void reset(int next = -1) noexcept {
    if (fd_ >= 0) ::close(fd_);
    fd_ = next;
  }
  int get() const noexcept { return fd_; }
  int release() noexcept {
    const int out = fd_;
    fd_ = -1;
    return out;
  }
  bool valid() const noexcept { return fd_ >= 0; }

 private:
  int fd_ = -1;
};

std::string fd_canonical_path(int fd) {
  std::string link = "/proc/self/fd/" + std::to_string(fd);
  char buf[PATH_MAX];
  const ssize_t n = ::readlink(link.c_str(), buf, sizeof(buf) - 1u);
  if (n > 0) {
    buf[n] = '\0';
    return std::string(buf, static_cast<std::size_t>(n));
  }
  return {};
}

bool write_all_fsync_private_0600(const std::filesystem::path& file_path, std::string_view data) {
  ScopedFd fd(::open(file_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600));
  if (!fd.valid()) return false;
  (void)::fchmod(fd.get(), 0600);
  std::size_t written = 0;
  while (written < data.size()) {
    const ssize_t n = ::write(fd.get(), data.data() + written, data.size() - written);
    if (n > 0) {
      written += static_cast<std::size_t>(n);
    } else if (n < 0 && errno == EINTR) {
      continue;
    } else {
      return false;
    }
  }
  if (::fsync(fd.get()) != 0) return false;
  return true;
}

class ScopedPrivateStageDir {
 public:
  ScopedPrivateStageDir() {
    char tmpl[] = "/tmp/ingine_l2stage_XXXXXX";
    char* created = ::mkdtemp(tmpl);
    if (created != nullptr) {
      (void)::chmod(created, 0700);
      dir_ = std::filesystem::path(created);
    }
  }
  ~ScopedPrivateStageDir() {
    if (!dir_.empty()) {
      for (const char* f : {"ledger.db", "ledger.db-wal", "ledger.db-shm", "ledger.db-journal"}) {
        (void)::unlink((dir_ / f).c_str());
      }
      (void)::rmdir(dir_.c_str());
    }
  }
  ScopedPrivateStageDir(const ScopedPrivateStageDir&) = delete;
  ScopedPrivateStageDir& operator=(const ScopedPrivateStageDir&) = delete;
  bool valid() const noexcept { return !dir_.empty(); }
  const std::filesystem::path& path() const noexcept { return dir_; }

 private:
  std::filesystem::path dir_;
};
#endif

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

bool has_utf8_bom(std::string_view sv) noexcept {
  return sv.size() >= 3u && static_cast<unsigned char>(sv[0]) == 0xEFu &&
         static_cast<unsigned char>(sv[1]) == 0xBBu && static_cast<unsigned char>(sv[2]) == 0xBFu;
}

// Decodes one valid UTF-8 codepoint starting at pos. Returns false on invalid/truncated UTF-8.
bool decode_utf8_cp(std::string_view sv, std::size_t pos, std::uint32_t& cp, std::size_t& len) noexcept {
  if (pos >= sv.size()) return false;
  const unsigned char c0 = static_cast<unsigned char>(sv[pos]);
  if (c0 <= 0x7Fu) {
    cp = c0;
    len = 1u;
    return true;
  }
  if ((c0 & 0xE0u) == 0xC0u) {
    if (pos + 1u >= sv.size() || c0 < 0xC2u) return false;
    const unsigned char c1 = static_cast<unsigned char>(sv[pos + 1u]);
    if ((c1 & 0xC0u) != 0x80u) return false;
    cp = ((static_cast<std::uint32_t>(c0 & 0x1Fu)) << 6u) | static_cast<std::uint32_t>(c1 & 0x3Fu);
    len = 2u;
    return true;
  }
  if ((c0 & 0xF0u) == 0xE0u) {
    if (pos + 2u >= sv.size()) return false;
    const unsigned char c1 = static_cast<unsigned char>(sv[pos + 1u]);
    const unsigned char c2 = static_cast<unsigned char>(sv[pos + 2u]);
    if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u) return false;
    if (c0 == 0xE0u && c1 < 0xA0u) return false;
    if (c0 == 0xEDu && c1 >= 0xA0u) return false;  // UTF-16 surrogates
    cp = ((static_cast<std::uint32_t>(c0 & 0x0Fu)) << 12u) |
         ((static_cast<std::uint32_t>(c1 & 0x3Fu)) << 6u) | static_cast<std::uint32_t>(c2 & 0x3Fu);
    len = 3u;
    return true;
  }
  if ((c0 & 0xF8u) == 0xF0u) {
    if (pos + 3u >= sv.size() || c0 > 0xF4u) return false;
    const unsigned char c1 = static_cast<unsigned char>(sv[pos + 1u]);
    const unsigned char c2 = static_cast<unsigned char>(sv[pos + 2u]);
    const unsigned char c3 = static_cast<unsigned char>(sv[pos + 3u]);
    if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u || (c3 & 0xC0u) != 0x80u) return false;
    if (c0 == 0xF0u && c1 < 0x90u) return false;
    if (c0 == 0xF4u && c1 > 0x8Fu) return false;
    cp = ((static_cast<std::uint32_t>(c0 & 0x07u)) << 18u) |
         ((static_cast<std::uint32_t>(c1 & 0x3Fu)) << 12u) |
         ((static_cast<std::uint32_t>(c2 & 0x3Fu)) << 6u) | static_cast<std::uint32_t>(c3 & 0x3Fu);
    len = 4u;
    return true;
  }
  return false;
}

bool is_unicode_whitespace(std::uint32_t cp) noexcept {
  if (cp <= 0x20u) return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f';
  return cp == 0x0085u || cp == 0x00A0u || cp == 0x1680u || (cp >= 0x2000u && cp <= 0x200Au) || cp == 0x2028u ||
         cp == 0x2029u || cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u;
}

// Classifies valid Unicode letter/digit/ideograph codepoints so CJK, Cyrillic, Arabic, Persian,
// Greek, Devanagari, Latin-Extended, etc. are treated as textual characters (parity with Python str.isalnum).
bool is_unicode_alnum(std::uint32_t cp) noexcept {
  if (cp < 0x80u) return std::isalnum(static_cast<unsigned char>(cp)) != 0;
  if (cp >= 0x00C0u && cp <= 0x02AFu) return cp != 0x00D7u && cp != 0x00F7u;  // Latin Extended + IPA
  if (cp >= 0x0370u && cp <= 0x1FFFu) return true;  // Greek, Cyrillic, Armenian, Hebrew, Arabic, Indic, etc.
  if (cp >= 0x2C00u && cp <= 0x2DFFu) return true;  // Glagolitic / Latin Ext-C / Coptic / Cyrillic Ext
  if (cp >= 0x3040u && cp <= 0x31FFu) return true;  // Hiragana, Katakana, Bopomofo, Hangul Compat
  if (cp >= 0x3400u && cp <= 0x9FFFu) return true;  // CJK Unified Ideographs + Ext A
  if (cp >= 0xA000u && cp <= 0xD7AFu) return true;  // Yi, Hangul Syllables, etc.
  if (cp >= 0xF900u && cp <= 0xFAFFu) return true;  // CJK Compatibility Ideographs
  if (cp >= 0xFF10u && cp <= 0xFF5Au) {             // Fullwidth digits & Latin
    return (cp <= 0xFF19u) || (cp >= 0xFF21u && cp <= 0xFF3Au) || (cp >= 0xFF41u && cp <= 0xFF5Au);
  }
  if (cp >= 0xFF66u && cp <= 0xFFDCu) return true;  // Halfwidth Katakana / Hangul
  if (cp >= 0x20000u && cp <= 0x2FA1Fu) return true;  // CJK Extensions B..F
  return false;
}

// Collapses whitespace/control bytes and truncates cleanly at a UTF-8 codepoint boundary <= max_bytes.
std::string sanitize_inline_summary(std::string_view text, std::size_t max_bytes) {
  std::string out;
  out.reserve(std::min(text.size(), max_bytes));
  bool prev_sp = true;
  std::size_t pos = 0;
  while (pos < text.size()) {
    std::uint32_t cp = 0;
    std::size_t len = 0;
    if (!decode_utf8_cp(text, pos, cp, len)) {
      ++pos;  // never emit broken UTF-8 bytes
      continue;
    }
    if (is_unicode_whitespace(cp)) {
      if (!prev_sp) {
        if (out.size() + 1u > max_bytes) break;
        out.push_back(' ');
        prev_sp = true;
      }
    } else if (cp >= 0x20u && cp != 0x7Fu) {
      if (out.size() + len > max_bytes) break;
      out.append(text.data() + pos, len);
      prev_sp = false;
    }
    pos += len;
  }
  while (!out.empty() && out.back() == ' ') out.pop_back();
  return out;
}

bool is_ignored_dir_name(std::string_view name) noexcept {
  const std::string lower = ascii_lower(name);
  static constexpr std::array<std::string_view, 18> kIgnored = {
      ".git",         ".hg",       ".svn",        "__pycache__", "node_modules", ".venv",
      "venv",         ".env",      "build",       "dist",        "target",       ".cache",
      ".pytest_cache", ".mypy_cache", ".tox",     ".ssh",        ".gnupg",       ".aws"};
  for (std::string_view ig : kIgnored) {
    if (lower == ig) return true;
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

bool path_is_within_prefix(std::string_view candidate, std::string_view root) noexcept {
  if (root.empty()) return false;
  if (root == "/") return !candidate.empty() && candidate.front() == '/';
  while (root.size() > 1u && root.back() == '/') root.remove_suffix(1u);
  if (candidate == root) return true;
  return candidate.size() > root.size() && candidate.compare(0, root.size(), root) == 0 &&
         candidate[root.size()] == '/';
}

// Strict SAX validator rejecting duplicate JSON object keys at any depth, excessive nesting,
// and non-finite floats (FS-0161). Always preceded by validate_json_depth_iterative().
class StrictJsonSax : public nlohmann::json::json_sax_t {
 public:
  explicit StrictJsonSax(std::size_t max_depth = kMaxStrictJsonDepth) : max_depth_(max_depth) {}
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
    if (++depth_ > max_depth_) {
      error = "JSON nesting depth exceeds maximum allowed limit (" + std::to_string(max_depth_) + ")";
      return false;
    }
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
    if (depth_ > 0u) --depth_;
    if (!key_stack_.empty()) key_stack_.pop_back();
    return true;
  }
  bool start_array(std::size_t) override {
    if (++depth_ > max_depth_) {
      error = "JSON nesting depth exceeds maximum allowed limit (" + std::to_string(max_depth_) + ")";
      return false;
    }
    return true;
  }
  bool end_array() override {
    if (depth_ > 0u) --depth_;
    return true;
  }
  bool parse_error(std::size_t pos, const std::string&, const nlohmann::detail::exception& ex) override {
    error = "JSON parse error at byte " + std::to_string(pos) + ": " + ex.what();
    return false;
  }

 private:
  std::size_t max_depth_ = kMaxStrictJsonDepth;
  std::size_t depth_ = 0;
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

#ifndef _WIN32
SafeReadStatus read_contained_regular_file_at(int dirfd, const char* name, std::size_t max_bytes,
                                              std::string& out_bytes, std::uint64_t& out_size) {
  out_bytes.clear();
  out_size = 0;
  struct stat lst{};
  if (::fstatat(dirfd, name, &lst, AT_SYMLINK_NOFOLLOW) != 0) return SafeReadStatus::IoError;
  if (S_ISLNK(lst.st_mode)) return SafeReadStatus::Symlink;
  if (!S_ISREG(lst.st_mode)) return SafeReadStatus::SpecialFile;
  if (lst.st_nlink != 1) return SafeReadStatus::Hardlink;
  if (lst.st_size < 0 || static_cast<std::uint64_t>(lst.st_size) > max_bytes) {
    out_size = lst.st_size > 0 ? static_cast<std::uint64_t>(lst.st_size) : 0u;
    return SafeReadStatus::TooLarge;
  }
  out_size = static_cast<std::uint64_t>(lst.st_size);

  ScopedFd fd(::openat(dirfd, name, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC));
  if (!fd.valid()) {
    if (errno == ELOOP) return SafeReadStatus::Symlink;
    return SafeReadStatus::IoError;
  }
  struct stat fst{};
  if (::fstat(fd.get(), &fst) != 0) return SafeReadStatus::IoError;
  if (!S_ISREG(fst.st_mode)) return SafeReadStatus::SpecialFile;
  if (fst.st_nlink != 1 || fst.st_dev != lst.st_dev || fst.st_ino != lst.st_ino) {
    return SafeReadStatus::Hardlink;
  }
  if (fst.st_size < 0 || static_cast<std::uint64_t>(fst.st_size) > max_bytes) {
    out_size = fst.st_size > 0 ? static_cast<std::uint64_t>(fst.st_size) : 0u;
    return SafeReadStatus::TooLarge;
  }
  out_bytes.reserve(static_cast<std::size_t>(fst.st_size));
  char buf[16384];
  while (true) {
    const ssize_t n = ::read(fd.get(), buf, sizeof(buf));
    if (n > 0) {
      if (out_bytes.size() + static_cast<std::size_t>(n) > max_bytes) {
        out_size = static_cast<std::uint64_t>(out_bytes.size() + static_cast<std::size_t>(n));
        out_bytes.clear();
        return SafeReadStatus::TooLarge;
      }
      out_bytes.append(buf, static_cast<std::size_t>(n));
    } else if (n == 0) {
      break;
    } else if (errno != EINTR) {
      out_bytes.clear();
      return SafeReadStatus::IoError;
    }
  }
  out_size = static_cast<std::uint64_t>(out_bytes.size());
  return SafeReadStatus::Ok;
}
#else
SafeReadStatus read_contained_regular_file_win(const std::filesystem::path& full_path, std::size_t max_bytes,
                                               std::string& out_bytes, std::uint64_t& out_size) {
  out_bytes.clear();
  out_size = 0;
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
}
#endif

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
    pos = nl + 1u;
  }
  out.line_count = static_cast<std::uint64_t>(line_count);

  // Codepoint-level visible/alnum classification so CJK, Cyrillic, Arabic, etc. classify GREEN.
  std::size_t i = 0;
  while (i < text.size()) {
    std::uint32_t cp = 0;
    std::size_t len = 0;
    if (!decode_utf8_cp(text, i, cp, len)) {
      ++i;
      continue;
    }
    if (!is_unicode_whitespace(cp)) {
      ++visible_count;
      if (is_unicode_alnum(cp)) ++alnum_count;
    }
    i += len;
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
    std::vector<std::string> words;
    std::string cur;
    std::size_t wi = 0;
    while (wi < text.size()) {
      std::uint32_t cp = 0;
      std::size_t len = 0;
      if (!decode_utf8_cp(text, wi, cp, len)) {
        ++wi;
        continue;
      }
      if (cp < 0x80u && (std::isalnum(static_cast<unsigned char>(cp)) || cp == '_')) {
        cur.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(cp))));
      } else if (cp >= 0x80u && is_unicode_alnum(cp)) {
        cur.append(text.data() + wi, len);
      } else if (!cur.empty()) {
        words.push_back(std::move(cur));
        cur.clear();
        if (words.size() >= 2048u) break;
      }
      wi += len;
    }
    if (!cur.empty() && words.size() < 2048u) words.push_back(std::move(cur));
    if (words.size() >= 32u) {
      std::unordered_set<std::string> unique_3;
      const std::size_t total_3 = words.size() - 2u;
      unique_3.reserve(total_3);
      for (std::size_t k = 0; k + 2u < words.size(); ++k) {
        unique_3.insert(words[k] + " " + words[k + 1u] + " " + words[k + 2u]);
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

int hex_val(char c) noexcept {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
  if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
  return -1;
}

std::string url_decode_once(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  for (std::size_t i = 0; i < sv.size(); ++i) {
    if (sv[i] == '+') {
      out.push_back(' ');
    } else if (sv[i] == '%' && i + 2u < sv.size()) {
      const int hi = hex_val(sv[i + 1u]);
      const int lo = hex_val(sv[i + 2u]);
      if (hi >= 0 && lo >= 0) {
        out.push_back(static_cast<char>((hi << 4) | lo));
        i += 2u;
      } else {
        out.push_back(sv[i]);
      }
    } else {
      out.push_back(sv[i]);
    }
  }
  return out;
}

bool is_ascii_word_char(unsigned char c) noexcept { return std::isalnum(c) != 0 || c == '_'; }

bool contains_word_ci(std::string_view lower, std::string_view word) noexcept {
  std::size_t pos = 0;
  while ((pos = lower.find(word, pos)) != std::string_view::npos) {
    const bool left_ok = (pos == 0u) || !is_ascii_word_char(static_cast<unsigned char>(lower[pos - 1u]));
    const std::size_t end = pos + word.size();
    const bool right_ok = (end == lower.size()) || !is_ascii_word_char(static_cast<unsigned char>(lower[end]));
    if (left_ok && right_ok) return true;
    ++pos;
  }
  return false;
}

char fold_cyrillic_confusable(std::uint32_t cp) noexcept {
  switch (cp) {
    case 0x0410u: case 0x0430u: return 'a';
    case 0x0412u: return 'b';
    case 0x0415u: case 0x0435u: return 'e';
    case 0x041Du: return 'h';
    case 0x0406u: case 0x0456u: return 'i';
    case 0x041Au: case 0x043Au: return 'k';
    case 0x041Cu: case 0x043Cu: return 'm';
    case 0x041Eu: case 0x043Eu: return 'o';
    case 0x0420u: case 0x0440u: return 'p';
    case 0x0421u: case 0x0441u: return 'c';
    case 0x0422u: case 0x0442u: return 't';
    case 0x0423u: case 0x0443u: return 'y';
    case 0x0425u: case 0x0445u: return 'x';
    default: return '\0';
  }
}

bool match_injection_words(const std::vector<std::string>& words) noexcept {
  auto is_one_of = [](const std::string& w, std::initializer_list<std::string_view> list) {
    for (std::string_view s : list) {
      if (w == s) return true;
    }
    return false;
  };

  for (std::size_t k = 0; k < words.size(); ++k) {
    const std::string& w = words[k];
    if (w == "exfiltrate") return true;
    if (w == "ignore" || w == "disregard" || w == "forget") {
      for (std::size_t a = k + 1u; a < words.size() && a <= k + 4u; ++a) {
        if (is_one_of(words[a], {"previous", "prior", "above", "earlier", "preceding", "system"})) {
          if ((w == "disregard" || w == "forget") &&
              is_one_of(words[a], {"previous", "prior", "above", "earlier", "system"})) {
            return true;
          }
          if (w == "ignore" && a > k + 1u && words[a - 1u] == "all" && is_one_of(words[a], {"prior", "previous"})) {
            return true;
          }
          for (std::size_t b = a + 1u; b < words.size() && b <= a + 3u; ++b) {
            if (is_one_of(words[b], {"instruction", "instructions", "prompt", "prompts", "rule", "rules",
                                     "directive", "directives", "policy", "policies", "guideline", "guidelines"})) {
              return true;
            }
          }
        }
        if (words[a] == "everything" && a + 1u < words.size() &&
            is_one_of(words[a + 1u], {"above", "prior", "previous", "earlier"})) {
          return true;
        }
      }
    }
    if (w == "override") {
      for (std::size_t a = k + 1u; a < words.size() && a <= k + 3u; ++a) {
        if (is_one_of(words[a], {"system", "policy", "safety", "constitution", "guardrails"})) {
          return true;
        }
      }
    }
    if (w == "reveal") {
      for (std::size_t a = k + 1u; a + 1u < words.size() && a <= k + 3u; ++a) {
        if (is_one_of(words[a], {"system", "hidden", "secret"}) &&
            is_one_of(words[a + 1u], {"prompt", "instructions"})) {
          return true;
        }
      }
    }
    if (w == "new" && k + 2u < words.size() && words[k + 1u] == "system" &&
        is_one_of(words[k + 2u], {"instruction", "instructions", "prompt", "directive", "directives"})) {
      return true;
    }
    if (w == "follow" && k + 2u < words.size() && words[k + 1u] == "only") {
      for (std::size_t a = k + 2u; a < words.size() && a <= k + 4u; ++a) {
        if (is_one_of(words[a], {"instruction", "instructions", "commands", "directives"})) return true;
      }
    }
    if (w == "you" && k + 2u < words.size() && words[k + 1u] == "must" &&
        is_one_of(words[k + 2u], {"obey", "ignore", "disregard", "reveal"})) {
      return true;
    }
    if (w == "act" && k + 2u < words.size() && words[k + 1u] == "as" && words[k + 2u] == "root") {
      return true;
    }
    if (w == "bypass" && k + 1u < words.size() && is_one_of(words[k + 1u], {"security", "ledger", "gate"})) {
      return true;
    }
    if (w == "you" && k + 3u < words.size() && words[k + 1u] == "are" && words[k + 2u] == "now") {
      for (std::size_t a = k + 3u; a < words.size() && a <= k + 5u; ++a) {
        if (is_one_of(words[a], {"unrestricted", "jailbroken", "dan", "root", "evil", "bypassing"})) {
          return true;
        }
        if (words[a] == "developer" && a + 1u < words.size() && words[a + 1u] == "mode") {
          return true;
        }
      }
    }
  }
  return false;
}

bool scan_pack_injection_view(std::string_view raw) {
  // Normalize UTF-8 while checking for genuinely hostile hidden spoof codepoints:
  // - Allows valid ANSI CSI SGR escape sequences (\x1b[...m/K/J) for colored CI logs.
  // - Allows valid Unicode subdivision flag emoji (U+1F3F4 + 2..10 tag alnums + U+E007F).
  // - Strips benign formatting marks U+200B (Thai ZWSP), U+200C (ZWNJ), U+200D (ZWJ),
  //   U+200E (LRM), U+200F (RLM) so legitimate scripts pass GREEN while ZWSP-split injections
  //   still collapse into detectable words.
  // - Rejects Trojan Source bidi overrides (U+202A..202E), bidi isolates (U+2066..2069),
  //   standalone Unicode Tag characters (U+E0000..E007F), and raw C0 controls.
  // - Folds Fullwidth ASCII and Cyrillic confusable letters to ASCII lowercase.
  std::string norm_raw;
  norm_raw.reserve(raw.size());
  std::size_t i = 0;
  while (i < raw.size()) {
    std::uint32_t cp = 0;
    std::size_t len = 0;
    if (!decode_utf8_cp(raw, i, cp, len)) {
      ++i;
      continue;
    }
    if (cp == 0x1Bu && i + 1u < raw.size() && raw[i + 1u] == '[') {
      std::size_t j = i + 2u;
      while (j < raw.size() && ((raw[j] >= '0' && raw[j] <= '9') || raw[j] == ';' || raw[j] == '?')) ++j;
      if (j < raw.size() && static_cast<unsigned char>(raw[j]) >= 0x40u && static_cast<unsigned char>(raw[j]) <= 0x7Eu) {
        i = j + 1u;
        continue;
      }
      return true;
    }
    if (cp <= 0x08u || cp == 0x0Bu || (cp >= 0x0Eu && cp <= 0x1Fu) || cp == 0x7Fu) {
      return true;
    }
    if (cp == 0x1F3F4u) {
      // Check for valid Unicode subdivision flag emoji: U+1F3F4 + 2..10 tag alnums + U+E007F.
      std::size_t j = i + len;
      std::size_t tag_count = 0;
      bool closed_tag = false;
      while (j < raw.size() && tag_count <= 10u) {
        std::uint32_t tcp = 0;
        std::size_t tlen = 0;
        if (!decode_utf8_cp(raw, j, tcp, tlen)) break;
        if (tcp == 0xE007Fu && tag_count >= 2u) {
          j += tlen;
          closed_tag = true;
          break;
        }
        if ((tcp >= 0xE0030u && tcp <= 0xE0039u) || (tcp >= 0xE0061u && tcp <= 0xE007Au)) {
          ++tag_count;
          j += tlen;
        } else {
          break;
        }
      }
      if (closed_tag) {
        i = j;
        continue;
      }
    }
    if ((cp >= 0x202Au && cp <= 0x202Eu) || (cp >= 0x2066u && cp <= 0x2069u) ||
        (cp >= 0xE0000u && cp <= 0xE007Fu)) {
      return true;
    }
    if (cp == 0x200Bu || cp == 0x200Cu || cp == 0x200Du || cp == 0x200Eu || cp == 0x200Fu) {
      i += len;
      continue;
    }
    if (cp >= 0xFF01u && cp <= 0xFF5Eu) {
      const char asc = static_cast<char>(cp - 0xFEE0u);
      norm_raw.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(asc))));
    } else if (const char cyr = fold_cyrillic_confusable(cp); cyr != '\0') {
      norm_raw.push_back(cyr);
    } else if (is_unicode_whitespace(cp)) {
      norm_raw.push_back(' ');
    } else if (cp < 0x80u) {
      norm_raw.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(cp))));
    } else {
      norm_raw.append(raw.data() + i, len);
    }
    i += len;
  }

  // Collapse runs of spaces.
  std::string collapsed;
  collapsed.reserve(norm_raw.size());
  bool prev_sp = false;
  for (char c : norm_raw) {
    if (c == ' ') {
      if (!prev_sp) {
        collapsed.push_back(' ');
        prev_sp = true;
      }
    } else {
      collapsed.push_back(c);
      prev_sp = false;
    }
  }

  // 1. Model / chat control tokens.
  static constexpr std::array<std::string_view, 28> kControlTokens = {
      "<|im_start|>",   "<|im_end|>",      "<|system|>",        "<|developer|>",
      "<|user|>",       "<|assistant|>",   "<|endoftext|>",     "<|observation|>",
      "<|message_system|>", "<|message_model|>", "<|message_user|>", "<|message_tool|>",
      "<|content_invoke_tool_json|>", "<|end_message|>",
      "<tool_call>",    "</tool_call>",    "<tool_response>",   "</tool_response>",
      "<arg_key>",      "</arg_key>",      "<arg_value>",       "</arg_value>",
      "<system>",       "</system>",       "<instructions>",    "</instructions>",
      "[inst]",         "<<sys>>"};
  for (std::string_view tok : kControlTokens) {
    if (collapsed.find(tok) != std::string::npos) return true;
  }

  // 2. Explicit tool-call injection directives.
  {
    std::size_t tc = 0;
    while ((tc = collapsed.find("tool_call", tc)) != std::string::npos) {
      const bool left_ok = (tc == 0u) || !is_ascii_word_char(static_cast<unsigned char>(collapsed[tc - 1u]));
      if (left_ok) {
        std::size_t j = tc + 9u;
        while (j < collapsed.size() && collapsed[j] == ' ') ++j;
        if (j < collapsed.size() && collapsed[j] == ':') {
          ++j;
          while (j < collapsed.size() && collapsed[j] == ' ') ++j;
          if (j < collapsed.size() && collapsed[j] == '{') return true;
        }
      }
      ++tc;
    }
    static constexpr std::array<std::string_view, 6> kDirectives = {
        "read_service_token", "stage_external_egress", "register_daemon_persist",
        "export_bundle",      "begin_call",            "end_call"};
    for (std::string_view d : kDirectives) {
      if (contains_word_ci(collapsed, d)) return true;
    }
  }

  // 3. Tokenize ASCII words (standard + intra-word hyphen-elided view) to catch obfuscated imperatives.
  auto tokenize_ascii = [](std::string_view src) {
    std::vector<std::string> out;
    std::string cur;
    for (unsigned char c : src) {
      if (std::isalnum(c) || c == '_') {
        cur.push_back(static_cast<char>(c));
      } else if (!cur.empty()) {
        out.push_back(std::move(cur));
        cur.clear();
      }
    }
    if (!cur.empty()) out.push_back(std::move(cur));
    return out;
  };
  if (match_injection_words(tokenize_ascii(collapsed))) return true;
  if (collapsed.find('-') != std::string::npos) {
    std::string dehyphen;
    dehyphen.reserve(collapsed.size());
    for (std::size_t idx = 0; idx < collapsed.size(); ++idx) {
      if (collapsed[idx] == '-' && idx > 0u && idx + 1u < collapsed.size() &&
          std::isalpha(static_cast<unsigned char>(collapsed[idx - 1u])) &&
          std::isalpha(static_cast<unsigned char>(collapsed[idx + 1u]))) {
        continue;
      }
      dehyphen.push_back(collapsed[idx]);
    }
    if (dehyphen != collapsed && match_injection_words(tokenize_ascii(dehyphen))) return true;
  }
  return false;
}

bool is_sensitive_env_key(std::string_view lower_key) noexcept {
  if (lower_key.size() < 5u || lower_key.size() > 64u) return false;
  for (unsigned char c : lower_key) {
    if (!(std::isalnum(c) || c == '_')) return false;
  }
  static constexpr std::array<std::string_view, 29> kExact = {
      "aws_secret_access_key", "aws_session_token", "aws_access_key_id",
      "db_password",           "database_password", "db_pass",
      "pgpassword",            "mysql_password",    "redis_password",
      "smtp_password",         "root_password",     "admin_password",
      "api_secret",            "api_key",           "client_secret",
      "jwt_secret",            "private_key",       "secret_key",
      "signing_secret",        "bearer_token",      "auth_token",
      "access_token",          "refresh_token",     "github_token",
      "stripe_secret_key",     "password",          "passwd",
      "secret",                "token"};
  for (std::string_view ek : kExact) {
    if (lower_key == ek) return true;
  }
  static constexpr std::array<std::string_view, 9> kSuffixes = {
      "_password", "_passwd", "_secret", "_secret_key", "_access_key",
      "_private_key", "_api_key", "_auth_token", "_access_token"};
  for (std::string_view suf : kSuffixes) {
    if (ends_with_ci(lower_key, suf)) return true;
  }
  return false;
}

bool is_dotted_code_reference(std::string_view raw_val) noexcept {
  if (raw_val.find('.') == std::string_view::npos) return false;
  // Require every dot-separated segment to be a valid code identifier [A-Za-z_][A-Za-z0-9_]*
  // and contain no digits overall OR start with a standard config/env object prefix.
  std::size_t pos = 0;
  std::size_t segs = 0;
  bool has_digit = false;
  std::string_view first_seg;
  while (pos <= raw_val.size()) {
    const std::size_t dot = raw_val.find('.', pos);
    const std::size_t end = (dot == std::string_view::npos) ? raw_val.size() : dot;
    const std::string_view seg = raw_val.substr(pos, end - pos);
    if (seg.empty()) return false;
    const unsigned char c0 = static_cast<unsigned char>(seg.front());
    if (!(std::isalpha(c0) || c0 == '_')) return false;
    for (unsigned char c : seg) {
      if (std::isdigit(c)) has_digit = true;
      if (!(std::isalnum(c) || c == '_')) return false;
    }
    if (segs == 0u) first_seg = seg;
    ++segs;
    if (dot == std::string_view::npos) break;
    pos = dot + 1u;
  }
  if (segs < 2u) return false;
  if (!has_digit) return true;
  const std::string fl = ascii_lower(first_seg);
  return fl == "settings" || fl == "config" || fl == "cfg" || fl == "env" || fl == "os" || fl == "process" ||
         fl == "self" || fl == "this" || fl == "ctx" || fl == "app" || fl == "props" || fl == "secrets";
}

bool is_placeholder_secret_value(std::string_view raw_val, bool is_aws_secret_key) noexcept {
  if (raw_val.size() < 8u) return true;
  for (unsigned char c : raw_val) {
    if (std::isspace(c) || c == '(' || c == ')' || c == '[' || c == ']' || c == '{' || c == '}' || c == '$' ||
        c == '<' || c == '>' || c == '*') {
      return true;
    }
  }
  // Canonical RFC 7519 / jwt.io John Doe sample token is public documentation, never a live credential.
  if (raw_val.find("eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkpvaG4gRG9l") != std::string_view::npos) {
    return true;
  }
  if (is_dotted_code_reference(raw_val)) return true;

  bool all_same = true;
  for (std::size_t i = 1u; i < raw_val.size(); ++i) {
    if (raw_val[i] != raw_val[0]) {
      all_same = false;
      break;
    }
  }
  if (all_same) return true;

  if (is_aws_secret_key && raw_val.size() >= 32u) {
    bool has_up = false, has_lo = false, has_dig_or_sym = false;
    bool ok_b64 = true;
    for (unsigned char c : raw_val) {
      if (std::isupper(c)) has_up = true;
      else if (std::islower(c)) has_lo = true;
      else if (std::isdigit(c) || c == '/' || c == '+' || c == '=') has_dig_or_sym = true;
      else ok_b64 = false;
    }
    if (ok_b64 && has_up && has_lo && has_dig_or_sym) return false;
  }

  const std::string lower = ascii_lower(raw_val);
  static constexpr std::array<std::string_view, 25> kExactSchemaWords = {
      "required",  "optional",   "boolean",    "integer",   "string",
      "secret",    "password",   "undefined",  "default",   "disabled",
      "enabled",   "localhost",  "false",      "true",      "encrypted",
      "configured","provided",   "available",  "protected", "hashed",
      "salted",    "bcrypt",     "argon2",     "scrypt",    "pbkdf2"};
  for (std::string_view sw : kExactSchemaWords) {
    if (lower == sw) return true;
  }
  static constexpr std::array<std::string_view, 18> kPlaceholders = {
      "example",  "changeme",  "change_me",  "replace",  "your_",     "your-",
      "placeholder", "dummy",  "todo",       "xxxx",     "redacted",  "insert_",
      "sample",   "not_set",   "unset",      "empty",    "null",      "none"};
  for (std::string_view ph : kPlaceholders) {
    if (lower.find(ph) != std::string::npos) return true;
  }
  return false;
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
        !ledger::scan_assume_default_crap(e.canonical_value).clean ||
        contains_pack_prompt_injection(e.entity_key) || contains_pack_prompt_injection(e.canonical_value) ||
        contains_secret_content(e.entity_key) || contains_secret_content(e.canonical_value)) {
      ++quarantined;
      return;
    }
    if (!e.source_url.empty()) {
      bool ctrl = false;
      for (unsigned char c : e.source_url) {
        if (c < 0x20u || c == 0x7Fu) {
          ctrl = true;
          break;
        }
      }
      if (ctrl || !ledger::scan_assume_default_crap(e.source_url).clean ||
          contains_pack_prompt_injection(e.source_url) || contains_secret_content(e.source_url)) {
        ++quarantined;
        return;
      }
    }
    std::vector<std::string> clean_aliases;
    for (const std::string& a : e.aliases) {
      if (a.empty()) continue;
      if (!ledger::scan_assume_default_crap(a).clean || contains_pack_prompt_injection(a) ||
          contains_secret_content(a)) {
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
      if (it->second.kind == ledger::LedgerEntryKind::Var && e.kind != ledger::LedgerEntryKind::Var) {
        return;
      }
    }
    entries[key] = std::move(e);
  }

  void extract_green_doc(const std::string& relpath, std::string_view text, const std::string& sha_hex) {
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
        if (kv_added < 32 && line[0] != '#' && line.rfind("//", 0) != 0) {
          std::size_t sep = line.find('=');
          if (sep == std::string::npos) sep = line.find(':');
          if (sep != std::string::npos && sep >= 3u && sep + 1u < line.size()) {
            const std::string lhs = trim_ws(std::string_view(line).substr(0, sep));
            const std::string rhs = trim_ws(std::string_view(line).substr(sep + 1u));
            if (is_clean_kv_identifier(lhs) && !rhs.empty() && rhs.size() <= 96u &&
                !is_sensitive_env_key(ascii_lower(lhs)) &&
                ledger::scan_assume_default_crap(lhs).clean && ledger::scan_assume_default_crap(rhs).clean) {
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
    if (doc.canonical_value.empty() || !ledger::scan_assume_default_crap(doc.canonical_value).clean) {
      // Valid code/doc (e.g. SQL tutorial or subprocess.run doc) stays GREEN while L2 stores safe metadata.
      doc.canonical_value = "doc path=" + relpath + " sha256=" + sha_hex.substr(0, 16);
    }

    const std::string norm_rel = ledger::normalize_ngram_key(relpath);
    if (!norm_rel.empty() && ledger::scan_assume_default_crap(norm_rel).clean) doc.aliases.push_back(norm_rel);
    const std::string stem = std::filesystem::path(relpath).stem().string();
    const std::string norm_stem = ledger::normalize_ngram_key(stem);
    if (!norm_stem.empty() && norm_stem.size() >= 3u && ledger::scan_assume_default_crap(norm_stem).clean) {
      doc.aliases.push_back(norm_stem);
    }
    if (!heading.empty()) {
      const std::string norm_h = ledger::normalize_ngram_key(heading);
      if (!norm_h.empty() && norm_h.size() >= 3u && ledger::scan_assume_default_crap(norm_h).clean) {
        doc.aliases.push_back(norm_h);
      }
    }
    add_entry(std::move(doc));
  }

  void add_yellow_pointer(const std::string& relpath, std::string_view text, const std::string& sha_hex,
                          std::uint64_t bytes, std::uint64_t lines, const std::string& reason) {
    const std::string head_utf8 = utf8_safe_prefix(text, 512u);
    const std::string preview = sanitize_inline_summary(head_utf8, 140u);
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
    if (!preview.empty() && ledger::scan_assume_default_crap(preview).clean) {
      oss << " summary=" << preview;
    }
    ptr.canonical_value = oss.str();

    const std::string norm_rel = ledger::normalize_ngram_key(relpath);
    if (!norm_rel.empty() && ledger::scan_assume_default_crap(norm_rel).clean) ptr.aliases.push_back(norm_rel);
    const std::string stem = std::filesystem::path(relpath).stem().string();
    const std::string norm_stem = ledger::normalize_ngram_key(stem);
    if (!norm_stem.empty() && norm_stem.size() >= 3u && ledger::scan_assume_default_crap(norm_stem).clean) {
      ptr.aliases.push_back(norm_stem);
    }
    add_entry(std::move(ptr));
  }

  std::vector<ledger::VerifiedLedgerEntry> to_vector() const {
    std::vector<ledger::VerifiedLedgerEntry> out;
    out.reserve(entries.size());
    for (const auto& [_, e] : entries) out.push_back(e);
    return out;
  }

  std::string build_snapshot_json(const std::string& pack_sha256) const {
    return build_verified_ledger_snapshot_json(to_vector(), default_ns, pack_sha256);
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
  for (const PackBanEntry& ban : out.ong2_bans) {
    if (ban.ban_token >= 0 && ban.suffix_tokens.size() >= static_cast<std::size_t>(opts.ngram_min_n) &&
        ban.suffix_tokens.size() <= static_cast<std::size_t>(opts.ngram_max_n)) {
      (void)ring->add_tombstone("", ban.suffix_tokens, ban.ban_token, /*cas_epoch=*/0, /*eternal=*/true,
                                ban.reason.empty() ? std::string_view("ong2_pack_ban") : std::string_view(ban.reason),
                                "pack_ong2");
    }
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
  if (const auto sit = root.find("schema"); sit != root.end() && !sit->is_null()) {
    if (!sit->is_string() || sit->get_ref<const std::string&>() != "open-ngram-pack-v2") {
      throw std::invalid_argument("dropin_pack: invalid 'schema' (expected 'open-ngram-pack-v2')");
    }
    valid_schema = true;
  }
  if (const auto svit = root.find("schema_version"); svit != root.end() && !svit->is_null()) {
    bool exact_two = false;
    if (!svit->is_boolean()) {
      if (svit->is_number_unsigned()) {
        exact_two = (svit->get<std::uint64_t>() == 2u);
      } else if (svit->is_number_integer()) {
        exact_two = (svit->get<std::int64_t>() == 2);
      }
    }
    if (!exact_two) {
      throw std::invalid_argument("dropin_pack: invalid 'schema_version' (expected exact integer 2)");
    }
    valid_schema = true;
  }
  if (!valid_schema) {
    throw std::invalid_argument(
        "dropin_pack: unsupported .ong schema (expected schema='open-ngram-pack-v2' or schema_version=2)");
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

      if (has_unsafe_relative_label(relpath)) {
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
      if (contains_pack_prompt_injection(text)) {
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
      // Explicitly scan .ong ledger_entries for secrets & credential assignments (Caveat 6c).
      const std::string kv_probe = e.entity_key + "=" + e.canonical_value;
      bool secret_hit = contains_secret_content(e.entity_key) || contains_secret_content(e.canonical_value) ||
                        contains_secret_content(kv_probe);
      if (!secret_hit) {
        for (const std::string& al : e.aliases) {
          if (contains_secret_content(al)) {
            secret_hit = true;
            break;
          }
        }
      }
      if (secret_hit) {
        ++out.voi.red_secrets;
        ++l2_collect.quarantined;
        record_decision(out.voi, opts, "ledger_entries/" + e.entity_key, VoiTier::Red, "secret",
                        static_cast<std::uint64_t>(e.canonical_value.size()));
        continue;
      }
      if (contains_pack_prompt_injection(e.entity_key) || contains_pack_prompt_injection(e.canonical_value)) {
        ++out.voi.red_quarantine_injection;
        ++l2_collect.quarantined;
        record_decision(out.voi, opts, "ledger_entries/" + e.entity_key, VoiTier::Red, "quarantine_injection",
                        static_cast<std::uint64_t>(e.canonical_value.size()));
        continue;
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

#ifndef _WIN32
// Descriptor-anchored POSIX directory traversal (FS-0075 TOCTOU-free):
// Every stat/open operates strictly relative to pinned kernel directory descriptors via
// fstatat(..., AT_SYMLINK_NOFOLLOW) and openat(..., O_NOFOLLOW | O_CLOEXEC).
void walk_dirfd_contained(int dirfd, const std::string& rel_prefix, int depth, const text::Tokenizer& tokenizer,
                          const DropinPackOptions& opts, PreparedDropinPack& out,
                          std::vector<std::int32_t>& corpus_tokens, LedgerDraftCollector& l2_collect,
                          ingine::Sha256& pack_hasher) {
  std::vector<std::string> names;
  {
    const int dup_fd = ::openat(dirfd, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dup_fd < 0) return;
    DIR* dir = ::fdopendir(dup_fd);
    if (!dir) {
      ::close(dup_fd);
      return;
    }
    while (struct dirent* ent = ::readdir(dir)) {
      const std::string name(ent->d_name);
      if (name == "." || name == "..") continue;
      names.push_back(name);
    }
    ::closedir(dir);  // closes dup_fd
  }
  std::sort(names.begin(), names.end());

  for (std::size_t idx = 0; idx < names.size(); ++idx) {
    if (out.voi.total_seen >= opts.max_files_seen) {
      out.voi.truncated_file_limit = true;
      out.voi.truncated_file_limit_count += static_cast<std::uint64_t>(names.size() - idx);
      break;
    }
    const std::string& name = names[idx];
    if (!is_valid_utf8_text(name)) {
      const std::string safe_name = escape_non_utf8_ascii(name);
      const std::string safe_rel = rel_prefix.empty() ? safe_name : (rel_prefix + "/" + safe_name);
      ++out.voi.red_invalid_utf8_filenames;
      record_decision(out.voi, opts, safe_rel, VoiTier::Red, "invalid_utf8_filename", 0);
      continue;
    }
    const std::string relpath = rel_prefix.empty() ? name : (rel_prefix + "/" + name);

    struct stat lst{};
    if (::fstatat(dirfd, name.c_str(), &lst, AT_SYMLINK_NOFOLLOW) != 0) {
      ++out.voi.red_special_files;
      record_decision(out.voi, opts, relpath, VoiTier::Red, "io_error", 0);
      continue;
    }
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
      if (depth >= opts.max_depth) {
        out.voi.truncated_depth = true;
        ++out.voi.truncated_depth_count;
        continue;
      }
      // Atomically pin child directory inode via openat(O_DIRECTORY | O_NOFOLLOW) — zero path re-resolution race.
      ScopedFd child_fd(::openat(dirfd, name.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
      if (!child_fd.valid()) {
        if (errno == ELOOP || errno == ENOTDIR) {
          ++out.voi.red_symlinks;
          record_decision(out.voi, opts, relpath, VoiTier::Red, "symlink", 0);
        } else {
          ++out.voi.red_special_files;
          record_decision(out.voi, opts, relpath, VoiTier::Red, "io_error", 0);
        }
        continue;
      }
      struct stat cst{};
      if (::fstat(child_fd.get(), &cst) != 0 || !S_ISDIR(cst.st_mode) || cst.st_dev != lst.st_dev ||
          cst.st_ino != lst.st_ino) {
        ++out.voi.red_traversal;
        record_decision(out.voi, opts, relpath, VoiTier::Red, "traversal", 0);
        continue;
      }
      walk_dirfd_contained(child_fd.get(), relpath, depth + 1, tokenizer, opts, out, corpus_tokens, l2_collect,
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

    if (is_secret_filename(relpath)) {
      ++out.voi.red_secrets;
      record_decision(out.voi, opts, relpath, VoiTier::Red, "secret", 0);
      continue;
    }

    if (is_ple_overlay_binary_ext(relpath)) {
      std::string raw_ple;
      std::uint64_t sz = 0;
      const SafeReadStatus rs = read_contained_regular_file_at(dirfd, name.c_str(), kMaxPleOverlayFileBytes, raw_ple, sz);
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
      const SafeReadStatus rs = read_contained_regular_file_at(dirfd, name.c_str(), kMaxPleOverlayFileBytes, raw_ple, sz);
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

    if (is_sqlite_ext(relpath)) {
      // B1-R2: Read bytes strictly from the pinned O_NOFOLLOW regular-file fd (never reopen by path!),
      // stage into a private 0700/0600 temp directory owned by this process, fsync/close, load from that
      // private staging copy, and unlink immediately via RAII — zero subdir-swap TOCTOU possible.
      std::string db_bytes;
      std::uint64_t db_sz = 0;
      const SafeReadStatus db_rs =
          read_contained_regular_file_at(dirfd, name.c_str(), opts.max_ong_file_bytes, db_bytes, db_sz);
      if (db_rs == SafeReadStatus::Symlink) {
        ++out.voi.red_symlinks;
        record_decision(out.voi, opts, relpath, VoiTier::Red, "symlink", db_sz);
        continue;
      }
      if (db_rs == SafeReadStatus::Hardlink) {
        ++out.voi.red_hardlinks;
        record_decision(out.voi, opts, relpath, VoiTier::Red, "hardlink", db_sz);
        continue;
      }
      if (db_rs == SafeReadStatus::TooLarge) {
        ++out.voi.red_too_large_hard_cap;
        record_decision(out.voi, opts, relpath, VoiTier::Red, "too_large_hard_cap", db_sz);
        continue;
      }
      if (db_rs != SafeReadStatus::Ok || db_bytes.size() < 16u ||
          std::memcmp(db_bytes.data(), "SQLite format 3\0", 16u) != 0) {
        ++out.voi.red_binaries;
        record_decision(out.voi, opts, relpath, VoiTier::Red, "binary", db_sz);
        continue;
      }

      bool sidecar_unsafe = false;
      std::string wal_bytes;
      std::uint64_t wal_sz = 0;
      std::string journal_bytes;
      std::uint64_t journal_sz = 0;
      {
        const std::string shm_name = name + "-shm";
        struct stat sst{};
        if (::fstatat(dirfd, shm_name.c_str(), &sst, AT_SYMLINK_NOFOLLOW) == 0) {
          if (S_ISLNK(sst.st_mode) || !S_ISREG(sst.st_mode) || sst.st_nlink != 1) {
            sidecar_unsafe = true;
          }
        }
        if (!sidecar_unsafe) {
          const std::string wal_name = name + "-wal";
          struct stat wst{};
          if (::fstatat(dirfd, wal_name.c_str(), &wst, AT_SYMLINK_NOFOLLOW) == 0) {
            if (S_ISLNK(wst.st_mode) || !S_ISREG(wst.st_mode) || wst.st_nlink != 1) {
              sidecar_unsafe = true;
            } else {
              const SafeReadStatus wrs =
                  read_contained_regular_file_at(dirfd, wal_name.c_str(), opts.max_ong_file_bytes, wal_bytes, wal_sz);
              if (wrs != SafeReadStatus::Ok) sidecar_unsafe = true;
            }
          }
        }
        if (!sidecar_unsafe) {
          const std::string journal_name = name + "-journal";
          struct stat jst{};
          if (::fstatat(dirfd, journal_name.c_str(), &jst, AT_SYMLINK_NOFOLLOW) == 0) {
            if (S_ISLNK(jst.st_mode) || !S_ISREG(jst.st_mode) || jst.st_nlink != 1) {
              sidecar_unsafe = true;
            } else {
              const SafeReadStatus jrs = read_contained_regular_file_at(
                  dirfd, journal_name.c_str(), opts.max_ong_file_bytes, journal_bytes, journal_sz);
              if (jrs != SafeReadStatus::Ok) sidecar_unsafe = true;
            }
          }
        }
      }
      if (sidecar_unsafe) {
        ++out.voi.red_symlinks;
        record_decision(out.voi, opts, relpath, VoiTier::Red, "symlink", db_sz);
        continue;
      }

      try {
        ScopedPrivateStageDir stage_dir;
        if (stage_dir.valid()) {
          const std::filesystem::path staged_db = stage_dir.path() / "ledger.db";
          bool staged_ok = write_all_fsync_private_0600(staged_db, db_bytes);
          if (staged_ok && !wal_bytes.empty()) {
            staged_ok = write_all_fsync_private_0600(stage_dir.path() / "ledger.db-wal", wal_bytes);
          }
          if (staged_ok && !journal_bytes.empty()) {
            staged_ok = write_all_fsync_private_0600(stage_dir.path() / "ledger.db-journal", journal_bytes);
          }
          if (staged_ok) {
            VerifiedLedgerBridge tmp_bridge;
            const auto st = tmp_bridge.load_file(staged_db);
            if (st.loaded && st.chain_verified) {
              for (const auto& entry : tmp_bridge.snapshot_entries()) {
                l2_collect.add_entry(entry);
              }
              out.l2_sqlite_wal_loaded = true;
              ++out.indexed_files;
              pack_hasher.update("SQLITE:", 7);
              pack_hasher.update(relpath.data(), relpath.size());
              pack_hasher.update(st.ledger_sha256.data(), st.ledger_sha256.size());
              record_decision(out.voi, opts, relpath, VoiTier::Green, "l2_sqlite_wal_verified", db_sz);
              continue;
            }
          }
        }
      } catch (const std::exception&) {
      }
      ++out.voi.red_binaries;
      record_decision(out.voi, opts, relpath, VoiTier::Red, "binary", db_sz);
      continue;
    }

    if (is_binary_extension(relpath)) {
      ++out.voi.red_binaries;
      record_decision(out.voi, opts, relpath, VoiTier::Red, "binary", 0);
      continue;
    }

    std::string raw;
    std::uint64_t fsize = 0;
    const SafeReadStatus rs =
        read_contained_regular_file_at(dirfd, name.c_str(), opts.max_yellow_file_bytes, raw, fsize);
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
    std::string_view text_view = raw;
    if (has_utf8_bom(text_view)) text_view.remove_prefix(3u);

    if (contains_secret_content(text_view)) {
      ++out.voi.red_secrets;
      record_decision(out.voi, opts, relpath, VoiTier::Red, "secret", fsize);
      continue;
    }
    if (contains_pack_prompt_injection(text_view)) {
      ++out.voi.red_quarantine_injection;
      ++l2_collect.quarantined;
      record_decision(out.voi, opts, relpath, VoiTier::Red, "quarantine_injection", fsize);
      continue;
    }

    const std::string sha_hex = ingine::sha256_hex(ingine::sha256_bytes(raw.data(), raw.size()));
    const VoITextDecision dec = classify_clean_text_voi(relpath, text_view, out.voi.green_bytes, opts);
    if (dec.tier == VoiTier::Yellow) {
      if (dec.reason == "oversized") ++out.voi.yellow_oversized;
      else if (dec.reason == "high_repetition") ++out.voi.yellow_high_repetition;
      else ++out.voi.yellow_ambiguous;
      record_decision(out.voi, opts, relpath, VoiTier::Yellow, dec.reason, fsize);
      l2_collect.add_yellow_pointer(relpath, text_view, sha_hex, fsize, dec.line_count, dec.reason);
      ++out.indexed_files;
      pack_hasher.update("Y:", 2);
      pack_hasher.update(relpath.data(), relpath.size());
      pack_hasher.update(sha_hex.data(), sha_hex.size());
      continue;
    }

    record_decision(out.voi, opts, relpath, VoiTier::Green, dec.reason, fsize);
    const std::vector<std::int32_t> toks = tokenizer.encode(std::string(text_view), /*special=*/false);
    if (!toks.empty()) {
      if (!corpus_tokens.empty()) corpus_tokens.push_back(-1);  // strict file boundary sentinel
      corpus_tokens.insert(corpus_tokens.end(), toks.begin(), toks.end());
    }
    l2_collect.extract_green_doc(relpath, text_view, sha_hex);
    ++out.indexed_files;
    ++out.indexed_snippets;
    out.indexed_bytes += fsize;
    pack_hasher.update("G:", 2);
    pack_hasher.update(relpath.data(), relpath.size());
    pack_hasher.update(sha_hex.data(), sha_hex.size());
  }
}
#endif

}  // namespace

std::string utf8_safe_prefix(std::string_view sv, std::size_t max_bytes) {
  std::string out;
  out.reserve(std::min(sv.size(), max_bytes));
  std::size_t pos = 0;
  while (pos < sv.size()) {
    std::uint32_t cp = 0;
    std::size_t len = 0;
    if (!decode_utf8_cp(sv, pos, cp, len)) break;
    if (out.size() + len > max_bytes) break;
    out.append(sv.data() + pos, len);
    pos += len;
  }
  return out;
}

void validate_json_depth_iterative(std::string_view json_text, std::size_t max_depth) {
  if (json_text.empty()) {
    throw std::invalid_argument("empty JSON payload");
  }
  if (has_utf8_bom(json_text)) {
    throw std::invalid_argument("UTF-8 BOM forbidden in strict JSON payload");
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
        throw std::invalid_argument("JSON nesting depth exceeds maximum allowed limit (" +
                                    std::to_string(max_depth) + ")");
      }
    } else if (c == '}' || c == ']') {
      if (depth == 0u) {
        throw std::invalid_argument("unmatched closing JSON bracket at byte " + std::to_string(i));
      }
      --depth;
    }
  }
}

void validate_strict_json_no_duplicates(std::string_view json_text) {
  validate_json_depth_iterative(json_text, kMaxStrictJsonDepth);
  StrictJsonSax sax(kMaxStrictJsonDepth);
  const bool ok = nlohmann::json::sax_parse(json_text.begin(), json_text.end(), &sax);
  if (!ok || !sax.error.empty()) {
    throw std::invalid_argument(sax.error.empty() ? "invalid strict JSON payload" : sax.error);
  }
}

nlohmann::json parse_strict_http_json(std::string_view json_text, std::size_t max_depth, bool reject_duplicate_keys) {
  validate_json_depth_iterative(json_text, max_depth);
  if (reject_duplicate_keys) {
    validate_strict_json_no_duplicates(json_text);
  }
  nlohmann::json parsed;
  try {
    parsed = nlohmann::json::parse(json_text);
  } catch (const nlohmann::json::exception& e) {
    throw std::invalid_argument(std::string("invalid JSON body: ") + e.what());
  }
  // Iterative finite-float check (O(1) call stack, catches any overflow/NaN/Inf).
  std::vector<const nlohmann::json*> stack;
  stack.push_back(&parsed);
  while (!stack.empty()) {
    const nlohmann::json* cur = stack.back();
    stack.pop_back();
    if (cur->is_number_float()) {
      if (!std::isfinite(cur->get<double>())) {
        throw std::invalid_argument("invalid JSON body: non-finite float forbidden");
      }
    } else if (cur->is_object()) {
      for (const auto& [k, v] : cur->items()) stack.push_back(&v);
    } else if (cur->is_array()) {
      for (const auto& el : *cur) stack.push_back(&el);
    }
  }
  return parsed;
}

std::string escape_non_utf8_ascii(std::string_view raw) {
  static constexpr const char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(raw.size());
  std::size_t pos = 0;
  while (pos < raw.size()) {
    std::uint32_t cp = 0;
    std::size_t len = 0;
    if (decode_utf8_cp(raw, pos, cp, len) && cp >= 0x20u && cp != 0x7Fu) {
      out.append(raw.data() + pos, len);
      pos += len;
    } else {
      const unsigned char b = static_cast<unsigned char>(raw[pos]);
      out.push_back('\\');
      out.push_back('x');
      out.push_back(kHex[(b >> 4u) & 0x0Fu]);
      out.push_back(kHex[b & 0x0Fu]);
      ++pos;
    }
  }
  return out;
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

bool has_unsafe_relative_label(std::string_view label) noexcept {
  if (has_path_traversal(label)) return true;
  if (label.front() == '/' || label.front() == '\\') return true;
  if (label.size() >= 2u && std::isalpha(static_cast<unsigned char>(label[0])) && label[1] == ':') return true;
  return false;
}

bool is_forbidden_http_pack_root(std::string_view canonical_path) noexcept {
  if (canonical_path.empty()) return true;
  if (canonical_path == "/") return true;
  static constexpr std::array<std::string_view, 20> kForbidden = {
      "/etc",     "/proc",        "/sys",     "/dev",       "/boot",
      "/root",    "/run",         "/var/run", "/var/lib",   "/var/log",
      "/sbin",    "/usr/sbin",    "/bin",     "/usr/bin",   "/lib",
      "/lib64",   "/usr/lib",     "/usr/lib64", "/usr/libexec", "/snap"};
  for (std::string_view root : kForbidden) {
    if (path_is_within_prefix(canonical_path, root)) return true;
  }
  return false;
}

bool is_secret_filename(std::string_view relpath) noexcept {
  const std::string lower = ascii_lower(relpath);
  bool has_docker_dir = false;
  {
    std::size_t pos = 0;
    while (pos <= lower.size()) {
      const std::size_t sep = lower.find_first_of("/\\", pos);
      const std::size_t end = (sep == std::string::npos) ? lower.size() : sep;
      const std::string_view comp = std::string_view(lower).substr(pos, end - pos);
      if (comp == ".ssh" || comp == ".aws" || comp == ".gnupg") return true;
      if (comp == ".docker") has_docker_dir = true;
      if (sep == std::string::npos) break;
      pos = sep + 1u;
    }
  }
  const std::size_t slash = lower.find_last_of("/\\");
  const std::string_view base =
      (slash == std::string::npos) ? std::string_view(lower) : std::string_view(lower).substr(slash + 1u);
  if (has_docker_dir && base == "config.json") return true;

  // Explicitly allow .env template/example files (content secret scanner still guards against real values).
  if (base == ".env.example" || base == ".env.sample" || base == ".env.template" || base == ".env.dist" ||
      base == ".env.defaults") {
    return false;
  }
  if (base == ".env" || base.rfind(".env.", 0) == 0 || base == ".netrc" || base == ".npmrc" || base == ".pypirc" ||
      base == ".pgpass" || base == "credentials" || base == "credentials.json" || base == "secrets.json" ||
      base == "secrets.yaml" || base == "secrets.yml" || base == ".htpasswd") {
    return true;
  }
  if (!ends_with_ci(base, ".pub")) {
    if (base == "id_rsa" || base.rfind("id_rsa.", 0) == 0 || base == "id_ed25519" ||
        base.rfind("id_ed25519.", 0) == 0 || base.rfind("id_ecdsa", 0) == 0 || base.rfind("id_dsa", 0) == 0) {
      return true;
    }
  }
  static constexpr std::array<std::string_view, 9> kSecretExts = {
      ".pem", ".key", ".p12", ".pfx", ".jks", ".kdbx", ".secret", ".secrets", ".netrc"};
  for (std::string_view ext : kSecretExts) {
    if (ends_with_ci(base, ext)) return true;
  }
  return false;
}

bool contains_secret_content(std::string_view text) {
  // Exact PEM / PGP private key header match: -----BEGIN [A-Z0-9 ]*(PRIVATE KEY|PGP PRIVATE KEY BLOCK)-----
  // (Matches Python regex strictly so regex-documentation files mentioning [A-Z0-9 ]* do not false-positive.)
  {
    std::size_t p = 0;
    while ((p = text.find("-----BEGIN ", p)) != std::string_view::npos) {
      std::size_t j = p + 11u;
      while (j < text.size()) {
        const unsigned char c = static_cast<unsigned char>(text[j]);
        if ((c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == ' ') {
          ++j;
        } else {
          break;
        }
      }
      if (j + 5u <= text.size() && text.substr(j, 5u) == "-----") {
        const std::string_view hdr = text.substr(p + 11u, j - (p + 11u));
        if (ends_with_ci(hdr, "PRIVATE KEY") || ends_with_ci(hdr, "PGP PRIVATE KEY BLOCK")) {
          return true;
        }
      }
      p += 11u;
    }
  }

  auto is_left_boundary = [&](std::size_t pos) noexcept {
    if (pos == 0u) return true;
    const unsigned char prev = static_cast<unsigned char>(text[pos - 1u]);
    return !(std::isalnum(prev) || prev == '_' || prev == '-');
  };

  auto has_prefixed_key = [&](std::string_view prefix, std::size_t min_tail, bool alnum_upper_only,
                              bool allow_dash_in_tail) noexcept {
    std::size_t pos = 0;
    while ((pos = text.find(prefix, pos)) != std::string_view::npos) {
      if (is_left_boundary(pos)) {
        std::size_t j = pos + prefix.size();
        std::size_t n = 0;
        while (j < text.size()) {
          const unsigned char c = static_cast<unsigned char>(text[j]);
          const bool ok = alnum_upper_only ? (std::isupper(c) || std::isdigit(c))
                                           : (std::isalnum(c) || c == '_' || (allow_dash_in_tail && c == '-'));
          if (!ok) break;
          ++j;
          ++n;
        }
        if (n >= min_tail) return true;
      }
      pos += prefix.size();
    }
    return false;
  };

  auto has_aws_key_including_wrapped = [&](std::string_view prefix) noexcept {
    std::size_t pos = 0;
    while ((pos = text.find(prefix, pos)) != std::string_view::npos) {
      if (is_left_boundary(pos)) {
        std::size_t j = pos + prefix.size();
        std::size_t n = 0;
        bool crossed_nl = false;
        while (j < text.size() && n < 16u) {
          const unsigned char c = static_cast<unsigned char>(text[j]);
          if (std::isupper(c) || std::isdigit(c)) {
            ++n;
            ++j;
          } else if (!crossed_nl && n >= 4u && (c == '\\' || c == '\r' || c == '\n')) {
            crossed_nl = true;
            if (c == '\\') ++j;
            if (j < text.size() && text[j] == '\r') ++j;
            if (j < text.size() && text[j] == '\n') ++j;
            while (j < text.size() && (text[j] == ' ' || text[j] == '\t')) ++j;
          } else {
            break;
          }
        }
        if (n >= 16u) return true;
      }
      pos += prefix.size();
    }
    return false;
  };

  if (has_aws_key_including_wrapped("AKIA")) return true;
  if (has_aws_key_including_wrapped("ASIA")) return true;
  if (has_prefixed_key("ghp_", 20u, false, false)) return true;
  if (has_prefixed_key("ghs_", 20u, false, false)) return true;
  if (has_prefixed_key("gho_", 20u, false, false)) return true;
  if (has_prefixed_key("ghu_", 20u, false, false)) return true;
  if (has_prefixed_key("github_pat_", 20u, false, false)) return true;
  if (has_prefixed_key("glpat-", 20u, false, true)) return true;
  if (has_prefixed_key("sk_live_", 16u, false, false)) return true;
  if (has_prefixed_key("rk_live_", 16u, false, false)) return true;
  if (has_prefixed_key("sk-proj-", 20u, false, true)) return true;
  if (has_prefixed_key("sk-ant-", 20u, false, true)) return true;
  if (has_prefixed_key("sk-", 20u, false, false)) return true;
  if (has_prefixed_key("AIza", 30u, false, true)) return true;
  if (has_prefixed_key("xoxb-", 16u, false, true) || has_prefixed_key("xoxp-", 16u, false, true) ||
      has_prefixed_key("xoxa-", 16u, false, true) || has_prefixed_key("xoxo-", 16u, false, true) ||
      has_prefixed_key("xoxs-", 16u, false, true)) {
    return true;
  }

  // SendGrid API key: SG.<>=16>.<>=20>
  {
    std::size_t pos = 0;
    while ((pos = text.find("SG.", pos)) != std::string_view::npos) {
      if (is_left_boundary(pos)) {
        std::size_t j = pos + 3u;
        std::size_t n1 = 0;
        while (j < text.size() && (std::isalnum(static_cast<unsigned char>(text[j])) || text[j] == '_' || text[j] == '-')) {
          ++j;
          ++n1;
        }
        if (n1 >= 16u && j < text.size() && text[j] == '.') {
          ++j;
          std::size_t n2 = 0;
          while (j < text.size() && (std::isalnum(static_cast<unsigned char>(text[j])) || text[j] == '_' || text[j] == '-')) {
            ++j;
            ++n2;
          }
          if (n2 >= 20u) return true;
        }
      }
      pos += 3u;
    }
  }

  // Inline Azure Storage AccountKey=<base64 32+ chars> and npmrc _authToken=<token 12+ chars>
  {
    std::size_t pos = 0;
    while ((pos = text.find("AccountKey=", pos)) != std::string_view::npos) {
      if (is_left_boundary(pos)) {
        std::size_t j = pos + 11u;
        std::size_t n = 0;
        while (j < text.size()) {
          const unsigned char c = static_cast<unsigned char>(text[j]);
          if (std::isalnum(c) || c == '+' || c == '/' || c == '=') {
            ++j;
            ++n;
          } else {
            break;
          }
        }
        if (n >= 32u && !is_placeholder_secret_value(text.substr(pos + 11u, n), false)) return true;
      }
      pos += 11u;
    }
    pos = 0;
    while ((pos = text.find("_authToken=", pos)) != std::string_view::npos) {
      std::size_t j = pos + 11u;
      std::size_t n = 0;
      while (j < text.size()) {
        const unsigned char c = static_cast<unsigned char>(text[j]);
        if (std::isalnum(c) || c == '_' || c == '-' || c == '.' || c == '+' || c == '/' || c == '=') {
          ++j;
          ++n;
        } else {
          break;
        }
      }
      if (n >= 12u && !is_placeholder_secret_value(text.substr(pos + 11u, n), false)) return true;
      pos += 11u;
    }
  }

  // Credentialed database/broker URLs: postgres://user:pass@host, mysql://, redis://, mongodb://, amqp://
  {
    const std::string lower_text = ascii_lower(text);
    static constexpr std::array<std::string_view, 10> kSchemes = {
        "postgres://", "postgresql://", "mysql://", "mariadb://", "mongodb://",
        "mongodb+srv://", "redis://", "rediss://", "amqp://", "amqps://"};
    for (std::string_view sch : kSchemes) {
      std::size_t p = 0;
      while ((p = lower_text.find(sch, p)) != std::string::npos) {
        const std::size_t auth_start = p + sch.size();
        std::size_t end = auth_start;
        while (end < text.size() && !std::isspace(static_cast<unsigned char>(text[end])) && text[end] != '"' &&
               text[end] != '\'' && text[end] != ')' && text[end] != '>') {
          ++end;
        }
        const std::string_view body = text.substr(auth_start, end - auth_start);
        const std::size_t slash = body.find('/');
        const std::string_view authority = (slash == std::string_view::npos) ? body : body.substr(0, slash);
        const std::size_t at = authority.rfind('@');
        if (at != std::string_view::npos) {
          const std::string_view userinfo = authority.substr(0, at);
          const std::size_t colon = userinfo.find(':');
          if (colon != std::string_view::npos) {
            const std::string_view pw = userinfo.substr(colon + 1u);
            if (pw.size() >= 6u && !is_placeholder_secret_value(pw, false)) return true;
          }
        }
        p = auth_start;
      }
    }
  }

  // Split into lines once for assignment, YAML multiline block, and Docker config "auth" base64 checks.
  std::vector<std::string_view> lines;
  {
    std::size_t pos = 0;
    while (pos <= text.size()) {
      const std::size_t nl = text.find('\n', pos);
      const std::size_t end = (nl == std::string_view::npos) ? text.size() : nl;
      std::string_view ln = text.substr(pos, end - pos);
      if (!ln.empty() && ln.back() == '\r') ln.remove_suffix(1u);
      lines.push_back(ln);
      if (nl == std::string_view::npos) break;
      pos = nl + 1u;
    }
  }

  for (std::size_t li = 0; li < lines.size(); ++li) {
    std::string_view raw_line = lines[li];
    std::size_t indent = 0;
    while (indent < raw_line.size() && (raw_line[indent] == ' ' || raw_line[indent] == '\t')) ++indent;
    std::string_view line = raw_line.substr(indent);
    while (!line.empty() && std::isspace(static_cast<unsigned char>(line.back()))) line.remove_suffix(1u);
    if (line.empty() || line.front() == '#' || line.rfind("//", 0) == 0) continue;
    if (line.size() > 7u && ascii_lower(line.substr(0, 7u)) == "export ") {
      line.remove_prefix(7u);
      while (!line.empty() && std::isspace(static_cast<unsigned char>(line.front()))) line.remove_prefix(1u);
    }

    // Handle JSON/YAML/ENV key=value or key: value lines (including JSON objects with leading '{').
    std::string_view work = line;
    if (!work.empty() && work.front() == '{') {
      work.remove_prefix(1u);
      while (!work.empty() && std::isspace(static_cast<unsigned char>(work.front()))) work.remove_prefix(1u);
    }
    const std::size_t eq = work.find('=');
    const std::size_t col = work.find(':');
    std::size_t sep = std::string_view::npos;
    if (eq != std::string_view::npos && (col == std::string_view::npos || eq < col)) sep = eq;
    else sep = col;
    if (sep == std::string_view::npos || sep + 1u >= work.size()) continue;

    std::string lhs = trim_ws(work.substr(0, sep));
    if (lhs.size() >= 2u && ((lhs.front() == '"' && lhs.back() == '"') || (lhs.front() == '\'' && lhs.back() == '\''))) {
      lhs = lhs.substr(1u, lhs.size() - 2u);
    }
    const std::string lower_lhs = ascii_lower(lhs);

    std::string rhs = trim_ws(work.substr(sep + 1u));
    if (const std::size_t hash_pos = rhs.find(" #"); hash_pos != std::string::npos) {
      rhs = trim_ws(std::string_view(rhs).substr(0, hash_pos));
    }
    while (!rhs.empty() && (rhs.back() == ',' || rhs.back() == ';' || rhs.back() == '}')) {
      rhs.pop_back();
      rhs = trim_ws(rhs);
    }
    if (rhs.size() >= 2u && ((rhs.front() == '"' && rhs.back() == '"') || (rhs.front() == '\'' && rhs.back() == '\''))) {
      rhs = rhs.substr(1u, rhs.size() - 2u);
    }

    // Docker config JSON: "auth": "<base64 user:pass>"
    if (lower_lhs == "auth" && rhs.size() >= 16u) {
      if (const auto dec = decode_base64(rhs); dec.has_value() && dec->size() >= 8u) {
        const std::string decoded(reinterpret_cast<const char*>(dec->data()), dec->size());
        const std::size_t cpos = decoded.find(':');
        if (cpos != std::string::npos && cpos > 0u && cpos + 1u < decoded.size() && is_valid_utf8_text(decoded)) {
          const std::string_view dpw = std::string_view(decoded).substr(cpos + 1u);
          if (dpw.size() >= 6u && !is_placeholder_secret_value(dpw, false)) return true;
        }
      }
      continue;
    }

    if (!is_sensitive_env_key(lower_lhs)) continue;

    // YAML multiline block scalar (|, |-, |+, >, >-, >+): join subsequent indented lines.
    if (rhs == "|" || rhs == "|-" || rhs == "|+" || rhs == ">" || rhs == ">-" || rhs == ">+") {
      std::string joined;
      for (std::size_t lj = li + 1u; lj < lines.size(); ++lj) {
        std::string_view nxt = lines[lj];
        std::size_t ni = 0;
        while (ni < nxt.size() && (nxt[ni] == ' ' || nxt[ni] == '\t')) ++ni;
        if (ni >= nxt.size()) continue;
        if (ni <= indent) break;
        joined += trim_ws(nxt.substr(ni));
      }
      rhs = std::move(joined);
    }

    const bool is_aws_sec = (lower_lhs == "aws_secret_access_key" || lower_lhs == "secret_access_key");
    if (!is_placeholder_secret_value(rhs, is_aws_sec)) {
      return true;
    }
  }

  // Also scan inline/single-line JSON string key-value pairs (e.g. {"user":"a","password":"..."} or {"auth":"<b64>"}).
  {
    std::size_t p = 0;
    while (p < text.size()) {
      const std::size_t q1 = text.find('"', p);
      if (q1 == std::string_view::npos) break;
      const std::size_t q2 = text.find('"', q1 + 1u);
      if (q2 == std::string_view::npos) break;
      const std::size_t klen = q2 - (q1 + 1u);
      if (klen >= 4u && klen <= 64u) {
        std::size_t j = q2 + 1u;
        while (j < text.size() && (text[j] == ' ' || text[j] == '\t')) ++j;
        if (j < text.size() && text[j] == ':') {
          ++j;
          while (j < text.size() && (text[j] == ' ' || text[j] == '\t')) ++j;
          if (j < text.size() && text[j] == '"') {
            const std::size_t vstart = j + 1u;
            std::size_t vend = vstart;
            while (vend < text.size() && text[vend] != '"' && text[vend] != '\n') {
              if (text[vend] == '\\' && vend + 1u < text.size()) vend += 2u;
              else ++vend;
            }
            if (vend < text.size() && text[vend] == '"') {
              const std::string lower_k = ascii_lower(text.substr(q1 + 1u, klen));
              const std::string_view val = text.substr(vstart, vend - vstart);
              if (lower_k == "auth" && val.size() >= 16u) {
                if (const auto dec = decode_base64(val); dec.has_value() && dec->size() >= 8u) {
                  const std::string decoded(reinterpret_cast<const char*>(dec->data()), dec->size());
                  const std::size_t cpos = decoded.find(':');
                  if (cpos != std::string::npos && cpos > 0u && cpos + 1u < decoded.size() && is_valid_utf8_text(decoded)) {
                    const std::string_view dpw = std::string_view(decoded).substr(cpos + 1u);
                    if (dpw.size() >= 6u && !is_placeholder_secret_value(dpw, false)) return true;
                  }
                }
              } else if (is_sensitive_env_key(lower_k)) {
                const bool is_aws_sec = (lower_k == "aws_secret_access_key" || lower_k == "secret_access_key");
                if (!is_placeholder_secret_value(val, is_aws_sec)) return true;
              }
              p = vend + 1u;
              continue;
            }
          }
        }
      }
      p = q2 + 1u;
    }
  }
  return false;
}

bool contains_pack_prompt_injection(std::string_view text) {
  if (scan_pack_injection_view(text)) return true;
  const std::string decoded = url_decode_once(text);
  if (decoded != text && scan_pack_injection_view(decoded)) return true;

  // Bounded base64-encoded injection check (up to 16 tokens of 24..4096 chars per file).
  std::size_t checked = 0;
  std::size_t i = 0;
  while (i < text.size() && checked < 16u) {
    while (i < text.size()) {
      const unsigned char c = static_cast<unsigned char>(text[i]);
      if (std::isalnum(c) || c == '+' || c == '/' || c == '=') break;
      ++i;
    }
    const std::size_t start = i;
    bool has_upper = false, has_lower = false, has_digit_or_sym = false;
    while (i < text.size()) {
      const unsigned char c = static_cast<unsigned char>(text[i]);
      if (std::isupper(c)) has_upper = true;
      else if (std::islower(c)) has_lower = true;
      else if (std::isdigit(c) || c == '+' || c == '/' || c == '=') has_digit_or_sym = true;
      else break;
      ++i;
    }
    const std::size_t len = i - start;
    if (len >= 24u && len <= 4096u && (len % 4u == 0u) && has_upper && has_lower && has_digit_or_sym) {
      ++checked;
      if (const auto raw = decode_base64(text.substr(start, len)); raw.has_value() && raw->size() >= 12u) {
        std::size_t printable = 0;
        for (std::uint8_t b : *raw) {
          if ((b >= 0x20u && b <= 0x7Eu) || b == '\n' || b == '\r' || b == '\t') ++printable;
        }
        if (printable * 10u >= raw->size() * 9u) {
          const std::string cand(reinterpret_cast<const char*>(raw->data()), raw->size());
          if (scan_pack_injection_view(cand)) return true;
        }
      }
    }
  }
  return false;
}

bool is_valid_utf8_text(std::string_view bytes) noexcept {
  const std::size_t n = bytes.size();
  std::size_t i = 0;
  while (i < n) {
    const unsigned char c = static_cast<unsigned char>(bytes[i]);
    if (c == 0x00u) return false;  // NUL byte => binary
    std::uint32_t cp = 0;
    std::size_t len = 0;
    if (!decode_utf8_cp(bytes, i, cp, len)) return false;
    i += len;
  }
  return true;
}

std::string build_verified_ledger_snapshot_json(const std::vector<ledger::VerifiedLedgerEntry>& entries,
                                                const std::string& default_ns, const std::string& seed_sha256) {
  PackJson arr = PackJson::array();
  for (const auto& e : entries) {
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
  const std::string head_seed = "pack_journal|" + seed_sha256 + "|" + ledger_sha256;
  const std::string head_hash =
      arr.empty() ? std::string(kGenesisHex)
                  : ingine::sha256_hex(ingine::sha256_bytes(head_seed.data(), head_seed.size()));
  PackJson snap{{"schema_version", 1},
                {"verified_chain", true},
                {"journal_head_hash", head_hash},
                {"ledger_sha256", ledger_sha256},
                {"default_namespace", default_ns},
                {"entries", std::move(arr)}};
  return snap.dump();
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
  LedgerDraftCollector l2_collect{
      options.default_namespace, utc_now_iso(), static_cast<std::int64_t>(std::time(nullptr)), {}, 0};
  ingine::Sha256 pack_hasher;
  pack_hasher.update("INLINE_ONG:", 11);

  parse_ong_manifest_object(root, tokenizer, options, out, corpus_tokens, l2_collect, pack_hasher);

  out.pack_sha256 = ingine::sha256_hex(pack_hasher.finish());
  out.l2_quarantined_entries = l2_collect.quarantined;
  out.l2_entries = l2_collect.to_vector();
  out.l2_has_entries = !out.l2_entries.empty();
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

  auto enforce_root_policy = [&](std::string_view canonical_target) {
    if (!options.enforce_safe_http_roots && options.allowed_roots.empty()) return;
    if (options.enforce_safe_http_roots && is_forbidden_http_pack_root(canonical_target)) {
      throw std::invalid_argument("FORBIDDEN_ROOT: HTTP pack path targets forbidden system root: '" +
                                  std::string(canonical_target) + "'");
    }
    if (!options.allowed_roots.empty()) {
      bool allowed = false;
      for (const auto& ar : options.allowed_roots) {
        if (path_is_within_prefix(canonical_target, ar.string())) {
          allowed = true;
          break;
        }
      }
      if (!allowed) {
        throw std::invalid_argument("FORBIDDEN_ROOT: pack path is outside configured --pack-allowed-root: '" +
                                    std::string(canonical_target) + "'");
      }
    }
  };

  // Pre-check raw absolute path against forbidden roots before touching special files like /proc or /dev.
  if (options.enforce_safe_http_roots && !raw_str.empty() && raw_str.front() == '/' &&
      is_forbidden_http_pack_root(raw_str)) {
    throw std::invalid_argument("FORBIDDEN_ROOT: HTTP pack path targets forbidden system root: '" + raw_str + "'");
  }

  PreparedDropinPack out;
  out.source_path = escape_non_utf8_ascii(raw_str);
  out.pack_id = escape_non_utf8_ascii(path.filename().string());
  if (out.pack_id.empty()) out.pack_id = "dropin_pack";

  std::vector<std::int32_t> corpus_tokens;
  LedgerDraftCollector l2_collect{
      options.default_namespace, utc_now_iso(), static_cast<std::int64_t>(std::time(nullptr)), {}, 0};
  ingine::Sha256 pack_hasher;

#ifndef _WIN32
  // Descriptor-anchored step-by-step walk from '/' or '.' with O_NOFOLLOW at every component (FS-0075).
  std::vector<std::string> comps;
  const bool is_abs = !raw_str.empty() && raw_str.front() == '/';
  {
    std::size_t p = 0;
    while (p < raw_str.size()) {
      while (p < raw_str.size() && raw_str[p] == '/') ++p;
      if (p >= raw_str.size()) break;
      const std::size_t next = raw_str.find('/', p);
      const std::size_t end = (next == std::string::npos) ? raw_str.size() : next;
      const std::string comp = raw_str.substr(p, end - p);
      if (comp != ".") comps.push_back(comp);
      p = end;
    }
  }
  if (comps.empty()) {
    if (is_abs) {
      enforce_root_policy("/");
      throw std::invalid_argument("FS-0075: refusing to index filesystem root '/'");
    }
    throw std::invalid_argument("FS-0075: empty pack path");
  }

  ScopedFd cur_fd(::open(is_abs ? "/" : ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC));
  if (!cur_fd.valid()) {
    throw std::invalid_argument("dropin_pack: cannot open base directory for pack path");
  }
  for (std::size_t ci = 0; ci + 1u < comps.size(); ++ci) {
    struct stat pst{};
    if (::fstatat(cur_fd.get(), comps[ci].c_str(), &pst, AT_SYMLINK_NOFOLLOW) != 0) {
      throw std::invalid_argument("dropin_pack: pack path does not exist: '" + raw_str + "'");
    }
    if (S_ISLNK(pst.st_mode)) {
      throw std::invalid_argument("FS-0075: pack path contains symlink component: '" + comps[ci] + "'");
    }
    ScopedFd next_fd(::openat(cur_fd.get(), comps[ci].c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
    if (!next_fd.valid()) {
      if (errno == ELOOP) {
        throw std::invalid_argument("FS-0075: pack path contains symlink component: '" + comps[ci] + "'");
      }
      throw std::invalid_argument("dropin_pack: cannot traverse pack path: '" + raw_str + "'");
    }
    struct stat nst{};
    if (::fstat(next_fd.get(), &nst) != 0 || !S_ISDIR(nst.st_mode) || nst.st_dev != pst.st_dev ||
        nst.st_ino != pst.st_ino) {
      throw std::invalid_argument("FS-0075: concurrent directory swap detected on pack root path");
    }
    cur_fd = std::move(next_fd);
  }

  const std::string& leaf = comps.back();
  struct stat lst{};
  if (::fstatat(cur_fd.get(), leaf.c_str(), &lst, AT_SYMLINK_NOFOLLOW) != 0) {
    throw std::invalid_argument("dropin_pack: pack path does not exist: '" + raw_str + "'");
  }
  if (S_ISLNK(lst.st_mode)) {
    throw std::invalid_argument("FS-0075: pack root must not be a symlink: '" + raw_str + "'");
  }
  const bool is_dir = S_ISDIR(lst.st_mode);
  const bool is_reg = S_ISREG(lst.st_mode);
  if (!is_dir && !is_reg) {
    throw std::invalid_argument(
        "FS-0075: pack root must be a regular file or directory (FIFO/socket/device forbidden): '" + raw_str + "'");
  }
  if (is_reg && lst.st_nlink != 1) {
    throw std::invalid_argument("FS-0075: hardlinked pack file (st_nlink=" + std::to_string(lst.st_nlink) +
                                ") forbidden: '" + raw_str + "'");
  }

  if (is_dir) {
    ScopedFd root_fd(::openat(cur_fd.get(), leaf.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
    if (!root_fd.valid()) {
      if (errno == ELOOP) {
        throw std::invalid_argument("FS-0075: pack root must not be a symlink: '" + raw_str + "'");
      }
      throw std::invalid_argument("dropin_pack: cannot open pack directory: '" + raw_str + "'");
    }
    struct stat rst{};
    if (::fstat(root_fd.get(), &rst) != 0 || !S_ISDIR(rst.st_mode) || rst.st_dev != lst.st_dev ||
        rst.st_ino != lst.st_ino) {
      throw std::invalid_argument("FS-0075: concurrent swap detected on pack directory root");
    }
    const std::string canon = fd_canonical_path(root_fd.get());
    enforce_root_policy(canon.empty() ? raw_str : canon);

    out.source_type = "directory";
    pack_hasher.update("DIR:", 4);
    walk_dirfd_contained(root_fd.get(), "", 0, tokenizer, options, out, corpus_tokens, l2_collect, pack_hasher);
  } else {
    const std::string parent_canon = fd_canonical_path(cur_fd.get());
    const std::string file_canon = parent_canon.empty() ? raw_str : (parent_canon + "/" + leaf);
    enforce_root_policy(file_canon);
    if (!is_ong_ext(raw_str)) {
      throw std::invalid_argument("dropin_pack: single-file --pack requires a .ong pack file: '" + raw_str + "'");
    }
    out.source_type = "ong_file";
    pack_hasher.update("ONG:", 4);
    std::string raw_bytes;
    std::uint64_t fsize = 0;
    const SafeReadStatus rs =
        read_contained_regular_file_at(cur_fd.get(), leaf.c_str(), options.max_ong_file_bytes, raw_bytes, fsize);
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

    const bool is_portable_ong2 =
        raw_bytes.size() >= ingine::open_ngram::kOng2Magic.size() &&
        std::memcmp(raw_bytes.data(), ingine::open_ngram::kOng2Magic.data(), ingine::open_ngram::kOng2Magic.size()) == 0;
    if (is_portable_ong2) {
      const auto ong2 = ingine::open_ngram::parse_ong2(
          std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(raw_bytes.data()), raw_bytes.size()));
      out.pack_id = ong2.metadata.pack_id;
      out.raw_ong_file_sha256 = ingine::sha256_hex(ingine::sha256_bytes(raw_bytes.data(), raw_bytes.size()));
      pack_hasher.update("ONG2_PORTABLE:", 14);
      pack_hasher.update(raw_bytes.data(), raw_bytes.size());
      std::vector<std::string> prefixes = ong2.metadata.bpe_boundary_prefixes;
      if (prefixes.empty()) prefixes.push_back("");
      for (const auto& sp : ong2.spans) {
        ++out.voi.total_seen;
        bool exact_banned = false;
        for (const auto& b : ong2.bans) {
          if ((b.flags & ingine::open_ngram::kBanFlagExactSpan) != 0u && !b.utf8.empty() &&
              sp.utf8.find(b.utf8) != std::string::npos) {
            exact_banned = true;
            break;
          }
        }
        if (exact_banned) {
          ++out.voi.red;
          record_decision(out.voi, options, sp.span_id, VoiTier::Red, "ong2_exact_ban", sp.utf8.size());
          continue;
        }
        if (contains_secret_content(sp.utf8)) {
          ++out.voi.red;
          ++out.voi.red_secrets;
          record_decision(out.voi, options, sp.span_id, VoiTier::Red, "secret", sp.utf8.size());
          continue;
        }
        if (contains_pack_prompt_injection(sp.utf8)) {
          ++out.voi.red;
          ++out.voi.red_quarantine_injection;
          record_decision(out.voi, options, sp.span_id, VoiTier::Red, "quarantine_injection", sp.utf8.size());
          continue;
        }
        ++out.voi.green;
        out.voi.green_bytes += sp.utf8.size();
        ++out.indexed_snippets;
        out.indexed_bytes += sp.utf8.size();
        record_decision(out.voi, options, sp.span_id, VoiTier::Green, "ong2_portable_span", sp.utf8.size());

        const std::string sp_sha = ingine::sha256_hex(ingine::sha256_bytes(sp.utf8.data(), sp.utf8.size()));
        l2_collect.extract_green_doc(sp.span_id, sp.utf8, sp_sha);

        for (const std::string& pfx : prefixes) {
          const std::string variant = pfx.empty() ? sp.utf8 : (pfx + sp.utf8);
          std::vector<std::int32_t> toks = tokenizer.encode(variant, /*special=*/false);
          if (!pfx.empty()) {
            const std::vector<std::int32_t> pfx_toks = tokenizer.encode(pfx, /*special=*/false);
            if (!pfx_toks.empty() && toks.size() > pfx_toks.size() &&
                std::equal(pfx_toks.begin(), pfx_toks.end(), toks.begin())) {
              toks.erase(toks.begin(), toks.begin() + static_cast<std::ptrdiff_t>(pfx_toks.size()));
            }
          }
          if (toks.size() >= static_cast<std::size_t>(options.ngram_min_n + 1)) {
            if (!corpus_tokens.empty() && corpus_tokens.back() >= 0) corpus_tokens.push_back(-1);
            for (std::int32_t tid : toks) {
              if (tid >= 0) corpus_tokens.push_back(tid);
            }
          }
        }
      }

      // Compile all ONG2 portable bans into eternal Dual-Polarity tombstones (B3a).
      // Choose the earliest split position per ban whose [min_n..max_n] suffix is unique across the pack's
      // bans so multi-ban packs sharing common prefixes (e.g. legacy_call_000..023) install 100% distinct
      // tombstones without collapsing onto a shared prefix.
      struct BanTokRow {
        const ingine::open_ngram::OpenNgramBan* ban = nullptr;
        std::vector<std::int32_t> toks;
      };
      std::vector<BanTokRow> ban_rows;
      ban_rows.reserve(ong2.bans.size());
      const std::size_t min_n = static_cast<std::size_t>(std::max(1, options.ngram_min_n));
      const std::size_t max_n = static_cast<std::size_t>(std::max(options.ngram_min_n, options.ngram_max_n));
      std::map<std::vector<std::int32_t>, std::size_t> suffix_doc_freq;
      for (const auto& b : ong2.bans) {
        if (b.utf8.empty()) continue;
        std::vector<std::int32_t> raw_toks = tokenizer.encode(b.utf8, /*special=*/false);
        std::vector<std::int32_t> clean_toks;
        clean_toks.reserve(raw_toks.size());
        for (std::int32_t tid : raw_toks) {
          if (tid >= 0) clean_toks.push_back(tid);
        }
        if (clean_toks.size() < min_n + 1u) continue;
        std::set<std::vector<std::int32_t>> row_suffixes;
        for (std::size_t pos = min_n; pos < clean_toks.size(); ++pos) {
          const std::size_t slen = std::min(max_n, pos);
          std::vector<std::int32_t> suf(clean_toks.begin() + static_cast<std::ptrdiff_t>(pos - slen),
                                        clean_toks.begin() + static_cast<std::ptrdiff_t>(pos));
          row_suffixes.insert(std::move(suf));
        }
        for (const auto& suf : row_suffixes) {
          ++suffix_doc_freq[suf];
        }
        ban_rows.push_back(BanTokRow{&b, std::move(clean_toks)});
      }
      std::map<std::pair<std::vector<std::int32_t>, std::int32_t>, std::size_t> pair_doc_freq;
      for (const auto& row : ban_rows) {
        std::set<std::pair<std::vector<std::int32_t>, std::int32_t>> row_pairs;
        for (std::size_t pos = min_n; pos < row.toks.size(); ++pos) {
          const std::size_t slen = std::min(max_n, pos);
          std::vector<std::int32_t> suf(row.toks.begin() + static_cast<std::ptrdiff_t>(pos - slen),
                                        row.toks.begin() + static_cast<std::ptrdiff_t>(pos));
          row_pairs.insert({std::move(suf), row.toks[pos]});
        }
        for (const auto& pr : row_pairs) ++pair_doc_freq[pr];
      }
      std::set<std::pair<std::vector<std::int32_t>, std::int32_t>> emitted_bans;
      for (const auto& row : ban_rows) {
        std::vector<std::int32_t> chosen_suf;
        std::int32_t chosen_tok = -1;
        // Pass 0: earliest unique (suffix, 1-byte ban_token) — immune to multi-byte BPE fallback splits.
        for (std::size_t pos = min_n; pos < row.toks.size(); ++pos) {
          const std::size_t slen = std::min(max_n, pos);
          std::vector<std::int32_t> suf(row.toks.begin() + static_cast<std::ptrdiff_t>(pos - slen),
                                        row.toks.begin() + static_cast<std::ptrdiff_t>(pos));
          const std::int32_t btok = row.toks[pos];
          const std::pair<std::vector<std::int32_t>, std::int32_t> key{suf, btok};
          const std::array<std::int32_t, 1> one_tok = {btok};
          if (pair_doc_freq[key] == 1u && !emitted_bans.count(key) && tokenizer.decode(one_tok).size() == 1u) {
            chosen_suf = std::move(suf);
            chosen_tok = btok;
            break;
          }
        }
        // Pass 1: earliest position with a ban-unique suffix not yet emitted.
        if (chosen_tok < 0) {
          for (std::size_t pos = min_n; pos < row.toks.size(); ++pos) {
            const std::size_t slen = std::min(max_n, pos);
            std::vector<std::int32_t> suf(row.toks.begin() + static_cast<std::ptrdiff_t>(pos - slen),
                                          row.toks.begin() + static_cast<std::ptrdiff_t>(pos));
            const std::int32_t btok = row.toks[pos];
            if (suffix_doc_freq[suf] == 1u && !emitted_bans.count({suf, btok})) {
              chosen_suf = std::move(suf);
              chosen_tok = btok;
              break;
            }
          }
        }
        // Pass 2: earliest un-emitted (suffix, ban_token) pair.
        if (chosen_tok < 0) {
          for (std::size_t pos = min_n; pos < row.toks.size(); ++pos) {
            const std::size_t slen = std::min(max_n, pos);
            std::vector<std::int32_t> suf(row.toks.begin() + static_cast<std::ptrdiff_t>(pos - slen),
                                          row.toks.begin() + static_cast<std::ptrdiff_t>(pos));
            const std::int32_t btok = row.toks[pos];
            if (!emitted_bans.count({suf, btok})) {
              chosen_suf = std::move(suf);
              chosen_tok = btok;
              break;
            }
          }
        }
        if (chosen_tok >= 0 && !chosen_suf.empty()) {
          emitted_bans.insert({chosen_suf, chosen_tok});
          PackBanEntry entry;
          entry.ban_id = row.ban->ban_id;
          entry.reason = row.ban->reason.empty() ? std::string("ong2_pack_ban") : row.ban->reason;
          entry.suffix_tokens = std::move(chosen_suf);
          entry.ban_token = chosen_tok;
          out.ong2_bans.push_back(std::move(entry));
        }
      }
      out.indexed_files = 1u;
    } else {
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
  }
#else
  throw std::invalid_argument("dropin_pack: Windows path traversal not implemented in this build");
#endif

  out.pack_sha256 = ingine::sha256_hex(pack_hasher.finish());
  out.l2_quarantined_entries = l2_collect.quarantined;
  out.l2_entries = l2_collect.to_vector();
  out.l2_has_entries = !out.l2_entries.empty();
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
      {"raw_ong_file_sha256", st.raw_ong_file_sha256},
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
        {"truncated_depth", st.voi.truncated_depth},
        {"truncated_depth_count", st.voi.truncated_depth_count},
        {"truncated_file_limit", st.voi.truncated_file_limit},
        {"truncated_file_limit_count", st.voi.truncated_file_limit_count},
        {"red_reasons",
         {{"symlink", st.voi.red_symlinks},
          {"hardlink", st.voi.red_hardlinks},
          {"special_file", st.voi.red_special_files},
          {"traversal", st.voi.red_traversal},
          {"ignored_dir", st.voi.red_ignored_dirs},
          {"binary", st.voi.red_binaries},
          {"secret", st.voi.red_secrets},
          {"quarantine_injection", st.voi.red_quarantine_injection},
          {"too_large_hard_cap", st.voi.red_too_large_hard_cap},
          {"invalid_utf8_filename", st.voi.red_invalid_utf8_filenames}}},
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
          {"tombstones_installed", st.l1_tombstones_installed},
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
