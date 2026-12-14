// Exact Deterministic 3-Layer Loop Detector for atlas-ingine (WP-5).
//
// Layer 1 (Exact Token-ID Consecutive Period Detector):
//   - O(1) amortized 4-gram open-addressed rolling index + direct p=1..3 checks.
//   - Exact token-for-token memcmp verification over consecutive periods p = 1..512 (zero hash false positives).
//   - Period-, code-fence-, whitespace-, and <think>-aware r_min thresholds (0% false trigger on real Python idioms).
//   - Optional opt-in #1165 strict 5-gram ring mode (strict_5gram=true).
// Layer 2 (Exact Tool-Call / JSON-Frame Cycle Detector):
//   - Self-contained FIPS 180-4 SHA-256 over canonical_name + '\0' + canonical_sorted_json(arguments).
//   - Catches consecutive identical in-turn calls (>= 2) and multi-turn (call, prev_tool_result) cycles (>= 3),
//     producing finish_reason = "tool_loop_detected".
// Layer 3 (Opt-In Latent SimHash Telemetry):
//   - 64-bit random-hyperplane SimHash over hidden states; strictly observability-only (never triggers blind kill).
//
// Actions: telemetry | ban | rollback | stop | escalate, emitting an exact auditable LoopWitness.
// Pure C++20 header (zero CUDA/HIP/POSIX/external-JSON dependencies): portable across CUDA, HIP, CPU, and MSVC.
#pragma once

#include "ingine/runtime_policy.h"
#include "ingine/stop_channel.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ingine::model {

enum class LoopAction : std::uint8_t {
  TelemetryOnly = 0,
  BanToken = 1,
  RollbackAndFork = 2,
  StopClean = 3,
  EscalateSnark = 4,
};

inline constexpr const char* to_string(LoopAction action) noexcept {
  switch (action) {
    case LoopAction::TelemetryOnly: return "telemetry";
    case LoopAction::BanToken: return "ban";
    case LoopAction::RollbackAndFork: return "rollback";
    case LoopAction::StopClean: return "stop";
    case LoopAction::EscalateSnark: return "escalate";
  }
  return "telemetry";
}

inline LoopAction parse_loop_action(std::string_view raw) {
  std::string s;
  s.reserve(raw.size());
  for (char c : raw) {
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
    char lc = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    s.push_back(lc == '-' ? '_' : lc);
  }
  if (s == "telemetry" || s == "telemetry_only" || s == "observe") return LoopAction::TelemetryOnly;
  if (s == "ban" || s == "ban_token") return LoopAction::BanToken;
  if (s == "rollback" || s == "rollback_and_fork" || s == "fork") return LoopAction::RollbackAndFork;
  if (s == "stop" || s == "stop_clean") return LoopAction::StopClean;
  if (s == "escalate" || s == "escalate_snark") return LoopAction::EscalateSnark;
  throw std::invalid_argument("invalid loop_action '" + std::string(raw) +
                              "' (expected 'telemetry', 'ban', 'rollback', 'stop', or 'escalate')");
}

enum class LoopLayer : std::uint8_t {
  None = 0,
  TokenPeriod = 1,
  ToolCycle = 2,
  LatentSimHash = 3,
};

inline constexpr const char* to_string(LoopLayer layer) noexcept {
  switch (layer) {
    case LoopLayer::TokenPeriod: return "token_period";
    case LoopLayer::ToolCycle: return "tool_cycle";
    case LoopLayer::LatentSimHash: return "latent_simhash";
    default: return "none";
  }
}

struct LoopDetectorConfig {
  PolicyMode mode = PolicyMode::Auto;
  LoopAction action = LoopAction::BanToken;
  int max_period = 512;
  int window_size = 4096;
  int max_bans_before_escalate = 3;
  int reentry_window = 32;
  bool strict_5gram = false;
  int strict_5gram_window = 256;
  int strict_5gram_repeats = 3;
  bool enable_latent_simhash = false;
  int simhash_hamming_threshold = 4;
  int simhash_min_repeats = 4;
  int tool_consecutive_threshold = 2;
  int tool_turn_threshold = 3;
  bool backend_supports_ban = true;
  bool backend_supports_rollback = false;

  constexpr bool enabled() const noexcept { return mode != PolicyMode::ForceOff; }
};

struct LoopTokenContext {
  bool in_thinking = false;
  bool in_code_fence = false;
  bool is_whitespace = false;
  bool is_divider = false;  // pure ASCII rule/banner chars (-, =, _, *) common in code comments
};

struct LoopWitness {
  bool detected = false;
  LoopLayer layer = LoopLayer::None;
  LoopAction action_taken = LoopAction::TelemetryOnly;
  int period = 0;
  std::size_t start_offset = 0;
  int repeats = 0;
  std::int32_t next_predicted_token = -1;
  std::string hash_sha256;
  std::string tool_name;
  std::string finish_reason;  // "loop_detected" | "tool_loop_detected" | ""
  std::string reason;
  int tokens_saved_estimate = 0;
  int simhash_hamming = -1;
  int ban_count = 0;
};

struct LoopStepDecision {
  bool triggered = false;
  bool should_stop = false;
  bool should_rollback = false;
  std::size_t rollback_to_generated_len = 0;
  std::optional<std::int32_t> ban_token;
  LoopAction action = LoopAction::TelemetryOnly;
  LoopWitness witness;
};

struct LoopGuardAggregateStats {
  std::uint64_t requests_monitored = 0;
  std::uint64_t tokens_checked = 0;
  std::uint64_t layer1_hits = 0;
  std::uint64_t layer2_hits = 0;
  std::uint64_t layer3_alerts = 0;
  std::uint64_t bans_applied = 0;
  std::uint64_t rollbacks_applied = 0;
  std::uint64_t stops_triggered = 0;
  std::uint64_t escalations_triggered = 0;
  std::uint64_t tokens_saved_estimate = 0;
};

// ---- Self-contained pure C++20 SHA-256 (FIPS 180-4) and Canonical JSON helpers --------------------------------

namespace loop_detail {

inline constexpr std::array<std::uint32_t, 64> kSha256K = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

inline constexpr std::uint32_t rotr32(std::uint32_t x, unsigned n) noexcept {
  return (x >> n) | (x << (32u - n));
}

inline std::string sha256_hex_bytes(const std::uint8_t* data, std::size_t len) {
  std::uint32_t h[8] = {
      0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
  };
  auto compress = [&](const std::uint8_t blk[64]) {
    std::uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<std::uint32_t>(blk[i * 4]) << 24) |
             (static_cast<std::uint32_t>(blk[i * 4 + 1]) << 16) |
             (static_cast<std::uint32_t>(blk[i * 4 + 2]) << 8) |
             static_cast<std::uint32_t>(blk[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      const std::uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const std::uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    std::uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      const std::uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
      const std::uint32_t ch = (e & f) ^ ((~e) & g);
      const std::uint32_t temp1 = hh + S1 + ch + kSha256K[static_cast<std::size_t>(i)] + w[i];
      const std::uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
      const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const std::uint32_t temp2 = S0 + maj;
      hh = g;
      g = f;
      f = e;
      e = d + temp1;
      d = c;
      c = b;
      b = a;
      a = temp1 + temp2;
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
  };

  std::size_t off = 0;
  while (off + 64 <= len) {
    compress(data + off);
    off += 64;
  }
  std::uint8_t tail[128] = {};
  const std::size_t rem = len - off;
  if (rem > 0) std::memcpy(tail, data + off, rem);
  tail[rem] = 0x80u;
  const std::size_t total_blocks = (rem + 1 + 8 <= 64) ? 1u : 2u;
  const std::uint64_t bit_len = static_cast<std::uint64_t>(len) * 8ull;
  const std::size_t len_pos = total_blocks * 64u - 8u;
  for (int i = 0; i < 8; ++i) {
    tail[len_pos + static_cast<std::size_t>(i)] = static_cast<std::uint8_t>((bit_len >> (56 - 8 * i)) & 0xFFu);
  }
  compress(tail);
  if (total_blocks == 2u) compress(tail + 64);

  static constexpr char kHex[] = "0123456789abcdef";
  std::string hex;
  hex.resize(64);
  for (int i = 0; i < 8; ++i) {
    for (int j = 0; j < 8; ++j) {
      hex[static_cast<std::size_t>(i * 8 + j)] = kHex[(h[i] >> (28 - 4 * j)) & 0xFu];
    }
  }
  return hex;
}

inline std::string sha256_hex(std::string_view s) {
  return sha256_hex_bytes(reinterpret_cast<const std::uint8_t*>(s.data()), s.size());
}

inline std::string sha256_hex_tokens(std::span<const std::int32_t> toks) {
  if (toks.empty()) return sha256_hex_bytes(nullptr, 0);
  // Little-endian portable serialization so hashes match across architectures.
  std::vector<std::uint8_t> buf(toks.size() * 4u);
  for (std::size_t i = 0; i < toks.size(); ++i) {
    const std::uint32_t u = static_cast<std::uint32_t>(toks[i]);
    buf[i * 4u + 0u] = static_cast<std::uint8_t>(u & 0xFFu);
    buf[i * 4u + 1u] = static_cast<std::uint8_t>((u >> 8) & 0xFFu);
    buf[i * 4u + 2u] = static_cast<std::uint8_t>((u >> 16) & 0xFFu);
    buf[i * 4u + 3u] = static_cast<std::uint8_t>((u >> 24) & 0xFFu);
  }
  return sha256_hex_bytes(buf.data(), buf.size());
}

inline constexpr int popcount64(std::uint64_t x) noexcept {
  int c = 0;
  while (x != 0ull) {
    x &= (x - 1ull);
    ++c;
  }
  return c;
}

inline constexpr std::uint64_t splitmix64(std::uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

// Lightweight dependency-free canonical JSON serializer (sorted object keys, compact separators).
// Falls back to trimmed raw text if the input is not valid JSON.
struct CanonicalJsonParser {
  std::string_view s;
  std::size_t pos = 0;
  bool ok = true;

  void skip_ws() noexcept {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) ++pos;
  }

  std::string parse_string_token() {
    if (pos >= s.size() || s[pos] != '"') {
      ok = false;
      return {};
    }
    const std::size_t start = pos++;
    while (pos < s.size()) {
      const char c = s[pos++];
      if (c == '\\') {
        if (pos >= s.size()) {
          ok = false;
          return {};
        }
        ++pos;
      } else if (c == '"') {
        return std::string(s.substr(start, pos - start));
      }
    }
    ok = false;
    return {};
  }

  std::string parse_value(int depth) {
    if (depth > 64) {
      ok = false;
      return {};
    }
    skip_ws();
    if (pos >= s.size()) {
      ok = false;
      return {};
    }
    const char c = s[pos];
    if (c == '"') return parse_string_token();
    if (c == '{') {
      ++pos;
      skip_ws();
      std::vector<std::pair<std::string, std::string>> items;
      if (pos < s.size() && s[pos] == '}') {
        ++pos;
        return "{}";
      }
      while (pos < s.size()) {
        skip_ws();
        std::string key = parse_string_token();
        if (!ok) return {};
        skip_ws();
        if (pos >= s.size() || s[pos] != ':') {
          ok = false;
          return {};
        }
        ++pos;
        std::string val = parse_value(depth + 1);
        if (!ok) return {};
        items.emplace_back(std::move(key), std::move(val));
        skip_ws();
        if (pos < s.size() && s[pos] == ',') {
          ++pos;
          continue;
        }
        if (pos < s.size() && s[pos] == '}') {
          ++pos;
          break;
        }
        ok = false;
        return {};
      }
      std::sort(items.begin(), items.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
      std::string out = "{";
      for (std::size_t i = 0; i < items.size(); ++i) {
        if (i > 0) out.push_back(',');
        out.append(items[i].first);
        out.push_back(':');
        out.append(items[i].second);
      }
      out.push_back('}');
      return out;
    }
    if (c == '[') {
      ++pos;
      skip_ws();
      std::string out = "[";
      if (pos < s.size() && s[pos] == ']') {
        ++pos;
        return "[]";
      }
      bool first = true;
      while (pos < s.size()) {
        std::string val = parse_value(depth + 1);
        if (!ok) return {};
        if (!first) out.push_back(',');
        first = false;
        out.append(val);
        skip_ws();
        if (pos < s.size() && s[pos] == ',') {
          ++pos;
          continue;
        }
        if (pos < s.size() && s[pos] == ']') {
          ++pos;
          break;
        }
        ok = false;
        return {};
      }
      out.push_back(']');
      return out;
    }
    if (s.compare(pos, 4, "true") == 0) {
      pos += 4;
      return "true";
    }
    if (s.compare(pos, 5, "false") == 0) {
      pos += 5;
      return "false";
    }
    if (s.compare(pos, 4, "null") == 0) {
      pos += 4;
      return "null";
    }
    // Number token
    const std::size_t start = pos;
    if (s[pos] == '-') ++pos;
    if (pos >= s.size() || !std::isdigit(static_cast<unsigned char>(s[pos]))) {
      ok = false;
      return {};
    }
    while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) ++pos;
    if (pos < s.size() && s[pos] == '.') {
      ++pos;
      if (pos >= s.size() || !std::isdigit(static_cast<unsigned char>(s[pos]))) {
        ok = false;
        return {};
      }
      while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) ++pos;
    }
    if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
      ++pos;
      if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) ++pos;
      if (pos >= s.size() || !std::isdigit(static_cast<unsigned char>(s[pos]))) {
        ok = false;
        return {};
      }
      while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) ++pos;
    }
    return std::string(s.substr(start, pos - start));
  }
};

inline std::string canonicalize_json_string(std::string_view raw) {
  std::size_t b = 0;
  std::size_t e = raw.size();
  while (b < e && (raw[b] == ' ' || raw[b] == '\t' || raw[b] == '\r' || raw[b] == '\n')) ++b;
  while (e > b && (raw[e - 1] == ' ' || raw[e - 1] == '\t' || raw[e - 1] == '\r' || raw[e - 1] == '\n')) --e;
  const std::string_view trimmed = raw.substr(b, e - b);
  if (trimmed.empty()) return "{}";
  CanonicalJsonParser p{trimmed, 0, true};
  std::string out = p.parse_value(0);
  p.skip_ws();
  if (p.ok && p.pos == trimmed.size()) return out;
  return std::string(trimmed);
}

inline std::uint64_t hash_4gram(std::int32_t a, std::int32_t b, std::int32_t c, std::int32_t d) noexcept {
  std::uint64_t h = splitmix64(static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)));
  h ^= splitmix64(static_cast<std::uint64_t>(static_cast<std::uint32_t>(b)) + 0x100000001b3ull);
  h ^= splitmix64(static_cast<std::uint64_t>(static_cast<std::uint32_t>(c)) + 0x20000000367ull);
  h ^= splitmix64(static_cast<std::uint64_t>(static_cast<std::uint32_t>(d)) + 0x3000000051bull);
  return h == 0ull ? 1ull : h;
}

inline std::uint64_t hash_5gram(std::int32_t a, std::int32_t b, std::int32_t c, std::int32_t d,
                                std::int32_t e) noexcept {
  std::uint64_t h = hash_4gram(a, b, c, d);
  h ^= splitmix64(static_cast<std::uint64_t>(static_cast<std::uint32_t>(e)) + 0x400000006cfull);
  return h == 0ull ? 1ull : h;
}

inline std::size_t next_pow2(std::size_t v) noexcept {
  std::size_t p = 1;
  while (p < v && p < (std::size_t(1) << 20)) p <<= 1;
  return p;
}

}  // namespace loop_detail

// Optional token-text classifier tracking markdown ``` code fences and pure-whitespace/box-drawing tokens.
class TokenTextClassifier {
 public:
  void reset() noexcept {
    in_code_fence_ = false;
    pending_backticks_ = 0;
  }

  LoopTokenContext classify(std::string_view token_bytes, bool in_thinking = false) noexcept {
    bool ws = !token_bytes.empty();
    bool div = !token_bytes.empty();
    bool saw_div_char = false;
    for (unsigned char ch : token_bytes) {
      if (ch == '`') {
        ++pending_backticks_;
        if (pending_backticks_ == 3) {
          in_code_fence_ = !in_code_fence_;
          pending_backticks_ = 0;
        }
        ws = false;
        div = false;
      } else {
        pending_backticks_ = 0;
        const bool is_ws_ch = (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n');
        const bool is_div_ch = (ch == '-' || ch == '=' || ch == '_' || ch == '*');
        if (!is_ws_ch) ws = false;
        if (!is_ws_ch && !is_div_ch) div = false;
        if (is_div_ch) saw_div_char = true;
      }
    }
    return LoopTokenContext{in_thinking, in_code_fence_, ws, div && saw_div_char};
  }

  bool in_code_fence() const noexcept { return in_code_fence_; }

 private:
  bool in_code_fence_ = false;
  int pending_backticks_ = 0;
};

// ---- Layer 1: Exact Token-ID Consecutive Period Detector (O(1) amortized, zero hash false positives) ----------

class ExactTokenLoopDetector {
 public:
  explicit ExactTokenLoopDetector(LoopDetectorConfig cfg = {}) : cfg_(sanitize(cfg)) {
    if (cfg_.enabled()) init_table();
  }

  void reset() {
    tokens_.clear();
    flags_.clear();
    bans_applied_ = 0;
    rollbacks_applied_ = 0;
    layer1_hits_ = 0;
    last_ban_offset_ = kNoOffset;
    last_banned_token_ = -1;
    last_witness_ = LoopWitness{};
    rebuilds_ = 0;
    active_entries_ = 0;
    if (cfg_.enabled()) {
      ++epoch_;
      if (epoch_ == 0u) {
        for (auto& b : table_) b.epoch = 0u;
        epoch_ = 1u;
      }
      if (cfg_.strict_5gram) five_gram_ring_.clear();
    }
  }

  // Rewinds internal token history and indices cleanly after a KV RollbackAndFork action.
  void rollback(std::size_t new_generated_len) {
    if (new_generated_len >= tokens_.size()) return;
    tokens_.resize(new_generated_len);
    flags_.resize(new_generated_len);
    if (last_ban_offset_ != kNoOffset && last_ban_offset_ > new_generated_len) {
      last_ban_offset_ = (new_generated_len > 0u) ? new_generated_len : kNoOffset;
    }
    if (cfg_.enabled()) {
      rebuild_table_from_tail(/*include_last=*/true);
      if (cfg_.strict_5gram) rebuild_five_gram_ring_from_tail();
    }
  }

  const LoopDetectorConfig& config() const noexcept { return cfg_; }
  std::size_t generated_count() const noexcept { return tokens_.size(); }
  int bans_applied() const noexcept { return bans_applied_; }
  int rollbacks_applied() const noexcept { return rollbacks_applied_; }
  int layer1_hits() const noexcept { return layer1_hits_; }
  const LoopWitness& last_witness() const noexcept { return last_witness_; }

  // Processes one generated token in O(1) amortized time.
  // When PolicyMode::ForceOff, returns an empty decision immediately with zero allocations and zero table touches.
  LoopStepDecision push(std::int32_t tok, LoopTokenContext ctx = {}) {
    LoopStepDecision decision;
    if (!cfg_.enabled()) return decision;

    if (table_.empty()) init_table();

    const std::size_t pos = tokens_.size();
    tokens_.push_back(tok);
    const std::uint8_t fl = static_cast<std::uint8_t>((ctx.in_thinking ? 1u : 0u) |
                                                      (ctx.in_code_fence ? 2u : 0u) |
                                                      (ctx.is_whitespace ? 4u : 0u) |
                                                      (ctx.is_divider ? 8u : 0u));
    flags_.push_back(fl);
    const std::size_t n = tokens_.size();

    // Optional #1165 FiveGramRingLoopGuard strict compatibility mode.
    std::optional<LoopWitness> detected_witness;
    if (cfg_.strict_5gram) {
      detected_witness = check_strict_5gram(pos);
    }

    // 1. Direct O(1) exact checks for ultra-short periods p = 1, 2, 3 (no hash lookup needed).
    if (!detected_witness) {
      for (int p = 1; p <= 3 && p <= cfg_.max_period; ++p) {
        if (n >= static_cast<std::size_t>(p * 2) &&
            tokens_[n - 1] == tokens_[n - 1 - static_cast<std::size_t>(p)]) {
          const int reps = count_exact_consecutive_periods(p);
          const bool cf = ctx.in_code_fence || period_in_code_fence(p);
          const bool ws = period_is_whitespace(p);
          const bool dv = period_is_divider(p);
          if (reps >= required_repeats(p, ctx.in_thinking, cf, ws, dv) &&
              meets_min_span(p, reps, cf, ws, dv)) {
            detected_witness = make_witness(p, reps, "exact_token_period_p" + std::to_string(p));
            break;
          }
        }
      }
    }

    // 2. O(1) 4-gram rolling hash candidate lookup + exact memcmp verification for p = 4..max_period.
    // Always update the 4-gram index even if p=1..3 or strict_5gram already matched, so BanToken /
    // TelemetryOnly continuations never lose index history.
    if (n >= 4u) {
      const std::int32_t g0 = tokens_[n - 4u];
      const std::int32_t g1 = tokens_[n - 3u];
      const std::int32_t g2 = tokens_[n - 2u];
      const std::int32_t g3 = tokens_[n - 1u];
      const std::uint64_t h = loop_detail::hash_4gram(g0, g1, g2, g3);

      // Compact stale entries periodically so open-addressed load stays <= 0.35 even at 1M+ tokens.
      if (active_entries_ * 3u >= table_.size()) {
        rebuild_table_from_tail(/*include_last=*/false);
      }

      Bucket* b = find_or_insert_bucket(h, g0, g1, g2, g3);
      if (b != nullptr) {
        int best_p = 0;
        int best_reps = 0;
        if (!detected_witness) {
          const std::size_t stored = b->count;
          for (std::size_t k = 0; k < stored; ++k) {
            const std::size_t idx = (static_cast<std::size_t>(b->head) + kRingSize - 1u - k) & (kRingSize - 1u);
            const std::size_t prev = static_cast<std::size_t>(b->pos_ring[idx]);
            if (prev >= pos) continue;
            const std::size_t diff = pos - prev;
            if (diff < 4u) continue;
            if (diff > static_cast<std::size_t>(cfg_.max_period)) break;  // older entries are strictly further away
            const int p = static_cast<int>(diff);
            if (n < static_cast<std::size_t>(p * 2)) continue;
            const int reps = count_exact_consecutive_periods(p);
            const bool cf = ctx.in_code_fence || period_in_code_fence(p);
            const bool ws = period_is_whitespace(p);
            const bool dv = period_is_divider(p);
            if (reps >= required_repeats(p, ctx.in_thinking, cf, ws, dv) &&
                meets_min_span(p, reps, cf, ws, dv)) {
              best_p = p;
              best_reps = reps;
              break;
            }
          }
        }

        // Record current occurrence in the bucket ring.
        b->pos_ring[b->head] = static_cast<std::uint32_t>(pos);
        b->head = static_cast<std::uint8_t>((b->head + 1u) & (kRingSize - 1u));
        if (b->count < kRingSize) ++b->count;
        b->latest_pos = static_cast<std::uint32_t>(pos);

        if (!detected_witness && best_p > 0) {
          detected_witness = make_witness(best_p, best_reps, "exact_token_period_p" + std::to_string(best_p));
        }
      }
    }

    if (detected_witness) {
      return apply_action(*detected_witness, n);
    }

    return decision;
  }

  // Exact period- and channel-aware repetition thresholds (Audit §3.2).
  static constexpr int required_repeats(int p, bool in_thinking, bool in_code_fence, bool whitespace_period,
                                        bool divider_period = false) noexcept {
    if (p <= 1) {
      if (divider_period && in_code_fence) return 96;
      return (in_code_fence || whitespace_period || divider_period) ? 16 : 8;
    }
    if (p <= 4) {
      if (divider_period && in_code_fence) return 48;
      return (in_code_fence || whitespace_period || divider_period) ? 8 : 5;
    }
    if (p <= 16) return in_code_fence ? 4 : 3;
    if (p <= 64) {
      if (in_thinking && p >= 32 && !in_code_fence) return 2;
      return 3;
    }
    return 2;
  }

  static constexpr bool meets_min_span(int p, int reps, bool in_code_fence, bool whitespace_period,
                                       bool divider_period = false) noexcept {
    const int span = reps * p;
    if (divider_period) {
      return span >= (in_code_fence ? 96 : 16);
    }
    if (whitespace_period) {
      return span >= (p <= 1 ? 16 : 32);
    }
    if (p >= 5 && p <= 16) {
      return span >= 24;
    }
    return true;
  }

 private:
  static constexpr std::size_t kRingSize = 8;
  static constexpr std::size_t kNoOffset = std::numeric_limits<std::size_t>::max();

  struct Bucket {
    std::uint64_t hash = 0;
    std::int32_t gram[4] = {};
    std::uint32_t pos_ring[kRingSize] = {};
    std::uint32_t latest_pos = 0;
    std::uint32_t epoch = 0;
    std::uint8_t head = 0;
    std::uint8_t count = 0;
  };

  static LoopDetectorConfig sanitize(LoopDetectorConfig cfg) noexcept {
    if (cfg.max_period < 1) cfg.max_period = 1;
    if (cfg.max_period > 2048) cfg.max_period = 2048;
    if (cfg.window_size < cfg.max_period * 2) cfg.window_size = cfg.max_period * 2;
    if (cfg.max_bans_before_escalate < 1) cfg.max_bans_before_escalate = 1;
    if (cfg.reentry_window < 1) cfg.reentry_window = 1;
    if (cfg.strict_5gram_window < 16) cfg.strict_5gram_window = 16;
    if (cfg.strict_5gram_repeats < 2) cfg.strict_5gram_repeats = 2;
    return cfg;
  }

  void init_table() {
    const std::size_t sz = loop_detail::next_pow2(std::max<std::size_t>(2048u, static_cast<std::size_t>(cfg_.max_period) * 4u));
    table_.assign(sz, Bucket{});
    table_mask_ = sz - 1u;
    epoch_ = 1u;
    active_entries_ = 0u;
  }

  Bucket* find_or_insert_bucket(std::uint64_t h, std::int32_t g0, std::int32_t g1, std::int32_t g2,
                                std::int32_t g3) noexcept {
    std::size_t slot = static_cast<std::size_t>(h) & table_mask_;
    for (std::size_t probe = 0; probe < table_.size(); ++probe) {
      Bucket& b = table_[slot];
      if (b.epoch != epoch_) {
        b.epoch = epoch_;
        b.hash = h;
        b.gram[0] = g0;
        b.gram[1] = g1;
        b.gram[2] = g2;
        b.gram[3] = g3;
        b.head = 0;
        b.count = 0;
        b.latest_pos = 0;
        ++active_entries_;
        return &b;
      }
      if (b.hash == h && b.gram[0] == g0 && b.gram[1] == g1 && b.gram[2] == g2 && b.gram[3] == g3) {
        return &b;
      }
      slot = (slot + 1u) & table_mask_;
    }
    return nullptr;
  }

  void rebuild_table_from_tail(bool include_last) {
    ++rebuilds_;
    ++epoch_;
    if (epoch_ == 0u) {
      for (auto& b : table_) b.epoch = 0u;
      epoch_ = 1u;
    }
    active_entries_ = 0u;
    const std::size_t n = tokens_.size();
    if (n < 4u) return;
    // Only positions within the last `max_period` tokens can serve as candidate predecessors for future tokens.
    const std::size_t keep_span = static_cast<std::size_t>(cfg_.max_period) + 4u;
    const std::size_t start_pos = (n > keep_span) ? (n - keep_span) : 3u;
    const std::size_t first_end = std::max<std::size_t>(3u, start_pos);
    const std::size_t end_excl = include_last ? n : (n - 1u);
    for (std::size_t p = first_end; p < end_excl; ++p) {
      const std::int32_t g0 = tokens_[p - 3u];
      const std::int32_t g1 = tokens_[p - 2u];
      const std::int32_t g2 = tokens_[p - 1u];
      const std::int32_t g3 = tokens_[p];
      const std::uint64_t h = loop_detail::hash_4gram(g0, g1, g2, g3);
      if (Bucket* b = find_or_insert_bucket(h, g0, g1, g2, g3)) {
        b->pos_ring[b->head] = static_cast<std::uint32_t>(p);
        b->head = static_cast<std::uint8_t>((b->head + 1u) & (kRingSize - 1u));
        if (b->count < kRingSize) ++b->count;
        b->latest_pos = static_cast<std::uint32_t>(p);
      }
    }
  }

  int count_exact_consecutive_periods(int p) const noexcept {
    const std::size_t n = tokens_.size();
    const std::size_t ps = static_cast<std::size_t>(p);
    const std::size_t bytes = ps * sizeof(std::int32_t);
    const std::int32_t* tail = tokens_.data() + (n - ps);
    int reps = 1;
    while (n >= static_cast<std::size_t>(reps + 1) * ps) {
      const std::int32_t* cmp = tokens_.data() + (n - static_cast<std::size_t>(reps + 1) * ps);
      if (std::memcmp(cmp, tail, bytes) != 0) break;
      ++reps;
    }
    return reps;
  }

  bool period_in_code_fence(int p) const noexcept {
    const std::size_t n = flags_.size();
    const std::size_t ps = static_cast<std::size_t>(p);
    if (n < ps) return false;
    for (std::size_t i = n - ps; i < n; ++i) {
      if ((flags_[i] & 2u) != 0u) return true;
    }
    return false;
  }

  bool period_is_whitespace(int p) const noexcept {
    const std::size_t n = flags_.size();
    const std::size_t ps = static_cast<std::size_t>(p);
    if (n < ps || ps == 0u) return false;
    for (std::size_t i = n - ps; i < n; ++i) {
      if ((flags_[i] & 4u) == 0u) return false;
    }
    return true;
  }

  bool period_is_divider(int p) const noexcept {
    const std::size_t n = flags_.size();
    const std::size_t ps = static_cast<std::size_t>(p);
    if (n < ps || ps == 0u) return false;
    bool any_div = false;
    for (std::size_t i = n - ps; i < n; ++i) {
      if ((flags_[i] & (4u | 8u)) == 0u) return false;
      if ((flags_[i] & 8u) != 0u) any_div = true;
    }
    return any_div;
  }

  void rebuild_five_gram_ring_from_tail() {
    five_gram_ring_.clear();
    const std::size_t n = tokens_.size();
    if (n < 5u) return;
    const std::size_t win = static_cast<std::size_t>(cfg_.strict_5gram_window);
    const std::size_t start_pos = (n > win + 4u) ? (n - win) : 4u;
    const std::size_t first_end = std::max<std::size_t>(4u, start_pos);
    for (std::size_t p = first_end; p < n; ++p) {
      const std::uint64_t h =
          loop_detail::hash_5gram(tokens_[p - 4u], tokens_[p - 3u], tokens_[p - 2u], tokens_[p - 1u], tokens_[p]);
      five_gram_ring_[h].push_back(p);
    }
  }

  std::optional<LoopWitness> check_strict_5gram(std::size_t pos) {
    const std::size_t n = tokens_.size();
    if (n < 5u || pos < 4u || pos >= n) return std::nullopt;
    const std::int32_t g0 = tokens_[n - 5u];
    const std::int32_t g1 = tokens_[n - 4u];
    const std::int32_t g2 = tokens_[n - 3u];
    const std::int32_t g3 = tokens_[n - 2u];
    const std::int32_t g4 = tokens_[n - 1u];
    const std::uint64_t h = loop_detail::hash_5gram(g0, g1, g2, g3, g4);
    auto& list = five_gram_ring_[h];
    // Prune stale/out-of-bounds occurrences outside strict_5gram_window.
    const std::size_t win = static_cast<std::size_t>(cfg_.strict_5gram_window);
    std::size_t exact_matches = 0;
    std::size_t prev_exact = kNoOffset;
    std::size_t first_exact = kNoOffset;
    std::size_t write_idx = 0;
    for (std::size_t i = 0; i < list.size(); ++i) {
      const std::size_t prev = list[i];
      if (prev < 4u || prev >= pos || prev >= n) continue;
      if (pos > win && prev < pos - win) continue;
      list[write_idx++] = prev;
      if (tokens_[prev - 4u] == g0 && tokens_[prev - 3u] == g1 && tokens_[prev - 2u] == g2 &&
          tokens_[prev - 1u] == g3 && tokens_[prev] == g4) {
        if (first_exact == kNoOffset) first_exact = prev;
        prev_exact = prev;
        ++exact_matches;
      }
    }
    list.resize(write_idx);
    list.push_back(pos);
    const int total_occ = static_cast<int>(exact_matches) + 1;
    if (n >= 16u && total_occ >= cfg_.strict_5gram_repeats && prev_exact != kNoOffset && pos > prev_exact) {
      const int p = static_cast<int>(pos - prev_exact);
      LoopWitness w;
      w.detected = true;
      w.layer = LoopLayer::TokenPeriod;
      w.period = p;
      w.start_offset = (first_exact >= 4u) ? (first_exact - 4u) : 0u;
      w.repeats = total_occ;
      w.next_predicted_token = (prev_exact + 1u < n) ? tokens_[prev_exact + 1u] : tokens_[n - static_cast<std::size_t>(p)];
      const std::span<const std::int32_t> unit(tokens_.data() + (n - std::min<std::size_t>(static_cast<std::size_t>(p), n)),
                                               std::min<std::size_t>(static_cast<std::size_t>(p), n));
      w.hash_sha256 = loop_detail::sha256_hex_tokens(unit);
      w.reason = "strict_5gram_ring_repeat";
      w.tokens_saved_estimate = std::max(p, 16);
      return w;
    }
    return std::nullopt;
  }

  LoopWitness make_witness(int p, int reps, std::string reason) const {
    const std::size_t n = tokens_.size();
    const std::size_t ps = static_cast<std::size_t>(p);
    LoopWitness w;
    w.detected = true;
    w.layer = LoopLayer::TokenPeriod;
    w.period = p;
    w.repeats = reps;
    const std::size_t total_span = static_cast<std::size_t>(reps) * ps;
    w.start_offset = (n >= total_span) ? (n - total_span) : 0u;
    w.next_predicted_token = tokens_[n - ps];
    w.hash_sha256 = loop_detail::sha256_hex_tokens(std::span<const std::int32_t>(tokens_.data() + (n - ps), ps));
    w.reason = std::move(reason);
    w.tokens_saved_estimate = std::max(p * 2, 16);
    return w;
  }

  LoopStepDecision apply_action(LoopWitness w, std::size_t n) {
    ++layer1_hits_;
    LoopStepDecision d;
    d.triggered = true;

    LoopAction eff = cfg_.action;
    if (eff == LoopAction::BanToken) {
      if (!cfg_.backend_supports_ban) {
        eff = cfg_.backend_supports_rollback ? LoopAction::RollbackAndFork : LoopAction::StopClean;
        w.reason += ";escalated_ban_unsupported";
      } else {
        const bool rapid_reentry =
            (last_ban_offset_ != kNoOffset) && (n > last_ban_offset_) &&
            ((n - last_ban_offset_) <= static_cast<std::size_t>(cfg_.reentry_window));
        if (bans_applied_ >= cfg_.max_bans_before_escalate || rapid_reentry) {
          eff = cfg_.backend_supports_rollback ? LoopAction::RollbackAndFork : LoopAction::StopClean;
          w.reason += rapid_reentry ? ";escalated_reentry" : ";escalated_max_bans";
        }
      }
    }
    if (eff == LoopAction::RollbackAndFork) {
      if (!cfg_.backend_supports_rollback) {
        eff = LoopAction::StopClean;
        w.reason += ";escalated_rollback_unsupported";
      } else if (rollbacks_applied_ >= cfg_.max_bans_before_escalate) {
        eff = LoopAction::StopClean;
        w.reason += ";escalated_max_rollbacks";
      }
    }

    w.action_taken = eff;
    d.action = eff;

    switch (eff) {
      case LoopAction::TelemetryOnly:
        break;
      case LoopAction::BanToken:
        ++bans_applied_;
        last_ban_offset_ = n;
        last_banned_token_ = w.next_predicted_token;
        d.ban_token = w.next_predicted_token;
        break;
      case LoopAction::RollbackAndFork:
        ++rollbacks_applied_;
        if (cfg_.backend_supports_ban) {
          ++bans_applied_;
          last_ban_offset_ = n;
          last_banned_token_ = w.next_predicted_token;
          d.ban_token = w.next_predicted_token;
        }
        d.should_rollback = true;
        d.rollback_to_generated_len =
            std::min<std::size_t>(n, w.start_offset + static_cast<std::size_t>(std::max(1, w.period)));
        break;
      case LoopAction::StopClean:
        d.should_stop = true;
        w.finish_reason = "loop_detected";
        break;
      case LoopAction::EscalateSnark:
        d.should_stop = true;
        w.finish_reason = "loop_detected";
        break;
    }

    w.ban_count = bans_applied_;
    last_witness_ = w;
    d.witness = std::move(w);
    return d;
  }

  LoopDetectorConfig cfg_;
  std::vector<std::int32_t> tokens_;
  std::vector<std::uint8_t> flags_;
  std::vector<Bucket> table_;
  std::size_t table_mask_ = 0;
  std::uint32_t epoch_ = 1;
  std::size_t active_entries_ = 0;
  std::size_t rebuilds_ = 0;
  int bans_applied_ = 0;
  int rollbacks_applied_ = 0;
  int layer1_hits_ = 0;
  std::size_t last_ban_offset_ = kNoOffset;
  std::int32_t last_banned_token_ = -1;
  LoopWitness last_witness_;
  std::unordered_map<std::uint64_t, std::vector<std::size_t>> five_gram_ring_;
};

// ---- Layer 2: Exact Tool-Call / JSON-Frame Cycle Detector -----------------------------------------------------

class ExactToolLoopDetector {
 public:
  explicit ExactToolLoopDetector(LoopDetectorConfig cfg = {}) : cfg_(cfg) {}

  void reset() {
    prev_in_turn_hash_.clear();
    consecutive_in_turn_ = 0;
    last_turn_result_hash_.clear();
    turn_pair_counts_.clear();
    last_witness_ = LoopWitness{};
    hits_ = 0;
  }

  static std::string canonical_call_hash(std::string_view tool_name, std::string_view raw_args_json) {
    const std::string canon_args = loop_detail::canonicalize_json_string(raw_args_json);
    std::string payload;
    payload.reserve(tool_name.size() + 1u + canon_args.size());
    payload.append(tool_name);
    payload.push_back('\0');
    payload.append(canon_args);
    return loop_detail::sha256_hex(payload);
  }

  static std::string canonical_result_hash(std::string_view result_text) {
    return loop_detail::sha256_hex(result_text);
  }

  // Records a historical (assistant tool call, subsequent tool result) turn from messages[] before decode.
  void prime_history(std::string_view tool_name, std::string_view raw_args_json, std::string_view result_text) {
    if (!cfg_.enabled()) return;
    const std::string h_call = canonical_call_hash(tool_name, raw_args_json);
    const std::string h_res = canonical_result_hash(result_text);
    const std::string pair_key = h_call + ":" + h_res;
    ++turn_pair_counts_[pair_key];
    last_turn_result_hash_ = h_res;
  }

  // Observes a completed tool call emitted during the current turn.
  // Returns a LoopStepDecision with finish_reason="tool_loop_detected" on cycle.
  LoopStepDecision observe(std::string_view tool_name, std::string_view raw_args_json, std::size_t call_index) {
    LoopStepDecision decision;
    if (!cfg_.enabled()) return decision;

    const std::string h_call = canonical_call_hash(tool_name, raw_args_json);
    if (h_call == prev_in_turn_hash_) {
      ++consecutive_in_turn_;
    } else {
      prev_in_turn_hash_ = h_call;
      consecutive_in_turn_ = 1;
    }

    int multi_turn_count = 0;
    if (!last_turn_result_hash_.empty()) {
      const std::string pair_key = h_call + ":" + last_turn_result_hash_;
      const auto it = turn_pair_counts_.find(pair_key);
      multi_turn_count = (it != turn_pair_counts_.end() ? it->second : 0) + 1;
    }

    const bool hit_in_turn = (consecutive_in_turn_ >= std::max(2, cfg_.tool_consecutive_threshold));
    const bool hit_multi_turn = (multi_turn_count >= std::max(2, cfg_.tool_turn_threshold));
    if (!hit_in_turn && !hit_multi_turn) return decision;

    ++hits_;
    LoopWitness w;
    w.detected = true;
    w.layer = LoopLayer::ToolCycle;
    w.period = 1;
    w.start_offset = call_index;
    w.repeats = hit_in_turn ? consecutive_in_turn_ : multi_turn_count;
    w.hash_sha256 = h_call;
    w.tool_name = std::string(tool_name);
    w.reason = hit_in_turn ? "consecutive_identical_canonical_tool_call"
                           : "multi_turn_identical_tool_call_and_result";
    w.tokens_saved_estimate = 64;

    if (cfg_.action == LoopAction::TelemetryOnly) {
      w.action_taken = LoopAction::TelemetryOnly;
      decision.action = LoopAction::TelemetryOnly;
      decision.should_stop = false;
    } else {
      w.action_taken = LoopAction::StopClean;
      w.finish_reason = "tool_loop_detected";
      decision.action = LoopAction::StopClean;
      decision.should_stop = true;
    }
    decision.triggered = true;
    last_witness_ = w;
    decision.witness = std::move(w);
    return decision;
  }

  int hits() const noexcept { return hits_; }
  const LoopWitness& last_witness() const noexcept { return last_witness_; }

 private:
  LoopDetectorConfig cfg_;
  std::string prev_in_turn_hash_;
  int consecutive_in_turn_ = 0;
  std::string last_turn_result_hash_;
  std::unordered_map<std::string, int> turn_pair_counts_;
  int hits_ = 0;
  LoopWitness last_witness_;
};

// ---- Layer 3: Opt-In Latent SimHash Telemetry (Observability-Only — NEVER triggers hard kill) -----------------

class LatentSimHashObserver {
 public:
  explicit LatentSimHashObserver(LoopDetectorConfig cfg = {}) : cfg_(cfg) {}

  void reset() {
    ring_.clear();
    consecutive_close_ = 0;
    alerts_ = 0;
    last_witness_ = LoopWitness{};
  }

  static std::uint64_t compute_simhash(std::span<const float> hidden) noexcept {
    if (hidden.empty()) return 0ull;
    const std::size_t n = hidden.size();
    const std::size_t step = (n > 256u) ? (n / 256u) : 1u;
    std::uint64_t sig = 0ull;
    for (int bit = 0; bit < 64; ++bit) {
      float acc = 0.0f;
      std::uint64_t seed = loop_detail::splitmix64(0x6d2b79f5a5a5a5a5ull ^ static_cast<std::uint64_t>(bit) * 0x9e3779b97f4a7c15ull);
      for (std::size_t i = 0; i < n; i += step) {
        const std::uint64_t r = loop_detail::splitmix64(seed + static_cast<std::uint64_t>(i));
        acc += ((r & 1ull) != 0ull) ? hidden[i] : -hidden[i];
      }
      if (acc >= 0.0f) sig |= (1ull << bit);
    }
    return sig;
  }

  // Strictly observability-only: returns a LoopStepDecision with should_stop=false ALWAYS.
  LoopStepDecision observe(std::span<const float> hidden, std::size_t step_offset) {
    LoopStepDecision decision;
    if (!cfg_.enabled() || !cfg_.enable_latent_simhash || hidden.empty()) return decision;

    const std::uint64_t sig = compute_simhash(hidden);
    int best_hamming = 65;
    int best_period = 0;
    const std::size_t max_lookback = std::min<std::size_t>(ring_.size(), 64u);
    for (std::size_t lag = 1; lag <= max_lookback; ++lag) {
      const std::uint64_t prev = ring_[ring_.size() - lag];
      const int h = loop_detail::popcount64(sig ^ prev);
      if (h < best_hamming) {
        best_hamming = h;
        best_period = static_cast<int>(lag);
      }
    }
    ring_.push_back(sig);
    if (ring_.size() > 128u) ring_.erase(ring_.begin());

    if (best_hamming <= cfg_.simhash_hamming_threshold) {
      ++consecutive_close_;
    } else {
      consecutive_close_ = 0;
    }

    if (consecutive_close_ >= std::max(2, cfg_.simhash_min_repeats)) {
      ++alerts_;
      LoopWitness w;
      w.detected = true;
      w.layer = LoopLayer::LatentSimHash;
      w.action_taken = LoopAction::TelemetryOnly;  // Layer 3 NEVER kills generation
      w.period = best_period;
      w.start_offset = step_offset;
      w.repeats = consecutive_close_;
      w.simhash_hamming = best_hamming;
      static constexpr char kHex[] = "0123456789abcdef";
      w.hash_sha256.resize(16);
      for (int i = 0; i < 16; ++i) {
        w.hash_sha256[static_cast<std::size_t>(i)] = kHex[(sig >> (60 - 4 * i)) & 0xFu];
      }
      w.reason = "latent_simhash_oscillation_telemetry_only";
      last_witness_ = w;
      decision.triggered = true;
      decision.should_stop = false;      // invariant: Layer 3 NEVER hard-stops
      decision.should_rollback = false;  // invariant: Layer 3 NEVER rolls back
      decision.action = LoopAction::TelemetryOnly;
      decision.witness = std::move(w);
    }
    return decision;
  }

  int alerts() const noexcept { return alerts_; }
  const LoopWitness& last_witness() const noexcept { return last_witness_; }

 private:
  LoopDetectorConfig cfg_;
  std::vector<std::uint64_t> ring_;
  int consecutive_close_ = 0;
  int alerts_ = 0;
  LoopWitness last_witness_;
};

}  // namespace ingine::model
