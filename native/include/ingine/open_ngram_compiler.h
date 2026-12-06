// Open N-Gram v2 (.ong) lazy local compiler, tokenizer-pinned (.ongc) disk cache loader,
// and boundary-safe BPE suffix matcher (defending against Study 1363 BPE-shatter AT_O03/AT_O04).
//
// Pure C++20 header with zero CUDA/HIP dependencies. Integrates directly with ingine::text::Tokenizer
// and ingine::model::NgramCorpusRing / SuffixNgramDrafter / verify_ngram_drafts.
#pragma once

#include "ingine/ngram_drafter.h"
#include "ingine/open_ngram_format.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <sys/stat.h>
#endif

namespace ingine::open_ngram {

// Read-only abstract tokenizer interface (works with ingine::text::Tokenizer or custom test tokenizers).
class ITokenizerView {
 public:
  virtual ~ITokenizerView() = default;
  [[nodiscard]] virtual std::string tokenizer_sha256() const = 0;
  [[nodiscard]] virtual std::size_t vocab_size() const = 0;
  [[nodiscard]] virtual std::vector<std::int32_t> encode(std::string_view text) const = 0;
  [[nodiscard]] virtual std::string decode(std::span<const std::int32_t> ids) const = 0;
};

// Lightweight adapter binding any callable (encode, decode) without requiring header coupling.
class FnTokenizerAdapter final : public ITokenizerView {
 public:
  using EncodeFn = std::function<std::vector<std::int32_t>(std::string_view)>;
  using DecodeFn = std::function<std::string(std::span<const std::int32_t>)>;

  FnTokenizerAdapter(std::string sha256, std::size_t vocab_sz, EncodeFn enc, DecodeFn dec)
      : sha256_(std::move(sha256)), vocab_size_(vocab_sz), enc_(std::move(enc)), dec_(std::move(dec)) {
    (void)hex_to_sha256(sha256_);
  }

  [[nodiscard]] std::string tokenizer_sha256() const override { return sha256_; }
  [[nodiscard]] std::size_t vocab_size() const override { return vocab_size_; }
  [[nodiscard]] std::vector<std::int32_t> encode(std::string_view text) const override { return enc_(text); }
  [[nodiscard]] std::string decode(std::span<const std::int32_t> ids) const override { return dec_(ids); }

 private:
  std::string sha256_;
  std::size_t vocab_size_ = 0u;
  EncodeFn enc_;
  DecodeFn dec_;
};

struct OpenNgramProposal {
  int count = 0;
  bool used_byte_resync = false;
  bool ban_suppressed = false;
  int matched_width = 0;  // token n on ring hit, or matched UTF-8 bytes on byte resync
};

struct OpenNgramLoadStats {
  bool cache_hit = false;
  double compile_or_load_ms = 0.0;
  std::uint32_t span_count = 0u;
  std::uint32_t ban_count = 0u;
  std::uint32_t compiled_variant_count = 0u;
  std::uint32_t compile_banned_spans_skipped = 0u;
  std::size_t ring_token_count = 0u;
  std::string pack_sha256;
  std::string tokenizer_sha256;
  std::filesystem::path cache_path;
};

namespace detail {

// FS-0075 containment: verify regular file (not symlink/FIFO/socket/device) with st_nlink == 1 before open.
inline void assert_safe_regular_file(const std::filesystem::path& p, std::string_view label) {
#if !defined(_WIN32)
  struct stat st {};
  if (::lstat(p.c_str(), &st) != 0) {
    throw std::runtime_error(std::string(label) + ": lstat failed on " + p.string());
  }
  if (!S_ISREG(st.st_mode)) {
    throw std::invalid_argument(std::string(label) + ": non-regular file or symlink rejected: " + p.string());
  }
  if (st.st_nlink != 1) {
    throw std::invalid_argument(std::string(label) + ": hard-linked file (st_nlink != 1) rejected: " + p.string());
  }
#else
  if (!std::filesystem::is_regular_file(p) || std::filesystem::is_symlink(p)) {
    throw std::invalid_argument(std::string(label) + ": non-regular file or symlink rejected: " + p.string());
  }
#endif
}

inline std::vector<std::uint8_t> read_file_bytes_safe(const std::filesystem::path& p, std::string_view label) {
  assert_safe_regular_file(p, label);
  std::ifstream in(p, std::ios::binary);
  if (!in) throw std::runtime_error(std::string(label) + ": cannot open " + p.string());
  in.seekg(0, std::ios::end);
  const std::streamoff sz = in.tellg();
  if (sz < 0) throw std::runtime_error(std::string(label) + ": tellg failed on " + p.string());
  in.seekg(0, std::ios::beg);
  std::vector<std::uint8_t> out(static_cast<std::size_t>(sz));
  if (sz > 0) {
    in.read(reinterpret_cast<char*>(out.data()), sz);
    if (!in) throw std::runtime_error(std::string(label) + ": short read on " + p.string());
  }
  return out;
}

inline void write_file_bytes_atomic(const std::filesystem::path& p, std::span<const std::uint8_t> data) {
  std::filesystem::create_directories(p.parent_path());
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto tmp = p.parent_path() / (p.filename().string() + ".tmp." + std::to_string(stamp));
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot create temp file: " + tmp.string());
    if (!data.empty()) {
      out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    }
    out.flush();
    if (!out) throw std::runtime_error("write error on temp file: " + tmp.string());
  }
  std::error_code ec;
  std::filesystem::rename(tmp, p, ec);
  if (ec) {
    std::filesystem::remove(tmp, ec);
    throw std::runtime_error("atomic rename failed for " + p.string());
  }
}

inline bool contains_exact_span_ban(std::string_view text, const std::vector<OpenNgramBan>& bans) noexcept {
  for (const auto& b : bans) {
    if ((b.flags & kBanFlagExactSpan) == 0u) continue;
    if (!b.utf8.empty() && text.find(b.utf8) != std::string_view::npos) return true;
  }
  return false;
}

// Returns true if appending `proposed` after `tail` completes or enters any continuation-prefix negative ban (C2).
inline bool proposal_triggers_ban(std::string_view tail, std::string_view proposed,
                                  const std::vector<OpenNgramBan>& bans) noexcept {
  if (bans.empty() || proposed.empty()) return false;
  std::string combined;
  combined.reserve(tail.size() + proposed.size());
  combined.append(tail);
  combined.append(proposed);
  for (const auto& b : bans) {
    if ((b.flags & kBanFlagContinuationPrefix) == 0u || b.utf8.empty()) continue;
    std::size_t pos = combined.find(b.utf8);
    while (pos != std::string::npos) {
      const std::size_t match_end = pos + b.utf8.size();
      if (match_end > tail.size()) {
        return true;
      }
      pos = combined.find(b.utf8, pos + 1u);
    }
  }
  return false;
}

inline bool token_seq_triggers_ban(std::span<const std::int32_t> tail_ids,
                                   std::span<const std::int32_t> draft_ids,
                                   const std::vector<std::vector<std::int32_t>>& ban_seqs) noexcept {
  if (ban_seqs.empty() || draft_ids.empty()) return false;
  std::vector<std::int32_t> comb;
  comb.reserve(tail_ids.size() + draft_ids.size());
  comb.insert(comb.end(), tail_ids.begin(), tail_ids.end());
  comb.insert(comb.end(), draft_ids.begin(), draft_ids.end());
  for (const auto& seq : ban_seqs) {
    if (seq.empty() || seq.size() > comb.size()) continue;
    for (std::size_t i = 0u; i + seq.size() <= comb.size(); ++i) {
      if (i + seq.size() <= tail_ids.size()) continue;  // strictly prior to proposal
      if (std::equal(seq.begin(), seq.end(), comb.begin() + static_cast<std::ptrdiff_t>(i))) {
        return true;
      }
    }
  }
  return false;
}

inline std::size_t next_power_of_two(std::size_t v) noexcept {
  std::size_t p = 64u;
  while (p < v && p < (std::size_t(1) << 22u)) p <<= 1u;
  return p;
}

inline std::string strip_leading_invalid_utf8(std::string_view s) {
  std::size_t i = 0u;
  while (i < s.size() && (static_cast<std::uint8_t>(s[i]) & 0xC0u) == 0x80u) ++i;
  return std::string(s.substr(i));
}

inline bool is_ascii_alnum(std::uint8_t b) noexcept {
  return (b >= '0' && b <= '9') || (b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z');
}

}  // namespace detail

class CompiledOpenNgram {
 public:
  static constexpr std::size_t kDefaultMinRingBytes = 4u;
  static constexpr std::size_t kDefaultMinUtf8Suffix = 6u;
  static constexpr std::size_t kDefaultWordBoundaryFreeLen = 10u;
  static constexpr std::size_t kDefaultMaxUtf8Suffix = 32u;
  static constexpr std::size_t kDefaultTailTokens = 10u;

  CompiledOpenNgram(OpenNgramPack pack, CompiledCacheBlob blob, OpenNgramLoadStats stats)
      : pack_(std::move(pack)), blob_(std::move(blob)), stats_(std::move(stats)) {
    const std::size_t slots = detail::next_power_of_two(std::max<std::size_t>(4096u, blob_.ring_tokens.size() * 4u));
    ring_ = std::make_shared<ingine::model::NgramCorpusRing>(
        blob_.tokenizer_sha256, std::span<const std::int32_t>(blob_.ring_tokens),
        static_cast<int>(blob_.min_n), static_cast<int>(blob_.max_n), slots);
    recompute_ban_tail_bounds();
    build_utf8_suffix_index();
  }

  // Recomputes dynamic ban tail window from current pack_.bans and blob_.ban_token_seqs (B2 defense).
  void recompute_ban_tail_bounds() noexcept {
    std::size_t max_utf8 = 0u;
    for (const auto& b : pack_.bans) {
      if ((b.flags & kBanFlagContinuationPrefix) != 0u) {
        max_utf8 = std::max(max_utf8, b.utf8.size());
      }
    }
    std::size_t max_toks = 0u;
    for (const auto& seq : blob_.ban_token_seqs) {
      max_toks = std::max(max_toks, seq.size());
    }
    max_ban_utf8_bytes_ = max_utf8;
    max_ban_token_len_ = std::max(max_toks, max_utf8);
  }

  [[nodiscard]] std::size_t ban_tail_window_tokens() const noexcept {
    return std::max<std::size_t>(
        {kDefaultTailTokens, static_cast<std::size_t>(blob_.max_n), max_ban_token_len_, max_ban_utf8_bytes_});
  }

  [[nodiscard]] const OpenNgramPack& pack() const noexcept { return pack_; }
  [[nodiscard]] const CompiledCacheBlob& cache_blob() const noexcept { return blob_; }
  [[nodiscard]] const OpenNgramLoadStats& load_stats() const noexcept { return stats_; }
  [[nodiscard]] const std::shared_ptr<const ingine::model::NgramCorpusRing>& corpus_ring() const noexcept {
    return ring_;
  }
  [[nodiscard]] const std::string& pack_sha256() const noexcept { return blob_.pack_sha256; }
  [[nodiscard]] const std::string& tokenizer_sha256() const noexcept { return blob_.tokenizer_sha256; }

  // Boundary-safe suffix proposal with optional Layer-2 byte-boundary resync and mandatory UTF-8 negative-ban guard.
  [[nodiscard]] OpenNgramProposal propose_boundary_safe(std::span<const std::int32_t> context_ids, int max_drafts,
                                                        std::span<std::int32_t> out_drafts,
                                                        const ITokenizerView& tokenizer,
                                                        bool allow_byte_resync = true,
                                                        std::size_t min_utf8_suffix = kDefaultMinUtf8Suffix) const {
    OpenNgramProposal res{};
    if (tokenizer.tokenizer_sha256() != blob_.tokenizer_sha256) {
      return res;  // fail-closed on tokenizer mismatch
    }
    const int cap = std::min(max_drafts, static_cast<int>(out_drafts.size()));
    if (cap <= 0 || context_ids.empty()) return res;

    const std::size_t ban_window = ban_tail_window_tokens();
    const std::size_t ban_tail_n = std::min<std::size_t>(context_ids.size(), ban_window);
    const auto ban_tail_ids = context_ids.subspan(context_ids.size() - ban_tail_n, ban_tail_n);
    const std::string ban_tail_utf8 = detail::strip_leading_invalid_utf8(tokenizer.decode(ban_tail_ids));

    const std::size_t resync_tail_n = std::min<std::size_t>(context_ids.size(), kDefaultTailTokens);
    const auto resync_tail_ids = context_ids.subspan(context_ids.size() - resync_tail_n, resync_tail_n);
    const std::string tail_utf8 = detail::strip_leading_invalid_utf8(tokenizer.decode(resync_tail_ids));

    // Layer 1: O(1) multi-context compiled token-ID suffix ring lookup (longest n down to min_n,
    // enforcing min_utf8_suffix byte floor to avoid noisy 2-3 byte single-byte-token collisions).
    std::vector<std::int32_t> cand(static_cast<std::size_t>(cap));
    for (int n = static_cast<int>(blob_.max_n); n >= static_cast<int>(blob_.min_n); --n) {
      if (context_ids.size() < static_cast<std::size_t>(n)) continue;
      const auto q_span = context_ids.subspan(context_ids.size() - static_cast<std::size_t>(n),
                                              static_cast<std::size_t>(n));
      if (tokenizer.decode(q_span).size() < kDefaultMinRingBytes) continue;
      const int k = ring_->propose(context_ids, n, n, cap, std::span<std::int32_t>(cand), blob_.tokenizer_sha256);
      if (k > 0) {
        int safe_k = filter_against_bans(ban_tail_ids, ban_tail_utf8, std::span<const std::int32_t>(cand.data(), k),
                                         tokenizer, res.ban_suppressed);
        if (safe_k > 0) {
          for (int i = 0; i < safe_k; ++i) out_drafts[static_cast<std::size_t>(i)] = cand[static_cast<std::size_t>(i)];
          res.count = safe_k;
          res.used_byte_resync = false;
          res.matched_width = n;
          return res;
        }
        if (res.ban_suppressed) {
          return res;  // Do not bypass a triggered ban via fallback
        }
      }
    }

    if (!allow_byte_resync || tail_utf8.size() < min_utf8_suffix) {
      return res;
    }

    // Layer 2: Byte-boundary resync fallback against canonical UTF-8 suffix index.
    const std::size_t max_len = std::min<std::size_t>(tail_utf8.size(), kDefaultMaxUtf8Suffix);
    for (std::size_t L = max_len; L >= min_utf8_suffix; --L) {
      const std::size_t start = tail_utf8.size() - L;
      if ((static_cast<std::uint8_t>(tail_utf8[start]) & 0xC0u) == 0x80u) continue;
      if (L < kDefaultWordBoundaryFreeLen && start > 0u &&
          detail::is_ascii_alnum(static_cast<std::uint8_t>(tail_utf8[start - 1u])) &&
          detail::is_ascii_alnum(static_cast<std::uint8_t>(tail_utf8[start]))) {
        continue;  // avoid mid-word 6-9 byte suffix collisions (e.g. "expeditions." vs "collections.")
      }
      const std::string key = tail_utf8.substr(start);
      const auto it = utf8_suffix_index_.find(key);
      if (it == utf8_suffix_index_.end()) continue;

      const auto [span_idx, pos] = it->second;
      const std::string& span_utf8 = pack_.spans[span_idx].utf8;
      if (pos >= span_utf8.size()) continue;
      const std::string_view cont_utf8 = std::string_view(span_utf8).substr(pos);
      if (cont_utf8.empty()) continue;

      // Align cleanly onto live tokenizer token boundaries.
      const std::vector<std::int32_t> tail_re = tokenizer.encode(tail_utf8);
      std::string joined;
      joined.reserve(tail_utf8.size() + cont_utf8.size());
      joined.append(tail_utf8);
      joined.append(cont_utf8);
      const std::vector<std::int32_t> full_re = tokenizer.encode(joined);

      std::vector<std::int32_t> next_ids;
      if (full_re.size() > tail_re.size() &&
          std::equal(tail_re.begin(), tail_re.end(), full_re.begin())) {
        const std::size_t take = std::min<std::size_t>(static_cast<std::size_t>(cap), full_re.size() - tail_re.size());
        next_ids.assign(full_re.begin() + static_cast<std::ptrdiff_t>(tail_re.size()),
                        full_re.begin() + static_cast<std::ptrdiff_t>(tail_re.size() + take));
      } else {
        // Mid-token boundary split: emit direct tokenization of continuation only if round-trip byte-faithful.
        const std::vector<std::int32_t> direct = tokenizer.encode(cont_utf8);
        if (!direct.empty() && tokenizer.decode(direct) == cont_utf8) {
          const std::size_t take = std::min<std::size_t>(static_cast<std::size_t>(cap), direct.size());
          next_ids.assign(direct.begin(), direct.begin() + static_cast<std::ptrdiff_t>(take));
        }
      }

      if (next_ids.empty()) continue;

      bool sup = false;
      const int safe_k = filter_against_bans(ban_tail_ids, ban_tail_utf8, next_ids, tokenizer, sup);
      if (sup) res.ban_suppressed = true;
      if (safe_k > 0) {
        for (int i = 0; i < safe_k; ++i) {
          out_drafts[static_cast<std::size_t>(i)] = next_ids[static_cast<std::size_t>(i)];
        }
        res.count = safe_k;
        res.used_byte_resync = true;
        res.matched_width = static_cast<int>(L);
        return res;
      }
      if (sup) return res;
    }

    return res;
  }

 private:
  void build_utf8_suffix_index() {
    // Sort span indices by descending weight_milli so higher-weight spans win ties deterministically.
    std::vector<std::size_t> order(pack_.spans.size());
    for (std::size_t i = 0u; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
      return pack_.spans[a].weight_milli > pack_.spans[b].weight_milli;
    });

    for (std::size_t sidx : order) {
      const std::string& utf8 = pack_.spans[sidx].utf8;
      if (detail::contains_exact_span_ban(utf8, pack_.bans)) continue;
      const std::size_t n = utf8.size();
      for (std::size_t pos = kDefaultMinUtf8Suffix; pos < n; ++pos) {
        // Index only at valid UTF-8 codepoint boundaries.
        if ((static_cast<std::uint8_t>(utf8[pos]) & 0xC0u) == 0x80u) continue;
        const std::size_t max_l = std::min<std::size_t>(pos, kDefaultMaxUtf8Suffix);
        for (std::size_t L = kDefaultMinUtf8Suffix; L <= max_l; ++L) {
          const std::size_t start = pos - L;
          if ((static_cast<std::uint8_t>(utf8[start]) & 0xC0u) == 0x80u) continue;
          if (L < kDefaultWordBoundaryFreeLen && start > 0u &&
              detail::is_ascii_alnum(static_cast<std::uint8_t>(utf8[start - 1u])) &&
              detail::is_ascii_alnum(static_cast<std::uint8_t>(utf8[start]))) {
            continue;
          }
          std::string key = utf8.substr(start, L);
          utf8_suffix_index_.try_emplace(std::move(key), sidx, pos);
        }
      }
    }
  }

  int filter_against_bans(std::span<const std::int32_t> tail_ids, std::string_view tail_utf8,
                          std::span<const std::int32_t> cand_ids, const ITokenizerView& tokenizer,
                          bool& suppressed_any) const {
    if (pack_.bans.empty() && blob_.ban_token_seqs.empty()) {
      return static_cast<int>(cand_ids.size());
    }
    int safe_k = 0;
    for (std::size_t len = 1u; len <= cand_ids.size(); ++len) {
      const auto sub = cand_ids.subspan(0u, len);
      const std::string dec = tokenizer.decode(sub);
      if (detail::proposal_triggers_ban(tail_utf8, dec, pack_.bans) ||
          detail::token_seq_triggers_ban(tail_ids, sub, blob_.ban_token_seqs)) {
        suppressed_any = true;
        break;
      }
      safe_k = static_cast<int>(len);
    }
    return safe_k;
  }

  OpenNgramPack pack_;
  CompiledCacheBlob blob_;
  OpenNgramLoadStats stats_;
  std::shared_ptr<const ingine::model::NgramCorpusRing> ring_;
  std::unordered_map<std::string, std::pair<std::size_t, std::size_t>> utf8_suffix_index_;
  std::size_t max_ban_utf8_bytes_ = 0u;
  std::size_t max_ban_token_len_ = 0u;
};

class OpenNgramLazyLoader {
 public:
  static CompiledCacheBlob compile_pack(const OpenNgramPack& pack, std::string_view pack_sha256,
                                        const ITokenizerView& tokenizer, std::uint32_t min_n, std::uint32_t max_n,
                                        std::uint32_t& banned_spans_skipped_out) {
    CompiledCacheBlob blob;
    blob.pack_sha256 = std::string(pack_sha256);
    blob.tokenizer_sha256 = tokenizer.tokenizer_sha256();
    blob.compiler_version = kCompilerVersion;
    blob.min_n = min_n;
    blob.max_n = max_n;
    banned_spans_skipped_out = 0u;

    // Pre-encode each boundary prefix once.
    std::vector<std::pair<std::string, std::vector<std::int32_t>>> pfx_encoded;
    pfx_encoded.reserve(pack.metadata.bpe_boundary_prefixes.size());
    for (const auto& pfx : pack.metadata.bpe_boundary_prefixes) {
      pfx_encoded.emplace_back(pfx, pfx.empty() ? std::vector<std::int32_t>{} : tokenizer.encode(pfx));
    }

    auto vec_hash_key = [](const std::vector<std::int32_t>& v) -> std::string {
      std::string s(v.size() * 4u, '\0');
      if (!v.empty()) std::memcpy(s.data(), v.data(), s.size());
      return s;
    };

    // Compile continuation-prefix negative bans across all boundary prefixes into ban_token_seqs (C2).
    std::unordered_set<std::string> seen_ban_seqs;
    for (const auto& ban : pack.bans) {
      if ((ban.flags & kBanFlagContinuationPrefix) == 0u) continue;
      for (const auto& [pfx, p_ids] : pfx_encoded) {
        std::vector<std::int32_t> cand;
        if (pfx.empty()) {
          cand = tokenizer.encode(ban.utf8);
        } else {
          const auto ps_ids = tokenizer.encode(pfx + ban.utf8);
          std::size_t lcp = 0u;
          while (lcp < p_ids.size() && lcp < ps_ids.size() && p_ids[lcp] == ps_ids[lcp]) ++lcp;
          cand.assign(ps_ids.begin() + static_cast<std::ptrdiff_t>(lcp), ps_ids.end());
        }
        if (!cand.empty() && seen_ban_seqs.insert(vec_hash_key(cand)).second) {
          blob.ban_token_seqs.push_back(std::move(cand));
        }
      }
    }

    // Compile all non-banned spans across all canonical BPE boundary prefixes (Study 1363 defense).
    std::unordered_set<std::string> seen_variants;
    for (const auto& span : pack.spans) {
      if (detail::contains_exact_span_ban(span.utf8, pack.bans)) {
        ++banned_spans_skipped_out;
        continue;
      }
      for (const auto& [pfx, p_ids] : pfx_encoded) {
        std::vector<std::int32_t> cand;
        if (pfx.empty()) {
          cand = tokenizer.encode(span.utf8);
        } else {
          const auto ps_ids = tokenizer.encode(pfx + span.utf8);
          std::size_t lcp = 0u;
          while (lcp < p_ids.size() && lcp < ps_ids.size() && p_ids[lcp] == ps_ids[lcp]) ++lcp;
          cand.assign(ps_ids.begin() + static_cast<std::ptrdiff_t>(lcp), ps_ids.end());
        }
        if (cand.size() < static_cast<std::size_t>(min_n) + 1u) continue;
        // Strict byte-fidelity check: decoded variant must end with exact canonical UTF-8 span.
        const std::string dec = tokenizer.decode(cand);
        if (dec.size() < span.utf8.size() ||
            std::string_view(dec).substr(dec.size() - span.utf8.size()) != span.utf8) {
          continue;
        }
        if (detail::contains_exact_span_ban(dec, pack.bans)) continue;
        if (seen_variants.insert(vec_hash_key(cand)).second) {
          if (!blob.ring_tokens.empty()) blob.ring_tokens.push_back(-1);  // sentinel barrier
          blob.ring_tokens.insert(blob.ring_tokens.end(), cand.begin(), cand.end());
          ++blob.variant_count;
        }
      }
    }
    return blob;
  }

  static CompiledOpenNgram load_or_compile(const std::filesystem::path& ong_path,
                                           const std::filesystem::path& cache_dir,
                                           const ITokenizerView& tokenizer,
                                           std::uint32_t override_min_n = 0u,
                                           std::uint32_t override_max_n = 0u) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto raw_ong = detail::read_file_bytes_safe(ong_path, "ONG2 pack");
    const std::string pack_sha = sha256_hex(raw_ong.data(), raw_ong.size());
    OpenNgramPack pack = parse_ong2(raw_ong);

    const std::uint32_t min_n = (override_min_n > 0u) ? override_min_n : pack.metadata.min_n;
    const std::uint32_t max_n = (override_max_n > 0u) ? override_max_n : pack.metadata.max_n;
    const std::string tok_sha = tokenizer.tokenizer_sha256();
    const std::filesystem::path cache_path =
        cache_dir / (pack_sha.substr(0u, 16u) + "_" + tok_sha.substr(0u, 16u) + ".ongc");

    OpenNgramLoadStats stats;
    stats.span_count = static_cast<std::uint32_t>(pack.spans.size());
    stats.ban_count = static_cast<std::uint32_t>(pack.bans.size());
    stats.pack_sha256 = pack_sha;
    stats.tokenizer_sha256 = tok_sha;
    stats.cache_path = cache_path;

    // Attempt fail-closed load from local tokenizer-keyed cache.
    if (std::filesystem::exists(cache_path)) {
      try {
        const auto raw_cache = detail::read_file_bytes_safe(cache_path, "ONGC cache");
        CompiledCacheBlob cached = parse_ongc(raw_cache, pack_sha, tok_sha, min_n, max_n);
        const auto t1 = std::chrono::steady_clock::now();
        stats.cache_hit = true;
        stats.compile_or_load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats.compiled_variant_count = cached.variant_count;
        stats.ring_token_count = cached.ring_tokens.size();
        return CompiledOpenNgram(std::move(pack), std::move(cached), std::move(stats));
      } catch (const std::exception&) {
        // Corrupted or stale cache fails closed and triggers clean atomic recompile.
      }
    }

    std::uint32_t skipped = 0u;
    CompiledCacheBlob compiled = compile_pack(pack, pack_sha, tokenizer, min_n, max_n, skipped);
    const auto serialized = serialize_ongc(compiled);
    detail::write_file_bytes_atomic(cache_path, serialized);

    const auto t1 = std::chrono::steady_clock::now();
    stats.cache_hit = false;
    stats.compile_or_load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    stats.compiled_variant_count = compiled.variant_count;
    stats.compile_banned_spans_skipped = skipped;
    stats.ring_token_count = compiled.ring_tokens.size();
    return CompiledOpenNgram(std::move(pack), std::move(compiled), std::move(stats));
  }
};

}  // namespace ingine::open_ngram
