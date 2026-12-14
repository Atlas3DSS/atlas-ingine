// SPDX-License-Identifier: Apache-2.0
#include "ingine/deictic_frame_stack.h"

#include "core/sha256.h"
#include "ingine/verified_ledger_recall.h"

#include <limits>
#include <stdexcept>
#include <utility>

namespace ingine::ledger {
namespace {

constexpr const char* kFrameGenesisHash =
    "0000000000000000000000000000000000000000000000000000000000000000";

bool checked_add_i64(std::int64_t a, std::int64_t b, std::int64_t& out) noexcept {
  if ((b > 0 && a > std::numeric_limits<std::int64_t>::max() - b) ||
      (b < 0 && a < std::numeric_limits<std::int64_t>::min() - b)) {
    return false;
  }
  out = a + b;
  return true;
}

bool is_ascii_ident_char(unsigned char c) noexcept {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' || c == '_' ||
         c == '-';
}

bool is_disallowed_unicode_cp(std::uint32_t cp) noexcept {
  // C0 controls (except \t=0x09, \n=0x0A, \r=0x0D) and DEL
  if (cp <= 0x08u || cp == 0x0Bu || cp == 0x0Cu || (cp >= 0x0Eu && cp <= 0x1Fu) || cp == 0x7Fu) return true;
  // C1 controls, NBSP, soft hyphen
  if ((cp >= 0x80u && cp <= 0xA0u) || cp == 0xADu) return true;
  // Combining grapheme joiner, Arabic letter mark, Mongolian vowel separator
  if (cp == 0x034Fu || cp == 0x061Cu || cp == 0x180Eu) return true;
  // General punctuation spaces, ZW/format/bidi, line & paragraph separators (U+2000..202F, U+205F..206F)
  if ((cp >= 0x2000u && cp <= 0x202Fu) || (cp >= 0x205Fu && cp <= 0x206Fu)) return true;
  // Braille blank, ideographic space, Hangul fillers
  if (cp == 0x2800u || cp == 0x3000u || cp == 0x3164u || cp == 0xFFA0u) return true;
  // Variation selectors & BOM/ZWNBSP & Specials
  if ((cp >= 0xFE00u && cp <= 0xFE0Fu) || cp == 0xFEFFu || (cp >= 0xFFF0u && cp <= 0xFFFFu)) return true;
  // Plane-14 Tags & Variation Selectors Supplement
  if ((cp >= 0xE0000u && cp <= 0xE007Fu) || (cp >= 0xE0100u && cp <= 0xE01EFu)) return true;
  return false;
}

// Strict RFC 3629 UTF-8 decoder rejecting invalid bytes, overlong forms, surrogates, >U+10FFFF, and hidden codepoints.
bool is_strict_utf8_no_hidden(std::string_view sv) noexcept {
  std::size_t i = 0u;
  while (i < sv.size()) {
    const unsigned char b0 = static_cast<unsigned char>(sv[i]);
    std::uint32_t cp = 0u;
    std::size_t len = 1u;
    if (b0 <= 0x7Fu) {
      cp = b0;
      len = 1u;
    } else if (b0 >= 0xC2u && b0 <= 0xDFu) {
      if (i + 1u >= sv.size()) return false;
      const unsigned char b1 = static_cast<unsigned char>(sv[i + 1u]);
      if ((b1 & 0xC0u) != 0x80u) return false;
      cp = (static_cast<std::uint32_t>(b0 & 0x1Fu) << 6u) | static_cast<std::uint32_t>(b1 & 0x3Fu);
      len = 2u;
    } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
      if (i + 2u >= sv.size()) return false;
      const unsigned char b1 = static_cast<unsigned char>(sv[i + 1u]);
      const unsigned char b2 = static_cast<unsigned char>(sv[i + 2u]);
      if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return false;
      if (b0 == 0xE0u && b1 < 0xA0u) return false;  // overlong
      if (b0 == 0xEDu && b1 >= 0xA0u) return false; // UTF-16 surrogates U+D800..U+DFFF
      cp = (static_cast<std::uint32_t>(b0 & 0x0Fu) << 12u) | (static_cast<std::uint32_t>(b1 & 0x3Fu) << 6u) |
           static_cast<std::uint32_t>(b2 & 0x3Fu);
      len = 3u;
    } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
      if (i + 3u >= sv.size()) return false;
      const unsigned char b1 = static_cast<unsigned char>(sv[i + 1u]);
      const unsigned char b2 = static_cast<unsigned char>(sv[i + 2u]);
      const unsigned char b3 = static_cast<unsigned char>(sv[i + 3u]);
      if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return false;
      if (b0 == 0xF0u && b1 < 0x90u) return false;  // overlong
      if (b0 == 0xF4u && b1 > 0x8Fu) return false;  // > U+10FFFF
      cp = (static_cast<std::uint32_t>(b0 & 0x07u) << 18u) | (static_cast<std::uint32_t>(b1 & 0x3Fu) << 12u) |
           (static_cast<std::uint32_t>(b2 & 0x3Fu) << 6u) | static_cast<std::uint32_t>(b3 & 0x3Fu);
      len = 4u;
    } else {
      return false;
    }
    if (is_disallowed_unicode_cp(cp)) return false;
    i += len;
  }
  return true;
}

bool has_shell_pipe_bypass(std::string_view sv) noexcept {
  // Lowercase ASCII copy for bounded shell-pipe inspection (value <= 4096 B).
  std::string lower;
  lower.reserve(sv.size());
  for (unsigned char c : sv) {
    lower.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c));
  }
  auto is_wc = [](unsigned char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_';
  };
  auto has_word = [&](std::size_t from, std::string_view w) noexcept -> std::size_t {
    std::size_t p = from;
    while ((p = lower.find(w, p)) != std::string::npos) {
      const bool l = (p == 0u) || !is_wc(static_cast<unsigned char>(lower[p - 1u]));
      const std::size_t e = p + w.size();
      const bool r = (e == lower.size()) || !is_wc(static_cast<unsigned char>(lower[e]));
      if (l && r) return p;
      ++p;
    }
    return std::string::npos;
  };
  for (const std::string_view fetcher : {"curl", "wget"}) {
    std::size_t fpos = has_word(0u, fetcher);
    if (fpos == std::string::npos) continue;
    const std::size_t bar = lower.find('|', fpos + fetcher.size());
    if (bar == std::string::npos) continue;
    for (const std::string_view sh : {"sh", "bash", "zsh", "dash", "ksh"}) {
      if (has_word(bar + 1u, sh) != std::string::npos) return true;
    }
  }
  return false;
}

std::string sanitize_error_snippet(std::string_view sv) {
  constexpr std::size_t kMaxErrLen = 48u;
  std::string out;
  out.reserve(std::min(sv.size(), kMaxErrLen) + 3u);
  for (std::size_t i = 0u; i < sv.size() && out.size() < kMaxErrLen; ++i) {
    const unsigned char c = static_cast<unsigned char>(sv[i]);
    out.push_back((c >= 0x20u && c <= 0x7Eu) ? static_cast<char>(c) : '?');
  }
  if (sv.size() > kMaxErrLen) out += "...";
  return out;
}

void append_len_prefixed(std::string& buf, std::string_view s) {
  buf += std::to_string(s.size());
  buf.push_back(':');
  buf.append(s.data(), s.size());
  buf.push_back(';');
}

void append_i64(std::string& buf, std::int64_t v) {
  buf += std::to_string(v);
  buf.push_back(';');
}

void append_u64(std::string& buf, std::uint64_t v) {
  buf += std::to_string(v);
  buf.push_back(';');
}

}  // namespace

bool HostFrameStack::is_valid_frame_token(std::string_view token) noexcept {
  if (token.empty() || token.size() > kMaxDeicticTokenBytes) return false;
  for (unsigned char c : token) {
    if (!is_ascii_ident_char(c)) return false;
  }
  try {
    if (!scan_assume_default_crap(token).clean) return false;
  } catch (...) {
    return false;
  }
  return true;
}

bool HostFrameStack::is_valid_binding_value(std::string_view value) noexcept {
  if (value.empty() || value.size() > kMaxLocalBindingValueBytes) return false;
  if (!is_strict_utf8_no_hidden(value)) return false;
  if (has_shell_pipe_bypass(value)) return false;
  try {
    if (!scan_assume_default_crap(value).clean) return false;
  } catch (...) {
    return false;
  }
  return true;
}

std::string HostFrameStack::compute_state_digest(const std::vector<DeicticFrame>& frames, std::string_view init_world,
                                                 std::string_view init_speaker, std::int64_t init_now_s) {
  std::string buf;
  buf.reserve(frames.size() * 192u + 96u);
  append_len_prefixed(buf, init_world);
  append_len_prefixed(buf, init_speaker);
  append_i64(buf, init_now_s);
  append_u64(buf, static_cast<std::uint64_t>(frames.size()));
  for (const DeicticFrame& f : frames) {
    append_len_prefixed(buf, f.frame_id);
    append_len_prefixed(buf, f.coord.world_id);
    append_len_prefixed(buf, f.coord.speaker_id);
    // Hash raw spatial_parity byte without masking (& 1u) so out-of-range tamper (e.g. 2u) is never invisible.
    append_u64(buf, static_cast<std::uint64_t>(f.coord.spatial_parity));
    append_i64(buf, f.coord.spatial_offset);
    append_i64(buf, f.coord.utterance_now_s);
    append_i64(buf, f.coord.reference_time_r);
    append_i64(buf, f.coord.event_time_e);
    append_u64(buf, f.is_hypothetical ? 1u : 0u);
    append_u64(buf, f.created_epoch);
    append_u64(buf, static_cast<std::uint64_t>(f.local_bindings.size()));
    for (const auto& [k, v] : f.local_bindings) {
      append_len_prefixed(buf, k);
      append_len_prefixed(buf, v);
    }
  }
  return ingine::sha256_hex(ingine::sha256_bytes(buf.data(), buf.size()));
}

std::string HostFrameStack::compute_journal_hash(const FrameJournalRecord& rec) {
  std::string buf;
  buf.reserve(256u);
  append_len_prefixed(buf, rec.prev_hash);
  append_u64(buf, rec.seq);
  append_len_prefixed(buf, rec.op);
  append_len_prefixed(buf, rec.frame_id);
  append_u64(buf, rec.cas_epoch);
  append_len_prefixed(buf, rec.state_digest);
  return ingine::sha256_hex(ingine::sha256_bytes(buf.data(), buf.size()));
}

HostFrameStack::HostFrameStack(std::string root_world, std::string root_speaker, std::int64_t utterance_now_s)
    : initial_root_world_(std::move(root_world)),
      initial_root_speaker_(std::move(root_speaker)),
      initial_utterance_now_s_(utterance_now_s),
      journal_head_hash_(kFrameGenesisHash) {
  if (!is_valid_frame_token(initial_root_world_)) {
    throw std::invalid_argument("HostFrameStack: invalid root_world token");
  }
  if (!is_valid_frame_token(initial_root_speaker_)) {
    throw std::invalid_argument("HostFrameStack: invalid root_speaker token");
  }
  DeicticFrame root;
  root.frame_id = "ROOT";
  root.coord.world_id = initial_root_world_;
  root.coord.speaker_id = initial_root_speaker_;
  root.coord.spatial_parity = 0u;
  root.coord.spatial_offset = 0;
  root.coord.utterance_now_s = initial_utterance_now_s_;
  root.coord.reference_time_r = initial_utterance_now_s_;
  root.coord.event_time_e = initial_utterance_now_s_;
  root.is_hypothetical = false;
  root.created_epoch = 0u;
  frames_.push_back(std::move(root));

  FrameJournalRecord init_rec;
  init_rec.seq = 1u;
  init_rec.prev_hash = journal_head_hash_;
  init_rec.op = "init";
  init_rec.frame_id = "ROOT";
  init_rec.cas_epoch = 0u;
  init_rec.state_digest = compute_state_digest(frames_, initial_root_world_, initial_root_speaker_,
                                               initial_utterance_now_s_);
  init_rec.entry_hash = compute_journal_hash(init_rec);
  journal_.reserve(1u);
  journal_head_hash_ = init_rec.entry_hash;
  journal_.push_back(std::move(init_rec));
}

HostFrameStack::HostFrameStack(const HostFrameStack& other) {
  std::lock_guard<std::mutex> lock(other.mu_);
  initial_root_world_ = other.initial_root_world_;
  initial_root_speaker_ = other.initial_root_speaker_;
  initial_utterance_now_s_ = other.initial_utterance_now_s_;
  frames_ = other.frames_;
  cas_epoch_ = other.cas_epoch_;
  monotonic_restores_total_ = other.monotonic_restores_total_;
  rejected_ops_total_ = other.rejected_ops_total_;
  tampered_ = other.tampered_;
  journal_head_hash_ = other.journal_head_hash_;
  journal_ = other.journal_;
}

HostFrameStack& HostFrameStack::operator=(const HostFrameStack& other) {
  if (this == &other) return *this;
  std::scoped_lock lock(mu_, other.mu_);
  initial_root_world_ = other.initial_root_world_;
  initial_root_speaker_ = other.initial_root_speaker_;
  initial_utterance_now_s_ = other.initial_utterance_now_s_;
  frames_ = other.frames_;
  cas_epoch_ = other.cas_epoch_;
  monotonic_restores_total_ = other.monotonic_restores_total_;
  rejected_ops_total_ = other.rejected_ops_total_;
  tampered_ = other.tampered_;
  journal_head_hash_ = other.journal_head_hash_;
  journal_ = other.journal_;
  return *this;
}

bool HostFrameStack::verify_frames_invariants_locked(const std::vector<DeicticFrame>& frames,
                                                     std::uint64_t max_epoch) const {
  if (frames.empty() || frames.size() > kMaxDeicticFrameDepth) return false;
  const DeicticFrame& root = frames.front();
  if (root.frame_id != "ROOT") return false;
  if (root.coord.world_id != initial_root_world_) return false;
  if (root.coord.speaker_id != initial_root_speaker_) return false;
  if (root.coord.utterance_now_s != initial_utterance_now_s_) return false;
  if (root.is_hypothetical) return false;
  if (root.created_epoch != 0u) return false;

  std::size_t total_bindings = 0u;
  for (std::size_t i = 0u; i < frames.size(); ++i) {
    const DeicticFrame& f = frames[i];
    if (!is_valid_frame_token(f.frame_id) || !is_valid_frame_token(f.coord.world_id) ||
        !is_valid_frame_token(f.coord.speaker_id)) {
      return false;
    }
    if (i > 0u && f.frame_id == "ROOT") return false;
    if (f.coord.spatial_parity > 1u) return false;
    if (f.coord.utterance_now_s != initial_utterance_now_s_) return false;
    if (i > 0u) {
      if (f.created_epoch <= frames[i - 1u].created_epoch || f.created_epoch > max_epoch) return false;
      if (frames[i - 1u].is_hypothetical && !f.is_hypothetical) return false;
    }
    // Unique active frame_id and Stalnaker modal isolation (hypothetical frame cannot share any actual ancestor world).
    for (std::size_t j = 0u; j < i; ++j) {
      if (frames[j].frame_id == f.frame_id) return false;
      if (f.is_hypothetical && !frames[j].is_hypothetical && frames[j].coord.world_id == f.coord.world_id) {
        return false;
      }
    }
    if (f.local_bindings.size() > kMaxLocalBindingsPerFrame) return false;
    total_bindings += f.local_bindings.size();
    if (total_bindings > kMaxTotalLocalBindings) return false;
    for (const auto& [k, v] : f.local_bindings) {
      if (!is_valid_frame_token(k) || !is_valid_binding_value(v)) return false;
    }
  }
  return true;
}

bool HostFrameStack::verify_tip_locked() const {
  if (tampered_ || frames_.empty() || journal_.empty()) return false;
  if (journal_.size() > kMaxFrameJournalRecords) return false;
  if (!verify_frames_invariants_locked(frames_, cas_epoch_)) return false;
  const FrameJournalRecord& tip = journal_.back();
  if (tip.seq != static_cast<std::uint64_t>(journal_.size())) return false;
  if (tip.cas_epoch != cas_epoch_) return false;
  if (tip.entry_hash != journal_head_hash_) return false;
  if (compute_journal_hash(tip) != tip.entry_hash) return false;
  return tip.state_digest ==
         compute_state_digest(frames_, initial_root_world_, initial_root_speaker_, initial_utterance_now_s_);
}

bool HostFrameStack::verify_journal_locked() const {
  if (!verify_tip_locked()) return false;
  const FrameJournalRecord& first = journal_.front();
  if (first.op != "init" || first.frame_id != "ROOT" || first.cas_epoch != 0u) return false;
  std::string prev = kFrameGenesisHash;
  for (std::size_t i = 0u; i < journal_.size(); ++i) {
    const FrameJournalRecord& rec = journal_[i];
    if (rec.seq != static_cast<std::uint64_t>(i + 1u)) return false;
    if (rec.cas_epoch != static_cast<std::uint64_t>(i)) return false;
    if (rec.prev_hash != prev) return false;
    if (compute_journal_hash(rec) != rec.entry_hash) return false;
    prev = rec.entry_hash;
  }
  return journal_head_hash_ == prev;
}

bool HostFrameStack::commit_transition_locked(std::vector<DeicticFrame> next_frames, std::string op,
                                              std::string frame_id, bool is_restore, std::string* error_out) {
  if (journal_.size() >= kMaxFrameJournalRecords) {
    ++rejected_ops_total_;
    if (error_out) *error_out = "HostFrameStack: maximum journal record limit (8192) reached";
    return false;
  }
  // Prepare complete journal record and allocate vector capacity BEFORE mutating state (strong exception safety).
  const std::uint64_t next_epoch = cas_epoch_ + 1u;
  FrameJournalRecord rec;
  rec.seq = static_cast<std::uint64_t>(journal_.size() + 1u);
  rec.prev_hash = journal_head_hash_;
  rec.op = std::move(op);
  rec.frame_id = std::move(frame_id);
  rec.cas_epoch = next_epoch;
  rec.state_digest = compute_state_digest(next_frames, initial_root_world_, initial_root_speaker_,
                                          initial_utterance_now_s_);
  rec.entry_hash = compute_journal_hash(rec);
  std::string next_head = rec.entry_hash;
  journal_.reserve(journal_.size() + 1u);

  // No-throw commit phase.
  frames_.swap(next_frames);
  cas_epoch_ = next_epoch;
  if (is_restore) ++monotonic_restores_total_;
  journal_head_hash_.swap(next_head);
  journal_.push_back(std::move(rec));
  return true;
}

bool HostFrameStack::push_frame(const FramePushSpec& spec, std::string* error_out) {
  std::lock_guard<std::mutex> lock(mu_);
  auto fail = [&](const std::string& msg) {
    ++rejected_ops_total_;
    if (error_out) *error_out = msg;
    return false;
  };
  if (!verify_tip_locked()) {
    tampered_ = true;
    return fail("HostFrameStack: tamper detected — refusing push_frame (fail-closed)");
  }
  if (frames_.size() >= kMaxDeicticFrameDepth) {
    return fail("HostFrameStack: maximum frame depth (64) exceeded");
  }
  if (!is_valid_frame_token(spec.frame_id) || spec.frame_id == "ROOT") {
    return fail("HostFrameStack: invalid or reserved frame_id");
  }
  for (const DeicticFrame& existing : frames_) {
    if (existing.frame_id == spec.frame_id) {
      return fail("HostFrameStack: duplicate active frame_id '" + sanitize_error_snippet(spec.frame_id) + "'");
    }
  }
  const DeicticFrame& parent = frames_.back();
  DeicticFrame next;
  next.frame_id = spec.frame_id;
  next.coord = parent.coord;
  if (spec.world_id.has_value()) {
    if (!is_valid_frame_token(*spec.world_id)) {
      return fail("HostFrameStack: invalid world_id token");
    }
    next.coord.world_id = *spec.world_id;
  }
  if (spec.speaker_id.has_value()) {
    if (!is_valid_frame_token(*spec.speaker_id)) {
      return fail("HostFrameStack: invalid speaker_id token");
    }
    next.coord.speaker_id = *spec.speaker_id;
  }
  next.is_hypothetical = spec.is_hypothetical || parent.is_hypothetical;
  // Stalnaker modal isolation: hypothetical frames MUST NOT reuse root or any non-hypothetical ancestor's world_id.
  if (next.is_hypothetical) {
    for (const DeicticFrame& anc : frames_) {
      if (!anc.is_hypothetical && anc.coord.world_id == next.coord.world_id) {
        return fail("HostFrameStack: hypothetical frame requires distinct world_id isolated from actual worlds");
      }
    }
  }
  std::int64_t new_r = 0;
  std::int64_t new_e = 0;
  std::int64_t new_x = 0;
  if (!checked_add_i64(parent.coord.reference_time_r, spec.delta_r, new_r)) {
    return fail("HostFrameStack: signed int64 overflow in reference_time_r");
  }
  if (!checked_add_i64(parent.coord.event_time_e, spec.delta_e, new_e)) {
    return fail("HostFrameStack: signed int64 overflow in event_time_e");
  }
  if (!checked_add_i64(parent.coord.spatial_offset, spec.delta_spatial_offset, new_x)) {
    return fail("HostFrameStack: signed int64 overflow in spatial_offset");
  }
  next.coord.utterance_now_s = initial_utterance_now_s_;
  next.coord.reference_time_r = new_r;
  next.coord.event_time_e = new_e;
  next.coord.spatial_offset = new_x;
  next.coord.spatial_parity = static_cast<std::uint8_t>((parent.coord.spatial_parity ^ (spec.flip_spatial_parity ? 1u : 0u)) & 1u);
  next.created_epoch = cas_epoch_ + 1u;

  std::vector<DeicticFrame> next_frames = frames_;
  next_frames.push_back(std::move(next));
  return commit_transition_locked(std::move(next_frames), "push_frame", spec.frame_id, /*is_restore=*/false, error_out);
}

bool HostFrameStack::pop_frame(std::string_view expected_frame_id, std::string* error_out) {
  std::lock_guard<std::mutex> lock(mu_);
  auto fail = [&](const std::string& msg) {
    ++rejected_ops_total_;
    if (error_out) *error_out = msg;
    return false;
  };
  if (!verify_tip_locked()) {
    tampered_ = true;
    return fail("HostFrameStack: tamper detected — refusing pop_frame (fail-closed)");
  }
  if (frames_.size() <= 1u) {
    return fail("HostFrameStack: cannot pop ROOT frame");
  }
  if (frames_.back().frame_id != expected_frame_id) {
    return fail("HostFrameStack: non-LIFO pop rejected (top='" + sanitize_error_snippet(frames_.back().frame_id) +
                "', expected='" + sanitize_error_snippet(expected_frame_id) + "')");
  }
  const std::string popped_id = frames_.back().frame_id;
  std::vector<DeicticFrame> next_frames = frames_;
  next_frames.pop_back();
  return commit_transition_locked(std::move(next_frames), "pop_frame", popped_id, /*is_restore=*/false, error_out);
}

bool HostFrameStack::shift_reference_time(std::int64_t delta_r, std::string* error_out) {
  std::lock_guard<std::mutex> lock(mu_);
  if (!verify_tip_locked()) {
    tampered_ = true;
    ++rejected_ops_total_;
    if (error_out) *error_out = "HostFrameStack: tamper detected — refusing shift_reference_time (fail-closed)";
    return false;
  }
  std::int64_t new_r = 0;
  if (!checked_add_i64(frames_.back().coord.reference_time_r, delta_r, new_r)) {
    ++rejected_ops_total_;
    if (error_out) *error_out = "HostFrameStack: signed int64 overflow in shift_reference_time";
    return false;
  }
  std::vector<DeicticFrame> next_frames = frames_;
  next_frames.back().coord.reference_time_r = new_r;
  const std::string fid = next_frames.back().frame_id;
  return commit_transition_locked(std::move(next_frames), "shift_r", fid, /*is_restore=*/false, error_out);
}

bool HostFrameStack::shift_event_time(std::int64_t delta_e, std::string* error_out) {
  std::lock_guard<std::mutex> lock(mu_);
  if (!verify_tip_locked()) {
    tampered_ = true;
    ++rejected_ops_total_;
    if (error_out) *error_out = "HostFrameStack: tamper detected — refusing shift_event_time (fail-closed)";
    return false;
  }
  std::int64_t new_e = 0;
  if (!checked_add_i64(frames_.back().coord.event_time_e, delta_e, new_e)) {
    ++rejected_ops_total_;
    if (error_out) *error_out = "HostFrameStack: signed int64 overflow in shift_event_time";
    return false;
  }
  std::vector<DeicticFrame> next_frames = frames_;
  next_frames.back().coord.event_time_e = new_e;
  const std::string fid = next_frames.back().frame_id;
  return commit_transition_locked(std::move(next_frames), "shift_e", fid, /*is_restore=*/false, error_out);
}

bool HostFrameStack::flip_spatial_parity(std::string* error_out) {
  std::lock_guard<std::mutex> lock(mu_);
  if (!verify_tip_locked()) {
    tampered_ = true;
    ++rejected_ops_total_;
    if (error_out) *error_out = "HostFrameStack: tamper detected — refusing flip_spatial_parity (fail-closed)";
    return false;
  }
  std::vector<DeicticFrame> next_frames = frames_;
  next_frames.back().coord.spatial_parity = static_cast<std::uint8_t>((next_frames.back().coord.spatial_parity ^ 1u) & 1u);
  const std::string fid = next_frames.back().frame_id;
  return commit_transition_locked(std::move(next_frames), "flip_spatial_parity", fid, /*is_restore=*/false, error_out);
}

bool HostFrameStack::shift_spatial_offset(std::int64_t delta_x, std::string* error_out) {
  std::lock_guard<std::mutex> lock(mu_);
  if (!verify_tip_locked()) {
    tampered_ = true;
    ++rejected_ops_total_;
    if (error_out) *error_out = "HostFrameStack: tamper detected — refusing shift_spatial_offset (fail-closed)";
    return false;
  }
  std::int64_t new_x = 0;
  if (!checked_add_i64(frames_.back().coord.spatial_offset, delta_x, new_x)) {
    ++rejected_ops_total_;
    if (error_out) *error_out = "HostFrameStack: signed int64 overflow in shift_spatial_offset";
    return false;
  }
  std::vector<DeicticFrame> next_frames = frames_;
  next_frames.back().coord.spatial_offset = new_x;
  const std::string fid = next_frames.back().frame_id;
  return commit_transition_locked(std::move(next_frames), "shift_spatial_offset", fid, /*is_restore=*/false, error_out);
}

bool HostFrameStack::set_frame_local_binding(std::string_view key, std::string_view value, std::string* error_out) {
  std::lock_guard<std::mutex> lock(mu_);
  auto fail = [&](const std::string& msg) {
    ++rejected_ops_total_;
    if (error_out) *error_out = msg;
    return false;
  };
  if (!verify_tip_locked()) {
    tampered_ = true;
    return fail("HostFrameStack: tamper detected — refusing set_frame_local_binding (fail-closed)");
  }
  if (!is_valid_frame_token(key)) {
    return fail("HostFrameStack: invalid frame_local_binding key");
  }
  if (!is_valid_binding_value(value)) {
    return fail("HostFrameStack: ASSUME_DEFAULT_CRAP, UTF-8, or bounds guard rejected frame_local_binding value");
  }
  const std::string k(key);
  const bool is_new_key = (frames_.back().local_bindings.find(k) == frames_.back().local_bindings.end());
  if (is_new_key) {
    if (frames_.back().local_bindings.size() >= kMaxLocalBindingsPerFrame) {
      return fail("HostFrameStack: maximum local_bindings per frame (64) exceeded");
    }
    std::size_t total_bindings = 0u;
    for (const DeicticFrame& f : frames_) total_bindings += f.local_bindings.size();
    if (total_bindings >= kMaxTotalLocalBindings) {
      return fail("HostFrameStack: maximum total local_bindings (256) exceeded");
    }
  }
  std::vector<DeicticFrame> next_frames = frames_;
  next_frames.back().local_bindings[k] = std::string(value);
  const std::string fid = next_frames.back().frame_id;
  return commit_transition_locked(std::move(next_frames), "set_local_binding", fid, /*is_restore=*/false, error_out);
}

std::optional<std::string> HostFrameStack::resolve_frame_local_binding(std::string_view key,
                                                                       bool inherit_parent_worlds) const {
  std::lock_guard<std::mutex> lock(mu_);
  if (!verify_tip_locked() || !is_valid_frame_token(key)) return std::nullopt;
  const std::string k(key);
  const std::string& active_world = frames_.back().coord.world_id;
  const bool active_hypo = frames_.back().is_hypothetical;
  for (std::size_t i = frames_.size(); i-- > 0;) {
    const DeicticFrame& f = frames_[i];
    if (!inherit_parent_worlds && (f.coord.world_id != active_world || f.is_hypothetical != active_hypo)) continue;
    const auto it = f.local_bindings.find(k);
    if (it != f.local_bindings.end()) return it->second;
  }
  return std::nullopt;
}

std::optional<std::string> HostFrameStack::format_canonical_key_locked(std::string_view entity_name, FrameKeyMode mode,
                                                                       std::string* error_out) const {
  if (!is_valid_frame_token(entity_name)) {
    if (error_out) *error_out = "HostFrameStack: invalid entity_name token";
    return std::nullopt;
  }
  const DeicticFrame& cur = frames_.back();
  const DeicticFrame& root = frames_.front();
  // Locale-independent canonical serialization using std::to_string (never std::ostringstream).
  std::string out;
  switch (mode) {
    case FrameKeyMode::FullCoordinate:
      out.reserve(160u + entity_name.size());
      out += "seam6|h=";
      out += (cur.is_hypothetical ? "1" : "0");
      out += "|w=";
      out += cur.coord.world_id;
      out += "|sp=";
      out += cur.coord.speaker_id;
      out += "|p=";
      out += std::to_string(static_cast<unsigned>(cur.coord.spatial_parity));
      out += "|dx=";
      out += std::to_string(cur.coord.spatial_offset);
      out += "|S=";
      out += std::to_string(root.coord.utterance_now_s);
      out += "|R=";
      out += std::to_string(cur.coord.reference_time_r);
      out += "|E=";
      out += std::to_string(cur.coord.event_time_e);
      out += "|k=";
      out.append(entity_name.data(), entity_name.size());
      return out;
    case FrameKeyMode::RigidNowAnchor:
      out.reserve(64u + entity_name.size());
      out += "seam6_now|w=";
      out += root.coord.world_id;
      out += "|S=";
      out += std::to_string(root.coord.utterance_now_s);
      out += "|k=";
      out.append(entity_name.data(), entity_name.size());
      return out;
    case FrameKeyMode::WorldEntity:
      out.reserve(64u + entity_name.size());
      out += "seam6_world|h=";
      out += (cur.is_hypothetical ? "1" : "0");
      out += "|w=";
      out += cur.coord.world_id;
      out += "|k=";
      out.append(entity_name.data(), entity_name.size());
      return out;
    default:
      if (error_out) *error_out = "HostFrameStack: invalid FrameKeyMode";
      return std::nullopt;
  }
}

std::optional<std::string> HostFrameStack::resolve_canonical_var_key(std::string_view entity_name, FrameKeyMode mode,
                                                                     std::string* error_out) const {
  std::lock_guard<std::mutex> lock(mu_);
  if (!verify_tip_locked()) {
    if (error_out) *error_out = "HostFrameStack: tamper detected — refusing canonical key resolution (fail-closed)";
    return std::nullopt;
  }
  return format_canonical_key_locked(entity_name, mode, error_out);
}

bool HostFrameStack::verify_and_resolve_canonical_var_key(std::string_view entity_name, FrameKeyMode mode,
                                                          std::string& key_out, bool* tampered_out,
                                                          std::string* error_out) const {
  if (tampered_out) *tampered_out = false;
  std::lock_guard<std::mutex> lock(mu_);
  if (!verify_tip_locked()) {
    if (tampered_out) *tampered_out = true;
    if (error_out) *error_out = "HostFrameStack: tamper detected — refusing atomic verify+resolve (fail-closed)";
    return false;
  }
  const auto key = format_canonical_key_locked(entity_name, mode, error_out);
  if (!key.has_value()) return false;
  key_out = *key;
  return true;
}

FrameStackCheckpoint HostFrameStack::checkpoint() const {
  std::lock_guard<std::mutex> lock(mu_);
  if (!verify_tip_locked()) {
    throw std::runtime_error("HostFrameStack: tamper detected — refusing checkpoint (fail-closed)");
  }
  FrameStackCheckpoint cp;
  cp.frames = frames_;
  cp.checkpoint_epoch = cas_epoch_;
  cp.journal_seq = journal_.back().seq;
  cp.journal_head_hash = journal_head_hash_;
  cp.state_digest = journal_.back().state_digest;
  return cp;
}

bool HostFrameStack::restore(const FrameStackCheckpoint& cp, std::string* error_out) {
  std::lock_guard<std::mutex> lock(mu_);
  auto fail = [&](const std::string& msg) {
    ++rejected_ops_total_;
    if (error_out) *error_out = msg;
    return false;
  };
  if (!verify_tip_locked()) {
    tampered_ = true;
    return fail("HostFrameStack: tamper detected — refusing restore (fail-closed)");
  }
  if (cp.checkpoint_epoch > cas_epoch_) {
    return fail("HostFrameStack: checkpoint epoch exceeds current monotonic cas_epoch");
  }
  if (cp.journal_seq == 0u || cp.journal_seq > static_cast<std::uint64_t>(journal_.size())) {
    return fail("HostFrameStack: checkpoint journal_seq out of range for this stack");
  }
  // Authenticate checkpoint strictly against this stack's append-only journal (blocks forgery & cross-stack replay).
  const FrameJournalRecord& hist = journal_[static_cast<std::size_t>(cp.journal_seq - 1u)];
  if (hist.seq != cp.journal_seq || hist.cas_epoch != cp.checkpoint_epoch ||
      hist.entry_hash != cp.journal_head_hash || hist.state_digest != cp.state_digest) {
    return fail("HostFrameStack: checkpoint does not match this stack's journal (forged or foreign checkpoint rejected)");
  }
  if (!verify_frames_invariants_locked(cp.frames, cp.checkpoint_epoch)) {
    return fail("HostFrameStack: checkpoint frames failed structural, modal, or local_binding invariants");
  }
  const std::string recomputed = compute_state_digest(cp.frames, initial_root_world_, initial_root_speaker_,
                                                      initial_utterance_now_s_);
  if (recomputed != cp.state_digest) {
    return fail("HostFrameStack: checkpoint state_digest mismatch (tampered checkpoint rejected)");
  }
  std::vector<DeicticFrame> next_frames = cp.frames;
  const std::string fid = next_frames.back().frame_id;
  return commit_transition_locked(std::move(next_frames), "restore", fid, /*is_restore=*/true, error_out);
}

bool HostFrameStack::verify_tip_integrity() const {
  std::lock_guard<std::mutex> lock(mu_);
  return verify_tip_locked();
}

bool HostFrameStack::verify_journal() const {
  std::lock_guard<std::mutex> lock(mu_);
  return verify_journal_locked();
}

std::string HostFrameStack::state_digest() const {
  std::lock_guard<std::mutex> lock(mu_);
  return compute_state_digest(frames_, initial_root_world_, initial_root_speaker_, initial_utterance_now_s_);
}

std::string HostFrameStack::journal_head_hash() const {
  std::lock_guard<std::mutex> lock(mu_);
  return journal_head_hash_;
}

std::uint64_t HostFrameStack::cas_epoch() const {
  std::lock_guard<std::mutex> lock(mu_);
  return cas_epoch_;
}

std::size_t HostFrameStack::depth() const {
  std::lock_guard<std::mutex> lock(mu_);
  return frames_.size();
}

DeicticFrame HostFrameStack::current_frame() const {
  std::lock_guard<std::mutex> lock(mu_);
  if (frames_.empty()) throw std::logic_error("HostFrameStack: empty frame stack");
  return frames_.back();
}

DeicticFrame HostFrameStack::root_frame() const {
  std::lock_guard<std::mutex> lock(mu_);
  if (frames_.empty()) throw std::logic_error("HostFrameStack: empty frame stack");
  return frames_.front();
}

std::uint64_t HostFrameStack::monotonic_restores_total() const {
  std::lock_guard<std::mutex> lock(mu_);
  return monotonic_restores_total_;
}

std::uint64_t HostFrameStack::rejected_ops_total() const {
  std::lock_guard<std::mutex> lock(mu_);
  return rejected_ops_total_;
}

std::vector<FrameJournalRecord> HostFrameStack::journal() const {
  std::lock_guard<std::mutex> lock(mu_);
  return journal_;
}

void HostFrameStack::tamper_top_reference_time_for_test(std::int64_t corrupted_r) {
  std::lock_guard<std::mutex> lock(mu_);
  if (!frames_.empty()) {
    frames_.back().coord.reference_time_r = corrupted_r;
  }
}

void HostFrameStack::tamper_top_spatial_parity_for_test(std::uint8_t corrupted_parity) {
  std::lock_guard<std::mutex> lock(mu_);
  if (!frames_.empty()) {
    frames_.back().coord.spatial_parity = corrupted_parity;
  }
}

}  // namespace ingine::ledger
