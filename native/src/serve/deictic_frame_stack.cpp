// SPDX-License-Identifier: Apache-2.0
#include "ingine/deictic_frame_stack.h"

#include "core/sha256.h"
#include "ingine/verified_ledger_recall.h"

#include <cctype>
#include <limits>
#include <sstream>
#include <stdexcept>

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
    if (c <= 0x20u || c == 0x7fu) return false;  // ASCII control or space
    if (c == '|' || c == '=' || c == ':' || c == '/' || c == '\\' || c == ';') return false;
  }
  try {
    if (!scan_assume_default_crap(token).clean) return false;
  } catch (...) {
    return false;
  }
  return true;
}

std::string HostFrameStack::compute_state_digest(const std::vector<DeicticFrame>& frames) {
  std::string buf;
  buf.reserve(frames.size() * 160u);
  append_u64(buf, static_cast<std::uint64_t>(frames.size()));
  for (const DeicticFrame& f : frames) {
    append_len_prefixed(buf, f.frame_id);
    append_len_prefixed(buf, f.coord.world_id);
    append_len_prefixed(buf, f.coord.speaker_id);
    append_u64(buf, static_cast<std::uint64_t>(f.coord.spatial_parity & 1u));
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
    : journal_head_hash_(kFrameGenesisHash) {
  if (!is_valid_frame_token(root_world)) {
    throw std::invalid_argument("HostFrameStack: invalid root_world token");
  }
  if (!is_valid_frame_token(root_speaker)) {
    throw std::invalid_argument("HostFrameStack: invalid root_speaker token");
  }
  DeicticFrame root;
  root.frame_id = "ROOT";
  root.coord.world_id = std::move(root_world);
  root.coord.speaker_id = std::move(root_speaker);
  root.coord.spatial_parity = 0u;
  root.coord.spatial_offset = 0;
  root.coord.utterance_now_s = utterance_now_s;
  root.coord.reference_time_r = utterance_now_s;
  root.coord.event_time_e = utterance_now_s;
  root.is_hypothetical = false;
  root.created_epoch = 0u;
  frames_.push_back(std::move(root));
  append_journal("init", "ROOT");
}

void HostFrameStack::append_journal(std::string op, std::string frame_id) {
  FrameJournalRecord rec;
  rec.seq = static_cast<std::uint64_t>(journal_.size() + 1u);
  rec.prev_hash = journal_head_hash_;
  rec.op = std::move(op);
  rec.frame_id = std::move(frame_id);
  rec.cas_epoch = cas_epoch_;
  rec.state_digest = compute_state_digest(frames_);
  rec.entry_hash = compute_journal_hash(rec);
  journal_head_hash_ = rec.entry_hash;
  journal_.push_back(std::move(rec));
}

bool HostFrameStack::push_frame(const FramePushSpec& spec, std::string* error_out) {
  auto fail = [&](const std::string& msg) {
    ++rejected_ops_total_;
    if (error_out) *error_out = msg;
    return false;
  };
  if (frames_.size() >= kMaxDeicticFrameDepth) {
    return fail("HostFrameStack: maximum frame depth (64) exceeded");
  }
  if (!is_valid_frame_token(spec.frame_id) || spec.frame_id == "ROOT") {
    return fail("HostFrameStack: invalid or reserved frame_id");
  }
  for (const DeicticFrame& existing : frames_) {
    if (existing.frame_id == spec.frame_id) {
      return fail("HostFrameStack: duplicate active frame_id '" + spec.frame_id + "'");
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
  // Rigid Kampian `now`: utterance_now_s is strictly inherited unmodified from root.
  next.coord.utterance_now_s = frames_.front().coord.utterance_now_s;
  next.coord.reference_time_r = new_r;
  next.coord.event_time_e = new_e;
  next.coord.spatial_offset = new_x;
  next.coord.spatial_parity = static_cast<std::uint8_t>((parent.coord.spatial_parity ^ (spec.flip_spatial_parity ? 1u : 0u)) & 1u);
  next.is_hypothetical = spec.is_hypothetical || parent.is_hypothetical;
  ++cas_epoch_;
  next.created_epoch = cas_epoch_;
  frames_.push_back(std::move(next));
  append_journal("push_frame", spec.frame_id);
  return true;
}

bool HostFrameStack::pop_frame(std::string_view expected_frame_id, std::string* error_out) {
  auto fail = [&](const std::string& msg) {
    ++rejected_ops_total_;
    if (error_out) *error_out = msg;
    return false;
  };
  if (frames_.size() <= 1u) {
    return fail("HostFrameStack: cannot pop ROOT frame");
  }
  if (frames_.back().frame_id != expected_frame_id) {
    return fail("HostFrameStack: non-LIFO pop rejected (top='" + frames_.back().frame_id + "', expected='" +
                std::string(expected_frame_id) + "')");
  }
  const std::string popped_id = frames_.back().frame_id;
  frames_.pop_back();
  ++cas_epoch_;
  append_journal("pop_frame", popped_id);
  return true;
}

bool HostFrameStack::shift_reference_time(std::int64_t delta_r, std::string* error_out) {
  std::int64_t new_r = 0;
  if (!checked_add_i64(frames_.back().coord.reference_time_r, delta_r, new_r)) {
    ++rejected_ops_total_;
    if (error_out) *error_out = "HostFrameStack: signed int64 overflow in shift_reference_time";
    return false;
  }
  frames_.back().coord.reference_time_r = new_r;
  ++cas_epoch_;
  append_journal("shift_r", frames_.back().frame_id);
  return true;
}

bool HostFrameStack::shift_event_time(std::int64_t delta_e, std::string* error_out) {
  std::int64_t new_e = 0;
  if (!checked_add_i64(frames_.back().coord.event_time_e, delta_e, new_e)) {
    ++rejected_ops_total_;
    if (error_out) *error_out = "HostFrameStack: signed int64 overflow in shift_event_time";
    return false;
  }
  frames_.back().coord.event_time_e = new_e;
  ++cas_epoch_;
  append_journal("shift_e", frames_.back().frame_id);
  return true;
}

bool HostFrameStack::flip_spatial_parity(std::string* /*error_out*/) {
  frames_.back().coord.spatial_parity = static_cast<std::uint8_t>((frames_.back().coord.spatial_parity ^ 1u) & 1u);
  ++cas_epoch_;
  append_journal("flip_spatial_parity", frames_.back().frame_id);
  return true;
}

bool HostFrameStack::shift_spatial_offset(std::int64_t delta_x, std::string* error_out) {
  std::int64_t new_x = 0;
  if (!checked_add_i64(frames_.back().coord.spatial_offset, delta_x, new_x)) {
    ++rejected_ops_total_;
    if (error_out) *error_out = "HostFrameStack: signed int64 overflow in shift_spatial_offset";
    return false;
  }
  frames_.back().coord.spatial_offset = new_x;
  ++cas_epoch_;
  append_journal("shift_spatial_offset", frames_.back().frame_id);
  return true;
}

bool HostFrameStack::set_frame_local_binding(std::string_view key, std::string_view value, std::string* error_out) {
  auto fail = [&](const std::string& msg) {
    ++rejected_ops_total_;
    if (error_out) *error_out = msg;
    return false;
  };
  if (!is_valid_frame_token(key)) {
    return fail("HostFrameStack: invalid frame_local_binding key");
  }
  if (value.empty() || value.size() > 4096u || !scan_assume_default_crap(value).clean) {
    return fail("HostFrameStack: ASSUME_DEFAULT_CRAP or bounds guard rejected frame_local_binding value");
  }
  frames_.back().local_bindings[std::string(key)] = std::string(value);
  ++cas_epoch_;
  append_journal("set_local_binding", frames_.back().frame_id);
  return true;
}

std::optional<std::string> HostFrameStack::resolve_frame_local_binding(std::string_view key,
                                                                       bool inherit_parent_worlds) const {
  if (!is_valid_frame_token(key)) return std::nullopt;
  const std::string k(key);
  const std::string& active_world = frames_.back().coord.world_id;
  for (std::size_t i = frames_.size(); i-- > 0;) {
    const DeicticFrame& f = frames_[i];
    if (!inherit_parent_worlds && f.coord.world_id != active_world) continue;
    const auto it = f.local_bindings.find(k);
    if (it != f.local_bindings.end()) return it->second;
  }
  return std::nullopt;
}

std::optional<std::string> HostFrameStack::resolve_canonical_var_key(std::string_view entity_name, FrameKeyMode mode,
                                                                     std::string* error_out) const {
  if (!is_valid_frame_token(entity_name)) {
    if (error_out) *error_out = "HostFrameStack: invalid entity_name token";
    return std::nullopt;
  }
  std::ostringstream oss;
  const DeicticFrame& cur = frames_.back();
  const DeicticFrame& root = frames_.front();
  switch (mode) {
    case FrameKeyMode::FullCoordinate:
      oss << "seam6|w=" << cur.coord.world_id
          << "|sp=" << cur.coord.speaker_id
          << "|p=" << static_cast<unsigned>(cur.coord.spatial_parity & 1u)
          << "|dx=" << cur.coord.spatial_offset
          << "|S=" << root.coord.utterance_now_s
          << "|R=" << cur.coord.reference_time_r
          << "|E=" << cur.coord.event_time_e
          << "|k=" << entity_name;
      break;
    case FrameKeyMode::RigidNowAnchor:
      oss << "seam6_now|w=" << root.coord.world_id
          << "|S=" << root.coord.utterance_now_s
          << "|k=" << entity_name;
      break;
    case FrameKeyMode::WorldEntity:
      oss << "seam6_world|w=" << cur.coord.world_id
          << "|k=" << entity_name;
      break;
  }
  return oss.str();
}

FrameStackCheckpoint HostFrameStack::checkpoint() const {
  FrameStackCheckpoint cp;
  cp.frames = frames_;
  cp.checkpoint_epoch = cas_epoch_;
  cp.state_digest = compute_state_digest(frames_);
  return cp;
}

bool HostFrameStack::restore(const FrameStackCheckpoint& cp, std::string* error_out) {
  auto fail = [&](const std::string& msg) {
    ++rejected_ops_total_;
    if (error_out) *error_out = msg;
    return false;
  };
  if (cp.frames.empty() || cp.frames.size() > kMaxDeicticFrameDepth) {
    return fail("HostFrameStack: checkpoint frame stack empty or exceeds max depth");
  }
  if (cp.frames.front().frame_id != "ROOT") {
    return fail("HostFrameStack: checkpoint root frame_id must be ROOT");
  }
  if (cp.checkpoint_epoch > cas_epoch_) {
    return fail("HostFrameStack: checkpoint epoch exceeds current monotonic cas_epoch");
  }
  if (cp.frames.front().coord.utterance_now_s != frames_.front().coord.utterance_now_s) {
    return fail("HostFrameStack: checkpoint utterance_now_s violates rigid Kampian now invariant");
  }
  std::vector<std::string_view> seen_ids;
  seen_ids.reserve(cp.frames.size());
  for (std::size_t i = 0; i < cp.frames.size(); ++i) {
    const DeicticFrame& f = cp.frames[i];
    if (!is_valid_frame_token(f.frame_id) || !is_valid_frame_token(f.coord.world_id) ||
        !is_valid_frame_token(f.coord.speaker_id)) {
      return fail("HostFrameStack: checkpoint contains invalid frame token");
    }
    if (f.coord.utterance_now_s != frames_.front().coord.utterance_now_s) {
      return fail("HostFrameStack: checkpoint frame utterance_now_s drift detected");
    }
    for (std::string_view prev_id : seen_ids) {
      if (prev_id == f.frame_id) {
        return fail("HostFrameStack: checkpoint contains duplicate frame_id");
      }
    }
    seen_ids.push_back(f.frame_id);
  }
  const std::string recomputed = compute_state_digest(cp.frames);
  if (recomputed != cp.state_digest) {
    return fail("HostFrameStack: checkpoint state_digest mismatch (tampered checkpoint rejected)");
  }
  frames_ = cp.frames;
  ++cas_epoch_;  // Strictly monotonic epoch: rollback never rewinds CAS sequence.
  ++monotonic_restores_total_;
  append_journal("restore", frames_.back().frame_id);
  return true;
}

bool HostFrameStack::verify_journal() const {
  if (frames_.empty() || journal_.empty()) return false;
  std::string prev = kFrameGenesisHash;
  for (std::size_t i = 0; i < journal_.size(); ++i) {
    const FrameJournalRecord& rec = journal_[i];
    if (rec.seq != static_cast<std::uint64_t>(i + 1u)) return false;
    if (rec.prev_hash != prev) return false;
    if (compute_journal_hash(rec) != rec.entry_hash) return false;
    prev = rec.entry_hash;
  }
  if (journal_head_hash_ != prev) return false;
  return journal_.back().state_digest == compute_state_digest(frames_);
}

std::string HostFrameStack::state_digest() const { return compute_state_digest(frames_); }

std::string HostFrameStack::journal_head_hash() const { return journal_head_hash_; }

void HostFrameStack::tamper_top_reference_time_for_test(std::int64_t corrupted_r) {
  if (!frames_.empty()) {
    frames_.back().coord.reference_time_r = corrupted_r;
  }
}

}  // namespace ingine::ledger
