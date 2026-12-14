// SPDX-License-Identifier: Apache-2.0
// Pure C++20, CUDA-free Host Deterministic Deictic Frame-Stack (EXP3H SEAM-6).
// Holds multi-axis speaker, spatial-parity/offset, Reichenbach (S, R, E) + rigid Kampian `now`,
// and Stalnaker modal/hypothetical scoping strictly on the host runtime so VerifiedLedgerBridge
// resolves exact canonical kind="var" keys without LLM-side coordinate binding drift.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ingine::ledger {

inline constexpr std::size_t kMaxDeicticFrameDepth = 64u;
inline constexpr std::size_t kMaxDeicticTokenBytes = 128u;

enum class FrameKeyMode : std::uint8_t {
  // Full multi-axis key binding world, speaker, spatial parity/offset, rigid S, R, E, and entity.
  FullCoordinate = 0,
  // Rigid Kampian `now` anchor bound strictly to root world + immutable utterance_now_s.
  RigidNowAnchor = 1,
  // Modal world-scoped key binding active world_id and entity (isolates hypothetical vs actual worlds).
  WorldEntity = 2,
};

struct DeicticCoordinate {
  std::string world_id = "W0_ACTUAL";
  std::string speaker_id = "root";
  std::uint8_t spatial_parity = 0u;  // 0 = HERE, 1 = THERE (exact mod-2 involution)
  std::int64_t spatial_offset = 0;   // checked signed spatial coordinate
  std::int64_t utterance_now_s = 0;  // rigid Kampian `now` (S); immutable after root construction
  std::int64_t reference_time_r = 0; // Reichenbach reference time (R); checked signed int64
  std::int64_t event_time_e = 0;     // Reichenbach event time (E); checked signed int64

  bool operator==(const DeicticCoordinate& o) const noexcept = default;
};

struct FramePushSpec {
  std::string frame_id;
  std::optional<std::string> world_id;
  std::optional<std::string> speaker_id;
  std::int64_t delta_r = 0;
  std::int64_t delta_e = 0;
  bool flip_spatial_parity = false;
  std::int64_t delta_spatial_offset = 0;
  bool is_hypothetical = false;
};

struct DeicticFrame {
  std::string frame_id;
  DeicticCoordinate coord;
  bool is_hypothetical = false;
  std::uint64_t created_epoch = 0u;
  // Frame-local overlay dropped atomically on pop_frame() to prevent hypothetical -> actual leakage.
  std::map<std::string, std::string> local_bindings;

  bool operator==(const DeicticFrame& o) const noexcept = default;
};

struct FrameStackCheckpoint {
  std::vector<DeicticFrame> frames;
  std::uint64_t checkpoint_epoch = 0u;
  std::string state_digest;
};

struct FrameJournalRecord {
  std::uint64_t seq = 0u;
  std::string prev_hash;
  std::string entry_hash;
  std::string op;
  std::string frame_id;
  std::uint64_t cas_epoch = 0u;
  std::string state_digest;
};

class HostFrameStack {
 public:
  explicit HostFrameStack(std::string root_world = "W0_ACTUAL", std::string root_speaker = "root",
                          std::int64_t utterance_now_s = 0);

  // Strict canonical token validator: non-empty, <= kMaxDeicticTokenBytes, no whitespace,
  // no key delimiters ('|', '=', ':', '/'), no ASCII controls, no hidden Unicode / ASSUME_DEFAULT_CRAP.
  static bool is_valid_frame_token(std::string_view token) noexcept;

  bool push_frame(const FramePushSpec& spec, std::string* error_out = nullptr);
  // Strict LIFO pop: rejects popping ROOT and rejects non-LIFO expected_frame_id mismatches fail-closed.
  bool pop_frame(std::string_view expected_frame_id, std::string* error_out = nullptr);

  bool shift_reference_time(std::int64_t delta_r, std::string* error_out = nullptr);
  bool shift_event_time(std::int64_t delta_e, std::string* error_out = nullptr);
  bool flip_spatial_parity(std::string* error_out = nullptr);
  bool shift_spatial_offset(std::int64_t delta_x, std::string* error_out = nullptr);

  bool set_frame_local_binding(std::string_view key, std::string_view value, std::string* error_out = nullptr);
  std::optional<std::string> resolve_frame_local_binding(std::string_view key,
                                                         bool inherit_parent_worlds = true) const;

  // Synthesizes a collision-free canonical kind="var" entity_key purely on the host runtime.
  std::optional<std::string> resolve_canonical_var_key(std::string_view entity_name,
                                                       FrameKeyMode mode = FrameKeyMode::FullCoordinate,
                                                       std::string* error_out = nullptr) const;

  // Monotonic keep-best checkpoint & verified rollback (preserves monotonic cas_epoch and journal chain).
  FrameStackCheckpoint checkpoint() const;
  bool restore(const FrameStackCheckpoint& cp, std::string* error_out = nullptr);

  bool verify_journal() const;
  std::string state_digest() const;
  std::string journal_head_hash() const;
  std::uint64_t cas_epoch() const noexcept { return cas_epoch_; }
  std::size_t depth() const noexcept { return frames_.size(); }
  const DeicticFrame& current_frame() const noexcept { return frames_.back(); }
  const DeicticFrame& root_frame() const noexcept { return frames_.front(); }
  std::uint64_t monotonic_restores_total() const noexcept { return monotonic_restores_total_; }
  std::uint64_t rejected_ops_total() const noexcept { return rejected_ops_total_; }
  const std::vector<FrameJournalRecord>& journal() const noexcept { return journal_; }

  // Test-only tamper hook to prove fail-closed verification on journal/state corruption.
  void tamper_top_reference_time_for_test(std::int64_t corrupted_r);

 private:
  static std::string compute_state_digest(const std::vector<DeicticFrame>& frames);
  static std::string compute_journal_hash(const FrameJournalRecord& rec);
  void append_journal(std::string op, std::string frame_id);

  std::vector<DeicticFrame> frames_;
  std::uint64_t cas_epoch_ = 0u;
  std::uint64_t monotonic_restores_total_ = 0u;
  std::uint64_t rejected_ops_total_ = 0u;
  std::string journal_head_hash_;
  std::vector<FrameJournalRecord> journal_;
};

}  // namespace ingine::ledger
