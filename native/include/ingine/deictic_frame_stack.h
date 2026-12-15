// SPDX-License-Identifier: Apache-2.0
// Pure C++20, CUDA-free, thread-safe Host Deterministic Deictic Frame-Stack (EXP3H SEAM-6).
// Holds multi-axis speaker, spatial-parity/offset, Reichenbach (S, R, E) + rigid Kampian `now`,
// and Stalnaker modal/hypothetical scoping strictly on the host runtime so VerifiedLedgerBridge
// resolves exact canonical kind="var" keys without LLM-side coordinate binding drift.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ingine::ledger {

inline constexpr std::size_t kMaxDeicticFrameDepth = 64u;
inline constexpr std::size_t kMaxDeicticTokenBytes = 128u;
inline constexpr std::size_t kMaxLocalBindingsPerFrame = 64u;
inline constexpr std::size_t kMaxTotalLocalBindings = 256u;
inline constexpr std::size_t kMaxLocalBindingValueBytes = 4096u;
inline constexpr std::size_t kMaxFrameJournalRecords = 8192u;

enum class FrameKeyMode : std::uint8_t {
  // Full multi-axis key binding hypothetical flag, world, speaker, spatial parity/offset, rigid S, R, E, and entity.
  FullCoordinate = 0,
  // Rigid Kampian `now` anchor bound strictly to root world + immutable utterance_now_s.
  RigidNowAnchor = 1,
  // Modal world-scoped key binding hypothetical flag, active world_id, and entity.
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
  std::uint64_t stack_instance_id = 0u;
  std::uint64_t checkpoint_epoch = 0u;
  std::uint64_t journal_seq = 0u;
  std::string journal_head_hash;
  std::string state_digest;
  std::string checkpoint_auth_tag;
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

  // Thread-safe deep copy with freshly minted per-instance checkpoint identity/secret;
  // moves are deleted so moved-from empty stacks cannot exist.
  HostFrameStack(const HostFrameStack& other);
  HostFrameStack& operator=(const HostFrameStack& other);
  HostFrameStack(HostFrameStack&&) = delete;
  HostFrameStack& operator=(HostFrameStack&&) = delete;

  // Strict ASCII identifier allowlist [A-Za-z0-9._-] (1..128 bytes) + ASSUME_DEFAULT_CRAP clean check.
  static bool is_valid_frame_token(std::string_view token) noexcept;

  // Validates a frame_local_binding value: valid RFC 3629 UTF-8 (raw and URL-decoded), 1..4096 bytes,
  // no hidden/control/bidi/line-separator/variation-selector codepoints, no raw or percent-encoded shell pipes,
  // and ASSUME_DEFAULT_CRAP clean.
  static bool is_valid_binding_value(std::string_view value) noexcept;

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

  // Synthesizes a locale-independent, collision-free canonical kind="var" entity_key purely on the host runtime.
  // Returns std::nullopt if integrity is compromised, entity_name is invalid, or mode is out of range.
  std::optional<std::string> resolve_canonical_var_key(std::string_view entity_name,
                                                       FrameKeyMode mode = FrameKeyMode::FullCoordinate,
                                                       std::string* error_out = nullptr) const;

  // Atomically verifies tip + structural integrity (O(1)) and resolves canonical key under one lock hold.
  // Sets tampered_out = true when failure is due to integrity/tamper rather than invalid caller inputs.
  bool verify_and_resolve_canonical_var_key(std::string_view entity_name, FrameKeyMode mode, std::string& key_out,
                                            bool* tampered_out = nullptr, std::string* error_out = nullptr) const;

  // Monotonic keep-best checkpoint & per-instance authenticated rollback (throws std::runtime_error if tampered).
  FrameStackCheckpoint checkpoint() const;
  bool restore(const FrameStackCheckpoint& cp, std::string* error_out = nullptr);

  // O(1) tip + structural integrity verification; O(N) full genesis-to-head hash-chain verification.
  bool verify_tip_integrity() const;
  bool verify_journal() const;
  std::string state_digest() const;
  std::string journal_head_hash() const;
  std::uint64_t cas_epoch() const;
  std::size_t depth() const;
  DeicticFrame current_frame() const;
  DeicticFrame root_frame() const;
  std::uint64_t monotonic_restores_total() const;
  std::uint64_t rejected_ops_total() const;
  std::vector<FrameJournalRecord> journal() const;

  // Test-only tamper hooks to prove fail-closed refusal and zero silent tamper laundering.
  void tamper_top_reference_time_for_test(std::int64_t corrupted_r);
  void tamper_top_spatial_parity_for_test(std::uint8_t corrupted_parity);

 private:
  static std::uint64_t next_instance_id() noexcept;
  static std::array<std::uint8_t, 32> generate_checkpoint_secret();
  static std::string compute_state_digest(const std::vector<DeicticFrame>& frames, std::string_view init_world,
                                          std::string_view init_speaker, std::int64_t init_now_s);
  static std::string compute_journal_hash(const FrameJournalRecord& rec);
  std::string compute_checkpoint_auth_tag_locked(std::uint64_t journal_seq, std::uint64_t checkpoint_epoch,
                                                 std::string_view head_hash, std::string_view state_digest) const;
  bool verify_frames_invariants_locked(const std::vector<DeicticFrame>& frames, std::uint64_t max_epoch) const;
  bool verify_tip_locked() const;
  bool verify_journal_locked() const;
  std::optional<std::string> format_canonical_key_locked(std::string_view entity_name, FrameKeyMode mode,
                                                         std::string* error_out) const;
  bool commit_transition_locked(std::vector<DeicticFrame> next_frames, std::string op, std::string frame_id,
                                bool is_restore, std::string* error_out);

  mutable std::mutex mu_;
  std::uint64_t stack_instance_id_ = 0u;
  std::array<std::uint8_t, 32> checkpoint_secret_{};
  std::string initial_root_world_;
  std::string initial_root_speaker_;
  std::int64_t initial_utterance_now_s_ = 0;
  std::vector<DeicticFrame> frames_;
  std::uint64_t cas_epoch_ = 0u;
  std::uint64_t monotonic_restores_total_ = 0u;
  std::uint64_t rejected_ops_total_ = 0u;
  mutable bool tampered_ = false;
  std::string journal_head_hash_;
  std::vector<FrameJournalRecord> journal_;
};

}  // namespace ingine::ledger
