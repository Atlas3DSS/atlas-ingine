// SPDX-License-Identifier: Apache-2.0
// Offline C++20 Phase 1 Alpha Layer Gate (phase1_alpha_layer_gate/v1: M87 Dual-Wall +
// Exact Toggle-OFF 0.000000 KLD) and Stage a0 Prefill / Drop-Tank Contracts:
//   - P3: Canonical-Prefix / Dynamic-Suffix Radix Split boundary
//   - P4: Exact +log(k) multiplicity-weighted attention pointer dedup
//   - P2: Depth-Ramp 2/8 -> 3/8 -> 4/8 KV rim policy
//   - A0.3: 6x8x8 (1,536 B) VL N-Gram Cube-Map Drop-Tank + Deterministic Fixed-Lag Refuel +
//           Win-Close Dual-Collar Bolt + exact O(1) jettison.
//
// Zero network/API calls, CUDA-free, zero pickle. Default OFF everywhere; Toggle-OFF is bit-exact.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

namespace ingine::phase1 {

// ============================================================================
// 1. phase1_alpha_layer_gate/v1 (M87 Dual-Wall + Exact Toggle-OFF)
// ============================================================================

struct ToggleOffParitySpec {
  bool enabled_default = false;
  double toggle_off_kld = 0.0;
  bool toggle_off_bit_exact = true;
  std::string baseline_sha256;
  std::string toggle_off_sha256;
};

struct SensorWallSpec {
  std::string metric_name;
  std::string direction = "lte";  // "lte" or "gte"
  double observed_value = 0.0;
  double threshold_value = 0.0;
  bool real_weights_verified = true;
  std::string notes;
};

struct RooflineWallSpec {
  std::string metric_name;
  std::string direction = "gte";  // "lte" or "gte"
  double observed_value = 1.0;
  double baseline_value = 1.0;
  double threshold_value = 1.0;
  double speedup_or_ratio = 1.0;
  std::int64_t vram_bytes_saved = 0;
  std::string gpu_arch = "cpu";
  std::string notes;
};

struct GateProvenanceSpec {
  std::string source_commit;
  std::optional<std::string> evidence_sha256;
  std::optional<std::string> fixed_lag_det_sha256;
};

struct Phase1AlphaLayerGateInput {
  std::string stage = "a0_bottom_prefill";
  std::string primitive_id;
  ToggleOffParitySpec toggle_off_parity;
  SensorWallSpec sensor_wall;
  RooflineWallSpec roofline_wall;
  GateProvenanceSpec provenance;
};

// Evaluates M87 Dual-Wall + Exact Toggle-OFF fail-closed and emits canonical phase1_alpha_layer_gate/v1 JSON.
// Throws std::invalid_argument on non-finite numbers, invalid enums, or malformed hashes.
nlohmann::json emit_phase1_alpha_layer_gate_json(const Phase1AlphaLayerGateInput& input);

// ============================================================================
// 2. P4: Exact +log(k) Multiplicity-Weighted Attention Pointer Dedup
// ============================================================================

struct DedupKvGroup {
  std::vector<float> key;    // [head_dim]
  std::vector<float> value;  // [head_dim]
  std::uint32_t multiplicity = 1u;  // k >= 1 identical KV slots merged into this physical pointer
};

// Exact single-head scaled dot-product attention over deduplicated KV groups.
// When use_log_k_bias == true, adds +log(k) to group logit before softmax -> exact mathematical
// invariance vs expanded KV (rel_l2 ~ 1e-6 vs 0.4865 naive unweighted corruption).
std::vector<float> attention_pointer_dedup_f32(std::span<const float> query,
                                               std::span<const DedupKvGroup> groups,
                                               bool use_log_k_bias = true);

// Reference expanded attention (for M87 Sensor Wall verification).
std::vector<float> attention_expanded_ref_f32(std::span<const float> query,
                                              std::span<const DedupKvGroup> groups);

// ============================================================================
// 3. P2: Depth-Ramp 2/8 -> 3/8 -> 4/8 KV Rim Allocation Schedule
// ============================================================================

struct DepthRampKvRimPolicy {
  bool enabled = false;  // Default OFF -> flat/bypass (exact Toggle-OFF)
  int total_layers = 12;
  int rim_slots_denom = 8;
  int early_third_num = 2;  // layers [0, L/3)
  int mid_third_num = 3;    // layers [L/3, 2L/3)
  int deep_third_num = 4;   // layers [2L/3, L)
};

// Returns full-precision KV rim fraction in [0, 1] for layer_idx.
// When policy.enabled == false, returns fallback_flat_fraction (exact Toggle-OFF).
double depth_ramp_kv_rim_fraction(const DepthRampKvRimPolicy& policy, int layer_idx,
                                  double fallback_flat_fraction = 1.0);

// ============================================================================
// 4. A0.3: 6x8x8 (1,536 B) VL N-Gram Cube-Map Drop-Tank + Fixed-Lag Refuel + Win-Close Bolt
// ============================================================================

inline constexpr std::size_t kCubeMapFaces = 6u;
inline constexpr std::size_t kCubeMapGrid = 8u;
inline constexpr std::size_t kCubeMapTexels = kCubeMapFaces * kCubeMapGrid * kCubeMapGrid;  // 384
inline constexpr std::size_t kCubeMapPayloadBytes = kCubeMapTexels * sizeof(float);         // 1,536 B

static_assert(kCubeMapTexels == 384u, "6x8x8 Cube-Map must contain exactly 384 texels");
static_assert(kCubeMapPayloadBytes == 1536u, "6x8x8 FP32 Cube-Map Drop-Tank must be exactly 1,536 bytes");

struct CubeMapCoord {
  std::uint8_t face = 0u;  // [0..5]
  std::uint8_t u = 0u;     // [0..7]
  std::uint8_t v = 0u;     // [0..7]

  std::size_t flat_index() const noexcept {
    return static_cast<std::size_t>(face) * 64u + static_cast<std::size_t>(u) * 8u + static_cast<std::size_t>(v);
  }
};

// Deterministic FNV-1a / splitmix projection of a variable-length token n-gram -> (face, u, v).
CubeMapCoord project_vl_ngram_to_cubemap(std::span<const std::int32_t> ngram_tokens) noexcept;

struct WinCloseDualCollarConfig {
  bool enabled = false;           // Default OFF (exact Toggle-OFF)
  float fail_close_min_delta = 0.05f;   // Reject tiny/noisy biases below fail-close collar
  float win_close_conf_thresh = 0.65f;  // Fire Win-Close bolt only when confidence >= threshold
  float max_abs_logit_delta = 2.0f;     // Hard clamp preventing outlier logit corruption
};

struct CubeMapLookupOutcome {
  bool hit = false;
  bool win_close_fired = false;
  bool fail_close_rejected = false;
  CubeMapCoord coord{};
  float logit_delta = 0.0f;
};

class CubeMapDropTank6x8x8 {
 public:
  CubeMapDropTank6x8x8() noexcept = default;

  // Toggle-OFF / O(1) jettison: clears active attachment in O(1) with exact zero drag.
  void jettison() noexcept {
    attached_ = false;
    active_epoch_ = 0u;
    texels_.fill(0.0f);
    confidence_.fill(0.0f);
    nonzero_texels_ = 0u;
  }

  bool is_attached() const noexcept { return attached_; }
  std::uint64_t active_epoch() const noexcept { return active_epoch_; }
  std::size_t nonzero_texels() const noexcept { return nonzero_texels_; }
  static constexpr std::size_t payload_bytes() noexcept { return kCubeMapPayloadBytes; }

  // Swap in a refueled 1,536 B payload + per-texel confidence map atomically at chunk boundary.
  void install_tank(const std::array<float, kCubeMapTexels>& texels,
                    const std::array<float, kCubeMapTexels>& confidence,
                    std::uint64_t epoch);

  // Serialize / deserialize exact 1,536-byte little-endian IEEE-754 payload.
  std::array<std::uint8_t, kCubeMapPayloadBytes> serialize_payload_bytes() const noexcept;
  std::string payload_sha256() const;

  // O(1) Cube-Map lookup with Win-Close dual-collar gating.
  // When !attached_ or !collar.enabled, returns hit=false, logit_delta=0.0f (exact zero drag).
  CubeMapLookupOutcome lookup(std::span<const std::int32_t> ngram_tokens,
                              const WinCloseDualCollarConfig& collar) const noexcept;

  // Applies Drop-Tank logit delta into target_token slot; when disabled/jettisoned, touches 0 bytes.
  void apply_logit_bias(std::span<float> logits, std::int32_t target_token,
                        std::span<const std::int32_t> ngram_tokens,
                        const WinCloseDualCollarConfig& collar) const noexcept;

 private:
  bool attached_ = false;
  std::uint64_t active_epoch_ = 0u;
  std::size_t nonzero_texels_ = 0u;
  std::array<float, kCubeMapTexels> texels_{};
  std::array<float, kCubeMapTexels> confidence_{};
};

// Deterministic Fixed-Lag Async Refuel Queue ("Chinese-Typewriter Fixed-Lag Refuel"):
// Guarantees that chunk `t` ALWAYS consumes the tank built from chunk `t - lag_chunks` (never racing
// on wall-clock timing), yielding a bit-exact `fixed_lag_det_sha256` across arbitrary async jitter.
struct RefuelChunkSpec {
  std::uint64_t chunk_id = 0u;
  std::array<float, kCubeMapTexels> texels{};
  std::array<float, kCubeMapTexels> confidence{};
};

class FixedLagRefuelSchedule {
 public:
  explicit FixedLagRefuelSchedule(std::size_t lag_chunks = 1u);

  std::size_t lag_chunks() const noexcept { return lag_chunks_; }

  // Enqueue the tank computed from `chunk_id`; becomes eligible exactly at `chunk_id + lag_chunks`.
  void submit_completed_tank(RefuelChunkSpec spec);

  // Install the exact scheduled tank for `consume_chunk_id` (if ready at fixed lag) into `tank`.
  // Returns true iff a new tank was installed; updates rolling deterministic digest.
  bool advance_and_install(std::uint64_t consume_chunk_id, CubeMapDropTank6x8x8& tank);

  // Deterministic 64-hex SHA-256 over all installed (consume_chunk_id, source_chunk_id, payload_sha256) events.
  std::string fixed_lag_det_sha256() const;
  std::uint64_t installs_completed() const noexcept { return installs_completed_; }

 private:
  std::size_t lag_chunks_ = 1u;
  std::vector<RefuelChunkSpec> pending_;
  std::string transcript_;
  std::uint64_t installs_completed_ = 0u;
};

}  // namespace ingine::phase1
