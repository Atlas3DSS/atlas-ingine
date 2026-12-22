// SPDX-License-Identifier: Apache-2.0
// Native C++20 Visual Diphthongs & Layer-0 Art-Theory / Ophthalmologic ISA
//   Upstream: Atlas3DSS/visual-diphthongs (main @ 1ab54651ccce)
//   Contract: schemas/visual-diphthongs.schema.json (visual_diphthongs/v1)
//
// Zero neural weights, zero network/API calls, zero pickle, CUDA-free deterministic float64/int32.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

namespace ingine::wave37 {

// Row-major H x W x 3 image containers.
struct ImageU8 {
  int height = 0;
  int width = 0;
  std::vector<std::uint8_t> data;  // size == height * width * 3
};

struct ImageI32 {
  int height = 0;
  int width = 0;
  std::vector<std::int32_t> data;  // size == height * width * 3
};

struct ImageF64 {
  int height = 0;
  int width = 0;
  std::vector<double> data;  // size == height * width * 3
};

struct Cdf53IntSubbands {
  ImageI32 ll;
  ImageI32 lh;
  ImageI32 hl;
  ImageI32 hh;
};

struct Cdf53FloatSubbands {
  ImageF64 ll;
  ImageF64 lh;
  ImageF64 hl;
  ImageF64 hh;
};

struct HfLeafF64 {
  ImageF64 lh;
  ImageF64 hl;
  ImageF64 hh;
};

struct Layer0BlockCounts {
  std::int64_t ezw = 0;
  std::int64_t chiaroscuro = 0;
  std::int64_t brine = 0;
  std::int64_t gamut = 0;
};

struct Framers4MatDickeResult {
  ImageF64 rgb01_pre_downcast;
  ImageU8 rgb_uint8;
  double pre_downcast_ll_max_drift = 0.0;
  double post_gamut_ll_max_drift = 0.0;
  double toggle_off_exact_diff = 0.0;
  double mean_macadam_jnd_from_anchor = 0.0;
  Layer0BlockCounts layer0_blocks;
};

struct MuellerGateResult {
  std::vector<std::array<double, 4>> stokes_out;
  std::int64_t n_blocked = 0;
  double malus_idempotence_err = 0.0;
};

// 1. Exact Bijective Lifting: YCoCg-R (Malvar 2003) & CDF 5/3 (Sweldens 1996)
ImageI32 rgb_to_ycocg_r(const ImageU8& rgb);
ImageU8 ycocg_r_to_rgb(const ImageI32& ycocg, bool clip = true);
ImageF64 rgb_to_ycocg_float(const ImageF64& rgb01);
ImageF64 ycocg_float_to_rgb(const ImageF64& ycc, bool clip = false);

Cdf53IntSubbands cdf53_2d_fwd_int(const ImageI32& img);
ImageI32 cdf53_2d_inv_int(const Cdf53IntSubbands& sb);
Cdf53FloatSubbands cdf53_2d_fwd_float(const ImageF64& img);
ImageF64 cdf53_2d_inv_float(const Cdf53FloatSubbands& sb);

// 2. Layer-0 Art-Theory & Ophthalmologic Exclusion Opcodes (0 neural weights)
std::pair<ImageF64, std::int64_t> op_gamut_clamp(const ImageF64& rgb01);
std::int64_t op_ezw_zerotree_clamp(const ImageF64& ll, ImageF64& lh, ImageF64& hl, ImageF64& hh,
                                   double gain = 1.75, double floor_eps = 0.02);
ImageF64 op_kubelka_munk_mix(const ImageF64& rgb_a, const ImageF64& rgb_b, double weight_b, double eps = 1e-4);
std::pair<ImageF64, std::int64_t> op_chiaroscuro_chevreul_lock(const ImageF64& ll_ycc, const ImageF64& hf_band,
                                                               double shadow_thresh = 0.12,
                                                               double max_chroma_ratio = 1.15);
std::vector<double> op_macadam_jnd_distance(const ImageF64& rgb_a, const ImageF64& rgb_b);
MuellerGateResult op_mueller_polarizer_gate(const std::vector<std::array<double, 4>>& stokes, double angle_rad = 0.0);
std::pair<ImageF64, std::int64_t> op_brine_nogood_block(const ImageF64& hf_band, double spike_ratio = 4.5,
                                                        double min_spike_abs = 0.08);

// 3. Framer's 4-Mat Tunable Dicke Switch inside exact ker(LL) (pre-downcast float64)
std::array<HfLeafF64, 4> build_4_mottled_mat_leaves(const ImageF64& ll);
Framers4MatDickeResult framers_4mat_dicke_ker_ll_blend(const ImageF64& rgb01_anchor,
                                                       const std::array<HfLeafF64, 4>& mat_leaves,
                                                       const std::array<double, 4>& simplex_weights,
                                                       double dicke_polarity = 1.0,
                                                       bool enable_layer0_opcodes = true);

// 4. Fail-closed Draft 2020-12 `visual_diphthongs/v1` contract builder & emitter
struct VisualDiphthongsQuery {
  std::string anchor_id = "synthetic_macaw_64x64";
  std::array<double, 4> simplex_weights = {0.25, 0.25, 0.25, 0.25};
  double dicke_polarity = 1.0;
  bool enable_layer0_opcodes = true;
  std::string pack_id = "dialect_A_kodim19_stone_fence";
  bool consent_granted = false;  // Fail-closed default: 0 bits loaded without explicit artist consent
};

struct VisualDiphthongsPayload {
  std::string schema_version = "visual_diphthongs/v1";
  bool certifies_zero_unknowns = false;
  int external_api_calls = 0;
  bool zero_pickle = true;
  std::string source_repo = "Atlas3DSS/visual-diphthongs";
  std::string source_commit = "1ab54651ccce";

  // Section 1: Framer 4-Mat Dicke Switch inside ker(LL)
  std::string anchor_id;
  bool enable_layer0_opcodes = true;
  std::array<double, 4> simplex_weights = {0.25, 0.25, 0.25, 0.25};
  double dicke_polarity = 1.0;
  double toggle_off_exact_diff = 0.0;
  double pre_downcast_ll_max_drift = 0.0;
  double post_gamut_ll_max_drift = 0.0;
  double mean_macadam_jnd_from_anchor = 0.0;
  Layer0BlockCounts layer0_blocks;

  // Section 2: Layer-0 Art-Theory & Ophthalmologic Opcodes
  bool integer_bijection_zero_err = false;
  double km_green_excess = 0.0;
  double linear_green_excess = 0.0;
  double km_macadam_jnd_separation = 0.0;
  std::int64_t mueller_adversarial_tested = 0;
  std::int64_t mueller_n_blocked = 0;
  std::int64_t mueller_residual_violations = 0;
  std::int64_t mueller_clean_false_positives = 0;
  double malus_idempotence_err = 0.0;
  std::int64_t gamut_blocked = 0;
  std::int64_t gamut_residual_violations = 0;
  std::int64_t ezw_blocked = 0;
  std::int64_t chiaroscuro_blocked = 0;
  std::int64_t chiaroscuro_residual_bleed = 0;
  std::int64_t brine_spikes_blocked = 0;
  double brine_coherent_drift = 0.0;

  // Section 3: Sovereign <50 KB Artist Pack Vault (fail-closed consent=false -> 0 bits)
  std::string pack_id;
  bool consent_granted = false;
  bool active = false;
  std::int64_t loaded_bytes = 0;
  std::optional<std::string> pack_sha256;
  double pack_toggle_off_exact_diff = 0.0;
  double bpd_delta = 0.0;
  double jsd_delta = 0.0;
  std::string honest_seam_note;
};

VisualDiphthongsPayload run_visual_diphthongs_preset(const VisualDiphthongsQuery& query = {});
nlohmann::json emit_visual_diphthongs_json(const VisualDiphthongsPayload& payload);

}  // namespace ingine::wave37
