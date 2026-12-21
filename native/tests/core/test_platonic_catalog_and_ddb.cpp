// Offline C++20 CTest suite for first-class Atlas Platonic catalog, Platonic controls,
// sidecar inspectors (.bullion / .ngflea / multiscript_v2), and platonic-ddb-opcode-pop.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/sha256.h"
#include "ingine/platonic_catalog.h"
#include "ingine/platonic_ddb_pop.h"

namespace {

using ingine::wave37::BroadcastDelayBuffer4Lane;
using ingine::wave37::FractionalizedSubspaceDDB;
using ingine::wave37::OpcodePopResult;
using ingine::wave37::PlatonicControlsPayload;
using ingine::wave37::PlatonicSuggestionQuery;
using ingine::wave37::SchmittKneePolarityFlipper;
using ingine::wave37::VLNgramOpcodePopMembrane;

#define REQUIRE(cond)                                                              \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
      std::exit(1);                                                                \
    }                                                                              \
  } while (0)

template <typename Fn>
void require_throws(Fn&& fn, const char* label) {
  try {
    fn();
  } catch (const std::exception&) {
    return;
  }
  std::fprintf(stderr, "FAIL: expected exception for %s\n", label);
  std::exit(1);
}

void test_ddb_opcode_pop_and_broadcast_buffer() {
  // 1. Deterministic 0-ULP op-code quantization + zero-revisit DDB backjump
  const std::vector<double> ray = {0.9, -0.45, 0.0, 0.3, -0.9, 0.6, -0.15, 0.75};
  const std::vector<int> secret = ingine::wave37::quantize_to_int_opcodes(ray, 8);
  REQUIRE(secret.size() == 8u);
  for (int q : secret) {
    REQUIRE(q >= -4 && q <= 3);
  }

  VLNgramOpcodePopMembrane membrane(secret);
  FractionalizedSubspaceDDB ddb(8);
  std::vector<int> cand(8u, -4);
  bool popped = false;
  while (!popped && membrane.queries() < 100u) {
    REQUIRE(ddb.verify_candidate_clean(cand));
    const OpcodePopResult r = membrane.probe_1bit(cand);
    if (r.popped) {
      popped = true;
      break;
    }
    REQUIRE(r.culprit.has_value());
    cand = ddb.dynamic_backjump_step(cand, *r.culprit);
  }
  REQUIRE(popped);
  REQUIRE(ddb.revisit_violations() == 0u);
  REQUIRE(membrane.queries() <= 64u);
  REQUIRE(membrane.pops() == 1u);

  // 2. Schmitt polarity flipper hysteresis
  SchmittKneePolarityFlipper flipper("nogood", 0.85, 0.25);
  REQUIRE(flipper.step(0, 0.50, false) == "nogood");
  REQUIRE(flipper.flips().empty());
  REQUIRE(flipper.step(1, 0.90, false) == "greedy");
  REQUIRE(flipper.flips().size() == 1u && flipper.flips().back().reason == "schmitt_high_knee");
  REQUIRE(flipper.step(2, 0.50, false) == "greedy");  // hysteresis holds
  REQUIRE(flipper.step(3, 0.20, false) == "nogood");
  REQUIRE(flipper.flips().size() == 2u && flipper.flips().back().reason == "schmitt_low_knee");
  REQUIRE(flipper.step(4, 0.50, true) == "greedy");
  REQUIRE(flipper.flips().size() == 3u && flipper.flips().back().reason == "1bit_pop_knee");

  // 3. Causal 4-lane broadcast delay buffer catches & repairs bad frames before emission
  BroadcastDelayBuffer4Lane<int> buf(
      4u,
      [](const int& x) { return x < 0; },
      [](const int& x) { return -x; });
  std::vector<int> emitted;
  for (int x : {1, -2, 3, 4, -5, 6, 7}) {
    if (auto out = buf.push(x); out.has_value()) {
      emitted.push_back(*out);
    }
  }
  for (int out : buf.flush()) {
    emitted.push_back(out);
  }
  REQUIRE(buf.pops_caught_before_emit() == 2u);
  REQUIRE(buf.frames_emitted() == 7u);
  REQUIRE(emitted == (std::vector<int>{1, 2, 3, 4, 5, 6, 7}));

  // 4. 0-byte implicit VL-LZP round-trip exact SHA-256
  std::string text;
  for (int i = 0; i < 64; ++i) {
    text += "Atlas Platonic 0-byte VL-LZP causal match check #";
    text += std::to_string(i % 7);
    text += "; ";
  }
  const auto ch = ingine::wave37::compress_0byte_vl_lzp_channels(
      reinterpret_cast<const std::uint8_t*>(text.data()), text.size(), 4u, 16u, 2u);
  REQUIRE(ch.pops_accepted >= 10u);
  REQUIRE(ch.coverage_pct > 90.0);
  const auto rec = ingine::wave37::decompress_0byte_vl_lzp_channels(ch);
  REQUIRE(rec.size() == text.size());
  REQUIRE(std::memcmp(rec.data(), text.data(), text.size()) == 0);
  REQUIRE(ingine::sha256_hex(ingine::sha256_bytes(rec.data(), rec.size())) == ch.orig_sha256);
}

void test_platonic_catalog_and_suggestions() {
  // 1. Default 24GB Ada catalog covers all 16 families, honest Belnap 00 until full factory packs verified.
  PlatonicSuggestionQuery q_ada;
  q_ada.vram_gb = 24.0;
  q_ada.sm_arch = 89;
  const nlohmann::json cat = ingine::wave37::emit_platonic_catalog_json(q_ada);
  REQUIRE(cat.at("schema_version") == "platonic_catalog/v1");
  REQUIRE(cat.at("certifies_zero_unknowns") == false);
  REQUIRE(cat.at("external_api_calls") == 0);
  REQUIRE(cat.at("zero_pickle") == true);
  REQUIRE(cat.at("families").size() == 16u);
  REQUIRE(cat.at("suggestions").size() == 16u);

  // 2. Gemma-4 sub-4b Weyl cliff guarded even on 6GB edge card -> never suggests weyl_a2_3bpw!
  PlatonicSuggestionQuery q_g4;
  q_g4.vram_gb = 6.0;
  q_g4.sm_arch = 86;
  q_g4.family_filter = "gemma4";
  const nlohmann::json cat_g4 = ingine::wave37::emit_platonic_catalog_json(q_g4);
  REQUIRE(cat_g4.at("suggestions").size() == 1u);
  REQUIRE(cat_g4.at("suggestions")[0].at("recommended_quant") == "balanced_awq_int4_g64");
  REQUIRE(cat_g4.at("suggestions")[0].at("belnap") == "00");

  // 3. Wave-4 v2 Hybrid GDN law: qwen3_5 on Ada/Blackwell routes default PTQ to fp8_e4m3;
  //    on pre-Ada sm_70 V100 avoids fp8_e4m3 -> bf16_mixed; multi-script selects platonic_multiscript_v2.
  PlatonicSuggestionQuery q_gdn_ada;
  q_gdn_ada.vram_gb = 24.0;
  q_gdn_ada.sm_arch = 89;
  q_gdn_ada.family_filter = "qwen3_5";
  const nlohmann::json cat_gdn_ada = ingine::wave37::emit_platonic_catalog_json(q_gdn_ada);
  REQUIRE(cat_gdn_ada.at("suggestions")[0].at("recommended_quant") == "fp8_e4m3");

  PlatonicSuggestionQuery q_ms;
  q_ms.vram_gb = 32.0;
  q_ms.sm_arch = 70;
  q_ms.family_filter = "qwen3_5";
  q_ms.prefer_multiscript = true;
  const nlohmann::json cat_ms = ingine::wave37::emit_platonic_catalog_json(q_ms);
  REQUIRE(cat_ms.at("suggestions")[0].at("recommended_tokenizer") == "platonic_multiscript_v2");
  REQUIRE(cat_ms.at("suggestions")[0].at("recommended_quant") != "fp8_e4m3");

  // Wave-4 v2 full-weight verified packs: vit_dinov3 base & atlas_ears small AWQ INT4 -> belnap="10"!
  PlatonicSuggestionQuery q_dino;
  q_dino.vram_gb = 24.0;
  q_dino.sm_arch = 89;
  q_dino.family_filter = "vit_dinov3";
  const nlohmann::json cat_dino = ingine::wave37::emit_platonic_catalog_json(q_dino);
  REQUIRE(cat_dino.at("suggestions")[0].at("pack_status") == "full_weight_verified");
  REQUIRE(cat_dino.at("suggestions")[0].at("belnap") == "10");

  // Wave-4 v2 + Wave-9 full-weight verified packs -> belnap="10"
  PlatonicSuggestionQuery q_ears_base;
  q_ears_base.vram_gb = 24.0;
  q_ears_base.sm_arch = 89;
  q_ears_base.family_filter = "atlas_ears";
  q_ears_base.require_full_weight_only = true;
  const nlohmann::json cat_ears = ingine::wave37::emit_platonic_catalog_json(q_ears_base);
  REQUIRE(cat_ears.at("suggestions")[0].at("recommended_size") == "base");
  REQUIRE(cat_ears.at("suggestions")[0].at("recommended_quant") == "balanced_awq_int4_g64");
  REQUIRE(cat_ears.at("suggestions")[0].at("pack_status") == "full_weight_verified");
  REQUIRE(cat_ears.at("suggestions")[0].at("belnap") == "10");

  PlatonicSuggestionQuery q_ears_small;
  q_ears_small.vram_gb = 8.0;
  q_ears_small.sm_arch = 89;
  q_ears_small.family_filter = "atlas_ears";
  q_ears_small.require_full_weight_only = true;
  const nlohmann::json cat_ears_small = ingine::wave37::emit_platonic_catalog_json(q_ears_small);
  REQUIRE(cat_ears_small.at("suggestions")[0].at("recommended_size") == "small");
  REQUIRE(cat_ears_small.at("suggestions")[0].at("recommended_quant") == "balanced_awq_int4_g64");
  REQUIRE(cat_ears_small.at("suggestions")[0].at("belnap") == "10");

  PlatonicSuggestionQuery q_dit;
  q_dit.vram_gb = 24.0;
  q_dit.sm_arch = 89;
  q_dit.family_filter = "dit_vae";
  q_dit.require_full_weight_only = true;
  const nlohmann::json cat_dit = ingine::wave37::emit_platonic_catalog_json(q_dit);
  REQUIRE(cat_dit.at("suggestions")[0].at("recommended_size") == "base");
  REQUIRE(cat_dit.at("suggestions")[0].at("recommended_quant") == "balanced_awq_int4_g64");
  REQUIRE(cat_dit.at("suggestions")[0].at("pack_status") == "full_weight_verified");
  REQUIRE(cat_dit.at("suggestions")[0].at("belnap") == "10");

  int verified_count = 0;
  bool found_ears_awq = false;
  bool found_whisper_awq = false;
  bool found_qwen_dit_awq = false;
  for (const auto& f : cat_dit.at("families")) {
    const std::string fam = f.at("family");
    for (const auto& v : f.at("variants")) {
      if (v.at("pack_status") == "full_weight_verified") {
        ++verified_count;
        REQUIRE(v.at("sha256_verified") == true);
      }
      if (fam == "atlas_ears" && v.at("size_tier") == "small" && v.at("quant_tier") == "balanced_awq_int4_g64") {
        REQUIRE(v.at("artifact_sha256") == "11745759d6d06b4cc1174577ff88c84d518195128527817d499f6fcf730ab35a");
        REQUIRE(v.at("pack_bytes") == 33308822);
        found_ears_awq = true;
      }
      if (fam == "atlas_ears" && v.at("size_tier") == "base" && v.at("quant_tier") == "balanced_awq_int4_g64") {
        REQUIRE(v.at("artifact_sha256") == "f313219ed0bc950c6676a550263c9436e908a6498e7a9a517025cd1167acfd75");
        REQUIRE(v.at("pack_bytes") == 105777648);
        found_whisper_awq = true;
      }
      if (fam == "dit_vae" && v.at("size_tier") == "base" && v.at("quant_tier") == "balanced_awq_int4_g64") {
        REQUIRE(v.at("artifact_sha256") == "bec8802adf293a837b64c0ac746b701346e4d28ae295c9752e55fcc5fd69137a");
        REQUIRE(v.at("pack_bytes") == 3773226560LL);
        found_qwen_dit_awq = true;
      }
    }
  }
  REQUIRE(verified_count == 16);
  REQUIRE(found_ears_awq && found_whisper_awq && found_qwen_dit_awq);

  PlatonicSuggestionQuery q_lt25;
  q_lt25.vram_gb = 8.0;
  q_lt25.sm_arch = 89;
  q_lt25.family_filter = "qwen3_5";
  q_lt25.static_model_params_m = 20.5;
  const nlohmann::json cat_lt25 = ingine::wave37::emit_platonic_catalog_json(q_lt25);
  REQUIRE(cat_lt25.at("suggestions")[0].at("recommended_tokenizer") == "quotient_v3_static_lt25m");

  // 4. Model card capability summary works on ingine family aliases.
  const nlohmann::json mc = ingine::wave37::platonic_model_card_support_json("qwen3_5_text");
  REQUIRE(mc.at("family") == "qwen3_5");
  REQUIRE(mc.at("catalog_endpoint") == "/v1/platonic/catalog");
  REQUIRE(mc.at("controls_endpoint") == "/v1/platonic/controls");
}

void test_platonic_controls_and_sidecar_inspectors() {
  // 1. Live presets across all 4 FM stations & Monkey-Ball modes pass fail-closed emitter
  const auto p_lock = ingine::wave37::build_platonic_controls_preset(
      101.7, "11_both_ratchet", "small", "balanced_awq_int4_g64", "platonic_multiscript_v2", 8, 4);
  const nlohmann::json j_lock = ingine::wave37::emit_platonic_controls_json(p_lock);
  REQUIRE(j_lock.at("schema_version") == "platonic_controls/v1");
  REQUIRE(j_lock.at("radio_tuner").at("station") == "10_fm101_surgical_lock");
  REQUIRE(j_lock.at("monkey_ball_ratchet").at("belnap_bits") == "11");
  REQUIRE(j_lock.at("broadcast_delay_buffer").at("ddb_revisit_violations") == 0);
  REQUIRE(j_lock.at("broadcast_delay_buffer").at("badge_state") == "POP_REPAIRED_IN_BUFFER");
  REQUIRE(j_lock.at("broadcast_delay_buffer").at("vl_lzp_bit_exact") == true);

  const auto p_clean = ingine::wave37::build_platonic_controls_preset(
      88.1, "00_neither", "nano", "weyl_a2_3bpw", "quotient_v3_static_lt25m", 4, 2);
  const nlohmann::json j_clean = ingine::wave37::emit_platonic_controls_json(p_clean);
  REQUIRE(j_clean.at("radio_tuner").at("station") == "00_fm88_gentle");
  REQUIRE(j_clean.at("monkey_ball_ratchet").at("belnap_bits") == "00");
  REQUIRE(j_clean.at("monkey_ball_ratchet").at("schmitt").at("flips_count") == 0);
  REQUIRE(j_clean.at("monkey_ball_ratchet").at("schmitt").at("last_flip_reason").is_null());
  REQUIRE(j_clean.at("broadcast_delay_buffer").at("badge_state") == "CLEAN_NO_POP");

  // 2. Hostile negative fail-closed controls guards
  PlatonicControlsPayload bad_belnap = p_lock;
  bad_belnap.monkey_ball_ratchet.belnap_bits = "00";
  require_throws([&]() { (void)ingine::wave37::emit_platonic_controls_json(bad_belnap); }, "belnap_mismatch");

  PlatonicControlsPayload bad_badge = p_lock;
  bad_badge.broadcast_delay_buffer.ddb_revisit_violations = 1;
  bad_badge.broadcast_delay_buffer.badge_state = "CLEAN_NO_POP";
  require_throws([&]() { (void)ingine::wave37::emit_platonic_controls_json(bad_badge); }, "revisit_wall_bypass");

  PlatonicControlsPayload bad_nan = p_lock;
  bad_nan.radio_tuner.frequency_mhz = std::numeric_limits<double>::quiet_NaN();
  require_throws([&]() { (void)ingine::wave37::emit_platonic_controls_json(bad_nan); }, "nan_freq");

  // 3. Synthetic .bullion (valid + tampered SHA) & .ngflea offline inspectors
  const auto tmp_dir = std::filesystem::temp_directory_path();
  const auto bul_ok = tmp_dir / "core_platonic_test_ok.bullion";
  const auto bul_bad = tmp_dir / "core_platonic_test_bad.bullion";
  const auto ng_path = tmp_dir / "core_platonic_test.ngflea";

  nlohmann::json card = {
      {"ambient_dim", 32},
      {"basis_vt", nlohmann::json::array({nlohmann::json::array({1.0, 0.0})})},
      {"coords", nlohmann::json::array({nlohmann::json::array({0.5})})},
      {"labels", nlohmann::json::array({"a"})},
      {"mean", nlohmann::json::array({0.0, 0.0})},
      {"rank", 1},
      {"rel_l2", 0.02},
      {"schema", "platonic.bullion.card/v1"},
      {"source", "unit_test"},
      {"var_explained_pct", 98.5},
  };
  const std::string canon = card.dump(2) + "\n";
  const std::string sha = ingine::sha256_hex(ingine::sha256_bytes(canon.data(), canon.size()));
  card["payload_sha256"] = sha;
  {
    std::ofstream ofs(bul_ok, std::ios::binary | std::ios::trunc);
    ofs << card.dump(2) << '\n';
  }
  const nlohmann::json b_ok = ingine::wave37::inspect_bullion_file(bul_ok);
  REQUIRE(b_ok.at("payload_sha256_verified") == true);
  REQUIRE(b_ok.at("tier_honesty_badge") == "TIER_1_LOSSY_MEASURED");

  card["rel_l2"] = 0.99;  // tamper without updating payload_sha256
  {
    std::ofstream ofs(bul_bad, std::ios::binary | std::ios::trunc);
    ofs << card.dump(2) << '\n';
  }
  const nlohmann::json b_bad = ingine::wave37::inspect_bullion_file(bul_bad);
  REQUIRE(b_bad.at("payload_sha256_verified") == false);
  REQUIRE(b_bad.at("tier_honesty_badge") == "TIER_3_WALL_TOUCH");

  nlohmann::json ng = {
      {"schema", "platonic.nogood_flea/v1"},
      {"name", "test_r4_int4"},
      {"rank", 4},
      {"ambient_dim", 384},
      {"packed_int4_bytes", 840},
      {"monkey_ball_modes", {"00_neither", "10_greedy_flea", "01_nogood_flea", "11_both_ratchet"}},
  };
  {
    std::ofstream ofs(ng_path, std::ios::binary | std::ios::trunc);
    ofs << ng.dump(2) << '\n';
  }
  const nlohmann::json n_ok = ingine::wave37::inspect_ngflea_file(ng_path);
  REQUIRE(n_ok.at("packed_int4_bytes") == 840);
  REQUIRE(n_ok.at("zero_pickle") == true);

  std::filesystem::remove(bul_ok);
  std::filesystem::remove(bul_bad);
  std::filesystem::remove(ng_path);
}

}  // namespace

int main() {
  test_ddb_opcode_pop_and_broadcast_buffer();
  test_platonic_catalog_and_suggestions();
  test_platonic_controls_and_sidecar_inspectors();
  std::printf("core_platonic_catalog_and_ddb: ALL PASS\n");
  return 0;
}
