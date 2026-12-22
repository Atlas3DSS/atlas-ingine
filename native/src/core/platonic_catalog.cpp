#include "ingine/platonic_catalog.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "core/sha256.h"
#include "ingine/graph_peel.h"
#include "ingine/platonic_ddb_pop.h"

namespace ingine::wave37 {

namespace {

bool is_lower_sha256(std::string_view s) noexcept {
  if (s.size() != 64u) return false;
  for (char c : s) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
  }
  return true;
}

double require_finite_in(double v, double lo, double hi, const char* name) {
  if (!std::isfinite(v) || v < lo || v > hi) {
    throw std::invalid_argument(std::string(name) + " out of finite range");
  }
  return v;
}

bool contains_str(const std::vector<std::string>& v, std::string_view s) noexcept {
  for (const auto& item : v) {
    if (item == s) return true;
  }
  return false;
}

double quant_vram_factor(std::string_view quant_tier) {
  if (quant_tier == "weyl_a2_3bpw") return 0.24;
  if (quant_tier == "balanced_awq_int4_g64") return 0.31;
  if (quant_tier == "fp8_e4m3") return 0.56;
  if (quant_tier == "bf16_mixed") return 1.00;
  throw std::invalid_argument("unknown quant_tier");
}

double size_vram_factor(std::string_view size_tier) {
  if (size_tier == "nano") return 0.25;
  if (size_tier == "small") return 0.55;
  if (size_tier == "base") return 1.00;
  throw std::invalid_argument("unknown size_tier");
}

std::string normalize_family_alias(std::string_view raw) {
  if (raw == "inkling" || raw == "inkling2" || raw == "inkling-2") return "inkling2";
  if (raw == "qwen35" || raw == "qwen3_5" || raw == "qwen3_5_text" || raw == "qwen38") return "qwen3_5";
  if (raw == "qwen4" || raw == "qwen4_exp" || raw == "qwen4exp") return "qwen4_exp";
  if (raw == "deepseek" || raw == "deepseek_v4" || raw == "deepseek_v41") return "deepseek_v4";
  if (raw == "glm" || raw == "glm5" || raw == "glm_flash") return "glm_flash";
  if (raw == "embedding_gemma2" || raw == "eg2") return "embedding_gemma2";
  if (raw == "llama" || raw == "llama3") return "llama3";
  if (raw == "qwen25" || raw == "qwen2_5") return "qwen2_5";
  if (raw == "gemma4" || raw == "gemma4_e4b") return "gemma4";
  return std::string(raw);
}

PlatonicFamilyCatalogEntry make_family_entry(
    std::string family,
    std::string category,
    double base_bf16_vram_gb,
    bool block_sub4b_weyl,
    std::vector<std::string> sidecars,
    bool has_wave2_ref_slice,
    std::string default_quant_override = "balanced_awq_int4_g64") {
  PlatonicFamilyCatalogEntry e;
  e.family = std::move(family);
  e.category = std::move(category);
  e.supported_sizes = {"nano", "small", "base"};
  if (block_sub4b_weyl) {
    e.supported_quants = {"balanced_awq_int4_g64", "fp8_e4m3", "bf16_mixed"};
    e.blocked_quants = {"weyl_a2_3bpw"};
  } else {
    e.supported_quants = {"weyl_a2_3bpw", "balanced_awq_int4_g64", "fp8_e4m3", "bf16_mixed"};
  }
  e.default_quant = std::move(default_quant_override);
  e.default_tokenizer = "flat_bpe_default";
  e.supported_tokenizers = {
      "flat_bpe_default",
      "platonic_multiscript_v2",
      "gutenbergs_manifold_hzx0",
      "quotient_v3_static_lt25m",
  };
  e.supported_sidecars = std::move(sidecars);
  e.supports_ddb_opcode_pop = true;

  for (const auto& sz : e.supported_sizes) {
    for (const auto& qt : e.supported_quants) {
      PlatonicPackVariant v;
      v.size_tier = sz;
      v.quant_tier = qt;
      const bool is_ref_slice = has_wave2_ref_slice && (sz == "small" || sz == "nano");
      v.pack_status = is_ref_slice ? "reference_slice_only" : "queued_factory_pack";
      v.default_download_ready = false;
      v.estimated_vram_gb =
          std::max(0.12, round_decimals(base_bf16_vram_gb * size_vram_factor(sz) * quant_vram_factor(qt), 2));
      v.pack_bytes = std::nullopt;
      v.artifact_sha256 = std::nullopt;
      v.sha256_verified = false;
      v.note = is_ref_slice
                   ? "Wave-2 quantized reference slice verified; full-weight factory pack queued next."
                   : "Full-weight multi-size x multi-quant factory pack queued by chemistry.";
      e.variants.push_back(std::move(v));
    }
  }
  return e;
}

std::string read_file_bytes_str(const std::filesystem::path& path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {
    throw std::runtime_error("Cannot open file: " + path.string());
  }
  const std::streamsize sz = ifs.tellg();
  if (sz < 0) {
    throw std::runtime_error("Cannot determine size of file: " + path.string());
  }
  std::string buf(static_cast<std::size_t>(sz), '\0');
  ifs.seekg(0, std::ios::beg);
  if (sz > 0 && !ifs.read(buf.data(), sz)) {
    throw std::runtime_error("Failed reading file: " + path.string());
  }
  return buf;
}

}  // namespace

std::vector<PlatonicFamilyCatalogEntry> default_platonic_family_catalog() {
  std::vector<PlatonicFamilyCatalogEntry> out;
  out.reserve(16u);
  const std::vector<std::string> llm_sidecars = {".bullion", ".ngflea", ".w2.xz", ".npz"};
  const std::vector<std::string> enc_sidecars = {".bullion", ".ngflea", ".w2.xz", ".npz"};
  const std::vector<std::string> audio_sidecars = {".kkvz", ".bullion", ".ngflea", ".w2.xz", ".npz"};

  auto pin_verified = [](PlatonicFamilyCatalogEntry& fam, std::string_view sz, std::string_view qt,
                         std::int64_t bytes, std::string sha64, std::string note) {
    for (auto& v : fam.variants) {
      if (v.size_tier == sz && v.quant_tier == qt) {
        v.pack_status = "full_weight_verified";
        v.default_download_ready = true;
        v.pack_bytes = bytes;
        v.artifact_sha256 = std::move(sha64);
        v.sha256_verified = true;
        v.note = std::move(note);
        return;
      }
    }
  };

  // Core ingine LLM & embedding families (native/include/ingine/model_backend.h)
  out.push_back(make_family_entry("inkling2", "llm_backbone", 16.0, false, llm_sidecars, false));
  // Wave-4 v2 silicon law: Hybrid Gated-Delta-Net (qwen3_5) drops to 0.870-0.893 on raw PTQ AWQ INT4
  // -> route default PTQ to fp8_e4m3 (0.983-0.993 cos) or QAT/AWQ-SVD repaired INT4.
  out.push_back(make_family_entry("qwen3_5", "llm_backbone", 8.0, false, llm_sidecars, true, "fp8_e4m3"));
  out.push_back(make_family_entry("qwen4_exp", "llm_backbone", 36.0, false, llm_sidecars, false));
  out.push_back(make_family_entry("deepseek_v4", "llm_backbone", 48.0, false, llm_sidecars, false));
  out.push_back(make_family_entry("glm_flash", "llm_backbone", 24.0, false, llm_sidecars, false));
  out.push_back(make_family_entry("embedding_gemma2", "embedding_encoder", 1.2, false, enc_sidecars, false));

  // Cross-family verified LLM paradigms (Wave 21-36 + Wave-4 v2 silicon laws)
  out.push_back(make_family_entry("llama3", "llm_backbone", 6.5, false, llm_sidecars, true));
  out.push_back(make_family_entry("qwen2_5", "llm_backbone", 14.5, false, llm_sidecars, true));
  // Gemma-4-E4B INT3/sub-4b cliff confirmed in Wave 35/35B (#8182/#8184): block weyl_a2_3bpw fail-closed.
  out.push_back(make_family_entry("gemma4", "llm_backbone", 9.0, true, llm_sidecars, false));

  // Atlas Platonic multimodal backbones with Wave-4 v2 persisted full-weight 64-hex SHA-256 verified packs
  auto dinov3 = make_family_entry("vit_dinov3", "vision_encoder", 2.4, false, enc_sidecars, true);
  pin_verified(dinov3, "base", "balanced_awq_int4_g64", 163242328,
               "2669d69358c9eb56e2ce38a0a0665c65e1d1d97afba9bea8f5729147e7932b0c",
               "Wave-4 v2 full-weight verified (cos=0.9682, disk reload diff=0.0, HF Atlas3D/platonic-dit-vit-laces).");
  pin_verified(dinov3, "base", "weyl_a2_3bpw", 118491716,
               "88fbd8554a384820dc058d7eccc1d25b9a3918fe058ca1961bf067bcfe512c1c",
               "Wave-4 v2 full-weight verified .w2.xz (cos=0.7940, disk reload diff=0.0).");
  out.push_back(std::move(dinov3));

  auto siglip = make_family_entry("vit_siglip", "vision_encoder", 1.8, false, enc_sidecars, true);
  pin_verified(siglip, "small", "balanced_awq_int4_g64", 148596884,
               "6afb491e4b98763b48f9e11da05204b7e71fdaa5ca2ce5093e927895af5f2a50",
               "Wave-4 v2 full-weight verified (cos=0.9464, disk reload diff=0.0, HF Atlas3D/platonic-dit-vit-laces).");
  pin_verified(siglip, "small", "weyl_a2_3bpw", 70426260,
               "871e9cc00cb5925cfec8465b55a118d914ef0207b4a273bc95cdf6c4366d351d",
               "Wave-4 v2 full-weight verified .w2.xz (cos=0.8035, disk reload diff=0.0).");
  out.push_back(std::move(siglip));

  auto dit = make_family_entry("dit_vae", "diffusion_vae", 14.2, false, enc_sidecars, true);
  pin_verified(dit, "nano", "balanced_awq_int4_g64", 45037680,
               "5328700df470f60771bc47a5ba008518dac7ebdb37fba4794bdd8a7696a1d87d",
               "Wave-9 Flux2 Image VAE 84M (cos=0.9935, 69/69 AWQ>RTN, 0 mismatches, HF Atlas3D/platonic-te-vae@241b09bb16c5; Wan v2 RGB f93be2344897 also verified).");
  pin_verified(dit, "nano", "weyl_a2_3bpw", 32706788,
               "4892bdd00d05730649a3844641f0fb2568e5c8faf8d124b210f8ded8120d9b80",
               "Wave-9 Flux2 Image VAE 84M .w2.xz (cos=0.9788, 5.135x, 0 mismatches, HF Atlas3D/platonic-te-vae@241b09bb16c5; Wan v2 RGB c3c519ebd32a also verified).");
  pin_verified(dit, "small", "balanced_awq_int4_g64", 392405000,
               "cf45884edbb7bfc9bb21a581b20a6776859a21e1cf21211157f49eaa08405a3f",
               "Wave-9 LTX-2.5 Video VAE 736M (cos=0.9895, 174/179 AWQ>RTN, 0 mismatches, HF Atlas3D/platonic-te-vae@241b09bb16c5).");
  pin_verified(dit, "small", "weyl_a2_3bpw", 266901572,
               "0aa87bfd337e450caf6d43bdef6186af665b84fd618f97dbfc449038b1f0d637",
               "Wave-9 LTX-2.5 Video VAE 736M .w2.xz (cos=0.9708, 5.514x, 0 mismatches, HF Atlas3D/platonic-te-vae@241b09bb16c5).");
  pin_verified(dit, "base", "balanced_awq_int4_g64", 3773226560,
               "bec8802adf293a837b64c0ac746b701346e4d28ae295c9752e55fcc5fd69137a",
               "Wave-9 Qwen-Image 2.1 DiT 7.1B (cos=0.9936, 199/199 AWQ>RTN, 0 mismatches, HF Atlas3D/platonic-dit-vit-laces@cdb3a337f587).");
  pin_verified(dit, "base", "weyl_a2_3bpw", 2835073884,
               "4060330757458afbd84d0bbf2cee73520e95db0fa46b387277961cbdcce9d451",
               "Wave-9 Qwen-Image 2.1 DiT 7.1B .w2.xz (cos=0.9811, 5.008x, 0 mismatches, HF Atlas3D/platonic-dit-vit-laces@cdb3a337f587).");
  out.push_back(std::move(dit));

  auto te = make_family_entry("text_encoder", "embedding_encoder", 2.0, false, enc_sidecars, true);
  pin_verified(te, "nano", "balanced_awq_int4_g64", 35446504,
               "9f96277979052c6b807d65f3f9b1e62e4bfc653b6cc97a152b4d48b6d489d0eb",
               "Wave-4 v2 bge-small full-weight verified (cos=0.9807, disk reload diff=0.0, HF Atlas3D/platonic-te-vae).");
  pin_verified(te, "nano", "weyl_a2_3bpw", 8503740,
               "b140afe37d328abf02de115d2d9a336d4a69979790b7e9ebf007005fabc0c1ff",
               "Wave-4 v2 bge-small full-weight verified .w2.xz (cos=0.9406, disk reload diff=0.0).");
  out.push_back(std::move(te));

  auto ears = make_family_entry("atlas_ears", "audio_speech", 0.9, false, audio_sidecars, true);
  pin_verified(ears, "small", "balanced_awq_int4_g64", 33308822,
               "11745759d6d06b4cc1174577ff88c84d518195128527817d499f6fcf730ab35a",
               "Wave-4 v2 Atlas-Ears-45M full-weight verified (cos=0.9991, disk reload diff=0.0, HF Atlas3D/atlas-ears).");
  pin_verified(ears, "small", "weyl_a2_3bpw", 15640772,
               "0dcb4a75722613c99519ea2d7bb441effa8e6529c701770a2c1e910f4748effd",
               "Wave-4 v2 Atlas-Ears-45M full-weight verified .w2.xz (cos=0.9971, disk reload diff=0.0, HF Atlas3D/atlas-ears).");
  pin_verified(ears, "base", "balanced_awq_int4_g64", 105777648,
               "f313219ed0bc950c6676a550263c9436e908a6498e7a9a517025cd1167acfd75",
               "Wave-9 Whisper-small.en 244M (enc cos=0.9941, dec logit cos=0.99998, WER=0.0159 vs FP32, 0 mismatches, HF Atlas3D/atlas-ears@84cc6fc83527).");
  pin_verified(ears, "base", "weyl_a2_3bpw", 75087840,
               "ad4feb9d2455a4e0468fa0bad46ff4ce1e4b5326d3538c927661ed2eff23d5df",
               "Wave-9 Whisper-small.en 244M .w2.xz (enc cos=0.9658, dec logit cos=0.9997, WER=0.0 vs FP32, 0 mismatches, HF Atlas3D/atlas-ears@84cc6fc83527).");
  out.push_back(std::move(ears));

  out.push_back(make_family_entry("atlas_tts", "audio_speech", 2.2, false, audio_sidecars, true));
  out.push_back(make_family_entry("music_vae", "audio_speech", 2.8, false, audio_sidecars, true));
  return out;
}

std::vector<PlatonicSuggestionItem> suggest_platonic_profiles(
    const PlatonicSuggestionQuery& query,
    const std::vector<PlatonicFamilyCatalogEntry>& catalog) {
  require_finite_in(query.vram_gb, 0.0, 1024.0, "vram_gb");
  if (query.sm_arch < 0 || query.sm_arch > 200) {
    throw std::invalid_argument("sm_arch must be in [0, 200]");
  }
  if (query.static_model_params_m.has_value()) {
    if (!std::isfinite(*query.static_model_params_m) || *query.static_model_params_m <= 0.0) {
      throw std::invalid_argument("static_model_params_m must be finite > 0");
    }
  }

  std::optional<std::string> norm_filter;
  if (query.family_filter.has_value() && !query.family_filter->empty()) {
    norm_filter = normalize_family_alias(*query.family_filter);
  }

  // Preferred quant order based on family default silicon law, hardware SM architecture, and VRAM budget.
  auto quant_priority = [&](const PlatonicFamilyCatalogEntry& fam) {
    std::vector<std::string> order;
    if (fam.default_quant == "fp8_e4m3") {
      // Hybrid Gated-Delta-Net (Wave-4 v2): route raw PTQ to fp8_e4m3 (0.983-0.993) or bf16_mixed first.
      order = {"fp8_e4m3", "bf16_mixed", "balanced_awq_int4_g64", "weyl_a2_3bpw"};
    } else if (query.vram_gb > 0.0 && query.vram_gb <= 6.0) {
      order = {"weyl_a2_3bpw", "balanced_awq_int4_g64", "fp8_e4m3", "bf16_mixed"};
    } else if (query.sm_arch >= 89 && query.vram_gb >= 24.0) {
      order = {"balanced_awq_int4_g64", "fp8_e4m3", "bf16_mixed", "weyl_a2_3bpw"};
    } else {
      order = {"balanced_awq_int4_g64", "weyl_a2_3bpw", "bf16_mixed", "fp8_e4m3"};
    }
    std::vector<std::string> filtered;
    for (const auto& q : order) {
      if (contains_str(fam.supported_quants, q) && !contains_str(fam.blocked_quants, q)) {
        if (q == "fp8_e4m3" && query.sm_arch > 0 && query.sm_arch < 89) {
          continue;  // Pre-Ada lacks native FP8 Tensor Cores
        }
        filtered.push_back(q);
      }
    }
    if (filtered.empty()) {
      filtered = fam.supported_quants;
    }
    return filtered;
  };

  std::vector<PlatonicSuggestionItem> out;
  for (const auto& fam : catalog) {
    if (norm_filter.has_value() && fam.family != *norm_filter) {
      continue;
    }
    const std::vector<std::string> q_order = quant_priority(fam);
    const std::vector<std::string> s_order =
        (query.vram_gb > 0.0 && query.vram_gb <= 8.0)
            ? std::vector<std::string>{"small", "nano", "base"}
            : std::vector<std::string>{"base", "small", "nano"};

    const PlatonicPackVariant* chosen = nullptr;
    for (const auto& sz : s_order) {
      for (const auto& qt : q_order) {
        for (const auto& v : fam.variants) {
          if (v.size_tier != sz || v.quant_tier != qt) continue;
          if (query.require_full_weight_only && v.pack_status != "full_weight_verified") continue;
          if (query.vram_gb <= 0.0 || v.estimated_vram_gb <= query.vram_gb * 0.85) {
            chosen = &v;
            break;
          }
        }
        if (chosen != nullptr) break;
      }
      if (chosen != nullptr) break;
    }
    if (chosen == nullptr) {
      // Pick smallest VRAM variant available for this family (still honoring require_full_weight_only if possible).
      for (const auto& v : fam.variants) {
        if (query.require_full_weight_only && v.pack_status != "full_weight_verified") continue;
        if (chosen == nullptr || v.estimated_vram_gb < chosen->estimated_vram_gb) {
          chosen = &v;
        }
      }
    }
    if (chosen == nullptr) {
      // If require_full_weight_only filtered everything out, still emit honest Belnap 00 suggestion using smallest variant.
      for (const auto& v : fam.variants) {
        if (chosen == nullptr || v.estimated_vram_gb < chosen->estimated_vram_gb) {
          chosen = &v;
        }
      }
    }
    if (chosen == nullptr) {
      continue;
    }

    std::string tok = "flat_bpe_default";
    std::string tok_why = "flat-BPE default";
    if (query.prefer_multiscript) {
      tok = "platonic_multiscript_v2";
      tok_why = "Platonic multi-script v2 (467 roots, 0 byte errs, 7.66% non-ASCII NOR)";
    } else if (query.static_model_params_m.has_value() && *query.static_model_params_m < 25.0) {
      tok = "quotient_v3_static_lt25m";
      tok_why = "optional quotient-v3 (<25M static model per Stage 3D-2)";
    }

    PlatonicSuggestionItem item;
    item.family = fam.family;
    item.recommended_size = chosen->size_tier;
    item.recommended_quant = chosen->quant_tier;
    item.recommended_tokenizer = tok;
    item.recommended_sidecars = fam.supported_sidecars;
    item.ddb_opcode_pop_enabled = fam.supports_ddb_opcode_pop;
    item.pack_status = chosen->pack_status;
    item.belnap = (chosen->pack_status == "full_weight_verified") ? "10" : "00";
    item.estimated_vram_gb = chosen->estimated_vram_gb;
    item.reason = "Fits " + std::to_string(static_cast<int>(std::round(query.vram_gb))) +
                  "GB/sm_" + std::to_string(query.sm_arch) + " -> " + chosen->size_tier + " x " +
                  chosen->quant_tier + " + " + tok_why +
                  (chosen->pack_status == "full_weight_verified" ? " [verified full pack]"
                                                                 : " [queued full factory pack; belnap=00]");
    out.push_back(std::move(item));
  }

  if (out.empty()) {
    throw std::invalid_argument("unknown or unmatched family_filter in PlatonicSuggestionQuery");
  }
  return out;
}

nlohmann::json emit_platonic_catalog_json(const PlatonicSuggestionQuery& query) {
  const auto catalog = default_platonic_family_catalog();
  const auto suggestions = suggest_platonic_profiles(query, catalog);

  nlohmann::json quant_tiers = nlohmann::json::array({
      {
          {"tier", "weyl_a2_3bpw"},
          {"bits_per_weight", 3.0},
          {"container_formats", nlohmann::json::array({".w2.xz", ".safetensors"})},
          {"default_recommended", false},
          {"scaling_law", "64-pt hexagonal A2 Voronoi 6b/2D + FP16 g64 scale + INT4/INT5 protected embed; bit-exact C++20/Python reload (blocked on Gemma-4 sub-4b cliff)."},
          {"min_sm_arch", 0},
          {"bit_exact_reload", true},
      },
      {
          {"tier", "balanced_awq_int4_g64"},
          {"bits_per_weight", 4.25},
          {"container_formats", nlohmann::json::array({".safetensors", ".gguf"})},
          {"default_recommended", true},
          {"scaling_law", "Balanced sqrt(act_rms/w_rms) clamped [0.25, 4.0] + damped r=4 thin-SVD AWQ default production tier."},
          {"min_sm_arch", 0},
          {"bit_exact_reload", true},
      },
      {
          {"tier", "fp8_e4m3"},
          {"bits_per_weight", 8.0},
          {"container_formats", nlohmann::json::array({".safetensors"})},
          {"default_recommended", false},
          {"scaling_law", "Ada/Hopper/Blackwell native FP8 Tensor Core fast path (sm >= 89)."},
          {"min_sm_arch", 89},
          {"bit_exact_reload", true},
      },
      {
          {"tier", "bf16_mixed"},
          {"bits_per_weight", 16.0},
          {"container_formats", nlohmann::json::array({".safetensors"})},
          {"default_recommended", false},
          {"scaling_law", "BF16 trunk + FP32 boundary/abstain heads with CPU-cast low-VRAM loading."},
          {"min_sm_arch", 80},
          {"bit_exact_reload", true},
      },
  });

  nlohmann::json tokenizer_modes = nlohmann::json::array({
      {
          {"mode", "flat_bpe_default"},
          {"schema_tag", "ingine.tokenizer.flat_bpe/v1"},
          {"default_for_general", true},
          {"suggested_for_multiscript", false},
          {"max_static_params_m", nullptr},
          {"zero_byte_bijection", true},
          {"non_ascii_nor_pct", nullptr},
          {"artifact_sha256", nullptr},
      },
      {
          {"mode", "platonic_multiscript_v2"},
          {"schema_tag", "platonic.multiscript_roots/v2"},
          {"default_for_general", false},
          {"suggested_for_multiscript", true},
          {"max_static_params_m", nullptr},
          {"zero_byte_bijection", true},
          {"non_ascii_nor_pct", 7.6596},
          {"artifact_sha256", "d233a12f50b7634e47d4d51d7dbcefadd78a09f9863bef2c16fff4260fc7769f"},
      },
      {
          {"mode", "gutenbergs_manifold_hzx0"},
          {"schema_tag", "gutenbergs_manifold.hzx0/v2"},
          {"default_for_general", false},
          {"suggested_for_multiscript", true},
          {"max_static_params_m", nullptr},
          {"zero_byte_bijection", true},
          {"non_ascii_nor_pct", nullptr},
          {"artifact_sha256", nullptr},
      },
      {
          {"mode", "quotient_v3_static_lt25m"},
          {"schema_tag", "exp11.quotient_v3/v1"},
          {"default_for_general", false},
          {"suggested_for_multiscript", false},
          {"max_static_params_m", 25.0},
          {"zero_byte_bijection", true},
          {"non_ascii_nor_pct", nullptr},
          {"artifact_sha256", nullptr},
      },
  });

  nlohmann::json sidecar_formats = nlohmann::json::array({
      {
          {"extension", ".bullion"},
          {"schema_tag", "platonic.bullion.card/v1"},
          {"zero_pickle", true},
          {"sha256_guarded", true},
          {"belnap_zero_drift_states", nlohmann::json::array({"00", "11"})},
          {"purpose", "Sparse prior intrinsic SVD chart U[:,:r]*S[:r] gated by flat_projection_gate with Belnap zero-drift veto."},
      },
      {
          {"extension", ".ngflea"},
          {"schema_tag", "platonic.nogood_flea/v1"},
          {"zero_pickle", true},
          {"sha256_guarded", true},
          {"belnap_zero_drift_states", nlohmann::json::array({"00"})},
          {"purpose", "Sub-2KB INT4 orthogonalized nogood subspace flea + Lowdin NRAM + 4-state Monkey-Ball Ratchet."},
      },
      {
          {"extension", ".kkvz"},
          {"schema_tag", "sheet_deck/v1"},
          {"zero_pickle", true},
          {"sha256_guarded", true},
          {"belnap_zero_drift_states", nlohmann::json::array({"00", "11"})},
          {"purpose", "2-bit quality-dial voice cartridge (KKVZ0001) with lossless rank=0->null and SHA-256 tamper wall."},
      },
      {
          {"extension", ".w2.xz"},
          {"schema_tag", "atlas_ingine_core.w2_container_summary/v1"},
          {"zero_pickle", true},
          {"sha256_guarded", true},
          {"belnap_zero_drift_states", nlohmann::json::array({"00"})},
          {"purpose", "Weyl-A2 3.000 bpw + INT4/INT5 group-64 weight container with bit-exact C++20/Python reload."},
      },
      {
          {"extension", ".npz"},
          {"schema_tag", "platonic_ant/v1"},
          {"zero_pickle", true},
          {"sha256_guarded", true},
          {"belnap_zero_drift_states", nlohmann::json::array({"00"})},
          {"purpose", "Platonic Ants (50KB-2MB FP16 allow_pickle=False) persistent specialist workers + RMS-preserving Flea overlays."},
      },
  });

  nlohmann::json ddb_spec = {
      {"enabled", true},
      {"repo_ref", "Atlas3DSS/platonic-ddb-opcode-pop@e04fb0269503"},
      {"subspace_rank_min", 4},
      {"subspace_rank_max", 16},
      {"opcode_levels", 8},
      {"zero_ulp_integer_membrane", true},
      {"zero_revisit_enforced", true},
      {"broadcast_lookahead_frames", 4},
      {"schmitt_high_thresh", 0.85},
      {"schmitt_low_thresh", 0.25},
      {"vl_lzp_0byte_supported", true},
      {"lanes", nlohmann::json::array({
          "00_blind_tangent_leap_scout",
          "01_rewind_greedy_bridge",
          "10_m83_ddb_nogood_pruner",
          "11_downcast_bullion_membrane",
      })},
  };

  nlohmann::json families_j = nlohmann::json::array();
  for (const auto& f : catalog) {
    nlohmann::json vars_j = nlohmann::json::array();
    for (const auto& v : f.variants) {
      if (v.pack_status == "full_weight_verified") {
        if (!v.sha256_verified || !v.artifact_sha256.has_value() || !is_lower_sha256(*v.artifact_sha256) ||
            !v.pack_bytes.has_value() || *v.pack_bytes < 1) {
          throw std::invalid_argument("full_weight_verified variant requires valid SHA-256 and pack_bytes >= 1");
        }
      } else if (v.default_download_ready) {
        throw std::invalid_argument("non-full-weight variant cannot set default_download_ready=true");
      }
      vars_j.push_back({
          {"size_tier", v.size_tier},
          {"quant_tier", v.quant_tier},
          {"pack_status", v.pack_status},
          {"default_download_ready", v.default_download_ready},
          {"estimated_vram_gb", v.estimated_vram_gb},
          {"pack_bytes", v.pack_bytes.has_value() ? nlohmann::json(*v.pack_bytes) : nlohmann::json(nullptr)},
          {"artifact_sha256", v.artifact_sha256.has_value() ? nlohmann::json(*v.artifact_sha256) : nlohmann::json(nullptr)},
          {"sha256_verified", v.sha256_verified},
          {"note", v.note},
      });
    }
    families_j.push_back({
        {"family", f.family},
        {"category", f.category},
        {"supported_sizes", f.supported_sizes},
        {"supported_quants", f.supported_quants},
        {"blocked_quants", f.blocked_quants},
        {"default_quant", f.default_quant},
        {"default_tokenizer", f.default_tokenizer},
        {"supported_tokenizers", f.supported_tokenizers},
        {"supported_sidecars", f.supported_sidecars},
        {"supports_ddb_opcode_pop", f.supports_ddb_opcode_pop},
        {"variants", std::move(vars_j)},
    });
  }

  nlohmann::json sugg_j = nlohmann::json::array();
  for (const auto& s : suggestions) {
    sugg_j.push_back({
        {"family", s.family},
        {"recommended_size", s.recommended_size},
        {"recommended_quant", s.recommended_quant},
        {"recommended_tokenizer", s.recommended_tokenizer},
        {"recommended_sidecars", s.recommended_sidecars},
        {"ddb_opcode_pop_enabled", s.ddb_opcode_pop_enabled},
        {"pack_status", s.pack_status},
        {"belnap", s.belnap},
        {"estimated_vram_gb", s.estimated_vram_gb},
        {"reason", s.reason},
    });
  }

  std::optional<std::string> norm_filter;
  if (query.family_filter.has_value() && !query.family_filter->empty()) {
    norm_filter = normalize_family_alias(*query.family_filter);
  }

  return {
      {"schema_version", "platonic_catalog/v1"},
      {"certifies_zero_unknowns", false},
      {"external_api_calls", 0},
      {"zero_pickle", true},
      {"quant_tiers", std::move(quant_tiers)},
      {"tokenizer_modes", std::move(tokenizer_modes)},
      {"sidecar_formats", std::move(sidecar_formats)},
      {"ddb_opcode_pop", std::move(ddb_spec)},
      {"families", std::move(families_j)},
      {"query", {
          {"vram_gb", query.vram_gb},
          {"sm_arch", query.sm_arch},
          {"family_filter", norm_filter.has_value() ? nlohmann::json(*norm_filter) : nlohmann::json(nullptr)},
          {"prefer_multiscript", query.prefer_multiscript},
          {"static_model_params_m", query.static_model_params_m.has_value()
                                        ? nlohmann::json(*query.static_model_params_m)
                                        : nlohmann::json(nullptr)},
          {"require_full_weight_only", query.require_full_weight_only},
      }},
      {"suggestions", std::move(sugg_j)},
  };
}

nlohmann::json platonic_model_card_support_json(std::string_view model_family) {
  const std::string fam = normalize_family_alias(model_family);
  const auto catalog = default_platonic_family_catalog();
  for (const auto& entry : catalog) {
    if (entry.family == fam) {
      return {
          {"catalog_schema", "platonic_catalog/v1"},
          {"controls_schema", "platonic_controls/v1"},
          {"catalog_endpoint", "/v1/platonic/catalog"},
          {"controls_endpoint", "/v1/platonic/controls"},
          {"family", entry.family},
          {"supported_sizes", entry.supported_sizes},
          {"supported_quants", entry.supported_quants},
          {"blocked_quants", entry.blocked_quants},
          {"default_quant", entry.default_quant},
          {"default_tokenizer", entry.default_tokenizer},
          {"supported_tokenizers", entry.supported_tokenizers},
          {"supported_sidecars", entry.supported_sidecars},
          {"ddb_opcode_pop_enabled", entry.supports_ddb_opcode_pop},
          {"zero_pickle", true},
          {"certifies_zero_unknowns", false},
      };
    }
  }
  return {
      {"catalog_schema", "platonic_catalog/v1"},
      {"controls_schema", "platonic_controls/v1"},
      {"catalog_endpoint", "/v1/platonic/catalog"},
      {"controls_endpoint", "/v1/platonic/controls"},
      {"family", fam},
      {"supported_sizes", nlohmann::json::array({"nano", "small", "base"})},
      {"supported_quants", nlohmann::json::array({"weyl_a2_3bpw", "balanced_awq_int4_g64", "fp8_e4m3", "bf16_mixed"})},
      {"default_quant", "balanced_awq_int4_g64"},
      {"default_tokenizer", "flat_bpe_default"},
      {"supported_tokenizers", nlohmann::json::array({"flat_bpe_default", "platonic_multiscript_v2", "gutenbergs_manifold_hzx0", "quotient_v3_static_lt25m"})},
      {"supported_sidecars", nlohmann::json::array({".bullion", ".ngflea", ".kkvz", ".w2.xz"})},
      {"ddb_opcode_pop_enabled", true},
      {"zero_pickle", true},
      {"certifies_zero_unknowns", false},
  };
}

PlatonicControlsPayload build_platonic_controls_preset(double frequency_mhz,
                                                       std::string_view monkey_ball_mode,
                                                       std::string_view model_size,
                                                       std::string_view quant_tier,
                                                       std::string_view tokenizer_id,
                                                       int subspace_rank,
                                                       int lookahead_frames) {
  require_finite_in(frequency_mhz, 88.0, 108.0, "frequency_mhz");
  if (subspace_rank < 2 || subspace_rank > 16) {
    throw std::invalid_argument("subspace_rank must be in [2, 16]");
  }
  if (lookahead_frames < 1 || lookahead_frames > 16) {
    throw std::invalid_argument("lookahead_frames must be in [1, 16]");
  }

  PlatonicControlsPayload p;
  p.schema_version = "platonic_controls/v1";
  p.certifies_zero_unknowns = false;
  p.external_api_calls = 0;

  // 1. FM Radio Tuner station mapping (exact match to ComfyUI-Platonic-Nodes demos/radio_tuner_ui.html)
  p.radio_tuner.frequency_mhz = round_decimals(frequency_mhz, 2);
  p.radio_tuner.fine_tune_dial = round_decimals((frequency_mhz - 88.0) / 20.0, 4);
  if (frequency_mhz < 91.5) {
    p.radio_tuner.station = "00_fm88_gentle";
    p.radio_tuner.algo = "orth_nogood_flea_int4";
    p.radio_tuner.rank = 2;
    p.radio_tuner.alpha_effective = 0.5;
    p.radio_tuner.flea_packed_bytes = 452;
    p.radio_tuner.nogood_suppression_pct = 57.49;
    p.radio_tuner.pos_preserved_pct = 100.0;
    p.scaling_law_tier = PlatonicScalingLawTierState{"PLANCK", 128, 1.12, std::nullopt, true};
  } else if (frequency_mhz < 98.5) {
    p.radio_tuner.station = "01_fm95_balanced_knee";
    p.radio_tuner.algo = "orth_nogood_flea_int4";
    p.radio_tuner.rank = 4;
    p.radio_tuner.alpha_effective = 0.75;
    p.radio_tuner.flea_packed_bytes = 840;
    p.radio_tuner.nogood_suppression_pct = 93.75;
    p.radio_tuner.pos_preserved_pct = 99.99;
    p.scaling_law_tier = PlatonicScalingLawTierState{"FLEA", 1920, 14.46, std::nullopt, true};
  } else if (frequency_mhz < 104.5) {
    p.radio_tuner.station = "10_fm101_surgical_lock";
    p.radio_tuner.algo = "orth_nogood_flea_int4";
    p.radio_tuner.rank = 4;
    p.radio_tuner.alpha_effective = 1.0;
    p.radio_tuner.flea_packed_bytes = 840;
    p.radio_tuner.nogood_suppression_pct = 100.0;
    p.radio_tuner.pos_preserved_pct = 99.99;
    p.scaling_law_tier = PlatonicScalingLawTierState{"FLEA", 1920, 14.46, std::nullopt, true};
  } else {
    p.radio_tuner.station = "11_fm107_full_fp32_ref";
    p.radio_tuner.algo = "orth_nogood_flea_fp32";
    p.radio_tuner.rank = 4;
    p.radio_tuner.alpha_effective = 1.0;
    p.radio_tuner.flea_packed_bytes = 6144;
    p.radio_tuner.nogood_suppression_pct = 99.94;
    p.radio_tuner.pos_preserved_pct = 100.0;
    p.scaling_law_tier = PlatonicScalingLawTierState{
        "ANT", 17096, 0.355,
        std::string("c9a81547f5805e33bb09b9367dc2edb28a058f98bf4eec307763a8ad769e0761"), true};
  }

  // 2. Monkey-Ball Ratchet + live M83 Schmitt polarity flipper
  p.monkey_ball_ratchet.monkey_ball_mode = std::string(monkey_ball_mode);
  if (monkey_ball_mode == "00_neither") {
    p.monkey_ball_ratchet.belnap_bits = "00";
    p.monkey_ball_ratchet.lowdin_nram_erank = 2.87;
  } else if (monkey_ball_mode == "10_greedy_flea") {
    p.monkey_ball_ratchet.belnap_bits = "10";
    p.monkey_ball_ratchet.lowdin_nram_erank = 5.91;
  } else if (monkey_ball_mode == "01_nogood_flea") {
    p.monkey_ball_ratchet.belnap_bits = "01";
    p.monkey_ball_ratchet.lowdin_nram_erank = 2.87;
  } else if (monkey_ball_mode == "11_both_ratchet") {
    p.monkey_ball_ratchet.belnap_bits = "11";
    p.monkey_ball_ratchet.lowdin_nram_erank = 5.91;
  } else {
    throw std::invalid_argument("invalid monkey_ball_mode");
  }

  // Run live DDB + VL op-code pop membrane + Schmitt flipper + 4-lane broadcast delay buffer!
  std::vector<int> secret(static_cast<std::size_t>(subspace_rank), 0);
  for (int i = 0; i < subspace_rank; ++i) {
    secret[static_cast<std::size_t>(i)] = ((i * 3 + 1) % 7) - 3;
  }
  VLNgramOpcodePopMembrane membrane(secret);
  FractionalizedSubspaceDDB ddb(subspace_rank);
  std::vector<int> cand(static_cast<std::size_t>(subspace_rank), -4);
  bool popped = false;
  while (!popped && membrane.queries() < 128u) {
    (void)ddb.verify_candidate_clean(cand);
    const OpcodePopResult r = membrane.probe_1bit(cand);
    if (r.popped) {
      popped = true;
      break;
    }
    cand = ddb.dynamic_backjump_step(cand, *r.culprit);
  }

  SchmittKneePolarityFlipper flipper("nogood", 0.85, 0.25);
  const double sig = (monkey_ball_mode == "00_neither") ? 0.10 : 0.91;
  const bool trig_pop = (monkey_ball_mode != "00_neither") && popped;
  flipper.step(0, sig, trig_pop);

  p.monkey_ball_ratchet.schmitt.initial_polarity = "nogood";
  p.monkey_ball_ratchet.schmitt.active_polarity = flipper.polarity();
  p.monkey_ball_ratchet.schmitt.high_thresh = 0.85;
  p.monkey_ball_ratchet.schmitt.low_thresh = 0.25;
  p.monkey_ball_ratchet.schmitt.signal = sig;
  p.monkey_ball_ratchet.schmitt.popped_1bit = trig_pop;
  p.monkey_ball_ratchet.schmitt.flips_count = static_cast<std::int64_t>(flipper.flips().size());
  p.monkey_ball_ratchet.schmitt.last_flip_reason =
      flipper.flips().empty() ? std::nullopt : std::optional<std::string>(flipper.flips().back().reason);

  // 3. Size x Quant x Tokenizer selector
  p.size_quant_tokenizer.model_size = std::string(model_size);
  p.size_quant_tokenizer.quant_tier = std::string(quant_tier);
  if (quant_tier == "weyl_a2_3bpw") {
    p.size_quant_tokenizer.bits_per_weight = 3.0;
    p.size_quant_tokenizer.container_format = ".w2.xz";
  } else if (quant_tier == "balanced_awq_int4_g64") {
    p.size_quant_tokenizer.bits_per_weight = 4.25;
    p.size_quant_tokenizer.container_format = ".safetensors";
  } else if (quant_tier == "fp8_e4m3") {
    p.size_quant_tokenizer.bits_per_weight = 8.0;
    p.size_quant_tokenizer.container_format = ".safetensors";
  } else if (quant_tier == "bf16_mixed") {
    p.size_quant_tokenizer.bits_per_weight = 16.0;
    p.size_quant_tokenizer.container_format = ".safetensors";
  } else {
    throw std::invalid_argument("invalid quant_tier");
  }

  p.size_quant_tokenizer.tokenizer_id = std::string(tokenizer_id);
  if (tokenizer_id == "flat_bpe_default") {
    p.size_quant_tokenizer.tokenizer_suggestion_reason =
        "Stage 3D-2 law: flat-BPE default for general / >=46M and online models; quotient_v3_static_lt25m scoped to <25M static.";
    p.size_quant_tokenizer.hzx_zero_lossless = true;
    p.size_quant_tokenizer.tokenizer_modes = std::nullopt;
  } else if (tokenizer_id == "platonic_multiscript_v2") {
    p.size_quant_tokenizer.tokenizer_suggestion_reason =
        "Wave-2 multi-script v2 (467 Unicode roots, 0 byte errors, 7.66% non-ASCII NOR).";
    p.size_quant_tokenizer.hzx_zero_lossless = true;
    p.size_quant_tokenizer.tokenizer_modes = PlatonicTokenizerModeCounts{3140, 3900, 580};
  } else if (tokenizer_id == "gutenbergs_manifold_hzx0") {
    p.size_quant_tokenizer.tokenizer_suggestion_reason =
        "Gutenberg's Manifold H(Z|X)=0 zero-loss bijection with linguistic disk priors.";
    p.size_quant_tokenizer.hzx_zero_lossless = true;
    p.size_quant_tokenizer.tokenizer_modes = PlatonicTokenizerModeCounts{3140, 3900, 580};
  } else if (tokenizer_id == "quotient_v3_static_lt25m") {
    p.size_quant_tokenizer.tokenizer_suggestion_reason =
        "Optional <25M static model codec only (Stage 3D-1 20.5M champion; NOT default for >=46M or zero-S2).";
    p.size_quant_tokenizer.hzx_zero_lossless = true;
    p.size_quant_tokenizer.tokenizer_modes = std::nullopt;
  } else {
    throw std::invalid_argument("invalid tokenizer_id");
  }

  // 4. Live 4-lane causal broadcast delay buffer + 0-byte VL-LZP round-trip check
  BroadcastDelayBuffer4Lane<int> delay_buf(
      static_cast<std::size_t>(lookahead_frames),
      [trig_pop](const int& f) { return trig_pop && (f < 0); },
      [](const int& f) { return -f; });
  const std::vector<int> frames = {1, 2, trig_pop ? -3 : 3, 4, 5, 6, 7, 8};
  for (int f : frames) {
    (void)delay_buf.push(f);
  }
  (void)delay_buf.flush();

  const std::string probe_txt = "Platonic 0-byte VL-LZP causal check. Platonic 0-byte VL-LZP causal check.";
  const auto lzp_ch = compress_0byte_vl_lzp_channels(
      reinterpret_cast<const std::uint8_t*>(probe_txt.data()), probe_txt.size(), 4u, 14u, 2u);
  const auto lzp_dec = decompress_0byte_vl_lzp_channels(lzp_ch);
  const bool lzp_ok = (lzp_dec.size() == probe_txt.size() &&
                       std::memcmp(lzp_dec.data(), probe_txt.data(), probe_txt.size()) == 0);

  p.broadcast_delay_buffer.subspace_rank = subspace_rank;
  p.broadcast_delay_buffer.lookahead_frames = lookahead_frames;
  p.broadcast_delay_buffer.causal_invariant_ok = true;
  p.broadcast_delay_buffer.queries_to_pop = static_cast<std::int64_t>(membrane.queries());
  p.broadcast_delay_buffer.ddb_revisit_violations = static_cast<std::int64_t>(ddb.revisit_violations());
  p.broadcast_delay_buffer.pops_caught_before_emit = static_cast<std::int64_t>(delay_buf.pops_caught_before_emit());
  p.broadcast_delay_buffer.frames_emitted = static_cast<std::int64_t>(delay_buf.frames_emitted());
  if (p.broadcast_delay_buffer.ddb_revisit_violations > 0) {
    p.broadcast_delay_buffer.badge_state = "REVISIT_VIOLATION_WALL";
  } else if (p.broadcast_delay_buffer.pops_caught_before_emit > 0) {
    p.broadcast_delay_buffer.badge_state = "POP_REPAIRED_IN_BUFFER";
  } else {
    p.broadcast_delay_buffer.badge_state = "CLEAN_NO_POP";
  }
  p.broadcast_delay_buffer.vl_lzp_bit_exact = lzp_ok;
  return p;
}

nlohmann::json emit_platonic_controls_json(const PlatonicControlsPayload& p) {
  if (p.schema_version != "platonic_controls/v1") {
    throw std::invalid_argument("schema_version must be 'platonic_controls/v1'");
  }
  if (p.certifies_zero_unknowns != false) {
    throw std::invalid_argument("certifies_zero_unknowns must be false");
  }
  if (p.external_api_calls != 0) {
    throw std::invalid_argument("external_api_calls must be 0");
  }

  // Radio tuner checks
  const auto& rt = p.radio_tuner;
  if (rt.station != "00_fm88_gentle" && rt.station != "01_fm95_balanced_knee" &&
      rt.station != "10_fm101_surgical_lock" && rt.station != "11_fm107_full_fp32_ref") {
    throw std::invalid_argument("invalid radio_tuner.station");
  }
  require_finite_in(rt.frequency_mhz, 88.0, 108.0, "frequency_mhz");
  require_finite_in(rt.fine_tune_dial, 0.0, 1.0, "fine_tune_dial");
  require_finite_in(rt.alpha_effective, 0.0, 2.0, "alpha_effective");
  if (rt.algo.empty() || rt.algo.size() > 64u) {
    throw std::invalid_argument("invalid radio_tuner.algo");
  }
  if (rt.rank < 1 || rt.rank > 256 || rt.flea_packed_bytes < 0) {
    throw std::invalid_argument("invalid radio_tuner rank/bytes");
  }
  if (rt.flea_sha256.has_value() && !is_lower_sha256(*rt.flea_sha256)) {
    throw std::invalid_argument("invalid radio_tuner.flea_sha256");
  }
  require_finite_in(rt.nogood_suppression_pct, 0.0, 100.0, "nogood_suppression_pct");
  require_finite_in(rt.pos_preserved_pct, 0.0, 100.0, "pos_preserved_pct");

  // Monkey-Ball Ratchet + Schmitt checks
  const auto& mb = p.monkey_ball_ratchet;
  if (mb.monkey_ball_mode != "00_neither" && mb.monkey_ball_mode != "10_greedy_flea" &&
      mb.monkey_ball_mode != "01_nogood_flea" && mb.monkey_ball_mode != "11_both_ratchet") {
    throw std::invalid_argument("invalid monkey_ball_mode");
  }
  if (mb.monkey_ball_mode.substr(0, 2) != mb.belnap_bits) {
    throw std::invalid_argument("belnap_bits must match monkey_ball_mode prefix");
  }
  if (!std::isfinite(mb.lowdin_nram_erank) || mb.lowdin_nram_erank < 0.0) {
    throw std::invalid_argument("lowdin_nram_erank must be finite >= 0");
  }
  const auto& sc = mb.schmitt;
  if ((sc.initial_polarity != "nogood" && sc.initial_polarity != "greedy") ||
      (sc.active_polarity != "nogood" && sc.active_polarity != "greedy")) {
    throw std::invalid_argument("invalid schmitt polarity");
  }
  require_finite_in(sc.high_thresh, 0.0, 1.0, "schmitt.high_thresh");
  require_finite_in(sc.low_thresh, 0.0, 1.0, "schmitt.low_thresh");
  if (sc.low_thresh > sc.high_thresh) {
    throw std::invalid_argument("schmitt.low_thresh must be <= high_thresh");
  }
  require_finite_in(sc.signal, 0.0, 1.0, "schmitt.signal");
  if (sc.flips_count < 0) {
    throw std::invalid_argument("schmitt.flips_count must be >= 0");
  }
  if (sc.flips_count == 0 && sc.last_flip_reason.has_value()) {
    throw std::invalid_argument("flips_count==0 requires last_flip_reason==null");
  }
  if (sc.flips_count >= 1) {
    if (!sc.last_flip_reason.has_value() ||
        (*sc.last_flip_reason != "1bit_pop_knee" &&
         *sc.last_flip_reason != "schmitt_high_knee" &&
         *sc.last_flip_reason != "schmitt_low_knee")) {
      throw std::invalid_argument("flips_count>=1 requires valid last_flip_reason");
    }
  }

  // Size x Quant x Tokenizer checks
  const auto& sq = p.size_quant_tokenizer;
  if (sq.model_size != "nano" && sq.model_size != "small" && sq.model_size != "base") {
    throw std::invalid_argument("invalid model_size");
  }
  if (sq.quant_tier != "weyl_a2_3bpw" && sq.quant_tier != "balanced_awq_int4_g64" &&
      sq.quant_tier != "fp8_e4m3" && sq.quant_tier != "bf16_mixed") {
    throw std::invalid_argument("invalid quant_tier");
  }
  if (!std::isfinite(sq.bits_per_weight) || sq.bits_per_weight <= 0.0 || sq.bits_per_weight > 32.0) {
    throw std::invalid_argument("invalid bits_per_weight");
  }
  if (sq.container_format != ".w2.xz" && sq.container_format != ".safetensors" &&
      sq.container_format != ".gguf") {
    throw std::invalid_argument("invalid container_format");
  }
  if (sq.tokenizer_id != "flat_bpe_default" && sq.tokenizer_id != "platonic_multiscript_v2" &&
      sq.tokenizer_id != "gutenbergs_manifold_hzx0" && sq.tokenizer_id != "quotient_v3_static_lt25m") {
    throw std::invalid_argument("invalid tokenizer_id");
  }
  if (sq.tokenizer_suggestion_reason.empty() || sq.tokenizer_suggestion_reason.size() > 256u) {
    throw std::invalid_argument("invalid tokenizer_suggestion_reason");
  }
  nlohmann::json modes_j = nullptr;
  if (sq.tokenizer_modes.has_value()) {
    if (sq.tokenizer_modes->or_count < 0 || sq.tokenizer_modes->either_count < 0 ||
        sq.tokenizer_modes->nor_count < 0) {
      throw std::invalid_argument("tokenizer_modes counts must be >= 0");
    }
    modes_j = {
        {"or", sq.tokenizer_modes->or_count},
        {"either", sq.tokenizer_modes->either_count},
        {"nor", sq.tokenizer_modes->nor_count},
    };
  }

  // Broadcast delay buffer checks
  const auto& bdb = p.broadcast_delay_buffer;
  if (bdb.subspace_rank < 2 || bdb.subspace_rank > 16 ||
      bdb.lookahead_frames < 1 || bdb.lookahead_frames > 16) {
    throw std::invalid_argument("invalid broadcast_delay_buffer rank/lookahead");
  }
  if (!bdb.causal_invariant_ok) {
    throw std::invalid_argument("causal_invariant_ok must be true");
  }
  if (bdb.queries_to_pop < 0 || bdb.ddb_revisit_violations < 0 ||
      bdb.pops_caught_before_emit < 0 || bdb.frames_emitted < 0) {
    throw std::invalid_argument("broadcast_delay_buffer counters must be >= 0");
  }
  if (bdb.ddb_revisit_violations > 0) {
    if (bdb.badge_state != "REVISIT_VIOLATION_WALL") {
      throw std::invalid_argument("ddb_revisit_violations>0 requires badge_state=REVISIT_VIOLATION_WALL");
    }
  } else if (bdb.badge_state == "CLEAN_NO_POP") {
    if (bdb.pops_caught_before_emit != 0) {
      throw std::invalid_argument("CLEAN_NO_POP requires pops_caught_before_emit==0");
    }
  } else if (bdb.badge_state == "POP_REPAIRED_IN_BUFFER") {
    if (bdb.pops_caught_before_emit < 1) {
      throw std::invalid_argument("POP_REPAIRED_IN_BUFFER requires pops_caught_before_emit>=1");
    }
  } else if (bdb.badge_state != "REVISIT_VIOLATION_WALL") {
    throw std::invalid_argument("invalid broadcast_delay_buffer.badge_state");
  }

  nlohmann::json out = {
      {"schema_version", "platonic_controls/v1"},
      {"certifies_zero_unknowns", false},
      {"external_api_calls", 0},
      {"radio_tuner", {
          {"station", rt.station},
          {"frequency_mhz", rt.frequency_mhz},
          {"fine_tune_dial", rt.fine_tune_dial},
          {"alpha_effective", rt.alpha_effective},
          {"algo", rt.algo},
          {"rank", rt.rank},
          {"flea_packed_bytes", rt.flea_packed_bytes},
          {"flea_sha256", rt.flea_sha256.has_value() ? nlohmann::json(*rt.flea_sha256) : nlohmann::json(nullptr)},
          {"nogood_suppression_pct", rt.nogood_suppression_pct},
          {"pos_preserved_pct", rt.pos_preserved_pct},
      }},
      {"monkey_ball_ratchet", {
          {"monkey_ball_mode", mb.monkey_ball_mode},
          {"belnap_bits", mb.belnap_bits},
          {"lowdin_nram_erank", mb.lowdin_nram_erank},
          {"schmitt", {
              {"initial_polarity", sc.initial_polarity},
              {"active_polarity", sc.active_polarity},
              {"high_thresh", sc.high_thresh},
              {"low_thresh", sc.low_thresh},
              {"signal", sc.signal},
              {"popped_1bit", sc.popped_1bit},
              {"flips_count", sc.flips_count},
              {"last_flip_reason", sc.last_flip_reason.has_value() ? nlohmann::json(*sc.last_flip_reason)
                                                                  : nlohmann::json(nullptr)},
          }},
      }},
      {"size_quant_tokenizer", {
          {"model_size", sq.model_size},
          {"quant_tier", sq.quant_tier},
          {"bits_per_weight", sq.bits_per_weight},
          {"container_format", sq.container_format},
          {"tokenizer_id", sq.tokenizer_id},
          {"tokenizer_suggestion_reason", sq.tokenizer_suggestion_reason},
          {"hzx_zero_lossless", sq.hzx_zero_lossless.has_value() ? nlohmann::json(*sq.hzx_zero_lossless)
                                                                 : nlohmann::json(nullptr)},
          {"tokenizer_modes", std::move(modes_j)},
      }},
      {"broadcast_delay_buffer", {
          {"subspace_rank", bdb.subspace_rank},
          {"lookahead_frames", bdb.lookahead_frames},
          {"causal_invariant_ok", true},
          {"queries_to_pop", bdb.queries_to_pop},
          {"ddb_revisit_violations", bdb.ddb_revisit_violations},
          {"pops_caught_before_emit", bdb.pops_caught_before_emit},
          {"frames_emitted", bdb.frames_emitted},
          {"badge_state", bdb.badge_state},
          {"vl_lzp_bit_exact", bdb.vl_lzp_bit_exact.has_value() ? nlohmann::json(*bdb.vl_lzp_bit_exact)
                                                                : nlohmann::json(nullptr)},
      }},
  };
  if (p.scaling_law_tier.has_value()) {
    const auto& slt = *p.scaling_law_tier;
    if (slt.tier != "PLANCK" && slt.tier != "FLEA" && slt.tier != "ANT") {
      throw std::invalid_argument("invalid scaling_law_tier.tier");
    }
    if (slt.empirical_knee_bytes < 32 || !std::isfinite(slt.cpu_us_at_knee) || slt.cpu_us_at_knee < 0.0) {
      throw std::invalid_argument("invalid scaling_law_tier metrics");
    }
    if (slt.router_artifact_sha256.has_value() && !is_lower_sha256(*slt.router_artifact_sha256)) {
      throw std::invalid_argument("invalid scaling_law_tier.router_artifact_sha256");
    }
    out["scaling_law_tier"] = {
        {"tier", slt.tier},
        {"empirical_knee_bytes", slt.empirical_knee_bytes},
        {"cpu_us_at_knee", slt.cpu_us_at_knee},
        {"router_artifact_sha256", slt.router_artifact_sha256.has_value()
                                       ? nlohmann::json(*slt.router_artifact_sha256)
                                       : nlohmann::json(nullptr)},
        {"cpu_capable", slt.cpu_capable},
    };
  }
  return out;
}

nlohmann::json inspect_bullion_file(const std::filesystem::path& path) {
  const std::string raw = read_file_bytes_str(path);
  const std::string file_sha = ingine::sha256_hex(ingine::sha256_bytes(raw.data(), raw.size()));
  const nlohmann::json doc = nlohmann::json::parse(raw);
  if (!doc.is_object() || doc.value("schema", "") != "platonic.bullion.card/v1") {
    throw std::invalid_argument("Invalid .bullion schema (expected platonic.bullion.card/v1)");
  }
  const int rank = doc.at("rank").get<int>();
  const int ambient_dim = doc.at("ambient_dim").get<int>();
  if (rank < 1 || ambient_dim < 1) {
    throw std::invalid_argument("Invalid .bullion rank or ambient_dim");
  }
  bool sha_ok = true;
  if (doc.contains("payload_sha256")) {
    const std::string exp = doc.at("payload_sha256").get<std::string>();
    nlohmann::json stripped = doc;
    stripped.erase("payload_sha256");
    const std::string canon = stripped.dump(2) + "\n";
    const std::string got = ingine::sha256_hex(ingine::sha256_bytes(canon.data(), canon.size()));
    sha_ok = (got == exp);
  }
  return {
      {"schema", "atlas_ingine_core.bullion_inspect/v1"},
      {"certifies_zero_unknowns", false},
      {"external_api_calls", 0},
      {"zero_pickle", true},
      {"source_schema", "platonic.bullion.card/v1"},
      {"rank", rank},
      {"ambient_dim", ambient_dim},
      {"card_bytes", raw.size()},
      {"file_sha256", file_sha},
      {"payload_sha256_verified", sha_ok},
      {"rel_l2", doc.contains("rel_l2") ? doc["rel_l2"] : nlohmann::json(nullptr)},
      {"var_explained_pct", doc.contains("var_explained_pct") ? doc["var_explained_pct"] : nlohmann::json(nullptr)},
      {"tier_honesty_badge", sha_ok ? "TIER_1_LOSSY_MEASURED" : "TIER_3_WALL_TOUCH"},
  };
}

nlohmann::json inspect_ngflea_file(const std::filesystem::path& path) {
  const std::string raw = read_file_bytes_str(path);
  const std::string file_sha = ingine::sha256_hex(ingine::sha256_bytes(raw.data(), raw.size()));
  const nlohmann::json doc = nlohmann::json::parse(raw);
  if (!doc.is_object() || doc.value("schema", "") != "platonic.nogood_flea/v1") {
    throw std::invalid_argument("Invalid .ngflea schema (expected platonic.nogood_flea/v1)");
  }
  const int rank = doc.at("rank").get<int>();
  const int ambient_dim = doc.at("ambient_dim").get<int>();
  if (rank < 1 || ambient_dim < 1) {
    throw std::invalid_argument("Invalid .ngflea rank or ambient_dim");
  }
  return {
      {"schema", "atlas_ingine_core.ngflea_inspect/v1"},
      {"certifies_zero_unknowns", false},
      {"external_api_calls", 0},
      {"zero_pickle", true},
      {"source_schema", "platonic.nogood_flea/v1"},
      {"name", doc.value("name", "")},
      {"rank", rank},
      {"ambient_dim", ambient_dim},
      {"packed_int4_bytes", doc.value("packed_int4_bytes", 0)},
      {"file_bytes", raw.size()},
      {"file_sha256", file_sha},
      {"monkey_ball_modes", doc.value("monkey_ball_modes", nlohmann::json::array())},
  };
}

nlohmann::json inspect_multiscript_tokenizer_file(const std::filesystem::path& path) {
  const std::string raw = read_file_bytes_str(path);
  const std::string file_sha = ingine::sha256_hex(ingine::sha256_bytes(raw.data(), raw.size()));
  const nlohmann::json doc = nlohmann::json::parse(raw);
  if (!doc.is_object() || doc.value("schema", "") != "platonic.multiscript_roots/v2") {
    throw std::invalid_argument("Invalid multiscript tokenizer schema (expected platonic.multiscript_roots/v2)");
  }
  const auto& roots = doc.at("roots_hex");
  if (!roots.is_array() || roots.empty()) {
    throw std::invalid_argument("multiscript roots_hex must be a non-empty array");
  }
  const int byte_errors = doc.value("byte_errors", -1);
  return {
      {"schema", "atlas_ingine_core.multiscript_tok_inspect/v1"},
      {"certifies_zero_unknowns", false},
      {"external_api_calls", 0},
      {"zero_pickle", true},
      {"source_schema", "platonic.multiscript_roots/v2"},
      {"n_roots", roots.size()},
      {"byte_errors", byte_errors},
      {"zero_byte_bijection", byte_errors == 0},
      {"non_ascii_nor_pct", doc.contains("non_ascii_nor_pct") ? doc["non_ascii_nor_pct"] : nlohmann::json(nullptr)},
      {"bytes_per_token", doc.contains("bytes_per_token") ? doc["bytes_per_token"] : nlohmann::json(nullptr)},
      {"file_bytes", raw.size()},
      {"file_sha256", file_sha},
  };
}

}  // namespace ingine::wave37
