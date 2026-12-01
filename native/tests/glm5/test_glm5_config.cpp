#include "glm5/glm5_config.h"

#include <unistd.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

using namespace ingine::glm5;
using Json = nlohmann::json;

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const std::string& msg) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::cerr << "FAIL: " << msg << "\n";
  }
}

template <typename Fn>
void expect_throw(Fn&& fn, const std::string& msg) {
  ++g_checks;
  try {
    fn();
    ++g_failures;
    std::cerr << "FAIL (expected throw): " << msg << "\n";
  } catch (const std::invalid_argument&) {
  } catch (const std::exception& e) {
    // Also acceptable if invalid JSON/std::runtime_error on invalid config
    (void)e;
  }
}

Json make_layer_types(int n_layers) {
  Json arr = Json::array();
  for (int i = 0; i < n_layers; ++i) {
    arr.push_back((i % 4 == 3) ? "deepseek_sparse_attention" : "linear_attention");
  }
  return arr;
}

Json make_mlp_types(int n_layers, int dense_lead) {
  Json arr = Json::array();
  for (int i = 0; i < n_layers; ++i) arr.push_back(i < dense_lead ? "dense" : "sparse");
  return arr;
}

Json make_idx_types(int n_layers) {
  Json arr = Json::array();
  for (int i = 0; i < n_layers; ++i) arr.push_back("full");
  return arr;
}

Json make_zai_hf_config() {
  return Json{
      {"architectures", Json::array({"Glm5NextForConditionalGeneration"})},
      {"model_type", "glm5_next"},
      {"text_config",
       {
           {"model_type", "glm5_next_text"},
           {"hidden_size", 4096},
           {"num_hidden_layers", 45},
           {"num_attention_heads", 64},
           {"num_key_value_heads", 64},
           {"q_lora_rank", 1536},
           {"kv_lora_rank", 512},
           {"qk_nope_head_dim", 256},
           {"qk_rope_head_dim", 0},
           {"v_head_dim", 256},
           {"mla_use_nope", true},
           {"first_k_dense_replace", 3},
           {"intermediate_size", 12288},
           {"moe_intermediate_size", 2048},
           {"n_routed_experts", 288},
           {"n_shared_experts", 1},
           {"num_experts_per_tok", 8},
           {"routed_scaling_factor", 2.5},
           {"norm_topk_prob", true},
           {"scoring_func", "sigmoid"},
           {"topk_method", "noaux_tc"},
           {"swiglu_limit", 10.0},
           {"vocab_size", 154880},
           {"max_position_embeddings", 1048576},
           {"rms_norm_eps", 1e-5},
           {"layer_norm_eps", 1e-5},
           {"mhc", true},
           {"hc_mult", 4},
           {"hc_sinkhorn_iters", 20},
           {"hc_eps", 1e-6},
           {"index_n_heads", 32},
           {"index_head_dim", 128},
           {"index_topk", 2048},
           {"index_kpool", 4},
           {"index_kpool_always_select_tail", true},
           {"indexer_types", make_idx_types(45)},
           {"layer_types", make_layer_types(45)},
           {"mlp_layer_types", make_mlp_types(45, 3)},
           {"num_nextn_predict_layers", 1},
           {"eos_token_id", Json::array({154820, 154827, 154829})},
           {"linear_attn_config",
            {{"num_heads", 64}, {"head_dim", 128}, {"short_conv_kernel_size", 4}, {"gate_lower_bound", -5.0}}},
       }},
  };
}

}  // namespace

int main() {
  // 1. Canonical zai-org/GLM-5.3-Flash config parsing & residency
  {
    const Glm5Config cfg = Glm5Config::from_hf_json(make_zai_hf_config());
    check(cfg.n_layers == 45, "zai n_layers == 45");
    check(cfg.num_kda_layers() == 34, "zai num_kda_layers == 34");
    check(cfg.num_dsa_layers() == 11, "zai num_dsa_layers == 11");
    check(cfg.num_moe_layers() == 42, "zai num_moe_layers == 42");
    check(cfg.n_expert == 288 && cfg.n_expert_used == 8, "zai 288 experts top-8");
    check(cfg.kda_inner_dim() == 8192, "zai kda_inner_dim == 8192");
    check(cfg.hc_mix_dim() == 24, "zai hc_mix_dim == 24");

    const Glm5ResidencyEstimate r128k = estimate_residency(cfg, 131072, 2, 2);
    check(r128k.kda_state_bytes == 34ull * 64ull * 128ull * 128ull * 4ull, "KDA state == 142,606,336 B");
    check(r128k.kda_conv_bytes == 34ull * 3ull * 3ull * 8192ull * 4ull, "KDA conv == 10,027,008 B");
    check(r128k.fixed_session_bytes == 152633344ull, "fixed session state == 152,633,344 B");
    check(r128k.dsa_latent_kv_bytes == 131072ull * 11ull * 512ull * 2ull, "128K latent KV bytes");
    check(r128k.dsa_indexer_bytes == 11ull * (131072ull * 2ull + 32768ull) * 128ull * 2ull, "128K indexer bytes");
  }

  // 2. Second same-architecture variant: autotrust/GLM5.3-Flash-E192-DGX-Spark (192 experts, flat linear_* keys)
  {
    Json e192 = make_zai_hf_config();
    Json& tc = e192["text_config"];
    tc.erase("linear_attn_config");
    tc["linear_num_heads"] = 64;
    tc["linear_head_dim"] = 128;
    tc["linear_conv_kernel_dim"] = 4;
    tc["linear_lower_bound"] = -5.0;
    tc["n_routed_experts"] = 192;
    tc["num_nextn_predict_layers"] = 0;

    const Glm5Config cfg = Glm5Config::from_hf_json(e192);
    check(cfg.n_expert == 192, "e192 variant parsed 192 experts without code changes");
    check(cfg.num_nextn_predict_layers == 0, "e192 variant MTP count == 0");
    check(cfg.num_kda_layers() == 34 && cfg.num_dsa_layers() == 11, "e192 preserves 34/11 cadence");
  }

  // 3. Quant config parsing (nvidia MIXED_PRECISION + autotrust NVFP4)
  {
    const Json nv_q = {
        {"quant_algo", "MIXED_PRECISION"},
        {"quant_method", "modelopt"},
        {"exclude_modules", Json::array()},
        {"quantized_layers",
         {{"model.language_model.layers.3.mlp.experts.0.gate_proj", {{"quant_algo", "NVFP4"}, {"group_size", 16}}},
          {"model.language_model.layers.3.self_attn.q_a_proj", {{"quant_algo", "FP8_PB_WO"}, {"weight_block_size", {128, 128}}}},
          {"model.language_model.layers.0.mlp.down_proj", {{"quant_algo", "MXFP8"}, {"weight_block_size", {1, 32}}}}}},
    };
    const Glm5QuantSpec s1 = Glm5QuantSpec::from_hf_quant_config(nv_q);
    check(s1.mixed_precision && s1.quant_algo == "MIXED_PRECISION", "nvidia MIXED_PRECISION parsed");
    check(s1.layer_algo_counts.at("NVFP4") == 1 && s1.layer_algo_counts.at("MXFP8") == 1, "layer quant counts");

    const Json e192_q = {
        {"producer", {{"name", "modelopt"}, {"version", "0.47.0"}}},
        {"quantization", {{"quant_algo", "NVFP4"}, {"kv_cache_quant_algo", "FP8"}, {"group_size", 16}, {"exclude_modules", {"lm_head"}}}},
    };
    const Glm5QuantSpec s2 = Glm5QuantSpec::from_hf_quant_config(e192_q);
    check(!s2.mixed_precision && s2.quant_algo == "NVFP4" && s2.kv_cache_quant_algo == "FP8", "e192 NVFP4+FP8 parsed");
    check(s2.group_size == 16 && s2.exclude_modules.size() == 1, "e192 group_size + exclude_modules");
  }

  // 4. Fail-closed #827 cache identity & exact token-prefix verification
  {
    const Glm5Config base_cfg = Glm5Config::from_hf_json(make_zai_hf_config());
    Json var_json = make_zai_hf_config();
    var_json["text_config"]["n_routed_experts"] = 192;
    const Glm5Config var_cfg = Glm5Config::from_hf_json(var_json);

    Json sched_json = make_zai_hf_config();
    sched_json["text_config"]["layer_types"][3] = "linear_attention";
    sched_json["text_config"]["layer_types"][4] = "deepseek_sparse_attention";
    const Glm5Config sched_cfg = Glm5Config::from_hf_json(sched_json);

    std::array<std::uint8_t, 32> h1{};
    h1[0] = 0xAA;
    std::array<std::uint8_t, 32> h2{};
    h2[0] = 0xBB;
    const Glm5VerifiedCheckpoint cp1 = Glm5VerifiedCheckpoint::from_verified_digest(h1, 4, "safetensors");
    const Glm5VerifiedCheckpoint cp2 = Glm5VerifiedCheckpoint::from_verified_digest(h2, 4, "safetensors");
    const Glm5VerifiedCheckpoint cp_gguf = Glm5VerifiedCheckpoint::from_verified_digest(h1, 2, "gguf");

    auto make_profile = [](int max_ctx = 65536) {
      Glm5CacheProfile p;
      p.max_ctx = max_ctx;
      p.prefill_chunk = 512;
      p.act_dtype = Glm5ActDtype::BF16;
      p.kv_format = Glm5KvFormat::BF16;
      p.indexer_format = Glm5IndexerFormat::BF16;
      p.kda_state_dtype = Glm5KdaStateDtype::FP32;
      p.state_abi_version = kGlm5StateAbiVersion;
      p.runtime_profile = "sm120-nvfp4-v1";
      p.mtp_enabled = false;
      p.persona_key = 0;
      p.cache_namespace = "default";
      return p;
    };

    const Glm5CacheIdentity id_bf16 = Glm5CacheIdentity::from_config(base_cfg, cp1, make_profile());
    const Glm5CacheIdentity id_bf16_same = Glm5CacheIdentity::from_config(base_cfg, cp1, make_profile());
    const Glm5CacheIdentity id_diff_sha = Glm5CacheIdentity::from_config(base_cfg, cp2, make_profile());
    const Glm5CacheIdentity id_diff_exp = Glm5CacheIdentity::from_config(var_cfg, cp1, make_profile());
    const Glm5CacheIdentity id_diff_sched = Glm5CacheIdentity::from_config(sched_cfg, cp1, make_profile());

    auto p_fp16_act = make_profile();
    p_fp16_act.act_dtype = Glm5ActDtype::FP16;
    const Glm5CacheIdentity id_fp16_act = Glm5CacheIdentity::from_config(base_cfg, cp1, p_fp16_act);

    auto p_fp16_kv = make_profile();
    p_fp16_kv.kv_format = Glm5KvFormat::FP16;
    const Glm5CacheIdentity id_fp16_kv = Glm5CacheIdentity::from_config(base_cfg, cp1, p_fp16_kv);

    auto p_fp16_idx = make_profile();
    p_fp16_idx.indexer_format = Glm5IndexerFormat::FP16;
    const Glm5CacheIdentity id_fp16_idx = Glm5CacheIdentity::from_config(base_cfg, cp1, p_fp16_idx);

    auto p_diff_abi_prof = make_profile();
    p_diff_abi_prof.runtime_profile = "sm70-fp16-v1";
    const Glm5CacheIdentity id_diff_prof = Glm5CacheIdentity::from_config(base_cfg, cp1, p_diff_abi_prof);

    auto p_diff_ns = make_profile();
    p_diff_ns.cache_namespace = "branch-b";
    const Glm5CacheIdentity id_diff_ns = Glm5CacheIdentity::from_config(base_cfg, cp1, p_diff_ns);

    check(id_bf16.is_valid() && id_bf16 == id_bf16_same && id_bf16.hash() == id_bf16_same.hash(),
          "identical verified cache identity matches");
    check(id_bf16 != id_diff_sha, "different manifest sha fails closed");
    check(id_bf16 != id_diff_exp, "different n_expert fails closed");
    check(id_bf16 != id_diff_sched, "different per-layer schedule fails closed");
    check(id_bf16 != id_fp16_act && id_bf16.family_state_fingerprint() != id_fp16_act.family_state_fingerprint(),
          "BF16 vs FP16 act_dtype strictly distinct");
    check(id_bf16 != id_fp16_kv && id_bf16.family_state_fingerprint() != id_fp16_kv.family_state_fingerprint(),
          "BF16 vs FP16 kv_format strictly distinct");
    check(id_bf16 != id_fp16_idx && id_bf16.family_state_fingerprint() != id_fp16_idx.family_state_fingerprint(),
          "BF16 vs FP16 indexer_format strictly distinct");
    check(id_bf16 != id_diff_prof, "different runtime_profile fails closed");
    check(id_bf16 != id_diff_ns, "different namespace fails closed");

    // Reject unverified / all-zero / negative / unspecified cache identities
    expect_throw([&] {
      Glm5VerifiedCheckpoint unverified;
      unverified.manifest_sha256 = h1;
      unverified.shard_count = 1;
      unverified.source_format = "safetensors";
      unverified.verified = false;
      (void)Glm5CacheIdentity::from_config(base_cfg, unverified, make_profile());
    }, "reject unverified checkpoint");
    expect_throw([&] {
      std::array<std::uint8_t, 32> zero_sha{};
      (void)Glm5VerifiedCheckpoint::from_verified_digest(zero_sha, 1, "safetensors");
    }, "reject all-zero checkpoint digest");
    expect_throw([&] { (void)Glm5CacheIdentity::from_config(base_cfg, cp_gguf, make_profile()); },
                 "reject HF config with gguf checkpoint");
    expect_throw([&] { (void)Glm5CacheIdentity::from_config(base_cfg, cp1, make_profile(-1)); },
                 "reject max_ctx = -1");
    expect_throw([&] { (void)Glm5CacheIdentity::from_config(base_cfg, cp1, make_profile(0)); },
                 "reject max_ctx = 0");
    expect_throw([&] { (void)Glm5CacheIdentity::from_config(base_cfg, cp1, make_profile(2000000)); },
                 "reject max_ctx > max_position_embeddings");
    expect_throw([&] {
      auto p = make_profile();
      p.prefill_chunk = 0;
      (void)Glm5CacheIdentity::from_config(base_cfg, cp1, p);
    }, "reject prefill_chunk = 0");
    expect_throw([&] {
      auto p = make_profile();
      p.kv_format = Glm5KvFormat::Unspecified;
      (void)Glm5CacheIdentity::from_config(base_cfg, cp1, p);
    }, "reject Unspecified kv_format");
    expect_throw([&] {
      auto p = make_profile();
      p.indexer_format = static_cast<Glm5IndexerFormat>(99);
      (void)Glm5CacheIdentity::from_config(base_cfg, cp1, p);
    }, "reject unknown indexer_format enum value");
    expect_throw([&] {
      auto p = make_profile();
      p.act_dtype = Glm5ActDtype::Unspecified;
      (void)Glm5CacheIdentity::from_config(base_cfg, cp1, p);
    }, "reject Unspecified act_dtype");
    expect_throw([&] {
      auto p = make_profile();
      p.state_abi_version = 999;
      (void)Glm5CacheIdentity::from_config(base_cfg, cp1, p);
    }, "reject unknown state_abi_version");
    expect_throw([&] {
      auto p = make_profile();
      p.runtime_profile = "bad profile";
      (void)Glm5CacheIdentity::from_config(base_cfg, cp1, p);
    }, "reject runtime_profile with spaces/empty");
    expect_throw([&] {
      auto p = make_profile();
      p.persona_key = 42;
      p.persona_fingerprint = "not-sha256";
      (void)Glm5CacheIdentity::from_config(base_cfg, cp1, p);
    }, "reject non-zero persona_key without 64-hex persona_fingerprint");

    // #827 exact-prefix reuse checks
    const std::vector<std::int32_t> cached_toks = {1, 2, 3, 4};
    const std::vector<std::int32_t> ext_toks = {1, 2, 3, 4, 5, 6};
    const std::vector<std::int32_t> mismatch_toks = {1, 2, 99, 4, 5, 6};
    const Glm5PrefixSnapshotMeta snap_no_logits = make_prefix_snapshot_meta(id_bf16, cached_toks, false);
    const Glm5PrefixSnapshotMeta snap_with_logits = make_prefix_snapshot_meta(id_bf16, cached_toks, true);

    check(glm5_can_reuse_resident_prefix(snap_no_logits, id_bf16_same, ext_toks),
          "strict longer prompt reuses valid matching resident prefix without logits");
    check(!glm5_can_reuse_resident_prefix(snap_no_logits, id_bf16_same, cached_toks),
          "exact full-length resident reuse fails closed without logits");
    check(glm5_can_reuse_resident_prefix(snap_with_logits, id_bf16_same, cached_toks),
          "exact full-length resident reuse succeeds when has_logits=true");
    check(!glm5_can_reuse_resident_prefix(snap_no_logits, id_bf16_same, mismatch_toks),
          "1-token prefix mismatch fails closed");
    check(!glm5_can_reuse_resident_prefix(snap_no_logits, id_fp16_act, ext_toks),
          "BF16 snapshot refuses reuse on FP16 act_dtype");
    check(!glm5_can_reuse_resident_prefix(snap_no_logits, id_fp16_kv, ext_toks),
          "BF16 snapshot refuses reuse on FP16 kv_format");
    check(!glm5_can_reuse_resident_prefix(snap_no_logits, id_diff_prof, ext_toks),
          "snapshot refuses reuse across runtime_profile change");
    check(!glm5_can_reuse_resident_prefix(snap_no_logits, id_bf16_same, ext_toks, true),
          "media request fails closed");

    Glm5PrefixSnapshotMeta tampered_sha = snap_no_logits;
    tampered_sha.prefix_sha256[0] ^= 0xffu;
    check(!glm5_can_reuse_resident_prefix(tampered_sha, id_bf16_same, ext_toks),
          "corrupted prefix_sha256 fails closed");

    Glm5PrefixSnapshotMeta default_invalid;
    default_invalid.prefix_tokens = cached_toks;
    default_invalid.prefix_sha256 = sha256_token_prefix(cached_toks);
    check(!glm5_can_reuse_resident_prefix(default_invalid, Glm5CacheIdentity{}, ext_toks),
          "default-constructed invalid identities cannot match or reuse");

    // Verify weight_backing validation and strict separation between DiskBackedOpenSet and ImmutableResident.
    expect_throw([&] {
      (void)Glm5VerifiedCheckpoint::from_verified_digest(h1, 2, "gguf", Glm5WeightBacking::Unspecified);
    }, "reject Unspecified weight_backing in Glm5VerifiedCheckpoint");
    const Glm5Config gguf_cfg = [&] {
      auto c = base_cfg;
      c.source_format = "gguf";
      return c;
    }();
    const Glm5VerifiedCheckpoint cp_disk =
        Glm5VerifiedCheckpoint::from_verified_digest(h1, 2, "gguf", Glm5WeightBacking::DiskBackedOpenSet);
    const Glm5VerifiedCheckpoint cp_res =
        Glm5VerifiedCheckpoint::from_verified_digest(h1, 2, "gguf", Glm5WeightBacking::ImmutableResident);
    const Glm5CacheIdentity id_disk = Glm5CacheIdentity::from_config(gguf_cfg, cp_disk, make_profile());
    const Glm5CacheIdentity id_res = Glm5CacheIdentity::from_config(gguf_cfg, cp_res, make_profile());
    const Glm5PrefixSnapshotMeta snap_disk = make_prefix_snapshot_meta(id_disk, cached_toks, false);
    check(id_disk != id_res && id_disk.family_state_fingerprint() != id_res.family_state_fingerprint(),
          "DiskBackedOpenSet and ImmutableResident identities/fingerprints are strictly distinct");
    check(!glm5_can_reuse_resident_prefix(snap_disk, id_disk, ext_toks),
          "DiskBackedOpenSet fails closed in resident-only metadata reuse helper");
    check(!glm5_can_reuse_resident_prefix(snap_disk, id_res, ext_toks),
          "DiskBackedOpenSet vs ImmutableResident fails closed");
    expect_throw([&] {
      Glm5CacheIdentity bad_wb = id_res;
      bad_wb.weight_backing = Glm5WeightBacking::Unspecified;
      bad_wb.validate();
    }, "reject Unspecified weight_backing in Glm5CacheIdentity::validate");
  }

  // 5. Negative geometry/metadata rejections
  {
    Json bad = make_zai_hf_config();
    bad["text_config"]["qk_rope_head_dim"] = 64;
    expect_throw([&] { (void)Glm5Config::from_hf_json(bad); }, "reject nonzero qk_rope_head_dim");

    bad = make_zai_hf_config();
    bad["text_config"]["mla_use_nope"] = false;
    expect_throw([&] { (void)Glm5Config::from_hf_json(bad); }, "reject mla_use_nope=false");

    bad = make_zai_hf_config();
    bad["text_config"]["indexer_types"][3] = "shared";
    expect_throw([&] { (void)Glm5Config::from_hf_json(bad); }, "reject non-full DSA indexer");

    bad = make_zai_hf_config();
    bad["text_config"]["scoring_func"] = "softmax";
    expect_throw([&] { (void)Glm5Config::from_hf_json(bad); }, "reject non-sigmoid MoE scoring");

    bad = make_zai_hf_config();
    bad["text_config"]["num_experts_per_tok"] = 300;
    expect_throw([&] { (void)Glm5Config::from_hf_json(bad); }, "reject n_expert_used > n_expert");

    Glm5GgufMetadata meta;
    meta["general.architecture"] = Glm5MetadataValue{std::string("qwen4exp")};
    expect_throw([&] { (void)Glm5Config::from_gguf_metadata(meta); }, "reject wrong GGUF arch");

    meta["general.architecture"] = Glm5MetadataValue{std::string("glm5-next")};
    meta["glm5-next.attention.kv_lora_rank"] = Glm5MetadataValue{std::int64_t(512)};
    meta["glm5-next.attention.key_length"] = Glm5MetadataValue{std::int64_t(576)};
    expect_throw([&] { (void)Glm5Config::from_gguf_metadata(meta); }, "reject key_length != kv_lora_rank");
  }

  // 6. Regression (att-6452c8cb): bind every validated effective state-affecting config field
  // (including separately supplied HF config.json files) to Glm5CacheIdentity & family_state_fingerprint().
  {
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() /
        ("ingine_glm5_cfg_test_" + std::to_string(static_cast<long>(::getpid())));
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
    struct Cleanup {
      std::filesystem::path d;
      ~Cleanup() { std::filesystem::remove_all(d); }
    } cleanup{tmp_dir};

    auto write_json = [](const std::filesystem::path& p, const Json& j) {
      std::ofstream out(p, std::ios::binary | std::ios::trunc);
      out << j.dump(2);
    };

    const Json j_1e5 = make_zai_hf_config();
    Json j_2e5 = make_zai_hf_config();
    j_2e5["text_config"]["rms_norm_eps"] = 2e-5;
    const auto p_1e5 = tmp_dir / "config_1e5.json";
    const auto p_2e5 = tmp_dir / "config_2e5.json";
    write_json(p_1e5, j_1e5);
    write_json(p_2e5, j_2e5);

    const Glm5Config cfg_1e5 = Glm5Config::from_hf_file(p_1e5);
    const Glm5Config cfg_2e5 = Glm5Config::from_hf_file(p_2e5);

    std::array<std::uint8_t, 32> h1{};
    h1[0] = 0xAA;
    const Glm5VerifiedCheckpoint cp = Glm5VerifiedCheckpoint::from_verified_digest(h1, 4, "safetensors");
    Glm5CacheProfile prof;
    prof.max_ctx = 65536;
    prof.prefill_chunk = 512;
    prof.act_dtype = Glm5ActDtype::BF16;
    prof.kv_format = Glm5KvFormat::BF16;
    prof.indexer_format = Glm5IndexerFormat::BF16;
    prof.kda_state_dtype = Glm5KdaStateDtype::FP32;
    prof.state_abi_version = kGlm5StateAbiVersion;
    prof.runtime_profile = "sm120-nvfp4-v1";
    prof.mtp_enabled = false;
    prof.persona_key = 0;
    prof.cache_namespace = "default";

    const Glm5CacheIdentity id_1e5 = Glm5CacheIdentity::from_config(cfg_1e5, cp, prof);
    const Glm5CacheIdentity id_2e5 = Glm5CacheIdentity::from_config(cfg_2e5, cp, prof);
    const std::vector<std::int32_t> cached_toks = {1, 2, 3, 4};
    const std::vector<std::int32_t> ext_toks = {1, 2, 3, 4, 5, 6};
    const Glm5PrefixSnapshotMeta snap_1e5 = make_prefix_snapshot_meta(id_1e5, cached_toks, false);

    check(id_1e5 != id_2e5, "separate HF config.json rms_norm_eps 1e-5 vs 2e-5 yields distinct Glm5CacheIdentity");
    check(id_1e5.effective_config_sha256 != id_2e5.effective_config_sha256,
          "separate HF config.json rms_norm_eps yields distinct effective_config_sha256");
    check(id_1e5.family_state_fingerprint() != id_2e5.family_state_fingerprint(),
          "separate HF config.json rms_norm_eps yields distinct family_state_fingerprint");
    check(!glm5_can_reuse_resident_prefix(snap_1e5, id_2e5, ext_toks),
          "prefix reuse blocked across separate HF config.json rms_norm_eps change");

    auto check_cfg_field_distinct = [&](const char* label, const std::function<void(Glm5Config&)>& mutator) {
      Glm5Config mod = cfg_1e5;
      mutator(mod);
      const Glm5CacheIdentity id_mod = Glm5CacheIdentity::from_config(mod, cp, prof);
      check(id_1e5 != id_mod, std::string(label) + ": distinct Glm5CacheIdentity");
      check(id_1e5.effective_config_sha256 != id_mod.effective_config_sha256,
            std::string(label) + ": distinct effective_config_sha256");
      check(id_1e5.family_state_fingerprint() != id_mod.family_state_fingerprint(),
            std::string(label) + ": distinct family_state_fingerprint");
      check(!glm5_can_reuse_resident_prefix(snap_1e5, id_mod, ext_toks),
            std::string(label) + ": blocks prefix reuse");
    };

    check_cfg_field_distinct("norm_rms_eps", [](Glm5Config& c) { c.norm_rms_eps = 2e-5f; });
    check_cfg_field_distinct("norm_eps", [](Glm5Config& c) { c.norm_eps = 2e-5f; });
    check_cfg_field_distinct("hc_eps", [](Glm5Config& c) { c.hc_eps = 2e-6f; });
    check_cfg_field_distinct("kda_gate_lower_bound", [](Glm5Config& c) { c.kda_gate_lower_bound = -6.0f; });
    check_cfg_field_distinct("expert_weights_scale", [](Glm5Config& c) { c.expert_weights_scale = 3.0f; });
    check_cfg_field_distinct("expert_weights_norm", [](Glm5Config& c) { c.expert_weights_norm = false; });
    check_cfg_field_distinct("swiglu_limit_exp", [](Glm5Config& c) { c.swiglu_limit_exp = 12.0f; });
    check_cfg_field_distinct("swiglu_limit_shexp", [](Glm5Config& c) { c.swiglu_limit_shexp = 12.0f; });
    check_cfg_field_distinct("idx_kpool_select_tail", [](Glm5Config& c) { c.idx_kpool_select_tail = false; });
    check_cfg_field_distinct("vocab_size", [](Glm5Config& c) { c.vocab_size = 154881; });
    check_cfg_field_distinct("max_position_embeddings", [](Glm5Config& c) { c.max_position_embeddings = 524288; });
    check_cfg_field_distinct("num_nextn_predict_layers", [](Glm5Config& c) { c.num_nextn_predict_layers = 0; });
    check_cfg_field_distinct("hc_sinkhorn_iters", [](Glm5Config& c) { c.hc_sinkhorn_iters = 10; });

    Glm5Config cosmetic = cfg_1e5;
    cosmetic.model_name = "renamed-cosmetic-alias";
    const Glm5CacheIdentity id_cosmetic = Glm5CacheIdentity::from_config(cosmetic, cp, prof);
    check(id_cosmetic == id_1e5 && id_cosmetic.effective_config_sha256 == id_1e5.effective_config_sha256 &&
              id_cosmetic.family_state_fingerprint() == id_1e5.family_state_fingerprint() &&
              glm5_can_reuse_resident_prefix(snap_1e5, id_cosmetic, ext_toks),
          "cosmetic model_name alias preserves effective_config_sha256, identity, fingerprint, and reuse");

    // Reject invalid float/int effective config hyperparameters and forged/stale Glm5CacheIdentity structs.
    const float inf_f = std::numeric_limits<float>::infinity();
    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    for (float bad_v : {0.0f, -1e-5f, nan_f, inf_f}) {
      expect_throw([&] { auto c = cfg_1e5; c.norm_rms_eps = bad_v; c.validate(); }, "reject invalid norm_rms_eps");
      expect_throw([&] { auto c = cfg_1e5; c.norm_eps = bad_v; c.validate(); }, "reject invalid norm_eps");
      expect_throw([&] { auto c = cfg_1e5; c.hc_eps = bad_v; c.validate(); }, "reject invalid hc_eps");
      expect_throw([&] { auto c = cfg_1e5; c.expert_weights_scale = bad_v; c.validate(); },
                   "reject invalid expert_weights_scale");
      expect_throw([&] { auto c = cfg_1e5; c.swiglu_limit_exp = bad_v; c.validate(); },
                   "reject invalid swiglu_limit_exp");
      expect_throw([&] { auto c = cfg_1e5; c.swiglu_limit_shexp = bad_v; c.validate(); },
                   "reject invalid swiglu_limit_shexp");
    }
    expect_throw([&] { auto c = cfg_1e5; c.n_ff = 0; c.validate(); }, "reject n_ff = 0");
    expect_throw([&] { auto c = cfg_1e5; c.n_expert_shared = -1; c.validate(); }, "reject n_expert_shared < 0");
    expect_throw([&] { auto c = cfg_1e5; c.num_nextn_predict_layers = -1; c.validate(); },
                 "reject num_nextn_predict_layers < 0");
    expect_throw([&] {
      auto c = cfg_1e5;
      c.num_nextn_predict_layers = 0;
      auto p = prof;
      p.mtp_enabled = true;
      (void)Glm5CacheIdentity::from_config(c, cp, p);
    }, "reject mtp_enabled=true when num_nextn_predict_layers == 0");

    Glm5CacheIdentity forged = id_1e5;
    forged.norm_rms_eps = 2e-5f;
    expect_throw([&] { forged.validate(); }, "reject mutated Glm5CacheIdentity with stale effective_config_sha256");
    check(!forged.is_valid(), "mutated Glm5CacheIdentity::is_valid() returns false");
    check(!glm5_can_reuse_resident_prefix(snap_1e5, forged, ext_toks),
          "mutated Glm5CacheIdentity fails closed in glm5_can_reuse_resident_prefix");
  }

  std::printf("glm5_config: %d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
