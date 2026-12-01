#include "deepseek/deepseek_test.h"
#include "model/deepseek/config.h"

#include <filesystem>

using ingine::model::deepseek::DeepSeekV41Config;
using ingine::model::deepseek::DeepSeekVariant;
using ingine::model::deepseek::test::Checker;
using ingine::model::deepseek::test::read_file_bytes;

int main() {
  Checker ck;

  // 1. Default base config & per-layer queries.
  DeepSeekV41Config base = DeepSeekV41Config::default_base();
  std::string err;
  ck.expect(base.validate(&err), "default_base validates: " + err);
  ck.expect(base.compress_ratios.size() == 43, "43 compress_ratios entries");
  ck.expect(!base.uses_compressed_rope(0) && !base.uses_compressed_rope(1),
            "layers 0..1 use window-only RoPE");
  ck.expect(base.uses_compressed_rope(2) && base.uses_compressed_rope(20) &&
                base.uses_compressed_rope(39),
            "layers 2..39 use compressed RoPE");
  ck.expect(base.rope_freq_base_for_layer(0) == 10000.0f &&
                base.rope_orig_ctx_for_layer(0) == 0U,
            "layer 0 uses base 10000 without YaRN");
  ck.expect(base.rope_freq_base_for_layer(2) == 160000.0f &&
                base.rope_orig_ctx_for_layer(2) == 65536U,
            "layer 2 uses 160000 with YaRN orig=65536");
  ck.expect(base.is_kv_source_layer(2) && base.is_kv_source_layer(8) &&
                base.is_kv_source_layer(14) && base.is_kv_source_layer(20) &&
                !base.is_kv_source_layer(3),
            "kv_source_layer_ids = {2,8,14,20}");
  ck.expect(base.is_index_source_layer(24) && base.is_index_source_layer(36) &&
                !base.is_index_source_layer(1),
            "index_source_layer_ids");
  ck.expect(base.engram_slot_index(1) == 0 && base.engram_slot_index(14) == 1 &&
                base.engram_slot_index(2) == -1,
            "engram_slot_index {1->0, 14->1}");
  ck.expect(base.candidate_activation_tokens() == 16384ULL,
            "candidate_activation_tokens == 2048 * 8 == 16384");

  // 2. Reject invalid configs.
  {
    DeepSeekV41Config bad = base;
    bad.hc_mult = 2;
    ck.expect(!bad.validate(&err), "rejects hc_mult != 4");
  }
  {
    DeepSeekV41Config bad = base;
    bad.rms_norm_eps = 0.0;
    ck.expect(!bad.validate(&err), "rejects rms_norm_eps <= 0");
  }
  {
    DeepSeekV41Config bad = base;
    bad.num_experts_per_tok = 999;
    ck.expect(!bad.validate(&err), "rejects num_experts_per_tok > n_routed_experts");
  }
  {
    DeepSeekV41Config bad;
    ck.expect(!DeepSeekV41Config::parse_hf_config_json("{not valid", &bad, &err),
              "rejects malformed JSON");
  }

  // 3. Parse real pinned HF config.json & inference/config.json when present on disk.
  const std::string hf_cfg_path = "/mnt/storage/models/DeepSeek-V4.1-Flash-1017/config.json";
  const std::string inf_cfg_path = "/mnt/storage/models/DeepSeek-V4.1-Flash-1017/inference/config.json";
  if (std::filesystem::exists(hf_cfg_path) && std::filesystem::exists(inf_cfg_path)) {
    DeepSeekV41Config hf_cfg, inf_cfg;
    ck.expect(DeepSeekV41Config::load_hf_config_file(hf_cfg_path, &hf_cfg, &err),
              "load HF config.json: " + err);
    ck.expect(DeepSeekV41Config::load_hf_config_file(inf_cfg_path, &inf_cfg, &err),
              "load inference/config.json: " + err);

    ck.expect(hf_cfg.vocab_size == 129280 && inf_cfg.vocab_size == 129280, "vocab_size=129280");
    ck.expect(hf_cfg.hidden_size == 5120 && inf_cfg.hidden_size == 5120, "hidden_size=5120");
    ck.expect(hf_cfg.moe_intermediate_size == 2304 && inf_cfg.moe_intermediate_size == 2304,
              "moe_inter_dim=2304");
    ck.expect(hf_cfg.n_routed_experts == 384 && inf_cfg.n_routed_experts == 384,
              "n_routed_experts=384");
    ck.expect(hf_cfg.num_experts_per_tok == 6 && inf_cfg.num_experts_per_tok == 6,
              "topk=6");
    ck.expect(hf_cfg.routed_scaling_factor == 1.5f && inf_cfg.routed_scaling_factor == 1.5f,
              "route_scale=1.5");
    ck.expect(hf_cfg.compress_ratios == inf_cfg.compress_ratios,
              "HF & inference compress_ratios match");
    ck.expect(hf_cfg.kv_source_layer_ids == inf_cfg.kv_source_layer_ids,
              "HF & inference kv_source_layer_ids match");
    ck.expect(hf_cfg.index_source_layer_ids == inf_cfg.index_source_layer_ids,
              "HF & inference index_source_layer_ids match");
    ck.expect(hf_cfg.engram_layer_ids == inf_cfg.engram_layer_ids,
              "HF & inference engram_layer_ids match");
    ck.expect(hf_cfg.dspark_block_size == 5 && inf_cfg.dspark_block_size == 5,
              "dspark_block_size=5");
    ck.expect(hf_cfg.dspark_target_layer_ids == std::vector<int32_t>({37, 38, 39}),
              "dspark_target_layer_ids={37,38,39}");
    ck.expect(hf_cfg.variant == DeepSeekVariant::BaseV41Flash, "BaseV41Flash variant");
  }

  return ck.finish("deepseek_config_test");
}
