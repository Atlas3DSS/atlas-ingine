#include "common/home_path.h"
#include "model/deepseek/backend.h"
#include "model/deepseek/block_cpu.h"
#include "model/deepseek/chat_format.h"
#include "model/deepseek/config.h"
#include "model/deepseek/gguf_reader.h"
#include "model/deepseek/phase2_eval.h"
#include "model/deepseek/scalar_ops.h"
#include "model/deepseek/tiered_weights.h"
#include "model/deepseek/tokenizer.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

#define REQUIRE(cond)                                                                         \
  do {                                                                                        \
    if (!(cond)) {                                                                            \
      std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": REQUIRE(" #cond ")\n";     \
      std::abort();                                                                           \
    }                                                                                         \
  } while (0)

#define REQUIRE_OK(cond, err_str)                                                             \
  do {                                                                                        \
    if (!(cond)) {                                                                            \
      std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " #cond " err=" << (err_str) << "\n"; \
      std::abort();                                                                           \
    }                                                                                         \
  } while (0)

namespace fs = std::filesystem;
using namespace ingine::model::deepseek;

namespace {

DeepSeekV41Config make_compact_config(bool multi_engram_layers = false) {
  DeepSeekV41Config cfg = DeepSeekV41Config::default_base();
  cfg.vocab_size = 512;
  cfg.hidden_size = 256;
  cfg.moe_intermediate_size = 256;
  cfg.num_hidden_layers = 4;
  cfg.num_attention_heads = 8;
  cfg.num_key_value_heads = 1;
  cfg.head_dim = 64;
  cfg.qk_rope_head_dim = 16;
  cfg.q_lora_rank = 256;
  cfg.o_lora_rank = 128;
  cfg.o_groups = 2;
  cfg.n_routed_experts = 8;
  cfg.num_experts_per_tok = 2;
  cfg.sliding_window = 16;
  cfg.kv_source_layer_ids = {1, 3};
  cfg.index_source_layer_ids = {1, 2, 3};
  cfg.candidate_source_layer_id = 3;
  cfg.candidate_topk_blocks = 2;
  cfg.candidate_block_size = 4;
  cfg.index_n_heads = 4;
  cfg.index_head_dim = 32;
  cfg.index_topk = 4;
  cfg.compress_ratios = {0, 2, 2, 1};
  cfg.engram_layer_ids = multi_engram_layers ? std::vector<int32_t>{1, 3} : std::vector<int32_t>{1};
  cfg.engram_num_embeddings = multi_engram_layers ? std::vector<uint64_t>{360ULL, 360ULL}
                                                  : std::vector<uint64_t>{360ULL};
  cfg.engram_max_ngram_size = 4;
  cfg.engram_n_heads = 4;
  cfg.engram_head_dim = 64;
  cfg.engram_vocab_size = 512;
  cfg.engram_compressed_vocab_size = 512;
  cfg.engram_pad_token_id = 2;
  cfg.bos_token_id = 0;
  cfg.eos_token_id = 1;
  cfg.pad_token_id = 2;
  return cfg;
}

std::string slurp(const fs::path& p) {
  std::ifstream ifs(p, std::ios::binary);
  REQUIRE(ifs.is_open());
  return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

void test_synthetic_multishard_and_oracle() {
  std::cout << "[Test 1] Synthetic multi-shard GGUF (Schema A & B) + tiered store + CPU oracle...\n";
  const fs::path tmp_root = fs::temp_directory_path() / ("ds41_phase2_cpu_" + std::to_string(::getpid()));
  fs::remove_all(tmp_root);
  fs::create_directories(tmp_root);

  std::string err;
  // 1a. Schema A single-engram-layer (supports CPU oracle + GPU backend).
  {
    const fs::path dir_a = tmp_root / "schema_a";
    DeepSeekV41Config cfg_a = make_compact_config(/*multi_engram_layers=*/false);
    GgufPack pack_a;
    ExpectedGgufPackPin pin_a;
    REQUIRE(write_synthetic_deepseek_gguf_pack(dir_a, cfg_a, DeepSeekSyntheticQuantProfile::MrfakenameQ8Mxfp4,
                                               /*num_shards=*/2, 20261125U, &pack_a, &pin_a, &err));
    REQUIRE(pack_a.is_verified_for_reuse());
    REQUIRE(pack_a.shards.size() == 2);
    REQUIRE(pack_a.config.schema_kind == GgufSchemaKind::SchemaA_Engram);

    // Placement plan & fail-closed checks.
    DeepSeekPlacementOptions opts;
    opts.vram_budget_bytes = 256ULL * 1024ULL * 1024ULL;
    opts.kv_workspace_reserve_bytes = 16ULL * 1024ULL * 1024ULL;
    opts.host_ram_budget_bytes = 64ULL * 1024ULL * 1024ULL;
    opts.min_lru_slots = 4;
    DeepSeekTierPlacementPlan plan;
    REQUIRE(build_deepseek_tier_placement_plan(pack_a, opts, true, &plan, &err));
    REQUIRE(plan.feasible);
    REQUIRE(plan.total_expert_triples == 32);
    REQUIRE(plan.host_expert_triples == 32);
    REQUIRE(plan.nvme_expert_triples == 0);

    // Force tight VRAM -> infeasible.
    DeepSeekPlacementOptions tight_vram = opts;
    tight_vram.vram_budget_bytes = 1024ULL;
    REQUIRE(build_deepseek_tier_placement_plan(pack_a, tight_vram, true, &plan, &err));
    REQUIRE(!plan.feasible);

    // Force tight Host RAM -> spills routed experts to NVMe pread/mmap when allowed, or pins early layers in VRAM.
    DeepSeekPlacementOptions spill_opts = opts;
    spill_opts.host_ram_budget_bytes = 1ULL;
    spill_opts.allow_routed_nvme_mmap = false;
    REQUIRE(build_deepseek_tier_placement_plan(pack_a, spill_opts, true, &plan, &err));
    REQUIRE(!plan.feasible);
    spill_opts.allow_routed_nvme_mmap = true;
    REQUIRE(build_deepseek_tier_placement_plan(pack_a, spill_opts, true, &plan, &err));
    REQUIRE(plan.feasible);
    REQUIRE(plan.nvme_expert_triples == 32);

    DeepSeekPlacementOptions pin_opts = opts;
    pin_opts.pin_overflow_layers_in_vram = true;
    pin_opts.host_ram_budget_bytes = plan.layer_experts[0].slot_bytes * 8ULL * 2ULL + 1024ULL;
    REQUIRE(build_deepseek_tier_placement_plan(pack_a, pin_opts, true, &plan, &err));
    REQUIRE(plan.feasible);
    REQUIRE(plan.vram_static_expert_triples == 16);
    REQUIRE(plan.host_expert_triples == 16);
    REQUIRE(plan.nvme_expert_triples == 0);

    // Verify incremental SHA-256 long-buffer fast block loop vs reference short-chunk update.
    {
      std::string payload(5123, '\0');
      for (size_t k = 0; k < payload.size(); ++k) payload[k] = static_cast<char>((k * 131 + 17) & 0xFF);
      IncrementalSha256 s_one, s_chunked;
      s_one.update(payload.data(), payload.size());
      for (size_t pos = 0, step = 13; pos < payload.size(); pos += step, step = (step % 79) + 1) {
        s_chunked.update(payload.data() + pos, std::min(step, payload.size() - pos));
      }
      REQUIRE(s_one.finish() == s_chunked.finish());
    }

    // Host store: HostRegion parallel population vs NVMe pread byte-for-byte parity.
    DeepSeekTieredHostStore store_host, store_nvme;
    opts.host_ram_budget_bytes = plan.layer_experts[0].slot_bytes * 8 * 2 + 1024ULL;  // layers 0..1 in RAM, 2..3 NVMe
    REQUIRE(store_host.init(pack_a, opts, true, &err));
    REQUIRE(store_host.plan().host_expert_triples == 16);
    REQUIRE(store_host.plan().nvme_expert_triples == 16);

    std::vector<uint8_t> h_buf(store_host.plan().host_routed_bytes);
    REQUIRE(store_host.populate_routed_host_buffer(h_buf.data(), h_buf.size(), &err));
    REQUIRE(store_nvme.init(pack_a, spill_opts, true, &err));

    std::vector<uint8_t> slot_a(store_host.plan().vram_lru_slot_bytes);
    std::vector<uint8_t> slot_b(store_nvme.plan().vram_lru_slot_bytes);
    std::vector<uint8_t> slot_c(store_nvme.plan().vram_lru_slot_bytes);
    for (int l = 0; l < 4; ++l) {
      for (int e = 0; e < 8; ++e) {
        bool from_ram_a = false, from_ram_b = false;
        REQUIRE(store_host.fetch_routed_expert_packed(l, e, h_buf.data(), h_buf.size(), slot_a.data(), slot_a.size(), &from_ram_a, &err));
        REQUIRE(store_nvme.fetch_routed_expert_packed(l, e, nullptr, 0, slot_b.data(), slot_b.size(), &from_ram_b, &err));
        REQUIRE(store_nvme.read_routed_expert_packed_from_disk(l, e, slot_c.data(), slot_c.size(), &err));
        REQUIRE(from_ram_a == (l < 2));
        REQUIRE(!from_ram_b);
        REQUIRE(slot_a == slot_b);
        REQUIRE(slot_a == slot_c);
      }
    }

    // Engram mmap gather + masked negative row zeroing + OOB rejection.
    std::vector<int64_t> eg_ids = {0, -1, 15, 359};
    std::vector<uint8_t> eg_raw;
    uint64_t rb = 0, maj = 0, minf = 0;
    GgmlType eg_type = GgmlType::Q8_0;
    REQUIRE(store_host.gather_engram_rows_raw(0, eg_ids, &eg_raw, &rb, &eg_type, &maj, &minf, &err));
    REQUIRE(rb == 68 && eg_type == GgmlType::Q8_0);
    REQUIRE(eg_raw.size() == 4 * rb);
    for (size_t b = 0; b < rb; ++b) REQUIRE(eg_raw[rb + b] == 0U);  // negative ID zeroed
    REQUIRE(store_host.engram_mmap_rss_bytes() > 0);
    store_host.advise_engram_dontneed();

    std::vector<int64_t> oob_ids = {360};
    REQUIRE(!store_host.gather_engram_rows_raw(0, oob_ids, &eg_raw, &rb, &eg_type, &maj, &minf, &err));

    // CPU Oracle FP64 vs warp FP32 sim.
    const std::vector<int32_t> toks = {0, 12, 45, 78, 99, 123, 210, 55};
    const std::vector<uint8_t> mask = {1, 1, 0, 1, 1, 1, 1, 1};
    const std::vector<int32_t> caps = {5, 6, 7};
    std::vector<float> logits_fp64, logits_w32;
    REQUIRE(run_synthetic_full_model_cpu_oracle(pack_a, toks, mask, caps, /*fp32_warp_sim=*/false, 2, &logits_fp64, nullptr, &err));
    REQUIRE(run_synthetic_full_model_cpu_oracle(pack_a, toks, mask, caps, /*fp32_warp_sim=*/true, 2, &logits_w32, nullptr, &err));
    REQUIRE(logits_fp64.size() == caps.size() * 512ULL);
    for (size_t c = 0; c < caps.size(); ++c) {
      auto cmp = compare_logit_distributions(
          std::span<const float>(logits_w32.data() + c * 512ULL, 512ULL),
          std::span<const float>(logits_fp64.data() + c * 512ULL, 512ULL));
      REQUIRE(cmp.passed_cross_engine);
      REQUIRE(cmp.cosine_sim >= 0.99999);
      REQUIRE(cmp.kl_ref_got <= 1e-6);
    }

    // DS41REFv1 atomic write + verified read + tamper detection.
    DeepSeekRefBundle ref_b;
    ref_b.ref_engine = "cpu_oracle";
    ref_b.model_pack_id = "synthetic_a";
    ref_b.weight_manifest_sha256 = pack_a.weight_manifest_sha256;
    ref_b.shard_set_sha256 = pack_a.shard_set_sha256;
    ref_b.tokenizer_sha256 = std::string(64, 'a');
    ref_b.prompts_sha256 = std::string(64, 'b');
    DeepSeekRefPromptRecord rec;
    rec.id = "p01";
    rec.group = "synthetic";
    rec.prompt_token_ids.assign(toks.begin(), toks.begin() + 6);
    rec.decode_token_ids = {toks[6], toks[7]};
    rec.capture_positions = caps;
    rec.vocab_size = 512;
    rec.logits_flat = logits_fp64;
    ref_b.records.push_back(rec);

    const fs::path ref_path = tmp_root / "oracle.ref.bin";
    std::string ref_sha;
    REQUIRE(write_deepseek_ref_file_atomic(ref_b, ref_path, &ref_sha, &err));
    REQUIRE(ref_sha.size() == 64);

    DeepSeekRefBundle loaded_ref;
    REQUIRE(read_deepseek_ref_file_verified(ref_path, ref_sha, &loaded_ref, &err));
    REQUIRE(loaded_ref.records.size() == 1);
    REQUIRE(loaded_ref.records[0].logits_flat == logits_fp64);
    REQUIRE(!read_deepseek_ref_file_verified(ref_path, std::string(64, '0'), &loaded_ref, &err));

    // Corrupt shard 1 -> fail closed on reload & unverified placement check.
    GgufPack unverified = pack_a;
    unverified.verified_pack = false;
    REQUIRE(!build_deepseek_tier_placement_plan(unverified, opts, /*require_verified_pack=*/true, &plan, &err));
    {
      const fs::path sh1 = dir_a / pin_a.shards[1].filename;
      std::fstream cfs(sh1, std::ios::in | std::ios::out | std::ios::binary);
      REQUIRE(cfs.is_open());
      cfs.seekp(-1, std::ios::end);
      char ch = 0;
      cfs.get(ch);
      cfs.seekp(-1, std::ios::end);
      ch ^= 0x55;
      cfs.put(ch);
    }
    GgufPack bad_reload;
    REQUIRE(!load_verified_gguf_pack(pack_a.shards[0].path, pin_a, &bad_reload, &err));
  }

  // 1b. Schema A multi-slot (engram_layers = {1, 3}): store supports both slots, oracle fails closed cleanly.
  {
    const fs::path dir_a2 = tmp_root / "schema_a_multi";
    DeepSeekV41Config cfg_a2 = make_compact_config(/*multi_engram_layers=*/true);
    GgufPack pack_a2;
    ExpectedGgufPackPin pin_a2;
    REQUIRE(write_synthetic_deepseek_gguf_pack(dir_a2, cfg_a2, DeepSeekSyntheticQuantProfile::MrfakenameQ8Mxfp4,
                                               2, 99U, &pack_a2, &pin_a2, &err));
    DeepSeekTieredHostStore store2;
    DeepSeekPlacementOptions opts;
    opts.vram_budget_bytes = 256ULL << 20;
    opts.kv_workspace_reserve_bytes = 16ULL << 20;
    opts.host_ram_budget_bytes = 64ULL << 20;
    opts.min_lru_slots = 4;
    REQUIRE(store2.init(pack_a2, opts, true, &err));
    std::vector<uint8_t> r0, r1;
    uint64_t rb = 0, mj = 0, mn = 0;
    GgmlType tp = GgmlType::F32;
    std::vector<int64_t> ids = {0, 1, 2};
    REQUIRE(store2.gather_engram_rows_raw(0, ids, &r0, &rb, &tp, &mj, &mn, &err));
    REQUIRE(store2.gather_engram_rows_raw(1, ids, &r1, &rb, &tp, &mj, &mn, &err));
    REQUIRE(r0.size() == 3 * rb && r1.size() == 3 * rb && r0 != r1);

    std::vector<float> dummy_logits;
    const std::vector<int32_t> tiny_toks = {0, 1, 2};
    const std::vector<int32_t> tiny_caps = {2};
    REQUIRE(!run_synthetic_full_model_cpu_oracle(pack_a2, tiny_toks, {}, tiny_caps, false, 1, &dummy_logits, nullptr, &err));
  }

  // 1c. Schema B (Mix256gSchemaB: Q6_K/Q5_K/IQ3_S/IQ4_NL, shared per_layer_token_embd) multi-slot oracle.
  {
    const fs::path dir_b = tmp_root / "schema_b";
    DeepSeekV41Config cfg_b = make_compact_config(/*multi_engram_layers=*/true);
    GgufPack pack_b;
    ExpectedGgufPackPin pin_b;
    REQUIRE_OK(write_synthetic_deepseek_gguf_pack(dir_b, cfg_b, DeepSeekSyntheticQuantProfile::Mix256gSchemaB,
                                                  2, 777U, &pack_b, &pin_b, &err), err);
    REQUIRE(pack_b.config.schema_kind == GgufSchemaKind::SchemaB_Ple);

    const std::vector<int32_t> toks = {0, 5, 19, 44, 88, 120};
    const std::vector<int32_t> caps = {4, 5};
    std::vector<float> logits_fp64, logits_w32;
    REQUIRE(run_synthetic_full_model_cpu_oracle(pack_b, toks, {}, caps, false, 2, &logits_fp64, nullptr, &err));
    REQUIRE(run_synthetic_full_model_cpu_oracle(pack_b, toks, {}, caps, true, 2, &logits_w32, nullptr, &err));
    auto cmp = compare_logit_distributions(
        std::span<const float>(logits_w32.data() + 512, 512),
        std::span<const float>(logits_fp64.data() + 512, 512));
    REQUIRE(cmp.passed_cross_engine);
    REQUIRE(cmp.cosine_sim >= 0.99999);
  }

  fs::remove_all(tmp_root);
}

void test_real_parent_gguf_placements_and_pins() {
  std::cout << "[Test 2] Real GGUF header placements + Phase 0 pinned baseline/tokenizer check...\n";
  const fs::path pins_path = fs::path(INGINE_SOURCE_DIR) / ".." / "results" / "deepseek_v41_phase0_pins.json";
  REQUIRE(fs::exists(pins_path));
  const auto pins = nlohmann::json::parse(slurp(pins_path));

  std::string err;
  // Prompts + answers-Q8 SHA-256 verification.
  const fs::path prompts_path =
      ingine::test::expand_home(pins.at("reference_baseline").at("prompts_jsonl").at("path").get<std::string>());
  const std::string prompts_sha = pins.at("reference_baseline").at("prompts_jsonl").at("sha256").get<std::string>();
  const fs::path answers_path =
      ingine::test::expand_home(pins.at("reference_baseline").at("answers_q8_jsonl").at("path").get<std::string>());
  const std::string answers_sha = pins.at("reference_baseline").at("answers_q8_jsonl").at("sha256").get<std::string>();

  if (fs::exists(prompts_path) && fs::exists(answers_path)) {
    std::vector<DeepSeekPromptCase> prompts;
    std::vector<DeepSeekReferenceAnswer> answers;
    REQUIRE(load_verified_prompts_jsonl(prompts_path, prompts_sha, &prompts, &err));
    REQUIRE(load_verified_reference_answers_jsonl(answers_path, answers_sha, &answers, &err));
    REQUIRE(prompts.size() == 30 && answers.size() == 30);
    REQUIRE(!load_verified_prompts_jsonl(prompts_path, std::string(64, 'f'), &prompts, &err));
    REQUIRE(prompts.size() == 30);
    REQUIRE(!load_verified_reference_answers_jsonl(answers_path, std::string(64, 'f'), &answers, &err));
    REQUIRE(answers.size() == 30);

    const fs::path tok_dir = ingine::test::expand_home(pins.at("hf_tokenizer_and_encoding").at("dir").get<std::string>());
    const fs::path tok_path = tok_dir / "tokenizer.json";
    const std::string tok_sha =
        pins.at("hf_tokenizer_and_encoding").at("files").at("tokenizer.json").at("sha256").get<std::string>();
    if (fs::exists(tok_path)) {
      std::string actual_tok_sha;
      REQUIRE(sha256_file(tok_path.string(), &actual_tok_sha, &err));
      REQUIRE(actual_tok_sha == tok_sha);
      DeepSeekTokenizer tok;
      REQUIRE(tok.load_file(tok_path.string(), &err));
      REQUIRE(tok.vocab_size() == 129280);

      for (size_t i = 0; i < prompts.size(); ++i) {
        DeepSeekMessage msg;
        msg.role = "user";
        msg.content = prompts[i].prompt;
        EncodeOptions eo;
        eo.thinking_mode = ThinkingMode::Chat;
        eo.add_default_bos_token = true;
        std::string rendered;
        REQUIRE(encode_messages({msg}, eo, &rendered, &err));
        const std::string expected_fmt =
            std::string("<｜begin▁of▁sentence｜><｜User｜>") + prompts[i].prompt + "<｜Assistant｜></think>";
        REQUIRE(rendered == expected_fmt);
        std::vector<int32_t> ids;
        REQUIRE(tok.encode(rendered, &ids, &err, false));
        const std::string roundtrip_answer_tok_check = tok.decode(ids, false);
        REQUIRE(roundtrip_answer_tok_check == rendered);
        if (i < 5 || static_cast<int64_t>(ids.size()) != answers[i].prompt_tokens) {
          std::cout << "  " << prompts[i].id << " encoded_tokens=" << ids.size()
                    << " answers-Q8.usage.prompt_tokens=" << answers[i].prompt_tokens << "\n";
        }
        REQUIRE(static_cast<int64_t>(ids.size()) == answers[i].prompt_tokens);

        // Also check answers-Q8 content round-trips non-empty through DeepSeekTokenizer.
        std::vector<int32_t> ans_ids;
        REQUIRE(tok.encode(answers[i].content, &ans_ids, &err, false));
        const std::string decoded_ans = tok.decode(ans_ids, true);
        REQUIRE(!ans_ids.empty());
        REQUIRE(decoded_ans == answers[i].content);
      }
      std::cout << "  Verified ALL 30/30 prompts.jsonl chat format + prompt_tokens + answers-Q8.jsonl decode round-trip!\n";
    }
  }

  auto check_real_pack = [&](const char* label, const fs::path& dir) {
    if (!fs::exists(dir)) {
      std::cout << "  [skip missing local dir] " << label << ": " << dir << "\n";
      return;
    }
    GgufPack pack;
    REQUIRE(load_gguf_pack(dir.string(), &pack, &err));
    std::cout << "  [" << label << "] weight_manifest_sha256=" << pack.weight_manifest_sha256 << "\n";
    DeepSeekPlacementOptions opts_fail;
    DeepSeekTierPlacementPlan plan;
    REQUIRE(!build_deepseek_tier_placement_plan(pack, opts_fail, /*require_verified_pack=*/true, &plan, &err));

    struct Sku { const char* name; uint64_t vram_gib; uint64_t host_gib; uint64_t kv_gib; bool pin_vram; };
    const Sku skus[] = {
        {"RTX_PRO_6000_96G", 92, 275, 12, false},
        {"RTX_PRO_6000_96G_212G_RAM_PIN", 92, 212, 12, true},
        {"RTX_PRO_6000_96G_220G_RAM_SPILL", 95, 220, 12, false},
        {"A40_43G_320G_RAM", 43, 320, 8, false},
    };
    for (const auto& sku : skus) {
      DeepSeekPlacementOptions o;
      o.vram_budget_bytes = sku.vram_gib * (1ULL << 30);
      o.host_ram_budget_bytes = sku.host_gib * (1ULL << 30);
      o.kv_workspace_reserve_bytes = sku.kv_gib * (1ULL << 30);
      o.min_lru_slots = 16;
      o.pin_overflow_layers_in_vram = sku.pin_vram;
      REQUIRE(build_deepseek_tier_placement_plan(pack, o, /*require_verified_pack=*/false, &plan, &err));
      std::cout << "  [" << label << " @ " << sku.name << "] feasible=" << (plan.feasible ? "true" : "false")
                << " vram_dense_gb=" << (plan.vram_dense_bytes / 1e9)
                << " vram_static_routed_gb=" << (plan.vram_static_routed_bytes / 1e9)
                << " lru_slots=" << plan.vram_lru_num_slots
                << " slot_mb=" << (plan.vram_lru_slot_bytes / 1e6)
                << " host_routed_gb=" << (plan.host_routed_bytes / 1e9)
                << " nvme_routed_gb=" << (plan.nvme_routed_bytes / 1e9)
                << " nvme_engram_gb=" << (plan.nvme_engram_bytes / 1e9) << "\n";
      REQUIRE(plan.feasible);
      REQUIRE(plan.nvme_engram_bytes > (100ULL << 30));
      if (sku.pin_vram || sku.host_gib >= 275) {
        REQUIRE(plan.nvme_routed_bytes == 0);
      }
    }
  };
  check_real_pack("mrfakename-Q8_0", ingine::test::home_path("dev_genius/models/gguf/dsv41/mrfakename-Q8_0"));
  check_real_pack("Mix-256G", "/mnt/storage/models/Mix-256G");
}

void test_metrics_coverage_and_telemetry() {
  std::cout << "[Test 3] Logit comparison metrics, Gate 2 coverage rules & 18-key telemetry...\n";
  const std::vector<float> ref = {5.0f, 4.9995f, 1.0f, -2.0f};
  {
    auto exact = compare_logit_distributions(ref, ref);
    REQUIRE(exact.passed_strict_bitlock && exact.passed_cross_engine && exact.argmax_exact);
  }
  {
    // Near tie (< 1e-3 margin) flipping argmax MUST fail passed_cross_engine while flagging near_tie_flagged.
    const std::vector<float> got_tie_flip = {4.9994f, 4.9996f, 1.0f, -2.0f};
    auto cmp_flip = compare_logit_distributions(got_tie_flip, ref);
    REQUIRE(!cmp_flip.argmax_exact && cmp_flip.near_tie_flagged && !cmp_flip.passed_cross_engine);

    // Near tie with matching argmax passes and flags near_tie_flagged separately.
    const std::vector<float> got_tie_same = {4.9998f, 4.9994f, 1.0f, -2.0f};
    auto cmp_same = compare_logit_distributions(got_tie_same, ref);
    REQUIRE(cmp_same.argmax_exact && cmp_same.near_tie_flagged && cmp_same.passed_cross_engine);
  }
  {
    // NaN fails closed.
    const std::vector<float> got_nan = {5.0f, std::numeric_limits<float>::quiet_NaN(), 1.0f, -2.0f};
    auto cmp = compare_logit_distributions(got_nan, ref);
    REQUIRE(!cmp.all_finite && !cmp.passed_cross_engine && !cmp.passed_strict_bitlock);
  }
  {
    // KL / max_abs fail.
    const std::vector<float> got_bad = {1.0f, 6.0f, 1.0f, -2.0f};
    auto cmp = compare_logit_distributions(got_bad, ref);
    REQUIRE(!cmp.passed_cross_engine);
  }

  // Gate 2 coverage contract.
  auto make_full_rows = [](double prompt30_m, double csa20k_m) {
    std::vector<DeepSeekGate2RowStatus> out;
    for (const auto& name : deepseek_gate2_required_row_names()) {
      double m = 1.0;
      if (name == "prompt30_greedy_eval") m = prompt30_m;
      else if (name == "csa_candidate_selection_20k") m = csa20k_m;
      out.push_back({name, "pass", true, m, "ok"});
    }
    return out;
  };
  const auto full_rows = make_full_rows(30.0, 20480.0);
  auto q = evaluate_deepseek_gate2_coverage(full_rows, /*diagnostic_mode=*/false, /*model_pins_verified=*/true);
  REQUIRE(q.qualification_passed && q.coverage_status == "complete_qualified");

  // Full qualification MUST reject incomplete prompt30 count (metric == 1) or context < 20480.
  auto bad_p30 = evaluate_deepseek_gate2_coverage(
      make_full_rows(1.0, 20480.0), /*diagnostic_mode=*/false, /*model_pins_verified=*/true);
  REQUIRE(!bad_p30.qualification_passed && bad_p30.coverage_status == "failed");
  auto bad_csa = evaluate_deepseek_gate2_coverage(
      make_full_rows(30.0, 16384.0), /*diagnostic_mode=*/false, /*model_pins_verified=*/true);
  REQUIRE(!bad_csa.qualification_passed && bad_csa.coverage_status == "failed");

  auto d = evaluate_deepseek_gate2_coverage(full_rows, /*diagnostic_mode=*/true, /*model_pins_verified=*/true);
  REQUIRE(!d.qualification_passed && d.all_passed && d.coverage_status == "incomplete_diagnostic");

  // Diagnostic mode with skipped prompt30 row stays incomplete_diagnostic with all_passed=true.
  std::vector<DeepSeekGate2RowStatus> synth_rows = full_rows;
  for (auto& r : synth_rows) {
    if (r.name == "prompt30_greedy_eval") {
      r.status = "skipped_diagnostic";
      r.passed = false;
      r.metric = 0.0;
    }
  }
  auto ds = evaluate_deepseek_gate2_coverage(synth_rows, /*diagnostic_mode=*/true, /*model_pins_verified=*/true);
  REQUIRE(!ds.qualification_passed && ds.all_passed && ds.coverage_status == "incomplete_diagnostic");

  auto up = evaluate_deepseek_gate2_coverage(full_rows, /*diagnostic_mode=*/false, /*model_pins_verified=*/false);
  REQUIRE(!up.qualification_passed && up.coverage_status == "failed");

  // Telemetry 18 keys check.
  DeepSeekPhase2Telemetry t;
  t.csa_candidates_used = true;
  t.shard_digests_verified = true;
  const auto tj = nlohmann::json::parse(telemetry_to_json_string(t));
  const char* kKeys[18] = {
      "ttft_ms", "decode_tok_s", "prefill_tok_s", "peak_vram_bytes", "peak_rss_bytes",
      "engram_mmap_rss_bytes", "engram_page_faults", "lru_hits", "lru_misses", "lru_evictions",
      "pcie_h2d_ms", "pcie_h2d_gb", "nvme_expert_fallbacks", "csa_candidates_used",
      "csa_candidates_avg_kept_tokens", "csa_candidates_max_context", "shard_digests_verified",
      "prefix_checkpoint_bytes",
  };
  REQUIRE(tj.size() == 18);
  for (const char* k : kKeys) REQUIRE(tj.contains(k));
}

void test_engram_smaps_hot_path_and_soft_cap() {
  std::cout << "[Test 4] Engram /proc/self/smaps hot-path avoidance & soft-cap enforcement...\n";
  const fs::path tmp_root = fs::temp_directory_path() / ("ds41_smaps_test_" + std::to_string(::getpid()));
  fs::remove_all(tmp_root);
  fs::create_directories(tmp_root);

  std::string err;
  DeepSeekV41Config cfg = make_compact_config(/*multi_engram_layers=*/true);
  GgufPack pack;
  ExpectedGgufPackPin pin;
  REQUIRE_OK(write_synthetic_deepseek_gguf_pack(tmp_root, cfg, DeepSeekSyntheticQuantProfile::MrfakenameQ8Mxfp4,
                                                /*num_shards=*/2, 20261126U, &pack, &pin, &err),
             err);

  // 4a. Default 1 GiB soft cap: 316 tokens x 2 slots = 632 gathers trigger 0 /proc/self/smaps scans.
  {
    DeepSeekPlacementOptions opts;
    opts.vram_budget_bytes = 256ULL * 1024ULL * 1024ULL;
    opts.kv_workspace_reserve_bytes = 16ULL * 1024ULL * 1024ULL;
    opts.host_ram_budget_bytes = 64ULL * 1024ULL * 1024ULL;
    opts.min_lru_slots = 4;
    opts.engram_rss_soft_cap_bytes = 1ULL * 1024ULL * 1024ULL * 1024ULL;

    DeepSeekTieredHostStore store;
    REQUIRE_OK(store.init(pack, opts, /*require_verified_pack=*/true, &err), err);
    REQUIRE(store.engram_smaps_scan_count() == 0);

    std::vector<uint8_t> raw;
    uint64_t rb = 0, maj = 0, minf = 0;
    GgmlType gt = GgmlType::Q8_0;
    for (int t = 0; t < 316; ++t) {
      for (int s = 0; s < 2; ++s) {
        std::vector<int64_t> ids(8);
        for (int c = 0; c < 8; ++c) ids[static_cast<size_t>(c)] = (t * 17 + s * 31 + c * 7) % 360;
        REQUIRE_OK(store.gather_engram_rows_raw(s, ids, &raw, &rb, &gt, &maj, &minf, &err), err);
      }
    }
    REQUIRE(store.engram_smaps_scan_count() == 0);
    const uint64_t rss = store.engram_mmap_rss_bytes();
    REQUIRE(rss > 0);
    REQUIRE(store.engram_smaps_scan_count() == 1);

    // Move preserves diagnostic scan counter cleanly.
    DeepSeekTieredHostStore moved = std::move(store);
    REQUIRE(moved.engram_smaps_scan_count() == 1);
    REQUIRE(store.engram_smaps_scan_count() == 0);
  }

  // 4b. Tight soft cap (4096 B): upper bound crosses cap, triggers /proc/self/smaps check and advise_engram_dontneed.
  {
    DeepSeekPlacementOptions opts;
    opts.vram_budget_bytes = 256ULL * 1024ULL * 1024ULL;
    opts.kv_workspace_reserve_bytes = 16ULL * 1024ULL * 1024ULL;
    opts.host_ram_budget_bytes = 64ULL * 1024ULL * 1024ULL;
    opts.min_lru_slots = 4;
    opts.engram_rss_soft_cap_bytes = 4096ULL;

    DeepSeekTieredHostStore store;
    REQUIRE_OK(store.init(pack, opts, /*require_verified_pack=*/true, &err), err);

    std::vector<uint8_t> raw;
    uint64_t rb = 0, maj = 0, minf = 0;
    GgmlType gt = GgmlType::Q8_0;
    const std::vector<int64_t> ids = {0, 64, 128, 192, 256, 320, 350, 359};
    REQUIRE_OK(store.gather_engram_rows_raw(0, ids, &raw, &rb, &gt, &maj, &minf, &err), err);
    REQUIRE(store.engram_smaps_scan_count() >= 1);
  }

  // 4c. Disabled soft cap (0): 0 /proc/self/smaps scans during gathers.
  {
    DeepSeekPlacementOptions opts;
    opts.vram_budget_bytes = 256ULL * 1024ULL * 1024ULL;
    opts.kv_workspace_reserve_bytes = 16ULL * 1024ULL * 1024ULL;
    opts.host_ram_budget_bytes = 64ULL * 1024ULL * 1024ULL;
    opts.min_lru_slots = 4;
    opts.engram_rss_soft_cap_bytes = 0ULL;

    DeepSeekTieredHostStore store;
    REQUIRE_OK(store.init(pack, opts, /*require_verified_pack=*/true, &err), err);

    std::vector<uint8_t> raw;
    uint64_t rb = 0, maj = 0, minf = 0;
    GgmlType gt = GgmlType::Q8_0;
    const std::vector<int64_t> ids = {0, 10, 20, 30, 40, 50, 60, 70};
    REQUIRE_OK(store.gather_engram_rows_raw(0, ids, &raw, &rb, &gt, &maj, &minf, &err), err);
    REQUIRE(store.engram_smaps_scan_count() == 0);
  }

  fs::remove_all(tmp_root);
}

}  // namespace

int main() {
  test_synthetic_multishard_and_oracle();
  test_real_parent_gguf_placements_and_pins();
  test_metrics_coverage_and_telemetry();
  test_engram_smaps_hot_path_and_soft_cap();
  std::cout << "[PASS] deepseek_phase2_cpu_prep all assertions passed!\n";
  return 0;
}
