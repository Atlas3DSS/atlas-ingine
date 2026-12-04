// End-to-end CUDA GPU tests for DeepSeek-V4.1-Flash ([G1]-[G4]):
//   - [G1] Sharded HF Safetensors (both NvidiaNvfp4Mxfp4Engram and BaseFp8Mxfp4) GPU forward pass
//          vs independent CPU FP64 oracle (exact argmax + cos >= 0.9999 + max_abs <= 0.05).
//   - [G2] ThermalKvMulti Tier-0 VRAM Q4_0 + Host RAM + Tier-3 CRC32C NVMe spill compaction &
//          query-tail causal rehydration while preserving CSA window_kv_cache + comp_partial_* exact.
//   - [G3] B=4 multi-slot DeepSeekGpuSession pool + chunked-prefill SRPT interleaving + batched decode
//          exact token-for-token parity vs B=1 reference + live ingine::engine::Scheduler(loop_batched) test.
//   - [G4] DeepSeekTcGemmContext cuBLASLt dense + grouped MXFP4/NVFP4 MoE TC GEMM parity vs exact warp GEMV.

#include "deepseek/deepseek_test.h"
#include "engine/scheduler.h"
#include "model/deepseek/cuda_ops.h"
#include "model/deepseek/cuda_tc_gemm.h"
#include "model/deepseek/gpu_backend.h"
#include "model/deepseek/phase2_eval.h"
#include "model/deepseek/safetensors_reader.h"
#include "model/deepseek/scalar_ops.h"
#include "model/deepseek/tiered_weights.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace ds = ingine::model::deepseek;
using ingine::model::deepseek::test::Checker;

namespace {

ds::DeepSeekV41Config make_tiny_gpu_config() {
  ds::DeepSeekV41Config cfg = ds::DeepSeekV41Config::default_base();
  cfg.schema_kind = ds::GgufSchemaKind::SchemaA_Engram;
  cfg.vocab_size = 128;
  cfg.hidden_size = 64;
  cfg.moe_intermediate_size = 64;
  cfg.num_hidden_layers = 4;
  cfg.num_attention_heads = 4;
  cfg.num_key_value_heads = 1;
  cfg.head_dim = 64;
  cfg.qk_rope_head_dim = 16;
  cfg.q_lora_rank = 32;
  cfg.o_lora_rank = 32;
  cfg.o_groups = 2;
  cfg.n_routed_experts = 6;
  cfg.n_shared_experts = 1;
  cfg.num_experts_per_tok = 2;
  cfg.sliding_window = 8;
  cfg.compress_ratios = {0, 0, 2, 1};
  cfg.kv_source_layer_ids = {2, 3};
  cfg.index_source_layer_ids = {2, 3};
  cfg.index_n_heads = 2;
  cfg.index_head_dim = 32;
  cfg.index_topk = 16;
  cfg.candidate_source_layer_id = 2;
  cfg.candidate_topk_blocks = 8;
  cfg.candidate_block_size = 2;
  cfg.hc_mult = 4;
  cfg.engram_layer_ids = {1};
  cfg.engram_num_embeddings = {256ULL};
  cfg.engram_max_ngram_size = 3;
  cfg.engram_vocab_size = 32;
  cfg.engram_n_heads = 2;
  cfg.engram_head_dim = 32;
  cfg.engram_pad_token_id = 2;
  cfg.engram_compressed_vocab_size = 128;
  return cfg;
}

ds::DeepSeekGpuRuntimeConfig make_base_gpu_cfg(int max_ctx, int prefill_chunk) {
  ds::DeepSeekGpuRuntimeConfig gc;
  gc.device_id = 0;
  gc.max_ctx = max_ctx;
  gc.prefill_chunk = prefill_chunk;
  gc.pin_host_region = false;
  gc.require_verified_pack = true;
  gc.enable_tc_gemm = true;
  gc.placement.vram_budget_bytes = 2ULL << 30;
  gc.placement.host_ram_budget_bytes = 2ULL << 30;
  gc.placement.kv_workspace_reserve_bytes = 256ULL << 20;
  gc.placement.min_lru_slots = 8;
  return gc;
}

void test_g1_gpu_safetensors_vs_fp64_oracle(Checker& ck,
                                            const std::filesystem::path& tmp_root,
                                            ds::GgufPack* out_nvfp4_pack) {
  const auto cfg = make_tiny_gpu_config();
  const std::vector<std::pair<ds::DeepSeekSyntheticSafetensorsProfile, std::string>> profiles = {
      {ds::DeepSeekSyntheticSafetensorsProfile::NvidiaNvfp4Mxfp4Engram, "nvfp4_mxfp4_engram"},
      {ds::DeepSeekSyntheticSafetensorsProfile::BaseFp8Mxfp4, "base_fp8_mxfp4_fp8_engram"},
  };

  const std::vector<int32_t> tokens = {1, 9, 17, 25, 33, 41, 49, 57, 65, 73};
  const std::vector<int32_t> captures = {3, 9};

  for (size_t pi = 0; pi < profiles.size(); ++pi) {
    const auto dir = tmp_root / ("st_" + profiles[pi].second);
    ds::GgufPack pack;
    std::string err;
    ck.expect(ds::write_synthetic_deepseek_safetensors_pack(
                  dir, cfg, profiles[pi].first, /*num_shards=*/3, 21060U + static_cast<uint32_t>(pi), &pack, &err),
              "[G1] write synthetic safetensors " + profiles[pi].second + ": " + err);
    if (pi == 0 && out_nvfp4_pack) *out_nvfp4_pack = pack;

    std::vector<float> ref_logits, ref_col;
    ck.expect(ds::run_synthetic_full_model_cpu_oracle(
                  pack, tokens, {}, captures, /*fp32_warp_sim=*/false, /*num_threads=*/2,
                  &ref_logits, &ref_col, &err),
              "[G1] CPU FP64 oracle on " + profiles[pi].second + ": " + err);

    ingine::model::RuntimeOptions rt;
    rt.max_ctx = 64;
    rt.prefill_chunk = 8;
    rt.max_batch = 1;
    rt.vision = false;
    rt.audio = false;
    rt.strict_dense = true;
    auto gpu_cfg = make_base_gpu_cfg(64, 8);
    // Exercise HostRegion on pi==0 and direct NVMe/disk streaming on pi==1 so both routed paths are verified.
    if (pi == 1) gpu_cfg.placement.host_ram_budget_bytes = 0;
    ds::DeepSeekGpuBackend backend(pack, rt, {}, gpu_cfg);

    std::vector<std::vector<float>> gpu_caps;
    backend.evaluate_teacher_forced(
        tokens, captures, /*use_prefix_cache=*/false,
        [&](const ingine::model::LogitStep& step) {
          gpu_caps.emplace_back(step.logits.begin(), step.logits.end());
        });

    ck.expect(gpu_caps.size() == captures.size(), "[G1] captured all positions on " + profiles[pi].second);
    for (size_t c = 0; c < gpu_caps.size(); ++c) {
      std::span<const float> ref_sp(ref_logits.data() + c * static_cast<size_t>(cfg.vocab_size),
                                    static_cast<size_t>(cfg.vocab_size));
      const auto cmp = ds::compare_logit_distributions(gpu_caps[c], ref_sp);
      ck.expect(cmp.all_finite && cmp.argmax_exact && cmp.cosine_sim >= 0.9999 && cmp.max_abs <= 0.05,
                "[G1] GPU vs FP64 oracle " + profiles[pi].second + " cap=" + std::to_string(captures[c]) +
                    " argmax=" + std::to_string(cmp.got_argmax) + "/" + std::to_string(cmp.ref_argmax) +
                    " cos=" + std::to_string(cmp.cosine_sim) + " max_abs=" + std::to_string(cmp.max_abs));
    }
    const auto tc_st = backend.tc_gemm_stats();
    ck.expect(tc_st.dense_tc_calls > 0, "[G1+G4] cuBLASLt dense TC GEMM executed during safetensors prefill");
  }
}

void test_g2_gpu_thermal_kv_vram_host_nvme(Checker& ck,
                                           const std::filesystem::path& tmp_root,
                                           const ds::GgufPack& pack) {
  const auto spill_path = tmp_root / "ds2106_thermal_nvme_spill.bin";
  ingine::model::RuntimeOptions rt;
  rt.max_ctx = 32;
  rt.prefill_chunk = 8;
  rt.max_batch = 1;
  rt.vision = false;
  rt.audio = false;
  rt.strict_dense = false;
  rt.elastic_vram_max_tokens = 24;
  rt.elastic_vram_target_tokens = 14;
  rt.elastic_nvme_spill_file = spill_path;
  rt.elastic_q_tail_tokens = 6;

  auto gpu_cfg = make_base_gpu_cfg(32, 8);
  gpu_cfg.thermal.enabled = true;
  gpu_cfg.thermal.vram_max_tokens = 24;
  gpu_cfg.thermal.vram_target_tokens = 14;
  gpu_cfg.thermal.elastic_max_ctx = 256;
  gpu_cfg.thermal.n_sinks = 4;
  gpu_cfg.thermal.micro_page_tokens = 4;
  gpu_cfg.thermal.sub_block_tokens = 2;
  gpu_cfg.thermal.q_tail_tokens = 6;
  gpu_cfg.thermal.rehydrate_top_k = 2;
  // Exercise RuntimeOptions --ram-q4-cap-gib 0 + --nvme-spill-file ([A1]) and host prefix cache guard ([B4]).
  rt.prefix_cache = true;
  rt.park_host_mb = 16;
  rt.elastic_ram_q4_cap_gib = 0;
  rt.elastic_nvme_spill_file = spill_path;
  // Tight Tier-0 VRAM cap (fits first 1-2 Q4_0 pages) + 0 Host RAM cap -> forces Tier-0 VRAM AND Tier-3 NVMe spill.
  gpu_cfg.thermal.vram_cold_budget_bytes = 2048ULL;
  gpu_cfg.thermal.ram_q4_cap_bytes = 64ULL << 30;  // Must be overridden to 0 by rt.elastic_ram_q4_cap_gib == 0!

  ds::DeepSeekGpuBackend backend(pack, rt, {}, gpu_cfg);
  ck.expect(backend.elastic_kv_enabled(), "[G2] elastic_kv_enabled() == true");
  ck.expect(backend.dense_max_model_len() == 24, "[G2] dense_max_model_len() == 24");
  ck.expect(backend.max_model_len() >= 256, "[G2] max_model_len() extended to elastic ceiling >= 256");

  // 48-token prompt exceeds both vram_max_tokens (24) and physical max_ctx (32).
  // Generating 12 decode tokens also triggers post-rehydration re-compaction.
  std::vector<int32_t> long_prompt(48);
  for (int i = 0; i < 48; ++i) long_prompt[static_cast<size_t>(i)] = (i * 7 + 3) % 120 + 1;

  ingine::model::Sampling samp;
  samp.temperature = 0.0f;
  std::vector<int32_t> out_toks;
  const auto st = backend.generate(
      long_prompt, /*max_new_tokens=*/12, samp, {},
      [&](std::span<const int32_t> toks) {
        out_toks.insert(out_toks.end(), toks.begin(), toks.end());
        return true;
      });
  ck.expect(st.generated_tokens == 12 && out_toks.size() == 12U,
            "[G2] generated 12 tokens past physical max_ctx=32 via ThermalKvMulti (got " +
                std::to_string(out_toks.size()) + ")");
  for (int32_t tid : out_toks) {
    ck.expect(tid >= 0 && tid < pack.config.vocab_size, "[G2] generated token in vocab range");
  }

  const auto ts = backend.thermal_stats();
  ck.expect(ts.compactions >= 3, "[G2] Thermal KV compactions + re-compaction fired (" + std::to_string(ts.compactions) + ")");
  ck.expect(ts.pages_parked >= 2, "[G2] Thermal KV pages parked (" + std::to_string(ts.pages_parked) + ")");
  ck.expect(ts.pages_rehydrated >= 1,
            "[G2] Thermal KV query-tail CRC32C rehydration fired (" + std::to_string(ts.pages_rehydrated) + ")");
  ck.expect(ts.last_indexer_comp_len > 0 && ts.last_indexer_comp_vis == ts.last_indexer_comp_len,
            "[G2] Lightning Indexer causal visibility covers all active + rehydrated + newly appended slots (" +
                std::to_string(ts.last_indexer_comp_vis) + "/" + std::to_string(ts.last_indexer_comp_len) + ")");
  ck.expect(ts.vram_uploads >= 1,
            "[G2] Tier-0 VRAM Q4_0 cold backing used (uploads=" + std::to_string(ts.vram_uploads) + ")");
  ck.expect(ts.nvme_writes >= 1,
            "[G2] Tier-3 NVMe spill file honored --ram-q4-cap-gib 0 (writes=" + std::to_string(ts.nvme_writes) +
                ", reads=" + std::to_string(ts.nvme_reads) + ")");

  // [B4] Fail-closed checkpoint / prefix-restore / truncate on compacted Thermal KV session.
  ck.expect(backend.save_session_checkpoint(0) == 0U,
            "[G2] save_session_checkpoint fails closed (returns 0) when Thermal KV is compacted");
  auto* sess0 = dynamic_cast<ds::DeepSeekGpuSession*>(backend.acquire_session(0));
  ck.expect(sess0 != nullptr && sess0->restorable_prefix_len(24) == 0U,
            "[G2] restorable_prefix_len returns 0 when Thermal KV is compacted");
  bool trunc_threw = false;
  try {
    if (sess0) sess0->truncate(16);
  } catch (const std::logic_error&) {
    trunc_threw = true;
  }
  ck.expect(trunc_threw, "[G2] truncate() throws std::logic_error when Thermal KV is compacted");
  if (sess0) backend.release_session(0);

  // [B4] Second turn with prefix_cache=true must reset cleanly and not restore corrupt parked Thermal KV.
  std::vector<int32_t> out2;
  const auto st2 = backend.generate(
      long_prompt, /*max_new_tokens=*/4, samp, {},
      [&](std::span<const int32_t> toks) {
        out2.insert(out2.end(), toks.begin(), toks.end());
        return true;
      });
  ck.expect(st2.generated_tokens == 4 && out2.size() == 4U,
            "[G2] follow-up generate() with prefix_cache=true succeeds cleanly without corrupting Thermal KV");

  // [A2] Resetting session frees NVMe spill pages and reclaims nvme_cursor to 0.
  backend.reset_session();
  const auto ts_after_reset = backend.thermal_stats();
  ck.expect(ts_after_reset.nvme_spill_bytes == 0ULL && ts_after_reset.nvme_spill_cursor_bytes == 0ULL,
            "[G2] NVMe spill cursor reclaimed to 0 after reset_session()");
}

void test_g3_gpu_multislot_b4_srpt_and_scheduler(Checker& ck, const ds::GgufPack& pack) {
  ingine::model::RuntimeOptions rt;
  rt.max_ctx = 64;
  rt.prefill_chunk = 4;
  rt.max_batch = 4;
  rt.park_host_mb = 32;
  rt.prefix_cache = true;
  rt.vision = false;
  rt.audio = false;
  rt.strict_dense = true;
  auto gpu_cfg = make_base_gpu_cfg(64, 4);
  ds::DeepSeekGpuBackend backend(pack, rt, {}, gpu_cfg);

  ck.expect(backend.max_batch_size() == 4, "[G3] max_batch_size() == 4");
  ck.expect(backend.supports_chunked_prefill(), "[G3] supports_chunked_prefill() == true");

  // 4 distinct prompts with different lengths (testing SRPT ordering + batch invariance!).
  const std::vector<std::vector<int32_t>> prompts = {
      {1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45},  // len 12 (long)
      {1, 5, 9, 13, 2, 6},                             // len 6  (short)
      {3, 8, 15, 22, 31, 40, 51, 62, 73},              // len 9  (medium)
      {7, 14, 21, 28},                                 // len 4  (shortest)
  };
  constexpr int kGen = 5;
  ingine::model::Sampling greedy;
  greedy.temperature = 0.0f;

  // 1. Collect exact B=1 reference trajectories (with prefix cache bypassed for ground truth).
  std::vector<std::vector<int32_t>> ref_outs(4);
  for (size_t i = 0; i < 4; ++i) {
    ingine::model::Prompt p;
    p.ids = prompts[i];
    p.bypass_prefix_cache = true;
    backend.generate(p, kGen, greedy, {}, [&](std::span<const int32_t> t) {
      ref_outs[i].insert(ref_outs[i].end(), t.begin(), t.end());
      return true;
    });
    ck.expect(ref_outs[i].size() == static_cast<size_t>(kGen), "[G3] B=1 reference len OK for prompt " + std::to_string(i));
  }

  // 2. Manual B=4 chunked-prefill SRPT + batched step_slots parity check.
  backend.reset_session();
  backend.reset_tc_gemm_stats();
  std::vector<int> slots(4, -1);
  for (size_t i = 0; i < 4; ++i) {
    ingine::model::Prompt p;
    p.ids = prompts[i];
    p.cache_namespace = "tenant_" + std::to_string(i);
    slots[i] = backend.begin_slot_prefill(p, kGen, greedy);
    ck.expect(slots[i] >= 0, "[G3] admitted concurrent slot " + std::to_string(i));
  }
  // Verify 5th slot cannot be admitted while all 4 slots are busy!
  ck.expect(!backend.can_admit_slot(4, 4), "[G3] can_admit_slot() false when all 4 slots are busy");

  // SRPT prefill loop: always pick shortest remaining prefill slot.
  std::vector<std::vector<int32_t>> b4_outs(4);
  std::vector<bool> done_pf(4, false);
  std::vector<size_t> pf_finish_order;
  while (pf_finish_order.size() < 4) {
    size_t best = 99;
    int best_rem = 1 << 30;
    for (size_t i = 0; i < 4; ++i) {
      if (done_pf[i]) continue;
      const int rem = backend.slot_prefill_remaining_tokens(slots[i]);
      if (rem < best_rem) {
        best_rem = rem;
        best = i;
      }
    }
    int32_t tok0 = 0;
    ingine::model::GenerateStats st;
    if (backend.step_slot_prefill(slots[best], tok0, st)) {
      done_pf[best] = true;
      b4_outs[best].push_back(tok0);
      pf_finish_order.push_back(best);
    }
  }
  ck.expect(pf_finish_order[0] == 3 && pf_finish_order[1] == 1 && pf_finish_order[2] == 2 && pf_finish_order[3] == 0,
            "[G3] SRPT prefill finished strictly shortest-first (3 -> 1 -> 2 -> 0)");

  // Batched B=4 decode steps!
  for (int step = 1; step < kGen; ++step) {
    std::vector<ingine::model::BatchSlotStep> in_steps(4);
    for (size_t i = 0; i < 4; ++i) {
      in_steps[i] = {slots[i], b4_outs[i].back()};
    }
    std::vector<int32_t> next_toks(4, -1);
    backend.step_slots(in_steps, next_toks);
    for (size_t i = 0; i < 4; ++i) b4_outs[i].push_back(next_toks[i]);
  }
  for (int s : slots) backend.release_slot(s);

  bool any_nonzero_tok = false;
  bool any_distinct_traj = false;
  for (size_t i = 0; i < 4; ++i) {
    for (int32_t tok : ref_outs[i]) {
      if (tok != 0) any_nonzero_tok = true;
    }
    if (i > 0 && ref_outs[i] != ref_outs[0]) any_distinct_traj = true;
    ck.expect(b4_outs[i] == ref_outs[i],
              "[G3] B=4 batched decode matches B=1 reference 100% token-for-token on slot " + std::to_string(i));
  }
  ck.expect(any_nonzero_tok && any_distinct_traj,
            "[G3] non-degenerate trajectories across the 4 distinct prompts");
  const auto tc_st = backend.tc_gemm_stats();
  ck.expect(tc_st.dense_tc_calls > 0, "[G3+G4] B=4 decode triggered cuBLASLt dense TC GEMMs");
  ck.expect(tc_st.moe_grouped_tc_calls > 0, "[G3+G4] B=4 decode triggered grouped MoE TC GEMMs");

  // 3. End-to-end production ingine::engine::Scheduler (PR #124 loop_batched + SRPT) test!
  backend.reset_session();
  ingine::engine::Scheduler sched(backend, /*stop_ids=*/{}, /*max_queue=*/8);
  std::vector<std::shared_ptr<ingine::engine::Job>> jobs;
  for (size_t i = 0; i < 4; ++i) {
    auto j = std::make_shared<ingine::engine::Job>(
        prompts[i], kGen, greedy, std::vector<ingine::model::PromptImage>{},
        /*root_prefix_tokens=*/0, "sched_tenant_" + std::to_string(i), /*bypass=*/false);
    ck.expect(sched.submit(j), "[G3] Scheduler::submit accepted job " + std::to_string(i));
    jobs.push_back(std::move(j));
  }
  for (size_t i = 0; i < 4; ++i) {
    std::vector<int32_t> got;
    bool finished = false;
    std::string fail_msg;
    for (int iter = 0; iter < 600 && !finished; ++iter) {
      const auto batch = jobs[i]->take(std::chrono::milliseconds(50));
      got.insert(got.end(), batch.tokens.begin(), batch.tokens.end());
      if (batch.failure.has_value()) fail_msg = *batch.failure;
      if (batch.end) finished = true;
    }
    ck.expect(finished && fail_msg.empty() && got == ref_outs[i],
              "[G3] Production Scheduler(loop_batched) job " + std::to_string(i) +
                  " matched B=1 exact trajectory (err=" + fail_msg + ")");
  }
  sched.close();
}

void test_g4_tc_gemm_direct_parity(Checker& ck) {
  ds::DeepSeekTcGemmContext tc;
  std::string err;
  ck.expect(tc.init(0, 8ULL << 20, 16ULL << 20, &err), "[G4] DeepSeekTcGemmContext::init: " + err);

  const int K = 128;
  const int N = 96;
  const std::vector<int> ms = {1, 4, 16, 64};

  // Build deterministic HF_NVFP4_G16, MXFP4, and HF_FP8_E4M3_UE8M0 matrices.
  std::vector<uint8_t> nv_raw(static_cast<size_t>(ds::compute_tensor_bytes(ds::GgmlType::HF_NVFP4_G16, {K, N})));
  std::vector<uint8_t> mx_raw(static_cast<size_t>(ds::compute_tensor_bytes(ds::GgmlType::MXFP4, {K, N})));
  std::vector<uint8_t> fp8_raw(static_cast<size_t>(ds::compute_tensor_bytes(ds::GgmlType::HF_FP8_E4M3_UE8M0, {K, N})));
  const uint64_t nv_rb = ds::compute_tensor_bytes(ds::GgmlType::HF_NVFP4_G16, {K});
  const uint64_t mx_rb = ds::compute_tensor_bytes(ds::GgmlType::MXFP4, {K});
  const uint64_t fp8_rb = ds::compute_tensor_bytes(ds::GgmlType::HF_FP8_E4M3_UE8M0, {K});

  uint64_t rng = 0xCAFEBABE2106ULL;
  auto next_u8 = [&]() -> uint8_t {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<uint8_t>(rng >> 56U);
  };
  for (int r = 0; r < N; ++r) {
    std::vector<uint8_t> qs(K / 2), nv_sc(K / 16), mx_sc(K / 32), f8(K);
    for (auto& b : qs) b = next_u8();
    for (auto& s : nv_sc) s = ds::encode_fp8_e4m3fn(0.25f + 0.125f * static_cast<float>(next_u8() % 6));
    for (auto& s : mx_sc) s = static_cast<uint8_t>(122 + (next_u8() % 5));
    for (auto& b : f8) {
      uint8_t v = next_u8();
      if ((v & 0x7FU) == 0x7FU) v = 0x7EU;
      b = v;
    }
    ds::pack_hf_nvfp4_g16_row_to_ggml(qs.data(), nv_sc.data(), 0.03125f, K, nv_raw.data() + r * nv_rb);
    ds::pack_hf_mxfp4_row_to_ggml(qs.data(), mx_sc.data(), K, mx_raw.data() + r * mx_rb);
    ds::pack_hf_fp8_row_to_ggml(f8.data(), mx_sc.data(), K, fp8_raw.data() + r * fp8_rb);
  }

  const std::vector<std::tuple<ds::GgmlType, const std::vector<uint8_t>*, std::string>> mats = {
      {ds::GgmlType::HF_NVFP4_G16, &nv_raw, "HF_NVFP4_G16"},
      {ds::GgmlType::MXFP4, &mx_raw, "MXFP4"},
      {ds::GgmlType::HF_FP8_E4M3_UE8M0, &fp8_raw, "HF_FP8_E4M3_UE8M0"},
  };

  for (const auto& [gt, vec, label] : mats) {
    ingine::DeviceBuffer d_w(vec->size());
    d_w.copy_from_host(vec->data(), vec->size());
    for (int m : ms) {
      std::vector<float> h_x(static_cast<size_t>(m) * K);
      for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = static_cast<float>(static_cast<int>(i % 19) - 9) * 0.07f;
      ingine::DeviceBuffer d_x(h_x.size() * sizeof(float));
      d_x.copy_from_host(h_x.data(), d_x.bytes);
      ingine::DeviceBuffer d_y_tc(static_cast<size_t>(m) * N * sizeof(float));
      ingine::DeviceBuffer d_y_ref(static_cast<size_t>(m) * N * sizeof(float));

      ck.expect(tc.launch_tc_linear_f32(gt, d_w.p, static_cast<const float*>(d_x.p), m, N, K,
                                        static_cast<float*>(d_y_tc.p), nullptr) == cudaSuccess,
                "[G4] launch_tc_linear_f32 " + label + " m=" + std::to_string(m));
      ck.expect(ds::launch_ggml_linear_f32(gt, d_w.p, static_cast<const float*>(d_x.p), m, N, K,
                                           static_cast<float*>(d_y_ref.p), nullptr) == cudaSuccess,
                "[G4] launch_ggml_linear_f32 " + label + " m=" + std::to_string(m));
      cudaDeviceSynchronize();

      std::vector<float> y_tc(static_cast<size_t>(m) * N), y_ref(static_cast<size_t>(m) * N);
      d_y_tc.copy_to_host(y_tc.data(), d_y_tc.bytes);
      d_y_ref.copy_to_host(y_ref.data(), d_y_ref.bytes);
      float max_abs = 0.0f;
      float max_ref = 0.0f;
      for (size_t i = 0; i < y_tc.size(); ++i) {
        max_abs = std::max(max_abs, std::fabs(y_tc[i] - y_ref[i]));
        max_ref = std::max(max_ref, std::fabs(y_ref[i]));
      }
      const float tol = tc.uses_bf16_tc() ? (2e-2f + 1e-2f * max_ref) : (1e-4f + 5e-6f * max_ref);
      ck.expect(max_abs <= tol,
                "[G4] TC vs GEMV parity " + label + " m=" + std::to_string(m) +
                    " max_abs=" + std::to_string(max_abs) + " max_ref=" + std::to_string(max_ref));
    }
  }
  const auto st = tc.stats();
  ck.expect(st.dense_tc_calls >= 9 && st.dense_gemv_fallbacks >= 3,
            "[G4] verified TC dispatch for m>=2 and GEMV dispatch for m=1");

  // [B7] Multi-tile alignment regression: odd raw quotient (13000 / (128 * 4) = 25) must align down to 16
  // so every tile output pointer d_out + r0 stays 16-element aligned with zero cuBLASLt GEMV fallbacks.
  ds::DeepSeekTcGemmContext tc_tiled;
  std::string tiled_err;
  ck.expect(tc_tiled.init(0, 1ULL << 20, /*w_tile_bytes=*/13000ULL, &tiled_err),
            "[G4] DeepSeekTcGemmContext small odd-quotient tile init: " + tiled_err);
  {
    const int m_t = 4;
    std::vector<float> h_x(static_cast<size_t>(m_t) * K);
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = static_cast<float>(static_cast<int>(i % 13) - 6) * 0.05f;
    ingine::DeviceBuffer d_w(nv_raw.size());
    d_w.copy_from_host(nv_raw.data(), nv_raw.size());
    ingine::DeviceBuffer d_x(h_x.size() * sizeof(float));
    d_x.copy_from_host(h_x.data(), d_x.bytes);
    ingine::DeviceBuffer d_y_tc(static_cast<size_t>(m_t) * N * sizeof(float));
    ingine::DeviceBuffer d_y_ref(static_cast<size_t>(m_t) * N * sizeof(float));
    ck.expect(tc_tiled.launch_tc_linear_f32(ds::GgmlType::HF_NVFP4_G16, d_w.p,
                                            static_cast<const float*>(d_x.p), m_t, N, K,
                                            static_cast<float*>(d_y_tc.p), nullptr) == cudaSuccess,
              "[G4] multi-tile aligned launch_tc_linear_f32 succeeds");
    ck.expect(ds::launch_ggml_linear_f32(ds::GgmlType::HF_NVFP4_G16, d_w.p,
                                         static_cast<const float*>(d_x.p), m_t, N, K,
                                         static_cast<float*>(d_y_ref.p), nullptr) == cudaSuccess,
              "[G4] multi-tile reference GEMV succeeds");
    cudaDeviceSynchronize();
    std::vector<float> y_tc(static_cast<size_t>(m_t) * N), y_ref(static_cast<size_t>(m_t) * N);
    d_y_tc.copy_to_host(y_tc.data(), d_y_tc.bytes);
    d_y_ref.copy_to_host(y_ref.data(), d_y_ref.bytes);
    float max_abs = 0.0f, max_ref = 0.0f;
    for (size_t i = 0; i < y_tc.size(); ++i) {
      max_abs = std::max(max_abs, std::fabs(y_tc[i] - y_ref[i]));
      max_ref = std::max(max_ref, std::fabs(y_ref[i]));
    }
    const float tol = tc_tiled.uses_bf16_tc() ? (2e-2f + 1e-2f * max_ref) : (1e-4f + 5e-6f * max_ref);
  const auto tst = tc_tiled.stats();
  ck.expect(tst.dense_tc_calls == 1 && tst.dense_gemv_fallbacks == 0 && max_abs <= tol,
            "[G4] multi-tile aligned cuBLASLt ran without GEMV fallback (max_abs=" + std::to_string(max_abs) + ")");
  }
}

void test_g5_register_fail_fast_and_runtime_identity(Checker& ck, const std::filesystem::path& tmp_root) {
  const auto st_dir = tmp_root / "st_nvfp4_mxfp4_engram";
  ds::register_deepseek_cuda_backend();

  // Passing neither --deep-pins-json nor --deep-allow-unverified must fail fast on Safetensors directories
  // (matching glm5-cuda) instead of silently hashing shards.
  ingine::model::RuntimeOptions rt;
  rt.model_dir = st_dir;
  rt.max_ctx = 64;
  rt.prefill_chunk = 8;
  rt.deep_vram_budget_bytes = 2ULL << 30;
  rt.deep_host_ram_budget_bytes = 2ULL << 30;
  rt.deep_kv_reserve_bytes = 256ULL << 20;
  rt.deep_lru_min_slots = 8;
  rt.deep_allow_unverified = false;
  rt.deep_pins_json.clear();

  bool threw_fail_fast = false;
  std::string caught_msg;
  try {
    auto be = ingine::model::BackendRegistry::instance().create(ingine::model::ModelFamily::DeepSeekV4, rt);
    (void)be;
  } catch (const std::invalid_argument& e) {
    caught_msg = e.what();
    threw_fail_fast = (caught_msg.find("--deep-pins-json") != std::string::npos) &&
                      (caught_msg.find("--deep-allow-unverified") != std::string::npos);
  }
  ck.expect(threw_fail_fast,
            "[G5] deepseek-v41-cuda fails fast when neither --deep-pins-json nor --deep-allow-unverified is set (msg=" +
                caught_msg + ")");

  // Explicit --deep-allow-unverified loads cleanly and exposes CUDA runtime identity for /health.
  rt.deep_allow_unverified = true;
  auto be = ingine::model::BackendRegistry::instance().create(ingine::model::ModelFamily::DeepSeekV4, rt);
  ck.expect(be != nullptr, "[G5] deepseek-v41-cuda constructs with explicit --deep-allow-unverified");
  if (be) {
    ck.expect(be->backend_name() == "cuda",
              "[G5] DeepSeekGpuBackend::backend_name() == cuda (got '" + be->backend_name() + "')");
    ck.expect(be->device_arch().rfind("sm_", 0) == 0,
              "[G5] DeepSeekGpuBackend::device_arch() starts with sm_ (got '" + be->device_arch() + "')");
  }
}

}  // namespace

int main() {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    std::printf("deepseek_2106_agentx_gpu: no CUDA GPU available (skip)\n");
    return 77;
  }
  Checker ck;
  const auto tmp_root = std::filesystem::temp_directory_path() / "ds2106_gpu_agentx_test";
  std::error_code ec;
  std::filesystem::remove_all(tmp_root, ec);
  std::filesystem::create_directories(tmp_root, ec);

  ds::GgufPack nvfp4_pack;
  test_g1_gpu_safetensors_vs_fp64_oracle(ck, tmp_root, &nvfp4_pack);
  test_g2_gpu_thermal_kv_vram_host_nvme(ck, tmp_root, nvfp4_pack);
  test_g3_gpu_multislot_b4_srpt_and_scheduler(ck, nvfp4_pack);
  test_g4_tc_gemm_direct_parity(ck);
  test_g5_register_fail_fast_and_runtime_identity(ck, tmp_root);

  std::filesystem::remove_all(tmp_root, ec);
  return ck.finish("deepseek_2106_agentx_gpu");
}
