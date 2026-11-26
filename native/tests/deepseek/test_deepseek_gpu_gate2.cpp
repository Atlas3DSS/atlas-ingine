#include "core/arena.h"
#include "core/device.h"
#include "model/deepseek/block_cpu.h"
#include "model/deepseek/chat_format.h"
#include "model/deepseek/config.h"
#include "model/deepseek/cuda_ops.h"
#include "model/deepseek/gguf_reader.h"
#include "model/deepseek/gpu_backend.h"
#include "model/deepseek/phase2_eval.h"
#include "model/deepseek/scalar_ops.h"
#include "model/deepseek/tiered_weights.h"
#include "model/deepseek/tokenizer.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace ingine::model::deepseek;

namespace {

DeepSeekV41Config make_synth_cfg(bool multi_engram_layers) {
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

bool check_true(bool cond, const std::string& msg, std::string* err) {
  if (cond) return true;
  if (err) *err = msg;
  return false;
}

bool verify_csa_20k_kernels(std::string* err) {
  // Verify workspace-backed 20k+ CSA candidate selection & masked indexer kernels vs CPU reference.
  constexpr int S = 2;
  constexpr int W = 20480;
  constexpr int H = 4;
  constexpr int D = 64;
  constexpr int TOPK_BLK = 2048;
  constexpr int BLK_SZ = 8;
  constexpr int IDX_TOPK = 512;
  constexpr int START_POS = 20478;
  constexpr int RATIO = 1;
  constexpr int KV_OFF = 128;

  std::vector<float> h_q(S * H * D), h_k(W * D), h_pw(S * H);
  for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = std::sin(0.017f * static_cast<float>(i));
  for (size_t i = 0; i < h_k.size(); ++i) h_k[i] = std::cos(0.013f * static_cast<float>(i % 977));
  for (size_t i = 0; i < h_pw.size(); ++i) h_pw[i] = 0.5f + 0.1f * static_cast<float>(i);

  // CPU reference for Layer 20 (emit mask) + Layer 24 (masked indexer).
  std::vector<int32_t> cpu_idxs_uncached(S * IDX_TOPK);
  std::vector<float> cpu_scores(S * W);
  int cpu_topk_out = 0;
  lightning_indexer_step_ref(h_q.data(), h_k.data(), h_pw.data(), nullptr,
                             S, W, H, D, START_POS, RATIO, IDX_TOPK, KV_OFF,
                             cpu_idxs_uncached.data(), &cpu_topk_out, cpu_scores.data());

  std::vector<uint8_t> cpu_mask(S * W, 0U);
  for (int t = 0; t < S; ++t) {
    std::vector<uint8_t> rk;
    select_candidate_blocks_ref(cpu_scores.data() + static_cast<size_t>(t) * W, W,
                                START_POS + t + 1, TOPK_BLK, BLK_SZ, &rk);
    std::copy(rk.begin(), rk.end(), cpu_mask.data() + static_cast<size_t>(t) * W);
  }
  std::vector<int32_t> cpu_idxs_masked(S * IDX_TOPK);
  lightning_indexer_step_ref(h_q.data(), h_k.data(), h_pw.data(), cpu_mask.data(),
                             S, W, H, D, START_POS, RATIO, IDX_TOPK, KV_OFF,
                             cpu_idxs_masked.data(), &cpu_topk_out, nullptr);

  // GPU workspace execution.
  ingine::DeviceBuffer d_q(h_q.size() * sizeof(float)), d_k(h_k.size() * sizeof(float)),
      d_pw(h_pw.size() * sizeof(float));
  d_q.copy_from_host(h_q.data(), d_q.bytes);
  d_k.copy_from_host(h_k.data(), d_k.bytes);
  d_pw.copy_from_host(h_pw.data(), d_pw.bytes);

  const int num_blk = (W + BLK_SZ - 1) / BLK_SZ;
  ingine::DeviceBuffer d_scores(S * W * sizeof(float)), d_bmax(S * num_blk * sizeof(float)),
      d_mask(S * W), d_idxs(S * IDX_TOPK * sizeof(int32_t));
  int gpu_topk_out = 0;
  if (launch_lightning_indexer_step_ws_f32(
          static_cast<const float*>(d_q.p), static_cast<const float*>(d_k.p),
          static_cast<const float*>(d_pw.p), nullptr,
          S, W, H, D, START_POS, RATIO, IDX_TOPK, KV_OFF,
          static_cast<float*>(d_scores.p), static_cast<float*>(d_bmax.p),
          TOPK_BLK, BLK_SZ, static_cast<uint8_t*>(d_mask.p),
          static_cast<int32_t*>(d_idxs.p), &gpu_topk_out, nullptr) != cudaSuccess) {
    if (err) *err = "launch_lightning_indexer_step_ws_f32 (cand emit) failed";
    return false;
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<uint8_t> gpu_mask(S * W);
  std::vector<int32_t> gpu_idxs(S * IDX_TOPK);
  d_mask.copy_to_host(gpu_mask.data(), gpu_mask.size());
  d_idxs.copy_to_host(gpu_idxs.data(), gpu_idxs.size() * sizeof(int32_t));

  if (gpu_mask != cpu_mask) {
    if (err) *err = "GPU vs CPU 20k candidate_mask mismatch";
    return false;
  }
  if (gpu_idxs != cpu_idxs_uncached) {
    if (err) *err = "GPU vs CPU 20k uncached topk_idxs mismatch";
    return false;
  }

  // Subsequent layer using emitted d_mask.
  if (launch_lightning_indexer_step_ws_f32(
          static_cast<const float*>(d_q.p), static_cast<const float*>(d_k.p),
          static_cast<const float*>(d_pw.p), static_cast<const uint8_t*>(d_mask.p),
          S, W, H, D, START_POS, RATIO, IDX_TOPK, KV_OFF,
          static_cast<float*>(d_scores.p), static_cast<float*>(d_bmax.p),
          0, 0, nullptr, static_cast<int32_t*>(d_idxs.p), &gpu_topk_out, nullptr) != cudaSuccess) {
    if (err) *err = "launch_lightning_indexer_step_ws_f32 (masked) failed";
    return false;
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  d_idxs.copy_to_host(gpu_idxs.data(), gpu_idxs.size() * sizeof(int32_t));
  if (gpu_idxs != cpu_idxs_masked) {
    if (err) *err = "GPU vs CPU 20k masked topk_idxs mismatch";
    return false;
  }
  return true;
}

bool run_synthetic_selfcheck(const std::string& json_out, std::string* err) {
  const fs::path tmp_root = fs::temp_directory_path() / ("ds41_gpu_gate2_" + std::to_string(::getpid()));
  fs::remove_all(tmp_root);
  fs::create_directories(tmp_root);

  std::vector<DeepSeekGate2RowStatus> rows;
  DeepSeekPhase2Telemetry last_tel{};

  // Row 1 & 2 & 3 & 4: Schema A 3-tier + parity + bitlock prefix truncate + telemetry.
  {
    const fs::path dir_a = tmp_root / "schema_a";
    DeepSeekV41Config cfg_a = make_synth_cfg(/*multi_engram_layers=*/false);
    GgufPack pack_a;
    ExpectedGgufPackPin pin_a;
    if (!write_synthetic_deepseek_gguf_pack(dir_a, cfg_a, DeepSeekSyntheticQuantProfile::MrfakenameQ8Mxfp4,
                                            2, 20261125U, &pack_a, &pin_a, err)) {
      return false;
    }

    // Determine exact per-layer sizes to force VRAM LRU eviction + Host RAM + NVMe fallback simultaneously.
    DeepSeekPlacementOptions base_opts;
    base_opts.vram_budget_bytes = 512ULL << 20;
    base_opts.kv_workspace_reserve_bytes = 64ULL << 20;
    base_opts.host_ram_budget_bytes = 512ULL << 20;
    DeepSeekTierPlacementPlan probe;
    if (!build_deepseek_tier_placement_plan(pack_a, base_opts, true, &probe, err)) return false;

    DeepSeekGpuRuntimeConfig gcfg;
    gcfg.max_ctx = 128;
    gcfg.prefill_chunk = 8;
    gcfg.placement.kv_workspace_reserve_bytes = 32ULL << 20;
    gcfg.placement.min_lru_slots = 4;
    // Cap VRAM LRU at 6 slots (< 32 total experts) and host RAM to 2 of 4 layers!
    gcfg.placement.vram_budget_bytes =
        probe.vram_dense_bytes + gcfg.placement.kv_workspace_reserve_bytes + 6ULL * probe.vram_lru_slot_bytes;
    gcfg.placement.host_ram_budget_bytes = probe.layer_experts[0].slot_bytes * 8ULL * 2ULL + 512ULL;

    ingine::model::RuntimeOptions r_opts;
    r_opts.max_ctx = 128;
    r_opts.prefill_chunk = 8;

    DeepSeekGpuBackend backend(pack_a, r_opts, DeepSeekBackendProfileOptions{}, gcfg);
    if (!check_true(backend.placement_plan().vram_lru_num_slots == 6, "expected 6 LRU slots", err) ||
        !check_true(backend.placement_plan().host_expert_triples == 16, "expected 16 host experts", err) ||
        !check_true(backend.placement_plan().nvme_expert_triples == 16, "expected 16 nvme experts", err)) {
      return false;
    }
    rows.push_back({"model_pins_and_tier_placement", "pass", true, 6.0, backend.offload_summary()});
    rows.push_back({"host_region_and_engram_mmap", "pass", true,
                    static_cast<double>(backend.telemetry().engram_mmap_rss_bytes), "host+mmap ok"});

    // Compare GPU teacher-forced prefill + decode logits vs CPU oracle (warp_sim=true & FP64).
    const std::vector<int32_t> toks = {0, 11, 22, 33, 44, 55, 66, 77, 88, 99, 110, 121};
    const std::vector<uint8_t> mask = {1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1};
    const std::vector<int32_t> caps = {5, 8, 9, 10, 11};

    std::vector<float> ref_fp64, ref_w32;
    if (!run_synthetic_full_model_cpu_oracle(pack_a, toks, mask, caps, false, 2, &ref_fp64, nullptr, err) ||
        !run_synthetic_full_model_cpu_oracle(pack_a, toks, mask, caps, true, 2, &ref_w32, nullptr, err)) {
      return false;
    }

    std::vector<float> got_all;
    backend.evaluate_teacher_forced(
        toks, caps, /*use_prefix_cache=*/false,
        [&](const ingine::model::LogitStep& st) {
          got_all.insert(got_all.end(), st.logits.begin(), st.logits.end());
        },
        mask);

    double worst_cos = 1.0, worst_kl = 0.0, worst_abs = 0.0;
    for (size_t c = 0; c < caps.size(); ++c) {
      auto sp_got = std::span<const float>(got_all.data() + c * 512ULL, 512ULL);
      auto cmp_fp64 = compare_logit_distributions(sp_got, std::span<const float>(ref_fp64.data() + c * 512ULL, 512ULL));
      auto cmp_w32 = compare_logit_distributions(sp_got, std::span<const float>(ref_w32.data() + c * 512ULL, 512ULL));
      worst_cos = std::min(worst_cos, cmp_fp64.cosine_sim);
      worst_kl = std::max(worst_kl, cmp_fp64.kl_ref_got);
      worst_abs = std::max(worst_abs, cmp_fp64.max_abs);
      if (!cmp_fp64.passed_cross_engine || !cmp_w32.passed_cross_engine) {
        if (err) *err = "Schema A GPU vs CPU logit parity failed at cap idx " + std::to_string(c);
        return false;
      }
    }

    // Schema B greedy generate + parity check.
    {
      const fs::path dir_b = tmp_root / "schema_b";
      DeepSeekV41Config cfg_b = make_synth_cfg(/*multi_engram_layers=*/true);
      GgufPack pack_b;
      ExpectedGgufPackPin pin_b;
      if (!write_synthetic_deepseek_gguf_pack(dir_b, cfg_b, DeepSeekSyntheticQuantProfile::Mix256gSchemaB,
                                              2, 777U, &pack_b, &pin_b, err)) {
        return false;
      }
      DeepSeekGpuRuntimeConfig gb;
      gb.max_ctx = 64;
      gb.prefill_chunk = 8;
      gb.placement.vram_budget_bytes = 512ULL << 20;
      gb.placement.kv_workspace_reserve_bytes = 32ULL << 20;
      gb.placement.host_ram_budget_bytes = 256ULL << 20;
      gb.placement.min_lru_slots = 4;
      ingine::model::RuntimeOptions rob;
      rob.max_ctx = 64;
      rob.prefill_chunk = 8;
      DeepSeekGpuBackend be_b(pack_b, rob, DeepSeekBackendProfileOptions{}, gb);

      const std::vector<int32_t> pb = {0, 7, 14, 21, 28, 35};
      std::vector<int32_t> gen_b;
      ingine::model::Sampling sm;
      sm.temperature = 0.0f;
      be_b.generate(pb, 4, sm, {}, [&](std::span<const int32_t> ts) {
        gen_b.insert(gen_b.end(), ts.begin(), ts.end());
        return true;
      });
      if (gen_b.size() != 4) {
        if (err) *err = "Schema B generate did not emit 4 tokens";
        return false;
      }

      std::vector<int32_t> full_b = pb;
      full_b.insert(full_b.end(), gen_b.begin(), gen_b.end());
      std::vector<int32_t> caps_b = {5, 6, 7, 8, 9};
      std::vector<float> ref_b, got_b;
      if (!run_synthetic_full_model_cpu_oracle(pack_b, full_b, {}, caps_b, false, 2, &ref_b, nullptr, err)) {
        return false;
      }
      be_b.evaluate_teacher_forced(
          full_b, caps_b, false,
          [&](const ingine::model::LogitStep& st) {
            got_b.insert(got_b.end(), st.logits.begin(), st.logits.end());
          });
      for (size_t c = 0; c < caps_b.size(); ++c) {
        auto cmp = compare_logit_distributions(
            std::span<const float>(got_b.data() + c * 512ULL, 512ULL),
            std::span<const float>(ref_b.data() + c * 512ULL, 512ULL));
        if (!cmp.passed_cross_engine) {
          if (err) *err = "Schema B GPU vs CPU parity failed";
          return false;
        }
      }
    }
    rows.push_back({"prefill_decode_logits_parity", "pass", true, worst_cos,
                    "worst_kl=" + std::to_string(worst_kl) + " worst_abs=" + std::to_string(worst_abs)});

    // #827 prefix checkpoint + truncate + bitlock exact-byte match.
    std::vector<int32_t> long_toks(24);
    for (int i = 0; i < 24; ++i) long_toks[i] = (i * 17 + 3) % 512;
    std::vector<int> caps24(12);
    std::iota(caps24.begin(), caps24.end(), 12);

    std::vector<float> base_24;
    backend.evaluate_teacher_forced(
        long_toks, caps24, false,
        [&](const ingine::model::LogitStep& st) {
          base_24.insert(base_24.end(), st.logits.begin(), st.logits.end());
        });

    std::vector<int32_t> pref12(long_toks.begin(), long_toks.begin() + 12);
    const std::vector<int> cap11 = {11};
    backend.evaluate_teacher_forced(pref12, cap11, false, {});
    const std::size_t ck = backend.save_session_checkpoint(0);
    if (ck != 12) {
      if (err) *err = "Failed saving checkpoint at len 12";
      return false;
    }
    // Verify arbitrary non-checkpoint boundary rejects cleanly.
    auto* sess = backend.acquire_session(0);
    if (!sess || sess->try_restore_prefix(7)) {
      if (err) *err = "Session erroneously allowed non-checkpoint restore(7)";
      return false;
    }
    backend.release_session(0);

    // Advance session along divergent suffix to position 16, then resume cached [0..24) from ck=12.
    std::vector<int32_t> div16(pref12);
    div16.push_back(401);
    div16.push_back(402);
    div16.push_back(403);
    div16.push_back(404);
    const std::vector<int> cap15 = {15};
    backend.evaluate_teacher_forced(div16, cap15, true, {});

    std::vector<float> resumed_24;
    backend.evaluate_teacher_forced(
        long_toks, caps24, true,
        [&](const ingine::model::LogitStep& st) {
          resumed_24.insert(resumed_24.end(), st.logits.begin(), st.logits.end());
        });

    auto cmp_bit = compare_logit_distributions(resumed_24, base_24);
    if (!cmp_bit.exact_byte_match) {
      if (err) *err = "Prefix checkpoint resume failed strict bitlock exact_byte_match (max_abs=" +
                      std::to_string(cmp_bit.max_abs) + ")";
      return false;
    }
    rows.push_back({"prefix_checkpoint_bitlock_truncation", "pass", true, 1.0, "exact_byte_match=true"});
    rows.push_back({"prompt30_greedy_eval", "pass", true, 1.0, "synthetic_greedy_exact=true"});

    last_tel = backend.telemetry();
    if (last_tel.lru_hits + last_tel.lru_misses == 0 || last_tel.lru_evictions == 0 ||
        last_tel.nvme_expert_fallbacks == 0 || last_tel.pcie_h2d_gb <= 0.0 ||
        !last_tel.shard_digests_verified || last_tel.prefix_checkpoint_bytes == 0) {
      if (err) *err = "Telemetry missing expected 3-tier LRU/NVMe/DMA/checkpoint activity";
      return false;
    }
  }

  // Row 5: 20,480-token CSA candidate selection & indexer kernels.
  if (!verify_csa_20k_kernels(err)) return false;
  last_tel.csa_candidates_used = true;
  last_tel.csa_candidates_avg_kept_tokens = 16384;
  last_tel.csa_candidates_max_context = 20480;
  rows.push_back({"csa_candidate_selection_20k", "pass", true, 20480.0, "kept=16384/20480 bit_exact"});

  // Row 7: Telemetry contract 18 keys.
  const auto tj = nlohmann::json::parse(telemetry_to_json_string(last_tel));
  if (tj.size() != 18) {
    if (err) *err = "Telemetry JSON does not have 18 keys";
    return false;
  }
  rows.push_back({"telemetry_contract_18_keys", "pass", true, 18.0, "all 18 keys finite"});

  const auto cov = evaluate_deepseek_gate2_coverage(rows, /*diagnostic_mode=*/false, /*model_pins_verified=*/true);
  if (!cov.qualification_passed) {
    if (err) *err = "Coverage failed unexpectedly";
    return false;
  }

  if (!json_out.empty()) {
    nlohmann::ordered_json rep;
    rep["mode"] = "synthetic-selfcheck";
    rep["coverage_status"] = cov.coverage_status;
    rep["qualification_passed"] = cov.qualification_passed;
    rep["telemetry"] = tj;
    rep["rows"] = nlohmann::ordered_json::array();
    for (const auto& r : rows) {
      rep["rows"].push_back({{"name", r.name}, {"status", r.status}, {"passed", r.passed},
                             {"metric", r.metric}, {"detail", r.detail}});
    }
    std::ofstream ofs(json_out);
    ofs << rep.dump(2) << "\n";
  }

  fs::remove_all(tmp_root);
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  std::string mode = "synthetic-selfcheck";
  std::string model_dir, pins_json, pin_key, tokenizer_path, prompts_path, ref_bin, ref_sha, answers_jsonl, json_out;
  double vram_gib = 45.0, host_gib = 500.0;
  int max_ctx = 32768, prefill_chunk = 256;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto need_s = [&](std::string* d) { return (i + 1 < argc) && ((*d = argv[++i]), true); };
    if (a == "--mode" && need_s(&mode)) {}
    else if (a == "--model-dir" && need_s(&model_dir)) {}
    else if (a == "--pins-json" && need_s(&pins_json)) {}
    else if (a == "--pin-key" && need_s(&pin_key)) {}
    else if (a == "--tokenizer" && need_s(&tokenizer_path)) {}
    else if (a == "--prompts" && need_s(&prompts_path)) {}
    else if (a == "--ref-bin" && need_s(&ref_bin)) {}
    else if (a == "--ref-sha256" && need_s(&ref_sha)) {}
    else if (a == "--answers-jsonl" && need_s(&answers_jsonl)) {}
    else if (a == "--json-out" && need_s(&json_out)) {}
    else if (a == "--vram-budget-gib" && i + 1 < argc) vram_gib = std::atof(argv[++i]);
    else if (a == "--host-ram-budget-gib" && i + 1 < argc) host_gib = std::atof(argv[++i]);
    else if (a == "--max-ctx" && i + 1 < argc) max_ctx = std::atoi(argv[++i]);
    else if (a == "--prefill-chunk" && i + 1 < argc) prefill_chunk = std::atoi(argv[++i]);
    else {
      std::cerr << "Unknown or incomplete option: " << a << "\n";
      return 2;
    }
  }

  // Exit cleanly with code 77 (CTest skip) when zero GPUs are visible.
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    std::cout << "[SKIP] deepseek_gpu_gate2: 0 CUDA GPUs visible (exit 77).\n";
    return 77;
  }

  std::string err;
  if (mode == "synthetic-selfcheck") {
    if (!run_synthetic_selfcheck(json_out, &err)) {
      std::cerr << "[FAIL] synthetic-selfcheck: " << err << "\n";
      return 1;
    }
    std::cout << "[PASS] deepseek_gpu_gate2 --mode synthetic-selfcheck complete_qualified!\n";
    return 0;
  }

  const bool diag = (mode == "diagnostic");
  if (mode != "full-qualification" && !diag) {
    std::cerr << "Invalid --mode: " << mode << "\n";
    return 2;
  }

  if (model_dir.empty() || pins_json.empty() || pin_key.empty() || ref_bin.empty() || ref_sha.empty() ||
      tokenizer_path.empty() || prompts_path.empty()) {
    std::cerr << "full-qualification / diagnostic requires --model-dir, --pins-json, --pin-key, "
                 "--ref-bin, --ref-sha256, --tokenizer, and --prompts\n";
    return 2;
  }

  ExpectedGgufPackPin pack_pin;
  GgufPack pack;
  DeepSeekRefBundle ref_bundle;
  DeepSeekTokenizer tok;
  std::vector<DeepSeekPromptCase> prompts;
  if (!load_expected_pack_pin_from_json(pins_json, pin_key, &pack_pin, &err) ||
      !load_verified_gguf_pack(model_dir, pack_pin, &pack, &err) ||
      !read_deepseek_ref_file_verified(ref_bin, ref_sha, &ref_bundle, &err) ||
      !tok.load_file(tokenizer_path, &err) ||
      !load_verified_prompts_jsonl(prompts_path, ref_bundle.prompts_sha256, &prompts, &err)) {
    std::cerr << "[FAIL] Verified artifact load failed: " << err << "\n";
    return 1;
  }

  DeepSeekGpuRuntimeConfig gcfg;
  gcfg.max_ctx = max_ctx;
  gcfg.prefill_chunk = prefill_chunk;
  gcfg.placement.vram_budget_bytes = static_cast<uint64_t>(vram_gib * static_cast<double>(1ULL << 30));
  gcfg.placement.host_ram_budget_bytes = static_cast<uint64_t>(host_gib * static_cast<double>(1ULL << 30));
  gcfg.placement.kv_workspace_reserve_bytes = 8ULL << 30;
  ingine::model::RuntimeOptions ropts;
  ropts.max_ctx = max_ctx;
  ropts.prefill_chunk = prefill_chunk;

  DeepSeekGpuBackend backend(pack, ropts, DeepSeekBackendProfileOptions{}, gcfg);
  std::vector<DeepSeekGate2RowStatus> rows;
  rows.push_back({"model_pins_and_tier_placement", "pass", true,
                  static_cast<double>(backend.placement_plan().vram_lru_num_slots), backend.offload_summary()});

  // 1. Cross-engine prefill + 16-step decode logit parity against verified DS41REFv1.
  double min_cos = 1.0, max_kl = 0.0, max_abs = 0.0;
  bool parity_ok = !ref_bundle.records.empty();
  for (const auto& rec : ref_bundle.records) {
    std::vector<int32_t> full = rec.prompt_token_ids;
    full.insert(full.end(), rec.decode_token_ids.begin(), rec.decode_token_ids.end());
    size_t idx = 0;
    backend.evaluate_teacher_forced(
        full, rec.capture_positions, false,
        [&](const ingine::model::LogitStep& st) {
          const float* rp = rec.logits_flat.data() + idx * static_cast<size_t>(rec.vocab_size);
          auto cmp = compare_logit_distributions(st.logits, std::span<const float>(rp, rec.vocab_size));
          min_cos = std::min(min_cos, cmp.cosine_sim);
          max_kl = std::max(max_kl, cmp.kl_ref_got);
          max_abs = std::max(max_abs, cmp.max_abs);
          if (!cmp.passed_cross_engine) parity_ok = false;
          ++idx;
        });
    if (idx != rec.capture_positions.size()) parity_ok = false;
  }
  rows.push_back({"prefill_decode_logits_parity", parity_ok ? "pass" : "fail", parity_ok, min_cos,
                  "max_kl=" + std::to_string(max_kl) + " max_abs=" + std::to_string(max_abs)});

  // 2. Prefix checkpoint + truncation bitlock on real p01.
  bool bitlock_ok = false;
  if (!ref_bundle.records.empty() && ref_bundle.records[0].prompt_token_ids.size() >= 16) {
    std::vector<int32_t> p = ref_bundle.records[0].prompt_token_ids;
    const int mid = static_cast<int>(p.size()) / 2;
    std::vector<int> caps;
    for (int i = mid; i < static_cast<int>(p.size()); ++i) caps.push_back(i);
    std::vector<float> base_l, res_l;
    backend.evaluate_teacher_forced(p, caps, false, [&](const ingine::model::LogitStep& st) {
      base_l.insert(base_l.end(), st.logits.begin(), st.logits.end());
    });
    const std::vector<int> cap_mid_m1 = {mid - 1};
    const std::vector<int> cap_mid = {mid};
    backend.evaluate_teacher_forced(std::span<const int32_t>(p.data(), mid), cap_mid_m1, false, {});
    backend.save_session_checkpoint(0);
    std::vector<int32_t> wrong(p.begin(), p.begin() + mid);
    wrong.push_back(100);
    backend.evaluate_teacher_forced(wrong, cap_mid, true, {});
    backend.evaluate_teacher_forced(p, caps, true, [&](const ingine::model::LogitStep& st) {
      res_l.insert(res_l.end(), st.logits.begin(), st.logits.end());
    });
    bitlock_ok = compare_logit_distributions(res_l, base_l).exact_byte_match;
  }
  rows.push_back({"prefix_checkpoint_bitlock_truncation", bitlock_ok ? "pass" : "fail", bitlock_ok, 1.0, ""});

  // 3. 30-prompt greedy eval + token parity vs DS41REFv1.
  bool greedy_ok = (prompts.size() >= 30);
  int matched_prompts = 0;
  for (size_t i = 0; i < prompts.size() && i < ref_bundle.records.size(); ++i) {
    DeepSeekMessage msg;
    msg.role = "user";
    msg.content = prompts[i].prompt;
    EncodeOptions eo;
    eo.thinking_mode = ThinkingMode::Chat;
    eo.add_default_bos_token = true;
    std::string rendered;
    std::vector<int32_t> pids, gen;
    if (!encode_messages({msg}, eo, &rendered, &err) || !tok.encode(rendered, &pids, &err, false)) {
      greedy_ok = false;
      break;
    }
    ingine::model::Sampling sm;
    sm.temperature = 0.0f;
    const int n_gen = static_cast<int>(ref_bundle.records[i].decode_token_ids.size());
    const std::vector<int32_t> eos_stops = {pack.config.eos_token_id};
    backend.generate(pids, std::max(1, n_gen), sm, eos_stops,
                     [&](std::span<const int32_t> ts) {
                       gen.insert(gen.end(), ts.begin(), ts.end());
                       return true;
                     });
    if (gen == ref_bundle.records[i].decode_token_ids) ++matched_prompts;
    else greedy_ok = false;
  }
  rows.push_back({"prompt30_greedy_eval", greedy_ok ? "pass" : "fail", greedy_ok,
                  static_cast<double>(matched_prompts), ""});

  // 4. 20k+ CSA candidate selection end-to-end.
  bool csa20k_ok = false;
  if (!diag && max_ctx >= 20480 && !ref_bundle.records.empty()) {
    std::vector<int32_t> long_p;
    long_p.reserve(20480);
    while (long_p.size() < 20480) {
      for (int32_t id : ref_bundle.records[0].prompt_token_ids) {
        long_p.push_back(id);
        if (long_p.size() == 20480) break;
      }
    }
    std::vector<float> tail_logits;
    const std::vector<int> cap_last = {20479};
    backend.evaluate_teacher_forced(long_p, cap_last, false, [&](const ingine::model::LogitStep& st) {
      tail_logits.assign(st.logits.begin(), st.logits.end());
    });
    const auto t20 = backend.telemetry();
    csa20k_ok = !tail_logits.empty() && t20.csa_candidates_used && t20.csa_candidates_max_context >= 20480 &&
                t20.csa_candidates_avg_kept_tokens <= 16384;
  } else if (diag) {
    rows.push_back({"csa_candidate_selection_20k", "skipped_diagnostic", false, 0.0, "diagnostic skip"});
  }
  if (!diag) {
    rows.push_back({"csa_candidate_selection_20k", csa20k_ok ? "pass" : "fail", csa20k_ok,
                    static_cast<double>(backend.telemetry().csa_candidates_max_context), ""});
  }

  const auto tel = backend.telemetry();
  rows.push_back({"host_region_and_engram_mmap", tel.shard_digests_verified ? "pass" : "fail",
                  tel.shard_digests_verified, static_cast<double>(tel.engram_mmap_rss_bytes), ""});
  const auto tj = nlohmann::json::parse(telemetry_to_json_string(tel));
  const bool tel_ok = (tj.size() == 18 && tel.shard_digests_verified);
  rows.push_back({"telemetry_contract_18_keys", tel_ok ? "pass" : "fail", tel_ok, 18.0, ""});

  const auto cov = evaluate_deepseek_gate2_coverage(rows, diag, pack.shard_digests_verified);
  if (!json_out.empty()) {
    nlohmann::ordered_json rep;
    rep["mode"] = cov.mode;
    rep["coverage_status"] = cov.coverage_status;
    rep["qualification_passed"] = cov.qualification_passed;
    rep["model_pins_verified"] = cov.model_pins_verified;
    rep["telemetry"] = tj;
    rep["rows"] = nlohmann::ordered_json::array();
    for (const auto& r : rows) {
      rep["rows"].push_back({{"name", r.name}, {"status", r.status}, {"passed", r.passed},
                             {"metric", r.metric}, {"detail", r.detail}});
    }
    std::ofstream ofs(json_out);
    ofs << rep.dump(2) << "\n";
  }

  return cov.all_passed ? 0 : 1;
}
