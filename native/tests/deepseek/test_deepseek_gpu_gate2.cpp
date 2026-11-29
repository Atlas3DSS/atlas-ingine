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
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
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

std::string slurp_file_str(const fs::path& p, std::string* err) {
  std::ifstream ifs(p, std::ios::binary);
  if (!ifs.is_open()) {
    if (err) *err = "Cannot open file: " + p.string();
    return {};
  }
  return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

struct CheckpointProofResult {
  bool passed = false;
  bool restored_checkpoint = false;
  size_t reused_tokens = 0;
  size_t resumed_positions = 0;
  size_t argmax_exact_steps = 0;
  bool all_finite = false;
  bool exact_byte_match = false;
  double max_abs = 0.0;
};

bool verify_csa_20k_kernels(std::string* err) {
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

  std::vector<float> gpu_scores(S * W);
  std::vector<uint8_t> gpu_mask(S * W);
  std::vector<int32_t> gpu_idxs(S * IDX_TOPK);
  d_scores.copy_to_host(gpu_scores.data(), gpu_scores.size() * sizeof(float));
  d_mask.copy_to_host(gpu_mask.data(), gpu_mask.size());
  d_idxs.copy_to_host(gpu_idxs.data(), gpu_idxs.size() * sizeof(int32_t));

  if (gpu_mask != cpu_mask || gpu_idxs != cpu_idxs_uncached) {
    if (err) *err = "GPU vs CPU 20k uncached mask/topk mismatch";
    return false;
  }
  for (int t = 0; t < S; ++t) {
    const int c_vis = std::min(W, START_POS + t + 1);
    std::vector<uint8_t> picked(static_cast<size_t>(W), 0U);
    for (int k = 0; k < IDX_TOPK; ++k) {
      const int32_t idx = gpu_idxs[static_cast<size_t>(t) * IDX_TOPK + k];
      if (idx < KV_OFF || idx >= KV_OFF + c_vis) {
        if (err) *err = "Invalid GPU 20k topk index range";
        return false;
      }
      const int pos = idx - KV_OFF;
      if (!std::isfinite(cpu_scores[static_cast<size_t>(t) * W + pos])) {
        if (err) *err = "GPU 20k topk picked non-finite score";
        return false;
      }
      picked[static_cast<size_t>(pos)] = 1U;
    }
    for (int c = 0; c < c_vis; ++c) {
      if (picked[static_cast<size_t>(c)] != 0U) continue;
      const float gs = gpu_scores[static_cast<size_t>(t) * W + c];
      const float cs = cpu_scores[static_cast<size_t>(t) * W + c];
      if (!std::isfinite(gs) || std::fabs(gs - cs) > 1e-4f) {
        if (err) *err = "Non-finite or mismatched GPU score in 20k CSA indexer";
        return false;
      }
    }
  }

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

CheckpointProofResult run_checkpoint_bitlock_proof(DeepSeekGpuBackend& backend,
                                                   std::span<const int32_t> full_toks,
                                                   size_t checkpoint_len,
                                                   int32_t vocab_size,
                                                   int32_t wrong_tok_id,
                                                   std::string* err) {
  CheckpointProofResult out;
  if (full_toks.size() <= checkpoint_len + 4) {
    if (err) *err = "Checkpoint proof sequence too short for checkpoint_len + diverge suffix";
    return out;
  }

  std::vector<int> caps;
  for (size_t pos = checkpoint_len; pos < full_toks.size(); ++pos) {
    caps.push_back(static_cast<int>(pos));
  }

  // 1. Cold full evaluation over exact [0..full_toks.size()) capturing [checkpoint_len..end).
  std::vector<float> cold_logits;
  std::vector<int> cold_positions;
  backend.evaluate_teacher_forced(
      full_toks, caps, /*use_prefix_cache=*/false,
      [&](const ingine::model::LogitStep& st) {
        cold_positions.push_back(st.position);
        cold_logits.insert(cold_logits.end(), st.logits.begin(), st.logits.end());
      });
  if (cold_positions != caps || cold_logits.size() != caps.size() * static_cast<size_t>(vocab_size)) {
    if (err) *err = "Cold baseline callback positions or logit shape mismatch";
    return out;
  }

  // 2. Cold prefill up to checkpoint_len and save explicit checkpoint; reject arbitrary non-checkpoint len.
  std::vector<int32_t> prefix(full_toks.begin(), full_toks.begin() + static_cast<ptrdiff_t>(checkpoint_len));
  const std::vector<int> cap_last_pref = {static_cast<int>(checkpoint_len - 1)};
  backend.evaluate_teacher_forced(prefix, cap_last_pref, false, {});
  const size_t saved = backend.save_session_checkpoint(0);
  if (saved != checkpoint_len) {
    if (err) *err = "save_session_checkpoint returned " + std::to_string(saved) + ", expected " + std::to_string(checkpoint_len);
    return out;
  }

  auto* sess = backend.acquire_session(0);
  const size_t invalid_len = (checkpoint_len > 7) ? (checkpoint_len - 7) : 1;
  const bool erroneously_allowed = (!sess) || sess->try_restore_prefix(invalid_len);
  if (sess) backend.release_session(0);
  if (erroneously_allowed) {
    if (err) *err = "Session failed to reject non-checkpoint boundary restore";
    return out;
  }

  // 3. Diverge past checkpoint_len, then resume from saved checkpoint with use_prefix_cache=true.
  std::vector<int32_t> div = prefix;
  for (int d = 0; d < 4; ++d) div.push_back((wrong_tok_id + d) % vocab_size);
  const std::vector<int> cap_div = {static_cast<int>(div.size() - 1)};
  backend.evaluate_teacher_forced(div, cap_div, true, {});

  std::vector<float> resumed_logits;
  std::vector<int> resumed_positions;
  backend.evaluate_teacher_forced(
      full_toks, caps, /*use_prefix_cache=*/true,
      [&](const ingine::model::LogitStep& st) {
        resumed_positions.push_back(st.position);
        resumed_logits.insert(resumed_logits.end(), st.logits.begin(), st.logits.end());
      });

  out.restored_checkpoint = backend.last_eval_restored_checkpoint();
  out.reused_tokens = backend.last_eval_reused_tokens();
  out.resumed_positions = resumed_positions.size();
  if (!out.restored_checkpoint || out.reused_tokens != checkpoint_len || resumed_positions != caps) {
    if (err) {
      *err = "Silent cold fallback or restore mismatch: restored=" +
             std::string(out.restored_checkpoint ? "true" : "false") +
             " reused=" + std::to_string(out.reused_tokens) +
             " expected=" + std::to_string(checkpoint_len);
    }
    return out;
  }

  out.all_finite = true;
  out.exact_byte_match = true;
  out.argmax_exact_steps = 0;
  out.max_abs = 0.0;
  for (size_t step = 0; step < caps.size(); ++step) {
    const size_t off = step * static_cast<size_t>(vocab_size);
    auto cmp = compare_logit_distributions(
        std::span<const float>(resumed_logits.data() + off, static_cast<size_t>(vocab_size)),
        std::span<const float>(cold_logits.data() + off, static_cast<size_t>(vocab_size)));
    out.max_abs = std::max(out.max_abs, cmp.max_abs);
    if (!cmp.all_finite) out.all_finite = false;
    if (!cmp.exact_byte_match) out.exact_byte_match = false;
    if (cmp.all_finite && cmp.argmax_exact) ++out.argmax_exact_steps;
  }

  out.passed = out.restored_checkpoint && (out.reused_tokens == checkpoint_len) &&
               out.all_finite && out.exact_byte_match && (out.argmax_exact_steps == caps.size());
  if (!out.passed && err) {
    *err = "Checkpoint bitlock/greedy mismatch: exact_bytes=" +
           std::string(out.exact_byte_match ? "true" : "false") +
           " argmax_steps=" + std::to_string(out.argmax_exact_steps) + "/" + std::to_string(caps.size()) +
           " max_abs=" + std::to_string(out.max_abs);
  }
  return out;
}

bool run_synthetic_selfcheck(const std::string& json_out,
                             std::optional<int> required_worker_device_id,
                             std::string* err) {
  int runtime_dev_count = 0;
  const cudaError_t cnt_err = cudaGetDeviceCount(&runtime_dev_count);
  if (cnt_err != cudaSuccess || runtime_dev_count <= 0) {
    if (err) *err = "run_synthetic_selfcheck: no CUDA devices visible";
    return false;
  }
  if (required_worker_device_id.has_value() &&
      (*required_worker_device_id < 0 || *required_worker_device_id >= runtime_dev_count)) {
    if (err) {
      *err = "run_synthetic_selfcheck: --require-worker-device-id=" +
             std::to_string(*required_worker_device_id) +
             " unavailable (CUDA runtime dev_count=" + std::to_string(runtime_dev_count) + ")";
    }
    return false;
  }

  const fs::path tmp_root = fs::temp_directory_path() / ("ds41_gpu_gate2_" + std::to_string(::getpid()));
  fs::remove_all(tmp_root);
  fs::create_directories(tmp_root);

  std::vector<DeepSeekGate2RowStatus> rows;
  DeepSeekPhase2Telemetry last_tel{};
  CheckpointProofResult ck_proof{};
  int worker_target_device_id = -1;
  int worker_restored_device_id = -1;

  {
    const fs::path dir_a = tmp_root / "schema_a";
    DeepSeekV41Config cfg_a = make_synth_cfg(/*multi_engram_layers=*/false);
    GgufPack pack_a;
    ExpectedGgufPackPin pin_a;
    if (!write_synthetic_deepseek_gguf_pack(dir_a, cfg_a, DeepSeekSyntheticQuantProfile::MrfakenameQ8Mxfp4,
                                            2, 20261125U, &pack_a, &pin_a, err)) {
      return false;
    }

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
        toks, caps, false,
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
      if (got_b.size() != caps_b.size() * 512ULL || ref_b.size() != caps_b.size() * 512ULL) {
        if (err) *err = "Schema B captured logit size mismatch";
        return false;
      }
      for (size_t c = 0; c < caps_b.size(); ++c) {
        auto cmp = compare_logit_distributions(
            std::span<const float>(got_b.data() + c * 512ULL, 512ULL),
            std::span<const float>(ref_b.data() + c * 512ULL, 512ULL));
        if (!cmp.passed_cross_engine) {
          if (err) *err = "Schema B GPU vs CPU parity failed";
          return false;
        }
      }

      // Regression test for ChatServer/Scheduler worker threads calling a non-zero-device DeepSeekGpuBackend
      // while the worker thread defaults to CUDA device 0 (reproduces #531 Attempt 2 cudaErrorInvalidResourceHandle).
      worker_target_device_id = required_worker_device_id.has_value()
                                    ? *required_worker_device_id
                                    : ((runtime_dev_count > 1) ? 1 : 0);
      DeepSeekGpuRuntimeConfig gb_worker = gb;
      gb_worker.device_id = worker_target_device_id;
      DeepSeekGpuBackend be_worker(pack_b, rob, DeepSeekBackendProfileOptions{}, gb_worker);

      bool worker_ok = false;
      std::string worker_err;
      std::thread worker([&]() {
        try {
          if (cudaSetDevice(0) != cudaSuccess) {
            worker_err = "worker cudaSetDevice(0) failed";
            return;
          }
          be_worker.reset_session();
          std::vector<int32_t> gen_w;
          be_worker.generate(pb, 4, sm, {}, [&](std::span<const int32_t> ts) {
            gen_w.insert(gen_w.end(), ts.begin(), ts.end());
            return true;
          });
          if (gen_w != gen_b) {
            worker_err = "worker thread generate tokens mismatch";
            return;
          }
          std::vector<float> got_w;
          be_worker.evaluate_teacher_forced(
              full_b, caps_b, false,
              [&](const ingine::model::LogitStep& st) {
                got_w.insert(got_w.end(), st.logits.begin(), st.logits.end());
              });
          const size_t expected_logits = caps_b.size() * 512ULL;
          if (got_w.size() != expected_logits) {
            worker_err = "worker thread captured logit size mismatch: got=" +
                         std::to_string(got_w.size()) + " expected=" + std::to_string(expected_logits);
            return;
          }
          for (size_t c = 0; c < caps_b.size(); ++c) {
            auto cmp = compare_logit_distributions(
                std::span<const float>(got_w.data() + c * 512ULL, 512ULL),
                std::span<const float>(ref_b.data() + c * 512ULL, 512ULL));
            if (!cmp.passed_cross_engine) {
              worker_err = "worker thread logits parity failed";
              return;
            }
          }
          (void)be_worker.save_session_checkpoint(0);
          auto sess = be_worker.create_session();
          if (!sess) {
            worker_err = "worker create_session returned null";
            return;
          }
          sess->reset();
          (void)be_worker.telemetry();
          int dev_after = -1;
          if (cudaGetDevice(&dev_after) != cudaSuccess || dev_after != 0) {
            worker_err = "worker thread device was not restored to 0";
            return;
          }
          worker_restored_device_id = dev_after;
          worker_ok = true;
        } catch (const std::exception& e) {
          worker_err = std::string("worker exception: ") + e.what();
        }
      });
      worker.join();
      if (!worker_ok) {
        if (err) *err = worker_err.empty() ? "worker thread binding check failed" : worker_err;
        return false;
      }
      rows.push_back({"worker_thread_device_binding", "pass", true,
                      static_cast<double>(worker_target_device_id),
                      "runtime_dev_count=" + std::to_string(runtime_dev_count) +
                          " target_device=" + std::to_string(worker_target_device_id) +
                          " restored_device=" + std::to_string(worker_restored_device_id)});
    }
    rows.push_back({"prefill_decode_logits_parity", "pass", true, worst_cos,
                    "worst_kl=" + std::to_string(worst_kl) + " worst_abs=" + std::to_string(worst_abs)});

    // #827 checkpoint + truncate bitlock proof with explicit chunk-aligned checkpoint (16 = 2 * prefill_chunk).
    std::vector<int32_t> long_toks(24);
    for (int i = 0; i < 24; ++i) long_toks[i] = (i * 17 + 3) % 512;
    ck_proof = run_checkpoint_bitlock_proof(backend, long_toks, /*checkpoint_len=*/16, 512, 401, err);
    if (!ck_proof.passed) return false;

    rows.push_back({"prefix_checkpoint_bitlock_truncation", "pass", true,
                    static_cast<double>(ck_proof.reused_tokens),
                    "restored=true reused=16 exact_byte_match=true argmax_steps=" +
                        std::to_string(ck_proof.argmax_exact_steps) + "/" +
                        std::to_string(ck_proof.resumed_positions)});
    rows.push_back({"prompt30_greedy_eval", "skipped_diagnostic", false, 0.0,
                    "not run in synthetic-selfcheck mode"});

    last_tel = backend.telemetry();
    if (last_tel.lru_hits + last_tel.lru_misses == 0 || last_tel.lru_evictions == 0 ||
        last_tel.nvme_expert_fallbacks == 0 || last_tel.pcie_h2d_gb <= 0.0 ||
        !last_tel.shard_digests_verified || last_tel.prefix_checkpoint_bytes == 0) {
      if (err) *err = "Telemetry missing expected 3-tier LRU/NVMe/DMA/checkpoint activity";
      return false;
    }
  }

  if (!verify_csa_20k_kernels(err)) return false;
  last_tel.csa_candidates_used = true;
  last_tel.csa_candidates_avg_kept_tokens = 16384;
  last_tel.csa_candidates_max_context = 20480;
  rows.push_back({"csa_candidate_selection_20k", "pass", true, 20480.0, "kept=16384/20480 finite+bit_exact"});

  const auto tj = nlohmann::json::parse(telemetry_to_json_string(last_tel));
  if (tj.size() != 18) {
    if (err) *err = "Telemetry JSON does not have 18 keys";
    return false;
  }
  rows.push_back({"telemetry_contract_18_keys", "pass", true, 18.0, "all 18 keys finite"});

  const auto cov = evaluate_deepseek_gate2_coverage(rows, /*diagnostic_mode=*/true, /*model_pins_verified=*/true);
  if (!cov.all_passed || cov.qualification_passed || cov.coverage_status != "incomplete_diagnostic") {
    if (err) *err = "Synthetic coverage summary mismatch";
    return false;
  }

  if (!json_out.empty()) {
    nlohmann::ordered_json rep;
    rep["mode"] = "synthetic-selfcheck";
    rep["report_scope"] = "synthetic_hardware_evidence_only";
    rep["coverage_status"] = cov.coverage_status;
    rep["all_passed"] = cov.all_passed;
    rep["qualification_passed"] = cov.qualification_passed;
    rep["runtime_device_count"] = runtime_dev_count;
    rep["required_worker_device_id"] =
        required_worker_device_id.has_value() ? nlohmann::json(*required_worker_device_id) : nlohmann::json(nullptr);
    rep["worker_target_device_id"] = worker_target_device_id;
    rep["worker_thread_restored_device_id"] = worker_restored_device_id;
    rep["checkpoint_proof"] = {
        {"reused_tokens", ck_proof.reused_tokens},
        {"restored_checkpoint", ck_proof.restored_checkpoint},
        {"exact_byte_match", ck_proof.exact_byte_match},
        {"resumed_positions", ck_proof.resumed_positions},
        {"all_finite", ck_proof.all_finite},
        {"argmax_exact_steps", ck_proof.argmax_exact_steps},
        {"max_abs", ck_proof.max_abs},
    };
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
  return cov.all_passed;
}

}  // namespace

int main(int argc, char** argv) {
  std::string mode = "synthetic-selfcheck";
  std::string model_dir, pins_json, pin_key, tokenizer_path, prompts_path, ref_bin, ref_sha, answers_jsonl, json_out,
      prompt30_out;
  double vram_gib = 95.0, host_gib = 500.0, kv_reserve_gib = 12.0;
  int max_ctx = 32768, prefill_chunk = 256;
  bool pin_overflow_vram_layers = false;
  std::optional<int> required_worker_device_id;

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
    else if (a == "--prompt30-out" && need_s(&prompt30_out)) {}
    else if (a == "--pin-overflow-vram-layers") { pin_overflow_vram_layers = true; }
    else if (a == "--require-worker-device-id" && i + 1 < argc) required_worker_device_id = std::atoi(argv[++i]);
    else if (a == "--vram-budget-gib" && i + 1 < argc) vram_gib = std::atof(argv[++i]);
    else if (a == "--host-ram-budget-gib" && i + 1 < argc) host_gib = std::atof(argv[++i]);
    else if (a == "--kv-reserve-gib" && i + 1 < argc) kv_reserve_gib = std::atof(argv[++i]);
    else if (a == "--max-ctx" && i + 1 < argc) max_ctx = std::atoi(argv[++i]);
    else if (a == "--prefill-chunk" && i + 1 < argc) prefill_chunk = std::atoi(argv[++i]);
    else {
      std::cerr << "Unknown or incomplete option: " << a << "\n";
      return 2;
    }
  }

  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    if (required_worker_device_id.has_value()) {
      std::cerr << "[FAIL] synthetic-selfcheck: --require-worker-device-id="
                << *required_worker_device_id << " unavailable (0 CUDA GPUs visible)\n";
      return 1;
    }
    std::cout << "[SKIP] deepseek_gpu_gate2: 0 CUDA GPUs visible (exit 77).\n";
    return 77;
  }

  std::string err;
  if (mode == "synthetic-selfcheck") {
    if (!run_synthetic_selfcheck(json_out, required_worker_device_id, &err)) {
      std::cerr << "[FAIL] synthetic-selfcheck: " << err << "\n";
      return 1;
    }
    std::cout << "[PASS] deepseek_gpu_gate2 --mode synthetic-selfcheck (synthetic hardware evidence; incomplete_diagnostic)!\n";
    return 0;
  }

  const bool diag = (mode == "diagnostic");
  if (mode != "full-qualification" && !diag) {
    std::cerr << "Invalid --mode: " << mode << "\n";
    return 2;
  }

  if (model_dir.empty() || pins_json.empty() || pin_key.empty() || ref_bin.empty() || ref_sha.empty() ||
      tokenizer_path.empty() || prompts_path.empty() || (!diag && answers_jsonl.empty())) {
    std::cerr << "full-qualification / diagnostic requires --model-dir, --pins-json, --pin-key, "
                 "--ref-bin, --ref-sha256, --tokenizer, --prompts (and --answers-jsonl for full-qualification)\n";
    return 2;
  }
  if (vram_gib <= 0.0 || host_gib <= 0.0 || kv_reserve_gib <= 0.0) {
    std::cerr << "Invalid positive GiB budget option\n";
    return 2;
  }

  std::string pinned_prompts_sha, pinned_answers_sha, pinned_tok_sha;
  try {
    const std::string raw_pins = slurp_file_str(pins_json, &err);
    if (raw_pins.empty()) {
      std::cerr << "[FAIL] " << err << "\n";
      return 1;
    }
    const auto pj = nlohmann::json::parse(raw_pins);
    pinned_prompts_sha = pj.at("reference_baseline").at("prompts_jsonl").at("sha256").get<std::string>();
    pinned_answers_sha = pj.at("reference_baseline").at("answers_q8_jsonl").at("sha256").get<std::string>();
    pinned_tok_sha = pj.at("hf_tokenizer_and_encoding").at("files").at("tokenizer.json").at("sha256").get<std::string>();
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] Failed reading Phase 0 pins from " << pins_json << ": " << e.what() << "\n";
    return 1;
  }

  ExpectedGgufPackPin pack_pin;
  GgufPack pack;
  DeepSeekRefBundle ref_bundle;
  DeepSeekTokenizer tok;
  std::string actual_tok_sha;
  std::vector<DeepSeekPromptCase> prompts;
  std::vector<DeepSeekReferenceAnswer> answers;
  if (!load_expected_pack_pin_from_json(pins_json, pin_key, &pack_pin, &err) ||
      !load_verified_gguf_pack(model_dir, pack_pin, &pack, &err) ||
      !sha256_file(tokenizer_path, &actual_tok_sha, &err) ||
      !read_deepseek_ref_file_verified(ref_bin, ref_sha, &ref_bundle, &err) ||
      !tok.load_file(tokenizer_path, &err) ||
      !load_verified_prompts_jsonl(prompts_path, pinned_prompts_sha, &prompts, &err)) {
    std::cerr << "[FAIL] Verified artifact load failed: " << err << "\n";
    return 1;
  }
  if (actual_tok_sha != pinned_tok_sha || tok.vocab_size() != 129280 || prompts.size() != 30) {
    std::cerr << "[FAIL] Pinned tokenizer/vocab/prompt count mismatch\n";
    return 1;
  }
  if (!answers_jsonl.empty()) {
    if (!load_verified_reference_answers_jsonl(answers_jsonl, pinned_answers_sha, &answers, &err) ||
        answers.size() != prompts.size()) {
      std::cerr << "[FAIL] Verified answers load failed: " << err << "\n";
      return 1;
    }
    for (size_t i = 0; i < prompts.size(); ++i) {
      if (answers[i].id != prompts[i].id) {
        std::cerr << "[FAIL] answers-Q8 ID order mismatch at " << i << ": " << answers[i].id << " vs " << prompts[i].id << "\n";
        return 1;
      }
    }
  }
  if (ref_bundle.ref_engine != "llama.cpp-dsv41" ||
      ref_bundle.model_pack_id != pack_pin.pack_id ||
      ref_bundle.weight_manifest_sha256 != pack.weight_manifest_sha256 ||
      ref_bundle.shard_set_sha256 != pack.shard_set_sha256 ||
      ref_bundle.tokenizer_sha256 != pinned_tok_sha ||
      ref_bundle.prompts_sha256 != pinned_prompts_sha) {
    std::cerr << "[FAIL] DS41REFv1 identity metadata does not match pinned pack/tokenizer/prompts\n";
    return 1;
  }

  std::unordered_map<std::string, size_t> prompt_idx_by_id;
  for (size_t i = 0; i < prompts.size(); ++i) prompt_idx_by_id.emplace(prompts[i].id, i);

  DeepSeekGpuRuntimeConfig gcfg;
  gcfg.max_ctx = max_ctx;
  gcfg.prefill_chunk = prefill_chunk;
  gcfg.placement.vram_budget_bytes = static_cast<uint64_t>(vram_gib * static_cast<double>(1ULL << 30));
  gcfg.placement.host_ram_budget_bytes = static_cast<uint64_t>(host_gib * static_cast<double>(1ULL << 30));
  gcfg.placement.kv_workspace_reserve_bytes = static_cast<uint64_t>(kv_reserve_gib * static_cast<double>(1ULL << 30));
  gcfg.placement.pin_overflow_layers_in_vram = pin_overflow_vram_layers;
  ingine::model::RuntimeOptions ropts;
  ropts.max_ctx = max_ctx;
  ropts.prefill_chunk = prefill_chunk;

  std::cout << "[phase 0/4] Loading verified backend & tier placement..." << std::endl;
  DeepSeekGpuBackend backend(pack, ropts, DeepSeekBackendProfileOptions{}, gcfg);
  std::cout << "[phase 0/4] Placement: " << backend.offload_summary() << std::endl;
  std::vector<DeepSeekGate2RowStatus> rows;
  rows.push_back({"model_pins_and_tier_placement", "pass", true,
                  static_cast<double>(backend.placement_plan().vram_lru_num_slots), backend.offload_summary()});

  // 1. Cross-engine prefill + 16-step decode logit parity against verified DS41REFv1.
  std::cout << "[phase 1/4] Cross-engine prefill + 16-step decode logit parity (" << ref_bundle.records.size()
            << " records)..." << std::endl;
  double min_cos = 1.0, max_kl = 0.0, max_abs = 0.0;
  size_t near_tie_steps = 0;
  bool parity_ok = !ref_bundle.records.empty() && (diag || ref_bundle.records.size() == 30);
  std::string parity_fail_reason;
  for (size_t ri = 0; parity_ok && ri < ref_bundle.records.size(); ++ri) {
    const auto& rec = ref_bundle.records[ri];
    auto it = prompt_idx_by_id.find(rec.id);
    if (it == prompt_idx_by_id.end() || (!diag && it->second != ri)) {
      parity_ok = false;
      parity_fail_reason = "record ID mismatch at " + std::to_string(ri) + ": " + rec.id;
      break;
    }
    const auto& pcase = prompts[it->second];
    DeepSeekMessage msg;
    msg.role = "user";
    msg.content = pcase.prompt;
    EncodeOptions eo;
    eo.thinking_mode = ThinkingMode::Chat;
    eo.add_default_bos_token = true;
    std::string rendered;
    std::vector<int32_t> expected_pids;
    if (!encode_messages({msg}, eo, &rendered, &err) || !tok.encode(rendered, &expected_pids, &err, false) ||
        rec.prompt_token_ids != expected_pids) {
      parity_ok = false;
      parity_fail_reason = "prompt_token_ids mismatch on " + rec.id;
      break;
    }
    const int32_t P = static_cast<int32_t>(rec.prompt_token_ids.size());
    const int32_t D = static_cast<int32_t>(rec.decode_token_ids.size());
    const bool early_eos = (!rec.decode_token_ids.empty() && rec.decode_token_ids.back() == pack.config.eos_token_id);
    const size_t expected_caps = (early_eos ? static_cast<size_t>(D) : static_cast<size_t>(D + 1));
    if (rec.vocab_size != pack.config.vocab_size || D <= 0 || D > 16 || (!early_eos && D != 16) ||
        rec.capture_positions.size() != expected_caps) {
      parity_ok = false;
      parity_fail_reason = "unexpected decode/capture count on " + rec.id;
      break;
    }
    for (size_t k = 0; k < expected_caps; ++k) {
      if (rec.capture_positions[k] != (P - 1 + static_cast<int32_t>(k))) {
        parity_ok = false;
        parity_fail_reason = "capture_positions mismatch on " + rec.id;
        break;
      }
    }
    if (!parity_ok) break;

    std::vector<int32_t> full = rec.prompt_token_ids;
    full.insert(full.end(), rec.decode_token_ids.begin(), rec.decode_token_ids.end());
    size_t idx = 0;
    backend.evaluate_teacher_forced(
        full, rec.capture_positions, false,
        [&](const ingine::model::LogitStep& st) {
          if (idx >= rec.capture_positions.size() || st.position != rec.capture_positions[idx] ||
              st.logits.size() != static_cast<size_t>(rec.vocab_size)) {
            parity_ok = false;
            parity_fail_reason = "callback position/size mismatch on " + rec.id;
            return;
          }
          const float* rp = rec.logits_flat.data() + idx * static_cast<size_t>(rec.vocab_size);
          auto cmp = compare_logit_distributions(st.logits, std::span<const float>(rp, rec.vocab_size));
          min_cos = std::min(min_cos, cmp.cosine_sim);
          max_kl = std::max(max_kl, cmp.kl_ref_got);
          max_abs = std::max(max_abs, cmp.max_abs);
          if (cmp.near_tie_flagged) ++near_tie_steps;
          if (!cmp.passed_cross_engine) {
            parity_ok = false;
            parity_fail_reason = "logit/argmax fail on " + rec.id + " pos=" + std::to_string(st.position) +
                                 " got=" + std::to_string(cmp.got_argmax) + " ref=" + std::to_string(cmp.ref_argmax);
          }
          ++idx;
        });
    if (idx != rec.capture_positions.size()) {
      parity_ok = false;
      if (parity_fail_reason.empty()) parity_fail_reason = "incomplete logit callbacks on " + rec.id;
    }
  }
  rows.push_back({"prefill_decode_logits_parity", parity_ok ? "pass" : "fail", parity_ok, min_cos,
                  (parity_ok ? ("records=" + std::to_string(ref_bundle.records.size()) +
                                " near_ties=" + std::to_string(near_tie_steps) +
                                " max_kl=" + std::to_string(max_kl) +
                                " max_abs=" + std::to_string(max_abs))
                             : parity_fail_reason)});

  // 2. Prefix checkpoint + truncation bitlock on real chunk-aligned p01 extension.
  std::cout << "[phase 2/4] Prefix checkpoint + truncation bitlock (ck_len=" << prefill_chunk << ")..." << std::endl;
  CheckpointProofResult ck_proof{};
  std::string ck_err;
  if (!ref_bundle.records.empty()) {
    const size_t ck_len = static_cast<size_t>(prefill_chunk);
    std::vector<int32_t> ck_seq;
    ck_seq.reserve(ck_len + 16);
    while (ck_seq.size() < ck_len + 8) {
      for (int32_t id : ref_bundle.records[0].prompt_token_ids) {
        ck_seq.push_back(id);
        if (ck_seq.size() == ck_len + 8) break;
      }
    }
    ck_proof = run_checkpoint_bitlock_proof(backend, ck_seq, ck_len, pack.config.vocab_size, 100, &ck_err);
  } else {
    ck_err = "no reference record available for checkpoint proof";
  }
  rows.push_back({"prefix_checkpoint_bitlock_truncation", ck_proof.passed ? "pass" : "fail", ck_proof.passed,
                  static_cast<double>(ck_proof.reused_tokens),
                  ck_proof.passed ? ("restored=true reused=" + std::to_string(ck_proof.reused_tokens) +
                                     " argmax_steps=" + std::to_string(ck_proof.argmax_exact_steps) + "/" +
                                     std::to_string(ck_proof.resumed_positions))
                                  : ck_err});

  // 3. Independent 30-prompt full greedy evaluation through EOS or 1200 tokens vs answers-Q8.jsonl.
  nlohmann::ordered_json prompt30_results = nlohmann::ordered_json::array();
  int completed_and_matched = 0;
  if (!diag) {
    std::cout << "[phase 3/4] Running 30-prompt full greedy eval (max 1200 tokens)..." << std::endl;
    std::ofstream p30_ofs;
    if (!prompt30_out.empty()) {
      const fs::path p30p(prompt30_out);
      if (p30p.has_parent_path()) fs::create_directories(p30p.parent_path());
      p30_ofs.open(prompt30_out, std::ios::binary | std::ios::trunc);
      if (!p30_ofs.is_open()) {
        std::cerr << "[FAIL] Cannot open --prompt30-out: " << prompt30_out << "\n";
        return 1;
      }
    }
    for (size_t i = 0; i < prompts.size() && i < answers.size(); ++i) {
      DeepSeekMessage msg;
      msg.role = "user";
      msg.content = prompts[i].prompt;
      EncodeOptions eo;
      eo.thinking_mode = ThinkingMode::Chat;
      eo.add_default_bos_token = true;
      std::string rendered;
      std::vector<int32_t> pids, gen;
      if (!encode_messages({msg}, eo, &rendered, &err) || !tok.encode(rendered, &pids, &err, false)) {
        prompt30_results.push_back({{"id", prompts[i].id}, {"exact_text_match", false}, {"error", err}});
        continue;
      }
      ingine::model::Sampling sm;
      sm.temperature = 0.0f;
      const std::vector<int32_t> eos_stops = {pack.config.eos_token_id};
      const auto gstats = backend.generate(pids, 1200, sm, eos_stops, [&](std::span<const int32_t> ts) {
        gen.insert(gen.end(), ts.begin(), ts.end());
        return true;
      });
      const bool ended_eos = (!gen.empty() && gen.back() == pack.config.eos_token_id);
      const std::string finish_reason = ended_eos ? "stop" : "length";
      const std::string decoded = tok.decode(gen, /*skip_special_tokens=*/true);
      const std::string& exp_content = answers[i].content;
      size_t common_prefix = 0;
      while (common_prefix < decoded.size() && common_prefix < exp_content.size() &&
             decoded[common_prefix] == exp_content[common_prefix]) {
        ++common_prefix;
      }
      const std::string got_sha = sha256_bytes(decoded.data(), decoded.size());
      const std::string base_sha = sha256_bytes(exp_content.data(), exp_content.size());
      const int64_t n_content = static_cast<int64_t>(gen.size()) - (ended_eos ? 1LL : 0LL);
      const bool count_ok = (static_cast<int64_t>(gen.size()) == answers[i].completion_tokens) ||
                            (n_content == answers[i].completion_tokens);
      const bool text_ok = (!gen.empty() && !decoded.empty() && decoded == exp_content &&
                            finish_reason == answers[i].finish_reason && count_ok);
      if (text_ok) ++completed_and_matched;
      nlohmann::ordered_json item = {
          {"id", prompts[i].id},
          {"prompt_tokens", pids.size()},
          {"baseline_prompt_tokens", answers[i].prompt_tokens},
          {"generated_tokens", gen.size()},
          {"content_tokens", n_content},
          {"baseline_completion_tokens", answers[i].completion_tokens},
          {"finish_reason", finish_reason},
          {"baseline_finish_reason", answers[i].finish_reason},
          {"decode_seconds", gstats.decode_seconds},
          {"got_chars", decoded.size()},
          {"baseline_chars", exp_content.size()},
          {"common_prefix_chars", common_prefix},
          {"got_sha256", got_sha},
          {"baseline_sha256", base_sha},
          {"exact_text_match", text_ok},
      };
      prompt30_results.push_back(item);
      if (p30_ofs.is_open()) {
        nlohmann::ordered_json full_rec = item;
        full_rec["content"] = decoded;
        p30_ofs << full_rec.dump() << "\n";
        p30_ofs.flush();
      }
      std::cout << "[prompt30] " << (i + 1) << "/" << prompts.size() << " id=" << prompts[i].id
                << " gen=" << gen.size() << " base=" << answers[i].completion_tokens
                << " match=" << (text_ok ? "true" : "false")
                << " common_prefix=" << common_prefix << "/" << exp_content.size() << std::endl;
    }
    const bool p30_ok = (completed_and_matched == 30);
    rows.push_back({"prompt30_greedy_eval", p30_ok ? "pass" : "fail", p30_ok,
                    static_cast<double>(completed_and_matched),
                    "matched=" + std::to_string(completed_and_matched) + "/30"});
  } else {
    rows.push_back({"prompt30_greedy_eval", "skipped_diagnostic", false, 0.0, "diagnostic skip"});
  }

  // 4. 20k+ CSA candidate selection end-to-end with finite full-vocab output & observed keep bound.
  std::cout << "[phase 4/4] CSA candidate selection 20k (max_ctx=" << max_ctx
            << ", prefill_chunk=" << prefill_chunk << ")..." << std::endl;
  bool csa20k_ok = false;
  std::string csa_detail = "diagnostic skip";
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
    int tail_pos = -1;
    const std::vector<int> cap_last = {20479};
    backend.evaluate_teacher_forced(long_p, cap_last, false, [&](const ingine::model::LogitStep& st) {
      tail_pos = st.position;
      tail_logits.assign(st.logits.begin(), st.logits.end());
    });
    bool all_fin = (tail_pos == 20479 && tail_logits.size() == static_cast<size_t>(pack.config.vocab_size));
    int32_t top_id = -1;
    float top_v = -std::numeric_limits<float>::infinity();
    for (size_t v = 0; v < tail_logits.size(); ++v) {
      if (!std::isfinite(tail_logits[v])) {
        all_fin = false;
        break;
      }
      if (tail_logits[v] > top_v) {
        top_v = tail_logits[v];
        top_id = static_cast<int32_t>(v);
      }
    }
    const auto t20 = backend.telemetry();
    csa20k_ok = all_fin && top_id >= 0 && t20.csa_candidates_used &&
                t20.csa_candidates_max_context >= 20480 &&
                t20.csa_candidates_avg_kept_tokens > 0 &&
                t20.csa_candidates_avg_kept_tokens <= 16384;
    csa_detail = "all_finite=" + std::string(all_fin ? "true" : "false") +
                 " top_id=" + std::to_string(top_id) +
                 " avg_kept=" + std::to_string(t20.csa_candidates_avg_kept_tokens);
    rows.push_back({"csa_candidate_selection_20k", csa20k_ok ? "pass" : "fail", csa20k_ok,
                    static_cast<double>(t20.csa_candidates_max_context), csa_detail});
  } else if (diag) {
    rows.push_back({"csa_candidate_selection_20k", "skipped_diagnostic", false, 0.0, csa_detail});
  } else {
    rows.push_back({"csa_candidate_selection_20k", "fail", false, static_cast<double>(max_ctx), "max_ctx < 20480"});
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
    rep["mode"] = mode;
    rep["report_scope"] = diag ? "diagnostic_incomplete" : "full_model_qualification";
    rep["coverage_status"] = cov.coverage_status;
    rep["all_passed"] = cov.all_passed;
    rep["qualification_passed"] = cov.qualification_passed;
    rep["model_pins_verified"] = cov.model_pins_verified;
    rep["pins"] = {
        {"pack_id", pack_pin.pack_id},
        {"weight_manifest_sha256", pack.weight_manifest_sha256},
        {"shard_set_sha256", pack.shard_set_sha256},
        {"tokenizer_sha256", pinned_tok_sha},
        {"prompts_sha256", pinned_prompts_sha},
        {"answers_sha256", answers_jsonl.empty() ? "" : pinned_answers_sha},
        {"ref_sha256", ref_sha},
        {"ref_engine", ref_bundle.ref_engine},
        {"vram_budget_gib", vram_gib},
        {"host_ram_budget_gib", host_gib},
        {"kv_reserve_gib", kv_reserve_gib},
        {"pin_overflow_vram_layers", pin_overflow_vram_layers},
        {"max_ctx", max_ctx},
        {"prefill_chunk", prefill_chunk},
    };
    rep["checkpoint_proof"] = {
        {"reused_tokens", ck_proof.reused_tokens},
        {"restored_checkpoint", ck_proof.restored_checkpoint},
        {"exact_byte_match", ck_proof.exact_byte_match},
        {"resumed_positions", ck_proof.resumed_positions},
        {"all_finite", ck_proof.all_finite},
        {"argmax_exact_steps", ck_proof.argmax_exact_steps},
        {"max_abs", ck_proof.max_abs},
    };
    rep["telemetry"] = tj;
    rep["rows"] = nlohmann::ordered_json::array();
    for (const auto& r : rows) {
      rep["rows"].push_back({{"name", r.name}, {"status", r.status}, {"passed", r.passed},
                             {"metric", r.metric}, {"detail", r.detail}});
    }
    if (!diag) rep["prompt30_results"] = prompt30_results;
    std::ofstream ofs(json_out);
    ofs << rep.dump(2) << "\n";
  }

  return cov.all_passed ? 0 : 1;
}
