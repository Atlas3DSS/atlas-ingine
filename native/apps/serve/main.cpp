// ingine-serve: the OpenAI-compatible chat completions server (flags and defaults of `python -m ingine.server`).
#include "backends/embedding_gemma2/eg2_config.h"
#include "backends/embedding_gemma2/eg2_cpu.h"
#include "engine/fake_generator.h"
#include "engine/log.h"
#include "image/image.h"
#include "ingine/batch_spec_plan.h"
#include "ingine/generator.h"
#include "ingine/model_backend.h"
#include "ingine/persona.h"
#include "serve/auto_scale_router.h"
#include "serve/chat_server.h"
#include "serve/cli.h"
#include "serve/tandem_array.h"
#include "text/chat.h"
#ifdef INGINE_WITH_PORTABLE
#include "portable/portable_generator.h"
#include "portable/portable_model.h"
#endif

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#if defined(__linux__) && defined(INGINE_WITH_MODEL) && defined(INGINE_BACKEND_CUDA) && INGINE_BACKEND_CUDA
#include <cuda_runtime.h>
#endif

#ifdef _WIN32
#include <windows.h>
#include <atomic>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <string>
#include <thread>

namespace {

#ifdef _WIN32
std::atomic<HANDLE> g_stop_event{nullptr};

void handle_signal(int) {
  HANDLE ev = g_stop_event.load(std::memory_order_acquire);
  if (ev) ::SetEvent(ev);
}

BOOL WINAPI handle_console_ctrl(DWORD) {
  handle_signal(0);
  return TRUE;
}
#else
int g_stop_pipe[2] = {-1, -1};

void handle_signal(int) {
  const char c = 's';
  (void)!::write(g_stop_pipe[1], &c, 1);
}
#endif

// tokenizer_config.json "model_max_length" (the Python server's fallback context limit), else 1 << 20.
int tokenizer_max_length(const std::filesystem::path& model_dir) {
  std::filesystem::path cfg_path = model_dir / "tokenizer_config.json";
  std::error_code ec;
  if (!std::filesystem::is_regular_file(cfg_path, ec)) {
    const auto compat = model_dir / "tokenizer-compat" / "tokenizer_config.json";
    if (std::filesystem::is_regular_file(compat, ec)) cfg_path = compat;
  }
  std::ifstream in(cfg_path);
  if (!in) return 1 << 20;
  try {
    const auto cfg = nlohmann::json::parse(in);
    if (auto it = cfg.find("model_max_length"); it != cfg.end() && it->is_number()) {
      return int(std::min<double>(it->get<double>(), 2147483647.0));
    }
  } catch (const nlohmann::json::exception&) {
  }
  return 1 << 20;
}

// Sampling of requests that omit temperature / top_p / top_k: generation_config.json's values where present,
// else ingine's defaults (temperature 1, no top-p, no top-k).
ingine::model::Sampling generation_defaults(const std::filesystem::path& model_dir) {
  ingine::model::Sampling s;
  std::ifstream in(model_dir / "generation_config.json");
  if (!in) return s;
  try {
    const auto cfg = nlohmann::json::parse(in);
    if (auto it = cfg.find("temperature"); it != cfg.end() && it->is_number()) s.temperature = it->get<float>();
    if (auto it = cfg.find("top_p"); it != cfg.end() && it->is_number()) s.top_p = it->get<float>();
    if (auto it = cfg.find("top_k"); it != cfg.end() && it->is_number_integer()) s.top_k = std::max(0, it->get<int>());
  } catch (const nlohmann::json::exception&) {
  }
  return s;
}

#if defined(__linux__) && defined(INGINE_WITH_MODEL) && defined(INGINE_BACKEND_CUDA) && INGINE_BACKEND_CUDA
bool is_geforce_rtx_20_30_40(std::string_view name) {
  return name.find("GeForce RTX 20") != std::string_view::npos ||
         name.find("GeForce RTX 30") != std::string_view::npos ||
         name.find("GeForce RTX 40") != std::string_view::npos;
}

void maybe_log_gpu_unlock_notice(spdlog::logger& log) {
  int dev = 0;
  cudaDeviceProp prop{};
  if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return;
  const std::string_view name(prop.name);
  if (!is_geforce_rtx_20_30_40(name)) return;
  std::error_code ec;
  if (std::filesystem::exists("/sys/module/gpu_unlock", ec)) return;
  log.info("Linux GeForce RTX 20/30/40 ({}) without /sys/module/gpu_unlock: for optional multi-GPU P2P/compute tuning see external https://github.com/Zagitta/gpu-unlock (GPL-2.0, not bundled)",
           name);
}
#endif

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir, host = "127.0.0.1", ablation, dflash2_dir, draft_spec_dflash2, mmproj_path, kv_hybrid_policy,
      backend = "fast", model_id, log_level = "INFO";
  int reasoning_budget_tokens = 2048;
  std::string draft_thermal_rope = "post";
  int draft_thermal_budget = -1;
  std::string offload_mode = "auto", expert_ranking, dump_router_stats, kv_swap_dir, kv_ckpt_path, kv_ckpt_resume;
  std::string kv_cache_mode = "per_pass";
  std::string loopcd_mode = "off";
  std::string attn_requant = "off";
  std::string persona_spec, refusal_map, prompt_renderer = "ingine_chat_format_v1", cache_namespace_header;
  std::string warm_start_prompt, warm_start_file, warm_start_namespace;
  std::string verified_ledger_path, verified_ledger_mode = "auto";
  std::string pack_path, pack_allowed_root;
  std::string platos_key, platos_key_metadata;
  std::string qsa_sidecar, qsa_widen_schedule;
  int qsa_top_k = ingine::kQsaDefaultTopKTokens, qsa_block_size = 0;
  int qsa_sink_tokens = ingine::kQsaDefaultSinkTokens, qsa_local_tokens = ingine::kQsaDefaultLocalTokens;
  std::string mode = "single", devices_csv, pp_vram_caps_csv, deep_model_dir, deep_devices_csv, tandem_policy = "auto";
  std::string deep_tokenizer, deep_pins_json, deep_pin_key = "primary";
  int split_layer = 0, deep_split_layer = 0, deep_max_ctx = 8192, deep_prefill_chunk = 0, deep_lru_min_slots = 0;
  double deep_host_ram_gb = 0.0, deep_vram_gb = 0.0, deep_kv_reserve_gb = 0.0;
  bool deep_allow_unverified = false;
  int tandem_clause_min = 8, tandem_clause_max = 24;
  int port = 8003, max_ctx = 65536, prefill_chunk = 3072, max_queue = 4, max_model_len = 0, park_mb = -1,
      park_host_mb = 0;
  int max_batch = 1, max_kv_tokens = 0, loop_passes = 3;
  int offload_vram_mb = 0, offload_ram_mb = 12288, ple_cache_mb = 0, engram_cache_mb = 0, expert_swaps = 0;
  std::string ple_overlay, ngram_mode = "auto", ngram_policy = "auto";
  bool enable_paged_experts = false, no_paged_experts_precopy = false;
  int paged_experts_slots = 0, paged_experts_max_precopy = 1;
  double paged_experts_precopy_margin = 0.05;
  std::string expert_warm_atlas, expert_warm_domain = "cm";
  int vram_max_tokens = 0, vram_target_tokens = 0, ram_q4_cap_gib = 0, elastic_q_tail = 0;
  bool elastic_v3_preset = false, v3_rare_idf_selectivity = false, v3_two_hop_bridge = false;
  double v3_idf_df_power = 0.0, v3_min_idf_ratio = 0.0;
  int v3_two_hop_pass1_k = 0, continuation_halo_pages = 0, max_rehydrate_pages = 0, rehydrate_top_k = 0;
  std::string nvme_spill_file;
  int kv_vram_mb = 0, kv_ram_mb = 12288, kv_ckpt_every = 0;
  bool engine = false, fake = false, dense_fp8 = false, dense_q4 = false, kv_fp8 = false, kv_fp4v = false, kv_q4 = false, kv_paged = false, spec = false,
       no_vision = false, no_audio = false, atlas_6g = false, loop_bf16 = false, persona_probe_mode = false, no_prefix_cache = false,
       strict_dense = false, no_p2p = false;
  int portable_expert_cache_mb = 2560;
  bool auto_scale = false, auto_scale_allow_dc = false, auto_scale_phone_uses_fast_talker = false;
  std::string auto_scale_local_tier = "phone";
  std::string auto_scale_fast_talker_url, auto_scale_fast_talker_model;
  std::string auto_scale_bridge_mode = "off";
  int auto_scale_bridge_max_tokens = 28, auto_scale_bridge_timeout_ms = 3500, auto_scale_fast_talker_timeout_ms = 10000;
  std::string auto_scale_desktop_url, auto_scale_desktop_model, auto_scale_desktop_key_env;
  std::string auto_scale_home_url, auto_scale_home_model, auto_scale_home_key_env;
  std::string auto_scale_dc_url, auto_scale_dc_model, auto_scale_dc_key_env;
  int auto_scale_connect_timeout_ms = 2500, auto_scale_read_timeout_ms = 60000;
  int auto_scale_desktop_ctx = 2048, auto_scale_home_ctx = 8192, auto_scale_dc_ctx = 32768;
  bool lfg_bestfit = false, lfg_bestfit_no_snark_kill = false, lfg_bestfit_allow_remote = false;
  int lfg_bestfit_max_retries = ingine::serve::kLfgDefaultMaxRetries;
  std::string lfg_bestfit_sparse_poke = "t1_t4";
  std::string lfg_bestfit_critic_url, lfg_bestfit_critic_model, lfg_bestfit_critic_key_env;
  double lfg_bestfit_critic_threshold = ingine::serve::kLfgDefaultCriticThreshold;
  int lfg_bestfit_critic_timeout_ms = 5000;
  std::string lfg_bestfit_escalate_url, lfg_bestfit_escalate_model, lfg_bestfit_escalate_key_env;
  int lfg_bestfit_escalate_timeout_ms = 60000;
  std::string cli_loop_guard = "auto", cli_loop_action = "ban";
  int cli_loop_max_period = 512;
  bool cli_loop_strict_5gram = false, cli_loop_simhash = false;
  std::string cli_ngram_draft = "auto", cli_verified_ledger = "auto", cli_ple_overlay_mode = "auto",
              cli_kv_fork_mode = "auto";
  int image_max_tokens = 4096, max_images = 16, max_image_tokens = 32768;
  int mtp_max_concurrency = ingine::model::kDefaultMtpMaxConcurrency;
  std::string ngram_draft_mode = "off";
  int ngram_draft_min_n = 3;
  int ngram_draft_max_n = 5;
  int ngram_draft_gamma = 4;
  int ngram_draft_max_concurrency = 4;
  std::string phase1_3bpw_mode = "off";
  bool phase1_3bpw_mlp_only = false;
  bool phase1_3bpw_no_wht64 = false;
  bool phase1_telescoping_collar = false;
  bool phase1_kvarn_kv = false;
  int phase1_kvarn_sink = 8;
  int phase1_kvarn_recent = 64;
  double spec_threshold = 0.8, fake_delay = 0.02, loopcd_omega = -1.0;
  // sampling defaults; negative: from generation_config.json
  double temperature = -1, top_p = -1;
  int top_k = -1;

  ingine::serve::ArgParser ap("ingine-serve", "OpenAI-compatible chat completions server for ingine.");
  ap.option("--model-dir", "", "checkpoint dir (tokenizer + chat template)", &model_dir, {}, true);
  ap.option("--host", "", "", &host);
  ap.option("--port", "", "", &port);
  ap.flag("--engine", "serve the model with ingine", &engine);
  ap.flag("--fake", "serve canned outputs (FakeGenerator)", &fake);
  ap.exclusive({"--engine", "--fake"}, true);
  ap.option("--ablation", "", "ablation file (safetensors) applied at every visit", &ablation);
  ap.option("--persona-spec", "", "persona/mech-interp JSON spec (atlas-persona-spec/v1)", &persona_spec);
  ap.flag("--persona-probe-mode", "allow probe/unvalidated persona profiles (research & diagnostics only)",
          &persona_probe_mode);
  ap.option("--refusal-map", "", "refusal-linked unit deny-list JSON (unconditionally blocks listed units)",
            &refusal_map);
  ap.option("--prompt-renderer", "",
            "canonical prompt renderer contract checked against persona model_binding.prompt_renderer",
            &prompt_renderer);
  ap.option("--max-ctx", "",
            "Tier-1 dense GPU full-KV window (tokens). Values < 2097152 (e.g. 65536) enable Arm3 Thermal KV up to "
            "2097152 tokens unless --strict-dense; setting --max-ctx 2097152 preallocates all 2M positions in dense "
            "VRAM with Thermal KV spill disabled",
            &max_ctx);
  ap.flag("--strict-dense", "disable default Arm3 2M elastic KV and enforce dense-only --max-ctx", &strict_dense);
  ap.option("--vram-max-tokens", "",
            "Arm3 elastic KV: compact whenever active full-KV rows exceed this (default: derived from --max-ctx; "
            "must not exceed that derived value)",
            &vram_max_tokens);
  ap.option("--vram-target-tokens", "",
            "Arm3 elastic KV: compact down to at most this many active rows (default: derived; >= 1344 and at "
            "least 256 below the window maximum)",
            &vram_target_tokens);
  ap.option("--nvme-spill-file", "",
            "Arm3 elastic KV: per-request Tier-3 NVMe scratch file for cold Q4_0 pages (CRC32C-checked on read, "
            "unlinked on request close; inspect /health elastic_kv for live and persisted counts; requires "
            "--ram-q4-cap-gib and --max-ctx < 2097152)",
            &nvme_spill_file);
  ap.option("--ram-q4-cap-gib", "",
            "Arm3 elastic KV: GiB of parked Q4_0 pages (~116K parked tokens per GiB) kept in Tier-2 host RAM before "
            "further pages spill to --nvme-spill-file (0 spills every page)",
            &ram_q4_cap_gib);
  ap.option("--elastic-q-tail", "",
            "Arm3 elastic KV: explicit trailing query-tail probe tokens for cold-page retrieval (auto adapts from 24 "
            "up to 256 across final user turn / paragraph break when unset; 1..256; also via INGINE_ELASTIC_Q_TAIL)",
            &elastic_q_tail);
  ap.flag("--elastic-v3-preset",
          "Arm3 elastic KV: enable the 10M 24/24 Phase-B v3 retrieval bundle (rehydrate-top-k=4, "
          "idf-df-power=1.0, min-idf-ratio=0.45, two-hop-bridge pass1-k=3, continuation-halo-pages=1, "
          "max-rehydrate-pages=8); individual --v3-* flags override preset values",
          &elastic_v3_preset);
  ap.flag("--v3-rare-idf-selectivity",
          "Arm3 elastic KV: weight query/bridge tokens by idf/sqrt(df) (when --v3-idf-df-power is 0)",
          &v3_rare_idf_selectivity);
  ap.option("--v3-idf-df-power", "",
            "Arm3 elastic KV: rare-IDF selectivity exponent p in idf / df^p (default 0.0; 1.0 => idf/df; 0.0..4.0)",
            &v3_idf_df_power);
  ap.option("--v3-min-idf-ratio", "",
            "Arm3 elastic KV: score-knee distractor pruning floor ratio * peak_idf (default 0.0 off; 0.0..1.0)",
            &v3_min_idf_ratio);
  ap.flag("--v3-two-hop-bridge",
          "Arm3 elastic KV: enable Pass-2 rare-IDF bridge expansion from Pass-1 pages",
          &v3_two_hop_bridge);
  ap.option("--v3-two-hop-pass1-k", "",
            "Arm3 elastic KV: number of Pass-1 pages kept before Pass-2 bridge expansion (default 0 auto; 0..64)",
            &v3_two_hop_pass1_k);
  ap.option("--continuation-halo-pages", "",
            "Arm3 elastic KV: append up to N contiguous successor pages per primary/bridge hit (default 0 off; 0..8)",
            &continuation_halo_pages);
  ap.option("--max-rehydrate-pages", "",
            "Arm3 elastic KV: hard cap on total rehydrated pages including continuation halo (default 0 auto; 0..64)",
            &max_rehydrate_pages);
  ap.option("--rehydrate-top-k", "",
            "Arm3 elastic KV: primary+bridge top-K cold pages rehydrated before halo (default 8 flat, 4 preset; 1..64)",
            &rehydrate_top_k);
  ap.option("--prefill-chunk", "", "tokens per prefill chunk (default 3072; use 512 on 12 GB GPUs for 262K ctx)",
            &prefill_chunk);
  ap.option("--backend", "{fast}", "decode step implementation", &backend, {"fast"});
  ap.flag("--dense-fp8", "FP8 E4M3 dense projections and head (row scales)", &dense_fp8);
  ap.flag("--spec", "speculative decoding (DSpark mtp.safetensors, or DFlash2 with --dflash2-dir)", &spec);
  ap.option("--ngram-draft", "{off,auto,on,force_on,force_off}",
            "model-agnostic lossless suffix n-gram drafter & policy: off (default, 0-ULP bypass), auto (EWMA accept cooloff), on/force_on (forced), force_off",
            &ngram_draft_mode, {"off", "auto", "on", "force_on", "force_off"});
  ap.option("--ngram-draft-min-n", "", "minimum suffix n-gram match order (default 3; 1..8)", &ngram_draft_min_n);
  ap.option("--ngram-draft-max-n", "", "maximum suffix n-gram match order (default 5; 1..8)", &ngram_draft_max_n);
  ap.option("--ngram-draft-gamma", "", "maximum speculative draft tokens per round (default 4; 1..8)",
            &ngram_draft_gamma);
  ap.option("--ngram-draft-max-concurrency", "",
            "auto-mode active concurrency ceiling for n-gram drafting (default 4; >= 1)",
            &ngram_draft_max_concurrency);
  ap.option("--phase1-3bpw", "{off,8gon,weyl_a2}",
            "Phase 1 Alpha zero-spill 3.000 bpw LUT + PTQ WHT64 mode on qwen38-dense (default off = 0-ULP Toggle-OFF; W10-11G fail-closed PTQ guard)",
            &phase1_3bpw_mode, {"off", "8gon", "weyl_a2"});
  ap.flag("--phase1-3bpw-mlp-only",
          "Phase 1 Alpha 3.000 bpw: quantize MLP projections only (default false = all eligible layer projections)",
          &phase1_3bpw_mlp_only);
  ap.flag("--phase1-3bpw-no-wht64",
          "Phase 1 Alpha 3.000 bpw: disable PTQ block-64 Walsh-Hadamard rotation (for QAT/STE weights)",
          &phase1_3bpw_no_wht64);
  ap.flag("--phase1-telescoping-collar",
          "Phase 1 Alpha W3.5-B {5,8,12} hybrid lossless TelescopingSeedSpreader speculative collar on qwen38-dense (default off, 0 MB draft VRAM)",
          &phase1_telescoping_collar);
  ap.flag("--phase1-kvarn-kv",
          "Phase 1 Alpha W3.5-A live GPU KVarN per-channel variance-norm 3-bit full-attention KV on qwen38-dense (default off = 0-ULP Toggle-OFF; Attn-Sink+Recent BF16)",
          &phase1_kvarn_kv);
  ap.option("--phase1-kvarn-sink", "",
            "Phase 1 Alpha KVarN exact BF16 attention-sink prefix tokens (default 8; >= 0)",
            &phase1_kvarn_sink);
  ap.option("--phase1-kvarn-recent", "",
            "Phase 1 Alpha KVarN exact BF16 recent window tokens (default 64; >= 0)",
            &phase1_kvarn_recent);
  ap.option("--dflash2-dir", "", "native Apache-2.0 DFlash2DraftModel directory (config.json + model.safetensors) or GGUF (implies --spec)",
            &dflash2_dir);
  ap.option("--draft-speculative-dflash2", "",
            "alias for --dflash2-dir (Muse-Glimmer-1.5-30B DFlash-2 speculative drafter GGUF or HF directory)",
            &draft_spec_dflash2);
  ap.option("--mmproj", "", "optional Muse-Glimmer ViT-G/14 mmproj GGUF or HF directory", &mmproj_path);
  ap.option("--kv-hybrid-policy", "{dense_bf16,global_q4_local_bf16,local_q4_global_bf16,global_q4_local_q4}",
            "Muse-Glimmer 3:1 hybrid KV quantization policy (default global_q4_local_bf16)", &kv_hybrid_policy,
            {"dense_bf16", "global_q4_local_bf16", "local_q4_global_bf16", "global_q4_local_q4"});
  ap.option("--reasoning-budget", "",
            "Muse-Glimmer reasoning token budget guard preventing empty-content burnout (default 2048; 0 = off)",
            &reasoning_budget_tokens);
  ap.option("--draft-thermal-budget", "",
            "thermal-sparse drafting token budget (0 = off, overrides env; 64..4096; #1034)", &draft_thermal_budget);
  ap.option("--draft-thermal-rope", "{post,compact,window}",
            "DFlash2 thermal-sparse RoPE mode: post (default), compact, or window", &draft_thermal_rope,
            {"post", "compact", "window"});
  ap.flag("--kv-fp8", "FP8 E4M3 full-attention KV caches (half the memory; needed for 262144 positions on 32 GB)",
          &kv_fp8);
  ap.flag("--kv-fp4v", "FP8 keys + FP4 values in the TP2 batch full-attention pool (implies --kv-fp8)", &kv_fp4v);
  ap.flag("--kv-q4", "Q4_0 4-bit full-attention KV caches (9 KiB/tok per_pass, 4.5 KiB/tok last_full; SWA stays BF16)",
          &kv_q4);
  ap.option("--kv-cache-mode", "{per_pass,last_full}",
            "full-attention KV mode: per_pass (default, 8 visit slots) or last_full (opt-in L11/L17 shared across passes, 4 slots; B=1 non-spec)",
            &kv_cache_mode, {"per_pass", "last_full"});
  ap.flag("--kv-paged", "3-tier paged Q4_0 full-attention KV cache (VRAM LRU + pinned UVA RAM + NVMe SwapFile)", &kv_paged);
  ap.option("--kv-vram-mb", "", "VRAM cap in MiB for paged Q4_0 KV cache (implies --kv-paged --kv-q4)", &kv_vram_mb);
  ap.option("--kv-ram-mb", "", "pinned UVA host RAM cap in MiB for paged Q4_0 KV before NVMe SwapFile spill (default 12288)",
            &kv_ram_mb);
  ap.option("--kv-swap-dir", "", "optional directory for Tier-2 NVMe KV swap file", &kv_swap_dir);
  ap.option("--kv-ckpt-path", "", "atomic disk KV checkpoint file path (periodic & auto-resume on prefix match)",
            &kv_ckpt_path);
  ap.option("--kv-ckpt-every", "", "save atomic disk KV checkpoint every N tokens during long prefill (0 = off)",
            &kv_ckpt_every);
  ap.option("--kv-ckpt-resume", "", "explicit disk KV checkpoint file to resume from (fails loudly on mismatch)",
            &kv_ckpt_resume);
  ap.exclusive({"--kv-fp8", "--kv-q4"}, false);
  ap.flag("--atlas-6g", "6 GB VRAM tiered offload preset (offload-vram-mb=5888, dense-fp8, kv-fp8 unless kv-q4, prefill-chunk=1024, no-vision)",
          &atlas_6g);
  ap.option("--offload-vram-mb", "", "tiered MoE offloading VRAM cap in MiB (0 = off, e.g. 5888 for 6 GB GPU)",
            &offload_vram_mb);
  ap.option("--offload-ram-mb", "", "pinned host RAM cap in MiB for WARM experts (default 12288)", &offload_ram_mb);
  ap.option("--ple-cache-mb", "",
            "qwen4exp / deepseek_v4: host RAM cap in MiB for decoded-F32 PLE/Engram row cache "
            "(0 = default 524,288 rows / ~320 MiB at head_dim=160; alias: --engram-cache-mb)",
            &ple_cache_mb);
  ap.option("--engram-cache-mb", "",
            "qwen4exp / deepseek_v4: alias for --ple-cache-mb (host RAM cap in MiB for decoded-F32 Engram/PLE row cache)",
            &engram_cache_mb);
  ap.option("--ple-overlay", "",
            "qwen4exp / deepseek_v4: optional startup Room-B PLOVL01 n-gram overlay file (.pleovl binary or .json; read-only base weights)",
            &ple_overlay);
  ap.option("--ngram-mode", "{auto,native,draft,ledger,hybrid,off}",
            "n-gram acceleration/memory backend mode (default: auto; fails loud with exit 2 if unsupported)",
            &ngram_mode, {"auto", "native", "draft", "ledger", "hybrid", "off"});
  ap.option("--ngram-policy", "{auto,force_on,force_off,on,off}",
            "tri-state n-gram policy override (default: auto; force_on fails loud with exit 2 if unsupported)",
            &ngram_policy, {"auto", "force_on", "force_off", "on", "off"});
  ap.option("--offload-mode", "{auto,dma-lru,uva}", "tiered offload transport mode", &offload_mode,
            {"auto", "dma-lru", "uva"});
  ap.option("--expert-ranking", "", "optional JSON with per-layer [24][128] homology/frequency scores", &expert_ranking);
  ap.option("--dump-router-stats", "", "write observed [24][128] router hits JSON on exit", &dump_router_stats);
  ap.flag("--loop-bf16",
          "opt-in small-card knob: elide unused FP32 controller & router duplicates (-81.0 MiB VRAM, 0-ULP parity)",
          &loop_bf16);
  ap.option("--attn-requant", "{off,q5_k}",
            "opt-in small-card attention requantization for wproj+wo: off (default) or q5_k (GGML Q5_K 5.5 b/w)",
            &attn_requant, {"off", "q5_k"});
  ap.option("--expert-swaps", "",
            "opt-in bounded async GPU<->RAM HOT-promotion swap queue capacity (default 0 = static HOT + LRU; >0 requires offload and non-uva; NO expert dropping)",
            &expert_swaps);
  ap.flag("--enable-paged-experts",
          "opt-in GPU-side Paged Experts + next-layer predicted pre-copy (#815; 100% CUDA-graph capturable, default off)",
          &enable_paged_experts);
  ap.option("--paged-experts-slots", "",
            "resident GPU expert slots K per layer when --enable-paged-experts is set (0 = auto from VRAM cap or 64; 8..128)",
            &paged_experts_slots);
  ap.flag("--no-paged-experts-precopy",
          "disable next-layer predicted expert pre-copy when --enable-paged-experts is set",
          &no_paged_experts_precopy);
  ap.option("--paged-experts-max-precopy", "",
            "max predicted next-layer missing experts pre-copied per layer (default 1)",
            &paged_experts_max_precopy);
  ap.option("--paged-experts-precopy-margin", "",
            "minimum score margin above top-(k+1) required for next-layer pre-copy (default 0.05)",
            &paged_experts_precopy_margin);
  ap.option("--expert-warm-atlas", "",
            "Paper 2 expert_cleave_atlas.json (or [24][128] scores) to warm-seed initial K paged expert slots",
            &expert_warm_atlas);
  ap.option("--expert-warm-domain", "{cm,prose,all,orth_cm,orth_prose}",
            "domain energy key selected from --expert-warm-atlas (default cm)",
            &expert_warm_domain, {"cm", "prose", "all", "orth_cm", "orth_prose"});
  ap.option("--spec-threshold", "", "verify the leading drafts whose draft probability exceeds this (0 = always all 7)",
            &spec_threshold);
  ap.option("--mtp-max-concurrency", "N",
            "auto-disable batched speculative/MTP decoding when active concurrency exceeds N (default 3; 0 = always on)",
            &mtp_max_concurrency);
  ap.option("--park-mb", "",
            "device memory (MiB) for conversations displaced by another one, released when memory runs short, "
            "0 = off (default: min(3072, free memory after start-up - 4096))",
            &park_mb);
  ap.option("--park-host-mb", "",
            "pinned host RAM cap (MiB) for Tier-1 parked checkpoints (LRU eviction, graceful fallback; default 0 = off)",
            &park_host_mb);
  ap.flag("--no-prefix-cache", "disable all prefix/root/parked checkpoint reuse (cache-off parity baseline)",
          &no_prefix_cache);
  ap.option("--cache-namespace-header", "",
            "trusted proxy HTTP header isolating prefix-cache namespaces (absent/empty fails closed to bypass)",
            &cache_namespace_header);
  ap.option("--warm-start-prompt", "",
            "system prompt text pre-prefilled into the prefix cache at startup (sets warm_start=true in /health)",
            &warm_start_prompt);
  ap.option("--warm-start-file", "",
            "UTF-8 file containing a system prompt pre-prefilled into the prefix cache at startup",
            &warm_start_file);
  ap.option("--warm-start-namespace", "",
            "prefix-cache namespace for startup warm-start (required when combining warm-start with --cache-namespace-header)",
            &warm_start_namespace);
  ap.exclusive({"--warm-start-prompt", "--warm-start-file"}, false);
  ap.option("--verified-ledger", "",
            "optional Verified Ledger file (.json snapshot or live SQLite CAS .sqlite/.db) for external recall bridge",
            &verified_ledger_path);
  ap.option("--verified-ledger-mode", "{auto,on,off,force_on,force_off}",
            "default X-Ingine-Recall & Verified-Ledger policy mode: auto (default), on/force_on (require loaded ledger), or off/force_off (0-diff bypass)",
            &verified_ledger_mode, {"auto", "on", "off", "force_on", "force_off"});
  ap.option("--pack", "",
            "zero-chrome drop-in repo/docs directory or portable .ong pack auto-indexed into L1 n-gram ring -> L2 Verified Ledger -> L3 optional PLOVL01 overlay",
            &pack_path);
  ap.option("--pack-allowed-root", "",
            "optional allowed root directory constraining HTTP POST /v1/pack path loads (always forbids /etc,/proc,/sys,/dev)",
            &pack_allowed_root);
  ap.option("--platos-key", "",
            "optional Plato's Key .safetensors projection for POST /v1/embeddings (enabled per-request via platos_key=true)",
            &platos_key);
  ap.option("--platos-key-metadata", "",
            "optional sidecar JSON metadata file validated against --platos-key tensor dimensions",
            &platos_key_metadata);
  ap.option("--qsa-sidecar", "",
            "optional model-agnostic FP32 QSA indexer .safetensors sidecar for fused sparse-page decode (leaves base weights untouched)",
            &qsa_sidecar);
  ap.option("--qsa-top-k", "",
            "QSA sparse-page decode token budget K (sink + local + top-K foveal blocks; default 2048; 0 = dense)",
            &qsa_top_k);
  ap.option("--qsa-block-size", "",
            "QSA key-block compression ratio B (default 0 = read from sidecar metadata or 4)",
            &qsa_block_size);
  ap.option("--qsa-sink", "",
            "QSA pinned initial sink token count (default 16 for external sidecars, 0 for native Qwen4; >= 0)",
            &qsa_sink_tokens);
  ap.option("--qsa-local", "",
            "QSA pinned recent local window token count (default 64 for external sidecars, 0 for native Qwen4 pure top-K + tail; >= 0)",
            &qsa_local_tokens);
  ap.option("--qsa-widen-schedule", "",
            "optional Verified-Ledger widen-on-fail budget ladder for verifiable queries (e.g. 128,512,2048,dense; 0 overhead on unverifiable chat)",
            &qsa_widen_schedule);
  ap.flag("--no-vision", "text only: do not load the vision tower (saves 0.6 GB) and reject requests with images",
          &no_vision);
  ap.flag("--no-audio", "do not load the audio tower (saves 583 MiB on EmbeddingGemma 2) and reject audio inputs",
          &no_audio);
  ap.option("--image-max-tokens", "",
            "tokens of one image (one per 40x40 pixels); a larger image is reduced to fit (at most 10609)",
            &image_max_tokens);
  ap.option("--max-images", "", "images accepted in one request", &max_images);
  ap.option("--max-image-tokens", "", "image tokens accepted in one request", &max_image_tokens);
  ap.option("--fake-delay", "", "seconds per fake token", &fake_delay);
  ap.option("--model-id", "", "model name reported by the API (default: generator.model_id)", &model_id);
  ap.option("--max-queue", "", "requests allowed to wait behind the running one", &max_queue);
  ap.option("--max-batch", "", "max concurrent sequences for continuous batching (1 = single-request mode)", &max_batch);
  ap.option("--max-kv-tokens", "", "shared paged full-KV token pool capacity for --max-batch > 1 (0 = auto)", &max_kv_tokens);
  ap.flag("--no-prefix-cache", "disable prefix checkpoint caching (cache-off parity baseline for B=1 and B>1)",
          &no_prefix_cache);
  ap.option("--cache-namespace-header", "",
            "trusted proxy header scoping prefix cache per tenant (default: single trusted server scope; requests "
            "with Authorization/user/prompt_cache_key fail-closed bypass reuse when unset)",
            &cache_namespace_header);
  ap.option("--loop-passes", "", "recurrent loop passes over layers 6..17 (1..8, default 3 = 48 visits)", &loop_passes);
  ap.option("--loopcd", "{off,logits-adaptive,hidden}",
            "LoopCD loop-contrastive decoding (arXiv:2610.02185): off (default), logits-adaptive (shared-coda approximation + fused single-pass lm_head), or hidden (pre-coda Eq. 2)",
            &loopcd_mode, {"off", "logits-adaptive", "hidden"});
  ap.option("--loopcd-omega", "",
            "LoopCD contrast strength in [0, 4] (default: 0.5 for logits-adaptive, 0.3 for hidden; 0 = exact no-op control)",
            &loopcd_omega);
  ap.option("--max-model-len", "",
            "context limit (default: generator.max_model_len or tokenizer model_max_length)", &max_model_len);
  ap.option("--log-level", "", "", &log_level);
  ap.option("--temperature", "", "temperature of requests that omit it (default: generation_config.json, else 1)",
            &temperature);
  ap.option("--top-p", "", "top_p of requests that omit it (default: generation_config.json, else 1)", &top_p);
  ap.option("--top-k", "", "top_k of requests that omit it, 0 = off (default: generation_config.json, else 0)",
            &top_k);
  ap.option("--mode", "{single,tandem-array}",
            "serving mode: single (default) or tandem-array (dual-model Fast Omni + Deep PP=2 on one endpoint)",
            &mode, {"single", "tandem-array"});
  ap.option("--devices", "", "optional comma-separated CUDA device ids for primary model PP (e.g. 0,1)", &devices_csv);
  ap.option("--split-layer", "", "optional PP split layer for primary model (0 = auto-balance from live free VRAM)",
            &split_layer);
  ap.flag("--no-p2p",
          "disable CUDA P2P across pipeline-parallel hops (force pinned host staging; safe for non-passthrough IOMMU)",
          &no_p2p);
  ap.option("--pp-vram-cap-mb", "",
            "optional comma-separated per-stage VRAM caps in MiB for PP partitioning/cache sizing (e.g. 32000,32000,16000,16000)",
            &pp_vram_caps_csv);
  ap.option("--deep-model-dir", "", "deep model checkpoint dir for --mode tandem-array (e.g. Qwen3.8-Flash-Next)",
            &deep_model_dir);
  ap.option("--deep-devices", "", "comma-separated CUDA device ids for --mode tandem-array deep model (e.g. 0,1)",
            &deep_devices_csv);
  ap.option("--deep-split-layer", "",
            "PP split layer for --mode tandem-array deep model (0 = auto-balance from live free VRAM, e.g. 18 on 2x V100)",
            &deep_split_layer);
  ap.option("--deep-max-ctx", "", "context limit for --mode tandem-array deep model (default 8192)", &deep_max_ctx);
  ap.option("--deep-tokenizer", "", "optional tokenizer.json override for deep/GGUF-only model dir", &deep_tokenizer);
  ap.option("--deep-host-ram-gb", "",
            "host RAM budget in GiB for 3-tier cold experts (0 = auto MemAvailable minus 32 GiB safety reserve; "
            "400 GB DeepSeek-V4.1 NVFP4 checkpoints use ~287 GiB host RSS + ~141 GiB VRAM at full host residency)",
            &deep_host_ram_gb);
  ap.option("--deep-vram-gb", "", "VRAM budget in GiB for 3-tier dense + LRU expert pool (0 = auto free VRAM)",
            &deep_vram_gb);
  ap.option("--deep-kv-reserve-gb", "", "VRAM KV/workspace reserve in GiB for 3-tier backend (0 = auto 4 GiB)",
            &deep_kv_reserve_gb);
  ap.option("--deep-lru-min-slots", "", "minimum VRAM LRU expert triples for 3-tier backend (0 = auto >= 16)",
            &deep_lru_min_slots);
  ap.option("--deep-prefill-chunk", "", "prefill chunk size for deep backend (0 = backend default 256)",
            &deep_prefill_chunk);
  ap.option("--deep-pins-json", "",
            "JSON pin manifest for SHA-256 verified DeepSeek/GLM-5 3-tier Safetensors/GGUF pack loading "
            "(required unless --deep-allow-unverified is passed)",
            &deep_pins_json);
  ap.option("--deep-pin-key", "", "checkpoint key inside --deep-pins-json (default: primary)", &deep_pin_key);
  ap.flag("--deep-allow-unverified",
          "allow loading unpinned DeepSeek/GLM-5 3-tier Safetensors/GGUF pack without SHA-256 verification "
          "(skips shard hashing; cache reuse stays disabled)",
          &deep_allow_unverified);
  ap.option("--tandem-policy", "{auto,prefix-handoff,fast-only,deep-only,verify-escalate}",
            "routing policy for --mode tandem-array (default: auto)", &tandem_policy,
            {"auto", "prefix-handoff", "fast-only", "deep-only", "verify-escalate"});
  ap.option("--tandem-clause-min-tokens", "", "minimum fast Clause-1 tokens before clean boundary handoff (default 8)",
            &tandem_clause_min);
  ap.option("--tandem-clause-max-tokens", "", "maximum fast Clause-1 tokens before forced handoff (default 24)",
            &tandem_clause_max);
  ap.flag("--dense-q4", "portable backend: quantize dense projections + unembed to Q4_0 on upload", &dense_q4);
  ap.option("--expert-cache-mb", "", "portable backend: bounded EXL3 expert RAM LRU cache in MB (default 2560)",
            &portable_expert_cache_mb);
  ap.flag("--auto-scale",
          "OPT-IN 4-tier invisible auto-scale router (default OFF = 100% local-only, zero outbound calls; #1051)",
          &auto_scale);
  ap.flag("--auto-scale-allow-dc",
          "OPT-IN allow paid Tier-3 datacenter burst (default OFF; first two hops desktop/home_server are free)",
          &auto_scale_allow_dc);
  ap.option("--auto-scale-local-tier", "{phone,desktop,home_server,dc}",
            "local tier label for auto-scale router (default: phone)", &auto_scale_local_tier,
            {"phone", "desktop", "home_server", "dc"});
  ap.option("--auto-scale-fast-talker-url", "",
            "optional local Tier-0 0.8B Fast Talker OpenAI base URL (e.g. http://127.0.0.1:8015)",
            &auto_scale_fast_talker_url);
  ap.option("--auto-scale-fast-talker-model", "", "optional model id override for local 0.8B Fast Talker",
            &auto_scale_fast_talker_model);
  ap.flag("--auto-scale-phone-uses-fast-talker",
          "OPT-IN route simple Tier-0 phone turns to local 0.8B Fast Talker (fallback to local engine on error)",
          &auto_scale_phone_uses_fast_talker);
  ap.option("--auto-scale-fast-talker-timeout-ms", "",
            "read timeout ms for turns answered by the Fast Talker before falling back to the local engine (default 10000)",
            &auto_scale_fast_talker_timeout_ms);
  ap.option("--auto-scale-bridge-mode", "{off,seamless,lace-4th-wall}",
            "OPT-IN parallel 0.8B Fast Talker bridge during escalation (default: off)", &auto_scale_bridge_mode,
            {"off", "seamless", "lace-4th-wall"});
  ap.option("--auto-scale-bridge-max-tokens", "", "max tokens for 0.8B escalation bridge sentence (8..96, default 28)",
            &auto_scale_bridge_max_tokens);
  ap.option("--auto-scale-bridge-timeout-ms", "", "timeout ms for 0.8B escalation bridge (200..15000, default 3500)",
            &auto_scale_bridge_timeout_ms);
  ap.option("--auto-scale-desktop-url", "", "Tier-1 FREE desktop OpenAI base URL (e.g. http://192.168.1.10:8003)",
            &auto_scale_desktop_url);
  ap.option("--auto-scale-desktop-model", "", "optional model id override for Tier-1 desktop",
            &auto_scale_desktop_model);
  ap.option("--auto-scale-desktop-key-env", "", "optional env var name holding Bearer API key for Tier-1 desktop",
            &auto_scale_desktop_key_env);
  ap.option("--auto-scale-home-url", "", "Tier-2 FREE home server OpenAI base URL", &auto_scale_home_url);
  ap.option("--auto-scale-home-model", "", "optional model id override for Tier-2 home server",
            &auto_scale_home_model);
  ap.option("--auto-scale-home-key-env", "", "optional env var name holding Bearer API key for Tier-2 home server",
            &auto_scale_home_key_env);
  ap.option("--auto-scale-dc-url", "", "Tier-3 paid datacenter OpenAI base URL (requires --auto-scale-allow-dc)",
            &auto_scale_dc_url);
  ap.option("--auto-scale-dc-model", "", "optional model id override for Tier-3 datacenter", &auto_scale_dc_model);
  ap.option("--auto-scale-dc-key-env", "", "optional env var name holding Bearer API key for Tier-3 datacenter",
            &auto_scale_dc_key_env);
  ap.option("--auto-scale-connect-timeout-ms", "", "auto-scale upstream connect timeout ms (default 2500)",
            &auto_scale_connect_timeout_ms);
  ap.option("--auto-scale-read-timeout-ms", "", "auto-scale upstream read timeout ms (default 60000)",
            &auto_scale_read_timeout_ms);
  ap.option("--auto-scale-desktop-ctx", "", "prompt token threshold to escalate to desktop (default 2048)",
            &auto_scale_desktop_ctx);
  ap.option("--auto-scale-home-ctx", "", "prompt token threshold to escalate to home_server (default 8192)",
            &auto_scale_home_ctx);
  ap.option("--auto-scale-dc-ctx", "", "prompt token threshold to escalate to dc (default 32768)",
            &auto_scale_dc_ctx);
  ap.flag("--lfg-bestfit",
          "OPT-IN LFG-v1.0-BestFit live mode: Verified Ledger + Monotonic Keep-Best verify-and-retry (SNARK-Kill + "
          "full-KV T1/T4 sparse poke, r_to_w=0) + optional 1-token critic escalation (default OFF = exact 0.0 KLD parity)",
          &lfg_bestfit);
  ap.option("--lfg-bestfit-max-retries", "",
            "LFG-v1.0-BestFit maximum deterministic verify-and-retry attempts per turn (0..4, default 2)",
            &lfg_bestfit_max_retries);
  ap.flag("--lfg-bestfit-no-snark-kill",
          "disable SNARK-Kill loop/empty/CALL-frame gate inside LFG-v1.0-BestFit (default: enabled)",
          &lfg_bestfit_no_snark_kill);
  ap.option("--lfg-bestfit-sparse-poke", "{t1_t4,t1,t4,off}",
            "LFG-v1.0-BestFit non-destructive full-KV retry poke mode (default: t1_t4)",
            &lfg_bestfit_sparse_poke, {"t1_t4", "t1", "t4", "off"});
  ap.option("--lfg-bestfit-critic-url", "",
            "optional 1-token Atlas/LFG-Critic-4B OpenAI base URL (loopback-only unless --lfg-bestfit-allow-remote)",
            &lfg_bestfit_critic_url);
  ap.option("--lfg-bestfit-critic-model", "", "optional model id override for 1-token LFG critic endpoint",
            &lfg_bestfit_critic_model);
  ap.option("--lfg-bestfit-critic-key-env", "", "optional env var name holding Bearer API key for LFG critic endpoint",
            &lfg_bestfit_critic_key_env);
  ap.option("--lfg-bestfit-critic-threshold", "",
            "OOF-calibrated 1-token critic p_fail escalation threshold in [0.0, 1.0] (default 0.50)",
            &lfg_bestfit_critic_threshold);
  ap.option("--lfg-bestfit-critic-timeout-ms", "", "1-token LFG critic read timeout ms (default 5000)",
            &lfg_bestfit_critic_timeout_ms);
  ap.option("--lfg-bestfit-escalate-url", "",
            "optional stronger-tier OpenAI base URL for critic/verifier escalation (loopback-only unless --lfg-bestfit-allow-remote)",
            &lfg_bestfit_escalate_url);
  ap.option("--lfg-bestfit-escalate-model", "", "optional model id override for LFG escalation endpoint",
            &lfg_bestfit_escalate_model);
  ap.option("--lfg-bestfit-escalate-key-env", "",
            "optional env var name holding Bearer API key for LFG escalation endpoint",
            &lfg_bestfit_escalate_key_env);
  ap.option("--lfg-bestfit-escalate-timeout-ms", "", "LFG escalation read timeout ms (default 60000)",
            &lfg_bestfit_escalate_timeout_ms);
  ap.flag("--lfg-bestfit-allow-remote",
          "allow non-loopback HTTP(S) URLs for --lfg-bestfit-critic-url and --lfg-bestfit-escalate-url (default OFF)",
          &lfg_bestfit_allow_remote);
  ap.option("--loop-guard", "{auto,on,off,force_on,force_off}",
            "exact deterministic loop detector policy (default: auto; off guarantees 0-diff bypass)",
            &cli_loop_guard, {"auto", "on", "off", "force_on", "force_off"});
  ap.option("--loop-action", "{telemetry,ban,rollback,stop,escalate}",
            "loop detector action on exact cycle (default: ban, escalating to rollback/stop on re-entry)",
            &cli_loop_action, {"telemetry", "ban", "rollback", "stop", "escalate"});
  ap.option("--loop-max-period", "", "maximum exact cycle period P in tokens (1..2048, default 512)",
            &cli_loop_max_period);
  ap.flag("--loop-strict-5gram", "enable optional #1165 strict 5-gram ring loop detector", &cli_loop_strict_5gram);
  ap.flag("--loop-simhash", "enable opt-in Layer-3 latent SimHash telemetry (observability-only, never hard-stops)",
          &cli_loop_simhash);
  ap.option("--ple-overlay-mode", "{auto,on,off,force_on,force_off}",
            "tri-state policy for Room-B PLE n-gram overlay (default: auto; force_on fails loud if unsupported)",
            &cli_ple_overlay_mode, {"auto", "on", "off", "force_on", "force_off"});
  ap.option("--kv-fork-mode", "{auto,on,off,force_on,force_off}",
            "tri-state policy for KV prefix rollback/fork (default: auto; force_on fails loud if unsupported)",
            &cli_kv_fork_mode, {"auto", "on", "off", "force_on", "force_off"});
  ap.epilogue(
      "per-backend flag support (model family auto-detected from --model-dir):\n"
      "  inkling2 (Inkling-2-Mini):\n"
      "    supported:   --dense-fp8 --kv-fp8 --kv-q4 --kv-paged --kv-cache-mode {per_pass,last_full}\n"
      "                 --spec --dflash2-dir --max-batch --offload-vram-mb --atlas-6g --enable-paged-experts\n"
      "                 --loop-passes 1..8 --loopcd --park-mb --park-host-mb --ablation --persona-spec\n"
      "                 --platos-key --no-vision (elastic KV on up to 2M unless --strict-dense)\n"
      "  qwen38-dense (Qwen3.8-27B NVFP4 / BF16):\n"
      "    supported:   --max-ctx (up to 262144 dense BF16; up to 5242880 Thermal Q4 via --kv-q4 or\n"
      "                 --vram-max-tokens/--vram-target-tokens/--ram-q4-cap-gib unless --strict-dense)\n"
      "                 --dense-fp8 (auto-enabled on NVFP4; rejected on BF16) --prefill-chunk\n"
      "                 --max-batch 1..32 --park-mb --park-host-mb --no-prefix-cache --platos-key\n"
      "    unsupported: --spec --dflash2-dir --kv-fp4v --kv-paged (without --kv-vram-mb) --nvme-spill-file\n"
      "                 --kv-cache-mode last_full --offload-vram-mb --atlas-6g --max-kv-tokens\n"
      "                 --loop-passes --loopcd --loop-bf16 --attn-requant --expert-swaps\n"
      "                 --enable-paged-experts --ablation --persona-spec --refusal-map\n"
      "    example:     ingine-serve --engine --model-dir /path/to/Qwen3.8-27B-NVFP4 \\\n"
      "                   --max-ctx 65536 --dense-fp8 --park-mb 0\n"
      "  deepseek-v41-cuda (DeepSeek-V4.1-Flash Safetensors / GGUF):\n"
      "    required:    --deep-pins-json <manifest> OR explicit --deep-allow-unverified (fails fast if neither)\n"
      "    supported:   --max-ctx (default 8192; Thermal KV up to 1048576 unless --strict-dense)\n"
      "                 --prefill-chunk --max-batch 1..16 --deep-host-ram-gb --deep-vram-gb\n"
      "                 --deep-kv-reserve-gb --deep-lru-min-slots --deep-tokenizer --kv-q4\n"
      "                 --vram-max-tokens --vram-target-tokens --ram-q4-cap-gib --nvme-spill-file\n"
      "    unsupported: --spec --dflash2-dir --kv-cache-mode last_full --loop-passes --loopcd\n"
      "                 --ablation --persona-spec\n"
      "    host RAM:    400 GB NVFP4 checkpoints use ~287 GiB host RSS + ~141 GiB VRAM at full host\n"
      "                 residency (exceeds 256 GiB RAM hosts; set --deep-host-ram-gb to bound RSS).\n"
      "  glm5-cuda (GLM-5.3-Flash Safetensors / GGUF):\n"
      "    required:    --deep-pins-json <manifest> OR explicit --deep-allow-unverified (fails fast if neither)\n"
      "    supported:   --max-ctx (default 8192) --max-batch 1..32 --kv-fp8 --kv-q4 --strict-dense\n"
      "                 --park-mb --park-host-mb --deep-host-ram-gb --deep-vram-gb --deep-kv-reserve-gb\n"
      "    unsupported: --spec --nvme-spill-file --ablation --persona-spec\n"
      "  qwen4exp (Qwen3.8-Flash-Next 177B):\n"
      "    supported:   --max-ctx (default 8192) --prefill-chunk --ple-cache-mb --devices --split-layer\n"
      "                 --no-p2p --pp-vram-cap-mb\n"
      "    unsupported: --spec --max-batch > 1 --kv-cache-mode last_full --loopcd --platos-key\n"
      "                 --ablation --persona-spec\n");
  ap.parse(argc, argv);
  {
    auto read_required_env_key = [](const std::string& env_name, const char* flag_name) -> std::string {
      if (env_name.empty()) return {};
      const char* val = std::getenv(env_name.c_str());
      if (!val || val[0] == '\0') {
        throw std::invalid_argument(std::string(flag_name) + " references unset or empty environment variable '" +
                                    env_name + "'");
      }
      return std::string(val);
    };
    ingine::serve::LfgBestFitOptions eager_lfg;
    eager_lfg.enabled = lfg_bestfit;
    eager_lfg.max_retries = lfg_bestfit_max_retries;
    eager_lfg.snark_kill = !lfg_bestfit_no_snark_kill;
    try {
      if (lfg_bestfit && mode == "tandem-array") {
        throw std::invalid_argument("--lfg-bestfit cannot be combined with --mode tandem-array");
      }
      const std::string critic_key = read_required_env_key(lfg_bestfit_critic_key_env, "--lfg-bestfit-critic-key-env");
      const std::string escalate_key =
          read_required_env_key(lfg_bestfit_escalate_key_env, "--lfg-bestfit-escalate-key-env");
      eager_lfg.sparse_poke = ingine::serve::parse_lfg_sparse_poke_mode(lfg_bestfit_sparse_poke);
      eager_lfg.critic_threshold = lfg_bestfit_critic_threshold;
      eager_lfg.critic = {lfg_bestfit_critic_url, critic_key, lfg_bestfit_critic_model, 2500,
                          lfg_bestfit_critic_timeout_ms};
      eager_lfg.escalate = {lfg_bestfit_escalate_url, escalate_key, lfg_bestfit_escalate_model, 2500,
                            lfg_bestfit_escalate_timeout_ms};
      eager_lfg.allow_remote_urls = lfg_bestfit_allow_remote;
      eager_lfg.require_separate_rmsnorm_slot = true;
      ingine::serve::validate_lfg_bestfit_options(eager_lfg);
      if (lfg_bestfit_allow_remote) {
        auto warn_plain_http_key = [](const char* name, const std::string& url, const std::string& key) {
          if (!key.empty() && url.rfind("http://", 0) == 0) {
            std::cerr << "ingine-serve: warning: " << name
                      << " sends a Bearer API key over unencrypted http:// with --lfg-bestfit-allow-remote\n";
          }
        };
        warn_plain_http_key("--lfg-bestfit-critic-url", lfg_bestfit_critic_url, critic_key);
        warn_plain_http_key("--lfg-bestfit-escalate-url", lfg_bestfit_escalate_url, escalate_key);
      }
    } catch (const std::invalid_argument& e) {
      std::cerr << "ingine-serve: error: " << e.what() << "\n";
      return 2;
    }
  }
  if (cli_loop_max_period < 1 || cli_loop_max_period > 2048) {
    std::cerr << "ingine-serve: error: --loop-max-period must be in [1, 2048]\n";
    return 2;
  }
  if (mtp_max_concurrency < 0) {
    std::fprintf(stderr, "ingine-serve: error: --mtp-max-concurrency must be >= 0\n");
    return 2;
  }
  if (dflash2_dir.empty() && !draft_spec_dflash2.empty()) dflash2_dir = draft_spec_dflash2;
  if (!dflash2_dir.empty()) spec = true;
  if (!dflash2_dir.empty() && max_batch > 1) {
    std::cerr << "ingine-serve: error: --dflash2-dir currently requires --max-batch 1 (batched speculation uses DSpark BatchDrafter)\n";
    return 2;
  }
  if (image_max_tokens < 1 || image_max_tokens > ingine::image::MAX_TOKENS || max_images < 0 || max_image_tokens < 0) {
    std::cerr << "ingine-serve: error: --image-max-tokens must be in [1, " << ingine::image::MAX_TOKENS
              << "] and --max-images, --max-image-tokens at least 0\n";
    return 2;
  }
  if (loop_passes < 1 || loop_passes > 8) {
    std::cerr << "ingine-serve: error: --loop-passes must be in [1, 8]\n";
    return 2;
  }
  const auto parsed_loopcd_mode = ingine::model::parse_loopcd_mode(loopcd_mode);
  const auto parsed_attn_requant = ingine::model::parse_attn_requant_mode(attn_requant);
  ingine::model::NgramDraftConfig ngram_draft_cfg;
  try {
    const std::string nd_raw = (!pack_path.empty() && !ap.given("--ngram-draft")) ? std::string("auto") : ngram_draft_mode;
    const std::string nd_norm =
        (nd_raw == "force_on") ? "on" : ((nd_raw == "force_off") ? "off" : nd_raw);
    ngram_draft_cfg.policy = ingine::model::parse_ngram_draft_policy(nd_norm);
    ngram_draft_cfg.min_n = ngram_draft_min_n;
    ngram_draft_cfg.max_n = ngram_draft_max_n;
    ngram_draft_cfg.gamma = ngram_draft_gamma;
    ngram_draft_cfg.max_concurrency = ngram_draft_max_concurrency;
    ngram_draft_cfg.validate();
  } catch (const std::invalid_argument& e) {
    std::cerr << "ingine-serve: error: " << e.what() << "\n";
    return 2;
  }
  if (expert_swaps < 0) {
    std::cerr << "ingine-serve: error: --expert-swaps must be >= 0\n";
    return 2;
  }
  if (ap.given("--loopcd-omega") && (!std::isfinite(loopcd_omega) || loopcd_omega < 0.0 || loopcd_omega > 4.0)) {
    std::cerr << "ingine-serve: error: --loopcd-omega must be finite and in [0, 4]\n";
    return 2;
  }
  if (temperature > 2 || top_p == 0 || top_p > 1) {
    std::cerr << "ingine-serve: error: --temperature must be in [0, 2] and --top-p in (0, 1]\n";
    return 2;
  }
  const bool has_warm_start = ap.given("--warm-start-prompt") || ap.given("--warm-start-file");
  if (has_warm_start) {
    if (no_prefix_cache) {
      std::cerr << "ingine-serve: error: --warm-start-prompt/--warm-start-file cannot be combined with --no-prefix-cache\n";
      return 2;
    }
    if (!cache_namespace_header.empty() && warm_start_namespace.empty()) {
      std::cerr << "ingine-serve: error: --warm-start-prompt/--warm-start-file with --cache-namespace-header requires --warm-start-namespace\n";
      return 2;
    }
    if (cache_namespace_header.empty() && !warm_start_namespace.empty()) {
      std::cerr << "ingine-serve: error: --warm-start-namespace requires --cache-namespace-header\n";
      return 2;
    }
    if (ap.given("--warm-start-file")) {
      std::error_code ec;
      if (!std::filesystem::is_regular_file(warm_start_file, ec)) {
        std::cerr << "ingine-serve: error: --warm-start-file is not a readable regular file: '" << warm_start_file
                  << "'\n";
        return 2;
      }
      std::ifstream in(warm_start_file, std::ios::binary);
      if (!in) {
        std::cerr << "ingine-serve: error: cannot open --warm-start-file '" << warm_start_file << "'\n";
        return 2;
      }
      warm_start_prompt.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    if (warm_start_prompt.find_first_not_of(" \t\r\n") == std::string::npos) {
      std::cerr << "ingine-serve: error: warm-start system prompt must contain non-whitespace text\n";
      return 2;
    }
  } else if (!warm_start_namespace.empty()) {
    std::cerr << "ingine-serve: error: --warm-start-namespace requires --warm-start-prompt or --warm-start-file\n";
    return 2;
  }
  if (!platos_key_metadata.empty() && platos_key.empty()) {
    std::cerr << "ingine-serve: error: --platos-key-metadata requires --platos-key\n";
    return 2;
  }
#if !defined(INGINE_WITH_MODEL)
  if (enable_paged_experts) {
    std::cerr
        << "ingine-serve: error: --enable-paged-experts requires the CUDA Inkling engine (not supported in portable/CPU builds)\n";
    return 2;
  }
#endif
  if (enable_paged_experts && (spec || !dflash2_dir.empty())) {
    std::cerr << "ingine-serve: error: --enable-paged-experts is not supported with --spec / --dflash2-dir yet\n";
    return 2;
  }
  const bool tandem_mode = (mode == "tandem-array");
  const auto parsed_tandem_policy = ingine::serve::parse_tandem_policy(tandem_policy);
  std::vector<int> primary_devices;
  std::vector<int> primary_pp_vram_caps_mb;
  std::vector<int> deep_devices;
  try {
    if (!devices_csv.empty()) primary_devices = ingine::serve::parse_device_csv(devices_csv, "--devices");
    if (!pp_vram_caps_csv.empty()) {
      std::size_t pos = 0;
      while (true) {
        const std::size_t comma = pp_vram_caps_csv.find(',', pos);
        const std::string tok =
            (comma == std::string::npos) ? pp_vram_caps_csv.substr(pos) : pp_vram_caps_csv.substr(pos, comma - pos);
        if (tok.empty()) throw std::invalid_argument("--pp-vram-cap-mb contains an empty entry");
        std::size_t idx = 0;
        const long long v = std::stoll(tok, &idx, 10);
        if (idx != tok.size() || v <= 0 || v > std::numeric_limits<int>::max()) {
          throw std::invalid_argument("--pp-vram-cap-mb entries must be positive MiB integers");
        }
        primary_pp_vram_caps_mb.push_back(static_cast<int>(v));
        if (comma == std::string::npos) break;
        pos = comma + 1;
      }
    }
    if (!deep_devices_csv.empty()) deep_devices = ingine::serve::parse_device_csv(deep_devices_csv, "--deep-devices");
  } catch (const std::invalid_argument& e) {
    std::cerr << "ingine-serve: error: " << e.what() << "\n";
    return 2;
  }
  if (split_layer < 0 || deep_split_layer < 0) {
    std::cerr << "ingine-serve: error: --split-layer and --deep-split-layer must be >= 0\n";
    return 2;
  }
  ingine::model::ElasticRetrievalConfig elastic_retrieval_cfg;
  elastic_retrieval_cfg.v3_preset = elastic_v3_preset;
  elastic_retrieval_cfg.rare_idf_selectivity = v3_rare_idf_selectivity;
  if (ap.given("--v3-idf-df-power")) elastic_retrieval_cfg.idf_df_power = v3_idf_df_power;
  if (ap.given("--v3-min-idf-ratio")) elastic_retrieval_cfg.min_idf_ratio = v3_min_idf_ratio;
  elastic_retrieval_cfg.two_hop_bridge = v3_two_hop_bridge;
  if (ap.given("--v3-two-hop-pass1-k")) elastic_retrieval_cfg.two_hop_pass1_k = v3_two_hop_pass1_k;
  if (ap.given("--continuation-halo-pages")) elastic_retrieval_cfg.continuation_halo_pages = continuation_halo_pages;
  if (ap.given("--max-rehydrate-pages")) elastic_retrieval_cfg.max_rehydrate_pages = max_rehydrate_pages;
  if (ap.given("--rehydrate-top-k")) elastic_retrieval_cfg.rehydrate_top_k = rehydrate_top_k;

  const bool elastic_window_given = ap.given("--vram-max-tokens") || ap.given("--vram-target-tokens");
  const bool elastic_spill_given = ap.given("--nvme-spill-file") || ap.given("--ram-q4-cap-gib");
  const bool elastic_q_tail_given = ap.given("--elastic-q-tail");
  const bool elastic_ret_given = elastic_retrieval_cfg.any_set();
  if (elastic_window_given || elastic_spill_given || elastic_q_tail_given || elastic_ret_given) {
    std::string elastic_err = ingine::model::validate_elastic_window_values(
        ap.given("--vram-max-tokens"), vram_max_tokens, ap.given("--vram-target-tokens"), vram_target_tokens);
    if (elastic_err.empty()) {
      elastic_err = ingine::model::validate_elastic_spill_flags(nvme_spill_file, ap.given("--ram-q4-cap-gib"),
                                                                ram_q4_cap_gib);
    }
    if (elastic_err.empty()) {
      elastic_err = ingine::model::validate_elastic_q_tail_tokens(elastic_q_tail_given, elastic_q_tail);
    }
    if (elastic_err.empty()) {
      elastic_err = ingine::model::validate_elastic_retrieval_config(elastic_retrieval_cfg);
    }
    if (elastic_err.empty() && strict_dense) {
      elastic_err = "--vram-max-tokens/--vram-target-tokens/--nvme-spill-file/--ram-q4-cap-gib/--elastic-q-tail/"
                    "--elastic-v3-preset/--v3-* tune the Arm3 elastic KV path and cannot be combined with --strict-dense";
    }
    if (!elastic_err.empty()) {
      std::cerr << "ingine-serve: error: " << elastic_err << "\n";
      return 2;
    }
  }
  if (!primary_pp_vram_caps_mb.empty()) {
    const std::size_t expected_stages =
        tandem_mode ? (deep_devices.empty() ? 1u : deep_devices.size())
                    : (primary_devices.empty() ? 1u : primary_devices.size());
    if (primary_pp_vram_caps_mb.size() != expected_stages) {
      std::cerr << "ingine-serve: error: --pp-vram-cap-mb count (" << primary_pp_vram_caps_mb.size() << ") must match "
                << (tandem_mode ? "--deep-devices" : "--devices") << " count (" << expected_stages << ")\n";
      return 2;
    }
  }
  if (ple_cache_mb < 0 || engram_cache_mb < 0) {
    std::cerr << "ingine-serve: error: --ple-cache-mb / --engram-cache-mb must be >= 0\n";
    return 2;
  }
  if (ap.given("--ple-cache-mb") && ap.given("--engram-cache-mb") && ple_cache_mb != engram_cache_mb) {
    std::cerr << "ingine-serve: error: --ple-cache-mb (" << ple_cache_mb << ") and --engram-cache-mb ("
              << engram_cache_mb << ") conflict\n";
    return 2;
  }
  const bool ple_cache_given = ap.given("--ple-cache-mb") || ap.given("--engram-cache-mb");
  const int effective_ple_cache_mb = ap.given("--engram-cache-mb") ? engram_cache_mb : ple_cache_mb;
  ingine::ngram::PolicyMode parsed_ngram_policy = ingine::ngram::PolicyMode::Auto;
  std::optional<ingine::ngram::NGramBackendKind> parsed_ngram_kind;
  try {
    parsed_ngram_policy = ingine::ngram::parse_policy_mode(ngram_policy);
    parsed_ngram_kind = ingine::ngram::parse_ngram_mode_option(ngram_mode);
  } catch (const std::invalid_argument& e) {
    std::cerr << "ingine-serve: error: " << e.what() << "\n";
    return 2;
  }
  if (qsa_top_k < 0 || qsa_block_size < 0 || qsa_sink_tokens < 0 || qsa_local_tokens < 0) {
    std::cerr << "ingine-serve: error: --qsa-top-k, --qsa-block-size, --qsa-sink, and --qsa-local must be >= 0\n";
    return 2;
  }
  if (ap.given("--qsa-widen-schedule")) {
    if (qsa_widen_schedule.empty()) {
      std::cerr << "ingine-serve: error: --qsa-widen-schedule cannot be empty (e.g. 128,512,2048,dense)\n";
      return 2;
    }
    try {
      (void)ingine::QsaWidenSchedule::parse(qsa_widen_schedule);
    } catch (const std::invalid_argument& e) {
      std::cerr << "ingine-serve: error: " << e.what() << "\n";
      return 2;
    }
  }
  if (!std::isfinite(deep_host_ram_gb) || deep_host_ram_gb < 0.0 ||
      !std::isfinite(deep_vram_gb) || deep_vram_gb < 0.0 ||
      !std::isfinite(deep_kv_reserve_gb) || deep_kv_reserve_gb < 0.0 ||
      deep_lru_min_slots < 0 || deep_prefill_chunk < 0) {
    std::cerr << "ingine-serve: error: --deep-{host-ram-gb,vram-gb,kv-reserve-gb,lru-min-slots,prefill-chunk} must be finite and >= 0\n";
    return 2;
  }
  const auto gib_to_bytes = [](double gib) -> std::uint64_t {
    if (gib <= 0.0) return 0ULL;
    return static_cast<std::uint64_t>(gib * 1024.0 * 1024.0 * 1024.0);
  };
  if (tandem_mode) {
    if (deep_model_dir.empty()) {
      std::cerr << "ingine-serve: error: --mode tandem-array requires --deep-model-dir\n";
      return 2;
    }
    if (tandem_clause_min < 1 || tandem_clause_max < tandem_clause_min) {
      std::cerr << "ingine-serve: error: --tandem-clause-min-tokens must be >= 1 and <= --tandem-clause-max-tokens\n";
      return 2;
    }
    if (deep_max_ctx < 64) {
      std::cerr << "ingine-serve: error: --deep-max-ctx must be >= 64\n";
      return 2;
    }
  } else if (!deep_model_dir.empty() || !deep_devices_csv.empty() || ap.given("--deep-split-layer")) {
    std::cerr << "ingine-serve: error: --deep-model-dir/--deep-devices/--deep-split-layer require --mode tandem-array\n";
    return 2;
  }

  auto& log = ingine::engine::server_log();
  if (!ingine::engine::set_log_level(log_level)) {
    std::cerr << "ingine-serve: error: unknown level: '" << log_level << "'\n";
    return 2;
  }
#ifndef _WIN32
  std::signal(SIGPIPE, SIG_IGN);
#endif

  try {
    const ingine::persona::RefusalMap rmap = refusal_map.empty() ? ingine::persona::RefusalMap::default_map()
                                                                 : ingine::persona::RefusalMap::load(refusal_map);
    std::shared_ptr<const ingine::persona::PersonaCatalog> personas;
    if (!persona_spec.empty()) {
      ingine::persona::ModelRuntimeIdentity runtime_id;
      runtime_id.prompt_renderer = prompt_renderer;
      std::filesystem::path tmpl_path = std::filesystem::path(model_dir) / "chat_template.jinja";
      std::error_code tmpl_ec;
      if (!std::filesystem::is_regular_file(tmpl_path, tmpl_ec)) {
        const auto compat_tmpl = std::filesystem::path(model_dir) / "tokenizer-compat" / "chat_template.jinja";
        if (std::filesystem::is_regular_file(compat_tmpl, tmpl_ec)) tmpl_path = compat_tmpl;
      }
      if (std::filesystem::is_regular_file(tmpl_path, tmpl_ec)) {
        runtime_id.chat_template_sha256 = ingine::persona::sha256_file_hex(tmpl_path);
      }
      personas = std::make_shared<ingine::persona::PersonaCatalog>(
          ingine::persona::PersonaCatalog::load(persona_spec, persona_probe_mode, rmap, runtime_id));
      log.info("loaded persona spec {} ({} profile(s), default='{}', probe_mode={})",
               personas->spec_sha256.substr(0, 12), personas->profiles.size(), personas->default_profile,
               personas->probe_mode ? "on" : "off");
      for (const auto& [pname, prof] : personas->profiles) {
        if (!prof->downgrade_reason.empty()) {
          log.warn("persona '{}': downgraded to {} ({})", pname, ingine::persona::to_string(prof->effective_status),
                   prof->downgrade_reason);
        }
      }
    }

    // In --mode tandem-array, --deep-tokenizer belongs strictly to --deep-model-dir; never apply it to the primary fast model.
    const ingine::text::ChatFormat fmt =
        tandem_mode ? ingine::text::ChatFormat::load(model_dir)
                    : ingine::text::ChatFormat::load(model_dir, deep_tokenizer);
    const bool is_qwen4exp = [&]() {
      try {
        return ingine::model::detect_model_family(model_dir) == ingine::model::ModelFamily::Qwen4Exp;
      } catch (const std::exception&) {
        return false;
      }
    }();
    const bool is_qwen35 = !is_qwen4exp && (fmt.kind() == ingine::text::ChatFormatKind::Qwen3_5);
    const bool is_eg2 = (fmt.kind() == ingine::text::ChatFormatKind::EmbeddingGemma2);
    const bool is_deepseek = (fmt.kind() == ingine::text::ChatFormatKind::DeepSeekV4);
    const bool is_glm5 = (fmt.kind() == ingine::text::ChatFormatKind::Glm5);
    const bool loop_passes_explicit = ap.given("--loop-passes");
    if (is_eg2) {
      if (loop_passes_explicit) {
        throw std::invalid_argument("embedding_gemma2 is an encoder-only model and does not support --loop-passes");
      }
      if (parsed_loopcd_mode != ingine::model::LoopCdMode::Off) {
        throw std::invalid_argument("embedding_gemma2 is an encoder-only model and does not support --loopcd");
      }
      if (loop_bf16) {
        throw std::invalid_argument("embedding_gemma2 does not support --loop-bf16");
      }
      if (parsed_attn_requant != ingine::model::AttnRequantMode::Off) {
        throw std::invalid_argument("embedding_gemma2 does not support --attn-requant");
      }
      if (expert_swaps != 0 || offload_vram_mb != 0 || enable_paged_experts) {
        throw std::invalid_argument("embedding_gemma2 has no MoE experts and does not support MoE offload/paged-experts options");
      }
      if (spec || ngram_draft_cfg.enabled()) {
        throw std::invalid_argument(
            "embedding_gemma2 is an encoder-only model and does not support --spec / --ngram-draft");
      }
      if (kv_fp8 || kv_q4 || kv_paged || kv_vram_mb != 0) {
        throw std::invalid_argument("embedding_gemma2 is stateless (zero KV cache) and does not support KV cache flags");
      }
      if (!ablation.empty() || personas != nullptr || persona_probe_mode || !refusal_map.empty()) {
        throw std::invalid_argument("embedding_gemma2 does not support Inkling ablation/persona hooks");
      }
      if (!ap.given("--max-ctx")) max_ctx = 8192;
      // EmbeddingGemma 2 supports text + vision + audio natively; --no-vision / --no-audio opt out cleanly.
    }
    if (is_qwen35) {
      if (loop_passes_explicit) {
        throw std::invalid_argument(
            "qwen38-dense is a non-looped dense architecture and does not support --loop-passes");
      }
      if (parsed_loopcd_mode != ingine::model::LoopCdMode::Off) {
        throw std::invalid_argument(
            "qwen38-dense is a non-looped dense architecture and does not support --loopcd");
      }
      if (loop_bf16) {
        throw std::invalid_argument(
            "qwen38-dense is a non-looped dense architecture and does not support --loop-bf16");
      }
      if (parsed_attn_requant != ingine::model::AttnRequantMode::Off) {
        throw std::invalid_argument("qwen38-dense does not support --attn-requant");
      }
      if (expert_swaps != 0 || enable_paged_experts) {
        throw std::invalid_argument("qwen38-dense has no MoE experts and does not support --expert-swaps/--enable-paged-experts");
      }
      if (phase1_kvarn_kv && kv_fp8) {
        throw std::invalid_argument(
            "--phase1-kvarn-kv cannot be combined with --kv-fp8 (KVarN packs BF16 full-attention KV to 3-bit)");
      }
      if (phase1_kvarn_sink < 0 || phase1_kvarn_recent < 0) {
        throw std::invalid_argument("--phase1-kvarn-sink and --phase1-kvarn-recent must be >= 0");
      }
      if (!ap.given("--max-ctx")) max_ctx = 32768;
      if (!ap.given("--prefill-chunk")) prefill_chunk = 1024;
      // Phase 2 Qwen3.8 backend is text-only (ingine-serve defaults vision enabled for Inkling).
      no_vision = true;
    } else if (phase1_3bpw_mode != "off" || phase1_telescoping_collar || phase1_kvarn_kv) {
      throw std::invalid_argument(
          "--phase1-3bpw, --phase1-telescoping-collar, and --phase1-kvarn-kv are currently supported only on qwen38-dense (Qwen3.5)");
    }
    if (is_deepseek) {
      if (loop_passes_explicit) {
        throw std::invalid_argument("deepseek-v41 is a non-looped architecture and does not support --loop-passes");
      }
      if (parsed_loopcd_mode != ingine::model::LoopCdMode::Off) {
        throw std::invalid_argument("deepseek-v41 is a non-looped architecture and does not support --loopcd");
      }
      if (loop_bf16) {
        throw std::invalid_argument("deepseek-v41 does not support --loop-bf16");
      }
      if (parsed_attn_requant != ingine::model::AttnRequantMode::Off) {
        throw std::invalid_argument("deepseek-v41 does not support --attn-requant");
      }
      if (expert_swaps != 0 || enable_paged_experts) {
        throw std::invalid_argument("deepseek-v41 does not support --expert-swaps/--enable-paged-experts");
      }
      if (spec && !ngram_draft_cfg.enabled()) {
        throw std::invalid_argument(
            "deepseek-v41 does not support neural --spec without --ngram-draft (pass --ngram-draft auto|on)");
      }
      if (max_batch > 16) {
        throw std::invalid_argument("deepseek-v41 supports --max-batch 1..16");
      }
      if (!ablation.empty() || personas != nullptr || persona_probe_mode || !refusal_map.empty()) {
        throw std::invalid_argument("deepseek-v41 does not support Inkling ablation/persona hooks");
      }
      if (!ap.given("--max-ctx")) max_ctx = 8192;
      if (!ap.given("--prefill-chunk")) {
        prefill_chunk = deep_prefill_chunk > 0 ? deep_prefill_chunk : 256;
      }
      no_vision = true;
      no_audio = true;
    }
    if (is_glm5) {
      if (loop_passes_explicit) {
        throw std::invalid_argument("glm5-flash is a non-looped architecture and does not support --loop-passes");
      }
      if (parsed_loopcd_mode != ingine::model::LoopCdMode::Off) {
        throw std::invalid_argument("glm5-flash is a non-looped architecture and does not support --loopcd");
      }
      if (loop_bf16) {
        throw std::invalid_argument("glm5-flash does not support --loop-bf16");
      }
      if (parsed_attn_requant != ingine::model::AttnRequantMode::Off) {
        throw std::invalid_argument("glm5-flash does not support --attn-requant");
      }
      if (expert_swaps != 0 || enable_paged_experts) {
        throw std::invalid_argument("glm5-flash does not support --expert-swaps/--enable-paged-experts");
      }
      if (spec && !ngram_draft_cfg.enabled()) {
        throw std::invalid_argument(
            "glm5-flash does not support neural --spec without --ngram-draft (pass --ngram-draft auto|on)");
      }
      if (max_batch < 1 || max_batch > 32) {
        throw std::invalid_argument("glm5-flash requires --max-batch in [1, 32]");
      }
      if (park_mb < -1 || park_host_mb < 0) {
        throw std::invalid_argument("glm5-flash requires --park-mb >= -1 and --park-host-mb >= 0");
      }
      if (strict_dense && (kv_q4 || vram_max_tokens > 0 || vram_target_tokens > 0 || ram_q4_cap_gib > 0)) {
        throw std::invalid_argument("glm5-flash --strict-dense cannot be combined with --kv-q4 / Thermal KV options");
      }
      if (vram_max_tokens > 0 && vram_target_tokens >= vram_max_tokens) {
        throw std::invalid_argument("glm5-flash requires --vram-target-tokens < --vram-max-tokens");
      }
      if (!nvme_spill_file.empty()) {
        throw std::invalid_argument("glm5-flash does not yet support --nvme-spill-file");
      }
      if (!ablation.empty() || personas != nullptr || persona_probe_mode || !refusal_map.empty()) {
        throw std::invalid_argument("glm5-flash does not support Inkling ablation/persona hooks");
      }
      if (!ap.given("--max-ctx")) max_ctx = 8192;
      if (!ap.given("--prefill-chunk")) {
        prefill_chunk = deep_prefill_chunk > 0 ? deep_prefill_chunk : 256;
      }
      no_vision = true;
      no_audio = true;
    }
    const bool supports_native_ngram_family = (is_qwen4exp || is_deepseek);
    if (!supports_native_ngram_family && ple_cache_given) {
      std::cerr << "ingine-serve: error: --ple-cache-mb / --engram-cache-mb is only supported for qwen4exp and deepseek_v4\n";
      return 2;
    }
    if (ap.given("--ple-overlay")) {
      if (!supports_native_ngram_family) {
        std::cerr << "ingine-serve: error: --ple-overlay is only supported for qwen4exp and deepseek_v4\n";
        return 2;
      }
      if (fake) {
        std::cerr << "ingine-serve: error: --ple-overlay cannot be combined with --fake\n";
        return 2;
      }
    }
    {
      ingine::ngram::NGramCapabilities cli_ng_caps{};
      cli_ng_caps.has_native_engram_table = !fake && supports_native_ngram_family;
      cli_ng_caps.supports_plovl01_overlay = !fake && supports_native_ngram_family;
      cli_ng_caps.supports_external_ngram_draft = false;
      cli_ng_caps.supports_verified_ledger = true;
      cli_ng_caps.supports_token_logprobs = true;
      try {
        (void)ingine::ngram::resolve_ngram_policy(parsed_ngram_policy, parsed_ngram_kind, cli_ng_caps,
                                                  ap.given("--ple-overlay"));
      } catch (const std::invalid_argument& e) {
        std::cerr << "ingine-serve: error: " << e.what() << "\n";
        return 2;
      }
    }
    if (is_qwen4exp) {
      if (parsed_loopcd_mode != ingine::model::LoopCdMode::Off) {
        throw std::invalid_argument("qwen4exp does not support --loopcd");
      }
      if (loop_bf16) {
        throw std::invalid_argument("qwen4exp does not support --loop-bf16");
      }
      if (parsed_attn_requant != ingine::model::AttnRequantMode::Off) {
        throw std::invalid_argument("qwen4exp does not support --attn-requant");
      }
      if (expert_swaps != 0 || enable_paged_experts) {
        throw std::invalid_argument("qwen4exp manages MoE tiers automatically and does not use --expert-swaps/--enable-paged-experts");
      }
      if (spec && !ngram_draft_cfg.enabled()) {
        throw std::invalid_argument(
            "qwen4exp does not support neural --spec without --ngram-draft (pass --ngram-draft auto|on)");
      }
      if (max_batch > 1) {
        throw std::invalid_argument("qwen4exp requires --max-batch 1");
      }
      if (!ablation.empty() || personas != nullptr || persona_probe_mode || !refusal_map.empty()) {
        throw std::invalid_argument("qwen4exp does not support Inkling ablation/persona hooks");
      }
      if (!platos_key.empty()) {
        throw std::invalid_argument("qwen4exp does not support --platos-key");
      }
      if (ingine::model::parse_kv_cache_mode(kv_cache_mode) == ingine::model::KvCacheMode::LastFull) {
        throw std::invalid_argument("qwen4exp requires --kv-cache-mode per_pass (does not support last_full)");
      }
      if (!ap.given("--max-ctx")) max_ctx = 8192;
      if (!ap.given("--prefill-chunk")) {
        prefill_chunk = deep_prefill_chunk > 0 ? deep_prefill_chunk : 256;
      }
      no_vision = true;
      no_audio = true;
    }
    std::unique_ptr<ingine::model::Generator> generator;
    if (fake) {
      const auto parsed_kv_mode = ingine::model::parse_kv_cache_mode(kv_cache_mode);
      if (is_eg2) {
        auto eg2_cfg = ingine::backends::embedding_gemma2::Eg2Config::load(model_dir);
        auto efake = std::make_unique<ingine::engine::FakeGenerator>(
            fmt.tokenizer(), "embeddinggemma-2-fake", max_ctx, ingine::engine::FakeGenerator::Responder{}, fake_delay,
            /*loop_passes=*/1, ingine::model::KvCacheMode::PerPass, /*allow_last_full=*/false);
        efake->set_model_family("embedding_gemma2");
        efake->set_is_encoder_only(true);
        efake->set_supports_logit_masker(false);
        efake->set_supports_images(false);
        efake->set_supports_audio(false);
        efake->set_embedding_dim(eg2_cfg.embedding_dim);
        efake->set_tap_embedding_dim(eg2_cfg.hidden_size);
        efake->set_num_tap_layers(eg2_cfg.num_hidden_layers);
        efake->set_matryoshka_dims(eg2_cfg.matryoshka_dims);
        efake->set_embedding_prompt_prefixes(eg2_cfg.prompts);
        if (!platos_key.empty()) efake->load_platos_key(platos_key, platos_key_metadata);
        generator = std::move(efake);
      } else if (is_qwen35) {
        if (parsed_kv_mode != ingine::model::KvCacheMode::PerPass) {
          throw std::invalid_argument("qwen38-dense does not support --kv-cache-mode " + kv_cache_mode +
                                      " (only per_pass is supported)");
        }
        if (spec && !ngram_draft_cfg.enabled()) {
          throw std::invalid_argument(
              "qwen38-dense does not support neural --spec without --ngram-draft (pass --ngram-draft auto|on)");
        }
        if (max_batch < 1 || max_batch > 32) throw std::invalid_argument("qwen38-dense requires --max-batch in [1, 32]");
        if (kv_fp4v || (kv_paged && kv_vram_mb <= 0)) {
          throw std::invalid_argument("qwen38-dense does not support Inkling --kv-fp4v/--kv-paged options");
        }
        if (kv_fp8 && !qsa_sidecar.empty()) {
          throw std::invalid_argument("qwen38-dense --kv-fp8 cannot yet be combined with --qsa-sidecar");
        }
        if (park_mb < -1 || park_host_mb < 0) {
          throw std::invalid_argument("qwen38-dense requires --park-mb >= -1 and --park-host-mb >= 0");
        }
        if (strict_dense && (kv_q4 || vram_max_tokens > 0 || vram_target_tokens > 0 || kv_vram_mb > 0 ||
                             ram_q4_cap_gib > 0)) {
          throw std::invalid_argument("qwen38-dense --strict-dense cannot be combined with --kv-q4 / Thermal KV options");
        }
        if (!nvme_spill_file.empty()) {
          throw std::invalid_argument("qwen38-dense does not yet support --nvme-spill-file");
        }
        if (vram_max_tokens > 0 && vram_target_tokens >= vram_max_tokens) {
          throw std::invalid_argument("qwen38-dense requires --vram-target-tokens < --vram-max-tokens");
        }
        if (offload_vram_mb != 0) {
          throw std::invalid_argument("qwen38-dense does not support Inkling --offload-vram-mb");
        }
        if (!ablation.empty() || personas != nullptr || persona_probe_mode || !refusal_map.empty()) {
          throw std::invalid_argument("qwen38-dense does not support Inkling ablation/persona hooks");
        }
        const int native_ctx = tokenizer_max_length(model_dir);
        const int fake_ctx = ap.given("--max-ctx") ? max_ctx : native_ctx;
        if (fake_ctx > 5242880 || (strict_dense && fake_ctx > native_ctx)) {
          throw std::invalid_argument("qwen38-dense --max-ctx exceeds supported limit");
        }
        const bool fake_thermal =
            !strict_dense && (kv_q4 || vram_max_tokens > 0 || vram_target_tokens > 0 || kv_vram_mb > 0 ||
                              ram_q4_cap_gib > 0 || fake_ctx > native_ctx);
        const int fake_dense_ctx =
            fake_thermal ? std::min(fake_ctx, (vram_max_tokens > 0 ? vram_max_tokens : 24576)) : fake_ctx;
        auto qfake = std::make_unique<ingine::engine::FakeGenerator>(
            fmt.tokenizer(), "Qwen3.8-27B-NVFP4-fake", fake_ctx,
            ingine::engine::FakeGenerator::Responder{}, fake_delay, /*loop_passes=*/1,
            ingine::model::KvCacheMode::PerPass, /*allow_last_full=*/false);
        qfake->set_model_family("qwen3_5");
        qfake->set_supports_logit_masker(true);
        qfake->set_ngram_draft_config(ngram_draft_cfg);
        qfake->set_supports_images(false);
        qfake->set_embedding_dim(5120);
        qfake->set_num_tap_layers(64);
        if (fake_thermal) {
          qfake->configure_elastic_kv(true, fake_dense_ctx, fake_ctx);
        }
        if (!platos_key.empty()) qfake->load_platos_key(platos_key, platos_key_metadata);
        generator = std::move(qfake);
      } else if (is_deepseek) {
        auto dfake = std::make_unique<ingine::engine::FakeGenerator>(
            fmt.tokenizer(), "DeepSeek-V4.1-Flash-fake", max_ctx,
            ingine::engine::FakeGenerator::Responder{}, fake_delay, /*loop_passes=*/1,
            ingine::model::KvCacheMode::PerPass, /*allow_last_full=*/false);
        dfake->set_model_family("deepseek_v4");
        dfake->set_supports_logit_masker(false);
        dfake->set_ngram_draft_config(ngram_draft_cfg);
        dfake->set_supports_images(false);
        dfake->set_supports_audio(false);
        generator = std::move(dfake);
      } else if (is_glm5) {
        const bool fake_thermal =
            !strict_dense && (kv_q4 || vram_max_tokens > 0 || vram_target_tokens > 0 || ram_q4_cap_gib > 0);
        const int fake_dense_ctx =
            fake_thermal ? std::min(max_ctx, (vram_max_tokens > 0 ? vram_max_tokens : 65536)) : max_ctx;
        auto gfake = std::make_unique<ingine::engine::FakeGenerator>(
            fmt.tokenizer(), "GLM-5.3-Flash-fake", max_ctx,
            ingine::engine::FakeGenerator::Responder{}, fake_delay, /*loop_passes=*/1,
            ingine::model::KvCacheMode::PerPass, /*allow_last_full=*/false);
        gfake->set_model_family("glm_flash");
        gfake->set_supports_logit_masker(false);
        gfake->set_ngram_draft_config(ngram_draft_cfg);
        gfake->set_supports_images(false);
        gfake->set_supports_audio(false);
        if (fake_thermal) {
          gfake->configure_elastic_kv(true, fake_dense_ctx, max_ctx);
        }
        generator = std::move(gfake);
      } else if (is_qwen4exp) {
        const int eff_passes = loop_passes_explicit ? loop_passes : 1;
        auto q4fake = std::make_unique<ingine::engine::FakeGenerator>(
            fmt.tokenizer(), "Qwen3.8-Flash-Next-fake", max_ctx,
            ingine::engine::FakeGenerator::Responder{}, fake_delay, eff_passes,
            ingine::model::KvCacheMode::PerPass, /*allow_last_full=*/false);
        q4fake->set_model_family("qwen4exp");
        q4fake->set_supports_logit_masker(true);
        q4fake->set_ngram_draft_config(ngram_draft_cfg);
        q4fake->set_supports_images(false);
        q4fake->set_supports_audio(false);
        q4fake->set_embedding_dim(2560);
        q4fake->set_num_tap_layers(48);
        generator = std::move(q4fake);
      } else {
        if (loop_passes != 3) {
          if (parsed_kv_mode == ingine::model::KvCacheMode::LastFull) {
            throw std::invalid_argument("--loop-passes != 3 is not supported with --kv-cache-mode last_full");
          }
          if (spec) {
            throw std::invalid_argument("--loop-passes != 3 is not supported with --spec (DSpark drafter requires 3 passes)");
          }
          if (!ablation.empty()) {
            throw std::invalid_argument("--loop-passes != 3 is not supported with --ablation (48-visit ablation file)");
          }
          if (personas != nullptr || persona_probe_mode) {
            throw std::invalid_argument("--loop-passes != 3 is not supported with persona hooks (fixed 48-visit hook ABI)");
          }
          if (max_batch > 1) {
            throw std::invalid_argument("--loop-passes != 3 currently requires --max-batch 1");
          }
        }
        if (parsed_kv_mode == ingine::model::KvCacheMode::LastFull) {
          if (spec) {
            throw std::invalid_argument("--kv-cache-mode last_full cannot be combined with --spec (B=1 non-spec control)");
          }
          if (max_batch > 1) {
            throw std::invalid_argument("--kv-cache-mode last_full requires --max-batch 1 (B=1 qualification control)");
          }
        }
        if (parsed_loopcd_mode != ingine::model::LoopCdMode::Off) {
          if (loop_passes < 2) {
            throw std::invalid_argument("--loopcd requires --loop-passes >= 2");
          }
          if (parsed_kv_mode == ingine::model::KvCacheMode::LastFull) {
            throw std::invalid_argument("--loopcd requires --kv-cache-mode per_pass");
          }
          if (max_batch > 1) {
            throw std::invalid_argument("--loopcd currently requires --max-batch 1");
          }
          if (parsed_loopcd_mode == ingine::model::LoopCdMode::Hidden && !ablation.empty()) {
            throw std::invalid_argument("--loopcd hidden cannot be combined with --ablation");
          }
        }
        const int eff_offload_vram = (atlas_6g && offload_vram_mb == 0) ? 5888 : offload_vram_mb;
        if (expert_swaps > 0) {
          if (eff_offload_vram <= 0) {
            throw std::invalid_argument("--expert-swaps > 0 requires --offload-vram-mb > 0 or --atlas-6g");
          }
          if (offload_mode == "uva") {
            throw std::invalid_argument(
                "--expert-swaps > 0 is not supported with --offload-mode uva (use auto or dma-lru)");
          }
          if (max_batch > 1) {
            throw std::invalid_argument("--expert-swaps > 0 currently requires --max-batch 1");
          }
        }
        if (parsed_attn_requant != ingine::model::AttnRequantMode::Off && max_batch > 1) {
          throw std::invalid_argument("--attn-requant q5_k currently requires --max-batch 1");
        }
        const bool fake_allow_last_full =
            (loop_passes == 3) && !spec && (max_batch <= 1) && (parsed_loopcd_mode == ingine::model::LoopCdMode::Off);
        auto ifake = std::make_unique<ingine::engine::FakeGenerator>(
            fmt.tokenizer(), "Inkling-2-Mini-fake", tokenizer_max_length(model_dir),
            ingine::engine::FakeGenerator::Responder{}, fake_delay, loop_passes, parsed_kv_mode, fake_allow_last_full);
        if (max_batch <= 1 && parsed_kv_mode == ingine::model::KvCacheMode::PerPass && loop_passes == 3 && !kv_paged &&
            !kv_q4) {
          ifake->configure_elastic_kv(!strict_dense && max_ctx >= ingine::model::kElasticKvMinDenseCtx, max_ctx,
                                      ingine::model::kElasticKvDefaultMaxCtx);
        }
        ifake->set_loopcd_mode(parsed_loopcd_mode);
        ifake->set_ngram_draft_config(ngram_draft_cfg);
        ifake->set_embedding_dim(2304);
        ifake->set_num_tap_layers(6 + loop_passes * 12 + 6);
        if (!platos_key.empty()) ifake->load_platos_key(platos_key, platos_key_metadata);
        generator = std::move(ifake);
      }
    } else {
#ifdef INGINE_WITH_MODEL
      ingine::model::RuntimeOptions options;
      if (atlas_6g) {
        if (offload_vram_mb == 0) offload_vram_mb = 5888;
        dense_fp8 = true;
        if (kv_paged || kv_vram_mb > 0) kv_q4 = true;
        if (!kv_q4) kv_fp8 = true;
        no_vision = true;
        if (prefill_chunk > 1024) prefill_chunk = 1024;
        if (park_mb < 0) park_mb = 0;
        if (!kv_paged && kv_vram_mb <= 0 && max_ctx > 32768) max_ctx = 32768;
      }
      options.model_dir = model_dir;
      options.ablation = ablation;
      options.max_ctx = max_ctx;
      options.prefill_chunk = prefill_chunk;
      options.dense_fp8 = dense_fp8;
      options.kv_fp8 = kv_fp8 || kv_fp4v;
      options.kv_fp4v = kv_fp4v;
      options.kv_q4 = kv_q4;
      options.kv_cache_mode = ingine::model::parse_kv_cache_mode(kv_cache_mode);
      options.kv_paged = kv_paged || kv_vram_mb > 0;
      options.kv_vram_mb = kv_vram_mb;
      options.kv_ram_mb = kv_ram_mb;
      options.kv_swap_dir = kv_swap_dir;
      options.kv_ckpt_path = kv_ckpt_path;
      options.kv_ckpt_every = kv_ckpt_every;
      options.kv_ckpt_resume = kv_ckpt_resume;
      if (ap.given("--draft-thermal-budget") && draft_thermal_budget < 0) {
        throw std::invalid_argument("--draft-thermal-budget must be >= 0");
      }
      if (mtp_max_concurrency < 0) {
        throw std::invalid_argument("--mtp-max-concurrency must be >= 0");
      }
      options.spec = spec;
      options.ngram_draft = ngram_draft_cfg;
      options.dflash2_dir = dflash2_dir;
      options.mmproj_path = mmproj_path;
      options.kv_hybrid_policy = kv_hybrid_policy;
      options.reasoning_budget_tokens = reasoning_budget_tokens;
      options.draft_thermal_budget = ap.given("--draft-thermal-budget") ? draft_thermal_budget : -1;
      options.draft_thermal_rope = ap.given("--draft-thermal-rope") ? draft_thermal_rope : std::string{};
      options.spec_threshold = float(spec_threshold);
      options.mtp_max_concurrency = mtp_max_concurrency;
      options.park_mb = park_mb;
      options.park_host_mb = park_host_mb;
      options.prefix_cache = !no_prefix_cache;
      options.vision = !no_vision;
      options.audio = !no_audio;
      options.offload_vram_mb = offload_vram_mb;
      options.offload_ram_mb = offload_ram_mb;
      options.ple_cache_mb = effective_ple_cache_mb;
      options.ple_overlay_path = ple_overlay;
      options.ngram_policy = parsed_ngram_policy;
      options.ngram_kind = parsed_ngram_kind;
      options.offload_mode = offload_mode;
      options.expert_ranking = expert_ranking;
      options.dump_router_stats = dump_router_stats;
      options.max_batch = max_batch;
      options.max_kv_tokens = max_kv_tokens;
      options.loop_passes = loop_passes;
      options.loop_passes_explicit = loop_passes_explicit;
      options.loopcd_mode = parsed_loopcd_mode;
      options.loopcd_omega = ap.given("--loopcd-omega") ? float(loopcd_omega) : -1.0f;
      options.loop_bf16 = loop_bf16;
      options.attn_requant = parsed_attn_requant;
      options.expert_swaps = expert_swaps;
      options.enable_paged_experts = enable_paged_experts;
      options.paged_experts_slots = paged_experts_slots;
      options.paged_experts_precopy = !no_paged_experts_precopy;
      options.paged_experts_max_precopy = paged_experts_max_precopy;
      options.paged_experts_precopy_margin = float(paged_experts_precopy_margin);
      options.expert_warm_atlas = expert_warm_atlas;
      options.expert_warm_domain = expert_warm_domain;
      options.enable_persona_hooks = (personas != nullptr) || persona_probe_mode;
      options.refusal_map = refusal_map;
      options.platos_key = platos_key;
      options.platos_key_metadata = platos_key_metadata;
      options.qsa_sidecar = qsa_sidecar;
      options.qsa_top_k = qsa_top_k;
      options.qsa_top_k_explicit = ap.given("--qsa-top-k");
      options.qsa_block_size = qsa_block_size;
      options.qsa_sink_tokens = qsa_sink_tokens;
      options.qsa_local_tokens = qsa_local_tokens;
      options.qsa_sink_explicit = ap.given("--qsa-sink");
      options.qsa_local_explicit = ap.given("--qsa-local");
      options.qsa_widen_schedule = qsa_widen_schedule;
      options.device_ids = primary_devices;
      options.split_layer = split_layer;
      options.disable_p2p = no_p2p;
      if (!tandem_mode) options.pp_vram_caps_mb = primary_pp_vram_caps_mb;
      options.strict_dense = strict_dense;
      options.elastic_vram_max_tokens = ap.given("--vram-max-tokens") ? vram_max_tokens : 0;
      options.elastic_vram_target_tokens = ap.given("--vram-target-tokens") ? vram_target_tokens : 0;
      options.elastic_nvme_spill_file = nvme_spill_file;
      options.elastic_ram_q4_cap_gib = ram_q4_cap_gib;
      options.elastic_q_tail_tokens = elastic_q_tail_given ? elastic_q_tail : 0;
      options.elastic_retrieval = elastic_retrieval_cfg;
      options.deep_host_ram_budget_bytes = gib_to_bytes(deep_host_ram_gb);
      options.deep_vram_budget_bytes = gib_to_bytes(deep_vram_gb);
      options.deep_kv_reserve_bytes = gib_to_bytes(deep_kv_reserve_gb);
      options.deep_lru_min_slots = static_cast<std::uint64_t>(deep_lru_min_slots);
      options.deep_pins_json = deep_pins_json;
      options.deep_pin_key = deep_pin_key;
      options.deep_allow_unverified = deep_allow_unverified;
      options.phase1_3bpw_mode = phase1_3bpw_mode;
      options.phase1_3bpw_mlp_only = phase1_3bpw_mlp_only;
      options.phase1_3bpw_wht64 = !phase1_3bpw_no_wht64;
      options.phase1_telescoping_collar = phase1_telescoping_collar;
      options.phase1_kvarn_kv = phase1_kvarn_kv;
      options.phase1_kvarn_sink = phase1_kvarn_sink;
      options.phase1_kvarn_recent = phase1_kvarn_recent;
      generator = ingine::model::make_generator(options);
#if defined(__linux__) && defined(INGINE_BACKEND_CUDA) && INGINE_BACKEND_CUDA
      maybe_log_gpu_unlock_notice(log);
#endif
#elif defined(INGINE_WITH_PORTABLE)
      if (enable_paged_experts) {
        log.critical("--enable-paged-experts requires the CUDA Inkling engine (not supported in portable/CPU builds)");
        return 2;
      }
      if (ap.given("--ple-overlay") || parsed_ngram_policy == ingine::ngram::PolicyMode::ForceOn ||
          (parsed_ngram_kind.has_value() && *parsed_ngram_kind == ingine::ngram::NGramBackendKind::NativeEngram)) {
        log.critical("native Engram/PLOVL01 overlay and force_on require a CUDA native Engram/PLE backend (not supported in portable/CPU builds)");
        return 2;
      }
      if (is_eg2) {
        ingine::model::RuntimeOptions options;
        options.model_dir = model_dir;
        options.max_ctx = max_ctx;
        options.vision = !no_vision;
        options.audio = !no_audio;
        options.platos_key = platos_key;
        options.platos_key_metadata = platos_key_metadata;
        generator = std::make_unique<ingine::backends::embedding_gemma2::Eg2CpuBackend>(options);
      } else {
        ingine::portable::PortableConfig pcfg;
        pcfg.max_ctx = max_ctx;
        pcfg.kv_last_full = (ingine::model::parse_kv_cache_mode(kv_cache_mode) == ingine::model::KvCacheMode::LastFull);
        pcfg.kv_format = kv_q4 ? ingine::portable::PortableKvFormat::Q4_0
                               : (kv_fp8 ? ingine::portable::PortableKvFormat::Fp8
                                         : ingine::portable::PortableKvFormat::Fp8);
        pcfg.prefill_chunk = std::min(prefill_chunk, 16);
        pcfg.expert_cache_mb = static_cast<std::size_t>(std::max(64, portable_expert_cache_mb));
        pcfg.dense_q4 = dense_q4;
        auto peng = ingine::portable::PortableEngine::load(model_dir, pcfg);
        const std::string pid = model_id.empty() ? std::filesystem::path(model_dir).filename().string() : model_id;
        log.info("loaded portable engine: backend={} device={} max_ctx={} dense_q4={} expert_cache_mb={} prefix_cache={}",
                 peng->backend_name(), peng->device_name(), pcfg.max_ctx, pcfg.dense_q4, pcfg.expert_cache_mb,
                 !no_prefix_cache);
        generator = std::make_unique<ingine::portable::PortableGenerator>(std::move(peng), pid, !no_prefix_cache);
      }
#else
      if (enable_paged_experts) {
        log.critical("--enable-paged-experts requires the CUDA Inkling engine (not supported without ingine_model)");
        return 2;
      }
      if (is_eg2) {
        ingine::model::RuntimeOptions options;
        options.model_dir = model_dir;
        options.max_ctx = max_ctx;
        options.vision = !no_vision;
        options.audio = !no_audio;
        options.platos_key = platos_key;
        options.platos_key_metadata = platos_key_metadata;
        generator = std::make_unique<ingine::backends::embedding_gemma2::Eg2CpuBackend>(options);
      } else {
        log.critical("--engine: this ingine-serve was built without ingine_model (src/model)");
        return 1;
      }
#endif
    }

    ingine::serve::ServerOptions server_options;
    server_options.max_queue = max_queue;
    server_options.max_model_len = max_model_len;
    server_options.model_id = model_id;
    server_options.sampling = generation_defaults(model_dir);
    if (temperature >= 0) server_options.sampling.temperature = float(temperature);
    if (top_p >= 0) server_options.sampling.top_p = float(top_p);
    if (top_k >= 0) server_options.sampling.top_k = top_k;
    server_options.images.enabled = !no_vision;
    server_options.images.limits.max_tokens = image_max_tokens;
    server_options.images.max_images = max_images;
    server_options.images.max_total_tokens = max_image_tokens;
    server_options.personas = personas;
    server_options.cache_namespace_header = cache_namespace_header;
    server_options.warm_start_prompt = warm_start_prompt;
    server_options.warm_start_namespace = warm_start_namespace;
    server_options.verified_ledger.ledger_path = verified_ledger_path;
    const std::string vl_norm = (verified_ledger_mode == "force_on")
                                    ? "on"
                                    : ((verified_ledger_mode == "force_off") ? "off" : verified_ledger_mode);
    server_options.verified_ledger.default_mode =
        ingine::ledger::parse_recall_mode(vl_norm).value_or(ingine::ledger::RecallMode::Auto);
    if (ap.given("--loop-guard")) {
      server_options.cli_policy_defaults.loop_guard = ingine::model::parse_policy_mode(cli_loop_guard);
    }
    if (ap.given("--ngram-draft")) {
      server_options.cli_policy_defaults.ngram_draft = ingine::model::parse_policy_mode(ngram_draft_mode);
      server_options.cli_ngram_draft_explicit = true;
    } else if (!spec && pack_path.empty()) {
      // Default --ngram-draft is "off"; mirror it in CLI policy defaults unless neural --spec or --pack is active.
      server_options.cli_policy_defaults.ngram_draft = ingine::model::PolicyMode::ForceOff;
    }
    server_options.pack_path = pack_path;
    if (!pack_allowed_root.empty()) {
      if (ingine::serve::has_path_traversal(pack_allowed_root)) {
        std::cerr << "ingine-serve: error: --pack-allowed-root must not contain '..' traversal\n";
        return 2;
      }
      std::error_code ec;
      const auto canon_root = std::filesystem::canonical(pack_allowed_root, ec);
      if (ec || !std::filesystem::is_directory(canon_root, ec)) {
        std::cerr << "ingine-serve: error: --pack-allowed-root is not a readable directory: '"
                  << pack_allowed_root << "'\n";
        return 2;
      }
      if (ingine::serve::is_forbidden_http_pack_root(canon_root.string())) {
        std::cerr << "ingine-serve: error: --pack-allowed-root cannot target forbidden system root: '"
                  << canon_root.string() << "'\n";
        return 2;
      }
      server_options.pack_options.allowed_roots.push_back(canon_root);
    }
    if (ap.given("--verified-ledger-mode")) {
      server_options.cli_policy_defaults.verified_ledger = ingine::model::parse_policy_mode(verified_ledger_mode);
    }
    if (ap.given("--ple-overlay-mode")) {
      server_options.cli_policy_defaults.ple_overlay = ingine::model::parse_policy_mode(cli_ple_overlay_mode);
    }
    if (ap.given("--kv-fork-mode")) {
      server_options.cli_policy_defaults.kv_fork = ingine::model::parse_policy_mode(cli_kv_fork_mode);
    }
    server_options.cli_loop_guard_defaults.action = ingine::model::parse_loop_action(cli_loop_action);
    server_options.cli_loop_guard_defaults.max_period = cli_loop_max_period;
    server_options.cli_loop_guard_defaults.strict_5gram = cli_loop_strict_5gram;
    server_options.cli_loop_guard_defaults.enable_latent_simhash = cli_loop_simhash;
    {
      auto read_env_key = [](const std::string& env_name) -> std::string {
        if (env_name.empty()) return {};
        const char* val = std::getenv(env_name.c_str());
        return val ? std::string(val) : std::string{};
      };
      server_options.auto_scale.enabled = auto_scale;
      server_options.auto_scale.allow_paid_dc = auto_scale && auto_scale_allow_dc;
      server_options.auto_scale.local_tier = ingine::serve::parse_auto_scale_tier(auto_scale_local_tier);
      server_options.auto_scale.fast_talker = {auto_scale_fast_talker_url, {}, auto_scale_fast_talker_model,
                                               auto_scale_connect_timeout_ms, auto_scale_fast_talker_timeout_ms};
      server_options.auto_scale.phone_uses_fast_talker = auto_scale && auto_scale_phone_uses_fast_talker;
      server_options.auto_scale.bridge_mode =
          auto_scale ? ingine::serve::parse_auto_scale_bridge_mode(auto_scale_bridge_mode)
                     : ingine::serve::AutoScaleBridgeMode::Off;
      server_options.auto_scale.bridge_max_tokens = auto_scale_bridge_max_tokens;
      server_options.auto_scale.bridge_timeout_ms = auto_scale_bridge_timeout_ms;
      server_options.auto_scale.desktop = {auto_scale_desktop_url, read_env_key(auto_scale_desktop_key_env),
                                           auto_scale_desktop_model, auto_scale_connect_timeout_ms,
                                           auto_scale_read_timeout_ms};
      server_options.auto_scale.home_server = {auto_scale_home_url, read_env_key(auto_scale_home_key_env),
                                               auto_scale_home_model, auto_scale_connect_timeout_ms,
                                               auto_scale_read_timeout_ms};
      server_options.auto_scale.dc = {auto_scale_dc_url, read_env_key(auto_scale_dc_key_env),
                                      auto_scale_dc_model, auto_scale_connect_timeout_ms,
                                      auto_scale_read_timeout_ms};
      server_options.auto_scale.thresholds.desktop_prompt_tokens = auto_scale_desktop_ctx;
      server_options.auto_scale.thresholds.home_prompt_tokens = auto_scale_home_ctx;
      server_options.auto_scale.thresholds.dc_prompt_tokens = auto_scale_dc_ctx;

      server_options.lfg_bestfit.enabled = lfg_bestfit;
      server_options.lfg_bestfit.max_retries = lfg_bestfit_max_retries;
      server_options.lfg_bestfit.snark_kill = !lfg_bestfit_no_snark_kill;
      server_options.lfg_bestfit.sparse_poke = ingine::serve::parse_lfg_sparse_poke_mode(lfg_bestfit_sparse_poke);
      server_options.lfg_bestfit.critic_threshold = lfg_bestfit_critic_threshold;
      server_options.lfg_bestfit.critic = {lfg_bestfit_critic_url, read_env_key(lfg_bestfit_critic_key_env),
                                           lfg_bestfit_critic_model, 2500, lfg_bestfit_critic_timeout_ms};
      server_options.lfg_bestfit.escalate = {lfg_bestfit_escalate_url, read_env_key(lfg_bestfit_escalate_key_env),
                                             lfg_bestfit_escalate_model, 2500, lfg_bestfit_escalate_timeout_ms};
      server_options.lfg_bestfit.allow_remote_urls = lfg_bestfit_allow_remote;
      server_options.lfg_bestfit.require_separate_rmsnorm_slot = true;
    }

    // In --mode tandem-array, load Deep AFTER Fast is already resident on GPU 0 so auto-balanced PP=2 sees exact
    // remaining free VRAM on both cards (e.g. automatically selecting split_layer=18 on 2x V100!).
    std::optional<ingine::text::ChatFormat> deep_fmt;
    std::unique_ptr<ingine::model::Generator> deep_generator;
    if (tandem_mode) {
      deep_fmt.emplace(ingine::text::ChatFormat::load(deep_model_dir, deep_tokenizer));
      if (fake) {
        auto dfake = std::make_unique<ingine::engine::FakeGenerator>(
            deep_fmt->tokenizer(), "deep-tandem-fake", deep_max_ctx, ingine::engine::FakeGenerator::Responder{},
            fake_delay, /*loop_passes=*/1, ingine::model::KvCacheMode::PerPass, /*allow_last_full=*/false);
        if (deep_fmt->kind() == ingine::text::ChatFormatKind::Qwen3_5) {
          dfake->set_model_family("qwen4exp");
        } else if (deep_fmt->kind() == ingine::text::ChatFormatKind::DeepSeekV4) {
          dfake->set_model_family("deepseek_v4");
        } else if (deep_fmt->kind() == ingine::text::ChatFormatKind::Glm5) {
          dfake->set_model_family("glm_flash");
        } else {
          dfake->set_model_family("inkling2");
        }
        dfake->set_supports_logit_masker(false);
        dfake->set_supports_images(false);
        deep_generator = std::move(dfake);
      } else {
#ifdef INGINE_WITH_MODEL
        ingine::model::RuntimeOptions deep_opts;
        deep_opts.model_dir = deep_model_dir;
        deep_opts.max_ctx = deep_max_ctx;
        if (deep_prefill_chunk > 0) deep_opts.prefill_chunk = deep_prefill_chunk;
        deep_opts.prefix_cache = !no_prefix_cache;
        if (deep_fmt->kind() != ingine::text::ChatFormatKind::DeepSeekV4) {
          deep_opts.park_mb = park_mb;
        }
        deep_opts.park_host_mb = park_host_mb;
        deep_opts.strict_dense = strict_dense;
        deep_opts.elastic_q_tail_tokens = elastic_q_tail_given ? elastic_q_tail : 0;
        deep_opts.vision = false;
        deep_opts.audio = false;
        deep_opts.device_ids = deep_devices;
        deep_opts.split_layer = deep_split_layer;
        deep_opts.disable_p2p = no_p2p;
        deep_opts.pp_vram_caps_mb = primary_pp_vram_caps_mb;
        deep_opts.deep_host_ram_budget_bytes = gib_to_bytes(deep_host_ram_gb);
        deep_opts.deep_vram_budget_bytes = gib_to_bytes(deep_vram_gb);
        deep_opts.deep_kv_reserve_bytes = gib_to_bytes(deep_kv_reserve_gb);
        deep_opts.deep_lru_min_slots = static_cast<std::uint64_t>(deep_lru_min_slots);
        deep_opts.deep_pins_json = deep_pins_json;
        deep_opts.deep_pin_key = deep_pin_key;
        deep_opts.deep_allow_unverified = deep_allow_unverified;
        deep_generator = ingine::model::make_generator(deep_opts);
#else
        log.critical("--engine --mode tandem-array: this ingine-serve was built without ingine_model (src/model)");
        return 1;
#endif
      }
      server_options.tandem.enabled = true;
      server_options.tandem.deep_generator = deep_generator.get();
      server_options.tandem.deep_fmt = &*deep_fmt;
      server_options.tandem.policy = parsed_tandem_policy;
      server_options.tandem.clause_min_tokens = tandem_clause_min;
      server_options.tandem.clause_max_tokens = tandem_clause_max;
      server_options.tandem.deep_max_model_len = deep_max_ctx;
      server_options.tandem.deep_sampling = generation_defaults(deep_model_dir);
      if (temperature >= 0) server_options.tandem.deep_sampling.temperature = float(temperature);
      if (top_p >= 0) server_options.tandem.deep_sampling.top_p = float(top_p);
      if (top_k >= 0) server_options.tandem.deep_sampling.top_k = top_k;
      server_options.tandem.deep_device_ids = deep_devices;
      server_options.tandem.deep_split_layer = deep_split_layer;
    }

    log.info("default sampling: temperature {} top_p {} top_k {}", server_options.sampling.temperature,
             server_options.sampling.top_p, server_options.sampling.top_k);
    if ((elastic_window_given || elastic_spill_given) && !generator->elastic_kv_enabled()) {
      throw std::invalid_argument(
          "--vram-max-tokens/--vram-target-tokens/--nvme-spill-file/--ram-q4-cap-gib need the Arm3 elastic KV "
          "path, which this model or configuration does not enable (note: --max-ctx sizes the Tier-1 dense GPU "
          "window; pass --max-ctx < " +
          std::to_string(ingine::model::kElasticKvDefaultMaxCtx) +
          ", e.g. --max-ctx 65536, without --strict-dense to enable Thermal KV spill up to " +
          std::to_string(ingine::model::kElasticKvDefaultMaxCtx) + " tokens)");
    }
    try {
      if (server_options.pack_path.empty()) {
        auto caps = generator->policy_capabilities(/*verifiable_request=*/false);
        if (!server_options.verified_ledger.ledger_path.empty()) {
          caps.supports_verified_ledger = true;
        }
        const auto init_pol = ingine::model::resolve_all_policies(caps, server_options.cli_policy_defaults);
        if (init_pol.enabled(ingine::model::PolicyFeature::LoopGuard) &&
            server_options.cli_loop_guard_defaults.action == ingine::model::LoopAction::RollbackAndFork &&
            !init_pol.enabled(ingine::model::PolicyFeature::KvFork)) {
          throw std::invalid_argument(
              "policy conflict: --loop-action rollback requires kv_fork/rollback capability, which is disabled or unsupported");
        }
      }
    } catch (const std::invalid_argument& e) {
      std::cerr << "ingine-serve: error: " << e.what() << "\n";
      return 2;
    }
    std::unique_ptr<ingine::serve::ChatServer> server_ptr;
    try {
      server_ptr = std::make_unique<ingine::serve::ChatServer>(*generator, fmt, server_options);
    } catch (const std::invalid_argument& e) {
      std::cerr << "ingine-serve: error: " << e.what() << "\n";
      return 2;
    } catch (const nlohmann::json::exception& e) {
      std::cerr << "ingine-serve: error: " << e.what() << "\n";
      return 2;
    }
    ingine::serve::ChatServer& server = *server_ptr;
    if (!server.bind(host, port)) {
      log.critical("cannot bind {}:{}", host, port);
      return 1;
    }

#ifdef _WIN32
    HANDLE ev = ::CreateEventA(nullptr, TRUE, FALSE, nullptr);
    if (!ev) throw std::runtime_error("CreateEventA() failed");
    g_stop_event.store(ev, std::memory_order_release);
    ::SetConsoleCtrlHandler(handle_console_ctrl, TRUE);
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);
#else
    if (::pipe(g_stop_pipe) != 0) throw std::runtime_error("pipe() failed");
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);
#endif
    log.info("image input: {}", !no_vision && generator->supports_images()
                                    ? fmt::format("on (at most {} tokens per image, {} images and {} image tokens per request)",
                                                  image_max_tokens, max_images, max_image_tokens)
                                    : std::string("off"));
    log.info("serving {} on http://{}:{}/v1 (kv_mode={}, max_model_len={}, dense_max_ctx={}, repulsor=off, kv_cache_mode={}, loop_passes={}, loopcd={}, embeddings={}, platos_key={})",
             server.model_id(), host, server.port(),
             generator->elastic_kv_enabled() ? "elastic-arm3" : "dense",
             server.max_model_len(), generator->dense_max_model_len(),
             ingine::model::to_string(generator->kv_cache_mode()),
             generator->loop_passes(), ingine::model::to_string(generator->loopcd_mode()),
             generator->supports_embeddings() ? fmt::format("on(dim={},taps={})", generator->embedding_dim(),
                                                            generator->num_tap_layers())
                                              : std::string("off"),
             generator->has_platos_key() ? fmt::format("on(out_dim={})", generator->platos_key_out_dim())
                                         : std::string("off"));
    if (const auto tel = generator->elastic_kv_telemetry(); tel.has_value()) {
      const double tier1_gib = double(tel->tier1_allocated_kv_bytes) / double(1ULL << 30);
      if (tel->enabled) {
        std::string tier2_desc = "q4_cap=unlimited_within_host_ram_budget";
        if (tel->tier2_ram_q4_cap_bytes.has_value()) {
          const std::uint64_t cap_b = *tel->tier2_ram_q4_cap_bytes;
          const std::uint64_t approx_parked_toks = cap_b / ingine::model::kElasticKvQ4PayloadBytesPerToken;
          tier2_desc = fmt::format("q4_cap={:.2f} GiB (~{} parked tokens before NVMe spill)",
                                   double(cap_b) / double(1ULL << 30), approx_parked_toks);
        }
        std::string tier3_desc = "enabled=false";
        if (tel->tier3_nvme_enabled) {
          tier3_desc = fmt::format(
              "enabled=true, path={}, unlink_on_close={} (per-request scratch file deleted on close; check /health "
              "elastic_kv for live and persisted byte/page counts)",
              tel->tier3_nvme_spill_path, tel->tier3_nvme_unlink_on_close ? "true" : "false");
        }
        log.info(
            "kv_tiering: kv_mode=elastic-arm3 tier1_gpu(max_ctx={}, vram_max={}, vram_target={}, format={}, "
            "allocated={:.2f} GiB) tier2_ram({}) tier3_nvme({}) retrieval_preset={}",
            tel->tier1_max_ctx_tokens, tel->tier1_vram_max_tokens, tel->tier1_vram_target_tokens,
            tel->tier1_kv_format, tier1_gib, tier2_desc, tier3_desc, tel->retrieval_v3_preset ? "v3" : "default");
      } else {
        log.info(
            "kv_tiering: kv_mode=dense tier1_gpu(max_ctx={}, format={}, allocated={:.2f} GiB) "
            "tier2_ram(inactive) tier3_nvme(inactive) — Thermal KV spill is off because {}. To enable 3-tier "
            "Thermal KV spill up to {} tokens, size the Tier-1 GPU window below {} (e.g. --max-ctx 65536 "
            "--ram-q4-cap-gib 8 --nvme-spill-file /path/to/spill.bin).",
            tel->tier1_max_ctx_tokens, tel->tier1_kv_format, tier1_gib,
            strict_dense ? "--strict-dense was passed"
                         : (tel->tier1_max_ctx_tokens >= ingine::model::kElasticKvDefaultMaxCtx
                                ? fmt::format("--max-ctx {} preallocates the full 2M window in dense GPU VRAM",
                                              tel->tier1_max_ctx_tokens)
                                : std::string("this runtime configuration uses dense KV only")),
            ingine::model::kElasticKvDefaultMaxCtx, ingine::model::kElasticKvDefaultMaxCtx);
      }
    }
    {
      std::string id_line;
      if (!generator->backend_name().empty()) id_line += "backend=" + generator->backend_name();
      if (!generator->device_arch().empty()) {
        if (!id_line.empty()) id_line += " ";
        id_line += "selected_device_arch=" + generator->device_arch();
      }
      if (const auto sha = generator->content_sha256(); sha.has_value() && !sha->empty()) {
        if (!id_line.empty()) id_line += " ";
        id_line += "content_sha256=" + *sha;
      }
      if (!id_line.empty()) log.info("runtime identity: {}", id_line);
    }
    bool listened = true;
    std::thread listener([&] {
      listened = server.listen();
      handle_signal(0);  // the accept loop ended on its own: wake the main thread
    });
#ifdef _WIN32
    ::WaitForSingleObject(g_stop_event.load(std::memory_order_acquire), INFINITE);
    server.stop();
    listener.join();
    ::SetConsoleCtrlHandler(handle_console_ctrl, FALSE);
    std::signal(SIGINT, SIG_DFL);
    std::signal(SIGTERM, SIG_DFL);
    if (HANDLE h = g_stop_event.exchange(nullptr, std::memory_order_acq_rel)) {
      ::CloseHandle(h);
    }
#else
    char c;
    while (::read(g_stop_pipe[0], &c, 1) < 0 && errno == EINTR) {
    }
    server.stop();
    listener.join();
#endif
    if (!listened) {
      log.critical("listen failed on {}:{}", host, server.port());
      return 1;
    }
    return 0;
  } catch (const std::exception& e) {
    log.critical("{}", e.what());
    return 1;
  }
}
