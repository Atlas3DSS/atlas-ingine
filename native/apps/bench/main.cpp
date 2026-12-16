// ingine-bench: end-to-end speed, prefill tokens/s and decode tokens/s for one request (port of
// engine/bench/bench_e2e.py; same flags, lines and JSON).
//
//     ingine-bench --tokens 512 --dense-fp8
//     ingine-bench --spec --forced agentic.jsonl   (teacher-forced replay, see forced.h)
//     ingine-bench --spec --forced agentic.jsonl --forced-free 1 --temperature 1   (free generation from each
//         item's prompt for len(output) tokens at the temperature: sampled A/B, where forced acceptance by
//         equality under-counts)
#include "forced.h"
#include "ingine/batch_spec_plan.h"
#include "ingine/generator.h"
#include "ingine/model_backend.h"
#include "serve/cli.h"
#include "text/chat.h"

#include "core/gpu_compat.h"
#include <nlohmann/json.hpp>
#include <utf8proc/utf8proc.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

const std::vector<std::pair<std::string, std::string>> kPrompts = {
    {"chat", "Explain how a hash map handles collisions, with a short Python example."},
    {"code", "Write a Python module implementing an LRU cache with O(1) get/put, type hints and unit tests."},
};

const std::vector<std::string> kBatchPrompts = {
    "Explain how a hash map handles collisions, with a short Python example.",
    "Write a Python module implementing an LRU cache with O(1) get/put, type hints and unit tests.",
    "Compare B-trees and LSM-trees for write-heavy database workloads in clear bullet points.",
    "Explain how TCP congestion control (AIMD and slow start) works with a concise numeric trace.",
    "Write a C++20 lock-free single-producer single-consumer ring buffer with memory ordering comments.",
    "Explain the difference between virtual memory paging and segmentation in modern operating systems.",
    "Summarize how attention with a sliding window and periodic global layers bounds KV cache growth.",
    "Write a Python function to solve the 0/1 knapsack problem with path reconstruction and tests.",
};

std::vector<int> parse_csv_ints(const std::string& s) {
  std::vector<int> out;
  std::size_t start = 0;
  while (start < s.size()) {
    const std::size_t comma = s.find(',', start);
    const std::string tok = s.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
    if (!tok.empty()) out.push_back(std::stoi(tok));
    if (comma == std::string::npos) break;
    start = comma + 1;
  }
  return out;
}

std::vector<double> parse_csv_doubles(const std::string& s) {
  std::vector<double> out;
  std::size_t start = 0;
  while (start < s.size()) {
    const std::size_t comma = s.find(',', start);
    const std::string tok = s.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
    if (!tok.empty()) out.push_back(std::stod(tok));
    if (comma == std::string::npos) break;
    start = comma + 1;
  }
  return out;
}

// Python repr(float).
std::string py_float(double v) {
  if (std::isnan(v)) return "NaN";
  if (std::isinf(v)) return v > 0 ? "Infinity" : "-Infinity";
  char buf[64];
  auto [end, ec] = std::to_chars(buf, buf + sizeof buf, v, std::chars_format::scientific);
  std::string s(buf, end);  // [-]d[.ddd]e[+-]XX, shortest round-trip digits
  std::string sign;
  if (s[0] == '-') {
    sign = "-";
    s.erase(0, 1);
  }
  const size_t e = s.find('e');
  const int exp = std::stoi(s.substr(e + 1));
  std::string digits = s.substr(0, e);
  digits.erase(std::remove(digits.begin(), digits.end(), '.'), digits.end());
  if (exp < -4 || exp >= 16) {
    std::string mant = digits.substr(0, 1);
    if (digits.size() > 1) mant += "." + digits.substr(1);
    char ebuf[16];
    std::snprintf(ebuf, sizeof ebuf, "e%c%02d", exp < 0 ? '-' : '+', std::abs(exp));
    return sign + mant + ebuf;
  }
  std::string out;
  if (exp < 0) {
    out = "0." + std::string(size_t(-exp - 1), '0') + digits;
  } else if (size_t(exp) + 1 >= digits.size()) {
    out = digits + std::string(size_t(exp) + 1 - digits.size(), '0') + ".0";
  } else {
    out = digits.substr(0, size_t(exp) + 1) + "." + digits.substr(size_t(exp) + 1);
  }
  return sign + out;
}

// Python repr(str) of (possibly partial) UTF-8 text; invalid bytes decode to U+FFFD as in tokenizer.decode.
std::string py_repr(const std::string& text) {
  std::vector<int32_t> cps;
  const auto* p = reinterpret_cast<const utf8proc_uint8_t*>(text.data());
  utf8proc_ssize_t left = utf8proc_ssize_t(text.size());
  while (left > 0) {
    utf8proc_int32_t cp;
    utf8proc_ssize_t n = utf8proc_iterate(p, left, &cp);
    if (n <= 0) {
      cp = 0xFFFD;
      n = 1;
    }
    cps.push_back(cp);
    p += n;
    left -= n;
  }
  const bool has_single = std::find(cps.begin(), cps.end(), '\'') != cps.end();
  const bool has_double = std::find(cps.begin(), cps.end(), '"') != cps.end();
  const char quote = has_single && !has_double ? '"' : '\'';
  std::string out(1, quote);
  for (int32_t cp : cps) {
    if (cp == quote || cp == '\\') {
      out += '\\';
      out += char(cp);
    } else if (cp == '\n') {
      out += "\\n";
    } else if (cp == '\r') {
      out += "\\r";
    } else if (cp == '\t') {
      out += "\\t";
    } else {
      const utf8proc_category_t cat = utf8proc_category(cp);
      const bool printable =
          cp == ' ' || !(cat == UTF8PROC_CATEGORY_CC || cat == UTF8PROC_CATEGORY_CF || cat == UTF8PROC_CATEGORY_CS ||
                         cat == UTF8PROC_CATEGORY_CO || cat == UTF8PROC_CATEGORY_CN || cat == UTF8PROC_CATEGORY_ZL ||
                         cat == UTF8PROC_CATEGORY_ZP || cat == UTF8PROC_CATEGORY_ZS);
      if (printable) {
        utf8proc_uint8_t enc[4];
        const utf8proc_ssize_t n = utf8proc_encode_char(cp, enc);
        out.append(reinterpret_cast<const char*>(enc), size_t(n));
      } else {
        char buf[16];
        if (cp < 0x100) std::snprintf(buf, sizeof buf, "\\x%02x", cp);
        else if (cp < 0x10000) std::snprintf(buf, sizeof buf, "\\u%04x", cp);
        else std::snprintf(buf, sizeof buf, "\\U%08x", cp);
        out += buf;
      }
    }
  }
  out += quote;
  return out;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2.0;
}

std::string default_model_dir() {
  if (const char* env = std::getenv("INGINE_MODEL_DIR")) return env;
  return std::string(INGINE_REPO_DIR) + "/models/Inkling-2-Mini";
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir = default_model_dir(), backend = "fast", ablation, dflash2_dir, effort = "low", forced, forced_trace;
  std::string draft_thermal_rope = "post";
  int draft_thermal_budget = -1;
  std::string offload_mode = "auto", expert_ranking, dump_router_stats, kv_swap_dir, kv_ckpt_path, kv_ckpt_resume;
  std::string kv_cache_mode = "per_pass";
  std::string loopcd_mode = "off";
  std::string attn_requant = "off";
  std::string concurrency_csv, arrival_trace_csv;
  int max_ctx = 32768, prefill_chunk = 3072, tokens = 512, runs = 3, long_prompt = 0, prompt_tokens = 0, forced_items = 0, forced_skip = 0,
      forced_free = -1;
  int max_batch = 0, max_kv_tokens = 0, vram_limit_mb = 0, stagger_join_tokens = 0, park_mb = -1, park_host_mb = 0,
      loop_passes = 3;
  int offload_vram_mb = 0, offload_ram_mb = 12288, expert_swaps = 0;
  bool enable_paged_experts = false, no_paged_experts_precopy = false;
  int paged_experts_slots = 0, paged_experts_max_precopy = 1;
  double paged_experts_precopy_margin = 0.05;
  std::string expert_warm_atlas, expert_warm_domain = "cm";
  int kv_vram_mb = 0, kv_ram_mb = 12288, kv_ckpt_every = 0;
  bool dense_fp8 = false, kv_fp8 = false, kv_fp4v = false, kv_q4 = false, kv_paged = false, spec = false, vision = false, atlas_6g = false,
       loop_bf16 = false, ignore_eos = false, staggered = false, no_prefix_cache = false, strict_dense = false;
  int mtp_max_concurrency = ingine::model::kDefaultMtpMaxConcurrency;
  double spec_threshold = 0.8, temperature = 0.0, loopcd_omega = -1.0;

  ingine::serve::ArgParser ap("ingine-bench",
                              "End-to-end ingine speed: prefill tokens/s and greedy decode tokens/s for one or many concurrent requests.");
  ap.option("--model-dir", "", "", &model_dir);
  ap.option("--backend", "{fast}", "", &backend, {"fast"});
  ap.option("--ablation", "", "", &ablation);
  ap.option("--max-ctx", "", "", &max_ctx);
  ap.flag("--strict-dense", "disable default Arm3 2M elastic KV and enforce dense-only --max-ctx", &strict_dense);
  ap.option("--prefill-chunk", "", "tokens per prefill chunk (default 3072; 512 in offload mode / 12 GB GPUs)",
            &prefill_chunk);
  ap.option("--tokens", "", "", &tokens);
  ap.option("--runs", "", "", &runs);
  ap.option("--effort", "", "", &effort);
  ap.flag("--dense-fp8", "", &dense_fp8);
  ap.flag("--vision", "also load the vision tower", &vision);
  ap.flag("--kv-fp8", "FP8 full-attention KV caches", &kv_fp8);
  ap.flag("--kv-fp4v", "FP8 keys + FP4 values in the TP2 batch full-attention pool (implies --kv-fp8)", &kv_fp4v);
  ap.flag("--kv-q4", "Q4_0 4-bit full-attention KV caches (9 KiB/tok per_pass, 4.5 KiB/tok last_full; SWA stays BF16)", &kv_q4);
  ap.option("--kv-cache-mode", "{per_pass,last_full}",
            "full-attention KV mode: per_pass (default, 8 visit slots) or last_full (opt-in L11/L17 shared, 4 slots; B=1 non-spec)",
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
  ap.flag("--spec", "DSpark speculative decoding (or DFlash2 when --dflash2-dir is set)", &spec);
  ap.option("--dflash2-dir", "", "native Apache-2.0 DFlash2DraftModel directory (config.json + model.safetensors; implies --spec)",
            &dflash2_dir);
  ap.option("--draft-thermal-budget", "",
            "thermal-sparse drafting token budget (0 = off, overrides env; 64..4096; #1034)", &draft_thermal_budget);
  ap.option("--draft-thermal-rope", "{post,compact,window}",
            "DFlash2 thermal-sparse RoPE mode: post (default), compact, or window", &draft_thermal_rope,
            {"post", "compact", "window"});
  ap.flag("--atlas-6g", "6 GB VRAM preset (offload-vram-mb=5888, offload-ram-mb=12288, dense-fp8, kv-fp8, prefill-chunk=1024)",
          &atlas_6g);
  ap.option("--offload-vram-mb", "", "tiered MoE offloading VRAM cap in MiB (0 = off, e.g. 5888 for 6 GB GPU)",
            &offload_vram_mb);
  ap.option("--offload-ram-mb", "", "pinned host RAM cap in MiB for WARM experts (default 12288)", &offload_ram_mb);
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
  ap.option("--park-mb", "", "VRAM cap (MiB) for Tier-0 parked checkpoints (-1 = auto, 0 = off)", &park_mb);
  ap.option("--park-host-mb", "", "pinned host RAM cap (MiB) for Tier-1 parked checkpoints (default 0 = off)",
            &park_host_mb);
  ap.flag("--no-prefix-cache", "disable all prefix/root/parked checkpoint reuse (cache-off parity baseline)",
          &no_prefix_cache);
  ap.option("--temperature", "", "", &temperature);
  ap.option("--long-prompt", "", "also time prefill of a synthetic prompt of N tokens", &long_prompt);
  ap.option("--prompt-tokens", "",
            "with --concurrency: grow every request's prompt to about N tokens with a distinct document (prefill of "
            "long prompts, decode at depth)",
            &prompt_tokens);
  ap.option("--forced", "", "teacher-forced replay of the outputs in FILE (JSON lines {name, prompt, output})",
            &forced);
  ap.option("--forced-items", "", "replay at most N items of --forced", &forced_items);
  ap.option("--forced-skip", "", "skip the first N items of --forced", &forced_skip);
  ap.option("--forced-trace", "", "append every replayed item and round to FILE (JSON lines)", &forced_trace);
  ap.option("--forced-free", "", "with --forced: sample freely from each item's prompt with this seed (no replay)", &forced_free);
  ap.option("--concurrency", "", "comma-separated concurrent request counts for continuous batching (e.g. 1,4,8,16,32,64)",
            &concurrency_csv);
  ap.option("--max-batch", "", "override max batch slots (default: max of --concurrency, or 1)", &max_batch);
  ap.option("--max-kv-tokens", "", "shared paged full-KV token pool capacity (0 = auto)", &max_kv_tokens);
  ap.option("--loop-passes", "", "recurrent loop passes over layers 6..17 (1..8, default 3 = 48 visits)", &loop_passes);
  ap.option("--loopcd", "{off,logits-adaptive,hidden}",
            "LoopCD loop-contrastive decoding (arXiv:2610.02185): off (default), logits-adaptive (shared-coda approximation + fused single-pass lm_head), or hidden (pre-coda Eq. 2)",
            &loopcd_mode, {"off", "logits-adaptive", "hidden"});
  ap.option("--loopcd-omega", "",
            "LoopCD contrast strength in [0, 4] (default: 0.5 for logits-adaptive, 0.3 for hidden; 0 = exact no-op control)",
            &loopcd_omega);
  ap.option("--vram-limit-mb", "", "bound batched pool/drafter/cache allocations to this VRAM lease cap in MiB (0 = auto)",
            &vram_limit_mb);
  ap.flag("--ignore-eos", "with --concurrency: decode full --tokens per request (steady-state peak throughput)", &ignore_eos);
  ap.flag("--staggered", "with --concurrency: also run a staggered mid-generation continuous-batching arrival pass", &staggered);
  ap.option("--stagger-join-tokens", "",
            "with --staggered: exact per-request emitted-token milestone in cohort 1 that triggers cohort 2 arrival (default: tokens/4)",
            &stagger_join_tokens);
  ap.option("--arrival-trace", "",
            "with --staggered: optional comma-separated external arrival timestamps in ms (one per request 0..C-1)",
            &arrival_trace_csv);
  ap.parse(argc, argv);

  try {
    using Clock = std::chrono::steady_clock;
    const std::vector<int> concurrencies = parse_csv_ints(concurrency_csv);
    int resolved_max_batch = max_batch;
    if (!concurrencies.empty()) {
      for (int c : concurrencies) {
        if (c < 1) throw std::invalid_argument("--concurrency values must be >= 1");
        resolved_max_batch = std::max(resolved_max_batch, c);
      }
      if (resolved_max_batch == 1) resolved_max_batch = 1;
    } else if (resolved_max_batch < 1) {
      resolved_max_batch = 1;
    }

    const bool loop_passes_explicit = ap.given("--loop-passes");
    const auto parsed_loopcd_mode = ingine::model::parse_loopcd_mode(loopcd_mode);
    const auto parsed_attn_requant = ingine::model::parse_attn_requant_mode(attn_requant);
    if (expert_swaps < 0) {
      throw std::invalid_argument("--expert-swaps must be >= 0");
    }
    if (ap.given("--loopcd-omega") && (!std::isfinite(loopcd_omega) || loopcd_omega < 0.0 || loopcd_omega > 4.0)) {
      throw std::invalid_argument("--loopcd-omega must be finite and in [0, 4]");
    }
    const auto bench_family = ingine::model::detect_model_family(model_dir);
    if (bench_family == ingine::model::ModelFamily::Qwen3_5 ||
        bench_family == ingine::model::ModelFamily::Qwen4Exp) {
      if (loop_passes_explicit) {
        throw std::invalid_argument(
            "qwen38/qwen4exp is a non-looped architecture and does not support --loop-passes");
      }
      if (parsed_loopcd_mode != ingine::model::LoopCdMode::Off) {
        throw std::invalid_argument(
            "qwen38/qwen4exp is a non-looped architecture and does not support --loopcd");
      }
      if (loop_bf16) {
        throw std::invalid_argument(
            "qwen38/qwen4exp is a non-looped architecture and does not support --loop-bf16");
      }
      if (parsed_attn_requant != ingine::model::AttnRequantMode::Off) {
        throw std::invalid_argument("qwen38/qwen4exp does not support --attn-requant");
      }
      if (expert_swaps != 0) {
        throw std::invalid_argument("qwen38/qwen4exp does not support --expert-swaps");
      }
      if (!ap.given("--max-ctx")) max_ctx = 8192;
      if (!ap.given("--prefill-chunk")) prefill_chunk = 256;
    }

    cudaFree(nullptr);  // create the context before measuring the model's memory
    struct VramTracker {
      size_t total = 0;
      size_t free_before_load = 0;
      size_t free_after_load = 0;
      size_t min_free = 0;
      void init() {
        cudaMemGetInfo(&free_before_load, &total);
        free_after_load = free_before_load;
        min_free = free_before_load;
      }
      void mark_after_load() {
        cudaMemGetInfo(&free_after_load, &total);
        if (free_after_load < min_free) min_free = free_after_load;
      }
      void sample() {
        size_t f = 0, t = 0;
        if (cudaMemGetInfo(&f, &t) == cudaSuccess && f < min_free) min_free = f;
      }
      double load_delta_gb() const { return double(free_before_load > free_after_load ? free_before_load - free_after_load : 0) / 1e9; }
      double peak_delta_gb() const { return double(free_before_load > min_free ? free_before_load - min_free : 0) / 1e9; }
      double peak_delta_mib() const { return double(free_before_load > min_free ? free_before_load - min_free : 0) / double(1 << 20); }
      double peak_device_used_gb() const { return double(total > min_free ? total - min_free : 0) / 1e9; }
    } vram;
    vram.init();
    const auto t0 = Clock::now();
    ingine::model::RuntimeOptions options;
    if (atlas_6g) {
      if (offload_vram_mb == 0) offload_vram_mb = 5888;
      dense_fp8 = true;
      if (kv_paged || kv_vram_mb > 0) kv_q4 = true;
      if (!kv_q4) kv_fp8 = true;
      if (prefill_chunk > 1024) prefill_chunk = 1024;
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
    if (!dflash2_dir.empty()) spec = true;
    if (!dflash2_dir.empty() && resolved_max_batch > 1) {
      throw std::invalid_argument("--dflash2-dir currently requires --max-batch 1 (batched speculation uses DSpark BatchDrafter)");
    }
    if (ap.given("--draft-thermal-budget") && draft_thermal_budget < 0) {
      throw std::invalid_argument("--draft-thermal-budget must be >= 0");
    }
    if (mtp_max_concurrency < 0) {
      throw std::invalid_argument("--mtp-max-concurrency must be >= 0");
    }
    options.spec = spec;
    options.dflash2_dir = dflash2_dir;
    options.draft_thermal_budget = ap.given("--draft-thermal-budget") ? draft_thermal_budget : -1;
    options.draft_thermal_rope = ap.given("--draft-thermal-rope") ? draft_thermal_rope : std::string{};
    options.spec_threshold = float(spec_threshold);
    options.mtp_max_concurrency = mtp_max_concurrency;
    options.park_mb = park_mb;
    options.park_host_mb = park_host_mb;
    options.prefix_cache = !no_prefix_cache;
    options.vision = vision;
    options.offload_vram_mb = offload_vram_mb;
    options.offload_ram_mb = offload_ram_mb;
    options.offload_mode = offload_mode;
    options.expert_ranking = expert_ranking;
    options.dump_router_stats = dump_router_stats;
    options.max_batch = resolved_max_batch;
    options.max_kv_tokens = max_kv_tokens;
    options.loop_passes = loop_passes;
    options.vram_limit_mb = vram_limit_mb;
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
    options.strict_dense = strict_dense;
    auto gen = ingine::model::make_generator(options);
    const double load_s = std::chrono::duration<double>(Clock::now() - t0).count();
    vram.mark_after_load();
    const double vram_gb = vram.load_delta_gb();
    std::printf(
        "load+capture %.1fs, GPU %.2f GB (max_batch=%d, kv_cache_mode=%s, loop_passes=%d, loopcd=%s, loop_bf16=%s, "
        "attn_requant=%s, expert_swaps=%d, vram_limit_mb=%d)\n",
        load_s, vram_gb, gen->max_batch_size(), ingine::model::to_string(gen->kv_cache_mode()), gen->loop_passes(),
        ingine::model::to_string(gen->loopcd_mode()), loop_bf16 ? "on" : "off",
        ingine::model::to_string(gen->attn_requant_mode()), expert_swaps, vram_limit_mb);
    std::fflush(stdout);
    if (!forced.empty()) {
      std::printf("%s\n", ingine::bench::run_forced(*gen, forced, temperature, forced_skip, forced_items, forced_trace, forced_free).c_str());
      return 0;
    }

    const auto fmt = ingine::text::ChatFormat::load(model_dir);
    const auto& tok = fmt.tokenizer();
    const std::vector<int32_t> stop =
        (fmt.kind() == ingine::text::ChatFormatKind::Inkling2)
            ? std::vector<int32_t>{*tok.token_id("<|content_model_end_sampling|>")}
            : fmt.stop_ids();

    if (!concurrencies.empty()) {
      // Build distinct rendered prompts for up to resolved_max_batch concurrent sequences.
      std::vector<std::vector<int32_t>> prompt_bank;
      prompt_bank.reserve(std::size_t(resolved_max_batch));
      for (int i = 0; i < resolved_max_batch; ++i) {
        ingine::text::ChatOptions chat;
        chat.reasoning_effort = effort;
        const std::string text =
            "[Request #" + std::to_string(i + 1) + "] " + kBatchPrompts[std::size_t(i) % kBatchPrompts.size()];
        auto render = [&](const std::string& content) {
          const nlohmann::ordered_json messages =
              nlohmann::ordered_json::array({{{"role", "user"}, {"content", content}}});
          return fmt.render(messages, nlohmann::ordered_json(), chat).ids;
        };
        if (prompt_tokens <= 0) {
          prompt_bank.push_back(render(text));
          continue;
        }
        // A distinct long document per request (this source file, rotated), then the request: binary search the
        // document length so that the rendered prompt has at most prompt_tokens tokens.
        static const std::string source = [] {
          std::ifstream in(__FILE__, std::ios::binary);
          std::stringstream ss;
          ss << in.rdbuf();
          return ss.str();
        }();
        const std::size_t rot = (source.size() / 7) * std::size_t(i % 7);
        const std::string base = source.substr(rot) + source.substr(0, rot);
        std::string doc;
        while (doc.size() < std::size_t(prompt_tokens) * 6) doc += base;
        std::size_t lo = 0, hi = doc.size();
        std::vector<int32_t> best = render(text);
        while (lo < hi) {
          const std::size_t mid = (lo + hi + 1) / 2;
          auto ids = render("[Request #" + std::to_string(i + 1) + "]\n" + doc.substr(0, mid) + "\n---\n" + text);
          if (int(ids.size()) <= prompt_tokens) best = std::move(ids), lo = mid;
          else hi = mid - 1;
        }
        prompt_bank.push_back(std::move(best));
      }

      nlohmann::ordered_json report;
      report["vram_gb"] = vram_gb;
      report["max_batch"] = gen->max_batch_size();
      report["spec"] = spec;
      report["batched_spec"] = gen->supports_batched_spec();
      report["mtp_max_concurrency"] = mtp_max_concurrency;
      report["prefix_cache"] = !no_prefix_cache;
      report["tokens_per_req"] = tokens;
      report["ignore_eos"] = ignore_eos;
      report["results"] = nlohmann::ordered_json::array();

      for (int C : concurrencies) {
        std::vector<double> agg_rates;
        double last_prefill_s = 0.0, last_decode_s = 0.0;
        int last_prompt_toks = 0, last_gen_toks = 0, last_spec_rounds = 0, last_spec_accepted = 0;
        for (int r = 0; r < runs; ++r) {
          if (C == 1 && gen->max_batch_size() == 1) {
            ingine::model::Sampling sampling;
            sampling.temperature = float(temperature);
            sampling.seed = uint64_t(r);
            if (ignore_eos) sampling.loop_guard.mode = ingine::model::PolicyMode::ForceOff;
            const auto st = gen->generate(prompt_bank[0], tokens, sampling,
                                          ignore_eos ? std::span<const int32_t>{} : std::span<const int32_t>(stop),
                                          [](std::span<const int32_t>) { return true; });
            last_prompt_toks = st.prompt_tokens;
            last_gen_toks = st.generated_tokens;
            last_prefill_s = st.prefill_seconds;
            last_decode_s = st.decode_seconds;
            last_spec_rounds = st.spec_rounds;
            last_spec_accepted = st.spec_accepted;
            agg_rates.push_back(double(std::max(1, st.generated_tokens - 1)) / std::max(st.decode_seconds, 1e-9));
            continue;
          }
          struct Active {
            int slot = -1;
            int32_t last_tok = 0;
            int generated = 0;
          };
          std::vector<Active> live;
          live.reserve(std::size_t(C));
          int total_prompt = 0;
          int total_gen = 0;
          int total_spec_rounds = 0;
          int total_spec_accepted = 0;
          const auto tp0 = Clock::now();
          for (int i = 0; i < C; ++i) {
            ingine::model::Sampling sampling;
            sampling.temperature = float(temperature);
            sampling.seed = uint64_t(r * 1000 + i);
            if (ignore_eos) sampling.loop_guard.mode = ingine::model::PolicyMode::ForceOff;
            int32_t first_tok = 0;
            ingine::model::GenerateStats st;
            const int s = gen->start_slot(ingine::model::Prompt{prompt_bank[std::size_t(i)], {}}, tokens, sampling,
                                          first_tok, st);
            if (s < 0) throw std::runtime_error("start_slot returned -1 for concurrency " + std::to_string(C));
            total_prompt += st.prompt_tokens;
            ++total_gen;
            const bool done = (tokens <= 1) || (!ignore_eos && std::find(stop.begin(), stop.end(), first_tok) != stop.end());
            if (done) {
              gen->release_slot(s);
            } else {
              live.push_back(Active{s, first_tok, 1});
            }
          }
          const double prefill_s = std::chrono::duration<double>(Clock::now() - tp0).count();
          vram.sample();

          const auto td0 = Clock::now();
          int decode_tokens = 0;
          std::vector<ingine::model::BatchSlotStep> steps;
          std::vector<ingine::model::BatchSlotResult> results;
          while (!live.empty()) {
            steps.resize(live.size());
            results.resize(live.size());
            for (std::size_t i = 0; i < live.size(); ++i) steps[i] = {live[i].slot, live[i].last_tok};
            gen->step_slots_multi(steps, results);
            vram.sample();
            std::vector<Active> kept;
            kept.reserve(live.size());
            for (std::size_t i = 0; i < live.size(); ++i) {
              const auto& res = results[i];
              total_spec_rounds += res.spec_rounds;
              total_spec_accepted += res.spec_accepted;
              bool done = false;
              for (int k = 0; k < res.count; ++k) {
                const int32_t tok_k = res.tokens[k];
                live[i].last_tok = tok_k;
                ++live[i].generated;
                ++total_gen;
                ++decode_tokens;
                if (live[i].generated >= tokens ||
                    (!ignore_eos && std::find(stop.begin(), stop.end(), tok_k) != stop.end())) {
                  done = true;
                  break;
                }
              }
              if (done || res.count == 0) gen->release_slot(live[i].slot);
              else kept.push_back(live[i]);
            }
            live = std::move(kept);
          }
          const double decode_s = std::chrono::duration<double>(Clock::now() - td0).count();
          vram.sample();
          last_prompt_toks = total_prompt;
          last_gen_toks = total_gen;
          last_prefill_s = prefill_s;
          last_decode_s = decode_s;
          last_spec_rounds = total_spec_rounds;
          last_spec_accepted = total_spec_accepted;
          agg_rates.push_back(double(decode_tokens) / std::max(decode_s, 1e-9));
        }

        const double med_agg = median(agg_rates);
        const double per_req = med_agg / double(C);
        const double prefill_tok_s = double(last_prompt_toks) / std::max(last_prefill_s, 1e-9);
        const double mean_toks_per_round =
            last_spec_rounds > 0 ? double(last_spec_accepted + last_spec_rounds) / double(last_spec_rounds) : 1.0;
        std::printf("B=%-2d: aggregate decode %7.1f tok/s (%6.1f tok/s/req) | prefill %6.0f tok/s (%d prompt, %d gen, %.2fs decode%s)\n",
                    C, med_agg, per_req, prefill_tok_s, last_prompt_toks, last_gen_toks, last_decode_s,
                    last_spec_rounds > 0
                        ? (", " + std::to_string(mean_toks_per_round).substr(0, 4) + " tok/round").c_str()
                        : "");
        std::fflush(stdout);
        report["results"].push_back({{"concurrency", C},
                                     {"aggregate_decode_tok_s", med_agg},
                                     {"per_req_decode_tok_s", per_req},
                                     {"prefill_tok_s", prefill_tok_s},
                                     {"prompt_tokens", last_prompt_toks},
                                     {"generated_tokens", last_gen_toks},
                                     {"prefill_seconds", last_prefill_s},
                                     {"decode_seconds", last_decode_s},
                                     {"spec_rounds", last_spec_rounds},
                                     {"spec_accepted", last_spec_accepted},
                                     {"mean_tokens_per_round", mean_toks_per_round},
                                     {"runs", agg_rates}});
      }

      int staggered_aborted_zero = 0;
      if (staggered && gen->max_batch_size() > 1) {
        // Staggered continuous-batching pass:
        // - Default exact emission-point mode: caps cohort-1 step widths before join so EVERY cohort-1 slot hits
        //   EXACTLY `join_tokens_per_req` (zero overshoot between 1 tok/round plain and k tok/round spec!).
        // - Optional external arrival-trace mode (--arrival-trace ms0,ms1,...): replays identical wall-clock arrivals.
        const int C = resolved_max_batch;
        ingine::model::StaggeredBenchmarkState stg;
        if (!arrival_trace_csv.empty()) {
          std::vector<double> trace_ms = parse_csv_doubles(arrival_trace_csv);
          if (int(trace_ms.size()) != C) {
            throw std::invalid_argument("--arrival-trace must provide exactly max_batch (" + std::to_string(C) +
                                        ") timestamps");
          }
          stg.init_external_trace(std::move(trace_ms));
        } else {
          stg.init(C, tokens, stagger_join_tokens);
        }
        struct Active {
          int req_idx = 0;
          int slot = -1;
          int32_t last_tok = 0;
          int generated = 0;
        };
        std::vector<Active> live;
        int total_prompt = 0, total_gen = 0, decode_tokens = 0, step_n = 0, total_spec_rounds = 0,
            total_spec_accepted = 0;
        auto is_eos = [&](int32_t t) {
          return !ignore_eos && std::find(stop.begin(), stop.end(), t) != stop.end();
        };
        auto cohort1_counts = [&]() -> std::pair<int, int> {
          int active = 0, below_join = 0;
          for (const auto& a : live) {
            if (a.req_idx < stg.cohort1_size) {
              ++active;
              if (a.generated < stg.join_tokens_per_req) ++below_join;
            }
          }
          return {active, below_join};
        };
        const auto ts0 = Clock::now();
        auto elapsed_ms = [&]() { return std::chrono::duration<double, std::milli>(Clock::now() - ts0).count(); };
        auto try_admit_pending = [&]() {
          while (!stg.pending.empty()) {
            const int req_idx = stg.pending.front();
            ingine::model::Sampling s;
            s.temperature = float(temperature);
            s.seed = uint64_t(777 + req_idx);
            if (ignore_eos) s.loop_guard.mode = ingine::model::PolicyMode::ForceOff;
            const ingine::model::Prompt pr{prompt_bank[std::size_t(req_idx)], {}};
            if (!gen->can_admit_slot(pr, tokens, s)) {
              ++stg.deferred_attempts;
              if (live.empty()) {
                stg.pending.pop_front();
                ++stg.dropped;
                continue;
              }
              break;
            }
            int32_t tok0 = 0;
            ingine::model::GenerateStats st;
            const int slot = gen->start_slot(pr, tokens, s, tok0, st);
            if (slot < 0) {
              ++stg.deferred_attempts;
              if (live.empty()) {
                stg.pending.pop_front();
                ++stg.dropped;
                continue;
              }
              break;
            }
            stg.pending.pop_front();
            ++stg.admitted;
            total_prompt += st.prompt_tokens;
            ++total_gen;
            stg.note_emitted(req_idx, 1);
            const bool hit_eos0 = is_eos(tok0);
            if (hit_eos0 || tokens <= 1) {
              if (hit_eos0) {
                ++stg.eos_first_token;
                ++stg.eos_stopped;
              } else {
                ++stg.max_token_stopped;
              }
              ++stg.completed;
              gen->release_slot(slot);
            } else {
              live.push_back(Active{req_idx, slot, tok0, 1});
            }
            vram.sample();
          }
        };

        try_admit_pending();
        std::vector<ingine::model::BatchSlotStep> steps;
        std::vector<ingine::model::BatchSlotResult> results;
        while (!live.empty() || !stg.pending.empty() || stg.has_unoffered()) {
          const auto [c1_act, c1_below] = cohort1_counts();
          stg.maybe_offer_cohort2(step_n, c1_act, c1_below, elapsed_ms());
          try_admit_pending();
          if (live.empty()) {
            if (stg.has_unoffered()) {
              if (stg.use_external_trace) {
                const double wait_ms = stg.next_arrival_ms() - elapsed_ms();
                if (wait_ms > 0.0) {
                  std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(wait_ms));
                }
                stg.maybe_offer_cohort2(step_n, 0, 0, elapsed_ms());
              } else {
                stg.maybe_offer_cohort2(step_n, 0, 0, elapsed_ms());
              }
              try_admit_pending();
              if (!live.empty()) continue;
            }
            if (stg.pending.empty() && !stg.has_unoffered()) break;
            continue;
          }
          std::vector<std::size_t> step_indices;
          step_indices.reserve(live.size());
          steps.clear();
          for (std::size_t i = 0; i < live.size(); ++i) {
            if (!stg.should_step_lane(live[i].req_idx, live[i].generated)) {
              ++stg.cohort1_parked_steps;
              continue;
            }
            const int cap = stg.step_max_tokens_for(live[i].req_idx, live[i].generated);
            step_indices.push_back(i);
            steps.push_back({live[i].slot, live[i].last_tok, cap});
          }
          if (steps.empty()) {
            // All live cohort-1 lanes are parked at the milestone; next loop iteration offers cohort 2 and unparks.
            continue;
          }
          results.resize(steps.size());
          gen->step_slots_multi(steps, results);
          vram.sample();
          ++step_n;
          std::vector<int> step_pos(live.size(), -1);
          for (std::size_t si = 0; si < step_indices.size(); ++si) step_pos[step_indices[si]] = int(si);
          std::vector<Active> kept;
          kept.reserve(live.size());
          for (std::size_t i = 0; i < live.size(); ++i) {
            if (step_pos[i] < 0) {
              kept.push_back(live[i]);
              continue;
            }
            const auto& res = results[std::size_t(step_pos[i])];
            total_spec_rounds += res.spec_rounds;
            total_spec_accepted += res.spec_accepted;
            bool done = false;
            bool hit_eos = false;
            for (int k = 0; k < res.count; ++k) {
              const int32_t tok_k = res.tokens[k];
              live[i].last_tok = tok_k;
              ++live[i].generated;
              ++total_gen;
              ++decode_tokens;
              stg.note_emitted(live[i].req_idx, 1);
              if (is_eos(tok_k)) {
                done = true;
                hit_eos = true;
                break;
              }
              if (live[i].generated >= tokens) {
                done = true;
                break;
              }
            }
            if (done) {
              if (hit_eos) ++stg.eos_stopped;
              else ++stg.max_token_stopped;
              ++stg.completed;
              gen->release_slot(live[i].slot);
            } else if (res.count == 0) {
              // Zero-result step below token budget: classify separately from completed/max-token-stopped!
              ++stg.aborted_zero_result;
              gen->release_slot(live[i].slot);
            } else {
              kept.push_back(live[i]);
            }
          }
          live = std::move(kept);
        }
        vram.sample();
        const double wall_s = std::chrono::duration<double>(Clock::now() - ts0).count();
        const double eff_tok_s = double(total_gen) / std::max(wall_s, 1e-9);
        if (!stg.accounting_consistent()) {
          throw std::runtime_error("staggered benchmark accounting invariant failed");
        }
        staggered_aborted_zero = stg.aborted_zero_result;
        std::printf(
            "staggered (C=%d, policy=%s, join_milestone=%d tok, cohort1@join=%d tok/%d active, parked_steps=%d, round=%d): "
            "offered=%d admitted=%d completed=%d aborted_zero=%d dropped=%d deferred=%d eos0=%d | %d tok in %.2fs = %.1f tok/s "
            "(spec_rounds=%d, spec_accepted=%d)\n",
            C, stg.use_external_trace ? "external_arrival_trace" : "exact_cohort1_emission_point_parked",
            stg.join_milestone_tokens, stg.cohort1_emitted_at_join, stg.cohort1_active_at_join,
            stg.cohort1_parked_steps, stg.join_round,
            stg.offered, stg.admitted, stg.completed, stg.aborted_zero_result, stg.dropped, stg.deferred_attempts,
            stg.eos_first_token, total_gen, wall_s, eff_tok_s, total_spec_rounds, total_spec_accepted);
        report["staggered"] = {{"concurrency", C},
                               {"join_policy",
                                stg.use_external_trace ? "external_arrival_trace" : "exact_cohort1_emission_point_parked"},
                               {"join_milestone_tokens", stg.join_milestone_tokens},
                               {"cohort1_emitted_at_join", stg.cohort1_emitted_at_join},
                               {"cohort1_active_at_join", stg.cohort1_active_at_join},
                               {"cohort1_parked_steps", stg.cohort1_parked_steps},
                               {"join_round", stg.join_round},
                               {"join_elapsed_ms", stg.join_elapsed_ms},
                               {"offered", stg.offered},
                               {"admitted", stg.admitted},
                               {"completed", stg.completed},
                               {"aborted_zero_result", stg.aborted_zero_result},
                               {"dropped", stg.dropped},
                               {"deferred_attempts", stg.deferred_attempts},
                               {"eos_first_token", stg.eos_first_token},
                               {"eos_stopped", stg.eos_stopped},
                               {"max_token_stopped", stg.max_token_stopped},
                               {"prompt_tokens", total_prompt},
                               {"generated_tokens", total_gen},
                               {"decode_tokens", decode_tokens},
                               {"wall_seconds", wall_s},
                               {"effective_tok_s", eff_tok_s},
                               {"spec_rounds", total_spec_rounds},
                               {"spec_accepted", total_spec_accepted}};
      }

      vram.sample();
      const bool vram_ok = (vram_limit_mb <= 0) || (vram.peak_delta_mib() <= double(vram_limit_mb));
      report["load_vram_gb"] = vram.load_delta_gb();
      report["peak_vram_gb"] = vram.peak_delta_gb();
      report["peak_vram_mib"] = vram.peak_delta_mib();
      report["peak_device_used_gb"] = vram.peak_device_used_gb();
      report["vram_limit_mb"] = vram_limit_mb;
      report["vram_within_limit"] = vram_ok;
      std::printf("VRAM summary: load=%.2f GB, peak_delta=%.2f GB (%.1f MiB), peak_device_used=%.2f GB%s\n",
                  vram.load_delta_gb(), vram.peak_delta_gb(), vram.peak_delta_mib(), vram.peak_device_used_gb(),
                  vram_limit_mb > 0 ? (vram_ok ? " [WITHIN LIMIT]" : " [EXCEEDED LIMIT]") : "");
      std::printf("%s\n", report.dump().c_str());
      return (vram_ok && staggered_aborted_zero == 0) ? 0 : 1;
    }

    std::string json = "{";
    for (const auto& [name, prompt] : kPrompts) {
      ingine::text::ChatOptions chat;
      chat.reasoning_effort = effort;
      const nlohmann::ordered_json messages = nlohmann::ordered_json::array({{{"role", "user"}, {"content", prompt}}});
      const std::vector<int32_t> ids = fmt.render(messages, nlohmann::ordered_json(), chat).ids;
      std::vector<double> rates;
      ingine::model::GenerateStats st;
      for (int r = 0; r < runs; ++r) {
        std::vector<int32_t> out;
        ingine::model::Sampling sampling;
        sampling.temperature = float(temperature);
        sampling.seed = uint64_t(r);
        // every run stops at the end-of-turn token: tokens after it are not what a request generates (and
        // speculative decoding accepts few drafts there, which made later runs look slow)
        st = gen->generate(ids, tokens, sampling, std::span<const int32_t>(stop),
                           [&](std::span<const int32_t> t) {
                             out.insert(out.end(), t.begin(), t.end());
                             return true;
                           });
        rates.push_back((st.generated_tokens - 1) / st.decode_seconds);
        if (r == 0) {
          out.resize(std::min<size_t>(out.size(), 120));
          std::printf("--- %s: %s\n", name.c_str(), py_repr(tok.decode_lossy(out)).c_str());
          std::fflush(stdout);
        }
      }
      const double med = median(rates);
      std::string runs_json, runs_text;
      for (double x : rates) {
        runs_json += (runs_json.empty() ? "" : ", ") + py_float(x);
        char buf[64];
        std::snprintf(buf, sizeof buf, "%s%.1f", runs_text.empty() ? "" : ", ", x);
        runs_text += buf;
      }
      const std::string spec_json =
          spec ? "{\"rounds\": " + std::to_string(st.spec_rounds) + ", \"accepted\": " + std::to_string(st.spec_accepted) + "}"
               : "{}";
      if (json.size() > 1) json += ", ";
      json += "\"" + name + "\": {\"decode_tok_s\": " + py_float(med) + ", \"runs\": [" + runs_json +
              "], \"spec\": " + spec_json + "}";
      std::string spec_text;
      if (spec && st.spec_rounds) {
        char buf[96];
        std::snprintf(buf, sizeof buf, ", %.2f tokens/verify (last run)",
                      double(st.spec_accepted + st.spec_rounds) / st.spec_rounds);
        spec_text = buf;
      }
      std::printf("%s: decode %.1f tok/s (runs %s)%s\n", name.c_str(), med, runs_text.c_str(), spec_text.c_str());
      std::fflush(stdout);
    }
    if (long_prompt) {
      std::ifstream in(__FILE__, std::ios::binary);
      std::stringstream source;
      source << in.rdbuf();
      const std::vector<int32_t> once = tok.encode(source.str(), /*special=*/true);
      std::vector<int32_t> ids;
      ids.reserve(size_t(long_prompt) + once.size());
      while (!once.empty() && int(ids.size()) < long_prompt) ids.insert(ids.end(), once.begin(), once.end());
      ids.resize(std::min<size_t>(ids.size(), size_t(long_prompt)));
      ingine::model::Sampling greedy;
      greedy.temperature = 0.0f;
      const ingine::model::GenerateStats st =
          gen->generate(ids, 1, greedy, {}, [](std::span<const int32_t>) { return true; });
      const double tok_s = double(ids.size()) / st.prefill_seconds;
      json += ", \"prefill\": {\"tokens\": " + std::to_string(ids.size()) + ", \"tok_s\": " + py_float(tok_s) + "}";
      std::printf("prefill %zu tokens: %.0f tok/s\n", ids.size(), tok_s);
      std::fflush(stdout);
    }
    if (const std::string osum = gen->offload_summary(); !osum.empty()) {
      std::printf("%s\n", osum.c_str());
    }
    std::printf("%s}\n", json.c_str());
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ingine-bench: %s\n", e.what());
    return 1;
  }
}
