// Zero-flag elastic KV admission policy (Arm3: Pre-Position Thermal + Verified Ledger + DeepMetal Host-RAM Q4_0).
// CUDA-free header shared by ingine_serve, ingine_engine, ingine_model, and CPU tests.
//
// Policy bands on live available host RAM (minimum of Linux MemAvailable and all finite process cgroup leaf/ancestor limits):
//   - Prompt fits dense VRAM (prompt_tokens + reserve < dense_max_ctx): stock dense path, zero overhead, kv_mode="dense".
//   - Prompt exceeds dense VRAM (up to verified 2M default ceiling, unless --strict-dense):
//       <= 50% available host RAM : AllowQuiet (kv_mode="elastic-arm3", no warning)
//       >  50% and <= 80%         : AllowWarn  (kv_mode="elastic-arm3", explicit warning header + log)
//       >  80% available host RAM : Refuse     (plain upfront refusal before touching GPU/RAM / OOM)
// Pure Arm3 scope: Repulsor is strictly OFF on the default elastic path.
//
// Optional operator tuning (ElasticKvTuning, all off by default): an explicit active window
// (--vram-max-tokens / --vram-target-tokens) and Tier-3 NVMe spill of cold Q4_0 payloads
// (--nvme-spill-file / --ram-q4-cap-gib). With spill on, only the payload bytes that stay in RAM (at most the
// Q4 cap) plus the always-resident index count toward the host-RAM estimate; the bands themselves are unchanged.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <vector>

namespace ingine::model {

inline constexpr int kElasticKvDefaultMaxCtx = 2097152;  // 2M tokens (verified 24/24 on V100 & PRO 6000)
inline constexpr int kElasticKvMinDenseCtx = 4096;       // minimum dense_max_ctx supporting sinks + 1024 tail + pages
inline constexpr double kElasticKvQuietRamFraction = 0.50;
inline constexpr double kElasticKvRefuseRamFraction = 0.80;

// Exact storage-geometry constants matching DeepMetalRamStore (thermal_kv_1021.h):
//   - 8 global full-attention visits x 2 (K, V) x 576 B/row Q4_0 = 9,216 B/tok payload
//   - 4 sub-blocks/page x 8 visits x 1024 dims x 2 B (FP16) / 256 tok = 256 B/tok fine centroids
//   - Conservative per-token retained index/container/allocator bound: 768 B/tok covers
//     ParkedPageRecord + pages_ vector growth (2x), unique_token_ids, token_df_ & posting_list_
//     hash nodes + prime bucket tables + posting vector growth for worst-case 256 disjoint tokens/page.
inline constexpr std::uint64_t kElasticKvFullVisits = 8ULL;
inline constexpr std::uint64_t kElasticKvQ4RowBytes = 576ULL;
inline constexpr std::uint64_t kElasticKvMicroPageTokens = 256ULL;
inline constexpr std::uint64_t kElasticKvSubBlockTokens = 64ULL;
inline constexpr std::uint64_t kElasticKvDim = 1024ULL;
inline constexpr std::uint64_t kElasticKvCoarseDims = 512ULL;
inline constexpr std::uint64_t kElasticKvQ4PayloadBytesPerToken =
    2ULL * kElasticKvFullVisits * kElasticKvQ4RowBytes;  // 9,216 B/tok
inline constexpr std::uint64_t kElasticKvCentroidBytesPerToken =
    ((kElasticKvMicroPageTokens / kElasticKvSubBlockTokens) * kElasticKvFullVisits * kElasticKvDim * 2ULL) /
    kElasticKvMicroPageTokens;  // 256 B/tok
inline constexpr std::uint64_t kElasticKvIndexMetaBytesPerToken = 768ULL;  // conservative retained containers + allocator
inline constexpr std::uint64_t kElasticKvParkedBytesPerToken =
    kElasticKvQ4PayloadBytesPerToken + kElasticKvCentroidBytesPerToken + kElasticKvIndexMetaBytesPerToken;  // 10,240 B/tok

// Tier-3 spill keeps one 16-byte file extent per parked page in a doubling vector: <= 32 B / 256 tok, rounded up.
inline constexpr std::uint64_t kElasticKvSpillExtentBytesPerToken = 1ULL;
// Smallest explicit active window: sinks (64) + exact recent tail (1024) + one micro-page (256) must stay in
// VRAM, and one compaction step must be able to park at least one whole micro-page.
inline constexpr int kElasticKvMinWindowTargetTokens = 1344;
inline constexpr int kElasticKvMinWindowGapTokens = 256;
// Trailing query-tail probe length for Arm3 cold-page retrieval (#1580: shrinking from 256 -> 24 removes ~236
// trailing distractor tokens and recovered 45 -> 58 / 92 on paired 64K BABILong while keeping latency lower).
inline constexpr int kElasticKvDefaultQueryTailTokens = 24;
inline constexpr int kElasticKvMaxQueryTailTokens = 256;

inline constexpr std::uint64_t kElasticKvRuntimeOverheadBytes = 512ULL << 20;  // 512 MiB rehydration/ledger headroom
inline constexpr std::uint64_t kElasticKvMinCompactionScratchBytes = 16ULL << 20;  // Pass 1/2 per-page score/park cap
inline constexpr bool kElasticKvRepulsorDefaultEnabled = false;

enum class ElasticKvDecision : std::uint8_t {
  AllowQuiet = 0,
  AllowWarn = 1,
  Refuse = 2,
};

// Operator overrides of the elastic window and Tier-3 spill. A default-constructed value leaves every
// function below returning exactly what it returns without the argument.
struct ElasticKvTuning {
  int vram_max_tokens = 0;     // 0 => derived from dense_max_ctx; else compact whenever active rows exceed it
  int vram_target_tokens = 0;  // 0 => derived; else compact down to at most this many active rows
  bool nvme_spill = false;     // cold Q4_0 payloads beyond ram_q4_cap_bytes go to the spill file
  std::uint64_t ram_q4_cap_bytes = 0;  // Q4_0 payload bytes kept in host RAM before pages spill (nvme_spill only)
};

struct ElasticKvWindow {
  int vram_max_tokens = 0;
  int vram_target_tokens = 0;
};

struct ElasticKvAdmission {
  ElasticKvDecision decision = ElasticKvDecision::AllowQuiet;
  bool use_elastic = false;
  std::string kv_mode = "dense";  // "dense" or "elastic-arm3"
  int admitted_max_new_tokens = 0;
  std::uint64_t estimated_host_ram_bytes = 0;
  std::uint64_t admitted_store_ram_bytes = 0;  // max DeepMetalRamStore cap keeping store + working set <= 80% avail
  std::uint64_t available_host_ram_bytes = 0;
  double host_ram_fraction = 0.0;
  std::string warning;  // non-empty iff AllowWarn (>50% and <=80% available host RAM)
  std::string error;    // non-empty iff Refuse
};

namespace detail {

inline bool read_cgroup_u64_file(const std::string& path, std::uint64_t& out) noexcept {
  std::ifstream f(path);
  std::string raw;
  if (!(f >> raw) || raw == "max") return false;
  try {
    const unsigned long long v = std::stoull(raw);
    if (v >= (1ULL << 60)) return false;
    out = std::uint64_t(v);
    return true;
  } catch (...) {
    return false;
  }
}

inline std::vector<std::string> build_cgroup_walk_dirs(const std::string& root, const std::string& rel_path) {
  std::string base = root;
  while (base.size() > 1 && base.back() == '/') base.pop_back();
  std::string clean_rel;
  std::size_t i = 0;
  while (i < rel_path.size()) {
    while (i < rel_path.size() && rel_path[i] == '/') ++i;
    const std::size_t start = i;
    while (i < rel_path.size() && rel_path[i] != '/') ++i;
    if (i > start) {
      const std::string seg = rel_path.substr(start, i - start);
      if (seg != "." && seg != "..") {
        clean_rel += "/";
        clean_rel += seg;
      }
    }
  }
  std::vector<std::string> dirs;
  std::string cur = clean_rel;
  while (true) {
    dirs.push_back(cur.empty() ? base : (base + cur));
    if (cur.empty()) break;
    const std::size_t slash = cur.rfind('/');
    if (slash == std::string::npos || slash == 0) cur.clear();
    else cur.resize(slash);
  }
  return dirs;
}

inline std::uint64_t read_cgroup_reclaimable_file_bytes(const std::string& stat_path, const char* key_name) noexcept {
  std::ifstream f(stat_path);
  std::string key;
  unsigned long long val = 0;
  while (f >> key >> val) {
    if (key == key_name) return std::uint64_t(val);
  }
  return 0ULL;
}

inline std::optional<std::uint64_t> walk_cgroup_min_headroom(const std::string& root, const std::string& rel_path,
                                                             const char* max_file, const char* cur_file,
                                                             const char* reclaim_stat_key) {
  std::optional<std::uint64_t> min_headroom;
  for (const std::string& dir : build_cgroup_walk_dirs(root, rel_path)) {
    std::uint64_t cg_max = 0;
    if (!read_cgroup_u64_file(dir + "/" + max_file, cg_max)) continue;
    std::uint64_t cg_cur = 0;
    const bool has_cur = read_cgroup_u64_file(dir + "/" + cur_file, cg_cur);
    std::uint64_t rem = 0ULL;
    if (has_cur) {
      // Subtract reclaimable inactive file page cache (matching Linux working-set accounting so loading
      // multi-GiB safetensors weights into GPU VRAM does not falsely report 0 GiB available inside a cgroup2 slice).
      const std::uint64_t reclaimable = read_cgroup_reclaimable_file_bytes(dir + "/memory.stat", reclaim_stat_key);
      const std::uint64_t working_set = (cg_cur > reclaimable) ? (cg_cur - reclaimable) : 0ULL;
      rem = (cg_max > working_set) ? (cg_max - working_set) : 0ULL;
    }
    min_headroom = min_headroom ? std::min(*min_headroom, rem) : rem;
  }
  return min_headroom;
}

}  // namespace detail

// Resolve process cgroup2 (and legacy cgroup1 memory) paths from `proc_cgroup_path` and return the minimum
// remaining headroom across the process leaf cgroup and all finite ancestor slices up to the mount root.
// Returns std::nullopt iff no finite cgroup memory limit is configured; returns 0 when any limit is exhausted.
inline std::optional<std::uint64_t> detect_cgroup_available_ram_bytes_from(
    const std::string& proc_cgroup_path, const std::string& cgroup2_root = "/sys/fs/cgroup",
    const std::string& cgroup1_mem_root = "/sys/fs/cgroup/memory") {
  std::optional<std::uint64_t> min_headroom;
  std::ifstream f(proc_cgroup_path);
  std::string line;
  while (std::getline(f, line)) {
    const std::size_t c1 = line.find(':');
    if (c1 == std::string::npos) continue;
    const std::size_t c2 = line.find(':', c1 + 1);
    if (c2 == std::string::npos) continue;
    const std::string hierarchy = line.substr(0, c1);
    const std::string controllers = line.substr(c1 + 1, c2 - c1 - 1);
    const std::string rel_path = line.substr(c2 + 1);
    if (hierarchy == "0" && controllers.empty()) {
      if (auto rem = detail::walk_cgroup_min_headroom(cgroup2_root, rel_path, "memory.max", "memory.current",
                                                      "inactive_file")) {
        min_headroom = min_headroom ? std::min(*min_headroom, *rem) : *rem;
      }
    } else {
      bool has_mem = false;
      std::size_t pos = 0;
      while (pos <= controllers.size()) {
        const std::size_t comma = controllers.find(',', pos);
        const std::string ctrl =
            (comma == std::string::npos) ? controllers.substr(pos) : controllers.substr(pos, comma - pos);
        if (ctrl == "memory") {
          has_mem = true;
          break;
        }
        if (comma == std::string::npos) break;
        pos = comma + 1;
      }
      if (has_mem) {
        if (auto rem = detail::walk_cgroup_min_headroom(cgroup1_mem_root, rel_path, "memory.limit_in_bytes",
                                                        "memory.usage_in_bytes", "total_inactive_file")) {
          min_headroom = min_headroom ? std::min(*min_headroom, *rem) : *rem;
        }
      }
    }
  }
  return min_headroom;
}

inline std::uint64_t combine_host_and_cgroup_available_ram(std::uint64_t mem_avail_bytes,
                                                           std::optional<std::uint64_t> cgroup_headroom_bytes,
                                                           std::uint64_t explicit_cap_bytes = 0) noexcept {
  std::uint64_t avail = mem_avail_bytes;
  if (cgroup_headroom_bytes.has_value()) {
    avail = (avail > 0) ? std::min(avail, *cgroup_headroom_bytes) : *cgroup_headroom_bytes;
  }
  if (explicit_cap_bytes > 0) {
    // Always preserve zero headroom (exhausted cgroup or unreadable MemAvailable) even when an explicit cap is set.
    avail = std::min(avail, explicit_cap_bytes);
  }
  return avail;
}

inline std::uint64_t detect_available_host_ram_bytes() noexcept {
  std::uint64_t mem_avail = 0;
  std::optional<std::uint64_t> cg_rem;
#if defined(__linux__)
  {
    std::ifstream f("/proc/meminfo");
    std::string key;
    std::uint64_t val_kb = 0;
    std::string unit;
    while (f >> key >> val_kb >> unit) {
      if (key == "MemAvailable:") {
        mem_avail = val_kb * 1024ULL;
        break;
      }
    }
  }
  cg_rem = detect_cgroup_available_ram_bytes_from("/proc/self/cgroup");
#endif
  return combine_host_and_cgroup_available_ram(mem_avail, cg_rem);
}

inline int elastic_prefill_chunk(int dense_max_ctx, int prefill_chunk) noexcept {
  const int max_safe_chunk = std::max(256, dense_max_ctx / 4);
  return std::max(1, std::min(prefill_chunk, max_safe_chunk));
}

inline int elastic_vram_max_tokens(int dense_max_ctx, int prefill_chunk = 3072) noexcept {
  // Keep active VRAM + one prefill chunk strictly inside existing dense_max_ctx (zero extra VRAM allocation),
  // reserving room for top-K rehydration and generation headroom.
  const int chunk = elastic_prefill_chunk(dense_max_ctx, prefill_chunk);
  const int reserve = std::max(chunk, std::min(6144, std::max(1024, dense_max_ctx / 8)));
  return std::max(1536, dense_max_ctx - reserve);
}

inline int elastic_vram_target_tokens(int dense_max_ctx, int prefill_chunk = 3072) noexcept {
  const int vmax = elastic_vram_max_tokens(dense_max_ctx, prefill_chunk);
  // Keep >= sinks (64) + recent_tail (1024) + 1 micro-page (256) = 1344 tokens.
  return std::max(1344, std::min(32768, vmax / 2));
}

// Active window in effect: the derived defaults unless the operator set one or both bounds. A lone
// vram_max_tokens derives its target with the same rule as elastic_vram_target_tokens().
inline ElasticKvWindow resolve_elastic_window(int dense_max_ctx, int prefill_chunk,
                                              const ElasticKvTuning& tuning) noexcept {
  ElasticKvWindow w;
  w.vram_max_tokens = elastic_vram_max_tokens(dense_max_ctx, prefill_chunk);
  w.vram_target_tokens = elastic_vram_target_tokens(dense_max_ctx, prefill_chunk);
  if (tuning.vram_max_tokens > 0) {
    w.vram_max_tokens = tuning.vram_max_tokens;
    w.vram_target_tokens = std::max(kElasticKvMinWindowTargetTokens, std::min(32768, w.vram_max_tokens / 2));
  }
  if (tuning.vram_target_tokens > 0) w.vram_target_tokens = tuning.vram_target_tokens;
  return w;
}

// Bounds every explicit window must satisfy regardless of where the State capacity comes from.
// `given_*` is false for a flag that was not passed. Returns an empty string when valid.
inline std::string validate_elastic_window_values(bool given_max, int vram_max_tokens, bool given_target,
                                                  int vram_target_tokens) {
  if (given_max && vram_max_tokens < kElasticKvMinWindowTargetTokens + kElasticKvMinWindowGapTokens) {
    return "--vram-max-tokens must be >= " +
           std::to_string(kElasticKvMinWindowTargetTokens + kElasticKvMinWindowGapTokens) + " (got " +
           std::to_string(vram_max_tokens) + ")";
  }
  if (given_target && vram_target_tokens < kElasticKvMinWindowTargetTokens) {
    return "--vram-target-tokens must be >= " + std::to_string(kElasticKvMinWindowTargetTokens) +
           " (64 sink + 1024 recent-tail + 256 page tokens stay in VRAM; got " +
           std::to_string(vram_target_tokens) + ")";
  }
  if (given_max && given_target && vram_target_tokens + kElasticKvMinWindowGapTokens > vram_max_tokens) {
    return "--vram-target-tokens (" + std::to_string(vram_target_tokens) + ") must be at least " +
           std::to_string(kElasticKvMinWindowGapTokens) + " tokens below --vram-max-tokens (" +
           std::to_string(vram_max_tokens) + ")";
  }
  return {};
}

// Server-side check: the explicit window must also fit the dense State sized by --max-ctx (active rows plus one
// prefill chunk plus rehydration headroom), i.e. stay at or below the derived maximum.
inline std::string validate_elastic_window_for_dense_ctx(int dense_max_ctx, int prefill_chunk,
                                                         const ElasticKvTuning& tuning) {
  const bool given_max = tuning.vram_max_tokens != 0;
  const bool given_target = tuning.vram_target_tokens != 0;
  if (!given_max && !given_target) return {};
  if (std::string e = validate_elastic_window_values(given_max, tuning.vram_max_tokens, given_target,
                                                     tuning.vram_target_tokens);
      !e.empty()) {
    return e;
  }
  const int derived_max = elastic_vram_max_tokens(dense_max_ctx, prefill_chunk);
  if (given_max && tuning.vram_max_tokens > derived_max) {
    return "--vram-max-tokens " + std::to_string(tuning.vram_max_tokens) + " exceeds " +
           std::to_string(derived_max) + ", the largest active window that fits --max-ctx " +
           std::to_string(dense_max_ctx) + " with --prefill-chunk " + std::to_string(prefill_chunk) +
           "; raise --max-ctx or lower the window";
  }
  const ElasticKvWindow w = resolve_elastic_window(dense_max_ctx, prefill_chunk, tuning);
  if (w.vram_target_tokens + kElasticKvMinWindowGapTokens > w.vram_max_tokens) {
    return "--vram-target-tokens (" + std::to_string(w.vram_target_tokens) + ") must be at least " +
           std::to_string(kElasticKvMinWindowGapTokens) + " tokens below the active window maximum (" +
           std::to_string(w.vram_max_tokens) + ")";
  }
  return {};
}

// --nvme-spill-file and --ram-q4-cap-gib are only meaningful together. `ram_q4_cap_gib` < 0 means not given.
inline std::string validate_elastic_spill_flags(const std::string& nvme_spill_file, bool given_ram_q4_cap,
                                                int ram_q4_cap_gib) {
  if (nvme_spill_file.empty() && given_ram_q4_cap) return "--ram-q4-cap-gib requires --nvme-spill-file";
  if (!nvme_spill_file.empty() && !given_ram_q4_cap) {
    return "--nvme-spill-file requires --ram-q4-cap-gib (GiB of Q4_0 pages kept in host RAM; 0 spills every page)";
  }
  if (given_ram_q4_cap && (ram_q4_cap_gib < 0 || ram_q4_cap_gib > (1 << 20))) {
    return "--ram-q4-cap-gib must be between 0 and 1048576 (got " + std::to_string(ram_q4_cap_gib) + ")";
  }
  return {};
}

// Arm3 v3 rare-IDF + two-hop + continuation-halo serving retrieval configuration.
// Neutral defaults (all zero/false) keep flat Arm3 retrieval (rehydrate_top_k=8).
// Setting `v3_preset=true` (--elastic-v3-preset) selects the Phase-B 10M 24/24 configuration
// (rehydrate_top_k=4, rare-IDF idf/df power=1.0, min_idf_ratio=0.45, two-hop bridge pass1_k=3,
// continuation_halo_pages=1, max_rehydrate_pages=8); any explicit field override takes precedence.
inline constexpr int kElasticDefaultRehydrateTopK = 8;
inline constexpr int kElasticV3PresetRehydrateTopK = 4;
inline constexpr double kElasticV3PresetIdfDfPower = 1.0;
inline constexpr double kElasticV3PresetMinIdfRatio = 0.45;
inline constexpr int kElasticV3PresetTwoHopPass1K = 3;
inline constexpr int kElasticV3PresetContinuationHaloPages = 1;
inline constexpr int kElasticV3PresetMaxRehydratePages = 8;

struct ElasticRetrievalConfig {
  bool v3_preset = false;                      // --elastic-v3-preset (10M 24/24 Phase-B bundle)
  bool rare_idf_selectivity = false;           // --v3-rare-idf-selectivity (idf/sqrt(df) when idf_df_power == 0)
  std::optional<double> idf_df_power;          // unset => 0.0 flat or 1.0 preset; valid [0.0, 4.0]
  std::optional<double> min_idf_ratio;         // unset => 0.0 flat or 0.45 preset; valid [0.0, 1.0]
  bool two_hop_bridge = false;                 // --v3-two-hop-bridge
  std::optional<int> two_hop_pass1_k;          // unset => 0 auto or 3 preset; valid [0, 64]
  std::optional<int> continuation_halo_pages;  // unset => 0 off or 1 preset; valid [0, 8]
  std::optional<int> max_rehydrate_pages;      // unset => 0 auto or 8 preset; valid [0, 64]
  std::optional<int> rehydrate_top_k;          // unset => 8 flat or 4 preset; valid [1, 64]

  bool any_set() const noexcept {
    return v3_preset || rare_idf_selectivity || idf_df_power.has_value() || min_idf_ratio.has_value() ||
           two_hop_bridge || two_hop_pass1_k.has_value() || continuation_halo_pages.has_value() ||
           max_rehydrate_pages.has_value() || rehydrate_top_k.has_value();
  }
};

struct ResolvedElasticRetrievalConfig {
  bool rare_idf_selectivity = false;
  double idf_df_power = 0.0;
  double min_idf_ratio = 0.0;
  bool two_hop_bridge = false;
  int two_hop_pass1_k = 0;
  int continuation_halo_pages = 0;
  int max_rehydrate_pages = 0;
  int rehydrate_top_k = kElasticDefaultRehydrateTopK;
};

inline ResolvedElasticRetrievalConfig resolve_elastic_retrieval_config(const ElasticRetrievalConfig& cfg) noexcept {
  ResolvedElasticRetrievalConfig out;
  if (cfg.v3_preset) {
    out.rare_idf_selectivity = true;
    out.idf_df_power = kElasticV3PresetIdfDfPower;
    out.min_idf_ratio = kElasticV3PresetMinIdfRatio;
    out.two_hop_bridge = true;
    out.two_hop_pass1_k = kElasticV3PresetTwoHopPass1K;
    out.continuation_halo_pages = kElasticV3PresetContinuationHaloPages;
    out.max_rehydrate_pages = kElasticV3PresetMaxRehydratePages;
    out.rehydrate_top_k = kElasticV3PresetRehydrateTopK;
  }
  if (cfg.rare_idf_selectivity) out.rare_idf_selectivity = true;
  if (cfg.idf_df_power.has_value()) out.idf_df_power = *cfg.idf_df_power;
  if (cfg.min_idf_ratio.has_value()) out.min_idf_ratio = *cfg.min_idf_ratio;
  if (cfg.two_hop_bridge) out.two_hop_bridge = true;
  if (cfg.two_hop_pass1_k.has_value()) out.two_hop_pass1_k = *cfg.two_hop_pass1_k;
  if (cfg.continuation_halo_pages.has_value()) out.continuation_halo_pages = *cfg.continuation_halo_pages;
  if (cfg.max_rehydrate_pages.has_value()) out.max_rehydrate_pages = *cfg.max_rehydrate_pages;
  if (cfg.rehydrate_top_k.has_value()) out.rehydrate_top_k = *cfg.rehydrate_top_k;
  return out;
}

inline std::string validate_elastic_retrieval_config(const ElasticRetrievalConfig& cfg) {
  if (cfg.idf_df_power.has_value() &&
      (!std::isfinite(*cfg.idf_df_power) || *cfg.idf_df_power < 0.0 || *cfg.idf_df_power > 4.0)) {
    return "--v3-idf-df-power must be between 0.0 and 4.0";
  }
  if (cfg.min_idf_ratio.has_value() &&
      (!std::isfinite(*cfg.min_idf_ratio) || *cfg.min_idf_ratio < 0.0 || *cfg.min_idf_ratio > 1.0)) {
    return "--v3-min-idf-ratio must be between 0.0 and 1.0";
  }
  if (cfg.two_hop_pass1_k.has_value() && (*cfg.two_hop_pass1_k < 0 || *cfg.two_hop_pass1_k > 64)) {
    return "--v3-two-hop-pass1-k must be between 0 and 64 (got " + std::to_string(*cfg.two_hop_pass1_k) + ")";
  }
  if (cfg.continuation_halo_pages.has_value() &&
      (*cfg.continuation_halo_pages < 0 || *cfg.continuation_halo_pages > 8)) {
    return "--continuation-halo-pages must be between 0 and 8 (got " +
           std::to_string(*cfg.continuation_halo_pages) + ")";
  }
  if (cfg.max_rehydrate_pages.has_value() && (*cfg.max_rehydrate_pages < 0 || *cfg.max_rehydrate_pages > 64)) {
    return "--max-rehydrate-pages must be between 0 and 64 (got " + std::to_string(*cfg.max_rehydrate_pages) + ")";
  }
  if (cfg.rehydrate_top_k.has_value() && (*cfg.rehydrate_top_k < 1 || *cfg.rehydrate_top_k > 64)) {
    return "--rehydrate-top-k must be between 1 and 64 (got " + std::to_string(*cfg.rehydrate_top_k) + ")";
  }
  const ResolvedElasticRetrievalConfig resolved = resolve_elastic_retrieval_config(cfg);
  if (resolved.max_rehydrate_pages > 0 && resolved.max_rehydrate_pages < resolved.rehydrate_top_k) {
    return "--max-rehydrate-pages (" + std::to_string(resolved.max_rehydrate_pages) +
           ") must be 0 (auto) or >= effective --rehydrate-top-k (" +
           std::to_string(resolved.rehydrate_top_k) + ")";
  }
  return {};
}

inline std::string validate_elastic_q_tail_tokens(bool given, int q_tail_tokens) {
  if (given && (q_tail_tokens < 1 || q_tail_tokens > kElasticKvMaxQueryTailTokens)) {
    return "--elastic-q-tail must be between 1 and " + std::to_string(kElasticKvMaxQueryTailTokens) + " (got " +
           std::to_string(q_tail_tokens) + ")";
  }
  return {};
}

// Effective trailing query-tail window for Arm3 cold-page retrieval: explicit CLI/RuntimeOptions value > 0,
// else INGINE_ELASTIC_Q_TAIL env override in [1, 256], else kElasticKvDefaultQueryTailTokens (24).
inline int resolve_elastic_q_tail_tokens(int configured_q_tail, int prompt_len, int prefill_chunk,
                                         const char* env_override = nullptr) noexcept {
  if (prompt_len <= 1) return 0;
  int q_tail = kElasticKvDefaultQueryTailTokens;
  if (configured_q_tail > 0) {
    q_tail = configured_q_tail;
  } else if (env_override && env_override[0] != '\0') {
    char* end = nullptr;
    const long v = std::strtol(env_override, &end, 10);
    if (end != env_override) {
      while (*end == ' ' || *end == '\t' || *end == '\n' || *end == '\r') ++end;
      if (*end == '\0' && v > 0) {
        q_tail = int(std::min<long>(v, kElasticKvMaxQueryTailTokens));
      }
    }
  }
  const int upper = std::min(kElasticKvMaxQueryTailTokens, std::max(1, prefill_chunk));
  return std::min(std::clamp(q_tail, 1, upper), prompt_len - 1);
}

// Adaptive trailing query-tail boundary detector used when neither --elastic-q-tail nor INGINE_ELASTIC_Q_TAIL
// is explicitly set. Keeps short 1-sentence queries (e.g. BABILong) at the 24-token default so preceding
// narrative prose is never mixed into the query probe, while expanding up to kElasticKvMaxQueryTailTokens (256)
// when the final user turn (<|message_user|>) or trailing question paragraph (\n\n or single trailing line \n)
// spans more than 24 tokens (e.g. multi-record exact lookup prompts).
inline constexpr std::int32_t kInklingSpecialTokenMinId = 199998;
inline constexpr std::int32_t kInklingMessageUserTokenId = 200000;
inline constexpr std::int32_t kInklingNewlineTokenId = 198;
inline constexpr std::int32_t kInklingDoubleNewlineTokenId = 68014;

inline int resolve_adaptive_elastic_q_tail_tokens(std::span<const std::int32_t> prompt, int configured_q_tail,
                                                  int prefill_chunk,
                                                  const char* env_override = nullptr) noexcept {
  const int n = int(prompt.size());
  if (n <= 1) return 0;
  const int base = resolve_elastic_q_tail_tokens(configured_q_tail, n, prefill_chunk, env_override);
  // Explicit CLI or valid env override always wins verbatim.
  if (configured_q_tail > 0) return base;
  if (env_override && env_override[0] != '\0') {
    char* end = nullptr;
    const long v = std::strtol(env_override, &end, 10);
    if (end != env_override) {
      while (*end == ' ' || *end == '\t' || *end == '\n' || *end == '\r') ++end;
      if (*end == '\0' && v > 0) return base;
    }
  }
  const int upper = std::min({kElasticKvMaxQueryTailTokens, std::max(1, prefill_chunk), n - 1});
  if (upper <= base) return base;
  const int scan_lo = n - upper;

  // Locate the end of the final user content before trailing assistant-turn special tokens.
  int user_end = n;
  while (user_end > scan_lo &&
         (prompt[std::size_t(user_end - 1)] >= kInklingSpecialTokenMinId ||
          prompt[std::size_t(user_end - 1)] < 0)) {
    --user_end;
  }
  if (user_end <= scan_lo) return base;

  // 1. Multi-turn chat: if <|message_user|> starts within the last `upper` tokens, probe the full final user turn.
  for (int i = user_end - 1; i >= scan_lo; --i) {
    if (prompt[std::size_t(i)] == kInklingMessageUserTokenId) {
      const int cand = n - i;
      return std::clamp(std::max(base, cand), 1, upper);
    }
  }

  // Skip any trailing whitespace/newline tokens immediately before the turn-close tag.
  int content_end = user_end;
  while (content_end > scan_lo &&
         (prompt[std::size_t(content_end - 1)] == kInklingNewlineTokenId ||
          prompt[std::size_t(content_end - 1)] == kInklingDoubleNewlineTokenId)) {
    --content_end;
  }
  if (content_end <= scan_lo) return base;

  // 2. Single-turn document + trailing question separated by a blank-line paragraph break (\n\n).
  for (int i = content_end - 1; i >= scan_lo; --i) {
    const std::int32_t tid = prompt[std::size_t(i)];
    if (tid == kInklingDoubleNewlineTokenId) {
      const int para_start = i + 1;
      const int cand = n - para_start;
      return (cand > base) ? std::min(cand, upper) : base;
    }
    if (tid == kInklingNewlineTokenId && i > scan_lo &&
        prompt[std::size_t(i - 1)] == kInklingNewlineTokenId) {
      const int para_start = i + 1;
      const int cand = n - para_start;
      return (cand > base) ? std::min(cand, upper) : base;
    }
  }

  // 3. No blank line inside the trailing window: check if the final single line is a long inline question (> base).
  for (int i = content_end - 1; i >= scan_lo; --i) {
    if (prompt[std::size_t(i)] == kInklingNewlineTokenId) {
      const int line_start = i + 1;
      const int cand = n - line_start;
      return (cand > base) ? std::min(cand, upper) : base;
    }
  }

  return base;
}

inline std::uint64_t elastic_kv_compaction_scratch_bytes(int dense_max_ctx, int prefill_chunk = 3072,
                                                         bool kv_fp8 = false) noexcept {
  // Exact peak host-RAM scratch of streamed compact_active_state_arm3:
  //   - Pass 1 (per-visit, 1-page streaming score): raw K/V page (<=1 MiB) + f32 page (2 MiB) + page centroids (<=4 MiB)
  //   - Pass 2 (per-page streaming Q4_0 park):      raw page (<=0.5 MiB) + f32 page (1 MiB) + packed page (2.25 MiB) + cent (0.06 MiB)
  //   - Pass 3 (per-visit K then V VRAM compact):   1 buffer of (vram_target_tokens + chunk) * row_bytes (<=64 MiB BF16 / <=32 MiB FP8)
  const int target_vram = elastic_vram_target_tokens(dense_max_ctx, prefill_chunk);
  const int chunk = elastic_prefill_chunk(dense_max_ctx, prefill_chunk);
  const std::uint64_t row_bytes = kv_fp8 ? 1024ULL : 2048ULL;
  const std::uint64_t pass3_bytes = std::uint64_t(target_vram + chunk) * row_bytes;
  return std::max(kElasticKvMinCompactionScratchBytes, pass3_bytes);
}

inline std::uint64_t elastic_kv_working_set_bytes(int dense_max_ctx, int prefill_chunk = 3072,
                                                  bool kv_fp8 = false) noexcept {
  return elastic_kv_compaction_scratch_bytes(dense_max_ctx, prefill_chunk, kv_fp8) + kElasticKvRuntimeOverheadBytes;
}

inline std::uint64_t estimate_elastic_parked_store_bytes(int prompt_tokens, int dense_max_ctx, int prefill_chunk = 3072,
                                                         int max_new_tokens = 0) noexcept {
  const int target_vram = elastic_vram_target_tokens(dense_max_ctx, prefill_chunk);
  const std::int64_t horizon_tokens =
      std::int64_t(std::max(0, prompt_tokens)) + std::int64_t(std::max(0, max_new_tokens));
  const std::uint64_t overflow_toks =
      (horizon_tokens > target_vram) ? std::uint64_t(horizon_tokens - target_vram) : 0ULL;
  return overflow_toks * kElasticKvParkedBytesPerToken;
}

inline std::uint64_t estimate_elastic_ram_bytes(int prompt_tokens, int dense_max_ctx, int prefill_chunk = 3072,
                                                bool kv_fp8 = false, int max_new_tokens = 0) noexcept {
  return estimate_elastic_parked_store_bytes(prompt_tokens, dense_max_ctx, prefill_chunk, max_new_tokens) +
         elastic_kv_working_set_bytes(dense_max_ctx, prefill_chunk, kv_fp8);
}

// Tuned variants: identical to the functions above for a default ElasticKvTuning.
inline std::uint64_t elastic_kv_working_set_bytes(int dense_max_ctx, int prefill_chunk, bool kv_fp8,
                                                  const ElasticKvTuning& tuning) noexcept {
  if (tuning.vram_max_tokens == 0 && tuning.vram_target_tokens == 0) {
    return elastic_kv_working_set_bytes(dense_max_ctx, prefill_chunk, kv_fp8);
  }
  const int target_vram = resolve_elastic_window(dense_max_ctx, prefill_chunk, tuning).vram_target_tokens;
  const int chunk = elastic_prefill_chunk(dense_max_ctx, prefill_chunk);
  const std::uint64_t row_bytes = kv_fp8 ? 1024ULL : 2048ULL;
  const std::uint64_t pass3_bytes = std::uint64_t(target_vram + chunk) * row_bytes;
  return std::max(kElasticKvMinCompactionScratchBytes, pass3_bytes) + kElasticKvRuntimeOverheadBytes;
}

// Host RAM the parked store retains. With Tier-3 spill only min(payload, ram_q4_cap_bytes) of the Q4_0 payload
// is resident; centroids, the retained index bound and the spill extents are always resident.
inline std::uint64_t estimate_elastic_parked_store_bytes(int prompt_tokens, int dense_max_ctx, int prefill_chunk,
                                                         int max_new_tokens, const ElasticKvTuning& tuning) noexcept {
  const int target_vram = resolve_elastic_window(dense_max_ctx, prefill_chunk, tuning).vram_target_tokens;
  const std::int64_t horizon_tokens =
      std::int64_t(std::max(0, prompt_tokens)) + std::int64_t(std::max(0, max_new_tokens));
  const std::uint64_t overflow_toks =
      (horizon_tokens > target_vram) ? std::uint64_t(horizon_tokens - target_vram) : 0ULL;
  if (!tuning.nvme_spill) return overflow_toks * kElasticKvParkedBytesPerToken;
  const std::uint64_t ram_payload =
      std::min(overflow_toks * kElasticKvQ4PayloadBytesPerToken, tuning.ram_q4_cap_bytes);
  return ram_payload + overflow_toks * (kElasticKvCentroidBytesPerToken + kElasticKvIndexMetaBytesPerToken +
                                        kElasticKvSpillExtentBytesPerToken);
}

inline std::uint64_t estimate_elastic_ram_bytes(int prompt_tokens, int dense_max_ctx, int prefill_chunk, bool kv_fp8,
                                                int max_new_tokens, const ElasticKvTuning& tuning) noexcept {
  return estimate_elastic_parked_store_bytes(prompt_tokens, dense_max_ctx, prefill_chunk, max_new_tokens, tuning) +
         elastic_kv_working_set_bytes(dense_max_ctx, prefill_chunk, kv_fp8, tuning);
}

inline std::string format_gib(std::uint64_t bytes) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.2f", double(bytes) / double(1ULL << 30));
  return std::string(buf);
}

inline ElasticKvAdmission evaluate_elastic_kv_admission(int prompt_tokens, int dense_max_ctx, int elastic_max_ctx,
                                                        bool strict_dense, bool elastic_enabled,
                                                        std::uint64_t available_host_ram_bytes,
                                                        int reserve_tokens = 0, int prefill_chunk = 3072,
                                                        int max_new_tokens = 0, bool kv_fp8 = false,
                                                        const ElasticKvTuning& tuning = {}) {
  ElasticKvAdmission out;
  out.available_host_ram_bytes = available_host_ram_bytes;
  const int res = std::max(0, reserve_tokens);

  if (prompt_tokens + res < dense_max_ctx) {
    out.decision = ElasticKvDecision::AllowQuiet;
    out.use_elastic = false;
    out.kv_mode = "dense";
    out.admitted_max_new_tokens = std::max(0, std::min(max_new_tokens, dense_max_ctx - prompt_tokens - res));
    return out;
  }

  if (strict_dense || !elastic_enabled) {
    out.decision = ElasticKvDecision::Refuse;
    out.use_elastic = false;
    out.kv_mode = "dense";
    std::ostringstream oss;
    oss << "prompt of " << prompt_tokens << " tokens exceeds dense max_ctx " << dense_max_ctx;
    if (strict_dense) oss << " (--strict-dense enabled)";
    out.error = oss.str();
    return out;
  }

  const int eff_max = std::max(dense_max_ctx, elastic_max_ctx);
  if (prompt_tokens >= eff_max) {
    out.decision = ElasticKvDecision::Refuse;
    out.use_elastic = true;
    out.kv_mode = "elastic-arm3";
    std::ostringstream oss;
    oss << "prompt of " << prompt_tokens << " tokens exceeds elastic-arm3 context limit " << eff_max
        << " tokens (verified zero-flag 2M ceiling)";
    out.error = oss.str();
    return out;
  }

  const int bounded_new = std::max(0, std::min(max_new_tokens, eff_max - prompt_tokens));
  out.use_elastic = true;
  out.kv_mode = "elastic-arm3";
  out.admitted_max_new_tokens = bounded_new;
  out.estimated_host_ram_bytes =
      estimate_elastic_ram_bytes(prompt_tokens, dense_max_ctx, prefill_chunk, kv_fp8, bounded_new, tuning);
  if (available_host_ram_bytes == 0) {
    out.decision = ElasticKvDecision::Refuse;
    out.host_ram_fraction = 1.0;
    out.error = "refusing elastic-arm3 upfront before OOM: available host RAM is 0 GiB (exhausted cgroup limit or "
                "unreadable MemAvailable; needed ~" +
                format_gib(out.estimated_host_ram_bytes) + " GiB; pass --strict-dense for dense-only cap " +
                std::to_string(dense_max_ctx) + ")";
    return out;
  }

  const std::uint64_t working_set = elastic_kv_working_set_bytes(dense_max_ctx, prefill_chunk, kv_fp8, tuning);
  const std::uint64_t admitted_total =
      std::uint64_t(double(available_host_ram_bytes) * kElasticKvRefuseRamFraction);
  out.admitted_store_ram_bytes = (admitted_total > working_set) ? (admitted_total - working_set) : 0ULL;

  out.host_ram_fraction = double(out.estimated_host_ram_bytes) / double(available_host_ram_bytes);
  if (out.host_ram_fraction > kElasticKvRefuseRamFraction) {
    char pct[24];
    std::snprintf(pct, sizeof(pct), "%.1f", out.host_ram_fraction * 100.0);
    out.decision = ElasticKvDecision::Refuse;
    out.admitted_store_ram_bytes = 0;
    out.error = "refusing elastic-arm3 upfront before OOM: prompt of " + std::to_string(prompt_tokens) +
                " tokens + " + std::to_string(bounded_new) + " max output tokens requires ~" +
                format_gib(out.estimated_host_ram_bytes) + " GiB host RAM (" + pct + "% > 80% of " +
                format_gib(available_host_ram_bytes) +
                " GiB available host RAM); shorten the prompt/max_tokens, free host RAM, or pass --strict-dense for "
                "dense-only cap " +
                std::to_string(dense_max_ctx);
    return out;
  }

  if (out.host_ram_fraction > kElasticKvQuietRamFraction) {
    char pct[24];
    std::snprintf(pct, sizeof(pct), "%.1f", out.host_ram_fraction * 100.0);
    out.decision = ElasticKvDecision::AllowWarn;
    out.warning = "elastic-arm3 host RAM estimate " + format_gib(out.estimated_host_ram_bytes) + " GiB (" + pct +
                  "% of " + format_gib(available_host_ram_bytes) + " GiB available host RAM, >50% warning threshold)";
    return out;
  }

  out.decision = ElasticKvDecision::AllowQuiet;
  return out;
}

}  // namespace ingine::model
