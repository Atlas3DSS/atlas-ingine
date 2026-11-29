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
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <optional>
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
//   - Per-page index/metadata upper bound: 1 KiB coarse FP16 [512] + 1 KiB unique_token_ids (<=256 int32)
//     + 1 KiB inverted posting entries (<=256 int32) + 4 KiB record/vector/hash-bucket overhead = 7 KiB / 256 tok = 28 B/tok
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
inline constexpr std::uint64_t kElasticKvIndexMetaBytesPerToken =
    (kElasticKvCoarseDims * 2ULL + kElasticKvMicroPageTokens * 4ULL * 2ULL + 4096ULL) /
    kElasticKvMicroPageTokens;  // 28 B/tok
inline constexpr std::uint64_t kElasticKvParkedBytesPerToken =
    kElasticKvQ4PayloadBytesPerToken + kElasticKvCentroidBytesPerToken + kElasticKvIndexMetaBytesPerToken;  // 9,500 B/tok

inline constexpr std::uint64_t kElasticKvRuntimeOverheadBytes = 512ULL << 20;  // 512 MiB rehydration/ledger headroom
inline constexpr std::uint64_t kElasticKvMinCompactionScratchBytes = 16ULL << 20;  // Pass 1/2 per-page score/park cap
inline constexpr bool kElasticKvRepulsorDefaultEnabled = false;

enum class ElasticKvDecision : std::uint8_t {
  AllowQuiet = 0,
  AllowWarn = 1,
  Refuse = 2,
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

inline std::string format_gib(std::uint64_t bytes) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.2f", double(bytes) / double(1ULL << 30));
  return std::string(buf);
}

inline ElasticKvAdmission evaluate_elastic_kv_admission(int prompt_tokens, int dense_max_ctx, int elastic_max_ctx,
                                                        bool strict_dense, bool elastic_enabled,
                                                        std::uint64_t available_host_ram_bytes,
                                                        int reserve_tokens = 0, int prefill_chunk = 3072,
                                                        int max_new_tokens = 0, bool kv_fp8 = false) {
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
      estimate_elastic_ram_bytes(prompt_tokens, dense_max_ctx, prefill_chunk, kv_fp8, bounded_new);
  if (available_host_ram_bytes == 0) {
    out.decision = ElasticKvDecision::Refuse;
    out.host_ram_fraction = 1.0;
    out.error = "refusing elastic-arm3 upfront before OOM: available host RAM is 0 GiB (exhausted cgroup limit or "
                "unreadable MemAvailable; needed ~" +
                format_gib(out.estimated_host_ram_bytes) + " GiB; pass --strict-dense for dense-only cap " +
                std::to_string(dense_max_ctx) + ")";
    return out;
  }

  const std::uint64_t working_set = elastic_kv_working_set_bytes(dense_max_ctx, prefill_chunk, kv_fp8);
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
