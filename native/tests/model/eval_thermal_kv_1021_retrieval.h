// Retrieval used by eval_thermal_kv_1021 for the published 20M-token repro
// (docs/evidence/long_context_videos/thermal_kv_20m_one_rtx4090.md). NOT the serving retrieval.
//
// The server (model/generator.cpp) ranks parked pages with DeepMetalRamStore::retrieve_top_k_v3 and nothing in
// this file is linked into it. The published repro command passes five options that retrieve_top_k_v3 does not
// have (--v3-rare-idf-selectivity, --v3-idf-df-power, --v3-min-idf-ratio, --continuation-halo-pages,
// --max-rehydrate-pages), so this file carries a copy of that function extended with exactly those options, as
// they behave on branch repro/thermal-kv-20m-nvme (3b00307) with its Repulsor, OasisKV and soft-query terms
// removed. It reads the store only through its public const accessors.
//
// With the five options at their neutral values the copy selects the same pages as retrieve_top_k_v3, with one
// deliberate exception kept from the branch: with two_hop_bridge on and a single primary hit, the copy still
// runs the bridge pass (retrieve_top_k_v3 requires at least two). test_eval_thermal_kv_1021_retrieval_cpu.cpp
// pins the equality so the copy cannot drift from the store unnoticed.
#pragma once

#include "model/thermal_kv_1021.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace ingine::model::thermal1021::repro20m {

struct ReproRetrievalOptions {
  RetrievalOptions base;                     // options shared with DeepMetalRamStore::retrieve_top_k_v3
  bool inverse_sqrt_df_selectivity = false;  // rare-term selectivity w = idf / sqrt(df) when idf_df_power == 0
  double idf_df_power = 0.0;                 // w = idf / df^p (0 => plain idf; 1.0 => idf / df)
  double min_idf_ratio = 0.0;                // 0 => off; > 0 => drop primary/bridge hits below ratio * peak idf
  int continuation_halo_pages = 0;           // 0 => off; n => append up to n contiguous successor pages per hit
  int max_rehydrate_pages = 0;               // 0 => top_k * (1 + halo); > 0 => hard cap on returned pages
};

struct ReproRetrievalStats {
  bool used_coarse_shortlist = false;
  std::size_t pages_total = 0;
  std::size_t candidates_scored = 0;
  int primary_hits = 0;
  int continuation_hits = 0;
};

// logical_start -> page_id over a store's parked pages (the latest page wins a duplicate start). Kept outside
// the store so the store carries no extra retained heap for it; sync() picks up pages parked since the last call.
class PageStartIndex {
 public:
  void sync(const DeepMetalRamStore& store);
  int find(std::int64_t logical_start) const noexcept;
  std::size_t synced_pages() const noexcept { return synced_; }

 private:
  std::unordered_map<std::int64_t, int> by_start_;
  std::size_t synced_ = 0;
};

// hop_pass of a returned hit: 1 = direct, 2 = rare-IDF bridge, 3 = continuation halo.
// `active_gap_next_starts`: logical starts of parked pages that directly follow a page still held in VRAM;
// each seeds a continuation chain when continuation_halo_pages > 0.
std::vector<PageRetrievalHit> retrieve_top_k(
    const DeepMetalRamStore& store, PageStartIndex& start_index,
    const std::array<std::vector<float>, kNumFullVisits>& q_visits, int n_q_tokens, int top_k,
    bool skip_taboo_suppressed, const ReproRetrievalOptions& opts,
    const std::vector<std::int32_t>* query_token_ids = nullptr, ReproRetrievalStats* out_stats = nullptr,
    const std::vector<std::int64_t>* active_gap_next_starts = nullptr);

}  // namespace ingine::model::thermal1021::repro20m
