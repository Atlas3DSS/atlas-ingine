// CPU tests for the eval-only retrieval of eval_thermal_kv_1021 (eval_thermal_kv_1021_retrieval.h).
//   1. Drift guard: with its five extra options at neutral values the copy must return the same pages, in the
//      same order, with bit-identical scores, as DeepMetalRamStore::retrieve_top_k_v3 on a synthetic store.
//   2. The five options behave as the published 20M repro relies on (rare-IDF selectivity, IDF knee,
//      continuation halo with out-of-order parking, active-gap continuation, max-rehydrate cap).
#include "eval_thermal_kv_1021_retrieval.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

using namespace ingine::model::thermal1021;
using namespace ingine::model::thermal1021::repro20m;

namespace {

#define CHECK(cond, msg)                                                                           \
  do {                                                                                             \
    if (!(cond)) {                                                                                 \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                       \
      std::exit(1);                                                                                \
    }                                                                                              \
  } while (0)

// Deterministic pseudo-random float in [-1, 1).
float prand(std::uint32_t& state) {
  state = state * 1664525u + 1013904223u;
  return float(state >> 8) * (2.0f / 16777216.0f) - 1.0f;
}

void park_synthetic_page(DeepMetalRamStore& ram, std::int64_t lstart, std::uint32_t seed,
                         const std::vector<std::int32_t>& toks, bool taboo) {
  const int mp = kDefaultMicroPageTokens;
  std::array<std::vector<float>, kNumFullVisits> k, v;
  std::array<const float*, kNumFullVisits> pk{}, pv{};
  std::uint32_t st = seed * 2654435761u + 12345u;
  for (int fi = 0; fi < kNumFullVisits; ++fi) {
    k[std::size_t(fi)].resize(std::size_t(mp) * kKvDim);
    v[std::size_t(fi)].assign(std::size_t(mp) * kKvDim, 0.125f);
    // One random direction per 64-token sub-block plus a small per-token perturbation on a few channels.
    for (int sb = 0; sb < mp / kSubBlockTokens; ++sb) {
      std::array<float, kKvDim> dir{};
      for (int c = 0; c < kKvDim; ++c) dir[std::size_t(c)] = prand(st);
      for (int t = sb * kSubBlockTokens; t < (sb + 1) * kSubBlockTokens; ++t) {
        float* row = k[std::size_t(fi)].data() + std::size_t(t) * kKvDim;
        for (int c = 0; c < kKvDim; ++c) row[c] = dir[std::size_t(c)];
        row[(t * 37 + fi) % kKvDim] += 0.25f * prand(st);
      }
    }
    pk[std::size_t(fi)] = k[std::size_t(fi)].data();
    pv[std::size_t(fi)] = v[std::size_t(fi)].data();
  }
  CHECK(ram.park_page_f32(lstart, mp, pk, pv, 0.5, 0.0, StorageAction::WarmHostRamPark, std::nullopt, taboo, &toks) >= 0,
        "park synthetic page");
}

void expect_same_hits(const std::vector<PageRetrievalHit>& a, const std::vector<PageRetrievalHit>& b, const char* what) {
  if (a.size() != b.size()) {
    std::fprintf(stderr, "FAIL: %s: hit counts differ (store %zu vs eval copy %zu)\n", what, a.size(), b.size());
    std::exit(1);
  }
  for (std::size_t i = 0; i < a.size(); ++i) {
    const bool same = a[i].page_id == b[i].page_id && a[i].logical_start == b[i].logical_start &&
                      a[i].logical_end == b[i].logical_end && a[i].hop_pass == b[i].hop_pass &&
                      a[i].suppressed == b[i].suppressed &&
                      std::memcmp(&a[i].raw_query_score, &b[i].raw_query_score, sizeof(double)) == 0 &&
                      std::memcmp(&a[i].final_score, &b[i].final_score, sizeof(double)) == 0;
    if (!same) {
      std::fprintf(stderr, "FAIL: %s: hit %zu differs (store page %d score %.17g hop %d vs eval copy page %d score %.17g hop %d)\n",
                   what, i, a[i].page_id, a[i].final_score, a[i].hop_pass, b[i].page_id, b[i].final_score,
                   b[i].hop_pass);
      std::exit(1);
    }
  }
}

void test_neutral_options_match_store_retrieval() {
  DeepMetalRamStore ram(2ULL << 30);
  const int mp = kDefaultMicroPageTokens;
  const int n_pages = 192;
  std::uint32_t tok_state = 99u;
  for (int i = 0; i < n_pages; ++i) {
    // A few common tokens, a mid-frequency topic token, rare tokens shared by 2-4 pages (bridge material) and
    // page-unique tokens, so every IDF and posting-list branch of the retrieval is exercised.
    std::vector<std::int32_t> toks = {10, 11, 12 + (i % 3), 300 + (i % 24), 5000 + (i / 3), 9000 + i};
    if (i % 7 == 0) toks.push_back(7000 + (i / 14));
    tok_state = tok_state * 1664525u + 1013904223u;
    toks.push_back(20000 + int(tok_state % 40u));
    park_synthetic_page(ram, 64 + std::int64_t(i) * mp, std::uint32_t(i + 1), toks, /*taboo=*/(i % 29 == 5));
  }
  CHECK(ram.page_count() == std::size_t(n_pages), "synthetic store populated");

  struct Query {
    std::array<std::vector<float>, kNumFullVisits> q;
    int n_tokens;
    std::vector<std::int32_t> ids;
  };
  std::vector<Query> queries;
  for (int qi = 0; qi < 6; ++qi) {
    Query qu;
    qu.n_tokens = 1 + (qi % 3) * 5;  // 1, 6, 11 query tokens
    std::uint32_t st = 7777u + std::uint32_t(qi) * 131u;
    for (int fi = 0; fi < kNumFullVisits; ++fi) {
      qu.q[std::size_t(fi)].resize(std::size_t(qu.n_tokens) * kQHeads * kHeadDim);
      for (float& x : qu.q[std::size_t(fi)]) x = prand(st);
    }
    const int anchor = (qi * 31 + 4) % n_pages;
    qu.ids = {10, 11, 300 + (anchor % 24), 5000 + (anchor / 3), 9000 + anchor, 123456};
    queries.push_back(std::move(qu));
  }

  struct Config {
    const char* name;
    RetrievalOptions opts;
    bool skip_taboo;
    bool with_ids;
  };
  std::vector<Config> configs;
  configs.push_back({"defaults", RetrievalOptions{}, false, true});
  configs.push_back({"defaults, no query ids", RetrievalOptions{}, false, false});
  configs.push_back({"defaults, skip taboo", RetrievalOptions{}, true, true});
  {
    RetrievalOptions o;
    o.idf_weight = 0.0;
    configs.push_back({"idf_weight 0", o, false, true});
  }
  {
    RetrievalOptions o;
    o.two_hop_bridge = true;
    configs.push_back({"two-hop bridge", o, false, true});
    o.two_hop_pass1_k = 3;
    configs.push_back({"two-hop bridge, pass1_k 3", o, true, true});
  }
  {
    RetrievalOptions o;
    o.coarse_scan_threshold = 64;  // 192 pages > 64 => coarse shortlist path
    o.coarse_shortlist_k = 48;
    configs.push_back({"coarse shortlist", o, false, true});
    o.two_hop_bridge = true;
    o.two_hop_pass1_k = 3;
    configs.push_back({"coarse shortlist + two-hop bridge", o, false, true});
  }
  {
    RetrievalOptions o;
    o.use_head_weights = true;
    for (int i = 0; i < kNumFullVisits * kKvHeads; ++i) o.head_weights[std::size_t(i)] = float((i * 5) % 7);
    configs.push_back({"head weights", o, false, true});
  }

  int compared = 0;
  bool saw_bridge_hit = false, saw_coarse = false;
  for (const Config& cfg : configs) {
    for (const Query& qu : queries) {
      for (int top_k : {1, 4, 8, 16}) {
        const std::vector<std::int32_t>* ids = cfg.with_ids ? &qu.ids : nullptr;
        const auto ref = ram.retrieve_top_k_v3(qu.q, qu.n_tokens, top_k, cfg.skip_taboo, cfg.opts, ids);
        // The copy's bridge pass also runs from a single primary hit; the store requires two. That one
        // documented difference only shows when exactly one primary hit exists, which this store never yields.
        ReproRetrievalOptions ropts;
        ropts.base = cfg.opts;
        PageStartIndex index;
        ReproRetrievalStats stats;
        const auto got = retrieve_top_k(ram, index, qu.q, qu.n_tokens, top_k, cfg.skip_taboo, ropts, ids, &stats);
        expect_same_hits(ref, got, cfg.name);
        CHECK(stats.continuation_hits == 0 && stats.primary_hits == int(got.size()),
              "neutral options add no continuation pages");
        CHECK(stats.pages_total == std::size_t(n_pages), "stats report the store size");
        for (const auto& h : got) {
          if (h.hop_pass == 2) saw_bridge_hit = true;
          CHECK(!(cfg.skip_taboo && h.suppressed), "suppressed pages skipped when asked");
        }
        if (stats.used_coarse_shortlist) saw_coarse = true;
        ++compared;
      }
    }
  }
  CHECK(saw_bridge_hit, "the comparison must exercise the two-hop bridge pass");
  CHECK(saw_coarse, "the comparison must exercise the coarse shortlist path");
  std::printf("  [OK] test_neutral_options_match_store_retrieval (%d retrievals: same pages, order and score bits as retrieve_top_k_v3)\n",
              compared);
}

void test_repro_options_halo_and_rare_idf_selectivity() {
  DeepMetalRamStore ram(2ULL << 30);
  const int mp = kDefaultMicroPageTokens;
  std::array<std::vector<float>, kNumFullVisits> zero_k, zero_v;
  std::array<const float*, kNumFullVisits> pk{}, pv{};
  for (int fi = 0; fi < kNumFullVisits; ++fi) {
    zero_k[std::size_t(fi)].assign(std::size_t(mp) * kKvDim, 0.05f);
    zero_v[std::size_t(fi)].assign(std::size_t(mp) * kKvDim, 0.0f);
    pk[std::size_t(fi)] = zero_k[std::size_t(fi)].data();
    pv[std::size_t(fi)] = zero_v[std::size_t(fi)].data();
  }
  auto park_toks = [&](std::int64_t lstart, const std::vector<std::int32_t>& toks) {
    return ram.park_page_f32(lstart, mp, pk, pv, 0.5, 0.0, StorageAction::WarmHostRamPark, std::nullopt, false, &toks);
  };

  // 160 neutral filler pages so the corpus size is realistic.
  for (int i = 0; i < 160; ++i) {
    std::vector<std::int32_t> ft = {1000 + (i % 16), 2000 + (i % 16)};
    CHECK(park_toks(64LL + std::int64_t(i) * mp, ft) >= 0, "filler");
  }
  // 40 sibling distractors sharing 12 template tokens (5001..5012).
  std::vector<std::int32_t> tpl = {5001, 5002, 5003, 5004, 5005, 5006, 5007, 5008, 5009, 5010, 5011, 5012};
  for (int s = 0; s < 40; ++s) {
    std::vector<std::int32_t> dt = tpl;
    dt.push_back(70000 + s);
    CHECK(park_toks(64LL + std::int64_t(300 + s * 2) * mp, dt) >= 0, "sibling");
  }
  // Target page P has 2 template tokens + 1 rare query entity (99001, df = 1). Its chronological successor P+1
  // is parked later, after an unrelated page, so continuation must resolve by logical start, not by page id.
  const std::int64_t ls_p = 64LL + 500LL * mp;
  const std::int64_t ls_p1 = ls_p + mp;
  const int pid_p = park_toks(ls_p, {5001, 5002, 99001});
  CHECK(park_toks(64LL + 600LL * mp, {1001, 2001}) >= 0, "intervening page");
  const int pid_p1 = park_toks(ls_p1, {88888, 1002});  // no lexical overlap with the query
  CHECK(pid_p >= 0 && pid_p1 == pid_p + 2, "P+1 parked out of order (page_id != pid_p + 1)");

  std::array<std::vector<float>, kNumFullVisits> qv;
  for (int fi = 0; fi < kNumFullVisits; ++fi) qv[std::size_t(fi)].assign(std::size_t(kQHeads * kHeadDim), 0.05f);
  std::vector<std::int32_t> q_ids = tpl;
  q_ids.push_back(99001);

  PageStartIndex index;
  ReproRetrievalOptions opt_c;
  opt_c.base.idf_weight = 0.6;
  opt_c.inverse_sqrt_df_selectivity = true;
  opt_c.continuation_halo_pages = 1;
  opt_c.max_rehydrate_pages = 8;
  opt_c.base.coarse_scan_threshold = 100;  // force the coarse shortlist path on ~203 pages
  ReproRetrievalStats st{};
  auto hits = retrieve_top_k(ram, index, qv, 1, 4, false, opt_c, &q_ids, &st);
  CHECK(st.used_coarse_shortlist, "coarse shortlist reported in stats");
  CHECK(st.primary_hits == 4 && int(hits.size()) <= 8, "primary = 4 and hard cap <= 8 respected");
  CHECK(hits[0].page_id == pid_p, "rare-entity page P ranked #1 above 40 sibling distractors under idf / sqrt(df)");
  bool found_p1 = false;
  for (const auto& h : hits) {
    if (h.page_id == pid_p1 && h.hop_pass == 3) found_p1 = true;
  }
  CHECK(found_p1, "out-of-order continuation page P+1 appended with hop_pass = 3");
  CHECK(index.synced_pages() == ram.page_count(), "page start index follows the store");

  // idf / df with the 0.45 knee prunes all 40 siblings (one primary hit), and an active-gap start pulls the
  // parked successor of a page still held in VRAM, inside max_rehydrate_pages = 8. A later park must be seen.
  const std::int64_t ls_hot_tail = 64LL + 701LL * mp;
  const int pid_hot_tail = park_toks(ls_hot_tail, {77777, 1003});
  CHECK(pid_hot_tail >= 0, "park the successor of a hot page");
  ReproRetrievalOptions opt_b2 = opt_c;
  opt_b2.idf_df_power = 1.0;
  opt_b2.min_idf_ratio = 0.45;
  opt_b2.base.two_hop_bridge = true;
  opt_b2.base.two_hop_pass1_k = 3;
  ReproRetrievalStats st_b2{};
  std::vector<std::int64_t> active_gaps = {ls_hot_tail};
  auto hits_b2 = retrieve_top_k(ram, index, qv, 1, 4, false, opt_b2, &q_ids, &st_b2, &active_gaps);
  CHECK(st_b2.primary_hits == 1, "min_idf_ratio 0.45 with idf / df leaves the one true hit");
  bool found_b2_p = false, found_b2_p1 = false, found_b2_hot_tail = false;
  for (const auto& h : hits_b2) {
    if (h.page_id == pid_p) found_b2_p = true;
    if (h.page_id == pid_p1 && h.hop_pass == 3) found_b2_p1 = true;
    if (h.page_id == pid_hot_tail && h.hop_pass == 3) found_b2_hot_tail = true;
  }
  CHECK(found_b2_p && found_b2_p1 && found_b2_hot_tail && int(hits_b2.size()) == 3,
        "exactly P, P+1 and the active-gap successor are returned, no sibling distractor");
  CHECK(st_b2.continuation_hits == 2, "two continuation pages counted");

  // Under a tight cap the primary hit's own continuation wins ahead of active-gap starts.
  ReproRetrievalOptions opt_b3 = opt_b2;
  opt_b3.max_rehydrate_pages = 2;
  auto hits_b3 = retrieve_top_k(ram, index, qv, 1, 4, false, opt_b3, &q_ids, nullptr, &active_gaps);
  CHECK(int(hits_b3.size()) == 2 && hits_b3[0].page_id == pid_p && hits_b3[1].page_id == pid_p1,
        "P+1 prioritized ahead of active-gap starts under max_rehydrate_pages = 2");

  // Halo off returns primaries only, even when active-gap starts are supplied.
  ReproRetrievalOptions opt_nohalo = opt_b2;
  opt_nohalo.continuation_halo_pages = 0;
  auto hits_nohalo = retrieve_top_k(ram, index, qv, 1, 4, false, opt_nohalo, &q_ids, nullptr, &active_gaps);
  for (const auto& h : hits_nohalo) CHECK(h.hop_pass != 3, "no continuation pages when the halo is off");

  // PageStartIndex: latest page wins a duplicate logical start; unknown starts return -1; a cleared store resets it.
  CHECK(index.find(ls_p1) == pid_p1 && index.find(ls_p + 7) == -1, "start index lookups");
  const int pid_dup = park_toks(ls_p1, {4242});
  index.sync(ram);
  CHECK(index.find(ls_p1) == pid_dup, "latest page wins a duplicate logical start");
  ram.clear();
  index.sync(ram);
  CHECK(index.synced_pages() == 0 && index.find(ls_p1) == -1, "index resets after the store is cleared");
  std::printf("  [OK] test_repro_options_halo_and_rare_idf_selectivity (idf/df + knee + P+1 priority + active gap + cap)\n");
}


void test_store_v3_matches_repro_retrieval_all_modes() {
  DeepMetalRamStore ram(2ULL << 30);
  const int mp = kDefaultMicroPageTokens;
  const int n_pages = 220;
  std::uint32_t tok_state = 20261201u;
  for (int i = 0; i < n_pages; ++i) {
    // Include common tokens, sibling template tokens, rare bridge tokens (df=2..4), and page-unique tokens.
    std::vector<std::int32_t> toks = {10, 11, 5001, 5002 + (i % 6), 5000 + (i / 3), 9000 + i};
    if (i % 5 == 0) toks.push_back(7000 + (i / 10));
    tok_state = tok_state * 1664525u + 1013904223u;
    toks.push_back(20000 + int(tok_state % 50u));
    // Park some pages out of logical order so continuation halo must use logical_start -> page_id.
    const std::int64_t lstart = (i == 180) ? (64 + std::int64_t(185) * mp)
                                           : ((i == 185) ? (64 + std::int64_t(180) * mp)
                                                         : (64 + std::int64_t(i) * mp));
    park_synthetic_page(ram, lstart, std::uint32_t(i + 1), toks, /*taboo=*/(i % 31 == 7));
  }

  std::array<std::vector<float>, kNumFullVisits> qv;
  const int n_q = 6;
  std::uint32_t qst = 424242u;
  for (int fi = 0; fi < kNumFullVisits; ++fi) {
    qv[std::size_t(fi)].resize(std::size_t(n_q) * kQHeads * kHeadDim);
    for (float& x : qv[std::size_t(fi)]) x = prand(qst);
  }
  const std::vector<std::int32_t> q_ids = {10, 11, 5001, 5002, 5000 + (180 / 3), 9000 + 180, 7000 + (180 / 10)};
  const std::vector<std::int64_t> active_gaps = {64 + std::int64_t(10) * mp, 64 + std::int64_t(185) * mp};

  struct V3Case {
    const char* name;
    RetrievalOptions opts;
    int top_k;
    bool skip_taboo;
    bool with_gaps;
  };
  std::vector<V3Case> cases;
  {
    RetrievalOptions o;
    o.inverse_sqrt_df_selectivity = true;
    o.continuation_halo_pages = 1;
    o.max_rehydrate_pages = 8;
    cases.push_back({"rare-idf sqrt(df) + halo", o, 4, false, false});
  }
  {
    RetrievalOptions o;
    o.inverse_sqrt_df_selectivity = true;
    o.idf_df_power = 1.0;
    o.min_idf_ratio = 0.45;
    o.two_hop_bridge = true;
    o.two_hop_pass1_k = 3;
    o.continuation_halo_pages = 1;
    o.max_rehydrate_pages = 8;
    cases.push_back({"Phase-B 10M 24/24 preset (full scan)", o, 4, false, true});
    o.coarse_scan_threshold = 100;
    o.coarse_shortlist_k = 64;
    cases.push_back({"Phase-B 10M 24/24 preset (coarse shortlist)", o, 4, true, true});
  }
  {
    RetrievalOptions o;
    o.idf_df_power = 1.0;
    o.min_idf_ratio = 0.85;
    o.two_hop_bridge = true;
    o.two_hop_pass1_k = 3;
    o.continuation_halo_pages = 2;
    o.max_rehydrate_pages = 6;
    cases.push_back({"high knee + single-hit two-hop + halo=2 cap=6", o, 4, false, true});
  }

  PageStartIndex index;
  bool saw_hop2 = false, saw_hop3 = false, saw_coarse = false;
  for (const auto& c : cases) {
    ReproRetrievalOptions ropts;
    ropts.base = c.opts;
    ropts.inverse_sqrt_df_selectivity = c.opts.inverse_sqrt_df_selectivity;
    ropts.idf_df_power = c.opts.idf_df_power;
    ropts.min_idf_ratio = c.opts.min_idf_ratio;
    ropts.continuation_halo_pages = c.opts.continuation_halo_pages;
    ropts.max_rehydrate_pages = c.opts.max_rehydrate_pages;

    const auto* gaps_ptr = c.with_gaps ? &active_gaps : nullptr;
    ReproRetrievalStats est{};
    const auto eval_hits = retrieve_top_k(ram, index, qv, n_q, c.top_k, c.skip_taboo, ropts, &q_ids, &est, gaps_ptr);

    RetrievalStats sst{};
    const auto store_hits =
        ram.retrieve_top_k_v3(qv, n_q, c.top_k, c.skip_taboo, c.opts, &q_ids, &sst, gaps_ptr);

    expect_same_hits(store_hits, eval_hits, c.name);
    CHECK(sst.used_coarse_shortlist == est.used_coarse_shortlist && sst.pages_total == est.pages_total &&
              sst.candidates_scored == est.candidates_scored && sst.primary_hits == est.primary_hits &&
              sst.continuation_hits == est.continuation_hits,
          "store RetrievalStats match repro ReproRetrievalStats");
    for (const auto& h : store_hits) {
      if (h.hop_pass == 2) saw_hop2 = true;
      if (h.hop_pass == 3) saw_hop3 = true;
    }
    if (sst.used_coarse_shortlist) saw_coarse = true;
  }
  CHECK(saw_hop2, "v3 parity suite exercised hop_pass=2 bridge hits");
  CHECK(saw_hop3, "v3 parity suite exercised hop_pass=3 continuation halo hits");
  CHECK(saw_coarse, "v3 parity suite exercised Stage-1 coarse shortlist");
  CHECK(ram.find_page_by_logical_start(64 + std::int64_t(185) * mp) == 180,
        "lazy logical_start index resolves out-of-order page");
  ram.clear();
  CHECK(ram.find_page_by_logical_start(64 + std::int64_t(185) * mp) == -1,
        "lazy logical_start index resets on clear()");
  std::printf("  [OK] test_store_v3_matches_repro_retrieval_all_modes (%zu v3 presets bit-identical to evaluator)\n",
              cases.size());
}

void test_active_gap_seeding_and_max_rehydrate_cap() {
  constexpr int mp = kDefaultMicroPageTokens;
  constexpr int n_sinks = 64;
  constexpr int recent_tail = 64;
  DeepMetalRamStore ram(256ULL << 20);
  // Park 12 filler pages (logical starts 2048..5119), plus parked continuation pages at
  // logical_start = 64 + mp (320) and logical_start = 64 + 3*mp (832) whose predecessors stay hot in VRAM.
  const std::int64_t gap1_next = n_sinks + mp;
  const std::int64_t gap2_next = n_sinks + 3 * mp;
  std::vector<std::int32_t> prompt(8192, 10);
  const std::int32_t rare_tid = 9001;
  const std::int32_t low_wt_tid = 9002;
  const std::int32_t distractor_tid = 9003;
  // Put rare_tid in active gap segment [64..319] (next_ls = 320) AND in 2 parked pages (df_p = 2, df_a = 1 -> df_tot = 3).
  prompt[std::size_t(n_sinks + 10)] = rare_tid;
  // Put a second active gap at [64+2*mp..64+3*mp-1] (next_ls = 832) containing only a high-df filler token.
  prompt[std::size_t(n_sinks + 2 * mp + 10)] = distractor_tid;

  for (int i = 0; i < 12; ++i) {
    std::vector<std::int32_t> tids(mp, 20 + i);
    if (i < 2) tids[0] = rare_tid;
    if (i < 6) tids[1] = distractor_tid;
    if (i == 3) tids[2] = low_wt_tid;
    park_synthetic_page(ram, 2048 + std::int64_t(i) * mp, 0x7000u + std::uint32_t(i), tids, false);
  }
  park_synthetic_page(ram, gap1_next, 0x8001u, std::vector<std::int32_t>(mp, 777), false);
  park_synthetic_page(ram, gap2_next, 0x8002u, std::vector<std::int32_t>(mp, 778), false);
  const int cont_pid = ram.find_page_by_logical_start(gap1_next);
  CHECK(cont_pid >= 0, "continuation page indexed by logical_start");

  // Active VRAM holds sinks [0..63], active seg 1 [64..319] (gap -> 320), active seg 2 [576..831] (gap -> 832),
  // and recent tail [6000..6063].
  std::vector<std::int64_t> active_lpos;
  for (int i = 0; i < n_sinks; ++i) active_lpos.push_back(i);
  for (int i = n_sinks; i < n_sinks + mp; ++i) active_lpos.push_back(i);
  for (int i = n_sinks + 2 * mp; i < n_sinks + 3 * mp; ++i) active_lpos.push_back(i);
  for (int i = 6000; i < 6000 + recent_tail; ++i) active_lpos.push_back(i);

  // Query includes 20 unseen chat-template/framing tokens (absent from both ram_store and active gaps!)
  // alongside rare_tid. Unseen tokens have df_tot == 0 and must be skipped rather than getting df=1 weight.
  std::vector<std::int32_t> q_ids = {rare_tid};
  for (int u = 0; u < 20; ++u) q_ids.push_back(50000 + u);

  RetrievalOptions opts;
  opts.inverse_sqrt_df_selectivity = true;
  opts.idf_df_power = 1.0;
  opts.min_idf_ratio = 0.45;
  opts.two_hop_bridge = true;
  opts.two_hop_pass1_k = 3;
  opts.continuation_halo_pages = 1;
  opts.max_rehydrate_pages = 8;

  const auto seeds = ram.select_active_gap_next_starts(
      active_lpos, prompt, q_ids, n_sinks, recent_tail, mp, opts);
  CHECK(seeds.size() == 1 && seeds[0] == gap1_next,
        "unseen chat-template tokens must not dilute active-gap IDF below min_seg_idf");

  // Passing seeds into retrieve_top_k_v3 rehydrates continuation page gap1_next (hop_pass=3).
  std::array<std::vector<float>, kNumFullVisits> qv;
  std::uint32_t qst = 0x9999u;
  for (int fi = 0; fi < kNumFullVisits; ++fi) {
    qv[std::size_t(fi)].resize(std::size_t(4) * kQHeads * kHeadDim);
    for (float& x : qv[std::size_t(fi)]) x = prand(qst);
  }
  const auto hits = ram.retrieve_top_k_v3(qv, 4, 2, false, opts, &q_ids, nullptr, &seeds);
  bool found_cont = false;
  for (const auto& h : hits) {
    if (h.page_id == cont_pid && h.logical_start == gap1_next && h.hop_pass == 3) found_cont = true;
  }
  CHECK(found_cont, "active-gap seed rehydrates parked continuation page via retrieve_top_k_v3");

  // Verify min_seg_idf floor max(0.35, min_idf_ratio): when a gap only holds distractor_tid (high df)
  // while query asks for both rare low_wt_tid (df=1) and distractor_tid (df=7), seg_idf < 0.35 -> not seeded.
  RetrievalOptions low_floor = opts;
  low_floor.min_idf_ratio = 0.0;
  const std::vector<std::int32_t> q_low = {low_wt_tid, distractor_tid};
  const auto no_seeds = ram.select_active_gap_next_starts(
      active_lpos, prompt, q_low, n_sinks, recent_tail, mp, low_floor);
  CHECK(no_seeds.empty(), "min_seg_idf enforces 0.35 floor even when min_idf_ratio == 0.0");

  // Verify max_rehydrate_pages is strictly enforced by retrieve_top_k_v3 even when continuation_halo_pages == 0.
  RetrievalOptions cap_no_halo;
  cap_no_halo.continuation_halo_pages = 0;
  cap_no_halo.max_rehydrate_pages = 2;
  RetrievalStats cap_stats{};
  const auto capped_hits = ram.retrieve_top_k_v3(qv, 4, 8, false, cap_no_halo, &q_ids, &cap_stats);
  CHECK(capped_hits.size() == 2 && cap_stats.primary_hits == 2 && cap_stats.continuation_hits == 0,
        "max_rehydrate_pages caps hits even when continuation_halo_pages == 0");

  std::printf("  [OK] test_active_gap_seeding_and_max_rehydrate_cap (no template IDF dilution + cap with halo=0)\n");
}

}  // namespace

int main() {
  std::printf("Running eval_thermal_kv_1021 retrieval CPU tests...\n");
  test_neutral_options_match_store_retrieval();
  test_repro_options_halo_and_rare_idf_selectivity();
  test_store_v3_matches_repro_retrieval_all_modes();
  test_active_gap_seeding_and_max_rehydrate_cap();
  std::printf("eval_thermal_kv_1021_retrieval_cpu ok (4/4 suites PASSED)\n");
  return 0;
}
