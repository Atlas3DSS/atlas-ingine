// Retrieval used by eval_thermal_kv_1021 for the published 20M-token repro. NOT the serving retrieval: see
// eval_thermal_kv_1021_retrieval.h for what this is a copy of and how it differs.
#include "eval_thermal_kv_1021_retrieval.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <thread>
#include <utility>

namespace ingine::model::thermal1021::repro20m {

void PageStartIndex::sync(const DeepMetalRamStore& store) {
  const std::size_t n = store.page_count();
  if (n < synced_) {  // the store was cleared
    by_start_.clear();
    synced_ = 0;
  }
  for (; synced_ < n; ++synced_) {
    const ParkedPageRecord& rec = store.page(int(synced_));
    by_start_[rec.logical_start] = rec.page_id;
  }
}

int PageStartIndex::find(std::int64_t logical_start) const noexcept {
  const auto it = by_start_.find(logical_start);
  return it == by_start_.end() ? -1 : it->second;
}

std::vector<PageRetrievalHit> retrieve_top_k(
    const DeepMetalRamStore& store, PageStartIndex& start_index,
    const std::array<std::vector<float>, kNumFullVisits>& q_visits, int n_q_tokens, int top_k,
    bool skip_taboo_suppressed, const ReproRetrievalOptions& ropts,
    const std::vector<std::int32_t>* query_token_ids, ReproRetrievalStats* out_stats,
    const std::vector<std::int64_t>* active_gap_next_starts) {
  if (out_stats) *out_stats = ReproRetrievalStats{};
  const std::size_t n_pages = store.page_count();
  if (n_q_tokens <= 0 || top_k <= 0 || n_pages == 0) return {};
  const RetrievalOptions& opts = ropts.base;
  // D3 deduplication fast-path: delegate directly to DeepMetalRamStore::retrieve_top_k_v3 whenever
  // all 5 repro-only options are neutral and two_hop_bridge single-hit divergence is inactive.
  const bool neutral_repro_opts =
      !ropts.inverse_sqrt_df_selectivity && ropts.idf_df_power == 0.0 && ropts.min_idf_ratio == 0.0 &&
      ropts.continuation_halo_pages == 0 && ropts.max_rehydrate_pages == 0;
  if (neutral_repro_opts && !opts.two_hop_bridge && out_stats == nullptr) {
    return store.retrieve_top_k_v3(q_visits, n_q_tokens, top_k, skip_taboo_suppressed, opts, query_token_ids,
                                   /*out_stats=*/nullptr, active_gap_next_starts);
  }
  const bool have_token_df = store.indexed_token_count() > 0;
  const std::uint64_t total_sub_blocks = store.total_sub_blocks();
  const std::vector<double>& bg_k_sum = store.background_k_sum();
  const std::vector<double>& bg_k_sq_sum = store.background_k_sq_sum();
  constexpr int kGqa = kQHeads / kKvHeads;  // 3
  constexpr std::size_t kSubStride = std::size_t(kNumFullVisits) * std::size_t(kKvDim);  // 8192
  const double idf_weight = opts.idf_weight;
  const double df_pow = (ropts.idf_df_power > 0.0) ? ropts.idf_df_power
                                                   : (ropts.inverse_sqrt_df_selectivity ? 0.5 : 0.0);
  auto idf_term_weight = [&](double n_docs, std::uint32_t df) -> double {
    const double base = std::log((1.0 + n_docs) / (1.0 + double(df)));
    if (base <= 0.0) return 0.0;
    if (df_pow <= 0.0) return base;
    if (df_pow == 0.5) return base / std::sqrt(double(df));
    if (df_pow == 1.0) return base / double(df);
    return base / std::pow(double(df), df_pow);
  };

  // Optional CompilerKV-inspired (arXiv:2602.08686) O(1) per-(visit, kv_head) retrieval-head weights.
  std::array<float, kNumFullVisits * kKvHeads> head_w{};
  if (opts.use_head_weights) {
    double wsum = 0.0;
    for (int i = 0; i < kNumFullVisits * kKvHeads; ++i) {
      const double w = std::max(0.0, double(opts.head_weights[std::size_t(i)]));
      head_w[std::size_t(i)] = float(w);
      wsum += w;
    }
    if (wsum > 1e-12) {
      for (auto& w : head_w) w = float(double(w) / wsum);
    } else {
      head_w.fill(1.0f / float(kNumFullVisits * kKvHeads));
    }
  } else {
    head_w.fill(1.0f / float(kNumFullVisits * kKvHeads));
  }

  // 0. Optional strictly causal generic token-IDF query weights (zero keywords/regex/future leakage).
  std::vector<std::pair<std::int32_t, double>> q_idf_terms;
  std::vector<std::int32_t> uniq_q_sorted;
  double q_idf_norm = 0.0;
  if (query_token_ids && !query_token_ids->empty() && have_token_df && idf_weight > 0.0) {
    uniq_q_sorted = *query_token_ids;
    std::sort(uniq_q_sorted.begin(), uniq_q_sorted.end());
    uniq_q_sorted.erase(std::unique(uniq_q_sorted.begin(), uniq_q_sorted.end()), uniq_q_sorted.end());
    const double n_docs = double(n_pages);
    const std::uint32_t max_df = std::max<std::uint32_t>(1u, std::uint32_t(n_pages / 2));
    for (std::int32_t tid : uniq_q_sorted) {
      const std::uint32_t df = store.token_doc_freq(tid);
      if (df == 0 || df > max_df) continue;
      const double w = idf_term_weight(n_docs, df);
      if (w > 0.0) {
        q_idf_terms.emplace_back(tid, w);
        q_idf_norm += w;
      }
    }
  }

  // 1. Pre-normalize per-token, per-(visit, kv_head) GQA-pooled query vectors: [n_q_tokens * 8192] FP32.
  std::vector<float> q_hat(std::size_t(n_q_tokens) * kSubStride, 0.0f);
  for (int fi = 0; fi < kNumFullVisits; ++fi) {
    if (q_visits[std::size_t(fi)].size() < std::size_t(n_q_tokens) * kQHeads * kHeadDim) continue;
    const float* qv = q_visits[std::size_t(fi)].data();
    for (int t = 0; t < n_q_tokens; ++t) {
      float* dst_visit = q_hat.data() + std::size_t(t) * kSubStride + std::size_t(fi) * kKvDim;
      for (int g = 0; g < kKvHeads; ++g) {
        double n2 = 0.0;
        std::array<float, kHeadDim> pooled{};
        for (int d = 0; d < kHeadDim; ++d) {
          double acc = 0.0;
          for (int r = 0; r < kGqa; ++r) {
            const int h = g * kGqa + r;
            acc += double(qv[(std::size_t(t) * kQHeads + std::size_t(h)) * kHeadDim + std::size_t(d)]);
          }
          const float v = float(acc / double(kGqa));
          pooled[std::size_t(d)] = v;
          n2 += double(v) * double(v);
        }
        const float inv = (n2 > 1e-18) ? float(1.0 / std::sqrt(n2)) : 0.0f;
        float* dst_h = dst_visit + std::size_t(g) * kHeadDim;
        for (int d = 0; d < kHeadDim; ++d) dst_h[d] = pooled[std::size_t(d)] * inv;
      }
    }
  }

  // 2. Causal corpus background mean & per-head RMS damping variance across all parked sub-blocks.
  const bool use_bg = (total_sub_blocks >= 16);
  std::array<float, kSubStride> bg_mean{};
  std::array<std::array<float, kKvHeads>, kNumFullVisits> bg_sigma_sq{};
  if (use_bg) {
    const double inv_sb = 1.0 / double(total_sub_blocks);
    for (int fi = 0; fi < kNumFullVisits; ++fi) {
      for (int g = 0; g < kKvHeads; ++g) {
        double var_sum = 0.0;
        for (int d = 0; d < kHeadDim; ++d) {
          const std::size_t idx = std::size_t(fi) * kKvDim + std::size_t(g) * kHeadDim + std::size_t(d);
          const double m = bg_k_sum[idx] * inv_sb;
          const double v = std::max(0.0, bg_k_sq_sum[idx] * inv_sb - m * m);
          bg_mean[idx] = float(m);
          var_sum += v;
        }
        bg_sigma_sq[std::size_t(fi)][std::size_t(g)] = float(var_sum);
      }
    }
  }

  // 2b. Optional Stage-1 candidate shortlist for 100K+ parked pages (B300 15M-28M+ scale).
  //     When n_pages <= coarse_scan_threshold (default 24,000, covering all <=5M runs), scans ALL pages exactly!
  std::vector<std::size_t> cand_indices;
  const bool use_coarse = (opts.coarse_scan_threshold > 0 && n_pages > std::size_t(opts.coarse_scan_threshold));
  if (use_coarse) {
    std::vector<std::uint8_t> in_cand(n_pages, 0);
    // (a) Inverted rare-IDF posting list union (O(posting_list_size)).
    for (const auto& [tid, w] : q_idf_terms) {
      (void)w;
      const std::vector<std::int32_t>* postings = store.posting_list_for(tid);
      if (!postings) continue;
      for (std::int32_t pid : *postings) {
        if (pid >= 0 && std::size_t(pid) < n_pages && !in_cand[std::size_t(pid)]) {
          in_cand[std::size_t(pid)] = 1;
          cand_indices.push_back(std::size_t(pid));
        }
      }
    }
    // (b) Coarse [512] FP16 summary dot-product shortlist (1 KiB/page -> <2ms at 109K pages).
    std::array<float, kCoarsePageDims> q_coarse{};
    std::array<float, kCoarsePageDims> bg_coarse{};
    for (int ci = 0; ci < kCoarsePageDims; ++ci) {
      double bacc = 0.0;
      for (int k = 0; k < 16; ++k) bacc += double(bg_mean[std::size_t(ci * 16 + k)]);
      bg_coarse[std::size_t(ci)] = float(bacc / 16.0);
    }
    for (int t = 0; t < n_q_tokens; ++t) {
      const float* qt = q_hat.data() + std::size_t(t) * kSubStride;
      for (int ci = 0; ci < kCoarsePageDims; ++ci) {
        float acc = 0.0f;
        for (int k = 0; k < 16; ++k) acc += qt[std::size_t(ci * 16 + k)];
        q_coarse[std::size_t(ci)] += acc;
      }
    }
    double qcn2 = 0.0;
    for (float v : q_coarse) qcn2 += double(v) * double(v);
    if (qcn2 > 1e-18) {
      const float qinv = float(1.0 / std::sqrt(qcn2));
      for (float& v : q_coarse) v *= qinv;
    }
    std::vector<std::pair<float, std::size_t>> coarse_scores(n_pages);
    const unsigned hw_c = std::thread::hardware_concurrency();
    const std::size_t nt_c = std::max<std::size_t>(1, std::min<std::size_t>(16, hw_c ? hw_c : 8));
    std::vector<std::thread> cpool;
    cpool.reserve(nt_c);
    const std::size_t cstride = (n_pages + nt_c - 1) / nt_c;
    for (std::size_t ti = 0; ti < nt_c; ++ti) {
      const std::size_t cb = ti * cstride;
      const std::size_t ce = std::min(n_pages, cb + cstride);
      if (cb < ce) {
        cpool.emplace_back([&, cb, ce]() {
          for (std::size_t pi = cb; pi < ce; ++pi) {
            const auto& p = store.page(int(pi));
            if ((skip_taboo_suppressed && p.taboo_suppressed) || p.n_sub_blocks <= 0) {
              coarse_scores[pi] = {-1e9f, pi};
              continue;
            }
            float dot = 0.0f, kn2 = 0.0f;
            for (int ci = 0; ci < kCoarsePageDims; ++ci) {
              const float kc = fp16_bits_to_f32(p.coarse_k_fp16[std::size_t(ci)]) - bg_coarse[std::size_t(ci)];
              dot += q_coarse[std::size_t(ci)] * kc;
              kn2 += kc * kc;
            }
            const float sc = (kn2 > 1e-18f) ? (dot / std::sqrt(kn2)) : -1e9f;
            coarse_scores[pi] = {sc, pi};
          }
        });
      }
    }
    for (auto& th : cpool) th.join();
    const std::size_t take_c = std::min<std::size_t>(n_pages, std::size_t(std::max(top_k, opts.coarse_shortlist_k)));
    std::partial_sort(coarse_scores.begin(), coarse_scores.begin() + take_c, coarse_scores.end(),
                      [](const auto& a, const auto& b) {
                        if (a.first != b.first) return a.first > b.first;
                        return a.second < b.second;
                      });
    for (std::size_t i = 0; i < take_c; ++i) {
      const std::size_t pi = coarse_scores[i].second;
      if (!in_cand[pi]) {
        in_cand[pi] = 1;
        cand_indices.push_back(pi);
      }
    }
    std::sort(cand_indices.begin(), cand_indices.end());
  } else {
    cand_indices.resize(n_pages);
    std::iota(cand_indices.begin(), cand_indices.end(), 0);
  }

  // 3. Deterministic parallel fine page scoring over cand_indices (exact 4x8x1024).
  const std::size_t n_cand = cand_indices.size();
  std::vector<PageRetrievalHit> scored(n_cand);
  std::vector<double> fine_kv_cos(n_cand, 0.0);
  std::vector<double> fine_idf(n_cand, 0.0);
  std::vector<std::uint8_t> valid(n_cand, 0);
  const int k_focus = std::min<int>(8, n_q_tokens);
  const double inv_total_heads = 1.0 / double(kNumFullVisits * kKvHeads);

  auto worker = [&](std::size_t c_begin, std::size_t c_end) {
    std::vector<double> best_t(static_cast<std::size_t>(n_q_tokens), -1e9);
    std::array<float, kSubStride> k_norm{};
    std::array<float, kKvDim> k_cen_fi{};

    for (std::size_t ci = c_begin; ci < c_end; ++ci) {
      const std::size_t pi = cand_indices[ci];
      const auto& p = store.page(int(pi));
      if ((skip_taboo_suppressed && p.taboo_suppressed) || p.n_sub_blocks <= 0) continue;

      std::fill(best_t.begin(), best_t.end(), -1e9);
      const int n_sub = std::max(1, p.n_sub_blocks);

      for (int sb = 0; sb < n_sub; ++sb) {
        const std::uint16_t* sb_src = p.k_centroid_fp16.data() + std::size_t(sb) * kSubStride;

        for (int fi = 0; fi < kNumFullVisits; ++fi) {
          const std::uint16_t* src_fi = sb_src + std::size_t(fi) * kKvDim;
          const float* bg_fi = bg_mean.data() + std::size_t(fi) * kKvDim;
          for (int c = 0; c < kKvDim; ++c) {
            const float raw_v = fp16_bits_to_f32(src_fi[c]);
            k_cen_fi[std::size_t(c)] = raw_v - bg_fi[c];
          }
          float* kn_fi = k_norm.data() + std::size_t(fi) * kKvDim;
          for (int g = 0; g < kKvHeads; ++g) {
            const float* kc_h = k_cen_fi.data() + std::size_t(g) * kHeadDim;
            float n2 = 0.0f;
            for (int d = 0; d < kHeadDim; ++d) n2 += kc_h[d] * kc_h[d];
            const float denom = n2 + bg_sigma_sq[std::size_t(fi)][std::size_t(g)] + 1e-12f;
            const float inv = (n2 > 1e-18f) ? (1.0f / std::sqrt(denom)) : 0.0f;
            float* kn_h = kn_fi + std::size_t(g) * kHeadDim;
            for (int d = 0; d < kHeadDim; ++d) kn_h[d] = kc_h[d] * inv;
          }
        }

        // Exact MaxSim across all content query tokens against this L1-resident normalized sub-block.
        if (!opts.use_head_weights) {
          for (int t = 0; t < n_q_tokens; ++t) {
            const float* qt = q_hat.data() + std::size_t(t) * kSubStride;
            float acc = 0.0f;
            for (std::size_t i = 0; i < kSubStride; ++i) acc += qt[i] * k_norm[i];
            const double sim = double(acc) * inv_total_heads;
            if (sim > best_t[std::size_t(t)]) best_t[std::size_t(t)] = sim;
          }
        } else {
          for (int t = 0; t < n_q_tokens; ++t) {
            const float* qt = q_hat.data() + std::size_t(t) * kSubStride;
            double sim = 0.0;
            for (int hidx = 0; hidx < kNumFullVisits * kKvHeads; ++hidx) {
              const float hw = head_w[std::size_t(hidx)];
              if (hw == 0.0f) continue;
              const std::size_t base = std::size_t(hidx) * kHeadDim;
              float hdot = 0.0f;
              for (int d = 0; d < kHeadDim; ++d) hdot += qt[base + std::size_t(d)] * k_norm[base + std::size_t(d)];
              sim += double(hw) * double(hdot);
            }
            if (sim > best_t[std::size_t(t)]) best_t[std::size_t(t)] = sim;
          }
        }
      }

      std::partial_sort(best_t.begin(), best_t.begin() + k_focus, best_t.end(), std::greater<double>());
      double kv_cos = 0.0;
      for (int i = 0; i < k_focus; ++i) kv_cos += best_t[std::size_t(i)];
      kv_cos /= double(k_focus);

      double idf_score = 0.0;
      if (q_idf_norm > 1e-12 && !p.unique_token_ids.empty()) {
        double matched_w = 0.0;
        for (const auto& [tid, w] : q_idf_terms) {
          if (std::binary_search(p.unique_token_ids.begin(), p.unique_token_ids.end(), tid)) {
            matched_w += w;
          }
        }
        idf_score = matched_w / q_idf_norm;
      }
      const double raw = kv_cos + idf_weight * idf_score;

      PageRetrievalHit h;
      h.page_id = p.page_id;
      h.logical_start = p.logical_start;
      h.logical_end = p.logical_end;
      h.raw_query_score = raw;
      h.final_score = raw;
      h.suppressed = p.taboo_suppressed;
      h.hop_pass = 1;
      scored[ci] = h;
      fine_kv_cos[ci] = kv_cos;
      fine_idf[ci] = idf_score;
      valid[ci] = 1;
    }
  };

  const unsigned hw = std::thread::hardware_concurrency();
  const std::size_t n_threads =
      (n_cand >= 64) ? std::min<std::size_t>(n_cand, std::max<std::size_t>(1, std::min<std::size_t>(16, hw ? hw : 8)))
                     : 1;
  if (n_threads <= 1) {
    worker(0, n_cand);
  } else {
    std::vector<std::thread> pool;
    pool.reserve(n_threads);
    const std::size_t stride = (n_cand + n_threads - 1) / n_threads;
    for (std::size_t ti = 0; ti < n_threads; ++ti) {
      const std::size_t b = ti * stride;
      const std::size_t e = std::min(n_cand, b + stride);
      if (b < e) pool.emplace_back(worker, b, e);
    }
    for (auto& th : pool) th.join();
  }

  std::vector<PageRetrievalHit> hits;
  hits.reserve(n_cand);
  std::unordered_map<int, double> page_idf_by_id;
  if (ropts.min_idf_ratio > 0.0) page_idf_by_id.reserve(n_cand);
  for (std::size_t ci = 0; ci < n_cand; ++ci) {
    if (valid[ci]) {
      hits.push_back(scored[ci]);
      if (ropts.min_idf_ratio > 0.0) page_idf_by_id[scored[ci].page_id] = fine_idf[ci];
    }
  }
  std::stable_sort(hits.begin(), hits.end(), [](const PageRetrievalHit& a, const PageRetrievalHit& b) {
    if (a.final_score != b.final_score) return a.final_score > b.final_score;
    return a.page_id < b.page_id;
  });

  // 3b. Optional score-knee distractor pruning: drops low-IDF padding pages below min_idf_ratio * peak_idf so
  //     sibling distractors cannot flood the context or seed the Pass-2 bridge.
  if (ropts.min_idf_ratio > 0.0 && !hits.empty()) {
    double peak_idf = 0.0;
    const int scan_n = std::min<int>(top_k, int(hits.size()));
    for (int i = 0; i < scan_n; ++i) {
      auto it = page_idf_by_id.find(hits[std::size_t(i)].page_id);
      if (it != page_idf_by_id.end()) peak_idf = std::max(peak_idf, it->second);
    }
    if (peak_idf >= 0.20) {
      const double floor_idf = ropts.min_idf_ratio * peak_idf;
      std::vector<PageRetrievalHit> pruned;
      pruned.reserve(std::size_t(scan_n));
      for (int i = 0; i < int(hits.size()) && int(pruned.size()) < top_k; ++i) {
        const auto& h = hits[std::size_t(i)];
        auto it = page_idf_by_id.find(h.page_id);
        const double hidf = (it != page_idf_by_id.end()) ? it->second : 0.0;
        if (i == 0 || hidf >= floor_idf) pruned.push_back(h);
      }
      hits = std::move(pruned);
    }
  }

  // 4. Optional v3 general 2-hop rare-IDF bridge expansion (strictly causal, zero regex/domain rules).
  if (opts.two_hop_bridge && !hits.empty() && top_k > 1 && have_token_df) {
    const int k1 = (opts.two_hop_pass1_k > 0) ? std::min(top_k, opts.two_hop_pass1_k)
                                              : std::max(2, top_k / 2);
    const int take_p1 = std::min<int>(k1, int(hits.size()));
    const int k2 = top_k - take_p1;
    if (k2 > 0) {
      std::vector<PageRetrievalHit> pass1(hits.begin(), hits.begin() + take_p1);
      std::vector<std::uint8_t> picked(n_pages, 0);
      for (const auto& h : pass1) {
        if (h.page_id >= 0 && std::size_t(h.page_id) < n_pages) picked[std::size_t(h.page_id)] = 1;
      }

      // Extract rarest causal bridge tokens from Pass-1 pages (not already in the query).
      const double n_docs = double(n_pages);
      const std::uint32_t max_bridge_df = std::max<std::uint32_t>(8u, std::uint32_t(n_pages / 1000u));
      std::unordered_map<std::int32_t, double> bridge_w_map;
      for (const auto& h : pass1) {
        const auto& rec = store.page(h.page_id);
        for (std::int32_t tid : rec.unique_token_ids) {
          if (!uniq_q_sorted.empty() && std::binary_search(uniq_q_sorted.begin(), uniq_q_sorted.end(), tid)) continue;
          const std::uint32_t df = store.token_doc_freq(tid);
          if (df < 2u || df > max_bridge_df) continue;
          const double w = idf_term_weight(n_docs, df);
          if (w > 0.0) bridge_w_map[tid] = std::max(bridge_w_map[tid], w);
        }
      }
      std::vector<std::pair<std::int32_t, double>> bridge_terms(bridge_w_map.begin(), bridge_w_map.end());
      std::sort(bridge_terms.begin(), bridge_terms.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
      });
      if (bridge_terms.size() > 32) bridge_terms.resize(32);

      double bridge_norm = 0.0;
      for (const auto& [tid, w] : bridge_terms) {
        (void)tid;
        bridge_norm += w;
      }
      if (bridge_norm > 1e-12) {
        // Lookup fine kv_cos by page_id when already computed in Stage 2.
        std::unordered_map<int, double> page_kv_cos;
        page_kv_cos.reserve(n_cand);
        for (std::size_t ci = 0; ci < n_cand; ++ci) {
          if (valid[ci]) page_kv_cos[scored[ci].page_id] = fine_kv_cos[ci];
        }
        // Gather candidate pages via the inverted posting lists for bridge terms (exact since df <= max_bridge_df <= cap).
        std::vector<std::size_t> b_cands;
        std::vector<std::uint8_t> seen(n_pages, 0);
        for (const auto& [tid, w] : bridge_terms) {
          (void)w;
          const std::vector<std::int32_t>* postings = store.posting_list_for(tid);
          if (postings) {
            for (std::int32_t pid : *postings) {
              if (pid >= 0 && std::size_t(pid) < n_pages && !picked[std::size_t(pid)] && !seen[std::size_t(pid)]) {
                seen[std::size_t(pid)] = 1;
                b_cands.push_back(std::size_t(pid));
              }
            }
          } else {
            for (std::size_t pi = 0; pi < n_pages; ++pi) {
              const auto& utoks = store.page(int(pi)).unique_token_ids;
              if (!picked[pi] && !seen[pi] && std::binary_search(utoks.begin(), utoks.end(), tid)) {
                seen[pi] = 1;
                b_cands.push_back(pi);
              }
            }
          }
        }
        std::vector<PageRetrievalHit> pass2;
        pass2.reserve(b_cands.size());
        for (std::size_t pi : b_cands) {
          const auto& p = store.page(int(pi));
          if ((skip_taboo_suppressed && p.taboo_suppressed) || p.n_sub_blocks <= 0) continue;
          double matched_w = 0.0;
          for (const auto& [tid, w] : bridge_terms) {
            if (std::binary_search(p.unique_token_ids.begin(), p.unique_token_ids.end(), tid)) matched_w += w;
          }
          const double b_idf = matched_w / bridge_norm;
          if (ropts.min_idf_ratio > 0.0 && b_idf < ropts.min_idf_ratio) continue;
          double kv_c = 0.0;
          auto kit = page_kv_cos.find(p.page_id);
          if (kit != page_kv_cos.end()) kv_c = kit->second;
          PageRetrievalHit h;
          h.page_id = p.page_id;
          h.logical_start = p.logical_start;
          h.logical_end = p.logical_end;
          h.raw_query_score = 0.5 * kv_c + std::max(0.6, idf_weight) * b_idf;
          h.final_score = h.raw_query_score;
          h.suppressed = p.taboo_suppressed;
          h.hop_pass = 2;
          pass2.push_back(h);
        }
        std::stable_sort(pass2.begin(), pass2.end(), [](const PageRetrievalHit& a, const PageRetrievalHit& b) {
          if (a.final_score != b.final_score) return a.final_score > b.final_score;
          return a.page_id < b.page_id;
        });
        for (int i = 0; i < std::min<int>(k2, int(pass2.size())); ++i) {
          picked[std::size_t(pass2[std::size_t(i)].page_id)] = 1;
          pass1.push_back(pass2[std::size_t(i)]);
        }
      }
      // Backfill if bridge pass yielded fewer than k2 pages.
      for (const auto& h : hits) {
        if (int(pass1.size()) >= top_k) break;
        if (h.page_id >= 0 && std::size_t(h.page_id) < n_pages && !picked[std::size_t(h.page_id)]) {
          picked[std::size_t(h.page_id)] = 1;
          pass1.push_back(h);
        }
      }
      hits = std::move(pass1);
    }
  }

  if (int(hits.size()) > top_k) hits.resize(std::size_t(top_k));
  const int primary_count = int(hits.size());
  int cont_count = 0;

  // 5. Optional contiguous P -> P+1 continuation halo: follows logical_end to the next parked page, deduplicated
  //    and capped at max_rehydrate_pages. Also continues from a page still held in VRAM whose immediate
  //    successor was parked (active_gap_next_starts).
  if (ropts.continuation_halo_pages > 0 &&
      (!hits.empty() || (active_gap_next_starts && !active_gap_next_starts->empty()))) {
    start_index.sync(store);
    const int cap = (ropts.max_rehydrate_pages > 0) ? ropts.max_rehydrate_pages
                                                    : (top_k * (1 + ropts.continuation_halo_pages));
    std::vector<std::uint8_t> in_out(n_pages, 0);
    for (const auto& h : hits) {
      if (h.page_id >= 0 && std::size_t(h.page_id) < n_pages) in_out[std::size_t(h.page_id)] = 1;
    }
    auto append_cont_from = [&](std::int64_t next_ls, double parent_score) {
      for (int step = 0; step < ropts.continuation_halo_pages && int(hits.size()) < cap; ++step) {
        const int next_pid = start_index.find(next_ls);
        if (next_pid < 0 || std::size_t(next_pid) >= n_pages) break;
        const auto& np = store.page(next_pid);
        next_ls = np.logical_end;
        if (in_out[std::size_t(next_pid)]) continue;
        if ((skip_taboo_suppressed && np.taboo_suppressed) || np.n_sub_blocks <= 0) continue;
        PageRetrievalHit ch;
        ch.page_id = np.page_id;
        ch.logical_start = np.logical_start;
        ch.logical_end = np.logical_end;
        ch.raw_query_score = parent_score;
        ch.final_score = parent_score;
        ch.suppressed = np.taboo_suppressed;
        ch.hop_pass = 3;
        in_out[std::size_t(next_pid)] = 1;
        hits.push_back(ch);
        ++cont_count;
      }
    };
    const std::size_t n_prim = hits.size();
    for (std::size_t i = 0; i < n_prim && int(hits.size()) < cap; ++i) {
      if (hits[i].hop_pass == 3) continue;
      append_cont_from(hits[i].logical_end, hits[i].final_score);
    }
    const double base_gap_score = hits.empty() ? 1.0 : hits.front().final_score;
    if (active_gap_next_starts) {
      for (std::int64_t next_ls : *active_gap_next_starts) {
        if (int(hits.size()) >= cap) break;
        append_cont_from(next_ls, base_gap_score);
      }
    }
  }

  if (out_stats) {
    out_stats->used_coarse_shortlist = use_coarse;
    out_stats->pages_total = n_pages;
    out_stats->candidates_scored = n_cand;
    out_stats->primary_hits = primary_count;
    out_stats->continuation_hits = cont_count;
  }
  return hits;
}

}  // namespace ingine::model::thermal1021::repro20m
