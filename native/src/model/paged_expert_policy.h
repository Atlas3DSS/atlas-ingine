// CUDA-free policy, Paper 2 domain-warm residency loader, and bit-exact CPU reference model for
// GPU-side Paged Experts + Next-Layer Predicted Pre-Copy (#815).
//
// Attribution:
//   GPU-side residency decision, direct-read gather, and next-layer predicted pre-copy design
//   inspired by and attributed to SGLang Paged Experts (Jan Schalkamp, Xiaoyu Zhang & SGLang Team,
//   Dec 2, 2026; https://www.lmsys.org/blog/2026-12-02-paged-experts/ and sgl-project/sglang#51279,
//   Apache License 2.0). Implemented natively for Atlas3DSS/atlas-ingine with Inkling sigmoid+bias
//   routing, looped visit wrap-around look-ahead, and Paper 2 domain-warm atlas residency seeding.
#pragma once

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ingine::model {

enum class PagedRoutingMode : std::uint8_t {
  SigmoidBias = 0,  // Inkling-2-Mini native: sigmoid(logit) + router_bias top-k
  Softmax = 1,      // Plain softmax top-k (SGLang PR #51279 style)
};

enum class WarmAtlasDomain : std::uint8_t {
  CodeMath = 0,      // "cm": E_cm / cm_e_tot (coding + math domain energy)
  Prose = 1,         // "prose": E_prose / prose_e_tot
  All = 2,           // "all": E_total_all
  OrthCodeMath = 3,  // "orth_cm": E_orth_cm / cm_e_orth
  OrthProse = 4,     // "orth_prose": E_orth_prose / prose_e_orth
};

inline const char* to_string(WarmAtlasDomain d) noexcept {
  switch (d) {
    case WarmAtlasDomain::Prose: return "prose";
    case WarmAtlasDomain::All: return "all";
    case WarmAtlasDomain::OrthCodeMath: return "orth_cm";
    case WarmAtlasDomain::OrthProse: return "orth_prose";
    default: return "cm";
  }
}

inline WarmAtlasDomain parse_warm_atlas_domain(std::string_view s) {
  if (s == "cm" || s == "code_math" || s == "code" || s == "auto") return WarmAtlasDomain::CodeMath;
  if (s == "prose") return WarmAtlasDomain::Prose;
  if (s == "all") return WarmAtlasDomain::All;
  if (s == "orth_cm") return WarmAtlasDomain::OrthCodeMath;
  if (s == "orth_prose") return WarmAtlasDomain::OrthProse;
  throw std::invalid_argument("invalid --expert-warm-domain '" + std::string(s) +
                              "' (expected cm, prose, all, orth_cm, or orth_prose)");
}

struct PagedExpertsConfig {
  bool enabled = false;           // --enable-paged-experts (default OFF = 0.0 overhead)
  int slots_per_layer = 0;        // --paged-experts-slots (0 = auto from VRAM budget or 64)
  bool precopy = true;            // next-layer predicted pre-copy (disabled via --no-paged-experts-precopy)
  int precopy_max_copies = 1;     // --paged-experts-max-precopy (default 1: fits ~130us 1-visit compute window)
  float precopy_margin = 0.05f;   // --paged-experts-precopy-margin (default 0.05 sigmoid score margin: ~77% acc)
  int precopy_blocks = 0;         // 0 = auto narrow grid min(16, max(4, sm_count / 2))
  std::filesystem::path warm_atlas;         // --expert-warm-atlas <expert_cleave_atlas.json>
  std::string warm_domain = "cm";           // --expert-warm-domain
  int vram_mb = 0;                          // optional VRAM cap in MiB when auto-sizing K
  int max_ctx = 32768;
  int prefill_chunk = 1024;
  int loop_passes = 3;
  bool kv_fp8 = true;
  bool kv_q4 = false;
  bool kv_last_full = false;
  bool spec = false;
};

struct PagedExpertStats {
  int num_layers = 0;
  int num_experts = 0;
  int slots_per_layer = 0;
  bool precopy_enabled = false;
  bool warm_atlas_loaded = false;
  std::string warm_domain;
  std::size_t gpu_slot_vram_bytes = 0;
  std::size_t host_store_ram_bytes = 0;
  std::uint64_t routed_hits = 0;
  std::uint64_t routed_misses = 0;
  std::uint64_t demand_copies = 0;
  std::uint64_t precopy_planned = 0;
  std::uint64_t precopy_used = 0;
  std::uint64_t precopy_wasted = 0;
  std::uint64_t precopy_skipped = 0;
  std::uint64_t prefill_copies = 0;
  std::uint64_t pcie_h2d_bytes = 0;
};

// Parse per-layer [num_layers][num_experts] warm-residency scores from Paper 2 `expert_cleave_atlas.json`
// (supporting both `layers["L0"]` and `layers["0"]`, and census/Kimi field sets: E_cm/E_orth_cm/E_prose/
// E_orth_prose/E_total_all/freq_cm/freq_prose/cm_e_tot/cm_e_orth/prose_e_tot/prose_e_orth) OR legacy
// `[L][E]` ranking JSON (`scores` / `router_hits`). Falls back to router-bias prior when `atlas_path` is empty.
inline std::vector<std::vector<float>> load_warm_atlas_scores(
    const std::filesystem::path& atlas_path,
    WarmAtlasDomain domain,
    int num_layers,
    int num_experts,
    const std::vector<std::vector<float>>& router_biases,
    bool* loaded_from_file = nullptr) {
  if (num_layers <= 0 || num_experts <= 0) {
    throw std::invalid_argument("load_warm_atlas_scores: num_layers and num_experts must be > 0");
  }
  std::vector<std::vector<float>> scores(std::size_t(num_layers), std::vector<float>(std::size_t(num_experts), 0.0f));
  if (loaded_from_file) *loaded_from_file = false;

  if (!atlas_path.empty()) {
    std::ifstream in(atlas_path);
    if (!in) {
      throw std::runtime_error("paged_experts: cannot open warm atlas file " + atlas_path.string());
    }
    const nlohmann::json j = nlohmann::json::parse(in);

    auto read_vec = [&](const nlohmann::json& arr, const char* ctx) -> std::vector<float> {
      if (!arr.is_array() || int(arr.size()) != num_experts) {
        throw std::runtime_error(std::string("paged_experts: ") + ctx + " must have length " +
                                 std::to_string(num_experts) + " (got " +
                                 std::to_string(arr.is_array() ? int(arr.size()) : -1) + ")");
      }
      std::vector<float> out(std::size_t(num_experts), 0.0f);
      for (int e = 0; e < num_experts; ++e) {
        const double v = arr[std::size_t(e)].get<double>();
        if (!std::isfinite(v)) {
          throw std::runtime_error(std::string("paged_experts: non-finite score in ") + ctx);
        }
        out[std::size_t(e)] = static_cast<float>(v);
      }
      return out;
    };

    auto pick_domain_keys = [&](WarmAtlasDomain d) -> std::vector<const char*> {
      switch (d) {
        case WarmAtlasDomain::CodeMath:
          return {"E_cm", "cm_e_tot", "freq_cm", "E_orth_cm", "cm_e_orth", "E_total_all"};
        case WarmAtlasDomain::Prose:
          return {"E_prose", "prose_e_tot", "freq_prose", "E_orth_prose", "prose_e_orth", "E_total_all"};
        case WarmAtlasDomain::All:
          return {"E_total_all", "E_cm", "cm_e_tot", "E_prose", "prose_e_tot"};
        case WarmAtlasDomain::OrthCodeMath:
          return {"E_orth_cm", "cm_e_orth", "E_cm", "cm_e_tot", "E_total_all"};
        case WarmAtlasDomain::OrthProse:
          return {"E_orth_prose", "prose_e_orth", "E_prose", "prose_e_tot", "E_total_all"};
      }
      return {"E_cm", "E_total_all"};
    };

    if (j.contains("layers") && j["layers"].is_object()) {
      const auto& layers_obj = j["layers"];
      const auto keys = pick_domain_keys(domain);
      for (int l = 0; l < num_layers; ++l) {
        const std::string k_l = "L" + std::to_string(l);
        const std::string k_num = std::to_string(l);
        const nlohmann::json* lnode = nullptr;
        if (layers_obj.contains(k_l)) lnode = &layers_obj[k_l];
        else if (layers_obj.contains(k_num)) lnode = &layers_obj[k_num];
        else {
          throw std::runtime_error("paged_experts: warm atlas layers missing layer " + std::to_string(l) +
                                   " (expected key '" + k_l + "' or '" + k_num + "')");
        }
        if (lnode->is_array()) {
          scores[std::size_t(l)] = read_vec(*lnode, k_num.c_str());
        } else if (lnode->is_object()) {
          const char* matched = nullptr;
          for (const char* field : keys) {
            if (lnode->contains(field) && (*lnode)[field].is_array()) {
              matched = field;
              break;
            }
          }
          if (!matched) {
            throw std::runtime_error("paged_experts: warm atlas layer " + std::to_string(l) +
                                     " has no recognized domain energy array");
          }
          scores[std::size_t(l)] = read_vec((*lnode)[matched], matched);
        } else {
          throw std::runtime_error("paged_experts: warm atlas layer " + std::to_string(l) +
                                   " must be an object or array");
        }
      }
      if (loaded_from_file) *loaded_from_file = true;
      return scores;
    }

    const nlohmann::json* arr = nullptr;
    if (j.contains("scores") && j["scores"].is_array()) arr = &j["scores"];
    else if (j.contains("router_hits") && j["router_hits"].is_array()) arr = &j["router_hits"];
    if (arr) {
      if (int(arr->size()) != num_layers) {
        throw std::runtime_error("paged_experts: ranking array must have " + std::to_string(num_layers) + " layers");
      }
      for (int l = 0; l < num_layers; ++l) {
        scores[std::size_t(l)] = read_vec((*arr)[std::size_t(l)], "ranking row");
      }
      if (loaded_from_file) *loaded_from_file = true;
      return scores;
    }

    throw std::runtime_error(
        "paged_experts: warm atlas JSON must contain 'layers' (Paper 2 expert_cleave_atlas.json), 'scores', or 'router_hits'");
  }

  // Fallback when no warm atlas file is provided: deterministic router-bias prior (higher bias => hotter slot).
  for (int l = 0; l < num_layers; ++l) {
    for (int e = 0; e < num_experts; ++e) {
      const float b = (l < int(router_biases.size()) && e < int(router_biases[std::size_t(l)].size()))
                          ? router_biases[std::size_t(l)][std::size_t(e)]
                          : 0.0f;
      scores[std::size_t(l)][std::size_t(e)] = 1.0f / (1.0f + std::exp(-b));
    }
  }
  return scores;
}

// Plan initial K resident experts for one layer from per-expert scores.
// Slot 0 receives the highest-scored expert and gets the HIGHEST initial last-use timestamp (K),
// while slot K-1 receives the K-th ranked expert with initial last-use timestamp 1 — so LRU naturally
// keeps core domain experts longest while allowing cold/out-of-domain experts to fault in cleanly at 0.0 KLD.
struct InitialLayerResidency {
  std::vector<std::int32_t> slot_expert;    // [K]
  std::vector<std::int32_t> expert_slot;    // [E]
  std::vector<std::int64_t> slot_lastuse;   // [K]
  std::int64_t initial_step = 0;
};

inline InitialLayerResidency plan_initial_residency(const std::vector<float>& layer_scores, int num_experts,
                                                    int num_slots, bool use_score_order) {
  if (num_experts <= 0 || num_slots <= 0 || num_slots > num_experts) {
    throw std::invalid_argument("plan_initial_residency: invalid E=" + std::to_string(num_experts) +
                                " K=" + std::to_string(num_slots));
  }
  std::vector<int> order(static_cast<std::size_t>(num_experts), 0);
  std::iota(order.begin(), order.end(), 0);
  if (use_score_order && int(layer_scores.size()) == num_experts) {
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
      const float sa = layer_scores[std::size_t(a)];
      const float sb = layer_scores[std::size_t(b)];
      if (sa != sb) return sa > sb;
      return a < b;
    });
  }
  InitialLayerResidency r;
  r.slot_expert.assign(std::size_t(num_slots), -1);
  r.expert_slot.assign(std::size_t(num_experts), -1);
  r.slot_lastuse.assign(std::size_t(num_slots), 0);
  for (int s = 0; s < num_slots; ++s) {
    const int e = order[std::size_t(s)];
    r.slot_expert[std::size_t(s)] = e;
    r.expert_slot[std::size_t(e)] = s;
    // Highest-ranked expert gets highest lastuse (num_slots), lowest-ranked gets 1 -> evicted first on miss.
    r.slot_lastuse[std::size_t(s)] = static_cast<std::int64_t>(num_slots - s);
  }
  r.initial_step = static_cast<std::int64_t>(num_slots);
  return r;
}

// Compute recommended narrow-grid block count for overlapped pre-copy gather (capped at 16 blocks / 4096 threads
// to saturate PCIe 4.0/5.0 x16 UVA reads while leaving >= 80% of consumer-GPU SMs free for MoE/attention overlap).
inline constexpr int default_precopy_gather_blocks(int sm_count) noexcept {
  const int half = sm_count / 2;
  const int capped = half > 16 ? 16 : half;
  return capped < 4 ? 4 : capped;
}

// Exact bit-for-bit C++ reference model of the GPU `paged_experts_decide` and `paged_experts_precopy_plan`
// kernels. Used by CPU CTest + ASan/UBSan fuzzers and GPU parity verification tests.
class PagedResidencyModel {
 public:
  PagedResidencyModel(int E, int K)
      : E_(E),
        K_(K),
        step_(0),
        slot_expert_(std::size_t(K), -1),
        expert_slot_(std::size_t(E), -1),
        slot_lastuse_(std::size_t(K), 0),
        last_precopied_(std::size_t(K), -1),
        last_stamp_(0) {
    if (E <= 0 || K <= 0 || K > E) {
      throw std::invalid_argument("PagedResidencyModel: require 1 <= K <= E");
    }
  }

  void seed(const InitialLayerResidency& init) {
    if (int(init.slot_expert.size()) != K_ || int(init.expert_slot.size()) != E_ ||
        int(init.slot_lastuse.size()) != K_) {
      throw std::invalid_argument("PagedResidencyModel::seed: dimension mismatch");
    }
    slot_expert_ = init.slot_expert;
    expert_slot_ = init.expert_slot;
    slot_lastuse_ = init.slot_lastuse;
    step_ = init.initial_step;
    std::fill(last_precopied_.begin(), last_precopied_.end(), -1);
    last_stamp_ = step_;
    hits_ = misses_ = demand_copies_ = 0;
    precopy_counts_ = {0, 0, 0, 0};
    check_invariants();
  }

  struct DecidePlan {
    std::vector<std::int32_t> src;
    std::vector<std::int32_t> dst;
    std::vector<std::int32_t> run_ids;
    int count = 0;
  };

  struct PrecopyPlan {
    std::vector<std::int32_t> src;
    std::vector<std::int32_t> dst;
    int count = 0;
  };

  // Mirrors `paged_experts_decide_kernel` exactly.
  DecidePlan decide(const std::vector<std::int32_t>& topk) {
    const int T = int(topk.size());
    DecidePlan out;
    out.run_ids.assign(std::size_t(T), 0);

    const std::int64_t now = ++step_;

    // Pass 1: touch all already-resident experts needed by this step so they cannot be evicted.
    for (int i = 0; i < T; ++i) {
      const int e = topk[std::size_t(i)];
      if (e < 0 || e >= E_) continue;
      const int s = expert_slot_[std::size_t(e)];
      if (s >= 0) {
        slot_lastuse_[std::size_t(s)] = now;
        ++hits_;
      } else {
        ++misses_;
      }
    }

    // Pass 2: assign LRU victim slots to missing experts in entry order (deduplicating repeated misses).
    int n_copy = 0;
    for (int i = 0; i < T; ++i) {
      const int e = topk[std::size_t(i)];
      if (e < 0 || e >= E_) continue;
      if (expert_slot_[std::size_t(e)] >= 0) continue;  // resident or already paged in by earlier entry
      std::int64_t oldest = std::numeric_limits<std::int64_t>::max();
      int victim = K_;
      for (int sl = 0; sl < K_; ++sl) {
        const std::int64_t lu = slot_lastuse_[std::size_t(sl)];
        if (lu < now && (lu < oldest || (lu == oldest && sl < victim))) {
          oldest = lu;
          victim = sl;
        }
      }
      if (victim == K_) {
        throw std::runtime_error("PagedResidencyModel::decide: unique step experts exceed K=" + std::to_string(K_));
      }
      const int old = slot_expert_[std::size_t(victim)];
      if (old >= 0) expert_slot_[std::size_t(old)] = -1;
      slot_expert_[std::size_t(victim)] = e;
      expert_slot_[std::size_t(e)] = victim;
      slot_lastuse_[std::size_t(victim)] = now;
      out.src.push_back(e);
      out.dst.push_back(victim);
      ++n_copy;
    }
    out.count = n_copy;
    demand_copies_ += static_cast<std::uint64_t>(n_copy);

    // Pass 3: write remapped slot indices for every routed entry (0 for negative padding).
    for (int i = 0; i < T; ++i) {
      const int e = topk[std::size_t(i)];
      out.run_ids[std::size_t(i)] = (e >= 0 && e < E_) ? expert_slot_[std::size_t(e)] : 0;
    }
    return out;
  }

  // Mirrors `paged_experts_precopy_plan_kernel` exactly.
  PrecopyPlan precopy_plan(const std::vector<float>& logits, const std::vector<float>* bias,
                           PagedRoutingMode routing_mode, int top_k, float margin, int max_copies) {
    if (int(logits.size()) != E_ || top_k < 1 || top_k >= E_ || max_copies < 0 || max_copies > K_) {
      throw std::invalid_argument("PagedResidencyModel::precopy_plan: invalid arguments");
    }
    const std::int64_t now = step_;
    const std::int64_t then = last_stamp_;

    // Tally previous pre-copy outcomes before overwriting `last_precopied_`.
    std::uint64_t tally_used = 0, tally_wasted = 0;
    for (int t = 0; t < K_; ++t) {
      const int e = last_precopied_[std::size_t(t)];
      if (e < 0) continue;
      const int sl = (e < E_) ? expert_slot_[std::size_t(e)] : -1;
      if (sl >= 0 && slot_lastuse_[std::size_t(sl)] > then) ++tally_used;
      else ++tally_wasted;
      last_precopied_[std::size_t(t)] = -1;
    }

    // Score experts identically to router / SGLang precopy_plan.
    std::vector<float> scores(std::size_t(E_), 0.0f);
    for (int e = 0; e < E_; ++e) {
      if (routing_mode == PagedRoutingMode::SigmoidBias) {
        const float s = 1.0f / (1.0f + std::exp(-logits[std::size_t(e)]));
        const float b = (bias && e < int(bias->size())) ? (*bias)[std::size_t(e)] : 0.0f;
        scores[std::size_t(e)] = s + b;
      } else {
        scores[std::size_t(e)] = logits[std::size_t(e)];
      }
    }

    // Select top (top_k + 1) by (score desc, expert asc).
    std::vector<int> best_idx(std::size_t(top_k + 1), E_);
    std::vector<float> best_val(std::size_t(top_k + 1), -std::numeric_limits<float>::infinity());
    std::vector<bool> taken(std::size_t(E_), false);
    for (int r = 0; r <= top_k; ++r) {
      float bv = -std::numeric_limits<float>::infinity();
      int bi = E_;
      for (int e = 0; e < E_; ++e) {
        if (taken[std::size_t(e)]) continue;
        const float v = scores[std::size_t(e)];
        if (v > bv || (v == bv && e < bi)) {
          bv = v;
          bi = e;
        }
      }
      best_val[std::size_t(r)] = bv;
      best_idx[std::size_t(r)] = bi;
      if (bi < E_) taken[std::size_t(bi)] = true;
    }

    std::vector<float> pred_margin(std::size_t(top_k), 0.0f);
    if (routing_mode == PagedRoutingMode::Softmax) {
      float denom = 0.0f;
      for (int e = 0; e < E_; ++e) denom += std::exp(scores[std::size_t(e)] - best_val[0]);
      for (int j = 0; j < top_k; ++j) {
        pred_margin[std::size_t(j)] =
            (std::exp(best_val[std::size_t(j)] - best_val[0]) - std::exp(best_val[std::size_t(top_k)] - best_val[0])) /
            denom;
      }
    } else {
      for (int j = 0; j < top_k; ++j) {
        pred_margin[std::size_t(j)] = best_val[std::size_t(j)] - best_val[std::size_t(top_k)];
      }
    }

    std::vector<std::uint8_t> keep(std::size_t(K_), 0);
    std::vector<int> pred_slot(std::size_t(top_k), -1);
    for (int j = 0; j < top_k; ++j) {
      const int e = best_idx[std::size_t(j)];
      const int sl = (e >= 0 && e < E_) ? expert_slot_[std::size_t(e)] : -1;
      pred_slot[std::size_t(j)] = sl;
      if (sl >= 0) keep[std::size_t(sl)] = 1;  // never evict a predicted expert
    }

    PrecopyPlan out;
    int n = 0;
    std::uint64_t skipped = 0;
    for (int j = 0; j < top_k && n < max_copies; ++j) {
      const int e = best_idx[std::size_t(j)];
      if (e < 0 || e >= E_) continue;
      const bool margin_ok = (margin <= 0.0f) ? (pred_margin[std::size_t(j)] >= 0.0f)
                                              : (pred_margin[std::size_t(j)] > margin);
      if (!margin_ok || pred_slot[std::size_t(j)] >= 0) {
        ++skipped;
        continue;
      }
      std::int64_t oldest = std::numeric_limits<std::int64_t>::max();
      int victim = K_;
      for (int sl = 0; sl < K_; ++sl) {
        if (keep[std::size_t(sl)]) continue;
        const std::int64_t lu = slot_lastuse_[std::size_t(sl)];
        if (lu < oldest || (lu == oldest && sl < victim)) {
          oldest = lu;
          victim = sl;
        }
      }
      if (victim == K_) break;  // all slots hold predicted experts
      const int old = slot_expert_[std::size_t(victim)];
      if (old >= 0) expert_slot_[std::size_t(old)] = -1;
      slot_expert_[std::size_t(victim)] = e;
      expert_slot_[std::size_t(e)] = victim;
      slot_lastuse_[std::size_t(victim)] = now;
      keep[std::size_t(victim)] = 1;
      last_precopied_[std::size_t(n)] = e;
      out.src.push_back(e);
      out.dst.push_back(victim);
      ++n;
    }
    out.count = n;
    last_stamp_ = now;
    precopy_counts_[0] += static_cast<std::uint64_t>(n);
    precopy_counts_[1] += tally_used;
    precopy_counts_[2] += tally_wasted;
    precopy_counts_[3] += skipped;
    return out;
  }

  // Verify strict slot <-> expert bijection invariants. Throws std::logic_error on any violation.
  void check_invariants() const {
    std::vector<int> seen_e(std::size_t(E_), 0);
    for (int s = 0; s < K_; ++s) {
      const int e = slot_expert_[std::size_t(s)];
      if (e == -1) continue;
      if (e < 0 || e >= E_) {
        throw std::logic_error("PagedResidencyModel: slot_expert out of range");
      }
      if (seen_e[std::size_t(e)]++) {
        throw std::logic_error("PagedResidencyModel: duplicate resident expert across slots");
      }
      if (expert_slot_[std::size_t(e)] != s) {
        throw std::logic_error("PagedResidencyModel: slot_expert / expert_slot bijection mismatch");
      }
    }
    for (int e = 0; e < E_; ++e) {
      const int s = expert_slot_[std::size_t(e)];
      if (s == -1) continue;
      if (s < 0 || s >= K_) {
        throw std::logic_error("PagedResidencyModel: expert_slot out of range");
      }
      if (slot_expert_[std::size_t(s)] != e) {
        throw std::logic_error("PagedResidencyModel: expert_slot / slot_expert bijection mismatch");
      }
    }
  }

  int num_experts() const noexcept { return E_; }
  int num_slots() const noexcept { return K_; }
  std::int64_t step() const noexcept { return step_; }
  const std::vector<std::int32_t>& slot_expert() const noexcept { return slot_expert_; }
  const std::vector<std::int32_t>& expert_slot() const noexcept { return expert_slot_; }
  const std::vector<std::int64_t>& slot_lastuse() const noexcept { return slot_lastuse_; }
  std::uint64_t hits() const noexcept { return hits_; }
  std::uint64_t misses() const noexcept { return misses_; }
  std::uint64_t demand_copies() const noexcept { return demand_copies_; }
  const std::array<std::uint64_t, 4>& precopy_counts() const noexcept { return precopy_counts_; }

 private:
  int E_ = 0;
  int K_ = 0;
  std::int64_t step_ = 0;
  std::vector<std::int32_t> slot_expert_;
  std::vector<std::int32_t> expert_slot_;
  std::vector<std::int64_t> slot_lastuse_;
  std::vector<std::int32_t> last_precopied_;
  std::int64_t last_stamp_ = 0;
  std::uint64_t hits_ = 0;
  std::uint64_t misses_ = 0;
  std::uint64_t demand_copies_ = 0;
  std::array<std::uint64_t, 4> precopy_counts_{0, 0, 0, 0};  // planned, used, wasted, skipped
};

}  // namespace ingine::model
