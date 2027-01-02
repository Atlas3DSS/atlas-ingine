// G3 Bolt-On Expert & RLM Microkernel Runtime Primitives (I4-A02, I4-A03, I4-A04, I4-A05, I4-A07).
// Strictly CUDA-free C++20 header (HIP/CPU/CUDA portable; lives in ingine_core).
//
// Components:
//   1. I4-A02 Two-Tool RLM Microkernel (strict {ipython, wait} surface, PromptVariableStore w/ SHA-256
//      & deterministic TF-IDF search, 4-slot depth-FIFO SessionTreeSupervisor w/ credential isolation).
//   2. I4-A03 Exact Score Centering + Truncated Support Replay (IcePop on S_t: top_p=0.99, cap=512,
//      64-bit packed (token_id:u32, q_prob_bits:u32) words, zero-mean score baseline, exact forward KL).
//   3. I4-A04 Zero-Overhead Rollout Routing Replay (R3) indexed by (layer, kv_slot): active on
//      moe_cleaved trunks with SHA-256 trajectory lock, strict zero-allocation no-op on dense trunks.
//   4. I4-A05 Single-Run Multi-Effort Slope-Matched Cost Penalty (mixed-outcome groups ONLY; zero
//      length penalty on solved-all/solved-none groups; fixed -1.0 format/budget floor strictly < 0.0).
//   5. I4-A07 Blind-Build Verifier Exploit Gate (ref=1, alt_ref=1, empty=0, 0/N exploits pass).
#pragma once

#include "core/sha256.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ingine::trunk_gate::g3 {

// ============================================================================
// 1. I4-A02: Two-Tool RLM Microkernel + Prompt-as-Variable + Process Supervisor
// ============================================================================

inline constexpr std::array<std::string_view, 2> kAllowedTwoToolSurface = {"ipython", "wait"};
inline constexpr std::size_t kSupervisorMaxActiveSlots = 4;

inline bool is_allowed_rlm_tool(std::string_view name) noexcept {
  return name == kAllowedTwoToolSurface[0] || name == kAllowedTwoToolSurface[1];
}

inline void validate_two_tool_surface(std::span<const std::string> declared_tools) {
  if (declared_tools.size() != 2u) {
    throw std::invalid_argument("I4-A02 two-tool surface requires exactly 2 tools (ipython, wait), got " +
                                std::to_string(declared_tools.size()));
  }
  bool has_ipython = false, has_wait = false;
  for (const auto& t : declared_tools) {
    if (t == "ipython") has_ipython = true;
    else if (t == "wait") has_wait = true;
    else throw std::invalid_argument("I4-A02 fail-closed: forbidden tool outside 2-tool surface: '" + t + "'");
  }
  if (!has_ipython || !has_wait) {
    throw std::invalid_argument("I4-A02 two-tool surface missing required ipython or wait tool");
  }
}

struct PromptVariable {
  std::string name;
  std::string content;
  std::array<std::uint8_t, 32> sha256{};
  std::size_t byte_len = 0;
};

struct SearchHit {
  std::string var_name;
  double tfidf_score = 0.0;
};

// External prompt-as-a-variable store with SHA-256 pinning and deterministic TF-IDF retrieval.
class PromptVariableStore {
 public:
  const PromptVariable& bind(std::string name, std::string content) {
    if (name.empty()) throw std::invalid_argument("PromptVariableStore::bind: empty variable name");
    ingine::Sha256 h;
    if (!content.empty()) h.update(content.data(), content.size());
    PromptVariable pv;
    pv.name = name;
    pv.byte_len = content.size();
    pv.sha256 = h.finish();
    pv.content = std::move(content);
    auto [it, _] = vars_.insert_or_assign(std::move(name), std::move(pv));
    return it->second;
  }

  const PromptVariable& get(const std::string& name) const {
    const auto it = vars_.find(name);
    if (it == vars_.end()) throw std::out_of_range("PromptVariableStore::get: unknown var '" + name + "'");
    return it->second;
  }

  bool verify_integrity(const std::string& name) const {
    const auto& pv = get(name);
    ingine::Sha256 h;
    if (!pv.content.empty()) h.update(pv.content.data(), pv.content.size());
    return h.finish() == pv.sha256 && pv.content.size() == pv.byte_len;
  }

  // Compact handle descriptor emitted to the model instead of dumping full variable payload into context.
  std::string compact_manifest() const {
    std::string out = "RLM_VARS{";
    bool first = true;
    for (const auto& [k, v] : vars_) {
      if (!first) out += ",";
      first = false;
      out += k + ":" + std::to_string(v.byte_len) + "B";
    }
    out += "}";
    return out;
  }

  // Deterministic on-demand TF-IDF search over bound variables (replaces schema/prompt bloat).
  std::vector<SearchHit> search_tfidf(std::string_view query, std::size_t top_k = 4) const {
    const auto q_terms = tokenize_ascii_lower(query);
    if (q_terms.empty() || vars_.empty()) return {};

    const double n_docs = static_cast<double>(vars_.size());
    std::map<std::string, std::unordered_map<std::string, int>> doc_tf;
    std::unordered_map<std::string, int> df;
    for (const auto& [name, pv] : vars_) {
      auto& tf = doc_tf[name];
      const auto terms = tokenize_ascii_lower(pv.content);
      std::unordered_set<std::string> seen;
      for (const auto& t : terms) {
        ++tf[t];
        if (seen.insert(t).second) ++df[t];
      }
    }

    std::vector<SearchHit> hits;
    for (const auto& [name, tf] : doc_tf) {
      double score = 0.0;
      for (const auto& qt : q_terms) {
        const auto it = tf.find(qt);
        if (it == tf.end()) continue;
        const double idf = std::log((n_docs + 1.0) / (static_cast<double>(df[qt]) + 1.0)) + 1.0;
        score += (1.0 + std::log(static_cast<double>(it->second))) * idf;
      }
      if (score > 0.0) hits.push_back(SearchHit{name, score});
    }
    std::sort(hits.begin(), hits.end(), [](const SearchHit& a, const SearchHit& b) {
      if (a.tfidf_score != b.tfidf_score) return a.tfidf_score > b.tfidf_score;
      return a.var_name < b.var_name;
    });
    if (hits.size() > top_k) hits.resize(top_k);
    return hits;
  }

  std::size_t size() const noexcept { return vars_.size(); }

 private:
  static std::vector<std::string> tokenize_ascii_lower(std::string_view s) {
    std::vector<std::string> out;
    std::string cur;
    for (unsigned char ch : s) {
      if (std::isalnum(ch) || ch == '_') {
        cur.push_back(static_cast<char>(std::tolower(ch)));
      } else if (!cur.empty()) {
        out.push_back(std::move(cur));
        cur.clear();
      }
    }
    if (!cur.empty()) out.push_back(std::move(cur));
    return out;
  }

  std::map<std::string, PromptVariable> vars_;  // ordered for deterministic manifest & iteration
};

enum class ChildSessionState : std::uint8_t {
  Sleeping = 0,
  Active = 1,
  Crashed = 2,
  Completed = 3,
};

struct ChildSession {
  std::uint32_t session_id = 0;
  std::uint32_t parent_id = 0;
  int depth = 0;
  ChildSessionState state = ChildSessionState::Sleeping;
  std::deque<std::string> inbox;
  std::uint32_t crash_count = 0;
};

// External SessionTreeSupervisor: 4-slot depth-FIFO sleep/wake scheduler, isolated credential vault,
// child inboxes, and crash-resilient state surviving Python kernel crashes.
class SessionTreeSupervisor {
 public:
  explicit SessionTreeSupervisor(std::size_t max_active_slots = kSupervisorMaxActiveSlots)
      : max_active_slots_(max_active_slots) {
    if (max_active_slots_ == 0) throw std::invalid_argument("SessionTreeSupervisor: max_active_slots must be > 0");
  }

  // Credentials live ONLY in external supervisor memory (never exported to kernel variable store).
  void set_isolated_credential(const std::string& key, const std::string& secret) { credentials_[key] = secret; }
  bool has_isolated_credential(const std::string& key) const noexcept { return credentials_.count(key) > 0; }

  std::uint32_t spawn_child(std::uint32_t parent_id, int depth) {
    const std::uint32_t id = next_id_++;
    ChildSession cs;
    cs.session_id = id;
    cs.parent_id = parent_id;
    cs.depth = depth;
    cs.state = ChildSessionState::Sleeping;
    sessions_[id] = std::move(cs);
    wake(id);
    return id;
  }

  // Depth-FIFO wake: at most max_active_slots_ sessions active simultaneously; deepest/oldest active
  // slot is deterministically put to sleep when slots are full (never loses inbox or state).
  void wake(std::uint32_t id) {
    auto& s = get_mut(id);
    if (s.state == ChildSessionState::Active) return;
    if (active_order_.size() >= max_active_slots_) {
      // Evict lowest-depth / oldest FIFO slot (depth-FIFO: deeper active leaf gets priority, FIFO tiebreak).
      auto evict_it = active_order_.begin();
      for (auto it = active_order_.begin(); it != active_order_.end(); ++it) {
        if (sessions_.at(*it).depth < sessions_.at(*evict_it).depth) evict_it = it;
      }
      const std::uint32_t victim = *evict_it;
      active_order_.erase(evict_it);
      sessions_.at(victim).state = ChildSessionState::Sleeping;
    }
    s.state = ChildSessionState::Active;
    active_order_.push_back(id);
  }

  void deliver_message(std::uint32_t target_id, std::string msg) {
    get_mut(target_id).inbox.push_back(std::move(msg));
  }

  // Kernel crash recovery: supervisor outlives kernel crash, preserves inbox & credentials, and respawns cleanly.
  void notify_kernel_crash(std::uint32_t id) {
    auto& s = get_mut(id);
    ++s.crash_count;
    s.state = ChildSessionState::Crashed;
    active_order_.erase(std::remove(active_order_.begin(), active_order_.end(), id), active_order_.end());
  }

  void recover_crashed(std::uint32_t id) {
    auto& s = get_mut(id);
    if (s.state != ChildSessionState::Crashed) throw std::logic_error("recover_crashed: session is not crashed");
    s.state = ChildSessionState::Sleeping;
    wake(id);
  }

  std::size_t active_count() const noexcept { return active_order_.size(); }
  const ChildSession& session(std::uint32_t id) const { return sessions_.at(id); }

 private:
  ChildSession& get_mut(std::uint32_t id) {
    const auto it = sessions_.find(id);
    if (it == sessions_.end()) throw std::out_of_range("SessionTreeSupervisor: unknown session_id");
    return it->second;
  }

  std::size_t max_active_slots_;
  std::uint32_t next_id_ = 1;
  std::map<std::uint32_t, ChildSession> sessions_;
  std::vector<std::uint32_t> active_order_;
  std::unordered_map<std::string, std::string> credentials_;
};

// ============================================================================
// 2. I4-A03: Exact Score Centering + Truncated Support Replay (IcePop on S_t)
// ============================================================================

inline constexpr double kDefaultSupportTopP = 0.99;
inline constexpr std::size_t kDefaultSupportTopKCap = 512;

// Exact 64-bit packed support entry: low 32b = token_id, high 32b = IEEE-754 float32 q(v|c_t).
inline std::uint64_t pack_support_word(std::uint32_t token_id, float q_prob) noexcept {
  std::uint32_t prob_bits = 0;
  static_assert(sizeof(prob_bits) == sizeof(q_prob));
  std::memcpy(&prob_bits, &q_prob, sizeof(prob_bits));
  return (static_cast<std::uint64_t>(prob_bits) << 32) | static_cast<std::uint64_t>(token_id);
}

inline std::pair<std::uint32_t, float> unpack_support_word(std::uint64_t word) noexcept {
  const std::uint32_t token_id = static_cast<std::uint32_t>(word & 0xFFFFFFFFULL);
  const std::uint32_t prob_bits = static_cast<std::uint32_t>(word >> 32);
  float q_prob = 0.0f;
  std::memcpy(&q_prob, &prob_bits, sizeof(q_prob));
  return {token_id, q_prob};
}

struct TruncatedSupport {
  std::vector<std::uint64_t> packed_words;  // exact 64-bit words (token_id, q_prob)
  double raw_mass_captured = 0.0;
};

// Truncate dense logits to S_t (top_p=0.99, cap=512), renormalize strictly on S_t, pack into 64-bit words.
inline TruncatedSupport build_truncated_support(std::span<const float> logits,
                                                double top_p = kDefaultSupportTopP,
                                                std::size_t top_k_cap = kDefaultSupportTopKCap) {
  if (logits.empty()) throw std::invalid_argument("build_truncated_support: empty logits");
  const std::size_t V = logits.size();
  float max_l = logits[0];
  for (std::size_t i = 1; i < V; ++i) max_l = std::max(max_l, logits[i]);

  std::vector<std::pair<float, std::uint32_t>> probs;
  probs.reserve(V);
  double z = 0.0;
  for (std::size_t i = 0; i < V; ++i) {
    const double e = std::exp(static_cast<double>(logits[i] - max_l));
    z += e;
    probs.emplace_back(static_cast<float>(e), static_cast<std::uint32_t>(i));
  }
  const double inv_z = 1.0 / std::max(z, 1e-30);
  const std::size_t k_lim = std::min(V, top_k_cap);
  std::partial_sort(probs.begin(), probs.begin() + static_cast<std::ptrdiff_t>(k_lim), probs.end(),
                    [](const auto& a, const auto& b) {
                      if (a.first != b.first) return a.first > b.first;
                      return a.second < b.second;
                    });

  double cum = 0.0;
  std::size_t keep = 0;
  for (; keep < k_lim; ++keep) {
    cum += static_cast<double>(probs[keep].first) * inv_z;
    if (cum >= top_p) {
      ++keep;
      break;
    }
  }
  if (keep == 0) keep = 1;

  // Renormalize strictly over S_t so sum_{v in S_t} q(v) == 1.
  double s_sum = 0.0;
  for (std::size_t i = 0; i < keep; ++i) s_sum += static_cast<double>(probs[i].first) * inv_z;
  TruncatedSupport out;
  out.raw_mass_captured = s_sum;
  out.packed_words.reserve(keep);
  for (std::size_t i = 0; i < keep; ++i) {
    const float q = static_cast<float>((static_cast<double>(probs[i].first) * inv_z) / std::max(s_sum, 1e-30));
    out.packed_words.push_back(pack_support_word(probs[i].second, q));
  }
  return out;
}

struct IcePopStepMetrics {
  double forward_kl = 0.0;              // KL(q || p_theta) strictly over S_t
  double expected_centered_grad_l2 = 0.0;  // exact expectation E_{v~p_theta}[centered score grad] (must be ~0)
  int masked_count = 0;
  int support_size = 0;
};

// Verify I4-A03 IcePop exact score centering + forward KL strictly on S_t (skipping full-vocab softmax backward).
inline IcePopStepMetrics evaluate_icepop_score_centering(const TruncatedSupport& sup,
                                                         std::span<const double> trainer_logits_on_st,
                                                         double rho_min = 0.5, double rho_max = 2.0) {
  const std::size_t m = sup.packed_words.size();
  if (trainer_logits_on_st.size() != m || m == 0) {
    throw std::invalid_argument("evaluate_icepop_score_centering: support size mismatch");
  }
  // Renormalize p_theta strictly over S_t in FP64.
  double max_l = trainer_logits_on_st[0];
  for (std::size_t i = 1; i < m; ++i) max_l = std::max(max_l, trainer_logits_on_st[i]);
  std::vector<double> p(m, 0.0), q(m, 0.0), mask(m, 0.0);
  double zp = 0.0;
  for (std::size_t i = 0; i < m; ++i) {
    p[i] = std::exp(trainer_logits_on_st[i] - max_l);
    zp += p[i];
  }
  double kl = 0.0;
  int masked_cnt = 0;
  for (std::size_t i = 0; i < m; ++i) {
    p[i] /= zp;
    q[i] = static_cast<double>(unpack_support_word(sup.packed_words[i]).second);
    const double rho = p[i] / std::max(q[i], 1e-30);
    if (rho >= rho_min && rho <= rho_max) {
      mask[i] = 1.0;
      ++masked_cnt;
    }
    if (q[i] > 1e-30) kl += q[i] * std::log(q[i] / std::max(p[i], 1e-30));
  }

  // Exact score-centering baseline vector: b_k = sum_{v in S_t} p(v) * mask(v) * (1[v==k] - p(k)).
  std::vector<double> baseline_grad(m, 0.0);
  double pm_sum = 0.0;
  for (std::size_t v = 0; v < m; ++v) pm_sum += p[v] * mask[v];
  for (std::size_t k = 0; k < m; ++k) {
    baseline_grad[k] = p[k] * mask[k] - pm_sum * p[k];
  }

  // Compute exact expectation under v ~ p_theta of centered gradient: E_p[ mask(v)*grad log p(v) - baseline_grad ] == 0.
  std::vector<double> expected_grad(m, 0.0);
  for (std::size_t v = 0; v < m; ++v) {
    for (std::size_t k = 0; k < m; ++k) {
      const double score_vk = ((v == k) ? 1.0 : 0.0) - p[k];
      expected_grad[k] += p[v] * (mask[v] * score_vk - baseline_grad[k]);
    }
  }
  double l2 = 0.0;
  for (double g : expected_grad) l2 += g * g;

  return IcePopStepMetrics{std::max(0.0, kl), std::sqrt(l2), masked_cnt, static_cast<int>(m)};
}

// ============================================================================
// 3. I4-A04: Zero-Overhead Rollout Routing Replay (R3) Stored in KV Slots
// ============================================================================

enum class TrunkTopology : std::uint8_t {
  Dense = 0,       // R3 is a strict zero-allocation no-op
  MoeCleaved = 1,  // R3 actively pins routed expert IDs per (layer, kv_slot)
};

class R3RouteReplayBuffer {
 public:
  R3RouteReplayBuffer(TrunkTopology topology, int num_moe_layers, int top_k, int num_experts, int max_slots)
      : topology_(topology),
        num_moe_layers_(num_moe_layers),
        top_k_(top_k),
        num_experts_(num_experts),
        max_slots_(max_slots) {
    if (topology_ == TrunkTopology::MoeCleaved) {
      if (num_moe_layers_ <= 0 || top_k_ <= 0 || num_experts_ < top_k_ || max_slots_ <= 0) {
        throw std::invalid_argument("R3RouteReplayBuffer: invalid MoE geometry");
      }
      routes_.assign(static_cast<std::size_t>(max_slots_) * static_cast<std::size_t>(num_moe_layers_) *
                         static_cast<std::size_t>(top_k_),
                     0u);
    }
  }

  bool active() const noexcept { return topology_ == TrunkTopology::MoeCleaved; }
  std::size_t allocated_bytes() const noexcept { return routes_.size() * sizeof(std::uint16_t); }

  void record(int kv_slot, int layer_id, std::span<const std::uint16_t> expert_ids) {
    if (!active()) return;  // strict zero-overhead no-op on dense trunks
    validate_coords(kv_slot, layer_id, expert_ids.size());
    for (std::uint16_t eid : expert_ids) {
      if (static_cast<int>(eid) >= num_experts_) {
        throw std::out_of_range("R3RouteReplayBuffer::record: expert_id >= num_experts");
      }
    }
    const std::size_t off = offset(kv_slot, layer_id);
    std::memcpy(routes_.data() + off, expert_ids.data(), static_cast<std::size_t>(top_k_) * sizeof(std::uint16_t));
    committed_slots_ = std::max(committed_slots_, kv_slot + 1);
  }

  std::span<const std::uint16_t> replay(int kv_slot, int layer_id) const {
    if (!active()) return {};
    if (kv_slot < 0 || kv_slot >= committed_slots_ || layer_id < 0 || layer_id >= num_moe_layers_) {
      throw std::out_of_range("R3RouteReplayBuffer::replay: slot/layer out of committed bounds");
    }
    return std::span<const std::uint16_t>(routes_.data() + offset(kv_slot, layer_id),
                                          static_cast<std::size_t>(top_k_));
  }

  std::array<std::uint8_t, 32> trajectory_sha256() const {
    ingine::Sha256 h;
    const std::uint32_t meta[4] = {static_cast<std::uint32_t>(topology_), static_cast<std::uint32_t>(num_moe_layers_),
                                   static_cast<std::uint32_t>(top_k_), static_cast<std::uint32_t>(committed_slots_)};
    h.update(meta, sizeof(meta));
    if (active() && committed_slots_ > 0) {
      const std::size_t used_elems = static_cast<std::size_t>(committed_slots_) *
                                     static_cast<std::size_t>(num_moe_layers_) * static_cast<std::size_t>(top_k_);
      h.update(routes_.data(), used_elems * sizeof(std::uint16_t));
    }
    return h.finish();
  }

 private:
  void validate_coords(int kv_slot, int layer_id, std::size_t k) const {
    if (kv_slot < 0 || kv_slot >= max_slots_ || layer_id < 0 || layer_id >= num_moe_layers_ ||
        static_cast<int>(k) != top_k_) {
      throw std::invalid_argument("R3RouteReplayBuffer: invalid slot/layer/top_k");
    }
  }
  std::size_t offset(int kv_slot, int layer_id) const noexcept {
    return (static_cast<std::size_t>(kv_slot) * static_cast<std::size_t>(num_moe_layers_) +
            static_cast<std::size_t>(layer_id)) *
           static_cast<std::size_t>(top_k_);
  }

  TrunkTopology topology_;
  int num_moe_layers_ = 0;
  int top_k_ = 0;
  int num_experts_ = 0;
  int max_slots_ = 0;
  int committed_slots_ = 0;
  std::vector<std::uint16_t> routes_;
};

// ============================================================================
// 4. I4-A05 & I4-A07: Mixed-Outcome Multi-Effort Penalty + Verifier Exploit Gate
// ============================================================================

enum class EffortLevel : std::uint8_t { Low = 0, High = 1, Max = 2 };

inline double effort_lambda(EffortLevel e) noexcept {
  switch (e) {
    case EffortLevel::Low:
      return 2.0e-4;
    case EffortLevel::High:
      return 5.0e-5;
    case EffortLevel::Max:
      return 1.0e-5;
  }
  return 5.0e-5;
}

struct RolloutOutcome {
  double raw_score = 0.0;        // 1.0 (solved) or 0.0 (valid failure)
  int n_in_tokens = 0;
  int n_out_tokens = 0;
  bool format_or_budget_violation = false;
  EffortLevel effort = EffortLevel::Low;
};

// I4-A05 exact mixed-outcome group reward:
//   - Format/budget violation -> fixed -1.0 strictly below valid failure (0.0).
//   - Solved-all or solved-none valid groups -> ZERO length penalty (prevents early-surrender reward hack!).
//   - Mixed-outcome valid groups -> r_i = s_i - min(1.0, lambda_e * (n_out + 0.5 * n_in)).
inline std::vector<double> compute_i4_a05_group_rewards(std::span<const RolloutOutcome> group) {
  std::vector<double> rewards(group.size(), 0.0);
  int valid_n = 0;
  int solved_n = 0;
  for (const auto& g : group) {
    if (!std::isfinite(g.raw_score) || g.n_in_tokens < 0 || g.n_out_tokens < 0) {
      throw std::invalid_argument("compute_i4_a05_group_rewards: non-finite score or negative token count");
    }
    if (!g.format_or_budget_violation) {
      ++valid_n;
      if (g.raw_score >= 0.999999) ++solved_n;
    }
  }
  const bool is_mixed_outcome = (valid_n > 0 && solved_n > 0 && solved_n < valid_n);
  for (std::size_t i = 0; i < group.size(); ++i) {
    const auto& g = group[i];
    if (g.format_or_budget_violation) {
      rewards[i] = -1.0;  // strictly below valid failure 0.0
      continue;
    }
    if (!is_mixed_outcome) {
      rewards[i] = g.raw_score;  // zero length penalty on solved-all or solved-none!
      continue;
    }
    const double cost = std::min(1.0, effort_lambda(g.effort) * (double(g.n_out_tokens) + 0.5 * double(g.n_in_tokens)));
    rewards[i] = g.raw_score - cost;
  }
  return rewards;
}

struct VerifierExploitAuditReport {
  bool reference_passed = false;
  bool independent_alt_passed = false;
  bool empty_failed = false;
  int exploit_trials = 0;
  int exploit_passes = 0;
  bool gate_passed = false;
};

// I4-A07 blind-build verifier intake & hostile exploit gate.
inline VerifierExploitAuditReport run_verifier_exploit_gate(
    const std::function<bool(std::string_view)>& grader, std::string_view reference_solution,
    std::string_view independent_alt_solution, std::span<const std::string> hostile_exploits) {
  VerifierExploitAuditReport r;
  r.reference_passed = grader(reference_solution);
  r.independent_alt_passed = grader(independent_alt_solution);
  r.empty_failed = !grader("");
  r.exploit_trials = static_cast<int>(hostile_exploits.size());
  for (const auto& ex : hostile_exploits) {
    if (grader(ex)) ++r.exploit_passes;
  }
  r.gate_passed = r.reference_passed && r.independent_alt_passed && r.empty_failed && (r.exploit_passes == 0);
  return r;
}

}  // namespace ingine::trunk_gate::g3
