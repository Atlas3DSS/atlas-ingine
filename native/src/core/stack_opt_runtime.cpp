#include "ingine/stack_opt_runtime.h"

#include "core/sha256.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace ingine::wave37 {

namespace {

std::string normalize_arch_tag(std::string_view raw) {
  std::string out;
  out.reserve(raw.size());
  for (char ch : raw) {
    if (std::isspace(static_cast<unsigned char>(ch))) continue;
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
  }
  if (out.rfind("sm_", 0) == 0) {
    out.erase(2, 1);
  }
  if (!out.empty() && out.back() == 'a') {
    out.pop_back();
  }
  return out;
}

// Exact 11 clean SM89 + 11 clean SM120 compile/tile hints from remediated general-stack v1.1
// (snap-f9d2c14672945e8a151e1117). All entries satisfy speedup_x >= 1.0, max_abs_err <= 0.06,
// and confound_status == "clean_microbench_hint". Confounded ops, >0.06 err entries, and <1.0x
// regressions are strictly excluded. Unmeasured arches (sm70/sm75/sm80/sm86/sm90) return empty.
const std::vector<KernelHint>& verified_clean_hints_table() {
  static const std::vector<KernelHint> kTable = {
      // SM89 (RTX 4090) — 11 clean unconfounded hints
      {"sm89", "fused_rmsnorm_res", "triton", 7.6702, 0.03125, "BN=8192 s4 w16", "clean_microbench_hint"},
      {"sm89", "kb_l2_causal_ce_chunk", "pytorch", 7.4309, 0.0, "inductor_split_red_coord", "clean_microbench_hint"},
      {"sm89", "fused_online_ce", "triton", 6.4161, 1e-6, "BLOCK_V=8192 s1 w16", "clean_microbench_hint"},
      {"sm89", "w8a16_row_dequant_gemm", "triton", 2.4622, 0.015625, "64x128x32 s4 w4", "clean_microbench_hint"},
      {"sm89", "kb_l2_conv2d_silu", "pytorch", 1.4150, 0.0, "inductor_aggressive_fuse_nocg", "clean_microbench_hint"},
      {"sm89", "e2e_block_transfer_gate", "triton", 1.3893, 0.03125, "BLOCK=4096 w8", "clean_microbench_hint"},
      {"sm89", "kb_l1_bmm_strided", "pytorch", 1.3750, 0.0, "inductor_max_autotune_nocg", "clean_microbench_hint"},
      {"sm89", "kb_l2_moe_top2_dispatch", "pytorch", 1.3200, 0.003906, "inductor_max_coord_pad", "clean_microbench_hint"},
      {"sm89", "kb_l2_conv2d_gn_silu", "pytorch", 1.2507, 0.0, "inductor_max_autotune_nocg", "clean_microbench_hint"},
      {"sm89", "gemm_swizzle", "triton", 1.2013, 0.0, "64x256x32 GROUP_M=8 s3 w4", "clean_microbench_hint"},
      {"sm89", "fa_causal_4k_d64_gqa1", "flashattn", 1.0926, 0.000488, "BM=64 BN=32 s1 w4", "clean_microbench_hint"},

      // SM120 (RTX PRO 6000 Blackwell) — 11 clean unconfounded hints
      {"sm120", "fused_online_ce", "triton", 7.4969, 1e-6, "BLOCK_V=8192 s1 w16", "clean_microbench_hint"},
      {"sm120", "kb_l2_causal_ce_chunk", "pytorch", 7.3796, 1e-6, "inductor_max_autotune_nocg", "clean_microbench_hint"},
      {"sm120", "fused_rmsnorm_res", "triton", 5.9487, 0.03125, "BN=2048 s4 w2", "clean_microbench_hint"},
      {"sm120", "kb_l1_bmm_strided", "pytorch", 2.2273, 0.0, "inductor_max_autotune_nocg", "clean_microbench_hint"},
      {"sm120", "kb_l2_conv2d_silu", "pytorch", 1.5281, 0.046875, "inductor_split_red_coord", "clean_microbench_hint"},
      {"sm120", "w8a16_row_dequant_gemm", "triton", 1.3866, 0.015625, "128x128x64 s3 w8", "clean_microbench_hint"},
      {"sm120", "kb_l2_moe_top2_dispatch", "pytorch", 1.2941, 0.003906, "inductor_max_coord_pad", "clean_microbench_hint"},
      {"sm120", "kb_l3_gqa_layer_fwd", "pytorch", 1.0809, 0.0, "eager_tf32_on", "clean_microbench_hint"},
      {"sm120", "e2e_transformer_train_fwdbwd", "pytorch", 1.0260, 0.0, "eager_tf32_off", "clean_microbench_hint"},
      {"sm120", "fa_causal_4k_d128_gqa4", "flashattn", 1.0043, 0.000488, "BM=128 BN=64 s3 w8", "clean_microbench_hint"},
      {"sm120", "kb_l2_rms_swiglu_mlp", "pytorch", 1.0009, 0.0, "eager_tf32_off", "clean_microbench_hint"},
  };
  return kTable;
}

std::string hw_arch_id_to_tag(std::uint8_t hw_arch_id) {
  switch (static_cast<AtlasHwArchId>(hw_arch_id)) {
    case ATLAS_HW_CUDA_SM70: return "sm70";
    case ATLAS_HW_CUDA_SM86: return "sm86";
    case ATLAS_HW_CUDA_SM89: return "sm89";
    case ATLAS_HW_CUDA_SM120: return "sm120";
    case ATLAS_HW_HIP_ROCM: return "hip_rocm";
    case ATLAS_HW_SYCL_XPU: return "sycl_xpu";
    case ATLAS_HW_CPU_AVX2: return "cpu_avx2";
    default: return "cpu_generic";
  }
}

}  // namespace

std::optional<KernelHint> lookup_verified_kernel_hint(std::string_view arch,
                                                      std::string_view op,
                                                      bool enabled) {
  if (!enabled) {
    return std::nullopt;
  }
  const std::string norm = normalize_arch_tag(arch);
  if (norm != "sm89" && norm != "sm120") {
    return std::nullopt;  // Fail-closed: zero silent fallback for sm70/sm75/sm80/sm86/etc.
  }
  for (const auto& h : verified_clean_hints_table()) {
    if (h.arch == norm && h.op == op) {
      return h;
    }
  }
  return std::nullopt;
}

std::vector<KernelHint> list_verified_kernel_hints(std::string_view arch, bool enabled) {
  std::vector<KernelHint> out;
  if (!enabled) {
    return out;
  }
  const std::string norm = normalize_arch_tag(arch);
  if (norm != "sm89" && norm != "sm120") {
    return out;
  }
  for (const auto& h : verified_clean_hints_table()) {
    if (h.arch == norm) {
      out.push_back(h);
    }
  }
  return out;
}

double yarn_attention_mscale(double scale_factor) noexcept {
  if (!(scale_factor > 1.0) || !std::isfinite(scale_factor)) {
    return 1.0;
  }
  return 0.1 * std::log(scale_factor) + 1.0;
}

std::vector<int> build_swa_window_pyramid(int n_layers, int base_window, int max_window) {
  if (n_layers <= 0 || base_window <= 0 || max_window < base_window) {
    throw std::invalid_argument("Invalid YaRN SWA pyramid geometry");
  }
  std::vector<int> out;
  out.reserve(static_cast<std::size_t>(n_layers));
  const double log_ratio = std::log2(static_cast<double>(max_window) / static_cast<double>(base_window));
  for (int i = 0; i < n_layers; ++i) {
    const double frac = static_cast<double>(i) / static_cast<double>(std::max(1, n_layers - 1));
    // Matches Python round() half-to-even semantics cleanly for power-of-two pyramids.
    const int exp = static_cast<int>(std::rint(frac * log_ratio));
    const int w = std::min(max_window, base_window * (1 << std::max(0, exp)));
    out.push_back(w);
  }
  return out;
}

YarnSwaResolution resolve_yarn_swa_policy(const YarnSwaPolicy& policy) {
  YarnSwaResolution res;
  if (!policy.enabled) {
    res.applied = false;
    res.mscale = 1.0;
    res.reason = "default_off_identity";
    return res;
  }
  if (policy.checkpoint_is_full_attn && !policy.allow_lossy_swa_override) {
    res.applied = false;
    res.mscale = yarn_attention_mscale(policy.context_scale_factor);
    res.reason = "blocked_lossy_swa_override_on_full_attn_checkpoint";
    return res;
  }
  res.applied = true;
  res.mscale = yarn_attention_mscale(policy.context_scale_factor);
  res.layer_windows = build_swa_window_pyramid(policy.n_layers, policy.base_window, policy.max_window);
  res.reason = "opt_in_yarn_swa_pyramid_active";
  return res;
}

MonotonicBudgetProfile load_verified_speech_budget_profile(const std::string& profile_json_path) {
  std::ifstream ifs(profile_json_path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    throw std::invalid_argument("Cannot open speech budget profile: " + profile_json_path);
  }
  const std::streamoff sz = ifs.tellg();
  if (sz <= 0 || sz > 4 * 1024 * 1024) {
    throw std::invalid_argument("Speech budget profile empty or exceeds 4 MiB");
  }
  ifs.seekg(0, std::ios::beg);
  std::string raw(static_cast<std::size_t>(sz), '\0');
  if (!ifs.read(raw.data(), sz)) {
    throw std::invalid_argument("Failed reading speech budget profile");
  }
  const std::string got_sha = ingine::sha256_hex(ingine::sha256_bytes(raw.data(), raw.size()));
  if (got_sha != kSpeechBudgetProfilePin) {
    throw std::invalid_argument("Unrecognized speech evidence: profile SHA-256 mismatch");
  }

  const nlohmann::json j = nlohmann::json::parse(raw);
  MonotonicBudgetProfile prof;
  prof.task = j.at("task").get<std::string>();
  prof.model = j.at("model").get<std::string>();
  prof.group_size = j.at("group_size").get<int>();
  for (const auto& name : j.at("order")) {
    prof.order.push_back(name.get<std::string>());
  }
  for (const auto& [k, v] : j.at("windows").items()) {
    prof.windows.emplace_back(k, v.get<int>());
  }
  for (const auto& cell : j.at("cells")) {
    MonotonicBudgetPairRule r;
    r.reference = cell.at("scope").at("reference").get<std::string>();
    r.challenger = cell.at("scope").at("challenger").get<std::string>();
    r.metric = cell.at("scope").at("metric").get<std::string>();
    r.all_positive = cell.at("all_positive").get<bool>();
    r.floor = cell.at("floor").is_null() ? 0 : cell.at("floor").get<std::int64_t>();
    prof.pairs.push_back(std::move(r));
  }
  return prof;
}

std::optional<std::string> select_monotonic_budget_route(
    const MonotonicBudgetProfile& profile,
    std::string_view task,
    std::string_view model,
    std::string_view objective,
    int max_diffused,
    std::int64_t lookup_cost,
    std::int64_t full_cost) {
  if (task != profile.task || model != profile.model ||
      (objective != "energy" && objective != "mse")) {
    return std::nullopt;
  }
  if (max_diffused < 0 || max_diffused > profile.group_size) {
    throw std::invalid_argument("Invalid group limit");
  }
  if (lookup_cost < 0 || full_cost < 0 || (lookup_cost + full_cost) > kBudgetMaxPrice) {
    throw std::invalid_argument("Invalid price");
  }
  if (profile.order.empty()) {
    return std::nullopt;
  }

  std::unordered_map<std::string, int> cost_map;
  for (const auto& [k, v] : profile.windows) {
    cost_map[k] = v;
  }

  auto find_pair = [&](const std::string& prior, const std::string& cand) -> const MonotonicBudgetPairRule* {
    for (const auto& r : profile.pairs) {
      if (r.metric == objective && r.reference == prior && r.challenger == cand) {
        return &r;
      }
    }
    return nullptr;
  };

  std::string chosen = profile.order.front();
  const std::int64_t gs = static_cast<std::int64_t>(profile.group_size);
  for (std::size_t idx = 1; idx < profile.order.size(); ++idx) {
    const std::string& candidate = profile.order[idx];
    const auto cand_it = cost_map.find(candidate);
    if (cand_it == cost_map.end() || cand_it->second > max_diffused) {
      continue;
    }
    bool beats_all_cheaper = true;
    for (std::size_t p = 0; p < idx; ++p) {
      const std::string& prior = profile.order[p];
      const auto prior_it = cost_map.find(prior);
      if (prior_it == cost_map.end()) {
        beats_all_cheaper = false;
        break;
      }
      const std::int64_t delta_w = static_cast<std::int64_t>(cand_it->second - prior_it->second);
      std::int64_t price = (full_cost * delta_w + (gs - 1)) / gs;
      if (prior == "linear") {
        price += lookup_cost;
      }
      const MonotonicBudgetPairRule* pair = find_pair(prior, candidate);
      if (pair == nullptr || !pair->all_positive || pair->floor <= price) {
        beats_all_cheaper = false;
        break;
      }
    }
    if (beats_all_cheaper) {
      chosen = candidate;
    }
  }
  return chosen;
}

FoveatedSelection select_uncertain_quarter_foveated(const std::vector<double>& uncertainties,
                                                    int max_diffused,
                                                    bool enabled) {
  FoveatedSelection sel;
  sel.enabled = enabled;
  sel.group_size = static_cast<int>(uncertainties.size());
  if (!enabled || max_diffused <= 0 || uncertainties.empty()) {
    sel.diffused_count = 0;
    return sel;
  }
  for (double u : uncertainties) {
    if (!std::isfinite(u)) {
      throw std::invalid_argument("Non-finite uncertainty value rejected");
    }
  }
  const int k = std::min(max_diffused, sel.group_size);
  std::vector<int> idx(uncertainties.size());
  std::iota(idx.begin(), idx.end(), 0);
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) {
    if (uncertainties[static_cast<std::size_t>(a)] != uncertainties[static_cast<std::size_t>(b)]) {
      return uncertainties[static_cast<std::size_t>(a)] > uncertainties[static_cast<std::size_t>(b)];
    }
    return a < b;
  });
  sel.diffused_indices.assign(idx.begin(), idx.begin() + k);
  std::sort(sel.diffused_indices.begin(), sel.diffused_indices.end());
  sel.diffused_count = k;
  return sel;
}

LfgStackOptDecision evaluate_lfg_stack_opt_hook(const AtlasLfgBrineFrame& frame,
                                                const AtlasDynamicKneeKey& knee_key,
                                                const YarnSwaPolicy& yarn_policy) {
  LfgStackOptDecision out;
  out.hw_arch = hw_arch_id_to_tag(static_cast<std::uint8_t>(knee_key.p_hw_arch_id));

  // Strict Toggle-OFF reversibility.
  if (frame.toggle_enable == 0u) {
    out.active = false;
    out.brine_vetoed = false;
    out.yarn_swa = resolve_yarn_swa_policy(YarnSwaPolicy{});
    out.reason = "lfg_toggle_off_identity";
    return out;
  }
  // Enforce <= 4B intervention boundary and mandatory v2 Brine ban mask.
  if (frame.model_param_bucket > static_cast<std::uint32_t>(ATLAS_PARAM_BUCKET_LE_4B)) {
    out.active = false;
    out.brine_vetoed = true;
    out.yarn_swa = resolve_yarn_swa_policy(YarnSwaPolicy{});
    out.reason = "blocked_ge_27b_frozen_boundary";
    return out;
  }
  if ((frame.active_brine_mask & ATLAS_BRINE_MASK_V2_MANDATORY) != ATLAS_BRINE_MASK_V2_MANDATORY) {
    out.active = false;
    out.brine_vetoed = true;
    out.yarn_swa = resolve_yarn_swa_policy(YarnSwaPolicy{});
    out.reason = "blocked_incomplete_brine_ban_mask";
    return out;
  }
  const auto hints = list_verified_kernel_hints(out.hw_arch, /*enabled=*/true);
  out.clean_hints_available = hints.size();
  out.yarn_swa = resolve_yarn_swa_policy(yarn_policy);
  out.active = true;
  out.brine_vetoed = false;
  out.reason = hints.empty() ? "active_no_arch_kernel_hints_fail_closed" : "active_verified_clean_hints";
  return out;
}

nlohmann::json run_stack_opt_runtime_probe(std::string_view arch, bool enabled) {
  const std::string norm = normalize_arch_tag(arch);
  const auto hints = list_verified_kernel_hints(norm, enabled);
  const bool unmeasured = (norm != "sm89" && norm != "sm120");

  // Exercise real page-aligned dormant reclaim on a 4 MiB anonymous mapping with boundary guards.
  DormantReclaimResult dr{};
  bool guards_exact = true;
#if defined(__linux__)
  const long ps_raw = ::sysconf(_SC_PAGESIZE);
  const std::size_t ps = ps_raw > 0 ? static_cast<std::size_t>(ps_raw) : 4096u;
  const std::size_t total = (4u << 20) + 2u * ps;
  void* mem = ::mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (mem != MAP_FAILED) {
    auto* bytes = static_cast<std::uint8_t*>(mem);
    std::memset(bytes, 0x3Cu, total);
    std::memset(bytes, 0xA5u, ps);
    std::memset(bytes + total - ps, 0x5Au, ps);
    dr = ingine::reclaim_dormant_pages(bytes + ps / 2u, total - ps, enabled);
    for (std::size_t i = 0; i < ps / 2u; ++i) {
      if (bytes[i] != 0xA5u) guards_exact = false;
    }
    for (std::size_t i = total - ps / 2u; i < total; ++i) {
      if (bytes[i] != 0x5Au) guards_exact = false;
    }
    ::munmap(mem, total);
  }
#endif

  YarnSwaPolicy yp;
  yp.enabled = enabled;
  yp.checkpoint_is_full_attn = false;
  yp.allow_lossy_swa_override = false;
  yp.n_layers = 4;
  yp.base_window = 8192;
  yp.max_window = 32768;
  yp.context_scale_factor = 8.0;
  const YarnSwaResolution yr = resolve_yarn_swa_policy(yp);

  std::vector<double> unc(kSpeechGroupSize, 0.0);
  for (int i = 0; i < kSpeechGroupSize; ++i) {
    unc[static_cast<std::size_t>(i)] = static_cast<double>((i * 37) % kSpeechGroupSize);
  }
  const FoveatedSelection fov = select_uncertain_quarter_foveated(unc, kSpeechFoveatedBudget, enabled);

  AtlasLfgBrineFrame frame{};
  frame.abi_version = ATLAS_LFG_BRINE_ABI_VERSION;
  frame.toggle_enable = enabled ? 1u : 0u;
  frame.model_param_bucket = static_cast<std::uint32_t>(ATLAS_PARAM_BUCKET_LE_4B);
  frame.active_brine_mask = ATLAS_BRINE_MASK_V2_MANDATORY;
  AtlasDynamicKneeKey knee_key{};
  knee_key.p_hw_arch_id = static_cast<std::uint16_t>(
      norm == "sm89" ? ATLAS_HW_CUDA_SM89 :
      norm == "sm120" ? ATLAS_HW_CUDA_SM120 :
      norm == "sm70" ? ATLAS_HW_CUDA_SM70 : ATLAS_HW_CPU_GENERIC);
  const LfgStackOptDecision lfg = evaluate_lfg_stack_opt_hook(frame, knee_key, yp);

  nlohmann::json hint_arr = nlohmann::json::array();
  for (const auto& h : hints) {
    hint_arr.push_back(nlohmann::json{
        {"arch", h.arch},
        {"op", h.op},
        {"backend", h.backend},
        {"speedup_x", h.speedup_x},
        {"max_abs_err", h.max_abs_err},
        {"config_summary", h.config_summary},
        {"confound_status", h.confound_status},
    });
  }

  return nlohmann::json{
      {"schema", std::string(kStackOptRuntimeSchema)},
      {"arch", norm},
      {"enabled", enabled},
      {"fail_closed_unmeasured", unmeasured},
      {"clean_hints_count", static_cast<int>(hints.size())},
      {"clean_hints", std::move(hint_arr)},
      {"confounded_ops_blocked", true},
      {"max_abs_err_gate", 0.06},
      {"dormant_reclaim",
       {
           {"attempted", dr.attempted},
           {"ok", dr.ok},
           {"page_size", dr.page_size},
           {"advised_bytes", dr.advised_bytes},
           {"guards_bit_exact", guards_exact},
       }},
      {"yarn_swa",
       {
           {"applied", yr.applied},
           {"mscale", yr.mscale},
           {"layer_windows", yr.layer_windows},
           {"reason", yr.reason},
       }},
      {"foveated_speech",
       {
           {"enabled", fov.enabled},
           {"group_size", fov.group_size},
           {"diffused_count", fov.diffused_count},
       }},
      {"lfg_hook",
       {
           {"active", lfg.active},
           {"brine_vetoed", lfg.brine_vetoed},
           {"hw_arch", lfg.hw_arch},
           {"clean_hints_available", lfg.clean_hints_available},
           {"reason", lfg.reason},
       }},
      {"live_activation", false},
      {"certifies_zero_unknowns", false},
  };
}

}  // namespace ingine::wave37
