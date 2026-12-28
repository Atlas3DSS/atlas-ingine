#include "ingine/stack_opt_runtime.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {

using namespace ingine::wave37;

void require(bool cond, const char* msg) {
  if (!cond) {
    throw std::runtime_error(std::string("ASSERTION FAILED: ") + msg);
  }
}

void test_fail_closed_v11_hints() {
  // Toggle-OFF always returns empty/nullopt
  require(!lookup_verified_kernel_hint("sm89", "fused_online_ce", false).has_value(), "OFF sm89 nullopt");
  require(list_verified_kernel_hints("sm89", false).empty(), "OFF sm89 empty");
  require(list_verified_kernel_hints("sm120", false).empty(), "OFF sm120 empty");

  // Unmeasured arches strictly fail closed (zero silent SM89 fallback)
  for (const auto arch : {"sm70", "sm_70", "sm75", "sm80", "sm86", "sm90", "unknown"}) {
    require(!lookup_verified_kernel_hint(arch, "fused_online_ce", true).has_value(), "unmeasured arch nullopt");
    require(list_verified_kernel_hints(arch, true).empty(), "unmeasured arch empty");
  }

  // Exact 11 clean SM89 + 11 clean SM120 hints; all <= 0.06 err, >= 1.0x, unconfounded
  const auto sm89 = list_verified_kernel_hints("sm89", true);
  const auto sm120 = list_verified_kernel_hints("sm120", true);
  require(sm89.size() == 11u, "sm89 clean count == 11");
  require(sm120.size() == 11u, "sm120 clean count == 11");
  for (const auto& h : sm89) {
    require(h.speedup_x >= 1.0 && h.max_abs_err <= 0.06 && h.confound_status == "clean_microbench_hint",
            "sm89 strict bounds");
  }
  for (const auto& h : sm120) {
    require(h.speedup_x >= 1.0 && h.max_abs_err <= 0.06 && h.confound_status == "clean_microbench_hint",
            "sm120 strict bounds");
  }

  // Confounded, quarantined (>0.06), and <1x ops must never be returned
  for (const auto blocked : {"fa_swa_w4k_t16k_d64_gqa4", "flash_decode_splitkv_65536_d128",
                             "longctx_online_softmax_32k", "kb_l2_fused_adamw_step",
                             "fused_swiglu", "gemm_swizzle"}) {
    if (std::string_view(blocked) == "gemm_swizzle") {
      require(!lookup_verified_kernel_hint("sm120", blocked, true).has_value(), "sm120 gemm_swizzle dropped");
    } else {
      require(!lookup_verified_kernel_hint("sm89", blocked, true).has_value(), "blocked op sm89");
      require(!lookup_verified_kernel_hint("sm120", blocked, true).has_value(), "blocked op sm120");
    }
  }
}

void test_dormant_reclaim_bit_exact() {
#if defined(__linux__)
  const std::size_t ps = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
  const std::size_t total = (8u << 20) + 2u * ps;
  void* mem = ::mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  require(mem != MAP_FAILED, "mmap succeeded");
  auto* b = static_cast<std::uint8_t*>(mem);
  std::memset(b, 0x77u, total);
  std::memset(b, 0xA5u, ps);
  std::memset(b + total - ps, 0x5Au, ps);

  // Toggle-OFF must not call madvise
  const auto off = ingine::reclaim_dormant_pages(b + ps / 2u, total - ps, false);
  require(!off.attempted && off.ok && off.advised_bytes == 0u, "Toggle-OFF reclaim no-op");

  // Toggle-ON reclaims strictly interior pages while preserving boundary guards bit-exact
  const auto on = ingine::reclaim_dormant_pages(b + ps / 2u, total - ps, true);
  require(on.attempted && on.ok && on.advised_bytes >= (7u << 20), "Toggle-ON interior pages advised");
  for (std::size_t i = 0; i < ps; ++i) {
    require(b[i] == 0xA5u, "leading guard page untouched");
    require(b[total - ps + i] == 0x5Au, "trailing guard page untouched");
  }
  ::munmap(mem, total);
#endif
}

void test_yarn_swa_and_lfg_guardrails() {
  require(yarn_attention_mscale(1.0) == 1.0, "yarn mscale identity at 1.0");
  require(std::abs(yarn_attention_mscale(8.0) - (0.1 * std::log(8.0) + 1.0)) < 1e-12, "yarn mscale(8)");

  // Full-attention checkpoint must refuse silent lossy SWA override
  YarnSwaPolicy full_attn;
  full_attn.enabled = true;
  full_attn.checkpoint_is_full_attn = true;
  full_attn.allow_lossy_swa_override = false;
  full_attn.n_layers = 4;
  full_attn.base_window = 8192;
  full_attn.max_window = 32768;
  full_attn.context_scale_factor = 8.0;
  const auto blocked = resolve_yarn_swa_policy(full_attn);
  require(!blocked.applied && blocked.layer_windows.empty(), "full-attn checkpoint blocks lossy SWA override");

  // SWA-native checkpoint gets monotonic pyramid
  YarnSwaPolicy swa_native = full_attn;
  swa_native.checkpoint_is_full_attn = false;
  const auto ok = resolve_yarn_swa_policy(swa_native);
  require(ok.applied && ok.layer_windows.size() == 4u &&
              ok.layer_windows[0] == 8192 && ok.layer_windows[3] == 32768,
          "monotonic SWA pyramid matches v1.1");

  // LFG hook enforces Toggle-OFF, <=4B boundary, and mandatory Brine mask
  AtlasLfgBrineFrame frame{};
  frame.abi_version = ATLAS_LFG_BRINE_ABI_VERSION;
  frame.toggle_enable = 0u;
  frame.model_param_bucket = static_cast<std::uint32_t>(ATLAS_PARAM_BUCKET_LE_4B);
  frame.active_brine_mask = ATLAS_BRINE_MASK_V2_MANDATORY;
  AtlasDynamicKneeKey knee_key{};
  knee_key.p_hw_arch_id = static_cast<std::uint16_t>(ATLAS_HW_CUDA_SM89);
  require(!evaluate_lfg_stack_opt_hook(frame, knee_key, swa_native).active, "LFG Toggle-OFF inactive");

  frame.toggle_enable = 1u;
  frame.model_param_bucket = static_cast<std::uint32_t>(ATLAS_PARAM_BUCKET_GE_27B);
  const auto frozen = evaluate_lfg_stack_opt_hook(frame, knee_key, swa_native);
  require(!frozen.active && frozen.brine_vetoed, "LFG >=27B frozen boundary enforced");

  frame.model_param_bucket = static_cast<std::uint32_t>(ATLAS_PARAM_BUCKET_LE_4B);
  knee_key.p_hw_arch_id = static_cast<std::uint16_t>(ATLAS_HW_CUDA_SM70);
  const auto sm70 = evaluate_lfg_stack_opt_hook(frame, knee_key, swa_native);
  require(sm70.active && sm70.clean_hints_available == 0u, "LFG SM70 fail-closed 0 hints");
}

void test_monotonic_budget_and_foveated_speech() {
  // Synthetic 4-path profile matching MTK monotonicity catch: earlier failed route remains comparator!
  MonotonicBudgetProfile prof;
  prof.task = "speech_foveation";
  prof.model = "speech16";
  prof.group_size = 256;
  prof.order = {"linear", "foveated_64", "foveated_128", "full"};
  prof.windows = {{"linear", 0}, {"foveated_64", 64}, {"foveated_128", 128}, {"full", 256}};
  prof.pairs = {
      {"linear", "foveated_64", "energy", true, 500},
      {"linear", "foveated_128", "energy", true, 900},
      {"linear", "full", "energy", true, 1400},
      {"foveated_64", "foveated_128", "energy", true, 200},
      {"foveated_64", "full", "energy", true, 300},
      {"foveated_128", "full", "energy", true, 50},
  };
  // Verify zero price reversals as full_cost rises
  auto rank_of = [&](const std::string& r) -> int {
    for (std::size_t i = 0; i < prof.order.size(); ++i) {
      if (prof.order[i] == r) return static_cast<int>(i);
    }
    return -1;
  };
  for (std::int64_t lookup : {0LL, 200LL, 400LL, 600LL}) {
    int prev_rank = 99;
    for (std::int64_t fc = 0; fc <= 1600; fc += 20) {
      const auto r = select_monotonic_budget_route(prof, "speech_foveation", "speech16", "energy", 256, lookup, fc);
      require(r.has_value(), "route selected");
      const int rk = rank_of(*r);
      require(rk <= prev_rank, "monotonic non-increasing route as full_cost rises");
      prev_rank = rk;
    }
  }

  // Foveated 64/256 speech selector
  std::vector<double> unc(256, 0.0);
  for (int i = 0; i < 256; ++i) unc[static_cast<std::size_t>(i)] = static_cast<double>(i);
  const auto f_off = select_uncertain_quarter_foveated(unc, 64, false);
  require(!f_off.enabled && f_off.diffused_count == 0 && f_off.diffused_indices.empty(), "foveated OFF identity");
  const auto f_on = select_uncertain_quarter_foveated(unc, 64, true);
  require(f_on.enabled && f_on.diffused_count == 64 && f_on.diffused_indices.front() == 192 &&
              f_on.diffused_indices.back() == 255,
          "foveated ON top 64");
}

}  // namespace

int main() {
  test_fail_closed_v11_hints();
  test_dormant_reclaim_bit_exact();
  test_yarn_swa_and_lfg_guardrails();
  test_monotonic_budget_and_foveated_speech();
  std::cout << "CORE_STACK_OPT_RUNTIME_TESTS_OK\n";
  return 0;
}
