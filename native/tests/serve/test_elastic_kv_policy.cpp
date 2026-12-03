// Pure CPU tests for zero-flag Arm3 elastic KV admission policy (3 RAM bands, --strict-dense, 2M ceiling, Repulsor OFF).
#include "ingine/elastic_kv_policy.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>

using namespace ingine::model;

namespace {

int g_checks = 0;

#define CHECK(cond)                                                                         \
  do {                                                                                      \
    ++g_checks;                                                                             \
    if (!(cond)) {                                                                          \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond);         \
      std::exit(1);                                                                         \
    }                                                                                       \
  } while (0)

}  // namespace

int main() {
  // 1. Repulsor MUST be strictly OFF by default.
  CHECK(kElasticKvRepulsorDefaultEnabled == false);
  CHECK(kElasticKvDefaultMaxCtx == 2097152);

  // 2. Zero-extra-VRAM sizing invariant: vram_max_tokens + elastic_prefill_chunk <= dense_max_ctx.
  for (int dctx : {4096, 8192, 16384, 32768, 65536, 262144}) {
    for (int chunk : {512, 1024, 2048, 3072}) {
      const int ec = elastic_prefill_chunk(dctx, chunk);
      const int vmax = elastic_vram_max_tokens(dctx, chunk);
      const int vtarget = elastic_vram_target_tokens(dctx, chunk);
      CHECK(ec >= 1 && ec <= chunk);
      CHECK(vmax + ec <= dctx);
      CHECK(vtarget >= 1344 && vtarget < vmax);
    }
  }

  // 3. Prompt fitting dense VRAM stays on stock dense path regardless of available host RAM.
  {
    const auto adm = evaluate_elastic_kv_admission(/*prompt_tokens=*/65535, /*dense_max_ctx=*/65536,
                                                   /*elastic_max_ctx=*/kElasticKvDefaultMaxCtx,
                                                   /*strict_dense=*/false, /*elastic_enabled=*/true,
                                                   /*available_host_ram_bytes=*/0, /*reserve_tokens=*/0);
    CHECK(adm.decision == ElasticKvDecision::AllowQuiet);
    CHECK(!adm.use_elastic);
    CHECK(adm.kv_mode == "dense");
    CHECK(adm.warning.empty());
    CHECK(adm.error.empty());
  }

  // 4. Spec reserve boundary: prompt_tokens + reserve == dense_max_ctx transitions to elastic.
  {
    const auto adm = evaluate_elastic_kv_admission(/*prompt_tokens=*/65528, /*dense_max_ctx=*/65536,
                                                   /*elastic_max_ctx=*/kElasticKvDefaultMaxCtx,
                                                   /*strict_dense=*/false, /*elastic_enabled=*/true,
                                                   /*available_host_ram_bytes=*/64ULL << 30, /*reserve_tokens=*/8);
    CHECK(adm.decision == ElasticKvDecision::AllowQuiet);
    CHECK(adm.use_elastic);
    CHECK(adm.kv_mode == "elastic-arm3");
    CHECK(adm.warning.empty());
  }

  // 5. Band 1 (<= 50% available host RAM): AllowQuiet, zero warning.
  {
    const std::uint64_t est = estimate_elastic_ram_bytes(1048576, 65536);
    const std::uint64_t avail_quiet = est * 2 + (1ULL << 20);  // < 50%
    const auto adm = evaluate_elastic_kv_admission(1048576, 65536, kElasticKvDefaultMaxCtx, false, true, avail_quiet);
    CHECK(adm.decision == ElasticKvDecision::AllowQuiet);
    CHECK(adm.use_elastic);
    CHECK(adm.kv_mode == "elastic-arm3");
    CHECK(adm.host_ram_fraction <= 0.50);
    CHECK(adm.warning.empty());
    CHECK(adm.error.empty());
  }

  // 6. Band 2 (> 50% and <= 80% available host RAM): AllowWarn with explicit warning.
  {
    const std::uint64_t est = estimate_elastic_ram_bytes(2097151, 65536);
    const std::uint64_t avail_warn = std::uint64_t(double(est) / 0.65);  // 65%
    const auto adm = evaluate_elastic_kv_admission(2097151, 65536, kElasticKvDefaultMaxCtx, false, true, avail_warn);
    CHECK(adm.decision == ElasticKvDecision::AllowWarn);
    CHECK(adm.use_elastic);
    CHECK(adm.kv_mode == "elastic-arm3");
    CHECK(adm.host_ram_fraction > 0.50 && adm.host_ram_fraction <= 0.80);
    CHECK(adm.warning.find(">50%") != std::string::npos);
    CHECK(adm.error.empty());
  }

  // 7. Band 3 (> 80% available host RAM): Refuse upfront before OOM.
  {
    const std::uint64_t est = estimate_elastic_ram_bytes(2097151, 65536);
    const std::uint64_t avail_oom = std::uint64_t(double(est) / 0.85);  // 85%
    const auto adm = evaluate_elastic_kv_admission(2097151, 65536, kElasticKvDefaultMaxCtx, false, true, avail_oom);
    CHECK(adm.decision == ElasticKvDecision::Refuse);
    CHECK(adm.use_elastic);
    CHECK(adm.kv_mode == "elastic-arm3");
    CHECK(adm.host_ram_fraction > 0.80);
    CHECK(adm.error.find("before OOM") != std::string::npos);
    CHECK(adm.error.find("--strict-dense") != std::string::npos);
  }

  // 8. Above 2M verified ceiling: Refuse upfront.
  {
    const auto adm =
        evaluate_elastic_kv_admission(kElasticKvDefaultMaxCtx, 65536, kElasticKvDefaultMaxCtx, false, true, 512ULL << 30);
    CHECK(adm.decision == ElasticKvDecision::Refuse);
    CHECK(adm.kv_mode == "elastic-arm3");
    CHECK(adm.error.find("2M ceiling") != std::string::npos);
  }

  // 9. --strict-dense opt-out: refuses > dense_max_ctx with kv_mode="dense".
  {
    const auto adm =
        evaluate_elastic_kv_admission(70000, 65536, kElasticKvDefaultMaxCtx, /*strict_dense=*/true,
                                      /*elastic_enabled=*/false, 512ULL << 30);
    CHECK(adm.decision == ElasticKvDecision::Refuse);
    CHECK(!adm.use_elastic);
    CHECK(adm.kv_mode == "dense");
    CHECK(adm.error.find("--strict-dense") != std::string::npos);
  }

  // 10. Fail-closed when available host RAM cannot be read (0 bytes).
  {
    const auto adm = evaluate_elastic_kv_admission(70000, 65536, kElasticKvDefaultMaxCtx, false, true, 0);
    CHECK(adm.decision == ElasticKvDecision::Refuse);
    CHECK(adm.error.find("before OOM") != std::string::npos);
  }

  // 11. Real-geometry low-memory admission & bounded compaction scratch test (65,536 dense ctx, 3,072 chunk, 65,536 prompt).
  //     Verifies peak streamed compaction scratch stays <= 64 MiB (BF16) / <= 32 MiB (FP8), is explicitly included
  //     in estimate_elastic_ram_bytes, and low-memory hosts at ~0.8-1.5 GiB available RAM cleanly hit Refuse / AllowWarn / AllowQuiet.
  {
    const std::uint64_t scratch_bf16 = elastic_kv_compaction_scratch_bytes(65536, 3072, /*kv_fp8=*/false);
    const std::uint64_t scratch_fp8 = elastic_kv_compaction_scratch_bytes(65536, 3072, /*kv_fp8=*/true);
    CHECK(scratch_bf16 <= (68ULL << 20));
    CHECK(scratch_fp8 <= (36ULL << 20));
    CHECK(scratch_bf16 >= kElasticKvMinCompactionScratchBytes);
    CHECK(scratch_fp8 >= kElasticKvMinCompactionScratchBytes);

    const std::uint64_t est = estimate_elastic_ram_bytes(65536, 65536, 3072, /*kv_fp8=*/false);
    const std::uint64_t overflow_only =
        std::uint64_t(65536 - elastic_vram_target_tokens(65536, 3072)) * kElasticKvParkedBytesPerToken;
    CHECK(est == overflow_only + scratch_bf16 + kElasticKvRuntimeOverheadBytes);

    // Tight low-RAM host (e.g. 1.0 GiB available) must Refuse upfront (>80% of 1.0 GiB).
    const auto adm_refuse = evaluate_elastic_kv_admission(65536, 65536, kElasticKvDefaultMaxCtx, false, true,
                                                          1024ULL << 20, /*reserve=*/0, /*prefill_chunk=*/3072);
    CHECK(adm_refuse.decision == ElasticKvDecision::Refuse);
    CHECK(adm_refuse.estimated_host_ram_bytes == est);
    CHECK(adm_refuse.host_ram_fraction > 0.80);

    // Mid low-RAM host (~1.5 GiB available -> ~60% of available) must AllowWarn.
    const auto adm_warn = evaluate_elastic_kv_admission(65536, 65536, kElasticKvDefaultMaxCtx, false, true,
                                                        1536ULL << 20, /*reserve=*/0, /*prefill_chunk=*/3072);
    CHECK(adm_warn.decision == ElasticKvDecision::AllowWarn);
    CHECK(adm_warn.estimated_host_ram_bytes == est);
    CHECK(adm_warn.host_ram_fraction > 0.50 && adm_warn.host_ram_fraction <= 0.80);

    // 2.0 GiB available (~45% of available) must AllowQuiet for short output (64 tok)...
    const auto adm_quiet = evaluate_elastic_kv_admission(65536, 65536, kElasticKvDefaultMaxCtx, false, true,
                                                         2048ULL << 20, /*reserve=*/0, /*prefill_chunk=*/3072,
                                                         /*max_new_tokens=*/64, /*kv_fp8=*/false);
    CHECK(adm_quiet.decision == ElasticKvDecision::AllowQuiet);
    CHECK(adm_quiet.admitted_max_new_tokens == 64);
    CHECK(adm_quiet.host_ram_fraction <= 0.50);
    // Runtime store + working set MUST stay strictly within the admitted <=80% budget.
    CHECK(adm_quiet.admitted_store_ram_bytes + elastic_kv_working_set_bytes(65536, 3072, false) <=
          std::uint64_t(double(2048ULL << 20) * kElasticKvRefuseRamFraction));

    // ...while on the EXACT SAME 2.0 GiB host, requesting 262,144 output tokens MUST Refuse upfront!
    const auto adm_long_out = evaluate_elastic_kv_admission(65536, 65536, kElasticKvDefaultMaxCtx, false, true,
                                                            2048ULL << 20, /*reserve=*/0, /*prefill_chunk=*/3072,
                                                            /*max_new_tokens=*/262144, /*kv_fp8=*/false);
    CHECK(adm_long_out.decision == ElasticKvDecision::Refuse);
    CHECK(adm_long_out.admitted_store_ram_bytes == 0);
    CHECK(adm_long_out.estimated_host_ram_bytes > (3ULL << 30));
    CHECK(adm_long_out.host_ram_fraction > 0.80);
    CHECK(adm_long_out.error.find("max output tokens") != std::string::npos);
  }

  // 12. Storage-geometry constants: Q4_0 payload (9216) + fine centroids (256) + conservative retained index/container bound.
  {
    CHECK(kElasticKvQ4PayloadBytesPerToken == 9216ULL);
    CHECK(kElasticKvCentroidBytesPerToken == 256ULL);
    CHECK(kElasticKvParkedBytesPerToken >= kElasticKvQ4PayloadBytesPerToken + kElasticKvCentroidBytesPerToken);
    CHECK(kElasticKvParkedBytesPerToken == 10240ULL);
  }

  // 13. Real cgroup2 hierarchy resolution: leaf limit, tighter ancestor slice limit, and exhausted limit (0 headroom
  //     stays 0 even with an explicit host RAM cap!).
  {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / ("ingine_cg2_test_" + std::to_string(int(getpid())));
    std::error_code ec;
    fs::remove_all(tmp, ec);
    const fs::path root = tmp / "cgroup";
    const fs::path slice = root / "user.slice" / "user-1000.slice";
    const fs::path leaf = slice / "app.slice" / "ingine.service";
    fs::create_directories(leaf);
    const fs::path proc_cg = tmp / "proc_self_cgroup";
    {
      std::ofstream f(proc_cg);
      f << "0::/user.slice/user-1000.slice/app.slice/ingine.service\n";
    }
    auto write_txt = [](const fs::path& p, const std::string& s) {
      std::ofstream f(p);
      f << s << "\n";
    };

    // Case A: root has NO memory.max (like real cgroup2 root on workstation), leaf sets 4 GiB max / 1 GiB cur -> 3 GiB.
    write_txt(leaf / "memory.max", std::to_string(4ULL << 30));
    write_txt(leaf / "memory.current", std::to_string(1ULL << 30));
    auto rem_leaf = detect_cgroup_available_ram_bytes_from(proc_cg.string(), root.string());
    CHECK(rem_leaf.has_value() && *rem_leaf == (3ULL << 30));
    CHECK(combine_host_and_cgroup_available_ram(64ULL << 30, rem_leaf, 0) == (3ULL << 30));

    // Case B: ancestor slice sets tighter limit (2 GiB max / 512 MiB cur -> 1.5 GiB < leaf 3 GiB) -> 1.5 GiB wins!
    write_txt(slice / "memory.max", std::to_string(2ULL << 30));
    write_txt(slice / "memory.current", std::to_string(512ULL << 20));
    auto rem_anc = detect_cgroup_available_ram_bytes_from(proc_cg.string(), root.string());
    CHECK(rem_anc.has_value() && *rem_anc == ((2ULL << 30) - (512ULL << 20)));
    CHECK(combine_host_and_cgroup_available_ram(64ULL << 30, rem_anc, 16ULL << 30) == ((2ULL << 30) - (512ULL << 20)));

    // Case C: ancestor limit exhausted (current >= max, 0 inactive_file -> 0 headroom) MUST stay 0 even with MemAvailable=64G and explicit cap=32G!
    write_txt(slice / "memory.current", std::to_string((2ULL << 30) + (4ULL << 20)));
    write_txt(slice / "memory.stat", "anon 2151677952\ninactive_file 0");
    auto rem_zero = detect_cgroup_available_ram_bytes_from(proc_cg.string(), root.string());
    CHECK(rem_zero.has_value() && *rem_zero == 0ULL);
    const std::uint64_t combined_zero = combine_host_and_cgroup_available_ram(64ULL << 30, rem_zero, 32ULL << 30);
    CHECK(combined_zero == 0ULL);
    const auto adm_zero = evaluate_elastic_kv_admission(65536, 65536, kElasticKvDefaultMaxCtx, false, true, combined_zero);
    CHECK(adm_zero.decision == ElasticKvDecision::Refuse);

    // Case D: reclaimable inactive_file page cache (e.g. after streaming model weights) is credited back to working set.
    write_txt(slice / "memory.max", "max");
    write_txt(leaf / "memory.max", std::to_string(5ULL << 30));
    write_txt(leaf / "memory.current", std::to_string(5ULL << 30));
    write_txt(leaf / "memory.stat", "anon 1073741824\ninactive_file 4294967296");
    auto rem_reclaim = detect_cgroup_available_ram_bytes_from(proc_cg.string(), root.string());
    CHECK(rem_reclaim.has_value() && *rem_reclaim == (4ULL << 30));

    fs::remove_all(tmp, ec);
  }

  // Elastic tuning (explicit active window, Tier-3 NVMe spill). A default ElasticKvTuning must leave every
  // tuned function equal to its untuned counterpart, so the flags-off path is unchanged.
  {
    const ElasticKvTuning off;
    for (int dctx : {4096, 8192, 16384, 32768, 65536, 262144}) {
      for (int chunk : {512, 1024, 2048, 3072}) {
        const ElasticKvWindow w = resolve_elastic_window(dctx, chunk, off);
        CHECK(w.vram_max_tokens == elastic_vram_max_tokens(dctx, chunk));
        CHECK(w.vram_target_tokens == elastic_vram_target_tokens(dctx, chunk));
        CHECK(validate_elastic_window_for_dense_ctx(dctx, chunk, off).empty());
        for (bool fp8 : {false, true}) {
          CHECK(elastic_kv_working_set_bytes(dctx, chunk, fp8, off) == elastic_kv_working_set_bytes(dctx, chunk, fp8));
          for (int prompt : {1000, 70000, 500000, 2000000}) {
            for (int max_new : {0, 4096}) {
              CHECK(estimate_elastic_parked_store_bytes(prompt, dctx, chunk, max_new, off) ==
                    estimate_elastic_parked_store_bytes(prompt, dctx, chunk, max_new));
              CHECK(estimate_elastic_ram_bytes(prompt, dctx, chunk, fp8, max_new, off) ==
                    estimate_elastic_ram_bytes(prompt, dctx, chunk, fp8, max_new));
              for (std::uint64_t avail : {0ULL, 4ULL << 30, 64ULL << 30, 512ULL << 30}) {
                const auto a = evaluate_elastic_kv_admission(prompt, dctx, kElasticKvDefaultMaxCtx, false, true, avail,
                                                             0, chunk, max_new, fp8);
                const auto b = evaluate_elastic_kv_admission(prompt, dctx, kElasticKvDefaultMaxCtx, false, true, avail,
                                                             0, chunk, max_new, fp8, off);
                CHECK(a.decision == b.decision && a.use_elastic == b.use_elastic && a.kv_mode == b.kv_mode);
                CHECK(a.admitted_max_new_tokens == b.admitted_max_new_tokens);
                CHECK(a.estimated_host_ram_bytes == b.estimated_host_ram_bytes);
                CHECK(a.admitted_store_ram_bytes == b.admitted_store_ram_bytes);
                CHECK(a.host_ram_fraction == b.host_ram_fraction);
                CHECK(a.warning == b.warning && a.error == b.error);
              }
            }
          }
        }
      }
    }
  }

  // Explicit active window: resolution and validation.
  {
    ElasticKvTuning t;
    t.vram_max_tokens = 8192;
    t.vram_target_tokens = 4096;
    const ElasticKvWindow w = resolve_elastic_window(65536, 2048, t);
    CHECK(w.vram_max_tokens == 8192 && w.vram_target_tokens == 4096);
    CHECK(validate_elastic_window_for_dense_ctx(65536, 2048, t).empty());

    ElasticKvTuning only_max;
    only_max.vram_max_tokens = 16384;
    const ElasticKvWindow w2 = resolve_elastic_window(65536, 3072, only_max);
    CHECK(w2.vram_max_tokens == 16384 && w2.vram_target_tokens == 8192);
    CHECK(validate_elastic_window_for_dense_ctx(65536, 3072, only_max).empty());

    ElasticKvTuning only_target;
    only_target.vram_target_tokens = 4096;
    const ElasticKvWindow w3 = resolve_elastic_window(65536, 3072, only_target);
    CHECK(w3.vram_max_tokens == elastic_vram_max_tokens(65536, 3072) && w3.vram_target_tokens == 4096);
    CHECK(validate_elastic_window_for_dense_ctx(65536, 3072, only_target).empty());

    // The window must fit the dense State: at most the derived maximum for --max-ctx.
    ElasticKvTuning too_big;
    too_big.vram_max_tokens = 65536;
    too_big.vram_target_tokens = 32768;
    const std::string e_big = validate_elastic_window_for_dense_ctx(65536, 2048, too_big);
    CHECK(e_big.find("--vram-max-tokens 65536 exceeds") != std::string::npos);
    CHECK(e_big.find("--max-ctx 65536") != std::string::npos);
    ElasticKvTuning at_limit;
    at_limit.vram_max_tokens = elastic_vram_max_tokens(65536, 2048);
    CHECK(validate_elastic_window_for_dense_ctx(65536, 2048, at_limit).empty());

    // target < max with room for one micro-page, and sane minimums.
    CHECK(validate_elastic_window_values(true, 8192, true, 8192).find("below --vram-max-tokens") != std::string::npos);
    CHECK(validate_elastic_window_values(true, 8192, true, 8000).find("below --vram-max-tokens") != std::string::npos);
    CHECK(validate_elastic_window_values(true, 8192, true, 7936).empty());
    CHECK(validate_elastic_window_values(true, 8192, true, 9000).find("below --vram-max-tokens") != std::string::npos);
    CHECK(validate_elastic_window_values(true, 1024, false, 0).find("--vram-max-tokens must be >= 1600") !=
          std::string::npos);
    CHECK(validate_elastic_window_values(true, 0, false, 0).find("--vram-max-tokens must be >=") != std::string::npos);
    CHECK(validate_elastic_window_values(true, -5, false, 0).find("--vram-max-tokens must be >=") != std::string::npos);
    CHECK(validate_elastic_window_values(false, 0, true, 1000).find("--vram-target-tokens must be >= 1344") !=
          std::string::npos);
    CHECK(validate_elastic_window_values(false, 0, true, 1344).empty());
    CHECK(validate_elastic_window_values(true, 1600, true, 1344).empty());
    CHECK(validate_elastic_window_values(false, 0, false, 0).empty());
    ElasticKvTuning neg;
    neg.vram_target_tokens = -1;
    CHECK(!validate_elastic_window_for_dense_ctx(65536, 3072, neg).empty());
    // A lone target at or above the derived maximum is rejected.
    ElasticKvTuning lone_target_high;
    lone_target_high.vram_target_tokens = elastic_vram_max_tokens(65536, 3072);
    CHECK(validate_elastic_window_for_dense_ctx(65536, 3072, lone_target_high).find("below the active window maximum") !=
          std::string::npos);

    // A smaller target parks more tokens, so the host-RAM estimate grows with it.
    const std::uint64_t est_default = estimate_elastic_parked_store_bytes(1000000, 65536, 2048, 0, ElasticKvTuning{});
    const std::uint64_t est_small = estimate_elastic_parked_store_bytes(1000000, 65536, 2048, 0, t);
    CHECK(est_small > est_default);
    CHECK(est_small == std::uint64_t(1000000 - 4096) * kElasticKvParkedBytesPerToken);
    CHECK(elastic_kv_working_set_bytes(65536, 2048, false, t) <= elastic_kv_working_set_bytes(65536, 2048, false));
  }

  // Tier-3 spill flag pairing and spill-aware host-RAM estimate under the unchanged 3 bands.
  {
    CHECK(validate_elastic_spill_flags("", false, 0).empty());
    CHECK(validate_elastic_spill_flags("/x/spill.bin", true, 14).empty());
    CHECK(validate_elastic_spill_flags("/x/spill.bin", true, 0).empty());
    CHECK(validate_elastic_spill_flags("", true, 14) == "--ram-q4-cap-gib requires --nvme-spill-file");
    CHECK(validate_elastic_spill_flags("/x/spill.bin", false, 0).find("--nvme-spill-file requires --ram-q4-cap-gib") !=
          std::string::npos);
    CHECK(validate_elastic_spill_flags("/x/spill.bin", true, -1).find("--ram-q4-cap-gib must be between") !=
          std::string::npos);

    ElasticKvTuning spill;
    spill.nvme_spill = true;
    spill.ram_q4_cap_bytes = 2ULL << 30;
    const int dctx = 65536, chunk = 3072, prompt = 2000000;
    const int target = elastic_vram_target_tokens(dctx, chunk);
    const std::uint64_t overflow = std::uint64_t(prompt - target);
    const std::uint64_t est_ram_only = estimate_elastic_parked_store_bytes(prompt, dctx, chunk, 0);
    const std::uint64_t est_spill = estimate_elastic_parked_store_bytes(prompt, dctx, chunk, 0, spill);
    CHECK(est_ram_only == overflow * kElasticKvParkedBytesPerToken);
    CHECK(est_spill == (2ULL << 30) + overflow * (kElasticKvCentroidBytesPerToken + kElasticKvIndexMetaBytesPerToken +
                                                  kElasticKvSpillExtentBytesPerToken));
    CHECK(est_spill < est_ram_only);
    // Payload below the Q4 cap never spills, so only the extent index is added.
    ElasticKvTuning big_cap = spill;
    big_cap.ram_q4_cap_bytes = 1ULL << 40;
    CHECK(estimate_elastic_parked_store_bytes(prompt, dctx, chunk, 0, big_cap) ==
          est_ram_only + overflow * kElasticKvSpillExtentBytesPerToken);

    // Same prompt, same 16 GiB of available host RAM: refused without spill, admitted quietly with it.
    const std::uint64_t avail = 16ULL << 30;
    const auto adm_ram = evaluate_elastic_kv_admission(prompt, dctx, kElasticKvDefaultMaxCtx, false, true, avail, 0,
                                                       chunk, 0, false);
    const auto adm_spill = evaluate_elastic_kv_admission(prompt, dctx, kElasticKvDefaultMaxCtx, false, true, avail, 0,
                                                         chunk, 0, false, spill);
    CHECK(adm_ram.decision == ElasticKvDecision::Refuse);
    CHECK(adm_spill.decision == ElasticKvDecision::AllowQuiet && adm_spill.use_elastic);
    CHECK(adm_spill.host_ram_fraction <= kElasticKvQuietRamFraction);
    CHECK(adm_spill.estimated_host_ram_bytes == est_spill + elastic_kv_working_set_bytes(dctx, chunk, false));
    // The store cap handed to DeepMetalRamStore is still 80% of available RAM minus the working set.
    CHECK(adm_spill.admitted_store_ram_bytes ==
          std::uint64_t(double(avail) * kElasticKvRefuseRamFraction) - elastic_kv_working_set_bytes(dctx, chunk, false));
    CHECK(adm_spill.admitted_store_ram_bytes >= est_spill);
    // Warn and refuse bands still apply to the RAM-resident estimate with spill on.
    const std::uint64_t est_total = adm_spill.estimated_host_ram_bytes;
    const auto adm_warn = evaluate_elastic_kv_admission(prompt, dctx, kElasticKvDefaultMaxCtx, false, true,
                                                        std::uint64_t(double(est_total) / 0.65), 0, chunk, 0, false, spill);
    CHECK(adm_warn.decision == ElasticKvDecision::AllowWarn && !adm_warn.warning.empty());
    const auto adm_refuse = evaluate_elastic_kv_admission(prompt, dctx, kElasticKvDefaultMaxCtx, false, true,
                                                          std::uint64_t(double(est_total) / 0.90), 0, chunk, 0, false, spill);
    CHECK(adm_refuse.decision == ElasticKvDecision::Refuse && adm_refuse.admitted_store_ram_bytes == 0);
    const auto adm_zero_ram = evaluate_elastic_kv_admission(prompt, dctx, kElasticKvDefaultMaxCtx, false, true, 0, 0,
                                                            chunk, 0, false, spill);
    CHECK(adm_zero_ram.decision == ElasticKvDecision::Refuse);
    // Spill never widens the context ceiling or overrides --strict-dense.
    CHECK(evaluate_elastic_kv_admission(kElasticKvDefaultMaxCtx, dctx, kElasticKvDefaultMaxCtx, false, true,
                                        1ULL << 40, 0, chunk, 0, false, spill).decision == ElasticKvDecision::Refuse);
    CHECK(evaluate_elastic_kv_admission(70000, dctx, kElasticKvDefaultMaxCtx, true, false, 1ULL << 40, 0, chunk, 0,
                                        false, spill).decision == ElasticKvDecision::Refuse);
  }

  // Elastic query-tail window default (#1580: q_tail == 24) and CLI / env overrides.
  {
    CHECK(kElasticKvDefaultQueryTailTokens == 24);
    for (int prompt_len : {4096, 12500, 65536, 131072, 262144, 2097152}) {
      CHECK(resolve_elastic_q_tail_tokens(0, prompt_len, 3072, nullptr) == 24);
      CHECK(resolve_elastic_q_tail_tokens(0, prompt_len, 3072, "") == 24);
    }
    // Explicit CLI/RuntimeOptions value takes precedence over env override; clamps to [1, min(256, chunk, prompt-1)].
    CHECK(resolve_elastic_q_tail_tokens(64, 65536, 3072, "128") == 64);
    CHECK(resolve_elastic_q_tail_tokens(512, 65536, 3072, nullptr) == 256);
    CHECK(resolve_elastic_q_tail_tokens(128, 65536, 64, nullptr) == 64);
    CHECK(resolve_elastic_q_tail_tokens(0, 10, 3072, nullptr) == 9);
    CHECK(resolve_elastic_q_tail_tokens(0, 1, 3072, nullptr) == 0);
    // Env override INGINE_ELASTIC_Q_TAIL works cleanly and ignores malformed/non-positive values.
    CHECK(resolve_elastic_q_tail_tokens(0, 65536, 3072, "48") == 48);
    CHECK(resolve_elastic_q_tail_tokens(0, 65536, 3072, "256") == 256);
    CHECK(resolve_elastic_q_tail_tokens(0, 65536, 3072, "999") == 256);
    CHECK(resolve_elastic_q_tail_tokens(0, 65536, 3072, "0") == 24);
    CHECK(resolve_elastic_q_tail_tokens(0, 65536, 3072, "-5") == 24);
    CHECK(resolve_elastic_q_tail_tokens(0, 65536, 3072, "abc") == 24);
    // Validation bounds for --elastic-q-tail.
    CHECK(validate_elastic_q_tail_tokens(false, 0).empty());
    CHECK(validate_elastic_q_tail_tokens(true, 1).empty());
    CHECK(validate_elastic_q_tail_tokens(true, 24).empty());
    CHECK(validate_elastic_q_tail_tokens(true, 256).empty());
    CHECK(!validate_elastic_q_tail_tokens(true, 0).empty());
    CHECK(!validate_elastic_q_tail_tokens(true, -1).empty());
    CHECK(!validate_elastic_q_tail_tokens(true, 257).empty());

    // Adaptive query-tail boundary detection: keeps short 1-sentence queries at 24, expands multi-record
    // paragraph / single-line / multi-turn user queries up to 256, and respects explicit overrides.
    {
      // Short question after \n\n (12 content tokens + 4 trailing turn tags = 16 <= 24) stays at 24.
      std::vector<std::int32_t> short_q(400, 1000);
      short_q[383] = kInklingDoubleNewlineTokenId;
      for (int i = 396; i < 400; ++i) short_q[std::size_t(i)] = kInklingSpecialTokenMinId + (i - 396);
      CHECK(resolve_adaptive_elastic_q_tail_tokens(short_q, 0, 3072, nullptr) == 24);

      // Multi-record question block after \n\n (78 content tokens + 4 turn tags = 82) expands to 82.
      std::vector<std::int32_t> multi_q(400, 1000);
      multi_q[317] = kInklingDoubleNewlineTokenId;
      for (int i = 396; i < 400; ++i) multi_q[std::size_t(i)] = kInklingSpecialTokenMinId + (i - 396);
      CHECK(resolve_adaptive_elastic_q_tail_tokens(multi_q, 0, 3072, nullptr) == 82);
      // Explicit CLI / env overrides always take precedence over adaptive expansion.
      CHECK(resolve_adaptive_elastic_q_tail_tokens(multi_q, 32, 3072, nullptr) == 32);
      CHECK(resolve_adaptive_elastic_q_tail_tokens(multi_q, 0, 3072, "40") == 40);

      // Multi-turn chat: <|message_user|> within last 256 tokens captures the full user turn.
      std::vector<std::int32_t> turn_q(400, 1000);
      turn_q[280] = kInklingMessageUserTokenId;
      turn_q[350] = kInklingDoubleNewlineTokenId;
      for (int i = 396; i < 400; ++i) turn_q[std::size_t(i)] = kInklingSpecialTokenMinId + (i - 396);
      CHECK(resolve_adaptive_elastic_q_tail_tokens(turn_q, 0, 3072, nullptr) == 120);

      // Single-newline long trailing question line (no \n\n inside last 256 tokens) expands to the line start.
      std::vector<std::int32_t> line_q(400, 1000);
      line_q[339] = kInklingNewlineTokenId;
      for (int i = 396; i < 400; ++i) line_q[std::size_t(i)] = kInklingSpecialTokenMinId + (i - 396);
      CHECK(resolve_adaptive_elastic_q_tail_tokens(line_q, 0, 3072, nullptr) == 60);
    }
  }

  // Elastic v3 serving retrieval config: neutral flat defaults, --elastic-v3-preset (10M 24/24 Phase-B),
  // explicit field overrides, and range/NaN/negative validation.
  {
    ElasticRetrievalConfig def_cfg;
    CHECK(!def_cfg.any_set());
    CHECK(validate_elastic_retrieval_config(def_cfg).empty());
    const auto r_def = resolve_elastic_retrieval_config(def_cfg);
    CHECK(!r_def.rare_idf_selectivity);
    CHECK(r_def.idf_df_power == 0.0);
    CHECK(r_def.min_idf_ratio == 0.0);
    CHECK(!r_def.two_hop_bridge);
    CHECK(r_def.two_hop_pass1_k == 0);
    CHECK(r_def.continuation_halo_pages == 0);
    CHECK(r_def.max_rehydrate_pages == 0);
    CHECK(r_def.rehydrate_top_k == kElasticDefaultRehydrateTopK);

    ElasticRetrievalConfig preset_cfg;
    preset_cfg.v3_preset = true;
    CHECK(preset_cfg.any_set());
    CHECK(validate_elastic_retrieval_config(preset_cfg).empty());
    const auto r_pre = resolve_elastic_retrieval_config(preset_cfg);
    CHECK(r_pre.rare_idf_selectivity);
    CHECK(r_pre.idf_df_power == 1.0);
    CHECK(r_pre.min_idf_ratio == 0.45);
    CHECK(r_pre.two_hop_bridge);
    CHECK(r_pre.two_hop_pass1_k == 3);
    CHECK(r_pre.continuation_halo_pages == 1);
    CHECK(r_pre.max_rehydrate_pages == 8);
    CHECK(r_pre.rehydrate_top_k == 4);

    // Explicit overrides win over --elastic-v3-preset.
    ElasticRetrievalConfig ov = preset_cfg;
    ov.idf_df_power = 0.5;
    ov.continuation_halo_pages = 0;
    ov.rehydrate_top_k = 6;
    CHECK(validate_elastic_retrieval_config(ov).empty());
    const auto r_ov = resolve_elastic_retrieval_config(ov);
    CHECK(r_ov.idf_df_power == 0.5);
    CHECK(r_ov.continuation_halo_pages == 0);
    CHECK(r_ov.rehydrate_top_k == 6);
    CHECK(r_ov.min_idf_ratio == 0.45);
    CHECK(r_ov.two_hop_bridge);

    // Invalid bounds rejected.
    {
      ElasticRetrievalConfig bad;
      bad.idf_df_power = -0.1;
      CHECK(!validate_elastic_retrieval_config(bad).empty());
    }
    {
      ElasticRetrievalConfig bad;
      bad.idf_df_power = 4.5;
      CHECK(!validate_elastic_retrieval_config(bad).empty());
    }
    {
      ElasticRetrievalConfig bad;
      bad.min_idf_ratio = 1.5;
      CHECK(!validate_elastic_retrieval_config(bad).empty());
    }
    {
      ElasticRetrievalConfig bad;
      bad.continuation_halo_pages = -1;
      CHECK(!validate_elastic_retrieval_config(bad).empty());
    }
    {
      ElasticRetrievalConfig bad;
      bad.continuation_halo_pages = 9;
      CHECK(!validate_elastic_retrieval_config(bad).empty());
    }
    {
      ElasticRetrievalConfig bad;
      bad.rehydrate_top_k = 0;
      CHECK(!validate_elastic_retrieval_config(bad).empty());
    }
    // max_rehydrate_pages > 0 must be >= effective rehydrate_top_k (0 means auto).
    {
      ElasticRetrievalConfig bad;
      bad.max_rehydrate_pages = 2;
      bad.rehydrate_top_k = 8;
      CHECK(!validate_elastic_retrieval_config(bad).empty());
    }
    {
      ElasticRetrievalConfig bad;
      bad.v3_preset = true;
      bad.max_rehydrate_pages = 2;  // preset rehydrate_top_k=4
      CHECK(!validate_elastic_retrieval_config(bad).empty());
    }
    {
      ElasticRetrievalConfig bad;
      bad.max_rehydrate_pages = 2;  // default rehydrate_top_k=8
      CHECK(!validate_elastic_retrieval_config(bad).empty());
    }
    {
      ElasticRetrievalConfig bad;
      bad.v3_preset = true;
      bad.rehydrate_top_k = 10;  // preset max_rehydrate_pages=8
      CHECK(!validate_elastic_retrieval_config(bad).empty());
    }
    {
      ElasticRetrievalConfig ok_auto;
      ok_auto.v3_preset = true;
      ok_auto.max_rehydrate_pages = 0;
      CHECK(validate_elastic_retrieval_config(ok_auto).empty());
    }
    {
      ElasticRetrievalConfig ok_eq;
      ok_eq.v3_preset = true;
      ok_eq.max_rehydrate_pages = 4;
      CHECK(validate_elastic_retrieval_config(ok_eq).empty());
    }
    {
      ElasticRetrievalConfig ok_pair;
      ok_pair.max_rehydrate_pages = 2;
      ok_pair.rehydrate_top_k = 2;
      CHECK(validate_elastic_retrieval_config(ok_pair).empty());
    }
  }

#if defined(__linux__)
  CHECK(detect_available_host_ram_bytes() > 0);
#endif

  std::printf("PASS serve_elastic_kv_policy (%d checks)\n", g_checks);
  return 0;
}
