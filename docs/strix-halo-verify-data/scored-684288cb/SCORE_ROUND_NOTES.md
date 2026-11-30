# RUN_NOTES — atlas-ingine `feat/hip-full-port` re-verification on Strix Halo

**Machine:** solomon — AMD Ryzen AI MAX+ 395 (gfx1151), 124 GiB unified RAM, CachyOS, kernel 7.3.1-1-cachyos
**ROCm/HIP:** rocm-hip-sdk 7.2.4 (hipcc HIP 7.16.0), cmake 4.5.1, ninja 1.13.2
**Commit tested:** `684288cb863b3544d7ad3370b0033bfbb5ec468b` (= branch tip, "fix PR #24 CTest/harness failures and add native RDNA 3 WMMA")
**Model pack:** satellitedown/Inkling-2-Mini-abliterated-ingine → `~/models/Inkling-2-Mini-ingine`, symlinked at `native/models/Inkling-2-Mini`
**Dates:** CTest 2026-11-26 (native build, full clean run); bench + determinism retests 2026-11-29
**GPU exclusivity:** confirmed — no resident model servers during any measurement (halogen container stopped).

## 1. CTest before/after vs previous SHA (`2a1fa4f`, PR #24 round)

| Previous failure (2a1fa4f) | Status at 684288cb |
|---|---|
| batch_parity | FIXED |
| core_baremetal_cuda | FIXED |
| prefill_moe | FIXED (but see kernels_moe below — exl3 M=1 checks in the reworked MoE test now fail) |
| core_baremetal_cpu | STILL FAILING (identical signature) |
| — | NEW: kernels_moe (2/60 checks) |
| — | NEW: model_reuse (sampled checkpoint restore) |
| — | NEW: model_parity_generate (orig_* goldens only — **environment gap, not a code regression**, see §2.4) |
| — | NEW: spec_conditional_fallback (hook-state leak) |

Totals: 2a1fa4f = 54 passed / 6 failed / 5 skipped (summary counter says 6; four distinct `***Failed` test names in `strix_halo_report.json` — flagging the count mismatch). 684288cb = **56 passed / 5 failed / 5 skipped**, zero-CUDA linkage clean.

**All 5 failures are fully deterministic** — `retest_run.log` reproduces identical failure lines and identical worst-error indices (kernels_moe `at 623` / `at 659`) minutes after the original run.

## 2. Root causes per failure

### 2.1 core_baremetal_cpu — `test_baremetal_cpu.cpp:219: dbuf.hugepage_advised() == hp_env`
The CPU-backend `DeviceBuffer` (compiled in under `#if !INGINE_BACKEND_CUDA`) reports a `hugepage_advised()` state inconsistent with the ambient THP setting. Demonstrated environment-independent: fails identically with `/sys/kernel/mm/transparent_hugepage/enabled` set to `always` AND `never` (host-buffer checks pass in both states; only DeviceBuffer/DeviceArena mismatch).
Additionally: the test's documented opt-out **`INGINE_DISABLE_HUGEPAGES=1` crashes on the HIP build** (SIGABRT, rc=134) with an AMDGPU memory-access fault attributed to `ingine::kernels::hip_dense::decode_q4_0_hip_kernel` — the opt-out path is more broken than the check. Suggested maintainer fix: either make CPU DeviceBuffer track `hugepages_enabled()` or exclude the block when the HIP backend owns allocation.

### 2.2 kernels_moe — 2 of 60 checks
`moe_down exl3_2 M=1 expert sum` (worst err/tol 0.382 at idx 623) and `moe_down exl3_3 M=1` (0.545 at idx 659). `out-of-tol=0` on both; failure is in the off-rounding budget (0.1975 / 0.1532). Only M=1 exl3 fails; nvfp4/mxfp8/atlas2/atlas3 and exl3 M=3/M=8 all pass. Suggests a rounding/accumulation-order difference in the HIP `moe_down` exl3 single-token path. Borderline margin-level, but deterministic.

### 2.3 model_reuse — sampled checkpoint restore diverges
Greedy checkpoint-restore checks pass (G=200 and G=1300). The two **sampled** variants (temperature=1, `seed=5` — deterministic by design) fail: restore path does not reproduce the RNG/sampling state of the strict-prefix path under spec. Points at RNG state missing from checkpoint serialization, not flakiness (deterministic re-repro).

### 2.4 model_parity_generate — missing *original* model pack (environment)
All 8 `abl_*` golden cases pass 33/33 greedy tokens. The `orig_kv16_chat` case matches only 5/33 because the manifest's orig cases require the non-abliterated weights at the maintainer-local `model_dir: /mnt/data/inkling/hf`; the public HF repo (`satellitedown/Inkling-2-Mini-ingine`) returns 401 (gated). **Not assessable externally** — need access to the orig pack or drop orig cases from the external suite.

### 2.5 spec_conditional_fallback — `unhooked decode after hooked request restores baseline on eager path`
On the eager speculative path (device lacks conditional SWITCH — correctly detected), persona-hook state persists into the following unhooked request: output baseline is not reset after the hooked decode. Hook install/clear asymmetry in the eager path.

## 3. Bench + scorecard (`strix_results/SCORE.md`)

Verdict: **FAIL_STRIX_HALO_FLOOR**. Key measured numbers (full harness `bench` subcommand, exit 0, all runs completed):

- Decode (code/prose/edit/tool/multilang): **28.4–28.5 tok/s** vs owner floors 67–121 → all FAIL. Uniform across workloads → bandwidth/engine throughput, not a workload pathology. ~3.5× deficit; this also drives the Agent-Turn and Cold-run failures.
- Warm agent turns: cache hit ratio 0.9985–0.9995 across 32K/64K/96K (prefix caching works); agent TTFT 0.45 s PASSes the <1.2 s floor.
- Cold load + 34K request: 46.5 s vs <19 s floor (server ready alone was 10.3 s; remainder is ~1000 tok/s prefill).
- **Prefill 8K/32K/131K "PASS" values are a harness bug — do not bank them.** Reported 3.3–5.7M tok/s with ttft 2.5–23 ms while `usage` claims `cached_tokens: 0` — physically impossible. The dedicated cold-prefill requests hit warm KV/render cache accumulated by earlier requests in the same serve session (identical synthetic vocabulary + same-serve ordering), and the harness stamps an early SSE delta chunk as "first token". Ground truth from the same run's cold agent primes: **1007 tok/s @32K, 848 @65K, 724 @96K** — i.e. the 1796–1983 tok/s prefill floors are **not met**. Server-side logs corroborate real uncached prefill: 102,418 tokens in 115.7 s; 512,018 tokens in 1502.9 s.

## 4. Caveats / provenance

- `hardware_verified=False` + model SHA unverified in the scorecard: standalone `bench` was run without `--selected-device-arch/--selected-backend` (the `all` flow injects them into the report); preflight independently confirms gfx1151 + HIP. Cosmetic.
- Git HEAD marked dirty only due to untracked harness outputs (`strix_results*/`, `build_test.json`); sources untouched.
- `native/build-hip-gfx1151/Testing/Temporary/` captures the 11-29 determinism retests, not the 11-26 full run (ctest overwrites LastTest.log per run); the 11-26 per-test failure evidence survives in `retest_run.log` (identical signatures), `build_test.json`, and `strix_results_684288cb/strix_halo_report.json`.
- `bench_full.log` is empty by design (harness writes progress to the JSON).

## 5. Artifacts in this folder

| File | Content |
|---|---|
| `strix_halo_report_with_bench.json` | merged preflight + build_test(684288cb) + bench |
| `SCORE.md` | official harness `score` scorecard table |
| `bench_harness_full.json` | raw `strix_halo_verify.py bench` output (exit 0, all lengths) |
| `determinism_retest.log` | determinism retests (kernels_moe, model_reuse, spec_conditional_fallback), full failure output |
| `scripts/run_bench.sh`, `scripts/retest_after_bench.sh` | exact invocations |
| `SCORE_ROUND_NOTES.md` | this file |

Prior-round artifacts (previous-SHA report, retest CTest dumps, standalone perf delta) remain in `../` as before.
