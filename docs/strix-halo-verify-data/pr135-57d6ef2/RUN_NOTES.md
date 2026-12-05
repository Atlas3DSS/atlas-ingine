# RUN_NOTES — atlas-ingine PR #135 (`feat/hip-strix-main-parity-part2` @ `57d6ef2`) verification on Strix Halo

**Machine:** solomon — AMD Ryzen AI MAX+ 395 (gfx1151), 124 GiB unified RAM, CachyOS, kernel 7.3.1-1-cachyos
**ROCm/HIP:** rocm-hip-sdk 7.2.4 (hipcc HIP 7.16.0), cmake 4.5.1, ninja 1.13.2 (unchanged from the Nov-26/#24 round)
**Commit tested:** `57d6ef2a8807` (PR #135 head = base `main` `4fbb90c` + HIP rebase) **plus 4 local portability commits** required to compile at all — see §5 and `pr135-local-fixes.patch`
**Model pack:** satellitedown/Inkling-2-Mini-abliterated-ingine → `~/models/Inkling-2-Mini-ingine`
**Date:** 2026-12-02
**GPU exclusivity:** halogen container stopped for every measured run (bench, CTest, standalone retests); restored after.
**Determinism:** every failure below reproduced identically in **two to three** independent runs (full suite ran twice with corrected env + targeted retests).

## 1. Headline

- **Full-parity harness (`tools/run_strix_full_parity.py`): 8/8 gates PASS** — preflight, runtime identity (`backend=hip arch=gfx1151`), plain+spec bench with **floor-refusal guard verified working**, `ignore_eos`, Anthropic `/v1/messages` prefix cache (1303/1316 cache reads), 64K elastic `q_tail=24` needle recall, SHA256SUMS manifest.
- **Full CTest with `INGINE_TEST_MODEL_DIR` configured: 113 pass / 10 fail / 0 skipped of 123.**
- **The two acknowledged engine defects from the #24 round are NOT fixed** — `model_reuse` and `spec_conditional_fallback` fail with byte-identical signatures to `684288cb`. The RDNA3/3.5 L2-coherency work (§1 of the PR body) does not address either observed symptom on this box.
- 3 of the prior 5 issues **are fixed**: `core_baremetal_cpu`, `kernels_moe` exl3 M=1, `orig_*` gated skip.
- The main-rebase grew the suite 66 → 123 tests; **7 of the 10 failures are in tests that never previously executed under HIP** (§3).

## 2. Prior-5 before/after (from the #24 round @ `684288cb`)

| Prior failure | Status at `57d6ef2` |
|---|---|
| `core_baremetal_cpu` (hugepage `dbuf` check) | **FIXED** — `INGINE_BACKEND_CPU` guard from `main` |
| `kernels_moe` (exl3 M=1 off-rounding) | **FIXED** — packed `__hadd2` `decode_mcg_pair_f2()` matches CPU reference; clean in 3 runs |
| `model_parity_generate` (`orig_*` goldens) | **FIXED (as designed)** — `SKIP orig_* (gated original pack absent)` now emitted; abl golden cases pass |
| `model_reuse` (sampled checkpoint restore) | **STILL FAILING** — same signature: greedy restore passes (G=200, G=1300), both **sampled** restore checks fail. Reproduced 3× (454 s full runs twice). |
| `spec_conditional_fallback` (hook-state leak) | **STILL FAILING** — identical single failure: `unhooked decode after hooked request restores baseline on eager path`. Reproduced 3×. |

## 3. The 10 clean-suite failures, classified

### Vendor-acknowledged, unfixed
1. `model_reuse` — see §2.
2. `spec_conditional_fallback` — see §2.

### New under HIP (main-rebase tests executing for the first time)
3. `batch_gguf_mixed` — mixed-format MoE oracle (`moe_decode_v70`/`wgemm`): `mixed(6→7) T=1 up` max rel err **7.61**; `mixed(0→6) T=1 down` rel err **799** (err 85511 vs tol 107). Fails identically in all 3 runs. Genuine kernel-path defect for mixed `w13/w2` formats on HIP.
4. `hal_exl3_moe_parity` — **SIGABRT** after all PortableFallback cases pass: `terminate called … exl3_moe_up_direct: unsupported on HIP backend`. Either port the direct path or skip-guard the test; a hard abort in the suite is noise that masks signal.
5. `kernels_loopcd` — `head_loopcd bf16 V=200058 M=2 omega_max=0.50 graph=0`: `weak_bit_diffs=118`; all M=1 configs pass. M>1 loopcd path mismatch.
6. `prefill_attention` — two parts: (a) `split_k s=4 dispatches=1 vs_s1` fails with **all outputs differing, rms=-nan** for bf16/fp8/q4 — HIP-specific (the V100 regression in the PR body does not show this); (b) `ring_gather` invalid-sentinel-row mismatches — matches the *pre-existing* `main` failure you reproduced on V100. (a) is new.
7. `batch_spec_parity` — 137 failed checks, all `test_batch_spec_parity.cpp:756`: `step_trs[i].draft_conf[g] == step_trs[i % 4].draft_conf[g]` — **draft-confidence is not batch-size-invariant** on the HIP spec path (Phase A exactness vs plain: 100%). Same root-cause family as `model_reuse` sampled drift is plausible.
8. `model_gpu_tau_fp64` — `TAU_SWITCH_EFFECT`: fp32 and fp64 tau produce **identical logits at pos 4096/8192/2^20** — the opt-in `tau_fp64` switch appears inert on the HIP generator path (test asserts off != on). Likely the switch isn't wired through the HIP attn prep.
9. `model_small_card_888_gate1` — Suite 2b: `--loop-bf16` reclaims **36.79 MiB** measured vs ≥75 MiB floor documented as "81 MiB exact + CUDA page rounding". Token-exactness sub-check PASSED. Likely a CUDA allocator-page-rounding assumption that doesn't hold on the Strix unified pool — please triage whether the check should be backend-aware.

### Harness/test wiring
10. `batch_prefix_parity` — fails in **0.03 s** with `pass model_dir or set INGINE_MODEL_DIR` even with `INGINE_TEST_MODEL_DIR` correctly configured in the CMake cache; **passes standalone** with the identical env value exported (`BPP_EXIT=0`), and sibling `batch_parity`/`batch_spec_parity` clearly receive the model dir in the same ctest invocation. Investigate why this test's env doesn't land under ctest.

## 4. Bench (Inkling-2-Mini, exclusive GPU, standalone harness bench)

- Plain decode **28.4 tok/s** (all workloads) — matches the `684288cb` baseline: no regression from the rebase.
- `--spec` decode (first HIP measurement ever): tool **50.5** tok/s (1.76×), code/multilang **37.9** (1.34×), prose 31.9, edit 33.6.
- Cold prefill: 1124 @8K / 1020 @32K / 630 @131K tok/s — consistent with the corrected figures in your #24 triage comment.
- Floor refusal: harness now correctly refuses floor-scoring against a non-pinned model (`floor_refusal_verified=True`) — #134 guard works.

## 5. Build needed 4 portability fixes your audit missed (`pr135-local-fixes.patch`)

`tools/audit_hip_portability.py` reports 0 violations, but the preset `hip-strix-dev` build fails until:
1. `gemv.cu:844` — `__trap()` (CUDA-only) → `__builtin_trap()` under HIP.
2. `gemv.cu:940-941` — `__ldg(const hip_bfloat16*)` has no HIP overload → plain load under HIP.
3. `log_scale_tau.h` — `INGINE_TAU_HD` guarded by `#ifdef __CUDACC__` only; hipcc defines `__HIPCC__`, so the `__host__ __device__` markers silently dropped and device callers failed to compile/link. Suggest the audit flag single-compiler-only macro guards around `__host__ __device__` definitions.
4. `src/model/CMakeLists.txt` — under HIP, `ingine_model` does not link `ingine_qwen38_cpu` (only transitively pulled via `ingine_qwen38_cuda` on CUDA) → `model_dflash2_e2e` link failure: undefined `validate_qwen38_runtime_options`.

None of the four touch GPU kernel semantics (dead branch, load hint, qualifier macro, link target).

## 6. Caveats / provenance

- `hardware_verified=True`: bench ran standalone but with `--selected-backend HIP --selected-device-arch gfx1151`.
- Two earlier ctest passes in `logs/` predate the model-dir symlink and contain env-induced failures; the authoritative full result is `ctest135c_*` (configured `-DINGINE_TEST_MODEL_DIR=/home/gpayton/models/Inkling-2-Mini-ingine`).
- Parity run reports `Git HEAD 119fd2c (dirty=False)` — that is your `57d6ef2` + `pr135-local-fixes.patch` as two commits.
- halogen/`flash_serve` container (resident inference on this box) stopped during every measurement; a concurrent standalone `batch_prefix_parity` attempt OOM'd (`hipErrorOutOfMemory`) exactly as the unified-memory contention predicts — do not benchmark without draining the pool.

## 7. Artifacts

| Path | Content |
|---|---|
| `full_parity/` | 8-gate parity report, bench_plain/spec JSONs, scorecards, SHA256SUMS |
| `ctest135c_*` | authoritative clean full-suite run (123 tests, 10 fail) |
| `ctest135_*`, `ctest135b_*` | earlier full + targeted retest runs (determinism proof + env-failure history) |
| `pr135-local-fixes.patch` | the 4 compile fixes of §5 |
| `RUN_NOTES.md` | this file |
