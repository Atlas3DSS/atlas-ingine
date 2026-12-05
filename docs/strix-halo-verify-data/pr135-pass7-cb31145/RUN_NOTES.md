# RUN_NOTES — PR #135 Pass-7 (`cb31145`) retest on Strix Halo solomon

**Machine/env:** solomon, gfx1151, ROCm 7.2.4, kernel 7.3.1-1-cachyos; GPU-exclusive. **Date:** 2026-12-04.

## Verdict

| Criterion | Result |
|---|---|
| Clean zero-patch build | ❌ **FAILS** — one compile error in new code (below); everything else builds |
| `model_reuse` | ❌ 8th repro — same `first_diff` 31/46; `repeat3` DIAG added key data |
| `spec_conditional_fallback`, `batch_spec_parity`, `spec_draft_kernels` (incl. new NaN-poison cases) | ✅ PASS |
| Full 8/8 parity (via selectively built serve bin) | ✅ PASS |

## 1. Zero-patch build break: `ld_mut` narrow-width path hits `__ldg` without a bf16 overload

```
gpu_compat.h:573:12: error: no matching function for call to '__ldg'
  note: in instantiation of 'ingine::gpu::ld_mut<hip_bfloat16>'
  requested by tests/core/test_arch_ops_device.cu:153 (the new 64-replay graph coherency test)
```

The new `ld_mut`'s 1/2-byte width fallback calls `__ldg(ptr)`; HIP's `hip_ldg.h` has no `hip_bfloat16` overload (same class of gap as the original `gemv.cu` `__ldg` miss). Suggested one-line fix: route 1/2-byte loads through the aligned-4-byte agent-scope atomic path you already implemented instead of `__ldg`. Everything except the `core_arch_ops` test target builds (`ingine-serve`, `model_reuse`, `spec_*`, `batch_*` all fine — runtime results below were obtained via selectively built targets, serve binary unaffected).

Note: `tools/audit_hip_portability.py --include-tests` still reports 0 violations despite this file being HIP-compiled — the `__ldg`-on-narrow-widths pattern in `gpu_compat.h` itself isn't in its ruleset.

## 2. `model_reuse` 8th repro — new `repeat3` DIAG data and what it rules out

```
G=200:  z2_eq_z=0 z2_rounds=59 | z3_eq_z2=1 z3_eq_z=0 diff(z3,z)=60 | tok0 identical across x,z,z2,z3 (94911)
G=1300: z2_eq_z=0 | z3_eq_z2=0 z3_eq_z=0 diff(z3,z2)=63 z3_rounds=57 z3_acc=7  (z3 != z2!)
```

Reading:
1. **Our order-dependent-RNG hypothesis is dead**: you showed `SamplerRng` is constructed fresh per `generate()` — and the data agrees (all variants share token 0 = 94911, i.e. identical RNG start; drift begins mid-sequence).
2. Consecutive identical restores still diverge within one process (G=1300: z3 != z2), while every value is bit-reproducible across independent builds/processes.
3. The only state that can produce *deterministic-across-process yet per-draw-diverging* logits is **deterministic stale content in uninitialized/mutable buffers** (allocator reuses the same pages the same way every run) combined with your tight-margin sensitivity (0.017 Gumbel margin at the G=200 flip). Your masked-ring-slot guard fixed one such family in Pass-7; the evidence says more buffers in the M>1 verify/rollback/accept path still carry per-draw state that isn't reset.
4. Practical narrowing for Pass-8: the flip is draw-count-dependent (z vs z2 vs z3 each drift once more), so a `memset`-poison-all-reusable-buffers-between-requests experiment (test-only) should move or kill the divergence instantly; alternatively dump `TopkRowWs`/`draft_logits`/`resid` checksums at request entry for z2 vs z — whichever differs is the state carrier.

## 3. No regressions

`spec_conditional_fallback`/`batch_spec_parity` hold; `spec_draft_kernels` with the new NaN/Inf masked-slot poison cases passes; parity 8/8 (plain 28.4 / spec-tool 50.5).

## Artifacts

`p7_targeted.log`, `p7_targeted_LastTest.log` (repeat3 DIAG), `build135p7.log` compile-error excerpt in this repo as `p7_build_error.txt`, `p7_parity/`, `p7bchain.log`.
