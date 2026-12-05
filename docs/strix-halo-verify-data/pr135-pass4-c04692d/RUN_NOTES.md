# RUN_NOTES — PR #135 Pass-4 (`c04692d`) retest on Strix Halo solomon

**Machine/env:** solomon, gfx1151, ROCm 7.2.4, kernel 7.3.1-1-cachyos; GPU-exclusive (resident inference stopped for measurement phases). Zero-patch checkout, clean `build-hip-gfx1151`.
**Commit:** `c04692d` (rebased on `main` `5ec8603`). **Date:** 2026-12-03

## Verdict

| Criterion | Result |
|---|---|
| Clean zero-patch `hipcc` build | ✅ PASS |
| Targeted CTests (3) | ❌ 1/3 — `batch_spec_parity` **FIXED** (per-slot WMMA GEMV worked); `model_reuse` + `spec_conditional_fallback` still fail |
| Full 8/8 parity | ✅ PASS |

## The new diagnostics localize both survivors to RNG/sampling state

`model_reuse`, sampled G=200: `first_diff=13 ... rounds=(59 vs 59) acc=(4 vs 4)` — speculative rounds and accept counts are IDENTICAL between strict-prefix and checkpoint-restore paths, but the sampled token at position 13 differs (4542 vs 14798). Identical drafter trajectory + divergent sampled tokens = the PRNG state at the branch point is not part of what the checkpoint restores (or the generator is shared/advanced across requests).
G=1300 diverges earlier (rounds 56 vs 59) — consistent with upstream sampled divergence feeding back into drafting.

`spec_conditional_fallback`: `unhooked_after vs turn1: first_diff=42 ... reuse=(none/0 vs none/0) rounds=(33 vs 65) acc=(31 vs 65)` — the "restored baseline" differs from the first unhooked request with completely different draft rounds/accepts. If the decode is sampled, this is the same mechanism: the hooked request advanced shared sampling/draft state; hook bookkeeping per se is not what changed the trajectory.

Combined with five reproductions where no coherency/staging/BLASLt change moved either test even marginally, and greedy paths being clean everywhere (they don't consume the generator): the residual defect reads as **sampled-path RNG state not being captured in checkpoint serialization and/or not reset per request on the HIP path**. Suggested probe: dump the sampling generator's seed/position at request entry on both arms; compare before touching memory ordering again.

## Artifacts

`p4_targeted.log` + `p4_targeted_LastTest.log` (3-test run with the new DIAG lines), `p4_parity/` (8-gate report + benches), `p4chain.log` (zero-patch build marker).
