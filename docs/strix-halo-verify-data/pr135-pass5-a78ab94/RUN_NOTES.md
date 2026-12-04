# RUN_NOTES — PR #135 Pass-5 (`a78ab94`) retest on Strix Halo solomon

**Machine/env:** solomon, gfx1151, ROCm 7.2.4, kernel 7.3.1-1-cachyos; GPU-exclusive; zero-patch clean build. **Date:** 2026-12-03.

## Verdict

| Criterion | Result |
|---|---|
| Clean zero-patch build | ✅ PASS |
| `spec_conditional_fallback` | ✅ **FIXED** (5 reproductions ended) |
| `batch_spec_parity` | ✅ still green (no regression) |
| `model_reuse` | ❌ still failing — but your repeat-DIAG reframes the defect (below) |
| Full 8/8 parity | ✅ PASS |

## `model_reuse`: the repeat diagnostic shows the restore arm is NOT deterministic run-to-run

New Pass-5 failure-only DIAG: `sampled G=200 repeat: z2_eq_z=0 z2_eq_x=0 diff(z2,z)=60 diff(z2,x)=31 z2_rounds=59 (vs z:60) z2_acc=4 (vs 3)` and `G=1300 repeat: z2_eq_z=0, diff(z2,z)=57`.

Reading:
1. **Repeating the identical checkpoint-restore request with the identical seed produces a different output than its own first run** (60/64 positions differ). This is the same seed, same checkpoint, same process — so the failure is *not* "restore state != strict-prefix state"; it is run-to-run nondeterminism **inside the sampled decode on the checkpoint-restore/extend path**.
2. The inter-arm `first_diff` also moved between pass rounds (13→31 at G=200, 14→46 at G=1300) — consistent with nondeterminism all along, previously masked by measuring only one sample.
3. Greedy arm unaffected (argmax is robust to small logit jitter); parking/reuse bookkeeping checks all pass.
4. Since Pass-5's deterministic-GEMM routing cleared `spec_conditional_fallback` and `batch_spec_parity` but not this one, remaining suspects are downstream of prefill/drafter GEMMs: token-selection/sampling path on the extend leg (e.g., the single-CTA `dist_kernel` truncated-sampling route added in Pass-4, its reduction buffers, or uninitialized memory read during candidate selection — the same `ld_mut`-vs-`__ldg` class but on the sample path), or per-position RNG reseeding that draws from unserialized state on HIP.
5. Sharpest probe suggestion: `z2_eq_z=0` means you can now repro run-to-run jitter with `--gtest`-style repeat in ONE process; running that under `rocm-gdb`/`hipcc -fsanitize=undefined` or valgrind-adjacent, or simply memset-poisoning candidate buffers between arms, should localize the unstable read/write in a single session.

## Parity headline (unchanged, no regression)

Plain decode 28.4 tok/s; `--spec` tool 50.5; floor-refusal verified; all 8 gates green.

## Artifacts

`p5_targeted.log`, `p5_targeted_LastTest.log` (with repeat-DIAG lines), `p5_parity/`, `p5chain.log`.
