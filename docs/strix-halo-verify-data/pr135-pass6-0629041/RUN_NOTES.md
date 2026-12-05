# RUN_NOTES — PR #135 Pass-6 (`0629041`) retest on Strix Halo solomon

**Machine/env:** solomon, gfx1151, ROCm 7.2.4, kernel 7.3.1-1-cachyos; GPU-exclusive; zero-patch clean build. **Date:** 2026-12-04.

## Verdict

| Criterion | Result |
|---|---|
| Clean zero-patch build | ✅ PASS |
| `core_arena` (new pinned-stream-coherency stress) | ✅ PASS |
| `spec_conditional_fallback`, `batch_spec_parity` | ✅ PASS (no regression) |
| `model_reuse` | ❌ still failing — 7th reproduction, and the DIAG output is now strong evidence **against** the memory-coherency hypothesis |
| Full 8/8 parity | ✅ PASS |

## Key observation: the failing values are 100% identical across independent builds

Every DIAG field from Pass-5 (`a78ab94`) reproduced **exactly** on Pass-6 (`0629041`), across a full rebuild and a fresh process:

```
G=200:  first_diff=31 tok=(21343 vs 11070) rounds=(60 vs 60) acc=(3 vs 3)
        repeat: z2_eq_z=0 diff(z2,z)=60 z2_rounds=59 z2_acc=4
G=1300: first_diff=46 tok=(220 vs 14798) rounds=(57 vs 57) acc=(6 vs 6)
        repeat: z2_eq_z=0 diff(z2,z)=57 z2_rounds=57 z2_acc=6
```

Implications:
1. **Not memory staleness.** Stale GPU-L2 reads would produce different garbage each run; instead every value is bit-identical across two independent builds/processes. The `hipHostMallocCoherent` change also moved *nothing* (values unchanged byte-for-byte), and the new `core_arena` coherency stress passes. (For reference, the values *did* change Pass-4→Pass-5, when the GEMM determinism work landed — so the DIAG *would* move if the relevant path changed.)
2. **It is order-dependent RNG state, not jitter.** Deterministic across processes, yet `z2 != z` within one process ⇒ `z2` differs purely because it is the *second* draw in request order: the sampled path appears to consume a generator whose state persists across requests (seeded once, advanced), and the checkpoint/restore arm does not capture/restore that state. x vs z differ for the same reason: x consumed the generator in a different order than z. Greedy is immune (doesn't draw). This also fits "HIP-only": whatever per-request reseeding CUDA does must be bypassed on the HIP path.
3. **Concrete probe:** log the sampler's seed/position at request entry for x, z, z2 — prediction: z2 enters with the generator advanced by z's draws, and z enters advanced by x's. Fix candidates: per-request generator reseed from the request seed, or serialize RNG state into the checkpoint blob on all backends (check whether `kv_checkpoint.cpp` serialization includes the sampler and whether the HIP path writes it).

## Parity headline (unchanged)

Plain 28.4 tok/s; `--spec` tool 50.5; 8/8 gates green.

## Artifacts

`p6_targeted.log`, `p6_targeted_LastTest.log` (4-test run incl. new arena stress; model_reuse DIAG block), `p6_parity/`, `p6chain.log`.
