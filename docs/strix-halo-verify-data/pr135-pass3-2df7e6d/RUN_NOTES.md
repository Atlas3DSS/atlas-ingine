# RUN_NOTES — PR #135 Pass-3 (`2df7e6d`) retest on Strix Halo solomon

**Machine/env:** solomon, gfx1151, ROCm 7.2.4 (hipcc 7.16.0), kernel 7.3.1-1-cachyos — unchanged from prior rounds. GPU exclusive (resident inference container stopped for all measurement phases).
**Commit:** `2df7e6dfe10d` — ZERO-PATCH. Fresh clean-tree checkout, `build-hip-gfx1151` deleted beforehand; untracked files = only the two model-pack symlinks (`models/Inkling-2-Mini`, `native/models/Inkling-2-Mini`) that produced `dirty=True` in the report header. No source was modified.
**Date:** 2026-12-03

## Verdict vs the three agreed acceptance criteria

| # | Criterion | Result |
|---|---|---|
| 1 | Clean zero-patch `hipcc` build | ✅ PASS — full `hip-strix-dev` preset built clean, all 4 prior audit gaps confirmed fixed in-tree |
| 2 | The 10 targeted HIP CTests | ❌ **7/10 fixed** — see table |
| 3 | Full 8/8 parity check | ✅ PASS (all gates, floor-refusal guard verified) |

## The 10 targeted tests

| Test | Result | Signature |
|---|---|---|
| `batch_gguf_mixed` | ✅ FIXED | GQ5/GQI4 decode paths land |
| `hal_exl3_moe_parity` | ✅ FIXED | direct-fallback port works, no abort |
| `kernels_loopcd` | ✅ FIXED | gfx11 Wave32 WMMA branch lands |
| `prefill_attention` | ✅ FIXED | SPLIT_K epilogue fixes the `s=4` -nan; ring_gather zero-fill passes |
| `model_gpu_tau_fp64` | ✅ FIXED | deterministic switch check passes |
| `model_small_card_888_gate1` | ✅ FIXED | storage-delta gating passes on unified pool |
| `batch_prefix_parity` | ✅ FIXED | compile-time `INGINE_MODEL_DIR` fallback works under ctest |
| `model_reuse` | ❌ STILL FAILING | **byte-identical** to `684288cb`/`57d6ef2`: greedy restore passes (G=200, G=1300), both sampled restore checks fail. 4th independent reproduction now. Pass-3's `head.cu` `__stcg` expansion + pinned staging changed nothing observable here. |
| `spec_conditional_fallback` | ❌ STILL FAILING | **byte-identical**: single failure `unhooked decode after hooked request restores baseline on eager path`. 4th reproduction. |
| `batch_spec_parity` | ❌ STILL FAILING | **byte-identical**: all failures at `test_batch_spec_parity.cpp:756` (`draft_conf` not batch-size-invariant); the hipBLASLt zero-workspace heuristics change had no observable effect on HIP. 3rd reproduction. |

## Notes for triage

- All three remaining failures are invariant across every fix round so far (coherency shims in `57d6ef2`, then head.cu-wide `__stcg` + pinned H2D staging + gemm heuristics in `2df7e6d`). The observable symptoms have not budged at all, which suggests root cause is not where Pass-2/3 looked:
  - `model_reuse`/`batch_spec_parity` cluster: sampled-path state (RNG/checkpoint serialization or drafter state under batching), not L2 coherency — greedy paths are clean everywhere, and no memcpy/coherency fix so far has moved them even marginally.
  - `spec_conditional_fallback`: the failing check is a hook install/clear asymmetry in the eager path (device correctly reports no conditional SWITCH); hook state persisting into the next request looks like engine bookkeeping, not memory visibility.
- Parity headline numbers unchanged (plain decode 28.4 tok/s; `--spec` tool 50.5 tok/s): no perf regression from Pass-3 fixes.
- Determinism: `p3_targeted.log` reproduction matches prior-round failure output line-for-line.

## Artifacts

| Path | Content |
|---|---|
| `p3_targeted.log` / `p3_targeted_LastTest.log` | the 10-test ctest run (7 pass / 3 fail), full failure output |
| `p3_parity/` | 8-gate parity report, bench JSONs, scorecards, SHA256SUMS |
| `p3chain.log` | run chain log incl. zero-patch build marker |
| `RUN_NOTES.md` | this file |
