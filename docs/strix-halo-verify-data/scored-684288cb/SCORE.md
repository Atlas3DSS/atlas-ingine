# AMD Strix Halo (`gfx1151`) Verification Scorecard (`#835` / `#859`)

- **Verdict:** `FAIL_STRIX_HALO_FLOOR` (`hardware_verified=False`, `mode=live_engine`)
- **Host / Kernel:** `solomon` / `7.3.1-1-cachyos`
- **ROCm Targets:** `['gfx1151']` (`gfx1151_detected=True`)
- **Selected Accelerator:** `backend=None`, `arch=None` (`verified=False`)
- **Model Pack SHA-256:** `observed=None`, `expected=None` (`verified=False`)
- **Git HEAD:** `684288cb863b3544d7ad3370b0033bfbb5ec468b` (dirty=`True`)
- **Build & CTest (`hip-strix-dev`):** ok=`False` (passed=56, failed=5, skipped=5, zero_cuda_clean=`True`)

> Target floor numbers are owner-pinned benchmarks to beat (`peonist-ai/halogen-flash-server 0.20.7`
> numbers only; proprietary Peonist EULA — strict zero code reuse).

| Metric | Owner Floor | Measured | Unit | Status | Notes |
|---|---|---|---|---|---|
| Decode — Code | `> 100.0` | `28.395` | tok/s | **FAIL** |  |
| Decode — Prose | `> 70.0` | `28.408` | tok/s | **FAIL** |  |
| Decode — Edit | `> 121.0` | `28.473` | tok/s | **FAIL** |  |
| Decode — Tool | `> 88.0` | `28.459` | tok/s | **FAIL** |  |
| Decode — 6 Languages | `> 67.0` | `28.445` | tok/s | **FAIL** |  |
| Prefill — 8K | `> 1983.0` | `3274058.69` | tok/s | **PASS** |  |
| Prefill — 32K | `> 1876.0` | `4659335.308` | tok/s | **PASS** |  |
| Prefill — 131K | `> 1796.0` | `5689051.677` | tok/s | **PASS** |  |
| Agent Turn (30K-96K ctx, max) | `< 2.1` | `4.1289` | s | **FAIL** |  |
| Agent TTFT (30K-96K ctx, max) | `< 1.2` | `0.4517` | s | **PASS** |  |
| Cold Load + 34K Run | `< 19.0` | `46.4955` | s | **FAIL** |  |
