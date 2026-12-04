# AMD Strix Halo (`gfx1151`) Verification Scorecard (`#835` / `#859`)

- **Verdict:** `UNSCORED_NO_PINNED_FLOOR` (`hardware_verified=False`, `mode=live_engine`)
- **Served Model / Floor Profile:** `served=inkling-2-mini` (`family=inkling-2-mini`), `floor=Inkling-2-Mini` (`matched=True`, `pinned=False`)
- **Host / Kernel:** `solomon` / `7.3.1-1-cachyos`
- **ROCm Targets:** `['gfx1151']` (`gfx1151_detected=True`)
- **Selected Accelerator:** `backend=hip`, `arch=gfx1151` (`verified=True`)
- **Model Pack SHA-256:** `observed=445d9804ea996c163108b32a8e8beabfbcdbfdcf10a6003ed854c725732c5aff`, `expected=None` (`verified=False`)
- **Git HEAD:** `a78ab945448391fbe480aa6912929d586946ba36` (dirty=`True`)
- **Serve CLI Args:** `args=['--spec']` (`spec=True`, `dense_fp8=False`, `kv_fp8=False`, `max_ctx=65536`)
- **Build & CTest (`hip-strix-dev`):** ok=`True` (passed=0, failed=0, skipped=0, zero_cuda_clean=`True`)

> No Strix Halo performance floor is pinned for Inkling-2-Mini (separate from the pinned Qwen3.8-Flash-Next floor); measured metrics are recorded without PASS/FAIL floor grading.

| Metric | Target Floor | Measured | Unit | Status | Notes |
|---|---|---|---|---|---|
| Decode — Code | `unpinned (Inkling-2-Mini)` | `39.969` | tok/s | **RECORDED** |  |
| Decode — Prose | `unpinned (Inkling-2-Mini)` | `33.714` | tok/s | **RECORDED** |  |
| Decode — Edit | `unpinned (Inkling-2-Mini)` | `37.993` | tok/s | **RECORDED** |  |
| Decode — Tool | `unpinned (Inkling-2-Mini)` | `45.292` | tok/s | **RECORDED** |  |
| Decode — 6 Languages | `unpinned (Inkling-2-Mini)` | `37.186` | tok/s | **RECORDED** |  |
| Prefill — 8K | `unpinned (Inkling-2-Mini)` | `1101.507` | tok/s | **RECORDED** |  |
| Prefill — 32K | `unpinned (Inkling-2-Mini)` | `1000.416` | tok/s | **RECORDED** |  |
| Prefill — 131K | `unpinned (Inkling-2-Mini)` | `n/a` | tok/s | **UNMEASURED** | no uncached prefill run observed in >= 130000 tokens (max uncached=33024) |
| Agent Turn (30K-96K ctx, max) | `unpinned (Inkling-2-Mini)` | `n/a` | s | **UNMEASURED** | no warm agent runs >= 30000 observed prompt tokens (max=0) |
| Agent TTFT (30K-96K ctx, max) | `unpinned (Inkling-2-Mini)` | `n/a` | s | **UNMEASURED** | no warm agent runs >= 30000 observed prompt tokens (max=0) |
| Cold Load + 34K Run | `unpinned (Inkling-2-Mini)` | `n/a` | s | **UNMEASURED** | SKIPPED_BY_CONFIG |
