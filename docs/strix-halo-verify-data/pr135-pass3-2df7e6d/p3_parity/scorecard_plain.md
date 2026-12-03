# AMD Strix Halo (`gfx1151`) Verification Scorecard (`#835` / `#859`)

- **Verdict:** `UNSCORED_NO_PINNED_FLOOR` (`hardware_verified=False`, `mode=live_engine`)
- **Served Model / Floor Profile:** `served=inkling-2-mini` (`family=inkling-2-mini`), `floor=Inkling-2-Mini` (`matched=True`, `pinned=False`)
- **Host / Kernel:** `solomon` / `7.3.1-1-cachyos`
- **ROCm Targets:** `['gfx1151']` (`gfx1151_detected=True`)
- **Selected Accelerator:** `backend=hip`, `arch=gfx1151` (`verified=True`)
- **Model Pack SHA-256:** `observed=445d9804ea996c163108b32a8e8beabfbcdbfdcf10a6003ed854c725732c5aff`, `expected=None` (`verified=False`)
- **Git HEAD:** `2df7e6dfe10d26ee85426d14c6ec87d46d3b4e2d` (dirty=`True`)
- **Serve CLI Args:** `args=['--max-ctx', '143360']` (`spec=False`, `dense_fp8=False`, `kv_fp8=False`, `max_ctx=143360`)
- **Build & CTest (`hip-strix-dev`):** ok=`True` (passed=0, failed=0, skipped=0, zero_cuda_clean=`True`)

> No Strix Halo performance floor is pinned for Inkling-2-Mini (separate from the pinned Qwen3.8-Flash-Next floor); measured metrics are recorded without PASS/FAIL floor grading.

| Metric | Target Floor | Measured | Unit | Status | Notes |
|---|---|---|---|---|---|
| Decode — Code | `unpinned (Inkling-2-Mini)` | `28.406` | tok/s | **RECORDED** |  |
| Decode — Prose | `unpinned (Inkling-2-Mini)` | `28.399` | tok/s | **RECORDED** |  |
| Decode — Edit | `unpinned (Inkling-2-Mini)` | `28.381` | tok/s | **RECORDED** |  |
| Decode — Tool | `unpinned (Inkling-2-Mini)` | `29.032` | tok/s | **RECORDED** |  |
| Decode — 6 Languages | `unpinned (Inkling-2-Mini)` | `28.415` | tok/s | **RECORDED** |  |
| Prefill — 8K | `unpinned (Inkling-2-Mini)` | `1123.965` | tok/s | **RECORDED** |  |
| Prefill — 32K | `unpinned (Inkling-2-Mini)` | `1016.367` | tok/s | **RECORDED** |  |
| Prefill — 131K | `unpinned (Inkling-2-Mini)` | `620.941` | tok/s | **RECORDED** |  |
| Agent Turn (30K-96K ctx, max) | `unpinned (Inkling-2-Mini)` | `4.2845` | s | **RECORDED** |  |
| Agent TTFT (30K-96K ctx, max) | `unpinned (Inkling-2-Mini)` | `0.4645` | s | **RECORDED** |  |
| Cold Load + 34K Run | `unpinned (Inkling-2-Mini)` | `46.8613` | s | **RECORDED** |  |
