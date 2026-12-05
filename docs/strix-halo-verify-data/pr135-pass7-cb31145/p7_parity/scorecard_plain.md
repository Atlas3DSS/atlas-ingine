# AMD Strix Halo (`gfx1151`) Verification Scorecard (`#835` / `#859`)

- **Verdict:** `UNSCORED_NO_PINNED_FLOOR` (`hardware_verified=False`, `mode=live_engine`)
- **Served Model / Floor Profile:** `served=inkling-2-mini` (`family=inkling-2-mini`), `floor=Inkling-2-Mini` (`matched=True`, `pinned=False`)
- **Host / Kernel:** `solomon` / `7.3.1-1-cachyos`
- **ROCm Targets:** `['gfx1151']` (`gfx1151_detected=True`)
- **Selected Accelerator:** `backend=hip`, `arch=gfx1151` (`verified=True`)
- **Model Pack SHA-256:** `observed=445d9804ea996c163108b32a8e8beabfbcdbfdcf10a6003ed854c725732c5aff`, `expected=None` (`verified=False`)
- **Git HEAD:** `cb3114553ead2bfd77ff96a376da64bdb0cf0321` (dirty=`True`)
- **Serve CLI Args:** `args=['--max-ctx', '143360']` (`spec=False`, `dense_fp8=False`, `kv_fp8=False`, `max_ctx=143360`)
- **Build & CTest (`hip-strix-dev`):** ok=`True` (passed=0, failed=0, skipped=0, zero_cuda_clean=`True`)

> No Strix Halo performance floor is pinned for Inkling-2-Mini (separate from the pinned Qwen3.8-Flash-Next floor); measured metrics are recorded without PASS/FAIL floor grading.

| Metric | Target Floor | Measured | Unit | Status | Notes |
|---|---|---|---|---|---|
| Decode — Code | `unpinned (Inkling-2-Mini)` | `28.398` | tok/s | **RECORDED** |  |
| Decode — Prose | `unpinned (Inkling-2-Mini)` | `28.407` | tok/s | **RECORDED** |  |
| Decode — Edit | `unpinned (Inkling-2-Mini)` | `28.397` | tok/s | **RECORDED** |  |
| Decode — Tool | `unpinned (Inkling-2-Mini)` | `29.128` | tok/s | **RECORDED** |  |
| Decode — 6 Languages | `unpinned (Inkling-2-Mini)` | `28.407` | tok/s | **RECORDED** |  |
| Prefill — 8K | `unpinned (Inkling-2-Mini)` | `1105.568` | tok/s | **RECORDED** |  |
| Prefill — 32K | `unpinned (Inkling-2-Mini)` | `1009.248` | tok/s | **RECORDED** |  |
| Prefill — 131K | `unpinned (Inkling-2-Mini)` | `696.071` | tok/s | **RECORDED** |  |
| Agent Turn (30K-96K ctx, max) | `unpinned (Inkling-2-Mini)` | `4.2743` | s | **RECORDED** |  |
| Agent TTFT (30K-96K ctx, max) | `unpinned (Inkling-2-Mini)` | `0.4792` | s | **RECORDED** |  |
| Cold Load + 34K Run | `unpinned (Inkling-2-Mini)` | `46.5934` | s | **RECORDED** |  |
