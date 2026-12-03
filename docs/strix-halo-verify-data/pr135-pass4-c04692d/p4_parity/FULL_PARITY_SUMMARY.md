# 3-Strix Full Parity Verification Report (`solomon`)

- **Overall Parity Verdict:** `PASS`
- **Timestamp (UTC):** `2026-12-03T20:44:22Z`
- **Host / Kernel:** `solomon` / `7.3.1-1-cachyos`
- **ROCm Targets:** `['gfx1151']` (`gfx1151_detected=True`)
- **Git HEAD:** `c04692dffdf98a24f9029e3bac12070cb2d88772` (dirty=`True`)
- **Model Dir:** `/home/gpayton/models/Inkling-2-Mini-ingine`

## Gate Summary

| Gate | Status | Details |
|---|---|---|
| 1. Preflight | **PASS** | gfx1151=True, warnings=0 |
| 2. Build + CTest 0-fail + Zero-CUDA | **PASS** | preset=hip-strix-dev, skipped_build=True, passed=0, failed=0, skipped=0, zero_cuda=True |
| 3. Runtime Identity (`/health`, `/v1/models`) | **PASS** | backend=hip, arch=gfx1151, sha256=445d9804ea996c16... |
| 4. Plain & `--spec` Bench + Floor Refusal | **PASS** | floor_refusal_verified=True |
| 5. OpenAI `ignore_eos` | **PASS** | false=48t, true=48t/48t |
| 6. Anthropic `/v1/messages` + Prefix Cache | **PASS** | count=1338, cache_read=1325 |
| 7. `q_tail=24` 64K Elastic + `ElasticParked` | **PASS** | t1_needle=True, t2_cached=64945, t2_needle=True |
| 8. `SHA256SUMS` Manifest | **PASS** | verified_files=9 |

## Inkling-2-Mini Plain vs `--spec` Paired Throughput

- **Plain serve args:** `['--max-ctx', '143360']` (`flags={'spec': False, 'dense_fp8': False, 'kv_fp8': False, 'kv_q4': False, 'max_ctx': 143360, 'effective_max_ctx': 143360, 'park_host_mb': None, 'elastic_q_tail': None, 'strict_dense': False, 'max_batch': None, 'dflash2_dir': None, 'ablation': None}`)
- **Spec serve args:** `['--spec']` (`flags={'spec': True, 'dense_fp8': False, 'kv_fp8': False, 'kv_q4': False, 'max_ctx': None, 'effective_max_ctx': 65536, 'park_host_mb': None, 'elastic_q_tail': None, 'strict_dense': False, 'max_batch': None, 'dflash2_dir': None, 'ablation': None}`)

| Suite | Plain | `--spec` | Speedup |
|---|---:|---:|---:|
| Decode — code | 28.42 tok/s | 43.79 tok/s | 1.54x |
| Decode — prose | 28.43 tok/s | 31.06 tok/s | 1.09x |
| Decode — edit | 28.40 tok/s | 38.34 tok/s | 1.35x |
| Decode — tool | 28.59 tok/s | 38.48 tok/s | 1.35x |
| Decode — multilang | 28.43 tok/s | 37.55 tok/s | 1.32x |
| Prefill — 8192 tok | 1121.05 tok/s | 1107.18 tok/s | — |
| Prefill — 32768 tok | 1018.92 tok/s | 1004.76 tok/s | — |
| Prefill — 131072 tok | 630.43 tok/s | n/a | — |
