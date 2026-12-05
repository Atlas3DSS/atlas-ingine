# 3-Strix Full Parity Verification Report (`solomon`)

- **Overall Parity Verdict:** `PASS`
- **Timestamp (UTC):** `2026-12-02T19:25:42Z`
- **Host / Kernel:** `solomon` / `7.3.1-1-cachyos`
- **ROCm Targets:** `['gfx1151']` (`gfx1151_detected=True`)
- **Git HEAD:** `119fd2c59b69ced7178195340167d0f8cffb7e25` (dirty=`False`)
- **Model Dir:** `/home/gpayton/models/Inkling-2-Mini-ingine`

## Gate Summary

| Gate | Status | Details |
|---|---|---|
| 1. Preflight | **PASS** | gfx1151=True, warnings=0 |
| 2. Build + CTest 0-fail + Zero-CUDA | **PASS** | preset=hip-strix-dev, skipped_build=True, passed=0, failed=0, skipped=0, zero_cuda=True |
| 3. Runtime Identity (`/health`, `/v1/models`) | **PASS** | backend=hip, arch=gfx1151, sha256=445d9804ea996c16... |
| 4. Plain & `--spec` Bench + Floor Refusal | **PASS** | floor_refusal_verified=True |
| 5. OpenAI `ignore_eos` | **PASS** | false=48t, true=48t/48t |
| 6. Anthropic `/v1/messages` + Prefix Cache | **PASS** | count=1316, cache_read=1303 |
| 7. `q_tail=24` 64K Elastic + `ElasticParked` | **PASS** | t1_needle=True, t2_cached=63191, t2_needle=True |
| 8. `SHA256SUMS` Manifest | **PASS** | verified_files=9 |

## Inkling-2-Mini Plain vs `--spec` Paired Throughput

- **Plain serve args:** `['--max-ctx', '143360']` (`flags={'spec': False, 'dense_fp8': False, 'kv_fp8': False, 'kv_q4': False, 'max_ctx': 143360, 'effective_max_ctx': 143360, 'park_host_mb': None, 'elastic_q_tail': None, 'strict_dense': False, 'max_batch': None, 'dflash2_dir': None, 'ablation': None}`)
- **Spec serve args:** `['--spec']` (`flags={'spec': True, 'dense_fp8': False, 'kv_fp8': False, 'kv_q4': False, 'max_ctx': None, 'effective_max_ctx': 65536, 'park_host_mb': None, 'elastic_q_tail': None, 'strict_dense': False, 'max_batch': None, 'dflash2_dir': None, 'ablation': None}`)

| Suite | Plain | `--spec` | Speedup |
|---|---:|---:|---:|
| Decode — code | 28.40 tok/s | 37.94 tok/s | 1.34x |
| Decode — prose | 28.40 tok/s | 31.94 tok/s | 1.12x |
| Decode — edit | 28.36 tok/s | 33.61 tok/s | 1.18x |
| Decode — tool | 28.62 tok/s | 50.47 tok/s | 1.76x |
| Decode — multilang | 28.41 tok/s | 37.98 tok/s | 1.34x |
| Prefill — 8192 tok | 1123.74 tok/s | 1099.49 tok/s | — |
| Prefill — 32768 tok | 1020.18 tok/s | 999.03 tok/s | — |
| Prefill — 131072 tok | 629.79 tok/s | n/a | — |
