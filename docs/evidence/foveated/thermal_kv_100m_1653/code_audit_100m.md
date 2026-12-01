# Phase 1 Pre-Flight Code Audit: 100,000,000-Token (100M) Tier-3 NVMe Spill on `atlas-ingine`

- **Audited commit:** `atlas-ingine` `HEAD` `b7a31d30d88407cdb5e0a3896a5fb409d4b7657a` (untouched working tree; all changes developed in isolated clone `/tmp/atlas_ingine_100m_worktree` and exported to [atlas_ingine_100m.patch](atlas_ingine_100m.patch))
- **Target scale:** `100,000,000` tokens (`390,625` total 256-token pages; `~390,350` parked pages at `64K/32K` active window)
- **Queue item:** `#1653` (`thermal-kv-100m-run-20261130`)

## 1. Byte-Offset & File I/O Overflow Audit (>2 GiB / >4 GiB / ~858–900 GiB)

| Symbol / Path | Type | Width / Limit | 100M Status |
|---|---|---|---|
| `DeepMetalRamStore::SpillExtent::offset` (`native/src/model/thermal_kv_1021.h:454`) | `std::int64_t` | `8 EiB` (`INT64_MAX`) | SAFE (at 100M: `~921 GB = 858.03 GiB`) |
| `DeepMetalRamStore::SpillExtent::size` (`thermal_kv_1021.h:455`) | `std::uint32_t` | `4 GiB` per page | SAFE (`2,359,296 B = 2.25 MiB` per page) |
| `DeepMetalRamStore::spilled_disk_bytes_`, `ram_q4_cap_bytes_`, `ram_q4_used_bytes_` | `std::uint64_t` | `16 EiB` | SAFE |
| `pwrite_all` / `pread_all` (`thermal_kv_1021.cpp:28-58`) | `std::int64_t` -> `off_t` | `8 EiB` on 64-bit Linux (`sizeof(off_t) == 8`) | SAFE (added `static_assert(sizeof(off_t) >= 8)` + `INT64_MAX` pre-write bound check) |
| `corrupt_byte_for_test` (`thermal_kv_1021.cpp:1749`) | `std::int64_t` | `8 EiB` | SAFE |
| `PagedKvCache::swap_offset` (`paged_kv.h:135`, unused by Arm3 eval) | `std::uint64_t` | `16 EiB` | SAFE |

**Verdict (a):** Zero `int32_t` / `uint32_t` byte-offset overflow bugs in Tier-3 NVMe spill. Verified on CPU with a real `4.16 GiB` (`1,850` spilled pages > `UINT32_MAX`) `DeepMetalRamStore` roundtrip + 1-bit corruption check AND sparse `pwrite`/`pread`/CRC32C up to `878.91 GiB` (`400,000` pages).

## 2. 390,625-Page Coarse Index, Bit-Width & Precision Audit

- **Page-ID bit widths:**
  - `ParkedPageRecord::page_id`, `PageRetrievalHit::page_id`, `posting_list_` values (`std::vector<std::int32_t>`), `PageStartIndex::by_start_` values (`int`): all 32-bit signed (`int32_t`, max `2,147,483,647` pages = `549B` tokens). **Zero `uint16_t` page IDs anywhere** (no `65,536`-page / `16.7M`-token wraparound).
  - `token_df_` values: `std::uint32_t` (max `390,625 << 4.29B`).
  - `ParkedPageRecord::token_tf`: `std::uint16_t` stores per-page term frequency `<= 256` (BM25 only; safe).
- **Inverted posting list vs Pass-2 bridge cap:**
  - `kDefaultMaxPostingDf = 512u` (`thermal_kv_1021.h:449`).
  - `max_bridge_df = max(8, n_pages / 1000)` (`eval_thermal_kv_1021_retrieval.cpp:408`). At `390,625` pages, `max_bridge_df = 390 <= 512`, so bridge lookups remain O(1) via `posting_list_` without triggering the linear fallback (which only activates above `512,000` pages = `131M` tokens).
- **Position & `tau(p)` precision at `100,000,000` tokens (`> 2^24` and `> 2^26`):**
  - Inkling-2-Mini global full-attention visits have **no RoPE on keys**; relative-position bias `d = P - kpos` uses exact `int32`/`int64` arithmetic valid through `INT32_MAX = 2.14B` (`prefill/rows.cu:48`, `prefill/attention.cu:345`, `attn/attn.cu:497-504`).
  - At `100,000,000` (`> 2^26 = 67,108,864`), naive FP32 `float(pos + 1)` has ULP = `8` (8 consecutive token positions collide). `eval_thermal_kv_1021` enables `set_log_scale_tau_fp64(true)` on both `Prefiller` and `Decoder`, computing `log_scale_arg_fp64(long long pos)` in FP64 (exact through `2^53`).
  - Patch extends `run_position_precision_above_2p24_check` (`eval_thermal_kv_1021.cpp`) to also verify live GPU decode at `100,000,000` vs `100,000,001`.
- **Stage-1 coarse scan latency at `390,625` pages:**
  - `coarse_k_fp16` is `512` FP16 dims (`1 KiB/page` inline inside `ParkedPageRecord`; `381.5 MiB` total).
  - Measured on workstation (16 threads, with bit-exact 65,536-entry `fp16_bits_to_f32` LUT): **`63.2 ms`** per full `390,625`-page Stage-1 scan (`~1.5 s` total for 24 probes).

## 3. Exact VRAM, Host-RAM, and NVMe Spill Budget at `100,000,000` Tokens

For standard `64K/32K` active window (`vram_max=65536, vram_target=32768, prefill_chunk=2048, rehydrate_top_k=4, max_rehydrate_pages=8`) with `--ram-q4-cap-gib 0`:

| Tier | Component | Exact Size at 100M |
|---|---|---|
| **GPU VRAM** | Inkling-2-Mini weights (NVFP4 MoE + FP8 dense) | `~19.0 GiB` (constant) |
| **GPU VRAM** | Allocated State (`state_cap = 71,680` rows FP8 + 40 SWA rings `160.3 MiB` + 48 conv states `3.66 MiB`) | **`1.254 GiB`** (`1.238 GiB` at `state_cap = 70,656`) |
| **GPU VRAM** | Projected active KV at `65,536` rows (`1.000 GiB` global + `0.157 GiB` SWA) | `1.157 GiB` (peak total GPU VRAM `~20.3–21.5 GiB`, constant 1M..100M) |
| **Host RAM** | Fine `4x64` sub-block FP16 K-centroids (`390,350 × 64 KiB`, always RAM-resident) | **`23.825 GiB`** |
| **Host RAM** | `pages_` vector (`ParkedPageRecord` ~`1,216 B` incl. `1 KiB` `coarse_k_fp16`, capacity `2^19 = 524,288`) | `0.594 GiB` |
| **Host RAM** | `unique_token_ids` (~`600 B/page`), `spill_extents_` (`8 MiB`), `token_df_`/`posting_list_`/`PageStartIndex` | `~0.28 GiB` |
| **Host RAM** | `eval_ids` (`100M × 4 B` = `0.37 GiB`) + compaction scratch (`~5.3 GiB`) + `ActiveStateSnapshot` (`~1.2 GiB`) + runtime | `~7–10 GiB` |
| **Host RAM** | **Total actual RSS (`ram_q4_cap_gib=0`)** | **`~33–36 GiB`** |
| **Host RAM Guard** | Pre-flight check `eval_thermal_kv_1021.cpp:1150, 1684`: `2 * centroid_index_ram_bytes` | **`47.67 GiB`** -> requires `--host-ram-cap-gib >= 50` (use `96` on a `>=128 GiB` RAM host!) |
| **Tier-3 NVMe** | Spilled Q4_0 payloads (`~390,350 × 2,359,296 B = 2.25 MiB/page`, `ram_q4_cap_gib=0`) | **`~857.7–858.0 GiB`** (`~921 GB` decimal; requires `>=1,300 GB` NVMe) |

## 4. Blocking Bugs & Bottlenecks Found and Patched

1. **BUG #1 — `tools/build_thermal_kv_1021_pack.py:279` crashes on `>4` scales + wraps entity names (`gid >= 24`):**
   - `prev_floor = 0 if scale_idx == 0 else DEFAULT_SCALES[scale_idx - 1]` throws `IndexError` for `>=5` scales (such as `1M,5M,10M,25M,50M,75M,100M`), and `all_codenames`/`all_reactors` only had 24 entries, causing cross-scale entity collisions past 4 scales.
   - **Fix:** Derive `prev_floor` from actual `scales`, expand unique codenames/reactors to 48 entries, enforce `>= 1024`-token minimum separation between injections, and add `--multi-depth-final-scale` so the `100M` checkpoint plants 24 probes across **early (`2.5%..18%`), middle (`36%..60%`), and late (`77%..95%`)** depths.
2. **BUG #2 — Unoptimized CPU compaction blocks 100M within 4-hour Vast cap:**
   - Prior measured RTX 5090 `5M` run (`eval_1033_ladder.json`): `593.5 s` prefill (`8,425 tok/s`) + `466.1 s` compaction -> `~5.89 hrs` extrapolated to `100M` (`2.59 hrs` in CPU compaction alone!).
   - **0-bit-diff fixes in `atlas_ingine_100m.patch`:**
     - Runtime-detected x86-64 SSE4.2 `_mm_crc32_u64` hardware Castagnoli CRC32C (`12.21 GB/s`, `~20–25×` faster; cuts `921 GB` CRC32C from `~1,800 s` to `~75 s`).
     - Exhaustively verified 65,536-entry `fp16_bits_to_f32` LUT (`256 KiB`, 0-bit diff across all 65,536 IEEE codes; speeds up both `park_page_q4` and `390,625`-page coarse scan).
     - 256-entry `fp8_e4m3_to_f32` LUT in `eval_thermal_kv_1021.cpp`.
     - Scale Q4_0 packing worker threads beyond 8 up to `min(32, hardware_concurrency)` and parallelize read-only `[VERIFIED_LEDGER]` pre-scan in compaction.
   - **Wall-time budget on RTX 5090:** With `--prefill-chunk 3072` (max `Prefiller` chunk `64*64 - 1024 = 3072`) + `1M` smoke calibration of `64K/32K` vs `32K/16K` active window, target total `100M` wall time is `<= 3.0–3.5 hrs` (well within the `4 hr` cap).
3. **BUG #3 — `state_cap` ignored `effective_max_rehyd_pages` (`eval_thermal_kv_1021.cpp:1104`):**
   - Used `rehydrate_top_k * 256` instead of `effective_max_rehyd_pages * 256`. Fixed so `state_cap` always covers full halo rehydration.
4. **Telemetry Enhancements (`eval_thermal_kv_1021.cpp`):**
   - Added per-checkpoint `rung_prefill_seconds`, `rung_prefill_tok_per_s`, `cumulative_prefill_tok_per_s`, `rung_compaction_seconds`, `spilled_nvme_bytes`, `nvme_spill_file_stat_bytes`, `depth_band` on probes, `gpu_decode_100m` precision check, and 1M-token progress logging.

## 5. CPU Verification Evidence (`cpu_overflow_test_output.txt`)

- `model_thermal_kv_1021_cpu`: **19/19 suites PASSED**
- `model_eval_thermal_kv_1021_retrieval_cpu`: **2/2 suites PASSED**
- `test_thermal_kv_100m_overflow_cpu`: **4/4 suites PASSED** (`crc32c 12.21 GB/s`, 65,536 FP16 LUT bit-exact, `4.16 GiB` real `DeepMetalRamStore` spill + `878.91 GiB` sparse `400,000`-page `pwrite`/`pread`, `400,000`-page index with `page_id=399,999`, `390,625`-page Stage-1 coarse scan in `63.2 ms` on 16 threads)
- `build_thermal_kv_1021_pack.py` 7-scale 100M check: **PASS** (`168` unique probes, `462` separated injections, `100M` depth bands `early: 8, middle: 8, late: 8`).
