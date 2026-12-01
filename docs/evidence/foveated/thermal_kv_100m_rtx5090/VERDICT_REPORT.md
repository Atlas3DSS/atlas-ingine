> Run report as written at the time of the run. The scoped statement of this result, with its limits, is section 9 of [../README.md](../README.md).

# Queue #1653 — Live 100,000,000-Token (`104,857,600` tok = 100 Mi) Tier-3 NVMe Spill Proof on 1× Consumer 32 GB RTX 5090 (`sm_120a`)

## Verdict

**PASS — FULL LIVE 100M (`104,857,600` TOKENS) PROVEN END-TO-END ON ONE CONSUMER 32 GB RTX 5090.**

Built cleanly from `Atlas3DSS/atlas-ingine@main` commit `965944cd1adc49107effb8e5b7cbf2c8ee034d62` (`561c81b` 100M overflow hardening + `c622c6d` `q_tail=24` + PR #115 `#1849` `re_bind` chunk-boundary fix & `--v3-*` rare-IDF/two-hop/halo retrieval), `eval_thermal_kv_1021` streamed **104,857,600 continuous tokens** (`409,205` cold pages = **`899.13 GiB` / `965.44 GB`** spilled to NVMe with `--ram-q4-cap-gib 0`) in **`16,371.0 s` (`4h 32m 51s`)** with:

- **100M (`104,857,600` tok) multi-depth accuracy:** **`24 / 24` (`100.0%`)** — **`early 8/8`**, **`middle 8/8`**, **`late 8/8`** (`12/12` exact ledger, `6/6` dead-end basin with `0` traps, `6/6` unstructured multi-hop synthesis).
- **Overall 4-scale accuracy (`1M`, `10M`, `50M`, `100M`):** **`94 / 96` (`97.92%`)** — **`48 / 48` (`100.0%`)** exact verified ledger (confirming PR #115 eliminated `#1849` chunk-boundary `BIND` truncation across `34,134` prefill chunks), **`24 / 24` (`100.0%`)** dead-end basin (`0` forbidden traps), **`22 / 24` (`91.7%`)** multi-hop synthesis.
- **Bit-flat GPU VRAM across 100× context growth:** **`19.4426 GiB`** (`19,910 MiB / 32,607 MiB`, `0.00 MiB` drift from 1M to 100M; allocated state **`1.2695 GiB`** = **`1,600.0×`** global-only / **`1,383.6×`** inclusive KV / **`1,260.5×`** allocated-state compression at `100 Mi`).
- **Exact Tier-3 NVMe integrity:** **`899.1321 GiB`** (`965,435,719,680` B exact `stat == spilled_nvme_bytes`, `409,205` pages, `3,101` compactions, `ram_q4_gib = 0.000000`), **`704 / 704` eval-probe CRC32C checks PASSED** (`736` total `spill_rehydrated_pages` including `32` standalone-decode-probe pages across the 4 rungs), **`0` CRC errors**, **`0` I/O errors**, `restore_identity_ok = true` at all 4 rungs.
- **Bounded host RAM:** peak process RSS **`32.30 GiB`** (`VmHWM = 33,868,592 kB`, of which `25.73 GiB` is the FP16 sub-block centroid index), fitting within a consumer `64 GB` desktop.
- **Sustained speed & retrieval latency at 100M:** **`9,035.2 tok/s`** cumulative prefill (`9,097.4 -> 9,033.5 tok/s` across 1M–100M), **`229.47 tok/s`** (`4.36 ms/tok`, `132/132` finite logits) standalone 128-token decode at `104,857,600` tokens, and **`75.26 ms` mean retrieval** (`median 74.05 ms`, `p95 87.24 ms`, `max 88.69 ms`, `mean_cand = 580.8 / 409,205` = `0.14%` via Stage-1 coarse shortlist).
- **Live GPU FP64 `tau(p)` precision past `2^24` and `100M`:** verified `kpos_delta = 1`, `kpos_distinct_ok = true`, `logits_a_finite = true`, `logits_b_finite = true`, `logits_distinct = true` at `2^24 vs 2^24+1`, `28M vs 28M+1`, and **`100,000,000 vs 100,000,001`** (`all_checks_ok = true`).
- **Pre-score bitwise gates:** `gate_b_prefill_kv_write_pos_vs_stock`, `gate_c_rotational_baton_step0`, and `gate_c_rotational_baton_step3` all `bitwise_equal = true`, `max_abs_diff = 0.0`.
- **Clean Vast teardown:** Instance `[rental-id]` destroyed immediately after bit-identical SHA-256 sync (`CONFIRMED_[rental-id]_DESTROYED_AND_GONE=OK`); `~4.84 h @ $1.1889/hr` (`~$5.76` total); raw `965.44 GB` spill deleted cleanly prior to teardown.

---

## Provenance, Hardware & Pre-Flight Gates

- **Repository / Commit:** `https://github.com/Atlas3DSS/atlas-ingine.git` @ `965944cd1adc49107effb8e5b7cbf2c8ee034d62` (clean detached clone, `0` dirty files; verified ancestors `561c81b5704bae251c1ec537081241bbe18bae13` and `c622c6d6adcdb10f69b57cecc6190b9e4fb669c5`).
- **Vast.ai Node:** Instance `[rental-id]` (`label=tkv100m-5090-20261201`, verified offer `[rental-id]`, [region], `$0.800/hr` GPU base / `$1.1889/hr` total with `1,400 GB` NVMe; image `nvidia/cuda:12.8.1-devel-ubuntu24.04`).
- **Hardware Verification (`vast_hardware_smoke.log` (not published)):**
  - **GPU:** 1× `NVIDIA GeForce RTX 5090` (`GPU-[redacted]`, `32,607 MiB` VRAM, compute cap `12.0` / `sm_120a`, driver `595.91.07`, CUDA `12.8.93`).
  - **Host:** `AMD Ryzen 9 7950X` (`32` logical CPUs with `sse4_2`, `avx512f`, `sha_ni`), `124 GiB` RAM (`119 GiB` available).
  - **NVMe:** `SOLIDIGM SSDPFKKW020X7` (`1.4 TB` allocated on `/`), measured **`5.2 GB/s` direct write**, **`5.8 GB/s` direct read**, **`4.3 GB/s` buffered+`fdatasync` write** (`NVME_SMOKE_OK=1`).
- **Built `sm_120a` Release Binaries ([binaries.sha256](binaries.sha256), `-DCMAKE_CUDA_ARCHITECTURES=120a`):**
  - `eval_thermal_kv_1021`: `7440d678e517689c322f65480cd3ab2344325552a5dcdec4f3dedbf74b4749e0`
  - `ingine-serve`: `08bb541ee93f9366fa2fe7e8675b1290eba0ffb91dbe2bb2b6fd5abac463db34`
  - `model_thermal_kv_100m_overflow_cpu`: `ee55f9542a8945389c465cf5fa58d0c637884fb72ea459cbd9199c6984f947af`
  - `model_thermal_kv_1021_cpu`: `8e872ce978ef1e3fe92412826dd55277d347c15a02ed61945eb631eabd818cd1`
  - `model_eval_thermal_kv_1021_retrieval_cpu`: `1218b10c51b4bac0e67aedbabcacb75ec9071d40fb4da6084cbf5759ea7c5865`
  - `serve_elastic_kv_policy`: `77dbb77b967a1a16cbe078e4011e3eae89404a4c9f0d606c774a262ca5cf6768`
- **CPU Unit Test Gates (all 4 suites PASS before GPU runs):**
  - `model_thermal_kv_100m_overflow_cpu` ([cpu_100m_overflow.log](cpu_100m_overflow.log)): **4/4 PASSED** (`crc32c 13.12 GB/s`, 65,536-entry FP16 LUT bit-exact, `4.16 GiB` real + `878.91 GiB` sparse spill, `390,625`-page Stage-1 coarse scan = `38.8 ms` on 16 threads).
  - `model_thermal_kv_1021_cpu` ([cpu_thermal_kv_1021.log](cpu_thermal_kv_1021.log)): **20/20 PASSED** (includes PR #115 `test_verified_ledger_bind_chunk_boundary_truncation`).
  - `model_eval_thermal_kv_1021_retrieval_cpu` ([cpu_eval_retrieval.log](cpu_eval_retrieval.log)): **4/4 PASSED** (includes `test_store_v3_matches_repro_retrieval_all_modes` and `test_active_gap_seeding_and_max_rehydrate_cap`).
  - `serve_elastic_kv_policy` ([cpu_serve_elastic_kv_policy.log](cpu_serve_elastic_kv_policy.log)): **PASS (`10,363` checks)**.
- **Pinned Model Weights (`satellitedown/Inkling-2-Mini-abliterated-ingine`, [model_weights.sha256](model_weights.sha256)):**
  - Verified bit-identical to client-host `#1786` (`MODEL_SHA256_MATCH_CLIENT_HOST_1786=OK`):
    - `model-00001-of-00001.safetensors`: `65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1`
    - `tokenizer.json`: `7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6`
    - `config.json`: `8216dd43157f5474cfff88f486a1e433fef703c674f694e485a86a761c412b1e`
- **Deterministic Packs ([packs.sha256](packs.sha256)):**
  - 1M Sanity (`--scales 1048576`): 24 probes, 66 spans — `pack_sha256 = 81c98855c9894ab902d96d47a78eb056e23c8861ccf027779eadef0484f2bcd6`, `stream_sha256 = a35e5f904cfa47e6b7b00ea71758b07999e7646d4ffe632cb39669253b327475`.
  - 4-Scale 100M Multi-Depth (`--scales 1048576,10485760,52428800,104857600 --multi-depth-final-scale`): 96 probes, 264 spans — `pack_sha256 = 13832d282ab7d2c8c8d74d85b57ffb843ff1b46d97585a67c1319022496e236a`, `stream_sha256 = 90b4e05176f75d5b43d2731c861a05078de5ff615e68cc6a942ea167dc60a92f`.

---

## 1M Sanity Check (Pre-Flight Gate)

Executed prior to the 100M stream ([sanity_1m_eval.json](sanity_1m_eval.json), `sanity_1m.log` (not published)):
- **Accuracy:** **`24 / 24` (`100.0%`)** (`12/12` exact, `6/6` dead-end, `6/6` multi-hop, `0` traps)
- **Throughput:** `9,102.1 tok/s` prefill (`115.20 s`), `37.52 s` compaction (`30` compactions), `249.00 tok/s` standalone 128-tok decode (`4.02 ms/tok`, `finite=true`), `201.0 s` total wall time
- **Memory & Spill:** `19.443 GiB` VRAM, `6.522 GiB` peak RSS, `8.635 GiB` (`3,930` pages, `9,272,033,280` B) NVMe spill, `154 / 154` CRC32C passed (`0` CRC/IO errors).

---

## Live `1M -> 10M -> 50M -> 100M` (`104,857,600` tok) Results

Exact flags (`64K/32K` active window, FP8 active / Q4_0 Tier-3 NVMe spill, `--ram-q4-cap-gib 0 --host-ram-cap-gib 96`, `--prefill-chunk 3072`, `--rehydrate-top-k 4 --v3-rare-idf-selectivity --v3-idf-df-power 1.0 --v3-min-idf-ratio 0.45 --v3-two-hop-bridge --v3-two-hop-pass1-k 3 --continuation-halo-pages 1 --max-rehydrate-pages 8 --coarse-scan-threshold 24000 --decode-speed-probe-tokens 128 --dense-fp8 1`).

### Rung-by-Rung Accuracy, Speed, Memory, NVMe Spill & Retrieval

| Scale (tokens) | Accuracy | Exact | Dead-End (Traps) | Multi-Hop | Rung / Cum Prefill | Rung / Cum Cmp (`#`) | Decode (128 tok, finite) | Peak VRAM / RSS | Parked Index RAM / Q4 RAM | NVMe Spill (`pages`, exact `stat` bytes) | CRC / IO Err | Retrieval Path (`mean_cand`, `mean / p95 / max ms`) | Compression (`global / incl / alloc`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **1 Mi** (`1,048,576`) | **24/24** (`100%`) | 12/12 | 6/6 (0) | 6/6 | `9,097.4` / `9,097.4` tok/s | `37.6 s` / `37.6 s` (`30`) | `249.08 tok/s` (`4.01 ms`, `true`) | `19.44 GiB` / `6.92 GiB` | `0.25 GiB` / `0.00 GiB` | `8.64 GiB` (`3,930`, `9,272,033,280` B) | `0 / 0` | exact full (`3,930.0`, `216.6 / 284.6 / 287.1 ms`) | `31.0× / 24.0× / 12.7×` |
| **10 Mi** (`10,485,760`) | **24/24** (`100%`) | 12/12 | 6/6 (0) | 6/6 | `9,037.6` / `9,043.5` tok/s | `350.7 s` / `388.3 s` (`309`) | `243.64 tok/s` (`4.10 ms`, `true`) | `19.44 GiB` / `9.23 GiB` | `2.58 GiB` / `0.00 GiB` | `89.47 GiB` (`40,721`, `96,072,892,416` B) | `0 / 0` | coarse (`536.2`, `36.2 / 44.7 / 46.4 ms`) | `249.8× / 200.9× / 126.2×` |
| **50 Mi** (`52,428,800`) | **22/24** (`91.7%`) | 12/12 | 6/6 (0) | 4/6 | `9,035.2` / `9,036.9` tok/s | `1,551.2 s` / `1,939.5 s` (`1,550`) | `239.07 tok/s` (`4.18 ms`, `true`) | `19.44 GiB` / `19.48 GiB` | `12.86 GiB` / `0.00 GiB` | `449.31 GiB` (`204,485`, `482,440,642,560` B) | `0 / 0` | coarse (`566.8`, `54.4 / 65.1 / 66.2 ms`) | `1,066.7× / 882.6× / 630.3×` |
| **100 Mi** (`104,857,600`) | **24/24** (`100%`) | 12/12 | 6/6 (0) | 6/6 | `9,033.5` / `9,035.2` tok/s | `1,939.2 s` / `3,878.6 s` (`3,101`) | `229.47 tok/s` (`4.36 ms`, `true`) | `19.44 GiB` / `32.30 GiB` | `25.73 GiB` / `0.00 GiB` | `899.13 GiB` (`409,205`, `965,435,719,680` B) | `0 / 0` | coarse (`580.8`, `75.3 / 87.2 / 88.7 ms`) | `1,600.0× / 1,383.6× / 1,260.5×` |

- **Totals:** **`94 / 96` (`97.92%`)**, **`704 / 704` eval-probe CRC32C passed** (`736` total `spill_rehydrated_pages` including `4 × 8 = 32` standalone-decode-probe pages; `0` CRC errors, `0` spill I/O errors), `120` verified ledger records, `16,371.0 s` (`4h 32m 51s`) total wall time.
- **100M (`104,857,600` tok) Depth-Band Breakdown:**
  - **Early (`2.65%–17.83%`):** **`8 / 8`** (`exact 4/4`, `deadend 2/2`, `multihop 2/2`)
  - **Middle (`36.22%–59.01%`):** **`8 / 8`** (`exact 4/4`, `deadend 2/2`, `multihop 2/2`)
  - **Late (`77.17%–94.24%`):** **`8 / 8`** (`exact 4/4`, `deadend 2/2`, `multihop 2/2`; note: multi-hop probes `p0`–`p4` spanning `4.2M`–`88.1M` rehydrated cold NVMe pages, while late probe `S3_104857K_non_needle_multihop_p5` spanning `92.48M`–`98.10M` had all 3 hops retained hot in active VRAM by the thermal retention scorer)
- **60-Second Continuous Telemetry Summary (`273` samples, [run_100m_timeseries.log](run_100m_timeseries.log) & [run_100m_rung_telemetry.log](run_100m_rung_telemetry.log)):**
  - Steady-state VRAM across all 4 rungs and all 273 streaming samples: **`19,910 MiB` (`19.4426 GiB`)** max (`6,372 MiB` initial startup sample during weight load).
  - GPU power: mean `391.3 W` (range `69.0–517.4 W`); GPU temperature: mean `56.6 C` (range `34–65 C`).
  - Process RSS peak (`VmHWM`): **`33,868,592 kB` (`32.30 GiB`)**; disk peak used `923 GB / 1.4 TB` (`478 GB` free headroom at 100M).

### Forensic Breakdown of the Two 50M Multi-Hop Misses (`0` Misses at 1M, 10M, or 100M)

1. **`S2_52428K_non_needle_multihop_p0`** (`Campaign Pyrite`, expected `VENT-ALPHA-31`, generated `'SEAL-ZETA-16'`, `trap=False`):
   - **Not a retrieval miss:** all three required hops were rehydrated in full (`synth_hop1_p0` at `19,545,524..19,545,579` in page `19,545,408`; `synth_hop2_p0` at `31,323,145..31,323,199` in page `31,322,944`; `synth_hop3_p0` at `40,156,300..40,156,348` in page `40,156,224`). One cross-scale sibling page (`6,141,760`, 10M `Campaign Flint` hop 2) also appeared in the 8-page budget, and the model emitted a cross-campaign code (`SEAL-ZETA-16`).
2. **`S2_52428K_non_needle_multihop_p3`** (`expected BYPASS-DELTA-34`, generated `'BYPASS-DELTA-14'`, `trap=False`):
   - **Retrieval slot-budget miss:** `synth_hop1_p3` (`20,624,960`) and `synth_hop2_p3` (`32,402,496`) were retrieved, while two earlier sibling memos (`556,864` 1M `Campaign Basalt` hop 2 and `3,329,856` 10M `Campaign Zircon` hop 1 sharing the `copper-ceria` catalyst template) plus 4 continuation-halo pages filled the 8-page rehydration cap before `synth_hop3_p3` (`41,235,886`) entered.

---

## Scope Boundaries & Limitations

1. **Synthetic structured stress benchmark vs. natural 100M-token documents:** The `104,857,600`-token stream (`pack_100m_thermal_kv_1021_pack.json` (not published)) is a deterministic synthetic filler stream containing `264` injected structured spans (`BIND`/`OVERRIDE` Verified Ledger records, 3-hop synthetic campaign memos, and dead-end basin traps). The `94 / 96` (`24 / 24` at `100M`) result proves mechanical cold-NVMe retention, retrieval, and ledger integrity at `100 Mi` scale; it does not directly establish equivalent recall on unconstrained natural `100M`-token prose, books, or codebases.
2. **Standalone 128-token decode micro-probe vs. end-to-end query & ingestion latency:** `229.47 tok/s` (`4.36 ms/tok`) measures `128` timed decode steps (after `4` warmup steps) on the compacted `65,536 -> 67,584` active VRAM window; it excludes Stage-1+2 retrieval (`mean 75.26 ms`, `max 88.69 ms`), CRC32C NVMe rehydration/splice, and query prefill. Full end-to-end eval `probe_seconds` at `100M` averages **`0.464 s`** (`0.4635 s`, range **`0.412–0.504 s`**), and continuous `104.86M`-token streaming ingestion took **`16,371.0 s` (`4h 32m 51s`)** including `3,878.6 s` across `3,101` compactions.
3. **Single-arm `main` scope & eval-only retrieval copy:** As recorded in [thermal_kv_100m_rtx5090_eval.json](thermal_kv_100m_rtx5090_eval.json) (`omitted_on_main`, `retrieval_impl`), this run evaluates `Arm3_Thermal_Ledger_DeepMetal` only (no baseline comparison arms or live `ingine-serve` HTTP soak at `100M`) using the eval-only retrieval copy (`tests/model/eval_thermal_kv_1021_retrieval.cpp`), which passed bit-identical parity against serving `retrieve_top_k_v3` across all `4` v3 presets ([cpu_eval_retrieval.log](cpu_eval_retrieval.log)).

---

## Teardown & Verification

- Raw `965,435,719,680`-byte spill file (`/workspace/spill_100m_rtx5090.bin`) was cleaned on exit per [run_100m_driver.sh](run_100m_driver.sh) prior to full instance destruction verified in `vast_destroy_verify.log` (not published).
- All 26 remote output/log/pack files were verified bit-identical to remote SHA-256 (`remote_artifacts.sha256`) before destroying instance `[rental-id]`.
- Instance `[rental-id]` destroyed and confirmed absent from `vastai show instances` (`CONFIRMED_[rental-id]_DESTROYED_AND_GONE=OK`, `vast_destroy_verify.log` (not published)). No other Vast instances were touched.
- Full directory integrity sealed and verified via `sha256sum -c SHA256SUMS.txt`.
