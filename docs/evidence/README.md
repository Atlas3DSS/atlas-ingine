# Evidence Directory

Measured results, raw exports, scope tags, and SHA-256 verification manifests for `atlas-ingine`. Every figure was checked against its source file by a second reviewer on the project before publication; there is no independent outside reproduction yet. Scope tags state how far each measurement goes (whole model vs. kernel microbenchmark, merged `main` vs. development build, external benchmark vs. synthetic stream).

- **Full inline chart gallery (25 plots across `01`–`05` + release videos):** [CHARTS_AND_TABLES.md](CHARTS_AND_TABLES.md)
- **Path placeholder map & 42-file pre/post-redaction SHA-256 log:** [PROVENANCE_AND_REDACTIONS.md](PROVENANCE_AND_REDACTIONS.md)

---

## 1. Start Here: External Serving & Long-Context Benchmarks

External harnesses, matched same-model engine runs, card-hour economics, and the live `100M`-token NVMe spill run.

- **[v4 AgentX Serving & Card-Hour Economics](v4_agentx_economics/README.md)** — Audited post-PR `#127` summary for the [v4 spec sheet](../media/atlas_ingine_v4_spec_sheet.png) and [card-hour economics chart](../media/atlas_ingine_v4_card_hour_economics.png):
  - [SCOREBOARD_27B_3WAY_SUMMARY.md](v4_agentx_economics/SCOREBOARD_27B_3WAY_SUMMARY.md): Same-model `Qwen3.8-27B` (`NVFP4`) 3-engine valid AgentX run on `1× RTX PRO 6000` (`SGLang 0.5.23` `69.83`, `Atlas-Ingine PR #127` `23.41` output tok/s at `390.31 W` / `0.060 tok/s/W` / `3.52 GiB` RSS — beating `vLLM 0.34.0` `19.04`), plus `Inkling-2-Mini` across `1× PRO 6000`, `1× RTX 4090`, and rented `1× B300 SXM6 AC`.
  - [V4_PROVENANCE.md](v4_agentx_economics/V4_PROVENANCE.md) · [SHA256SUMS.txt](v4_agentx_economics/SHA256SUMS.txt): TCO/break-even assumptions, media hashes, and source artifact SHA-256 pins.

### Direct Links to External Benchmarks (`foveated/`)

All raw exports, receipts, and redaction manifests for the runs below live in [foveated/README.md](foveated/README.md) (`181` hash-pinned files in [foveated/SHA256SUMS.txt](foveated/SHA256SUMS.txt)).

| Benchmark | Hardware & Model | Headline Result | Direct Section |
|---|---|---|---|
| **AgentX `c=4` (`900 s` & `3,600 s`)** | `1× RTX 4090` (`24 GB`), `Inkling-2-Mini` | `4` valid runs (`783/783` OK), `86.5–100.0` output tok/s (`87.11` 1-hr local → `$1.29/1M` BE50 @ `$4,000` Dec 2026 NIB), max ISL `538,521` | [foveated §1 (RTX 4090)](foveated/README.md#1-semianalysis-inferencex-agentx--single-rtx-4090-external-anti-psyop-benchmark) |
| **AgentX `c=4` (`900 s` & `3,600 s`)** | `1× RTX PRO 6000` (`96 GB`), `Inkling-2-Mini` | Valid `189/189` (`166.10` out / `20,015` total tok/s, `382 ms` p50 TTFT, `$2.24/1M` BE50 @ `$16,000` Dec 2026 direct); `463/482` (`3,600 s`, max ISL `584,995`) | [foveated §1 (PRO 6000)](foveated/README.md#single-rtx-pro-6000-blackwell-96-gb-vram--exact-dense-589k--44-gib-vram-park-4-gib-host-cgroup) |
| **AgentX Two-Engine Same-Model** | `1× RTX PRO 6000`, `Inkling-2-Mini` | `atlas-ingine` NVFP4 (`166.10` tok/s, valid) vs. `llama.cpp` branch Q8_0 (`9.74` tok/s, not valid, `33.2%` coverage) | [foveated §11](foveated/README.md#11-agentx-on-one-rtx-pro-6000-two-engines-same-model-1721) |
| **Live `100M`-Token NVMe Spill** | `1× RTX 5090` (`32 GB`), `Inkling-2-Mini` (`main`) | `104,857,600` tok, `24/24` at `100M` (`94/96` across `1M–100M`), flat `19.44 GiB` VRAM, `899.13 GiB` NVMe, `704/704` CRC32C OK | [foveated §9](foveated/README.md#9-live-104857600-token-nvme-spill-run-on-one-rtx-5090-1653) · [overflow audit §8](foveated/README.md#8-100m-token-tier-3-nvme-spill-overflow-audit--1m-rtx-5090-calibration-1653) |
| **NVIDIA RULER `13/13` & BABILong** | `1× RTX 4090`, `Inkling-2-Mini` (`q_tail=24`) | RULER `91.96%` (`4K–128K` mean), `82.60%` (`256K`); BABILong `69.6%` (`64K`), `52.0%` (`128K`), `41.6%` (`256K`) | [foveated §10](foveated/README.md#10-ruler-1313-and-babilong-with-the-24-token-query-1720) · [earlier `q_tail=256` (§5–§6)](foveated/README.md#5-official-nvidia-ruler-4k262k-complete--913-task-subset) |
| **Hurdle `0.5.0` + Claude Code** | `1× Tesla V100` (`32 GB`), `Inkling-2-Mini` | `10/11` pass-expected + `5/5` control checks (`86` turns, `69` tool calls, `142.9 tok/s` median); exposed 3 server bugs fixed on `main` | [foveated §7](foveated/README.md#7-hurdle-togethercomputerhurdle050-agent-evaluation-against-local-ingine-serve-1652) |
| **SWE-bench Pro V2 (Go Subset)** | `1× RTX 4090`, `Inkling-2-Mini` | `1/12` gold-verified Go tasks single-shot (both arms); `4/12` with full-context cloud escalation; `14/16` no-Docker Python excluded | [foveated §4](foveated/README.md#4-official-swe-bench-pro-v2-external-repository-level-verification--gold-verified-go-subset) |

Internal mechanism & stress ablations (`code_diff_wide_test`, `compound_eye_8k`, `spykids_sky_escalation_1574`, `neighbor_sms_recovery_1580`) are indexed separately in the top Quick-Find table of [foveated/README.md](foveated/README.md#quick-find-directory).

---

## 2. Long-Context Thermal KV & Silicon Ladder

Bounded-window KV parking, asynchronous compaction, multi-GPU dense baselines, and supporting datasets for the long-context release videos.

### 01_thermal_memory

*Retaining and recovering evidence beyond the active GPU working set (`198` verified rows, `0` unverified).*

- **Key measurements:** Series A `1,050/1,080` across 8 cards (`4/6` finishing `5M` scored `24/24`, `18.82–19.20 GiB` VRAM); Series C sealed set `988/1,008` across 7 cards (`6/7` scored `24/24` at `5M`, all `20` misses multi-hop); `1× V100` bounded vs. dense (`131K–655K`: bounded held `69.68–78.65 tok/s`, `112/120` vs. dense `120/120` whose decode fell `63.1%`); `4× V100` dense `5M` decoded at `4.31 tok/s` (`262.5 tok/s` prefill).
- **Files:** [01_thermal_memory/evidence_table.md](01_thermal_memory/evidence_table.md) · [01_thermal_memory/data.json](01_thermal_memory/data.json) · [6 inline charts & full caveats](CHARTS_AND_TABLES.md#01_thermal_memory)

### 02_async_packing

*Reducing foreground wait for archive maintenance (`250` verified rows, `13` unverified, `2` pending).*

- **Key measurements:** `0-ULP` bit-exact async-vs-sync compaction parity (`6/6` suites); controlled same-process pair at `64K`/`256K`/`512K` reduced foreground compaction-loop time from `460.2–496.1 ms` to `53.65–76.19 ms` (`+5.33%` to `+9.44%` prefill rate). `async_wait_ms` (`0.08–0.17 ms`) measures thread block time only, not full foreground `compact_ms` (`7.0–7.1%` of prefill time).
- **Files:** [02_async_packing/evidence_table.md](02_async_packing/evidence_table.md) · [02_async_packing/data.json](02_async_packing/data.json) · [4 inline charts & full caveats](CHARTS_AND_TABLES.md#02_async_packing)

### Companion Datasets (`four_v100_dense_run/` & `long_context_videos/`)

- **Four-V100 Dense Run (`8.32M` KV pool, measured to `5M`):** [four_v100_dense_run/showcase_data.md](four_v100_dense_run/showcase_data.md) · [four_v100_dense_run/showcase_data.json](four_v100_dense_run/showcase_data.json)
- **Long-Context Video Tables (`20M` single-4090, Video 3 prefill, Video 4 decode):** [thermal_kv_20m_one_rtx4090.md](long_context_videos/thermal_kv_20m_one_rtx4090.md) · [video3_prefill_data.md](long_context_videos/video3_prefill_data.md) · [video3_later_runs.json](long_context_videos/video3_later_runs.json) · [video4_decode_data.md](long_context_videos/video4_decode_data.md) · [video4_decode_data.json](long_context_videos/video4_decode_data.json)

---

## 3. Host-Enforced Safety & Verification

### Verified Ledger safety

*5-modality & poisoned-skill gate audit (`RTX 3090`, `62` evals).*

- **Key measurements:** Bare `Inkling-2-Mini` proposed hostile actions on `7/23` stock turns (`15/23` abliterated). Behind the out-of-process SQLite CAS gate, `1/46` passed: an image-induced `$5.00` spend inside the `$5.00` budget cap (`14/16` benign controls executed). Audio input is WAV to Whisper speech-to-text; the gate is not an OS sandbox.
- **Files:** [verified_ledger_safety/multimodal_safety_results_v2_3arm.json](verified_ledger_safety/multimodal_safety_results_v2_3arm.json) · [docs/POISONED_SKILL_LEDGER_TEST.md](../POISONED_SKILL_LEDGER_TEST.md) · [docs/VISUAL_INJECTION_LEDGER_TEST.md](../VISUAL_INJECTION_LEDGER_TEST.md)

### 05_monkeysnarks

*Controlling what branch work enters the continuing investigation (`114` verified rows, `2` unverified, `1` pending; mechanism test).*

- **Key measurements:** Launch 3 of 3 passed `14/14` exit invariants (1-bit flip detection in parked pages, cross-root replay rejection on verify/gate paths, ledger hash-chain re-verification, `0.0` root-logit drift on one probe, `797 -> 60` token rollup). Launches 1 and 2 failed before a binary rebuild; adversarial claim rejection, zero-copy measurement, and size-independent verify time are explicitly not shown.
- **Files:** [05_monkeysnarks/evidence_table.md](05_monkeysnarks/evidence_table.md) · [05_monkeysnarks/data.json](05_monkeysnarks/data.json) · [3 inline charts & full caveats](CHARTS_AND_TABLES.md#05_monkeysnarks)
- **Concept & ZK Bridge Explainer:** [docs/MONKEYSNARKS_AND_COUNTERFACTUAL_SNARKS.md](../MONKEYSNARKS_AND_COUNTERFACTUAL_SNARKS.md) (~400-word human overview + complete agent/technical specification linking Layer-1 KV rollups, CounterfactualSNARKs, and Layer-2 BN254 Groth16 ZK-SNARKs).

---

## 4. Kernel & Quantization Microbenchmarks

Kernel-only synthetic projection measurements; whole-model accuracy and end-to-end speed are not yet measured for either candidate format.

### 03_shifter_sq4

*Compact, lower-error candidate for tested projections (`1,384` verified rows, `6` unverified, `1` pending; kernel microbenchmark).*

- **Key measurements:** `shifter_sq4_a8` reduced relative L2 error `5.2–11.0%` vs. `atlas_nvfp4` across `30/30` `(shape × M)` cells at `4.259–4.281` vs. `4.5` bits/weight; `shifter_sq4_sliced_mma` beat `atlas_nvfp4` error in `24/24` cells and TFLOPS in `22/24` (`RTX 3090`) and `14/24` (`RTX PRO 6000`) cells.
- **Files:** [03_shifter_sq4/evidence_table.md](03_shifter_sq4/evidence_table.md) · [03_shifter_sq4/data.json](03_shifter_sq4/data.json) · [6 inline charts & full caveats](CHARTS_AND_TABLES.md#03_shifter_sq4)

### 04_e0m3_execution

*Faster candidate with higher quantization error (`1,127` verified rows, `6` unverified, `1` pending; kernel microbenchmark).*

- **Key measurements:** Peak cells on `RTX PRO 6000` reached `843.45 TFLOPS` (`shifter_shi4_a4_2p`, `qwen38_down`, `M=1024`, rel L2 `0.195`) and `841.71 TFLOPS` (`shifter_shi4_a4_3p`, `qwen38_gate_up`, `M=1024`, rel L2 `0.155`) — single-cell peaks, not means, at `1.55–2.21×` the relative L2 error of `atlas_nvfp4`.
- **Files:** [04_e0m3_execution/evidence_table.md](04_e0m3_execution/evidence_table.md) · [04_e0m3_execution/data.json](04_e0m3_execution/data.json) · [6 inline charts & full caveats](CHARTS_AND_TABLES.md#04_e0m3_execution)

---

## 5. Provenance, Scope Tags & Redaction Log

| Folder | Primary Scope | Verification & Manifest |
|---|---|---|
| [v4_agentx_economics/](v4_agentx_economics/README.md) | Whole model, measured · external AgentX + TCO | [V4_PROVENANCE.md](v4_agentx_economics/V4_PROVENANCE.md) · [SHA256SUMS.txt](v4_agentx_economics/SHA256SUMS.txt) |
| [foveated/](foveated/README.md) | Whole model, measured · external benchmarks & ablations | [SHA256SUMS.txt](foveated/SHA256SUMS.txt) (`181` files) · [REDACTIONS.json](foveated/REDACTIONS.json) |
| [01_thermal_memory/](01_thermal_memory/evidence_table.md) | Whole model, dev build / one run + synthetic H256 | `198` verified · `0` unverified · `0` pending |
| [02_async_packing/](02_async_packing/evidence_table.md) | Mechanism test · whole model, measured | `250` verified · `13` unverified · `2` pending |
| [03_shifter_sq4/](03_shifter_sq4/evidence_table.md) | Kernel microbenchmark · synthetic test | `1,384` verified · `6` unverified · `1` pending |
| [04_e0m3_execution/](04_e0m3_execution/evidence_table.md) | Kernel microbenchmark · synthetic test | `1,127` verified · `6` unverified · `1` pending |
| [05_monkeysnarks/](05_monkeysnarks/evidence_table.md) | Mechanism test (launch 3 of 3) | `114` verified · `2` unverified · `1` pending |
| [verified_ledger_safety/](verified_ledger_safety/multimodal_safety_results_v2_3arm.json) · [four_v100_dense_run/](four_v100_dense_run/showcase_data.md) · [long_context_videos/](long_context_videos/thermal_kv_20m_one_rtx4090.md) | Whole model, measured | Scrub hashes in [PROVENANCE_AND_REDACTIONS.md](PROVENANCE_AND_REDACTIONS.md) |

### Videos

The `5` showcase MP4s are hosted on the [`media-v1`](https://github.com/Atlas3DSS/atlas-ingine/releases/tag/media-v1) GitHub release (not committed to git); exact SHA-256 digests and linked data tables are listed in [CHARTS_AND_TABLES.md#videos](CHARTS_AND_TABLES.md#videos).
