# Foveated Multi-Eye & AgentX Serving Evidence

Verified measurements, harnesses, patches, and negative findings for foveated narrow-window execution, host-gated Eye-of-Sauron escalation, and external SemiAnalysis InferenceX `AgentX` multi-turn serving on single consumer GPUs. Every artifact hash is pinned in [SHA256SUMS.txt](SHA256SUMS.txt).

*Redactions: the user name, home and mount paths, host names, GPU serial identifiers, PCI addresses and job identifiers in these files are replaced by fixed placeholders (`user`, `~/`, `[local-disk]/`, `workstation`, `client-host`, `local_4090`, `GPU-[redacted]`, `[redacted-bus]`, `[job-id]`, `[lease-id]`). No line was removed and no number was changed. [REDACTIONS.json](REDACTIONS.json) lists the files and counts; sections 9 to 11 have a `MANIFEST.json` each. `SHA256SUMS.txt` describes the files as published; hashes stored inside receipts and manifests describe the files before redaction.*

## Quick-Find Directory

For the Master Evidence Directory see [../README.md](../README.md); for the `Qwen3.8-27B` 3-engine valid AgentX run and rented `B300` economics see [../v4_agentx_economics/README.md](../v4_agentx_economics/README.md).

### (A) Standard External Benchmarks

| Benchmark | Hardware & Headline | Section |
|---|---|---|
| **SemiAnalysis AgentX (`1× RTX 4090`)** | `4` valid runs (`900 s` & `3,600 s`, `783/783` OK, `87.1–100.0` out tok/s, max ISL `538,521`) | [§1 RTX 4090](#1-semianalysis-inferencex-agentx--single-rtx-4090-external-anti-psyop-benchmark) |
| **SemiAnalysis AgentX (`1× RTX PRO 6000`)** | Valid `189/189` (`900 s`, `166.10` out tok/s, `382 ms` p50 TTFT) & `463/482` (`3,600 s`, max ISL `584,995`) | [§1 PRO 6000](#single-rtx-pro-6000-blackwell-96-gb-vram--exact-dense-589k--44-gib-vram-park-4-gib-host-cgroup) |
| **AgentX Two-Engine Same-Model (`PRO 6000`)** | `atlas-ingine` NVFP4 (`166.10` tok/s, valid) vs. `llama.cpp` branch Q8_0 (`9.74` tok/s, not valid) | [§11 Two-Engine AgentX](#11-agentx-on-one-rtx-pro-6000-two-engines-same-model-1721) |
| **Live `100M`-Token NVMe Spill (`1× RTX 5090`)** | `104,857,600` tok, `24/24` at `100M` (`94/96` total), flat `19.44 GiB` VRAM, `899.13 GiB` NVMe, `704/704` CRC OK | [§9 Live 100M Run](#9-live-104857600-token-nvme-spill-run-on-one-rtx-5090-1653) · [§8 Overflow & 1M Audit](#8-100m-token-tier-3-nvme-spill-overflow-audit--1m-rtx-5090-calibration-1653) |
| **Official NVIDIA RULER `13/13` (`4K–256K`)** | `91.96%` (`4K–128K` mean), `82.60%` (`256K`) with `q_tail=24` (`1,248` prompts, `RTX 4090`) | [§10 RULER 13/13 (`q_tail=24`)](#10-ruler-1313-and-babilong-with-the-24-token-query-1720) · [§5 Prior 9/13 (`q_tail=256`)](#5-official-nvidia-ruler-4k262k-complete--913-task-subset) |
| **Official BABILong (`qa1..qa5`, `4K–256K`)** | `69.6%` (`64K`), `52.0%` (`128K`), `41.6%` (`256K`) with `q_tail=24` (`RTX 4090`) | [§10 BABILong (`q_tail=24`)](#10-ruler-1313-and-babilong-with-the-24-token-query-1720) · [§6 Full 4K–256K Baseline](#6-official-babilong-4k256k-complete--qa1qa5) |
| **Hurdle `0.5.0` + Claude Code (`1× V100`)** | `10/11` pass-expected + `5/5` controls (`86` turns, `69` tool calls, `142.9 tok/s` median) | [§7 Hurdle Agent Eval](#7-hurdle-togethercomputerhurdle050-agent-evaluation-against-local-ingine-serve-1652) |
| **Official SWE-bench Pro V2 (Go Subset)** | `1/12` gold-verified Go tasks single-shot on `RTX 4090` (`14/16` no-Docker Python excluded) | [§4 SWE-bench Pro V2](#4-official-swe-bench-pro-v2-external-repository-level-verification--gold-verified-go-subset) |

### (B) Internal Mechanism & Stress Ablations

| Subfolder | Mechanism Studied & Key Finding | Section & Primary Artifact |
|---|---|---|
| `code_diff_wide_test/` | Foveated multi-eye (`K=4`) + host-gated Eye-of-Sauron on `12` multi-file repo bugs (`10/12` both repro+fix at `2.77×` fewer prompt tokens) | [§2 Code-Diff Benchmark](#2-foveated-multi-eye--host-gated-eye-of-sauron-code-diff-benchmark) · [results](code_diff_wide_test/foveated_code_diff_results.json) |
| `compound_eye_8k/` | Narrow-fovea `8K` compound-eye (`K=4` GPU slots in `19.17 GiB`, blind Feynman SOH `22/24` vs. `19/24` 1-eye at `5M` on `V100`) | [§3 Compound-Eye 5M](#3-narrow-fovea-8k-compound-eye-k4-concurrent-gpu-slots--blind-feynman-soh-collapse-at-5000000-tokens) · [r2 eval](compound_eye_8k/v100_compound_eye_8k_5m_r2_eval.json) |
| `spykids_sky_escalation_1574/` | Bounded cloud-escalation Pareto sweep (`2K–16K` = `0` rescues vs. full context `+3` rescues to `4/12` on SWE-bench Pro Go) | [§4 Sky Escalation](#4-official-swe-bench-pro-v2-external-repository-level-verification--gold-verified-go-subset) · [pareto summary](spykids_sky_escalation_1574/pareto_summary.json) |
| `neighbor_sms_recovery_1580/` | Paired `64K`/`128K` BABILong recall-vs-quantization ablation (`q_tail=24` fix `45->58/92`; no measurable Q4_0 loss; Short-SMS dense `72/92`) | [§6 BABILong Ablation](#6-official-babilong-4k256k-complete--qa1qa5) · [summary](neighbor_sms_recovery_1580/summary.json) |

---

## 1. SemiAnalysis InferenceX AgentX — Single RTX 4090 (External Anti-Psyop Benchmark)

*Scope: WHOLE MODEL, MEASURED · EXTERNAL BENCHMARK (`agentx-harness==1.0.14`, date-pinned full corpus `semianalysis_cc_traces_weka_062126`, zero `--unsafe-override`, zero client truncation) · PATCHED OVER `main` `6792100` (patch [agentx_ignore_eos_plus_elastic_cache.patch](agentx_4090/agentx_ignore_eos_plus_elastic_cache.patch)).*

### Exact Model, Precision & Persistent Elastic Cache Retention Spec

- **Checkpoint:** `Inkling-2-Mini` (`satellitedown/Inkling-2-Mini-abliterated-ingine`, HF rev `cea73d67cd0e424c14c8b5cd276a9a2c2a5d7cbd`, weights `19.53 GB` sha256 `65e60f51…`, MTP drafter `635.8 MB` `7c3b6513…`, ablation `1.77 MB` `45686f11…`). Looped MoE (`48` visits = `6` prelude + `3×12` loop + `6` coda, `8` full-attention visits `per_pass`, `hidden=2304`, `128` experts).
- **Precision & Serving Flags:** Native **NVFP4** MoE experts; **`--dense-fp8`** (FP8 E4M3 row-scaled dense projections + `lm_head`); **`--kv-fp8`** (FP8 E4M3 active full-attention KV, BF16 SWA ring); **`--spec --spec-threshold 0.8`** (DSpark MTP active on dense `<=65,536` turns; elastic `>65,536` turns run eager single-token decode); `--no-vision --max-ctx 65536 --max-batch 1 --max-queue 256 --park-host-mb 24576`.
- **What the persistent cache retains (and exact trade-off):**
  - **Dense turns (`<=65,536` tok — `60` total warmup+profile turns, `89.29%` cached):** Full **FP8 E4M3** KV + **BF16** SWA prefix checkpoints in VRAM / pinned host RAM.
  - **Elastic turns (`>65,536` tok, up to `481,999` tok — `92` total warmup+profile turns, `91.18%` cached):** Host-RAM `ElasticParked` snapshot (capped by `--park-host-mb 24576`, exact `StateIdentity` + prefix match, snapped `~2,048` tok before `body_end`) storing (1) active GPU window (`<=49,152` FP8 full-KV rows + exact BF16 SWA ring + `active_lpos` + `last_obs_q`) and (2) cold `256`-tok pages quantized to **lossy Q4_0** (`9 KiB/tok`, `MSE ~0.012`) with per-page **CRC32C** + FP16 key-centroid/IDF index. Only the **Top-8 retrieved pages (`2,048` tok)** are rehydrated into VRAM per turn.
  - **Scope limit:** `AgentX` measures serving latency/throughput/cache-reuse on synthetic filler tokens matching Weka block structure; it does **not** measure downstream coding quality on Q4_0 compacted pages.

### Baseline Finding on Stock `main` (`6792100`)

Before adding persistent elastic session caching, stock `main` (`6792100` + `ignore_eos=true`, `--max-ctx 65536 --dense-fp8 --kv-fp8 --spec --no-vision --park-host-mb 24576 --max-queue 256`) served real multi-turn Claude Code prompts up to `437,812` tokens on one 24 GiB RTX 4090 with `0` OOMs (`20,970 / 24,564 MiB` VRAM), **but `generate_elastic_arm3()` allocated an ephemeral per-request `DeepMetalRamStore`**. Every turn above `65,536` tokens reported `cached=0` (`reuse=none`) and recomputed the full prompt (`17.7 s` at `67K`, `54.8 s` at `166K`, `114.3 s` at `315K`, `162.4–162.6 s` at `436K–438K` despite `>99%` shared prefix tokens), causing the 44-request AgentX warmup to stall past the `1800 s` grace period (`11/44` completed in `960 s`).

### Persistent Multi-Session Arm3 Elastic Prefix Cache (`6792100` + patch `e40c5766…`)

Adding bounded multi-session `ElasticParked` checkpointing in host RAM (strictly capped by `--park-host-mb 24576`, exact identity + prefix match, snapping ~2,048 tokens before `body_end` so trailing turn divergence preserves reuse) dropped a verified `143,034`-token Turn 2 from `44.665 s` to `1.628 s` TTFT (`27.4×` faster, `140,716` cached tokens, `132.1 tok/s` decode) and cleared the official `900 s` AgentX run cleanly:

| Metric (`c=4`, seed `42`, full `semianalysis_cc_traces_weka_062126`, zero `--unsafe-override`) | Vast 4090 `900 s` (Linux, `park=24G`) | Local 4090 `900 s` (WSL2, `park=16G`) | Vast 4090 **`3600 s`** (Linux, `park=24G`) | Local 4090 **`3600 s`** (WSL2, `park=16G`) |
|---|---|---|---|---|
| `submission_valid` | **`true`** (`104/104`, `0` err, `0%` ovf) | **`true`** (`94/94`, `0` err, `0%` ovf) | **`true`** (`294/294`, `0` err, `0%` ovf) | **`true`** (`291/291`, `0` err, `0%` ovf) |
| Input sequence length (ISL, tok) | `avg 104,808` · `max 481,999` | `avg 105,997` · `max 481,998` | `avg 144,998` · **`max 538,521`** | `avg 144,225` · **`max 538,521`** |
| Output sequence length (OSL, tok) | `avg 795` · `max 8,277` | `avg 856` · `max 8,277` | `avg 1,226` · **`max 26,571`** | `avg 1,087` · `max 15,919` |
| Actual server prompt cache read % | **`94.49%`** (`10.30M` / `97.15%` ceil) | **`94.10%`** (`9.38M` / `96.95%` ceil) | **`94.47%`** (`40.27M` / `97.09%` ceil) | **`94.45%`** (`39.64M` / `97.09%` ceil) |
| Server-log elastic `>65K` hit (`host_parked`) | **`91.18%`** (`92` turns) | **`91.50%`** (`87` turns) | **`94.09%`** (`211` turns) | **`94.07%`** (`208` turns) |
| Time to First Token (TTFT) | `p50 1,996 ms` · `avg 8,315 ms` | `p50 2,512 ms` · `avg 10,237 ms` | `p50 8,777 ms` · `avg 24,974 ms` (`88.8%` queued) | `p50 12,327 ms` · `avg 28,091 ms` (`88.9%` prof queued) |
| Inter-Token Latency (ITL) | **`p50 5.48 ms`** · `p99 7.42 ms` | **`p50 7.02 ms`** · `p99 10.63 ms` | **`p50 7.07 ms`** · **`p99 7.54 ms`** | **`p50 7.67 ms`** · `p99 9.29 ms` |
| Interactivity (`tok/s/user`) | **`avg 185.5`** (`p95 285.9`) | **`avg 171.7`** (`p95 262.3`) | **`avg 175.0`** (`p95 268.6`, `p99 316.9`) | **`avg 172.2`** (`p95 278.8`, `p99 328.6`) |
| Aggregate throughput (`in / out` tok/s) | `12,086 / 91.7` (`act 145.5`) | `10,714 / 86.5` (`act 132.5`) | **`11,835 / 100.0`** (`act 140.7`) | `11,562 / 87.1` (`act 129.3`) |
| Peak GPU VRAM / Temp / Power | `20,980 MiB` · `62 °C` · `303.5 W` | `21,389 MiB` · `74 °C` · `383.1 W` | `21,000 MiB` · `64 °C` · `305.6 W` | `22,088 MiB` · `75 °C` · `382.4 W` |

*Forensic audit notes (exact export fidelity):*
- Profiling runs report `0` errors (`0.00%` error rate) and `0%` context overflow across all 4 runs (`783/783` profiling requests OK). The `900 s` exports record `osl_mismatch_count = 1` and `branch_stats.children_truncated = 3`; the `3600 s` exports record `osl_mismatch_count = 2` (`-0.5%` mean) and `branch_stats.children_truncated = 16/16` from the AgentX trace driver. All runs record `warmup_metrics.error_request_count = 44` (`InvalidInferenceResultError` on AgentX's 44 warmup priming calls, excluded from profiling metrics and passing `submission_valid`).
- **Queue wait explains the `3600 s` TTFT shift:** Because `--max-batch 1` serializes `c=4` concurrent requests, like-for-like profiling-only server logs show `88.8%` (Vast `3600 s`) and `88.9%` (Local `3600 s`, `85.1%` including warmup) of total first-token wait is `queued=` wait (vs `73.2%` in `900 s`), not prefix recompute.
- An earlier local `r1` attempt inside a 36 GiB memory cgroup with `--park-host-mb 24576` hit `check_kv_admission` (>80% RAM guard) at `7/69` requests (`10.1%` > `10%` abort threshold) because dense and elastic park budgets each tracked `--park-host-mb`. Raising cgroup RAM to 58 GiB with `--park-host-mb 16384` (`r2`, above) cleared both `900 s` (`94/94`) and `3600 s` (`291/291`) with `0` errors.
- The stock `main` (`6792100`) diagnostic log ends at `1,020 s` (`11/44` warmup requests completed after `960 s` against the `1,800 s` warmup allowance).
*Raw exports:*
- Vast `900 s`: [profile_export_aiperf.json](agentx_4090/vast_4090_c4_900s_ecache/profile_export_aiperf.json) · [profile_export.jsonl](agentx_4090/vast_4090_c4_900s_ecache/profile_export.jsonl) · [antipsyop_receipt.json](agentx_4090/vast_4090_c4_900s_ecache/antipsyop_receipt.json)
- Local `900 s`: [profile_export_aiperf.json](agentx_4090/local_4090_c4_900s_ecache/profile_export_aiperf.json) · [profile_export.jsonl](agentx_4090/local_4090_c4_900s_ecache/profile_export.jsonl) · [antipsyop_receipt.json](agentx_4090/local_4090_c4_900s_ecache/antipsyop_receipt.json) · [gpu_telemetry.csv](agentx_4090/local_4090_c4_900s_ecache/gpu_telemetry.csv)
- Vast `3600 s`: [profile_export_aiperf.json](agentx_4090/vast_4090_c4_3600s_ecache/profile_export_aiperf.json) · [profile_export.jsonl](agentx_4090/vast_4090_c4_3600s_ecache/profile_export.jsonl) · [antipsyop_receipt.json](agentx_4090/vast_4090_c4_3600s_ecache/antipsyop_receipt.json) · [gpu_telemetry.csv](agentx_4090/vast_4090_c4_3600s_ecache/gpu_telemetry.csv)
- Local `3600 s`: [profile_export_aiperf.json](agentx_4090/local_4090_c4_3600s_ecache/profile_export_aiperf.json) · [profile_export.jsonl](agentx_4090/local_4090_c4_3600s_ecache/profile_export.jsonl) · [antipsyop_receipt.json](agentx_4090/local_4090_c4_3600s_ecache/antipsyop_receipt.json) · [gpu_telemetry.csv](agentx_4090/local_4090_c4_3600s_ecache/gpu_telemetry.csv)
- Runner & patch: [run_agentx_antipsyop.py](agentx_4090/run_agentx_antipsyop.py) · [agentx_ignore_eos_plus_elastic_cache.patch](agentx_4090/agentx_ignore_eos_plus_elastic_cache.patch).

### Single RTX PRO 6000 Blackwell (`96 GB` VRAM — Exact Dense `<=589K` + `44 GiB` VRAM Park, `<=4 GiB` Host Cgroup)

*Scope: WHOLE MODEL, MEASURED · EXTERNAL BENCHMARK (`agentx-harness==1.0.14`, `semianalysis_cc_traces_weka_062126`, `c=4`, seed `42`, zero `--unsafe-override`) · SINGLE RTX PRO 6000 BLACKWELL (`sm_120a`, CUDA `13.4.92`, `--max-ctx 589824 --dense-fp8 --kv-fp8 --spec --spec-threshold 0.8 --no-vision --park-mb 45056 --park-host-mb 0 --max-batch 1 --max-queue 256`; client load driver on client-host CPU over localhost SSH tunnel to stay inside workstation's `4 GiB` cgroup2 RAM cap). Hardware/tier difference vs RTX 4090: PRO 6000 runs exact dense FP8 attention across `<=589,824` tokens with `44 GiB` Tier-0 VRAM parking (`0` host-RAM parking), whereas RTX 4090 runs dense `<=65,536` + Elastic Arm3 Q4_0 + host-RAM parking.*

| Metric (`c=4`, seed `42`, `semianalysis_cc_traces_weka_062126`) | PRO 6000 **`900 s`** (`vram576k`) | PRO 6000 **`3600 s`** (`vram576k`, `att-49b5d2bf`) |
|---|---|---|
| `submission_valid` | **`true`** (`189/189` OK, `0` err, `0%` ovf) | **`true`** (`463` OK / `19` err [`3.94%`], `0%` ovf) |
| Input sequence length (ISL, tok) | `avg 94,938` · `max 495,859` | `avg 165,863` · **`max 584,995`** |
| Output sequence length (OSL, tok) | `avg 794` · `max 10,180` | `avg 1,222` · **`max 26,571`** |
| Actual server prompt cache read % | **`94.02%`** (`16.87M` / `97.10%` ceil) | **`92.77%`** (`71.25M` / `97.62%` ceil) |
| Time to First Token (TTFT) | **`p50 382.3 ms`** · `avg 4,523.5 ms` | **`p50 1,071.7 ms`** · `avg 8,652.9 ms` |
| Inter-Token Latency (ITL) | **`p50 2.85 ms`** · `p99 5.04 ms` | **`p50 3.06 ms`** · `p99 5.47 ms` |
| Interactivity (`tok/s/user`) | **`avg 350.7`** (`p95 459.3`, `p99 543.9`) | **`avg 328.7`** (`p95 439.4`, `p99 535.8`) |
| Aggregate throughput (`out / total` tok/s) | **`166.10` / `20,015.25`** (`act dec 299.9`) | **`157.10` / `21,488.96`** (`act dec 284.8`) |
| Peak GPU VRAM / Server RSS / Temp / Power | `76,341 MiB` · **`1.60 GiB`** (`1,639.8 MiB`) · `78 °C` · `505.6 W` | `76,327 MiB` · **`3.26 GiB`** (`3,336.4 MiB`) · `78 °C` · `509.0 W` |

*Forensic audit notes:*
- `osl_mismatch_count = 0` in both runs; `branch_stats.children_truncated = 17` (`900 s`) and `16` (`3600 s`) in the AgentX trace exports.
- The `19` errors in the `3600 s` run consist of `15` upfront `HTTP 400` refusals from `check_kv_admission` on prompts of `591,652..624,995` tokens (above `--max-ctx 589824`, where Elastic Arm3 required `~5.87–6.22 GiB` host RAM against `0.93–1.24 GiB` remaining inside workstation's `4 GiB` cgroup2 RAM cap) plus `4` `InvalidInferenceResultError` empty-stream events; `0` OOMs and `0` crashes occurred.
- *Raw exports:* [agentx_pro6000/SHA256SUMS.txt](agentx_pro6000/SHA256SUMS.txt) (`22/22` primary files; the 4 multi-MB 1 s timeslice dumps are omitted from git and remain SHA-256 pinned inside each `antipsyop_receipt.json`):
  - `900 s`: [profile_export_aiperf.json](agentx_pro6000/pro6000_c4_900s_vram576k/agentx_artifacts/profile_export_aiperf.json) · [profile_export.jsonl](agentx_pro6000/pro6000_c4_900s_vram576k/agentx_artifacts/profile_export.jsonl) · [antipsyop_receipt.json](agentx_pro6000/pro6000_c4_900s_vram576k/antipsyop_receipt.json) · [pro6000_config_notes.json](agentx_pro6000/pro6000_c4_900s_vram576k/pro6000_config_notes.json) · [gpu_telemetry.csv](agentx_pro6000/pro6000_c4_900s_vram576k/gpu_telemetry.csv)
  - `3600 s`: [profile_export_aiperf.json](agentx_pro6000/pro6000_c4_3600s_vram576k/agentx_artifacts/profile_export_aiperf.json) · [profile_export.jsonl](agentx_pro6000/pro6000_c4_3600s_vram576k/agentx_artifacts/profile_export.jsonl) · [antipsyop_receipt.json](agentx_pro6000/pro6000_c4_3600s_vram576k/antipsyop_receipt.json) · [pro6000_config_notes.json](agentx_pro6000/pro6000_c4_3600s_vram576k/pro6000_config_notes.json) · [gpu_telemetry.csv](agentx_pro6000/pro6000_c4_3600s_vram576k/gpu_telemetry.csv)

## 2. Foveated Multi-Eye + Host-Gated Eye-of-Sauron Code-Diff Benchmark

*Scope: WHOLE MODEL, MEASURED · 12 MULTI-FILE BUG CASES IN `~84K` CHARS (`~26K` TOK) REAL REPO CONTEXT · DETERMINISTIC SUBPROCESS `unittest` ORACLE (ZERO LLM-AS-JUDGE) · SINGLE LOCAL RTX 3090 (`Inkling-2-Mini`, `temp=0.0`).*

Each case places a subtle production-class bug (all existing tests pass on buggy `t*`) inside a multi-file repository snapshot. A repro test counts ONLY if it fails on buggy `t*` AND passes on clean reference; a fix counts ONLY if it passes all existing tests AND a hidden held-out verifier test.

- **Arm A (`monolithic_wide`):** Single unverified wide pass (`~26K` prompt tokens/case).
- **Arm B (`foveated_narrow_k4`):** 4 role-locked narrow-fovea eyes (contract audit, invariant/edge-case audit, repro test synthesis, counterfactual patch; `~2.7K` prompt tokens total across all 4 eyes).
- **Arm C (`host_adaptive_zoom` — Narrow → Host-Gated Eye of Sauron):** Runs Arm B narrow eyes first; ONLY when the deterministic host verifier fails (blind to hidden tests) does the host invoke full-context **Eye-of-Sauron escalation**, and even the Great Eye is SNARK-gated (`commit-or-keep`) by the host verifier.

| Arm | Valid Repro | Verified Fix | Both Repro + Fix | Total Prompt Tokens | Wall Time | Roll-Ups |
|---|---:|---:|---:|---:|---:|---:|
| **Arm A (`monolithic_wide`)** | `10/12` | `11/12` | `9/12` | `312,434` (`26,036`/case) | `108.53 s` | — |
| **Arm B (`foveated_narrow_k4`)** | `9/12` | `11/12` | `9/12` | **`32,355` (`9.66×` fewer)** | **`70.15 s` (`1.55×` faster)** | `0` |
| **Arm C (`host_adaptive_zoom` + Eye of Sauron)** | **`10/12`** | **`11/12`** | **`10/12` (best)** | **`112,970` (`2.77×` fewer)** | **`102.18 s`** | `3/12` |

**Honest failures & limits:**
- All three arms failed to fix `C01_banned_tokens_cap_truncation` (`MAX_BANNED_TOKENS = 4` vs 5 `stop_ids`).
- Arm B caught `C10_lru_eviction_inverted` and `C12_token_bucket_subsecond_drift` repro tests that Arm A missed in wide context, but missed `C05` and `C09` repros in narrow mode; Arm C's host-gated Eye-of-Sauron roll-up rescued `C05` while still failing `C09` repro (`fix=1`, `repro=0`).
- *Raw artifacts:* [foveated_code_diff_results.json](code_diff_wide_test/foveated_code_diff_results.json) · [foveated_code_diff_eval.py](code_diff_wide_test/foveated_code_diff_eval.py).

## 3. Narrow-Fovea 8K Compound-Eye (`K=4` Concurrent GPU Slots + Blind Feynman SOH Collapse) at 5,000,000 Tokens

*Scope: WHOLE MODEL, MEASURED · DEVELOPMENT BUILD · SINGLE TESLA V100 32 GB (`sm_70`) · SEALED 5M PACK.*

- **Run `r2` ([v100_compound_eye_8k_5m_r2_eval.json](compound_eye_8k/v100_compound_eye_8k_5m_r2_eval.json), sha256 `952915ac…`):** Fixed `r1`'s 1-line `have_saved_q` guard (`if (!v4_compare_specs.empty() || ce_k >= 2)`) and executed all `K=4` concurrent 8K GPU slots across all 24 sealed 5M probes:
  - **Footprint & speed:** `K=4` distinct GPU KV slots allocated simultaneously in `19.166 GiB` (`18.070 GiB` 1-eye → **`+1.096 GiB`** for 3 extra concurrent eyes; `0.232 GiB` active KV per eye; **`92.29 tok/s`** standalone decode @ 5M vs `72.26 tok/s` at 64K = `1.28×` faster; `0` swap).
  - **Blind collapse accuracy (out of 24 sealed 5M probes):**
    - 1-eye 8K baseline (`eye0`, v5 base): **`19/24`** (`12/12` exact needle, `3/6` dead-end basin, `4/6` multi-hop)
    - Naive `max_conf` collapse: **`19/24`** (`+0`)
    - Naive majority vote (`maj`): **`21/24`** (`+2`)
    - **Blind Feynman SOH amplitude (`soh_amplitude`):** **`22/24` (`+3`)** — rescued all `3/3` dead-end basin misses (`6/6` basin, `12/12` needle, `4/6` multi-hop), matching `100%` of the diagnostic any-eye ceiling (`22/24`, upper-bound diagnostic only, not a blind score).
    - **Blind Feynman SOH margin (`soh_margin`):** **`22/24` (`+3`)**
  - **Honest per-eye attribution & limits:** Per-eye solo scores were `eye0=19/24`, **`eye1 (v5_synergy: oasis=0.50 + txt_pool=0.50) = 22/24`**, `eye2=19/24`, `eye3=19/24` (mean `11.4` unique pages in union). Blind SOH cleanly selected `eye1`'s correct trajectory over 3 dissenting eyes (`22/24` vs `19/24` `maxConf` and `21/24` majority), but did **not** exceed `eye1`'s solo score, and the 2 remaining multi-hop misses (`non_needle_multihop_p0`, `p4`) remained missed across all 4 eyes. Probe wall time across 4 sequential eyes was `26.5 s/probe`.
- **Run `r1` ([v100_compound_eye_8k_5m_r1_eval.json](compound_eye_8k/v100_compound_eye_8k_5m_r1_eval.json), preserved historical failure):** Confirmed `+1.096 GiB` VRAM and `92.56 tok/s` decode (`19/24` 1-eye), with `"compound_eye": null` due to the `have_saved_q` guard bug fixed in `r2`.

## 4. Official SWE-bench Pro V2 (External Repository-Level Verification — Gold-Verified Go Subset)

*Scope: WHOLE MODEL, MEASURED · EXTERNAL BENCHMARK (`ScaleAI/SWE-bench_Pro`, `default` config, `642` V2 test tasks) · SINGLE RTX 4090 (`Inkling-2-Mini`, `temp=0.0`, single-shot `SEARCH/REPLACE`, `enable_thinking=False`).*

- **Double gold-patch environment gate (zero false-negative confounds):** Every task entering the Go benchmark passed BOTH `base_commit + test_patch -> FAIL` AND `base_commit + gold_patch + test_patch -> PASS (rc == 0)` natively via `go test` across `future-architect/vuls`, `navidrome/navidrome`, and `flipt-io/flipt` (`12/13` scanned passed gold gate; `1` `flipt` task skipped).
- **Results (`12/12` gold-verified Go tasks):**
  - **Arm A (`monolithic_wide`, `~48.8K` tok/task):** **`1/12` (`8.33%`)** resolved (`navidrome-09ae41a2`), `586,001` total prompt tokens (`10/12` replies produced `0` parseable `SEARCH/REPLACE` edits; `go test` ran on `2/12`).
  - **Arm B (`foveated_spykids_eos`, `K=4` blind eyes + blind `go build` gate + Eye-of-Sauron):** **`1/12` (`8.33%`)** resolved (`navidrome-09ae41a2`), `794,666` total prompt tokens (`6/12` replies produced parseable edits — `3×` Arm A — while `6/12` had `0` parseable edits; `12/12` triggered Eye-of-Sauron because single-shot blind eyes did not reach cross-eye consensus without multi-turn tool/test feedback).
  - *Honest measurement note:* Because raw model text was not persisted on parse misses, `1/12` reflects single-shot edit-format/truncation compliance (`10/12` Arm A and `6/12` Arm B had `0` applied edits) as much as underlying bug-solving ability.
- **Honest Python no-Docker audit ([python_nodocker_gold_verify_audit.json](swebench_pro_v2/python_nodocker_gold_verify_audit.json)):** An initial native Python 3.12 run without SWE-bench Pro's per-repo Docker containers scanned `55` tasks (`ansible`, `qutebrowser`, `openlibrary`); our mandatory gold-patch audit proved only `2/16` passed even with the gold patch (`14/16` failed gold due to missing Python 3.11 / `pytest-qt` Docker dependencies; `0/2` solved single-shot by the local model). Those 14 confounded tasks are excluded from scores and archived transparently.
- **Bounded Sky-Escalation Pareto Sweep (`#1574`, [spykids_sky_escalation_1574/pareto_summary.json](spykids_sky_escalation_1574/pareto_summary.json)):** Escalating the `11` unsolved Go tasks from the local model (`1/12` retained with monotonic `commit-or-keep`, `0` regressions) to `anthropic/claude-sonnet-4.6` under bounded prompt budgets (`B_2048`, `B_4096`, `B_8192`, `B_16384`) yielded **`0` incremental rescues** (`1/12` across all four bounded arms, `37,588..184,793` Sky tokens, `$0.35..$0.95` USD), whereas `full_context` reached **`4/12`** (`+3` rescues, `563,353` Sky tokens, `$2.14` USD, `$0.71/rescue`). Bounded micro-escalations `<=16K` did not carry enough cross-file context for single-shot repository patches.
- *Raw artifacts:* [go_4090_summary.json](swebench_pro_v2/go_4090_summary.json) · [go_4090_tasks.jsonl](swebench_pro_v2/go_4090_tasks.jsonl) · [python_nodocker_gold_verify_audit.json](swebench_pro_v2/python_nodocker_gold_verify_audit.json) · [spykids_sky_escalation_1574/pareto_summary.json](spykids_sky_escalation_1574/pareto_summary.json) · [spykids_sky_escalation_1574/pareto_tasks.jsonl](spykids_sky_escalation_1574/pareto_tasks.jsonl) · [spykids_sky_escalation_1574/SHA256SUMS.txt](spykids_sky_escalation_1574/SHA256SUMS.txt).

## 5. Official NVIDIA RULER (`4K..262K` Complete — 9/13-Task Subset)

*Superseded for the 24-token query and the full 13 tasks by [section 10](#10-ruler-1313-and-babilong-with-the-24-token-query-1720). The run below is the earlier one, with the 256-token query.*

*Scope: WHOLE MODEL, MEASURED · EXTERNAL BENCHMARK (`NVIDIA/RULER` commit `db43f92f`, official `string_match_all`/`string_match_part`, `9/13`-task subset × `16` samples/length × `6` lengths = `864` prompts, `0` errors) · SINGLE RTX 4090 (`Inkling-2-Mini` `--max-ctx 65536 --dense-fp8 --kv-fp8`, `temp=0.0`, `enable_thinking=False`). Note: `9/13` tasks evaluated (`niah_multikey_2`, `niah_multikey_3`, `niah_single_3` omitted from this run; `cwe` skipped because upstream `english_words.json` is an LFS stub in shallow clones); `65,536` blends `133` Elastic prompts (`>65,536` actual tok) with `11` Dense `fwe` prompts (`<=65,536` actual tok).*

| Target Length | Regime (`>65,536` = Elastic Arm3) | Mean (9 tasks) | `niah_s1` | `niah_s2` | `mk_1` | `mval` | `mq` | `vt` | `fwe` | `qa_1` | `qa_2` | Avg Lat |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`4,096`** (`avg 4.0K`) | `100%` Dense (`144/144`) | **`94.44%`** | `100.0` | `100.0` | `100.0` | `100.0` | `100.0` | `100.0` | `93.8` | `93.8` | `62.5` | `0.62 s` |
| **`16,384`** (`avg 17.2K`) | `100%` Dense (`144/144`) | **`92.55%`** | `100.0` | `100.0` | `100.0` | `100.0` | `100.0` | `97.5` | `97.9` | `75.0` | `62.5` | `2.31 s` |
| **`32,768`** (`avg 34.6K`) | `100%` Dense (`144/144`) | **`93.06%`** | `100.0` | `100.0` | `100.0` | `100.0` | `100.0` | `100.0` | `93.8` | `75.0` | `68.8` | `4.79 s` |
| **`65,536`** (`avg 69.7K`) | **`92.4%` Elastic** (`133` El + `11` Dense `fwe`) | **`79.83%`** | **`100.0`** | `81.2` | `75.0` | `78.1` | `82.8` | **`95.0`** | **`100.0`** | `50.0` | `56.2` | `19.85 s` |
| **`131,072`** (`avg 140.5K`) | **`100%` Elastic** (`144/144`) | **`62.38%`** | **`100.0`** | `56.2` | `62.5` | `37.5` | `40.6` | **`100.0`** | **`89.6`** | `25.0` | `50.0` | `45.32 s` |
| **`262,144`** (`avg 281.2K`) | **`100%` Elastic** (`144/144`) | **`57.89%`** | **`100.0`** | `62.5` | `56.2` | `35.9` | `29.7` | **`95.0`** | **`97.9`** | `12.5` | `31.2` | `99.17 s` |

- **Mechanistic finding:** Past the `65,536` Elastic Arm3 threshold, structured synthetic needle/tracking/frequency retrieval holds near ceiling through `281K` actual tokens (`niah_s1 = 100.0%`, `vt = 95.0%`, `fwe = 97.9%`), whereas dense-prose multi-needle and QA tasks (`mval`, `mq`, `qa_1`, `qa_2`) drop under single-shot Top-8 (`2,048`-tok) Q4_0 retrieval.
- *Raw artifacts:* [ruler_4k_262k_summary.json](ruler_4090/ruler_4k_262k_summary.json) · [ruler_4k_262k_samples.jsonl](ruler_4090/ruler_4k_262k_samples.jsonl) · [ruler_4k_65k_summary.json](ruler_4090/ruler_4k_65k_summary.json) · [ruler_4k_65k_samples.jsonl](ruler_4090/ruler_4k_65k_samples.jsonl).

## 6. Official BABILong (`4k..256k` Complete — `qa1..qa5`)

*The `64k..256k` rows with the 24-token query are in [section 10](#10-ruler-1313-and-babilong-with-the-24-token-query-1720). The run below is the earlier one, with the 256-token query.*

*Scope: WHOLE MODEL, MEASURED · EXTERNAL BENCHMARK (`RMT-team/babilong`, `qa1..qa5` × `25` samples/cell × `6` lengths = `750` prompts, `0` errors) · SINGLE RTX 4090 (`Inkling-2-Mini` `--max-ctx 65536 --dense-fp8 --kv-fp8`, `temp=0.0`, `enable_thinking=False`).*

| Target Length | Regime (`>65,536` = Elastic Arm3) | Mean (`qa1..qa5`) | `qa1` | `qa2` | `qa3` | `qa4` | `qa5` | Avg Prompt Tok | Avg Lat |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`4k`** | `100%` Dense (`125/125`) | **`78.40%`** | `100.0` | `48.0` | `64.0` | `88.0` | `92.0` | `4,068` | `0.66 s` |
| **`16k`** | `100%` Dense (`125/125`) | **`74.40%`** | `88.0` | `48.0` | `60.0` | `88.0` | `88.0` | `16,592` | `2.48 s` |
| **`32k`** | `100%` Dense (`125/125`) | **`69.60%`** | `96.0` | `48.0` | `32.0` | `80.0` | `92.0` | `33,165` | `5.06 s` |
| **`64k`** | `33` Dense (`87.88%`) / `92` Elastic (`46.74%`) | **`57.60%`** | `60.0` | `44.0` | `36.0` | `68.0` | `80.0` | `66,375` | `16.29 s` |
| **`128k`** | `100%` Elastic (`125/125`) | **`42.40%`** | `36.0` | `36.0` | `32.0` | `28.0` | `80.0` | `132,702` | `43.07 s` |
| **`256k`** | `100%` Elastic (`125/125`) | **`31.20%`** | `48.0` | `16.0` | `24.0` | `16.0` | `52.0` | `264,157` | `90.29 s` |

- **Boundary isolation at `64k`:** Within the exact same `64k` length bucket, the `33` prompts fitting on-card (`<=65,536` tok, Dense FP8 KV) scored **`87.88%`** while the `92` prompts spilling to Elastic Arm3 (`>65,536` tok, single-shot Top-8 Q4_0 retrieval) scored **`46.74%`**.
- **Paired `64k`/`128k` Recall-vs-Quantization Ablation, `q_tail = 24` Fix, and Short-SMS (`#1580`, local RTX 4090, `602` total evaluations, `0` errors):**
  - The raw `87.88%` vs `46.74%` split conflated Elastic retrieval with task-mix skew (`57.6%` of the 33 shorter prompts were `qa4`/`qa5` vs `33.7%` of the 92 Elastic prompts). Running exact paired Dense FP8 (`--max-ctx 73728 --strict-dense`) on the exact same `92` prompts scored **`59/92` (`64.13%`)**, isolating the true task-matched Elastic cliff to **`-15.22 pts`** (`64.13% -> 48.91%`, `45/92`).
  - **`q_tail = 24` default fix (`generator.cpp`):** Shrinking the Arm3 query-tail probe from `256` to `24` tokens closed the paired `64k` BABILong gap (`45 -> 58` of `92`, `48.91% -> 63.04%`, `16` rescued / `3` lost, `p=0.004`, `-0.34 s` faster; chosen and scored on the same 92 prompts; RULER and `256k` not yet re-run). Single-hop `qa1` (`50% -> 80%`) and `qa4` (`56.25% -> 93.75%`) drove the gain, while multi-hop `qa2` (`0` net delta) and `qa3` (`0` net delta) remained flat.
  - **No measurable Q4_0 quantization loss:** Top-128 Q4_0 (`63/92` = `68.48%`) vs paired Dense FP8 (`59/92` = `64.13%`, `p=0.29`) shows no measurable quantization loss; recall loss at stock Top-8 explains the cliff.
  - **Short-SMS 2-Hop Neighbor Consensus (separate dense reading path):** Reached `72/92` (`78.26%`) cascaded monotonic / `71/92` (`77.17%`) standalone at `64k` (`16.04 s` standalone avg) and `18/25` (`72.0%`) primary / `19/25` (`76.0%`) conservative vs `16/25` (`64.0%`) stock Elastic at `128k`. Short-SMS runs `kv_mode=dense` across 4 windows (a separate reading path, not an elastic parked-page repair).

| Arm (`64k` exact paired `n=92` prompts, RTX 4090) | `kv_mode` | Score | `qa1` | `qa2` | `qa3` | `qa4` | `qa5` | Avg Lat |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Stock Elastic Arm3 (Top-8 Q4_0, `q_tail=256`) | `elastic-arm3` | `45/92` (`48.91%`) | `50.0` | `36.4` | `31.6` | `56.2` | `80.0` | `17.94 s` |
| Elastic Arm3 Top-32 Q4_0 (`q_tail=256`) | `elastic-arm3` | `54/92` (`58.70%`) | `55.0` | `40.9` | `42.1` | `87.5` | `80.0` | `18.39 s` |
| **Elastic Arm3 `q_tail=24` (Top-8 Q4_0, new default)** | `elastic-arm3` | **`58/92` (`63.04%`)** | `80.0` | `36.4` | `31.6` | `93.8` | `86.7` | **`17.60 s`** |
| Paired Dense FP8 Ceiling (`--max-ctx 73728 --strict-dense`) | `dense` | `59/92` (`64.13%`) | `75.0` | `45.5` | `31.6` | `87.5` | `93.3` | `9.89 s` |
| Elastic Arm3 Top-128 Q4_0 (`q_tail=256`) | `elastic-arm3` | `63/92` (`68.48%`) | `80.0` | `54.5` | `31.6` | `93.8` | `93.3` | `24.42 s` |
| Short-SMS 2-Hop Neighbor Consensus (standalone / cascaded) | `dense` (4 win) | `71/92` (`77.17%`) / `72/92` (`78.26%`) | `100.0` | `40.9` | `63.2` | `100.0` | `100.0` | `16.04 s` |

- *Raw artifacts:* [babilong_4k_256k_summary.json](babilong_4090/babilong_4k_256k_summary.json) · [babilong_4k_256k_samples.jsonl](babilong_4090/babilong_4k_256k_samples.jsonl) · [neighbor_sms_recovery_1580/summary.json](neighbor_sms_recovery_1580/summary.json) · [neighbor_sms_recovery_1580/samples.jsonl](neighbor_sms_recovery_1580/samples.jsonl) · [neighbor_sms_recovery_1580/SHA256SUMS.txt](neighbor_sms_recovery_1580/SHA256SUMS.txt).

## 7. Hurdle (`togethercomputer/hurdle@0.5.0`) Agent Evaluation Against Local `ingine-serve` (`#1652`)

*Scope: WHOLE MODEL, MEASURED · EXTERNAL HARNESS (`togethercomputer/hurdle@0.5.0`, commit `acd0e7a5`, `claude 2.1.333`) · SINGLE TESLA V100 32 GB (`Inkling-2-Mini`, `--max-ctx 65536 --dense-fp8 --kv-fp8 --spec --spec-threshold 0.8 --temperature 0`, `142.9 tok/s` median decode across `105` completions) · RUN VIA A PROXY (`286` lines, folding Claude Code's inline `role: "system"` messages) AND A PATCH TO TWO HARNESS FILES (`8` added, `3` removed, enabling custom local base URLs).*

- **Headline result:** **`10/11`** meant-to-pass tasks passed + **`5/5`** designed-fail/incomplete/advisory controls matched expectation (**`15/16`** designed-matrix match; **`14/14`** on unmodified upstream suites `copy-message`, `concurrency-smoke`, `kitchen-sink`, **`9/9`** on upstream pass-designed tasks; `86` turns, `69` tool calls, `100/100 HTTP 200`).
- **Three `ingine-serve` protocol gaps exposed by the run (fixed in this release):**
  1. `native/src/serve/anthropic.cpp` rejected Claude Code `2.1.333`'s inline `messages[i].role == "system"` blocks with HTTP `400` (`85/85` turns hit the proxy shim). Fixed by folding inline `role: "system"` messages into the leading system prompt.
  2. `native/src/serve/chat_server.cpp` bypassed prefix caching on all `85/85` `/v1/messages` turns (`cached=0`, `reuse=none` despite `84–96%` `render_reused`) because Claude Code sends `x-api-key` and `metadata.user_id`. Fixed by routing `/v1/messages` credentials/user IDs into SHA-256 tenant-scoped cache namespaces instead of blanket bypass.
  3. `native/src/serve/openai.cpp` ignored Together/Hurdle `reasoning: {"enabled": false}`, causing `local-api-basic` (`max_tokens: 64`) to burn all `64` tokens in `reasoning_content` (`content: ""`, `finish_reason: "length"`). Fixed to map `reasoning.enabled` / `reasoning.effort` alongside `enable_thinking`.
- **Remaining gap:** Codex CLI `0.172.0` requires OpenAI `/v1/responses` (not yet implemented in `ingine-serve`).
- *Raw artifacts:* [hurdle_1652/report.md](hurdle_1652/report.md) · [hurdle_1652/summary.json](hurdle_1652/summary.json) · [hurdle_1652/per_task_results.csv](hurdle_1652/per_task_results.csv) · [hurdle_1652/SHA256SUMS.txt](hurdle_1652/SHA256SUMS.txt) (`62/62`).

## 8. 100M-Token Tier-3 NVMe Spill Overflow Audit & 1M RTX 5090 Calibration (`#1653`)

*The live run at 104,857,600 tokens is in [section 9](#9-live-104857600-token-nvme-spill-run-on-one-rtx-5090-1653). The checks below came before it.*

*Scope: CPU OVERFLOW & INDEX PROOF (`400,000` pages / `102.4M` tokens) + LIVE RTX 5090 1M TIER-3 NVME SPILL SMOKE (`eval_thermal_kv_1021`, `Inkling-2-Mini`, `--ram-q4-cap-gib 0`, `--prefill-chunk 3072`).*

- **CPU overflow & speed verification (`model_thermal_kv_100m_overflow_cpu`, `4/4` suites PASS):**
  - 64-bit `off_t` + `INT64_MAX` pre-write guard verified with real `DeepMetalRamStore` spill across `4.16 GiB` (`1,850` pages > `UINT32_MAX`, 1-bit corruption fails closed) plus sparse `pwrite`/`pread`/CRC32C at `878.91 GiB` (`400,000` pages).
  - Runtime-detected x86-64 SSE4.2 Castagnoli CRC32C (`12.21 GB/s`) and 65,536-entry `fp16_bits_to_f32` LUT verified bit-identical; `390,625`-page Stage-1 coarse scan measured `63.2 ms` on 16 CPU threads.
  - `tools/build_thermal_kv_1021_pack.py` fixed for `>4` scales (expanded to 48 unique entities, `>=1024`-tok injection spacing, `--multi-depth-final-scale`).
- **Live RTX 5090 `1M` Tier-3 NVMe spill smoke (`--ram-q4-cap-gib 0`):**
  - `64K/32K` active window: **`24/24`** passed, `9,144 tok/s` prefill (`109.4 s`), `37.3 s` compaction, `8.06 GiB` spilled (`0` CRC errors), `19.44 GiB` peak VRAM, `6.54 GiB` RSS, `235.9 tok/s` decode; live GPU `100,000,000` vs `100,000,001` FP64 `tau` check passed (`kpos_delta=1`, finite & distinct logits).
  - `16K/8K` active window: **`22/24`** passed, `11,316 tok/s` prefill (`88.4 s`), `26.9 s` compaction, `8.40 GiB` spilled (`0` CRC errors), `18.69 GiB` peak VRAM, `2.55 GiB` RSS, `263.1 tok/s` decode.
- *Raw artifacts:* [thermal_kv_100m_1653/code_audit_100m.md](thermal_kv_100m_1653/code_audit_100m.md) · [thermal_kv_100m_1653/cpu_overflow_test_output.txt](thermal_kv_100m_1653/cpu_overflow_test_output.txt) · [thermal_kv_100m_1653/smoke_1m_64k_eval.json](thermal_kv_100m_1653/smoke_1m_64k_eval.json) · [thermal_kv_100m_1653/smoke_1m_16k_eval.json](thermal_kv_100m_1653/smoke_1m_16k_eval.json) · [thermal_kv_100m_1653/smoke_1m_compare.log](thermal_kv_100m_1653/smoke_1m_compare.log) · [thermal_kv_100m_1653/SHA256SUMS.txt](thermal_kv_100m_1653/SHA256SUMS.txt).

## 9. Live 104,857,600-Token NVMe Spill Run on One RTX 5090 (`#1653`)

*Scope: WHOLE MODEL, MEASURED · ONE RUN · SYNTHETIC TEST (a deterministic filler stream with `264` planted spans and `96` questions, not natural prose) · SINGLE RTX 5090 32 GB on a rented host with `124 GiB` RAM · `main` at `965944c`, evaluation program `eval_thermal_kv_1021` (one arm, `Arm3_Thermal_Ledger_DeepMetal`, no baseline arm, not through `ingine-serve`). The four lengths are checkpoints of one stream, not four runs.*

| Length (tokens) | Right of 24 | GPU memory | Host RAM peak | Pages on NVMe | Mean page search | Decode probe (128 tok) |
|---:|---:|---:|---:|---:|---:|---:|
| `1,048,576` | `24` | `19.44 GiB` | `6.92 GiB` | `8.64 GiB` | `216.6 ms` | `249.08 tok/s` |
| `10,485,760` | `24` | `19.44 GiB` | `9.23 GiB` | `89.47 GiB` | `36.2 ms` | `243.64 tok/s` |
| `52,428,800` | `22` | `19.44 GiB` | `19.48 GiB` | `449.31 GiB` | `54.4 ms` | `239.07 tok/s` |
| `104,857,600` | `24` | `19.44 GiB` | `32.30 GiB` | `899.13 GiB` | `75.3 ms` | `229.47 tok/s` |

- `94 / 96` over the four lengths; at `104,857,600` tokens `8 / 8` early, `8 / 8` middle and `8 / 8` late in the stream. Both misses are three-step questions at `52,428,800` tokens: one had every page it needed and still answered wrong, one ran out of its `8`-page budget.
- `704 / 704` page checksums passed on the questions (`0` checksum or I/O errors). The run took `16,371.0 s` (`4 h 32 min 51 s`) end to end: `11,605.5 s` (`3 h 13 min`) of prefill at `9,035.2 tok/s` and `3,878.6 s` (`1 h 04 min`) writing pages to the drive. A question at the last length took `0.464 s` start to finish. The decode probe excludes page search and the question's own prefill.
- *Files:* [VERDICT_REPORT.md](thermal_kv_100m_rtx5090/VERDICT_REPORT.md) · [thermal_kv_100m_rtx5090_eval.json](thermal_kv_100m_rtx5090/thermal_kv_100m_rtx5090_eval.json) · [sanity_1m_eval.json](thermal_kv_100m_rtx5090/sanity_1m_eval.json) · [MANIFEST.json](thermal_kv_100m_rtx5090/MANIFEST.json) · [SHA256SUMS.txt](thermal_kv_100m_rtx5090/SHA256SUMS.txt). The evaluation program uses its own copy of the retrieval code, checked bit-identical to the server's on CPU ([cpu_eval_retrieval.log](thermal_kv_100m_rtx5090/cpu_eval_retrieval.log)). The question pack and the rental provider's receipts are not published (the report states the rental price); `MANIFEST.json` lists what was redacted.

## 10. RULER `13/13` and BABILong with the 24-Token Query (`#1720`)

*Scope: WHOLE MODEL, MEASURED · EXTERNAL BENCHMARKS (`NVIDIA/RULER` `db43f92f`, all `13` tasks × `16` prompts × `6` lengths = `1,248` prompts; `RMT-team/babilong`, `qa1..qa5` × `25` prompts × `3` lengths = `375` prompts; `0` errors) · RTX 4090 24 GB cards (`4K..64K` and BABILong on `b7a31d3` with `INGINE_ELASTIC_Q_TAIL=24`; RULER `128K` and `256K` on `c1c110d` plus a read-only logging patch, three rented cards).*

| | `4K` | `16K` | `32K` | `64K` | `128K` | `256K` |
|---|---:|---:|---:|---:|---:|---:|
| RULER, 13 tasks, 24-token query | `96.15` | `94.70` | `94.90` | `89.47` | `84.56` | `82.60` |
| RULER, the 9 tasks of section 5, 24-token query | `94.44` | `92.55` | `93.06` | `90.76` | `86.59` | `84.46` |
| RULER, the 9 tasks of section 5, 256-token query | `94.44` | `92.55` | `93.06` | `79.83` | `62.38` | `57.89` |
| BABILong, 24-token query | — | — | — | `69.60` | `52.00` | `41.60` |
| BABILong, 256-token query (section 6) | — | — | — | `57.60` | `42.40` | `31.20` |

- The query length was chosen on the `92` BABILong prompts at `64k` that exceed the window (section 6). RULER and BABILong at `128k` and `256k` were not used to choose it.
- Mean of the 13 tasks over `4K..128K`: `91.96`. On the same five-length mean, eight rows of the published table (`500` prompts a task, with `8K`, without `256K`) are higher: `Jamba-1.5-large` `95.92`, `Gemini-1.5-Pro` `95.78`, `Qwen2.5-14B-Instruct-1M` `94.82`, `Qwen3-235B-A22B` `94.62`, `Qwen3-14B` `93.92`, `Jamba-1.5-mini` `93.56`, `Qwen3-32B` `93.28`, `EXAONE-4.0-32B` `92.74`. `Qwen2.5-7B-Instruct-1M` is `91.14` and `Qwen3-30B-A3B` `90.50`. The README figure draws seven selected rows of that table (`87.24` to `95.78`) and seven selected models from the public BABILong result files; at `16` and `25` prompts a cell, rows within a few points of ours cannot be told apart.
- Where it still falls: `cwe` `45.00` at `128K` and `51.25` at `256K`; `niah_multikey_3` `75.00`, `75.00` and `68.75` at `64K`, `128K` and `256K`. Worse than with the 256-token query: RULER `qa_2` at `64K` (`56.25` to `50.00`) and `vt` at `128K` (`100.00` to `97.50`); BABILong `qa3` at `128k` (`32.0` to `28.0`). BABILong gained `50` answers and lost `10` over the `375` prompts.
- *Files:* [report.md](gold1_ruler13_babilong_qtail24/report.md) · [gold1_summary.json](gold1_ruler13_babilong_qtail24/gold1_summary.json) · [ruler13_4k_256k_qtail24_summary.json](gold1_ruler13_babilong_qtail24/ruler13_4k_256k_qtail24_summary.json) · [babilong_64k_256k_qtail24_summary.json](gold1_ruler13_babilong_qtail24/babilong_64k_256k_qtail24_summary.json) · [MANIFEST.json](gold1_ruler13_babilong_qtail24/MANIFEST.json) · [SHA256SUMS.txt](gold1_ruler13_babilong_qtail24/SHA256SUMS.txt). Per-sample files are not published.

## 11. AgentX on One RTX PRO 6000: Two Engines, Same Model (`#1721`)

*Scope: WHOLE MODEL, MEASURED · EXTERNAL BENCHMARK (`agentx-harness==1.0.14`, `semianalysis_cc_traces_weka_062126`, `c=4`, seed `42`, `900 s`) · SINGLE RTX PRO 6000 BLACKWELL · `Inkling-2-Mini` at two quantizations: `atlas-ingine` NVFP4 (the `900 s` run of section 1) and a third-party in-progress llama.cpp port of this model (commit `d7cb78c`, branch `inkling2-loop`, not a llama.cpp release) on a Q8_0 GGUF: 8-bit weights against our 4-bit. No 4-bit GGUF ran; an NVFP4 GGUF failed to load.*

| Metric | `atlas-ingine` | llama.cpp port |
|---|---:|---:|
| `submission_valid` | `true` | `false` (`33.2%` of the window covered, `95%` required) |
| Requests answered | `189` | `49` |
| Output throughput | `166.10 tok/s` | `9.74 tok/s` |
| Per-session speed | `350.70 tok/s` | `45.80 tok/s` |
| First token, `p50` / `p99` | `382.3 ms` / `83,246.5 ms` | `3,161.6 ms` / `19,646.0 ms` |
| Longest prompt answered | `495,859` tokens | `72,041` tokens |
| Peak VRAM / host RSS | `74.55 GiB` / `1.60 GiB` | `87.60 GiB` / `4.18 GiB` |

- The llama.cpp figures cover short prompts only: its long turns did not finish inside the `900 s` window, which is also why its `p99` first-token wait is the lower one. It was run with four independent `524,288`-token slots after two other configurations failed ([SUMMARY.md](gold2_agentx_matched_engines/SUMMARY.md)).
- With `Qwen3.8-27B` the same comparison has no result. Our backend for that model stopped at warm-up (`max_ctx <= 262,144`); SGLang `0.5.9` answered `54` requests at `12.35` output tok/s and was not `submission_valid` (`83.9%` covered); vLLM `0.16.0` does not support this architecture (registry check, not run).
- *Files:* [SUMMARY.md](gold2_agentx_matched_engines/SUMMARY.md) · [summary.json](gold2_agentx_matched_engines/summary.json) · [MANIFEST.json](gold2_agentx_matched_engines/MANIFEST.json) · [SHA256SUMS.txt](gold2_agentx_matched_engines/SHA256SUMS.txt), with the `profile_export_aiperf.json` and receipt of each run. Raw server and harness logs are not published.
