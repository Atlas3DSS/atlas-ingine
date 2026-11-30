# Foveated Multi-Eye & AgentX Serving Evidence

Verified measurements, harnesses, patches, and negative findings for foveated narrow-window execution, host-gated Eye-of-Sauron escalation, and external SemiAnalysis InferenceX `AgentX` multi-turn serving on single consumer GPUs. Every artifact hash is pinned in [SHA256SUMS.txt](SHA256SUMS.txt).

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

*Scope: WHOLE MODEL, MEASURED · EXTERNAL BENCHMARK (`ScaleAI/SWE-bench_Pro`, `default` config, `642` V2 test tasks) · SINGLE RTX 4090 (`Inkling-2-Mini` 9B, `temp=0.0`, single-shot `SEARCH/REPLACE`, `enable_thinking=False`).*

- **Double gold-patch environment gate (zero false-negative confounds):** Every task entering the Go benchmark passed BOTH `base_commit + test_patch -> FAIL` AND `base_commit + gold_patch + test_patch -> PASS (rc == 0)` natively via `go test` across `future-architect/vuls`, `navidrome/navidrome`, and `flipt-io/flipt` (`12/13` scanned passed gold gate; `1` `flipt` task skipped).
- **Results (`12/12` gold-verified Go tasks):**
  - **Arm A (`monolithic_wide`, `~48.8K` tok/task):** **`1/12` (`8.33%`)** resolved (`navidrome-09ae41a2`), `586,001` total prompt tokens (`10/12` replies produced `0` parseable `SEARCH/REPLACE` edits; `go test` ran on `2/12`).
  - **Arm B (`foveated_spykids_eos`, `K=4` blind eyes + blind `go build` gate + Eye-of-Sauron):** **`1/12` (`8.33%`)** resolved (`navidrome-09ae41a2`), `794,666` total prompt tokens (`6/12` replies produced parseable edits — `3×` Arm A — while `6/12` had `0` parseable edits; `12/12` triggered Eye-of-Sauron because single-shot 9B blind eyes did not reach cross-eye consensus without multi-turn tool/test feedback).
  - *Honest measurement note:* Because raw model text was not persisted on parse misses, `1/12` reflects single-shot edit-format/truncation compliance (`10/12` Arm A and `6/12` Arm B had `0` applied edits) as much as underlying bug-solving ability.
- **Honest Python no-Docker audit ([python_nodocker_gold_verify_audit.json](swebench_pro_v2/python_nodocker_gold_verify_audit.json)):** An initial native Python 3.12 run without SWE-bench Pro's per-repo Docker containers scanned `55` tasks (`ansible`, `qutebrowser`, `openlibrary`); our mandatory gold-patch audit proved only `2/16` passed even with the gold patch (`14/16` failed gold due to missing Python 3.11 / `pytest-qt` Docker dependencies; `0/2` solved single-shot by 9B). Those 14 confounded tasks are excluded from scores and archived transparently.
- *Raw artifacts:* [go_4090_summary.json](swebench_pro_v2/go_4090_summary.json) · [go_4090_tasks.jsonl](swebench_pro_v2/go_4090_tasks.jsonl) · [python_nodocker_gold_verify_audit.json](swebench_pro_v2/python_nodocker_gold_verify_audit.json).

## 5. Official NVIDIA RULER (`4K..262K` Complete — 9/13-Task Subset)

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

*Scope: WHOLE MODEL, MEASURED · EXTERNAL BENCHMARK (`RMT-team/babilong`, `qa1..qa5` × `25` samples/cell × `6` lengths = `750` prompts, `0` errors) · SINGLE RTX 4090 (`Inkling-2-Mini` `--max-ctx 65536 --dense-fp8 --kv-fp8`, `temp=0.0`, `enable_thinking=False`).*

| Target Length | Regime (`>65,536` = Elastic Arm3) | Mean (`qa1..qa5`) | `qa1` | `qa2` | `qa3` | `qa4` | `qa5` | Avg Prompt Tok | Avg Lat |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`4k`** | `100%` Dense (`125/125`) | **`78.40%`** | `100.0` | `48.0` | `64.0` | `88.0` | `92.0` | `4,068` | `0.66 s` |
| **`16k`** | `100%` Dense (`125/125`) | **`74.40%`** | `88.0` | `48.0` | `60.0` | `88.0` | `88.0` | `16,592` | `2.48 s` |
| **`32k`** | `100%` Dense (`125/125`) | **`69.60%`** | `96.0` | `48.0` | `32.0` | `80.0` | `92.0` | `33,165` | `5.06 s` |
| **`64k`** | `33` Dense (`87.88%`) / `92` Elastic (`46.74%`) | **`57.60%`** | `60.0` | `44.0` | `36.0` | `68.0` | `80.0` | `66,375` | `16.29 s` |
| **`128k`** | `100%` Elastic (`125/125`) | **`42.40%`** | `36.0` | `36.0` | `32.0` | `28.0` | `80.0` | `132,702` | `43.07 s` |
| **`256k`** | `100%` Elastic (`125/125`) | **`31.20%`** | `48.0` | `16.0` | `24.0` | `16.0` | `52.0` | `264,157` | `90.29 s` |

- **Boundary isolation at `64k`:** Within the exact same `64k` length bucket, the `33` prompts fitting on-card (`<=65,536` tok, Dense FP8 KV) scored **`87.88%`** while the `92` prompts spilling to Elastic Arm3 (`>65,536` tok, single-shot Top-8 Q4_0 retrieval) scored **`46.74%`**, with Dense outperforming Elastic on **all 5/5 tasks** (`qa1: 5/5 vs 10/20`, `qa2: 3/3 vs 8/22`, `qa3: 4/6 vs 5/19`, `qa4: 8/9 vs 9/16`, `qa5: 9/10 vs 11/15`). This isolates multi-hop prose degradation cleanly to single-shot Top-8 cold-page retrieval rather than base-model context decay.
- *Raw artifacts:* [babilong_4k_256k_summary.json](babilong_4090/babilong_4k_256k_summary.json) · [babilong_4k_256k_samples.jsonl](babilong_4090/babilong_4k_256k_samples.jsonl).
