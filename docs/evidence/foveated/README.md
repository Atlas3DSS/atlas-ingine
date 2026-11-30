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

| Metric (`c=4`, `900 s`, seed `42`, full `semianalysis_cc_traces_weka_062126`, zero `--unsafe-override`) | Vast 1× RTX 4090 (Linux bare-metal, `--park-host-mb 24576`) | Local 1× RTX 4090 (WSL2, `--park-host-mb 16384`) |
|---|---|---|
| `submission_valid` | **`true`** (`104/104` OK, `0` err, `0%` overflow) | **`true`** (`94/94` OK, `0` err, `0%` overflow) |
| Input sequence length (ISL, tokens) | `avg 104,808` · `p50 63,682` · `p90 337,492` · **`p99 479,398` · `max 481,999`** | `avg 105,997` · `p50 66,113` · `p90 335,879` · **`p99 479,672` · `max 481,998`** |
| Output sequence length (OSL, honest `ignore_eos=true`, tokens) | `avg 795` · `p50 132` · `p90 2,621` · `p99 6,664` · `max 8,277` | `avg 856` · `p50 153` · `p90 2,958` · `p99 6,786` · `max 8,277` |
| Actual server prefix cache hit (`overall_usage_prompt_cache_read_pct`) | **`94.49%`** (`10.30M` tok read vs `97.15%` theoretical) | **`94.10%`** (`9.38M` tok read vs `96.95%` theoretical) |
| Server-log elastic `>65K` cache hit (`reuse=host_parked`) | **`91.18%`** (`92` turns) · dense `<=65K`: `89.29%` (`58` turns) | **`91.50%`** (`87` turns) · dense `<=65K`: `88.74%` (`51` turns) |
| Time to First Token (TTFT) | **`p50 1,996 ms`** · `avg 8,315 ms` · `p75 6,412 ms` · `p90 31,569 ms` · `p99 59,234 ms` | **`p50 2,512 ms`** · `avg 10,237 ms` · `p75 5,999 ms` · `p90 33,234 ms` · `p99 78,223 ms` |
| Inter-Token Latency (ITL) | **`p50 5.48 ms`** · `avg 5.78 ms` · `p90 7.29 ms` · `p99 7.42 ms` | **`p50 7.02 ms`** · `avg 6.36 ms` · `p90 8.12 ms` · `p99 10.63 ms` |
| Output throughput per user (`output_token_throughput_per_user`) | **`avg 185.5 tok/s/user`** · `p50 182.4` · `p95 285.9` | **`avg 171.7 tok/s/user`** · `p50 143.0` · `p95 262.3` |
| Aggregate throughput (`c=4`, 1× RTX 4090) | **`12,085.6 tok/s` in** · **`91.66 tok/s` out** · `active_decode 145.5 tok/s` | **`10,713.7 tok/s` in** · **`86.49 tok/s` out** · `active_decode 132.5 tok/s` |
| Peak GPU telemetry | `20,980 / 24,564 MiB` VRAM · `62 °C` · `303.5 W` · `65.7%` util | `21,389 / 24,564 MiB` VRAM · `74 °C` · `383.1 W` · `64.4%` util |

*Note on Local `r1` vs `r2`:* An earlier local `r1` attempt inside a 36 GiB memory cgroup with `--park-host-mb 24576` hit `check_kv_admission` (>80% RAM guard) at `7/69` requests (`10.1%` > `10%` abort threshold) because dense and elastic park budgets each tracked `--park-host-mb`. Raising cgroup RAM to 58 GiB with `--park-host-mb 16384` (`r2`, above) cleared `94/94` with `0` errors and `52 GiB` available host RAM.
*Raw exports:*
- Vast `900 s`: [profile_export_aiperf.json](agentx_4090/vast_4090_c4_900s_ecache/profile_export_aiperf.json) · [profile_export.jsonl](agentx_4090/vast_4090_c4_900s_ecache/profile_export.jsonl) (`148` records) · [antipsyop_receipt.json](agentx_4090/vast_4090_c4_900s_ecache/antipsyop_receipt.json)
- Local `900 s`: [profile_export_aiperf.json](agentx_4090/local_4090_c4_900s_ecache/profile_export_aiperf.json) · [profile_export.jsonl](agentx_4090/local_4090_c4_900s_ecache/profile_export.jsonl) · [antipsyop_receipt.json](agentx_4090/local_4090_c4_900s_ecache/antipsyop_receipt.json) · [gpu_telemetry.csv](agentx_4090/local_4090_c4_900s_ecache/gpu_telemetry.csv)
- Runner & patch: [run_agentx_antipsyop.py](agentx_4090/run_agentx_antipsyop.py) · [agentx_ignore_eos_plus_elastic_cache.patch](agentx_4090/agentx_ignore_eos_plus_elastic_cache.patch).
*In progress:* Full `3600 s` (60-min) runs on both Vast RTX 4090 and local RTX 4090 will be appended as they complete.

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
