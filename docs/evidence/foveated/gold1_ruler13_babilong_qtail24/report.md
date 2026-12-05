> Run report as written at the time of the run. The scoped statement of this result, with its limits, is section 10 of [../README.md](../README.md).

# Gold Proof #1: Blind Public Leaderboard Evaluation of Arm3 Elastic KV `q_tail=24` on Single RTX 4090

*Scope: WHOLE MODEL, MEASURED · EXTERNAL BENCHMARKS (`NVIDIA/RULER` commit `db43f92f`, full `13/13` tasks × `16` samples × `6` lengths = `1,248` prompts; `RMT-team/babilong` / `booydar/babilong` commit `7a6efee2`, `qa1..qa5` × `25` samples × `3` lengths = `375` prompts; `1,623` total prompts, `0` errors, `0` skipped tasks) · SINGLE-CARD 24.6 GB RTX 4090 (`Inkling-2-Mini` NVFP4 MoE + `--dense-fp8 --kv-fp8 --spec --spec-threshold 0.8 --no-vision --max-ctx 65536`, `q_tail=24`, `cfg_topk=8`, `park_host_mb=0`, `temperature=0.0`, `enable_thinking=False`).*

## Headline Results

Shrinking the Arm3 Elastic query-tail retrieval window from stock `q_tail=256` to `q_tail=24` (`generator.cpp`, merged in `Atlas3DSS/atlas-ingine@c1c110d`) removes ~232 tokens of trailing distractor text from the cold-page query probe while keeping the dense-to-elastic boundary (`65,536` tokens), cold-page budget (`Top-8` = `2,048` tokens), and model weights byte-identical. Evaluated blind on all `13/13` official NVIDIA RULER tasks (`4K..256K`) and full `n=125` BABILong (`64K..256K`) with zero tuning beyond `64K`:

- **NVIDIA RULER matched `9/13` subset (`64K..256K` Elastic mean):** `66.70%` → **`87.27%`** (**`+20.57 pts`** blind): `+10.93 pts` at `64K` (`79.83% → 90.76%`), **`+24.21 pts`** at `128K` (`62.38% → 86.59%`), and **`+26.57 pts`** at `256K` (`57.89% → 84.46%`). All three Dense lengths (`4K`, `16K`, `32K`) reproduced the prior `b7a31d3` `9/13` scores to `0.00` pts (`94.44%`, `92.55%`, `93.06%`).
- **Full `13/13` Official NVIDIA RULER (`1× RTX 4090`, `q_tail=24`):** `4K = 96.15%`, `16K = 94.70%`, `32K = 94.90%`, `64K = 89.47%`, **`128K = 84.56%`**, **`256K = 82.60%`** (`4K..128K` 5-length mean = **`91.96%`**; `4K..256K` 6-length mean = **`90.40%`**). At `128K` (`140.5K` actual tokens, `100%` Elastic), `84.56%` exceeds `Qwen2.5-7B-Instruct-1M` (`84.4%`), `GLM-4-9B-Chat-1M` (`83.1%`), `GPT-4-1106-preview` (`81.2%`), `Qwen3-8B` (`77.4%`), `Llama-3.1-8B-Instruct` (`77.0%`), and `Llama-3.1-70B-Instruct` (`66.6%`).
- **Official BABILong (`qa1..qa5`, `n=125`/length, single-pass Elastic `q_tail=24`):** `43.73%` → **`54.40%`** across `64k..256k` (**`+10.67 pts`**, `+50` rescues / `-10` regressions across `375` prompts):
  - `64k`: `57.60%` → **`69.60%`** (`+12.00 pts`, `15.04 s` vs `16.29 s`), exactly matching `32k` full-dense (`69.60%`) and reproducing the prior short-SMS ablation's `92`-prompt Elastic subset exactly (`58/92 = 63.04%`).
  - `128k` (blind): `42.40%` → **`52.00%`** (`+9.60 pts`, `40.77 s` vs `43.07 s`), exceeding `Gemini-3-Flash-Preview` (`48.4%`), `Llama-3.1-70B-Instruct` (`45.0%`), `Qwen2.5-7B-Instruct` (`45.0%`), `Llama-3.1-8B-UltraLong-1M` (`43.0%`), and `Llama-3.1-8B-Instruct` (`38.6%`).
  - `256k` (blind): `31.20%` → **`41.60%`** (`+10.40 pts`, `87.53 s` vs `90.29 s`), with zero task regressions across all 5 tasks (`qa1 +0`, `qa2 +4`, `qa3 +4`, `qa4 +24`, `qa5 +20`).

### Exact Failure Shapes and Regressions (Reported Bluntly)

1. **`cwe` (Common Words Extraction, newly added):** `100.0%` (`4K`) → `98.12%` (`16K`) → `96.25%` (`32K`) → `77.50%` (`64K`) → **`45.00%` (`128K`)** → **`51.25%` (`256K`)**. Global word-frequency aggregation across `139K..267K` tokens cannot be solved accurately from a `Top-8` (`2,048`-token) rehydrated cold-page slice; this is the single largest drag on the full `13/13` average at `128K` and `256K`.
2. **`niah_multikey_3` (UUID-to-UUID needle in UUID distractor haystack, newly added):** `100.0%` (`4K..32K`) → `75.00%` (`64K`, `128K`) → `68.75%` (`256K`). High-entropy UUID distractors reduce Top-8 recall compared to prose haystacks (`niah_multikey_1/2 = 100.0%` at `128K` and `256K`).
3. **Minor cell regressions vs stock `q_tail=256`:**
   - RULER `64K:qa_2`: `56.25% → 50.00%` (`-6.25 pts`, `-1/16` prompt; reverses to `+6.25` at `128K` and `+12.50` at `256K`).
   - RULER `128K:vt`: `100.00% → 97.50%` (`-2.50 pts`, 1 missed variable binding in 1 prompt).
   - BABILong `128k:qa3`: `32.00% → 28.00%` (`-4.00 pts`, `7/25` vs `8/25`; multi-hop `qa2`/`qa3` remain constrained by single-hop Top-8 retrieval).
4. **Latency note at `256K` RULER (`101.53 s` vs `99.17 s` stock):** Stock `262144:qa_1` ran with `--park-host-mb 24576` prefix caching (`9.40 s` avg across `15/16` cached prompts), whereas this blind run set `park_host_mb=0` (`0` cached tokens on all `16/16` `qa_1` prompts, `115.34 s` avg) while raising `262144:qa_1` accuracy from `12.50%` to `68.75%` (`+56.25 pts`). Excluding `qa_1`, `q_tail=24` was faster than stock on `niah_s1`, `niah_s2`, `mk_1`, `mval`, `fwe`, and `qa_2`.

---

## 1. Stock `q_tail=256` vs `q_tail=24` — NVIDIA RULER (`4K..256K`)

### 1a. Per-Length Summary (`9/13` Matched Subset + Full `13/13`)

| Length (Actual Avg Tok) | Regime (`>65,536` = Elastic) | Shard | Stock `q_tail=256` (`9/13`) | `q_tail=24` (`9/13` Matched) | Delta (`9/13`) | **`q_tail=24` Full `13/13`** | Avg Lat (`q_tail=24` vs Stock) | Errors |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| **`4,096`** (`4,009`) | `100%` Dense (`208/208`) | `local_4090` | `94.44%` | `94.44%` | `+0.00` | **`96.15%`** | `0.60 s` vs `0.62 s` | `0` |
| **`16,384`** (`17,176`) | `100%` Dense (`208/208`) | `local_4090` | `92.55%` | `92.55%` | `+0.00` | **`94.70%`** | `2.26 s` vs `2.31 s` | `0` |
| **`32,768`** (`34,684`) | `100%` Dense (`208/208`) | `local_4090` | `93.06%` | `93.06%` | `+0.00` | **`94.90%`** | `4.73 s` vs `4.79 s` | `0` |
| **`65,536`** (`69,808`) | `94.7%` Elastic (`197` El / `11` Dense `fwe`) | `local_4090` | `79.83%` | **`90.76%`** | **`+10.93`** | **`89.47%`** | `17.15 s` vs `19.85 s` | `0` |
| **`131,072`** (`140,527`) | `100%` Elastic (`208/208`) | `vast_128k` (`[rental-id]`) | `62.38%` | **`86.59%`** | **`+24.21`** | **`84.56%`** | `41.60 s` vs `45.32 s` | `0` |
| **`262,144`** (`280,504`) | `100%` Elastic (`208/208`) | `vast_256k_a` + `vast_256k_b` | `57.89%` | **`84.46%`** | **`+26.57`** | **`82.60%`** | `101.53 s` vs `99.17 s`\* | `0` |
| **Elastic Mean (`64K..256K`)** | `613` Elastic / `11` Dense | — | `66.70%` | **`87.27%`** | **`+20.57`** | **`85.54%`** | — | `0` |
| **All-Length Mean (`4K..256K`)** | `1,248` prompts total | — | `80.02%` | **`90.31%`** | **`+10.29`** | **`90.40%`** | — | `0` |

*\*Stock `262144` average latency includes cached `qa_1` (`9.40 s`); `q_tail=24` ran `park_host_mb=0` cold on all `208/208` prompts.*

### 1b. Complete `13/13` Per-Task Breakdown (`q_tail=24`, with Stock `q_tail=256` Delta in Elastic Region)

| Task | Family | `4K` | `16K` | `32K` | `64K` (`Δ vs stock`) | `128K` (`Δ vs stock`) | `256K` (`Δ vs stock`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `niah_single_1` | NIAH | `100.00` | `100.00` | `100.00` | `100.00` (`+0.00`) | `100.00` (`+0.00`) | `100.00` (`+0.00`) |
| `niah_single_2` | NIAH | `100.00` | `100.00` | `100.00` | **`100.00`** (`+18.75`) | **`100.00`** (`+43.75`) | **`100.00`** (`+37.50`) |
| `niah_single_3`\* | NIAH | `100.00` | `100.00` | `100.00` | `100.00` *(new)* | `100.00` *(new)* | `93.75` *(new)* |
| `niah_multikey_1` | NIAH | `100.00` | `100.00` | `100.00` | **`100.00`** (`+25.00`) | **`100.00`** (`+37.50`) | **`100.00`** (`+43.75`) |
| `niah_multikey_2`\* | NIAH | `100.00` | `100.00` | `100.00` | `93.75` *(new)* | `100.00` *(new)* | `100.00` *(new)* |
| `niah_multikey_3`\* | NIAH | `100.00` | `100.00` | `100.00` | `75.00` *(new)* | `75.00` *(new)* | `68.75` *(new)* |
| `niah_multivalue` | NIAH | `100.00` | `100.00` | `100.00` | **`100.00`** (`+21.88`) | **`93.75`** (`+56.25`) | **`81.25`** (`+45.31`) |
| `niah_multiquery` | NIAH | `100.00` | `100.00` | `100.00` | **`90.62`** (`+7.81`) | **`85.94`** (`+45.32`) | **`73.44`** (`+43.75`) |
| `vt` | Var Track | `100.00` | `97.50` | `100.00` | `95.00` (`+0.00`) | `97.50` (`-2.50`) | `95.00` (`+0.00`) |
| `cwe`\* | Common Words | `100.00` | `98.12` | `96.25` | `77.50` *(new)* | `45.00` *(new)* | `51.25` *(new)* |
| `fwe` | Freq Words | `93.75` | `97.92` | `93.75` | `100.00` (`+0.00`) | `89.58` (`+0.00`) | `97.92` (`+0.00`) |
| `qa_1` | SQuAD QA | `93.75` | `75.00` | `75.00` | **`81.25`** (`+31.25`) | **`56.25`** (`+31.25`) | **`68.75`** (`+56.25`) |
| `qa_2` | HotpotQA | `62.50` | `62.50` | `68.75` | `50.00` (`-6.25`) | **`56.25`** (`+6.25`) | **`43.75`** (`+12.50`) |

*\*Tasks omitted or LFS-skipped in the prior `9/13` `b7a31d3` run.*

---

## 2. Stock `q_tail=256` vs `q_tail=24` — Official BABILong (`64k..256k`, `n=125`/length)

All `375` prompts evaluated single-pass on `local_4090` RTX 4090 (`0` errors, `343/343` Elastic log lines verified `q_tail=24 cfg_topk=8 two_hop=0`).

| Length | Regime | Stock `q_tail=256` | **`q_tail=24`** | Delta (`+Resc / -Reg`) | `qa1` (`Δ`) | `qa2` (`Δ`) | `qa3` (`Δ`) | `qa4` (`Δ`) | `qa5` (`Δ`) | Avg Lat (`q_tail=24` vs Stock) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`64k`** (`66.4K`) | `33` Dense (`87.88%`) / `92` El (`63.04%`) | `57.60%` | **`69.60%`** | **`+12.00`** (`+16/-1`) | `84.0` (`+24`) | `44.0` (`+0`) | `40.0` (`+4`) | `92.0` (`+24`) | `88.0` (`+8`) | `15.04 s` vs `16.29 s` |
| **`128k`** (`132.7K`) | `100%` Elastic (`125/125`) | `42.40%` | **`52.00%`** | **`+9.60`** (`+17/-5`) | `52.0` (`+16`) | `36.0` (`+0`) | `28.0` (`-4`) | `56.0` (`+28`) | `88.0` (`+8`) | `40.77 s` vs `43.07 s` |
| **`256k`** (`264.2K`) | `100%` Elastic (`125/125`) | `31.20%` | **`41.60%`** | **`+10.40`** (`+17/-4`) | `48.0` (`+0`) | `20.0` (`+4`) | `28.0` (`+4`) | `40.0` (`+24`) | `72.0` (`+20`) | `87.53 s` vs `90.29 s` |
| **Mean (`64k..256k`)** | `375` prompts (`342` `>65K` + `1` at `65,536`) | `43.73%` | **`54.40%`** | **`+10.67`** (`+50/-10`) | — | — | — | — | — | — |

---

## 3. Direct Position vs Public Leaderboards

### 3a. Official `NVIDIA/RULER` Leaderboard (`13/13` Tasks)

*Source: `https://github.com/NVIDIA/RULER` `README.md` (commit `db43f92f`). Methodology differences labeled explicitly: upstream table evaluates `n=500`/task on multi-GPU/datacenter precision across `4K, 8K, 16K, 32K, 64K, 128K` (no `256K`); Inkling-2-Mini runs `n=16`/task on a single 24.6 GB RTX 4090 (`NVFP4 MoE + FP8 dense/KV + Elastic Arm3 >65,536`) across `4K, 16K, 32K, 64K, 128K, 256K` (`8K` omitted). The `5-Len Avg` column averages the exact shared grid `{4K, 16K, 32K, 64K, 128K}`.*

| Model (Params) | Hardware / Serving | `4K` | `16K` | `32K` | `64K` | `128K` | `256K` | `5-Len Avg` (`4K..128K`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Gemini-1.5-Pro | Cloud API (1M) | `96.7` | `96.0` | `95.9` | `95.9` | `94.4` | — | `95.78` |
| **Inkling-2-Mini (9B, `q_tail=24`)** | **1× RTX 4090 (`>65K` Elastic)** | **`96.15`** | **`94.70`** | **`94.90`** | **`89.47`** | **`84.56`** | **`82.60`** | **`91.96`** |
| Qwen2.5-7B-Instruct-1M (7B) | Upstream (`README`, 1M) | `96.8` | `93.0` | `91.1` | `90.4` | `84.4` | — | `91.14` |
| GPT-4-1106-preview | Cloud API (128K) | `96.6` | `95.2` | `93.2` | `87.0` | `81.2` | — | `90.64` |
| GLM-4-9B-Chat-1M (9B) | Upstream (`README`, 1M) | `94.7` | `92.1` | `89.9` | `86.7` | `83.1` | — | `89.30` |
| Llama-3.1-70B-Instruct (70B) | Upstream (`README`, 128K) | `96.5` | `95.4` | `94.8` | `88.4` | `66.6` | — | `88.34` |
| Qwen3-8B (8B) | Upstream (`README`, 128K) | `96.3` | `91.8` | `91.2` | `82.1` | `77.4` | — | `87.76` |
| Llama-3.1-8B-Instruct (8B) | Upstream (`README`, 128K) | `95.5` | `91.6` | `87.4` | `84.7` | `77.0` | — | `87.24` |

### 3b. Official `RMT-team/babilong_evals` Leaderboard (`qa1..qa5` Mean)

*Source: Raw per-sample prediction CSVs from `RMT-team/babilong_evals` (HF) and `booydar/babilong` (`google/gemini-3-flash-preview`, commit `7a6efee2`), scored with official `babilong.metrics.compare_answers`. Methodology differences: upstream uses `n=100`/task (`500`/length) and jumps from `128k` to `512k`/`1M` (omitting `256k`); Inkling-2-Mini uses `n=25`/task (`125`/length) on `1× RTX 4090` (`4k..32k` Dense from `b7a31d3` baseline; `64k..256k` Elastic `q_tail=24` from this run).*

| Model | `4k` | `16k` | `32k` | **`64k`** | **`128k`** | **`256k`** | `512k` | `1M` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-72B-Instruct (72B) | `75.2` | `70.6` | `68.2` | `66.4` | `57.8` | — | — | — |
| Gemini-1.5-Pro-002 | `78.0` | `71.8` | `67.4` | `63.6` | `56.8` | — | `46.2` | `35.8` |
| **Inkling-2-Mini (9B, 1× RTX 4090, `q_tail=24`)** | `78.4`\* | `74.4`\* | `69.6`\* | **`69.6`** | **`52.0`** | **`41.6`** | — | — |
| Gemini-3-Flash-Preview | `89.1` | `74.5` | `63.6` | `59.4` | `48.4` | — | `51.6` | `50.6` |
| Qwen2.5-7B-Instruct (7B) | `65.9` | `62.8` | `59.9` | `55.4` | `45.0` | — | — | — |
| Llama-3.1-70B-Instruct (70B) | `74.2` | `65.0` | `59.4` | `53.4` | `45.0` | — | — | — |
| Llama-3.1-8B-UltraLong-1M (8B) | `64.2` | `54.9` | `51.5` | `46.8` | `43.0` | — | `30.0` | `22.8` |
| Llama-3.1-8B-Instruct (8B) | `65.8` | `60.4` | `55.6` | `48.8` | `38.6` | — | — | — |

*\*`4k..32k` are 100% Dense (`<=65,536` tokens; unaffected by `q_tail`) from `results/public_benches_20261130/babilong_4k_256k_4090/babilong_4k_256k_summary.json`.*

---

## 4. Per-Shard Hardware, GPU UUID, Weight SHA-256, and Teardown Provenance

All 4 GPUs are verified standard `24,564 MiB` NVIDIA GeForce RTX 4090 cards (zero modded 49 GB 4090Ds) with byte-identical model weights (`model-00001-of-00001.safetensors` `65e60f51...`, `inkling-2-mini-abliterated.safetensors` `45686f11...`, `mtp.safetensors` `7c3b6513...`, `tokenizer.json` `7f332727...`).

| Shard | Host / Contract | GPU UUID (`24,564 MiB` RTX 4090) | Commit / Binary SHA-256 | Scope Covered | Elastic `q_tail=24 cfg_topk=8` Log Audit | Teardown |
|---|---|---|---|---|---|---|
| `local_4090` | Local WSL2 (`[job-id]`) | `GPU-[redacted]` | `b7a31d3` + `INGINE_ELASTIC_Q_TAIL=24` (`a01e13ff...`) | BABILong `64k..256k` (`375`) + RULER `4K..64K` (`832`) | `343/343` (BABILong) + `211/211` (RULER raw), `0` bad | Stopped cleanly after `64K`, GPU `0%` |
| `vast_128k` | Vast `[rental-id]` ([region]) | `GPU-[redacted]` | `c1c110d` + read-only stderr log (`b00b0562...`) | RULER `13/13` `128K` (`208`) | `208/208`, `0` bad | Destroyed & verified `0` lingering |
| `vast_256k_a` | Vast `[rental-id]` ([region]) | `GPU-[redacted]` | `c1c110d` + read-only stderr log (`f97959bc...`) | RULER `256K` Part 1 (`112`: `niah_s1..3, mk_1..3, mval`) | `112/112`, `0` bad | Destroyed & verified `0` lingering |
| `vast_256k_b` | Vast `[rental-id]` ([region]) | `GPU-[redacted]` | `c1c110d` + read-only stderr log (`39217901...`) | RULER `256K` Part 2 (`96`: `mq, vt, cwe, fwe, qa_1, qa_2`) | `96/96`, `0` bad | Destroyed & verified `0` lingering |

All raw shard logs, per-sample JSONLs, merged summaries, and `SHA256SUMS.txt` are archived in `results/gold1_ruler13_babilong_qtail24_20261130/`.
