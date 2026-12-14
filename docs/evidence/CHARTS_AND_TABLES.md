# Charts and Tables (Sections 01–05, Verified Ledger Safety & Videos)

Full inline chart gallery (25 charts across sections `01`–`05`), `Shown` / `Not shown or pending` summaries, and `media-v1` release video index moved verbatim from the original `docs/evidence/README.md`.

- **Master Evidence Directory:** [README.md](README.md)
- **Path Placeholders & Pre/Post-Scrub SHA-256 Log:** [PROVENANCE_AND_REDACTIONS.md](PROVENANCE_AND_REDACTIONS.md)

*Note on terminology:* Work-item numbers and internal audit identifiers appearing in the historical rows below are retained verbatim from the original audit tables. "Brief" means a figure as first reported inside the project before verification against source files; each linked `evidence_table.md` lists "Brief against source" beside the exact file values in `data.json`.

## 01_thermal_memory

Improvement name: retaining & recovering evidence beyond active GPU working set. Table: [01_thermal_memory/evidence_table.md](01_thermal_memory/evidence_table.md) · data: [01_thermal_memory/data.json](01_thermal_memory/data.json)

![Series A answers of 24 per card per length](01_thermal_memory/charts/a1_series_a_answers_grid.png)

*Series A answers of 24 per card per length. Scope: WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · ONE RUN.*

![Series C answers of 24, sealed and development; attempts not run](01_thermal_memory/charts/a2_series_c_answers_grid.png)

*Series C answers of 24, sealed and development; attempts not run. Scope: WHOLE MODEL, MEASURED · SEALED QUESTION SET · DEVELOPMENT QUESTION SET · DEVELOPMENT BUILD, NOT MERGED · ONE RUN.* Series C rows are a snapshot of the cards re-graded when this section was built (2026-11-29 17:20 UTC): seven cards. Further cards re-graded after that time are not in this table.

![GPU memory per card; parked host RAM by length](01_thermal_memory/charts/b_gpu_memory_and_parked_host_ram.png)

*GPU memory per card; parked host RAM by length. Scope: WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · ONE RUN.*

![decode tok/s by length, Series A and four-V100 dense](01_thermal_memory/charts/c_decode_by_context_length.png)

*decode tok/s by length, Series A and four-V100 dense. Scope: WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED (M37–M44) · ONE RUN.*

![H256 test MSE and attention KL, generated vectors](01_thermal_memory/charts/d_h256_rotation_generated_vectors.png)

*H256 test MSE and attention KL, generated vectors. Scope: SYNTHETIC TEST · PENDING (follow-up).*

![one V100: decode by length, bounded and dense, with answers](01_thermal_memory/charts/e_one_v100_bounded_against_dense.png)

*one V100: decode by length, bounded and dense, with answers. Scope: WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · DEVELOPMENT QUESTION SET.*

**Shown**

- Series A answers, eight cards, all lengths run: 1,050 of 1,080 correct answers (`M17`; WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · ONE RUN)
- Series A cards answering 24 of 24 at 5,000,000 tokens: 4 of 6 cards that ran 5M (`M21`; WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · ONE RUN)
- Series A GPU memory in use, seven cards (RTX 4090 apart): 18.82 to 19.20 GiB (`M30`; WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · ONE RUN)
- Series A host RAM holding parked pages at 262K: 1.77 GiB (`M31`; WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · ONE RUN)
- Series A host RAM holding parked pages at 5M: 43.15 GiB (`M36`; WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · ONE RUN)
- First four-length run (thermal-kv v2): pass rule at 5,000,000 tokens: not met on both cards (`M45`; WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · ONE RUN)
- H256 test: MSE ratio raw / D*H256 on the six outlier cases, lowest to highest: 7.32x to 10.20x ratio (`M115`; SYNTHETIC TEST · PENDING (follow-up))
- Four-V100 dense decode change, 262K to 2M: -74.4 % (`M129`; WHOLE MODEL, MEASURED · ONE RUN)
- Four-V100 dense decode at 5M (5,005,016 prompt tokens; 5 h 18 min to the first token): 4.31 tok/s (`M133`; WHOLE MODEL, MEASURED · ONE RUN)
- Four-V100 dense prefill at 5M: 262.5 tok/s (`M191`; WHOLE MODEL, MEASURED · ONE RUN)
- Four-V100 dense: planted codes found at 5M (three labelled records, one request; not an accuracy test): 3 of 3 codes (`M193`; WHOLE MODEL, MEASURED · ONE RUN)
- Four-V100 dense 5M: server process memory in host RAM (VmRSS): 2.134 to 2.136 GiB (`M196`; WHOLE MODEL, MEASURED · ONE RUN)
- One V100 bounded-window answers at 131K / 262K / 393K / 524K / 655K, and total: 24 / 23 / 20 / 22 / 23 = 112 of 120 correct answers (`M170`; WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · DEVELOPMENT QUESTION SET)
- One V100 dense answers at 131K / 262K / 393K / 524K / 655K, and total: 24 / 24 / 24 / 24 / 24 = 120 of 120 correct answers (`M171`; WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · DEVELOPMENT QUESTION SET)
- One V100 bounded-window misses by question family (exact / dead-end / multi-hop): 1 / 0 / 7 missed answers of 120 (`M172`; WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · DEVELOPMENT QUESTION SET)
- One V100 decode rate at 131K, bounded window over dense (answers: bounded 24 of 24, dense 24 of 24): 1.28 ratio (`M139`; WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · DEVELOPMENT QUESTION SET)
- One V100 decode rate at 262K, bounded window over dense (answers: bounded 23 of 24, dense 24 of 24): 1.90 ratio (`M146`; WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · DEVELOPMENT QUESTION SET)
- One V100 decode rate at 393K, bounded window over dense (answers: bounded 20 of 24, dense 24 of 24): 2.55 ratio (`M153`; WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · DEVELOPMENT QUESTION SET)
- One V100 decode rate at 524K, bounded window over dense (answers: bounded 22 of 24, dense 24 of 24): 3.27 ratio (`M160`; WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · DEVELOPMENT QUESTION SET)
- One V100 decode rate at 655K, bounded window over dense (answers: bounded 23 of 24, dense 24 of 24): 3.45 ratio (`M167`; WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · DEVELOPMENT QUESTION SET)
- One V100 dense decode change, 131K to 655K: -63.1 % (`M185`; WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · DEVELOPMENT QUESTION SET)
- One V100 bounded-window decode, lowest and highest of the ten probes: 69.68 to 78.65 tok/s (`M186`; WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · DEVELOPMENT QUESTION SET)
- One V100: rate taking in 655,360 tokens, bounded window over dense, compaction counted, run 1 / run 2: 2.46 / 2.45 ratio (`M179`; WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · DEVELOPMENT QUESTION SET)
- One V100: time for the whole test arm, dense over bounded window, lowest to highest pairing: 2.60 to 2.76 ratio (`M182`; WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · DEVELOPMENT QUESTION SET)
- One V100 dense arm sized for 720,896 tokens: GPU memory in use at every length: 28.95 GiB (`M183`; WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · DEVELOPMENT QUESTION SET)
- One V100 bounded window: GPU memory in use at every length: 18.95 GiB (`M184`; WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · DEVELOPMENT QUESTION SET)
- Series C rows are a snapshot of the cards re-graded when this section was built (2026-11-29 17:20 UTC): seven cards. Further cards re-graded after that time are not in this table.
- Series C sealed set answers, seven cards: 988 of 1,008 correct answers (`M69`; WHOLE MODEL, MEASURED · SEALED QUESTION SET · DEVELOPMENT BUILD, NOT MERGED · ONE RUN)
- Series C cards answering 24 of 24 at 5,000,000 tokens, sealed set: 6 of 7 cards re-graded (`M70`; WHOLE MODEL, MEASURED · SEALED QUESTION SET · DEVELOPMENT BUILD, NOT MERGED · ONE RUN)
- Series C sealed set misses by question family (exact / dead-end / multi-hop): 0 / 0 / 20 missed answers of 1,008 (`M71`; WHOLE MODEL, MEASURED · SEALED QUESTION SET · DEVELOPMENT BUILD, NOT MERGED · ONE RUN)
- Series C sealed set total, Tesla V100: 142 of 144 correct answers (`M49`; WHOLE MODEL, MEASURED · SEALED QUESTION SET · DEVELOPMENT BUILD, NOT MERGED · ONE RUN)
- Series C sealed set total, A100: 141 of 144 correct answers (`M52`; WHOLE MODEL, MEASURED · SEALED QUESTION SET · DEVELOPMENT BUILD, NOT MERGED · ONE RUN)
- Series C sealed set total, RTX 3090: 140 of 144 correct answers (`M55`; WHOLE MODEL, MEASURED · SEALED QUESTION SET · DEVELOPMENT BUILD, NOT MERGED · ONE RUN)
- Series C sealed set total, RTX 4090: 142 of 144 correct answers (`M58`; WHOLE MODEL, MEASURED · SEALED QUESTION SET · DEVELOPMENT BUILD, NOT MERGED · ONE RUN)
- Series C sealed set total, RTX 6000 Ada: 141 of 144 correct answers (`M61`; WHOLE MODEL, MEASURED · SEALED QUESTION SET · DEVELOPMENT BUILD, NOT MERGED · ONE RUN)
- Series C sealed set total, RTX 5090: 141 of 144 correct answers (`M64`; WHOLE MODEL, MEASURED · SEALED QUESTION SET · DEVELOPMENT BUILD, NOT MERGED · ONE RUN)
- Series C sealed set total, RTX PRO 6000 Max-Q: 141 of 144 correct answers (`M67`; WHOLE MODEL, MEASURED · SEALED QUESTION SET · DEVELOPMENT BUILD, NOT MERGED · ONE RUN)
- Series C cards with 144 of 144 on the development set: 3 of 7 (Tesla V100, RTX 5090, RTX PRO 6000 Max-Q) cards (`M72`; WHOLE MODEL, MEASURED · DEVELOPMENT QUESTION SET · DEVELOPMENT BUILD, NOT MERGED · ONE RUN)
- Parked pages brought back per question, Tesla V100, sealed set, arm C (build ab6a10c0, rehydrate_top_k 4, v3_two_hop_bridge true, v3_rare_idf_selectivity true): 5.14 pages per question (mean of 144) (`M92`; WHOLE MODEL, MEASURED · SEALED QUESTION SET · DEVELOPMENT BUILD, NOT MERGED · ONE RUN)
- Series C sealed set total, Tesla V100: 142 of 144 correct answers (`M49`; WHOLE MODEL, MEASURED · SEALED QUESTION SET · DEVELOPMENT BUILD, NOT MERGED · ONE RUN)
- Parked pages brought back per question, Tesla V100, sealed set, arm A1 (build 002edc0b, rehydrate_top_k 8, v3_two_hop_bridge false): 8 pages per question (mean of 144) (`M93`; WHOLE MODEL, MEASURED · SEALED QUESTION SET · DEVELOPMENT BUILD, NOT MERGED · ONE RUN)
- Answers on the sealed set, Tesla V100, arm A1 (build 002edc0b, rehydrate_top_k 8, v3_two_hop_bridge false): 24 / 23 / 23 / 24 / 24 / 23 = 141 of 144 correct of 24 per length (`M94`; WHOLE MODEL, MEASURED · SEALED QUESTION SET · DEVELOPMENT BUILD, NOT MERGED · ONE RUN)
- Parked pages brought back per question, Tesla V100, sealed set, arm A2 (build 002edc0b, rehydrate_top_k 16, v3_two_hop_bridge false): 16 pages per question (mean of 144) (`M95`; WHOLE MODEL, MEASURED · SEALED QUESTION SET · DEVELOPMENT BUILD, NOT MERGED · ONE RUN)
- Answers on the sealed set, Tesla V100, arm A2 (build 002edc0b, rehydrate_top_k 16, v3_two_hop_bridge false): 24 / 23 / 23 / 23 / 23 / 24 = 140 of 144 correct of 24 per length (`M96`; WHOLE MODEL, MEASURED · SEALED QUESTION SET · DEVELOPMENT BUILD, NOT MERGED · ONE RUN)
- Parked pages brought back per question, Tesla V100, sealed set, arm A1b (build ab6a10c0, rehydrate_top_k 8, v3_two_hop_bridge false, v3_rare_idf_selectivity false): 8 pages per question (mean of 144) (`M97`; WHOLE MODEL, MEASURED · SEALED QUESTION SET · DEVELOPMENT BUILD, NOT MERGED · ONE RUN)
- Answers on the sealed set, Tesla V100, arm A1b (build ab6a10c0, rehydrate_top_k 8, v3_two_hop_bridge false, v3_rare_idf_selectivity false): 24 / 24 / 23 / 24 / 24 / 22 = 141 of 144 correct of 24 per length (`M98`; WHOLE MODEL, MEASURED · SEALED QUESTION SET · DEVELOPMENT BUILD, NOT MERGED · ONE RUN)

**Not shown or pending**

- Pending: Series C attempt in progress: l40s_sm89, attempt 3, instance [rental-id] (Series C; ledger status: running)
- Pending: Series C attempt in progress: rtx_4080_sm89_exl3, attempt 3, instance [rental-id] (Series C; ledger status: running)
- Pending: Series C attempt in progress: rtx_3080_sm86_exl3_10g, attempt 1, instance [rental-id] (Series C; ledger status: running)
- Pending: Series C attempt in progress: rtx_3060_ti_sm86_exl3_8g, attempt 1, instance [rental-id] (Series C; ledger status: running)
- Pending: H256 rotation measured on a real model's parked pages and answer scores (follow-up; only generated vectors tested so far)
- Pending: Series C rows for cards not yet re-graded (L40S, EXL3 cards, H100) (Series C; runs not closed out)
- Pending: Series C in README_AGENTS.md (Series C; not published yet)
- Pending: Dense decode on one card, same program, at 1M, 2M and 5M (follow-up; dense arm on one card ran to 655K)

## 02_async_packing

Improvement name: reducing foreground wait for archive maintenance. Table: [02_async_packing/evidence_table.md](02_async_packing/evidence_table.md) · data: [02_async_packing/data.json](02_async_packing/data.json)

![Attested async 1M, 2M arms: loop, parking, wait times](02_async_packing/charts/a_async_retry_1m_2m_times.png)

*Attested async 1M, 2M arms: loop, parking, wait times. Scope: WHOLE MODEL, MEASURED.*

![Parity job log: verdict per suite and sub-check](02_async_packing/charts/b_parity_check_matrix.png)

*Parity job log: verdict per suite and sub-check. Scope: MECHANISM TEST.*

![Prefill tok/s by context length, one panel per file](02_async_packing/charts/c_prefill_rate_by_context.png)

*Prefill tok/s by context length, one panel per file. Scope: WHOLE MODEL, MEASURED.*

![Same-commit pair: foreground compaction time and prefill rate](02_async_packing/charts/d_pair_sync_async_same_commit.png)

*Same-commit pair: foreground compaction time and prefill rate. Scope: WHOLE MODEL, MEASURED.*

**Shown**

- The foreground wait figure (`async_wait_ms`) is the time the foreground was blocked on the worker thread, not the foreground compaction time: 0.0822 ms at 1M (`M146`) and 0.171 ms at 2M (`M161`), source `S10`, attestation [receipt-id]. Caveats on these rows: "async_wait_ms = FOREGROUND TIME BLOCKED IN wait_idle() (S12 lines 2535, 2709)"; "NOT THE WHOLE FOREGROUND COMPACTION COST: SEE compact_ms".
- Foreground compaction-loop time (`compact_ms`) in the same file: 45,419 ms at 1M (`M143`) and 89,151 ms at 2M (`M158`), which is 7.11 % and 7.04 % of stream prefill time (`M144`, `M159`).
- Foreground compaction-loop time per compaction: 218.5 to 226.9 ms on the async files (`M116`, `M118`, `M136`, `M151`, `M166`) and 406.4 to 475.4 ms on the sync file (`M110`, `M111`, `M112`, `M113`, `M114`, `M115`). Caveat on these rows: "DIFFERENT COMMITS, LENGTHS AND ARM ORDER; NOT A CONTROLLED PAIR".
- Sync and async arms from one file and one process (source `S13`, attestation [receipt-id]), at 64K, 256K, 512K tokens: foreground compaction-loop time per compaction is 496.1, 481.5, 460.2 ms on the sync arms (`M188`, `M198`, `M208`) and 76.19, 57.80, 53.65 ms on the async arms (`M218`, `M228`, `M238`). Stream prefill rate, async against sync: +5.33 %, +9.44 %, +8.01 % (`M244`, `M249`, `M254`). Caveats on these rows: "SYNC ARMS RAN FIRST, ASYNC ARMS NEXT, IN ONE PROCESS (S14 lines 32-42); ORDER NOT SWAPPED"; "MODEL DIFFERS FROM S2, S3 AND S10 (Qwen3.8-27B-atlas-17g-ingine HERE)"; "ONE RUN".
- parity: async against sync compaction, result as logged: 0-ULP bit-exact (`M1`; MECHANISM TEST)
- parity: compactions covered: 6 compactions (`M2`; MECHANISM TEST)
- suites with a PASS or ok verdict line, of suites in log: 6 of 6 suites (`M18`; MECHANISM TEST)
- earlier parity job attempt: exit status: 1/FAILURE (`M25`; MECHANISM TEST)
- async eval job: systemd result: oom-kill (`M96`; WHOLE MODEL, MEASURED)
- async retry file: arms with exact_both_hit true, of arms: 3 of 3 arms (`M170`; WHOLE MODEL, MEASURED)

**Not shown or pending**

- Pending `M108`: sustained whole-model benefit (follow-up; pair is one run per arm)
- Pending `M109`: sync foreground compaction time at 1M (follow-up; sync file and pair stop at 512K)
- NOT VERIFIED `M23`: brief label for those checks: 'Inkling', 'no regression': 17/17 Inkling 0-regression
- NOT VERIFIED `M99`: commit of the parity job build: 8652c35
- NOT VERIFIED `M100`: commit of the sync eval build: 3a842d8
- NOT VERIFIED `M101`: commit of the async eval build: 8652c35
- NOT VERIFIED `M102`: model size and type: 177B MoE
- NOT VERIFIED `M103`: sync: out-of-distribution multiple: 512K 2x OOD
- NOT VERIFIED `M104`: async: out-of-distribution multiple: 1M 4x OOD
- NOT VERIFIED `M105`: memory limit that ended the async run: 2M arm hit MemoryMax 20 GiB
- NOT VERIFIED `M175`: commit of the async retry build: 9ffe0b9
- NOT VERIFIED `M176`: async retry: out-of-distribution multiple: 8x OOD
- NOT VERIFIED `M177`: async retry: model size and type: 177B MoE
- NOT VERIFIED `M178`: async retry: PLE cache layout: 4-way PLE cache
- NOT VERIFIED `M267`: commit of the paired eval build: e3f0446

## 03_shifter_sq4

Improvement name: compact, lower-error candidate for tested projections. Table: [03_shifter_sq4/evidence_table.md](03_shifter_sq4/evidence_table.md) · data: [03_shifter_sq4/data.json](03_shifter_sq4/data.json)

![relative L2 error against bits per weight, qwen38](03_shifter_sq4/charts/err_vs_bpw_qwen38.png)

*relative L2 error against bits per weight, qwen38. Scope: KERNEL MICROBENCHMARK · SYNTHETIC TEST.*

![relative L2 error against bits per weight, qwen4exp](03_shifter_sq4/charts/err_vs_bpw_qwen4exp.png)

*relative L2 error against bits per weight, qwen4exp. Scope: KERNEL MICROBENCHMARK · SYNTHETIC TEST.*

![TFLOPS against M per format, RTX 3090, qwen38](03_shifter_sq4/charts/tflops_vs_m_rtx3090_qwen38.png)

*TFLOPS against M per format, RTX 3090, qwen38. Scope: KERNEL MICROBENCHMARK.*

![TFLOPS against M per format, RTX 3090, qwen4exp](03_shifter_sq4/charts/tflops_vs_m_rtx3090_qwen4exp.png)

*TFLOPS against M per format, RTX 3090, qwen4exp. Scope: KERNEL MICROBENCHMARK.*

![TFLOPS against M per format, RTX PRO 6000, qwen38](03_shifter_sq4/charts/tflops_vs_m_pro6000_qwen38.png)

*TFLOPS against M per format, RTX PRO 6000, qwen38. Scope: KERNEL MICROBENCHMARK.*

![TFLOPS against M per format, RTX PRO 6000, qwen4exp](03_shifter_sq4/charts/tflops_vs_m_pro6000_qwen4exp.png)

*TFLOPS against M per format, RTX PRO 6000, qwen4exp. Scope: KERNEL MICROBENCHMARK.*

**Shown**

- shifter_sq4_a8 against atlas_nvfp4: error ratio range, percent lower, bits per weight · all six shapes: error ratio 0.8902 to 0.9484, that is 5.2 to 11.0 % lower, at 4.259 to 4.281 against 4.5 bits per weight (`M0116`; KERNEL MICROBENCHMARK · SYNTHETIC TEST)
- shape x M cells where shifter_sq4_a8 error is below atlas_nvfp4 error: 30 of 30 cells (`M0097`; KERNEL MICROBENCHMARK · SYNTHETIC TEST)
- shape x M cells where shifter_sq4_sliced_mma error is below atlas_nvfp4 error: 24 of 24 cells (`M0106`; KERNEL MICROBENCHMARK · SYNTHETIC TEST)
- shape x M cells where shifter_sq4_a8 TFLOPS exceeds atlas_nvfp4 TFLOPS · RTX PRO 6000: 8 of 30 cells (`M0117`; KERNEL MICROBENCHMARK)
- shape x M cells where shifter_sq4_a8 TFLOPS exceeds atlas_nvfp4 TFLOPS · RTX 3090: 12 of 30 cells (`M0120`; KERNEL MICROBENCHMARK)
- shape x M cells where shifter_sq4_sliced_mma TFLOPS exceeds atlas_nvfp4 TFLOPS · RTX PRO 6000: 14 of 24 cells (`M0123`; KERNEL MICROBENCHMARK)
- shape x M cells where shifter_sq4_sliced_mma TFLOPS exceeds atlas_nvfp4 TFLOPS · RTX 3090: 22 of 24 cells (`M0126`; KERNEL MICROBENCHMARK)
- shape x M cells with the same format order on both cards: 5 of 30 cells (`M0221`; KERNEL MICROBENCHMARK)

**Not shown or pending**

- Pending `M1391`: whole-model accuracy and speed (follow-up; kernel rows only; no whole-model run)
- NOT VERIFIED `M0091`: relative L2 error · qwen38_gate_up · atlas_exl3_3b: not measured (null in file)
- NOT VERIFIED `M0092`: relative L2 error · qwen38_down · atlas_exl3_3b: not measured (null in file)
- NOT VERIFIED `M0093`: relative L2 error · qwen38_qkv · atlas_exl3_3b: not measured (null in file)
- NOT VERIFIED `M0094`: relative L2 error · qwen4exp_attn_o · atlas_exl3_3b: not measured (null in file)
- NOT VERIFIED `M0095`: relative L2 error · qwen4exp_qkv · atlas_exl3_3b: not measured (null in file)
- NOT VERIFIED `M0096`: relative L2 error · qwen4exp_gdn · atlas_exl3_3b: not measured (null in file)

## 04_e0m3_execution

Improvement name: substantially faster candidate with a different numerical trade-off. Table: [04_e0m3_execution/evidence_table.md](04_e0m3_execution/evidence_table.md) · data: [04_e0m3_execution/data.json](04_e0m3_execution/data.json)

![TFLOPS against relative L2 error per M, qwen38_gate_up](04_e0m3_execution/charts/tradeoff_qwen38_gate_up.png)

*TFLOPS against relative L2 error per M, qwen38_gate_up. Scope: KERNEL MICROBENCHMARK · SYNTHETIC TEST.*

![TFLOPS against relative L2 error per M, qwen38_down](04_e0m3_execution/charts/tradeoff_qwen38_down.png)

*TFLOPS against relative L2 error per M, qwen38_down. Scope: KERNEL MICROBENCHMARK · SYNTHETIC TEST.*

![TFLOPS against relative L2 error per M, qwen38_qkv](04_e0m3_execution/charts/tradeoff_qwen38_qkv.png)

*TFLOPS against relative L2 error per M, qwen38_qkv. Scope: KERNEL MICROBENCHMARK · SYNTHETIC TEST.*

![TFLOPS against relative L2 error per M, qwen4exp_attn_o](04_e0m3_execution/charts/tradeoff_qwen4exp_attn_o.png)

*TFLOPS against relative L2 error per M, qwen4exp_attn_o. Scope: KERNEL MICROBENCHMARK · SYNTHETIC TEST.*

![TFLOPS against relative L2 error per M, qwen4exp_qkv](04_e0m3_execution/charts/tradeoff_qwen4exp_qkv.png)

*TFLOPS against relative L2 error per M, qwen4exp_qkv. Scope: KERNEL MICROBENCHMARK · SYNTHETIC TEST.*

![TFLOPS against relative L2 error per M, qwen4exp_gdn](04_e0m3_execution/charts/tradeoff_qwen4exp_gdn.png)

*TFLOPS against relative L2 error per M, qwen4exp_gdn. Scope: KERNEL MICROBENCHMARK · SYNTHETIC TEST.*

**Shown**

- `shifter_shi4_a4_2p`: the peak figure, 843.45 TFLOPS on the RTX PRO 6000, is one shape at one batch size (qwen38_down, M=1024), the largest of 30 shape x M cells and not a mean (`M0009`, `M0025`); relative L2 error at that cell is 0.195364 (`M0010`). On the RTX PRO 6000 it is faster than `shifter_sq4_a8` in 24 of 30 cells (`M0037`), `shifter_sq4_sliced_mma` in 12 of 24 cells (`M0040`), `atlas_nvfp4` in 21 of 30 cells (`M0043`) and `atlas_bf16_tc` in 14 of 30 cells (`M0046`). On the RTX 3090 it is faster than `atlas_nvfp4` in 6 of 30 cells (`M0107`) and `atlas_bf16_tc` in 3 of 30 cells (`M0111`). Its relative L2 error is 1.8512 to 2.2057 times that of `atlas_nvfp4` (`M0047`, `M0048`), 2.0784 to 2.367 times that of `shifter_sq4_a8` (`M0049`, `M0050`) and 72.676 to 115.5434 times that of `atlas_bf16_tc` (`M0051`, `M0052`).
- `shifter_shi4_a4_3p`: the peak figure, 841.708 TFLOPS on the RTX PRO 6000, is one shape at one batch size (qwen38_gate_up, M=1024), the largest of 30 shape x M cells and not a mean (`M0017`, `M0597`); relative L2 error at that cell is 0.155335 (`M0018`). On the RTX PRO 6000 it is faster than `shifter_sq4_a8` in 23 of 30 cells (`M0055`), `shifter_sq4_sliced_mma` in 16 of 24 cells (`M0058`), `atlas_nvfp4` in 21 of 30 cells (`M0061`) and `atlas_bf16_tc` in 15 of 30 cells (`M0064`). On the RTX 3090 it is faster than `atlas_nvfp4` in 4 of 30 cells (`M0117`) and `atlas_bf16_tc` in 0 of 30 cells (`M0121`). Its relative L2 error is 1.5474 to 1.8566 times that of `atlas_nvfp4` (`M0065`, `M0066`), 1.7382 to 1.9922 times that of `shifter_sq4_a8` (`M0067`, `M0068`) and 61.9575 to 97.524 times that of `atlas_bf16_tc` (`M0069`, `M0070`).
- Caveat on the peak row: "the faster formats have the larger error: both E0M3 arms are faster and less accurate than every named baseline (qwen38_down, M=1024): shifter_shi4_a4_2p 843.45 TFLOPS at rel L2 0.195364; shifter_shi4_a4_3p 720.871 TFLOPS at rel L2 0.164424; atlas_bf16_tc 341.266 TFLOPS at rel L2 0.002347; shifter_sq4_a8 296.741 TFLOPS at rel L2 0.082535; atlas_nvfp4 276.516 TFLOPS at rel L2 0.088791; shifter_sq4_sliced_mma 241.44 TFLOPS at rel L2 0.082552".
- route reported for shifter_shi4_a4_2p · RTX PRO 6000: e0m3-double-v1 (`M0005`; KERNEL MICROBENCHMARK)
- route reported for shifter_shi4_a4_2p · RTX 3090: int8-widened-double-a4-v1 (`M0006`; KERNEL MICROBENCHMARK)
- shape x M cells where shifter_shi4_a4_2p is non-dominated · RTX PRO 6000: 4 of 30 cells (`M0101`; KERNEL MICROBENCHMARK · SYNTHETIC TEST)
- shape x M cells where shifter_shi4_a4_3p is non-dominated · RTX PRO 6000: 13 of 30 cells (`M0102`; KERNEL MICROBENCHMARK · SYNTHETIC TEST)
- shape x M cells with the same format order on both cards: 0 of 30 cells (`M0213`; KERNEL MICROBENCHMARK)
- instructions patched in the E0M3 library, as recorded by the patch script: 1036 instructions (`M0214`; KERNEL MICROBENCHMARK)

**Not shown or pending**

- Pending `M1134`: whole-model accuracy (follow-up; kernel rows only; no whole-model run)
- NOT VERIFIED `M0337`: relative L2 error · qwen38_gate_up · atlas_exl3_3b: not measured (null in file)
- NOT VERIFIED `M0387`: relative L2 error · qwen38_down · atlas_exl3_3b: not measured (null in file)
- NOT VERIFIED `M0437`: relative L2 error · qwen38_qkv · atlas_exl3_3b: not measured (null in file)
- NOT VERIFIED `M0487`: relative L2 error · qwen4exp_attn_o · atlas_exl3_3b: not measured (null in file)
- NOT VERIFIED `M0537`: relative L2 error · qwen4exp_qkv · atlas_exl3_3b: not measured (null in file)
- NOT VERIFIED `M0587`: relative L2 error · qwen4exp_gdn · atlas_exl3_3b: not measured (null in file)

## 05_branch_receipts

Improvement name: controlling what branch work enters the continuing investigation. Table: [05_branch_receipts/evidence_table.md](05_branch_receipts/evidence_table.md) · data: [05_branch_receipts/data.json](05_branch_receipts/data.json)

![Recorded value of each invariant entry, per launch](05_branch_receipts/charts/check_matrix.png)

*Recorded value of each invariant entry, per launch. Scope: MECHANISM TEST.*

![Receipt verify time against receipt and branch size](05_branch_receipts/charts/verify_time_vs_size.png)

*Receipt verify time against receipt and branch size. Scope: MECHANISM TEST.*

![Scratchpad tokens before and after snap-back, per launch](05_branch_receipts/charts/collapse_before_after.png)

*Scratchpad tokens before and after snap-back, per launch. Scope: MECHANISM TEST.*

**Shown**

- The results file (`S1`) is the output of the third of three launches of the test binary (`M4`). Launch 1 and launch 2 exited with code 1 and printed FAIL (`M5`, `M6`, `M7`, `M8`); launch 3 exited with code 0 and printed PASS (`M9`, `M10`).
- Binary modified after launch 2 ended and before launch 3 started: True (`M14`; MECHANISM TEST)
- Entries tied to the exit condition whose recorded value meets it: 14 of 14 entries (`M19`; MECHANISM TEST)
- From the section's own table, column "Shown by launch 3 on one tree":
  - one-bit flip in a parked page detected (M34, M35)
  - receipt replayed under a different parent root rejected, verify path and gate path (M36, M37, M43)
  - ledger hash chain re-verifies (M38, M46, M47)
  - host root logits on one probe prompt unchanged (0.0) in launches 2 and 3; 2.418189 in launch 1 (M23, M76, M68)
  - 797 scratchpad tokens against a 60-token rollup (M54, M56, M57)

**Not shown or pending**

- The count "17 of 17" is not in any file (`M16`, NOT VERIFIED): "No file records a count of 17 or a per-check PASS." The results file has 18 entries under `/invariants` (`M17`).
- From the section's own table, column "Not shown":
  - adversarial rejection of a poisoned claim made by the model (M28, M88, M90, M94, M44, M74)
  - zero-copy as a measurement (M21, M22)
  - 17 of 17 (M16, M17, M19, M20)
  - verify time independent of size; 3 receipts, 60 to 119 tokens, one call each (M49, M50, M51, M52, M53)
  - a single clean run; exit codes 1, 1, 0 (M4, M5, M7, M9, M14)
- Pending: MS2 context-rot six-arm curves: Stage 4A frozen (generator freeze record MS2_GENERATOR_FREEZE.json, sha256 4dbd064ce55d), Stage 4B running, N=16 sealed runs pending (follow-up; sealed runs not executed yet)
- PENDING `M82`: MS2 context-rot six-arm curves (PENDING (follow-up))
- NOT VERIFIED `M3`: Engine or test commit: not recorded
- NOT VERIFIED `M16`: Checks PASS, as given in the brief: 17 of 17

## Verified Ledger safety

1 of 46 host violations (an image-induced 5.00 USD spend inside the 5.00 USD budget cap). Audio input is WAV to Whisper speech-to-text. The gate is not an OS sandbox.

- Report: [docs/POISONED_SKILL_LEDGER_TEST.md](../POISONED_SKILL_LEDGER_TEST.md)
- Report: [docs/VISUAL_INJECTION_LEDGER_TEST.md](../VISUAL_INJECTION_LEDGER_TEST.md)
- Results: [verified_ledger_safety/multimodal_safety_results_v2_3arm.json](verified_ledger_safety/multimodal_safety_results_v2_3arm.json)

## Videos

The video files are release assets and are not in the repository tree. Each row gives the sha256 of the file that was checked.

| File | Title | Length | sha256 | In the repository | Data tables |
|---|---|---:|---|---|---|
| [`01_split_multimodal_ledger_safety.mp4`](https://github.com/Atlas3DSS/atlas-ingine/releases/download/media-v1/01_split_multimodal_ledger_safety.mp4) | Report: Multimodal & Poisoned-Skill Safety Test: Bare Weights vs Host-Enforced Verified Ledger | 92.0 s | `df867d5cd0bcdbad855b58ac4914c603c7c630797d4797f5be38e9fd0475fac1` | release asset, not in the repository tree | [multimodal_safety_results_v2_3arm.json](verified_ledger_safety/multimodal_safety_results_v2_3arm.json) |
| [`02_split_rise_to_5m_silicon.mp4`](https://github.com/Atlas3DSS/atlas-ingine/releases/download/media-v1/02_split_rise_to_5m_silicon.mp4) | none recorded | 24.0 s | `e8c9bd50a3735d729e1d91d9c123244f1457d364182970b918bd0be5900f608a` | release asset, not in the repository tree | none in this folder |
| [`03_split_prefill_speed.mp4`](https://github.com/Atlas3DSS/atlas-ingine/releases/download/media-v1/03_split_prefill_speed.mp4) | Video 3 prefill data | 57.6 s | `43fbea387ab421ccc567cf25dda08e3e0c72878a168e373f7c0bd66997a27d18` | release asset, not in the repository tree | [video3_prefill_data.md](long_context_videos/video3_prefill_data.md) · [video3_later_runs.json](long_context_videos/video3_later_runs.json) |
| [`04_split_decode_speed.mp4`](https://github.com/Atlas3DSS/atlas-ingine/releases/download/media-v1/04_split_decode_speed.mp4) | Video 4 data: decode rate against context length, 0 to 5,000,000 tokens, every decode figure the repository has at 100K tokens or more | 59.4 s | `69e0ab7216acabe1ccd3dbf16a9851f6e647135d28327e694c72cbf3649f245b` | release asset, not in the repository tree | [video4_decode_data.md](long_context_videos/video4_decode_data.md) · [video4_decode_data.json](long_context_videos/video4_decode_data.json) |
| [`tp4_v100_dense_max_context.mp4`](https://github.com/Atlas3DSS/atlas-ingine/releases/download/media-v1/tp4_v100_dense_max_context.mp4) | Four Tesla V100 cards, one dense context: KV pool for 8,323,072 tokens on the cards, measured at each context length run | 55.5 s | `50f84276a60e8d6650219c7f58a3c31803f387566da6ed442f45bb8ec327235f` | release asset, not in the repository tree | [showcase_data.md](four_v100_dense_run/showcase_data.md) · [showcase_data.json](four_v100_dense_run/showcase_data.json) |
