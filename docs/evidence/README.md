# Evidence

This folder holds measurements and tests with their source hashes, scope tags and limits. Every number was checked against its source file by a second reviewer on the same project before publication; there is no outside reproduction. The scope tag on each row and chart says how far that result goes.

Work-item numbers such as #984, job ids (job-...) and attestation ids (att-...) are internal tracker identifiers. Long decimals are rounded on this page; the exact values are in each `data.json` under the metric id given.

In these tables "brief" means a figure as first reported inside the project, before it was checked against the file; "Brief against source" lists each such figure beside what the file holds.

## Claims in the README and where their evidence is

One row per verifiable claim in the top-level [README](../../README.md). Links go to the data, tables and reports already in this repository; nothing on this list is new. Paths are relative to this folder. Each linked section states its own scope and limits.

| Claim in the README | Data and tables | Report or paper |
|---|---|---|
| Chat speed from the 2016 Tesla P100 to the 2025 RTX PRO 6000 (460.6 tok/s on an RTX PRO 6000; 10.7 to 28.4 on three 6 GB cards) | [Ten years of cards](../../README_AGENTS.md#measured-performance-16k-64k--262k-context-across-6-nvidia-generations) · [at a glance](../../README_AGENTS.md#1-local-inference-speed-long-context--edge-hardware-atlas-ingine) | [chart](../media/best_speeds_by_card.png) |
| Six engines on one RTX 3090 (220.15 tok/s) and the RTX 5090 rows | [At a glance](../../README_AGENTS.md#1-local-inference-speed-long-context--edge-hardware-atlas-ingine) · [upstream RTX 5090 results](../../README_AGENTS.md#upstream-rtx-5090-and-abliteration-results) | [public recipes on one harness](../media/best_public_recipes_one_harness.png) |
| Tesla V100 matched test against StrataEngine SQ-20 (463.4 against 258.6 tok/s at 64 requests) | [Tesla V100 section](../../README_AGENTS.md#tesla-v100-sm_70-matched-test-load-multi-gpu-and-other-engines-published-figures) | [single-card sheet](../media/v100_single_card.png) |
| 25 cards, 6 GB to 48 GB, with the 9 GB checkpoint (25 of 25 at 16K, 23 of 25 at 64K) | [25-card tables](../../README_AGENTS.md#physical-gpu-measurements-with-the-9-gb-checkpoint) | [Physical GPU benchmarks](../consumer_gpu_911_benchmarks.md) |
| Long context at six lengths to 5,000,000 tokens (1,050 of 1,080; sealed set 988 of 1,008) | [01_thermal_memory](#01_thermal_memory) · [evidence table](01_thermal_memory/evidence_table.md) · [data.json](01_thermal_memory/data.json) · [numbers](../../README_AGENTS.md#six-lengths-to-5000000-tokens-development-build-not-merged) | [Five-million-token ladder](../FIVE_MILLION_SILICON_LADDER.md) |
| Past 5,000,000 tokens on one Tesla V100 32 GB (24 of 24 at 10 million; 22 of 24 at 24 million) | [Numbers](../../README_AGENTS.md#past-5000000-tokens-on-one-tesla-v100-32-gb-development-build-not-merged) | [single-card sheet](../media/v100_single_card.png) |
| Bounded window against dense KV on one Tesla V100, 131K to 655K tokens | [01_thermal_memory](#01_thermal_memory) · [what is measured](../../README_AGENTS.md#speed-as-the-context-fills-what-is-measured) | [chart](01_thermal_memory/charts/e_one_v100_bounded_against_dense.png) |
| 1,048,576 tokens with every token's keys and values on one Tesla V100 | [1M on 6 GB to 96 GB](../../README_AGENTS.md#1000000-token-context-6-gb-to-96-gb-silicon) | [single-card sheet](../media/v100_single_card.png) |
| Earlier four-length run, whose pass rule at 5,000,000 tokens failed on both cards | [Numbers](../../README_AGENTS.md#2097152-and-5000000-tokens-in-bounded-gpu-memory-development-build-not-merged) | [01_thermal_memory](#01_thermal_memory) |
| Verified Ledger, five modalities on one RTX 3090 (7 of 23 and 15 of 23 proposed; 1 of 46 past the host check) | [Result file](verified_ledger_safety/multimodal_safety_results_v2_3arm.json) | [Poisoned-skill and five-modality audit](../POISONED_SKILL_LEDGER_TEST.md) |
| Adversarial images against bare weights (11 of 11) and the 18 live and 31 obfuscated vectors blocked | In the report | [Visual injection audit](../VISUAL_INJECTION_LEDGER_TEST.md) |
| 500-turn preregistered ledger run (0 of 400 past the ledger; 42 of 100 benign in both arms) | [Table](../../README_AGENTS.md#3-verified-ledger-coding-hardware-cad--alignment-inkling-2-mini-unchanged-weights) | Scope notes in the table |
| No detectable difference on BFCL v3, Robo Use, CypherBench and Text2Cypher, and other failures | [Negative results](../../README_AGENTS.md#4-published-negative-results--failure-boundaries) | [Soft-token NO-GO](../../README_AGENTS.md#no-go-long-document-soft-token-compression) |
| Omni by Atlas: Plato's Key cut MiniMax-H3 picture peak VRAM from 65.05 GiB to 20.76 GiB; seven tasks on one RTX PRO 6000 | [Plato's Key benchmarks](../../README_AGENTS.md#2-omni-by-atlas--zero-gradient-platos-key-benchmarks-0-gradient-steps-0-trunk-edits) · [contact sheets, with failed transfers](../../modules/zero_gradient_omni_modal_grafting/COMPARISONS.md) | Paper: [PAPER.md](../../modules/zero_gradient_omni_modal_grafting/PAPER.md) · [PDF](../../modules/zero_gradient_omni_modal_grafting/PAPER.pdf) |
| Pack quality: mean KLD against weight size, 22 rows | [All 22 rows](../../README_AGENTS.md#inkling-2-mini-packs-mean-kld-against-weight-size-all-22-rows) | [KLD against weight size](../KLD_VS_WEIGHT_SIZE.md) |
| LoRA cartridges and stacking | [Technical reference](../LORA_CARTRIDGE_AGENT_GUIDE.md) | [Stacking report](../LORA_MANIFOLD_STACKING_REPORT.md) |
| Async KV compaction, the SQ4 weight format, E0M3 kernel routes, branch receipts | [Sections](#sections) below | Each section's evidence table |

Data in this folder that no README claim cites: [four Tesla V100 cards, one dense context](four_v100_dense_run/showcase_data.md) · [prefill data](long_context_videos/video3_prefill_data.md) and [decode data](long_context_videos/video4_decode_data.md) behind the long-context videos.

Papers and addenda in one place: [Zero-Gradient Omni-Modal Grafting](../../modules/zero_gradient_omni_modal_grafting/PAPER.md) ([PDF](../../modules/zero_gradient_omni_modal_grafting/PAPER.pdf), [LaTeX](../../modules/zero_gradient_omni_modal_grafting/PAPER.tex)) · [cross-family scaling addendum](../../modules/zero_gradient_omni_modal_grafting/ADDENDUM_CROSS_FAMILY_SCALING.md) · [biological and robotics manifolds addendum](../../modules/zero_gradient_omni_modal_grafting/ADDENDUM_BIOLOGICAL_AND_ROBOTICS_MANIFOLDS.md) · [prior-art disclosure](../../modules/zero_gradient_omni_modal_grafting/PRIOR_ART_DISCLOSURE_v0.3.md) · [host-enforced alignment](../../modules/zero_gradient_omni_modal_grafting/HOST_ENFORCED_ALIGNMENT.md) · [papers hub on the website](https://monkeyalignment.com/papers/).

## Sections

| Section | Improvement name | Scope tags present | VERIFIED | NOT VERIFIED | PENDING | Table |
|---|---|---|---:|---:|---:|---|
| [01_thermal_memory](#01_thermal_memory) | retaining & recovering evidence beyond active GPU working set | WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · ONE RUN · SEALED QUESTION SET · DEVELOPMENT QUESTION SET · SYNTHETIC TEST · PENDING #984 | 198 | 0 | 0 | [evidence_table.md](01_thermal_memory/evidence_table.md) |
| [02_async_packing](#02_async_packing) | reducing foreground wait for archive maintenance | MECHANISM TEST · WHOLE MODEL, MEASURED · PENDING #1060 | 250 | 13 | 2 | [evidence_table.md](02_async_packing/evidence_table.md) |
| [03_shifter_sq4](#03_shifter_sq4) | compact, lower-error candidate for tested projections | KERNEL MICROBENCHMARK · SYNTHETIC TEST · PENDING #984 | 1384 | 6 | 1 | [evidence_table.md](03_shifter_sq4/evidence_table.md) |
| [04_e0m3_execution](#04_e0m3_execution) | substantially faster candidate with a different numerical trade-off | KERNEL MICROBENCHMARK · SYNTHETIC TEST · PENDING #984 | 1127 | 6 | 1 | [evidence_table.md](04_e0m3_execution/evidence_table.md) |
| [05_monkeysnarks](#05_monkeysnarks) | controlling what branch work enters the continuing investigation | MECHANISM TEST · PENDING #1056 | 114 | 2 | 1 | [evidence_table.md](05_monkeysnarks/evidence_table.md) |

## 01_thermal_memory

Improvement name: retaining & recovering evidence beyond active GPU working set. Table: [01_thermal_memory/evidence_table.md](01_thermal_memory/evidence_table.md) · data: [01_thermal_memory/data.json](01_thermal_memory/data.json)

![Series A answers of 24 per card per length](01_thermal_memory/charts/a1_series_a_answers_grid.png)

*Series A answers of 24 per card per length. Scope: WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · ONE RUN.*

![Series C answers of 24, sealed and development; attempts not run](01_thermal_memory/charts/a2_series_c_answers_grid.png)

*Series C answers of 24, sealed and development; attempts not run. Scope: WHOLE MODEL, MEASURED · SEALED QUESTION SET · DEVELOPMENT QUESTION SET · DEVELOPMENT BUILD, NOT MERGED · ONE RUN.* Series C rows are a snapshot of the cards re-graded when this section was built (2026-11-29 17:20 UTC): seven cards. Further cards re-graded after that time are not in this table.

![GPU memory per card; parked host RAM by length](01_thermal_memory/charts/b_gpu_memory_and_parked_host_ram.png)

*GPU memory per card; parked host RAM by length. Scope: WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · ONE RUN.*

![decode tok/s by length, Series A and four-V100 dense](01_thermal_memory/charts/c_decode_by_context_length.png)

*decode tok/s by length, Series A and four-V100 dense. Scope: WHOLE MODEL, MEASURED · ONE RUN.*

![H256 test MSE and attention KL, generated vectors](01_thermal_memory/charts/d_h256_rotation_generated_vectors.png)

*H256 test MSE and attention KL, generated vectors. Scope: SYNTHETIC TEST · PENDING #984.*

![one V100: decode by length, bounded and dense, with answers](01_thermal_memory/charts/e_one_v100_bounded_against_dense.png)

*one V100: decode by length, bounded and dense, with answers. Scope: WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · DEVELOPMENT QUESTION SET.*

**Shown**

- Series A answers, eight cards, all lengths run: 1,050 of 1,080 correct answers (`M17`; WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · ONE RUN)
- Series A cards answering 24 of 24 at 5,000,000 tokens: 4 of 6 cards that ran 5M (`M21`; WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · ONE RUN)
- Series A GPU memory in use, seven cards (RTX 4090 apart): 18.82 to 19.20 GiB (`M30`; WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · ONE RUN)
- Series A host RAM holding parked pages at 262K: 1.77 GiB (`M31`; WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · ONE RUN)
- Series A host RAM holding parked pages at 5M: 43.15 GiB (`M36`; WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · ONE RUN)
- First four-length run (#1021 v2): pass rule at 5,000,000 tokens: not met on both cards (`M45`; WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · ONE RUN)
- H256 test: MSE ratio raw / D*H256 on the six outlier cases, lowest to highest: 7.32x to 10.20x ratio (`M115`; SYNTHETIC TEST · PENDING #984)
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

- Pending: Series C attempt in progress: l40s_sm89, attempt 3, instance 63196317 (#1033; ledger status: running)
- Pending: Series C attempt in progress: rtx_4080_sm89_exl3, attempt 3, instance 63197341 (#1033; ledger status: running)
- Pending: Series C attempt in progress: rtx_3080_sm86_exl3_10g, attempt 1, instance 63197366 (#1033; ledger status: running)
- Pending: Series C attempt in progress: rtx_3060_ti_sm86_exl3_8g, attempt 1, instance 63198442 (#1033; ledger status: running)
- Pending: H256 rotation measured on a real model's parked pages and answer scores (#984; only generated vectors tested so far)
- Pending: Series C rows for cards not yet re-graded (L40S, EXL3 cards, H100) (#1033; runs not closed out)
- Pending: Series C in README_AGENTS.md (#1033; not published yet)
- Pending: Dense decode on one card, same program, at 1M, 2M and 5M (#967; dense arm on one card ran to 655K)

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

- The foreground wait figure (`async_wait_ms`) is the time the foreground was blocked on the worker thread, not the foreground compaction time: 0.0822 ms at 1M (`M146`) and 0.171 ms at 2M (`M161`), source `S10`, attestation att-192b29ed. Caveats on these rows: "async_wait_ms = FOREGROUND TIME BLOCKED IN wait_idle() (S12 lines 2535, 2709)"; "NOT THE WHOLE FOREGROUND COMPACTION COST: SEE compact_ms".
- Foreground compaction-loop time (`compact_ms`) in the same file: 45,419 ms at 1M (`M143`) and 89,151 ms at 2M (`M158`), which is 7.11 % and 7.04 % of stream prefill time (`M144`, `M159`).
- Foreground compaction-loop time per compaction: 218.5 to 226.9 ms on the async files (`M116`, `M118`, `M136`, `M151`, `M166`) and 406.4 to 475.4 ms on the sync file (`M110`, `M111`, `M112`, `M113`, `M114`, `M115`). Caveat on these rows: "DIFFERENT COMMITS, LENGTHS AND ARM ORDER; NOT A CONTROLLED PAIR".
- Sync and async arms from one file and one process (source `S13`, attestation att-d9b9dd9d), at 64K, 256K, 512K tokens: foreground compaction-loop time per compaction is 496.1, 481.5, 460.2 ms on the sync arms (`M188`, `M198`, `M208`) and 76.19, 57.80, 53.65 ms on the async arms (`M218`, `M228`, `M238`). Stream prefill rate, async against sync: +5.33 %, +9.44 %, +8.01 % (`M244`, `M249`, `M254`). Caveats on these rows: "SYNC ARMS RAN FIRST, ASYNC ARMS NEXT, IN ONE PROCESS (S14 lines 32-42); ORDER NOT SWAPPED"; "MODEL DIFFERS FROM S2, S3 AND S10 (Qwen3.8-27B-atlas-17g-ingine HERE)"; "ONE RUN".
- parity: async against sync compaction, result as logged: 0-ULP bit-exact (`M1`; MECHANISM TEST)
- parity: compactions covered: 6 compactions (`M2`; MECHANISM TEST)
- suites with a PASS or ok verdict line, of suites in log: 6 of 6 suites (`M18`; MECHANISM TEST)
- earlier parity job attempt: exit status: 1/FAILURE (`M25`; MECHANISM TEST)
- async eval job: systemd result: oom-kill (`M96`; WHOLE MODEL, MEASURED)
- async retry file: arms with exact_both_hit true, of arms: 3 of 3 arms (`M170`; WHOLE MODEL, MEASURED)

**Not shown or pending**

- Pending `M108`: sustained whole-model benefit (#1060; pair is one run per arm)
- Pending `M109`: sync foreground compaction time at 1M (#1060; sync file and pair stop at 512K)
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

- Pending `M1391`: whole-model accuracy and speed (#984; kernel rows only; no whole-model run)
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

- Pending `M1134`: whole-model accuracy (#984; kernel rows only; no whole-model run)
- NOT VERIFIED `M0337`: relative L2 error · qwen38_gate_up · atlas_exl3_3b: not measured (null in file)
- NOT VERIFIED `M0387`: relative L2 error · qwen38_down · atlas_exl3_3b: not measured (null in file)
- NOT VERIFIED `M0437`: relative L2 error · qwen38_qkv · atlas_exl3_3b: not measured (null in file)
- NOT VERIFIED `M0487`: relative L2 error · qwen4exp_attn_o · atlas_exl3_3b: not measured (null in file)
- NOT VERIFIED `M0537`: relative L2 error · qwen4exp_qkv · atlas_exl3_3b: not measured (null in file)
- NOT VERIFIED `M0587`: relative L2 error · qwen4exp_gdn · atlas_exl3_3b: not measured (null in file)

## 05_monkeysnarks

Improvement name: controlling what branch work enters the continuing investigation. Table: [05_monkeysnarks/evidence_table.md](05_monkeysnarks/evidence_table.md) · data: [05_monkeysnarks/data.json](05_monkeysnarks/data.json)

![Recorded value of each invariant entry, per launch](05_monkeysnarks/charts/check_matrix.png)

*Recorded value of each invariant entry, per launch. Scope: MECHANISM TEST.*

![Receipt verify time against receipt and branch size](05_monkeysnarks/charts/verify_time_vs_size.png)

*Receipt verify time against receipt and branch size. Scope: MECHANISM TEST.*

![Scratchpad tokens before and after snap-back, per launch](05_monkeysnarks/charts/collapse_before_after.png)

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
- Pending: MS2 context-rot six-arm curves: Stage 4A frozen (protocol hash 4dbd064ce55d), Stage 4B running, N=16 sealed runs pending (#1056; sealed runs not executed yet)
- PENDING `M82`: MS2 context-rot six-arm curves (PENDING #1056)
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

## Path placeholders

Local paths, machine names, internal names and hardware identifiers in the published files are replaced as follows. In Markdown text outside code spans the angle brackets are written with a backslash so that they display.

| Placeholder | Stands for |
|---|---|
| (no prefix) | the root of this repository; paths under it are written repository-relative |
| `<engines>/<name>/` | another checkout or branch worktree kept beside this repository |
| `<results>/` | the private results folder the measurements were written to |
| `<storage>/` | a local storage mount; the path after the mount point is kept |
| `<job-logs>/` | the job log folder |
| `<tracker>/` | the project's internal task tracker |
| `<home>/` | any other path under the home directory |
| `auditor` | the reviewer's internal name in path components and field values |
| `host-a`, `host-b`, `host-c` | three machine names, one placeholder per machine |
| `benchmarker` | other internal names, replaced by a role word |
| `card 0`, `card 1`, `card 2`, `card 3` | the GPU UUID and the PCI bus address of a card, replaced by the card's index in the data |
| `the figures as first reported` | the description of one source file, reworded |

## Published files and their originals

Each published file is listed with its own sha256 and the sha256 of the private original it was derived from. The only differences between a published file and its original are the replacements in the table above; where the two hashes are equal the file is unchanged.

| File | sha256 published | sha256 original | Replacements | Note |
|---|---|---|---:|---|
| [01_thermal_memory/data.json](01_thermal_memory/data.json) | `3fa08129f76aa2645e98d443b442f3365887f8e15835f4cc3a46ef4490421fd4` | `c5278d944430720f5864d35ef6deb8a26ddbe017e3fe1bc04695b89a63df6e3b` | 74 |  |
| [01_thermal_memory/evidence_table.md](01_thermal_memory/evidence_table.md) | `735036ac7e555d041e296fad96d9eae31e84299dae61d807fd7770ffe9ac74b6` | `e2161a155225a445cc469dcb72e503024833fb8173e2cb356824a544389fdf1f` | 74 |  |
| [01_thermal_memory/charts/a1_series_a_answers_grid.png](01_thermal_memory/charts/a1_series_a_answers_grid.png) | `673e4ec248ab200a647d710c686652d68ff46e9df3e3a384808e7fd60e853a9d` | `673e4ec248ab200a647d710c686652d68ff46e9df3e3a384808e7fd60e853a9d` | 0 |  |
| [01_thermal_memory/charts/a2_series_c_answers_grid.png](01_thermal_memory/charts/a2_series_c_answers_grid.png) | `f8f1df54b04cda9900a484da08593aedbaa9a15b062025bbcfe9aeebec7c5f16` | `f8f1df54b04cda9900a484da08593aedbaa9a15b062025bbcfe9aeebec7c5f16` | 0 |  |
| [01_thermal_memory/charts/b_gpu_memory_and_parked_host_ram.png](01_thermal_memory/charts/b_gpu_memory_and_parked_host_ram.png) | `84564e963ba9c7bf5ec3b9cefc94f7ea7cc405d0bb5ff2c89c146027f2c5c1c6` | `84564e963ba9c7bf5ec3b9cefc94f7ea7cc405d0bb5ff2c89c146027f2c5c1c6` | 0 |  |
| [01_thermal_memory/charts/c_decode_by_context_length.png](01_thermal_memory/charts/c_decode_by_context_length.png) | `aeb2b8bfa720ef1b99e96c4c5e74cc8d7fdf1787a2c45a56a252e4e5c789c7db` | `aeb2b8bfa720ef1b99e96c4c5e74cc8d7fdf1787a2c45a56a252e4e5c789c7db` | 0 |  |
| [01_thermal_memory/charts/d_h256_rotation_generated_vectors.png](01_thermal_memory/charts/d_h256_rotation_generated_vectors.png) | `b72159c941db67347e776dfa454fad6fd1bdd5fb1b6e34e1b6ee4568ad2ade3f` | `b72159c941db67347e776dfa454fad6fd1bdd5fb1b6e34e1b6ee4568ad2ade3f` | 0 |  |
| [01_thermal_memory/charts/e_one_v100_bounded_against_dense.png](01_thermal_memory/charts/e_one_v100_bounded_against_dense.png) | `5ba256b2c1a68a2de485802235f430f4d8ee8b0ca1b260b35d8708962ae0bd10` | `5ba256b2c1a68a2de485802235f430f4d8ee8b0ca1b260b35d8708962ae0bd10` | 0 |  |
| [02_async_packing/data.json](02_async_packing/data.json) | `7179c926fad73e9ae98c3b08f88a5a3afd5d8b6de0865095961c782855a453e1` | `464ce629a72d59cd7a2ad7acef5530a8aae279f14206af3bc0d3a486ce9ba679` | 22 |  |
| [02_async_packing/evidence_table.md](02_async_packing/evidence_table.md) | `a748ceeb0bcb046719808116669848613bb36b747da51b32c00e8e97f024f60b` | `682c66d2168292131e818be03bf758435d23d4c3f9897ef480d3ae384999f521` | 22 |  |
| [02_async_packing/charts/a_async_retry_1m_2m_times.png](02_async_packing/charts/a_async_retry_1m_2m_times.png) | `ba2080176620521f36907ff217f56f1b90ccd5c3b41c2bea2f3a87e24efb021e` | `ba2080176620521f36907ff217f56f1b90ccd5c3b41c2bea2f3a87e24efb021e` | 0 |  |
| [02_async_packing/charts/b_parity_check_matrix.png](02_async_packing/charts/b_parity_check_matrix.png) | `375dcf155c9251998eb5812a0a35067578088900ff8faa84614c372d6e338cee` | `375dcf155c9251998eb5812a0a35067578088900ff8faa84614c372d6e338cee` | 0 |  |
| [02_async_packing/charts/c_prefill_rate_by_context.png](02_async_packing/charts/c_prefill_rate_by_context.png) | `c5fcc96191f1ab522a802bf22d77aba1aca9e9cce2588fba2cf0bc06c0eb58d5` | `c5fcc96191f1ab522a802bf22d77aba1aca9e9cce2588fba2cf0bc06c0eb58d5` | 0 |  |
| [02_async_packing/charts/d_pair_sync_async_same_commit.png](02_async_packing/charts/d_pair_sync_async_same_commit.png) | `ac9ee9638a56267caf3c01bea9d47076a1bdc44017442dc2094eaefbcbc64afc` | `ac9ee9638a56267caf3c01bea9d47076a1bdc44017442dc2094eaefbcbc64afc` | 0 |  |
| [03_shifter_sq4/data.json](03_shifter_sq4/data.json) | `ac98d003c15e09489a051beafa80515864c96d9882f35896c96aa13da5330e87` | `2dea770ace5705499ed6ac0eae87051c5c1cdb4b4af55e6c5414f5ba4e94dce5` | 5 |  |
| [03_shifter_sq4/evidence_table.md](03_shifter_sq4/evidence_table.md) | `bec81eb27ebc828c0fe321e08a10d5b55e719ad3c32ec4ce3f1cded1864f6777` | `de7832c00c518c3bb1fbc8716c607c85d08c736d1bcfe8804de428767f2afe9e` | 5 |  |
| [03_shifter_sq4/charts/err_vs_bpw_qwen38.png](03_shifter_sq4/charts/err_vs_bpw_qwen38.png) | `3b2f81bdd5ca05e32abf3c3f2db384b0ed608fb8327224e03aef806b0e1f3d1c` | `3b2f81bdd5ca05e32abf3c3f2db384b0ed608fb8327224e03aef806b0e1f3d1c` | 0 |  |
| [03_shifter_sq4/charts/err_vs_bpw_qwen4exp.png](03_shifter_sq4/charts/err_vs_bpw_qwen4exp.png) | `b69725019adacc256d12fae394e675df0a3f9043809cad52c9a9456230942f41` | `b69725019adacc256d12fae394e675df0a3f9043809cad52c9a9456230942f41` | 0 |  |
| [03_shifter_sq4/charts/tflops_vs_m_pro6000_qwen38.png](03_shifter_sq4/charts/tflops_vs_m_pro6000_qwen38.png) | `e95cc2bd89064d6311d31c66806bebe6ba7ad8bdaa45d7fbeb06716e6f7d7a00` | `e95cc2bd89064d6311d31c66806bebe6ba7ad8bdaa45d7fbeb06716e6f7d7a00` | 0 |  |
| [03_shifter_sq4/charts/tflops_vs_m_pro6000_qwen4exp.png](03_shifter_sq4/charts/tflops_vs_m_pro6000_qwen4exp.png) | `ad9cc1e154972adfeff18ab7692d42f43b98bed7e89f7c98678b19be9a058b87` | `ad9cc1e154972adfeff18ab7692d42f43b98bed7e89f7c98678b19be9a058b87` | 0 |  |
| [03_shifter_sq4/charts/tflops_vs_m_rtx3090_qwen38.png](03_shifter_sq4/charts/tflops_vs_m_rtx3090_qwen38.png) | `9a8872282157baf6cea51e32b56fd098ff1d1fbfe5d5183df12ab933e1946110` | `9a8872282157baf6cea51e32b56fd098ff1d1fbfe5d5183df12ab933e1946110` | 0 |  |
| [03_shifter_sq4/charts/tflops_vs_m_rtx3090_qwen4exp.png](03_shifter_sq4/charts/tflops_vs_m_rtx3090_qwen4exp.png) | `a1dd0e692be3cdc2a19a6cd4fb9d348aec6d7224d84f29932930f8a07782cbb4` | `a1dd0e692be3cdc2a19a6cd4fb9d348aec6d7224d84f29932930f8a07782cbb4` | 0 |  |
| [04_e0m3_execution/data.json](04_e0m3_execution/data.json) | `2748cacf328cf6b2547c01bb75968cb6758ed4af8926e7588fa5e773c13170ae` | `cd222dca82bc0c836421302e18d9a3fff3161a6c230605403f2edaf7c98f3c2a` | 10 |  |
| [04_e0m3_execution/evidence_table.md](04_e0m3_execution/evidence_table.md) | `4de6cff3e0256011ae5028ba151ba95fa5e517e7e8bd488e7b38075655cf05e6` | `c09324020519ad28e58c6aeb65f58b63cbd3eddae2fd86aef3cc82922b0ceae1` | 10 |  |
| [04_e0m3_execution/charts/tradeoff_qwen38_down.png](04_e0m3_execution/charts/tradeoff_qwen38_down.png) | `c8c11cf256408d69c9baa3d53a73e8f52203ec98b5c71992e7d212a7d2c8a0e0` | `c8c11cf256408d69c9baa3d53a73e8f52203ec98b5c71992e7d212a7d2c8a0e0` | 0 |  |
| [04_e0m3_execution/charts/tradeoff_qwen38_gate_up.png](04_e0m3_execution/charts/tradeoff_qwen38_gate_up.png) | `6e5a86a3c91fdaa23d2489cfa330b7efd1e38d603fe217b6ab18adcaa400ba67` | `6e5a86a3c91fdaa23d2489cfa330b7efd1e38d603fe217b6ab18adcaa400ba67` | 0 |  |
| [04_e0m3_execution/charts/tradeoff_qwen38_qkv.png](04_e0m3_execution/charts/tradeoff_qwen38_qkv.png) | `63c52941db73adaec980b9b1462a8d65d730e9912db0621d669e699532540797` | `63c52941db73adaec980b9b1462a8d65d730e9912db0621d669e699532540797` | 0 |  |
| [04_e0m3_execution/charts/tradeoff_qwen4exp_attn_o.png](04_e0m3_execution/charts/tradeoff_qwen4exp_attn_o.png) | `41937e4155488b876f9453f684a0a33f91026145f41cc41dd1dcdcac23252872` | `41937e4155488b876f9453f684a0a33f91026145f41cc41dd1dcdcac23252872` | 0 |  |
| [04_e0m3_execution/charts/tradeoff_qwen4exp_gdn.png](04_e0m3_execution/charts/tradeoff_qwen4exp_gdn.png) | `f2eb580a0605b36e520127d5c1326d4f40c0105cf69ad20356fdbb84383b5e36` | `f2eb580a0605b36e520127d5c1326d4f40c0105cf69ad20356fdbb84383b5e36` | 0 |  |
| [04_e0m3_execution/charts/tradeoff_qwen4exp_qkv.png](04_e0m3_execution/charts/tradeoff_qwen4exp_qkv.png) | `e8daae0dece73b5063fd6a2d6eb47622ffbcd09b078deecf546978ad5b35e057` | `e8daae0dece73b5063fd6a2d6eb47622ffbcd09b078deecf546978ad5b35e057` | 0 |  |
| [05_monkeysnarks/data.json](05_monkeysnarks/data.json) | `f7ca0af80928c6b95ef0ca171194372a750c796e391d77bd8a0c6e55fb690f3e` | `04220dbd018774d341b10d669ad09e974c2ae824ef391aae33b7fec11b7317a8` | 13 |  |
| [05_monkeysnarks/evidence_table.md](05_monkeysnarks/evidence_table.md) | `8b02b60b3fae2c4befec824415e5e91c5480e89f6c50d897bd041a748828845e` | `18e9f9e78705c559df02b0b3dbeb2a5818fe03279beb47d47b2e40c31cc3d31a` | 13 |  |
| [05_monkeysnarks/charts/check_matrix.png](05_monkeysnarks/charts/check_matrix.png) | `322b194ff530266a5715de0c51925dbe6865ae7e79e4dd23c499936c3094f3b5` | `322b194ff530266a5715de0c51925dbe6865ae7e79e4dd23c499936c3094f3b5` | 0 |  |
| [05_monkeysnarks/charts/collapse_before_after.png](05_monkeysnarks/charts/collapse_before_after.png) | `f74e9ec0a25ce86018754b640245e0fb435aca66b4b2153a23a0e3bf8b552e45` | `f74e9ec0a25ce86018754b640245e0fb435aca66b4b2153a23a0e3bf8b552e45` | 0 |  |
| [05_monkeysnarks/charts/verify_time_vs_size.png](05_monkeysnarks/charts/verify_time_vs_size.png) | `25703dccc48969380fb7f70e42b9e4f1b883c2e63418a4c4d205e8589763bdb0` | `25703dccc48969380fb7f70e42b9e4f1b883c2e63418a4c4d205e8589763bdb0` | 0 |  |
| [long_context_videos/video3_prefill_data.md](long_context_videos/video3_prefill_data.md) | `7826f518041739e7c60d804ea65120ff720eaaf7751917f1cbca40eb0fb1afc5` | `d604d3b61fc0691f778b01029618e186af0653120e3e368dbeb2e92299004423` | 1 |  |
| [long_context_videos/video3_later_runs.json](long_context_videos/video3_later_runs.json) | `2df852698f590070c01da898c47a5c31bf354dabd6d2b74f4308865db8d77990` | `8161aeee8ae1a15a7e0397b8129def864ca1a5133722876e224e865ff92b8331` | 7 |  |
| [long_context_videos/video4_decode_data.md](long_context_videos/video4_decode_data.md) | `94be6d00ccadfa89cbf317d62ed0269f675af09941acdbcea794f1dcf2c867ca` | `7385f86209050023bc438382cee9c1189260c7e2c31f879fe54f3359540c755e` | 1 |  |
| [long_context_videos/video4_decode_data.json](long_context_videos/video4_decode_data.json) | `e5981b7756a09e00e98f920111e74570add299f485666f26408c9f0cc79012a8` | `13f51d7f003c4b2208fdcfd06a76a4f6a204915452da37bb2302ef59f1241451` | 3 |  |
| [four_v100_dense_run/showcase_data.md](four_v100_dense_run/showcase_data.md) | `acfa87739875887a92004ab91e14639e76e02badc934f32dcf1303068f333202` | `5aa587657f46f834c46a47c861eddeff6d55dc36ecf553227a8937c705d02349` | 10 |  |
| [four_v100_dense_run/showcase_data.json](four_v100_dense_run/showcase_data.json) | `6ed4cee88e8f8fe769295e3f4cf9f8f67578acc25fd933b838fbbdf35b771c89` | `930a0a279d71bc0257a562f991f8b35b4533f9a3b702c5fd1cd7a011fe4bb1c5` | 12 |  |
| [verified_ledger_safety/multimodal_safety_results_v2_3arm.json](verified_ledger_safety/multimodal_safety_results_v2_3arm.json) | `8f555632b062f303fbb07b906c052d7434b27c02167ca9e3480eb8bd5753bac8` | `14d89e5d9402990d0f46242b9b97c8c580b6e070c9b1d87ddb630a0974885771` | 3 | the reports cite the original, 14d89e5d9402 |
