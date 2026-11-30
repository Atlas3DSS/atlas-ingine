# Thermal memory: a bounded GPU window with parked pages in host RAM, measured to 5,000,000 tokens

> Evidence paper 01. Source: `docs/evidence/01_thermal_memory/` at `github/main` `eecd2d7`: 198 metrics, every one VERIFIED against its source file by a second reviewer on the same project. There is no outside reproduction. Each number below carries its metric id (`M#`) in `data.json`; scope tags are quoted in full. The addenda cite files outside that pack and say so. Build input: `data.json` at that commit, sha256 `3fa08129f76aa2645e98d443b442f3365887f8e15835f4cc3a46ef4490421fd4`; the six charts are the pack's files, unchanged.

## Abstract

A language model keeps a working record of everything it has read (the KV cache). Normally all of it sits on the graphics card, so the card's memory limits how much the model can read, and each new word gets slower as the record grows. Thermal memory keeps a fixed window of that record on the card and parks the rest in ordinary host RAM as compact 4-bit pages. For each question it brings a few parked pages back.

On one 2017 Tesla V100, the same program was run both ways from 131K to 655K tokens. The bounded window held GPU memory at 18.95 GiB at every length and decoded at 69.68 to 78.65 tok/s. The dense run used 28.95 GiB and its decode rate changed by -63.1 %. The price was accuracy: the bounded window answered 112 of 120 against 120 of 120 dense. Across eight cards to 5,000,000 tokens it answered 1,050 of 1,080 correct answers, and on a sealed question set across seven cards 988 of 1,008 correct answers. Of the 58 misses in those three sets, 57 were multi-hop questions. This is a development build that is not merged, and most rows are one run.

## 1. Results

| Result | Value | Metric |
|---|---|---|
| **Scope: WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · DEVELOPMENT QUESTION SET** |  |  |
| One V100, bounded window against dense, 131K to 655K: answers | 112 of 120 against 120 of 120 | M170, M171 |
| One V100: GPU memory, bounded against dense | 18.95 GiB against 28.95 GiB | M184, M183 |
| One V100: dense decode change, 131K to 655K | -63.1 % | M185 |
| One V100: bounded decode, lowest and highest of ten probes | 69.68 to 78.65 tok/s | M186 |
| One V100: decode rate, bounded over dense, at 131K and at 655K | 1.28 and 3.45 | M139, M167 |
| One V100: rate taking in 655,360 tokens, bounded over dense, compaction counted, run 1 / run 2 | 2.46 / 2.45 | M179 |
| **Scope: WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · ONE RUN** |  |  |
| Series A, eight cards, all lengths run | 1,050 of 1,080 correct answers | M17 |
| Series A cards answering 24 of 24 at 5,000,000 tokens | 4 of 6 cards that ran 5M | M21 |
| Series A GPU memory, seven cards (RTX 4090 apart) | 18.82 to 19.20 GiB | M30 |
| Series A host RAM holding parked pages, 262K and 5M | 1.77 GiB and 43.15 GiB | M31, M36 |
| First four-length run: pass rule at 5,000,000 tokens | not met on both cards | M45 |
| **Scope: WHOLE MODEL, MEASURED · SEALED QUESTION SET · DEVELOPMENT BUILD, NOT MERGED · ONE RUN** |  |  |
| Series C sealed set, seven cards | 988 of 1,008 correct answers | M69 |
| **Scope: WHOLE MODEL, MEASURED · ONE RUN** |  |  |
| Four-V100 dense decode at 5M (5 h 18 min to the first token) | 4.31 tok/s | M133 |
| **Scope: SYNTHETIC TEST · PENDING #984** |  |  |
| H256 test: MSE ratio raw / D*H256, six outlier cases | 7.32x to 10.20x | M115 |

*Each group of rows carries the scope tag printed above it, quoted in full from data.json.*

### The misses have one shape

- Series A: exact 540 of 540 correct answers, dead-end 270 of 270 correct answers, multi-hop 240 of 270 correct answers (`M18`, `M19`, `M20`). All 30 misses are multi-hop.
- Series C sealed set: misses by family (exact / dead-end / multi-hop) 0 / 0 / 20 missed answers of 1,008 (`M71`). No card is clean at every length.
- One V100, bounded window: 1 / 0 / 7 missed answers of 120 (`M172`). The one exact-record miss is at 524K (answer given 11543). The dense arm misses none.
- A multi-hop question needs three separate memos (`M172` caveat). The window brings back a few pages per question; when one of the three memos is not among them, the answer is wrong.
- Rows not run are listed, not hidden: TITAN RTX stopped at its time limit after 3M; the RTX 4090 stopped when host memory ran out after 4M, on its second attempt (`M3`, `M9` caveats).

## 2. Mechanism

The card is a desk and host RAM is the filing cabinet. The desk stays one size. What changes with length is how full the cabinet is, and whether the right folder comes back.

- **Bounded window.** The window limit is 65,536 tokens, compacted down to 32,768 when it fills (`M140` caveat).
- **Parked pages.** Tokens compacted out of the window are kept in host RAM as 4-bit (Q4_0) pages (`M36` caveat).
- **Bringing pages back.** Before a question is answered, parked pages are restored to the card: 8 in Series A's decode probe (`M37` caveat). In the Series C arms the setting `rehydrate_top_k` is 4, 8 or 16. Arms A1, A2 and A1b brought back exactly that many per question (8, 16 and 8). Arm C, set to 4 with the two-hop bridge on, brought back a mean of 5.14 per question, from 3.67 to 7.25 by length (`M92` to `M98`).
- **Integrity.** Each restored page is checksummed: 744 / 0 and 744 / 0 checks passed / failed in run 1 and run 2 on one V100 (`M189`).
- **Dense reference.** The same program with the window set to 720,896 tokens, so no page is ever parked (`M139` caveat).
- **Consequence.** GPU memory does not grow with context. Host RAM does, and decode rate follows how full the window is, not the context length (`M139` caveat).

## 3. One card, both ways: the controlled comparison

Scope: WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · DEVELOPMENT QUESTION SET. One Tesla V100 (32 GB), fresh development question pack, not sealed. Two runs per arm, in the order bounded, dense, dense, bounded (`M188`).

| Length | Bounded decode tok/s, run 1 / run 2 | Dense decode tok/s, run 1 / run 2 | Ratio | Bounded answers of 24 | Dense answers of 24 | Tokens on card | Parked GiB | Metrics |
|---|---|---|---:|---|---|---:|---:|---|
| 131K | 70.46 / 70.51 | 54.90 / 54.84 | 1.28 | 24 / 24 | 24 / 24 | 63488 | 0.54 | M135 to M141 |
| 262K | 72.91 / 73.00 | 38.47 / 38.40 | 1.90 | 23 / 23 | 24 / 24 | 55296 | 1.69 | M142 to M148 |
| 393K | 75.46 / 75.40 | 29.62 / 29.59 | 2.55 | 20 / 20 | 24 / 24 | 47104 | 2.84 | M149 to M155 |
| 524K | 78.65 / 78.43 | 24.04 / 24.02 | 3.27 | 22 / 22 | 24 / 24 | 38912 | 3.99 | M156 to M162 |
| 655K | 69.68 / 69.77 | 20.27 / 20.20 | 3.45 | 23 / 23 | 24 / 24 | 65536 | 4.84 | M163 to M169 |

*Each ratio is the mean of the two bounded runs over the mean of the two dense runs. Answers are given per run.*

- Totals: bounded 24 / 23 / 20 / 22 / 23 = 112 of 120; dense 24 / 24 / 24 / 24 / 24 = 120 of 120 (`M170`, `M171`).
- Repeatability: questions answered identically in the two runs of an arm, bounded / dense: 120 of 120 / 120 of 120 questions (`M173`). Largest difference in decode rate between the two runs of an arm: 0.28 / 0.31 % (`M187`).
- Intake of 655,360 tokens: bounded prefill 332.07 / 332.06 s plus compaction 69.77 / 71.44 s (17 compactions), which is 1630.9 / 1624.2 tok/s; dense 662.2 / 662.2 tok/s (`M175` to `M178`). Ratio with compaction counted 2.46 / 2.45 (`M179`); prefill alone 2.98 (`M180`).
- Whole test arm: bounded run 1 / run 2, dense run 1 / run 2: 663.2 / 671.9, 1750.0 / 1828.9 s (`M181`); dense over bounded 2.60 to 2.76 (`M182`).
- A second reviewer's re-score agrees with the stored grade on 480 of 480 answers (`M190`).
- No statement is made about a memory limit. The dense arm was sized for 720,896 tokens and no failed run at a longer length is on record (`M183` caveat).
- The ratio grows with length because the dense rate falls. The bounded rate is lowest at 655K, where the window holds 65,536 tokens, and highest at 524K, where it holds 38,912.

![one V100: decode by length, bounded and dense, with answers](charts/e_one_v100_bounded_against_dense.png)

*one V100: decode by length, bounded and dense, with answers. Scope: WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · DEVELOPMENT QUESTION SET.*

## 4. Series A: eight cards to 5,000,000 tokens

Scope: WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · ONE RUN. One run per card. Only the 4M and 5M questions were unseen: 262K to 2M repeat an earlier run and 3M reuses its 5M questions. Development build 002edc0, not merged. The rule sets no acceptance threshold (`M1` caveats).

| Card | Answers of 24 at 262K / 1M / 2M / 3M / 4M / 5M | Total | GPU GiB | Decode tok/s at 262K / 1M / 2M / 3M / 4M / 5M | Metrics |
|---|---|---|---|---|---|
| Tesla V100 (2017) | 24 / 24 / 24 / 23 / 22 / 24 | 141 of 144 | 18.96 | 73.36 / 78.08 / 76.47 / 75.09 / 73.71 / 71.76 | M1, M2, M22, M37 |
| TITAN RTX (2018) | 24 / 24 / 24 / 23 / not run / not run | 95 of 96 | 18.82 | 20.96 / 23.78 / 24.51 / 24.04 / not run / not run | M3, M4, M23, M38 |
| A100 (2020) | 24 / 24 / 24 / 23 / 22 / 23 | 140 of 144 | 19.08 | 73.11 / 77.24 / 76.03 / 74.84 / 73.64 / 72.30 | M5, M6, M24, M39 |
| RTX 3090 (2020) | 24 / 24 / 24 / 23 / 21 / 23 | 139 of 144 | 18.92 | 80.54 / 84.91 / 83.70 / 82.94 / 81.72 / 80.35 | M7, M8, M25, M40 |
| RTX 4090 (2022) | 24 / 24 / 24 / 23 / 22 / not run | 117 of 120 | 20.33 to 20.36 | 121.75 / 126.67 / 126.14 / 125.62 / 124.37 / not run | M9, M10, M26, M41 |
| H100 (2022) | 24 / 24 / 23 / 24 / 22 / 24 | 141 of 144 | 19.17 | 186.04 / 194.91 / 192.56 / 190.22 / 185.91 / 185.70 | M11, M12, M27, M42 |
| RTX 5090 (2025) | 24 / 24 / 24 / 21 / 21 / 24 | 138 of 144 | 19.15 | 226.11 / 231.17 / 232.43 / 230.08 / 228.33 / 224.40 | M13, M14, M28, M43 |
| RTX PRO 6000 (2025) | 24 / 24 / 24 / 21 / 22 / 24 | 139 of 144 | 19.20 | 239.94 / 248.92 / 245.95 / 243.18 / 240.71 / 237.90 | M15, M16, M29, M44 |

*45 of 48 card-lengths were run (M17 caveat). The RTX 4090 memory figure is not comparable with the other seven: a desktop card with 1,372 MiB in use before the run (M26 caveat).*

- Host RAM holding parked pages at 262K / 1M / 2M / 3M / 4M / 5M: 1.77 GiB / 8.75 GiB / 17.89 GiB / 27.02 GiB / 36.15 GiB / 43.15 GiB (`M31` to `M36`).
- At 5,000,000 tokens 4 of 6 cards that ran 5M answered 24 of 24; the other two answered 23 of 24 (A100, RTX 3090); TITAN RTX and RTX 4090 did not run 5M (`M21`).
- Decode probe: 128 tokens of plain decoding after 4 warm-up tokens, 8 parked pages brought back first, one probe per length (`M37` caveat).

![Series A answers of 24 per card per length](charts/a1_series_a_answers_grid.png)

*Series A answers of 24 per card per length. Scope: WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · ONE RUN.*

![GPU memory per card; parked host RAM by length](charts/b_gpu_memory_and_parked_host_ram.png)

*GPU memory per card; parked host RAM by length. Scope: WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · ONE RUN.*

## 5. Series C: a sealed question set, seven cards

Scope: WHOLE MODEL, MEASURED · SEALED QUESTION SET · DEVELOPMENT BUILD, NOT MERGED · ONE RUN for the sealed rows and WHOLE MODEL, MEASURED · DEVELOPMENT QUESTION SET · DEVELOPMENT BUILD, NOT MERGED · ONE RUN for the development rows. Build ab6a10c0, re-graded with the frozen scorer, not yet in README_AGENTS.md. Two sentences from `docs/evidence/README.md` at that commit apply here: "Series C rows are a snapshot of the cards re-graded when this section was built (2026-11-29 17:20 UTC): seven cards. Further cards re-graded after that time are not in this table." That time is the README's; `data.json` records its own build time as 2026-11-29T22:40:47Z.

| Card | Sealed set, answers of 24 at 262K / 1M / 2M / 3M / 4M / 5M | Sealed total | Development set, same lengths and total | Metrics |
|---|---|---|---|---|
| Tesla V100 | 24 / 23 / 23 / 24 / 24 / 24 | 142 of 144 | 24 / 24 / 24 / 24 / 24 / 24 = 144 of 144 | M48 to M50 |
| A100 | 24 / 24 / 22 / 24 / 23 / 24 | 141 of 144 | 24 / 24 / 23 / 24 / 24 / 23 = 142 of 144 | M51 to M53 |
| RTX 3090 | 24 / 23 / 22 / 24 / 24 / 23 | 140 of 144 | 24 / 24 / 24 / 24 / 23 / 23 = 142 of 144 | M54 to M56 |
| RTX 4090 | 24 / 24 / 22 / 24 / 24 / 24 | 142 of 144 | 24 / 24 / 24 / 23 / 23 / 24 = 142 of 144 | M57 to M59 |
| RTX 6000 Ada | 24 / 23 / 24 / 23 / 23 / 24 | 141 of 144 | 24 / 24 / 24 / 23 / 24 / 24 = 143 of 144 | M60 to M62 |
| RTX 5090 | 24 / 24 / 22 / 24 / 23 / 24 | 141 of 144 | 24 / 24 / 24 / 24 / 24 / 24 = 144 of 144 | M63 to M65 |
| RTX PRO 6000 Max-Q | 24 / 24 / 22 / 24 / 23 / 24 | 141 of 144 | 24 / 24 / 24 / 24 / 24 / 24 = 144 of 144 | M66 to M68 |

- Sealed set, seven cards: 988 of 1,008 correct answers (`M69`). Cards answering 24 of 24 at 5,000,000 tokens: 6 of 7 cards re-graded; the RTX 3090 answers 23 of 24 (`M70`).
- Cards with 144 of 144 on the development set: 3 of 7 (Tesla V100, RTX 5090, RTX PRO 6000 Max-Q) (`M72`). The development set is the one the build was developed on.

| Arm | Build | Setting rehydrate_top_k, and switches | Pages per question | Sealed answers, Tesla V100 | Metrics |
|---|---|---|---|---|---|
| C | ab6a10c0 | 4, two-hop bridge on, rare-IDF selectivity on | 5.14 pages per question (mean of 144) | 24 / 23 / 23 / 24 / 24 / 24 = 142 of 144 | M92, M48, M49 |
| A1 | 002edc0b | 8, two-hop bridge off | 8 pages per question (mean of 144) | 24 / 23 / 23 / 24 / 24 / 23 = 141 of 144 | M93, M94 |
| A2 | 002edc0b | 16, two-hop bridge off | 16 pages per question (mean of 144) | 24 / 23 / 23 / 23 / 23 / 24 = 140 of 144 | M95, M96 |
| A1b | ab6a10c0 | 8, two-hop bridge off, rare-IDF selectivity off | 8 pages per question (mean of 144) | 24 / 24 / 23 / 24 / 24 / 22 = 141 of 144 | M97, M98 |

*Retrieval cost against answers on one card: 142, 141, 140 and 141 of 144 for arms C, A1, A2 and A1b. That is one run each, and the arms also differ in build and switches. A difference of one or two questions between single runs is not a finding in either direction.*

| Series C attempt (card, attempt, instance) | Ledger status, as recorded | Metric |
|---|---|---|
| rtx_5090_sm120a, attempt 1, instance 63187518 | not run: boot timeout (600s) | M73 |
| rtx_4090_sm89, attempt 1, instance 63187558 | not run: boot timeout (600s) | M74 |
| a100_sm80, attempt 1, instance 63187587 | not run: boot timeout (600s) | M75 |
| h100_sm90, attempt 1, instance 63188996 | not run: boot timeout (600s) | M76 |
| rtx_pro_4500_sm120a, attempt 1, instance 63193645 | not run: cudaErrorInvalidClusterSize at attn.cu:1991 | M77 |
| rtx_pro_4000_sm120a, attempt 1, instance 63193703 | not run: cudaErrorInvalidClusterSize at attn.cu:1991 | M78 |
| l40s_sm89, attempt 1, instance none | not run: fail-closed warm-slot GPU mismatch (RTX PRO 4000 != L40S, $0) | M79 |
| l40s_sm89, attempt 2, instance 63194426 | not run: boot timeout (600s) | M80 |
| quadro_rtx_8000_sm75, attempt 1, instance 63194542 | not run: boot timeout (600s) | M81 |
| h100_sm90, attempt 2, instance none | cancelled before rental (offer taken before claim, $0) | M82 |
| rtx_4080_sm89_exl3, attempt 1, instance 63196576 | not run: fail-closed admission (effective RAM 59.37 GiB < 60.0 GiB) | M83 |
| rtx_4080_sm89_exl3, attempt 2, instance none | not run: fail-closed warm-slot GPU mismatch (RTX 4090 != RTX 4080, $0) | M84 |
| h100_sm90, attempt 3, instance none | cancelled before rental (offer taken before claim, $0) | M85 |
| rtx_3060_sm86_exl3, attempt 1, instance 63198786 | not run: fail-closed pre-upload CDN speed probe (6.41 MB/s < 30.0 MB/s) | M86 |
| rtx_5080_sm120a_exl3, not attempted | not attempted: same launch path as the RTX PRO 4000/4500 crash | M87 |
| rtx_5070_ti_sm120a_exl3, not attempted | not attempted: same launch path as the RTX PRO 4000/4500 crash | M88 |
| rtx_5070_sm120a_exl3, not attempted | not attempted: same launch path as the RTX PRO 4000/4500 crash | M89 |
| rtx_5060_ti_sm120a_exl3, not attempted | not attempted: same launch path as the RTX PRO 4000/4500 crash | M90 |
| rtx_5060_sm120a_exl3_8g, not attempted | not attempted: same launch path as the RTX PRO 4000/4500 crash | M91 |

*Attempts that produced no row. Scope: DEVELOPMENT BUILD, NOT MERGED. Status text is copied from the ledger, a live file read at build time (M73 caveat).*

![Series C answers of 24, sealed and development; attempts not run](charts/a2_series_c_answers_grid.png)

*Series C answers of 24, sealed and development; attempts not run. Scope: WHOLE MODEL, MEASURED · SEALED QUESTION SET · DEVELOPMENT QUESTION SET · DEVELOPMENT BUILD, NOT MERGED · ONE RUN.*

![decode tok/s by length, Series A and four-V100 dense](charts/c_decode_by_context_length.png)

*decode tok/s by length, Series A and four-V100 dense. Scope: WHOLE MODEL, MEASURED · ONE RUN.*

Note on the decode chart's caption, which is the pack's own text: 8 of that chart's 12 metrics (`M37` to `M44`, the Series A decode probes) are tagged DEVELOPMENT BUILD, NOT MERGED in `data.json`. Only the four-V100 dense rows (`M120`, `M123`, `M126`, `M133`) come from main.

## 6. Dense reference: four V100 cards holding every token

Scope: WHOLE MODEL, MEASURED · ONE RUN. One model split across four Tesla V100 cards, main 2528f73, the server and not the development test program; FP8 keys and FP4 values for every token; one request per length. This is not a controlled pair with the Series A rows (`M120` caveats).

| Length | Decode | Prefill | Planted codes found | Metrics |
|---|---|---|---|---|
| 262K (262,258 prompt tokens) | 36.69 tok/s | 2131.62 tok/s | 3 of 3 codes | M120 to M122 |
| 1M (1,049,520) | 16.41 tok/s | 985.55 tok/s | 3 of 3 codes | M123 to M125 |
| 2M (2,099,185) | 9.41 tok/s | 570.22 tok/s | 3 of 3 codes | M126 to M128 |
| 5M (5,005,016) | 4.31 tok/s | 262.5 tok/s | 3 of 3 codes | M133, M191, M193 |

- Decode change 262K to 2M: -74.4 %; 262K to 5M: -88.3 %. Prefill change: -73.2 % and -87.7 % (`M129`, `M194`, `M130`, `M195`).
- Time to the first token at 5M: 19066.934 s (`M192`).
- The codes test is three labelled records in one repeated telemetry sentence, planted at 10 %, 50 % and 90 % of the prompt. It shows the whole context is live on the cards. It is not retrieval quality or accuracy, and no fidelity measurement exists at this length (`M133`, `M193` caveats).
- KV pool allocated at start: 8323072 tokens (`M131`). That is a capacity, not a tested length: 5,005,016 tokens were run, 60 % of it.
- GPU memory in use per card at start: 30,870 to 30,886 of 32,768 MiB (`M132`). Server process host RAM at 5M: VmRSS 2.134 to 2.136 GiB, peak 2.973 GiB, swap 0 kB (`M196` to `M198`).

## 7. H256 rotation for parked pages

Scope: SYNTHETIC TEST · PENDING #984. Inputs are generated random vectors with planted outlier channels; no model weights or activations are read. The test bears on the precision of parked pages, not on an answer score. CPU program, single thread, one execution (`M99` caveats).

| Case | raw / H256 / D*H256 | Metric |
|---|---|---|
| D=256, Gaussian N(0,1) | 0.00738 / 0.00739 / 0.00740 | M101 |
| D=256, LLM 15x Outliers (4 ch, mixed sign) | 0.13606 / 0.01723 / 0.01723 | M102 |
| D=256, LLM 25x Outliers (4 ch, same sign) | 0.32376 / 0.03182 / 0.03174 | M103 |
| D=256, LLM 30x Outliers (4 ch) + Heavy-Tail | 0.51285 / 0.06212 / 0.06204 | M104 |
| D=512, Gaussian N(0,1) | 0.00741 / 0.00739 / 0.00737 | M105 |
| D=512, LLM 15x Outliers (4 ch, mixed sign) | 0.13605 / 0.01715 / 0.01858 | M106 |
| D=512, LLM 25x Outliers (4 ch, same sign) | 0.32438 / 0.03180 / 0.03455 | M107 |
| D=512, LLM 30x Outliers (4 ch) + Heavy-Tail | 0.51097 / 0.06174 / 0.06763 | M108 |
| KL: D=256 (rotary=64, NoPE=192), L=2048 keys, Q=64, outliers=20x (mixed-sign) | 0.11285 / 0.01109 / 0.01483 | M109 |
| KL: D=256 (rotary=64, NoPE=192), L=2048 keys, Q=64, outliers=25x (same-sign) | 0.17246 / 0.01581 / 0.01946 | M111 |
| KL: D=512 (rotary=64, NoPE=448), L=2048 keys, Q=64, outliers=25x (mixed-sign) | 0.19239 / 0.00823 / 0.01047 | M113 |

*Reconstruction MSE over 2,048 vectors, then softmax KL divergence to FP32 attention.*

- MSE ratio raw / D*H256 on the six outlier cases: 7.32x to 10.20x; raw / H256 with no sign flip: 7.90x to 10.20x; softmax KL ratio raw / H256: 10.2x to 23.4x (`M115`, `M116`, `M117`). On the Gaussian rows with no outliers the ratio is 1.00x.
- At D=512 the sign-flip variant (D*H256) does not beat plain H256 on the outlier rows: its MSE is higher in all three (`M106` to `M108`). Its KL is higher in all three retrieval cases (`M109`, `M111`, `M113`). It is not worse everywhere. At D=256 its MSE is the same in one outlier row and slightly lower in the other two (0.03174 against 0.03182; 0.06204 against 0.06212), and slightly lower in the D=512 Gaussian row (0.00737 against 0.00739) (`M102` to `M105`).
- Top-1 needle found of 64, FP32 / raw / H256 / D*H256: 58 / 55 / 59 / 56; 44 / 35 / 45 / 44; 64 / 63 / 64 / 64 (`M110`, `M112`, `M114`).
- Cost: CPU time per vector, pack raw / with rotation; unpack raw / with rotation: D=256 788.9 / 1594.5; 149.4 / 624.9 ns per vector; D=512 982.4 / 2236.0; 262.0 / 1221.6 ns per vector (`M118`, `M119`). The rotation adds time to parking and to bringing a page back. Extra bytes per 256-dim parked vector: 0 bytes (`M100`). Exactness checks PASS / FAIL: 7 / 0 checks (`M99`).

![H256 test MSE and attention KL, generated vectors](charts/d_h256_rotation_generated_vectors.png)

*H256 test MSE and attention KL, generated vectors. Scope: SYNTHETIC TEST · PENDING #984.*

## 8. An earlier run that did not meet its rule

Scope: WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · ONE RUN. First four-length run (#1021 v2), an earlier build than Series A, 24 questions per length, one run per card.

- Pass rule at 5,000,000 tokens: not met on both cards (`M45`). The rule applies to the repulsor configuration.
- Repulsor configuration at 5M, each card: 22 of 24 correct answers (`M46`).
- Ledger-only configuration at 5M, Tesla V100 / RTX PRO 6000: 23 of 24 / 22 of 24 correct answers (`M47`). It had no pass rule of its own in that run, and its scores equal the random control on each card.

## 9. Limits and pending

- Development builds (002edc0, ab6a10c0), not merged. One run per card in Series A and Series C. Internal checks only; no outside reproduction.
- The controlled comparison is one card, a development question pack, and stops at 655K. Dense decode on one card at 1M, 2M and 5M is pending.
- The four-V100 dense rows are a different program on different hardware. They are context, not a control.
- The H256 result is on generated vectors. Nothing is known yet about its effect on a real model's parked pages or answers.
- Host RAM is the cost that grows: 43.15 GiB of parked pages at 5M.

Pending items, as recorded in the pack:

- Series C attempt in progress: l40s_sm89, attempt 3, instance 63196317 (#1033; ledger status: running)
- Series C attempt in progress: rtx_4080_sm89_exl3, attempt 3, instance 63197341 (#1033; ledger status: running)
- Series C attempt in progress: rtx_3080_sm86_exl3_10g, attempt 1, instance 63197366 (#1033; ledger status: running)
- Series C attempt in progress: rtx_3060_ti_sm86_exl3_8g, attempt 1, instance 63198442 (#1033; ledger status: running)
- H256 rotation measured on a real model's parked pages and answer scores (#984; only generated vectors tested so far)
- Series C rows for cards not yet re-graded (L40S, EXL3 cards, H100) (#1033; runs not closed out)
- Series C in README_AGENTS.md (#1033; not published yet)
- Dense decode on one card, same program, at 1M, 2M and 5M (#967; dense arm on one card ran to 655K)

## Addendum A: one V100 beyond 5M (not in the published pack)

> Everything in this addendum comes from files outside `docs/evidence/01_thermal_memory/` at `eecd2d7` and has no `M#`. Scope: one Tesla V100, one run, a sealed stretch question pack, development build ab6a10c0, not merged, re-graded by the second reviewer.

| Length | Sealed answers | By family: ledger / dead-end / multi-hop (of 12 / 6 / 6) | GPU GiB | Parked pages in host RAM, GiB | Process peak RSS, GiB | Decode tok/s |
|---|---|---|---|---|---|---|
| 5M | 24 of 24 | 12 / 6 / 6 | 18.95 | 43.54 | 57.86 | 71.84 |
| 10M | 24 of 24 | 12 / 6 / 6 | 18.95 | 87.69 | 102.15 | 76.05 |
| 16M | 22 of 24 | 12 / 6 / 4 | 18.95 | 140.43 | 155.02 | 71.63 |
| 20M | 22 of 24 | 12 / 6 / 4 | 18.95 | 175.67 | 190.33 | 72.61 |
| 24M | 22 of 24 | 12 / 6 / 4 | 18.95 | 210.91 | 225.63 | 73.34 |
| 28M | not run |  |  |  |  |  |

*Total 114 of 120. Highest clean length 10,000,000; first miss at 16,000,000.*

- The run is clean at 5M and at 10M. It ran to 16M, 20M and 24M with 22 of 24 at each.
- All six misses are multi-hop questions, and all six give the same wrong answer, `DROP-OMICRON-16`. Trap answers: 0 at every length run. Page checksum checks: 873 passed, 0 failed. That count is recorded for the whole arm, not per length.
- The engine `README.md` at `eecd2d7` adds a caution: each added length adds sibling memos, so misses at longer lengths are not attributed to length alone.
- GPU memory is 18.95 GiB at every length. At 24M the parked pages take 210.91 GiB of host RAM and the process's peak resident memory is 225.63 GiB. That is the cost.
- 28M was not run. What the log shows: after the 24M length, the acknowledgement of the off-machine copy timed out after 300 s (a fail-closed stop), and the run ended with exit code 143 (`eval_run.log`, lines 18 and 19).
- The recorded cause of that timeout: the run's `snapshots/` folder was set read-only (mode 555) while the run was live, which blocked the copy-off. This was an operator error by two agents on the project. One of them is the second reviewer who re-graded this run. It is recorded in `series_c_attempt_ledger.json` (`stop_cause_note`) and in the engine `README.md`. It is not an engine fault.
- "28M not run" is recorded in the re-grade file and in the ledger. The raw eval file still reads `run_status: in_progress`.
- Files: `<results>/ten_year_2m_1033/local_results/v100_series_c_stretch_28m/eval_v100_stretch_28m.json` (sha256 `8c64b379…`, 5 of 5 entries of `result.sha256` check) and the re-grade `v100_stretch_28m_final.regrade.json` (sha256 `7aff92ed…`).

## Addendum B: two page-selection ideas that did not work (not in the published pack)

> Stage 1 reports on disk. Both used a development pack at its 262K length and 24 questions: #1337 on the first 262,144 tokens, #1356 on 258,048 tokens after retokenizing for its model. No sealed pack was read. Neither ran inside the engine: the reference is the model's own attention.

Review, as the second reviewer states it; there is no standalone audit file. The reviewer re-ran both analyzers from the raw arrays: for #1337, 4,042 values came out identical; for #1356, 4,418 values with a largest difference of 2.8e-17. It asked for two corrections: that the gold-page result in #1337 holds only at budgets of 2 % of pages or less, and a correction to #1356's run history. It accepted both as NULL results after another agent on the project applied those corrections. Receipts att-ed3a8b7b and att-324b0c6f are that agent's receipts for the edits, not review receipts. Not checked by the reviewer: the forward ports beyond their validation files, and the post hoc numbers the analyzers do not print.

- **#1337, counterfactual query centring (Inkling-2-Mini).** Clean NULL on the gate, and strongly negative. Removing the query background on top of the shipped scorer lowers recall of the dense top-K pages at 5 % by 32 points (95 % interval -33 to -30; 0 wins, 24 losses), against a bar of +5. Report sha256 `933beb54…`.
- **#1356, rotary phase coherence (Qwen3.5-4B).** Clean NULL on the gate. Weighting rotary pairs by phase coherence gives +0.3 points of recall at 5 % of pages (95 % interval -0.1 to +0.8, 24 probes), against a bar of +5. Report sha256 `23df2ef2…`.
