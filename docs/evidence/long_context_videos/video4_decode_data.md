# Video 4 data: decode rate against context length, 0 to 5,000,000 tokens, every decode figure the repository has at 100K tokens or more

README_AGENTS.md sha256 `ddf760dda54a`, ladder report `ac640b599469`. Nothing was measured for this video.

## Thermal KV: 128-token decode probe at each length, tok/s (ladder result files)

| Card | 262K | 1M | 2M | 3M | 4M | 5M | Median (range) | Max from median | 1M to last | Result sha256 |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| Tesla V100 (2017) | 73.36 | 78.08 | 76.47 | 75.09 | 73.71 | 71.76 | 74.4 (71.8 to 78.1) | 4.9 % | -8.1 % (to 5M) | `af2293cb547a` |
| TITAN RTX (2018) | 20.96 | 23.78 | 24.51 | 24.04 | not run | not run | 23.9 (21.0 to 24.5) | 12.3 % | +1.1 % (to 3M) | `3e584c0a6994` |
| A100 (2020) | 73.11 | 77.24 | 76.03 | 74.84 | 73.64 | 72.30 | 74.2 (72.3 to 77.2) | 4.0 % | -6.4 % (to 5M) | `2781ed2819c3` |
| RTX 3090 (2020) | 80.54 | 84.91 | 83.70 | 82.94 | 81.72 | 80.35 | 82.3 (80.4 to 84.9) | 3.1 % | -5.4 % (to 5M) | `fe2ca1b080db` |
| RTX 4090 (2022) | 121.75 | 126.67 | 126.14 | 125.62 | 124.37 | not run | 125.6 (121.7 to 126.7) | 3.1 % | -1.8 % (to 4M) | `e0a4c05ea77e` |
| H100 (2022) | 186.04 | 194.91 | 192.56 | 190.22 | 185.91 | 185.70 | 188.1 (185.7 to 194.9) | 3.6 % | -4.7 % (to 5M) | `73f74a68b7ff` |
| RTX 5090 (2025) | 226.11 | 231.17 | 232.43 | 230.08 | 228.33 | 224.40 | 229.2 (224.4 to 232.4) | 2.1 % | -2.9 % (to 5M) | `418944374d68` |
| RTX PRO 6000 (2025) | 239.94 | 248.92 | 245.95 | 243.18 | 240.71 | 237.90 | 241.9 (237.9 to 248.9) | 2.9 % | -4.4 % (to 5M) | `afd0f4346866` |

- Checked in the script: each file's hash is the one on README line 498; each median and range equals the ladder report's row; probe is 128 tokens after 4 warm-up tokens with 8 pages brought back; build 002edc0ba1a3.
- On screen: On the six cards that ran all six lengths, every probe is within 4.9 % of the card's own median.
- On screen: From 1M to 5M the rate changes by -2.9 % to -8.1 % on those six.
- On screen: RTX 4090 (to 4M): within 3.1 %. TITAN RTX (to 3M): within 12.3 %; its 262K probe is the low one.
- Six cards ran all six lengths: every probe within 4.9 % of the card's median; 1M to 5M change -8.1 % to -2.9 %; 262K to 5M change -2.2 % to -0.2 %.
- On-card window during the probe: 262K 55,296, 1M 40,960, 2M 45,056, 3M 49,152, 4M 53,248, 5M 58,176 tokens.
- The highest probe on every card is at 1M or 2M and the 5M probe is the lowest or close to it on the six-length cards, so the rate drifts down slowly from 1M to 5M. The window held 40,960 tokens at 1M and 58,176 at 5M, so the probe at 5M attends to more tokens; no measurement separates that from other causes.

## Dense: every token's KV kept (README_AGENTS.md)

| Series | Card and settings | Measured points | README lines | Wall | How it is drawn |
|---|---|---|---|---|---|
| upstream satellitedown/ingine, with drafting (publisher's figures, not re-measured) | RTX 5090 32 GB; native NVFP4+MXFP8, 262K profile, DSpark drafting, needle test; KV format not stated | 354 at 131,443 · 258 at 254,019 | 524, 997 | 759,656 (OOM estimate (8-bit KV size, memory grown linearly past the published 262,144-token profile; the same estimate as video 3)) | solid between the two published points; dashed (rate held at 258, not measured) to the wall estimate; 0 tok/s past it |
| atlas-ingine, full Q4_0 KV of every token, paged to host RAM (card held to 12 GB) | RTX 3090 in 12 GB mode; 9 GB EXL3 checkpoint, branch feat/kvq4-elastic-9g @ f9c8da5, Q4_0 KV, 10.79 GiB peak GPU memory | 2.93 at 262,144 · 0.52 at 1,048,576 | 439, 525 | none drawn | solid between the two measured points; nothing drawn past 1,048,576 (not run; paged KV has no card-memory wall) |
| atlas-ingine, full Q4_0 KV of every token on the card | RTX 3090 24 GB; 9 GB EXL3 checkpoint, branch feat/kvq4-elastic-9g, 17.70 GiB peak GPU memory, 9.00 GiB of it Q4_0 KV | 29.23 at 1,048,576 | 441, 527 | 1,782,579 (OOM estimate (Q4_0 KV grown linearly past 1,048,576 tokens; card label 24 GB read as GiB)); configured limit 1,048,576 (README line 632) | one measured point, never a falling curve; dashed (rate held, not measured) to the wall estimate; 0 tok/s past it |
| atlas-ingine, full Q4_0 KV of every token on the card | RTX 4090 24 GB; 9 GB EXL3 checkpoint, main @ 2050ba4, 17.94 GiB peak GPU memory | 52.92 at 1,048,576 | 442, 527 | 1,754,617 (OOM estimate (Q4_0 KV grown linearly past 1,048,576 tokens; card label 24 GB read as GiB)); configured limit 1,048,576 (README line 632) | one measured point, never a falling curve; dashed (rate held, not measured) to the wall estimate; 0 tok/s past it |
| atlas-ingine, full Q4_0 KV of every token on the card | Tesla V100 32 GB; native NVFP4+MXFP8 checkpoint, main (2050ba4 / 8b92ef5), 27,846 MiB peak GPU memory, 9 GiB Q4_0 KV | 17.13 at 1,048,576 | 443, 527 | 1,608,982 (OOM estimate (Q4_0 KV grown linearly past 1,048,576 tokens; card label 32 GB read as GiB)) | one measured point, never a falling curve; dashed (rate held, not measured) to the wall estimate; 0 tok/s past it |

- RTX 5090 32 GB wall: 262,144 + (32 - 24.4) GiB / 15.276 GiB per 1M tokens = 759,656 tokens. Why the 8-bit size: BF16 KV for 262,144 tokens would be 0.262144 x 30.552 = 8.01 GiB, leaving 16.39 of the published 24.4 GiB for everything else, less than the 17.70 GiB (Tesla V100 run record) to 18.29 GiB (B300) this checkpoint takes in our runs. 8-bit KV is 4.0 GiB and leaves 20.40. With the BF16 size the arithmetic would give 510,900.
- RTX 3090 24 GB wall: 1,048,576 + (24 - 17.70) GiB / 9.00 GiB x 1,048,576 = 1,782,579 tokens. Not used: with the peak that includes the prefiller (18.62 GiB) the wall would be 1,675,391. The published 4.67 GiB free is not used either: peak 17.70 + free 4.67 = 22.37 GiB, so it reflects other use of that card, not its size.
- RTX 4090 24 GB wall: 1,048,576 + (24 - 17.94) GiB / 9.00 GiB x 1,048,576 = 1,754,617 tokens. The 9.00 GiB Q4_0 KV size is stated for the RTX 3090 row and for --kv-q4 in general (line 767); this row does not restate it. Not used: with the peak that includes the prefiller (18.86 GiB) the wall would be 1,647,429.
- Tesla V100 32 GB wall: 27,846 MiB = 27.19 GiB; 1,048,576 + (32 - 27.19) GiB / 9.00 GiB x 1,048,576 = 1,608,982 tokens. Not used: with the published 4.543 GiB free instead of the label, 1,577,874 tokens. No configured limit is drawn for this row: the README gives no command line for it.
- Upstream ingine falls -27.1 % from 131,443 to 254,019 tokens; the paged RTX 3090 row falls -82.3 % from 262,144 to 1,048,576 (README line 533: paging is part of that drop).

## Short-prompt references (own column, joined to nothing)

Short-prompt figures from the per-card table and the upstream bullet; the first of the two decode columns (header on line 264). '64K' and '262K' are the context the server was configured for, not the prompt length. Checkpoint, build and workload differ from the 1M rows, so these are drawn in their own column and joined to nothing.

| Card | tok/s | Checkpoint and profile | README line |
|---|---:|---|---:|
| RTX 3090 24 GB | 154.9 | native NVFP4+MXFP8, 64K profile | 277 |
| RTX 4090 24 GB | 236.7 | Elastic atlas-12g, 64K profile | 282 |
| Tesla V100 32 GB | 81.0 | native NVFP4+MXFP8, 64K profile | 270 |
| RTX 5090 32 GB (upstream ingine) | 487 | native NVFP4+MXFP8, 262K profile, DSpark drafting | 294 |

## The races at 1,048,576 tokens of context

**Tesla V100 (2017): same checkpoint on both sides, our own cards**

| Lane | tok/s | Checked | Source |
|---|---:|---|---|
| Every token's KV kept on the card (Q4_0) | 17.13 | needles 3/3 at 1M | atlas_resident_v100 |
| Thermal KV: 64K window on the card, older pages parked in host RAM | 78.08 | 24/24 answers at 1M | thermal_v100 |

- Same: Checkpoint: native Inkling-2-Mini on both sides. Card model: Tesla V100, our own machines.
- Printed on the same screen as the lanes, not like for like:
  - Build: dense on main (2050ba4 / 8b92ef5); Thermal KV on development build 002edc0ba1a3, not merged.
  - KV format: dense keeps Q4_0 for every token; Thermal KV keeps FP8 in the window and Q4_0 for parked pages.
  - Workload: the dense figure is 'Decode @ 1M' from a needle test whose output length the README does not state; the Thermal KV figure is a 128-token plain-decoding probe timed after 8 parked pages were brought back.
  - What each token reads: dense attends to all 1,048,576 tokens; Thermal KV attends to its on-card window (40,960 tokens during the 1M probe).
  - One run each; separate runs, not one bench session.
- The Thermal KV lane uses its 1M probe (78.08); its median over six lengths is 74.4.

**RTX 3090 (2020): three ways to hold the KV; checkpoint and machine differ**

| Lane | tok/s | Checked | Source |
|---|---:|---|---|
| Every token's KV kept, paged to host RAM (card held to 12 GB) (9 GB EXL3 checkpoint) | 0.52 | needles 6/6 | atlas_paged_3090 |
| Every token's KV kept on the card (Q4_0) (9 GB EXL3 checkpoint) | 29.23 | needles 9/9 | atlas_resident_3090 |
| Thermal KV: 64K window on the card, older pages parked in host RAM (native checkpoint, rented card) | 84.91 | 24/24 answers at 1M | thermal_rtx3090 |

- Same: Card model: RTX 3090.
- Printed on the same screen as the lanes, not like for like:
  - Checkpoint: the two dense lanes use the 9 GB EXL3 checkpoint; Thermal KV uses the native checkpoint.
  - Machine: the Thermal KV run was on a rented RTX 3090; the README does not say which machine the dense rows ran on.
  - Build: dense on branch feat/kvq4-elastic-9g; Thermal KV on development build 002edc0ba1a3, not merged.
  - Workload: the dense figure is 'Decode @ 1M' from a needle test whose output length the README does not state; the Thermal KV figure is a 128-token plain-decoding probe timed after 8 parked pages were brought back.
  - What each token reads: dense attends to all 1,048,576 tokens; Thermal KV attends to its on-card window (40,960 tokens during the 1M probe).
  - One run each; separate runs, not one bench session.
- The Thermal KV lane uses its 1M probe (84.91); its median over six lengths is 82.3.

- Also printed, not raced: RTX 4090 24 GB 52.92 (dense on the card) and 126.67 (Thermal KV); dense: 9 GB EXL3 checkpoint, main @ 2050ba4; Thermal KV: native checkpoint, development build.
- No ratio is in this file or on screen: the two sides differ in build and workload (and on the RTX cards in checkpoint and machine), and a ratio would read as a controlled comparison that was not run.
- Each lane writes characters at its measured tok/s (4 characters per token). The text is filler, not model output.

## What the video must not say

- That dense decode falls in general: a fall is measured for two series only (upstream ingine 354 to 258 with drafting on, and our paged row 2.93 to 0.52, where paging is part of the change).
- That another engine loses more than Thermal KV: no other engine has a decode figure at 262,144 tokens or more, and no dense decode series exists on the same card at several lengths.
- A falling curve for the three rows that keep every token's KV on the card: they have one measured length each.
- O(1), or any ratio between a dense figure and a Thermal KV figure.

## Not drawn

- **vLLM, SGLang, Kern, llama.cpp, Project Maya, StrataEngine, NInfer, Lapilli**: No decode figure on a prompt of 262,144 tokens or more in the repository. Named on the end card as not measured. (README line 529)
- **Tesla V100 Series C stretch run (build ab6a10c0): 73.1 tok/s at 262,144 and 70.97 at 6,500,000 (23/24 there)**: Not in README_AGENTS.md or the ladder report; two lengths only; outside the 0 to 5M axis shared with videos 2 and 3. The brief's 74.02 is not in this file.
- **RTX 4090 in 12 GB mode, paged: 1.25 tok/s at 1M**: One decode length; listed, not drawn. (README line 440)
- **RTX 2060 6 GB (0.20), RTX A2000 6 GB (1.71), RTX 3090 in 6 GB mode (0.60 tok/s) at 1M**: 6 GB paged rows, one length each; they would add three more points near 0 and no second length.
- **RTX PRO 6000 live server, 629 to 719 tok/s with --max-ctx 1048576**: A server configured for 1M with drafting on; the prompt length at those rates is not stated, so it is not a 1M decode figure.
- **atlas-ingine plain decoding on a shared RTX PRO 6000: 79.51 at 4,096, 102.23 at 16,384, 65.68 at 63,488**: The README says this series is not ordered by length and is not evidence either way.

## Where the brief and the sources differ

- **Brief:** Dense resident 1M figures shown 'vs 236.7 @ 64K' (RTX 4090) and 'vs 154.9 @ 64K' (RTX 3090) as one falling curve. **Source:** The 64K rows are short-prompt figures on a different checkpoint (atlas-12g on the RTX 4090, native on the RTX 3090; the 1M rows use the 9 GB EXL3), and README line 502 says rows on different checkpoints are not points of one curve. **Done:** Drawn as hollow reference marks in a separate 'short prompts' column, not joined to the 1M points.
- **Brief:** 'Flat O(1)' Thermal KV decode. **Source:** Measured: every length within 4.9 % of each card's median on the six cards that ran all six; from 1M to 5M the probe rate changes by -8.1 % to -2.9 %. **Done:** The video says 'within 4.9 % of each card's median' and prints the 1M to 5M change. It does not say O(1).
- **Brief:** Dense curves 'collapsing to OOM'. **Source:** No dense decode run reached a memory limit. The three resident rows have one length each (1M); upstream has two (131K, 254K); the paged row has two (262K, 1M). **Done:** Walls are drawn as estimates with the same dashed-line and red-X convention as video 3, and labelled as estimates.
- **Brief:** Tesla V100 '74.02 Series C ab6a10c0 (and 70.97 @ 6.5M)'. **Source:** The ab6a10c0 stretch file has 73.1 at 262,144 and 70.97 at 6,500,000; 74.02 is not in it. Series C is not in the README or the report. **Done:** Not drawn; listed above.
- **Brief:** (none; two lines in the source were out of date) **Source:** Until 2026-11-29 the README's decode table said the bounded window was 'not measured at any length'. Fixed in atlas-ingine PR #88 (merge 032b324): line 528 now points to the ladder table and line 537 states the 4.9 % and the 1M to 5M change. **Done:** The video uses the ladder's result files. Line 538 still lists what is not measured: a dense decode series on the same card, and any other engine at 262K tokens or more.
- **Brief:** benchmarker is measuring Project Maya, StrataEngine v0.2.23 and NInfer at 262K and above 'so we can drop them in'. **Source:** No such result exists yet. **Done:** The end card says these engines have no decode figure at 262K or more in the repository. No promise of future numbers is on screen.

## Unsure

- The ladder's checkpoint is named in its rule file (PASS_RULE_1033_LADDER.md line 30), not in the report; the result files carry the same config.json hash.
- No decode probe exists for the B300 dense run, so there is no dense decode figure on that card.
- The README does not state how many tokens the 'Decode @ 1M' figures were timed over.
- The three Q4_0 wall estimates read the card label as GiB, which puts the wall later than the published free memory would (alternatives are in each row). The RTX 4090 row has no published free figure.
- The upstream series uses speculative drafting and the Thermal KV probes do not; its two points are still the only external decode figures above 100K tokens in the repository.
