# Six context lengths to 5,000,000 tokens on eight NVIDIA cards, 2017 to 2025

![Six strips of 24 answers per card at 262K, 1M, 2M, 3M, 4M and 5M tokens, with decode speed and memory beside them](media/silicon_5m_ladder_1033.png)

**What was run.** Inkling-2-Mini answers 24 questions about records planted in one synthetic 5,000,000-token stream, from our own generator, at each of six lengths. At most 65,536 tokens of KV stay on the card. Older 256-token pages are parked in host RAM (4-bit, CRC32C-checked) and up to 8 are brought back per question, chosen by scoring the parked pages against the question. That is query-aware page selection, the idea of [QUEST](https://proceedings.mlr.press/v235/tang24l.html) (Tang, Zhao, Zhu, Xiao, Kasikci and Han, ICML 2024, PMLR 235; [code](https://github.com/mit-han-lab/quest)), with a different scoring rule. Quest keeps the whole KV cache and loads only the selected pages for attention; this build parks pages outside the window in host RAM. No comparison with Quest was run. One run per card, greedy decoding, one checkpoint.

| Card | 262K | 1M | 2M | 3M | 4M | 5M | Total of 144 | Highest clean length | GPU memory in use | Decode tok/s, median (range) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tesla V100 (2017) | 24 | 24 | 24 | 23 | 22 | 24 | **141** | 2M | 18.96 GiB | 74.4 (71.8 to 78.1) |
| TITAN RTX (2018) | 24 | 24 | 24 | 23 | not run | not run | **95** of 96 | 2M | 18.82 GiB | 23.9 (21.0 to 24.5) |
| A100 (2020) | 24 | 24 | 24 | 23 | 22 | 23 | **140** | 2M | 19.08 GiB | 74.2 (72.3 to 77.2) |
| RTX 3090 (2020) | 24 | 24 | 24 | 23 | 21 | 23 | **139** | 2M | 18.92 GiB | 82.3 (80.4 to 84.9) |
| RTX 4090 (2022) | 24 | 24 | 24 | 23 | 22 | not run | **117** of 120 | 2M | 20.33 to 20.36 GiB | 125.6 (121.7 to 126.7) |
| H100 (2022) | 24 | 24 | 23 | 24 | 22 | 24 | **141** | 1M | 19.17 GiB | 188.1 (185.7 to 194.9) |
| RTX 5090 (2025) | 24 | 24 | 24 | 21 | 21 | 24 | **138** | 2M | 19.15 GiB | 229.2 (224.4 to 232.4) |
| RTX PRO 6000 (2025) | 24 | 24 | 24 | 21 | 22 | 24 | **139** | 2M | 19.20 GiB | 241.9 (237.9 to 248.9) |

At the six timings the on-card window held 55,296, 40,960, 45,056, 49,152, 53,248 and 58,176 tokens, the same on every card that ran the length.

**Results.**
- **Answers:** 1,050 of 1,080 asked (45 of 48 card-lengths were run): exact recall 540 of 540, dead-end 270 of 270, multi-hop 240 of 270.
- **5,000,000 tokens:** four of the six cards that ran it answer 24 of 24; the A100 and the RTX 3090 answer 23 each. The TITAN RTX stopped at its time limit after 3M and the RTX 4090 stopped when host memory ran out after 4M; the lengths above were not run.
- **Highest clean length:** 2M on seven; 1M on one (H100). One length apart is one question and is not a finding.
- **Memory and speed:** GPU memory in use is the same at every length run on seven cards (18.82 to 19.20 GiB with weights); the RTX 4090 shows 20.33 to 20.36 GiB (see Limits). Parked pages reach 43.15 GiB of host RAM at 5M. The 128-token decode timings are within 4.9 % of each card's own median on the six cards that ran every length, 3.1 % over five lengths on the RTX 4090 and 12.3 % over four lengths on the TITAN RTX.

**Limits.**
- *Clean* means 24 of 24 with no trap or degenerate answer, no failed page check, an exact state restore and finite outputs. The rule sets no acceptance threshold. It was hashed before the runs, and each row was re-graded with a frozen scorer.
- Only the 4M and 5M questions are unseen: 262K to 2M repeat an earlier run's questions and 3M reuses its 5M questions. The miss the rule expected at 3M occurred on five of eight cards, not on the TITAN RTX, the RTX 3090 or the H100.
- One run per card, 24 questions per length, internal checks, no outside reproduction, no baseline arm. The earlier run's only pre-set rule, at 5M for another configuration, failed on both of its cards ([details](../README_AGENTS.md#2097152-and-5000000-tokens-in-bounded-gpu-memory-development-build-not-merged)).
- Not explained or not checked: the RTX 5090 and the RTX PRO 6000 differ on 2 of 144 answers at lengths where their saved-state hashes are identical, so cards of one architecture are not shown to reproduce each other; the A100 and the Tesla V100 decode at the same rate (medians 74.2 and 74.4 tok/s) and no measurement explains it; the H100's wrong answer at 2M (`PURGE-EPSILON-36`) is not a code planted in the stream; the program hash of the Tesla V100 run is self-reported, not captured independently.
- The RTX 4090 is a desktop card that had 1,372 MiB in use before the run, so its GPU memory figure is not comparable with the others. Its row is the second attempt on this card; the first ended before it finished 4M, under a job memory limit set below what that length needs, and gave the same answers on all 96 questions of the four lengths both ran.

**Observation after the runs, not a tested cause.** Of the 270 multi-hop answers on eight cards, 249 had the end of the answer-bearing memo in context (in the on-card window or a retrieved page) and 240 of those were right; 21 did not, and none of those was right. Nine misses happened with the whole memo in context. This was found after the runs, on one set of 36 questions, and no intervention has tested it.

**Provenance.** Build commit `002edc0ba1a3` (development branch, not merged into `main`), rule `9f8a5b0b55de`, question set `3096b77ad2bb`, scorer `3e1d55aa3612`. Result / re-grade file sha256: Tesla V100 `af2293cb547a` / `9e9746b689c1`; TITAN RTX `3e584c0a6994` / `cfd056dfdc72`; A100 `2781ed2819c3` / `f2db170800c9`; RTX 3090 `fe2ca1b080db` / `1ce64df39ba1`; RTX 4090 `e0a4c05ea77e` / `972b98acd7a1`; H100 `73f74a68b7ff` / `0c9d6d0920ec`; RTX 5090 `418944374d68` / `4bd8ed9654ea`; RTX PRO 6000 `afd0f4346866` / `c2e046a1f13a`. A Tesla P40 (2016) runs as a separate series under its own rule.
