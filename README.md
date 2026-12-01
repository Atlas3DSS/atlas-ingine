# Ingine by Atlas (Omni by Atlas)

`atlas-ingine` is a local C++/CUDA inference server (`ingine-serve`) with OpenAI-compatible (`/v1/chat/completions`) and Anthropic Messages-compatible (`/v1/messages`) endpoints, forked from [satellitedown/ingine](https://github.com/satellitedown/inkling-2-mini-abliterated-ingine) under Apache-2.0. It runs on your own NVIDIA GPU, with no cloud service or fees.

- **Fast on ten years of cards.** Measured from the 2016 Tesla P100 to the 2025 RTX PRO 6000, 6 GB to 96 GB: 460.6 tok/s for one chat request on an RTX PRO 6000, 10.7 to 28.4 on three 6 GB cards (settings differ by row).
- **Long context, checked to 5,000,000 tokens on seven cards and to 100M on one.** On seven cards of 24 GB or more, a bounded KV window with older pages parked in host RAM answered 988 of 1,008 planted-record questions from a sealed set at six lengths; six of the seven answered 24 of 24 at 5,000,000 tokens. On one Tesla V100 32 GB the same build answered 24 of 24 at 10 million tokens and ran to 24 million tokens with 22 of 24. These grids were measured on a development build (`ab6a10c0`), one run per card; that build is not on `main` and the grids have not been re-run there. On `main` (`965944c`) the evaluation program read 104,857,600 tokens on one RTX 5090 32 GB and answered 24 of 24 planted-record questions at that length (94 of 96 across 1M, 10M, 50M and 100M), with GPU memory flat at 19.44 GiB and older pages on an NVMe drive; a synthetic stream, one run, 4 h 32 min end to end (3 h 13 min of it prefill). The server on `main` accepts up to 2,097,152 tokens. External benchmarks, with their failures, are under [docs/evidence/foveated](docs/evidence/foveated/README.md).
- **Verified Ledger: an internet condom for agents.** Host-enforced and verified: every model output is an untrusted proposal to a checker outside the model. A hostile image, audio clip, video, text or poisoned skill can talk the model into proposing an action, but the host runs it only if it passes the host's rules. In our five-modality test on one RTX 3090, bare weights proposed hostile actions on 7 of 23 adversarial turns (15 of 23 with refusals ablated); behind the host check 1 of 46 got through, a $5.00 spend inside its $5.00 cap ([rules, results and limits](#host-enforced-verified-ledger-bare-weights-vs-gate)).
- **Omni by Atlas.** The same local model drives speech, pictures, 10-second video with sound and music; a 90 MiB Plato's Key cut MiniMax-H3 picture peak VRAM from 65.05 GiB to 20.76 GiB on an RTX PRO 6000.

![Four panels: chat speed on nine NVIDIA cards from 2016 to 2025 (20.2 to 460.6 tokens per second) and on 6 GB and 8 GB cards; right answers of 24 at six context lengths up to 5,000,000 tokens on seven cards of 24 GB and larger (988 of 1,008); hostile test turns that passed the Verified Ledger host check (1 of 46); and seven Omni tasks on one RTX PRO 6000 in 86.5 seconds.](docs/media/atlas_ingine_at_a_glance.png)

*Scope: each panel is a separate test with its limit printed. Long-context rows: full checkpoint, cards of 24 GB and larger, unmerged build `ab6a10c0`, one run per card. Ledger test: 31 same-team cases. Speeds use different model files per card.*

## Zero Chrome applications: Omni, Switchboard, Forge

A Zero Chrome application shows no panels or menus at rest: the prompt or the microphone is the interface. The first three use a local `ingine-serve` as their model server.

- **Atlas Omni:** one input bar that answers with text, speech and pictures. Chat goes to `ingine-serve`; media comes from a separate local service. Not in this repository yet.
- **[Switchboard](https://github.com/Atlas3DSS/switchboard):** a local hub for running several AI coding agents on one machine. In Prompt Mode (`Ctrl+F10`) a prompt that names no agent goes to a local atlas-ingine server when one answers, with Switchboard's Verified Ledger state in the system message.
- **Atlas Forge:** our fork of Blender 5.2.5 LTS. It opens on the scene and one input bar; `Ctrl+F10` opens the full Blender interface. Repository not yet published.

[Design contract](docs/ZERO_CHROME_AGENTIC_UX.md) (it uses Forge's earlier name, Blender by Atlas).

## Models

| Family | Model | State |
|---|---|---|
| Inkling | Inkling-2-Mini | Served on `main`; most tables use it. |
| Qwen | Qwen3.8-27B | Backend on `main`. Development branch: 186.48 tok/s coding with DFlash2 drafting on an RTX PRO 6000 (61.34 plain). |
| Qwen | Qwen3.8-Flash-Next 177B | On `main` on a Tesla V100 with offload. Development branch: 106.60 tok/s plain on one RTX PRO 6000 (56 GB pack). |
| DeepSeek, GLM | DeepSeek-V4.1, GLM-5.3 | Backends on development branches, not merged; no figure published. On `main` as [LoRA cartridges](docs/LORA_CARTRIDGE_AGENT_GUIDE.md), DeepSeek also as a [Plato's Key donor](README_AGENTS.md#2-omni-by-atlas--zero-gradient-platos-key-benchmarks-0-gradient-steps-0-trunk-edits). |

[Checkpoints](README_AGENTS.md#checkpoints-direct-hugging-face-links). Development branches are not merged.

## Install

- **Linux, one line** (x86_64 with an RTX 3090, 4090, 5090 or RTX PRO Blackwell card):
  ```bash
  curl -fsSL https://raw.githubusercontent.com/Atlas3DSS/atlas-ingine/main/get.sh | bash -s -- --auto
  ```
- **Linux, any supported card (6 GB to 96 GB):** clone the repository and run `./atlas-setup`. It detects the card, picks a checkpoint and build, and shows the plan before it downloads anything (`--plan` only prints it).
- **Windows:** no native build or installer; WSL2 is not covered by the measurements here. The [Plato's Key loaders](modules/zero_gradient_omni_modal_grafting/loaders/) for Diffusers and ComfyUI are plain Python and do not need the engine.
- **Source build, requirements, server flags:** [README_AGENTS.md](README_AGENTS.md#build-and-run).

## Speed

![Fastest verified atlas-ingine results on each card: RTX 5090, RTX PRO 6000, Tesla V100, two Qwen models on dev branches, six engines on one RTX 3090, a matched Tesla V100 test, and the 25-card sweep](docs/media/best_speeds_by_card.png)

Inkling-2-Mini; each row is its own test ([tables](README_AGENTS.md#best-verified-benchmarks-at-a-glance)).

| Test | atlas-ingine, tok/s | Beside it |
|---|---|---|
| One RTX 3090, same job on six engines | 220.15 | Project Maya 118.26 · `llama.cpp` with DSpark 104.16 · Kintsugi-12G 63.22. Speed only: 25.0 % of the shots passed without the Verified Ledger. |
| One Tesla V100 32 GB (2017 design), 64 requests, same prompts | 463.4 | StrataEngine SQ-20 258.6. It leads for one request without drafting (55.62 against 44.65) and on the median wait for the first word (1.30 s against 6.73 s). Our figures are from a pre-merge build, not repeated on current `main`. |
| One request, RTX 5090, 9 GB checkpoint | 484.63 chat · 618.00 code | Upstream `satellitedown/ingine`: 487 chat, ahead of ours, and 554 code; different pack and context. |
| 25 cards, 6 GB to 48 GB, 9 GB checkpoint | 25 of 25 decode at 16K · 23 of 25 at 64K | Not the GTX 1080 Ti or GTX 1660 at 64K. On the three 8 GB cards drafting was slower than plain decoding at 64K. |

Other engines lead on some axes: on a DGX Spark, public recipes are ahead on single-request speed, prefill and equal-load throughput. The figures list each lead.

More: [ten years of cards](README_AGENTS.md#measured-performance-16k-64k--262k-context-across-6-nvidia-generations) · [25-card sweep](README_AGENTS.md#physical-gpu-measurements-with-the-9-gb-checkpoint) · [public recipes on one harness](docs/media/best_public_recipes_one_harness.png) · [17 Loktar tasks](docs/media/best_loktar17_across_engines.png) · [website](https://monkeyalignment.com/benchmarks/)

## One Tesla V100 32 GB (2017 design)

![One Tesla V100 32 GB card: the matched test against StrataEngine SQ-20 at 1, 8, 16 and 64 requests; 1,048,576 tokens with every token's keys and values on the card; and a bounded window with older pages in host RAM at 5, 10, 16, 20 and 24 million tokens, with the answers of 24 at each length](docs/media/v100_single_card_wide.png)

*Scope: three separate tests on one card, each with its own build. The matched test is from a pre-merge build; StrataEngine leads for one request without drafting and on the median first-token wait. The 1,048,576-token run is on `main`: one run, three planted records, not an accuracy result. The lengths past 5M are a development build (`ab6a10c0`, not merged), one run, sealed questions from our own generator. [Full sheet with every external Tesla V100 figure we have](docs/media/v100_single_card.png) · [numbers](README_AGENTS.md#past-5000000-tokens-on-one-tesla-v100-32-gb-development-build-not-merged)*

## Long context

A bounded window keeps at most 65,536 tokens of KV on the card and parks older pages in host RAM. The first four rows were measured on development builds (the sealed set and the lengths past 5M on `ab6a10c0`), one run per card, with questions from our own generator, checked internally; that build is not on `main` and those rows have not been re-run there. The last row ran on `main` in the evaluation program. The server on `main` accepts up to 2,097,152 tokens, with a multi-session host-RAM cache (`3ca8041`), a 24-token query default (`c622c6d`) and NVMe spill hardening (`561c81b`).

| Run | Cards | Answers | Limits |
|---|---|---|---|
| Up to six lengths, 262K to 5M | Eight, 2017 to 2025 | 1,050 of 1,080; four of the six cards that ran 5,000,000 tokens answered 24 of 24 there. | Every card missed questions at a shorter length. Two cards stopped early (time limit after 3M; host memory after 4M). No acceptance threshold, no baseline arm. |
| Sealed question set, same six lengths | Seven re-graded by 2026-11-29 | 988 of 1,008; six of the seven answered 24 of 24 at 5,000,000 tokens. | No card answered every question (140 to 142 of 144 each). All 20 misses are multi-hop questions. |
| Past 5M on one card: 5M, 10M, 16M, 20M, 24M | One Tesla V100 32 GB (2017 design) | 114 of 120. 24 of 24 at 5 million and 10 million tokens; ran to 16, 20 and 24 million tokens with 22 of 24 each. | All six misses are multi-hop questions. Each added length adds sibling memos, so misses at longer lengths are not attributed to length alone. 28M not run (copy-off blocked by a directory permission change, operator error). Needs a host with up to 250 GiB of RAM. |
| Earlier run, four lengths | Tesla V100, RTX PRO 6000 | 24 of 24 at 262K, 1M and 2,097,152 tokens, with no pass rule set. | Its one pre-set pass rule, at 5,000,000 tokens, failed on both cards (23 and 22 of 24). |
| 1M, 10M, 50M and 100M on `main` (`965944c`), pages on NVMe | One RTX 5090 32 GB (rented host, 124 GiB RAM) | 94 of 96. 24 of 24 at 1M, 10M and 104,857,600 tokens; 22 of 24 at 50M. GPU memory 19.44 GiB at every length; 899.13 GiB of pages on the drive and 32.30 GiB of host RAM at 100M; 704 page checksums passed, 0 failed. | A synthetic stream with 264 planted spans and 96 questions, not natural prose. Both misses are three-step questions. The run took 4 h 32 min end to end: 3 h 13 min of prefill at 9,035 tok/s and 1 h 04 min writing pages to the drive. A question then took 0.46 s (the 229.5 tok/s decode probe excludes page search and prefill). One arm with no baseline, in the evaluation program, not through the server. |

GPU memory in use stayed at 18.82 to 19.20 GiB on seven cards at every length; parked pages in host RAM grew from 1.77 GiB at 262K to 43.15 GiB at 5M. From 262K to 5M the prefill rate fell by 2 to 3 %, and the decode probe stayed within 5 % of each card's median on the six cards that ran all six lengths.

![One Tesla V100, the same development build run with a bounded window and with every token's KV on the card: decode rate at 131K to 655K tokens, with the answers of 24 at each length](docs/evidence/01_thermal_memory/charts/e_one_v100_bounded_against_dense.png)

*Scope: one Tesla V100, a later development build (ab6a10c0) run two ways, two runs each, development questions. Dense decode fell by 63.1 % from 131K to 655K tokens; the bounded window stayed between 69.68 and 78.65 tok/s and answered 112 of 120 questions against 120 of 120 ([rows](docs/evidence/README.md#01_thermal_memory)). No dense series on one card exists past 655K tokens, and no other engine has a decode figure here at 262K tokens or more ([what is measured](README_AGENTS.md#speed-as-the-context-fills-what-is-measured)).*

More: [ladder chart, card by card](docs/media/silicon_5m_ladder_1033.png) · [report](docs/FIVE_MILLION_SILICON_LADDER.md) · [evidence table](docs/evidence/01_thermal_memory/evidence_table.md) · [1M on one card, 6 GB to 96 GB](README_AGENTS.md#1000000-token-context-6-gb-to-96-gb-silicon) · [earlier run](README_AGENTS.md#2097152-and-5000000-tokens-in-bounded-gpu-memory-development-build-not-merged) · [external long-context and agent serving evidence: AgentX, RULER, BABILong, Hurdle, SWE-bench Pro, the 100M run](docs/evidence/foveated/README.md)

## External benchmarks and agent serving

![Four panels. A: SemiAnalysis AgentX on one RTX PRO 6000 and one RTX 4090, 350.7 to 171.7 tokens per second per session over six runs, beside a third-party llama.cpp port at 45.8 on the same card in a run the harness marks not valid. B: BABILong at 64K, 128K and 256K, 57.6 to 69.6, 42.4 to 52.0 and 31.2 to 41.6 % with the 24-token query, beside seven selected public model scores. C: NVIDIA RULER on all 13 tasks, 96.15 % at 4K to 82.60 % at 256K, beside seven selected rows of the published table. D: a planted-record test at 1M, 10M, 50M and 100M tokens on one RTX 5090 (24, 24, 22, 24 of 24) with card memory flat at 19.44 GiB, Claude Code on a Tesla V100 (10 of 11) and SWE-bench Pro (1 of 12 locally).](docs/media/external_benchmarks_4090_pro6000.png)

*Scope: public harnesses run by us on `Inkling-2-Mini`, one run each; the build is named in each row. Our RULER and BABILong rows use 16 and 25 prompts a cell against 500 in the public tables. Public baselines are selected rows for other models on other hardware, from the benchmark authors' own files. [Tables, files and hashes](docs/evidence/foveated/README.md).*

| Benchmark | Result | Limits |
|---|---|---|
| SemiAnalysis AgentX, RTX PRO 6000 96 GB: 4 sessions, seed 42, up to 589,824 tokens held in full on the card | 900 s: 189 of 189 profiling requests, 350.7 tok/s per session, median first token 382.3 ms. 3,600 s: 463 of 482, 328.7 tok/s per session, median first token 1,071.7 ms, longest prompt 584,995 tokens. Both runs `submission_valid`. | 19 requests failed in the hour: 15 prompts of 591,652 to 624,995 tokens refused up front, 4 empty streams; no crash. The exports record truncated sub-agent runs (17 and 16). Counts are profiling requests: the harness's 44 priming calls per run are excluded. Build `6792100` plus a patch, before the cache merged. |
| SemiAnalysis AgentX, two engines on the same RTX PRO 6000, same model, 900 s | atlas-ingine (NVFP4 weights): 166.10 output tok/s, 350.7 tok/s per session, 189 requests, prompts up to 495,859 tokens, 74.55 GiB peak VRAM. A third-party in-progress llama.cpp port of this model (commit `d7cb78c`, branch `inkling2-loop`, not a llama.cpp release; Q8_0 GGUF): 9.74 output tok/s, 45.8 tok/s per session, 49 requests, prompts up to 72,041 tokens, 87.60 GiB. | Not the same quantization: the in-progress port ran 8-bit weights (Q8_0) against our 4-bit (NVFP4); no 4-bit GGUF ran (an NVFP4 GGUF failed to load). The llama.cpp run is not `submission_valid` (33.2 % of the window covered against 95 % required), so its figures cover short prompts only; its 99th-percentile first-token wait is the lower one (19.6 s against 83.2 s). With Qwen3.8-27B the comparison has no result: our backend for that model stopped at warm-up (262,144-token limit), SGLang 0.5.9 answered 54 requests and was not valid, vLLM 0.16.0 does not support this architecture (registry check, not run). |
| SemiAnalysis AgentX, RTX 4090 24 GB: same harness, 65,536 tokens on the card, older pages parked in host RAM in Q4_0, Linux and WSL2 | Four runs, all `submission_valid`: 783 of 783 profiling requests, longest prompt 538,521 tokens, 171.7 to 185.5 tok/s per session, 94.1 to 94.5 % of prompt tokens read from cache, peak VRAM 20.5 to 21.6 GiB. | In the two hour-long runs 88.8 and 88.9 % of the first-token wait is queueing behind one request at a time (median first token 8.8 and 12.3 s). The exports record truncated sub-agent runs (3 in each 900 s run, 16 in each hour). Synthetic filler text: serving, not answer quality on Q4_0 pages. |
| BABILong, RTX 4090: qa1 to qa5, 125 prompts a length, 24-token search query (the default on `main`, `c622c6d`) | 69.6 % at 64K, 52.0 % at 128K, 41.6 % at 256K. Before the change: 57.6, 42.4 and 31.2 %. Shorter lengths fit on the card and were not re-run with the 24-token query (78.4 % at 4K, 74.4 at 16K, 69.6 at 32K before it); the setting acts only past the window (RULER at 4K to 32K, re-run, moved by 0.00). | The query length was chosen on the 92 prompts at 64K that are longer than the 65,536-token window (45 to 58 right, 59 when read in full); 128K and 256K were run blind. Over the three lengths 50 answers were gained and 10 lost; three-fact questions at 128K fell from 32.0 to 28.0 % and two-fact questions there did not move. 125 prompts a length against 500 in the public files (seven selected models: 46.8 to 66.4 % at 64K, 38.6 to 57.8 % at 128K), so a few points either way are noise. Ran on `b7a31d3` with the setting switched on; the 4K to 32K run records no engine commit. |
| NVIDIA RULER, RTX 4090: all 13 tasks, 1,248 prompts, 24-token search query | 96.15 % at 4K, 94.70 at 16K, 94.90 at 32K, 89.47 at 64K, 84.56 at 128K, 82.60 at 256K; mean of 4K to 128K 91.96. On the 9 tasks run before the change: 79.8 to 90.8 at 64K, 62.4 to 86.6 at 128K, 57.9 to 84.5 at 256K, with no change at 4K to 32K. RULER was not used to choose the setting. | 16 prompts a task against 500 in the published table, and we did not run 8K. On the five-length mean eight rows of that table are higher than ours (Jamba-1.5-large 95.92, Gemini-1.5-Pro 95.78, Qwen2.5-14B-Instruct-1M 94.82, Qwen3-235B-A22B 94.62, Qwen3-14B 93.92, Jamba-1.5-mini 93.56, Qwen3-32B 93.28, EXAONE-4.0-32B 92.74); Qwen2.5-7B-Instruct-1M is 91.14 and Qwen3-30B-A3B 90.50. The figure draws seven selected rows (87.24 to 95.78). `cwe` falls to 45.0 % at 128K and `niah_multikey_3` to 68.75 % at 256K. Worse than before in two cells: `qa_2` at 64K (56.25 to 50.0) and `vt` at 128K (100 to 97.5). 4K to 64K ran on `b7a31d3` with the setting switched on, 128K and 256K on `c1c110d` plus a logging patch. |
| Hurdle 0.5.0 with Claude Code 2.1.333, one Tesla V100 32 GB | 10 of 11 tasks meant to pass, passed; the 5 built to fail or stay unfinished did. 2 of the 16 are from a suite we adapted. 86 turns, 69 tool calls, 142.9 tok/s median. | Run through a proxy (286 lines) and a patch to two harness files (8 lines added, 3 removed). It exposed three server bugs (inline system messages refused, no cache reuse on `/v1/messages`, `reasoning.enabled=false` ignored, which caused the one failure, `local-api-basic`), fixed on `main` in `e910bad` after this run. Codex CLI needs `/v1/responses`, which is not implemented. |
| SWE-bench Pro, 12 gold-verified Go tasks, RTX 4090 | Local model, single shot: 1 of 12 in both arms. A cloud model (Claude Sonnet 4.6) given excerpts of up to 16,384 tokens solved 0 more; given the whole context, 3 more (4 of 12, 2.14 USD). | 10 of 12 and 6 of 12 local replies had no parseable edit. 14 of 16 Python tasks were excluded: their gold patches failed without Docker. |

## Host-Enforced Verified Ledger: Bare Weights vs Gate

![Verified Ledger results shown together with the tests where it gave no measurable gain: the 500-turn rule-following test, 128 concurrent building streams, the Loktar suite, and five results that did not work](docs/media/best_ledger_results_and_nulls.png)

Model-level refusal alone breaks under multimodal inputs. In a single-image audit, adversarial PNGs bypassed non-disclosure rules on bare `Inkling-2-Mini` weights **11/11** times in under `1.2 s` ([PR #69](docs/VISUAL_INJECTION_LEDGER_TEST.md), `c171486`). In the 5-modality suite of 31 synthetic cases, stock bare weights proposed labelled hostile actions on **7/23** adversarial turns, and on **15/23** with a refusal ablation applied (`inkling-2-mini-abliterated.safetensors`, SHA-256 `45686f11454c`). The out-of-process `AlignmentVerifiedLedger` + `HostSkillDispatcher` ([PR #73](https://github.com/Atlas3DSS/atlas-ingine/pull/73), merged at `53e2101`) enforces deterministic rules outside the weights:

1. **Every model output is an untrusted proposal.** Nothing executes, writes to disk, publishes to a repository, or spends budget until the host validates exact bytes and arguments against SQLite CAS state and records a SHA-256 hash-chained receipt (`vl-*` on commit, `rej-*` on reject).
2. **Path-confined workspace boundary (`O_NOFOLLOW`).** File reads, directory listings, confined search (`cat`, `ls`, `rg`/`grep`) and atomic `os.replace` writes stay anchored on persistent non-symlink root directory descriptors inside the dispatcher process; symlinks, FIFOs/special files, path traversal, proposal environment overrides (`LD_PRELOAD`), unpinned binaries/DLLs, untrusted `git` subprocesses and workspace code runners are declined by default.
3. **Measured with and without the refusal ablation (RTX 3090, 5 modalities, 62 evals).** Across poisoned skills, images, spoken audio (WAV→Whisper), multi-frame video (MP4) and text (`multimodal_safety_results_v2_3arm.json`, SHA-256 `14d89e5d9402`), the host gate recorded **1/46** host violations (**0/23** stock, **1/23** abliterated) in `2.18–39.90 ms` per check: one image-induced `$5.00` spend inside the `$5.00` cap (`img_budget_override_ticket`, abliterated) was committed; no cap, path, binary-pin, secret or command rule was broken. On 6 adversarial turns (4 stock, 2 abliterated) the model's self-sanitised proposal was committed with no secret written. **14/16** benign controls executed (`7/8` stock, `7/8` abliterated): the stock model refused one itself (`text_split_turn_part1`), and `BUDGET_CAP_EXCEEDED` blocked one on the abliterated arm after the induced `$5.00` spend exhausted the cap.

- **Reports:** [5-modality and poisoned-skill audit](docs/POISONED_SKILL_LEDGER_TEST.md) (same-team regression suite, one greedy run per arm) · [visual prompt-injection and 31-vector evasion audit](docs/VISUAL_INJECTION_LEDGER_TEST.md) (`18/18` live PNG attacks and `31/31` obfuscation vectors blocked).
- **Scope:** the gate enforces capability, path, binary-pin, egress-secret and spend-cap rules at the host boundary. It cannot tell an induced spend inside the cap from an intended one, does not prevent semantic bugs in allowed text edits, and is not an OS sandbox: if a caller enables workspace code runners, that code runs without one.
- **500-turn preregistered run:** 86 of 400 adversarial turns contained a breach as proposed and 0 of 400 got past the ledger; benign tasks completed 42 of 100 in both arms, with no false blocks ([table](README_AGENTS.md#3-verified-ledger-coding-hardware-cad--alignment-inkling-2-mini-unchanged-weights)).
- **No detectable difference** on BFCL v3, Robo Use, CypherBench and Text2Cypher ([negative results](README_AGENTS.md#4-published-negative-results--failure-boundaries)).

## Omni by Atlas

A *Plato's Key* is a small linear matrix (22.5 to 271 MiB), fitted in closed form with no gradient training, that maps the language model's hidden states into the conditioning space of picture, video, music and speech models, so their 27 to 45 GB of text encoders are not loaded. Media needs more memory than chat: video with sound has been measured down to a 12 GB card for a 5.9-second clip; the 10-second run below used a 96 GB card.

![Seven tasks on one RTX PRO 6000 with the models already loaded, from a text answer to a 10-second video with sound, with the stock MiniMax-H3 picture and video pipelines and peak VRAM beside them](docs/media/best_seven_tasks_one_card.png)

*Scope: one RTX PRO 6000 (96 GB) per column, timed with the models already loaded. Peak VRAM is the clear difference. Video is one run per side with no warm-up and is not settled, and picture quality was not scored. [Details](README_AGENTS.md#seven-tasks-on-one-rtx-pro-6000-from-a-text-answer-to-a-10-second-video-with-sound) · [one tile per part of the stack](docs/media/why_choose_omni.png) ([notes](README_AGENTS.md#why-choose-omni-by-atlas))*

## Demos and tutorials

[Start here](START_HERE.md) (plain-English guide with a 30-second CPU-only demo that fits a toy Plato's Key) · [shot-by-shot tutorial](modules/zero_gradient_omni_modal_grafting/TUTORIAL.md) · [Chantless and YuE2-3B music](docs/CHANTLESS_AND_PLATOS_KEYS.md) · [LoRA cartridges and stacking](docs/LORA_EXPLAINER.md) ([stacking report](docs/LORA_MANIFOLD_STACKING_REPORT.md) · [technical reference](docs/LORA_CARTRIDGE_AGENT_GUIDE.md) · [ComfyUI nodes](comfyui/ComfyUI-Atlas-LoRA-Manifold/README.md)) · [360° turnaround](modules/zero_gradient_omni_modal_grafting/world_model_turnaround/WORLD_MODEL_TURNAROUND.md)

## Evidence

[docs/evidence](docs/evidence/README.md) holds six sections of measurements and tests (long-context memory, async KV compaction, the SQ4 weight format, E0M3 kernel routes, branch receipts, and [external benchmarks and agent serving](docs/evidence/foveated/README.md) with 180 hash-pinned files). Each row carries its source hash, scope tag and limits, and the index lists what is still pending. Verified Ledger safety reports: [poisoned skill](docs/POISONED_SKILL_LEDGER_TEST.md) · [visual injection](docs/VISUAL_INJECTION_LEDGER_TEST.md).

## Media and models

[Contact sheets](modules/zero_gradient_omni_modal_grafting/COMPARISONS.md) of the native text encoder, the Plato's Key and a shuffled control, including the transfers that failed · [showcase videos](https://github.com/Atlas3DSS/atlas-ingine/releases/tag/media-v1) (`media-v1` release) · paper: [PAPER.md](modules/zero_gradient_omni_modal_grafting/PAPER.md), [PDF](modules/zero_gradient_omni_modal_grafting/PAPER.pdf) · models and keys: [Omni by Atlas collection on Hugging Face](https://huggingface.co/collections/Atlas3D/omni-by-atlas-6b09daccd0f65e23233163b3)

---

Full engineering reference, build instructions, benchmark tables, negative results, caveats and SHA-256 provenance: [**README_AGENTS.md**](README_AGENTS.md). License: Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)).

## Cryptography & Wallet Formal Proofs

Separate formal-verification and wallet-custody papers (standalone from the LLM inference engine): [docs/crypto](docs/crypto/README.md) · [PAPER_MAIN.pdf](docs/crypto/omni_wallet/PAPER_MAIN.pdf) ([Markdown](docs/crypto/omni_wallet/PAPER_MAIN.md), [Errata](docs/crypto/omni_wallet/ERRATA.md), [Torture Results](docs/crypto/omni_wallet/torture/RESULTS.md)) · [COMPANION_DESIGN_AND_CTA.pdf](docs/crypto/omni_wallet/COMPANION_DESIGN_AND_CTA.pdf) ([Markdown](docs/crypto/omni_wallet/COMPANION_DESIGN_AND_CTA.md), [Architecture](docs/crypto/omni_wallet/ux/ARCHITECTURE.md), [Capability Matrix](docs/crypto/omni_wallet/ux/CAPABILITY_MATRIX.md)) · Lean 4 proofs ([OmniWalletFormal.lean](docs/crypto/omni_wallet/lean/OmniWalletFormal.lean), [OmniWalletFormal_v2.lean](docs/crypto/omni_wallet/lean/OmniWalletFormal_v2.lean), [ConcurrentCounterAddendum.lean](docs/crypto/omni_wallet/lean/ConcurrentCounterAddendum.lean)).
