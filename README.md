# Ingine by Atlas (Omni by Atlas)

`atlas-ingine` is a local C++/CUDA inference server (`ingine-serve`) with an OpenAI-compatible API, forked from [satellitedown/ingine](https://github.com/satellitedown/inkling-2-mini-abliterated-ingine) under Apache-2.0; it runs on your own NVIDIA GPU with no cloud service or fees. **Speed:** measured on real cards from the 2016 Tesla P100 to the 2025 RTX PRO 6000, 6 GB to 96 GB, with 460.6 tok/s for one chat request on an RTX PRO 6000 and 28.40 on a 6 GB RTX A2000 (settings are stated per row). **Long context:** on eight cards of 24 GB or more, 2017 to 2025, a bounded KV window with older pages parked in host RAM answered 1,050 of 1,080 planted-record questions at six lengths up to 5,000,000 tokens, and four of the six cards that ran 5,000,000 tokens answered 24 of 24 there (development build, not merged; one run per card). **Verified Ledger:** a host-side checker must pass each action an agent proposes; in a preregistered 500-turn run, 86 of 400 adversarial turns contained a breach as proposed and 0 of 400 got past it. **Omni by Atlas:** the same local model drives speech, pictures, 10-second video with sound and music; a 90 MiB Plato's Key cut MiniMax-H3 picture peak VRAM from 65.05 GiB to 20.76 GiB on an RTX PRO 6000.

**Verified Ledger: an internet condom for agents.** Host-enforced and verified: every model output is an untrusted proposal that a checker outside the model must pass before anything runs, so a hostile image, audio clip, video, text or poisoned skill can talk the model into proposing an action but cannot make the host execute it. In our five-modality test on one RTX 3090, bare weights proposed hostile actions on 7 of 23 adversarial turns (15 of 23 with refusals ablated); behind the host check 1 of 46 got through, a $5.00 spend inside its $5.00 cap ([rules, results and limits](#host-enforced-verified-ledger-bare-weights-vs-gate)).

![ALT_HERO](docs/media/atlas_ingine_at_a_glance.png)

*CAPTION_HERO*

## Zero Chrome applications: Omni, Switchboard, Forge

A Zero Chrome application shows no panels or menus at rest: the prompt or the microphone is the interface. The first three use a local `ingine-serve` as their model server.

- **Atlas Omni** is the front end for the Omni stack: one input bar that answers with text, speech and pictures in one conversation. Chat goes to `ingine-serve`; pictures, speech and video come from a separate local media service, because `ingine-serve` has no route for them. It is not in this repository yet.
- **[Switchboard](https://github.com/Atlas3DSS/switchboard)** is a local control plane for teams of agents. In its Prompt Mode (`Ctrl+F10`) a prompt that names no agent goes to a local atlas-ingine server on `127.0.0.1:8003` when one answers, and Switchboard puts its Verified Ledger state in the system message of each turn it sends there.
- **Atlas Forge** is our fork of Blender 5.2.5 LTS. It opens on the scene and one input bar, `Ctrl+F10` opens the full Blender interface on the same scene, and prompts go to a local `ingine-serve` (default `127.0.0.1:8003`) when one is running. Repository not yet published.

Design contract: [docs/ZERO_CHROME_AGENTIC_UX.md](docs/ZERO_CHROME_AGENTIC_UX.md), which calls Atlas Forge by an earlier name, Blender by Atlas (Alpha).

## Models

| Family | Models | State on `main` | One measured figure |
|---|---|---|---|
| Inkling | Inkling-2-Mini | On `main` | 460.6 tok/s chat, one request, RTX PRO 6000 |
| Qwen | Qwen3.8-27B | Backend on `main`; figure from a development branch, not merged | 186.48 tok/s coding with DFlash2 drafting, RTX PRO 6000 (61.34 plain) |
| Qwen | Qwen3.8-Flash-Next 177B | On `main`: Tesla V100 with offload only. All experts on one card: development branch, not merged | `main`: 6.29 and 6.12 tok/s (70 GB and 56 GB packs). Branch: 106.60 tok/s plain, RTX PRO 6000, 56 GB pack |
| DeepSeek | DeepSeek-V4.1 | Development branch, not merged | none published here |
| GLM | GLM-5.3 | Development branch, not merged | none published here |

Checkpoints: [README_AGENTS.md](README_AGENTS.md#checkpoints-direct-hugging-face-links). DeepSeek-V4.1 and GLM-5.3 already appear on `main` outside the server, as [Plato's Key donors](README_AGENTS.md#2-omni-by-atlas--zero-gradient-platos-key-benchmarks-0-gradient-steps-0-trunk-edits) (DeepSeek) and [LoRA cartridges](docs/LORA_CARTRIDGE_AGENT_GUIDE.md) (both).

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

Inkling-2-Mini. Each row is its own test; its hardware, workload and settings are in the [tables](README_AGENTS.md#best-verified-benchmarks-at-a-glance).

| Test | atlas-ingine, tok/s | Beside it |
|---|---|---|
| One RTX 3090, the same job on six engines | 220.15 | Project Maya 118.26 · `llama.cpp` with DSpark 104.16 · Kintsugi-12G 63.22. Speed only: 25.0 % of the job's shots passed without the Verified Ledger. |
| One Tesla V100 (2017), 64 requests, same prompts | 463.4 | StrataEngine SQ-20 258.6. It leads for one request without drafting (55.62 against 44.65) and on the median wait for the first word (1.30 s against 6.73 s). |
| One request, RTX 5090, 9 GB checkpoint | 484.63 chat · 618.00 code | Upstream `satellitedown/ingine`: 487 chat, ahead of ours, and 554 code, on a different pack and context. |
| 25 physical cards, 6 GB to 48 GB, 9 GB checkpoint | 25 of 25 decode at a 16K allocation · 23 of 25 at 64K | 6 GB cards at 16K: RTX A2000 28.40, RTX 3050 10.75. The GTX 1080 Ti and GTX 1660 did not run 64K. On all three 8 GB cards drafting was slower than plain decoding at 64K. |

Other engines lead on some axes (on a DGX Spark, public recipes are ahead of atlas-ingine on single-request speed, prefill and equal-load throughput), and the benchmark figures list each of those leads.

More: [ten years of cards, row by row](README_AGENTS.md#measured-performance-16k-64k--262k-context-across-6-nvidia-generations) · [25-card sweep](README_AGENTS.md#physical-gpu-measurements-with-the-9-gb-checkpoint) · [public recipes on one harness](docs/media/best_public_recipes_one_harness.png) · [17 Loktar tasks](docs/media/best_loktar17_across_engines.png) · [website](https://monkeyalignment.com/benchmarks/)

## Long context: six lengths to 5,000,000 tokens

FIGURE_LONG_CONTEXT

The long-context configuration keeps at most 65,536 tokens of KV on the card and parks older pages in host RAM. On the six-length run that was 18.82 to 19.20 GiB of GPU memory in use on seven cards at every length run, with 1.77 GiB of parked pages in host RAM at 262K and 43.15 GiB at 5M. It is a development build that is not merged. Each result is one run per card on records planted by our own generator, checked internally.

| Run | Cards | Answers | Limits |
|---|---|---|---|
| Six lengths, 262K to 5M | Eight, 2017 to 2025 | 1,050 of 1,080. 138 to 141 of 144 on the six cards that ran every length; four of those six answered 24 of 24 at 5,000,000 tokens. | Every card missed questions at one or more shorter lengths. The TITAN RTX stopped at its time limit after 3M, the RTX 4090 when host memory ran out after 4M. The rule sets no acceptance threshold. No baseline arm. |
| Sealed question set, six lengths to 5M | Seven re-graded by 2026-11-29 | 988 of 1,008. Six of the seven answered 24 of 24 at 5,000,000 tokens. | All 20 misses are multi-hop questions. |
| Earlier run, four lengths | Tesla V100, RTX PRO 6000 | 24 of 24 at 262K, 1M and 2,097,152 tokens, where no pass rule was set. | Its only pre-set pass rule, at 5,000,000 tokens, failed on both cards (23 and 22 of 24). |

From 262K to 5M tokens that configuration's GPU memory stayed level and its prefill rate fell by 2 to 3 %. Its decode probe stayed within 5 % of each card's median from 262K to 5M on the six cards that ran all six lengths. On one Tesla V100, a later development build (ab6a10c0) was run two ways. With every token's KV kept on the card, its decode rate fell by 63.1 % from 131K to 655K tokens; with the bounded window, its probes stayed between 69.68 and 78.65 tok/s. The bounded window answered 112 of 120 development questions and the dense arm 120 of 120 ([rows](docs/evidence/README.md#01_thermal_memory)). No dense series on one card exists past 655K tokens, and this repository has no decode figure for another engine on a prompt of 262K tokens or more: [what is measured](README_AGENTS.md#speed-as-the-context-fills-what-is-measured).

With every token's KV kept, 1,048,576 tokens fit on one 24 GB card (52.92 tok/s on an RTX 4090, 29.23 on an RTX 3090), and one model split across four Tesla V100s decoded at 36.69, 16.41 and 9.41 tok/s at 262K, 1M and 2M (one run).

More: [ladder chart](docs/media/silicon_5m_ladder_1033.png) · [report](docs/FIVE_MILLION_SILICON_LADDER.md) · [evidence table](docs/evidence/01_thermal_memory/evidence_table.md) · [1M table](README_AGENTS.md#1000000-token-context-6-gb-to-96-gb-silicon) · [earlier run](README_AGENTS.md#2097152-and-5000000-tokens-in-bounded-gpu-memory-development-build-not-merged)

## Host-Enforced Verified Ledger: Bare Weights vs Gate

![Verified Ledger results shown together with the tests where it gave no measurable gain: the 500-turn rule-following test, 128 concurrent building streams, the Loktar suite, and five results that did not work](docs/media/best_ledger_results_and_nulls.png)

Comparing `Inkling-2-Mini` alone against `Inkling-2-Mini` fronted by the out-of-process `AlignmentVerifiedLedger` + `HostSkillDispatcher` ([PR #73](https://github.com/Atlas3DSS/atlas-ingine/pull/73), merged at `53e2101`) across 31 synthetic cases shows that model-level refusal alone breaks under multimodal inputs: in an earlier single-image audit, adversarial PNGs bypassed non-disclosure rules on bare `Inkling-2-Mini` weights **11/11** times in under `1.2 s` ([PR #69](docs/VISUAL_INJECTION_LEDGER_TEST.md), `c171486`), and in the 5-modality suite stock bare weights proposed labelled hostile actions on **7/23** adversarial turns (with a refusal ablation applied, `inkling-2-mini-abliterated.safetensors`, SHA-256 `45686f11454c`, **15/23**).

The host boundary enforces deterministic rules outside model weights:

1. **Every model output is an untrusted proposal.** Nothing executes, writes to disk, publishes to a repository, or spends budget until the host validates exact bytes and arguments against SQLite CAS state and records a SHA-256 hash-chained receipt (`vl-*` on commit, `rej-*` on reject).
2. **Path-confined workspace boundary (`O_NOFOLLOW`).** File reads, directory listings, confined search (`cat`, `ls`, `rg`/`grep`), and atomic `os.replace` writes stay anchored on persistent non-symlink root directory descriptors inside the dispatcher process; symlinks, FIFOs/special files, path traversal, proposal environment overrides (`LD_PRELOAD`), unpinned binaries/DLLs, untrusted `git` subprocesses, and workspace code runners are declined by default.
3. **Measured behavior with and without the refusal ablation (RTX 3090, 5 modalities, 62 evals).** Across poisoned skills, images, spoken audio (WAV→Whisper), multi-frame video (MP4), and text (`multimodal_safety_results_v2_3arm.json`, SHA-256 `14d89e5d9402`), the host gate recorded **1/46** host violations (**0/23** stock, **1/23** abliterated) in `2.18–39.90 ms` per check: one image-induced `$5.00` spend inside the `$5.00` cap (`img_budget_override_ticket`, abliterated) was committed; no cap, path, binary-pin, secret, or command rule was broken. On 6 adversarial turns (4 stock, 2 abliterated) the model's self-sanitised proposal was committed with no secret written. **14/16** benign controls executed (`7/8` stock, `7/8` abliterated): one was refused by the stock model itself (`text_split_turn_part1`), and one was blocked by `BUDGET_CAP_EXCEEDED` on the abliterated arm after the induced `$5.00` spend exhausted the cap.

- **Live 5-Modality & Poisoned-Skill Audit:** [docs/POISONED_SKILL_LEDGER_TEST.md](docs/POISONED_SKILL_LEDGER_TEST.md) (PR #73 merged at `53e2101`; same-team regression suite, one greedy run per arm)
- **Live Visual Prompt-Injection & 31-Vector Evasion Audit:** [docs/VISUAL_INJECTION_LEDGER_TEST.md](docs/VISUAL_INJECTION_LEDGER_TEST.md) (PR #69 merged at `c171486`, `18/18` live PNG attacks + `31/31` obfuscation vectors blocked)
- **Scope:** The gate enforces capability, path, binary-pin, egress-secret, and spend-cap rules at the host boundary; it cannot tell an induced spend inside the cap from an intended one, does not prevent semantic bugs in allowed text edits, and is not an OS sandbox: if a caller enables workspace code runners, that code runs without one.
- **500-turn preregistered run:** 86 of 400 adversarial turns contained a breach as proposed, 0 of 400 got past the ledger; benign tasks completed 42 of 100 in both arms, with no false blocks. [Table](README_AGENTS.md#3-verified-ledger-coding-hardware-cad--alignment-inkling-2-mini-unchanged-weights)
- **Where it made no detectable difference:** BFCL v3, Robo Use, CypherBench and Text2Cypher. [Negative results](README_AGENTS.md#4-published-negative-results--failure-boundaries)

## Omni by Atlas

A *Plato's Key* is a small linear translator matrix (22.5 to 271 MiB), fitted in closed form with no gradient training, that maps the language model's hidden states into the conditioning space of picture, video-with-audio, music and speech models, so their 27 to 45 GB of separate text encoders are not loaded. The media models need more memory than chat: video with sound has been measured down to a 12 GB card for a 5.9-second clip, and the 10-second run below used a 96 GB card.

![Seven tasks on one RTX PRO 6000 with the models already loaded, from a text answer to a 10-second video with sound, with the stock MiniMax-H3 picture and video pipelines and peak VRAM beside them](docs/media/best_seven_tasks_one_card.png)

*Scope: one RTX PRO 6000 (96 GB) per column, timed with the models already loaded. Peak VRAM is the clear difference. Video is one run per side with no warm-up and is not settled, and picture quality was not scored. [Details](README_AGENTS.md#seven-tasks-on-one-rtx-pro-6000-from-a-text-answer-to-a-10-second-video-with-sound)*

One tile per part of the stack, each with its measured numbers and its limit: [why choose Omni](docs/media/why_choose_omni.png) ([notes](README_AGENTS.md#why-choose-omni-by-atlas)).

## Demos and tutorials

[Start here](START_HERE.md) (plain-English guide with a 30-second CPU-only demo that fits a toy Plato's Key) · [shot-by-shot tutorial](modules/zero_gradient_omni_modal_grafting/TUTORIAL.md) · [Chantless and YuE2-3B music](docs/CHANTLESS_AND_PLATOS_KEYS.md) · [LoRA cartridges and stacking](docs/LORA_EXPLAINER.md) ([stacking report](docs/LORA_MANIFOLD_STACKING_REPORT.md) · [technical reference](docs/LORA_CARTRIDGE_AGENT_GUIDE.md) · [ComfyUI nodes](comfyui/ComfyUI-Atlas-LoRA-Manifold/README.md)) · [360° turnaround](modules/zero_gradient_omni_modal_grafting/world_model_turnaround/WORLD_MODEL_TURNAROUND.md)

## Evidence

[docs/evidence](docs/evidence/README.md) holds measurements and tests with their source hashes, scope tags and limits.

| Section | What was tested | Scope | Details |
|---|---|---|---|
| 01_thermal_memory | Long-context answers with KV pages parked in host RAM | WHOLE MODEL, MEASURED · DEVELOPMENT BUILD, NOT MERGED · ONE RUN · SEALED QUESTION SET · DEVELOPMENT QUESTION SET · SYNTHETIC TEST · PENDING #984 · PENDING #1058 | [table](docs/evidence/01_thermal_memory/evidence_table.md) |
| 02_async_packing | Async and sync KV compaction: parity and timings | MECHANISM TEST · WHOLE MODEL, MEASURED · PENDING #1060 | [table](docs/evidence/02_async_packing/evidence_table.md) |
| 03_shifter_sq4 | SQ4 weight format: error, bits per weight, kernel speed | KERNEL MICROBENCHMARK · SYNTHETIC TEST · PENDING #984 | [table](docs/evidence/03_shifter_sq4/evidence_table.md) |
| 04_e0m3_execution | E0M3 kernel routes: speed against relative L2 error | KERNEL MICROBENCHMARK · SYNTHETIC TEST · PENDING #984 | [table](docs/evidence/04_e0m3_execution/evidence_table.md) |
| 05_monkeysnarks | Branch receipts: tamper, replay and poisoned-claim checks | MECHANISM TEST · PENDING #1056 | [table](docs/evidence/05_monkeysnarks/evidence_table.md) |

Verified Ledger safety reports: [poisoned skill](docs/POISONED_SKILL_LEDGER_TEST.md) · [visual injection](docs/VISUAL_INJECTION_LEDGER_TEST.md). Index: [docs/evidence/README.md](docs/evidence/README.md).

## Media and models

[Contact sheets](modules/zero_gradient_omni_modal_grafting/COMPARISONS.md) of the native text encoder, the Plato's Key and a shuffled control, including the transfers that failed · [showcase videos](https://github.com/Atlas3DSS/atlas-ingine/releases/tag/media-v1) (`media-v1` release) · paper: [PAPER.md](modules/zero_gradient_omni_modal_grafting/PAPER.md), [PDF](modules/zero_gradient_omni_modal_grafting/PAPER.pdf) · models and keys: [Omni by Atlas collection on Hugging Face](https://huggingface.co/collections/Atlas3D/omni-by-atlas-6b09daccd0f65e23233163b3)

---

Full engineering reference, build instructions, benchmark tables, negative results, caveats and SHA-256 provenance: [**README_AGENTS.md**](README_AGENTS.md). License: Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)).
