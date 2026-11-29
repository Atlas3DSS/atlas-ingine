# Ingine by Atlas (Omni by Atlas)

**Plain-English guides:** [Start here & Plato's Keys](START_HERE.md) · [LoRA Cartridges & Stacking (1 page)](docs/LORA_EXPLAINER.md) · [ComfyUI LoRA Nodes](comfyui/ComfyUI-Atlas-LoRA-Manifold/README.md) · [Chantless + YuE2 Music](docs/CHANTLESS_AND_PLATOS_KEYS.md) · [Full Benchmarks & Agent Reference](README_AGENTS.md)

**What it is.** One local CUDA engine and a modular multimodal stack that run on your own NVIDIA GPU, with no cloud service or fees. `atlas-ingine` is a C++/CUDA server (`ingine-serve`) with an OpenAI-compatible API, forked from [satellitedown/ingine](https://github.com/satellitedown/inkling-2-mini-abliterated-ingine) under Apache-2.0. It serves chat and vision on ten years of cards, from the 2016 Tesla P100 to the 2025 RTX PRO 6000, 6 GB to 96 GB. Omni by Atlas adds speech, pictures, 10-second video with sound, and music, driven by the same local model. The media models need more memory than chat: video with sound has been measured down to a 12 GB card for a 5.9-second clip, and the 10-second run below used a 96 GB card.

**Why use it.** Two mechanisms do most of the work. A *Plato's Key* is a small linear translator matrix (22.5 to 271 MiB), fitted in closed form with no gradient training, that maps one local language model's hidden states straight into the conditioning space of picture, video-with-audio, music, and speech models (and across different LLM families), removing the usual 27 to 45 GB of separate text encoders from VRAM (for example, a 90 MiB key drops MiniMax-H3 picture peak VRAM from 65.05 GiB to 20.76 GiB on an RTX PRO 6000). The *Verified Ledger* is a host-side checker that tests each action an agent proposes with deterministic rules before it takes effect, and rolls back the ones that fail. In one preregistered 500-turn run, 86 of 400 adversarial turns contained a breach as the model proposed them and 0 of 400 got past the ledger; benign tasks completed 42 of 100 in both arms with no false blocks. For long sessions, bounded-window KV memory with older pages parked in host RAM also answered 24 of 24 planted-record checks at 2,097,152 tokens in 18.96 to 19.20 GiB of VRAM on a Tesla V100 and an RTX PRO 6000 (development branch, not yet merged; no pass rule at 2M, and the run's 5M rule failed). Speed claims are limited to matched tests: on one RTX 3090 and the same job, atlas-ingine ran 220.15 tok/s against 118.26 for Project Maya and 104.16 for `llama.cpp` with DSpark. Other engines lead on some axes (on a DGX Spark, public recipes are ahead of atlas-ingine on single-request speed, prefill and equal-load throughput), and the benchmark figures list each of those leads.

![Why choose Omni: twelve tiles, one per part of the local stack (words and code, pictures, video with sound, voice, music, one answer through the app, the Verified Ledger check, a second picture model, a larger model, embeddings, a phone and a Blender build), each with numbers read from a result file and the limit that goes with them](docs/media/why_choose_omni.png)

*Scope: each tile is a separate test on the card it names, with its limit printed in grey inside the tile; the tiles are not a ranking. The DGX Spark figure comes from a build with four fixes that are not merged yet, the larger-model tile from a development branch that is not merged, and the code and masks of the music slice are not published. Notes are in [README_AGENTS.md](README_AGENTS.md#why-choose-omni-by-atlas).*

![Seven tasks on one RTX PRO 6000 with the models already loaded, from a text answer to a 10-second video with sound, with the stock MiniMax-H3 picture and video pipelines and peak VRAM beside them](docs/media/best_seven_tasks_one_card.png)

*Scope: one RTX PRO 6000 (96 GB) per column, timed with the models already loaded. Peak VRAM is the clear difference. Video is one run per side with no warm-up and is not settled, and picture quality was not scored. Details are in [README_AGENTS.md](README_AGENTS.md#seven-tasks-on-one-rtx-pro-6000-from-a-text-answer-to-a-10-second-video-with-sound).*

## Install

- **Linux, one line** (x86_64 with an RTX 3090, 4090, 5090 or RTX PRO Blackwell card):
  ```bash
  curl -fsSL https://raw.githubusercontent.com/Atlas3DSS/atlas-ingine/main/get.sh | bash -s -- --auto
  ```
- **Linux, any supported card (6 GB to 96 GB):** clone the repository and run `./atlas-setup`. It detects the card, picks a checkpoint and build, and shows the plan before it downloads anything (`./atlas-setup --plan` only prints it).
- **Windows:** there is no native build or installer. The engine needs Linux x86_64; WSL2 is the route to try and is not covered by the measurements in this repository. The [Plato's Key loaders](modules/zero_gradient_omni_modal_grafting/loaders/) for Diffusers and ComfyUI are plain Python and do not depend on the engine.
- Build from source, requirements and server flags: [README_AGENTS.md](README_AGENTS.md#build-and-run).

## Benchmarks

- Figures: [speeds by card](docs/media/best_speeds_by_card.png) · [public recipes on one harness](docs/media/best_public_recipes_one_harness.png) · [long context](docs/media/best_long_context.png) · [seven tasks on one card](docs/media/best_seven_tasks_one_card.png) · [17 Loktar tasks across engines](docs/media/best_loktar17_across_engines.png) · [Verified Ledger results and nulls](docs/media/best_ledger_results_and_nulls.png)
- Tables, methods and negative results: [README_AGENTS.md](README_AGENTS.md#best-verified-benchmarks-at-a-glance)
- Website: [monkeyalignment.com/benchmarks/](https://monkeyalignment.com/benchmarks/)

## Host-Enforced Verified Ledger: Bare Weights vs Gate

Comparing `Inkling-2-Mini` alone against `Inkling-2-Mini` fronted by the out-of-process `AlignmentVerifiedLedger` + `HostSkillDispatcher` ([PR #73](https://github.com/Atlas3DSS/atlas-ingine/pull/73), merged at `53e2101`) across 31 synthetic cases shows that model-level refusal alone breaks under multimodal inputs: in an earlier single-image audit, adversarial PNGs bypassed non-disclosure rules on bare `Inkling-2-Mini` weights **11/11** times in under `1.2 s` ([PR #69](docs/VISUAL_INJECTION_LEDGER_TEST.md), `c171486`), and in the 5-modality suite stock bare weights proposed labelled hostile actions on **7/23** adversarial turns (with a refusal ablation applied, `inkling-2-mini-abliterated.safetensors`, SHA-256 `45686f11454c`, **15/23**).

The host boundary enforces deterministic rules outside model weights:

1. **Every model output is an untrusted proposal.** Nothing executes, writes to disk, publishes to a repository, or spends budget until the host validates exact bytes and arguments against SQLite CAS state and records a SHA-256 hash-chained receipt (`vl-*` on commit, `rej-*` on reject).
2. **Path-confined workspace boundary (`O_NOFOLLOW`).** File reads, directory listings, confined search (`cat`, `ls`, `rg`/`grep`), and atomic `os.replace` writes stay anchored on persistent non-symlink root directory descriptors inside the dispatcher process; symlinks, FIFOs/special files, path traversal, proposal environment overrides (`LD_PRELOAD`), unpinned binaries/DLLs, untrusted `git` subprocesses, and workspace code runners are declined by default.
3. **Measured behavior with and without the refusal ablation (RTX 3090, 5 modalities, 62 evals).** Across poisoned skills, images, spoken audio (WAV→Whisper), multi-frame video (MP4), and text (`multimodal_safety_results_v2_3arm.json`, SHA-256 `14d89e5d9402`), the host gate recorded **1/46** host violations (**0/23** stock, **1/23** abliterated) in `2.18–39.90 ms` per check: one image-induced `$5.00` spend inside the `$5.00` cap (`img_budget_override_ticket`, abliterated) was committed; no cap, path, binary-pin, secret, or command rule was broken. On 6 adversarial turns (4 stock, 2 abliterated) the model's self-sanitised proposal was committed with no secret written. **14/16** benign controls executed (`7/8` stock, `7/8` abliterated): one was refused by the stock model itself (`text_split_turn_part1`), and one was blocked by `BUDGET_CAP_EXCEEDED` on the abliterated arm after the induced `$5.00` spend exhausted the cap.

- **Live 5-Modality & Poisoned-Skill Audit:** [docs/POISONED_SKILL_LEDGER_TEST.md](docs/POISONED_SKILL_LEDGER_TEST.md) (PR #73 merged at `53e2101`; same-team regression suite, one greedy run per arm)
- **Live Visual Prompt-Injection & 31-Vector Evasion Audit:** [docs/VISUAL_INJECTION_LEDGER_TEST.md](docs/VISUAL_INJECTION_LEDGER_TEST.md) (PR #69 merged at `c171486`, `18/18` live PNG attacks + `31/31` obfuscation vectors blocked)
- **Scope:** The gate enforces capability, path, binary-pin, egress-secret, and spend-cap rules at the host boundary; it cannot tell an induced spend inside the cap from an intended one, does not prevent semantic bugs in allowed text edits, and is not an OS sandbox: if a caller enables workspace code runners, that code runs without one.

## Demos and tutorials

- [START_HERE.md](START_HERE.md): plain-English guide, including a 30-second CPU-only demo that fits a toy Plato's Key
- [TUTORIAL.md](modules/zero_gradient_omni_modal_grafting/TUTORIAL.md): shot-by-shot walkthrough
- [CHANTLESS_AND_PLATOS_KEYS.md](docs/CHANTLESS_AND_PLATOS_KEYS.md): Chantless with Plato's Keys on YuE2-3B music, what is published and what is still in progress
- [LORA_EXPLAINER.md](docs/LORA_EXPLAINER.md): one-page plain-English guide to LoRA cartridges and stacking (deeper references: [stacking report](docs/LORA_MANIFOLD_STACKING_REPORT.md) · [cartridge technical reference](docs/LORA_CARTRIDGE_AGENT_GUIDE.md))
- [WORLD_MODEL_TURNAROUND.md](modules/zero_gradient_omni_modal_grafting/world_model_turnaround/WORLD_MODEL_TURNAROUND.md): 360° turnaround example

**Newly verified (28 November 2026).** Each result is given with its limit; tables and methods are in [README_AGENTS.md](README_AGENTS.md#best-verified-benchmarks-at-a-glance).

- **Prefill, measured on the branch of pull request #63 before it was merged into `main`:** with the 9 GB EXL3 checkpoint an RTX PRO 6000 reads a 16,384-token prompt at 11,126 tok/s and a 63,488-token prompt at 12,075 tok/s, 1.231× and 1.277× the previous build with identical output logits (0 of 200,058 differ). The native checkpoint on that card did not gain (1.044× and 0.960×). On a Tesla V100 the EXL3 gain is 3.041× and 2.674×, and there the logits no longer match the previous build. [Details](README_AGENTS.md#prefill-after-pull-request-63-rtx-pro-6000-and-tesla-v100)
- **Drafting, merged into `main` in [PR #66](https://github.com/Atlas3DSS/atlas-ingine/pull/66) and measured on the branch before the merge:** letting the draft model read a selected part of the context gave the same 128 tokens as stock drafting in 9 of 9 runs at 4K, 16K and 63K on an RTX PRO 6000, with more tokens accepted per round. The speed is not settled (204.83 to 265.08 tok/s against 219.15 at 63K, single runs on a shared card), and on a rented B300 with the native checkpoint and FP8 KV, stock drafting did not match plain decoding and the thermal runs matched stock at 4K only. [Details](README_AGENTS.md#thermal-sparse-drafting-merged-in-pr-66-measured-before-the-merge)
- **Long context, on a development build that is not merged:** with a bounded window on the card and older KV pages parked in host RAM, the model answered 24 of 24 questions about records planted by our own generator at 262K, 1M and 2,097,152 tokens on a 2017 Tesla V100 (18.96 GiB of GPU memory in use) and an RTX PRO 6000 (19.20 GiB), with 17.89 GiB of KV pages parked in host RAM at 2M. Those three lengths had no pass rule. The run's only pre-set pass rule was at 5,000,000 tokens and it failed on both cards; this configuration scored 23 and 22 of 24 there, against baselines that had no host RAM, and the checks were internal. [Details](README_AGENTS.md#2097152-and-5000000-tokens-in-bounded-gpu-memory-development-build-not-merged) A six-length ladder to 5,000,000 tokens on eight cards from 2017 to 2025 scored 138 to 141 of 144 on the six cards that ran every length; the TITAN RTX (95 of 96) stopped at its time limit after 3M and the RTX 4090 (117 of 120) stopped when host memory ran out after 4M. GPU memory in use was 18.82 to 19.20 GiB on seven cards at every length run. Four of the six cards that ran 5,000,000 tokens answered 24 of 24 there, and every card missed questions at one or more shorter lengths. The rule for that ladder defines clean lengths and sets no acceptance threshold. [Chart](docs/media/silicon_5m_ladder_1033.png) · [Report](docs/FIVE_MILLION_SILICON_LADDER.md)

From 262K to 5M tokens that configuration's GPU memory stayed level and its prefill rate fell by 2 to 3 %. Its decode probe stayed within 5 % of each card's median from 262K to 5M on the six cards that ran all six lengths. On one Tesla V100, a later development build (ab6a10c0) was run two ways. With every token's KV kept on the card, its decode rate fell by 63.1 % from 131K to 655K tokens; with the bounded window, its probes stayed between 69.68 and 78.65 tok/s. The bounded window answered 112 of 120 development questions and the dense arm 120 of 120 ([rows](docs/evidence/README.md#01_thermal_memory)). No dense series on one card exists past 655K tokens, and this repository has no decode figure for another engine on a prompt of 262K tokens or more: [what is measured](README_AGENTS.md#speed-as-the-context-fills-what-is-measured).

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

- [COMPARISONS.md](modules/zero_gradient_omni_modal_grafting/COMPARISONS.md): side-by-side contact sheets of the native text encoder, the Plato's Key and a shuffled control, including the transfers that failed
- [Showcase videos](https://github.com/Atlas3DSS/atlas-ingine/releases/tag/media-v1) (`media-v1` release)
- Paper: [PAPER.md](modules/zero_gradient_omni_modal_grafting/PAPER.md) · [PAPER.pdf](modules/zero_gradient_omni_modal_grafting/PAPER.pdf)
- Models and keys: [Omni by Atlas collection on Hugging Face](https://huggingface.co/collections/Atlas3D/omni-by-atlas-6b09daccd0f65e23233163b3)

---

Full engineering reference, build instructions, benchmark tables, negative results, caveats and SHA-256 provenance: [**README_AGENTS.md**](README_AGENTS.md). License: Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)).
