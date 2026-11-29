# Ingine by Atlas (Omni by Atlas)

**What it is.** One local CUDA engine and a modular multimodal stack that run on your own NVIDIA GPU, with no cloud service or fees. `atlas-ingine` is a C++/CUDA server (`ingine-serve`) with an OpenAI-compatible API, forked from [satellitedown/ingine](https://github.com/satellitedown/inkling-2-mini-abliterated-ingine) under Apache-2.0. It serves chat and vision on ten years of cards, from the 2016 Tesla P100 to the 2025 RTX PRO 6000, 6 GB to 96 GB. Omni by Atlas adds speech, pictures, 10-second video with sound, and music, driven by the same local model. The media models need more memory than chat: video with sound has been measured down to a 12 GB card for a 5.9-second clip, and the 10-second run below used a 96 GB card.

**Why use it.** Two mechanisms do most of the work. A *Plato's Key* is a small matrix (22.5 to 271 MiB; 90 MiB for the MiniMax-H3 picture and video key), fitted in closed form with no training, that turns the language model's hidden states into the conditioning a picture or video model expects. The usual 27 to 45 GB text encoder is then not loaded, so on an RTX PRO 6000 the MiniMax-H3 picture peaked at 20.76 GiB of VRAM against 65.05 GiB for the stock pipeline. The *Verified Ledger* is a host-side checker that tests each action an agent proposes with deterministic rules before it takes effect, and rolls back the ones that fail. In one preregistered 500-turn run, 86 of 400 adversarial turns contained a breach as the model proposed them and 0 of 400 got past the ledger; benign tasks completed 42 of 100 in both arms with no false blocks. Speed claims are limited to matched tests: on one RTX 3090 and the same job, atlas-ingine ran 220.15 tok/s against 118.26 for Project Maya and 104.16 for `llama.cpp` with DSpark. Other engines lead on some axes (on a DGX Spark, public recipes are ahead of atlas-ingine on single-request speed, prefill and equal-load throughput), and the benchmark figures list each of those leads.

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

## Demos and tutorials

- [START_HERE.md](START_HERE.md): plain-English guide, including a 30-second CPU-only demo that fits a toy Plato's Key
- [TUTORIAL.md](modules/zero_gradient_omni_modal_grafting/TUTORIAL.md): shot-by-shot walkthrough
- [CHANTLESS_AND_PLATOS_KEYS.md](docs/CHANTLESS_AND_PLATOS_KEYS.md): Chantless with Plato's Keys on YuE2-3B music, what is published and what is still in progress
- [LORA_EXPLAINER.md](docs/LORA_EXPLAINER.md): one-page plain-English guide to LoRA cartridges and stacking (deeper references: [stacking report](docs/LORA_MANIFOLD_STACKING_REPORT.md) · [cartridge technical reference](docs/LORA_CARTRIDGE_AGENT_GUIDE.md))
- [WORLD_MODEL_TURNAROUND.md](modules/zero_gradient_omni_modal_grafting/world_model_turnaround/WORLD_MODEL_TURNAROUND.md): 360° turnaround example

## Media and models

- [COMPARISONS.md](modules/zero_gradient_omni_modal_grafting/COMPARISONS.md): side-by-side contact sheets of the native text encoder, the Plato's Key and a shuffled control, including the transfers that failed
- [Showcase videos](https://github.com/Atlas3DSS/atlas-ingine/releases/tag/media-v1) (`media-v1` release)
- Paper: [PAPER.md](modules/zero_gradient_omni_modal_grafting/PAPER.md) · [PAPER.pdf](modules/zero_gradient_omni_modal_grafting/PAPER.pdf)
- Models and keys: [Omni by Atlas collection on Hugging Face](https://huggingface.co/collections/Atlas3D/omni-by-atlas-6b09daccd0f65e23233163b3)

---

Full engineering reference, build instructions, benchmark tables, negative results, caveats and SHA-256 provenance: [**README_AGENTS.md**](README_AGENTS.md). License: Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)).
