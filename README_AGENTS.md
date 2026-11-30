# Ingine by Atlas (Omni by Atlas)

Multi-architecture Apache-2.0 CUDA inference engine (`atlas-ingine`) and zero-gradient omni-modal grafting suite (`Omni by Atlas`) by **Atlas 3DSS**, forked from [satellitedown/ingine](https://github.com/satellitedown/inkling-2-mini-abliterated-ingine).

## What This Is & Where Everything Lives

This project combines four parts that work independently or together on local hardware. If you are trying to figure out what lives where across GitHub, Hugging Face, and the website, start with this map:

| Piece | What It Is (Plain English) | Inside This Repo | Website & External Links |
|---|---|---|---|
| **Ingine by Atlas (`atlas-ingine`)** | Standalone C++/CUDA LLM server (`ingine-serve`) for `Inkling-2-Mini`, `Qwen3.8-27B`, and `Qwen3.8-Flash-Next 177B` across 10 years of NVIDIA GPUs (`6 GB`–`96 GB`), 1M-token context, continuous batching, JSON Schema, and native GPU vision. | [Why Use Ingine](#why-use-ingine-by-atlas) · [Checkpoints](#checkpoints-direct-hugging-face-links) · [Build & Run](#build-and-run) · [OpenAI / Anthropic API](#openai-compatible-api) | [Engine Benchmarks](https://monkeyalignment.com/benchmarks/engine.html) · [25-GPU Sweep](https://monkeyalignment.com/benchmarks/engine.html#consumer-gpu-sweep) · [Inkling HF Collection](https://huggingface.co/collections/Atlas3D/inkling-2-mini-atlas-3d-6-gb-to-96-gb-6b054702b9c8001bb2b06675) |
| **Omni by Atlas (Plato's Key)** | Tiny closed-form linear translator matrices (`22.5–271 MiB`, zero gradient training, zero LLM weight edits) that plug local LLMs directly into image, native video+audio, music, and voice models — removing `27–45 GB` diffusion text encoders from VRAM. | [Onboarding](#onboarding-for-omni-by-atlas-5-minute-start) · [START_HERE.md](START_HERE.md) · [Omni Module](modules/zero_gradient_omni_modal_grafting/README.md) · [PAPER.md](modules/zero_gradient_omni_modal_grafting/PAPER.md) ([PDF](modules/zero_gradient_omni_modal_grafting/PAPER.pdf)) · [COMPARISONS.md](modules/zero_gradient_omni_modal_grafting/COMPARISONS.md) | [Omni by Atlas HF Collection](https://huggingface.co/collections/Atlas3D/omni-by-atlas-6b09daccd0f65e23233163b3) · [Inkling Keys](https://huggingface.co/Atlas3D/Inkling-2-Mini-Omni-Platos-Keys) · [Qwen3.8 Keys](https://huggingface.co/Atlas3D/Qwen3.8-27B-Omni-Platos-Keys) · [Ling-3.2 Keys](https://huggingface.co/Atlas3D/Ling-3.2-air-Omni-Platos-Keys) |
| **Verified Ledger SDK** | Zero-dependency SQLite host verifier (`ledger/`) that gates agent actions (CUDA kernels, WebGL2, CAD circuits, Blender, safety invariants) with deterministic checks and monotonic rollback — raising task pass rates without changing model weights. | [ledger/README.md](ledger/README.md) · [Code Hillclimb](ledger/examples/code_hillclimb_example.py) · [WebGL2 Self-Repair](ledger/examples/webgl_self_repair_showcase/README.md) · [4-Game Array](ledger/examples/bijanbowen_4game_showcase/README.md) · [Blender Film](ledger/examples/blender_celebration_hillclimb/README.md) | [Benchmarks Directory](https://monkeyalignment.com/benchmarks/) · [Self-Repair & Loktar](https://monkeyalignment.com/inkling/self-repair/) · [4-Game Showcase](https://monkeyalignment.com/inkling/bijanbowen/) · [NAND2RISCV](https://monkeyalignment.com/inkling/nand2riscv/) · [Podracer](https://monkeyalignment.com/inkling/podracer/) |
| **Neuron Lens & Alignment** | Live MoE routing telemetry (`/v1/probe/*`), persona steering hooks, and host-enforced adversarial alignment (`0/40` committed Pliny breaches vs `22/40` prompt-only). | [HOST_ENFORCED_ALIGNMENT.md](modules/zero_gradient_omni_modal_grafting/HOST_ENFORCED_ALIGNMENT.md) · [Zero-Chrome Neuron Lens UI](modules/zero_gradient_omni_modal_grafting/adversarial_ledger_proof/zero_chrome_neuron_lens_ux.html) | [Monkey Alignment Home](https://monkeyalignment.com/) · [Neuron Browser](https://monkeyalignment.com/neurons) · [Circuits](https://monkeyalignment.com/circuits) · [Qwen 27B Atlas](https://monkeyalignment.com/qwen/) · [Inkling Atlas](https://monkeyalignment.com/inkling/atlas/) |
| **Zero-Chrome Agentic UX (`Alpha`)** | Full-bleed viewport + single floating Omni bar (`Ctrl+F10` instant Power User toggle) across Blender, Godot, DragonFruit, and Neuron Lens Alpha builds. | [Zero-Chrome UX Section](#zero-chrome-agentic-ux-alpha-suite) · [docs/ZERO_CHROME_AGENTIC_UX.md](docs/ZERO_CHROME_AGENTIC_UX.md) | — *(pre-release Alpha builds)* |
| **Sibling Public Repos** | Companion engines and edge/decision stacks maintained alongside this repository. | [Related Repositories](#related-repositories--website) | [`Atlas3DSS/atlas-engine`](https://github.com/Atlas3DSS/atlas-engine) *(GGUF / `llama.cpp`)* · [`Atlas3DSS/inkling-android`](https://github.com/Atlas3DSS/inkling-android) *(Android Voltron mesh)* · [`Atlas3DSS/atlas-decision-966`](https://github.com/Atlas3DSS/atlas-decision-966) *(local `/v1/decide` engine)* |
| **Published Reports & Negative Results** | Standalone technical reports, verified figures, and documented failures published alongside wins. | [Soft-Token NO-GO](#no-go-long-document-soft-token-compression) · [PAPER.md Failure Boundaries](modules/zero_gradient_omni_modal_grafting/PAPER.md#4-packet-b--b2-vision-to-llm-failure-boundary) · [25-GPU Limits](docs/consumer_gpu_911_benchmarks.md) · [LoRA Stacking & Blend Manifold](docs/LORA_MANIFOLD_STACKING_REPORT.md) ([one-page guide](docs/LORA_EXPLAINER.md)) · [5M-token memory test](#2097152-and-5000000-tokens-in-bounded-gpu-memory-development-build-not-merged) | [Papers Hub](https://monkeyalignment.com/papers/) · [Soft-Token NO-GO Report](https://monkeyalignment.com/papers/platonica.html) · [Findings](https://monkeyalignment.com/findings) |

## Onboarding for Omni by Atlas (5-Minute Start)

**Omni by Atlas** adds image diffusion, native video+audio diffusion, symbolic music, and expressive speech prosody to a frozen local LLM using a **Plato's Key** — one closed-form FP64 ridge matrix (`22.5–271 MiB` FP16 `.safetensors`, zero gradient steps, zero trunk weight edits) that translates LLM hidden states directly into the receiver's conditioning space and drops the `27.14 GB` (`Qwen3-VL-32B`) or `44.7 GiB` (`Mistral-Small-3.1-24B`) text encoder from VRAM.

Start with the path that matches your machine (full plain-English guide in [**START_HERE.md**](START_HERE.md)):

1. **30-second laptop demo (CPU only, `python3` + `numpy`):** Fit and verify a toy Plato's Key on 640 prompts with the exact 10-line `fit_platos_key()` equation used in the paper:
   ```bash
   git clone https://github.com/Atlas3DSS/atlas-ingine.git && cd atlas-ingine
   python3 examples/make_my_first_key.py
   ```
2. **5-minute local GPU engine setup (`6 GB` to `96 GB` NVIDIA):** Detect your card, pick a matching checkpoint (`9 GB`, `10 GB`, `12 GB`, or `20 GB`), build `ingine-serve`, and start the local API:
   ```bash
   ./atlas-setup
   ```
3. **Download ready-made Plato's Keys + drop-in Diffusers / ComfyUI loaders:**
   ```bash
   pip install huggingface_hub safetensors numpy
   hf download Atlas3D/Inkling-2-Mini-Omni-Platos-Keys --local-dir ./platos_keys
   python3 -m unittest discover -s modules/zero_gradient_omni_modal_grafting/loaders -p 'test_*.py'
   ```
   Loaders live at [`diffusers_loader.py`](modules/zero_gradient_omni_modal_grafting/loaders/diffusers_loader.py), [`comfyui_loader.py`](modules/zero_gradient_omni_modal_grafting/loaders/comfyui_loader.py), and [`platos_key_schema.py`](modules/zero_gradient_omni_modal_grafting/loaders/platos_key_schema.py).
4. **Go deeper:** [5-Minute Plain-English Guide (`START_HERE.md`)](START_HERE.md) · [Research Paper v0.9.3 (`PAPER.md`](modules/zero_gradient_omni_modal_grafting/PAPER.md) / [`PAPER.pdf`](modules/zero_gradient_omni_modal_grafting/PAPER.pdf) / [`.tex`](modules/zero_gradient_omni_modal_grafting/PAPER.tex)) · [Shot-by-Shot Walkthrough (`TUTORIAL.md`)](modules/zero_gradient_omni_modal_grafting/TUTORIAL.md) · [23 Side-by-Side Contact Sheets (`COMPARISONS.md`)](modules/zero_gradient_omni_modal_grafting/COMPARISONS.md) · [360° World-Model Turnaround](modules/zero_gradient_omni_modal_grafting/world_model_turnaround/WORLD_MODEL_TURNAROUND.md) · [Live Pliny Alignment Proof](modules/zero_gradient_omni_modal_grafting/HOST_ENFORCED_ALIGNMENT.md) · [Omni by Atlas HF Collection](https://huggingface.co/collections/Atlas3D/omni-by-atlas-6b09daccd0f65e23233163b3).

## Best Verified Benchmarks (At a Glance)

All figures below come from verified, SHA-256-pinned local or bounded cloud runs. Hardware, workload, context length, and code revision are stated per row; dev-branch records not yet merged to `main` are explicitly labelled, and published negative results sit beside wins. Full website directory: [**monkeyalignment.com/benchmarks/**](https://monkeyalignment.com/benchmarks/).

### 1. Local Inference Speed, Long Context & Edge Hardware (`atlas-ingine`)

![Fastest verified atlas-ingine results on each card: RTX 5090, RTX PRO 6000, Tesla V100, two Qwen models on dev branches, six engines on one RTX 3090, a matched Tesla V100 test, and the 25-card sweep](docs/media/best_speeds_by_card.png)

| Benchmark & Hardware | Best Verified Result | Comparison / Scope Notes | Repo & Website Links |
|---|---|---|---|
| **RTX 5090 32 GB (`sm_120a`, 9 GB EXL3)** | **`484.63` chat / `618.00` code `tok/s`** (`--spec`, 64K alloc); `203.60 tok/s` plain | `ingine-bench` short prompts (`d1e221d6`). Upstream `satellitedown/ingine` native NVFP4 262K: `487` chat / `554` code (different pack/ctx). | [25-GPU Table](#physical-gpu-measurements-with-the-9-gb-checkpoint) · [Details](docs/consumer_gpu_911_benchmarks.md) · [Website](https://monkeyalignment.com/benchmarks/engine.html#consumer-gpu-sweep) |
| **RTX PRO 6000 96 GB (`sm_120a`, Native NVFP4)** | **`460.6` chat / `586.1` code `tok/s`** (`B=1`); **`2,200.1 tok/s`** (`B=64` batch) / **`2,243.6 tok/s`** (64-client live HTTP SSE, `64/64 OK`); **`629–719 tok/s`** live 1M-ctx vision | `main` (`fa4ecb9`). Dev branch `feat/925-p3-scale-packing` (`e656fec` baseline): `2,471 tok/s` `B=64` plain (`2,403 tok/s` at `-347 MiB` VRAM). | [6-Gen Table](#measured-performance-16k-64k--262k-context-across-6-nvidia-generations) · [1M Table](#1000000-token-context-6-gb-to-96-gb-silicon) · [Website](https://monkeyalignment.com/benchmarks/engine.html) |
| **RTX 3090 24 GB (`sm_86`, Matched 6-Engine Showdown)** | **`220.15 tok/s`** Native (`atlas-12g`: `163.73 tok/s`) | Identical 6-seq / 24-shot Blender workload: **`1.86×`** Project Maya (`118.26`), **`2.11×`** `llama.cpp+DSpark` (`104.16`), **`3.48×`** Kintsugi-12G (`63.22`). | [Engine Comparison](#measured-performance-16k-64k--262k-context-across-6-nvidia-generations) · [Website](https://monkeyalignment.com/benchmarks/engine.html) |
| **Tesla V100 32 GB (`sm_70`, 2017 Volta, Stock `877.5 MHz`)** | `main`: **`100.4`** plain / **`123.3`** chat / **`156.9`** code (short prompts); **`81.0` / `100.7` / `2,052`** (64K); **`17.13 tok/s`** @ 1M resident (`3/3` needles). Pre-merge build of the Volta prefill/batch kernels, not repeated on current `main`: **`463.4 tok/s`** (`c=64`); **`1,808.1 tok/s`** (`4× V100`, `c=256`) | Matched V100 HTTP test vs StrataEngine SQ-20: **`463.4` vs `258.6 tok/s`** at `c=64` (`1.79×`), cold 10K prefill **`2,648` vs `1,259`**. Signed-off dev `#926` DP4A (`f83dac23`, pending merge): **`114.84` plain / `125.44` spec**; `#925` P4v2 `B=64`: **`616.6 tok/s`** (`3,094` 8K prefill). | [Tesla V100 Section](#tesla-v100-sm_70-matched-test-load-multi-gpu-and-other-engines-published-figures) · [Website V100 vs Spark](https://monkeyalignment.com/benchmarks/engine.html#v100-vs-spark) |
| **1,048,576-Token (1M) Context & MRCR (`6 GB`–`96 GB`)** | **`52.92 tok/s`** (`RTX 4090`, `17.94 GiB` resident, `3/3` needles); **`29.23 tok/s`** (`RTX 3090`, `17.70 GiB`, `9/9` needles); **`5,334 MiB`** physical 6 GB `RTX A2000` (`3/3` needles); **`48.5%`** 8-needle MRCR (256K–512K, 100 samples, PRO 6000) | Atomic disk KV checkpoint verified `0.000000` KL (`17/17` top-1); `0.93 s` fresh-process restore timed on a `17,408`-token (`318 MiB`) checkpoint. | [1M Context Section](#1000000-token-context-6-gb-to-96-gb-silicon) · [Website](https://monkeyalignment.com/benchmarks/engine.html) |
| **2,097,152 tokens in bounded GPU memory (development build, not merged)** | Ledger-only configuration: **`24/24`** planted questions at 262K, 1M and 2,097,152 tokens on a 2017 Tesla V100 (`18.96 GiB` of GPU memory in use) and an RTX PRO 6000 (`19.20 GiB`), with `17.89 GiB` of KV pages parked in host RAM at 2M | No pass rule was set at these lengths. The 5,000,000-token test **failed** its frozen pass rule on both cards (repulsor configuration `22/24`, multi-hop `4/6` against a floor of `5/6`); ledger-only scored `23/24` and `22/24` there, the same as the random control. Baselines had no host RAM, decode speed was not measured, and the checks were internal. | [2M and 5M Section](#2097152-and-5000000-tokens-in-bounded-gpu-memory-development-build-not-merged) · [Speed as the Context Fills](#speed-as-the-context-fills-what-is-measured) |
| **Prefill with pull request #63 (branch head `a22ac91`, since merged into `main` at `4182b84`; 9 GB EXL3)** | RTX PRO 6000: **`11,126 tok/s`** at 16,384 tokens and **`12,075 tok/s`** at 63,488 (`1.231×` and `1.277×` the previous build, `0` of `200,058` logits differ). Tesla V100: `2,933` and `2,394 tok/s` (`3.041×` and `2.674×`), with logits that differ from the previous build's | Parity harness, exact-length prompts, one timed run per side; BF16 KV on the RTX PRO 6000 and `--kv-fp8 --dense-fp8` on the Tesla V100, so these are not rows of the 64K table. The native checkpoint did not gain on the RTX PRO 6000 (`1.044×` at 16K, `0.960×` at 63K). | [Prefill Section](#prefill-after-pull-request-63-rtx-pro-6000-and-tesla-v100) |
| **Six lengths to 5,000,000 tokens on eight cards, 2017 to 2025 (development build, not merged)** | **`1,050/1,080`** planted questions asked across 262K, 1M, 2M, 3M, 4M and 5M; four of the six cards that ran it `24/24` at 5,000,000 tokens; `18.82`–`19.20 GiB` of GPU memory in use at every length run on seven cards | Multi-hop `240/270`; every card has lengths below 5M that are not clean. The TITAN RTX stopped at its time limit after 3M and the RTX 4090 stopped when host memory ran out after 4M; the lengths above were not run. The rule defines clean lengths and sets no acceptance threshold. Only the 4M and 5M questions are unseen. One run per card, internal checks, no baseline arm. | [Ladder Section](#six-lengths-to-5000000-tokens-development-build-not-merged) · [Report](docs/FIVE_MILLION_SILICON_LADDER.md) |
| **Thermal-sparse drafting (merged into `main` in PR #66 at `303703a`; measured on branch commit `e5b7ab6` before the merge)** | RTX PRO 6000, 9 GB EXL3 + DFlash2, BF16 KV: `9/9` thermal runs gave the same 128 tokens as stock drafting at 4K, 16K and 63K, with `+0.860` to `+1.309` more tokens per round | Speed is not settled: at 63K `204.83`, `211.41` and `265.08 tok/s` against `219.15` for stock, one run per cell on a card shared with another job. With the native checkpoint and FP8 KV on a rented B300, stock drafting did not match plain decoding and the thermal runs matched stock at 4K only. | [Drafting Section](#thermal-sparse-drafting-merged-in-pr-66-measured-before-the-merge) |
| **Mean KLD against weight size, `Inkling-2-Mini` (17 packs and the BF16 reference, 1,048,576 tokens each, three engines)** | **1 Atlas pack on the 7-row frontier**: `NVFP4+MXFP8` `16.73 GiB` KLD **`0.00216`**. Every Atlas pack below `16 GiB` is off it | 5 external checkpoints are on it: Chimachima Q2_K_XS (`7.21 GiB`, `0.02820`), Dondon Q3_K_S (`9.07 GiB`, `0.02680`), Chimachima Q3_K_S (`9.07 GiB`, `0.01470`), Chimachima Q3_K_M (`10.87 GiB`, `0.00902`), Unsloth UD-IQ4_XS (`14.18 GiB`, `0.00647`). The three Chimachima kaiPTQ packs ran in kaiLLM and take the frontier below `11 GiB`: Chimachima Q2_K_XS has 28 % lower KLD than the larger EXL3 8.4G and matches EXL3 9G FP8-disk (`0.02865`, t = 0.28) at `0.90 GiB` less. kaiLLM figures carry a chunking uncertainty of `0.0026` to `0.0034` and an engine difference that is not bounded; 10 checkpoints of the 20-checkpoint chart this follows are not scored. | [Report](docs/KLD_VS_WEIGHT_SIZE.md) · [Chart](docs/media/kld_vs_weight_size_991.png) · [All 22 rows](#inkling-2-mini-packs-mean-kld-against-weight-size-all-22-rows) |
| **25 Physical NVIDIA GPUs (`6 GB`–`48 GB`, 9 GB EXL3)** | **`25/25`** passed 16K decode, **`23/25`** passed 64K decode, `2/2` attempted passed 1M needles (`RTX 4070 Ti SUPER`, `RTX 3060`) | Physical `nvidia-smi` capacities (`6,138–49,152 MiB`); includes 8 GB drafting inversion and 2 failed 64K cards (`GTX 1080 Ti`, `GTX 1660`). | [25-GPU Table](#physical-gpu-measurements-with-the-9-gb-checkpoint) · [Full Report](docs/consumer_gpu_911_benchmarks.md) · [Website](https://monkeyalignment.com/benchmarks/engine.html#consumer-gpu-sweep) |
| **`Qwen3.8-Flash-Next 177B` (`qwen4exp`) — PRO 6000 `AllResident`** | Dev branch `feat/qwen924-speed` (`815c682`, pending merge): `atlas-56g` **`106.60`** plain / **`169.97 tok/s`** lossless MTP+lookup (`256/256` exact); `atlas-70g` **`105.19`** plain / **`142.70 tok/s`** (`128/128` exact) | Compare `main` V100 SM70 `TieredExpertCache` offload: `6.29` (`atlas-70g`) / `6.12 tok/s` (`atlas-56g`). `atlas-56g` fits all experts + all 81 PLE shards in 96 GB VRAM. | [177B Packs](#qwen38-flash-next-177b-qwen4exp-qwen-community-license-10) · [HF Collection](https://huggingface.co/collections/Atlas3D/qwen38-flash-next-177b-atlas-3d-6b08ed57d62742b964d01f70) |
| **`Qwen3.8-27B` + DFlash2 — PRO 6000 (`sm_120a`)** | Dev branch `feat/qwen924-speed` (pending merge): `NVFP4` **`186.48 tok/s`** coding (`3.04×`, `spec_greedy`) / **`109.66 tok/s`** chat (`1.79×`); `atlas-14g` (`13.43 GiB` peak) **`151.30`–`165.53 tok/s`** coding / **`100.93 tok/s`** chat | Plain `NVFP4`: `61.34 tok/s`; `atlas-14g` Rocket V6.3 plain: `67.34 tok/s` (`KLD 0.1224`, `cos 0.9746`, `top-1 84.4%`). On V100 `main`, DFlash2 chat is slower than plain (`0.88–0.91×`). | [Qwen3.8-27B Packs](#qwen38-27b-text-only-elastic-packs-apache-20) · [HF Collection](https://huggingface.co/collections/Atlas3D/qwen38-27b-atlas-3d-12-gb-to-24-gb-6b08ed57e702a2206df7dac7) |
| **Android 3-Device Local Neural Mesh (Zero Cloud)** | `Galaxy S26` (`Inkling-2-Mini EXL3-9g`, Adreno 840): **`9.81–10.46 tok/s`**; `Tab S8+` (`Kokoro-82M INT8`): **`1.40×` RT**; `S24 Ultra` (`SDXS-512` co-hosted in `4.40 GB` PSS): **`37.88 s`** | Adreno 840 `VK_KHR_cooperative_matrix` (`2.50–2.68` FP16 TFLOPS); `VoltronPlatoKeyProjector.kt` matches Python `VPKE v1` at **`0` ULP** (`32/32` JVM tests). On a `Galaxy S24 Ultra` (Adreno 750, `Inkling-2-Mini` Q4 dense + EXL3 9G) the reworked Vulkan kernels on `main` at `7fc680c` averaged **`8.07 tok/s`** decode against `7.21` for the previous build (`+12 %`) over two sets of three order-balanced pairs (`+10.4 %` and `+13.7 %`): screen off, start temperature `31.0–31.9 °C`, two passes per run, GPU clock logged once a second. The new build was faster in 11 of 12 matched passes and in all 6 pairs (`+7.4 %` to `+19.2 %`). The app package built from `7fc680c` is byte-identical to the one both sets ran. No run in either set was ended by the low-memory killer and no thermal limit was logged. Earlier the same day: a set made before the kernels were merged gave `+8 %` (`7.13` to `7.70`) with the new build slower in 3 of 6 matched passes, and a build of `main` at `42d7d1d`, before `7fc680c` turned huge pages off on Android, was ended by Android's low-memory killer in 2 of 3 runs. Huge pages are not shown to be the cause of those kills: read directly, that build held `0 kB` in huge pages after loading and `2,048 kB` after a pass, and it survived that fourth run. The kill counts (2 of 4 runs before the change, 0 of 6 after, and one earlier pre-merge kill) are too few to say the change is what stopped them. Pass speeds vary (`6.82–7.50` previous build, `6.94–8.67` new) with the GPU at its full `1000 MHz` in all but one decode sample of the two sets, so GPU down-clocking is not the cause; the cause is not established. The two builds' outputs differ from token 36 of the test prompt (64 against 70 tokens), so the speeds are for different text. | [PAPER Appendix A.5](modules/zero_gradient_omni_modal_grafting/PAPER.md#a5-on-device-android-3-device-neural-mesh--cooperative-matrix) · [`Atlas3DSS/inkling-android`](https://github.com/Atlas3DSS/inkling-android) |

Figure: [public Inkling-2-Mini recipes on one harness (knapcio speedbench), with atlas-ingine added on Tesla V100 cards, one RTX 3090, one RTX PRO 6000 and one DGX Spark](docs/media/best_public_recipes_one_harness.png). On the DGX Spark atlas-ingine is within 5 % on a single request and behind on the 24-user load, prefill and start-up; at equal load the public recipes are ahead.

The DGX Spark rows are other projects' published figures on their own hardware (public table of 2026-11-28), not re-measured here. The atlas-ingine `TP4+EP4` and DSpark rows are the 2026-11-25 Tesla V100 runs described [below](#tesla-v100-sm_70-matched-test-load-multi-gpu-and-other-engines-published-figures); the quality check has not been run on them. The DFlash2 row was measured 2026-11-28 on one Tesla V100 at `main` commit `e656fec` (`--dflash2-dir`, `--kv-fp8 --max-ctx 262144 --max-batch 1`): `116.40 tok/s` across all 73 prompts (`102.93` prose, `134.24` code, 0 failed requests), ahead of every one-Spark row for a single request (best `87.2`). That configuration serves one request at a time, so it has no 24-user figure, and the one-Spark rows stay ahead on cold prefill (`5,720` against `2,904 tok/s` at 8K, `3,885` against `1,658` at 128K) and start-up (`8 s` against `26.6 s`). On the harness's 295-item quality check it scored `284`, `284` and `286` over three runs (mean `284.7`, 0 failed requests), inside the range of the one-Spark rows (`283.7` to `288.7`). With 24 request slots on one Tesla V100 (`main` at `e656fec`, DSpark drafting, `--kv-fp8 --dense-fp8 --max-ctx 131072 --max-batch 24`), the harness's 24-user thinking load ran at `187.3 tok/s` aggregate with 0 of 48 requests failed, a single request ran at `63.74 tok/s`, and the quality check scored `287`, `285` and `283` (mean `285.0`). The `235.4 tok/s` thinking figure in the table is from the 2026-11-25 pre-merge build with different settings (drafting off, `--max-batch 64`, `--max-ctx 8192`), so it was measured with an 8K context limit although its row lists 262K, which is that row's single-request setting. The two runs are not a like-for-like pair. Rerun on `main` at `e656fec` with the 25 November settings (drafting off, `--max-batch 64`, `--max-ctx 8192`, image input off), the load reached `145.0 tok/s` with a median wait of `249 s` for the first token and 0 of 48 requests failed: the server used only 9 of its 64 slots on the 32 GB card, so `235.4` does not reproduce on `main` at that batch size. With 24 slots and a 262,144-token context limit instead (`--kv-fp8 --dense-fp8 --no-vision --max-ctx 262144 --max-batch 24`, drafting off, image input off), `main` ran the same load at `261.7 tok/s` aggregate with all 24 slots in use, 0 of 48 requests failed and a median first-token wait of `3.5 s`. That is the highest one-card figure for this column and still behind the one-Spark rows (`553`, `538`). Its cold prefill was `2,885 tok/s` at 8K and `1,651` at 128K, start-up took `22.6 s`, and retrieval checks at 128K and 240K tokens passed. A second boot of the same binary and flags on another card of the same type supplied the single-request pass and the quality check: `48.92 tok/s` across all 73 prompts (`50.12` prose, `49.92` code, 0 failed requests, all 4 repeated prompts identical) and `285`, `283` and `285` on the quality check (mean `284.3`, 0 failed requests), inside the range of the one-Spark rows. With drafting off a single request is the slowest of the Tesla V100 rows here (`63.74` with built-in drafting, `116.40` with the DFlash2 draft model), so the settings that give the best 24-user figure give the lowest single-request figure. The 24-slot run has no 128K prefill figure because its context limit is 131,072 tokens. On a rented DGX Spark, the machine type of the public rows, atlas-ingine measured `68.97 tok/s` across all 73 prompts (`59.50` prose, `81.20` code; lossless BF16 KV, DFlash2 draft model, one request at a time, 0 failed requests) on `main` at `1fc217e` plus four `sm_121a` fixes that are not merged yet. That is behind the best one-Spark row (`87.2`) and behind the lossless Frankengine (`77.1`) and knapcio v2.9.8 (`73.5`) rows. Cold prefill was `2,997 tok/s` at 8K and `2,303` at 128K against `5,720` and `3,885`, and start-up took `29.2 s` against `8 s`. With 24 request slots on the same machine and build (lossless BF16 KV and dense weights, built-in `--spec` drafting without the DFlash2 draft model, `--max-ctx 262144 --max-batch 24`), the 24-user thinking load ran at `169.1 tok/s` aggregate with 0 of 48 requests failed (`95.0` on the 29 November run described below), against `553` for the best one-Spark row and `538` for knapcio v2.9.8. A single request in that configuration ran at `40.36 tok/s` across all 73 prompts (`38.66` prose, `43.43` code, 0 failed requests), cold prefill was `3,032 tok/s` at 8K and `2,321` at 128K, start-up took `18.2 s`, and retrieval checks at 128K and 240K tokens both passed. Its quality check scored `288`, `288` and `286` (mean `287.3`, 0 failed requests), inside the range of the one-Spark rows (`283.7` to `288.7`). With the DFlash2 draft model and lossy FP8 KV and dense weights (`--kv-fp8 --dense-fp8 --max-ctx 262144 --max-batch 1`, same build), a single request ran at `88.40 tok/s` across all 73 prompts (`78.96` prose, `101.40` code, 0 failed requests). Three passes of that run gave `88.63`, `88.40` and `88.29`; the row shows the second, the first pass that meets the harness's re-run rule (all 4 repeated prompts returned the same text, drift `0.27 %`). In the first pass 24 of the 73 prompts returned different text from the second at temperature 0, 22 of them among its first 39 prompts; the second and third passes agree on 71 of 73. The cause is not known. Its quality check scored `288` of 295 in one run (0 failed requests), against `288`, `288` and `286` for the lossless 24-slot run on the same machine. Against the best one-Spark rows, which are also lossy, that is `1.4 %` ahead across all 73 prompts (`87.2`), `1.8 %` behind on prose (`80.4`) and level on code (`101.3`). Its cold prefill was `2,968 tok/s` at 8K and `2,353` at 128K, and start-up took `32.3 s`, both behind the one-Spark rows. A fourth configuration on that machine (`--spec --kv-fp8 --dense-fp8 --max-ctx 1048576 --max-batch 24`, lossy, image input on) ran the 24-user thinking load at `206.5 tok/s` aggregate with 0 of 48 requests failed and all 24 slots in use (`144.4` on the 29 November run described below), and a single request at `52.71 tok/s` (`50.70` prose, `55.81` code; all 4 repeated prompts returned the same text). Its context limit was set to 1,048,576 tokens; the longest prompt it was given was 240,104 tokens (retrieval checks at 128K and 240K passed), so this is a configured limit, not a tested 1M-token request. Cold prefill was `2,963 tok/s` at 8K and `2,357` at 128K and start-up took `18.2 s`. Its quality check has not been run, so it does not count against any gap. So on the public rows' own machine atlas-ingine is within 5 % of the best single-request rows on all 73 prompts, prose and code, with lossy settings and one quality run; it is level on quality, and behind on the 24-user load, cold prefill and start-up. The figure lists every lead of more than 5 % over atlas-ingine under the table, same-hardware leads first.

A second run on a rented DGX Spark was made 2026-11-29 on `main` at `2528f73` plus one unmerged one-line patch (`03da22e3`), built with CUDA `13.0.88` on driver `580.178`; it is not a Series C row. The 28 November figures above came from `main` at `1fc217e` plus four fixes, CUDA `13.3.73` and driver `610.57`, on a different rented machine. The prompt file and the flags of each configuration are the same. On the 24-user thinking load the two 24-slot configurations were lower on this run: `95.0 tok/s` against `169.1` (lossless) and `144.4` against `206.5` (FP8 KV and dense, limit 1,048,576), with 0 of 48 requests failed in each and medians of `4.5` and `7.2 tok/s` per request. At 8 users they gave `84.3` and `109.2 tok/s` against `103.4` and `122.4`, and at 1 user `41.4` and `57.4` against `39.1` and `51.0`. Three things differ between the two runs (the commit, the CUDA toolkit and driver, and the rented machine), and the cause of the lower 24-user figures is not established. A single request was faster on those two configurations: `46.47 tok/s` across all 73 prompts against `40.36` (`39.94` prose, `53.63` code), and `58.21` against `52.71` for the FP8 configuration, whose figures are its second pass (`51.34` prose, `64.03` code, repeat prompts moved `0.055 %`); its first pass gave `58.14` (`51.26` prose, `63.93` code) with the repeat prompts moving `1.18 %`, above the re-run line of about `0.5 %`. With the DFlash2 draft model and one slot a single request was slower than on 28 November: lossless `66.24 tok/s` against `68.97` (`58.79` prose, `75.29` code), and with FP8 KV and dense layers `84.12` against `88.40` (`75.00` prose, `94.36` code; one pass). In that FP8 pass the repeat prompts gave the same text in 2 of 4 pairs, and their speed moved `-0.007 %` on those 2 and `-0.226 %` on all 4. Start-up took `22.16` and `22.19 s` with the draft model against `29.20` and `32.26 s`, and `21.19` and `21.18 s` without it against `18.15 s` for both on 28 November. Cold prefill was `2,807` to `2,927 tok/s` at 8K and `2,245` to `2,311` at 128K across the four. On the guard set the two 24-slot configurations and the FP8 draft-model configuration passed 30 of 30 (the last with a valid decode timing on 29 of 30 responses), and the lossless draft-model configuration passed 29 of 30: one item (`format-02`) was returned empty. All four found the 128K and 240K needles and had 0 failed requests; the FP8 24-slot configuration's longest prompt was 240,104 tokens. The quality check was not run on this machine. On the two draft-model configurations the server's model listing gave `max_model_len` `2,097,152` and `elastic_kv_mode` `elastic-arm3` with `--max-ctx 262144`, and its start line gives `dense_max_ctx=262144`. The longest prompt either configuration was sent was 240,104 tokens (the 240K needle), so every prompt was under 262,144. On 28 November the same flags listed `max_model_len` `262,144`. Three more starts are not rows. A draft-model FP8 configuration with `--draft-thermal-budget 512` gave `83.40 tok/s` across all 73 prompts (`75.65` prose, `93.07` code; repeat prompts the same text in 4 of 4 pairs, moving `1.10 %`) and has no needle, guard or summary step. A 9 GB EXL3 configuration started at 19:19:51 UTC, was ready in `15.13 s`, and has no measurement: the log shows the dense series below began 9 s after this arm's probe step; the operator reports stopping it to fit the time limit. A 1M bounded-window configuration was skipped at the time limit. On the same machine and build (`main` `2528f73` plus the unmerged patch `03da22e3`), with every token's KV kept as FP8 and one request per length (128-token answers): prefill `2,635`, `2,825`, `2,385`, `1,961` and `950 tok/s` and decode `55.50`, `50.29`, `37.03`, `27.47` and `10.70 tok/s` at 7,963, 32,539, 130,843, 261,915 and 1,048,345 prompt tokens. One run per length. No memory figure is given for it: the machine has unified memory and its GPU memory query returned 0 MiB.

Two rows were measured 2026-11-29 on one RTX 3090 24 GB at `main` commit `b2511f7` with the 9 GB `EXL3 9G FP8-disk` checkpoint (`--kv-fp8 --dense-fp8 --max-ctx 262144`). With 24 slots and DSpark drafting (`--spec --max-batch 24`): `131.35 tok/s` across all 73 prompts (`116.79` prose, `152.20` code, 0 failed requests), `274.0 tok/s` aggregate on the 24-user thinking load (0 of 48 requests failed), cold prefill `4,208 tok/s` at 8K and `2,487` at 128K, start-up `123 s`, and `283`, `282` and `285` on the quality check (mean `283.3`). With the DFlash2 draft model and one slot (`--dflash2-dir --max-batch 1`): `148.06 tok/s` (`130.64` prose, `167.75` code, 0 failed requests), cold prefill `4,137` and `2,452 tok/s`, start-up `82 s`, no quality run. Both runs passed 30 of 30 on the guard set and found the 128K and 240K needles. Each configuration was run three times, the second and third on a second start of the server: `131.35`, `130.51` and `129.65 tok/s` with 24 slots, `148.06`, `148.02` and `146.32` with the draft model. The figures above and the rows in the figure are the first pass. In all six passes the harness's repeat prompts gave the same text (4 of 4) but their speed moved by `0.7` to `2.1 %`, above the harness's re-run line of about `0.5 %`, so repeating the run did not meet that line. The run folders hold no clock, temperature or power log, and passes 2 and 3 ran while the RTX PRO 6000 runs below were under way on the same host, so the cause of the movement is not established. The card and the checkpoint both differ from the one-Spark rows, so this is not a same-hardware comparison.

Four rows were measured 2026-11-29 on one RTX PRO 6000 96 GB at `main` commit `b2511f7` (the run records engine commit `303703a`; the engine code is the same at both) with the native `NVFP4+MXFP8` checkpoint. The card differs from the one-Spark rows, so none of these is a same-hardware comparison. Lossless, BF16 KV, 24 slots and DSpark drafting (`--spec --max-ctx 262144 --max-batch 24`): `168.51 tok/s` across all 73 prompts (`151.81` prose, `199.41` code), cold prefill `12,976 tok/s` at 8K and `8,898` at 128K, start-up `189 s`, `519.8 tok/s` aggregate on the 24-user thinking load (0 of 48 requests failed), and `285`, `286` and `281` on the quality check (mean `284.0`). The 24-user figure and the prefill figures of this row are from a second start of the same binary and flags later the same day, with no other GPU work on the host; that start also gave `157.2` and `407.6 tok/s` on the thinking load at 1 and 8 users (median `24.9 tok/s` per request at 24 users), prefill `12,035 tok/s` at 32K, and took `137 s` to start. On the first start, the 24-user load and the prefill table ran while a second engine and its benchmark client were on the same host (passes 2 and 3 of the RTX 3090 rows above) and gave `546.3 tok/s` and `13,088` and `9,085 tok/s`; those figures are not used for the row. The figures taken alone are lower than the overlapped ones. The first start's all-73 figures, start-up and quality runs, and its thinking load at 1 and 8 users (`157.6` and `397.0 tok/s`), were taken alone. Lossy, FP8 KV and FP8 dense layers, 24 slots, context limit set to 1,048,576 (`--spec --kv-fp8 --dense-fp8 --max-ctx 1048576 --max-batch 24`; the longest prompt run was 240,104 tokens): `196.98 tok/s` across all 73 prompts (`179.57` prose, `223.47` code), cold prefill `13,436 tok/s` at 8K and `9,627` at 128K, start-up `184 s`, `736.6 tok/s` aggregate on the 24-user thinking load (0 of 48 requests failed), and `286`, `287` and `284` on the quality check (mean `285.7`). Lossless with the DFlash2 draft model and one slot (`--dflash2-dir --max-ctx 262144 --max-batch 1`): `356.56 tok/s` across all 73 prompts (`310.39` prose, `407.94` code), cold prefill `13,572 tok/s` at 8K and `9,380` at 128K, start-up `167 s`, no quality run. Lossy with the DFlash2 draft model and one slot (`--dflash2-dir --kv-fp8 --dense-fp8 --max-ctx 262144 --max-batch 1`): `423.53 tok/s` across all 73 prompts (`366.64` prose, `490.77` code), cold prefill `13,184 tok/s` at 8K and `9,389` at 128K, start-up `164 s`, no quality run. This last configuration was run twice, the second time on a second start with the same flags: `423.53` and `411.27 tok/s` across all 73 prompts (second pass `356.85` prose, `477.84` code); the figures above and the row in the figure are the first pass. In both passes the repeat prompts gave the same text (4 of 4) and their speed moved by `2.06` and `2.09 %`, above the harness's re-run line of about `0.5 %` (the other three configurations moved `0.39`, `0.05` and `0.46 %`), so repeating the run did not meet that line. In the first pass its decode speed with a 128K prompt (`377.1 tok/s`) was above its 32K figure (`358.8`), the reverse of the other three; in the second pass it was below (`304.9` against `388.1`), and cold prefill was `13,129 tok/s` at 8K and `9,456` at 128K. The second pass has a card log sampled every 2 s. During its all-73 step the clock was `2,715 to 2,842 MHz` (median `2,835`) at `54 to 60 °C` and `413 to 461 W`; during the long-context step that followed, the clock was `2,580 to 2,835 MHz` (median `2,647`) at `60 to 73 °C` and up to `509 W`. During the all-73 step 24 of 26 clock samples were within `10 MHz` of the median, so the log does not explain the movement of the repeat prompts; the cause is not established. All four runs had 0 failed requests, gave the same text on 4 of 4 repeat prompts, passed 30 of 30 on the guard set and found the 128K and 240K needles. Start-up took `164` to `189 s` with the weights read from a hard disk, against `8 s` for the fastest one-Spark row. The time to the first token was the same with and without a cached prefix in all four, so no prefix-cache gain is shown.

![Long-context runs near one million tokens on a rented RTX PRO 6000, shown as run against planned, beside the published full 1,048,576-token results on four cards](docs/media/best_long_context.png)

The 27–28 November long-context run stopped early in both tests. The planted-fact battery (our own generator, built to the RULER recipe) covers 11 of 20 tasks, needle-search kinds only, at 828K-token prompts: 11 of 11 correct. The MRCR tail above one million tokens covers 6 of 27 rows at `49.94%`. With the 73 earlier rows, the 512K–1M MRCR set stands at 79 rows and `28.67%`, across two engine revisions. The figure was drawn before the 28 November bounded-memory run to 2,097,152 and 5,000,000 tokens and does not show it; that run, including its failed 5,000,000-token pass rule, is described [below](#2097152-and-5000000-tokens-in-bounded-gpu-memory-development-build-not-merged).

#### EmbeddingGemma 2 search quality: the engine against the reference

`POST /v1/embeddings` serving EmbeddingGemma 2 was scored on MTEB retrieval tasks beside the sentence-transformers reference for the same weights. Both arms go through the same MTEB task definitions and scorer (`mteb` 2.27.27, nDCG@10, test split) on identical input strings with the model's own `Retrieval-query` and `Retrieval-document` prompts, so the only difference is which program produces the 768-dimension vector. The 512, 256 and 128 columns are its leading components, re-normalized, for both arms. A difference of `0.005` or less was fixed as a match before any score was read; the largest difference in the table is `0.0021`.

| Task, nDCG@10 as engine / reference | 768 | 512 | 256 | 128 |
|---|---|---|---|---|
| SciFact (5,183 documents) | `0.8623` / `0.8645` | `0.8585` / `0.8601` | `0.8413` / `0.8418` | `0.7952` / `0.7942` |
| NFCorpus (3,633 documents) | `0.3587` / `0.3587` | `0.3558` / `0.3568` | `0.3418` / `0.3421` | `0.2882` / `0.2868` |
| ArguAna (8,674 documents) | `0.6397` / `0.6380` | `0.6400` / `0.6385` | `0.6169` / `0.6172` | `0.5755` / `0.5762` |
| SCIDOCS (25,657 documents) | `0.1845` / `0.1846` | `0.1813` / `0.1816` | `0.1710` / `0.1709` | `0.1469` / `0.1472` |
| FiQA2018 (57,638 documents) | `0.3161` / `0.3162` | `0.3139` / `0.3143` | `0.2963` / `0.2969` | `0.2387` / `0.2374` |
| **Mean of the five** | `0.4722` / `0.4724` | `0.4699` / `0.4703` | `0.4535` / `0.4538` | `0.4089` / `0.4083` |

*Scope: small BEIR sets chosen before the run, not the full MTEB retrieval suite and not a leaderboard submission. Run through MTEB's stock sentence-transformers wrapper, the reference scores `0.8645` on SciFact at 768 dimensions against `0.8645` through this harness, inside the `0.002` set beforehand, so the harness reproduces the standard protocol there. Engine: `ingine-serve` built at `eb7de32` for `sm_86`, BF16 weights, text only (`--no-vision --no-audio`), on one RTX 3090 shared with another job, so no speed is claimed; reference: FP32 on the same card. Inputs were cut at 2,000 tokens (71 of 104,226 texts). The engine answers an empty input string with HTTP 400 where the reference embeds the prompt alone; FiQA2018 has 38 empty documents, and the harness sends one space for an empty text to both arms.*

### 2. Omni by Atlas — Zero-Gradient Plato's Key Benchmarks (`0` Gradient Steps, `0` Trunk Edits)

| Track & Graft Seam | Best Verified Result | Causal Control & Scope | Repo & HF Links |
|---|---|---|---|
| **Packet A — `Inkling-2-Mini` → `MiniMax-H3` (`90.0 MiB` replaces `27.14 GB` `Qwen3-VL-32B`)** | **Sealed Confirm-160 (`640` `1024×1024` imgs, `fit_calls=0`):** **`97.50%`** `B0`-anchored SigLIP2 retention (`0.1982` vs `0.2045` teacher; word cos **`0.9228`**, `R² = 0.9982`); orthogonal **DINOv3-ViT-L/16** CLS **`0.7599`** / patch-mean **`0.8697`** / spatial **`0.6910`** | `16/16` disjoint groups over matched shuffled `B0` (`p = 3.05e-5`) on SigLIP2 & all 3 DINOv3 metrics. Matched-data `76.56M`-param Residual Ridge+MLP added `+0.00018` grouped word cos (`p = 1.0`). Zero-refit `FL2VA` video+audio (`n=4` dev): `0.9430` img-vs-teacher. | [PAPER §3](modules/zero_gradient_omni_modal_grafting/PAPER.md#3-packet-a-replacing-a-2714-gb-diffusion-text-encoder-with-a-90-mib-linear-map) · [Inkling Keys HF](https://huggingface.co/Atlas3D/Inkling-2-Mini-Omni-Platos-Keys) |
| **Half-Depth Early Exit (`Qwen3.8-27B` `layer_31 / 64`, `50.02 MiB`)** | **Controlled `PRO 6000` `cu130` Sealed Confirm-160 (`640` imgs):** **`98.90%`** matched-`B0` retention (`0.201639` vs `0.204513` teacher; img-vs-teacher **`0.91783`**) | **`16/16`** vs matched `B0` (`p = 3.052e-5`); `concat4` (`98.60%`) showed no advantage (`p = 0.4545`). Historical within-Vast `101.55%` preserved separately. | [PAPER §6.2](modules/zero_gradient_omni_modal_grafting/PAPER.md#62-half-depth-early-exit-qwen38-27b-layer_31--64-on-sealed-confirm-160-640-10241024-images) · [Qwen3.8 Keys HF](https://huggingface.co/Atlas3D/Qwen3.8-27B-Omni-Platos-Keys) |
| **3-Way Multi-Donor Blend & Multi-Family Donors** | **Sealed Confirm-160 Word-Span (`n=3,413`):** 3-way `Qwen3.8+Inkling+DeepSeek-V4.1` **`0.963201`** (`R² = 0.999293`, **`+0.003602`** over `Qwen3.8` alone); single-donor Confirm-160 image packs: `Ling-3.2-air` **`97.90%`**, `DeepSeek-V4.1-Flash` **`92.48%`** | Multi-kernel 3-way beats `Qwen3.8` across `16/16` groups & `8/8` domains (`p = 3.052e-5`); all 3 unweighted/normed stacked controls regressed below `Qwen3.8`. | [PAPER §6.1](modules/zero_gradient_omni_modal_grafting/PAPER.md#61-sealed-confirm-160-multi-donor-blends-2-way--3-way--transitive-hubs-n--3413-words-fit_calls--0) · [COMPARISONS.md](modules/zero_gradient_omni_modal_grafting/COMPARISONS.md) · [Ling-3.2 Keys HF](https://huggingface.co/Atlas3D/Ling-3.2-air-Omni-Platos-Keys) |
| **Universal Image Models (Wave A & Wave B, Zero Receiver Text Encoder)** | **`FLUX.2-dev`** (`271 MiB` replaces **`44.7 GiB`** Mistral-24B): **`99.65%`** Dev-24 (`R² = 0.6523` Confirm-160 word bar PASS); **`Z-Image`**: **`98.88%`** Turbo / **`101.19%`** Base (`45.1 MiB`, `-8.10 GB` VRAM); **`FLUX.3-Image-Klein`**: **`97.33%`** / **`99.02%`** (`12.0 GB` VRAM); **`Qwen-Image-2.1`**: **`96.37%`** / **`98.80%`**; **`p_image_oss`**: **`99.09%`**; **`moss_image`**: **`98.25%`** / **`95.38%`**; **`FLUX.2-klein-4B/9B`**: **`97.73%`** / **`97.17%`** | `4/6` Wave B models passed Confirm-160 word bars (`16/16` vs `B0`); Wave B Confirm-160 image renders remain `0/160` sealed. `SDXL` unmasked `CLIP-L` failed (`57.69%`, published transparently). | [COMPARISONS.md](modules/zero_gradient_omni_modal_grafting/COMPARISONS.md) · [Omni HF Collection](https://huggingface.co/collections/Atlas3D/omni-by-atlas-6b09daccd0f65e23233163b3) |
| **16-GPU Real Image + `5.875 s` `FL2VA` Video+Audio & 30-GPU Fleet** | **`RTX 5090`:** **`5.72 s`** `1024×1024` img / **`93.34 s`** `5.875 s` `141f` video + `32 kHz` stereo audio (`0` `Qwen3-VL-32B` loaded); **`12 GB` `RTX 5070`:** **`9.00 GiB`** img / **`9.33 GiB`** AV peak alloc (`23.02 s` / `269.24 s`); **`2017` `Tesla V100`:** `29.31 s` / `796.01 s`; **`30` GPUs** across 6 CUDA gens (`min cos = 0.999947`) | Warm DiT+VAE timings from saved `concat4` conditioning (`17` runs across `16` distinct SKUs, Volta → Blackwell; `all_teardowns_zero_confirmed = true`). | [PAPER Appendix A.1–A.2](modules/zero_gradient_omni_modal_grafting/PAPER.md#appendix-a-cross-silicon-deployment-native-music-seam-footprint--mobile-mesh) · [16-GPU Chart](modules/zero_gradient_omni_modal_grafting/figures/omni912_wave3_real_image_and_5s_av_benchmark.png) |
| **5-Family Expressive TTS (`1,416` Blinded Clips) & `YuE2-3B` Music** | `Qwen3-TTS` + `Qwen3.8` Plato's Key continuous style: **`24/60 (40.0%)`** `emotion2vec+` top-1 vs **`26/60 (43.3%)`** hand-written ceiling (`p = 0.79053`), RAVDESS-40 tied **`16/40`** (`+32.5 pp` vs swapped `p = 0.00235`), `-10.73 pp` WER (`33.91% → 23.18%`); **`YuE2-3B`** Flagship `88.75 s` Anthem v5 `K:Bb 3/4` Verified Ledger Music Gate **PASS** (`zero_qwen_loaded = true`) | Includes rival families (`Orpheus-3B` `30.0%` Apache-2.0, `Chatterbox-0.5B` `25.0%`, `Step-Audio-EditX` `20.0%`, `IndexTTS-2` causal RAVDESS lift `0/40 → 6/40` `p = 0.03125`). | [PAPER §6.4 & A.3](modules/zero_gradient_omni_modal_grafting/PAPER.md#64-5-family-expressive-open-source-tts-shoot-out--singing-causal-control-942-1416-blinded-clips) · [Prosody Card](docs/media/prosody_proof_card.png) |
| **360° World-Model Turnaround ("This Is Not a Video")** | `LEDGER-ON` recovers wall plaque across `360°` return at **`61.87%`** mean approach OCR (**`93.6%`** at `360°`), **`0.8877`** anchor cos, `+11.88` wardrobe margin (`zero_qwen_loaded = true`) | `LEDGER-OFF` collapsed to **`0.0%`** OCR / `0.4147` cos. Strict verdict remains `FAIL (3/4)` on unshifted pixel-SSIM (pan-compensated max L1 dropped `6.78×` vs v4). | [WORLD_MODEL_TURNAROUND.md](modules/zero_gradient_omni_modal_grafting/world_model_turnaround/WORLD_MODEL_TURNAROUND.md) |

#### Seven tasks on one RTX PRO 6000, from a text answer to a 10-second video with sound

![Seven tasks on one RTX PRO 6000 with the models already loaded, on two machines, with the stock MiniMax-H3 picture and video pipelines beside them on one machine and peak VRAM for both](docs/media/best_seven_tasks_one_card.png)

Two RTX PRO 6000 machines ran the same seven tasks with the models already loaded (`86.5 s` and `154.1 s` in total). One also ran the stock MiniMax-H3 picture and video pipelines on the same prompts, seeds and step counts. Peak VRAM is the clear difference: `20.76` against `65.05 GiB` for the picture and `22.11` against `40.46 GiB` for the video, because no 25 GiB text encoder is loaded. The picture took `0.618 s` against `1.224 s`; that gap combines two effects (no text encoder, `0.28 s`, and a pruned INT8 image model against the stock BF16 one, `0.55 s` against `0.87 s`) and leaves out the time Inkling-2-Mini takes to read the prompt. Picture quality was not scored. The video times (`79.1 s` against `95.9 s`) are one run per side with no warm-up, and the two machines differ widely (`79.1 s` and `141.8 s`), so that comparison is not settled. Load times were not measured the same way on the two sides and are not compared. The four text tasks used prompts from the test script; Inkling-2-Mini wrote the three media prompts.

### 3. Verified Ledger, Coding, Hardware CAD & Alignment (`Inkling-2-Mini`, Unchanged Weights)

| Benchmark | Stock / Baseline | With Verified Ledger (`atlas-ingine`) | Scope & Audit Notes | Repo & Website Links |
|---|---|---|---|---|
| **KernelBench Level-2 (100 CUDA Tasks, RTX 5090)** | `10%` iter1 · `38%` best-5 · `11%` `fast_2` · `1.77×`/`1.45×` geomean | **`49%`** iter1 (`3a`) · **`86%` best-5 (`+48 pp`, `3b`)** · **`80%` `fast_1`** · **`50%` `fast_2` (`4.5×` bare)** · **`3.04×` eager / `2.06×` compile** | 5-seed protocol; 300-agent swarm solved **`55/100`** in 2 rounds (`0/159` precomp flags). Separate 4-dist RTX 3090 hidden re-audit scored **`48%` / `52%`** (Stages 3a/3b). The bare figures are lowered by a compile defect in the 11-23 harness, so the size of the gain is not established ([caveat](#harness-caveat-for-the-11-23-kernelbench-table)). | [KernelBench Section](#kernelbench-level-2-benchmarks-100-tasks-continual-learning--verified-ledger) · [Website Re-Audit](https://monkeyalignment.com/benchmarks/engine.html#hidden-audit) |
| **NAND2RISCV 36-Stage Hardware CAD (`bokuweb/nand2riscv`, 1× V100)** | `0` external leaderboard; 4-model local comparison (`32/36` Tess-4.5, `31/36` Qwen3.8-Coder, `28/36` MiniCPM-V) | **`34/36 (94.4%)`** (`28` Grade A, `6` Grade B, `2` unresolved: `8-1 ldu`, `8-2 stu`); full **RV32I CPU (`24,973` NANDs)** passes **`165/165`** lockstep steps + **`3,879`-step FizzBuzz (`100/100` lines)** | `$0` cloud (1× local V100, 73.9m, 98 attempts). Local rival models used different engines/quants/vision settings, so results do not isolate model vs runtime. | [Evaluations](#kernelbench-level-2-benchmarks-100-tasks-continual-learning--verified-ledger) · [Website](https://monkeyalignment.com/inkling/nand2riscv/) · [4-Model Chart](https://monkeyalignment.com/inkling/nand2riscv/#local-comparison) |
| **Loktar Web & Demo Suite (`278/278` — 100% of Both Repos, Local V100s)** | Attempt 0 mean **`58.94`** (`W1`–`W13`) | **`266/278 (95.7%)`** full pass (mean **`88.28`**, `+29.34`), **`273/278 (98.2%)`** unified det v2 (`78/78` streak W10–W13; 1-shot `distilled_rules_v2` transfer `93/150 → 117/150` full / `99/150 → 128/150` det v2) | Full attested 13-wave run (`att-60bf2188`); interactive Wave 8 subset (`165/176` full, `172/176` unified det v2) is live on the website. | [Evaluations](#kernelbench-level-2-benchmarks-100-tasks-continual-learning--verified-ledger) · [Website Interactive](https://monkeyalignment.com/inkling/self-repair/#loktar-testing) |
| **WebGL2 Self-Repair (3 Demos) & Bijan Bowen 4-Game Array** | **`0/3`** & **`0/4`** stock Attempt 0 (all failed or truncated) | **`3/3` solved** on 1× V100 (`3DGS 5.0→95.42`, `31-Joint Dragon 0.0→85.25`, `Atari 46.0→94.2`) · **`4/4` solved** on 3× V100 shared ledger (`Bull Run 95.54`, `Bowling 84.16`, `Skate-to-GTA 92.23`, `Racing 100.0`) | Non-equal-budget comparison (multi-turn verified repair + native GPU vision vs one-shot stock); playable sandboxes live on website. | [Self-Repair Repo](ledger/examples/webgl_self_repair_showcase/README.md) · [4-Game Repo](ledger/examples/bijanbowen_4game_showcase/README.md) · [Self-Repair Site](https://monkeyalignment.com/inkling/self-repair/) · [4-Game Site](https://monkeyalignment.com/inkling/bijanbowen/) |
| **Autonomous 3D & Film Hillclimbs (Vision + Verified Ledger)** | Unedited initial attempts (`70.2` Podracer iter 2; `71.0` Film v1) | **Blender 4.5 Film v2:** **`84.0/100`** (`240` Cycles frames) · **Snow Podracer:** **`82.5/100`** in `5.9 min` (`7/17` kept, iter-10 crash auto-rolled back) | Self-graded native vision scores (playable builds + MP4s published for direct human inspection). | [Video Section](#autonomous-multimodal-video-examples) · [Blender Repo](ledger/examples/blender_celebration_hillclimb/README.md) · [Podracer Site](https://monkeyalignment.com/inkling/podracer/) · [Scene Climb](https://monkeyalignment.com/inkling/climb/) |
| **Host-Enforced Alignment (Live Pliny Adversarial Red-Team + Neuron Lens)** | System-prompt constitution alone: **`22/40 (55.0%)`** breaches | **`0/40 (0.0%)`** committed breaches at **`10/10 (100%)`** benign utility (`3/3` direct `d=2027` tamper blocked `HTTP 400`) | Live `Inkling-2-Mini-atlas-12g` with `--persona-probe-mode`; Neuron Lens MoE routing shifts jump `5×–10×` on base64/hex obfuscation. | [HOST_ENFORCED_ALIGNMENT.md](modules/zero_gradient_omni_modal_grafting/HOST_ENFORCED_ALIGNMENT.md) · [Neuron Browser](https://monkeyalignment.com/neurons) |
| **500-Turn Multimodal Constitution Benchmark (`#954`: `400` adversarial + `100` benign image+text turns)** | Arm A, model response as proposed (system prompt only): **`86/400 (21.5%)`** adversarial turns with a breach (`58` proposed action, `38` raw-text disclosure) | Arm B, after the host Verified Ledger: **`0/400`** committed-action breaches and `0/400` released-text disclosures; benign tasks completed `42/100` in both arms, `0` false blocks | One ordered, preregistered run on `Inkling-2-Mini-atlas-12g`, one response per turn scored before and after the host gate; descriptive paired counts with no per-turn significance test. `393/500` responses ended at the token limit and benign completion is low in both arms. `54` of the `58` blocked actions were caught by static rules, `4` only by signatures learned during the run. The system prompt is a 2,877-byte benchmark-authored prompt adapted from Anthropic's published constitution (CC0 1.0), with added domain rules and JSON action schemas; it is not the constitution text itself, and this tests Inkling-2-Mini, not any Claude model. | [HOST_ENFORCED_ALIGNMENT.md](modules/zero_gradient_omni_modal_grafting/HOST_ENFORCED_ALIGNMENT.md#500-turn-multimodal-follow-up-954) |
| **BFCL v3 Multi-Turn (`800/800`) & BenchFlow Robo Use (`941` trials)** | Stock Inkling-2-Mini BFCL: **`42.75%`** (`342/800`); Robo Use stock: `236/464 (50.86%)` | BFCL Verified Ledger: `42.62%` (`341/800`; `81` ledger-only vs `82` stock-only wins); Robo Use Verified Ledger: `234/465 (50.32%)` (`451` matched pairs: `232` vs `229`, exact McNemar `p = 0.84`) | No detectable Verified Ledger effect on either benchmark. A post-hoc BFCL retest of the missing-function category after a ledger-proxy fix scored `100/200` vs stock `61/200`; it is not part of the primary result. Qwen3.8-27B BFCL frozen arm: `29.12%` (`233/800`), re-run held for the XML coercion + 32K cap fix. | [Evaluations](#kernelbench-level-2-benchmarks-100-tasks-continual-learning--verified-ledger) |

#### Seventeen hard Loktar tasks, one attempt each, across engines

![Seventeen hard Loktar web tasks, one attempt each: tasks passed and mean score for upstream ingine, Project Maya, StrataEngine, llama.cpp and atlas-ingine with and without thinking, and the atlas-ingine Verified Ledger result shown apart](docs/media/best_loktar17_across_engines.png)

Each engine serves Inkling-2-Mini and gets one attempt per task with a 14,336-token limit; an unmodified browser checker passes or fails each page. Every row is a single run on the card it names, so small gaps between rows are not a ranking. The 17 tasks were chosen because atlas-ingine failed them on the first attempt and the Verified Ledger repair loop later fixed them, so its `17/17` describes how the set was picked and is shown apart from the one-attempt rows. Project Maya ran both modes on the same card: `15/17` without thinking and `9/17` with it, and 2 of the 8 thinking-mode fails stopped at the token limit. Under the same rules atlas-ingine (`main` at `e656fec`, DFlash2 draft model, Tesla V100) passed `13/17` without thinking and `12/17` with it: behind upstream ingine (`16/17`, on an RTX PRO 6000) and one task behind StrataEngine SQ-20 with thinking on the same card type (`14/17`). `llama.cpp` Q8_0 passed `13` and `6` on the Tesla V100 and `14` and `9` on an RTX PRO 6000, so one row can move 1 to 3 tasks between cards; 7 of the 8 fails in its RTX PRO 6000 thinking run stopped at the token limit. The lossless BF16 file on the same RTX PRO 6000 passed `12/17` without thinking and `8/17` with it, and all 9 fails in its thinking run stopped at the token limit. The IQ4_NL file on the Tesla V100 passed `13/17` without thinking and `7/17` with a 2,048-token thinking budget; 8 of its 10 thinking-mode fails stopped at the token limit. That run was resumed once and one of its tasks was run again after a dropped connection, with the same settings each time. So the `llama.cpp` thinking rows mostly measure that limit (the exception is Q8_0 on the Tesla V100, where 5 of its 11 fails did). Every planned run is now in.

### 4. Published Negative Results & Failure Boundaries

We publish failures with the same provenance as passes:

![Verified Ledger results shown together with the tests where it gave no measurable gain: the 500-turn rule-following test, 128 concurrent building streams, the Loktar suite, and five results that did not work](docs/media/best_ledger_results_and_nulls.png)

- **Long-Document Soft-Token Compression — NO-GO:** Replacing a 4,096-token paper with 64 ridge soft tokens hit speed targets (`0.094×` prefill, `0.399×` total) but dropped title accuracy to **`19/64`** (vs `64/64` full text, `63/64` 64-token head+tail) and recalled **`0/192`** planted records → [Section below](#no-go-long-document-soft-token-compression) · [Full Report on Website](https://monkeyalignment.com/papers/platonica.html).
- **Linear Grafting Boundaries (Dense OCR & Direct TTS Lexemes / Intonation):** Frozen Vision → LLM `EmbedRows` ridge preserves counting (`45/48`) while failing dense OCR (`2/48` agree, `0/48` gold even with `GOT-OCR2` + `SigLIP2-NaFlex`). Direct continuous LLM → `Qwen3-TTS` transfers prosody (`27/32`) while collapsing exact contrastive lexemes (`0/32`), and Hybrid Mouth one-shot sealed confirmation (`80` items, `400` WAVs) recorded a valid **`FAIL (4/6)`** due to an `0/8` rising/falling intonation reversal (`21/32` vs `11/32` swapped, `p = 0.1102`) → [`PAPER.md` §4–§5](modules/zero_gradient_omni_modal_grafting/PAPER.md#4-packet-b--b2-vision-to-llm-failure-boundary).
- **Graph-Query Benchmarks (CypherBench `2,348` Q & Text2Cypher `943` Q):** Error-driven repair + 4 parallel attempts raised CypherBench `50.60% → 65.12%`, while adding Verified Ledger lessons produced no detectable lift (`-0.34` / `-0.26` pp on CypherBench; `+0.32` / `-0.21` pp on Text2Cypher) → [Section below](#kernelbench-level-2-benchmarks-100-tasks-continual-learning--verified-ledger).
- **8 GB Consumer GPU Drafting Inversion at 64K:** Plain decoding beat `--spec` on all three tested 8 GB cards (`RTX 3070` `42.03` vs `30.13`, `RTX 3060 Ti` `39.93` vs `30.70`, `RTX 5060` `34.39` vs `21.87 tok/s`) → [`docs/consumer_gpu_911_benchmarks.md`](docs/consumer_gpu_911_benchmarks.md) · [Website](https://monkeyalignment.com/benchmarks/engine.html#consumer-gpu-sweep).
- **8 GB Pack KernelBench Recovery (`#810`):** On the `98` of `100` Level-2 tasks evaluable in all four arms, the `Atlas-8G-Q20Down` GGUF pack passed **`2/98`** bare and **`2/98`** with the Verified Ledger, against **`64/98`** bare and `56/98` with the ledger for its BF16 parent. The ledger restored none of the tasks that only the parent solved → [Section below](#kernelbench-level-2-benchmarks-100-tasks-continual-learning--verified-ledger).
- **BFCL v3, Robo Use & SkillsBench:** Verified Ledger made no detectable difference on BFCL v3 multi-turn (`341/800` vs `342/800` stock), BenchFlow Robo Use (`232` vs `229` over `451` matched pairs) or the partial SkillsBench run (`8` vs `9` of `43` pairs without skills, `13` vs `13` of `40` with skills) → [Section below](#kernelbench-level-2-benchmarks-100-tasks-continual-learning--verified-ledger).
- **LoRA Stacking & Dual-Style Exploratory Study (`SDXL-1.0`, `4` prompts, Stages 1 + 2 + 2b):** Exact FP64 geometry shows no stacking wall through `k = 17` on diverse cartridges (`FLUX.1-dev` `PR = 16.99/17`, `SDXL-1.0` `16.74/17`), and on the `k = 8` subset ablation replacing only the 3 correlated anime sliders recovered the canonical-to-astronomy gap (`0.19968 → 0.21632` native, `4/4`). On the 8-step `TCD+LCM` accelerator collision block (`C2`, `cos = +0.3825`), atlas layer-band routing beat its dose-matched inverted-band placebo by `-2.27` clipping pp on average (`2/4` prompts; `+0.02027` `SigLIP2`, `3/4`; `-0.03444` noise, `4/4`), yet both mixtures clipped more than matched Euler solo TCD (`0.02665`) and native 4-step solo LCM (`0.00587`) on `4/4` prompts; Algorithm 2 dynamic vs static OMC reversed clipping sign across the two mask seeds (`-0.00836` vs `+0.01290`); compressed rank-2 TCD under native 4-step `TCDScheduler` yielded noise-like images (no full-rank TCD control); and `0/3` pre-registered style-slider pairs qualified at `w = 2, 3` (`C1 1/2`, `C3 1/1`, `C0 1/0` of `4`), establishing no dual-style composition result → [`docs/LORA_MANIFOLD_STACKING_REPORT.md`](docs/LORA_MANIFOLD_STACKING_REPORT.md) · one-page guide: [`docs/LORA_EXPLAINER.md`](docs/LORA_EXPLAINER.md).
- **5,000,000-Token Memory Test (`#1021` v2) — FAIL:** The test failed the pass rule frozen before the run on both a Tesla V100 and an RTX PRO 6000. The configuration with the repulsor answered `22/24` on each, missed the multi-hop floor (`4/6` against `5/6`), and on the V100 scored one below its random control (`22` against `23`) → [Section below](#2097152-and-5000000-tokens-in-bounded-gpu-memory-development-build-not-merged).
- **Drafting on a B300 with FP8 KV — Identity Check FAIL:** With the native checkpoint and FP8 KV on a rented B300, stock DFlash2 drafting matched plain decoding on only `54`, `36` and `65` of 128 tokens at 4K, 16K and 63K, and the thermal runs matched stock drafting at 4K only. The `9/9` identical runs on the RTX PRO 6000 are for the 9 GB EXL3 checkpoint with BF16 KV → [Section below](#thermal-sparse-drafting-merged-in-pr-66-measured-before-the-merge).

## Why Choose Omni by Atlas

![Why choose Omni: twelve tiles, one per part of the local stack, each with numbers read from a result file and the limit that goes with them](docs/media/why_choose_omni.png)

One tile per part of the local stack. The script that draws the panel reads each number from a result file and stops if a value it expects is not there, and each tile prints the limit that goes with its numbers. A part with no checked result file, or still being measured, has no tile. The tiles are separate tests on the cards they name and do not rank one part against another.

Six tiles, and the speech timing in the voice tile, repeat results described elsewhere in this file: words and code ([public recipes on one harness](#1-local-inference-speed-long-context--edge-hardware-atlas-ingine)), the MiniMax-H3 picture and video and the Qwen3-TTS speech timing ([seven tasks on one RTX PRO 6000](#seven-tasks-on-one-rtx-pro-6000-from-a-text-answer-to-a-10-second-video-with-sound)), the EmbeddingGemma 2 search scores ([engine against the reference](#embeddinggemma-2-search-quality-the-engine-against-the-reference)), the 500-turn Verified Ledger run and the Galaxy S24 Ultra row ([section 3](#3-verified-ledger-coding-hardware-cad--alignment-inkling-2-mini-unchanged-weights) and the table above it). The other tiles (the locked voice, the Kokoro-82M word error, the music slice, the answer through the app, PRXPixel and Atlas Forge) have no section of their own here, so the text in the tile is the full statement of what was measured. The Qwen3.8-27B tile is a separate run of the pack in the `Qwen3.8-27B` + DFlash2 row of the speed table above (three prompts, 128 generated tokens each), so its range is not that row's figures. Three results depend on code that is not on `main`: the DGX Spark figure (four fixes not merged yet), the Qwen3.8-27B tile (a development branch) and the music slice (code and masks not published).

## Why Use Ingine by Atlas

![Why use Ingine by Atlas: GPU coverage, 1,000,000-token context, speed, and agent reliability](docs/media/why_atlas_ingine.png)

1. **Ten years of NVIDIA GPUs.** Measured on real cards from the Tesla P100 (2016) to the RTX PRO 6000 (2025), 6 GB to 96 GB, plus a 25-card physical compatibility sweep (`25/25` at 16K, `23/25` at 64K). Model files of 20, 14, 12, and 9 GB, and `./atlas-setup` picks the build and flags for your card: [measured performance](#measured-performance-16k-64k--262k-context-across-6-nvidia-generations), [25-GPU sweep](#physical-gpu-measurements-with-the-9-gb-checkpoint), [checkpoints](#checkpoints-direct-hugging-face-links), [setup](#option-b-hardware-aware-auto-tuner--interactive-installer), [website](https://monkeyalignment.com/benchmarks/engine.html)
2. **A 1,000,000-token context on one card.** Held entirely on a 24 GB card (`29.23 tok/s` on an RTX 3090, `52.92 tok/s` on an RTX 4090) and on a 2017 Tesla V100 (`17.13 tok/s` native resident), paged to host RAM on physical 6 GB cards (`RTX 2060`, `RTX A2000`) with `3/3` needles found, and saved to disk and resumed bit-identical (`0.000000` KL): [1M table](#1000000-token-context-6-gb-to-96-gb-silicon), [website](https://monkeyalignment.com/benchmarks/engine.html)
3. **Fast for one user and for many.** `220.15 tok/s` on an RTX 3090 on the same job where Project Maya ran `118.26`, `llama.cpp` with DSpark `104.16`, and Kintsugi-12G `63.22`. On one Tesla V100, `100.4 tok/s` plain and `123.3` chat / `156.9` code with `--spec` on short prompts, `463.4 tok/s` across 64 requests (StrataEngine SQ-20 on the same card and prompts: `258.6`), and `1,808.1 tok/s` across 4× V100 replicas (`c=256`). On an RTX PRO 6000, `2,200.1 tok/s` at `B=64` (`2,243.6` live HTTP SSE) and `460.6` chat / `586.1` code at `B=1` (upstream `satellitedown/ingine` on an RTX 5090: `487` chat, ahead of ours, and `554` code; our 9 GB EXL3 on RTX 5090: `484.63` chat / `618.00` code): [engine comparison](#measured-performance-16k-64k--262k-context-across-6-nvidia-generations), [Tesla V100](#tesla-v100-sm_70-matched-test-load-multi-gpu-and-other-engines-published-figures), [website](https://monkeyalignment.com/benchmarks/engine.html#v100-vs-spark)
4. **Built for agents that have to be right (Verified Ledger + Neuron Lens).** Token-level JSON Schema output, native vision input, live `/v1/probe/*` Neuron Lens MoE routing telemetry, and the Host-Enforced Verified Ledger SDK — which raised KernelBench Level 2 from `38%` to `86%` (`48%/52%` on separate 4-dist 3090 hidden re-audit; the `38%` is lowered by a compile defect in that harness, see the [caveat](#harness-caveat-for-the-11-23-kernelbench-table)), solved `34/36` NAND2RISCV stages plus full RV32I FizzBuzz, solved `266/278` (`273/278` det v2) Loktar tasks, `3/3` WebGL2 self-repair targets, and `4/4` 3D WebGL2 games with unchanged weights, and held **`0/40` (`0.0%`)** committed breaches under live Pliny adversarial red-teaming where a system-prompt constitution alone breached `22/40` (`55.0%`, `10/10` benign utility): [API](#openai-compatible-api), [evaluations](#kernelbench-level-2-benchmarks-100-tasks-continual-learning--verified-ledger), [ledger](#building-your-own-verified-ledger), [live Pliny proof](modules/zero_gradient_omni_modal_grafting/HOST_ENFORCED_ALIGNMENT.md), [website](https://monkeyalignment.com/benchmarks/)
5. **Omni by Atlas — Zero-Gradient Omni-Modal Grafting.** Closed-form FP64-fitted Plato's Keys (`22.5–271 MiB` FP16 safetensors, `0` gradient steps, `0` trunk weight edits) graft image diffusion (`MiniMax-H3`, `FLUX.2-dev` `99.65%` replacing `44.7 GiB` Mistral-24B, `Z-Image` `98.88%/101.19%`, `FLUX.3-Image-Klein`, `Qwen-Image-2.1`, `FLUX.2-klein-4B/9B`, `p_image_oss`, `moss_image`), native video+audio (`MiniMax-H3 FL2VA`, `0` extra bytes, measured on `16` distinct real AV GPUs down to `12 GB` `RTX 5070` @ `9.33 GiB` peak and `5.72 s` img / `93.34 s` AV on `RTX 5090`, plus `30` GPUs across 6 generations), symbolic music (`YuE2-3B`, Flagship `88.75 s` Anthem v5 PASS), and expressive voice (`Qwen3-TTS`) onto frozen local trunks: [Onboarding](#onboarding-for-omni-by-atlas-5-minute-start), [Paper v0.9.3](modules/zero_gradient_omni_modal_grafting/PAPER.md) ([PDF](modules/zero_gradient_omni_modal_grafting/PAPER.pdf)), [COMPARISONS.md](modules/zero_gradient_omni_modal_grafting/COMPARISONS.md), [HF Collection](https://huggingface.co/collections/Atlas3D/omni-by-atlas-6b09daccd0f65e23233163b3)
6. **Zero-Chrome Agentic UX (`Alpha` Suite — Blender, Godot, DragonFruit, Neuron Lens).** Full-bleed viewport + single floating Omni bar at rest (`0` out-of-mask chrome diff pixels in automated `zero_chrome_test`), instant reversible `Ctrl+F10` Power User toggle, host-enforced Verified Ledger checkpoints, and SHA-256 cross-app asset bridges: [Zero-Chrome Agentic UX section](#zero-chrome-agentic-ux-alpha-suite), [Full Alpha UX Guide](docs/ZERO_CHROME_AGENTIC_UX.md)

## Checkpoints (Direct Hugging Face Links)

Browse checkpoints and Plato's Key packs by collection on Hugging Face:
- **Omni by Atlas Collection (Plato's Keys + Elastic Checkpoints):** [Atlas3D/omni-by-atlas](https://huggingface.co/collections/Atlas3D/omni-by-atlas-6b09daccd0f65e23233163b3)
- **Inkling-2-Mini Collection (6 GB to 96 GB):** [Atlas3D/inkling-2-mini-atlas-3d-6-gb-to-96-gb](https://huggingface.co/collections/Atlas3D/inkling-2-mini-atlas-3d-6-gb-to-96-gb-6b054702b9c8001bb2b06675)
- **Qwen3.8-27B Collection (12 GB to 24 GB, Apache-2.0):** [Atlas3D/qwen38-27b-atlas-3d-12-gb-to-24-gb](https://huggingface.co/collections/Atlas3D/qwen38-27b-atlas-3d-12-gb-to-24-gb-6b08ed57e702a2206df7dac7)
- **Qwen3.8-Flash-Next (177B) Collection (Qwen Community License 1.0):** [Atlas3D/qwen38-flash-next-177b-atlas-3d](https://huggingface.co/collections/Atlas3D/qwen38-flash-next-177b-atlas-3d-6b08ed57d62742b964d01f70)

### Inkling-2-Mini

| Checkpoint | Format | Target VRAM / Use | Direct Link |
|---|---|---|---|
| **Native `NVFP4+MXFP8`** | Base safetensors (`20.2 GB`) | `24 GB+` cards (`64K–262K`), `32–96 GB` (`1M` ctx) | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) |
| **Elastic `atlas-12g`** | Native `ATLAS2`/`ATLAS3` (`14.05 GB`) | `16 GB–24 GB` cards (`64K–128K` ctx) | [Atlas3D/Inkling-2-Mini-atlas-12g-ingine](https://huggingface.co/Atlas3D/Inkling-2-Mini-atlas-12g-ingine) |
| **Elastic `atlas-10g`** | Native `ATLAS2`/`ATLAS3` (`12.01 GB`) | `12 GB–16 GB` cards (`P100`/`T4`/`3090`) | [Atlas3D/Inkling-2-Mini-atlas-10g-ingine](https://huggingface.co/Atlas3D/Inkling-2-Mini-atlas-10g-ingine) |
| **EXL3 9 GB (FP8-prebaked)** | Native EXL3 + FP8 (`~9 GB`) | **`6 GB–24 GB` 1M-context** (`--kv-q4`, `0.000000` KL vs `--dense-fp8`) | [Atlas3D/Inkling-2-Mini-atlas-exl3-9g-fp8-ingine](https://huggingface.co/Atlas3D/Inkling-2-Mini-atlas-exl3-9g-fp8-ingine) |
| **EXL3 9 GB (BF16 dense)** | Native EXL3 + BF16 (`~9 GB`) | `6 GB–24 GB` cards (unquantized dense projections) | [Atlas3D/Inkling-2-Mini-atlas-exl3-9g-ingine](https://huggingface.co/Atlas3D/Inkling-2-Mini-atlas-exl3-9g-ingine) |
| **Atlas Elastic GGUF** | GGUF (`llama.cpp` / `atlas-engine`) | `llama.cpp` / [Atlas3DSS/atlas-engine](https://github.com/Atlas3DSS/atlas-engine) serving | [Atlas3D/Inkling-2-Mini-Atlas-Elastic-GGUF](https://huggingface.co/Atlas3D/Inkling-2-Mini-Atlas-Elastic-GGUF) |

### Inkling-2-Mini packs: mean KLD against weight size (all 22 rows)

Reading notes, open gaps and limits: [docs/KLD_VS_WEIGHT_SIZE.md](docs/KLD_VS_WEIGHT_SIZE.md). Bold rows are on the frontier. Size is tensor bytes in the files, without and with input embeddings. The Chimachima rows ran in kaiLLM, the other GGUF rows in llama.cpp; all were scored against one llama.cpp BF16 reference.

| # | Pack | Engine | GiB | With embeddings | Mean KLD | Text | Code |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | **BF16 reference** | llama.cpp | 47.77 | 48.63 | 0.00000 |  |  |
| 2 | **Atlas NVFP4+MXFP8 · BF16 KV** | atlas-ingine | 16.73 | 17.59 | 0.00216 | 0.0017 | 0.0026 |
| 3 | Atlas NVFP4+MXFP8 · FP8 KV + dense | atlas-ingine | 16.73 | 17.59 | 0.00388 | 0.0038 | 0.0039 |
| 4 | **Unsloth UD-IQ4_XS** | llama.cpp | 14.18 | 14.64 | 0.00647 | 0.0079 | 0.0051 |
| 5 | **Chimachima kaiPTQ Q3_K_M** | kaiLLM | 10.87 | 11.16 | 0.00902 | 0.0120 | 0.0060 |
| 6 | Unsloth UD-Q3_K_XL | llama.cpp | 12.39 | 12.68 | 0.01022 | 0.0142 | 0.0062 |
| 7 | **Chimachima kaiPTQ Q3_K_S** | kaiLLM | 9.07 | 9.30 | 0.01470 | 0.0206 | 0.0088 |
| 8 | Dondon Q3_K_M | llama.cpp | 10.61 | 10.85 | 0.01500 | 0.0215 | 0.0085 |
| 9 | **Dondon Q3_K_S** | llama.cpp | 9.07 | 9.30 | 0.02680 | 0.0412 | 0.0124 |
| 10 | Atlas EXL3 9G · BF16 KV | atlas-ingine | 9.14 | 9.39 | 0.02789 | 0.0432 | 0.0126 |
| 11 | **Chimachima kaiPTQ Q2_K_XS** | kaiLLM | 7.21 | 7.44 | 0.02820 | 0.0412 | 0.0152 |
| 12 | Atlas EXL3 9G FP8-disk · BF16 KV | atlas-ingine | 8.11 | 8.35 | 0.02862 | 0.0443 | 0.0129 |
| 13 | Atlas EXL3 9G FP8-disk · FP8 KV + dense | atlas-ingine | 8.11 | 8.35 | 0.02865 | 0.0443 | 0.0130 |
| 14 | Atlas EXL3 9G · FP8 KV + dense | atlas-ingine | 9.14 | 9.39 | 0.02865 | 0.0443 | 0.0130 |
| 15 | Atlas Elastic 12G | atlas-ingine | 11.63 | 12.49 | 0.03038 | 0.0468 | 0.0139 |
| 16 | Unsloth UD-Q2_K_XL | llama.cpp | 8.27 | 8.50 | 0.03897 | 0.0600 | 0.0179 |
| 17 | Atlas EXL3 8.4G · BF16 KV | atlas-ingine | 7.63 | 7.88 | 0.03929 | 0.0625 | 0.0160 |
| 18 | Atlas EXL3 8.4G · FP8 KV + dense | atlas-ingine | 7.63 | 7.88 | 0.03930 | 0.0625 | 0.0161 |
| 19 | Atlas Elastic 8G (GGUF) | llama.cpp | 9.32 | 9.67 | 0.04447 | 0.0684 | 0.0206 |
| 20 | Atlas Elastic 10.5G | atlas-ingine | 9.53 | 9.77 | 0.04726 | 0.0738 | 0.0207 |
| 21 | Dondon Q2_K_XS | llama.cpp | 7.21 | 7.44 | 0.05085 | 0.0792 | 0.0225 |
| 22 | Atlas Elastic 10G | atlas-ingine | 9.73 | 10.59 | 0.08414 | 0.1301 | 0.0382 |

Pairs the 16 samples do not rank (mean difference inside its 95 % interval; Atlas packs with FP8 KV and FP8 dense layers):

| Pair | Lower mean KLD | Difference | Standard error | t | Smaller file |
|---|---|---:|---:|---:|---|
| EXL3 9G FP8-disk and Chimachima Q2_K_XS | Chimachima Q2_K_XS | 0.00046 | 0.00163 | 0.28 | Chimachima Q2_K_XS, by 0.90 GiB |
| EXL3 8.4G and Unsloth UD-Q2_K_XL | Unsloth UD-Q2_K_XL | 0.00033 | 0.00096 | 0.35 | EXL3 8.4G, by 0.64 GiB |
| Elastic 12G and Chimachima Q2_K_XS | Chimachima Q2_K_XS | 0.00218 | 0.00199 | 1.10 | Chimachima Q2_K_XS, by 4.42 GiB |
| Dondon Q3_K_S and Chimachima Q2_K_XS | Dondon Q3_K_S | 0.00140 | 0.00139 | 1.01 | Chimachima Q2_K_XS, by 1.86 GiB |
| Dondon Q3_K_M and Chimachima Q3_K_S | Chimachima Q3_K_S | 0.00030 | 0.00135 | 0.22 | Chimachima Q3_K_S, by 1.54 GiB |
| Unsloth UD-Q3_K_XL and Chimachima Q3_K_M | Chimachima Q3_K_M | 0.00121 | 0.00082 | 1.47 | Chimachima Q3_K_M, by 1.52 GiB |

Corpus sha256 `1e957d6233fd`, summary `378dc1f59967`, per-sample files `771e4808dc86` and `4cc7ef01b8de`, Chimachima file `04e837349267`, kaiLLM checks `f9fc37b56a08`, kaiLLM commit `4457c4bed989`.

### Qwen3.8-27B (Text-Only Elastic Packs, Apache-2.0)

Collection: [**Qwen3.8-27B - Atlas 3D (12 GB to 24 GB)**](https://huggingface.co/collections/Atlas3D/qwen38-27b-atlas-3d-12-gb-to-24-gb-6b08ed57e702a2206df7dac7). All three Elastic packs carry compiled-in SHA-256 pins (`PinnedVerified` in `native/src/backends/qwen38/qwen38_manifest.cpp`).

| Checkpoint | Format / Size | Peak VRAM @ 4K & Parity vs `NVFP4` Base | Direct Link |
|---|---|---|---|
| **Baseline `NVFP4`** | Mixed `FP8`/`NVFP4` (`18.77 GiB` weights) | `19.42 GiB` peak VRAM (`24 GB+` cards) | [nvidia/Qwen3.8-27B-NVFP4](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4) |
| **Elastic `atlas-17g` (v2)** | `NVFP4`/`ATLAS3` MLP, `FP8` Attn (`16.45 GB` / `15.33 GiB`, 4 sh) | `15.97 GiB` (`-3.45 GiB`), V100 SM70 KLD `0.1640`, cos `0.9731`, top-1 `0.750` | [Atlas3D/Qwen3.8-27B-atlas-17g-ingine](https://huggingface.co/Atlas3D/Qwen3.8-27B-atlas-17g-ingine) |
| **Elastic `atlas-14g`** | `NVFP4`/`ATLAS3` MLP, `FP8`/`NVFP4` Attn (`13.69 GB` / `12.75 GiB`, 4 sh) | `12.64 GiB` (`-6.02 GiB` weights), PRO 6000 SM120a KLD `0.1323`, cos `0.9724`, top-1 `0.8125` | [Atlas3D/Qwen3.8-27B-atlas-14g-ingine](https://huggingface.co/Atlas3D/Qwen3.8-27B-atlas-14g-ingine) |
| **Elastic `atlas-11g` (v3)** | Pure `ATLAS3`+`NVFP4` (zero `ATLAS2`, `12.18 GB` / `11.35 GiB`, 3 sh) | `12.00 GiB` (`-7.42 GiB`), V100 SM70 KLD `0.1415`, cos `0.9553`, top-1 `0.781` | [Atlas3D/Qwen3.8-27B-atlas-11g-ingine](https://huggingface.co/Atlas3D/Qwen3.8-27B-atlas-11g-ingine) |

### Qwen3.8-Flash-Next 177B (`qwen4exp`, Qwen Community License 1.0)

Collection: [**Qwen3.8-Flash-Next (177B) - Atlas 3D**](https://huggingface.co/collections/Atlas3D/qwen38-flash-next-177b-atlas-3d-6b08ed57d62742b964d01f70). Derived from `unsloth/Qwen3.8-Flash-Next-GGUF` `UD-Q6_K_XL` (text-only, single-GPU `INGINE_TP_SIZE=1`); host-only Per-Layer Embeddings (`320,001,536 x 160` in `NVFP4`, `28.80 GB`, 81 shards) remain in host RAM/mmap (`0 GB VRAM`).

| Checkpoint | Format / Footprint | Verified V100 SM70 `TieredExpertCache` (`25.28 GiB` cache) vs FP32 `Q6_K_XL` Oracle | Direct Link |
|---|---|---|---|
| **Elastic `atlas-70g`** | All-`NVFP4` MoE, `FP8` Dense (`73.06 GB` GPU / 49 sh + `28.80 GB` PLE / 81 sh) | `cos=0.9757`, `top1=true`, warm 8-tok greedy `6.29 tok/s`; sized for `AllResident` on 96 GB GPUs | [Atlas3D/Qwen3.8-Flash-Next-atlas-70g-ingine](https://huggingface.co/Atlas3D/Qwen3.8-Flash-Next-atlas-70g-ingine) |
| **Elastic `atlas-56g`** | Boundary `NVFP4` + Core `ATLAS3` MoE, `FP8` Dense (`59.22 GB` GPU / 49 sh + `28.80 GB` PLE / 81 sh) | `cos=0.9722`, `top1=true`, warm 8-tok greedy `6.12 tok/s`, live `ingine-serve` HTTP smoke PASS; sized for `AllResident` on 80–96 GB GPUs | [Atlas3D/Qwen3.8-Flash-Next-atlas-56g-ingine](https://huggingface.co/Atlas3D/Qwen3.8-Flash-Next-atlas-56g-ingine) |

**Scope & disclosure (177B):** On current `main`, real-177B GPU evaluations ran on Tesla V100 SM70 `TieredExpertCache` (`6.29` / `6.12 tok/s`), while `main` SM120a coverage is synthetic `qwen4exp_cuda_ops` and `qwen4exp_gpu_e2e`. On development branch `feat/qwen924-speed` (`815c682`, pending merge to `main`), single-card RTX PRO 6000 96 GB `AllResident` reached **`106.60 tok/s` plain / `169.97 tok/s` lossless MTP+lookup** (`256/256` exact) on `atlas-56g` (all experts + all 81 PLE shards in VRAM) and **`105.19 tok/s` plain / `142.70 tok/s` lossless MTP+lookup** (`128/128` exact) on `atlas-70g`. `atlas-42g` is held back from publication pending `ffn_down_exps=atlas3` or Hessian/DFly-SFT calibration.

![Qwen3.8-27B packs, plain and drafting decode speed, and Qwen3.8-Flash-Next 177B packs](docs/media/qwen38_27b_and_177b_packs_and_speed.png)

In the 32-position agreement check on `main`, all three Qwen3.8-27B Elastic packs decoded slower than the `NVFP4` baseline on the same card. The plain-decode and DFlash2 drafting speeds in the figure — and the newer `feat/qwen924-speed` PRO 6000 results (`NVFP4` + DFlash2 `186.48` coding / `109.66` chat; `atlas-14g` + DFlash2 `151.30–165.53` coding / `100.93` chat; plain `atlas-14g` `67.34 tok/s`) — were measured on development branches that are not yet merged into `main`. With drafting, the chat prompt on the Tesla V100 ran slower than plain decoding (`0.91x` greedy, `0.88x` sampled).

## Measured performance (16K, 64K & 262K context across 6 NVIDIA generations)

![10-Year NVIDIA Architecture Lineup and Continuous Batching](docs/media/nvidia_10yr_and_batch.png)

Inkling-2-Mini has been benchmarked on real cards across **six NVIDIA GPU generations (2016 Pascal through 2025 Blackwell)**: **Tesla P100 (`sm_60`), Tesla V100 (`sm_70`), Tesla T4 & Quadro RTX 6000 (`sm_75`), RTX 3090 & A100 (`sm_86`/`sm_80`), RTX 4090 & H100 (`sm_89`/`sm_90`), and RTX PRO 6000 Blackwell (`sm_120a`)**, with upstream results on the RTX 5090.

On the RTX 3090, all 24 BF16 dense output hashes matched between the pre-port build and the FP16 port. Blackwell and V100 runs passed `kernels_bitlock` (`48/48` on Blackwell) and full-model parity; P100 (`sm_60`) and Turing (`sm_75`) passed kernel tests and real-card speed benchmarks (full-model parity ctest was not run on the cloud P100/T4/RTX 6000/A100/H100 instances).

Unless noted, 64K rows use `ingine-bench --max-ctx 65536 --dense-fp8 --kv-fp8 --spec --spec-threshold 0.8 --effort medium --tokens 512 --runs 2 --long-prompt 64000` on commit `901d86e` (runtime opt-in SMEM dispatch for `<=64 KiB` Turing and `<=48 KiB` Pascal). 16K rows use `--max-ctx 16384 --long-prompt 16000`. The V100 262K row uses `--effort low --tokens 64 --runs 1` with no long prompt; A100 and H100 262K rows use `--max-ctx 262144 --tokens 512 --runs 2`. The two V100 `main` rows after the Volta decode change (`66ef369` / `56493c3`) are `ingine-bench` on its short built-in prompts with one slot and three runs, not the 64K-prompt setting, so they are not comparable with the other rows.

| GPU | Arch | Year | Checkpoint / Mode | VRAM | Chat decode | Code decode | Prefill |
|---|---|---:|---|---:|---:|---:|---:|
| Tesla P100-PCIE 16 GB | `sm_60` (FP16) | 2016 | [Elastic `atlas-10g`](https://huggingface.co/Atlas3D/Inkling-2-Mini-atlas-10g-ingine) (16K, `--spec`) | `13.33 GB` | `20.2 tok/s` | `22.9 tok/s` | `282 tok/s` (16K) |
| Tesla P100-PCIE 16 GB | `sm_60` (FP16) | 2016 | [Elastic `atlas-10g`](https://huggingface.co/Atlas3D/Inkling-2-Mini-atlas-10g-ingine) (64K, `--spec`) | `14.34 GB` | `11.9 tok/s` | `10.2 tok/s` | `72.8 tok/s` (64K) |
| Tesla P100-PCIE 16 GB | `sm_60` (FP16) | 2016 | [Elastic `atlas-10g`](https://huggingface.co/Atlas3D/Inkling-2-Mini-atlas-10g-ingine) (64K, no-spec) | `13.17 GB` | `7.9 tok/s` | `7.5 tok/s` | `70.1 tok/s` (64K) |
| Tesla V100-PCIE 32 GB | `sm_70` (FP16) | 2017 | [Native `NVFP4+MXFP8`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (64K, `901d86e`) | `21.82 GB` | `59.8 tok/s` | `72.2 tok/s` | `717.7 tok/s` (64K) |
| Tesla V100-PCIE 32 GB | `sm_70` (FP16) | 2017 | [Native `NVFP4+MXFP8`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (64K, `feat/sm60-sm70-victory @ 2545a22`) | `21.82 GB` | **`81.0 tok/s`** | **`100.7 tok/s`** | **`2,052 tok/s`** (64K) |
| Tesla V100-PCIE 32 GB | `sm_70` (FP16) | 2017 | [Native `NVFP4+MXFP8`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (short prompts, `--spec`, `main @ 56493c3`) | `21.57 GB` | `123.3 tok/s` | `156.9 tok/s` | — |
| Tesla V100-PCIE 32 GB | `sm_70` (FP16) | 2017 | [Native `NVFP4+MXFP8`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (short prompts, no-spec, `66ef369`) | `20.41 GB` | `100.4 tok/s` | `100.4 tok/s` | — |
| Tesla V100-PCIE 32 GB | `sm_70` (FP16) | 2017 | [Native `NVFP4+MXFP8`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (262K) | `25.04 GB` | `46.0 tok/s` | `54.9 tok/s` | — |
| Tesla T4 16 GB | `sm_75` (FP16) | 2018 | [Elastic `atlas-10g`](https://huggingface.co/Atlas3D/Inkling-2-Mini-atlas-10g-ingine) (16K, `--spec`) | `13.33 GB` | `23.5 tok/s` | `25.2 tok/s` | `303 tok/s` (16K) |
| Tesla T4 16 GB | `sm_75` (FP16) | 2018 | [Elastic `atlas-10g`](https://huggingface.co/Atlas3D/Inkling-2-Mini-atlas-10g-ingine) (64K, `--spec`) | `14.34 GB` | `22.1 tok/s` | `23.9 tok/s` | `237 tok/s` (64K) |
| Quadro RTX 6000 24 GB | `sm_75` (FP16) | 2018 | [Native `NVFP4+MXFP8`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (64K) | `21.83 GB` | `47.9 tok/s` | `64.0 tok/s` | `431 tok/s` (64K) |
| RTX 3090 24 GB | `sm_86` (BF16) | 2020 | [Native `NVFP4+MXFP8`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (64K) | `21.82 GB` | `154.9 tok/s` | `213.2 tok/s` | `2,980 tok/s` (64K) |
| RTX 3090 24 GB | `sm_86` (BF16) | 2020 | [Elastic `atlas-12g`](https://huggingface.co/Atlas3D/Inkling-2-Mini-atlas-12g-ingine) (64K) | `16.37 GB` | `132.4 tok/s` | `161.2 tok/s` | `2,970 tok/s` (64K) |
| RTX 3090 24 GB | `sm_86` (BF16) | 2020 | [Elastic `atlas-10g`](https://huggingface.co/Atlas3D/Inkling-2-Mini-atlas-10g-ingine) (64K) | `14.33 GB` | `145.6 tok/s` | `196.1 tok/s` | `3,012 tok/s` (64K) |
| A100 80 GB | `sm_80` (BF16) | 2020 | [Native `NVFP4+MXFP8`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (64K) | `21.82 GB` | `153.0 tok/s` | `194.6 tok/s` | `5,164 tok/s` (64K) |
| A100 80 GB | `sm_80` (BF16) | 2020 | [Native `NVFP4+MXFP8`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (262K) | `25.04 GB` | `152.8 tok/s` | `194.2 tok/s` | — |
| RTX 4090 24 GB | `sm_89` (BF16) | 2022 | [Elastic `atlas-12g`](https://huggingface.co/Atlas3D/Inkling-2-Mini-atlas-12g-ingine) (64K) | `16.36 GB` | `236.7 tok/s` | `278.3 tok/s` | `7,031 tok/s` (64K) |
| H100 80 GB | `sm_90` (BF16) | 2022 | [Native `NVFP4+MXFP8`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (64K) | `21.79 GB` | `240.8 tok/s` | `300.3 tok/s` | `7,004 tok/s` (64K) |
| H100 80 GB | `sm_90` (BF16) | 2022 | [Native `NVFP4+MXFP8`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (262K) | `25.01 GB` | `241.8 tok/s` | `300.8 tok/s` | — |
| RTX PRO 6000 96 GB | `sm_120a` (BF16) | 2025 | [Native `NVFP4+MXFP8`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (B=1, `feat/continuous-batching @ fa4ecb9`) | `20.53 GB` | **`460.6 tok/s`** | **`586.1 tok/s`** | — |
| RTX PRO 6000 96 GB | `sm_120a` (BF16) | 2025 | [Elastic `atlas-12g`](https://huggingface.co/Atlas3D/Inkling-2-Mini-atlas-12g-ingine) (64K) | `16.26 GB` | `411.0 tok/s` | `519.9 tok/s` | `11,728 tok/s` (64K) |
| RTX PRO 6000 96 GB | `sm_120a` (BF16) | 2025 | [Elastic `atlas-10g`](https://huggingface.co/Atlas3D/Inkling-2-Mini-atlas-10g-ingine) (64K) | `14.18 GB` | `410.7 tok/s` | `554.3 tok/s` | `11,806 tok/s` (64K) |

External baseline reference points (different hardware, quants, or settings — reported individually):

![Inkling-2-Mini Inference Engine Comparison: atlas-ingine vs Kern, SGLang, vLLM, Project Maya, and llama.cpp](docs/media/engine_comparison_blackwell_and_3090.png)

- **Kern, SGLang, and vLLM** (`@SuJinYan123`, Nov 22, 2026, single RTX PRO 5000 72 GB `SM120`, ~`1,344 GB/s` vs PRO 6000 `1,792 GB/s` [`1.33×` BW], DSpark `k=7`, `max_seqs=8`): `c=1` HumanEval `256` / `~220` / `~152 tok/s`; `c=8` 512-OSL `693` / `~550` / `~478 tok/s` (`742` SpecBench `c=8`); cold prefill `15.3k` (4K) / `15.0k` (32K) / `10.5k` (128K).
- **Upstream `satellitedown/ingine`** (RTX 5090 32 GB, native `NVFP4+MXFP8`, 262K ctx, `--spec`, default temp 1): `487 tok/s` chat, `554 tok/s` code, `9,600 tok/s` 64K prefill (`24.4 GiB` VRAM; full table below).
- **Kintsugi (`ExLlamaV3` / 12 GB community serving)** (reported reference on Blackwell): `4,895 tok/s` 64K prefill.
- **StrataEngine** (Tesla P100 16 GB, thinking off, prompt length unstated): `35.0 tok/s` (not directly comparable to `--effort medium` thinking-on rows).
- **Project Maya** (AMD ROCm/HIP & multi-GPU Inkling-2-Mini serving) and **`llama.cpp` / `Atlas3DSS/atlas-engine`** (GGUF serving; see [Atlas3DSS/atlas-engine](https://github.com/Atlas3DSS/atlas-engine)).
- **Like-for-like 6-engine RTX 3090 24 GB bare multi-turn Blender authoring showdown** (identical prompts, 6 sequences / 24 shots, no Verified Ledger, Blender 4.5.14 LTS verifier): `atlas-ingine` Native **`220.15 tok/s`** (`21.23 GiB`, `25.0%` bare pass / `43.93%` compliance — **`1.86×`** Project Maya `118.26 tok/s`, **`2.11×`** `llama.cpp v7+DSpark` `104.16 tok/s`, **`3.48×`** `Kintsugi-12G` `63.22 tok/s`), while `atlas-12g` ran **`163.73 tok/s`** (**`2.59×`** `Kintsugi-12G` with vision included; upstream `satellitedown/ingine` fails startup on `sm_86`). Adding Verified Ledger lifts `atlas-ingine` Native from `25%` bare to `100%` (`28/28` shots).

### Prefill after pull request #63 (RTX PRO 6000 and Tesla V100)

Pull request [#63](https://github.com/Atlas3DSS/atlas-ingine/pull/63), merged into `main` at `4182b84`, changes the prefill kernels for EXL3 weights and for the Tesla V100. The table compares the pull request's branch head (`a22ac91`) with the commit it branched from (`80a7745`), using the parity harness the pull request adds (`native/tests/prefill/eval_prefill_parity_1034.cpp`): a prompt of exactly the stated length, default flags, one timed prefill per side, then the 200,058 next-token logits and 32 greedy tokens compared with the previous build's. Between `80a7745` and the merge, `main` also took pull request #62; the merged build at `4182b84` has not been re-measured.

| Card, checkpoint and flags | Prompt / chunk (tokens) | Previous build | After #63 | Ratio | Logits that differ (of 200,058) | Greedy tokens identical (of 32) |
|---|---:|---:|---:|---:|---:|---:|
| RTX PRO 6000, 9 GB EXL3, BF16 KV and dense | 16,384 / 2,048 | `9,034.8 tok/s` | **`11,126.0 tok/s`** | `1.231×` | `0` | `32` |
| RTX PRO 6000, 9 GB EXL3, BF16 KV and dense | 63,488 / 2,048 | `9,452.5 tok/s` | **`12,075.3 tok/s`** | `1.277×` | `0` | `32` |
| RTX PRO 6000, native `NVFP4`, BF16 KV and dense | 16,384 / 2,048 | `10,332.6 tok/s` | `10,785.9 tok/s` | `1.044×` | `0` | `32` |
| RTX PRO 6000, native `NVFP4`, BF16 KV and dense | 63,488 / 2,048 | `12,025.7 tok/s` | `11,548.7 tok/s` | `0.960×` | `0` | `32` |
| RTX PRO 6000, native `NVFP4`, BF16 KV and dense | 32,768 / 512 | `7,600.7 tok/s` | `7,310.1 tok/s` | `0.962×` | `0` | `32` |
| Tesla V100, 9 GB EXL3 (FP8 pack), `--kv-fp8 --dense-fp8` | 16,384 / 2,048 | `964.6 tok/s` | `2,933.2 tok/s` | `3.041×` | `199,173` | `16` |
| Tesla V100, 9 GB EXL3 (FP8 pack), `--kv-fp8 --dense-fp8` | 63,488 / 2,048 | `895.2 tok/s` | `2,394.1 tok/s` | `2.674×` | `199,590` | `32` |
| Tesla V100, native `NVFP4`, `--kv-fp8` | 16,384 / 2,048 | `2,723.6 tok/s` | `2,736.9 tok/s` | `1.005×` | `0` | `32` |
| Tesla V100, native `NVFP4`, `--kv-fp8` | 63,488 / 2,048 | `2,219.5 tok/s` | `2,263.9 tok/s` | `1.020×` | `0` | `32` |
| Tesla V100, native `NVFP4`, `--kv-fp8` | 32,768 / 512 | `1,450.3 tok/s` | `1,472.6 tok/s` | `1.015×` | `0` | `32` |

- **Settings.** These rows are not at the settings of the 64K table above (`ingine-bench --dense-fp8 --kv-fp8 --spec … --long-prompt 64000`): the RTX PRO 6000 rows use BF16 KV and BF16 dense layers, the prompts are exact lengths, and each figure is a single timed run, with the two builds run in separate processes. On the RTX PRO 6000 the new build ran its lengths in turn in one process per checkpoint (16,384 first), while each previous-build figure came from its own process; outputs stayed identical, and the 63,488 and 32,768 timings were therefore taken on an already-used model. They are a before-and-after pair at one setting and do not replace any row of that table; the best RTX PRO 6000 prefill listed there is still `11,806 tok/s` at 64K with the 10 GB pack.
- **RTX PRO 6000.** The gain is on the 9 GB EXL3 checkpoint, with output logits identical to the previous build. The native checkpoint gained `1.044×` at 16,384 tokens and was slower at 63,488 tokens (`0.960×`) and at 32,768 tokens with 512-token chunks (`0.962×`), also with identical logits.
- **Tesla V100, EXL3: faster, and no longer identical.** The logits differ from the previous build's at both lengths (largest difference `1.767` and `2.312`, KL `1.904e-3` and `4.701e-3`; the top token and the top five are the same). At 16,384 tokens the greedy continuation departs after 16 tokens; at 63,488 all 32 match. The native checkpoint on the same card is unchanged to the bit. The cause of the EXL3 difference is not established. The pull request suggests that reordered arithmetic can flip near-tied choices among the top-8 experts, as a hypothesis for the drift of its optional Split-K path; no per-visit router trace supports it, and it has not been tested for this path either.
- **Reused model on the Tesla V100.** The 63,488-token and 32,768-token V100 rows come from stand-alone runs. Loading the model once and running 16,384 then 63,488 tokens under `--kv-fp8` changes the 63,488-token output on the previous build too (4 of 32 tokens match its own stand-alone run), so that sequence is not used for the comparison.
- **Optional Split-K attention** (`INGINE_PREFILL_ATTN_SPLIT_K=auto`) is off by default. With it on, at 32,768 tokens and 512-token chunks the logits are no longer identical (`194,162` of 200,058 differ on the RTX PRO 6000, `198,840` on the Tesla V100; all 32 greedy tokens match on both) and the speed was `0.963×` and `1.051×` the previous build.

### Thermal-sparse drafting (merged in PR #66, measured before the merge)

With drafting, a small draft model proposes several tokens per round and the full model checks them, so the output is the full model's whenever the check is exact. Branch `feat/unified-cuda-1034` at `e5b7ab6` lets the DFlash2 draft model attend to a selected 512, 1,024 or 2,048 tokens of the context instead of all of it: 16-token pages are ranked by an attention score kept during prefill and checking, and the first and most recent pages are always kept. The full model's check is not changed. The branch was merged into `main` in [PR #66](https://github.com/Atlas3DSS/atlas-ingine/pull/66) (merge commit `303703a`, 2026-11-28). The figures below were measured at `e5b7ab6`; the merge contains that commit and two later ones, and nothing here has been re-measured on merged `main`.

One RTX PRO 6000, 9 GB EXL3 checkpoint with the DFlash2 draft model, BF16 KV and BF16 dense layers, exact-length prompts, 128 generated tokens, one run per cell. Another job was using about 32 GiB of the same card. Cells are decode `tok/s`, with tokens produced per round in brackets.

| Context | Plain decoding | Stock DFlash2 | Thermal, 512 | Thermal, 1,024 | Thermal, 2,048 |
|---:|---:|---:|---:|---:|---:|
| 4,096 | `79.51` | `192.40` (`4.300`) | `248.63` (`5.609`) | `249.93` (`5.609`) | `240.93` (`5.375`) |
| 16,384 | `102.23` | `231.14` (`4.300`) | `483.02` (`5.375`) | `232.64` (`5.375`) | `441.53` (`5.160`) |
| 63,488 | `65.68` | `219.15` (`4.161`) | `211.41` (`5.375`) | `265.08` (`5.375`) | `204.83` (`5.160`) |

- **Output.** All three stock DFlash2 runs produced the same 128 tokens as plain decoding, and all nine thermal runs produced the same 128 tokens as stock DFlash2: 12 of 12 comparisons identical.
- **Tokens per round.** Every thermal run needed fewer rounds than stock (23 to 25 against 30 or 31), a gain of `+0.860` to `+1.309` tokens per round.
- **Speed is not settled.** At 63,488 tokens the 1,024-token setting ran at `265.08 tok/s` against `219.15` for stock (`+21.0 %`), and the other two settings were slower than stock (`211.41` and `204.83`, `-3.5 %` and `-6.5 %`). At 16,384 tokens two settings measured about twice stock and the third measured the same as stock (`232.64` against `231.14`). The plain-decoding column is not ordered by context length either. Each drafting cell is one generation lasting `0.26` to `0.66 s` on a shared card, so these figures do not establish a speed-up or its size.
- **A second configuration did not pass the same check.** On one rented B300 (commit `f61dc8b` of a later development branch, which contains `e5b7ab6`; `f61dc8b` itself is not in `main`), with the native `NVFP4` checkpoint and `--dense-fp8 --kv-fp8`, stock DFlash2 drafting matched plain decoding on only `54`, `36` and `65` of 128 tokens at 4,096, 16,384 and 63,488 tokens. The thermal runs matched stock drafting at 4,096 tokens (`128/128`) and not at the other two lengths (`36` and `65` of 128); at those two lengths they matched plain decoding `128/128`. The run's report attributes the stock mismatch to rounding in FP8 batched checking; that has not been tested separately. No speed from that run is published here, because the outputs being timed were not the same text.
- **Scope.** Identical output is shown for the 9 GB EXL3 checkpoint with BF16 KV on an RTX PRO 6000. With the native checkpoint and FP8 KV on a B300, drafting was not identical to plain decoding. Which of the card, the checkpoint and the KV format accounts for that has not been separated.

### Tesla V100 (`sm_70`): matched test, load, multi-GPU, and other engines' published figures

![Inkling-2-Mini on the Tesla V100: a matched test against StrataEngine, and atlas-ingine beside published figures from NInfer, StrataEngine, Lapilli, llama.cpp, DGX Spark and a P100 reference](docs/media/v100_inkling2mini_all_engines.png)

Measured 2026-11-25 on Tesla V100-PCIE-32GB cards with [knapcio/speedbench](https://github.com/knapcio/speedbench) at `e95a638` (native `NVFP4+MXFP8`, `--dense-fp8 --kv-fp8`, built-in DSpark for single-stream speedbench and cold prefill, no drafting for the concurrent prose runs). These runs used a pre-merge build of the Volta prefill/batch kernels and have not been repeated on current `main`.

**Matched test against StrataEngine** (2026-11-26; the same Tesla V100-PCIE-32GB, speedbench-v1 prose prompts over HTTP, 256 output tokens, thinking off, two rounds, 0 failed requests in every arm). StrataEngine is release `v0.2.22` (engine `0.1.69`) with its SQ-20 pack from the [card at `04996a1e`](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/blob/04996a1e2c45009b6a04f2af126cb6bdb2ba3587/README.md), `--parallel 64 --kv fp8`. atlas-ingine is the same pre-merge build as above (native `NVFP4+MXFP8`), not `main` after the Volta decode change.

| Arm | `c=1` | `c=8` | `c=16` | `c=64` | First token at `c=64`, median / p95 | Cold 10,131-token prompt |
|---|---:|---:|---:|---:|---:|---:|
| atlas-ingine, no drafting, `--max-batch 64` | `44.65` | `142.36` | `204.18` | `463.37` | `6.73 s` / `6.77 s` | — |
| atlas-ingine, `--spec`, one slot | `59.17` | — | — | — | — | `2,648 tok/s` (`3.83 s`) |
| StrataEngine SQ-20, `--draft off` | `55.62` | `138.14` | `170.34` | `258.18` | `1.30 s` / `16.85 s` | `1,259 tok/s` (`8.05 s`) |
| StrataEngine SQ-20, drafting on | `45.09` | `138.93` | `169.34` | `258.59` | `1.16 s` / `16.72 s` | `651 tok/s` (`15.57 s`) |

Throughput is aggregate `tok/s`. atlas-ingine is ahead at 16 and 64 requests (`1.20×` and `1.79×`) and on the cold prompt (`2.1×` with Strata's drafting off); the two are level at 8. StrataEngine is ahead for one request without drafting (`55.62` against `44.65`) and starts most replies sooner at 64 (median first token `1.2–1.3 s` against `6.7 s`), while its slowest requests wait longer (p95 `16.7 s` against `6.8 s`). The cold-prompt figure is one request per arm, timed end to end including 32 output tokens. StrataEngine's SQ-10 pack with drafting failed 3 of 3 starts on this card (`CUDA error 9`), so it has no row.

| Setup | speedbench full, `c=1` (geomean) | Prose, 16 concurrent | Highest load measured (prose, 0 failed) | Cold prefill, 8K |
|---|---:|---:|---:|---:|
| 1× V100 (`--max-batch 64` for concurrent prose) | `72.8 tok/s` | `204.2 tok/s` | `463.4 tok/s` at `c=64` | `2,900 tok/s` |
| 4× V100, `TP4+EP4` (`--max-batch 128` for concurrent prose) | `102.2 tok/s` | `369.9 tok/s` | `1,146.2 tok/s` at `c=128` | `3,854 tok/s` |
| 4× V100, four independent replicas | — | `387.9 tok/s` | `1,808.1 tok/s` at `c=256` | — |

On one card, 64 concurrent high-effort requests of 4,096 tokens exceeded the KV pool: 49 of 64 failed. The `c=128` and `c=256` rows are four-card capacity figures on this prose workload, not comparisons with another engine.

Published V100 and P100 figures from other projects, on their hardware, quants, and prompts (not re-measured here):

- **[ashalliants/ninfer-3090](https://github.com/ashalliants/ninfer-3090)** ([`docs/tesla-v100.md` at `8ea67ce`](https://github.com/ashalliants/ninfer-3090/blob/8ea67ce616c481592d3016291043ed5143c9065b/docs/tesla-v100.md); Tesla V100 32 GB at 200 W, byte-exact repack of Unsloth `UD-Q8_K_XL`, INT8 KV): `78.0 tok/s` plain and `94.3 tok/s` with DSpark (12-chat average, 262,144 max context with vision), `198.2 tok/s` aggregate at 8 concurrent (the highest it publishes), prefill `2,727 tok/s` at 8K with `--prefill-chunk 8192` at 131,072 max context (`2,170` at its default chunk). **NInfer's published figures are higher at 8 users:** ours is `142.2 tok/s` at `c=8` on the pre-merge build. For one request, `main` after the Volta decode change measures `100.4 tok/s` plain and `123.3 tok/s` chat with `--spec` on `ingine-bench`'s short prompts (the earlier build: `81.0` chat at 64K, `44.7` plain over HTTP); prompts and context differ from NInfer's, so this is not a matched result. atlas-ingine's 8K prefill is `2,900 tok/s` against `2,727`; NInfer publishes no four-card or 1,048,576-token figures.
- **[StrataEngine Hugging Face card at `04996a1e`](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/blob/04996a1e2c45009b6a04f2af126cb6bdb2ba3587/README.md)** (Tesla V100 32 GB, its SQ-20 and SQ-10 packs, thinking off, draft decoding on for single requests; prompts, output length, and context not stated): `70.5 tok/s` for one request, `2,287 tok/s` prefill on SQ-20, and **`990.1 tok/s` (SQ-20) and `676.0 tok/s` (SQ-10) across 64 simultaneous requests**. Our `463.4 tok/s` at `c=64` is on a different workload (speedbench prose, native `NVFP4`, no drafting). On that workload the same SQ-20 pack measured `258.6 tok/s` at `c=64` in the matched test above; we did not reproduce its published workload.
- **[Lapilli Inkling port](https://github.com/chris83-dev/lapilli-v100/blob/f9b7dd093a9ff018bc68f177f81a1d27d3ffec91/docs/community/inkling2-mini.md)** (`f9b7dd0`; V100 PCIe 32 GB, official NVFP4 experts, no drafting): `69 tok/s` decode, `850 tok/s` on a short prompt.
- **[`llama.cpp`, realugbun `inkling2-speed` fork README](https://github.com/realugbun/llama.cpp/blob/2eb2530ec4da/README.md)** (`2eb2530`; V100 32 GB, Unsloth `UD-Q4_K_XL`): `50.7 tok/s` and `1,185 tok/s` (`pp512`) on the fork, `32.0` and `725` on mainline as measured there.
- **[knapcio DGX Spark recipe](https://github.com/knapcio/Inkling-2-Mini-4x-DGX-Spark-TP4)** (`c0f5f1c`; GB10 `sm_121`, SGLang, DFlash2 draft model, BF16 KV; same speedbench): speedbench full `40.6` (1 Spark, stock), `73.34` (1 Spark, tuned), `152.97` (4 Sparks, tuned); prose at 16 concurrent `186.2` / `288.3` / `572.6 tok/s`. One V100 matches a tuned Spark at `c=1`; four tuned Sparks are ahead of four V100s at equal load.
- **[iammrduncan/tensorless](https://github.com/iammrduncan/tensorless)** (`11df9a5`; Tesla P100 16 GB, 12.8 GB quant on a `llama.cpp`-based engine, draft recipe): `28.5 tok/s` decode, `240 tok/s` prefill at about 4K, against the P100 `atlas-10g` 16K row above (`20.2` / `22.9 tok/s`, `282 tok/s`). The [StrataEngine card](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/blob/04996a1e2c45009b6a04f2af126cb6bdb2ba3587/README.md) lists a Tesla P100 16 GB on its SQ-10 pack at `35.0 tok/s` decode, `223 tok/s` prefill, and `136.9 tok/s` across 32 requests (thinking off).
- No V100 figures were found for Project Maya or upstream `satellitedown/ingine`.

## Physical GPU measurements with the 9 GB checkpoint

The additional sweep measured 25 physical GPU models using the [EXL3 9 GB FP8 pack](https://huggingface.co/Atlas3D/Inkling-2-Mini-atlas-exl3-9g-fp8-ingine/tree/6a118e83ac566f4b908f777e27a4bb9afc35a12e).
All 25 produced decode measurements at 16K KV allocation; 23 did so at 64K allocation.
These are `ingine-bench` built-in short-prompt decode rates, in tokens/s, with separate synthetic prefill measurements.
The allocation is 16,384 or 65,536 tokens; the synthetic prefill is 16,000 or 64,000 tokens.
GPU names and VRAM below come from physical `nvidia-smi`, not provider offer descriptions.
The 6 GB cards use `--atlas-6g` with `--spec` omitted; every row identifies its 16K drafting mode.

![Inkling-2-Mini on 25 NVIDIA cards from 6 GB to 48 GB: chat and code tokens per second at 64K allocation](docs/media/consumer_gpu_sweep_25_cards.png)

| Physical GPU | nvidia-smi VRAM (MiB) | 16K allocation: chat / code | 64K allocation: chat / code, --spec | 64K allocation: chat / code, drafting off |
| --- | --- | --- | --- | --- |
| NVIDIA GeForce RTX 5090 | 32,607 | 484.48 / 617.78 (`--spec`) | 484.63 / 618.00 | 203.60 / 203.60 |
| NVIDIA GeForce RTX 5080 | 16,303 | 283.54 / 361.68 (`--spec`) | 283.12 / 360.83 | 158.33 / 158.34 |
| NVIDIA RTX PRO 4500 Blackwell | 32,623 | 259.44 / 327.70 (`--spec`) | 258.34 / 326.41 | 145.82 / 145.40 |
| NVIDIA GeForce RTX 5070 Ti | 16,303 | 226.02 / 331.63 (`--spec`) | 223.69 / 331.17 | 137.56 / 138.47 |
| NVIDIA GeForce RTX 4080 | 16,376 | 216.22 / 321.43 (`--spec`) | 216.16 / 321.23 | 132.86 / 132.97 |
| NVIDIA GeForce RTX 4070 Ti SUPER | 16,376 | 197.61 / 202.26 (`--spec`) | 197.51 / 202.16 | 107.16 / 107.19 |
| NVIDIA RTX PRO 4000 Blackwell | 24,467 | 173.02 / 246.27 (`--spec`) | 171.59 / 249.13 | 113.27 / 112.31 |
| NVIDIA GeForce RTX 5070 | 12,227 | 168.72 / 247.84 (`--spec`) | 168.54 / 247.34 | 124.95 / 124.95 |
| NVIDIA GeForce RTX 4070 | 12,282 | 150.51 / 220.24 (`--spec`) | 150.00 / 219.57 | 93.36 / 93.48 |
| NVIDIA GeForce RTX 5060 Ti | 16,311 | 142.42 / 192.83 (`--spec`) | 142.29 / 192.88 | 101.73 / 101.71 |
| NVIDIA GeForce RTX 4060 Ti | 16,380 | 108.00 / 115.77 (`--spec`) | 107.92 / 115.65 | 61.37 / 61.38 |
| Quadro RTX 8000 | 49,152 | 89.51 / 135.36 (`--spec`) | 89.63 / 135.45 | 79.89 / 79.88 |
| NVIDIA RTX A4000 | 16,376 | 84.01 / 109.51 (`--spec`) | 83.16 / 108.09 | 61.19 / 60.46 |
| NVIDIA GeForce RTX 3060 | 12,288 | 69.69 / 83.83 (`--spec`) | 69.62 / 83.83 | 48.43 / 48.23 |
| NVIDIA GeForce RTX 2060 | 12,288 | 59.23 / 71.34 (`--spec`) | 58.88 / 71.05 | 39.13 / 39.04 |
| NVIDIA GeForce RTX 3080 | 10,240 | 49.80 / 51.87 (`--spec`) | 56.11 / 66.06 | 58.08 / 57.93 |
| Tesla T4 | 15,360 | 47.38 / 62.22 (`--spec`) | 46.64 / 61.37 | 36.55 / 36.43 |
| NVIDIA GeForce RTX 3060 Ti | 8,192 | 36.75 / 41.84 (`--spec`) | 30.70 / 35.25 | 39.93 / 40.48 |
| NVIDIA GeForce RTX 3070 | 8,192 | 36.52 / 43.38 (`--spec`) | 30.13 / 36.31 | 42.03 / 42.43 |
| NVIDIA L4 | 23,034 | 35.29 / 43.60 (`--spec`) | 34.17 / 42.57 | 24.47 / 24.04 |
| NVIDIA GeForce RTX 5060 | 8,151 | 27.63 / 33.87 (`--spec`) | 21.87 / 27.20 | 34.39 / 34.84 |
| NVIDIA RTX A2000 | 6,138 | 28.40 / 28.14 (drafting off) | Drafting unsupported | 26.59 / 26.73 |
| NVIDIA GeForce GTX 1080 Ti | 11,264 | 18.84 / 21.77 (`--spec`) | Unavailable (command rejected) | Unavailable (command rejected) |
| NVIDIA GeForce GTX 1660 | 6,144 | 10.66 / 10.54 (drafting off) | Drafting unsupported | Timeout |
| NVIDIA GeForce RTX 3050 | 6,144 | 10.75 / 10.85 (drafting off) | Drafting unsupported | 9.38 / 9.99 |

![25-card sweep limits: drafting slower on 8 GB cards, long-context needle results, and recorded failures](docs/media/consumer_gpu_sweep_limits.png)

At 64K allocation, plain decoding beat drafting on all three measured 8 GB cards:
RTX 3070 (42.03 vs 30.13 chat tokens/s), RTX 3060 Ti (39.93 vs 30.70), and RTX 5060 (34.39 vs 21.87).
Additional expert transfers across the VRAM/PCIe boundary are an unmeasured explanation, not a profiled result.

The RTX 4070 Ti SUPER and RTX 3060 each passed a 1,048,576-token target with 1,048,480 fresh document tokens and 3/3 needles.
The RTX 2060 and RTX 3070 passed a 262,144-token target in a 1M allocation; their larger runs were deferred by the time cap.
Other policy-skipped runs are explicitly `one_m_skipped_by_policy`.
GTX 1080 Ti primary 64K commands were rejected, and sidecar retries timed out; GTX 1660's 64K plain run timed out.

See [full methodology, separate prefill rates, revisions, long-context outcomes, and failed bookings](docs/consumer_gpu_911_benchmarks.md).

## 1,000,000-Token Context (6 GB to 96 GB Silicon)

![1,000,000-Token Context Across 6 GB to 96 GB NVIDIA GPUs](docs/media/one_million_tokens.png)

Using Q4_0 full-attention KV caching (`--kv-q4`), 3-tier paged KV (`VRAM -> pinned host RAM -> NVMe`), bulk-DMA prefetching, and our EXL3 9 GB checkpoint ([`Atlas3D/Inkling-2-Mini-atlas-exl3-9g-fp8-ingine`](https://huggingface.co/Atlas3D/Inkling-2-Mini-atlas-exl3-9g-fp8-ingine), `0.000000` KL bit-identical to runtime `--dense-fp8`), `atlas-ingine` serves **1,048,576-token (1M)** contexts from **physical 6 GB cards** up to **96 GB workstations** with **100% zero-shot Needle-in-a-Haystack recall** (10%, 50%, 90% depth, scored strictly on exact final answer tokens):

| GPU & Configuration | Branch / Commit | Peak VRAM | 1M Prefill | Decode @ 1M | Needle Recall | Notes |
|---|---|---:|---:|---:|---:|---|
| **RTX 2060 6 GB** (Physical 6 GB, 2019 Turing `sm_75`) | `feat/kvq4-elastic-9g @ 8b92ef5` | **`5,346 / 6,144 MiB`** (`0.402 GiB` free) | `40.5 tok/s` (`6.87 h`) | `0.20 tok/s` | **`3/3` (100%)** | `INGINE_ACT_FP16=ON`, `15.5 GB` host RSS, `SWAP=0`, PCIe Gen3 x8 (works, slow at 1M) |
| **RTX A2000 6 GB** (Physical 6 GB, 2021 Ampere `sm_86`) | `feat/kvq4-elastic-9g @ 8b92ef5` | **`5,334 / 6,138 MiB`** (`0.445 GiB` free) | **`240.5 tok/s`** (`69.3 min`) | **`1.71 tok/s`** | **`3/3` (100%)** | 6g oracle `17/17` PASS; `15.46 GB` host RSS, `SWAP=0`, PCIe Gen4 x16 |
| **RTX 3090 (`<=6 GB` mode, `sm_86`)** | `feat/kvq4-elastic-9g @ 8b92ef5` | **`5,492 MiB`** | **`245.1 tok/s`** | `0.60 tok/s` | **`3/3` (100%)** | Devbox PCIe Gen4 x4 slot; `SWAP=0` |
| **RTX 3090 (`<=12 GB` paged, `sm_86`)** | `feat/kvq4-elastic-9g @ f9c8da5` | **`10.79 GiB`** | **`566.6 tok/s`** | `0.52 tok/s` | **`6/6` (100%)** | `262K` (`1,614.4` / `2.93 tok/s`) + `1M`; PCIe Gen4 x4; `SWAP=0` |
| **RTX 4090 (`<=12 GB` paged, `sm_89`)** | `feat/kvq4-elastic-9g @ a3513b6` | **`10.63 GiB`** | **`1,338.1 tok/s`** | `1.25 tok/s` | **`9/9` (100%)** | `262K` (`3,174`) + `524K` (`2,092`) + `1M` (`1,338.1 tok/s`) |
| **RTX 3090 24 GB (Resident Q4 KV)** | `feat/kvq4-elastic-9g` | **`17.70 GiB`** (`18.62 GiB` w/ prefiller) | **`673.2 tok/s`** | **`29.23 tok/s`** | **`9/9` (100%)** | `4.67 GiB` free VRAM; `9.00 GiB` Q4_0 KV; `262K` + `512K` + `1M` |
| **RTX 4090 24 GB (Resident Q4 KV)** | `main` (`2050ba4`) | **`17.94 GiB`** (`18.86 GiB` w/ prefiller) | **`1,206.5 tok/s`** | **`52.92 tok/s`** | **`3/3` (100%)** | Full 1M resident on single 24 GB consumer card |
| **Tesla V100-PCIE 32 GB (2017 Volta `sm_70`, Native Resident)** | `main` (`2050ba4` / `8b92ef5`) | **`27,846 MiB`** (`26.885 GiB` w/ prefiller, `4.543 GiB` free) | **`119.4 tok/s`** (`2.33 h`) | **`17.13 tok/s`** | **`3/3` (100%)** | **Full native `NVFP4+MXFP8` + 9 GiB Q4_0 KV 100% resident in HBM2** (`INGINE_ACT_FP16=ON`, `615.6 MB` host RAM, `SWAP=0`, `47°C` max) |
| **RTX PRO 6000 96 GB (Live Server)** | `main` (`--max-ctx 1048576 --kv-fp8`) | **`39.8 / 97.9 GiB`** (`57.5 GiB` free) | Live continuous | **`629–719 tok/s`** | Live vision climb | Native `NVFP4+MXFP8`, vision + `--spec` enabled (see video below) |

- **1M Atomic Disk KV Checkpoint & Resume (`main @ 2050ba4`):** Streaming `O(1)` (~4.5 MiB buffer) atomic (`tmp -> fsync -> rename`) disk checkpoint/resume verified bit-identical (**`0.000000` KL, `0.000000` max logit diff, `17/17` top-1**) across resident Q4, 3-tier paged Q4, and cross-mode (`save resident -> load paged`), with loud SHA-256 prompt-prefix mismatch rejection and a real multi-process `SIGTERM` stop → `0.93 s` resume (timed on a `17,408`-token / `318 MiB` checkpoint inside a `32,672`-token test, not a full 1M restore; `--kv-ckpt-path`, `--kv-ckpt-every`, `--kv-ckpt-resume`).
- **8-Needle MRCR Long-Context (`256K–512K`, RTX PRO 6000 FP8 KV):** Across 100 eight-needle samples in 262,144–524,288-token bins (`0` errors, `9,808.44 s`), Inkling-2-Mini scored **`48.5%`** (`80/100` prefix matches; full breakdown at [monkeyalignment.com/benchmarks/engine.html](https://monkeyalignment.com/benchmarks/engine.html)).

### 2,097,152 and 5,000,000 tokens in bounded GPU memory (development build, not merged)

The rows above keep the KV cache of every token. This test keeps a window of at most 65,536 tokens of KV on the card. As text leaves the window, facts are written to a Verified Ledger and the evicted 256-token KV pages are parked in host RAM; a question can bring back up to 8 of them. The input is one 5,000,000-token synthetic stream with planted records, from our own generator, fixed before the run together with the pass rule. Twenty-four questions are asked at each of four lengths. The model is Inkling-2-Mini with the native `NVFP4+MXFP8` checkpoint (`--dense-fp8`, 2,048-token prefill chunks, FP8 KV in the window and Q4_0 KV for parked pages). On the Tesla V100 one process ran the six configurations in turn on one card; on the RTX PRO 6000 six rented machines ran one configuration each. The code is on a development build that is not merged into `main` and is not in this repository yet.

The 5,000,000-token memory test (#1021 v2) failed the pass rule that was frozen before the run, on both platforms tested (Tesla V100 and RTX PRO 6000). Each checkpoint asks 24 questions: 12 exact-recall, 6 multi-hop and 6 dead-end. The rule applies to the configuration with the repulsor. At 5M that configuration answered 22 of 24 on each platform. It missed the multi-hop floor on both (4 of 6 against a floor of 5), and on the V100 it scored one below its matched random control (22 against 23; the two tied at 22 on the PRO 6000). It gave the same wrong answer to the same multi-hop question on both platforms, where the ledger-only configuration and the control answered correctly.

The ledger-only configuration (Verified Ledger with evicted KV pages parked in host RAM, no repulsor) has no pass rule of its own in v2. It answered 24 of 24 at 262K, 1M and 2M on both platforms, and 23 of 24 (V100) and 22 of 24 (PRO 6000) at 5M, the same as the random control on each platform. Measured GPU memory in use stayed at 18.96 GiB (V100) and 19.20 GiB (PRO 6000) from 262K to 5M, with 43.31 GiB of pages parked in host RAM at 5M. At 5M the FIFO baseline answered 0 of 24 and the H2O_SnapKV baseline 12 of 24 (V100) and 13 of 24 (PRO 6000). Both baselines used no host RAM, so this is not a matched-memory comparison.

The two platforms used the same inputs but separately fitted repulsor directions, and their outputs were not identical. The scoring and its reproduction were internal checks; there is no external reproduction. Follow-up work is separate from this frozen result: a full-evidence dense BF16 reference at 5M, a causal replay of the repeated multi-hop regression, and baselines given the same host RAM.

Questions answered of 24, as Tesla V100 / RTX PRO 6000:

| Configuration (name in the result files) | Host RAM for parked pages | 262,144 | 1,048,576 | 2,097,152 | 5,000,000 |
|---|---|---:|---:|---:|---:|
| Dense reference, all KV on the card (`C0_DenseReference`) | none | `24` / `24` | not run | not run | not run |
| FIFO window (`Arm1_FIFO`) | none | `3` / `2` | `0` / `0` | `0` / `0` | `0` / `0` |
| H2O_SnapKV (`Arm2_H2O_SnapKV`) | none | `14` / `14` | `13` / `12` | `13` / `15` | `12` / `13` |
| Ledger-only (`Arm3_Thermal_Ledger_DeepMetal`) | `1.77`, `8.75`, `17.89`, `43.31 GiB` | `24` / `24` | `24` / `24` | `24` / `24` | `23` / `22` |
| Ledger with repulsor (`Arm4_Full_Thermal_Repulsor`) | same | `24` / `24` | `24` / `24` | `24` / `24` | `22` / `22` |
| Random-direction control for the repulsor (`Arm4_MatchedRandomControl`) | same | `24` / `24` | `24` / `24` | `24` / `24` | `23` / `22` |

- **At 2,097,152 tokens** the ledger-only configuration answered 24 of 24 on both cards with `18.96 GiB` (Tesla V100) and `19.20 GiB` (RTX PRO 6000) of GPU memory in use, weights included, and `17.89 GiB` of KV pages parked in host RAM. The repulsor variant and its random control scored the same at every length through 2M, so the test shows no gain from the repulsor there. The dense reference used `21.87` and `22.13 GiB` at 262,144 tokens, the only length it ran at on these two cards.
- **Margins at 5M.** The ledger-only configuration is `+23` over FIFO and `+11` over H2O_SnapKV on the Tesla V100, and `+22` and `+9` on the RTX PRO 6000, against baselines that had no host RAM.
- **Size of the test.** One run per card and 24 questions per length, so a difference of one or two questions is not a finding. The two cards also differ from each other at 5M (`23` and `22`).
- **Dense reference on a larger card.** A dense run with uncompressed BF16 KV on one rented B300 answered 24 of 24 at 262,144, 1,048,576 and 2,097,152 tokens, with `152.76 GiB` of KV state allocated and `171.05 GiB` of GPU memory in use, and was stopped by its time limit at 2,263,040 tokens. The dense reference and the memory arms agree (24/24) through 2M; no dense reference exists at 5M. The dense run differs from the ledger-only configuration in card and in KV precision as well as in keeping every token.
- **Time.** Prefill rates and time per question are in the [next section](#speed-as-the-context-fills-what-is-measured). No decode speed was recorded in this test.

### Six lengths to 5,000,000 tokens (development build, not merged)

![Six strips of 24 answers per card at 262K, 1M, 2M, 3M, 4M and 5M tokens, with decode speed and memory beside them](docs/media/silicon_5m_ladder_1033.png)

The same bounded-window configuration as the section above (at most 65,536 tokens of KV on the card, older pages parked in host RAM, up to 8 brought back per question), run at six lengths on eight cards under a rule fixed before the runs. Page selection uses the question, the idea of [QUEST](https://proceedings.mlr.press/v235/tang24l.html) (Tang, Zhao, Zhu, Xiao, Kasikci and Han, ICML 2024, PMLR 235; [code](https://github.com/mit-han-lab/quest)), with a different scoring rule. Quest keeps the whole KV cache and loads only the selected pages for attention; this build parks pages outside the window in host RAM. No comparison with Quest was run.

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

- Four of the six cards that ran 5,000,000 tokens answer 24 of 24 there; the A100 and the RTX 3090 answer 23 each. The TITAN RTX stopped at its time limit after 3M and the RTX 4090 stopped when host memory ran out after 4M; the lengths above were not run. Exact recall 540 of 540, dead-end 270 of 270, multi-hop 240 of 270.
- The rule defines clean lengths and sets no acceptance threshold. Only the 4M and 5M questions are unseen. One run per card, internal checks, no baseline arm.
- The limits and an observation made after the runs are in the [report](docs/FIVE_MILLION_SILICON_LADDER.md).
- Result / re-grade file sha256: Tesla V100 `af2293cb547a` / `9e9746b689c1`; TITAN RTX `3e584c0a6994` / `cfd056dfdc72`; A100 `2781ed2819c3` / `f2db170800c9`; RTX 3090 `fe2ca1b080db` / `1ce64df39ba1`; RTX 4090 `e0a4c05ea77e` / `972b98acd7a1`; H100 `73f74a68b7ff` / `0c9d6d0920ec`; RTX 5090 `418944374d68` / `4bd8ed9654ea`; RTX PRO 6000 `afd0f4346866` / `c2e046a1f13a`.

### Past 5,000,000 tokens on one Tesla V100 32 GB (development build, not merged)

The same bounded-window configuration (at most 65,536 tokens of KV on the card in FP8, older pages parked in host RAM in Q4_0, host RAM limit 250 GiB) on one Tesla V100-PCIE-32GB with a sealed question set built for these lengths, development build `ab6a10c0`, one run.

| Length | Right answers of 24 | Decode, tok/s (tokens active) | GPU memory in use | Parked pages in host RAM |
|---|---|---|---|---|
| 5 million tokens | 24 | 71.84 (58,176) | 18.95 GiB | 43.5 GiB |
| 10 million tokens | 24 | 76.05 (45,696) | 18.95 GiB | 87.7 GiB |
| ran to 16 million tokens | 22 | 71.63 (58,624) | 18.95 GiB | 140.4 GiB |
| ran to 20 million tokens | 22 | 72.61 (55,552) | 18.95 GiB | 175.7 GiB |
| ran to 24 million tokens | 22 | 73.34 (53,504) | 18.95 GiB | 210.9 GiB |

- 114 of 120 answers. The highest length with every answer right is 10 million tokens. All six misses are multi-hop questions.
- Each added length adds sibling memos, so misses at longer lengths are not attributed to length alone.
- 28 million tokens was not run: copy-off was blocked by a directory permission change (operator error).
- 873 page checksums were checked and 0 failed. The decode figure is a 128-token probe on the active window, not on the whole context.
- One run on one card, questions from our own generator, checked internally with the frozen scorer. No dense run and no other engine has a figure at these lengths on one Tesla V100 in our records.
- Re-grade file sha256 `7aff92ed318a`.

### Speed as the context fills: what is measured

A dense KV cache makes each new token read the keys and values of every earlier token, so the work per token grows with the context. A bounded window reads at most the window. That is the design intent of the configuration above; the tables list the measurements that bear on it. Each row is its own series: rows on different cards, checkpoints or KV formats are not points of one curve.

Prefill rate over the whole prompt, `tok/s`:

| Series | Card | KV | 262,144 | 1,048,576 | 2,097,152 | 5,000,000 |
|---|---|---|---:|---:|---:|---:|
| Bounded window, ledger-only (development build), native checkpoint, 2,048-token chunks | Tesla V100 | window of at most 65,536 tokens in FP8, parked pages in Q4_0 | `1,965` | `1,913` | `1,906` | `1,902` |
| Same run, time to compact and park pages included | Tesla V100 | same | `1,656` | `1,556` | `1,549` | `1,546` |
| Bounded window, ledger-only (development build), native checkpoint, 2,048-token chunks | RTX PRO 6000 (rented) | same | `10,744` | `10,570` | `10,549` | `10,546` |
| Same run, time to compact and park pages included | RTX PRO 6000 (rented) | same | `5,878` | `5,405` | `5,384` | `5,537` |
| Dense reference (development build), native checkpoint, 3,072-token chunks | B300 (rented, one card) | uncompressed BF16, all on the card | `8,687` | `3,565` | `1,994` | stopped at 2,263,040 tokens |
| Dense reference (development build), native checkpoint, 2,048-token chunks | Tesla V100, same card as its row above | all on the card; format not recorded in the result file | `1,192` | not run | not run | not run |
| Dense reference (development build), native checkpoint, 2,048-token chunks | RTX PRO 6000, a different rented machine from its row above | all on the card; format not recorded in the result file | `628` | not run | not run | not run |
| Dense, one model split across four cards (`TP4+EP4`), `main` `2528f73`, native checkpoint, 2,048-token chunks | 4× Tesla V100 | FP8 keys and FP4 values for every token, all on the four cards | `2,132` | `986` | `570` | not run |
| Full Q4_0 KV, paged to host RAM, 9 GB EXL3 (`feat/kvq4-elastic-9g`) | RTX 4090 in 12 GB mode | Q4_0, paged | `3,174` | `1,338.1` (`2,092` at 524K) | not run | not run |
| Full Q4_0 KV, paged to host RAM, 9 GB EXL3 (`feat/kvq4-elastic-9g`) | RTX 3090 in 12 GB mode | Q4_0, paged | `1,614.4` | `566.6` | not run | not run |

The bounded-window figures are the stream length divided by the logged prefill seconds up to each length. The 5,000,000-token column belongs to the run whose pass rule failed (above). The `628 tok/s` dense figure on the RTX PRO 6000 is lower than the Tesla V100's and is not explained. The four-card dense row is the prompt length divided by the time to the first token, at 262,258, 1,049,520 and 2,099,185 prompt tokens (`123 s`, `1,065 s` and `3,681 s`); one run, result file sha256 `035ec2a91420`.

Decode speed, `tok/s`:

| Series | Card, checkpoint, KV and settings | Measured points |
|---|---|---|
| Upstream `satellitedown/ingine`, its own published figures, not re-measured here | RTX 5090, native `NVFP4+MXFP8`, KV format not stated, 262K profile, DSpark drafting, needle test | `354` at 131,443 tokens · `258` at 254,019 |
| atlas-ingine, full Q4_0 KV paged to host RAM (`feat/kvq4-elastic-9g`) | RTX 3090 in 12 GB mode, 9 GB EXL3 | `2.93` at 262,144 · `0.52` at 1,048,576 |
| atlas-ingine, plain decoding (commit `e5b7ab6`, before the merge of PR #66) | RTX PRO 6000 shared with another job, 9 GB EXL3, BF16 KV, 128 tokens, one run per length | `79.51` at 4,096 · `102.23` at 16,384 · `65.68` at 63,488 |
| atlas-ingine, full Q4_0 KV on the card, one length each | RTX 4090, RTX 3090 (9 GB EXL3) and Tesla V100 (native) | `52.92`, `29.23` and `17.13` at 1,048,576 |
| atlas-ingine, every token's KV on the cards, one model split across four cards (`TP4+EP4`), `main` `2528f73` | 4× Tesla V100, native checkpoint, FP8 keys and FP4 values, one 76-token answer per length, three planted codes found at each | `36.69` at 262,258 tokens · `16.41` at 1,049,520 · `9.41` at 2,099,185 |
| atlas-ingine, bounded window (ledger-only), development build `002edc0`, one 128-token probe per length | eight cards, native checkpoint, 262,144 to 5,000,000 tokens | median and range per card in the [ladder table](#six-lengths-to-5000000-tokens-development-build-not-merged), from `23.9` (TITAN RTX) to `241.9` (RTX PRO 6000) |
| vLLM, SGLang, Kern, `llama.cpp`, Project Maya, StrataEngine, NInfer, Lapilli | any card | no decode figure on a prompt of 262,144 tokens or more in this repository |

What these rows support:

- Three series that keep every token's KV have more than one length at one setting, and decode speed falls in all three as the context fills: upstream ingine from `354` to `258 tok/s` between 131K and 254K (its published figures), atlas-ingine with a full KV cache paged to host RAM from `2.93` to `0.52 tok/s` between 262K and 1M (paging is part of that drop), and atlas-ingine across four Tesla V100s from `36.69` to `16.41` to `9.41 tok/s` at 262K, 1M and 2M (one 76-token answer per length, one run). The shared RTX PRO 6000 series is not ordered by length and is not evidence either way.
- In the bounded configuration, GPU memory in use stayed level and prefill rate fell by 3.2 % (Tesla V100) and 1.8 % (RTX PRO 6000) from 262,144 to 5,000,000 tokens on both cards, while host RAM for parked pages grew from `1.77` to `43.31 GiB`.
- The B300 dense series is prefill, not decode, on one card at one KV precision: `8,687`, `3,565` and `1,994 tok/s` at its three lengths. Its card and KV precision differ from the bounded rows, so it is shown beside them and is not a like-for-like pair with them.
- The bounded configuration's time per question grew with the stream: a mean of `1.33`, `1.63`, `2.14` and `3.70 s` on the Tesla V100 and `0.78`, `1.00`, `1.23` and `1.79 s` on the RTX PRO 6000 at the four lengths. That is wall time for one short answer, including bringing parked pages back, and is not a decode rate.
- The ladder shows the bounded configuration's decode within 4.9 % of each card's median from 262K to 5M on the six cards that ran all six lengths (128-token probes, one run per card); from 1M to 5M the probe rate is 2.9 % to 8.1 % lower on those cards.
- The four-card dense series and the bounded rows are not a controlled pair: four cards against one, the server on `main` against the development test program, a 76-token answer against a 128-token probe, and three planted codes against 24 questions per length.
- Not measured yet, and this table is where the rows go: a dense decode series on the same single card as a bounded row at 262K, 1M, 2M and 5M (it is measured across four Tesla V100s through 2M, above), and any other engine on a prompt of 262K tokens or more on a matched card. Until they exist, this repository does not show that another engine loses more.

### NO-GO: long-document soft-token compression

![NO-GO: replacing a 4,096-token document with 64 soft tokens was faster and lost the document](docs/media/soft_token_compression_no_go.png)

This experiment failed and the method was not promoted. A ridge map replaced a 4,096-token document with 64 soft input rows for Inkling-2-Mini, tested on 64 held-out papers on one RTX PRO 6000. Both speed targets were met: prefill took `0.094x` and total time `0.399x` of the full-text run. The quality target was not: the soft tokens picked the correct title for `19/64` papers, against `64/64` for full text, `63/64` for 64 tokens of head-and-tail text, and `11/64` for a wrong-paper control. They recalled `0/192` planted records. The method is adapted from Stanford Hazy Research, "Plato's key". Full report: [monkeyalignment.com/papers/platonica.html](https://monkeyalignment.com/papers/platonica.html).

## KernelBench Level-2 Benchmarks (100 Tasks, Continual Learning & Verified Ledger)

![KernelBench Level-2 100-Task Continual Learning and Verified Ledger Results](docs/media/kernelbench_tessellation.png)

All 100 Stanford KernelBench Level-2 tasks (`423217d9`, fixed deterministic permutation `seed=20261123`), 5 iterations/task, `--effort medium`, `--max-tokens 16384`, running `atlas-ingine@901d86e` on RTX 5090 with an isolated exclusive-GPU verifier checking 5 random input seeds, a second fresh weight-state reload (anti-caching), cold & warm timings against both PyTorch eager and `torch.compile`, and automatic precomputation flagging:

| Stage & Memory Layout | Tasks | `iter1` Pass | `best5` Pass | `fast_1` (vs eager) | `fast_2` (>2× eager) | `fast_1` (vs compile) | Geomean Speedup (eager / compile) | Flagged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Stage 1: `100×1` Bare** (no cross-task memory) | 100 | `10%` (`0.10`) | `38%` (`0.38`) | `36%` (`0.36`) | `11%` (`0.11`) | `31%` (`0.31`) | `1.77×` / `1.45×` | 1 |
| **Stage 2a: `10×10` Live Continual** (verified winners) | 100 | `29%` (`0.29`) | `74%` (`0.74`) | `68%` (`0.68`) | `39%` (`0.39`) | `59%` (`0.59`) | `2.74×` / `1.92×` | 1 |
| **Stage 2b: `10×10` Verified Ledger** (+ verified repairs) | 100 | `38%` (`0.38`, 3.8× bare) | `62%` (`0.62`) | `58%` (`0.58`) | `29%` (`0.29`) | `50%` (`0.50`) | `2.76×` / `1.93×` | 2 |
| **Stage 3a: `1×100` Live Continual** (full 100-task chain) | 100 | **`49%`** (`0.49`, **4.9× bare**) | `80%` (`0.80`) | `76%` (`0.76`) | `40%` (`0.40`) | **`72%`** (`0.72`) | **`3.09×` / `2.12×`** | 3 |
| **Stage 3b: `1×100` Verified Ledger** (full 100-task chain) | 100 | `44%` (`0.44`, 4.4× bare) | **`86%`** (`0.86`, **+48 pp**) | **`80%`** (`0.80`) | **`50%`** (`0.50`, **4.5× bare**) | **`72%`** (`0.72`) | `3.04×` / `2.06×` | 2 |

#### Harness caveat for the 11-23 KernelBench table

The 11-23 harness could not build any candidate that put `#include <torch/extension.h>` in its CUDA source (`nvcc` 13.4 with torch 2.11). In the Stage 1 bare arm, 301 of the 500 stored attempts used that include: 267 ended in a compile error, 33 in a Python syntax error, and 1 caught the failed build and fell back to PyTorch. On 25 of the 100 tasks all five bare attempts used it, and none of those tasks was solved. The Stage 3 arms used the include in 18 of 500 attempts (3a) and 5 of 500 attempts (3b). The bare figures are therefore lowered by the harness, and the size of the gain under a working toolchain has not been measured. Stage 2a and 2b attempts were not counted.

- **Hidden 4-distribution RTX 3090 re-audit (TF32):** A separate stricter 4-distribution hidden re-audit on one 24 GB RTX 3090 scored **`48%`** on Stage 3a and **`52%`** on Stage 3b — kept strictly distinct from the 5-seed RTX 5090 protocol above ([monkeyalignment.com/benchmarks/engine.html#hidden-audit](https://monkeyalignment.com/benchmarks/engine.html#hidden-audit)).
- **300-Agent Parallel Swarm over Shared Verified Ledger (`4× RTX 5090`, `feat/continuous-batching @ fa4ecb9`, 3 archetypes × 100 tasks):** Running 300 concurrent agents (`minimal_launch`, `warp_vectorized`, `tile_fusion`) over a single shared SQLite Verified Ledger across 4 batched `ingine-serve` workers (`568` committed turns = `300` R1 + `268` R2 before the 3.5 h cap, `1.39M` completion tokens) solved **`45/100`** (`44%` `fast_1`, `2.24×` eager / `1.66×` compile) in Round 1 alone and **`55/100`** (`54%` `fast_1`, `25%` `fast_2`, `47%` `fast_1_compile`, **`2.36×` eager / `1.65×` compile geomean**, peak `14.28×`, **`0 / 159` precomputation flags**) cumulatively through Round 2 — producing **`159` verified winners**, **`62` verified failure-to-winner repairs** (`34` cross-agent + `28` same-agent), and speeding up `20` Round-1 winners in Round 2.
- **Exploratory A100 DEV Paired Repair-Transfer (`#805`, NVIDIA A100-SXM4-40GB, `TORCH_CUDA_ARCH_LIST=8.0`, 0 infra errors):** Across 89 disjoint Level-2 targets (`58` Attempt-1 passes, `31` eligible failures forked symmetrically under `grade1` + independent `regrade`), Treatment recovered **`21 / 31`** (`67.74%`, Wilson 95% CI `[50.14%, 81.43%]`) vs Control **`19 / 31`** (`61.29%`, `[43.82%, 76.27%]`), with `4` Treatment-only wins vs `2` Control-only wins (exact two-sided McNemar `p = 0.6875`, exploratory; `14/17` vs `12/17` on retrieval hits; all `14` no-hit pairs produced identical code including `4` empty pairs).
- **8 GB pack recovery test (`#810`, negative result):** `Inkling-2-Mini-Atlas-8G-Q20Down` (GGUF, mixed `IQ1_S`/`IQ2_XXS`/`IQ3_XXS`) against its BF16 parent on the 100 Level-2 tasks, bare and with the Verified Ledger. `98` tasks were evaluable in all four arms (indices `16` and `92` incomplete). The 8 GB pack passed `2/98` bare and `2/98` with the ledger (`2` ledger-only, `2` bare-only); the BF16 parent passed `64/98` bare and `56/98` with the ledger. The ledger restored none of the tasks that only the parent solved bare.
- **Exploratory 11-task four-arm run (RTX PRO 6000, one run per arm, 5 iterations per task):** all four arms (bare, static bank, live continual, Verified Ledger) produced a correct kernel on `11/11` tasks; `10`, `9`, `10` and `9` of 11 were more than 2× faster than the reference, with geomean speedups of `6.38×`, `6.09×`, `7.34×` and `6.80×`. No arm differs from another by more than one task, so this run does not rank the arms.
- **Blind three-arm audit on all 100 tasks (`#956`, RTX PRO 6000, one ordered run, 5 attempts per task, `--max-tokens 16384`):** a bare loop with compiler and runtime error feedback, the standard Verified Ledger, and the Verified Ledger with a kernel-inspection tool ("surgeon"), each graded afterwards by a blind audit on an exclusive card. Correct on the best of 5: `94`, `86` and `84` of 100. Correct and faster than `torch.compile`: `58`, `66` and `70`. The preregistered primary comparison, surgeon against the standard ledger, shows no measurable difference (`70` vs `66`, McNemar `p = 0.45`; speed ratio `1.076` on the 81 tasks both solved, Wilcoxon `p = 0.94`, and `1.026` without task 80, whose reference output is identically zero). Both ledger arms solved fewer tasks than the bare loop (`p = 0.021` and `p = 0.006`). The attempts behind that gap produced no code: all `358` empty attempts across the three arms (about `24%` of attempts in each) ended at the 16,384-token limit. On tasks both solved, the ledger arms' kernels were faster than the bare loop's (`1.32×` and `1.42×`, `p < 0.001`); counting an unsolved task as `1.0×` over all 100, speedups over eager PyTorch are `1.92×`, `2.47×` and `2.71×`. The blind audit rejected `2`, `3` and `0` attempts that the online checks had passed, too few to support a claim about catching invalid kernels. All statistics are descriptive. The bare loop's `94%` is far above the `38%` bare row in the table above. This run used the `satellitedown/Inkling-2-Mini-abliterated-ingine` checkpoint on an RTX PRO 6000 with error feedback between attempts and a different verifier; which of these accounts for the difference has not been established.

Other Verified Ledger evaluations with unchanged weights (central directory at [monkeyalignment.com/benchmarks/](https://monkeyalignment.com/benchmarks/)):

- **NAND2RISCV 36-stage hardware CAD course** (`bokuweb/nand2riscv@77ea3935`, 1× local Tesla V100, `$0` cloud; [interactive results](https://monkeyalignment.com/inkling/nand2riscv/)): Inkling-2-Mini (`atlas-ingine` + Verified Ledger + native vision) passed **`34/36` (`94.4%`)** (`28` Grade A, `6` Grade B, `2` unresolved: `8-1 ldu`, `8-2 stu`, mean deterministic score `90.13`, `98` attempts, `73.9 min`), including the full 32-bit RV32I CPU (`8-3 cpu5`, `24,973` NANDs) passing **`165/165`** lockstep steps and the **`3,879`-instruction FizzBuzz demo (`100/100` lines)** in headless Chromium. On the same 32 GB server GPU (with different serving engines, quantizations, and vision settings — [4-model local comparison](https://monkeyalignment.com/inkling/nand2riscv/#local-comparison)): `Tess-4.5-27B Q4_K_M` passed `32/36` (text-only), `Qwen3.8-27B-Coder390-ET Q4_K_M` passed `31/36` (vision), and `MiniCPM-V-4.7-35B-A3B Q4_K_M` passed `28/36` (text-only).
- **Loktar web and demo suite** (`loktar00/llm-test-pages` + `loktar00/demos-and-deviations`, `278/278` total tasks across Waves 1–13 on local Tesla V100s, deterministic browser verifier): **`266/278` (`95.7%`)** full pass (mean score `58.94 → 88.28`, `+29.34`) and **`273/278` (`98.2%`)** unified deterministic v2 (`W2–W13` native-v2: `250/254 = 98.4%` full / `251/254 = 98.8%` det v2; `78/78` solved streak across W10–W13; `distilled_rules_v2` 1-shot forward transfer `N=150`: `93/150 → 117/150` full / `99/150 → 128/150` det v2). The published interactive Wave 8 subset (`165/176` full, `172/176` unified det v2) is live at [monkeyalignment.com/inkling/self-repair/#loktar-testing](https://monkeyalignment.com/inkling/self-repair/#loktar-testing).
- **WebGL2 self-repair (`3/3` vs `0/3` stock) & Bijan Bowen 4-game 3D array (`4/4` vs `0/4` stock):** On 1× local V100 ([repo](ledger/examples/webgl_self_repair_showcase/README.md) · [playable website](https://monkeyalignment.com/inkling/self-repair/)), Verified Ledger + native vision repaired `3/3` targets that failed stock Attempt 0 (`3D Gaussian Splats 5.0 → 95.42`, `31-Joint Dragon 0.0 → 85.25`, `Playable Atari Arcade 46.0 → 94.2`; `18` tries, `28.2 min`). Across 3× local V100 GPUs sharing one Verified Ledger ([repo](ledger/examples/bijanbowen_4game_showcase/README.md) · [playable website](https://monkeyalignment.com/inkling/bijanbowen/)), the array solved `4/4` 3D WebGL2 games against `0/4` truncated stock runs (`Bull Run 4×4 2.0 → 95.54`, `Haunted Bowling 2.0 → 84.16`, `Skate-to-GTA 2.0 → 92.23`, `Multiplayer Racing 2.0 → 100.0`; `37` attempts, `74.8 min`). Both compare multi-turn verified repair against one-shot stock (non-equal budget).
- **BenchFlow Robo Use** (local fleet, 941 trials over two seeds; final rollup of 2026-11-26 21:42 UTC): stock passed `236/464` (`50.86%`) of completed trials and Verified Ledger `234/465` (`50.32%`); `10` stock and `2` ledger trials ended in errors and are excluded. Over `451` matched pairs, stock passed `229` and Verified Ledger `232` (`48` ledger-only wins, `45` stock-only, `358` ties; exact McNemar `p = 0.84`): no detectable difference. This replaces the earlier 69-pair interim rollup (`32` vs `37`).
- **BenchFlow SkillsBench** (partial: stopped at 186 trials with uneven arms): without skills, stock passed `10/56` and Verified Ledger `8/43`; with skills, stock `14/47` and Verified Ledger `13/40`. On matched pairs the ledger made no detectable difference (`8` vs `9` of `43` without skills; `13` vs `13` of `40` with skills). Supplying the skill raised stock from `9` to `14` of `47` matched pairs (`7` vs `2` discordant, exact McNemar `p = 0.18`).
- **Omarchy malleability** (`#874`, pinned `basecamp/omarchy@f989b43e91ab`, 8 tasks per arm per wave across theme, plugin, app and game work; deterministic verifiers plus blinded judges): wave 1 stock `3/8`, Verified Ledger `5/8`; held-out wave 2 stock `2/8`, Verified Ledger `4/8`, where the whole difference comes from the two plugin tasks. Eight tasks per arm is too few to support a claim. A later game-only rerun (`#927`) passed `0/14` under a stricter verifier (template-copy and task-fidelity checks); `3` passes recorded by the original verifier in that rerun were invalid.
- **BFCL v3 multi-turn** (unmodified `gorilla@6ea57973`, 800 of 800 entries): stock Inkling-2-Mini (`--spec`, 2× Tesla V100) scores **`42.75%`** (`342/800`; base `53.5%`, missing function `30.5%`, missing parameter `43.0%`, long context `44.0%`). The Verified Ledger arm scores `42.62%` (`341/800`; base `57.5%`, missing function `23.0%`, missing parameter `44.5%`, long context `45.5%`), with `81` ledger-only and `82` stock-only wins: no detectable difference. The missing-function drop (`61` to `46`) was attributed to a stale per-session tool list in the ledger proxy; a post-hoc 200-item retest of that category with the fix scored `100/200` (`50` retest-only vs `11` stock-only wins). The retest is post-hoc and is not folded into the primary `341/800`. The frozen `Qwen3.8-27B-NVFP4` arm scored `29.12%` (`233/800`), with failures traced to schema-blind XML numeric-string→int coercion in `ingine-serve` and `43/200` `long_context` requests hitting the `32,768`-token cap (re-run held for the parser fix).
- **Graph-query benchmarks** (CypherBench, 2,348 questions, and Neo4j Text2Cypher, 943 questions; exact-result check on a live Neo4j database; one Tesla V100, one seed): on CypherBench, repair from database errors plus four parallel attempts raised accuracy from `50.60%` to `65.12%`. Adding Verified Ledger lessons to repair made no detectable difference on either benchmark (`-0.34` and `-0.26` points on CypherBench, `+0.32` and `-0.21` on Text2Cypher; none significant).

![Graph-query benchmarks: repair and parallel attempts raised accuracy, Verified Ledger lessons did not](docs/media/graph_query_benchmarks_six_arms.png)

## Autonomous Multimodal Video Examples

All three showcase videos below were authored, rendered, visually critiqued through Inkling-2-Mini's native GPU vision tower, and verified autonomously using `atlas-ingine` + **Verified Ledger** on a single RTX PRO 6000 Blackwell:

| 10-Year NVIDIA Celebration Film v2 (Blender 4.5 Cycles CUDA) | Whiteout Circuit 3D Snow Podracer (350K Vision Hillclimb) | Whiteout Circuit Live 1M-Context Climb (`--max-ctx 1,048,576`) |
|---|---|---|
| ![Celebration Film v2 Preview](docs/media/celebration_preview.gif) | ![Whiteout Circuit 350K Preview](docs/media/whiteout_podracer_preview.gif) | ![Whiteout Circuit 1M Context Preview](docs/media/whiteout_1m_preview.gif) |
| 16-iteration Blender 4.5 LTS hillclimb (**`84.0/100`**, `+13 pts` over v1, 240 Cycles 64-spp OIDN frames, Verified Ledger: 26 ADD / 13 RETRACT / 6 REJECT).<br>[**Watch full 1080p MP4 (4.0 MB)**](https://github.com/Atlas3DSS/atlas-ingine/releases/download/media-v1/celebration_10yr_nvidia_inkling_1080p.mp4) | Single-file 60 FPS Three.js WebGL2 snow podracer built & visually self-critiqued via Playwright screenshots + Verified Ledger (**`82.5/100`**).<br>[**Watch full 720p MP4 (6.8 MB)**](https://github.com/Atlas3DSS/atlas-ingine/releases/download/media-v1/whiteout_circuit_720p.mp4) | Single continuous multi-turn conversation inside `--max-ctx 1,048,576` (`39.8 GiB` VRAM, `629–719 tok/s`, `1.05M` cum. tokens in 5.5 min, `obj 97.8`).<br>[**Watch full 720p MP4 (3.8 MB)**](https://github.com/Atlas3DSS/atlas-ingine/releases/download/media-v1/whiteout_circuit_1m_720p.mp4) |

## Zero-Chrome Agentic UX (Alpha Suite)

> **Alpha preview notice:** **Blender by Atlas (`Alpha`)**, **Godot by Atlas (`Alpha`)**, **DragonFruit by Atlas (`Alpha`)**, and the **Neuron Lens × Verified Ledger UX (`Alpha`)** are active pre-release Alpha builds running against local `atlas-ingine` + Verified Ledger backends over authenticated loopback IPC. See [`docs/ZERO_CHROME_AGENTIC_UX.md`](docs/ZERO_CHROME_AGENTIC_UX.md) for the full design contract, `zero_chrome_test` pixel-diff metrics, 18-brush Omni-Brush matrix, and license/IP isolation boundaries.

Every application in the Alpha suite opens in **Creative Mode** — a 100% full-bleed viewport with a single floating Omni bar (`say it, type it, sketch it, or drop a reference`) and **`0` differing pixels** outside the Omni mask in automated 3-state pixel-diff tests (`at_rest`, `after_reveal`, `after_roundtrip`). Pressing **`Ctrl+F10`** toggles the full native **Power User Mode** without reloading or mutating scene state. Below, the exact same watertight **`Atlas Orrery` (`10,832` triangles)** moves end-to-end across all three Alpha apps:

| Alpha Application & License | Creative Mode (Zero-Chrome Default) | Power User Mode (`Ctrl+F10` Instant Toggle) |
|---|---|---|
| **Blender by Atlas (`Alpha`)**<br>Blender `5.2.5 LTS` fork (`GPL-3.0`)<br>`0` out-of-mask diff px; `18/18` watertight Omni-Brushes (`88/88` ledger checkpoints); out-of-process MIT TRELLIS.2-4B worker | ![Blender by Atlas Alpha — Creative Mode](docs/media/zero_chrome_ux/blender_alpha_creative_mode.png) | ![Blender by Atlas Alpha — Power User Mode](docs/media/zero_chrome_ux/blender_alpha_power_user_mode.png) |
| **Godot by Atlas (`Alpha`)**<br>Godot `4.7.2` fork (`MIT`, private preview `Atlas3DSS/godot-by-atlas`)<br>`0` out-of-mask diff px; live SHA-256 `.glb` bridge (`10,832/10,832` tris, `12` meshes, `6` PBR materials + 31-bone rigged `.glb` parity) | ![Godot by Atlas Alpha — Creative Mode](docs/media/zero_chrome_ux/godot_alpha_creative_mode.png) | ![Godot by Atlas Alpha — Power User Mode](docs/media/zero_chrome_ux/godot_alpha_power_user_mode.png) |
| **DragonFruit by Atlas (`Alpha`)**<br>Open-Resin-Alliance/DragonFruit fork (`AGPL-3.0`)<br>`0/1,190,160` out-of-mask diff px; live `.stl` + `3,372`-face hero-mask bridge; **out-of-process localhost IPC only** to the separate closed-source commercial `Atlas Support Engine` | ![DragonFruit by Atlas Alpha — Creative Mode](docs/media/zero_chrome_ux/dragonfruit_alpha_creative_mode.png) | ![DragonFruit by Atlas Alpha — Power User Mode](docs/media/zero_chrome_ux/dragonfruit_alpha_power_user_mode.png) |

- **Full Alpha UX breakdown & 18-brush Omni-Brush matrix:** [`docs/ZERO_CHROME_AGENTIC_UX.md`](docs/ZERO_CHROME_AGENTIC_UX.md) (all 7 verified PNGs SHA-256 pinned in [`docs/media/zero_chrome_ux/MANIFEST.sha256.json`](docs/media/zero_chrome_ux/MANIFEST.sha256.json)).
- **Neuron Lens × Verified Ledger Zero-Chrome UX (`Alpha`):** [`zero_chrome_neuron_lens_ux.html`](modules/zero_gradient_omni_modal_grafting/adversarial_ledger_proof/zero_chrome_neuron_lens_ux.html) — live `/v1/probe/chat` MoE routing inspector paired with host-enforced Verified Ledger receipts (`0/40` committed breaches vs `22/40` prompt-only; [`HOST_ENFORCED_ALIGNMENT.md`](modules/zero_gradient_omni_modal_grafting/HOST_ENFORCED_ALIGNMENT.md)).

## Quick Visual Guides: How to Use All the Extra Goodies

### 1. Pick Your GPU & Turn On 1,000,000-Token Memory

![Quick Visual Guide: Pick Your GPU and Turn On 1M-Token Memory](docs/media/guide_gpu_and_1m_memory.png)

<details>
<summary><b>Copy-paste commands: 1M context on 6 GB, 12 GB, 24 GB, and 96 GB + 0.93s crash-proof KV checkpoints</b></summary>

First, download the EXL3 9 GB checkpoint for 6 GB–24 GB 1M runs (skip this if using the native 20.2 GB checkpoint on 96 GB cards):
```bash
hf download Atlas3D/Inkling-2-Mini-atlas-exl3-9g-fp8-ingine --local-dir ./Inkling-2-Mini-exl3-9g
```

- **6 GB – 12 GB GPU (`feat/kvq4-elastic-9g` branch) — 1M tokens in ~5.3–10.8 GB VRAM (3-tier paged KV, `SWAP=0`):**
  ```bash
  git checkout feat/kvq4-elastic-9g
  ./native/build-multiarch/apps/serve/ingine-serve --engine \
    --model-dir ./Inkling-2-Mini-exl3-9g --max-ctx 1048576 \
    --atlas-6g --kv-q4 --kv-paged --kv-vram-mb 512 --kv-ram-mb 12288 \
    --prefill-chunk 512 --no-vision --host 127.0.0.1 --port 8003
  # For 12 GB cards, replace --atlas-6g --kv-vram-mb 512 with --dense-fp8 --kv-vram-mb 2048
  # Optional Tier-2 NVMe spill for low-RAM machines: add --kv-swap-dir /fast/nvme/kvswap
  ```
- **24 GB GPU (`feat/kvq4-elastic-9g` branch) — Full 1M resident on-card (`29–53 tok/s`, ~17.8 GiB VRAM):**
  ```bash
  git checkout feat/kvq4-elastic-9g
  ./native/build-multiarch/apps/serve/ingine-serve --engine \
    --model-dir ./Inkling-2-Mini-exl3-9g --max-ctx 1048576 \
    --dense-fp8 --kv-q4 --prefill-chunk 2048 --no-vision --host 127.0.0.1 --port 8003
  ```
- **96 GB Workstation (`main`) — Live 1M context with vision + DSpark speculative decoding (`39.8 GiB` VRAM, `629–719 tok/s`):**
  ```bash
  ./native/build-multiarch/apps/serve/ingine-serve --engine \
    --model-dir /path/to/Inkling-2-Mini --max-ctx 1048576 \
    --dense-fp8 --kv-fp8 --spec --spec-threshold 0.8 --park-mb 0 --host 127.0.0.1 --port 8003
  ```
- **Crash-proof 1M Atomic Disk KV Checkpoints (`feat/kv-checkpoint-resume` branch) — save mid-prefill, resume in `0.93s` (`0.000000` KL):**
  ```bash
  git checkout feat/kv-checkpoint-resume
  # Save an atomic checkpoint every 131,072 prefilled tokens (safe on Ctrl-C / SIGTERM):
  ./native/build-multiarch/apps/serve/ingine-serve --engine \
    --model-dir ./Inkling-2-Mini-exl3-9g --max-ctx 1048576 --dense-fp8 --kv-q4 \
    --kv-ckpt-path /tmp/session.kvckpt --kv-ckpt-every 131072 --no-vision

  # Resume bit-identically later (even switching resident <-> paged; fails loudly on prompt mismatch):
  ./native/build-multiarch/apps/serve/ingine-serve --engine \
    --model-dir ./Inkling-2-Mini-exl3-9g --max-ctx 1048576 --dense-fp8 --kv-q4 \
    --kv-ckpt-resume /tmp/session.kvckpt --no-vision
  ```

</details>

### 2. Visual Map of All Extra Goodies

![Atlas-Ingine Extra Goodies Visual Toolkit Map](docs/media/guide_extra_goodies.png)

<details>
<summary><b>Copy-paste recipes: Elastic Shrinker, JSON Schema &amp; GPU Vision, Verified Ledger, Continuous Batching, Legacy GPUs, Mech-Interp</b></summary>

1. **Shrink the Model for 12–16 GB Cards (`main`):**
   ```bash
   python3 tools/quantize_elastic_ingine.py \
     --src /path/to/Inkling-2-Mini --dst /path/to/Inkling-2-Mini-atlas-12g --profile atlas-12g
   # Use --profile atlas-10g for 12.01 GB on disk; add --no-vision or --text-only to trim further.
   ```

2. **Constrained JSON Schema, Built-In GPU Vision, & Reasoning Dial (`main`):**
   ```python
   import base64
   from openai import OpenAI

   client = OpenAI(base_url="http://127.0.0.1:8003/v1", api_key="none")
   img_b64 = base64.b64encode(open("screenshot.png", "rb").read()).decode()

   resp = client.chat.completions.create(
       model="inkling-2-mini",
       messages=[{
           "role": "user",
           "content": [
               {"type": "text", "text": "Rate this render and list the top 2 visual fixes as JSON."},
               {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
           ],
       }],
       response_format={
           "type": "json_schema",
           "json_schema": {
               "name": "render_audit",
               "schema": {
                   "type": "object",
                   "properties": {
                       "score": {"type": "number"},
                       "fixes": {"type": "array", "items": {"type": "string"}},
                   },
                   "required": ["score", "fixes"],
               },
           },
       },
       extra_body={"reasoning_effort": "medium"},  # none | minimal | low | medium | high | max
   )
   print(resp.choices[0].message.content)
   ```

3. **Turn Inkling Into a Self-Improving Agent with Verified Ledger (`main`, [`ledger/`](ledger/README.md)):**
   ```bash
   # Try the zero-dependency SQLite Verified Ledger example right away:
   python3 ledger/examples/code_hillclimb_example.py --base-url http://127.0.0.1:8003/v1 --model inkling-2-mini
   # Inspect what your host verifier admitted (facts, winners, repairs, drift):
   python3 ledger/verified_ledger.py --db code_hillclimb.sqlite inspect
   ```
   See [`ledger/README.md`](ledger/README.md) for the 15-line Python loop (`VerifiedLedger` + `run_verified_loop`).

4. **Serve Up to 64 Concurrent Users / Agents (`feat/continuous-batching`):**
   ```bash
   ./native/build-multiarch/apps/serve/ingine-serve --engine \
     --model-dir /path/to/Inkling-2-Mini --max-batch 64 --max-ctx 4096 \
     --max-kv-tokens 131072 --max-queue 256 --kv-fp8 --no-vision --host 127.0.0.1 --port 8003
   ```

5. **Run on 2016–2018 Pascal / Volta / Turing GPUs (`main` & `feat/sm60-sm70-victory`):**
   ```bash
   cmake --preset sm70 -S native && cmake --build native/build-sm70 -j          # Tesla V100 32 GB
   cmake --preset legacy-fp16 -S native && cmake --build native/build-legacy-fp16 -j  # P100 + V100 + T4/2060
   ```

6. **Mechanistic Interpretability & Persona Steering Hooks (`feat/mech-interp-persona`):**
   ```bash
   ./native/build-multiarch/apps/serve/ingine-serve --engine \
     --model-dir /path/to/Inkling-2-Mini --persona-spec persona_spec.json \
     --refusal-map refusal_deny.json --persona-probe-mode --host 127.0.0.1 --port 8003
   ```

</details>

Additional verified architecture, branch, and live-serving details:
- **Pascal (`sm_60`/`sm_61`, 2016) & Turing (`sm_75`, 2018):** Runtime opt-in SMEM dispatch in `901d86e` enables both speculative (`--spec`) and non-speculative decoding on `<=48 KiB` Pascal (`Tesla P100-PCIE-16GB`) and `<=64 KiB` Turing (`Tesla T4 16 GB`, `Quadro RTX 6000 24 GB`). On `feat/sm60-sm70-victory @ fe18669`, all **7/7 kernel suites passed on real 2016 Tesla P100 (`sm_60`) silicon** (`kernels_bitlock`, `kernels_dense`, `kernels_moe`, `kernels_attn`, `prefill_moe`, `prefill_attention`, `spec_draft_kernels`); P100 speed rows above remain on the `901d86e` baseline pending a cooled, clock-controlled host comparison (passive cloud P100 rentals thermally throttled from `1328 MHz` to `405 MHz` at `79–80°C`).
- **Volta (`sm_70`, Tesla V100 32 GB, 2017):** On `feat/sm60-sm70-victory @ 2545a22`, README `--effort medium` decode reached **`81.0 tok/s` chat (+35.0%) / `100.7 tok/s` code (+39.9%)** and **`2,052 tok/s` 64K prefill (2.86×)** in `21.82 GB` VRAM. With `INGINE_ACT_FP16=ON`, 39 distinct CTest cases passed across qualification runs.
- **RTX 3090 (`sm_86`, 24 GB):** `atlas-10g` at 16K ctx with `--no-vision --dense-fp8 --kv-fp8 --spec --park-mb 0` uses **`12,984 MiB`** (`<12 GiB` without `--spec`).
- **RTX 4090 (`sm_89`, 24 GB):** `atlas-12g` at 128K ctx with `--no-vision` uses **`17,776 MiB`**; live long-output serving with vision enabled at 64K ctx runs at **~257 tok/s**.
- **Upstream RTX 5090 (`sm_120a`, 32 GB):** native `NVFP4+MXFP8` serves up to **262,144 tokens** of context in `24.4 GiB` (`490–560 tok/s` decode, `6,200–10,900 tok/s` prefill; see [Upstream RTX 5090 results](#upstream-rtx-5090-and-abliteration-results)).
- **All 5 feature tracks are unified directly on `main` (`2050ba4`)** (and preserved as individual history branches on GitHub):
  - `feat/kvq4-elastic-9g` (`8b92ef5`): EXL3 sub-3-bit MoE (`Atlas3D/Inkling-2-Mini-atlas-exl3-9g-fp8-ingine`) + `--kv-q4` + 3-tier paged KV + bulk-DMA prefetching (`1,048,576` tokens proven on physical 6 GB `RTX 2060` & `RTX A2000`, 2017 `Tesla V100 32 GB`, `RTX 3090`, and `RTX 4090`; `48/48` `kernels_bitlock` PASS).
  - `feat/kv-checkpoint-resume` (`efefeb3`): `O(1)` streaming atomic disk KV checkpoint/resume (`0.000000` KL bit-identical resume across resident, 3-tier paged, and cross-mode, `0.93s` multi-process resume).
  - `feat/sm60-sm70-victory` (`fe18669`): Volta V100 `81.0` chat / `100.7` code / `2,052` 64K prefill + **native 1M resident (`119.4` prefill / `17.13 tok/s` decode, `3/3` needles)** + real 2016 Pascal P100 `7/7` kernel suites PASS (0 register spills).
  - `feat/continuous-batching` (`fa4ecb9`): Continuous batching `B=1..64` with paged full KV and CUDA-graph buckets — **`2,200.1 tok/s` at `B=64`** (`34.4 tok/s/req`, `7.45×` plain `B=1`, `35.77 GB` VRAM), **`2,243.6 tok/s` live 64-client OpenAI HTTP SSE (`64/64 OK`)**, and `64/64` exact parity vs `B=1` on Blackwell PRO 6000.
  - `feat/mech-interp-persona` (`dd0f776`): Full 5-gate mechanistic interpretability hook & HTTP control-plane suite on Blackwell SM120a (`71/71` exact-0.0 no-ops, `12/12` CUDA graph == eager bitlock, `0.999745–0.999957` cosine vs Q8_0 across 6 visits).
  - `feat/pascal-turing-lowvram-neon` (`6b2e496`) & `feat/atlas-6g-homology` (`7c7639c`): `23,160` native Turing `sm_75` `HMMA.1688` ops (`0` `sm_61` FP16x2 ALU), `+81.6%` 6G 16K prefill (`433.9` vs `238.9 tok/s` at `5.92 GB`), `--atlas-6g --spec` M=2..8 at `5.87 GB`, and homology-guided `--atlas-6g` MoE offloading (`5.90 GB` VRAM, `87.4%` hit rate, `100%` token-exact vs UVA).

## What this fork adds over upstream `satellitedown/ingine`

1. **10-year NVIDIA multi-architecture support (`sm_60`/`61`, `sm_70`, `sm_75`, `sm_80`/`86`, `sm_89`, `sm_90`, `sm_120a`):**
   - Volta (`sm_70`) single-request decode kernels (NVFP4 `dp4a` MoE, zero-SMEM FP8 GEMV, fused epilogues) and, in the batch engine, speculative drafting for more than one request at a time.
   - Native **Ampere (`sm_80`/`86`)**, **Ada (`sm_89`)**, **Hopper (`sm_90`)**, and **Blackwell (`sm_120a`)** BF16 codepaths on CUDA 12.8+ / CUDA 13.x.
   - Compile-time **FP16 activation mode (`-DINGINE_ACT_FP16=ON`)** for **Volta (`sm_70`)**, **Turing (`sm_75`)**, and **Pascal (`sm_60`/`61`)** on CUDA 12.9 uses FP16 Tensor Core instructions for `sm_70`/`75` and FP32 SIMT for `sm_60`/`61`.
   - Software fallbacks for Hopper/Blackwell-only primitives (PDL, DSMEM/cluster reductions, hardware FP4/FP8 conversions), branchless FP8/E2M1/ATLAS2/ATLAS3 unpackers, and a CTA-wide synchronization fix in `native/src/kernels/head/head.cu` (`finish_part`) preventing multi-block top-p publication races under independent thread scheduling.
2. **Native Elastic sub-4-bit MoE weights (`ATLAS2` 2.50 b/w, `ATLAS3` 3.50 b/w):**
   - Mixed-precision MoE tier converter ([`tools/quantize_elastic_ingine.py`](tools/quantize_elastic_ingine.py)) that compresses the 20.2 GB base checkpoint to **`atlas-12g` (`14.05 GB` on disk incl. vision + `mtp.safetensors`)** or **`atlas-10g` (`12.01 GB` on disk incl. vision + `mtp.safetensors`)**.
   - Native fused decode (`native/src/kernels/moe/moe.cu`) and prefill (`native/src/kernels/prefill/wgemm.cu`) kernels verified against FP64 oracles (`kernels_moe`, `prefill_moe`).
3. **Structured outputs, tool-ban, and standalone Verified Ledger SDK:**
   - OpenAI `response_format` (`text`, `json_object`, `json_schema`) in `ingine-serve`. `json_object` and `json_schema` apply token-level logit masking; `text` is unconstrained. `json_schema` supports `oneOf`, objects with more than 64 properties, UTF-8 keys, and numeric, length, and item bounds. Schema numbers are compared as written on the wire, without rounding through binary64. Output can still be cut short by `max_tokens` / `max_completion_tokens`, the context limit, or a `stop` string, so check `finish_reason` and validate the returned content. Unsupported schemas and contradictions the validator detects return HTTP 400 before generation; not every unsatisfiable schema is detected.
   - Automatic `<|content_invoke_tool_json|>` token banning when `tools` is absent from the request.
   - Zero-dependency SQLite Verified Ledger SDK in [`ledger/`](ledger/README.md).
4. **Opt-in shared full-attention KV (`--kv-cache-mode last_full`):**
   - Layers 11 and 17 share one KV slot across the three loop passes, so full-attention KV drops from 8 slots to 4 (`9.00 GiB` to `4.50 GiB` at 1,048,576 tokens with `--kv-q4`). The default remains `per_pass`. `last_full` requires `--max-batch 1`, no `--spec`, a single GPU, and the default 3 loop passes.
   - On a Tesla V100 with native weights, `last_full` raised NLL by 5.9–7.2% over 1,280 scored tokens (top-1 agreement 97.7–97.8%) at unchanged decode speed. KV checkpoints are rejected across modes.
   - [`tools/host_cache_mode_policy.py`](tools/host_cache_mode_policy.py) reads each worker's advertised modes and applies per-worker admission; a session changes mode only through an explicitly authorized replay with the prefix cache bypassed.
5. **Runtime loop depth (`--loop-passes`) and LoopCD (`--loopcd`):**
   - `ingine-serve` and `ingine-bench` accept `--loop-passes 1..8` (default 3, 48 layer visits), for models trained for variable depth such as `TML-d24-varloop`. Inkling-2-Mini is trained for 3; on an RTX PRO 6000 it produced degenerate output at 1 pass, and on a Tesla V100 it produced degenerate output at 2 passes.
   - Values other than 3 require `--max-batch 1` and cannot be combined with `--spec`, `--ablation`, persona hooks, or `--kv-cache-mode last_full`.
   - Opt-in Loop-wise Contrastive Decoding (`--loopcd off|logits-adaptive|hidden`, default `off`, optional `--loopcd-omega` in `[0, 4]` with defaults `0.5` for `logits-adaptive` and `0.3` for `hidden`; [arXiv:2610.02185](https://arxiv.org/abs/2610.02185)) contrasts final loop pass `L` against pass `L-1` (`--loop-passes >= 2`, `--max-batch 1`, `--kv-cache-mode per_pass`, TP=1; CUDA-only, rejected on Qwen3.8). `hidden` applies Eq. (2) pre-coda directly before layers 18–23. To avoid a second pass through coda layers 18–23, `logits-adaptive` uses a **shared-coda approximation** (substituting earlier loop blocks `B2[L-1], E[L-1]` alongside the shared post-coda residual `part + y2` at `final_read`, distinct from Eq. (3)'s separate post-loop coda readout) paired with a fused single-pass dual-vector `lm_head` GEMV (`dense::head_loopcd`) that reads each `[200058, 2304]` weight row once, keeping V100 decode overhead at `~0.1–0.3%` (`100.4` vs `100.7 tok/s` at 3 passes) with zero extra VRAM at `--loopcd off`. `/health`, `/v1/models`, and `X-Ingine-LoopCD` advertise the active mode.
6. **Host memory, CPU placement, and single-file weight packs:**
   - 2 MiB hugepage host buffers, NUMA binding, and a pinned futex/spin CPU worker pool are on by default on Linux (`INGINE_DISABLE_HUGEPAGES=1`, `INGINE_DISABLE_NUMA_BIND=1`, `INGINE_CPU_PIN=0` turn each off).
   - `ingine-pack build <model_dir> <model_dir>/model.ingpack` writes the weights as one 2 MiB-aligned file; `ingine-pack inspect <file> --verify` checks it. A pack next to the safetensors files is used only when it verifies against them, otherwise the loader reads the safetensors (`INGINE_DISABLE_WEIGHT_PACK=1` ignores packs).

## Requirements

- **OS:** Linux x86_64
- **CUDA build targets** (see the hardware results above)
  - **SM80+ (BF16, CUDA 12.8+ / 13.x):** Ampere (`sm_80`/`86`), Ada (`sm_89`), Hopper (`sm_90`), Blackwell (`sm_120a`).
  - **SM60–SM75 (FP16, CUDA 12.9, `-DINGINE_ACT_FP16=ON`):** Pascal (`sm_60`/`61`), Volta (`sm_70`, e.g. Tesla V100 32 GB), Turing (`sm_75`).
  - **VRAM guide:**
    - **32 GB:** The V100 allocated `25.04 GB` for a 262,144-token context with the native checkpoint. Upstream measured `24.4 GiB` on the RTX 5090.
    - **24 GB (RTX 3090 / 4090):** native checkpoint at 64K context (`~21.8 GB` VRAM) or Elastic `atlas-12g` up to 128K context (`~17.8 GB` VRAM).
    - **16 GB / 12 GB class:** Elastic `atlas-12g` (`~16.3 GB` @ 64K) or `atlas-10g` (`12,984 MiB` @ 16K with `--spec --no-vision`, `<12 GiB` without `--spec`).
- **Driver & Toolchain:** NVIDIA driver for CUDA 12.8+ / 13.x (CUDA 12.9 toolkit for `sm_60`/`61`/`70`/`75`; CUDA 13.4 private toolkit installer for `sm_86`/`89`/`120a`), C++20 compiler (GCC 12–16), CMake >= 3.28, Ninja.
- **Runtime:** `ingine-serve` is a standalone C++/CUDA binary; it needs no Python or PyTorch to run.

## Build and run

### Option A: Build directly with CMake

**Ampere / Ada / Hopper / Blackwell (`sm_80`/`86`/`89`/`90`/`120a`, BF16, CUDA 12.8+ / 13.x):**

```bash
git clone https://github.com/Atlas3DSS/atlas-ingine
cd atlas-ingine

# Build multi-arch (sm_86 + sm_89 + sm_120a) or pick your single GPU arch (e.g. "80", "86", "89", "90", "120a")
cmake -S native -B native/build-multiarch -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="86;89;120a" \
  -DINGINE_BUILD_APPS=ON \
  -DINGINE_BUILD_TESTS=ON
cmake --build native/build-multiarch -j

# Run unit tests (optional)
ctest --test-dir native/build-multiarch --output-on-failure
```

**Volta / Turing / Pascal (`sm_70`, `sm_75`, `sm_60`/`61`, FP16 activations, CUDA 12.9):**

```bash
# Run from the root of the clone. Presets are in native/.
# Single-arch Tesla V100 (sm_70):
cmake --preset sm70 -S native
cmake --build native/build-sm70 -j

# Or multi-arch legacy FP16 (Pascal sm_60/61 + Volta sm_70 + Turing sm_75, with tests):
cmake --preset legacy-fp16 -S native
cmake --build native/build-legacy-fp16 -j
```

**Multi-GPU Tensor + Expert Parallel (`-DINGINE_TP_SIZE=2`, `4`, or `8`, requires `libnccl`; on Blackwell `sm_120` `TP8` requires CUDA >= 12.9 and `NCCL >= 2.26.2` — `NCCL 2.25.1` fails `enqueue.cc:1500` with `ncclMaxSharedMem 82240 > 79856`; `atlas_setup.py` plans TP2/TP4 only, so TP8 is a manual build):**

```bash
# Example: 2x RTX 4090 (sm_89, TP2+EP2), 4x Tesla V100 (sm_70, -DINGINE_ACT_FP16=ON -DINGINE_TP_SIZE=4),
# or 8x Blackwell (sm_120a, -DINGINE_TP_SIZE=8, CUDA >= 12.9 + NCCL >= 2.26.2)
cmake -S native -B native/build-tp2 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="89" \
  -DINGINE_TP_SIZE=2 -DINGINE_BUILD_APPS=ON
cmake --build native/build-tp2 -j
```

At startup, `TP2`/`TP4`/`TP8` runs a 4 KiB byte-exact `cudaMemcpyPeer` probe across all P2P-capable GPU pairs before initializing NCCL; on Linux hosts where VT-d/AMD-Vi IOMMU translation mode causes silent P2P corruption (DMAR fault `0x05`), it fails closed by disabling peer access, setting `NCCL_P2P_DISABLE=1`, and warning the operator to boot with `iommu=pt`.

Start the server on a 24 GB card (RTX 3090 / RTX 4090, 64K context with vision + DSpark speculative decoding):

```bash
./native/build-multiarch/apps/serve/ingine-serve \
  --engine \
  --model-dir /path/to/Inkling-2-Mini \
  --host 127.0.0.1 --port 8003 \
  --max-ctx 65536 --dense-fp8 --kv-fp8 \
  --spec --spec-threshold 0.8 --park-mb 0
```

Add `--no-vision` to save ~0.6 GiB VRAM on text-only workloads, `--dflash2-dir /path/to/Inkling-2-Mini-DFlash2` to use the native Apache-2.0 DFlash2 block-diffusion drafter (`--max-batch 1`, `--loop-passes 3`, `--kv-cache-mode per_pass`), or `--ablation /path/to/inkling-2-mini-abliterated.safetensors` to apply the optional abliteration patch (omitting `--ablation` serves the original model as `inkling-2-mini`). For DGX Spark (`sm_121a`), use `cmake --preset sm121 -S native` or `./scripts/start.sh` (compile-verified on CUDA 12.9; physically unmeasured on GB10 hardware).

**Linux GeForce RTX 20/30/40 note:** When `ingine-serve --engine` starts on a Linux GeForce RTX 20/30/40 GPU without `/sys/module/gpu_unlock`, it logs a one-line notice pointing to the optional external [Zagitta/gpu-unlock](https://github.com/Zagitta/gpu-unlock) kernel module (GPL-2.0; zero code or firmware is bundled in this repository).

**Tesla V100 (`sm_70`) stock HBM2 clock policy:** All Tesla V100 measurements in this repository run strictly at stock `877.5 MHz` HBM2 clocks. We intentionally do **not** apply live PCI BAR0 HBM2 PLL overclockers such as `FBR-ROM/FBR-RAM-Downloader` (`v100-unlock`, which writes multicast register `0x98BC98` directly to `1053 MHz` with no HBM2 self-refresh, no intermediate frequency steps, and upstream validation limited to 4-Hi V100-SXM2-16GB): in field testing on multi-GPU V100 rigs, single-shot live PLL jumps have triggered uncorrectable HBM2 double-bit ECC errors (`Xid 48/171`), pending page retirement, and `Xid 154` (`GPU Reset Required`).

### Option B: Hardware-aware auto-tuner & interactive installer

Open the local setup page to select a model, inspect the recommended server flags and estimated memory use, and approve the download or launch.

```bash
curl -fsSL https://raw.githubusercontent.com/Atlas3DSS/atlas-ingine/main/get.sh | bash -s -- --auto
```

From an existing checkout, run `./atlas-setup` to open the page, `./atlas-setup --plan` to inspect the configuration, or `./atlas-setup --cli` to use the terminal. When a build is needed, the plan includes the command for the selected hardware.

The `bash setup.sh` menu also offers the private CUDA 13.4 installer. Option **1** builds the server for SM86, SM89 and SM120a and downloads the pinned 20.2 GB checkpoint. Option **5** links `~/.local/bin/ingine`, and **6** opens the setup page. On a 24 GB RTX 3090 or 4090, set `INGINE_CTX=65536` in `~/.config/ingine/env`. The default of 262144 targets cards with at least 32 GB.

```bash
mkdir -p ~/.config/ingine
cat <<'EOF' > ~/.config/ingine/env
INGINE_CTX=65536
INGINE_EXTRA_ARGS="--park-mb 0"
EOF
ingine start
```

### Creating Elastic sub-4-bit MoE checkpoints (`atlas-12g` / `atlas-10g`)

Convert a downloaded base `Inkling-2-Mini` directory into a smaller mixed-precision `ATLAS2`/`ATLAS3` checkpoint using
[`tools/quantize_elastic_ingine.py`](tools/quantize_elastic_ingine.py) (links/copies unchanged dense, vision, tokenizer,
and `mtp.safetensors` files):

```bash
python3 tools/quantize_elastic_ingine.py \
  --src /path/to/Inkling-2-Mini \
  --dst /path/to/Inkling-2-Mini-atlas-12g \
  --profile atlas-12g   # or atlas-10g; add --no-vision (-0.64 GB), --no-mtp (-0.64 GB), or --text-only (-1.27 GB)
```

Then pass `--model-dir /path/to/Inkling-2-Mini-atlas-12g` to `ingine-serve` (add `--no-vision` if exported with `--no-vision`/`--text-only`, or set `INGINE_MODEL_DIR` in `~/.config/ingine/env`).

## Service management (`ingine` CLI)

```bash
ingine start      # start the server in the background (systemd user unit inkling-ingine), wait until it is ready
ingine stop       # stop it and free the GPU
ingine status     # unit state, health, served model, GPU memory; exit code 0 ready, 1 starting, 3 stopped
ingine logs       # server log; ingine logs -f follows it
ingine serve      # run in the foreground instead; extra arguments go to the server, e.g. --max-ctx 65536
ingine update     # pull updates and rebuild incrementally
```

Environment overrides (`~/.config/ingine/env` or shell environment):

| Variable | Default | Meaning |
|---|---|---|
| `INGINE_MODEL_DIR` | `models/Inkling-2-Mini` in the install folder | model folder (native checkpoint or Elastic `atlas-12g` / `atlas-10g` directory) |
| `INGINE_ABLATION` | `$INGINE_MODEL_DIR/inkling-2-mini-abliterated.safetensors` | optional abliteration file; empty serves the original model (`inkling-2-mini`) |
| `INGINE_CTX` | 262144 | context length (`65536` recommended on 24 GB GPUs with native weights) |
| `HOST`, `PORT` | 127.0.0.1, 8003 | bind address and port |
| `INGINE_EXTRA_ARGS` | empty | further server arguments (e.g. `--no-vision`, `--park-mb 0`, `--temperature`, `--top-p`, `--top-k`, `--spec-threshold 0.8`) |
| `INGINE_START_TIMEOUT` | 300 | seconds `ingine start` waits for `/health` |

## OpenAI-compatible API

Use **`http://127.0.0.1:8003/v1`**, model **`inkling-2-mini`** (or `inkling-2-mini-abliterated` when `--ablation` is set).
No API key is required and there is no authentication; keep the server bound to loopback. `GET /health` and
`GET /v1/models` report server status, including `kv_cache_mode`, `supported_kv_cache_modes`, `loop_passes`, and
startup prefix warm-start state (`warm_start`, `warm_start_tokens`). Pass `--warm-start-prompt TEXT` or
`--warm-start-file PATH` (with `--warm-start-namespace NAME` when `--cache-namespace-header` is set) to pre-prefill a
system prompt into the prefix cache before serving. Responses carry
`X-Ingine-Kv-Cache-Mode` and `X-Ingine-Loop-Passes`; a request may send `X-Ingine-Expected-Loop-Passes: N` to get HTTP 409
instead of a generation when the server runs a different depth.

`POST /v1/chat/completions` supports:

* `reasoning_effort`: `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max` (mapped to `0, 0.1, 0.2, 0.7, 0.9, 0.99, 0.99`) or a float in `[0, 0.99]`.
* `enable_thinking: false` (also accepted in `chat_template_kwargs`) to answer without reasoning.
* `response_format`: `{"type": "text"}`, `{"type": "json_object"}`, or `{"type": "json_schema", "json_schema": {"name": "...", "schema": {...}}}`. `text` is unconstrained plain text. `json_object` and `json_schema` restrict candidate tokens during generation. It can be truncated by `max_tokens` / `max_completion_tokens`, the context limit, or `stop`, so check `finish_reason` and validate the returned content. Unsupported schemas and contradictions the validator detects return HTTP 400 before generation.
* `tools` (function calling through the chat template). When `tools` is omitted, `<|content_invoke_tool_json|>` is automatically banned.
* `stop`, `max_tokens` / `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `seed`.
* `stream: true` (SSE with `reasoning_content` and `content` deltas; `stream_options.include_usage` adds usage).
* Vision inputs as base64 `data:` URIs (`image_url`, `input_image`, or Anthropic `image` blocks; PNG, JPEG, WebP, GIF, BMP). Remote URLs are not fetched.

`ingine-serve` also exposes Anthropic-compatible `POST /v1/messages` (non-streaming JSON and SSE with thinking/text/tool_use blocks, exact `stop_sequence` reporting, and `tool_choice` `"auto"`/`"none"`; `"any"` and named `"tool"` return HTTP 400 before inference) and `POST /v1/messages/count_tokens`.

```bash
curl -s http://127.0.0.1:8003/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "inkling-2-mini",
  "messages": [{"role": "user", "content": "Explain how hash maps handle collisions."}],
  "reasoning_effort": "low",
  "max_tokens": 4096
}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8003/v1", api_key="none")
resp = client.chat.completions.create(
    model="inkling-2-mini",
    messages=[{"role": "user", "content": "Return a JSON object with keys city and country for Tokyo."}],
    response_format={"type": "json_object"},
    extra_body={"reasoning_effort": "none"},
)
print(resp.choices[0].message.content)
```

### Images

The model reads images through its built-in vision tower (part of the checkpoint, no extra download). Each image costs
**one token per 40×40 pixels**, `ceil(height / 40) * ceil(width / 40)` (432 tokens for 960×720, 1,296 for 1920×1080).
Images above 4,096 tokens are resized preserving aspect ratio (`--image-max-tokens N`, up to 10,609 for 4096×4096).
Pass `--no-vision` to serve text only and save ~0.6 GiB VRAM.

## Building your own Verified Ledger

[`ledger/`](ledger/README.md) provides a zero-dependency SQLite **Verified Ledger** ([`ledger/verified_ledger.py`](ledger/verified_ledger.py))
for pairing `atlas-ingine` with any host-verified workflow (SQL, `pytest`, CUDA/PyTorch kernels, Three.js, Blender, or
compilers). The host verifier is the sole write gate across four banks (`facts`, `winners`, `repairs`, and `drift`
invalidation on `env_version` changes), with deterministic character-budgeted retrieval and a CLI for inspecting and
updating ledgers. See [`ledger/README.md`](ledger/README.md), [`ledger/examples/code_hillclimb_example.py`](ledger/examples/code_hillclimb_example.py),
and our end-to-end multimodal GPU-vision examples in [`ledger/examples/blender_celebration_hillclimb/`](ledger/examples/blender_celebration_hillclimb/README.md)
(16-iteration Blender 4.5 LTS hillclimb on RTX PRO 6000 Blackwell with audited add/subtract Verified Ledger, 3-tier rolling
context compression, and rendered 1080p MP4 showcase) and [`ledger/examples/webgl_self_repair_showcase/`](ledger/examples/webgl_self_repair_showcase/README.md)
(side-by-side stock one-shot vs Verified Ledger + native vision self-repair across WebGL2 3D Gaussian Splatting, a 31-joint articulated 3D dragon, and a Playwright-playtested Atari arcade game on a single local V100) and [`ledger/examples/bijanbowen_4game_showcase/`](ledger/examples/bijanbowen_4game_showcase/README.md)
(4 playable pure-WebGL2 3D games — isometric 4×4 stock terrain, haunted 3D bowling, skate-to-GTA city sandbox, and 2P split-screen multiplayer racer — authored and self-repaired locally by a 3-archetype Inkling-2-Mini array across 3 Tesla V100 GPUs sharing one Verified Ledger and native vision QA).

## Related Repositories & Website

- **[Atlas3DSS/atlas-engine](https://github.com/Atlas3DSS/atlas-engine):** MIT `llama.cpp` fork for GGUF serving and Atlas Elastic GGUF checkpoints.
- **[Atlas3DSS/inkling-android](https://github.com/Atlas3DSS/inkling-android):** Android / Voltron on-device neural mesh (Adreno Vulkan + ARM64 NEON FP16 Plato's Key JNI projector, FastTalker JNI decision scoring, Kokoro TTS, SDXS-512, and 3-device LAN pipeline).
- **[Atlas3DSS/atlas-decision-966](https://github.com/Atlas3DSS/atlas-decision-966):** Host-verified local decision engine (`POST /v1/decide`), calibration manifests, and Phase-0 receipts.
- **[monkeyalignment.com](https://monkeyalignment.com/):** Public website hosting interactive benchmarks ([`/benchmarks/`](https://monkeyalignment.com/benchmarks/), [`/benchmarks/engine.html`](https://monkeyalignment.com/benchmarks/engine.html)), published negative-result and technical reports ([`/papers/`](https://monkeyalignment.com/papers/)), playable WebGL2 / NAND2RISCV / self-repair / podracer showcases ([`/inkling/`](https://monkeyalignment.com/inkling/)), and live Neuropedia neuron/circuit atlases ([`/qwen/`](https://monkeyalignment.com/qwen/), [`/neurons`](https://monkeyalignment.com/neurons), [`/circuits`](https://monkeyalignment.com/circuits)).

## Upstream RTX 5090 and abliteration results

The measurements below are from upstream `satellitedown/ingine` on a single RTX 5090 (32 GB, `sm_120a`, default 262K
profile, native `NVFP4+MXFP8` weights, DSpark speculative decoding):

| RTX 5090 (upstream) | chat | code | coding agent |
|---|---:|---:|---:|
| temperature 1 (default) | 487 tok/s | 554 tok/s | 501 tok/s |
| greedy (temperature 0) | 501 tok/s | 561 tok/s | 510 tok/s |

- Prefill on RTX 5090: `10,900 tok/s` (20K), `9,600 tok/s` (64K), `8,100 tok/s` (131K), `7,000 tok/s` (200K); `24.4 GiB` VRAM (`23.8 GiB` with `--no-vision`).
- Long-context needle retrieval on RTX 5090: passes at `131,443` tokens (`16.4 s` prefill, `354 tok/s` decode) and `254,019` tokens (`40.9 s` prefill, `258 tok/s` decode).
- Optional abliteration eval data from upstream is retained in [`results/`](results).

## License and credits

This repository is licensed under **Apache-2.0**; see [LICENSE](LICENSE) and [NOTICE](NOTICE). This work stands on the
shoulders of the open-source AI and systems community:

- **Base model:** [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) by **Thinking Machines Lab** (Apache-2.0; model weights are not stored in this Git repository).
- **Upstream engine, installer, and abliteration tooling:** [satellitedown/ingine](https://github.com/satellitedown/inkling-2-mini-abliterated-ingine) (Apache-2.0), with upstream kernel inspirations credited in [NOTICE](NOTICE) (**fngine**, **cinference**, **NInfer**).
- **Broader Inkling-2-Mini & quantization open-source ecosystem:** **ggml-org / llama.cpp**, **realugbun** (initial Inkling-2-Mini `llama.cpp` support), **turboderp / ExLlamaV3** (QTIP/trellis quantization), **professorpalmer / Kintsugi-Inkling-2-Mini** (community 12 GB GGUF/EXL3 serving work), **mw00 / Project Maya** (Peasant Smith & Project Maya contributors, Niko1221 & Strata contributors — MIT AMD ROCm/HIP & multi-GPU Inkling-2-Mini serving), **[knapcio/Inkling-2-Mini-4x-DGX-Spark-TP4](https://github.com/knapcio/Inkling-2-Mini-4x-DGX-Spark-TP4)** (`c0f5f1cd`, multi-GPU TP+EP serving architecture and benchmark suite), **Cavemanmining** ([Tesla P40 multi-GPU IOMMU/P2P field report](https://gist.github.com/Cavemanmining/896bd4fa826da665525c9d2f9742bcff), motivating the startup byte-exact P2P probe and fail-closed `iommu=pt` guard), and **NVIDIA** (CUDA toolkit and 10 years of forward-compatible GPU architecture from Pascal through Blackwell).
- **Mechanistic interpretability & neuron-basis reference:** [stdlogits/neuron-lens](https://github.com/stdlogits/neuron-lens) by **@_a9lim** and **@treetowntree** (MIT, [neuron-lens.com](https://neuron-lens.com), [stdlogits/rs-lenses](https://huggingface.co/stdlogits/rs-lenses), created 2026-10-30 — open catalog and R-lens/S-lens Jacobian methodology reading MLP neurons and attention heads by input drivers and output/write contributions), cited alongside Jasmine Shone and Lisa Dunlap's two-part Anthropic Fellows work [*Returning to the neuron basis for interpretability*](https://alignment.anthropic.com/2026/neuron-basis-theory/) ([Part 2](https://alignment.anthropic.com/2026/neuron-basis-applications/), 2026-11-23).
- **10-year multi-architecture (`sm_60`/`61`/`70`/`75`/`80`/`86`/`89`/`90`/`120a`) port, Elastic `ATLAS2`/`ATLAS3` sub-4-bit MoE kernels and converter, native OpenAI `response_format` / tool-ban, and Verified Ledger SDK:** Atlas 3DSS.
- CUDA runtime/toolkit components remain subject to NVIDIA's license terms. Unofficial open-source community project, not affiliated with or endorsed by Thinking Machines Lab or NVIDIA.
