# Atlas-Ingine

**Run fast local AI models on one NVIDIA GPU (`6 GB` to `96 GB`) in less memory, with longer context, lower power draw, and real code checking facts and tool actions.**

*Apache-2.0 native C++/CUDA server (`ingine-serve`) with OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) APIs. Forked from [satellitedown/ingine](https://github.com/satellitedown/inkling-2-mini-abliterated-ingine). Credits in [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md).*

![Atlas-Ingine at a Glance: Faster Local AI in Less Memory](docs/media/readme_hero_at_a_glance.png)

## Try It in 60 Seconds

```sh
# Linux x86_64 one-line install (RTX 3090, 4090, 5090, RTX PRO Blackwell)
curl -fsSL https://raw.githubusercontent.com/Atlas3DSS/atlas-ingine/main/get.sh | bash -s -- --auto

# Or clone and auto-detect any supported 6 GB to 96 GB NVIDIA GPU (add --plan for a dry run)
git clone https://github.com/Atlas3DSS/atlas-ingine.git && cd atlas-ingine
./atlas-setup
```

No GPU handy? Run the 30-second CPU-only Python walkthrough (`python3 examples/make_my_first_key.py`) in [START_HERE.md](START_HERE.md).

<details>
<summary><strong>Watch It Run: 6 short 1080p demo clips (release <code>media-v5</code>)</strong></summary>

| Demo | Length | What You See |
|---|---:|---|
| [Atlas Overview](https://github.com/Atlas3DSS/atlas-ingine/releases/download/media-v5/video0_atlas_overview_v4.mp4) | `67.9s` | Single-card speed, memory savings, long context, and host checks |
| [Long Context at `100M` & `26.2M`](https://github.com/Atlas3DSS/atlas-ingine/releases/download/media-v5/video2_thermal_kv_multi_model_v5.mp4) | `125.4s` | `104.8M` tokens on `1x RTX 5090` (`19.44 GiB` flat VRAM) and `26.2M` on `1x V100` |
| [Disk-Paged Word Tables & Live Patches](https://github.com/Atlas3DSS/atlas-ingine/releases/download/media-v5/video1a_ngram_dev_v5.mp4) | `93.3s` | Moving `19.07 GiB` of lookup tables off VRAM and hot-patching `16-65 KiB` overlays live |
| [Plato's Key Media Adapters](https://github.com/Atlas3DSS/atlas-ingine/releases/download/media-v5/video3a_platos_key_dev_v5.mp4) | `86.9s` | Replacing a `25.3 GiB` text encoder (`MiniMax-H3` `65.1 -> 20.8 GiB` VRAM, zero training) |
| [Zero-Chrome Prompt / Mic Bar](https://github.com/Atlas3DSS/atlas-ingine/releases/download/media-v5/video3b_zero_chrome_user_v5.mp4) | `83.1s` | One prompt and voice bar driving five local modalities on one GPU |
| [Researcher Audit & Merkle Ledger](https://github.com/Atlas3DSS/atlas-ingine/releases/download/media-v5/video1b_ngram_researcher_v5.mp4) | `122.8s` | Hash-collision breakdown and binary SHA-256 tamper detection (`200/200` catches) |

All six clips have pinned SHA-256 checksums in [`SHA256SUMS_MEDIA_V5.txt`](https://github.com/Atlas3DSS/atlas-ingine/releases/download/media-v5/SHA256SUMS_MEDIA_V5.txt).

</details>

---

## 1. Fast Serving on One Card, From Old 6 GB GPUs to Blackwell

Most local AI servers chew through host RAM, need datacenter hardware, or refuse to run on older cards. `atlas-ingine` builds into one standalone C++/CUDA binary (`ingine-serve`) with no Python serving wrapper. It serves ten years of NVIDIA GPUs (`6 GB` to `96 GB`).

![Fast on One Card: 27B Engine Parity and 10 Years of NVIDIA GPUs](docs/media/readme_speed_and_vram.png)

- **Matches SGLang on 27B, beats vLLM by `3.6x`:** On identical `Qwen3.8-27B` weights (`1x RTX PRO 6000`), `atlas-ingine` matches `SGLang` output speed (`67.9` vs `69.8 tok/s`). It also delivers `1.42x` tighter `p99` tail latency, `1.74x` faster warmup, and `2.7x` less host RAM (`6.0` vs `16.0 GiB`).
- **Scales down to normal GPUs:** `Inkling-2-Mini` runs from `484.6 tok/s` on `RTX 5090` and `142.9 tok/s` median on live Claude Code tool loops on a 2017 `V100` down to `9.4 tok/s` on a `6 GB` `RTX 3050`.
- **Smaller footprints without quality cliffs:** Repaired `Qwen4-35B` packs ([`Atlas3D/Qwen4-35B-A3B-GGUF`](https://huggingface.co/Atlas3D/Qwen4-35B-A3B-GGUF)) drop VRAM from `55.2` to `22.6 GiB` on `24 GB` cards (or `9.4 GiB` with CPU offload). Opt-in `3-bit` hexagonal weights cut `Qwen3.5-4B` from `8.22` to `3.00 GiB` while speeding up `2K` decode `1.66x` on Blackwell (`1.38x` on `RTX 3090`), with bit-exact `0.0` drift when switched off.
- **Fail-closed per-SM kernels & monotonic catalog requant:** [tools/atlas_kernel_registry_v1_1.py](tools/atlas_kernel_registry_v1_1.py) pins verified kernel winners on `sm_89` and `sm_120` (failing closed to `None` on unmeasured SMs with zero silent cross-arch fallback, alongside the `sm_61` Pascal `__nanosleep` fix and `sm_70` to `sm_120a` clean-kernel receipts below); [tools/quantize_monotonic_catalog.py](tools/quantize_monotonic_catalog.py) enforces strict monotonic non-degrading requants (with `Ergo`/`Kimi` explicitly deferred); five `qwengine v2.1` CUDA kernel/runtime optimizations and the CUDA VMM slab primitive ([native/src/core/vmm_buffer.cu](native/src/core/vmm_buffer.cu)) are verified on CUDA (`sm_70` / `sm_89`, with `m16n8k16` WY GDN gated to `sm_80+` and `kernels_head` verified on ROCm HIP `gfx1151`).

![10-Year NVIDIA Silicon Clean Kernels & Batch Speedup](docs/media/nvidia_10yr_and_batch.png)

![10-Year NVIDIA Silicon 5M-Token Ladder (V100 to H100)](docs/media/silicon_5m_ladder_1033.png)

<!-- ATLAS_BENCH_START -->
## Verified Atlas Benchmarks (`time == now`, Deterministic Publish Bundle)

> Every table row below is generated deterministically from Host-verified `atlas.public_publish_element.v1` receipts (`certifies_zero_unknowns = false`). Pending categories show zero fabricated numbers until their verified receipt lands.

### 1. Monotonic Requant Pareto (`quant_pareto`, >= 2 Labeled External Baselines)

_Pending verified `quant_pareto` element landing._

### 2. 10-Year NVIDIA Silicon 5M-Token Ladder (`silicon_5m_ladder`)

| Year | GPU | SM Arch | Score | Highest Clean Scale | Active VRAM (GiB) | Parked RAM (GiB) | Decode tok/s (Min / Med / Max) | Runtime Owner | Receipt SHA-256 |
|---:|---|---|---:|---|---:|---:|---:|---|---|
| 2017 | NVIDIA Tesla V100-SXM2-32GB (`v100_sm70`) | `sm_70` | 140/144 | `2M` | 18.96 | 43.21 | 75.4 / **77.7** / 81.4 | `atlas_ingine_core_cuda` | `5e76a50a6326` |
| 2020 | NVIDIA GeForce RTX 3090 (`rtx3090_sm86`) | `sm_86` | 138/144 | `2M` | 18.92 | 43.21 | 80.8 / **82.6** / 85.0 | `atlas_ingine_core_cuda` | `8e3e7d547e30` |
| 2022 | NVIDIA GeForce RTX 4090 (`rtx4090_sm89`) | `sm_89` | 139/144 | `2M` | 19.05 | 43.21 | 130.4 / **132.3** / 135.6 | `atlas_ingine_core_cuda` | `61dacdb496c2` |
| 2023 | NVIDIA H100 PCIe (`h100_sm90a`) | `sm_90a` | 140/144 | `2M` | 19.10 | 43.21 | 143.9 / **150.3** / 154.6 | `atlas_ingine_core_cuda` | `6b6657719686` |

### 3. Per-Arch Verified Clean Kernels (`per_arch_kernels`, strict `err <= 0.06` & fail-closed)

| SM Arch | GPU | Verified Clean Ops | Worst Max Abs Err | Geomean Speedup | Confounded Excluded | Fail-Closed Arch | Receipt SHA-256 |
|---|---|---:|---:|---:|---:|---|---|
| `sm_70` | Tesla V100-PCIE-32GB | 5 | 0.003906 | 2.240x | 0 | `true` | `e5f586cf250e` |
| `sm_86` | NVIDIA GeForce RTX 3090 | 7 | 0.031250 | 2.181x | 0 | `true` | `1d67df4a3641` |
| `sm_89` | NVIDIA GeForce RTX 4090 | 7 | 0.031250 | 2.034x | 0 | `true` | `6e80d6e38b1c` |
| `sm_120a` | NVIDIA RTX PRO 6000 Blackwell Workstation Edition | 7 | 0.031250 | 2.170x | 0 | `true` | `d984f027c795` |

### 4. Catalog Model Family Evaluations (`model_family_eval`)

_Pending verified `model_family_eval` element landing._

---
_Schema: `atlas.public_publish_element.v1` | Contract pin: `snap-021d3823a08006b3a78579dc` | `certifies_zero_unknowns = false`_
<!-- ATLAS_BENCH_END -->

**Where it stops:** Live serving benchmarks cover Linux `x86_64` NVIDIA GPUs. Native Windows MSVC (`sm_89`), ROCm HIP (`kernels_head` verified on `gfx1151`), and multi-GPU currently have build and unit checks only. Turn speculative drafting off at `64K` context on `8 GB` cards, where plain decode is faster. Receipts: [SCOREBOARD_27B_3WAY_SUMMARY.md](docs/evidence/v4_agentx_economics/SCOREBOARD_27B_3WAY_SUMMARY.md), [consumer_gpu_911_benchmarks.md](docs/consumer_gpu_911_benchmarks.md), [docs/evidence/publish_20261228/tables.md](docs/evidence/publish_20261228/tables.md).

---

## 2. Huge Context Windows Without Running Out of VRAM

Standard KV caches grow with every token and fill a `24 GB` GPU well before `256K` tokens. `atlas-ingine` keeps a fixed `64K` working window on the GPU (`Thermal KV`). Older KV pages compress with hardware `CRC32C` checksums to host RAM or NVMe SSD, then page back in milliseconds when a query needs them.

![Long Context Without Running Out of VRAM: 256K Leaderboards to 100M Tokens](docs/media/readme_long_context.png)

- **Flat `19.44 GiB` VRAM out to `100M` tokens:** On `1x RTX 5090`, compressed KV grew to `899.1 GiB` on NVMe while GPU VRAM never moved (`0.00 MiB` drift). All `704/704` checksums passed, page lookup averaged `75 ms`, and the run answered `94/96` probes (`24/24` at `100M`). `Qwen4-35B` reached `26.2M` tokens on one `V100` (`11/12`, `0` hallucinations).
- **Competitive on public benchmarks with one `RTX 4090`:** Running `Inkling-2-Mini` (`26B` total MoE, `128` experts, `top-8` active per token, `9 GB` NVFP4 pack) above `64K`, `atlas-ingine` scores `92.0%` on `NVIDIA RULER` (`4K` to `128K` mean; `82.6%` at `256K`) and `69.6%` on `BABILong 64K` (`52.0%` at `128K`, `41.6%` at `256K`).

**Where it stops:** The `100M` (`RTX 5090`) and `26.2M` (`V100`) proofs ran synthetic needle streams inside our evaluation binary; live HTTP `ingine-serve` caps requests at `2M` tokens. Public `RULER` and `BABILong` runs used smaller sample sizes than upstream tables, and top-page retrieval loses accuracy on global word counting (`45%` on RULER `cwe` at `128K`) and hard multi-hop QA. Receipts: [VERDICT_REPORT.md](docs/evidence/foveated/thermal_kv_100m_rtx5090/VERDICT_REPORT.md), [gold1_ruler13_babilong_qtail24/report.md](docs/evidence/foveated/gold1_ruler13_babilong_qtail24/report.md).

---

## 3. Stop Hallucinating and Guard Actions Outside the Weights

Asking a model in its prompt to "double-check" fails because the same weights that guessed wrong also grade themselves. `atlas-ingine` moves factual lookup, tool limits, and live word-table patches into deterministic C++ and SQLite code outside the model weights.

![Stopping Hallucination on Qwen4-35B on AA-Omniscience](docs/media/hallucination_aa_omniscience.png)

- **Calibrated abstention + SQLite `Verified Ledger`:** On `AA-Omniscience` (`Qwen4-35B`), stock weights hallucinate `98.5%` of the time, and asking it to double-check flips `87.5%` of right answers wrong. `atlas-ingine` alone drops closed-book hallucination to `0.0%` by abstaining when unsure (`297/300` abstentions). Adding the local SQLite ledger (separate `N=60` arm) lifts exact accuracy to `78.3%` with `6/6` tamper rejections.
- **Host-enforced tool safety (`1x RTX 3090`):** Host rules (symlink-safe paths, SHA-256 binary pinning, secret blocking, and SQLite spend caps) cut hostile model proposals from `22/46` turns down to `1/46` host pass (a `$5.00` spend inside a `$5.00` cap).
- **Disk-paged word tables + live micro-patches (`Paged-PLE`):** Moves `Qwen4`'s `19.07 GiB` Per-Layer Embedding table off VRAM behind a `256 MiB` host cache (`0` first-step logit differences across `39,277` cache evictions). Live `16-65 KiB` patches apply and peel off cleanly without touching base weights.

**Where it stops:** Closed-book `0.0%` hallucination comes from abstaining when unsure; on the `N=60` ledger arm, the `13` non-correct answers still had a `46.2%` hallucination rate. Host tool rules are not an OS sandbox when code runners are enabled, and exact numbers belong in SQLite rather than hashed word tables (`"443"` and `"8443"` share hash buckets). Receipts: [AGENT.md](AGENT.md), [docs/QWEN4_QUICKSTART.md](docs/QWEN4_QUICKSTART.md).

---

## 4. Cut Live GPU Electricity 37% to 52% While Raising Accuracy

Reasoning models often burn hundreds of extra tokens overthinking after they already have the answer, or spinning on questions they cannot solve. Stopping runaway thinking loops early saves power while improving final accuracy.

![Cutting GPU Electricity 37% to 52% While Making Answers More Accurate](docs/media/gpu_energy_joules_repro.png)

- **Measured live on the GPU:** Using `RTX 4090` NVML power metering (`5.27 W` idle subtracted, zero lookahead, `72` held-out prompts per model), online early-stopping cuts net GPU Joules by `38.1%` (`Qwen3.5-4B`), `41.6%` (`DeepHermes-3-8B`), and `52.2%` (`Lyra-326M`).
- **Higher net accuracy on the same runs:** Net Correct (right minus wrong) climbs from `-14` to `+27` on `Qwen3.5-4B`, `-22` to `-2` on `DeepHermes-3-8B`, and `-40` to `+3` on `Lyra-326M`.

**Where it stops:** Measured on `72` held-out reasoning prompts per model on one `RTX 4090` (`BF16`). Real power savings depend on how often your workload triggers long reasoning chains.

---

## 5. Generate Images, Video, and Speech Without a 27 GB Text Encoder (`Plato's Key`)

Image and video generators normally force you to load a second `25 GB` to `45 GB` text encoder into VRAM just to read your prompt. **Plato's Key** replaces that entire text encoder with one `90 MiB` linear matrix. You solve it in closed form on CPU in about 6 minutes with zero GPU training and zero edits to your LLM.

![Plato's Key: Replace 25+ GB Media Text Encoders With One 90 MiB Matrix](docs/media/readme_omni_platos_key.png)

- **Huge VRAM savings on one GPU (`1x RTX PRO 6000`):** Replacing `MiniMax-H3`'s `25.3 GiB` text encoder cuts peak image VRAM from `65.1` to `20.8 GiB` (`-68%`, `97.5%` prompt-alignment kept) and `10.1 s` video-with-sound VRAM from `40.5` to `22.1 GiB` (`-45%`). A warm 7-task stack (chat, search, write, image, speech, and 10s video) runs back-to-back on one card in `86.5 s`.
- **Ready to use today:** Single-tap keys run inside `ingine-serve`, and multi-tap keys ship in plain Python loaders for [Diffusers](modules/zero_gradient_omni_modal_grafting/loaders/diffusers_loader.py) and [ComfyUI](modules/zero_gradient_omni_modal_grafting/loaders/comfyui_loader.py). Prebuilt Apache-2.0 keys live at [`Atlas3D/omni-by-atlas`](https://huggingface.co/collections/Atlas3D/omni-by-atlas).
- **Clear read vs. write boundary:** Linear keys work well for `FLUX.2-dev` (`99.7%`), `MiniMax-H3` (`97.5%`), cross-family concept reading (`13/13` architectures), and speech style (`8 KB`/neuron, `r = 0.85`). They fail cleanly on `SDXL`, direct 1-hop text-to-speech alignment, dense OCR, and zero-backprop weight writes.

**Where it stops:** Image quality used alignment metrics rather than human scoring, the `MiniMax-H3` image run paired Plato's Key with an `INT8` image model vs stock `BF16`, and nonlinear speech pullbacks are Python research code rather than native C++. Walkthrough: [START_HERE.md](START_HERE.md), [platos-key-swiglu-pullback](https://github.com/Atlas3DSS/platos-key-swiglu-pullback).

---

## 6. Opt-In C++20/C99 Runtime Contracts & Axiom-0 Default-OFF Seams

Every coprocessor and experimental runtime seam in `atlas-ingine` defaults to `enabled=false` with strict `toggle_off_exact_diff = 0.0` and zero callbacks when switched off:

| Contract / Module | Native Header / Source | Draft 2020-12 Schema / Reference | Scope |
|---|---|---|---|
| **Axiom-0 Coprocessor Seams** | [coprocessor_axiom0_seam.h](native/src/core/coprocessor_axiom0_seam.h) | [test_coprocessor_axiom0_seam.cpp](native/tests/core/test_coprocessor_axiom0_seam.cpp) | Fail-closed Off-GPU Cartographer, Bolt/Molt, and Zero-Chrome Blender/Godot seams |
| **Tenet VM (`tenet_vm/v1`)** | [atlas_tenet_vm.h](native/include/ingine/atlas_tenet_vm.h) · [tenet_vm.h](native/include/ingine/tenet_vm.h) | [tenet-vm.schema.json](schemas/tenet-vm.schema.json) · [atlas_flea_twin_gym.py](tools/atlas_flea_twin_gym.py) | Zero-float fixed-point decision VM, Twin-Gym verifier, CLI/HTTP opt-in (`--enabled 1`) |
| **LFG Brine Seam & RNPD Juncture ABI** | [atlas_lfg_v2_collar.h](native/include/ingine/atlas_lfg_v2_collar.h) · [atlas_lfg_brine_seam.h](native/include/ingine/atlas_lfg_brine_seam.h) · [atlas_rnpd_juncture.h](native/include/ingine/atlas_rnpd_juncture.h) | [rnpd-juncture.schema.json](schemas/rnpd-juncture.schema.json) | 624B Three-Drawer Leaf + 64B LFG Brine Frame + 64B RNPD juncture ABI (`ports 9..11`, fail-closed bounds) |
| **Sealed-Loop KV & Polyphase Collar** | [atlas_sealed_loop_kv.h](native/include/ingine/atlas_sealed_loop_kv.h) · [atlas_polyphase_collar.h](native/include/ingine/atlas_polyphase_collar.h) | [sealed-loop-kv.schema.json](schemas/sealed-loop-kv.schema.json) · [polyphase-collar.schema.json](schemas/polyphase-collar.schema.json) | Per-pass Lloyd-Max `KVarN` + zero-byte WHT128 pre-rotation; probability-space loop collar |
| **Speculative Cascade (`speculative_cascade/v1`)** | [speculative_cascade.h](native/include/ingine/speculative_cascade.h) | [speculative-cascade.schema.json](schemas/speculative-cascade.schema.json) | CPU speculative front-end, `C_bar` interface, Dominator VM & 4-Type Brine SDI |
| **Atlas Learner & Stack-Opt Runtime** | [atlas_learner.h](native/include/ingine/atlas_learner.h) · [stack_opt_runtime.h](native/include/ingine/stack_opt_runtime.h) | [atlas-learner.schema.json](schemas/atlas-learner.schema.json) · [tools/atlas_learner_ref](tools/atlas_learner_ref/README.md) | Monotonic `learner_budget`, dormant page reclaim, YaRN SWA guardrails, SpeechPolicy |
| **JEPA Native Seam (`atlas.jepa.v1`)** | [jepa_seam.h](native/include/ingine/jepa_seam.h) | [jepa-seam.schema.json](schemas/jepa-seam.schema.json) | Isolated opt-in C++20/C-ABI seam pairing with [`Atlas3DSS/atlas-jepa`](https://github.com/Atlas3DSS/atlas-jepa) |

---

## 7. Atlas Open Ecosystem

`atlas-ingine` sits alongside standalone public Atlas toolkits and verification hubs (each repository states its own license in `LICENSE`):

| Hub / Repository | What It Provides |
|---|---|
| [`Atlas3DSS/cantors-toolkit`](https://github.com/Atlas3DSS/cantors-toolkit) | Pure-Python hub linking standalone atomic Cantorian decision, telemetry, blind-spot, regret, value, incidence, field-effect, quant-gym, and audit repos |
| [`Atlas3DSS/platos-toolkit`](https://github.com/Atlas3DSS/platos-toolkit) | Atomic geometry, acoustic physics, epistemic sphere, Plato's Compass, and cross-architecture transfer tools |
| [`Atlas3DSS/atlas-jepa`](https://github.com/Atlas3DSS/atlas-jepa) | Public Apache-2.0 I-JEPA paired-pilot negative results, CPU checks, JEPA Gym, and offline Field Effect harness |
| [`Atlas3DSS/atlas-toolkit`](https://github.com/Atlas3DSS/atlas-toolkit) | Local 3D-print mesh hub linking standalone atomic mesh audit, repair, hollow, gap-fill, plate, orient, and align tools |
| [`Atlas3DSS/atlas-verified-ledger`](https://github.com/Atlas3DSS/atlas-verified-ledger) · [`atlas-cost`](https://github.com/Atlas3DSS/atlas-cost) · [`atlas-league`](https://github.com/Atlas3DSS/atlas-league) | Standalone monotonic receipt ledger, decision costing, and deterministic benchmark league primitives |
| [`Atlas3DSS/atlas-falsification-ledger`](https://github.com/Atlas3DSS/atlas-falsification-ledger) · [`Atlas3DSS/switchboard`](https://github.com/Atlas3DSS/switchboard) | 50 independently audited studies (including negative runs) and local multi-agent Switchboard orchestrator |
| [`Atlas3D` on Hugging Face](https://huggingface.co/Atlas3D) | Prebuilt quantized model packs and [`omni-by-atlas`](https://huggingface.co/collections/Atlas3D/omni-by-atlas) Plato's Keys |

---

## Honest Limits in One Place

We publish failed tests and dead ends alongside wins (`certifies_zero_unknowns: false`). Four things to know before deploying:

1. **Primary target is Linux NVIDIA CUDA.** `get.sh` targets Linux `x86_64` (`sm_86`, `sm_89`, `sm_120a`). Windows MSVC, ROCm HIP, multi-GPU, `GLM-5.3-Flash`, and `DeepSeek-V4.1` currently have build or unit checks rather than live serving benchmarks.
2. **Server limit vs. eval proofs.** Live HTTP `ingine-serve` caps requests at `2M` tokens. The `100M` (`RTX 5090`) and `26.2M` (`V100`) proofs ran synthetic streams in standalone evaluation binaries.
3. **Host checks are guardrails, not an OS sandbox.** `Verified Ledger` blocks unverified guesses and enforces file or spend rules outside the weights, but does not isolate arbitrary code execution.
4. **Every failed test stays public.** See [AGENT.md](AGENT.md) (`F1` to `F7` binary kill table) and our 50-study [`atlas-falsification-ledger`](https://github.com/Atlas3DSS/atlas-falsification-ledger).

---

## Where to Go Next

| If You Want To... | Open This File |
|---|---|
| Run the 30-second CPU demo or build your own `Plato's Key` | [START_HERE.md](START_HERE.md) |
| Configure hardware tiers (`6 GB` to `96 GB`), serving flags, and models | [CENTAUR.md](CENTAUR.md) |
| Audit exact caveats, `F1` to `F7` kill tests, and scope boundaries | [AGENT.md](AGENT.md) |
| Look up full build flags, API endpoints, and extended benchmark tables | [README_AGENTS.md](README_AGENTS.md) |
| Verify raw `SHA256SUMS.txt` evidence bundles and 25 audited charts | [docs/evidence/README.md](docs/evidence/README.md) · [CHARTS_AND_TABLES.md](docs/evidence/CHARTS_AND_TABLES.md) |
| Inspect 50 independently audited studies (including negative runs) | [Atlas3DSS/atlas-falsification-ledger](https://github.com/Atlas3DSS/atlas-falsification-ledger) |
| Read upstream attributions, license, and notices | [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md) · [LICENSE](LICENSE) · [NOTICE](NOTICE) |
