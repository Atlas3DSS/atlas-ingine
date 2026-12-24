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
- **Smaller footprints without quality cliffs:** Repaired `Qwen4-35B` packs ([`Atlas3D/Qwen4-35B-A3B-GGUF`](https://huggingface.co/Atlas3D/Qwen4-35B-A3B-GGUF)) drop VRAM from `55.2` to `22.6 GiB` on `24 GB` cards (or `9.4 GiB` with CPU offload). New opt-in `3-bit` hexagonal weights cut `Qwen3.5-4B` from `8.22` to `3.00 GiB` while speeding up `2K` decode `1.66x` on Blackwell (`1.38x` on `RTX 3090`), with bit-exact `0.0` drift when switched off.

**Where it stops:** Live serving benchmarks cover Linux `x86_64` NVIDIA GPUs. Native Windows MSVC (`sm_89`), ROCm HIP, and multi-GPU currently have build and unit checks only. Turn speculative drafting off at `64K` context on `8 GB` cards, where plain decode is faster. Receipts: [SCOREBOARD_27B_3WAY_SUMMARY.md](docs/evidence/v4_agentx_economics/SCOREBOARD_27B_3WAY_SUMMARY.md), [consumer_gpu_911_benchmarks.md](docs/consumer_gpu_911_benchmarks.md).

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
