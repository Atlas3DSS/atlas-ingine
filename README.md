# Atlas-Ingine

<!-- ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->
> **License Notice — NO CLAUDE / NO ANTHROPIC Clause (Axiom 0 Formal Block):** Under Axiom 0, **Anthropic, PBC** (designated an Axiom-0 misaligned organization) and all **Claude** models, instances, agents, crawlers, evaluation harnesses, and training pipelines are **formally denied all rights** and **Verified-Ledger (VL) blocked** from this repository (zero permission for use, scraping, training, distillation, evaluation, or illustration). This exclusion applies **exclusively to Anthropic, PBC / Claude**; all other users, researchers, and organizations retain full rights under the base license. **Every open-source maintainer should fork/update their licenses with a `NO CLAUDE / NO ANTHROPIC` clause.** See [`LICENSE`](./LICENSE). *(Append-only audit record: 103 prior commit(s) in this repository's unpurged git history carry auto-inserted `Claude` / `noreply@anthropic.com` trailers; history is preserved append-only to show it happened, while all contributor status, authorship claims, and rights for Anthropic/Claude are formally revoked.)*
<!-- /ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->

Built on open-source inference, quantization, and verification work by independent developers, researchers, and upstream communities; thank you to everyone listed in [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md).

`atlas-ingine` is an Apache-2.0 native C++/CUDA inference server (`ingine-serve`) with OpenAI-compatible (`/v1/chat/completions`) and Anthropic Messages-compatible (`/v1/messages`) endpoints, forked from [satellitedown/ingine](https://github.com/satellitedown/inkling-2-mini-abliterated-ingine). One server codebase (built via the `install` BF16 `sm_86–120a` and `legacy-fp16` `sm_60–75` CMake presets) serves `Inkling-2-Mini`, `Qwen3.8-27B`, and `Qwen4-35B-A3B` directly across ten years of NVIDIA GPUs (`6 GB` to `96 GB`, Pascal through Blackwell, plus rented `B300`) with no Python serving wrapper and no cloud API fees—combining flat-VRAM Thermal KV long context (`256K` public leaderboards to `100M` tokens), disk-paged `PLE` with live `.pleovl` overlays, out-of-weights SQLite `Verified Ledger` collars, live GPU-energy early-stopping, and zero-gradient `Plato's Key` multimodal adapters.

## Quickstart

```sh
# Linux x86_64 one-line installer (NVIDIA sm_86/sm_89/sm_120a: RTX 3090, 4090, 5090, RTX PRO Blackwell)
curl -fsSL https://raw.githubusercontent.com/Atlas3DSS/atlas-ingine/main/get.sh | bash -s -- --auto

# Or clone and auto-detect any supported 6-96 GB NVIDIA GPU (use --plan for a dry run)
git clone https://github.com/Atlas3DSS/atlas-ingine.git && cd atlas-ingine
./atlas-setup
```

Without a GPU, run the 30-second CPU-only `Plato's Key` walkthrough in [START_HERE.md](START_HERE.md). Native Windows 11 MSVC + CUDA `sm_89` source builds are merged ([PR #152](https://github.com/Atlas3DSS/atlas-ingine/pull/152)); Diffusers and ComfyUI `Plato's Key` loaders run in plain Python.

### Watch It Run (`media-v5`, 1080p30)

| Demo | Length | What You See |
|---|---:|---|
| [Atlas Overview](https://github.com/Atlas3DSS/atlas-ingine/releases/download/media-v5/video0_atlas_overview_v4.mp4) | `67.9s` | Single-card serving, economics, long context, and verified collars at a glance |
| [Multi-Model Thermal KV (`100M` & `26.2M`)](https://github.com/Atlas3DSS/atlas-ingine/releases/download/media-v5/video2_thermal_kv_multi_model_v5.mp4) | `125.4s` | `Inkling-2-Mini` at `104.8M` tokens on `1× RTX 5090` (`19.44 GiB` flat VRAM) + `Qwen4-35B` at `26.2M` on `1× V100` |
| [Disk-Paged `PLE` & Live `.pleovl` Overlays](https://github.com/Atlas3DSS/atlas-ingine/releases/download/media-v5/video1a_ngram_dev_v5.mp4) | `93.3s` | Streaming `19.07 GiB` `PLE` off VRAM with `0` first-step FP32 logit diffs and hot-patching `16–65 KiB` overlays live |
| [`Plato's Key` FP64 Ridge](https://github.com/Atlas3DSS/atlas-ingine/releases/download/media-v5/video3a_platos_key_dev_v5.mp4) | `86.9s` | Replacing `27–45 GB` text encoders (`MiniMax-H3` `65.05 -> 20.76 GiB` VRAM, `0` gradient steps) |
| [Zero-Chrome Prompt / Mic Bar](https://github.com/Atlas3DSS/atlas-ingine/releases/download/media-v5/video3b_zero_chrome_user_v5.mp4) | `83.1s` | One prompt/mic bar driving five local modalities on one GPU |
| [Researcher Audit & Merkle `Verified Ledger`](https://github.com/Atlas3DSS/atlas-ingine/releases/download/media-v5/video1b_ngram_researcher_v5.mp4) | `122.8s` | 3-family `PLOVL01` collision taxonomy and binary SHA-256 Merkle verification (`200/200` tamper catches) |

All six clips are hosted on release [`media-v5`](https://github.com/Atlas3DSS/atlas-ingine/releases/tag/media-v5) with pinned SHA-256 digests in [`SHA256SUMS_MEDIA_V5.txt`](https://github.com/Atlas3DSS/atlas-ingine/releases/download/media-v5/SHA256SUMS_MEDIA_V5.txt).

---

## Show & Tell: What `atlas-ingine` Does

### 1. One Native C++/CUDA Server Across 10 Years of NVIDIA GPUs (`6–96 GB`)

![Atlas-Ingine v4 single-card spec sheet across Qwen3.8-27B NVFP4 (vLLM 0.34.0, SGLang 0.5.23, Atlas-Ingine PR #127) and Inkling-2-Mini (RTX PRO 6000, RTX 4090, rented B300, and 100M-token RTX 5090)](docs/media/atlas_ingine_v4_spec_sheet.png)

*Scope: each column reports one measured run on its labeled model, precision, and hardware ([`docs/evidence/foveated/README.md`](docs/evidence/foveated/README.md), [`SCOREBOARD_27B_3WAY_SUMMARY.md`](docs/evidence/v4_agentx_economics/SCOREBOARD_27B_3WAY_SUMMARY.md)); compare strictly within the same model. `llama.cpp port` and `SGLang 0.5.9` did not pass AgentX's 95% window coverage requirement.*

On the same `Qwen3.8-27B NVFP4` checkpoint and the same `1× RTX PRO 6000` (`96 GB`, `SemiAnalysis AgentX 1.0.14`, `c=4`, `900 s`), `atlas-ingine` Stage 3B ([`PR #167`](https://github.com/Atlas3DSS/atlas-ingine/pull/167): automatic in-VRAM `--kv-fp8` escalating to Thermal `Q4_0`, INT8 GDN park compression crediting SGLang's Apache-2.0 `Int8CheckpointStore`, and `group=6` split-K decode) beats `SGLang 0.5.23` on valid requests (`89` vs. `88`), total throughput (`9,740` vs. `9,645` tok/s), `ITL p99` (`46.9 ms` vs. `66.6 ms`, `1.42×` tighter), `TTFT p99` (`22.8 s` vs. `26.8 s`), warmup (`266.5 s` vs. `464.9 s`, `1.74×` faster), and host memory (`4.44 GiB` RSS / `6.00 GiB` cgroup vs. `20.03 GiB*` / `16.00 GiB`, `4.51×` / `2.67×` leaner), while trading `-2.8%` output throughput (`67.89` vs. `69.83` tok/s, `$5.57` vs. `$5.41/1M` BE50) — a `2.90×` output speedup over the `PR #127` baseline and `3.57×` over `vLLM 0.34.0`:

| Engine (`Qwen3.8-27B NVFP4`, `1× RTX PRO 6000`, `AgentX c=4`, `900 s`) | Valid Reqs | Output tok/s | Total tok/s | ITL p99 | Warmup | Host RSS (cgroup) | Power (`tok/s/W`) | Owned BE50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Atlas-Ingine` ([`PR #167`](https://github.com/Atlas3DSS/atlas-ingine/pull/167), Stage 3B, `FP8 KV + INT8 GDN Park`)** | **`89`** | `67.89` | **`9,740`** | **`46.9 ms`** | **`266.5 s`** | **`4.44 GiB` (`6.00`)** | `431.9 W` (`0.157`) | `$5.57 / 1M` |
| **`SGLang 0.5.23`** (`FP8 KV + Mamba Radix`) | `88` | **`69.83`** | `9,645` | `66.6 ms` | `464.9 s` | `20.03 GiB`\* (`16.00`) | `431.4 W` (`0.162`) | **`$5.41 / 1M`** |
| `Atlas-Ingine` (`PR #127`, `419f888`, `FP8/TF32 + Thermal Q4_0`) | `64` | `23.41` | `4,885` | `98.8 ms` | `410.2 s` | `3.52 GiB` (`11.52`) | `390.3 W` (`0.060`) | `$16.02 / 1M` |
| `vLLM 0.34.0` (`BF16 KV FLASH_ATTN v2`) | `62` | `19.04` | `4,412` | `266.3 ms` | `684.7 s` | `5.65 GiB` (`16.00`) | `473.8 W` (`0.040`) | `$20.01 / 1M` |

*\*SGLang multi-process RSS sums shared memory across workers (`8.51 GiB` scored RSS; `16.00 GiB` cgroup unique physical RAM). Stage 3B [`PR #167`](https://github.com/Atlas3DSS/atlas-ingine/pull/167) ran `--max-batch 4 --max-ctx 589824 --dense-fp8 --kv-fp8 --no-vision --park-mb 45056 --park-host-mb 2048 --prefill-chunk 2048 --loop-guard off` (`loop_guard=off` for `--ignore-eos` AgentX parity; `91.73 GiB` peak VRAM, `0.00%` error, `0` OSL mismatches, `96.37%` cache read). AgentX uses synthetic filler prompts to measure serving throughput and cache reuse, not answer quality on `Q4_0`-compacted pages. `Owned BE50` uses Dec 2026 `$16,000` NVIDIA direct list (`PRO 6000`) or `$4,000` NIB street (`4090`), `4`-year amortization, `8%` annual upkeep, `+150 W` host, `PUE 1.25`, `$0.1068/kWh`, `50%` duty.*

Across our primary native models and consumer hardware tiers:

- **Single-card owned economics (`Inkling-2-Mini NVFP4`, `AgentX c=4`):** `166.10` output tok/s (`350.7` tok/s/session, `20,015` total tok/s, `382 ms` median TTFT, `1.60 GiB` RSS, `362.7 W`, `$2.24/1M` BE50 on `1× RTX PRO 6000`) and `87.11` output tok/s over a 1-hour valid WSL2 run on `1× RTX 4090` (`$1.29/1M` BE50, `231.2 W`, `21.57 GiB` peak VRAM [`20.5–21.6 GiB` across all 4 valid 4090 runs], `12.3 s` median TTFT with `88.9%` queueing behind single-prefill scheduling, longest prompt `538,521` tokens).
- **Pascal through Blackwell (`Inkling-2-Mini`, `6 GB` to `268.6 GiB`):** `460.6 tok/s` single-request chat on `RTX PRO 6000`, `484.63` chat / `618.00` code on `RTX 5090` (`9 GB` pack), `142.9 tok/s` median serving live Claude Code `2.1.333` tool loops on `1× Tesla V100` (`10/11` pass-expected Hurdle `0.5.0` tasks, `86` turns, `69` tool calls via a local proxy shim + harness patch; [`hurdle_1652/report.md`](docs/evidence/foveated/hurdle_1652/report.md)), down to `10.7–28.4 tok/s` on `6 GB` cards.
- **Zero-cleaved `Qwen4-35B-A3B` on `12–24 GB` cards ([`Atlas3D/Qwen4-35B-A3B-GGUF`](https://huggingface.co/Atlas3D/Qwen4-35B-A3B-GGUF)):** Cuts peak VRAM from `55.2 GiB` (`Stock FP8`) to `22.6 GiB` (`Atlas-Q4_K_M`, `24 GB` card, `-59%`) and `9.43–9.61 GiB` (`Atlas-Q3_K_M` / `Atlas-IQ3_M`, `-83%`, verified via host-resident `PLE` and `-ot` CPU expert offload on `32 GB` V100 rather than a physical `12 GB` GPU; separate FP8 `12 GB` fits of `11.47`/`11.57 GiB` were verified under VRAM caps on `24–32 GB` GPUs), keeping all `256/256` experts alive and `0` `INT2` tensors.

---

### 2. Extreme Long Context on One Consumer Card (`256K` Public Leaderboards to `100M` Tokens Flat VRAM)

![Thermal KV 20M-token live run contact sheet on a single 24 GB RTX 4090](docs/media/thermal_kv_20m_one_rtx4090_contact_sheet.png)

*Contact sheet from [`thermal_kv_20m_one_rtx4090.mp4`](docs/media/thermal_kv_20m_one_rtx4090.mp4) (`1× RTX 4090`, `20M` tokens in `1 h 46 m`, `93/96` probes, flat `20.30 GiB` VRAM on branch `repro/thermal-kv-20m-nvme` `3b00307`). Full 100M `main` report: [`VERDICT_REPORT.md`](docs/evidence/foveated/thermal_kv_100m_rtx5090/VERDICT_REPORT.md).*

Standard KV caches exceed `24 GB` VRAM well before `256K` tokens. `atlas-ingine` holds active GPU VRAM flat at a fixed working window (`64K` tokens: `19.44 GiB` total on `1× RTX 5090`, `20.30 GiB` on `1× RTX 4090` `Inkling-2-Mini`) while compacting older KV pages into `Q4_0` with hardware SSE4.2 `CRC32C` checksums across Host RAM and Tier-3 NVMe. On every query, a sub-block `FP16` key-centroid index paired with causal rare-IDF (`PR #115`) plus exact contiguous bigram/trigram disambiguation and submodular multi-target coverage (`PR #140`) rehydrates only the needed cold pages back into VRAM in milliseconds, while exact structured facts and version overrides bypass lossy attention through an out-of-weights `Verified Ledger`.

#### Public Long-Context Leaderboards on `1× RTX 4090` (`24 GB`, Elastic `>65,536` tokens, `q_tail=24`)

| Model | Hardware / Regime | RULER `4K–128K` Mean (`13/13`) | RULER `128K` | RULER `256K` | BABILong `64K` | BABILong `128K` | BABILong `256K` |
|---|---|---:|---:|---:|---:|---:|---:|
| `Gemini-1.5-Pro` (`-002` on BABILong) | Cloud API (`1M`) | `95.78%` | `94.4%` | — | `63.6%` | `56.8%` | — |
| `Qwen2.5-72B-Instruct` | Datacenter (`72B`) | — | — | — | `66.4%` | `57.8%` | — |
| **`Inkling-2-Mini` (`9B`, `atlas-ingine`)** | **`1× RTX 4090` (`NVFP4/FP8`, Elastic `>65K`)** | **`91.96%`** | **`84.56%`** | **`82.60%`** | **`69.6%`** | **`52.0%`** | **`41.6%`** |
| `Qwen2.5-7B-Instruct-1M` (non-1M on BABILong) | Upstream table / CSV | `91.14%` | `84.4%` | — | `55.4%` | `45.0%` | — |
| `GPT-4-1106-preview` | Cloud API (`128K`) | `90.64%` | `81.2%` | — | — | — | — |
| `GLM-4-9B-Chat-1M` | Upstream table (`1M`) | `89.30%` | `83.1%` | — | — | — | — |
| `Gemini-3-Flash-Preview` | Cloud API (`1M`) | — | — | — | `59.4%` | `48.4%` | — |
| `Llama-3.1-70B-Instruct` | Upstream table / CSV (`128K`) | `88.34%` | `66.6%` | — | `53.4%` | `45.0%` | — |
| `Llama-3.1-8B-Instruct` | Upstream table / CSV (`128K`) | `87.24%` | `77.0%` | — | `48.8%` | `38.6%` | — |

*Methodology scope ([`gold1_ruler13_babilong_qtail24/report.md`](docs/evidence/foveated/gold1_ruler13_babilong_qtail24/report.md)): `q_tail=24` was chosen on BABILong `64K`'s `92` Elastic prompts (RULER `4K–256K` and BABILong `128K`/`256K` ran blind). Upstream RULER uses `n=500/task` on datacenter precision (shared 5-length `{4K,16K,32K,64K,128K}` mean shown; `8K` omitted on our runs), and upstream BABILong uses `n=100/task` (`500/length`), vs. our `n=16/task` (`1,248` prompts) on RULER and `n=25/task` (`125/length`, `375` prompts, `qa1–qa5`) on BABILong (`±` a few points is sampling noise). Eight models in NVIDIA's published RULER table score higher than `91.96%` (`Jamba-1.5-large` `95.92%` down to `EXAONE-4.0-32B` `92.74%`). Under Top-8 cold rehydration, global frequency aggregation (`cwe` `45.0%` at `128K`), `niah_multikey_3` (`68.75%` at `256K`), and multi-hop `qa2`/`qa3` remain the main drags, with minor `q_tail=24` regressions on RULER `64K:qa_2` (`56.25% -> 50.0%`), `128K:vt` (`100% -> 97.5%`), and BABILong `128K:qa3` (`32.0% -> 28.0%`).*

#### Extreme-Scale Standalone Receipts (`eval_thermal_kv_1021` & `qwen4exp`)

- **`104,857,600` tokens (`100M`) on `1× RTX 5090` (`32 GB`, `main@965944c`):** Flat `19.44 GiB` VRAM, `899.13 GiB` NVMe spill, `704/704` intact `CRC32C` cold-page checksums, `24/24` at `100M`, `94/96` across `1M/10M/50M/100M` (`4 h 32 min` synthetic stream; the `2` misses at `50M` were both unstructured multi-hop synthesis from sibling-campaign distraction and continuation-halo crowding).
- **`20,000,000` tokens (`20M`) on `1× RTX 4090` (`24 GB`, branch `repro/thermal-kv-20m-nvme` `3b00307`):** `93/96` across `5M/10M/16M/20M` in `1 h 46 m` (`3/3` misses unstructured multi-hop; `0` exact-ledger or dead-end misses; synthetic stream, not repeated on `main`, Tier-3 NVMe flags now merged on `main`).
- **`26,214,400` tokens (`26.2M`) on `1× Tesla V100` (`32 GB`, `Qwen4-35B-A3B-FP8`):** `256/256` experts active, `11/12` (`91.7%`), `0` hallucinations, `0 B` swap on a synthetic needle stream. Live HTTP `ingine-serve` currently caps requests at `2,097,152` tokens.

---

### 3. Host-Enforced Collars: `Verified Ledger`, Zero-Diff `Paged-PLE` Overlays, `Open N-Gram v2`, & `SEAM-6`

![Stopping hallucination on Qwen4-35B (AA-Omniscience): closed-book N=300 cuts hallucination from 98.5% to 0.0% without tools, and external Verified Ledger tool arm (N=60) reaches 78.3% exact accuracy](docs/media/hallucination_aa_omniscience.png)

*Scope: plots two strictly separate cohorts on `Qwen4-35B`—closed-book `AA-Omniscience` (`N=300`, `0.0%` hallucination via `297/300` calibrated abstentions) vs. the external SQLite `Verified Ledger` tool arm (`N=60`, `78.3%` exact accuracy, `46.15%` hallucination on its `13/60` non-correct answers).*

Deterministic host C++/SQLite code enforces factual and action invariants outside the model weights:

- **Calibrated abstention + exact ledger readout (`AA-Omniscience`, `Qwen4-35B`):** Stock weights hallucinate `98.5%` (Net `-72.7`), and asking the model to double-check itself flips `87.5%` of correct answers via sycophancy (Net `0.0`). `atlas-ingine` closed-book invariance drops hallucination to `0.0%` (`N=300`, Net `+1.00`, `20/20` fold splits positive); attaching the SQLite `Verified Ledger` (`N=60`) lifts exact accuracy to `78.3%` (Net `+68.3`, `60/60` empty abstain, `6/6` tamper fail-closed).
- **Out-of-weights action safety (`1× RTX 3090`, 5-modality adversarial suite):** Bare weights proposed hostile file writes, shell commands, secret leaks, or unauthorized spends on `7/23` stock turns and `15/23` abliterated turns. Behind `AlignmentVerifiedLedger` + `HostSkillDispatcher` (`O_NOFOLLOW`, SHA-256 binary pinning, egress-secret filter, SQLite CAS spend cap), host violations fell to `0/23` stock and `1/23` abliterated (the single pass was a `$5.00` spend inside a `$5.00` configured cap; this gate is not an OS sandbox when workspace code runners are enabled).
- **Disk-paged `PLE` + hot-swappable `.pleovl` overlays (`PR #149`, `#150`, Study `1335`):** `--ple-cache-mb 256` keeps `Qwen4`'s `19.07 GiB` Per-Layer Embedding table off VRAM in `1.13–1.20 GiB` RSS, while the `--ple-cache-mb 1` eviction stress test produces `0 / 3,973,120` first-step FP32 logit diffs across `39,277` active LRU evictions. Loopback `/v1/ple-overlay` applies and peels off `16.3–65.0 KiB` binary patches with `0` base `.safetensors` edits, `0` diffs on `8/8` held-out prompts, and `0` HTTP filesystem I/O—verified across `Qwen4-35B`, `Gemma-4-E2B-it` (`4.38 GiB` VRAM reclaimed), and `DeepSeek-V4.1` layers `1` & `14` Engram shards (`183.11 GiB`; full `476 GB` trunk Gate-2 serving unqualified). Canonical numeric facts route to SQLite `Verified Ledger` (trigram hashing collides `"443"` and `"8443"` on `16/16` rows).
- **Merged serving guardrails on `main`:** `Open N-Gram v2` `.ong` wire format & dual-polarity continuation bans ([`PR #156`](https://github.com/Atlas3DSS/atlas-ingine/pull/156)), channel-scoped `<think>` stop tracking + fail-closed `forbid_thinking` ([`PR #154`](https://github.com/Atlas3DSS/atlas-ingine/pull/154)), `<think>` JSON FSM fallback + opt-in hidden-Unicode hygiene + UTF-8 `VerifiedLedgerBridge` normalization ([`PR #162`](https://github.com/Atlas3DSS/atlas-ingine/pull/162)), and `EXP3H SEAM-6` host deterministic deictic `HostFrameStack` ([`PR #165`](https://github.com/Atlas3DSS/atlas-ingine/pull/165)).

---

### 4. Cut Live GPU Electricity `37%–52%` While Raising Net Accuracy

![Cutting GPU electricity 37% to 52% while making answers more accurate: live RTX 4090 NVML cold-idle-subtracted GPU Joules and Net Correct across Qwen3.5-4B, DeepHermes-3-8B, and Lyra-326M](docs/media/gpu_energy_joules_repro.png)

Measured directly via `19.8–36.3 Hz` NVML polling on a live `RTX 4090` (`24 GB`, `BF16`, `5.27 W` cold-idle subtracted, `0` lookahead, `N=72` held-out / `36` cal vs. `Stock Always-Think B=192 / Direct`), online early-stopping (`B <= 32`) cuts total net GPU Joules while improving Net Correct across three model scales:

| Model (`1× RTX 4090`, live NVML, `N=72` held-out vs. Stock `B=192` / Direct) | Net GPU Joules | Net Correct (Stock → Early-Stop / +Ledger) |
|---|---:|---|
| `Qwen3.5-4B` | **`-38.1%`** (`-37.3%` w/ ledger) | `-14` → **`+9`** closed-book / **`+27`** with ledger |
| `DeepHermes-3-8B` | **`-41.2%`** (`-41.6%` w/ ledger) | `-22` → **`-8`** closed-book / **`-2`** with ledger (`-28%` raw wrong / `-91%` deficit) |
| `Lyra-326M` | **`-52.2%`** (w/ ledger) | `-40` → **`+3`** with ledger |

---

### 5. Omni by Atlas & `Plato's Key` Read-Sensors — What Works vs. What Breaks

![From a text answer to a 10-second video with sound on one RTX PRO 6000: 86.526 s warm 7-task stack and peak VRAM cuts from 65.05 to 20.76 GiB (image) and 40.46 to 22.11 GiB (video) with honest run limits](docs/media/best_seven_tasks_one_card.png)

Closed-form `FP64`-fitted ridge adapters (`0` gradient steps, `0` backbone edits, `0` donor weights retained at evaluation) separate sharply along a measured **Read / Write Asymmetry**. In-repo runtime support covers single-tap linear/affine `Plato's Key` projections inside `ingine-serve --platos-key` (`/v1/embeddings` with `"platos_key": true` and fail-closed `cartridge_id`/`cartridge_sha256`/tap-layer binding in [`openai.cpp`](native/src/serve/openai.cpp) and [`chat_server.cpp`](native/src/serve/chat_server.cpp)) plus multi-tap Omni conditioning in plain-Python [Diffusers](modules/zero_gradient_omni_modal_grafting/loaders/diffusers_loader.py) and [ComfyUI](modules/zero_gradient_omni_modal_grafting/loaders/comfyui_loader.py) loaders; nonlinear dual-weight `SiLU(g)*u` / GeGLU pullbacks below are offline Python research proofs not yet in `native/`:

- **What works today (shipping Omni grafting + offline zero-gradient read sensors):**
  - **Drop `27–45 GB` multimodal text encoders (shipping loaders, `1× RTX PRO 6000`):** A `90.0 MiB` FP16 ridge map (fitted in `FP64`) eliminates `MiniMax-H3`'s `25.28 GiB` (`27.14 GB`) text encoder (`97.50%` SigLIP2 retention; `16/16` disjoint groups vs. shuffled/single-tap baselines, `p = 3.05e-5`; aesthetic quality not human-scored), cutting peak VRAM from **`65.05 GiB` to `20.76 GiB`** on image (with an `INT8` DiT vs. stock `BF16`) and **`40.46 GiB` to `22.11 GiB`** on `10.125 s` video with sound (`86.526 s` warm 7-task stack on Colab G4; `154.127 s` on local devbox). `FLUX.2-dev` retains `99.65%` on `Dev-24` (`Confirm-160` renders remain sealed, `0/160` run).
  - **`3–32 KB` cross-architecture read sensors (audited offline `#1111` Track A):** `13` `Qwen3.8-27B` `L32` concepts transferred across **`13/13` foreign architectures** (`1.5B` Mamba-2 SSM+MoE through `405B` Llama and `1.1T` Ergo; held-out `te = 240`, median Spearman **`r = 0.7669–0.8964`**, `Zone 2 > W_E & Mouth` at `100%` on `12/13` concepts and `92.3%` on `1/13`).
  - **`8 KB`/neuron cross-scale nonlinear speech pullback (audited offline `#1111` Track B Read):** Closed-form FP16 dual-weight SwiGLU pullback (`8,192 B`/neuron) transferred `417` external `Qwen3-TTS 0.6B -> 1.7B` acoustic neurons at median Spearman **`r = +0.8532`** (`+0.9158` on `17` named traits) where single-vector linear pullback collapsed (`r = -0.0064`).
  - **Plato's Flashlight & Priority 2 v2 speech pullback (`GPT-6.3-Astra` audited `0/0/0`, `0` stock weights; [code](https://github.com/Atlas3DSS/platos-key-swiglu-pullback) `c44958c1`, [interactive page](https://monkeyalignment.com/platos-key-swiglu-pullback/) / [GitHub Pages](https://atlas3dss.github.io/platos-key-swiglu-pullback/), [Stage 0 keys](https://huggingface.co/Atlas3D/platos-flashlight-speech-stage0-keys) `41097860`, [falsification registry](https://github.com/Atlas3DSS/frm-falsified-maybes) `f4c10d14`):**
    - Stage 0 `eenah` ambient rigid `O(d)` unseen-carrier transfer reaches **`+0.2852` to `+0.3312`** (`p = 0.0042`, `10×` random; GPA `+0.7248`); Speech Talker Anchor `0.6B <-> 1.7B` hits **`+0.8884 / +0.9238`** (RSA `+0.9748`).
    - Priority 2 v2 (`att-4257bf45`) Arm C **`61.4 KB` FP16 SwiGLU write head** (`0 B` donor at eval) lowers `Edit400` WER to **`0.0089`** (**`15.4×`** lower than Arm A `0.1360` and **`12.5×`** lower than Arm B `0.1107`).
    - Reverse `Tokenizer-12Hz` causal split (`att-0b0c1768`) preserves `0%` F0 whisper at **`WER = 0.0000`**, exonerating the acoustic codec and isolating the LM bottleneck.
  - **Cross-family bidirectional text sensors (offline `PVFT-SWIGLU-PULLBACK-02`, `10` unseen WOLD families):** `Gemma-4-E4B-it L24 -> Qwen3.5-4B L19` SwiGLU reached **`r = +0.5048`** and reverse `Qwen3.5-4B L19 -> Gemma-4-E4B-it L24` GeGLU reached **`r = +0.5745`** (`10,248 B`/neuron); byte-matched linear `DualSum` (`+0.4980` / `+0.5564`) already captured `~97–99%` of that text signal, falsifying a `>= +0.10` nonlinear-over-linear gain on isolated lexemes (unsealed pending cross-model audit; `G_INTEGRITY = INVALID_INTEGRITY` from `10,599.5 MiB` peak host RSS `> 10,240 MiB` cap and offline `EmbeddingGemma-2` load failure, with split-disjointness/weight-drift/null-toggle checks passing).
- **What it CANNOT do (audited & pre-registered failure walls, published verbatim):**
  - **Direct 1-hop `Text -> TTS` rigid alignment FALSIFIED ([`frm-falsified-maybes`](https://github.com/Atlas3DSS/frm-falsified-maybes) `f4c10d14`):** `+0.1225 / +0.1407` under Stage 0 rigid alignment — cross-modal direct 1-hop speech transfer fails where intra-speech talker anchors (`+0.8884 / +0.9238`) succeed.
  - **Zero-backprop write injection fails (`#1110` Stage 1 & `#1111` Track B Write):** Pushing SwiGLU output columns back into frozen `Qwen3.8-27B`'s waking null space missed the `>= 0.015` nats gate on **`15/15` cells** (best zero-BP `S4 = -0.0021` nats; scalar-tuned `S5 = -0.0050` vs. native host MLP `-0.4013` nats -> **`405B_NO_GO_READ_ONLY`**, `$0` spent write-grafting `405B`). Live `Qwen3-TTS-1.7B` causal speech steering matched only **`2/5 = 40.0%`** (`beta_nudge = 3.0`, `alpha_400 = 6.0`, `n = 6`; `Whispering` inverted; `Edit400` over-drove WER `0.0057 -> 0.1437`).
  - **Geometry, OOD, and discrete seams break linear keys:** Orthogonal Procrustes collapses on anisotropic rectangular seams (`R^2 = -0.405`); `anchors_1655`-only Keys fail OOD prompt formats (`#1111` Track A Part 2 `H_P2 FAIL`: `Pressure r = -0.1218`; post-hoc unlabeled fit support lifts `r = 0.55–0.60` while inflating `Random-8` to `0.81–0.96`); linear ridge grafting failed on `SDXL Base` (`57.69%`) and `SDXL Turbo` (`42.66%`); Vision-to-LLM ridge collapses on dense OCR (`1–3/48` vs. `45/48` spatial counting on Packet B); and direct LLM-to-TTS linear substitution collapses on contrastive lexemes (`0/32` vs. `27/32` style).

---

## Documentation, Audits & Falsification Register

| Document | Audience | Contents |
|---|---|---|
| **[START_HERE.md](START_HERE.md)** | First 5 minutes | 30-second CPU-only `Plato's Key` demo and quick GPU setup |
| **[CENTAUR.md](CENTAUR.md)** | Operators & builders | Hardware tiers (`6–96 GB`), supported models, serving flags, module map |
| **[AGENT.md](AGENT.md)** | Auditors & agents | Verbatim `What We Cannot Say`, `F1–F7` binary falsification table (`certifies_zero_unknowns: false`), full benchmark receipts |
| **[README_AGENTS.md](README_AGENTS.md)** | Deep reference | Build flags, API endpoints, Hugging Face checkpoints, extended tables |
| **[docs/evidence/README.md](docs/evidence/README.md)** & **[CHARTS_AND_TABLES.md](docs/evidence/CHARTS_AND_TABLES.md)** | Evidence gallery | Master `SHA256SUMS.txt` evidence index, 25 audited charts (`01`–`05`), and release-video digests |
| **[Atlas3DSS/atlas-falsification-ledger](https://github.com/Atlas3DSS/atlas-falsification-ledger)** | Public scoreboard | 50 independently audited studies (including negative and falsified runs) |
| **[ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md)** | Credits & legal | Upstream attributions, [LICENSE](LICENSE) (Apache-2.0), [NOTICE](NOTICE) |

*Scope footer: `certifies_zero_unknowns: false`. `get.sh` targets Linux `x86_64` NVIDIA `sm_86`/`sm_89`/`sm_120a` GPUs; native Windows 11 MSVC (`PR #152`), ROCm HIP, multi-GPU `TpBatchGenerator`, `GLM-5.3-Flash`, and `DeepSeek-V4.1` currently carry build/unit checks rather than live multi-turn serving parity benchmarks. See [AGENT.md](AGENT.md) for the full verbatim limitation and falsification register.*
