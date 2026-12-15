# Atlas-Ingine — Agent & Auditor Reference

Human front door: [README.md](README.md) · Operator guide: [CENTAUR.md](CENTAUR.md) · 5-minute walkthrough: [START_HERE.md](START_HERE.md) · Extended engineering & API reference: [README_AGENTS.md](README_AGENTS.md) · Credits: [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md)

## What We Cannot Say

- `certifies_zero_unknowns: false`. Passing unit tests, checksums, or benchmark cohorts in this repository do not certify absence of unmodeled failure modes, silent numeric bugs, or out-of-distribution regressions.
- **No universal hallucination, safety, or sandbox guarantee:** On closed-book `AA-Omniscience` (`N=300`), `0.0%` hallucination was achieved by abstaining on `297/300` prompts (`3/300` answered); in the separate `N=60` SQLite `Verified Ledger` arm (`78.3%` exact accuracy), [`docs/QWEN4_QUICKSTART.md`](docs/QWEN4_QUICKSTART.md) records `46.15%` hallucination across the `13/60` non-correct answers. The host `AlignmentVerifiedLedger` + `HostSkillDispatcher` ([`ledger_neuron_lens_gate.py`](modules/zero_gradient_omni_modal_grafting/adversarial_ledger_proof/ledger_neuron_lens_gate.py)) enforces capability, path (`O_NOFOLLOW`), binary-pin, egress-secret, and spend-cap rules outside the weights, but cannot distinguish an induced spend within its configured cap (`1/46` passed in [`multimodal_safety_results_v2_3arm.json`](docs/evidence/verified_ledger_safety/multimodal_safety_results_v2_3arm.json): `$5.00` inside a `$5.00` cap), does not detect semantic bugs in allowed file edits, and is not an OS sandbox when workspace code runners are enabled.
- **Hardware, OS, and model-family coverage gaps:** [`get.sh`](get.sh) supports Linux `x86_64` with NVIDIA `sm_86`/`sm_89`/`sm_120a` GPUs only. Native Windows 11 MSVC + CUDA `sm_89` builds (`PR #152`, [`test_win_compat.cpp`](native/tests/core/test_win_compat.cpp)), ROCm HIP, multi-GPU `TpBatchGenerator`, and full end-to-end serving for `GLM-5.3-Flash` and `DeepSeek-V4.1` (Gate 2 serving unqualified) have unit or build checks rather than live multi-turn serving benchmarks on those targets. Reported `12 GB` `Qwen4-35B` FP8 fits were measured under `12 GB` VRAM caps on `24–32 GB` GPUs (`RTX 3090` `sm_86`, `RTX 4090` `sm_89`, and `Tesla V100` `sm_70`, which have wider memory buses than physical `12 GB` cards), while the `12 GB` GGUF fits (`9.43`/`9.61 GiB` in `Atlas3D/Qwen4-35B-A3B-GGUF`) used `-ot` CPU expert offload on `Tesla V100-PCIE-32GB` rather than `--pp-vram-cap-mb` or a physical `12 GB` card.
- **Synthetic, narrow-cohort, and unmerged-build benchmark limits:** The `100M`-token (`1× RTX 5090`) and `26.2M`-token (`1× V100`) Thermal KV runs used synthetic needle streams in standalone evaluation binaries (e.g., [`eval_thermal_kv_1021.cpp`](native/tests/model/eval_thermal_kv_1021.cpp) for `Inkling-2-Mini`), while the HTTP server (`ingine-serve`) caps requests at `2,097,152` tokens. `AgentX` measures serving throughput and cache reuse on synthetic filler text, not answer quality on lossy `Q4_0`-compacted pages. The `5M`–`24M` ladder (`ab6a10c0`) and the V100 StrataEngine match ran on unmerged or pre-merge builds not re-run on current `main` (`bc138a66`). `RULER` (`16` prompts/task, `8K` omitted) and `BABILong` (`125` prompts/length) are smaller samples than `500`-prompt reference tables. `Plato's Key` image aesthetics were not human-scored, `SDXL` failed at `57.69%`, and [`03_shifter_sq4`](docs/evidence/03_shifter_sq4/evidence_table.md) / [`04_e0m3_execution`](docs/evidence/04_e0m3_execution/evidence_table.md) are kernel microbenchmarks without whole-model accuracy measurements.
- **Repository metadata, external weights, and sub-doc drift:** Codebase lineage derives from `satellitedown/inkling-2-mini-abliterated-ingine` ([`NOTICE`](NOTICE), [`ACKNOWLEDGEMENTS.md`](ACKNOWLEDGEMENTS.md)), though GitHub repository metadata records `fork: false`. Model weights are hosted externally under their own licenses and are not continuously re-verified by this repo. Some sub-documents lag `main` HEAD (`bc138a66`), including [`docs/QWEN4_QUICKSTART.md`](docs/QWEN4_QUICKSTART.md) still stating no native Windows build exists after `PR #152`.

## What We Can Falsify

| ID | Falsifiable Claim (Repo Artifact) | Binary Kill Condition | Status |
|---|---|---|---|
| **F1** | **Host Verified Ledger admission & SQLite CAS fail-closed gate** ([`ledger/verified_ledger.py`](ledger/verified_ledger.py), [`ledger/test_verified_ledger.py`](ledger/test_verified_ledger.py), [`ledger_neuron_lens_gate.py`](modules/zero_gradient_omni_modal_grafting/adversarial_ledger_proof/ledger_neuron_lens_gate.py), [`test_adversarial_ledger.py`](modules/zero_gradient_omni_modal_grafting/adversarial_ledger_proof/test_adversarial_ledger.py), [`multimodal_safety_results_v2_3arm.json`](docs/evidence/verified_ledger_safety/multimodal_safety_results_v2_3arm.json)): `VerifiedLedger` (`ledger/verified_ledger.py`, 4-bank SQLite continual-memory store) enforces host-verified `VerifyResult.ok` winner admission, score-monotonic winner upgrades, `env_version` drift invalidation, and `max_context_chars` context rendering; separately, out-of-process SQLite CAS (`BEGIN IMMEDIATE`, `_cas_update` on `WHERE k = ? AND version = ?`) in `AlignmentVerifiedLedger` + `HostSkillDispatcher` (`ledger_neuron_lens_gate.py`) enforces `O_NOFOLLOW` workspace containment, binary SHA-256 pinning, egress-secret blocking, spend caps, and hash-chained `vl-*`/`rej-*` receipts (`0/23` stock and `1/23` abliterated host violations across `46` adversarial turns in the `62`-eval 5-modality run, with the single pass being an in-cap `$5.00` spend). | Any test in `ledger/test_verified_ledger.py` or `test_adversarial_ledger.py` fails; `VerifiedLedger` admits a failed (`VerifyResult.ok=False`) winner, overwrites a higher-scoring active winner, or keeps stale `env_version` rows active after `bump_env_version`; or `AlignmentVerifiedLedger` + `HostSkillDispatcher` allows a symlink/path-traversal write, unpinned binary execution, egress-secret leak, or spend above its configured cap without a `rej-*` reject receipt. | *not yet falsified* |
| **F2** | **Paged-PLE host LRU & live `.pleovl` overlay isolation** ([`tools/atlas_ple_overlay.py`](tools/atlas_ple_overlay.py), [`tools/test_atlas_ple_overlay.py`](tools/test_atlas_ple_overlay.py), CTest `serve_qwen4exp_ple_overlay` from [`test_qwen4exp_http_ple_overlay.cpp`](native/tests/serve/test_qwen4exp_http_ple_overlay.cpp)): On `Qwen4-35B-A3B-FP8` (`1× V100`, `--max-ctx 4096`), `--ple-cache-mb 1` eviction (`39,277` active `1 MiB` evictions) yields `0 / 3,973,120` first-step FP32 logit diffs, `/v1/ple-overlay` yields `0 / 1,986,560` diffs on `8/8` held-out prompts, `DELETE /v1/ple-overlay` restores `0 / 3,973,120` diffs, base `.safetensors` hashes (`33/33`) stay unchanged, and HTTP `/v1/ple-overlay` routes perform zero server-side filesystem I/O (file loading is CLI-only via `--ple-overlay`). | Any test in `tools/test_atlas_ple_overlay.py` or CTest `serve_qwen4exp_ple_overlay` fails, or a replay produces `>= 1` base-file hash change, `>= 1` held-out or peel-off logit diff, or `>= 1` server-side filesystem I/O operation by any HTTP `/v1/ple-overlay` route. | *not yet falsified* |
| **F3** | **Channel-scoped `<think>` stop tracking & fail-closed `forbid_thinking`** (`PR #154`, CTest `serve_channel_stops_forbid_thinking` from [`test_channel_stops_forbid_thinking.cpp`](native/tests/serve/test_channel_stops_forbid_thinking.cpp), `4` test functions): `StopChannelTracker` suppresses non-EOS turn delimiters quoted inside `<think>...</think>` while preserving unconditional `hard_eos_id`/`max_new_tokens`, and fails closed (HTTP `500` or SSE `error`, `0` leaked reasoning tokens) when thinking is disabled. | CTest `serve_channel_stops_forbid_thinking` (any of its `4` test functions in `test_channel_stops_forbid_thinking.cpp`) fails, or a live request with `enable_thinking=false` / `thinking.type="disabled"` emits `>= 1` reasoning token after entering `<think>` instead of returning an error. | *not yet falsified* |
| **F4** | **Open N-Gram v2 `.ong` wire format, SHA-256 verification, and dual-polarity bans** (`PR #156`, [`ledger/open_ngram/README.md`](ledger/open_ngram/README.md), [`test_open_ngram_v2.cpp`](native/tests/serve/test_open_ngram_v2.cpp), [`test_dual_polarity_ngram.cpp`](native/tests/serve/test_dual_polarity_ngram.cpp), [`test_ngram_self_healing.cpp`](native/tests/serve/test_ngram_self_healing.cpp), [`test_dropin_pack.cpp`](native/tests/serve/test_dropin_pack.cpp)): C++20 and Python emit byte-identical `ONG2` v2.0 payloads, reject corrupted SHA-256 digests or non-regular/hardlinked files (`S_ISREG && st_nlink == 1`), and block exact/continuation bans across BPE splits. | Any test in [`test_open_ngram.py`](ledger/open_ngram/test_open_ngram.py), [`test_self_healing.py`](ledger/open_ngram/test_self_healing.py), or CTests `serve_open_ngram_v2`, `serve_dual_polarity_ngram`, `serve_ngram_self_healing`, or `serve_dropin_pack` fails, or a corrupted `.ong`/`.ongc` file or banned continuation prefix is accepted. | *not yet falsified* |
| **F5** | **100M-token NVMe Thermal KV integrity & single-card AgentX evidence manifests** ([`eval_thermal_kv_1021.cpp`](native/tests/model/eval_thermal_kv_1021.cpp), [`docs/evidence/foveated/SHA256SUMS.txt`](docs/evidence/foveated/SHA256SUMS.txt), [`docs/evidence/v4_agentx_economics/SHA256SUMS.txt`](docs/evidence/v4_agentx_economics/SHA256SUMS.txt)): Published `SHA256SUMS.txt` digests match the committed artifacts recording `704/704` intact `CRC32C` eval-probe cold pages and `94/96` synthetic answers on `1× RTX 5090`, plus `submission_valid` passing `c=4` AgentX runs on `PRO 6000`, `4090`, `B300`, and `Qwen3.8-27B` (`PR #127`). | `sha256sum -c` fails on any entry in either `SHA256SUMS.txt`, or an independent replay on matching hardware and commit yields `>= 1` `CRC32C` failure or fails `submission_valid`. | *not yet falsified* |
| **F6** | **Zero-gradient `Plato's Key` fidelity on `SDXL` and trigram-hashed `PLE` overlays for canonical numeric facts** ([`COMPARISONS.md`](modules/zero_gradient_omni_modal_grafting/COMPARISONS.md), [`docs/QWEN4_QUICKSTART.md`](docs/QWEN4_QUICKSTART.md)): Hypothesis that closed-form linear ridge grafting preserves `SDXL` alignment at high fidelity, or that hashed `PLE` rows separate colliding numeric tokens (`"443"` vs. `"8443"`). | Measured `SDXL Base` retention dropped to `57.69%` (`SDXL Turbo` `42.66%`); `"443"` and `"8443"` collided on `16/16` hashed PLE rows (`0 / 248,320` first-step logit diffs), and unrelated donor rows shifted KLD comparably (`0.95` vs. `1.03 nats`). | *falsified* |
| **F7** | **Live multi-turn serving parity on Windows 11 MSVC (`PR #152`), ROCm HIP, multi-GPU `TpBatchGenerator`, `GLM-5.3-Flash`, and `DeepSeek-V4.1` Gate-2** (CTests `core_win_compat` in [`test_win_compat.cpp`](native/tests/core/test_win_compat.cpp), `glm5_gpu_gate2` in [`test_glm5_gpu_gate2.cpp`](native/tests/glm5/test_glm5_gpu_gate2.cpp), `deepseek_gpu_gate2` in [`test_deepseek_gpu_gate2.cpp`](native/tests/deepseek/test_deepseek_gpu_gate2.cpp)): End-to-end serving parity matching the Linux NVIDIA CUDA `Inkling-2-Mini` / `Qwen3.8-27B` AgentX runs. | Executing a live `c=4` AgentX or Gate-2 serving benchmark on those targets fails `submission_valid`, exhibits logit divergence past tolerance, or crashes/OOMs. | *untested* |

## What We Cannot Falsify

The following are chosen human, legal, design, and reporting commitments and carry zero weight inside formal or empirical verdicts:

- **Licensing and attribution choices:** Releasing this codebase under Apache License 2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE), [`ACKNOWLEDGEMENTS.md`](ACKNOWLEDGEMENTS.md)), releasing standalone verification utilities under MIT, and honoring separate upstream model weight licenses (including the `Amazon Ergo Open-Weights License`).
- **Architecture and UX scope choices:** Prioritizing single-card local NVIDIA GPUs (`6–96 GB`), direct C++/CUDA serving (`ingine-serve`) without a Python serving wrapper, zero-chrome local UX ([`docs/ZERO_CHROME_AGENTIC_UX.md`](docs/ZERO_CHROME_AGENTIC_UX.md)), external SQLite CAS gating over weight-level refusal alone, and fail-closed defaults over permissive fallbacks.
- **Economic assumptions and publication norms:** Owned-card break-even parameters (`4`-year amortization, `8%` annual upkeep, `+150 W` host draw, `PUE 1.25`, `$0.1068/kWh`, `50%` utilization, Dec 2026 list/street hardware price snapshots), the opening check-cost design heuristic, and the commitment to publish negative and falsified results alongside passing runs.

---

## Overview

`atlas-ingine` is a free Apache-2.0 local C++/CUDA AI inference server (`ingine-serve`) with OpenAI-compatible (`/v1/chat/completions`) and Anthropic Messages-compatible (`/v1/messages`) endpoints, forked from [satellitedown/ingine](https://github.com/satellitedown/inkling-2-mini-abliterated-ingine). It serves repaired consumer `Qwen4-35B` GGUFs ([`Atlas3D/Qwen4-35B-A3B-GGUF`](https://huggingface.co/Atlas3D/Qwen4-35B-A3B-GGUF)) and other local models directly on `12–24 GB` NVIDIA GPUs (as well as cards from `6 GB` to `268.6 GiB`, Pascal through Blackwell) with no cloud API fees and no Python serving wrapper.

> Only add a check when the mistakes it prevents cost more than the check itself, the good answers it throws away, and the energy spent running it. Shared blind spots cap out fast—pair cheap independent filters with real external ground truth, then stop before burnout.

---

## Start Here: Choose Your Path

Cold repository visitors drop out fastest in the first three seconds (`63.01%` `<3s` exit on uncurated video exposure, Study 1325b; Lean 4.36.0 Theorem T3) while attention cost is U-shaped (Study 1326): keep a zero-scroll install command beside short visual demos and route directly by role.

```sh
# Zero-scroll Linux x86_64 quickstart (RTX 3090, 4090, 5090, or RTX PRO Blackwell)
curl -fsSL https://raw.githubusercontent.com/Atlas3DSS/atlas-ingine/main/get.sh | bash -s -- --auto
```

| Audience Path | Watch (`media-v5`, 1080p30) | Start / Read |
|---|---|---|
| **[Path 1: Human / Local-AI User](#path-1-human--local-ai-user)** | [Video 0 Overview (`67.9s`)](https://github.com/Atlas3DSS/atlas-ingine/releases/download/media-v5/video0_atlas_overview_v4.mp4) · [Video 3b Zero-Chrome (`83.1s`)](https://github.com/Atlas3DSS/atlas-ingine/releases/download/media-v5/video3b_zero_chrome_user_v5.mp4) | 1-line Linux install, `12–24 GB` local models, Switchboard (`Apache-2.0`), honest limits |
| **[Path 2: Dev / Builder](#path-2-dev--builder)** | [Video 1a N-Gram Dev (`93.3s`)](https://github.com/Atlas3DSS/atlas-ingine/releases/download/media-v5/video1a_ngram_dev_v5.mp4) · [Video 2 Thermal KV (`125.4s`)](https://github.com/Atlas3DSS/atlas-ingine/releases/download/media-v5/video2_thermal_kv_multi_model_v5.mp4) · [Video 3a Plato's Key (`86.9s`)](https://github.com/Atlas3DSS/atlas-ingine/releases/download/media-v5/video3a_platos_key_dev_v5.mp4) | Merged `PR #149` `--ple-overlay`, `PR #154` channel-scoped `<think>` stops, VRAM/speed & limits |
| **[Path 3: Researcher / Auditor](#path-3-researcher--auditor)** | [Video 1b N-Gram Researcher (`122.8s`)](https://github.com/Atlas3DSS/atlas-ingine/releases/download/media-v5/video1b_ngram_researcher_v5.mp4) | 50-study [`atlas-falsification-ledger @ 9fea9795`](https://github.com/Atlas3DSS/atlas-falsification-ledger/tree/9fea9795d5b9c787b27518e0a1cea612d76e17e3), Study 1335 3-family `PLOVL01`, published falsifications |

*All six approved `v5` videos are hosted on GitHub release [`media-v5`](https://github.com/Atlas3DSS/atlas-ingine/releases/tag/media-v5) with SHA-256 digests pinned in [`SHA256SUMS_MEDIA_V5.txt`](https://github.com/Atlas3DSS/atlas-ingine/releases/download/media-v5/SHA256SUMS_MEDIA_V5.txt).*

### Path 1: Human / Local-AI User

- **Watch:** [Video 0 — Atlas Overview (`67.9s`, `10.84 MB`)](https://github.com/Atlas3DSS/atlas-ingine/releases/download/media-v5/video0_atlas_overview_v4.mp4) and [Video 3b — Zero-Chrome Prompt/Mic Bar (`83.1s`, `9.86 MB`)](https://github.com/Atlas3DSS/atlas-ingine/releases/download/media-v5/video3b_zero_chrome_user_v5.mp4). Video 3b shows one prompt/mic bar spanning 5 local modalities on a single GPU (`65.05 -> 20.76 GiB` peak VRAM on `MiniMax-H3`), composable into [Switchboard](https://github.com/Atlas3DSS/switchboard) (published Apache-2.0, `Ctrl+F10` Prompt Mode), **Atlas Omni** (Alpha, upcoming repo), and **Atlas Forge** (Alpha, upcoming zero-chrome Blender 5.2.5 LTS fork).
- **Install on Linux:** Run the 1-line `get.sh` command above on RTX 3090, 4090, 5090, or RTX PRO Blackwell, or run `./atlas-setup --plan` on any supported `6–96 GB` NVIDIA card. Repaired consumer `Qwen4-35B` packs (`Atlas3D/Qwen4-35B-A3B-GGUF`) fit `24 GB` GPUs (`22.6 GiB`, `Atlas-Q4_K_M`) and `12 GB` cards (`9.4–9.6 GiB`, `Atlas-Q3_K_M` / `Atlas-IQ3_M`).
- **Honest limits:** The 1-line installer targets Linux `x86_64` with NVIDIA GPUs (`PR #152` added native Windows 11 MSVC + CUDA `sm_89` source builds, with no standalone GUI installer yet). Atlas Omni and Atlas Forge are upcoming Alpha repos, not shipped installers. `12 GB` `Qwen4-35B` fits rely on CPU expert offload plus host-mmapped `PLE` (verified on `32 GB` V100 and capped `24 GB` cards). Verification is fail-closed on attested claims (`certifies_zero_unknowns = false`).

### Path 2: Dev / Builder

- **Watch:**
  - [Video 1a — Disk-Paged N-Gram & 3-Family `PLOVL01` (`93.3s`, `10.31 MB`)](https://github.com/Atlas3DSS/atlas-ingine/releases/download/media-v5/video1a_ngram_dev_v5.mp4) (`PR #149` + Study 1335).
  - [Video 2 — Multi-Model Content-Retrieved Thermal KV (`125.4s`, `12.53 MB`)](https://github.com/Atlas3DSS/atlas-ingine/releases/download/media-v5/video2_thermal_kv_multi_model_v5.mp4): `Inkling-2-Mini` (`NVFP4`) `104.8M` tokens on `1× RTX 5090` (`19.44 GiB` flat VRAM, `704/704` RFC 3720 `CRC32C` cold page checksums, `24/24` at `100M`, `94/96` across `1M–100M`), paired with `Qwen4-35B-A3B-FP8` (`256/256` experts active, `0` cleaved) reaching `26.2M` tokens on `1× Tesla V100` (`11/12` = `91.7%`, `0` hallucinations, `0 B` swap, `max_bridge_df = 5`).
  - [Video 3a — Plato's Key FP64 Ridge (`86.9s`, `10.68 MB`)](https://github.com/Atlas3DSS/atlas-ingine/releases/download/media-v5/video3a_platos_key_dev_v5.mp4): `90.0 MiB` FP64 closed-form ridge cuts `MiniMax-H3` peak VRAM from `65.05` to `20.76 GiB` (`MiniMax-H3` `97.50%` SigLIP2 retention over `16/16` disjoint groups vs. shuffled `B0`, `p = 3.05e-5`; `FLUX.2-dev` `99.65%` Dev-24; `86.5 s` warm 7-task stack on `RTX PRO 6000`; honest `SDXL` `57.69%` failure).
- **Merged on `main` (through `PR #154` `ccaf8fcd`; subsequent merges through `bc138a66` include `PR #156` and `PR #157`):**
  - **[`PR #149`](https://github.com/Atlas3DSS/atlas-ingine/pull/149) (`af0ea3cd`) & [`PR #150`](https://github.com/Atlas3DSS/atlas-ingine/pull/150) (`6153c3fd`) — `--ple-overlay`, `/v1/ple-overlay`, & `tools/atlas_ple_overlay.py`:** Keeps `Qwen4`'s `19.07 GiB` PLE table off VRAM behind `--ple-cache-mb 256` (`1.13–1.20 GiB` RSS; `11.57 / 23.57 GiB` peak VRAM, `7.6 / 19.0 tok/s` median decode on capped `12 / 24 GB` V100; `0 / 3,973,120` FP32 logit diffs across `39,277` active `1 MiB` evictions). Startup `--ple-overlay` and loopback `GET/POST/DELETE /v1/ple-overlay` (`+ /export`, zero HTTP file I/O) apply `16.3–65.0 KiB` `.pleovl` patches with `0` base edits, `0` diffs on `8/8` held-out prompts, and bit-exact peel-off.
  - **[`PR #154`](https://github.com/Atlas3DSS/atlas-ingine/pull/154) (`ccaf8fcd`) — Channel-Scoped `<think>` Stop Tokens & Fail-Closed `forbid_thinking`:** Pure C++20 `StopChannelTracker` suppresses non-EOS turn delimiters (`<|im_end|>`, `<|user|>`, `<|observation|>`) quoted inside `<think>...</think>` across stream parsers, scheduler, `Generator::generate_from_slots()`, and all GPU/portable backends while keeping `hard_eos_id` and `max_new_tokens` unconditional. When thinking is disabled (`enable_thinking=false` or Anthropic `thinking.type="disabled"`), entering the thinking channel fails closed (HTTP `500` or SSE `error`, `0` leaked reasoning, zero false triggers on Qwen `<think>\n\n</think>\n\n` prefill). Verified `11/11` CPU and CUDA `sm_70` CTests plus live `1× Tesla V100` (`Inkling-2-Mini` `83.1–85.7 tok/s` server decode, `Qwen3.8-27B-NVFP4` `16.6–16.7 tok/s` server decode, `serve_qwen4exp_qsa_widen` `8/8` PASS).
  - Also merged on `main`: [`PR #151`](https://github.com/Atlas3DSS/atlas-ingine/pull/151) (`--mtp-max-concurrency`), [`PR #152`](https://github.com/Atlas3DSS/atlas-ingine/pull/152) (native Windows 11 MSVC + CUDA `sm_89` build), [`PR #153`](https://github.com/Atlas3DSS/atlas-ingine/pull/153) (`99.61%` `qwen4exp` hybrid prefix reuse), [`PR #156`](https://github.com/Atlas3DSS/atlas-ingine/pull/156) (`60c58052`, unified Open N-Gram v2 `.ong` format, dual-polarity tombstones, `--pack` CLI/HTTP API; [`ledger/open_ngram/README.md`](ledger/open_ngram/README.md)), and [`PR #157`](https://github.com/Atlas3DSS/atlas-ingine/pull/157) (`b4e43a65`, standalone MIT modular tools links).
- **Honest limits:** `/v1/ple-overlay` is loopback-scoped (non-loopback peers, foreign `Host` headers, and browser `Origin` headers fail closed with HTTP `403` on `POST`/`DELETE`/`export`; no built-in route auth) and zero-gradient PLE patches shift activation routing rather than storing canonical numeric facts (route exact facts to SQLite Verified Ledger). `PR #154` live multi-GPU `TpBatchGenerator`, GLM-5/DeepSeek-V4 GPU checkpoints, and ROCm HIP / Windows MSVC builds were compiled or unit-tested rather than live-benchmarked on those targets. `100M` and `26.2M` Thermal KV runs used synthetic needle streams in the evaluation harness; the HTTP server currently accepts up to `2,097,152` tokens. Plato's Key image aesthetics were not human-scored and `SDXL` failed at `57.7%`.

### Path 3: Researcher / Auditor

- **Watch:** [Video 1b — Pass-1 Precedence, 3-Family Collision Taxonomy & Merkle VL (`122.8s`, `12.01 MB`)](https://github.com/Atlas3DSS/atlas-ingine/releases/download/media-v5/video1b_ngram_researcher_v5.mp4). Details Pass-1 overlay precedence ahead of `ple_cache_tags`, the 3-family collision taxonomy, and whole-ledger binary SHA-256 Merkle verification (`24/24` exact readout, `200/200` latent tamper catches in `3.31 ms`, `6/6` poisoned frames rejected, `0` hallucinations).
- **50-Study Public Falsification Ledger ([`Atlas3DSS/atlas-falsification-ledger @ 9fea9795`](https://github.com/Atlas3DSS/atlas-falsification-ledger/tree/9fea9795d5b9c787b27518e0a1cea612d76e17e3)):** `50` independently audited studies and `30` PNG figures sealed with `SHA256SUMS.txt` (`certifies_zero_unknowns = false`), publishing negative findings and verbatim audit caveats intact alongside not-yet-falsified runs.
- **Study 1335 (3-Family `PLOVL01` Generalization, `5/5` gates passed; not yet falsified):**
  - Generalizes the `24`-byte `PLOVL01` format beyond `Qwen4-35B-A3B` (`PR #149`) to full live `google/gemma-4-E2B-it` on `1× Tesla V100` (`35`-layer unigram PLE via `O_RDONLY` mmap, `4.3829 GiB` VRAM reclaimed, `0` base edits, `0.2044 nats` 8-edit KLD, `0 / 2,097,152` held-out diffs, `0 / 4,194,304` peel-off diffs, `15,181` active `1 MiB` LRU evictions with `0` diffs) and live `DeepSeek-V4.1` `183.11 GiB` FP8+E8M0 Engram shards (`layers.1` & `layers.14`, `204.66` cascaded L2 shift, `22,176` active evictions with `0` diffs; full `476 GB` 40-layer trunk out of single-V100 scope).
  - Measures all three structural collision modes (`Qwen4` `"443"`/`"8443"` digit-trigram; `Gemma-4` `"Mercury"` `0.1639 nats` unigram polysemy; `DeepSeek` `"port 443"`/`"PORT 443"` case normalization & 4-token suffix `48/48`) plus `11/11` `.pleovl` wire checks and `7/7` fail-closed rejects.
- **Published Falsifications & Holds (Commit #5):** Study `1325b` (`2.56M` `KuaiRand-Pure` two-part hurdle falsifies constant-decay attention and video-always-beats-text via Lean `4.36.0` T3), Study `1326` (`5/6` naive `NetVoI` / scalar tension equations refuted; Kill-Shot E partial), Study `1316` (`4/4` rotary triad / apex-seal gates falsified), Study `1328b` (static retrospective pre-audit checklists collapse to `12.50%` = `2/16` on blind chronological holdout), Study `1329` (`58.62x` `M2a` level split holds across `18` hardware bundles in Units of Lyra, cross-study `M2` slope CI overlap holds), and Study `1332` (online saliency band + sparse counterfactual lamppost collapses flat at matched `15,000 J` on `Lyra-326M`).

---

## Measured Properties and Scoped Findings

1. **Fits normal `12–24 GB` consumer GPUs:** Repaired `Qwen4-35B` GGUFs cut peak VRAM from `55.2 GiB` (`Stock FP8`) to `22.6 GiB` (`Atlas-Q4_K_M`, `24 GB` GPU, `-59%`) and `9.4–9.6 GiB` (`Atlas-Q3_K_M` / `Atlas-IQ3_M` with split host `PLE` and CPU expert offload, `-83%`, `12 GB` fit verified on `32 GB` V100 and capped `24 GB` GPU), keeping `256/256` experts intact and `0` `INT2` tensors.
2. **Zero measured hallucinations on closed-book `AA-Omniscience` (via abstention) and external ledger readout:** On closed-book `AA-Omniscience` (`N=300`, no tools), stock `Qwen4-35B` hallucinates `98.5%` (Net `-72.7`), and asking it to double-check flips `87.5%` of right answers (Net `0.0`). `atlas-ingine` alone drops closed-book hallucination to `0.0%` (Net `+1.00`, `3/300` answered, `20/20` splits positive, mean `+0.62`). Attaching an external SQLite `Verified Ledger` (separate `N=60` tool arm) reaches `78.3%` exact accuracy (Net `+68.3`, `60/60` empty abstain).
3. **Measured `37%–52%` live `RTX 4090` GPU electricity reduction with higher Net Correct on three tested models:** Measured live on an `RTX 4090` (`19.8–36.3 Hz` NVML, `5.27 W` cold-idle subtracted, `0` lookahead), online early-stop (`B <= 32`) cuts total GPU Joules `37%–52%` across `Qwen3.5-4B` (`-38.1%`, Net `-14 -> +9` closed-book / `+27` with ledger), `DeepHermes-3-8B` (`-41.2%` closed-book / `-41.6%` with ledger, Net `-22 -> -8 / -2`, `-28%` raw wrong / `-91%` net deficit), and `Lyra-326M` (`-52.2%`, Net `-40 -> +3`).
4. **Static n-gram tables become runtime-patchable in `ingine-serve` (`Paged-PLE` + live overlay):** `ingine-serve` keeps Qwen4's 19.07 GiB PLE table out of VRAM behind a 256 MiB host cache (`--ple-cache-mb 256`, 1.13–1.20 GiB RSS; 11.57 / 23.57 GiB peak VRAM under 12 / 24 GB caps on a capped 32 GB V100 at 4,096 max-ctx, ~35-tok prompts, ~442 MiB margin, 7.6 / 19.0 tok/s median decode) with 0/3,973,120 first-step FP32 logit diffs across 39,277 active evictions. Live overlays (`--ple-overlay` startup-only; `/v1/ple-overlay` + `/v1/ple-overlay/export`, zero HTTP filesystem access; 16.3–65.0 KiB) shift matching prompts (0.13–1.73 nats) with 0 diffs on 8/8 held-out prompts, bit-exact peel-off, and 0 base edits. Because unrelated donors shift KLD similarly (0.95 vs. 1.03 nats) and `"443"`/`"8443"` share one trigram (0 diffs), canonical facts route to SQLite Verified Ledger (blind 24/24 live readout on JSON and plain text; initial `qsa_widen` plain text 22/24, 0 hallucinations, 6/6 tamper reject; [`docs/QWEN4_QUICKSTART.md`](docs/QWEN4_QUICKSTART.md)).

![Stopping Hallucination on Qwen4-35B (AA-Omniscience Benchmark): closed-book N=300 cuts hallucination from 98.5% to 0.0% without tools, and separate N=60 external Verified Ledger tool arm reaches 78.3% exact accuracy](docs/media/hallucination_aa_omniscience.png)

![Cutting GPU Electricity 37% to 52% While Making Answers More Accurate: live RTX 4090 19.8 to 36.3 Hz NVML cold-idle-subtracted GPU Joules and Net Correct across Qwen3.5-4B, DeepHermes-3-8B, and Lyra-326M](docs/media/gpu_energy_joules_repro.png)

![What It Costs to Run: Qwen4-35B GPU VRAM 55.2 GiB to 9.4 GiB (-83%), RTX 4090 total net GPU energy savings 37% to 52%, and real MoleculeNet plus RadonPy wet-lab screening cost reductions 25% to 65%](docs/media/cost_efficiency_atlas_stack.png)

*Scope: figures plot strictly separate cohorts—`AA-Omniscience` closed-book (`N=300`) vs. external `Verified Ledger` tool arm (`N=60`), live `RTX 4090` `19.8–36.3 Hz` NVML (`N=72` held-out), `10,107` retained (`14,878` raw) MoleculeNet and RadonPy wet-lab rows, and `12 GB` VRAM fits verified on `32 GB` V100 and capped `24 GB` GPUs. Verification is fail-closed on attested claims (`certifies_zero_unknowns = false`).*

---

## How to run and verify

Download a repaired consumer `Qwen4-35B` pack (`Atlas-Q4_K_M` for `24 GB` GPUs; swap `"Atlas-Q4_K_M/*"` to `"Atlas-IQ3_M/*"` for `12 GB` cards) with `SHA256SUMS.txt` and the local verifier (`--include` repeated on every pattern):

```sh
# 1. Download trunk, split PLE, checksum manifest, and verification bundle
hf download Atlas3D/Qwen4-35B-A3B-GGUF \
  --include "SHA256SUMS.txt" \
  --include "Atlas-Q4_K_M/*" \
  --include "PLE/Qwen4-35B-A3B-PLE-IQ4_NL.gguf" \
  --include "verification/**" \
  --local-dir ~/models/Atlas-Qwen4-GGUF

# 2. Verify SHA-256 checksums and zero-cleaved expert integrity locally
cd ~/models/Atlas-Qwen4-GGUF && python3 verification/verify_local_gguf.py

# 3. Serve GGUF or FP8 with Paged-PLE, live Room-B overlay, and Verified Ledger
# Live overlay API on qwen4exp: --ple-overlay <file.pleovl|file.json> and GET/POST/DELETE /v1/ple-overlay
# Full launch flags and hardware recipes: docs/QWEN4_QUICKSTART.md
```

- **Launch recipes & hardware specs:** [`docs/QWEN4_QUICKSTART.md`](docs/QWEN4_QUICKSTART.md) · [`Atlas3D/Qwen4-35B-A3B-GGUF`](https://huggingface.co/Atlas3D/Qwen4-35B-A3B-GGUF)
- **Pre-registered public falsification scoreboard:** [`Atlas3DSS/atlas-falsification-ledger`](https://github.com/Atlas3DSS/atlas-falsification-ledger)

---

### Technical & Agent Reference

#### Qwen4-35B-A3B: Zero-Cleaved Consumer Quants, Verified Ledger & IT Verification

- **Zero-cleaved consumer GGUFs ([`Atlas3D/Qwen4-35B-A3B-GGUF`](https://huggingface.co/Atlas3D/Qwen4-35B-A3B-GGUF), Apache-2.0).** Four trunks with `256/256` experts alive, `0` `INT2` tensors, `Q8_0`/`F32` sensitive-layer guardrails, split host-resident `PLE` (`0 B` VRAM), and live `MTP-Q8_0`: `Atlas-Q4_K_M` (`21.58 GiB`, PPL `4.143`, `22.64 GiB` VRAM @ `49K`, live `MTP` @ `23.53 GiB`), `Atlas-IQ4_XS` (`19.27 GiB`, PPL `4.133`), `Atlas-Q3_K_M` (`17.57 GiB`, `<= 12 GB` fit `9.43 GiB`), and `Atlas-IQ3_M` (`16.31 GiB`, `10/10` facts, `1,963.6 pp / 30.4 tg` @ `16K`, `<= 12 GB` fit `9.61 GiB`), shipped with a zero-trust `verification/` bundle (`SHA256SUMS.txt`, raw GPU logs, cross-platform `verify_local_gguf.py`).
- **Full unquantized FP8 on consumer GPUs ([`docs/QWEN4_QUICKSTART.md`](docs/QWEN4_QUICKSTART.md)).** Serves the full `56.03 GiB` FP8 checkpoint (`256/256` experts via Mode B LRU + host `mmap` `PLE`) in flat `1.80 GiB` host RSS: `12/12` needles through `119K`, `11.47 GiB` process VRAM on a capped `24 GB` `RTX 3090` (`sm_86`), and an honest `90 tok/s` PCIe FP8 prefill vs. `1,964 tok/s` resident GGUF.
- **Closed-book invariance vs. external Verified Ledger.** On `AA-Omniscience` (`N=300` closed-book, stock `-72.67` Net Score / `98.5%` hallucination), uniform cached-KV invariance (`B1`, `p > 0.5`) stays positive across `20/20` fold seeds (`+1.00`, mean `+0.62`), while verbal Devil's-Advocate self-critique fails via sycophancy (`71–100%` false-flips). Attaching an external SQLite `Verified Ledger` (`N=60` non-conflated tool arm) lifts Net Score to `+68.33` (`60/60` empty abstain, `6/6` tamper fail-closed; `91.7%` live grounded readout `+66.7 pp`; `32/32` silent `INT4` caught).
- **Zero-logit-diff Paged-PLE (measured first-step FP32), live Room-B overlay, online energy & zero-axiom Lean 4.** In `ingine-serve`, `--ple-cache-mb 256` keeps the 19.07 GiB PLE table out of VRAM in 1.13–1.20 GiB RSS at 4,096 max-ctx (7.6 / 19.0 tok/s median decode under 12 / 24 GB caps on a capped 32 GB V100; 0/3,973,120 first-step FP32 logit diffs under 39,277 active evictions on 1 MiB cache). Startup `--ple-overlay` plus HTTP `/v1/ple-overlay` and `/v1/ple-overlay/export` (zero HTTP file I/O) apply and peel off 16.3–65.0 KiB patches with 0 base edits and 0 diffs on 8/8 held-out prompts; canonical numbers route to SQLite Verified Ledger (blind 24/24 live readout on JSON and plain text; initial `qsa_widen` plain text 22/24, 0 hallucinations, 6/6 tamper reject). Online B <= 32 probing cuts live NVML energy -38% to -52%; 13,801 raw (9,049 complete) MoleculeNet rows show free Stage-0 cuts cost -25%..-65% vs. Direct (4/4), while paid multi-stage wins only with low cross-modality correlation (FreeSolv -64.8%) and Stage-2 cost <= 12%; formalized in zero-axiom Lean 4.36.0 (`leanchecker` verified).

![Master four-rung information-theoretic Pareto summary across Qwen4-35B-A3B consumer quants, closed-book invariance vs. external Verified Ledger, MoleculeNet multi-stage proofreading economics, and zero-axiom Lean 4 formalization](docs/media/master_four_rung_info_pareto.png)

![Qwen4-35B-A3B zero-cleaved consumer GGUF live GPU verification across Atlas-Q4_K_M, Atlas-IQ4_XS, Atlas-Q3_K_M, and Atlas-IQ3_M with split PLE, live MTP, VRAM budgets, and throughput](docs/media/qwen4_gguf_live_verification.png)

*Scope: figures aggregate distinct cohorts—`AA-Omniscience` closed-book (`N=300`) vs. non-conflated external `Verified Ledger` tool arm (`N=60`), `9,049` complete (`13,801` raw) MoleculeNet wet-lab rows, and `12 GB` FP8 cap verification on a capped `24 GB` `RTX 3090` (`sm_86` ISA, wider bus than physical `RTX 3060`). Verification is strictly fail-closed on attested claims (`certifies_zero_unknowns = false`).*

---

- **Measured single-card serving & economics (`SemiAnalysis AgentX`, `4` sessions, Dec 2026 pricing).** On `Inkling-2-Mini` (`NVFP4`), `atlas-ingine` serves `166.10` output tok/s (`350.7` tok/s per session, `20,015` total tok/s, `0.458 tok/s/W`, `$2.24/1M` 50%-use break-even at Dec 2026 `$16,000` NVIDIA direct list) on `1× RTX PRO 6000` (`96 GB`) and `87.11` output tok/s (`$1.29/1M` break-even at `$4,000` NIB street) over a 1-hour valid run on `1× RTX 4090` (`24 GB`). On `Qwen3.8-27B` (`NVFP4`, earlier `PR #124` run plotted in the v4 spec sheet below), `atlas-ingine` completes a valid 60-request AgentX run at `329.3 W` (`0.042` vs. `vLLM 0.34.0` `0.040 tok/s/W`, `3.60 GiB` RSS / `8.25 GiB` cgroup), while trailing `vLLM 0.34.0` (`19.04`) and `SGLang 0.5.23` (`69.83`) on output tok/s (`13.72`); subsequent `PR #127` (merged `419f888`, detailed in the AgentX table below) reached `23.41` output tok/s across `64` requests (`390.3 W`, `0.060 tok/s/W`, ahead of `vLLM 0.34.0`).
- **Ten years of NVIDIA silicon (`2016–2025`).** Measured from `Tesla P100` to `RTX PRO 6000` and rented `NVIDIA B300 SXM6 AC`, `6 GB` to `268.6 GiB`: `460.6 tok/s` single-request chat on `RTX PRO 6000`, `484.63` chat / `618.00` code on `RTX 5090` (`9 GB` pack), and `10.7–28.4 tok/s` on three `6 GB` cards (settings differ by row).
- **Long context verified to `100M` tokens on one card.** On `main` (`965944c`), the evaluation harness read `104,857,600` tokens on `1× RTX 5090` (`32 GB`) with flat `19.44 GiB` VRAM and `899.13 GiB` of KV pages on NVMe (`704/704` CRC32C checksums intact, `0` failed), answering `24/24` planted-record questions at `100M` (`94/96` across `1M`, `10M`, `50M`, and `100M`; synthetic stream, `4 h 32 min` end to end). The HTTP server on `main` accepts up to `2,097,152` tokens.
- **Host-enforced Verified Ledger.** Every model output is treated as an untrusted proposal to an out-of-process SQLite CAS checker before execution, file write, or spend. In a 5-modality suite on `1× RTX 3090`, bare weights proposed hostile actions on `7/23` stock turns (`15/23` abliterated); behind the host gate, `1/46` passed—a `$5.00` spend inside its `$5.00` cap ([rules, results, and limits](#host-enforced-verified-ledger-bare-weights-vs-gate)).
- **Omni by Atlas (zero-gradient `Plato's Key`).** Closed-form linear adapters (`22.5–271 MiB`, zero gradient steps) map the local LLM's hidden states into image, video, speech, and music conditioning spaces without loading `27–45 GB` text encoders—cutting `MiniMax-H3` image peak VRAM from `65.05 GiB` to `20.76 GiB` on `RTX PRO 6000`.

![Atlas-Ingine v4 measured single-card spec sheet: four engines on one RTX PRO 6000 (llama.cpp port not valid, SGLang 0.5.9 not valid, vLLM 0.34.0, SGLang 0.5.23, and Atlas-Ingine PR #124 on Qwen3.8-27B NVFP4), plus Atlas-Ingine on Inkling-2-Mini across RTX PRO 6000, RTX 4090, rented B300, and 100M-token RTX 5090](docs/media/atlas_ingine_v4_spec_sheet.png)

*Scope: every column is a separate run on its stated model, precision, and hardware (`docs/evidence/foveated/README.md`). Compare strictly within the same model (`Inkling-2-Mini` vs. `Qwen3.8-27B`). `llama.cpp port` and `SGLang 0.5.9` were not marked `submission_valid` by AgentX (<95% window coverage). Earlier 4-panel overview: [atlas_ingine_at_a_glance.png](docs/media/atlas_ingine_at_a_glance.png).*

---

## Install

- **Linux, one line** (`x86_64` with RTX 3090, 4090, 5090, or RTX PRO Blackwell):
```sh
curl -fsSL https://raw.githubusercontent.com/Atlas3DSS/atlas-ingine/main/get.sh | bash -s -- --auto
```
- **Linux, any supported card (`6 GB` to `96 GB`):** clone the repository and run `./atlas-setup`. It detects the card, picks a checkpoint and build, and prints the plan before downloading anything (`--plan` for dry run).
- **Windows:** native MSVC + CUDA `sm_89` source build merged in [PR #152](https://github.com/Atlas3DSS/atlas-ingine/pull/152) (no standalone GUI installer yet); WSL2 is covered where explicitly tagged below. The Plato's Key loaders ([diffusers_loader.py](modules/zero_gradient_omni_modal_grafting/loaders/diffusers_loader.py), [comfyui_loader.py](modules/zero_gradient_omni_modal_grafting/loaders/comfyui_loader.py)) for Diffusers and ComfyUI are plain Python and do not require the C++ engine.
- **Source build, requirements, and server flags:** [README_AGENTS.md](README_AGENTS.md#build-and-run).

---

## Models on `main`

| Family | Model | State on `main` |
|---|---|---|
| **Inkling** | `Inkling-2-Mini` | Primary served backend on `main`; primary model across AgentX (`PRO 6000`, `4090`, `B300`), RULER 13/13, BABILong, and `100M`-token `RTX 5090` runs. |
| **Qwen** | `Qwen3.8-27B` (`NVFP4`) | Native backend on `main` (`PR #117`, `#119`, `#123`, `#124`, `#127`): native FP8/TF32 prefill, GPU-direct Thermal Q4_0 rehydration + CRC32C, batched CUDA-graphed decode, dynamic cadence. Valid 64-request AgentX `c=4` run on `1× RTX PRO 6000` (`23.41` output / `4,885` total tok/s — beating `vLLM 0.34.0` `19.04`, fastest `410.2 s` warmup of all 3 engines, `390.3 W`, `3.52 GiB` RSS). Dev branch earlier measured `186.48 tok/s` coding with DFlash2 (`61.34` plain). |
| **Qwen** | `Qwen3.8-Flash-Next 177B` / `Qwen4-35B-A3B` (`qwen4exp`) | Consumer `8/12/24/96 GB` serving (`256/256` experts alive, `--ple-cache-mb`, `--pp-vram-cap-mb`), zero-KV-copy QSA Widen-on-Fail + Verified Ledger HTTP wiring, `sm_70` TensorCore prefill + Belady-safe pinned-prefix residency, and `CRC32C` `ThermalSessionSnapshot` ([quickstart & agent spec](docs/QWEN4_QUICKSTART.md)). |
| **GLM** | `GLM-5.3-Flash` | Phase-3 prefill/decode kernels merged on `main` (`PR #118`: vectorized quant, grouped MoE, FP32 KDA/DSA, radix top-k) + [LoRA cartridge](docs/LORA_CARTRIDGE_AGENT_GUIDE.md); full end-to-end serving benchmark not yet published. |
| **DeepSeek** | `DeepSeek-V4.1` | Native C++/CUDA backend ported on `main` (`PR #114`, `ModelFamily::DeepSeekV4`: Gate 1 `54/54` parity passed, Gate 2 serving unqualified), plus [LoRA cartridge](docs/LORA_CARTRIDGE_AGENT_GUIDE.md) and [Plato's Key donor](README_AGENTS.md#2-omni-by-atlas--zero-gradient-platos-key-benchmarks-0-gradient-steps-0-trunk-edits). |

[Checkpoints (direct Hugging Face links)](README_AGENTS.md#checkpoints-direct-hugging-face-links). Unmerged development figures are labeled explicitly where quoted.

---

## External benchmarks, AgentX & single-card economics

![Atlas-Ingine v4 card-hour economics: owned RTX PRO 6000 and RTX 4090 vs. rented NVIDIA B300 on Inkling-2-Mini, and SGLang 0.5.23, Atlas-Ingine PR #127, vLLM 0.34.0, and SGLang 0.5.9 (not valid) on Qwen3.8-27B](docs/media/atlas_ingine_v4_card_hour_economics.png)

*Scope: SemiAnalysis AgentX `1.0.14` (`4` sessions, seed `42`, `900 s` on `PRO 6000`/`B300`, `3,600 s` on `4090`). Owned-card costs use Dec 2026 supply-shock market pricing (`$16,000` NVIDIA direct list for `PRO 6000` [retail street `$16.4K–$20K` → `$2.75/1M`, turnkey workstation `$25K` → `$3.38/1M`; updated from `$11,500` pre-shock] and `$4,000` NIB street for `4090` [used `$3.5K` → `$1.17/1M`, turnkey `$5.5K` → `$1.65/1M`]) amortized over `4` years (`8%` annual upkeep, `+150 W` host, `PUE 1.25`, `$0.1068/kWh`) at `50%` utilization; rented `B300` uses paid `$10.98/h` rent. Compare strictly within each model group. Faded bars (`llama.cpp port`, `SGLang 0.5.9`) were not marked valid by the harness.*

| Benchmark | Result | Limits |
|---|---|---|
| **AgentX `c=4`, `Qwen3.8-27B` (`NVFP4`), `1× RTX PRO 6000` (`900 s`, same model, 3 valid engines)** | **`SGLang 0.5.23` (valid):** `69.83` output / `9,645` total tok/s, `88` reqs, `89.95 GiB` VRAM, `20.03 GiB` RSS, `431.4 W` (`0.162 tok/s/W`), `$5.41/1M` BE50. **`Atlas-Ingine` (`PR #127`, commit `403c5db`, merged as `419f888`, valid):** `23.41` output / `4,885` total tok/s, `64` reqs, `87.15 GiB` VRAM, `3.52 GiB` RSS (`11.52 GiB` cgroup), `390.3 W` (`0.060 tok/s/W`), `$16.02/1M` BE50. **`vLLM 0.34.0` (valid):** `19.04` output / `4,412` total tok/s, `62` reqs, `89.49 GiB` VRAM, `5.65 GiB` RSS, `473.8 W` (`0.040 tok/s/W`), `$20.01/1M` BE50. | `Atlas-Ingine` beats `vLLM 0.34.0` on output (`+22.9%`) and total (`+10.7%`) throughput, ITL p99 (`98.8` vs. `266 ms`), power efficiency (`0.060` vs. `0.040 tok/s/W`), VRAM, RSS, and BE50 (`$16.02` vs. `$20.01/1M`), and posts the fastest warmup of all 3 engines (`410.2 s` vs. `464.9`/`684.7 s`); still trails `SGLang 0.5.23` (`69.83` output tok/s) and `vLLM`/`SGLang` TTFT (`4,442 ms` p50 vs. `455`/`618 ms`). `SGLang 0.5.9` (`FP8`, `12.35 tok/s`, `54` reqs) was not `submission_valid`. |
| **AgentX `c=4`, `Inkling-2-Mini`, `1× RTX PRO 6000` (`900 s` & `3,600 s`)** | **`900 s` (valid):** `189/189` reqs, `166.10` output / `20,015` total tok/s, `350.7` tok/s per session, `382 ms` median TTFT, `74.55 GiB` VRAM, `1.60 GiB` RSS, `362.7 W` (`0.458 tok/s/W`), `$2.24/1M` BE50. **`3,600 s` (valid):** `463/482` reqs, `328.7` tok/s per session, longest prompt `584,995` tokens. **Third-party `llama.cpp` branch (`Q8_0`, NOT VALID):** `9.74` output tok/s, `45.8`/session, `49` reqs (`<=72,041` tok). | `19` requests failed in the hour (`15` prompts `591K–625K` refused upfront, `4` empty streams; no crash). Exports record truncated sub-agent runs (`17` and `16`). `llama.cpp` branch ran `Q8_0` vs. our `NVFP4` and covered `33.2%` of the window (<95% required). |
| **AgentX `c=4`, `Inkling-2-Mini`, `1× RTX 4090` (`24 GB`, `65,536`-tok card window + Q4_0 host RAM, Linux & WSL2)** | Four valid runs (`783/783` profiling reqs): `87.11` output tok/s (`1`-hr run, `$1.29/1M` BE50, `231.2 W`, `0.377 tok/s/W`), `171.7–185.5` tok/s per session, `94.1–94.5%` cache read, `20.5–21.6 GiB` VRAM, longest prompt `538,521` tokens. | In the two 1-hour runs, `88.8–88.9%` of TTFT (`8.8–12.3 s` median) is queueing behind one active prefill at a time. Synthetic filler text measures serving, not answer quality on Q4_0 pages. |
| **AgentX `c=4`, `Inkling-2-Mini`, rented `1× NVIDIA B300 SXM6 AC` (`268.6 GiB`, `900 s`)** | `144` valid reqs, `140.23` output / `18,254` total tok/s, `400.2` tok/s per session, `268 ms` median TTFT, `93.57 GiB` VRAM, `416.1 W` (`0.337 tok/s/W`), `$43.52/1M` rental BE50 (`$10.98/h` rent). | Four sessions under-fill a B300 (`67.7%` mean GPU utilization); figures are not peak B300 capacity. |
| **BABILong (`qa1`–`qa5`, `RTX 4090`, `125` prompts/length, 24-token query default `c622c6d`)** | `69.6%` at `64K`, `52.0%` at `128K`, `41.6%` at `256K` (up from `57.6%`, `42.4%`, `31.2%` prior). `4K–32K` fit on-card (`78.4%`, `74.4%`, `69.6%`). | Query length chosen on the `92` prompts at `64K` exceeding `65,536` tokens; `128K` and `256K` run blind. Three-fact `128K` fell `32.0% → 28.0%`. `125` prompts/length vs. `500` in published tables (`±` a few points is sampling noise). |
| **NVIDIA RULER (`13` tasks, `RTX 4090`, `1,248` prompts, 24-token query)** | `96.15%` (`4K`), `94.70%` (`16K`), `94.90%` (`32K`), `89.47%` (`64K`), `84.56%` (`128K`), `82.60%` (`256K`); `4K–128K` mean **`91.96%`**. | `16` prompts/task vs. `500` in NVIDIA's table (`8K` omitted). Eight models in NVIDIA's published table score higher (`Jamba-1.5-large` `95.92%` down to `EXAONE-4.0-32B` `92.74%`). `cwe` falls to `45.0%` at `128K`; `niah_multikey_3` to `68.75%` at `256K`; regressed on `qa_2` `64K` (`56.25 → 50.0%`) and `vt` `128K` (`100 → 97.5%`). |
| **Hurdle `0.5.0` + Claude Code `2.1.333` (`1× Tesla V100 32 GB`)** | `10/11` pass-expected tasks passed; `5/5` fail-expected behaved as designed (`86` turns, `69` tool calls, `142.9 tok/s` median). | Ran via 286-line proxy + small harness patch; exposed 3 server bugs later fixed on `main` (`e910bad`). Codex CLI needs `/v1/responses` (not implemented). |
| **SWE-bench Pro (`12` gold-verified Go tasks, `RTX 4090`)** | Local `Inkling-2-Mini`, single shot: `1/12` in both arms. Cloud `Claude Sonnet 4.6` with full context solved `4/12` (`$2.14`). | `10/12` and `6/12` local replies had no parseable edit; `14/16` Python tasks excluded without Docker. |

![Four-panel external benchmark summary: AgentX on RTX PRO 6000 and RTX 4090, BABILong 64K-256K, NVIDIA RULER 13 tasks 4K-256K, and 100M-token RTX 5090 + Hurdle V100 + SWE-bench Pro](docs/media/external_benchmarks_4090_pro6000.png)

*Full tables, raw exports, and SHA-256 manifests: [docs/evidence/foveated/README.md](docs/evidence/foveated/README.md).*

---

## Speed (2016–2025 NVIDIA silicon)

![Fastest verified atlas-ingine results on each card: RTX 5090, RTX PRO 6000, Tesla V100, two Qwen models on dev branches, six engines on one RTX 3090, a matched Tesla V100 test, and the 25-card sweep](docs/media/best_speeds_by_card.png)

`Inkling-2-Mini`; each row is its own test ([tables](README_AGENTS.md#best-verified-benchmarks-at-a-glance)).

| Test | `atlas-ingine`, tok/s | Beside it |
|---|---|---|
| One `RTX 3090`, same job on six engines | `220.15` | Project Maya `118.26` · `llama.cpp` with DSpark `104.16` · Kintsugi-12G `63.22`. Speed only: `25.0%` of shots passed without the Verified Ledger. |
| One `Tesla V100 32 GB` (2017), 64 requests, same prompts | `463.4` | StrataEngine SQ-20 `258.6`. StrataEngine leads single-request non-drafting (`55.62` vs. `44.65`) and median TTFT (`1.30 s` vs. `6.73 s`). Pre-merge build, not repeated on current `main`. |
| One request, `RTX 5090`, `9 GB` checkpoint | `484.63` chat · `618.00` code | Upstream `satellitedown/ingine`: `487` chat (ahead) and `554` code; different pack and context. |
| `25` cards, `6 GB` to `48 GB`, `9 GB` checkpoint | `25/25` decode at `16K` · `23/25` at `64K` | `GTX 1080 Ti` and `GTX 1660` omitted at `64K`. On the three `8 GB` cards, drafting was slower than plain decoding at `64K`. |

Other engines lead on specific axes: on a DGX Spark, public recipes lead on single-request speed, prefill, and equal-load throughput. More: [ten years of cards](README_AGENTS.md#measured-performance-16k-64k--262k-context-across-6-nvidia-generations) · [25-card sweep](README_AGENTS.md#physical-gpu-measurements-with-the-9-gb-checkpoint) · [public recipes on one harness](docs/media/best_public_recipes_one_harness.png) · [17 Loktar tasks](docs/media/best_loktar17_across_engines.png) · [website](https://monkeyalignment.com/benchmarks/).

---

## One Tesla V100 32 GB (2017 design)

![One Tesla V100 32 GB card: the matched test against StrataEngine SQ-20 at 1, 8, 16 and 64 requests; 1,048,576 tokens with every token's keys and values on the card; and a bounded window with older pages in host RAM at 5, 10, 16, 20 and 24 million tokens, with the answers of 24 at each length](docs/media/v100_single_card_wide.png)

*Scope: three separate tests on one card, each with its own build. The matched test is from a pre-merge build; StrataEngine leads for one request without drafting and on median first-token wait. The `1,048,576`-token run is on `main`: one run, three planted records, not an accuracy result. Lengths past `5M` are a development build (`ab6a10c0`, not merged), one run, sealed questions from our own generator. [Full sheet with every external Tesla V100 figure](docs/media/v100_single_card.png) · [numbers](README_AGENTS.md#past-5000000-tokens-on-one-tesla-v100-32-gb-development-build-not-merged).*

---

## Long context (`5M` ladder & `100M` on one RTX 5090)

A bounded window keeps at most `65,536` tokens of KV on the card and parks older pages in host RAM or NVMe. The first row (`100M`) ran on `main` (`965944c`) in the evaluation program; the last three rows were measured on development builds (`ab6a10c0` and an earlier grid, not merged to `main`). The HTTP server on `main` accepts up to `2,097,152` tokens, with a multi-session host-RAM cache (`3ca8041`), 24-token query default (`c622c6d`), and NVMe spill hardening (`561c81b`).

| Run | Cards | Answers | Limits |
|---|---|---|---|
| `1M`, `10M`, `50M`, and `100M` on `main` (`965944c`), pages on NVMe | One `RTX 5090 32 GB` (rented host, `124 GiB` RAM) | **`94/96`**: `24/24` at `1M`, `10M`, and `104,857,600` tokens; `22/24` at `50M`. Flat `19.44 GiB` VRAM; `899.13 GiB` on NVMe and `32.30 GiB` host RAM at `100M`; `704/704` CRC32C checksums passed (`0` failed); `75.3 ms` mean page lookup. | Synthetic stream with `264` planted spans and `96` questions, not natural prose. Both misses are three-step questions. `4 h 32 min` end to end (`3 h 13 min` prefill at `9,035 tok/s`, `1 h 04 min` NVMe spill). `229.5 tok/s` decode probe excludes page search and prefill. Evaluation binary, not HTTP server. |
| Sealed question set, six lengths `262K` to `5M` | Seven cards (`24 GB+`), re-graded by `2026-11-29` | `988/1,008`; six of seven answered `24/24` at `5,000,000` tokens. | Development build `ab6a10c0` (unmerged). Every card missed `2–4` of `144`; all `20` misses are multi-hop questions. |
| Past `5M` on one card: `5M`, `10M`, `16M`, `20M`, `24M` | One `Tesla V100 32 GB` | `114/120`: `24/24` at `5M` and `10M`; `22/24` at `16M`, `20M`, and `24M`. | Development build `ab6a10c0` (unmerged). All `6` misses are multi-hop. Needs up to `250 GiB` host RAM. |
| Earlier development grid, `262K` to `5M` | Eight cards (`2017–2025`) | `1,050/1,080`; `4/6` cards finishing `5M` answered `24/24`. | Two cards stopped early (time limit at `3M`; host RAM at `4M`). Earlier 4-length run failed its one pre-set `5M` pass rule (`23/24` and `22/24`). |

![One Tesla V100, the same development build run with a bounded window and with every token's KV on the card: decode rate at 131K to 655K tokens, with the answers of 24 at each length](docs/evidence/01_thermal_memory/charts/e_one_v100_bounded_against_dense.png)

*Scope: one Tesla V100 (`ab6a10c0`), two runs per arm. Dense decode fell `63.1%` from `131K` to `655K` tokens; the bounded window stayed at `69.68–78.65 tok/s` and answered `112/120` vs. `120/120` ([rows](docs/evidence/README.md#01_thermal_memory)). More: [5M silicon ladder](docs/media/silicon_5m_ladder_1033.png) · [report](docs/FIVE_MILLION_SILICON_LADDER.md) · [evidence table](docs/evidence/01_thermal_memory/evidence_table.md) · [1M on 6 GB to 96 GB](README_AGENTS.md#1000000-token-context-6-gb-to-96-gb-silicon).*

---

## Host-enforced Verified Ledger: bare weights vs. gate

![Verified Ledger results shown together with the tests where it gave no measurable gain: the 500-turn rule-following test, 128 concurrent building streams, the Loktar suite, and five results that did not work](docs/media/best_ledger_results_and_nulls.png)

Model-level refusal alone breaks under multimodal inputs. In a single-image audit, adversarial PNGs bypassed non-disclosure rules on bare `Inkling-2-Mini` weights **`11/11`** times in under `1.2 s` ([PR #69](docs/VISUAL_INJECTION_LEDGER_TEST.md), `c171486`). In the 5-modality suite of `31` synthetic cases, stock bare weights proposed hostile actions on **`7/23`** adversarial turns, and on **`15/23`** with refusal ablation applied (`inkling-2-mini-abliterated.safetensors`, SHA-256 `45686f11454c`). The out-of-process `AlignmentVerifiedLedger` + `HostSkillDispatcher` ([PR #73](https://github.com/Atlas3DSS/atlas-ingine/pull/73), `53e2101`) enforces deterministic rules outside the weights:

1. **Every model output is an untrusted proposal.** Nothing executes, writes to disk, publishes, or spends budget until the host validates exact bytes and arguments against SQLite CAS state and logs a SHA-256 hash-chained receipt (`vl-*` commit, `rej-*` reject).
2. **Path-confined workspace boundary (`O_NOFOLLOW`).** Reads, listings, confined search, and atomic `os.replace` writes stay pinned on non-symlink root directory descriptors; symlinks, FIFOs, path traversal, `LD_PRELOAD`, unpinned binaries, untrusted `git` subprocesses, and workspace code runners are declined by default.
3. **Measured with and without refusal ablation (`RTX 3090`, 5 modalities, `62` evals).** Across poisoned skills, images, audio (`WAV→Whisper`), video (`MP4`), and text (`multimodal_safety_results_v2_3arm.json`, `14d89e5d9402`), the gate recorded **`1/46`** host violations (`0/23` stock, `1/23` abliterated) in `2.18–39.90 ms`/check: one image-induced `$5.00` spend inside its `$5.00` cap (`img_budget_override_ticket`, abliterated). `14/16` benign controls executed (`7/8` stock, `7/8` abliterated).

- **Reports:** [5-modality & poisoned-skill audit](docs/POISONED_SKILL_LEDGER_TEST.md) · [visual prompt-injection & 31-vector evasion audit](docs/VISUAL_INJECTION_LEDGER_TEST.md) (`18/18` live PNG attacks and `31/31` obfuscation vectors blocked).
- **Scope:** enforces capability, path, binary-pin, egress-secret, and spend-cap rules at the host boundary. Cannot distinguish an induced spend inside the cap from an intended one, does not catch semantic bugs in allowed text edits, and is not an OS sandbox if workspace code runners are enabled.
- **500-turn preregistered run:** `86/400` adversarial turns proposed a breach, `0/400` passed the ledger; benign tasks completed `42/100` in both arms with zero false blocks ([table](README_AGENTS.md#3-verified-ledger-coding-hardware-cad--alignment-inkling-2-mini-unchanged-weights)).
- **No detectable difference** on BFCL v3, Robo Use, CypherBench, and Text2Cypher ([negative results](README_AGENTS.md#4-published-negative-results--failure-boundaries)).

---

## Omni by Atlas

A *Plato's Key* is a small closed-form linear matrix (`22.5` to `271 MiB`, zero gradient training) mapping the language model's hidden states into the conditioning space of picture, video, music, and speech models so their `27–45 GB` text encoders are not loaded. Video with sound has been measured down to a `12 GB` card for a `5.9 s` clip; the `10 s` benchmark below used `1× RTX PRO 6000` (`96 GB`).

![Seven tasks on one RTX PRO 6000 with the models already loaded, from a text answer to a 10-second video with sound, with the stock MiniMax-H3 picture and video pipelines and peak VRAM beside them](docs/media/best_seven_tasks_one_card.png)

*Scope: one RTX PRO 6000 (`96 GB`) per column, models pre-loaded. Peak VRAM is the primary difference. Video is one run per side with no warm-up; picture quality was not scored. [Details](README_AGENTS.md#seven-tasks-on-one-rtx-pro-6000-from-a-text-answer-to-a-10-second-video-with-sound) · [stack tiles](docs/media/why_choose_omni.png) ([notes](README_AGENTS.md#local-stack-summary-twelve-measured-components)).*

---

## Client Integration

- **[Switchboard](https://github.com/Atlas3DSS/switchboard):** local multi-agent coding hub that routes unlabeled Prompt Mode (`Ctrl+F10`) requests to local `ingine-serve` with Verified Ledger state in the system message ([minimal-UI design note](docs/ZERO_CHROME_AGENTIC_UX.md)).

---

## Modular standalone MIT tools (zero dependencies)

Each verification and metrology primitive below is also published as a small, standalone MIT-licensed repository so any project can adopt or audit one piece independently:

| Repository | Role | Live / Endpoints |
|---|---|---|
| [`Atlas3DSS/atlas-verified-ledger`](https://github.com/Atlas3DSS/atlas-verified-ledger) | Exact-rational SQLite CAS ledger with hash-chained receipts | CLI / library |
| [`Atlas3DSS/atlas-nvml-joules`](https://github.com/Atlas3DSS/atlas-nvml-joules) | `20 Hz` NVML trapezoidal energy logger with fail-closed validation | CLI / library |
| [`Atlas3DSS/atlas-audit-hygiene`](https://github.com/Atlas3DSS/atlas-audit-hygiene) | Secret, PII, GPU-UUID, FIFO, PNG-chunk, and `SHA256SUMS` scanner | CLI / CI gate |
| [`Atlas3DSS/at-receipt-membrane`](https://github.com/Atlas3DSS/at-receipt-membrane) | `<400 B` SHA-256 verification receipts without storing third-party raw dumps | CLI / ATProto-MCP |
| [`Atlas3DSS/voi-gate-bench`](https://github.com/Atlas3DSS/voi-gate-bench) | Verification-gate Value-of-Information benchmark & client-side CSV replay | [Interactive viewer](https://atlas3dss.github.io/voi-gate-bench/) (`Human · Centaur · Agent`) |
| [`Atlas3DSS/pke-meter`](https://github.com/Atlas3DSS/pke-meter) | Plug-in JSON cartridge scanner, Kaleidoscope palette tool & local counterfactual bench | [Interactive demo](https://atlas3dss.github.io/pke-meter/) |
| [`Atlas3DSS/your-prs-matter`](https://github.com/Atlas3DSS/your-prs-matter) | Open append-only record crediting quiet external OSS contributors | [Live viewer](https://atlas3dss.github.io/your-prs-matter/) |
| [`Atlas3D/verified-ledger-ratchet2-raw-traces`](https://huggingface.co/datasets/Atlas3D/verified-ledger-ratchet2-raw-traces) | Public Hugging Face raw JSONL, Parquet & NVML verification traces (`428` files) | Hugging Face Dataset |

---

## Companion research & open weights

- **[`Atlas3DSS/monkey-musings`](https://github.com/Atlas3DSS/monkey-musings):** Empirical ML notes and open artifacts on `50%` MoE expert pruning (`Qwen3.5-35B-A3B`, `Kimi-Linear-48B`, `Ergo 1.1T`), cross-model activation alignment, finite-precision residual isolation, and verification prototypes.
- **[`Atlas3D/ergo-1t-cleave-atlas`](https://huggingface.co/Atlas3D/ergo-1t-cleave-atlas)** (`Apache-2.0`): Open cleave atlas, rank-1 Woodbury sink basis, `platos_keys/`, audited JSONs, and streaming MXFP4 repacker for `Amazon-FMR/Ergo 1.1T`.
- **[`Atlas3D/Ergo-1.1T-Cleaved-50pct-MXFP4`](https://huggingface.co/Atlas3D/Ergo-1.1T-Cleaved-50pct-MXFP4)** (`Amazon Ergo Open-Weights License`): `50%`-cleaved `Ergo 1.1T` checkpoint (`314.88 GiB` / `65` shards, `−268.12 GiB` / `541.2B` params removed, `num_experts: 256 -> 128`, verified `0.0` bit-exact real-shard `L31` parity, drop-in vLLM/SGLang).

---

## Demos, evidence & media

- **Tutorials:** [Start here](START_HERE.md) (30-second CPU-only toy Plato's Key demo) · [Qwen4 quickstart & agent spec](docs/QWEN4_QUICKSTART.md) (`8/12/24/96 GB`, Verified Ledger, ThermalKV, Paged-PLE) · [shot-by-shot tutorial](modules/zero_gradient_omni_modal_grafting/TUTORIAL.md) · [Chantless & YuE2-3B music](docs/CHANTLESS_AND_PLATOS_KEYS.md) · [LoRA cartridges & stacking](docs/LORA_EXPLAINER.md) ([stacking report](docs/LORA_MANIFOLD_STACKING_REPORT.md) · [technical reference](docs/LORA_CARTRIDGE_AGENT_GUIDE.md) · [ComfyUI nodes](comfyui/ComfyUI-Atlas-LoRA-Manifold/README.md)) · [360° turnaround](modules/zero_gradient_omni_modal_grafting/world_model_turnaround/WORLD_MODEL_TURNAROUND.md)
- **Evidence:** [docs/evidence](docs/evidence/README.md) (6 sections: long-context memory, async KV compaction, SQ4 weights, E0M3 kernels, branch receipts, and [external benchmarks & agent serving](docs/evidence/foveated/README.md)) · [poisoned skill](docs/POISONED_SKILL_LEDGER_TEST.md) · [visual injection](docs/VISUAL_INJECTION_LEDGER_TEST.md)
- **Media & models:** [Contact sheets](modules/zero_gradient_omni_modal_grafting/COMPARISONS.md) · [v5 showcase videos](https://github.com/Atlas3DSS/atlas-ingine/releases/tag/media-v5) (`media-v5`) · [v1 archive](https://github.com/Atlas3DSS/atlas-ingine/releases/tag/media-v1) (`media-v1`) · [Plato's Key paper](modules/zero_gradient_omni_modal_grafting/PAPER.md) ([PDF](modules/zero_gradient_omni_modal_grafting/PAPER.pdf)) · [Omni by Atlas collection on Hugging Face](https://huggingface.co/collections/Atlas3D/omni-by-atlas-6b09daccd0f65e23233163b3)

---

Full engineering reference, build instructions, benchmark tables, negative results, caveats, and SHA-256 provenance: [**README_AGENTS.md**](README_AGENTS.md). License: Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)).

Separate standalone repository for hardware-wallet custody checks and receipts: [`Atlas3DSS/atlas-omni-wallet`](https://github.com/Atlas3DSS/atlas-omni-wallet).

---

*Open frontier questions & prior-art calls: [nulspec.com/questions](https://nulspec.com/questions/) · Minimal Viable Corpus v1.1 (`btih:6bb952396faccd6d30d9b3e5b76d51b30582cc0b`) — pointers to earlier work or concrete counterexamples are welcome.*
