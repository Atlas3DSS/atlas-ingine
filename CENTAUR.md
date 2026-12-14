# Atlas-Ingine Operator Guide (Centaur)

Human-in-the-loop operational guide for running, configuring, and auditing `atlas-ingine` locally. For the concise front overview see [README.md](README.md); for the 5-minute CPU demo see [START_HERE.md](START_HERE.md); for the complete verbatim evidence, caveats, and falsification register see [AGENT.md](AGENT.md) and [README_AGENTS.md](README_AGENTS.md).

## Supported Hardware and Models

- **Operating systems and GPUs:** Primary target is Linux `x86_64` across 10 years of NVIDIA CUDA GPUs (`6 GB` to `96 GB`, Pascal `sm_60` through Blackwell `sm_120a`, plus rented `B300`). [get.sh](get.sh) installs on Linux `x86_64` with `sm_86`/`sm_89`/`sm_120a` cards. Native Windows 11 MSVC + CUDA `sm_89` source builds merged in `PR #152`, and WSL2 is supported for Linux workflows, but Windows MSVC, ROCm HIP, and multi-GPU `TpBatchGenerator` have unit/build checks rather than live multi-turn serving parity benchmarks.
- **Served models on `main`:**
  - `Inkling-2-Mini`: primary served backend (`6 GB`-`96 GB` via native `NVFP4+MXFP8`, `atlas-12g`, `atlas-10g`, and `EXL3 9 GB` packs).
  - `Qwen3.8-27B` (`NVFP4` and Elastic `atlas-17g`/`14g`/`11g`): native FP8/TF32 prefill, Thermal `Q4_0` rehydration + `CRC32C`, batched CUDA-graphed decode.
  - `Qwen4-35B-A3B` / `Qwen3.8-Flash-Next 177B` (`qwen4exp`): `256/256` experts alive, `--ple-cache-mb`, `--pp-vram-cap-mb`, zero-KV-copy QSA Widen-on-Fail, and live `.pleovl` overlays. Reported `12 GB` `Qwen4-35B` FP8 and GGUF fits were verified via VRAM caps or `-ot` CPU expert offload on `24-32 GB` GPUs rather than physical `12 GB` cards.
  - `GLM-5.3-Flash` and `DeepSeek-V4.1`: kernel and Gate-1 ports merged on `main`; full Gate-2 live serving benchmarks remain unqualified.

## Serving and Benchmarking Workflow

1. **Plan and install:** Run `./atlas-setup --plan` for a dry-run hardware recommendation, `./atlas-setup` to build and configure interactively, or use the one-line Linux installer (`curl -fsSL https://raw.githubusercontent.com/Atlas3DSS/atlas-ingine/main/get.sh | bash -s -- --auto`).
2. **Build and test from source:** For `sm_86`/`sm_89`/`sm_120a`, configure with `cmake -S native -B native/build-multiarch -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="86;89;120a" -DINGINE_BUILD_APPS=ON -DINGINE_BUILD_TESTS=ON`, build with `cmake --build native/build-multiarch -j`, and run `ctest --test-dir native/build-multiarch --output-on-failure`. For Volta/Pascal/Turing (`sm_70`/`sm_60`/`sm_75`), use `cmake --preset sm70 -S native` or `cmake --preset legacy-fp16 -S native`.
3. **Operate the local server:** Manage the user service via `ingine start`, `ingine status`, `ingine logs`, and `ingine stop`. Endpoints bind to loopback (`http://127.0.0.1:8003/v1` for OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, `/health`, and `/v1/models`) with no built-in route auth; keep the server bound to `127.0.0.1`.
4. **Verify consumer `Qwen4-35B` GGUFs locally:** Download trunks with `hf download Atlas3D/Qwen4-35B-A3B-GGUF` (repeat `--include` per pattern, including `"SHA256SUMS.txt"` and `"verification/**"`; see [AGENT.md](AGENT.md#how-to-run-and-verify)) and verify checksums before serving via `python3 verification/verify_local_gguf.py`.
5. **Hardware guardrails:** Set `INGINE_CTX=65536` in `~/.config/ingine/env` on `24 GB` GPUs with native `Inkling-2-Mini`. Disable `--spec` at `64K` on `8 GB` GPUs (`RTX 3070`, `RTX 3060 Ti`, `RTX 5060` all showed drafting slower than plain decode). Keep Tesla V100 HBM2 at stock `877.5 MHz`.

## Key Modules

- **Verified Ledger:** Zero-dependency SQLite host verifier ([ledger/README.md](ledger/README.md), [ledger/verified_ledger.py](ledger/verified_ledger.py)) plus out-of-process SQLite CAS alignment gating (`AlignmentVerifiedLedger` + `HostSkillDispatcher`, `O_NOFOLLOW` workspace confinement, binary SHA-256 pinning, spend caps, hash-chained `vl-*`/`rej-*` receipts). Route canonical mutable facts to SQLite rather than hashed PLE overlays (`"443"` and `"8443"` collide on `16/16` hashed PLE rows). Related runtime tools: Open N-Gram v2 `.ong` dual-polarity bans ([ledger/open_ngram/README.md](ledger/open_ngram/README.md)), `--ple-cache-mb` / `--ple-overlay` / loopback `/v1/ple-overlay` ([tools/atlas_ple_overlay.py](tools/atlas_ple_overlay.py)), and channel-scoped `<think>` stops (`forbid_thinking`, `PR #154`).
- **Thermal KV:** Bounded GPU KV window (`65,536` tokens resident on-card) parking evicted `Q4_0` pages with `CRC32C` checksums to host RAM or NVMe (`--elastic-v3-preset`, `--nvme-spill-file`). HTTP serving caps requests at `2,097,152` tokens; `100M` (`1x RTX 5090`) and `26.2M` (`1x V100`) evaluations ran synthetic needle streams in standalone binaries. See [docs/evidence/01_thermal_memory/evidence_table.md](docs/evidence/01_thermal_memory/evidence_table.md).
- **Plato's Key (Omni by Atlas):** Closed-form FP64 ridge matrices (`22.5-271 MiB`, zero gradient steps) mapping local LLM hidden states into image, video+audio, music, and speech models without loading `27-45 GB` diffusion text encoders. Python loaders for Diffusers and ComfyUI live at [diffusers_loader.py](modules/zero_gradient_omni_modal_grafting/loaders/diffusers_loader.py) and [comfyui_loader.py](modules/zero_gradient_omni_modal_grafting/loaders/comfyui_loader.py). Known linear failure boundaries: dense OCR, raw TTS lexemes, and `SDXL` (`57.69%`).
- **AgentX Serving and Economics:** Single-card SemiAnalysis AgentX (`c=4`) throughput and owned-vs-rented break-even records across `Inkling-2-Mini` (`PRO 6000`, `4090`, rented `B300`) and `Qwen3.8-27B` (`SGLang 0.5.23`, `Atlas-Ingine PR #127`, `vLLM 0.34.0`). AgentX measures serving throughput and cache reuse on synthetic filler, not answer quality on lossy `Q4_0` pages. See [docs/evidence/v4_agentx_economics/README.md](docs/evidence/v4_agentx_economics/README.md) and [docs/evidence/v4_agentx_economics/SCOREBOARD_27B_3WAY_SUMMARY.md](docs/evidence/v4_agentx_economics/SCOREBOARD_27B_3WAY_SUMMARY.md).

## Routing Into `docs/` and Deep Audits

| Topic | Authoritative File |
|---|---|
| `Qwen4` `8/12/24/96 GB` recipes, Paged-PLE, QSA Widen-on-Fail | [docs/QWEN4_QUICKSTART.md](docs/QWEN4_QUICKSTART.md) |
| Evidence index, scope tags, `SHA256SUMS.txt` manifests | [docs/evidence/README.md](docs/evidence/README.md), [docs/evidence/foveated/README.md](docs/evidence/foveated/README.md) |
| 25-card physical GPU sweep and `8 GB` limits | [docs/consumer_gpu_911_benchmarks.md](docs/consumer_gpu_911_benchmarks.md) |
| Host-enforced multimodal safety and injection audits | [docs/POISONED_SKILL_LEDGER_TEST.md](docs/POISONED_SKILL_LEDGER_TEST.md), [docs/VISUAL_INJECTION_LEDGER_TEST.md](docs/VISUAL_INJECTION_LEDGER_TEST.md) |
| `Plato's Key` paper, contact sheets, and LoRA guides | [PAPER.md](modules/zero_gradient_omni_modal_grafting/PAPER.md), [COMPARISONS.md](modules/zero_gradient_omni_modal_grafting/COMPARISONS.md), [docs/LORA_EXPLAINER.md](docs/LORA_EXPLAINER.md) |
| Zero-Chrome Agentic UX (`Alpha`) and Switchboard | [docs/ZERO_CHROME_AGENTIC_UX.md](docs/ZERO_CHROME_AGENTIC_UX.md) |
| Full verbatim caveats, `F1`-`F7` falsifications, API/build flags | [AGENT.md](AGENT.md), [README_AGENTS.md](README_AGENTS.md) |
