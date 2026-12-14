# Atlas-Ingine

Built on open-source inference, quantization, and verification work by independent developers, researchers, and upstream communities; thank you to everyone listed in [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md).

`atlas-ingine` is an Apache-2.0 local C++/CUDA inference server (`ingine-serve`) with OpenAI-compatible (`/v1/chat/completions`) and Anthropic Messages-compatible (`/v1/messages`) endpoints, forked from [satellitedown/ingine](https://github.com/satellitedown/inkling-2-mini-abliterated-ingine). It serves `Inkling-2-Mini`, `Qwen3.8-27B`, and `Qwen4-35B-A3B` directly on NVIDIA GPUs from `6 GB` to `96 GB` (Pascal through Blackwell, plus rented `B300`) without a Python serving wrapper or cloud API fees. Alongside text and vision serving, the repository includes host-enforced SQLite `Verified Ledger` gating, paged/Thermal KV long-context memory, and zero-gradient `Plato's Key` adapters.

## Quickstart

```sh
# Linux x86_64 one-line installer (RTX 3090, 4090, 5090, RTX PRO Blackwell)
curl -fsSL https://raw.githubusercontent.com/Atlas3DSS/atlas-ingine/main/get.sh | bash -s -- --auto
# Or clone and auto-detect any supported 6-96 GB NVIDIA GPU
git clone https://github.com/Atlas3DSS/atlas-ingine.git && cd atlas-ingine
./atlas-setup
```

## Documentation Tiers

- **5-minute walkthrough:** [START_HERE.md](START_HERE.md) (CPU-only `Plato's Key` demo and local GPU setup)
- **Operator guide:** [CENTAUR.md](CENTAUR.md) (hardware tiers, models, serving workflow, core modules, and `docs/` map)
- **Full evidence and falsification register:** [AGENT.md](AGENT.md) (verbatim benchmarks, caveats, and `F1`-`F7` table; extended build/API reference in [README_AGENTS.md](README_AGENTS.md))
- **Credits and license:** [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md), [LICENSE](LICENSE), [NOTICE](NOTICE)

## What We Cannot Say

- `certifies_zero_unknowns: false`. Passing tests, checksums, or benchmark cohorts do not certify absence of unmodeled failure modes or numeric regressions.
- No universal hallucination, safety, or OS-sandbox guarantee: closed-book `0.0%` hallucination on `AA-Omniscience` (`N=300`) came from `297/300` abstentions; the external `Verified Ledger` arm (`N=60`) had `46.15%` hallucination on its `13/60` misses; the host gate passed one in-cap `$5.00` spend and is not an OS sandbox.
- `get.sh` supports Linux `x86_64` on NVIDIA `sm_86`/`sm_89`/`sm_120a` only. Windows 11 MSVC (`PR #152`), ROCm HIP, multi-GPU `TpBatchGenerator`, `GLM-5.3-Flash`, and `DeepSeek-V4.1` lack live multi-turn serving parity benchmarks, and `12 GB` `Qwen4-35B` fits were verified via VRAM caps or CPU offload on `24-32 GB` cards rather than physical `12 GB` GPUs.
- `100M` and `26.2M` Thermal KV runs used synthetic streams in standalone binaries (`ingine-serve` caps HTTP requests at `2,097,152` tokens), and several quoted numbers come from unmerged builds or narrow cohorts. Read [AGENT.md](AGENT.md) for the complete verbatim limitation and falsification register.
