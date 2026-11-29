# Community report: RTX 5060 Laptop (8 GB) on Windows + WSL2 works

## Hardware
Alienware 15, NVIDIA GeForce RTX 5060 Laptop GPU (8,151 MiB), driver 610.74, 32 GB RAM, Windows with WSL2 Ubuntu 24.04 (WSL memory raised to 24 GB).

## Path followed
README_AGENTS.md onboarding, `./atlas-setup --plan`, `bash scripts/install.sh --build-only`, then `./atlas-setup --cli --yes --tier small`. The auto-tuner picked `inkling-2-mini-exl3-9g`, a 65,536-token context, vision off, drafting off and `--atlas-6g`.

## Results
Nov 29, 2026, commit df35094:
- The build succeeded.
- `/health` is ok.
- A test chat prompt answered correctly.
- The chat UI loads from the Windows browser.
- Peak GPU memory was 5,708 of 8,151 MiB.
- On native Windows, the CPU Plato's Key demo passed (key 0.9998 vs shuffled -0.0030) and all 5 loader unit tests passed.

## Snags
- `hf` wasn't on PATH during the model download, so I reran the documented `hf download` from the tools environment.
- The first `atlas-setup --yes` exits until the engine is built, as documented.
- I did not measure tokens per second on this laptop.

## Scope
One machine, one install. This is not a benchmark. It shows only that the WSL2 path works on a laptop 5060.
