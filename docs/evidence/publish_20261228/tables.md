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
