<!-- ATLAS_BENCH_START -->
## Verified Atlas Benchmarks (`time == now`, Deterministic Publish Bundle)

> Every table row below is generated deterministically from Host-verified `atlas.public_publish_element.v1` receipts (`certifies_zero_unknowns = false`). Pending categories show zero fabricated numbers until their verified receipt lands.

### 1. Monotonic Requant Pareto (`quant_pareto`, >= 2 Labeled External Baselines)

_Pending verified `quant_pareto` element landing._

### 2. 10-Year NVIDIA Silicon 5M-Token Ladder (`silicon_5m_ladder`)

| Year | GPU | SM Arch | Score | Highest Clean Scale | Active VRAM (GiB) | Parked RAM (GiB) | Decode tok/s (Min / Med / Max) | Runtime Owner | Receipt SHA-256 |
|---:|---|---|---:|---|---:|---:|---:|---|---|
| 2020 | NVIDIA GeForce RTX 3090 (`rtx3090_sm86`) | `sm_86` | 138/144 | `2M` | 18.92 | 43.21 | 80.8 / **82.6** / 85.0 | `atlas_ingine_core_cuda` | `8e3e7d547e30` |
| 2022 | NVIDIA GeForce RTX 4090 (`rtx4090_sm89`) | `sm_89` | 139/144 | `2M` | 19.05 | 43.21 | 130.4 / **132.3** / 135.6 | `atlas_ingine_core_cuda` | `61dacdb496c2` |

### 3. Per-Arch Verified Clean Kernels (`per_arch_kernels`, strict `err <= 0.06` & fail-closed)

| SM Arch | GPU | Verified Clean Ops | Worst Max Abs Err | Geomean Speedup | Confounded Excluded | Fail-Closed Arch | Receipt SHA-256 |
|---|---|---:|---:|---:|---:|---|---|
| `sm_86` | NVIDIA GeForce RTX 3090 | 3 | 0.001953 | 2.531x | 0 | `true` | `ab41ace10bf8` |

### 4. Catalog Model Family Evaluations (`model_family_eval`)

_Pending verified `model_family_eval` element landing._

---
_Schema: `atlas.public_publish_element.v1` | Contract pin: `snap-021d3823a08006b3a78579dc` | `certifies_zero_unknowns = false`_
<!-- ATLAS_BENCH_END -->
