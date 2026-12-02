# AgentX Same-Model Scoreboards (`Qwen3.8-27B` & `Inkling-2-Mini`)

*Scope: WHOLE MODEL, MEASURED · EXTERNAL BENCHMARK (`agentx-harness==1.0.14`, `semianalysis_cc_traces_weka_062126`, `c=4`, seed `42`, `--warmup-grace-period 1800`, zero `--unsafe-override`).*

---

## 1. `Qwen3.8-27B` (`NVFP4`) — Three Valid Engines on Identical Weights (`1× RTX PRO 6000 Blackwell`)

### Matched Test Contract

- **Weights (identical checkpoint across all three valid arms):** `Qwen3.8-27B-NVFP4` (`20.42 GiB` safetensors, `Qwen3_5ForConditionalGeneration`, NVIDIA ModelOpt `MIXED_PRECISION`: NVFP4 MLP + FP8 E4M3 attention and Gated DeltaNet).
- **Hardware:** `1× NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (`95.59 GiB` / `97,887 MiB` VRAM, `sm_120a`, CUDA `13.4`), external CPU AgentX load driver.
- **Context limit:** `589,824` tokens (`900 s` profiling window after `44`-request warmup).

### Results Table

| Engine | KV & Cache Configuration | `submission_valid` | Profiling Reqs (`900 s`) | Output tok/s | Total tok/s | TTFT avg / p50 / p99 (ms) | ITL p50 / p99 (ms) | Per-User p50 (tok/s) | Peak VRAM | Host RAM (RSS / cgroup) | Scored Power (`tok/s/W`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`SGLang 0.5.23`** | FP8 E4M3 KV (`1.055M` tok) + 200-slot Mamba Radix cache | `true` | `88` | **`69.83`** | **`9,645.18`** | `1,792.9` / `617.7` / `26,750.6` | `19.36` / `66.59` | `51.65` | `89.95 GiB` | `20.03 GiB` / `16.00 GiB` | `431.40 W` (`0.1619`) |
| **`Atlas-Ingine` (`PR #127`, `403c5dbe` / `main@419f888`)** | Native FP8/TF32 prefill + GPU-direct Thermal Q4 rehydration & CRC32C (`48 GiB` VRAM park) + B=4 CUDA-graphed decode + dynamic chunk cadence | `true` (`100.0%` / `100.0%`) | `64` (`+44` warmup in **`410.15 s`**) | `23.41` | `4,884.93` | `24,487.4` / `4,442.2` / `411,366.8` | `56.13` / `98.79` | `17.82` (`mean 19.2`) | **`87.15 GiB`** (`87.03` scored) | **`3.52 GiB` / `11.52 GiB`** | **`390.31 W`** (`0.0600`) |
| **`vLLM 0.34.0`** | BF16 KV (`FLASH_ATTN` v2, `--no-enable-flashinfer-autotune`) | `true` | `62` | `19.04` | `4,411.58` | `9,262.6` / `454.8` / `181,604.4` | `26.90` / `266.34` | `37.17` | `89.49 GiB` | `5.65 GiB` / `16.00 GiB` | `473.78 W` (`0.0402`) |
| *Historical ref: `SGLang 0.5.9`* | Online FP8 from BF16 + FP8 KV (`837K` tok), 160 Mamba radix slots, `589K` ctx (Triton) | `false` (`83.9%` cov.) | `54` | `12.35` | `3,480.83` | `24,142.3` / `1,735.9` / `404,378.7` | `58.66` / `376.94` | `17.05` | `84.98 GiB` | `5.25 GiB` / `16.00 GiB` | `421.72 W` (`0.0293`) |

*All three valid engines recorded `0.00%` error rate and `0` OSL mismatches across profiling turns. `SGLang 0.5.23` multi-process RSS (`20.03 GiB` startup peak, `8.51 GiB` scored window) double-counts shared memory across workers; systemd cgroup peak (`16.00 GiB`) counts unique physical pages.*

### `Atlas-Ingine` `Qwen3.8-27B` Progression (`Phase 2 -> Phase 5`)

| Build | Commit | Result on Official AgentX `c=4 900 s` | Peak VRAM | Primary Bottleneck Resolved / Exposed |
|---|---|---|---:|---|
| Phase 2 | `37620b64` | Failed in warmup (req 5 host OOM; `0%` prefix reuse `>24K`) | `25.85 GiB` | Verified `O(N)` Thermal KV to `434K` tok (`906–951 tok/s`); exposed host RSS leak, `gridDim.y > 65,535`, and missing `>24K` parking. |
| Phase 2.5 (`PR #119`) | `cf3313b3` | Stopped in warmup (`10` turns, `0` OOM, `0%` cache hit) | `31.63 GiB` | Eliminated host OOM and `gridDim.y` aborts; exposed 4-way host-RAM LRU thrashing and single-tip checkpointing (`S - 24`). |
| Phase 3 (`PR #123`) | `506e3d01` | `submission_valid=false` (`31` reqs, `8.87` out tok/s, `78.6%/82.5%` cov., `415.46 W`, `ITL p50/p99 24.24/25.62 ms`) | `80.20 GiB` | Tier-0 VRAM park + `4K` intermediate GDN checkpoints achieved `85.91%` overall reuse, but `--max-batch 1` head-of-line blocking broke `>=95%` window coverage. |
| Phase 4 (`PR #124`) | `6daeea3c` (`e6f1d02`) | `submission_valid=true` (`60` reqs, `13.72` out / `3,974.88` total tok/s, `71.98%` prof / `84.67%` overall cache read, `329.30 W`) | `86.72 GiB` | Flat `O(N)` cold prefill (`2,518–2,805 tok/s` through `465,646` tok), `-47.0%` warmup (`572.2 s` vs. `vLLM` `684.7 s`), and chunked SRPT interleaving cleared `>=95%` coverage. |
| **Phase 5 (`PR #127`)** | `403c5dbe` (`419f888`) | **`submission_valid=true`** (`100%/100%`, `64` reqs, **`23.41`** out / **`4,884.93`** total tok/s, `76.81%` prof / `85.42%` overall cache read, `390.31 W`) | `87.15 GiB` | `+70.6%` output throughput (`+22.9%` faster than `vLLM 0.34.0`), fastest warmup of all 3 engines (`410.15 s` vs. `SGLang` `464.93 s`), `2.70×` tighter ITL p99 (`98.79` vs. `266.34 ms`), and `2.05×` faster parked restore (`2.055 s` median). |

### Where `Atlas-Ingine` Leads and Trails on `Qwen3.8-27B`

- **Leads `vLLM 0.34.0` on eight axes (same weights, same card) and posts fastest warmup of all three engines:**
  1. Output & total throughput: `23.41` output / `4,884.93` total tok/s vs. `vLLM` `19.04` (`+22.9%`) / `4,411.58` (`+10.7%`).
  2. Tail decode latency (`ITL p99`): `98.79 ms` vs. `vLLM` `266.34 ms` (`2.70×` tighter).
  3. Warmup wall time: `410.15 s` — fastest of all three engines (`1.13×` faster than `SGLang 0.5.23` `464.93 s`, `1.67×` faster than `vLLM` `684.72 s`).
  4. Scored-window power & efficiency: `390.31 W` (`0.0600 tok/s/W`, `1.49×` `vLLM` `0.0402 tok/s/W` at `-83.47 W`; `-41.09 W` below `SGLang` `431.40 W`).
  5. Host memory & VRAM: `3.52 GiB` peak RSS / `11.52 GiB` cgroup (`-4.48 GiB` vs. `vLLM`/`SGLang` `16.00 GiB`) and `87.03 GiB` scored / `87.15 GiB` peak VRAM (`-2.34 GiB` vs. `vLLM`, `-2.80 GiB` vs. `SGLang`).
  6. Dec 2026 owned-card break-even (`BE50`): `$16.02/1M` vs. `vLLM` `$20.01/1M` (`-$3.99/1M`).
- **Remaining gaps (Phase 6 targets vs. `SGLang 0.5.23` and `vLLM` median latencies):**
  1. Cold long-context prefill (`2,634–3,446 tok/s`) remains `~2.5–3.0×` slower than `SGLang 0.5.23` (`~8,000–10,000 tok/s`), leaving `TTFT p99` at `411.4 s` when `335K–465K` cold prompts arrive concurrently.
  2. Tier-0 VRAM GPU-direct Thermal restore + delta prefill (`2.055 s` median, down `2.05×` from `4.21 s`) keeps median TTFT at `4,442 ms` vs. `455 ms` (`vLLM`) and `618 ms` (`SGLang`).
  3. Batched `B=4` CUDA-graphed decode (`56.13 ms` ITL p50 / `17.82 tok/s/user`) still trails `vLLM` (`26.90 ms` / `37.17 tok/s/user`) and `SGLang 0.5.23` (`19.36 ms` / `51.65 tok/s/user`, `69.83` aggregate output tok/s).

---

## 2. `Inkling-2-Mini` (`NVFP4`) — Single-Card Silicon Ladder (`PRO 6000`, `RTX 4090`, Rented `B300`)

### Official AgentX `c=4` Runs

| Hardware & Duration | Engine & Precision | `submission_valid` | Reqs | Output / Total tok/s | Per-User avg (tok/s) | TTFT p50 / p99 | ITL p50 / p99 | Max ISL (tok) | Peak VRAM | Scored Power (`tok/s/W`) | 50%-Use BE (`/1M` out) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`1× RTX PRO 6000` (`900 s`)** | `Atlas-Ingine` (`NVFP4`, dense `<=589K` + `44 GiB` VRAM park) | `true` | `189/189` | **`166.10` / `20,015`** | `350.7` | `382 ms` / `83.2 s` | `2.85` / `5.04 ms` | `495,859` | `74.55 GiB` | `362.66 W` (`0.458`) | `$2.24` |
| **`1× RTX PRO 6000` (`3,600 s`)** | `Atlas-Ingine` (`NVFP4`, same flags) | `true` | `463/482` | `157.10` / `21,489` | `328.7` | `1,072 ms` / `76.6 s` | `3.06` / `5.47 ms` | `584,995` | `74.54 GiB` | `400.00 W` (`0.393`) | `$2.39` |
| **`1× RTX 4090` (`3,600 s`, local)** | `Atlas-Ingine` (`NVFP4`, `65K` GPU + Q4_0 host RAM) | `true` | `291/291` | `87.11` / `11,649` | `172.2` | `12,327 ms` / `140.9 s` | `7.67` / `9.29 ms` | `538,521` | `21.57 GiB` | `231.24 W` (`0.377`) | **`$1.29`** |
| **Rented `1× B300 SXM6 AC` (`900 s`)** | `Atlas-Ingine` (`cf3313b3`, `sm_103a`, `NVFP4`, `<=589K`) | `true` | `144/144` | `140.23` / `18,254` | **`400.2`** | **`268 ms`** / `50.3 s` | **`2.43`** / `5.97 ms` | `500,992` | `93.57 GiB` | `416.12 W` (`0.337`) | `$43.52` (rental) |
| *`1× RTX PRO 6000` (`900 s`)* | *`llama.cpp` branch `d7cb78c` (`Q8_0`)* | `false` (`33.2%`) | `49` | `9.74` / `2,356` | `45.8` | `3,162 ms` / `19.6 s` | `20.96` / `1,753 ms` | `72,041` | `87.60 GiB` | `363.54 W` (`0.027`) | `$38.29` |

*Notes:*
- Full raw exports for the `RTX 4090`, `RTX PRO 6000`, and `llama.cpp` runs are hash-pinned in [docs/evidence/foveated/README.md](../foveated/README.md).
- On the rented `NVIDIA B300 SXM6 AC` (`268.6 GiB` HBM3e, `$10.9847/hr` paid rent), `c=4` low-concurrency replay under-filled the GPU (`67.66%` mean scored utilization), producing `$21.76/1M` at `100%` duty (`$43.52/1M` at `50%` duty). Those numbers are not peak B300 capacity.

### Matched Same-Silicon `1× B300` Multi-Turn Head-to-Head (`8K–32K` Turn-0 + 3 Follow-Ups)

Because `llama.cpp` (`d7cb78c`, `Q8_0`) projected `55–68 min` for the `44`-request AgentX warmup on `B300` (`O(N^2)` prefill decay from `1,174 tok/s` at `20K` to `514 tok/s` at `164K`), both engines were also compared head-to-head on `1× B300` across `16` zero-idle-gap turns (`8K`/`16K`/`24K`/`32K` Turn-0 + 3 cached `+1.5K` follow-ups × `512` `ignore_eos=true` OSL = `8,192` output tokens, zero-handicap FP16 KV for `llama.cpp`):

| Engine on `1× B300 SXM6 AC` | Wall (s) | Output (tok/s) | Total (tok/s) | Follow-Up Cache Hit | Scored Mean Power | Peak VRAM | `tok/s/W` | Rental $/1M (100% duty) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Atlas-Ingine` (`cf3313b3`, `sm_103a`)** | `23.59` | **`347.27`** | **`15,526.5`** | `93.08%` | `521.86 W` | `31.03 GiB` | **`0.6655`** | `$8.79` |
| `llama.cpp` (`d7cb78c`, `f16` KV, `ub=1024`) | `146.71` | `55.84` | `2,530.1` | `92.29%` | `393.04 W` | `190.90 GiB` | `0.1421` | `$54.64` |
| **Ratio (`Atlas-Ingine / llama.cpp`)** | `6.22×` faster | `6.22×` | `6.14×` | matched | `1.33×` higher draw | `6.15×` smaller | `4.68×` | `6.22×` lower |

`Atlas-Ingine` drew `1.33×` more power because it sustained `95.3%` GPU utilization rather than stalling on scalar KV scans (`88.7%`), while delivering `4.68×` more output tokens per Joule. On a longer `30K–123K` (`1.30M`-token) `c=4` test on the same card, `Atlas-Ingine` finished all `16` requests in `47.55 s` (`172.27` output / `27,509` total tok/s, `34.99 GiB` VRAM), whereas `llama.cpp` hit the `300 s` HTTP timeout inside the `122.7K` Turn-0 prefill.
