> Run report as written at the time of the run. The scoped statement of this result, with its limits, is section 11 of [../README.md](../README.md).

# Gold Proof #2: Matched 1x RTX PRO 6000 Blackwell Official SemiAnalysis AgentX Comparison

- **Queue item:** `#1721` (`gold-proof-2-agentx-matched-external-engines-20261130`)
- **Hardware:** 1x NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GiB VRAM, `sm_120a`, workstation GPU 1 UUID `GPU-[redacted]`), isolated from GPU 0 (RTX 3090) and local_4090 (RTX 4090).
- **Client harness:** Official `agentx-harness==1.0.14` (`aiperf`) on client-host CPU-only (`CUDA_VISIBLE_DEVICES=""`, `8t / 48G`) over `127.0.0.1` SSH reverse tunnel.
- **Workload:** Full unfiltered `semianalysis_cc_traces_weka_062126` (`393/393` traces), `900s` profiling duration, `c=4`, `seed=42`, `--warmup-grace-period 1800`, zero `--unsafe-override`, `ignore_eos=true` pre-verified on every server.

## Comparison A: Exact Same Model `Inkling-2-Mini`

| Metric | `atlas-ingine` (NVFP4, FP8 KV, 44 GiB VRAM park, `att-49b5d2bf`) | `llama.cpp-inkling2-mini` (Q8_0 GGUF, `-no-kvu` 4x524K slots, `q8_0` KV, FA=on) | Ratio (`atlas-ingine` / `llama.cpp`) |
|---|---|---|---|
| **Official `submission_valid`** | **`true`** (TTFT cov `99.0%`, ITL cov `100.0%`) | **`false`** (`insufficient_profile_metric_coverage`: TTFT `33.2%`, ITL `68.0%`) | PASS vs FAIL |
| **Completed OK / Err** | **`189 / 189`** (`0` err, `0` OSL mismatch) | **`49 / 49`** (`0` err, `0` OSL mismatch) | **3.86x** |
| **Output Throughput** | **`166.10 tok/s`** | **`9.74 tok/s`** | **17.05x** |
| **Total Throughput** | **`20,015.25 tok/s`** | **`2,356.25 tok/s`** | **8.49x** |
| **Per-User Speed (avg / p50)** | **`350.70 / 350.74 tok/s/user`** | **`45.80 / 47.70 tok/s/user`** | **7.66x / 7.35x** |
| **TTFT p50 / p99** | **`382.3 ms` / `83,246.5 ms`** | **`3,161.6 ms` / `19,646.0 ms`** (only `<=72K` finished in profiling) | **8.27x lower p50** |
| **ITL p50 / p99** | **`2.85 ms` / `5.04 ms`** | **`20.96 ms` / `1,753.15 ms`** | **7.35x / 347.9x lower** |
| **Prefix Cache Hit %** | **`94.02%`** | **`93.71%`** | Matched (`-0.31 pp`) |
| **Max Profiling ISL** | **`495,859` tokens** | **`72,041` tokens** (433K/315K primers finished in warmup; long turns stalled past 900s cutoff) | **6.88x** |
| **Mean GPU Util / Peak Power** | `65.02%` / `505.6 W` | `95.52%` / `405.1 W` | — |
| **Peak VRAM** | **`74.55 GiB`** (`76,341 MiB`) | **`87.60 GiB`** (`89,702 MiB`) | **-13.05 GiB** |
| **Peak Host RSS / HWM** | **`1.60 GiB`** (`1,639.8 MiB`) | **`4.18 GiB` RSS / `4.26 GiB` HWM** (`9.31 GiB` cgroup) | **2.61x lower** |

### Fairness & Quantization Disclosures (Comparison A)
- **GGUF selection:** `Inkling-2-Mini-Maya-L-NVFP4.gguf` (17 GiB) failed `llama.cpp-inkling2-mini` loading (`check_tensor_dims: tensor 'blk.24.attn_q.weight' not found`). `Inkling-2-Mini-Q8_0.gguf` (26.05 GiB) is the strongest valid GGUF on disk.
- **Anti-sandbagging tuning for `llama.cpp`:** Initial `-kvu` (1M unified KV) caused `n_kv` to expand across all 4 slots once slot 0 reached 433K (`2,453.8s = 176.6 tok/s`; slot 1 dropped to `107.8 tok/s`). Switching to `-no-kvu -c 2097152 -np 4 -ub 256 -ctk q8_0 -ctv q8_0 -fa on -cb` gave `llama.cpp` four independent `524,288`-token VRAM slots (`86.75 GiB` static allocation, `93.71%` observed cache hit rate, `95.52%` mean GPU utilization). A prior `-no-kvu` run with `--cache-idle-slots` reached `42/44` warmup before attempting a `9,421 MiB` host-RAM slot dump and OOMing a `10 GiB` cgroup; disabling redundant host serialization (`--cache-ram 0 --no-cache-idle-slots --ctx-checkpoints 4`, `--mem 16`) kept host RSS at `4.18 GiB` through the full 900s profiling window.
- **Mechanism of gap:** `llama.cpp`'s `inkling2.cpp` explicitly materializes the `[n_kv, n_ubatch, 24]` FP32 relative-bias tensor (`kq_b`) per attention visit, causing `O(N^2)` HBM traffic on long prefills (`433K` took `2,453.8s` in `-kvu`, `~1,800s` in `-no-kvu`; `315K` took `1,540.7s` = `204.5 tok/s` vs `atlas-ingine`'s fused FlashAttention `433K` in `70.59s` = `6,138 tok/s`).

## Comparison B: Shared Public Model `Qwen3.8-27B` (`Qwen3_5ForConditionalGeneration`)

| Metric | `SGLang 0.5.9` (`Qwen3.8-27B`, online FP8 + FP8 KV 837K + 160 Mamba radix slots + 589K ctx + Triton Blackwell + CUDA graphs) | `atlas-ingine` (`qwen38-dense` Phase 1, `Qwen3.8-27B-NVFP4`, `262K` cap) | `vLLM 0.16.0` |
|---|---|---|---|
| **Official `submission_valid`** | **`false`** (`insufficient_profile_metric_coverage`: TTFT `83.9%`, ITL `91.8%` < `95%`) | **Aborted at warmup turn 1** (`ProfileAborted`: >262K trace rejected by hard `max_ctx <= 262,144` cap) | **Unsupported** (no `Qwen3_5ForConditionalGeneration` in `vllm` `ModelRegistry`) |
| **Completed OK / Err** | **`54 / 54`** (`0` err, `0` OSL mismatch) | `0` profiling reqs unfiltered (see 262K diagnostic below) | N/A |
| **Output Throughput** | **`12.35 tok/s`** | — | N/A |
| **Total Throughput** | **`3,480.83 tok/s`** | — | N/A |
| **Per-User Speed (avg / p50)** | **`15.50 / 17.05 tok/s/user`** | `36.9–38.9 tok/s` (smoke decode) | N/A |
| **TTFT p50 / p99** | **`1,735.9 ms` / `404,378.7 ms`** (`404.4s` p99 eviction stall) | `49,134` tok prefill = `396.0s` (`124.1 tok/s`); `65,791` tok = `561.3s` (`117.2 tok/s`) | N/A |
| **ITL p50 / p99** | **`58.66 ms` / `376.94 ms`** | — | N/A |
| **Prefix Cache Hit %** | **`67.26%`** (server log: `9.58M / 14.24M` prefill tokens; API `cached_tokens` null) | Single-slot only (`park_mb=0`, no multi-conversation parking in Phase 1) | N/A |
| **Max Profiling ISL** | **`465,604` tokens** | Hard cap `262,144` tokens (`max_position_embeddings`) | N/A |
| **Peak VRAM** | **`84.98 GiB`** (`87,022 MiB`) | **`37.83 GiB`** (`38,736 MiB`) | N/A |
| **Peak Host RSS / HWM** | **`5.25 GiB` RSS / `8.28 GiB` HWM** (`16.0 GiB` cgroup) | **`0.97 GiB` RSS / `1.00 GiB` HWM** | N/A |

### Fairness & Compatibility Disclosures (Comparison B)
- **Quantization:** `SGLang 0.5.9` rejects ModelOpt `MIXED_PRECISION` (`FP8` linear attention + `NVFP4` MLP) checkpoints (`modelopt_quant.py:1053`), so SGLang served the exact same `Qwen3.8-27B` model from its HF BF16 weights using online FP8 weight quantization (`--quantization fp8`, `29.54 GB`) + FP8 KV (`--kv-cache-dtype fp8_e4m3`, `837,621` tokens) + `160` Mamba radix slots + `SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 --context-length 589824` + `--attention-backend triton` + CUDA graphs.
- **`atlas-ingine` `qwen38-dense` Phase 1 limitation:** Unlike the flagship `Inkling-2-Mini` backend (`2M` ctx, Elastic Arm3, `44 GiB` VRAM park, `12,204 tok/s` prefill at 65K), the Phase 1 `qwen38-dense` backend enforces `max_ctx <= 262,144`, `max_batch=1`, `park_mb=0` (single-slot cache), and runs unoptimized long prefill at `117–124 tok/s` (projected `~6h` for `c=4` 44-request warmup even on a 262K-filtered subset).
- **`vLLM 0.16.0`:** Verified directly from `vllm.model_executor.models.registry.ModelRegistry.get_supported_archs()` in `~/venv` — supports `Qwen3ForCausalLM` / `Qwen3NextForCausalLM`, not `Qwen3_5ForConditionalGeneration` (zero architectural overlap with `atlas-ingine` supported model families).
