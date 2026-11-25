# #833 Frozen Backend Plan: Native DeepSeek-V4.1-Flash-1017 on atlas-ingine

- **Work item**: `#833` (P3 -> **DOING**, unblocked by owner 2026-11-25 for Phase 1 CUDA kernel/Gate 1 implementation + Vast.ai qualification; `#849` elastic quant packs added)
- **Agent / Project**: `ds-integration` on project `chemistry`
- **Isolated worktree / Branch**: `/home/orwel/dev_genius/engines/atlas-ingine-deepseek` on `feat/backend-deepseek-v41` (branched from `main` @ `5e9b41d59f860b5e020b9aa64bc489304218b924`)
- **Machine-readable pin manifest**: [`results/deepseek_v41_phase0_pins.json`](../results/deepseek_v41_phase0_pins.json)
- **Phase 0 status**: Signed off by `astartes-maxima` across loader/Engram (`att-71b2e1fb` at `4a516306`), `#821` adoption (`6c95458`), and all host-adapter follow-ups (`att-2b708dd0` at `94ce39d`, reporting `DeepSeekSession::state_bytes()` and `ResidencyReport::host_ram_bytes` accurately as **retained session-buffer capacity** reflecting `std::vector` allocation growth). Shared `#821` CPU `ModelBackend` contract (`b4b7b76a`, `att-22aee74a`) remains frozen with 0-byte diff. Keep `main` and Devbox PRO 6000 untouched.

---

## 0. Architectural Mandate, Elastic Quant Roadmap (`#849`), and External Baselines

### 0.1 Pure-Native C++/CUDA Mandate
- **100% native `atlas-ingine` C++/CUDA execution**: every shipped kernel, multi-quant decoder, KV/CSA compressor, Engram gather, elastic quant path, and backend execution path MUST be first-class native C++/CUDA.
- **Zero fallback shims**: ZERO Python runtime fallbacks and ZERO `llama.cpp`, `vLLM`, or PyTorch runtime shims anywhere in production or verification execution. Reference clones (`llama.cpp-dsv41`, `llama.cpp-pr30817`, HF Python `inference/`) are read-only specification/oracle baselines only.

### 0.2 `#849` Native DeepSeek-V4.1-Flash Elastic Quant Pack Roadmap
Alongside the native DeepSeek-V4.1-Flash-1017 CUDA backend, `#833` includes native **`atlas-ingine` elastic quant packs** (following Inkling-2-Mini's `atlas-12g` / `atlas-10g` / `atlas-8g` / `atlas-6g` tiered pack pattern):
- **Phase 1 multi-quant kernel foundation**: verify bit-exact native C++/CUDA decoders and warp-fused dequant-GEMV/MM across all 10 GGUF/native weight layouts present in the three reference packs (`BF16`, `Q8_0`, `MXFP4`, `IQ4_NL`, `Q5_K`, `Q6_K`, `IQ2_XXS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`) with zero Python/GGML runtime dependencies.
- **Native DeepSeek-V4.1 Elastic Packs (post-Phase 2/3)**:
  - **Dense workstation tier (`96 GB` PRO 6000)**: hot `MXFP4`/`NVFP4` + `Q8_0`/`BF16` dense backbone in VRAM, cold routed experts pinned in host RAM, Engram tables demand-paged via NVMe `mmap`.
  - **Elastic VRAM-constrained packs (`48 GB` / `24 GB` / `16 GB` tiers)**: per-layer mixed precision routed experts (`ATLAS2`/`ATLAS3` & `IQ2_XXS`/`IQ2_S`/`IQ3_XXS`/`MXFP4`), `Q8_0`/`Q6_K`/`Q5_K` attention/shared projections, quantized CSA compressed KV (`Q4`/`FP8` where KL-audited within threshold), and `IQ4_NL` / `Q8_0` mmap Engram tables.
- **Publication gate**: after passing `astartes-maxima` verification & sign-off, push all verified elastic packs to Hugging Face under **`https://huggingface.co/Atlas3D/...`** (verified HF org; GitHub stays `Atlas3DSS/atlas-ingine`) and add direct HF download links in `Atlas3DSS/atlas-ingine` `README.md` (matching commit `5e9b41d`). Keep `main` untouched until sign-off.

### 0.3 External Baseline & Kernel Study Policy (Project Maya & StrataEngine)
- **External baselines required in benchmarks**: include **Project Maya** and **StrataEngine** alongside `llama.cpp-dsv41`, `llama.cpp-pr30817`, and upstream `ingine` in every DeepSeek-V4.1 benchmark report (labeling hardware, quant format, context length, thinking mode, and concurrency separately).
- **Kernel & bandwidth techniques under study**:
  - From **StrataEngine** (MIT audit `strata_v0219_claims_and_kernel_audit.md`): multi-projection fused GEMVs (`wq_a+wkv`), fused MoE reduce + residual add, 2-stage Cauchy-Schwarz screened BF16 unembed (`129,280` vocab argmax exactness), load-time FP16/BF16 layout normalization, and persistent W4A4/FP8 Tensor Core MoE — strictly **avoiding** Strata's `<=2K`-only non-Flash workspace blowup, silent `max_ctx` clamping, and identical-slot MoE benchmarking errors.
  - From **Project Maya**: low-bit `IQ2`/`IQ4_NL`/mixed-quant MoE packing, multi-tier memory-bandwidth optimization, and cache-compression layouts validated under strict KL/perplexity parity.

---

## 1. Preserved Reference & Pinned Checkpoints

### 1.1 Known-Good Behavioral Anchor (`answers-Q8.jsonl`)
- **Handoff & corpus**: `/home/orwel/dev_genius/experiments/dsv41-quincy/HANDOFF.md` (`sha256: 92b360a0...`) and `quality/prompts.jsonl` (`sha256: cb26e54e...`, 30 prompts: `p01..p10` polymer, `p11..p20` labtech, `c01..c10` coding).
- **Clean non-speculative greedy baseline**: `/home/orwel/dev_genius/experiments/dsv41-quincy/quality/answers-Q8.jsonl` (`sha256: e5952192...`), generated during Run 8h on `llama.cpp-dsv41` (`cbd3e85c6c96ee1e375084f67a358c599d70bd59`, `mrfakename-Q8_0` pack) with `--no-think`, `temperature = 0.0`, `max_tokens = 1200`, speculation **off**:
  - 30 completions: `finish_reason = "stop"` (22) and `"length"` capped at 1200 tokens (8: `p07, p09, p10, p11, p17, p18, c03, c06`).
  - `prompt_n = 32..78`, `predicted_n = 257..1200`, observed `5.69..9.13 tok/s`.
  - MTP-SWEEP legs (`llama.cpp-dsv41-mtp`, `701fc434`) stay excluded from base-decode parity per `HANDOFF.md` (draft alters near-tie greedy continuations after 82–256 chars in Run 13).

### 1.2 Pinned Checkpoints & Architecture Variants

| Role | Pack / Path | Schema | Shards / Tensors | Footprint Breakdown |
|---|---|---|---:|---|
| **Primary Baseline** | `mrfakename-Q8_0`<br>`/home/orwel/dev_genius/models/gguf/dsv41/mrfakename-Q8_0` | Schema A (`deepseek41.engram.*`) | 10 shards / 1,046 | **507.95 GB** total tensor data (`208.90 GB` Q8_0 Engram shards 8–9 + `288.78 GB` MXFP4 routed experts + `10.27 GB` Q8_0/BF16/F32 dense backbone) |
| **Compat Variant B (Schema B + Mixed Quant)** | `Mix-256G` (`abliterated`)<br>`/mnt/storage/models/Mix-256G` | Schema B (`deepseek41.ple.*` concatenated PLE + explicit source layers) | 7 shards / 1,043 | **346.37 GB** total tensor data (`110.60 GB` IQ4_NL `per_layer_token_embd` + `228.01 GB` mixed MXFP4/IQ3_XXS/IQ3_S/IQ2_S experts + `7.76 GB` Q8_0/Q6_K/Q5_K/F32/BF16 dense) |
| **Compat Variant A (Small-VRAM Footprint)** | `acrogenesis-IQ2_XXS`<br>`/home/orwel/dev_genius/models/gguf/dsv41/acrogenesis-IQ2_XXS` | Schema A (`deepseek41.engram.*`) | 10 shards / 1,046 | **359.31 GB** total tensor data (`208.90 GB` shared Q8_0 Engram symlinks + `140.14 GB` IQ2_XXS experts + `10.27 GB` Q8_0/BF16/F32 dense) |
| **Phase 4 Draft (Optional)** | `DeepSeek-V4.1-Flash-1017-MTP-Q8_0.gguf` | `arch = dflash` | 1 shard / 78 | **7.97 GB** (3 MTP layers, `dspark_block_size = 5`, `128` MXFP4 experts/top-`3`) |
| **HF Config / Tokenizer / Encoding** | `/mnt/storage/models/DeepSeek-V4.1-Flash-1017` | HF `deepseek_v41` | metadata + partial shards 44–46 | Pinned `config.json` (`8be45ce0...`), `tokenizer.json` (`c90dfa01...`), `tokenizer_config.json` (`6ac8c8dc...`), `encoding/encoding.py` (`13231c59...`), `inference/{engram,model}.py` |

Exact per-shard file metadata, Mix-256G `.verified.json` hashes, IQ2 `SHA256SUMS`, and golden SHA-256 pins are frozen in [`results/deepseek_v41_phase0_pins.json`](../results/deepseek_v41_phase0_pins.json).

---

## 2. Shared `ModelBackend` Host Interface & Cross-Project Alignment (`#821`, `#827`, `#835`)

Per `astartes-maxima`'s `#821` Phase 0 host contract ruling and freeze (`b4b7b76a`, `att-22aee74a`):
- **Shared header adopted**: Byte-identical `native/include/ingine/model_backend.h` and `native/src/engine/model_backend.cpp` (`att-22aee74a`) adopted without altering `ingine::model::Generator` (`native/include/ingine/generator.h`). DeepSeek implementation lives in `native/src/model/deepseek/` (`backend.{h,cpp}` for `DeepSeekHostBackend` / `DeepSeekSession`) and `native/tests/deepseek/`.
- **Cross-family interface alignment (`#834` GLM-5.3-Flash)**: Coordinates with `glm-integration` (`feat/backend-glm53 @ 54ba7b81`) on shared host contract requirements: polymorphic multi-shard GGUF/Safetensors with full-shard SHA-256 verification, opaque per-family state + fail-closed `#827` cache identity & exact token-ID prefix check, tiered `ResidencyReport` (VRAM/RAM/NVMe/RSS in GB & GiB), family-dispatched tokenizer/chat/stream parsers, fail-closed capability checks before mutation, and `#835` HAL device op ownership.
- **Preserve Generator & Slot Semantics**: Host owns pinned profile selection, admission, scheduling, cancellation, and HTTP/SSE OpenAI compatibility. Backend owns weights, prefill/decode execution, opaque per-session state, and exact cache-key equivalence.
- **Fail Before Mutating State**: Unsupported capabilities (multimodal `<｜deepseek_image｜>` inputs until vision tower support lands, speculative draft requests during dense Phase 2 gates, unknown Schema/GGML layouts) MUST return an explicit error before allocating or mutating session/cache buffers.

### 2.1 DeepSeek-V4.1 Family Requirements Supplied to `#821` / `#827` / `#835`
1. **Opaque Session State (`DeepSeekSessionState`)** must retain across multi-turn prefill, chunked decode, and rollback/truncate (`#827` prefix reuse / speculative rejection):
   - `EngramHashSession` rolling compressed token IDs (`hist` with `DEAD` boundary reset markers) so `n_prev = 3` (4-gram) lookback remains bit-identical after checkpoint restore or truncation (`start_pos`).
   - Dual CSA KV state: per-layer sliding-window KV (`W = 128`, all 40 layers) plus shared compressed KV (`compress_ratios` 2 on layers 2–19, 1 on layers 20–39) anchored at `kv_source_layer_ids = [2, 8, 14, 20]`.
   - Lightning Indexer K/Q cache anchored at `index_source_layer_ids = [2, 8, 14, 20, 24, 28, 32, 36]` (`32 heads x 128 dim`, `index_topk = 512`) and candidate block selection metadata anchored at `candidate_source_layer_id = 20` (`block_size = 8`, `top_k_blocks = 2048`).
   - Hyper-Connections `4x` residual stream (`hc_mult = 4`, shape `[tokens, 4, 5120]`) across sublayers, collapsing to `[tokens, 5120]` at layer 39 FFN `pre_mix`.
   - Fix baseline `llama.cpp` checkpoint-restore hazard documented in `task5-mtp/REPORT.md`: replica KV refresh / prefix-cache restore must synchronize ALL `kv_source_layer_ids` and `index_source_layer_ids` rows before updating replica/worker views.
2. **Exact Cache Identity (`#827` Contract)** & **Fail-Closed Verified Loading**:
   - `load_gguf_pack()` in `gguf_reader.{h,cpp}` is **inspect-only** (`is_verified_for_reuse() == false`, empty `shard_set_sha256`); verified model loading and any cache/state reuse require `load_verified_gguf_pack()` passing exact per-shard filenames, byte sizes, schema, variant, tensor count, and full-file SHA-256 digests (`shard_set_sha256` + `weight_manifest_sha256`).
   - A cached session/prefix entry is reusable ONLY if ALL match:
     - Full multi-shard verified GGUF / weight manifest SHA-256s (`shard_digests_verified == true`, non-zero `shard_set_sha256` & `weight_manifest_sha256`) + schema variant (`engram` vs `ple`).
     - Dequant/compute numeric profile & tier placement mode (e.g. VRAM vs Host-RAM dequant precision).
     - Router bias variant (`exp_probs_b` vs `exp_probs_b_vl` image mode), persona/namespace/media identity.
     - `tokenizer.json` + chat rendering mode (`thinking_mode`, `reasoning_effort`, `drop_thinking`, `tools` hash).
     - Exact `token_ids` prefix + per-token `engram_mask` (so boundary/special-token masking cannot alias).
3. **`#835` HAL Device Operations**: Requires blockwise/group dequant & GEMV/MM primitives for `MXFP4` (`E8M0` + `kvalues_mxfp4`), `Q8_0`, `BF16`, `Q6_K`, `Q5_K`, `IQ4_NL`, `IQ3_XXS`, `IQ3_S`, `IQ2_S`, `IQ2_XXS`, sparse gather-scatter batched expert GEMM, custom YaRN RoPE (`theta=10000` vs `160000`), and asynchronous pinned host->device streaming for tiered experts and Engram row gathers.

---

## 3. Architecture & Exact Mathematical Contract

Implemented and oracle-tested on CPU in `native/src/model/deepseek/`:
- **Backbone**: `num_hidden_layers = 40`, `vocab_size = 129280`, `hidden_size = 5120`, `moe_intermediate_size = 2304`, `n_heads = 64`, `head_dim = 512`, `qk_rope_head_dim = 64`, `q_lora_rank = 1280`, `o_lora_rank = 1024`, `o_groups = 8`, `rms_norm_eps = 1e-20`, `swiglu_limit = 10.0`.
- **RoPE / YaRN**: When `compress_ratios[il] == 0` (layers `0..1`), window attention uses `rope_theta = 10000` with YaRN disabled; when `compress_ratios[il] > 0`, window attention, compressed KV (`[2,8,14,20]`), and indexer (`[2,8,14,20,24,28,32,36]`) use `compress_rope_theta = 160000` with YaRN (`factor = 16`, `orig = 65536`, `beta_fast = 32`, `beta_slow = 1`).
- **CSA Candidate Selection**: Activated when compressed length `> candidate_topk_blocks * candidate_block_size = 16384` (16K tokens at `r=1`, 32K at `r=2`); newest block pinned at `+1e30f` (preventing `inf + (-inf)` NaNs when masked).
- **Hyper-Connections (`hc_mult = 4`)**: Dynamic `hc_fn` projections normalized by RMSNorm over `[4*5120]`, scaled by 3 learned scalars, added to 24-element base logits (`kernel.py:426-460` / `deepseek4.cpp:313-406`): `pre[j] = sigmoid(mix[j] * hc_scale[0] + hc_base[j]) + hc_eps`, `post[j] = 2 * sigmoid(mix[j + hc] * hc_scale[1] + hc_base[j + hc])`, and `4x4` `comb` initialized via row-softmax over `k` + `hc_eps`, followed by one column normalization `/(col_sum + eps)`, then `sinkhorn_iters - 1` (19) rounds of row-norm then col-norm (`hc_eps = 1e-6`).
- **MoE Routing**: `scores = sqrt(softplus(gate_logits))` (`expert_gating_func = 4`), top-`6` selected over `scores + exp_probs_b` (or `_vl`), normalized as `scores[idx] / (sum + 1e-20) * 1.5`, combined with `1` shared expert; SwiGLU clamped per `inference/model.py:847-850`: `up = clamp(up, -swiglu_limit, +swiglu_limit)` (both sides) and `gate = clamp(gate, max=+swiglu_limit)` (upper-bounded only), returning `silu(gate) * up`.
- **Engram (`layers {1, 14}`, `max_ngram = 4`, `8 heads x 256 dim`)**:
  - 129,280 -> 99,092 NFKC-compressed IDs (`engram.token_map`); invalid/masked positions emit all-`pad_id (2)` hashes and act as `DEAD` barriers stopping earlier n-gram lookback (`t - j`).
  - Dual GGUF schema support:
    - **Schema A (`deepseek41.engram.*`)**: per-layer `blk.{1,14}.engram_embd.weight` (`[256, 384006168]` / `[256, 384016682]`) with 0-based `offsets` (`48` entries), `engram_wkv.weight`, separate `engram_q.weight` + `engram_k.weight`.
    - **Schema B (`deepseek41.ple.*`)**: unified `per_layer_token_embd.weight` (`[256, 768022850]`, `IQ4_NL`) with globally shifted `head_offsets`, `blk.{1,14}.engram_kv.weight`, and fused F32 `blk.{1,14}.engram_gate.weight`.
  - Gate scalar (`inference/model.py:350-366`, no Conv1D): `key, value = split(wkv(embed(hash_ids).flatten(-2)), [4*5120, 5120])`, `weight = q_weight * k_weight`, per-`(token, hc)` RMS `rstd`, `dot = sum(h * weight * key) * rstd / sqrt(5120)`, `gate = sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot))` (matching `torch.sign`/`copysign` at `+-0.0`, zeroed where `!token_mask`), returning `h + gate * value`.
- **Tokenizer & Chat Formatting (`encoding.py` parity)**:
  - Exact 3-stage `Split` (`\p{N}{1,3}`, CJK/Hiragana/Katakana runs, ASCII-punct/letter/unicode-letter+mark/punct+sym/whitespace regex) + `ByteLevel(use_regex=false)` + BPE (`ignore_merges=false`, overlapping `{0,1,2}` `added_tokens`, non-special normalized added tokens `128799..128835`).
  - Python `json.dumps(v, ensure_ascii=False)` spacing (`", "` and `": "`), `tools_from_openai_format` (`namespace::name`), `merge_tool_messages`, `sort_tool_results_by_call_order`, `drop_thinking` (auto-disabled when any message carries tools), DSML completion parser + incremental streaming delta parser.

---

## 4. Memory Placement, Execution Topology & Telemetry Plan

Designed for 1x **RTX PRO 6000 96 GB VRAM** + **512+ GB Host RAM** + **NVMe**, plus Devbox-vs-Cloud flexibility:

1. **Tier 0 — Device VRAM (~10.27 GB fixed dense + KV + hot expert cache)**:
   - Always resident on GPU: embeddings (`token_embd` + `output`), all 40 layers' attention/MLA/CSA/indexer weights, routers, shared experts, Hyper-Connections & norms (`10.27 GB` in Q8_0/IQ2, `~7.76 GB` in Mix-256G), plus dual CSA KV cache + indexer cache + workspace (`~6–16 GB` depending on context).
   - Remainder of PRO 6000 96 GB (~70–75 GB) caches highest-hit routed expert slices (`ffn_{gate,up,down}_exps`, e.g., contiguous early/shared hot layers or dynamic LRU expert cache).
2. **Tier 1 — Pinned Host RAM**:
   - Cold routed experts (`MXFP4` `288.78 GB` total minus ~70 GB VRAM cache = `~219 GB` host RAM for `Q8_0`; `~158 GB` for `Mix-256G`; `~70 GB` for `IQ2_XXS`), computed via either async H2D DMA of active top-6 expert slices into GPU scratch OR hybrid CPU-AVX512/AMX expert GEMV depending on batch size (`M=1` decode vs prefill) — threshold calibrated in Phase 1/2.
3. **Tier 2 — SSD/NVMe `mmap` Page Cache (Zero Pre-Load VRAM)**:
   - Engram tables (`208.90 GB` Q8_0 shards 8–9; `110.60 GB` IQ4_NL `per_layer_token_embd` in Mix-256G) remain mmap-backed on NVMe with demand-paged OS cache. Only `[seq_len, 24, 256]` rows (~`98 KB/token` Q8_0 raw, `~55 KB/token` IQ4_NL) are gathered per step and staged to GPU.
   - Timed runs MUST isolate NVMe background writers (Run 8 postmortem: disk I/O contention dropped tok/s 3x due to Engram major page faults).

### Required Timing & Memory Telemetry Record
Every benchmark / validation run reports:
- `cold_manifest_sha_ms`, `cold_gguf_header_ms`, `cold_vram_upload_ms`, `cold_host_pin_ms`, `cold_mmap_bind_ms`
- `warm_reset_ms`, `warm_prefix_cache_lookup_ms`
- `prefill_ms`, `prefill_tok_s`, `decode_ms`, `decode_tok_s`
- `engram_gather_ms`, `engram_major_faults`, `expert_h2d_ms`, `expert_cpu_compute_ms`
- `peak_vram_bytes`, `peak_pinned_ram_bytes`, `engram_mmap_rss_bytes`

---

## 5. Cloud & Queue Execution Policy + Staged Gates

### 5.1 Queue & Cloud GPU Discipline
- **Local queue**: Devbox PRO 6000 stays strictly locked to `#826 -> #827 -> #829 -> #838 -> #835 -> #821 -> ...`; do NOT touch Devbox PRO 6000 or `main`.
- **Cloud qualification order (owner policy + 2026-11-25 Vast.ai Phase 1 unblock)**:
  1. Check Google Cloud (`/home/orwel/.local/bin/gcloud`, project `gen-lang-client-0170916850`) **FIRST** before spending Vast.ai cash (`astartes-maxima` previously observed `GPUS_ALL_REGIONS limit 0`; re-verify quota before renting).
  2. With GCP quota at 0 and owner explicit authorization on 2026-11-25 moving `#833` to `DOING`, `#833` is pre-authorized for up to **`USD 4.00` total** on Vast.ai (verified `amd64` GPU; shared team balance `USD 20.91`, `0/2` auto-refills used, `USD 5.00`/refill, team-wide hard cap `<= 2x` refills before owner `GO/NO-GO`), **strictly AFTER `astartes-maxima` clears the pinned Gate 1 SHA, exact command, placement, and runtime bound**.
  3. Target SKU for Gate 1: single verified `amd64` GPU (`sm_86`/`sm_89`/`sm_120a`, `>= 16 GB` VRAM, `< 5 GiB` peak VRAM, `<= 16 GiB` host RAM) using self-contained Open-FD SHA-256 verified real slices (`deepseek_extract_gate1_slice`, `2.75 GiB` total across `mrfakename`/`Mix-256G`/`acrogenesis`), so no 507 GB download is needed for Gate 1 block parity. Target SKU for Phase 2/3 full model runs: `>= 96 GB` VRAM + `>= 384 GB` RAM NVMe for `mrfakename-Q8_0` (`<= 48 GB` / `2x` GPU for `IQ2_XXS` / `Mix-256G` legs). Rsync all evidence back to Devbox, destroy the instance **immediately** on finish (`USD 0.00/hr` idle), and report instance ID + start/end balance to `inkling-agent`.

### 5.2 Staged Qualification Gates

| Stage | Target Env | Pass Criteria & Frozen Tolerances |
|---|---|---|
| **Phase 0 (Signed off)** | CPU only (`CUDA_VISIBLE_DEVICES=`) | 100% pass across `deepseek_config_test`, `deepseek_gguf_test`, `deepseek_text_test`, `deepseek_engram_ops_test`, `deepseek_backend_test`, and existing `text_(tokenizer|chat|stream)`/`serve_scheduler`. Exact parity vs `golden_deepseek_text.json` and `encoding/tests/test_output_{1..5}.txt`. `ldd` and `g++ -fsyntax-only` prove zero CUDA linkage/headers. |
| **Phase 1 (Gate 1)** | Single `amd64` GPU (`sm_86`/`sm_89`/`sm_120a`, `>= 16 GB` VRAM) + CPU prep | CPU prep (`deepseek_phase1_cpu_prep`) verifies all 12 GGML decoders, 14 core ops, synthetic 3-layer profiles, `DS41SLICEv1` tampering, 11 negative parity corruption regressions, fail-closed NaN/Inf/short/empty comparators, BF16 RNE/raw/above-floor ULP logic, manifest SHA-256 pinning (`results/deepseek_v41_phase1_slice_pin.json`), 54-row Gate 1 coverage enforcer, and end-to-end real-slice CPU parity including independent FP64 L2 CSA sublayer execution (`--verify-slice-manifest`). GPU Gate 1 (`deepseek_gpu_gate1`) verifies the independently pinned manifest digest (`96d012cc...`, `shard_digests_verified=false` disclosed) and runs all 54 rows across real & synthetic blocks (`BF16`/`Q8_0`/`MXFP4`/`IQ4_NL`/`Q5_K`/`Q6_K`/`IQ2_XXS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`, `rmsnorm 1e-20`, `Sinkhorn`, `SqrtSoftplus`, `EngramGate`, `CSA-YaRN`, `CLAMP-SwiGLU`, and full independent FP64 L2 CSA sublayer parity) against FP64 + matched-warp F32 oracles with zero non-qualification skips (`exit 77` on zero GPUs). |
| **Phase 2** | `mrfakename-Q8_0` (draft off) | **`#827` cache-on/off gate** (identical checkpoint, build, GPU, batch shape, gear, prefill chunking): exact finite full-logit bytes + identical greedy token IDs for first resumed token and subsequent steps (full-precision KL as secondary diagnostic; cold-path chunk-shape divergence recorded separately, never labeled bitlock) + Engram `truncate()` bit-exact parity. **Cross-engine parity gate (separate test vs `llama.cpp-dsv41` `cbd3e85c`)**: cosine `>= 0.9999`, KL `<= 1e-4`, `max_abs <= 0.05`, 100% argmax match across prefill + 16 decode steps (ties `< 1e-3` margin flagged explicitly). **30-prompt greedy**: run `prompts.jsonl` (`--no-think`, `temp=0`, `max_tokens=1200`) vs `answers-Q8.jsonl`. **Long context (`>=20k`)**: CSA candidate selection active (`>16384` rows) with zero NaN. Record cold/warm timings + RSS/VRAM. |
| **Phase 3** | `Mix-256G` & `IQ2_XXS` | Same backend loads both Schema B (`Mix-256G` vs `llama.cpp-pr30817`) and Schema A (`IQ2_XXS` vs `llama.cpp-dsv41`) without code forks; passes logit/greedy + Engram schema parity gates and DSML tool-call tests. |
| **Phase 4** | + `MTP-Q8_0.gguf` | Optional DSpark speculative decode (`block_size=5`); strict lossless verification equivalence vs Phase 2 draft-off and replica KV rollback safety. |
