# Qwen4 Consumer Serving, Verified Ledger, ThermalKV & Paged-PLE Quickstart

Concise operational guide for `ingine-serve` on `Qwen4-35B-A3B` (`qwen4exp` backend): consumer `8/12/24/96 GB` serving with all `256/256` experts active, fail-closed Verified Ledger + zero-KV-copy QSA Widen-on-Fail, multi-million-token ThermalKV, and host-paged PLE memory.

- **Human recipes:** copy-paste commands in [Part 1](#part-1-human-how-tos).
- **Agent contract:** exact CLI flags, HTTP schemas, headers, exit codes, and invariants in [Part 2](#part-2-agent-specifications).

---

## Verified Capabilities & Measured Boundaries

Every figure below comes from a single measured run on its stated model, precision, and GPU; compare strictly within the same hardware and quantization regime.

| Pillar | Measured Result | Scope & Honest Boundary |
|---|---|---|
| **Consumer `8/12/24 GB` Accuracy (`Qwen4-35B-A3B-FP8`, `40` layers, `256/256` experts alive)** | `1× RTX 4090` (`sm_89`, `24 GB`): `12/12` needles (`4K–128K`), `16.60 tok/s @ 49K` (`24 GB`), `10.24 tok/s @ 49K` (`12 GB` cap), `6.27 tok/s @ 49K` (`8 GB` cap), `1.80–1.82 GiB` host RSS, `98.3%` steady-state decode KV read reduction at `128K` (`k/L = 0.0172`).<br>`1× RTX 3090` (`sm_86`, capped via `--pp-vram-cap-mb 12288`): `<= 11.47 GiB` process (`<= 11.49 GiB` card), `3/3` needles, bit-exact cross-arch Verified Ledger chain parity (`0078c449f36e79bf -> 3ea221290f77d217`). | At `128K` under an `8 GB` cap, net VRAM reached `8.186 GiB` (`8.974 GiB` card total); use `--kv-q4` and `--max-ctx 65536` on physical `8 GB` cards. The `sm_86` `12 GB` check ran on a capped `RTX 3090` (same `sm_86` ISA as `RTX 3060 12 GB`, wider PCIe/memory bus — expect lower tok/s on a physical `RTX 3060`). |
| **Hallucination Control & Verified Ledger (`AA-Omniscience-Public-v1.1`)** | Closed-book `N=300` stock baseline: `-71.00` Net Score (`13.33%` acc, `97.31%` hallucination). External Verified Ledger track (`N=60`, `closed_book_conflation = false`): `+68.33` Net Score (`47/60 = 78.33%` acc), `60/60` (`100%`) fail-closed empty-ledger abstention (`0.0%` hallucination), `6/6` poisoned frames rejected with `0` leaked receipts, `0.0` `Cut-4b` toggle-OFF KLD (`0/1,986,560` uint16 diffs). | Single-pass internal confidence/logit probes on closed-book questions (`A3` AUROC `0.6414`, `A4` AUROC `0.6020`) failed to beat chance at scale. External ledger presence still showed `46.15%` hallucination on the `13/60` non-correct answers; verification is strictly fail-closed on attested claims (`certifies_zero_unknowns = false`). |
| **`10M -> 100M` `ThermalKV`** | `Inkling-2-Mini` on `main` (`965944c`, `1× RTX 5090` `32 GB`): `104,857,600` tokens (`899.13 GiB` NVMe spill, `704/704` CRC32C intact, `24/24` at `100M`, `94/96` across `1M–100M`).<br>`Qwen4-35B-A3B-FP8` on `1× Tesla V100` (`sm_70`, `32 GB`): `128K -> 10M` parked in `64.77 GiB` host RAM (`40,904` pages, `0 B` swap), `851.1–862.3` peak prefill tok/s (`9.9×` via `sm_70` TensorCore + Belady-safe pinned-prefix residency), `8.90×` `O(1)` `ThermalSessionSnapshot` compression, bit-exact cross-GPU `CRC32C` (`1b65e1f1`), `15/15` Verified Ledger, `15/15` abstention. | On `Qwen4` at `5M` and `10M`, multi-hop retrieval recall dropped to `66.7%` (correlated with `pages_rehydrated`, `rho = -0.682`, `p = 0.0005`), traced to linear scaling of `max_bridge_df = max(8u, n_pages / 1000u)` in `native/src/core/thermal_kv_multi.cpp:1335`. Tier-3 NVMe CLI wiring for `qwen4exp` and the `max_bridge_df` cap fix await separate `5M -> 25M` validation before merging. |
| **Mutable / Expandable Paged-`PLE` (live C++ `ingine-serve`)** | Native C++ `--ple-cache-mb` + startup `--ple-overlay` + `GET/POST/DELETE /v1/ple-overlay` + `GET /v1/ple-overlay/export` on `Qwen4-35B-A3B-FP8` (`1x Tesla V100-PCIE-32GB`, `--max-ctx 4096`, `~35–36`-token prompts): keeps the `19.07 GiB` (`19.60 GiB` mmap span) Layer-2 PLE table out of VRAM in `1.13–1.20 GiB` RSS (`11.57 GiB` peak process VRAM under `--pp-vram-cap-mb 12288 --kv-q4`, `7.6 tok/s` median decode; `23.57 GiB` under `--pp-vram-cap-mb 24576`, `19.0 tok/s` median decode; `~442 MiB` margin on a `12 GB` or `24 GB` card), `0 / 3,973,120` differing first-step FP32 logits (`16/16` short greedy text) under `39,277` real active evictions (`--ple-cache-mb 1`), exact exported `.pleovl` payloads (`16,664 B` / `33,304 B` / `66,584 B` for `2` / `4` / `8` n-gram edits), `0 / 1,986,560` diffs across `8/8` fixed held-out prompts at every step, `0 / 3,973,120` diffs on `DELETE /v1/ple-overlay` peel-off, and `0` mutations across all `33/33` base `.safetensors` files. Blind live model-in-the-loop SQLite Verified Ledger: `24/24` exact on both structured JSON and plain text (`0` hallucinations; initial `qsa_widen` plain-text run `22/24` with `2` conservative `UNKNOWN` abstentions), `6/6` tamper attempts rejected. | **Measured boundaries:** (1) Unrelated-donor rows shift raw KLD comparably to intended donors (`0.95` vs. `1.03 nats` mean, directional next-token `delta log P = +0.01` vs. `-0.25`), confirming raw KLD measures routing activation and isolation, not semantic steering. (2) **Digit-trigram collision:** `"443"` (`[19, 19, 18]`) and `"8443"` (`[23, 19, 19, 18]`) share all `16/16` hashed PLE rows (`0 / 248,320` first-step logit diffs in `ingine-serve`). Route canonical mutable numeric facts to the external SQLite Verified Ledger. (3) The `11.57 GiB` / `23.57 GiB` FP8 fits above ran under VRAM caps on a `32 GB` V100 at `--max-ctx 4096` (`~35–36`-token prompts, `~442 MiB` card margin, `7.6` / `19.0 tok/s` median decode, `r3` cold first requests `5.1` / `7.5 tok/s`) and are distinct from separate `llama.cpp` GGUF pack fits (`Atlas-Q4_K_M` `22.64 GiB`, `Atlas-IQ3_M` `9.61 GiB`). |

---

## Part 1: Human How-Tos

### Build on Linux or Windows WSL2

`atlas-ingine` has no native Windows binary. On Windows, run inside **WSL2 (Ubuntu 22.04/24.04)** with the current NVIDIA Windows CUDA driver installed. Keep model checkpoints inside the native WSL2 Linux filesystem (for example `~/models/Qwen4-35B-A3B-FP8`), not the Windows-mounted `C:` drive, because paged expert and PLE reads rely on low-latency `pread`/`mmap`.

```sh
# Linux & WSL2 — Ampere / Ada / Blackwell (86=RTX 3060/3090, 89=RTX 4090, 120a=RTX 5090/PRO 6000)
cmake -S native -B build -DCMAKE_BUILD_TYPE=Release -DINGINE_BUILD_TESTS=ON \
  -DCMAKE_CUDA_ARCHITECTURES="86;89"
cmake --build build --target ingine-serve -j "$(nproc)"

# Pre-Ampere Volta / Turing (70=Tesla V100, 75=RTX 20xx; auto-enables INGINE_ACT_FP16=ON)
cmake -S native -B build -DCMAKE_BUILD_TYPE=Release -DINGINE_BUILD_TESTS=ON \
  -DCMAKE_CUDA_ARCHITECTURES="70"
cmake --build build --target ingine-serve -j "$(nproc)"
```

### 1-Command Server Recipes (`Qwen4-35B-A3B-FP8`)

Replace `/path/to/Qwen4-35B-A3B-FP8` with your local checkpoint directory. All recipes keep `256/256` experts active with zero expert dropping and expose OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) endpoints on `127.0.0.1:8080`.

#### 8 GB VRAM (RTX 3060 Ti / 3070 / 4060 / 4060 Ti 8 GB)

Uses 4-bit Q4_0 full-attention KV (`--kv-q4`), `256 MiB` pinned PLE cache, and `64K` context ceiling to stay inside an `8 GB` budget.

```sh
./build/apps/serve/ingine-serve --engine --model-dir /path/to/Qwen4-35B-A3B-FP8 \
  --host 127.0.0.1 --port 8080 \
  --pp-vram-cap-mb 8192 --ple-cache-mb 256 --kv-q4 --max-ctx 65536 \
  --qsa-top-k 2048 --qsa-widen-schedule 128,512,2048,dense
```

#### 12 GB VRAM (RTX 3060 12 GB / RTX 4070 12 GB)

Matches the audited `sm_86` `12 GB` cap profile (`<= 11.47 GiB` process VRAM, `~1.8 GiB` host RSS).

```sh
./build/apps/serve/ingine-serve --engine --model-dir /path/to/Qwen4-35B-A3B-FP8 \
  --host 127.0.0.1 --port 8080 \
  --pp-vram-cap-mb 12288 --ple-cache-mb 320 --max-ctx 65536 \
  --qsa-top-k 2048 --qsa-widen-schedule 128,512,2048,dense
```

#### 24 GB VRAM (RTX 3090 / RTX 4090)

Full `128K` native BF16 KV window with `512 MiB` pinned PLE cache (`12/12` needles `4K–128K`, `16.60 tok/s @ 49K` on RTX 4090).

```sh
./build/apps/serve/ingine-serve --engine --model-dir /path/to/Qwen4-35B-A3B-FP8 \
  --host 127.0.0.1 --port 8080 \
  --pp-vram-cap-mb 24576 --ple-cache-mb 512 --max-ctx 131072 \
  --qsa-top-k 2048 --qsa-widen-schedule 128,512,2048,dense
```

#### 96 GB VRAM (RTX PRO 6000)

All dense weights and experts stay VRAM-resident with a `1 GiB` pageable-backed PLE host cache staged through the pinned H2D ring.

```sh
./build/apps/serve/ingine-serve --engine --model-dir /path/to/Qwen4-35B-A3B-FP8 \
  --host 127.0.0.1 --port 8080 \
  --ple-cache-mb 1024 --max-ctx 131072 \
  --qsa-top-k 2048 --qsa-widen-schedule 128,512,2048,dense
```

### Enabling Verified Ledger & QSA Widen-on-Fail

Ordinary chat pays zero widening overhead. For verifiable queries, pass `"qsa_widen"` with `"stream": false`. The server decodes at the narrowest rung first, checks the candidate output against the verifier without copying KV caches (`0 B` extra KV allocation), tombstones failed attempts in a SHA-256 hash chain, and only widens along the schedule when needed.

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4exp",
    "stream": false,
    "temperature": 0.0,
    "max_tokens": 128,
    "messages": [{"role": "user", "content": "Return JSON with key \"status\"."}],
    "qsa_widen": {
      "verifiable": true,
      "schedule": "128,512,2048,dense",
      "verifier": {"mode": "json_object"}
    }
  }'
```

### Enabling `10M+` ThermalKV & Tier-3 NVMe Spill

- **HTTP server (`Inkling-2-Mini`, up to `2M` over HTTP and `100M` in the evaluation harness):** enable the v3 retrieval preset and CRC32C-checked NVMe spill file.
  ```sh
  ./build/apps/serve/ingine-serve --engine --model-dir /path/to/Inkling-2-Mini \
    --host 127.0.0.1 --port 8080 \
    --max-ctx 65536 --elastic-v3-preset \
    --nvme-spill-file /var/tmp/ingine_kv_spill.bin --ram-q4-cap-gib 16
  ```
- **`Qwen4` (`qwen4exp`) `DeepMetalMultiStore` + `ThermalSessionSnapshot`:** the `qwen4exp` C++ backend exposes `DeepMetalMultiStore` (pre-RoPE Q4_0 page parking, `ColdPayloadTier` external backing hook, FP64 mod-2*pi RoPE compaction) and `snapshot_thermal_session()` / `restore_thermal_session()` with `CRC32C` integrity digests. Direct `--nvme-spill-file` CLI wiring on `qwen4exp` is not yet exposed on `main`.

### Tuning Paged-`PLE` & Live Room-B Overlays

`qwen4exp` keeps the full PLE n-gram table out of VRAM in host `mmap`/`pread` storage and caches decoded FP32 rows in host RAM via `--ple-cache-mb`:
- `--ple-cache-mb 0` (default): `524,288` rows (`~320 MiB` at `ple_head_dim=160`) in pinned `cudaHostAlloc` memory.
- `1..512`: pinned `cudaHostAlloc` host cache for lowest H2D transfer latency.
- `> 512`: pageable host RAM staged through a pinned H2D ring so large caches do not lock excessive OS memory.

Live Room-B overlays patch specific PLE rows in an immutable in-memory snapshot checked ahead of the base `ple_cache` without ever writing to the base cache or disk weights. Load an overlay at startup with `--ple-overlay <path>` (canonical binary `.pleovl` or `.json`), or manage it live over HTTP:

```sh
# 1. Inspect current overlay status and real PLE cache hit/miss/eviction counters
curl -fsS http://127.0.0.1:8080/v1/ple-overlay | python3 -m json.tool

# 2. Install or replace a live Room-B donor overlay inline (zero server-side file I/O)
curl -fsS -X POST http://127.0.0.1:8080/v1/ple-overlay \
  -H "Content-Type: application/json" \
  -d '{
    "edits": [
      {"target_text": " silver otter", "donor_text": " a white seal", "scale": 1.0, "heads": "all"}
    ]
  }' | python3 -m json.tool

# 3. Export the active overlay as canonical .pleovl bytes client-side (read-only)
curl -fsS http://127.0.0.1:8080/v1/ple-overlay/export -o /tmp/my_room_b.pleovl

# 4. Peel off the overlay atomically (bit-exact restore to base weights, 0 base file edits)
curl -fsS -X DELETE http://127.0.0.1:8080/v1/ple-overlay | python3 -m json.tool

# 5. Re-upload the .pleovl binary over HTTP or load it at startup (bit-for-bit identical)
curl -fsS -X POST http://127.0.0.1:8080/v1/ple-overlay \
  -H "Content-Type: application/octet-stream" \
  --data-binary @/tmp/my_room_b.pleovl | python3 -m json.tool

./build/apps/serve/ingine-serve --engine --model-dir /path/to/Qwen4-35B-A3B-FP8 \
  --pp-vram-cap-mb 24576 --ple-cache-mb 256 --ple-overlay /tmp/my_room_b.pleovl
```

Keep canonical numeric state (account balances, TCP ports, IDs, dates) in the external SQLite Verified Ledger rather than mutable trigram PLE overlays to avoid suffix-trigram collisions (`"443"` vs. `"8443"`) and zero-gradient donor semantic drift.

---

## Part 2: Agent Specifications

### CLI Flag Contract (`ingine-serve`)

All CLI validation failures print a diagnostic to `stderr` and exit with status **`2`**.

| Flag | Type / Format | Default | Scope & Validation Contract |
|---|---|---|---|
| `--model-dir <path>` | directory path | required | Checkpoint directory containing tokenizer, `config.json`, and weights. |
| `--engine` / `--fake` | mutually exclusive flags | required (one) | `--engine` loads CUDA backend; `--fake` starts deterministic `FakeGenerator` for protocol tests. |
| `--pp-vram-cap-mb <csv>` | positive int CSV | unset (auto) | Per-stage VRAM cap in MiB. Entry count must equal `--devices` count (`1` if `--devices` omitted); invalid/empty/non-positive entries exit `2`. |
| `--ple-cache-mb <int>` | int `>= 0` | `0` (`~320 MiB`) | `qwen4exp` only (`--ple-cache-mb` on other families fails closed). `<= 512` pinned `cudaHostAlloc`; `> 512` pageable + pinned staging ring. `< 0` exits `2`. |
| `--ple-overlay <path>` | `.pleovl` or `.json` file | unset | `qwen4exp` `--engine` startup only (`--ple-overlay` on non-`qwen4exp` or with `--fake` exits **`2`**). Read-only `O_NOFOLLOW` open; rejects `..` traversal, symlinks, non-regular files, `> 64 MiB`, nested `path`/`save_path`, duplicate `row_idx`, wrong `ple_head_dim`, OOB `row_idx`, and `NaN`/`Inf`. |
| `--max-ctx <int>` | int `> 0` | `8192` (`qwen4exp`) | Dense full-attention KV positions allocated in VRAM. |
| `--kv-q4` | flag | off (`BF16`) | Symmetric Q4_0 full-attention KV cache (`3.56×` smaller than BF16; requires `head_dim == 256`; also `INGINE_QWEN4EXP_KV_Q4=1`). |
| `INGINE_QWEN4EXP_GDN_TC` | env (`0`/`1`) | `1` (`sm_80+`, `m >= 64`) | Approximate BF16 Tensor Core GDN prefill (`head_dim == 128`, `num_v_heads == 2 * num_k_heads`; see `qwen4exp_cuda_ops.h` for all scalar FP32 fallback conditions); set `0` for exact FP32 scalar recurrence parity independent of chunk boundaries or VRAM headroom. |
| `--qsa-sidecar <path>` | `.safetensors` path | unset | Optional model-agnostic FP32 QSA indexer sidecar for non-native models (leaves base weights untouched). |
| `--qsa-top-k <int>` | int `>= 0` | `2048` | Foveal sparse-page decode budget `K` (`0` = dense decode; `< 0` exits `2`). |
| `--qsa-block-size <int>` | int `>= 0` | `0` (meta or `4`) | Key-block compression ratio `B` (`< 0` exits `2`). |
| `--qsa-sink <int>` | int `>= 0` | `0` (`qwen4exp`) / `16` (sidecar) | Pinned initial sink token count (`< 0` exits `2`). |
| `--qsa-local <int>` | int `>= 0` | `0` (`qwen4exp`) / `64` (sidecar) | Pinned trailing local window token count (`< 0` exits `2`). |
| `--qsa-widen-schedule <csv>` | monotonic CSV + optional `dense` | unset | Default budget ladder for verifiable queries (e.g. `128,512,2048,dense`). Empty string, non-monotonic rungs, or invalid tokens exit `2`. |
| `--nvme-spill-file <path>` | file path | unset | Arm3 elastic KV Tier-3 CRC32C NVMe spill file (requires `--ram-q4-cap-gib`; incompatible with `--strict-dense`; rejected on `qwen38-dense` and `glm5-flash`). |
| `--ram-q4-cap-gib <int>` | int `>= 0` | unset | Parked Q4_0 host RAM cap before spill (`0` spills every page; requires `--nvme-spill-file`). |

Unsupported flags on `qwen4exp` (`--spec`, `--max-batch > 1`, `--loopcd`, `--loop-bf16`, `--attn-requant`, `--expert-swaps`, `--enable-paged-experts`, `--platos-key`, `--kv-cache-mode last_full`, Inkling ablation/persona hooks) fail closed at startup rather than silently degrading.

### HTTP Request Schema (`qsa_widen`)

Accepted on `POST /v1/chat/completions` and `POST /v1/messages`.

```json
{
  "stream": false,
  "qsa_widen": {
    "verifiable": true,
    "schedule": "128,512,2048,dense",
    "verifier": {
      "mode": "non_empty | json_object | contains | exact_match",
      "expected": "required for 'contains' (non-empty) and 'exact_match'"
    }
  }
}
```

**Fail-closed HTTP `400` (`invalid_request_error`) conditions:**
1. `qsa_widen` sent to a backend with `supports_qsa_widen == false` (`param: "qsa_widen"`).
2. `qsa_widen` combined with `stream: true` (`param: "stream"` — unverified candidate tokens are never streamed).
3. `qsa_widen.verifiable == true` without `qsa_widen.verifier` (`param: "qsa_widen.verifier"`).
4. Empty, non-string, or non-monotonic `qsa_widen.schedule` (`param: "qsa_widen.schedule"`).
5. Unknown `qsa_widen.verifier.mode`, empty `expected` for `contains`, or non-string `expected` for `exact_match`.

### HTTP Response, Trace & Header Schemas

When `qsa_widen` is active, the JSON response includes `"qsa_widen_trace"` and four response headers:

```json
{
  "qsa_widen_trace": {
    "verifiable_query": true,
    "committed": true,
    "used_dense_fallback": false,
    "attempts": 2,
    "widen_fires": 1,
    "final_budget_tokens": 512,
    "genesis_root": "0078c449f36e79bf...",
    "head_root": "3ea221290f77d217...",
    "entries": [
      {
        "attempt_index": 0,
        "budget_tokens": 128,
        "verifier_passed": false,
        "output_sha256": "...",
        "reason": "...",
        "parent_root": "0078c449f36e79bf...",
        "entry_root": "..."
      }
    ]
  }
}
```

| Response Header | Value |
|---|---|
| `X-Ingine-Qsa-Widen-Attempts` | Total decode rungs executed (`>= 1`). |
| `X-Ingine-Qsa-Widen-Fires` | Number of widen escalations (`attempts - 1` when escalating). |
| `X-Ingine-Qsa-Widen-Committed` | `"true"` if a rung passed the verifier and committed, else `"false"`. |
| `X-Ingine-Qsa-Widen-Final-Budget` | Integer token budget of the terminal rung or `"dense"`. |

**Health & Model Telemetry (`GET /health`, `GET /v1/models`, `GET /stats`):**
- `/v1/models` and `/health` expose `"supports_qsa_widen": true|false` and `"supports_ple_overlay": true|false`.
- When QSA is enabled, `/health` and `/stats` expose `"qsa_stats"` (protected by internal `qsa_stats_mu` leaf mutex): `enabled`, `schema_variant`, `num_sidecar_layers`, `top_k_tokens`, `block_size`, `sink_tokens`, `local_tokens`, `decode_steps`, `sparse_decode_steps`, `dense_fallback_steps`, `attended_kv_tokens`, `dense_kv_tokens`, `kv_read_fraction`, `widen_queries`, `widen_fires`, `widen_commits`, `widen_tombstones`, `widen_dense_fallbacks`.
- When PLE overlay is supported (`qwen4exp`), `GET /v1/ple-overlay`, `/health`, and `/stats` expose `ple_overlay`: `{supported, active, entry_count, overlay_bytes, serialized_bytes, overlay_hits, base_ple_edits, ple_cache_hits, ple_cache_misses, ple_cache_evictions, ple_cache_bytes, ple_cache_slots, ple_mmap_bytes, ple_table_rows, ple_head_dim, ple_n_heads, prefix_cache_invalidations}`.

### Live Room-B PLE Overlay HTTP Contract (`/v1/ple-overlay`)

HTTP overlay routes never read or write server filesystem paths; startup file loading is strictly CLI-only (`--ple-overlay`). Any request carrying a browser `Origin` header on `POST /v1/ple-overlay`, `DELETE /v1/ple-overlay`, or `GET /v1/ple-overlay/export` is rejected with HTTP **`403`**. Like other `ingine-serve` routes, `/v1/ple-overlay` has no authentication (any local process that can reach the port can install or remove a patch, and the `64 MiB` limit is enforced after receipt of the HTTP body); keep the server bound to `127.0.0.1` on trusted hosts.

- `GET /v1/ple-overlay`: returns HTTP `200` status JSON (or HTTP `400` on backends without a PLE table).
- `GET /v1/ple-overlay/export`: returns HTTP `200` (`Content-Type: application/octet-stream`) with canonical `.pleovl` binary bytes (`24 + N * (8 + ple_head_dim * 4)` bytes, equal to `serialized_bytes`), HTTP `404` when inactive, HTTP `400` on unsupported backends, or HTTP `403` if an `Origin` header is present.
- `POST /v1/ple-overlay`: atomically installs or replaces the active immutable overlay snapshot, invalidates stale KV prefix caches without mutating `ple_cache` or base weights, and returns HTTP `200` status JSON. Accepts only:
  - `Content-Type: application/json`: inline `"rows"` (`[{"row_idx": <u64>, "values": [float * ple_head_dim]}]` or `"bf16": [uint16 * ple_head_dim]`) and/or `"edits"` (`[{"target_tokens": [int,...] | "target_text": "...", "donor_tokens": [int,...] | "donor_text": "...", "scale": 1.0, "heads": "all|bigram|trigram"}]`, reading donor rows read-only from the base PLE table). Any JSON containing `"path"` or `"save_path"` fails closed with HTTP **`400`**.
  - `Content-Type: application/octet-stream`: raw canonical `.pleovl` binary bytes (`1` to `67,108,864` bytes).
  - Fails closed with HTTP **`415`** on missing or unsupported `Content-Type`, HTTP **`413`** on bodies `> 64 MiB` prior to JSON parsing, HTTP **`403`** on any `Origin` header, and HTTP **`400`** on malformed JSON/binary, empty overlay, duplicate `row_idx`, dimension mismatch, out-of-range `row_idx`, `NaN`/`Inf`, forbidden `"path"`/`"save_path"`, or unsupported backend.
- `DELETE /v1/ple-overlay`: atomically clears the active overlay and invalidates stale KV prefix caches, returning HTTP `200` status JSON (`active: false`, `entry_count: 0`, `overlay_bytes: 0`, `base_ple_edits: 0`), or HTTP `403` if an `Origin` header is present.

**External Verified Ledger Contract:**
- Every host-side action or factual lookup is hash-chained in SQLite CAS (`vl-*` committed receipts, `rej-*` rejected tombstones).
- Empty or missing ledger rows fail closed to abstention; malformed or unsigned frames produce zero committed receipts (`certifies_zero_unknowns = false`).

### Verification Commands & Exit Codes

```sh
# 1. Fail-closed CLI check (must exit 2)
./build/apps/serve/ingine-serve --fake --model-dir /tmp --qsa-widen-schedule "" ; echo "exit=$?"

# 2. Live health & QSA telemetry check
curl -fsS http://127.0.0.1:8080/health | python3 -m json.tool

# 3. Run CTest verification suite (CPU + CUDA QSA/qwen4exp/ThermalKV/HTTP widen tests)
ctest --test-dir build --output-on-failure

# 4. Verify SHA-256 pins on checkpoint & sidecar manifests
sha256sum -c SHA256SUMS.txt
```

### Safety & Operating-Envelope Invariants

- **`Cut-4a` (off-manifold perturbation contrast):** active auxiliary overlays (such as Room-B PLE updates) must separate matched targets from off-manifold noise by a large margin (`33.1×` measured on `Qwen4` Layer-2 PLE) rather than shifting global logits uniformly.
- **`Cut-4b` (toggle-OFF identity):** disabling an optional gate, sidecar, or overlay must recover base weights at `0.0` KLD (`0` uint16 diffs) with zero residual state mutation.
- **Two-sided viable corridors & `Units of Lyra`:** every consumer-memory configuration operates inside a two-sided viable corridor bounded below by numerical/retrieval fidelity (no silent expert dropping, no unverified widening commits) and above by physical VRAM/RAM/bandwidth budgets (`Units of Lyra` calibration across quantized memory tiers). Stepping outside either boundary fails closed with explicit telemetry (`exit 2`, HTTP `400`, `CRC32C` reject, or `committed: false`) rather than emitting silent garbage.
