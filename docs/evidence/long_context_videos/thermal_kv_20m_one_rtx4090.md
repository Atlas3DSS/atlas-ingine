# Film: One RTX 4090 Ran to 20,000,000 Tokens (Thermal KV + Verified Ledger)

- **Video (`1920×1080`, `60 fps`, `88 s`, no audio):** [thermal_kv_20m_one_rtx4090.mp4](../../media/thermal_kv_20m_one_rtx4090.mp4) (`sha256: 7d3cb76c553b1109e6f307199c00cd93eb3bbd32e1242b6b7d58793b417b3029`)
- **Contact sheet (10 keyframes):** [thermal_kv_20m_one_rtx4090_contact_sheet.png](../../media/thermal_kv_20m_one_rtx4090_contact_sheet.png)

## Measured Run Summary (Inkling-2-Mini, FP8 active KV, Q4_0 parked KV, 2026-11-30)

| Metric | 1× RTX 4090 24 GiB (64K active + Tier-3 NVMe) | 1× RTX 4090 24 GiB (8K active + Tier-3 NVMe, 5M) | 1× Tesla V100 32 GiB (64K active, host RAM) |
|---|---|---|---|
| Context reached | **20,000,000 tokens** (`1h 46m`) | 5,000,000 tokens (`20.8m`) | 20,000,000 tokens (`3h 44m`) |
| Peak GPU VRAM | `20.30 GiB` (`1.013 GiB` active KV) | **`19.42 GiB`** (`0.232 GiB` active KV, **`4.37×` smaller**) | `18.95 GiB` |
| Parked host RAM @ max scale | **`18.81 GiB`** (**`9.34×` lower** vs V100 RAM) | `15.20 GiB` | `175.71 GiB` |
| Tier-3 NVMe cold spill | `156.90 GiB` (`71,408` pages) | `28.80 GiB` (`13,106` pages) | `0` |
| CRC32C page integrity checks | `947 / 947` passed (`0` failed) | `190 / 190` passed (`0` failed) | `1,363 / 1,363` passed (`0` failed) |
| Standalone decode (128 tok) | `120.88` (5M), `123.97` (10M), `119.57` (16M), **`123.76 tok/s`** (20M) | **`123.86 tok/s`** (5M) | `72.26` (5M), `75.91` (10M), `71.51` (16M), `72.65 tok/s` (20M) |
| 5M prefill / compaction time | `814.2 s` prefill / `579.9 s` compaction (`142` bursts) | **`627.8 s` (`1.30×` faster)** / **`478.0 s` (`1.21×` less)** (`813` bursts) | `2,559.4 s` / `527.8 s` |
| 20M index query retrieval | `49–73 ms` across 24 questions (mean `56.5 ms`; index search before page rehydration) | — | `97–120 ms` (10M–20M) |
| Accuracy (24 probes/scale) | `24/24` @ 5M, `24/24` @ 10M, `23/24` @ 16M, `22/24` @ 20M | `21/24` @ 5M (`18/18` ledger + dead-end, `3` multi-hop misses) | `24/24` @ 5M, `24/24` @ 10M, `22/24` @ 16M, `22/24` @ 20M |

## Artifact Checksums
- RTX 4090 20M NVMe eval JSON: `sha256: 4cc572d37c8829ed52504cfef7439a54ebd973c8b266590f25e83f5c35bdf037`
- RTX 4090 8K-window 5M NVMe eval JSON: `sha256: 7e59adb563efef10bc89d7a2e57cdd59691ff801860e2fd02ca0e4639300eeda`
- Tesla V100 20M host-RAM eval JSON: `sha256: 5ce72824d05f0fb6b7829f50ae767439c3a9652d01dd168ef0d6970a796f8b3e`
- Film MP4 exact sha256 verified below before commit.

## Exact Reproduction

The runs above were measured on branch `repro/thermal-kv-20m-nvme` (commit `3b00307`), the original source of
this feature. Tier-3 NVMe spill, the active-window flags and the Arm3 evaluator are now on `main`, so the same
command builds and runs from `main`:

```bash
git clone https://github.com/Atlas3DSS/atlas-ingine.git
cd atlas-ingine
cmake -S native -B build-sm89 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DINGINE_BUILD_TESTS=ON
cmake --build build-sm89 --target model_thermal_kv_1021_cpu model_eval_thermal_kv_1021_retrieval_cpu eval_thermal_kv_1021 -j 14
./build-sm89/tests/model/model_thermal_kv_1021_cpu                   # 19/19 suites PASS
./build-sm89/tests/model/model_eval_thermal_kv_1021_retrieval_cpu    # 2/2 suites PASS

# Evaluation pack (needs the Python `tokenizers` package). --scales must list the scales passed to the evaluator;
# the token stream is built up to the last one, so the 20M run needs:
python3 tools/build_thermal_kv_1021_pack.py \
  --tokenizer /path/to/Inkling-2-Mini-ingine/tokenizer.json \
  --out-dir /path/to/pack_20m \
  --scales 5000000,10000000,16000000,20000000

# 20M RTX 4090 Tier-3 NVMe cold-page spill (64K active window; use --vram-max-tokens 8192 --vram-target-tokens 4096 for 8K):
./build-sm89/tests/model/eval_thermal_kv_1021 \
  --model-dir /path/to/Inkling-2-Mini-ingine \
  --pack /path/to/pack_20m/thermal_kv_1021_pack.json \
  --out ./rtx4090_20m_nvme_eval.json \
  --arms Arm3_Thermal_Ledger_DeepMetal \
  --scales 5000000,10000000,16000000,20000000 \
  --vram-max-tokens 65536 --vram-target-tokens 32768 --prefill-chunk 2048 \
  --rehydrate-top-k 4 --v3-rare-idf-selectivity --v3-idf-df-power 1.0 --v3-min-idf-ratio 0.45 \
  --v3-two-hop-bridge --v3-two-hop-pass1-k 3 --continuation-halo-pages 1 --max-rehydrate-pages 8 \
  --coarse-scan-threshold 24000 \
  --nvme-spill-file /fast/nvme/atlas_4090_20m_kv_spill.bin --ram-q4-cap-gib 14 --host-ram-cap-gib 32 \
  --decode-speed-probe-tokens 128 --dense-fp8 1
```

Flags:
- `--vram-max-tokens` is the compaction trigger (compact whenever the active full-attention KV rows exceed it) and
  `--vram-target-tokens` the level one compaction shrinks to. The target must be at least 1344 and at least 256
  below the maximum.
- `--nvme-spill-file` names a scratch file for parked Q4_0 page payloads; `--ram-q4-cap-gib` is how many GiB of
  those payloads stay in host RAM before further pages are written to the file. Centroids, token IDs and the IDF
  index always stay in RAM. Every page read back from the file is checked against its CRC32C; a mismatch or a short
  read is counted (`crc_checks_failed`, `spill_crc_errors`, `spill_io_errors` in the report) and the page is not used.
  The file is removed at exit unless `--keep-nvme-spill` is given.

What differs on `main` from the branch evaluator:
- Only `Arm3_Thermal_Ledger_DeepMetal` runs. Other arms, the Repulsor / AntiCart fit and gate, the causal-replay
  modes and the OasisKV scorer options exit with `not available on main; use branch repro/thermal-kv-20m-nvme`.
  The report lists these under `omitted_on_main`.
- The retrieval options of the command (`--v3-rare-idf-selectivity`, `--v3-idf-df-power`, `--v3-min-idf-ratio`,
  `--continuation-halo-pages`, `--max-rehydrate-pages`) run in a retrieval copy that is compiled only into the
  evaluator (`native/tests/model/eval_thermal_kv_1021_retrieval.cpp`). The server keeps its own retrieval.
- The branch computes the position log-scaling in FP64. The evaluator turns on that form
  (`native/src/kernels/common/log_scale_tau.h`) so its outputs match the branch bit for bit. It differs from the
  default FP32 form by at most 1 ulp of the scaling factor through 28M tokens. The server leaves it off, so server
  outputs are unchanged.

Comparison with the branch evaluator, measured on one Tesla V100 (sm_70) with a small pack
(`--scales 262144,524288`) and otherwise the flags above: the evaluator built from `main` and the one built
from `3b00307` produced identical checkpoint state hashes, rehydrated pages and answers
- at 262,144 and 524,288 tokens with the 64K window, both without spill and with a 1 GiB RAM cap
  (1,379 of 1,834 parked pages on the spill file at 524,288 tokens), and
- at 262,144 tokens with the 8K window and every parked page on the spill file (`--ram-q4-cap-gib 0`).

Runs from `main` with and without spill were also identical to each other, with 0 CRC32C failures. Nothing
larger was compared: bit-identity with the branch beyond 524,288 tokens or on another GPU is expected but not
measured, and the 20M run has not been repeated from `main`. The table at the top is the branch measurement.

The server accepts the same four flags (`ingine-serve --help`): `--nvme-spill-file` with `--ram-q4-cap-gib`, and
`--vram-max-tokens` / `--vram-target-tokens` as optional overrides of the window it derives from `--max-ctx`
(the override may not exceed that derived value, and it does not change how much VRAM `--max-ctx` allocates).
All four are off by default. The server's elastic context limit stays at 2M tokens, so the 20M figures above are
evaluator runs, not server runs.
