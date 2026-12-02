# v4 Spec Sheet & Card-Hour Economics Provenance

Exact economic assumptions, telemetry alignment rules, software/weight pins, and SHA-256 digests for all artifacts feeding [atlas_ingine_v4_spec_sheet.png](../../media/atlas_ingine_v4_spec_sheet.png) and [atlas_ingine_v4_card_hour_economics.png](../../media/atlas_ingine_v4_card_hour_economics.png).

---

## 1. Published Media Digests

| Published Chart | SHA-256 |
|---|---|
| [docs/media/atlas_ingine_v4_spec_sheet.png](../../media/atlas_ingine_v4_spec_sheet.png) | `88d34ef3fced6496a59af329c6f5f3cf5c0983f1529313e3be6f53aa24fbc62b` |
| [docs/media/atlas_ingine_v4_card_hour_economics.png](../../media/atlas_ingine_v4_card_hour_economics.png) | `1f2edcf1af9eb0ea9c062aaf890566a6db51ea75bb7f6076388166fdb3b07a04` |

---

## 2. Card-Hour Economics & Break-Even (`BE50`) Formula

### Owned-Card TCO Parameters (Dec 2026 Market Update)

- **Hardware CapEx (Dec 2026 supply-shock market pricing; updated from earlier `$11,500` / `$3,500` pre-shock cost-bundle baseline):** **`$16,000`** (`1× RTX PRO 6000 Blackwell 96 GB`, NVIDIA Dec 2026 direct list; third-party retail street `$16,399–$19,999`, full turnkey 1-GPU EPYC workstation `~$25,000`) or **`$4,000`** (`1× RTX 4090 24 GB`, Dec 2026 NIB street; used `$3,000–$3,400`, turnkey host `~$5,500`).
- **Amortization lifetime:** `4` years (`35,040` hours/4 yr, `8,760` hours/year).
- **Annual upkeep (O&M):** `8%` of hardware CapEx per year.
- **System power:** measured scored-window GPU mean watts + `150 W` host chassis overhead, multiplied by `PUE = 1.25`.
- **Electricity tariff:** `$0.1068 / kWh` (EIA September 2026 median U.S. municipal electricity rate; `p10 = $0.0911`, `p90 = $0.18775`).
- **Utilization (`share of hours`):** `50%` duty cycle (`BE50`).
- **Rented `B300 SXM6 AC`:** actual paid hourly rental price `$10.9847 / hr` (no CapEx amortization).

### Formulas

- **Hourly revenue (`earns/hr`):** `output_tok_s × 3,600 × utilization × price_per_1M ÷ 1,000,000`.
  - Baseline API price: `$5.00 / 1M` output tokens; 1-year tick: `$1.75 / 1M` (`65%/yr` price decline, `price × (1 - 0.65)^1`).
- **Hourly cost (`costs/hr`):** `annual_owned_tco ÷ 8,760` for owned cards (`$0.67–$0.69/hr` on `RTX PRO 6000` at `$16,000`, `$0.20/hr` on `RTX 4090` at `$4,000`), or `$10.98/hr` for the rented `B300`.
- **Break-even price (`BE50`):** `costs/hr ÷ (output_tok_s × 3,600 × 0.50 ÷ 1,000,000)`.

### Card-Hour Table (`$5.00 / 1M` Output, `50%` Duty, Dec 2026 `$16,000` / `$4,000` Pricing)

| Bar | Model | Output tok/s | Earns/hr | Costs/hr | Margin/hr | Earns/hr @ `$1.75/1M` | Break-Even (`/1M`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `Atlas-Ingine`, `RTX PRO 6000` | `Inkling-2-Mini` (`96 GB`) | `166.10` | `$1.49` | `$0.67` | `+$0.82` | `$0.52` | `$2.24` |
| `Atlas-Ingine`, `RTX 4090` | `Inkling-2-Mini` (`24 GB`) | `87.11` | `$0.78` | `$0.20` | `+$0.58` | `$0.27` | `$1.29` |
| `llama.cpp` port, `RTX PRO 6000` *(not valid)* | `Inkling-2-Mini` (`Q8_0`) | `9.74` | `$0.09` | `$0.67` | `−$0.58` | `$0.03` | `$38.29` |
| `SGLang 0.5.23`, `RTX PRO 6000` | `Qwen3.8-27B` (`NVFP4`) | `69.83` | `$0.63` | `$0.68` | `−$0.05` | `$0.22` | `$5.41` |
| `Atlas-Ingine` (`PR #127`), `RTX PRO 6000` | `Qwen3.8-27B` (`NVFP4`) | `23.41` | `$0.21` | `$0.67` | `−$0.46` | `$0.07` | `$16.02` |
| `vLLM 0.34.0`, `RTX PRO 6000` | `Qwen3.8-27B` (`NVFP4`) | `19.04` | `$0.17` | `$0.69` | `−$0.51` | `$0.06` | `$20.01` |
| `SGLang 0.5.9`, `RTX PRO 6000` *(not valid)* | `Qwen3.8-27B` (`FP8`) | `12.35` | `$0.11` | `$0.68` | `−$0.57` | `$0.04` | `$30.54` |
| `Atlas-Ingine`, rented `B300 SXM6 AC` | `Inkling-2-Mini` (`268.6 GiB`) | `140.23` | `$1.26` | `$10.98` | `−$9.72` | `$0.44` | `$43.52` |

### Dec 2026 Supply-Shock & Turnkey CapEx Sensitivity Band (`Atlas-Ingine`, `Inkling-2-Mini`)

| Card & Scenario | CapEx | Annual Full Cost | Costs/hr | BE50 (`/1M` out) | BE100 (`/1M` out) | Margin/hr @ `$5/1M` | Ratio vs. B300 Rent |
|---|---:|---:|---:|---:|---:|---:|---:|
| `RTX PRO 6000` — Pre-shock cost-bundle baseline | `$11,500` | `$4,394.54` | `$0.50` | `$1.68` | `$0.84` | `+$0.99` | `21.9×` cheaper |
| **`RTX PRO 6000` — Dec 2026 NVIDIA direct list (headline)** | **`$16,000`** | **`$5,879.54`** | **`$0.67`** | **`$2.24`** | **`$1.12`** | **`+$0.82`** | **`16.4×` cheaper** |
| `RTX PRO 6000` — Dec 2026 third-party retail street high | `$19,999` | `$7,199.21` | `$0.82` | `$2.75` | `$1.37` | `+$0.67` | `13.4×` cheaper |
| `RTX PRO 6000` — Full turnkey 1-GPU EPYC workstation | `$25,000` | `$8,849.54` | `$1.01` | `$3.38` | `$1.69` | `+$0.48` | `10.9×` cheaper |
| `RTX 4090` — Used street baseline | `$3,500` | `$1,600.84` | `$0.18` | `$1.17` | `$0.58` | `+$0.60` | `60.1×` cheaper |
| **`RTX 4090` — Dec 2026 NIB retail street (headline)** | **`$4,000`** | **`$1,765.84`** | **`$0.20`** | **`$1.29`** | **`$0.64`** | **`+$0.58`** | **`54.5×` cheaper** |
| `RTX 4090` — Full turnkey 4090 host | `$5,500` | `$2,260.84` | `$0.26` | `$1.65` | `$0.82` | `+$0.53` | `42.6×` cheaper |

*Historical provenance note: `sovereign_dc_econ_results.json` (`25da36d0`) retains the original `$11,500` / `$3,500` pre-shock inputs verbatim; the Dec 2026 `$16,000` / `$4,000` headline numbers and sensitivity band above apply the exact same `yearly()` and `breakeven()` formula from `sovereign_dc_econ_model.py` to live Dec 2026 hardware prices.*

---

## 3. Scored-Window Telemetry Methodology

Every power figure on both v4 charts is the mean GPU power (`power_w`) filtered strictly to the target GPU model and to the `[start_time, end_time]` interval recorded in the run's `profile_export_aiperf.json` (excluding model load, warmup, and cooldown idle periods). On dual-GPU workstations, non-target GPUs are filtered out before averaging (`743` / `1,911` idle companion-GPU rows excluded on `RTX PRO 6000` `Inkling-2-Mini` `900 s` / `3,600 s`).

---

## 4. Software & Weight Pins

- **`Atlas-Ingine` `Qwen3.8-27B` valid AgentX (`PR #127`):** benchmarked at `403c5dbe133a89cb51f81087ce8c3703c81caf58` (Pass-2 hardened `00f6ff0a1f6b513dc85de61437897fe7500f540e`, merged to `main` as `419f88843396d179b5f9719656ec72542b528715`), compiled for `sm_120a` / CUDA `13.4` (`ingine-serve` binary SHA-256 `2466d56161e33705928bc6285e8cfa5a3efd6161564c8ce72632ef27d7a98f6f`; prior `PR #124` commit `6daeea3c` / `e6f1d029` preserved in `SCOREBOARD_27B_3WAY_SUMMARY.md`).
- **`Atlas-Ingine` `B300` calibration:** commit `cf3313b3183e36a5753fc7d19d9d5bbfc1b6e515`, compiled for `sm_103a` / CUDA `13.0` (`ingine-serve` binary SHA-256 `1010353494a572a0d58640f813656d3b3a07b403def1c4d0f957907cc76a887b`).
- **`Atlas-Ingine` `100M` `RTX 5090` run:** `main` commit `965944cd`.
- **`llama.cpp` third-party port:** `pcuenca/llama.cpp` branch `inkling2-loop`, commit `d7cb78c913ca76062302e8ffb5996ba3a946e41b`.
- **`Inkling-2-Mini` weights:** `satellitedown/Inkling-2-Mini-abliterated-ingine` HF rev `cea73d67cd0e424c14c8b5cd276a9a2c2a5d7cbd` (`NVFP4`); `ggml-org/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q8_0.gguf` (`sha256: d57542f8aea5d7639beba5fc4ae7f584754916f63ac5d5a69328c27f652f45da`).
- **`Qwen3.8-27B` weights:** `Qwen3.8-27B-NVFP4` (`20.42 GiB` safetensors, ModelOpt `MIXED_PRECISION` NVFP4 MLP + FP8 E4M3 attention/GDN, Apache-2.0).

---

## 5. Source Artifact SHA-256 Pins

### In-Repository Artifacts (`docs/evidence/foveated/`)

| Key | Repository Path | SHA-256 |
|---|---|---|
| `agentx` | [../foveated/gold2_agentx_matched_engines/summary.json](../foveated/gold2_agentx_matched_engines/summary.json) | `3454aa13a615a6e31be40d66f94eed19e7d826cf65204dc4aa421bb137837f29` |
| `ruler` | [../foveated/gold1_ruler13_babilong_qtail24/gold1_summary.json](../foveated/gold1_ruler13_babilong_qtail24/gold1_summary.json) | `40c79fc20ae44499962316d84c15ff5327151440b031a3c161037b6680f82d8d` |
| `100m` | [../foveated/thermal_kv_100m_rtx5090/thermal_kv_100m_rtx5090_eval.json](../foveated/thermal_kv_100m_rtx5090/thermal_kv_100m_rtx5090_eval.json) | `ced3b0654ed8767cd4081d0969fde5842ba879141d6397fe90ad27ebb975cf89` |
| `4090` | [../foveated/agentx_4090/local_4090_c4_3600s_ecache/profile_export_aiperf.json](../foveated/agentx_4090/local_4090_c4_3600s_ecache/profile_export_aiperf.json) | `8e716d1ed2a3ecf8d755763ad9f3bb85c0d1f4555b360bb1d3b7b6a3421ee2fc` |
| `power_r4090` | [../foveated/agentx_4090/local_4090_c4_3600s_ecache/gpu_telemetry.csv](../foveated/agentx_4090/local_4090_c4_3600s_ecache/gpu_telemetry.csv) | `fc1401db194e00e05fc1ee17ad57af60b904eae7719959c1f45ae2ad7a4824cf` |
| `power_pro` | [../foveated/agentx_pro6000/pro6000_c4_900s_vram576k/gpu_telemetry.csv](../foveated/agentx_pro6000/pro6000_c4_900s_vram576k/gpu_telemetry.csv) | `b8c9d6df937880f9ab5ef3c9f736ff8a9f53bdb0c4c31f0da701665ac2a2d21b` |

### Companion Archive Exports (Pinned by SHA-256, Raw Logs Not Committed to Git)

| Key | Logical Artifact | SHA-256 |
|---|---|---|
| `27b` | `SCOREBOARD_27B_3WAY.json` (`Qwen3.8-27B` 3-engine aggregate) | `5430aea6d46dd24acb6eec0e5920a3fee18b78a5c3cb61054ba70ac5808f6fec` |
| `27b_sglang` | `SGLang 0.5.23` `Qwen3.8-27B` `profile_export_aiperf.json` | `dc6cfe94265e0c3dc972c9bc34d6a07a81d3836c97c834fafd661e47db944d98` |
| `27b_vllm` | `vLLM 0.34.0` `Qwen3.8-27B` `profile_export_aiperf.json` | `959a38484dc807159d617955597c4af048f3200d3ecd107ef6ea675af4b08be2` |
| `27b_ours27` | `Atlas-Ingine` (`PR #127`, `403c5dbe`) `Qwen3.8-27B` `profile_export_aiperf.json` | `b183770219ad869a942c2c35869346a02e9e13e23d5bee5b36cfd7c532ad322b` |
| `power_sg0523` | `SGLang 0.5.23` `Qwen3.8-27B` `gpu_telemetry.csv` | `2ad5c61949dc115bc4bc6a3af154f2ffcab5133c4a2addb45732615f170d14c1` |
| `power_vllm` | `vLLM 0.34.0` `Qwen3.8-27B` `gpu_telemetry.csv` | `7168c521e0b7bfc4e12488354d20b693999a01fbdf7832e94d296ac9ab28b9c9` |
| `power_ours27` | `Atlas-Ingine` (`PR #127`, `403c5dbe`) `Qwen3.8-27B` `gpu_telemetry.csv` | `847f787e9f26837519e54a2ca82a0a5577a6e5e9e7fcb80c517168fa8c716842` |
| `power_llama` | `llama.cpp` branch `Inkling-2-Mini` `Q8_0` `gpu_telemetry.csv` | `bb616d777ffbf6925a98938ee5af7471f32ce538f67aebf72754ac9dafe7ab28` |
| `power_sg059` | `SGLang 0.5.9` `Qwen3.8-27B` `FP8` `gpu_telemetry.csv` | `243eafa244a00615ba847fc71f88aabce5f75494d9652bcf0411f6ccb7f427e0` |
| `b300` | Rented `1× B300` `Atlas-Ingine` `profile_export_aiperf.json` | `fc11ec43d4fbcab0390cc6e4429458fdaee5b3dc2c41b3c6111a4251bd20aa43` |
| `b300_summary` | Rented `1× B300` `calibration_summary.json` | `e63bc5a773b0faa3618261cd525fc411ad8b5558ca6c4dbfe3fd94dd9bacfcf3` |
| `power_b300` | Rented `1× B300` `Atlas-Ingine` `gpu_telemetry.csv` | `b8e5b947825c00f4c7978f7874823c4134e24fc8f98dcead533f415787e2f10c` |
| `cost` | `sovereign_dc_econ_results.json` (TCO & BE50 model outputs) | `25da36d05f91383bee2280ed2768a6090765e473a421b48ab5ace938b2f9aa85` |
| `ruler_pub` | `NVIDIA/RULER` upstream README (`db43f92f`) reference snapshot | `f3aae5bbd58fcd7de32aab099c455dd2bbc1da23a2efee9db3071eb9fbf894a3` |
