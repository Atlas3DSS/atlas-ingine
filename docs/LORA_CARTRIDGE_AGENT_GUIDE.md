# LoRA Cartridge Technical Reference (Agents and Engineers)

Date: 2026-11-28.

Human-readable overview (one page): [LORA_EXPLAINER.md](LORA_EXPLAINER.md).
Image/video stacking and blend-manifold measurements (Stages 1, 2, 2b): [LORA_MANIFOLD_STACKING_REPORT.md](LORA_MANIFOLD_STACKING_REPORT.md).

## 1. Scope and status

This reference consolidates two verified artifacts:
1. **261-adapter CPU extraction catalog** (`0` GPU used; exact FP64 QR-SVD + 106-bit MoE certification, pinned extractor `Atlas3DSS/atlas-ingine` commit `9e138db661a89211dc5443f2766acfe94b1f33db`): `15` trained LLM PEFT LoRA checkpoints across `5` families and `246` stored public HuggingFace adapter exports (`202` grouped into `42` multi-adapter compatibility atlases + `44` singletons) across 3 license tiers (`31` permissive, `68` community, `147` non-commercial or unknown).
2. **`Qwen3.5-4B` development-set cartridge selection (`val_dev`, `n = 180`)** on `Tesla V100-PCIE-32GB` (`float16`, `batch_size = 24`, `max_new_tokens = 2048`): compares unmodified base, full LoRA checkpoints (`epochs 2, 3, 4`), four compressed cartridge presets (`<= 15 MiB`), and a random-orthogonal control size-matched within `14` bytes (`control_max_rel_frobenius_inner = 1e-6`, `exact_frob_energy_retained_pct = 0.0`).

**Not yet reported here:** The locked `1,121`-item blind test (plus `30` separate preservation items) for `Qwen3.5-4B` is in progress. Do not treat `val_dev` (`n = 180`) selection numbers as blind generalization results.

---

## 2. Five-family LLM LoRA ridge concentration (15 checkpoints)

Exact FP64 QR-SVD energy concentration before quantization in rank-1 (`R1%`), rank-2 (`R2%`), effective rank (`EffR`), routing classification, and INT4 cartridge footprint:

| Checkpoint | Family | Matrices | R1% | R2% | EffR | Routing | INT4 MiB |
|---|---|---:|---:|---:|---:|---|---:|
| `t2b_deepseek_v41_1017_epoch_2_weights` | `deepseek-v4.1-flash-1017` | 120 | 92.0% | 96.0% | 1.57 | `RIDGE_STEERABLE` | 0.6528 |
| `t2b_deepseek_v41_1017_epoch_3_weights` | `deepseek-v4.1-flash-1017` | 120 | 92.9% | 96.7% | 1.49 | `RIDGE_STEERABLE` | 0.6528 |
| `t2b_deepseek_v41_1017_epoch_4_weights` | `deepseek-v4.1-flash-1017` | 120 | 93.4% | 97.1% | 1.45 | `RIDGE_STEERABLE` | 0.6528 |
| `t2b_glm53_flash_epoch_2_weights` | `glm-5.3-flash` | 169 | 68.3% | 75.6% | 5.21 | `RIDGE_STEERABLE` | 1.2362 |
| `t2b_glm53_flash_epoch_3_weights` | `glm-5.3-flash` | 169 | 77.1% | 82.9% | 3.60 | `RIDGE_STEERABLE` | 1.2362 |
| `t2b_glm53_flash_epoch_4_weights` | `glm-5.3-flash` | 169 | 84.7% | 89.1% | 2.53 | `RIDGE_STEERABLE` | 1.2362 |
| `t2b_inkling_mini_free_epoch_2_weights` | `inkling-2-mini` | 144 | 66.8% | 75.0% | 5.46 | `RIDGE_STEERABLE` | 0.4461 |
| `t2b_inkling_mini_free_epoch_3_weights` | `inkling-2-mini` | 144 | 73.2% | 80.1% | 4.43 | `RIDGE_STEERABLE` | 0.4461 |
| `t2b_inkling_mini_free_epoch_4_weights` | `inkling-2-mini` | 144 | 79.7% | 85.1% | 3.50 | `RIDGE_STEERABLE` | 0.4461 |
| `t2b_qwen35_4b_epoch_2_weights` | `qwen3.5-4b` | 152 | 42.9% | 55.6% | 10.88 | `RIDGE_STEERABLE` | 0.6262 |
| `t2b_qwen35_4b_epoch_3_weights` | `qwen3.5-4b` | 152 | 48.1% | 59.6% | 9.53 | `RIDGE_STEERABLE` | 0.6262 |
| `t2b_qwen35_4b_epoch_4_weights` | `qwen3.5-4b` | 152 | 56.2% | 65.8% | 7.65 | `RIDGE_STEERABLE` | 0.6262 |
| `t2b_qwen38_27b_epoch_2_weights` | `qwen3.8-27b` | 304 | 60.2% | 70.4% | 6.52 | `RIDGE_STEERABLE` | 1.8835 |
| `t2b_qwen38_27b_epoch_3_weights` | `qwen3.8-27b` | 304 | 70.5% | 78.6% | 4.71 | `RIDGE_STEERABLE` | 1.8835 |
| `t2b_qwen38_27b_epoch_4_weights` | `qwen3.8-27b` | 304 | 80.5% | 86.1% | 3.26 | `RIDGE_STEERABLE` | 1.8835 |

Across consecutive epochs of the same training run (`n = 3` per family), same-backbone exact Frobenius cosine stays high (`mean 0.863–0.926`, `max 0.934–0.964`, `max subspace overlap 0.966–0.982`), and rank-1 concentration rises monotonically with epoch across all five families.

---

## 3. `Qwen3.5-4B` development-set cartridge selection (`n = 180`)

Selection rule (`val_dev`, `70` math + `60` code + `50` toolcall = `180` items; `V` = equal-weight macro mean of the three splits; `0` infra errors across all arms):
1. Pick best full LoRA epoch by max `V`: `full_epoch_2` (`V = 0.5113`, micro `0.4722`) beat `full_epoch_3` (`0.5033`) and `full_epoch_4` (`0.5037`).
2. Pick smallest preset `<= 15 MiB` within `0.005` of max `V`: `rank1_top80pct_blocks_fp16` (`1.4023 MiB`, `1,470,385` bytes, `121/152` matrices, `78.12×` compression) beat `rank2_all_fp16` (`3.4795 MiB`, `V = 0.4781`), `rank1_all_fp16` (`1.7683 MiB`, `V = 0.4695`), and `rank1_all_int4` (`0.6262 MiB`, `V = 0.4505`).

| Arm (`Qwen3.5-4B`, `val_dev`, `n = 180`) | Size (MiB) | Macro `V` | Micro Pass | Math (`/70`) | Code (`/60`) | Toolcall (`/50`) | Truncated | `PARSE_FAIL` | `outcomes_sha256` (prefix) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `base` | `0.00` | `0.3311` | `51/180` (`28.3%`) | `0` | `8` | `43` | `106` | `4` | `6e7932e1c90f` |
| `full_epoch_2` | full LoRA | `0.5113` | `85/180` (`47.2%`) | `11` | `31` | `43` | `60` | `1` | `3467dfae6b50` |
| `ep2_rank1_top80pct_blocks_fp16` | `1.4023` | `0.5170` | `87/180` (`48.3%`) | `15` | `31` | `41` | `52` | `6` | `812667326ba8` |
| `rand_orth_control` (`seed 20261128`) | `1.4023` | `0.3367` | `52/180` (`28.9%`) | `0` | `9` | `43` | `107` | `4` | `550f3b00694b` |

- **Control comparison:** The random-orthogonal control is size-matched within `14` bytes (`1,470,399` vs `1,470,385` bytes) with `exact_frob_energy_retained_pct = 0.0` (`max_rel_frobenius_inner = 1e-6`), and this seeded control scored close to `base` on `val_dev` (`+0.0056` macro `V`, `+1` pass out of `180`).
- **Failure-mode detail:** All `6` `PARSE_FAIL` rows on `ep2_rank1_top80pct_blocks_fp16` occur in `toolcall` (`41/50` vs `43/50` for `full_epoch_2`). Strict grading retains every syntax failure as a fail.

---

## 4. Public LoRA compatibility atlases (`246` stored exports, `202` grouped in `42` atlases, `44` singletons)

Across `246` stored public LoRA exports (`202` grouped into `42` multi-adapter atlases by exact target-layer signature and license tier; `44` singletons):
- **Large diverse groups stay low-overlap:** `FLUX.1-dev` (`n = 18`, `max |cos| = 0.0687`, `0` conflicts `>= 0.25`; second signature `n = 15`, `max |cos| = 0.0323`, `0` conflicts), `SDXL-1.0` (`n = 17`, `max |cos| = 0.1044`, `0` conflicts), `Wan2.1-I2V-14B` (`n = 10`, `max |cos| = 0.0675`, `0` conflicts), `Wan2.2-T2V-A14B` (`n = 8`, `max |cos| = 0.0058`, `0` conflicts), `Krea-2` (`n = 7`, `max |cos| = 0.0971`, `0` conflicts).
- **Geometric conflicts (`|cos| >= 0.25`) cluster in duplicate/same-recipe families or shared accelerators:** `SDXL-1.0` accelerators (`n = 3`, `max |cos| = 0.3825`, `1` conflict), `MiniMax-H3` (`n = 9`, `max |cos| = 1.0`, `22` conflicts), `LTX-2.3-22B` (`n = 6`, `max |cos| = 1.0`, `15` conflicts), `Qwen2.5-1.5B-Instruct` (`n = 2`, `max |cos| = 0.2981`, `1` conflict).

Full Stage 1 FP64 Gram contractions, Stage 2 (`352` PNGs), and Stage 2b (`128` scored records: `80` new + `48` reused) visual/metric audits are in [LORA_MANIFOLD_STACKING_REPORT.md](LORA_MANIFOLD_STACKING_REPORT.md).
