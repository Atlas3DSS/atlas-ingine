# First-Principles Audit of ComfyUI and Diffusers Multimodal Execution Paths and Native C++/CUDA Replacement Plan

**Scope:** MiniMax-H3 (Image and FL2VA video+audio), Krea-2, Qwen3-TTS (12 Hz), YuE2 (3B MoT + Oobleck VAE), and shared ComfyUI (pinned commit `40c012d27`) / Diffusers runtime layers.  
**Evidence receipts:**
- **Measured production timing baselines:** RTX PRO 6000 Blackwell 7-stage benchmark cards (`rtx_pro_6000_blackwell_colab_g4`, `rtx_pro_6000_blackwell_workstation`) and YuE2 Gate-0 receipt (`packetD_yue2_native_gate0_report.json`).
- **Pinned local reproducer (included in this PR):** [`scripts/repro_multimodal_microproofs.py`](../scripts/repro_multimodal_microproofs.py), which separates (a) wrapped end-to-end and per-component `mux_s` workload runs with MP4 SHA-256 verification, (b) exact ComfyUI `40c012d27` `vae.py` RoPE coordinate math across all three decoder classes (`NonCausalViT3DDecoder`, `ViT3DDecoder`, and `PH3ImageDecoder`), and (c) isolated synthetic BF16 vs FP32 arithmetic micro-proofs.
**Companion artifact:** Phase 1 zero-dependency pure-C11 universal Plato's Key core ([`platos_key_c/include/platos_key.h`](../platos_key_c/include/platos_key.h), merged via PR `#38` at `1718b63` / `ab2af4b`).

---

## 1. Summary of Measured Overhead and Silent Numerical Failures

On the RTX PRO 6000 Blackwell Server Edition (`rtx_pro_6000_blackwell_colab_g4`, 94.97 GiB VRAM), the four native C++/CUDA `atlas-ingine` text stages complete in **2.999 s** warm total, while the three Python/ComfyUI/Transformers media stages take **83.527 s** (**96.5%** of the 86.526 s 7-stage warm total). Across the four audited multimodal pipelines, two distinct classes of defects dominate:

1. **Silent BF16 arithmetic precision loss (isolated synthetic micro-proofs; end-to-end rendered PSNR/SSIM/VMAF/FAD on production checkpoints not yet measured):**
   All numerical figures in Section 2 are produced by [`scripts/repro_multimodal_microproofs.py`](../scripts/repro_multimodal_microproofs.py) against the exact operator formulas in ComfyUI (`40c012d27`), Diffusers, Qwen3-TTS, and YuE2. They establish deterministic BF16 rounding mechanisms rather than claiming measured perceptual degradation on production checkpoints:
   - **BF16 AdaLN modulation swamping** (`(1 + scale)` in BF16): scales in `[-0.00196, +0.00392]` round to exact `1.0` (100% annihilation); `scale = 0.01` loses **21.88%** relative accuracy.
   - **Synthetic BF16 residual stream stagnation** (50 blocks / 100 gated adds of `N(0, 0.02^2)` into `N(0, 8^2)`): **53.05%** of nonzero element updates round to zero, accumulating **1.39%** relative L2 drift (`max_abs = 0.9915`) vs FP32 accumulation.
   - **BF16 RoPE coordinate and table truncation (three distinct ComfyUI `40c012d27` `vae.py` decoder paths):**
     - `NonCausalViT3DDecoder` (Sol-H3-VAE, `vae.py:495 -> :541 -> :271-281`) builds FP32 window-local coordinates (`tb = 5`, `ws = 16`), then casts `ids` to BF16 at `:541` before `pos_embed()`. Spatial `ws = 16` coordinates are exact dyadics (`0.0` error), while temporal `tb = 5` fifths incur `max_coord_err = 0.000781` (**`0.2813°`** pre-trig error); combined with `:281` BF16 table casting, `table_max_abs_err = 0.005436` and `max |det - 1| = 0.004013`.
     - Generic causal `ViT3DDecoder` (`vae.py:252-260`, `:403-420`) computes global normalized `(T, H, W)` coordinates in BF16 via `create_token_ids()`. On a non-power-of-two global temporal axis (`T = 61`, causal `ViT3DDecoder` path, *not* `NonCausalViT3DDecoder`), `max_coord_err = 0.003842` (**`1.3832°`** pre-trig error).
     - `PH3ImageDecoder` (`vae.py:21`, `:438-440`) overrides `_token_ids()` to pair global `(H, W)` from `create_token_ids()` (`0.0` coord error on power-of-two `H = W = 64`) with a fixed temporal third axis `PH3_IMAGE_FRAME_POSITION = 2.0 * (0.5 / 7) - 1.0 = -6/7` cast via `torch.full_like(..., -6/7)` in BF16 (`-0.85546875`), incurring **`0.001674107`** absolute coordinate error (**`0.60268°`** pre-trig angle error) before `:281` BF16 table casting (`table_max_abs_err = 0.010209`, `max |det - 1| = 0.004608`).
   - **Synthetic ODE integrator state truncation to BF16:** Diffusers `FlowMatchEulerDiscreteScheduler.step()` upcasts `sample` to FP32, adds `dt * model_output`, then truncates `prev_sample` back to `model_output.dtype` (BF16) on every step (`Flux2Pipeline` hits this; `ZImagePipeline` explicitly works around it). In a 28-step synthetic loop, **9.94%** of elements stall on steps 20–27 (`0.89%` relative L2 drift). YuE2 `CachedNAR.solve()` runs its 32-step midpoint ODE in BF16 (`dt/2 = 0.015625`), stalling **21.90%** of synthetic half-step updates and **11.35%** of full-step updates (`0.96%` relative L2 drift), while `_shift_t_value` in BF16 collapses a 32-point logit-normal grid to **30** distinct timesteps (`max_abs_err = 0.006587`).
   - **Non-unit BF16 VAE tile-blend ramps (tiled causal `ViT3DDecoder` paths only; bypassed by Sol-H3 `decode_noncausal`):** ComfyUI `MiniMaxH3VideoVAE.blend()` (`vae.py:710-727`) computes `weight_a = 1 - pos/ext` and `weight_b = pos/ext` in BF16. On tiled causal paths at `768x448`, `split_tiles(768)` produces horizontal overlaps `[96, 80, 80]`, where **30.0%** (`ext = 80`) and **33.3%** (`ext = 96`) of overlap columns violate exact `weight_a + weight_b == 1.0` (`max_err = 0.001953`), causing **16.25%–19.79%** of constant-patch (`0.7`) BF16 blended pixels to drift by up to `0.003906`.
2. **Severe systems, diagnostic, and launch overhead hidden behind framework abstractions:**
   - **24.692 s–34.273 s aggregate `mux_s` post-processing block** (`31.2%` of Colab G4 warm video latency; `24.2%` on workstation): `run_card_981_7stage.py:823-839` times **five** operations inside `mux_s` on `r == 0` (`write_wav_pcm16`, `mux_mp4` including `TemporaryDirectory` PNG cleanup, midframe PNG save without SHA, `motion_l1`, and `audio_rms`). Wrapped end-to-end runs via [`scripts/repro_multimodal_microproofs.py`](../scripts/repro_multimodal_microproofs.py) on 243 synthetic `768x448` RGB24 frames + 10.125 s 32 kHz stereo audio (**16.8204 s** wrapped baseline) expose **two** large taxes:
     1. `mux_mp4` (`10.2217 s`, `60.8%` of wrapped baseline): 243 single-threaded PIL PNG saves (`8.8591 s`) + `ffmpeg` PNG decode/x264/aac (`1.3050 s`) + `TemporaryDirectory` PNG cleanup (`0.0515 s`) + SHA-256. Streaming raw RGB24 via `pipe:0` cuts isolated `mux_mp4` to **1.7936 s** (**5.70x**, byte-for-byte **SHA-256 identical** `8,576,527 B` MP4, `c1231d837bc9...`) or **1.0525 s** with `-preset veryfast` (**9.71x**).
     2. `motion_l1` (`6.5563 s`, `39.0%` of wrapped baseline): `frames_u8[1:].astype(np.float32) - frames_u8[:-1].astype(np.float32)` materializes ~4 GiB of transient full-clip FP32 arrays on CPU. Replacing it with a streaming frame-by-frame `int16` loop computes the exact same `motion_l1` (`6.064`) in **0.1289 s**.
     3. `write_wav_pcm16` (`0.0057 s`), midframe PNG (`0.0359 s`), and `audio_rms` (`0.0008 s`) total **0.0424 s** (`0.25%`). Across full wrapped `r == 0` runs, replacing *only* `mux_mp4` yields **13.9125 s** (**1.21x**); replacing *both* `mux_mp4` and FP32 `motion_l1` yields **1.7719 s** (`libx264` default, SHA-256 identical MP4, **9.49x**) or **1.2235 s** (`-preset veryfast`, **13.75x**).
   - **Suspected step-0 lazy H2D / VBAR fault tax (hypothesis — not directly timed):** ComfyUI aimdo reports `cold_load_s = 0.210 s` on Colab G4 `video_10s` while `dit_s = 51.251 s` is recorded only as a 12-step aggregate without per-step or H2D transfer telemetry. Because `load_diffusion_model()` allocates `meta`/VBAR shells and defers mmap faults, pinned staging, and H2D transfer until first weight use (`comfy/ops.py`), step-0 residency faults are hypothesized to account for a material fraction of `dit_s` pending direct step-0 profiling.
   - **Per-step text-fusion recomputation in Krea-2:** `Krea2.forward()` re-executes the full 4-block `TextFusionTransformer` (`B*L x 12 x 2560` layerwise fusion + projector + 2 refiner blocks) on every denoising step despite timestep-invariant conditioning.
   - **Nested `GenerationMixin.generate()` inside `Qwen3TTSTalker.forward()`:** Qwen3-TTS invokes a full HuggingFace `code_predictor.generate(max_new_tokens=15, output_hidden_states=True)` inside every 12 Hz talker step (~71 frames for 5.92 s speech = 1,065 ungraphed subtalker steps + discarded hidden states + `cache_position[0] == 0` per-step CUDA sync), yielding **3.858 s** on Colab G4 and **8.071 s** (`RTF 1.363`, slower than realtime) on workstation PRO 6000.
   - **YuE2 eager AR + per-layer KV concatenation:** `organ_sidecar.py` forces `backend="torch-eager"`, disabling `GraphAR` CUDA graphs across ~2,000–3,000 AR tokens (`26.99 s` = **85.4%** of `31.59 s` warm 60.6 s song generation), while `CachedNAR.velocity()` runs `torch.cat((ar_k, k[0]))` 1,792 times per chunk and `YuE2VAE` recomputes legacy `weight_norm` across ~45 conv layers plus unfused 6-kernel `SnakeBeta`.

### Measured Baseline Table

| Pipeline / Stage | Hardware (Measured Receipt) | Cold Load | Warm Total | Dominant Measured Subtimings | Peak VRAM |
|---|---|---:|---:|---|---:|
| **MiniMax-H3-Image** (`1024x1024`, 6 steps, INT8 ConvRot + Plato's Key) | RTX PRO 6000 Server (Colab G4) | 1.189 s | 0.618 s | `dit_s = 0.546 s`, `vae_s = 0.072 s`, `plato_key = 0.0286 ms` | 20.76 GiB |
| **MiniMax-H3-Image** (Stock BF16 DiT + 32B Qwen3-VL) | RTX PRO 6000 Server (Colab G4) | 169.046 s | 1.224 s | `dit_load = 97.77 s`, `text_enc_load = 70.96 s`, `dit = 0.87 s` | 65.05 GiB |
| **MiniMax-H3 FL2VA** (`768x448`, 243f / 10.125 s, 12 steps) | RTX PRO 6000 Server (Colab G4) | 0.210 s* | 79.051 s | `dit = 51.251 s`*, `mux_s = 24.692 s`†, `vvae = 2.877 s`, `avae = 0.230 s` | 22.11 GiB |
| **MiniMax-H3 FL2VA** (`768x448`, 243f / 10.125 s, 12 steps) | RTX PRO 6000 Workstation (workstation) | 2.113 s* | 141.808 s | `dit = 98.915 s`*, `mux_s = 34.273 s`†, `vvae = 8.134 s`, `avae = 0.486 s` | 22.20 GiB |
| **Qwen3-TTS-12Hz-1.7B** (5.92 s speech, 24 kHz) | RTX PRO 6000 Server (Colab G4) | 29.167 s | 3.858 s | `tts_gen_s = 3.858 s`, `RTF = 0.652` | 4.09 GiB |
| **Qwen3-TTS-12Hz-1.7B** (5.92 s speech, 24 kHz) | RTX PRO 6000 Workstation (workstation) | 11.231 s | 8.071 s | `tts_gen_s = 8.071 s`, `RTF = 1.363` | 4.09 GiB |
| **YuE2-3B + Oobleck VAE** (60.64 s stereo 48 kHz) | RTX PRO 6000 Server (Colab G4) | 4.370 s | 31.590 s | `plan = 10.83 s`, `semantic = 16.16 s`, `nar_synth = 1.15 s`, `vae = 3.45 s` | 8.65 GiB |

\* `dit_s` is the 12-step aggregate wall time (no per-step or H2D transfer telemetry was captured on these cards; aimdo lazy VBAR loading reports `0.210 s`–`2.113 s` for `cold_load_s`, so first-use H2D transfer inside step 0 is inferred from source code rather than directly timed).  
† `mux_s` in `run_card_981_7stage.py:823-839` (`r == 0`, 1 repeat on both cards) aggregates `write_wav_pcm16`, `mux_mp4`, midframe PNG, `motion_l1`, and `audio_rms`.

---

## 2. Silent Compounding Numerical Bugs (Exact File:Line Audit & Synthetic Micro-Proofs)

*Evidence scope: All quantitative drift figures in this section come from isolated synthetic BF16 vs FP32 arithmetic simulations in [`scripts/repro_multimodal_microproofs.py`](../scripts/repro_multimodal_microproofs.py) reproducing the exact operator expressions at the cited source lines. End-to-end production visual/audio quality deltas (PSNR, SSIM, VMAF, FAD) on real checkpoints are not measured here and remain gated to hardware A/B validation.*

### 2.1 BF16 RoPE Coordinate Truncation and Non-Orthogonal Rotation Tables
- **Locations (ComfyUI commit `40c012d27`):**
  - `ComfyUI/comfy/ldm/minimax/model.py:156-162`, `:560`, `:652` (`rope_freqs`, `rope_rotation_table`)
  - `ComfyUI/comfy/ldm/minimax/vae.py:21`, `:252-260`, `:271-281`, `:403-420`, `:431-440` (`PH3_IMAGE_FRAME_POSITION`, `create_token_ids`, `RotaryEmbeddingND`, `ViT3DDecoder`, `PH3ImageDecoder`)
  - `ComfyUI/comfy/ldm/minimax/vae.py:495`, `:541` (`NonCausalViT3DDecoder._build_geometry`, `NonCausalViT3DDecoder.iter_decode`)
  - `YuE2-3B/modeling_yue2.py:155` (`RotaryEmbedding`)
- **Mechanism (strictly separated across all three VAE decoder classes):**
  - **DiT (`minimax/model.py`):** `PackedLayout` builds `position_ids` in `float64` to preserve exact `FRAME_RESCALE = 5/3`, then `rope_freqs()` truncates positions to `float32` before multiplying `inv_freq`, and `rope_rotation_table()` casts `[cos, -sin, sin, cos]` to `h.dtype` (`bfloat16`, 7-bit significand).
  - **Sol-H3-VAE (`NonCausalViT3DDecoder`, `vae.py:495 -> :541 -> :271-281`):** does *not* call `create_token_ids()`. `_build_geometry()` (`L495`) computes **window-local FP32** coordinates `((torch.arange(n) + o) % m + 0.5) / m * 2 - 1` with temporal block `tb = 5` and spatial window `ws = 16`. `iter_decode()` (`L541`) explicitly casts `ids[None, r0:r1].to(z.dtype)` (BF16) before calling `self.pos_embed()`, and `RotaryEmbeddingND.forward()` (`L281`) casts the resulting `[c, -s, s, c]` table to BF16.
  - **Generic causal `ViT3DDecoder` (`vae.py:252-260`, `:403-420`):** calls `create_token_ids((T, H, W), device, x.dtype)` directly in BF16, evaluating global normalized coordinates `torch.arange(0.5, dim_size, dtype=bf16) / dim_size * 2.0 - 1.0`, then casting the trig table to BF16 at `L281`.
  - **`PH3ImageDecoder` (`vae.py:21`, `:438-440`):** overrides `_token_ids()` to call `create_token_ids((H, W), device, dtype)` for spatial axes and prepends a fixed temporal axis via `torch.full_like(ids[..., :1], PH3_IMAGE_FRAME_POSITION)` where `PH3_IMAGE_FRAME_POSITION = 2.0 * (0.5 / 7) - 1.0 = -6/7`. In BF16, `-6/7` rounds to `-0.85546875` before `pos_embed()` runs, followed by `:281` BF16 rotation-table casting.
- **Reproducible arithmetic measurements (`scripts/repro_multimodal_microproofs.py`):**
  - Generic BF16 `[cos, -sin, sin, cos]` table over `[-8, 8]` rad: `max |cos^2 + sin^2 - 1| = 0.005508`, RMS `0.002153`, `max phase error = 0.1572°`.
  - **`NonCausalViT3DDecoder` (`vae.py:495 -> :541 -> :281`, `T = 61, H = 28, W = 48`):** spatial `ws = 16` window coordinates are exact dyadics (`0.0` coord error); temporal `tb = 5` fifths (`±0.4, ±0.8`) incur `max_coord_err = 0.000781` (**`0.2813°`** pre-trig angle error), yielding combined table `max_abs_err = 0.005436` and `max |det - 1| = 0.004013` vs pure FP32.
  - **Generic causal `ViT3DDecoder` (`vae.py:252-260` `create_token_ids`):** on global `T = 61` (causal `ViT3DDecoder` path), `max_coord_err = 0.003842` (**`1.3832°`** pre-trig angle error).
  - **`PH3ImageDecoder` (`vae.py:21, 438-440`, `H = W = 64`):** spatial coordinates are exact dyadics (`0.0` error), while the fixed temporal axis `-6/7 -> -0.85546875` incurs **`0.001674107`** absolute coordinate error (**`0.60268°`** pre-trig angle error), yielding combined table `max_abs_err = 0.010209` and `max |det - 1| = 0.004608` vs pure FP32.

### 2.2 BF16 AdaLN-Zero `(1 + scale)` Deadzone and Synthetic Residual Stream Stagnation
- **Locations:**
  - `ComfyUI/comfy/ldm/minimax/model.py:259-270`, `:317-321` (`_mod_affine`, `_mod_gate`)
  - `ComfyUI/comfy/ldm/krea2/model.py:179-218` (`DoubleStreamBlock`, `SingleStreamBlock`)
  - `ComfyUI/comfy/ldm/minimax/vae.py:373-375` (`TransformerBlock.post_attention`)
- **Mechanism:**
  - Both MiniMax-H3 and Krea-2 evaluate `h * (1.0 + scale.to(bf16)) + shift.to(bf16)` in BF16. Because BF16 has ULP `2^-7 = 0.0078125` on `[1.0, 2.0)` and `2^-8 = 0.00390625` on `[0.5, 1.0)`, small learned AdaLN scales near zero vanish into `1.0` before multiplying `h`.
  - MiniMax-H3 adds 100 gated residual updates (`50 blocks x 2`) directly into a BF16 residual tensor `x`. Once activation magnitudes reach `|x| ~ 8–32` (BF16 ULP `0.0625–0.25`), sub-ULP gated refinements are dropped to zero.
- **Reproducible synthetic arithmetic measurements (`scripts/repro_multimodal_microproofs.py`):**
  - Exact BF16 AdaLN deadzone: every positive scale `<= 0.00392` and negative scale `>= -0.00196` rounds `(1 + scale)` to exact `1.0`. At `scale = 0.01`, relative error is **21.88%**.
  - Synthetic 100-add stream (`N(0, 8^2)` state + 100 steps of `N(0, 0.02^2)` updates): **53.05%** of nonzero element updates round to zero, producing **1.39%** relative L2 drift (`max_abs = 0.9915`) vs FP32 residual accumulation. (Production checkpoint activation scales and rendered PSNR impact remain to be measured in hardware A/B tests.)

### 2.3 Flow-Matching ODE State Truncation to BF16
- **Locations:**
  - `diffusers/schedulers/scheduling_flow_match_euler_discrete.py:435-469` (triggered by `ref_flux2.py:989-990` `Flux2Pipeline`; explicitly bypassed by `diffusers/pipelines/z_image/pipeline_z_image.py:561` via `noise_pred.to(torch.float32)`)
  - `yue2/nar.py:186-200` (`CachedNAR.solve`) and `YuE2-3B/modeling_yue2.py:603-606` (`_shift_t_value`)
- **Mechanism:**
  - `FlowMatchEulerDiscreteScheduler.step()` upcasts `sample` to `float32` (`L436`) to compute `prev_sample = sample + dt * model_output` (`L463`), then truncates `prev_sample = prev_sample.to(model_output.dtype)` (`L469`). Any caller passing BF16 `model_output` (such as `Flux2Pipeline`) discards FP32 latent state between every ODE step.
  - `CachedNAR.solve()` casts CPU FP32 noise to BF16 (`L186`) before the 32-step midpoint loop (`dt = 0.03125`, `dt/2 = 0.015625`), performing both half-step and full-step ODE updates directly in BF16. `_shift_t_value()` evaluates `sigmoid(raw_t)` and `shift * s / (1 + (shift - 1) * s)` in BF16 (`modeling_yue2.py:604`).
- **Reproducible synthetic arithmetic measurements (`scripts/repro_multimodal_microproofs.py`):**
  - Synthetic 28-step Diffusers Euler loop (`N(0, 1)` latent, `N(0, 0.5^2)` velocity) with per-step BF16 truncation stalls **9.94%** of elements on steps 20–27 (`0.89%` relative L2 drift, `max_abs = 0.0867`).
  - Synthetic 32-step YuE2 midpoint ODE in BF16 stalls **21.90%** of half-step updates and **11.35%** of full-step updates (`0.96%` relative L2 drift, `max_abs = 0.0911`); BF16 `_shift_t_value` over a 32-point logit-normal grid (`[-4, 4]`) collapses 32 timesteps to **30 distinct values** (`max_abs_t_err = 0.006587`).

### 2.4 Latent Unscaling, Tile Blending, RMSNorm Cast Order, and Silent `nan_to_num` Masking
- **Locations:**
  - `ComfyUI/comfy/ldm/minimax/vae.py:994-996` and `ref_flux2.py:1020-1024`: 16-digit calibrated `latents_mean` / `latents_std` (and Flux2 BN running stats) cast down to BF16 before unscaling `z`.
  - `ComfyUI/comfy/ldm/minimax/vae.py:710-727` (**tiled causal `ViT3DDecoder` decode/encode paths calling `blend()` only; Sol-H3 `NonCausalViT3DDecoder` / `decode_noncausal` bypasses spatial tiling and `blend()`**): `blend()` computes `weight_a = 1 - positions / blend_extent` and `weight_b = positions / blend_extent` in `b.dtype` (BF16). On tiled causal paths at `768x448`, `split_tiles(768)` produces horizontal tile overlaps `[96, 80, 80]`; exact FP32 sums of the BF16 weights violate `weight_a + weight_b == 1.0` on **30.0%** (`ext = 80`) and **33.3%** (`ext = 96`) of columns (`max_err = 0.001953`), and blending a constant BF16 patch `a = b = 0.7` drifts on **16.25%** (`ext = 80`) to **19.79%** (`ext = 96`) of columns (`max_abs = 0.003906`).
  - `ComfyUI/comfy/ldm/minimax/vae.py:348`: `Attention.attention()` executes `return torch.nan_to_num(out)` with default arguments on every decoder block (24–36x per decode), silently replacing `NaN` with `0.0` and clamping `±inf` to finite dtype extrema (`±max_finite`) while adding an extra full-tensor memory pass.
  - `YuE2-3B/modeling_yue2.py:132` (`RMSNorm`) and `qwen_tts/.../modeling_qwen3_tts.py:610` (`Qwen3TTSRMSNorm`): cast `rsqrt` or normalized activations down to BF16 *before* multiplying by `weight`, losing FP32 scaling precision on high-dynamic-range norm weights.
  - `yue2/sampling.py:377`: CFG combination `unconditional + cfg_scale * (conditional - unconditional)` executes in BF16 before upcasting logits to FP32 in `distribution()` (`L296`).

---

## 3. Systems, Synchronization, and Memory Bottlenecks

### 3.1 MiniMax-H3 (Image + FL2VA) and Shared ComfyUI Runtime
1. **24.692 s–34.273 s Aggregate `mux_s` Block: Both PIL PNG Disk Round-Trip (`mux_mp4`) AND 4 GiB Full-Clip FP32 `motion_l1` (`run_card_981_7stage.py:386-404, 823-839`)**
   - On `r == 0` (the single measured pass on both RTX PRO 6000 cards), `mux_s` wraps `write_wav_pcm16`, `mux_mp4` (243 single-threaded PIL PNG disk saves + `ffmpeg` PNG decode/x264/aac + `TemporaryDirectory` cleanup + MP4 SHA-256), midframe PNG save (no SHA inside timer), `motion_l1`, and `audio_rms`.
   - Measured via [`scripts/repro_multimodal_microproofs.py`](../scripts/repro_multimodal_microproofs.py) on workstation (`243f 768x448` RGB24 + `10.125 s` 32 kHz stereo), reporting both isolated component timings and **true end-to-end wrapped `r == 0` block runs** with MP4 SHA-256 digest verification:

| Measurement (`run_card_981_7stage.py:823-839`, `r == 0`) | Baseline | Replacement | Notes / Parity |
|---|---:|---:|---|
| *Component:* `write_wav_pcm16` + SHA-256 | `0.0057 s` | `0.0057 s` | `0.03%` of wrapped baseline |
| *Component:* `mux_mp4` (243 PIL PNG `8.8591 s` + `ffmpeg` `1.3050 s` + tempdir cleanup `0.0515 s` + SHA) | `10.2217 s` (`60.8%`) | `1.7936 s` (`libx264` default, **5.70x**) / `1.0525 s` (`veryfast`, **9.71x**) | Default `rawvideo pipe:0` MP4 is **SHA-256 identical** (`c1231d837bc9...`, `8,576,527 B`); `h264_nvenc` also available locally |
| *Component:* Midframe PNG save (no SHA inside `mux_s`) | `0.0359 s` | `0.0359 s` | `0.21%` of wrapped baseline |
| *Component:* `motion_l1` (`frames_u8[1:].astype(fp32) - frames_u8[:-1].astype(fp32)`) | **`6.5563 s`** (`39.0%`) | **`0.1289 s`** (exact same `6.064`) | Streaming frame-by-frame `int16` eliminates ~4 GiB transient FP32 allocs |
| *Component:* `audio_rms` | `0.0008 s` | `0.0008 s` | `< 0.01%` |
| **Wrapped whole `r == 0` block (end-to-end timer)** | **`16.8204 s`** | **`13.9125 s`** (pipe default only, `1.21x`) / **`1.7719 s`** (pipe default + stream `motion_l1`, **`9.49x`**, SHA-256 identical MP4) / **`1.2235 s`** (pipe `veryfast` + stream `motion_l1`, **`13.75x`**) | True single-timer wrapped runs; both PIL PNG AND full-clip FP32 `motion_l1` must be fixed to collapse `mux_s` |

2. **Suspected Lazy Step-0 H2D / VBAR Fault Tax (Hypothesis) and Explicit Stream Syncs (`comfy/ops.py:185-279`, `:426`, `:469`, `:573`, `:662`)**
   - `load_diffusion_model()` defers weight residency until first forward (`cold_load_s = 0.210 s` on Colab G4 vs 12-step aggregate `dit_s = 51.251 s`; no per-step or H2D transfer telemetry was captured on the cards, so step-0 fault contribution is a source-level hypothesis pending per-step profiling).
   - `WritableWeight.writeback` (`L573`) and un-prefetched `cast_bias_weight` (`L426, L469`) issue explicit `torch.cuda.current_stream().synchronize()`. Every Linear/Conv/Norm executes Python `run_every_op()` (`L36-40, L662`).
3. **Host-Device Ping-Pong and Unnecessary Full Unload on 96 GiB GPUs (`run_card_981_7stage.py:493, 503, 791-821`; `vae.py:887, 908`)**
   - Video VAE allocates `output_buffer` on **CPU** in FP32 (`4x` uint8 bytes) and copies every decoded block synchronously D2H (`vae.py:899, 928`).
   - `run_card_981_7stage.py` moves finished DiT latents to CPU (`fin.detach().cpu()`), unloads the DiT + runs `gc.collect()` + `torch.cuda.empty_cache()`, then loads Video VAE and H2D-copies the latents right back, despite `22.11 GiB` peak VRAM on a `94.97 GiB` GPU (all three models fit concurrently with >55 GiB spare).
4. **Per-Step DiT Syncs, Fragmented Segment Loops, and Static Recomputation (`minimax/model.py`)**
   - Synchronous D2H/H2D stalls every step: `float(1.0 - sigma_v)` (`L742-743`), `tags.view(-1).tolist()` (`L244`), `int((sample_sigmas - sigma).abs().argmin())` (`L358-360`), `rows_t.unique().tolist()` (`L762-784`), `torch.tensor(unique_t, device=device)` (`L640`).
   - Re-runs `condition_proj` + 2-layer `TokenRefiner` self-attention on static text conditioning (`L619-622`), re-generates conditioning noise on CPU + H2D (`L567-594`), and rebuilds the 4x-oversized `[1, S, 1, 48, 2, 2]` RoPE table on every denoising step (`L652`).
   - Segment modulation slices dispatch 4–10 Python loops x 4 ops x 50 blocks = **800–2,000 tiny CUDA kernels/step**.
   - Audio VAE (`comfy/ldm/minimax/audio_vae.py:50-53, 102, 118, 243`): `SnakeBeta` recomputes `exp(alpha)`/`exp(beta)` every call; `UpSample1d`/`LowPassFilter1d` materialize `C`-expanded filter copies via `cast_to_input(self.filter.expand(C,-1,-1), x)` 42+ times per decode; `CausalAttention` re-concatenates Q/0/V biases on every call.

### 3.2 Krea-2 (`ComfyUI/comfy/ldm/krea2/model.py`)
1. **Per-Step Full TextFusion Recomputation (`L341-342`):** Runs the entire 4-block `TextFusionTransformer` (2 layerwise fusion blocks over `B*L x 12 x 2560`, linear projector, 2 refiner blocks) plus `txtmlp` inside `_forward()` on every denoising step (8–28x redundant work on timestep-invariant text embeddings).
2. **Materialized 4x GQA KV Copy (`L96-97`):** `k.repeat_interleave(4, dim=1)` and `v.repeat_interleave(4, dim=1)` materialize 48 KV heads from 12 KV heads in VRAM instead of using native GQA SDPA (`enable_gqa=True`).
3. **Unfused Projections & Allocation Thrash (`L34-35, L58-59, L80-97, L291-295`):** 4 separate `Linear` launches (`wq`, `wk`, `wv`, `gate`) + 2 separate SwiGLU GEMMs (`gate`, `up`) per block; rebuilds 3D `imgpos`/`txtpos`/`pe_embedder` every step; `RMSNorm` calls `model_management.cast_to` and allocates FP32 temporaries 115+ times per step.

### 3.3 Qwen3-TTS (`modeling_qwen3_tts.py`, `modeling_qwen3_tts_tokenizer_v2.py`, `organ_sidecar.py`)
1. **Nested `code_predictor.generate()` per 12 Hz Frame (`modeling_qwen3_tts.py:1671-1687`):**
   - Every talker step invokes full HF `GenerationMixin.generate(max_new_tokens=15, output_hidden_states=True)` on the 5-layer code predictor, allocating a fresh `DynamicCache` (`torch.cat` per step), rebuilding masks/RoPE/logits processors 15x per frame (~1,065 ungraphed steps per 5.9 s sentence), and retaining unused `predictor_result.hidden_states` (`L1678`).
2. **Outer Talker Overhead & Syncs (`L476, L509, L694-724, L1696, L2064`):**
   - `_supports_static_cache = False` blocks static KV + CUDA graphs.
   - `cache_position[0] == 0` (`L1696`) forces a GPU->CPU stream sync on every talker frame.
   - `output_hidden_states=True` (`L2064`) retains all 28 layers x every step across the whole utterance just to read `codec_ids` and final-layer hidden state (`L2280-2281`).
   - `apply_multimodal_rotary_pos_emb` (`L694-724`) runs clone + slice + `torch.cat` loops in all 28 attention layers even though TTS positions are 1D identical across all 3 MRoPE axes.
3. **Tokenizer V2 Decoder (`modeling_qwen3_tts_tokenizer_v2.py:608-615, 676-679`; `organ_sidecar.py:1409-1415`):**
   - `EuclideanCodebook.decode()` recomputes `embedding_sum / cluster_usage` over all 16 codebooks on every utterance.
   - Unfused `SnakeBeta` recomputes `exp(alpha)`/`exp(beta)`/`1/(beta+1e-9)` over 24 kHz activations; `organ_sidecar.py` mutates global `torch.backends.cudnn.enabled = False` on pre-Ampere GPUs and forces the entire speech tokenizer to FP32.

### 3.4 YuE2 (`modeling_yue2.py`, `yue2/nar.py`, `yue2/sampling.py`, `YuE2-Vae/modeling_vae.py`)
1. **Disabled CUDA Graphs in Sidecar (`organ_sidecar.py:1468`, `yue2/sampling.py:354, 387`):**
   - `backend="torch-eager"` turns off `GraphAR`, spending **26.99 s** (**85.4%** of 31.59 s warm time) in eager Python AR decoding (`plan = 10.83 s`, `semantic = 16.16 s`) with per-token `int(next_id.item())` syncs and per-token full-vocab allocations (`window_penalty` `zeros_like` + `scatter_add_`, `allowed = full_like(-inf)`).
2. **Per-Layer AR KV Cache Re-Concatenation in `CachedNAR.velocity()` (`yue2/nar.py:167-170`):**
   - Re-allocates and copies the static AR KV prefix via `torch.cat((ar_k, k[0]))` on all 28 layers x 64 ODE calls (**1,792 full-prefix copies per chunk**).
3. **HF `YuE2ForCausalLM.nar_velocity()` Fallback Waste (`modeling_yue2.py:256-295, 609-700`):**
   - Direct HF callers bypass `CachedNAR`, hitting 2x MoT FLOPs (`torch.where` discards half of both AR and NAR projections on all `S` tokens), `use_cache=False` (64x redundant AR prefill), O(S^2) FP32 dense additive masks disabling FlashAttention, and 2x `nonzero()` GPU->CPU syncs per step.
4. **Oobleck VAE Unfused WeightNorm + SnakeBeta (`YuE2-Vae/modeling_vae.py:26-31, 61-67, 484, 569`):**
   - Legacy `weight_norm` is never folded at load time (`remove_weight_norm`), recomputing `g * v / ||v||_2` on ~45 conv layers per tile; 6-kernel unfused `SnakeBeta` thrashes memory bandwidth at 48 kHz; `torch.isfinite(latent).all()` syncs redundantly on entry AND on every tile (`L551` + `L569 -> L523`).

---

## 4. Native C++/CUDA Replacement Architecture (Zero-Python Target)

Build a unified native multimodal execution engine inside `atlas-ingine` directly over Phase 1's pure-C11 `platos_key.h` (`libplatos_key`, 0-ULP FP32 / exact FP16 / fail-closed `d_2027` guard) with zero Python, ComfyUI, Diffusers, or HuggingFace runtime in the inference path.

### 4.1 Core Architectural Primitives

| Component | Replaces | Exact Native Mechanism | Precision Invariant |
|---|---|---|---|
| **1. Static Weight Loader + Pinned Residency** | ComfyUI aimdo lazy VBAR + `ops.py` `cast_bias_weight` | `mmap` `.safetensors` + single upfront async H2D stream (`cudaMemcpyAsync` from pinned staging) into fixed VRAM slab; fold `weight_norm`, `exp(alpha)`/`1/(exp(beta)+1e-9)`, and `embedding_sum/cluster_usage` once at load time. Keep DiT + Video VAE + Audio VAE co-resident when VRAM permits (e.g., 96 GiB PRO 6000). | Eliminates lazy first-use H2D faults, `run_every_op()`, and per-op stream syncs. |
| **2. Fused FP32-State Diffusion Kernel Suite** | Python DiT block loops (`minimax/model.py`, `krea2/model.py`, `diffusers`) | Fused CUDA kernels: (a) **FP32-accum AdaLN + RMSNorm** (`(1.0f + scale_f32) * norm_f32 + shift_f32` -> BF16/INT8 GEMM input); (b) **FP32 residual stream + fused gated-add epilogue**; (c) **precomputed FP32 `(cos, sin)` RoPE** applied on-the-fly in FP32 before casting Q/K; (d) **cached static text-fusion / TokenRefiner pass** run once before step 0; (e) **fused QKV(+Gate) and Gate+Up GEMMs** + native GQA FlashAttention (no `repeat_interleave`); (f) **FP32 ODE integrator state** (`Euler`, `Midpoint`, `ResMultistep`) casting only the DiT input view to BF16/FP8/INT8. | Eliminates AdaLN deadzone, residual swamping, RoPE non-orthogonality, and ODE late-step stalling at the kernel level (to be validated via hardware quality A/B per stage). |
| **3. Unified CUDA-Graphed AR + Subtalker Runner** | Nested HF `code_predictor.generate()` (Qwen3-TTS) + `torch-eager` YuE2 AR | Pre-allocated static KV ring buffers for both outer Talker (28L) and inner CodePredictor (5L); **single fused CUDA graph per 12 Hz frame** executing 1 talker step + 15 code-predictor steps + 16-codebook embedding sum + on-device top-k/top-p/repetition-penalty sampling with **zero D2H syncs** (only 1 async EOS flag copy per N frames or 4-byte pinned poll). For YuE2 `CachedNAR`: pre-allocated `[ar_len + nar_len]` KV buffer writing `nar_k`/`nar_v` in-place at offset `ar_len` (zero `torch.cat`). | Exact FP32 RMSNorm weight multiply, FP32 CFG logits, FP32 midpoint ODE state, zero `DynamicCache` reallocs. |
| **4. Fused Audio/Video VAE + GPU-Direct NVENC Mux** | `vae.py` CPU FP32 bounce + PIL PNG loop + FP32 `motion_l1` + `ffmpeg` disk decode | Fused CUDA `SnakeBeta` (`x + inv_b * sin^2(x * a)` single pass from pre-folded `a, inv_b`); FP32 `latents_mean`/`latents_std` unscaling, FP32 RoPE coordinates (`tb=5`, `PH3 -6/7`, or global) + FP32 tile-blend ramps (for tiled paths); streaming `int16` or GPU `motion_l1`; GPU kernel converts decoded pixels directly to `NV12` / `YUV420P` in VRAM -> **NVIDIA Video Codec SDK (`NvEnc`)** or zero-PNG `ffmpeg -f rawvideo -i pipe:0 -c:v h264_nvenc`. | Exact unit-sum tile blending on tiled paths; zero PIL/PNG encode/decode; zero 4 GiB CPU FP32 `motion_l1` bounce. |
| **5. Portable Zero-Python Edge / WebGPU / Adreno Path** | PyTorch-only fallbacks on mobile / browser / non-NVIDIA | Keep Phase 1 `platos_key.h` strictly zero-dependency pure-C11/SIMD (merged via PR `#38`: 81 KB Android arm64, 53 KB 0-import `wasm32`). For future large key projections (`[L, 20480] -> [L, 30720]`) and edge VAE/SnakeBeta ops on WebGPU/Adreno/Apple Silicon without Python, follow the minimal kernel-renderer pattern of `https://github.com/tinygrad/tinygrad` (compact ahead-of-time WGSL / OpenCL / Metal shader templates emitted from fixed C11 descriptors, zero runtime Python compiler). | Preserves 0-ULP C11 CPU oracle parity and fail-closed `d_2027` guard across host and edge backends. |

### 4.2 Projected Native Targets vs Measured Baselines (Explicitly Separated)

*Note: Baselines below are measured receipts; native targets are analytical engineering projections (conditional on isolated component assumptions) to be verified by hardware receipts as each stage lands.*

| Stage (RTX PRO 6000 Blackwell) | Measured Baseline (Python/ComfyUI/HF) | Projected Native C++/CUDA Target | Primary Eliminated Tax |
|---|---:|---:|---|
| **MiniMax-H3 FL2VA `mux_s` block** (`243f 768x448` + 32 kHz audio + diagnostics) | **24.692 s** (Colab G4) / **34.273 s** (workstation) | **< 0.6 s** (NVENC + stream `motion_l1`) / **1.2–1.8 s** (CPU rawvideo pipe + stream `motion_l1`; `1.224 s`–`1.772 s` wrapped locally) | Both PIL PNG zlib encode/decode (`10.22 s` locally) AND full-clip FP32 `motion_l1` alloc (`6.56 s` locally) |
| **MiniMax-H3 FL2VA DiT + VAEs** (12 steps, warm resident) | **54.358 s** (Colab G4, 12-step aggregate `dit_s` + VAEs) | **18–28 s** (warm resident, CUDA-graphed fused blocks) | Suspected lazy step-0 VBAR/H2D faults, 800–2,000 Python segment launches/step, static TokenRefiner/RoPE recompute, DiT/VAE unload-reload |
| **Qwen3-TTS-12Hz-1.7B** (5.92 s speech, 71 frames) | **3.858 s** (Colab G4) / **8.071 s** (workstation) | **0.25–0.45 s** (`RTF < 0.08`) | Nested HF `code_predictor.generate()` (1,065 Python steps), `DynamicCache` reallocs, `cache_position[0]==0` sync, unfused SnakeBeta |
| **YuE2-3B + Oobleck VAE** (60.64 s stereo 48 kHz) | **31.590 s** (`plan+sem = 26.99 s`, `nar = 1.15 s`, `vae = 3.45 s`) | **6–9 s** (`RTF < 0.15`) | Disabled CUDA graphs (`torch-eager`), per-token `.item()` + vocab allocs, 1,792 AR KV `torch.cat` copies, unfused `weight_norm` + `SnakeBeta` |
| **Krea-2 DiT** (28 steps, `1024x1024`) | 28x `TextFusionTransformer` + 4x GQA KV copy | **~25–35% faster DiT + lower peak VRAM** | 27 redundant `TextFusionTransformer` passes, `repeat_interleave(4)` KV materialization, unfused QKV+Gate/SwiGLU |

---

## 5. Phased Implementation Order & Shared Interface Alignment

1. **Immediate Zero-Risk Win (1 day, drop-in even before full C++ DiT):** Replace **both** the PIL PNG disk loop in `run_card_981_7stage.py:386-404` / `organ_sidecar.py` with direct `rawvideo pipe:0` -> `h264_nvenc` (`libx264 -preset veryfast` fallback) **and** the full-clip FP32 `motion_l1` allocation at `run_card_981_7stage.py:828` with streaming frame-by-frame `int16`. **Conditional projection:** assuming Colab G4's unsplit `24.692 s` `mux_s` exhibits a similar PIL PNG + FP32 `motion_l1` composition to our wrapped local run (`16.820 s -> 1.224 s–1.772 s`), fixing both cuts Colab G4 7-stage warm total from **86.5 s -> ~63 s** (and workstation `mux_s` from **34.3 s -> ~1.2–1.8 s**); fixing `mux_mp4` alone without streaming `motion_l1` recovers only the PNG/ffmpeg share (`16.820 s -> 13.913 s` locally).
2. **Stage A — Native Qwen3-TTS + YuE2 CUDA-Graphed Audio Engine (`atlas-ingine`):** Smallest parameter footprint (`1.7B` / `3B`), highest latency multiplier (`~10x` on Qwen3-TTS, `~4x` on YuE2), fixes BF16 midpoint ODE drift and enables true sub-0.1 RTF speech + music generation.
3. **Stage B — Native MiniMax-H3 & Krea-2 DiT + Fused VAE + NVENC Video Pipeline:** Reuses `atlas-ingine` SM70/SM120 GEMM/quant kernels + `libplatos_key` C11 loader, adds FP32 AdaLN/residual/RoPE/ODE invariants (to be validated with hardware PSNR/SSIM/VMAF A/B), caches static text fusion, and eliminates ComfyUI/PyTorch runtime dependencies completely.
4. **Cross-Project Interface Alignment (`#1009` Unified Bridge Contract):** `platos_key_c` preserves exact 0-ULP closed-form transport, strict `.safetensors` disjoint-span verification, `U_bad` anti-cartridge separation, and fail-closed `d_2027` enforcement so `#983` routing tags (`RIDGE_STEERABLE` / `BASIN_REPULSION` / `FLAT_IRREDUCIBLE`), `#1007` harvested ridge manifests, `#965` anti-cartridges, and Verified Ledger interoperate cleanly over a single zero-Python binary format.
5. **External Shipping & Sustainable-Lab Leverage:** Eliminating Python/ComfyUI/Diffusers/PyTorch from the multimodal runtime directly enables single-binary turnkey installers (Windows/Linux/Android/WASM), deterministic on-prem enterprise media + Verified Ledger appliances with zero dependency drift, and low-latency local Voltron Hub hardware units (plus hardware-vendor optimization bounties on Blackwell/Adreno/WebGPU).
