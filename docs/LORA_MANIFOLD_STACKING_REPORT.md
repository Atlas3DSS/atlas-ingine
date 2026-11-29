# LoRA Cartridge Stacking Limits and Blend-Space Geometry (Stage 1 + Stage 2 + Stage 2b Exploratory Study)

Date: 2026-11-28.

## Summary of verified measurements

- **Stage 1 (exact FP64 geometry over compressed atlas exports):** Across 42 compatible groups (`202` grouped / `246` stored `rank2_all_fp16` and `rank1_all_fp16` exports), diverse LoRA cartridges show no geometric stacking wall up to `k = 17` (`FLUX.1-dev` `n = 18`: participation ratio `PR = 16.99/17`, `eta(17) = 0.9998`, `abs_cross = 0.0304`; `SDXL-1.0` `n = 17`: `PR = 16.74/17`, `eta(17) = 0.9791`, `abs_cross = 0.3467` vs `signed_cross = +0.2535`). Collapse occurs only in collinear/duplicate families (`MiniMax-H3` `PR = 1.60/9`, `LTX-2.3` `PR = 4.08/7`) or under norm dominance (`Wan2.1` push-in norm `73.2` vs `2.8–4.6`).
- **Layer-band interference and anisotropy:** `26/42` groups have larger output-space than input-space principal angles (`theta_col > theta_row`, peaking in `Krea-2` `n = 7` at `84.7 deg` vs `42.5 deg`, `+42.2 deg`). In `SDXL-1.0` (`n = 17`), interference concentrates in `unet_down` (`0.538`, `2x` `unet_up` `0.278`, `7x` `unet_mid` `0.078`) and `conv_resnet` (`0.630`, `2x` `self_attn` `0.308`). In `FLUX.1-dev` (`n = 18`), interference concentrates `5x` in `single_blocks_hi` (`0.106` vs `<= 0.024`).
- **Stage 2 (paired exploratory 4-prompt SDXL-1.0 visual pilot on one NVIDIA GeForce RTX 3090, `88 x 4` grid = `352` distinct final `1024x1024` PNGs):**
  - Matched-singular-value random-orthogonal control (`D_rand_ortho_k17`, `||dW|| = 9.76`) stays near stock (`SigLIP2 = 0.2290` vs stock `0.2318`, `DINOv3 drift = 0.0200`, `LPIPS = 0.0970`). Visual shift is driven by trained subspaces rather than raw perturbation norm.
  - Native-dose stacking holds prompt alignment through `k = 12` (`||dW|| = 7.76`, `SigLIP2 = 0.2185`, `DINOv3 drift = 0.1955`) and degrades at `k = 17` (`||dW|| = 9.76`, `SigLIP2 = 0.1874`, `DINOv3 drift = 0.2613`). Fixed total norm (`||dW|| = 2.60`) preserves prompt alignment through `k = 17` (`0.2137`) while diluting individual concept lift.
  - At `k = 8`, greedy low-interference selection beats the alphabetical canonical prefix on `3/4` prompts in both native (`0.2124` vs `0.1997`) and fixed-norm (`0.2304` vs `0.2184`) arms. The two prefixes share `3/8` adapters; this is a selection-policy / subset comparison, not a pure reorder of an identical stack.
  - Weight-space global Gram-Schmidt tracks naive addition on `SDXL-17` and degrades `C2` (`0.1953` vs `0.2066`), whereas static disjoint output-channel masks at `k = 8` remove prompt drop (`0.2345`) at lower style activation (`Ret = 0.41` vs `1.68`), consistent with Zhang et al. ([arXiv:2510.03262](https://arxiv.org/abs/2510.03262)). Dynamic per-step OMC dropout was not tested in Stage 2.
  - **Negative / underpowered dual-style result (`C0`, `C1`, `C3` sliders at `w = 1.0`):** Weak solo lifts at `alpha/r = 1.0` yielded informative SigLIP2-proxy joint denominators of `0/4` (`C0`), `1/4` (`C1`, `P0` only), and `1/4` (`C3`, `P2` only). Atlas layer-band routing lost to its inverted-band placebo on joint minimum retention in both `C1` and `C3`. Stage 2 establishes no dual-style advantage and no universal stacking limit `k*`.
  - **High-overlap 8-step accelerator fidelity block (`C2`: `h1t/TCD-SDXL-LoRA` + `latent-consistency/lcm-lora-sdxl`, `cos = +0.3825`, `CFG = 2`):** Naive merging clips `30.85%` of RGB channels (`0.30852`) with `0.0965` artifact noise and `SigLIP2 = 0.20655`. Weight-space GS drops `SigLIP2` to `0.1953` (`25.37%` clipped). Atlas layer-band routing recovers `SigLIP2 = 0.21448` (`3/4` prompts over naive), cuts noise to `0.0679`, and reduces clipping to `23.99%` (`0.23988`). Static disjoint output-channel masks reach `SigLIP2 = 0.2125` (`3/4` prompts over naive) with `22.33%` (`0.22335`) clipping and lowest Laplacian ringing (`761.1` vs `1066.8` naive). No `C2` inverted-band placebo was included in Stage 2; atlas-specific layer causality on `C2` requires a follow-up inverted-band arm (Stage 2b).

---

## Stage 1: Exact FP64 blend-space geometry (`42` groups)

### Provenance and input scope

All `202/202` group profile inputs in the underlying atlas are compressed `rank2_all_fp16` exports (`rank1_all_fp16` also evaluated across all `42` groups). Exact FP64 Gram contractions match all `749/749` slug-keyed off-diagonal signed cosine pairs reported in the upstream 5-decimal atlas summaries within `4.98e-6` (`median = 2.34e-6`). That check verifies exact reproducibility on identical compressed inputs; it provides no full-rank fidelity estimate against unexported checkpoints. Across all `749` pairs, signed `rank1` vs `rank2` cosine deltas have `median = 0.000305`, `p95 = 0.004224`, `p99 = 0.011564`, and `max = 0.015812` (`90s-anime` vs `Studio-Ghibli-style`).

![Stage 1 exact FP64 LoRA stacking limits across 42 groups](media/lora_manifold/stage1_stacking_curves.png)

![Stage 1 blend-space manifold geometry: SDXL-1.0 signed cosines, structural band energy, cross-backbone band orbits, and col vs row principal angles](media/lora_manifold/stage1_astronomy_orbits.png)

### Key Stage 1 measurements (`rank2_all_fp16`)

| Group | `n` | Union modules | `PR` | `eta(k_max)` | `abs_cross` | `signed_cross` | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `FLUX.1-dev` (`d1505fa78e22`) | 18 | 494 | `16.99/17` | `0.9998` | `0.0304` | — | Interference `5x` in `single_blocks_hi` (`0.106` vs `<= 0.024`) |
| `SDXL-1.0` sliders (`6fd5f53aa062`) | 17 | 346 | `16.74/17` | `0.9791` | `0.3467` | `+0.2535` | `0.0932` hidden by opposing signs; `unet_down` `0.538` vs `unet_up` `0.278` vs `unet_mid` `0.078` |
| `MiniMax-H3` | 9 | — | `1.60/9` | — | — | — | Collinear / duplicate family collapse |
| `LTX-2.3` | 7 | — | `4.08/7` | — | — | — | Collinear / duplicate family collapse |
| `Krea-2` | 7 | — | — | — | — | — | Peak anisotropy: `theta_col = 84.7 deg` vs `theta_row = 42.5 deg` (`+42.2 deg`) |
| `Wan2.1` | — | — | — | — | — | — | Norm dominance (`push-in` norm `73.2` vs `2.8–4.6`) |

In `SDXL-1.0` (`n = 17`), greedy low-interference ("astronomy") selection reduces `k = 8` absolute pair cross-mass from `0.2254` (alphabetical canonical prefix) to `0.0836`.

---

## Stage 2: Paired exploratory SDXL-1.0 visual pilot

### Setup and integrity audit

- **Backbone & adapters:** `stabilityai/stable-diffusion-xl-base-1.0` (FP16 UNet, VAE native `force_upcast`), `ntc-ai` SDXL-1.0 rank-2/rank-1 slider exports (`346/346` UNet module bijection verified, `0` missing), and accelerator pair `h1t/TCD-SDXL-LoRA` + `latent-consistency/lcm-lora-sdxl` (`788/788` UNet module bijection verified, `0` missing).
- **Prompts & latents:** Four fixed-latent `1024x1024` prompts (`P0_lantern` seed `103901`, `P1_watchmaker` `103902`, `P2_village` `103903`, `P3_stilllife` `103904`), deterministic Euler schedule (`25` steps `CFG = 7` for `A/B/D/C0/C1/C3`; `8` steps `CFG = 2` for `C2`). Frozen CLIP-L and OpenCLIP-G prompt token and embedding digests are invariant across all `88` conditions.
- **Scorers:** Local `google/siglip2-so400m-patch16-512`, `facebook/dinov3-vitl16-pretrain-lvd1689m` in **FP32** (`0` non-finite values across the entire report after fixing an initial FP16 overflow), and `LPIPS` (Alex).
- **Equivalence, cast, and provenance checks:**
  - `9/9` CPU unit tests pass (`0.041 s`).
  - `Z0` (zero-weight injection) and `Z1` (post-restore) match stock weights and `P0` pixels bit-exact (`max_abs_weight_diff = 0.0`, `max_abs_pixel_diff_P0 = 0`).
  - FP16 cast audit across all `88` conditions: `max_fp16_rel_l2_err = 0.095293`, realized/intended Frobenius norm ratio `[1.000109, 1.003346]`, `0` zero-underflow modules.
  - Image count provenance: `352` distinct final `1024x1024` PNGs across the `88 x 4` grid (`4` stock PNGs predate the main generation run via `--resume` from a prior partial pass). The generation manifest stores image paths without per-image origin hashes; `Z0`/`Z1` verify `P0` pixels directly.

![Stage 2 SDXL-1.0 stacking ladder contact sheet across k=0..17](media/lora_manifold/stage2_contact_ladder_k0_to_k17.png)

![Stage 2 quantitative dashboard across native and fixed-norm ladders, k=8 subsets, and C1/C2 pairs](media/lora_manifold/stage2_metrics_dashboard.png)

### Stacking ladder, fixed-norm control, rank-1 check, and `k = 8` subset comparison

| Condition | `\|\|dW\|\|_F` (realized) | `SigLIP2` prompt (delta vs stock) | `DINOv3` drift | `LPIPS` | Mean concept ret. | Clipped % |
|---|---:|---:|---:|---:|---:|---:|
| `A_base_k0` (stock) | `0.00` | `0.2318 (+0.0000)` | `0.0000` | `0.0000` | — | `0.01%` |
| `B_naive_k1` | `2.60` | `0.2228 (-0.0090)` | `0.0782` | `0.2202` | `1.00` | `0.01%` |
| `B_naive_k4` | `4.41` | `0.2170 (-0.0149)` | `0.0900` | `0.2931` | `2.71` | `0.02%` |
| `B_naive_k8` (astronomy subset) | `6.19` | `0.2124 (-0.0194)` | `0.1342` | `0.3339` | `1.68` | `0.03%` |
| `B_naive_k12` | `7.76` | `0.2185 (-0.0133)` | `0.1955` | `0.3681` | `1.93` | `0.03%` |
| `B_naive_k17` | `9.76` | `0.1874 (-0.0444)` | `0.2613` | `0.4306` | `2.78` | `0.03%` |
| `B_gs_dose_k8` (W-space GS) | `6.19` | `0.2139 (-0.0179)` | `0.1263` | `0.3340` | `1.89` | `0.03%` |
| `B_gs_dose_k17` (W-space GS) | `9.76` | `0.1850 (-0.0468)` | `0.2221` | `0.4252` | `2.42` | `0.03%` |
| `B_fixnorm_naive_k8` | `2.60` | `0.2304 (-0.0014)` | `0.0589` | `0.2067` | `0.42` | `0.01%` |
| `B_fixnorm_naive_k17` | `2.60` | `0.2137 (-0.0181)` | `0.1078` | `0.2482` | `1.96` | `0.01%` |
| `B_canon_naive_k8` (canonical prefix) | `6.65` | `0.1997 (-0.0321)` | `0.1846` | `0.3907` | `3.90` | `0.04%` |
| `B_canon_fixnorm_k8` | `2.60` | `0.2184 (-0.0134)` | `0.1199` | `0.2563` | `2.98` | `0.02%` |
| `B_omc_disjoint_k8` (static masks) | `6.19` | `0.2345 (+0.0027)` | `0.0619` | `0.1932` | `0.41` | `0.02%` |
| `B_r1_naive_k8` (rank-1) | `5.63` | `0.2129 (-0.0189)` | `0.1316` | `0.3341` | — | — |
| `B_r1_naive_k17` (rank-1) | `8.97` | `0.1937 (-0.0381)` | `0.2283` | `0.4217` | — | — |
| `D_rand_ortho_k8` (matched SV) | `6.19` | `0.2311 (-0.0007)` | `0.0146` | `0.0496` | `-0.11` | `0.01%` |
| `D_rand_ortho_k17` (matched SV) | `9.76` | `0.2290 (-0.0028)` | `0.0200` | `0.0970` | `-0.06` | `0.01%` |

- **`k = 8` prefix overlap note:** `B_naive_k8` and `B_canon_naive_k8` share `3/8` adapters (`Studio-Ghibli-style`, `cartoon`, `cinematic-lighting-with-moody-ambiance`); the canonical prefix includes three positively correlated anime sliders (`90s-anime`, `Studio-Ghibli-style`, `anime`). Per-prompt `SigLIP2` deltas vs stock: native `B_naive_k8` `{-0.0254, -0.0116, +0.0041, -0.0448}` vs `B_canon_naive_k8` `{-0.0613, -0.0292, +0.0029, -0.0409}` (astronomy wins `3/4`); fixed-norm `B_fixnorm_naive_k8` `{+0.0092, -0.0009, +0.0007, -0.0144}` vs `B_canon_fixnorm_k8` `{-0.0275, -0.0071, +0.0066, -0.0256}` (astronomy wins `3/4`). This is a selection-policy / subset comparison, not a pure reorder of an identical 8-adapter stack.
- **Static vs dynamic OMC labeling:** `B_omc_disjoint_k8` and `C*_omc_disjoint_dose` apply deterministic static disjoint output-channel masks across all denoising steps (rescaled to match naive Frobenius dose). True per-step dynamic Orthogonal Monte Carlo Dropout ([Zhang et al., arXiv:2510.03262](https://arxiv.org/abs/2510.03262), Algorithm 2) was not tested in Stage 2.

### Pair conflict blocks (`C0`, `C1`, `C3` sliders at `w = 1.0`, and `C2` 8-step accelerator block)

![Stage 2 conflict pairs C0, C1, C3 (style sliders at w=1.0) and C2 (8-step TCD+LCM accelerator fidelity block)](media/lora_manifold/stage2_contact_conflicts_C0_C1_C2_C3.png)

#### Dual-style sliders (`C0`, `C1`, `C3` at `w = 1.0`) — negative / underpowered

All uninformative solo rows (where either solo fails the frozen `0.005` SigLIP2 cue-lift cutoff) are retained and excluded from paired ratio division. SigLIP2 counts are quantitative proxies, separate from human ratings.

- **`C0` low-overlap specificity pair (`cartoon` + `pixel-art`, `cos = -0.0007`):** `0/4` prompts met both solo cutoffs (`C0` uninformative for paired joint retention at `w = 1.0`).
- **`C1` high-overlap pair (`90s-anime` + `Studio-Ghibli-style`, `cos = +0.1044`, `unet_down = +0.1688`):** `1/4` prompts (`P0_lantern` only) met both solo cutoffs. Positive weight overlap caused constructive anime amplification rather than mutual cancellation. On the single paired informative `P0_lantern` row:
  - `C1_naive`: `ret_A = 7.8938`, `ret_B = 3.1670`, `min = 3.1670` (the summary `mean_ret_B = 2.4076` averages across `P0 = 3.1670` and `P2 = 1.6482`, a different 2-prompt solo denominator).
  - `C1_band_routed_dose` (`unet_down -> Ghibli`, `unet_mid+up -> 90s-anime`, surviving energy `0.652 / 0.360`, gain `1.540`): `SigLIP2 = 0.2188`, `P0 min = 3.0755`, solo DINO `0.9095 / 0.9240`.
  - `C1_inverted_band_placebo_dose` (swapped bands, surviving energy `0.348 / 0.640`, gain `1.432`): `SigLIP2 = 0.2145`, `P0 min = 3.3638`, solo DINO `0.9145 / 0.9320`.
- **`C3` distinct-cue pair (`oil-painting` + `pixel-art`, `cos = +0.0071`):** `1/4` prompts (`P2_village` only) met both solo cutoffs. On `P2_village`, `C3_naive` had `min = -0.0135`, `C3_band_routed_dose` (`surv = 0.358 / 0.680`, gain `1.387`, `SigLIP2 = 0.2315`) had `min = 0.0242` (`DINO 0.9326 / 0.9243`), and `C3_inverted_band_placebo_dose` (`surv = 0.642 / 0.320`, gain `1.454`, `SigLIP2 = 0.2253`) beat atlas routing with `min = 0.0986` (`DINO 0.9593 / 0.9590`), while both lost the weak `pixel-art` cue.
- **Blinded sheet audit (model-assisted review before key access, not human ratings):** Pre-key review of `stage2_blind_audit_shuffled.png` (`46` shuffled tiles, `seed = 1039999`) flagged strong cel-anime cues in `IMG_03`, `IMG_12`, `IMG_33`, `IMG_40`, and `IMG_41`, which decoded to `C1` (`atlas`, `static mask`, `GS`, `inverted`, `naive` on `P0`), with no separately distinguishable second style and no simultaneous pixel lattice + impasto on `C3` at sheet scale.

![Stage 2 anonymized shuffled visual audit sheet (46 tiles, seed 1039999)](media/lora_manifold/stage2_blind_audit_shuffled.png)

#### High-overlap 8-step accelerator fidelity block (`C2`: `TCD-SDXL` + `LCM-SDXL`, `cos = +0.3825`)

Scoped strictly to scheduler-matched 8-step accelerator fidelity (`CFG = 2`), not dual-style composition. Raw-PNG clipped channel fractions (`<= 2` or `>= 253` on 8-bit RGB) were independently reproduced from the PNG files within `5e-7`.

| `C2` Arm (8-step, `CFG = 2`) | `\|\|dW\|\|_F` | `SigLIP2` prompt (4-prompt mean) | Clipped RGB frac | Artifact noise probe | Laplacian var | `DINO(TCD / LCM)` |
|---|---:|---:|---:|---:|---:|---:|
| `C2_base_8step` | `0.00` | `0.1875` | `0.00000` | `0.0752` | `546.3` | `0.6197 / 0.6763` |
| `C2_solo_i` (`TCD-SDXL`) | `2.39` | `0.2165` | `0.02670` | `0.0621` | `431.0` | `1.0000 / 0.7921` |
| `C2_solo_j` (`LCM-SDXL`) | `5.44` | `0.1948` | `0.17550` | `0.0876` | `781.1` | `0.7921 / 1.0000` |
| `C2_naive` | `6.72` | `0.20655` | `0.30852` | `0.0965` | `1066.8` | `0.7115 / 0.8575` |
| `C2_gs_dose` (W-space GS) | `6.72` | `0.1953` | `0.25370` | `0.0916` | `946.3` | `0.7312 / 0.9221` |
| `C2_band_routed_dose` (`down+mid->LCM`, `up->TCD`) | `6.72` | `0.21448` | `0.23988` | `0.0679` | `1096.0` | `0.7670 / 0.7882` |
| `C2_omc_disjoint_dose` (static disjoint masks) | `6.72` | `0.2125` | `0.22335` | `0.0903` | `761.1` | `0.7914 / 0.8742` |
| `C2_rand_ortho_dose` (matched SV) | `6.72` | `0.1878` | `0.00000` | `0.0769` | `533.0` | `0.6145 / 0.6750` |

- `C2_band_routed_dose` (`surv = 0.889 / 0.195`, gain `2.042`) beat `C2_naive` on `SigLIP2` in `3/4` prompts (`P0 +0.0311` vs `+0.0277`, `P1 +0.0187` vs `-0.0049`, `P2 +0.0236` vs `+0.0471`, `P3 +0.0343` vs `+0.0060`) and cut artifact noise from `0.0965` to `0.0679`.
- `C2_omc_disjoint_dose` also beat `C2_naive` on `3/4` prompts (`P0 +0.0414`, `P1 +0.0090`, `P2 +0.0523`, `P3 -0.0028`) and achieved the lowest clipping (`0.22335`) and lowest Laplacian ringing (`761.1`).
- **Causality limit:** Stage 2 did not run a `C2` inverted-band placebo (`down+mid -> TCD`, `up -> LCM`). Isolating atlas-specific layer causality on `C2` — together with higher-dose (`w = 2.0–3.0`) slider calibration on fresh evaluation prompts and true per-step dynamic Algorithm 2 OMC vs matched static Bernoulli masks — was executed in Stage 2b below.

---

## Stage 2b: Frozen exploratory follow-up (`C2` inverted placebo, 4 solo controls, Algorithm 2 dynamic vs static OMC, `k = 8` isolation, and `w = 2, 3` calibration)

Four-prompt exploratory follow-up on the same RTX 3090, SDXL-1.0 checkpoint, unmodified `rank2_all_fp16` cartridges, deterministic schedules, and FP32 `DINOv3-ViT-L` scorer (`14/14` CPU tests pass; `80` new + `48` reused = `128` PNGs with all `128` SHA-256 hashes and raw-PNG clipping rates independently verified within `5e-7`; `0` non-finite values). Reused Stage 2 stock baselines (`A_base_k0`, `C2_base_8step`) matched bit-exact on `P0` (`max_abs_pixel_diff = 0`). PNG hashes were collected at save time before calibration scoring; the combined `128`-record manifest (`stage2b_generation_manifest.json`) was persisted after solo calibration and before final `128`-image scoring.

### 1. `C2` (`TCD-SDXL + LCM-SDXL`, `P0–P3`): Atlas vs inverted-band placebo and 4 solo controls

Scoped strictly to accelerator fidelity on four fixed prompts (`P0–P3`), not dual-style composition. Both `C2_band_routed_dose` (`unet_down+mid -> LCM`, `unet_up -> TCD`) and `C2_inverted_band_placebo_dose` (`unet_down+mid -> TCD`, `unet_up -> LCM`, surviving energy `0.1109 / 0.8046`, gain `1.3604`) share the exact intended norm `6.719517` (realized FP16 norms `6.723648` atlas and `6.722982` inverted). Alongside the matched 8-step Euler `CFG = 2` controls (`8` UNet calls × CFG batch `2` = `16` UNet forward sample evaluations), two practical native-scheduler solo controls ran the authors' 4-step `CFG = 0` recipes on the compressed `rank2_all_fp16` cartridges (`4` UNet calls × CFG batch `1` = `4` UNet sample evaluations — reporting sample evaluation counts, not a measured wall-clock latency or monetary ratio).

![Stage 2b C2 (TCD+LCM): 4 solo controls vs naive, atlas band-routed, inverted-band placebo, and Algorithm 2 static/dynamic OMC](media/lora_manifold/stage2b_contact_c2_and_omc.png)

| `C2` Arm (`P0–P3`) | Schedule & UNet sample evals | Clipped RGB frac (lower better) | `SigLIP2` prompt (4-prompt mean) | Artifact noise probe | `DINO(TCD_E / LCM_E)` |
|---|---|---:|---:|---:|---:|
| `C2_solo_lcm_native_4step` | `LCMScheduler` `4s CFG=0` (`4×1 = 4`) | `0.00587` | `0.19452` | `0.06634` | `0.7299 / 0.7248` |
| `C2_solo_i` (`Solo TCD`) | `Euler` `8s CFG=2` (`8×2 = 16`) | `0.02665` | `0.21645` | `0.06215` | `1.0000 / 0.7921` |
| `C2_solo_j` (`Solo LCM`) | `Euler` `8s CFG=2` (`8×2 = 16`) | `0.17546` | `0.19478` | `0.08759` | `0.7921 / 1.0000` |
| `C2_solo_tcd_native_4step` | `TCDScheduler` `4s CFG=0 eta=0.3` (`4×1 = 4`) | `0.55784` | `-0.07165` | `0.17861` | `0.0621 / 0.0930` |
| `C2_naive` | `Euler` `8s CFG=2` (`8×2 = 16`) | `0.30852` | `0.20655` | `0.09651` | `0.7115 / 0.8575` |
| `C2_band_routed_dose` (atlas) | `Euler` `8s CFG=2` (`8×2 = 16`) | `0.23988` | `0.21448` | `0.06794` | `0.7670 / 0.7881` |
| `C2_inverted_band_placebo_dose` | `Euler` `8s CFG=2` (`8×2 = 16`) | `0.26257` | `0.19421` | `0.10238` | `0.7569 / 0.8513` |
| `C2_omc_alg2_static` (`s103951 / s103952`) | `Euler` `8s CFG=2` (`8×2 = 16`) | `0.24509` (`0.22490 / 0.26529`) | `0.20297` (`0.20384 / 0.20210`) | `0.09348` | `0.7233 / 0.8274` |
| `C2_omc_alg2_dynamic` (`s103951 / s103952`) | `Euler` `8s CFG=2` (`8×2 = 16`) | `0.24737` (`0.21654 / 0.27819`) | `0.20538` (`0.20536 / 0.20540`) | `0.09337` | `0.7233 / 0.8369` |
| `C2_omc_disjoint_dose_stage2_legacy` *(separate)* | `Euler` `8s CFG=2` (`8×2 = 16`) | `0.22335` | `0.21251` | `0.09035` | `0.7914 / 0.8742` |

- **Atlas minus inverted placebo:** `-2.27` clipping percentage points on average (`-0.02269`), improving `2/4` prompts (`P0 +0.04582`, `P1 +0.10353`, `P2 -0.14811`, `P3 -0.09198`); `+0.02027` `SigLIP2` (`3/4`); `-0.03444` artifact noise (`4/4`). Inverted dropped below naive on `SigLIP2` (`-0.01234`, `0/4` higher) and artifact noise (`+0.00588`).
- **Practical comparison against solos:** Both atlas and inverted mixtures clipped more than matched Euler `Solo TCD` (`+0.21324` / `+0.23592`, `4/4`) and native 4-step `Solo LCM` (`+0.23401` / `+0.25670`, `4/4`). `C2` serves as a destructive-collision stress test under 8-step Euler, not a practical upgrade over a single accelerator.
- **Native 4-step `TCD` observation:** Running the author's 4-step `TCDScheduler` (`CFG = 0, eta = 0.3`) recipe on the compressed `rank2_all_fp16` `TCD-SDXL` cartridge produced noise-like images (`clip 0.55784`, `SigLIP2 -0.07165`), whereas native 4-step `LCMScheduler` (`CFG = 0`) on compressed `rank2_all_fp16` `LCM-SDXL` produced clean images (`clip 0.00587`, `SigLIP2 0.19452`). No full-rank `TCD` control was run, so this experiment does not isolate rank-2 compression as the cause.

### 2. True per-step Algorithm 2 OMC vs matched static Bernoulli OMC (`arXiv:2510.03262v2` §3.3)

Implemented via PyTorch forward hooks on LoRA output contributions only (`per_module_output_channel_shared_over_spatial_token_and_cfg_halves`, fair Bernoulli `0.5` complementary masks, exact inverse keep-probability multiplier `2.0`, no output-tuned gains, two base seeds `103951` and `103952`). Live GPU receipts verified: base UNet weights untouched (`max_diff = 0.0`), zero branch overlap (`max_abs_branch_inner_product = 0.0` across all `4` arms × `8` steps × `788` modules), bit-exact step-0 static vs dynamic UNet output identity (`max_abs_diff = 0.0` on `C2 P0 s103951`), and unique mask hashes per module equal to `1` (static) vs `8` (dynamic).

- Both arms reduced clipping vs `C2_naive` (`0.24509` static / `0.24737` dynamic vs `0.30852` naive).
- Dynamic minus static clipping was `+0.00227` on average and **reversed sign across the two mask seeds** (`s103951`: `-0.00836`; `s103952`: `+0.01290`); no equivalence test was run. Dynamic was slightly higher on `SigLIP2` on both seeds (`+0.00241`: `0.20538` vs `0.20297`). The older fixed-size, norm-rescaled Stage 2 static mask (`0.22335` clip, `0.21251` `SigLIP2`) is kept separate from the Algorithm 2 static control.

### 3. `k = 8` anime-cluster substitution/removal ablation (`P0–P3`)

Replacing only the three correlated anime sliders (`90s-anime`, `Studio-Ghibli-style`, `anime`) in the alphabetical canonical `k = 8` prefix with three low-overlap adapters (`extremely-detailed`, `oil-painting`, `great-lighting`) isolated the subset gap for these three substitutes:

![Stage 2b k=8 selection-policy isolation: replacing or removing only the 3 correlated anime sliders](media/lora_manifold/stage2b_contact_k8_ablation.png)

- **Native dose (`k = 8`):** `K8_canon_sub3low_naive` raised `SigLIP2` from `0.19968` (`B_canon_naive_k8`) to `0.21632` (`+0.01664`, `4/4` prompts; `DINOv3 drift` `0.18462 -> 0.13546`), exceeding astronomy `B_naive_k8` (`0.21238`). Pure 3-adapter removal (`K5_canon_rm3anime_naive`, `k = 5`) reached `0.22519` (`+0.02551`, `4/4`).
- **Fixed total norm (`||dW|| = 2.60`, `k = 8`):** `K8_canon_sub3low_fixnorm` raised `SigLIP2` from `0.21842` (`B_canon_fixnorm_k8`) to `0.22705` (`+0.00863`, `3/4` prompts; `DINOv3 drift` `0.11991 -> 0.06647`), approaching astronomy `B_fixnorm_naive_k8` (`0.23041`). This recovery is specific to these three substitutes.

### 4. Style-pair calibration on `P0–P3` at `w = 2.0, 3.0` — `0/3` qualified

Under the frozen calibration gate (lowest `w in {2.0, 3.0}` where both solo probe lifts over stock exceed `0.005` on the same `>= 3` of `4` prompts; zero blends entered selection):

- Individual solo pass counts (`> 0.005`): `ghibli` `3/4` (`w = 2, 3`), `oil_paint` `3/4` (`w = 2`) and `4/4` (`w = 3`), `anime90s` `1/4` (`w = 2`) and `2/4` (`w = 3`), `pixel_art` `1/4` (`w = 2, 3`), `cartoon` `2/4` (`w = 2`) and `1/4` (`w = 3`).
- Same-prompt pair pass counts (`w = 2 / w = 3`): `C1` (`90s-anime + ghibli`) `1/4` / `2/4`; `C3` (`oil-painting + pixel-art`) `1/4` / `1/4`; `C0` (`cartoon + pixel-art`) `1/4` / `0/4`.
- **`0/3` pre-registered slider pairs qualified.** Fresh evaluation prompts `E0–E3` were not rendered, no pair/cue substitution was made, and Stage 2b establishes no dual-style composition result.

![Stage 2b anonymized shuffled visual audit sheet (36 tiles, seed 1039888)](media/lora_manifold/stage2b_blind_audit_shuffled.png)

---

## Provenance digests and upstream credits

- **Source report SHA-256 digests:**
  - `stage1_manifold_report.json`: `2b5d4e35122e1e88684d7534a90abe9825dfce0f67b15395d7d08d51860f06f2`
  - `stage1_provenance_addendum.json`: `e544e6046e7f9a34ed90ea94e3f1dc324afb8da576ef0f350789c0a9628748af`
  - `stage2_visual_report.json`: `62527d4919cc7416b14971c098eca21e20365b2be8554cab9dbce0eaa0fc1be7`
  - `stage2_generation_manifest.json`: `6debd716be84d20ff979d2b6d53effa3568601f0be3ece969196e68c3591ed2e`
  - `stage2_blind_audit_key.json`: `2c120b67e69f97a03da14cfb52752945a866adaba846a82e6e0d50766c3f8079`
  - `stage2b_frozen_plan.json`: `721d100c5572d0c2391ec2c044d090f691d343e0a2402e9cf18b01d06642979c`
  - `stage2b_generation_manifest.json`: `9ebc15f85f17610a449dcb57bdc333d70c6ef1f1454c1caa0eef0ee4269cae11`
  - `stage2b_visual_report.json`: `e2a8ff006956c535538fe66c2dc620238877417e4806f1f06d7a420c389dbc21`
  - `stage2b_blind_audit_key.json`: `d2755bac99d38870ed9bf87f4b6cdff272a10f785e6510c65d3ff0760cc0d33c`
- **Media manifest:** [`docs/media/lora_manifold/MANIFEST.sha256.json`](media/lora_manifold/MANIFEST.sha256.json).
- **Upstream models, adapters, and literature:** `stabilityai/stable-diffusion-xl-base-1.0`, `ntc-ai/SDXL-LoRA-slider.*`, `h1t/TCD-SDXL-LoRA`, `latent-consistency/lcm-lora-sdxl`, `google/siglip2-so400m-patch16-512`, `facebook/dinov3-vitl16-pretrain-lvd1689m`, `LPIPS` (Zhang et al., 2018), and Orthogonal Monte Carlo Dropout (Zhang et al., *Rethinking Inter-LoRA Orthogonality in Adapter Merging: Insights from Orthogonal Monte Carlo Dropout*, [arXiv:2510.03262](https://arxiv.org/abs/2510.03262)).
