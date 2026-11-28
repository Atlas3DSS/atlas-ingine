# Addendum: Manifold Rigidity and Spectral Geometry Across Biological Connectomes, Humanoid Whole-Body Control, and Atlas Omni Bridges

**Status:** Revised Post-Control Audit Verdict (`2026-11-28`; `$0.00` GPU cost, `1,005 s` exact FP64 CPU re-audit — both spectral-band / H3-ridge claims **rejected**, bilateral retrieval & `H2` concentration **retained**)  
**Parent Paper:** *Zero-Gradient Omni-Modal Grafting: Closed-Form Linear Bridges, Failure Boundaries, and Multi-Donor Blends* (`v0.9.3`)  
**Author:** William Joseph Tatum (Monkey), `Atlas3DSS`  
**Date:** 2026-11-28

---

![Controlled Audit Results: Biological Bilateral Isometry, H2 Weight Concentration, and Rejected Spectral Claims](figures/fig_addendum_bio_robotics_manifolds.png)

## 1. Main Measurements & Post-Control Audit Verdict

A preregistered exact-FP64 controlled audit (`spectral-hourglass-controlled-audit/v1`, `1,005 s` CPU) re-evaluated the four claims in the initial draft against shape-normalized Gaussian baselines, mean-component removal, sample-size refits, and shuffled-pair maps:

| Claim from Initial 2026-11-27 Draft | Audit Verdict (`2026-11-28`) | Quantitative Evidence |
|---|---|---|
| `Fly`, `Unitree H2`, and `Qwen3-TTS Mouth` share a `PR 39–66` spectral "hourglass" band | **DOES NOT SURVIVE** | Fails shape normalization (`Fly` = `1.05×` random Gaussian; `H2` layers = `0.07–0.71×`; `Mouth` = `0.002–0.035×`), mixes graph embeddings / raw network weights / ridge maps, shuffled image controls also land in/near `PR 31–110`, and polyphonic music spans `52.5` (`DeepSeek`) to `417.3` (`Qwen3.8`). |
| `LLM -> MiniMax-H3` visual maps form an ultra-narrow `PR 1.2–5.5` "ridge" | **DOES NOT SURVIVE** | The leading singular direction aligns almost purely with the saved constant `target_mean` vector (`cos = 0.9865–0.9872`). Removing that single rank-1 offset jumps full-FP64 `PR` to `253–388`, matching five non-H3 image models (`Qwen-Image-2.1` `127`, `Z-Image-Turbo` `309`, `FLUX.2 klein` `487`, `FLUX.3 klein` `590`, `Krea-2` `592`). |
| `Unitree H2` RL policy weights are compressed vs random matrices | **SURVIVES (with caveat)** | Layer `W0 [256×255]` has `PR = 8.85` vs `127.51` mean (`126.34` 1st percentile) across `1,000` same-shape Gaussian draws (`14.41×` lower, `0/1000`, per-layer Monte Carlo `p = 0.001`; all 4 layers below every Gaussian draw). Caveat: comparison is against Gaussian matrices (network's own untrained initialization is not on disk) and layers belong to one trained net (per-layer `p` values are not independent). |
| `Fly Left -> Right` bridge recovers bilateral cell-type identity | **SURVIVES** | On `1,580` unseen *Drosophila* bilateral types: `92.34%` Top-1 retrieval (`0.00%` shuffled null) and `99.1%` orthogonal Procrustes `R²` retention (`0.7919` vs `0.7990`), paired with two clean nulls (static `W_fly` hops `delta = +1e-6 / 0.000`, 3D soma coordinates `R² = +0.1309`). |

---

## 2. Rigid Rotation (Procrustes) vs. Anisotropic Rescaling (Ridge)

For each paired mapping $(X_{\text{fit}}, Y_{\text{fit}}) \to (X_{\text{val}}, Y_{\text{val}})$, we compare unconstrained FP64 Ridge regression against exact rigid Orthogonal Procrustes (reduced thin-QR rank-$N$ SVD with a single global scalar gain $\alpha$, zero per-axis stretching). Both uncentered cosine and centered variance explained ($R^2$) are reported on identical held-out splits:

| Paired Mapping | Domain Class | Held-Out `n` | Ridge `cos` | Rigid Procrustes `cos` | Ridge `R²` | Rigid Procrustes `R²` | `R²` Retention (`Orth / Ridge`) | Geometric Regime |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `Fly Left → Right` (all bilateral types) | Biological Connectome | `1,580` types | `0.8909` | `0.8753` | **`0.7990`** | **`0.7919`** | **`99.1%`** | Rigid near-isometry |
| `Inkling-2-Mini → Qwen3.8-27B` | Cross-LLM (Brain ↔ Brain) | `160` prompts | `0.9669` | `0.9587` | **`0.6400`** | **`0.5497`** | **`85.9%`** | Near-isometric rotation |
| `Inkling-2-Mini → MiniMax-H3` | Cross-Modal (Brain → Eyes/Video) | `160` prompts | `0.9986` | `0.9948` | **`0.9181`** | **`0.1628`** | **`17.7%`** | Anisotropic rescaling |
| `Qwen3.8-27B → MiniMax-H3` | Cross-Modal (Brain → Eyes/Video) | `160` prompts | `0.9988` | `0.9949` | **`0.9324`** | **`0.1667`** | **`17.9%`** | Anisotropic rescaling |

**Methodological finding on uncentered cosine:** On `→ MiniMax-H3`, uncentered cosine stays above `0.994` under rigid Procrustes (`rigidity_ratio_cos = 0.9961–0.9962`) only because H3 word-span conditioning vectors share a large non-zero mean offset $\mu_Y$. Centered `R²` exposes the true collapse (`0.9181 → 0.1628` and `0.9324 → 0.1667`). Evaluating cross-modal bridges with uncentered cosine alone hides severe variance miscalibration; Ridge's per-axis singular rescaling is structurally required for `LLM → H3` and cannot be replaced by an orthogonal rotation.

---

## 3. Biological Bilateral Isometry Across Modalities (`fly-connectome-49k`)

From the full `49,393`-neuron, `9,050,172`-edge signed CSR graph (`6,061,699` excitatory, `2,988,473` inhibitory, E/I weight ratio `1.8179`; `14/14` manifest SHA-256 verified), we compute a `256`-dimensional spectral embedding by concatenating scaled left and right top-`128` singular vectors ($[U\Sigma^{1/2}, V\Sigma^{1/2}]$, capturing `35.64%` of graph Frobenius energy; real connectome leading singular value `s0 = 1.6022` vs degree-matched rewired null `0.7671`, `2.09×` structural amplification).

Across `7,900` bilateral cell types (`6,320` fit / `1,580` strictly held-out unseen cell types, `lam = 1e-3`), the closed-form Left → Right Plato's Key (`fly49k_left_to_right_platos_key.safetensors`, `[256×256]`) achieves:

| Method (`1,580` Unseen Bilateral Cell Types) | Cosine Mean | `R²` | Top-1 Retrieval | Top-5 Retrieval | Top-10 Retrieval | MRR | Median Rank |
|---|---:|---:|---:|---:|---:|---:|---:|
| **FP64 Ridge Plato's Key** | **`0.8909`** | **`0.7990`** | **`92.34%`** | **`98.80%`** | **`99.11%`** | **`0.9528`** | `1.0` |
| **Pure Orthogonal Procrustes** | `0.8753` | `0.7919` | `91.90%` | `98.10%` | `98.99%` | `0.9468` | `1.0` |
| Raw unmapped identity (`L` directly vs `R`) | `0.5241` | `-0.1405` | `40.00%` | `57.41%` | `67.91%` | `0.4887` | `3.0` |
| `B0` shuffled-pairing control | `0.0339` | `-2.0434` | `0.00%` | `0.25%` | `0.51%` | `0.0041` | `816.0` |

Breaking down the same held-out `1,580` types by biological superclass shows rigid bilateral isometry (`orth_cos / ridge_cos = 0.9698–1.0014`) across every sensory, central, and motor subsystem, peaking at `100.0%` (`89/89`) Top-1 identity recovery on descending motor command neurons:

| Biological Superclass | Total Neurons | Unseen Types | Ridge `cos` | Ridge `R²` | Procrustes `cos` | Rigidity (`Orth/Ridge`) | Within-Class Top-1 | Feature `PR` | Eff. Rank | Top-10 Energy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cb_sensory` (Sensory Input) | `4,868` | `31` | `0.8375` | `0.9595` | `0.8386` | `1.0014` | `87.10%` | **`6.48`** | `10.25` | `91.22%` |
| `visual_projection` (Eyes) | `9,201` | `75` | `0.8469` | `0.8906` | `0.8213` | `0.9698` | `96.00%` | **`16.15`** | `27.77` | `66.10%` |
| `ascending_neuron` (Body Feedback) | `1,846` | `108` | `0.8662` | `0.9354` | `0.8538` | `0.9857` | `95.37%` | **`30.65`** | `48.94` | `48.56%` |
| `descending_neuron` (Motor Command) | `1,314` | `89` | **`0.9192`** | `0.9023` | **`0.9077`** | `0.9874` | **`100.00%`** | **`44.22`** | `62.49` | `36.12%` |
| `cb_intrinsic` (Central Brain) | `32,164` | `1,277` | `0.9045` | `0.9081` | `0.8872` | `0.9808` | `92.64%` | **`117.53`** | `166.06` | `19.89%` |

---

## 4. Controlled Spectral Audit Results (`spectral-hourglass-controlled-audit/v1`)

All spectra below were recomputed by exact full-matrix FP64 SVD (removing the draft's top-256 randomized SVD truncation artifact on large keys) and tested against shape-matched Marchenko–Pastur / random Gaussian draws ($N=1,000$ for `Unitree H2`), top-1 component removal, and prompt-shuffled fits:

### 4.1 Why the Visual "Ridge" (`PR 1.2–5.5`) Collapsed on Re-Audit

| Map | Exact FP64 `PR` | `PR` After Removing Top-1 Component | `cos(u₁, target_mean)` | Shuffled-Pair `PR` | `PR / Gaussian Null` |
|---|---:|---:|---:|---:|---:|
| `Qwen3.8 -> MiniMax-H3` | `3.27` | **`388.0`** | `0.987` | — | `0.0013` |
| `DeepSeek-V4.1 -> MiniMax-H3` | `1.23` | **`298.1`** | `0.987` | — | `0.0005` |
| `Ling-3.2-air -> MiniMax-H3` | `5.47` | **`253.1`** | `0.987` | — | `0.0032` |
| `Inkling -> Z-Image-Turbo` | `309.0` | `439.6` | `0.900` | `63.6` | `0.1542` |
| `Inkling -> Qwen-Image-2.1` | `127.3` | `638.3` | `0.649` | `31.4` | `0.0449` |
| `Inkling -> FLUX.2 klein 4B` | `487.0` | `598.2` | `0.661` | `106.3` | `0.1163` |
| `Inkling -> FLUX.3 klein` | `589.9` | `705.3` | `0.779` | `109.7` | `0.0928` |
| `Inkling -> Krea-2` | `592.1` | `751.5` | `0.808` | `105.9` | `0.0835` |

*Finding:* `H3` visual keys place `43%–90%` of singular energy into a single component aligned (`0.987`) with `H3`'s large constant mean vector offset. Removing that single offset puts `H3` `PR` (`253–388`) directly alongside every other visual model (`127–592`).

### 4.2 Why the Shared `PR 39–66` Hourglass Failed Shape Normalization & Sample-Size Controls

| System / Map | Shape | Exact `PR` | Shape Gaussian Null `PR` | `PR / Gaussian` | Note |
|---|---|---:|---:|---:|---|
| `Fly Left -> Right` Key | `[256×256]` | `134.60` | `128.0` | **`1.052×`** | Indistinguishable from random full-rank orthogonal/Gaussian scaling |
| `Unitree H2 W0` (Input) | `[256×255]` | **`8.85`** | `127.51` (`p01=126.34`) | **`0.069×`** | `14.41×` lower (`0/1000` Gaussian draws, per-layer Monte Carlo `p = 0.001`) |
| `Unitree H2 W1` (Hidden) | `[256×256]` | `38.60` | `127.77` (`p01=126.64`) | `0.302×` | `0/1000` Gaussian draws (`p = 0.001`) |
| `Unitree H2 W2` (Pre-Motor) | `[128×256]` | `45.53` | `85.13` (`p01=84.08`) | `0.534×` | `0/1000` Gaussian draws (`p = 0.001`) |
| `Unitree H2 W3` (Head) | `[14×128]` | `8.96` | `12.55` (`p01=12.10`) | `0.710×` | `0/1000` Gaussian draws (`p = 0.001`) |
| `Qwen3.8 -> Mouth (W_inst)` | `[20480×2048]` | `65.80` | `1861.8` | **`0.035×`** | Identical bytes to `W_text` (`use_split_heads = false`, one shared map) |
| `DeepSeek-V4.1 -> Mouth (W_inst)` | `[20480×2048]` | `46.81` | `1861.8` | **`0.025×`** | `W_text` differs (`PR = 27.42`) |
| `Inkling -> Mouth (W_inst / W_text / W_dig2)` | `[9216×2048..4096]` | `6.79 / 30.39 / 5.79` | `1675–2836` | **`0.002–0.018×`** | Rank-limited (`num_rank 109 / 57 / 6`) from 256 fit clips |
| `DeepSeek-V4.1 / Qwen3.8 -> YuE2` | `[20480×2048]` | `52.47 / 417.32` | `1861.8` | `0.028× / 0.224×` | Polyphonic music spans an `8×` range across donors (`52` to `417`) |

Sample-size sweeps (`n = 32..640`) show random targets follow `PR ≈ 0.55 * n` (`17` at `n=32` up to `145` at `n=256`), while shuffled-pair fits on unrelated images land in `31.4–109.7`. Thus raw `PR ≈ 39–66` reflects sample-count/target-offset geometry rather than a conserved biological/robotic/speech band.

---

## 5. Honest Nulls & Scope Boundaries

1. **Untrained Biological Reservoir Null (`Test 4`):** Projecting `Inkling-2-Mini` `fit` (`640` prompts) and `val_dev` (`160` prompts) hidden states into a `512`-neuron sensory input slice of the real `49,393×49,393` signed connectome `W_fly` and propagating `1–3` linear+ReLU hops gave no advantage over an exact degree- and weight-preserving rewired null `W_rewired`:
   - Direct `Inkling → H3` ceiling (`val_dev`): `cos = 0.998592`, `R² = 0.918093`
   - `t=0` sensory projection only (`512d`): `cos = 0.998281`, `R² = 0.868738`
   - `W_fly` real connectome (`hop_1 / hop_2 / hop_3`): `cos = 0.998280 / 0.998280 / 0.998280`, `R² = 0.868133 / 0.868215 / 0.868224`
   - `W_rewired` null (`hop_1 / hop_2 / hop_3`): `cos = 0.998279 / 0.998280 / 0.998280`, `R² = 0.868495 / 0.868483 / 0.868477` (`delta_hop1 = +1e-6`, `delta_hop3 = 0.000000`).
   - Replacing raw readout with `W_fly` `hop_1` projected into the `256d` biological SVD basis dropped further to `cos = 0.997223`, `R² = 0.753778`.
2. **Synaptic Topology → 3D Soma Coordinates (`Test 2`):** Fitting FP64 Ridge from the `256d` synaptic spectral embedding to 3D soma positions (`µm`) across `35,136` train neurons and evaluating on `9,143` neurons from strictly disjoint cell types yielded `R² = +0.1309` (`median_err = 160.31 µm`, `mean_err = 165.68 µm` vs `172.99 µm` mean baseline; `B0` shuffled `R² = -0.0013`). In insect brains, cell bodies sit on the outer rind while wiring specificity occurs inside interior neuropil arbors, so synaptic topology weakly constrains soma coordinates.
3. **Rejected Claims Kept Explicit:** Neither the `PR 39–66` shared-band hypothesis across Fly/Humanoid/Speech nor the narrow `H3` visual-ridge hypothesis survived shape-normalized Gaussian, shuffled-pair, or rank-1 mean-removal controls. Notice also that in `Qwen3.8 -> Mouth`, `W_inst` and `W_text` share identical bytes by design (`use_split_heads = false`) and must not be double-counted as two independent maps.

---

## 6. Engineering Takeaways Verified After Audit

1. **Match bridge parameterization to target anisotropy (Retained).** Same-modality bridges (bilateral connectome, Brain ↔ Brain) are near-orthogonal (`85.9%–99.1%` `R²` retention under rigid Procrustes), whereas cross-modal `Brain → Video Diffusion` bridges (`17.7%–17.9%` rigid `R²` retention) require unconstrained per-axis scaling (FP64 Ridge or explicit SVD scale factors).
2. **Never use raw `PR` or uncentered cosine without subtracting target mean offsets & checking random-shape nulls.** `MiniMax-H3`'s large constant `target_mean` creates both an illusory `0.995` rigid Procrustes cosine (`R² = 0.167`) and an illusory rank-1 `PR = 1.2–5.5` spike that disappears completely (`PR -> 253–388`) once top-1 is subtracted. Similarly, raw `PR` must be normalized against same-shape Gaussian / sample-count curves before comparing across matrices of different dimensions.
3. **Budget rank on post-mean-centered full spectra, not truncated top-256 estimates.** Non-H3 visual keys span `PR = 127–592` (`440–752` post-top-1), motor RL weights concentrate tightly below Gaussian random matrices (`14.41×` in `W0`), and polyphonic music keys depend strongly on donor trunk (`52.5` vs `417.3`).

---

## 7. Artifact Provenance & Reproduction

All measurements ran on CPU (`$0.00` GPU cost) from SHA-256-verified public upstream datasets and frozen Atlas `.safetensors` keys (scripts/reports carry no private host filesystem paths):

| Artifact | SHA-256 |
|---|---|
| Controlled Spectral Audit Report (`controlled_spectral_audit_report.json`) | `1cecbd24be613c93d46ce3fdbc2b7aac58972c009662ce8ba3fff155b1efd727` |
| Fly-49k Plato's Key Probe Report (`fly_connectome_49k_platos_probe_report.json`) | `8e517cfcc658fa4004cbd7e08bbf2a82a1db8a102ea18258047ee8d7bf32eff4` |
| Fly-49k Left→Right Key (`fly49k_left_to_right_platos_key.safetensors`) | `ca8d42326cef7579f5cb32d8381ac0d81cbec397126a8d992bd7d594133c0d74` |
| Unitree H2 WBC ONNX Policy (`agile_velocity.onnx`) | `c9f9f1d2e5460683967921ead8ed00d165bd1cde623b5efaa0b0ea4f327cfe06` |
| Unitree H2 WBC Spectral Report (`unitree_h2_wbc_spectral_report.json`) | `75f8ec3107f923294e5013f81785e7563d26c5449ffd370b9e39ad07ca75de3b` |
| Cross-Domain Comparison Report (`fly_vs_atlas_omni_comparison.json`) | `4922561dc6e6756904a59cc63a64f179452387868dedaa1e3f89f40622b2fa0e` |
| Probe Script (`probe_fly_platos_keys.py`) | `283bc4bc26cc89814d3f50e9c96b76b96c69b2292889c3138dee7064800d95f7` |
| Comparison Script (`compare_fly_vs_atlas_omni.py`) | `413676bd47b1354407dc66adfbced164e267fcaf0d399273ea1a78f2b4135abb` |

### Upstream Credits
- Biological connectome dataset: `fernandofernandes/fly-connectome-49k` (CC-BY-4.0, derived from MaleCNS / FlyWire *Drosophila* central-brain connectome).
- Whole-body humanoid RL velocity controller: `nvidia/agile_wbc_unitree_h2` (`agile_velocity.onnx`).
