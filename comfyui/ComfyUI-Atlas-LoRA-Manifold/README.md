# Atlas LoRA Cartridge & Manifold Studio (ComfyUI custom nodes)

Four nodes for stock ComfyUI that do three jobs:

1. **Shrink a LoRA** into a small "cartridge" file and tell you how much of the original it kept.
2. **Check a set of LoRAs before you generate**: do any two push the model in the same direction, and is one much stronger than the rest?
3. **Apply the set** to your model, with optional limits on total strength and on which LoRAs are used.

It is plain Python on top of `torch`, `safetensors` and `numpy`, which ComfyUI already installs. It does not need `atlas-ingine`, a compiler or a GPU-specific build. License: Apache-2.0.

## What you need

| You need | Where it goes | Example |
|---|---|---|
| [ComfyUI](https://github.com/Comfy-Org/ComfyUI), a version that has the built-in **Preview as Text** node | | |
| A base checkpoint | `ComfyUI/models/checkpoints/` | [SDXL base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) (file: [`sd_xl_base_1.0.safetensors`](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/sd_xl_base_1.0.safetensors)) |
| Two or more LoRAs made for that same base model | `ComfyUI/models/loras/` | see [Links](#links) |

The measurements quoted in this guide were made with SDXL base 1.0. The inspector and stacker read other LoRA formats too (see the [node reference](#nodes) below), but the layer-band routing option only applies to U-Net models such as SDXL and SD 1.5.

## Install

Copy (or symlink) this folder into ComfyUI's `custom_nodes` folder and restart ComfyUI:

```bash
# Option A: copy only this standalone folder into ComfyUI/custom_nodes/
cp -r comfyui/ComfyUI-Atlas-LoRA-Manifold /path/to/ComfyUI/custom_nodes/ComfyUI-Atlas-LoRA-Manifold

# Option B: symlink from a local clone
ln -s /path/to/atlas-ingine/comfyui/ComfyUI-Atlas-LoRA-Manifold /path/to/ComfyUI/custom_nodes/ComfyUI-Atlas-LoRA-Manifold
```

After the restart the nodes are in the node menu under **Atlas LoRA Manifold**.

## First run, step by step

1. Open ComfyUI and load [`examples/atlas_lora_manifold_workflow.json`](examples/atlas_lora_manifold_workflow.json) (drag the file onto the canvas).
2. In **Load Checkpoint**, pick your checkpoint.
3. The LoRA names in the example (`example_style_a.safetensors`, `example_style_b.safetensors`) are placeholders. Pick your own LoRA in each of the two **Atlas LoRA Stack Entry** nodes and in the **Atlas LoRA Cartridge Compressor** node. If you do not want to make a cartridge on this run, bypass or delete the compressor node (and its Preview as Text box); nothing else depends on it.
4. Press **Queue**. Three built-in **Preview as Text** (`PreviewAny`) boxes are already wired to the Inspector, Stacker, and Compressor `report` outputs. Read the Inspector report first (see below), then look at the Stacker report and the image.

The example wires the nodes like this:

```
Load Checkpoint ──MODEL──────────────► Inspector (optional, makes the check exact for this model) ──report──► Preview as Text
Stack Entry A ─► Stack Entry B ─stack► Inspector ─stack► Stacker ─MODEL─► KSampler
Load Checkpoint ──MODEL, CLIP───────────────────────────► Stacker ─CLIP──► both prompt boxes
                                                          Stacker ─report─► Preview as Text
```

To use more LoRAs, chain more **Atlas LoRA Stack Entry** nodes, or type extra names into `extra_loras`, one per line.

In the example workflow, the Stacker starts with `max_total_norm = 0` (cap off) and `selection_mode = keep_all` so your first run shows the unedited stack and its `total_norm`. Once you have read `total_norm` and the `|cos|` table, you can turn on `max_total_norm`, switch `selection_mode` to `greedy_low_overlap` (with a nonzero `max_active_loras`) or `drop_collisions`, or try the exploratory routing/masking options.

## What the settings and readouts mean

### Cartridge Compressor: make a LoRA smaller

A LoRA stores a change to the model as a small set of directions for each layer it touches. A cartridge keeps the strongest one or two directions per layer and drops the rest.

| Setting | Plain meaning |
|---|---|
| `target_rank` | How many directions to keep per layer. `1` is smallest; `2` keeps more. |
| `export_format` | `fp16` writes a normal LoRA file that ComfyUI's own **Load LoRA** node can read. `int4` is about 4x smaller again, but only the Atlas Inspector and Stacker nodes can read it. |
| `keep_top_energy_pct` | Below 100, also drops the weakest layers until this share of the LoRA's total change is left. |
| `output_subfolder` | Where the cartridge is written, inside `ComfyUI/models/loras/` (default `atlas_cartridges`). It shows in the LoRA lists after ComfyUI refreshes its file lists, or after a restart. |
| `overwrite_existing` | Off by default, so an existing cartridge is never replaced by accident. The source LoRA is never overwritten. |

| Readout | Plain meaning |
|---|---|
| `r1_energy_pct`, `r2_energy_pct` | "Energy" is the total size of the change the LoRA makes to the weights. R1% is the share that survives if one direction per layer is kept, R2% if two are kept. 100% would mean nothing was lost. |
| `compression_ratio` | Original file size divided by cartridge file size. |
| `report` | The same figures plus the share kept after the file is written in its final number format. |

A high percentage means the cartridge is close to the original in weight terms. It does not promise the pictures look the same, so compare images before relying on a cartridge. In our tests, across 15 language-model checkpoints one direction per layer kept between 43% and 93%, before the file is written in its final number format. On SDXL at four steps, a rank-2 cartridge of the LCM speed-up LoRA clipped 0.59% of colour channels, and a rank-2 cartridge of the TCD speed-up LoRA gave noise-like images; the cause is not resolved and no full-size control was run.

The compressor refuses LoRA variants it cannot measure correctly (DoRA, LoHa, LoKr, OFT/BOFT, GLoRA, and files that carry full weight patches) instead of writing a cartridge with a misleading percentage.

### Manifold Inspector: check a set before generating

| Readout | Plain meaning |
|---|---|
| `\|cos\|` table (overlap) | One number per pair of LoRAs, from 0 to 1. Near 0: the two change the model in unrelated ways. Near 1: they change the same weights in the same or exactly opposite way. |
| Collision warning | A pair is flagged at `collision_threshold` (default `0.25`). At `0.85` or more the report calls the pair near-duplicate or same-family. |
| `PR` (participation ratio) | Roughly how many independent LoRAs the set behaves like. For example, `PR = 16.7` for 17 LoRAs means they are nearly all independent. |
| Norms | The size of each LoRA's change at the strength you set, and the size of the combined change. |
| Norm-dominance warning | One LoRA is far stronger than the others: by default more than `3x` the middle LoRA of the set, or more than 65% of the total when three or more are loaded. |
| `has_collision`, `has_norm_dominance` | The two warnings as true/false outputs. |

Connect the checkpoint's `MODEL` to the Inspector if you can. Without it the report still works but is marked as an estimate made from the file's layer names alone.

A warning is a reason to look more closely, not a verdict, and no warning does not promise a good image. Among 246 stored public LoRAs (202 in 42 compared groups), collisions appeared mainly between near-duplicate or same-family LoRAs, or where one LoRA was far stronger than the others.

### Manifold Stacker: apply the set

| Setting | Plain meaning |
|---|---|
| `max_total_norm` (norm capping) | A ceiling on the size of the combined change to the image model (the text encoder, CLIP, is not capped). If the set goes over it, every LoRA's model strength is turned down by the same factor. `0` = off. Read `total_norm` in the report first to see what your set comes to. The cap is exact for the sum as calculated; ComfyUI then applies LoRAs one at a time at lower precision, so the weights it ends up with can differ when large LoRAs cancel each other. |
| `selection_mode` | `keep_all` uses every LoRA. `greedy_low_overlap` keeps up to `max_active_loras` LoRAs that overlap least with each other (`0` keeps all). `drop_collisions` goes down the list and skips any LoRA that overlaps an earlier kept one by `collision_threshold` or more. |
| `band_routing_preset` (down / mid / up routing) | **Exploratory (image model only; CLIP is not routed).** A U-Net has a "down" half, a middle and an "up" half. This sends one LoRA to some of those parts and another LoRA to the rest. The `band_down`, `band_mid` and `band_up` dials on each Stack Entry are used when this is set to `custom_per_entry`. |
| `static_omc_mode` (static disjoint masks) | **Exploratory (image model only; CLIP is not masked).** In every image-model layer two LoRAs share, each output channel is given to exactly one of them, so they never write to the same channel. The split is fixed by `omc_seed` and stays the same for every sampling step. `disjoint_preserve_norm` then rescales the masked stack back to its pre-mask combined size (or 0 if opposing LoRAs cancelled to zero). |

The `report` output lists which LoRAs were kept or dropped, the combined size before and after the cap, and any warnings; `total_norm` is the final combined size for the image model, as calculated (see the note on the cap).

## What we measured, and what we did not

All image results below come from four prompts on SDXL base 1.0 and are exploratory. Full figures are in the [one-page explainer](../../docs/LORA_EXPLAINER.md) and the [stacking report](../../docs/LORA_MANIFOLD_STACKING_REPORT.md).

These figures were produced by the standalone stacking scripts behind those two documents, not by these nodes. The nodes are tested against stock ComfyUI code with small synthetic models. The example workflow has not yet been run end to end on real SDXL weights in a live ComfyUI.

- **Norm capping.** With 17 LoRAs loaded, capping the combined change raised mean prompt alignment (`0.214` against `0.187`) and weakened the individual styles. The tests give no stack size that is safe or unsafe in general.
- **Replacing overlapping LoRAs.** In an 8-LoRA set, swapping three overlapping anime sliders for three low-overlap ones raised prompt alignment on all four prompts (`0.200` to `0.216`).
- **Two speed-up LoRAs at once (TCD + LCM).** Layer routing lowered the mean share of blown-out colour channels compared with plain merging (`23.99%` against `30.85%`). One speed-up LoRA on its own clipped less than either merge on all four prompts (`0.59%` for LCM at four steps, `2.66%` for TCD at eight). Use one, not both.
- **Two styles by layer routing.** Not shown to work. None of the three style pairs we tried qualified for the test, so it was not run.
- **Static masks.** These are fixed masks, not the per-step method from the paper that proposed channel masking ([arXiv:2510.03262](https://arxiv.org/abs/2510.03262)). In our comparison of the two, the difference in clipping changed sign between two seeds (`-0.84` and `+1.29` points), so neither is shown to be better.

## Links

Each model has its own license; read it on the model page.

- Base model: [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
- Style sliders used in the stacking tests, from [ntc-ai](https://huggingface.co/ntc-ai): [90s-anime](https://huggingface.co/ntc-ai/SDXL-LoRA-slider.90s-anime), [Studio-Ghibli-style](https://huggingface.co/ntc-ai/SDXL-LoRA-slider.Studio-Ghibli-style), [cartoon](https://huggingface.co/ntc-ai/SDXL-LoRA-slider.cartoon), [cinematic-lighting-with-moody-ambiance](https://huggingface.co/ntc-ai/SDXL-LoRA-slider.cinematic-lighting-with-moody-ambiance)
- Speed-up LoRAs used in the collision tests: [latent-consistency/lcm-lora-sdxl](https://huggingface.co/latent-consistency/lcm-lora-sdxl), [h1t/TCD-SDXL-LoRA](https://huggingface.co/h1t/TCD-SDXL-LoRA)
- Atlas models: [Omni by Atlas collection](https://huggingface.co/collections/Atlas3D/omni-by-atlas-6b09daccd0f65e23233163b3)

## Nodes

All nodes appear under **`Atlas LoRA Manifold`**.

### 1. `AtlasLoRACartridgeCompressor`
Compresses a pure low-rank `.safetensors` LoRA (Kohya/sd-scripts, Diffusers, PEFT with optional sibling `adapter_config.json` and `use_rslora`, LyCORIS LoCon/Tucker across SDXL, FLUX, Wan, SD1.5, SD3, LLM checkpoints) via exact FP64 or FP32 QR-SVD ridge extraction without materializing dense weight matrices.

- **Exports**:
  - `fp16` (rank 1, rank 2, or up to rank 16): standard `.safetensors` preserving original key naming conventions (`lora_down`/`lora_up` + `alpha`, `lora_A`/`lora_B` + `alpha`, Conv2d shapes) and loadable directly by stock ComfyUI `LoraLoader`.
  - `int4`: real asymmetric group-64 packed INT4 `.safetensors` (`atlas_lora_cartridge_int4_v1`, ~4x smaller than FP16). Automatically dequantized on load by `AtlasLoRAManifoldInspector` and `AtlasLoRAManifoldStacker`.
- **Safety & validation**: Refuses overwriting the source LoRA file, refuses overwriting an existing cartridge unless `overwrite_existing=True` (race-safe atomic creation), validates all cast/quantized factors and reconstruction errors are finite before writing (rejecting FP16 overflow > 65504), and rejects adapters carrying DoRA scales or non-LoRA weight patches (`.diff`, `.w_norm`, `.set_weight`, LoHa/LoKr) so energy retention is never overstated.
- **Outputs**: `cartridge_path`, `report`, `r1_energy_pct`, `r2_energy_pct`, `compression_ratio` (plus exact post-quantization energy retention and mean effective rank in the text report).
- **Optional module pruning**: `keep_top_energy_pct` (default `100%`) ranks individual modules by Frobenius energy and keeps the top modules covering that energy share. (Note: the Qwen3.5-4B `val_dev` preset in `docs/LORA_EXPLAINER.md` ranked whole transformer blocks, not individual modules.)

### 2. `AtlasLoRAManifoldInspector`
Inspects 2 to 17+ LoRAs **before generation** using exact low-rank Frobenius Gram contractions (no dense weight materialization).

- Accepts optional `MODEL` and `CLIP` inputs (resolving same-weight ComfyUI aliases such as `unet.conv_in` vs `diffusion_model.input_blocks.0.0` via ComfyUI's key map; when omitted, output is explicitly labeled as an offline file-key estimate), chained `ATLAS_LORA_STACK` inputs (`AtlasLoRAStackEntry`), up to 4 inline dropdown slots, and/or newline-separated `extra_loras` (`name_or_path|strength_model|strength_clip`).
- Applies per-target strengths (`strength_model` on diffusion modules, `strength_clip` on text-encoder modules when `include_text_encoder=True`).
- Computes the exact pairwise signed and absolute Frobenius cosine (`|cos|`) matrix, participation ratio (`PR`), individual and combined stacked Frobenius norms (`||sum dW||_F`), and per-band (`down`/`mid`/`up`/`other`) peak overlap.
- Flags:
  - **Collision warnings** (`|cos| >= 0.25` by default): near-duplicate/same-family adapters (`|cos| >= 0.85`) and high-overlap pairs (`0.25 <= |cos| < 0.85`).
  - **Weight-norm dominance warnings** (`eff ||dW||_F >= 3.0x` stack median or single-adapter share `>= 65%` for 3+ adapters).
  - **Architecture, shape, slice, and unsupported-patch warnings** (including DoRA/`.diff` notices).
- Outputs `(lora_stack, report, overlap_json, has_collision, has_norm_dominance)` so it wires straight into `AtlasLoRAManifoldStacker`.

### 3. `AtlasLoRAManifoldStacker`
Applies a LoRA stack (including standard `.safetensors` and Atlas INT4 cartridges) onto stock ComfyUI `MODEL` and optional `CLIP` using stock `comfy.sd.load_lora_for_models`, resolving actual ComfyUI target keys and slices before model-space math.

- **Fixed total Frobenius norm cap (`max_total_norm`)**: Computes exact FP64 additive diffusion-model `||sum dW||_F` across resolved model targets via stable skinny QR (never materializing dense matrices and immune to FP32 Gram cancellation) and uniformly rescales diffusion model strengths when exceeded (`0.0` disables capping; CLIP strength is independent). Note: this certifies the computed FP64 additive update norm; sequential lower-precision backend patching (e.g. stock ComfyUI FP16 `patch_model()`) can drift on large cancelling updates.
- **Subset selection (`selection_mode`)**: `keep_all`, `greedy_low_overlap` (selects up to `max_active_loras` minimizing cumulative pairwise `|cos|`), or `drop_collisions` (skips later LoRAs colliding above `collision_threshold`).
- **Exploratory U-Net down/mid/up layer-band routing (`band_routing_preset`)**: `off`, `custom_per_entry`, `split_first_two_down_mid_vs_up`, or `split_first_two_up_vs_down_mid`, with optional per-adapter norm preservation (`band_preserve_norm`). Applies to diffusion `MODEL` weights only (CLIP independent). Emits an explicit warning if 0 U-Net band modules match (for example on DiT backbones).
- **Deterministic static disjoint output-channel masks (`static_omc_mode`)**: `off`, `disjoint_unscaled`, or `disjoint_preserve_norm`, seeded deterministically per `(omc_seed, resolved_target_key)` via SHA-256 on diffusion `MODEL` weights (CLIP independent). Guarantees zero cross-branch Frobenius inner product while keeping patches strictly low-rank, and explicitly handles exact pre-mask cancellation (`pre_norm == 0`) and impossible zero-post-mask rescaling.
- **Compatibility boundary**: Normalizes adapters through stock ComfyUI `comfy.lora_convert.convert_lora` before resolution and audits stock-loaded patch kinds. Exact modes (`max_total_norm > 0`, `static_omc_mode != 'off'`, `band_preserve_norm=True`) fail closed with specific diagnostics on DoRA, non-LoRA `.diff`/`.w_norm`/`.set_weight`/LoHa/LoKr/OFT/BOFT/GLoRA patches, intra-file duplicate target aliases, overlapping partial slices, or numerically unresolved FP64 cancellation. Plain stacking (`max_total_norm=0`, `static_omc_mode='off'`, `band_preserve_norm=False`) preserves original DoRA/passthrough keys compatibly for stock ComfyUI.

### 4. `AtlasLoRAStackEntry`
Lightweight chainable helper node that appends one LoRA (with per-adapter `strength_model`, `strength_clip`, and `band_down`/`band_mid`/`band_up` multipliers) to an `ATLAS_LORA_STACK` for building 2..17+ LoRA stacks cleanly.

## Empirical Scope and Honest Limitations

All UI tooltips and defaults reflect the verified measurements in [`docs/LORA_EXPLAINER.md`](../../docs/LORA_EXPLAINER.md) and [`docs/LORA_MANIFOLD_STACKING_REPORT.md`](../../docs/LORA_MANIFOLD_STACKING_REPORT.md):

- **Cartridge compression**: Across 15 LLM checkpoints, rank-1 kept 43% to 93% of Frobenius weight-update energy before quantization. In exploratory SDXL testing, native 4-step `LCMScheduler` (`CFG=0`) on compressed rank-2 `LCM-SDXL` produced clean images (0.59% RGB clipping), while native 4-step `TCDScheduler` (`CFG=0, eta=0.3`) on compressed rank-2 `TCD-SDXL` produced noise-like images (unresolved without a full-rank control). Always verify compressed accelerator LoRAs visually.
- **Stack size & norm capping**: Across 246 stored public adapters (202 in 42 compared multi-adapter groups), the largest `FLUX.1-dev` group contained 18 adapters and the largest measured geometric stacking sweep reached `k=17` (`SDXL-1.0` and `FLUX.1-dev`). In 4-prompt SDXL tests at `k=17`, capping total update norm improved mean prompt alignment (`SigLIP2 0.214` vs `0.187`) while weakening individual style activation. There is no universal stack-size cutoff.
- **Dual-style band routing is exploratory**: None of 3 tested SDXL slider pairs qualified on solo strength at `w=2, 3`, so dual-style layer-band routing is unverified and labeled exploratory.
- **Colliding accelerators (`TCD + LCM`)**: Layer-band routing cut RGB clipping compared to naive merging under 8-step Euler (`23.99%` vs `30.85%`), but a single accelerator (`Solo TCD 2.66%`, native 4-step `Solo LCM 0.59%`) clipped less than either merged route on all four prompts. Use one accelerator rather than merging two.
- **Static vs dynamic OMC**: This node implements deterministic **static** fixed-size disjoint output-channel masks applied across all steps, not per-step dynamic Algorithm 2 OMC (Zhang et al., [arXiv:2510.03262](https://arxiv.org/abs/2510.03262)). In exploratory 4-prompt SDXL tests, fixed-size static disjoint masks removed mean prompt drop on one norm-matched `k=8` stack while lowering style activation, and reduced clipping on one colliding accelerator pair (`TCD + LCM`). Dynamic minus matched static Bernoulli OMC reversed clipping sign across two mask seeds in Stage 2b.

## Running Unit Tests (CPU)

```bash
python3 -m unittest discover -s tests -p "test_*.py" -v
```

## License

Apache-2.0 ([LICENSE](LICENSE)).
