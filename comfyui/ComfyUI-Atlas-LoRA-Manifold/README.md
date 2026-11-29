# Atlas LoRA Cartridge & Manifold Studio (ComfyUI Custom Nodes)

Standalone Apache-2.0 pure Python/PyTorch ComfyUI custom node pack for compressing LoRAs into low-rank cartridges, inspecting pairwise geometric overlap and weight-norm balance before generation, and stacking multiple LoRAs cleanly in stock ComfyUI.

**Zero `atlas-ingine` lock-in.** This pack depends only on `torch`, `safetensors`, and `numpy` (all bundled with stock ComfyUI) and runs on any CPU or GPU.

## Install

Copy or symlink this directory into your ComfyUI `custom_nodes` folder and restart ComfyUI:

```bash
# Option A: copy only this standalone folder into ComfyUI/custom_nodes/
cp -r comfyui/ComfyUI-Atlas-LoRA-Manifold /path/to/ComfyUI/custom_nodes/ComfyUI-Atlas-LoRA-Manifold

# Option B: symlink from a local clone
ln -s /path/to/atlas-ingine/comfyui/ComfyUI-Atlas-LoRA-Manifold /path/to/ComfyUI/custom_nodes/ComfyUI-Atlas-LoRA-Manifold
```

No C++/CUDA build step and no extra dependencies beyond stock ComfyUI are required.

## Nodes

All nodes appear under **`Atlas LoRA Manifold`**.

### 1. `AtlasLoRACartridgeCompressor`
Compresses any standard `.safetensors` LoRA (Kohya/sd-scripts, Diffusers, PEFT, LyCORIS LoCon/Tucker across SDXL, FLUX, Wan, SD1.5, SD3, LLM checkpoints) via exact FP64 or FP32 QR-SVD ridge extraction without materializing dense weight matrices.

- **Exports**:
  - `fp16` (rank 1, rank 2, or up to rank 16): standard `.safetensors` preserving original key naming conventions (`lora_down`/`lora_up` + `alpha`, `lora_A`/`lora_B` + `alpha`, Conv2d shapes) and loadable directly by stock ComfyUI `LoraLoader`.
  - `int4`: real asymmetric group-64 packed INT4 `.safetensors` (`atlas_lora_cartridge_int4_v1`, ~4x smaller than FP16). Automatically dequantized on load by `AtlasLoRAManifoldInspector` and `AtlasLoRAManifoldStacker`.
- **Outputs**: `cartridge_path`, `report`, `r1_energy_pct`, `r2_energy_pct`, `compression_ratio` (plus exact post-quantization energy retention and mean effective rank in the text report).
- **Optional module pruning**: `keep_top_energy_pct` (default `100%`) keeps the highest-energy modules covering the chosen share of total Frobenius energy (for example, `80%`).

### 2. `AtlasLoRAManifoldInspector`
Inspects 2 to 17+ LoRAs **before generation** using exact low-rank Frobenius Gram contractions (no dense weight materialization).

- Accepts chained `ATLAS_LORA_STACK` inputs (`AtlasLoRAStackEntry`), up to 4 inline dropdown slots, and/or newline-separated `extra_loras` (`name_or_path|strength_model|strength_clip`).
- Computes the exact pairwise signed and absolute Frobenius cosine (`|cos|`) matrix, participation ratio (`PR`), individual and combined stacked Frobenius norms (`||sum dW||_F`), and per-band (`down`/`mid`/`up`/`other`) peak overlap.
- Flags:
  - **Collision warnings** (`|cos| >= 0.25` by default): near-duplicate/same-family adapters (`|cos| >= 0.85`) and high-overlap pairs (`0.25 <= |cos| < 0.85`).
  - **Weight-norm dominance warnings** (`eff ||dW||_F >= 3.0x` stack median or single-adapter share `>= 65%` for 3+ adapters).
  - **Architecture/shape mismatch warnings** when two adapters share 0 compatible target modules.
- Outputs `(lora_stack, report, overlap_json, has_collision, has_norm_dominance)` so it wires straight into `AtlasLoRAManifoldStacker`.

### 3. `AtlasLoRAManifoldStacker`
Applies a LoRA stack (including standard `.safetensors` and Atlas INT4 cartridges) onto stock ComfyUI `MODEL` and optional `CLIP` using stock `comfy.sd.load_lora_for_models`.

- **Fixed total Frobenius norm cap (`max_total_norm`)**: Computes exact stacked `||sum dW||_F` across active modules and uniformly rescales model strengths when the cap is exceeded (`0.0` disables capping).
- **Subset selection (`selection_mode`)**: `keep_all`, `greedy_low_overlap` (selects up to `max_active_loras` minimizing cumulative pairwise `|cos|`), or `drop_collisions` (skips later LoRAs colliding above `collision_threshold`).
- **Exploratory U-Net down/mid/up layer-band routing (`band_routing_preset`)**: `off`, `custom_per_entry` (using `band_down`/`band_mid`/`band_up` from `AtlasLoRAStackEntry`), `split_first_two_down_mid_vs_up`, or `split_first_two_up_vs_down_mid`, with optional per-adapter norm preservation (`band_preserve_norm`). Emits an explicit warning if 0 U-Net band modules match (for example on DiT backbones).
- **Deterministic static disjoint output-channel masks (`static_omc_mode`)**: `off`, `disjoint_unscaled`, or `disjoint_preserve_norm`, seeded deterministically per `(omc_seed, module_key)` via SHA-256. Guarantees zero cross-branch Frobenius inner product while keeping patches strictly low-rank.

### 4. `AtlasLoRAStackEntry`
Lightweight chainable helper node that appends one LoRA (with per-adapter `strength_model`, `strength_clip`, and `band_down`/`band_mid`/`band_up` multipliers) to an `ATLAS_LORA_STACK` for building 2..17+ LoRA stacks cleanly.

## Empirical Scope and Honest Limitations

All UI tooltips and defaults reflect the verified measurements in [`docs/LORA_EXPLAINER.md`](../../docs/LORA_EXPLAINER.md) and [`docs/LORA_MANIFOLD_STACKING_REPORT.md`](../../docs/LORA_MANIFOLD_STACKING_REPORT.md):

- **Cartridge compression**: Across 15 LLM checkpoints, rank-1 kept 43% to 93% of Frobenius weight-update energy before quantization. In exploratory SDXL testing, native 4-step `LCMScheduler` (`CFG=0`) on compressed rank-2 `LCM-SDXL` produced clean images (0.59% RGB clipping), while native 4-step `TCDScheduler` (`CFG=0, eta=0.3`) on compressed rank-2 `TCD-SDXL` produced noise-like images (unresolved without a full-rank control). Always verify compressed accelerator LoRAs visually.
- **Stack size & norm capping**: Diverse LoRAs stay geometrically low-overlap up to `k=17` (SDXL) and `n=18` (FLUX.1-dev). In 4-prompt SDXL tests at `k=17`, capping total update norm improved prompt alignment (`SigLIP2 0.214` vs `0.187`) while weakening individual style activation. There is no universal stack-size cutoff.
- **Dual-style band routing is exploratory**: None of 3 tested SDXL slider pairs qualified on solo strength at `w=2, 3`, so dual-style layer-band routing is unverified and labeled exploratory.
- **Colliding accelerators (`TCD + LCM`)**: Layer-band routing cut RGB clipping compared to naive merging under 8-step Euler (`23.99%` vs `30.85%`), but a single accelerator (`Solo TCD 2.66%`, native 4-step `Solo LCM 0.59%`) clipped less than either merged route on all four prompts. Use one accelerator rather than merging two.
- **Static vs dynamic OMC**: This node implements deterministic **static** disjoint output-channel masks applied across all steps, not per-step dynamic Algorithm 2 OMC (Zhang et al., [arXiv:2510.03262](https://arxiv.org/abs/2510.03262)), which reversed clipping sign across two mask seeds in Stage 2b.

## Example Workflow

Load [`examples/atlas_lora_manifold_workflow.json`](examples/atlas_lora_manifold_workflow.json) in ComfyUI (`Load` -> select JSON) and pick your checkpoint and LoRAs in the dropdowns.

## Running Unit Tests (CPU)

```bash
python3 -m unittest discover -s tests -p "test_*.py" -v
```

## License

Apache-2.0 ([LICENSE](LICENSE)).
