# LoRA Cartridges and Stacking: One-Page Guide

**Plain-English summary.** Standard LoRA files often take 50 to 300 MB because they store full matrices on every layer, even when most of the learned change points along one or two directions. We tested two practical questions: how small can a LoRA get without losing its effect, and how many LoRAs can you load at once before images break?

## 1. Shrinking a LoRA to ~1 MB ("Cartridges")

- **Most of a LoRA lives on 1–2 directions.** Across **15 trained LLM LoRAs** spanning five model families (DeepSeek-V4.1-Flash, GLM-5.3-Flash, Inkling-2-Mini, Qwen3.5-4B, Qwen3.8-27B), keeping just the single strongest direction per layer captured **43% to 93%** of the adapter's weight energy (`92–93%` on DeepSeek-V4.1-Flash, `80%` on Inkling-2-Mini, `81%` on Qwen3.8-27B), shrinking checkpoints to **0.45–1.88 MiB** in INT4.
- **Small cartridge vs full LoRA (`Qwen3.5-4B`, 180-item dev set).** A **1.40 MiB** rank-1 FP16 cartridge (**78× smaller** than the full LoRA) matched the full LoRA across math, code, and tool-calling (`V = 0.517` vs `0.511`; `87/180` vs `85/180` passed). A same-size random direction orthogonal to the ridge behaved like the unmodified base model (`V = 0.337` vs `0.331`; `52/180` vs `51/180`).
- **Current limit:** Those scores are from the 180-item development split used to pick the cartridge preset. A locked 1,121-item blind verification run is still in progress and is not claimed yet.

## 2. Stacking many LoRAs at once (what actually breaks)

- **Unrelated LoRAs rarely collide in weight space.** Across **246 public image and video LoRAs** (`42` compatible model groups), diverse adapters stay nearly orthogonal up to `17–18` at once on `SDXL` and `FLUX`. Collisions happen when you stack near-duplicates from the same family (`MiniMax-H3`, `LTX-2.3`) or when one adapter has much larger weight norm than the rest (`Wan2.1`).
- **Real image test (`SDXL-1.0`, 4 prompts, 432 audited `1024×1024` PNGs):**
  - **Diverse LoRAs held through 12 stacked adapters** (`SigLIP2 = 0.219` vs `0.232` stock), then lost prompt fidelity at `17` (`0.187`). Random noise of the exact same weight size barely changed the image (`0.229`), so drift comes from trained styles competing rather than raw weight magnitude.
  - **Lookalike LoRAs break stacks much earlier.** Swapping just **3 overlapping anime LoRAs** out of an 8-LoRA stack for 3 distinct styles recovered prompt alignment across all 4 prompts (`0.200 → 0.216`).
  - **Do not merge two speed-up LoRAs (`TCD + LCM`).** Either accelerator **alone** (`Solo LCM` 4-step: `0.59%` clipped pixels; `Solo TCD` 8-step: `2.67%`) was far cleaner than any merged combo (`22–31%` clipped). When forced to collide, routing each to different U-Net layers beat the inverted routing (`23.99%` vs `26.26%` clipped mean, improving `2/4` prompts; lower noise on `4/4`).

![SDXL-1.0 stacking ladder from 0 to 17 LoRAs](media/lora_manifold/stage2_contact_ladder_k0_to_k17.png)

## 3. What did not work

- **Global Gram-Schmidt orthogonalization** did not improve 17-LoRA stacking or `TCD + LCM` merging.
- **Redrawing disjoint channel masks every step** (Algorithm 2 dynamic OMC) showed no consistent clipping win over static masks (the sign reversed across the two mask seeds).
- **Dual-style slider composition** stopped at our solo strength gate (`0/3` pairs qualified on both styles at `w = 2, 3`), so dual-style blending remains unproven here.

## Practical rules of thumb

1. Keep distinct concepts in a stack; do not pile up three flavors of the same style.
2. Cap total adapter strength (norm) if you stack more than ~8–12 LoRAs.
3. Pick **one** step-distillation accelerator (`LCM` or `TCD`); do not merge two together.

---

**Deeper guides for agents and engineers:**
- [LoRA Stacking & Blend-Space Geometry Report](LORA_MANIFOLD_STACKING_REPORT.md) — full Stage 1, Stage 2, and Stage 2b measurements, 9 contact sheets, SHA-256 digests, and audit caveats.
- [LoRA Cartridge Technical Reference](LORA_CARTRIDGE_AGENT_GUIDE.md) — 261-adapter catalog (`15` LLM checkpoints across 5 families + `246` HuggingFace adapters across `42` atlases), exact `Qwen3.5-4B` development-set tables, and extraction parameters.
