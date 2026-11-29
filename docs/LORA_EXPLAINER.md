# LoRA Cartridges and Stacking: One-Page Guide

## 1. LoRA cartridges (shrinking an adapter to ~1 MB)

A LoRA stores a learned change as two low-rank factors for each targeted weight matrix. A cartridge keeps selected directions from that change. Across 15 language-model checkpoints (five families), one direction per targeted matrix retained **43–93%** of the weight-update energy before quantization, yielding INT4 cartridge sizes of **0.45–1.88 MiB**.

On the **180** `val_dev` questions used to select a `Qwen3.5-4B` preset (math, code, and tool-calling), the **1.40 MiB** rank-1 FP16 cartridge (**78× smaller** than the full LoRA) passed **87** (`V = 0.517`) and the full adapter passed **85** (`V = 0.511`). The cartridge passed four more math items (`15` vs `11`), tied on code (`31` vs `31`), and passed two fewer tool calls (`41` vs `43`). A size-matched random-orthogonal control scored close to the unmodified base model (`52` vs `51` passed; `V = 0.337` vs `0.331`). The locked blind evaluation has a separate **1,121** items (plus **30** preservation items) and is still in progress.

## 2. Stacking multiple LoRAs

Of **246** stored public adapter exports, **202** fell into **42** multi-adapter groups and **44** were singletons. The largest `FLUX.1-dev` group contained **18** adapters; the geometric stacking sweep reached **17**. Collisions appeared mainly in near-duplicate/same-family groups (`MiniMax-H3`, `LTX-2.3`) or under large weight-norm imbalance (`Wan2.1`).

On four `SDXL-1.0` prompts (**432** distinct audited `1024×1024` PNGs across Stages 2 and 2b; [visual stacking ladder](media/lora_manifold/stage2_contact_ladder_k0_to_k17.png)):
- A matched-singular-value random-orthogonal update stayed near stock on the measured metrics (`SigLIP2 0.229` vs `0.232` stock).
- Replacing three correlated anime sliders in an 8-adapter stack with the three tested low-overlap substitutes improved prompt alignment on all four prompts (`0.200 → 0.216`).
- At **17** adapters, capping total update norm improved mean prompt alignment (`0.214` vs `0.187`) while weakening individual style activation. These results give no universal stack-size cutoff.

## 3. Colliding accelerators (`TCD + LCM`) and negative findings

For the compressed `TCD + LCM` adapters on the four `SDXL` prompts, mean RGB-channel clipping was **30.85%** with naive blending, **23.99%** with atlas layer routing, and **26.26%** with inverse routing (atlas lower on `2/4` prompts; lower noise on `4/4`). Four-step native `LCM` (**0.59%**) and eight-step Euler `TCD` (**2.66%**, `0.02665`) each clipped less than either merged route on all four prompts. Native four-step rank-2 `TCD` produced noise-like images; the cause is unresolved (no full-rank control was run).

Global weight-space Gram-Schmidt did not improve `SDXL-17` or `TCD + LCM`. Dynamic versus static disjoint channel masking (Algorithm 2 OMC) changed clipping in opposite directions across two mask seeds (`-0.84` pp vs `+1.29` pp). None of three pre-registered style slider pairs qualified on solo strength at `w = 2, 3`, so held-out dual-style rendering was not run.

---

**Deeper references for agents and engineers:**
- [LoRA Stacking & Blend-Space Geometry Report](LORA_MANIFOLD_STACKING_REPORT.md) — Stage 1, Stage 2, and Stage 2b measurements, nine figures, SHA-256 digests, and audit caveats.
- [LoRA Cartridge Technical Reference](LORA_CARTRIDGE_AGENT_GUIDE.md) — 261-adapter catalog (`15` LLM checkpoints + `246` stored public exports), `Qwen3.5-4B` `val_dev` tables, and atlas conflict summary.
