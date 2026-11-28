# Combining Chantless With Plato's Keys on YuE2-3B

**Direct answer:** You could not find a combined `Chantless + YuE2-3B + Plato's Key` repository because **none has been published yet**. The two pieces live in separate repositories today, and our PyTorch integration that stacks them together on `YuE2-3B` is in active development and controlled benchmarking right now (no combined checkpoint or combined benchmark numbers are claimed yet).

- **Live today — Plato's Key for `YuE2-3B`:** Our closed-form `Inkling-2-Mini -> YuE2-3B` key is published on Hugging Face at [`Atlas3D/Inkling-2-Mini-Omni-Platos-Keys`](https://huggingface.co/Atlas3D/Inkling-2-Mini-Omni-Platos-Keys) (`yue2_music/inkling_to_yue2_music.safetensors`, also linked in the [`Atlas3D/omni-by-atlas`](https://huggingface.co/collections/Atlas3D/omni-by-atlas-6b09daccd0f65e23233163b3) collection), with full measurements in [PAPER.md §6.4 & Appendix A.3](../modules/zero_gradient_omni_modal_grafting/PAPER.md#a3-packet-d-native-yue2-3b-48-khz-music-seam--flagship-anthem-showcase-v5) and [COMPARISONS.md](../modules/zero_gradient_omni_modal_grafting/COMPARISONS.md#6-flagship-showcase-1--omni-inkling-musical-savant-anthem-v5-8875-s-zero-qwen3-vl-32b-verified-ledger-music-gate-pass).
- **Live today — Chantless upstream & audio demo:** Chantless is an Apache-2.0 library by Deus Experiments at [`DeusExperiments/chantless`](https://github.com/DeusExperiments/chantless) (with shipped masks on [`TokenBender/Chantless`](https://huggingface.co/TokenBender/Chantless)). `@FrostForger`'s Lo-Fi music audio demo is hosted at [`deusexperiments.com/chantless-demos/`](https://deusexperiments.com/chantless-demos/).
- **In progress — Combined PyTorch port for `YuE2-3B`:** We are building and benchmarking a PyTorch adapter of Chantless's mask/Apprentice schema directly on [`m-a-p/YuE2-3B`](https://huggingface.co/m-a-p/YuE2-3B) and re-measuring our Plato's Key seam on top of the sliced weights. We will publish the mask, code, and 7-arm receipts once the controlled runs finish.

---

## Why There Is No Combined Repo Yet

Three concrete engineering facts explain the missing repo:

1. **Upstream Chantless does not support `YuE2-3B`.** At commit `c104390`, `DeusExperiments/chantless` runs `build`, `bench`, and `learn` through GGUF and `llama.cpp@afe77e18`, covering Qwen3, Qwen3.5, Gemma 4, and Inkling-2-Mini. The repository and `TokenBender/Chantless` contain no `yue2` architecture code, music config, or music mask.
2. **The Chantless music demo page publishes audio only.** `deusexperiments.com/chantless-demos/` serves 8 stereo 48 kHz FLAC tracks without masks, scripts, or a named source checkpoint.
3. **`YuE2-3B` cannot run through GGUF / `llama.cpp`.** `m-a-p/YuE2-3B` (`7.26 GB` BF16 `model.safetensors`, `3.631B` parameters, plus a separate `530 MB` `YuE2-Vae`) uses a custom Mixture-of-Transformers architecture (`yue2`): 28 layers, `d_model = 2048`, FFN width `6144`, `184,704` vocabulary rows (`32,768` codec tokens at IDs `151,853–184,620`), and **two full attention + MLP stacks per layer** (an autoregressive AR stack for score/semantic tokens and a non-autoregressive NAR flow-matching stack for audio latents). `llama.cpp` has no `yue2` architecture, and adding one would cover only the AR half.

---

## How Chantless and Plato's Keys Combine (Plain English)

Plato's Keys and Chantless act on **different parts of the model** without fighting over the same tensor dimension:

```text
  Donor LLM (e.g. Inkling-2-Mini)
      │  4-tap hidden states (concat4)
      ▼
  ┌────────────────────────────────────────────────────────┐
  │  PLATO'S KEY  (input seam — 36 MiB linear matrix R)    │
  │  h_in = mu_Y + (h_donor - mu_X) @ R   ──►  d_model=2048│
  └────────────────────────────────────────────────────────┘
      │  2048-dim input stream (unchanged width)
      ▼
  ┌────────────────────────────────────────────────────────┐
  │  CHANTLESS-SLICED YuE2-3B  (inside the trunk)          │
  │  • Vocab keep-set: 184,704 ──► ~40k rows (-0.59 GB)    │
  │  • Per-layer AR & NAR FFN width pruning (d_ff < 6144)  │
  │  • Per-layer weight quantization tiers (int8 / int4)   │
  │  • Apprentice (+0 B): late-layer AR MLP up_row_zero    │
  │    neuron switches learned from <=25 pass/fail pairs   │
  └────────────────────────────────────────────────────────┘
      │  audio latents
      ▼
  YuE2-Vae (530 MB) ──► 48 kHz stereo audio
```

1. **Plato's Key owns the input boundary.** One frozen FP64 ridge regression matrix (`h_in = mu_Y + (h_donor - mu_X) @ R`, fit in minutes on CPU with zero gradient training) translates a donor LLM's internal representations directly into `YuE2-3B`'s `2048`-dimensional input embedding stream. On full `YuE2-3B`, our native seam check verified `0.0` max abs diff and 16-step rollout parity (`att-0fcf223c`, `att-c6acea7c`), and continuous affect transfer matched melancholic tempo/key `4/4` (`78.5 BPM`, `K:Bb` vs `156.75 BPM` under swapped upbeat context).
2. **Chantless owns the internal trunk weights.**
   - **Capability extraction (`extract`):** removes unused vocabulary rows (keeping audio codec tokens, specials, and genre/ABC tags), narrows per-layer AR and NAR FFN intermediate widths (`d_ff`, Wanda-ordered under generative-preserve token KL plus NAR latent MSE), and assigns per-layer weight quantization tiers to target `<= 25%` of the `7.26 GB` BF16 backbone (`<= 1.815 GB`, reported alongside total size including the `530 MB` VAE).
   - **Apprentice steering (`learn`, `+0 B`):** switches off a small set of late-layer AR MLP rows (`up_row_zero`, roughly layers 22–27) using `<= 25` real good/bad mix examples with A-GEM protection, adding zero bytes to the checkpoint.
3. **Why they stack cleanly:** Every Chantless cut keeps `YuE2-3B`'s `d_model = 2048` residual stream intact. The Plato's Key matrix plugs into the sliced specialist's input seam with no shape mismatch. Because pruning shifts downstream activations slightly, we re-measure ABC/music-gate parity on the sliced model and can refit the closed-form linear ridge matrix against the sliced trunk on CPU in a few minutes if needed (still zero GPU gradient training).

---

## Where to Find Everything That Exists Today

| Component | Status | Link |
|---|---|---|
| Base `YuE2-3B` music model | Live (upstream) | [`m-a-p/YuE2-3B`](https://huggingface.co/m-a-p/YuE2-3B) |
| `Inkling-2-Mini -> YuE2-3B` Plato's Key (`36 MiB` `.safetensors`) | Live (Atlas) | [`Atlas3D/Inkling-2-Mini-Omni-Platos-Keys`](https://huggingface.co/Atlas3D/Inkling-2-Mini-Omni-Platos-Keys) (`yue2_music/inkling_to_yue2_music.safetensors`) |
| Omni by Atlas Hugging Face Collection | Live (Atlas) | [`Atlas3D/omni-by-atlas`](https://huggingface.co/collections/Atlas3D/omni-by-atlas-6b09daccd0f65e23233163b3) |
| Plato's Key math, `YuE2-3B` seam & Anthem v5 results | Live (this repo) | [START_HERE.md](../START_HERE.md) · [PAPER.md §6.4 & A.3](../modules/zero_gradient_omni_modal_grafting/PAPER.md#a3-packet-d-native-yue2-3b-48-khz-music-seam--flagship-anthem-showcase-v5) · [loaders/](../modules/zero_gradient_omni_modal_grafting/loaders/) |
| Chantless upstream library (Apache-2.0) | Live (Deus Experiments) | [`DeusExperiments/chantless`](https://github.com/DeusExperiments/chantless) · [`TokenBender/Chantless`](https://huggingface.co/TokenBender/Chantless) |
| `@FrostForger` Chantless Lo-Fi audio demos | Live (audio only) | [`deusexperiments.com/chantless-demos/`](https://deusexperiments.com/chantless-demos/) |
| PyTorch Chantless × `YuE2-3B` × Plato's Key integration | **In progress** | Being benchmarked now; code, masks, and receipts will land in this repo once verified |

---

## Verification Protocol Before Publishing Combined Numbers

Our PyTorch `chantless.mask/v3` port for `YuE2-3B` will publish combined results only after clearing a 7-arm controlled benchmark across 48 fixed-seed instrumental Lo-Fi prompts (24 search, 24 sealed exam):

| Arm | Definition |
|---|---|
| `A` | Full `YuE2-3B` BF16 (`7.26 GB` backbone + `530 MB` VAE) |
| `U` | Size-matched uniform slice (same byte budget as `B`) |
| `B` | Chantless Lo-Fi slice (`<= 25%` backbone target) |
| `C` | `B` + `+0 B` Apprentice `up_row_zero` switches (`<= 25` pairs) |
| `D` / `E` / `F` | Shuffled-label, empty-mask (determinism check), and flipped-label controls |

Every run will report on-disk bytes (backbone-only and backbone+VAE separately), peak VRAM, AR `tok/s`, NAR synthesis time, token KL against Arm `A`, ABC validity, deterministic music-gate metrics (key chroma, onset BPM, duration, RMS), re-measured Plato's Key compatibility on the sliced trunk, and raw listening audio.

### Known Limits on Record
- On our existing `Inkling-2-Mini -> YuE2-3B` key, held-out H3-160 cosine is `0.14`; key/tempo/ABC steering is verified on full `YuE2-3B` (`att-87bcde4d`, `att-aedf1343`), and parity on a pruned trunk is not assumed until measured.
- Structural cuts (vocabulary rows and AR/NAR FFN widths) reduce live VRAM and raise decode speed on all GPUs; weight-only `int4` tiers reduce disk bytes on Volta (`sm_70`) test runs unless paired with an `int4` inference kernel on Ampere/Ada/Blackwell.
