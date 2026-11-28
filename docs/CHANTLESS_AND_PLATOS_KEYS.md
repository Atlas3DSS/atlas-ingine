# Combining Chantless With Plato's Keys on YuE2-3B

**Direct answer:** There is still no combined `Chantless + YuE2-3B + Plato's Key` repository. The two pieces live in separate repositories. Our PyTorch port that stacks them on `YuE2-3B` has now been run through its controlled benchmark, and the results are in [Measured Results](#measured-results-28-november-2026) below. Its code, masks and audio are not published yet.

- **Live today — Plato's Key for `YuE2-3B`:** Our closed-form `Inkling-2-Mini -> YuE2-3B` key is published on Hugging Face at [`Atlas3D/Inkling-2-Mini-Omni-Platos-Keys`](https://huggingface.co/Atlas3D/Inkling-2-Mini-Omni-Platos-Keys) (`yue2_music/inkling_to_yue2_music.safetensors`, also linked in the [`Atlas3D/omni-by-atlas`](https://huggingface.co/collections/Atlas3D/omni-by-atlas-6b09daccd0f65e23233163b3) collection), with full measurements in [PAPER.md §6.4 & Appendix A.3](../modules/zero_gradient_omni_modal_grafting/PAPER.md#a3-packet-d-native-yue2-3b-48-khz-music-seam--flagship-anthem-showcase-v5) and [COMPARISONS.md](../modules/zero_gradient_omni_modal_grafting/COMPARISONS.md#6-flagship-showcase-1--omni-inkling-musical-savant-anthem-v5-8875-s-zero-qwen3-vl-32b-verified-ledger-music-gate-pass).
- **Live today — Chantless upstream & audio demo:** Chantless is an Apache-2.0 library by Deus Experiments at [`DeusExperiments/chantless`](https://github.com/DeusExperiments/chantless) (with shipped masks on [`TokenBender/Chantless`](https://huggingface.co/TokenBender/Chantless)). `@FrostForger`'s Lo-Fi music audio demo is hosted at [`deusexperiments.com/chantless-demos/`](https://deusexperiments.com/chantless-demos/).
- **Measured, not yet published — Combined PyTorch port for `YuE2-3B`:** A PyTorch adapter of Chantless's mask/Apprentice schema on [`m-a-p/YuE2-3B`](https://huggingface.co/m-a-p/YuE2-3B), with our Plato's Key seam re-measured on the sliced weights. At 23.81 % of the backbone's file size the slice is not distinguishable from the full model on our plan-faithfulness check at 24 prompts, a same-size uniform quantization loses the score plan, the Apprentice step shows no effect, and the Plato's Key still works on the slice. The limits are listed with the numbers.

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
| PyTorch Chantless × `YuE2-3B` × Plato's Key integration | **Measured; code and masks not yet published** | [Measured Results](#measured-results-28-november-2026) on this page |

---

## Measured Results (28 November 2026)

24 held-out instrumental Lo-Fi prompts (a separate 24 were used for the mask search). Every arm uses the same seeds and sampling, 1,500 codec tokens (30 s) per clip, and all exam runs were on Tesla V100 32 GB cards. Backbone bytes are the packed artifact against the BF16 `model.safetensors` (`7,261,441,640` bytes). The shared VAE (`530,512,720` bytes) is not counted.

| Arm | What | Backbone bytes (% of BF16) | Parameters | Plan-faithful | Key r |
|---|---|---|---|---|---|
| `A` | Full `YuE2-3B` BF16 | `7,261,441,640` (100 %) | 3.580 B | 7 / 24 | 0.597 |
| `U` | Uniform int4 at the same size as `B` | `1,729,061,228` (23.81 %) | 2.954 B | 0 of 0 scorable | – |
| `B` | Chantless Lo-Fi slice | `1,729,242,742` (23.81 %) | 2.687 B | 8 / 23 | 0.610 |
| `C` | `B` + Apprentice, true labels (`+0 B`) | `1,729,242,742` | 2.687 B | 9 / 23 | 0.598 |
| `D` | `B` + Apprentice, shuffled labels | `1,729,242,742` | 2.687 B | 10 / 23 | 0.621 |
| `F` | `B` + Apprentice, flipped labels | `1,729,242,742` | 2.687 B | 9 / 23 | 0.647 |
| `E` | Rerun of `B` on a different V100 | – | – | identical WAV bytes on 6 of 6 clips | – |

**Plan-faithful** means the audio passes an acoustic check (key from chroma, tempo from onsets, signal health) against the key and tempo in the clip's own ABC score plan. The denominator is the number of clips whose plan states both. It does not test whether the clip follows the key and tempo words in the prompt: that happens in 1 of 24 clips for the full model and for every slice.

What the numbers support:

1. **Slice against full model.** 8 of 23 against 7 of 24 is not a difference at this sample size (about ±4 clips of noise). The full model itself passes the check on 7 of 24 clips, so this is a coarse check. Scored on likelihood instead, the slice is measurably worse than the full model on native text (`-0.215` against `-0.167` nats per token), so it is not equivalent to it.
2. **Search against uniform at equal bytes.** The uniform int4 model's score plans have no key header, so none of its 24 clips can be scored. It still produces audio.
3. **Apprentice.** No effect on this metric. The shuffled-label and flipped-label controls score as high as the true labels.
4. **Plato's Key on the slice.** With the key supplying the text prefix, arms `A`, `B` and `C` all produce full clips; a zero prefix collapses to short, near-silent output in every arm. Teacher-forced, the key beats a swapped donor prompt on 7 of 8 prompts in every arm, by `+0.0038` (`A`), `+0.0080` (`B`) and `+0.0074` (`C`) nats per token. In sampled audio the key cannot be told from the swapped donor at 8 prompts (plan-faithful `B`: 4 of 8 with the key, 5 of 8 swapped).
5. **Size, memory and speed.** 23.81 % is file size. The int8 / int4 / int3 tiers were applied as quantize-then-dequantize in BF16, so the memory saving comes only from the width and vocabulary cuts (FFN neurons `344,064 -> 299,520`, vocabulary rows `184,704 -> 33,339`). On the V100 exam runs the slice decoded no faster than the full model (22.8 against 23.4 semantic tokens per second). On an RTX PRO 6000 Blackwell, 4 clips per arm with a shared host CPU, it gave 41.5 against 30.2 tokens per second and 6.12 against 7.90 GiB peak allocated; treat those as indicative.
6. **Omni.** The slice returned a 233.96 s, 48 kHz song through the Omni media service's worker protocol.

Differences from the protocol this page announced earlier: arm `E` is a rerun of `B` on a second card, not an empty-mask run, and the exam report does not include token KL against arm `A`.

The figures above were checked against the run's result files (52 files, all matching the run's hash list). Code, masks and audio will be linked here when they are published.

### Known Limits on Record
- The exam is 24 prompts in one genre (8 for the Plato's Key arms). The Apprentice labels are objective gate labels, not human ratings.
- Inputs outside the slice's kept vocabulary map to the mean kept embedding row, so the slice expects Lo-Fi tag vocabulary.
- On our existing `Inkling-2-Mini -> YuE2-3B` key, held-out H3-160 cosine is `0.14`; key/tempo/ABC steering is verified on full `YuE2-3B` (`att-87bcde4d`, `att-aedf1343`), and parity on a pruned trunk is not assumed until measured.
- Structural cuts (vocabulary rows and AR/NAR FFN widths) reduce live VRAM and raise decode speed on all GPUs; weight-only `int4` tiers reduce disk bytes on Volta (`sm_70`) test runs unless paired with an `int4` inference kernel on Ampere/Ada/Blackwell.
