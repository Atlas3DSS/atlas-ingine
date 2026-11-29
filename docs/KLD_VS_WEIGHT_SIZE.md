# Mean KLD against weight size: Inkling-2-Mini packs from Atlas, Unsloth and Kaitchup Dondon

![Scatter of mean KLD against weight size for 19 rows, with the frontier drawn and a table beside it](media/kld_vs_weight_size_991.png)

**What was run.** 14 packs of Inkling-2-Mini and the BF16 reference scored on the same 1,048,576 tokens: 16 samples of 65,536, half natural text in seven languages and half code. Down and to the left is better. Four Atlas packs were also scored with FP8 KV and FP8 dense layers at run time, which makes 19 rows. On the frontier: 3 Atlas packs, 5 external checkpoints and the BF16 reference. KLD is taken at every position over the BF16 model's top 100 tokens, both distributions renormalised, with text and code weighted equally.

| # | Pack (bold: on the frontier) | Engine | GiB | With embeddings | Mean KLD | Text | Code |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | **BF16 reference** | llama.cpp | 47.77 | 48.63 | 0.00000 |  |  |
| 2 | **Atlas NVFP4+MXFP8 · BF16 KV** | atlas-ingine | 16.73 | 17.59 | 0.00216 | 0.0017 | 0.0026 |
| 3 | Atlas NVFP4+MXFP8 · FP8 KV + dense | atlas-ingine | 16.73 | 17.59 | 0.00388 | 0.0038 | 0.0039 |
| 4 | **Unsloth UD-IQ4_XS** | llama.cpp | 14.18 | 14.64 | 0.00647 | 0.0079 | 0.0051 |
| 5 | **Unsloth UD-Q3_K_XL** | llama.cpp | 12.39 | 12.68 | 0.01022 | 0.0142 | 0.0062 |
| 6 | **Dondon Q3_K_M** | llama.cpp | 10.61 | 10.85 | 0.01500 | 0.0215 | 0.0085 |
| 7 | **Dondon Q3_K_S** | llama.cpp | 9.07 | 9.30 | 0.02680 | 0.0412 | 0.0124 |
| 8 | Atlas EXL3 9G · BF16 KV | atlas-ingine | 9.14 | 9.39 | 0.02789 | 0.0432 | 0.0126 |
| 9 | **Atlas EXL3 9G FP8-disk · BF16 KV** | atlas-ingine | 8.11 | 8.35 | 0.02862 | 0.0443 | 0.0129 |
| 10 | **Atlas EXL3 9G FP8-disk · FP8 KV + dense** | atlas-ingine | 8.11 | 8.35 | 0.02865 | 0.0443 | 0.0130 |
| 11 | Atlas EXL3 9G · FP8 KV + dense | atlas-ingine | 9.14 | 9.39 | 0.02865 | 0.0443 | 0.0130 |
| 12 | Atlas Elastic 12G | atlas-ingine | 11.63 | 12.49 | 0.03038 | 0.0468 | 0.0139 |
| 13 | Unsloth UD-Q2_K_XL | llama.cpp | 8.27 | 8.50 | 0.03897 | 0.0600 | 0.0179 |
| 14 | **Atlas EXL3 8.4G · BF16 KV** | atlas-ingine | 7.63 | 7.88 | 0.03929 | 0.0625 | 0.0160 |
| 15 | **Atlas EXL3 8.4G · FP8 KV + dense** | atlas-ingine | 7.63 | 7.88 | 0.03930 | 0.0625 | 0.0161 |
| 16 | Atlas Elastic 8G (GGUF) | llama.cpp | 9.32 | 9.67 | 0.04447 | 0.0684 | 0.0206 |
| 17 | Atlas Elastic 10.5G | atlas-ingine | 9.53 | 9.77 | 0.04726 | 0.0738 | 0.0207 |
| 18 | **Dondon Q2_K_XS** | llama.cpp | 7.21 | 7.44 | 0.05085 | 0.0792 | 0.0225 |
| 19 | Atlas Elastic 10G | atlas-ingine | 9.73 | 10.59 | 0.08414 | 0.1301 | 0.0382 |

**Gaps over 5 % that are open.**
- **Dondon Q2_K_XS** (7.21 GiB, KLD 0.0508) is the smallest pack. The smallest Atlas pack, Atlas EXL3 8.4G, is 5.9 % larger with 22.7 % lower KLD (lower on 16 of 16 samples).
- **Dondon Q3_K_S** (9.07 GiB, KLD 0.0268): no Atlas pack up to 9.52 GiB is within 5 % at published-speed settings. The best, Atlas EXL3 9G FP8-disk (8.11 GiB, 0.0287), is 11 % smaller with 7 % higher KLD.
- **Dondon Q3_K_M** (10.61 GiB, KLD 0.0150): no Atlas pack up to 11.14 GiB is within 5 % at published-speed settings. The best, Atlas EXL3 9G FP8-disk (8.11 GiB, 0.0287), is 24 % smaller with 91 % higher KLD.
- **Unsloth UD-Q3_K_XL** (12.39 GiB, KLD 0.0102): no Atlas pack up to 13.01 GiB is within 5 % at published-speed settings. The best, Atlas EXL3 9G FP8-disk (8.11 GiB, 0.0287), is 35 % smaller with 180 % higher KLD.
- **Unsloth UD-IQ4_XS** (14.18 GiB, KLD 0.0065): no Atlas pack up to 14.89 GiB is within 5 % at published-speed settings. The best, Atlas EXL3 9G FP8-disk (8.11 GiB, 0.0287), is 43 % smaller with 343 % higher KLD.
- **Not scored here: 13 of the 20 checkpoints on the chart on [Kaitchup's Inkling-2-Mini-chimachima-kaiPTQ model card](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ)** (“Inkling 2 Mini GGUF Evaluations”, 192 samples each). By the figures printed there, 3 would be on this frontier: Chimachima kaiPTQ-Q3_K_M (11.03 GiB, 0.01067), Chimachima kaiPTQ-Q3_K_S (9.25 GiB, 0.01812), Chimachima kaiPTQ-Q2_K_XS (7.41 GiB, 0.03671). Chimachima kaiPTQ-Q2_K_XS is smaller and lower than Atlas EXL3 8.4G, which would leave two Atlas packs on the frontier in place of three. Sample sets and size measures differ: on the 6 checkpoints scored in both, our KLD is 0.82× to 1.83× the printed figure, and the printed size (loading memory) is 0.14 to 0.40 GiB above ours (file bytes).

**Reading the frontier.**
- **Pairs these 16 samples do not rank.** Atlas EXL3 8.4G and Unsloth UD-Q2_K_XL differ by 0.00033 (standard error 0.00097, t = 0.34; Atlas EXL3 8.4G lower on 10 of 16 samples), and by 0.00033 (t = 0.35) at the published-speed settings; Atlas is 0.64 GiB smaller. Atlas EXL3 9G and Dondon Q3_K_S are unranked only with BF16 KV and BF16 dense layers: they differ by 0.00109 (standard error 0.00077, t = 1.42; Dondon Q3_K_S lower on 12 of 16 samples). At the published-speed settings Dondon Q3_K_S is lower by 0.00186 (standard error 0.00077, t = 2.40; lower on 15 of 16 samples) and 0.07 GiB smaller.
- **Two engines.** Atlas packs ran in atlas-ingine and GGUF packs in llama.cpp; all were scored against one llama.cpp BF16 reference, so Atlas figures include any engine-to-engine difference. That difference is no more than 0.00216, the whole KLD of pack 2, which is larger than both gaps between Dondon Q3_K_S and Atlas EXL3 9G (0.00109 and 0.00186).
- **At the settings used for published speeds** (FP8 KV and FP8 dense layers at run time, drawn as rings). Atlas EXL3 8.4G scores 0.03930 and Atlas EXL3 9G FP8-disk scores 0.02865: each is within 0.00004 of its BF16-KV figure (t = 0.09 and 1.18) and keeps its place on the frontier. Atlas EXL3 9G scores 0.02865, identical to FP8-disk on every one of the 16 samples, so at these settings it gives the same output as a pack 1.03 GiB smaller; its lower 0.02789 exists only with BF16 dense layers.
- **Atlas packs off the frontier.** Elastic 12G scores worse than the smaller Dondon Q3_K_M; Elastic 8G (GGUF), Elastic 10.5G, Elastic 10G score worse than the smaller Dondon Q3_K_S.

**Limits.** One corpus of 16 samples from our own sources. Size is tensor bytes in the files, not run-time VRAM; draft, vision and KV memory are not counted. The GGUF runs use llama.cpp with a two-hunk fix to its NVFP4 scale loading.

**Provenance.** Corpus sha256 `1e957d6233fd`, summary `378dc1f59967`, per-sample files `771e4808dc86` and `4cc7ef01b8de`.
