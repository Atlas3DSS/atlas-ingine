# Mean KLD against weight size: Inkling-2-Mini packs from Atlas, Unsloth and Kaitchup

![Scatter of mean KLD against weight size for 22 rows, with the frontier drawn and a table beside it](media/kld_vs_weight_size_991.png)

**Result.** One Atlas pack is on the frontier: NVFP4+MXFP8 at 16.73 GiB (KLD 0.00216). Every Atlas pack below 16 GiB is off it. Below 11 GiB the frontier is Kaitchup's: the three Chimachima kaiPTQ packs, run in kaiLLM, and Dondon Q3_K_S.

**What was run.** 17 packs of Inkling-2-Mini and the BF16 reference, each scored on the same 1,048,576 tokens (16 samples of 65,536, half natural text in seven languages, half code) in three engines. Four Atlas packs were scored again with FP8 KV and FP8 dense layers, the settings used for published speeds, which makes 22 rows: [all 22 rows, unranked pairs and file hashes](../README_AGENTS.md#inkling-2-mini-packs-mean-kld-against-weight-size-all-22-rows). KLD is taken at every position over the BF16 model's top 100 tokens, both distributions renormalised, with text and code weighted equally.

**The frontier** (no other row is both smaller and lower).

| # | Pack | Engine | GiB | Mean KLD | Text | Code |
|---:|---|---|---:|---:|---:|---:|
| 11 | Chimachima kaiPTQ Q2_K_XS | kaiLLM | 7.21 | 0.02820 | 0.0412 | 0.0152 |
| 9 | Dondon Q3_K_S | llama.cpp | 9.07 | 0.02680 | 0.0412 | 0.0124 |
| 7 | Chimachima kaiPTQ Q3_K_S | kaiLLM | 9.07 | 0.01470 | 0.0206 | 0.0088 |
| 5 | Chimachima kaiPTQ Q3_K_M | kaiLLM | 10.87 | 0.00902 | 0.0120 | 0.0060 |
| 4 | Unsloth UD-IQ4_XS | llama.cpp | 14.18 | 0.00647 | 0.0079 | 0.0051 |
| 2 | Atlas NVFP4+MXFP8 · BF16 KV | atlas-ingine | 16.73 | 0.00216 | 0.0017 | 0.0026 |
| 1 | BF16 reference | llama.cpp | 47.77 | 0.00000 |  |  |

Dondon Q3_K_S stays on it only because its file is 0.6 MiB smaller than Chimachima Q3_K_S, which has 45 % lower KLD. Off it: EXL3 9G FP8-disk is matched on KLD by Chimachima Q2_K_XS, which is 0.90 GiB smaller; EXL3 8.4G scores worse than the smaller Chimachima Q2_K_XS; EXL3 9G, Elastic 8G (GGUF), Elastic 10.5G and Elastic 10G score worse than the smaller Chimachima Q3_K_S; Elastic 12G scores worse than the smaller Chimachima Q3_K_M.

**Gaps over 5 % that are open**, with Atlas packs at published-speed settings.

| | External pack on the frontier | Best Atlas pack no more than 5 % larger | Atlas size | Atlas KLD |
|---|---|---|---:|---:|
| \* | Chimachima Q2_K_XS (7.21 GiB, 0.0282) | EXL3 8.4G (7.63 GiB, 0.0393); none is that small | 5.9 % larger | 39 % higher |
| \* | Dondon Q3_K_S (9.07 GiB, 0.0268) | EXL3 9G FP8-disk (8.11 GiB, 0.0287) | 11 % smaller | 7 % higher |
| \* | Chimachima Q3_K_S (9.07 GiB, 0.0147) | EXL3 9G FP8-disk (8.11 GiB, 0.0287) | 11 % smaller | 95 % higher |
| \* | Chimachima Q3_K_M (10.87 GiB, 0.0090) | EXL3 9G FP8-disk (8.11 GiB, 0.0287) | 25 % smaller | 218 % higher |
| \* | Unsloth UD-IQ4_XS (14.18 GiB, 0.0065) | EXL3 9G FP8-disk (8.11 GiB, 0.0287) | 43 % smaller | 343 % higher |

**Pairs these 16 samples do not rank.** Six pairs have a mean difference inside its 95 % interval, with Atlas packs at published-speed settings. Two involve the frontier: Chimachima Q2_K_XS and EXL3 9G FP8-disk differ by 0.00046 (t = 0.28), Chimachima lower on 6 of 8 text samples and higher on all 8 code samples; Chimachima Q2_K_XS and Dondon Q3_K_S differ by 0.00140 (t = 1.01). EXL3 9G and Dondon Q3_K_S are unranked only with BF16 dense layers (0.00109, t = 1.42); at published-speed settings Dondon Q3_K_S is lower by 0.00186 (t = 2.40).

**Three engines, one reference.** Atlas packs ran in atlas-ingine, GGUF packs in llama.cpp and the Chimachima packs in kaiLLM; all were scored against one llama.cpp BF16 reference, so Atlas and Chimachima figures include any engine-to-engine difference. For atlas-ingine that difference is no more than 0.00216, the whole KLD of pack 2. For kaiLLM it is not bounded; two checks were run. The same Dondon Q3_K_S file scored 0.04843 in llama.cpp and 0.04705 in kaiLLM (2.85 % lower) on two 512-token samples, too few to correct with. One Chimachima pack run whole and in two chunks differed by a full-vocabulary KL of 0.0026 (512 tokens) and 0.0034 (4,096 tokens); the scored runs used 2,048-token chunks, so the kaiLLM rows carry about that much uncertainty, up to 38 % of Chimachima Q3_K_M's KLD. A chunking error is expected to add divergence from the reference, not remove it, so it does not explain the leads of Chimachima Q2_K_XS over EXL3 8.4G (0.0111) and of Chimachima Q3_K_S over EXL3 9G FP8-disk (0.0140).

**Published-speed settings** (FP8 KV and FP8 dense layers at run time, drawn as rings). EXL3 8.4G scores 0.03930 and EXL3 9G FP8-disk scores 0.02865, each within 0.00004 of its BF16-KV figure. EXL3 9G scores 0.02865, identical to FP8-disk on all 16 samples: the same output as a pack 1.03 GiB smaller. Its lower 0.02789 exists only with BF16 dense layers.

**Not scored here: 10 of the 20 checkpoints on the chart on [Kaitchup's Inkling-2-Mini-chimachima-kaiPTQ model card](https://huggingface.co/kaitchup/Inkling-2-Mini-chimachima-kaiPTQ)** (192 samples each). By its printed figures three of them are on that chart's own frontier: AtomicChat AD-IQ2_XXS-Q2 (7.31 GiB, 0.09840), Unsloth UD-IQ1_S (7.32 GiB, 0.07586), Unsloth UD-Q8_K_XL (20.59 GiB, 0.00248); the first two are smaller, on that chart's size measure, than every checkpoint scored here. On the 9 checkpoints scored in both, our KLD is 0.77× to 1.83× the printed figure (0.77× to 0.85× on the Chimachima packs) and the printed size (loading memory) is 0.14 to 0.40 GiB above ours (file bytes). The card describes the Chimachima packs as “low-bit versions of Inkling 2 Mini for kaiLLM” and points llama.cpp users to Dondon.

**Limits.** One corpus of 16 samples from our own sources. Size is tensor bytes in the files, not run-time VRAM; draft, vision and KV memory are not counted. The GGUF runs in llama.cpp use a two-hunk fix to its NVFP4 scale loading.
