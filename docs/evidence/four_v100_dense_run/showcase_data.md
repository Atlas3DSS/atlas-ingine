# Four Tesla V100 cards, one dense context: KV pool for 8,323,072 tokens on the cards, measured at each context length run

Result files: `results/tp4_maxctx_1058/run_262k_1m_2m/tp4_maxctx_results.json`. Every file's sha256 equals its folder's result.sha256. Nothing was measured for this video.

## Build and method

- atlas-ingine commit `2528f7351603ea906eb356e60692846d2d89a283` (on `main`), binary `<storage>/tp4_maxctx_1058/build-sm70-tp4/apps/serve/ingine-serve`, sha256 `1e4e1d043f876fd6e5a2bbbd8274a0b20f2f7ffdd8e4831aef69ee5e1f4b6f19`.
- Model folder `<storage>/models/Inkling-2-Mini-ingine`; cards CUDA_VISIBLE_DEVICES=2,3,4,5; started 2026-11-29T15:26:04Z.
- Server line: kv_mode=dense, dense_max_ctx=8,323,072, repulsor=off, kv_cache_mode=per_pass, loop_passes=3.
- request: one streamed chat request per rung, temperature 0, thinking off, at most 96 answer tokens. [from the bench script on disk, dated after the run, sha256 c95c0e07bbd1]
- prefill_tok_s: prompt tokens divided by the time from sending the request to the first answer token (so it includes sending and rendering the prompt). [re-derived from the result file's token counts and times]
- decode_tok_s: answer tokens minus one, divided by the time from the first answer token to the end of the stream. [re-derived from the result file's token counts and times]
- needles: three code words planted at 10 %, 50 % and 90 % of the prompt; a hit is the exact code word appearing in the answer. [from the bench script on disk, dated after the run, sha256 c95c0e07bbd1]
- filler: the rest of the prompt is one repeated telemetry sentence with a running line number. [from the bench script on disk, dated after the run, sha256 c95c0e07bbd1]
- Bench script `results/tp4_maxctx_1058/run_tp4_maxctx_bench.py` sha256 `c95c0e07bbd1`.

## Server line and code at the run's commit

- Server line, checked: kv_mode=dense, max_model_len=8323072, dense_max_ctx=8323072.
- In the server log 'paged full-KV pool' names a pool made of 64-token pages (kPageSize) whose size is taken from free card memory (cudaMemGetInfo) and which fails to start if card memory is short. The tiered cache that spills to host RAM and NVMe is a separate flag, --kv-paged, for Q4_0 KV; this run's log shows kv=fp8k+fp4v, not Q4_0.
  - `native/src/model/tp_engine.cpp` line 1520 at 2528f73: `throw std::runtime_error("TP BatchStatePool: insufficient VRAM for paged full-KV pool")`
  - `native/src/kernels/batch/batch.h` line 15 at 2528f73: `inline constexpr int kPageSize = 64;`
  - `native/apps/serve/main.cpp` line 177 at 2528f73: `ap.flag("--kv-paged", "3-tier paged Q4_0 full-attention KV cache (VRAM LRU + pinned UVA RAM + NVMe SwapFile)", &kv_paged);`

## The four cards at start-up (server log, MiB)

| Rank | nvidia-smi index | UUID | PCI | KV slots | Experts | Vocabulary | Not free at start | Weights | Prefiller | KV pool | Decoder + graphs | Free left | nvidia-smi used at boot |
|---:|---:|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2 | `card 0` | card 0 | 0 to 1 | 0 to 31 | 0 to 50,015 | 586 | 5,346 | 732 | 24,428 | 54 | 1,622 | 30,872 |
| 1 | 3 | `card 1` | card 1 | 2 to 3 | 32 to 63 | 50,016 to 100,031 | 586 | 5,344 | 734 | 24,428 | 68 | 1,608 | 30,886 |
| 2 | 4 | `card 2` | card 2 | 4 to 5 | 64 to 95 | 100,032 to 150,047 | 586 | 5,346 | 732 | 24,428 | 52 | 1,624 | 30,870 |
| 3 | 5 | `card 3` | card 3 | 6 to 7 | 96 to 127 | 150,048 to 200,057 | 586 | 5,346 | 732 | 24,428 | 68 | 1,608 | 30,886 |

- Each column is a difference of two 'TP rank N after <stage>: X MiB free' lines; the six columns add up to the card's 32,768 MiB (checked).
- Pool: `TP4/EP4 paged full-KV pool: 130048 pages (8323072 tokens, max_batch=1, max_ctx=8323072, kv=fp8k+fp4v)`. 64 tokens per page. Per card: free after prefiller minus free after kv_pool = 26,104 - 1,676 = 24,428 MiB (rank 0; the four are 24428, 24428, 24428, 24428). All four: 97,712 MiB = 95.42 GiB for 8,323,072 tokens, so 11.465 GiB per 1,000,000 tokens and 12310.2 bytes per token (3077.5 per card).
- FP8 keys plus FP4 values: 8,192 + 4,096 = 12,288 bytes per token. 8,323,072 x 12,288 bytes = 95.25 GiB. The log shows 95.42 GiB allocated on the four cards (4 x 24,428 MiB), 0.17 GiB more (44 MiB per card; measured 3,077.5 bytes per token per card against 3,072).
  - Where 16,384 comes from: `results/ten_year_2m_1033/local_results/v100_sm70_ladder_arm3/arm3_3m4m_ceiling_eval.json` (sha256 `af2293cb547a`). memory_budget_audit[0] of that record (active_kv_format fp8_e4m3): allocated_state_total_vram_gib 1.253875732421875 minus the sliding-window and conv state it lists separately (swa_vram_mib 160.3125 + conv_state_vram_mib 3.65625) is exactly 16,384 bytes for each of its 71,680 tokens; the same record's projected_active_global_vram_gib 1.0 for a 65,536-token window gives the same figure.
  - Nominal, not from a file: that the 16,384 bytes split evenly into keys and values (8,192 each) and that FP4 values are half the width of FP8 values (4,096), giving 8,192 + 4,096 = 12,288 bytes per token.
- TP4/EP4 P2P byte-exact probe: PASS (12/12 directed pairs verified, 4096 B/pair)
- nvidia-smi memory in use per card, lowest and highest across start-up and every rung: boot 0 rank 0 30,872 to 30,874; boot 0 rank 1 30,886 to 30,888; boot 0 rank 2 30,870 to 30,872; boot 0 rank 3 30,886 to 30,888.

## The rungs

| Rung | Prompt tokens | Share of pool | Time to first token | Prefill tok/s | Answer tokens | Decode s | Decode tok/s | Needles | Server log: prefill s, decode tok/s, finish | Result file |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 262K | 262,258 | 3.2 % | 123.032 s (2.1 min) | 2,131.62 | 76 | 2.044 | 36.69 | 3/3 | 122.886, 36.7, stop | boot 0 |
| 1M | 1,049,520 | 12.6 % | 1,064.904 s (17.7 min) | 985.55 | 76 | 4.57 | 16.41 | 3/3 | 1064.387, 16.4, stop | boot 0 |
| 2M | 2,099,185 | 25.2 % | 3,681.358 s (61.4 min) | 570.22 | 76 | 7.973 | 9.41 | 3/3 | 3680.331, 9.4, stop | boot 0 |

| Change | Decode | Prefill |
|---|---:|---:|
| 262K to 1M | -55.3 % | -53.8 % |
| 1M to 2M | -42.7 % | -42.1 % |
| 262K to 2M (8.0x the context) | -74.4 % | -73.2 % |

- Checked in the script: each rung's JSON figures against the server log line with the same prompt token count (time to first token within 2 s, decode within rounding), prefill tok/s = prompt tokens / time to first token, decode tok/s = (answer tokens - 1) / decode seconds, each needle hit against the answer text, no cached tokens.

## The 64K probe log

- Before the real start the bench starts the server once with a 65,536-token limit to read the free memory on each card after weights and prefiller, and sends one short request to count tokens per filler line. It is not a rung.
- Its one request: 9,836-token prompt, 16 answer tokens (stopped by the length limit), 60.4 tok/s by the server's log. Server-side figure over 16 tokens; not comparable with the rungs' client-side figures.
- Free after prefiller in that start: [26102] MiB; tokens per filler line: 52.945. File `results/tp4_maxctx_1058/run_262k_1m_2m/tp4_fp8k_fp4v_probe64k.log`.

## On screen (fixed sentences)

- all_on_cards: All KV allocated on the four V100 cards (kv_mode=dense in the server log; the pool on the cards is the full size of FP8 keys and FP4 values for 8,323,072 tokens).
- pool_full_size: FP8 keys and FP4 values for 8,323,072 tokens come to 95.25 GiB; 95.42 GiB is allocated on the four cards.
- bars_note: Bars fill in the order the server logs the stages; the animation is not timed to it.
- dense_means: Dense here means every token's keys and values are kept, and every new token reads all of them.
- split: One context is split across the four cards. Each card holds 2 of the 8 KV slots, 32 of the 128 experts and a quarter of the vocabulary, as the server log lists them.
- pool: KV pool allocated at start-up: 130,048 pages = 8,323,072 tokens, FP8 keys, FP4 values. 24,428 MiB on each card, 95.42 GiB in all (11.46 GiB per 1M tokens).
- pool_vs_run: The pool is sized for 8,323,072 tokens. The longest prompt run so far is 2,099,185 tokens, 25.2 % of it.
- p2p: Card-to-card copy check at start-up: PASS, 12 of 12 directed pairs byte-exact.
- falls: Both rates fall as the context fills. Decode: 36.69 to 16.41 to 9.41 tok/s (-74.4 % from 262K to 2M). Prefill: 2,132 to 986 to 570 tok/s (-73.2 %).
- ttft: Time to the first answer token at 2M: 61.4 minutes (3,681 s). At 262K: 2.1 minutes.
- limits: One run. One request per length.
- limits: Decode is timed over a 76-token answer: 75 tokens after the first, divided by the time from the first token to the last.
- limits: Prefill tok/s is prompt tokens divided by the time to the first answer token, so it includes sending and rendering the prompt.
- limits: Build: atlas-ingine main, commit 2528f73, with a locally built sm_70 four-card (TP4) binary, sha256 1e4e1d043f87.
- limits: Internal check only: no outside reproduction and no second run.
- script_provenance: As set by the bench script; the copy on disk is dated after this run, and the run did not record its request settings.
- from_script.needles: Three planted code words per length (at 10 %, 50 % and 90 % of the prompt); a hit is the exact code word in the answer.
- from_script.sampling: Sampling: temperature 0, thinking off, at most 96 answer tokens.
- from_script.filler: The prompt is one telemetry sentence repeated with a running line number, plus the three code words.
- run_files_show: This run's files show: every answer is 76 tokens, finished by stop, with no reasoning text, and each hit is the exact code in the answer.
- checked: Three planted code words found at every length run (exact match in the answer).
- checked: Card-to-card copy check at start-up: PASS, 12 of 12 directed pairs byte-exact.
- checked: Every figure in the result file agrees with the server's own log line for that request.
- checked: File hashes equal the run folder's result.sha256.
- checked: Memory in use on each card moved by at most 2 MiB between start-up and the end of each length (nvidia-smi).
- not_shown_short: Host RAM or swap during the run: not logged.
- not_shown_short: Any prompt longer than 2,099,185 tokens; the pool is sized for 8,323,072.
- not_shown_short: Decode over a long answer: every answer is 76 tokens.
- not_shown_short: A second run, or more than three questions per length.
- footer: Source: tp4_maxctx_results.json and the server logs beside it (results/tp4_maxctx_1058), result sha256 035ec2a91420 · nothing was re-measured for this video
- reference (end card only): For reference, a different run: one Tesla V100 with every token's KV on the card in Q4_0, 17.13 tok/s decode at 1,048,576 tokens. Different KV format, card count and run. (README_AGENTS.md line 443, quote-checked)

## What the files do not show

- Host memory. The bench records GPU memory from nvidia-smi and the server's own free-memory lines; it does not record host RAM or swap (host-memory code present in the bench: False), although its docstring lists host RSS.
- Whether any KV page left the cards during a rung. The files show the pool was allocated on the four cards at start-up and that memory in use per card moved by at most 2 MiB between start-up and the end of each rung. They contain no counter of page moves.
- Any prompt longer than 2,099,185 tokens. The server started with a pool for 8,323,072; the longest prompt in these files is 25.2 % of that.
- A second run, a second seed, or more than three questions per length.
- Decode speed over a long answer: every answer is 76 tokens.
- The answers of any other engine or configuration. Nothing else was run in this benchmark.
- Why the rates fall by the amounts they do. No profile or per-card timing is in the files.
- A finish time: the result file has no finished_utc field

## Unsure

- 'Pure HBM2', 'zero CPU offload' and any statement about host RAM are not on screen: host memory was not logged. On screen: 'All KV allocated on the four V100 cards (kv_mode=dense in the server log; the pool on the cards is the full size of FP8 keys and FP4 values for 8,323,072 tokens).' Support, all from this run's files: the server line (kv_mode=dense, max_model_len and dense_max_ctx equal to the pool), the per-card free memory before and after the pool, and the pool-size arithmetic. Not shown by any file: what the host held during a rung.
- NOT FROM THIS RUN'S FILES, the launch flags: They are read from start_server() in the bench script on disk (sha256 c95c0e07bbd1, last written 2026-11-29 08:57 local time), which was edited after this run began (2026-11-29T15:26:04Z, which is 07:26 local time). The result file and the log do not record the command line. The flags in that script are --engine --model-dir --host --port --max-batch --max-ctx --prefill-chunk --dense-fp8 --kv-fp8 --no-vision --kv-fp4v. They are not on screen and nothing in the table rests on them.
- Three on-screen statements are from the bench script on disk, dated after the run (sha256 c95c0e07bbd1): the sampling settings, the needle depths and the filler description. They carry the provenance line on screen, with what this run's files do show beside it. The temperature and the needle depths are not recorded in the result file or the log. The two rate formulas do not depend on the script: the build re-derives both rates from the result's own token counts and times.
- The 12,288 bytes per token is part record, part nominal: 16,384 bytes per token for FP8 keys and values is from a run record (see the pool section); the even key/value split and the half-width FP4 values are the format's nominal sizes, not read from a file.
- The log's 'Q=[0..6)' range per rank: the log does not say what Q indexes, so the video prints the KV, expert and vocabulary ranges in words and leaves Q out.
- '2 of the 8 KV slots' and '32 of the 128 experts' are read off the four ranks' ranges (KV [0..8), experts [0..128)); the log does not print the totals as such.
- The first 586 MiB of each card is not free before weights load (32,768 total against 32,182 free in the log). The video labels it 'not free at start'; the files do not say what holds it.
- The result JSON has no 'only_arms', 'only_rungs' or 'finished_utc' keys, which the script on disk writes: further sign that the script was edited after this run.
- The server log prints 'default sampling: temperature 1'; that is the server default. The bench's request sets temperature 0, and the video states the request's setting.
- The start-up log carries an NCCL warning that GDRCopy is not available (present: False). Not on screen; its effect on speed is not measured.
- Whether commit 2528f73 plus the local build flags equals a released binary: the result gives the commit and the binary's sha256, not the build command.
