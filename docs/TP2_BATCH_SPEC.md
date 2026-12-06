# TP2 batched speculative decoding (DSpark `TpBatchDrafter`)

Continuous-batching speculative decoding for the TP2 engine (`INGINE_TP_SIZE=2`), ported onto
`main` after the expert-tensor-parallel (#17) and dashboard (#25) merges.

## Enabling it

```
ingine-serve --engine --model-dir <ckpt> --max-batch 4 --spec \
             --max-ctx 262144 --max-kv-tokens 1048576 --kv-fp8 --draft-ctx 8192
```

| knob | meaning | default |
| --- | --- | --- |
| `--spec` with `--max-batch > 1` | batched DSpark speculation | off |
| `--draft-ctx` | global-layer E4M3 ring slots per stream (0 = 65536) | 16384 |
| `--spec-max-m` | max verify width per slot (2..4) | 4 |
| `--spec-shortlist` | ranked shortlist rows of the shared drafter head | 32768 |
| `--spec-threshold` | verify the leading drafts above this probability (0 = all) | 0.8 |

The engine constructs a `TpBatchDrafter` on rank 0 (peer-accessible sharded/blocked LM head, no
duplicated `full_unembed`), captures draft/commit graphs for `S = 1..4` active slots, and runs a
multi-row-per-slot target verify (up to `max_batch * spec_max_m` rows) with per-slot rollback.

## Limits

* **`--max-batch` <= 4 with batched `--spec`.** `TpBatchDrafter` keeps per-slot context state, KV
  rings and captured graphs for exactly `kMaxBatchSlots = 4` slots (the 4x256K fit on 2x16 GB V100s
  was measured with that shape). A larger batch is refused at startup with this message. For 8
  concurrent streams, either run without `--spec` (plain batched decode) or use two 4-stream servers.
* `--spec-max-m` is limited to 2..4: verify width `S * m` <= 16 keeps the projection GEMV on the
  shared-weight path (`gemv` M = 9..16) and the drafter's shortlist head at `7 * S` <= 28 rows.
* Batched `--spec` requires TP2 and CUDA peer access: the verify step's distributed greedy argmax
  (`p2p_argmax2`) exchanges results over the P2P rings, so the P2P probe must pass and
  `INGINE_TP_P2P_AR` must not be 0 (the generator refuses to start otherwise).

## Token-id parity checks

`ingine-gen-ids` has a `--compare <reference.jsonl>` mode that compares every item's greedy continuation
against a reference run of the same tool and prints the first differing token per item (exit code 1 on any
mismatch). Two checks cover the review findings:

```
# spec must be lossless at every concurrency (reference: plain decode at the same concurrency)
ingine-gen-ids --model-dir M --max-batch 8 --tokens 64 < prompts.jsonl > plain.jsonl
ingine-gen-ids --model-dir M --max-batch 8 --tokens 64 --spec --compare plain.jsonl < prompts.jsonl

# plain decode must be batch-size invariant (reference: concurrency 1)
ingine-gen-ids --model-dir M --max-batch 8 --tokens 64 --concurrency 1 < prompts.jsonl > c1.jsonl
ingine-gen-ids --model-dir M --max-batch 8 --tokens 64 --concurrency 8 --compare c1.jsonl < prompts.jsonl
```

Numerics note: two TP2-branch optimizations are **off by default** so the default decode path keeps main's
numerics until they are re-qualified on 2x V100:
`INGINE_TP_P2P_ARGMAX=1` re-enables the peer-exchange greedy argmax (main uses the gathered logits +
`head::argmax`), and the GGUF decode-width MoE kernel (`moe_decode_v70`) is limited to T <= 8 rows, so
verify widths of 9..16 rows go through `wgemm` exactly as on main.

## Known verification state

Verified on hardware: 4x256K DSpark benchmark and kernel parity suites on 2x V100-16GB (see the
campaign notes for the original numbers).

Still to be re-verified after the rebase onto `45b531f` (needs 2x V100, `INGINE_TP_ETP=ON`):
`tp_batch_drafter`, `batch_spec_kernels`, `batch_spec_parity`, and an end-to-end
`ingine-serve --max-batch 4 --spec` run (graph capture, prefix-cache slot snapshots, greedy parity
with plain decode, acceptance and throughput).
