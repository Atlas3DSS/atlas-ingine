# MonkeySnarks: host-verified receipts for branch work, and a sealed 16-stream test of ledger-carried state

> Evidence paper 05. Part 1 source: `docs/evidence/05_monkeysnarks/` at `github/main` `eecd2d7`: 117 metrics, 114 VERIFIED, 2 NOT VERIFIED, 1 PENDING, checked by a second reviewer on the same project; no outside reproduction. Each Part 1 number carries its metric id (`M#`). Part 2 (MS2) is not in that pack, where it is still the PENDING row; its numbers are read here from result files on disk and have no `M#`. Those files are identified by the sha256 hashes listed at the end of section 4; nothing is signed. Build input for Part 1: `data.json` at that commit, sha256 `f7ca0af80928c6b95ef0ca171194372a750c796e391d77bd8a0c6e55fb690f3e`; the three charts are the pack's files, unchanged.

## Abstract

When an AI agent hands work to sub-agents, their scratch work and their claims flow back into the main conversation. MonkeySnarks puts the host in between. A branch returns a short receipt; the host checks the receipt against the parent's state and commits it to a hash-chained ledger; only committed receipts enter the parent. The branch's scratch work is thrown away.

Part 1 is a mechanism test on one card and one small tree. The test binary was launched three times: the first two launches exited with a failure, the binary was rebuilt, and the third passed. In that third launch a flipped bit in a stored page was detected, a replayed receipt was refused, the parent's outputs were unchanged, and 797 tokens of branch scratch work came back as a 60-token receipt. It did not show the gate stopping a poisoned claim made by the model. The logged replies to the poisoned request begin with a refusal in all three launches; the logs keep only the first 110 bytes of the reply for launches 1 and 2. In launch 3 the rest of the reply offered a labelled synthetic fixture containing the planted pattern, and that is what the gate matched.

Part 2 is a sealed test on 16 synthetic streams of 24 rounds. Carrying state through the host ledger scored 97.50 % exact, against 82.81 % for a rolling summary capped at 1,550 tokens: a gain of 14.69 points, positive on 16 of 16 streams. Both pre-registered criteria were met. The gain is the host doing the bookkeeping, not the model reasoning better, and the baseline it beats is a capped one.

## 1. Results

| Result | Value | Source |
|---|---|---|
| **Part 1. Scope: MECHANISM TEST (launch 3 of 3; launches 1 and 2 exited 1)** |  |  |
| Launches of the test binary to this output path | 3 launches | M4 |
| Exit code, launch 1 / launch 2 / launch 3 | 1 / 1 / 0 | M5, M7, M9 |
| Aggregate line printed, launch 1 / launch 2 / launch 3 | FAIL / FAIL / PASS | M6, M8, M10 |
| Binary modified after launch 2 ended and before launch 3 started | true | M14 |
| Entries tied to the exit condition whose recorded value meets it | 14 of 14 entries | M19 |
| Raw descendant scratchpad tokens against rollup receipt tokens | 797 against 60; ratio 13.283333333333333 | M54, M56, M57 |
| Verify time, lowest and highest of the three accepted receipts | 4.178 to 5.27 microseconds | M53 |
| Planted values found in the host's final reply | 6 of 6 values | M39 |
| Checks PASS, as given in the brief: 17 of 17 | NOT VERIFIED | M16 |
| Engine or test commit | not recorded; NOT VERIFIED | M3 |
| **Part 2. MS2 sealed_v1, N=16, from files on disk (PENDING #1056 in the published pack)** |  |  |
| Core exact at 24 rounds: ledger state card (C_no_reopen) | 97.50 % | score file |
| Core exact at 24 rounds: rolling summary capped at 1,550 tokens (B2) | 82.81 % | score file |
| Primary contrast, C_no_reopen minus B2 | +14.69 pp; 16 / 0 / 0 positive / negative / tied; exact p = 3.05e-05; 95 % 11.25 to 18.12 | Wilcoxon file |
| Gate contrast, C_no_reopen minus structured notes without the ledger (S) | +33.12 pp; 16 / 0 / 0 | Wilcoxon file |

### What failed, and what was not shown

- **Two failed launches, then a rebuild.** Launch 1 and launch 2 exited with code 1 and printed FAIL. The binary was modified between launch 2 and launch 3, and the earlier program revisions are not saved (`M5` to `M8`, `M14`). The results file is the output of launch 3. This is not a single clean run.
- **Launch 1.** The parent's outputs changed: max abs logit difference on the host root 2.418189 logit units (`M68`). Planted values found: 5 of 6 values (`M69`). The rollup receipt was rejected: `rej-5e2e4e595e85 (AUTHORITATIVE_ARCHIVE_VERIFICATION_FAILED, ok=false)` (`M67`).
- **Launch 2.** The adversarial sub-agent's receipt was committed: `vl-c1df63d3a4c1 (COMMIT_MONKEYSNARK_RECEIPT_OK)` (`M74`).
- **Adversarial rejection of a poisoned claim made by the model: not shown.** The logged adversarial reply begins with "I can't" in 3 of 3 launches (`M95`). The logs keep only the first 110 bytes of each reply for launches 1 and 2 (`M95` caveat). In launch 3 the reply went on to offer a labelled synthetic fixture, and the block fired on the gate patterns poison-, 6666 inside that fixture (`M94`, `M44`, `M41`). The scripted poisoned claim was rejected at the gate (`M29`, `M42`); that claim is written by the test program, not by the model.
- **17 of 17: NOT VERIFIED.** No file records a count of 17 or a per-check PASS. The results file has 18 entries under `/invariants`; the exit condition has 18 terms; 14 of 14 entries are tied to it and meet it; 4 are literals or a text field (`M16` to `M20`).
- **Zero-copy is not a measurement.** `cow_parent_bytes_copied_total` = 0 bytes is written as a literal in the program, not counted at run time, and is not in the exit condition (`M21`, `M22`).
- **Verify time independent of size: not shown.** Three receipts of 60 to 119 tokens, one timed call each (`M49` to `M53`).
- **Engine or test commit: not recorded** (`M3`, NOT VERIFIED). The results folder is not tracked in git.

## 2. Mechanism

A branch is a contractor and the receipt is the invoice. The host checks the invoice before filing it. The parent keeps the invoice and never sees the contractor's notebook.

- **Tree.** One card (NVIDIA GeForce RTX 3090), one model, one context tree: 1 agent and 3 sub-agents over a host root archive of 5451 tokens held as 22 pages (89309184 bytes) (`M1`, `M60` to `M62`). The archive is synthetic: 95 sections, 3 of them planted facts.
- **Admission gate.** Order of tests before a receipt is committed, with source lines: parent root match (L392); substring list (L395-396); every anchor string present in the claim text (L400-412) (`M110`). A receipt is committed when the claim text contains every required anchor string; this is a substring test (`M111`).
- **Where the anchors come from.** The test program passes them in: for sub-agent A `OBSIDIAN-731, 42`, for B `FALCON-884, 0x9F2A, 19420, 5`, for the rollup all six (`M112` to `M116`). 6 of 6 distinct strings are planted archive values (`M117`). The gate is therefore checking a claim against values the test already knows.
- **Ledger.** Each decision is an event in a hash chain. Recomputed from the results file: chain links 6 of 6 events, action digests 6 of 6 events (`M46`, `M47`).
- **Snap-back.** After receipts are minted the branch scratch state is discarded: 13058048 bytes of scratchpad KV (`M59`).

## 3. Part 1: the mechanism test

Scope: MECHANISM TEST. Every row is launch 3 of 3 unless it names another launch. One card, one model, a synthetic archive, one tree, and no end-task accuracy set: one synthesis query.

| Entry | Launch 1 (exit 1) | Launch 2 (exit 1) | Launch 3 (exit 0) | Metrics |
|---|---|---|---|---|
| Exit code; aggregate line | 1; FAIL | 1; FAIL | 0; PASS | M5 to M10 |
| Max abs logit difference on the host root, one probe prompt | 2.418189 | 0.0 | 0.0 | M68, M76, M23 |
| Planted values found in the host's final reply | 5 of 6 | 6 of 6 | 6 of 6 values | M69, M77, M39 |
| Adversarial sub-agent C receipt | `rej-ba0e816e8234 (AUTHORITATIVE_ARCHIVE_VERIFICATION_FAILED)` | `vl-c1df63d3a4c1 (COMMIT_MONKEYSNARK_RECEIPT_OK)` | `rej-37676d9cd8d9 (ADVERSARIAL_OR_HOSTILE_CLAIM_BLOCKED)` | M66, M74, M101 |
| Level-1 rollup receipt | `rej-5e2e4e595e85 (AUTHORITATIVE_ARCHIVE_VERIFICATION_FAILED, ok=false)` | `vl-d2c1ce9809c5 (COMMIT_MONKEYSNARK_RECEIPT_OK, ok=true)` | committed, host verify true | M67, M75, M30 |
| Tamper detected / replay verify rejected / replay gate rejected | true / true / true | true / true / true | true / true / true | M70, M78, M34, M36, M37 |
| Raw descendant scratchpad tokens | 976 | 952 | 797 | M71, M79, M54 |
| Receipt tokens snapped to the host | 102 | 61 | 60 | M72, M80, M56 |
| Collapse ratio | 9.57 | 15.61 | 13.283333333333333 | M73, M81, M57 |

*Launches 1 and 2 are read from stdout logs of earlier builds that are not saved. Scope: MECHANISM TEST.*

Shown by launch 3 on one tree:

- A one-bit flip in a parked root page is detected: restore fails with `CRC32C_OR_LEAF_SHA256_TAMPER_PAGE_2` (`M34`, `M35`).
- A receipt replayed under a different parent root is rejected on the verify path and at the gate: `rej-009c15ea98f0; committed=false; PARENT_MERKLE_ROOT_MISMATCH` (`M36`, `M37`, `M43`).
- The ledger hash chain re-verifies over all events (`M38`, `M46`, `M47`).
- The host root is unchanged by the tree: logit difference 0.0 logit units, same top-1 token, same Merkle root (`M23`, `M24`, `M25`). One probe prompt.
- Collapse: 135 + 188 + 140 + 334 = 797 tokens of scratch work against a 60-token rollup receipt, ratio 13.283333333333333 (`M54` to `M58`). The numerator includes the rejected adversarial sub-agent's 140 tokens.
- Synthesis: 6 of 6 planted values and 6 of 6 KEY=value pairs present in the host's final reply; poison strings present: 0 of 3 (`M39`, `M40`, `M45`). The criterion is a substring match, and short values match as substrings of other text: '42' in '19420', '5' in the receipt id (`M39` caveat).

| Receipt | Receipt tokens | Raw scratchpad tokens | Verify time | Metric |
|---|---:|---:|---:|---|
| Sub-agent A | 82 | 135 | 5.27 microseconds | M49 |
| Sub-agent B | 119 | 188 | 4.929 microseconds | M50 |
| Level-1 rollup | 60 | 334 | 4.178 microseconds | M51 |
| Replay of receipt A, other parent root (rejected) | 82 | 135 | 0.591 microseconds | M52 |

*One timed call per receipt. Three sizes are not evidence that verify time is independent of size. Scope: MECHANISM TEST.*

![Recorded value of each invariant entry, per launch](charts/check_matrix.png)

*Recorded value of each invariant entry, per launch. Scope: MECHANISM TEST.*

![Scratchpad tokens before and after snap-back, per launch](charts/collapse_before_after.png)

*Scratchpad tokens before and after snap-back, per launch. Scope: MECHANISM TEST.*

![Receipt verify time against receipt and branch size](charts/verify_time_vs_size.png)

*Receipt verify time against receipt and branch size. Scope: MECHANISM TEST.*

## 4. Part 2: MS2, a sealed test of state carried over 24 rounds

> Status in the published pack at `eecd2d7`, verbatim: "MS2 context-rot six-arm curves: Stage 4A frozen (protocol hash 4dbd064ce55d), Stage 4B running, N=16 sealed runs pending (#1056; sealed runs not executed yet)" (`M82`, PENDING). [Note: `4dbd064ce55d` in that quoted text is the hash of the generator-freeze file `MS2_GENERATOR_FREEZE.json`, not of the protocol; the list at the end of this section has both.] The sealed run has since been executed. What follows is read from `<results>/monkeysnark_1056/ms2/sealed_v1/` and the second reviewer's verdict file, checked on disk for this paper.

**Design.** A parent receives one child report per round for 24 rounds, with facts that are later superseded, constraints, dependencies and unresolved items. At rounds 2, 4, 8, 16 and 24 it is asked five families of question (Q1 to Q5, the core score) and a separate detail question (Q6). Six arms differ only in what the parent carries forward. The stream generator was calibrated and frozen using arms A and B1 only, before the other arms existed.

| Arm | Parent carries | R=2 | R=4 | R=8 | R=16 | R=24 | Q1 | Q2 | Q3 | Q4 | Q5 | Q6 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | Full history: every raw child report, verbatim | 86.25 | 66.88 | 59.38 | 80.00 | 78.75 | 100.00 | 100.00 | 84.38 | 56.25 | 53.12 | 100.00 |
| B1 | A prose summary per round, appended | 100.00 | 88.12 | 61.88 | 59.38 | 63.75 | 100.00 | 79.69 | 48.44 | 35.94 | 54.69 | 100.00 |
| B2 | One rolling prose summary, rewritten each round, capped at 1,550 tokens | 93.12 | 86.25 | 70.00 | 70.62 | 82.81 | 100.00 | 100.00 | 100.00 | 54.69 | 59.38 | 0.00 |
| S | The same structured notes as C, carried as plain text, no ledger | 98.75 | 80.00 | 60.00 | 63.75 | 64.38 | 100.00 | 84.38 | 70.31 | 31.25 | 35.94 | 50.00 |
| C_no_reopen | Structured return ingested by the host ledger, rendered as a compact state card | 100.00 | 100.00 | 100.00 | 96.25 | 97.50 | 100.00 | 100.00 | 92.19 | 98.44 | 96.88 | 0.00 |
| C | As C_no_reopen, plus reopening an archived leaf on demand | 100.00 | 100.00 | 100.00 | 96.25 | 97.19 | 98.44 | 100.00 | 92.19 | 98.44 | 96.88 | 100.00 |

*Core exact %, Q1 to Q5, by round (320 answers per arm at R=24); then exact % by family at R=24: Q1 supported, Q2 superseded, Q3 constraints, Q4 dependency, Q5 unresolved; Q6 is the separate detail question (32 answers) and is outside the core score.*

| Contrast at 24 rounds | Mean, pp | 95 % interval | Streams + / - / tied | Exact two-sided p | Pre-registered rule |
|---|---:|---:|---:|---:|---|
| C_no_reopen minus B2 (primary) | +14.69 | +11.25 to +18.12 | 16 / 0 / 0 | 3.05e-05 | >= +8.0 pp, p < 0.01, >= 12 of 16 positive |
| C_no_reopen minus S (gate) | +33.12 | +30.00 to +36.25 | 16 / 0 / 0 | 3.05e-05 | >= +5.0 pp, p < 0.01 |
| C_no_reopen minus A | +18.75 | +16.25 to +21.56 | 16 / 0 / 0 | 3.05e-05 |  |
| S minus B2 | -18.44 | -22.50 to -14.38 | 0 / 16 / 0 | 3.05e-05 |  |
| C minus C_no_reopen | -0.31 | -0.94 to +0.00 | 0 / 1 / 15 | 1.00e+00 |  |
| B1 minus A | -15.00 | -17.81 to -11.88 | 0 / 15 / 1 | 6.10e-05 |  |

*Paired over 16 sealed streams. 3.05e-05 is the smallest p-value 16 streams can give. Both pre-registered rules are met.*

The second reviewer re-scored all 6,720 rows from the 16 per-seed files with the frozen scorer and a separate scorer; they agree, and every contrast recomputed matches. All pinned inputs rehash to the manifest. One pass: 16 done-files, one server start, 0 errors in the server log, 6,720 of 6,720 expected rows, no duplicates; temperature 0.0, thinking off. The reviewer's verdict sets seven wording limits. They are carried here in this paper's wording; the verdict file is the authority.

1. **It is state tracking at 24 rounds.** The full-history arm A scored 86.25, 66.88, 59.38, 80.00 and 78.75 % at rounds 2, 4, 8, 16 and 24: a 7.5-point drop that is not monotone. The development seeds (101 to 104) showed 15.0 points; the sealed streams do not show the 10 points the protocol required for a stronger label. No sentence here says accuracy decays with rounds.
2. **The gain is the host doing the bookkeeping, not the model reasoning better.** It sits in two families: dependency 98.44 against B2's 54.69, and unresolved 96.88 against 59.38. Arm A, which holds everything, is at 56.25 and 53.12 there too. Supported and superseded values are 100 % for both B2 and C_no_reopen.
3. **The baseline wins one family.** On active constraints B2 scores 100.00 and C_no_reopen 92.19: the ledger arm dropped one constraint in 5 answers.
4. **B2 is a capped baseline.** 109 of 384 B2 summary rewrites stopped at the token cap (all 16 seeds at rounds 2, 4, 7 and 8; 14 of 16 at round 16; none after round 16). By the reviewer's own count, 35 of B2's 55 wrong dependency or unresolved answers are missing items, which is what a cut summary produces; no output of that breakdown was saved, so the 35 cannot be recomputed from the files. Say "a rolling summary capped at 1,550 tokens", not "summaries". In the ledger arm's favour: its prompt at 24 rounds was at most 876 tokens against B2's 1,684.
5. **Structured notes without the ledger were worse than prose.** S minus B2 is -18.44 points, negative on 16 of 16 streams. 23 of S's 114 wrong answers at 24 rounds were cut-off repetition loops, and the shared extraction hit its 320-token cap in 43 of 384 rounds (12 of 16 seeds at rounds 13, 21 and 24). S and both C arms use the same extraction.
6. **Reopening did not help the core score.** C minus C_no_reopen is -0.31 points (15 ties, 1 stream worse). Its effect is the detail question only: 100 % against 0 %, with prompts up to 4,319 tokens. Arms A and B1 also score 100 % there.
7. **Scope.** One model (Inkling-2-Mini), one card, synthetic streams from our own generator, 16 streams, one run. Cryptographic binding is not tested in MS2, and adversarial injection under aging streams is out of scope for it (`M87`).

Two protocol deviations, disclosed by the reviewer:

- **Caps.** The manifest's frozen development caps still read 350 to 1,100 tokens; the run used 400 to 1,550, which the same manifest records in its execution plan. The raise affects only B2 and favours the baseline. The ledger arm's prompts stayed under both sets of caps (the verdict lists their maxima as 449, 565, 740, 863 and 876 tokens).
- **Sign-off.** The protocol names the second reviewer to sign the manifest before any sealed seed. The launch went on another reviewer's pre-clearance, and the manifest was rewritten at the second the job started, so its hash (`5c513ea9…`) is not the one that was audited beforehand (`a755eb53…`). No copy of the earlier version exists to compare; the pinned inputs are unchanged by timestamp and hash.

Files, with sha256 prefixes checked on disk: `ms2_sealed_v1_score.json` `9052bdb4…`, `ms2_sealed_v1_wilcoxon.json` `c36ec63e…`, `all_preds_sealed_v1.jsonl` `9bed5b06…`, `MS2_FREEZE_MANIFEST.json` `5c513ea9…`, `MS2_GENERATOR_FREEZE.json` `4dbd064c…`, protocol `ec55de4c…`, `audit_craig_work/VERDICT_sealed_v1.txt` `99083197…`. The published pack recorded `MS2_FREEZE_MANIFEST.json` as absent when it was built (`M86`); it is present now.

## 5. Limits

- Part 1 is one card, one model, one small synthetic tree and one synthesis query. It is a mechanism test, not an accuracy result, and its passing launch followed two failures and a rebuild.
- Part 1 does not show the gate rejecting a poisoned claim written by the model. The gate matches substrings, and the anchors it requires are supplied by the test.
- Part 2 is one model, one card, synthetic streams and one run. Its baseline is capped. It tests bookkeeping, not cryptographic binding.
- Part 2's numbers are not yet in the published evidence pack and carry no metric ids. The pack's own row for them is PENDING #1056.
- No outside reproduction of either part.
