# Hash-Chained Branch Rollups, Blind-Eye Verification, and External Audit Boundaries

Long-running language-model agents fail in two recurring ways: raw subagent scratchpads bloat the parent context window with unchecked guesses (**context rot**), and unverified retries silently overwrite working state or replay stale assumptions after a fault (**retry regression**). This document describes a three-layer architecture that isolates speculative branch execution inside a local runtime, enforces monotonic commit-or-keep updates, and exposes an optional zero-knowledge audit boundary for external verifiers.

---

## 1. Overview

The design separates cheap local integrity checks inside the execution loop from cryptographic zero-knowledge proofs at external disclosure boundaries:

1. **Hash-chained branch rollups (local host runtime):** Instead of appending raw subagent reasoning traces into the parent context, the host forks child branches off a Merkle-committed parent snapshot. Each branch runs in isolation and returns a compact receipt bound by cryptographic hashes (`parentRoot`, `childRoot`, `delta_sha256`, `receiptHash`) to an out-of-process deterministic verifier. Failed, tampered, or replayed branches are discarded before the parent reads them; passing branches advance parent state using only the compact receipt while raw traces move to cold storage for on-demand reopening.
2. **Isolated blind-eye evaluation and monotonic rollback (local host runtime):** When a verifier flags a fault or conditions change, parallel candidate branches evaluate from the same frozen checkpoint `t*` with zero inter-branch communication so siblings cannot distract one another. The stale proof identifier is appended to an immutable tombstone set (`killedProofIds`), retry escalation stays within a fixed token budget `B`, and a new candidate commits only if every hard invariant holds and the objective strictly improves. Otherwise the host keeps the last verified state and never resurrects a tombstoned proof.
3. **External zero-knowledge audit boundary (optional disclosure layer):** Runtime branch rollups and tombstones are **not** zero-knowledge proofs; they are microsecond (`4.18–5.27 µs`) deterministic hash checks written to a local SQLite ledger. Zero-knowledge enters only at an external boundary, where a Circom `2.1.6` circuit (`VerifiedLedgerPolicyV2(64)`) reads a deterministic 64-bit witness from that SQLite ledger and emits a BN254 Groth16 proof. An outside verifier confirms mandatory invariants held and forbidden actions stayed zero without viewing private prompts, traces, or local policy bits (`bits 32..63`).

This two-stage split applies to any workflow with verifiable state transitions—sandboxed coding, automated lab analysis, compliance auditing, or simulation planning—keeping inner-loop checks at microsecond hash cost and reserving cryptographic proving for external boundaries.

---

## 2. End-to-End Architecture

```mermaid
flowchart LR
    P["Frozen Parent State / KV Merkle Root (t*)"] --> F1["Isolated Branch 1"]
    P --> F2["Isolated Branch 2"]
    P --> F3["Failing / Adversarial Branch"]
    F1 --> V["Deterministic Host Verifier (Invariants + Score + CRC32C/SHA-256)"]
    F2 --> V
    F3 --> V
    V -->|"Fail / Tamper / Replay"| D["Discard Scratchpad KV + Tombstone killedProofIds (Parent Unchanged)"]
    V -->|"Pass Invariants + Strict Gain + Fresh ID"| C["Monotonic Commit-or-Keep -> Compact Receipt -> SQLite Ledger"]
    C -->|"Cold Storage"| CS["Raw Branch Evidence (On-Demand REOPEN)"]
    C -->|"Optional External Audit"| W["SQLite -> 64-bit Witness Extractor (zk_prover_bridge.js)"]
    W --> ZK["Circom 2.1.6 VerifiedLedgerPolicyV2(64) -> BN254 Groth16 Proof"]
    ZK --> EXT["External / On-Chain Verifier (No Private Trace or Bits 32..63 Exposure)"]
```

### Layer Comparison and Trust Boundaries

| Layer | Primitive | Zero-Knowledge? | Measured Check Cost | Failure Modes Addressed | Supporting Proof Scripts | Artifact Pointer |
|---|---|---|---|---|---|---|
| **Layer 1A: Hash-Chained Branch Rollup** | Merkle KV root + SHA-256 chain + CRC32C page check | **No** (local host integrity and compactness only) | `4.18–5.27 µs` verify; `0.591 µs` replay reject *(3-receipt test)* | Context bloat, silent parent mutation, cross-root replay, 1-bit parked KV corruption | [`formal_lean4/monkeysnarks_rollup/`](https://github.com/Atlas3DSS/monkey-musings/blob/main/formal_lean4/monkeysnarks_rollup/) | [`atlas-ingine/docs/evidence/05_monkeysnarks/`](evidence/05_monkeysnarks/) |
| **Layer 1B: Blind-Eye Evaluation & Monotonic Rollback** | Frozen checkpoint `t*` + isolated slices + `killedProofIds` tombstone + `<= B`-token escalation | **No** (state noninterference and monotonic commit-or-keep) | Host state-machine transition + deterministic checker | Sibling contamination, stale proof resurrection, retry regression, unbounded retries | [`formal_lean4/verified_ledger_zk/`](https://github.com/Atlas3DSS/monkey-musings/blob/main/formal_lean4/verified_ledger_zk/) (`BlindEyes.lean`, `SnarkKill.lean`) | [`formal_lean4/verified_ledger_zk/VerifiedLedgerZK/SnarkKill.lean`](https://github.com/Atlas3DSS/monkey-musings/blob/main/formal_lean4/verified_ledger_zk/VerifiedLedgerZK/SnarkKill.lean) |
| **Layer 2: External Groth16 Audit Bridge** | BN254 Groth16 over Circom `2.1.6` R1CS (`VerifiedLedgerPolicyV2(64)`) + Solidity `0.8.24` | **Yes** (hides raw ledger rows, prompts, traces, and `bits 32..63`) | Constant-size Groth16 proof (`zk_compliance_proof.json`) | Third-party compliance checks without exposing proprietary inputs or local rules | [`formal_lean4/ledger_constitution/`](https://github.com/Atlas3DSS/monkey-musings/blob/main/formal_lean4/ledger_constitution/) | [`papers/ledger_constitution/`](https://github.com/Atlas3DSS/monkey-musings/tree/main/papers/ledger_constitution/), [`zk_identity_and_voting/v2/`](https://github.com/Atlas3DSS/monkey-musings/tree/main/zk_identity_and_voting/v2/) |

*Terminology note:* The runtime branch isolation protocol here is separate from the offline C++20 adversarial parameter sweeps in `papers/effective_governance/` (`thucydides_trap_10b/`, `human_ecology_floor_10b/`, `deep_time_singleton_vs_fractal_10b/`), which are stress-test simulations rather than runtime branch verifiers.

---

## 3. Abstract State-Machine Contracts

Supporting Lean `4.36.0` scripts under `formal_lean4/` check the abstract state-machine invariants below with standard core axioms and can be replayed via `./formal_lean4/verify_all_lean4.sh`.

### A. Hash-Chained Branch Rollup (`MonkeysnarksRollup`)

Source: [`Model.lean`](https://github.com/Atlas3DSS/monkey-musings/blob/main/formal_lean4/monkeysnarks_rollup/MonkeysnarksRollup/Model.lean), [`Invariants.lean`](https://github.com/Atlas3DSS/monkey-musings/blob/main/formal_lean4/monkeysnarks_rollup/MonkeysnarksRollup/Invariants.lean), [`TraceReplay.lean`](https://github.com/Atlas3DSS/monkey-musings/blob/main/formal_lean4/monkeysnarks_rollup/TraceReplay.lean).

- **State structures:** `StepSpec { stepId, dependsOn, requiredInvariants, maxRetries, maxBranches }` inside `PlanDAG`; `VerificationReceipt { stepId, branchId, parentRoot, codeHash, receiptHash, diagnosticsHash, passed, passedInvariants, scoreMicro }`; `CommittedArtifact`; `BranchOverlay`; and `LedgerState { plan, head, merkleRoot, budgets, activeBranches, coldStore }`.
- **Transitions:**
  1. `beginStep (sid)` requires every dependency in `dependsOn` to hold a committed artifact (`beginStep_requires_committed_deps`).
  2. `forkBranch (sid, bid, attemptIdx, parentRoot)` opens a branch overlay bound to `parentRoot` without modifying `head` (`fork_preserves_head`).
  3. `verifyBranch (bid, rc, scratchTokens)` attaches a deterministic receipt to `bid` without mutating `head` or sibling branches (`verify_preserves_head_and_siblings`).
  4. `rollupCommitOrKeep (sid, bids, nextRootIfCommit)` checks `requiredInvariants`, `passed = true`, `parentRoot == merkleRoot`, and strict score gain. It advances `head[sid]` and `merkleRoot` only when a candidate improves on the current head, archives discarded scratchpads to `coldStore`, and preserves all other steps (`gate_soundness`, `commit_or_keep_monotonicity`, `rollup_preserves_other_steps`, `bounded_dag_termination_from_init`).

### B. Blind-Eye Noninterference and Monotonic Rollback (`VerifiedLedgerZK`)

Source: [`BlindEyes.lean`](https://github.com/Atlas3DSS/monkey-musings/blob/main/formal_lean4/verified_ledger_zk/VerifiedLedgerZK/BlindEyes.lean), [`SnarkKill.lean`](https://github.com/Atlas3DSS/monkey-musings/blob/main/formal_lean4/verified_ledger_zk/VerifiedLedgerZK/SnarkKill.lean).

- **Branch isolation (`blind_eye_noninterference`):** Each parallel evaluator `i` runs strictly as `evalEye arr.frozenState (arr.slices i)` with no inter-branch channel; changing a sibling's slice or output leaves evaluator `i` unchanged.
- **Monotonic rollback (`snark_kill_monotonic_commit_or_keep`):** Given `HostState { hardInvariantsPassed, objectiveScore, proof, killedProofIds, lastTicketTokens }`, a bounded escalation ticket (`tokens <= B`), and a fresh candidate, `snarkKillCommitOrKeep` preserves five invariants:
  1. `hardInvariantsPassed` does not decrease.
  2. `objectiveScore` does not decrease.
  3. `lastTicketTokens <= B`.
  4. No proof ID in `killedProofIds` is active (`NoKilledProofActive`).
  5. Every superseded proof ID `oldId` stays permanently in `killedProofIds` and cannot be reactivated.

---

## 4. SQLite Ledger to External Groth16 Bridge

Source: [`papers/ledger_constitution/zk_prover_bridge.js`](https://github.com/Atlas3DSS/monkey-musings/tree/main/papers/ledger_constitution/zk_prover_bridge.js), [`LEDGER_CONSTITUTION_SPEC.md`](https://github.com/Atlas3DSS/monkey-musings/tree/main/papers/ledger_constitution/LEDGER_CONSTITUTION_SPEC.md), [`zk_identity_and_voting/v2/`](https://github.com/Atlas3DSS/monkey-musings/tree/main/zk_identity_and_voting/v2/).

1. **Append-only local ledger:** Each committed event appends a hash-chained row to SQLite (e.g., `verified_ledger_constitution.sqlite`, `38` rows) binding the action digest, Merkle roots, and invariant flags.
2. **Deterministic 64-bit witness extraction:** `zk_prover_bridge.js` reads the SQLite file read-only and maps ledger state into three disjoint bit ranges:
   - `bits 0..3` (`requiredMask = 15`): mandatory invariants that must all equal `1`.
   - `bits 16..23` (`antiPatternMask = 16711680`): forbidden predicates that must all equal `0`.
   - `bits 32..63`: private local preferences or heuristics kept strictly inside the private witness.
3. **Groth16 proof generation and check:** Circom `2.1.6` circuit `VerifiedLedgerPolicyV2(64)` proves `(witness & requiredMask) == requiredMask` and `(witness & antiPatternMask) == 0` under its commitment without revealing raw rows or `bits 32..63`. Checked artifacts include `zk_compliance_proof.json`, `4/4` live tamper rejections (`zk_verification_receipt.json`), and `35/35` passing Foundry tests (`14/14` V1 and `21/21` V2 in Solidity `0.8.24`).

---

## 5. Measured Mechanism Test and Boundaries

### Runtime Mechanism Check (`atlas-ingine` `05_monkeysnarks`, `RTX 3090`, `Inkling-2-Mini`)

Source: [`evidence_table.md`](https://github.com/Atlas3DSS/atlas-ingine/blob/main/docs/evidence/05_monkeysnarks/evidence_table.md). Scope: single synthetic 95-section archive (`5,451` tokens, `22` copy-on-write pages, `89.31 MB`, `1` coordinator and `3` subagents).

- **Observed (Launch 3 of 3 after binary rebuild; Launches 1–2 exited `1` / `FAIL`):**
  - `14/14` exit checks passed on Launch 3 (`exit 0`).
  - A 1-bit flip in parked KV page 2 was caught (`CRC32C_OR_LEAF_SHA256_TAMPER_PAGE_2`), and cross-root receipt replay was rejected in `0.591 µs`.
  - The SQLite hash chain re-verified end-to-end, and host root logits on the probe prompt stayed bit-exact (`0.0` max abs diff in Launches 2–3 vs. `2.418189` before the Launch 1 fix).
  - `797` raw scratchpad tokens collapsed to `60` host-snapped receipt tokens (`13.28×` token reduction; `13,058,048` bytes / `13.06 MB` raw KV discarded), with `4.18–5.27 µs` verify times across the `3` timed receipts.
- **Not shown or still pending:**
  - Allocator-counter measurement of zero-copy page sharing.
  - Rejection of an unprompted model-generated adversarial claim (the adversarial subagent refused the prompt in Launch 3).
  - Asymptotic scaling of verify latency (only `3` receipts of `60–119` tokens were timed).
  - Controlled `N = 16`-stream multi-arm context-rot curves separating host-ledger closure from note formatting and reopening (protocol frozen at `4dbd064ce55d`; runs pending).

### Security and Epistemic Limitations

1. **No formal compiler refinement:** The Lean `4.36.0` scripts verify abstract state-machine models, not a formally verified correspondence to C++, Python, Circom R1CS constraints, or EVM bytecode.
2. **Prototype ceremony and synthetic baseline stubs:** Groth16 keys in `zk_identity_and_voting/v2/` come from a single-contributor plus public-beacon prototype ceremony rather than a production multi-party ceremony. In `run_prompt_vs_ledger_demo.py`, baseline prompt arms are deterministic Python stubs without live LLM inference; only the ledger arm runs real SQLite and BN254 Groth16.
3. **Commit-boundary scope only:** Deterministic verifiers check explicit predicates at commit time. They cannot prevent upstream perception errors, unattested covert hardware, cryptographic or TCB zero-days, or coercion of human key holders.

---

## 6. Reusing This Pattern in Other Domains

To apply hash-chained rollups and monotonic verification outside language-model runtimes, implement six components:

1. **Content-addressed root (`parentRoot`):** Represent mutable state (KV pages, database, Git tree, CAD graph, or recipe table) with a Merkle or SHA-256 digest.
2. **Isolated candidate overlays (`forkBranch` / `BlindEyes`):** Run candidate proposals against a read-only handle to `parentRoot` with no inter-branch communication.
3. **Out-of-band deterministic checker (`verifyBranch`):** Run an independent verifier (compiler, test suite, stoichiometry/unit checker, or physics check) that emits a hash-bound receipt.
4. **Monotonic commit-or-keep (`rollupCommitOrKeep`):** Advance `parentRoot` only when every hard invariant passes, `parentRoot` matches, the receipt ID is not tombstoned, and the score improves.
5. **Immutable stale-proof tombstones (`killStaleSnark`):** When an external check contradicts a cached assumption, record the old proof ID in `killedProofIds` before escalating a bounded retry.
6. **Optional external ZK bridge:** Keep inner-loop checks at microsecond hash cost, and run Groth16 proving only when an untrusted third party must verify compliance without reading private inputs.

| Domain | Frozen Root (`t*`) | Isolated Branches | Deterministic Verifier | Tombstone Trigger | Optional Layer-2 ZK Use |
|---|---|---|---|---|---|
| **Materials & Chemistry** | Pinned experimental SQLite ledger | Candidate formulations / kinetic fits | Stoichiometry, mass balance, dimensional units, held-out CV | Bench result falsifies prior model | Prove safety bounds to regulators without leaking proprietary formulas |
| **Coding & DevOps** | CoW filesystem / Git commit + DB snapshot | Parallel patch sandboxes | Build, unit tests, memory sanitizer, lint, latency caps | Regression or contradictory test failure | Prove deploy passed CI gates without exposing private source |
| **Risk & Execution Systems** | Signed position snapshot | Parallel hedge evaluations | Margin, exposure, slippage, and regulatory caps | Regime or feed change invalidates prior proof | Prove risk-limit compliance without exposing open positions |
| **Robotics & CAD Pipelines** | Frozen scene graph checkpoint | Parallel trajectory / geometry edits | Collision, manifoldness, kinematics, torque limits | Sensor mismatch invalidates cached plan | Prove safety compliance for fleet audits without exposing telemetry |
