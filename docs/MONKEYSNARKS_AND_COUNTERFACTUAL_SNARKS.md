# MonkeySNARKs, CounterfactualSNARKs, and Their Connection to Cryptographic ZK-SNARKs

> **Two-Tier Format:** Section 1 is a self-contained **~400-word Human Overview** for fast mental-model transfer. Section 2 is the **Complete Technical & Agent Reference** containing exact state-machine contracts, Lean 4 theorem pointers, BN254 Groth16 circuit bindings, measured mechanism data (with explicit `Shown` / `Not shown` boundaries), and an adaptation blueprint for non-LLM systems.

---

## 1. Human Overview (~400 Words)

Long-running AI agents fail in two predictable ways: **context rot** (raw subagent scratchpads bloat the parent context window and leak unverified guesses into active memory) and **retry regression** (when a branch hits a fault, unverified retries silently overwrite working state or replay stale assumptions).

We separate the defense into three layers:

1. **MonkeySNARK (Host-Enforced Branch Rollup):** A MonkeySNARK applies the rollup pattern to an agent's KV cache and task state. Instead of letting subagents dump raw reasoning traces into the parent context, the host forks child branches off a Merkle-committed parent snapshot. Each child runs in isolation and submits a compact receipt bound by cryptographic hashes (`parentRoot`, `childRoot`, `delta_sha256`, `receiptHash`) to an out-of-process deterministic verifier. Rejected, tampered, or cross-branch-replayed branches are dropped before the parent sees a token. Passing branches advance the parent state using only the succinct verified receipt (`797` raw scratchpad tokens collapsed to `60` receipt tokens in our mechanism test; `13.06 MB` of raw scratchpad KV discarded), while raw branch evidence stays in cold storage for on-demand reopening.
2. **CounterfactualSNARK (Blind-Eye Arrays + SNARK-Kill Recovery):** Even a valid receipt can go stale when a verifier disagrees or external conditions shift. A CounterfactualSNARK pairs two mechanisms: (a) **Blind-Eye Counterfactual Arrays**, where parallel candidate branches evaluate from the exact same frozen checkpoint `t*` with zero inter-branch communication so siblings cannot distract or contaminate each other; and (b) **SNARK-Kill Monotonic Recovery**, which immediately invalidates the active proof into an immutable tombstone set (`killedProofIds`), escalates a strictly bounded `<= B`-token micro-ticket, and commits a fresh candidate only if it passes every hard invariant and strictly beats the prior score. Otherwise the host keeps the last verified state and never resurrects the killed proof.
3. **Connection to Real Cryptographic ZK-SNARKs (and the Honest Boundary):** MonkeySNARKs and CounterfactualSNARKs at the runtime/KV layer are **not** zero-knowledge proofs; they are fast, deterministic, hash-chained host receipts (`~4–5 µs` check) written to a SQLite **Verified Ledger**. Zero-knowledge enters at the external audit boundary: our Circom `2.1.6` circuit (`VerifiedLedgerPolicyV2(64)`) reads that exact SQLite Verified Ledger, extracts a deterministic 64-bit invariant witness, and generates a real **BN254 Groth16 ZK-SNARK**. An outside verifier or smart contract can check that every mandatory invariant held and zero forbidden actions occurred without seeing private prompts, proprietary research data, internal KV traces, or local policy preferences (`bits 32..63`).

Any system with verifiable state transitions — automated lab/polymer discovery, sandboxed code/DevOps agents, private compliance auditing, or CAD/robotics planning — can reuse this exact two-stage pattern: cheap deterministic rollups inside the execution loop, cryptographic ZK-SNARKs at the disclosure boundary.

---

## 2. Complete Technical & Agent Reference

### 2.1 End-to-End Architecture (Layer 1 Runtime Rollup -> Layer 2 Groth16 ZK-SNARK)

```mermaid
flowchart LR
    P["Frozen Parent State / KV Merkle Root (t*)"] --> F1["Child / Blind-Eye Branch 1 (Isolated Slice)"]
    P --> F2["Child / Blind-Eye Branch 2 (Isolated Slice)"]
    P --> F3["Adversarial / Failing Branch (Isolated Slice)"]
    F1 --> V["Deterministic Host Verifier (Hard Invariants + Score + CRC32C/SHA-256)"]
    F2 --> V
    F3 --> V
    V -->|"Fail / Tamper / Replay"| D["Discard Scratchpad KV + Tombstone killedProofIds (Parent Unchanged)"]
    V -->|"Pass All Invariants + Strict Gain + Fresh ID"| C["Monotonic Commit-or-Keep -> Succinct Rollup Receipt -> SQLite Verified Ledger"]
    C -->|"Cold Storage Archive"| CS["Raw Branch Evidence (On-Demand REOPEN)"]
    C -->|"Optional External Audit Boundary"| W["Deterministic SQLite -> 64-bit Witness Extractor (zk_prover_bridge.js)"]
    W --> ZK["Circom 2.1.6 VerifiedLedgerPolicyV2(64) -> BN254 Groth16 Proof"]
    ZK --> EXT["Third-Party / On-Chain Verifier (Zero Leakage of Private Traces & Bits 32..63)"]
```

### 2.2 Exact Layer Comparison & Honest Boundary

| Layer / Mechanism | Cryptographic Primitive | Zero-Knowledge Hiding? | Typical Verification Cost | Primary Failure Mode Prevented | Machine-Checked Lean `4.36.0` Spec | Live Code / Artifact |
|---|---|---|---|---|---|---|
| **Layer 1A: MonkeySNARK** | Merkle KV root + SHA-256 receipt/chain hashes + CRC32C page check | **No** (trusted local host; succinctness & integrity only) | `4.18–5.27 µs` per tested receipt; `0.591 µs` replay reject *(mechanism test, 3 receipts)* | Context rot, silent parent KV mutation, cross-branch replay, 1-bit parked KV corruption | [`formal_lean4/monkeysnarks_rollup/`](https://github.com/Atlas3DSS/monkey-musings/tree/main/formal_lean4/monkeysnarks_rollup) (`19` theorems, `0 sorry`) | [`atlas-ingine/docs/evidence/05_monkeysnarks/`](evidence/05_monkeysnarks/) |
| **Layer 1B: CounterfactualSNARK** | Frozen checkpoint `t*` + isolated slice map + immutable `killedProofIds` tombstone set + bounded `<= B`-token escalation | **No** (process/state noninterference & monotonic rollback) | Host state-machine check + deterministic branch evaluator | Sibling distraction/groupthink, stale proof resurrection, silent retry regression, unbounded escalation | [`formal_lean4/verified_ledger_zk/`](https://github.com/Atlas3DSS/monkey-musings/tree/main/formal_lean4/verified_ledger_zk) (`53` theorems: `BlindEyes.lean`, `SnarkKill.lean`) | [`formal_lean4/verified_ledger_zk/VerifiedLedgerZK/SnarkKill.lean`](https://github.com/Atlas3DSS/monkey-musings/blob/main/formal_lean4/verified_ledger_zk/VerifiedLedgerZK/SnarkKill.lean) |
| **Layer 2: Verified Ledger ZK-SNARK** | **BN254 Groth16** over Circom `2.1.6` R1CS (`VerifiedLedgerPolicyV2(64)`) + Solidity `0.8.24` verifier | **Yes** (hides raw ledger payloads, prompts, traces, and private local bits `32..63`) | Constant-size Groth16 proof (`zk_compliance_proof.json`) | External unverifiability without exposing proprietary data, private prompts, or local subjective policy | [`formal_lean4/ledger_constitution/`](https://github.com/Atlas3DSS/monkey-musings/tree/main/formal_lean4/ledger_constitution) (`15` theorems) + `verified_ledger_zk` | [`papers/ledger_constitution/`](https://github.com/Atlas3DSS/monkey-musings/tree/main/papers/ledger_constitution) & [`zk_identity_and_voting/v2/`](https://github.com/Atlas3DSS/monkey-musings/tree/main/zk_identity_and_voting/v2) |

> **Terminology Note on "Counterfactual" Across Companion Repositories:** In addition to **runtime CounterfactualSNARKs** (`BlindEyes.lean` + `SnarkKill.lean`, which govern live branch isolation and fault recovery), Section 2(D) of the companion repository [`Atlas3DSS/monkey-musings`](https://github.com/Atlas3DSS/monkey-musings) contains **deterministic `10B`-trajectory Counterfactual Red-Team Stress Audits** (`thucydides_trap_10b/`, `human_ecology_floor_10b/`, `deep_time_singleton_vs_fractal_10b/`). Those C++20 ODE sweeps are offline adversarial parameter-sensitivity stress tests explicitly tagged `COUNTERFACTUAL_ADVERSARIAL_STRESS_TEST_NOT_A_POINT_FORECAST`, separate from the runtime branch-verification protocol described here.

---

### 2.3 Formal State-Machine Contracts (Machine-Checked in Lean `4.36.0`)

Every core transition rule is formalized in standalone pure Lean `4.36.0` (`0` Mathlib, `0 sorryAx`, `0` custom axioms; verified via `./formal_lean4/verify_all_lean4.sh` in [`Atlas3DSS/monkey-musings`](https://github.com/Atlas3DSS/monkey-musings)).

#### A. MonkeySNARK Rollup State Machine (`MonkeysnarksRollup`)

Source: [`formal_lean4/monkeysnarks_rollup/MonkeysnarksRollup/Model.lean`](https://github.com/Atlas3DSS/monkey-musings/blob/main/formal_lean4/monkeysnarks_rollup/MonkeysnarksRollup/Model.lean), [`Invariants.lean`](https://github.com/Atlas3DSS/monkey-musings/blob/main/formal_lean4/monkeysnarks_rollup/MonkeysnarksRollup/Invariants.lean), [`TraceReplay.lean`](https://github.com/Atlas3DSS/monkey-musings/blob/main/formal_lean4/monkeysnarks_rollup/TraceReplay.lean).

- **Core Structures:**
  - `StepSpec { stepId, dependsOn, requiredInvariants, maxRetries, maxBranches }` inside `PlanDAG`
  - `VerificationReceipt { stepId, branchId, parentRoot, codeHash, receiptHash, diagnosticsHash, passed, passedInvariants, scoreMicro }`
  - `CommittedArtifact { stepId, branchId, attemptIdx, codeHash, receiptHash, passedInvariants, scoreMicro, parentRoot, commitRoot }`
  - `BranchOverlay { branchId, stepId, parentRoot, attemptIdx, codeHash, receipt, scratchTokens }`
  - `LedgerState { plan, head, merkleRoot, budgets, activeBranches, coldStore }`
- **Exact Four Actions:**
  1. `beginStep (sid)` — requires every dependency in `dependsOn` to already hold a committed head artifact (`beginStep_requires_committed_deps`).
  2. `forkBranch (sid, bid, attemptIdx, parentRoot)` — opens a branch overlay bound to `parentRoot` without modifying `head` (`fork_preserves_head`).
  3. `verifyBranch (bid, rc, scratchTokens)` — attaches a deterministic verifier receipt to branch `bid` without mutating `head` or sibling branches (`verify_preserves_head_and_siblings`).
  4. `rollupCommitOrKeep (sid, bids, nextRootIfCommit)` — evaluates candidate branches against `requiredInvariants`, `passed = true`, `parentRoot == merkleRoot`, and strict score improvement; advances `head[sid]` and `merkleRoot` only if a candidate dominates, archives discarded scratchpads to `coldStore`, and leaves every other step untouched (`gate_soundness`, `commit_or_keep_monotonicity`, `commit_or_keep_monotonicity_trace`, `rollup_preserves_other_steps`, `bounded_dag_termination_from_init`).

#### B. CounterfactualSNARK Noninterference & SNARK-Kill (`VerifiedLedgerZK`)

Source: [`formal_lean4/verified_ledger_zk/VerifiedLedgerZK/BlindEyes.lean`](https://github.com/Atlas3DSS/monkey-musings/blob/main/formal_lean4/verified_ledger_zk/VerifiedLedgerZK/BlindEyes.lean), [`SnarkKill.lean`](https://github.com/Atlas3DSS/monkey-musings/blob/main/formal_lean4/verified_ledger_zk/VerifiedLedgerZK/SnarkKill.lean).

- **Theorem 1 (`blind_eye_noninterference`):** Each counterfactual eye `i` executes strictly as `evalEye arr.frozenState (arr.slices i)` with zero inter-eye channel. Modifying any sibling eye's internal scratchpad, assigned slice, or emitted output leaves eye `i`'s output identical.
- **Theorem 2 (`snark_kill_monotonic_commit_or_keep`):** Given `HostState { hardInvariantsPassed, objectiveScore, proof : ProofSlot, killedProofIds, lastTicketTokens }`, a bounded escalation ticket `SkyMicroTicket B` (`tokens <= B`), and a fresh `CounterfactualCandidate`, executing `snarkKillCommitOrKeep B s ticket cand` guarantees all five properties simultaneously:
  1. `s'.hardInvariantsPassed >= s.hardInvariantsPassed` (hard invariants never degrade).
  2. `s'.objectiveScore >= s.objectiveScore` (objective never regresses).
  3. `s'.lastTicketTokens <= B` (escalation stays bounded).
  4. `NoKilledProofActive s'` (no proof ID in `killedProofIds` is ever active).
  5. Every previously active stale proof `oldId` is permanently moved into `s'.killedProofIds` and can never be resurrected (`forall d, s'.proof != .active oldId d`).

---

### 2.4 How Layer 1 Feeds Layer 2 (SQLite Verified Ledger -> BN254 Groth16 ZK-SNARK)

Source: [`papers/ledger_constitution/zk_prover_bridge.js`](https://github.com/Atlas3DSS/monkey-musings/blob/main/papers/ledger_constitution/zk_prover_bridge.js), [`papers/ledger_constitution/LEDGER_CONSTITUTION_SPEC.md`](https://github.com/Atlas3DSS/monkey-musings/blob/main/papers/ledger_constitution/LEDGER_CONSTITUTION_SPEC.md), [`zk_identity_and_voting/v2/`](https://github.com/Atlas3DSS/monkey-musings/tree/main/zk_identity_and_voting/v2).

1. **Runtime Writes Deterministic Hash-Chained Rows:** Every committed MonkeySNARK / CounterfactualSNARK event appends an immutable row to SQLite (e.g., `verified_ledger_constitution.sqlite`, `38` hash-chained rows) binding the action digest, parent/child Merkle roots, and deterministic invariant pass/fail flags.
2. **Deterministic 64-Bit Policy Witness Extraction:** `zk_prover_bridge.js` opens the SQLite ledger read-only and deterministically maps ledger state into a 64-bit bitmask split into three disjoint regions:
   - **`bits 0..3` (`requiredMask = 15`):** Mandatory safety / verification invariants that must all equal `1`.
   - **`bits 16..23` (`antiPatternMask = 16711680`):** Forbidden catastrophe / escalation / violation predicates that must all equal `0`.
   - **`bits 32..63`:** Private local preferences, domain heuristics, or proprietary operational policies — committed inside the private witness and **never revealed** to the verifier.
3. **BN254 Groth16 Proof & Verification:** Circom `2.1.6` circuit `VerifiedLedgerPolicyV2(64)` proves knowledge of a ledger state satisfying `(witness & requiredMask) == requiredMask` and `(witness & antiPatternMask) == 0` under its commitment without revealing the raw ledger or `bits 32..63`.
   - Verified artifacts in [`papers/ledger_constitution/`](https://github.com/Atlas3DSS/monkey-musings/tree/main/papers/ledger_constitution): `zk_compliance_proof.json` (main proof and privacy-pair proof both verified `true` against `zk_identity_and_voting/v2/verification_key_v2.json`), `4/4` live cryptographic tamper rejections (`zk_verification_receipt.json`), and `35/35` passing Foundry tests (`14/14` V1 + `21/21` V2 in `Solidity 0.8.24`).

---

### 2.5 Measured Mechanism Data & Explicit Scope Boundaries

#### Live Runtime Mechanism Test (`atlas-ingine` `05_monkeysnarks`, `RTX 3090`, `Inkling-2-Mini`)

Source: [`atlas-ingine/docs/evidence/05_monkeysnarks/evidence_table.md`](evidence/05_monkeysnarks/evidence_table.md) & [`CHARTS_AND_TABLES.md#05_monkeysnarks`](evidence/CHARTS_AND_TABLES.md#05_monkeysnarks). Scope tag: **`MECHANISM TEST`** (single synthetic 95-section archive, `5,451` tokens / `22` CoW pages / `89.31 MB`, `1` coordinator + `3` subagents).

- **Shown (Launch 3 of 3 after binary rebuild; Launches 1–2 exited 1 / `FAIL`):**
  - `14/14` exit invariants passed on Launch 3 (`exit 0`).
  - One-bit flip in parked KV page 2 detected (`CRC32C_OR_LEAF_SHA256_TAMPER_PAGE_2`).
  - Cross-root receipt replay rejected on both verify (`0.591 µs`) and gate paths.
  - Ledger hash chain re-verified end-to-end.
  - Host root logits on one probe prompt unchanged (`0.0` max abs diff in Launches 2–3; `2.418189` before the fix in Launch 1).
  - `797` raw descendant scratchpad tokens collapsed to `60` host-snapped receipt tokens (`13.28×` collapse; `13,058,048` bytes = `13.06 MB` raw scratchpad KV discarded), with `4.18–5.27 µs` verify times across the 3 receipts.
- **Explicitly Not Shown or Pending:**
  - Zero-copy page sharing as an independent allocator-counter measurement.
  - Adversarial rejection of an unprompted model-generated poisoned claim (the adversarial subagent refused the prompt in Launch 3).
  - Asymptotic size-independence of verify time (only `3` receipts of `60–119` tokens were timed).
  - Sealed `N = 16`-stream MS2 context-rot six-arm curves isolating host-ledger closure (`C_no_reopen - S`) from structured note formatting (`S - B`) and zero-copy reopening (`C - C_no_reopen`) — protocol frozen (`4dbd064ce55d`), sealed runs pending.

#### Explicit Security & Epistemic Boundaries

1. **No Machine-Checked Refinement to Implementations:** Lean `4.36.0` proofs verify the abstract state-machine models (`MonkeysnarksRollup`, `VerifiedLedgerZK`, `LedgerConstitution`), not a formally verified compiler refinement to C++, Python, Circom R1CS gates, or EVM bytecode.
2. **Prototype Ceremony & Synthetic Stubs in Constitution Demo:** Groth16 proving/verifying keys in `zk_identity_and_voting/v2/` come from a single-contributor + public-beacon prototype ceremony (not a production multi-party ceremony). Arm A1/A2 prompt baselines in `run_prompt_vs_ledger_demo.py` are deterministic Python stubs (zero live LLM inference); Arm B runs real SQLite + BN254 Groth16.
3. **Commit-Boundary Scope Only:** Verifiers check deterministic predicates at the commit boundary. They cannot detect semantic perception errors upstream of the verifier, covert unattested hardware, correlated cryptographic/TCB zero-days, or physical coercion of human signers.

---

### 2.6 Adaptation Blueprint for Outside Engineers & Agents

To adapt the **MonkeySNARK + CounterfactualSNARK (+ optional ZK-SNARK)** pattern to any non-LLM or hybrid engineering domain, implement six components:

1. **Freeze a Content-Addressed Root (`parentRoot`):** Represent your mutable working state (KV pages, SQLite database, Git tree, CAD scene graph, laboratory recipe table, or portfolio state) with a deterministic Merkle or SHA-256 root.
2. **Fork Isolated Candidate Overlays (`forkBranch` / `BlindEyes`):** Execute candidate proposals or parallel explorations against a read-only handle to `parentRoot` with zero inter-branch communication channel.
3. **Move Verification Out of the Proposer (`verifyBranch`):** Run an independent deterministic checker (compiler, test suite, unit/stoichiometry solver, physics/collision check, conservation law, or held-out CV evaluator) that emits a hash-bound `VerificationReceipt`.
4. **Enforce Monotonic Commit-or-Keep (`rollupCommitOrKeep`):** Advance `parentRoot` only if every hard invariant passes, the receipt matches the current `parentRoot`, `receiptId ∉ killedProofIds`, and the target metric improves. Otherwise discard the overlay and retain the prior state intact.
5. **Tombstone Stale Proofs on Fault (`killStaleSnark`):** Whenever an assumption breaks or an independent verifier disagrees, append the old `proofId` to an append-only `killedProofIds` set before triggering bounded recovery escalation.
6. **Attach a Groth16 Bridge Only at the External Trust Boundary:** Keep the inner execution loop at microsecond hash/Merkle cost (`Layer 1`). Compile the hash-chained ledger into a compact bitmask witness and run a Circom/Groth16 prover (`Layer 2`) only when an untrusted external auditor, regulator, or smart contract must verify invariant compliance without inspecting private inputs.

| Target Domain | Frozen Root (`t*`) | Isolated Branches (`BlindEyes` / CoW) | Deterministic Verifier (MonkeySNARK Gate) | Tombstone Trigger (`SNARK-Kill`) | Optional Layer-2 ZK-SNARK Use |
|---|---|---|---|---|---|
| **Automated Science / Polymer & Materials Discovery** | Pinned SQLite experimental & literature ledger | Parallel candidate formulations / kinetic models | Mass-balance, stoichiometry, dimensional units, held-out LOSO CV | Bench measurement falsifies a prior fitted model | Prove safety/compliance & pre-registration to regulators without leaking proprietary formulas |
| **Autonomous Coding, DevOps & Infrastructure** | CoW filesystem / Git commit + DB snapshot | Parallel patch/refactor sandboxes | Build, CTest/unit suite, sanitizer (`memcheck`), lint, latency budgets | Post-merge regression or flaky-test contradiction | Prove production deploy passed all CI/security gates without exposing private source |
| **Financial Execution & Risk Systems** | Signed position/ledger snapshot | Parallel strategy / hedge counterfactuals | Margin, exposure, slippage, and regulatory risk bounds | Market regime / oracle feed invalidates cached risk proof | Prove solvency and risk-limit compliance without exposing open positions |
| **Robotics, CAD & 3D Simulation Pipelines** | Frozen scene graph / world-state checkpoint | Parallel trajectory / geometry edits | Collision, manifoldness, kinematics, torque/force limits | Sensor mismatch invalidates cached plan | Prove safety-envelope compliance for fleet audits without leaking raw telemetry |
