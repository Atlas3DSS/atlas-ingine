# Failure Modes and Enforcement Boundaries for Stateful Hash-Based Custody and Raw-Byte Transaction Authorization

> Work item #1226, 2026-11-30 (UTC). A preliminary failure-analysis paper with an explicit evidence inventory
> (section 4.5).
>
> **Artifacts.** The test programs, the result files and the 47-theorem model were frozen in `BUNDLE.sha256`
> (1,004 files). The 4-theorem concurrent-signer addendum, `lean/ConcurrentCounterAddendum.lean` (sha256
> `72080a53…`), was written afterwards. It lies outside `BUNDLE.sha256` and is hashed separately.
>
> **Who did what.** One human author directs the work and decides publication. AI agents working under that
> author's direction wrote the model, the test programs and this text, and ran the tests. A separate AI agent
> that wrote none of them carried out the internal review recorded in
> `audit_craig_work_torture/AUDIT_TORTURE_BUNDLE.md`; this paper calls it the auditor. It recomputed results from
> per-row records where the bundle keeps them, read the gate's source, and recompiled both Lean files. That is
> an internal review. It is not an independent reproduction of the experiments. Separate does not mean
> uninvolved: the same agent wrote the exploratory memo (#1225) that set tests N1 to N5 and their predictions,
> its audit of model v1 produced the three findings folded into v2, and it reviewed and corrected the capability
> matrix.
>
> Design material and the call for outside work are in the companion document, `COMPANION_DESIGN_AND_CTA.md`.

## Abstract

Two things lose custody of digital assets without any break in cryptography. A stateful hash-based signer can
use a one-time key twice after a crash, a restore from stale state, a clone, or a copy of its memory. And a
signer can approve a transaction whose bytes do something other than what the screen said.

We study both on running code and in a machine-checked model. The model is 51 Lean 4 theorems, positive and
negative. The code is six validation suites run in software. All six completed with their specified outcomes,
and those outcomes include failures set up on purpose as negative controls.

One signer under crash and restart, with a separate counter file stepped by compare-and-swap, reused 0 one-time
keys in 159,718 real LMS signatures across 361 forced kills. Arrangements that reused keys include a weaker
database sync setting (78,259 reused), a software TPM copied with the machine (50), one TPM counter shared by two
live copies (29 and 87), and block reservation under a fork of the running signer (30). A gate that decides from
raw transaction bytes refused the bytes of the 2025 Bybit transaction, 27 of 27 attack transactions and 5,999 of
5,999 corrupted ones, and passed 2,000 of 2,000 test-generated ordinary transfers; on 1,199 real mainnet Safe
transactions it passes 223 under a permissive policy.

This is a preliminary failure analysis with an explicit evidence inventory: each result is marked as recomputed
from per-row records, resting on summary fields only, or independently rerun. We state where each property is
enforced and where it is not. No hardware module, physical TPM or real power cut
was used. The gate was tested on executed bytes, not before signing. Nothing here is a wallet, and nothing has
had an external audit.

## 1. Problem and Contribution

### 1.1 Two failures that need no cryptographic break

**Custody state.** LMS and XMSS signatures are built from one-time keys, called leaves. Signing two different
messages with one leaf lets an attacker forge. The private key therefore carries state: the next unused leaf. Any
event that rewinds or duplicates that state causes reuse:

- a crash between handing out a leaf and recording it;
- a restore from a backup or snapshot taken earlier (stale state);
- two copies of the signer running at once (concurrent clones);
- a copy of the signer's memory taken mid-operation.

SP 800-208 answers this by requiring stateful keys to be generated and used only inside hardware modules that do
not export them (source row F5.1). Software in front of such a module, and software standing in for one, still
has to get the state handling right. This paper measures what happens when it does not.

**Authorization.** A multisig owner approves a hash. What the owner sees is whatever the interface chooses to
draw. In the Bybit theft of 21 February 2025 the executed transaction was a delegatecall that replaced the
Safe's implementation contract, and published forensic reports say the web interface showed a normal-looking
transfer (section 2.5). The bytes were never the problem to decode; nothing on the approval path decoded them
independently of the interface.

### 1.2 Motivation

Hash-based signatures rest only on the hash function. They are the fallback if confidence in other assumptions
falls. Two hypotheticals frame that, and neither is claimed to have happened:

- **H1.** Lattice schemes (ML-KEM, ML-DSA, Falcon) weaken, for example through AI-assisted cryptanalysis, while
  ECDSA and RSA hold.
- **H2.** Classical elliptic-curve and RSA schemes fall and lattices fall. Hash-based and information-theoretic
  primitives remain.

The experiments do not depend on either. Stateful hash-based signatures are standardised today (SP 800-208;
stateless hash-based signatures in FIPS 205), and interface hijack needs no cryptanalysis. H1 and H2 only say why
the state-handling question may matter to more people later.

As a concrete example of why H1 is treated as an engineering contingency: an unreviewed one-page proof circulated
in November 2026 ("Cubic Decoding for Ternary-Error LWE at `2^(o(n / ln ln n))` Time", building on Kothari et al.
§§4.2 and 4.4 on Borel degeneration and the multiset shadow inequality) claims deterministic sub-exponential key
recovery for ternary-error LWE (`e in {-1, 0, 1}^m`, prime `q = n^(kappa + o(1))`, `m = ceil(n (ln ln n)^(2+eps))`
independent uniform rows). That note has not undergone peer review, we have not independently verified it, and its
narrow assumptions do not break standardised Module-LWE schemes (ML-KEM, ML-DSA), which use fixed sample budgets
and wider error sets. Neither our hash-based custody design nor any of the 51 Lean 4 state-machine theorems in
section 3 relies on LWE or any lattice assumption; the note illustrates the pace of algebraic attacks on
restricted LWE variants and motivates hardening hash-based custody before any production lattice parameter set is
threatened.

### 1.3 Contributions

1. **A machine-checked model with negative theorems.** 47 theorems on leaf allocation and a custody policy
   model over decoded fields, and 4 on concurrent signers. The running gate decodes bytes; the formal model does
   not. Four are counterexamples: reachable states with a leaf released twice (section 3).
2. **A correspondence table.** For each theorem: the protocol it models, the protocol the tested signer runs,
   the failure schedules exercised, and the deployment restriction its preconditions need (section 3.4). It
   answers in one place what stops two live copies from signing with the same key and leaf (section 3.5).
3. **Protected configurations and counterexamples measured side by side.** Six suites, each with specified
   outcomes written in its program, including negative controls that must fail (sections 4 and 5). One
   criterion changed after a first attempt: N3's burn check, described in section 4.5.
4. **A compare-and-swap boundary.** A counter that can only increment stops rollback and sequential clones and
   does not stop two live signers. Shown on a software TPM NV counter and proved in the model (6a, 6b).
5. **A raw-byte authorization gate with its enforcement boundary.** Tested on the Bybit bytes, 27 attacks, 5,999
   mutants and 1,199 mainnet transactions. We state what it decides and why that is not yet prevention.
6. **On-chain verification cost** of LMS and SLH-DSA in Solidity on a local chain, against NIST sample vectors.
7. **An availability finding.** Killing a signer mid-command exhausted the TPM's sessions and stopped signing.

No systematic literature review was done, and no novelty is claimed for any single item.

### 1.4 What this paper is not

Not a wallet: no chain adapter, signing-request decoder, guard contract or production signer exists. Not
externally audited and not independently reproduced: the review was internal, by a separate agent, and only the
Lean compilation was rerun by it (section 4.5). Not a comparison with any existing wallet; none was tested.

## 2. Threat Model and Trust Boundaries

### 2.1 Two adversaries, kept apart

| | R: controls the request and what is displayed | S: controls the signing host |
|---|---|---|
| Has | The website, the application or agent that builds the request, the text and pictures shown to the signer | The machine where the gate, the ledger and any software key run |
| Does not have | Keys, the gate, the ledger, the signing host | Keys held inside a separate hardware module; the chain's own rules |
| Example | Bybit: the web front end was modified (section 2.5) | Malware or an insider on the custody host; a hostile hypervisor |
| Can cause | A request whose label and bytes disagree | Crash, rollback, snapshot, clone or fork of the signer; a moved clock; a restarted gate; use of any key the host holds |

The two are different problems with different controls.

- **Against R** the control is to decide from the bytes on a path the requester cannot write to. Section 5.7
  tests that decision.
- **Against S** software on the host enforces nothing. What holds is whatever is enforced elsewhere: by the
  chain's consensus rules, by a contract the host's keys cannot remove, or inside a hardware module.

Faults are a third source of the same events. A crash, a power cut or a restore from backup needs no adversary.
The schedules in sections 5.4 to 5.6 are those events. An adversary with S can also cause them on purpose.

### 2.2 Where a rule can be enforced

| Tier | Who enforces | Holds against R | Holds against S | Holds if the chain's native signature scheme breaks |
|---|---|---|---|---|
| 1. Native | The chain's consensus rules | yes, for the rules the chain encodes | yes | depends on the rule; a native signature check does not |
| 2. Smart account | A contract or program on the chain | yes, for the rules the contract encodes | only if keys on the host cannot remove or route around it | only if no native-scheme key can act beside it |
| 3. Off-chain | A gate in front of a native-scheme key | yes, if the gate sits before signing | no | no |

Everything tested in this paper is tier 3 or below: a gate and a signer in software on one host. Appendix B
summarises which tiers six chain families offer today.

### 2.3 Enforcement boundary of the gate as tested

The gate is `torture/n4_decoder/safe_tx_gate.py`. Its verdict is deterministic: computed from the raw bytes and a
fixed policy, with anything it cannot fully decode refused. It does not fail closed in these respects:

1. **Default policy skips the owner-signature check.** `Policy.safe_nonce` defaults to `None`, and then neither
   the SafeTx hash nor the owner signatures are checked. A PASS under that default says nothing about owner
   approval. The Bybit and live-Safe phases set the nonce. The mainnet corpus ran with `None`, so its pass counts
   are policy-only.
2. **Cap window and nonce live in memory.** A restart gives a fresh 24-hour cap. No test restarts the gate.
3. **The clock is an argument.** `evaluate(raw_tx, now)` takes the time from its caller. A clock moved forward
   clears the cap and the recipient time-lock. No test moves the clock.
4. **Decision, not prevention.** The gate reads the outer transaction, which exists only after the owners have
   signed. Anyone holding three signatures can broadcast it from another machine. The same policy has to run on
   the `SafeTx` fields in each owner's signer, or on chain as a guard, before a refusal prevents anything.

The gate's own state has none of the protection that sections 5.4 to 5.6 test for the signer's state. Items 2
and 3 are exactly the events adversary S can cause.

### 2.4 Addressed and not addressed

**Addressed: signing and custody.** Leaf allocation for a stateful signer, and the decision to authorize a
transaction from its bytes.

**Not addressed.**

- **Key exchange and encryption.** This work provides no hash-only replacement for key exchange or public-key
  encryption under H2. Nothing here replaces ML-KEM. Transport and encrypted key backup are out of scope.
- **Public keys already exposed on a chain.** If a key's own scheme breaks, nothing in front of the key protects
  funds behind a public key the chain has already seen.
- **Chains with no hash-based verifier.** A hash-based signature protects funds only where the chain or a
  contract on it verifies that signature. None of the six chain families in Appendix B does so natively, and no
  deployed hash-based verifier contract was confirmed.
- **Outside scope:** token contracts' admin keys, consensus and validator signatures, bridges.

| Primitive | H1 | H2 |
|---|---|---|
| ECDSA, Ed25519, Schnorr | hold | out |
| Lattice schemes | out | out |
| Hash-based signatures (SLH-DSA, LMS) | hold | hold |
| Hybrid ECDSA + hash-based, both must verify | holds | holds on the hash half |
| Key exchange and public-key encryption | classical key establishment under the stated assumptions | not provided by this work |

"Hash-based" is one assumption, not zero: that row falls with the hash function. No information-theoretic
primitive is used or tested here.

### 2.5 Reference incident for adversary R

Mainnet transaction `0x46deef0f52e3a983b67abf4714448a41dd7ffd6d32d32da69d62081c68ad7882`, block 21,895,238.

**From the chain** (decoded by us, row A4.2): `execTransaction` on Safe `0x1db92e2e…fcf4`, `operation` 1
(delegatecall) to `0x96221423…7242`, value 0, inner data `transfer(0xbDd077f6…9516, 0)`. Storage slot 0 of the
Safe, its implementation address, became `0x…bdd077f6…9516`. The owners signed an EIP-712 hash of a `SafeTx`
struct with those fields.

**From published reports** (rows A4.1 and A4.5; each quote below was re-checked verbatim against the live page
on 2026-11-30 UTC):

- CertiK, 23 February 2025: "The data on the Safe UI appeared correct, but when sent to the Ledger for signing,
  it was altered."
- NCC Group, 10 March 2025: "we can assume that in the web interface of Safe, they saw the intended transaction
  to sign". This is NCC's inference, stated as one.
- Sygnia, 16 March 2025: "JavaScript resources hosted on the AWS S3 bucket serving Safe{Wallet}'s web interface,
  were modified", and they "were last modified on February 19, 2025, two days prior to the malicious
  transaction."
- NCC Group: "the malicious JavaScript file was tampered through a compromised machine of a Safe{Wallet}
  developer".

An earlier same-day hypothesis that the signers' own devices were compromised (row A4.6) was superseded by these
reports. The pages themselves are not archived in the bundle; `ux/sources/CHAIN_FACTS.md` holds the quotes and
URLs.

## 3. Formal Model

Two files, Lean 4.18.0, core only, no Mathlib, no `sorry`, no added axioms.

| File | sha256 | Theorems | Compile | Axiom reports |
|---|---|---:|---|---|
| `lean/OmniWalletFormal_v2.lean` | `7bc0ba05…` | 47 | exit 0 | 47: 44 on `propext` and `Quot.sound`, 2 on `propext`, 1 on none |
| `lean/ConcurrentCounterAddendum.lean` | `72080a53…` | 4 | exit 0 | 4: 3 on `propext` and `Quot.sound`, 1 on `propext` |

Both were recompiled independently by the auditor from copies with those hashes: 47 of 47 and 4 of 4 axiom
reports, no `sorryAx`, no `Classical.choice`. Appendix A lists every theorem.

Every theorem is a statement about transition systems and functions defined in those files. None is a statement
about an implementation, a hardware module, a hash function or a signature scheme. A positive theorem is an
invariant: no reachable state has a leaf released twice. A negative theorem exhibits a reachable state that does.

### 3.1 What is proved: model v2

| Part | Proved | Kind |
|---|---|---|
| 1a | Counter step and leaf release in one indivisible step: no leaf released twice, whatever happens to software state | positive |
| 1b | Counter stepped first, leaf held in signer memory: safe under crash; a restore of signer memory releases a leaf twice | positive and **negative** |
| 2a | Batch reservation, crash and cold restart only: no reuse, at most B leaves lost per crash | positive |
| 2b | Add a restore of the live lease (memory-inclusive snapshot, clone of a running signer): a leaf is released twice, for every B | **negative** |
| 2c | If every such restore also steps the counter: no reuse. This is an assumption about the platform; a memory-inclusive clone does not provide it by itself | conditional |
| 3 | Software-only hash chain: the chain check passes in every reachable state, and a leaf is released twice after rollback | **negative** |
| 4 | Custody gate over decoded fields and a policy: rejects undecoded input, delegatecall, implementation-slot writes, self-calls, unrecognised calldata, unlisted tokens and recipients, cap and time-lock violations; decision independent of the claim; caps preserved across any sequence and any batch | positive |
| 5 | A freeze flag can only turn an approval into a rejection | positive |

v2 folds in three findings from the audit of v1 (`audit_craig_work/AuditAddendum.lean`): batch
reservation reuses leaves once a live lease can be restored (A); the v1 rollback statement held for empty chains
and said nothing about rollback (B); the v1 gate approved every zero-value call to a listed contract, so a token
transfer escaped the cap and the time-lock (C).

### 3.2 What is proved: several live signers on one counter

v2 has one signer. The N2 race had no theorem behind it. `lean/ConcurrentCounterAddendum.lean` (sha256
`72080a53…`) adds the two statements, standalone, without touching v2. Lean 4.18.0, exit code 0, no `sorry`, no
added axioms, 4 theorems, log in `lean/lean_verify_concurrent_addendum.log`. It was written after the bundle was
hashed, and is not listed in `BUNDLE.sha256`. The auditor read it and recompiled it: exit 0, 4 of
4 reports. 6a depends on the
released leaf being the counter value at the swap and on the pending leaf never being copied.

| Part | Proved | Kind | Axioms |
|---|---|---|---|
| 6a | Compare-and-swap counter, any number of live signers, each with its own ledger. A signer may step the counter only by a swap that succeeds when its ledger equals the counter, and the leaf it then holds is that value. Ledgers may be replaced by any values at any time and signers may crash. No leaf is released twice (`cas_safe_preserved`, `cas_reachable_safe`, `cas_counter_zero_leaf_reuse`) | positive | `propext`, `Quot.sound` |
| 6b | Check, then increment as a separate step, two live copies of one signer: a state with a leaf released twice is reachable. Every step satisfies its own guard and the counter only moved up (`check_then_increment_reuses_leaf`) | **negative** | `propext` |

6a does not cover a copy of signer memory taken between the swap and the release. That is theorem 1b (negative),
and it applies to 6a unchanged.

### 3.3 Not modelled

A non-exportable boot or session nonce in a hardware module; the sliding window of the cap (the model has one
window); owner-signature threshold checks; gas refund fields; byte-level decoding (RLP, ABI, EIP-712); persistence
of the gate's own state; a clock; lost writes. Decoded fields are inputs to the model. Testing checks selected
executions; no refinement proof connects the formal model and the implementation.

### 3.4 Correspondence: model, running signer, failure schedules, deployment restrictions

Each row reads left to right: what the theorem models, what code was run that resembles it, which failures that
code was put through, and what a deployment has to guarantee for the theorem's preconditions to hold.

| Theorem | (a) Allocation protocol in the model | (b) Protocol the signer actually runs | (c) Failure schedules exercised | (d) Deployment restriction |
|---|---|---|---|---|
| 1a, positive | One counter. Step and release are one indivisible step. The leaf is the counter value. All software state may be replaced at any time | None. No tested signer does this: every tested signer steps a counter, then releases from process memory. This is the design's vault signer, an LMS key inside a hardware module | None | Key and counter in one module that does not export the key. The module steps and signs as one operation. One module per key. Not built, not tested |
| 1b, positive | Counter stepped first; the leaf is held in signer memory until signed. Crash and cold restart. Memory may be saved, never restored | N3 at batch 1: compare-and-swap on a file counter, ledger advance, sign, release. N2: read TPM counter, increment, reserve, release | N3: 29 SIGKILLs, 995 signatures, 0 reused, at most 1 burned per kill. N2: signer killed 60 times, 921 released, 0 reused; TPM process killed 60 times, counter never read below a confirmed value | One live signer. No restore or copy of signer memory: no live VM snapshot, no fork |
| 1b, negative | Restore of signer memory between the counter step and the release: the leaf is released twice | N3 fork inside the update callback, batch 1, after the counter stepped and before the release | One signature produced twice: same leaf, same message. 0 leaves under two messages | Message fixed before the counter steps, so a duplicate is the same signature. The model counts any second release as a failure; the test counts only two different messages. The model is stricter |
| 2a, positive | One counter step leases B leaves, held in memory. A crash discards the lease | N3 at batch 1,024, through the library's auto-reserve; one compare-and-swap per batch | 332 SIGKILLs on four keys, 158,723 signatures, 0 reused, largest burn 1,024 | Crash and cold restart only. One live signer. No copy of a running signer can exist |
| 2b, negative | Restore of the live lease: reuse for every B | Same signer, forked while running | Fork at batch 1,024: 30 leaves reused | **UNSUPPORTED MODE.** Batch above 1 wherever a running signer can be copied |
| 2c, conditional | A restore that also steps the counter: no reuse | None | None | Not relied on. No tested platform provides it |
| 3, negative | Software-only hash chain. The check passes in every state; rollback releases a leaf twice | The ledger alone: N3 rollback arm without the outside counter. N2 with TPM state inside the snapshot is the same case, since the counter rolls back too | N3: 50 leaves signed twice, chain verifies. N2: 50 reused, chain verifies. N1 `NORMAL`: chain verifies on all 116 disks that reused leaves | **UNSUPPORTED MODE.** Ledger without a counter outside the snapshot |
| 6a, positive | Any number of live signers. Compare-and-swap succeeds only when the signer's ledger equals the counter. Ledgers replaceable, crashes allowed | N3 at batch 1 with the file counter, `flock` plus `fsync` | Fork between signatures: 0 reused, 30 refused. Ledger rollback with the counter: 0 reused in 200 | Counter gives an atomic compare-and-swap, sits outside every snapshot and is never reset. Batch 1. In the test the counter is a file on the same host; no hardware counter was tested |
| 6b, negative | Check, then increment, two live copies | N2 signer on a TPM NV counter: `tpm2_nvread`, compare, `tpm2_nvincrement` | Two live clones, 20 s each: 29 of 196 and 87 of 203 reused | **UNSUPPORTED MODE.** A counter without compare-and-swap shared by more than one live signer |
| No theorem | The model has no lost write: a counter or ledger step that happened stays | Gate ledger in a Linux guest, SQLite WAL, `FULL` against `NORMAL` | N1: emulator SIGKILL, 1,392 per setting. Loses the guest's memory and page cache only | `synchronous=FULL`, and storage that keeps a synced write through a power cut. The second half was not tested. `NORMAL` is an **UNSUPPORTED MODE** |
| 4, positive | Gate as a function of decoded fields and policy. One cap window. `decodedOk` is an input | `safe_tx_gate.py`: decodes RLP and ABI, recomputes the SafeTx hash, checks owner signatures when `safe_nonce` is set, sliding window | N4: Bybit bytes, 2,000 ordinary, 27 attacks, 5,999 mutants, cap sequence, 1,199 mainnet transactions. No restart, no clock change | `safe_nonce` required. Window and nonce persisted, with the protections of the rows above. A trusted clock. The gate placed before signing or on chain. None of these four is enforced or tested |
| 5, positive | A freeze flag | No code | None | None |

### 3.5 What prevents two live copies from signing with the same key and leaf, and where is it enforced?

**In the design: the hardware module.** The LMS private key exists in one module that does not export it, and
that module steps its counter and signs in one operation (theorem 1a). Two live copies of the host software then
talk to one module, and the module, not the software, picks the leaf. This is not built and not tested.

**In the software that was tested: only the counter's compare-and-swap, and only at batch 1.** The private key is
a file, so nothing stops it being copied. A second live copy is stopped when its swap fails because the first
copy already moved the counter; it then refuses to sign (N3: 0 reused, 30 refused; theorem 6a). The condition is
enforced at the counter. In the test that is a `flock` and `fsync` on one file on the same host.

**Not prevented, in every other arrangement tested:**

| Arrangement | Why a second live copy gets through | Measured | Theorem |
|---|---|---|---|
| Batch above 1 | The lease is in memory and the copy carries it; the counter is not consulted again | 30 reused | 2b |
| Counter with check, then increment | Both copies check before either increments | 29 and 87 reused | 6b |
| Counter copied with the signer | Each copy has its own counter | 50 reused | 3 |
| Memory copied between swap and release | Both copies hold the same pending leaf | same leaf, same message, once | 1b |

A deployment therefore needs one of two things. Either signing happens inside the module that owns the counter.
Or the signer runs at batch 1 against an atomic compare-and-swap counter that is outside every snapshot, with the
message fixed before the swap. Anything else is an unsupported mode.

## 4. Experimental Methods

### 4.1 Definitions

| Term | Definition used in this paper |
|---|---|
| Leaf | One one-time key of an LMS key, identified by its index |
| Reservation | A durable record that a leaf index has been handed out, made before the leaf is used |
| Release | The signer's output leaving the process: in N3 a signature; in N1 and N2, where no signature is made, the leaf index itself |
| **Leaf reuse** | N3: one leaf index under two different messages, found by parsing the leaf index out of every released signature. N1 and N2: one leaf index released more than once (in N1, printed in two boots). This is the safety failure |
| **Duplicate release** | N3 only: the same leaf under the same message twice. It is the same signature produced twice and is counted separately from reuse. The model is stricter: it counts any second release of a leaf as a failure |
| **Burn** | A leaf reserved and never released. Burn per crash is the next process's starting counter minus where the killed process had got to; each arm's last crash is therefore not measured |
| Refusal | The signer declines to sign because its ledger and the outside counter disagree, or a counter step fails |
| **Policy violation** | A transaction for which the gate returns BLOCK with at least one reason code. The codes include decode failure, delegatecall to an unlisted target, a non-call item inside a batch, a call to the Safe itself (control change), an unlisted target or recipient, a token call with native value, a window cap exceeded, a time-lock not elapsed, a gas refund requested, owner signatures below threshold or not canonical |
| False block | A test-generated ordinary transaction, built to satisfy the policy, that the gate blocks |
| Protected configuration | An arm whose specified outcome is 0 reuse |
| Negative control | An arm built to violate one precondition, whose specified outcome is reuse. It shows the test can see the failure |
| Unsupported mode | Any configuration that violates a precondition of section 3.4. Its results never count toward a no-reuse claim |

### 4.2 Suites and specified outcomes

Each suite computes a `pass` field from conditions written in its program. "Completed with its specified
outcome" means that field is true in the suite's final result file. It does not mean every arm was safe.

| Suite | Arm | Class | Specified outcome |
|---|---|---|---|
| N1 | Emulator kill, SQLite `synchronous=FULL` | protected | 0 reuse |
| N1 | Emulator kill, `synchronous=NORMAL` | negative control | at least 1 reuse |
| N2 | Rollback, TPM state inside the snapshot | negative control | reuse, and the TPM counter goes backwards |
| N2 | Rollback, TPM state outside | protected | 0 reuse, 50 of 50 refused |
| N2 | Sequential clones, each with a TPM copy | negative control | reuse |
| N2 | Sequential clones, one outside TPM | protected | 0 reuse |
| N2 | Signer killed 60 times, outside TPM | protected | 0 reuse |
| N2 | TPM process killed 60 times | protected | counter never reads below a confirmed increment |
| N2 | Two live clones on one outside TPM | unsupported mode | none; reported, not part of `pass` |
| N3 LMS | SIGKILL, four keys at batch 1,024 and one at batch 1 | protected | 0 reuse; burn per crash at most one batch; every signature verifies |
| N3 LMS | Callback persists late | negative control for the test | reuse |
| N3 LMS | Ledger rollback without, and with, the outside counter | negative control; protected | reuse; 0 reuse |
| N3 LMS | Fork of the running signer at batch 1,024; at batch 1; inside the callback at batch 1 | negative control; protected; protected | reuse; 0 reuse; 0 reuse |
| N3 SLH-DSA | Cross-verification, tamper, hybrid, kill mid-signature | protected | every valid signature verifies in both implementations; every tampered input is rejected by both; signature sizes equal the standard's; no partial output verifies |
| N4 | Bybit bytes; 27 attacks; mutants | gate decision | BLOCK |
| N4 | 2,000 ordinary transactions | gate decision | every one passes the gate and executes; SafeTx hashes equal the library's and the contract's; recipient balances equal what the gate decoded |
| N4 | Mainnet corpus | description | every outer transaction hash recomputes; the SafeTx hash matches the chain on at least 98% of decoded transactions (the run had 1,199 of 1,199); no pass or block count is specified |
| On-chain | 126 verification cases | measurement | each case matches its expected result |

### 4.3 Failure injection

- **N1.** A Linux 5.15 guest under QEMU 6.2.0 software emulation, ext4 on a raw disk image with
  `cache=writeback`. The host sends SIGKILL to QEMU 0.2 to 7 s after the first release and boots the same disk
  again; 12 kills per stream, 116 streams per setting.
- **N2.** swtpm 0.6.3 with tpm2-tools 5.2. Snapshot and restore of the signer's files with the TPM state
  directory inside or outside the snapshot; copies of those files run one after another; SIGKILL of the signer
  and of the TPM process; two copies run at once for 20 s.
- **N3.** SIGKILL of the signer 0.3 to 1.2 s after launch; the ledger files copied back to an earlier state;
  `fork()` of the running signer between two signatures and inside the key-update callback.
- **N4.** No fault injection. Inputs are the Bybit bytes, test-built transactions signed by Safe owners, mutated
  copies of those, and a mainnet corpus.

### 4.4 Environment

One rented machine, 2026-11-30 UTC: Vast instance 63249027, AMD EPYC 7B12, 64 cores allotted, Ubuntu 22.04
container, no KVM, 55 minutes, $0.19 (`torture/vast/vast_receipt.json`). Tool versions: QEMU 6.2.0,
swtpm 0.6.3, OpenSSL 3.5.9, Anvil 1.10.1, pyhsslms 2.0.0 and `slh-dsa` 0.2.5 are recorded in
`torture/results_vast/ENV.json`; the Cisco hash-sigs commit `77688282` in `torture/vendor/hash-sigs.commit` and
the N3 result file; Solidity 0.8.30 in `onchain_verify.json`; tpm2-tools 5.2 in the N2 result file. Lean 4.18.0
ran on a separate machine.

### 4.5 Evidence inventory

Three grades of evidence are kept apart throughout. "Independent reproduction" is used only for the first.

- **Independently rerun by the auditor:** compilation of both Lean files, from copies with the stated hashes
  (exit 0; 47 and 4 axiom reports). Nothing else. No test program was rerun, no gate verdict was re-evaluated and
  no signature was re-verified by anyone but the agents that produced them.
- **Recomputed from per-row records by the auditor, and equal:** N1, the N2 leaf logs, the N4 ordinary
  transactions, the 27 attacks, the 15 earlier mutants, the mainnet corpus, the Bybit bytes, on-chain gas, and
  the Lean counts.
- **Summary fields only, not recomputable from the bundle:** all of N3 LMS, N3 SLH-DSA, the N4 fuzz (0 of 5,999;
  604), and in N2 the refusal counts, the counter values and the TPM-kill arm. Two headline totals are in this
  grade: 0 reuse in 159,718 LMS signatures, and 0 of 5,999 mutants passing.
- **Exit codes carry no information.** The N1 to N4 programs print `pass` and exit 0 either way.
- **Two suites passed on a second attempt with a program edited on the machine.** `n2_vtpm.py` gained a session
  flush; `n3_lms.py` gained per-crash burn accounting and a changed pass criterion. The first versions of both
  programs and the relaunch commands are not in the bundle. The first N3 attempt's result file has
  `pass: false` and shows 0 reused leaves in all five kill arms, so the change did not turn a reuse into a pass.

## 5. Results

### 5.1 Summary

**6 of 6 validation suites completed with their specified outcomes, confirming both protected configurations and
documented unsafe negative controls.** For N1, N2 and N3 the specified outcome includes reuse in the
negative-control arms (section 4.2). Protected arms and counterexamples are listed side by side.

| Test arm | Class | Specified outcome | Result |
|---|---|---|---|
| N1 emulator kill, SQLite `synchronous=FULL` | protected | 0 reuse | 0 reused of 153,696 leaves, 1,392 kills, 116 guests |
| N1 emulator kill, `synchronous=NORMAL` | negative control | at least 1 reuse | **78,259 reused** of 844,435, in 116 of 116 guests |
| N2 rollback, TPM state inside the snapshot | negative control | reuse | **50 reused** of 50 signed after rollback |
| N2 rollback, TPM state outside | protected | 0 reuse | 0 reused; 50 of 50 refused |
| N2 two live clones, one outside TPM | unsupported mode; reported, not part of `pass` | none | **29 of 196 and 87 of 203 reused** |
| N3 LMS, crash and restart, five key shapes | protected | 0 reuse, at most one batch burned per crash | 0 reused in 159,718 signatures, 361 kills; largest burn 1,024 |
| N3 LMS, fork of the running signer, batch 1,024 | negative control | reuse | **30 leaves reused** |
| N3 LMS, same fork, batch 1 | protected | 0 reuse | 0 reused, 30 refused |
| N3 SLH-DSA and hybrid | protected | cross-verify | 86 of 86 verified across two implementations; 166 of 166 tampered rejected |
| N4 Bybit transaction, executed bytes | gate decision | BLOCK | BLOCK under three policies |
| N4 ordinary Safe transactions, test-generated | gate decision | record false blocks | 2,000 of 2,000 pass and execute; 0 false blocks |
| N4 mainnet corpus, other people's traffic | description, no outcome specified | none | 223 of 1,199 pass under a permissive policy |
| N4 attacks and mutants | gate decision | BLOCK | 27 of 27 blocked; 0 of 5,999 mutants pass |
| On-chain verification, local chain | measurement | cases match | 126 of 126 cases as expected; 749,371 to 2,233,470 verifier gas |
| Lean model v2 | proof of a model | compiles | exit 0, 47 theorems, no `sorry`, no added axioms |

"0 false blocks" and "223 of 1,199" belong together. The 2,000 ordinary transactions are built by the test to fit
the policy. The mainnet figure is what the same gate does with traffic it was not built around.

### 5.2 The counterexamples share one shape

Every reuse came from state that a crash, a rollback or a copy could rewind or duplicate. Each is an unsupported
mode in the table of section 5.3.

- **N1, database sync.** At `NORMAL` every guest reused leaves, up to 188 leaves rolled back in one kill. 978 of
  the first 1,276 kills rolled back a leaf that had already been released; the 12th kill of each stream is not
  counted by the analyzer, and the auditor's recount from the verify boot gives 1,070 of 1,392. The ledger's hash
  chain still verified on all 116 disks.
- **N2, virtual TPM in the snapshot.** The TPM counter went from 151 back to 101 with the rollback. 0 requests
  refused, 50 leaves reused. Sequential clones that each carry a TPM copy: 50 reused.
- **N2, two live clones on one outside TPM.** 29 reused of 196 released with no pause between check and
  increment; 87 of 203 with a 0.05 s pause. An NV counter only increments. It has no compare-and-swap, so
  check-then-increment is two steps and two signers interleave.
- **N3, ledger rollback without an outside counter.** 50 leaves signed twice with different messages. All 200
  signatures verify.
- **N3, fork of the running signer.** Batch 1,024: 30 leaves reused. Batch 1: 0 reused, 30 refused.

One more failure of a different kind:

- **N4, before the fix.** In an earlier local run 15 of 2,999 mutants passed the gate. All 15 were an approved
  transaction with different signature bytes that the Safe contract ignores.

![Figure 1. Leaf reuse measured in tests N1 to N3](ux/figures/fig_measured_n1_n3.png)

**Figure 1.** Leaf reuse in every arm of N1 to N3: protected arms above, unsupported modes below. Checked on
2026-11-30 UTC against `ux/figures/data/fig_measured_n1_n3.crosscheck.txt` and the result files; every count
matches. The figure's one-line definition of reuse is N3's. For N1 and N2 reuse is a leaf index released more
than once (section 4.1), and the N1 counts were also recomputed from per-row records.

### 5.3 Supported configuration and unsupported modes

**Supported, as tested.** One arrangement gave 0 reuse under both crashes and a fork of the running signer:

1. one leaf per counter step (batch 1);
2. a counter outside anything that can be snapshotted or cloned with the signer, stepped by compare-and-swap;
3. the ledger at SQLite `synchronous=FULL`, so the reservation is written and synced before the leaf is released;
4. the message fixed before the counter steps.

In the test that counter is a locked file on the same host. No hardware counter was tested. SP 800-208 goes
further and requires the key itself to be generated and used inside a hardware module. Batch 1,024 is supported
only where no copy of a running signer can exist: it gave 0 reuse under crash and restart, and reuse under fork.

**Unsupported modes. Documented negative controls.** Each violates a precondition above. None of them inherits
the no-reuse result; "0 reused in 159,718 signatures" is a statement about crash and restart of one signer.

| Configuration | Precondition violated | Measured | Class |
|---|---|---|---|
| SQLite `synchronous=NORMAL` | write and sync before release | 78,259 reused, 116 of 116 guests (N1) | UNSUPPORTED MODE, negative control |
| Ledger alone, no outside counter, files rolled back | counter outside the snapshot | 50 leaves signed twice (N3) | UNSUPPORTED MODE, negative control |
| TPM state inside the snapshot, or copied with each clone | counter outside the snapshot | 50 reused; 50 reused (N2) | UNSUPPORTED MODE, negative control |
| One TPM NV counter shared by two live clones | compare-and-swap; one live signer | 29 of 196 and 87 of 203 reused (N2) | UNSUPPORTED MODE, negative control |
| Fork of the running signer at batch 1,024 | one leaf per counter step | 30 leaves reused (N3) | UNSUPPORTED MODE, negative control |
| Callback that reports success and persists late | write before release | 25 reused in 6 kills (N3) | negative control for the test itself |

Where the supported conditions cannot be met, use SLH-DSA. The signature primitive keeps no persistent
leaf-index state, so there is none to rewind or copy; the cost is 7,856 bytes per signature against 1,452. The
custody system around it still keeps authorization and policy state, with the limits of section 2.3.

### 5.4 N1: emulator kill

Each stream is a Linux 5.15 guest under QEMU software emulation with its own ext4 disk, running the gate
unmodified (`torture/vendor/ledger_neuron_lens_gate.py`, sha256 `d187273c…`). The guest reserves a leaf in the
ledger and then prints it on the serial console. The host kills QEMU with SIGKILL 0.2 to 7 s after the first
release and boots the same disk again. A leaf printed in two boots is a reused leaf.

| Setting | Class | Streams | Kills | Leaves released | Reused | Streams with reuse |
|---|---|---:|---:|---:|---:|---:|
| FULL (the gate's own setting) | protected | 116 | 1,392 | 153,696 | 0 | 0 |
| NORMAL | UNSUPPORTED MODE, negative control | 116 | 1,392 | 844,435 | 78,259 | 116 |

- At `NORMAL`, 978 of the first 1,276 kills rolled back a released leaf, up to 188 leaves in one kill. The
  analyzer does not count the 12th kill of each stream; the auditor's recount from the verify boot gives 1,070 of
  1,392.
- The analyzer drops an unterminated last line. The auditor's recount adds 3 released at FULL, and 13 released
  and 11 reused at NORMAL. The conclusions do not change.
- FULL released 5.5 times fewer leaves over the same number of kills. Under emulation this is the price of the
  sync; it is not a hardware throughput figure.

**What N1 shows and what it does not.** QEMU runs a raw disk image with `cache=writeback`, and only the emulator
is killed. The host keeps every write the guest issued to its disk, flushed or not. What is lost is the guest's
memory and page cache.

- Shown: at `FULL` the ledger writes and syncs a reservation before it releases the leaf. At `NORMAL` it releases
  leaves whose reservation is still in the guest's page cache.
- Not shown: that a flush reaches stable storage. Loss of unflushed writes at a real power cut is not modelled. A
  missing write barrier, a drive that drops unflushed writes, and a drive that acknowledges a flush and loses the
  data would all pass this test.
- No physical power was cut. A block layer that discards unflushed writes at the cut (dm-log-writes replay, for
  example) would close the gap.

### 5.5 N2: TPM NV counter

swtpm 0.6.3, a software TPM 2.0, NV index defined `nt=counter`. Before each leaf the signer requires
`tpm_counter == base + ledger_counter`, increments the TPM counter, then reserves through the gate. A "signature"
here is the release of a leaf index.

| Arm | Class | Released | Reused | Notes |
|---|---|---:|---:|---|
| Rollback, TPM state inside the snapshot | UNSUPPORTED MODE, negative control | 200 | 50 | counter 151 to 101 with the rollback; 0 refused; chain verified |
| Rollback, TPM state outside | protected | 160 | 0 | 50 of 50 refused; 50 leaves burned to recover; then 10 signed |
| Sequential clone, each clone has a TPM copy | UNSUPPORTED MODE, negative control | 120 | 50 | |
| Sequential clone, one outside TPM | protected | 70 | 0 | second clone refused 50 of 50 |
| Signer killed 60 times, outside TPM | protected | 921 | 0 | 38 leaves reserved and never released |
| TPM process killed 60 times | protected | | | counter never read below a confirmed increment (248 confirmed) |
| Two live clones racing on one outside TPM, 20 s each | UNSUPPORTED MODE; reported, not part of `pass` | 196 / 203 | 29 / 87 | |

- The race arm shows the limit of the mechanism: an NV counter stops rollback and sequential clones and does not
  stop two live signers. Model: theorem 6b.
- The first attempt stopped in the kill arm on TPM session exhaustion, an availability finding described in
  section 5.9. The table is the second attempt, run with a program edited on the machine to flush sessions after
  each kill; the first attempt's log is kept as `n2_vtpm.attempt1.stdout.log` and its program version is not.
- The leaf logs were recomputed by the auditor. The refusal counts, the 151 to 101 counter values and the
  TPM-kill arm are summary fields only.
- Limit: the "outside" TPM is a second swtpm process whose state the snapshot does not touch. It stands in for a
  physical TPM, an HSM or another host. No hardware was used.

### 5.6 N3: real signatures

**LMS (RFC 8554 / SP 800-208).** Signer: Cisco hash-sigs `77688282`. Verifiers: hash-sigs and pyhsslms 2.0.0, an
independent pure-Python implementation. The leaf counter is stored in the gate's ledger. An outside counter, a
locked and fsynced file standing in for hardware, is stepped by compare-and-swap first. Reuse means one leaf
under two different messages, found by parsing the leaf index out of every released signature.

| Key | Signature bytes | Batch | Kills | Signatures | Reused | Largest burn in one crash | Leaves burned in total |
|---|---:|---:|---:|---:|---:|---:|---:|
| H10, W8 | 1,452 (1,456 with HSS prefix) | 1,024 | 1 | 219 | 0 | 0 | 0 |
| H15, W8 | 1,616 | 1,024 | 31 | 8,469 | 0 | 934 | 22,644 |
| H20, W8 | 1,776 | 1,024 | 150 | 144,757 | 0 | 1,024 | 78,727 |
| H10/H10 two-level | 2,964 | 1,024 | 150 | 5,278 | 0 | 1,024 | 86,970 |
| H10, W8 | 1,456 | 1 | 29 | 995 | 0 | 1 | 28 |

- Total: 0 reused in 159,718 signatures over 361 kills. Every signature verified in hash-sigs; pyhsslms verified
  all of them except H20, where it checked a sample of 5,000. 200 of 200 tampered signatures were rejected by
  both verifiers in every row.
- Batch 1,024 under frequent crashes burns more leaves than it signs: the two-level key released 5,278 signatures
  and burned 86,970 leaves. The kill rate is the test's, not a deployment's.
- An H10 key holds 1,024 leaves, so one batch of 1,024 is the whole key and the first kill ends that run.
- All five rows are the protected configuration under crash and restart. They say nothing about a rollback or a
  copy of the signer. Those arms are separate:

  | Arm | Class | Result |
  |---|---|---|
  | Callback reports success and persists late, batch 16, 6 kills | negative control for the test itself | 25 leaves reused, so the test does detect reuse |
  | Ledger files rolled back, no outside counter | UNSUPPORTED MODE, negative control | 50 leaves signed twice; all 200 signatures verify |
  | Ledger files rolled back, with the outside counter | protected | 0 reused in 200 |
  | Fork of the running signer, batch 1,024 | UNSUPPORTED MODE, negative control | 30 leaves reused, 0 refused |
  | Fork of the running signer, batch 1 | protected | 0 reused, 30 refused |
  | Fork inside the callback, between counter step and release, batch 1 | protected, see theorem 1b | 0 reused, 29 refused; one signature produced twice, same leaf and same message, because the message is fixed before the counter steps |

- Evidence: every N3 LMS figure is a summary field. The released-signature log is not in the bundle, so the
  counts cannot be recomputed.
- Three records in the passing run that the summary does not explain:
  - Its output starts with `update failed: BUDGET_CAP_EXCEEDED`. The ledger refused one counter advance, the
    signer's update callback returned failure, and the library then refuses to sign. Which arm produced it is not
    recorded. It is a refusal, not a release.
  - The two-level arm has 150 kills, 91 logged process starts and 90 crashes that burned leaves. A start is
    logged after the key loads (median 0.64 s for this key) and a kill comes 0.3 to 1.2 s after launch, so a kill
    during key load logs no start. That is the likely cause; no per-kill record confirms it.
  - Burn per crash is measured between consecutive starts, so each arm's last crash is left out. The first H10
    row prints burn 0 while 804 leaves were reserved and never released.
- Signing median 2.9 to 5.8 ms; 13 ms at batch 1. Key generation 0.06 s (H10), 1.4 s (H15), 43 s (H20, 128
  threads).
- First attempt: same data pattern, 0 reuse everywhere, but `pass: false`. The check compared the gap between two
  released leaves with 1,024, and a gap can span several crashes. The second attempt measures the burn of each
  crash. The first attempt's result is kept in `n3_lms_attempt1/` and shows 0 reused leaves in all five kill
  arms, so the changed criterion did not turn a reuse into a pass. The program was edited on the machine between
  the attempts and its first version is not in the bundle.
- Limit: the outside counter is a file, and the signer is software in front of a counter. SP 800-208 requires
  stateful keys to live inside a hardware module; this test is not that arrangement.

**SLH-DSA (FIPS 205) and hybrid.** OpenSSL 3.5.9, built on the machine from the release tarball, and the
pure-Python `slh-dsa` 0.2.5. Pure interface, empty context.

| Set | Signature bytes | OpenSSL signs, Python verifies | Python signs, OpenSSL verifies | Tampered rejected by both |
|---|---:|---:|---:|---:|
| SHA2-128s | 7,856 | 40 / 40 | 2 / 2 | 82 / 82 |
| SHA2-128f | 17,088 | 40 / 40 | 4 / 4 | 84 / 84 |

- Hybrid secp256k1 ECDSA + SLH-DSA-128s, 7,921 bytes: 40 of 40 valid accepted; 40 of 40 rejected with the ECDSA
  half tampered, 40 of 40 with the hash half tampered, 39 of 39 with either half taken from another message.
- Signer killed mid-signature, 120 attempts per set: every complete signature verified in both implementations
  (77 and 105); the one partial output did not verify. Nothing on disk changes between signatures.
- OpenSSL command-line medians, each including a process start: 128s sign 674 ms, 128f sign 38 ms, verify 9.7 ms.

### 5.7 N4: raw-byte authorization gate

Gate: `torture/n4_decoder/safe_tx_gate.py`, standard library only, sha256 `eadea069…`.

**Scope, stated first.** The gate checks the bytes of an executed transaction. It was not tested as a check on a
signing request before signing, and no decoder for a signing request exists. The result shows what the gate does
with bytes that were already signed and submitted. It does not show that a signer using this design would have
been stopped before signing. The gate does not simulate storage writes: the Bybit bytes are refused because they
are a delegatecall to an unlisted target.

The result is a decision, not prevention. The outer transaction exists only after the owners have signed, and
anyone holding three signatures can broadcast it from another machine. The gate's cap window and Safe nonce are
in memory, its clock is an argument, and its default policy skips the owner-signature check; section 2.3
lists these. The auditor read all 574 lines of the gate and found no input that passes and should not, within
its stated policy. That is a reading, not a test.

**The real Bybit transaction.**

- Raw bytes of mainnet transaction `0x46deef0f…7882` fetched from three public endpoints, which agree. Their
  Keccak-256 equals the transaction hash.
- Sent unchanged to a chain-id-1 Anvil holding the real mainnet bytecode of the Safe proxy, its 1.1.1 master
  copy, the delegatecall target and the new implementation: same transaction hash, status 1, slot 0 changes from
  the master copy to the new implementation, and `getOwners()` then reverts.
- Safe storage was reconstructed with the three recovered signers as the only owners (threshold 3, nonce 71). The
  real Safe had more owners, and its token balances are not reproduced.
- The gate recomputes the SafeTx hash from the bytes and it equals the hash the Safe emitted on mainnet.
- Verdict: BLOCK (`DELEGATECALL_UNLISTED_TARGET`) under three policies, including one that allowlists both
  addresses in the transaction and one that lists the target as a token.

**Live Safe 1.3.0 on Anvil**, with real Safe, proxy factory, MultiSend and WETH bytecode from mainnet.

- Ordinary: 2,000 of 2,000 passed the gate and executed (687 native transfers, 918 ERC-20 transfers, 395
  batches; three envelope types; ECDSA, `eth_sign` and approved-hash signatures). False blocks: 0. The gate's
  SafeTx hash equals the library's and the contract's on all 2,000. Each of the 12 recipients' on-chain balances
  equals the sum the gate decoded. These transactions are generated by the test.
- Attacks: 27 of 27 blocked with the expected reason. 24 carry three valid owner signatures. The other 3 are
  signature attacks by design: only two owner signatures, three signatures from non-owners, and a replay at a
  stale Safe nonce. Run without the gate, 21 executed and 20 changed state: implementation, owners, threshold,
  module, guard, fallback handler, funds, allowance.
- Mutation fuzz: 0 of 5,999 mutants passed. The Safe contract would have executed 604 of them. Both are summary
  fields; the mutant rows are not in the bundle.
- Cap over time: three 30-unit transfers pass, the fourth and fifth are blocked, one passes after 24 h; same for
  native ETH and for WETH with zero native value.

**Mainnet corpus.** 1,200 direct `execTransaction` calls selected from a scan of blocks 26,521,858 to
26,524,097. 88 `ExecutionSuccess` logs in that range were skipped: 39 not direct calls, 14 of another transaction
type, 35 in transactions with more than one such log. The gate ran with `safe_nonce=None`, so owner signatures
were not checked here and the pass counts are policy-only.

- 1,199 decode under the strict rules; 1 has trailing bytes after the calldata and is refused.
- 1,199 of 1,199 recomputed SafeTx hashes equal the hash in the Safe's `ExecutionSuccess` event.
- With every paid address treated as allowlisted and no caps, 223 pass. 517 pass if a non-zero `value` field on a
  delegatecall to MultiSendCallOnly is tolerated; 294 real transactions carry one. The rest are contract calls,
  delegatecalls to other libraries, gas refunds and owner changes. This describes live traffic. It is not a
  false-block rate, since the owners' intent is unknown. It does show how narrow the tested
  policy surface is: native transfers and ERC-20 `transfer` calls to listed recipients, alone or inside a
  call-only batch. Allowlisting alone does not make the rest acceptable. Gas refunds, owner and other control
  changes, delegatecalls to any library but the listed call-only one, and contract calls other than a token
  transfer are refused by rule, whatever addresses are listed.

### 5.8 On-chain verification gas

Solidity 0.8.30 verifiers on a local Anvil 1.10.1 chain, 30,000,000 block gas limit, 32-byte messages, gas read
from transaction receipts. 126 of 126 cases gave the expected result: 24 valid cases accepted, 102 invalid
inputs rejected, 0 reverts. The set includes the 56 NIST ACVP sigVer sample cases for SHA2-128s and 128f. A
second run on another machine gave the same gas summary.

| Scheme | Signature bytes | Verifier gas, min to max | Whole transaction, median | Intrinsic and calldata, median | 10/40 floor, median |
|---|---:|---:|---:|---:|---:|
| ECDSA `ecrecover` | 65 | 3,357 | 51,499 | 23,620 | 27,550 |
| LMS H10 W8 | 1,452 | 1,159,222 to 1,372,657 | 1,337,803 | 46,910 | 85,775 |
| LMS H15 W8 | 1,612 | 1,019,055 to 1,517,058 | 1,342,534 | 49,536 | 92,340 |
| SLH-DSA-SHA2-128s | 7,856 | 749,371 to 813,608 | 947,022 | 148,992 | 340,980 |
| SLH-DSA-SHA2-128f | 17,088 | 2,191,109 to 2,227,609 | 2,530,902 | 296,304 | 709,260 |

- A verifying transaction costs 18 times (128s), 26 times (LMS) and 49 times (128f) the `ecrecover` transaction,
  and 3.2%, 4.5% and 8.4% of the 30M block.
- SLH-DSA-128s is 5.4 times larger than LMS H10 W8 and cheaper to verify. Execution gas, not calldata, sets the
  cost: the live 10/40 calldata floor was below the gas used in every verifying transaction.
- The table covers the 32-byte-message cases. Valid NIST ACVP 128f cases with other message lengths reach
  2,233,470 verifier gas and 2,668,296 per transaction, 8.9% of the block.
- The 24 valid cases are 21 signatures and 3 baseline calls that carry calldata and verify nothing.
- Limits: the contracts are unaudited. `LmsVerifier` checks one signature and does not track used leaves. LMS H20
  was not run. The proposed 64/64 calldata floor (EIP-7976, not live) was not computed. These are local-chain
  costs, not mainnet costs, and they do not show that a verifier is deployed anywhere.

![Figure 2. Signature sizes and Ethereum calldata gas for hash-based schemes](ux/figures/fig_signature_sizes.png)

**Figure 2.** Signature sizes from the standards, and calldata gas for the signature bytes alone. The figure's
ECDSA baseline is the 64-byte (r, s) pair; the `ecrecover` row above uses the 65-byte recoverable form. Calldata
is not the whole cost: the verifier gas in the table above is larger in every case. Re-read against the result
files on 2026-11-30 UTC; the median verifier gas in its caption matches `onchain_verify.json`.

### 5.9 Availability finding: TPM session exhaustion

This is a resource-exhaustion finding. It is separate from leaf-reuse safety and is not counted with the reuse
results.

- **What happened.** The first N2 attempt stopped in the kill arm. Its log shows 53 `Esys_StartAuthSession`
  failures, with the TPM error code cut off.
- **Diagnosis, not a measurement.** A signer killed in the middle of a TPM command leaves its auth session
  loaded in the TPM, and after enough kills the session slots run out. The support for this is that flushing
  sessions after each kill made the arm pass. The session table was not inspected.
- **Consequence.** Whoever can kill the signer repeatedly can stop all signing. No reuse was recorded in that
  state, and none was measured: the attempt wrote no result file.
- **Required invariant.** Session exhaustion and cleanup must fail closed. A failed TPM command ends in a
  refusal, releases no leaf and leaves the allocation state unchanged. Cleanup moves neither the TPM counter nor
  the ledger counter.
- **What the code does.** Every TPM call raises on failure. The counter read and the increment both come before
  the reservation and the release, so a failed command releases nothing. A failure after the increment and
  before the reservation leaves the TPM one ahead: one burned leaf, recovered by advancing the ledger only.
  `tpm2_flushcontext` does not touch the NV counter.
- **What was tested.** The second attempt, with a flush after each kill: 60 kills, 921 leaves released, 0 reused,
  38 reserved and never released, chain verified. No arm holds the TPM in the exhausted state and counts
  refusals, so the invariant is argued from the code path, not measured.
- **Open.** The flush is run by the test harness between kills. A deployed signer has to do it itself, and who
  is allowed to flush another process's sessions was not examined.

## 6. Related Work and Implications

Sources are the standards and reports with a row in `ux/sources/CHAIN_FACTS.md`. No systematic literature review
was done.

### 6.1 What is reproduced

- **State reuse is the known hazard of stateful hash-based signatures.** RFC 8554 defines LMS and HSS; SP 800-208
  approves them and requires key generation and signing inside hardware modules that do not export the key
  (rows F2.1 to F2.3, F5.1). Our negative controls reproduce the hazard on running code: every arrangement that
  let state be rewound or copied reused leaves.
- **A hash chain does not give freshness.** The chain check passed on every disk and ledger that reused leaves.
- **The Bybit transaction.** Its raw bytes, replayed unchanged on a local chain holding the mainnet bytecode,
  give the same transaction hash and the same change to storage slot 0 that the forensic reports describe
  (rows A4.2, A4.3).
- **On-chain authorization hooks already exist: Safe guards.** Since v1.3.0 a Safe can install a transaction
  guard whose `checkTransaction` sees `to`, `value`, `data` and `operation` before execution (row A3.3;
  `GuardManager.sol`). Safe's own repository carries an example, `DelegateCallTransactionGuard`, a `BaseGuard`
  that reverts a delegatecall to any target but one allowed address:
  `require(operation != Enum.Operation.DelegateCall || to == ALLOWED_TARGET, "This call is restricted")`
  (fetched 2026-11-30 UTC from `safe-global/safe-smart-account`, saved as
  `ux/sources/src/safe_example_DelegateCallTransactionGuard_main.sol`; the v1.4.1 copy has the same check). A
  guard runs on chain, so it binds whoever broadcasts: tier 2. The delegatecall rule our gate applied to the
  Bybit bytes is this rule, evaluated off chain. It is established background, not a contribution of this paper.
  Two limits of guards from the same sources: owners can replace or remove a guard through a Safe transaction
  (row A3.8), and before v1.5.0 a transaction guard does not see module transactions (row A3.4).
- **Signature sizes** match the standards: 1,452 bytes for LMS H10 W8, 7,856 and 17,088 for SLH-DSA-SHA2-128s and
  128f (rows F1.1, F2.1). Figure 2.

### 6.2 What is added

- **Negative results stated as theorems and as measurements, mapped to each other.** The correspondence table
  ties each proof to the code that resembles it, the faults that code was put through, and the deployment
  restriction the proof assumes.
- **The compare-and-swap boundary on a TPM NV counter.** A monotonic counter with separate read and increment
  stops rollback and sequential clones and does not stop two live signers (29 and 87 reused; theorem 6b). A
  compare-and-swap does, at one leaf per step (theorem 6a).
- **Batch reservation is crash-safe and clone-unsafe**, with numbers for both and a theorem for every batch size.
- **What the off-chain raw-byte experiments add to the guard background.** Not the delegatecall rule. They add
  a decoder that works from raw signed bytes with no chain access, checked against 1,199 mainnet transactions;
  policy a single-address delegatecall guard does not carry (per-asset caps over a window, recipient time-locks,
  batch unpacking with a check on every inner call); and a statement of why the off-chain position is weaker:
  tier 3, a decision and not prevention (section 2.3). No guard was deployed or tested here.
- **A byte-level gate measured against the contract it guards.** The Safe contract would have executed 604 of
  5,999 mutants that the gate refused; an earlier gate version passed 15 of 2,999, all differing from an
  approved transaction only in signature bytes the contract ignores.
- **Verification gas in Solidity** for LMS and SLH-DSA with NIST sample vectors. Published timings we found
  cover signing and verification off chain (rows F6.1 to F6.4), not contract gas.
- **Session exhaustion** as a way to stop a TPM-backed signer by killing it.

### 6.3 Implications

1. **Write, then release.** A leaf leaves the signer only after its reservation is written and synced.
2. **Order is not freshness.** A hash chain over the ledger cannot detect rollback.
3. **The counter lives outside what can be rewound or copied.**
4. **Check and step must be one move.** Otherwise two live signers interleave.
5. **Batch size trades crash cost for clone safety.** Batch 1,024 bounds a crash at 1,024 burned leaves and
   reuses leaves when the live lease is copied. Batch 1 costs 13 ms per signature against 2.9 to 5.8 ms.
6. **The verdict is a function of bytes and policy.** The requester's text never reaches it.
7. **The gate must be stricter than the contract.**
8. **The gate's own state needs the same care as the signer's.** Its cap window, nonce and clock are in memory
   or supplied by the caller.
9. **Protection lives where enforcement lives.** A rule checked only off chain does not survive a compromised
   host or a broken native signature scheme.

For a stateful signer this leaves two deployable shapes. Either signing happens inside the module that owns the
counter. Or the signer runs at one leaf per step against an atomic compare-and-swap counter outside every
snapshot, with the message fixed before the swap. Where neither is available, SLH-DSA has no persistent leaf-index
state in the signature primitive, at 7,856 bytes per signature against 1,452. The surrounding custody system
still maintains authorization and policy state.

### 6.4 What remains unbuilt

A wallet. A decoder for signing requests (EIP-712 `SafeTx`), which is what would let the gate act before a
signature exists. A guard contract, which is what would make a refusal binding against a compromised host.
Persistent, clock-safe state for the gate. A signer inside a hardware module. Anything for Bitcoin, Solana,
Cosmos or Sui. The companion document describes the intended design and lists the work that needs outside
hands.

## 7. Limitations and Artifact Availability

### 7.1 Limitations

**Scope of the tests**

- Software only. No hardware security module, physical TPM or real power cut. N2 uses a software TPM. The N3
  outside counter is a file on the same host. N1 kills an emulator.
- N1 shows write-before-release ordering. Loss of unflushed writes below the guest is not modelled. A missing
  write barrier, a drive that drops unflushed writes and a drive that acknowledges a flush and loses the data
  would all pass.
- The only arrangement with 0 reuse under a live fork is batch 1 with a compare-and-swap counter, and that
  counter is a file. No hardware counter was tested.
- The gate was tested on executed bytes, as a decision. It was not tested before signing and it prevents nothing
  by itself (section 2.3).
- The gate's cap window and nonce are in memory, its clock is an argument, and its default policy skips the
  owner-signature check. No test restarts the gate or moves the clock.
- The 2,000 ordinary transactions are built by the test to fit the policy. Only the mainnet corpus and the Bybit
  transaction are other people's bytes.
- Ethereum Safe transactions only. Bitcoin regtest and a Solana local validator were not run.
- The session-exhaustion invariant is argued from the code path, not measured.

**Scope of the proofs**

- The theorems are about a model. Byte-level decoding, signature-threshold checks, the sliding cap window,
  persistence of gate state, a clock and lost writes are not modelled.
- Nothing links a theorem to a line of code except the tests in section 3.4.

**Evidence chain** (from the audit)

- N3 LMS, N3 SLH-DSA and the N4 fuzz rest on summary fields; the released-signature log and the mutant rows were
  not kept.
- N2 and N3 passed on a second attempt with programs edited on the machine; the first versions and the relaunch
  commands are not in the bundle.
- Exit codes carry no pass information.
- Three records in the passing N3 run are unexplained or only partly explained (section 5.6).
- `BUNDLE.sha256` is unsigned, sits in the same writable folder and is git-ignored. `ux/` is outside it. 38
  files under the hashed folders are not listed (10 `.pyc`, 28 under `vendor/hash-sigs/.git/`).
- The mainnet bytecode fixtures were fetched at tag `latest` with no block number, and the Anvil binary is not
  in the bundle.
- Not checked by the audit: gate verdicts were not re-run, fixture bytes were not compared with live mainnet, no
  signature was re-verified, and the Solidity verifiers were not reviewed.

**Contracts and costs**

- The verifier contracts are unaudited. `LmsVerifier` checks one signature and does not track used leaves. LMS
  H20 was not run on chain. Costs are local-chain costs, not mainnet costs.

**Sources**

- The Bybit report quotes in section 2.5 were re-checked verbatim against the live pages; the pages are not
  archived in the bundle.
- The MultiSend library addresses used by the tests were checked against Safe's deployment records
  (`safe-global/safe-deployments`, branch `main`, fetched 2026-11-30 UTC, saved as
  `ux/sources/src/safe_deployments_*.json`): MultiSendCallOnly 1.3.0 `0x40A2aCCbd92BCA938b02010E17A5b8929b49130D`,
  MultiSendCallOnly 1.4.1 `0x9641d764fc13c8B624c04430C7356C1C7C8102e2`, MultiSend 1.3.0
  `0xA238CBeb142c10Ef7Ad8442C6D1f9E89e07e7761`. All three match the canonical mainnet entries. The fetch is not
  pinned to a commit.
- Other source rows read through a summarising fetch are listed in section (e) of the capability matrix and are
  still to be re-checked before any of them is quoted.
- No comparison with any existing wallet is made anywhere in this paper.

### 7.2 Artifacts

All paths are relative to `results/omni_wallet_formal_1226/`.

| What | Where |
|---|---|
| Hash list for the test and model files (1,004 entries) | `BUNDLE.sha256` |
| Test results, full account | `torture/RESULTS.md`, with corrections in `ERRATA.md` |
| Result files per suite, and the hash list written on the machine (648 files) | `torture/results_vast/`, `torture/results_vast/result.sha256` |
| Test programs | `torture/n1_powercut/`, `torture/n2_vtpm/`, `torture/n3_sigs/`, `torture/n4_decoder/`, `torture/onchain_verify/` |
| Environment, spend and teardown | `torture/results_vast/ENV.json`, `torture/vast/vast_receipt.json` |
| Lean model v2 and log | `lean/OmniWalletFormal_v2.lean` (sha256 `7bc0ba05…`), `lean/lean_verify_v2.log` |
| Lean addendum and log (not in `BUNDLE.sha256`) | `lean/ConcurrentCounterAddendum.lean` (sha256 `72080a53…`), `lean/lean_verify_concurrent_addendum.log` |
| Audit of the model v1 | `audit_craig_work/` |
| Audit of the bundle, with the recompilation of both Lean files | `audit_craig_work_torture/AUDIT_TORTURE_BUNDLE.md` |
| Source rows for chain facts and standards | `ux/sources/CHAIN_FACTS.md` |
| Capability matrix | `ux/CAPABILITY_MATRIX.md` |
| Earlier single-document draft, superseded by this paper and its companion | `PAPER_DRAFT_v3.md` |

`ERRATA.md` lists the lines of `RESULTS.md` and of the matrix that this paper supersedes. Those two files are
left as hashed.

## Appendix A. Theorem and axiom inventory

### A.1 Model v2: 47 theorems, 47 axiom reports

The file declares 47 theorems and the log (`lean/lean_verify_v2.log`) has one axiom report for each. There is no
46: an earlier count read only the lines that say "depends on axioms" and missed `batch_init_safe`, whose line
says "does not depend on any axioms".

| Part | Theorems | Count | Axioms reported |
|---|---|---:|---|
| 1a | `hw_safe_preserved`, `hw_reachable_safe`, `hw_counter_zero_leaf_reuse` | 3 | `propext`, `Quot.sound` |
| 1b | `split_safe_preserved`, `split_reachable_safe`, `split_cold_zero_leaf_reuse` | 3 | `propext`, `Quot.sound` |
| 1b | `split_live_restore_reuses_leaf` | 1 | `propext` |
| 2a | `batch_safe_preserved`, `batch_reachable_safe`, `batch_zero_reuse_and_bounded_burn` | 3 | `propext`, `Quot.sound` |
| 2a | `batch_init_safe` | 1 | none |
| 2b | `batch_live_restore_reuses_leaf` | 1 | `propext` |
| 2c | `batch_obs_safe_preserved`, `batch_obs_reachable_safe`, `batch_observed_restore_zero_reuse` | 3 | `propext`, `Quot.sound` |
| 3 | `valid_after_sign`, `sw_chain_always_verifies`, `sw_rollback_reuses_leaf` | 3 | `propext`, `Quot.sound` |
| 4, single call | `custody_fail_closed_decode`, `custody_blocks_delegatecall`, `custody_blocks_impl_slot_write`, `custody_blocks_self_call`, `custody_blocks_unrecognised_calldata`, `custody_blocks_unlisted_token_contract`, `custody_blocks_token_call_with_native_value`, `custody_blocks_unlisted_token_recipient`, `custody_blocks_unlisted_native_recipient`, `custody_blocks_native_transfer_to_token_contract`, `custody_enforces_token_cap`, `custody_enforces_native_cap`, `custody_enforces_timelock_token`, `custody_enforces_timelock_native`, `custody_invariant_to_hijacked_ui` | 15 | `propext`, `Quot.sound` |
| 4, audit finding C | `custody_zero_value_call_to_listed_contract_not_exempt`, `custody_rejects_audit_counterexample`, `custody_rejects_audit_counterexample_cap_alone`, `custody_rejects_audit_counterexample_lock_alone`, `custody_approves_conforming_token_transfer` | 5 | `propext`, `Quot.sound` |
| 4, caps over a sequence | `approve_token_within_cap`, `approve_native_within_cap`, `commitSpend_preserves_caps`, `stepLedger_preserves_caps`, `runLedger_preserves_caps` | 5 | `propext`, `Quot.sound` |
| 4, batch | `evalBatch_preserves_caps`, `evalBatch_blocks_inner_delegatecall` | 2 | `propext`, `Quot.sound` |
| 5 | `planck_freeze_cannot_bypass_ledger`, `planck_freeze_always_denies` | 2 | `propext`, `Quot.sound` |
| | **Total** | **47** | 44 on both, 2 on `propext` alone, 1 on none |

`propext` and `Quot.sound` are axioms of Lean's core. No theorem uses `Classical.choice` or `sorryAx`.

### A.2 Addendum: 4 theorems, 4 axiom reports

| Part | Theorems | Count | Axioms reported |
|---|---|---:|---|
| 6a | `cas_safe_preserved`, `cas_reachable_safe`, `cas_counter_zero_leaf_reuse` | 3 | `propext`, `Quot.sound` |
| 6b | `check_then_increment_reuses_leaf` | 1 | `propext` |
| | **Total** | **4** | 3 on both, 1 on `propext` alone |

Log: `lean/lean_verify_concurrent_addendum.log`. Across both files: 51 theorems, 51 axiom reports, 47 on both
axioms, 3 on `propext` alone, 1 on none.

## Appendix B. Six-chain capability matrix: summary

The full matrix is `ux/CAPABILITY_MATRIX.md` (design, v0.3; chain facts as of 2026-11-29, each cited to a row of
`ux/sources/CHAIN_FACTS.md`). It is a survey of what each chain can enforce, not a test result. Tiers are those
of section 2.2. A dagger (†) means the chain's mechanism is live but the contract or program that would use it
is not confirmed to exist and would have to be written.

| Chain family | Hash-based signing | Allowlist | Velocity cap | Time-lock | Under H2 |
|---|---|---|---|---|---|
| Ethereum mainnet | 2† | 2† | 2† | 2 for module transactions; owner-signed 2† | protected only in a contract account with no ECDSA owner, upgrade key or EIP-7702 delegation; every externally owned account exposed |
| Ethereum L2s | 2† | 2† | 2† | 2† | as mainnet; EVM-equivalent L2 rules not confirmed |
| Bitcoin | 3 | 3 | 3 | **1** | not protected: no specified hash-based route; time-locks delay a thief |
| Solana | 2† | 2 on the spending-limit path; 3 for threshold proposals | same | 2 on threshold proposals | not protected today |
| Cosmos SDK chains | 3 | 1 for a grantee key where authz is enabled; own key 3 | 3 | 3 | not protected |
| Sui | 3 | 3 | 3 | 3 | not protected today |

No chain in the table verifies a hash-based signature natively, and no deployed hash-based verifier contract was
confirmed. Seven rows of the source file are not confirmed, eleven items were not looked up, and twenty rows
read through a summarising fetch are still to be re-checked before they are quoted; section (e) of the matrix
lists them. The companion document carries the chain-by-chain consequences.

![Figure 3. Who enforces each protection today, by chain](ux/figures/fig_enforcement_tiers.png)

**Figure 3.** Enforcement tier per chain family and protection, from the matrix. Re-read on 2026-11-30 UTC: the
cells match section (a) of the matrix and the gas figures in its footnote match `onchain_verify.json`.
