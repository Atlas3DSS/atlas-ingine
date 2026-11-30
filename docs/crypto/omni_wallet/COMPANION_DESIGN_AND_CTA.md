# Atlas Omni Wallet: Design, Six-Chain Survey and Open Engineering Call

> Companion to `PAPER_MAIN.md` (work item #1226, 2026-11-30 UTC).
> This document is design and survey. Nothing in it is built unless it says so. Measurements, proofs and their
> limits are in the paper; where a number appears here it is quoted from there.

## What this document holds

1. The wallet design the experiments in the paper were run for: the idea, the threat hypotheticals, the
   architecture and the signing interface.
2. A deployment roadmap: browser extension, desktop custody host, mobile co-signer.
3. An overview of what six chain families can enforce today.
4. Five pieces of work that need people outside this project.

Status in one line: no chain adapter, signing-request decoder, guard contract or production signer exists. Test
code exists for a raw-transaction gate for an Ethereum Safe and for two unaudited verifier contracts. Sources:
`ux/ARCHITECTURE.md` v0.2, `ux/UX_SPEC.md` v0.2, `ux/CAPABILITY_MATRIX.md` v0.3.

## 1. The idea, and three hypotheticals

A transaction arrives like a sealed box with a label on it. The label is whatever the requesting website,
application or agent says the transaction does. The wallet ignores the label, X-rays the box by decoding the raw
bytes itself, and shows the X-ray with the label beside it. The host refuses the box when its rules say so.

Two rules follow. Sign with hash-based signatures. Decide what may be signed from the raw bytes, by fixed rules,
never from what the requester says.

H1, H2 and H3 are premises to design against. This project reports no break of any deployed scheme, and nothing
below depends on H1 or H2 being true. For concrete context on H1: an unreviewed one-page proof circulated in
November 2026 ("Cubic Decoding for Ternary-Error LWE at `2^(o(n / ln ln n))` Time", citing Kothari et al. §§4.2
and 4.4) claims deterministic sub-exponential recovery for ternary-error LWE (`e in {-1, 0, 1}^m`, prime
`q = n^(kappa + o(1))`, `m = ceil(n (ln ln n)^(2+eps))` independent uniform rows). We have not independently
verified that note, and its restricted assumptions do not break standardised Module-LWE schemes (ML-KEM, ML-DSA),
which use fixed sample budgets and wider error distributions. Because neither our hash-based custody path
(SP 800-208 LMS/XMSS, FIPS 205 SLH-DSA) nor our 51 Lean 4 state-machine theorems depend on LWE or any lattice
assumption, the architecture is structurally orthogonal to algebraic attacks on LWE variants.

| | H1 | H2 | H3 |
|---|---|---|---|
| Premise | AI-assisted cryptanalysis weakens lattice schemes (ML-KEM, ML-DSA, Falcon). ECDSA and RSA hold | Classical ECC and RSA fall, and lattices fall. Unstructured hash-based and information-theoretic primitives remain | No cryptographic break. The endpoint, interface or agent is hijacked |
| ECDSA, Ed25519, Schnorr | hold | out | not attacked |
| Lattice schemes | out | out | not attacked |
| Hash-based signatures (SLH-DSA, LMS) | hold | hold | not attacked |
| Hybrid ECDSA + hash-based, both must verify | holds | holds on the hash half | not attacked |
| Key exchange and public-key encryption | classical key establishment under the stated assumptions | **not solved**: this work provides no hash-only replacement | not attacked |

"Hash-based" is one assumption, not zero: everything in that row falls with the hash function. No
information-theoretic primitive is used or tested in this work.

### What the design addresses, and what it does not

**Addressed: signing and custody.**

| Part | H1 | H2 | H3 |
|---|---|---|---|
| Decoder and gate, before any signature | holds | holds if the approval path uses no broken scheme | the control for H3; tested on executed bytes only (N4) |
| Signer verified by the chain or a contract (tier 1 or 2) | holds | holds if no native-scheme key can act beside the contract | holds if keys on the host cannot remove the contract |
| Signer co-signed off-chain (tier 3) | holds | **out**: the chain accepts a forged native signature | does not hold if the wallet host is compromised |

**Not solved.**

- **Key exchange and encryption (KEM).** This work provides no hash-only replacement for key exchange or
  public-key encryption under H2. Nothing here replaces ML-KEM. Transport to an exchange and encrypted key backup are outside the design; backups
  can stay symmetric.
- **Public keys already exposed on-chain.** If a key's own scheme breaks, no front end protects funds behind a
  public key the chain has already seen.
- **Chains with no hash-based route.** Under H2 a hash-based signature protects funds only where the chain or a
  contract on it verifies that signature. No chain family in section 5 does so natively today, and no deployed
  hash-based verifier contract was confirmed.
- **Outside the design:** token contracts' admin keys, consensus and validator signatures, bridge security.

![Figure C3. Three hypotheticals: what holds, what is out, what is not addressed](ux/figures/fig_hypotheticals.png)

**Figure C3.** The two tables above as one picture. Re-read on 2026-11-30 UTC after its rebuild: the subtitle
says tests N1 to N4 have run and what they measured, and the key-exchange cells read "classical key
establishment" and "not provided by this work", as in the tables.

### H3 in practice

The reference case is the Bybit transaction of 21 February 2025; the paper gives the chain data and the report
quotes (its section 2.5). The paper separates two adversaries that H3 lumps together: one who controls the
request and the screen, and one who controls the signing host. The decoder and gate answer the first. Only
enforcement off the host answers the second: the tiers in section 2.

Rule 6 below, "a model may explain, never decide", has an internal origin as well: memo #1225 records that in
our own test V0B6JThW only host-checked invariants held and unchecked content was admitted. That is one sentence
in a memo; the test's files are not in this bundle.

## 2. Architecture

### 2.1 Five layers, one direction

```
request ─► 1 intake ─► 2 chain adapter ─► 3 independent decoder ─► 4 gate ─► 5 signer ─► chain
           bytes + label   read-only state     Unified Intent Record     PASS / HOLD / BLOCK
```

1. **Intake** splits a request into raw bytes and a label (everything the requester says about it).
2. **Chain adapter** fetches what decoding needs, read-only.
3. **Decoder** turns bytes into one record shape for every chain. It never receives the label. Bytes it cannot
   fully explain are a BLOCK.
4. **Gate** applies fixed rules: allowlist, per-asset velocity cap, time-lock, control-change refusal,
   decode-complete, counter-fresh. Each decision is a hash-chained receipt. No model sits in this path.
5. **Signer.** Phone: stateless SLH-DSA with an ECDSA hybrid, safe to restore from backup. Vault: an LMS key
   generated and used inside a hardware module that does not export it, as SP 800-208 requires, with the ledger
   in front as reservation journal and gate.

"Control change" is the Bybit class: anything that changes who can move funds later, even if nothing moves now.
On EVM that includes a delegatecall from a multisig to an unlisted target, implementation changes, and Safe guard,
module, owner, threshold and fallback-handler changes.

![Figure C1. One path from request to chain](ux/figures/architecture.png)

**Figure C1.** The five layers and the signing view. Re-read on 2026-11-30 UTC after its rebuild. The vault
signer box now matches `ARCHITECTURE.md` v0.2: the LMS key is made and used in a hardware module.

### 2.2 Three enforcement tiers

| Tier | Who enforces | Survives a compromised wallet host | Survives a broken native signature scheme |
|---|---|---|---|
| 1. Native | The chain's consensus rules | yes | depends on the rule; a native signature check does not |
| 2. Smart account | A contract or program on the chain | only if keys on that host cannot remove or route around it | only if no native-scheme key can act beside it |
| 3. Off-chain co-signing | Our gate, in front of a native-scheme key | no | no |

Tier 2 counts under H2 only if the account accepts only the hash-based signature, no native-scheme key can
upgrade the account or verifier, and no second authorisation path skips the contract. An Osmosis smart account
fails the last condition: the classic key signs unless the authenticator is selected.

### 2.3 What the tests say about the signer and the gate

Quoted from the paper, which has the conditions and limits:

- A stateful LMS signer reused 0 leaves only as one signer under crash and restart, or at one leaf per counter
  step against a compare-and-swap counter outside the snapshot (in the test, a locked file on the same host). SQLite `synchronous=NORMAL`, a TPM copied with
  the machine, a TPM NV counter shared by two live copies, and batch 1,024 under a fork all reused leaves. These
  are unsupported modes.
- The test gate's cap window and Safe nonce are in memory, its clock is supplied by the caller, and its default
  policy skips the owner-signature check. The design's gate must persist that state with the same care as the
  signer's, take time from a source the requester and a restarted process cannot move, and never skip the
  signature check.
- The gate was tested on executed bytes. The design needs it on the signing request, in each owner's signer or
  on chain as a guard.

## 3. Interface

### 3.1 Zero Chrome signing view

The resting screen is one input bar. A signing request brings up one verification view:

- The verdict strip and every decoded row are built from the bytes.
- Requester text sits in one fenced, length-capped column labelled "what the request says", beside "what the
  bytes do". Rows that differ move to the top.
- PASS, HOLD or BLOCK comes from host rules. A BLOCK cannot be overridden from the signing screen. Changing a
  rule is its own time-locked, recorded action.
- No blind signing: a request that carries only a hash is a BLOCK.
- Enter never signs. The user types the amount shown, then Enter.
- A model may explain below the decoded facts. It cannot change the verdict. A learned detector may add a freeze
  and can never approve or unfreeze.

All screens in `ux/screens/` are mockups with sample data. The spoofing controls in `UX_SPEC.md` are tests to
write, not results.

Three behaviours found in conventional wallet interfaces are left out on purpose, because each would pre-approve
a transaction or bypass the X-ray: a blind-signing switch, automatic approval for a connected site, and a trade
button on a chart. This is a statement about this design. No existing wallet was tested or checked against its
documentation, and no comparison or feature-parity claim is made.

### 3.2 Power Mode boundary

Power Mode is an opt-in second screen with conventional panels: accounts, portfolio, swap preview, dApp sessions,
NFT gallery, token tracker, charts. It is off at every start.

Power Mode is a window, not a door. Panels can show anything. The only thing that passes from a panel to the
signing path is a raw transaction through intake, and it is X-rayed there like a request from any website.

- The display layer is its own process. It holds no key, has no handle to the signer, and cannot write the
  ledger, rules, allowlist, caps, registry or adapter endpoints.
- No panel has a sign, approve or confirm control (P1, P2).
- Nothing a panel shows is an input to the gate, in either direction (P3). A quarantine mark or a price neither
  loosens nor tightens a verdict.
- Caps are in units of each asset. A fiat cap would make the price feed an input to the gate.
- On one machine this boundary is process isolation with a one-way data path, not physical separation. For vault
  custody the signer is a separate hardware module.

The boundary exists to keep theorem 4o true: the gate's decision is the same for any two untrusted claims. That
theorem is about a model. No implementation exists to check against it, and none of the Power Mode tests have
been written or run.

## 4. Deployment roadmap

Owner directive of 2026-11-29. This section records the intended split. It is not designed in
`ux/ARCHITECTURE.md` yet and nothing is built.

| Component | Role | Holds | Must not hold |
|---|---|---|---|
| Thin browser extension (Chrome, Brave, Opera, Firefox) | Intake only. Receives a site's request in the page and forwards the raw bytes and the label to the desktop host over the browser's Native Messaging channel | nothing | keys, policy, a verdict, any sign or approve control |
| Desktop custody host | Layers 2 to 5: chain adapter, decoder, gate, ledger, and the signer or the link to a hardware module. Draws the verification view in its own window | policy, ledger, signer or module link | anything from the extension beyond bytes and a label |
| Mobile co-signer | A second device that decodes the same bytes independently and co-signs | its own key and its own decoder | the desktop host's verdict as an input |

How this maps onto rules already in the design:

- The extension is a requester like any website (Power Mode rule P4). The browser is where an adversary who
  controls the request and the screen lives, so the verdict and the signing view are drawn by the host, outside
  the browser.
- The mobile co-signer is the second, separately written decoder that vault custody already requires in layer 3,
  moved to a second device. It adds a second host. Whether the chain enforces its signature is the tier
  question: at tier 3 a compromised desktop that holds a native key signs without it.

Not checked or not designed:

- Native Messaging support and its permission model in each of the four browsers, against vendor documentation.
- Pairing between host and phone, and the transport between them. Key exchange is the part of the problem this
  project does not solve under H2.
- What the phone shows, and what happens when the two decoders disagree beyond "BLOCK".

## 5. Six-chain capability survey: overview

The full survey is `ux/CAPABILITY_MATRIX.md` (design, v0.3; chain facts as of 2026-11-29, each cited to a row of
`ux/sources/CHAIN_FACTS.md`). A dagger (†) means the chain's mechanism is live but the contract or program that
would use it is not confirmed to exist and would be ours to write.

| Chain family | Hash-based signing | Allowlist | Velocity cap | Time-lock | Under H2 |
|---|---|---|---|---|---|
| Ethereum mainnet | 2† | 2† | 2† | 2 for module transactions; owner-signed 2† | protected only in a contract account with no ECDSA owner, upgrade key or EIP-7702 delegation; every externally owned account exposed |
| Ethereum L2s | 2† | 2† | 2† | 2† | as mainnet; EVM-equivalent L2 rules not confirmed |
| Bitcoin | 3 | 3 | 3 | **1** | not protected: no specified hash-based route; time-locks delay a thief |
| Solana | 2† | 2 on the spending-limit path; 3 for threshold proposals | same | 2 on threshold proposals | not protected today |
| Cosmos SDK chains | 3 | 1 for a grantee key where authz is enabled; own key 3 | 3 | 3 | not protected |
| Sui | 3 | 3 | 3 | 3 | not protected today |

![Figure C2. Who enforces each protection today, by chain](ux/figures/fig_enforcement_tiers.png)

**Figure C2.** Enforcement tier per chain family and protection. Re-read on 2026-11-30 UTC against section (a)
of the matrix and against `onchain_verify.json` for the gas figures in its footnote.

Consequences, chain by chain:

- **Ethereum.** A hash-based signature can protect funds only in a contract account whose check we write. Safe
  owners sign an EIP-712 hash of a `SafeTx` struct, so the decoder must read the typed-data request; a request
  that carries only a hash is a BLOCK. A transaction guard is the tier 2 hook for allowlist and cap, and it must
  itself refuse or time-lock guard, module, owner, threshold and fallback-handler changes. Native account
  abstraction is a draft; the design must not depend on it.
- **Ethereum L2s.** Starknet accounts are contracts with their own check. On ZKsync, build on ERC-4337. Whether
  EVM-equivalent L2s match mainnet's rules was not checked.
- **Bitcoin.** Only the time-lock and signature thresholds are consensus rules. No hash-based route is
  specified. Allowlist and cap are ours alone, or an emulation with pre-signed transactions.
- **Solana.** Three transaction formats; a decoder that knows two must BLOCK the third. Squads spending limits
  bind a delegated path only; a proposal at threshold is bound by the time lock alone.
- **Cosmos SDK chains.** No hash-based key type. On Osmosis the classic key acts beside the authenticator, so
  every rule there is tier 3 unless that key can be disabled, which is not confirmed.
- **Sui.** Hash-based signatures are planned through Move vaults, not live. Address aliases are a control
  change.

No chain in the table verifies a hash-based signature natively, and no deployed hash-based verifier contract was
confirmed. Seven source rows are not confirmed, eleven items were not looked up, and twenty rows read through a
summarising fetch are still to be re-checked before they are quoted (matrix section (e)). The Bybit rows A4.1
and A4.5 among them were re-checked verbatim on 2026-11-30 UTC.

## 6. Open Engineering & Community Call to Action

Five pieces of work this project cannot do alone. Each is tied to a finding or a gap above.

1. **Independent hostile audits.**
   - The custody decoder and gate (`torture/n4_decoder/safe_tx_gate.py`). It passed 15 of 2,999 mutants before
     its signature rule was tightened; a reviewer who did not write it should look for the next such case. Its
     cap window, nonce and clock need persistence and a trusted time source designed in, not only reviewed.
   - The Solidity verifiers, `LmsVerifier.sol` and `SlhDsaSha2Verifier.sol`. Unaudited. They match 126 of 126
     cases, including 56 NIST ACVP samples, which is a conformance check and not a security review.
   - The boundary between the Lean model and the code. The model takes decoded fields as inputs; RLP, ABI and
     EIP-712 decoding, signature-threshold checks and the sliding cap window are not modelled. Nothing links a
     theorem to a line of the gate except the tests.
2. **Physical hardware in place of swtpm and QEMU.**
   - Real TPM 2.0 chips, phone secure elements (Secure Enclave, StrongBox) and hardware-wallet firmware. None was
     tested, and no source row covers the two phone elements.
   - A block layer that discards unflushed writes at the cut (dm-log-writes replay, for example), then a
     physical power-cut rig. N1 killed an emulator and cannot see a missed flush.
   - A hardware monotonic counter with compare-and-swap, held by one signer. N2 showed a TPM NV counter does not
     stop two live clones (29 and 87 reused).
   - Enforced session flush after an interrupted TPM command. N2's first attempt stopped when leaked sessions
     made every TPM command fail.
   - Signing time on real devices. Figures published by others give 52.85 to 120.12 s for SLH-DSA-SHA2-128s on
     four hardware wallets (matrix row F6.3, quote to be re-checked); we measured none.
3. **Chain-level work no wallet can enforce by itself under H2.**
   - Native verification of hash-based signatures: a precompile or native account abstraction. In our contracts
     the verifier alone costs a median 772,572 gas (SLH-DSA-128s), 1,265,951 and 1,268,056 (LMS H10, H15) and
     2,209,460 (SLH-DSA-128f), on a local chain. The four Ethereum precompile drafts we opened contain no
     hash-based scheme, and the native account-abstraction route (EIP-8141) is a draft.
   - Solana and Squads: a hash-based verifier program, and tests on a local validator. Not run.
   - Bitcoin: no BIP specifies a post-quantum signature opcode. Regtest not run.
   - Cosmos and Osmosis: whether the classic key can be disabled beside an authenticator is not confirmed. While
     it cannot, every rule there is tier 3.
4. **Checking before signing, and testing it on people.**
   - A decoder for EIP-712 `SafeTx` signing requests and dApp requests. N4 tested executed bytes only.
   - Usability tests of the X-ray confirmation: typed approval instead of Enter, the label-against-bytes columns,
     BLOCK without override. All are proposals on mockups.
   - A measured false-block rate on real use. On 1,199 mainnet Safe transactions a permissive policy passed 223;
     the owners' intent is unknown, so that number is not such a rate.
5. **An open adversarial regression corpus.**
   - What exists: 27 attack transactions, 5,999 mutants, the 15 earlier mutants that passed, 1,200
     mainnet `execTransaction` calls and the Bybit bytes, all for one Safe version family on Ethereum.
   - What is needed: the same for Solana, Bitcoin, Cosmos and Sui formats, maintained by people who did not write
     the gate, with every new bypass added as a permanent case.

## 7. Open design questions

From `ux/UX_SPEC.md`; each is the owner's to decide.

1. Typed approval: the amount, the action word, or something else?
2. An unlisted destination: BLOCK by default, or HOLD under the time-lock? The mockups assume BLOCK for the
   vault and HOLD for the phone.
3. May voice start a transaction? The design lets voice ask and prepare, never sign.
4. Signature size against cost on Ethereum: should the phone avoid on-chain hash-based signatures there and use
   them only on the off-chain approval path?
5. Power Mode: off at every start, or does it stay on once chosen?
6. Chart alerts: notify only, or may an alert open a prepared transaction on the X-ray?
7. Quarantine: is `trust <item>` enough to release an item, or should release wait like a rule change?
8. Feed and RPC providers learn which tokens and addresses are watched. Which sources are acceptable, and is a
   local node the default for the vault?

## 8. Status of sources, figures and mockups

- **Screens.** Everything in `ux/screens/` is a mockup with sample data.
- **Figures re-read on 2026-11-30 UTC after their rebuild and used here:** `architecture` (Figure C1),
  `fig_enforcement_tiers` (Figure C2) and `fig_hypotheticals` (Figure C3).
- **Figures used in the paper:** `fig_measured_n1_n3` (the N1 to N3 results, checked against its cross-check file
  and the result files), `fig_signature_sizes` and `fig_enforcement_tiers`.
- **Not used:** `fig_leaf_reuse_exploratory`. It shows the memo #1225 exploratory data and is superseded by the
  measured figure.
- **Other wallets.** No statement about MetaMask, Phantom or any other product is made. The specification's own
  coverage note says its panel list was not checked against either product's documentation.
- **Safe library addresses.** The MultiSend and MultiSendCallOnly addresses used by the tests match Safe's
  deployment records (`ux/sources/src/safe_deployments_*.json`); details in the paper, section 7.1.
