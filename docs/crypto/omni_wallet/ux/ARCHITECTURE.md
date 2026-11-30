# Atlas Omni Wallet: multi-chain architecture (design, v0.2, 2026-11-29)

Status: design only; nothing here is built. Diagram: `figures/architecture.png`. Chain facts and their sources:
`CAPABILITY_MATRIX.md`.

## Five layers, one direction

```
request ──► 1 intake ──► 2 chain adapter ──► 3 independent decoder ──► 4 gate (Verified Ledger) ──► 5 signer ──► chain
            bytes + label   state the decoder     Unified Intent Record     PASS / HOLD / BLOCK         signature
                            needs, read-only      (no label input)          + hash-chained receipt
```

1. **Intake.** Accepts a request from a website, another application, an agent or the input bar. Splits it into
   the raw transaction bytes and the label (everything the requester says about it). The label goes only to the
   fenced column of the signing view.
2. **Chain adapter**, one per chain family. Read-only before signing: fetches what decoding needs (contract
   interface and proxy implementation on EVM, previous outputs on Bitcoin, address lookup tables on Solana, message
   types on Cosmos, objects and package ids on Sui). After signing: broadcast and confirmation.
   Formats each decoder must cover are listed in `CAPABILITY_MATRIX.md`. Five are easy to miss: Solana has three
   transaction formats (legacy, v0, v1) and v1 is active; a version 2 Bitcoin PSBT can gain inputs and outputs
   after the signer first saw it; Permit and Permit2 on EVM are signing requests, not transactions; what a Safe
   owner signs is EIP-712 typed data (a `SafeTx` struct), not the transaction that later executes; and a Safe
   batch is a delegatecall to a MultiSend library whose `data` packs inner transactions, each to be decoded and
   checked on its own. An unknown format, or a request that carries only a hash, is a BLOCK.
3. **Independent decoder.** Bytes in, Unified Intent Record out. It never receives the label. For vault custody
   two decoders written separately must produce the same record, or the verdict is BLOCK.
4. **Gate.** Fixed rules over the record and the ledger's own state: allowlist, velocity cap, time-lock,
   control-change refusal, decode-complete, counter-fresh. Each decision is a hash-chained receipt. No model sits
   in this path. The velocity cap is kept per asset and counts token amounts decoded from call data as well as
   native value; a token transfer carries zero native value. An asset the local registry cannot identify has no
   cap to count against, so it is treated as over the cap.
5. **Signer.** Phone: stateless SLH-DSA with an ECDSA hybrid. Vault: an LMS key generated and used inside a
   hardware module that does not export it, with the ledger in front as reservation journal and gate. SP 800-208
   requires stateful keys to live inside such a module; a software LMS signer beside a hardware counter is outside
   it and is not this design. Reserving leaves in batches is shown safe for a crash and a cold restart only: a
   snapshot that includes memory, or a clone of a running signer, reuses leaves, so the module's own counter is
   what prevents reuse. Whichever signer is used, the chain still needs a signature in its own native scheme
   unless a smart account verifies ours (next section).

## Unified Intent Record

One shape for every chain, so the gate and the signing view are written once.

| Field | Meaning |
|---|---|
| chain, account | which chain and which of the user's accounts |
| actions[] | each one: kind (transfer, call, approve, control change, deploy, stake, unknown), target, asset, amount, call type |
| control_changes[] | anything that changes who can move funds later, even if nothing moves now |
| fee, validity | fee and the window in which the transaction is valid (nonce, expiry, lock time) |
| digest | exactly what will be signed |
| coverage | complete, or the list of bytes the decoder could not explain (then BLOCK) |

"Control change" is the Bybit class, and each chain has its own forms of it:

| Chain family | Control changes the decoder must name |
|---|---|
| EVM | delegatecall from a multisig to a target not on the delegatecall list, including one inside a batch; implementation change in both proxy layouts (Safe slot 0 and the ERC-1967 slot); on a Safe: `setGuard`, `setModuleGuard`, `enableModule`, owner add, remove and swap, threshold change, fallback handler change, and a hash-only `approveHash`; ownership transfer; token approval, Permit and Permit2 signatures; EIP-7702 delegation |
| Bitcoin | signature-hash flags that leave inputs or outputs uncommitted (NONE, SINGLE, ANYONECANPAY) |
| Solana | program upgrade and loader authority change; token authority and delegate approval; account owner reassignment; nonce authority change; a multisig's config authority; accounts pulled in through v0 lookup tables |
| Cosmos | authorization grants (the generic grant is unrestricted) and nested execution; fee grants |
| Sui | address alias enable (an alias can take everything the address owns); upgrade capability transfer and package upgrade; transfer of capability objects |

## Where each protection is enforced: three tiers

The honest question for every chain is who checks the rule: the chain, a contract on the chain, or only us.

| Tier | Who enforces | Survives if the wallet host is compromised | Survives if the chain's native signature scheme breaks |
|---|---|---|---|
| 1. Native | The chain's own consensus rules (for example a script time-lock) | yes | depends on the rule; a native signature check does not |
| 2. Smart account | A contract or program on the chain that verifies our signature or policy | only if the keys on that host cannot remove or route around the contract (H3 list below) | only if no native-scheme key can act beside the contract (H2 list below) |
| 3. Off-chain co-signing | Our gate, in front of a key in the chain's native scheme | no: an attacker with that native key signs without us | no |

Consequences stated plainly:

- Interface spoofing (hypothetical H3) is addressed at every tier, because the decoder and gate run before any
  signature exists.
- A hash-based signature protects funds on-chain only at tier 1 or 2. At tier 3 it protects the approval path
  between people and the co-signer, not the funds, if the native scheme is broken (H2).
- Where a chain offers no tier 1 or 2 route for a rule, the matrix gives tier 3 for that rule.
- What exists today (sources in the matrix): a consensus time-lock on Bitcoin; on Solana a program (Squads) with
  a time lock on threshold proposals and limits on a delegated spending path; on Ethereum a guard hook on Safe that
  sees the call type and a deployed delay modifier for module transactions; a grantee allowlist in the Cosmos SDK.
  No chain verifies a hash-based signature natively, and no deployed hash-based verifier contract was confirmed.

### When tier 2 counts

Under H2, no key in the chain's native scheme may act beside the contract. All of these must hold:
- the account accepts only the hash-based signature: no ECDSA owner, and on Ethereum no EIP-7702 delegation;
- no native-scheme key can upgrade the account or the verifier;
- there is no second way to authorise that skips the contract. An Osmosis smart account fails here: the classic
  key signs unless the authenticator is selected.

Two things do not break the condition: a bundler's or relayer's native-scheme key decides only who can submit,
not whether funds move; and token contracts' own admin keys are outside the design.

Under H3, when the wallet host itself is compromised, the keys on that host must not be able to remove or route
around the contract. For a Safe guard that means the guard itself refuses or time-locks:
- `setGuard` and `setModuleGuard`;
- `enableModule`;
- owner add, remove and swap, and threshold change;
- fallback handler change, and any delegatecall to a target not on the delegatecall list, including one inside a
  batch.

The guard itself must have no owner or upgrade key that the wallet host holds. Otherwise the host can replace the
guard's rules without touching the Safe.

For Squads the two ways around a spending limit are a proposal approved at threshold, which no limit binds, and
the config authority, which can change the settings.

## Power Mode display layer (v0.2)

Power Mode (`UX_SPEC.md`) adds panels: portfolio, swap preview, dApp sessions, NFT gallery, token tracker and
charts. They form a sixth part that sits beside the five layers, not in them. Picture:
`screens/08_power_boundary.png`.

```
                                  ┌───────────── signing path (unchanged) ─────────────┐
panels ── bytes + label ────────► 1 intake ► 2 adapter ► 3 decoder ► 4 gate ► 5 signer ► chain
  ▲                               └────────────────────────────────────────────────────┘
  └────── read-only copies: balances, receipts, verdict history ◄── host
```

**The boundary.** The owner's requirement is that the display layer be air-gapped from the signing X-ray and the
gate. On one machine that means process isolation with a one-way data path, not physical separation:

- The display layer is its own process. It holds no key, has no handle to the signer, and cannot write the
  ledger, the rules, the allowlist, the caps, the local registry or the adapter's endpoints.
- It has one way in to the signing path: the intake interface every website uses, which accepts raw bytes and a
  label and nothing else. The panel a request came from is recorded on the receipt and is not read by the gate.
- It receives read-only copies from the host: balances, receipts, verdict history, the session list.
- The signing path does not depend on it. With the display process absent, crashed or replaced, verdicts are the
  same.
- For vault custody the signer is a hardware module, which is physically separate.

**Why nothing from a panel may reach the gate, even to tighten it.** The Lean model's theorem
`custody_invariant_to_hijacked_ui` (`lean/OmniWalletFormal_v2.lean`, theorem 4o) says the gate's decision is the
same for any two untrusted claims: it is a function of the policy and the raw transaction. Power Mode keeps that
property only if everything a panel produces is one of those two types, raw bytes or claim. Four things would break
it, and each is excluded by a rule in the specification:

| Would break it | Excluded by |
|---|---|
| A flag set by a panel and read by the gate (a quarantine mark, an indicator, a "trusted site" bit) | P3 |
| A panel writing policy: allowlist, caps, spent counters, delays | P2; rule changes are time-locked |
| A panel writing the registry the decoder reads (a tracked token becoming a known token) | P2; tracked is not registered |
| Adapter state fetched through an endpoint a panel chose | adapter endpoints are rules; panel endpoints feed panels only |

The theorem is about a model; there is no implementation to check against it yet. In that model (theorem 4e) call
data that is not a recognised token transfer is rejected outright, which covers a blanket approval more bluntly
than the gate rows on the mockup.

**Where each kind of data may go.**

| Data | Trust | Used by | Never used by |
|---|---|---|---|
| Prices and candles from a market data feed | untrusted | charts, fiat estimates, token tracker | decoder, gate, caps |
| Router quotes | untrusted | swap preview; label of the swap request | decoder, gate |
| NFT metadata and pictures | untrusted, treated as hostile | gallery, inside its panel | everything else |
| dApp pages and session messages | untrusted | session panel; label of each request | decoder, gate |
| Panel RPC endpoint, including a custom one | untrusted | panels | chain adapter |
| Adapter RPC endpoints | set by rule | what the decoder needs (as in v0.1) | — |

Caps stay in units of each asset. A cap in fiat would make the price feed an input to the gate, so v0.2 has none.

**Tests to write (none run).** The same fixed set of requests gives the same verdicts with Power Mode off, on, and
replaced by a hostile display process. The intake interface refuses anything but bytes and a label. Content from a
panel cannot cover or imitate the verification view. A set of hostile NFT metadata runs nothing. A forged feed
changes no verdict.

**Not addressed.** Whoever runs the feed or a panel's RPC endpoint learns which tokens and addresses are watched.
A person can still choose a bad trade that the rules allow.

## What is deliberately left out

- Key exchange and encrypted transport: no hash-only replacement exists (memo #1225, section 1).
- Funds whose public key is already exposed on-chain under a broken scheme: no front end can protect them.
- Bridges and cross-chain messages: each side is decoded as its own transaction; the bridge's own security is not
  assessed.
