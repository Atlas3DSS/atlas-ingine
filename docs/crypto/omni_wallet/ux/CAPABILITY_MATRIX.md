# Atlas Omni Wallet: capability matrix (design, v0.3)

Status: design. No chain adapter, guard contract or production signer exists. Test code exists for two parts only:
a raw-transaction gate for an Ethereum Safe, and two unaudited verifier contracts. What that code measured is in
"Test results so far"; every other statement here is a design claim or a cited chain fact. Chain facts are as of
2026-11-29 and each cites a row of `sources/CHAIN_FACTS.md` (row ids such as `A3.3`), which holds the
quote, the URL and the access date. A fact that is not in that file is written "not confirmed". H1, H2 and H3 are
hypotheticals, not reports of any break.

Tiers, as defined in `ARCHITECTURE.md`: **1** the chain's own consensus rules enforce it; **2** a contract or
program on the chain enforces it; **3** only our gate enforces it, in front of a key in the chain's native scheme.
"Today" means live on mainnet on the date above.

A dagger (†) means the chain's mechanism is live but the contract or program that would use it for this purpose is
not confirmed to exist and would be ours to write. The cost of verifying a hash-based signature on-chain is not
estimated in any source row, so a dagger does not show that the route is feasible. Our own first measurement, on a
local chain with unaudited contracts, is in "Test results so far"; it is not a deployed verifier, so every dagger
stands.

## (a) What each chain can enforce today

| Chain family | Native signature | Can the chain verify a hash-based signature | Hash-based signing | Destination allowlist | Velocity cap | Time-lock |
|---|---|---|---|---|---|---|
| Ethereum mainnet | ECDSA, secp256k1 (A1.1) | Only inside a contract: an ERC-4337 account defines its own check (A2.1), and a Safe owner can be a contract (A3.13). No hash-based precompile found in the four drafts opened; three are lattice schemes and one is a registry (A2.6). Native route EIP-8141 is a draft, not live (A2.4) | 2† | 2† through a Safe transaction guard, which sees target, value, data and call type (A3.3) | 2† same guard, keeping a running total (our design) | 2 for module-initiated transactions: the Delay modifier's mastercopy has code on mainnet, and each Safe needs its own instance (A3.5, A3.16). Owner-signed transactions 2† |
| Ethereum L2s | EVM-equivalent L2s: not confirmed (no row). Starknet, which is not an EVM chain: accounts are contracts with their own check (A6.2); its default curve is not confirmed (A6.3) | Only inside the account contract. Starknet: native. ZKsync Era: native on EraVM, which ZKsync OS replaces without it; ERC-4337 remains (A6.1). RIP-7560 is a draft (A2.5) | 2† | 2† | 2† | 2† |
| Bitcoin | ECDSA and BIP-340 Schnorr, secp256k1 (B1.1) | No specified route. No BIP specifies a post-quantum signature opcode (B1.3); BIP-360 is a draft that adds none (B1.2). Constructions in existing script outside the BIPs were not looked up | 3 | 3; pre-signed transactions can emulate a vault (B2.6, B4.1) | 3 (B4.1) | **1** (BIP-65, BIP-68/112: B2.1, B2.2) |
| Solana | Ed25519 (C1.1) | Only inside a program. Precompiles cover Ed25519, secp256k1 and secp256r1 only (C1.2). A Winternitz one-time-signature vault exists as source code; none at its declared address on mainnet, not searched further (C2.1, C2.2) | 2† (none at the declared address; not searched further) | 2 for the spending-limit path (C3.2); threshold proposals 3, with the time lock (C3.3) | 2 for the spending-limit path, per day, week or month (C3.2); threshold proposals 3, with the time lock (C3.3) | 2 Squads time lock on threshold proposals, up to 3 months (C3.3). Whether the spending-limit path waits for it: not confirmed |
| Cosmos SDK chains | secp256k1; secp256r1 (D1.1). ML-DSA-65 key type since SDK v0.55.0; no production chain confirmed (D4.1, D4.2) | No native hash-based key type (D4.1). On Osmosis a CosmWasm authenticator can hold custom logic, but the classic key signs unless the authenticator is selected (D1.4) | 3. Osmosis: 2† only if the classic key can be disabled: not confirmed | 1 for a grantee key where the chain enables authz (`allow_list`, D3.1; the row is the SDK README, not checked per chain); the account's own key: 3 | 3; the authz spend limit is a total, not per window (D3.1) | 3 per transaction; vesting schedules are tier 1 (D3.4) |
| Sui | Ed25519, secp256k1, secp256r1, native multisig, zkLogin, passkey (E1.1) | Not today. Sui's stated plan: SLH-DSA-SHA2-128s through Move vaults, ML-DSA-65 natively; not confirmed live (E1.4) | 3 | 3; tier 2 not confirmed | 3; tier 2 not confirmed | 3; tier 2 not confirmed |

Signature thresholds are tier 1 on Bitcoin (script multisig, B2.3), Cosmos (D1.2) and Sui (up to 10 parties,
E1.2); on Ethereum and Solana multisig is a contract or program (A3.1, C3.1). The Squads program address comes
from its README (C3.1); a chain query found an executable program account there (C3.4), which does not show its
version or upgrade authority.

| Chain family | What the decoder must parse | Control changes to name |
|---|---|---|
| Ethereum and its L2s | The transaction; Safe `execTransaction` with its `operation` field, 0 call and 1 delegatecall (A3.1, A3.2); EIP-712 typed data and the `SafeTx` struct, which is what Safe owners sign (A3.12); a hash-only approval, `approveHash`, which carries nothing to decode (A3.13); MultiSend batches, a delegatecall whose `data` packs inner transactions that each carry their own call type (A3.14, A3.15); ERC-4337 user operations (A2.1); EIP-7702 authorization lists (A2.3); off-chain signing requests for Permit and Permit2 (A7.5, A7.6) | Delegatecall from a multisig (A3.2); implementation change in both proxy layouts: Safe slot 0 and the ERC-1967 slot (A3.6, A7.1); on a Safe: `setGuard`, `setModuleGuard`, `enableModule`, owner add, remove and swap, threshold change, fallback handler change (A3.8 to A3.11, A7.7); ownership transfer (A7.2); `approve` and `setApprovalForAll` (A7.3, A7.4); Permit and Permit2 signatures; EIP-7702 delegation (A7.8) |
| Bitcoin | PSBT version 0 and version 2, where inputs and outputs can be added after creation (B3.1, B3.2); previous outputs, to check amounts and fee (B3.4) | Signature-hash flags that leave outputs or inputs uncommitted: NONE, SINGLE, ANYONECANPAY (B3.3) |
| Solana | Three formats: legacy, v0 and v1; v1 is active and a client that does not opt in fails on it (C4.1). v0 address lookup tables: the addresses are not in the signed bytes (C4.2). Signer and writable flags from the header and account order (C4.3) | Program upgrade and loader authority change (C5.1); token `SetAuthority` and `Approve` (C5.2); System `Assign` (C5.3); nonce authority change (C5.4); a multisig's config authority (C3.3) |
| Cosmos SDK chains | `SIGN_MODE_DIRECT` protobuf with the chain's message types (D2.1); legacy Amino JSON (D2.2); the textual mode on chains still running SDK lines before v0.55 (D2.3); nested `MsgExec`, decoded recursively (D3.2, nesting not confirmed) | authz grants, including the unrestricted generic grant (D3.1); fee grants (D3.3) |
| Sui | BCS `TransactionData` with the 3-byte intent prefix, hashed with Blake2b (E2.2); programmable transaction blocks of up to 1,024 commands whose later commands consume earlier results (E2.1) | Address alias enable, where the network has the feature: an alias can control or take everything the address owns; the pages do not state which networks have it (E2.5); `UpgradeCap` transfer and package upgrade (E2.3); transfer of capability objects such as `AdminCap` and `TreasuryCap` (E2.4) |

## (b) Consequences, chain by chain

**Ethereum mainnet**
- A hash-based signature can protect funds only in a contract account whose check we write (A2.1, A3.13). No
  hash-based verifier was found in the four precompile drafts opened; the repository was not fully searched
  (A2.6). No source row estimates on-chain verification cost; our local measurement is in "Test results so far".
- EIP-7701 is withdrawn in favour of EIP-8141, a draft listed in the Hegotá meta-EIP, which is itself a draft;
  Hegotá follows Glamsterdam, which has no mainnet date (A2.4). The design must not depend on native account
  abstraction.
- Calldata pricing may change. The live floor is 10/40 gas per byte and applies only when execution gas is small
  next to calldata (A5.1). EIP-7976 would raise it to 64/64; it is still in Last Call after its deadline and is not
  live (A5.2, A5.3). A contract that verifies a hash-based signature spends execution gas. In our local
  measurement the live 10/40 floor was below the gas used in every verifying transaction, so it did not set the
  cost; the 64/64 floor was not computed, and mainnet cost was not measured.
- Safe owners sign an EIP-712 hash of a `SafeTx` struct, not the `execTransaction` call (A3.12). The decoder must
  read the typed-data request. A request that carries only a hash, or an `approveHash` call (A3.13), has nothing
  to decode and is a BLOCK.
- A Safe batch is a delegatecall to the MultiSend library, and an inner transaction can itself be a delegatecall
  (A3.14). So the delegatecall list will hold batch libraries, the decoder must unpack every inner transaction and
  apply the rules to each, and the call-only library, which reverts on an inner delegatecall, is the one to list
  (A3.15). The libraries' deployed addresses were not looked up.
- A transaction guard is the tier 2 hook for allowlist and cap, and it sees the call type (A3.3). It does not see
  module transactions on Safes older than v1.5.0 (A3.4). Owners can remove the guard and change owners, threshold,
  modules and fallback handler by a Safe transaction (A3.8 to A3.11), so the guard must refuse or time-lock those
  calls itself.
- The Delay modifier delays module-initiated transactions only; owners can still sign directly (A3.5). A time-lock
  on owner-signed transactions needs our own guard.
- An EIP-7702 delegation gives the delegate code "unrestricted access to the account" (A7.8), and the account's
  ECDSA key remains. It is a control change, never a route to tier 2.

**Ethereum L2s**
- Starknet accounts are contracts with arbitrary verification logic (A6.2), so no native-scheme key sits beside
  the account's own check. Its default curve was not confirmed (A6.3).
- ZKsync's native account abstraction belongs to the EraVM, which ZKsync OS replaces; on ZKsync OS it is "not
  supported" and ERC-4337 is the route (A6.1). Build on ERC-4337 there, not on the native feature.
- Whether EVM-equivalent L2s match mainnet's signature rules, calldata prices and Safe versions was not checked:
  not confirmed.

**Bitcoin**
- Only the time-lock and signature thresholds are consensus rules (B2.1 to B2.3). Allowlist and velocity cap are
  ours alone, or an emulation with pre-signed transactions and one-time keys (B2.6, B4.1).
- No hash-based route is specified. BIP-360 now only removes the taproot key path and defers signatures to a later
  proposal (B1.2). OP_CAT's "Complete" status is a finished specification, not deployment (B1.5); OP_VAULT is
  closed and CTV is a draft (B1.4, B1.6). Hash-based constructions in existing script were not looked up.
- MuSig2 hides the signer policy from the chain (B2.4), and FROST has no merged BIP (B2.5). Thresholds the chain
  must see need script multisig.
- The decoder must refuse unexpected signature-hash flags (B3.3) and needs the previous outputs to trust amounts
  on non-taproot inputs (B3.4). A version 2 PSBT can gain inputs and outputs after the signer first saw it (B3.2).

**Solana**
- Three transaction formats, not two. v1 is active, raises the size limit to 4,096 bytes and has no lookup
  tables (C4.1). A decoder that knows only legacy and v0 fails on it, and failing must mean BLOCK.
- For v0 the decoder needs the lookup table's on-chain contents; the addresses are not in the signed bytes (C4.2).
- Squads spending limits cap a delegated path: they let chosen members spend without a proposal, by period and
  destination (C3.2). A proposal approved at threshold is not capped and has no destination list; it has the time
  lock (C3.3). So the cap and allowlist are tier 2 for the delegated path and ours alone for threshold proposals.
- The config authority can change a multisig's settings, so that key is part of the custody surface (C3.3).
- The Winternitz vault is not a base to build on: no account at its declared mainnet address, lamports only,
  one-time keys, hashes truncated to 224 bits, and the fee payer still signs with Ed25519 (C2.2, C2.3).

**Cosmos SDK chains**
- SDK v0.55.0 removed the textual sign mode and added ML-DSA-65 keys (D2.3, D4.1). Cosmos Hub reports v0.53.8 and
  Osmosis v0.50.14, so neither change is on those chains (D2.3, D4.2). The decoder handles protobuf and Amino JSON
  everywhere and the textual mode only where the chain still has it.
- `x/accounts` is not in the current SDK (D1.3). Custom authentication exists on Osmosis, per transaction and
  opt-in; without it the classic key signs (D1.4). A contract there enforces nothing against whoever holds the
  classic key, so Osmosis is tier 3 in every column unless that key can be disabled, which is not confirmed.
- authz gives a native allowlist and a total spend limit for a grantee key (D3.1). The limit is not per window,
  the generic grant is unrestricted, and whether a given chain enables authz was not checked. A grant is a control
  change.

**Sui**
- Address aliases are a control change beside `UpgradeCap` and object transfer: an alias can take everything the
  address owns. The pages do not state which networks have the feature (E2.5). It is also Sui's announced route
  for moving an account to a new key (E1.4).
- Sui plans hash-based signatures only through Move vaults and ML-DSA-65 natively (E1.4). The vault route would
  be tier 2 if it ships; the native route is lattice-based.
- No Sui policy contract for allowlist, cap or time-lock was looked up: not confirmed.

## (c) Against the three hypotheticals

H1: lattice assumptions weaken while ECDSA and RSA hold. H2: classical and lattice schemes both lose confidence;
hash-based primitives remain. H3: no cryptographic break; the endpoint, interface or agent is hijacked.

| Chain family | H1 | H2 | H3 |
|---|---|---|---|
| Ethereum mainnet | Native ECDSA holds, so every tier holds. Out: the lattice precompile drafts (A2.6) as a migration route | Protected: funds in a contract account that accepts only a hash-based signature and that no ECDSA key can upgrade (tier 2†). Exposed: every externally owned account, any account with an ECDSA owner or an EIP-7702 delegation, and anything co-signed at tier 3 | Decoder and gate act before any signature, at every tier. If the wallet host itself is compromised, tier 2 rules hold only if the keys on that host cannot remove or route around the contract (A3.8 to A3.11); tier 3 rules do not hold |
| Ethereum L2s | As mainnet | As mainnet. Starknet has no native-scheme key beside the account contract (A6.2) | As mainnet |
| Bitcoin | Native schemes hold. Nothing lattice-based is specified (B1.2, B1.3) | Not protected: no specified hash-based route, so the chain accepts a forged native signature. Time-locks delay a thief; they do not stop one | Decoder and gate protect the approval path. The consensus time-lock holds even if the host is compromised |
| Solana | Ed25519 holds. Lattice plans: not confirmed | Not protected today: no hash-based program at the declared address, and the fee payer and program upgrade keys are Ed25519 (C2.2, C2.3) | Decoder and gate. Squads limits bind only the spending-limit path; a proposal at threshold is bound by the time lock alone, and the config authority can change settings (C3.2, C3.3) |
| Cosmos SDK chains | secp256k1 holds. Out: the SDK's ML-DSA-65 key type (D4.1) | Not protected: no hash-based key type, and on Osmosis the classic key acts beside the authenticator (D1.4) | Decoder and gate; authz limits for a grantee key hold at tier 1 where the chain enables authz. On Osmosis a host holding the classic key bypasses the authenticator |
| Sui | Native schemes hold. Out: the planned native ML-DSA-65 accounts (E1.4) | Not protected today. The planned Move vaults would be tier 2 (E1.4) | Decoder and gate; native multisig holds at tier 1 |

Limits that apply in every row:
- At tier 3 under H2 the chain accepts a forged signature in its native scheme. Off-chain co-signing then protects
  the approval path between people and the co-signer, not the funds.
- A key already exposed on-chain under a broken scheme cannot be protected by any front end.
- A bundler's or relayer's key decides only who can submit a transaction, not whether funds move. Token contracts'
  own admin keys, and the chain's consensus and validator signatures, are outside this design.
- No hash-only key exchange exists, so transport and encrypted backup are not addressed (memo #1225, section 1).
- Every "protected" above is a design claim. The tests are N1 to N4; what they have measured so far is in "Test
  results so far".

## (d) The Bybit transaction

**What was executed**, decoded from mainnet: transaction
`0x46deef0f52e3a983b67abf4714448a41dd7ffd6d32d32da69d62081c68ad7882`, block 21,895,238, to the Safe
`0x1db92e2eebc8e0c075a02bea49a2935bcd2dfcf4` (A4.2):

| Field | Value |
|---|---|
| Function | `execTransaction`, selector `6a761202` |
| `to` | `0x96221423681A6d52E184D440a8eFCEbB105C7242` |
| `value` | 0 |
| `operation` | 1, delegatecall |
| Inner data | selector `a9059cbb`: `transfer(0xbDd077f651EBe7f7b3cE16fe5F2b025BE2969516, 0)` |
| Effect | Storage slot 0 of the Safe, its implementation address, now holds `0x…bdd077f651ebe7f7b3ce16fe5f2b025be2969516` (A4.3) |

**What the signers approved** was not that call. Safe owners sign the Safe transaction hash off-chain, an EIP-712
hash of a `SafeTx` struct with the same `to`, `value`, `data` and `operation` (A3.12); the signed approvals are
then submitted inside `execTransaction` by whoever relays it. The web interface showed a normal-looking transfer,
and what reached the signing device was different (A4.1, A4.5).

**What this design's gate would have seen** depends on the form of the signing request:
- A typed-data request carrying the `SafeTx` fields is decoded. `operation` 1 to a target that is not on the
  delegatecall list would be refused by the control-change rule in `UX_SPEC.md`, and the unlisted target by the
  allowlist rule.
- A request carrying only the 32-byte hash has nothing to decode. It would be refused under the "no blind
  signing" rule.

Neither bullet is a result: no decoder for a signing request exists, and none was tested.

**What was tested (N4)** is the other end: the executed transaction's raw signed bytes, given to a test gate that
decodes `execTransaction` itself and recomputes the `SafeTx` hash. The gate returned BLOCK, reason "delegatecall to
an unlisted target", under three policies, including one that put both addresses on its allowlists. Replayed on a
local Anvil chain carrying the mainnet bytecode of the Safe proxy, its master copy, the delegatecall target and the
new implementation, the same bytes executed with the same transaction hash and slot 0 changed from the original
master copy to `0x…bdd077f6…9516`. The Safe's storage on that chain was reconstructed with the three recovered
signers as its only owners; the real Safe's other owners and balances were not reproduced. Details and files are in
"Test results so far". This shows what the gate does with bytes that were already signed and submitted. It does
not show that a signer using this design would have been stopped before signing.

## Published timings: published by others, not measured by us

| Scheme, as the source names it | Signature size in the source | Hardware named by the source | Sign | Verify | Row |
|---|---|---|---|---|---|
| SPHINCS+-SHA2-128s-simple, reference code | not stated in the row | Intel Xeon E3-1220, 3.1 GHz, one core | 2,721,595,944 cycles (about 0.88 s) | 2,712,044 cycles (about 0.9 ms) | F6.1 |
| SPHINCS+-SHA2-128s-simple, AVX2 | not stated in the row | same | 644,740,090 cycles (about 0.21 s) | 861,478 cycles (about 0.3 ms) | F6.1 |
| SPHINCS+-SHA2-128f-simple, AVX2 | not stated in the row | same | 33,651,546 cycles | 2,150,290 cycles | F6.1 |
| sphincs-sha2-128s-simple | not stated in the row | Cortex-M4 board, measured at 24 MHz | 7,657,558,168 cycles (about 319 s) | 7,471,794 cycles (about 0.31 s) | F6.2 |
| SLH-DSA-SHA2-128s | 7,856 B | Four hardware wallets, chips not named | 52.85 s to 120.12 s | not reported | F6.3 |
| "XMSS 2^10" as tested on those wallets | 696 B | same four devices | 57.8 s to 118.2 s | not reported | F6.3 |
| LMS/HSS L2_H10_W4 | not stated in the row | Intel Core i7-8700, 3.2 GHz | 2,452 per second | 6,483 per second | F6.4 |
| XMSS-SHA2_10_256 | 2,500 B (F3.1) | same | 364 per second | 3,050 per second | F6.4 |

The 696-byte XMSS tested on the hardware wallets is a different parameter set from the 2,500-byte
XMSS-SHA2_10_256 of RFC 8391; its timing does not apply to the 2,500-byte entry. F6.1 and F6.2 are the
pre-standard SPHINCS+ "simple" sets, not FIPS 205 code. No single-level LMS H10 figure and no
hardware-security-module figure was found (F6.4, F6.6). Our own latencies come from test N3, in software on a
rented server CPU, and are in "Test results so far".

## (e) Not confirmed, and quotes to re-check

Not confirmed in the source file (7 rows): Starknet's default curve and ZKsync's entry-point name (A6.3); the
Winternitz vault as a mainnet program (C2.2); `MsgExec` nesting (D3.2); a production Cosmos chain accepting
ML-DSA-65 (D4.2); a post-quantum transaction on Sui devnet (E1.5); verification timings with the hardware named
(F6.5); any hash-based signing rate on a hardware security module (F6.6).

Not looked up, so not claimed here (11 items; gas to verify SLH-DSA or LMS in a contract left this list when it
was measured locally, see "Test results so far"): what a contract owner of a Safe must implement, and its gas; any
deployed hash-based verifier contract on an EVM chain; signature rules,
calldata prices and Safe versions on each EVM-equivalent L2; deployed addresses of the MultiSend libraries (the
test gate lists two addresses from memory; they were not checked against Safe's deployment record);
hash-based constructions in existing Bitcoin script; a wider search for a hash-based program on Solana; whether
the Squads spending-limit path waits for the time lock; whether the Osmosis classic key can be disabled; which
chains enable authz; which Sui networks have address aliases, and Sui contracts for allowlist, cap or time-lock;
lattice plans on Solana.

Re-check the quote against the page before publication (20 rows read through a summarising fetch): A3.3 (docs
half), A4.1, A4.2 (report half), A4.3 (report half), A4.4, A4.5, A4.6, A6.1, A6.2, A7.7 (docs half), C3.1 (token
docs half), C3.2 (docs half), C3.3 (docs half), C5.2, E1.4, F4.1 (landing page), F5.1, F6.3, F6.4, F6.5. The
executed-transaction fields in (d) and the slot 0 value come from chain queries, not from those reports.

Standards status used above: FIPS 205 approves 12 SLH-DSA parameter sets (F1.1). SP 800-208 still requires
stateful keys to be generated and used inside hardware modules that do not export them; a revision is in progress
with no draft published (F5.1). SP 800-230 is an initial public draft whose sizes can change (F4.1).

## Test results so far: measured by us

Paths are relative to `results/omni_wallet_formal_1226/`. N1 to N4 ran on one rented machine on 2026-11-30 UTC
(software only: no hardware module, no physical TPM, no real power cut); the full account, with limits and the
two tests that needed a second attempt, is `torture/RESULTS.md`.

| Test | What was measured | Result | File |
|---|---|---|---|
| Lean model, v2 | Compilation of `lean/OmniWalletFormal_v2.lean` with Lean 4.18.0 | Exit code 0. The file declares 47 theorems; the log reports axioms for 46 of them, each `propext` and `Quot.sound` at most (`batch_init_safe` has no report line). It proves properties of a model, not of any code | `lean/lean_verify_v2.log` |
| N4, decoder against mainnet | 1,200 direct `execTransaction` calls from blocks 26,521,858 to 26,524,097, decoded from raw signed bytes | 1,200 of 1,200 transaction hashes recomputed. 1,199 decoded under the strict rules; 1 was refused for trailing bytes after the calldata. For all 1,199 the recomputed `SafeTx` hash equals the hash the Safe emitted on-chain | `torture/results/n4/n4_mainnet.result.json` |
| N4, the Bybit transaction | The executed transaction's raw bytes through the test gate, and replayed on a local Anvil chain with mainnet bytecode | Gate: BLOCK under three policies. Chain: same transaction hash, receipt status 1, slot 0 changed to the new implementation. Safe storage reconstructed, see (d) | `torture/results/n4/n4_anvil.result.json`, phase 1 |
| N4, live Safe: ordinary transfers, attack variants, mutated transactions | Gate verdict, then execution on a Safe 1.3.0 created through the real factory bytecode on Anvil | Ordinary: 2,000 of 2,000 passed the gate and executed, 0 false blocks, and each recipient's on-chain balance equals what the gate decoded. Attacks: 27 of 27 blocked; without the gate 21 executed and 20 changed state. Mutated: 0 of 5,999 passed (the Safe contract would have executed 604). An earlier local run had 15 of 2,999 mutants passing; all 15 differed from an approved transaction only in signature bytes the Safe contract ignores, and the gate's signature rule was tightened before this run. The ordinary transactions are generated by the test | `torture/results_vast/n4/n4_anvil.result.json` |
| N1, power cut | Leaf reuse with SQLite `synchronous=FULL` against `NORMAL`: the gate in a Linux guest under QEMU, QEMU killed at random, 116 guests and 1,392 cuts per setting | FULL: 0 reused of 153,696 released. NORMAL: 78,259 reused, in 116 of 116 guests; the hash chain still verified on every disk. A drive that loses flushed data is not modelled | `torture/results_vast/n1_powercut/n1_powercut.result.json` |
| N2, virtual TPM | Leaf reuse after rollback with a software TPM's counter inside and outside the snapshot | Inside: 50 of 50 reused, the TPM counter went back with the snapshot. Outside: 0 reused, 50 of 50 refused. Signer killed 60 times: 0 reused. Two live clones racing on one outside counter: 29 and 87 reused in two 20-second runs, because a TPM counter cannot compare-and-swap | `torture/results_vast/n2_vtpm/n2_vtpm.result.json` |
| N3, LMS | Leaf reuse, burned leaves and latency with real LMS signatures (Cisco hash-sigs, verified also by pyhsslms), reservation batch 1,024, outside counter a file | 0 reused in 159,718 signatures over 361 kills across H10, H15, H20, two-level H10/H10 and batch 1; at most 1,024 leaves burned per crash. Ledger rollback without the outside counter: 50 leaves signed twice. Fork of the live signer: 30 reused at batch 1,024, 0 at batch 1. Signing median 2.9 to 5.8 ms, 13 ms at batch 1 | `torture/results_vast/n3_lms/n3_lms.result.json` |
| N3, SLH-DSA and hybrid | Cross-verification between OpenSSL 3.5.9 and the pure-Python package, hybrid with secp256k1 ECDSA, latency | SHA2-128s and 128f: 86 of 86 signatures verified across the two implementations, 166 of 166 tampered inputs rejected by both. Hybrid: 40 of 40 accepted, every tampered or swapped half rejected. OpenSSL command line: 128s sign 674 ms, 128f sign 38 ms, verify 9.7 ms | `torture/results_vast/n3_slhdsa/n3_slhdsa.result.json` |

On-chain verification gas, local Anvil 1.10.1 (hard fork Bpo1, 30,000,000 block gas limit), Solidity 0.8.30, our
own unaudited contracts, 32-byte messages, gas read from transaction receipts
(`torture/onchain_verify/results/onchain_verify.json`): 126 of 126 cases gave the expected result, 24 valid
signatures accepted and 102 invalid inputs rejected, no reverts.

| Scheme | Signature bytes | Valid cases | Verifier gas, min to max | Whole transaction, median | Intrinsic and calldata, median | 10/40 floor, median |
|---|---:|---:|---:|---:|---:|---:|
| ECDSA `ecrecover` | 65 | 1 | 3,357 | 51,499 | 23,620 | 27,550 |
| LMS SHA-256, H10, W8 | 1,452 | 4 | 1,159,222 to 1,372,657 | 1,337,803 | 46,910 | 85,775 |
| LMS SHA-256, H15, W8 | 1,612 | 2 | 1,019,055 to 1,517,058 | 1,342,534 | 49,536 | 92,340 |
| SLH-DSA-SHA2-128s | 7,856 | 3 | 749,371 to 813,608 | 947,022 | 148,992 | 340,980 |
| SLH-DSA-SHA2-128f | 17,088 | 3 | 2,191,109 to 2,227,609 | 2,530,902 | 296,304 | 709,260 |

LMS H20 was not run. These are costs on a local chain with contracts nobody has audited; they are not mainnet
costs and do not show that a verifier is deployed anywhere.

## Review log (remove before publication)

Changes in v0.2, after an independent claims check of v0.1:
1. Solana allowlist and velocity cells split: tier 2 for the spending-limit path, tier 3 for threshold proposals.
2. Osmosis is tier 3 in every column; "2† only if the classic key can be disabled: not confirmed".
3. Ethereum time-lock: Delay mastercopy confirmed on mainnet by a chain query (A3.16). Squads address: README,
   plus a chain query for the program account (C3.4).
4. Row renamed "Ethereum L2s"; its first cell marked not confirmed for EVM-equivalent L2s.
5. Dagger definition says verification cost is not estimated.
6, 7. No-bypass condition stated for H2 and H3; Safe guard, module guard, owner, threshold and fallback-handler
   functions added to the control-change list (A3.7 to A3.11).
8. Section (d) separates the executed transaction from what the signers approved (A3.12).
9. MultiSend batches sourced and added (A3.14, A3.15).
10 to 17. Wording narrowed to the rows: four drafts opened; no specified Bitcoin route; one Solana address
   checked; EIP-7976 status re-read (A5.3) and its effect on a contract-verified signature marked unknown; Sui
   alias networks not stated; authz not checked per chain; Hegotá meta-EIP is a draft; the 696-byte XMSS timing
   kept apart from the 2,500-byte entry.
18, 19. Changes are in `ARCHITECTURE.md` and `UX_SPEC.md` (hardware-module signer and batch limits; velocity cap
   per asset).

Changes in v0.3, after the first test runs:
- Status line, dagger definition, the two Ethereum cost bullets in (b), section (d), the N3 pointer and the
  not-looked-up list now point at "Test results so far", a new section holding what was measured and what is
  pending. No tier cell changed, so `fig_enforcement_tiers` was not regenerated; its caption still says
  verification cost is not estimated and that nothing is built.
- The nine required edits of the claims check were already in v0.2; they were re-read against v0.3 one by one
  (`audit_craig_work/CLAIMS_CHECK_matrix_v0.1.applied.md`).

After the on-chain verification run:
- The captions of `fig_enforcement_tiers` and `fig_signature_sizes`, the note in `figures/data/enforcement_tiers.json` and the
  signature-size paragraph of `index.html` no longer say verification cost is not estimated. They give the median
  verifier gas from `torture/onchain_verify/results/onchain_verify.json`, read by the figure builder, and say these
  are local-chain costs with unaudited contracts. No tier cell changed.
