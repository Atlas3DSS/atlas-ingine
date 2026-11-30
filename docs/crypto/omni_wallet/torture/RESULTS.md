# #1226 tests N1-N4: results

Run of 2026-11-30 (UTC) on one rented machine: Vast instance 63249027, AMD EPYC 7B12 (128 logical CPUs, 64
allotted), Ubuntu 22.04 container, no KVM. Every number below is read from a file under `results_vast/`;
`results_vast/result.sha256` was written on the machine and checks clean against the copies here (648 files).
`results_vast/ENV.json` records tool versions. Spend and teardown: `vast/vast_receipt.json` ($0.19, created
01:48:39Z, destroyed 02:43:47Z, Vast reports no such instance afterwards).

All six test programs exited 0 and report `pass: true`. Two needed a second attempt; both first attempts are kept
(`n2_vtpm.attempt1.stdout.log`, `n3_lms_attempt1/`) and explained under their tests.

## N1 power cut: SQLite `synchronous=FULL` against `NORMAL`

Prediction: 0 reuse at FULL; at least 1 at NORMAL. Result file: `n1_powercut/n1_powercut.result.json`.

Each stream is a Linux 5.15 guest under QEMU (software emulation) with its own ext4 disk, running the gate
unmodified (`vendor/ledger_neuron_lens_gate.py`, sha256 `d187273c...`). The guest reserves a leaf in the ledger and
then prints it on the serial console. The host kills QEMU with SIGKILL 0.2 to 7 s after the first release and
boots the same disk again. A leaf printed in two boots is a reused leaf.

| | Streams | Power cuts | Leaves released | Reused leaves | Streams with reuse | Cuts that rolled back a released leaf |
|---|---:|---:|---:|---:|---:|---:|
| FULL (the gate's own setting) | 116 | 1,392 | 153,696 | 0 | 0 | 0 |
| NORMAL | 116 | 1,392 | 844,435 | 78,259 | 116 | 978 (up to 188 leaves in one cut) |

- The ledger's hash chain verified on all 232 disks after the last cut, including every NORMAL disk that had
  reused leaves.
- At FULL a cut burned at most 1 reserved leaf.
- Killing QEMU discards guest memory and page cache; the virtual disk keeps what the guest handed to it. A drive
  that acknowledges a flush and then loses the data is not modelled. No physical power was cut.
- Per-stream console logs and the ledger files dumped from each disk are in `n1_powercut/streams/`.

## N2 TPM NV counter: inside the snapshot against outside

Prediction: virtual TPM in the snapshot: reuse. Outside: 0 reuse. Result file: `n2_vtpm/n2_vtpm.result.json`.

swtpm 0.6.3 (software TPM 2.0), NV index defined `nt=counter`. Before each leaf the signer requires
`tpm_counter == base + ledger_counter`, increments the TPM counter, then reserves through the gate. A
"signature" here is the release of a leaf index, as in #1225.

| Arm | Released | Reused | Notes |
|---|---:|---:|---|
| Snapshot rollback, TPM state inside the snapshot | 200 | 50 | TPM counter went 151 -> 101 with the rollback; 0 refused; chain verified |
| Snapshot rollback, TPM state outside | 160 | 0 | 50 of 50 refused; 50 leaves burned to recover; then 10 signed |
| Sequential clone, each clone has a TPM copy | 120 | 50 | |
| Sequential clone, one outside TPM | 70 | 0 | second clone refused 50 of 50 |
| Signer killed 60 times, outside TPM | 921 | 0 | 38 leaves reserved and never released; chain verified |
| TPM process killed 60 times | | | counter never read below a confirmed increment (248 confirmed) |
| Two live clones racing on one outside TPM, 20 s | 196 / 203 | 29 / 87 | reported, not part of pass |

- **Limit found:** an NV counter can only increment. It stops rollback and sequential clones; it does not stop
  two live copies of the signer running at once, because check-then-increment is not atomic.
- **Operational finding (first attempt):** a signer killed in the middle of a TPM command leaves its session
  loaded in the TPM. After enough kills every TPM command failed (`Esys_StartAuthSession`), which stopped the
  first attempt in the kill arm. Recovery now flushes sessions (`tpm2_flushcontext`); the second attempt is the
  result above.
- The "outside" TPM is a second swtpm process whose state directory the snapshot does not touch. It stands in
  for a physical TPM, an HSM or another host; no hardware was used.

## N3 real signatures

### LMS (RFC 8554 / SP 800-208), stateful. Result file: `n3_lms/n3_lms.result.json`

Signer: Cisco hash-sigs `77688282`. Verifiers: hash-sigs and pyhsslms 2.0.0 (independent, pure Python). The
private key's leaf counter is stored in the gate's ledger; an outside counter (a locked, fsynced file, standing
in for hardware) is stepped by compare-and-swap first. Reuse means one leaf under two different messages, found
by parsing the leaf index out of every released signature.

Prediction: 0 reuse; at most 1,024 leaves burned per crash.

| Key | Signature bytes | Batch | Kills | Signatures | Reused leaves | Largest burn in one crash | Verified (hash-sigs / pyhsslms) |
|---|---:|---:|---:|---:|---:|---:|---|
| H10, W8 | 1,452 (1,456 with the HSS prefix) | 1,024 | 1 | 219 | 0 | 0 | 219 / 219 |
| H15, W8 | 1,616 | 1,024 | 31 | 8,469 | 0 | 934 | 8,469 / 8,469 |
| H20, W8 | 1,776 | 1,024 | 150 | 144,757 | 0 | 1,024 | 144,757 / 5,000 sampled |
| H10/H10 two-level | 2,964 | 1,024 | 150 | 5,278 | 0 | 1,024 | 5,278 / 5,278 |
| H10, W8 | 1,456 | 1 | 29 | 995 | 0 | 1 | 995 / 995 |

- 200 of 200 tampered signatures were rejected by both verifiers in every row.
- An H10 key holds 1,024 leaves, so one batch of 1,024 is the whole key and the first kill ends the run.
- Key generation: 0.06 s (H10), 1.4 s (H15), 43 s (H20, 128 threads). Signing median 2.9 to 5.8 ms; with a
  batch of 1 the median is 13 ms because every signature commits to the ledger and the outside counter.
- **Control (persist late):** a callback that reports success and writes one step late gave 25 reused leaves in
  6 kills, so the test does detect reuse.
- **Rollback of the ledger files:** without the outside counter 50 leaves were signed twice with different
  messages and all 200 signatures verify; with it, 0.
- **Live clone (fork of the running signer):** batch 1,024: 30 leaves reused. Batch 1: 0 reused, 30 refused.
  Fork placed between the counter step and the release (batch 1): 0 reused; one signature was produced twice,
  same leaf and same message, because the message is fixed before the counter steps.
- **First attempt:** same data pattern (0 reuse everywhere) but `pass: false`. The check compared the gap
  between two released leaves with 1,024, and a gap can span several crashes. The second attempt logs each
  process's starting counter and measures the burn of each crash.

### SLH-DSA (FIPS 205), stateless, and hybrid. Result file: `n3_slhdsa/n3_slhdsa.result.json`

OpenSSL 3.5.9 built on the machine from the release tarball (checksum in `ENV.json`) and the pure-Python
`slh-dsa` 0.2.5. Pure interface, empty context.

| Set | Signature bytes | OpenSSL signs, Python verifies | Python signs, OpenSSL verifies | Tampered rejected by both |
|---|---:|---:|---:|---:|
| SHA2-128s | 7,856 | 40 / 40 | 2 / 2 | 82 / 82 |
| SHA2-128f | 17,088 | 40 / 40 | 4 / 4 | 84 / 84 |

- Hybrid secp256k1 ECDSA + SLH-DSA-128s (7,921 bytes): 40 of 40 valid accepted; 40 of 40 rejected with the
  ECDSA half tampered, 40 of 40 with the hash half tampered, 39 of 39 with either half taken from another
  message. ECDSA is signed by libsecp256k1 and checked by the `ecdsa` package and by the gate's own code.
- Signer killed mid-signature (120 attempts per set): every complete signature verified in both
  implementations (77 and 105); the one partial output did not verify. Nothing on disk changes between
  signatures.
- OpenSSL command-line medians, each including a process start: 128s sign 674 ms, verify 9.7 ms; 128f sign
  38 ms, verify 9.7 ms.
- Sample keys, messages and signatures: `n3_slhdsa/n3_slhdsa_vectors.json`.

## N4 raw-transaction custody gate

Gate: `n4_decoder/safe_tx_gate.py` (standard library only; sha256 `eadea069...`). Prediction: the Bybit-shaped
transaction refused; record false blocks.

### The real Bybit transaction. Result file: `n4/n4_anvil.result.json`, `phase1_bybit_exact_replay`

- The raw bytes of mainnet transaction `0x46deef0f...7882` were fetched from three public endpoints, which agree; their
  Keccak-256 equals the transaction hash.
- Sent unchanged to a chain-id-1 Anvil holding the real mainnet bytecode of the Safe proxy, its 1.1.1 master
  copy, the delegatecall target and the new implementation: same transaction hash, status 1, storage slot 0
  changes from the master copy to the new implementation, and `getOwners()` then reverts. Safe storage was
  reconstructed with the three recovered signers as the only owners (threshold 3, nonce 71); the real Safe had
  more owners and its token balances are not reproduced.
- The gate recomputes the SafeTx hash from the bytes and it equals the hash the Safe emitted on mainnet.
- Gate verdict: BLOCK (`DELEGATECALL_UNLISTED_TARGET`) under three policies, including one that allowlists both
  addresses in the transaction and one that lists the target as a token.

### Live Safe 1.3.0 on Anvil. Same result file, `phase2_live_safe`

Real Safe, proxy factory, MultiSend and WETH bytecode from mainnet; the Safe is created through the factory.
Transactions are built with eth-account and eth-abi and decoded by the gate's own code.

- **Ordinary:** 2,000 of 2,000 passed the gate and executed (687 native transfers, 918 ERC-20 transfers, 395
  batches; three envelope types; ECDSA, `eth_sign` and approved-hash signatures). False blocks: 0. The gate's
  SafeTx hash equals the library's and the Safe contract's `getTransactionHash` on all 2,000. Each of the 12
  recipients' on-chain ETH and WETH balances equals the sum the gate decoded.
- **Attacks:** 27 of 27 blocked with the expected reason. Each was validly signed by three owners. Run without
  the gate in a snapshot, 21 executed and 20 changed state (implementation, owners, threshold, module, guard,
  fallback handler, funds, allowance). The list includes the zero-ETH ERC-20 cases from the audit: unlisted
  recipient, over the window cap, and a recipient allowlisted one hour ago.
- **Mutation fuzz:** 0 of 5,999 mutated transactions passed. The Safe contract itself would have executed 604
  of them.
- **Cap over time:** three 30-unit transfers pass, the fourth and fifth are blocked, one passes after 24 h;
  same for native ETH and for WETH with zero native value.
- **Earlier local run (`results/n4/`, before the fix):** 15 of 2,999 mutants passed. All 15 were the same
  SafeTx with different signature bytes: 13 changed padding or the unused `s` field of an approved-hash slot, 2
  added trailing zero bytes to the signature blob. The gate now accepts only exactly `threshold` slots, each a
  canonical owner approval, in ascending order.

### Mainnet corpus. Result file: `n4/n4_mainnet.result.json`

1,200 consecutive direct `execTransaction` calls from blocks 26,521,858 to 26,524,097.

- 1,199 decode under the strict rules; 1 has trailing bytes after the calldata and is refused.
- 1,199 of 1,199 recomputed SafeTx hashes equal the hash in the Safe's `ExecutionSuccess` event.
- With every paid address treated as allowlisted and no caps, 223 pass; 517 pass if a non-zero `value` field on
  a delegatecall to MultiSendCallOnly is tolerated (294 real transactions carry one). The rest are contract
  calls, delegatecalls to other libraries, gas refunds and owner changes. This describes live traffic; it is
  not a false-block rate, since the owners' intent is unknown.

## On-chain verification gas. Result file: `onchain_verify/onchain_verify.json`

Solidity verifiers on Anvil 1.10.1, default 30M block gas limit; gas from transaction receipts. 126 of 126 cases
match: 24 valid accepted, 102 invalid rejected, 0 reverts. Includes the 56 NIST ACVP sigVer sample cases for
SHA2-128s/128f.

| Scheme | Signature bytes | Verifier gas | Whole transaction, median |
|---|---:|---:|---:|
| ECDSA `ecrecover` | 65 | 3,357 | 51,499 |
| LMS H10 W8 | 1,452 | 1,159,222 to 1,372,657 | 1,337,803 |
| LMS H15 W8 | 1,612 | 1,019,055 to 1,517,058 | 1,342,534 |
| SLH-DSA-SHA2-128s | 7,856 | 749,371 to 813,608 | 947,022 |
| SLH-DSA-SHA2-128f | 17,088 | 2,191,109 to 2,227,609 | 2,530,902 |

The contracts are unaudited. LMS H20 was not run on chain.

## Lean

`lean/OmniWalletFormal_v2.lean` (sha256 `7bc0ba05...`), Lean 4.18.0, exit code 0, no `sorry`, no added axioms;
log in `lean/lean_verify_v2.log`. The file declares 47 theorems and the log has 46 axiom reports
(`batch_init_safe` has no `#print axioms` line). It was not recompiled after the tests.

## Not done, and limits

- Bitcoin regtest and Solana local validator: not started.
- No physical TPM, HSM, or real power cut; see N1 and N2.
- The outside counter in N3 is a file. N2 uses a software TPM.
- The gate checks an executed transaction's bytes. It was not tested as a pre-signing check on a signing
  request, and it does not simulate storage writes: the Bybit bytes are refused because they are a delegatecall
  to an unlisted target.
- The ordinary Safe transactions are generated by the test; only the mainnet corpus and the Bybit transaction
  are other people's bytes.
- Planck freeze (N5): no code, not tested.
