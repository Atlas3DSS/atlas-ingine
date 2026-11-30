# #1226: errata for `torture/RESULTS.md` and `ux/CAPABILITY_MATRIX.md`

Both files are left as they were when `BUNDLE.sha256` was written (`RESULTS.md` sha256 `f03c96f8…`). The lines
below are superseded. Each correction comes from the audit of the bundle
(`audit_craig_work_torture/AUDIT_TORTURE_BUNDLE.md`, sections 1 and 2); no result file changed.

| Where | Says | Correct |
|---|---|---|
| `RESULTS.md`, opening | all six test programs "exited 0" and report `pass: true` | The `pass` field of each final result file is true. The N1 to N4 programs exit 0 whatever `pass` is, so the exit code carries no information |
| `RESULTS.md`, Lean; matrix, Lean row | 46 axiom reports; `batch_init_safe` has no `#print axioms` line | 47 reports for 47 theorems; `batch_init_safe` "does not depend on any axioms" |
| `RESULTS.md`, N4 attacks | each attack "validly signed by three owners" | 24 of 27. `only_two_owner_signatures`, `three_signatures_from_non_owners` and `stale_safe_nonce_replay` are signature attacks by design |
| `RESULTS.md`, mainnet corpus | 1,200 consecutive calls, blocks 26,521,858 to 26,524,097 | 1,200 selected; 88 `ExecutionSuccess` logs skipped (39 not direct, 14 other transaction type, 35 multi-log); the blocks are scan bounds. The gate ran with `safe_nonce=None`, so owner signatures were not checked |
| `RESULTS.md`, gas table | verifier and transaction gas ranges | 32-byte-message cases only. Valid NIST ACVP 128f cases reach 2,233,470 verifier gas and 2,668,296 per transaction |
| `RESULTS.md`, gas | 24 valid accepted | 21 signatures and 3 baseline calls that carry calldata and verify nothing |
| `RESULTS.md`, N1 table | 978 of 1,392 cuts rolled back a released leaf | 978 of the first 1,276; the 12th cut of each stream is not counted. Recount from the verify boot: 1,070 of 1,392 |
| `RESULTS.md`, N1 table | released and reused counts | The analyzer drops an unterminated last line: 3 more released at FULL; 13 more released and 11 more reused at NORMAL. Conclusions unchanged |
| `RESULTS.md`, N1 limit | only "a drive that acknowledges a flush and then loses the data is not modelled" | QEMU runs a raw disk with `cache=writeback` and only the emulator is killed. Loss of any unflushed write below the guest is not modelled; the test shows write-before-release ordering |
| `RESULTS.md`, N3 LMS | no mention | The passing run's output starts with `update failed: BUDGET_CAP_EXCEEDED`; the H10/H10 arm has 150 kills and 91 logged starts; burn per crash leaves out each arm's last crash |
| `RESULTS.md`, N2 and N3 second attempts | second attempts disclosed | Also: both programs were edited on the machine between attempts, and the first versions and relaunch commands are not in the bundle |
