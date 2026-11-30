# Cryptography & Wallet Formal Proofs

Dedicated index for Atlas cryptography, stateful hash-based custody, raw-byte transaction authorization, and Lean 4 formal verification papers.

## Omni Wallet Formal Security & Design (#1226)

| Document | Format | Scope |
|---|---|---|
| **Failure Modes and Enforcement Boundaries for Stateful Hash-Based Custody and Raw-Byte Transaction Authorization** | [PDF](omni_wallet/PAPER_MAIN.pdf) · [Markdown](omni_wallet/PAPER_MAIN.md) | Formal failure analysis, 47-theorem + 4-theorem Lean 4 proofs, and torture-test evidence inventory |
| **Atlas Omni Wallet: Design, Six-Chain Survey and Open Engineering Call** | [PDF](omni_wallet/COMPANION_DESIGN_AND_CTA.pdf) · [Markdown](omni_wallet/COMPANION_DESIGN_AND_CTA.md) | Six-chain architecture design and open engineering specification (design-only companion) |
| **Errata** | [ERRATA.md](omni_wallet/ERRATA.md) | Recorded corrections and addendum provenance |
| **Lean 4 Machine-Checked Proofs** | [OmniWalletFormal.lean](omni_wallet/lean/OmniWalletFormal.lean) · [OmniWalletFormal_v2.lean](omni_wallet/lean/OmniWalletFormal_v2.lean) · [ConcurrentCounterAddendum.lean](omni_wallet/lean/ConcurrentCounterAddendum.lean) | Formal state-transition, counter-exhaustion, and concurrent-signer theorems (Lean 4.18) |
| **Torture Benchmark Results** | [RESULTS.md](omni_wallet/torture/RESULTS.md) | Adversarial stress-test measurements |
| **Architecture & UX Specs (Design)** | [ARCHITECTURE.md](omni_wallet/ux/ARCHITECTURE.md) · [CAPABILITY_MATRIX.md](omni_wallet/ux/CAPABILITY_MATRIX.md) · [UX_SPEC.md](omni_wallet/ux/UX_SPEC.md) | Five-layer wallet boundary specification and six-chain capability matrix |
