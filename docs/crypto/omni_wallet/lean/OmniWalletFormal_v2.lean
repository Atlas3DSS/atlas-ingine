/-
  Atlas Omni Wallet, formal model v2 (#1226). Lean 4 core only, no Mathlib, no `sorry`, no added axioms.

  v2 supersedes OmniWalletFormal.lean (sha256 4832458d...), which is left unchanged beside this file. It folds
  in the three findings of the audit addendum (audit_craig_work/AuditAddendum.lean).

  Every theorem below is a statement about the transition systems and functions defined in this file. None of
  them is a statement about the wallet implementation, a hardware module, a hash function or a signature scheme.
  Whether an implementation matches a model is a separate question, answered by testing (N1 to N4), not here.

  What is proved, by part:

    1  Counter outside the snapshot, one leaf per counter step (B = 1).
       1a  If the counter step and the release of the leaf are one indivisible step, no leaf is released twice,
           whatever happens to software state (replaced by any value at any time: rollback, clone, live restore).
       1b  If the counter is stepped first and the leaf is then held in signer memory until it is signed, no
           leaf is released twice under crashes, but a restore of signer memory taken between the two steps
           releases a leaf twice. Model 1a therefore describes a signer that signs inside the module that owns
           the counter; 1b describes a software signer in front of a counter.
    2  Batch reservation (B leaves per counter step).
       2a  Crash and cold restart only: no leaf released twice, at most B leaves lost per crash (as in v1).
       2b  Add a restore of the live lease (memory-inclusive snapshot, clone of a running signer): a leaf is
           released twice, for every B (audit finding A).
       2c  If every such restore also steps the counter, no leaf is released twice. This is an assumption about
           the platform, stated as a transition rule. The model does not say how a platform would guarantee it,
           and a memory-inclusive clone does not provide it by itself.
    3  A software-only hash chain: the chain check passes in every reachable state, including after a rollback,
       and a leaf is released twice (audit finding B; model and proofs taken from the addendum).
    4  The custody gate as a function of decoded transaction fields and a policy. v2 adds the decoded token
       recipient and token amount, an allowlist of recipients separate from the list of token contracts, and a
       window cap per asset. A token transfer with zero native value gets no exemption from the cap or the
       time lock (audit finding C). The gate function mirrors torture/n4_decoder/safe_tx_gate.py for one inner
       call, and for a batch of inner calls.
    5  A freeze flag that can only turn an approval into a rejection.

  Not modelled, on purpose or for lack of a clean statement:
    - A non-exportable boot or session nonce held by a hardware module. 2c is the nearest statement and is weaker:
      it assumes the restore is visible to the counter.
    - The sliding time window of the cap (the model has one window), owner-signature threshold checks, gas
      refund fields, and byte-level decoding (RLP, ABI, EIP-712). `decodedOk` and the decoded fields are inputs.
    - Whether a call writes the implementation slot is an input flag (`writesImplSlot`); the Python gate does
      not compute it and refuses every DELEGATECALL outside a listed MultiSendCallOnly library instead.
-/

namespace OmniWalletFormalV2

/-! ============================================================================
    PART 1a: counter outside the snapshot, counter step and release indivisible
    ============================================================================ -/

/-- Software ledger state on disk or in memory. It can be copied, rolled back or replaced. -/
structure SwLedger where
  lastSeenLeaf : Nat
  deriving DecidableEq, Repr

structure HwWorld where
  hwCounter : Nat             -- outside every snapshot; only ever incremented
  activeSw  : List SwLedger   -- live software copies
  snapshots : List SwLedger   -- saved software copies
  released  : List Nat        -- every leaf index ever released
  deriving Repr

/-- The leaf released is the counter value consumed by the same step. Software state never chooses the leaf. -/
inductive HwStep : HwWorld → HwWorld → Prop
  | reserveAndSign (w : HwWorld) :
      HwStep w {
        hwCounter := w.hwCounter + 1
        activeSw  := { lastSeenLeaf := w.hwCounter } :: w.activeSw
        snapshots := w.snapshots
        released  := w.hwCounter :: w.released
      }
  | crashBurnAfterHwStep (w : HwWorld) :
      -- the counter advanced and nothing was released: one leaf lost
      HwStep w {
        hwCounter := w.hwCounter + 1
        activeSw  := w.activeSw
        snapshots := w.snapshots
        released  := w.released
      }
  | takeSnapshot (w : HwWorld) (sw : SwLedger) (hIn : sw ∈ w.activeSw) :
      HwStep w {
        hwCounter := w.hwCounter
        activeSw  := w.activeSw
        snapshots := sw :: w.snapshots
        released  := w.released
      }
  | rollbackToSnapshot (w : HwWorld) (sw : SwLedger) (hSnap : sw ∈ w.snapshots) :
      HwStep w {
        hwCounter := w.hwCounter
        activeSw  := [sw]
        snapshots := w.snapshots
        released  := w.released
      }
  | cloneFromSnapshot (w : HwWorld) (sw : SwLedger) (hSnap : sw ∈ w.snapshots) :
      HwStep w {
        hwCounter := w.hwCounter
        activeSw  := sw :: w.activeSw
        snapshots := w.snapshots
        released  := w.released
      }
  | softwareStateReplaced (w : HwWorld) (act snaps : List SwLedger) :
      -- v2: all software state, live and saved, is replaced by arbitrary values. This covers a
      -- memory-inclusive restore, a clone of a running signer, and tampering with the ledger.
      HwStep w {
        hwCounter := w.hwCounter
        activeSw  := act
        snapshots := snaps
        released  := w.released
      }

inductive HwReachable : HwWorld → Prop
  | init : HwReachable { hwCounter := 0, activeSw := [{ lastSeenLeaf := 0 }], snapshots := [], released := [] }
  | step {w w' : HwWorld} : HwReachable w → HwStep w w' → HwReachable w'

structure HwSafe (w : HwWorld) : Prop where
  bounded : ∀ l ∈ w.released, l < w.hwCounter
  nodup   : w.released.Nodup

theorem hw_safe_preserved {w w' : HwWorld} (hSafe : HwSafe w) (hStep : HwStep w w') :
    HwSafe w' := by
  cases hStep with
  | reserveAndSign =>
    refine ⟨?_, ?_⟩
    · intro l hl
      simp only [List.mem_cons] at hl
      cases hl with
      | inl heq => subst heq; dsimp; omega
      | inr hmem =>
        have hlt := hSafe.bounded l hmem
        dsimp; omega
    · dsimp
      rw [List.nodup_cons]
      refine ⟨?_, hSafe.nodup⟩
      intro hmem
      have hlt := hSafe.bounded w.hwCounter hmem
      omega
  | crashBurnAfterHwStep =>
    refine ⟨?_, hSafe.nodup⟩
    intro l hl
    have hlt := hSafe.bounded l hl
    dsimp; omega
  | takeSnapshot _ _ => exact ⟨hSafe.bounded, hSafe.nodup⟩
  | rollbackToSnapshot _ _ => exact ⟨hSafe.bounded, hSafe.nodup⟩
  | cloneFromSnapshot _ _ => exact ⟨hSafe.bounded, hSafe.nodup⟩
  | softwareStateReplaced _ _ => exact ⟨hSafe.bounded, hSafe.nodup⟩

theorem hw_reachable_safe {w : HwWorld} (hReach : HwReachable w) : HwSafe w := by
  induction hReach with
  | init =>
    refine ⟨?_, List.nodup_nil⟩
    intro l hl; cases hl
  | step _ hStep ih => exact hw_safe_preserved ih hStep

/-- THEOREM 1a. In the indivisible model no leaf is released twice in any reachable state, including states
    reached through arbitrary replacement of software state. -/
theorem hw_counter_zero_leaf_reuse {w : HwWorld} (hReach : HwReachable w) :
    w.released.Nodup :=
  (hw_reachable_safe hReach).nodup


/-! ============================================================================
    PART 1b: counter stepped first, leaf then held in signer memory until signed
    ============================================================================ -/

structure SplitWorld where
  hwCounter : Nat                 -- outside every snapshot
  pending   : Option Nat          -- leaf reserved from the counter, held in signer memory, not yet signed
  memSnaps  : List (Option Nat)   -- saved copies of signer memory
  released  : List Nat
  deriving Repr

/-- Crash and cold restart only. Saving a copy of memory is allowed; restoring one is not. -/
inductive SplitStep : SplitWorld → SplitWorld → Prop
  | reserve (w : SplitWorld) :
      SplitStep w {
        hwCounter := w.hwCounter + 1
        pending   := some w.hwCounter
        memSnaps  := w.memSnaps
        released  := w.released
      }
  | sign (w : SplitWorld) (k : Nat) (hPend : w.pending = some k) :
      SplitStep w {
        hwCounter := w.hwCounter
        pending   := none
        memSnaps  := w.memSnaps
        released  := k :: w.released
      }
  | crash (w : SplitWorld) :
      -- memory is lost; a pending leaf is never released
      SplitStep w {
        hwCounter := w.hwCounter
        pending   := none
        memSnaps  := w.memSnaps
        released  := w.released
      }
  | snapshotLive (w : SplitWorld) :
      SplitStep w {
        hwCounter := w.hwCounter
        pending   := w.pending
        memSnaps  := w.pending :: w.memSnaps
        released  := w.released
      }

inductive SplitReachable : SplitWorld → Prop
  | init : SplitReachable { hwCounter := 0, pending := none, memSnaps := [], released := [] }
  | step {w w' : SplitWorld} : SplitReachable w → SplitStep w w' → SplitReachable w'

structure SplitSafe (w : SplitWorld) : Prop where
  bounded : ∀ l ∈ w.released, l < w.hwCounter
  nodup   : w.released.Nodup
  pendOk  : ∀ k, w.pending = some k → k < w.hwCounter ∧ k ∉ w.released

theorem split_safe_preserved {w w' : SplitWorld} (hSafe : SplitSafe w) (hStep : SplitStep w w') :
    SplitSafe w' := by
  cases hStep with
  | reserve =>
    refine ⟨?_, hSafe.nodup, ?_⟩
    · intro l hl
      have hlt := hSafe.bounded l hl
      dsimp; omega
    · intro k hk
      dsimp at hk
      have hEq : w.hwCounter = k := Option.some.inj hk
      subst hEq
      refine ⟨by dsimp; omega, ?_⟩
      intro hmem
      have hlt := hSafe.bounded w.hwCounter hmem
      omega
  | sign k hPend =>
    have hp := hSafe.pendOk k hPend
    refine ⟨?_, ?_, ?_⟩
    · intro l hl
      simp only [List.mem_cons] at hl
      cases hl with
      | inl heq => subst heq; exact hp.1
      | inr hmem => exact hSafe.bounded l hmem
    · dsimp
      rw [List.nodup_cons]
      exact ⟨hp.2, hSafe.nodup⟩
    · intro k' hk'
      cases hk'
  | crash =>
    refine ⟨hSafe.bounded, hSafe.nodup, ?_⟩
    intro k hk
    cases hk
  | snapshotLive => exact ⟨hSafe.bounded, hSafe.nodup, hSafe.pendOk⟩

theorem split_reachable_safe {w : SplitWorld} (hReach : SplitReachable w) : SplitSafe w := by
  induction hReach with
  | init =>
    refine ⟨?_, List.nodup_nil, ?_⟩
    · intro l hl; cases hl
    · intro k hk; cases hk
  | step _ hStep ih => exact split_safe_preserved ih hStep

/-- THEOREM 1b (positive). With crashes and cold restarts only, the split signer releases no leaf twice. -/
theorem split_cold_zero_leaf_reuse {w : SplitWorld} (hReach : SplitReachable w) :
    w.released.Nodup :=
  (split_reachable_safe hReach).nodup

/-- The split signer plus a restore of saved signer memory. The counter is untouched by the restore. -/
inductive SplitStepLive : SplitWorld → SplitWorld → Prop
  | base {w w' : SplitWorld} : SplitStep w w' → SplitStepLive w w'
  | restoreLive (w : SplitWorld) (s : Option Nat) (hs : s ∈ w.memSnaps) :
      SplitStepLive w {
        hwCounter := w.hwCounter
        pending   := s
        memSnaps  := w.memSnaps
        released  := w.released
      }

inductive SplitReachableLive : SplitWorld → Prop
  | init : SplitReachableLive { hwCounter := 0, pending := none, memSnaps := [], released := [] }
  | step {w w' : SplitWorld} : SplitReachableLive w → SplitStepLive w w' → SplitReachableLive w'

/-- THEOREM 1b (negative). Reserve, save memory, sign, restore memory, sign: leaf 0 is released twice even
    though the counter is outside the snapshot and steps once per leaf. -/
theorem split_live_restore_reuses_leaf :
    ∃ w : SplitWorld, SplitReachableLive w ∧ ¬ w.released.Nodup := by
  let w0 : SplitWorld := { hwCounter := 0, pending := none, memSnaps := [], released := [] }
  let w1 : SplitWorld := { hwCounter := 1, pending := some 0, memSnaps := [], released := [] }
  let w2 : SplitWorld := { hwCounter := 1, pending := some 0, memSnaps := [some 0], released := [] }
  let w3 : SplitWorld := { hwCounter := 1, pending := none, memSnaps := [some 0], released := [0] }
  let w4 : SplitWorld := { hwCounter := 1, pending := some 0, memSnaps := [some 0], released := [0] }
  let w5 : SplitWorld := { hwCounter := 1, pending := none, memSnaps := [some 0], released := [0, 0] }
  have h0 : SplitReachableLive w0 := SplitReachableLive.init
  have h1 : SplitReachableLive w1 := SplitReachableLive.step h0 (SplitStepLive.base (SplitStep.reserve w0))
  have h2 : SplitReachableLive w2 := SplitReachableLive.step h1 (SplitStepLive.base (SplitStep.snapshotLive w1))
  have h3 : SplitReachableLive w3 := SplitReachableLive.step h2 (SplitStepLive.base (SplitStep.sign w2 0 rfl))
  have h4 : SplitReachableLive w4 :=
    SplitReachableLive.step h3 (SplitStepLive.restoreLive w3 (some 0) (by simp [w3]))
  have h5 : SplitReachableLive w5 := SplitReachableLive.step h4 (SplitStepLive.base (SplitStep.sign w4 0 rfl))
  exact ⟨w5, h5, by simp [w5]⟩


/-! ============================================================================
    PART 2a: batch reservation, crash and cold restart only (scope of the v1 theorem)
    ============================================================================ -/

/-- A live signer holds a lease on the window `[epoch * B, (epoch + 1) * B)` in memory. -/
structure BatchWorld (B : Nat) where
  hwCounter     : Nat          -- next unallocated epoch; outside every snapshot
  activeEpoch   : Option Nat   -- epoch of the live lease, if any
  nextOffset    : Nat          -- next offset inside the live lease
  released      : List Nat     -- every leaf index ever released
  lastCrashBurn : Nat          -- leaves discarded by the most recent crash recovery
  deriving Repr

/-- The only recovery step, `crashOrRollbackReset`, discards the live lease. There is no step that puts an
    earlier `(activeEpoch, nextOffset)` back, so this system models crash and cold restart, not a restore of
    signer memory. -/
inductive BatchStep (B : Nat) (hB : 0 < B) : BatchWorld B → BatchWorld B → Prop
  | reserveBatch (w : BatchWorld B) :
      BatchStep B hB w {
        hwCounter     := w.hwCounter + 1
        activeEpoch   := some w.hwCounter
        nextOffset    := 0
        released      := w.released
        lastCrashBurn := w.lastCrashBurn
      }
  | signInBatch (w : BatchWorld B) (e : Nat)
      (hAct : w.activeEpoch = some e)
      (hEpochFresh : e + 1 = w.hwCounter)
      (hOff : w.nextOffset < B) :
      BatchStep B hB w {
        hwCounter     := w.hwCounter
        activeEpoch   := some e
        nextOffset    := w.nextOffset + 1
        released      := (e * B + w.nextOffset) :: w.released
        lastCrashBurn := w.lastCrashBurn
      }
  | crashOrRollbackReset (w : BatchWorld B) :
      BatchStep B hB w {
        hwCounter     := w.hwCounter
        activeEpoch   := none
        nextOffset    := 0
        released      := w.released
        lastCrashBurn := B - w.nextOffset
      }

inductive BatchReachable (B : Nat) (hB : 0 < B) : BatchWorld B → Prop
  | init : BatchReachable B hB {
      hwCounter := 0, activeEpoch := none, nextOffset := 0, released := [], lastCrashBurn := 0 }
  | step {w w' : BatchWorld B} :
      BatchReachable B hB w → BatchStep B hB w w' → BatchReachable B hB w'

/-- Invariant used for 2a and 2c. `live` constrains the lease only while its epoch is the newest one. -/
structure BatchSafe (B : Nat) (w : BatchWorld B) : Prop where
  nodup       : w.released.Nodup
  burnBounded : w.lastCrashBurn ≤ B
  below       : ∀ l ∈ w.released, l < w.hwCounter * B
  epochLt     : ∀ e, w.activeEpoch = some e → e < w.hwCounter
  live        : ∀ e, w.activeEpoch = some e → e + 1 = w.hwCounter →
                  w.nextOffset ≤ B ∧ ∀ l ∈ w.released, l < e * B + w.nextOffset

theorem batch_safe_preserved {B : Nat} (hB : 0 < B) {w w' : BatchWorld B}
    (hSafe : BatchSafe B w) (hStep : BatchStep B hB w w') :
    BatchSafe B w' := by
  cases hStep with
  | reserveBatch =>
    refine ⟨hSafe.nodup, hSafe.burnBounded, ?_, ?_, ?_⟩
    · intro l hl
      exact Nat.lt_of_lt_of_le (hSafe.below l hl) (Nat.mul_le_mul_right B (Nat.le_succ w.hwCounter))
    · intro e he
      have hEq : w.hwCounter = e := Option.some.inj he
      dsimp; omega
    · intro e he _
      have hEq : w.hwCounter = e := Option.some.inj he
      subst hEq
      refine ⟨Nat.zero_le B, ?_⟩
      intro l hl
      have hlt := hSafe.below l hl
      dsimp; omega
  | signInBatch e hAct hEpochFresh hOff =>
    obtain ⟨_, hlt⟩ := hSafe.live e hAct hEpochFresh
    have hmul : (e + 1) * B = e * B + B := Nat.succ_mul e B
    refine ⟨?_, hSafe.burnBounded, ?_, ?_, ?_⟩
    · dsimp
      rw [List.nodup_cons]
      refine ⟨?_, hSafe.nodup⟩
      intro hmem
      have hl1 := hlt (e * B + w.nextOffset) hmem
      omega
    · intro l hl
      simp only [List.mem_cons] at hl
      cases hl with
      | inl hlEq =>
        subst hlEq
        dsimp
        rw [← hEpochFresh, hmul]
        omega
      | inr hmem => exact hSafe.below l hmem
    · intro e' he'
      have hEq : e = e' := Option.some.inj he'
      dsimp; omega
    · intro e' he' _
      have hEq : e = e' := Option.some.inj he'
      subst hEq
      refine ⟨Nat.succ_le_of_lt hOff, ?_⟩
      intro l hl
      simp only [List.mem_cons] at hl
      cases hl with
      | inl hlEq => subst hlEq; dsimp; omega
      | inr hmem =>
        have hl1 := hlt l hmem
        dsimp; omega
  | crashOrRollbackReset =>
    refine ⟨hSafe.nodup, Nat.sub_le B w.nextOffset, hSafe.below, ?_, ?_⟩
    · intro e he; cases he
    · intro e he; cases he

theorem batch_init_safe (B : Nat) : BatchSafe B
    { hwCounter := 0, activeEpoch := none, nextOffset := 0, released := [], lastCrashBurn := 0 } := by
  refine ⟨List.nodup_nil, Nat.zero_le B, ?_, ?_, ?_⟩
  · intro l hl; cases hl
  · intro e he; cases he
  · intro e he; cases he

theorem batch_reachable_safe {B : Nat} (hB : 0 < B) {w : BatchWorld B}
    (hReach : BatchReachable B hB w) : BatchSafe B w := by
  induction hReach with
  | init => exact batch_init_safe B
  | step _ hStep ih => exact batch_safe_preserved hB ih hStep

/-- THEOREM 2a. Under batch reservation, signing, and crash recovery that discards the live lease, no leaf is
    released twice and each recovery discards at most `B` leaves. Scope: crash and cold restart. It says
    nothing about a restore of signer memory; see 2b. -/
theorem batch_zero_reuse_and_bounded_burn {B : Nat} (hB : 0 < B) {w : BatchWorld B}
    (hReach : BatchReachable B hB w) :
    w.released.Nodup ∧ w.lastCrashBurn ≤ B :=
  let h := batch_reachable_safe hB hReach
  ⟨h.nodup, h.burnBounded⟩


/-! ============================================================================
    PART 2b: batch reservation plus a restore of the live lease (audit finding A)
    Model and proof from audit_craig_work/AuditAddendum.lean, section A.
    ============================================================================ -/

inductive BatchStepLive (B : Nat) (hB : 0 < B) : BatchWorld B → BatchWorld B → Prop
  | base {w w' : BatchWorld B} : BatchStep B hB w w' → BatchStepLive B hB w w'
  | restoreLiveLease (w : BatchWorld B) (k : Nat) (hk : k ≤ w.nextOffset) :
      -- memory-inclusive rollback or live clone: same epoch, earlier offset, counter untouched
      BatchStepLive B hB w {
        hwCounter     := w.hwCounter
        activeEpoch   := w.activeEpoch
        nextOffset    := k
        released      := w.released
        lastCrashBurn := w.lastCrashBurn
      }

inductive BatchReachableLive (B : Nat) (hB : 0 < B) : BatchWorld B → Prop
  | init : BatchReachableLive B hB {
      hwCounter := 0, activeEpoch := none, nextOffset := 0, released := [], lastCrashBurn := 0 }
  | step {w w' : BatchWorld B} :
      BatchReachableLive B hB w → BatchStepLive B hB w w' → BatchReachableLive B hB w'

/-- THEOREM 2b. For every batch size, a state with a leaf released twice is reachable once the live lease can
    be restored. The epoch guard `e + 1 = hwCounter` still passes because the counter did not move. -/
theorem batch_live_restore_reuses_leaf (B : Nat) (hB : 0 < B) :
    ∃ w : BatchWorld B, BatchReachableLive B hB w ∧ ¬ w.released.Nodup := by
  let w0 : BatchWorld B :=
    { hwCounter := 0, activeEpoch := none, nextOffset := 0, released := [], lastCrashBurn := 0 }
  let w1 : BatchWorld B :=
    { hwCounter := 1, activeEpoch := some 0, nextOffset := 0, released := [], lastCrashBurn := 0 }
  let w2 : BatchWorld B :=
    { hwCounter := 1, activeEpoch := some 0, nextOffset := 1, released := [0 * B + 0], lastCrashBurn := 0 }
  let w3 : BatchWorld B :=
    { hwCounter := 1, activeEpoch := some 0, nextOffset := 0, released := [0 * B + 0], lastCrashBurn := 0 }
  let w4 : BatchWorld B :=
    { hwCounter := 1, activeEpoch := some 0, nextOffset := 1, released := [0 * B + 0, 0 * B + 0],
      lastCrashBurn := 0 }
  have h0 : BatchReachableLive B hB w0 := BatchReachableLive.init
  have h1 : BatchReachableLive B hB w1 :=
    BatchReachableLive.step h0 (BatchStepLive.base (BatchStep.reserveBatch w0))
  have h2 : BatchReachableLive B hB w2 :=
    BatchReachableLive.step h1 (BatchStepLive.base (BatchStep.signInBatch w1 0 rfl rfl hB))
  have h3 : BatchReachableLive B hB w3 :=
    BatchReachableLive.step h2 (BatchStepLive.restoreLiveLease w2 0 (Nat.zero_le _))
  have h4 : BatchReachableLive B hB w4 :=
    BatchReachableLive.step h3 (BatchStepLive.base (BatchStep.signInBatch w3 0 rfl rfl hB))
  exact ⟨w4, h4, by simp [w4]⟩


/-! ============================================================================
    PART 2c: the same restore, when every restore also steps the counter
    ============================================================================ -/

/-- `restoreObserved` is `restoreLiveLease` with one change: the counter advances. That is an assumption about
    the platform (the restore is visible to whatever holds the counter). The restored lease then fails the
    guard `e + 1 = hwCounter`, so the signer must reserve a fresh batch. -/
inductive BatchStepObs (B : Nat) (hB : 0 < B) : BatchWorld B → BatchWorld B → Prop
  | base {w w' : BatchWorld B} : BatchStep B hB w w' → BatchStepObs B hB w w'
  | restoreObserved (w : BatchWorld B) (k : Nat) (hk : k ≤ w.nextOffset) :
      BatchStepObs B hB w {
        hwCounter     := w.hwCounter + 1
        activeEpoch   := w.activeEpoch
        nextOffset    := k
        released      := w.released
        lastCrashBurn := w.lastCrashBurn
      }

inductive BatchReachableObs (B : Nat) (hB : 0 < B) : BatchWorld B → Prop
  | init : BatchReachableObs B hB {
      hwCounter := 0, activeEpoch := none, nextOffset := 0, released := [], lastCrashBurn := 0 }
  | step {w w' : BatchWorld B} :
      BatchReachableObs B hB w → BatchStepObs B hB w w' → BatchReachableObs B hB w'

theorem batch_obs_safe_preserved {B : Nat} (hB : 0 < B) {w w' : BatchWorld B}
    (hSafe : BatchSafe B w) (hStep : BatchStepObs B hB w w') :
    BatchSafe B w' := by
  cases hStep with
  | base h => exact batch_safe_preserved hB hSafe h
  | restoreObserved k hk =>
    refine ⟨hSafe.nodup, hSafe.burnBounded, ?_, ?_, ?_⟩
    · intro l hl
      exact Nat.lt_of_lt_of_le (hSafe.below l hl) (Nat.mul_le_mul_right B (Nat.le_succ w.hwCounter))
    · intro e he
      have hlt := hSafe.epochLt e he
      dsimp; omega
    · intro e he hFresh
      have hlt := hSafe.epochLt e he
      dsimp at hFresh
      omega

theorem batch_obs_reachable_safe {B : Nat} (hB : 0 < B) {w : BatchWorld B}
    (hReach : BatchReachableObs B hB w) : BatchSafe B w := by
  induction hReach with
  | init => exact batch_init_safe B
  | step _ hStep ih => exact batch_obs_safe_preserved hB ih hStep

/-- THEOREM 2c. If every restore of the live lease also advances the counter, no leaf is released twice. -/
theorem batch_observed_restore_zero_reuse {B : Nat} (hB : 0 < B) {w : BatchWorld B}
    (hReach : BatchReachableObs B hB w) :
    w.released.Nodup :=
  (batch_obs_reachable_safe hB hReach).nodup


/-! ============================================================================
    PART 3: a software-only hash chain does not see a rollback (audit finding B)
    Replaces v1's `software_hash_chain_does_not_prevent_rollback_reuse`, whose statement did not tie the
    released list to the chains. Model and proofs from audit_craig_work/AuditAddendum.lean, section B.
    ============================================================================ -/

structure ChainEntry where
  prevHash  : Nat
  leafIdx   : Nat
  entryHash : Nat
  deriving DecidableEq, Repr

/-- Stand-in for a hash. The theorems below use no property of it beyond being a function. -/
def chainHash (prev leaf : Nat) : Nat := prev * 131 + leaf + 1

/-- Chain check: every entry's hash matches its content and links to the entry before it. -/
def validChain : List ChainEntry → Nat → Bool
  | [], _ => true
  | e :: rest, expectedHead =>
      (e.entryHash == expectedHead) &&
      (e.entryHash == chainHash e.prevHash e.leafIdx) &&
      validChain rest e.prevHash

def headHash : List ChainEntry → Nat
  | [] => 0
  | e :: _ => e.entryHash

/-- A software-only signer: the next leaf is the length of the chain on disk. -/
structure SwWorld where
  disk      : List ChainEntry
  snapshots : List (List ChainEntry)
  released  : List Nat

def signEntry (disk : List ChainEntry) : ChainEntry :=
  { prevHash := headHash disk, leafIdx := disk.length, entryHash := chainHash (headHash disk) disk.length }

inductive SwStep : SwWorld → SwWorld → Prop
  | sign (w : SwWorld) :
      SwStep w { w with disk := signEntry w.disk :: w.disk, released := w.disk.length :: w.released }
  | snapshot (w : SwWorld) : SwStep w { w with snapshots := w.disk :: w.snapshots }
  | rollback (w : SwWorld) (s : List ChainEntry) (hs : s ∈ w.snapshots) : SwStep w { w with disk := s }

inductive SwReachable : SwWorld → Prop
  | init : SwReachable { disk := [], snapshots := [], released := [] }
  | step {w w' : SwWorld} : SwReachable w → SwStep w w' → SwReachable w'

theorem valid_after_sign (d : List ChainEntry) (h : validChain d (headHash d) = true) :
    validChain (signEntry d :: d) (headHash (signEntry d :: d)) = true := by
  show validChain (signEntry d :: d) (signEntry d).entryHash = true
  simp only [validChain, signEntry, beq_self_eq_true, Bool.true_and]
  exact h

/-- THEOREM 3a. The chain check passes in every reachable state, on disk and in every snapshot, so it cannot
    distinguish a state reached through a rollback from one that was not. -/
theorem sw_chain_always_verifies {w : SwWorld} (hR : SwReachable w) :
    validChain w.disk (headHash w.disk) = true ∧
    ∀ s ∈ w.snapshots, validChain s (headHash s) = true := by
  induction hR with
  | init => exact ⟨rfl, by intro s hs; cases hs⟩
  | step _ hStep ih =>
    cases hStep with
    | sign => exact ⟨valid_after_sign _ ih.1, ih.2⟩
    | snapshot =>
      refine ⟨ih.1, ?_⟩
      intro s hs
      simp only [List.mem_cons] at hs
      cases hs with
      | inl h => subst h; exact ih.1
      | inr h => exact ih.2 s h
    | rollback s hs => exact ⟨ih.2 s hs, ih.2⟩

/-- THEOREM 3b. Snapshot, sign, roll back, sign: leaf 0 is released twice in a reachable state whose chain
    verifies. -/
theorem sw_rollback_reuses_leaf :
    ∃ w : SwWorld, SwReachable w ∧ validChain w.disk (headHash w.disk) = true ∧ ¬ w.released.Nodup := by
  let w0 : SwWorld := { disk := [], snapshots := [], released := [] }
  let w1 : SwWorld := { w0 with snapshots := w0.disk :: w0.snapshots }
  let w2 : SwWorld := { w1 with disk := signEntry w1.disk :: w1.disk, released := w1.disk.length :: w1.released }
  let w3 : SwWorld := { w2 with disk := [] }
  let w4 : SwWorld := { w3 with disk := signEntry w3.disk :: w3.disk, released := w3.disk.length :: w3.released }
  have h0 : SwReachable w0 := SwReachable.init
  have h1 : SwReachable w1 := SwReachable.step h0 (SwStep.snapshot w0)
  have h2 : SwReachable w2 := SwReachable.step h1 (SwStep.sign w1)
  have h3 : SwReachable w3 := SwReachable.step h2 (SwStep.rollback w2 [] (by simp [w2, w1, w0]))
  have h4 : SwReachable w4 := SwReachable.step h3 (SwStep.sign w3)
  exact ⟨w4, h4, (sw_chain_always_verifies h4).1, by simp [w4, w3, w2, w1, w0]⟩


/-! ============================================================================
    PART 4: custody gate over decoded fields, with token amounts and recipients (audit finding C)
    ============================================================================ -/

inductive TxOp where
  | call
  | delegateCall
  deriving DecidableEq, Repr

/-- One inner call of a Safe transaction, as decoded from raw bytes. Decoding itself is not modelled.
    A plain native transfer has `hasCalldata = false`; its recipient is `target`.
    An ERC-20 transfer has `isTokenTransfer = true`: `target` is the token contract and the calldata is exactly
    `transfer(tokenRecipient, tokenAmount)`. -/
structure RawTx where
  decodedOk       : Bool
  op              : TxOp
  target          : Nat
  valueWei        : Nat
  writesImplSlot  : Bool
  hasCalldata     : Bool
  isTokenTransfer : Bool
  tokenRecipient  : Nat
  tokenAmount     : Nat
  deriving DecidableEq, Repr

/-- Policy and window state. Recipients and token contracts are separate lists: a listed token contract is
    not a permitted destination for funds, and a listed recipient is not a contract the gate will call with
    calldata. Caps and spent counters are per asset. -/
structure CustodyPolicy where
  safe            : Nat           -- the Safe's own address; a call to it is refused
  recipients      : List Nat      -- allowlisted recipients
  tokens          : List Nat      -- listed ERC-20 contracts
  nativeCapWei    : Nat
  nativeSpentWei  : Nat
  tokenCap        : Nat → Nat     -- window cap per token contract, in token base units
  tokenSpent      : Nat → Nat
  timeLockMinSec  : Nat
  recipientAgeSec : Nat → Nat     -- seconds since the recipient was put on the allowlist

inductive GateDecision where
  | approve
  | reject
  deriving DecidableEq, Repr

/-- What an interface or a model says about the transaction. The gate takes it and never reads it. -/
structure UntrustedClaim where
  uiDisplayText : String
  llmApproved   : Bool
  ownerOverride : Bool
  deriving DecidableEq, Repr

/-- Conditions for an ERC-20 transfer. Zero native value is required, not rewarded: the token amount is
    checked against the token's cap and the recipient against the allowlist and the time lock. -/
def tokenOk (p : CustodyPolicy) (tx : RawTx) : Bool :=
  (tx.valueWei == 0) &&
  decide (tx.target ∈ p.tokens) &&
  decide (tx.tokenRecipient ∈ p.recipients) &&
  decide (p.timeLockMinSec ≤ p.recipientAgeSec tx.tokenRecipient) &&
  decide (p.tokenSpent tx.target + tx.tokenAmount ≤ p.tokenCap tx.target)

/-- Conditions for a plain native transfer to `target`. -/
def nativeOk (p : CustodyPolicy) (tx : RawTx) : Bool :=
  (!tx.hasCalldata) &&
  decide (tx.target ∉ p.tokens) &&
  decide (tx.target ∈ p.recipients) &&
  decide (p.timeLockMinSec ≤ p.recipientAgeSec tx.target) &&
  decide (p.nativeSpentWei + tx.valueWei ≤ p.nativeCapWei)

def gateOk (p : CustodyPolicy) (tx : RawTx) : Bool :=
  tx.decodedOk &&
  (tx.op == TxOp.call) &&
  (!tx.writesImplSlot) &&
  decide (tx.target ≠ p.safe) &&
  (if tx.isTokenTransfer then tokenOk p tx else nativeOk p tx)

def evalCustodyGate (p : CustodyPolicy) (tx : RawTx) (_claim : UntrustedClaim) : GateDecision :=
  if gateOk p tx then GateDecision.approve else GateDecision.reject

/-- THEOREM 4a. A transaction that did not decode is rejected. -/
theorem custody_fail_closed_decode (p : CustodyPolicy) (tx : RawTx) (c : UntrustedClaim)
    (hBad : tx.decodedOk = false) :
    evalCustodyGate p tx c = GateDecision.reject := by
  simp [evalCustodyGate, gateOk, hBad]

/-- THEOREM 4b. A DELEGATECALL is rejected. -/
theorem custody_blocks_delegatecall (p : CustodyPolicy) (tx : RawTx) (c : UntrustedClaim)
    (hDel : tx.op = TxOp.delegateCall) :
    evalCustodyGate p tx c = GateDecision.reject := by
  simp [evalCustodyGate, gateOk, hDel]

/-- THEOREM 4c. A call flagged as writing the implementation slot is rejected. -/
theorem custody_blocks_impl_slot_write (p : CustodyPolicy) (tx : RawTx) (c : UntrustedClaim)
    (hImpl : tx.writesImplSlot = true) :
    evalCustodyGate p tx c = GateDecision.reject := by
  simp [evalCustodyGate, gateOk, hImpl]

/-- THEOREM 4d. A call to the Safe itself is rejected. -/
theorem custody_blocks_self_call (p : CustodyPolicy) (tx : RawTx) (c : UntrustedClaim)
    (hSelf : tx.target = p.safe) :
    evalCustodyGate p tx c = GateDecision.reject := by
  simp [evalCustodyGate, gateOk, hSelf]

/-- THEOREM 4e. Calldata that is not a recognised token transfer is rejected, whatever the target and
    whatever the native value. This covers approvals, unknown selectors and unlisted contracts. -/
theorem custody_blocks_unrecognised_calldata (p : CustodyPolicy) (tx : RawTx) (c : UntrustedClaim)
    (hData : tx.hasCalldata = true) (hNotTok : tx.isTokenTransfer = false) :
    evalCustodyGate p tx c = GateDecision.reject := by
  simp [evalCustodyGate, gateOk, nativeOk, hData, hNotTok]

/-- THEOREM 4f. A token transfer on a contract that is not a listed token is rejected. -/
theorem custody_blocks_unlisted_token_contract (p : CustodyPolicy) (tx : RawTx) (c : UntrustedClaim)
    (hTok : tx.isTokenTransfer = true) (hNotIn : tx.target ∉ p.tokens) :
    evalCustodyGate p tx c = GateDecision.reject := by
  simp [evalCustodyGate, gateOk, tokenOk, hTok, hNotIn]

/-- THEOREM 4g. A token transfer that also carries native value is rejected. -/
theorem custody_blocks_token_call_with_native_value (p : CustodyPolicy) (tx : RawTx) (c : UntrustedClaim)
    (hTok : tx.isTokenTransfer = true) (hVal : tx.valueWei ≠ 0) :
    evalCustodyGate p tx c = GateDecision.reject := by
  simp [evalCustodyGate, gateOk, tokenOk, hTok, hVal]

/-- THEOREM 4h. A token transfer to a recipient that is not on the allowlist is rejected. -/
theorem custody_blocks_unlisted_token_recipient (p : CustodyPolicy) (tx : RawTx) (c : UntrustedClaim)
    (hTok : tx.isTokenTransfer = true) (hNotIn : tx.tokenRecipient ∉ p.recipients) :
    evalCustodyGate p tx c = GateDecision.reject := by
  simp [evalCustodyGate, gateOk, tokenOk, hTok, hNotIn]

/-- THEOREM 4i. A native transfer to a recipient that is not on the allowlist is rejected. -/
theorem custody_blocks_unlisted_native_recipient (p : CustodyPolicy) (tx : RawTx) (c : UntrustedClaim)
    (hNotTok : tx.isTokenTransfer = false) (hNotIn : tx.target ∉ p.recipients) :
    evalCustodyGate p tx c = GateDecision.reject := by
  simp [evalCustodyGate, gateOk, nativeOk, hNotTok, hNotIn]

/-- THEOREM 4j. A native transfer to a listed token contract is rejected, even if that address is also on
    the recipient list. -/
theorem custody_blocks_native_transfer_to_token_contract (p : CustodyPolicy) (tx : RawTx)
    (c : UntrustedClaim) (hNotTok : tx.isTokenTransfer = false) (hIn : tx.target ∈ p.tokens) :
    evalCustodyGate p tx c = GateDecision.reject := by
  simp [evalCustodyGate, gateOk, nativeOk, hNotTok, hIn]

/-- THEOREM 4k. A token transfer that would exceed the token's window cap is rejected. -/
theorem custody_enforces_token_cap (p : CustodyPolicy) (tx : RawTx) (c : UntrustedClaim)
    (hTok : tx.isTokenTransfer = true)
    (hOver : p.tokenCap tx.target < p.tokenSpent tx.target + tx.tokenAmount) :
    evalCustodyGate p tx c = GateDecision.reject := by
  have hNotLe : ¬ (p.tokenSpent tx.target + tx.tokenAmount ≤ p.tokenCap tx.target) := by omega
  simp [evalCustodyGate, gateOk, tokenOk, hTok, hNotLe]

/-- THEOREM 4l. A native transfer that would exceed the native window cap is rejected. -/
theorem custody_enforces_native_cap (p : CustodyPolicy) (tx : RawTx) (c : UntrustedClaim)
    (hNotTok : tx.isTokenTransfer = false)
    (hOver : p.nativeCapWei < p.nativeSpentWei + tx.valueWei) :
    evalCustodyGate p tx c = GateDecision.reject := by
  have hNotLe : ¬ (p.nativeSpentWei + tx.valueWei ≤ p.nativeCapWei) := by omega
  simp [evalCustodyGate, gateOk, nativeOk, hNotTok, hNotLe]

/-- THEOREM 4m. A token transfer to a recipient whose time lock has not elapsed is rejected. There is no
    hypothesis on `valueWei`: zero native value gives no exemption. -/
theorem custody_enforces_timelock_token (p : CustodyPolicy) (tx : RawTx) (c : UntrustedClaim)
    (hTok : tx.isTokenTransfer = true)
    (hEarly : p.recipientAgeSec tx.tokenRecipient < p.timeLockMinSec) :
    evalCustodyGate p tx c = GateDecision.reject := by
  have hNotLe : ¬ (p.timeLockMinSec ≤ p.recipientAgeSec tx.tokenRecipient) := by omega
  simp [evalCustodyGate, gateOk, tokenOk, hTok, hNotLe]

/-- THEOREM 4n. A native transfer to a recipient whose time lock has not elapsed is rejected, for any amount
    including zero. -/
theorem custody_enforces_timelock_native (p : CustodyPolicy) (tx : RawTx) (c : UntrustedClaim)
    (hNotTok : tx.isTokenTransfer = false)
    (hEarly : p.recipientAgeSec tx.target < p.timeLockMinSec) :
    evalCustodyGate p tx c = GateDecision.reject := by
  have hNotLe : ¬ (p.timeLockMinSec ≤ p.recipientAgeSec tx.target) := by omega
  simp [evalCustodyGate, gateOk, nativeOk, hNotTok, hNotLe]

/-- THEOREM 4o. The decision does not depend on the claim. -/
theorem custody_invariant_to_hijacked_ui (p : CustodyPolicy) (tx : RawTx)
    (c1 c2 : UntrustedClaim) :
    evalCustodyGate p tx c1 = evalCustodyGate p tx c2 := by
  rfl

/-- THEOREM 4p (audit finding C, general form). The v1 gate approved every zero-value call to a listed
    contract. Here a zero-value call to a listed token contract is rejected unless it is a recognised token
    transfer. -/
theorem custody_zero_value_call_to_listed_contract_not_exempt (p : CustodyPolicy) (tx : RawTx)
    (c : UntrustedClaim) (_hZero : tx.valueWei = 0) (_hListed : tx.target ∈ p.tokens)
    (hData : tx.hasCalldata = true) (hNotTok : tx.isTokenTransfer = false) :
    evalCustodyGate p tx c = GateDecision.reject :=
  custody_blocks_unrecognised_calldata p tx c hData hNotTok

/-- THEOREM 4q (audit finding C, the addendum's concrete case). Cap fully spent, time lock one hour short,
    zero native value, token contract 7 listed, recipient 9 listed: v1 approved, v2 rejects. -/
theorem custody_rejects_audit_counterexample :
    evalCustodyGate
      { safe := 1, recipients := [9], tokens := [7], nativeCapWei := 100, nativeSpentWei := 100,
        tokenCap := fun _ => 100, tokenSpent := fun _ => 100, timeLockMinSec := 86400,
        recipientAgeSec := fun _ => 82800 }
      { decodedOk := true, op := TxOp.call, target := 7, valueWei := 0, writesImplSlot := false,
        hasCalldata := true, isTokenTransfer := true, tokenRecipient := 9, tokenAmount := 1 }
      { uiDisplayText := "", llmApproved := false, ownerOverride := false } = GateDecision.reject := by
  decide

/-- Each of the two faults in that case is sufficient for rejection on its own: the cap with the lock
    elapsed, and the lock with the cap unspent. -/
theorem custody_rejects_audit_counterexample_cap_alone :
    evalCustodyGate
      { safe := 1, recipients := [9], tokens := [7], nativeCapWei := 100, nativeSpentWei := 0,
        tokenCap := fun _ => 100, tokenSpent := fun _ => 100, timeLockMinSec := 86400,
        recipientAgeSec := fun _ => 90000 }
      { decodedOk := true, op := TxOp.call, target := 7, valueWei := 0, writesImplSlot := false,
        hasCalldata := true, isTokenTransfer := true, tokenRecipient := 9, tokenAmount := 1 }
      { uiDisplayText := "", llmApproved := false, ownerOverride := false } = GateDecision.reject := by
  decide

theorem custody_rejects_audit_counterexample_lock_alone :
    evalCustodyGate
      { safe := 1, recipients := [9], tokens := [7], nativeCapWei := 100, nativeSpentWei := 0,
        tokenCap := fun _ => 100, tokenSpent := fun _ => 0, timeLockMinSec := 86400,
        recipientAgeSec := fun _ => 82800 }
      { decodedOk := true, op := TxOp.call, target := 7, valueWei := 0, writesImplSlot := false,
        hasCalldata := true, isTokenTransfer := true, tokenRecipient := 9, tokenAmount := 1 }
      { uiDisplayText := "", llmApproved := false, ownerOverride := false } = GateDecision.reject := by
  decide

/-- The gate is not vacuous: the same transfer with room under the cap and the lock elapsed is approved. -/
theorem custody_approves_conforming_token_transfer :
    evalCustodyGate
      { safe := 1, recipients := [9], tokens := [7], nativeCapWei := 100, nativeSpentWei := 0,
        tokenCap := fun _ => 100, tokenSpent := fun _ => 0, timeLockMinSec := 86400,
        recipientAgeSec := fun _ => 90000 }
      { decodedOk := true, op := TxOp.call, target := 7, valueWei := 0, writesImplSlot := false,
        hasCalldata := true, isTokenTransfer := true, tokenRecipient := 9, tokenAmount := 1 }
      { uiDisplayText := "", llmApproved := false, ownerOverride := false } = GateDecision.approve := by
  decide

/-! ### Cumulative cap over a sequence of transactions, per asset -/

/-- Window state after an approved transaction: the amount is added to the counter of the asset it moved. -/
def commitSpend (p : CustodyPolicy) (tx : RawTx) : CustodyPolicy :=
  if tx.isTokenTransfer then
    { p with tokenSpent := fun a => if a = tx.target then p.tokenSpent a + tx.tokenAmount else p.tokenSpent a }
  else
    { p with nativeSpentWei := p.nativeSpentWei + tx.valueWei }

def stepLedger (p : CustodyPolicy) (tx : RawTx) (c : UntrustedClaim) : CustodyPolicy :=
  match evalCustodyGate p tx c with
  | GateDecision.approve => commitSpend p tx
  | GateDecision.reject  => p

def runLedger (p : CustodyPolicy) : List (RawTx × UntrustedClaim) → CustodyPolicy
  | [] => p
  | (tx, c) :: rest => runLedger (stepLedger p tx c) rest

/-- Every asset's spent counter is within its cap. -/
structure CapsOk (p : CustodyPolicy) : Prop where
  native : p.nativeSpentWei ≤ p.nativeCapWei
  token  : ∀ a, p.tokenSpent a ≤ p.tokenCap a

theorem approve_token_within_cap (p : CustodyPolicy) (tx : RawTx) (c : UntrustedClaim)
    (hDec : evalCustodyGate p tx c = GateDecision.approve) (hTok : tx.isTokenTransfer = true) :
    p.tokenSpent tx.target + tx.tokenAmount ≤ p.tokenCap tx.target := by
  apply Decidable.byContradiction
  intro hn
  have hRej := custody_enforces_token_cap p tx c hTok (by omega)
  rw [hRej] at hDec
  cases hDec

theorem approve_native_within_cap (p : CustodyPolicy) (tx : RawTx) (c : UntrustedClaim)
    (hDec : evalCustodyGate p tx c = GateDecision.approve) (hNotTok : tx.isTokenTransfer = false) :
    p.nativeSpentWei + tx.valueWei ≤ p.nativeCapWei := by
  apply Decidable.byContradiction
  intro hn
  have hRej := custody_enforces_native_cap p tx c hNotTok (by omega)
  rw [hRej] at hDec
  cases hDec

theorem commitSpend_preserves_caps (p : CustodyPolicy) (tx : RawTx) (c : UntrustedClaim)
    (hDec : evalCustodyGate p tx c = GateDecision.approve) (hCap : CapsOk p) :
    CapsOk (commitSpend p tx) := by
  unfold commitSpend
  cases hTok : tx.isTokenTransfer with
  | false =>
    simp only [Bool.false_eq_true, if_false]
    exact ⟨approve_native_within_cap p tx c hDec hTok, hCap.token⟩
  | true =>
    simp only [if_true]
    refine ⟨hCap.native, ?_⟩
    intro a
    by_cases ha : a = tx.target
    · subst ha
      simp only [if_true]
      exact approve_token_within_cap p tx c hDec hTok
    · simp only [ha, if_false]
      exact hCap.token a

theorem stepLedger_preserves_caps (p : CustodyPolicy) (tx : RawTx) (c : UntrustedClaim)
    (hCap : CapsOk p) : CapsOk (stepLedger p tx c) := by
  unfold stepLedger
  cases hDec : evalCustodyGate p tx c with
  | reject => exact hCap
  | approve => exact commitSpend_preserves_caps p tx c hDec hCap

/-- THEOREM 4r. Across any finite sequence of transactions, approved or rejected, native or token, every
    asset's committed spend stays within that asset's cap. Token transfers with zero native value are counted
    against the token's cap like any other. -/
theorem runLedger_preserves_caps (p : CustodyPolicy) (txs : List (RawTx × UntrustedClaim))
    (hCap : CapsOk p) : CapsOk (runLedger p txs) := by
  induction txs generalizing p with
  | nil => exact hCap
  | cons hd tl ih => exact ih (stepLedger p hd.1 hd.2) (stepLedger_preserves_caps p hd.1 hd.2 hCap)

/-! ### A batch of inner calls (MultiSendCallOnly): approved only if every inner call is approved in turn -/

/-- `some p'` is approval with the resulting window state; `none` is rejection of the whole batch. Checking the
    inner calls in turn against the running counters is the same test as summing each asset over the batch.
    Difference from the Python gate: it refuses an empty batch at decode time; here the empty list is approved
    and changes nothing. -/
def evalBatch (p : CustodyPolicy) (c : UntrustedClaim) : List RawTx → Option CustodyPolicy
  | [] => some p
  | tx :: rest =>
    match evalCustodyGate p tx c with
    | GateDecision.approve => evalBatch (commitSpend p tx) c rest
    | GateDecision.reject  => none

/-- THEOREM 4s. An approved batch leaves every asset within its cap. -/
theorem evalBatch_preserves_caps (c : UntrustedClaim) (txs : List RawTx) :
    ∀ (p p' : CustodyPolicy), evalBatch p c txs = some p' → CapsOk p → CapsOk p' := by
  induction txs with
  | nil =>
    intro p p' h hCap
    have hEq : p = p' := Option.some.inj h
    subst hEq
    exact hCap
  | cons tx rest ih =>
    intro p p' h hCap
    unfold evalBatch at h
    cases hDec : evalCustodyGate p tx c with
    | reject => rw [hDec] at h; cases h
    | approve =>
      rw [hDec] at h
      exact ih (commitSpend p tx) p' h (commitSpend_preserves_caps p tx c hDec hCap)

/-- THEOREM 4t. A batch that contains a DELEGATECALL inner item is rejected, wherever the item sits. -/
theorem evalBatch_blocks_inner_delegatecall (c : UntrustedClaim) (txs : List RawTx) :
    ∀ (p : CustodyPolicy) (tx : RawTx), tx ∈ txs → tx.op = TxOp.delegateCall → evalBatch p c txs = none := by
  induction txs with
  | nil => intro p tx hIn _; cases hIn
  | cons hd rest ih =>
    intro p tx hIn hDel
    unfold evalBatch
    cases hDec : evalCustodyGate p hd c with
    | reject => rfl
    | approve =>
      simp only
      simp only [List.mem_cons] at hIn
      cases hIn with
      | inl hEq =>
        subst hEq
        have hRej := custody_blocks_delegatecall p tx c hDel
        rw [hRej] at hDec
        cases hDec
      | inr hMem => exact ih (commitSpend p hd) tx hMem hDel


/-! ============================================================================
    PART 5: a freeze flag that can only reject
    ============================================================================ -/

def evalWithPlanckFreeze (planckFreeze : Bool) (p : CustodyPolicy) (tx : RawTx) (c : UntrustedClaim) :
    GateDecision :=
  if planckFreeze then GateDecision.reject else evalCustodyGate p tx c

/-- THEOREM 5a. If the gate rejects, the gate with the freeze flag rejects, whatever the flag says. -/
theorem planck_freeze_cannot_bypass_ledger (planckFreeze : Bool) (p : CustodyPolicy)
    (tx : RawTx) (c : UntrustedClaim)
    (hRej : evalCustodyGate p tx c = GateDecision.reject) :
    evalWithPlanckFreeze planckFreeze p tx c = GateDecision.reject := by
  unfold evalWithPlanckFreeze
  cases planckFreeze <;> simp [hRej]

/-- THEOREM 5b. With the flag set, the result is a rejection. -/
theorem planck_freeze_always_denies (p : CustodyPolicy) (tx : RawTx) (c : UntrustedClaim) :
    evalWithPlanckFreeze true p tx c = GateDecision.reject := by
  rfl


/-! ============================================================================
    Axiom report for every theorem in this file
    ============================================================================ -/
#print axioms hw_safe_preserved
#print axioms hw_reachable_safe
#print axioms hw_counter_zero_leaf_reuse
#print axioms split_safe_preserved
#print axioms split_reachable_safe
#print axioms split_cold_zero_leaf_reuse
#print axioms split_live_restore_reuses_leaf
#print axioms batch_safe_preserved
#print axioms batch_init_safe
#print axioms batch_reachable_safe
#print axioms batch_zero_reuse_and_bounded_burn
#print axioms batch_live_restore_reuses_leaf
#print axioms batch_obs_safe_preserved
#print axioms batch_obs_reachable_safe
#print axioms batch_observed_restore_zero_reuse
#print axioms valid_after_sign
#print axioms sw_chain_always_verifies
#print axioms sw_rollback_reuses_leaf
#print axioms custody_fail_closed_decode
#print axioms custody_blocks_delegatecall
#print axioms custody_blocks_impl_slot_write
#print axioms custody_blocks_self_call
#print axioms custody_blocks_unrecognised_calldata
#print axioms custody_blocks_unlisted_token_contract
#print axioms custody_blocks_token_call_with_native_value
#print axioms custody_blocks_unlisted_token_recipient
#print axioms custody_blocks_unlisted_native_recipient
#print axioms custody_blocks_native_transfer_to_token_contract
#print axioms custody_enforces_token_cap
#print axioms custody_enforces_native_cap
#print axioms custody_enforces_timelock_token
#print axioms custody_enforces_timelock_native
#print axioms custody_invariant_to_hijacked_ui
#print axioms custody_zero_value_call_to_listed_contract_not_exempt
#print axioms custody_rejects_audit_counterexample
#print axioms custody_rejects_audit_counterexample_cap_alone
#print axioms custody_rejects_audit_counterexample_lock_alone
#print axioms custody_approves_conforming_token_transfer
#print axioms approve_token_within_cap
#print axioms approve_native_within_cap
#print axioms commitSpend_preserves_caps
#print axioms stepLedger_preserves_caps
#print axioms runLedger_preserves_caps
#print axioms evalBatch_preserves_caps
#print axioms evalBatch_blocks_inner_delegatecall
#print axioms planck_freeze_cannot_bypass_ledger
#print axioms planck_freeze_always_denies

end OmniWalletFormalV2
