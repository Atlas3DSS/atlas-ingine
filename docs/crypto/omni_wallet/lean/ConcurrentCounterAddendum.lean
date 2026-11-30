/-
  Atlas Omni Wallet, addendum to the formal model v2 (#1226): several live signers on one outside counter.
  Standalone: it uses no definition from OmniWalletFormal_v2.lean and leaves that file unchanged.
  Lean 4 core only, no Mathlib, no `sorry`, no added axioms.

  Every theorem below is a statement about the transition systems defined in this file. None of them is a
  statement about a TPM, a file lock, a hardware module or the wallet implementation.

  What is proved:

    6a  Compare-and-swap counter. Any number of live signers, each with its own ledger counter. A signer may
        step the outside counter only by a compare-and-swap that succeeds when its ledger equals the counter;
        the leaf it then holds in memory is that value. Ledgers may be replaced by any values at any time
        (rollback, clone of the files, tampering) and a signer may crash at any point. No leaf is released
        twice.
    6b  Check, then increment. Two live copies of one signer. Each reads the counter and compares it with its
        ledger, then increments the counter as a separate step, then releases the leaf its ledger names. A
        state with a leaf released twice is reachable.

  Not modelled:
    - A copy of signer memory taken between the swap and the release. That is theorem 1b (negative) of v2 and it
      applies to 6a unchanged: `pending` below can be cleared, never copied.
    - How a platform provides an atomic compare-and-swap, or exclusive ownership of the counter.
    - Batch reservation. 6a is one leaf per counter step.
-/

namespace OmniWalletConcurrent

/-! ============================================================================
    PART 6a: compare-and-swap counter, any number of live signers
    ============================================================================ -/

structure CasWorld where
  counter  : Nat                -- outside every snapshot; changed only by a successful compare-and-swap
  ledger   : Nat → Nat          -- signer i's own ledger counter; software state
  pending  : Nat → Option Nat   -- leaf signer i holds in memory after its swap, not yet released
  released : List Nat           -- every leaf index ever released

inductive CasStep : CasWorld → CasWorld → Prop
  | compareAndSwap (w : CasWorld) (i : Nat) (hEq : w.ledger i = w.counter) :
      -- one indivisible step: compare the counter with the signer's ledger, and advance it
      CasStep w {
        counter  := w.counter + 1
        ledger   := w.ledger
        pending  := fun j => if j = i then some (w.ledger i) else w.pending j
        released := w.released
      }
  | release (w : CasWorld) (i k : Nat) (hPend : w.pending i = some k) :
      CasStep w {
        counter  := w.counter
        ledger   := fun j => if j = i then k + 1 else w.ledger j
        pending  := fun j => if j = i then none else w.pending j
        released := k :: w.released
      }
  | crash (w : CasWorld) (i : Nat) :
      -- signer memory is lost; a pending leaf is never released
      CasStep w {
        counter  := w.counter
        ledger   := w.ledger
        pending  := fun j => if j = i then none else w.pending j
        released := w.released
      }
  | ledgersReplaced (w : CasWorld) (l : Nat → Nat) :
      -- every signer's ledger is replaced by an arbitrary value: rollback, clone of the files, tampering
      CasStep w {
        counter  := w.counter
        ledger   := l
        pending  := w.pending
        released := w.released
      }

inductive CasReachable : CasWorld → Prop
  | init (l : Nat → Nat) :
      CasReachable { counter := 0, ledger := l, pending := fun _ => none, released := [] }
  | step {w w' : CasWorld} : CasReachable w → CasStep w w' → CasReachable w'

structure CasSafe (w : CasWorld) : Prop where
  bounded : ∀ l ∈ w.released, l < w.counter
  nodup   : w.released.Nodup
  pendOk  : ∀ i k, w.pending i = some k → k < w.counter ∧ k ∉ w.released
  pendInj : ∀ i j k, w.pending i = some k → w.pending j = some k → i = j

theorem cas_safe_preserved {w w' : CasWorld} (hSafe : CasSafe w) (hStep : CasStep w w') :
    CasSafe w' := by
  cases hStep with
  | compareAndSwap i hEq =>
    refine ⟨?_, hSafe.nodup, ?_, ?_⟩
    · intro l hl
      have hlt := hSafe.bounded l hl
      dsimp only; omega
    · intro j k hp
      dsimp only at hp ⊢
      by_cases hj : j = i
      · rw [if_pos hj] at hp
        have hk : w.ledger i = k := Option.some.inj hp
        refine ⟨by omega, ?_⟩
        intro hmem
        have hlt := hSafe.bounded k hmem
        omega
      · rw [if_neg hj] at hp
        have h := hSafe.pendOk j k hp
        exact ⟨by omega, h.2⟩
    · intro a b k ha hb
      dsimp only at ha hb
      by_cases haI : a = i
      · by_cases hbI : b = i
        · rw [haI, hbI]
        · rw [if_pos haI] at ha
          rw [if_neg hbI] at hb
          have hk : w.ledger i = k := Option.some.inj ha
          have hlt := (hSafe.pendOk b k hb).1
          omega
      · by_cases hbI : b = i
        · rw [if_neg haI] at ha
          rw [if_pos hbI] at hb
          have hk : w.ledger i = k := Option.some.inj hb
          have hlt := (hSafe.pendOk a k ha).1
          omega
        · rw [if_neg haI] at ha
          rw [if_neg hbI] at hb
          exact hSafe.pendInj a b k ha hb
  | release i k hPend =>
    have hk := hSafe.pendOk i k hPend
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro l hl
      dsimp only at hl ⊢
      rw [List.mem_cons] at hl
      cases hl with
      | inl heq => rw [heq]; exact hk.1
      | inr hmem => exact hSafe.bounded l hmem
    · dsimp only
      rw [List.nodup_cons]
      exact ⟨hk.2, hSafe.nodup⟩
    · intro j k' hp
      dsimp only at hp ⊢
      by_cases hj : j = i
      · rw [if_pos hj] at hp
        cases hp
      · rw [if_neg hj] at hp
        have h := hSafe.pendOk j k' hp
        refine ⟨h.1, ?_⟩
        intro hmem
        rw [List.mem_cons] at hmem
        cases hmem with
        | inl heq =>
          rw [heq] at hp
          exact hj (hSafe.pendInj j i k hp hPend)
        | inr hold => exact h.2 hold
    · intro a b k' ha hb
      dsimp only at ha hb
      by_cases haI : a = i
      · rw [if_pos haI] at ha
        cases ha
      · by_cases hbI : b = i
        · rw [if_pos hbI] at hb
          cases hb
        · rw [if_neg haI] at ha
          rw [if_neg hbI] at hb
          exact hSafe.pendInj a b k' ha hb
  | crash i =>
    refine ⟨hSafe.bounded, hSafe.nodup, ?_, ?_⟩
    · intro j k hp
      dsimp only at hp ⊢
      by_cases hj : j = i
      · rw [if_pos hj] at hp
        cases hp
      · rw [if_neg hj] at hp
        exact hSafe.pendOk j k hp
    · intro a b k ha hb
      dsimp only at ha hb
      by_cases haI : a = i
      · rw [if_pos haI] at ha
        cases ha
      · by_cases hbI : b = i
        · rw [if_pos hbI] at hb
          cases hb
        · rw [if_neg haI] at ha
          rw [if_neg hbI] at hb
          exact hSafe.pendInj a b k ha hb
  | ledgersReplaced l => exact ⟨hSafe.bounded, hSafe.nodup, hSafe.pendOk, hSafe.pendInj⟩

theorem cas_reachable_safe {w : CasWorld} (hReach : CasReachable w) : CasSafe w := by
  induction hReach with
  | init l =>
    refine ⟨?_, List.nodup_nil, ?_, ?_⟩
    · intro x hx; cases hx
    · intro i k hp; cases hp
    · intro a b k ha _; cases ha
  | step _ hStep ih => exact cas_safe_preserved ih hStep

/-- THEOREM 6a. With a compare-and-swap counter, no leaf is released twice in any reachable state, for any
    number of live signers, any replacement of their ledgers and any crashes. -/
theorem cas_counter_zero_leaf_reuse {w : CasWorld} (hReach : CasReachable w) :
    w.released.Nodup :=
  (cas_reachable_safe hReach).nodup

/-! ============================================================================
    PART 6b: check, then increment (a counter that can only increment), two live copies
    ============================================================================ -/

inductive Phase where
  | idle | checked | stepped
  deriving DecidableEq, Repr

structure IncWorld where
  counter  : Nat      -- outside every snapshot; can only be incremented, unconditionally
  ledgerA  : Nat
  ledgerB  : Nat
  phaseA   : Phase
  phaseB   : Phase
  released : List Nat
  deriving Repr

inductive IncStep : IncWorld → IncWorld → Prop
  | checkA (w : IncWorld) (hIdle : w.phaseA = Phase.idle) (hEq : w.ledgerA = w.counter) :
      IncStep w { w with phaseA := Phase.checked }
  | incrementA (w : IncWorld) (hChk : w.phaseA = Phase.checked) :
      IncStep w { w with counter := w.counter + 1, phaseA := Phase.stepped }
  | releaseA (w : IncWorld) (hStp : w.phaseA = Phase.stepped) :
      IncStep w { w with ledgerA := w.ledgerA + 1, phaseA := Phase.idle, released := w.ledgerA :: w.released }
  | checkB (w : IncWorld) (hIdle : w.phaseB = Phase.idle) (hEq : w.ledgerB = w.counter) :
      IncStep w { w with phaseB := Phase.checked }
  | incrementB (w : IncWorld) (hChk : w.phaseB = Phase.checked) :
      IncStep w { w with counter := w.counter + 1, phaseB := Phase.stepped }
  | releaseB (w : IncWorld) (hStp : w.phaseB = Phase.stepped) :
      IncStep w { w with ledgerB := w.ledgerB + 1, phaseB := Phase.idle, released := w.ledgerB :: w.released }

/-- Two live copies of one signer: equal ledgers, both idle. -/
inductive IncReachable : IncWorld → Prop
  | init : IncReachable {
      counter := 0, ledgerA := 0, ledgerB := 0, phaseA := Phase.idle, phaseB := Phase.idle, released := [] }
  | step {w w' : IncWorld} : IncReachable w → IncStep w w' → IncReachable w'

/-- THEOREM 6b. Both copies check before either increments: leaf 0 is released twice. Every step in the run
    satisfies its own guard; the counter only ever moved up. -/
theorem check_then_increment_reuses_leaf :
    ∃ w : IncWorld, IncReachable w ∧ ¬ w.released.Nodup := by
  let w0 : IncWorld :=
    { counter := 0, ledgerA := 0, ledgerB := 0, phaseA := Phase.idle, phaseB := Phase.idle, released := [] }
  have h0 : IncReachable w0 := IncReachable.init
  have h1 := IncReachable.step h0 (IncStep.checkA w0 rfl rfl)
  have h2 := IncReachable.step h1 (IncStep.checkB _ rfl rfl)
  have h3 := IncReachable.step h2 (IncStep.incrementA _ rfl)
  have h4 := IncReachable.step h3 (IncStep.incrementB _ rfl)
  have h5 := IncReachable.step h4 (IncStep.releaseA _ rfl)
  have h6 := IncReachable.step h5 (IncStep.releaseB _ rfl)
  exact ⟨_, h6, by simp [w0]⟩

/-! ============================================================================
    Axiom report for every theorem in this file
    ============================================================================ -/
#print axioms cas_safe_preserved
#print axioms cas_reachable_safe
#print axioms cas_counter_zero_leaf_reuse
#print axioms check_then_increment_reuses_leaf

end OmniWalletConcurrent
