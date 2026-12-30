/-
  klu-frontal-avx512: Formal model of adaptive-width panel storage indexing,
  panel column partitioning, step-tape elimination, unmasked intra-panel broadcast,
  and permuted P * A * Q = L * U linear-system solves.
  Init-only Lean 4 (no Mathlib, standard axioms only, 0 warnings).
  Attribution: Drillable (AI-Assisted Research)
  License: MIT
-/

namespace KluFrontal

/-- Storage index inside a width-`w` row-interleaved panel starting at `base`. -/
def panelSlot (base w rowIdx lane : Nat) : Nat :=
  base + rowIdx * w + lane

/-- Total columns covered by a list of panel widths. -/
def totalWidth : List Nat → Nat
  | [] => 0
  | w :: ws => w + totalWidth ws

/-- Column `c` falls inside some panel interval `[offset, offset + w)` of `ws`. -/
def CoveredBy (offset c : Nat) : List Nat → Prop
  | [] => False
  | w :: ws => (offset ≤ c ∧ c < offset + w) ∨ CoveredBy (offset + w) c ws

/-- Exact step-tape subtraction for one pivot row `r` with factor `l_ir` and panel entry `u_rc`. -/
def stepUpdate (val l_ir u_rc : Int) : Int :=
  val - l_ir * u_rc

/-- Headline Theorem 1: Row-interleaved panel storage slots are injective for valid lanes `lane < w`. -/
theorem panel_slot_injective (base w i1 i2 l1 l2 : Nat)
    (hl1 : l1 < w) (hl2 : l2 < w)
    (heq : panelSlot base w i1 l1 = panelSlot base w i2 l2) :
    i1 = i2 ∧ l1 = l2 := by
  unfold panelSlot at heq
  have h : i1 * w + l1 = i2 * w + l2 := by omega
  have hmod : (i1 * w + l1) % w = (i2 * w + l2) % w := congrArg (· % w) h
  have hdiv : (i1 * w + l1) / w = (i2 * w + l2) / w := congrArg (· / w) h
  have h1 : (i1 * w + l1) % w = l1 := by
    rw [Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hl1]
  have h2 : (i2 * w + l2) % w = l2 := by
    rw [Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hl2]
  have hwpos : 0 < w := Nat.lt_of_le_of_lt (Nat.zero_le l1) hl1
  have d1 : (i1 * w + l1) / w = i1 := by
    rw [Nat.mul_comm i1 w, Nat.mul_add_div hwpos, Nat.div_eq_of_lt hl1, Nat.add_zero]
  have d2 : (i2 * w + l2) / w = i2 := by
    rw [Nat.mul_comm i2 w, Nat.mul_add_div hwpos, Nat.div_eq_of_lt hl2, Nat.add_zero]
  exact ⟨by omega, by omega⟩

/-- Helper: general shifted interval coverage for `CoveredBy`. -/
theorem panel_partition_covers_aux :
    ∀ (ws : List Nat) (offset c : Nat),
      offset ≤ c → c < offset + totalWidth ws → CoveredBy offset c ws
  | [], offset, c, hlo, hhi => by
    simp only [totalWidth, Nat.add_zero] at hhi
    omega
  | w :: ws, offset, c, hlo, hhi => by
    simp only [totalWidth] at hhi
    unfold CoveredBy
    by_cases hlt : c < offset + w
    · exact Or.inl ⟨hlo, hlt⟩
    · apply Or.inr
      apply panel_partition_covers_aux ws (offset + w) c
      · omega
      · omega

/-- Headline Theorem 2: Any list of panel widths summing to `n` covers every column `c < n`. -/
theorem panel_partition_covers (ws : List Nat) (c : Nat) (hc : c < totalWidth ws) :
    CoveredBy 0 c ws :=
  panel_partition_covers_aux ws 0 c (Nat.zero_le c) (by simpa using hc)

/-- Exact dot-product accumulation over a list of `(L_ir, U_rc)` pivot pairs. -/
def sumProducts : List (Int × Int) → Int
  | [] => 0
  | (l_ir, u_rc) :: rest => l_ir * u_rc + sumProducts rest

/-- Fold `stepUpdate` over a compiled step list. -/
def runSteps (acc : Int) : List (Int × Int) → Int
  | [] => acc
  | (l_ir, u_rc) :: rest => runSteps (stepUpdate acc l_ir u_rc) rest

/-- Headline Theorem 3: Executing the compiled step tape subtracts the exact dot product `∑ L_ir * U_rc`. -/
theorem compiled_step_tape_exact :
    ∀ (steps : List (Int × Int)) (acc : Int),
      runSteps acc steps = acc - sumProducts steps
  | [], acc => by
    simp [runSteps, sumProducts]
  | (l_ir, u_rc) :: rest, acc => by
    simp only [runSteps, sumProducts, stepUpdate]
    rw [compiled_step_tape_exact rest (acc - l_ir * u_rc)]
    omega

/-- Headline Theorem 4: Unmasked intra-panel broadcast `y - f * x` leaves zeroed prior lanes
    invariant (`x = 0`) and eliminates the active pivot lane (`y = f * p`). -/
theorem intra_panel_broadcast_sound (y_prior y_act f p : Int) (hact : y_act = f * p) :
    stepUpdate y_prior f 0 = y_prior ∧ stepUpdate y_act f p = 0 := by
  unfold stepUpdate
  constructor
  · simp
  · rw [hact]
    omega

/-- Headline Theorem 5: Permuted LU solve correctness. If `P ∘ A ∘ Q = L ∘ U`, `L y = P b`,
    `U z = y`, and `P` is left-invertible (`Pinv ∘ P = id`), then `x = Q z` solves `A x = b`. -/
theorem permuted_lu_solve_exact {V : Type}
    (A L U P Pinv Q : V → V)
    (hPinv : ∀ v, Pinv (P v) = v)
    (hFact : ∀ v, P (A (Q v)) = L (U v))
    (b y z : V)
    (hL : L y = P b)
    (hU : U z = y) :
    A (Q z) = b := by
  have h1 : P (A (Q z)) = P b := by
    rw [hFact z, hU, hL]
  have h2 := congrArg Pinv h1
  rw [hPinv, hPinv] at h2
  exact h2

end KluFrontal

#print axioms KluFrontal.panel_slot_injective
#print axioms KluFrontal.panel_partition_covers
#print axioms KluFrontal.compiled_step_tape_exact
#print axioms KluFrontal.intra_panel_broadcast_sound
#print axioms KluFrontal.permuted_lu_solve_exact
