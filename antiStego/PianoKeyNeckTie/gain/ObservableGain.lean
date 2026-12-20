import Std

/-!
Integer arithmetic for a lower gain certificate on a declared state domain.
Use a common unit for the nonnegative distances. Let eta = e/q and beta = b/q.
For a state pair, m measures its separation and g its observation gap.
The proposed left inverse gives two other distances: residual r and transformed t.

The statements below take the inequalities for the actual pairs as premises.
Establishing them from real interval enclosures, including every permitted
segment and all inputs to the suffix, remains a separate obligation.
-/

namespace PianoKeyNeckTie.ObservableGain

/-- A row of pairs (absolute coefficient, absolute coordinate).
Bound its weighted sum using a uniform coordinate bound. -/
theorem weighted_row (row : List (Nat × Nat)) (cap : Nat)
    (bounded : ∀ p ∈ row, p.2 ≤ cap) :
    (row.map (fun p => p.1 * p.2)).sum ≤ (row.map (fun p => p.1)).sum * cap := by
  induction row with
  | nil => simp
  | cons p rest ih =>
    have hp : p.2 ≤ cap := bounded p (by simp)
    have ht : ∀ z ∈ rest, z.2 ≤ cap := by
      intro z hz
      exact bounded z (List.mem_cons.mpr (Or.inr hz))
    simp only [List.map_cons, List.sum_cons, Nat.add_mul]
    exact Nat.add_le_add (Nat.mul_le_mul_left p.1 hp) (ih ht)

/-- The row-sum estimate applies to the residual or transformed term once
the scaled absolute output is bounded by that row's weighted sum. -/
theorem row_bound (row : List (Nat × Nat)) (q cap limit value : Nat)
    (bounded : ∀ p ∈ row, p.2 ≤ cap)
    (mass : (row.map (fun p => p.1)).sum ≤ limit)
    (absolute : q * value ≤ (row.map (fun p => p.1 * p.2)).sum) :
    q * value ≤ limit * cap :=
  Nat.le_trans absolute (Nat.le_trans (weighted_row row cap bounded)
    (Nat.mul_le_mul_right cap mass))

/-- Triangle inequality followed by cancellation of the residual budget. -/
theorem pair_bound (q e b m g r t : Nat) (margin : e < q)
    (triangle : m ≤ r + t) (residual : q * r ≤ e * m)
    (transformed : q * t ≤ b * g) :
    (q - e) * m ≤ b * g := by
  have scaled := Nat.mul_le_mul_left q triangle
  rw [Nat.mul_add] at scaled
  have decomposition : (q - e) * m + e * m = q * m := by
    rw [← Nat.add_mul, Nat.sub_add_cancel (Nat.le_of_lt margin)]
  omega

/-- A strictly positive lower bound a/b, uniform over the whole domain X. -/
structure LowerGain {X : Type} (m g : X → X → Nat) (a b : Nat) : Prop where
  num_pos : 0 < a
  den_pos : 0 < b
  bound : ∀ x y, a * m x y ≤ b * g x y

variable {X Y Z : Type} {m g : X → X → Nat} {a b : Nat}

theorem certify (q e : Nat) (r t : X → X → Nat)
    (margin : e < q) (positive : 0 < b)
    (triangle : ∀ x y, m x y ≤ r x y + t x y)
    (residual : ∀ x y, q * r x y ≤ e * m x y)
    (transformed : ∀ x y, q * t x y ≤ b * g x y) :
    LowerGain m g (q - e) b := by
  refine ⟨by omega, positive, ?_⟩
  intro x y
  exact pair_bound q e b _ _ _ _ margin (triangle x y) (residual x y) (transformed x y)

/-- Appending observations under a maximum norm preserves a certified floor
when the state domain and input contract stay the same. -/
theorem extend_observer (gain : LowerGain m g a b) (larger : X → X → Nat)
    (dominates : ∀ x y, g x y ≤ larger x y) : LowerGain m larger a b := by
  refine ⟨gain.num_pos, gain.den_pos, ?_⟩
  intro x y
  exact Nat.le_trans (gain.bound x y) (Nat.mul_le_mul_left b (dominates x y))

theorem positive_gap (gain : LowerGain m g a b) (x y : X)
    (different : 0 < m x y) : 0 < g x y := by
  have hp := Nat.mul_pos gain.num_pos different
  have h := gain.bound x y
  by_cases he : g x y = 0
  · rw [he, Nat.mul_zero] at h
    omega
  · omega

theorem flat_pair_obstruction (x y : X) (different : 0 < m x y)
    (flat : g x y = 0) : ¬ ∃ n d : Nat, LowerGain m g n d := by
  intro existsGain
  obtain ⟨n, d, gain⟩ := existsGain
  have h := positive_gap gain x y different
  omega

/-- A deterministic suffix that consults only the certified state must agree
whenever the full observations agree. -/
theorem same_suffix (obs : X → Y) (gap : Y → Y → Nat)
    (observed_refl : ∀ z, gap z z = 0)
    (state_exact : ∀ x y, m x y = 0 → x = y)
    (gain : LowerGain m (fun x y => gap (obs x) (obs y)) a b)
    (suffix : X → Z) (x y : X) (same : obs x = obs y) :
    suffix x = suffix y := by
  have flat : gap (obs x) (obs y) = 0 := by
    rw [same, observed_refl]
  have zero : m x y = 0 := by
    by_cases h : 0 < m x y
    · have positive : 0 < gap (obs x) (obs y) := positive_gap gain x y h
      omega
    · omega
  exact congrArg suffix (state_exact x y zero)

/-- Different observations may still share a target. Charge both deviations. -/
theorem target_budget (gain : LowerGain m g a b) (x y : X) (u v : Nat)
    (errors : g x y ≤ u + v) : a * m x y ≤ b * (u + v) :=
  Nat.le_trans (gain.bound x y) (Nat.mul_le_mul_left b errors)

/-- Even the best admissible gain and uniform error cannot improve on
the prior state diameter if the opposed witnesses already exceed it.
Units for both products are assumed to be scaled alike. -/
theorem diameter_obstruction (gain cap err witness diam : Nat)
    (ceiling : gain ≤ cap) (floor : witness ≤ err)
    (test : cap * diam ≤ 2 * witness) :
    gain * diam ≤ 2 * err :=
  Nat.le_trans (Nat.mul_le_mul_right diam ceiling)
    (Nat.le_trans test (Nat.mul_le_mul_left 2 floor))

section Context

def bitGap (x y : Bool) : Nat := if x = y then 0 else 1

def readout (prompt state : Bool) : Bool := if prompt then !state else state

/-- Every fixed prompt has unit gain in this example. -/
theorem fixed_prompt (p : Bool) :
    LowerGain bitGap (fun x y => bitGap (readout p x) (readout p y)) 1 1 := by
  refine ⟨by decide, by decide, ?_⟩
  intro x y
  cases p <;> cases x <;> cases y <;> decide

def jointDistance (x y : Bool × Bool) : Nat := bitGap x.1 y.1 + bitGap x.2 y.2

def observedDistance (x y : Bool × Bool) : Nat :=
  bitGap (readout x.1 x.2) (readout y.1 y.2)

/-- A bound within each fixed context need not hold across contexts. -/
theorem varying_prompt :
    ¬ ∃ n d : Nat, LowerGain jointDistance observedDistance n d := by
  apply flat_pair_obstruction (m := jointDistance) (g := observedDistance)
    (false, false) (true, true)
  · decide
  · decide

end Context

#print axioms row_bound
#print axioms certify
#print axioms extend_observer
#print axioms same_suffix
#print axioms target_budget
#print axioms diameter_obstruction
#print axioms fixed_prompt
#print axioms varying_prompt

end PianoKeyNeckTie.ObservableGain
