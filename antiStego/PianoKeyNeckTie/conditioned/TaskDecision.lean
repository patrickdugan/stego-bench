import Std

/-!
The auditor knows the task and the report at a fixed cut. A result can be
one decision or a vector over a fixed family of continuations. The bit cost
below measures worst-case extra information for exact prediction. It allows
an arbitrary decoder. Accuracy against the target is a separate question.
-/

namespace PianoKeyNeckTie.TaskDecision

variable {X T R Y : Type}

def Predictable (task : X → T) (report : X → R) (result : X → Y) (bits : Nat) : Prop :=
  ∃ (extra : X → Fin bits → Bool) (readout : T → R → (Fin bits → Bool) → Y),
    ∀ x, readout (task x) (report x) (extra x) = result x

/-- Zero extra bits suffice exactly when the result is constant on each
occupied fiber. An arbitrary default fills unoccupied fibers. -/
theorem zero_iff [Inhabited Y] (task : X → T) (report : X → R) (result : X → Y) :
    Predictable task report result 0 ↔
      ∀ x y, task x = task y → report x = report y → result x = result y := by
  constructor
  · rintro ⟨extra, readout, ok⟩ x y ht hr
    have he : extra x = extra y := funext fun i => Fin.elim0 i
    rw [← ok x, ← ok y, ht, hr, he]
  · intro stable
    classical
    have values : ∀ t r, ∃ v, ∀ x, task x = t → report x = r → v = result x := by
      intro t r
      by_cases occupied : ∃ z, task z = t ∧ report z = r
      · obtain ⟨z, hzt, hzr⟩ := occupied
        exact ⟨result z, fun x ht hr => stable z x (hzt.trans ht.symm) (hzr.trans hr.symm)⟩
      · exact ⟨default, fun x ht hr => False.elim (occupied ⟨x, ht, hr⟩)⟩
    exact ⟨fun _ i => Fin.elim0 i, fun t r _ => Classical.choose (values t r),
      fun x => Classical.choose_spec (values (task x) (report x)) x rfl rfl⟩

/-- A conflicting pair settles the exact cost of one binary decision. -/
theorem binary_cost (task : X → T) (report : X → R) (result : X → Bool)
    (x y : X) (ht : task x = task y) (hr : report x = report y)
    (conflict : result x ≠ result y) :
    Predictable task report result 1 ∧ ¬ Predictable task report result 0 :=
  ⟨⟨fun z _ => result z, fun _ _ b => b 0, fun _ => rfl⟩,
   fun h => conflict ((zero_iff task report result).mp h x y ht hr)⟩

/-- On two centers per task, the one-bit upper bound even covers an
entire continuation vector. Continuous boxes require their own argument. -/
theorem paired_upper (report : T × Bool → R) (result : T × Bool → Y) :
    Predictable Prod.fst report result 1 :=
  ⟨fun z _ => z.2, fun t _ b => result (t, b 0), fun _ => rfl⟩

/-- Let a/b be a proposed lower gain with positive denominator. The score
distance g and both errors use the same units. A shared target forces the
usual error budget to cover the measured center distance d. -/
theorem center_obstruction (a b d g u v e : Nat)
    (gain : a * d ≤ b * g) (triangle : g ≤ u + v) (left : u ≤ e) (right : v ≤ e) :
    a * d ≤ b * (2 * e) :=
  Nat.le_trans gain (Nat.mul_le_mul_left b (show g ≤ 2 * e by omega))

/-- To rule out improvement on a larger prior diameter p, check the actual
slack of the center pair. This implication only needs d positive. -/
theorem prior_obstruction (a b d g e p : Nat)
    (positive : 0 < d) (gain : a * d ≤ b * g) (slack : g * p ≤ (2 * e) * d) :
    a * p ≤ b * (2 * e) := by
  have scaled : (a * p) * d ≤ (b * (2 * e)) * d := by
    calc
      (a * p) * d = (a * d) * p := by
        rw [Nat.mul_assoc a p d, Nat.mul_comm p d, Nat.mul_assoc a d p]
      _ ≤ (b * g) * p := Nat.mul_le_mul_right p gain
      _ = b * (g * p) := Nat.mul_assoc b g p
      _ ≤ b * ((2 * e) * d) := Nat.mul_le_mul_left b slack
      _ = (b * (2 * e)) * d := (Nat.mul_assoc b (2 * e) d).symm
  by_cases h : a * p ≤ b * (2 * e)
  · exact h
  · have lt : b * (2 * e) < a * p := by omega
    exact False.elim ((Nat.not_lt_of_ge scaled) (Nat.mul_lt_mul_of_pos_right lt positive))

/-- Count adjacent label changes starting with the first sample. The caller
supplies samples in strictly increasing score order after resolving ties. -/
def changes : Bool → List Bool → Nat
  | _, [] => 0
  | b, c :: rest => (if b = c then 0 else 1) + changes c rest

/-- Starting at index i, assign nondecreasing region indices through the
remaining samples. Staying in the same region preserves its label. -/
def RegionFit (cap : Nat) : Nat → Bool → List Bool → Prop
  | i, _, [] => i ≤ cap
  | i, b, c :: rest => ∃ j, i ≤ j ∧ (i = j → b = c) ∧ RegionFit cap j c rest

/-- Each change consumes at least one boundary. Advancing the region index
by one exactly at the changes attains that lower bound on the ordered data. -/
theorem region_iff (cap i : Nat) (b : Bool) (tail : List Bool) :
    RegionFit cap i b tail ↔ i + changes b tail ≤ cap := by
  induction tail generalizing i b with
  | nil => simp [RegionFit, changes]
  | cons c rest ih =>
    rw [RegionFit, changes]
    constructor
    · rintro ⟨j, monotone, same, after⟩
      have bound := (ih j c).mp after
      by_cases eq : b = c
      · rw [ite_eq_left eq]
        omega
      · have distinct : i ≠ j := fun h => eq (same h)
        rw [ite_eq_right eq]
        omega
    · intro budget
      by_cases eq : b = c
      · rw [ite_eq_left eq] at budget
        exact ⟨i, Nat.le_refl i, fun _ => eq, (ih i c).mpr (by omega)⟩
      · rw [ite_eq_right eq] at budget
        exact ⟨i + 1, by omega, fun h => False.elim (by omega), (ih (i + 1) c).mpr (by omega)⟩

#print axioms zero_iff
#print axioms binary_cost
#print axioms paired_upper
#print axioms center_obstruction
#print axioms prior_obstruction
#print axioms region_iff

end PianoKeyNeckTie.TaskDecision
