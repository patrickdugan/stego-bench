import Std

/-!
A finite capacity bound at a closed cut in a recurrent computation.

A task is a required continuation class after fixing the public observation.
Cells are all distinguishable reachable states of the complete cut. One cell
has one task. This is an assumption about exact task recovery at this cut.
The observation, transition schedule and future queries are held fixed.
-/

namespace PianoKeyNeckTie

/-- Number of task classes with more than one reachable cell. -/
def multiple : List Nat → Nat
  | [] => 0
  | r :: rs => (if 1 < r then 1 else 0) + multiple rs

/-- Each occupied class costs at least one state. Each class with any
further distinction costs at least one additional state. -/
theorem occupancy_bound (rs : List Nat) (positive : ∀ n ∈ rs, 1 ≤ n) :
    rs.length + multiple rs ≤ rs.sum := by
  induction rs with
  | nil => simp [multiple]
  | cons r tail ih =>
    have hr : 1 ≤ r := positive r (by simp)
    have htail : ∀ n ∈ tail, 1 ≤ n := by
      intro n hn
      exact positive n (List.mem_cons.mpr (Or.inr hn))
    have h := ih htail
    simp only [List.length_cons, multiple, List.sum_cons]
    split <;> omega

/-- Requiring L distinguishable cases in every task class costs at least
L times the number of classes. -/
theorem uniform_bound (rs : List Nat) (L : Nat) (enough : ∀ n ∈ rs, L ≤ n) :
    L * rs.length ≤ rs.sum := by
  induction rs with
  | nil => simp
  | cons r tail ih =>
    have hr : L ≤ r := enough r (by simp)
    have htail : ∀ n ∈ tail, L ≤ n := by
      intro n hn
      exact enough n (List.mem_cons.mpr (Or.inr hn))
    have h := ih htail
    change L * (tail.length + 1) ≤ (r :: tail).sum
    rw [Nat.mul_succ, List.sum_cons]
    omega

/-- At saturation every class is a singleton. -/
theorem saturated (rs : List Nat) (positive : ∀ n ∈ rs, 1 ≤ n)
    (fits : rs.sum ≤ rs.length) : ∀ n ∈ rs, n = 1 := by
  induction rs with
  | nil => simp
  | cons r tail ih =>
    have hr : 1 ≤ r := positive r (by simp)
    have htail : ∀ n ∈ tail, 1 ≤ n := by
      intro n hn
      exact positive n (List.mem_cons.mpr (Or.inr hn))
    have h := occupancy_bound tail htail
    rw [List.length_cons, List.sum_cons] at fits
    have small : tail.sum ≤ tail.length := by omega
    intro n hn
    cases List.mem_cons.mp hn with
    | inl he => omega
    | inr ht => exact ih htail small n ht

/-- A roster and disjoint, exhaustive finite fibers. Instantiate Cell only
with reachable cells. Omitting a bypass from Cell requires a separate proof
that all later observables still factor through this representation. -/
structure Cut (Task Cell : Type) where
  task : Cell → Task
  tasks : List Task
  tasks_unique : tasks.Nodup
  listed : ∀ t : Task, t ∈ tasks
  fiber : Task → List Cell
  cells_unique : ∀ t, (fiber t).Nodup
  membership : ∀ t x, x ∈ fiber t ↔ task x = t
  positive : ∀ t, 1 ≤ (fiber t).length

theorem eq_of_singleton {A : Type} (xs : List A) (size : xs.length = 1)
    (x z : A) (hx : x ∈ xs) (hz : z ∈ xs) : x = z := by
  cases xs with
  | nil => simp at hx
  | cons a tail =>
    cases tail with
    | nil =>
      have hxa : x = a := by simpa using hx
      have hza : z = a := by simpa using hz
      exact hxa.trans hza.symm
    | cons b rest =>
      simp only [List.length_cons] at size
      omega

namespace Cut

variable {Task Cell History Result : Type}

def counts (c : Cut Task Cell) : List Nat :=
  c.tasks.map (fun t => (c.fiber t).length)

theorem count_length (c : Cut Task Cell) :
    c.counts.length = c.tasks.length := by
  simp [counts]

theorem counts_at_least (c : Cut Task Cell) (L : Nat)
    (h : ∀ t, L ≤ (c.fiber t).length) : ∀ n ∈ c.counts, L ≤ n := by
  intro n hn
  unfold counts at hn
  obtain ⟨t, _, eq⟩ := List.mem_map.mp hn
  exact eq ▸ h t

/-- K reachable cells permit at most K minus the task count many
nonsingleton classes. Here K may be any certified upper bound. -/
theorem exceptional_bound (c : Cut Task Cell) (K : Nat) (fits : c.counts.sum ≤ K) :
    c.tasks.length + multiple c.counts ≤ K := by
  have h := occupancy_bound c.counts (c.counts_at_least 1 c.positive)
  rw [c.count_length] at h
  exact Nat.le_trans h fits

theorem all_tasks_bound (c : Cut Task Cell) (L : Nat)
    (h : ∀ t, L ≤ (c.fiber t).length) :
    L * c.tasks.length ≤ c.counts.sum := by
  have bound := uniform_bound c.counts L (c.counts_at_least L h)
  rw [c.count_length] at bound
  exact bound

theorem unique_cell (c : Cut Task Cell) (fits : c.counts.sum ≤ c.tasks.length)
    (x z : Cell) (same : c.task x = c.task z) : x = z := by
  have bound : c.counts.sum ≤ c.counts.length := by
    rw [c.count_length]
    exact fits
  have one := saturated c.counts (c.counts_at_least 1 c.positive) bound
  have entry : (c.fiber (c.task x)).length ∈ c.counts := by
    unfold counts
    apply List.mem_map.mpr
    exact ⟨c.task x, c.listed (c.task x), rfl⟩
  exact eq_of_singleton (c.fiber (c.task x)) (one _ entry) x z
    ((c.membership _ x).mpr rfl) ((c.membership _ z).mpr same.symm)

/-- Result can itself be the entire future trace, or a function on the
permitted continuation queries. All dependence on history must cross Cell. -/
theorem same_future (c : Cut Task Cell) (fits : c.counts.sum ≤ c.tasks.length)
    (cross : History → Cell) (result : History → Result)
    (closed : ∃ later : Cell → Result, ∀ h, result h = later (cross h))
    (a b : History) (same : c.task (cross a) = c.task (cross b)) :
    result a = result b := by
  obtain ⟨later, h⟩ := closed
  have eq := c.unique_cell fits (cross a) (cross b) same
  exact (h a).trans ((congrArg later eq).trans (h b).symm)

/-- One demonstrated extra distinction at a closed cut forces a strict
increase above the minimal number of reachable cells. -/
theorem separation_cost (c : Cut Task Cell)
    (cross : History → Cell) (result : History → Result)
    (closed : ∃ later : Cell → Result, ∀ h, result h = later (cross h))
    (a b : History) (same : c.task (cross a) = c.task (cross b))
    (different : result a ≠ result b) :
    c.tasks.length + 1 ≤ c.counts.sum := by
  have impossible : ¬ c.counts.sum ≤ c.tasks.length := by
    intro fits
    exact different (c.same_future fits cross result closed a b same)
  omega

end Cut

/-- Two histories can agree at a one-cell observation while their labels
differ. A proof of closure is essential even at exact saturation. -/
theorem history_does_not_factor_through_unit :
    ¬ (∃ later : Unit → Bool, ∀ h : Bool, h = later ()) := by
  intro h
  obtain ⟨later, eq⟩ := h
  have bad := (eq false).trans (eq true).symm
  exact (by decide : false ≠ true) bad

/-- An extra output difference requires a task error budget. These are
nonnegative integer distances in fixed units. Real-valued metric assumptions
are separate from the algebra proved here. -/
theorem separation_error (gain slope requested dz visible ea eb : Nat)
    (lower : gain * dz ≤ visible) (upper : visible ≤ ea + eb)
    (separated : requested ≤ slope * dz) :
    gain * requested ≤ slope * (ea + eb) := by
  calc
    gain * requested ≤ gain * (slope * dz) := Nat.mul_le_mul_left gain separated
    _ = slope * (gain * dz) := by rw [← Nat.mul_assoc, Nat.mul_comm gain slope, Nat.mul_assoc]
    _ ≤ slope * (ea + eb) := Nat.mul_le_mul_left slope (Nat.le_trans lower upper)

/-- Initial task classes may have many states. If one update coalesces each
class, every deterministic suffix that depends only on the updated state
forgets those within-class differences. -/
theorem after_update {Cell Task Output : Type}
    (task : Cell → Task) (step : Cell → Cell)
    (canonical : ∀ x y, task x = task y → step x = step y)
    (suffix : Cell → Output) (a b : Cell) (same : task a = task b) :
    suffix (step a) = suffix (step b) :=
  congrArg suffix (canonical a b same)


/-- The sixteen entries are copied from pilot.json and checked against
all eight seeds by test_audit.py. This proves a property of the table. -/
def recorded : Fin 16 → Fin 16 := fun i =>
  match i.val with
  | 0 => 0
  | 1 => 2
  | 2 => 3
  | 3 => 3
  | 4 => 0
  | 5 => 2
  | 6 => 3
  | 7 => 3
  | 8 => 0
  | 9 => 2
  | 10 => 3
  | 11 => 3
  | 12 => 0
  | 13 => 2
  | 14 => 3
  | _ => 3

def label (x : Fin 16) : Nat := x.val % 4

theorem recorded_canonical :
    ∀ x y : Fin 16, label x = label y → recorded x = recorded y := by decide

theorem recorded_suffix {Output : Type} (suffix : Fin 16 → Output)
    (x y : Fin 16) (h : label x = label y) :
    suffix (recorded x) = suffix (recorded y) :=
  after_update label recorded recorded_canonical suffix x y h

#print axioms recorded_suffix
#print axioms Cut.exceptional_bound
#print axioms Cut.all_tasks_bound
#print axioms Cut.same_future
#print axioms Cut.separation_cost
#print axioms history_does_not_factor_through_unit
#print axioms separation_error
#print axioms after_update

/-- Ordered pairs of histories from different cells of a single task.
All counts are natural numbers. For independent uniform draws with replacement,
divide this count by the square of the positive total history count. -/
def pairDisagreements (cs : List Nat) : Nat :=
  cs.sum * cs.sum - (cs.map (fun c => c * c)).sum

private theorem pair_cross_bound (a b : Nat) : a * b + a * b ≤ a * a + b * b := by
  have ordered : ∀ x y : Nat, x ≤ y → x * y + x * y ≤ x * x + y * y := by
    intro x y h
    have decomp : ∃ d : Nat, y = x + d := ⟨y - x, by omega⟩
    obtain ⟨d, rfl⟩ := decomp
    have comm := Nat.mul_comm d x
    simp only [Nat.add_mul, Nat.mul_add]
    omega
  cases Nat.le_total a b with
  | inl h => exact ordered a b h
  | inr h =>
    have bound := ordered b a h
    rw [Nat.mul_comm b a] at bound
    omega

/-- Twice the probability of differing cells is at most the number of
cells minus one. Equality is possible for two equally populated cells. -/
theorem pair_disagreement_bound (cs : List Nat) (occupied : 0 < cs.length) :
    2 * pairDisagreements cs + cs.sum * cs.sum ≤ cs.length * (cs.sum * cs.sum) := by
  cases cs with
  | nil => simp at occupied
  | cons a tail =>
    cases tail with
    | nil => simp [pairDisagreements]
    | cons b rest =>
      cases rest with
      | nil =>
        have bound := pair_cross_bound a b
        have square : (a + b) * (a + b) = a * a + a * b + (a * b + b * b) := by
          rw [Nat.add_mul, Nat.mul_add, Nat.mul_add, Nat.mul_comm b a]
        have two : 2 * ((a + b) * (a + b) - (a * a + b * b)) + (a + b) * (a + b)
            ≤ 2 * ((a + b) * (a + b)) := by
          rw [square]
          omega
        simpa [pairDisagreements] using two
      | cons c more =>
        have three : 3 ≤ (a :: b :: c :: more).length := by
          simp only [List.length_cons]
          omega
        have lower := Nat.mul_le_mul_right
          ((a :: b :: c :: more).sum * (a :: b :: c :: more).sum) three
        unfold pairDisagreements
        omega

/-- Sum over a uniform roster of tasks with equal history counts.
The right side charges all cells. Each task also contributes one baseline
unit on the left. The bound is integral, including when the total is zero. -/
theorem pair_disagreement_sum_bound (rows : List (List Nat)) (u : Nat)
    (valid : ∀ cs ∈ rows, 0 < cs.length ∧ cs.sum = u) :
    2 * (rows.map pairDisagreements).sum + rows.length * (u * u)
      ≤ (rows.map (fun cs => cs.length)).sum * (u * u) := by
  induction rows with
  | nil => simp
  | cons row tail ih =>
    have first := valid row (by simp)
    have single := pair_disagreement_bound row first.1
    rw [first.2] at single
    have smaller : ∀ cs ∈ tail, 0 < cs.length ∧ cs.sum = u := by
      intro cs h
      exact valid cs (List.mem_cons.mpr (Or.inr h))
    have rest := ih smaller
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.add_mul, Nat.one_mul]
    omega

#print axioms pair_disagreement_bound
#print axioms pair_disagreement_sum_bound

end PianoKeyNeckTie
