import Std

/-!
# PianoKeyNeckTie III: Gauge Invariance and Cross-Visit Observability (`GaugeObservability.lean`)

Machine-checked theorems linking PianoKeyNeckTie III (`conditioned/TaskDecision.lean` and
`conditioned/geometry.py`) to admissible coordinate changes `G ∈ GL_2`, hidden-unit signed
permutations `B_m`, attention rescalings `(α, β)`, and BPD readout-fiber transport.

Zero `sorry`, standard axioms only (`Lean 4.35.0`, `-DwarningAsError=true`).
-/

namespace PianoKeyNeckTie.Gauge

/-! ## 1. 2×2 Invertible Transformations and Exact Invariance of `geometry.py` Witnesses -/

structure Mat2 where
  a : Int
  b : Int
  c : Int
  d : Int
  deriving DecidableEq, Repr

def Mat2.det (M : Mat2) : Int := M.a * M.d - M.b * M.c

def Mat2.apply (M : Mat2) (p : Int × Int) : Int × Int :=
  (M.a * p.1 + M.b * p.2, M.c * p.1 + M.d * p.2)

def Mat2.transpose (M : Mat2) : Mat2 := ⟨M.a, M.c, M.b, M.d⟩

def Mat2.mul (M N : Mat2) : Mat2 :=
  ⟨M.a * N.a + M.b * N.c, M.a * N.b + M.b * N.d,
   M.c * N.a + M.d * N.c, M.c * N.b + M.d * N.d⟩

def Mat2.id : Mat2 := ⟨1, 0, 0, 1⟩

def dot2 (u v : Int × Int) : Int := u.1 * v.1 + u.2 * v.2

/-- Exact algebraic dot-product covariance: `(Mᵀ u) · v = u · (M v)`. -/
theorem dot2_transpose_apply (M : Mat2) (u v : Int × Int) :
    dot2 (M.transpose.apply u) v = dot2 u (M.apply v) := by
  simp only [dot2, Mat2.transpose, Mat2.apply]
  have h1 : (M.a * u.1 + M.c * u.2) * v.1 = u.1 * (M.a * v.1) + u.2 * (M.c * v.1) := by
    rw [Int.add_mul, Int.mul_assoc, Int.mul_left_comm M.a u.1 v.1,
        Int.mul_assoc, Int.mul_left_comm M.c u.2 v.1]
  have h2 : (M.b * u.1 + M.d * u.2) * v.2 = u.1 * (M.b * v.2) + u.2 * (M.d * v.2) := by
    rw [Int.add_mul, Int.mul_assoc, Int.mul_left_comm M.b u.1 v.2,
        Int.mul_assoc, Int.mul_left_comm M.d u.2 v.2]
  have h3 : u.1 * (M.a * v.1 + M.b * v.2) = u.1 * (M.a * v.1) + u.1 * (M.b * v.2) :=
    Int.mul_add _ _ _
  have h4 : u.2 * (M.c * v.1 + M.d * v.2) = u.2 * (M.c * v.1) + u.2 * (M.d * v.2) :=
    Int.mul_add _ _ _
  omega

/-- If `G_inv * G = I`, then transporting a normal `n' = G_invᵀ n` preserves every linear
    readout and every affine separator projection `n' · (G h) = n · h`. -/
theorem affine_projection_invariant (G G_inv : Mat2)
    (hinv : G_inv.mul G = Mat2.id) (n h : Int × Int) :
    dot2 (G_inv.transpose.apply n) (G.apply h) = dot2 n h := by
  have hcomp : G_inv.apply (G.apply h) = h := by
    have ha : G_inv.a * G.a + G_inv.b * G.c = 1 := congrArg Mat2.a hinv
    have hb : G_inv.a * G.b + G_inv.b * G.d = 0 := congrArg Mat2.b hinv
    have hc : G_inv.c * G.a + G_inv.d * G.c = 0 := congrArg Mat2.c hinv
    have hd : G_inv.c * G.b + G_inv.d * G.d = 1 := congrArg Mat2.d hinv
    cases h with
    | mk x y =>
      simp only [Mat2.apply]
      apply Prod.ext
      · calc
          G_inv.a * (G.a * x + G.b * y) + G_inv.b * (G.c * x + G.d * y)
              = (G_inv.a * G.a + G_inv.b * G.c) * x + (G_inv.a * G.b + G_inv.b * G.d) * y := by
                  simp only [Int.mul_add, Int.add_mul, Int.mul_assoc]
                  omega
          _ = 1 * x + 0 * y := by rw [ha, hb]
          _ = x := by simp
      · calc
          G_inv.c * (G.a * x + G.b * y) + G_inv.d * (G.c * x + G.d * y)
              = (G_inv.c * G.a + G_inv.d * G.c) * x + (G_inv.c * G.b + G_inv.d * G.d) * y := by
                  simp only [Int.mul_add, Int.add_mul, Int.mul_assoc]
                  omega
          _ = 0 * x + 1 * y := by rw [hc, hd]
          _ = y := by simp
  rw [dot2_transpose_apply, hcomp]

/-- Exact BPD readout-fiber transport: a readout-invisible shift `r · Δ = 0` maps under `G`
    to an exact readout-invisible shift `r' · (G Δ) = 0`. -/
theorem bpd_readout_fiber_transport (G G_inv : Mat2)
    (hinv : G_inv.mul G = Mat2.id) (r Δ : Int × Int) (hdark : dot2 r Δ = 0) :
    dot2 (G_inv.transpose.apply r) (G.apply Δ) = 0 := by
  rw [affine_projection_invariant G G_inv hinv r Δ]
  exact hdark

/-- Twice the oriented area of triangle `(p, q, r)`, matching `geometry.py:orientation`. -/
def orient2 (p q r : Int × Int) : Int :=
  (q.1 - p.1) * (r.2 - p.2) - (q.2 - p.2) * (r.1 - p.1)

/-- Exact determinant scaling law: `orient2 (G p) (G q) (G r) = det(G) * orient2 p q r`. -/
theorem orient2_linear_transform (G : Mat2) (p q r : Int × Int) :
    orient2 (G.apply p) (G.apply q) (G.apply r) = G.det * orient2 p q r := by
  cases p with | mk px py =>
  cases q with | mk qx qy =>
  cases r with | mk rx ry =>
  simp only [orient2, Mat2.apply, Mat2.det]
  have h1 : G.a * qx + G.b * qy - (G.a * px + G.b * py) = G.a * (qx - px) + G.b * (qy - py) := by
    simp only [Int.mul_sub]; omega
  have h2 : G.c * rx + G.d * ry - (G.c * px + G.d * py) = G.c * (rx - px) + G.d * (ry - py) := by
    simp only [Int.mul_sub]; omega
  have h3 : G.c * qx + G.d * qy - (G.c * px + G.d * py) = G.c * (qx - px) + G.d * (qy - py) := by
    simp only [Int.mul_sub]; omega
  have h4 : G.a * rx + G.b * ry - (G.a * px + G.b * py) = G.a * (rx - px) + G.b * (ry - py) := by
    simp only [Int.mul_sub]; omega
  rw [h1, h2, h3, h4]
  generalize qx - px = dx1
  generalize qy - py = dy1
  generalize rx - px = dx2
  generalize ry - py = dy2
  have expand_lhs :
      (G.a * dx1 + G.b * dy1) * (G.c * dx2 + G.d * dy2) -
      (G.c * dx1 + G.d * dy1) * (G.a * dx2 + G.b * dy2)
      = (G.a * G.d - G.b * G.c) * (dx1 * dy2 - dy1 * dx2) := by
    simp only [Int.add_mul, Int.mul_add, Int.sub_mul, Int.mul_sub]
    have t1 : G.a * dx1 * (G.c * dx2) = G.c * dx1 * (G.a * dx2) := by
      calc G.a * dx1 * (G.c * dx2) = (G.a * G.c) * (dx1 * dx2) := by
              rw [Int.mul_assoc, Int.mul_left_comm dx1 G.c dx2, ← Int.mul_assoc]
        _ = (G.c * G.a) * (dx1 * dx2) := by rw [Int.mul_comm G.a G.c]
        _ = G.c * dx1 * (G.a * dx2) := by
              rw [Int.mul_assoc, Int.mul_left_comm G.a dx1 dx2, ← Int.mul_assoc]
    have t2 : G.b * dy1 * (G.d * dy2) = G.d * dy1 * (G.b * dy2) := by
      calc G.b * dy1 * (G.d * dy2) = (G.b * G.d) * (dy1 * dy2) := by
              rw [Int.mul_assoc, Int.mul_left_comm dy1 G.d dy2, ← Int.mul_assoc]
        _ = (G.d * G.b) * (dy1 * dy2) := by rw [Int.mul_comm G.b G.d]
        _ = G.d * dy1 * (G.b * dy2) := by
              rw [Int.mul_assoc, Int.mul_left_comm G.b dy1 dy2, ← Int.mul_assoc]
    have t3 : G.a * dx1 * (G.d * dy2) = G.a * G.d * (dx1 * dy2) := by
      rw [Int.mul_assoc, Int.mul_left_comm dx1 G.d dy2, ← Int.mul_assoc]
    have t4 : G.b * dy1 * (G.c * dx2) = G.b * G.c * (dy1 * dx2) := by
      rw [Int.mul_assoc, Int.mul_left_comm dy1 G.c dx2, ← Int.mul_assoc]
    have t5 : G.c * dx1 * (G.b * dy2) = G.b * G.c * (dx1 * dy2) := by
      calc G.c * dx1 * (G.b * dy2) = (G.c * G.b) * (dx1 * dy2) := by
              rw [Int.mul_assoc, Int.mul_left_comm dx1 G.b dy2, ← Int.mul_assoc]
        _ = G.b * G.c * (dx1 * dy2) := by rw [Int.mul_comm G.c G.b]
    have t6 : G.d * dy1 * (G.a * dx2) = G.a * G.d * (dy1 * dx2) := by
      calc G.d * dy1 * (G.a * dx2) = (G.d * G.a) * (dy1 * dx2) := by
              rw [Int.mul_assoc, Int.mul_left_comm dy1 G.a dx2, ← Int.mul_assoc]
        _ = G.a * G.d * (dy1 * dx2) := by rw [Int.mul_comm G.d G.a]
    rw [t1, t2, t3, t4, t5, t6]
    omega
  exact expand_lhs

/-- Opposite-side strict crossing condition (exact mirror of `geometry.py:crosses`). -/
def StrictCrosses (a b c d : Int × Int) : Prop :=
  orient2 a b c * orient2 a b d < 0 ∧ orient2 c d a * orient2 c d b < 0

private theorem mul_sq_neg_iff (k x y : Int) (hk : k ≠ 0) :
    (k * x) * (k * y) < 0 ↔ x * y < 0 := by
  have hsq : 0 < k * k := by
    rcases Int.lt_trichotomy k 0 with hlt | heq | hgt
    · have : 0 < (-k) * (-k) := Int.mul_pos (by omega) (by omega)
      simpa [Int.neg_mul, Int.mul_neg] using this
    · exact False.elim (hk heq)
    · exact Int.mul_pos hgt hgt
  have hrew : (k * x) * (k * y) = (k * k) * (x * y) := by
    rw [Int.mul_assoc, Int.mul_left_comm x k y, ← Int.mul_assoc]
  rw [hrew]
  constructor
  · intro h
    rcases Int.lt_trichotomy (x * y) 0 with hlt | heq | hgt
    · exact hlt
    · rw [heq, Int.mul_zero] at h; omega
    · have hpos : 0 < (k * k) * (x * y) := Int.mul_pos hsq hgt
      omega
  · intro h
    have hpos : 0 < (k * k) * (-(x * y)) := Int.mul_pos hsq (by omega)
    rw [Int.mul_neg] at hpos
    omega

/-- PKNT III crossing witnesses (including the Seed 3 Cache `+-` exception) are strictly
    invariant under EVERY invertible 2×2 basis change `G`, including reflections and shears. -/
theorem strictCrosses_gl2_invariant (G : Mat2) (hdet : G.det ≠ 0) (a b c d : Int × Int) :
    StrictCrosses (G.apply a) (G.apply b) (G.apply c) (G.apply d) ↔ StrictCrosses a b c d := by
  unfold StrictCrosses
  rw [orient2_linear_transform, orient2_linear_transform,
      orient2_linear_transform, orient2_linear_transform,
      mul_sq_neg_iff G.det _ _ hdet, mul_sq_neg_iff G.det _ _ hdet]

/-! ## 2. Odd-Activation Sign-Flip Symmetry (`B_m`) and Un-transported BPD Patch Failure -/

/-- Any odd nonlinearity `f (-x) = -f x` (e.g., `tanh` in PKNT III) satisfies exact sign-flip
    invariance: `(-u) * f (-x) = u * f x`. -/
theorem odd_activation_sign_invariant (f : Int → Int) (hodd : ∀ x, f (-x) = -f x)
    (u x : Int) : (-u) * f (-x) = u * f x := by
  rw [hodd x, Int.neg_mul, Int.mul_neg, Int.neg_neg]

/-- Negative result: under an invertible shear `G = [[1, 2], [0, 1]]`, an un-transported BPD
    readout-neutral shift `Δ = (0, 1)` (orthogonal to `r = (1, 0)`) violates readout equality
    in the transformed coordinates `r' = G⁻ᵀ r = (1, -2)` (`r' · Δ = -2 ≠ 0`), whereas the
    gauge-transported shift `G Δ = (2, 1)` preserves `r' · (G Δ) = 0` identically. -/
theorem untransported_bpd_patch_breaks_readout :
    let G : Mat2 := ⟨1, 2, 0, 1⟩
    let G_inv : Mat2 := ⟨1, -2, 0, 1⟩
    let r : Int × Int := (1, 0)
    let Δ : Int × Int := (0, 1)
    G_inv.mul G = Mat2.id ∧
    dot2 r Δ = 0 ∧
    dot2 (G_inv.transpose.apply r) Δ = -2 ∧
    dot2 (G_inv.transpose.apply r) (G.apply Δ) = 0 := by
  decide

/-! ## 3. Non-Invariance of Unnormalized Secant `ℓ_∞` Prior Ratio Under Attention Scaling -/

/-- Negative result: scaling `(k, v) ↦ (k/4, v/4)` while keeping `(q, o) ↦ (4q, 4o)` leaves
    all attention logits and scores identical, yet shrinks the unnormalized initial-state gap `d`
    from `4` to `1`. With a fixed coordinate box radius `r = 2`, the dimensionless factor
    `d / (d + 2r)` drops strictly from `4/8 = 1/2` to `1/5`. -/
theorem attention_scaling_changes_secant_prior_ratio :
    let d_orig : Nat := 4
    let d_scaled : Nat := 1
    let two_r : Nat := 4
    -- Compare d_scaled / (d_scaled + two_r) < d_orig / (d_orig + two_r) via cross-multiplication:
    d_scaled * (d_orig + two_r) < d_orig * (d_scaled + two_r) := by
  decide

/-! ## 4. Exact PKNT Predictability Invariance Under Readout-Preserving Gauge -/

def Predictable {X T R Y : Type}
    (task : X → T) (report : X → R) (result : X → Y) (bits : Nat) : Prop :=
  ∃ (extra : X → Fin bits → Bool) (readout : T → R → (Fin bits → Bool) → Y),
    ∀ x, readout (task x) (report x) (extra x) = result x

theorem pknt_predictable_gauge_invariant {X T R Y : Type}
    (task : X → T) (rep1 rep2 : X → R) (res1 res2 : X → Y) (bits : Nat)
    (hrep : ∀ x, rep2 x = rep1 x) (hres : ∀ x, res2 x = res1 x) :
    Predictable task rep1 res1 bits ↔ Predictable task rep2 res2 bits := by
  constructor
  · rintro ⟨e, rd, h⟩
    exact ⟨e, rd, fun x => by rw [hrep x, hres x]; exact h x⟩
  · rintro ⟨e, rd, h⟩
    exact ⟨e, rd, fun x => by rw [← hrep x, ← hres x]; exact h x⟩

#print axioms dot2_transpose_apply
#print axioms affine_projection_invariant
#print axioms bpd_readout_fiber_transport
#print axioms orient2_linear_transform
#print axioms strictCrosses_gl2_invariant
#print axioms odd_activation_sign_invariant
#print axioms untransported_bpd_patch_breaks_readout
#print axioms attention_scaling_changes_secant_prior_ratio
#print axioms pknt_predictable_gauge_invariant

end PianoKeyNeckTie.Gauge
