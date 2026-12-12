import Mathlib.Analysis.InnerProductSpace.Calculus
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp

/-! Moving subspaces. Work with squared norms to avoid assuming
differentiability of the norm at a zero of the residual. -/
noncomputable section
open Real Set
open scoped RealInnerProductSpace
namespace Motion

theorem grow (y B : ℝ → ℝ) (t : ℝ) (ht : 0 ≤ t)
    (hyp : ∀ s ∈ Icc 0 t, 0 ≤ y s ∧ ∃ a b : ℝ, HasDerivAt y a s ∧
      HasDerivAt B b s ∧ 0 ≤ b ∧ a ≤ 2*b*√(y s)) :
    √(y t) ≤ √(y 0) + B t - B 0 := by
  by_contra! gt
  let d := (√(y t) - (√(y 0)+B t - B 0))/2
  have hd : 0 < d := by dsimp [d]; linarith
  let f := fun s : ℝ => B s - √(y s + d^2)
  have df (s : ℝ) (hs : s ∈ Icc 0 t) : ∃ m : ℝ, HasDerivAt f m s ∧ 0 ≤ m := by
    obtain ⟨hy,a,b,da,db,hb,h⟩ := hyp s hs
    have pos : 0 < y s + d^2 := by positivity
    refine ⟨_,db.sub ((da.add_const (d^2)).sqrt pos.ne'),sub_nonneg.mpr ?_⟩
    apply (div_le_iff₀ (by positivity : 0 < 2 * √(y s+d^2))).mpr
    calc
      _ ≤ 2*b*√(y s) := h
      _ ≤ 2*b*√(y s+d^2) := by gcongr; exact le_add_of_nonneg_right (sq_nonneg _)
      _ = _ := by ring
  have inc : MonotoneOn f (Icc 0 t) := by
    apply monotoneOn_of_deriv_nonneg (convex_Icc _ _)
    · exact fun x hx => (df x hx).choose_spec.1.continuousAt.continuousWithinAt
    · exact fun x hx => (df x (interior_subset hx)).choose_spec.1.differentiableAt.differentiableWithinAt
    · intro x hx
      obtain ⟨m,hm,m0⟩ := df x (interior_subset hx)
      rw [hm.deriv]
      exact m0
  have le := inc (left_mem_Icc.mpr ht) (right_mem_Icc.mpr ht) ht
  have lo := (hyp 0 (left_mem_Icc.mpr ht)).1
  have lower : √(y t) ≤ √(y t+d^2) := sqrt_le_sqrt (by nlinarith)
  have upper : √(y 0 + d^2) ≤ √(y 0) + d := by
    apply (sqrt_le_iff).mpr
    exact ⟨by positivity,by nlinarith [sq_sqrt lo, sqrt_nonneg (y 0)]⟩
  dsimp [f] at le
  dsimp [d] at le upper
  linarith

-- y is the squared norm of the omitted component. e is the squared
-- error of the projected component, compared with its trial evolution.
-- b bounds the instantaneous coupling, with primitive B. The measured
-- contraction is block diagonal in the moving subspace.
theorem quadratic (y e B b : ℝ → ℝ) (t s signal trial : ℝ)
    (ht : 0 ≤ t) (hs : √(y 0) ≤ s) (he : e 0 = 0) (hb : B 0 = 0)
    (h : ∀ u ∈ Icc 0 t, 0 ≤ y u ∧ 0 ≤ e u ∧ 0 ≤ B u ∧ 0 ≤ b u ∧
      HasDerivAt B (b u) u ∧ ∃ a d : ℝ, HasDerivAt y a u ∧ HasDerivAt e d u ∧
      a ≤ 2*b u*√(y u) ∧ d ≤ 2*(b u*√(y u))*√(e u))
    (read : |signal-trial| ≤ y 0 + 2*√(e t) + y t) :
    |signal-trial| ≤ 2*(s+B t)^2 := by
  have bound (u : ℝ) (hu : u ∈ Icc 0 t) : √(y u) ≤ s+B u := by
    have R : √(y u) ≤ √(y 0) + B u - B 0 := by
      apply grow _ _ _ hu.1
      intro v hv
      obtain ⟨p,_,_,w,db,a,d,da,_,A,_⟩ := h v ⟨hv.1,hv.2.trans hu.2⟩
      exact ⟨p,a,b v,da,db,w,A⟩
    linarith
  have s0 := (sqrt_nonneg _).trans hs
  let D := fun u => s * B u + B u ^ 2 / 2
  have E : √(e t) ≤ √(e 0) + D t - D 0 := by
    apply grow e D t ht
    intro v hv
    obtain ⟨_,p,w,r,db,a,d,_,dd,_,A⟩ := h v hv
    refine ⟨p,d,b v*(s+B v),dd,?_,by positivity,?_⟩
    · convert (db.const_mul s).fun_add ((db.fun_pow 2).div_const (2:ℝ)) using 1
      ring
    · exact A.trans (by gcongr;exact bound v hv)
  dsimp [D] at E
  rw [he,hb,sqrt_zero] at E
  have Y0 := (sqrt_le_iff.mp hs).2
  have Yt := (sqrt_le_iff.mp (bound t (right_mem_Icc.mpr ht))).2
  linarith

-- The gap is a bound on the quadratic form in the *orthogonal*
-- space. The state is any normalized eigenstate below the trial energy.
theorem leakage (E g q coupling cross lower : ℝ) (he : E ≤ 0)
    (hg : 0 < g) (hc : 0 ≤ coupling)
    (diag : g*q^2 ≤ lower) (mix : -coupling*q ≤ cross)
    (row : E*q^2 = lower+cross) : q ≤ coupling/g := by
  apply (le_div_iff₀ hg).mpr
  by_contra! gt
  nlinarith [mul_nonpos_of_nonpos_of_nonneg he (sq_nonneg q),
    mul_pos (show 0 < q by nlinarith) (sub_pos.mpr gt)]

variable {H : Type} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

-- A skew-adjoint diagonal term is orthogonal in the realification.
theorem rate (x : ℝ → H) (u v : H) (s b : ℝ) (skew : ⟪x s,u⟫ = 0)
    (eq : HasDerivAt x (u+v) s) (coupling : ‖v‖ ≤ b) :
    ∃ a, HasDerivAt (fun t => ‖x t‖^2) a s ∧ a ≤ 2*b*√(‖x s‖^2) := by
  refine ⟨_,eq.norm_sq,?_⟩
  rw [sqrt_sq (norm_nonneg _), inner_add_right,skew,zero_add]
  have B := (real_inner_le_norm (x s) v).trans
    (mul_le_mul_of_nonneg_left coupling (norm_nonneg _))
  linarith

theorem selfBound (A : H →ₗ[ℝ] H) (c : ∀ u : H, ‖A u‖ ≤ ‖u‖) (u : H) :
    |⟪u,A u⟫| ≤ ‖u‖^2 := by
  rw [sq]
  exact (abs_real_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_left (c u) (norm_nonneg _))

theorem change (A : H →ₗ[ℝ] H) (c : ∀ u : H, ‖A u‖ ≤ ‖u‖) (u v : H)
    (hu : ‖u‖ ≤ 1) (hv : ‖v‖ ≤ 1) :
    |⟪u,A u⟫ - ⟪v,A v⟫| ≤ 2*‖u-v‖ := by
  have d : ⟪u,A u⟫ - ⟪v,A v⟫ = ⟪u-v,A u⟫ + ⟪v,A (u-v)⟫ := by
    rw [inner_sub_left,map_sub,inner_sub_right]
    ring
  rw [d]
  have p : |⟪u-v,A u⟫| ≤ ‖u-v‖*1 := (abs_real_inner_le_norm _ _).trans
    (mul_le_mul_of_nonneg_left ((c u).trans hu) (norm_nonneg _))
  have q : |⟪v,A (u-v)⟫| ≤ 1*‖u-v‖ := (abs_real_inner_le_norm _ _).trans
    (mul_le_mul hv (c _) (norm_nonneg _) zero_le_one)
  exact (abs_add_le _ _).trans (by linarith)

theorem readout (A : H →ₗ[ℝ] H) (c : ∀ u : H, ‖A u‖ ≤ ‖u‖)
    (u v w : H) (hu : ‖u‖ ≤ 1) (hv : ‖v‖ ≤ 1)
    (target q : ℝ) (mass : ⟪v,A v⟫ = (1-q)*target)
    (unit : |target| ≤ 1) (hq : 0 ≤ q) :
    |(⟪u,A u⟫ + ⟪w,A w⟫) - target| ≤ q + 2*√(‖u-v‖^2) + ‖w‖^2 := by
  have h := change A c u v hu hv
  have hq' : |q*target| ≤ q := by
    rw [abs_mul,abs_of_nonneg hq]
    simpa using mul_le_mul_of_nonneg_left unit hq
  have eq : (⟪u,A u⟫+⟪w,A w⟫)-target = (-q*target+(⟪u,A u⟫-⟪v,A v⟫))+⟪w,A w⟫ := by
    rw [mass]
    ring
  rw [sqrt_sq (norm_nonneg _),eq]
  apply (abs_add_le _ _).trans
  apply add_le_add _ (selfBound A c w)
  exact (abs_add_le _ _).trans (add_le_add (by rw [neg_mul,abs_neg];exact hq') h)

end Motion
