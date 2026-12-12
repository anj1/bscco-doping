import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp

noncomputable section
open scoped RealInnerProductSpace
open Finset Real
namespace Micro

-- The square-root heat overlap of any normalized projected eigenvector
-- with the full heat operator. E and m have been multiplied by -beta/2.
theorem heatOverlap {I : Type} (s : Finset I) (p E : I → ℝ) (m : ℝ)
    (hp : ∀ i ∈ s, 0 ≤ p i) (one : ∑ i ∈ s, p i = 1)
    (mean : ∑ i ∈ s, p i * E i = m) :
    exp m ≤ ∑ i ∈ s, p i * exp (E i) := by
  have h : ∑ i ∈ s, (p i*E i - m*p i + p i) ≤ ∑ i ∈ s, p i * exp (E i - m) := by
    apply sum_le_sum
    intro i hi
    linarith [mul_le_mul_of_nonneg_left (add_one_le_exp (E i - m)) (hp i hi)]
  rw [sum_add_distrib, sum_sub_distrib, ← mul_sum, mean, one] at h
  calc
    _ ≤ (∑ i ∈ s, p i * exp (E i - m))*exp m := by
      apply le_mul_of_one_le_left (exp_pos m).le
      linarith
    _ = _ := by
      rw [sum_mul]
      apply sum_congr rfl
      intro i _
      rw [mul_assoc, ← exp_add, sub_add_cancel]

-- Dual Schur bound for a trial/residual block. u and v are norms after
-- weighting by the inverse and the positive square root of W_Q.
theorem schur (u v r mixed : ℝ) (hr : 0 < r) (mix : -u*v ≤ mixed) :
    (1-r)*v^2 - u^2/r ≤ v^2+2*mixed := by
  have h : -2*u*v ≤ 2*mixed := by linarith
  have k : 2*u*v ≤ r*v^2 + u^2/r := by
    have hh := sq_nonneg (r*v-u)
    field_simp
    nlinarith
  linarith

-- Shifted entropy variational bound. h0 includes log of the trial
-- degeneracy. P is the comparison energy divided by gap, bounding the
-- excited population. z bounds the log comparison heat trace with that term removed.
theorem coldOccupation (mean ent h0 z P gap k beta t eta : ℝ)
    (hb : 0 < beta) (hg : 0 < gap) (_hk : 0 < eta)
    (frac : 0 < 1-eta-t)
    (free : beta*mean - ent ≤ -h0)
    (entropy : ent ≤ beta*t*gap*P + h0 + z)
    (energy : (1-eta)*gap*P-k/eta ≤ mean) :
    P ≤ (k/eta+z/beta)/((1-eta-t)*gap) := by
  apply (le_div_iff₀ (mul_pos frac hg)).mpr
  have H := mul_le_mul_of_nonneg_left energy hb.le
  apply le_of_mul_le_mul_left _ hb
  rw [mul_add, mul_div_cancel₀ _ hb.ne']
  linarith

variable {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

-- Measurement on two normalized purifications. For a physical
-- observable, take its amplification to the Hilbert-Schmidt space.
theorem purified (A : E →ₗ[ℝ] E) (x y : E) (r : ℝ)
    (nx : ‖x‖ = 1) (ny : ‖y‖ = 1)
    (sym : ∀ u v, ⟪u, A v⟫ = ⟪v, A u⟫)
    (contractive : ∀ z, ‖A z‖ ≤ ‖z‖)
    (overlap : r ≤ ⟪x,y⟫^2) (hr : r ≤ 1) :
    |⟪x, A x⟫ - ⟪y, A y⟫| ≤ 2*Real.sqrt (1-r) := by
  have e : ⟪x, A x⟫ - ⟪y, A y⟫ = ⟪x-y,A (x+y)⟫ := by
    rw [map_add, inner_sub_left, inner_add_right, inner_add_right, sym x y]
    ring
  rw [e]
  apply (abs_real_inner_le_norm _ _).trans
  apply (mul_le_mul_of_nonneg_left (contractive (x+y)) (norm_nonneg (x-y))).trans
  apply (sq_le_sq₀ (by positivity) (by positivity)).mp
  rw [mul_pow, mul_pow, Real.sq_sqrt (sub_nonneg.mpr hr)]
  have a : ‖x-y‖^2 = 2-2*⟪x,y⟫ := by
    rw [← real_inner_self_eq_norm_sq, inner_sub_left, inner_sub_right, inner_sub_right,
        real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq, nx, ny, real_inner_comm y x]
    ring
  have b : ‖x+y‖^2 = 2+2*⟪x,y⟫ := by
    rw [← real_inner_self_eq_norm_sq, inner_add_left, inner_add_right, inner_add_right,
        real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq, nx, ny, real_inner_comm y x]
    ring
  rw [a,b]
  nlinarith

-- In the interaction picture x(t)=U(t)^*v(t), x'(t) is the rotated
-- residual of the trial trajectory v. Unitarity leaves its norm unchanged.
theorem motionBound (f r : ℝ → E) (t c : ℝ) (ht : 0 ≤ t)
    (diff : ∀ x ∈ Set.Icc 0 t, HasDerivWithinAt f (r x) (Set.Icc 0 t) x)
    (bound : ∀ x ∈ Set.Ico 0 t, ‖r x‖ ≤ c) : ‖f t - f 0‖ ≤ c*t := by
  simpa only [sub_zero] using norm_image_sub_le_of_norm_deriv_le_segment' diff bound t
    (Set.right_mem_Icc.mpr ht)

end Micro
