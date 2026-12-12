import Mathlib.Data.Fintype.Card
import Mathlib.Tactic.NormNum
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

noncomputable section
open Finset

namespace LocalResponse

-- C is +2x or -2x. Any local filling profile, with its given mean.
-- The per-site upper planes can be obtained from a grid or from bounds on an
-- unknown function. They are hypotheses, not a fit to the measured contrast.
theorem dualBound {I : Type} (s : Finset I) (C F d b : I → ℝ) (a μ : ℝ)
    (hd : ∑ i ∈ s, d i = 0) (hF : 0 < ∑ i ∈ s, F i)
    (site : ∀ i ∈ s, (C i - a)*F i - μ*d i ≤ b i)
    (cost : ∑ i ∈ s, b i < 0) :
    (∑ i ∈ s, C i * F i) / (∑ i ∈ s, F i) < a := by
  have h := lt_of_le_of_lt (sum_le_sum site) cost
  simp only [sub_mul, sum_sub_distrib, ← mul_sum, hd, mul_zero, sub_zero] at h
  exact (div_lt_iff₀ hF).mpr (sub_neg.mp h)

-- An affine segment and any independently bounded change in its ordinate.
theorem affineTest (c a m r s u v b t : ℝ) (ht : 0 ≤ t) (ht' : t ≤ 1)
    (left : (c-a)*u - m*r ≤ b) (right : (c-a)*v - m*s ≤ b) :
    (c-a)*((1-t)*u+t*v) - m*((1-t)*r+t*s) ≤ b := by
  linarith [mul_le_mul_of_nonneg_left left (sub_nonneg.mpr ht'),
            mul_le_mul_of_nonneg_left right ht]

theorem scaleTest (C y z lo hi b : ℝ) (hlo : lo ≤ z) (hhi : z ≤ hi)
    (hl : C*lo-y ≤ b) (hh : C*hi-y ≤ b) : C*z-y ≤ b := by
  rcases le_total 0 C with pos | neg
  · linarith [mul_le_mul_of_nonneg_left hhi pos]
  · linarith [mul_le_mul_of_nonpos_left hlo neg]

-- Let m be an electron excess. For a pure site-energy perturbation Vx,
-- nonpositive response to the *total* electron potential is 'passive'.
-- The cosine moment has sign opposite to V for electrons and the same for holes.
theorem hartreeScreening (V U D Q m2 : ℝ)
    (hU : 0 < U) (hQ : 0 < Q)
    (passive : -V*D*Q + U/2*m2 ≤ 0)
    (projection : D^2*Q ≤ m2) :
    U*D^2 ≤ 2*V*D := by
  apply le_of_mul_le_mul_right _ hQ
  nlinarith [mul_le_mul_of_nonneg_left projection hU.le]

-- A bound on the screened first variation over a rectangular set of drives.
theorem driveBound {I : Type} (s : Finset I) (v c l : I → ℝ)
    (box : ∀ i ∈ s, |v i| ≤ l i) :
    |∑ i ∈ s, c i * v i| ≤ ∑ i ∈ s, |c i| * l i := by
  apply le_trans (abs_sum_le_sum_abs _ _)
  apply sum_le_sum
  intro i hi
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left (box i hi) (abs_nonneg _)

end LocalResponse

namespace LocalResponse

-- Five pairs of opposite phases. Only the minimum positive phase weight
-- and the sum of positive weights enter this signed ratio bound.
theorem rangeBound (x u v : Fin 5 → ℝ) (lo hi A : ℝ)
    (hx : ∀ i, 0.3 ≤ x i) (hs : ∑ i, x i ≤ 3.237)
    (hlo : 0 < lo) (hh : lo ≤ hi) (ha : 0 ≤ A) (ha' : A ≤ 0.6)
    (hu : ∀ i, lo ≤ u i ∧ u i ≤ hi) (hv : ∀ i, lo ≤ v i ∧ v i ≤ hi)
    (gap : 2*3.237*(hi-lo) < 5*A*(hi+lo)) :
    (∑ i, 2*x i*(u i-v i))/(∑ i, (u i+v i)) < A := by
  have hpos : 0 < ∑ i, (u i + v i) := by
    apply sum_pos _ univ_nonempty
    intro i _
    exact add_pos (hlo.trans_le (hu i).1) (hlo.trans_le (hv i).1)
  apply (div_lt_iff₀ hpos).mpr
  have h : ∑ i, (2*x i*(u i-v i)-A*(u i+v i)) ≤
      ∑ i, (2*(hi-lo)*x i-A*(hi+lo)) := by
    apply sum_le_sum
    intro i _
    have h1 : 0 ≤ 2*x i-A := by linarith [hx i]
    have h2 : 0 ≤ 2*x i+A := by linarith [hx i]
    linarith [mul_le_mul_of_nonneg_left (hu i).2 h1,
              mul_le_mul_of_nonneg_left (hv i).1 h2]
  rw [sum_sub_distrib, sum_sub_distrib, ← mul_sum, ← mul_sum, sum_const,
      card_univ, Fintype.card_fin, nsmul_eq_mul] at h
  norm_num at h
  linarith [mul_le_mul_of_nonneg_left hs (show 0 ≤ 2*(hi-lo) by linarith)]

theorem lowDoping (x u v : Fin 5 → ℝ)
    (hx : ∀ i, 0.3 ≤ x i) (hs : ∑ i, x i ≤ 3.237)
    (hu : ∀ i, 0.28389 ≤ u i ∧ u i ≤ 0.29124)
    (hv : ∀ i, 0.28389 ≤ v i ∧ v i ≤ 0.29124) :
    (∑ i, 2*x i*(u i-v i))/(∑ i, (u i+v i)) < 0.0166 := by
  exact rangeBound x u v 0.28389 0.29124 0.0166 hx hs (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) hu hv (by norm_num)

theorem lowDopingPerturbed (x u v : Fin 5 → ℝ)
    (hx : ∀ i, 0.3 ≤ x i) (hs : ∑ i, x i ≤ 3.237)
    (hu : ∀ i, 0.98*0.28389 ≤ u i ∧ u i ≤ 1.02*0.29124)
    (hv : ∀ i, 0.98*0.28389 ≤ v i ∧ v i ≤ 1.02*0.29124) :
    (∑ i, 2*x i*(u i-v i))/(∑ i, (u i+v i)) < 0.0425 := by
  exact rangeBound x u v (0.98*0.28389) (1.02*0.29124) 0.0425 hx hs (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) hu hv (by norm_num)

end LocalResponse
