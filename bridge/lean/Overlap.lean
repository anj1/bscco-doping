import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Affine overlap calibration in a two-setpoint experiment. The numerical
premises are bounds on ratios of quadratic forms, checked in overlap.py.
The conclusion is independent of the high fit window. -/
noncomputable section
open Finset
namespace Overlap

/-- S18 in the presence of separate, arbitrary, positive setpoint gains.
The parabolic fit uses a common voltage scale. -/
theorem transfer (l h a b c d G : ℝ) (hh : 0 < h) (hc : 0 < c) :
    (l*a)/(h*c)*(h*G) + (l*b - (l*a)/(h*c)*(h*d)) =
      l*(b+a*(G-d)/c) := by
  field_simp
  ring

/-- Every ratio of forms with nonnegative weights inherits the bounds
on ratios of corresponding coefficients. -/
theorem weighted {ι : Type} (s : Finset ι) (w x y : ι → ℝ) (l u : ℝ)
    (hw : ∀ i ∈ s, 0 ≤ w i) (hy : 0 < ∑ i ∈ s, w i*y i)
    (h : ∀ i ∈ s, l*y i ≤ x i ∧ x i ≤ u*y i) :
    l ≤ (∑ i ∈ s, w i*x i)/(∑ i ∈ s, w i*y i) ∧
    (∑ i ∈ s, w i*x i)/(∑ i ∈ s, w i*y i) ≤ u := by
  rw [le_div_iff₀ hy,div_le_iff₀ hy,Finset.mul_sum,Finset.mul_sum]
  constructor
  · apply sum_le_sum
    intro i hi
    refine le_trans (le_of_eq ?_) (mul_le_mul_of_nonneg_left (h i hi).1 (hw i hi))
    ring
  · apply sum_le_sum
    intro i hi
    refine le_trans (mul_le_mul_of_nonneg_left (h i hi).2 (hw i hi)) (le_of_eq ?_)
    ring

/-- Squared error of the constant and quadratic projection divided by
the square of the low-trace quadratic coefficient. The predictor t is
(V/15mV)^2 with mean μ and variance v. e is the mean error divided by
the low curvature. d is the fractional curvature mismatch. -/
def good (v m e d : ℝ) : Prop :=
  e^2 + v*d^2 ≤ (63/100:ℝ)^2 * (m^2+v)

theorem bounds (v m e d : ℝ)
    (hv : 868/10000 ≤ v) (hv' : v ≤ 87/1000)
    (hm : 267/1000 ≤ m) (hm' : m ≤ 308/1000)
    (h : good v m e d) :
    -(269/1000) ≤ e ∧ -(913/1000) ≤ d := by
  have h1 : m^2 ≤ (308/1000:ℝ)^2 := by
    nlinarith [mul_nonneg (sub_nonneg.mpr hm') (show 0 ≤ 308/1000 + m by linarith)]
  unfold good at h
  have h2 : e^2+(868/10000)*d^2 ≤ (63/100:ℝ)^2*((308/1000)^2+87/1000) := by
    linarith only [h,h1,hv',mul_le_mul_of_nonneg_right hv (sq_nonneg d)]
  constructor
  · nlinarith only [h2,sq_nonneg d,sq_nonneg (e+269/1000)]
  · nlinarith only [h2,sq_nonneg e,sq_nonneg (d+913/1000)]

theorem extrapolate (a b c d μ G α β : ℝ) (ha : 0 < a) (hc : 0 < c) :
    (α*G+β)/a = b/a+μ + (α*(d+μ*c)+β-(b+μ*a))/a +
      ((G-d)/c-μ) * (1 + (α*c/a-1)) := by
  field_simp
  ring

/-- This is the error functional used in the stronger numerical test.
It holds for either sign of the two affine parameters. -/
theorem cauchy (v e d z : ℝ) (hv : 0 < v) :
    (e+z*d)^2 ≤ (e^2+v*d^2)*(1+z^2/v) := by
  rw [← sub_nonneg]
  have eq : (e^2+v*d^2)*(1+z^2/v) - (e+z*d)^2 = (e*z-v*d)^2/v := by
    field_simp
    ring
  rw [eq]
  exact div_nonneg (sq_nonneg _) hv.le

/-- Sitewise exclusion for any affine calibration and any two contact
shapes satisfying the coefficient premises. The resistance unit is MΩ. -/
theorem resistance (a b c d μ G α β F v : ℝ) (ha : 0 < a) (hc : 0 < c)
    (hv : 868/10000 ≤ v) (hv' : v ≤ 87/1000)
    (hm : 267/1000 ≤ b/a+μ) (hm' : b/a+μ ≤ 308/1000)
    (hz : 28 ≤ (G-d)/c-μ) (hf : F/a ≤ 411/100000)
    (hfit : good v (b/a+μ) ((α*(d+μ*c)+β-(b+μ*a))/a) (α*c/a-1)) :
    0 < α*G+β ∧ 10000*F/(α*G+β) < 17 := by
  obtain ⟨he,hd⟩ := bounds _ _ _ _ hv hv' hm hm' hfit
  have hprod : (28:ℝ)*(87/1000) ≤ ((G-d)/c-μ) * (1 + (α*c/a-1)) :=
    mul_le_mul hz (by linarith) (by norm_num) (by linarith)
  have h : 243/100 < (α*G+β)/a := by
    rw [extrapolate a b c d μ G α β ha hc]
    linarith only [hm,he,hprod]
  rw [lt_div_iff₀ ha] at h
  rw [div_le_iff₀ ha] at hf
  have hp : 0 < α*G+β := by linarith
  exact ⟨hp,(div_lt_iff₀ hp).mpr (by linarith)⟩

end Overlap
