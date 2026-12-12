import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Closed terminal capacity and Gibbs passivity.
Use a real conjugate charge Q and H_v = H - v Q. The pulse law
v (Q_t - Q_0) = E_t - E_0 follows from conservation of H_v. -/
noncomputable section
open Finset Real
namespace Gate

theorem reservoir (n x y t j : ℝ) (ht : 0 < t) (hx : 0 ≤ x) (hy : 0 ≤ y)
    (ux : x ≤ n) (uy : y ≤ n) (h : j=(y-x)/t) :
    |j| *t ≤ n := by
  rw [h,abs_div,abs_of_pos ht,div_mul_cancel₀ _ ht.ne',abs_le]
  constructor <;> linarith

theorem differential (a b n t h : ℝ) (ht : 0 < t) (hh : 0 < h)
    (ha : |a| *t ≤ n) (hb : |b| *t ≤ n) :
    |(a-b)/(2*h)| ≤ n/(t*h) := by
  rw [abs_div,abs_of_pos (by positivity : 0 < 2*h)]
  apply (div_le_div_iff₀ (by positivity) (by positivity)).mpr
  have h' := mul_le_mul_of_nonneg_right (show |a-b| ≤ |a|+|b| by rw [sub_eq_add_neg]; simpa using abs_add_le a (-b)) ht.le
  have d : |a-b| *t ≤ 2*n := by linarith
  nlinarith [mul_le_mul_of_nonneg_right d hh.le]

-- Scalar Gibbs inequality. Summed against a doubly stochastic
-- transition matrix, the right hand side cancels.
theorem convexEnergy (x y b : ℝ) :
    exp (-b*x)-exp (-b*y) ≤ exp (-b*x)*(b*(y-x)) := by
  have h := mul_le_mul_of_nonneg_left (add_one_le_exp (b*(x-y))) (exp_pos (-b*x)).le
  rw [← exp_add,show -b*x+b*(x-y) = -b*y by ring] at h
  linarith

theorem passive {I : Type} [Fintype I] (p : I → I → ℝ) (E : I → ℝ)
    (pos : ∀ i j, 0 ≤ p i j) (row : ∀ i, ∑ j, p i j = 1)
    (col : ∀ j, ∑ i, p i j = 1) (b : ℝ) (hb : 0 < b) :
    0 ≤ ∑ i, ∑ j, p i j * exp (-b*E i) * (E j-E i) := by
  have c : (∑ i, ∑ j, p i j * (exp (-b*E i)-exp (-b*E j))) = 0 := by
    simp only [mul_sub,sum_sub_distrib]
    have l : ∑ i, ∑ j, p i j * exp (-b*E i) = ∑ i, exp (-b*E i) := by
      simp [← sum_mul,row]
    have r : ∑ i, ∑ j, p i j * exp (-b*E j) = ∑ j, exp (-b*E j) := by
      rw [sum_comm]
      simp [← sum_mul,col]
    rw [l,r,sub_self]
  apply nonneg_of_mul_nonneg_right _ hb
  conv => lhs; rw [← c]
  rw [mul_sum]
  apply sum_le_sum
  intro i _
  rw [mul_sum]
  apply sum_le_sum
  intro j _
  exact (mul_le_mul_of_nonneg_left (convexEnergy (E i) (E j) b)
    (pos i j)).trans (le_of_eq (by ring))

theorem pulse (x y v E E' t : ℝ) (ht : 0 < t)
    (work : E ≤ E') (conservation : E' - v*y = E - v*x) :
    0 ≤ v*((y-x)/t) := by
  rw [← mul_div_assoc]
  exact div_nonneg (by linarith) ht.le

-- Conditional expectation after a contraction C. Centering the target
-- at the conditional mean uses only the inverse trial acceptance.
theorem accepted (a b u v d : ℝ) (hv : 0 < v)
    (meter : |(a-u*a/u)-(b-v*a/u)| ≤ d) (hu : 0 < u) :
    |a/u-b/v| ≤ d/v := by
  rw [le_div_iff₀ hv,←abs_of_pos hv,←abs_mul,abs_of_pos hv]
  have h : (a/u-b/v)*v = (a-u*a/u)-(b-v*a/u) := by field_simp;ring
  rw [h]
  exact meter

end Gate
