import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-! A sharp robustness radius for site-dependent conductance errors.
For the sign of a harmonic take wᵢ = xᵢ (Jᵢ / Gᵢ)². For a lower bound
A > b use wᵢ = (2 xᵢ − b) (Jᵢ / Gᵢ)². -/
noncomputable section
open Finset Real
namespace Conductance

variable {ι : Type} (s : Finset ι) (w : ι → ℝ)

def posMass := ∑ i ∈ s, max (w i) 0
def negMass := ∑ i ∈ s, max (-w i) 0

def critical := (√(posMass s w) - √(negMass s w)) /
                (√(posMass s w) + √(negMass s w))

def admissible (ε : ℝ) (u : ι → ℝ) :=
  ∀ i ∈ s, 1 - ε ≤ u i ∧ u i ≤ 1 + ε

def endpoint (ε : ℝ) (i : ι) := if 0 ≤ w i then 1 + ε else 1 - ε

theorem minimum (ε : ℝ) (hε : ε < 1) (u : ι → ℝ) (hu : admissible s ε u) :
    (∑ i ∈ s, w i / (endpoint w ε i)^2) ≤ ∑ i ∈ s, w i / (u i)^2 := by
  apply sum_le_sum
  intro i hi
  obtain ⟨hl, hr⟩ := hu i hi
  have hl' : 0 < 1 - ε := by linarith
  have hp := hl'.trans_le hl
  have hr' := hp.trans_le hr
  unfold endpoint
  split
  · exact div_le_div_of_nonneg_left (by assumption) (by positivity)
      (pow_le_pow_left₀ hp.le hr 2)
  · rw [div_le_div_iff₀ (by positivity) (by positivity)]
    exact mul_le_mul_of_nonpos_left (pow_le_pow_left₀ hl'.le hl 2) (by linarith)

theorem endpoint_value (ε : ℝ) :
    (∑ i ∈ s, w i / (endpoint w ε i)^2) =
      posMass s w / (1 + ε)^2 - negMass s w / (1 - ε)^2 := by
  unfold posMass negMass
  simp only [div_eq_mul_inv, sum_mul]
  rw [← sum_sub_distrib]
  apply sum_congr rfl
  intro i _
  unfold endpoint
  split
  · rename_i h
    rw [max_eq_left h, max_eq_right (neg_nonpos.mpr h), zero_mul, sub_zero]
  · rename_i h
    have hn := le_of_not_ge h
    rw [max_eq_right hn, max_eq_left (neg_nonneg.mpr hn), zero_mul, neg_mul, sub_neg_eq_add,
        zero_add]

theorem threshold (P N ε : ℝ) (hp : 0 < P) (hn : 0 < N) (h0 : 0 ≤ ε) (h1 : ε < 1) :
    0 < P / (1 + ε)^2 - N / (1 - ε)^2 ↔ ε < (√P - √N) / (√P + √N) := by
  have hm : 0 < 1 - ε := by linarith
  have h : 0 < √P + √N := by positivity
  rw [sub_pos, div_lt_div_iff₀ (by positivity) (by positivity), lt_div_iff₀ h]
  have eq : N * (1 + ε)^2 < P * (1 - ε)^2 ↔
      (√N * (1 + ε))^2 < (√P * (1 - ε))^2 := by
    rw [mul_pow, mul_pow, sq_sqrt hn.le, sq_sqrt hp.le]
  rw [eq, sq_lt_sq₀ (by positivity) (by positivity)]
  constructor <;> intro h' <;> linarith

theorem sharp (ε : ℝ) (h0 : 0 ≤ ε) (h1 : ε < 1)
    (hp : 0 < posMass s w) (hn : 0 < negMass s w) :
    (∀ u, admissible s ε u → 0 < ∑ i ∈ s, w i / (u i)^2) ↔ ε < critical s w := by
  unfold critical
  rw [← threshold _ _ _ hp hn h0 h1, ← endpoint_value]
  constructor
  · intro h
    apply h
    intro i _
    unfold endpoint
    split <;> constructor <;> linarith
  · intro h u hu
    exact h.trans_le (minimum s w ε h1 u hu)

-- If u and v are the positive and negative groups' effective gains,
-- the exact signed imbalance suffices even for large pointwise errors.
theorem signed_gain (P N u v : ℝ) (hp : 0 < P) (hn : 0 < N) (hu : 0 < u) (hv : 0 < v) :
    0 < P / u^2 - N / v^2 ↔ (u-v)/(u+v) < (√P-√N)/(√P+√N) := by
  rw [sub_pos, div_lt_div_iff₀ (by positivity) (by positivity),
      div_lt_div_iff₀ (by positivity) (by positivity)]
  have eq : N * u^2 < P * v^2 ↔ (√N * u)^2 < (√P * v)^2 := by
    rw [mul_pow, mul_pow, sq_sqrt hn.le, sq_sqrt hp.le]
  rw [eq, sq_lt_sq₀ (by positivity) (by positivity)]
  constructor <;> intro h <;> linarith

end Conductance
