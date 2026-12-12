import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-! Quantitative reduction steps. Analytic norm hypotheses are separated
from the operator algebra and the final interval comparisons. -/
noncomputable section
open Finset
open scoped RealInnerProductSpace
namespace Weak

/-- Schur equation with an odd perturbation and a scalar energy shift.
Realify the complex Hilbert space for the real part of the quadratic form. -/
theorem schur {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (A : E →ₗ[ℝ] E) (w y : E) (q s : ℝ) (hq : 0 ≤ q) (hq' : q < 1)
    (small : ∀ v, ‖A v‖ ≤ q*‖v‖) (res : y = w - A y)
    (parity : |⟪w, A w⟫| ≤ s * ‖w‖^2) :
    |⟪w, y⟫ - ⟪w, w⟫| ≤ ‖w‖^2 * (s + q^2 / (1-q)) := by
  have pos : 0 < 1 - q := by linarith
  have ny : ‖y‖ ≤ ‖w‖ / (1-q) := by
    rw [le_div_iff₀ pos]
    have h : ‖y‖ ≤ ‖w‖ + ‖A y‖ := by
      calc ‖y‖ = ‖w - A y‖ := congrArg norm res
           _ ≤ _ := norm_sub_le _ _
    linarith [small y]
  have ww : y-w = A (A y) - A w := by
    have h : A y = A w - A (A y) := by
      simpa only [map_sub] using congrArg A res
    calc
      y-w = (w - A y) - w := congrArg (fun v => v-w) res
      _ = -(A y) := by rw [sub_right_comm, sub_self, zero_sub]
      _ = -(A w - A (A y)) := congrArg Neg.neg h
      _ = A (A y) - A w := neg_sub _ _
  rw [← inner_sub_right, ww, inner_sub_right]
  calc
    _ ≤ |⟪w, A (A y)⟫| + |⟪w, A w⟫| := abs_sub _ _
    _ ≤ ‖w‖ * ‖A (A y)‖ + s * ‖w‖^2 := by
      exact add_le_add (by simpa only [Real.norm_eq_abs] using
        (norm_inner_le_norm w (A (A y)) (𝕜 := ℝ))) parity
    _ ≤ ‖w‖ * (q * (q * (‖w‖ / (1-q)))) + s * ‖w‖^2 := by
      have bound := (small (A y)).trans
        (mul_le_mul_of_nonneg_left ((small y).trans (mul_le_mul_of_nonneg_left ny hq)) hq)
      exact add_le_add (mul_le_mul_of_nonneg_left bound (norm_nonneg _)) le_rfl
    _ = _ := by ring

/-- A telescoping majorant of all remaining derivative terms.
Index 0 denotes fourth order. The estimate is uniform in truncation. -/
theorem pulseTail (a : ℕ → ℝ) (z : ℝ)
    (pos : ∀ k, 0 ≤ a k) (first : 3*a 0 ≤ 2*z)
    (ratio : ∀ k, 3*a (k+1) ≤ a k) (n : ℕ) :
    ∑ k ∈ range n, a k ≤ z := by
  have h : 2*(∑ k ∈ range n, a k) + 3*a n ≤ 2*z := by
    induction n with
    | zero => simpa using first
    | succ n ih =>
      rw [sum_range_succ]
      linarith [ratio n]
  linarith [pos n]

theorem pulseRatio (r z : ℝ) (hr : 4 ≤ r) (hz : z ≤ 1/2) :
    3*(r+1)*z ≤ r^2 := by
  have h := mul_le_mul_of_nonneg_left hz (show 0 ≤ 3*(r+1) by linarith)
  nlinarith [sq_nonneg (r-4)]

structure Site where
  pair : ℝ
  conductance : ℝ
  factor : ℝ

def proxy (p : Site) := (p.factor*|p.pair|/p.conductance)^2

def valid (p : Site) (jl ju gl gu e : ℝ) : Prop :=
  jl ≤ |p.pair| ∧ |p.pair| ≤ ju ∧ gl ≤ p.conductance ∧ p.conductance ≤ gu ∧
    1-e ≤ p.factor ∧ p.factor ≤ 1+e

theorem propagate {p : Site} {jl ju gl gu e lo hi : ℝ}
    (box : valid p jl ju gl gu e) (hj : 0 < jl) (hg : 0 < gl) (he : e < 1)
    (lower : lo ≤ ((1-e)*jl/gu)^2) (upper : ((1+e)*ju/gl)^2 ≤ hi) :
    lo ≤ proxy p ∧ proxy p ≤ hi := by
  obtain ⟨a,b,c,d,f,g⟩ := box
  have hG := hg.trans_le c
  have hU := hG.trans_le d
  have em : 0 < 1-e := by linarith
  have hx := em.trans_le f
  have low : (1-e)*jl/gu ≤ p.factor*|p.pair|/p.conductance :=
    div_le_div₀ (by positivity) (mul_le_mul f a hj.le hx.le) hG d
  have high : p.factor*|p.pair|/p.conductance ≤ (1+e)*ju/gl :=
    div_le_div₀ (mul_nonneg (hx.trans_le g).le (hj.trans_le (a.trans b)).le)
      (mul_le_mul g b (abs_nonneg _) (hx.trans_le g).le) hg c
  exact ⟨lower.trans (pow_le_pow_left₀ (by positivity) low 2),
    (pow_le_pow_left₀ (by positivity) high 2).trans upper⟩

end Weak
