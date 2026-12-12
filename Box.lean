import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-! Algebra of the five-parameter junction reduction.
The numeric data and exact tree replay are handled by verify_box.py.
All results here apply to arbitrary finite site and vertex sets. -/
noncomputable section
namespace Junction
open Finset

def blend (a b t : ℝ) := (1-t)*a + t*b

-- In any one coordinate, dyadic subdivision retains exactly the parent value.
theorem bisect (a b t : ℝ) (ht : 0 ≤ t) (hu : t ≤ 1) :
    ∃ r ∈ Set.Icc (0 : ℝ) 1,
      blend a b t = blend a ((a+b)/2) r ∨
      blend a b t = blend ((a+b)/2) b r := by
  by_cases h : t ≤ 1/2
  · exact ⟨2*t, ⟨by linarith, by linarith⟩, Or.inl (by unfold blend; ring)⟩
  · exact ⟨2*t-1, ⟨by linarith, by linarith⟩, Or.inr (by unfold blend; ring)⟩

-- A product of affine functions of separate coordinates is multiaffine.
theorem tensorProduct (a b c d t s : ℝ) :
    blend a b t * blend c d s =
      blend (blend (a*c) (a*d) s) (blend (b*c) (b*d) s) t := by
  unfold blend
  ring

-- Vertex-wise linear inequalities transport through each interpolation.
-- The denominator at an individual vertex need not be positive.
theorem lower {V : Type} (v : Finset V) (w a b : V → ℝ) (r : ℝ)
    (weights : ∀ k ∈ v, 0 ≤ w k)
    (den : 0 < ∑ k ∈ v, w k * b k)
    (corner : ∀ k ∈ v, r * b k ≤ a k) :
    r ≤ (∑ k ∈ v, w k * a k) / (∑ k ∈ v, w k * b k) := by
  apply (le_div_iff₀ den).mpr
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro k hk
  rw [mul_left_comm]
  exact mul_le_mul_of_nonneg_left (corner k hk) (weights k hk)

theorem upper {V : Type} (v : Finset V) (w a b : V → ℝ) (r : ℝ)
    (weights : ∀ k ∈ v, 0 ≤ w k)
    (den : 0 < ∑ k ∈ v, w k * b k)
    (corner : ∀ k ∈ v, a k ≤ r * b k) :
    (∑ k ∈ v, w k * a k) / (∑ k ∈ v, w k * b k) ≤ r := by
  apply (div_le_iff₀ den).mpr
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro k hk
  rw [mul_left_comm r]
  exact mul_le_mul_of_nonneg_left (corner k hk) (weights k hk)

-- At a negative-conductance vertex the lower comparison is automatic.
theorem resistanceCorner (i g r : ℝ) (hi : 0 ≤ i) (hr : 0 ≤ r)
    (h : 0 < g → r ≤ i/g) : r*g ≤ i := by
  by_cases hg : 0 < g
  · exact (le_div_iff₀ hg).mp (h hg)
  · exact le_trans (mul_nonpos_of_nonneg_of_nonpos hr (le_of_not_gt hg)) hi

theorem discardResistance {S : Type} (s : Finset S) (i g r : S → ℝ)
    (cap : ℝ) (bounds : ∀ j ∈ s, r j ≤ i j / g j)
    (excluded : cap < 1000 * ∑ j ∈ s, r j) :
    cap < 1000 * ∑ j ∈ s, i j / g j := by
  exact lt_of_lt_of_le excluded (mul_le_mul_of_nonneg_left
     (Finset.sum_le_sum bounds) (by norm_num))

-- Sitewise conductance and amplitude can be divided by separate common factors.
theorem rescale (j g sj sg : ℝ) (hj : 0 < sj) (hg : 0 < sg) (h : 0 < g) :
    ((j/sj)/(g/sg))^2 = (sg/sj)^2*(j/g)^2 := by
  field_simp

theorem ratioSquare (j g jl ju gl gu : ℝ) (hj : 0 ≤ jl) (hg : 0 < gl)
    (jlo : jl ≤ j) (jhi : j ≤ ju) (glo : gl ≤ g) (ghi : g ≤ gu) :
    (jl/gu)^2 ≤ (j/g)^2 ∧ (j/g)^2 ≤ (ju/gl)^2 := by
  have gpos := lt_of_lt_of_le hg glo
  have upos := lt_of_lt_of_le gpos ghi
  have jpos := le_trans hj jlo
  have a : jl/gu ≤ j/g := by
    apply (div_le_div_iff₀ upos gpos).mpr
    exact mul_le_mul jlo ghi gpos.le jpos
  have b : j/g ≤ ju/gl := by
    apply (div_le_div_iff₀ gpos hg).mpr
    exact mul_le_mul jhi glo hg.le (le_trans jpos jhi)
  exact ⟨pow_le_pow_left₀ (div_nonneg hj upos.le) a 2,
    pow_le_pow_left₀ (div_nonneg jpos gpos.le) b 2⟩

-- One signed bound handles both a positive endpoint leaf (d=1) and a
-- reference exclusion leaf (d=-1). The multiplier m absorbs rescaling.
theorem signedLeaf {S : Type} (s : Finset S) (x p lo hi : S → ℝ)
    (m d t : ℝ) (hm : 0 < m) (hp : 0 < ∑ j ∈ s, p j)
    (bounds : ∀ j ∈ s, lo j ≤ m * p j ∧ m * p j ≤ hi j)
    (proof : 0 < ∑ j ∈ s, d*(2*x j-t) *
      (if 0 ≤ d*(2*x j-t) then lo j else hi j)) :
    0 < d * (2 * (∑ j ∈ s, x j * p j) / (∑ j ∈ s, p j) - t) := by
  have h : 0 < ∑ j ∈ s, (m*d*2*(x j*p j) - m*d*t*p j) := by
    apply lt_of_lt_of_le proof
    apply Finset.sum_le_sum
    intro j hj
    have eq : m*d*2*(x j*p j)-m*d*t*p j = d*(2*x j-t)*(m*p j) := by ring
    rw [eq]
    split
    · exact mul_le_mul_of_nonneg_left (bounds j hj).1 (by assumption)
    · exact mul_le_mul_of_nonpos_left (bounds j hj).2 (by linarith)
  rw [Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at h
  apply pos_of_mul_pos_right _ hm.le
  field_simp
  linarith

end Junction
