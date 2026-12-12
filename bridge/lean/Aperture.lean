import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Basic.Real.Basic

/-! A finite, real aperture with nonnegative coefficients for each
signed transfer stencil. The elementwise enclosure and the weighted row
test are separate hypotheses, so the argument also covers uncertain
stencils and amplitudes that vary with position. -/
noncomputable section
open Finset
namespace Aperture

variable {ι κ : Type} (s : Finset ι) (t : Finset κ)

/-- Collect all height components at one lateral position. -/
def total (x : ι → κ → ℝ) (i : ι) := ∑ h ∈ t, x i h

def detector (K : ι → ι → κ → κ → ℝ) (x : ι → κ → ℝ) :=
    ∑ i ∈ s, ∑ j ∈ s, ∑ h ∈ t, ∑ k ∈ t, x i h * K i j h k * x j k

def form (M : ι → ι → ℝ) (z : ι → ℝ) :=
    ∑ i ∈ s, ∑ j ∈ s, M i j * z i * z j

theorem compress {K : ι → ι → κ → κ → ℝ} {M : ι → ι → ℝ} {x : ι → κ → ℝ}
    (hx : ∀ i ∈ s, ∀ h ∈ t, 0 ≤ x i h)
    (upper : ∀ i ∈ s, ∀ j ∈ s, ∀ h ∈ t, ∀ k ∈ t, K i j h k ≤ M i j) :
    detector s t K x ≤ form s M (total t x) := by
  unfold detector form total
  refine sum_le_sum (fun i hi => sum_le_sum (fun j hj => ?_))
  rw [mul_sum _ _ (M i j), sum_mul]
  refine sum_le_sum (fun h hh => ?_)
  rw [mul_sum]
  refine sum_le_sum (fun k hk => ?_)
  rw [mul_comm (x i h)]
  exact mul_le_mul_of_nonneg_right
    (mul_le_mul_of_nonneg_right (upper i hi j hj h hh k hk) (hx i hi h hh)) (hx j hj k hk)

theorem split (M : ι → ι → ℝ) (v y : ι → ℝ)
    (off : ∀ i ∈ s, ∀ j ∈ s, i ≠ j → 0 ≤ M i j)
    (hv : ∀ i ∈ s, 0 < v i) :
    2 * form s M (fun i => v i*y i) ≤
      ∑ i ∈ s, ∑ j ∈ s, ((M i j*v j)*(v i*y i^2) + (M i j*v i)*(v j*y j^2)) := by
  unfold form
  rw [mul_sum]
  refine sum_le_sum (fun i hi => ?_)
  rw [mul_sum]
  refine sum_le_sum (fun j hj => ?_)
  by_cases h : i = j
  · subst j
    exact le_of_eq (by ring)
  · have hpos := mul_nonneg
      (mul_nonneg (mul_nonneg (off i hi j hj h) (hv i hi).le) (hv j hj).le)
      (sq_nonneg (y i-y j))
    linarith only [hpos]

theorem rowBound (M : ι → ι → ℝ) (v y : ι → ℝ) (r : ℝ)
    (sym : ∀ i ∈ s, ∀ j ∈ s, M i j = M j i)
    (off : ∀ i ∈ s, ∀ j ∈ s, i ≠ j → 0 ≤ M i j)
    (hv : ∀ i ∈ s, 0 < v i)
    (rows : ∀ i ∈ s, ∑ j ∈ s, M i j*v j ≤ r*v i) :
    form s M (fun i => v i*y i) ≤ r * ∑ i ∈ s, (v i*y i)^2 := by
  let A := fun i j => (M i j*v j)*(v i*y i^2)
  have h : 2 * form s M (fun i => v i*y i) ≤
      ∑ i ∈ s, ∑ j ∈ s, (A i j + A j i) := by
    apply (split s M v y off hv).trans
    refine le_of_eq (sum_congr rfl (fun i hi => sum_congr rfl (fun j hj => ?_)))
    dsimp [A]
    rw [sym i hi j hj]
  simp only [sum_add_distrib] at h
  have rev : (∑ i ∈ s, ∑ j ∈ s, A j i) = ∑ i ∈ s, ∑ j ∈ s, A i j := sum_comm
  rw [rev] at h
  have b : (∑ i ∈ s, ∑ j ∈ s, A i j) ≤ r * ∑ i ∈ s, (v i*y i)^2 := by
    rw [mul_sum]
    refine sum_le_sum (fun i hi => ?_)
    dsimp [A]
    rw [← sum_mul]
    exact (mul_le_mul_of_nonneg_right (rows i hi)
      (mul_nonneg (hv i hi).le (sq_nonneg _))).trans_eq (by ring)
  linarith only [b,h]

theorem strict {K : ι → ι → κ → κ → ℝ} {M : ι → ι → ℝ} {x : ι → κ → ℝ}
    (v y : ι → ℝ) (r : ℝ) (hr : r < 0)
    (hx : ∀ i ∈ s, ∀ h ∈ t, 0 ≤ x i h)
    (active : 0 < ∑ i ∈ s, (total t x i)^2)
    (upper : ∀ i ∈ s, ∀ j ∈ s, ∀ h ∈ t, ∀ k ∈ t, K i j h k ≤ M i j)
    (sym : ∀ i ∈ s, ∀ j ∈ s, M i j = M j i)
    (off : ∀ i ∈ s, ∀ j ∈ s, i ≠ j → 0 ≤ M i j)
    (hv : ∀ i ∈ s, 0 < v i)
    (rows : ∀ i ∈ s, ∑ j ∈ s, M i j*v j ≤ r*v i)
    (ratio : total t x = fun i => v i*y i) :
    detector s t K x < 0 := by
  have h := compress s t hx upper
  rw [ratio] at h active
  exact (h.trans (rowBound s M v y r sym off hv rows)).trans_lt
    (mul_neg_of_neg_of_pos hr active)

theorem missingWeight (p z : ℝ) (hz : z*(1+p) = 2*p) :
    z*(1+p)/2 = p ∧ z*(1-p)/2 + (1-z)*(1-p)/2 = (1-p)/2 := by
  constructor
  · rw [hz]
    ring
  · ring

end Aperture
