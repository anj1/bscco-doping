import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-! Exact identifiability results for a voltage-clamped readout.
A nonnegative shunt is in the *differential measurement channel*.
This result is conditional on admitting that boundary path. -/
noncomputable section
open Finset
namespace Boundary

theorem lineOutput (v d Z : ℝ) :
    (v/(2*Z)-d/(2*Z)) - (d/(2*Z)-v/(2*Z)) = (v-d)/Z := by
  by_cases h : Z = 0
  · simp [h]
  field_simp
  ring

-- For a finite cyclic sequence, in particular a complete ac period.
-- Nonnegativity is exact. The continuous identity follows by translation
-- invariance of the time integral for a finite-energy waveform.
theorem passive {I : Type} (s : Finset I) (v d : I → ℝ) (Z : ℝ) (hz : 0 < Z)
    (equalNorm : ∑ i ∈ s, (v i)^2 = ∑ i ∈ s, (d i)^2) :
    0 ≤ ∑ i ∈ s, v i * ((v i - d i)/Z) := by
  have h := sum_nonneg (s:=s) (fun i _ => sq_nonneg (v i - d i))
  have eq : ∑ i ∈ s, (v i - d i)^2 =
      ∑ i ∈ s, (v i^2 - 2*v i*d i + d i^2) := by
    apply sum_congr rfl
    intro i _
    ring
  rw [eq, sum_add_distrib, sum_sub_distrib] at h
  have dg : ∑ i ∈ s, v i * ((v i-d i)/Z) =
      ((∑ i ∈ s, v i^2) - ∑ i ∈ s, v i*d i)/Z := by
    rw [← sum_sub_distrib, div_eq_mul_inv, sum_mul]
    apply sum_congr rfl
    intro i _
    ring
  rw [dg]
  apply div_nonneg _ hz.le
  simp only [mul_assoc, ← mul_sum] at h
  linarith

theorem dc (u Z : ℝ) : (u-u)/Z = 0 := by simp

theorem ac (u y : ℝ) (h : y ≠ 0) : (u-(-u))/(2/y) = y*u := by
  field_simp
  ring

def normal (a b c d G : ℝ) := b+a/c*(G-d)

-- The additive admittance survives the quadratic overlap matching.
theorem transfer (a b c d G y z : ℝ) :
    normal a (b+y) c (d+z) (G+z) = normal a b c d G + y := by
  unfold normal
  ring

def P (g G y : ℝ) := g / (G+y)^2

-- No sign, shape, or microscopic mechanism is assumed for the bare modulation.
theorem target (g G T : ℝ) (hg : 0 < g) (hG : 0 < G) (ht : 0 < T)
    (allow : T ≤ g/G^2) :
    ∃ y : ℝ, 0 ≤ y ∧ P g G y = T := by
  have he : T*G^2 ≤ g := (le_div_iff₀ (by positivity : 0 < G^2)).mp allow
  have hv : G^2 ≤ g/T := (le_div_iff₀ ht).mpr (by linarith)
  have hx := Real.sqrt_le_sqrt hv
  rw [Real.sqrt_sq hG.le] at hx
  refine ⟨Real.sqrt (g/T)-G, by linarith, ?_⟩
  unfold P
  rw [add_sub_cancel, Real.sq_sqrt (by positivity)]
  field_simp

-- Every finite set of positive bare maps admits both harmonic signs
-- under independently chosen nonnegative pickup. Inputs can come from
-- an exact, interacting electron-nuclear calculation.
theorem prescribe {I : Type} (s : Finset I) (x g G : I → ℝ) (a : ℝ)
    (hn : s.Nonempty) (hg : ∀ i ∈ s, 0 < g i) (hG : ∀ i ∈ s, 0 < G i)
    (hm : ∀ i ∈ s, 0 < 1+a*x i)
    (mean : ∑ i ∈ s, x i = 0)
    (sq : 2*(∑ i ∈ s, x i^2) = (s.card : ℝ)) :
    ∃ y : I → ℝ, (∀ i ∈ s, 0 ≤ y i) ∧
      0 < (∑ i ∈ s, P (g i) (G i) (y i)) ∧
      2*(∑ i ∈ s, x i * P (g i) (G i) (y i)) /
        (∑ i ∈ s, P (g i) (G i) (y i)) = a := by
  classical
  let v : I → ℝ := fun i => (g i/G i^2)/(1+a*x i)
  obtain ⟨j,hj,small⟩ := exists_min_image s v hn
  let b := v j
  have hb : 0 < b := div_pos (div_pos (hg j hj) (pow_pos (hG j hj) _)) (hm j hj)
  have get : ∀ i ∈ s, ∃ y, 0 ≤ y ∧ P (g i) (G i) y = b*(1+a*x i) := by
    intro i hi
    exact target _ _ _ (hg i hi) (hG i hi) (mul_pos hb (hm i hi))
      ((le_div_iff₀ (hm i hi)).mp (small i hi))
  let y : I → ℝ := fun i => if hi : i ∈ s then (get i hi).choose else 0
  have yp : ∀ i ∈ s, 0 ≤ y i ∧ P (g i) (G i) (y i) = b*(1+a*x i) := by
    intro i hi
    simpa only [y, dite_eq_left hi] using (get i hi).choose_spec
  have pos : 0 < ∑ i ∈ s, P (g i) (G i) (y i) := by
    apply sum_pos _ hn
    intro i hi
    rw [(yp i hi).2]
    exact mul_pos hb (hm i hi)
  refine ⟨y,fun i hi => (yp i hi).1,pos,?_⟩
  apply (div_eq_iff pos.ne').mpr
  have num : ∑ i ∈ s, x i * P (g i) (G i) (y i) =
      ∑ i ∈ s, (b*x i+(b*a)*x i^2) := by
    apply sum_congr rfl
    intro i hi
    rw [(yp i hi).2]
    ring
  have den : ∑ i ∈ s, P (g i) (G i) (y i) =
      ∑ i ∈ s, (b+(b*a)*x i) := by
    apply sum_congr rfl
    intro i hi
    rw [(yp i hi).2]
    ring
  rw [num,den,sum_add_distrib,sum_add_distrib,← mul_sum,← mul_sum,
      ← mul_sum,mean,sum_const,nsmul_eq_mul,← sq]
  ring

-- Exact lower envelope for a calibrated nonnegative pickup fraction.
-- u and v are xP sums on the respective lobes, with the minus sign removed.
theorem safety (u v u' v' r : ℝ) (hu : u ≤ (1+r)^2*u') (hv : v' ≤ v)
    (margin : (1+r)^2*v < u) : 0 < u'-v' := by
  by_contra! h
  nlinarith [mul_le_mul_of_nonneg_left (show u' ≤ v by linarith) (sq_nonneg (1+r))]

end Boundary
