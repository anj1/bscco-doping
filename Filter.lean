import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-! Static two-level tunneling filter.
+B and -A are the Bi and oxygen levels relative to the reference. A shift μ
of the chemical potential changes the off-diagonal resolvent by 1/d.
The last result is a pointwise relative bound for the measured pair proxy. -/
noncomputable section
namespace FilterLayer
open Finset

def den (A B t μ : ℝ) := A*B+t^2+(B-A)*μ-μ^2

-- Second column of the inverse of μI - H for H = [[B,t],[t,-A]].
theorem resolvent (A B t μ : ℝ) (h : den A B t μ ≠ 0) :
    (μ-B)*(-t/den A B t μ)-t*((B-μ)/den A B t μ) = 0 ∧
    -t*(-t/den A B t μ)+(μ+A)*((B-μ)/den A B t μ) = 1 := by
  constructor
  · field_simp
    ring
  · field_simp
    unfold den
    ring

def ratioDen (A B t μ : ℝ) := den A B t μ / (A*B+t^2)

theorem sector (A B t μ : ℝ) (ha : 2.173 ≤ A) (ha' : A ≤ 2.533)
    (hb : 1.620 ≤ B) (hb' : B ≤ 1.980) (hu : |μ| ≤ 0.111) :
    0.967 ≤ ratioDen A B t μ ∧ ratioDen A B t μ ≤ 1.033 ∧
    (0 ≤ μ → ratioDen A B t μ ≤ 1) ∧
    (μ ≤ 0 → 1 ≤ ratioDen A B t μ) := by
  have hn : 0 < A*B + t^2 := by
    have : 0 < A := by linarith
    have : 0 < B := by linarith
    positivity
  have hr : 2.173*1.620 ≤ A*B :=
    mul_le_mul ha hb (by norm_num) (by linarith)
  have hgap : |B-A-μ| ≤ 1.024 := by
    rw [abs_le]
    constructor <;> linarith [(abs_le.mp hu).1,(abs_le.mp hu).2]
  have gap : B-A-μ ≤ 0 := by linarith [(abs_le.mp hu).1]
  have diff : |(B-A-μ)*μ| ≤ 1.024*0.111 := by
    rw [abs_mul]
    exact mul_le_mul hgap hu (abs_nonneg _) (by norm_num)
  unfold ratioDen den
  refine ⟨(le_div_iff₀ hn).mpr ?_, (div_le_iff₀ hn).mpr ?_, ?_, ?_⟩
  · linarith [(abs_le.mp diff).1,sq_nonneg t]
  · linarith [(abs_le.mp diff).2,sq_nonneg t]
  · intro h
    apply (div_le_iff₀ hn).mpr
    linarith [mul_nonpos_of_nonpos_of_nonneg gap h]
  · intro h
    apply (le_div_iff₀ hn).mpr
    linarith [mul_nonneg_of_nonpos_of_nonpos gap h]

theorem commonShift (a b μ : ℝ)
    (ha : 0.967 ≤ a ∧ a ≤ 1.033 ∧ (0 ≤ μ → a ≤ 1) ∧ (μ ≤ 0 → 1 ≤ a))
    (hb : 0.967 ≤ b ∧ b ≤ 1.033 ∧ (0 ≤ μ → b ≤ 1) ∧ (μ ≤ 0 → 1 ≤ b)) :
    0.967 ≤ a/b ∧ a/b ≤ 1/0.967 := by
  have h : 0 < b := by linarith [hb.1]
  rw [le_div_iff₀ h,div_le_div_iff₀ h (show (0:ℝ)<0.967 by norm_num)]
  rcases le_total 0 μ with k|k
  · constructor <;> linarith [ha.1,hb.1,ha.2.2.1 k,hb.2.2.1 k]
  · constructor <;> linarith [ha.2.1,hb.2.1,ha.2.2.2 k,hb.2.2.2 k]

-- w in [0,1] is the neighbor-channel share of the original conductance.
theorem weighted (r w : ℝ) (hl : 0.967 ≤ r) (hu : r ≤ 1/0.967)
    (hw : 0 ≤ w) (hw' : w ≤ 1) :
    0.967 ≤ (1-w)/r + w*r ∧ (1-w)/r + w*r ≤ 1/0.967 := by
  have hr : 0 < r := by linarith
  have low : 0.967 ≤ 1/r := (le_div_iff₀ hr).mpr (by linarith)
  have high : 1/r ≤ 1/0.967 := by
    rw [div_le_div_iff₀ hr (show (0:ℝ)<0.967 by norm_num)]
    linarith
  have h1 : 0 ≤ 1-w := by linarith
  rw [div_eq_mul_one_div (1-w)]
  constructor
  · linarith [mul_le_mul_of_nonneg_left low h1, mul_le_mul_of_nonneg_left hl hw]
  · linarith [mul_le_mul_of_nonneg_left high h1, mul_le_mul_of_nonneg_left hu hw]

theorem proxy (g h r : ℝ) (hg : 0 < g) (hh : 0 < h)
    (hl : 0.967 ≤ r) (hu : r ≤ 1/0.967) :
    0.967^2 ≤ (r*(g+h)/(g+r^2*h))^2 ∧
    (r*(g+h)/(g+r^2*h))^2 ≤ (1/0.967)^2 := by
  have hp : 0 < g+h := by positivity
  have hr : 0 < r := by linarith
  have hq : 0 < g+r^2*h := by positivity
  have hw : h/(g+h) ≤ 1 := (div_le_iff₀ hp).mpr (by linarith)
  have res := weighted r (h/(g+h)) hl hu (by positivity) hw
  have eq : (1-h/(g+h))/r + h/(g+h)*r = (g+r^2*h)/(r*(g+h)) := by
    field_simp
    ring
  rw [eq, le_div_iff₀ (by positivity), div_le_iff₀ (by positivity)] at res
  constructor
  · apply pow_le_pow_left₀ (by norm_num)
    apply (le_div_iff₀ hq).mpr
    linarith [res.2]
  · apply pow_le_pow_left₀ (by positivity)
    apply (div_le_iff₀ hq).mpr
    linarith [res.1]
end FilterLayer
