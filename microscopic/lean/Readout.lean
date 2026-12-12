import Mathlib.Analysis.Normed.Algebra.MatrixExponential
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Analysis.Complex.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

noncomputable section
open Finset
namespace Micro

-- All voltages below are nonzero sample magnitudes. A pair of
-- least-squares residuals separates into odd and even data exactly.
theorem oddEven (a b odd offset : ℝ) :
    (a-odd-offset)^2 + (b+odd-offset)^2 =
    2*((a-b)/2-odd)^2 + 2*((a+b)/2-offset)^2 := by ring

-- t is the squared positive width, s = V^2, m = maximum s.
-- z=t/(m+t) maps every interior width to (0,1).
theorem shape (s m c z : ℝ) (hm : 0 < m) (hz : z < 1) (ha : 0 < s + (m-s)*z) :
    c/(s + m*z/(1-z)) = c*(1-z)/m +
    c*(1-z)^2/m*((m-s)/(s+(m-s)*z)) := by
  have h : 0 < 1-z := sub_pos.mpr hz
  have he : s + m*z/(1-z) = (s+(m-s)*z)/(1-z) := by
    field_simp
    ring
  rw [he, div_div_eq_mul_div]
  generalize hb : s + (m-s)*z = w at ha ⊢
  field_simp
  rw [← hb]
  ring

theorem slope (m c z : ℝ) (h : 0 < m) (hz : 0 < z) (hz' : z < 1) :
    c/(m*z/(1-z)) = (c*(1-z)^2/m)/(z*(1-z)) := by
  have : 0 < 1-z := sub_pos.mpr hz'
  field_simp

-- The centered weighted least-squares quadratic at fixed width.
theorem profile (a y n d : ℝ) (hd : 0 < d) :
    y-2*a*n+a^2*d = y-n^2/d+d*(a-n/d)^2 := by
  field_simp
  ring

theorem optimum (a y n d : ℝ) (hd : 0 < d) :
    y-n^2/d ≤ y-2*a*n+a^2*d := by
  rw [profile a y n d hd]
  exact le_add_of_nonneg_right (mul_nonneg hd.le (sq_nonneg _))

-- The curvature ratio and intercept shift map both overlap coefficients.
theorem overlap (a b c d v : ℝ) (hc : c ≠ 0) :
    b+a/c*(c*v^2+d-d) = a*v^2+b := by
  field_simp
  ring

theorem intervalProduct (x p l u : ℝ) (hl : l ≤ p) (hu : p ≤ u) :
    (if 0 ≤ x then x*l else x*u) ≤ x*p := by
  split
  · exact mul_le_mul_of_nonneg_left hl (by assumption)
  · exact mul_le_mul_of_nonpos_left hu (by linarith)

-- Taking sign = 1 proves the desired positive sign, -1 the negative sign.
-- Signed data are allowed. Only the sum is required to be strictly positive.
theorem signCertificate {I : Type} (s : Finset I) (x P L U : I → ℝ)
    (a sign : ℝ) (hL : ∀ i ∈ s, L i ≤ P i) (hU : ∀ i ∈ s, P i ≤ U i)
    (hD : 0 < ∑ i ∈ s, L i)
    (hS : 0 < ∑ i ∈ s, if 0 ≤ 2*sign*x i-a then (2*sign*x i-a)*L i
                          else (2*sign*x i-a)*U i) :
    a < sign*(2*(∑ i ∈ s, x i*P i)/(∑ i ∈ s, P i)) := by
  have den := lt_of_lt_of_le hD (sum_le_sum hL)
  have num : 0 < ∑ i ∈ s, (2*sign*x i-a)*P i :=
    lt_of_lt_of_le hS (sum_le_sum fun i hi => intervalProduct _ _ _ _ (hL i hi) (hU i hi))
  simp only [sub_mul, mul_assoc, sum_sub_distrib, ← mul_sum] at num
  rw [← mul_div_assoc, lt_div_iff₀ den]
  linarith

theorem flatMoment {I : Type} (s : Finset I) (x P : I → ℝ) (c : ℝ)
    (balanced : ∑ i ∈ s, x i = 0) (same : ∀ i ∈ s, P i = c) :
    ∑ i ∈ s, x i * P i = 0 := by
  calc
    _ = ∑ i ∈ s, x i * c := sum_congr rfl fun i hi => by rw [same i hi]
    _ = 0 := by rw [← sum_mul, balanced, zero_mul]

section Unitary
open Matrix NormedSpace
variable {n : Type} [Fintype n] [DecidableEq n]
local notation "M" => Matrix n n ℂ

def shift (T : Mˣ) (A : M) : M := (T : M)*A*(↑T⁻¹ : M)

theorem shift_mul (T : Mˣ) (A B : M) :
    shift T A * shift T B = shift T (A*B) := by
  unfold shift
  simp only [Matrix.mul_assoc, ← Matrix.mul_assoc (↑T⁻¹ : M) (T : M), Units.inv_mul, one_mul]

theorem shift_exp (T : Mˣ) (A : M) : exp (shift T A) = shift T (exp A) :=
  Matrix.exp_units_conj T A

-- K = -beta H_initial, J = -i tau H_driven/hbar, Q is a bounded
-- end-of-gate charge meter. Apply twice for the transferred charge.
def gate (K J Q : M) : ℂ :=
  trace (exp K * exp (-J) * Q * exp J) / trace (exp K)

theorem gateCovariance (T : Mˣ) (K J Q : M) :
    gate (shift T K) (shift T J) (shift T Q) = gate K J Q := by
  have neg : -shift T J = shift T (-J) := by simp [shift]
  unfold gate
  rw [neg, shift_exp, shift_exp, shift_exp, shift_mul, shift_mul, shift_mul]
  exact congrArg₂ (fun x y : ℂ => x/y) (trace_units_conj T _) (trace_units_conj T _)

-- In a closed Gibbs state, evolution under the preparation Hamiltonian
-- cannot supply a steady finite-gate current. Voltage protocols must be given.
theorem equilibriumGate (K J Q : M) (hc : Commute J K) :
    gate K J Q = trace (exp K * Q) / trace (exp K) := by
  have h : exp J * exp K = exp K * exp J := by
    rw [← Matrix.exp_add_of_commute J K hc, ← Matrix.exp_add_of_commute K J hc.symm, add_comm]
  have hu : exp J * exp (-J) = 1 := by
    rw [← Matrix.exp_add_of_commute J (-J) (Commute.refl J).neg_right, add_neg_cancel]
    exact NormedSpace.exp_zero
  unfold gate
  rw [trace_mul_comm, ← Matrix.mul_assoc, ← Matrix.mul_assoc, h,
      Matrix.mul_assoc (exp K) (exp J), hu, mul_one]

end Unitary
end Micro
