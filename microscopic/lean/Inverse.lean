import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-! Galerkin resolvent enclosures on the form domain.
Use the underlying real scalar product of a complex Hilbert space.
The trial space need not resolve individual eigenvectors or multiplicities. -/

noncomputable section
open scoped RealInnerProductSpace
namespace Micro
variable {H E : Type} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {V : Type} [AddCommGroup V] [Module ℝ V]

-- W : V → E embeds the form domain with the norm given by a
-- coercive lower comparison operator. R is the residual measured
-- in the dual norm. V need not be the operator domain of H.
structure Solver (H V E : Type)
    [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    [AddCommGroup V] [Module ℝ V]
    [NormedAddCommGroup E] [InnerProductSpace ℝ E] where
  a : V →ₗ[ℝ] V →ₗ[ℝ] ℝ
  embed : V →ₗ[ℝ] H
  W : V →ₗ[ℝ] E
  inv : H →ₗ[ℝ] V
  trial : H →ₗ[ℝ] V
  R : H →ₗ[ℝ] E
  symmetric : ∀ v w, a v w = a w v
  lower : ∀ v, ‖W v‖^2 ≤ a v v
  solves : ∀ x v, a (inv x) v = ⟪x, embed v⟫
  galerkin : ∀ x y, a (trial x) (trial y) = ⟪x, embed (trial y)⟫
  residual : ∀ x v, ⟪R x, W v⟫ = ⟪x, embed v⟫ - a (trial x) v

namespace Solver
variable (s : Solver H V E)

def error (x : H) := s.inv x - s.trial x

theorem orthogonal (x y : H) : s.a (s.error x) (s.trial y) = 0 := by
  simp only [error, map_sub, LinearMap.sub_apply, s.solves, s.galerkin, sub_self]

theorem formError (x y : H) :
    ⟪x, s.embed (s.error y)⟫ = ⟪s.R x, s.W (s.error y)⟫ := by
  rw [s.residual, s.symmetric (s.trial x), s.orthogonal, sub_zero]

theorem energyIdentity (x : H) :
    ⟪x, s.embed (s.error x)⟫ = s.a (s.error x) (s.error x) := by
  rw [s.formError, s.residual, ← s.solves]
  conv => rhs; lhs; arg 2; unfold error
  rw [map_sub, LinearMap.sub_apply]

theorem weightedError (x : H) : ‖s.W (s.error x)‖ ≤ ‖s.R x‖ := by
  have z := s.lower (s.error x)
  rw [← s.energyIdentity, s.formError] at z
  have h := z.trans (real_inner_le_norm _ _)
  by_contra! hh
  nlinarith [norm_nonneg (s.R x)]

theorem enclosure (x : H) :
    0 ≤ ⟪x, s.embed (s.error x)⟫ ∧
    ⟪x, s.embed (s.error x)⟫ ≤ ‖s.R x‖^2 := by
  constructor
  · rw [s.energyIdentity]
    exact le_trans (sq_nonneg _) (s.lower _)
  · rw [s.formError, pow_two]
    exact le_trans (real_inner_le_norm _ _)
      (mul_le_mul_of_nonneg_left (s.weightedError x) (norm_nonneg _))

theorem normError (δ : ℝ) (hδ : 0 ≤ δ)
    (bound : ∀ x, ‖s.R x‖^2 ≤ δ*‖x‖^2) (x : H) :
    ‖s.embed (s.inv x) - s.embed (s.trial x)‖ ≤ δ*‖x‖ := by
  rw [← map_sub]
  let y := s.embed (s.error x)
  change ‖y‖ ≤ δ*‖x‖
  have d : ‖y‖^2 ≤ ‖s.R y‖*‖s.R x‖ := by
    rw [← real_inner_self_eq_norm_sq]
    conv => lhs; arg 2; change s.embed (s.error x)
    rw [s.formError]
    exact le_trans (real_inner_le_norm _ _)
      (mul_le_mul_of_nonneg_left (s.weightedError x) (norm_nonneg _))
  have t : (‖y‖^2)^2 ≤ (‖y‖*(δ*‖x‖))^2 := by
    calc
      _ ≤ (‖s.R y‖*‖s.R x‖)^2 := by gcongr
      _ = ‖s.R y‖^2*‖s.R x‖^2 := mul_pow _ _ _
      _ ≤ δ*‖y‖^2*(δ*‖x‖^2) := by gcongr <;> exact bound _
      _ = _ := by ring
  have u : ‖y‖^2 ≤ ‖y‖*(δ*‖x‖) :=
    (sq_le_sq₀ (by positivity) (by positivity)).mp t
  by_contra! h
  nlinarith [mul_nonneg hδ (norm_nonneg x)]

end Solver

-- Split R into the omitted free source and the residual of the finite solve.
-- In application a^2=1/w_out and b^2 bounds the weighted residual Gram matrix.
omit [InnerProductSpace ℝ E] in
theorem residualSplit (u v : E) (p q a b : ℝ)
    (hp : ‖u‖ ≤ a*p) (hq : ‖v‖ ≤ b*q) :
    ‖u-v‖^2 ≤ (a^2+b^2)*(p^2+q^2) := by
  have h := le_trans (norm_sub_le u v) (add_le_add hp hq)
  calc
    _ ≤ (a*p+b*q)^2 := by gcongr
    _ ≤ _ := by nlinarith [sq_nonneg (a*q-b*p)]

end Micro
