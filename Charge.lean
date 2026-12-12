import Mathlib.Topology.MetricSpace.Contracting
import Mathlib.Topology.Order.IntermediateValue
import Mathlib.Analysis.Normed.Group.Basic
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

noncomputable section
open Finset Metric

-- A scalar chemical potential enforces the assigned mean electron density.
theorem chargeBracket (mean : ℝ → ℝ)
    (hcont : ContinuousOn mean (Set.Icc (-0.10) 0.21))
    (lo : mean (-0.10) ≤ 4.79) (hi : 4.88 ≤ mean 0.21)
    (p : ℝ) (hp : 0.12 ≤ p) (hp' : p ≤ 0.21) :
    ∃ μ ∈ Set.Icc (-0.10 : ℝ) 0.21, mean μ = 5 - p := by
  have h : 5 - p ∈ Set.Icc (mean (-0.10)) (mean 0.21) :=
    ⟨by linarith, by linarith⟩
  exact intermediate_value_Icc (by norm_num) hcont h

-- dn is a change of the electron vector at fixed total filling.
-- dv is a change in the local chemical potential from the nonlocal kernel.
-- The uniform chemical-potential adjustment u cancels exactly.
theorem neutralContractionSq {ι : Type} (s : Finset ι)
    (dn dv dz : ι → ℝ) (u : ℝ)
    (neutral : ∑ i ∈ s, dn i = 0)
    (sector : ∀ i ∈ s, (dn i)^2 ≤ 0.51 * dn i * (u + dv i))
    (kernel : ∑ i ∈ s, (dv i)^2 ≤ 0.25 * ∑ i ∈ s, (dz i)^2) :
    ∑ i ∈ s, (dn i)^2 ≤ 0.255^2 * ∑ i ∈ s, (dz i)^2 := by
  have h : ∑ i ∈ s, (dn i)^2 ≤
      ∑ i ∈ s, (1.02*u*dn i + 0.51^2 * (dv i)^2) := by
    apply Finset.sum_le_sum
    intro i hi
    linarith [sector i hi, sq_nonneg (dn i - 0.51 * dv i)]
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, neutral] at h
  linarith

theorem orbitalProtection {E : Type} [NormedAddCommGroup E] [CompleteSpace E]
    (F : E → E) (a : E → ℝ) (size : ‖F 0‖ ≤ 0.036)
    (lip : ∀ u ∈ closedBall (0 : E) 0.060, ∀ v ∈ closedBall (0 : E) 0.060,
      dist (F u) (F v) ≤ 0.255 * dist u v)
    (proj : ∀ u v, |a u - a v| ≤ 0.45 * dist u v)
    (alignment : ‖F 0‖ ≤ 2.31 * a (F 0))
    (lower : 0.0066 ≤ a (F 0)) :
    ∃! d : E, d ∈ closedBall (0 : E) 0.060 ∧ F d = d ∧
      0.0042 < a d ∧ |a d - a (F 0)| ≤ 0.356 * a (F 0) := by
  let S := closedBall (0 : E) 0.060
  have hz : (0 : E) ∈ S := mem_closedBall_self (by norm_num)
  have map : Set.MapsTo F S S := by
    intro u hu
    have bound : dist u 0 ≤ 0.060 := mem_closedBall.mp hu
    apply mem_closedBall.mpr
    have q : dist (F 0) 0 ≤ 0.036 := by simpa using size
    linarith [lip u hu 0 hz, dist_triangle (F u) (F 0) 0]
  let f : S → S := fun u => ⟨F u.val, map u.property⟩
  let : Nonempty S := ⟨⟨0, hz⟩⟩
  let : CompleteSpace S := isClosed_closedBall.isComplete.completeSpace_coe
  let κ : NNReal := ⟨0.255, by norm_num⟩
  have c : ContractingWith κ f := by
    refine ⟨?_, LipschitzWith.of_dist_le_mul ?_⟩
    · change (0.255 : ℝ) < 1
      norm_num
    · intro u v
      exact lip u.val u.property v.val v.property
  let d := c.fixedPoint f
  have fixed : F d.val = d.val := congrArg Subtype.val c.fixedPoint_isFixedPt
  have err : dist d.val (F 0) ≤ 0.255 * dist d.val 0 := by
    simpa only [fixed] using lip d.val d.property 0 hz
  have triangle := dist_triangle d.val (F 0) 0
  rw [dist_zero_right (F 0)] at triangle
  have preserved : |a d.val - a (F 0)| ≤ 0.356 * a (F 0) := by
    linarith [proj d.val (F 0)]
  have pos : 0.0042 < a d.val := by
    linarith [neg_le_abs (a d.val - a (F 0))]
  refine ⟨d.val, ⟨d.property, fixed, pos, preserved⟩, ?_⟩
  rintro u ⟨hu, eq, _⟩
  have hf : Function.IsFixedPt f ⟨u,hu⟩ := Subtype.ext eq
  exact congrArg Subtype.val (c.fixedPoint_unique hf)
