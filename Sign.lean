import Mathlib.Tactic.FieldSimp
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

noncomputable section
open Finset Real

-- x = -cos Φ on the positive half of a paired quadrature
def logPair (p m r d k b x : ℝ) :=
  -(p + d*x - m)^2 * b + 2*b*k*(p-r)*d*x

theorem oddPart (p m r d k b x : ℝ) :
    logPair p m r d k b x - logPair p m r d k b (-x) =
    4*b*d*(m-p+k*(p-r))*x := by
  unfold logPair
  ring

theorem sameReference (r m d k b x : ℝ) :
    logPair r m r d k b x = logPair r m r d 0 b x := by
  unfold logPair
  ring

theorem sameUniform (p m r k b x : ℝ) :
    logPair p m r 0 k b x = logPair p m r 0 0 b x := by
  unfold logPair
  ring

-- h = +1 or -1 selects the claimed sign. err is an additive error in the log.
theorem signedMoment {ι : Type} (s : Finset ι) (x w : ι → ℝ)
    (p m r d k b h : ℝ) (err : ι → ℝ → ℝ)
    (hne : s.Nonempty) (hx : ∀ i ∈ s, 0 < x i) (hw : ∀ i ∈ s, 0 < w i)
    (hs : h = 1 ∨ h = -1)
    (margin : ∀ i ∈ s, |err i (x i) - err i (-x i)| <
       h * (4*b*d*(m-p+k*(p-r))*x i)) :
    0 < ∑ i ∈ s, w i * x i * (h *
      (exp (logPair p m r d k b (x i) + err i (x i)) -
       exp (logPair p m r d k b (-x i) + err i (-x i)))) := by
  apply Finset.sum_pos _ hne
  intro i hi
  apply mul_pos (mul_pos (hw i hi) (hx i hi))
  have H := abs_lt.mp (margin i hi)
  rw [← oddPart] at H
  rcases hs with he|he
  · subst h
    rw [one_mul, sub_pos, Real.exp_lt_exp]
    linarith
  · subst h
    rw [neg_one_mul, neg_sub, sub_pos, Real.exp_lt_exp]
    linarith

theorem endpoints (d b : ℝ) (hd : d < 0) (hb : 0 < b) :
    4*b*d*(0.15-0.12+0*(0.12-0.17)) < 0 ∧
    0 < 4*b*d*(0.15-0.21+0*(0.21-0.17)) ∧
    0 < 4*b*d*(0.15-0.12+1*(0.12-0.17)) ∧
    0 < 4*b*d*(0.15-0.21+1*(0.21-0.17)) := by
  have H := mul_neg_of_pos_of_neg hb hd
  constructor
  · linarith
  constructor
  · linarith
  constructor <;> linarith

-- The mean of a single Fourier mode can be recovered from three local charges.
-- Left and right are p + u*c +/- v*s, where u = d*x, c = cos Q.
def localMean (l y r c : ℝ) := (l + r - 2*c*y) / (2*(1-c))

theorem threeSites (p u v c s : ℝ) (hc : c ≠ 1) :
    localMean (p+u*c+v*s) (p+u) (p+u*c-v*s) c = p := by
  unfold localMean
  apply (div_eq_iff (show (2:ℝ)*(1-c) ≠ 0 from
    mul_ne_zero (by norm_num) (sub_ne_zero.mpr (Ne.symm hc)))).mpr
  ring

-- A second voltage cancels the unknown Josephson numerator exactly.
theorem voltageControl (j g₁ g₂ : ℝ) (hg₁ : g₁ ≠ 0) (hg₂ : g₂ ≠ 0) :
    (j / g₁)^2 * g₁^2 = (j / g₂)^2 * g₂^2 := by
  rw [← mul_pow, ← mul_pow, div_mul_cancel₀ _ hg₁, div_mul_cancel₀ _ hg₂]

-- A structural term and an independent charge susceptibility are collinear
-- at a single structural forcing, for any doping-dependent offset t.
theorem aliasing (d response direct t : ℝ) :
    d * (response + t) + (direct - d*t) = d * response + direct := by ring

-- The coefficients use the order Cu^4, Cu^3 O, ..., O^4.
theorem mixtureExclusion (a b c d e u v : ℝ)
    (ha : a < 0) (hb : b < 0) (hc : c < 0) (hd : d < 0) (he : e < 0)
    (hu : 0 ≤ u) (hv : 0 ≤ v) (hn : 0 < u ∨ 0 < v) :
    a*u^4 + b*u^3*v + c*u^2*v^2 + d*u*v^3 + e*v^4 < 0 := by
  have nonpos (x y : ℝ) (hx : x < 0) (hy : 0 ≤ y) : x*y ≤ 0 :=
    mul_nonpos_of_nonpos_of_nonneg hx.le hy
  have h1 := nonpos b (u^3*v) hb (by positivity)
  have h2 := nonpos c (u^2*v^2) hc (by positivity)
  have h3 := nonpos d (u*v^3) hd (by positivity)
  rcases hn with h|h
  · have h4 := mul_neg_of_neg_of_pos ha (show 0 < u^4 by positivity)
    have h5 := nonpos e (v^4) he (by positivity)
    linarith
  · have h4 := mul_neg_of_neg_of_pos he (show 0 < v^4 by positivity)
    have h5 := nonpos a (u^4) ha (by positivity)
    linarith

theorem ratioOrdering (a b c d : ℝ) (ha : 0 < a) (hb : 0 < b)
    (hc : a < c) (hd : b < d) : a / d < c / b := by
  apply (div_lt_div_iff₀ (hb.trans hd) hb).mpr
  exact (mul_lt_mul_of_pos_right hc hb).trans (mul_lt_mul_of_pos_left hd (ha.trans hc))

-- Algebra of the two spectral-projector sectors of the tip kernel.
theorem tipKernel (a b t V W : ℝ) (ha : 0 < a) (hb : 0 < b) (ht : 0 < t) :
    ((V-W)/2 * (1/(a+t)+1/(b+t))/(a+b) - (V+W)/2/((a+t)*(b+t))) =
    (t*(V-W)/(a+b)-W)/((a+t)*(b+t)) := by
  have hab : a+b ≠ 0 := by positivity
  have hat : a+t ≠ 0 := by positivity
  have hbt : b+t ≠ 0 := by positivity
  field_simp
  ring

-- If a lower bound holds at every box corner after subtracting a common
-- nonnegative multiple of the reference constraint, it holds for every mixture.
theorem transfer {ι : Type} (s : Finset ι) (w a ref : ι → ℝ)
    (m c b : ℝ) (hm : 0 ≤ m) (hw : ∀ i ∈ s, 0 ≤ w i)
    (unit : ∑ i ∈ s, w i = 1)
    (corner : ∀ i ∈ s, b ≤ a i - m*(ref i-c))
    (observed : c ≤ ∑ i ∈ s, w i * ref i) :
    b ≤ ∑ i ∈ s, w i * a i := by
  have h : ∑ i ∈ s, w i*b ≤ ∑ i ∈ s, (w i*a i - (m*(w i*ref i) - w i*(m*c))) := by
    apply Finset.sum_le_sum
    intro i hi
    have t := mul_le_mul_of_nonneg_left (corner i hi) (hw i hi)
    linarith
  rw [← Finset.sum_mul, unit, one_mul, Finset.sum_sub_distrib,
      Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.sum_mul, unit, one_mul] at h
  linarith [mul_le_mul_of_nonneg_left observed hm]

-- A positive denominator turns an endpoint comparison into an affine bound.
theorem affineRatio (n₀ n₁ d₀ d₁ t b : ℝ) (h₀ : 0 < d₀) (h₁ : 0 < d₁)
    (ht : 0 ≤ t) (hu : t ≤ 1) (lo : b ≤ n₀/d₀) (hi : b ≤ n₁/d₁) :
    b ≤ ((1-t)*n₀+t*n₁)/((1-t)*d₀+t*d₁) := by
  have ht' : 0 ≤ 1-t := by linarith
  have pos : 0 < (1-t)*d₀+t*d₁ := by
    rcases ht.eq_or_lt with h|h
    · rw [← h]
      simpa
    · exact add_pos_of_nonneg_of_pos (mul_nonneg ht' h₀.le) (mul_pos h h₁)
  apply (le_div_iff₀ pos).mpr
  linarith [mul_le_mul_of_nonneg_left ((le_div_iff₀ h₀).mp lo) ht',
    mul_le_mul_of_nonneg_left ((le_div_iff₀ h₁).mp hi) ht]

theorem projectedWeights (p : ℝ) (h : 0 < p) :
    (2*p/(1+p)) * ((1+p)/2) = p ∧
    (2*p/(1+p)) * ((1-p)/2) + (1-2*p/(1+p))*((1-p)/2) = (1-p)/2 := by
  constructor
  · field_simp
  · ring

-- Arbitrary sitewise relative errors. The strict budget with t = 0 protects
-- the sign and with t = 0.05 protects an operational effect size.
theorem harmonicMargin {ι : Type} (s : Finset ι) (x p obs : ι → ℝ)
    (eps t : ℝ) (mean : 0 < ∑ i ∈ s, obs i)
    (relative : ∀ i ∈ s, |obs i - p i| ≤ eps * p i)
    (budget : eps * ∑ i ∈ s, |2*x i - t| * p i <
      ∑ i ∈ s, (2*x i - t)*p i) :
    t < 2 * (∑ i ∈ s, x i * obs i) / (∑ i ∈ s, obs i) := by
  have h : ∑ i ∈ s, ((2*x i - t) * p i - eps*(|2*x i - t| * p i)) ≤
      ∑ i ∈ s, (2*(x i*obs i) - t*obs i) := by
    apply Finset.sum_le_sum
    intro i hi
    have r := mul_le_mul_of_nonneg_left (relative i hi) (abs_nonneg (2*x i-t))
    rw [← abs_mul] at r
    linarith [neg_le_abs ((2*x i-t)*(obs i-p i))]
  rw [Finset.sum_sub_distrib, ← Finset.mul_sum, Finset.sum_sub_distrib,
    ← Finset.mul_sum, ← Finset.mul_sum] at h
  apply (lt_div_iff₀ mean).mpr
  linarith
