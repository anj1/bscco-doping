import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Reduction of a finite reflection-complete junction at second order.
The two real tunnel amplitudes are common to both probes. The normal
kernel may have either sign. The mode index can also include a component
of a complex transition, with real inner products taken componentwise. -/
noncomputable section
open Finset
namespace Junction

structure Mode where
  u : ℝ
  v : ℝ
  f : ℝ
  h : ℝ
  normal : ℝ
  anomalous : ℝ

/-- A tip mode and its reflection. The filtered path changes sign. -/
def normalPole (m : Mode) (a b : ℝ) :=
  m.normal * ((a*m.u + b*m.f)^2 + (a*m.u - b*m.f)^2) / 2

/-- The d-wave anomalous propagator also changes sign on reflection. -/
def pairPole (m : Mode) (a b : ℝ) :=
  m.anomalous * ((a*m.u+b*m.f)*(a*m.v+b*m.h) -
    (a*m.u-b*m.f)*(a*m.v-b*m.h)) / 2

structure Response where
  D : ℝ
  F : ℝ
  J : ℝ

def conductance (r : Response) (a b : ℝ) := a^2*r.D+b^2*r.F

def pair (r : Response) (a b : ℝ) := a*b*r.J

variable {ι : Type} (s : Finset ι) (m : ι → Mode)

def compress : Response :=
  ⟨∑ i ∈ s, (m i).normal*(m i).u^2,
   ∑ i ∈ s, (m i).normal*(m i).f^2,
   ∑ i ∈ s, (m i).anomalous*((m i).u*(m i).h+(m i).f*(m i).v)⟩

theorem normalReduction (a b : ℝ) :
    ∑ i ∈ s, normalPole (m i) a b = conductance (compress s m) a b := by
  unfold conductance compress
  simp only [mul_sum, ← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  unfold normalPole
  ring

theorem pairReduction (a b : ℝ) :
    ∑ i ∈ s, pairPole (m i) a b = pair (compress s m) a b := by
  unfold pair compress
  simp only [mul_sum]
  apply sum_congr rfl
  intro i _
  unfold pairPole
  ring

theorem normalBlind (a b : ℝ) :
    ∑ i ∈ s, normalPole (m i) a (-b) = ∑ i ∈ s, normalPole (m i) a b := by
  rw [normalReduction, normalReduction]
  unfold conductance
  ring

theorem pairOdd (a b : ℝ) :
    ∑ i ∈ s, pairPole (m i) a (-b) = -(∑ i ∈ s, pairPole (m i) a b) := by
  rw [pairReduction, pairReduction]
  unfold pair
  ring

/-- Path amplitudes on the exposed and deeper layers. -/
structure Path where
  top : ℝ
  back : ℝ

def even (p : Path) := p.top + p.back
def odd (p : Path) := p.top - p.back
def depth (p : Path) := p.top^2 - p.back^2

def signal (p q : Path) (j k : ℝ) :=
  (even p * even q * j + odd p * odd q * k)^2

theorem interference (p q : Path) (j k : ℝ) :
    signal p q j k = (even p)^2*(even q)^2*j^2 +
      (odd p)^2*(odd q)^2*k^2 + 2*depth p*depth q*j*k := by
  unfold signal even odd depth
  ring

theorem depthPower (p : Path) : (depth p)^2 = (even p)^2*(odd p)^2 := by
  unfold even odd depth
  ring

def samePowers (p q : Path) := (even p)^2 = (even q)^2 ∧ (odd p)^2 = (odd q)^2

theorem swapInvisible (p : Path) : samePowers p ⟨p.back, p.top⟩ := by
  unfold samePowers even odd
  constructor <;> ring

theorem swapDifference (p q : Path) (j k : ℝ) :
    signal p q j k - signal p ⟨q.back,q.top⟩ j k = 4*depth p*depth q*j*k := by
  unfold signal even odd depth
  ring

/-- The four powers from a normal response and one relative sign suffice.
This includes zero interference and either common choice of dominant layer. -/
theorem resolved (p q p' q' : Path) (hp : samePowers p p') (hq : samePowers q q')
    (hs : 0 ≤ depth p*depth q*(depth p'*depth q')) (j k : ℝ) :
    signal p q j k = signal p' q' j k := by
  have power : (depth p * depth q)^2 = (depth p' * depth q')^2 := by
    rw [mul_pow, mul_pow, depthPower p, depthPower q, depthPower p', depthPower q',
        hp.1, hp.2, hq.1, hq.2]
  have h : depth p * depth q = depth p' * depth q' := by
    rcases sq_eq_sq_iff_eq_or_eq_neg.mp power with e | e
    · exact e
    · rw [e, neg_mul] at hs
      nlinarith [sq_nonneg (depth p' * depth q')]
  rw [interference, interference, hp.1, hp.2, hq.1, hq.2]
  rw [mul_assoc (2 : ℝ) (depth p), h, ← mul_assoc]

theorem topLayer (p q p' q' : Path) (hp : samePowers p p') (hq : samePowers q q')
    (a : p.back^2 ≤ p.top^2) (b : q.back^2 ≤ q.top^2)
    (c : p'.back^2 ≤ p'.top^2) (d : q'.back^2 ≤ q'.top^2) (j k : ℝ) :
    signal p q j k = signal p' q' j k :=
  resolved p q p' q' hp hq (mul_nonneg
    (mul_nonneg (sub_nonneg.mpr a) (sub_nonneg.mpr b))
    (mul_nonneg (sub_nonneg.mpr c) (sub_nonneg.mpr d))) j k

/-- Reversing a known real mixing of the parity channels measures the
missing cross term using only a normal intensity. -/
theorem mixer (p : Path) (c s : ℝ) :
    (c*even p+s*odd p)^2 - (c*even p-s*odd p)^2 = 4*c*s*depth p := by
  unfold even odd depth
  ring

/-- One step in a tridiagonal evanescent mode. The input inequality
follows from the triangle inequality for hopping bounded by one and
detuning at least 5/2. No assumption on the hopping signs is needed. -/
theorem decayStep (a b c : ℝ) (h : 5*|b| ≤ 2*|a| + 2*|c|)
    (hc : 2*|c| ≤ |b|) : 2*|b| ≤ |a| := by linarith

theorem evanescent (v : ℕ → ℝ) (n : ℕ)
    (boundary : 2*|v (n+1)| ≤ |v n|)
    (barrier : ∀ i < n, 5*|v (i+1)| ≤ 2*|v i| + 2*|v (i+2)|) :
    2^n*|v n| ≤ |v 0| := by
  induction n with
  | zero => simp
  | succ n ih =>
    have step := decayStep _ _ _ (barrier n (by omega)) boundary
    have prev := ih step (fun i hi => barrier i (by omega))
    rw [pow_succ, mul_assoc]
    exact (mul_le_mul_of_nonneg_left step (by positivity)).trans prev

theorem evanescentDominates (v : ℕ → ℝ) (n : ℕ)
    (boundary : 2*|v (n+1)| ≤ |v n|)
    (barrier : ∀ i < n, 5*|v (i+1)| ≤ 2*|v i| + 2*|v (i+2)|) :
    (v n)^2 ≤ (v 0)^2 := by
  have h : (1 : ℝ) ≤ 2^n := one_le_pow₀ (by norm_num)
  have k := evanescent v n boundary barrier
  rw [sq_le_sq]
  exact (le_mul_of_one_le_left (abs_nonneg _) h).trans k

/-- Signed moments of the two allowed maps. Any fixed positive denominator
and estimator weights have already been absorbed into w. -/
def moment (w u v : ι → ℝ) := ∑ i ∈ s, w i*(u i+v i)^2

def diagonal (w u v : ι → ℝ) := ∑ i ∈ s, w i*((u i)^2+(v i)^2)

def cross (w u v : ι → ℝ) := ∑ i ∈ s, w i*(2*u i*v i)

theorem split (w u v : ι → ℝ) :
    moment s w u v = diagonal s w u v + cross s w u v ∧
    moment s w u (-v) = diagonal s w u v - cross s w u v := by
  unfold moment diagonal cross
  rw [← sum_add_distrib, ← sum_sub_distrib]
  constructor <;> apply sum_congr rfl <;> intro i hi
  · ring
  · simp only [Pi.neg_apply]
    ring

theorem identifiable (w u v : ι → ℝ) :
    0 < moment s w u v * moment s w u (-v) ↔
      |cross s w u v| < |diagonal s w u v| := by
  rw [(split s w u v).1, (split s w u v).2, ← sq_lt_sq]
  constructor <;> intro h <;> nlinarith

/-- The correction lives in the span of Y. Any verified right solve
produces an exact reference null, independently of how the seed arose. -/
theorem annihilate {V W : Type} [AddCommGroup V] [AddCommGroup W]
    (M : V →+ W) (Y : W → V) (seed : V) (z : W) (h : M (Y z) = M seed) :
    M (seed - Y z) = 0 := by rw [map_sub, h, sub_self]

theorem referenceEquality (j k g : ℝ) (hk : k = 0) :
    ((j+k)/g)^2 = ((j-k)/g)^2 := by simp [hk]

/-- A linear reduced theory can predict the new pair amplitudes from a
reference for all contacts exactly when the reference kernel is included
in the new kernel. The reverse implication holds without finite dimension. -/
theorem factorCriterion {V W U : Type} [AddCommGroup V] [AddCommGroup W]
    [AddCommGroup U] (M : V →+ W) (N : V →+ U) :
    (∀ a b : V, M a = M b → N a = N b) ↔ (∀ v : V, M v = 0 → N v = 0) := by
  constructor
  · intro h v hv
    simpa using h v 0 (by simpa using hv)
  · intro h a b hab
    have z : M (a-b) = 0 := by rw [map_sub,hab,sub_self]
    exact sub_eq_zero.mp (by simpa only [map_sub] using h (a-b) z)

/-- One corrected trace can be tested for a prescribed error without
inverting every component of the microscopic response. -/
theorem quadratureError (X Y a b e : ℝ) (h : |X-Y| ≤ e)
    (ha : |Y-a| ≤ b) : |X-a| ≤ e+b := by
  rw [show X-a = X-Y+(Y-a) by ring]
  exact (abs_add_le _ _).trans (add_le_add h ha)

end Junction
