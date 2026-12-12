import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Exact replay from outwardly rounded boxes. The six variables are
reflection classes of ten equally spaced phases. Mirror pairs can also
be replaced by their averages. The hypotheses are interval inclusions,
not axioms about the microscopic operator. -/
noncomputable section
open Real
namespace Replay

def D (p q r s t u : ℝ) := p+2*q+2*r+2*s+2*t+u
def T (p q r s t u : ℝ) :=
  -2*p - (1+√5)*q + (1-√5)*r + (√5-1)*s + (1+√5)*t + 2*u
def A (p q r s t u : ℝ) := T p q r s t u / D p q r s t u

theorem tenPhase (p q r s t u : ℝ) :
    T p q r s t u = -2 * (cos 0*p + cos (π/5)*q + cos (2*π/5)*r +
    cos (3*π/5)*s + cos (4*π/5)*t + cos π*u + cos (6*π/5)*t +
    cos (7*π/5)*s + cos (8*π/5)*r + cos (9*π/5)*q) := by
  have c : cos (2*π/5) = (√5-1)/4 := by
    rw [show 2*π/5=2*(π/5) by ring,cos_two_mul,cos_pi_div_five]
    nlinarith [sq_sqrt (by norm_num : (0:ℝ) ≤ 5)]
  rw [show 6*π/5 = 2*π-4*π/5 by ring,cos_two_pi_sub,
      show 7*π/5 = 2*π-3*π/5 by ring,cos_two_pi_sub,
      show 8*π/5 = 2*π-2*π/5 by ring,cos_two_pi_sub,
      show 9*π/5 = 2*π-π/5 by ring,cos_two_pi_sub,
      show 4*π/5 = π-π/5 by ring, cos_pi_sub,
      show 3*π/5 = π-2*π/5 by ring, cos_pi_sub,
      cos_pi_div_five,c,cos_zero,cos_pi]
  unfold T
  ring

def lower (c l u : ℝ) := if 0 ≤ c then c*l else c*u

theorem piece {a b p : ℝ} (box : a ≤ p ∧ p ≤ b) (ha : 0 ≤ a) (c d : ℝ)
    (hd : c ≤ d) : lower c a b ≤ d*p := by
  apply le_trans _ (mul_le_mul_of_nonneg_right hd (ha.trans box.1))
  unfold lower
  split
  · exact mul_le_mul_of_nonneg_left box.1 (by assumption)
  · exact mul_le_mul_of_nonpos_left box.2 (by linarith)

theorem sqrtBounds : (2236067:ℝ)/1000000 ≤ √5 ∧ √5 ≤ (2236068:ℝ)/1000000 := by
  have x := sq_sqrt (by norm_num : (0:ℝ) ≤ 5)
  constructor <;> nlinarith [sqrt_nonneg (5:ℝ)]

theorem direction {p q r s t u a b c d e f g h i j k l : ℝ}
    (p' : a ≤ p ∧ p ≤ b) (q' : c ≤ q ∧ q ≤ d) (r' : e ≤ r ∧ r ≤ f)
    (s' : g ≤ s ∧ s ≤ h) (t' : i ≤ t ∧ t ≤ j) (u' : k ≤ u ∧ u ≤ l)
    (pos : 0 < a ∧ 0 < c ∧ 0 < e ∧ 0 < g ∧ 0 < i ∧ 0 < k)
    (z w low high : ℝ) (small : low ≤ z*√5) (big : z*√5 ≤ high)
    (margin : 0 <
      lower (-2*z-w) a b + lower (-z-high-2*w) c d +
      lower (z-high-2*w) e f + lower (low-z-2*w) g h +
      lower (z+low-2*w) i j + lower (2*z-w) k l) :
    w < z*A p q r s t u := by
  obtain ⟨pa,pc,pe,pg,pi,pk⟩ := pos
  have den : 0 < D p q r s t u := by unfold D; linarith
  unfold A
  rw [← mul_div_assoc,lt_div_iff₀ den]
  have P := piece p' pa.le (-2*z-w) _ le_rfl
  have Q := piece q' pc.le (-z-high-2*w) (-z-z*√5-2*w) (by linarith)
  have R := piece r' pe.le (z-high-2*w) (z-z*√5-2*w) (by linarith)
  have S := piece s' pg.le (low-z-2*w) (z*√5-z-2*w) (by linarith)
  have U := piece u' pk.le (2*z-w) _ le_rfl
  have W := piece t' pi.le (z+low-2*w) (z+z*√5-2*w) (by linarith)
  unfold T D
  linarith only [P,Q,R,S,U,W,margin]

-- BEGIN GENERATED
theorem heliumP166 (p q r s t u : ℝ)
    (p' : 78016/1000 ≤ p ∧ p ≤ 218419/1000)
    (q' : 57956/1000 ≤ q ∧ q ≤ 138759/1000)
    (r' : 32076/1000 ≤ r ∧ r ≤ 61079/1000)
    (s' : 19717/1000 ≤ s ∧ s ≤ 32800/1000)
    (t' : 15169/1000 ≤ t ∧ t ≤ 23852/1000)
    (u' : 14064/1000 ≤ u ∧ u ≤ 21807/1000)
    : -1281/1000 < A p q r s t u ∧ A p q r s t u < -563/1000 := by
  obtain ⟨lo,hi⟩ := sqrtBounds
  constructor
  · have H := direction p' q' r' s' t' u' (by norm_num)
      (1) (-1281/1000) (2236067/1000000) (2236068/1000000)
      (by linarith only [lo, hi]) (by linarith only [lo, hi]) (by norm_num [lower])
    linarith only [H]
  · have H := direction p' q' r' s' t' u' (by norm_num)
      (-1) (563/1000) (-2236068/1000000) (-2236067/1000000)
      (by linarith only [lo, hi]) (by linarith only [lo, hi]) (by norm_num [lower])
    linarith only [H]

theorem heliumP222 (p q r s t u : ℝ)
    (p' : 22324/1000 ≤ p ∧ p ≤ 43727/1000)
    (q' : 23589/1000 ≤ q ∧ q ≤ 47392/1000)
    (r' : 29372/1000 ≤ r ∧ r ≤ 65575/1000)
    (s' : 45637/1000 ≤ s ∧ s ≤ 132840/1000)
    (t' : 77618/1000 ≤ t ∧ t ≤ 371621/1000)
    (u' : 100578/1000 ≤ u ∧ u ≤ 696581/1000)
    : 301/1000 < A p q r s t u ∧ A p q r s t u < 1505/1000 := by
  obtain ⟨lo,hi⟩ := sqrtBounds
  constructor
  · have H := direction p' q' r' s' t' u' (by norm_num)
      (1) (301/1000) (2236067/1000000) (2236068/1000000)
      (by linarith only [lo, hi]) (by linarith only [lo, hi]) (by norm_num [lower])
    linarith only [H]
  · have H := direction p' q' r' s' t' u' (by norm_num)
      (-1) (-1505/1000) (-2236068/1000000) (-2236067/1000000)
      (by linarith only [lo, hi]) (by linarith only [lo, hi]) (by norm_num [lower])
    linarith only [H]

theorem heliumaux166 (p q r s t u : ℝ)
    (p' : 35400/1000 ≤ p ∧ p ≤ 110603/1000)
    (q' : 25642/1000 ≤ q ∧ q ≤ 68245/1000)
    (r' : 13319/1000 ≤ r ∧ r ≤ 27802/1000)
    (s' : 7516/1000 ≤ s ∧ s ≤ 13619/1000)
    (t' : 5396/1000 ≤ t ∧ t ≤ 9199/1000)
    (u' : 4873/1000 ≤ u ∧ u ≤ 8176/1000)
    : -1388/1000 < A p q r s t u ∧ A p q r s t u < -637/1000 := by
  obtain ⟨lo,hi⟩ := sqrtBounds
  constructor
  · have H := direction p' q' r' s' t' u' (by norm_num)
      (1) (-1388/1000) (2236067/1000000) (2236068/1000000)
      (by linarith only [lo, hi]) (by linarith only [lo, hi]) (by norm_num [lower])
    linarith only [H]
  · have H := direction p' q' r' s' t' u' (by norm_num)
      (-1) (637/1000) (-2236068/1000000) (-2236067/1000000)
      (by linarith only [lo, hi]) (by linarith only [lo, hi]) (by norm_num [lower])
    linarith only [H]

theorem heliumaux222 (p q r s t u : ℝ)
    (p' : 10137/1000 ≤ p ∧ p ≤ 22140/1000)
    (q' : 10462/1000 ≤ q ∧ q ≤ 23285/1000)
    (r' : 12202/1000 ≤ r ∧ r ≤ 29845/1000)
    (s' : 17373/1000 ≤ s ∧ s ≤ 55176/1000)
    (t' : 27625/1000 ≤ t ∧ t ≤ 143228/1000)
    (u' : 34910/1000 ≤ u ∧ u ≤ 260913/1000)
    : 94/1000 < A p q r s t u ∧ A p q r s t u < 1472/1000 := by
  obtain ⟨lo,hi⟩ := sqrtBounds
  constructor
  · have H := direction p' q' r' s' t' u' (by norm_num)
      (1) (94/1000) (2236067/1000000) (2236068/1000000)
      (by linarith only [lo, hi]) (by linarith only [lo, hi]) (by norm_num [lower])
    linarith only [H]
  · have H := direction p' q' r' s' t' u' (by norm_num)
      (-1) (-1472/1000) (-2236068/1000000) (-2236067/1000000)
      (by linarith only [lo, hi]) (by linarith only [lo, hi]) (by norm_num [lower])
    linarith only [H]

theorem pairP165 (p q r s t u : ℝ)
    (p' : 87226/1000 ≤ p ∧ p ≤ 118029/1000)
    (q' : 64369/1000 ≤ q ∧ q ≤ 83432/1000)
    (r' : 35132/1000 ≤ r ∧ r ≤ 42675/1000)
    (s' : 21249/1000 ≤ s ∧ s ≤ 24812/1000)
    (t' : 16140/1000 ≤ t ∧ t ≤ 18523/1000)
    (u' : 14899/1000 ≤ u ∧ u ≤ 17002/1000)
    : -993/1000 < A p q r s t u ∧ A p q r s t u < -766/1000 := by
  obtain ⟨lo,hi⟩ := sqrtBounds
  constructor
  · have H := direction p' q' r' s' t' u' (by norm_num)
      (1) (-993/1000) (2236067/1000000) (2236068/1000000)
      (by linarith only [lo, hi]) (by linarith only [lo, hi]) (by norm_num [lower])
    linarith only [H]
  · have H := direction p' q' r' s' t' u' (by norm_num)
      (-1) (766/1000) (-2236068/1000000) (-2236067/1000000)
      (by linarith only [lo, hi]) (by linarith only [lo, hi]) (by norm_num [lower])
    linarith only [H]

theorem pairP222 (p q r s t u : ℝ)
    (p' : 26608/1000 ≤ p ∧ p ≤ 32331/1000)
    (q' : 28680/1000 ≤ q ∧ q ≤ 35143/1000)
    (r' : 37988/1000 ≤ r ∧ r ≤ 48231/1000)
    (s' : 66393/1000 ≤ s ∧ s ≤ 92396/1000)
    (t' : 135943/1000 ≤ t ∧ t ≤ 224346/1000)
    (u' : 198437/1000 ≤ u ∧ u ≤ 371640/1000)
    : 833/1000 < A p q r s t u ∧ A p q r s t u < 1222/1000 := by
  obtain ⟨lo,hi⟩ := sqrtBounds
  constructor
  · have H := direction p' q' r' s' t' u' (by norm_num)
      (1) (833/1000) (2236067/1000000) (2236068/1000000)
      (by linarith only [lo, hi]) (by linarith only [lo, hi]) (by norm_num [lower])
    linarith only [H]
  · have H := direction p' q' r' s' t' u' (by norm_num)
      (-1) (-1222/1000) (-2236068/1000000) (-2236067/1000000)
      (by linarith only [lo, hi]) (by linarith only [lo, hi]) (by norm_num [lower])
    linarith only [H]

theorem pairaux165 (p q r s t u : ℝ)
    (p' : 41043/1000 ≤ p ∧ p ≤ 56566/1000)
    (q' : 29512/1000 ≤ q ∧ q ≤ 38995/1000)
    (r' : 15076/1000 ≤ r ∧ r ≤ 18659/1000)
    (s' : 8410/1000 ≤ s ∧ s ≤ 9981/1000)
    (t' : 5979/1000 ≤ t ∧ t ≤ 6968/1000)
    (u' : 5379/1000 ≤ u ∧ u ≤ 6236/1000)
    : -1095/1000 < A p q r s t u ∧ A p q r s t u < -862/1000 := by
  obtain ⟨lo,hi⟩ := sqrtBounds
  constructor
  · have H := direction p' q' r' s' t' u' (by norm_num)
      (1) (-1095/1000) (2236067/1000000) (2236068/1000000)
      (by linarith only [lo, hi]) (by linarith only [lo, hi]) (by norm_num [lower])
    linarith only [H]
  · have H := direction p' q' r' s' t' u' (by norm_num)
      (-1) (862/1000) (-2236068/1000000) (-2236067/1000000)
      (by linarith only [lo, hi]) (by linarith only [lo, hi]) (by norm_num [lower])
    linarith only [H]

theorem pairaux222 (p q r s t u : ℝ)
    (p' : 12506/1000 ≤ p ∧ p ≤ 15509/1000)
    (q' : 13146/1000 ≤ q ∧ q ≤ 16429/1000)
    (r' : 16303/1000 ≤ r ∧ r ≤ 21086/1000)
    (s' : 26291/1000 ≤ s ∧ s ≤ 37154/1000)
    (t' : 50377/1000 ≤ t ∧ t ≤ 84380/1000)
    (u' : 71569/1000 ≤ u ∧ u ≤ 136372/1000)
    : 716/1000 < A p q r s t u ∧ A p q r s t u < 1145/1000 := by
  obtain ⟨lo,hi⟩ := sqrtBounds
  constructor
  · have H := direction p' q' r' s' t' u' (by norm_num)
      (1) (716/1000) (2236067/1000000) (2236068/1000000)
      (by linarith only [lo, hi]) (by linarith only [lo, hi]) (by norm_num [lower])
    linarith only [H]
  · have H := direction p' q' r' s' t' u' (by norm_num)
      (-1) (-1145/1000) (-2236068/1000000) (-2236067/1000000)
      (by linarith only [lo, hi]) (by linarith only [lo, hi]) (by norm_num [lower])
    linarith only [H]

theorem freeP165 (p q r s t u : ℝ)
    (p' : 14641/1000 ≤ p ∧ p ≤ 14645/1000)
    (q' : 13877/1000 ≤ q ∧ q ≤ 13881/1000)
    (r' : 12249/1000 ≤ r ∧ r ≤ 12252/1000)
    (s' : 10800/1000 ≤ s ∧ s ≤ 10803/1000)
    (t' : 9961/1000 ≤ t ∧ t ≤ 9964/1000)
    (u' : 9704/1000 ≤ u ∧ u ≤ 9707/1000)
    : -208/1000 < A p q r s t u ∧ A p q r s t u < -204/1000 := by
  obtain ⟨lo,hi⟩ := sqrtBounds
  constructor
  · have H := direction p' q' r' s' t' u' (by norm_num)
      (1) (-208/1000) (2236067/1000000) (2236068/1000000)
      (by linarith only [lo, hi]) (by linarith only [lo, hi]) (by norm_num [lower])
    linarith only [H]
  · have H := direction p' q' r' s' t' u' (by norm_num)
      (-1) (204/1000) (-2236068/1000000) (-2236067/1000000)
      (by linarith only [lo, hi]) (by linarith only [lo, hi]) (by norm_num [lower])
    linarith only [H]

theorem freeP190 (p q r s t u : ℝ)
    (p' : 12344/1000 ≤ p ∧ p ≤ 12347/1000)
    (q' : 12505/1000 ≤ q ∧ q ≤ 12508/1000)
    (r' : 13136/1000 ≤ r ∧ r ≤ 13140/1000)
    (s' : 14421/1000 ≤ s ∧ s ≤ 14425/1000)
    (t' : 16005/1000 ≤ t ∧ t ≤ 16008/1000)
    (u' : 16778/1000 ≤ u ∧ u ≤ 16782/1000)
    : 153/1000 < A p q r s t u ∧ A p q r s t u < 156/1000 := by
  obtain ⟨lo,hi⟩ := sqrtBounds
  constructor
  · have H := direction p' q' r' s' t' u' (by norm_num)
      (1) (153/1000) (2236067/1000000) (2236068/1000000)
      (by linarith only [lo, hi]) (by linarith only [lo, hi]) (by norm_num [lower])
    linarith only [H]
  · have H := direction p' q' r' s' t' u' (by norm_num)
      (-1) (-156/1000) (-2236068/1000000) (-2236067/1000000)
      (by linarith only [lo, hi]) (by linarith only [lo, hi]) (by norm_num [lower])
    linarith only [H]

end Replay
