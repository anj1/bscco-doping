import Mathlib.Analysis.Calculus.LocalExtr.Basic
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FunProp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Positivity

/-! Characterization of shared passive pickup for two independent maps.
The proof uses a smooth perturbation of a balanced response. At any
two-site or three-site balance, the product of the two signed moments
has a local minimum if reversal is impossible. Its first variation then
forces the second response to be balanced too. -/
noncomputable section
open Finset Filter Topology
namespace Shared

variable {I : Type} [Fintype I] [DecidableEq I]

def moment (sign t : I → ℝ) := ∑ i, sign i * (t i)^2

def mapped (a b t : I → ℝ) := fun i => t i / (a i + b i * t i)

def noOpposite (sign a b : I → ℝ) (L : ℝ) : Prop :=
  ∀ t : I → ℝ, (∀ i, 0 < t i ∧ t i < L) →
    0 ≤ moment sign t * moment sign (mapped a b t)

theorem aligned (sign a b t : I → ℝ) (L : ℝ) (k : I)
    (robust : noOpposite sign a b L) (small : ∀ i, 0 ≤ t i ∧ t i < L)
    (den : ∀ i, 0 < a i + b i * t i) (mass : 0 < t k)
    (active : sign k ≠ 0) (balanced : moment sign t = 0) :
    moment sign (mapped a b t) = 0 := by
  let d := fun i => if i=k then (1 : ℝ) else 0
  let v := fun z : ℝ => fun i => t i + d i*z + z^2
  have v0 : v 0 = t := by ext i; simp [v]
  have dv (i : I) : HasDerivAt (fun z => v z i) (d i) 0 := by
    have u := ((hasDerivAt_const (0:ℝ) (t i)).fun_add
      ((hasDerivAt_id' (0:ℝ)).const_mul (d i))).fun_add ((hasDerivAt_id' (0:ℝ)).fun_pow 2)
    simpa [v] using u
  let F := fun z => moment sign (v z)
  let G := fun z => moment sign (mapped a b (v z))
  have f0 : F 0 = 0 := by simp [F,v0,balanced]
  have top : ∀ᶠ z in 𝓝 (0:ℝ), ∀ i, v z i < L := by
    apply eventually_all.mpr
    intro i
    exact ((dv i).continuousAt.eventually (gt_mem_nhds (by simpa [v0] using (small i).2)))
  have mk : ∀ᶠ z in 𝓝 (0:ℝ), 0 < v z k :=
    (dv k).continuousAt.eventually (lt_mem_nhds (by simpa [v0] using mass))
  have minimum : IsLocalMin (fun z => F z * G z) 0 := by
    filter_upwards [top,mk] with z hz hz'
    change F 0 * G 0 ≤ F z * G z
    by_cases h : z=0
    · rw [h]
    rw [f0,zero_mul]
    apply robust
    intro i
    refine ⟨?_,hz i⟩
    by_cases ik : i=k
    · exact ik.symm ▸ hz'
    simp only [v,d,ite_eq_right ik,zero_mul,add_zero]
    exact add_pos_of_nonneg_of_pos (small i).1 (sq_pos_of_ne_zero h)
  have df : HasDerivAt F (sign k*(2*t k)) 0 := by
    have each (i : I) (_ : i ∈ (univ : Finset I)) := (((dv i).fun_pow 2).const_mul (sign i))
    have derivSum := HasDerivAt.fun_sum (u:=univ) each
    convert derivSum using 1
    all_goals simp [d,v0,F,moment]
  have dg : DifferentiableAt ℝ G 0 := by
    unfold G moment mapped
    apply DifferentiableAt.fun_sum
    intro i _
    have sm : DifferentiableAt ℝ (fun z => v z i) 0 := (dv i).differentiableAt
    have nz : a i + b i * v 0 i ≠ 0 := by rw [v0]; exact (den i).ne'
    exact ((sm.div (by fun_prop) nz).pow 2).const_mul _
  have h := minimum.hasDerivAt_eq_zero (df.mul dg.hasDerivAt)
  rw [f0,zero_mul,add_zero] at h
  have e : G 0 = 0 := (mul_eq_zero.mp h).resolve_left (mul_ne_zero active (by positivity))
  simpa only [G,v0] using e

omit [DecidableEq I] in
theorem support (s : Finset I) (sign t : I → ℝ)
    (h : ∀ i, i ∉ s → t i = 0) :
    moment sign t = ∑ i ∈ s, sign i * t i ^ 2 := by
  symm
  apply sum_subset (subset_univ s)
  intro i _ hi
  simp [h i hi]

theorem pair (sign a b : I → ℝ) (L u : ℝ) (i j : I)
    (hi : sign i = 1) (hj : sign j = -1)
    (hu : 0 < u) (hu' : u < L)
    (robust : noOpposite sign a b L)
    (den : ∀ k, ∀ x : ℝ, 0 ≤ x → x < L → 0 < a k + b k * x) :
    a i + b i*u = a j + b j*u := by
  have hne : i ≠ j := by intro eq; rw [eq, hj] at hi; norm_num at hi
  let s : Finset I := {i,j}
  let t : I → ℝ := fun k => if k ∈ s then u else 0
  have sm (k : I) : 0 ≤ t k ∧ t k < L := by
    dsimp [t]
    split <;> constructor <;> linarith
  have zero (k : I) (h : k ∉ s) : t k = 0 := by simp [t,h]
  have m : moment sign t = 0 := by
    rw [support _ _ _ zero]
    simp [t,s,hne,hi,hj]
  have h := aligned sign a b t L i robust sm (fun k => den k _ (sm k).1 (sm k).2)
    (by simpa [t,s] using hu) (by simp [hi]) m
  have vanish (k : I) (hk : k ∉ s) : mapped a b t k = 0 := by simp [mapped,zero k hk]
  rw [support _ _ _ vanish] at h
  simp [mapped,t,s,hne,hi,hj] at h
  have di := den i u hu.le hu'
  have dj := den j u hu.le hu'
  have e : (u/(a i+b i*u))^2 = (u/(a j+b j*u))^2 := by linarith
  have eq : u/(a i+b i*u) = u/(a j+b j*u) :=
    (sq_eq_sq₀ (by positivity) (by positivity)).mp e
  exact (mul_left_cancel₀ hu.ne' ((div_eq_div_iff di.ne' dj.ne').mp eq)).symm

theorem identical (sign a b : I → ℝ) (L : ℝ) (i j : I)
    (hi : sign i = 1) (hj : sign j = -1) (hL : 0 < L)
    (robust : noOpposite sign a b L)
    (den : ∀ k, ∀ x : ℝ, 0 ≤ x → x < L → 0 < a k + b k * x) :
    a i = a j ∧ b i = b j := by
  have h := pair sign a b L (L/2) i j hi hj (by linarith) (by linarith) robust den
  have k := pair sign a b L (L/3) i j hi hj (by linarith) (by linarith) robust den
  constructor
  · linarith
  · apply mul_right_cancel₀ hL.ne'
    linarith

-- Three active coordinates with the Pythagorean triple 3,4,5 rule out
-- even a common nonzero offset of the transformed denominators.
theorem tripleAlgebra (A B u : ℝ) (hu : 0 < u)
    (h3 : 0 < A + B*(3*u)) (h4 : 0 < A + B*(4*u)) (h5 : 0 < A + B*(5*u))
    (eq : (3*u/(A+B*(3*u)))^2+(4*u/(A+B*(4*u)))^2=(5*u/(A+B*(5*u)))^2) :
    B=0 := by
  have p : (3*u/(A+B*(5*u)))^2 + (4*u/(A+B*(5*u)))^2 =
      (5*u/(A+B*(5*u)))^2 := by ring
  rcases lt_trichotomy B 0 with neg | eq' | pos
  · have lt : A+B*(5*u) < A+B*(4*u) := by nlinarith
    have lt' : A+B*(5*u) < A+B*(3*u) := by nlinarith
    have h : (3*u/(A+B*(3*u)))^2 < (3*u/(A+B*(5*u)))^2 := by gcongr
    have h' : (4*u/(A+B*(4*u)))^2 < (4*u/(A+B*(5*u)))^2 := by gcongr
    linarith
  · exact eq'
  · have lt : A+B*(4*u) < A+B*(5*u) := by nlinarith
    have lt' : A+B*(3*u) < A+B*(5*u) := by nlinarith
    have h : (3*u/(A+B*(5*u)))^2 < (3*u/(A+B*(3*u)))^2 := by gcongr
    have h' : (4*u/(A+B*(5*u)))^2 < (4*u/(A+B*(4*u)))^2 := by gcongr
    linarith


theorem classify (sign a b : I → ℝ) (L : ℝ) (i j k : I)
    (hi : sign i = 1) (hj : sign j = 1) (hk : sign k = -1)
    (hij : i ≠ j) (values : ∀ l, sign l = 1 ∨ sign l = -1)
    (hL : 0 < L) (robust : noOpposite sign a b L)
    (den : ∀ n, ∀ x : ℝ, 0 ≤ x → x < L → 0 < a n + b n * x) :
    ∀ l, a l = a k ∧ b l = 0 := by
  have hik : i ≠ k := by intro e; rw [e,hk] at hi; norm_num at hi
  have hjk : j ≠ k := by intro e; rw [e,hk] at hj; norm_num at hj
  have c (l : I) : a l = a k ∧ b l = b k := by
    rcases values l with pl|nl
    · exact identical sign a b L l k pl hk hL robust den
    · have a₁ := identical sign a b L i l hi nl hL robust den
      have a₂ := identical sign a b L i k hi hk hL robust den
      exact ⟨a₁.1.symm.trans a₂.1,a₁.2.symm.trans a₂.2⟩
  let u := L/8
  have hu : 0 < u := by dsimp [u]; linarith
  have lt : 5*u < L := by dsimp [u]; linarith
  let t := fun l : I => if l=i then 3*u else if l=j then 4*u else if l=k then 5*u else 0
  let S : Finset I := {i,j,k}
  have sm (l : I) : 0 ≤ t l ∧ t l < L := by
    dsimp [t]
    split_ifs <;> constructor <;> linarith
  have z (l : I) (hl : l ∉ S) : t l = 0 := by
    simp [S] at hl
    simp [t,hl.1,hl.2.1,hl.2.2]
  have m : moment sign t = 0 := by
    rw [support S _ _ z]
    simp [S, t, hi,hj,hk,hij,hij.symm,hik,hik.symm,hjk,hjk.symm]
    ring
  have matchZero := aligned sign a b t L i robust sm (fun l => den l _ (sm l).1 (sm l).2)
    (by simp [t,hu]) (by simp [hi]) m
  have z' (l : I) (hl : l ∉ S) : mapped a b t l = 0 := by simp [mapped,z l hl]
  rw [support S _ _ z'] at matchZero
  simp [S,t,mapped,hi,hj,hk,hij,hij.symm,hik,hik.symm,hjk,hjk.symm,
        (c i).1,(c i).2,(c j).1,(c j).2] at matchZero
  have bk := tripleAlgebra (a k) (b k) u hu
    (den k (3*u) (by linarith) (by linarith))
    (den k (4*u) (by linarith) (by linarith))
    (den k (5*u) (by linarith) lt) (by linarith)
  exact fun l => ⟨(c l).1, (c l).2.trans bk⟩

def probe (sign r G y : I → ℝ) := moment sign (fun i => r i / (G i + y i))

def universal (sign r s G F : I → ℝ) : Prop :=
  ∀ y : I → ℝ, (∀ i, 0 ≤ y i) → 0 ≤ probe sign r G y * probe sign s F y

def proportional (r s G F : I → ℝ) : Prop :=
  ∃ c : ℝ, 0 < c ∧ ∀ i, r i = c * s i ∧ G i = F i

omit [DecidableEq I] in
theorem sufficesScale (sign r s G F : I → ℝ) (h : proportional r s G F) :
    universal sign r s G F := by
  obtain ⟨c,_,hc⟩ := h
  intro y _
  have e : probe sign r G y = c^2 * probe sign s F y := by
    unfold probe moment
    rw [mul_sum]
    apply sum_congr rfl
    intro i _
    dsimp
    rw [(hc i).1,(hc i).2]
    ring
  rw [e,mul_assoc,←sq]
  exact mul_nonneg (sq_nonneg _) (sq_nonneg _)

theorem sharedCriterion (sign r s G F : I → ℝ) (i j k : I)
    (hi : sign i = 1) (hj : sign j = 1) (hk : sign k = -1)
    (hij : i ≠ j) (values : ∀ l, sign l = 1 ∨ sign l = -1)
    (hr : ∀ l, 0 < r l) (hs : ∀ l, 0 < s l) (hG : ∀ l, 0 < G l)
    (hF : ∀ l, 0 < F l) :
    universal sign r s G F ↔ proportional r s G F := by
  refine ⟨?_,sufficesScale sign r s G F⟩
  intro h
  obtain ⟨l,_,le⟩ := exists_min_image (univ : Finset I) (fun n => r n / G n) ⟨i,mem_univ i⟩
  let L := r l / G l
  have hL : 0 < L := div_pos (hr l) (hG l)
  have gap (n : I) (x : ℝ) (hx : x < L) : x * G n < r n :=
    (lt_div_iff₀ (hG n)).mp (lt_of_lt_of_le hx (le n (mem_univ n)))
  let a := fun n => r n / s n
  let b := fun n => (F n - G n) / s n
  have den (n : I) (x : ℝ) (x₀ : 0 ≤ x) (x₁ : x < L) : 0 < a n + b n * x := by
    dsimp [a,b]
    rw [div_mul_eq_mul_div,←add_div]
    exact div_pos (by nlinarith [gap n x x₁,hF n]) (hs n)
  have main : noOpposite sign a b L := by
    intro t ht
    let y := fun n => r n / t n - G n
    have hy (n : I) : 0 ≤ y n := by
      apply sub_nonneg.mpr
      exact (le_div_iff₀ (ht n).1).mpr (by rw [mul_comm]; exact (gap n _ (ht n).2).le)
    have e (n : I) : r n / (G n + y n) = t n := by
      have g := add_pos_of_pos_of_nonneg (hG n) (hy n)
      apply (div_eq_iff g.ne').mpr
      simp only [y,add_sub_cancel]
      have p := (ht n).1
      field_simp
    have e' (n : I) : s n / (F n + y n) = mapped a b t n := by
      have d := den n (t n) (ht n).1.le (ht n).2
      have f := add_pos_of_pos_of_nonneg (hF n) (hy n)
      apply (div_eq_div_iff f.ne' d.ne').mpr
      dsimp [y,a,b]
      have p := (ht n).1
      have q := hs n
      field_simp
      ring
    have h' := h y hy
    unfold probe at h'
    rw [funext e,funext e'] at h'
    exact h'
  have c := classify sign a b L i j k hi hj hk hij values hL main den
  refine ⟨a k,div_pos (hr k) (hs k),?_⟩
  intro n
  refine ⟨(div_eq_iff (hs n).ne').mp (c n).1,?_⟩
  have z := (div_eq_iff (hs n).ne').mp (c n).2
  linarith

theorem opposite (sign r s G F : I → ℝ) (i j k : I)
    (hi : sign i = 1) (hj : sign j = 1) (hk : sign k = -1)
    (hij : i ≠ j) (values : ∀ l, sign l = 1 ∨ sign l = -1)
    (hr : ∀ l, 0 < r l) (hs : ∀ l, 0 < s l) (hG : ∀ l, 0 < G l)
    (hF : ∀ l, 0 < F l) (ne : ¬ proportional r s G F) :
    ∃ y : I → ℝ, (∀ n, 0 ≤ y n) ∧ probe sign r G y * probe sign s F y < 0 := by
  by_contra! h
  exact ne ((sharedCriterion sign r s G F i j k hi hj hk hij values hr hs hG hF).mp h)

/-- Keep one lobe open and add the same finite load at all other sites. -/
def single (k : I) (t : ℝ) : I → ℝ := fun n => if n = k then 0 else t⁻¹

theorem singleLimit (sign r G : I → ℝ) (k : I) (h : sign k ≠ 0)
    (hr : 0 < r k) (hg : ∀ n, 0 < G n) :
    ∀ᶠ t : ℝ in 𝓝[>] 0, 0 < sign k * probe sign r G (single k t) := by
  let u := fun t : ℝ => fun n => if n = k then r n / G n else r n*t / (G n*t+1)
  have cont (n : I) : ContinuousAt (fun t : ℝ => u t n) 0 := by
    dsimp [u]
    split
    · exact continuousAt_const
    · fun_prop (disch := norm_num)
  have cf : ContinuousAt (fun t => sign k * moment sign (u t)) 0 := by
    unfold moment
    apply ContinuousAt.const_mul
    unfold ContinuousAt
    apply tendsto_finsetSum
    intro n _
    exact ((cont n).pow 2).const_mul _
  have pos : 0 < sign k * moment sign (u 0) := by
    have H := hg k
    rw [support {k} sign (u 0) (by intro n hn; simp [u,show n ≠ k by simpa using hn])]
    simp only [sum_singleton,u,←mul_assoc,←sq]
    exact mul_pos (sq_pos_of_ne_zero h) (sq_pos_of_ne_zero (div_pos hr H).ne')
  have c := cf.eventually (lt_mem_nhds pos)
  filter_upwards [mem_nhdsWithin_of_mem_nhds c,self_mem_nhdsWithin] with t a ht
  have p : 0 < t := ht
  have e : (fun n => r n / (G n + single k t n)) = u t := by
    ext n
    dsimp [single,u]
    split
    · simp
    · have m := hg n
      field_simp
  unfold probe
  rw [e]
  exact a

theorem agree (sign r s G F : I → ℝ) (k : I) (h : sign k ≠ 0)
    (hr : 0 < r k) (hs : 0 < s k) (hg : ∀ n, 0 < G n) (hf : ∀ n, 0 < F n) :
    ∃ y : I → ℝ, (∀ n, 0 ≤ y n) ∧ 0 < sign k * probe sign r G y ∧
      0 < sign k * probe sign s F y := by
  have u := singleLimit sign r G k h hr hg
  have v := singleLimit sign s F k h hs hf
  obtain ⟨t,⟨a,b⟩,p⟩ := ((u.and v).and self_mem_nhdsWithin).exists
  refine ⟨single k t,?_,a,b⟩
  intro n
  have pt : 0 < t := p
  dsimp [single]
  split <;> positivity

end Shared
