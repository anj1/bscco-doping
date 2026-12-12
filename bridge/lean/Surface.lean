import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Identifiability of the three signed surface stencils from the
normal quadratic response at three phases. Coefficients are scaled by
10^7. The numerical assumptions are intervals around integer centers. -/
noncomputable section
namespace Surface

structure V where
  x : ℝ
  y : ℝ
  z : ℝ

def pos (v : V) := 0 ≤ v.x ∧ 0 ≤ v.y ∧ 0 ≤ v.z ∧ 0 < v.x + v.y + v.z
def dot (u v : V) := u.x*v.x + u.y*v.y + u.z*v.z
def plus (u v : V) : V := ⟨u.x+v.x,u.y+v.y,u.z+v.z⟩
def minus (u v : V) : V := ⟨u.x-v.x,u.y-v.y,u.z-v.z⟩

structure Sym where
  a : ℝ
  b : ℝ
  c : ℝ
  d : ℝ
  e : ℝ
  f : ℝ

def act (M : Sym) (v : V) : V :=
  ⟨M.a*v.x+M.b*v.y+M.c*v.z, M.b*v.x+M.d*v.y+M.e*v.z, M.c*v.x+M.e*v.y+M.f*v.z⟩
def quadratic (M : Sym) (v : V) := dot v (act M v)
def det (a b c : V) : ℝ :=
  a.x*b.y*c.z + a.y*b.z*c.x + a.z*b.x*c.y -
  a.z*b.y*c.x - a.y*b.x*c.z - a.x*b.z*c.y

theorem polar (M : Sym) (a b : V) :
    quadratic M a - quadratic M b = dot (minus a b) (act M (plus a b)) := by
  unfold quadratic dot minus plus act
  dsimp
  ring

theorem separate (x a b c : V) (h : det a b c ≠ 0)
    (u : dot x a = 0) (v : dot x b = 0) (w : dot x c = 0) :
    x.x = 0 ∧ x.y = 0 ∧ x.z = 0 := by
  unfold dot at u v w
  refine ⟨?_,?_,?_⟩
  · apply (mul_eq_zero.mp (show det a b c * x.x = 0 by
      unfold det
      linear_combination (b.y*c.z-b.z*c.y)*u + (a.z*c.y-a.y*c.z)*v + (a.y*b.z-a.z*b.y)*w)).resolve_left h
  · apply (mul_eq_zero.mp (show det a b c * x.y = 0 by
      unfold det
      linear_combination (b.z*c.x-b.x*c.z)*u + (a.x*c.z-a.z*c.x)*v + (a.z*b.x-a.x*b.z)*w)).resolve_left h
  · apply (mul_eq_zero.mp (show det a b c * x.z = 0 by
      unfold det
      linear_combination (b.x*c.y-b.y*c.x)*u + (a.y*c.x-a.x*c.y)*v + (a.x*b.y-a.y*b.x)*w)).resolve_left h

-- Six independent entries in the order 00, 01, 02, 11, 12, 22.
def ref0 : Sym := ⟨119752,89013,88746,64586,67105,66880⟩
def ref2 : Sym := ⟨135994,100878,95265,72488,70337,66269⟩
def ref5 : Sym := ⟨139378,98461,86128,65070,57324,48925⟩

def scale (u : V) := u.x+u.y+u.z

theorem nominal (u : V) (hu : pos u) :
    det (act ref0 u) (act ref2 u) (act ref5 u) ≤ -1000000000000*(scale u)^3 := by
  obtain ⟨hx,hy,hz,_⟩ := hu
  rw [← sub_nonneg]
  unfold det act ref0 ref2 ref5 scale
  dsimp
  ring_nf
  positivity

def near (x a : ℝ) := |x-a| ≤ 2 ∧ |a| ≤ 149998
def box (M R : Sym) :=
  near M.a R.a ∧ near M.b R.b ∧ near M.c R.c ∧
  near M.d R.d ∧ near M.e R.e ∧ near M.f R.f

def close (s x a : ℝ) := |x-a| ≤ 2*s ∧ |x| ≤ 150000*s ∧ |a| ≤ 150000*s

theorem combo {x y z a b c : ℝ} (u : V) (hu : pos u)
    (h : near x a) (i : near y b) (j : near z c) :
    close (scale u) (x*u.x+y*u.y+z*u.z) (a*u.x+b*u.y+c*u.z) := by
  obtain ⟨hx,hy,hz,hs⟩ := hu
  have delta : |(x*u.x+y*u.y+z*u.z)-(a*u.x+b*u.y+c*u.z)| ≤ 2*scale u := by
    rw [show x*u.x+y*u.y+z*u.z-(a*u.x+b*u.y+c*u.z) =
        (x-a)*u.x+(y-b)*u.y+(z-c)*u.z by ring]
    have w := abs_add_le ((x-a)*u.x+(y-b)*u.y) ((z-c)*u.z)
    have v := abs_add_le ((x-a)*u.x) ((y-b)*u.y)
    rw [abs_mul,abs_of_nonneg hz] at w
    rw [abs_mul,abs_mul,abs_of_nonneg hx,abs_of_nonneg hy] at v
    unfold scale
    linarith only [v,w,mul_le_mul_of_nonneg_right h.1 hx,
      mul_le_mul_of_nonneg_right i.1 hy,mul_le_mul_of_nonneg_right j.1 hz]
  have center : |a*u.x+b*u.y+c*u.z| ≤ 149998*scale u := by
    have v := abs_add_le (a*u.x) (b*u.y)
    have w := abs_add_le (a*u.x+b*u.y) (c*u.z)
    rw [abs_mul,abs_of_nonneg hz] at w
    rw [abs_mul,abs_mul,abs_of_nonneg hx,abs_of_nonneg hy] at v
    unfold scale
    linarith only [v,w,mul_le_mul_of_nonneg_right h.2 hx,
      mul_le_mul_of_nonneg_right i.2 hy,mul_le_mul_of_nonneg_right j.2 hz]
  refine ⟨delta,?_,?_⟩
  · linarith only [abs_sub_abs_le_abs_sub (x*u.x+y*u.y+z*u.z) (a*u.x+b*u.y+c*u.z),delta,center]
  · exact center.trans (mul_le_mul_of_nonneg_right (by norm_num) hs.le)

def within (s : ℝ) (a b : V) := close s a.x b.x ∧ close s a.y b.y ∧ close s a.z b.z

theorem imageBox {M R : Sym} (u : V) (hu : pos u) (h : box M R) :
    within (scale u) (act M u) (act R u) :=
  ⟨combo u hu h.1 h.2.1 h.2.2.1, combo u hu h.2.1 h.2.2.2.1 h.2.2.2.2.1,
    combo u hu h.2.2.1 h.2.2.2.2.1 h.2.2.2.2.2⟩

theorem triple {s x y z a b c : ℝ} (hs : 0 < s)
    (h : close s x a) (i : close s y b) (j : close s z c) :
    |x*y*z-a*b*c| ≤ 135000000000*s^3 := by
  have bound {p q r : ℝ} (hp : |p| ≤ 2*s) (hq : |q| ≤ 150000*s) (hr : |r| ≤ 150000*s) :
      |p*q*r| ≤ 45000000000*s^3 := by
    rw [abs_mul,abs_mul]
    exact (mul_le_mul (mul_le_mul hp hq (abs_nonneg _) (by positivity)) hr
      (abs_nonneg _) (by positivity)).trans_eq (by ring)
  rw [show x*y*z-a*b*c = (x-a)*y*z+(y-b)*a*z+(z-c)*a*b by ring]
  linarith only [abs_add_le ((x-a)*y*z+(y-b)*a*z) ((z-c)*a*b),
    abs_add_le ((x-a)*y*z) ((y-b)*a*z),bound h.1 i.2.1 j.2.1,
    bound i.1 h.2.2 j.2.1,bound j.1 h.2.2 i.2.2]

theorem verified {U W Y : Sym} (a : box U ref0) (b : box W ref2) (c : box Y ref5)
    (u : V) (hu : pos u) : det (act U u) (act W u) (act Y u) < 0 := by
  obtain ⟨ax,ay,az⟩ := imageBox u hu a
  obtain ⟨bx,byy,bz⟩ := imageBox u hu b
  obtain ⟨cx,cy,cz⟩ := imageBox u hu c
  have hs : 0 < scale u := hu.2.2.2
  have H := nominal u hu
  unfold det at H ⊢
  linarith only [H,show 0 < (scale u)^3 by positivity,
    (abs_le.mp (triple hs ax byy cz)).2,(abs_le.mp (triple hs ay bz cx)).2,
    (abs_le.mp (triple hs az bx cy)).2,(abs_le.mp (triple hs az byy cx)).1,
    (abs_le.mp (triple hs ay bx cz)).1,(abs_le.mp (triple hs ax bz cy)).1]

/-- Three normal values separate the entire nonnegative amplitude cone. -/
theorem injective {U W Y : Sym} (a : box U ref0) (b : box W ref2) (c : box Y ref5)
    (p q : V) (hp : pos p) (hq : pos q)
    (eq0 : quadratic U p = quadratic U q)
    (eq2 : quadratic W p = quadratic W q)
    (eq5 : quadratic Y p = quadratic Y q) : p = q := by
  have hu : pos (plus p q) := by
    obtain ⟨px,py,pz,ps⟩ := hp
    obtain ⟨qx,qy,qz,qs⟩ := hq
    simp only [pos,plus]
    exact ⟨add_nonneg px qx,add_nonneg py qy,add_nonneg pz qz,by linarith⟩
  have eq {M : Sym} (h : quadratic M p = quadratic M q) :
      dot (minus p q) (act M (plus p q)) = 0 := by rw [← polar,h,sub_self]
  obtain ⟨x,y,z⟩ := separate _ _ _ _ (verified a b c _ hu).ne (eq eq0) (eq eq2) (eq eq5)
  cases p
  cases q
  simp only [minus] at x y z
  simp only [sub_eq_zero.mp x,sub_eq_zero.mp y,sub_eq_zero.mp z]

end Surface
