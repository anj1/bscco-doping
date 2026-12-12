"""Rational definition of the mesh Hamiltonian and interval check for the tip."""
from flint import arb as R,arb_mat as Mat,ctx
from fractions import Fraction as F
from projected import uniform
from bilayer import DRIVE,BASE
from math import frexp, ldexp, isqrt
import numpy as np

def rat(s):return R(str(s))
def real(x):return R(float(x))
def mat(a):return Mat(np.asarray(a,dtype=float).tolist())
def midpoint(M):return np.array([[float(v.mid()) for v in row] for row in M.tolist()])
def eye(n):return Mat([[int(i==j) for j in range(n)] for i in range(n)])
def mmax(v):return max(a.abs_upper() for a in v)
def sup(M):return max(sum(x.abs_upper() for x in row).upper() for row in M.tolist())
def fro(M):return sum(x.abs_upper()**2 for x in M.entries()).sqrt().upper()
def err(x):return R(0,x.abs_upper())


def diagonal(values):
    return Mat([[v if i == j else 0 for j in range(len(values))]
                for i, v in enumerate(values)])


def constants():
    # Exact decimals and the unweighted slope across the four hopping rows.
    data=[[2299,427,-246,149,166,-61,29,-986],
          [2374,436,-234,148,111,-45,20,-967],
          [2449,440,-238,153,93,-45,15,-933],
          [2525,441,-247,159,85,-43,14,-912]]
    d=[F(r[0],1000) for r in data]
    x=[v-sum(d)/4 for v in d]
    a=[[F(r[1],1000)]+[F(r[1]*y,10**6) for y in r[2:]] for r in data]
    b=a[2][:-1]+[F(0)]
    slope=[F(14,100)*sum(v*z for v,z in zip(col,x))/sum(z*z for z in x) for col in zip(*a)]
    np.testing.assert_allclose(np.array(b,float),BASE,atol=2.e-14,rtol=0)
    np.testing.assert_allclose(np.array(slope,float),DRIVE,atol=2.e-14,rtol=0)
    return list(map(rat,b)),list(map(rat,slope))

def mesh(n,L):
    """Yield each folded block e,e',h,f (onsite term separated)."""
    assert n%L==0
    base,drive=constants()
    theta=2*R.pi()/n
    X=[(theta*(R(i)+R(1)/2)).cos() for i in range(n)]
    Y=[(theta*(R(i)+R(3)/4)).cos() for i in range(n)]
    def calc(v,a,b,s):
        t,u,w,t0,t1,t2,_=v
        c=2*(a*a+b*b)-2
        return -2*t*(a+b)-4*u*a*b-2*w*c+s*(t0+4*t1*a*b+2*t2*c)
    for s in [1,-1]:
        for i in range(n//L):
            for j in range(n):
                r=[]
                for k in range(0,n,n//L):
                    a,b=X[i+k],Y[(j+k)%n]
                    r.append((calc(base,a,b,s),calc(drive,a,b,s),(a+b)/2,(a-b)/2))
                yield list(zip(*r))

def clip_bounds(x):
    a=np.nextafter(float(x.lower()),-np.inf)
    b=np.nextafter(float(x.upper()),np.inf)
    assert real(a)<=x<=real(b)
    return float(a),float(b)

def exact_vec(v):return [real(x) for x in v]

def tip_map(n,aa,z,center,radius,normal=None):
    mu,chi,gap=center
    nr=2*n*n
    centerF=[0,0,0]
    jac=[[0,0,0] for j in range(3)]
    energies=np.empty((nr,4))
    a=err(radius)
    for i,row in enumerate(mesh(n,1)):
        e,_,h,f=(v[0] for v in row)
        b=-4*aa*h
        v=z*e+b*chi-mu
        t=gap*f
        E=(v*v+t*t).sqrt()
        r=v/E
        centerF[0]+=r
        centerF[1]+=h*r
        centerF[2]+=f*f/E
        v=v+(abs(b)+1)*a
        t=t+f*a
        E=(v*v+t*t).sqrt()
        assert E>0
        a1=t*t/(E**3)
        a2=-v*t*f/(E**3)
        a3=-f*f*v/(E**3)
        a4=-f**3*t/(E**3)
        for j,(dr,ds) in enumerate([(-a1,-a3),(b*a1,b*a3),(a2,a4)]):
            jac[0][j]+=dr
            jac[1][j]+=h*dr
            jac[2][j]+=ds
        if normal is not None:
            normal.add(E, (1-v/E)/(2*nr), f)
        energies[i]=(*clip_bounds(E),*clip_bounds(t*f/(E*nr)))
    assert i+1==nr
    for k in range(3):
        factor=(4*aa if k==2 else R(1))/nr
        centerF[k]*=factor
        jac[k]=[x*factor for x in jac[k]]
    p=z/(2-z)
    centerF[0]-=p
    centerF[1]+=chi
    centerF[2]-=1
    jac[1][1]+=1
    return Mat([[x] for x in centerF]),Mat(jac),energies

def tip_center(n, p, J):
    """Polish the proposed center before the independent Arb check."""
    from projected import point
    st = uniform(n, p, J)
    y = np.array([st['mu'], st['chi'], st['gap']])
    _, _, _, f, h, e, _ = point(st, 0)
    a = st['alpha']

    def residual(v):
        mu, chi, gap = v
        xi = st['z']*e-4*a*chi*h-mu
        E = np.hypot(xi, gap*f)
        return np.array([(xi/E).mean()-p, chi+(h*xi/E).mean(), 4*a*(f*f/E).mean()-1])

    r = residual(y)
    D = np.column_stack([(residual(y+d)-r)/1e-7 for d in 1e-7*np.eye(3)])
    return exact_vec(y-np.linalg.solve(D, r))


class Tip:
    terms = 20

    def __init__(self, n, J, radius='2e-14', p='0.17', sigma_mv=None):
        if n < 2 or 2*n*n > 1_000_000:
            raise ValueError('tip grid must have 2 <= n <= 707')
        center = tip_center(n, float(p), float(J.mid()))
        p = rat(p)
        z = 2*p/(1+p)
        aa = 3*J/(2*(1+p)**2)
        r = rat(radius)
        self.normal = None
        if sigma_mv is not None:
            from differential_bound import GaussianTip
            self.normal = GaussianTip(sigma_mv)
        F0, D, self.grid = tip_map(n, aa, z, center, r, self.normal)
        B = mat(np.linalg.inv(midpoint(D)))
        step = sup(B*F0)
        norm = sup(eye(3)-B*D)
        assert step+r*norm < r and norm < 1 and center[-1] > r, (step, norm)
        self.center = center
        self.radius = r
        self.stats = dict(n=n, mu=float(center[0]), gap=float(center[2]), chi=float(center[1]),
                          radius=radius, step=clip_bounds(step)[1], norm=clip_bounds(norm)[1])
        E, F, v, w = self.grid.T
        assert np.min(E)>1e-9 and np.max(F)<10 and np.min(v)>1e-32 and np.max(w)<1.
        self.minimum = real(min(E))
        self.cache = {}

    def moments(self, a):
        """Enclose sum w/(E+a)^(k+1) using positive arithmetic in two stages."""
        if a in self.cache:
            return self.cache[a]
        e0, e1, v0, v1 = self.grid.T
        # Bound the length of every floating-point accumulation path. Each
        # repeated division also incurs the rounding of the common denominator.
        width = isqrt(len(e0))
        factor = (width + len(e0)//width + 2*self.terms + 8)*2.**-51

        def sums(e, v):
            den = e+a
            for _ in range(self.terms):
                v = v/den
                yield np.add.reduceat(v, np.arange(0, len(v), width)).sum()

        values = []
        for lo, hi in zip(sums(e1, v0), sums(e0, v1)):
            assert 0 < lo <= hi and np.isfinite(hi)
            values.append(real(lo*(1-factor)).union(real(hi*(1+factor))))
        self.cache[a] = values
        return values

    def kernel(self, lambdas):
        """One geometric expansion per dyadic half-interval, with a tail bound."""
        out = []
        for t in lambdas:
            z = abs(float(t))
            assert 1e-11 < z < 10
            mantissa, power = frexp(z)
            a = ldexp(.625 if mantissa < .75 else .875, power)
            moments = self.moments(a)
            delta = real(a)-real(z)
            ratio = abs(delta)/(real(a)+self.minimum)
            assert ratio < rat('0.2')
            value = R(0)
            for v in reversed(moments):
                value = v+delta*value
            value += err(moments[0]*ratio**self.terms/(1-ratio))
            assert value > 0
            out.append(value if t > 0 else -value)
        return out
