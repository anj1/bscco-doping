"""Rational definition of the mesh Hamiltonian and interval check for the tip."""
from flint import arb as R,arb_mat as Mat,ctx
from fractions import Fraction as F
from projected import uniform
from bilayer import DRIVE,BASE
from functools import lru_cache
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
    return a,b

def exact_vec(v):return [real(x) for x in v]

def tip_map(band,aa,z,center,radius):
    mu,chi,gap=center
    nr=len(band)
    centerF=[0,0,0]
    jac=[[0,0,0] for j in range(3)]
    energies=[]
    a=err(radius)
    for e,_,h,f in band:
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
        energies.append((*clip_bounds(E),*clip_bounds(t*f/(E*nr))))
    for k in range(3):
        factor=(4*aa if k==2 else R(1))/nr
        centerF[k]*=factor
        jac[k]=[x*factor for x in jac[k]]
    p=z/(2-z)
    centerF[0]-=p
    centerF[1]+=chi
    centerF[2]-=1
    jac[1][1]+=1
    return Mat([[x] for x in centerF]),Mat(jac),np.array(energies)

class Tip:
    def __init__(self,n,J,radius='1e-9',p='0.17'):
        state=uniform(n,float(p),float(J.mid()))
        center=exact_vec([state['mu'],state['chi'],state['gap']])
        p=rat(p)
        z=2*p/(1+p)
        aa=3*J/(2*(1+p)**2)
        data=[tuple(v[0] for v in row) for row in mesh(n,1)]
        r=rat(radius)
        F0,D,self.grid=tip_map(data,aa,z,center,r)
        B=mat(np.linalg.inv(midpoint(D)))
        step=sup(B*F0)
        norm=sup(eye(3)-B*D)
        assert step+r*norm<r and norm<1 and center[-1]>r,(step,norm)
        assert len(data)<=1000000
        self.center=center
        self.radius=r
        self.stats=dict(n=n,mu=float(center[0]),gap=float(center[2]),chi=float(center[1]),
                        radius=radius,step=float(step),norm=float(norm))
        E,F,v,w=self.grid.T
        assert np.min(E)>1e-9 and np.max(F)<10 and np.min(v)>1e-32 and np.max(w)<1.
        self.minimum=real(min(E))
        # Sum of exact weights is <=1 since |f|<=1 and |t/E|<=1.
        self.roundoff=(len(E)+10)*2.**-51

    def kernel(self,lambdas):
        # Endpoints use only positive additions and divisions. All terms are
        # normal, so this outward factor covers any order of IEEE binary64 sum.
        z=np.abs(lambdas).reshape(-1,1)
        assert min(z.ravel())>1e-11 and max(z.ravel())<10
        e0,e1,v0,v1=self.grid.T
        lo=np.sum(v0/(z+e1),axis=1)*(1-self.roundoff)
        hi=np.sum(v1/(z+e0),axis=1)*(1+self.roundoff)
        w=[]
        for a,b,t in zip(lo,hi,lambdas):
            assert a>0 and b>=a
            w.append(real(a).union(real(b))*(1 if t>0 else -1))
        return w

