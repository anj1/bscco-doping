"""Rational enclosure of the exact ten-site charge model in orbital.py.

Reintegrate the decimal inputs without NumPy. On each spectral mesh interval
the integrated occupation is a quadratic. Check its three Bernstein controls
using outward rational intervals for pi, sqrt(5), and the occupations at zero.
"""
from fractions import Fraction as F
from pathlib import Path
from dataclasses import dataclass
from itertools import pairwise
import csv

@dataclass(frozen=True)
class I:
    lo: F
    hi: F
    def __post_init__(self):
        assert type(self.lo) in [int,F] and type(self.hi) in [int,F] and self.lo<=self.hi
    def __add__(self,v):
        a=interval(v)
        return I(self.lo+a.lo,self.hi+a.hi)
    __radd__=__add__
    def __neg__(self): return I(-self.hi,-self.lo)
    def __sub__(self,v):return self+(-interval(v))
    def __rsub__(self,v):return interval(v)+(-self)
    def __mul__(self,v):
        a=interval(v)
        b=[x*y for x in [self.lo,self.hi] for y in [a.lo,a.hi]]
        return I(min(b),max(b))
    __rmul__=__mul__
    def __truediv__(self,v):
        a=interval(v)
        assert a.lo*a.hi>0
        return self*I(F(1)/a.hi,F(1)/a.lo)

def interval(x):return x if isinstance(x,I) else I(F(x),F(x))

def pi_bounds():
    def atan_inv(n):
        def t(i):return F((-1)**i,(2*i+1)*n**(2*i+1))
        lo=sum(t(i) for i in range(20))
        return I(lo,lo+t(20))
    # Machin's identity and the alternating series remainder
    p=16*atan_inv(5)-4*atan_inv(239)
    assert F('3.141592653589793238')<p.lo<p.hi<F('3.141592653589793239')
    return I(F('3.141592653589793238'),F('3.141592653589793239'))

def spectra():
    path=Path('inputs')
    x=None
    y=[]
    for i in range(1,5):
        def load(j,col):
            text=(path/f'Apical{i}.gc{j}').read_text().splitlines()
            return [(F(r[0]),-F(r[col])) for v in text if v and not v.startswith('#') and (r:=v.split())]
        cu,o=load(1,2),load(3,4)
        w=[t[0] for t in cu]
        if x is None: x=w
        assert w==x==[t[0] for t in o]
        y.append([2*(c[1]+F('2.76')*z[1]) for c,z in zip(cu,o)])
    assert x[2000]==0 and all(b>a for a,b in pairwise(x))
    pi=pi_bounds()
    def build(r):
        parts=[]
        for i in range(0,2000,2):
            a=x[i+1]-x[i]
            b=x[i+2]-x[i+1]
            v=(a+b)/6*((2-b/a)*r[i]+(a+b)**2/(a*b)*r[i+1]+(2-a/b)*r[i+2])
            # Avoid a product of thousands of denominators
            scale=10**22
            lower=F((v*scale)//1,scale)
            parts.append(I(lower,lower+F(1,scale)))
        n0=sum(parts)
        t=[F(0)]
        for j in range(1,len(r)):
            t.append(t[-1]+(x[j]-x[j-1])*(r[j]+r[j-1])/2)
        def at(u,i):
            h=u-x[i]
            slope=(r[i+1]-r[i])/(x[i+1]-x[i])
            return ((n0+t[i]-t[2000]+h*(r[i]+h*slope/2))/pi,interval(r[i]+h*slope)/pi)
        return at
    return x,[build(r) for r in y]

def coordinates():
    a=F('2.236067977499789696')
    b=a+F(1,10**18)
    assert a*a<5<b*b
    u=(I(a,b)+1)/4
    v=u-F(1,2)
    return [interval(-1),-u,-v,v,u,interval(1),u,v,-v,-u]

def run():
    w,Fns=spectra()
    x=coordinates()
    grid=[F(s.split()[0]) for s in Path('inputs/msc_LattAv_16x16x4.dat').read_text().splitlines() if s and not s.startswith('#')]
    mix=[]
    for value in x:
        d=F('2.44')+F('.14')*value
        i=min(2,max(0,sum(v<=d.lo for v in grid)-1))
        assert (i==0 or d.lo>=grid[i]) and (i==2 or d.hi<=grid[i+1])
        mix.append((i,(d-grid[i])/(grid[i+1]-grid[i])))
    def interp(z):
        return [z[i]+u*(z[i+1]-z[i]) for i,u in mix]
    def evaluate(u,i):
        vals=[a(u,i) for a in Fns]
        return [interp(k) for k in zip(*vals)]
    points=sorted(set(q for q in w if F('-.13')<=q<=F('.24'))|
                  set(map(F,['-.13','-.10','-.07','.18','.21','.24'])))
    rows=[]
    edges={}
    for a,b in pairwise(points):
        i=next(j for j in range(len(w)-1) if w[j]<=a and b<=w[j+1])
        left,dl=evaluate(a,i)
        right,dr=evaluate(b,i)
        edges[a],edges[b]=sum(left)/10,sum(right)/10
        lo=min(y.lo for y in dl+dr)
        hi=max(y.hi for y in dl+dr)
        assert lo>F('.30') and hi<F('.51')
        if a<F('-.10') or b>F('.21'):continue
        mid=[z+(b-a)/2*v for z,v in zip(left,dl)]
        for j,v in enumerate([left,mid,right]):
            mean=sum(v)/10
            center=[u-mean for u in v]
            square=sum(u*u for u in center)
            f=sum(u*y for u,y in zip(v,x))/5
            assert f.lo>F('.0066')
            assert square.hi<F('.036')**2
            assert square.hi<5*(F('1.03')*f.lo)**2
            rows.append(dict(a=float(a),b=float(b),index=j,density_min=float(lo),density_max=float(hi),
                             electron_harmonic_lower=float(f.lo),norm_sq_upper=float(square.hi),
                             ratio_sq_upper=float(square.hi/(5*f.lo**2))))
    assert edges[F('-.07')].hi<F('4.79') and edges[F('.18')].lo>F('4.88')
    assert len(rows)>150
    with Path('results/orbital_bound.csv').open('w') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)
    print('Bernstein controls',len(rows),'lowest electron amplitude',min(r['electron_harmonic_lower'] for r in rows))
    print('Bounds on bracketing means',float(edges[F('-.07')].hi),float(edges[F('.18')].lo))
if __name__=='__main__':run()
