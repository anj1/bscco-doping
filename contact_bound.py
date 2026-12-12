"""Exact continuous contact-intensity check for the stored junction spectra.

For A(u)-t clear all ten normal denominators. On the parameter interval
use homogeneous powers of (1-s),s with integer coefficients. Subdivide
only if a sign is ambiguous. A negative finding gives a witness.
"""
from math import comb,lcm
from fractions import Fraction as F
from functools import reduce
from pathlib import Path
import numpy as np
from bilayer import P,save
from defect_test import table

def ints(seq):
    q=[F(v) for v in seq]
    den=reduce(lcm,(j.denominator for j in q))
    return [v.numerator*(den//v.denominator) for v in q]

def admissible(y):
    a,b=F(1,100),F(99,100)
    for v,w in zip(y[0],y[1]):
        if min(v,w)>0:continue
        if max(v,w)<=0:return None
        root=F(v)/(F(v)-F(w))
        if v<=0:a=max(a,root)
        else:b=min(b,root)
    if b<=a:return None
    return a,b

def mul(p,q):
    r=[0]*(len(p)+len(q)-1)
    for i,x in enumerate(p):
        for j,y in enumerate(q):
            r[i+j]+=x*y
    return r

def polynomial(x,j,g,lo,hi,target):
    # Coordinates x and saved response entries are dyadic rationals.
    coef=ints((2*F(z)-target)*F(v)**2 for z,v in zip(x,j))
    vals=ints(F(r)+t*(F(s)-F(r)) for r,s in g.T for t in [lo,hi])
    squares=[[a*a,2*a*b,b*b] for a,b in zip(vals[::2],vals[1::2])]
    tot=[0]*(2*len(j)-1)
    for k,c in enumerate(coef):
        part=reduce(mul,squares[:k]+squares[k+1:],[c])
        tot=[a+b for a,b in zip(tot,part)]
    return tot

def left(poly):
    # s=r/2, hence 2(1-s)=2(1-r)+r
    n=len(poly)-1
    return [(1<<(n-j))*sum(poly[i]*comb(n-i,j-i) for i in range(j+1)) for j in range(n+1)]

def right(poly):
    return left(poly[::-1])[::-1]

def accuracy(profile,trace,lo,hi,tol):
    # Best positive gain gives squared relative error below tol^2 iff
    # (profile.trace)^2 >= (1-tol^2)*||profile||^2 ||trace||^2.
    # All entries at an admissible interior point are positive.
    n=len(trace)
    data=ints(profile.ravel())
    a,b=data[:n],data[n:]
    w=ints(trace)
    def dot(v,u):return sum(x*y for x,y in zip(v,u))
    # Both endpoint profiles with the same positive scale.
    L=lo.denominator*hi.denominator
    def point(t):
        u=L*t.numerator//t.denominator
        return [(L-u)*x+u*y for x,y in zip(a,b)]
    l,h=point(lo),point(hi)
    q=(1-F(tol)**2)*dot(w,w)
    def entry(u,v):return dot(u,w)*dot(v,w)-q*dot(u,v)
    return ints([entry(l,l),2*entry(l,h),entry(h,h)])

def verify(j,g,y,low12,low21,trace=None,tol=None):
    x=-np.cos(2*np.pi*np.arange(10)/10)
    l,h=admissible(np.concatenate([g.reshape(2,-1),y],axis=1))
    def poly(i,target): return polynomial(x,j[i],g[:,i],l,h,F(target))
    # Skip boxes where either reference constraint cannot hold.
    ps=[poly(3,'.0882'),poly(3,'.1498'),poly(0,low12),poly(5,low21)]
    ps.append(accuracy(y,trace,l,h,tol) if tol is not None else [1])
    def visit(ps,a,b,depth=0):
        r,s,c,d,acc=ps
        if max(r)<0 or min(s)>0 or max(acc)<0: return 1,0,None
        if min(c)>0 and min(d)>0: return 1,1,None
        u=(a+b)/2
        if sum(r)>=0 and sum(s)<=0 and sum(acc)>=0 and (sum(c)<=0 or sum(d)<=0):
            return 1,1,u
        if depth==42: raise AssertionError(('subdivide',a,b))
        na,ma,wa=visit(list(map(left,ps)),a,u,depth+1)
        if wa is not None:return na,ma,wa
        nb,mb,wb=visit(list(map(right,ps)),u,b,depth+1)
        return na+nb,ma+mb,wb
    return visit(ps,l,h)

def run(name):
    model=table(name)
    candidates=model[model['method']=='spectral']
    bank=np.load('results/'+name+'_contact.npy')
    assert len(candidates)==len(bank)
    x=-np.cos(2*np.pi*np.arange(10)/10)
    rows=[]
    trace=table('sis_trace')['G']
    for r,b in zip(candidates,bank):
        J=b[:60].reshape(6,10)
        G=b[60:180].reshape(2,6,10)
        Y=b[180:].reshape(2,-1)
        assert np.all(J!=0)
        def amp(u):
            v=(J/((1-u)*G[0]+u*G[1]))**2
            return 2*(v@x)/v.sum(1)
        np.testing.assert_allclose(amp(r['eta']),[r['A'+str(round(p*100))] for p in P],atol=1e-12)
        for level,l12,tol in [('0','0',None),('.05','.05',None),('-.01','.05',None),
                                ('.05','.05','.45'),('0','0','.50')]:
            leaves,active,w=verify(J,G,Y,l12,level,trace,tol)
            a=np.full(6,np.nan) if w is None else amp(float(w))
            z=np.array([1-float(w),float(w)])@Y if w is not None else trace
            err=np.linalg.norm(z*(z@trace)/(z@z)-trace)/np.linalg.norm(trace)
            rows.append(dict(entry=r['entry'],level=level,low12=l12,tolerance=tol or '1',leaves=leaves,active=active,
                             error=err if w is not None else np.nan,
                             holds=int(w is None),u=np.nan if w is None else float(w),A12=a[0],A17=a[3],A21=a[5]))
    save(name+'_proof.csv',rows)
    print(name,len(candidates),'violations',[(l,t,sum(not r['holds'] for r in rows if r['level']==l and r['tolerance']==t)) for l,t in sorted(set((r['level'],r['tolerance']) for r in rows))])

if __name__=='__main__':
    import sys
    for name in sys.argv[1:] or ['partial100','partial160','redistributed100']:
        run(name)
