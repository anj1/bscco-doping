"""Exact bounds on a local substitution mechanism for any spatial pattern.

The stored common-scale predictions are vertices of an assumed piecewise
linear F. A floating point search suggests a separating line for each site.
Rational replay checks every vertex with an upper interval endpoint for 2x.
"""
import csv
from fractions import Fraction as R
from decimal import Decimal
from pathlib import Path
import numpy as np
from bilayer import save
from verify_box import X

def curve(n):
    pairs=[]
    for f in ('homogeneous','homogeneous_extensions'):
        with Path('results',f+'.csv').open() as stream:
            for row in csv.DictReader(stream):
                if int(row['n'])==n:
                    t=1000*Decimal(row['p'])
                    assert int(t)==t
                    pairs.append((int(t),R(float(row['F']))))
    assert sorted(v for v,w in pairs)==list(range(60,281)) and min(w for v,w in pairs)>0
    return dict(pairs)

def guess(y,d,relax,enforce):
    # To maximize a signed moment take the adverse direction of shape error
    # at each site separately. The sign may switch during bisection.
    c=-2*np.cos(np.arange(10)*np.pi/5)
    lo,hi=0.,2.
    for step in range(35):
        a=(lo+hi)/2
        prefactor=(c-a)+abs(c-a)*relax
        raw=prefactor[:,None]*y
        m=0.
        if enforce:
            u,v=-30.,30.
            for _ in range(40):
                m=(u+v)/2
                index=np.argmax(raw-m*d,axis=1)
                if d[index].sum()>0:u=m
                else:v=m
        if (raw-m*d).max(axis=1).sum()>=0:lo=a
        else:hi=a
    # Release upper bound to the next multiple of 0.00001, then replay exactly.
    return R(int(hi*1.e5)+2,10**5),R(round(m*1.e8),10**8)

def audit(scan,p,radius,error,enforce):
    vals=[(R(i-p,1000),scan[i]) for i in range(p-radius,p+radius+1)]
    a,m=guess(np.array([float(f) for d,f in vals]),np.array([float(d) for d,f in vals]),
              float(error),enforce)
    assert enforce or m==0
    margins=[]
    for end,sgn in [(X[1],1),(X[0],-1)]:
        costs=[]
        for q in end:
            C=q*sgn-a
            B=C+abs(C)*error
            costs.append(max(B*y-m*d for d,y in vals))
        assert sum(costs)<0
        margins.append(-sum(costs))
    return dict(p=p/1000,radius=radius/1000,rel_error=float(error),mean=int(enforce),
                lower=float(min(f for d,f in vals)),upper=float(max(f for d,f in vals)),
                abs_bound=float(a),multiplier=float(m),slack=float(min(margins)))

def run():
    rows=[]
    # Inputs to LocalResponse.lowDoping and lowDopingPerturbed.
    assert all(x>R(6,10) for x in X[0][3:8])
    assert sum(X[1][3:8])/2<R(3237,1000)
    for n in (200,320):
        scan=curve(n)
        assert all(R(28389,100000)<scan[i]<R(29124,100000) for i in range(80,161))
        for p in (120,210):
            for rad in (10,15,20,25,30,40,50,60):
                for err in (R(0),R(2,100)):
                    for mean in (False,True):
                        check=audit(scan,p,rad,err,mean)
                        rows.append(dict(n=n,**check))
                        if n==320 and rad in (30,40,50) and not mean:
                            print(p,rad,err,check['abs_bound'])
    save('local_bound.csv',rows)
if __name__=='__main__':run()
