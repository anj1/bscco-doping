"""Assemble the numerical decision tables entirely from model outputs."""
from fractions import Fraction as F
import numpy as np
from bilayer import P,save
from defect_test import table

def get(t,**conditions):
    rows=np.ones(t.shape,dtype=bool)
    for k,v in conditions.items(): rows&=t[k]==v
    r=t[rows]
    assert len(r)==1,conditions
    return r[0]

def run():
    s=table('protocol')
    u=table('local_doping')
    a=table('absolute_test160')
    f=table('synthetic_groups')
    data=[]
    bounds=[]
    x=-np.cos(2*np.pi*np.arange(10)/10)
    y=np.load('results/cell_full.npy')[:,5]
    for i,p in enumerate(P):
        at=lambda key:get(s,case=key,p=p,charge='absolute')
        q=at('full')
        z=at('replay')['A']
        b=at('fixed')['A']
        k=get(u,p=p,n=320,mode='orbital')
        rec=get(f,p=p,k=3)
        ga=lambda name:get(a,mode=name,window=.015,p=p,index=9)
        native=ga('native')
        np.testing.assert_allclose(q['A'],ga('orbital')['A'],atol=1e-12)
        data.append(dict(p=p,D=q['D'],A=q['A'],B=q['B'],mean=q['mean'],R_Mohm=q['R'],
                         slope=q['slope'],resistance=q['AR'],fixed=b,replay=z,interaction=q['A']-z-b,
                         matched=at('matched')['A'],native=native['A'],
                         long=get(s,case='full',charge='long',p=p)['A'],F=k['F'],local=k['local'],
                         derivative=k['first3'],excess=q['A']-k['local'],
                         simulated=rec['A'],sim_lo=rec['lo'],sim_hi=rec['hi']))
        for threshold in [F(0),F(1,20)]:
            # Exact over the saved dyadic map and structural coordinate.
            h=[(2*F(t)-threshold)*F(v) for t,v in zip(x,y[i])]
            eps=sum(h)/sum(abs(t) for t in h)
            adverse=np.array([float((1-np.sign(t)*eps)*F(v)) for t,v in zip(h,y[i])])
            assert min(adverse)>0
            check=2*(x@adverse)/adverse.sum()
            assert abs(check-float(threshold))<1.e-12
            bounds.append(dict(p=p,threshold=float(threshold),margin=float(eps),numerator=eps.numerator,
                               denominator=eps.denominator,adverse=check))
    save('decision.csv',data)
    save('margins.csv',bounds)
if __name__=='__main__':run()
