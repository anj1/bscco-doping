"""Distinguish the equal-time anomalous matrix element from Josephson contrast.

Hold the bilayer and the conductance fixed. Compare the f-channel singlet
before and after spectral transfer, and before/after the virtual excitation
denominator. The cumulative sums are signed spectral sums.
"""
from fit_junction import (sample,read,save,envelope,pair_basis,pair_value,uniform_tip,P)
from absolute_fit import mix,compose
from setpoint import line
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np

def setup(params):
    mode,n=params
    step=.00025 if n==160 else .0005
    r=read('absolute_choice.csv')[-1]
    J=read('spectral_fit.csv')[0]['J']
    pt,c,g,rs,rt,u,z=[r[k] for k in ('pt','cut','gamma','rs','rt','u','z')]
    tip=uniform_tip(pt,J,step)
    K=pair_basis(tip,c)
    T=mix(compose(tip,c,g,pt),z)
    axis=np.arange(round(.35/step)+1)*step
    es=envelope(axis,r['os'],r['ds'])
    et=envelope(axis,r['ot'],r['dt'])
    x=-np.cos(np.pi*np.arange(10)/5)
    def frac(v):return 2*x@v/v.sum()
    def logamp(v):return x@np.log(v)/5
    rows=[]
    cumulative=[]
    for p in P:
        h,err=sample(p,n,step,mode)
        S=mix(compose(h,c,g),z)
        gain,G,_=line(S,T,rs,rt,es,et,u,step)
        norm=G[:,-1]/gain
        raw=h.odd[0]
        sel=raw*(1-rs*K[2])
        pair=sel*(K[0][0]-rt*K[1][0])
        Jsum=pair.sum(1)
        np.testing.assert_allclose(Jsum,pair_value(h,K,rs,rt)[0],rtol=1e-12)
        C0=raw.sum(1)
        C=sel.sum(1)
        assert min(C)>0 and min(C0)>0
        L0=logamp(C0**2)
        Ltransfer=logamp((C/C0)**2)
        Lkernel=logamp((Jsum/C)**2)
        LG=-logamp(norm**2)
        L=logamp((Jsum/norm)**2)
        assert abs(L-(L0+Ltransfer+Lkernel+LG))<1.e-12
        rows.append(dict(mode=mode,n=n,p=p,equal_raw=frac(C0**2),equal=frac(C**2),J=frac(Jsum**2),
                         equal_norm=frac((C/norm)**2),P=frac((Jsum/norm)**2),
                         L0=L0,Ltransfer=Ltransfer,Lkernel=Lkernel,LG=LG,L=L,err=err))
        if n==160 and mode=='orbital':
            for cutoff in np.arange(.005,.405,.005):
                k=round(cutoff/step)+1
                c0=raw[:,:k].sum(1)
                cs=sel[:,:k].sum(1)
                j=pair[:,:k].sum(1)
                cumulative.append(dict(p=p,cutoff=cutoff,raw=c0.mean()/C0.mean(),
                     raw_cos=(x@c0)/(5*C0.mean()),selected=cs.mean()/C.mean(),
                     selected_cos=x@cs/(5*C.mean()),tunnel=j.mean()/Jsum.mean(),
                     tunnel_cos=x@j/(5*Jsum.mean())))
    return rows,cumulative

def run():
    jobs=[('orbital',100),('orbital',160),('fixed',160),('orbital_only',160)]
    records=[]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as pool:
        for rows,cum in pool.map(setup,jobs):
            if cum:save('pair_cumulative.csv',cum)
            records.extend(rows)
            print(rows[0]['mode'],rows[0]['n'],np.round([[r[k] for k in ['equal_raw','equal','J','P','Lkernel']] for r in rows],4),flush=True)
    save('pair_energy.csv',records)
if __name__=='__main__':run()
