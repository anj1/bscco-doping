"""Evaluate the frozen two-electrode fits including the setpoint and parabolic transfer."""
import numpy as np
from functools import lru_cache
from fit_junction import (sample,read,save,uniform_tip,pair_basis,pair_value,measured,P,envelope)
from absolute_fit import compose,mix
from setpoint import line,diagnostics

def check(n,mode):
    step=.0005 if n==100 else .00025
    J=read('spectral_fit.csv')[0]['J']
    V,obs,axis,train=measured(step)
    labels=read('absolute_choice.csv')['index']
    tests=read('absolute_train.csv') if mode=='native' else read('absolute_choice.csv')
    @lru_cache(None)
    def tip(pt): return uniform_tip(pt,J,step)
    @lru_cache(None)
    def kernel(pt,c):return pair_basis(tip(pt),c)
    @lru_cache(16)
    def T(pt,c,g):return compose(tip(pt),c,g,pt)
    @lru_cache(12)
    def S(p,c,g):return compose(hists[p],c,g)
    spectra=dict(V=V,observed=obs,train=train.astype(int))
    hists={}
    errors={}
    for p in P:
        hists[p],errors[p]=sample(p,n,step,mode)
    records=[]
    for r in tests:
        idx=r['index']
        pt,c,g,rs,rt,u,z=[r[k] for k in ['pt','cut','gamma','rs','rt','u','z']]
        selected=idx in labels
        t=mix(T(pt,c,g),z)
        K=kernel(pt,c)
        es=envelope(axis,r['os'],r['ds'])
        et=envelope(axis,r['ot'],r['dt'])
        for p in P if selected else [.12,.17,.21]:
            if n==100 and not selected and p!=.17:continue
            s=mix(S(p,c,g),z)
            j=pair_value(hists[p],K,rs,rt)[0]
            for w in ([.015,.020,.025,.030,.035] if selected else [.015]):
                gain,G,volts=line(s,t,rs,rt,es,et,u,step,voverlap=w)
                d=diagnostics(j,gain,G,volts,V,obs)
                d['avg_proxy']=np.mean((j*gain/G[:,-1])**2)
                d['Gmin_positive']=G[:,(volts>=.015)&(volts<=.35)].min()
                if n==100 and w==.015 and p==.17 and mode=='native':
                    np.testing.assert_allclose([d['A'],d['R'],d['level']],[r['Aref'],r['R'],r['error']],rtol=2e-7,atol=1e-9)
                if w==.015 and p==.17 and selected and mode=='native':
                    spectra['spectrum' if r['weight']==0 else 'joint']=np.interp(V,volts,G.mean(0))
                records.append(dict(n=n,mode=mode,index=int(idx),weight=r['weight'],selected=int(selected),
                                    p=p,window=w,residual=errors[p],**d))
                if w==.015 and selected and r['weight']==25:
                    print(mode,p,*(round(float(d[k]),5) for k in ['A','R','raw','resistance','Gmin_positive']),flush=True)
    if mode=='native':save(f'absolute_trace{n}.csv',[dict(zip(spectra,v)) for v in zip(*spectra.values())])
    return records
def run(n):
    rows=[]
    for key in (['native'] if n==100 else ['native','fixed','replay','orbital','orbital_only']):
        rows+=check(n,key)
        save(f'absolute_test{n}.csv',rows)
if __name__=='__main__':
    import sys
    run(int(sys.argv[1]) if len(sys.argv)>1 else 160)
