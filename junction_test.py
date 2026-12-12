"""Frozen contact tests on spectra, interventions and independently computed charge."""
import numpy as np
from functools import lru_cache
from fit_junction import (read,P,sample,average,components,measured,envelope,uniform_tip,
                          pair_basis,pair_value,sites,curves,save,waves,conv)

def check(n,mode):
    step=.0005 if n==100 else .00025
    V,observed,axis,train=measured(step)
    J=read('spectral_fit.csv')[0]['J']
    params=read('junction_train.csv') if mode=='native' else read('junction_choice.csv')
    x=-np.cos(2*np.pi*np.arange(10)/10)
    hist={}
    residuals={}
    for p in P:
        hist[p],residuals[p]=sample(p,n,step,mode)
    @lru_cache(None)
    def tips(pt):return uniform_tip(pt,J,step)
    @lru_cache(None)
    def basis(pt,cut):return pair_basis(tips(pt),cut)
    @lru_cache(6)
    def sample_parts(cut,gamma):return {p:components(h,cut,gamma) for p,h in hist.items()}
    @lru_cache(8)
    def tip_parts(cut,gamma,pt):return components(tips(pt),cut,gamma,pt)
    rows=[]
    data=dict(V=V,observed=observed,train=train.astype(int))
    choice=set(read('junction_choice.csv')['index'])
    for z in params:
        pt,c,g=z['pt'],z['cut'],z['gamma']
        rs,rt,u=z['rs'],z['rt'],z['u']
        es=envelope(axis,z['os'],z['ds'])
        et=envelope(axis,z['ot'],z['dt'])
        S=sample_parts(c,g)
        T=tip_parts(c,g,pt)
        K=basis(pt,c)
        q=curves(average(S[.17]),T,rs,rt,es,et,step,axis,V)
        curve=z['scale']*((1-u)*q[0]+u*q[1])
        if z['index'] in choice:
            data['spectral' if z['weight']==0 else 'joint']=curve
        error=lambda k:np.linalg.norm((curve-observed)[k])/np.linalg.norm(observed[k])
        row=dict(n=n,index=z['index'],mode=mode,selected=int(z['index'] in choice),pt=pt,
                 weight=z['weight'],error=error(slice(None)),train=error(train),test=error(~train),
                 min_curve=curve.min(),residual=max(residuals.values()))
        mc=[]
        for p in P:
            G=sites(S[p][1],T[-1],rs,rt,es,et)
            N=(1-u)*G[0]+u*G[1]
            j=pair_value(hist[p],K,rs,rt)[0]
            sig=(j/N)**2
            def frac(y):return 2*x@y/y.sum()
            label=str(round(100*p))
            row['A'+label]=frac(sig) if min(N)>0 else float('nan')
            row['J2_'+label]=frac(j*j)
            row['AN'+label]=frac(N)
            row['minG'+label]=N.min()
            mc.append(min(N))
        row['valid']=int(min(mc)>0 and min(curve)>0)
        rows.append(row)
        if z['index'] in choice:print(n,mode,z['weight'],*[round(float(row[k]),4) for k in ['error','test','A12','A17','A21']],row['valid'],flush=True)
        if n==100 and mode=='native' and np.isfinite(row['A17']):
            np.testing.assert_allclose(row['A17'],z['Aref'],atol=1e-9)
    if mode=='native':save(f'sis_validation{n}.csv',[dict(zip(data,v)) for v in zip(*data.values())])
    return rows

def run(n):
    rows=[]
    for mode in (['native'] if n==100 else ['native','fixed','replay','orbital','orbital_only']):
        rows+=check(n,mode)
        save(f'junction_test{n}.csv',rows)

if __name__=='__main__':
    import sys
    run(int(sys.argv[1]) if len(sys.argv)>1 else 160)
