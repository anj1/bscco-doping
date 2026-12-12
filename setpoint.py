"""Use the measured low-bias setpoint to predict the full conductance scale."""
import numpy as np
from fit_junction import (read,P,sample,average,components,measured,envelope,uniform_tip,
                          pair_basis,pair_value,sites,curves,save,waves,conv)
from functools import lru_cache

def line(S,T,rs,rt,es,et,u,step,vlow=.015,voverlap=None):
    V=np.arange(len(es[0]))*step
    A,B=waves(S[1],es,rs),waves(T[-1],et,rt)
    k=round(vlow/step)
    current=np.trapezoid(A[0,:,:,:k+1]*B[0,:,:,k::-1],dx=step,axis=-1)
    sp=conv(A,B,step)
    sm=conv(waves(S[-1],es,rs),waves(T[1],et,rt),step)
    g=np.concatenate([sm[:,:,1:][:,:,::-1],sp],axis=2)
    volt=np.r_[-V[:0:-1],V]
    low=(1-u)*current[0]+u*current[1]
    mean=(1-u)*g[0]+u*g[1]
    low_gain=.1/low
    if voverlap is not None:
        def coeff(b):
            mask=(abs(volt)<=b+1e-9)&(abs(volt)>=.001-1e-9)
            return np.linalg.lstsq(np.stack([(volt[mask]/.015)**2,np.ones(mask.sum())]).T,
                                   mean[:,mask].T,rcond=None)[0]
        a,b=coeff(vlow)
        c,d=coeff(voverlap)
        # High-voltage setpoint factors cancel from the coefficient transfer.
        mean=(mean-d[:,None])*(a/c)[:,None]+b[:,None]
    return low_gain,mean*low_gain[:,None],volt

def diagnostics(j,gain,G,axis,V,observed):
    x=-np.cos(2*np.pi*np.arange(len(gain))/len(gain))
    frac=lambda y:2*x@y/y.sum()
    shape=np.interp(V,axis,G.mean(0))
    norm=G[:,-1]
    r=1.e3/norm
    raw=(j*gain)**2
    proxy=raw*r**2
    fit=shape@observed/(shape@shape)
    er=lambda v:np.linalg.norm(observed-v)/np.linalg.norm(observed)
    return dict(gain=gain.mean(),G350=norm.mean(),min350=norm.min(),max350=norm.max(),
                R=r.mean(),A=frac(proxy),raw=frac(raw),resistance=frac(r),
                conductance=frac(norm),min_curve=min(shape),maximum=max(shape),
                shape=er(shape*fit),level=er(shape),ratio=fit,relative350=fit*norm.mean(),
                g15=np.interp(.015,axis,G.mean(0)))

def run(n=100):
    step=.0005 if n==100 else .00025
    V,y,axis,_=measured(step)
    J=read('spectral_fit.csv')[0]['J']
    h,_=sample(.17,n,step)
    @lru_cache(None)
    def tip(p):return uniform_tip(p,J,step)
    @lru_cache(None)
    def basis(p,cut):return pair_basis(tip(p),cut)
    @lru_cache(6)
    def sc(c,g):return components(h,c,g)
    @lru_cache(8)
    def tc(p,c,g):return components(tip(p),c,g,p)
    data=[]
    for row in read('junction_train.csv'):
        pt,c,g=row['pt'],row['cut'],row['gamma']
        S,T=sc(c,g),tc(pt,c,g)
        rs,rt,u=row['rs'],row['rt'],row['u']
        es=envelope(axis,row['os'],row['ds'])
        et=envelope(axis,row['ot'],row['dt'])
        j=pair_value(h,basis(pt,c),rs,rt)[0]
        for v in [.015,.020,.025,.030,.035]:
            gain,G,z=line(S,T,rs,rt,es,et,u,step,voverlap=v)
            stats=diagnostics(j,gain,G,z,V,y)
            if n==100 and v==.015:
                np.testing.assert_allclose(stats['A'],row['Aref'],atol=1e-9)
            data.append(dict(n=n,index=int(row['index']),window=v,**stats))
    save(f'setpoint{n}.csv',data)
    for r in data:
        if r['index'] in [3,9,10,17] and r['window'] in [.015,.025]:
            print(r['index'],r['window'],*[round(float(r[k]),4) for k in ['G350','R','A','raw','resistance','level','relative350']],flush=True)
if __name__=='__main__':
    import sys
    run(int(sys.argv[1]) if len(sys.argv)>1 else 100)
