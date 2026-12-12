"""Homogeneous two-electrode observable on a common scale, before spatial normalization."""
import numpy as np
from fit_junction import read,uniform_tip,pair_basis,pair_value,envelope,save,P
from absolute_fit import compose,mix
from defect_test import table
from setpoint import line
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

def one(params):
    n,p=params
    h=uniform_tip(p,J,step,n=n)
    S=mix(compose(h,c,g,p),z)
    gain,G,_=line(S,T,rs,rt,es,et,u,step)
    j=pair_value(h,K,rs,rt)[0,0]*2*p/(1+p)
    N=G[0,-1]/gain[0]
    assert N>0
    return dict(n=n,p=p,Jamp=j,normal=N,F=(j/N)**2,R=1000/G[0,-1])

def run(extension=False):
    global J,c,g,step,T,es,et,rs,rt,u,z,K
    fit=read('absolute_choice.csv')[-1]
    J=read('spectral_fit.csv')[0]['J']
    step=.00025
    axis=np.arange(round(.35/step)+1)*step
    pt,c,g,rs,rt,u,z=[fit[k] for k in ['pt','cut','gamma','rs','rt','u','z']]
    tip=uniform_tip(pt,J,step)
    T=mix(compose(tip,c,g,pt),z)
    es=envelope(axis,fit['os'],fit['ds'])
    et=envelope(axis,fit['ot'],fit['dt'])
    K=pair_basis(tip,c)
    grid=range(95,236) if not extension else [*range(60,95),*range(236,281)]
    inputs=[(n,p/1000) for n in [200,320] for p in grid]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as pool: rows=list(pool.map(one,inputs,chunksize=3))
    if extension:
        save('homogeneous_extensions.csv',rows)
        return
    save('homogeneous.csv',rows)
    cal=table('orbital_sites')
    x=-np.cos(np.arange(10)*np.pi/5)
    maps=np.load('results/maps160.npy')
    out=[]
    for n in [200,320]:
        grid=np.array([t['p'] for t in rows if t['n']==n])
        mean=np.array([t['F'] for t in rows if t['n']==n])
        log=np.log(mean)
        for i,p in enumerate(P):
            ix=np.where(grid==p)[0][0]
            for mode,site in [('native',maps[i,0]),('orbital',cal[(cal['case']=='absolute')&(cal['p']==p)]['p_local'])]:
                D=x@site/5
                vals=np.interp(site,grid,mean)
                exact=2*x@vals/vals.sum()
                # Centered finite differences at three resolutions.
                diff=[D*(log[ix+j]-log[ix-j])/(2*j*.001) for j in [1,3,5]]
                row=dict(n=n,p=p,mode=mode,D=D,F=mean[ix],peak=grid[np.argmax(mean)],
                         local=exact,first1=diff[0],first3=diff[1],first5=diff[2])
                out.append(row)
                if mode=='orbital':print(n,p,row['peak'],round(exact,6),np.round(diff,6))
    save('local_doping.csv',out)
if __name__=='__main__':
    import sys
    run('extend' in sys.argv)
