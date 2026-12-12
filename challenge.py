"""Seek sign reversals in the two-electrode model under joint calibration constraints.

The search is adversarial. No hit is a bound on an unsearched continuum.
"""
from functools import lru_cache
import multiprocessing as mp
import numpy as np
from absolute_fit import compose,at_setpoint,channel
from fit_junction import (sample,measured,read,save,pair_value,pair_basis,uniform_tip,
                          parameters,envelope)
from defect_test import table

def coordinate(row):
    lo=parameters(np.zeros(7))
    hi=parameters(np.ones(7))
    x=np.array([row[k] for k in ['rs','rt','os','ot','ds','dt','u']])
    return np.r_[(x-lo)/(hi-lo),row['z']]

def setup(n,mode):
    global ref,tipdata,samples,kernels,contexts,axis,V,y,step,target
    step=.0005 if n==100 else .00025
    ref={p:sample(p,n,step,mode)[0] for p in [.12,.17,.21]}
    J=read('spectral_fit.csv')[0]['J']
    target=read('absolute.csv')[0]['mean']
    V,y,axis,_=measured(step)
    tipdata={p:uniform_tip(p,J,step) for p in [.13,.17,.21,.25]}
    kernels={(pt,c):pair_basis(h,c) for pt,h in tipdata.items() for c in [.055,.08]}
    contexts={(c,g):{p:compose(h,c,g) for p,h in ref.items()} for c in [.055,.08] for g in [.002,.004,.008]}

def build(pt,c,g):
    S=contexts[c,g]
    T=compose(tipdata[pt],c,g,pt)
    K=kernels[pt,c]
    x=-np.cos(2*np.pi*np.arange(10)/10)
    def evaluate(q):
        rs,rt,os,ot,ds,dt,u=parameters(q[:7])
        z=q[7]
        es,et=envelope(axis,os,ds),envelope(axis,ot,dt)
        N,gain,spec=at_setpoint(S[.17],T,es,et,rs,rt,u,z,axis,V)
        rms=np.linalg.norm(y-spec)/np.linalg.norm(y)
        R=1000/(gain*N)
        frac=lambda v:2*(v@x)/v.sum()
        minimum=min(min(gain*N),min(spec))
        j=pair_value(ref[.17],K,rs,rt)[0]
        A=frac((j/N)**2)
        raw=frac((gain*j)**2)
        ar=frac(R)
        cost=max(0,abs(R.mean()/target-1)/.20-1,abs(A-.119)/.0308-1,rms/.30-1)
        cost+=max(0,-minimum/5)
        result=dict(pt=pt,cut=c,gamma=g,rs=rs,rt=rt,os=os,ot=ot,ds=ds,dt=dt,u=u,z=z,
                    A17=A,raw=raw,AR=ar,R=R.mean(),error=rms,minimum=minimum)
        # Same normal transfer for every sample. G must stay positive at every site.
        B=channel(T[-1],et,rt,z)
        for p in [.12,.21]:
            C=channel(S[p][1],es,rs,z)
            v=C[0,:,:,0]*B[0,:,:,-1]+np.trapezoid(B[0]*C[1,:,:,::-1],dx=step,axis=-1)
            N=(1-u)*v[0]+u*v[1]
            if min(N)<=0:
                cost+=.1-min(N)*50
            tag=str(round(100*p))
            result['minG'+tag]=min(N)
            j=pair_value(ref[p],K,rs,rt)[0]
            result['A'+tag]=frac((j/N)**2)
        result['cost']=cost
        result['valid']=int(cost==0 and minimum>0)
        return result
    return evaluate

def solve(task):
    row,phase,seed=task
    ev=build(row['pt'],row['cut'],row['gamma'])
    rng=np.random.default_rng(seed)
    first=coordinate(row)
    pop=rng.random((20,8))
    pop[:10]=np.clip(first+rng.normal(0,.14,(10,8)),0,1)
    pop[0]=first
    best=None
    valid=0
    def loss(q):
        nonlocal best,valid
        r=ev(q)
        a=r[phase]
        merit=max(-.10,a)+30*r['cost']+.00001*r['error']
        if r['valid']:
            valid+=1
            if best is None or a<best[phase]:best=r
        return merit
    scores=np.array([loss(z) for z in pop])
    for i in range(28):
        leader=pop[scores.argmin()].copy()
        for j in range(len(pop)):
            a,b,c=rng.choice(len(pop),3,replace=False)
            trial=(pop[a] if i%3==0 else leader)+.57*(pop[b]-pop[c])
            z=np.clip(np.where(rng.random(8)<.75,trial,pop[j]),0,1)
            s=loss(z)
            if s<scores[j]:scores[j],pop[j]=s,z
    q=pop[scores.argmin()].copy()
    val=loss(q)
    for delta in [.025,.01,.004,.0015,.0005,.00015]:
        for _ in range(2):
            for v in np.eye(8)[rng.permutation(8)]*delta:
                for sign in [-1,1]:
                    z=np.clip(q+v*sign,0,1)
                    s=loss(z)
                    if s<val:val,q=s,z
    r=ev(q) if best is None else best
    return dict(index=int(row['index']),objective=phase,hits=valid,**r)

def run(mode,stem):
    setup(100,mode)
    a=read('absolute_train.csv')
    tasks=[(r,k,982345+2*i+j) for i,r in enumerate(a[a['weight']==25]) for j,k in enumerate(['A12','A21'])]
    rows=[]
    with mp.get_context('fork').Pool(4) as pool:
        for r in pool.imap(solve,tasks):
            print(r['index'],r['objective'],r['hits'],*[round(float(r[k]),5) for k in ['A12','A17','A21','error','R']],flush=True)
            rows.append(r)
            save(stem+'100.csv',rows)

def repeat(mode,stem):
    setup(160,mode)
    rows=[]
    for r in table(stem+'100'):
        ev=build(r['pt'],r['cut'],r['gamma'])
        y=ev(coordinate(r))
        rows.append(dict(index=r['index'],objective=r['objective'],coarse_valid=r['valid'],**y))
    save(stem+'160.csv',rows)

if __name__=='__main__':
    import sys
    mode,stem=('orbital','challenge_orbital') if 'orbital' in sys.argv else ('native','challenge')
    if 'repeat' in sys.argv:repeat(mode,stem)
    else:run(mode,stem)
