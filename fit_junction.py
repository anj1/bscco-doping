"""Fit two distinct positive high-energy spectra on a subset of the SIS trace.

No endpoint wave functions are generated in fit(). The trace split is a
diagnostic after inspecting the spectrum, not a prospective test.
"""
import numpy as np
from bilayer import save,P
from projected_cell import ProjectedCell
from intervene import constrained
from contact import Histogram,kernel,uniform_tip,read
from redistribution import envelope,base,conv,value
from defect_test import table
import multiprocessing as mp
from functools import lru_cache

def sample(p,n,h,mode='native'):
    fit=read('spectral_fit.csv')[0]
    J,dj,eta=fit['J'],fit['dj'],fit['eta']
    cell=ProjectedCell(n,10,1)
    hist=Histogram(10,h)
    cell.collect=hist.collect
    if mode=='native':
        r=cell.run(p,fit['offset'],dj,eta,J=J)
        error=r['error']
    else:
        if mode=='fixed':
            target=np.full(10,p)
        elif mode=='replay':
            target=np.load('results/maps160.npy')[P.index(p),0]
        else:
            data=table('orbital_sites')
            target=data[(data['case']=='absolute')&(data['p']==p)]['p_local']
        _,error=constrained(cell,J,p,target,dj,eta,int(mode in ['fixed','orbital']))
    hist.normalize(len(cell.e))
    return hist,error

def components(z,cut,gamma,pt=None,nodal=False):
    # Exact affine dependence on the fraction assigned to the continuum.
    start=base(z,cut,gamma,pt,transfer=0.,nodal=nodal)
    end=base(z,cut,gamma,pt,transfer=1.,nodal=nodal)
    return {k:(np.stack(start[k][:2]),np.stack(end[k][:2])-np.stack(start[k][:2]),end[k][2]) for k in [1,-1]}

def waves(a,e,r):
    initial,delta,res=a
    return initial+r*(delta+res*np.array(e)[:,None,None,:])

def pair_basis(t,cut):
    v=1-1/(1+(t.energy[t.M:]/cut)**6)
    orig=t.odd
    k=kernel(t)
    t.odd=orig*v
    shift=kernel(t)
    t.odd=orig
    return k,shift,v

def pair_value(sample,basis,rs,rt):
    k,b,v=basis
    return np.einsum('ijk,ik->ij',sample.odd*(1-rs*v),k-rt*b)

def sites(s,t,rs,rt,es,et):
    a,b,c=s
    d,e,f=t
    A=waves((a,b,c),es,rs)
    B=waves((d,e,f),et,rt)
    return value(A,B,.35/(A.shape[-1]-1))

def measured(step):
    d=read('sis_trace.csv')
    x,y=d['V'],d['G']
    axis=np.arange(round(.35/step)+1)*step
    test=((abs(x)>=.100)&(abs(x)<=.150))|(abs(x)>=.260)
    return x,y,axis,~test

def average(b):
    return {k:(a.mean(2,keepdims=True),d.mean(2,keepdims=True),r.mean(1,keepdims=True)) for k,(a,d,r) in b.items()}

def curves(s,t,rs,rt,es,et,step,axis,V):
    sp=conv(waves(s[1],es,rs),waves(t[-1],et,rt),step)
    sm=conv(waves(s[-1],es,rs),waves(t[1],et,rt),step)
    grid=np.concatenate([-axis[:0:-1],axis])
    sides=np.concatenate([sm[:,:,1:][:,:,::-1],sp],axis=2).mean(1)
    return np.stack([np.interp(V,grid,c) for c in sides])

def parameters(y):
    lo=np.array([.05,.05,.015,.015,.08,.08,.01])
    hi=np.array([1.,1.,.15,.15,.80,.80,.99])
    return lo+(hi-lo)*y

def minimize(objective,seed,extra=False):
    # Deterministic differential evolution followed by coordinate search.
    rng=np.random.default_rng(seed)
    u=rng.random((22,7))
    u[:3]=[[.37,.37,1/3,1/3,1/6,1/6,0],
           [.86,.86,1/3,1/3,1/6,1/6,.1],[.3,.9,.4,.4,.4,.4,.2]]
    if extra: u=np.column_stack([u,rng.uniform(.35,1,len(u))])
    scores=np.array([objective(v) for v in u])
    for turn in range(32):
        z=u[np.argmin(scores)].copy()
        for i in range(len(u)):
            ids=rng.choice(len(u),3,replace=False)
            v=u[ids[0]] if turn%3==0 else z
            trial=v+.65*(u[ids[1]]-u[ids[2]])
            mask=rng.random(u.shape[1])<.8
            trial=np.clip(np.where(mask,trial,u[i]),0,1)
            cost=objective(trial)
            if cost<scores[i]:scores[i],u[i]=cost,trial
    y=u[np.argmin(scores)].copy()
    val=objective(y)
    for step in [.08,.04,.02,.01,.005,.0025,.00125,.000625]:
        for _ in range(4):
            update=False
            for v in np.eye(len(y))[rng.permutation(len(y))]*step:
                for sign in [-1,1]:
                    test=np.clip(y+sign*v,0,1)
                    key=objective(test)
                    if key<val:
                        y,val=test,key
                        update=True
            if not update:break
    return y,val

def one_fit(params):
    i,pt,cut,gamma,weight=params
    n=100
    step=.0005
    V,y,axis,train=measured(step)
    st=ref_data
    x=-np.cos(2*np.pi*np.arange(st.L)/st.L)
    t=tips[pt]
    S=bases[cut,gamma]
    T=components(t,cut,gamma,pt)
    avg=average(S)
    pair=kernels[pt,cut]
    def objective(q,full=False):
        rs,rt,os,ot,ds,dt,u=parameters(q)
        es=envelope(axis,os,ds)
        et=envelope(axis,ot,dt)
        G=sites(S[1],T[-1],rs,rt,es,et)
        normal=(1-u)*G[0]+u*G[1]
        j=pair_value(st,pair,rs,rt)[0]
        sig=(j/normal)**2
        A=2*x@sig/sig.sum()
        lines=curves(avg,T,rs,rt,es,et,step,axis,V)
        shape=(1-u)*lines[0]+u*lines[1]
        # Require positive response throughout the measured range and at +350 mV.
        limit=min(shape.min(),normal.min())
        gain=max(0,shape[train]@y[train]/(shape[train]@shape[train]))
        residual=gain*shape-y
        error=lambda k:np.linalg.norm(residual[k])/np.linalg.norm(y[k])
        score=error(train)**2+weight*(A-.119)**2
        if limit<=0:score+=1+abs(limit)*30
        if full:
            return dict(index=i,n=n,pt=pt,cut=cut,gamma=gamma,weight=weight,rs=rs,rt=rt,os=os,ot=ot,
                        ds=ds,dt=dt,u=u,score=score,Aref=A,minimum=limit,scale=gain,
                        train=error(train),test=error(~train),error=error(slice(None)))
        return score
    q,val=minimize(objective,771194+i)
    out=objective(q,True)
    print(i,pt,cut,gamma,weight,*[round(float(out[k]),5) for k in ['train','test','Aref','minimum']],flush=True)
    return out

def fit():
    global ref_data,tips,bases,kernels
    ref_data,_=sample(.17,100,.0005)
    J=read('spectral_fit.csv')[0]['J']
    tips={p:uniform_tip(p,J,.0005) for p in [.13,.17,.21,.25]}
    grid=[(cut,gamma) for cut in [.055,.08] for gamma in [.002,.004,.008]]
    bases={(cut,gamma):components(ref_data,cut,gamma) for cut,gamma in grid}
    kernels={(p,c):pair_basis(t,c) for p,t in tips.items() for c in [.055,.08]}
    tasks=[(i,*k) for i,k in enumerate((pt,c,g,w) for c,g in grid for pt in tips for w in [0,25])]
    results=[]
    with mp.get_context('fork').Pool(4) as pool:
        for row in pool.imap(one_fit,tasks):
            results.append(row)
            save('junction_train.csv',results)
    # Fit choice by training loss only, before computing any endpoint.
    choices=[]
    for weight in [0,25]:
        valid=[r for r in results if r['weight']==weight and r['minimum']>0]
        choices.append(min(valid,key=lambda a:a['score']))
    save('junction_choice.csv',choices)
if __name__=='__main__':fit()
