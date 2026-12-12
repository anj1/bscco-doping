"""Quasiparticle-only contact analysis. No phase modulation from measured images."""
if __name__ == '__main__':
    from bridge_limits import cap_memory
    cap_memory()

import csv
from functools import lru_cache
import numpy as np
from response_model import calculate,tip,cluster_drive,save,P,Drive,OUT
from coherent import harmonic,pair_kernel
from fit_junction import measured,parameters,minimize
from absolute_fit import at_setpoint,mix
from redistribution import base,envelope
from setpoint import line

def basis(H,cut,gamma,pt):
    def part(nodal):
        # The occupied background is spatially unshifted. The measured band
        # edge harmonic would be a source of leakage here.
        lo,hi=(base(H,cut,gamma,pt,shift=0.,transfer=r,nodal=nodal) for r in (0.,1.))
        return {k:(np.stack(lo[k][:2]),np.stack(hi[k][:2])-np.stack(lo[k][:2]),hi[k][2])
                for k in (1,-1)}
    a,b=part(False),part(True)
    return {k:(a[k][0],a[k][1],b[k][0]-a[k][0],b[k][1]-a[k][1],a[k][2]) for k in (-1,1)}

def reduce_pair(H,T,cut,rs,rt):
    from copy import copy
    def apply(Z,r):
        t=copy(Z)
        w=1/(1+(t.energy[t.M:]/cut)**6)
        t.odd=t.odd*(1-r+r*w)
        return t
    return pair_kernel(apply(H,rs),apply(T,rt))[0]

def error(y,u,mask):
    return np.linalg.norm((u-y)[mask])/np.linalg.norm(y[mask])

def train(model,cut,gamma,pt=.17,n=100,step=.0005,seeds=(0,1,2,3)):
    V,y,axis,mask=measured(step)
    _,H=calculate(model,.17,n=n,step=step)
    T=tip(model.J,pt,step)
    S,B=basis(H,cut,gamma,None),basis(T,cut,gamma,pt)
    def objective(z,record=False):
        rs,rt,os,ot,ds,dt,u=parameters(z[:7])
        a,b=envelope(axis,os,ds),envelope(axis,ot,dt)
        G,gain,spectrum=at_setpoint(S,B,a,b,rs,rt,u,z[7],axis,V)
        level=error(y,spectrum,mask)
        low=min(np.min(G*gain),np.min(spectrum[mask]))
        loss=level**2+((1+.05*abs(low)) if low<=0 else 0)
        if not record:return loss
        return dict(model=model.name,J=model.J,dJ=model.dJ,cut=cut,gamma=gamma,pt=pt,
                    rs=rs,rt=rt,os=os,ot=ot,ds=ds,dt=dt,u=u,z=z[7],loss=loss,train=level)
    candidates=[]
    for i in seeds:
        z,val=minimize(objective,7348+i,extra=True)
        candidates.append(dict(seed=i,**objective(z,True)))
    winner=min(candidates,key=lambda row:row['loss'])
    return [dict(selected=int(r is winner),**r) for r in candidates]

def evaluate(model,r,p,n=160,L=10,h=1,step=.00025,mode='archive',window=.015,details=False):
    V,y,axis,mask=measured(step)
    row,H=calculate(model,p,n,L,h,mode,step)
    cut,gamma,pt,rs,rt,u,z=[r[k] for k in ('cut','gamma','pt','rs','rt','u','z')]
    T=tip(model.J,pt,step)
    B=mix(basis(H,cut,gamma,None),z)
    C=mix(basis(T,cut,gamma,pt),z)
    a,b=envelope(axis,r['os'],r['ds']),envelope(axis,r['ot'],r['dt'])
    feed,G,v=line(B,C,rs,rt,a,b,u,step,voverlap=window)
    j=reduce_pair(H,T,cut,rs,rt)
    x=H.phase_coordinate
    qp=np.interp(V,v,G.mean(0))
    R=1000/G[:,-1]
    sig=(j*feed)**2
    shape=qp@y/(qp@qp)
    amp=sig*R**2
    out=dict(row,seed=r['seed'],selected=r['selected'],cut=cut,gamma=gamma,pt=pt,window=window,
             gain=feed.mean(),R=R.mean(),Rmin=min(R),AR=harmonic(x,R),raw=harmonic(x,sig),
             A_pair=harmonic(x,j**2),A=harmonic(x,amp),Aneg=harmonic(x,sig/G[:,0]**2),
             A300=harmonic(x,sig/G[:,int(round(.65/step))]**2),positive=G[:,v>=.015].min(),
             low=qp.min(),maximum=qp.max(),train=error(y,qp,mask),test=error(y,qp,~mask),
             total=error(y,qp,slice(None)),shape=error(y,qp*shape,slice(None)),
             gap_peak=v[v>.025][np.argmax(G[:,v>.025].mean(0))])
    if details:return out,dict(V=V,y=y,model=qp,train=mask,x=x,R=R,g0=sig,proxy=amp,J=j,feed=feed,G=G,axis=v)
    return out

def do_fit(args):
    model,c,g,nseeds=args
    data=train(model,c,g,seeds=range(nseeds))
    top=next(a for a in data if a['selected'])
    print(model.name,c,g,top['seed'],round(top['train'],5),flush=True)
    return data

def run(model,nseeds=4,nproc=3):
    import multiprocessing as mp
    grid=[(model,c,g,nseeds) for g in (.002,.004,.008) for c in (model.J,.055,.08)]
    calculate(model,.17,n=100)
    from bridge_limits import share_memory
    with share_memory(nproc), mp.get_context('fork').Pool(nproc) as pool:
        data=[r for group in pool.map(do_fit,grid) for r in group]
    save('contacts_'+model.name+'.csv',data)
    rows=[]
    for r in data:
        out=evaluate(model,r,.17,n=100,step=.0005)
        np.testing.assert_allclose(r['train'],out['train'],rtol=1e-7)
        rows.append(out)
        if r['selected']:
            print(model.name,r['cut'],r['gamma'],*[round(float(out[k]),5) for k in
                ['train','test','R','raw','AR','A_pair','A']],flush=True)
    save('checks_'+model.name+'.csv',rows)
    return data

def contacts(model):
    rows=list(csv.DictReader((OUT/('contacts_'+model.name+'.csv')).open()))
    ans=[{k:(x if k=='model' else float(x)) for k,x in r.items()} for r in rows]
    assert all(abs(model.J-r['J'])<1e-10 and abs(model.dJ-r['dJ'])<1e-10 for r in ans)
    return ans

def reference(model):
    return next(r for r in contacts(model) if r['selected'] and abs(r['cut']-model.J)<1e-10 and r['gamma']==.004)

if __name__=='__main__':
    import sys
    run(cluster_drive(int(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else 'Jpt'))

