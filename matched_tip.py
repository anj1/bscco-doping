"""Matched-composition tip. Test the absolute fit using the separate S7 maps.
Only the reference concentration is used while fitting. Trials with pair=0
withhold both the measured pair harmonic and the Josephson channel itself.
"""
import numpy as np
import multiprocessing as mp
from functools import lru_cache
from fit_junction import (sample,read,save,uniform_tip,measured,envelope,pair_basis,
                          pair_value,parameters,conv,P)
from absolute_fit import compose,channel,mix
from defect_test import table
from setpoint import line,diagnostics

def low_reference():
    t=table('low_bias')
    a=t[(t['topograph']==0)&(t['width']==.15)]
    volts=a['V'][::2]
    mean=a['mean'].reshape(-1,2).mean(1)
    amp=a['absA'].reshape(-1,2).mean(1)/mean
    X=np.stack([np.ones(len(volts)),(volts/.015)**2],axis=1)
    coef=np.linalg.lstsq(X,mean,rcond=None)[0]
    charge=.015*(coef[0]+coef[1]/3)
    return volts,mean,amp,charge

def harmonic(y):
    x=-np.cos(2*np.pi*np.arange(y.shape[0])/y.shape[0])
    return 2*x@y/y.sum(0)

def mix_width(st,b):
    # Convex mixture of a uniform and a spatially modulated lifetime spectrum.
    q=st[int(np.sign(b))]
    t=st[0]
    return {k:tuple(c+abs(b)*(d-c) for c,d in zip(t[k],q[k])) for k in [-1,1]}

def sample_set(h,c,g):
    x=-np.cos(2*np.pi*np.arange(h.L)/h.L)
    return {i:compose(h,c,(g*(1+.6*i*x))[None,:,None]) for i in [-1,0,1]}

def optimize(loss,seed,start):
    rng=np.random.default_rng(seed)
    pop=rng.uniform(0,1,(24,len(start)))
    pop[0]=start
    pop[1:5]=np.clip(start+.2*rng.normal(size=(4,len(start))),0,1)
    scores=np.array([loss(v) for v in pop])
    for turn in range(34):
        lead=pop[scores.argmin()].copy()
        for i in range(len(pop)):
            a,b,c=rng.choice(len(pop),3,replace=False)
            trial=(pop[a] if turn%4==0 else lead)+.6*(pop[b]-pop[c])
            z=np.clip(np.where(rng.random(len(start))<.8,trial,pop[i]),0,1)
            s=loss(z)
            if s<scores[i]:scores[i],pop[i]=s,z
    z=pop[scores.argmin()].copy()
    v=loss(z)
    for delta in [.075,.03,.015,.006,.003,.0015,.0006]:
        for _ in range(3):
            improve=False
            for d in np.eye(len(start))[rng.permutation(len(start))]*delta:
                for r in [1,-1]:
                    q=np.clip(z+r*d,0,1)
                    score=loss(q)
                    if score<v:
                        z,v=q,score
                        improve=True
            if not improve:break
    return z

def objective_setup(task):
    index,cut,gamma,Jt,scale,pair=task
    h=hist
    s0=sets[cut,gamma]
    t=compose(tips[Jt],cut,gamma,.17)
    K=kernels[Jt,cut]
    step=.0005
    V,y,ax,train=measured(step)
    grid=np.r_[-ax[:0:-1],ax]
    low,signal,amp,charge=low_reference()
    low_id=np.rint(low/step).astype(int)
    current=.1 if scale==100 else charge
    target=read('absolute.csv')[0]['mean']
    dg=table('digitized')
    AR=dg[(dg['panel']=='R')&(dg['common']==1)&(dg['trim']==0)&(dg['width']==.15)]['A'][0]
    idx=np.arange(31)
    # Precompute a finite convolution stencil for the four low voltages.
    l=low_id[None,:]-idx[:,None]
    w=np.where(l<0,0,np.where((l==0)|(idx[:,None]==0),.5,1))*step
    def evaluate(q,full=False):
        rs,rt,os,ot,ds,dt,u=parameters(q[:7])
        zs,zt,b=q[7],q[8],q[9]*2-1
        es=envelope(ax,os,ds)
        et=envelope(ax,ot,dt)
        def sn(sign):
            a=channel(s0[0][sign],es,rs,zs)
            t=channel(s0[int(np.sign(b))][sign],es,rs,zs)
            return a+abs(b)*(t-a)
        S=sn(1)
        T=channel(t[-1],et,rt,zt)
        def val(v):return (1-u)*v[0]+u*v[1]
        ip=val(np.trapezoid(S[0,:,:,:31]*T[0,:,:,30::-1],dx=step,axis=-1))
        gain=current/ip
        # Setpoint-normalized normal spectrum at +350 mV and at four low biases.
        N=val(S[0,:,:,0]*T[0,:,:,-1]+np.trapezoid(T[0]*S[1,:,:,::-1],dx=step,axis=-1))
        coef=T[0][:,:,l]*w[None,None,:,:]
        gl=val(S[0,:,:,0,None]*T[0][:,:,low_id]+
               (S[1,:,:,:31,None]*coef).sum(2))*gain[:,None]
        def avg(a):return (a*gain[None,None,:,None]).mean(2,keepdims=True)
        gp=val(conv(avg(S),T,step)) [0]
        gm=val(conv(avg(sn(-1)),channel(t[1],et,rt,zt),step))[0]
        spec=np.interp(V,grid,np.r_[gm[:0:-1],gp])
        R=1000/(gain*N)
        j=pair_value(h,K,rs,rt)[0]
        A=harmonic((j/N)**2)
        raw=harmonic((j*gain)**2)
        ar=harmonic(R)
        minimum=min(spec.min(),(N*gain).min())
        e=lambda m:np.linalg.norm((spec-y)[m])/np.linalg.norm(y[m])
        level=np.linalg.norm(gl.mean(0)-signal)/np.linalg.norm(signal)
        delta=np.linalg.norm(harmonic(gl)-amp)/2
        # Diagnostic loss. A common fractional scale, including low-bias harmonics.
        score=e(train)**2+(R.mean()/target-1)**2+level**2+9*delta**2+9*(ar-AR)**2
        if pair:score+=25*(A-.119)**2
        if minimum<10:score+=1+(10-minimum)*.05
        if full:
            return dict(index=index,cut=cut,gamma=gamma,Jt=Jt,scale=scale,current=current,pair=pair,
                        rs=rs,rt=rt,os=os,ot=ot,ds=ds,dt=dt,u=u,zs=zs,zt=zt,b=b,
                        score=score,R=R.mean(),A=A,raw=raw,AR=ar,train=e(train),test=e(~train),
                        error=e(slice(None)),level=level,delta=delta,minimum=minimum,
                        **{f'g{i}':v for i,v in enumerate(gl.mean(0))},
                        **{f'a{i}':v for i,v in enumerate(harmonic(gl))})
        return score
    return evaluate

def fit_one(task):
    loss=objective_setup(task)
    z=optimize(loss,349501+task[0]//2,np.array([.3,.8,.2,.8,.05,.21,.02,.85,.95,.15]))
    r=loss(z,True)
    print(task,*[round(float(r[k]),4) for k in ('score','A','R','raw','AR','error','level','delta')],flush=True)
    return r

def fit():
    global hist,sets,tips,kernels
    hist,_=sample(.17,100,.0005,'orbital')
    J=read('spectral_fit.csv')[0]['J']
    js=[.060,J,.077]
    cuts=[.045,.055,.070]
    widths=[.002,.004]
    sets={(c,g):sample_set(hist,c,g) for c in cuts for g in widths}
    tips={j:uniform_tip(.17,j,.0005) for j in js}
    kernels={(j,c):pair_basis(tips[j],c) for j in js for c in cuts}
    tasks=[(i,*r) for i,r in enumerate((c,g,j,s,a) for c in cuts for g in widths
                                       for j in js for s in [78,100] for a in [0,1])]
    rows=[]
    with mp.get_context('fork').Pool(6) as pool:
        for r in pool.imap(fit_one,tasks):
            rows.append(r)
            save('matched_train.csv',rows)
    choice=[]
    for scale in [78,100]:
        for pair in [0,1]:
            candidates=[r for r in rows if r['scale']==scale and r['pair']==pair and r["minimum"]>=10]
            choice.append(min(candidates,key=lambda r:r['score']))
    save('matched_choice.csv',choice)

if __name__=='__main__': fit()
