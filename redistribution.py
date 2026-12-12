"""Two-electrode spectra with redistributed high-energy pole weight.

Freeze the fitted superconducting Hamiltonian. Fit only the contact on the
representative SIS trace, then optionally enforce the Josephson reference.
"""
import numpy as np
from contact import observe, uniform_tip, kernel, predict, read, save, P
import math

def envelope(x,onset,decay):
    beta=1/decay
    alpha=1/onset
    norm=beta*(beta+alpha)*(beta+2*alpha)/(2*alpha**2)
    t=np.exp(-alpha*x)
    v=norm*np.exp(-beta*x)*(1-t)
    return v*(1-t),v*((beta+2*alpha)*t-beta)

def folded(a,gamma,h,n):
    # Reflection preserves the area on each physical half-axis.
    m=a.shape[-1]-1
    b=np.concatenate([a[...,1:][...,::-1],2*a[...,:1],a[...,1:]],axis=-1)
    length=2*b.shape[-1]
    T=np.fft.rfft(b,n=length)
    w=np.fft.fftfreq(length)*length*h
    ker=gamma/np.pi/(w*w+gamma**2)
    def calc(k):return np.fft.irfft(T*np.fft.rfft(k),n=length)[...,m:m+n+1].copy()
    return calc(ker),calc(-2*w*ker/(w*w+gamma**2))

def nodal_broaden(a,gamma,h,n):
    # On u>=0 the difference of the two Lorentzians has integral
    # (2/pi)*atan(epsilon/gamma). Normalize before convolution.
    m=a.shape[-1]-1
    u=np.arange(1,m+1)*h
    pos=a[...,1:]/(2/np.pi*np.arctan(u/gamma))
    b=np.concatenate([-pos[...,::-1],0*a[...,:1],pos],axis=-1)
    length=2*b.shape[-1]
    T=np.fft.rfft(b,n=length)
    w=np.fft.fftfreq(length)*length*h
    ker=gamma/np.pi/(w*w+gamma*gamma)
    def calc(k):return np.fft.irfft(T*np.fft.rfft(k),n=length)[...,m:m+n+1].copy()
    e=np.arange(n+1)*h
    q=e**2+gamma**2
    v=calc(ker)+a[...,:1]*2*gamma**2*e/q**2
    d=calc(-2*w*ker/(w*w+gamma**2))+a[...,:1]*2*gamma**2*(gamma**2-3*e**2)/q**3
    assert v.min()>-1e-10
    return v,d

def sideband(z,x,E,shift):
    p=z/(2-z)
    th=(1.195-shift*x)[:,None]/3
    R=(1-p[:,None])*(1-z[:,None])/2
    w=R*np.exp(-E/th)/(2*th**3)
    w=np.stack([E*E*w,(2*E-E**2/th)*w])
    roll=lambda k:np.roll(w,k,axis=1)+np.roll(w,-k,axis=1)
    return np.stack([w,roll(1)/8,3*w/32+3*roll(2)/128],axis=1)

def base(h,cut,gamma,pt=None,shift=.179,transfer=1,wide=.070,nodal=False):
    broaden=nodal_broaden if nodal else folded
    n=round(getattr(h,'vmax',.35)/h.step)
    E=h.energy[h.M:h.M+n+1]
    weight=h.even if pt is None else h.even*2*pt/(1+pt)
    z=weight[0].sum(1)
    x=getattr(h,'phase_coordinate',-np.cos(2*np.pi*np.arange(h.L)/h.L)) if pt is None else np.zeros(1)
    b=sideband(z,x,E,shift)
    output={}
    for k in [-1,1]:
        idx=h.M+k*np.arange(h.M+1)
        # Reduce the high-energy coherent residue for both Green functions.
        r=1/(1+(h.energy[idx]/cut)**6)
        w=weight[:,:,idx].copy()
        w[:,:,0]*=.5
        v,d=broaden(w*r,gamma,h.step,n)
        if transfer<1:
            u,du=broaden(w*(1-r)*(1-transfer),wide,h.step,n)
            v+=u
            d+=du
        if k<0:
            v+=b[0]
            d+=b[1]
        rem=transfer*(w*(1-r)).sum(2)
        assert rem.min()>=0
        output[k]=v,d,rem[:,:,None]
    return output

def augment(params,en):
    v,d,r=params
    b,db=en
    return v+r*b,d+r*db

def conv(s,t,step):
    """Positive-axis derivative on either side, including the boundary term."""
    S,D=s
    n=S.shape[-1]
    length=1<<math.ceil(math.log2(2*n))
    T=t[0]
    C=np.fft.irfft(np.fft.rfft(T,n=length)*np.fft.rfft(D,n=length),n=length)[...,:n]
    return S[...,:1]*T+step*(C-.5*(T[...,:1]*D+T*D[...,:1]))

def value(s,t,step):
    S,D=s
    T=t[0]
    return S[...,:1][...,0]*T[...,-1]+np.trapezoid(T*D[...,::-1],dx=step,axis=-1)

def contact_fit(x,pair,B,profile,target,tag):
    # Solve for relative contact intensities by projecting the unconstrained
    # best fit onto feasible mixing intervals.
    tried=np.linspace(.01,.99,197)
    v=B.reshape(2,-1)
    vals=tried[:,None]
    good=((1-vals)*v[0]+vals*v[1]).min(1)>0
    good&=((1-vals)*profile[0]+vals*profile[1]).min(1)>0
    if not np.any(good):return []
    u=tried[good]
    ref=predict(pair[.17],B[:,3],x,u)
    # Relative squared residual for one optimal positive gain at every mixing ratio.
    z=np.stack([1-u,u],axis=1)
    a=z@(profile@target)
    b=((z@(profile@profile.T))*z).sum(1)
    error=np.sqrt(np.maximum(0,1-a*a/(b*(target@target))))
    results=[]
    a12=predict(pair[.12],B[:,0],x,u)
    a21=predict(pair[.21],B[:,5],x,u)
    for method,allowed in [('spectral',np.ones(len(u),bool)),('joint',abs(ref-.119)<=.0308),
                           ('central',abs(ref-.119)<=.0015)]:
        if not allowed.any(): continue
        i=np.argmin(np.where(allowed,error,np.inf))
        eta=u[i]
        curve=z[i]@profile*(a[i]/b[i])
        row=dict(method=method,**tag,eta=eta,error=error[i],scale=a[i]/b[i],minA=ref.min(),maxA=ref.max())
        for j,p in enumerate(P):
            row[f'A{round(p*100)}']=predict(pair[p],B[:,j],x,eta)[0]
        row.update(N=int(allowed.sum()),Nreverse=int(((a12*a21<0)&allowed).sum()),
                   min12=min(a12[allowed]),min21=min(a21[allowed]),
                   max12=max(a12[allowed]),max21=max(a21[allowed]),
                   best_reverse=min(error[allowed & (a12*a21<0)],default=np.nan))
        results.append((row,curve))
    return results

def run(n=100,transfers=(1.,),label="redistributed"):
    step=.0005 if n==100 else .00025
    J,x,states=observe(n,step)
    trace=read('sis_trace.csv')
    vt=trace['V']
    y=trace['G']
    volt=step*np.arange(round(.35/step)+1)
    tips={p:uniform_tip(p,J,step) for p in [.13,.17,.21,.25]}
    records=[]
    bank=[]
    best={}
    for cut,transfer in [(a,f) for a in [.055,.08,.12,.18] for f in transfers]:
        red=1-transfer+transfer/(1+(tips[.17].energy[tips[.17].M:]/cut)**6)
        kernels={}
        for pt,t in tips.items():
            orig=t.odd
            t.odd=t.odd*red
            kernels[pt]=kernel(t)
            t.odd=orig
        pair={pt:{p:np.einsum('ijk,ik->ij',a.odd*red,K) for p,a in states.items()} for pt,K in kernels.items()}
        for gamma in [.002,.004,.008]:
            S={p:base(state,cut,gamma,transfer=transfer) for p,state in states.items()}
            T={pt:base(tip,cut,gamma,pt,transfer=transfer) for pt,tip in tips.items()}
            for onset in [.025,.06,.12]:
                for decay in [.10,.20,.40,.80]:
                    en=envelope(volt,onset,decay)
                    splus={p:augment(s[1],en) for p,s in S.items()}
                    sminus=augment(S[.17][-1],en)
                    for pt,t in T.items():
                        tminus,tplus=augment(t[-1],en),augment(t[1],en)
                        G=np.stack([value(s,tminus,step) for s in splus.values()],axis=1)
                        sp=conv(splus[.17],tminus,step)
                        sm=conv(sminus,tplus,step)
                        np.testing.assert_allclose(sp[:,:,-1],G[:,3],atol=1.e-11)
                        curve=np.concatenate([sm[:,:,1:][:,:,::-1],sp],axis=2).mean(1)
                        grid=np.r_[-volt[:0:-1],volt]
                        profile=np.stack([np.interp(vt,grid,b) for b in curve])
                        for m in [0,1]:
                            tag=dict(n=n,transfer=transfer,cut=cut,gamma=gamma,onset=onset,decay=decay,pt=pt,m=m)
                            Jp={p:q[m] for p,q in pair[pt].items()}
                            cases=contact_fit(x,Jp,G[m:m+2],profile[m:m+2],y,tag)
                            if cases:
                                bank.append(np.concatenate([np.stack(list(Jp.values())).ravel(),G[m:m+2].ravel(),profile[m:m+2].ravel()]))
                            for row,fit in cases:
                                row['entry']=len(bank)-1
                                tail=abs(vt)>.15
                                row['tail']=np.linalg.norm((fit-y)[tail])/np.linalg.norm(y[tail])
                                records.append(row)
                                key=row['method']
                                if key not in best or row['error']<best[key][0]['error']:best[key]=(row,fit)
            if records: save(f'{label}{n}.csv',records)
            print(cut,gamma,len(records),{k:round(t[0]['error'],4) for k,t in best.items()},flush=True)
    np.save(f'results/{label}{n}_contact.npy',np.array(bank))
    for entry in best.values(): print(entry[0],flush=True)
    cols={'V':vt,'observed':y,**{key:v[1] for key,v in best.items()}}
    save(f'sis_{label}{n}.csv',[dict(zip(cols,row)) for row in zip(*cols.values())])
if __name__=='__main__':
    import sys
    n=int(sys.argv[1]) if len(sys.argv)>1 else 100
    if 'partial' in sys.argv: run(n,(.2,.4,.6,.8),'partial')
    else: run(n)
