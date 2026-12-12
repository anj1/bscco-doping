"""Spectral cross-check with a common two-channel contact on two bilayers."""
import numpy as np
from contact import observe,uniform_tip,kernel,conductance,predict,P,read,save

def broad(h,cut,lo,hi,pt=None,shift=.179):
    """Two Lorentzians per eigenmode, crossover at an energy cut.
    Add the unfiltered local occupied sideband including its geometric filters.
    """
    E=h.energy
    if pt is None:
        z=h.even[0].sum(1)
        p=z/(2-z)
        w=h.even
        x=-np.cos(2*np.pi*np.arange(h.L)/h.L)
    else:
        p=np.array([pt])
        z=2*p/(1+p)
        w=h.even*z[0]
        x=np.zeros(1)
    N=len(E)
    n=round(.4/h.step)
    t=np.fft.fftfreq(2*N)*2*N*h.step
    window=slice(h.M-n,h.M+n+1)
    def conv(weights,width):
        func=width/np.pi/(t*t+width*width)
        gfunc=-2*t*func/(t*t+width*width)
        trans=np.fft.rfft(weights,n=2*N)
        def apply(v):
            return np.fft.irfft(trans*np.fft.rfft(v),n=2*N)[:,:,window].copy()
        return np.array([apply(func),apply(gfunc)])
    L=1/(1+(E/cut)**6)
    vals=conv(w*L,lo)+conv(w*(1-L),hi)
    # Local incoherent band. Convolve sites with squared real-space f^m coefficients.
    R=(1-p)*(1-z)/2
    u=np.maximum(0,-E[window])
    th=(1.195-x*shift)[:,None]/3
    inc=R[:,None]*np.exp(-u/th)/(2*th**3)
    a=np.array([u*u*inc,(u*u/th-2*u)*inc])
    sides=lambda v,j:np.roll(v,j,axis=1)+np.roll(v,-j,axis=1)
    vals[:,0]+=a
    vals[:,1]+=sides(a,1)/8
    vals[:,2]+=3*a/32+3*sides(a,2)/128
    return vals

def spectrum(S,T,step):
    # dI/dV from the exact derivative of a one-sided convolution.
    n=S.shape[-1]//2
    def half(k):
        axis=n+k*np.arange(n+1)
        B=S[0][:,:,axis]
        D=k*S[1][:,:,axis]
        A=T[0][:,:,2*n-axis]
        filt=np.fft.rfft(A,n=2*n+2)
        out=np.fft.irfft(filt*np.fft.rfft(D,n=2*n+2),n=2*n+2)[:,:,:n+1]
        out-=.5*(A[:,:,:1]*D+A*D[:,:,:1])
        return B[:,:,:1]*A+step*out
    return np.concatenate([half(-1)[:,:,:0:-1],half(1)],axis=2)

def optimize(A,y):
    """Minimize normalized squared residual using two positive channels."""
    w=A.T@A
    q=A.T@y
    u=np.linalg.solve(w,q)
    if min(u)<0:
        r=np.maximum(q,0)/w.diagonal()
        j=np.argmax(q*r)
        u=np.eye(2)[j]*r[j]
    if u.sum()==0: return np.nan,np.inf,0
    b=u/u.sum()
    err=np.linalg.norm(A@u-y)/np.linalg.norm(y)
    return b[1],err,u.sum()

def run(n=100):
    step=.00025 if n==100 else .000125
    J,x,data=observe(n,step)
    trace=read('sis_trace.csv')
    vt=trace['V']
    y=trace['G']
    tps=[.13,.17,.21,.25]
    tips={pt:uniform_tip(pt,J,step) for pt in tps}
    kernels={pt:kernel(v) for pt,v in tips.items()}
    pair={pt:{p:np.einsum('ijk,ik->ij',a.odd,K) for p,a in data.items()} for pt,K in kernels.items()}
    grid=np.linspace(.0001,.9999,2001)
    results=[]
    cache={}
    for cut in [.06,.10,.15]:
        for hi in [.07,.15,.30]:
            for lo in [.002,.005,.010]:
                # Low-energy coherent part gives way to the wider band at 'cut'.
                args=cut,lo,hi
                samples={p:broad(b,*args) for p,b in data.items()}
                for pt in tps:
                    tip=broad(tips[pt],*args,pt=pt)
                    ref=spectrum(samples[.17],tip,step)
                    volt=step*(np.arange(ref.shape[-1])-ref.shape[-1]//2)
                    G={p:conductance(s,tip,step,.35) for p,s in samples.items()}
                    np.testing.assert_allclose(ref[:,:,np.argmin(abs(volt-.35))],G[.17],atol=1e-12)
                    avg=ref.mean(1)
                    profile=np.array([np.interp(vt,volt,u) for u in avg])
                    for m in [0,1]:
                        v=np.stack([a[m:m+2] for a in G.values()],axis=1).reshape(2,-1)
                        valid=grid[np.min((1-grid[:,None])*v[0]+grid[:,None]*v[1],axis=1)>0]
                        if len(valid)==0: continue
                        a=predict(pair[pt][.17][m],G[.17][m:m+2],x,valid)
                        A=profile[m:m+2].T
                        u,err,scale=optimize(A,y)
                        sel=valid[np.argmin(abs(a-.119))]
                        for tag,eta in [('spectrum',u),('reference',sel)]:
                            if not np.isfinite(eta): continue
                            eta=float(np.clip(eta,valid[0],valid[-1]))
                            z=A@np.array([1-eta,eta])
                            if min(z)<=0: continue
                            scale=z@y/(z@z)
                            fit=scale*z
                            de=np.linalg.norm(fit-y)/np.linalg.norm(y)
                            tails=abs(vt)>=.15
                            d_tail=np.linalg.norm((fit-y)[tails])/np.linalg.norm(y[tails])
                            record=dict(n=n,case=tag,pt=pt,cut=cut,lo=lo,hi=hi,m=m,eta=eta,
                                        scale=scale,error=de,tail=d_tail,raw_error=err,
                                        low=a.min(),high=a.max(),minimum=min(z))
                            for p in P:
                                record[f'A{round(p*100)}']=predict(pair[pt][p][m],G[p][m:m+2],x,eta)[0]
                            cache[len(results)]=fit
                            results.append(record)
                print(cut,hi,lo,len(results),flush=True)
                if results: save(f'junction{n}.csv',results)
    profiles={'V':vt,'observed':y}
    for tag in ['spectrum','reference']:
        choices=[j for j,a in enumerate(results) if a['case']==tag and (tag=='spectrum' or abs(a['A17']-.119)<.001)]
        if not choices: continue
        best=min(choices,key=lambda j:results[j]['error'])
        profiles[tag]=cache[best]
        print(results[best],flush=True)
    save(f'sis_fit{n}.csv',[dict(zip(profiles,u)) for u in zip(*profiles.values())])
if __name__=='__main__':
    import sys
    run(int(sys.argv[1]) if len(sys.argv)>1 else 100)
