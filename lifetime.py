"""Re-evaluate the anomalous contraction using the broadened spectral functions.
A Hankel matrix-vector product becomes one FFT convolution. Thermal corrections
are separable outside the small corner where tanh differs from 1 in binary64.
"""
import numpy as np
from fit_junction import (sample,read,save,envelope,pair_basis,pair_value,uniform_tip,P)
from absolute_fit import mix,compose
from setpoint import line
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

KB=8.617333262e-5

def hankel(w,step):
    # All indices are positive. h[i+j] = 1 / ((i+j)*step), h[0]=0.
    m=len(w)
    h=np.zeros(2*m-1)
    h[1:]=1/(np.arange(1,len(h))*step)
    k=1<<(3*m-3).bit_length()
    f=np.fft.rfft(h,n=k)*np.fft.rfft(w[::-1],n=k)
    return np.fft.irfft(f,n=k)[m-1:2*m-1]

def thermal(energy,other,T):
    a=energy[:,None]
    b=other[None,:]
    if T==0:
        return np.divide(1.,a+b,out=np.zeros((len(a),len(other))),where=(a+b)>0)
    ua,ub=a/(2*KB*T),b/(2*KB*T)
    u,v=np.tanh(ua),np.tanh(ub)
    d=(b-a)*(a+b)
    w=np.divide(b*u-a*v,d,out=np.zeros_like(d),where=d!=0)
    diag=np.divide(u-ua*(1-u*u),2*a,out=np.zeros_like(u),where=a>0)
    return np.where(d!=0,w,diag)

def contract(s,t,step,T):
    assert t.ndim==1 and s.shape[-1]==len(t)
    assert abs(t[0])<1.e-12 and abs(s[:,0]).max()<1.e-12
    cold=s@hankel(t,step)
    if T==0:return cold
    n=min(len(t),round(43*KB*T/step)+2)
    z=np.arange(len(t))*step
    block=thermal(z[:n],z,T)-thermal(z[:n],z,0)
    # Low-energy rows and then the yet unaccounted low-energy columns.
    return cold+s[:,:n]@(block@t)+s[:,n:]@(t[:n]@block[:,n:])

def broaden(poles,gamma,step):
    # Area-preserving nodal half-axis broadening for signed coefficients.
    # These pole arrays have no mass at zero. Pad to the integration cutoff.
    m=poles.shape[-1]-1
    e=np.arange(1,m+1)*step
    weights=poles[...,1:]/((2/np.pi)*np.arctan(e/gamma))
    data=np.concatenate([-weights[...,::-1],poles[...,:1]*0,weights],axis=-1)
    n=1<<(2*data.shape[-1]-1).bit_length()
    u=np.fft.fftfreq(n)*n*step
    ker=gamma*step/np.pi/(u*u+gamma*gamma)
    output=np.fft.irfft(np.fft.rfft(data,n)*np.fft.rfft(ker),n)[...,m:2*m+1].copy()
    assert np.max(np.abs(output[...,0]))<1e-12
    output[...,0]=0
    return output

def broadened(h,c,g,r,maximum):
    E=h.energy[h.M:]
    l=1/(1+(E/c)**6)
    n=round(maximum/h.step)+1
    pad=lambda val:np.pad(val,((0,0),(0,n-len(E))))
    sharp=pad(h.odd[0]*l)
    wide=pad(h.odd[0]*(1-l)*(1-r))
    return broaden(sharp,g,h.step)+broaden(wide,.070,h.step)

def check(params):
    n,mode=params
    step=.00025 if n==160 else .0005
    r=read('absolute_choice.csv')[-1]
    J=read('spectral_fit.csv')[0]['J']
    pt,c,g,rs,rt,u,z=[r[k] for k in ('pt','cut','gamma','rs','rt','u','z')]
    assert z==1
    tip=uniform_tip(pt,J,step)
    T=mix(compose(tip,c,g,pt),z)
    K=pair_basis(tip,c)
    axis=np.arange(round(.35/step)+1)*step
    es=envelope(axis,r['os'],r['ds'])
    et=envelope(axis,r['ot'],r['dt'])
    x=-np.cos(np.pi*np.arange(10)/5)
    def frac(y):return 2*x@y/y.sum()
    cut=7.2
    tb=broadened(tip,c,g,rt,cut)[0]
    ts=tip.odd[0,0]*(1-rt*K[2])
    rows=[]
    for p in P:
        h,err=sample(p,n,step,mode)
        S=mix(compose(h,c,g),z)
        gain,G,volts=line(S,T,rs,rt,es,et,u,step)
        normal=G[:,-1]/gain
        sb=broadened(h,c,g,rs,cut)
        ss=h.odd[0]*(1-rs*K[2])
        ref=pair_value(h,K,rs,rt)[0]
        for temp in [0.,2.1]:
            for width,s,t in [(0.,ss,ts),(1.,sb,tb)]:
                for size in ([1.8,3.6,7.2] if width else [1.8]):
                    k=round(size/step)+1
                    a=s[:,:k].copy()
                    b=t[:k].copy()
                    if width:
                        a[:,-1]*=.5
                        b[-1]*=.5
                    j=contract(a,b,step,temp)
                    if width==temp==0:np.testing.assert_allclose(j,ref,rtol=1e-12)
                    population=np.tanh(np.arange(k)*step/(2*KB*temp)) if temp else np.ones(k)
                    eq=a@population
                    rows.append(dict(n=n,mode=mode,p=p,temperature=temp,broadened=int(width),
                                     maximum=size,A=frac((j/normal)**2),J2=frac(j**2),
                                     equal=frac(eq**2),mean=(((j/normal)**2).mean()),
                                     C=eq.mean(),junction=j.mean(),err=err))
    print(n,mode,np.round([r['A'] for r in rows if r['maximum']==7.2 and r['temperature']==2.1],6),flush=True)
    return rows

def run():
    tasks=[(100,'orbital'),(160,'orbital'),(160,'fixed'),(160,'orbital_only')]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as pool:
        rows=[r for item in pool.map(check,tasks) for r in item]
    save('lifetime.csv',rows)
if __name__=='__main__':run()
