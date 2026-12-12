"""Coherent weak tunneling limit, without an intrinsic spectral linewidth."""
if __name__ == '__main__':
    from bridge_limits import cap_memory
    cap_memory()

from response_model import calculate,tip,cluster_drive,save,P,Drive,OUT
import numpy as np
from functools import lru_cache

def harmonic(x,v):
    return 2*np.tensordot(v,x,axes=(-1,0))/np.sum(v,axis=-1)

def allowed(x,sig):
    # G_i -> G_i(1+delta_i), |delta_i| <= eps. Sharp sign threshold.
    pos=x[x>0]@sig[x>0]
    neg=-x[x<0]@sig[x<0]
    return (np.sqrt(pos)-np.sqrt(neg))/(np.sqrt(pos)+np.sqrt(neg))

def masses(H,high,p):
    j=H.energy
    lo=H.even[0,:,j==0].sum(0)*.5
    a=H.even[0][:,(j>0)&(j<=high)].sum(1)+lo
    b=H.even[0][:,j>0].sum(1)+lo
    # Use the actual spectral sum. The zero-T step used for contacts differs
    # slightly from the finite-temperature number equation.
    return a,b

def pair_kernel(h,t):
    # Simpson-like accuracy by linear interpolation in the sample histogram.
    # Contract the tip through a Hankel matrix by linear convolution.
    nm=h.M
    assert t.M==nm and h.step==t.step
    k=np.arange(2*nm+1,dtype=float)
    v=1/(np.maximum(k,1)*h.step)
    assert max(abs(t.odd[:,0,0]))==0 and np.max(abs(h.odd[:,:,0]))==0
    N=1<<(3*nm+1).bit_length()
    a=np.fft.irfft(np.fft.rfft(t.odd[:,0,::-1],N)*np.fft.rfft(v,N),N)[:,nm:2*nm+1]
    return np.einsum('ij,ikj->ik',a,h.odd)

def current(h,t,volt,sign=1):
    # Current histogram at positive |V|, zero-temperature occupied -> empty transitions.
    # Exact discrete convolution of one-particle measures. No self-energy or smoothing fit.
    k=round(volt/h.step)+2
    idx=sign*np.arange(k+1)
    a=h.even[:,:,h.M+idx].copy()
    b=t.even[:,:,t.M-idx].copy()
    a[:,:,0]*=.5;b[:,:,0]*=.5
    N=1<<(2*k+1).bit_length()
    return np.fft.irfft(np.fft.rfft(a,N)*np.fft.rfft(b,N),N)[:,:,:k+1]/h.step

def measure(H,T,windows=(.05,.025,.01),step=.0005,weights=(.5,),pair=None):
    x=H.phase_coordinate
    assert H.step==step and T.step==step
    if pair is None:pair=pair_kernel(H,T)[0]
    base=harmonic(x,pair**2)
    ip=current(H,T,.42)
    im=current(H,T,.42,sign=-1)
    # 0.1 nA divided by unscaled current at +15 mV.
    feed=ip[:,:,round(.015/step)]
    def mix(M,u):return (1-u)*M[0]+u*M[1]
    rows=[]
    for pol,data in ((1,ip),(-1,im)):
        for w in windows:
            idx=[round((.35+i*w)/step) for i in [-1,1]]
            G=(data[:,:,idx[1]]-data[:,:,idx[0]])/(2*w)
            for u in weights:
                v=mix(G,u)
                f=mix(feed,u)
                row=dict(bias=.35*pol,window=w,u=u,A_pair=base,min_feed=min(f),min_G=min(v))
                if min(v)>0 and min(f)>0:
                    R=10000*f/v
                    row.update(A=harmonic(x,(pair/v)**2),R=R.mean(),AR=harmonic(x,R),
                               raw=harmonic(x,(pair/f)**2))
                rows.append(row)
    return rows

def run(model,p=.17,n=100,L=10,h=1,mode='archive',step=.0005):
    row,H=calculate(model,p,n,L,h,mode,step)
    T=tip(model.J,.17,step)
    study=measure(H,T,step=step,weights=(.5,0.,.25,.75,1.))
    first=study[0]
    print(model.name,p,n,L,mode,'gap',round(row['gap'],5),'D',round(row['D'],5),
          'J2',round(first['A_pair'],5),'minG',round(first['min_G'],5),
          'A',round(first.get('A',np.nan),4),'R',round(first.get('R',np.nan),3),flush=True)
    return [dict(**row,**item) for item in study]

if __name__=='__main__':
    import sys
    m=cluster_drive(int(sys.argv[1]))
    print(m)
    save('pilot_'+m.name+'.csv',run(m))

