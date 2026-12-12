"""One physical scale across the entire SIS sweep and the +350 mV resistance."""
import multiprocessing as mp
from functools import lru_cache
import numpy as np
from fit_junction import (components,measured,uniform_tip,sample,pair_basis,parameters,
                          minimize,pair_value,save,read,waves,conv,envelope)

def compose(h,cut,gamma,pt=None):
    a=components(h,cut,gamma,pt)
    b=components(h,cut,gamma,pt,nodal=True)
    return {k:(a[k][0],a[k][1],b[k][0]-a[k][0],b[k][1]-a[k][1],a[k][2]) for k in [-1,1]}

def shape(s,z,r):
    return s[0]+r*s[1]+z*(s[2]+r*s[3])

def channel(s,e,r,z):
    return shape(s,z,r)+r*s[4]*np.array(e)[:,None,None,:]

def mix(s,z):
    return {k:(t[0]+z*t[2],t[1]+z*t[3],t[4]) for k,t in s.items()}

def at_setpoint(S,T,es,et,rs,rt,u,z,axis,V):
    # Compute I(15 mV) before feedback. Normalize each site to 0.1 nA,
    # then average. Apply the same gain to the pair amplitude.
    step=axis[1]
    j=round(.015/step)
    A=channel(S[1],es,rs,z)
    B=channel(T[-1],et,rt,z)
    I=np.trapezoid(A[0,:,:,:j+1]*B[0,:,:,j::-1],dx=step,axis=-1)
    gain=.1/((1-u)*I[0]+u*I[1])
    v=A[0,:,:,:1][:,:,0]*B[0,:,:,-1]+np.trapezoid(B[0]*A[1,:,:,::-1],dx=step,axis=-1)
    norm=(1-u)*v[0]+u*v[1]
    def avg(a):return (a*gain[None,None,:,None]).mean(2,keepdims=True)
    plus=conv(avg(A),B,step)
    minus=conv(avg(channel(S[-1],es,rs,z)),channel(T[1],et,rt,z),step)
    curve=np.concatenate([minus[:,0,:0:-1],plus[:,0]],axis=1)
    grid=np.concatenate([-axis[:0:-1],axis])
    spec=np.interp(V,grid,(1-u)*curve[0]+u*curve[1])
    return norm,gain,spec

def one_fit(args):
    i,pt,cut,gamma,weight=args
    V,y,axis,train=measured(.0005)
    x=-np.cos(2*np.pi*np.arange(10)/10)
    S=bases[cut,gamma]
    T=compose(tips[pt],cut,gamma,pt)
    K=kernels[pt,cut]
    def objective(q,full=False):
        rs,rt,os,ot,ds,dt,u=parameters(q[:7])
        z=q[7]
        es=envelope(axis,os,ds)
        et=envelope(axis,ot,dt)
        N,gain,spectrum=at_setpoint(S,T,es,et,rs,rt,u,z,axis,V)
        j=pair_value(ref_data,K,rs,rt)[0]
        frac=lambda a:2*x@a/a.sum()
        A=frac((j/N)**2)
        R=1000/(gain*N)
        g=frac((j*gain)**2)
        minimum=min(min(spectrum),min(gain*N))
        er=lambda m:np.linalg.norm((spectrum-y)[m])/np.linalg.norm(y[m])
        score=er(train)**2+weight*(A-.119)**2+(R.mean()/target-1)**2
        if minimum<=0:score+=1+.05*abs(minimum)
        if full:
            return dict(index=i,pt=pt,cut=cut,gamma=gamma,weight=weight,rs=rs,rt=rt,os=os,ot=ot,ds=ds,
                        dt=dt,u=u,z=z,score=score,Aref=A,R=R.mean(),raw=g,AR=frac(R),G350=(gain*N).mean(),
                        minimum=minimum,train=er(train),test=er(~train),error=er(slice(None)))
        return score
    q,_=minimize(objective,927534+i,extra=True)
    row=objective(q,True)
    print(i,*[round(float(row[k]),4) for k in ['score','Aref','R','raw','AR','train','test','error']],flush=True)
    return row

def run():
    global ref_data,tips,bases,kernels,target
    target=read('absolute.csv')[0]['mean']
    ref_data,_=sample(.17,100,.0005)
    J=read('spectral_fit.csv')[0]['J']
    tips={p:uniform_tip(p,J,.0005) for p in [.13,.17,.21,.25]}
    grid=[(cut,gamma) for cut in [.055,.08] for gamma in [.002,.004,.008]]
    bases={(cut,gamma):compose(ref_data,cut,gamma) for cut,gamma in grid}
    kernels={(p,c):pair_basis(t,c) for p,t in tips.items() for c in [.055,.08]}
    tasks=[(i,*k) for i,k in enumerate((pt,c,g,w) for c,g in grid for pt in tips for w in [0,25])]
    results=[]
    with mp.get_context('fork').Pool(4) as pool:
        for row in pool.imap(one_fit,tasks):
            results.append(row)
            save('absolute_train.csv',results)
    choices=[]
    for weight in [0,25]:
        valid=[r for r in results if r['weight']==weight and r['minimum']>0]
        choices.append(min(valid,key=lambda a:a['score']))
    save('absolute_choice.csv',choices)
if __name__=='__main__':run()
