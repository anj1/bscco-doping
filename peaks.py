"""Distinguish an effective d-wave amplitude from the separation of LDOS peaks."""
from projected import point,uniform,response,observables,save,P
from predictions import fitref
from calibrate import J0,Q0,PS
import numpy as np

def peaks(st,r,gamma=.004,eta=0):
    xi,d,E,f=point(st,0)[:4]
    # Search for local peaks near the gap rather than selecting far-away band edges.
    def peak(sign):
        weights=(1+sign*xi/E)*(1-eta+eta*f*f)/2
        step=5e-5
        edges=np.arange(0,E.max()+2*step,step)
        hist=np.bincount((E/step).astype(int).ravel(),weights.ravel(),minlength=len(edges)-1)
        hist2=np.bincount((E/step).astype(int).ravel(),
                   ((1-sign*xi/E)*(1-eta+eta*f*f)/2).ravel(),minlength=len(edges)-1)
        t=edges[:-1]+step/2
        def spectral(s):
            return (hist/((s-t)**2+gamma**2)+hist2/((s+t)**2+gamma**2)).sum()
        grid=np.arange(.45*st['gap'],1.50*st['gap'],.00025)
        y=np.array([spectral(v) for v in grid])
        idx=np.where((y[1:-1]>y[:-2])&(y[1:-1]>y[2:]))[0]+1
        if len(idx)==0: return np.nan,np.nan
        i=idx[y[idx].argmax()]
        e=sign*(grid[i]+.000125*(y[i-1]-y[i+1])/(y[i-1]+y[i+1]-2*y[i]))
        h=.00005
        energies=(e-h,e,e+h,.35)
        o=observables(st,r,gamma=gamma,energies=energies,filters=(eta,))[0]
        l,m,u=[o['N'+str(t)] for t in energies[:3]]
        a,c=[o['dN'+str(t)] for t in (e-h,e+h)]
        if u+l>=2*m: return np.nan,np.nan
        return e,-.5*h*(c-a)/(u+l-2*m)
    e1,v1=peak(1)
    e2,v2=peak(-1)
    return (e1-e2)/2,(v1-v2)/(e1-e2)

def run():
    shift,dj,eta=fitref()
    rows=[]
    for n in [192,384]:
        for p in sorted(set(P+PS)):
            st=uniform(n,p,J0)
            r=response(st,Q0,shift,dj)
            for gamma in [.004,.008]:
                for u in [0,1]:
                    e,v=peaks(st,r,gamma,u)
                    rows.append(dict(n=n,p=p,gamma=gamma,filter=u,peak=e,Apeak=v,gap=st['gap'],Agap=r['dgap']/st['gap']))
        save('peaks.csv',rows)
if __name__=='__main__': run()
