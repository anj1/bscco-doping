"""Finite-Q interventions and a projected spectral sum-rule extension."""
from calibrate import *
from projected import observables
from math import gamma as Gamma

def fitref(n=384):
    states={p:uniform(n,p,J0) for p in PS}
    shift,dj=calibrate(states,Q0)
    s=states[.17]
    obs=observables(s,response(s,Q0,shift,dj))
    eta=np.linspace(0,1,10001)
    eta=eta[np.argmin(abs(mixture(obs,eta)[0]-.119))]
    return shift,dj,eta

def spectrum(st,r,energy=.14*1.04,shape=3,gamma=.05,scale=1.195):
    p,z,dp=st['p'],st['z'],r['D']
    v=np.arange(10,31)/100
    es=[float(e) for e in np.r_[-v,v,.35]]
    a=observables(st,r,gamma=gamma,energies=es,filters=(0,))[0]
    occ,docc,emp,demp=(np.array([a[k+str(float(i))] for i in u])*z for k,u in
                        [('N',-v),('dN',-v),('N',v),('dN',v)])
    # Per spin, Z*(1+p)/2=p and the missing occupied weight is R.
    R=(1-p)*(1-z)/2
    theta=scale/shape
    tail=R*v**(shape-1)*np.exp(-v/theta)/(Gamma(shape)*theta**shape)
    dln=-dp*(1/(1-p)+2/(1+p)**2/(1-z))
    for mode in ('coherent','static','moving'):
        if mode=='coherent':
            o,do=occ,docc
        else:
            o=occ+tail
            do=docc+tail*(dln+(energy/scale if mode=='moving' else 0)*(shape-v/theta))
        for part in [slice(None),slice(0,11),slice(10,21)]:
            def m(y): return np.trapezoid(y[part],v[part])
            yield dict(p=p,mode=mode,shape=shape,scale=scale,energy=energy,gamma=gamma,
                       low=min(v[part]),high=max(v[part]),ratio=m(o)/m(emp),
                       A=m(do)/m(o)-m(demp)/m(emp),D=dp,R=R,
                       lower=(1-p)/2,addition=z*(1+p)/2)

def localA(st,eta,r):
    return mixture(observables(st,r),eta)[0]

def run():
    shift,dj,eta=fitref()
    rows=[]
    spectra=[]
    for p in P:
        st=uniform(384,p,J0)
        r=response(st,Q0,shift,dj)
        dp=r['D']
        a=localA(st,eta,r)
        # Hold the density wave at zero with a compensating scalar potential
        direct=response(st,Q0,dJ=dj,force=0)
        density=response(st,Q0,hop=0,force=dp)
        ad=localA(st,eta,direct)
        ac=localA(st,eta,density)
        assert abs(a-ad-ac)<1e-10
        au=localA(st,eta,response(st,0,hop=0,force=dp))
        obs=observables(st,r)
        _,raw,dG,F=mixture(obs,eta)
        # Enforce the Slezak spectral constraint across the whole series.
        def induced(t):
            return response(st,Q0,shift,t)['dgap']/st['gap']
        b=induced(0)
        dj2=(-.045-b)/(induced(1)-b)
        clamp=response(st,Q0,shift,dj2)
        rows.append(dict(p=p,D=dp,A=a,raw=raw,normal=dG,F=F,uniform=au,
                         direct=ad,density=ac,clamp_A=localA(st,eta,clamp),
                         clamp_D=clamp['D'],clamp_dJ=dj2,eta=eta,shift=shift,dJ=dj,
                         gap=st['gap'],gapfrac=r['dgap']/st['gap']))
        # Use lower resolution just for spectral scans
        ss=uniform(144,p,J0)
        rr=response(ss,Q0,shift,dj)
        for shape,energy in [(3,.14*1.04),(2,.14*1.04),(4,.14*1.04),(3,.18),(3,.10)]:
            spectra.extend(spectrum(ss,rr,energy=energy,shape=shape))
    save('prediction.csv',rows)
    save('sideband.csv',spectra)

if __name__=='__main__':run()
