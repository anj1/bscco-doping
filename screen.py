"""Factorial stress test with a common angular filter at all dopings."""
from calibrate import *
from itertools import product
from projected import physical

def coefficients(states,q,cap):
    # Basis for the linear response. First variable shifts potential, second
    # changes exchange fractionally, third drives all reported band parameters.
    basis=[dict(shift=1,hop=0),dict(dJ=1,hop=0),dict(hop=1)]
    density=[response(states[.17],0,cap=cap,**v)['D'] for v in basis]
    amps=[[response(states[p],q,cap=cap,**v)['dgap']/states[p]['gap'] for v in basis] for p in PS]
    return np.linalg.inv(np.array([density,np.mean(amps,0),[0,0,1]])),basis

def scan(n,J,q,cap):
    states={p:uniform(n,p,J) for p in sorted(set(PS+(.12,.21)))}
    inv,basis=coefficients(states,q,cap)
    triples=np.array(list(product([-.008,D0,-.016],[-.035,-.045,-.055],[.5,1,1.5])))
    parms=triples@inv.T
    ps=[.12,.17,.21]
    rs=[[response(states[p],q,cap=cap,**v) for v in basis] for p in ps]
    d=parms@np.array([[r['D'] for r in item] for item in rs]).T
    u=np.linspace(0,1,101)
    for gamma,tip in product([.025,.05,.1],[.02,.035,.06]):
        amps=[]
        for p,ls in zip(ps,rs):
            obs=[observables(states[p],r,tip,gamma) for r in ls]
            v=np.stack([mixture(o,u)[0] for o in obs])
            amps.append(parms@v)
        for (target,goal,hop),par,charge,a,b,c in zip(triples,parms,d,*amps):
            valid=(b>.0882)&(b<.1498)
            if not valid.any(): continue
            best=np.argmin(abs(b-.119))
            yield dict(n=n,J=J,q=q,cap=cap,target=target,goal=goal,hop=hop,gamma=gamma,tip=tip,
                       offset=par[0],dJ=par[1],D12=charge[0],D17=charge[1],D21=charge[2],
                       count=valid.sum(),eta=u[best],A12=a[best],A17=b[best],A21=c[best],
                       min12=a[valid].min(),max12=a[valid].max(),
                       min21=c[valid].min(),max21=c[valid].max(),
                       same=((a[valid]>0)&(c[valid]>0)).sum(),reverse=(a[valid]*c[valid]<0).sum(),
                       above=((a[valid]>.05)&(c[valid]>.05)).sum())

if __name__=='__main__':
    rows=[]
    for J,q,cap in product([.067,.0703,.074],[.092,.102,.11],[0,.5,1.5]):
        rows.extend(scan(128,J,q,cap))
    save('screen.csv',rows)
    print(len(rows),sum(r['count'] for r in rows))
