"""Spin and density contractions kept separately in the projected bilayer."""
if __name__ == '__main__':
    from bridge_limits import cap_memory
    cap_memory()

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.optimize import root,brentq
from bilayer import band,BASE,P
from projected import point
from response_model import charge,ProjectedCell,Histogram,cluster_drive,save,OUT
from screened import model as screened,CGW,exchange,coordinates
from coherent import measure
from response_model import slope

KT=2.1*8.617333262e-5
@dataclass(frozen=True)
class Interactions:
    name:str
    J:float
    dJ:float
    V:float
    dV:float=0.
    density:bool=True

def contractions(m,p,x):
    gs=4/(1+p)**2
    z=2*p/(1+p)
    J=m.J*(1+m.dJ*x)
    V=m.V*(1+m.dV*x)
    a=.375*gs*J
    b=.5*z*z*(V-.25*J) if m.density else 0.*z
    return a+b,a-b

@lru_cache(32)
def mesh(n):
    k=2*np.pi*(np.arange(n)+.5)/n
    x,y=k[:,None],k[None,:]+.25*2*np.pi/n
    h=(np.cos(x)+np.cos(y))/2
    e,f=band(x,y)
    return x,y,h,e,f

@lru_cache(64)
def uniform(m,p,n=160):
    x,y,h,e,f=mesh(n)
    z=2*p/(1+p)
    ac,ap=contractions(m,p,0.)
    def equation(v,gap):
        mu,chi=v
        xi=z*e-4*ac*chi*h-mu
        E=np.hypot(xi,gap*f)
        t=np.tanh(E/(2*KT))/np.maximum(E,1.e-30)
        return np.array([(xi*t).mean()-p,chi+(h*xi*t).mean(),4*ap*(t*f**2).mean()-1])
    xy=np.array([-.1,.36])
    def test(delta):
        nonlocal xy
        v=root(lambda z:equation(z,delta)[:2],xy)
        if max(abs(v.fun))>1e-8:
            v=root(lambda z:equation(z,delta)[:2],[-.18,.36])
        assert max(abs(v.fun))<1.e-8,(m,p,n,delta,v)
        xy=v.x
        return equation(xy,delta)[-1]
    crit=test(0.)
    gap=brentq(test,0.,1.,xtol=5e-12) if crit>0 else 0.
    assert abs(test(gap))<1.e-7 or gap==0
    mu,chi=xy
    params=z*BASE
    params[0]+=ac*chi
    return dict(n=n,p=p,J=m.J,mu=mu,chi=chi,gap=gap,z=z,alpha=ap,ac=ac,
                x=x,y=y,params=params,crit=crit)

def sample(m,p,n=100,L=10,h=1,mode='archive',step=.0005):
    st=uniform(m,p,n)
    if st['gap']==0:raise ArithmeticError(('unpaired uniform branch',m,p,n))
    local=charge(p,L,h,mode)
    ref=ProjectedCell(n,L,h)
    count=L//2+1
    x=ref.x
    amp=0 if mode=='replay' else 1
    ac,ap=contractions(m,local,x*amp)
    if np.min(ap)<=0:raise ArithmeticError(('repulsive site',m,p))
    hist=Histogram(L,step)
    ref.collect=hist.collect
    def fun(y,final=False):
        mu,c,g=y.reshape(3,count)[:,np.minimum(np.arange(L),L-np.arange(L))]
        occ,bond,M,*_=ref.observe(local,c,g,mu,ac,0.,amp,final,0)
        if final:return g
        return np.stack([occ-local,c-bond,g-4*ap*M])[:,:count].ravel()
    y=np.stack([st['mu']+p-local,np.full(L,st['chi']),st['gap']*ap/st['alpha']])[:,:count].ravel()
    inv=np.diag(np.repeat([-.36,.8,1.15],count))
    res=fun(y)
    for it in range(55):
        if max(abs(res))<1.5e-8:break
        step_y=-inv@res
        y+=step_y
        u=fun(y)
        dr=u-res
        inv+=np.outer(step_y-inv@dr,dr)/(dr@dr+1.e-28)
        res=u
    else:raise ArithmeticError(('iteration',m,p,max(abs(res))))
    g=fun(y,True)
    if g.mean()<=1e-6:raise ArithmeticError(('normal branch',m,p))
    hist.normalize(len(ref.e))
    hist.phase_coordinate=x
    np.testing.assert_allclose(hist.even[0].sum(1),2*local/(1+local),atol=1e-9)
    return hist,dict(model=m.name,p=p,n=n,L=L,h=h,mode=mode,step=step,J=m.J,dJ=m.dJ,V=m.V,
                    dV=m.dV,gap=g.mean(),gap_A=2*x@g/g.sum(),error=max(abs(res)),D=2*x@local/L)

@lru_cache(8)
def electrode(m,pt=.17,step=.0005,n=640):
    st=uniform(m,pt,n)
    if st['gap']==0:raise ArithmeticError(('unpaired tip',m,pt,n))
    xi,d,E,f=point(st,0)[:4]
    F=np.broadcast_to(f,E.shape).ravel()
    v=d.ravel()/E.ravel()
    xi=xi.ravel()/E.ravel()
    t=Histogram(1,step)
    for s in [-1,1]:
        t.add(s*E,[((1+s*xi)*F**(2*i)/2)[None,:] for i in range(3)],
              [(v*F**(2*i+1)/2)[None,:] for i in range(2)])
    t.normalize(E.size)
    return t

def screened_drive(curve='green',coul='fixed',key='Jbond'):
    a=np.genfromtxt(OUT/'squares.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
    b=a[(a['layers']==1)&(a['interaction']==coul)&(a['curve']==curve)]
    assert len(b)==4
    j=slope(curve+coul+key,b['d'],b[key])
    v=slope('V',b['d'],b['V']) if b['V'].max()>0 else None
    return Interactions(j.name,j.J,j.dJ,v.J if v else 0.,v.dJ if v else 0.)

def hybrid(m,repulsion=CGW['V']):
    return Interactions(m.name+'V',m.J,m.dJ,repulsion)

def study(models,grid=240):
    rows=[]
    for m in models:
        for p in P:
            st=uniform(m,p,grid)
            rows.append(dict(model=m.name,p=p,n=grid,J=m.J,dJ=m.dJ,V=m.V,dV=m.dV,
                             ac=st['ac'],ap=st['alpha'],gap=st['gap'],chi=st['chi'],crit=st['crit']))
        print(m.name,'gaps',np.round([r['gap'] for r in rows[-len(P):]],5),flush=True)
    return rows

if __name__=='__main__':
    a=[hybrid(cluster_drive(2,k)) for k in ['J','J73','Jpt']]
    b=[screened_drive(c,v,k) for c in ('green','CIF','blue','yellow') for v in ('fixed','U','R','onsite')
       for k in ('Jbond','edge_trace','spin_gap')]
    save('extended_uniform.csv',study(a+b))

