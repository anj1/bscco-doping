"""Paramagnetic bilayer renormalized mean field. No gap dome is supplied."""
from bilayer import band,BASE,DRIVE,save,P,Q
import numpy as np

def uniform(n,p,J=.13):
    k=2*np.pi*(np.arange(n)+.5)/n
    x,y=k[:,None],k[None,:]+.25*2*np.pi/n
    h=(np.cos(x)+np.cos(y))/2
    z=2*p/(1+p)
    alpha=1.5*J/(1+p)**2
    e,f=band(x,y)
    state=np.array([-.1,.38,.05])
    def values(t):
        mu,chi,gap=t
        xi=z*e-4*alpha*chi*h-mu
        E=np.sqrt(xi*xi+(gap*f)**2)
        return xi,E
    def residual(t):
        xi,E=values(t)
        return np.array([(xi/E).mean()-p,t[1]+(h*xi/E).mean(),4*alpha*(f**2/E).mean()-1])
    for it in range(60):
        r=residual(state)
        if max(abs(r))<1e-10: break
        jac=np.stack([(residual(state+v)-r)/1e-6 for v in np.eye(3)*1e-6],axis=1)
        step=np.linalg.solve(jac,r)
        weight=1.
        while state[2]-weight*step[2]<.15*state[2]: weight*=.5
        while np.linalg.norm(residual(state-weight*step))>np.linalg.norm(r) and weight>1e-5:
            weight*=.5
        state-=weight*step
    else: raise RuntimeError((n,p,J,state))
    mu,chi,gap=state
    params=z*BASE
    params[0]+=alpha*chi
    return dict(n=n,p=p,J=J,mu=mu,chi=chi,gap=gap,z=z,alpha=alpha,
                x=x,y=y,params=params)

def point(st,q):
    e,f=band(st['x']+np.pi*q,st['y']+np.pi*q,st['params'])
    h=(np.cos(st['x']+np.pi*q)+np.cos(st['y']+np.pi*q))/2
    eps,_=band(st['x']+np.pi*q,st['y']+np.pi*q)
    drive,_=band(st['x']+np.pi*q,st['y']+np.pi*q,DRIVE)
    xi=e-st['mu']
    delta=st['gap']*f
    E=np.hypot(xi,delta)
    return xi,delta,E,f,h,eps,drive

def response(st,q,shift=0,dJ=0,hop=1,cap=0,force=None):
    # Solve self-consistently for density, bond order and gap.
    p,chi,alpha,z,gap=[st[a] for a in ('p','chi','alpha','z','gap')]
    a,b=point(st,q),point(st,-q)
    def avg(i): return (a[i]+b[i])/2
    f,h=avg(3),avg(4)
    xi,delta,E=a[:3]
    w,v,H=b[:3]
    r=(xi*w-delta*v)/(E*H)
    s=(xi*v+delta*w)/(E*H)
    def column(u,t):
        dz=((1-r)*u-s*t)/(E+H)
        dx=((1+r)*t-s*u)/(E+H)
        return np.array([dz.mean(),-(h*dz).mean(),4*alpha*(f*dx).mean()])
    # Endpoint averages of kinetic and exchange fields. cap penalizes induced holes.
    dalpha=-2*alpha/(1+p)
    uz=2*avg(5)/(1+p)**2-4*h*chi*dalpha-cap
    uc=-4*alpha*h
    ext=hop*(z*(avg(6)-DRIVE[-1])+DRIVE[-1])-4*h*chi*alpha*dJ
    jac=np.stack([column(uz,0)+[0,0,gap*dalpha/alpha],column(uc,0),column(0,f)],axis=1)
    mat=np.eye(3)-jac
    direct=np.linalg.solve(mat,column(ext,0)+[0,0,gap*dJ])
    unit=np.linalg.solve(mat,column(1,0))
    if force is not None: shift=(force-direct[0])/unit[0]
    dp,dc,dg=direct+shift*unit
    u=ext+shift+dp*uz+dc*uc
    t=dg*f
    return dict(D=dp,dchi=dc,dgap=dg,shift=shift,compress=unit[0],cond=np.linalg.cond(mat),
                a=a,b=b,u=u,t=t,f=f,W=-r*t+s*u)

def observables(st,res,tip=.035,gamma=.05,energies=(.35,),filters=(0,1),residue=True):
    a,b,u,t,f,W=[res[k] for k in ('a','b','u','t','f','W')]
    xi,delta,E,f0=point(st,0)[:4]
    L=1/(a[2]+b[2])
    dj=f*(tip*L*(t-W)-W)/((a[2]+tip)*(b[2]+tip))
    j=f0*delta/E/(E+tip)
    dz=res['D']/(st['p']*(1+st['p'])) if residue else 0.
    # Physical coherent Green function sqrt(Z_i Z_j) G_ij.
    dj+=dz*f*(a[1]/a[2]/(a[2]+tip)+b[1]/b[2]/(b[2]+tip))/2
    def core(p):
        z,x,H=p[:3]
        den=(e+1j*gamma)**2-H*H
        return (e+1j*gamma+z)/den,x/den
    outputs=[]
    for eta in filters:
        phi=1-eta+eta*a[3]*b[3]
        phi0=1-eta+eta*f0**2
        J=(phi0*j).mean()/2
        outputs.append(dict(filter=eta,J=J,Araw=(phi*dj).mean()/J))
    for e in energies:
        g,h=core(a)
        m,l=core(b)
        dn=((g*m-h*l)*u+(g*l+h*m)*t+dz*(g+m)/2).imag
        base=core((xi,delta,E))[0].imag
        for o in outputs:
            eta=o['filter']
            density=-(base*(1-eta+eta*f0**2)).mean()/np.pi
            change=-(dn*(1-eta+eta*a[3]*b[3])).mean()/np.pi
            o['N'+str(e)]=density
            o['dN'+str(e)]=change
    for o in outputs:
        o['A']=o['Araw']-2*o['dN0.35']/o['N0.35']
        o['F']=(o['J']/o['N0.35'])**2
    return outputs

def physical(st,res):
    return {k:v for d in (st,res) for k,v in d.items() if np.isscalar(v)}

if __name__=='__main__':
    for p in P:
        st=uniform(160,p)
        res=response(st,Q)
        print(p,st['gap'],res['D'],res['compress'],[(o['Araw'],o['A']) for o in observables(st,res)])
