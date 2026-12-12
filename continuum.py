"""Alternate flat-band d-wave BCS tip with an energy continuum, T=0."""
import numpy as np
from projected import uniform,response,observables,point,save,P
from calibrate import Q0,J0,mixture
from predictions import fitref

def tipkernel(E,delta,n=48):
    # Integral over xi>=0 by xi = delta |cos(2 theta)| sinh(u).
    f=np.cos((np.arange(n)+.5)*np.pi/(2*n))
    # integrate 1/(E+d cosh(u)), substituting y=tanh(u/2)
    X=np.asarray(E)[...,None]
    r=(X-delta*f)/(X+delta*f)
    t=np.sqrt(abs(r))
    return (2*delta*f*f/(X+delta*f)*np.where(r>0,np.arctanh(t),np.arctan(t))/np.maximum(t,1e-18)).mean(-1)

def continuum(st,r,tip=.035,gamma=.05,bias=.35,n=128):
    a,b,t,W,f=[r[k] for k in ['a','b','t','W','f']]
    e,d,H,f0=point(st,0)[:4]
    dz=r['D']/(st['p']*(1+st['p']))
    A,B=a[2],b[2]
    grid=np.geomspace(1e-7,5,32000)
    kernel=tipkernel(grid,tip)
    interp=lambda z:np.interp(z,grid,kernel)
    h,k=interp(A),interp(B)
    plus=(h+k)/(A+B)
    same=abs(A-B)<1e-6
    minus=(h-k)/np.where(same,1,A-B)
    minus[same]=np.interp(A[same],grid,np.gradient(kernel,grid))
    j0=f0*d/H*interp(H)/2
    dj=f*((t-W)*plus+(t+W)*minus)/4
    dj+=dz*f*(a[1]*h/A+b[1]*k/B)/4
    # Normal tip convolution: differentiate I=int_0^sqrt(V²-d²) N_s(V-E_tip) dxi.
    es=np.linspace(0,bias,n+1)
    key=[float(v) for v in es]
    if .35 not in key: key.append(.35)
    obs=observables(st,r,tip,gamma,energies=key)
    u,w=np.polynomial.legendre.leggauss(80)
    ang=(np.arange(48)+.5)*np.pi/96
    cutoff=np.sqrt(bias**2-(tip*np.cos(ang))**2)
    rad=cutoff[:,None]*(u+1)/2
    val=bias-np.sqrt(rad**2+(tip*np.cos(ang[:,None]))**2)
    def conv(samples):
        grad=np.gradient(samples,es,edge_order=2)
        return (samples[0]*bias/cutoff+cutoff*(np.interp(val,es,grad)@w)/2).mean()
    for o in obs:
        eta=o['filter']
        o['J']=((1-eta+eta*f0**2)*j0).mean()
        o['Araw']=2*((1-eta+eta*a[3]*b[3])*dj).mean()/o['J']
        for prefix in ['N','dN']:
            o[prefix+'0.35']=conv(np.array([o[prefix+str(x)] for x in key[:len(es)]]))
    return obs

def run():
    off,dj,eta=fitref()
    rows=[]
    for n,gamma,bias in [(112,.05,.35),(160,.05,.35),(112,.03,.35),(112,.08,.35),
                         (112,.05,.30),(112,.05,.40)]:
        data={}
        for p in P:
            st=uniform(n,p,J0)
            r=response(st,Q0,off,dj)
            data[p]=continuum(st,r,gamma=gamma,bias=bias,n=n)
        u=np.linspace(0,1,10001)
        fitted=u[np.argmin(abs(mixture(data[.17],u)[0]-.119))]
        for p,o in data.items():
            A,raw,normal,F=mixture(o,eta)
            rows.append(dict(n=n,gamma=gamma,bias=bias,p=p,eta=eta,A=A,raw=raw,normal=normal,
                             F=F,refit=fitted,Arefit=mixture(o,fitted)[0]))
        save('continuum.csv',rows)

if __name__=='__main__':run()
