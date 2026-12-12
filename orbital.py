"""Charge-only continuation of the four deposited Cu and O spectra.

No order parameter, tunnel model, or fitting to a superconducting observable.
Site-resolved occupation at fixed total density, with an optional finite-Q
inverse-susceptibility correction computed on the unpaired hopping band.
"""
from functools import lru_cache
from pathlib import Path
import numpy as np
from bilayer import band, save, P
from charge import simpson

class Archive:
    def __init__(self):
        self.distance=np.loadtxt('inputs/msc_LattAv_16x16x4.dat',usecols=0)
        a=[]
        for i in range(1,5):
            cu,o=(np.loadtxt(Path('inputs')/f'Apical{i}.gc{j}') for j in (1,3))
            assert np.array_equal(cu[:,0],o[:,0])
            a.append((-2/np.pi)*np.stack([cu[:,2],2*o[:,4]]))
        self.dos=np.array(a)
        self.w=cu[:,0]
        self.zero=np.searchsorted(self.w,0.)
        assert self.w[self.zero]==0
        self.occ0=np.array([[simpson(self.w[:self.zero+1],y[:self.zero+1]) for y in b] for b in self.dos])
        t=np.cumsum(np.diff(self.w)*(self.dos[:,:,1:]+self.dos[:,:,:-1])/2,axis=-1)
        self.base=np.concatenate([0*t[:,:,:1],t],axis=2)
        self.base+=self.occ0[:,:,None]-self.base[:,:,self.zero,None]

    def spatial(self,d,model):
        grid=self.distance
        if model=='linear':
            return 1/4+(d[:,None]-grid.mean())*(grid-grid.mean())/np.sum((grid-grid.mean())**2)
        if model=='clipped': d=np.clip(d,min(grid),max(grid))
        loc=np.clip(np.searchsorted(grid,d)-1,0,len(grid)-2)
        w=(d-grid[loc])/(grid[loc+1]-grid[loc])
        return (1-w[:,None])*np.eye(4)[loc]+w[:,None]*np.eye(4)[loc+1]

    def occupation(self,mix,mu,scale):
        assert abs(mu).max()<.4
        i=np.searchsorted(self.w,mu)-1
        h=mu-self.w[i]
        rho=self.dos[:,:,i]
        slope=(self.dos[:,:,i+1]-rho)/(self.w[i+1]-self.w[i])
        occ=self.base[:,:,i]+h*(rho+.5*h*slope)
        weights=np.array([1.,scale])
        return tuple(np.einsum('ija,ai->aj',v,mix)*weights for v in (occ,rho+h*slope))

@lru_cache(None)
def lindhard(p,L,n,broad):
    """Positive static response in electrons/(eV plane Cu), including both spins."""
    axis=2*np.pi*(np.arange(n)+.5)/n
    x,y=axis[:,None],axis[None,:]
    e=band(x,y)[0]
    lo,hi=-3.,3.
    for _ in range(48):
        mu=(lo+hi)/2
        f=np.tanh((mu-e)/(2*broad))
        if f.mean() < -p: lo=mu
        else: hi=mu
    deriv=(1-f*f)/(2*broad)
    vals=[deriv.mean()]
    for j in range(1,L//2+1):
        shift=2*np.pi*j/L
        d=band(x+shift,y+shift)[0]-e
        g=np.tanh((mu-(e+d))/(2*broad))
        df=np.divide(f-g,d,where=abs(d)>1.e-8,out=deriv.copy())
        vals.append(df.mean())
    return np.array(vals)

def solve(archive,p,L=10,h=1,n=320,broad=.010,relative=False,scale=1.38,
          model='piecewise',nonlocality=1,amplitude=.14,center=2.44):
    x=-np.cos(2*np.pi*h*np.arange(L)/L)
    mix=archive.spatial(center+amplitude*x,model)
    # Absolute three-band count or a relative anchor independent of projection offset
    n0=(mix@archive.occ0@np.array([1.,scale])).mean()
    target=n0+.17-p if relative else 5-p
    chi=lindhard(p,L,n,broad)
    kernel=nonlocality*(1/chi-1/chi[0])
    K=np.fft.irfft(kernel[:,None]*np.fft.rfft(np.eye(L),axis=0),axis=0,n=L)
    assert np.max(abs(K.sum(axis=0)))<1e-12
    def evaluate(v):
        mu=v[-1]-K@v[:-1]
        occ,rho=archive.occupation(mix,mu,scale)
        r=rho.sum(axis=1)
        assert min(r)>0
        delta=np.r_[v[:-1]-occ.sum(1)+target,v[:-1].mean()]
        jac=np.block([[np.eye(L)+r[:,None]*K,-r[:,None]],
                      [np.ones((1,L))/L,np.zeros((1,1))]])
        return delta,jac,mu,occ,r
    v=np.zeros(L+1)
    for it in range(15):
        res,jac,mu,occ,r=evaluate(v)
        if max(abs(res))<1e-12: break
        v-=np.linalg.solve(jac,res)
    else: raise RuntimeError((p,model,res))
    # Stability in all directions, stronger than restricted to fixed mean.
    curv=min(np.linalg.eigvalsh(np.diag(1/r)+K))
    assert curv>0
    local=p-v[:-1]
    channels=-(occ-occ.mean(0))
    np.testing.assert_allclose(local,p+channels.sum(1),atol=1e-11,rtol=0)
    dc,do=2*x@channels/L
    detail=[dict(site=i,x=x[i],p_local=local[i],Cu=channels[i,0],oxygen=channels[i,1],
                 mu=mu[i],Cu_n=occ[i,0],oxygen_n=occ[i,1]) for i in range(L)]
    row=dict(p=p,L=L,h=h,n=n,broad=broad,relative=int(relative),scale=scale,
             model=model,nonlocality=nonlocality,amplitude=amplitude,
             target=target,mu=v[-1],mu_lo=mu.min(),mu_hi=mu.max(),chi0=chi[0],chiQ=chi[h],
             curv=curv,error=max(abs(res)),Dcu=dc,Do=do,D=dc+do,
             second=2*np.cos(4*np.pi*h*np.arange(L)/L)@local/L)
    return row,detail

def run():
    archive=Archive()
    rows,sites=[],[]
    cases={'absolute':{},'relative':dict(relative=True),'local':dict(nonlocality=0),
           'strong':dict(nonlocality=2),'linear':dict(model='linear'),'clipped':dict(model='clipped'),
           'unscaled':dict(scale=1,relative=True),'fine':dict(n=640),
           'cold':dict(n=640,broad=.005),'warm':dict(broad=.020),
           'long':dict(L=19,h=2),'small':dict(amplitude=.11),'large':dict(amplitude=.17)}
    for key,params in cases.items():
        for p in P:
            row,detail=solve(archive,p,**params)
            rows.append(dict(case=key,**row))
            sites.extend(dict(case=key,p=p,**r) for r in detail)
        print(key,*[round(r['D'],6) for r in rows[-len(P):]],flush=True)
    save('orbital.csv',rows)
    save('orbital_sites.csv',sites)
if __name__=='__main__': run()
