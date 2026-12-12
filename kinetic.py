"""Nonlinear charge functional with a double-counting subtraction.

Each site has a local inverse filling curve from Cu/O spectral integrals.
Add the exact finite-cell noninteracting kinetic free energy and subtract
its homogeneous local value at each density and distance. This preserves
the local equation of state, includes mixed density/hopping response at Q,
and cancels arbitrary scalar on-site conventions.
"""
from functools import lru_cache
import numpy as np
from bilayer import PARAM,TABLE,band,save,P
from orbital import Archive,solve

def knots(d,grid,linear=False):
    if linear:
        return 1/4+(d[:,None]-grid.mean())*(grid-grid.mean())/np.sum((grid-grid.mean())**2)
    j=np.clip(np.searchsorted(grid,d)-1,0,2)
    t=(d-grid[j])/(grid[j+1]-grid[j])
    return np.eye(4)[j]*(1-t[:,None])+np.eye(4)[j+1]*t[:,None]

def inverse_fill(energies,m,broad,guess=None):
    """Inverse spin-summed homogeneous band filling and its derivative."""
    u=-.42 if guess is None else guess
    for _ in range(16):
        left,right=np.searchsorted(energies,[u-40*broad,u+40*broad])
        f=np.tanh((u-energies[left:right])/(2*broad))
        err=(2*left+len(f)+f.sum())/len(energies)-m
        rho=(len(f)-f@f)/(len(energies)*2*broad)
        if abs(err)<1.e-13:return u,rho
        u-=np.clip(err/rho,-.2,.2)
    raise ValueError((u,m,err))

class NormalCell:
    def __init__(self,n,L=10,h=1,broad=.01,linear=False,change=True,onsite=True,
                 amplitude=.14,center=2.44):
        assert n%L==0
        self.n=n
        self.L=L
        self.broad=broad
        self.x=-np.cos(2*np.pi*np.arange(L)*h/L)
        self.d=center+amplitude*self.x
        axis=2*np.pi*(np.arange(n)+.5)/n
        shift=np.arange(L)*2*np.pi/L
        x=axis[:n//L,None,None]+shift
        y=axis[None,:,None]+shift+.25*2*np.pi/n
        rows=PARAM.copy()
        if not onsite:rows[:,-1]=0.
        e=np.stack([band(x,y,r)[0].reshape(-1,L) for r in rows])
        mix=knots(self.d if change else np.full(L,center),TABLE[:,0],linear)
        dist=np.minimum(np.arange(L),L-np.arange(L))
        mix=mix[dist]
        self.mix=mix
        # M = number of reduced k points, counting both sectors.
        # Local dispersions include all L momentum translations at each k.
        self.energies=np.sort(mix[:L//2+1]@e.reshape(4,-1),axis=1)
        self.dist=dist
        self.delta=(np.arange(L)[:,None]-np.arange(L)[None,:])%L
        m=np.fft.fft(mix,axis=0)/L
        assert abs(m.imag).max()<1.e-13
        self.H=np.einsum('ijv,vbi->bij',m.real[self.delta],e,optimize=True)
        self.H=.5*(self.H+self.H.transpose(0,2,1))
        self.last=None

    def local(self,density):
        half=self.L//2+1
        r=np.array([inverse_fill(e,v,self.broad,None if self.last is None else self.last[i])
                    for i,(e,v) in enumerate(zip(self.energies,density[:half]))])
        self.last=r[:,0]
        return r[self.dist].T

    def observe(self,u,hess=False):
        L=self.L
        v=np.fft.fft(u)/L
        assert abs(v.imag).max()<1e-10
        h=self.H-v.real[self.delta]
        m=len(h)
        fvec=np.zeros(L)
        chi=np.zeros((L,L))
        for start in range(0,m,1024):
            E,U=np.linalg.eigh(h[start:start+1024])
            a=np.fft.ifft(U,axis=1)*np.sqrt(L)
            f=np.tanh(E/(2*self.broad))
            fvec+=np.einsum('bik,bk->i',abs(a)**2,f)
            if hess:
                # Divided differences give the positive density response to u.
                gap=E[:,:,None]-E[:,None,:]
                df=f[:,:,None]-f[:,None,:]
                der=(1-f**2)/(2*self.broad)
                w=np.divide(df,gap,out=(der[:,:,None]+der[:,None,:])/2,where=abs(gap)>1e-9)
                assert w.min()>-1.e-12
                r=a[:,:,None,:].conj()*a[:,:,:,None]
                z=(r*np.sqrt(w[:,None])).transpose(1,0,2,3).reshape(L,-1)
                chi+=(z@z.conj().T).real
        return 1-fvec/m,chi/m

    def raw(self,p):
        # Uncorrected normal-state control without any orbital data.
        E,U=np.linalg.eigh(self.H)
        mu,_=inverse_fill(np.sort(E.ravel()),1-p,self.broad)
        a=np.fft.ifft(U,axis=1)*np.sqrt(self.L)
        f=np.tanh((E-mu)/(2*self.broad))
        local=np.einsum('bik,bk->i',abs(a)**2,f)/len(E)
        assert abs(local.mean()-p)<1.e-11
        return local

def kinetic(cell,archive,p,relative=False,scale=1.38,lam=1):
    L=cell.L
    mix=archive.spatial(cell.d,'piecewise')
    n0=(mix@archive.occ0@np.array([1.,scale])).mean()
    target=n0+.17-p if relative else 5-p
    # n_i = n_target + (m_i-(1-p)). At lam=1 the kinetic term is exact
    # on the stated mesh. lam multiplies just the nonlocal free energy.
    assert lam>0
    y=solve(archive,p,L=L,h=1,relative=relative,scale=scale,nonlocality=0)[0]['mu']
    vals=np.full(L+1,y)
    vals[-1]=y
    def eval_at(v,hess):
        u=v[:-1]
        occ,rho=archive.occupation(mix,u,scale)
        n=occ.sum(1)
        diff=n-target
        m=1-p+diff
        r=rho.sum(1)
        mu0,loc=cell.local(m)
        potential=mu0+(v[-1]-u)/lam
        bare,chi=cell.observe(potential,hess)
        err=np.r_[m-bare,diff.mean()]
        if hess:
            grad=np.block([[np.diag(r)-chi*(r/loc-1/lam)[None,:],-chi.sum(1)[:,None]/lam],
                           [r[None,:]/L,np.zeros((1,1))]])
            hessian=np.diag(1/r)+lam*(np.linalg.inv(chi)-np.diag(1/loc))
        else:grad,hessian=None,None
        return err,grad,hessian,occ,mu0,potential
    for it in range(10):
        res,grad,hess,occ,mu0,v=eval_at(vals,it==0)
        if it==0:jac=grad
        if max(abs(res))<1.e-11:break
        vals-=np.linalg.solve(jac,res)
        vals[:-1]=vals[:-1][cell.dist]
    else:raise RuntimeError((p,it,res))
    res,_,hess,occ,mu0,v=eval_at(vals,True)
    eig=np.linalg.eigvalsh(hess)
    assert eig.min()>0
    dd=-(occ-occ.mean(0))
    local=p+dd.sum(1)
    x=cell.x
    Dcu,Do=2*x@dd/L
    a=2*x@local/L
    assert abs(Dcu+Do-a)<1.e-12
    rows=[dict(site=i,p_local=local[i],Cu=dd[i,0],oxygen=dd[i,1],u=vals[i],
               u_local=mu0[i],u_cell=v[i]) for i in range(L)]
    return dict(n=cell.n,L=L,p=p,broad=cell.broad,lam=lam,D=a,Dcu=Dcu,Do=Do,
                mu=vals[-1],min_p=local.min(),max_p=local.max(),
                residual=max(abs(res)),curvature=eig.min(),iters=it),rows

def run_case(config):
    label,n,params,mod=config
    a=Archive()
    cell=NormalCell(n,**params)
    data=[]
    sites=[]
    for p in P:
        stats,rows=kinetic(cell,a,p,**mod)
        raw=cell.raw(p)
        stats['bare_D']=2*cell.x@raw/cell.L
        data.append(dict(case=label,**stats))
        sites.extend(dict(case=label,p=p,**r,raw_p=t) for r,t in zip(rows,raw))
    return data,sites
def run():
    opts=[('base',160,{},{}),('fine',320,{},{}),('fixed_band',160,dict(change=False),{}),
          ('no_onsite',160,dict(onsite=False),{}),('linear',160,dict(linear=True),{}),
          ('warm',160,dict(broad=.020),{}),('relative',160,{},dict(relative=True)),
          ('long',152,dict(L=19,h=2),{}),('half',160,{},dict(lam=.5)),
          ('twice',160,{},dict(lam=2.)),('cold',320,dict(broad=.005),{})]
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as op:
        data,sites=[],[]
        for a,b in op.map(run_case,opts):
            data.extend(a);sites.extend(b)
            print(a[0]['case'],np.round([r['D'] for r in a],7),'bare',np.round([r['bare_D'] for r in a],7),flush=True)
            save('kinetic.csv',data);save('kinetic_sites.csv',sites)
if __name__=='__main__':run()
