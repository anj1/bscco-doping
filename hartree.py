"""A different charge Hamiltonian based on Jin and Ismail-Beigi, PRX 14, 041053.

Hopping signs here are the matrix elements, not the positive t convention.
Modulate each bond at its midpoint. Treat one layer of the paramagnetic
one-band model with local Hartree screening. No spectral archive is read.
"""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import multiprocessing as mp
import numpy as np
from bilayer import P,save
from kinetic import NormalCell,inverse_fill
from defect_test import table

T0=np.array([0.,-.473,.088,-.091])
BOUNDS=np.array([.032,.015,.015,.015])
U=3.1
STUDY=(.12,.17,.21)

def form(x,y):
    return np.stack(np.broadcast_arrays(np.ones_like(x),2*(np.cos(x)+np.cos(y)),
                    4*np.cos(x)*np.cos(y),2*(np.cos(2*x)+np.cos(2*y))),axis=-1)

class HartreeCell(NormalCell):
    def __init__(self,n,L=10,broad=.010):
        assert n%L==0
        self.n=n
        self.L=L
        self.broad=broad
        i=np.arange(L)
        self.x=-np.cos(2*np.pi*i/L)
        axis=2*np.pi*(np.arange(n)+.5)/n
        q=2*np.pi/L
        x=axis[:n//L,None,None]+i*q
        y=axis[None,:,None]+i*q+.25*2*np.pi/n
        self.diag=(form(x,y)@T0).reshape(-1,L)
        self.B=form(x+q/2,y+q/2).reshape(-1,L,4)
        self.delta=(i[:,None]-i[None,:])%L
        self.dist=np.minimum(i,L-i)
        self.energy=np.sort(self.diag.ravel())

    def linear(self,p):
        mu,_=inverse_fill(self.energy,1-p,self.broad)
        e=self.diag
        f=np.tanh((e-mu)/(2*self.broad))
        d=e-np.roll(e,-1,axis=1)
        g=f-np.roll(f,-1,axis=1)
        r=np.divide(g,d,out=(1-f*f)/(2*self.broad),where=abs(d)>1e-9)
        v=(self.B*r[:,:,None]).mean(axis=(0,1))
        c=v/(1+U*v[0]/2)
        return mu,v[0],c

    def solve(self,p,a,lin=None):
        mu0,chi0,coef=self.linear(p) if lin is None else lin
        i=np.arange(self.L)
        j=(i+1)%self.L
        self.H=np.zeros(self.diag.shape+(self.L,))
        self.H[:,i,i]=self.diag
        self.H[:,i,j]=self.H[:,j,i]=-.5*(self.B@a)
        # m is excess electron density relative to 1-p. Hartree potential is U m / 2.
        y=np.r_[-(coef@a)*self.x,mu0]
        for k in range(12):
            m=y[:-1]
            mu=y[-1]
            n,chi=self.observe(mu-U*m/2,k%4==0)
            err=np.r_[m+1-p-n,m.mean()]
            if max(abs(err))<2.e-12:break
            if k%4==0:
                J=np.block([[np.eye(self.L)+U*chi/2,-chi.sum(1)[:,None]],
                            [np.ones((1,self.L))/self.L,np.zeros((1,1))]])
            y-=np.linalg.solve(J,err)
            y[:-1]=y[self.dist]
        else:raise RuntimeError((self.n,p,a,err))
        local=p-m
        return local,mu,max(abs(err)),k

def patterns():
    for combo in product((1,0,-1),repeat=4):
        if combo<(0,0,0,0): continue
        a=BOUNDS*np.array(combo)
        # Negative partners are half-period translations, not independent solves.
        label='h'+''.join('0pm'[k] for k in combo)
        yield label,a
    # Insert individual orientations from the bilayer fit only as a cross-check.
    from bilayer import DRIVE
    yield 'axis',np.r_[DRIVE[-1],-DRIVE[:3]]

def worker(job):
    n,p=job
    cell=HartreeCell(n)
    lin=cell.linear(p)
    _,chi,c=lin
    X=cell.x
    first=dict(n=n,p=p,chi=chi,mu0=lin[0],cs=c[0],c1=c[1],c2=c[2],c3=c[3],maximum=abs(c)@BOUNDS)
    rows=[]
    sites=[]
    for name,a in patterns():
        local,mu,err,it=cell.solve(p,a,lin)
        for t in (1,-1) if name!='h0000' else (1,):
            tag=name if t==1 else name.translate(str.maketrans('pm','mp')) if name!='axis' else 'opposite'
            holes=local if t==1 else np.roll(local,5)
            D=2*X@holes/len(X)
            A=t*a
            if name=='hp000':
                assert D*A[0]>0 and abs(D)<=2*abs(A[0])/U
            rows.append(dict(n=n,p=p,case=tag,v=A[0],t1=A[1],t2=A[2],t3=A[3],D=D,linear=A@c,
                        nonlinear=D-A@c,mu=mu,it=it,residual=err,smallest=min(holes),largest=max(holes)))
            for i,hole in enumerate(holes):
                sites.append(dict(n=n,p=p,case=tag,site=i,p_local=hole))
    return first,rows,sites

def run():
    full=[]
    sites=[]
    basis=[]
    jobs=[(n,p) for n in (120,240) for p in P]
    with ProcessPoolExecutor(6,mp_context=mp.get_context('fork')) as pool:
        for b,rows,section in pool.map(worker,jobs):
            full.extend(rows)
            sites.extend(section)
            basis.append(b)
            print(b['n'],b['p'],b['maximum'],max(abs(r['D']) for r in rows),
                  max(abs(r['nonlinear']) for r in rows),flush=True)
    save('hartree.csv',full)
    save('hartree_linear.csv',basis)
    save('hartree_sites.csv',sites)

def junction(job):
    n,case,mode=job
    from protocol_model import evaluate
    profiles=table('hartree_sites')
    _,rows=evaluate((n,10,1,case,mode),profile_table=profiles[profiles['n']==240],
               fillings=P if case in ['axis','opposite','hp000','hm000'] else STUDY)
    return rows

def feed():
    d=table('hartree')
    tags=d[(d['n']==240)&(d['p']==.12)]['case']
    jobs=[(100,t,'full') for t in tags]
    # All corners, onsite-only and two orientations inferred from the structural slopes.
    targets=[t for t in tags if '0' not in t or t in ['hp000','hm000']]
    jobs.extend((160,t,m) for t in targets for m in ['full','replay'])
    data=[]
    with ProcessPoolExecutor(6,mp_context=mp.get_context('fork')) as pool:
        for job,rows in zip(jobs,pool.map(junction,jobs)):
            data.extend(rows)
            print(*job,*[round(r['A'],6) for r in rows],flush=True)
    save('hartree_test.csv',data)
if __name__=='__main__':
    import sys
    if len(sys.argv)==1:run()
    else:feed()
