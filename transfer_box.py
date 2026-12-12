"""Multiaffine contact response at the corners of a five-dimensional box.

The anomalous pole residue is affine in each transfer fraction. For fixed
line shapes the conductance at any one bias and the setpoint current are
also affine separately in both nodal weights and the contact mixing.
"""
import numpy as np
from itertools import product
from functools import lru_cache
from fit_junction import (read,sample,uniform_tip,envelope,pair_basis,pair_value,save)
from absolute_fit import compose,channel
from redistribution import value

PARAMETERS=['rs','rt','zs','zt','u']
LOW=np.array([.05,.05,0.,0.,.01])
HIGH=np.array([1.,1.,1.,1.,.99])
PD=[.12,.17,.21]
SUB=np.array(list(product((0,1),repeat=5)))

def compute(n,pt=None):
    ds=.0005 if n==100 else .00025
    axis=np.arange(round(.35/ds)+1)*ds
    r=read('absolute_choice.csv')[-1]
    c,g=r['cut'],r['gamma']
    j=read('spectral_fit.csv')[0]['J']
    if pt is None:pt=r['pt']
    tip=uniform_tip(pt,j,ds)
    T=compose(tip,c,g,pt)[-1]
    basis=pair_basis(tip,c)
    es=envelope(axis,r['os'],r['ds'])
    et=envelope(axis,r['ot'],r['dt'])
    M=round(.015/ds)
    @lru_cache(None)
    def holes(rt,zt):return channel(T,et,rt,zt)
    def one(h):
        S=compose(h,c,g)[1]
        @lru_cache(None)
        def electrons(rs,zs):return channel(S,es,rs,zs)
        def corner(params):
            rs,rt,zs,zt,u=params
            J=pair_value(h,basis,rs,rt)[0]
            A=electrons(rs,zs)
            B=holes(rt,zt)
            G=value(A,B,ds)
            I=np.trapezoid(A[0,:,:,:M+1]*B[0,:,:,M::-1],dx=ds,axis=-1)
            mix=lambda y:(1-u)*y[0]+u*y[1]
            return np.stack([J,mix(G),mix(I)])
        return np.stack([corner(t) for t in LOW+(HIGH-LOW)*SUB])
    data=np.stack([one(sample(p,n,ds,'orbital')[0]) for p in PD],axis=1)
    np.save(f'results/box{n}_{round(pt*100)}.npy',data)
    x=(np.array([r['rs'],r['rt'],r['z'],r['z'],r['u']])-LOW)/(HIGH-LOW)
    print(n,pt,'minimum values',data.min(axis=(0,1,3)),stats(data,x[None,:]),flush=True)

def stats(d,q):
    w=np.where(SUB[None,:,:],q[:,None,:],1-q[:,None,:]).prod(-1)
    j,g,i=np.einsum('av,vpki->kapi',w,d,optimize=True)
    x=-np.cos(np.arange(10)*np.pi/5)
    P=(j/g)**2
    return np.column_stack([2*(P@x)/P.sum(-1),1e4*(i/g).mean(-1)[:,1],g.min(axis=(1,2))])

def explore(n,pt):
    data=np.load(f'results/box{n}_{pt}.npy')
    rg=np.random.default_rng(seed=35467)
    q=rg.uniform(size=(150000,5))
    a=np.vstack([stats(data,t) for t in np.array_split(q,30)])
    for mask in [(a[:,4]>0),(a[:,4]>0)&(np.abs(a[:,1]-.119)<.0308),
                 (a[:,4]>0)&(np.abs(a[:,1]-.119)<.0308)&(np.abs(a[:,3]/18.133-1)<.2)]:
        if mask.sum()==0:continue
        print(n,pt,mask.sum(),a[mask].min(0),a[mask].max(0),flush=True)
if __name__=='__main__':
    for n in [160,100]:
        for pt in [.13,.17]:
            compute(n,pt)
            explore(n,round(pt*100))
