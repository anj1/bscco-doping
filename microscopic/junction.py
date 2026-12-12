"""Finite-time microscopic current, independent charge meter and readout.

The experiment here is a precisely defined *pulse* boundary problem. A fresh
canonical state is exposed to a constant voltage for each current reading.
The pulse duration and gate, and the controlled potential at each position,
are inputs. This is not a model of a dc reservoir at infinity.
"""
from dataclasses import dataclass,replace
from functools import lru_cache
from pathlib import Path
from itertools import product
from types import SimpleNamespace
from flint import arb,acb,acb_mat
from hamiltonian import Hamiltonian,apply,ZERO,add,cube,scale,Potential,Species
from instrument import Sweep,positive,checked,real,Unresolved,decision,transfer
from enclosure import (Certificate,identity,expectation,plus_error,low_state,
                       trajectory,slope_by_stencil,upper_min,adj,cayley_bound)

@dataclass(frozen=True)
class Cut:
    k: int
    photons: int
    halo: int
    beta: object
    time: object
    delay: object=0
    reference: object=0
    cayley: tuple=()
    limit: int=2048
    window: object=None
    axes: int=3
    dual: bool=True

@dataclass(frozen=True)
class Meter:
    """Sum of particle weights inside a rectangular region of the torus.
    Coordinates are fractions of the box. The support can wrap around a face.
    No weights means total charge, in units of the elementary charge.
    """
    start: tuple
    extent: tuple
    weights: tuple=()

    def fourier(self,q):
        z=acb(1)
        for a,b,d in zip(self.start,self.extent,q,strict=True):
            a=real(a)
            b=positive(real(b),'meter side')
            if not b<=1:raise ValueError('Sides must not exceed box length')
            if d==0:z*=b
            else:
                t=-d*(2*a+b)
                z*=acb(t.cos_pi(),t.sin_pi())*(d*b).sin_pi()/(arb.pi()*d)
        return z

    def project(self,h,basis,K):
        w=tuple(map(real,self.weights)) if self.weights else tuple(real(s.charge) for s in h.species)
        if len(w)!=len(h.species):raise ValueError('Meter species mismatch')
        index={s:i for i,s in enumerate(basis)}
        n=len(basis)
        m=acb_mat(n,n)
        @lru_cache(None)
        def coeff(q):return self.fourier(q)
        points=[sorted({u[0] for s,n in basis for u in s[a]})for a in range(len(w))]
        for j,(state,ph) in enumerate(basis):
            for a,u,c,g in h.indices(state):
                for k in points[a]:
                    coef=coeff(add(k,scale(-1,u[0])))*w[a]
                    if coef.is_zero():continue
                    for ob,amp in h.branch(a,u,k):
                        rec=apply(c,a,ob,True,h.fermi)
                        if rec and (rec[0],ph) in index:m[index[(rec[0],ph)],j]+=coef*g*amp*rec[1]
        for i in range(n):
            for j in range(i+1):
                if not (m[i,j]-m[j,i].conjugate()).contains(0):raise ArithmeticError('Meter')
        z=sum(a*s.number for a,s in zip(w,h.species))/2
        r=sum(abs(a)*s.number for a,s in zip(w,h.species))/2
        # The center cancels in charge differences. It is restored in absolute counts.
        return m-identity(n)*z,z,positive(r,'meter radius')

def prepare(h,cut):
    D=h.count(cut.k,cut.photons,cut.axes)
    if D>cut.limit:raise Unresolved(f'Projection needs {D.bit_length()} bits to count its states. Dense dimension limit is {cut.limit}.')
    cert,heat,basis=h.build(cut.k,cut.photons,cut.halo,cut.axes)
    if cut.window is not None:
        from registration import condition
        k=cut.k-cut.window.radius
        if k<0:raise ValueError('Insufficient support for registration')
        _,keys,t=prepare(h,replace(cut,k=k,window=None))
        _,rho=condition(h,cut.window,t,keys,cut.limit,basis)
        return cert,basis,rho
    if D==1 and not cert.raw[0,0].is_zero() and cert.w_out>cert.B[0,0].real:
        cold=low_state(cert,heat,cut.beta)
        t=SimpleNamespace(density=identity(1),distance=cold['distance'])
    else:t=cert.thermal(cut.beta,heat,cut.reference,heat_all=h.heat)
    return cert,basis,t

def count_interval(h,cut,region):
    """Independent expectation of charge or particle count before any bias."""
    if cut.window is None:
        _,basis,t=prepare(h,cut)
    else:
        from registration import condition
        k=cut.k-cut.window.radius
        if k<0:raise ValueError('Insufficient support for registration')
        _,keys,thermal=prepare(h,replace(cut,k=k,window=None))
        basis,t=condition(h,cut.window,thermal,keys,cut.limit)
    A,center,r=region.project(h,basis,cut.k)
    bare=expectation(t.density*A)
    return center+plus_error(bare,r*t.distance).intersection(arb(0,r.upper()))

class PulsedJunction:
    """H(V) = H(0) + V Q. V and energy are expressed in atomic units."""
    def __init__(self,h,drive,region,cut):
        self.cut=cut
        self.time=positive(real(cut.time),'gate length')
        self.delay=real(cut.delay)
        if not self.delay>=0:raise ValueError('Negative delay')
        self.zero,basis,self.thermal=prepare(h,cut)
        if any(max(map(abs,f.k))>cut.halo for f in drive):
            raise ValueError('Increase halo to include the gate potential')
        self.readout,self.center,self.radius=region.project(h,basis,cut.k)
        self.base=expectation(self.thermal.density*self.readout)
        self.I=identity(len(basis))
        self.drive_norm=arb(0)
        def probe(sign):
            d=tuple(Potential(f.k,sign*real(f.cosine),sign*real(f.sine),f.species) for f in drive)
            v=Hamiltonian(h.species,h.box,h.c,h.modes[:h.explicit_modes],h.fields+d,
                          h.comparison,h.radiation)
            c,_,axis=v.build(cut.k,cut.photons,cut.halo,cut.axes)
            if axis!=basis:raise ArithmeticError('Inconsistent basis')
            return c
        self.pos=probe(1)
        self.neg=probe(-1)
        for f in drive:
            for s in h.species:
                if f.species is not None and f.species!=s.name:continue
                mag=acb(real(f.cosine),real(f.sine)).abs_upper()
                self.drive_norm+=s.number*mag*(abs(s.charge) if f.species is None else 1)
        self.drive_norm=self.drive_norm.upper()
        self.Q=(self.pos.B-self.neg.B-self.I*(self.pos.shift-self.neg.shift))/2
        self.measurements=0


    def at(self,V):
        # The projected Hamiltonian is affine. Both residual Gramians
        # are quadratic including the same additive remainder bounds.
        x=real(V)
        a,b,c=self.neg,self.zero,self.pos
        def matrix(k):
            v,w,y=[getattr(d,k) for d in (a,b,c)]
            return w+(y-v)*(x/2)+((y+v)/2-w)*(x*x)
        offset=(abs(x)*self.drive_norm).upper()
        return Certificate(b.B+self.Q*x+self.I*offset,b.shift+offset,
                           matrix('dual'),matrix('raw'),b.w_out)

    def current(self,V):
        self.measurements+=1
        c=self.at(V)
        rho=self.thermal.density
        estimates=[]
        for t in [self.delay,self.delay+self.time]:
            if t.is_zero():
                estimates.append((self.base,arb(0)))
                continue
            U,track=trajectory(c,rho,t,self.cut.dual)
            mid=expectation(U*rho*adj(U)*self.readout)
            options=[arb(2),*track.values()]
            for K,N in self.cut.cayley:
                options.append(cayley_bound(t,expectation(rho*c.B),c.defect(),K,N))
            estimates.append((mid,upper_min(*options)))
        (u,eu),(v,ev)=estimates
        error=2*(self.thermal.distance+eu+ev)*self.radius
        d=plus_error(v-u,error)
        return d.intersection(arb(0,(2*self.radius).upper()))/self.time

    def conductance(self,V,step,method='derivative'):
        x=real(V)
        h=positive(real(step),'derivative increment')
        # Charge-difference meter, duration and operator norms enter a
        # third-derivative Taylor bound; all gate preparations are held fixed.
        a,b=self.current(x+h),self.current(x-h)
        if method=='square':return (a-b)/(2*h)
        if method!='derivative':raise ValueError('Unknown differential measurement')
        return slope_by_stencil(a,b,h,self.time+self.delay,self.drive_norm,2*self.radius/self.time)

    def sweep(self,biases,depth=24):
        V=list(map(real,biases))
        return Sweep(V,[self.current(v) for v in V],[self.current(-v) for v in V],
                     self.current(0)).certify(depth=depth)

def read_pixel(low,high,subgap,win1,win2,top,increment,depth=24,method="derivative"):
    """Read one site using two fully specified, registered boundary settings.
    win1, win2 contain the retained overlap voltages after masking. top is
    the signed above-gap normalization voltage.
    """
    peak=low.sweep(subgap,depth)
    A=[(v,low.conductance(v,increment,method)) for v in win1]
    B=[(v,high.conductance(v,increment,method)) for v in win2]
    R=transfer(A,B,high.conductance(top,increment,method))
    return dict(g0=peak.g0,im=peak.im,Vc=peak.width,G=1/R,R=R,
                P=peak.g0*R**2,aux=peak.im*R**2)

def read_map(settings,x,threshold=0,**acquisition):
    pixels=[read_pixel(u,v,**acquisition) for u,v in settings]
    answer=decision([p['P'] for p in pixels],x,threshold)
    return pixels,answer
