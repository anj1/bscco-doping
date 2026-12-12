"""Interval test of the full conductance form on a finite aligned tip.

The finite electrode solution boxes are inputs. All positive-pole matrix
elements and the differential kernels are recomputed without histograms.
"""
if __name__ == '__main__':
    from bridge_limits import cap_memory
    cap_memory()

import argparse
from itertools import product
import json

import numpy as np

from aperture import displacements, square
from bridge_output import save_json
from differential_bound import GaussianTip
from nonlinear_bound import fields, combine, average, block_matrix, eig_frame
from proofmath import (R, Mat, ctx, rat, real, mesh, diagonal, constants, fro,
                       mmax, err, clip_bounds)
from response_model import OUT
from wannier import surface


def cheb(x,n):
    c=[R(1),x]
    for i in range(2,n+1):
        c.append(2*x*c[-1]-c[-2])
    return c[:n+1]


class SpatialTip(GaussianTip):
    """Signed Fourier combinations of the same occupied tip measure."""
    def __init__(self,record,sigma_mv,side):
        super().__init__(sigma_mv)
        self.dists=[(a,b) for a in range(side) for b in range(a+1)]
        self.moments=[{} for _ in self.dists]
        data=record['tip']
        nt=data['n']
        p=rat('.17')
        self.z=2*p/(1+p)
        aa=3*rat(record['J'])/(2*(1+p)**2)
        mu,chi,gap=[real(data[name])+err(rat(data['radius'])) for name in ('mu','chi','gap')]
        self.low_mass=R(0)
        for i,q in enumerate(mesh(nt,1)):
            e,_,h,f=[v[0] for v in q]
            v=self.z*e-4*aa*h*chi-mu
            E=(v*v+(gap*f)**2).sqrt()
            assert E>0
            weight=(1-v/E)/(4*nt*nt)
            if not E>rat('.025'):
                self.low_mass+=weight
            x,y=cheb(h+f,side-1),cheb(h-f,side-1)
            k,t=self.center(E)
            powers=[weight]
            for _ in range(self.degree):
                powers.append(powers[-1]*t)
            for (a,b),bins in zip(self.dists,self.moments):
                d=(x[a]*y[b]+x[b]*y[a])/2
                if k not in bins:
                    bins[k]=[R(0)]*(self.degree+1)
                values=bins[k]
                for j,w in enumerate(powers):
                    values[j]+=w*d
        assert i+1==2*nt**2
        assert sum(b[0] for b in self.moments[0].values()).contains((1-p)/2)


def transfer_grids(heights,n):
    """Real Fourier amplitudes normalized to unit lattice l2 norm."""
    angle=2*R.pi()/n
    def cosines(offset):
        return Mat([[v*(2 if j else 1) for j,v in enumerate(
            cheb(((i+offset)*angle).cos(),5))] for i in range(n)])
    X,Y=cosines(R(1)/2),cosines(R(3)/4)
    tables,norms,one=[],[],[]
    for iz in heights:
        coords,values=surface(iz)
        norm=sum(real(v)**2 for v in values).sqrt()
        norms.append(norm)
        one.append(sum(abs(real(v)) for v in values)/norm)
        table=Mat(6,6)
        for (a,b),v in zip(coords,values,strict=True):
            table[int(abs(a)),int(abs(b))]=real(v)/norm
        tables.append(X*table*Y.transpose())
    return tables,norms,max(one)


class Hamiltonian:
    """Reconstruct the center and variation from an electrode certificate."""
    def __init__(self,record):
        self.n,L,self.h=record['n'],record['L'],record['h']
        self.L=L
        self.blocks=2*self.n*self.n//L
        counts,cos,basis=fields(L)
        self.x=[-cos[(i*self.h)%L] for i in range(len(counts))]
        local=list(map(rat,record['charges_before_centering']))
        dp=rat(record['p'])-sum(v*m for v,m in zip(local,counts))/L
        local=[v+dp for v in local]
        z=[2*v/(1+v) for v in local]
        self.z=mmax(z)
        J,dJ=rat(record['J']),rat(record['dJ'])
        k=len(counts)
        potential,chi,gap=[list(map(real,r)) for r in np.array(record['center']).reshape(3,k)]
        alpha=[3*J*(1+dJ*u)/(2*(1+v)**2) for u,v in zip(self.x,local)]
        def field(y):
            return combine(basis,counts,y)
        self.Z=field(z)
        self.S=field([v.sqrt() for v in z])
        self.B=field([v*u for v,u in zip(z,self.x)])
        self.C=field([-4*a*c for a,c in zip(alpha,chi)])
        self.V=field([v+constants()[1][-1]*u for v,u in zip(potential,self.x)])
        self.G=field(gap)
        self.variation=real(record['distance'])*(2*L*((1+4*mmax(alpha))**2+1)).sqrt()

    def eigensystems(self,holes=False):
        L=self.L
        for i,(e,de,h,f) in enumerate(mesh(self.n,L)):
            D=average(self.Z,e)+average(self.B,de)+self.V+average(self.C,h)
            H=block_matrix(D,average(self.G,f))
            _,lam,Q,res=eig_frame(H)
            error=fro(res)+self.variation
            gap=min(lam[L],-lam[L-1])-error
            assert gap>0
            W=self.S*Mat([row[L:] for row in Q.tolist()[:L]])
            if holes:
                V=self.S*Mat([row[L:] for row in Q.tolist()[L:]])
                yield i,lam[L:],W,V,error,gap
            else:
                yield i,lam[L:],W,error,gap


def fourier(L,imag=False):
    vals=[(2*R.pi()*i/L).sin() if imag else (2*R.pi()*i/L).cos() for i in range(L)]
    return Mat([[vals[(a*b)%L]/R(L).sqrt() for b in range(L)] for a in range(L)])


def phase_tables(dists,n,L):
    """Project sample phases onto the stated parity under x-y exchange.

    Normal densities are even. A particle-hole product has a single
    d-wave gap and is odd. The separate tip projection does not replace
    this sign on the sample side.
    """
    def axis(offset):
        t=[(i+offset)*2*R.pi()/n for i in range(n)]
        return {d:([(u*d).cos() for u in t],[(u*d).sin() for u in t])
                for d in {a for pair in dists for a in pair}}
    x,y=axis(R(1)/2),axis(R(3)/4)
    def value(i,j,a,b):
        u,v=x[a][0][i],x[a][1][i]
        s,t=y[b][0][j],y[b][1][j]
        return u*s-v*t,v*s+u*t
    def lookup(i,j,a,b,*,odd):
        c,s=value(i,j,a,b)
        d,t=value(i,j,b,a)
        if odd:
            return (c-d)/2,(s-t)/2
        return (c+d)/2,(s+t)/2
    return lookup


def gather(record,heights=(59,65,71),side=3,sigma_mv=20,verbose=False):
    if record['mode']!='archive' or record['h']!=1:
        raise ValueError('requires a one-cycle archived electrode')
    size=len(heights)
    H=Hamiltonian(record)
    L,n=H.L,H.n
    tables,norms,l1=transfer_grids(heights,n)
    area=square(side)
    groups=displacements({'area':area})
    phases=phase_tables(groups,n,L)
    if verbose:
        print('tip',record['tip']['n'],flush=True)
    tip=SpatialTip(record,sigma_mv,side)
    delta={}
    for a,b in groups:
        key=tuple(sorted((abs(a),abs(b)),reverse=True))
        delta.setdefault(key,[]).append((a,b))
    c,s=fourier(L),fourier(L,True)
    # One row per displacement and base site. Columns contain all ordered
    # pairs of heights. Keep each sheet separate until bounding depth.
    totals=[{key:[Mat(size,size) for _ in range(L)] for key in groups} for _ in range(2)]
    low=[[[R(0)]*L for _ in heights] for _ in range(2)]
    errors=[R(0),R(0)]
    low_errors=[R(0),R(0)]
    if verbose:
        print('sample',n,flush=True)
    for idx,E,W,res,gap in H.eigensystems():
        if verbose and idx%512==0:
            print('block',idx,flush=True)
        sheet,v=divmod(idx,H.blocks//2)
        x,y=divmod(v,n)
        diag=[diagonal([A[x+t,(y+t)%n] for t in range(0,n,n//L)]) for A in tables]
        # Real and imaginary projections for all heights at once.
        values=[D*W for D in diag]
        A=Mat([r for C in (c,s) for V in values for r in (C*V).tolist()])
        split=size*L
        # All poles up to 25 meV are captured by the 26 meV center projector
        # with a 1 meV margin. This deliberately overcounts subgap weight.
        use=[j for j,v in enumerate(E) if not v>rat('.026')]
        for u in range(size):
            for j in range(L):
                row=u*L+j
                low[sheet][u][j]+=sum(A[row,k]**2+A[row+split,k]**2 for k in use)
        sigma=tip.sigma
        errors[sheet]+=res*(1/sigma+1/(2*gap))/sigma**2
        low_errors[sheet]+=res/min(rat('.001'),2*gap)
        kernels=zip(*(tip.evaluate(e) for e in E))
        At=A.transpose()
        for key,weights in zip(tip.dists,kernels,strict=True):
            M=A*diagonal(weights)*At
            for a,b in delta[key]:
                ca,sa=phases(x,y,a,b,odd=False)
                dest=totals[sheet][a,b]
                for i in range(L):
                    h=(i-a-b)%L
                    k=[z*L+i for z in range(size)]
                    q=[z*L+h for z in range(size)]
                    dest[i]+=Mat(size,size,[
                        ca*(M[r,t]+M[r+split,t+split])-sa*(M[r+split,t]-M[r,t+split])
                        for r in k for t in q])
    assert idx+1==H.blocks
    # The signed tip Fourier weights have absolute mass <= 1. The
    # omitted opposite transfer has argument >= 350 mV.
    y=rat('.35')/tip.sigma
    assert y>=1
    tail=y*(-y**2/2).exp()/(tip.sigma**2*(2*R.pi()).sqrt())
    scale=H.z*l1**2
    detector_errors=[]
    for k in (0,1):
        e=scale*(errors[k]/H.blocks+tail/2)
        detector_errors.append(clip_bounds(tip.z*e)[1])
        for values in totals[k].values():
            for i,T in enumerate(values):
                values[i]=tip.z*(T/H.blocks+Mat(size,size,[err(e)]*size**2))
    # Conservative current upper bound at a 1 meV resolution, using
    # Cauchy-Schwarz before summing site amplitudes.
    mass=[max(x.upper() for row in layer for x in row)/H.blocks+
          scale*e/H.blocks for layer,e in zip(low,low_errors)]
    return totals,dict(heights=heights,norms=list(map(clip_bounds,norms)),
        l1=clip_bounds(l1),entry_error=detector_errors,sigma_mv=sigma_mv,
        low_tip=clip_bounds(tip.low_mass*tip.z)[1],low_sample=[clip_bounds(v)[1] for v in mass],
        z=clip_bounds(H.z)[1],tip_z=clip_bounds(tip.z)[1])


def generate(record_file,heights=(59,65,71),side=3,sigma_mv=20,verbose=False):
    record=json.loads(record_file.read_text())
    with ctx.workprec(record['precision']):
        terms,info=gather(record,heights,side,sigma_mv,verbose)
        order=list(terms[0])
        def dump(sheet):
            return [[list(map(clip_bounds,T.entries())) for T in sheet[key]] for key in order]
        return dict(source=record_file.name,side=side,order=order,**info,sheets=list(map(dump,terms)))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions must be enabled')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model')
    parser.add_argument('--p',type=int,nargs='+',default=[17])
    args=parser.parse_args()
    for p in args.p:
        name=f'{args.model}_archive_{p}_160_640_d20'
        result=generate(OUT/f'bound_{name}.json',verbose=True)
        save_json(OUT/f'aperture_bound_{name}.json',result)
