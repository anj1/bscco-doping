"""Unbinned derivative and pair amplitudes for the three-particle removal model.

The normal and anomalous measures of a plaquette are compressed by moments
with certified Taylor remainders. The coherent response comes from the
independent calculation in aperture_bound.py.
"""
if __name__=='__main__':
    from bridge_limits import cap_memory
    cap_memory()

import argparse
from math import comb, factorial, frexp, ldexp
import json
from flint import arb_poly as Poly

from aperture import apertures, displacements
from aperture_bound import Hamiltonian, transfer_grids, fourier, phase_tables
from aperture_cone import load, low_bound
from bridge_output import save_json
from differential_bound import GaussianTip
from proofmath import (R, Mat, ctx, rat, real, mesh, diagonal, err, clip_bounds)
from response_model import OUT


def anchor(E):
    m,p=frexp(float(E.mid()))
    a=ldexp(.625 if m<.75 else .875,p)
    if not (E>0 and abs(real(a)-E)*5<=real(a)):
        raise ArithmeticError('invalid geometric expansion')
    return a


class Anomalous:
    """Expand both energy arguments in relative bins. Weights may be signed."""
    degree=21

    def __init__(self):
        self.bins={}
        self.minimum=R(10)
        self.cache={}

    def add(self,E,w):
        a=anchor(E)
        self.minimum=min(self.minimum,E.lower())
        if a not in self.bins:
            self.bins[a]=[R(0)]*(self.degree+1)
        d=real(a)-E
        arr=self.bins[a]
        for i in range(len(arr)):
            arr[i]+=w
            w*=d

    def coefficients(self,a):
        if a not in self.cache:
            c=[R(0)]*(self.degree+1)
            for b,M in self.bins.items():
                t=real(a)+real(b)
                for k in range(self.degree+1):
                    h=1/(t**(k+1))
                    for r in range(k+1):
                        c[r]+=comb(k,r)*M[k-r]*h
            self.cache[a]=c
        return self.cache[a]

    def at(self,E):
        a=anchor(E)
        d=real(a)-E
        val=R(0)
        for t in reversed(self.coefficients(a)):
            val=val*d+t
        # The exact denominator is >= min E_t. The geometric tail has
        # exact magnitude |ratio|^(degree+1) times this inverse.
        return val+err(1/(5**(self.degree+1)*self.minimum))


def triple(arrays):
    """Convolve factorial-scaled moments by formal series multiplication."""
    def mul(a,b):
        return [sum((a[i]*b[k-i] for i in range(k+1)),Poly([])) for k in range(len(a))]
    a,b,f=arrays
    return mul(b,[x-y for x,y in zip(mul(a,b),mul(f,f))])


class Satellites(GaussianTip):
    degree=10
    dists=((0,0),(1,0),(1,1))

    def __init__(self,record,sigma_mv):
        super().__init__(sigma_mv)
        # With four poles the total dimensionless deviation is <= 0.100004.
        self.tail=(10395*rat('.100004')**11 /
                   ((2*R.pi()).sqrt()*self.sigma**2*factorial(11)))
        data=record['tip']
        nt=data['n']
        p=rat('.17')
        self.z=2*p/(1+p)
        self.mass=(1-p)*(1-self.z)/2
        aa=3*rat(record['J'])/(2*(1+p)**2)
        mu,chi,gap=[real(data[name])+err(rat(data['radius'])) for name in ('mu','chi','gap')]
        bins={}
        self.pair={(1,0):Anomalous(),(2,0):Anomalous()}
        empty_low,full_low=R(0),R(0)
        for i,q in enumerate(mesh(nt,1)):
            e,_,h,f=[v[0] for v in q]
            v=self.z*e-4*aa*h*chi-mu
            E=(v*v+(gap*f)**2).sqrt()
            full=(1-v/E)/(4*nt*nt)
            empty=(1+v/E)/(4*nt*nt)
            cross=gap*f*f/(4*nt*nt*E)
            if not E>rat('.025'):
                empty_low+=empty
                full_low+=full
            self.pair[1,0].add(E,2*cross)
            self.pair[2,0].add(E,8*h*cross)
            k,d=self.center(E)
            if k not in bins:
                bins[k]=[[R(0)]*(self.degree+1) for _ in range(7)]
            q=h*h-f*f
            for arr,w in zip(bins[k],(empty,full,empty*h,full*h,cross,empty*q,full*q)):
                for j in range(self.degree+1):
                    arr[j]+=w
                    w*=d
        assert i+1==2*nt**2
        self.finish(bins,p,empty_low,full_low)

    def finish(self,bins,p,empty_low,full_low):
        last=max(bins)
        def moments(j):
            return [Poly([bins[k][j][r]/factorial(r) if k in bins else R(0)
                          for k in range(last+1)]) for r in range(self.degree+1)]
        a,b,c,d,f,g,h=map(moments,range(7))
        zero=[Poly([]) for _ in a]
        local=triple((a,b,zero))
        edge=triple((c,d,f))
        diag=triple((g,h,zero))
        def modes(u,v,w):
            return (u+v*2+w,u-w,u-v*2+w)
        masses=modes(*(q[0](R(1)) for q in [local,edge,diag]))
        assert min(masses)>0
        D0=local[0](R(1))
        assert D0.contains((1+p)*(1-p)**2/8)
        self.norms=masses
        self.low_local=self.mass*empty_low*full_low**2/D0
        self.low_plaquette=self.mass*empty_low*full_low**2/min(masses)
        self.moments=[]
        normalized=[]
        for r,(u,v,w) in enumerate(zip(local,edge,diag)):
            x,y,z=(q*(1/m) for q,m in zip(modes(u,v,w),masses))
            normalized.append([(x+y*2+z)*(R(1)/4),(x-z)*(R(1)/8),(x-y*2+z)*(R(1)/16),u*(1/D0)])
        for j,polys in enumerate(zip(*normalized)):
            total=polys[0](R(1))
            assert total.contains(1 if j in (0,3) else 0)
            self.moments.append({k:[q[k]*factorial(r) for r,q in enumerate(polys)]
                                 for k in range(3*last+1)})


def projection(U,operators,c,s):
    rows=[op*U for op in operators]
    return Mat([r for C in (c,s) for V in rows for r in (C*V).tolist()])


def contract(M,cos,sin,L,nh,a,b):
    """C and S rows represent the real and imaginary site amplitudes."""
    d=L*nh
    k=range(d)
    return [Mat(nh,nh,[
        cos*(M[r,t]+M[r+d,t+d])-sin*(M[r+d,t]-M[r,t+d])
        for r in k[i::L] for t in k[(i-a-b)%L::L]]) for i in range(L)]


def gather(record,info,verbose=False):
    heights=info['heights']
    nh=len(heights)
    h=Hamiltonian(record)
    n,L=h.n,h.L
    c,s=fourier(L),fourier(L,True)
    tables,_,l1=transfer_grids(heights,n)
    groups=displacements({'cross':apertures()['cross']})
    phases=phase_tables(groups,n,L)
    if verbose:
        print('tip',record['tip']['n'],flush=True)
    tip=Satellites(record,info['sigma_mv'])
    keys=list(tip.dists)+['local']+list(tip.pair)
    def selected(key):
        if key=='local':
            return [(0,0)]
        return [(a,b) for a,b in groups if tuple(sorted((abs(a),abs(b)),reverse=True))==key]
    accum=[{delta:[Mat(nh,nh) for _ in range(L)] for delta in selected(key)} for key in keys]
    eJ,eG=R(0),R(0)
    for idx,E,W,V,res,gap in h.eigensystems(True):
        if verbose and idx%512==0:
            print('block',idx,flush=True)
        x,y=divmod(idx%(h.blocks//2),n)
        ops=[diagonal([A[x+t,(y+t)%n] for t in range(0,n,n//L)]) for A in tables]
        U=projection(W,ops,c,s)
        Ut=U.transpose()
        Vt=projection(V,ops,c,s).transpose()
        normal=list(zip(*(tip.evaluate(v) for v in E)))
        for j,(key,out) in enumerate(zip(keys,accum)):
            paired=j>=len(normal)
            if paired:
                M=U*diagonal([tip.pair[key].at(v) for v in E])*Vt
                M=(M+M.transpose())/2
            else:
                M=U*diagonal(normal[j])*Ut
            for (a,b),dest in out.items():
                # Exchanging sample axes reverses the anomalous block.
                ca,sa=phases(x,y,a,b,odd=paired)
                if paired and abs(a)<abs(b):
                    ca,sa=-ca,-sa
                terms=contract(M,ca,sa,L,nh,a,b)
                for i,v in enumerate(terms):
                    dest[i]+=v
        eG+=res*(1/tip.sigma+1/(2*gap))/tip.sigma**2
        eJ+=res/(gap*(gap+tip.pair[1,0].minimum))
    assert idx+1==h.blocks
    scale=h.z*l1**2
    errors=[scale*eG/h.blocks*tip.mass,scale*eJ/h.blocks*tip.z]
    for j,out in enumerate(accum):
        paired=int(j>=4)
        factor=(tip.mass,tip.z)[paired]
        for vector in out.values():
            for i,v in enumerate(vector):
                vector[i]=v*(factor/h.blocks)+Mat(nh,nh,[err(errors[paired])]*nh**2)
    return accum,dict(masses=list(map(clip_bounds,tip.norms)),per_entry=list(map(clip_bounds,errors)),
                     low_plaquette=clip_bounds(tip.low_plaquette)[1],
                     low_local=clip_bounds(tip.low_local)[1])


def combine_contact(info,terms,metadata):
    """Store the three-by-three matrix multiplying arbitrary mixtures of heights."""
    order=info['heights']
    n=len(order)
    coherent=load(info)
    size=len(coherent[0][0,0])
    areas={'cross':apertures()['cross']}
    def contract_map(parts):
        result=[Mat(n,n) for _ in range(size)]
        for key,names in displacements(areas).items():
            for part in parts:
                if key not in part:
                    continue
                for shift,w in names['cross'].items():
                    for i in range(size):
                        value=part[key][(i+shift)%size]
                        result[i]+=(value+value.transpose())*w/2
        # Enforce the reflection identity as an independent consistency check.
        for i,A in enumerate(result):
            assert A.overlaps(result[-i%size])
        return [list(map(clip_bounds,A.entries())) for A in result[:size//2+1]]
    data=dict(source=info['source'],heights=order,**metadata,coherent=contract_map(coherent),
              plaquette=contract_map(terms[:3]),local=contract_map(terms[3:4]),
              pair=contract_map(terms[4:]))
    for label in ('local','plaquette'):
        low=real(info['low_tip'])+real(metadata['low_'+label])
        # After completing the removal sum the occupied mass is (1-p_t)/2,
        # larger than the coherent residue used by aperture_cone.
        data['bound_pA_'+label]=low_bound(dict(info,low_tip=clip_bounds(low)[1]),5,R(0),
                                         range(n),occupied_upper=(1-rat('.17'))/2)
    return data


def generate(model,p,verbose=False):
    from pair_check import check_unbinned
    name=f'{model}_archive_{p}_160_640_d20'
    info=json.loads((OUT/f'aperture_bound_{name}.json').read_text())
    rec=json.loads((OUT/info['source']).read_text())
    with ctx.workprec(rec['precision']):
        data=combine_contact(info,*gather(rec,info,verbose))
    # A reflection-even calculation can pass the site symmetry check by
    # cancelling identically. Check with explicit unsymmetrized phases too.
    check_unbinned(data,rec)
    save_json(OUT/f'dressed_{name}.json',data)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions must be enabled')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model')
    parser.add_argument('--p',type=int,nargs='+',default=[17])
    options=parser.parse_args()
    for p in options.p:
        generate(options.model,p,True)
