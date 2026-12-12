"""Finite-resolution nuclear registration in a mobile-particle calculation.

This is a specified measurement operation on the full thermal state. Its
Fourier support is exactly finite. The map below includes every output
momentum of the retained state. Positions are fractional box coordinates.
"""
from dataclasses import dataclass
from collections import defaultdict
from itertools import product
from math import comb,prod
from flint import arb,acb,acb_mat
from instrument import positive,checked,real,Unresolved
from hamiltonian import add,change,apply
from enclosure import adj,expectation,upper_min

@dataclass(frozen=True)
class Window:
    # Each entry is (species name, tuple of centers). A species can be
    # omitted, in which case all its positions are unobserved.
    centers: tuple
    powers: tuple=(1,1,1)

    @property
    def radius(self):
        if len(self.powers)!=3 or any(type(m)!=int or m<0 for m in self.powers):
            raise ValueError('Use three nonnegative Fourier orders')
        return max(self.powers)

    @property
    def tag_probability(self):
        # Exact for a single tagged nucleus in a translation-invariant
        # state. Applies to arbitrary interactions with the rest.
        return prod(real(comb(4*m,2*m))/2**(4*m) for m in self.powers)

    def series(self,r):
        if len(r)!=3:raise ValueError('A center needs three coordinates')
        out={}
        for q in product(*(range(-m,m+1) for m in self.powers)):
            amp=prod(real(comb(2*m,m+j))/2**(2*m) for m,j in zip(self.powers,q))
            phase=-2*sum(j*real(t) for j,t in zip(q,r))
            out[q]=acb(phase.cos_pi(),phase.sin_pi())*amp
        return out

    def selectors(self,h):
        _=self.radius
        seen=set()
        ops=[]
        for name,rs in self.centers:
            names=[s.name for s in h.species]
            if name in seen or name not in names:raise ValueError('Unknown or repeated species')
            seen.add(name)
            a=names.index(name)
            species=h.species[a]
            if species.electron or len(rs)!=species.number:
                raise ValueError('Give one center for each nucleus of a selected species')
            ops.append((a,[self.series(r) for r in rs]))
        return ops

    @staticmethod
    def insert(h,occ,a,operators):
        """Normalized permutation average. Dynamic programming over all
        assignments of centers to the particles in a single isotope.
        """
        original=occ[a]
        n=len(original)
        front={(change(occ,a,()),(1<<n)-1):acb(1)}
        for l in reversed(range(n)):
            k,spin=original[l]
            normal=real(original[l:].count(original[l])).sqrt()
            back=defaultdict(acb)
            for (state,mask),f in front.items():
                coeff=f/normal/mask.bit_count()
                for j,table in enumerate(operators):
                    if not (mask>>j)&1:continue
                    for q,w in table.items():
                        v=apply(state,a,(add(k,q),spin),True,h.fermi)
                        if v:back[(v[0],mask^(1<<j))]+=v[1]*coeff*w
            front=back
        return {k:v for (k,m),v in front.items() if not m}

    def matrix(self,h,basis,limit=2048):
        ops=self.selectors(h)
        rows=defaultdict(dict)
        for j,(state,n) in enumerate(basis):
            partial={state:acb(1)}
            for a,table in ops:
                step=defaultdict(acb)
                for x,f in partial.items():
                    for k,v in self.insert(h,x,a,table).items():step[k]+=f*v
                partial=step
            for k,v in partial.items():
                if not v.is_zero():
                    rows[(k,n)][j]=v
                    if len(rows)>limit:raise Unresolved('Registration output exceeds dimension limit')
        m=acb_mat(len(rows),len(basis))
        for i,values in enumerate(rows.values()):
            for j,v in values.items():m[i,j]=v
        return list(rows),m

@dataclass
class Registered:
    density: acb_mat
    distance: arb
    trial_probability: arb
    # Includes the error in the initial state.
    full_probability: arb

def condition(h,window,initial,basis,limit=2048,target=None):
    keys,C=window.matrix(h,basis,limit)
    if target is not None:
        index={s:i for i,s in enumerate(target)}
        tmp=acb_mat(len(target),len(basis))
        for i,k in enumerate(keys):
            if k not in index:raise ValueError('Incomplete nuclear image')
            for j in range(len(basis)):tmp[index[k],j]=C[i,j]
        C=tmp
        keys=target
    rho=C*initial.density*adj(C)
    p=positive(expectation(rho),'registration probability')
    # Centering the accepted observable holds the amplification to 1/p.
    error=upper_min(arb(2),initial.distance/p)
    # The initial observable norm bound holds for 2 C^* C - 1 too.
    prob=(p+arb(0,(initial.distance/2).upper())).intersection(arb(0).union(1))
    return keys,Registered(rho/p,error,p,prob)

def example():
    from flint import ctx
    from hamiltonian import Hamiltonian,Species
    from junction import Cut,Meter,prepare
    from pathlib import Path
    import json
    ctx.prec=144
    # One distinguishable moving charge, no fields, periodic zero-mode
    # convention. A genuine thermal mixture. Use orthogonal unequal sides.
    h=Hamiltonian([Species('tag',1,1,'12')],('2','3','4'),'137.036')
    spot=Meter(('0.0','0.0','0.0'),('0.5','0.5','0.5'),(1,))
    out=[]
    for k in (0,1):
        _,basis,t=prepare(h,Cut(k,0,1,'140','0.1'))
        for u in ('0.25','0.75'):
            window=Window((('tag',((u,u,u),)),))
            ids,q=condition(h,window,t,basis)
            assert q.full_probability.contains(window.tag_probability)
            z,c,r=spot.project(h,ids,k+1)
            value=c+expectation(z*q.density)+arb(0,(r*q.distance).upper())
            # Spatial density of the conditioned particle is proportional
            # to cos^4(pi(x-u)), independently in each direction.
            exact=(real('0.5')+(1 if u=='0.25' else -1)*4/(3*arb.pi()))**3
            if not value.contains(exact):raise ArithmeticError('Nuclear acceptance mismatch')
            out.append(dict(k=k,center=u,accepted=len(ids),probability=str(q.full_probability),
                       observed=value.str(26,more=True),analytic=str(exact),distance=str(q.distance)))
    (Path(__file__).resolve().parent/'data/registration.json').write_text(json.dumps(out,indent=2)+'\n')
    print(*(v['observed'] for v in out),flush=True)
if __name__=='__main__':example()
