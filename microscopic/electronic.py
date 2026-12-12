"""No diagonalization. Strict bounds for a voltage coupled only to electrons.

The occupation operator is the free positive compression of a spatial
function. Its nonzero Fourier coefficient is retained exactly. The
bounded commutator witness is supported at finite selected momenta. This
does not impose a basis cutoff on any electron in the actual state.
"""
from flint import arb,ctx
from math import ceil
from instrument import positive,real
from bi2212 import inputs,beta
from passivity import thermal_bounds,dump
from structures import ROOT,expand
import json

def certificate(h,stats,b,extra=0,homogeneous=False,mode='cosine',axis=2):
    if homogeneous and (extra or h.fields):raise ValueError('Require translation symmetry')
    e=next(i for i,s in enumerate(h.species)if s.electron)
    n=h.species[e].number
    q=2*arb.pi()/h.lengths[axis]
    # Adjacent positive spinor spaces have overlap magnitude >= 1/2.
    if not q<h.c:raise ValueError('Increase the selected box length')
    mean=stats['mean']/(n*h.wparticle[e])
    if homogeneous:
        # Triangular shift. A diagonal expectation because the Gibbs state
        # is invariant under all spatial translations.
        m=max(1,int((4*mean).upper().ceil().unique_fmpz()))
        cutoff=2*m+1
        first={'cosine':real(1)/2,'half_terminal':1/arb.pi()}[mode]
        r=first/(4*m)
    else:
        if mode!='cosine':raise ValueError('Only cosine for arbitrary static setup')
        # Discrete commutator inequality, uniform in the center of the cosine
        # and all static structure. See MathematicalNotes for the edge terms.
        m=max(2,int((64*mean).upper().ceil().unique_fmpz()))
        L=8192*m**3
        cutoff=2*L+2
        r=real(1)/(8192*L*m*m)
    qnorm=real(n) if mode=='cosine' else real(n)/2
    # All terms except those touching the selected particle commute.
    p=2*arb.pi()/h.short
    z=arb.pi()*h.short/h.L
    rem=312*h.charge_scale/z**2+arb.pi()*h.short**2/(10*h.volume)
    g=(24*(p*cutoff)**2+144/h.short**2).sqrt()+rem
    coul=2*(stats['Qnorm']-1)*g
    fixed=h.c*q+coul+2*(h.vbound+real(extra))
    return dict(mean_index=mean.upper(),m=real(m),cutoff=real(cutoff),
                witness=positive(r,'electronic commutator').lower(),
                coulomb=coul.upper(),fixed=fixed.upper(),Q=qnorm)

def bound(h,st,c,b,T,v):
    T=positive(real(T),'exposure')
    v=abs(real(v))
    Q=c['Q']
    Ef=st['mean']+2*v*Q
    # For a spinor, norm of alpha dot epsilon_m = 1. Bound
    # creation and annihilation separately by the Fock space energy.
    f=2*Ef
    photon=2*h.c*(h.field_coefficient*f+2*h.omitted_variance).sqrt()
    freq=2*(c['fixed']+photon+2*v*Q)+4*arb.pi()/T
    lower=positive(2*c['witness']**2/(b*T*freq**2),'electronic response').lower()
    upper=2*Q*Q
    if v>0:upper=min(upper.upper(),(4*Q/(T*v)).upper())
    if not upper>lower:raise ArithmeticError('response bounds inconsistent')
    return lower,upper

def audit(h):
    out=[]
    b=beta()
    for extra,hom,mode in [(0,True,'half_terminal'),(0,True,'cosine'),('1000',False,'cosine')]:
        st=thermal_bounds(h,b,extra)
        c=certificate(h,st,b,extra,hom,mode)
        controls=[]
        for duration in ['1e-15','1e-9','1e-6','0.001']:
            T=real(duration)/real('2.4188843265864e-17')
            for V in ['0','0.0003','0.35']:
                v=real(V)/real('27.211386245981')
                lo,hi=bound(h,st,c,b,T,v)
                controls.append(dict(duration_s=duration,voltage_V=V,**dump(dict(lower=lo,upper=hi))))
        out.append(dict(channel=mode,homogeneous=hom,extra_Ha=extra,
                        constants=dump(c),responses=controls))
    return out

def run():
    ctx.prec=192
    rows=[]
    for cell in expand():
        h,_=inputs(cell,1)
        rows.append(dict(cell=cell['source'],cases=audit(h)))
    docs=dict(quantity='mean current divided by applied voltage in atomic units. At zero use the derivative.',
              pulse='time window as in passivity.json, electron-only voltage coupling',
              cells=rows)
    (ROOT/'data/electronic.json').write_text(json.dumps(docs,indent=2)+'\n')
    for case in rows[0]['cases']:
        v=case['responses'][-1]
        print(case['channel'],case['homogeneous'],arb(v['lower']).str(8),arb(v['upper']).str(8))

if __name__=='__main__':run()
