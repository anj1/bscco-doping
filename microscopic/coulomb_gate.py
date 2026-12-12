"""Nonzero response with continuum, point charges, finite nuclear mass and radiation.

This is a verification problem for the microscopic enclosure machinery, not
a cuprate or a surrogate for it. Atomic units, periodic Coulomb, free-positive
spinor projection, two transverse field modes. Initial Gibbs ensemble in the
sector of zero total three-momentum. The driving voltage breaks that symmetry.
Only real and complex balls enter the certificate. See MathematicalNotes.md.
"""
from flint import ctx,arb,acb,acb_mat
from math import factorial
from dataclasses import dataclass
from pathlib import Path
from instrument import positive,checked,real,Unresolved
import json

@dataclass(frozen=True)
class Cell:
    L: str='0.02'
    light: str='137.036'
    mass: str='1836.15'
    beta: str='150000'

    def parameters(self):
        l,c,M,b=map(real,(self.L,self.light,self.mass,self.beta))
        for z in (l,c,M,b):positive(z,'cell constant')
        p=2*arb.pi()/l
        w=c*p
        f2=2*arb.pi()/(w*l**3)
        # f multiplies one annihilation operator in the momentum p - q A/c.
        E=(w*w+c**4).sqrt()-c*c
        k=1/(arb.pi()*l)
        return l,c,M,b,p,w,f2,E,k

def shell4(R=10):
    """Sum_{q != 0} |q|^{-4} bounded with integer max-norm shells."""
    from collections import Counter
    from itertools import product
    q=Counter(i*i+j*j+k*k for i,j,k in product(range(-R,R+1),repeat=3))
    del q[0]
    return sum(real(a)/(j*j) for j,a in q.items())+real(26)/R

def calibrate(cell):
    l,c,M,b,p,w,f2,E,k=cell.parameters()
    a=real(208)*k
    # For any spinor, Coulomb >= -a(1+|m|_infty). Completing
    # the square spends one quarter of the free photon energy.
    fn=3*w/4
    fe=E-a
    g2=2*c*c*f2
    h=f2/M
    offset=a+4*g2/w+h
    base=min(fe.lower(),fn.lower())
    gap=positive(base-offset,'comparison gap')
    # Coupling to Q from the two spin states in P. The spin-flip
    # overlap at one momentum kick is the free spinor lower component.
    b12=E/(2*(E+c*c))
    B2=k*k*shell4()+g2*b12+2*(f2/M)**2
    # W=fe*r+fn*n. On Q, H-h >= (gap/base) W. Absorb the P-Q
    # matrix element and reserve 1/100 of that form for the entropy.
    eta=real('0.495')
    ratio=gap/base
    # Sum_r>0 (24r^2+2)y^r <= 26 y(1+y)/(1-y)^3.
    # Avoid astronomically small exponentials by evaluating at a
    # smaller certified time and exploiting monotonicity.
    s=min((b*ratio/100).lower(),(real(30)/base).lower())
    y=(-s*fe).exp()
    z=(-s*fn).exp()
    logratio=((1+26*y*(1+y)/(1-y)**3)/(1-z)**2).log()
    thermal_shift=B2/(eta*gap)
    q=(thermal_shift+logratio/b)/((1-eta-real('.01'))*gap)
    if not (q>0 and q<1): raise Unresolved('Thermal comparison gives a trivial bound')
    # Compare a bounded final measurement with P rho P and then normalize.
    state=2*q.sqrt()+2*q
    return dict(E=E,omega=w,Coulomb_scale=k,photon_coupling=g2.sqrt(),
        excitation_gap_bound=gap,thermal_PQ_norm=B2.sqrt(),gibbs_leakage=q,state_error=state,
        log_heat_ratio=logratio,entropy_time=s,zero_point=h)

def orbital(k,p,c):
    u=real(k)*p
    e=((c*u)**2+c**4).sqrt()-c*c
    a=((e+2*c*c)/(2*(e+c*c))).sqrt()
    b=a*c*u/(e+2*c*c)
    return a,b,e

def pulse(cell,cal,Vratio='0.62',duration='2.35',shell=14):
    """The drive on [0,t] is V(cos(k x_n)-cos(k x_e)).
    Certify the change of the electron density cosine (the weighted
    change of particle count). The two signs reverse the voltage.
    """
    l,c,M,beta,p,w,f2,E,k=cell.parameters()
    tau=positive(real(duration)/E,'gate time')
    V=real(Vratio)*E
    n=2*shell+1
    cos=acb_mat(n,n)
    H=acb_mat(n,n)
    # The spin dependence cancels exactly on the collinear trial chain.
    for i in range(n):
        a,b,e=orbital(i-shell,p,c)
        H[i,i]=e
        if i>0:
            u=(a*d+b*f)/2
            H[i,i-1]=H[i-1,i]=-V*u
            cos[i,i-1]=cos[i-1,i]=u
        d,f=a,b
    U=(H*acb(0,-tau)).exp()
    col=acb_mat([[U[j,shell]] for j in range(n)])
    resp=(col.conjugate().transpose()*cos*col)[0,0]
    if not resp.imag.contains(0):raise AssertionError('nonreal contraction')
    # Compare this trial propagation to the full propagator. The nucleus
    # follows its own driven finite chain. The bounded electron observable
    # is independent of that normalized factor. No cutoff in the true state.
    z=abs(V)*tau
    leakage=2*z.exp()*z**(shell+1)/factorial(shell+1)
    coul=tau*k*(shell4()*n).sqrt()
    photon=tau*(2*f2*c*c).sqrt()
    # The linear nuclear radiation term vanishes for p_y=0.
    pair=tau*arb(2).sqrt()*f2/M
    dynamic=2*(leakage+coul+photon+pair)
    rad=dynamic+cal['state_error']
    # Exact initial Fourier coefficient is zero by total momentum.
    result=checked(resp.real+arb(0,rad.upper()),'final response')
    return dict(V_over_gap=real(Vratio),time=tau,shell=real(shell),trial=resp.real,
                omitted_Coulomb=coul,omitted_radiation=photon,omitted_diamagnetic=pair,
                omitted_drive=leakage,dynamical_error=dynamic,full_error=rad,
                density_change=result,lower=result.lower(),upper=result.upper())

def run():
    ctx.prec=176
    cell=Cell()
    cal=calibrate(cell)
    out={'configuration':vars(cell),'equilibrium':{k:str(v) for k,v in cal.items()}}
    for k,v in cal.items():print(k,v.str(9))
    out['drives']=[]
    for m in (7,10,14):
        for s in ('0.62','-0.62'):
            v=pulse(cell,cal,s,shell=m)
            print(m,s,'trial',v['trial'].str(8),'radius',v['full_error'].str(8),
                  v['lower'].str(8),v['upper'].str(8))
            if not v['density_change']*real(s)>0:raise Unresolved('Response sign not certified')
            out['drives'].append({k:str(t)for k,t in v.items()})
    (Path(__file__).resolve().parent/'data/coulomb_gate.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':run()
