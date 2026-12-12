"""An all-particle sign certificate for a specified interacting control.

One electron and one charge +1 nucleus, point Coulomb force, quantum
transverse radiation with unbounded occupations and arbitrarily high
frequencies. The projected space used for the *estimate* moves during
the gate. See MathematicalNotes.md for the estimates on its complement.
This high-energy control is not a cuprate or a Josephson junction.
"""
import json
from pathlib import Path
from dataclasses import dataclass
from fractions import Fraction as Q
from math import factorial,prod
from flint import arb,ctx
from instrument import normalize,real,positive,checked,phases,decision,transfer,Sweep,Unresolved
from coulomb_gate import Cell,shell4
from null_channel import ChargePulse
from radiation import Cavity
from enclosure import plus_error

@dataclass(frozen=True)
class Control:
    L: str='0.04'
    c: str='137.036'
    M: str='1836.15'
    beta: str='150000'
    uv: str='0.04'
    duration: str='3.3'
    contrast: str='0.07'
    grid: int=40
    step: str='0.097'
    stencil: int=12

class Bound:
    def __init__(self,t):
        l,c,M,b,p,w,f2,E,k=Cell(t.L,t.c,t.M,t.beta).parameters()
        eta,_=Cavity(t.uv,0).uv_bound(l,c)
        # A sharper Coulomb inequality than the 208 bound in coulomb_gate.
        r=real('0.1')
        fe=E-k*(25*arb.pi()**3/16+1/r)
        fn=3*w/4
        offset=k*(52*r)+4*c*c*eta/w+eta/(2*M)
        base=min(fe.lower(),fn.lower())
        gap=positive(base-offset,'gap')
        # Zero-total-momentum Gibbs state. The spin doublet trial has
        # expectation h. All eigenvectors at energy <=h obey the
        # one-block residual inequality. The rest have a heat tail.
        b2=k*k*shell4(22)+c*c*eta+eta**2/(2*M**2)
        time=min(b.lower(),(80/gap).lower())
        y=(-time*fe).exp()
        logF=Cavity(t.uv,0).log_partition(l,c,3*time/2)
        # photon comparison is 3/4 F, log_partition uses F/2.
        tail=(time*offset).exp()*((1+24*y*(1+y)/(1-y)**3+2*y/(1-y))*logF.exp()-1)
        self.sqrtq=positive((b2/gap**2+tail.upper()).sqrt(),'initial leakage')
        self.gap=gap
        self.E=E
        self.rho=p*p/(2*M*E)
        self.photon=p*eta.sqrt()/(M*E)
        self.norm=b2.sqrt()/E
        self.T=positive(real(t.duration),'duration')
        self.eta=eta
        self.tail=tail.upper()
    def local_charge(self,t):
        """Electron first cosine about the moving nuclear position.
        This bounded relative density is measured before any drive.
        It does not use the current or the fit. The sign is for electron
        number, so the corresponding charge in units of e has opposite sign.
        """
        l,c,M,b,p,w,f2,E,k=Cell(t.L,t.c,t.M,t.beta).parameters()
        s=shell4(22)
        eta=self.eta
        energy=E+p*p/(2*M)
        a2=(E+2*c*c)/(2*(E+c*c))
        gamma=(a2/2).sqrt()
        # Norm on a vector with the two opposite one-unit kicks in C P.
        row=gamma*(k*(2*s).sqrt()+c*eta.sqrt()+p*eta.sqrt()/M+eta/(M*arb(2).sqrt()))
        b2=k*k*s+c*c*eta+eta**2/(2*M**2)
        eps=b2.sqrt()/self.gap
        lam=b2/self.gap
        centre=2*k*a2/(energy+arb(0).union(lam.upper()))
        error=eps*eps+2*row*eps/energy+centre*eps*eps+2*self.tail
        ans=plus_error(centre,error)
        return positive(ans,'conditional excess electron density')
    def integrated(self,u):
        u=abs(real(u))
        T,r=self.T,self.rho
        # phi = z cos(x) + a sin^2(x), z=u*s, a=r*u²*s³/3.
        # ||(i phi'' + phi'^2 - z² sin² x)||_2
        # <= |z|/sqrt(2) + 2a + 2 |z|a + a².
        Z=u*T
        A=r*u*u*T**3/3
        nuc=r*T*(Z/(2*arb(2).sqrt())+A/2+2*Z*A/5+A*A/7)
        field=self.photon*T*(Z/2+A/4)
        return self.norm*T+nuc+field
    def delta(self,u):
        v=self.sqrtq+self.integrated(u)
        return checked(2*v*v,'response error')

def derivative(current,v,h,n,frequency,norm):
    """Lagrange interpolation through the origin and n equispaced pairs.
    With an order 2n+1 derivative bound the error follows by repeated Rolle.
    Origin here denotes the centre v. Its coefficient vanishes.
    """
    if not isinstance(n,int) or n<1 or not h>0:raise ValueError('Bad stencil')
    f=positive(real(frequency),'frequency')
    scale=positive(real(norm),'readout bound')
    d=arb(0)
    if type(h) not in (int,Q):raise ValueError('Exact grid step required')
    nodes=[Q(2*j+1,2)*h for j in range(n)]
    for u in nodes:
        w=prod(b*b/(b*b-u*u) for b in nodes if b!=u)/(2*u)
        d+=real(w)*(current(v+u)-current(v-u))
    error=scale*f**(2*n+1)*real(prod(t*t for t in nodes))/factorial(2*n+1)
    return plus_error(d,error)

def experiment(t,j,K=12,depth=13,debug=False):
    bound=Bound(t)
    x=phases(10)[j]
    amp=1+real(t.contrast)*x
    p=ChargePulse(K,amp,t.duration,t.L,t.c,t.beta)
    def current(v):
        if v==0:return arb(0)
        return plus_error(p.current(v),amp*bound.delta(amp*real(v))/p.time)
    def G(v):
        return derivative(current,v,Q(t.step),t.stencil,4*p.time*amp,amp/p.time)
    grid=[Q(3*i,5*t.grid)*2 for i in range(1,t.grid+1)]
    Y=[current(v) for v in grid]
    if debug:print('bounds',*[x.str(5) for x in (amp,bound.sqrtq,bound.norm,bound.rho,
        bound.delta(2*amp),G(Q(165,100)),G(Q(222,100)) )],flush=True)
    # The oracle encloses all odd samples. Half-translation symmetry yields exact parity.
    fit=Sweep(grid,Y,[-v for v in Y],0).certify(depth=depth)
    result=dict(site=j,K=K,x=x,amplitude=amp,g0=fit.g0,width=fit.width,
        im=fit.im,background=fit.nuisance,
        relative_residual_upper=(fit.loss.upper()/(2*sum(v*v for v in Y))).sqrt().upper(),
        visited=fit.visited,kept=fit.kept)
    low=[(v,G(v)) for v in map(Q,('0.08','0.2','0.32','0.44'))]
    from instrument import parabola
    a,b=parabola(low)
    if not a<0:raise Unresolved('Overlap not resolved')
    result.update(overlap_curvature=a)
    # Both acquisitions use exactly the same gate, preparation and overlap.
    # Thus a1/a2=1 and b1-b2=0 exactly. Their independent errors must not
    # be charged twice. Transfer is the identity at the true values.
    for top in [165,222]:
        g=positive(G(Q(top,100)),'normalization conductance')
        result['G'+str(top)]=g
        result['P'+str(top)]=normalize(fit.g0,g)
        result['aux'+str(top)]=normalize(fit.im,g)
    result.update(chain_truncation=p.max_leak)
    return result

def instance(job):
    t,j,K,depth=job
    ctx.prec=180
    v=experiment(t,j,K,depth)
    out={}
    for name,a in v.items():
        if isinstance(a,arb):
            u=checked(a,name).str(58,more=True)
            if not arb(u).contains(a):raise ArithmeticError('Serialization')
            out[name]=u
        else:out[name]=a
    return out

def solve(t=Control(),K=14,depth=13):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    ctx.prec=180
    with ProcessPoolExecutor(6,mp_context=mp.get_context('fork')) as pool:
        sites=list(pool.map(instance,[(t,j,K,depth)for j in range(6)]))
    row=dict(parameters=vars(t),depth=depth,K=K,sites=sites,
             electron_cosine_about_nucleus=Bound(t).local_charge(t).str(58,more=True),
             analytic={k:v.str(58,more=True)for k,v in vars(Bound(t)).items()})
    all_sites=sites+sites[-2:0:-1]
    for k in ['g0','width','P165','P222']:
        print(k,*(arb(s[k]).str(4,more=True) for s in sites))
    for k in ['P165','P222','aux165','aux222']:
        P=[arb(s[k]) for s in all_sites]
        d=decision(P,minimum='0.05')
        print(k,d.A.str(7,more=True),d.verdict)
        row[k]={k:v.str(58,more=True)if isinstance(v,arb) else v for k,v in vars(d).items()}
    return row

def run():
    rows=[solve(K=14,depth=14),solve(K=16,depth=15)]
    for row in rows:
        for k,expected in zip(('P165','P222','aux165','aux222'),('negative','positive')*2):
            if row[k]['verdict']!=expected:raise Unresolved(k+' not certified')
    (Path(__file__).resolve().parent/'data/pair_map.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':run()
