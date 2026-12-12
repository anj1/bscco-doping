"""Countable transverse cavity with a specified ultraviolet form factor.

The continuous parameter 'scale' is the roll-off in reciprocal lattice
units. Changing it changes the physical definition of the operator.
Changing the nonnegative integer 'shell' only changes the computation.
"""
from dataclasses import dataclass
from pathlib import Path
import json
from flint import arb,ctx
from hamiltonian import Mode,cube,num,ZERO,Species,Hamiltonian,electrons
from instrument import real,positive
from enclosure import low_state

def cross(a,b):
    return tuple(a[(i+1)%3]*b[(i+2)%3]-a[(i+2)%3]*b[(i+1)%3] for i in range(3))

@dataclass(frozen=True)
class Cavity:
    scale: object
    shell: int
    def retained(self,L,c,volume=None,metric=(1,1,1)):
        if volume is None:volume=L**3
        if not isinstance(self.shell,int) or self.shell<0:raise ValueError('Bad photon cutoff')
        k=positive(real(self.scale),'form factor length')
        modes=[]
        for q in cube(self.shell):
            if q==ZERO:continue
            u=cross(q,(0,0,1) if q[:2]!=(0,0) else (1,0,0))
            nsq=sum((d*x)*(d*x) for x,d in zip(q,metric))
            w=2*arb.pi()*c/L*real(nsq).sqrt()
            t=(2*arb.pi()/(volume*w)).sqrt()/(1+nsq/k**2)
            for second in (False,True):
                modes.append(Mode(q,u,t,w,second))
        return modes

    def uv_bound(self,L,c,volume=None):
        if volume is None:volume=L**3
        # For each of two polarizations, |f_q|^2 <=
        # L scale^4/(c volume |q|^5). The max-norm j shell has <=26 j^2 points.
        # Sum_{j>K} j^(-3) <= 1/(2K^2), or <= 3/2 for K=0.
        h=real(1)/(2*self.shell**2) if self.shell else real(3)/2
        eta=52*h*real(self.scale)**4*L/(c*volume)
        omega=2*arb.pi()*c/L*(self.shell+1)
        return eta.upper(),omega.lower()

    def omitted(self,L,c,volume,metric,extra=0):
        # Sum explicitly through a shell and use an integral majorant
        # for the rest. Multiplicity counts all octants and polarizations.
        crude,w=self.uv_bound(L,c,volume)
        K=max(self.shell,extra)
        if K==self.shell:return crude,w,(crude/w).upper()
        from itertools import product
        k=real(self.scale)
        a=2*arb.pi()*c/L
        squares=[[d*d*j*j for j in range(K+1)]for d in metric]
        f=g=arb(0)
        for q in product(range(K+1),repeat=3):
            if max(q)<=self.shell:continue
            m2=real(sum(u[j] for u,j in zip(squares,q)))
            # Two transverse polarizations, and both signs of each
            # nonzero momentum component.
            mult=2**(4-q.count(0))
            F=mult/(1+m2/k**2)**2
            f+=F/m2.sqrt()
            g+=F/m2
        f+=52*k**4/(2*K**2)
        g+=52*k**4/(3*K**3)
        eta=(f*L/(c*volume)).upper()
        rel=(g*L/(a*c*volume)).upper()
        return min(eta,crude),w,min(rel,(crude/w).upper())

    def log_partition(self,L,c,t):
        # Tr exp(-t H_ph/2) on the omitted free Fock space.
        y=(-t*arb.pi()*c/L).exp()
        z=1/positive(1-y,'mode summability')
        B=1+self.shell
        tail=y**B*(B**2*z+2*B*y*z**2+y*(1+y)*z**3)
        return (52*tail/positive(1-y**B,'photon normalization')).upper()

def run():
    ctx.prec=160
    results=[]
    for j in [0,1,2,3,5,10,40,100]:
        c=Cavity('0.25',j)
        L=real('0.2')
        speed=real('137.036')
        e,w=c.uv_bound(L,speed)
        r=dict(shell=j,omitted_variance=str(e),omega_min=str(w))
        if j<=2:
            h=Hamiltonian([electrons(2),Species('ion',1,2,'1')],L,speed,radiation=c)
            bp,dp=h.photon_tail(0,0)
            r.update(modes=len(h.modes),weight=str(dp),raw=str(bp))
            if j<=1:
                cert,heat,b=h.build(0,0,3)
                q=low_state(cert,heat,'150000')
                r.update(distance=str(q['distance']),Qpopulation=str(q['excited_probability']))
        results.append(r)
        print(j,e.str(7),r.get('distance',''))
    (Path(__file__).resolve().parent/'data/radiation.json').write_text(json.dumps(results,indent=2)+'\n')

if __name__=='__main__':run()
