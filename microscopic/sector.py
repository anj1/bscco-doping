"""Sparse matrix elements of the full moving point pair in the K=0 sector.
Arbitrary plane-wave and photon occupation cutoffs. All discarded channels
are accounted for, including an infinite sum of momentum transfers.
"""
from itertools import product
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import json
from flint import acb,acb_mat,arb,ctx
from instrument import real,positive
from coulomb_gate import Cell,calibrate,orbital
from enclosure import Certificate,expectation,identity,plus_error

def cube(R):return product(range(-R,R+1),repeat=3)
def abs3(q):return max(map(abs,q))
def num(q):return sum(x*x for x in q)
def step(q,delta):return (q[0],q[1],q[2]+delta)
def counts(N):
    return [(i,n-i) for n in range(N+1) for i in range(n+1)]

def photon(n):
    # signed mode index, output occupations, ladder coefficient, change of P_z
    for j,d in enumerate([1,-1]):
        for h in [1,-1]:
            if n[j]==0 and h<0:continue
            u=list(n)
            u[j]+=h
            yield (tuple(u),real(max(n[j],u[j])).sqrt(),d*h)

class Pair:
    def __init__(self,cell):
        self.cell=cell
        self.l,self.c,self.M,self.beta,self.p,self.w,self.f2,self.E,self.k=cell.parameters()
        self.f=self.f2.sqrt()
        a=208*self.k
        self.shift=1+a+8*self.c**2*self.f2/self.w
        self.fe=positive(self.E-a,'electronic comparison coefficient')
        self.fn=3*self.w/4
        # Cache only within this problem and current precision.
        self.spin=lru_cache(None)(self.spin)

    def weight(self,q,n):return 1+self.fe*abs3(q)+self.fn*sum(n)

    def spin(self,q,s):
        # Positive free Dirac spinors with u^*u=1.
        x,y,z=q
        c=self.c
        E=((c*self.p)**2*num(q)+c**4).sqrt()-c*c
        a=((E+2*c*c)/(2*(E+c*c))).sqrt()
        b=a*c*self.p/(E+2*c*c)
        if not s:return (acb(a),acb(0),acb(b*z),acb(b*x,b*y))
        return (acb(0),acb(a),acb(b*x,-b*y),acb(-b*z))

    @staticmethod
    def dot(u,v):return sum(a.conjugate()*b for a,b in zip(u,v))

    def act(self,state,end):
        """Every nonzero entry for max|q|<=end, plus all radiation kicks."""
        q,s,n=state
        out=defaultdict(acb)
        v=self.spin(q,s)
        kn=step(q,n[0]-n[1])  # minus the nuclear momentum
        out[state]+=((self.c*self.p)**2*num(q)+self.c**4).sqrt()-self.c**2
        out[state]+=self.p**2*num(kn)/(2*self.M)+self.w*sum(n)
        # Multiplication by the mean-zero periodic Coulomb Green function.
        for k in cube(end):
            if k==q:continue
            a=-self.k/num(tuple(v-w for v,w in zip(k,q)))
            for r in [0,1]:
                out[(k,r,n)]+=a*self.dot(self.spin(k,r),v)
        # A has two traveling modes, both polarized along y.
        a,b,c,d=v
        ay=(-1j*d,1j*c,-1j*b,1j*a)
        for m,l,dp in photon(n):
            k=step(q,-dp)
            for r in (0,1):
                out[(k,r,m)]+=self.c*self.f*l*self.dot(self.spin(k,r),ay)
            out[(q,s,m)]+=kn[1]*self.p*self.f*l/self.M
            for h,l2,_ in photon(m):
                out[(q,s,h)]+=self.f2*l*l2/(2*self.M)
        return out

    def comparison(self,K,N):
        """Geometric-series upper bound on tr_Q exp(-t W)."""
        def heat(t):
            y=(-t*self.fe).exp()
            z=(-t*self.fn).exp()
            # Number of spatial lattice points at radius j>0: 24j^2+2.
            # Upper bounds on the tails are evaluated without cancellation.
            y0=1/(1-y)
            B=K+1
            tail_e=y**B*(24*(B**2*y0+2*B*y*y0**2+y*(1+y)*y0**3)+2*y0)
            inner_e=1+sum((24*j*j+2)*y**j for j in range(1,K+1))
            all_n=1/(1-z)**2
            tail_n=z**(N+1)*(N+2-(N+1)*z)*all_n
            return 2*(-t).exp()*(tail_e*all_n+inner_e*tail_n)
        return heat

    def build(self,K,N,R):
        """P = cube(K) tensor {n_+ + n_- <= N}. Include a further R shells
        in the residual. The rest has only Coulomb matrix elements.
        """
        assert K>=0 and N>=0 and R>=1
        basis=[(q,s,n) for q in cube(K) for s in (0,1) for n in counts(N)]
        D=len(basis)
        index={t:i for i,t in enumerate(basis)}
        H=acb_mat(D,D)
        outer=defaultdict(list)
        for j,v in enumerate(basis):
            for key,t in self.act(v,K+R).items():
                if key in index:H[index[key],j]=t
                elif not t.is_zero():outer[key].append((j,t))
        B=acb_mat(len(outer),D)
        W=acb_mat(len(outer),D)
        for i,((k,s,n),entries) in enumerate(outer.items()):
            w=self.weight(k,n)
            for j,t in entries:B[i,j]=t;W[i,j]=t/w
        for i in range(D):
            for j in range(D):
                if not (H[i,j]-H[j,i].conjugate()).contains(0):
                    raise ArithmeticError('Hamiltonian not Hermitian')
        # Spin projection and the untouched photon label are contractions.
        # Cauchy-Schwarz in the retained momentum index gives (2K+1)^3.
        b=(2*K+1)**3*self.k**2*26/R
        d=b/(1+self.fe*(K+R+1))
        I=identity(D)
        bt=B.conjugate().transpose()
        defect=bt*W+I*d
        gram=bt*B+I*b
        outside=1+min((self.fe*(K+1)).lower(),(self.fn*(N+1)).lower())
        cert=Certificate(H+I*self.shift,self.shift,defect,gram,outside)
        return cert,self.comparison(K,N),basis

def run():
    ctx.prec=142
    cell=Cell()
    s=Pair(cell)
    out=[]
    for K,N,R in [(0,0,1),(0,0,5),(0,1,3),(0,2,2),(1,0,1),(1,1,1)]:
        cert,heat,basis=s.build(K,N,R)
        for temp in ['0.0007','0.0015']:
            th=cert.thermal(temp,heat,reference=0,reserve=('0.72','0.84','0.91','0.95'))
            # The shifted partition has the same occupancy ratios.
            # Reconstruct the full dimensionless partition function.
            lower=th.lower
            upper=th.upper
            print(len(basis),K,N,R,temp,*[x.str(7) for x in
                   (th.delta,lower,upper,th.distance)],flush=True)
            out.append(dict(cube=K,photons=N,halo=R,dim=len(basis),beta=temp,
                delta=str(th.delta),Zlo=str(lower),Zhi=str(upper),
                via_inverse=str(th.via_inverse),via_schur=str(th.via_schur),
                observable_error=str(th.distance)))
    (Path(__file__).resolve().parent/'data/sector.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':run()
