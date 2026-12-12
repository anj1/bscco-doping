"""Plane-wave matrix elements for a periodic all-particle Coulomb problem.

Atomic units. A free positive Dirac spinor for each electron. Quantum
Schroedinger nuclei, Bose or Fermi statistics within each isotope. The
electromagnetic field is specified by transverse modes, *with no cutoff
on photon occupation in the operator*. See MathematicalNotes.md for the
scope of this microscopic starting model, including its UV specification.
"""
from dataclasses import dataclass
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import product,combinations,combinations_with_replacement
from math import comb,prod
from flint import acb,acb_mat,arb
from instrument import real,positive,checked,Unresolved
from enclosure import Certificate,identity,adj
from sector import cube,abs3,num

ZERO=(0,0,0)
def add(x,y):return tuple(a+b for a,b in zip(x,y))
def scale(n,x):return tuple(n*a for a in x)
def change(values,i,x):return values[:i]+(x,)+values[i+1:]
def dot(x,y):return sum(a*b for a,b in zip(x,y))
def inner(x,y):return sum(a.conjugate()*b for a,b in zip(x,y))

@dataclass(frozen=True)
class Species:
    name: str
    charge: int
    number: int
    mass: str
    spin_states: int=1
    fermion: bool=False

    @property
    def electron(self):return self.charge<0

def electrons(count):
    return Species('electron',-1,count,'1',2,True)

@dataclass(frozen=True)
class Mode:
    k: tuple                 # wave vector in reciprocal lattice units
    polarization: tuple      # transverse vector, normalized internally
    amplitude: object=None   # momentum A/c per ladder operator
    omega: object=None       # Hartree per photon
    second: bool=False       # orthogonal partner for a rectangular cell

@dataclass(frozen=True)
class Potential:
    k: tuple
    cosine: object
    sine: object=0
    species: object=None     # None means electric potential times charge
                             # else a potential energy for one species

def apply(occ,kind,orb,create,statistics):
    """Exact canonical (anti)commutation factors in occupation basis.
    Species are tensor factors. Number-preserving terms suffice.
    """
    group=occ[kind]
    multiplicity=group.count(orb)
    if create:
        if statistics[kind] and multiplicity:return None
        out=tuple(sorted(group+(orb,)))
    else:
        if not multiplicity:return None
        j=group.index(orb)
        out=group[:j]+group[j+1:]
    if statistics[kind]:
        coeff=real((-1)**sum(v<orb for v in group))
    else:coeff=real(multiplicity+int(create)).sqrt()
    return change(occ,kind,out),coeff

def samples(n,N):
    if min(n,N)<0:raise ValueError('negative photon limit')
    for total in range(N+1):
        for occupied in combinations_with_replacement(range(n),total):
            counts=[0]*n
            for i in occupied:counts[i]+=1
            yield tuple(counts)

class Hamiltonian:
    def __init__(self,species,L,light,modes=(),fields=(),comparison='auto',radiation=None):
        self.species=tuple(species)
        if len({g.name for g in species})!=len(species):raise ValueError('Duplicate species')
        self.fermi=tuple(s.fermion for s in species)
        for s in species:
            if s.electron and s!=electrons(s.number):raise ValueError('Unexpected electron data')
            if not s.charge or s.number<1 or s.spin_states<1:raise ValueError('Bad particle count')
        self.cubic=not isinstance(L,(tuple,list))
        self.box=L
        if self.cubic:
            self.L=positive(real(L),'box length')
            self.short=self.L
            self.lengths=(self.L,)*3
            self.metric=(1,1,1)
        else:
            if len(L)!=3:raise ValueError('Three orthogonal edge lengths required')
            self.lengths=tuple(positive(real(t),'edge length') for t in L)
            self.L=max(t.lower() for t in self.lengths).union(max(t.upper() for t in self.lengths))
            self.short=min(t.lower() for t in self.lengths)
            self.metric=tuple(self.L/t for t in self.lengths)
        self.volume=prod(self.lengths)
        self.norm2=lru_cache(None)(self.norm2)
        self.c=positive(real(light),'speed of light')
        self.M=tuple(positive(real(g.mass),'mass') for g in self.species)
        self.p=2*arb.pi()/self.L
        self.charge_scale=self.L**2/(arb.pi()*self.volume)
        self.amp=[]
        self.bands=[]
        self.directions=[]
        self.radiation=radiation
        self.explicit_modes=len(modes)
        extra=radiation.retained(self.L,self.c,self.volume,self.metric) if radiation is not None else []
        self.modes=tuple(modes)+tuple(extra)
        self.radius=1
        for m in self.modes:
            if len(m.k)!=3 or any(type(z)!=int for z in m.k) or not num(m.k):
                raise ValueError('Nonzero reciprocal vector required')
            if len(m.polarization)!=3 or any(type(z)!=int for z in m.polarization) or dot(m.k,m.polarization):
                raise ValueError('Polarization must be transverse')
            # A reference polarization u satisfies k.u=0 in index
            # coordinates. Dk is the physical wavevector in units p.
            u=tuple(real(y)/d for y,d in zip(m.polarization,self.metric))
            if m.second:
                v=self.scaled(m.k)
                u=tuple(v[(i+1)%3]*u[(i+2)%3]-v[(i+2)%3]*u[(i+1)%3] for i in range(3))
            d=positive(dot(u,u).sqrt(),'polarization length')
            self.directions.append(tuple(y/d for y in u))
            w=self.c*self.p*real(self.norm2(m.k)).sqrt() if m.omega is None else real(m.omega)
            self.bands.append(positive(w,'photon energy'))
            f=(2*arb.pi()/(w*self.volume)).sqrt() if m.amplitude is None else real(m.amplitude)
            self.amp.append(positive(f,'mode coefficient'))
            self.radius=max(self.radius,2*abs3(m.k))
        self.fields=tuple(fields)
        self.external=[[] for _ in self.species]
        self.vbound=arb(0)
        for f in fields:
            if len(f.k)!=3 or not all(type(z)==int for z in f.k):raise ValueError('Bad wave vector')
            if f.species is not None and f.species not in [s.name for s in species]:
                raise ValueError('Unknown species')
            self.radius=max(self.radius,abs3(f.k))
            for a,s in enumerate(species):
                if f.species is not None and f.species!=s.name:continue
                t=acb(real(f.cosine),-real(f.sine))/2
                if f.species is None:t*=s.charge
                self.external[a]+=[(f.k,t),(scale(-1,f.k),t.conjugate())]
                self.vbound+=2*s.number*t.abs_upper()
        self.coulomb_strength=(sum(s.number*abs(s.charge) for s in species)**2-
                                sum(s.number*s.charge**2 for s in species))//2
        self.spin=lru_cache(None)(self.spin)
        if self.cubic:self.kinetic=lru_cache(None)(self.kinetic)
        self.compare(comparison)

    def compare(self,comparison):
        """Coercive form comparison valid also when ionic positions fluctuate.
        No lower bound on the separation of any two particles is used.
        """
        ne=sum(s.number for s in self.species if s.electron)
        ions=[(s,m) for s,m in zip(self.species,self.M) if not s.electron]
        g=4*sum((v*v/w for v,w in zip(self.amp,self.bands)),arb(0))
        d=sum((s.number*s.charge**2/m for s,m in ions),arb(0))
        self.omitted_variance=arb(0)
        if self.radiation is not None:
            self.omitted_variance,w,rel=self.radiation.omitted(
                self.L,self.c,self.volume,self.metric,extra=20 if ne>8 else 0)
            self.omitted_frequency=w
            g+=4*rel
        self.field_coefficient=g
        # For the form, creation and annihilation are conjugate, so the
        # linear terms cost no photon vacuum energy. Keep the square
        # D=(p-ZA/c)^2/(2 M) with a fraction <=1, then drop its A^2 term.
        if not ions or (not self.amp and self.radiation is None):
            t=real(1)
        elif 4*d*g<1:
            t=(1-2*d*g).lower()
        else:
            t=(1/(8*d*g)).lower()
        self.theta=positive(t,'nuclear fraction')
        # Subtract the omitted vacuum scalar from the full operator.
        # It cancels in Gibbs states and in all expectation values.
        external=(ne*self.c)**2*g+self.vbound+d*self.omitted_variance/2
        # Periodic Coulomb = a nonnegative, compact short-range part + a
        # remainder bounded by 11/L. Absorb e-ion attractions via nuclear Hardy.
        # Split at the inscribed ball. Bound the remainder by its
        # absolutely summable Fourier majorant including the zero mode.
        z=arb.pi()*self.short/self.L
        rem=312*self.charge_scale/z**2+arb.pi()*self.short**2/(10*self.volume)
        off=rem*self.coulomb_strength
        if ne:
            for s,M in ions:
                e=t/(32*M*ne*s.charge)
                off+=ne*s.number*s.charge*(144*e/self.short**2+1/(4*e))
        hardy=[self.kinetic(a,1) if s.electron else self.theta*self.p**2/((4 if ne else 2)*self.M[a])
               for a,s in enumerate(self.species)]
        self.comparison='hardy'
        self.wparticle=hardy
        if comparison not in ('hardy','momentum','stability','auto'):raise ValueError('Comparison choice')
        if comparison in ('momentum','auto'):
            # For each particle take half the charge of every touching pair.
            # Bounds use the exact Euclidean convolution pi^3 / |k|.
            qtot=sum(abs(s.charge)*s.number for s in self.species)
            rho=real('0.1')
            c1=25*arb.pi()**3/16+1/rho
            c0=52*rho
            v=arb(0)
            weights=[]
            for i,s in enumerate(self.species):
                b=self.charge_scale*abs(s.charge)*(qtot-abs(s.charge))/2
                rate=self.kinetic(i,1)*(1 if s.electron else t)
                v+=s.number*b*c0
                if rate>b*c1: weights.append(rate-b*c1)
                elif s.electron:break
                else:
                    weights.append(rate/2)
                    v+=s.number*(b*c1)**2/(2*rate)
            if len(weights)==len(self.species):
                if v<off or comparison=='momentum':
                    self.comparison='momentum'
                    self.wparticle=weights
                    off=v
            elif comparison=='momentum':
                raise ValueError('The momentum proof is not coercive on this sector')
        self.hardy_offset=off if self.comparison=='hardy' else None
        self.additional_offset=external
        if comparison in ('stability','auto') and ne and ions:
            from stability import form
            try:
                u,weights=form(self)
            except Unresolved:
                if comparison=='stability':raise
            else:
                if u<off or comparison=='stability':
                    self.comparison='stability'
                    self.wparticle=weights
                    off=u
        elif comparison=='stability':
            raise ValueError('No electron-nucleus pairs')
        self.shift=(off+external).upper()+1
        self.wlight=[e/2 for e in self.bands]
        for w in self.wparticle+self.wlight:positive(w,'free comparison weight')

    def scaled(self,q):
        if self.cubic:return q
        return tuple(t*d for t,d in zip(q,self.metric,strict=True))

    def norm2(self,q):
        v=self.scaled(q)
        return dot(v,v)

    def kinetic(self,a,nsq):
        if self.species[a].electron:
            return (self.c**4+(self.c*self.p)**2*nsq).sqrt()-self.c**2
        return self.p**2*nsq/(2*self.M[a])

    def spin(self,k,s):
        x,y,z=self.scaled(k)
        c=self.c
        e=(c**4+(c*self.p)**2*self.norm2(k)).sqrt()-c**2
        a=((e+2*c*c)/(2*(e+c*c))).sqrt()
        b=a*c*self.p/(e+2*c*c)
        if not s:return (acb(a),acb(0),acb(b*z),acb(b*x,b*y))
        return (acb(0),acb(a),acb(b*x,-b*y),acb(-b*z))

    def branch(self,a,orb,k,polarization=None):
        q,s=orb
        if not self.species[a].electron:
            yield (k,s),acb(1)
            return
        u=self.spin(q,s)
        if polarization is not None:
            x,y,z=polarization
            v=acb(x,-y)
            a0,a1,a2,a3=u
            u=(z*a2+v*a3,v.conjugate()*a2-z*a3,z*a0+v*a1,v.conjugate()*a0-z*a1)
        for j in range(2):
            yield (k,j),inner(self.spin(k,j),u)

    def photons(self,occ):
        for j,m in enumerate(self.modes):
            for op in [1,-1]:
                n=occ[j]+op
                if n<0:continue
                yield (change(occ,j,n),scale(-op,m.k),self.directions[j],
                       self.amp[j]*real(max(n,occ[j])).sqrt())

    def indices(self,occ):
        for a,row in enumerate(occ):
            for orb in sorted(set(row)):
                st,coeff=apply(occ,a,orb,False,self.fermi)
                yield a,orb,st,coeff

    def one(self,a,orb,n):
        """All one-body transitions including photon changes."""
        k,r=orb
        e=self.species[a]
        Z=e.charge
        yield orb,n,acb(self.kinetic(a,self.norm2(k)))
        for q,A in self.external[a]:
            for out,w in self.branch(a,orb,add(k,q)):yield out,n,w*A
        for m,q,pol,f in self.photons(n):
            l=add(k,q)
            if e.electron:
                for out,w in self.branch(a,orb,l,pol):
                    yield out,m,-Z*self.c*f*w
            else:
                # Symmetric minimal coupling. The quadratic includes all
                # creation and annihilation orderings, including vacuum terms.
                yield (l,r),m,-Z*self.p*f*dot(self.scaled(add(l,k)),pol)/(2*self.M[a])
                for j,t,d,u in self.photons(m):
                    yield (add(l,t),r),j,Z*Z*f*u*dot(pol,d)/(2*self.M[a])

    def act(self,state,K,R):
        """Full action for targets with all momenta <= K+R in max norm."""
        if R<self.radius:raise ValueError('Halo smaller than one external transition')
        occ,n=state
        out=defaultdict(acb)
        out[state]+=dot(self.bands,n)
        # Ordered pairs, coefficient 1/2. Coulomb is normal ordered and
        # has no self-interaction or q=0 Fourier coefficient.
        for a,x,X,la in self.indices(occ):
            for v,m,w in self.one(a,x,n):
                g=apply(X,a,v,True,self.fermi)
                if g:out[(g[0],m)]+=w*la*g[1]
            for b,y,Y,lb in self.indices(X):
                fac=la*lb*self.species[a].charge*self.species[b].charge*self.charge_scale/2
                for q in cube(2*K+R):
                    if q==ZERO:continue
                    u=add(x[0],q)
                    v=add(y[0],scale(-1,q))
                    if max(abs3(u),abs3(v))>K+R:continue
                    coeff=fac/self.norm2(q)
                    for vb,dv in self.branch(b,y,v):
                        g=apply(Y,b,vb,True,self.fermi)
                        if not g:continue
                        for ua,du in self.branch(a,x,u):
                            j=apply(g[0],a,ua,True,self.fermi)
                            if j:out[(j[0],n)]+=coeff*dv*du*g[1]*j[1]
        return out

    def count(self,K,N,axes=3):
        if axes not in (1,2,3) or min(K,N)<0:raise ValueError('Invalid basis')
        m=(2*K+1)**axes
        pieces=[]
        for g in self.species:
            a=m*g.spin_states
            pieces.append(comb(a,g.number) if g.fermion else comb(a+g.number-1,g.number))
        return prod(pieces)*comb(len(self.modes)+N,N)

    def basis(self,K,N,axes=3):
        if min(K,N)<0:raise ValueError('Negative cutoff')
        occ=[]
        momenta=tuple(q+(0,)*(3-axes) for q in product(range(-K,K+1),repeat=axes))
        for g in self.species:
            op=combinations if g.fermion else combinations_with_replacement
            occ.append(op(product(momenta,range(g.spin_states)),g.number))
        for s in product(*occ):
            for n in samples(len(self.modes),N):yield s,n

    def weight(self,state):
        occ,n=state
        # Quadratic nuclear growth makes the form norm comparable
        # in both directions. The linear heat majorant remains valid.
        return 1+dot(self.wlight,n)+sum(
            g*sum(abs3(k)**(1 if s.electron else 2) for k,_ in row)
            for row,g,s in zip(occ,self.wparticle,self.species,strict=True))

    def outside(self,K,N):
        cuts=[(K+1)**(1 if s.electron else 2)*w.lower()
              for s,w in zip(self.species,self.wparticle,strict=True)]
        cuts+=[(N+1)*w.lower() for w in self.wlight]
        if self.radiation is not None:cuts.append(self.omitted_frequency.lower()/2)
        return 1+min(cuts)

    def photon_tail(self,K,N):
        """Squared raw and W-weighted errors into omitted photon modes."""
        if self.radiation is None:return arb(0),arb(0)
        eta=self.omitted_variance
        n=sum(s.number for s in self.species if s.electron)
        ions=[(s,m) for s,m in zip(self.species,self.M) if not s.electron]
        d=sum((s.number*s.charge**2/m for s,m in ions),arb(0))
        dp=sum((s.number*s.charge/m for s,m in ions),arb(0))
        # On the input subspace, ||A_low|| <= (sqrt N + sqrt(N+1)) ||f||_2.
        norm=(real(N).sqrt()+real(N+1).sqrt())*sum((a*a for a in self.amp),arb(0)).sqrt()
        single=(n*self.c+dp*arb(3).sqrt()*K*2*arb.pi()/self.short+d*norm)*eta.sqrt()
        pair=d*eta/arb(2).sqrt()
        raw=single**2+pair**2
        weighted=single**2/(1+self.omitted_frequency/2)+pair**2/(1+self.omitted_frequency)
        return raw,weighted

    def tail(self,K,R):
        """Uniform operator bounds on the missing Coulomb tail.

        For R>=2K both output particles have left the retained cube.
        Their two labels identify the scattering pair in the unsymmetrized
        tensor product. Different unordered pairs are then orthogonal.
        """
        w=min(x.lower() for x in self.wparticle)
        prefactor=(2*K+1)**3*26*self.charge_scale**2
        if R<2*K:
            b=prefactor*self.coulomb_strength**2/R
            return b,b/(1+w*(K+R+1))
        q2=sum(s.number*s.charge**2 for s in self.species)
        q4=sum(s.number*s.charge**4 for s in self.species)
        strength=(q2**2-q4)//2
        b=prefactor*strength/R
        # Sum_{j>R} 1/j^3 <= 1/(2 R^2) and each outgoing
        # momentum is at least j-K >= j(1-K/(R+1)).
        d=b/(4*R*w*(1-real(K)/(R+1)))
        return b,min(d.upper(),(b/(1+2*w*(R+1))).upper())

    def heat(self,t):
        """Upper bound on tr exp(-tW), enlarged to distinguishable particles."""
        t=positive(real(t),'heat time')
        z=(-t).exp()
        for g,w in zip(self.species,self.wparticle):
            y=(-t*w).exp()
            single=1+24*y*(1+y)/(1-y)**3+2*y/(1-y)
            z*=(g.spin_states*single)**g.number
        for w in self.wlight:z/=1-(-t*w).exp()
        if self.radiation is not None:
            z*=self.radiation.log_partition(self.L,self.c,t).exp()
        return checked(z,'comparison heat trace')

    def heat_omitted(self,K,N,t):
        """A union bound over out-of-cube particles and photon occupations."""
        initial=self.heat(t)
        r=K+1
        share=arb(0)
        for g,w in zip(self.species,self.wparticle):
            y=(-t*w).exp()
            z=1/(1-y)
            single=1+24*y*(1+y)*z**3+2*y*z
            tail=y**r*(24*(r*r*z+2*r*y*z**2+y*(1+y)*z**3)+2*z)
            if not g.electron:tail*=y**(r*(r-1))
            share+=g.number*tail/single
        if self.wlight:
            r=N//len(self.wlight)+1
            share+=sum((-t*w*r).exp() for w in self.wlight)
        if self.radiation is not None:
            # 1 - 1/Z <= log Z for Z>=1.
            share+=self.radiation.log_partition(self.L,self.c,t)
        return min((initial*share).upper(),initial.upper())

    def build(self,K,N,R=None,axes=3):
        """Generate full finite block and rigorous residual matrices."""
        if R is None:R=self.radius
        if not self.count(K,N,axes):raise ValueError('Pauli principle excludes the entire cube')
        D=self.count(K,N,axes)
        basis=list(self.basis(K,N,axes))
        index={q:i for i,q in enumerate(basis)}
        assert len(basis)==D==len(index)
        A=acb_mat(D,D)
        rows=defaultdict(list)
        for j,x in enumerate(basis):
            for state,v in self.act(x,K,R).items():
                i=index.get(state)
                if i is not None:A[i,j]=v
                elif not v.is_zero():rows[state].append((j,v))
        for i in range(D):
            for j in range(D):
                if not (A[i,j]-A[j,i].conjugate()).contains(0):raise ArithmeticError('Hermiticity')
        B=acb_mat(len(rows),D)
        C=acb_mat(len(rows),D)
        for i,(st,entries) in enumerate(rows.items()):
            w=self.weight(st)
            for j,v in entries:
                B[i,j]=v
                C[i,j]=v/w
        I=identity(D)
        # For each pair and fixed spectator variables and total momentum,
        # the number of input relative momenta is <= (2K+1)^3. The spin
        # projections contract norms. The disjoint outer tail has |q|>R.
        b,d=self.tail(K,R)
        bp,dp=self.photon_tail(K,N)
        b+=bp
        d+=dp
        w=self.outside(K if axes==3 else 0,N)
        cert=Certificate(A+I*self.shift,self.shift,adj(B)*C+I*d,adj(B)*B+I*b,w)
        def heat_out(t):
            t=positive(real(t),'heat time')
            return min(((-t*w/2).exp()*self.heat(t/2)).upper(),self.heat_omitted(K if axes==3 else 0,N,t))
        return cert,heat_out,basis
