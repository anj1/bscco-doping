"""Neutral Coulomb control with electron exchange and a dynamical nucleus.

The trial *trajectory* uses one-dimensional free propagation. The exact
operator is 3D and includes all three Coulomb pairs and radiation. A dual
trajectory resolves the term linear in the interaction. Squared residual
bounds on the two known paths control the remainder at all orders.

The ion has Z=2. The chosen small, high-energy periodic box is for
verification only. No superconducting or material inference is intended.
"""
from dataclasses import dataclass
from math import factorial
from fractions import Fraction as Q
from pathlib import Path
import json
from flint import arb,acb,acb_mat,acb_poly,ctx
from coulomb_gate import Cell,shell4,orbital
from null_channel import ChargePulse
from radiation import Cavity
from enclosure import adj,plus_error,integrated_gram
from instrument import normalize,real,positive,checked,decision,Sweep,phases,parabola,Unresolved

@dataclass(frozen=True)
class Protocol:
    L: str='0.035'
    M: str='7294.30'
    c: str='137.036'
    beta: str='150000'
    uv: str='0.04'
    duration: str='3.35'
    contrast: str='0.075'
    ac: str='0.06'
    K: int=15
    order: int=14
    panels: int=10
    grid: int=28
    depth: int=13

def rms_upper(value,context):
    v=checked(value,context)
    if v<0:raise ArithmeticError(context+' negative')
    return v.upper().sqrt().upper()

def squared(v):return (v.real*v.real+v.imag*v.imag)

class Neutral:
    """Unpolarized two-electron system. A nondegenerate eigenvalue below the trial
    singlet energy follows from an explicit comparison in the zero total momentum
    sector. No spin sector is assumed of the exact state.
    """
    def __init__(self,t):
        self.t=t
        l,c,M,b,p,w,_,E,k=Cell(t.L,t.c,t.M,t.beta).parameters()
        self.E=E
        eta,_=Cavity(t.uv,0).uv_bound(l,c)
        self.T=positive(real(t.duration),'duration')
        self.rho=p*p/(2*M*E)
        self.ion_light=2*p*eta.sqrt()/(M*E)
        self.s4=shell4(24)
        self.k=k/E
        self.K=K=t.K
        self.Z=2
        self.rad2=4*c*c*eta+8*eta**2/M**2
        # Split e-e equally and charge each e-n pair to its electron.
        fe=E-real('2.5')*k*(25*arb.pi()**3/16+10)
        fn=3*w/4
        offset=26*k+16*c*c*eta/w+2*eta/M
        gap=positive(min(fe.lower(),fn.lower())-offset,'Gibbs gap')
        B2=9*k*k*self.s4+self.rad2
        self.eps=B2.sqrt()/gap
        self.lam=B2/gap
        # In total momentum zero there is just one ion momentum per pair
        # of electronic momenta and photon occupation. Enlarge Q to ordered
        # spin labels after excluding the all-zero configuration.
        time=min(b.lower(),(75/gap).lower())
        y=(-time*fe).exp()
        logF=Cavity(t.uv,0).log_partition(l,c,3*time/2)
        single=1+24*y*(1+y)/(1-y)**3+2*y/(1-y)
        self.excited=4*(time*offset).exp()*(single**2*logF.exp()-1).upper()
        self.initial=self.eps*(2/(1+(1-self.eps**2).sqrt())).sqrt()
        self.en2=(2*self.k)**2*(2*self.s4+4*arb.pi()**4/90)
        self.free=ChargePulse(K,1,t.duration,t.L,t.c,t.beta)
        self.cos=self.free.charge
        self.spin=[orbital(i,p,c)[:2] for i in range(-K,K+1)]
        self.step=self.T/t.panels
        self.roots=[arb.legendre_p_root(t.order,j,weight=True) for j in range(t.order)]
        n=t.order
        self.G=real(factorial(n))**4/(2*n+1)/factorial(2*n)**3
        self.edge=self.free.edge
        self.w0=positive(gap,'gap')
        self.eta=eta
        self.values={}
    def correlations(self):
        # Translation-invariant electron-nucleus and electron-electron
        # density harmonics in the *same* Gibbs preparation. Neither
        # involves a voltage, junction fit or assumed pair attraction.
        t=self.t
        l,c,M,b,p,w,_,E,k=Cell(t.L,t.c,t.M,t.beta).parameters()
        a2=(E+2*c*c)/(2*(E+c*c))
        eta=self.eta
        V=5*k*(4*self.s4).sqrt()+2*c*eta.sqrt()+2*p*eta.sqrt()/M+4*eta/(arb(2).sqrt()*M)
        out={}
        for name,sign,norm,energy,overlap in (
            ('electron_about_nucleus',1,a2.sqrt()/2,E+p*p/(2*M),2*k*a2),
            ('electron_about_electron',-1,a2/arb(2).sqrt(),2*E,k*a2**2)):
            term=2*overlap/(energy+arb(0).union(self.lam.upper()))
            error=self.eps**2+2*norm*V*self.eps/energy+term*self.eps**2+2*self.excited
            out[name]=sign*plus_error(term,error)
        return out

    def ions(self,v):
        u=2*abs(v)
        T,r=self.T,self.rho
        Z=u*T
        A=r*u*u*T**3/3
        # Time-integrated norm residual for the prescribed moving orbital.
        nuc=r*T*(Z/(2*arb(2).sqrt())+A/2+2*Z*A/5+A*A/7)
        return nuc+self.ion_light*T*(Z/2+A/4)

    def coefficients(self,v):
        # Symmetric chain |k| basis. Return the upper and lower components
        # in the signed Fourier basis. Pauli sigma_x preserves inner products.
        K=self.K
        g=1/arb(2).sqrt()
        f=[v[abs(i),0]*(g if i else 1) for i in range(-K,K+1)]
        return tuple([q*u[j] for q,u in zip(f,self.spin)]for j in (0,1))

    def moments(self,P,Qv):
        # Both phi and dual xi are even in the symmetric chain.
        n=2*self.K
        p=self.coefficients(P)
        z=self.coefficients(Qv)
        prod=[acb_poly(f)for f in p]
        def dots(u):return sum(acb_poly([x.conjugate() for x in f[::-1]])*v
                               for f,v in zip(u,prod))
        a,b=dots(p),dots(z)
        r=[]
        h=arb(0)
        for j in range(1,n+1):
            # rho and lambda are coefficients at either +j or -j.
            rj=a[n+j]
            if not rj.imag.contains(0):raise ArithmeticError('Broken reflection')
            d=rj.real
            r.append(d*d)
            h+=d*b[n+j].imag/(j*j)
        return r,2*h

    def evaluate(self,V):
        v=positive(real(V),'positive trial drive')
        T=self.T
        H=self.free.h0-self.cos*v
        K=self.K
        # Compute the time integrals of squared boundary amplitudes as
        # well as the propagated orbital.
        B=acb_mat(K+1,K+1)
        B[K,K]=(v*self.edge)**2
        U,W=integrated_gram(H,B,T)
        e=acb_mat(K+1,1);e[0,0]=1
        phi=U*e
        O=self.cos*phi
        mid=(adj(phi)*O)[0,0]
        if not mid.imag.contains(0):raise ArithmeticError('Non-real cosine')
        m=mid.real
        u=O-phi*m
        nu=rms_upper((adj(u)*u)[0,0].real,'dual norm')
        xi=adj(U)*u
        # v_chain is an L2-in-time upper bound multiplied by sqrt(T).
        c_phi=T*rms_upper(W[0,0].real,'orbital edge')
        c_xi=T*rms_upper((adj(xi)*W*xi)[0,0].real,'dual edge')
        # Certified Gauss-Legendre quadrature for the two products of
        # evolution matrix elements. Subtracting the spectral midpoint
        # from H leaves these four-linear functions unchanged.
        width=self.free.h0[K,K].real+2*v
        remainder=self.G*(self.step*2*width)**(2*self.t.order)
        if not remainder<real('0.0000001'):
            raise Unresolved('Increase quadrature order or number of panels')
        advance=(H*acb(0,-self.step)).exp()
        R=[arb(0)for _ in range(2*K)]
        integral=arb(0)
        for x,w in self.roots:
            start=(H*acb(0,-self.step*(1+x)/2)).exp()
            a=start*e
            z=start*xi
            f=w/(2*self.t.panels)
            for panel in range(self.t.panels):
                r,h=self.moments(a,z)
                for i,q in enumerate(r):R[i]+=f*q
                integral+=f*h
                if panel+1<self.t.panels:a,z=advance*a,advance*z
        # rho_j^2 has derivative bound (2 width)^m. The linear response
        # integrand has the additional norm pi^2 nu/3.
        R=[checked((r+remainder).upper(),'density harmonic')for r in R]
        integral=plus_error(integral,remainder*nu*arb.pi()**2/3)
        # Mean square of the multiplication Coulomb operator on a product.
        # Its square's Fourier coefficients have magnitude <= sum |q|^-4.
        ee=self.k**2*self.s4*(1+2*sum(R))
        ez=self.k**2*self.s4*(1+2*sum(r.sqrt()for r in R))
        common=self.en2+self.rad2/self.E**2
        I=self.ions(v)
        # On z = (xi tensor phi + phi tensor xi)/2 use norm nu/sqrt(2).
        Bx=T*(common+ee).sqrt()+I+arb(2).sqrt()*c_phi
        Bz=T*nu*(common/2+ez).sqrt()+nu*I/arb(2).sqrt()+c_xi+nu*c_phi
        D=self.initial+Bx
        # The non-L2 ionic integrated error is bounded by I at every time.
        a=self.initial+I
        b=Bx-I
        rms=(a*a+4*a*b/3+b*b/2).sqrt()
        edge=self.edge*phi[K,0].abs_upper()
        residual=(1+abs(m))*D*D+2*edge*D+2*Bz*rms+2*self.excited
        first=2*T*self.k*integral
        return dict(centre=m,first=first,control=plus_error(m+first,residual),
                    initial=self.initial,ions=I,forward=Bx,dual=Bz,error=residual,
                    quadrature=remainder,phi_edge=c_phi,dual_edge=c_xi)

def probe(t,j):
    ctx.prec=180
    h=Neutral(t)
    x=phases(10)[j]
    amp=1+real(t.contrast)*x
    values={}
    def pulse(u):
        if u==0:return arb(0)
        if u<0:return -pulse(-u)
        if u not in values:values[u]=h.evaluate(real(u)*amp)
        return amp*values[u]['control']/h.T
    # Symmetric sweep. The half-period translation is exact for all three
    # charges, including the photon field and the prepared momentum sector.
    grid=[Q(6*i,5*t.grid) for i in range(1,t.grid+1)]
    y=[pulse(v) for v in grid]
    fit=Sweep(grid,y,[-v for v in y],0).certify(depth=t.depth)
    width=positive(fit.width,'fitted width')
    step=Q(t.ac)
    if not 10*real(step)<width:raise Unresolved('Large modulation')
    if not 10*real(grid[0])<width:raise Unresolved('Grid too coarse')
    def lock(V):return (pulse(V+step)-pulse(V-step))/(2*real(step))
    # Square-wave lock-in, identical acquisition and overlap at both
    # gains. Exactly affine gain changes cancel in the overlap correction.
    low=[(v,lock(v))for v in map(Q,['.08','.20','.32','.44'])]
    a,b=parabola(low)
    if not a<0:raise Unresolved('Curvature')
    data=dict(site=j,x=x,amplitude=amp,g0=fit.g0,width=width,im=fit.im,
              relative_residual_upper=(fit.loss.upper()/(2*sum(w*w for w in y))).sqrt().upper(),
              background=fit.nuisance,overlap=a,visited=fit.visited,kept=fit.kept)
    for top in (166,222):
        g=positive(lock(Q(top,100)),'normalization')
        data['G'+str(top)]=g
        data['P'+str(top)]=normalize(fit.g0,g)
        data['aux'+str(top)]=normalize(fit.im,g)
    data['pulses']=len(values)
    for k in ['first','initial','ions','forward','dual','error','quadrature','phi_edge','dual_edge']:
        data[k+'_max']=max(checked(abs(v[k]),k).upper() for v in values.values())
    return data

def task(job):
    ans=probe(*job)
    out={}
    for k,v in ans.items():
        if isinstance(v,arb):
            s=checked(v,k).str(58,more=True)
            if not arb(s).contains(v):raise ArithmeticError('serialization')
            out[k]=s
        else:out[k]=v
    return out

def solve(t=Protocol()):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    ctx.prec=180
    with ProcessPoolExecutor(6,mp_context=mp.get_context('fork')) as pool:
        sites=list(pool.map(task,[(t,j)for j in range(6)]))
    h=Neutral(t)
    init={k:v for k,v in vars(h).items() if k in
          ['initial','eps','lam','eta','excited','s4','E','w0']}
    init.update(h.correlations())
    row=dict(settings=vars(t),sites=sites,
             preparation={k:v.str(58,more=True) for k,v in init.items()})
    for key in ['g0','width','G166','G222','P166','P222','relative_residual_upper']:
        print(key,*(arb(d[key]).str(4,more=True)for d in sites))
    for k in ['P166','P222','aux166','aux222']:
        d=decision([arb(x[k]) for x in sites+sites[-2:0:-1]],minimum='0.05')
        row[k]={key:value.str(58,more=True)if isinstance(value,arb) else value
                for key,value in vars(d).items()}
        print(k,d.A.str(6,more=True),d.verdict,flush=True)
    return row

def run():
    rows=[solve(),solve(Protocol(K=18,order=16,panels=12,depth=14))]
    for row in rows:
        p=row['preparation']
        if not arb(p['electron_about_nucleus'])>0 or not arb(p['electron_about_electron'])<0:
            raise Unresolved('Unresolved electronic correlations')
        for key,expected in zip(['P166','P222','aux166','aux222'],['negative','positive']*2):
            if row[key]['verdict']!=expected:raise Unresolved('Unresolved '+key)
    (Path(__file__).resolve().parent/'data/helium.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':run()
