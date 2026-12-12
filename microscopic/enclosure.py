"""Verified finite-rank Boltzmann and real-time enclosures with Arb balls.

All matrices are complex balls. The caller supplies the comparison and
residual data from a microscopic generator. See sector.py for a concrete
infinite-dimensional application, including the uncomputed Fourier tail.
"""
from dataclasses import dataclass
from flint import arb,acb,acb_mat
from instrument import real,positive,checked,Unresolved

def identity(n):
    X=acb_mat(n,n)
    for i in range(n):X[i,i]=1
    return X

def adj(X):return X.conjugate().transpose()

def expectation(X):
    z=X.trace()
    if not z.imag.contains(0): raise ArithmeticError('Non-real trace')
    return checked(z.real,'trace')

def gram_norm(Q):
    """Upper bound for a PSD operator. The trace-power test loses at most
    a factor of e in exact arithmetic, independent of matrix dimension.
    """
    n=Q.nrows()
    if n!=Q.ncols():raise ValueError('Nonsquare Gram matrix')
    rows=max(sum(Q[i,j].abs_upper() for j in range(n)).upper()for i in range(n))
    Z=Q
    power=1
    while power<n.bit_length():
        Z=Z*Z
        power*=2
    e=expectation(Z).upper()
    if e<0: raise ArithmeticError('Invalid PSD matrix')
    for _ in range(power.bit_length()-1):e=e.sqrt().upper()
    return min(rows,e)

def norm_op(Q):return gram_norm(adj(Q)*Q).sqrt().upper()

def integrated_gram(A,B,t):
    """U=exp(-itA) and the average of U(s)^* B U(s) from 0 to t.
    A triangular exponential evaluates the integral in one ball operation.
    B may be an upper matrix in Loewner order.
    """
    t=real(t)
    n=A.nrows()
    Z=acb_mat(2*n,2*n)
    for i in range(n):
        for j in range(n):
            Z[i,j]=Z[i+n,j+n]=A[i,j]*acb(0,-t)
            Z[i,j+n]=B[i,j]
    Y=Z.exp()
    U=acb_mat([[Y[i,j] for j in range(n)] for i in range(n)])
    V=acb_mat([[Y[i,j+n] for j in range(n)] for i in range(n)])
    return U,adj(U)*V

def trajectory(c,rho,t,dual=True):
    """Enclose the norm error on a normalized purification of rho.
    Only retained trajectories and residual norms enter these upper bounds.
    """
    t=positive(real(t),'gate time')
    # A scalar energy shift changes only a global phase.
    H=c.B-identity(c.B.nrows())*c.shift
    U,D=integrated_gram(H,c.raw,t)
    avg=expectation(rho*D).upper()
    if avg<0:raise ArithmeticError('Negative omitted probability')
    err=t*avg.sqrt()
    bounds=dict(global_norm=t*gram_norm(c.raw).sqrt(),trajectory=err)
    if dual:
        _,B=integrated_gram(H,c.dual,t)
        energy=positive(expectation(rho*c.B),'shifted energy')
        weight=expectation(rho*B).upper()
        if weight<0:raise ArithmeticError('Negative weighted residual')
        bounds['form']=(2*t*(energy*weight).sqrt()).sqrt()
        # Integrate by parts in the unshifted interaction picture with
        # B=H+shift. The inverse times R equals (B^-1-G)R since PR=0.
        delta=c.defect()
        initial=expectation(rho*c.raw).upper()
        final=expectation((U*rho*adj(U))*c.raw).upper()
        speed=expectation((c.B*rho*c.B)*D).upper()
        bounds['parts']=delta*(initial.sqrt()+final.sqrt()+t*speed.sqrt())
    return U,bounds

def plus_error(value,error):
    return checked(value+arb(0,abs(error).upper()),'measurement')

def upper_min(*values):
    return min(checked(v,'upper bound').upper() for v in values)

@dataclass
class Thermal:
    density: acb_mat
    lower: arb
    upper: arb
    via_inverse: arb
    via_schur: arb
    distance: arb
    delta: arb
    trial_energy: arb

@dataclass
class Certificate:
    # B=H+shift >= W>0, P is W-invariant. Matrices are in an orthonormal basis.
    B: acb_mat
    shift: arb
    # Upper Gram matrices Q H P measured in W^-1 and with the usual norm.
    dual: acb_mat
    raw: acb_mat
    w_out: arb

    def defect(self):
        """|| B^-1 - P (PBP)^-1 P || <= delta."""
        R=self.B.inv()
        G=adj(R)*self.dual*R
        return checked(1/positive(self.w_out,'outside energy')+gram_norm(G),'inverse defect').upper()

    def thermal(self,beta,heat_out,reference=0,reserve=('0.4','0.6','0.8')):
        """heat_out(t) bounds tr_Q exp(-tW). Energy offsets are immaterial.
        Analytic spectral comparison avoids eigengap tests and eigenvalue sorting.
        """
        beta=positive(real(beta),'inverse temperature')
        dim=self.B.ncols()
        I=identity(dim)
        c=real(reference)+self.shift
        A=self.B
        X=(-(A-I*c)*beta).exp()
        zp=positive(expectation(X),'trial partition function')
        d=self.defect()
        Y=A*(I+A*d).inv()
        # Compare first rank(P) eigenvalues, then all remaining eigenvalues.
        # This also applies when P contains holes in the ordering of W.
        Zi=expectation((-(Y-I*c)*beta).exp())+(beta*c).exp()*heat_out(beta)
        # Also use B >= (K - R*W^-1 R/(1-r)) direct sum with r W_Q.
        Zs=[]
        for item in reserve:
            r=real(item)
            if not (r>0 and r<1):raise ValueError('Invalid split')
            m=A-self.dual/(1-r)
            Zs.append(expectation((-(m-I*c)*beta).exp())+(beta*c).exp()*heat_out(beta*r))
        zs=upper_min(*Zs)
        Z=upper_min(Zi,zs)
        if Z<zp:raise ArithmeticError('Inconsistent trace bounds')
        # Purify the Gibbs operators by their square roots.
        err=2*abs(1-zp.lower()/Z).sqrt()
        density=X/zp
        return Thermal(density,zp.lower(),Z,Zi.upper(),zs,upper_min(arb(2),err),
                       d,expectation(density*(A-I*self.shift)))

    def unitary(self,time):
        return (self.B*acb(0,-real(time))).exp()

def cayley_bound(time,energy,defect,cut,steps):
    """Difference between the full and projected evolutions on a
    normalized pure state or purification supported in P. energy = <B>.
    The comparison uses a Cayley product, not the computed propagator.
    """
    if not isinstance(steps,int) or steps<1: raise ValueError('Positive integer required')
    t=positive(abs(real(time)),'duration')
    cut=positive(real(cut),'comparison cutoff')
    phase=(t*cut)**3/(12*steps**2)
    return 2*phase+4*(energy/cut).sqrt()+4*steps**2*defect/t

def propagate(initial,controls,meter,meter_norm):
    """Time-ordered finite drive, then one bounded measurement.
    'initial' is a Thermal. Each item is a certificate and a positive
    duration, with optional (cutoff, steps) for a second independent bound.
    The initial and driven matrices must use the same P.
    """
    rho=initial.density
    err=real(initial.distance)
    for c,time,*cayley in controls:
        t=positive(real(time),'duration')
        u,track=trajectory(c,rho,t)
        estimates=[arb(2),*track.values()]
        for cut,N in cayley:
            estimates.append(cayley_bound(t,expectation(rho*c.B),c.defect(),cut,N))
        err+=2*upper_min(*estimates)
        rho=u*rho*adj(u)
    m=positive(real(meter_norm),'norm bound')
    mid=expectation(rho*meter)
    return plus_error(mid,upper_min(arb(2),err)*m).intersection(arb(0,m.upper()))

def slope_by_stencil(Iplus,Iminus,h,t,charge_norm,meter_norm):
    """Certified derivative at center, H(V)=Hc+VQ, fixed preparation.
    Use atomic units with hbar=1. t includes all the exposure to the bias.
    """
    h=positive(real(h),'bias step')
    v=2*abs(real(t))*abs(real(charge_norm))
    return plus_error((real(Iplus)-real(Iminus))/(2*h),
                      abs(real(meter_norm))*v**3*h*h/6)

def low_state(c,heat_out,beta,eta='0.46',reserve='0.08'):
    """Rank-one Gibbs estimate stable at low temperature.
    H-h is positive on Q. The variational entropy inequality bounds total
    Q occupation even if the energy origin is not known to k_B T accuracy.
    """
    if c.B.nrows()!=1:raise ValueError('A rank-one trial is required')
    beta=positive(real(beta),'inverse temperature')
    a=positive(real(eta),'Schur fraction')
    e=positive(real(reserve),'entropy fraction')
    free=positive(1-a-e,'retained fraction')
    h=c.B[0,0].real
    positive(h,'shifted energy')
    gap=positive(c.w_out-h,'excitation comparison gap')
    scale=gap/c.w_out
    k=gram_norm(c.dual)/scale
    # S <= s tr rho W_Q + log(1+Z_Q(s)), W_Q vanishes on P.
    # A smaller exponent can be used to upper-bound Z_Q.
    time=min((beta*e*scale).lower(),(80/c.w_out).lower())
    entropy=(1+heat_out(time)).log()/beta
    p=(k/a+entropy)/(free*gap)
    return dict(gap=gap,dual=k,entropy=entropy,excited_probability=upper_min(arb(1),p),
                distance=upper_min(arb(2),2*p.sqrt()))
