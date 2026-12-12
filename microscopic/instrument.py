"""Interval analysis of finite-gate junction readout. No pair-tunneling law.

Use flint.arb enclosures. All currents must be concurrent enclosures for the
same experiment. The fit function is an estimator adopted by the protocol.
"""
from dataclasses import dataclass
from fractions import Fraction
from flint import arb,ctx,fmpq
from itertools import chain

class Unresolved(Exception):
    """The submitted enclosures do not establish a finite, well-defined result."""

def real(x):
    if isinstance(x,arb):return x
    if isinstance(x,Fraction):return arb(fmpq(x.numerator,x.denominator))
    if isinstance(x,float):raise TypeError('Supply exact decimal strings or certified balls')
    return arb(x)

def checked(x,context):
    if not x.is_finite(): raise Unresolved(context+' is not finite')
    return x

def hull(values):
    values=iter(values)
    b=next(values)
    for t in values:b=b.union(t)
    return b

def positive(x,context):
    if not checked(x,context)>0:raise Unresolved('Could not certify positive '+context)
    return x

def nonzero(x,context):
    if checked(x,context).contains(0):raise Unresolved(context+' can vanish')
    return x

def normalize(slope,G):
    # For a wide positive interval the naive ball for G*G may contain
    # zero even when G is bounded away from it. The four endpoint
    # ratios enclose the exact range, including signed slopes.
    g=positive(real(G),'normal conductance')
    y=checked(real(slope),'slope')
    return checked(hull(a/(b*b) for a in (y.lower(),y.upper())
                        for b in (g.lower(),g.upper())),'normalized slope')

def normsq(x):
    # Arb's generic real power can be indeterminate for a ball that
    # straddles zero. Two-factor multiplication is valid across zero.
    return checked(x*x,'squared magnitude').nonnegative_part()

@dataclass(frozen=True)
class Peak:
    g0: arb
    im: arb
    width: arb
    gain: arb
    offset: arb
    loss: arb
    visited: int
    kept: int
    nuisance: arb

class Sweep:
    """Positive V, both polarities Iplus,Iminus, optional zero-bias record.
    All samples enter the least-squares fit with equal weights in current.
    The units of V and I are chosen by the caller. Width and V must agree.
    """
    def __init__(self,V,plus,minus,zero=None):
        self.v=[positive(real(v),'bias') for v in V]
        if len(self.v)<3 or len(plus)!=len(self.v) or len(minus)!=len(self.v):
            raise ValueError('At least three complete opposite-bias pairs required')
        if not all(a<b for a,b in zip(self.v,self.v[1:])):
            raise ValueError('Strictly increasing absolute biases required')
        self.u=[checked(real(y),'current') for y in plus]
        self.d=[checked(real(y),'current') for y in minus]
        self.zero=None if zero is None else checked(real(zero),'zero record')
        self.w=[v*v for v in self.v]
        self.m=self.w[-1]
        self.sw=sum(self.w)
        self.f=[self.m-t for t in self.w]
        self.q=[(a-b)/(2*v) for v,a,b in zip(self.v,self.u,self.d)]
        self.avg=sum(y*w for y,w in zip(self.q,self.w))/self.sw
        self.s=[w*(y-self.avg) for y,w in zip(self.q,self.w)]
        # For wide input balls retain the centering correlations. The
        # coefficient of each q_j in N and J can be evaluated directly.
        self.affine=any(t.rad()>arb('1e-9') for t in self.q)
        if self.affine:
            self.radii=[x.rad()*w for x,w in zip(self.q,self.w)]
            m=sum(w*x.mid() for w,x in zip(self.w,self.q))/self.sw
            self.s=[w*(y.mid()-m) for y,w in zip(self.q,self.w)]
        self.intercept=sum(self.u)+sum(self.d)
        if self.zero is not None:self.intercept+=self.zero
        self.intercept/=2*len(V)+(self.zero is not None)

    def moments(self,z):
        # z=w_c^2/(Vmax^2+w_c^2). Endpoints are the two excluded limits.
        # h'(z)=-h^2. All sums are over positive-bias pairs.
        h=[a/(b+a*z) for a,b in zip(self.f,self.w)]
        m0=m1=m2=n0=n1=arb(0)
        for value,weight,signal in zip(h,self.w,self.s):
            f=weight*value
            q=value*signal
            m0+=f
            f*=value
            m1+=f
            m2+=f*value
            n0+=q
            n1+=q*value
        hbar=m0/self.sw
        den=m1-m0*hbar
        # Derivative of N^2 / D is 2 N J / D^2.
        cubic=m2-hbar*m1
        J=n0*cubic-n1*den
        if self.affine:
            second=m1/self.sw
            nr=jr=arb(0)
            for r,t in zip(self.radii,h):
                nr+=r*abs(t-hbar)
                jr+=r*abs((t-hbar)*cubic-(t*t-second)*den)
            n0+=arb(0,nr.upper())
            J+=arb(0,jr.upper())
        return den,n0,J,hbar

    def score(self,z):
        den,N,_,_=self.moments(z)
        return normsq(N)/positive(den,'sample variance of template')

    def normalized(self,z):
        D,N,_,mu=self.moments(z)
        r=positive(D,'normalized template variance').sqrt()
        return [w*(a/(w+a*z)-mu)/r for w,a in zip(self.w,self.f)]

    def dominated(self,z,reference):
        # Use the SAME measured samples for both candidate widths.
        # Writing R=N/sqrt(D), a strict score improvement follows from
        # (R_ref-R_z)(R_ref+R_z)>0. Form the two linear functionals of
        # the raw q_j before evaluating their interval hulls.
        candidate=self.normalized(z)
        u=v=arb(0)
        for a,b,y in zip(reference,candidate,self.q):
            u+=(a-b)*y
            v+=(a+b)*y
        return u*v>0

    def search_start(self):
        # A feasible score. This is only a speed aid, never an assumed bound
        # on the width or a restriction on the searched set.
        picks=[real(j)/4 for j in [1,2,3]]+[real(1)/2**j for j in range(3,20)]
        scores=[self.score(z).lower() for z in picks]
        z=picks[max(range(len(picks)),key=lambda i:scores[i])]
        return max(scores),self.normalized(z)

    def certify(self,depth=23,max_nodes=40000):
        """Enclose ALL minimizers, including possible ties. Never discard a
        branch by the convergence of an optimizer. An unexcluded 0 or infinity
        width raises Unresolved.
        """
        score,witness=self.search_start()
        best=max(arb(0),score)
        roots=[]
        stack=[(0,0)]
        visited=0
        # Both missing endpoints are separately excluded by strict score tests.
        for z in (arb(0),arb(1)):
            if not self.score(z)<best and not self.dominated(z,witness):
                # Obtain a stronger witness if the initial grid missed it.
                lo,hi=arb(0),arb(1)
                for _ in range(50):
                    mid=(lo+hi)/2
                    D,N,J,_=self.moments(mid)
                    best=max(best,(normsq(N)/positive(D,'point variance')).lower())
                    if N*J>0:lo=mid
                    else:hi=mid
                if not self.score(z)<best and not self.dominated(z,self.normalized(mid)):
                    raise Unresolved('A limiting width cannot be excluded')
        if not best>0:raise Unresolved('No positive improvement over the linear background')
        while stack:
            a,k=stack.pop()
            lo,hi=real(a)/2**k,real(a+1)/2**k
            z=lo.union(hi)
            visited+=1
            if visited>max_nodes:raise Unresolved('Width subdivision budget reached')
            D,N,J,hbar=self.moments(z)
            # Variance is strictly positive pointwise for this grid.
            if J.is_finite() and not J.contains(0):continue
            if D>0 and (normsq(N)/D)<best:continue
            if k>=depth:
                if self.affine and D>0 and self.dominated(z,witness):continue
                if not D>0 or not z>0 or not z<1:
                    raise Unresolved('Unbounded or ill-conditioned width')
                alpha=N/D
                g=alpha/(z*(1-z))
                width=(self.m*z/(1-z)).sqrt()
                b=self.avg-alpha*hbar-alpha/(1-z)
                c=alpha*self.m/(1-z)**2
                im=g*width/2
                roots.append((g,im,width,c,b))
                continue
            stack.extend([(a*2+1,k+1),(a*2,k+1)])
        if not roots:raise AssertionError('Empty covering of the global optimum')
        g,im,width,c,b=map(hull,zip(*roots))
        # Enclose the squared residual in the original current units.
        loss=arb(0)
        for v,y,w in zip(self.v,self.u,self.d):
            model=v*(c/(v*v+width*width)+b)
            loss+=normsq(y-model-self.intercept)+normsq(w+model-self.intercept)
        if self.zero is not None:loss+=normsq(self.zero-self.intercept)
        # One fixed, feasible curve bounds the optimum loss from above.
        # It avoids treating estimates of g0, width and b as independent.
        W=width.mid()
        z=W*W/(W*W+self.m)
        den,N,_,mu=self.moments(z)
        if den>0:
            alpha=(N/den).mid()
            f=(alpha*self.m/(1-z)**2).mid()
            r=(self.avg-alpha*mu-alpha/(1-z)).mid()
            off=self.intercept.mid()
            feasible=arb(0)
            for v,y,w in zip(self.v,self.u,self.d):
                model=v*(f/(v*v+W*W)+r)
                feasible+=normsq(y-model-off)+normsq(w+model-off)
            if self.zero is not None:feasible+=normsq(self.zero-off)
            loss=loss.intersection(arb(0).union(feasible.upper()))
        for val in (g,im,width,c,b,loss):checked(val,'peak fit')
        return Peak(g,im,width,c,self.intercept,loss,visited,len(roots),b)

def parabola(data):
    """Ordinary least squares of G=a V^2+b on already chosen retained samples."""
    if len(data)<2:raise ValueError('Incomplete overlap')
    x=[real(v)**2 for v,_ in data]
    y=[checked(real(g),'conductance') for _,g in data]
    xm=sum(x)/len(x)
    ym=sum(y)/len(y)
    a=sum((t-xm)*r for t,r in zip(x,y))/positive(sum(normsq(t-xm) for t in x),'bias variance')
    return a,ym-a*xm

def transfer(low,high,top):
    a1,b1=parabola(low)
    a2,b2=parabola(high)
    alpha=a1/nonzero(a2,'second curvature')
    positive(alpha,'overlap scale')
    G=positive(b1+alpha*(real(top)-b2),'reconstructed conductance')
    return 1/G

@dataclass(frozen=True)
class Decision:
    S: arb
    denom: arb
    A: arb
    verdict: str
    plus_margin: arb
    minus_margin: arb

def phases(n):
    if n<3:raise ValueError('At least three equally spaced phases are required')
    return [-(real(2*i)/n).cos_pi() for i in range(n)]

def decision(P,x=None,minimum=0):
    y=[checked(real(t),'signal') for t in P]
    if x is None:x=phases(len(y))
    x=[checked(real(t),'phase') for t in x]
    if len(y)!=len(x):raise ValueError('phase mismatch')
    den=positive(sum(y),'mean signal')
    S=sum(v*w for v,w in zip(x,y))
    A=2*S/den
    if all(t>=0 for t in y):
        A=A.intersection(tight_ratio(y,x))
    a=real(minimum)
    if not a>=0:raise ValueError('Threshold must be nonnegative')
    # Calculate A-a on a common denominator for better dependency handling.
    plus=sum((2*v-a)*w for v,w in zip(x,y))
    minus=sum((-2*v-a)*w for v,w in zip(x,y))
    state='positive' if plus>0 else 'negative' if minus>0 else 'unresolved'
    return Decision(S,den,A,state,plus,minus)

def signed_pair(a,b):
    if 'unresolved' in (a.verdict,b.verdict):return 'unresolved'
    return 'same' if a.verdict==b.verdict else 'reversed'


def tight_ratio(y,x):
    """Sharp box range for 2 sum x_i y_i / sum y_i with nonnegative weights.
    At a minimum take upper weights below the weighted mean and lower
    weights above. For the maximum flip signs. Sort certified endpoints.
    """
    if not all(v>=0 for v in y) or not sum(y)>0:
        raise ValueError('Require nonnegative box with positive total')
    def lower(s):
        terms=sorted((((s*a).lower(),w.lower(),w.upper())
                       for a,w in zip(x,y,strict=True)),key=lambda t:t[0])
        d=sum(lo for a,lo,hi in terms)
        n=sum(a*lo for a,lo,hi in terms)
        b=(2*n/positive(d,'lower sum')).lower()
        for a,lo,hi in terms:
            d+=hi-lo
            n+=a*(hi-lo)
            b=min(b,(2*n/positive(d,'weighted sum')).lower())
        return b
    return lower(1).union(-lower(-1))
