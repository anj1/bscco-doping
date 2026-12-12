"""Low-bias feedback and S18 parabolic fits for the signed five-site contact.

Gaussian currents and the two continuous least-squares coefficients are
linear probes of the same transition measure. Keep the low-energy lines of
the three-creation sector with all three energies. Integrate each probe
analytically before applying its Taylor enclosure. Units are eV.
"""
if __name__=='__main__':
    from bridge_limits import cap_memory
    cap_memory()

import argparse
import json
from math import factorial

from flint import arb_poly as Poly
from aperture_bound import Hamiltonian, transfer_grids, fourier
from bridge_output import save_json
from dressed_bound import projection, triple
from proofmath import R, Mat, ctx, rat, real, mesh, diagonal, clip_bounds, err
from response_model import OUT
from sign_audit import read_ball

DEG=14
K=640
# Omit a common central interval [-1,1] mV from both fits. The
# 15/1 row supplies the low trace. The others define sensitivity tests.
FITS=((15,1),)+tuple((w,s) for w in (18,20,25,30,35,40) for s in (1,2))
DISTS=((0,0),(1,0),(1,1),(2,0))


def center(E):
    k=round(float((E*10000).mid()))
    delta=E*1000-R(k)/10
    if not E>0 or not abs(delta)<=rat('.050001'):
        raise ArithmeticError('low-energy bin condition failed')
    return k,delta


def moments(d):
    v=[R(1)]
    for j in range(1,DEG+1):
        v.append(v[-1]*d/j)
    return v


def tip_bins(rec,dressed):
    """Signed factorial-scaled moments on the occupied and empty tip sides."""
    t=rec['tip']
    p=rat('.17')
    z=2*p/(1+p)
    rem=(1-p)*(1-z)/2
    aa=3*rat(rec['J'])/(2*(1+p)**2)
    mu,chi,gap=[real(t[key])+err(rat(t['radius'])) for key in ('mu','chi','gap')]
    bins={}
    n=t['n']
    for _,(e,_,h,f) in enumerate(mesh(n,1)):
        h,f=h[0],f[0]
        xi=z*e[0]-4*aa*h*chi-mu
        E=(xi*xi+(gap*f)**2).sqrt()
        if E>rat('.0641'):
            continue
        k,d=center(E)
        if k>K:
            continue
        u,v=(1+xi/E)/(4*n*n),(1-xi/E)/(4*n*n)
        c=gap*f*f/(4*n*n*E)
        diag=h*h-f*f
        axis=2*(h*h+f*f)-1
        row=Mat([[u,v,u*h,v*h,c,u*diag,v*diag,u*axis,v*axis]])
        if k not in bins:
            bins[k]=Mat(DEG+1,9)
        bins[k]+=Mat(DEG+1,1,moments(d))*row
    def arr(j):
        return [Poly([bins[k][i,j] if k in bins else 0 for k in range(K+1)])
                for i in range(DEG+1)]
    a,b,c,d,f,g,h,r,s=map(arr,range(9))
    zero=[Poly([]) for _ in a]
    terms=[triple(q) for q in ((a,b,zero),(c,d,f),(g,h,zero))]
    norms=list(map(read_ball,dressed['masses']))
    if not all(w>0 for w in norms):
        raise ArithmeticError('singular plaquette normalization')
    extra=[[] for _ in DISTS]
    for u,v,w in zip(*terms,strict=True):
        x,y,t=(q*(rem/m) for q,m in zip((u+2*v+w,u-w,u-2*v+w),norms))
        for out,P in zip(extra,[(x+2*y+t)*(R(1)/4),(x-t)*(R(1)/8),(x-2*y+t)*(R(1)/16),Poly([])]):
            out.append(P.truncate(K+1))
    occupied=[[z*q+v for q,v in zip(row,term)] for row,term in zip((b,d,h,s),extra)]
    empty=[[z*q for q in row] for row in (a,c,g,r)]
    # On a diagonal of the normalized plaquette, the original onsite
    # low-energy mass divided by the least mode norm is an upper bound.
    mass=[]
    low_u,low_v=R(0),R(0)
    for k in range(K+1):
        low_u+=a[0][k]
        low_v+=b[0][k]
        if k%10==0:
            mt=z*(low_u+low_v)+rem*low_u*low_v**2/min(norms)
            mass.append(mt.upper())
    return occupied+empty,mass


def geometry(window):
    lower=rat('.001')
    upper=R(window)/1000
    width=rat('.015')
    def avg(n):
        return (upper**(n+1)-lower**(n+1))/((n+1)*(upper-lower)*width**n)
    mu=avg(2)
    return lower,upper,width,mu,avg(4)-mu*mu


def gaussian(x,s,primitive=False):
    """Taylor derivatives in d for phi_s(s*x - d*1meV) and its primitive."""
    density=(-x*x/2).exp()/(2*R.pi()).sqrt()
    coeff=[density]
    for i in range(DEG):
        coeff.append(x*coeff[i]-i*coeff[max(0,i-1)])
    step=rat('.001')/s
    a=[v*step**j/s for j,v in enumerate(coeff)]
    if not primitive:
        return a
    b=[(x/R(2).sqrt()).erf()/2]+[-v*step**j for j,v in enumerate(coeff[:-1],1)]
    return a,b


def fit_kernel(E,window,sigma):
    """Integrate the Gaussian derivative over symmetric voltage windows.

    Fit a*(V/15mV)^2+b. A negative line at -E enters with minus its
    current. Both even voltage moments therefore use the same kernel.
    """
    lower,upper,width,mu,var=geometry(window)
    s=R(sigma)/1000
    a,b=[R(0)]*(DEG+1),[R(0)]*(DEG+1)
    for v,sign in ((-lower,1),(-upper,-1),(upper,1),(lower,-1)):
        phi,P=gaussian((v-E)/s,s,True)
        for k in range(DEG+1):
            a[k]+=sign*phi[k]
            # [(v^2+2s^2) phi_s(v-e) - 2 e Phi((v-e)/s)] at the boundaries
            q=E*P[k]+(k*rat('.001')*P[k-1] if k else 0)
            b[k]+=sign*((v*v+2*s*s)*phi[k]-2*q)
    h=2*(upper-lower)
    slope=[(v/width**2-mu*u)/(h*var) for u,v in zip(a,b)]
    return slope,[u/h-mu*v for u,v in zip(a,slope)]


def detector(fits):
    """Each row acts on all energy bins and moment orders."""
    table=[]
    for i in range(K+1):
        e=R(i)/10000
        rows=[gaussian((rat('.015')-e)*1000,rat('.001'))]
        for w,s in fits:
            rows.extend(fit_kernel(e,w,s))
        table.append(rows)
    return Mat([[v for row in orders for v in row] for orders in zip(*table)])


def upper(A):
    return [A[i,j] for i in range(3) for j in range(i,3)]


def spatial(U,L,col,cs):
    """All pairs of center and four neighbors, with explicit translation.

    Each real 2 by 3 array holds real and imaginary parts for all stencils.
    Group ordered pairs only after restoring both x and y phases.
    """
    def site(i):
        return Mat([[U[(a*3+j)*L+i,col] for j in range(3)] for a in range(2)])
    lines=[site(i) for i in range(L)]
    out=[[] for _ in DISTS]
    for i in range(L//2+1):
        C=lines[i]
        P,Q=lines[(i+1)%L],lines[(i-1)%L]
        X,Y=[r*P+r.transpose()*Q for r in cs]
        B=C.transpose()*C
        A=2*(P.transpose()*P+Q.transpose()*Q)
        D=C.transpose()*(X+Y)
        F=X.transpose()*Y
        forms=[B+A,D+D.transpose(),F+F.transpose(),X.transpose()*X+Y.transpose()*Y-A]
        for row,M in zip(out,forms):
            row.extend(upper(M))
    return [q for row in out for q in row]


def sample_bins(rec,heights,verbose=False):
    h=Hamiltonian(rec)
    n,L=h.n,h.L
    assert L==10 and h.h==1 and len(heights)==3
    tables,_,l1=transfer_grids(heights,n)
    C,S=fourier(L),fourier(L,True)
    bins={}
    variation,edge=[R(0)]*65,[R(0)]*65
    def rot(t):
        c,s=t.cos(),t.sin()
        return Mat([[c,-s],[s,c]])
    for idx,E,W,V,res,gap in h.eigensystems(True):
        if verbose and idx%1024==0:
            print('sample',idx,flush=True)
        if all(v-res>rat('.0641') for v in E):
            continue
        x,y=divmod(idx%(h.blocks//2),n)
        cs=[rot((R(i)+shift)*2*R.pi()/n) for i,shift in ((x,R(1)/2),(y,R(3)/4))]
        values=[[A[x+t,(y+t)%n] for t in range(0,n,n//L)] for A in tables]
        # Norm of any one position test in this block, including the
        # sheet-independent electronic residue. There are 25 ordered pairs.
        scale=25*h.z*max(sum(v**2 for v in row).upper() for row in values)/L
        # The minimum true positive energy is at least min(E)-res
        # by Weyl's inequality. Round down to an integer in meV.
        floor=min(64,int(float((min(E)-res).lower())*1000))
        if not 0<=floor or not min(E)-res>=R(floor)/1000:
            raise ArithmeticError('invalid sample threshold')
        variation[floor]+=res*scale/h.blocks
        edge[floor]+=res*scale/(2*gap*h.blocks)
        ops=list(map(diagonal,values))
        U,T=projection(W,ops,C,S),projection(V,ops,C,S)
        for col,e in enumerate(E):
            if e>rat('.0641'):
                continue
            k,d=center(e)
            if k>K:
                continue
            if k not in bins:
                bins[k]=Mat(DEG+1,8*36)
            row=spatial(U,L,col,cs)+spatial(T,L,col,cs)
            bins[k]+=Mat(DEG+1,1,moments(d))*Mat([row])
    assert idx+1==h.blocks
    return bins,h.blocks,(variation,edge,25*h.z*l1*l1)


def convolve(tip,bins,blocks,table,verbose=False):
    # Each convolution index is the sum of all bin indices, even for
    # the three-creation contribution. Discard indices above K at the end.
    def expand(terms):
        return [row[i] for i in range(K+1) for row in terms]
    forward,total=[],[]
    for ij in range(36):
        if verbose and ij%6==0:
            print('phase',ij//6,flush=True)
        terms=[Poly([]) for _ in range(DEG+1)]
        for v,t in enumerate(tip):
            for k in range(DEG+1):
                p=Poly([bins[i][k,ij+36*v] if i in bins else 0 for i in range(K+1)])
                for j in range(DEG+1-k):
                    terms[k+j]+=p*t[j]
            if v==3:
                forward.append(expand(terms))
        total.append(expand(terms))
    positive=Mat([[table[0,j] for j in range(table.ncols())]])*Mat(forward).transpose()
    combined=table*Mat(total).transpose()
    for j in range(36):
        combined[0,j]=positive[0,j]
    return combined*(R(1)/blocks)


def deviations(mt,errors,fits):
    """End-to-end bounds on each matrix entry before the scalar transfer."""
    variation,edge,scale=errors
    assert DEG==14 and K==640
    # Coefficients through 14. The 16th moment bounds the absolute
    # Fourier moments of order 15 and 16.
    remainder=2027025*rat('.200004')**15/((2*R.pi()).sqrt()*factorial(15))
    # At an omitted bin the total excitation is at least 63.899 meV.
    # Bias <=40 meV and sigma <=2 meV give at least 11 widths of margin.
    tail=4*scale*11*(-R(121)/2).exp()
    def line(w,sigma):
        # For this probe only tip energies up to (w+11*sigma-floor)
        # meV can matter. All other true and center lines are tails.
        u=w+11*sigma
        s=R(sigma)/1000
        density=1/(2*R.pi()).sqrt()
        slope=density*(-R(1)/2).exp()
        return sum((slope*variation[j]/s+density*edge[j])*mt[u-j]
                   for j in range(u+1))/s
    other=scale*mt[-1]*remainder+tail
    s=rat('.001')
    yield line(15,1)+other/s
    for w,sigma in fits:
        assert 15<=w<=40 and 1<=sigma<=2
        s=R(sigma)/1000
        lo,hi,W,mu,var=geometry(w)
        # Integration by parts bounds each low-fit functional of a
        # derivative in terms of the maximum of the undifferentiated line.
        h=2/(hi-lo)
        smooth=line(w,sigma)*h
        a=((mu+(hi/W)**2)*smooth+2*mu*other/s**2)/var
        yield a
        yield smooth+other/s**2+mu*a


def unpack(values,errors):
    assert values.nrows()==len(errors)
    result=[]
    for row,e in zip(values.tolist(),errors,strict=True):
        rows=[]
        for i in range(6):
            entries=row[i*6:i*6+6]
            rows.append([clip_bounds(entries[k]+err(e)) for k in (0,1,2,1,3,4,2,4,5)])
        result.append(rows)
    return result


def compute(rec,dressed,fits=FITS,verbose=False):
    if verbose:
        print('low tip',flush=True)
    tip,mt=tip_bins(rec,dressed)
    if verbose:
        print('Gaussian probes',flush=True)
    table=detector(fits)
    bins,blocks,errors=sample_bins(rec,dressed['heights'],verbose)
    dev=list(deviations(mt,errors,fits))
    if verbose:
        print('absolute errors',list(map(float,dev)),flush=True)
    values=convolve(tip,bins,blocks,table,verbose)
    feed,*fields=unpack(values,dev)
    return dict(heights=dressed['heights'],central_exclusion_mv=1,low_sigma_mv=1,
                entry_errors=[clip_bounds(v)[1] for v in dev],tip_mass_upper=clip_bounds(mt[-1])[1],
                feed=feed,fits=[dict(window_mv=w,sigma_mv=s,a=fields[2*j],b=fields[2*j+1])
                                for j,(w,s) in enumerate(fits)])


def generate(path):
    from feedback_check import compare
    source=json.loads(path.read_text())
    rec=json.loads((OUT/source['source']).read_text())
    with ctx.workprec(rec['precision']):
        result=compute(rec,source,verbose=True)
    result['source']=path.name
    compare(result,rec,steps=(.00003125,))
    save_json(OUT/path.name.replace('dressed_','feedback_'),result)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions must be enabled')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',nargs='?',default='ligand3')
    parser.add_argument('--p',type=int,nargs='+',default=[17])
    options=parser.parse_args()
    for p in options.p:
        generate(OUT/f'dressed_{options.model}_archive_{p}_160_640_d20.json')
