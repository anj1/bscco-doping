"""What can be determined from the normal response of the calibrated geometry?

No measured values are inputs. This tests the forward maps over the cone of
fixed mixtures of three signed surface stencils in a five-site aperture.
"""
if __name__=='__main__':
    from bridge_limits import cap_memory
    cap_memory()

import json
from itertools import product
from math import factorial,prod

import numpy as np
from flint import arb_poly as Poly

from bridge_output import save_json
from height_law import profiles,scalar
from proofmath import R,Mat,ctx,rat,real,clip_bounds
from response_model import OUT


def powers(degree):
    return [(i,j) for j in range(degree+1) for i in range(degree+1-j)]


def poly(var):
    P=Poly([])
    P[var]=1
    return P


def coeffs(p,d,stride):
    return [p[i+stride*j] for i,j in powers(d)]


def determinant(rows):
    a,b,c=rows
    return sum((a[i]*(b[(i+1)%3]*c[(i+2)%3]-b[(i+2)%3]*c[(i+1)%3])
                for i in range(3)), Poly([]))


def radius_bounds(x,w,indices):
    """Signed box radius for errors in each G, after removing a common gain.

    For a fixed sign, the worst endpoint comes from increasing G on one
    side and decreasing it on the other. Bound the resulting signed radius
    coefficientwise using monotonicity in P/N, allowing N or P to vanish.
    """
    pos=sum((z*f for z,f in zip(x,w,strict=True) if z>0),Poly([]))
    neg=sum((-z*f for z,f in zip(x,w,strict=True) if z<0),Poly([]))
    lower,upper=[],[]
    for k in indices:
        a,b=pos[k],neg[k]
        if a.is_zero() and b.is_zero():
            continue
        if not (a>=0 and b>=0 and a+b>0):
            raise ArithmeticError('unresolved sign of a moment coefficient')
        u,v=a.sqrt(),b.sqrt()
        lo,hi=max(R(0),u.lower()),max(R(0),v.lower())
        lower.append(((lo-v.upper())/(lo+v.upper())).lower())
        upper.append(((u.upper()-hi)/(u.upper()+hi)).upper())
    return [max(-1.,clip_bounds(min(lower))[0]),min(1.,clip_bounds(max(upper))[1])]


def secants(indices,G,J):
    """det([G_k u]) is cubic. Use Cramer's rule for relative errors."""
    u=[poly(i) for i in (0,1,4)]
    def row(M):
        return [sum((v*w for v,w in zip(line,u)),Poly([])) for line in M.tolist()]
    rows=[row(G[k]) for k in indices]
    det=coeffs(determinant(rows),3,4)
    if all(v<0 for v in det):
        det=[-v for v in det]
    if not all(v>0 for v in det):
        return dict(indices=indices,status='inconclusive')
    mult=[6//(factorial(i)*factorial(j)*factorial(3-i-j)) for i,j in powers(3)]
    floor=min((v/k).lower() for v,k in zip(det,mult))

    def gain(target):
        vector=row(target)
        nums=[coeffs(determinant([vector if j==i else line for j,line in enumerate(rows)]),3,4)
              for i in range(3)]
        limit=R(0)
        for r,d in enumerate(det):
            for i,j in product(range(3),repeat=2):
                ratio=sum(abs(nums[b][r])*G[k][i,j] for b,k in enumerate(indices))/(d*target[i,j])
                limit=max(limit,ratio.upper())
        return clip_bounds(limit)[1]
    return dict(indices=indices,status='injective',abs_det_floor=clip_bounds(floor)[0],
                coeffs=list(map(clip_bounds,det)),pair_gain=[gain(q) for q in J],
                normal_gain=[gain(q) for q in G])


def compose(m,x,J,G,vertices):
    """Homogenize the harmonic and the ratio over one cone sector."""
    degree=4*len(m)+2
    stride=degree+1
    t=[poly(i) for i in (0,1,stride)]
    def forms(M):
        def quadratic(matrix):
            A=vertices*matrix*vertices.transpose()
            return sum((t[i]*t[j]*A[i,j] for i,j in product(range(3),repeat=2)),Poly([]))
        return list(map(quadratic,M))
    j,g=map(forms,(J,G))
    squares=[a**2 for a in g]
    w=[m[i]*j[i]**2*prod(squares[:i]+squares[i+1:]) for i in range(len(m))]
    den=sum(w,Poly([]))
    top=sum((a*(2*b) for a,b in zip(w,x)),Poly([]))
    q=coeffs(den*g[0],degree,stride)
    if not all(a>0 for a in q):
        raise ArithmeticError('unresolved denominator coefficients')
    def ratios(f):
        return [v/z for v,z in zip(coeffs(f,degree,stride),q)]
    radii=radius_bounds(x,w,[i+j*stride for i,j in powers(degree-2)])
    return ratios(top*g[0]),ratios(den*g[-1]),radii


def supporting_line(a,r,upper):
    """Maximize or minimize R + slope A with a nonnegative slope."""
    sign=1 if upper else -1
    z=np.array([float((sign*x).upper()) for x in a])
    v=np.array([float((sign*x).upper()) for x in r])
    lo,hi=0.,1.
    while z[np.argmax(v+hi*z)]<0 and hi<1e4:
        hi*=2
    for _ in range(36):
        mid=(lo+hi)/2
        if z[np.argmax(v+mid*z)]<0:
            lo=mid
        else:
            hi=mid
    slope=real(round(lo,8))
    vals=[v+slope*w for v,w in zip(r,a)]
    bound=max(v.upper() for v in vals) if upper else min(v.lower() for v in vals)
    return clip_bounds(bound)[int(upper)],float(slope)


def sectors(n):
    """Two triangles per full unit cell of the barycentric mesh."""
    def vertex(i,j):
        assert min(i,j,n-i-j)>=0
        return [R(k)/n for k in (n-i-j,i,j)]
    for i in range(n):
        for j in range(n-i):
            a,b=vertex(i+1,j),vertex(i,j+1)
            yield Mat([vertex(i,j),a,b])
            if i+j+2<=n:
                yield Mat([vertex(i+1,j+1),a,b])


def analyze(m,x,J,G,num):
    """Joint enclosure using one common positive polynomial denominator."""
    cells=[]
    for vertices in sectors(num):
        a,r,radii=compose(m,x,J,G,vertices)
        amin,amax=min(v.lower() for v in a),max(v.upper() for v in a)
        cell=dict(vertices=[[float(v) for v in row] for row in vertices.tolist()],
                  A=[clip_bounds(amin)[0],clip_bounds(amax)[1]],signed_radius=radii)
        if not amin>0:
            cell['lower']=supporting_line(a,r,False) if not amax<0 else (clip_bounds(min(v.lower() for v in r))[0],0.)
        if not amax<0:
            cell['upper']=supporting_line(a,r,True) if not amin>0 else (clip_bounds(max(v.upper() for v in r))[1],0.)
        cells.append(cell)
    assert len(cells)==num*num
    ans=dict(sectors=len(cells),A=[min(q['A'][0] for q in cells),max(q['A'][1] for q in cells)])
    ans['signed_radius']=[min(q['signed_radius'][0] for q in cells),
                          max(q['signed_radius'][1] for q in cells)]
    if any('lower' in c for c in cells):
        ans['positive_below']=min(c['lower'][0] for c in cells if 'lower' in c)
    if any('upper' in c for c in cells):
        ans['negative_above']=max(c['upper'][0] for c in cells if 'upper' in c)
    return ans,cells


def endpoint_witness(m,x,J,G):
    """Two edges of the cone give exactly the same endpoint ratio.

    The target was selected to test the ambiguity near zero. It has no
    experimental provenance. Use continuity, not a rounded root equality.
    """
    target=rat('.901')
    witnesses=[]
    for k in (0,1):
        def project(values,t,s):
            return [(1-t)*(1-s)*M[k,k]+t*(1-s)*M[2,k]+s*(1-t)*M[k,2]+t*s*M[2,2]
                    for M in values]
        def residual(t):
            v=project(G,t,t)
            return v[-1]-target*v[0]
        assert residual(R(0))>0 and residual(R(1))<0
        def find(positive):
            a,b=R(0),R(1)
            for _ in range(40):
                mid=(a+b)/2
                sign=residual(mid)
                if (sign>0 if positive else not sign<0):
                    a=mid
                else:
                    b=mid
            return a if positive else b
        lo,hi=find(True),find(False)
        assert lo<hi and residual(lo)>0 and residual(hi)<0
        def bound(M):
            # A quadratic on [lo,hi] is a convex combination of the two
            # endpoint values and the cross term of its polarized form.
            return [a.union(b).union(c) for a,b,c in zip(
                project(M,lo,lo),project(M,lo,hi),project(M,hi,hi),strict=True)]
        g=bound(G)
        A,_=scalar(m,x,bound(J),g)
        witnesses.append(dict(edge=[(59,65)[k],71],t=clip_bounds(lo.union(hi)),
                          ratio='0.901',third_ratio=clip_bounds(g[2]/g[0]),A=clip_bounds(A)))
    assert witnesses[0]['A'][0]>0>witnesses[1]['A'][1]
    return witnesses


def positive_domain(m,x,J,G):
    """Lower bound A on the positive part of the cone, even if G5 changes sign.

    Use z=G5 and positive differences G_i-G5. Replacing negative terms of
    G5 by zero gives an upper bound B. Enlarge the model to 0 < z <= B,
    independent of the differences, and clear denominators using z=Bv/(1+v).
    """
    diff=[M-G[-1] for M in G[:-1]]
    if not all(v>0 for M in diff for v in M.entries()):
        return None
    stride=4*len(m)+1
    u=[poly(i) for i in (0,1,stride)]
    v=poly(stride*stride)
    def geom(M):
        return sum((u[i]*u[j]*M[i,j] for i,j in product(range(3),repeat=2)),Poly([]))
    bound=geom(Mat(3,3,[max(R(0),z.upper()) for z in G[-1].entries()]))
    g=[(geom(q)*(1+v)+bound*v)**2 for q in diff]+[(bound*v)**2]
    w=[a*geom(y)**2*prod(g[:i]+g[i+1:]) for i,(a,y) in enumerate(zip(m,J))]
    top=sum((f*(2*z) for f,z in zip(w,x)),Poly([]))
    bottom=sum(w,Poly([]))
    ratios=[]
    for i in range(max(len(top),len(bottom))):
        if not (top[i].is_zero() and bottom[i].is_zero()):
            if not bottom[i]>0:
                raise ArithmeticError('indeterminate denominator')
            ratios.append(top[i]/bottom[i])
    return dict(A=[clip_bounds(min(r.lower() for r in ratios))[0],2.],
                signed_radius=radius_bounds(x,w,range(len(bottom))),
                coefficients=len(ratios),condition='G5 > 0',
                G5_diagonal=[clip_bounds(G[-1][i,i]) for i in range(3)])


def study(path,num=8):
    data=json.loads(path.read_text())
    m,x,_,J,G=profiles(data,'plaquette')
    largest=[max(v.upper() for v in row) for row in G]
    least=[min(v.lower() for v in row) for row in G]
    ans=dict(input=path.name,G_by_site=[[clip_bounds(lo)[0],clip_bounds(hi)[1]]
                                        for lo,hi in zip(least,largest)])
    if min(largest)<0:
        return dict(ans,status='nonpositive G for every mixture')
    J,G=[[Mat(3,3,row) for row in group] for group in (J,G)]
    assert all(q>0 for M in J for q in M.entries())
    if not min(least)>0:
        result=positive_domain(m,x,J,G)
        if result is None:
            return dict(ans,status='unresolved conductance')
        return dict(ans,status='conditional on positive endpoint',bound=result)
    rank=secants((0,2,5),G,J)
    coarse,_=analyze(m,x,J,G,1)
    if coarse['A'][0]>0 or coarse['A'][1]<0:
        return dict(ans,status='fixed sign',inverse=rank,bound=coarse)
    bound,cells=analyze(m,x,J,G,num)
    if path.name=='dressed_ligand3_archive_17_160_640_d20.json':
        if rank['status']!='injective':
            raise ArithmeticError('three-site inverse could not be certified')
        ans['endpoint_witnesses']=endpoint_witness(m,x,J,G)
        epsilon=rat('.02233')
        ans['observed_with_error']=dict(epsilon='0.02233',
            positive_below=clip_bounds(real(bound['positive_below'])*(1-epsilon)/(1+epsilon))[0],
            negative_above=clip_bounds(real(bound['negative_above'])*(1+epsilon)/(1-epsilon))[1])
    return dict(ans,status='profile dependent',inverse=rank,bound=bound,cells=cells)


def run():
    if not __debug__:
        raise RuntimeError('assertions must be enabled')
    with ctx.workprec(128):
        results=[]
        for path in sorted(OUT.glob('dressed_*_archive_*_d20.json')):
            result=study(path)
            results.append(result)
            print(path.name,result['status'],result.get('bound'),result.get('inverse',{}).get('pair_gain'),flush=True)
        if results:
            save_json(OUT/'surface_inverse.json',results)


if __name__=='__main__':
    run()
