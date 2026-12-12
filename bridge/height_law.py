"""A sharp test on a continuous mixture of two signed Wannier stencils."""
if __name__=='__main__':
    from bridge_limits import cap_memory
    cap_memory()

from math import prod
import json
from flint import arb_poly as Poly

from bridge_output import save_json
from nonlinear_bound import fields
from proofmath import R, ctx, clip_bounds, rat
from response_model import OUT, save
from sign_audit import read_ball,sign_radius


def profiles(data,sector):
    record=json.loads((OUT/data['source']).read_text())
    m,c,_=fields(record['L'])
    x=[-c[i] for i in range(len(m))]
    assert record['h']==1 and data['heights']==[59,65,71]
    loc=list(map(rat,record['charges_before_centering']))
    delta=rat(record['p'])-sum(a*b for a,b in zip(m,loc))/sum(m)
    p=[v+delta for v in loc]
    J=[list(map(read_ball,row)) for row in data['pair']]
    G=[list(map(read_ball,row)) for row in data['coherent']]
    if sector!='coherent':
        G=[[v+read_ball(d) for v,d in zip(row,term)] for row,term in zip(G,data[sector])]
    return m,x,p,J,G


def scalar(m,x,J,G):
    mass=[a*(b/c)**2 for a,b,c in zip(m,J,G)]
    return 2*sum(u*w for u,w in zip(x,mass))/sum(mass),sign_radius(x,mass)


def interpolation(m,x,J,G,l,r):
    """Use u=t/(1-t). All common powers cancel from the harmonic."""
    def line(row):
        return Poly([row[3*l+l],row[3*l+r]+row[3*r+l],row[3*r+r]])
    denoms=[line(g) for g in G]
    if not all(d[k]>0 for d in denoms for k in range(3)):
        return dict(status='unresolved denominator')
    currents=[line(j) for j in J]
    weights=[]
    for i,amp in enumerate(currents):
        weights.append((amp*prod(denoms[:i]+denoms[i+1:]))**2*m[i])
    top=sum((P*(2*u) for P,u in zip(weights,x)),Poly([]))
    bottom=sum(weights,Poly([]))
    if not all(bottom[i]>0 for i in range(4*len(m)+1)):
        return dict(status='unresolved normalization')
    ratios=[top[i]/bottom[i] for i in range(len(bottom))]
    result=dict(status='positive conductance',ratios=list(map(clip_bounds,ratios)),
                range=[clip_bounds(min(v.lower() for v in ratios))[0],
                       clip_bounds(max(v.upper() for v in ratios))[1]])
    if not all(q>0 or q<0 for q in ratios):
        return result
    flips=sum((v>0)!=(w>0) for v,w in zip(ratios,ratios[1:]))
    result['variations']=flips
    if flips==1:
        # Descartes and the strict endpoint signs force exactly one root.
        orient=1 if ratios[0]>0 else -1
        # Bisect the two bounds independently. Stopping at the first
        # undecidable midpoint can discard most of the achieved accuracy.
        def endpoint(positive):
            a,b=R(0),R(1)
            for _ in range(40):
                mid=(a+b)/2
                sign=top(mid/(1-mid))*orient
                if (sign>0 if positive else not sign<0):
                    a=mid
                else:
                    b=mid
            return a if positive else b
        lo,hi=endpoint(True),endpoint(False)
        assert lo<hi
        assert top(lo/(1-lo))*orient>0
        assert hi==1 or top(hi/(1-hi))*orient<0
        result['crossing']=clip_bounds(lo.union(hi))
    return result


def audit(path):
    data=json.loads(path.read_text())
    rec=json.loads((OUT/data['source']).read_text())
    rows=[]
    paths=[]
    for route in ('coherent','local','plaquette'):
        m,x,p,J,G=profiles(data,route)
        for i,iz in enumerate(data['heights']):
            j=[v[4*i] for v in J]
            g=[v[4*i] for v in G]
            pair=clip_bounds(scalar(m,x,j,[R(1)]*len(m))[0])
            row=dict(model=rec['model'],p=rec['p'],route=route,iz=iz,
                     A_pair_lo=pair[0],A_pair_hi=pair[1],
                     min_G=clip_bounds(min(v.lower() for v in g))[0],
                     max_G=clip_bounds(max(v.upper() for v in g))[1],
                     low_upper_pA=data.get('bound_pA_'+route))
            for name,(amp,tol) in [('sum',scalar(m,x,j,p))]+(
                 [('differential',scalar(m,x,j,g))] if all(v>0 for v in g) else []):
                row[name+'_lo'],row[name+'_hi']=clip_bounds(amp)
                row[name+'_radius_lo'],row[name+'_radius_hi']=clip_bounds(tol)
            if not all(v>0 for v in g):
                assert any(v<0 for v in g)
            rows.append(row)
        for l,r in ((0,1),(1,2),(0,2)):
            paths.append(dict(route=route,left=data['heights'][l],right=data['heights'][r],
                              **interpolation(m,x,J,G,l,r)))
    return rows,paths


def run():
    if not __debug__:
        raise RuntimeError('assertions must be enabled')
    rows=[]
    tests={}
    with ctx.workprec(112):
        for path in sorted(OUT.glob('dressed_*_archive_*_d20.json')):
            result,paths=audit(path)
            rows.extend(result)
            tests[path.name]=paths
            print(path.name,[(r['iz'],r.get('differential_lo'),r.get('differential_hi'))
                             for r in result if r['route']=='plaquette'])
            for test in paths:
                if 'crossing' in test:
                    print(test['route'],test['left'],test['right'],test['crossing'])
    if not rows:
        raise RuntimeError('run dressed_bound.py first')
    save('height_law.csv',rows)
    save_json(OUT/'height_law.json',tests)


if __name__=='__main__':
    run()
