"""Propagate the S18 affine transfer through a continuous contact family.

A low and a high scan can have different scalar gains at every site. A
second test even lets the *shape* change at each site and between scans.
"""
if __name__=='__main__':
    from bridge_limits import cap_memory
    cap_memory()

from itertools import product
from math import prod
import json

from flint import arb_poly as Poly
from height_law import profiles,scalar
from proofmath import R,ctx,clip_bounds
from response_model import OUT,save
from sign_audit import read_ball
from surface_inverse import poly,radius_bounds


def endpoints(vals):
    vals=list(vals)
    return clip_bounds(min(v.lower() for v in vals))[0],clip_bounds(max(v.upper() for v in vals))[1]


def add(row,name,val):
    row[name+'_lo'],row[name+'_hi']=clip_bounds(val)


def direct(rows):
    return [list(map(read_ball,r)) for r in rows]


def harmonic(m,x,r):
    return 2*sum(w*q*v for w,q,v in zip(m,x,r))/sum(w*v for w,v in zip(m,r))


def site_values(m,x,rows,idx):
    """Actual fits at one stencil, with both setpoint gains eliminated."""
    J,G,F,A,B,C,D=[[row[4*idx] for row in group] for group in rows]
    assert all(v>0 for v in F+A+C+J)
    T=[b+a*(g-d)/c for g,a,b,c,d in zip(G,A,B,C,D)]
    r={}
    add(r,'min_G',min(q.lower() for q in G).union(min(q.upper() for q in G)))
    add(r,'min_T',min(q.lower() for q in T).union(min(q.upper() for q in T)))
    add(r,'raw',scalar(m,x,J,F)[0])
    if not all(g>0 for g in G):
        r['status']='failed direct'
        return r
    add(r,'A_direct',scalar(m,x,J,G)[0])
    if not all(v>0 for v in T):
        r['status']='failed transfer'
        return r
    r['status']='positive'
    Rn=[10000*f/t for f,t in zip(F,T)]
    add(r,'R_Mohm',sum(w*v for w,v in zip(m,Rn))/sum(m))
    add(r,'AR',harmonic(m,x,Rn))
    val,rad=scalar(m,x,J,T)
    add(r,'A',val)
    add(r,'signed_radius',rad)
    k=[t/g for t,g in zip(T,G)]
    r['T_G_lo'],r['T_G_hi']=endpoints(k)
    return r


def independent(m,x,rows):
    """High and low shapes vary independently, even between sites.

    v=(G-b2)/a2 is a ratio of quadratic forms, bounded by the ratios
    of corresponding coefficients. Transfer T=b1+a1*v remains quadratic
    in the low shape. Use all low coefficient ratios for R and (j/T)^2.
    """
    means=[]
    mass=[]
    for w,(j,g,f,a,b,c,d) in zip(m,zip(*rows)):
        if all(q<0 for q in g):
            return dict(free_status='failed direct')
        assert all(q>0 for q in j+f+a+c)
        ratios=[(u-v)/t for u,v,t in zip(g,d,c)]
        lo=min(q.lower() for q in ratios)
        # A second lower bound is valid when the physical derivative is positive.
        lo=max(lo,min((-u/v).lower() for u,v in zip(d,c)))
        hi=max(q.upper() for q in ratios)
        if not hi>=lo:
            return dict(free_status='failed direct')
        den=[(p+q*lo,p+q*hi) for p,q in zip(b,a)]
        if not all(l>0 for l,h in den):
            return dict(free_status='unresolved transfer')
        # Use monotonicity before interval division. A wide ball around T
        # would needlessly lose positivity after the division and squaring.
        def hull(values):
            z=list(values)
            return min(v.lower() for v in z),max(v.upper() for v in z)
        means.append(hull(10000*u/t for u,pair in zip(f,den) for t in pair))
        mass.append(hull((u/t)**2 for u,pair in zip(j,den) for t in pair))
    ans=dict(free_status='bounded given positive G')
    ans['free_R_Mohm_lo'],ans['free_R_Mohm_hi']=endpoints(
        sum(w*v for w,v in zip(m,r))/sum(m) for r in zip(*means))
    ans['free_site_R_lo'],ans['free_site_R_hi']=endpoints(q for pair in means for q in pair)
    # A linear-fractional extremum on a positive box occurs at a vertex.
    assert all(lo>0 for lo,hi in mass)
    vals=[harmonic(m,x,v) for v in product(*mass)]
    ans['free_A_lo'],ans['free_A_hi']=endpoints(vals)
    return ans


def uniform(m,x,rows):
    """All nonnegative mixtures, fixed across sites and identical in both scans."""
    if any(all(q<0 for q in t) for t in rows[1]):
        return dict(status='failed direct')
    stride=8*len(m)+1
    u=[poly(k) for k in (0,1,stride)]
    def form(entries):
        return sum((v*w*t for v,(w,t) in zip(entries,product(u,repeat=2))),Poly([]))
    j,g,f,a,b,c,d=[[form(t) for t in q] for q in rows]
    if any(not all(q>0 for q in t) for t in rows[1]):
        # G5 may be negative. On the region G5>0 use a larger cone
        # by treating G5 as an independent scalar in (0,H].
        if not all(v>w for t in rows[1][:-1] for v,w in zip(t,rows[1][-1])):
            return dict(status='unresolved direct')
        H=form([max(R(0),v.upper()) for v in rows[1][-1]])
        t=poly(stride*stride)
        diff=[q-g[-1] for q in g[:-1]]+[Poly([])]
        den=[(B*C+A*(z-D))*(1+t)+A*H*t for z,A,B,C,D in zip(diff,a,b,c,d)]
        status='conditional on G5 > 0'
    else:
        den=[B*C+A*(Z-D) for Z,A,B,C,D in zip(g,a,b,c,d)]
        status='positive'
    if not all(v.is_zero() or v>0 for p in den for v in p.coeffs()):
        return dict(status='unresolved transfer')
    sq=[v**2 for v in den]
    w=[k*(J*C)**2*prod(sq[:i]+sq[i+1:]) for i,(J,C,k) in enumerate(zip(j,c,m))]
    top=sum((q*(2*z) for q,z in zip(w,x)),Poly([]))
    bottom=sum(w,Poly([]))
    indices=[k for k in range(max(len(top),len(bottom))) if not (top[k].is_zero() and bottom[k].is_zero())]
    if not all(bottom[k]>0 for k in indices):
        return dict(status='unresolved normalization')
    ans=dict(status=status,coefficients=len(indices))
    ans['A_lo'],ans['A_hi']=endpoints(top[k]/bottom[k] for k in indices)
    ans['A_lo'],ans['A_hi']=max(-2.,ans['A_lo']),min(2.,ans['A_hi'])
    ans['signed_radius_lo'],ans['signed_radius_hi']=radius_bounds(x,w,indices)
    if status=='positive':
        # Separate degree-24 bound for the mean normal resistance.
        total=prod(den)
        num=sum((k*F*C*prod(den[:i]+den[i+1:]) for i,(F,C,k) in enumerate(zip(f,c,m))),Poly([]))
        ids=[i for i in range(max(len(total),len(num))) if not (total[i].is_zero() and num[i].is_zero())]
        assert all(total[i]>0 for i in ids)
        ans['R_Mohm_lo'],ans['R_Mohm_hi']=endpoints(10000*num[i]/(total[i]*sum(m)) for i in ids)
    return ans


def study(path):
    data=json.loads(path.read_text())
    dressed=json.loads((OUT/data['source']).read_text())
    record=json.loads((OUT/dressed['source']).read_text())
    m,x,_,j,g=profiles(dressed,'plaquette')
    low=data['fits'][0]
    assert (low['window_mv'],low['sigma_mv'])==(15,1)
    base=(j,g,direct(data['feed']),direct(low['a']),direct(low['b']))
    singles,cone=[],[]
    for fit in data['fits'][1:]:
        rows=(*base,direct(fit['a']),direct(fit['b']))
        header=dict(model=record['model'],p=record['p'],window_mv=fit['window_mv'],sigma_mv=fit['sigma_mv'])
        for i,iz in enumerate(data['heights']):
            singles.append(dict(**header,iz=iz,**site_values(m,x,rows,i)))
        cone.append(dict(**header,**uniform(m,x,rows),**independent(m,x,rows)))
    return singles,cone


def run():
    if not __debug__:
        raise RuntimeError('assertions must be enabled')
    first,second=[],[]
    with ctx.workprec(128):
        for path in sorted(OUT.glob('feedback_*_archive_*_d20.json')):
            single,cone=study(path)
            first.extend(single)
            second.extend(cone)
            print(path.name,sorted(set(r['status'] for r in cone)),flush=True)
    if not first:
        raise FileNotFoundError('run feedback_bound.py first')
    save('feedback_law.csv',first)
    save('feedback_cone.csv',second)


if __name__=='__main__':
    run()
