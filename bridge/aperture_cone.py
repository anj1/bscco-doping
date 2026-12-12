"""Uniform upper bounds for a class of transfer matrices, from aperture_bound."""
if __name__=='__main__':
    from bridge_limits import cap_memory
    cap_memory()

from itertools import product
import json

import numpy as np
from aperture import square
from bridge_output import save_json
from proofmath import Mat, R, ctx, real, rat, clip_bounds
from response_model import OUT, save
from sign_audit import read_ball


def load(data):
    n=len(data['heights'])
    return [{tuple(k):[Mat(n,n,list(map(read_ball,r))) for r in values]
             for k,values in zip(data['order'],sheet,strict=True)} for sheet in data['sheets']]


def matrices(sheets,sites,i):
    """Real symmetric quadratic response indexed by (aperture, height)."""
    L=len(sheets[0][0,0])
    H=sheets[0][0,0][0].nrows()
    out=[]
    for sheet in sheets:
        M=Mat(H*len(sites),H*len(sites))
        for ia,(x,y) in enumerate(sites):
            for ib,(s,t) in enumerate(sites):
                a,b=int(x-s),int(y-t)
                if a<0 or (a==0 and b<0):
                    continue
                terms=sheet[a,b][(i+int(x+y))%L]
                for u,v in product(range(H),repeat=2):
                    M[ia*H+u,ib*H+v]=M[ib*H+v,ia*H+u]=terms[u,v]
        out.append(M)
    return out


def envelope(mats,n,depth,indices):
    """Entrywise domination for nonnegative weights and independent depths."""
    even,odd=mats
    H=even.nrows()//n
    bound=np.zeros((n,n))
    factors=[((1+a)*(1+b),(1-a)*(1-b)) for a,b in product((-depth,depth),repeat=2)]
    for a in range(n):
        for b in range(a+1):
            value=max((r*even[a*H+u,b*H+v]+s*odd[a*H+u,b*H+v]).upper()
                      for r,s in factors for u,v in product(indices,repeat=2))
            upper=clip_bounds(value)[1]
            if a!=b:
                upper=max(upper,0.)
            bound[a,b]=bound[b,a]=upper
    return bound


def row_bound(U):
    """A proposed positive scaling, checked in interval arithmetic."""
    n=len(U)
    # Positive perturbation makes the largest eigenvector strictly positive.
    v=abs(np.linalg.eigh(U+np.max(abs(U))*1.e-5)[1][:,-1])
    v=np.maximum(np.rint(v/v.max()*10000),1).astype(int)
    candidates=[]
    for w in ([1]*n,v.tolist()):
        bound=max((sum(real(t)*k for t,k in zip(row,w))/l).upper()
                  for row,l in zip(U,w))
        candidates.append((clip_bounds(bound)[1],w))
    return min(candidates,key=lambda z:z[0])


def low_bound(info,n,depth,indices,*,occupied_upper=None):
    """Forward current bound with a 1 meV standard-deviation probe.

    The high-energy tail needs a bound on *all* occupied tip weight.
    The coherent residue suffices only for an undressed contact.
    """
    norm=max(real(info['norms'][i][1]) for i in indices)
    # Keep the dimensionful calibration out of the sign result. Each site
    # has total absolute envelope <= 1, with an arbitrary depth per term.
    pa=4*R.pi()*rat('1.602176634e-19')/rat('6.582119569e-16')*10**12
    sigma=rat('.001')
    peak=1/(sigma*(2*R.pi()).sqrt())
    # The forward transition suffices for an upper bound on signed current.
    ms=sum(map(real,info['low_sample']))
    mt=real(info['low_tip'])
    if occupied_upper is None:
        occupied_upper=real(info['tip_z'])
    tail=real(info['l1'][1])**2*real(info['z'])*occupied_upper*R(-50).exp()
    return clip_bounds(pa*(n*norm*(1+depth))**2*peak*(ms*mt+tail))[1]


def certify(info,specific=False):
    sheets=load(info)
    sites=square(info['side'])
    n=len(sites)
    heights=info['heights']
    L=len(sheets[0][0,0])
    values=[matrices(sheets,sites,i) for i in range(L)]
    tests=[]
    index=list(range(len(heights)))
    for idx in ([index]+[[i] for i in index] if specific else [index]):
        for key in ('0','.05','.1','.2'):
            depth=rat(key)
            terms=[]
            for i,pair in enumerate(values):
                U=envelope(pair,n,depth,idx)
                upper,d=row_bound(U)
                terms.append(dict(site=i,upper=upper,weights=d,diagonal=U.diagonal().tolist(),
                                  max_row=float(U.sum(axis=1).max())))
            worst=max(terms,key=lambda s:s['upper'])
            tests.append(dict(stencils=[heights[i] for i in idx],depth=key,
                    worst_site=worst['site'],upper=worst['upper'],
                    low_upper_pA=low_bound(info,n,depth,idx),sites=terms))
    return tests


def run():
    if not __debug__:
        raise RuntimeError('assertions must be enabled')
    rows=[]
    with ctx.workprec(112):
        for path in sorted(OUT.glob('aperture_bound_*_archive_*_d20.json')):
            data=json.loads(path.read_text())
            record=json.loads((OUT/data['source']).read_text())
            tests=certify(data,True)
            save_json(OUT/path.name.replace('aperture_bound','aperture_cone'),
                      dict(source=path.name,tests=tests))
            for t in tests:
                rows.append(dict(model=record['model'],p=record['p'],sigma_mv=data['sigma_mv'],
                  stencils='/'.join(map(str,t['stencils'])),depth=t['depth'],upper=t['upper'],
                  worst_site=t['worst_site'],low_upper_pA=t['low_upper_pA']))
            print(path.name,[(round(t['upper'],5),round(t['low_upper_pA'],4)) for t in tests[:4]],flush=True)
    if not rows:
        raise RuntimeError('run aperture_bound.py first')
    save('aperture_cone.csv',rows)


if __name__=='__main__':
    run()
