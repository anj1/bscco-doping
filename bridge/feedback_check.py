"""Replay the interval feedback matrices with the binned SIS solver.

Gauss-Legendre integration of the traces is independent of the endpoint
antiderivatives and of the energy moment code in feedback_bound.py.
"""
if __name__=='__main__':
    from bridge_limits import cap_memory
    cap_memory()

import argparse
import json

import numpy as np

from aperture import Sample, Tip, evaluate, apertures
from pair_check import unit_stencils
from removal import dressed, supplement
from response_model import OUT, drive_by_name, save


def fit_weights(axis,window,sigma,order=112):
    """Linear least-squares fit on the two intervals, using both bias signs."""
    t,w=np.polynomial.legendre.leggauss(order)
    positive=.001+(.001*window-.001)*(t+1)/2
    volt=np.r_[-positive,positive]
    w=np.tile(w,2)
    design=np.column_stack([(volt/.015)**2,np.ones_like(volt)])
    transform=np.linalg.solve((design.T*w)@design,design.T*w)
    z=(axis[None,:]-volt[:,None])/(.001*sigma)
    return transform@(z*np.exp(-z*z/2))/(np.sqrt(2*np.pi)*(.001*sigma)**2)


def binned(rec,result,step):
    model=drive_by_name(rec['model'])
    sample=Sample(model,float(rec['p']),rec['n'],rec['L'],rec['h'],rec['mode'])
    areas={'cross':apertures()['cross']}
    t=Tip(model.J,rec['tip']['n'],step,areas)
    tip=dressed(t,supplement(t,'plaquette'))
    coords,W=unit_stencils(result['heights'])
    axis=step*np.arange(-round(.075/step),round(.075/step)+1)
    weights=np.vstack([fit_weights(axis,q['window_mv'],q['sigma_mv']) for q in result['fits']])
    def form(v):
        z=evaluate(sample,tip,(coords,v),areas,bias_limit=.075)['cross']
        np.testing.assert_allclose(z.axis,axis,atol=1.e-15)
        return np.vstack([z.at(.015,.001),step*weights@z.current.T])[:,:6]
    y=np.empty((1+len(weights),6,3,3))
    for j,v in enumerate(W):
        y[:,:,j,j]=form(v)
        for k in range(j):
            y[:,:,j,k]=y[:,:,k,j]=(form(v+W[k])-y[:,:,j,j]-y[:,:,k,k])/2
    return y


def matrices(data):
    rows=[data['feed']]+[q[key] for q in data['fits'] for key in ('a','b')]
    return np.moveaxis(np.array(rows).reshape(-1,6,3,3,2),-1,0)


def compare(data,rec,steps=(.0000625,.00003125)):
    lower,upper=matrices(data)
    center=(lower+upper)/2
    if not np.all(lower<=upper):
        raise ArithmeticError('reversed interval')
    scale=np.max(abs(center),axis=(1,2,3))
    if not np.all(scale>0):
        raise ArithmeticError('degenerate feedback form')
    def distance(y):
        return np.max(abs(y-center),axis=(1,2,3))/scale
    estimates=[]
    for step in steps:
        y=binned(rec,data,step)
        d=distance(y)
        estimates.append(dict(step=step,feed=float(d[0]),a=float(np.max(d[1::2])),
                              b=float(np.max(d[2::2])),max=float(np.max(d))))
    if not estimates[-1]['max']<.002:
        raise ArithmeticError((data['source'],'feedback mismatch',estimates[-1]))
    return estimates


def run(fast):
    rows=[]
    for path in sorted(OUT.glob('feedback_*_archive_*_d20.json')):
        data=json.loads(path.read_text())
        rec=json.loads((OUT/json.loads((OUT/data['source']).read_text())['source']).read_text())
        steps=(.00003125,) if fast else (.0000625,.00003125)
        for test in compare(data,rec,steps):
            row=dict(input=path.name,**test)
            print(row,flush=True)
            rows.append(row)
    if not rows:
        raise FileNotFoundError('missing feedback matrices')
    if not fast:
        save('feedback_check.csv',rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fast',action='store_true')
    run(parser.parse_args().fast)
