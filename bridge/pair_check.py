"""Independent replay of all six-site, three-height anomalous response matrices.

Use explicit real-space orbital phases and a Laplace integral for the energy
denominator. Compare against the unbinned intervals and the production FFT.
"""
if __name__=='__main__':
    from bridge_limits import cap_memory
    cap_memory()

import argparse
from functools import lru_cache
import json
from math import ceil,log2
import numpy as np

from aperture import Sample, Tip, evaluate, apertures
from response_model import OUT, ProjectedCell, drive_by_name, save
from wannier import surface


def unit_stencils(heights):
    grids,values=zip(*(surface(h) for h in heights))
    for grid in grids[1:]:
        np.testing.assert_array_equal(grids[0],grid)
    return grids[0],np.stack([v/np.linalg.norm(v) for v in values])


def fft_response(sample,tip,heights):
    """Polarization extracts every cross term from the existing FFT solver."""
    cross={'cross':apertures()['cross']}
    coords,W=unit_stencils(heights)
    def form(v):
        return evaluate(sample,tip,(coords,v),cross)['cross'].j[:sample.L//2+1]
    result=np.empty((sample.L//2+1,len(W),len(W)))
    for h,w in enumerate(W):
        result[:,h,h]=form(w)
        for k in range(h):
            result[:,h,k]=result[:,k,h]=(form(w+W[k])-result[:,h,h]-result[:,k,k])/2
    return result


def centered_sample(record):
    """Use the saved electrode center with the original floating BdG solver."""
    L,n=record['L'],record['n']
    cell=ProjectedCell(n,L,record['h'])
    index=np.minimum(np.arange(L),L-np.arange(L))
    p=np.array(record['charges_before_centering'],float)[index]
    p+=float(record['p'])-p.mean()
    mu,chi,gap=np.array(record['center']).reshape(3,-1)[:,index]
    alpha=1.5*float(record['J'])*(1+float(record['dJ'])*cell.x)/(1+p)**2
    blocks=[]
    def collect(E,u,v,f):
        assert np.all(E[:,L:]>0)
        blocks.append((E[:,L:],u[:,:,L:],v[:,:,L:]))
    cell.collect=collect
    density,bond,anomalous=cell.observe(p,chi,gap,-mu,alpha,0,1,final=True)[:3]
    np.testing.assert_allclose([density,bond,4*alpha*anomalous],[p,chi,gap],atol=1e-12,rtol=0)
    E,U,V=(np.concatenate(a) for a in zip(*blocks))
    # Reconstruct angles independently of phase_tables. Each eigenmode
    # carries a sum over all folded momenta, before translating the contact.
    b=np.arange(len(E))%(n*n//L)
    shift=2*np.pi*np.arange(L)/L
    X=2*np.pi*((b//n)+.5)[:,None]/n+shift
    Y=2*np.pi*((b%n)+.75)[:,None]/n+shift
    np.testing.assert_allclose((np.cos(X)-np.cos(Y))/2,cell.f,atol=1e-14)
    return E,U,V,X,Y


@lru_cache(maxsize=6)
def tip_transforms(n,mu,chi,gap,J,order,panels):
    """Compute the two independent cross-tip Fourier coefficients in time."""
    from bilayer import band
    axis=2*np.pi*np.arange(n)/n
    x,y=axis[:,None]+np.pi/n,axis[None,:]+1.5*np.pi/n
    band_energy,f=band(x,y)
    p=.17
    z=2*p/(1+p)
    xi=z*band_energy-3*J*chi*(np.cos(x)+np.cos(y))/(1+p)**2-mu
    energy=np.hypot(xi,gap*f)
    E=energy.ravel()
    weights=np.stack([((gap*f/energy)*(np.cos(k*x)-np.cos(k*y))/2).ravel()
                      for k in (1,2)])/E.size
    if order==0:
        return E,weights
    # Integral_0^infty exp(-t(E_s + E_t)) dt, on successive dyadic panels.
    nodes,quad=np.polynomial.legendre.leggauss(order)
    bounds=np.r_[0.,2.**np.arange(panels+1)]
    dt=np.diff(bounds)[:,None]/2
    times=(bounds[:-1,None]+dt*(1+nodes)).ravel()
    w=(dt*quad).ravel()
    out=np.empty((2,len(times)))
    for j in range(0,len(times),8):
        sl=slice(j,j+8)
        out[:,sl]=weights@np.exp(-E[:,None]*times[sl])*w[sl]
    return times,out


def pair_kernels(record,E,order):
    d=record['tip']
    panels=max(1,ceil(log2(48/float(E.min()))))
    times,weights=tip_transforms(d['n'],d['mu'],d['chi'],d['gap'],float(record['J']),order,panels)
    if order==0 and times.size*E.size>50_000_000:
        raise ValueError('direct summation is only for small test cases')
    values=np.empty((2,E.size))
    for j in range(0,E.size,256):
        sl=slice(j,j+256)
        u=E.ravel()[sl]
        if order:
            values[:,sl]=weights@np.exp(-times[:,None]*u)
        else:
            values[:,sl]=weights@(1/(times[:,None]+u))
    return values


def explicit_response(record,heights,order=16):
    """Sum over all 25 ordered tip pairs without projecting the sample phases."""
    E,U,V,X,Y=centered_sample(record)
    L=record['L']
    K=pair_kernels(record,E,order)
    coords,W=unit_stencils(heights)
    # Use the full signed stencil. No grouping into symmetry sectors.
    form=np.zeros((len(W),*X.shape))
    for (a,b),v in zip(coords,W.T):
        form+=v[:,None,None]*np.cos(a*X+b*Y)
    tip=[(0,0),(1,0),(-1,0),(0,1),(0,-1)]
    origins=np.array([np.exp(1j*(x*X+y*Y)) for x,y in tip])
    result=[]
    for i in range(L//2+1):
        phase=np.exp(2j*np.pi*np.arange(L)*i/L)/np.sqrt(L)
        def project(rows):
            return np.einsum('hbl,abl,l,blp->ahbp',form,origins,phase,rows,
                             optimize=True).reshape(len(tip),len(W),-1)
        u,v=project(U),project(V)
        J=np.zeros((len(W),len(W)))
        for a,(x,y) in enumerate(tip):
            for b,(s,t) in enumerate(tip):
                dx,dy=abs(x-s),abs(y-t)
                if dx==dy:
                    continue
                kernel=K[max(dx,dy)-1]*(1 if dx>dy else -1)
                J+=((u[a]*kernel)@v[b].conj().T).real
        result.append((J+J.T)*(.17/1.17)/len(E))
    return np.asarray(result)


def check_unbinned(data,rec,order=16):
    """Validate the proposed matrix before any replacement on disk.

    This is a separate floating-point regression check. It contributes
    no premises to the interval proof and does not move the endpoints.
    """
    h=data['heights']
    reference=explicit_response(rec,h,order)
    lo,hi=np.moveaxis(np.array(data['pair']).reshape(*reference.shape,2),-1,0)
    if not np.all((lo<=reference)&(reference<=hi)):
        raise ArithmeticError((data['source'],'unbinned check outside interval',
                               np.max(np.maximum(lo-reference,reference-hi))))
    return lo,hi,reference


def check(path,fast=False):
    data=json.loads(path.read_text())
    rec=json.loads((OUT/data['source']).read_text())
    h=data['heights']
    lo,hi,reference=check_unbinned(data,rec)
    row=dict(input=path.name,entries=reference.size,
             zero_intervals=int(np.sum((lo<=0)&(0<=hi))),
             min_abs=float(np.min(abs(reference))),min_margin=np.min(np.minimum(reference-lo,hi-reference)),
             max_distance=np.max(abs(reference-(lo+hi)/2)))
    if row['zero_intervals']:
        raise ArithmeticError('unexpected vanishing cross-contact pair entry')
    if not fast:
        model=drive_by_name(rec['model'])
        sample=Sample(model,float(rec['p']),rec['n'],rec['L'],rec['h'],rec['mode'])
        for tag,step in [('125',.000125),('62_5',.0000625)]:
            tip=Tip(model.J,rec['tip']['n'],step,{'cross':apertures()['cross']})
            value=fft_response(sample,tip,h)
            row['fft_max_relative_'+tag]=np.max(abs(value/reference-1))
            row['fft_max_absolute_'+tag]=np.max(abs(value-reference))
            np.testing.assert_allclose(value,reference,rtol=1e-5,atol=0)
    return row


def run(fast=False):
    paths=sorted(OUT.glob('dressed_*_archive_*_d20.json'))
    if not paths:
        raise FileNotFoundError('missing dressed matrix intervals')
    rows=[]
    for path in paths:
        row=check(path,fast)
        print(row,flush=True)
        rows.append(row)
    if not fast:
        save('pair_check.csv',rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fast',action='store_true',help='only check unbinned response')
    run(parser.parse_args().fast)
