"""Complete the missing occupied weight in a projected superconducting tip.

One route uses the three-quasiparticle part of a local projection. Another
uses the archived Cu plaquette spectral matrix as an independent envelope.
Neither changes the coherent anomalous propagator or fits a conductance.
"""
if __name__=='__main__':
    from bridge_limits import cap_memory
    cap_memory()

import argparse
from copy import copy
from pathlib import Path
import numpy as np
from scipy.fft import rfft, irfft, next_fast_len
from scipy.optimize import brentq

from aperture import Sample, Tip, square, apertures, evaluate, summarize
from response_model import P, archive, drive_by_name, save
from wannier import surface


def missing(p):
    return (1-p)**2/(2*(1+p))


def cube(measures):
    """Gram density of the three-creation component at removal.

    For one spin, the two identical-spin excitations give the determinant
    u*u v*v - u*v v*u. The other spin supplies the final v*v.
    """
    m=len(measures[0])
    n=next_fast_len(3*m-2,real=True)
    a,b,c=rfft(np.asarray(measures),n)
    return irfft((a*b-c*c)*b,n)[:3*m-2]


def normalized_plaquette(local,edge,diagonal):
    """Whiten the integrated spectral matrix and average all four origins."""
    channels=np.stack([local+2*edge+diagonal,local-diagonal,local-2*edge+diagonal])
    if np.any(channels.min(axis=1)<-1.e-12*np.max(channels,axis=1)):
        raise ArithmeticError('nonpositive plaquette measure')
    # Roundoff at empty bins only.
    channels=np.maximum(channels,0)
    norm=channels.sum(axis=1)
    if np.min(norm)<=0:
        raise ArithmeticError('degenerate integrated norm')
    a,b,c=channels/norm[:,None]
    spectra={(0,0):(a+2*b+c)/4,(1,0):(a-c)/8,(1,1):(a-2*b+c)/16}
    np.testing.assert_allclose([v.sum() for v in spectra.values()],[1,0,0],atol=2e-12)
    return spectra


def archived(step):
    """Normal Cu structure at 2.44 A and the prescribed density of the tip."""
    db=archive()
    mix=db.spatial(np.array([2.44]),'piecewise')
    def residual(v):
        return db.occupation(mix,np.array([v]),1.38)[0].sum()-(5-.17)
    mu=brentq(residual,-.39,.39)
    values=[]
    for i in range(1,5):
        data=np.loadtxt(Path('inputs')/f'Apical{i}.gc1')
        np.testing.assert_array_equal(data[:,0],db.w)
        values.append(-data[:,2::2].T/np.pi)
    density=np.einsum('k,ksn->sn',mix[0],values)
    axis=np.arange(0,mu-db.w[0],step)
    bins=np.array([np.interp(mu-axis,db.w,q) for q in density])
    bins[:,0]*=.5
    return normalized_plaquette(*bins)


def supplement(tip,route):
    if route in ('local','plaquette'):
        values=[cube(tip.measures[pair]) for pair in [(0,0),(1,0),(1,1)]]
        p=tip.z/(2-tip.z)
        np.testing.assert_allclose(values[0].sum(),(1+p)*(1-p)**2/8,rtol=1e-8)
        spectra=normalized_plaquette(*values)
        if route=='local':
            # Orthogonal spectator labels at each site instead.
            spectra={(0,0):values[0]/values[0].sum()}
    elif route=='archive':
        spectra=archived(tip.step)
    else:
        raise ValueError(route)
    return spectra


def dressed(tip,spectra):
    """Add an orthogonal branch on the occupied side only."""
    t=copy(tip)
    t.table=tip.table.copy()
    p=t.z/(2-t.z)
    ratio=missing(p)/t.z
    for key,v in spectra.items():
        full,empty,K=t.table[key]
        # Only |bias| <= 0.75 eV is used. Above 1.8 eV the positive
        # excitation energies cannot contribute to this truncated trace.
        t.table[key]=(full+ratio*rfft(v[:t.size],t.N),empty,K)
    return t


def study(model,ps=P,n=160,nt=640,step=.000125,extended=False):
    areas=apertures()
    tip=Tip(model.J,nt,step,{'all':square(5)})
    tips={'coherent':tip}
    weights={'coherent':dict(missing=0.)}
    for label in ('local','plaquette','archive'):
        extra=supplement(tip,label)
        tips[label]=dressed(tip,extra)
        weights[label]=dict(missing=missing(.17),**{f'below{v}':missing(.17)*float(
          extra[0,0][:round(v/1000/step)+1].sum()) for v in (25,100,350,700)})
    for p in ps:
        s=Sample(model,p,n)
        for iz,kind in ([(59,'integer'),(65,'integer'),(71,'integer'),(65,'half')]
                        if extended else [(65,'integer')]):
            areas=apertures(kind=='half')
            for label,t in tips.items():
                probes=evaluate(s,t,surface(iz,kind),areas)
                for name,z in probes.items():
                    header=dict(nt=nt,route=label,area=name,stencil=kind,iz=iz,**weights[label])
                    yield from summarize(s,z,header)
        print(model.name,p,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('models',nargs='*',default=['cas2Jpt','ligand3','natural3_common'])
    parser.add_argument('--extended',action='store_true')
    cmd=parser.parse_args()
    for name in cmd.models:
        rows=list(study(drive_by_name(name),extended=cmd.extended))
        save(f'removal_{name}'+('_extended' if cmd.extended else '')+'.csv',rows)
