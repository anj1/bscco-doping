"""Obtain simultaneous two-hole spin, separation and reduction certificates."""
if __name__ == '__main__':
    from bridge_limits import cap_memory
    cap_memory()

from bridge_output import save_json
from occupied import pack
from spectral import as_holes,pair_bound,UNIT,BITS
from fragment import EV,OUT,log
import numpy as np
from fractions import Fraction as F
import hashlib,json,sys,math

EV_EXACT=F(str(EV))

def floor_units(q,scale=10**12):
    return int(q*scale//1)

def weight_lower(data,s):
    # Squared overlap in the exact dyadic pencil, by the ground gap.
    w=F(data[s+'_trial_num'],data[s+'_trial_den'])
    if data[s+'_size']==1:return w
    eps=F(data[s+'_hi']-data[s+'_lo'],data[s+'_gap'])
    k=math.isqrt(floor_units(eps,10**24))+1
    return max(F(0),w-F(k,10**12))

def summarize(raw,n,err):
    # Up to err units per input Coulomb or one-electron coefficient.
    # A two-hole matrix element changes by <= 2(1+3n)err on the 2n
    # one-particle row support (counting each n once), plus n^2 err.
    e=err*(2*n+7*n*n)
    low=raw['Jlo']-2*e
    high=raw['Jhi']+2*e
    # Separation from the larger ground energy to the rest of the spectrum.
    g=min(raw[t+'_hi']+raw[t+'_gap'] for t in 'st' if t+'_gap' in raw)
    g-=max(raw['s_hi'],raw['t_hi'])+2*e
    if g<=0:raise ArithmeticError('No separated spin space')
    return dict(size=n,unit=UNIT,error_units=err,Jlo=low,Jhi=high,gap_beyond=g,
                low_eV=floor_units(EV_EXACT*low/UNIT)/1e12,high_eV=-floor_units(-EV_EXACT*high/UNIT)/1e12,
                weight_s=float(weight_lower(raw,'s')),weight_t=float(weight_lower(raw,'t')),
                gap_eV=float(EV_EXACT*g/UNIT),dyadic=raw)

def fingerprint(arr):
    return hashlib.sha256(np.ascontiguousarray(arr,dtype='<i8').tobytes()).hexdigest()

def certify(file,nact,full=True,save=True):
    a=np.load(file)
    h,g,off=as_holes(a['h'],a['V'])
    assert len(h)==73 and off<2.**-36
    # Use the next power of two strictly above the observed spread and a
    # minimum width of 2^-41. This is a sensitivity box, not a theorem
    # about the ab initio integral software.
    err=max(32,2**max(0,math.frexp(off*UNIT)[1]))
    assert off<err/UNIT
    label=file.stem.removesuffix('_all')
    nom=json.loads((OUT/(label+'.json')).read_text())
    info=dict(label=label,bits=BITS,h_hash=fingerprint(h),g_hash=fingerprint(g),
              ortho_error=float(a['ortho']),rounding=float(off),weights=a['weights'].tolist(),sizes=[])
    for n in [nact,11]+([73] if full else []):
        s=slice(len(h)-n,len(h))
        raw=pair_bound(h[s,s],g[s,s,s,s],True)
        # In a subspace of n orbitals the core contraction still covers 73.
        # Bound the same uncertainty on the original all-electron integrals.
        # n(2+6*73)+n^2 <= 73(2+6*73)+73^2, so use the common 73 bound.
        out=summarize(raw,73,err)
        out['size']=n
        if n==nact:
            assert out['low_eV']-1e-9<nom['J']<out['high_eV']+1e-9
        info['sizes'].append(out)
        log(label,n,out['low_eV'],out['high_eV'],out['weight_s'],out['weight_t'],out['gap_eV'])
    if full and save:
        save_json(OUT/(label+'_proof.json'), info)
    return info

if __name__=='__main__':
    for arg in sys.argv[1:]:
        v=json.loads(arg)
        certify(pack(**v),v.get('n',3))

