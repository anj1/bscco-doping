"""Choose the retained orbitals by diagonalizing the two-hole density, not by a fit."""
if __name__ == '__main__':
    from bridge_limits import cap_memory
    cap_memory()

from bridge_output import save_json, save_npz
from occupied import pack
from spectral import pencil,as_holes,UNIT
from cluster import correlate
from fragment import reference,log,CACHE,OUT
from scipy.linalg import eigh
import numpy as np
import json,sys

def orbitals(file):
    dst=CACHE/(file.stem+'_natural.npz')
    if dst.exists():
        a=np.load(dst)
        return a['C'],a['occ']
    m=np.load(file)
    h,g,_=as_holes(m['h'],m['V'])
    n=len(h)
    tot=np.zeros((n,n))
    for spin in (0,1):
        A,W,(a,b)=pencil(h,g,spin)
        e,x=eigh(A/UNIT,np.diag(W.astype(float)),subset_by_index=(0,0))
        R=np.zeros_like(tot)
        R[a,b]=x[:,0]
        R[b,a]=(-1)**spin*x[:,0]
        assert abs(np.sum(R*R)-1)<1e-10
        # Each of the singlet and one triplet contributes half its two-hole density.
        tot+=R@R.T
    occ,Q=eigh(tot)
    assert abs(occ.sum()-2)<1e-9
    C=np.load(CACHE/(file.stem.removesuffix('_all')+'.npy'))
    # The packed subspace uses a localized rotation in the last two columns.
    from occupied import localize
    i=int(file.name[0])
    mf,_=reference(i,embedding=2)
    C[:,71:73],_=localize(mf,C[:,71:73])
    C[:,:73]=C[:,:73]@Q
    save_npz(dst,C=C,occ=occ)
    return C,occ

def run(i,n=3,nev=True):
    C,occ=orbitals(pack(i,n=2))
    log('natural occupations',occ[-8:],'discarded',occ[:-n].sum())
    mf,_=reference(i,embedding=2)
    name=f'{i}_natural{n}'
    out=correlate(mf,C,n,nev,name)
    out.update(index=i,n=n,d=float(mf.mol.atom_coords(unit='Angstrom')[-1,2]),occ=occ.tolist(),
               discarded=float(occ[:-n].sum()))
    save_json(OUT/(name+'.json'), out)
    log(i,n,out['J'],out['Jpt'])
    return out

if __name__=='__main__':
    for i in sys.argv[2:]:run(int(i),int(sys.argv[1]))

