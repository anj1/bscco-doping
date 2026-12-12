"""Tabulate bare Coulomb integrals on the 73-orbital subspace. No orbital frozen."""
if __name__ == '__main__':
    from bridge_limits import cap_memory
    cap_memory()

from bridge_output import save_npz
from fragment import reference,project,CACHE,cache_key,log
from pyscf import ao2mo
import numpy as np
import sys

def localize(mf,Y):
    # Fix a real Cu gauge in the last two columns by polar projection. Retain
    # the entire three-dimensional active span (within-roundoff rotation).
    D,labels,S=project(mf.mol)
    dcols=[i for i,t in enumerate(labels) if 'dx2-y2' in t]
    ocol=[t.strip() for t in labels].index('2 O 2px')
    U,v,V=np.linalg.svd(Y.T@S@D[:,dcols])
    C=Y@U[:,:2]@V
    W=Y@U[:,2:]
    if W.shape[1]==1:
        if (W.T@S@D[:,ocol])[0]<0:W*=-1
    return np.column_stack((W,C)),v

def pack(i,extent=3,n=3,rel=True,basis='def2-svp',apical=False,embedding=2):
    kw=dict(extent=extent,rel=rel,basis=basis,apical=apical,embedding=embedding)
    tag=cache_key(i,**kw)+f'_cas{n}_1'
    file=CACHE/(tag+'_all.npz')
    if file.exists():return file
    mfile=CACHE/(tag+'.npy')
    if not mfile.exists():raise FileNotFoundError(mfile)
    mf,sv=reference(i,**kw)
    M=np.load(mfile)
    norb=(mf.mol.nelectron+2)//2
    C=M[:,:norb].copy()
    Y,weights=localize(mf,C[:,-n:])
    C[:,-n:]=Y
    error=abs(C.T@mf.get_ovlp()@C-np.eye(norb)).max()
    assert error<1e-9
    h=C.T@mf.get_hcore()@C
    V=ao2mo.kernel(mf.mol,C)
    assert abs(V-V.T).max()<1e-9
    core=mf.energy_nuc()
    # Cu, ligand and core tags for dominance checks in the charged sectors.
    D,labels,S=project(mf.mol)
    ref=D.T@S@C
    save_npz(file,h=h,V=V,core=core,ref=ref,labels=labels,ortho=error,weights=weights)
    log('wrote',file,weights,error)
    return file

if __name__=='__main__':
    for i in sys.argv[1:]:pack(int(i))

