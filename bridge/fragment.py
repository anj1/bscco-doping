"""All-electron quantum region with a formal-charge environment, ROHF reference."""
if __name__ == '__main__':
    from bridge_limits import cap_memory
    cap_memory()

from bridge_output import save_npz, save_npy
from geometry import environment
from pathlib import Path
from functools import lru_cache
from time import perf_counter
import numpy as np
from pyscf import gto,scf,qmmm,lib,mcscf,ao2mo,fci
from pyscf.data.nist import HARTREE2EV as EV

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
CACHE=Path('/tmp/bifragment')
CACHE.mkdir(exist_ok=True)
t0=perf_counter()
def log(*args):
    print(round(perf_counter()-t0,2),*args,flush=True)

def build(i,extent=3,basis='def2-svp',rel=True,apical=False,df=False,embedding=1,verbose=3):
    a,xyz,q=environment(i,extent)
    if apical:
        # Counterfactual for the two quantum apical ligands only.
        b,xyz,q=environment(3,extent)
        a=b[:-2]+a[-2:]
    m=gto.M(atom=a,basis=basis,charge=-14,spin=2,max_memory=5000,verbose=verbose)
    mf=scf.ROHF(m)
    if rel:mf=mf.sfx2c1e()
    mf=qmmm.mm_charge(mf,xyz,q,unit='Angstrom')
    if df:mf=mf.density_fit(auxbasis='def2-universal-jkfit')
    h=mf.get_hcore(m)
    if embedding:
        from ions import pauli
        file=CACHE/(f"field_{i}_{extent}_{basis}_{int(rel)}_{int(apical)}_{embedding}.npy")
        if file.exists():
            h+=np.load(file)
        else:
            value=pauli(m,xyz,q,rel,full=(embedding==2))
            save_npy(file,value)
            h+=value
    mf.get_hcore=lambda mol=None:h
    mf.energy_nuc=lru_cache(2)(mf.energy_nuc)
    mf.conv_tol=1e-10
    mf.max_cycle=38
    mf.level_shift=.35
    return mf

def project(m):
    # Occupied Cu2+ (3d9), O2- (2p6) initial orbitals with one dx2-y2 spin per Cu.
    small=gto.M(atom=m.atom,basis='minao',charge=-14,spin=2,verbose=0)
    S=m.intor_symmetric('int1e_ovlp')
    labels=small.ao_labels()
    C=gto.intor_cross('int1e_ovlp',m,small)
    return np.linalg.solve(S,C),labels,S

def guess(m):
    C,labels,S=project(m)
    def density(include):
        A=C[:,[j for j,l in enumerate(labels) if 'Cu 4s' not in l and (include or 'dx2-y2' not in l)]]
        return A@np.linalg.solve(A.T@S@A,A.T)
    D=np.array([density(True),density(False)])
    np.testing.assert_allclose(np.einsum('sij,ji->s',D,S),[73,71])
    return D

def cache_key(index,extent=3,basis='def2-svp',rel=True,apical=False,df=False,embedding=1,**kw):
    return f"{index}_{extent}_{basis}_{int(rel)}_{int(apical)}_{int(df)}_{embedding}"

def reference(index,**kw):
    mf=build(index,**kw)
    m=mf.mol
    log('cluster',index,kw,m.nao,m.nelectron)
    file=CACHE/(cache_key(index,**kw)+'.npz')
    if file.exists():
        with np.load(file) as a:
            assert np.max(abs(m.atom_coords()-a['xyz']))<1e-9
            mf.mo_coeff,mf.mo_occ,mf.mo_energy,mf.e_tot=a['C'],a['occ'],a['eps'],float(a['E'])
            mf.converged=True
    else:
        # Avoid repeated evaluation of the external-field operator in SCF iterations.
        mf.get_hcore(m)
        log('hcore')
        mf.kernel(dm0=guess(m))
        if not mf.converged:
            mf=mf.newton()
            mf.kernel()
        assert mf.converged
        save_npz(file,C=mf.mo_coeff,occ=mf.mo_occ,eps=mf.mo_energy,E=mf.e_tot,xyz=m.atom_coords())
    assert np.sum(mf.mo_occ==1)==2
    D,labels,S=project(m)
    cols=[j for j,l in enumerate(labels) if 'dx2-y2' in l]
    X=mf.mo_coeff[:,mf.mo_occ==1]
    sv=np.linalg.svd(D[:,cols].T@S@X,compute_uv=False)
    log('energy',mf.e_tot,'Cu 3d overlap',sv)
    return mf,sv

def active(mf,ligands):
    D,labels,S=project(mf.mol)
    O=mf.mo_coeff[:,mf.mo_occ==2]
    X=mf.mo_coeff[:,mf.mo_occ==1]
    if ligands:
        axis={2:'x',3:'y',4:'y',5:'y',6:'y',7:'x',8:'x',9:'z',10:'z'}
        cols=[[l.strip() for l in labels].index(f'{i} O 2p{axis[i]}') for i in ligands]
        A,weight,_=np.linalg.svd(O.T@S@D[:,cols],full_matrices=False)
        Oact=O@A
        X=np.column_stack([Oact,X])
        log('ligand',ligands,'overlap',np.round(weight,4))
    return X

def integrals(mf,X):
    # Project the *bare* Coulomb operator, integrate out the fixed doubly occupied core.
    # Evaluation of the mean Coulomb and exchange contractions uses the requested SCF backend.
    M=mf.mo_coeff[:,mf.mo_occ>0]
    P=M@M.T-X@X.T
    h=mf.get_hcore(mf.mol)
    j,k=mf.get_jk(mf.mol,P,hermi=1)
    f=h+2*j-k
    c=mf.energy_nuc()+np.sum((f+h)*P)
    h=X.T@f@X
    # Direct four-index transformation without density fitting.
    eri=ao2mo.kernel(mf.mol,X,compact=False).reshape((X.shape[1],)*4)
    return c,(h+h.T)/2,eri

def split(h,g):
    n=len(h)
    sing=fci.direct_spin0.kernel(h,g,n,(n-1,n-1),tol=1e-13)[0]
    trip=fci.direct_spin1.kernel(h,g,n,(n,n-2),tol=1e-13)[0]
    return sing,trip,(trip-sing)*EV

if __name__=='__main__':
    import sys
    mf,sv=reference(int(sys.argv[1]),verbose=4,extent=int(sys.argv[2]),df='df' in sys.argv,embedding=int(sys.argv[3]))
    for v in ([],[2],list(range(2,9))):
        c,h,g=integrals(mf,active(mf,v))
        s,t,J=split(h,g)
        log('CAS',len(h),'J',J,'triplet E mismatch',c+t-mf.e_tot)
