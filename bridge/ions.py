"""Short-range correction for near cations from isolated ionic radial HF orbitals."""
if __name__ == '__main__':
    from bridge_limits import cap_memory
    cap_memory()

from functools import lru_cache
import numpy as np
from pyscf import gto,scf
from pyscf.scf import atom_hf,jk
from geometry import ION

CONFIG={'Cu':('ano@6s5p4d',[6,12,9,0]),'Ca':('ano@5s4p',[6,12,0,0]),
        'Sr':('ano@6s5p3d',[8,18,10,0]),'Bi':('ano@8s6p5d3f',[12,24,30,14])}

@lru_cache(None)
def ion(element,rel=True):
    basis,cfg=CONFIG[element]
    m=gto.M(atom=[(element,(0,0,0))],basis=basis,charge=ION[element],spin=int(element=='Cu'),verbose=0)
    a=atom_hf.AtomSphAverageRHF(m)
    a.atomic_configuration={gto.charge(element):cfg}
    if rel:a=a.sfx2c1e()
    a.init_guess='1e'
    a.conv_tol=1e-10
    a.kernel()
    assert a.converged
    occ=a.mo_occ>0
    assert abs(a.mo_occ.sum()-m.nelectron)<1.e-8 and (a.mo_energy[occ]<0).all()
    coeff=a.mo_coeff[:,occ]
    block=(coeff*(-a.mo_occ[occ]*a.mo_energy[occ]))@coeff.T
    return m,block,a.make_rdm1()

def neighbours(m,xyz,q):
    d=np.min(np.linalg.norm(m.atom_coords(unit='Angstrom')[:,None]-xyz,axis=2),axis=0)
    for r,t,dist in zip(xyz,q,d):
        if t<0 or dist>=3.:continue
        label='Bi' if t==3 else 'Cu' if abs(r[2])<.1 else 'Ca' if r[2]<0 else 'Sr'
        assert ION[label]==t
        yield label,r

def pauli(m,xyz,q,rel=True,full=False):
    # Nonlocal frozen-ion exclusion. Optionally include penetration and frozen exchange.
    mat=np.zeros((m.nao,m.nao))
    for s,r in neighbours(m,xyz,q):
        ref,proj,D=ion(s,rel)
        n=ref.set_geom_([(s,r)],inplace=False,unit='Angstrom')
        ov=gto.intor_cross('int1e_ovlp',m,n)
        mat+=ov@proj@ov.T
        if full:
            with m.with_rinv_origin(n.atom_coords()[0]):
                mat-=n.nelectron*m.intor_symmetric('int1e_rinv')
            mat+=jk.get_jk((m,m,n,n),D,'ijkl,lk->ij',hermi=1,aosym='s4')
            mat-=.5*jk.get_jk((m,n,n,m),D,'ijkl,jk->il',hermi=1)
    return mat

if __name__=='__main__':
    for a in CONFIG:
        m,r,d=ion(a)
        print(a,m.nelectron,np.trace(r@m.intor_symmetric('int1e_ovlp')))

