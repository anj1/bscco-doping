"""Common electronic Hamiltonian for a singlet and triplet, with separate dynamical corrections."""
if __name__ == '__main__':
    from bridge_limits import cap_memory
    cap_memory()

from bridge_output import save_json, save_npz, save_npy
import numpy as np
from pyscf import mcscf,ao2mo,fci,mrpt
from fragment import log,reference,active,EV,CACHE,OUT,cache_key
from pathlib import Path
import json,sys

def solvers(mol,n):
    sing=fci.direct_spin0.FCI(mol)
    trip=fci.direct_spin1.FCI(mol)
    sing.spin=0
    trip.spin=2
    sing.conv_tol=trip.conv_tol=1e-13
    return [(s,(n-1+k,n-1-k)) for k,s in enumerate((sing,trip))]

def rotate(mf,lig):
    n=len(lig)+2
    X=active(mf,lig)
    M=mf.mo_coeff
    if not lig:return M
    O=M[:,mf.mo_occ==2]
    V=M[:,mf.mo_occ==0]
    U,_,_=np.linalg.svd(O.T@mf.get_ovlp()@X[:,:-2])
    return np.column_stack((O@U[:,len(lig):],X,V))

def casscf(mf,mo,n,fixed_ligand=False):
    # One singlet and the fully polarized two-hole triplet carry equal weight.
    mc=mcscf.CASSCF(mf,n,(n-1,n-1))
    mc=mcscf.state_average_mix_(mc,[v[0] for v in solvers(mf.mol,n)],[.5,.5])
    if fixed_ligand:
        # Exclude rotations of the first active orbital. The shared O 2px
        # remains in the configuration space of both spin sectors.
        mc.frozen=[mc.ncore]
    mc.conv_tol=1e-9
    mc.conv_tol_grad=2e-5
    mc.max_cycle_macro=90
    mc.kernel(mo)
    log('SA-CASSCF',n,mc.converged,'exchange',(mc.e_states[1]-mc.e_states[0])*EV)
    if not mc.converged:
        raise ArithmeticError('state-averaged orbital optimization did not converge')
    return mc.mo_coeff

def correlate(mf,M,n,nev,name):
    sol=solvers(mf.mol,n)
    data=dict(s=0.,t=0.,es=0.,et=0.)
    for i,(solver,num) in enumerate(sol):
        # Recanonicalize closed and virtual orbitals using the respective density.
        ci=mcscf.CASCI(mf,n,num)
        ci.fcisolver=solver
        ci.kernel(M)
        assert ci.converged
        if i==0:
            # Keep the same active-orbital basis for both spin sectors.
            h,c=ci.get_h1eff(M)
            g=ao2mo.restore(1,ci.get_h2eff(M),n)
            save_npz(OUT/(name+'.npz'),h=h,g=g,core=c)
        data['st'[i]]=float(ci.e_tot)
        if nev:
            correction=mrpt.NEVPT(ci).kernel()
            data['e'+'st'[i]]=float(correction)
            log('NEVPT2',i,correction)
    data['J']=(data['t']-data['s'])*EV
    data['Jpt']=data['J']+(data['et']-data['es'])*EV if nev else None
    return data

def run(index,extent=3,basis='def2-svp',rel=True,apical=False,df=False,embedding=1,
        n=2,opt=True,nev=True,verbose=3,fixed_ligand=False):
    if fixed_ligand and (n != 3 or not opt):
        raise ValueError('a fixed shared ligand requires a three-orbital optimization')
    kw=dict(extent=extent,basis=basis,rel=rel,apical=apical,df=df,embedding=embedding)
    tag=cache_key(index,**kw)
    name=f'{tag}_cas{n}_{int(opt)}'
    if fixed_ligand:
        name+='_fixed_ligand'
    cache=CACHE/(name+'.npy')
    mf,sv=reference(index,**kw,verbose=verbose)
    if min(sv)<.7:raise ArithmeticError('wrong orbital sector')
    if opt and cache.exists():
        M=np.load(cache)
    else:
        M=rotate(mf,list(range(2,n)))
        if opt:
            M=casscf(mf,M,n,fixed_ligand)
            save_npy(cache,M)
    X=M[:,73-n:73]
    U=mf.mo_coeff[:,mf.mo_occ==1].T@mf.get_ovlp()@X
    span=np.linalg.svd(U,compute_uv=False)
    log('span',span)
    if span.min() <= .7:
        raise ArithmeticError('lost a magnetic orbital')
    if fixed_ligand:
        ligand=active(mf,[2])[:,0]
        retained=np.linalg.norm(ligand@mf.get_ovlp()@X)
        log('shared oxygen projection',retained)
        np.testing.assert_allclose(retained,1,rtol=0,atol=1e-9)
    row=correlate(mf,M,n,nev,name)
    if fixed_ligand:
        row.update(fixed_ligand=True,ligand_projection=float(retained))
    d=mf.mol.atom_coords(unit='Angstrom')[-1,2]
    row.update(name=name,index=index,n=n,opt=opt,d=d,overlap=sv.min(),span=span.min(),**kw)
    save_json(OUT/(name+'.json'), row)
    log(name,row['J'],row['Jpt'])
    return row

if __name__=='__main__':
    run(**json.loads(sys.argv[1]))

