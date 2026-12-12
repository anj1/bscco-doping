"""Sensitivity of SC-NEVPT2 to active/core repartition in the triplet.

The orbitals with occupation two can be mixed with the inactive space by
PySCF's default natural-orbital step. Compare with semicanonical inactive
and virtual blocks while preserving the common active projector.
"""
if __name__ == '__main__':
    from bridge_limits import cap_memory
    cap_memory()

import json
import numpy as np
from pyscf import mcscf, mrpt
from bridge_output import save_json, save_npy
from cluster import solvers, casscf
from fragment import reference, cache_key, EV, CACHE, OUT, log


def verify(mf, M, test, spin):
    overlap = mf.get_ovlp()
    S = M[:,70:73]
    def retention(C):
        return float(min(np.linalg.svd(S.T@overlap@C[:,70:73], compute_uv=False)))
    solver, num = solvers(mf.mol,3)[spin]
    ci = mcscf.CASCI(mf, 3, num)
    ci.canonicalization = True
    ci.natorb = False
    ci.fcisolver = solver
    ci.kernel(test)
    if not ci.converged or min(retention(ci.mo_coeff), retention(test)) < 1-1e-9:
        raise ArithmeticError('CASCI changed the active projector')
    # Check the exact interface assumed when skipping recanonicalization.
    A = ci.mo_coeff
    F = A.T@ci.get_fock()@A
    residual = max(np.max(abs(F[k,k]-np.diag(ci.mo_energy[k])))
                   for k in (slice(None,70),slice(73,None)))
    if residual > 1e-8:
        raise ArithmeticError(('inactive or virtual Fock block',residual))
    conventional = mrpt.NEVPT(ci)
    old = conventional.kernel()
    common = mrpt.NEVPT(ci)
    common.canonicalized = True
    value = common.kernel()
    retained = retention(common.mo_coeff)
    if retained < 1-1e-9:
        raise ArithmeticError('partition changed during correction')
    return dict(E=float(ci.e_tot), auto=float(old), kept=float(value),
                auto_projection=retention(conventional.mo_coeff), projection=retained,
                canonical_error=float(residual))


def matrices(mf, i, natural):
    name = cache_key(i,embedding=2)
    if not natural:
        tag = name+'_cas3_1_fixed_ligand'
        return tag, np.load(CACHE/(tag+'.npy'))
    from natural import orbitals
    from occupied import pack
    file = CACHE/(name+'_cas2_1.npy')
    if not file.exists():
        save_npy(file,casscf(mf,mf.mo_coeff,2))
    C, _ = orbitals(pack(i,n=2))
    return f'{i}_natural3', C


def run(i, natural=False):
    mf, sv = reference(i,embedding=2,verbose=3)
    if min(sv)<.7:
        raise ArithmeticError('magnetic projection')
    tag, M = matrices(mf,i,natural)
    inputs = json.loads((OUT/(tag+'.json')).read_text())
    span = np.linalg.svd(mf.mo_coeff[:,mf.mo_occ==1].T@mf.get_ovlp()@M[:,70:73],
                         compute_uv=False)
    if min(span)<.7:
        raise ArithmeticError('common magnetic span')
    data = [verify(mf,M,M,s) for s in (0,1)]
    for k, d in zip('st',data):
        if not natural:
            # Fixed-ligand runs read the very same cached orbital matrix.
            np.testing.assert_allclose(d['E'],inputs[k],atol=1e-9,rtol=0)
            np.testing.assert_allclose(d['auto'],inputs['e'+k],atol=1e-9,rtol=0)
    # Natural orbitals are reconstructed from a fresh two-orbital solve.
    # Compare both corrections on these orbitals, retaining all changes
    # relative to the deposited energies as separate diagnostics.
    J = EV*(data[1]['E']-data[0]['E'])
    default = J+EV*(data[1]['auto']-data[0]['auto'])
    result = dict(index=i, d=inputs['d'], J=J, conventional=default,
                  magnetic=float(min(sv)), span=float(min(span)),
                  Jpt=J+EV*(data[1]['kept']-data[0]['kept']), states=data,
                  change_J=J-inputs['J'],change_default=default-inputs['Jpt'])
    if i == 3:
        # Rotate the active basis but preserve its span, to test the interface.
        rotate = np.eye(3)-2*np.outer([1.,2.,3.],[1.,2.,3.])/14
        U = M.copy()
        U[:,70:73] = M[:,70:73]@rotate
        rotated = [verify(mf,M,U,s) for s in (0,1)]
        for d, trial in zip(data,rotated):
            for key in ('E','kept'):
                np.testing.assert_allclose(d[key],trial[key],atol=2e-9,rtol=0)
        result['rotated'] = rotated
    save_json(OUT/(tag+'_partition.json'),result)
    log(i,'default',result['conventional'],'common',result['Jpt'])


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--natural', action='store_true')
    parser.add_argument('indices', nargs='*', type=int)
    args = parser.parse_args()
    for value in args.indices or (3,1,2,4):
        run(value, args.natural)
