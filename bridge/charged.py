"""Electron removal on the very same 144-electron cluster. No fitted charging terms."""
if __name__ == '__main__':
    from bridge_limits import cap_memory
    cap_memory()

from bridge_output import save_json, save_npz
from spectral import as_holes,levels,bandlow,UNIT
from determinants import two_body,annihilate
from occupied import pack
from fragment import OUT,EV,log
from response_model import save
from pyscf import ao2mo
import numpy as np
import sys,json

def ligand(data,n):
    """Project the two d-symmetry ligand combinations and then more p-sigma orbitals.
    Gauge in each combination is fixed by reflection (px and py reverse their lobes).
    """
    ref=data['ref']
    labels=[l.strip() for l in data['labels']]
    axes='xyyyyxxzz'
    O=ref[[labels.index(f'{i} O 2p{a}') for i,a in enumerate(axes,2)]].T
    L=np.array([[1,1,-1,0,0,-1,0,0,0],[-1,0,0,1,-1,0,1,0,0]],float).T
    # Left octahedral half: right - left for px, bottom - top for py.
    # The right partner is its mirror image under x -> -x.
    assert n in (4,5,9,11)
    vectors=[np.eye(O.shape[0])[:,-2:]]
    def add(Y):
        V=np.column_stack(vectors)
        U,s,_=np.linalg.svd(Y-V@(V.T@Y),full_matrices=False)
        vectors.append(U[:,s>1e-7])
    add(O@L)
    if n>=5:add(O[:,:1])
    if n>=9:add(O[:,:7])
    if n>=11:add(O[:,7:])
    C=np.column_stack(vectors)
    np.testing.assert_allclose(C.T@C,np.eye(n),atol=2e-12)
    return C

def small(file,n):
    a=np.load(file)
    H,G,off=as_holes(a['h'],a['V'])
    C=ligand(a,n)
    h=C.T@(H/UNIT)@C
    # The full bare interaction is rotated after normal ordering against
    # the fully occupied determinant. Drop virtual orbitals only now.
    g=ao2mo.incore.full(G/UNIT,C,compact=False).reshape((n,)*4)
    q=ao2mo.restore(4,g,n)
    def canon(M):
        r=np.rint((M+M.T)/2*UNIT).astype(np.int64)
        assert max(abs(M-(r/UNIT)).ravel())<1e-11
        return r
    x,y=np.indices((n,n))
    j=np.maximum(x,y);indx=j*(j+1)//2+np.minimum(x,y)
    return canon(h),canon(q)[indx[:,:,None,None],indx[None,None,:,:]]

def sector(h,g,a,b,k):
    H=two_body(h,g,a,b)
    e,U=levels(H,k)
    return np.array(e),U

def analyze(file,n,write=True):
    h,g=small(file,n)
    name=file.stem.removesuffix('_all')
    tag=name+f'_holes{n}'
    if write:save_npz(OUT/(tag+'.npz'),h=h,g=g)
    return solve(h,g,name,write)

def midpoint(z):
    return (z[0]+z[1])*(EV/(2*UNIT))

def solve(h,g,name,write=False):
    n=len(h)
    tag=name+f'_holes{n}'
    e0,U=sector(h,g,1,1,3)
    et,_=sector(h,g,2,0,1)
    e3,T=sector(h,g,2,1,3)
    e3q,_=sector(h,g,3,0,1)
    e4,V=sector(h,g,2,2,2)
    e4t,_=sector(h,g,3,1,1)
    # Energy identity for the projected bond:
    # E_S=const-J, E_T=const, E3±=const+mu±t, E4=const+2mu+V.
    J=et[0]-e0[0,::-1]
    Vc=e4[0]+et[0]-e3[0,::-1]-e3[1,::-1]
    Vs=e4[0]+e0[0]-e3[0,::-1]-e3[1,::-1]
    hop=e3[1]-e3[0,::-1]
    paircost=e4[0]+e0[0]-2*e3[0,::-1]
    bundle=dict(e0=e0,et=et,e3=e3,e3q=e3q,e4=e4,e4t=e4t,
                J=J,V=Vc,VminusJ=Vs,twot=hop,cost=paircost)
    if write:
        save_json(OUT/(tag+'.json'), {k:v.tolist() for k,v in bundle.items()})
    # The following are independent tests of the projected state counting.
    spin2=et[0,0]-e0[0,1]
    triplet=et[0,1]<e0[2,0] and e0[1,0]<=et[0,1] and et[0,0]<=e0[1,1]
    spin3=e3q[0,0]-e3[1,1]
    spin4=e4t[0,0]-e4[0,1]
    plateau=min(e0[2,0]-et[0,1],e3[2,0]-e3[1,1],e4[1,0]-e4[0,1])
    # Removal residues in the two lowest charge doublets per site, spin up.
    # The two columns are the localized Cu operators, the sum also includes ligand holes.
    transfer=np.empty((2,n))
    nextstep=np.empty((2,n))
    for i in range(n):
        M=annihilate(n,2,1,[(1.,[i])])
        transfer[:,i]=U[:,0]@M@T[:,:2]
        B=annihilate(n,2,2,[(1.,[i+n])])
        nextstep[:,i]=T[:,:2].T@B@V[:,0]
    signs=transfer[:,0]*transfer[:,1]
    # Direct spin-singlet removal of a Cu pair, not factored through an intermediate.
    P=annihilate(n,2,2,[(1.,[0,1+n]),(1.,[1,n])])/np.sqrt(2.)
    z=float((U[:,0]@P@V[:,0])**2)
    row=dict(name=name,n=n,J=midpoint(J),V=midpoint(Vc),VminusJ=midpoint(Vs),
             t=midpoint(hop)/2,cost=midpoint(paircost),max_error_eV=max(v[1]-v[0] for v in
                [J,Vc,Vs,hop,paircost])*EV/UNIT,spin2=spin2*EV/UNIT,spin3=spin3*EV/UNIT,
             spin4=spin4*EV/UNIT,isolated=plateau*EV/UNIT,
             multiplets=int(triplet and min(spin2,spin3,spin4,plateau)>0),
             opposite=int(np.prod(signs)<0),dweight=np.sum(transfer[:,:2]**2),
             removal=np.sum(transfer**2),dweight2=np.sum(nextstep[:,:2]**2),
             transfer2=np.sum(nextstep**2),pair=z)
    log(tag,*[round(row[k],6) for k in ['J','t','VminusJ','isolated','spin3','spin4','dweight','pair']])
    return row

def run(nact=2,sizes=(4,5,9,11),indices=range(1,5)):
    rows=[]
    for i in indices:
        f=pack(i,n=nact)
        for n in sizes:
            rows.append(analyze(f,n))
            save(f'charged_{nact}_{i}.csv',[r for r in rows if r['name'].startswith(f'{i}_')])
    return rows

if __name__=='__main__':
    run(int(sys.argv[1]),indices=list(map(int,sys.argv[2:])) or range(1,5))

