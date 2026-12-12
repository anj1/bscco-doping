"""Minimal open plaquette and bilayer from the independent screened interactions."""
if __name__ == '__main__':
    from bridge_limits import cap_memory
    cap_memory()

import numpy as np
from functools import lru_cache
from scipy import sparse
from scipy.sparse.linalg import eigsh
from scipy.linalg import eigh
from determinants import basis,onebody,annihilate
from spectral import levels,UNIT
from screened import CGW,read_markers,model,exchange,coordinates
from response_model import save,slope

def matrices(q,layers):
    n=4*layers
    h=np.zeros((n,n));D=np.zeros((n,n))
    for i in range(n):
        for j in range(i):
            x,y=i%2,(i>>1)&1
            k=abs(x-j%2)+abs(y-((j>>1)&1))
            if i//4==j//4:
                t,V=(-q['t'],q['V']) if k==1 else (q['t2'],q['V2'])
            else:
                t=q['tp0'] if not k else 0.
                V=q[f'Vp{k}']
            h[i,j]=h[j,i]=t
            D[i,j]=D[j,i]=V
    return h,D

@lru_cache(None)
def count(n,k):
    return ((np.array(basis(n,k))[:,None]>>np.arange(n))&1)

def matrix(q,layers,N,s=0):
    a=(N+1)//2+s;b=N//2-s
    h,V=matrices(q,layers)
    n=len(h)
    A,B=onebody(h,a),onebody(h,b)
    rho=count(n,a)[:,None]+count(n,b)[None,:]
    val=((rho@V)*rho).sum(2).ravel()/2+q['U']*(rho==2).sum(2).ravel()
    return (sparse.kronsum(B,A,format='csr')+sparse.diags(val,format='csr'))

def pairs(layers,a,b,sign=-1):
    n=4*layers
    terms=[]
    for z in range(layers):
        for p,r,f in [(0,1,1),(2,3,1),(0,2,sign),(1,3,sign)]:
            i=4*z+p;j=4*z+r
            terms.extend([(f,[i,j+n]),(f,[j,i+n])])
    return annihilate(n,a,b,terms)/np.sqrt(8*layers)

def solve(q,layers,verify=False):
    n=4*layers
    ground=[]
    states=[]
    boxes=[]
    for k,(N,s) in enumerate([(n,0),(n-1,0),(n-2,0),(n,1)]):
        A=matrix(q,layers,N,s)
        if layers==1:
            e,v=eigh(A.toarray())
            if verify:
                H=np.rint(A.toarray()*UNIT).astype(np.int64)
                boxes.append(np.array(levels(H,1)[0][0]))
        else:
            rng=np.random.default_rng(60262+k)
            e,v=eigsh(A,k=6,which='SA',v0=rng.standard_normal(A.shape[0]),tol=2e-12,ncv=45)
            assert np.max(np.linalg.norm(A@v-v*e,axis=0))<5e-8
        if k==0:first=e[0];sing_exc=e[1]
        ground.append(e[0])
        states.append(v[:,e<e[0]+1.e-8])
    e0,e1,e2,t=ground
    assert abs(t-sing_exc)<1.e-8 and t>first
    # Basis invariant average over any degenerate initial and final states.
    def strengths(sign):
        w=pairs(layers,n//2,n//2,sign)@states[0]
        return np.sum((states[2].T@w)**2)/w.shape[1],np.sum(w*w)/w.shape[1]
    d,total=strengths(-1);s,_=strengths(1)
    out=dict(Jbond=exchange(q),spin_gap=t-e0,pair_cost=e2+e0-2*e1,
             d_weight=d,s_weight=s,d_sum=total,ground=e0,one=e1,two=e2)
    if verify:
        a,b,c,r=boxes
        C=c+a-2*b[::-1]
        out.update(cost_lo=C[0]/UNIT,cost_hi=C[1]/UNIT,gap_lo=(r[0]-a[1])/UNIT,gap_hi=(r[1]-a[0])/UNIT)
    if layers==1:
        # The following trace combination equals the edge Heisenberg
        # coefficient IF these are the A=B=1 diagonal-spin multiplets.
        eF=matrix(q,1,4,2)[0,0]
        out['edge_trace']=(-2*e0-3*t+5*eF)/12
        out['spin_weight']=float(np.sum(states[0][(count(4,2)[:,None]+count(4,2)[None,:]==1).all(2).ravel()]**2))
    return out

def run():
    coords=coordinates()
    m=read_markers()
    save('markers.csv',m)
    rows=[]
    for layers in (1,2):
        for V in ('fixed','R','U','onsite'):
            for curve in ('green','blue','CIF','yellow'):
                for i,(d,b) in enumerate(coords):
                    q=model(d,b,curve,V,'cgw',m)
                    sol=solve(q,layers,verify=layers==1)
                    rows.append(dict(layers=layers,interaction=V,curve=curve,index=i+1,d=d,buckling=b,**q,**sol))
                if V=='fixed':
                    print(layers,V,curve,[tuple(round(float(r[k]),4) for k in
                     ['Jbond','spin_gap','pair_cost','d_weight']) for r in rows[-4:]],flush=True)
        save('squares.csv',rows)
    return rows
if __name__=='__main__':
    run()

