"""Independent finite-matrix check of the interaction correction in helium.py.

Build both signed electronic momenta. A matrix exponential with an
off-diagonal Coulomb block differentiates in the repulsion strength.
This validation test is not used as an error estimate.
"""
from itertools import product
from pathlib import Path
import json
from flint import ctx,acb_mat,arb,acb
from helium import Neutral,Protocol,real
from enclosure import adj

def full_matrix(h,V):
    k=h.K
    basis=list(product(range(-k,k+1),repeat=2))
    n=len(basis)
    index={x:i for i,x in enumerate(basis)}
    H=acb_mat(2*n,2*n)
    C=acb_mat(n,n)
    def inner(a,b):
        return sum(x*y for x,y in zip(h.spin[k+a],h.spin[k+b]))
    for j,(u,v) in enumerate(basis):
        a=h.free.h0[abs(u),abs(u)]+h.free.h0[abs(v),abs(v)]
        H[j,j]=H[n+j,n+j]=a
        for i,(x,y) in enumerate(basis):
            if (u,v)==(x,y):continue
            b=inner(x,u)*inner(y,v)
            if abs(x-u)+abs(y-v)==1:
                C[i,j]=b/4
                H[i,j]=H[n+i,n+j]=-V*b/2
            if x+y==u+v:
                H[i,n+j]=b*h.k/(x-u)**2
    U=(H*acb(0,-h.T)).exp()
    j=n+index[(0,0)]
    p=acb_mat([[U[n+i,j]]for i in range(n)])
    d=acb_mat([[U[i,j]]for i in range(n)])
    signal=adj(p)*C
    return (signal*p)[0,0].real,2*(signal*d)[0,0].real

def run():
    ctx.prec=180
    data=[]
    for k in [1,2,3]:
        h=Neutral(Protocol(K=k,panels=8,order=14))
        for v in ['0.33','1.23','2.4']:
            x,y=full_matrix(h,real(v))
            m=h.evaluate(v)
            assert m['centre'].overlaps(x) and m['first'].overlaps(y)
            data.append(dict(K=k,voltage=v,independent_first=str(y),
                         first=str(m['first']),trial=str(x)))
            print(k,v,y.str(9),m['first'].str(9))
    (Path(__file__).resolve().parent/'data/response_validation.json').write_text(json.dumps(data,indent=2)+'\n')

if __name__=='__main__':run()
