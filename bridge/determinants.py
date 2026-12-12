"""Real two-body matrices in fixed spin sectors. Spin-up orbitals precede spin-down."""
from functools import lru_cache
from itertools import combinations
import numpy as np
from scipy import sparse

@lru_cache(None)
def basis(n,k):
    return tuple(sum(1<<i for i in occ) for occ in combinations(range(n),k))

def apply(mask,p,create):
    bit=1<<p
    if bool(mask&bit)==create:return None,0
    return mask^bit,(-1 if (mask&(bit-1)).bit_count()%2 else 1)

@lru_cache(None)
def hops(n,k):
    b=basis(n,k)
    ix={j:i for i,j in enumerate(b)}
    entries=[]
    for j,v in enumerate(b):
        for q in range(n):
            w,e=apply(v,q,False)
            if e:
                for p in range(n):
                    t,f=apply(w,p,True)
                    if f:entries.append([ix[t],j,p,q,e*f])
    return np.array(entries,dtype=np.int64).reshape(-1,5).T

def same(h,g,k):
    n=len(h)
    ops=hops(n,k)
    M=len(basis(n,k))
    A=np.zeros((M,M),dtype=h.dtype)
    if k==0:return A
    i,j,p,q,w=ops
    np.add.at(A,(i,j),w*h[p,q])
    if k>1:
        # Join at the (k-2)-hole intermediate. Ordered p<r and q<s fix signs.
        ids={j:i for i,j in enumerate(basis(n,k-2))}
        col=[[] for j in ids]
        for j,mask in enumerate(basis(n,k)):
            for q,s in combinations(range(n),2):
                t,e=apply(mask,q,False)
                if not e:continue
                y,f=apply(t,s,False)
                if f:col[ids[y]].append((j,q,s,e*f))
        for z in col:
            i,p,r,si=np.array(z).T
            a,c=p[:,None],r[:,None]
            v=g[a,p,c,r]-g[a,r,c,p]
            A[i[:,None],i]+=si[:,None]*si*v
    return A

def two_body(h,g,na,nb):
    """H = h E + 1/2 (pq|rs) a_p^+ a_r^+ a_s a_q including opposite spins."""
    n=len(h)
    assert n<=14 and 0<=na<=n and 0<=nb<=n
    if h.dtype==np.int64:
        assert max(np.max(abs(h.astype(float))),np.max(abs(g.astype(float))))*(na+nb)**2<2**61
    X,Y=same(h,g,na),same(h,g,nb)
    b=len(Y)
    assert len(X)*b<=4500
    A=np.kron(X,np.eye(b,dtype=h.dtype))+np.kron(np.eye(len(X),dtype=h.dtype),Y)
    if na and nb:
        i,j,p,q,u=hops(n,na)
        k,l,r,s,v=hops(n,nb)
        for z in range(0,len(i),256):
            sl=slice(z,z+256)
            I,J=i[sl,None]*b+k,j[sl,None]*b+l
            np.add.at(A,(I,J),u[sl,None]*v*g[p[sl,None],q[sl,None],r,s])
    assert np.max(abs(A-A.T))<1e-8
    return A

def onebody(h,k):
    i,j,p,q,w=hops(len(h),k)
    m=len(basis(len(h),k))
    return sparse.csr_matrix((h[p,q]*w,(i,j)),shape=(m,m))

def annihilate(n,na,nb,sites):
    """Signed sum of products of removal operators in application order."""
    if not sites:raise ValueError()
    first=sites[0][1]
    a=sum(p<n for p in first)
    states=lambda u,v:[i+(j<<n) for i in basis(n,u) for j in basis(n,v)]
    X=states(na,nb)
    Y={v:i for i,v in enumerate(states(na-a,nb-(len(first)-a)))}
    I=[];J=[];V=[]
    for j,s in enumerate(X):
        for w,ops in sites:
            t=s
            for p in ops:
                t,f=apply(t,p,False)
                if not f:break
                w*=f
            else:
                I.append(Y[t]);J.append(j);V.append(w)
    return sparse.csr_matrix((V,(I,J)),shape=(len(Y),len(X)))

