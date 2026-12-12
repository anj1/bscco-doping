"""Verified low eigenvalue intervals of (A, diag(W)), in units of 2^-BITS Hartree.

For small pencils use exact fraction-free elimination. For large pencils
LAPACK supplies only trial factors and vectors. Signed integer dot products
are exact in binary64 under the checked size bounds for ordinary GEMM.
"""
import math
import numpy as np
from scipy.linalg import eigh,cholesky,LinAlgError

BITS=46
UNIT=1<<BITS

def pd_eliminate(A):
    """Sylvester's criterion without division by an interval containing zero."""
    n=len(A)
    assert (A==A.T).all()
    if n==0:return True
    # Bareiss elimination with symmetric 1x1 pivots, abort if not positive.
    B=A.astype(object)
    prev=1
    for k in range(n):
        p=B[k,k]
        if p<=0:return False
        if k+1<n:
            tail=B[k+1:,k+1:]
            tail[:]=(p*tail-np.outer(B[k+1:,k],B[k,k+1:]))//prev
            prev=p
    return True

def digits(x,bits=18):
    assert x.dtype==np.int64 and np.all(abs(x.astype(float))<2.**(3*bits))
    left=abs(x)
    sign=np.sign(x)
    return [(((left>>(i*bits))&((1<<bits)-1))*sign).astype(float) for i in range(3)]

def gram_residual(A,L):
    """Bound every row sum of |A - LL^T / UNIT|, A and L integer arrays.

    Compute the symmetric dot products limb by limb. Flooring a discarded
    binary fraction costs < 1 in integer matrix units per shifted limb.
    Bounds on every accumulation also protect the int64 subtractions.
    """
    n=len(A)
    b=18
    assert n<=4096 and not np.any(A!=A.T) and L.shape==(n,n)
    assert A.dtype==L.dtype==np.int64
    assert n*(2**b-1)**2<2**49
    # Check maximum row-sum accumulation separately after removing the Gram.
    hi=int(np.max(abs(A.astype(float))))+2048
    R=A.copy()
    pieces=digits(L,b)
    lost=0
    for i in range(3):
        for j in range(i,3):
            prod=pieces[i]@pieces[j].T
            if i!=j:prod+=prod.T.copy()
            z=b*(i+j)-BITS
            P=prod.astype(np.int64)
            if z>=0:
                hi+=int(np.abs(P).max())<<z
                assert hi<2**62
                R-=P<<z
            else:
                P>>=-z
                hi+=int(np.abs(P).max())
                assert hi<2**62
                R-=P
                lost+=1
    assert int(abs(R).max())*n<2**62
    return int(np.max(abs(R).sum(axis=1)))+lost*n

def certified_pd(A,pad):
    if len(A)<90:return pd_eliminate(A)
    if not 0<pad<2**40:raise ArithmeticError(pad)
    B=A.copy()
    di=np.diag_indices(len(A))
    assert np.min(A[di])>pad
    B[di]-=pad
    try:
        L=cholesky(B/UNIT,lower=True)
    except LinAlgError:
        return False
    X=np.rint(L*UNIT).astype(np.int64)
    return gram_residual(B,X)<pad

def dot_square(A,x):
    """Exact integer quadratic form, including large trial vectors."""
    if len(A)<96:
        return int(x.astype(object)@A.astype(object)@x.astype(object))
    y=x.astype(object)
    # Split matrix and vector. The top matrix digit is allowed to be larger,
    # so use a 12-bit vector factor to retain exact binary64 accumulations.
    ans=0
    assert len(A)<=4096 and np.max(np.abs(x.astype(float)))<2.**46
    for di in range(0,63,19):
        m=((A>>di) if di==57 else ((A>>di)&((1<<19)-1))).astype(float)
        for dj in range(0,46,12):
            z=((x>>dj) if dj==36 else ((x>>dj)&4095)).astype(float)
            v=m@z
            ans+=int(y@v.astype(np.int64).astype(object))<<(di+dj)
    return ans

def bandlow(A,W,gap=False):
    """Ground bounds and optional independent lower bound for the second eigenvalue."""
    assert A.dtype==np.int64 and A.shape==(len(W),len(W))
    assert (A==A.T).all() and np.all((W==1)|(W==2))
    assert abs(A.astype(float)).max()<2**61
    n=len(A)
    vals,U=eigh(A/UNIT,np.diag(W.astype(float)),subset_by_index=(0,min(n-1,1)))
    trial=np.rint(U[:,0]*2.**42).astype(np.int64)
    d=trial.astype(object)
    num=dot_square(A,trial)
    den=int((d*W)@d)
    assert den>0 and abs(num)<2**60*den
    high=-(-num//den)
    pad=(0 if n<90 else 16*n)
    def shifted(a):
        B=A.copy()
        B[np.diag_indices(n)]-=int(a)*W
        return B
    step=max(2,4*pad)
    for _ in range(9):
        low=high-step
        if certified_pd(shifted(low),pad):break
        step*=4
    else:raise ArithmeticError(('cannot certify lower',step))
    result={'lo':low,'hi':high,'size':n}
    if gap and n>1:
        # A positive principal subpencil of order n-1 suffices by interlacing.
        k=np.argmax(abs(trial)*np.sqrt(W))
        keep=np.arange(n)!=k
        span=math.floor((vals[1]-vals[0])*UNIT)
        while span>2*pad:
            B=shifted(high+span)
            if certified_pd(B[keep][:,keep],pad):
                result['gap']=span
                break
            span//=2
        assert result.get('gap',0)>0
    return result,trial

def pencil(h,g,spin):
    """Unnormalized spin-adapted two-hole basis, symmetric or antisymmetric."""
    n=len(h)
    assert spin in [0,1] and h.dtype==g.dtype==np.int64
    assert max(abs(h.astype(float)).max(),abs(g.astype(float)).max())<2**58
    i,j=np.triu_indices(n,k=spin)
    f=1+(i==j).astype(int)
    a,b=i[:,None],j[:,None]
    c,d=i[None,:],j[None,:]
    def term(c,d):
        return h[a,c]*(b==d)+h[b,d]*(a==c)+g[a,c,b,d]
    H=2*(term(c,d)+(1-2*spin)*term(d,c))
    by=f[:,None]*f[None,:]
    assert (H%by==0).all()
    return H//by,2//f,(i,j)

def as_holes(h,V):
    """Dyadic hole Hamiltonian from packed symmetric electron integrals.

    The constant energy of the completely filled subspace cancels. Use a
    canonical permutation of indices for all eight Coulomb symmetries.
    """
    n=len(h)
    assert n<=100 and abs(h).max()<1024 and abs(V).max()<32
    def sym(a):
        b=np.tril(np.rint(a*UNIT).astype(np.int64))
        return b+np.tril(b,-1).T
    H=sym(h)
    G=sym(V)
    off=max(np.max(abs(h-H/UNIT)),np.max(abs(V-G/UNIT)))
    assert off<1e-8
    u,v=np.indices((n,n))
    b=np.maximum(u,v)
    x=b*(b+1)//2+np.minimum(u,v)
    g=G[x[:,:,None,None],x[None,None,:,:]]
    a=-H-2*np.einsum('ijkk->ij',g)+np.einsum('ikkj->ij',g)
    assert (a.T==a).all()
    return a,g,float(off)

def pair_bound(h,g,gap=False):
    """Both spin pencils. The wave functions returned separately are diagnostic."""
    diag={}
    vals=[]
    for s in [0,1]:
        A,W,idx=pencil(h,g,s)
        data,x=bandlow(A,W,gap)
        tag='st'[s]
        vals.append(data)
        diag.update({tag+'_'+k:v for k,v in data.items()})
        # Last pair of orbitals is the localized magnetic pair when so prepared.
        z=(idx[0]==len(h)-2)&(idx[1]==len(h)-1)
        d=x.astype(object)
        d2=(W*d*d)
        diag[tag+'_trial_num']=int(d2[z].sum())
        diag[tag+'_trial_den']=int(d2.sum())
    diag.update(Jlo=vals[1]['lo']-vals[0]['hi'],Jhi=vals[1]['hi']-vals[0]['lo'])
    return diag

def levels(A,count=2):
    """Certified lowest count ordinary eigenvalues by upper and lower subspaces."""
    n=len(A)
    assert A.dtype==np.int64 and np.array_equal(A,A.T)
    assert count<=min(12,n) and np.max(abs(A.astype(float)))<2**60
    ev,U=eigh(A/UNIT,subset_by_index=(0,count-1))
    X=np.rint(U*2**42).astype(np.int64)
    gram=X.astype(object).T@X.astype(object)
    v=np.empty((count,count),dtype=object)
    for j in range(count):
        v[j,j]=dot_square(A,X[:,j])
        for k in range(j):
            cross=dot_square(A,X[:,j]+X[:,k])-v[j,j]-v[k,k]
            assert cross%2==0
            v[j,k]=v[k,j]=cross//2
    pad=0 if n<90 else 16*n
    out=[]
    for j in range(count):
        target=int(np.rint(ev[j]*UNIT))
        assert abs(target)<2**60
        B=A.copy()
        if j:
            # Add a PSD update of rank at most j. Positivity proves that
            # the orthogonal complement has Rayleigh quotient above low.
            boost=1.+ev[j]-ev[0]
            Z=np.rint(U[:,:j]*np.sqrt(boost*UNIT)).astype(np.int64)
            assert j*int(abs(Z).max())**2<2**60
            B+=Z@Z.T
        step=max(16,3*pad)
        for _ in range(15):
            low=target-step
            mat=B.copy()
            mat[np.diag_indices(n)]-=low
            if certified_pd(mat,pad):break
            step*=4
        else:raise ArithmeticError('lower rank update')
        step=max(8,step//64)
        for _ in range(16):
            high=target+step
            C=(high*gram-v)[:j+1,:j+1]
            if pd_eliminate(C):break
            step*=4
        else:raise ArithmeticError('upper trial space')
        out.append([low,high])
    return out,U
