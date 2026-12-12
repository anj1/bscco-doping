"""Build adaptive subdivision trees for the frozen-shape conductance constraint.
The exploratory algorithm can use floating point. A separate integer checker
replays each accepted split and proves the bounds on the stored corner maps.
"""
from pathlib import Path
import numpy as np
from transfer_box import SUB,stats

FLIP=2**np.arange(4,-1,-1)
IND=np.arange(32)
LOWER=np.stack([IND[SUB[:,i]==0] for i in range(5)])
UPPER=LOWER+FLIP[:,None]
X=-np.cos(np.arange(10)*np.pi/5)

def verdict(a,R,threshold):
    # Keep the lower bound when G is nonpositive at a vertex by ignoring
    # that vertex only in the lower-ratio test. Its I is always positive.
    g=a[:,1,1]
    v=np.divide(a[:,1,2],g,out=np.full_like(g,np.inf),where=g>0)
    lb=1000*v.min(0).sum()
    if lb>R+1e-6:return 'R'
    if len(threshold)==3 and a[:,1,1].min()>0:
        y=a[:,1,:2]
        z=y/y.sum(-1,keepdims=True)
        m=z.min(0);M=z.max(0)
        lo=m[0]/M[1];hi=M[0]/m[1]
        c=2*X-threshold[2]
        if (c*np.where(c>0,hi**2,lo**2)).sum() < -1.e-7:return 'A'
    y=a[:,::2,:2]
    if y.min()<=0:return None
    z=y/y.sum(-1,keepdims=True)
    m=z.min(0);M=z.max(0)
    lo=m[:,0]/M[:,1]
    hi=M[:,0]/m[:,1]
    c=2*X-np.array(threshold[:2])[:,None]
    test=(c*np.where(c>0,lo**2,hi**2)).sum(1)
    if min(test)>1.e-7:return 'P'
    return None

def pick(a):
    # Guide subdivisions by endpoint G and by intensity, the biggest
    # source of uncertainty in the calibration inequality.
    m=a[:,:,1]
    # A raywise normalization removes unobservable common factors.
    y=a[:,::2,:2]
    if y.min()>0:
        u=np.log(y/y.mean(-1,keepdims=True))
        h=abs(u[LOWER]-u[UPPER]).max((1,2,3,4))
    else:
        gap=abs(m[LOWER]-m[UPPER])
        z=np.maximum(abs(m[LOWER])+abs(m[UPPER]),.0002)
        h=(gap/z).max((1,2,3))
    r=a[:,1,2]
    j=abs(r[LOWER]-r[UPPER])/(r[LOWER]+r[UPPER])
    return int(np.argmax(h+.03*j.max((1,2))))

def analyze(n,pt,R,levels,limit=150000):
    data=np.load(f'results/box{n}_{pt}.npy')
    assert data[:,1,2].min()>0
    visits=[]
    def walk(a,l,h,d):
        label=verdict(a,R,levels)
        if label:
            visits.append(label)
            return
        if len(visits)>limit:raise RuntimeError('node limit')
        if d>12:
            z=stats(a,SUB)
            mask=(z[:,4]>0)&(z[:,3]<R)&((z[:,0]<levels[0])|(z[:,2]<levels[1]))
            if len(levels)==3:mask&=z[:,1]>=levels[2]
            if mask.any() or d>65:
                idx=np.argmax(mask)
                raise ValueError((d,l+SUB[idx]*(h-l),z[idx],len(visits)))
        k=pick(a)
        visits.append(str(k))
        b=a.copy()
        s,t=LOWER[k],UPPER[k]
        mid=.5*(a[s]+a[t])
        b[t]=mid
        center=(h+l)/2
        split=np.arange(5)==k
        walk(b,l,np.where(split,center,h),d+1)
        b[t]=a[t]
        b[s]=mid
        walk(b,np.where(split,center,l),h,d+1)
    walk(data,np.zeros(5),np.ones(5),0)
    print(n,pt,R,levels,'tree',len(visits),visits.count('P'),[visits.count(str(k)) for k in range(5)],flush=True)
    tag='ref' if len(levels)==3 else 'scale'
    Path(f'results/box{n}_{pt}_{tag}.tree').write_text(' '.join(map(str,[n,pt,R,*levels]))+'\n'+''.join(visits)+'\n')

if __name__=='__main__':
    for pt in [13,17]:
        for n in [160,100]:
            analyze(n,pt,28.25,(0,.05))
            analyze(n,pt,28.25,(.07,.12,.0882))
