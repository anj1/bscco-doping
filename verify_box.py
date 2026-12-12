"""Independent, integer-only replay of the certified contacts after decoding floats.
Each subtree applies to the convex hull of its vertices. The two midpoint
children cover the parent's MULTIAFFINE interpolation, not the whole hull.
"""
from pathlib import Path
from fractions import Fraction as F
from hashlib import sha256
import numpy as np
import csv

UNIT=10**13
# Analytic x=-cos(2 pi i/10). The coefficient of the first harmonic is 2*x.
a=2236067977499789696
assert a*a<5*10**36<(a+1)**2
def coordinates():
    def at(s):return [-2,-(s+1)/2,-(s-1)/2,(s-1)/2,(s+1)/2,2,(s+1)/2,(s-1)/2,-(s-1)/2,-(s+1)/2]
    ends=[at(F(b,10**18)) for b in (a,a+1)]
    # All functions of sqrt(5) here are affine.
    return [min(t) for t in zip(*ends)],[max(t) for t in zip(*ends)]
X=coordinates()

def integers(path):
    d=np.load(path,allow_pickle=False)
    assert d.shape==(32,3,3,10)
    raw=[float(t).as_integer_ratio() for t in d.flat]
    den=max(b for _,b in raw)
    assert all(den%b==0 for _,b in raw)
    a=np.array([x*(den//b) for x,b in raw],dtype=object).reshape(d.shape)
    assert a[:,:,0].min()>0 and a[:,:,2].min()>0
    return a

def bound_R(data,cap):
    # With G_i>0, I_i >= r_i G_i at all 32 vertices implies this throughout.
    total=0
    for c in range(10):
        ratios=[(i*UNIT)//g for i,g in zip(data[:,1,2,c],data[:,1,1,c]) if g>0]
        if not ratios:return True
        total+=min(ratios)
    return 1000*total > cap*UNIT

def prove_harmonic(data,p,t,upper=False):
    v=data[:,p,:2]
    assert v.min()>0
    # j, g are normalized separately by their respective site sums.
    den=v.sum(-1,keepdims=True)
    lo=(v*UNIT//den).min(0)
    hi=((v*UNIT+den-1)//den).max(0)
    total=F(0)
    for i,x in enumerate(X[int(upper)]):
        c=x-t
        assert type(lo[0,i]) is int and type(hi[0,i]) is int
        if (c>0)==upper:num,div=hi[0,i],lo[1,i]
        else:num,div=lo[0,i],hi[1,i]
        assert num>0 and div>0
        # Bound each signed contribution outward at fixed resolution.
        y=c*(num*num*UNIT)/(div*div)
        total+=-((-y)//1) if upper else y//1
    return total<0 if upper else total>0

def verify(n,pt,tag):
    f=Path(f'results/box{n}_{pt}')
    data=integers(f.with_suffix('.npy'))
    path=Path(str(f)+'_'+tag+'.tree')
    line,words=path.read_text().splitlines()
    head=list(map(F,line.split()))
    assert head[:3]==[n,pt,F('28.25')]
    levels=list(map(F,['0','.05'] if tag=='scale' else ['.07','.12','.0882']))
    assert head[3:]==levels
    stream=iter(words)
    depths=[]
    def walk(c,d=0):
        k=next(stream)
        if k=='R':
            assert bound_R(c,head[2])
        elif k=='A':
            assert tag=='ref' and prove_harmonic(c,1,levels[2],True)
        elif k=='P':
            assert prove_harmonic(c,0,levels[0])
            assert prove_harmonic(c,2,levels[1])
        else:
            assert k in '01234'
            bit=1<<(4-int(k))
            left=[i for i in range(32) if i&bit==0]
            right=[i+bit for i in left]
            # Exactly bisect an axis by adding two equally scaled integer maps.
            mid=c[left]+c[right]
            child=2*c
            child[right]=mid
            walk(child,d+1)
            child[right]=2*c[right]
            child[left]=mid
            walk(child,d+1)
            return
        depths.append(d)
    walk(data)
    assert next(stream,None) is None
    assert len(words)+1==2*len(depths)
    return dict(n=n,tip=pt,tag=tag,cap=float(head[2]),at12=float(levels[0]),at21=float(levels[1]),
                leaves=len(depths),depth=max(depths),excluded_R=words.count('R'),
                excluded_A=words.count('A'),accepted=words.count('P'),
                certificate=sha256(path.read_bytes()).hexdigest(),
                tensor=sha256(f.with_suffix('.npy').read_bytes()).hexdigest())

if __name__=='__main__':
    rows=[]
    for n in [100,160]:
        for pt in [13,17]:
            for tag in ['scale','ref']:
                r=verify(n,pt,tag)
                rows.append(r)
                print(n,pt,tag,r['leaves'],r['depth'],r['accepted'],flush=True)
    with open('results/box_proof.csv','w') as out:
        writer=csv.DictWriter(out,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
