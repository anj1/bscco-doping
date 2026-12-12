"""Construct *finite*, identical passive loads for any two rational maps.

Inputs r_i,s_i are sqrt(abs(x_i) * g_i) and G_i,F_i the normal
conductances. Fractions never approximate signs. The Lean existence
theorem also covers real data. The examples are mathematical test cases.
"""
from fractions import Fraction as Q
from pathlib import Path
import json

def solve(sign,r,s,G,F):
    n=len(sign)
    if any(len(v)!=n for v in (r,s,G,F)):raise ValueError('length mismatch')
    if any(type(t) not in (Q,int) or t<=0 for v in (r,s,G,F) for t in v):
        raise ValueError('positive rational inputs required')
    r,s,G,F=[list(map(Q,v)) for v in (r,s,G,F)]
    pos=[i for i,t in enumerate(sign) if t==1]
    neg=[i for i,t in enumerate(sign) if t==-1]
    if len(pos)+len(neg)!=n or len(pos)<2 or not neg:
        raise ValueError('two positive and one negative sites required')
    pairs=((r,G),(s,F))
    def evaluate(y):
        return tuple(sum(sign[i]*(a[i]/(b[i]+t))**2 for i,t in y.items()) for a,b in pairs)

    def complete(active,method):
        value=evaluate(active)
        strength=max(sum(a[i]**2 for i in range(n) if i not in active)for a,_ in pairs)
        limit=min(map(abs,value))
        if limit<=0:raise ArithmeticError('balance unresolved')
        # Any omitted terms together have magnitude at most strength / M^2.
        M=1
        while strength>=limit*M*M:M*=2
        all_y={i:active.get(i,Q(M)) for i in range(n)}
        exact=evaluate(all_y)
        if not all(y>=0 for y in all_y.values()) or any(a*b<=0 for a,b in zip(value,exact)):
            raise ArithmeticError('invalid witness')
        return dict(method=method,load=list(map(str,all_y.values())),
                    first=str(exact[0]),second=str(exact[1]))

    def opposite():
        for i in pos:
            for j in neg:
                # With only sites i,j active the threshold y_i is affine in y_j.
                (a,b),(c,d)=[(u[i]/u[j],u[i]/u[j]*h[j]-h[i])for u,h in pairs]
                if a==c and b==d:continue
                t=1
                while min(a*t+b,c*t+d)<=0 or a*t+b==c*t+d:t*=2
                return complete({i:((a+c)*t+b+d)/2,j:Q(t)},'pair')
        if G==F:
            if not all(a*s[0]==b*r[0] for a,b in zip(r,s)):raise ArithmeticError()
            return None
        # All slopes and offsets agree across opposite pairs. The two
        # denominator lists (G+y)/r, (F+y)/r differ by a common nonzero d.
        i,j,k=pos[0],pos[1],neg[0]
        d=(F[k]-G[k])/r[k]
        assert d and all((f-g)/a==d for a,f,g in zip(r,F,G))
        T=4*max(g/a for a,g in zip(r,G))
        h=T/2
        while True:
            z={i:T*5/3,j:T*5/4,k:T-h if d>0 else T+h}
            y={l:z[l]*r[l]-G[l] for l in z}
            u,v=evaluate(y)
            if u*v<0:return complete(y,'triple')
            h/=2
    return dict(positive=complete({pos[0]:0},'single'),
                negative=complete({neg[0]:0},'single'),opposite=opposite())

def run():
    sign=[-1,-1,-1,1,1,1,1,1,-1,-1]
    r=list(range(3,13))
    s=[2*a for a in r]
    g=[20-i for i in range(10)]
    examples=[]
    for name,S,f in [('exceptional',s,g),('slope',s[:-1]+[19],g),
                     ('conductance',s,[g[0]+1]+g[1:]),('common+',s,[a+b for a,b in zip(g,r)]),
                     ('common-',s,[a-Q(b,3)for a,b in zip(g,r)])]:
        ans=solve(sign,r,S,g,f)
        examples.append(dict(name=name,sign=sign,r=r,s=S,G=g,F=list(map(str,f)),results=ans))
        print(name,ans['opposite'] and ans['opposite']['method'])
    obj=dict(description='Exact rational examples, not material data',examples=examples)
    (Path(__file__).resolve().parent/'data/shared.json').write_text(json.dumps(obj,indent=2)+'\n')
if __name__=='__main__':run()
