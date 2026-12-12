"""A fit-window-independent check of the normal contact.

Compare the two affine-related traces on a common low-voltage interval,
using only the orthogonal projections onto the constant and V^2. Bound
the calibrated resistance for any affine map satisfying that comparison.
"""
if __name__=='__main__':
    from bridge_limits import cap_memory
    cap_memory()

import json
from itertools import product
from bridge_output import save_json
from feedback_bound import geometry
from feedback_law import direct,endpoints
from height_law import profiles
from proofmath import ctx,R,rat,clip_bounds,err
from response_model import OUT


def read_forms(path):
    data=json.loads(path.read_text())
    dressed=json.loads((OUT/data['source']).read_text())
    m,x,p,J,G=profiles(dressed,'plaquette')
    fit=data['fits'][0]
    assert (data['low_sigma_mv'],data['central_exclusion_mv'],fit['window_mv'],fit['sigma_mv'])==(1,1,15,1)
    return m,G,direct(data['feed']),direct(fit['a']),direct(fit['b'])


def hypotheses(G,F,A,B,mu,var):
    """The numerical premises for lean/Overlap.lean, per coefficient."""
    assert rat('.0868')<=var<=rat('.087')
    stats=[[],[],[]]
    for g,f,a,b in zip(G,F,A,B,strict=True):
        for u,w,t,r in zip(g,f,a,b,strict=True):
            assert w>0 and t>0 and u>0
            q=w/t
            mean=r/t+mu
            leverage=(u-r)/t-mu
            assert q<=rat('.00411') and rat('.267')<=mean<=rat('.308') and leverage>=28
            for dest,v in zip(stats,(q,mean,leverage)):
                dest.append(v)
    return dict(F_over_a=endpoints(stats[0]),mean_over_a=endpoints(stats[1]),
                high_leverage=endpoints(stats[2]),variance=clip_bounds(var))


def coefficients(g,f,a,b,mu,var):
    """Linearize the Cauchy bound by triangle inequalities in each scan."""
    pairs=[]
    # Use the six independent entries. Both (i,j) and (j,i) give the same
    # enclosure. Their two contributions have nonnegative weights.
    for i,j in product((0,1,2,4,5,8),repeat=2):
        low=((b[i]+mu*a[i])**2+var*a[i]**2).sqrt()
        # D minus a nonnegative multiple of this norm is concave in
        # the uncertain derivative. Its minimum occurs at an endpoint.
        for u in (g[j].lower(),g[j].upper()):
            high=(a[j]**2+(u-b[j]-mu*a[j])**2/var).sqrt()
            den=b[i]*a[j]+a[i]*(u-b[j])
            assert den>0 and low>0 and high>0 and f[i]>0 and a[j]>0
            pairs.append((10000*f[i]*a[j],den,low*high))
    return pairs


def bound(m,terms,eta):
    worst=[]
    for phase in terms:
        if any(not D>eta*P for F,D,P in phase):
            return None
        worst.append(max((F/(D-eta*P)).upper() for F,D,P in phase))
    mean=sum(w*v for w,v in zip(m,worst))/sum(m)
    return dict(max_site_R=clip_bounds(max(worst))[1],max_mean_R=clip_bounds(mean)[1],
                sites=[clip_bounds(v)[1] for v in worst])


def analyze(path,epsilon):
    m,G,F,A,B=read_forms(path)
    _,_,_,mu,var=geometry(15)
    # An independent additional derivative error, before the affine map.
    # Preserve the common absolute gain that relates the two voltage ranges.
    G=[[q*(1+err(rat(epsilon))) for q in row] for row in G]
    premises=hypotheses(G,F,A,B,mu,var)
    forms=[coefficients(*t,mu,var) for t in zip(G,F,A,B)]
    grid=('0','.01','.02233','.05','.1','.2','.3','.4','.5','.6','.63','.65','.67')
    result={q:bound(m,forms,rat(q)) for q in grid}
    # A retrospective threshold, not an input to the electrode or contact.
    target=rat('18.1')
    def excludes(k):
        b=bound(m,forms,R(k)/100000)
        return b is not None and R(b['max_mean_R'])<target
    low,high=0,100000
    assert excludes(low)
    while low+1<high:
        mid=(low+high)//2
        if excludes(mid):
            low=mid
        else:
            high=mid
    result[f'{low/100000:.5f}']=bound(m,forms,R(low)/100000)
    return dict(epsilon=epsilon,premises=premises,sweep=result,
                excluded_through=f'{low/100000:.5f}',mean_target_Mohm='18.1')


def run():
    if not __debug__:
        raise RuntimeError('assertions must be enabled')
    path=OUT/'feedback_ligand3_archive_17_160_640_d20.json'
    with ctx.workprec(128):
        tests=[analyze(path,q) for q in ('0','.02233')]
    for test in tests:
        print(test['epsilon'],test['premises'],test['excluded_through'],test['sweep']['.1'])
    save_json(OUT/'overlap.json',dict(source=path.name,tests=tests))


if __name__=='__main__':
    run()
