"""What changes when the relative amplitude of two tunneling paths varies?

q=|beta/alpha|^2, independent of the common tip height. P_i is proportional
to q_i J_i^2 / (G0_i + q_i G1_i)^2. The common factor q cancels for a
uniform contact. Its site dependence is retained here, even in the numerator.
"""
from fit_junction import sample,read,save,envelope,pair_basis,pair_value,uniform_tip,P,waves
from absolute_fit import mix,compose
from redistribution import value
from defect_test import table
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np

def bisection(f,a,b):
    left=f(a)
    assert left*f(b)<0,(left,f(b))
    for _ in range(50):
        m=(a+b)/2
        if left*f(m)<=0:b=m
        else:a=m
    return (a+b)/2

def sites(data,q):
    a,b,i,k,j=data
    norm=a+q*b
    rs=1.e4*(i+q*k)/norm
    p=q*(j/norm)**2
    assert min(norm)>0 and min(rs)>0
    return p,rs

def generate(p):
    r=read('absolute_choice.csv')[-1]
    J=read('spectral_fit.csv')[0]['J']
    pt,c,g,rs,rt,u,z=[r[k] for k in ('pt','cut','gamma','rs','rt','u','z')]
    step=.00025
    h,err=sample(p,160,step,'orbital')
    tip=uniform_tip(pt,J,step)
    S=mix(compose(h,c,g),z)
    T=mix(compose(tip,c,g,pt),z)
    axis=np.arange(round(.35/step)+1)*step
    es=envelope(axis,r['os'],r['ds'])
    et=envelope(axis,r['ot'],r['dt'])
    a=waves(S[1],es,rs)
    b=waves(T[-1],et,rt)
    c0,c1=value(a,b,step)[:2]
    m=round(.015/step)
    i0,i1=np.trapezoid(a[0,:,:,:m+1]*b[0,:,:,m::-1],dx=step,axis=-1)[:2]
    j=pair_value(h,pair_basis(tip,c),rs,rt)[0]
    return np.stack([c0,c1,i0,i1,j])

def stress(data):
    x=-np.cos(2*np.pi*np.arange(10)/10)
    u=read('absolute_choice.csv')[-1]['u']
    base=u/(1-u)
    ref=read('decision.csv')
    o=table('orbital')
    mu=o[o['case']=='absolute']['mu']
    delta=mu-mu[P.index(.17)]
    def frac(y):return 2*x@y/y.sum()
    scenarios=[]
    margins=[]
    for i,p in enumerate(P):
        d=data[i]
        def calc(q):
            sig,r=sites(d,q)
            return dict(A=frac(sig),R=r.mean(),AR=frac(r),Araw=frac(sig/r**2))
        baseline=calc(base)
        np.testing.assert_allclose([baseline[k] for k in ('A','R','AR','Araw')],
                                   [ref[i][k] for k in ('A','R_Mohm','resistance','slope')],atol=1.e-10)
        # q/(a+q*b)^2 is increasing when a>q*b and a+q*b>0.
        # A rectangular worst case therefore saturates independent site bounds.
        for cut in [0.,.05]:
            target=2*x-cut
            def worst(t):
                q=base*np.exp(-np.sign(target)*2*t)
                return calc(q)['A']-cut
            eps=bisection(worst,0,.25)
            assert min(d[0]-base*np.exp(.5)*abs(d[1]))>0
            sine=bisection(lambda t:calc(base*np.exp(2*t*x))['A']-cut,-.3,0)
            margins.append(dict(p=p,level=cut,adverse_log_amplitude=eps,
                            harmonic_log_amplitude=sine,peak_ratio=np.exp(-2*sine),
                            fraction=np.exp(-sine)-1))
        def add(label,parameter,q):
            info=calc(q)
            scenarios.append(dict(p=p,case=label,parameter=parameter,qmin=q.min(),qmax=q.max(),**info))
        for s in [-3.,-2.,-1.,0.,1.,2.,3.]:
            q=base*np.exp(2*s*(p-.17)*x)
            add('log_slope',s,q)
        for v,label in [(.179,'positive_shift'),(-.179,'negative_shift')]:
            for E in [.40,.45,.50,.55,.60,.65,.70,.75,.80,.90,1.,1.195,1.5,2.]:
                t=E+v*x
                assert min(t-delta[i])>0
                q=base*(t/(t-delta[i]))**2
                add(label,E,q)
    save('path_margin.csv',margins)
    save('path_variation.csv',scenarios)
    for i in [0,3,5]:
        print(margins[i*2],flush=True)
        for r in scenarios:
            if r['p']==P[i] and r['parameter'] in [-3.,2.,.45,.60,.80,1.195]:
                print(r['case'],r['parameter'],round(r['A'],4),round(r['R'],4),flush=True)
def run():
    with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as pool:
        data=np.stack(list(pool.map(generate,P)))
    np.save('results/path_data.npy',data)
    stress(data)
if __name__=='__main__':run()
