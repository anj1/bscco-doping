"""A microscopic stress test of a common tunneling filter.

Use a two-level resolvent with +B (Bi p_z) and -A (apical O p_z) levels.
The normal current uses the energy-dependent real-axis amplitude and its
derivative. The pair current uses a product at opposite imaginary frequencies.
"""
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from fractions import Fraction as F
import numpy as np
from fit_junction import sample,read,save,envelope,pair_basis,pair_value,uniform_tip,P,waves
from absolute_fit import mix,compose
from defect_test import table
from redistribution import value
from verify_box import coordinates

def determinant(A,B,t,e):
    return A*B+t*t+(B-A)*e-e*e

def static_proof():
    # Exact rational comparison to the stored, unnormalized path response.
    # The relative amplitude change is in [.967,1/.967] by the sector lemma.
    # Hence each pair proxy lies between .967^2 and its reciprocal times P.
    u=F(1,100)
    q=u/(1-u)
    X=coordinates()
    assert F('0.913')*F('.111')+F('.111')**2<F('.033')*F('1.62')*F('2.173')
    assert F('0.967')**2>F('.93') and 1/F('.967')**2<F('1.07')
    data=np.load('results/path_data.npy')
    info=table('orbital')
    mu=info[info['case']=='absolute']['mu']
    assert max(abs(mu-mu[P.index(.17)]))<.111
    rows=[]
    for p,h in zip(P,data):
        g0,g1,i0,i1,j=[[F(y) for y in k] for k in h]
        assert min(g0)>0 and min(g1)>0 and min(j)>0
        base=[q*(c/(a+q*b))**2 for a,b,c in zip(g0,g1,j)]
        def lower(t):
            t=F(t)
            return sum((x-t)*z*(F('.967')**2 if x>t else 1/F('.967')**2)
                       for x,z in zip(X[0],base))
        left,right=0,20001
        while right-left>1:
            mid=(left+right)//2
            if lower(F(mid,100000))>0:left=mid
            else:right=mid
        assert lower(F(left,100000))>0 and lower(F(right,100000))<=0
        assert left>0 and (p not in [.12,.21] or left>5000)
        rows.append(dict(p=p,delta=mu[P.index(p)]-mu[P.index(.17)],A_lower=left/100000,
                         A_upper_minimum=right/100000))
    save('filter_static.csv',rows)

def quadrature(order):
    # Piecewise Legendre on dyadic intervals. The omitted integral from
    # 2^14 eV to infinity scales as the inverse cube of this cutoff.
    r,w=np.polynomial.legendre.leggauss(order)
    boundary=np.r_[0.,2.**np.arange(-16,15)]
    a,b=boundary[:-1,None],boundary[1:,None]
    return ((a+b+(b-a)*r)/2).ravel(),((b-a)*w/np.pi).ravel()

def pair_integrand(h,t,c,rs,rt,order):
    omega,w=quadrature(order)
    E=t.energy[t.M+1:]
    f=1-1/(1+(E/c)**6)
    g=E[None,:]/(E[None,:]**2+omega[:,None]**2)
    m=(h.odd[0,:,1:]*(1-rs*f))@g.T
    k=g@(t.odd[0,0,1:]*(1-rt*f))
    return omega,w*m*k

def run_one(p):
    n=160
    step=.00025
    r=read('absolute_choice.csv')[-1]
    J=read('spectral_fit.csv')[0]['J']
    pt,c,g,rs,rt,u,z=[r[k] for k in ('pt','cut','gamma','rs','rt','u','z')]
    h,err=sample(p,n,step,'orbital')
    tip=uniform_tip(pt,J,step)
    S=mix(compose(h,c,g),z)
    T=mix(compose(tip,c,g,pt),z)
    axis=np.arange(round(.35/step)+1)*step
    es=envelope(axis,r['os'],r['ds'])
    et=envelope(axis,r['ot'],r['dt'])
    s=waves(S[1],es,rs)[:,:2]
    t=waves(T[-1],et,rt)[:,:2]
    m=round(.015/step)
    K=pair_basis(tip,c)
    j=pair_value(h,K,rs,rt)[0]
    omega,v=pair_integrand(h,tip,c,rs,rt,10)
    omega2,v2=pair_integrand(h,tip,c,rs,rt,6)
    # Check imaginary-frequency transform against the original spectral sum.
    err_j=max(abs(v.sum(1)/j-1))
    assert err_j<2e-10,err_j
    x=-np.cos(2*np.pi*np.arange(10)/10)
    o=table('orbital')
    mu=o[o['case']=='absolute']['mu']
    delta=mu[P.index(p)]-mu[P.index(.17)]
    def frac(y):return 2*x@y/y.sum()
    def mix_paths(a):return (1-u)*a[0]+u*a[1]
    G0=value(s,t,step)
    I0=np.trapezoid(s[0,:,:,:m+1]*t[0,:,:,m::-1],dx=step,axis=-1)
    rows=[]
    for va,vb,hop,change in product([-.18,0.,.18],[-.18,0.,.18],[.30,.75,1.23],[-.20,0.,.20]):
        A=(2.353+va*x)[:,None]
        B=(1.8+vb*x)[:,None]
        W=(hop*(1+change*x))[:,None]
        # static reference normalization or one common matching at x=0.
        for tag,numer in [('site',determinant(A,B,W,0.)),
                           ('center',determinant(2.353,1.8,hop,0.)*W/hop)]:
            def amp(E):return numer/determinant(A,B,W,E+delta)
            y=amp(axis)
            deriv=y*(2*(axis+delta)+A-B)/determinant(A,B,W,axis+delta)
            ss=np.stack([s[0]*y**2,s[1]*y**2+2*s[0]*y*deriv])
            GG=value(ss,t,step)
            II=np.trapezoid(ss[0,:,:,:m+1]*t[0,:,:,m::-1],dx=step,axis=-1)
            for k,label in enumerate(['direct','neighbor','both']):
                use=np.array([k!=1,k!=0])[:,None]
                G=mix_paths(np.where(use,GG,G0))
                I=mix_paths(np.where(use,II,I0))
                assert min(G)>0 and min(I)>0
                def current(freq,integrand):
                    f=amp(1j*freq)
                    return (integrand*(abs(f)**2 if k==2 else f.real)).sum(1)
                ja=current(omega,v)
                jb=current(omega2,v2)
                P0=(ja/G)**2
                R=1.e4*I/G
                rows.append(dict(p=p,scope=tag,channel=label,va=va,vb=vb,hop=hop,change=change,
                                 A=frac(P0),R=R.mean(),raw=frac((ja/I)**2),AR=frac(R),
                                 J=frac(ja**2),G=frac(G),quad=max(abs(jb/ja-1)),err=err_j))
    return rows
def run():
    static_proof()
    with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as pool:
        blocks=list(pool.map(run_one,P))
    ref=blocks[P.index(.17)]
    for block in blocks:
        for r,r0 in zip(block,ref):
            r['refpass']=int(.0882<=r0['A']<=.1498 and abs(r0['R']/18.132805425735178-1)<=.20)
        for name in ['site','center']:
            a=[r['A'] for r in block if r['scope']==name and r['refpass']]
            print(block[0]['p'],name,len(a),round(min(a),6),round(max(a),6),flush=True)
    save('filter_dynamic.csv',sum(blocks,[]))
if __name__=='__main__':run()
