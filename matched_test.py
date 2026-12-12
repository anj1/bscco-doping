"""Forward spectra for the S7 calibration and all six nominal hole concentrations."""
from functools import lru_cache
import numpy as np
from matched_tip import (sample_set,mix_width,mix,pair_basis,pair_value,P,read,save,
                         sample,uniform_tip,compose,measured,envelope,line,diagnostics,
                         harmonic,low_reference)
def tests(n):
    step=.0005 if n==100 else .00025
    low,y,amp,total=low_reference()
    V,obs,axis,train=measured(step)
    q=read('matched_choice.csv')
    J=read('spectral_fit.csv')[0]['J']
    base=read('absolute_choice.csv')[-1]
    free=read('junction_choice.csv')[-1]
    @lru_cache(None)
    def tip(pt,j):return uniform_tip(pt,j,step)
    @lru_cache(None)
    def kernel(pt,j,c):return pair_basis(tip(pt,j),c)
    @lru_cache(None)
    def tipset(pt,j,c,g):return compose(tip(pt,j),c,g,pt)
    rows=[]
    for p in ([.17] if n==100 else P):
        hist,_=sample(p,n,step,'orbital')
        @lru_cache(None)
        def samples(c,g):return sample_set(hist,c,g)
        for label,r in [('matched',r) for r in q]+[('principal',base),('free',free)]:
            c,g,rs,rt,u=[r[k] for k in ['cut','gamma','rs','rt','u']]
            if label=='matched':
                j,scale,current,pair,zs,zt,b=[r[k] for k in ['Jt','scale','current','pair','zs','zt','b']]
                pt=.17
            else:
                if p!=.17:continue
                j,scale,current,pair,b=J,100,.1,1,0
                pt=r['pt']
                zs=zt=r['z'] if label=='principal' else 0.
            s=mix(mix_width(samples(c,g),b),zs)
            t=mix(tipset(pt,j,c,g),zt)
            es=envelope(axis,r['os'],r['ds'])
            et=envelope(axis,r['ot'],r['dt'])
            h=pair_value(hist,kernel(pt,j,c),rs,rt)[0]
            for w in ([.015] if n==100 else [.015,.020,.025,.030,.035]):
                gain,G,volts=line(s,t,rs,rt,es,et,u,step,voverlap=w)
                gain*=current/.1
                G*=current/.1
                stats=diagnostics(h,gain,G,volts,V,obs)
                gl=G[:,np.rint((.35+low)/step).astype(int)]
                if n==100 and label=='matched':
                    np.testing.assert_allclose([stats['A'],stats['R'],stats['raw'],stats['resistance'],
                                                stats['level']],[r[k] for k in ('A','R','raw','AR','error')],atol=1e-9)
                    np.testing.assert_allclose(gl.mean(0),[r[f'g{i}'] for i in range(4)],atol=1e-10)
                    np.testing.assert_allclose(harmonic(gl),[r[f'a{i}'] for i in range(4)],atol=1e-10)
                rows.append(dict(label=label,scale=int(scale),pair=int(pair),p=p,window=w,**stats,
                               low_error=np.linalg.norm(gl.mean(0)-y)/np.linalg.norm(y),
                               harmonic_error=np.linalg.norm(harmonic(gl)-amp)/2,
                               **{f'g{i}':v for i,v in enumerate(gl.mean(0))},
                               **{f'a{i}':v for i,v in enumerate(harmonic(gl))}))
                if w==.015:
                    print(label,n,scale,pair,p,*[round(float(rows[-1][k]),4) for k in ['A','raw','R','resistance','level','low_error','harmonic_error']],flush=True)
    save(f'matched_test{n}.csv',rows)
if __name__=='__main__':
    tests(100)
    tests(160)
