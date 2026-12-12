"""Test whether the setpoint dependence can explain the raw-channel mismatch.
The new parameter is trained on R only. It does not enter charge or pairing.
"""
from fit_junction import (sample,pair_basis,pair_value,read,save,uniform_tip,envelope,
                          measured,P,waves)
from absolute_fit import compose,mix
from setpoint import line,diagnostics
from redistribution import sideband
import numpy as np

def run(n):
    step=.00025 if n==160 else .0005
    r=read('absolute_choice.csv')[-1]
    V,y,axis,_=measured(step)
    J=read('spectral_fit.csv')[0]['J']
    pt,c,g,rs,rt,u,z=[r[k] for k in ['pt','cut','gamma','rs','rt','u','z']]
    tip=uniform_tip(pt,J,step)
    T=mix(compose(tip,c,g,pt),z)
    K=pair_basis(tip,c)
    es=envelope(axis,r['os'],r['ds'])
    et=envelope(axis,r['ot'],r['dt'])
    x=-np.cos(2*np.pi*np.arange(10)/10)
    rows=[]
    target=[]
    data=np.genfromtxt('results/digitized.csv',names=True,encoding='utf8',dtype=None,delimiter=',')
    target=float(data[(data['panel']=='R')&(data['common']==1)&(data['trim']==0)&(data['width']==.15)]['A'][0])
    bands=[]
    def amp(v):return 2*x@v/v.sum()
    for p in [.17,.12,.14,.16,.19,.21]:
        sample_hist,error=sample(p,n,step,'orbital')
        j=pair_value(sample_hist,K,rs,rt)[0]
        def at(b,label):
            width=g*(1+b*x)[None,:,None]
            S=mix(compose(sample_hist,c,width),z)
            gain,G,volts=line(S,T,rs,rt,es,et,u,step)
            stats=diagnostics(j,gain,G,volts,V,y)
            return dict(p=p,b=b,label=label,**stats),S
        if p==.17:
            lo,hi=-.60,.60
            a=at(lo,'fit')[0]['resistance']-target
            b=at(hi,'fit')[0]['resistance']-target
            if a*b<=0:
                for _ in range(13):
                    m=(lo+hi)/2
                    q=at(m,'fit')[0]['resistance']-target
                    if a*q<=0:hi=m
                    else:lo,a=m,q
                fitted=(lo+hi)/2
            else: fitted=lo if abs(a)<abs(b) else hi
            print(n,'R target',target,'width coefficient',fitted,flush=True)
        for b,label in [(0,'base'),(fitted,'fit'),(-.2,'minus'),(.2,'plus')]:
            row,S=at(b,label)
            rows.append(row)
            if label!='base':continue
            # Hold the mean band scale fixed. Only occupied spatial shifts change.
            Z=sample_hist.even[0].sum(1)
            for shift in [0.,.09,.179]:
                S2=dict(S)
                v,d,w=S[-1]
                diff=sideband(Z,x,axis,shift)-sideband(Z,x,axis,.179)
                correction=np.array([diff[0],-diff[1]])
                S2[-1]=(v+correction,d,w)
                gain,G,volts=line(S2,T,rs,rt,es,et,u,step)
                neg,pos=G[:,0],G[:,-1]
                a=amp((j*gain/neg)**2)
                b=amp((j*gain/pos)**2)
                mean=amp((j*gain)**2/(neg*pos))
                occupied=waves(S2[-1],es,rs)[0][0]
                unoccupied=waves(S2[1],es,rs)[0][0]
                cut=(axis>=.10)&(axis<=.30)
                # High-voltage normal contact, unfiltered for this second diagnostic
                ratio=np.trapezoid(occupied[:,cut],axis=1)/np.trapezoid(unoccupied[:,cut],axis=1)
                bands.append(dict(p=p,shift=shift,negative=a,positive=b,geometric=mean,
                                  ratio=ratio.mean(),ratio_A=amp(ratio),minG=min(neg)))
    save(f'width{n}.csv',rows)
    save(f'polarity{n}.csv',bands)
if __name__=='__main__':
    import sys
    run(int(sys.argv[1]) if len(sys.argv)>1 else 160)
