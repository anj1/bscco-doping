"""Re-evaluate both junction fits on one independent orbital profile and setpoint."""
import numpy as np
from fit_junction import (read, sample, uniform_tip, pair_basis, pair_value,
                          envelope, measured, save)
from absolute_fit import compose, mix
from setpoint import line, diagnostics

def compare(n=160):
    step=.00025
    V,obs,axis,train=measured(step)
    h,error=sample(.17,n,step,'orbital')
    J=read('spectral_fit.csv')[0]['J']
    trace=dict(V=V,observed=obs,train=train.astype(int))
    table=[]
    for label,name in [('free','junction'),('joint','absolute')]:
        row=read(name+'_choice.csv')[-1]
        pt,c,g,rs,rt,u=[row[k] for k in ('pt','cut','gamma','rs','rt','u')]
        z=0. if label=='free' else row['z']
        tip=uniform_tip(pt,J,step)
        S=mix(compose(h,c,g),z)
        T=mix(compose(tip,c,g,pt),z)
        es=envelope(axis,row['os'],row['ds'])
        et=envelope(axis,row['ot'],row['dt'])
        j=pair_value(h,pair_basis(tip,c),rs,rt)[0]
        for w in [.015,.020,.025,.030,.035]:
            gain,G,volt=line(S,T,rs,rt,es,et,u,step,voverlap=w)
            spec=np.interp(V,volt,G.mean(0))
            diag=diagnostics(j,gain,G,volt,V,obs)
            err=lambda sub:np.linalg.norm((spec-obs)[sub])/np.linalg.norm(obs[sub])
            if w==.015:
                trace[label]=spec
            table.append(dict(fit=label,window=w,residual=error,train=err(train),
                              test=err(~train),**diag))
            print(label,w,*[round(diag[k],5) for k in ['R','A','raw','resistance','level']],round(err(train),5),round(err(~train),5))
    save('comparison.csv',table)
    save('comparison_trace.csv',[dict(zip(trace,v)) for v in zip(*trace.values())])
if __name__=='__main__':compare()
