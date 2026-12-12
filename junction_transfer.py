"""Stress the transfer from a fixed tip to two equally doped electrodes.
The break-junction numbers are summarized only at the group level. They
are not Josephson microscopy, nor do they give the absolute local F(p).
"""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
from fit_junction import read,save,uniform_tip,envelope
from absolute_fit import compose,mix
from projected import uniform
from setpoint import line
from lifetime import contract

def spectrum_gap(h,field,width):
    # Uniform electron spectrum with the same operational peak window as the
    # normal-tip calibration. Interpolate the strongest peaks quadratically.
    w=h.even[0,0]
    n=2*len(w)
    t=np.fft.fftfreq(n)*n*h.step
    rho=np.fft.irfft(np.fft.rfft(w,n)*np.fft.rfft(width/np.pi/(t*t+width**2)),n)[:len(w)]
    peaks=[]
    for sign in [1,-1]:
        keep=(sign*h.energy>.45*field)&(sign*h.energy<1.5*field)
        j=np.flatnonzero(keep&(rho>np.roll(rho,1))&(rho>np.roll(rho,-1)))
        if not len(j):return np.nan
        i=j[rho[j].argmax()]
        peaks.append(h.energy[i]+.5*h.step*(rho[i-1]-rho[i+1])/(rho[i-1]-2*rho[i]+rho[i+1]))
    return 500*(peaks[0]-peaks[1])

def calc(p):
    n=240
    step=.00025
    r=read('absolute_choice.csv')[-1]
    J=read('spectral_fit.csv')[0]['J']
    c,g,rs,rt,u,z=[r[k] for k in ('cut','gamma','rs','rt','u','z')]
    h=uniform_tip(p,J,step,n=n)
    field=uniform(n,p,J)['gap']
    gap=spectrum_gap(h,field,.008)
    S=mix(compose(h,c,g,p),z)
    axis=np.arange(round(.35/step)+1)*step
    es=envelope(axis,r['os'],r['ds'])
    et=envelope(axis,r['ot'],r['dt'])
    Z=2*p/(1+p)
    w=1-1/(1+(h.energy[h.M:]/c)**6)
    s=h.odd[0]*Z
    data=[]
    for kind,t1,t2,b1,b2 in [('frozen',es,et,rs,rt),('two_sample',es,es,rs,rs),('two_tip',et,et,rt,rt)]:
        j=contract(s*(1-b1*w),s[0]*(1-b2*w),step,0)[0]
        gain,v,volts=line(S,S,b1,b2,t1,t2,u,step)
        normal=v[0]/gain[0]
        for V in [.2,.25,.30,.35]:
            plus=normal[round((.35+V)/step)]
            minus=normal[round((.35-V)/step)]
            sym=(plus+minus)/2
            data.append(dict(p=p,kind=kind,V=V,gap=gap,field_meV=1000*field,j=j,
                             plus=plus,minus=minus,product=j/sym if sym>0 else np.nan))
    return data

def run():
    # Average Ic Rn (mV) and gap ranges (meV), Table I of arXiv:cond-mat/9809398.
    groups=[('UD',44,57,4.1,18),('OP',30,40,2.9,14),('OD',15,20,2.4,10)]
    pvals=np.arange(100,331,2)/1000.
    with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as pool:
        rows=[r for item in pool.map(calc,pvals) for r in item]
    save('junction_transfer.csv',rows)
    out=[]
    for kind in ['frozen','two_sample','two_tip']:
        for V in [.2,.25,.30,.35]:
            sub=[r for r in rows if r['V']==V and r['kind']==kind]
            op=np.mean([r['product'] for r in sub if 30<=r['gap']<=40])
            for label,low,high,observed,count in groups:
                q=[r for r in sub if low<=r['gap']<=high]
                if not q:raise RuntimeError((kind,V,low,high))
                a=np.array([r['product'] for r in q])/op
                out.append(dict(kind=kind,V=V,group=label,gap_lo=low,gap_hi=high,
                             mean_mV=observed,n_junction=count,ratio=observed/2.9,
                             models=len(a),finite=np.isfinite(a).sum(),pmin=q[0]['p'],pmax=q[-1]['p'],
                             predicted=a.mean(),lo=a.min(),hi=a.max()))
            print(kind,V,np.round([r['predicted'] for r in out[-3:]],4),flush=True)
    save('break_check.csv',out)
if __name__=='__main__':run()
