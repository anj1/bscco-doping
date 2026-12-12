"""A spinful one-electron continuum control for the readout algorithm.

The periodic zero-mode convention gives a uniform compensating background.
There is no second electron. All thermal transverse momenta and all momenta
beyond the propagated chain are covered by analytic and ball bounds. Bias
and time are in units of the first free excitation and its inverse. This
finite-time calibration is deliberately not a superconducting junction.
"""
from collections import defaultdict
from flint import acb,acb_mat,arb,ctx
from functools import lru_cache
from pathlib import Path
from instrument import (Sweep,phases,decision,positive,real,transfer,normsq,
                        checked,Unresolved)
from enclosure import expectation,adj,integrated_gram,plus_error,slope_by_stencil
from coulomb_gate import orbital
import json

class ChargePulse:
    def __init__(self,K,amplitude,time='3.10',L='50',c='137.036',beta='150000'):
        self.K=K
        self.amplitude=positive(real(amplitude),'gate amplitude')
        self.time=positive(real(time),'gate length')
        p=2*arb.pi()/real(L)
        c=real(c)
        self.e1=orbital(1,p,c)[2]
        self.h0=acb_mat(K+1,K+1)
        self.charge=acb_mat(K+1,K+1)
        for i in range(K+1):
            a,b,e=orbital(i,p,c)
            x,y,_=orbital(i+1,p,c)
            self.h0[i,i]=e/self.e1
            weight=(a*x+b*y)/2
            if i==0:weight*=arb(2).sqrt()
            if i<K:self.charge[i,i+1]=self.charge[i+1,i]=weight*self.amplitude
            else:self.edge=weight*self.amplitude
        # E_j >= ||j||_infty E1. Spin degeneracy cancels in this ratio.
        t=(-real(beta)*self.e1).exp()
        self.excited=(24*t*(1+t)/(1-t)**3+2*t/(1-t)).upper()
        self.amplitude_bound=arb(0)
        self.max_leak=arb(0)
        self._eval=lru_cache(None)(self._eval)

    def _eval(self,k):
        x=real(k)
        H=self.h0-self.charge*x
        # Duhamel plus Cauchy-Schwarz in time. Only the outermost
        # momentum couples to the omitted space.
        R=acb_mat(self.K+1,self.K+1)
        R[self.K,self.K]=normsq(x*self.edge)
        U,W=integrated_gram(H,R,self.time)
        assert W[0,0].imag.contains(0)
        rms=checked(W[0,0].real.upper().sqrt(),'Duhamel error')
        self.max_leak=max(self.max_leak,(self.time*rms).upper())
        q=(adj(U)*self.charge*U)[0,0]
        assert q.imag.contains(0)
        # The initial cosine vanishes identically, in each momentum state.
        centre=q.real/self.time
        radius=2*self.amplitude*(rms+self.excited/self.time)
        self.amplitude_bound=max(self.amplitude_bound,radius.upper())
        return plus_error(centre,radius)

    def current(self,v):
        # Translation by half a period changes both V and Q to their negatives.
        from fractions import Fraction
        if not isinstance(v,Fraction):raise TypeError('Bias must be an exact Fraction')
        if not v:return arb(0)
        return self._eval(v) if v>0 else -self._eval(-v)

    def conductance(self,v,h):
        return slope_by_stencil(self.current(v+h),self.current(v-h),real(h),self.time,
                                self.amplitude,self.amplitude/self.time)

def site(parameters):
    from fractions import Fraction as F
    ctx.prec=200
    K,j=parameters
    x=phases(10)[j]
    c=ChargePulse(K,1+3*x/100)
    grid=[F(i,100) for i in range(1,121)]
    Y=[c.current(q) for q in grid]
    peak=Sweep(grid,Y,[-y for y in Y],0).certify(depth=27)
    # The retained, registered overlap is identical in this calibration.
    # Fit a quadratic on both sides, excluding the centre.
    win=[F(i,100) for i in [8,12,16,20,24,28,32]]
    step=F(1,10000)
    low=[(v,c.conductance(v,step)) for v in win]
    data=dict(shell=K,phase=j,x=x,E1=c.e1,lambda_gate=c.amplitude,excited=c.excited,
              g0=peak.g0,width=peak.width,background=peak.nuisance,im=peak.im,
              rel_residual_upper=(peak.loss.upper()/(2*sum(v*v for v in Y))).sqrt().upper(),
              visited=peak.visited,kept=peak.kept)
    for i in (165,190):
        G=c.conductance(F(i,100),step)
        R=transfer(low,low,G)
        data['G'+str(i)]=G
        data['P'+str(i)]=peak.g0*R**2
        data['aux'+str(i)]=peak.im*R**2
    data.update(leakage=c.max_leak,current_radius=c.amplitude_bound)
    return data

def packed(job):
    out={}
    for k,v in site(job).items():
        if isinstance(v,arb):
            text=v.str(62,more=True)
            if not arb(text).contains(v):raise ArithmeticError('Serialization')
            out[k]=text
        else:out[k]=v
    return out

def run(shells=(12,14)):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    ctx.prec=200
    data=[]
    for K in shells:
        params=[(K,j) for j in range(6)]
        with ProcessPoolExecutor(6,mp_context=mp.get_context('fork')) as pool:records=list(pool.map(packed,params))
        unique=[{k:arb(v) if isinstance(v,str) else v for k,v in d.items()} for d in records]
        row=dict(sites=[{k:str(v)for k,v in d.items()} for d in unique])
        grid=unique+unique[-2:0:-1]
        for field in ('P165','P190','aux165','aux190'):
            d=decision([site[field]for site in grid],minimum='0.05')
            row[field]={k:str(v) for k,v in vars(d).items()}
            print(K,field,d.S.str(6),d.A.str(6),d.verdict,flush=True)
        print('max leakage',max(q['leakage'] for q in unique).str(7),flush=True)
        data.append(row)
    (Path(__file__).resolve().parent/'data/null_channel.json').write_text(json.dumps(data,indent=2)+'\n')
if __name__=='__main__':run()
