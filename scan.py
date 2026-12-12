"""Wavevector interpolation and high-energy conductance in the same band model."""
import numpy as np
from bilayer import P,Q,D,uniform,response,solve,save,band

def conductance(st,q,V,H,bias,gamma):
    # Sample spectral function in the large-bias, flat-tip approximation
    def green(sign):
        k=sign*np.pi*q
        e,f=band(st['x']+k,st['y']+k)
        xi=e-st['mu']
        g=st['gap']*f
        z=bias+1j*gamma
        den=z*z-xi*xi-g*g
        return (z+xi)/den,g/den,f
    a,b,f=green(1)
    c,d,h=green(-1)
    change=(a*c-b*d)*V+(a*d+b*c)*H*(f+h)/2
    base=green(0)[0]
    return change.imag.mean()/base.imag.mean()

def run():
    waves=[]
    normal=[]
    for p in P:
        n=320
        st=uniform(n,p)
        gp=(uniform(n,p+1e-5)['g']-uniform(n,p-1e-5)['g'])/2e-5
        for q in np.arange(81)/400:
            R=response(st,q)
            V,S,U,H=solve(st,R,gp)
            waves.append(dict(p=p,q=q,A=S*D,A_M=U*D))
            if q in (0,Q,.15):
                for gamma in [.02,.05,.10]:
                    for bias in [-.35,.25,.30,.35,.4,.45]:
                        eta=conductance(st,q,V*D,H*D,bias,gamma)
                        normal.append(dict(p=p,q=q,gamma=gamma,bias=bias,eta=eta,
                                          A=S*D,normalized=S*D-2*eta))
    save('waves.csv',waves)
    save('same_band.csv',normal)

if __name__=='__main__': run()
