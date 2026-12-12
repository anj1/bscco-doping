"""All nonnegative fixed Cu/O mixtures for the normal-tip ratio."""
import numpy as np
from numpy.polynomial.polynomial import polymul
from transfer import spectrum,read
from charge import area
from bilayer import save

def run():
    x,d=spectrum()
    dist=read('occupation.csv')['distance']
    weights=dist-dist.mean()
    rows=[]
    detail=[]
    for lo,hi in [(.1,.2),(.1,.3),(.2,.3)]:
        a,b=[np.array([[area(x,y,l,r) for y in spec[:2]] for spec in d]) for l,r in [(-hi,-lo),(lo,hi)]]
        assert np.all(b>0)
        terms=[]
        for i in range(4):
            term=a[i]
            for j in range(4):
                if i!=j: term=polymul(term,b[j])
            terms.append(term)
        coeff=weights@np.array(terms)
        scale=np.abs(weights)@np.array(terms)
        rows.append(dict(low=lo,high=hi,**{f'c{i}':v for i,v in enumerate(coeff)},
                         max_relative=max(coeff/scale)))
        for j,(c,o) in enumerate([(1,0),(0,1),(1,2.76)]):
            ratio=(a@[c,o])/(b@[c,o])
            m,center=np.polyfit(dist-2.44,ratio,1)
            detail.append(dict(low=lo,high=hi,channel=['Cu','O','sum'][j],mean=center,A=.14*m/center))
    save('mixtures.csv',rows)
    save('proxy.csv',detail)
if __name__=='__main__': run()
