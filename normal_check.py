"""Check a W-tip proxy using the spectral fit and no Josephson filter."""
import numpy as np
from predictions import spectrum
from projected import uniform,response,save,P
from transfer import read

def run():
    fit=read('spectral_fit.csv')[0]
    # Get values by figure labels, since panels contain both strings and numbers.
    data=np.genfromtxt('results/edges.csv',names=True,dtype=None,encoding='utf8',delimiter=',')
    d=data[data['cycles']==7]
    shift=d['cos_signed'][d['channel']=='occupied20'][0]

    rows=[]
    for p in P:
        st=uniform(192,p,fit['J'])
        r=response(st,.1,fit['offset'],fit['dj'])
        zero=response(st,.1,force=0,dJ=fit['dj'])
        for shape,displacement in [(3,shift),(3,.1456),(2,shift),(4,shift),(3,0)]:
            def at(r):
                return list(spectrum(st,r,energy=displacement,shape=shape))[6:]
            for a,b in zip(at(r),at(zero)):
                derivative=(a['A']-b['A'])/a['D']
                target=d[d['channel']==f"ratio{a['low']}_{a['high']}"][0]
                estimate=(target['fraction']-b['A'])/derivative
                rows.append(dict(**a,structural=b['A'],derivative=derivative,
                              measured=target['fraction'] if p==.17 else '',
                              inferred=estimate if p==.17 else ''))
    save('inversion.csv',rows)

if __name__=='__main__': run()
