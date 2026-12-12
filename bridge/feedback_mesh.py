"""Momentum mesh, registration period and low-bias fit sensitivity.

These are independent binned FFT checks. None extends the interval
enclosures to another mesh or to a continuous Brillouin zone.
"""
if __name__=='__main__':
    from bridge_limits import cap_memory
    cap_memory()

from functools import lru_cache
import argparse
import numpy as np

from aperture import Sample, Tip, PA, evaluate, apertures
from coherent import harmonic
from feedback_bound import FITS
from feedback_check import fit_weights
from removal import supplement, dressed
from response_model import drive_by_name, save
from wannier import surface


@lru_cache(maxsize=3)
def probes(step):
    n=round(.075/step)
    axis=step*np.arange(-n,n+1)
    return np.vstack([fit_weights(axis,*f) for f in FITS])*step


def study(n,nt,L=10,h=1,step=.0000625,p=.17,model_name='ligand3'):
    model=drive_by_name(model_name)
    areas={'cross':apertures()['cross']}
    t=Tip(model.J,nt,step,areas)
    tip=dressed(t,supplement(t,'plaquette'))
    sample=Sample(model,p,n,L,h)
    x=sample.x
    for iz in (59,65,71):
        z=evaluate(sample,tip,surface(iz),areas)['cross']
        feed=z.at(.015,.001)
        G=z.at(.35,.02,True)
        k=round(.075/step)
        l=round(.75/step)
        coeffs=probes(step)@z.current[:,l-k:l+k+1].T
        a,b=coeffs[:2]
        header=dict(model=model_name,p=p,L=L,h=h,n=n,nt=nt,step=step,iz=iz,
                    mean_feed_pA=PA*feed.mean(),mean_G=G.mean(),mean_j=z.j.mean(),
                    min_feed=feed.min(),min_G=G.min(),min_a=a.min())
        if min(G)>0:
            header['A_direct']=harmonic(x,(z.j/G)**2)
        if min(feed)>0:
            header['raw']=harmonic(x,(z.j/feed)**2)
        for (win,width),(c,d) in zip(FITS,coeffs.reshape(-1,2,L),strict=True):
            T=b+(G-d)*a/c
            row=dict(**header,window_mv=win,sigma_mv=width,min_c=c.min(),min_T=T.min())
            if min(T)>0 and min(c)>0 and min(feed)>0 and min(a)>0:
                R=10000*feed/T
                row.update(A=harmonic(x,(z.j/T)**2),R_Mohm=R.mean(),AR=harmonic(x,R))
            yield row


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extended',action='store_true')
    args=parser.parse_args()
    tests=[(160,640),(320,640),(320,1280),(480,1280),(160,1280),(304,1280,19,2)]
    if args.extended:
        tests.extend([(640,1920),(480,1920),(456,1920,19,2),(760,1920,19,2),(800,1920)])
    rows=[]
    for spec in tests:
        print(spec,flush=True)
        values=list(study(*spec))
        print([(q['iz'],q.get('A'),q.get('R_Mohm')) for q in values
               if q['window_mv']==25 and q['sigma_mv']==1],flush=True)
        rows.extend(values)
    save('feedback_mesh'+('_extended' if args.extended else '')+'.csv',rows)
