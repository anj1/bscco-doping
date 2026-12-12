"""Nonlinear calibration with the LDOS peak observable, then frozen predictions."""
from spectroscopy import scan
from bilayer import save,P
import numpy as np

def run():
    steps=[]
    J,dj=.0703,-.22
    for i in range(5):
        rows=scan(100,10,1,dj,J,training=True)
        g=np.array([r['smooth'] for r in rows])
        a=np.mean([r['Asmooth'] for r in rows])
        err=g-[.037,.055,.047]
        steps.append(dict(step=i,J=J,dj=dj,eta=rows[0]['eta'],gap17=g[0],gap13=g[1],gap15=g[2],
                          mean=err.mean(),rmse=np.mean(err**2)**.5,contrast=a))
        save('training.csv',steps)
        print(steps[-1],flush=True)
        if abs(err.mean())<.00005 and abs(a+.045)<.0002: break
        if i<4:
            J-=err.mean()/1.25
            dj-=(a+.045)/.55
    eta=rows[0]['eta']
    data=[]
    for n,L,h in [(160,10,1),(152,19,2),(228,19,2)]:
        maps={}
        data+=scan(n,L,h,dj,J,frozen=eta,archive=maps)
        save('spectral_fit.csv',data)
        np.save(f'results/maps{n}.npy',np.stack([maps[p] for p in P]))
if __name__=='__main__': run()
