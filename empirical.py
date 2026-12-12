"""Alternate closure enforcing the measured near-constant spectral harmonic."""
import numpy as np
from spectroscopy import gapmap
from projected_cell import ProjectedCell
from projected import uniform,save,P
from transfer import read
from intervene import constrained

def fit(cell,p,J,shift,goal=-.045):
    scale=uniform(cell.n,p,J)['gap']
    def solve(dj):
        row=cell.run(p,shift,dj,0,J=J)
        e=gapmap(cell,scale,.008)
        if not np.isfinite(e).all():raise ValueError((cell.n,p,dj))
        return 2*cell.x@e/e.sum()-goal,row,e.mean()
    lo,hi=-.30,-.03
    a,_,_=solve(lo)
    b,_,_=solve(hi)
    if not a<0<b: raise ValueError((p,a,b))
    for _ in range(12):
        mid=np.clip(lo-a*(hi-lo)/(b-a),lo+.1*(hi-lo),hi-.1*(hi-lo))
        m,row,gap=solve(mid)
        if abs(m)<.0003: break
        if m<0: lo,a=mid,m
        else: hi,b=mid,m
    return row,mid,gap,m+goal

def run(n=100):
    train=read('training.csv')[-1]
    J=train['J']
    shift=read('spectral_fit.csv')[0]['offset']
    cell=ProjectedCell(n,10,1)
    cell.spectra=True
    rows=[]
    def amp(y):return 2*(y@cell.x)/y.sum(-1)
    for p in [.17,.12,.14,.16,.19,.21]:
        row,dj,gap,agap=fit(cell,p,J,shift)
        j0,g0,j1,g1=cell.channels
        if p==.17:
            t=np.linspace(0,1,10001)[:,None]
            eta=float(t[np.argmin(abs(amp((((1-t)*j0+t*j1)/((1-t)*g0+t*g1))**2)-.119)),0])
        j=(1-eta)*j0+eta*j1
        g=(1-eta)*g0+eta*g1
        local=cell.maps[0]
        a,_=constrained(cell,J,p,np.full_like(local,p),dj,eta,1)
        b,_=constrained(cell,J,p,local,dj,eta,0)
        rows.append(dict(n=n,p=p,J=J,dj=dj,shift=shift,eta=eta,peak=gap,Apeak=agap,D=row['D'],
                         A=amp((j/g)**2),Araw=amp(j**2),AN=amp(g),fixed=a,replay=b))
        save(f'empirical{n}.csv',rows)

if __name__=='__main__':
    for n in [100,160]: run(n)
