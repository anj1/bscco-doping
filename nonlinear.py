"""Independent density output for the structural perturbation at finite amplitude."""
from supercell import Cell
from bilayer import uniform, response, DRIVE, P, save
from structure import induced
import numpy as np
import csv

def run(cell,p,shift,strength,scale=1):
    L,n,x=cell.L,cell.n,cell.x
    st=uniform(n,p)
    gp=(uniform(n,p+1e-5)['g']-uniform(n,p-1e-5)['g'])/2e-5
    matrices=[response(st,j/L,DRIVE) for j in range(L//2+1)]
    linear=induced(st,matrices[cell.harm],gp,shift,strength)
    jac=[]
    for j,r in enumerate(matrices):
        rhs=st['g']*r[1]+st['M']*gp*r[0]
        jac.append([r[0,:2] if j==0 else [1.,0.],[-rhs[0],1-rhs[1]]])
    inv=np.linalg.inv(np.array(jac))
    state=np.array([-st['mu']+shift*scale*x,st['gap']+linear[3]*scale*x])
    for it in range(120):
        charge,M,J=cell.observe(*state,amplitude=scale,kelvin=2.1 if n==240 else 0)
        g=st['g']+gp*(charge-p)+strength*scale*x
        # Only the spatially constant potential adjusts to hold the mean density.
        residual=np.array([np.full(L,charge.mean()-p),state[1]-g*M])
        error=abs(residual).max()
        if error<2e-8: break
        step=np.einsum('kij,jk->ik',inv,np.fft.rfft(residual))
        state-=.72*np.fft.irfft(step,n=L)
    else: raise RuntimeError((p,cell.n,error))
    def amp(y): return 2*x@y/L
    return dict(n=n,q=cell.harm/L,p=p,scale=scale,offset=shift,strength=strength,
                iterations=it+1,error=error,D=amp(charge),D_linear=linear[0]*scale,
                A=amp(J**2)/np.mean(J**2),A_linear=linear[2]*scale,
                mean_gap=state[1].mean(),min_gap=state[1].min(),min_g=g.min())

if __name__=='__main__':
    with open('results/structure.csv') as f:
        r=next(t for t in csv.DictReader(f) if t['n']=='768' and t['drive']=='joint1')
    rows=[]
    for n,L,h in [(95,19,2),(100,20,3),(152,19,2),(160,20,3),(228,19,2),(240,10,1)]:
        cell=Cell(n,L,h)
        for p in P:
            for shift,strength in [(0.,0.),(float(r['offset']),float(r['direct']))]:
                rows.append(run(cell,p,shift,strength))
                save('nonlinear.csv',rows)
