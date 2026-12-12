"""Counterfactuals with the spatial charge fixed or replayed without the lattice drive."""
from projected_cell import ProjectedCell
from projected import uniform,response,observables
from calibrate import P,save,D0,mixture
from transfer import read
import numpy as np

def constrained(cell,J,p,local,dj,eta,drive):
    L=cell.L
    count=L if cell.asymmetric else L//2+1
    st=uniform(cell.n,p,J)
    alpha=1.5*J*(1+dj*cell.x*drive)/(1+local)**2
    def even(v):return v if cell.asymmetric else v[np.minimum(np.arange(L),L-np.arange(L))]
    def evaluate(y,final=False):
        v,c,h=[even(u) for u in y.reshape(3,count)]
        density,bond,m,j,g,addition,*channels=cell.observe(local,c,h,st['mu']-v,alpha,0,drive,final,eta)
        if final:
            cell.channels=np.stack(channels)
            cell.maps=np.stack([density,addition,h,j,g,(j/g)**2])
            return (j/g)**2
        return np.stack([density-local,c-bond,h-4*alpha*m])[:,:count].ravel()
    y=np.stack([local-p,np.full(L,st['chi']),st['gap']*(1+drive*dj*cell.x)])[:,:count].ravel()
    inv=np.diag(np.repeat([.36,.8,1.15],count))
    residual=evaluate(y)
    for it in range(80):
        if max(abs(residual))<3e-8: break
        step=-inv@residual
        y+=step
        new=evaluate(y)
        delta=new-residual
        inv+=np.outer(step-inv@delta,delta)/(delta@delta+1e-30)
        residual=new
    else: raise RuntimeError((cell.n,p,max(abs(residual))))
    sig=evaluate(y,True)
    return 2*cell.x@sig/sig.sum(),max(abs(residual))

def run(n,L,h):
    cell=ProjectedCell(n,L,h)
    train=read('training.csv')[-1]
    J,dj,eta=train['J'],train['dj'],train['eta']
    shift=response(uniform(384,.17,J),0,dJ=dj,force=D0)['shift']
    rows=[]
    for p in P:
        row=cell.run(p,shift,dj,eta,J=J)
        local=cell.maps[0].copy()
        a,e1=constrained(cell,J,p,np.full_like(local,p),dj,eta,1)
        b,e2=constrained(cell,J,p,local,dj,eta,0)
        st=uniform(384,p,J)
        cc=response(st,0,hop=0,force=row['D'])
        au,*_,F=mixture(observables(st,cc),eta)
        rows.append(dict(n=n,q=cell.q,p=p,D=row['D'],A=row['A'],fixed=a,replay=b,
                         interaction=row['A']-a-b,F=F,local=au,err=max(e1,e2)))
        print(rows[-1],flush=True)
    return rows

if __name__=='__main__':
    a=run(100,10,1)
    save('interventions.csv',a)
    save('interventions.csv',a+run(152,19,2))
