"""Impose the separate Cu/O charge solution on the superconducting calculation."""
import numpy as np
from bilayer import P,save
from projected_cell import ProjectedCell
from intervene import constrained
from transfer import read

def run():
    t=read('training.csv')[-1]
    J,dj,eta=t['J'],t['dj'],t['eta']
    sites=np.genfromtxt('results/orbital_sites.csv',names=True,delimiter=',',dtype=None,encoding='utf8')
    rows=[]
    for key in ['absolute','relative','clipped','strong','long']:
        L,h=(19,2) if key=='long' else (10,1)
        cell=ProjectedCell(152 if L==19 else 160,L,h)
        for p in (P if key=='absolute' else [.12,.17,.21]):
            part=sites[(sites['case']==key)&(sites['p']==p)]
            np.testing.assert_allclose(part['x'],cell.x)
            local=part['p_local']
            A,erra=constrained(cell,J,p,local,dj,eta,1)
            R,errr=constrained(cell,J,p,local,dj,eta,0)
            F,errf=constrained(cell,J,p,np.full_like(local,p),dj,eta,1)
            rows.append(dict(case=key,n=cell.n,L=L,h=h,p=p,D=2*cell.x@local/L,
                             A=A,replay=R,fixed=F,interaction=A-R-F,error=max(erra,errr,errf)))
            print(rows[-1],flush=True)
            save('feedforward.csv',rows)

if __name__=='__main__':run()
