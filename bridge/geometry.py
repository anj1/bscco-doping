"""Cu2O9 quantum region and neutral, reflection-symmetric Evjen embedding."""
if __name__ == '__main__':
    from bridge_limits import cap_memory
    cap_memory()

from microscopic.structures import ROOT,parse
from itertools import product
from collections import Counter
import numpy as np

ION={'Bi':3,'Sr':2,'Ca':2,'Cu':2,'O':-2}

def environment(index, extent=3):
    # Cartesian origin at the midpoint of two nearest Cu in the upper plane.
    cell,atoms=parse(next((ROOT/'inputs').glob(f'Apical{index}_*.cif')))
    unit=np.array(list(map(float,cell)))/[2,2,1]
    base=[(a,2*float(x),2*float(y)-.5,float(z)-.5)
          for (x,y,z),a in atoms.items() if x<.5 and y<.5]
    assert len(base)==15 and sum(ION[a] for a,*r in base)==0
    z0=next(z for a,x,y,z in base if a=='Cu' and z>0)
    quantum=[]
    charges=[]
    limits=np.array([extent,extent,max(1,(extent+1)//2)])
    for a,x,y,z in base:
        for d in product(*(range(-m-1,m+2) for m in limits)):
            r=np.array([x,y,z])+d
            if np.any(abs(r)>limits+.5):continue
            R=(r-[0,0,z0])*unit
            on_axis=abs(r[0])==.5 and r[1]==0
            if ((a=='Cu' and on_axis and abs(R[2])<.2) or
                (a=='O' and ((on_axis and 2<R[2]<3) or
                    (abs(R[2])<.3 and abs(r[0]) + abs(r[1]) <=1 and abs(r[1])<=.5)))):
                quantum.append((a,R))
            else:
                charges.append((*R,ION[a]*.5**int(sum(abs(r)==limits+.5))))
    quantum.sort(key=lambda k:(k[0],k[1][2],np.linalg.norm(k[1]),*k[1]))
    assert Counter(a for a,r in quantum)=={'Cu':2,'O':9}
    assert abs(quantum[2][1][0])<1e-8 and abs(quantum[2][1][1])<1e-8
    Q=np.array(charges)
    assert Q[:,3].sum()==14
    assert max(abs(Q[:,:3].T@Q[:,3]+sum(ION[a]*r for a,r in quantum)))<2e-8
    return quantum,Q[:,:3],Q[:,3]

if __name__=='__main__':
    for i in range(1,5):
        qm,xyz,z=environment(i)
        print(i,len(z),qm[-1][1])
    print(qm)

