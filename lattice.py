"""Measure supermodulation in reciprocal Cu lattice units from Fig. 4b alone."""
import numpy as np
from bilayer import save

def lattice(topo):
    n=len(topo)
    x=np.arange(n)/n
    rows=[]
    for alpha in [0,1,2]:
        taper=np.hanning(n)**alpha
        t=(topo-topo.mean())*taper[:,None]*taper[None,:]
        def locate(fx,fy,half):
            grid=np.arange(-half,half+.01,.05)
            X=fx+grid
            Y=fy+grid
            power=abs(np.exp(-2j*np.pi*Y[:,None]*x)@t@np.exp(-2j*np.pi*x[:,None]*X))
            j,i=np.unravel_index(np.argmax(power),power.shape)
            return np.array([X[i],Y[j]])
        mod=locate(0,7.5,1.5)
        g1=locate(36,36,3)
        g2=locate(-36,36,3)
        q=np.linalg.solve(np.stack([g1,g2],axis=1),mod)
        rows.append(dict(taper=alpha,mx=mod[0],my=mod[1],g1x=g1[0],g1y=g1[1],
                         g2x=g2[0],g2y=g2[1],qx=q[0],qy=q[1],qmean=q.mean()))
    save('lattice.csv',rows)
