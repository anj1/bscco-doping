"""Direct lattice drive vs a scalar drive calibrated at uniform reference."""
import numpy as np
from bilayer import uniform,response,DRIVE,P,Q,D,save
from transfer import read

def induced(st,R,gp,shift=0,direct=0):
    # Gap response to an external hopping perturbation plus a scalar offset
    # dDelta = g dM + M g' dp
    total=st['g']*R[1]+st['M']*gp*R[0]
    dg=(total[2]+shift*total[0]+direct*st["M"])/(1-total[1])
    dp,dm,dj=R@np.array([shift,dg,1])
    return np.array([dp,2*dm/st['M'],2*dj/st['J'],dg])

def run(n):
    target=read('charge_sensitivity.csv')['harmonic'][2]
    rows=[]
    calibrated={}
    targets=read("reference.csv")["A"][1:]
    for p in [.17,.12,.14,.16,.19,.21]:
        st=uniform(n,p)
        gp=(uniform(n,p+1e-5)['g']-uniform(n,p-1e-5)['g'])/2e-5
        for q in (0,.1,Q,.15):
            R=response(st,q,DRIVE)
            bare=induced(st,R,gp)
            unit=induced(st,R,gp,1)-bare
            strength=induced(st,R,gp,0,1)-bare
            if q==0 and p==.17:
                # Force uniform charge and equal-time pair response at the reference.
                for j,a in enumerate(targets):
                    calibrated[j]=np.linalg.solve(np.stack([unit,strength],axis=1)[:2],
                                                  np.array([target,a])-bare[:2])
                offset=(target-bare[0])/unit[0]
                scalar=target/unit[0]
            for j,(s,t) in calibrated.items():
                val=bare+s*unit+t*strength
                rows.append(dict(n=n,p=p,q=q,drive=f"joint{j}",offset=s,direct=t,D=val[0],
                                 A_M=val[1],A=val[2],gap=val[3]))
            for label,shift,val in [('bare',0,bare),('matched',offset,bare+offset*unit),
                                    ('scalar',scalar,scalar*unit),
                                    ('fixedD',(D-bare[0])/unit[0],bare+(D-bare[0])/unit[0]*unit)]:
                rows.append(dict(n=n,p=p,q=q,drive=label,offset=shift,direct=0,D=val[0],
                                 A_M=val[1],A=val[2],gap=val[3]))
    return rows
if __name__=='__main__':
    save('structure.csv',run(384)+run(768))
