"""Stress test using measured defect templates. Tc values only index histograms."""
import numpy as np
from bilayer import save
from projected_cell import ProjectedCell
from intervene import constrained
from transfer import read

def table(name):
    return np.genfromtxt('results/'+name+'.csv',names=True,delimiter=',',dtype=None,encoding='utf8')

def profile(d,tc,phi,depth,degree=4):
    """Each oxygen adds one nominal hole to the exposed plane, vacancy subtracts.
    Exponential Fourier attenuation uses an effective distance, in nm.
    Degree 1 retains just the first harmonic. The 91 K series lacks vacancy data.
    """
    result=np.zeros_like(phi)
    b=d[d['Tc']==tc]
    for kind in np.unique(b['channel']):
        part=b[b['channel']==kind]
        for m in range(1,degree+1):
            amp=np.exp(-m*2*np.pi*depth/2.6)*.38**2*(-1 if kind=='vacancy' else 1)
            result+=amp*2*(np.cos(m*(phi[:,None]-part['phi']))@part['density'])/20
    return result

def run(n=80):
    data=table('defect_bins')
    sites=table('orbital_sites')
    sites=sites[sites['case']=='absolute']
    t=read('training.csv')[-1]
    cell=ProjectedCell(n,10,1,asymmetric=True)
    phi=np.arange(10)*2*np.pi/10
    def harmonics(y):
        return np.array([cell.x,np.sin(phi)])@y/5
    rows=[]
    for tc in [55,68,82,91]:
        for depth,degree in [(.30,4),(.30,1),(0.,1)]:
            delta=profile(data,tc,phi,depth,degree)
            for p in [.12,.17,.21]:
                local=sites[sites['p']==p]['p_local']+delta
                assert local.min()>.04 and abs(local.mean()-p)<1e-10
                d,b=harmonics(local)
                vals=dict(n=n,Tc=tc,p=p,depth=depth,degree=degree,D=d,Bcharge=b,
                          minimum=min(local),maximum=max(local))
                for drive,label in [(1,'full'),(0,'replay')]:
                    a,e=constrained(cell,t['J'],p,local,t['dj'],t['eta'],drive)
                    signal=cell.maps[5]
                    aa,bb=harmonics(signal)/signal.mean()
                    assert abs(a-aa)<1e-12
                    vals[label]=a
                    vals['B_'+label]=bb
                    vals['error_'+label]=e
                    vals['charge_error_'+label]=max(abs(local-cell.maps[1]))
                rows.append(vals)
                save(f'defect_test{n}.csv',rows)
                print(tc,depth,degree,p,*[round(vals[k],5) for k in ['D','Bcharge','full','B_full','replay']],flush=True)
    return rows

if __name__=='__main__':
    import sys
    run(int(sys.argv[1]) if len(sys.argv)>1 else 80)
