"""Full conductance recalculation with nonlinear kinetic charge and controls."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
from protocol_model import evaluate
from orbital import Archive,lindhard
from defect_test import table
from bilayer import P,save

def compare():
    a=Archive()
    x=-np.cos(2*np.pi*np.arange(10)/10)
    mix=a.spatial(2.44+.14*x,'piecewise')
    inputs=table('kinetic_sites')
    base=table('orbital_sites')
    out=[]
    for p in P:
        q=inputs[(inputs['case']=='fine')&(inputs['p']==p)]['p_local']
        b=base[(base['case']=='absolute')&(base['p']==p)]['p_local']
        chi=lindhard(p,10,320,.010)
        v=p-q
        shift=np.fft.irfft((1/chi-1/chi[0])*np.fft.rfft(v))
        limit=5-p
        lo,hi=-.10,.21
        for _ in range(52):
            u=(lo+hi)/2
            w=a.occupation(mix,u-shift,1.38)[0].sum(1)
            if w.mean()<limit:lo=u
            else:hi=u
        defect=np.linalg.norm(w-limit-v)
        gap=abs(x@(q-b))/5
        dk=defect/((1-.255)*np.sqrt(5))
        assert gap<=dk+1.e-12
        out.append(dict(p=p,base=x@b/5,kinetic=x@q/5,difference=gap,profile_norm=np.linalg.norm(q-b),
                        maxdiff=max(abs(q-b)),defect=defect,estimate=dk))
    save('kinetic_gap.csv',out)
    print('maxima',*[max(r[k] for r in out) for k in ['difference','maxdiff','estimate']],flush=True)
def run():
    compare()
    jobs=[(160,10,1,key,kind) for key,kind in [('kinetic_fine','full'),('kinetic_fine','replay'),
              ('bare_fine','full'),('bare_no_onsite','full')]]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as pool:
        rows=[]
        for _,group in pool.map(evaluate,jobs):
            rows.extend(group)
            print(group[0]['charge'],group[0]['case'],np.round([r['A'] for r in group],6),flush=True)
    save('kinetic_test.csv',rows)
if __name__=='__main__':run()
