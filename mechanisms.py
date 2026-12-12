"""Switch three drives independently. Separate pair, conductance and gap effects."""
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from functools import lru_cache
import numpy as np
from protocol_model import (P,ProjectedCell,constrained,Histogram,uniform_tip,read,pair_basis,
                            pair_value,envelope,compose,mix,table,line,save)
def one(config):
    n,charge,hop,exchange=config
    step=.00025
    r=read('absolute_choice.csv')[-1]
    J,dj=read('training.csv')[-1][['J','dj']]
    pt,c,g,rs,rt,u,z=[r[k] for k in ['pt','cut','gamma','rs','rt','u','z']]
    tip=uniform_tip(pt,J,step)
    T=mix(compose(tip,c,g,pt),z)
    K=pair_basis(tip,c)
    axis=np.arange(round(.35/step)+1)*step
    es=envelope(axis,r['os'],r['ds'])
    et=envelope(axis,r['ot'],r['dt'])
    sites=table('orbital_sites')
    cell=ProjectedCell(n,10,1)
    x=cell.x
    def harmonic(y):return 2*x@y/y.sum()
    def first(y):return 2*x@y/len(y)
    if not hop:cell.drive.fill(0.)
    rows=[]
    for p in P:
        local=sites[(sites['p']==p)&(sites['case']=='absolute')]['p_local'].copy()
        if not charge:local.fill(p)
        hist=Histogram(10,step)
        hist.phase_coordinate=x if (hop or exchange) else np.zeros_like(x)
        cell.collect=hist.collect
        _,err=constrained(cell,J,p,local,dj*exchange,0,int(hop or exchange))
        hist.normalize(len(cell.e))
        S=mix(compose(hist,c,g),z)
        j=pair_value(hist,K,rs,rt)[0]
        gain,G,volts=line(S,T,rs,rt,es,et,u,step)
        norm=G[:,-1]/gain
        sig=(j/norm)**2
        assert min(j)>0 and min(norm)>0
        # L1 and L2 resolve the signed log contrast with exact additivity.
        l1=first(np.log(j**2))
        l2=-first(np.log(norm**2))
        np.testing.assert_allclose(l1+l2,first(np.log(sig)),atol=4e-14)
        rows.append(dict(n=n,p=p,charge=charge,hop=hop,exchange=exchange,
                         A=harmonic(sig),bare_pair=harmonic(j**2),G=harmonic(norm),
                         gap=harmonic(cell.maps[2]),raw=harmonic((j*gain)**2),
                         resistance=harmonic(1/G[:,-1]),Lpair=l1,Lnormal=l2,L=l1+l2,
                         mean_pair=j.mean(),mean_N=norm.mean(),mean=sig.mean(),
                         mean_gap=cell.maps[2].mean(),residual=err))
    return rows
def run():
    tasks=[(160,*vals) for vals in product([0,1],repeat=3)]
    with ProcessPoolExecutor(5,mp_context=mp.get_context('fork')) as pool:
        rows=[]
        for data in pool.map(one,tasks):
            rows.extend(data)
            print(*[data[0][k] for k in ['charge','hop','exchange']],
                  np.round([[v[k] for k in ['A','Lpair','Lnormal','gap']] for v in data[::5]],5),flush=True)
    save('mechanisms.csv',rows)
    # Average marginal effects over all orderings (Shapley values).
    assigned=[]
    for p in P:
        vals={(r['charge'],r['hop'],r['exchange']):r for r in rows if r['p']==p}
        for key in ['A','Lpair','Lnormal','L','gap']:
            cost=np.stack([vals[q][key] for q in product([0,1],repeat=3)]).reshape(2,2,2)
            factors=[]
            for i in range(3):
                contributions=np.diff(cost,axis=i).reshape(2,2)
                factors.append(np.sum(contributions*np.array([[2,1],[1,2]]))/6)
            np.testing.assert_allclose(sum(factors),cost[1,1,1]-cost[0,0,0],atol=1e-12)
            assigned.append(dict(p=p,observable=key,charge=factors[0],hop=factors[1],exchange=factors[2],
                               total=cost[1,1,1],baseline=cost[0,0,0]))
    save('marginal.csv',assigned)
if __name__=='__main__':run()
