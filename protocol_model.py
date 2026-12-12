"""Transfer the separately solved charge profile into a fully normalized two-electrode model."""
import numpy as np
from bilayer import P,save
from projected_cell import ProjectedCell
from intervene import constrained
from contact import Histogram,uniform_tip
from fit_junction import measured,read,pair_basis,pair_value,envelope
from absolute_fit import compose,mix
from setpoint import line
from defect_test import table,profile

def evaluate(config,*,profile_table=None,fillings=None):
    n,L,h,key,kind=config
    step=.00025
    r=read('absolute_choice.csv')[-1]
    J,dj=read('training.csv')[-1][['J','dj']]
    pt,c,g,rs,rt,u,z=[r[k] for k in ['pt','cut','gamma','rs','rt','u','z']]
    tip=uniform_tip(pt,J,step)
    tip.vmax=.4
    T=mix(compose(tip,c,g,pt),z)
    K=pair_basis(tip,c)
    axis=np.arange(round(.40/step)+1)*step
    es=envelope(axis,r['os'],r['ds'])
    et=envelope(axis,r['ot'],r['dt'])
    kinetic=key.startswith('kinetic_') or key.startswith('bare_')
    sites=table('kinetic_sites' if kinetic else 'orbital_sites') if profile_table is None else profile_table
    site_case=key.split('_',1)[-1] if kinetic else key
    column='raw_p' if key.startswith('bare_') else 'p_local'
    cal=read('empirical160.csv')
    defects=table('defect_bins')
    cell=ProjectedCell(n,L,h,asymmetric=kind.startswith('defect'))
    x=cell.x
    sine=np.sin(2*np.pi*np.arange(L)*h/L)
    rows=[]
    maps=[]
    summary=[]
    def frac(y):return 2*x@y/y.sum()
    if fillings is None:
        fillings=P if kind in ['full','replay','fixed','matched'] else [.12,.17,.21]
    for p in fillings:
        local=sites[(sites['p']==p)&(sites['case']==site_case)][column].copy()
        if kind=='fixed':local.fill(p)
        if kind=='matched':dj=cal[cal['p']==p]['dj'][0]
        if kind.startswith('defect'):
            phi=np.arange(L)*2*np.pi/L
            local+=profile(defects,int(kind[6:]),phi,.30,4)
        hist=Histogram(L,step)
        hist.vmax=.40
        hist.phase_coordinate=np.zeros_like(x) if kind=='replay' else x
        cell.collect=hist.collect
        a,err=constrained(cell,J,p,local,dj,0,int(kind!='replay'))
        hist.normalize(len(cell.e))
        S=mix(compose(hist,c,g),z)
        j=pair_value(hist,K,rs,rt)[0]
        gain,G,volts=line(S,T,rs,rt,es,et,u,step)
        take=lambda V:G[:,round((.40+V)/step)]
        g350=take(.35)
        sig=(j*gain/g350)**2
        y=x@sig/(abs(x)@sig)
        result=dict(n=n,L=L,h=h,charge=key,case=kind,p=p,D=x@local*2/L,Bd=sine@local*2/L,
                    A=frac(sig),B=2*sine@sig/sig.sum(),R=(1000/g350).mean(),AR=frac(1/g350),
                    slope=frac((gain*j)**2),G=g350.mean(),mean=sig.mean(),critical=y,
                    error=err,sum_error=max(abs(local-cell.maps[1])))
        summary.append(result)
        for V in [.30,.325,.35,.375,.40,-.30,-.325,-.35,-.375,-.40]:
            gv=take(V)
            rows.append(dict(n=n,charge=key,case=kind,p=p,V=V,G=gv.mean(),minimum=gv.min(),
                             A=frac((j*gain/gv)**2) if min(gv)>0 else float('nan')))
        maps.append(np.stack([local,cell.maps[1],cell.maps[2],gain*j,g350,sig]))
    if key=='absolute' and kind in ['full','replay','fixed']:
        np.save(f'results/cell_{kind}.npy',np.stack(maps))
        if kind=='full':
            curve=read('homogeneous.csv')
            sub=curve[curve['n']==320]
            targets=np.stack(maps)
            targets[:,5]=np.interp(targets[:,0],sub['p'],sub['F'])
            np.save('results/cell_local.npy',targets)
    return rows,summary

def run():
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    configs=[(160,10,1,'absolute',q) for q in ['full','fixed','replay','matched']]
    configs+=[(152,19,2,'long','full')]
    configs+=[(100,10,1,q,'full') for q in ['relative','clipped','unscaled','strong']]
    configs+=[(100,10,1,'absolute',f'defect{k}') for k in [55,68,82,91]]
    rows=[]
    summary=[]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as pool:
        for group,vals in pool.map(evaluate,configs):
            rows.extend(group)
            summary.extend(vals)
            print(vals[0]['charge'],vals[0]['case'],*[round(float(q['A']),6) for q in vals],flush=True)
            save('protocol.csv',summary)
            save('normalization.csv',rows)
if __name__=='__main__':run()
