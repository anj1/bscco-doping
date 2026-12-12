"""Convert four electronic calculations into a fixed structural perturbation."""
from bridge_output import atomic_file, save_npz
import csv,json
from functools import lru_cache
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from geometry import environment
from bilayer import P,band,DRIVE
from projected import uniform
from orbital import Archive,solve
from projected_cell import ProjectedCell
from intervene import constrained
from contact import Histogram,uniform_tip

HOME=Path(__file__).resolve().parent
OUT=HOME/'results'
TMP=Path('/tmp/bispectral')
TMP.mkdir(exist_ok=True)

def save(name,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with atomic_file(OUT/name, newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys,lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

@dataclass(frozen=True)
class Drive:
    name:str
    J:float
    dJ:float # fractional coefficient multiplying x on each site

def slope(name,d,j):
    d,j=np.asarray(d),np.asarray(j)
    x=d-d.mean()
    beta=x@(j-j.mean())/(x@x)
    mean=j.mean()+beta*(2.44-d.mean())
    assert mean>0
    return Drive(name,float(mean),float(.14*beta/mean))

def series(n=2,embedding=2,apical=False,basis='def2-svp',rel=True,extent=3):
    data=[]
    for i in range(1,5):
        tag=f'{i}_{extent}_{basis}_{int(rel)}_{int(apical and i!=3)}_0_{embedding}_cas{n}_1'
        row=json.loads((OUT/(tag+'.json')).read_text())
        p=OUT/(tag+'_proof.json')
        if p.exists():
            v=json.loads(p.read_text())['sizes'][-1]
            row.update(J73=(v['low_eV']+v['high_eV'])/2)
        data.append(row)
    return data

def cluster_drive(n=2,key='Jpt',**kw):
    a=series(n,**kw)
    return slope('cas'+str(n)+key,[q['d'] for q in a],[q[key] for q in a])

MODELS = ('cas2Jpt', 'natural3', 'cas2J73', 'cas2J', 'cas3Jpt', 'ligand3', 'natural3_common',
          'cas2Jpt_cc', 'cas2Jpt_apical', 'cas2Jpt_radial')


def drive_by_name(name):
    """Keep each electronic control in a distinct output namespace."""
    if name == 'natural3':
        data = [json.loads((OUT/f'{i}_natural3.json').read_text()) for i in range(1, 5)]
        return slope(name, [q['d'] for q in data], [q['Jpt'] for q in data])
    if name in ('ligand3', 'natural3_common'):
        base = '3_def2-svp_1_0_0_2_cas3_1_fixed_ligand' if name=='ligand3' else 'natural3'
        data = [json.loads((OUT/f'{i}_{base}_partition.json').read_text()) for i in range(1, 5)]
        if any(abs(s['projection']-1) > 1e-9 for q in data for s in q['states']):
            raise ArithmeticError('changed the active space')
        return slope(name, [q['d'] for q in data], [q['Jpt'] for q in data])
    if name not in MODELS:
        raise ValueError(name)
    label, _, control = name.partition('_')
    kw = {'': {}, 'cc': dict(basis='cc-pvdz-dk'), 'apical': dict(apical=True),
          'radial': dict(embedding=1)}[control]
    m = cluster_drive(int(label[3]), label[4:], **kw)
    return Drive(name, m.J, m.dJ)


@lru_cache(None)
def archive():
    return Archive()

@lru_cache(None)
def bare(p,L=10,h=1,n=200,kT=.002):
    """Band-only charge. Spin degeneracy and layer average cancel one another."""
    cell=ProjectedCell(n,L,h)
    B=cell.mat(cell.x)
    H=(cell.drive[:,:,None]+cell.drive[:,None,:])*.5*B+DRIVE[-1]*B
    H+=np.eye(L)*cell.e[:,:,None]
    E,U=np.linalg.eigh(H)
    l,r=-3,3
    for _ in range(55):
        m=(l+r)/2
        if np.tanh((E-m)/(2*kT)).mean()>p:l=m
        else:r=m
    loc=L*np.einsum('bik,bk->i',abs(np.fft.ifft(U,axis=1))**2,np.tanh((E-m)/(2*kT)))/len(E)
    assert abs(loc.mean()-p)<1e-12
    return loc

@lru_cache(None)
def charge(p,L,h,mode='archive'):
    if mode=='fixed':return np.full(L,p)
    if mode=='band':return bare(p,L,h,n=L*round(200/L))
    if mode not in ['archive','replay','unscaled','relative']:raise ValueError(mode)
    row,sites=solve(archive(),p,L,h,relative=mode in ['relative','unscaled'],scale=1 if mode=='unscaled' else 1.38)
    return np.array([s['p_local'] for s in sites])

def calculate(model,p,n=100,L=10,h=1,mode='archive',step=.0005,cache=True):
    path=TMP/f'{model.J:.15g}_{model.dJ:.15g}_{n}_{L}_{h}_{p}_{mode}_{step}.npz'
    H=Histogram(L,step)
    x=-np.cos(2*np.pi*h*np.arange(L)/L)
    if path.exists() and cache:
        m=np.load(path)
        local,gap,err,H.even,H.odd=m['p'],m['gap'],float(m['err']),m['even'],m['odd']
    else:
        local=charge(p,L,h,mode)
        if min(local)<=0:raise ArithmeticError((p,mode,local))
        cell=ProjectedCell(n,L,h)
        cell.collect=H.collect
        _,err=constrained(cell,model.J,p,local,model.dJ,0,int(mode!='replay'))
        gap=cell.maps[2].copy()
        H.normalize(len(cell.e))
        if cache:save_npz(path,p=local,gap=gap,err=err,even=H.even,odd=H.odd)
    np.testing.assert_allclose(H.even[0].sum(-1),2*local/(1+local),atol=1e-9,rtol=1e-9)
    assert err<3e-8 and gap.mean()>1.e-7
    H.phase_coordinate=x
    H.local=local
    H.gap=gap
    row=dict(model=model.name,p=p,n=n,L=L,h=h,mode=mode,J=model.J,dJ=model.dJ,
             step=step,D=2*x@local/L,gap=gap.mean(),gap_A=2*x@gap/gap.sum(),error=err)
    return row,H

@lru_cache(8)
def tip(J,p=.17,step=.0005,n=640):
    return uniform_tip(p,J,step,n)

