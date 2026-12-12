"""All-electron construction on deposited Bi-2212 cells, no fitted couplings.

The four cells define all mean nuclear sites of a neutral, idealized cell.
No site, tip, lead, charge assignment, or crystal doping is filled in by a
surrogate. Report the coercivity certificates and projection dimensions
separately from the absent device inputs.
"""
from pathlib import Path
from fractions import Fraction as Q
import json
from flint import ctx,arb
from structures import ROOT,parse,expand,Z
from hamiltonian import Hamiltonian,electrons,Species
from registration import Window
from radiation import Cavity
from stability import constants
from instrument import real,positive,Unresolved
from junction import prepare,Cut

# Explicit isotope choice. Deliberately broad mass ranges in electron
# masses for this numerical domain. Only the stated ranges enter the claim.
ISOTOPES={'Bi':(209,10),'Sr':(88,1),'Ca':(40,1),'Cu':(63,4),'O':(16,1)}
def species(cell):
    N=cell['neutral_electrons']
    labels=[electrons(N)]
    for k,n in sorted(cell['multiplicities'].items()):
        a,sp=ISOTOPES[k]
        mass=arb((a-1)*1822-Z[k]).union((a+1)*1824)
        labels.append(Species(k,Z[k],n,mass,sp,sp%2==0))
    assert sum(s.number*s.charge for s in labels)==0
    return labels

def inputs(cell,order,uv_scale='1',shell=0,comparison='auto'):
    abc,sites=parse(ROOT/cell['source'])
    centers=tuple((k,tuple(sorted(x for x,v in sites.items() if v==k)))for k in sorted(Z))
    mask=Window(centers,(order,)*3)
    c=real('137.035999177')
    lengths=tuple(real(t)/real('0.529177210544') for t in abc)
    h=Hamiltonian(species(cell),lengths,c,radiation=Cavity(uv_scale,shell),comparison=comparison)
    return h,mask

def beta(T='2.1'):
    return real('27.211386245981')*real('1.602176634e-19')/(real('1.380649e-23')*real(T))

def compute(cell):
    h,mask=inputs(cell,1)
    assert h.comparison=='stability'
    ne=cell['neutral_electrons']
    assert sum(len(a) for _,a in mask.centers)==cell['nuclei']
    assert h.count(4,0)==0 and h.count(5,0)>0
    D=h.count(5,0)
    # Trial preparation request. The size guard runs before assembly.
    limit=2048
    try:prepare(h,Cut(5,0,10,beta(),'1',limit=limit))
    except Unresolved as err:allocator=str(err)
    else:raise AssertionError('Unexpected direct projection')
    d=constants(h)
    crude,_=h.radiation.uv_bound(h.L,h.c,h.volume)
    f=4*(ne*h.c)**2*crude/h.omitted_frequency
    ratios=dict(offset_reduction=h.hardy_offset/d['offset'],
                field_improvement=f/((ne*h.c)**2*h.field_coefficient))
    row=dict(source=cell['source'],centers=cell['nuclei'],electrons=ne,registration_order=mask.radius,
             box_a0=[str(x) for x in h.lengths],temperature_K='2.1',beta=str(beta()),
             first_nonempty_cube=5,full_dimension=str(D),decimal_digits=len(str(D)),
             allocator=allocator,stationary_cell_only=True,
             comparison=h.comparison,units='atomic',
             mass_domain={s.name:str(m) for s,m in zip(h.species,h.M)},
             stability={k:v.str(48,more=True) for k,v in d.items()},
             stats={k:v.str(48,more=True) for k,v in dict(
                hardy_offset=h.hardy_offset,theta=h.theta,
                field_penalty=(ne*h.c)**2*h.field_coefficient,
                coarse_field_penalty=f,eta=h.omitted_variance,
                total_shift=h.shift,w_out=h.outside(5,0),**ratios).items()})
    return row

def run():
    ctx.prec=176
    rows=expand()
    out=dict(isotope_choices=ISOTOPES,physical_mode_scale='1',cells=[compute(r)for r in rows])
    cell=rows[0]
    modes=[]
    for scale in ('0.1','0.5','1','2','5','10'):
        h,mask=inputs(cell,1,scale)
        modes.append(dict(scale=scale,comparison=h.comparison,shift=str(h.shift),
                          field=str((cell['neutral_electrons']*h.c)**2*h.field_coefficient),
                          eta=str(h.omitted_variance)))
    out['cutoff_sensitivity']=modes
    (ROOT/'data/bi2212.json').write_text(json.dumps(out,indent=2)+'\n')
    print('Full minimum-cube digits',out['cells'][0]['decimal_digits'])
    print('Stability cost',out['cells'][0]['stability']['offset'])
    for s in modes:print(s['scale'],arb(s['shift']).str(9),arb(s['field']).str(9))
if __name__=='__main__':run()
