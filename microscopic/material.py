"""Material inputs and limits that do not require a Fock-space truncation.

Use decimal central values AS RATIONAL INPUTS, not uncertainty intervals.
The 250-repeat construction is an occupancy/phase calculation. It neither
reconstructs the actual disorder nor equates ionic charge with planar holes.
"""
import hashlib,json,shlex,re
from fractions import Fraction as Q
from math import comb,prod
from flint import arb,ctx
from pathlib import Path
from itertools import product
from instrument import real,positive
from structures import expand,Z,ROOT

SOURCE='https://cryst.ehu.es/bincstrdb/create/?incid=332EXVa1u'
SHA='370e149b39be74aa0a6df485cd8e6f4f0f0a98d1b3940b03efbab4498a243d3d'
PATH=ROOT/'inputs/KanMoss1992.cif'

def download():
    import subprocess,html
    s=subprocess.check_output(['curl','-fsSL','--proto','=https','--max-time','45',SOURCE]).decode()
    cif=html.unescape(re.search(r'<textarea[^>]*id="cif-text"[^>]*>(.*?)</textarea>',s,re.S).group(1))
    if hashlib.sha256(cif.encode()).hexdigest()!=SHA:raise ValueError('CIF changed')
    PATH.parent.mkdir(exist_ok=True)
    PATH.write_text(cif)

def central(x):return Q(x.split('(')[0])

def read():
    binary=PATH.read_bytes()
    assert hashlib.sha256(binary).hexdigest()==SHA
    text=binary.decode()
    def rows(last):
        s=text.split(last+'\n',1)[1].strip().split('\n\n',1)[0]
        return [shlex.split(v) for v in s.splitlines()]
    def scalar(key):
        return central(re.search(r'^'+key+r'\s+([^\s]+)',text,re.M).group(1))
    w=[tuple(map(central,x[1:])) for x in rows('_atom_site_Fourier_wave_vector_z')]
    assert w[0]==tuple(map(central,rows('_cell_wave_vector_z')[0][1:]))
    sites={s[1]:(s[2],int(s[3]),central(s[4]),tuple(map(central,s[5:8])))
           for s in rows('_atom_site_adp_type')}
    assert len(sites)==10 and sites['Ca/Ca'][3]==(Q(1,4),0,Q(1,4))
    return int(scalar('_cell_measurement_temperature')),scalar('_cell_length_b'),w,sites

def bias(w):
    """Mean sign with four active pairs, averaged over which bit is spare.

    16 sign assignments times four choices of which triple has prescribed
    parity. Exactly 32 are admitted for either parity.
    """
    def sign(u):return (u>0)-(u<0)
    S=[0,0]
    for signs in product((-1,1),repeat=4):
        s=sign(sum(v*a for v,a in zip(signs,w)))
        for v in signs:S[int(v*prod(signs)<0)]+=s
    return tuple(Q(x,32) for x in S)

def ambiguity(q):
    # The Ca-site orbit in the basic cell under the eight listed operations.
    slots=[(Q(0),Q(1,4)),(Q(0),Q(3,4)),(Q(1,2),Q(1,4)),(Q(1,2),Q(3,4))]
    p=q.denominator
    assert p==250 and q.numerator%2
    # A label phase in the basic lattice, before displacement. The mates
    # offset by 125 repeats have exactly opposite weights.
    w=[abs(real(2*(q*(i+y)+z)).cos_pi())for y,z in slots for i in range(p//2)]
    n=len(w)
    assert n==500 and 2*373+4==750 and 2*98+4==200 and 2*25==50
    safe=sum(1 for a in w if 3*a>1)
    # Random permutation of 4 mixed pairs, 373 Ca/Ca, 98 Sr/Sr and 25 Bi/Bi.
    # Uniform bits on the four mixed pairs with a prescribed triple parity.
    # Any two sites have the same joint law for either parity.
    p1=sum(w)
    p2=sum(x*x for x in w)
    p3=sum(x*x*x for x in w)
    meanprod=positive((p1**3-3*p1*p2+2*p3)/(n*(n-1)*(n-2)),'product')
    third=6*(Z['Sr']-Z['Ca'])**3*meanprod
    gap=Q(comb(safe,4),8*comb(n,4))
    assert Q(1,30)<gap<=Q(1,8)
    # Bias averaged over the identity of the spare switch. These checks
    # supplement the proof for all weights, including degeneracies.
    for wts in product(range(5),repeat=4):
        r=sum(wts)-2*max(wts)
        val=0 if sum(wts)==0 or r<0 else Q(wts.count(max(wts))-2,16) if r==0 else Q(-1,8)
        assert bias(wts)==(val,-val)
    return dict(label='bare nuclear charge harmonic in Ca-site labels, not hole concentration',
                paired_slots=n,weights_above_one_third=safe,
                mean='0',magnitude_of_third_moment=str(third),
                excess_probability_lower_exact=str(gap),excess_probability_lower=str(real(gap)),
                positive_parity_mean_sign='negative',negative_parity_mean_sign='positive',
                note='The excess is P(S>0) minus P(S<0), in absolute value. No conditioning on nonzero S.')

def audit():
    T,b,w,sites=read()
    q=w[0][1]
    groups={}
    for name,(atom,multiplicity,fraction,xyz) in sites.items():
        count=q.denominator*multiplicity*fraction
        if count.denominator!=1:raise ValueError(name)
        groups[atom]=groups.get(atom,0)+int(count)
    assert groups==dict(Ca=750,Sr=1980,Bi=2050,Cu=2000,O=8000)
    assert [sites[k][2]for k in ['Ca/Ca','Sr/Ca','Bi/Ca','Sr']]==list(map(Q,['.75','.2','.05','.89']))
    N=sum(Z[e]*n for e,n in groups.items())
    s=comb(1000,750)*comb(250,50)*comb(2000,220)
    discrepancy=abs(w[1][1]-2*q)
    return dict(source=SOURCE,sha256=SHA,temperature_K=T,repeat_nm=str(b/10),
                q_y=str(q),second_q_y=str(w[1][1]),deviation=str(discrepancy),
                phase_slip_in_cycles_over_40nm=str(real(discrepancy*400/b)),
                period_nm=str(real(b/(10*q))),repeats=q.denominator,multiplicities=groups,
                neutral_electrons=N,labelled_assignments_with_totals=str(s),digits=len(str(s)),
                ambiguity=ambiguity(q))

def gates(n):
    # SI elementary charge is exact. Net change of a finite terminal
    # electron count lies in [-N,N]. No continuous replenishment is allowed.
    e=Q('1.602176634e-19')
    return {str(i)+'pA':str(e*n*10**18/i) for i in (100,350)}

def run():
    ctx.prec=164
    cells=expand()
    spec=audit()
    n=cells[0]['neutral_electrons']
    assert 2*9**3<n<=2*11**3
    y=dict(idealized=dict(structures=len(cells),atoms=cells[0]['multiplicities'],
              neutral_electrons=n,one_apical_distance_per_cell=True,has_registered_wave=False,
              flat_moment_if_translation_covariant=0,closed_terminal_max_microseconds=gates(n)),
              diffraction=spec,
              closed_terminal_max_microseconds_for_rational_repeat=gates(spec['neutral_electrons']),
              target=dict(temperature_K='2.1',p_target=['0.12','0.14','0.16','0.17','0.19','0.21'],
              p_observed=None,registered_junction=None,signs={'0.12':'unresolved','0.21':'unresolved'},
              P_boxes=None,local_hole_boxes=None,
              absent=['joint dopant and nuclear preparation for the two crystals',
                      'microscopic tip pose, sample and leads at each setting',
                      'matched voltage, timing, field and readout boundary',
                      'planar hole counting observable and reference']))
    (ROOT/'data/material.json').write_text(json.dumps(y,indent=2)+'\n')
    print(n,spec['neutral_electrons'],spec['digits'])
    print(spec['ambiguity']['magnitude_of_third_moment'],spec['ambiguity']['excess_probability_lower'])
if __name__=='__main__':run()
