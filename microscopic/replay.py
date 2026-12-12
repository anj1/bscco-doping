"""Generate rational Lean sign certificates from the emitted Arb enclosures."""
from pathlib import Path
from flint import arb,ctx
from fractions import Fraction as Q
import json
from instrument import checked,real
from itertools import product
ROOT=Path(__file__).resolve().parent
FILE=ROOT/'lean/Replay.lean'
MARK='-- BEGIN GENERATED\n'

def box(value,scale=1000):
    v=checked(arb(value),'certificate input')
    a=int((v*scale).lower().floor().unique_fmpz())-1
    b=int((v*scale).upper().ceil().unique_fmpz())+1
    if a<=0 or not (real(a)/scale<v and v<real(b)/scale):raise ArithmeticError('rounding')
    return a,b

def extrema(boxes):
    """Select an easy-to-read statement. Lean checks both strict inequalities."""
    lo=Q(2236067,10**6)
    hi=Q(2236068,10**6)
    vals=[(-2*p-(1+y)*q+(1-y)*r+(y-1)*s+(1+y)*t+2*u)/
            (p+2*q+2*r+2*s+2*t+u)
           for y in [lo,hi] for p,q,r,s,t,u in product(*boxes)]
    return int(1000*min(vals)//1)-1, -int(-1000*max(vals)//1)+1

def lemma(label,boxes):
    a,b=extrema(boxes)
    print(label,a,b)
    # interval endpoints written as integers in units of 1/1000
    lines=[f'theorem {label} (p q r s t u : ℝ)']
    for letter,(l,h) in zip('pqrstu',boxes,strict=True):
        lines.append(f"    ({letter}' : {l}/1000 ≤ {letter} ∧ {letter} ≤ {h}/1000)")
    lines.extend(['    : '+str(a)+'/1000 < A p q r s t u ∧ A p q r s t u < '+str(b)+'/1000 := by',
        '  obtain ⟨lo,hi⟩ := sqrtBounds',
        '  constructor'])
    for z,w,x,y in [(1,a,2236067,2236068),(-1,-b,-2236068,-2236067)]:
        lines.extend(["  · have H := direction p' q' r' s' t' u' (by norm_num)",
          f'      ({z}) ({w}/1000) ({x}/1000000) ({y}/1000000)',
          '      (by linarith only [lo, hi]) (by linarith only [lo, hi]) (by norm_num [lower])',
          '    linarith only [H]'])
    return '\n'.join(lines)+'\n\n'

def write(compare=False):
    ctx.prec=220
    before=FILE.read_text()
    head=before.split(MARK)[0]
    assert MARK in before
    out=head+MARK
    for src,lab,keys in [('helium','helium',['P166','P222','aux166','aux222']),
                          ('pair_map','pair',['P165','P222','aux165','aux222']),
                          ('null_channel','free',['P165','P190'])]:
        data=json.loads((ROOT/('data/'+src+'.json')).read_text())[-1]['sites']
        assert [int(q.get('site',q.get('phase')))for q in data]==list(range(6))
        for key in keys:out+=lemma(lab+key,[box(row[key])for row in data])
    out+='end Replay\n'
    if compare:
        if before!=out:raise ValueError('Stale Lean interval certificate')
    else:FILE.write_text(out)

if __name__=='__main__':
    import sys
    write('--check' in sys.argv)
