"""Exact conditional obstruction from the electromagnetic readout boundary.

The line is a voltage-clamped parallel port. It does not change the
microscopic state in the sample. It enters only if the ammeter integrates
the parallel ac current when inferring the normal conductance. This
example is irrelevant to a certified junction-only measurement.
"""
from flint import ctx,arb
from instrument import phases,decision,transfer,Sweep,positive,real,Unresolved
from pathlib import Path
import json

def margin(P,x):
    """Sharp sign threshold on eta_i in [0,r] for either f_i=(1+eta_i)^2
    or its reciprocal. Each site may have its own eta_i.
    """
    u=v=arb(0)
    for a,p in zip(x,P,strict=True):
        t=a*p
        if t>=0:u+=t
        elif t<=0:v-=t
        else:raise Unresolved('Unknown lobe membership')
    for j in (u,v):positive(j,'lobe sum')
    return (u/v).sqrt()-1

def prescribe(g,G,x,harmonic):
    """Construct positive target slopes after division by measured G^2.
    A positive, arbitrarily small safety margin avoids subtraction at zero.
    """
    p=[positive(real(s),'slope')/positive(real(t),'normal conductance')**2
       for s,t in zip(g,G,strict=True)]
    shape=[positive(1+harmonic*a,'template') for a in x]
    b=min((u/v).lower() for u,v in zip(p,shape,strict=True))*real('0.999')
    Y=[positive((s/(b*v)).sqrt()-t,'parallel admittance')
        for s,t,v in zip(g,G,shape,strict=True)]
    return b,Y

def fixture():
    # Declared readout test, no cuprate data. Use an odd peak with
    # nonzero background and offset, 241 samples. Units are arbitrary.
    v=[arb(j) for j in range(1,121)]
    peak=[a*(144/(a*a+144)+real('0.03')) for a in v]
    ip=[a+real('0.01') for a in peak]
    im=[-a+real('0.01') for a in peak]
    fit=Sweep(v,ip,im,'0.01').certify(depth=28)
    if not fit.g0.contains(1):raise ArithmeticError('fixture peak missed')
    x=phases(10)
    g=[fit.g0]*10
    G=[arb(1)]*10
    rows=[]
    for a in [real('0.05'),real('0.119'),real('0.2')]:
        P=[1+a*t for t in x]
        t=margin(P,x)
        rows.append(dict(amplitude=str(a),critical_fraction=str(t)))
        for r in (t*real('0.99'),t*real('1.01')):
            q=decision([p/(1+r)**2 if u>0 else p for p,u in zip(P,x)])
            if (r<t and q.verdict!='positive') or (r>t and q.verdict!='negative'):
                raise AssertionError('Expected to bracket the sign threshold')
    runs=[]
    for s in [1,-1]:
        target=s*real('0.08')
        b,Y=prescribe([arb(1)]*10,G,x,target)
        measured=[]
        for y,q in zip(Y,g):
            # In-phase excess at omega*tau=pi is 2/Z.
            Z=2/y
            adm=(1-arb(1).cos_pi())/Z
            # Reference overlap maps g1=(2/5)V²+1/5, g2=V²+1/10.
            low=[(v,real('0.4')*v*v+real('0.2')+adm) for v in (1,2,3,4)]
            high=[(v,v*v+real('0.1')+adm) for v in (1,2,3,4,5)]
            r=transfer(low,high,real('2.1')+adm)
            if not (1/r-1-adm).contains(0):raise ArithmeticError('Transfer law')
            measured.append(q*r**2)
        result=decision(measured,x,real('0.05'))
        assert (result.A-target).contains(0) and s*result.A>real('0.05')
        runs.append(dict(sign=s,min_loading=str(min(y.lower()for y in Y)),
                         max_loading=str(max(y.upper() for y in Y)),A=str(result.A),
                         S=str(result.S),denominator=str(result.denom),verdict=result.verdict))
    return dict(description='Synthetic readout fixture only',thresholds=rows,
                fit_g0=str(fit.g0),fit_width=str(fit.width),
                boxes_inspected=fit.visited,boxes_retained=fit.kept,runs=runs)

if __name__=='__main__':
    ctx.prec=172
    d=fixture()
    f=Path(__file__).resolve().parent/'data/boundary.json'
    f.write_text(json.dumps(d,indent=2)+'\n')
    for r in d['thresholds']:print(r['critical_fraction'])
    for r in d['runs']:print(r['A'],r['verdict'])
