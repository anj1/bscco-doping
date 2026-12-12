"""End-to-end integration test of the general operator and instrument.

Different physical coupling in the two overlap ranges, a half-space
counting electrode, positive Dirac projection, 2.1 K, finite gate, two
normalization voltages. This single-electron test deliberately has no
pairing and no cuprate. All electromagnetic modes are enclosed by bounds.
"""
from pathlib import Path
from flint import arb,ctx
from instrument import real,phases,decision,checked,Unresolved
from hamiltonian import Hamiltonian,Potential,electrons
from junction import PulsedJunction,Cut,Meter,count_interval,read_pixel
from radiation import Cavity
import json

def pixel(parameters):
    K,j=parameters
    ctx.prec=192
    h=Hamiltonian([electrons(1)],('50','42','41'),'137.035999177',
                  radiation=Cavity('0.00001',0))
    # Chosen numerical constants. See README for units and scope.
    au=real('27.211386245981')
    b=au/(real('2.1')*real('1.380649e-23')/real('1.602176634e-19'))
    phase=phases(10)[j]
    amp=1+phase*real('0.03')
    E=h.kinetic(0,1)
    t=real('3.05')/E
    c=Cut(K,0,1,b,t,axes=1,dual=False)
    region=Meter(('0.75',0,0),('0.5',1,1),(1,))
    occ=count_interval(h,c,region)
    if not occ.contains(real('0.5')):raise ArithmeticError('Homogeneous Gibbs ensemble')
    low=PulsedJunction(h,[Potential((1,0,0),amp)],region,c)
    high=PulsedJunction(h,[Potential((1,0,0),amp*real('0.98'))],region,c)
    biases=[real(j*10)/1000/au for j in range(1,27)]
    window=[real(j)/1000/au for j in (18,36,54,72,90)]
    hdc=real('0.005')/au
    initial=low.thermal.distance
    result=dict(site=j,K=K,temperature='2.1',beta=b,amplitude=amp,gate=t,thermal_error=initial,
                initial_count=occ,dimension=low.zero.B.nrows(),resolvent_error=low.zero.defect())
    # Exercise the same public path as the general finite-gate algorithm.
    p=read_pixel(low,high,biases,window,window,real('0.350')/au,hdc,depth=16,method='square')
    if not p['Vc']>10*max(hdc,biases[0]):raise Unresolved('Grid or excitation')
    result.update(g0=p['g0'],width_volts=p['Vc']*au,G350=p['G'],P350=p['P'],aux350=p['aux'])
    # Reuse the same subgap fit and independently redo the overlap.
    from instrument import transfer
    A=[(v,low.conductance(v,hdc,'square'))for v in window]
    B=[(v,high.conductance(v,hdc,'square'))for v in window]
    g=high.conductance(real('0.410')/au,hdc,'square')
    r=transfer(A,B,g)
    result.update(G410=1/r,P410=p['g0']*r**2,aux410=p['im']*r**2,
                  pulses=low.measurements+high.measurements)
    out={}
    for k,v in result.items():
        if isinstance(v,arb):
            s=checked(v,k).str(62,more=True)
            if not arb(s).contains(v):raise ArithmeticError('serialization')
            out[k]=s
        else:out[k]=v
    return out

def run():
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    ctx.prec=192
    rows=[]
    for k in (7,9):
        with ProcessPoolExecutor(6,mp_context=mp.get_context('fork')) as pool:
            sites=list(pool.map(pixel,[(k,j)for j in range(6)]))
        row=dict(K=k,sites=sites)
        for key in ('P350','P410','aux350','aux410'):
            answer=decision([arb(v[key])for v in sites+sites[-2:0:-1]],minimum='0.05')
            row[key]={q:v.str(62,more=True)if isinstance(v,arb)else v for q,v in vars(answer).items()}
            print(k,key,answer.A.str(6,more=True),answer.verdict,flush=True)
        rows.append(row)
    (Path(__file__).resolve().parent/'data/direct.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':run()
