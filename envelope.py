"""Conservative bounds over continuous drive and filter intervals.
Numerical inputs are susceptibilities, not intervals for the Hamiltonian itself.
"""
from screen import coefficients
from projected import uniform,response,observables,save
from calibrate import PS
from itertools import product
import numpy as np

CORNERS=np.array(list(product([-.016,-.008],[-.055,-.035],[.5,1.5])))
SETS=list(product([.067,.0703,.074],[.092,.102,.11],[0,.5,1.5]))
TIPS=list(product([.025,.05,.1],[.02,.035,.06]))
NSEG=128

def compute(n,wide=False):
    # Each entry contains the numerator and denominator of the pair and
    # normal terms, at the two pure tunneling filters, for each box corner.
    array=[]
    for J,q,cap in SETS:
        states={p:uniform(n,p,J) for p in sorted(set(PS+(.12,.21)))}
        inv,basis=coefficients(states,q,cap)
        if wide:
            # Restore direct exchange as independent coordinate in row two.
            mat=np.linalg.inv(inv)
            mat[1]=[0,1,0]
            corners=np.array(list(product([-.016,-.008],[-.30,-.05],[.5,1.5])))
            parms=corners@np.linalg.inv(mat).T
        else:
            parms=CORNERS@inv.T
        ps=[.12,.17,.21]
        rs=[[response(states[p],q,cap=cap,**v) for v in basis] for p in ps]
        for gamma,tip in TIPS:
            block=[]
            for p,ls in zip(ps,rs):
                obs=[observables(states[p],r,tip,gamma) for r in ls]
                def values(key):
                    return np.array([[o[key] for o in pair] for pair in obs])
                j=values('J')[0]
                g=values('N0.35')[0]
                pair=parms@values('Araw')*j
                normal=-2*parms@values('dN0.35')
                block.append(np.stack(np.broadcast_arrays(pair,j,normal,g),axis=2))
            array.append(block)
    return np.array(array)

def bounds(block,lower=.0882):
    eta=np.linspace(0,1,NSEG+1)
    val=block[:,:,0,:,None]*(1-eta)+block[:,:,1,:,None]*eta
    assert val[:,:,[1,3]].min()>0
    terms=val[:,:,::2]/val[:,:,1::2]
    # A sum of two fractional-linear functions. Bound each term separately.
    lo=np.minimum(terms[:,:,:,:-1],terms[:,:,:,1:]).sum(2)
    hi=np.maximum(terms[:,:,:,:-1],terms[:,:,:,1:]).sum(2)
    slopes=np.arange(161)/40
    def lower_bound(j):
        cert=(lo[j][None,:,:]-slopes[:,None,None]*(hi[1]-lower)).min(1)
        which=cert.argmax(0)
        return cert.max(0),which
    return lower_bound(0),lower_bound(2)

def run(n,wide=False):
    array=compute(n,wide)
    if wide: n=str(n)+"wide"
    np.save(f'results/vertices{n}.npy',array)
    rows=[]
    mult=[]
    for i,block in enumerate(array):
        J,q,cap=SETS[i//len(TIPS)]
        gamma,tip=TIPS[i%len(TIPS)]
        (b1,m1),(b2,m2)=bounds(block)
        rows.append(dict(n=n,J=J,q=q,cap=cap,gamma=gamma,tip=tip,
                         lower12=b1.min(),lower21=b2.min()))
        mult.append([m1,m2])
    save(f'envelope{n}.csv',rows)
    np.save(f'results/multipliers{n}.npy',np.array(mult,dtype=np.uint8))
    print(n,min(r['lower12'] for r in rows),min(r['lower21'] for r in rows),flush=True)

if __name__=='__main__':
    for n in [128,256]:
        run(n)
        run(n,True)
