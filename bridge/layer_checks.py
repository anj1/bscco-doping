"""Independent FFT and energy-histogram checks of the two-layer junction."""
if __name__ == '__main__':
    from bridge_limits import cap_memory
    cap_memory()

import argparse
import numpy as np

from coherent import current, harmonic, pair_kernel
from contact import Histogram
from intervene import constrained
from resolution import slopes
from response_model import ProjectedCell, P, charge, drive_by_name, save, tip


def histograms(model, p, n, L, h, step, mode):
    cell = ProjectedCell(n,L,h)
    local = charge(p,L,h,mode)
    bins = [Histogram(L,step),Histogram(L,step)]
    total = len(cell.e)
    used = 0
    # The two sheets are consecutive. A folded-cell batch can straddle
    # their boundary, particularly with period 19.
    def collect(E,u,v,f):
        nonlocal used
        cut = int(np.clip(total//2-used,0,len(E)))
        for H, sl in zip(bins, (slice(0,cut),slice(cut,None))):
            if len(E[sl]):
                H.collect(E[sl],u[sl],v[sl],f[sl])
        used += len(E)
    cell.collect = collect
    _, error = constrained(cell,model.J,p,local,model.dJ,0,int(mode!='replay'))
    assert used == total and error < 3e-8
    for H in bins:
        H.normalize(total)
    np.testing.assert_allclose(sum(H.even[0].sum(-1) for H in bins),2*local/(1+local),
                               rtol=1e-9,atol=1e-9)
    return cell.x, bins, cell.maps[2]


def study(model, p, n=160, nt=640, L=10, h=1, step=.000125, mode='archive'):
    x, bins, gap = histograms(model,p,n,L,h,step,mode)
    T = tip(model.J,.17,step,nt)
    j = [pair_kernel(H,T)[0] for H in bins]
    same, exchanged = j[0]/4+3*j[1]/8, j[0]/4-3*j[1]/8
    ip = [current(H,T,.75)[:2] for H in bins]
    axis = np.arange(ip[0].shape[-1])*step
    I = ip[0][0]+ip[1][0]+ip[0][1]/16+ip[1][1]*9/64
    # An extra uniform coupling to the tip cancels. The setpoint and
    # differentiated endpoint divide out the unknown feedback gain.
    feed = I[:,round(.015/step)]
    rows = []
    for sigma, width in [(0.,.05)]+[(v,0.) for v in (.005,.010,.020,.030,.040)]:
        _, G = slopes(axis,I, np.zeros_like(I[:1]),step,sigma,width)
        row = dict(model=model.name,p=p,n=n,nt=nt,L=L,h=h,step=step,mode=mode,
                   sigma=sigma, half_window=width, gap=gap.mean(), J=model.J,dJ=model.dJ,
                   pair_same=harmonic(x,same**2),pair_exchanged=harmonic(x,exchanged**2),
                   min_G=min(G), min_feed=min(feed))
        if min(G)>0:
            row.update(A_same=harmonic(x,(same/G)**2),A_exchanged=harmonic(x,(exchanged/G)**2),
                       G_harmonic=harmonic(x,G))
            if min(feed)>0:
                R=10000*feed/G
                row.update(R_Mohm=R.mean(),AR=harmonic(x,R),
                           raw_same=harmonic(x,(same/feed)**2),raw_exchanged=harmonic(x,(exchanged/feed)**2))
        rows.append(row)
    return rows


def run(names, extended):
    for name in names:
        model = drive_by_name(name)
        rows = []
        runs = [(160,640,10,1,.000125,'archive')]
        if extended:
            runs += [(160,640,10,1,.00025,'archive'),(240,640,10,1,.000125,'archive'),
                     (320,960,10,1,.000125,'archive'),(152,640,19,2,.000125,'archive')]
            runs += [(160,640,10,1,.000125,k) for k in ('fixed','band','replay')]
        for params in runs:
            for p in P:
                batch = study(model,p,*params)
                rows += batch
                z = next(row for row in batch if row['sigma']==.02)
                print(name,p,params,z.get('A_same'),z.get('A_exchanged'),flush=True)
        save('layer_sensitivity_'+name+'.csv',rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names', nargs='*',default=['cas2Jpt'])
    parser.add_argument('--extended',action='store_true')
    options = parser.parse_args()
    run(options.names, options.extended)
