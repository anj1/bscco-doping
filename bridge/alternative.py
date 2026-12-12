"""Exploratory spectral sum-rule and independent normal-state tests."""
if __name__ == '__main__':
    from bridge_limits import cap_memory
    cap_memory()

import numpy as np
import json
from scipy.optimize import brentq
from response_model import (calculate,tip,cluster_drive,save,P,Drive,OUT,archive,
                            solve,uniform,band)
from response_model import slope
from bilayer import BASE,DRIVE
from coherent import harmonic,pair_kernel
from fit_junction import measured
from functools import lru_cache

def natural_drive(k=3):
    data=[json.loads((OUT/f'{i}_natural{k}.json').read_text()) for i in range(1,5)]
    return slope(f'natural{k}',[q['d'] for q in data],[q['Jpt'] for q in data])

def stats(x,j,G,I):
    P=(j/G)**2
    return dict(A=harmonic(x,P),raw=harmonic(x,(j/I)**2),AR=harmonic(x,I/G),
                AG=harmonic(x,G),AI=harmonic(x,I),A_pair=harmonic(x,j*j))

def nodal(p,gap,J,disp):
    # Local, zero-energy slopes of the unfiltered electron spectra from both sheets.
    # The momentum-dependent gap magnitude is supplied by the modulated solution.
    z=2*p/(1+p)
    st=uniform(112,p,J)
    alpha=st['alpha']
    params=(BASE+disp*DRIVE)*z
    params[0]+=alpha*st['chi']
    params[-1]=0
    m=st['mu']
    t,a,b,u,v,w,_=params
    out=0.
    for s in (-1,1):
        def xi(c):return -4*t*c-4*(a-s*v)*c*c-4*(b-s*w)*(2*c*c-1)+s*u-m
        node=brentq(xi,-1.,1.)
        den=abs(-4*t-8*(a-s*v)*node-16*(b-s*w)*node)*(1-node**2)*gap/2
        out+=z/den
    return out

def separated(m,p,n=160,L=10,h=1,mode='archive',step=.00025):
    row,H=calculate(m,p,n,L,h,mode,step)
    T=tip(m.J,.17,step)
    x=H.phase_coordinate
    j=pair_kernel(H,T)[0]
    Z=2*H.local/(1+H.local)
    labels={'empty':H.local,'residue':Z,'occupied':(1-H.local)/2}
    out=[]
    site=[]
    amp=int(mode!='replay')
    node=np.array([nodal(v,g,m.J*(1+amp*m.dJ*z),amp*z) for v,g,z in zip(H.local,H.gap,x)])
    for tag,G in labels.items():
        # Positive setpoint regardless of which normal resistance is used.
        I=(Z if tag=='residue' else H.local)/H.gap
        for kind,F in [('local',I),('velocity',node)]:
            rec=stats(x,j,G,F)
            out.append(dict(row,**rec,normal=tag,feedback=kind))
    for i in range(L):
        site.append(dict(model=m.name,p=p,n=n,L=L,h=h,mode=mode,site=i,x=x[i],
                         charge=H.local[i],gap=H.gap[i],J_pair=j[i],P=(j[i]/H.local[i])**2))
    return out,site

def normal_spectra(p,L,h,source,relative,step):
    a=archive()
    _,sites=solve(a,p,L,h,relative=relative)
    _,tips=solve(a,.17,L,h,relative=relative)
    x=np.array([s['x'] for s in sites])
    E=np.arange(round(.43/step)+1)*step
    mix=a.spatial(2.44+.14*x,'piecewise')
    weight={'Cu':[1,0],'O':[0,1],'both':[1,1.38]}[source]
    dos=np.einsum('ijk,j->ik',a.dos,weight)
    def values(m,S,sign):
        en=np.array([s['mu'] for s in S])[:,None]+sign*E[None,:]
        spec=np.stack([np.interp(en,a.w,v) for v in dos])
        rho=np.einsum('ji,ijk->jk',m,spec)
        assert rho.min()>0
        return rho
    out=[]
    for pol in [1,-1]:
        A=values(mix,sites,pol)
        T=values(mix,tips,-pol).mean(0,keepdims=True)
        N=2<<len(E).bit_length()
        I=np.fft.irfft(np.fft.rfft(A,N)*np.fft.rfft(T,N),N)[:,:len(E)]
        I=step*(I-.5*(A[:,:1]*T+T[:,:1]*A))
        out.append(I)
    return x,E,out

@lru_cache(128)
def external(p,L,h,source,relative,step=.00025):
    x,E,(a,b)=normal_spectra(p,L,h,source,relative,step)
    V,y,_,mask=measured(step)
    I=a[:,round(.015/step)]
    GA,GB=[np.gradient(u,step,axis=1) for u in (a,b)]
    full=np.column_stack([GB[:,:0:-1],GA])
    vv=np.r_[-E[:0:-1],E]
    curve=np.interp(V,vv,(full*.1/I[:,None]).mean(0))
    er=np.linalg.norm(curve-y)/np.linalg.norm(y)
    out=[]
    for pol,C in [(1,a),(-1,b)]:
        for w in (.005,.025,.05):
            G=(C[:,round((.35+w)/step)]-C[:,round((.35-w)/step)])/(2*w)
            R=10000*I/G
            out.append((dict(source=source,relative=int(relative),window=w,bias=pol*.35,
                             R=R.mean(),level=er,minG=min(G)),G,I))
    return out

def external_test(m,p,n=160,L=10,h=1,step=.00025):
    out=[]
    for rel in [False,True]:
        row,H=calculate(m,p,n,L,h,'relative' if rel else 'archive',step)
        j=pair_kernel(H,tip(m.J,.17,step))[0]
        for source in ('Cu','O','both'):
            for base,G,I in external(p,L,h,source,rel):
                rec=stats(H.phase_coordinate,j,G,I) if min(G)>0 else {}
                out.append(dict(row,**base,**rec))
    return out

def run(m,controls=True):
    rows,sites,ext=[],[],[]
    conditions=[(160,10,1,'archive')]
    if controls:conditions.extend([(160,10,1,a) for a in ['fixed','replay','band','unscaled','relative']]+
                                    [(152,19,2,'archive'),(240,10,1,'archive')])
    for n,L,h,mode in conditions:
        for p in P:
            values,s=separated(m,p,n,L,h,mode)
            rows+=values;sites+=s
            if (n,L,mode)==(160,10,'archive'):
                test=external_test(m,p)
                ext+=test
                print(m.name,p,*(round(r[k],4) for r in (values[0],values[1],test[0])
                                       for k in ('A','raw','AR')),round(test[0]['R'],2),flush=True)
        save('separate_'+m.name+'.csv',rows)
        save('sites_'+m.name+'.csv',sites)
        save('normal_'+m.name+'.csv',ext)

if __name__=='__main__':
    import sys
    m={'natural':natural_drive,'cas2':cluster_drive,'cas3':lambda:cluster_drive(3),
       'J73':lambda:cluster_drive(2,'J73')}[sys.argv[1]]()
    run(m,controls='quick' not in sys.argv)

