"""Independent W-tip shape with a separately computed empty-state spectral mass.
All windows are evaluated. No training or selection against a Josephson map.
"""
if __name__ == '__main__':
    from bridge_limits import cap_memory
    cap_memory()

import sys,subprocess,tempfile,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from digitize import decode
from response_model import save,calculate,tip,P,cluster_drive,archive,solve
from alternative import natural_drive
from coherent import harmonic,pair_kernel
from maps import project
from fit_junction import measured

def allowed(x,sig):
    # G_i -> G_i(1+delta_i), |delta_i| <= eps. Sharp sign threshold.
    pos=x[x>0]@sig[x>0]
    neg=-x[x<0]@sig[x<0]
    return (np.sqrt(pos)-np.sqrt(neg))/(np.sqrt(pos)+np.sqrt(neg))

def masses(H,high,p):
    j=H.energy
    lo=H.even[0,:,j==0].sum(0)*.5
    a=H.even[0][:,(j>0)&(j<=high)].sum(1)+lo
    b=H.even[0][:,j>0].sum(1)+lo
    # Use the actual spectral sum. The zero-T step used for contacts differs
    # slightly from the finite-temperature number equation.
    return a,b

def relative_area(a,sites,x,top,component):
    E=np.linspace(0,top,2001)
    w=np.array([s['mu'] for s in sites])
    co={'Cu':[1.,0.],'O':[0.,1.38],'both':[1.,1.38]}[component]
    D=np.einsum('ijk,j->ik',a.dos,co)
    vals=np.stack([np.interp(w[:,None]+E,a.w,v) for v in D])
    m=a.spatial(2.44+.14*x,'piecewise')
    return np.einsum('ji,ij->j',m,np.trapezoid(vals,E,axis=2))

def tolerance(model,n=160,step=.00025):
    rows=[]
    for p in P:
        row,H=calculate(model,p,n=n,step=step)
        x=H.phase_coordinate
        j=pair_kernel(H,tip(model.J,.17,step))[0]
        sig=(j/H.local)**2
        limit=allowed(x,sig)
        for high in [.35,.45,.55,.65,.70]:
            a,b=masses(H,high,p)
            _,sites=solve(archive(),p)
            for key,c in [('band',a)]+[(u,relative_area(archive(),sites,x,high,u)) for u in ['Cu','O','both']]:
                r=c/H.local
                # A common prefactor is irrelevant. Center worst-case relative error.
                eps=(max(r)-min(r))/(max(r)+min(r))
                rows.append(dict(model=model.name,p=p,source=key,high=high,coverage=np.mean(a/b),
                    step_error=np.max(abs(b-H.local)),normalized_error=eps,critical=limit,
                    A=harmonic(x,sig),alternative=harmonic(x,(j/c)**2),G=harmonic(x,c),
                    floor=min(r),ceiling=max(r)))
    save('mass_'+model.name+'.csv',rows)
    return rows

def r_extrapolations():
    V,G,*_=measured(.0005)
    rows=[]
    for lo in (.22,.24,.26,.28,.30):
        v=V>=lo
        for k in [0,1]:
            g=np.polyfit(V[v]-.35,G[v],k)[-1]
            rows.append(dict(low=lo,high=V.max(),degree=k,G=g,R=1000/g))
    save('tail.csv',rows)

def shape(root):
    im=Image.open(root/'edge-003.png').convert('RGB')
    pal=Image.open(root/'edge-004.png').convert('RGB')
    n=343
    g=decode(np.array(im.resize((n,n),Image.Resampling.BOX)),np.array(pal.resize((1,256)))[::-1,0,:],12,32)
    t=(np.arange(n)+.5)/n
    V=178.51/(254.567384-146.420018)*(t-.5)
    return g,t,V

def transfer(model,inputs,n=160,step=.00025):
    g,t,V=inputs
    E=V[len(V)//2:]
    w=g[:,len(V)//2:]
    D=E[1]-E[0]
    # Direct current integral at high bias, with the negative-bias W spectrum
    # providing the second trial for the tip. Average derivative over 50 mV.
    tip_w=g[:,len(V)//2::-1].mean(0)
    def current(v,rho):
        k=round(v/D)
        return np.trapezoid(w[:,:k+1]*rho[k::-1],dx=D,axis=1)
    flat=w[:,abs(E-.35)<=.025].mean(1)
    sis=(current(.375,tip_w)-current(.325,tip_w))/.05
    assert min(sis)>0
    rec,H=calculate(model,.17,n=n,step=step)
    j=pair_kernel(H,tip(model.J,.17,step))[0]
    rows=[]
    for cycles in [7.,7.1]:
        ph=2*np.pi*cycles*(t-.525)+np.pi
        X=np.column_stack([np.ones(len(t)),-np.cos(ph),np.sin(ph),t-.5,np.cos(2*ph),np.sin(2*ph)])
        def response(y):
            z=np.linalg.lstsq(X,y,rcond=None)[0]
            return z[1]/z[0],z[2]/z[0]
        J=project(j,ph);gap=project(H.gap,ph)
        for top in [.35,.45,.55,.65,.7]:
            a,b=masses(H,top,.17)
            integral=np.trapezoid(w[:,E<=top],E[E<=top],axis=1)
            for source,mass in [('sum',H.local),('band',a)]:
                scale=project(mass,ph)
                for name,norm in [('W',flat),('WW',sis)]:
                    G=norm*scale/integral
                    for low in ['constant','W0','W100']:
                        v=scale/gap
                        if low=='W0':v=v*w[:,E<=.025].mean(1)/integral
                        if low=='W100':v=v*w[:,(.1<=E)&(E<=.15)].mean(1)/integral
                        A,B=response((J/G)**2)
                        slope,sine=response((J/v)**2)
                        r,z=response(v/G)
                        rows.append(dict(model=model.name,n=n,cycles=cycles,top=top,mass=source,
                            tip=name,feedback=low,A=A,B=B,raw=slope,Braw=sine,AR=r,BR=z,G=response(G)[0]))
    save('transfer_'+model.name+'.csv',rows)
    for v in ['W','WW']:
        u=[r for r in rows if r['tip']==v]
        print(model.name,v,*[(k,round(min(a[k] for a in u),4),round(max(a[k] for a in u),4))
                            for k in ['A','raw','AR']],flush=True)

def run(pdf,models):
    assert hashlib.sha256(pdf.read_bytes()).hexdigest()=='38089807ab7038ee288650e88318c00ce019356a0867cc728617a627c2d9cd01'
    from bridge_limits import share_memory
    with share_memory(1), tempfile.TemporaryDirectory() as tmp:
        subprocess.run(['pdfimages','-f','14','-l','14','-png',str(pdf),tmp+'/edge'],check=True)
        inputs=shape(Path(tmp))
    r_extrapolations()
    for model in models:
        transfer(model,inputs)
        tolerance(model)
if __name__=='__main__':run(Path(sys.argv[1]),[cluster_drive(),natural_drive()])
