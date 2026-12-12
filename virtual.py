"""Synthetic protocol validation only. No experimental crystals or inferred error bars."""
import numpy as np
from bilayer import P,D,save,OUT
from transfer import read

# First tested complete-block count reaching 80% with pilot variance uncertainty.
N_BLOCKS=24

def harmonic(y,x):
    return 2*np.mean(y*x)/np.mean(y)

def pair(p,x,k,w,d=D):
    return np.exp((-.5*(p+d*x-.15)**2+k*(p-.17)*d*x)/w**2)

def models():
    x=-np.cos(np.arange(4096)*2*np.pi/4096)
    ref=read('reference.csv')[0]['A']
    lo,hi=.03,.07
    for _ in range(55):
        w=(lo+hi)/2
        if harmonic(pair(.17,x,0,w),x)>ref: lo=w
        else: hi=w
    rows=[]
    for p in P:
        for k in [0,.5,.6,.75,1]:
            y=pair(p,x,k,w)
            rows.append(dict(p=p,k=k,width=w,F=pair(p,0,k,w),D=D,
                             A=harmonic(y,x),A_local=D*(.15-p)/w**2,
                             A_first=D*(.15-p+k*(p-.17))/w**2,
                             A2=harmonic(y,2*x*x-1)))
    save('exact.csv',rows)
    return w

def bank():
    # Variable projection for a discrete width grid. Units of 30 microvolt.
    v=np.linspace(-10,10,241)
    widths=np.arange(26,35)/30
    line=v[None,:]/(v**2+widths[:,None]**2)
    background=np.array([v,np.ones_like(v)])
    templates=np.vstack([line,background])
    q,r=np.linalg.qr(templates.T)
    # Keep only orthonormal coordinates of a noisy sweep. Dropped components
    # add the same residual norm to every candidate.
    orth=r[:,:-2]-r[:,-2:]@np.linalg.lstsq(r[:,-2:],r[:,:-2],rcond=None)[0]
    norms=np.linalg.norm(orth,axis=0)
    return v,widths,q,r,orth/norms,norms

BANK=bank()
def sweep(rng,signal,rn,index,reverse=False):
    v,widths,q,r,unit,norms=BANK
    c=signal*widths[index]**2/rn**2
    z=r[:,index,None]*c+r[:,-2,None]*.012+r[:,-1,None]*(-.01 if reverse else .01)
    z+=rng.normal(0,.023,z.shape)
    score=unit.T@z
    idx=np.argmax(abs(score),axis=0)
    est=score[idx,np.arange(c.size)]/norms[idx]
    return est/widths[idx]**2,est/(2*widths[idx]),widths[idx]

def phase(topo,frac):
    n=len(topo)
    freq=np.fft.fftfreq(n)*n
    u,v=np.meshgrid(freq,freq)
    f=np.fft.fft2(topo)
    j,i=np.unravel_index(np.argmax(abs(f)*(u>6)*(u<23)*(abs(v)<5)),f.shape)
    filt=np.exp(-((u-u[j,i])**2+(v-v[j,i])**2)/(2*(frac*u[j,i])**2))
    return np.angle(np.fft.ifft2(f*filt))

def projected_maps(p,ph,kernel=2):
    # Interpolate the 10-site periodic calculation in p and evaluate the
    # trigonometric interpolant at the phase of each simulated pixel.
    y=np.load(OUT/{2:'maps160.npy',3:'cell_full.npy',4:'cell_replay.npy',5:'cell_local.npy'}[kernel])
    k=np.clip(np.searchsorted(P,p)-1,0,len(P)-2)
    frac=(p-P[k])/(P[k+1]-P[k])
    values=y[k]+frac*(y[k+1]-y[k])
    grid=2*np.pi*np.arange(10)/10
    coeff=values@np.cos(grid[:,None]*np.arange(6))/5
    coeff[:,[0,-1]]/=2
    charge,g,signal=coeff[[1,4,5]]@np.cos(np.arange(6)[:,None]*ph)
    return charge,g,signal

def field(rng,p,k,w,extra,tip,index,save_example=False,diagnose=None):
    n=160
    Y,X=np.indices((n,n))/n
    phi=2*np.pi*15*X+rng.uniform(-np.pi,np.pi)+.18*np.sin(2*np.pi*Y)
    topo=np.cos(phi)+.3*np.cos(2*phi)+.25*rng.normal(size=X.shape)
    keep=(X>=1/15)&(X<1-1/15)&(Y>=1/15)&(Y<1-1/15)&(rng.random(X.shape)>.025)
    x=-np.cos(phi[keep])
    if k>=3:
        charge,conductance,signal=projected_maps(p,phi[keep],k)
        signal=signal/.275
        rn=(1000/18.1328)/conductance
    elif k==2:
        charge,conductance,signal=projected_maps(p,phi[keep])
        signal=signal/3
        rn=conductance.mean()/conductance*np.exp(-.13*x)
    else:
        charge=p+D*x
        signal=pair(p,x,k,w)
        rn=np.exp(.1*x)
    charge+=rng.normal(0,.004,len(x))
    signal*=1+extra*x+.02*Y[keep]
    rn*=np.exp(rng.normal(0,.08,len(x)))
    g,im,vc=sweep(rng,signal,rn,index)
    gr,_,_=sweep(rng,signal,1.25*rn,index,True)
    # Two gain ranges with a parabolic common interval and baseline offset.
    a1=.25/rn
    a2=a1/tip
    b1=.1/rn
    b2=(b1-.015)/tip
    alpha=(a1+rng.normal(0,.001,len(x)))/(a2+rng.normal(0,.001,len(x)))
    beta=b1-alpha*b2
    normal=1/(alpha*((1/rn-.015)/tip)+beta)
    maps=np.array([g*normal**2,im*normal**2,gr*(1.25*normal)**2,charge,normal,g,vc])
    def fit(ph):
        grid=np.stack([np.ones(len(ph)),X[keep]-.5,Y[keep]-.5,np.cos(ph),np.sin(ph),
                       np.cos(2*ph),np.sin(2*ph)])
        return np.linalg.solve(grid@grid.T,grid@maps.T)
    ph=phase(topo,.15)[keep]
    b=fit(ph)
    result=dict(mu=b[0,0],cos=b[3,0],sin=b[4,0],A=-b[3,0]/b[0,0],B=b[4,0]/b[0,0],
                Apeak=-b[3,1]/b[0,1],Areverse=-b[3,2]/b[0,2],D=-b[3,3],
                Arn=-b[3,4]/b[0,4],Ag=-b[3,5]/b[0,5],Avc=-b[3,6]/b[0,6])
    for label,ang in [('narrow',phase(topo,.1)[keep]),('wide',phase(topo,.2)[keep]),
                      ('off',ph+2*np.pi*3*Y[keep])]:
        c=fit(ang)
        result[label]=-c[3,0]/c[0,0]
    if diagnose is not None:
        diagnose(X,Y,keep,ph,maps,b,result,topo)
    if save_example:
        np.savez_compressed(OUT/f'example{k}.npz',topo=topo,keep=keep,phase=ph,maps=maps,fit=b)
        bins=np.floor((ph+np.pi)*8/np.pi).astype(int)%16
        save(f'bins{k}.csv',[dict(bin=i,pair=maps[0,bins==i].mean(),charge=charge[bins==i].mean(),
                                     n=(bins==i).sum()) for i in range(16)])
    return result

def run():
    w=models()
    crystals=[]
    fields=[]
    # Paired random numbers allow a direct comparison between virtual worlds.
    for k in range(6):
        rng=np.random.default_rng(2212)
        for block in range(N_BLOCKS):
            drift=rng.normal(0,.009)
            tip=rng.uniform(.8,1.2)
            index=rng.integers(2,7)
            for target in rng.permutation(P):
                p=target+rng.normal(0,.001)
                measured=p+rng.normal(0,.0015)
                extra=drift+rng.normal(0,.035)
                info=dict(k=k,block=block,target=target,ptrue=p,p=measured,p_sd=.0015,tip=tip)
                runs=[field(rng,p,k,w,extra,tip,index,block==0 and target==.12 and j==0) for j in range(2)]
                fields.extend([dict(**info,field=j,**r) for j,r in enumerate(runs)])
                crystals.append(dict(**info,**{a:np.mean([r[a] for r in runs]) for a in runs[0]}))
    save('synthetic_fields.csv',fields)
    save('synthetic_crystals.csv',crystals)
    groups=[]
    for k in range(6):
        for p in P:
            data=[r for r in crystals if r['k']==k and r['target']==p]
            a=np.array([r['A'] for r in data])
            # conservative t(23) multiplier for 97.5% marginal coverage
            radius=2.398*a.std(ddof=1)/np.sqrt(len(a))
            groups.append(dict(k=k,p=p,A=a.mean(),lo=a.mean()-radius,hi=a.mean()+radius,
                               B=np.mean([r['B'] for r in data]),D=np.mean([r['D'] for r in data])))
    save('synthetic_groups.csv',groups)
    contrasts=[]
    for k in range(6):
        def block(p):
            return np.array([r['A'] for r in crystals if r['k']==k and r['target']==p])
        diff=block(.21)-block(.12)
        half=2.069*diff.std(ddof=1)/np.sqrt(N_BLOCKS)
        contrasts.append(dict(k=k,difference=diff.mean(),lo=diff.mean()-half,hi=diff.mean()+half))
    save('synthetic_contrasts.csv',contrasts)

if __name__=='__main__': run()
