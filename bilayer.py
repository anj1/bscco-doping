"""Zero-temperature static Nambu response. Energies in eV, momenta in 1/a."""
import numpy as np
import csv
from pathlib import Path

P = (.12,.14,.16,.17,.19,.21)
D = -.019*.14/(2.525-2.299)
Q = .105
OUT = Path('results')
OUT.mkdir(exist_ok=True)

def save(name,rows):
    with (OUT/name).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

# Vadnais et al. v4, supplementary bilayer hopping table.
TABLE=np.array([[2.299,.427,-.246,.149,.166,-.061,.029,-.986],
                [2.374,.436,-.234,.148,.111,-.045,.020,-.967],
                [2.449,.440,-.238,.153,.093,-.045,.015,-.933],
                [2.525,.441,-.247,.159,.085,-.043,.014,-.912]])
PARAM=TABLE[:,1:].copy()
PARAM[:,1:]*=PARAM[:,0,None]
BASE=PARAM[2].copy()
BASE[-1]=0. # Constant energy absorbed in mu
DRIVE=.14*np.polyfit(TABLE[:,0],PARAM,1)[0]

def band(x,y,params=BASE):
    a,b=np.cos(x),np.cos(y)
    c,d=np.cos(2*x),np.cos(2*y)
    t,tp,tpp,u,up,upp,onsite=params
    e=onsite-2*t*(a+b)-tp*4*a*b-tpp*2*(c+d)
    split=u+up*4*a*b+upp*2*(c+d)
    return np.stack([e+split,e-split]), (a-b)/2

def uniform(n,p,peak=.15,width=.045,tip=.035):
    axis=2*np.pi*(np.arange(n)+.5)/n
    x,y=axis[:,None],axis[None,:]
    e,f=band(x,y)
    gap=.035*np.exp(-.25*((p-peak)/width)**2)
    lo,hi=-3.,3.
    for _ in range(48):
        mu=(lo+hi)/2
        z=e-mu
        E=np.sqrt(z*z+(gap*f)**2)
        if (z/E).mean()>p: lo=mu
        else: hi=mu
    M=(gap*f*f/E).mean()/2
    J=(gap*f*f/E/(E+tip)).mean()/2

    return dict(x=x,y=y,mu=mu,gap=gap,M=M,J=J,tip=tip,p=p,g=gap/M)

def response(state,q,drive=None):
    """Rows p, M, J. Columns scalar potential and d-wave gap."""
    x,y,mu,gap,tip=[state[k] for k in ('x','y','mu','gap','tip')]
    def unit(s):
        e,f=band(x+s*np.pi*q,y+s*np.pi*q)
        z=e-mu
        h=gap*f
        E=np.sqrt(z*z+h*h)
        return E,z/E,h/E
    a,z,u=unit(1)
    b,w,v=unit(-1)
    f=(np.cos(x)-np.cos(y))/2*np.cos(np.pi*q)
    # Hhat+ V Hhat- projected on tau3 and tau1
    r=z*w-u*v
    s=z*v+u*w
    L=1/(a+b)
    T=1/((a+tip)*(b+tip))
    def column(Vz,Vx):
        Wz=r*Vz+s*Vx
        Wx=s*Vz-r*Vx
        dp=((Vz-Wz)*L).mean()
        dM=(f*(Vx-Wx)*L).mean()/2
        dJ=(f*T*(tip*L*(Vx-Wx)-Wx)).mean()/2
        return [dp,dM,dJ]
    columns=[column(1,0),column(0,f)]
    if drive is not None:
        # Modulate a bond by the average displacement of its two ends.
        vertex=sum(band(x+s*np.pi*q,y+s*np.pi*q,drive)[0] for s in [-1,1])/2
        columns.append(column(vertex,0))
    return np.array(columns).T

def solve(state,R,gprime):
    # unit hole response. gprime denotes the effective vertex at q.
    g=state['g']
    mat=np.array([R[0],[-g*R[1,0],1-g*R[1,1]]])
    V,dgap=np.linalg.solve(mat,[1,state['M']*gprime])
    dp,dM,dJ=R@[V,dgap]
    assert abs(dp-1)<1e-10
    return V,2*dJ/state['J'],2*dM/state['M'],dgap

def run(n,p,peak=.15,width=.045,tip=.035,qs=(0,.1,Q,.15)):
    def at(t): return uniform(n,t,peak,width,tip)
    st=at(p)
    h=1e-5
    a,b=at(p+h),at(p-h)
    gp=(a['g']-b['g'])/(2*h)
    slope=np.log(a['J']/b['J'])/h
    for q in qs:
        R=response(st,q)
        V,S,U,G=solve(st,R,gp)
        if q==0: assert abs(S-slope)<2e-4,(S,slope)
        V0,S0,_,_=solve(st,R,0)
        yield dict(n=n,p=p,peak=peak,width=width,tip=tip,q=q,mu=st['mu'],
                   gap=st['gap'],g=st['g'],gp=gp,F=st['J']**2,M=st['M'],
                   D=D,A_local=D*slope,A=D*S,A_equal_time=D*U,
                   A_frozen_g=D*S0,V=D*V,dgap=D*G,
                   fixed_V_D=.01/V,fixed_V_A=.01*S/V,
                   dA_dgp=D*(solve(st,R,1)[1]-S0))

if __name__=='__main__':
    rows=[]
    for n in (128,256,512,768):
        for p in P:
            rows.extend(run(n,p))
        save('bilayer.csv',rows)
    variants=[]
    for peak,width,tip in [(.14,.045,.035),(.16,.045,.035),(.17,.045,.035),
                            (.15,.065,.035),(.15,.035,.035),(.15,.045,.02),(.15,.045,.06)]:
        for p in P:
            variants.extend(run(384,p,peak,width,tip))
    save('variants.csv',variants)
