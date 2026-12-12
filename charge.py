"""Independent numerical integration following the Fig. 4 notebook at OSF 62fsa."""
from pathlib import Path
import numpy as np
from bilayer import save

def simpson(x,y):
    assert len(x)%2==1 and np.all(np.diff(x)>0)
    a,b=np.diff(x)[::2],np.diff(x)[1::2]
    return np.sum((a+b)/6*((2-b/a)*y[::2][:-1]+(a+b)**2/(a*b)*y[1::2]+(2-a/b)*y[2::2]))

def area(x,y,l,r):
    t=np.r_[l,x[(x>l)&(x<r)],r]
    return np.trapezoid(np.interp(t,x,y),t)

def analyze():
    folder=Path('inputs')
    theory=np.loadtxt(folder/'msc_LattAv_16x16x4.dat')
    exp=np.loadtxt(folder/'msc_Omahonny_digitized.txt')
    rows=[]
    proxies=[]
    for i,d in enumerate(theory[:,0],1):
        cu,o=[np.loadtxt(folder/f'Apical{i}.gc{j}') for j in (1,3)]
        x=cu[:,0]
        assert np.array_equal(x,o[:,0]) and x[2000]==0
        # The notebook uses column 4 (zero-based) for the rotated O projection.
        c,y,z,t=-2/np.pi*np.array([cu[:,2],o[:,4],o[:,2],o[:,6]])
        def integ(a): return simpson(x[:2001],a[:2001])
        rows.append(dict(distance=d,Cu=integ(c),O_pair=2*integ(y),
                       total=integ(c+2*1.38*y),trap=np.trapezoid((c+2*1.38*y)[:2001],x[:2001]),
                       O_unscaled=integ(c+2*y),alt_col2=integ(c+2*1.38*z),
                       alt_col6=integ(c+2*1.38*t)))
        for label,spec in [('Cu',c),('O',y),('combined',c+2*1.38*y)]:
            for l,r in [(0,.1),(0,.2),(0,.3),(.1,.2),(.1,.3),(.2,.3)]:
                ratio=area(x,spec,-r,-l)/area(x,spec,l,r)
                proxies.append(dict(distance=d,projection=label,low=l,high=r,ratio=ratio))
    save('occupation.csv',rows)
    save('asymmetry.csv',proxies)
    slopes=[]
    for key in list(rows[0])[1:]:
        y=np.array([row[key] for row in rows])
        slopes.append(dict(channel=key,change=y[-1]-y[0],harmonic=-.14*np.polyfit(theory[:,0],y,1)[0]))
    save('charge_sensitivity.csv',slopes)
    ref=[]
    for name,data in [('digitized',exp[:,:2])]+[(f'U{U}_{kind}',theory[:,[0,j+1]]) for j,(U,kind) in enumerate((u,k) for u in (9,8,10,11) for k in ('bare','prox'))]:
        x,y=data.T
        if name!='digitized': y=y*y/np.mean(y*y)
        slope,center=np.polyfit(x-2.44,y,1)
        ref.append(dict(source=name,slope=slope,center=center,A=.14*slope/center))
    save('reference.csv',ref)

if __name__=='__main__': analyze()
