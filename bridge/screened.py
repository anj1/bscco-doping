"""Read independent screened matrix elements and displace the bilayer.
The colored-marker readings determine structural derivatives only. No pairing data.
"""
if __name__ == '__main__':
    from bridge_limits import cap_memory
    cap_memory()

from pathlib import Path
import numpy as np
from response_model import HOME,save
from geometry import environment

# Morée et al., Table II, cGW+LRFB, energies in eV (Bi-2212, delta=.2).
# Sufficient for one open square in each layer.
CGW=dict(t=.451,t2=.133,tp0=-.098,U=4.226,V=.915,V2=.518,Vp0=.643,Vp1=.463,Vp2=.368)

def read_markers(delta=0.):
    path=HOME/'inputs'/'moree6.csv'
    a=np.genfromtxt(path,delimiter=',',names=True,dtype=None,encoding='utf8')
    # Affine conversion from two widely separated tick centers in the native bitmap.
    def scale(key,i,j,base,top):
        return top+(a[key]+delta-i)*(base-top)/(j-i)
    r=scale('ratio_y',83,486,7.5,9.5)
    U=scale('U_y',165,621,3.7,4.3)
    t=scale('t_y',173,522,.47,.53)
    v=scale('v_y',199,506,14.9,15.5)
    R=scale('R_y',124,559,.25,.28)
    if not delta:
        assert np.max(abs(r-U/t))<.008 and np.max(abs(R-U/v))<.0004
    return [dict(color=k['color'],buckling=k['buckling'],d=k['d'],ratio=r[i],U=U[i],
                 t=t[i],v=v[i],R=R[i],check=U[i]/t[i]) for i,k in enumerate(a)]

def coordinates():
    rows=[]
    for i in range(1,5):
        atoms,_,_=environment(i)
        rows.append((atoms[-1][1][-1],abs(atoms[2][1][-1])))
    return np.array(rows)

def model(d,buckling,curve='green',coul='fixed',scale='cgw',markers=None):
    """Base is the tabulated cGW structure d=2.30, b=.27.
    Fixed-buckling derivatives are transferred at fixed electronic scale.
    For a curve that changes b, anchor at the reference blue marker.
    """
    if markers is None:markers=read_markers()
    a,b,c=markers[:3],markers[3:6],markers[6]
    def along(m,k,z):
        i=int(z>m[1]['d'])
        return m[i][k]+(z-m[i]['d'])*(m[i+1][k]-m[i][k])/(m[i+1]['d']-m[i]['d'])
    def value(k):
        g=along(a,k,d);u=along(b,k,d)
        if curve=='green':return g,a[1][k]
        if curve=='blue':return u,b[1][k]
        if curve=='CIF':
            # Fractional interpolation in squared buckling, even for a layer
            # with reflection symmetry. The yellow point checks this choice.
            w=(buckling/.27)**2
            return g*(1-w)+u*w,b[1][k]
        if curve=='yellow':
            return g+c[k]-a[2][k],b[1][k]
        raise ValueError(curve)
    v={k:value(k) for k in ['U','t','v','R']}
    def shift(k):
        z,base=v[k]
        if scale=='cgw':return CGW[k]*z/base
        if scale=='gga':return z
        raise ValueError(scale)
    t,U=shift('t'),shift('U')
    f={'fixed':1.,'U':v['U'][0]/v['U'][1],'R':v['R'][0]/v['R'][1],'onsite':0.}[coul]
    return dict(CGW,t=t,U=U,**{k:CGW[k]*f for k in CGW if k.startswith('V')})

def exchange(q):
    return 8*q['t']**2/((q['U']-q['V'])+np.hypot(q['U']-q['V'],4*q['t']))

def run():
    m=read_markers()
    save('markers.csv',m)
    for curve in ['green','blue','CIF','yellow']:
        q=[model(d,b,curve) for d,b in coordinates()]
        print(curve,[round(exchange(r),6) for r in q])
if __name__=='__main__':run()
