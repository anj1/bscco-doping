"""Independent weak-tunneling calculation with a uniform superconducting bilayer tip.

The contact matrix connects two local form factors f^m and f^(m+1) on each
side. The tip is tetragonal. There is one pair cross term and two normal terms.
"""
import numpy as np
from bilayer import save,P
from projected import uniform,point
from projected_cell import ProjectedCell
from intervene import constrained
from transfer import read

class Histogram:
    def __init__(self,L,step,upper=1.8):
        self.L,self.step=L,step
        self.M=round(upper/step)
        self.energy=np.arange(-self.M,self.M+1)*step
        self.even=np.zeros((3,L,len(self.energy)))
        self.odd=np.zeros((2,L,self.M+1))

    def add(self,E,normal,pair):
        def deposit(A,x,w):
            k=np.floor(x).astype(int)
            assert min(k)>=0 and max(k)<A.shape[-1]-1
            z=x-k
            for a,b in zip(A,w):
                a+=np.bincount(k,b*(1-z),minlength=len(a))
                a+=np.bincount(k+1,b*z,minlength=len(a))
        x=E.ravel()/self.step
        for i,r in enumerate(normal): deposit(self.even[i],x+self.M,r)
        for i,r in enumerate(pair): deposit(self.odd[i],np.maximum(abs(x),1),r)  # avoid a spurious zero-energy bin

    def collect(self,E,u,v,f):
        def channel(b,m):
            w=np.fft.ifft(b*f[:,:,None]**m,axis=1)*np.sqrt(self.L)
            return w.transpose(1,0,2).reshape(self.L,-1)
        U=[channel(u,m) for m in range(3)]
        V=[channel(v,m) for m in range(3)]
        norm=[abs(z)**2 for z in U]
        # Symmetrize, then include both poles with opposite occupation signs.
        pair=[np.real(U[i]*V[i+1].conj()+U[i+1]*V[i].conj())*.5*np.sign(E.ravel()) for i in [0,1]]
        self.add(E,norm,pair)

    def normalize(self,count):
        self.even/=count
        self.odd/=count

    def spectrum(self,width):
        N=len(self.energy)
        z=np.fft.fftfreq(2*N)*(2*N)*self.step
        a=width/np.pi/(z*z+width*width)
        def conv(b):
            return np.fft.irfft(np.fft.rfft(self.even,n=2*N)*np.fft.rfft(b),n=2*N)[:,:,:N]
        return conv(a),conv(-2*z*a/(z*z+width*width))

def uniform_tip(p,J,step,n=320):
    st=uniform(n,p,J)
    e,d,E,f=point(st,0)[:4]
    f=np.broadcast_to(f,E.shape).ravel()
    xi=e.ravel()/E.ravel()
    v=(d/E).ravel()
    t=Histogram(1,step)
    for s in [-1,1]:
        t.add(s*E,[((1+s*xi)*f**(2*m)/2)[None,:] for m in range(3)],
              [(v*f**(2*m+1)/2)[None,:] for m in range(2)])
    t.normalize(E.size)
    np.testing.assert_allclose(t.even.sum(-1).ravel(),[1,.25,9/64],atol=1e-11)
    return t

def kernel(t):
    # Equal-time anomalous propagators contracted through 1/(E_s+E_t).
    # Direct summation on successive energy slabs to limit peak memory.
    y=t.energy[t.M:]
    assert np.max(abs(t.odd[:,:,0]))<1e-13
    out=np.empty((2,len(y)))
    for i in range(0,len(y),256):
        out[:,i:i+256]=t.odd[:,0,1:]@(1/(y[None,i:i+256]+y[1:,None]))
    return out

def conductance(s,t,width,bias):
    # I(V)=integral_0^V rho_t(-y) rho_s(V-y) dy for positive bias.
    # Negative bias exchanges particle and hole roles. Use the exact derivative.
    S,grad=s
    T,_=t
    bot=S.shape[-1]//2
    z=np.sign(bias)
    k=round(abs(bias)/width)
    assert abs(k*width-abs(bias))<1e-8
    arg=np.arange(k+1)*int(z)
    tip=T[:,:,bot-arg]
    return tip[:,:,-1]*S[:,:,bot]+z*np.trapezoid(tip*grad[:,:,bot+arg[::-1]],dx=width,axis=2)

def predict(J,G,x,u):
    # Relative channel intensities before normalizing the site harmonics.
    a=np.atleast_1d(u)[:,None]
    norm=(1-a)*G[0]+a*G[1]
    if norm.min()<=0: raise ValueError('nonpositive conductance')
    amp=(J/norm)**2
    return 2*(amp@x)/amp.sum(1)

def observe(n,h):
    t=read('training.csv')[-1]
    J,dj=t['J'],t['dj']
    shift=read('spectral_fit.csv')[0]['offset']
    cell=ProjectedCell(n,10,1)
    x=cell.x
    def record(p):
        arr=Histogram(cell.L,h)
        cell.collect=arr.collect
        cell.run(p,shift,dj,t['eta'],J=J)
        arr.normalize(len(cell.e))
        local=cell.maps[0].copy()
        z=2*local/(1+local)
        np.testing.assert_allclose(arr.even[0].sum(1),z,atol=3e-8)
        E=arr.energy
        for m in [0,1]:
            # Verify against the production model using its own spectral kernels.
            q=arr.odd[m]@(1/(abs(E[arr.M:])+.035))/2
            g=arr.even[m]@(.05/np.pi/((E-.35)**2+.05**2))
            np.testing.assert_allclose(g,cell.channels[2*m+1],rtol=3e-5)
            np.testing.assert_allclose(q,cell.channels[2*m],rtol=1e-4)
        return arr
    data={p:record(p) for p in P}
    return J,x,data

def run(n=100,step=.00025):
    J,x,data=observe(n,step)
    rows=[]
    grid=np.linspace(.0001,.9999,10001)
    for pt in [.17,.13,.21]:
        t=uniform_tip(pt,J,step)
        K=kernel(t)
        pair={p:np.einsum('ijk,ik->ij',a.odd,K) for p,a in data.items()}
        for gamma in [.025,.05,.0125]:
            s={p:v.spectrum(gamma) for p,v in data.items()}
            tip=t.spectrum(gamma)
            for V in [.35,.30,.40,-.35]:
                g={p:conductance(a,tip,step,V) for p,a in s.items()}
                for m in [0,1]:
                    fr=lambda y:2*y@x/y.sum()
                    ref=g[.17][m:m+2]
                    # NNLS here is a one-dimensional search over positive intensities.
                    if min(a[m:m+2].min() for a in g.values())<=0:
                        # Keep only mixing coefficients with positive conductance everywhere.
                        valid=grid.copy()
                        for v in g.values():
                            valid=valid[np.min((1-valid[:,None])*v[m]+valid[:,None]*v[m+1],axis=1)>0]
                    else: valid=grid
                    if len(valid):
                        a=predict(pair[.17][m],ref,x,valid)
                        u=valid[np.argmin(abs(a-.119))]
                    else:
                        a=np.array([np.nan])
                        u=np.nan
                    for p in P:
                        v=g[p][m:m+2]
                        G=(1-u)*v[0]+u*v[1]
                        sig=pair[p][m]
                        A=predict(sig,v,x,u)[0]
                        rows.append(dict(n=n,step=step,pt=pt,gamma=gamma,V=V,m=m,p=p,
                                         low=a.min(),high=a.max(),fit=u,A=A,J2=fr(sig**2),
                                         AN=fr(G),minG=G.min(),Nvalid=len(valid),
                                         equal=fr((sig/v.mean(0))**2) if v.mean(0).min()>0 else np.nan))
                if pt==.17 and V==.35:
                    print(gamma,*[[round(float(r[k]),4) for k in ['low','high','fit','A','J2','AN']] for r in rows[-12::5]],flush=True)
        save(f'contact{n}.csv',rows)

if __name__=='__main__':
    import sys
    n=int(sys.argv[1]) if len(sys.argv)>1 else 100
    run(n,.00025 if n==100 else .000125)
