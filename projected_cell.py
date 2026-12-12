"""Spatial self-consistency and tunneling via finite-amplitude band folding."""
import numpy as np
from projected import uniform, response, observables, band, DRIVE, P, save
from calibrate import J0,mixture

class ProjectedCell:
    def __init__(self,n,L,h,asymmetric=False):
        self.asymmetric=asymmetric
        assert n%L==0
        self.n=n
        self.L=L
        self.q=h/L
        i=np.arange(L)
        self.x=-np.cos(2*np.pi*i*h/L)
        self.delta=(i[:,None]-i[None,:])%L
        k=2*np.pi*(np.arange(n)+.5)/n
        shift=2*np.pi*i/L
        x=k[:n//L,None,None]+shift
        y=k[None,:,None]+shift+.25*2*np.pi/n
        e,f=band(x,y)
        drive=band(x,y,DRIVE)[0]-DRIVE[-1]
        self.e=e.reshape(-1,L)
        self.drive=drive.reshape(-1,L)
        self.f=np.tile(f.reshape(-1,L),(2,1))
        self.h=np.tile(((np.cos(x)+np.cos(y))/2).reshape(-1,L),(2,1))

    def mat(self,a):
        v=np.fft.fft(a)
        if self.asymmetric: return v[self.delta]/self.L
        assert abs(v.imag).max()<1e-7
        return v.real[self.delta]/self.L

    def observe(self,p,chi,gap,mu,alpha,shift,amp,final=False,eta=.88,tip=.035,gamma=.05):
        L=self.L
        z=2*p/(1+p)
        Z=self.mat(z)
        S=self.mat(np.sqrt(z))
        C=self.mat(-4*alpha*chi)
        V=self.mat(amp*(DRIVE[-1]+shift)*self.x-mu)
        B=self.mat(z*amp*self.x)
        G=self.mat(gap)
        out=np.zeros((10,L),dtype=complex if self.asymmetric else float)
        if final: self.poles=[]
        for start in range(0,len(self.e),512):
            sl=slice(start,start+512)
            def avg(a): return (a[sl,:,None]+a[sl,None,:])/2
            h,f=avg(self.h),avg(self.f)
            diag=avg(self.e)*Z+avg(self.drive)*B+V+h*C
            off=f*G
            E,U=np.linalg.eigh(np.block([[diag,off],[off,-diag]]))
            E=E[:,None,:]
            pop=np.tanh(E/(2*8.617333262e-5*2.1))
            u,v=U[:,:L,:],U[:,L:,:]
            def add(idx,arr):
                values=arr.sum(0).ravel()
                out[idx]+=np.bincount(self.delta.ravel(),values.real,minlength=L)
                if self.asymmetric:
                    out[idx]+=1j*np.bincount(self.delta.ravel(),values.imag,minlength=L)
            g=(u*pop)@u.conj().transpose(0,2,1)
            add(0,g)
            add(1,-h*g)
            add(2,f*((u*pop)@v.conj().transpose(0,2,1)))
            if final:
                # Addition spectrum summed over every eigenmode before tunnel filtering
                add(5,S@((u*((1+pop)/2))@u.conj().transpose(0,2,1))@S)
                phi=1-eta+eta*self.f[sl,:,None]*self.f[sl,None,:]
                j=(u*(pop/(abs(E)+tip)))@v.conj().transpose(0,2,1)/2
                normal=(u*(gamma/np.pi/((E-.35)**2+gamma**2)))@u.conj().transpose(0,2,1)
                add(3,f*phi*(S@j@S))
                add(4,phi*(S@normal@S))
                for channel,filter_ in enumerate([1,self.f[sl,:,None]*self.f[sl,None,:]]):
                    add(6+2*channel,f*filter_*(S@j@S))
                    add(7+2*channel,filter_*(S@normal@S))
                if getattr(self,'collect',None) is not None:
                    self.collect(E[:,0,:],S@u,S@v,self.f[sl])
                if getattr(self,'spectra',False):
                    # Pole strength of the unfiltered electron on each site
                    Usite=np.fft.ifft(S@u,axis=1)*np.sqrt(L)
                    self.poles.append((E.ravel(),(abs(Usite)**2).transpose(1,0,2).reshape(L,-1)))
        return np.fft.ifft(out,axis=1).real/len(self.e)

    def run(self,p,shift,dj,eta,amp=1,J=J0):
        st=uniform(self.n,p,J)
        r=response(st,self.q,shift=shift,dJ=dj)
        A=mixture(observables(st,r),eta)[0]
        x=self.x
        # Even real fields. The zero mode of the density is fixed, the
        # uniform chemical potential is an additional unknown.
        L=self.L
        count=L//2+1
        def even(y): return y[np.minimum(np.arange(L),L-np.arange(L))]
        def evaluate(vec,final=False):
            local,chi,gap=[even(v) for v in vec[:-1].reshape(3,count)]
            alpha=1.5*J*(1+dj*x*amp)/(1+local)**2
            density,c,m,j,g,addition,*channels=self.observe(local,chi,gap,vec[-1],alpha,shift,amp,final,eta)
            residual=np.r_[np.stack([local-density,chi-c,gap-4*alpha*m])[:,:count].ravel(),local.mean()-p]
            if final:
                self.channels=np.stack(channels)
                return density,gap,j,g,addition
            return residual
        y0=np.array([p+r['D']*x*amp,st['chi']+r['dchi']*x*amp,st['gap']+r['dgap']*x*amp])
        vec=np.r_[y0[:,:count].ravel(),st['mu']]
        # Scaled inverse Broyden iteration. Last row enforces the density constraint.
        inv=np.eye(len(vec))
        inv[:count,:count]*=.3
        inv[count:2*count,count:2*count]*=.8
        inv[2*count:-1,2*count:-1]*=1.1
        inv[-1,-1]=-1
        inv[-1,:count]=1/count
        inv[:count,-1]=1
        residual=evaluate(vec)
        for it in range(80):
            err=max(abs(residual))
            if err<3e-8: break
            step=-inv@residual
            new=evaluate(vec+step)
            delta=new-residual
            inv+=np.outer(step-inv@delta,delta)/(delta@delta+1e-30)
            vec+=step
            residual=new
        else: raise RuntimeError((self.n,p,err))
        density,gap,j,g,addition=evaluate(vec,True)
        self.maps=np.stack([density,addition,gap,j,g,(j/g)**2])
        def harmonic(y):return 2*(x@y)/L
        def frac(y):return harmonic(y)/y.mean()
        return dict(n=self.n,q=self.q,p=p,amplitude=amp,J=J,shift=shift,dj=dj,eta=eta,
                    D=harmonic(density),addition=harmonic(addition),sum_error=max(abs(density-addition)),Dlin=r['D']*amp,mean=density.mean(),
                    A=frac((j/g)**2),Alin=A*amp,Agap=frac(gap),Agaplin=r['dgap']/st['gap']*amp,
                    Araw=frac(j**2),AN=frac(g),mean_proxy=np.mean((j/g)**2),error=err,it=it)

if __name__=='__main__':
    from calibrate import evaluate
    items=list(evaluate(384))
    info,obs=next((row,obs) for row,obs in items if row['p']==.17)
    eta=np.linspace(0,1,10001)
    eta=eta[np.argmin(abs(mixture(obs,eta)[0]-.119))]
    rows=[]
    for n,L,h in [(60,10,1),(100,10,1),(95,19,2),(160,10,1),(152,19,2)]:
        cell=ProjectedCell(n,L,h)
        maps=[]
        for p in P:
            row=cell.run(p,info['shift'],info['dJ'],eta)
            rows.append(row)
            maps.append(cell.maps)
            print(n,p,row['A'],row['Alin'],row['it'],flush=True)
            save('projected_cell.csv',rows)
        if n==152: np.save('results/local.npy',np.stack(maps))
