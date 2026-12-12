"""Finite-amplitude check by explicit diagonalization in a folded Brillouin zone."""
import numpy as np
from bilayer import P,D,DRIVE,band,uniform,response,save,solve

class Cell:
    def __init__(self,n,L=10,harm=1):
        assert n%L==0
        self.L=L
        self.harm=harm
        i=np.arange(L)
        self.x=-np.cos(2*np.pi*harm*i/L)
        self.delta=(i[:,None]-i[None,:])%L
        k=2*np.pi*(np.arange(n)+.5)/n
        shift=2*np.pi*i/L
        e,f=band(k[:n//L,None,None]+shift,k[None,:,None]+shift)
        self.e=e.reshape(-1,L)
        self.drive=band(k[:n//L,None,None]+shift,k[None,:,None]+shift,DRIVE)[0].reshape(-1,L)
        self.f=np.tile(f.reshape(-1,L),(2,1))
        self.vertex=(self.f[:,:,None]+self.f[:,None,:])/2
        self.n=n

    def observe(self,v,gap,tip=.035,amplitude=0,kelvin=0):
        L=self.L
        def matrix(a):
            assert np.max(abs(np.fft.fft(a).imag))<1e-9
            return np.fft.fft(a).real[self.delta]/L
        V=matrix(v)
        G=matrix(gap)
        modulation=matrix(self.x)*amplitude
        out=np.zeros((3,L))
        for start in range(0,len(self.e),512):
            sl=slice(start,start+512)
            z=self.e[sl,:,None]*np.eye(L)+V
            if amplitude:
                z+=.5*(self.drive[sl,:,None]+self.drive[sl,None,:])*modulation
            h=self.vertex[sl]*G
            H=np.block([[z,h],[h,-z]])
            E,U=np.linalg.eigh(H)
            pop=np.tanh(E/(2*8.617333262e-5*kelvin)) if kelvin else np.sign(E)
            for j,weight in enumerate([pop,pop/(abs(E)+tip)]):
                K=(U[:,:L,:]*weight[:,None,:])@U.transpose(0,2,1)
                if j==0:
                    out[0]+=np.bincount(self.delta.ravel(),K[:,:,:L].sum(0).ravel(),minlength=L)
                out[j+1]+=np.bincount(self.delta.ravel(),(.5*K[:,:,L:]*self.vertex[sl]).sum(0).ravel(),minlength=L)
        return np.fft.ifft(out,axis=1).real/len(self.e)

    def run(self,p,scale=1):
        n,L=self.n,self.L
        st=uniform(n,p)
        target=p+D*scale*self.x
        # Interpolate uniform g over a small interval at fixed grid resolution.
        nodes=np.linspace(-.014,.014,9)
        vals=[uniform(n,p+t)['g'] for t in nodes]
        gfit=np.polynomial.Polynomial.fit(nodes,vals,6)
        g=gfit(target-p)+st['g']-gfit(0)
        gp=gfit.deriv()(0)
        R=[response(st,j/L) for j in range(L//2+1)]
        inv=np.linalg.inv(np.array([[r[0],[-st['g']*r[1,0],1-st['g']*r[1,1]]] for r in R]))
        V,S,_,dgap=solve(st,R[self.harm],gp)
        state=np.array([-st['mu']+V*(target-p),st['gap']+dgap*(target-p)])
        for it in range(60):
            charge,M,J=self.observe(*state)
            residual=np.array([charge-target,state[1]-g*M])
            err=np.max(abs(residual))
            if err<2e-8: break
            step=np.einsum('kij,jk->ik',inv,np.fft.rfft(residual))
            state-=.78*np.fft.irfft(step,n=L)
        else: raise RuntimeError((n,p,err))
        def amp(y): return 2*(self.x@y)/L
        A=amp(J**2)/np.mean(J**2)
        return dict(n=n,L=L,q=self.harm/L,p=p,scale=scale,iterations=it+1,error=err,
                    D=amp(charge),V=amp(state[0]),gap=amp(state[1]),
                    A=A,A_linear=D*scale*S,mean_J2=np.mean(J**2),
                    A_M=amp(M**2)/np.mean(M**2))

if __name__=='__main__':
    rows=[]
    for n,L,h in [(60,10,1),(100,10,1),(160,10,1),(152,19,2),(160,20,3)]:
        cell=Cell(n,L,h)
        for p in P:
            row=cell.run(p)
            rows.append(row)
            print(row,flush=True)
            save('supercell.csv',rows)
