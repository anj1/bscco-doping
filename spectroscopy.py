"""Finite modulation, explicit spectral peaks, alternate spectral calibration."""
from projected_cell import ProjectedCell
from calibrate import *
from predictions import fitref

def gapmap(cell,scale,gamma):
    energy=np.concatenate([s[0] for s in cell.poles])
    w=np.concatenate([s[1] for s in cell.poles],axis=1)
    # Deposit with linear weights on a 0.05 meV mesh, then Lorentzian convolution.
    h=.00005
    ind=np.floor(energy/h).astype(int)
    frac=energy/h-ind
    ind-=ind.min()
    bins=ind.max()+2
    hist=np.stack([np.bincount(ind,weights=y*(1-frac),minlength=bins)+
                   np.bincount(ind+1,weights=y*frac,minlength=bins) for y in w])
    length=2*bins
    kernel=gamma/np.pi/((np.fft.fftfreq(length)*length*h)**2+gamma**2)
    dos=np.fft.irfft(np.fft.rfft(hist,n=length)*np.fft.rfft(kernel),n=length)[:,:bins]/len(cell.e)
    axis=(np.arange(bins)+np.floor(energy.min()/h))*h
    def peak(sign):
        use=(axis*sign>.45*scale)&(axis*sign<1.5*scale)
        values=[]
        for row in dos:
            idx=np.where(use&(row>np.roll(row,1))&(row>np.roll(row,-1)))[0]
            if len(idx)==0:
                values.append(np.nan)
                continue
            i=idx[np.argmax(row[idx])]
            values.append(axis[i]+h*(row[i-1]-row[i+1])/(row[i-1]+row[i+1]-2*row[i])/2)
        return np.array(values)
    return (peak(1)-peak(-1))/2

def scan(n,L,h,dj,J=J0,training=False,frozen=None,archive=None):
    cell=ProjectedCell(n,L,h)
    cell.spectra=True
    shift=response(uniform(384,.17,J),0,force=D0,dJ=dj)['shift']
    rows=[]
    def frac(y):return 2*(y@cell.x)/y.sum(-1)
    for p in ([.17,.13,.15] if training else [.17,.13,.15,.12,.14,.16,.19,.21]):
        row=cell.run(p,shift,dj,0,J=J)
        j0,g0,j1,g1=cell.channels
        if p==.17:
            t=np.linspace(0,1,10001)[:,None]
            signal=frac((((1-t)*j0+t*j1)/((1-t)*g0+t*g1))**2)
            eta=float(t[np.argmin(abs(signal-.119)),0])
        if frozen is not None: eta=frozen
        j=(1-eta)*j0+eta*j1
        g=(1-eta)*g0+eta*g1
        if archive is not None: archive[p]=np.stack([*cell.maps[:3],j,g,(j/g)**2])
        scale=uniform(n,p,J)['gap']
        gaps=gapmap(cell,scale,.004)
        smooth=gapmap(cell,scale,.008)
        rows.append(dict(n=n,q=h/L,J=J,p=p,dj=dj,offset=shift,eta=eta,
                         D=row['D'],sum_error=row['sum_error'],A=frac((j/g)**2),AN=frac(g),Araw=frac(j**2),
                         gap=gaps.mean(),Apeak=frac(gaps),smooth=smooth.mean(),Asmooth=frac(smooth),
                         Agap=row['Agap'],error=row['error']))
    return rows

if __name__=='__main__':
    rows=[]
    for n,L,h in [(100,10,1),(160,10,1),(152,19,2)]:
        for dj in [-.22,-.28]:
            rows.extend(scan(n,L,h,dj))
            save('spectroscopy.csv',rows)
            print(n,dj,np.mean([t['Apeak'] for t in rows[-8:-5]]),flush=True)
