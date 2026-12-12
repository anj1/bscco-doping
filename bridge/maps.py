"""Separate W-tip spectral shape test and retrospective joint SJTM image check."""
if __name__ == '__main__':
    from bridge_limits import cap_memory
    cap_memory()

import hashlib,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from response_model import OUT,save
from digitize import decode,extract

def W_tip(root):
    image=Image.open(root/'edge-003.png').convert('RGB')
    palette=Image.open(root/'edge-004.png').convert('RGB')
    N=343
    g=decode(np.array(image.resize((N,N),Image.Resampling.BOX)),
             np.array(palette.resize((1,256)))[::-1,0,:],12,32)
    t=(np.arange(N)+.5)/N
    V=178.51/(254.567384-146.420018)*(t-.5)
    rows=[]
    for cycles in [7.,7.1]:
        phase=2*np.pi*cycles*(t-.525)+np.pi
        X=np.column_stack([np.ones(N),-np.cos(phase),np.sin(phase),t-.5,np.cos(2*phase),np.sin(2*phase)])
        def mode(v):
            b=np.linalg.lstsq(X,v,rcond=None)[0]
            return list(b[1:3]/b[0])
        for sign in [1,-1]:
            for top in [.35,.45,.55,.65,.7]:
                W=g[:,(V*sign>0)&(V*sign<=top)].mean(1)
                for v in [.10,.15,.20,.25,.30,.35,.40]:
                    a=g[:,abs(V*sign-v)<.025].mean(1)
                    x,y=mode(a/W)
                    r,s=mode(a)
                    l,m=mode(W)
                    rows.append(dict(cycles=cycles,pol=sign,integration=top,v=v,shape=x,quadrature=y,
                                     differential=r,integral=l,mean=a.mean(),spread=np.ptp(a)))
    save('normal_tip.csv',rows)
    return rows

def image_data(root):
    top,pair,filtered,R,g=extract(root)
    n=len(top)
    y,x=np.indices(top.shape)/n
    fx,fy=np.meshgrid(*(np.fft.fftfreq(n)*n,)*2)
    F=np.fft.fft2(top)
    j,i=np.unravel_index(np.argmax(abs(F)*(abs(fx)<3)*(fy>=6)*(fy<=10)),F.shape)
    assert (i,j)==(0,7)
    clean=~(((y<.14)&((x<.17)|(x>.78)))|((x<.37)&(y>.70)))
    for width in [.10,.15,.20]:
        z=np.fft.ifft2(F*np.exp(-(fx**2+(fy-j)**2)/(2*(width*j)**2)))
        ph=np.angle(z)
        for trim in [0,1]:
            use=clean & (np.maximum(abs(y-.5),abs(x-.5))<.5-trim/j)
            u=ph[use]
            X=np.array([np.ones(len(u)),x[use]-.5,y[use]-.5,-np.cos(u),np.sin(u),np.cos(2*u),np.sin(2*u)]).T
            Y=np.column_stack([w[use] for w in (g,R,g*R**2/1000)])
            yield width,trim,u,x[use],y[use],X,Y

def project(x,phase):
    # Periodic trigonometric interpolation of a reflection-symmetric signal.
    n=len(x)
    c=np.fft.rfft(x)/n
    assert abs(c.imag).max()<2e-8
    c[0]/=2
    if n%2==0:c[-1]/=2
    return 2*np.cos(phase[:,None]*np.arange(len(c)))@c.real

def design_signals(model):
    data=np.genfromtxt(OUT/('sites_'+model+'.csv'),delimiter=',',names=True,dtype=None,encoding='utf8')
    v=data[(data['p']==.17)&(data['n']==160)&(data['mode']=='archive')]
    assert len(v)==10
    j,n,g=v['J_pair'],v['charge'],v['gap']
    return np.column_stack(((j*g/n)**2,1/g,(j/n)**2))

def common(root,models):
    rows=[];dist=[]
    for width,trim,u,x,y,X,Y in image_data(root):
        b=np.linalg.lstsq(X,Y,rcond=None)[0]
        ref=b[3]/b[0]
        qd=b[4]/b[0]
        # The distribution is a spatial sensitivity diagnostic for a single field.
        K=2 if trim else 3
        tile=np.floor(K*x).astype(int)+K*np.floor(K*y).astype(int)
        xx=np.stack([X[tile==k].T@X[tile==k] for k in range(K*K)])
        xy=np.stack([X[tile==k].T@Y[tile==k] for k in range(K*K)])
        rng=np.random.default_rng(8905)
        counts=rng.multinomial(K*K,[1/K**2]*(K*K),size=8000)
        coef=np.linalg.solve(np.einsum('bk,kij->bij',counts,xx),np.einsum('bk,kij->bij',counts,xy))
        vals=coef[:,3]/coef[:,0]
        cov=np.cov(vals.T)
        cov6=np.cov(np.column_stack((vals,coef[:,4]/coef[:,0])).T)
        for name in models:
            A=design_signals(name)
            yh=np.stack([project(col,u) for col in A.T],axis=1)
            c=np.linalg.lstsq(X,yh,rcond=None)[0]
            pred=c[3]/c[0]
            delta=pred-ref
            d6=np.r_[delta,c[4]/c[0]-qd]
            # Compare distances to the empirical resampling spread, without
            # assumptions about independent crystals or nominal p-values.
            md=lambda d,C:float(np.sqrt(d@np.linalg.solve(C,d)))
            for k,label in enumerate(['g0','R','P']):
                l,m,h=np.quantile(vals[:,k],[.025,.5,.975])
                rows.append(dict(model=name,width=width,trim=trim,channel=label,pred=pred[k],
                                 image=ref[k],quad=qd[k],low=l,mid=m,high=h))
            dist.append(dict(model=name,width=width,trim=trim,mahal3=md(delta,cov),
                             mahal6=md(d6,cov6),rms=np.linalg.norm(delta)))
    save('map_channels.csv',rows);save('map_residuals.csv',dist)

def run(pdf,models):
    assert hashlib.sha256(pdf.read_bytes()).hexdigest()=='38089807ab7038ee288650e88318c00ce019356a0867cc728617a627c2d9cd01'
    from bridge_limits import share_memory
    with share_memory(1), tempfile.TemporaryDirectory() as tmp:
        for page,label in [('14','edge'),('16','refmap'),('48','s8')]:
            subprocess.run(['pdfimages','-f',page,'-l',page,'-png',str(pdf),tmp+'/'+label],check=True)
        w=W_tip(Path(tmp))
        for r in w:
            if r['cycles']==7 and r['pol']==1 and r['v']==.35:
                print('W',r['integration'],r['shape'],r['quadrature'])
        common(Path(tmp),models)
if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2:] or ['cas2Jpt','natural3'])

