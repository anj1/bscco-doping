"""Four pairs of conductance maps from O'Mahony et al., Fig. S7.
Use the topograph of the matched field, Fig. 4b, to assign phase.
"""
from pathlib import Path
from PIL import Image
import hashlib
import sys,subprocess,tempfile
from digitize import decode
import numpy as np
from bilayer import save

def low(root):
    n=346
    topo=np.asarray(Image.open(root/'refmap-000.png').resize((n,n),Image.Resampling.BOX))[:,:,0].astype(float)
    main=Image.open(root/'full-000.jpg').convert('RGB')
    check=Image.open(root/'full-001.jpg').convert('RGB')
    palette=np.asarray(check)[1828:1843,666:847,:].mean(0)
    y,x=np.indices(topo.shape)/n
    use=(y>.014)&(x>.014)&(y<.985)&(x<.985)&~(((y<.136)&((x<.17)|(x>.54)))|((x<.37)&(y>.70)))
    def crop(a,left,top,size):
        return np.array(a.crop((left,top,left+size,top+size)).resize((n,n),Image.Resampling.BOX))
    def corr(a,b):return np.corrcoef(a[use],b[use])[0,1]
    f=np.fft.fftfreq(n)*n
    a,b=np.meshgrid(f,f)
    rows=[]
    def fit(t,w):
        F=np.fft.fft2(t)
        j,i=np.unravel_index(np.argmax(abs(F)*(abs(a)<3)*(b>=6)*(b<=10)),F.shape)
        z=np.fft.ifft2(F*np.exp(-((a-f[i])**2+(b-f[j])**2)/(2*(w*f[j])**2)))
        ph=np.angle(z)[use]
        X=np.array([np.ones(len(ph)),x[use]-.5,y[use]-.5,-np.cos(ph),np.sin(ph),np.cos(2*ph),np.sin(2*ph)]).T
        return np.linalg.pinv(X)
    topos=[topo]+[crop(main,490,top,539)[:,:,0].astype(float) for top in [161,766]]
    for k,t in enumerate(topos): print('Matched topograph',k,corr(t,topo),corr(t,topo[::-1]))
    for i,(bias,top) in enumerate(zip([14.,10.5,7.,3.5],[106,535,964,1393])):
        q=[decode(crop(check,left,top,410),palette,0,14.5) for left in [334,765]]
        for j,s in enumerate(q):
            for k,t in enumerate(topos):
                for w in ([.10,.15,.20] if k==0 else [.15]):
                    X=fit(t,w)
                    mean,_,_,A,B,U,W=X@s[use]
                    rows.append(dict(V=bias*.001,channel=j+1,topograph=k,width=w,mean=mean,
                                 absA=A,A=A/mean,B=B/mean,C=U/mean,sigma=s[use].std(),
                                 alignment=corr(t,topo),repeat=corr(*q),flip=corr(q[0][::-1],q[1]),
                                 sat=np.mean((s[use]<=0)|(s[use]>=14.5))))
                    if w==.15 and k==0:
                        print(j+1,bias,*[round(rows[-1][key],5) for key in ['mean','A','B','sigma','repeat','flip','sat']])
    save('low_bias.csv',rows)

if __name__=='__main__':
    src=Path(sys.argv[1])
    assert hashlib.sha256(src.read_bytes()).hexdigest()=='38089807ab7038ee288650e88318c00ce019356a0867cc728617a627c2d9cd01'
    with tempfile.TemporaryDirectory() as d:
        for first,last,label,kind in [('16','16','refmap','png'),('44','46','full','j')]:
            subprocess.run(['pdfimages','-f',first,'-l',last,'-'+kind,str(src),d+'/'+label],check=True)
        low(Path(d))
