"""Diagnostic digitization of O'Mahony et al. arXiv:2108.03655 figures 4 and S8.
Requires pdfimages from Poppler. No published panels are redistributed.
"""
import hashlib, subprocess,sys,tempfile
from pathlib import Path
from PIL import Image
import numpy as np
from bilayer import save

def decode(img,palette,low,high):
    values=np.asarray(palette,dtype=float)
    pix=img.reshape(-1,3).astype(float)
    out=[]
    for batch in np.array_split(pix,64):
        dist=(batch**2).sum(1)[:,None]+(values**2).sum(1)-2*batch@values.T
        out.extend(np.argmin(dist,axis=1))
    return low+(high-low)*np.reshape(out,img.shape[:2])/(len(values)-1)

def extract(root):
    def raw(i): return Image.open(root/f'refmap-{i:03}.png').convert('RGB')
    n=346
    def grid(i): return np.array(raw(i).resize((n,n),Image.Resampling.BOX))
    top=grid(0)[:,:,0].astype(float)
    def color(i): return np.array(raw(i).resize((1,256))) [::-1,0,:]
    pair=decode(grid(8),color(9),0,6)
    filtered=decode(grid(10),color(11),1.4,2)
    pic=np.array(Image.open(root/'s8-000.png').convert('RGB'))
    rn=decode(pic[19:365,125:471],pic[376:383,219:377].mean(0),7,40)
    g=decode(pic[408:754,125:471],pic[769:776,221:379].mean(0),0,12)
    return top,pair,filtered,rn,g

def audit(root):
    top,pair,filtered,rn,g=extract(root)
    from lattice import lattice
    lattice(top)
    n=len(top)
    y,x=np.indices(top.shape)/n
    f=np.fft.fftfreq(n)*n
    a,b=np.meshgrid(f,f)
    F=np.fft.fft2(top)
    j,i=np.unravel_index(np.argmax(abs(F)*(abs(a)<3)*(b>=6)*(b<=10)),F.shape)
    clean=~(((y<.14)&((x<.17)|(x>.78)))|((x<.37)&(y>.70)))
    out=[]
    blocks=[]
    absolute=[]
    for label,values in [('R_Mohm',rn[clean]),('G_nS',1000/rn[clean]),('slope_nS',g[clean])]:
        absolute.append(dict(channel=label,mean=values.mean(),median=np.median(values),
                             p05=np.quantile(values,.05),p95=np.quantile(values,.95),
                             bottom=(values==values.min()).mean(),top=(values==values.max()).mean()))
    save('absolute.csv',absolute)
    for width in (.10,.15,.20):
        z=np.fft.ifft2(F*np.exp(-((a-f[i])**2+(b-f[j])**2)/(2*(width*f[j])**2)))
        ph=np.angle(z)
        for trim in [0,1]:
            mask=(np.maximum(abs(y-.5),abs(x-.5))<.5-trim/f[j])
            for common in (False,True):
                use=mask & clean if common else mask
                u=ph[use]
                design=np.array([np.ones(len(u)),x[use]-.5,y[use]-.5,np.cos(u),np.sin(u),np.cos(2*u),np.sin(2*u)]).T
                channels=dict(unfiltered=pair,filtered=filtered)
                if common:
                    channels.update(R=rn,g=g,product=g*rn**2/1000,conductance=1/rn)
                imgs=np.stack([img[use] for img in channels.values()],axis=1)
                coeffs=np.linalg.lstsq(design,imgs,rcond=None)[0]
                for name,coeff in zip(channels,coeffs.T):
                    out.append(dict(panel=name,cycles=f[j],horizontal=f[i],width=width,trim=trim,
                                    common=int(common),mean=coeff[0],cos=coeff[3],sin=coeff[4],
                                    A=-coeff[3]/coeff[0],B=coeff[4]/coeff[0]))
                if width==.15 and common:
                    # Contiguous spatial tiles, each side >2 periods in full field.
                    rng=np.random.default_rng(404)
                    tile=(3*x[use]).astype(int)+3*(3*y[use]).astype(int)
                    xx=np.stack([design[tile==k].T@design[tile==k] for k in range(9)])
                    xy=np.stack([design[tile==k].T@imgs[tile==k] for k in range(9)])
                    counts=rng.multinomial(9,[1/9]*9,size=3000)
                    if trim: # only four large blocks fit in trimmed region
                        tile=(x[use]>.5).astype(int)+2*(y[use]>.5).astype(int)
                        xx=np.stack([design[tile==k].T@design[tile==k] for k in range(4)])
                        xy=np.stack([design[tile==k].T@imgs[tile==k] for k in range(4)])
                        counts=rng.multinomial(4,[.25]*4,size=3000)
                    c=np.linalg.solve(np.einsum('bk,kij->bij',counts,xx),np.einsum('bk,kij->bij',counts,xy))
                    for name,samples in zip(channels,(-c[:,3]/c[:,0]).T):
                        l,m,h=np.quantile(samples,[.025,.5,.975])
                        blocks.append(dict(panel=name,trim=trim,low=l,median=m,high=h))
    save('tiles.csv',blocks)
    save('digitized.csv',out)
    # S8 has labels and scalebar in the image, exclude the annotated corners.
    clean=~(((y<.14)&((x<.17)|(x>.78)))|((x<.37)&(y>.70)))
    def corr(u,v): return np.corrcoef(u[clean],v[clean])[0,1]
    product=g*rn**2/1000
    slope,intercept=np.polyfit(pair[clean],product[clean],1)
    save('registration.csv',[dict(correlation=corr(pair,product),mirror_x=corr(pair[:,::-1],product),
        mirror_y=corr(pair[::-1],product),slope=slope,offset=intercept,rg=corr(g,rn))])
    print('S8 correlation and product checks',corr(g,rn),corr(pair,g*rn**2/1000),
          corr(pair[:,::-1],g*rn**2/1000),corr(pair[::-1],g*rn**2/1000))
    print('Fourier modes',[(i,abs(np.fft.rfft(top.mean(1))[i])) for i in range(6,10)])

def edges(root):
    # Fig. 3c is already Fourier filtered. Use pi tick marks, never spectra, for phase.
    image=Image.open(root/'edge-003.png').convert('RGB')
    palette=Image.open(root/'edge-004.png').convert('RGB')
    g=decode(np.array(image.resize((343,343),Image.Resampling.BOX)),
             np.array(palette.resize((1,256)))[::-1,0,:],12,32)
    n=len(g)
    t=(np.arange(n)+.5)/n
    span=178.51/(254.567384-146.420018)
    v=span*(t-.5)
    rows=[]
    for periods in [7,7.1]:
        phase=2*np.pi*periods*(t-.525)+np.pi
        design=np.column_stack([np.ones(n),-np.cos(phase),np.sin(phase),t-.5,
                                np.cos(2*phase),np.sin(2*phase)])
        def fit(label,y):
            valid=np.isfinite(y)
            if valid.sum()<10: return
            m,A,B=np.linalg.lstsq(design[valid],y[valid],rcond=None)[0][:3]
            rows.append(dict(cycles=periods,channel=label,mean=m,cos_signed=A,sin=B,
                             fraction=A/m,valid=valid.mean()))
        for threshold in (19,20,21):
            def crossing(spec):
                idx=np.flatnonzero((spec[:-3]<threshold)&(spec[1:-2]>=threshold)&
                                   (spec[2:-1]>=threshold)&(spec[3:]>=threshold))
                if len(idx)==0: return np.nan
                i=idx[0]
                return (i+(threshold-spec[i])/(spec[i+1]-spec[i]))*span/n
            pos=np.array([crossing(line[n//2:]) for line in g])
            neg=-np.array([crossing(line[n//2::-1]) for line in g])
            fit(f'occupied{threshold}',neg)
            fit(f'empty{threshold}',pos)
            fit(f'separation{threshold}',pos-neg)
        for l,h in [(.1,.2),(.1,.3),(.2,.3)]:
            use=(v>=l)&(v<=h)
            fit(f'ratio{l}_{h}',g[:,::-1][:,use].mean(1)/g[:,use].mean(1))
    save('edges.csv',rows)

def vector_check(svg):
    # Fig 3b. Poppler SVG marker centers from the first Bezier segment.
    import re
    paths=svg.read_text()
    spectra=[]
    for pat in ['0%, 14.90','91.764']:
        centers=[(float(j),float(i)) for i,j in re.findall(
            'fill="rgb\\('+pat+'[^>]*?d="M [0-9.]+ ([0-9.]+) C (?:[0-9.]+ ){4}([0-9.]+)',paths)
            if 120<float(j)<300 and 320<float(i)<510]
        # Remove legend markers by checking the 50 mV grid.
        centers=[(x,y) for x,y in centers if abs((x-200.06)/2.22135-round((x-200.06)/2.22135))<.02]
        assert len(centers)==73 and np.allclose(np.diff(np.array(centers)[:,0]),2.22135,atol=.01)
        spectra.append(np.array(centers)[:,1])
    y=np.array(spectra)
    diff=y[0]-y[1]
    assert min(diff[26:31])>0 and max(diff[34:39])<0
    save("ordering.csv",[dict(V=i/20,blue_y=y[0,i+32],red_y=y[1,i+32],upward_shift=diff[i+32]) for i in range(-6,7) if abs(i)>=2])
    rows=[]
    for base in (np.e,10):
        # Unknown multiplicative scale cancels from each occupied/empty ratio.
        g=base**((475-y)/50.7936)
        for l,h in [(2,4),(2,6),(4,6)]:
            occ=np.trapezoid(g[:,32-h:33-l],axis=1)
            emp=np.trapezoid(g[:,32+l:33+h],axis=1)
            r=occ/emp
            rows.append(dict(base=base,low=l/20,high=h/20,zero=r[0],pi=r[1],
                             contrast=(r[1]-r[0])/sum(r)))
    save('markers.csv',rows)

if __name__=='__main__':
    src=Path(sys.argv[1])
    assert hashlib.sha256(src.read_bytes()).hexdigest()=='38089807ab7038ee288650e88318c00ce019356a0867cc728617a627c2d9cd01'
    with tempfile.TemporaryDirectory() as folder:
        for page,label in [('14','edge'),('16','refmap'),('48','s8')]:
            subprocess.run(['pdfimages','-f',page,'-l',page,'-png',str(src),folder+'/'+label],check=True)
        audit(Path(folder))
        edges(Path(folder))
        svg=Path(folder)/'curves.svg'
        subprocess.run(['pdftocairo','-f','14','-l','14','-svg',str(src),str(svg)],check=True)
        vector_check(svg)
