"""Read the stacked phase histograms in Zeljkovic et al., Fig. 3, arXiv v1."""
from pathlib import Path
import hashlib, subprocess, tempfile, re
import xml.etree.ElementTree as ET
import numpy as np
from bilayer import save
HASH='1bcea71ef45d9eebfa85652f747da00ee997126660a5ef249c1cc1a3aaad0f80'
TC=[55,68,82,91]
CHANNELS=['Bi','Sr','vacancy']
# Tick positions in the SVG coordinate system. RGB components in percent.
TICKS=[(245.595929,146.250165,1),(368.638779,288.657889,1),(488.6257,403.543869,.2)]
COLORS=[[(0,25.1,0),(0,61.6,0),(0,100,0),(62.4,100,62.4)],
        [(100,0,0),(100,38.4,38.4),(100,59.2,59.2),(100,80.8,80.8)],
        [(0,0,100),(0,50.2,75.3),(0,100,100)]]
def extract():
    path=Path('research/arXiv-1412.6088v1/Figure-3.pdf')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==HASH
    with tempfile.TemporaryDirectory() as tmp:
        svg=Path(tmp)/'bars.svg'
        subprocess.run(['pdftocairo','-svg',str(path),str(svg)],check=True)
        root=ET.parse(svg).getroot()
    samples=np.zeros((4,3,20))
    samples[3,2]=np.nan # no vacancy histogram in the 91 K series
    counts=np.zeros((4,3),int)
    for item in root.iter():
        attrs=item.attrib
        if 'fill-rule' not in attrs: continue
        rgb=tuple(round(float(t),1) for t in re.findall(r'[\d.]+(?=%)',attrs.get('fill','')))
        for j,colors in enumerate(COLORS):
            if rgb not in colors: continue
            k=colors.index(rgb)
            xy=np.array([float(t) for t in re.findall(r'[\d.]+',attrs['d'])]).reshape((-1,2))
            x,y=xy[:4].T
            if 'transform' in attrs:
                a,b,c,d,e,f=map(float,attrs['transform'][7:-1].split(','))
                x,y=a*x+c*y+e,b*x+d*y+f
            if not 8<np.ptp(x)<9: continue
            bin_=(x.mean()-136.2)/209*20
            i=int(bin_)
            assert abs(bin_-i-.5)<.04 and 0<=i<20
            zero,top,units=TICKS[j]
            assert max(y)<zero+.01 and min(y)>zero-124
            assert samples[k,j,i]==0
            samples[k,j,i]=np.ptp(y)*units/(zero-top)
            counts[k,j]+=1
    np.testing.assert_array_equal(counts,[[20,17,20],[20,17,15],[20,18,13],[20,17,0]])
    return samples

def run():
    s=extract()
    # Their crest is at 180 degrees. Here Phi=0 there, x=-cos(Phi).
    phi=(np.arange(20)+.5)*np.pi/10-np.pi
    rows=[]
    bins=[]
    for t,v in zip(TC,s):
        for channel,y in zip(CHANNELS,v):
            if np.isnan(y).any(): continue
            f=np.array([-np.cos(phi),np.sin(phi),np.cos(2*phi),np.sin(2*phi)])
            a,b,c,d=f@y/10
            rows.append(dict(Tc=t,channel=channel,mean=y.mean(),cos=a,sin=b,second=c,second_sin=d,
                             per_Cu=a*.38**2,quadrature=b*.38**2))
            bins.extend(dict(Tc=t,channel=channel,phi=z,density=h) for z,h in zip(phi,y))
    save('defect_bins.csv',bins)
    save('defect_harmonics.csv',rows)

if __name__=='__main__':run()
