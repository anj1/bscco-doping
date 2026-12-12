"""Recover the representative SIS spectral trace in ref. 1, Fig. S6c."""
from pathlib import Path
import hashlib,sys,subprocess,tempfile
from PIL import Image
import numpy as np
from bilayer import save
def run(src):
    assert hashlib.sha256(src.read_bytes()).hexdigest()=='38089807ab7038ee288650e88318c00ce019356a0867cc728617a627c2d9cd01'
    with tempfile.TemporaryDirectory() as tmp:
        dst=Path(tmp)/'sis'
        subprocess.run(['pdfimages','-f','44','-l','44','-j',str(src),str(dst)],check=True)
        raw=np.array(Image.open(str(dst)+'-000.jpg').convert('RGB'))
    assert raw.shape==(1971,1523,3)
    rows=[]
    for x in range(500,1017):
        v=(x-757.5)/822.5
        if abs(v)<.018: continue
        top=1570 if x<=690 else 1520 if x>895 else 1367
        ys=np.where(raw[top:1793,x,0]<130)[0]+top
        assert len(ys)>0
        # Use all trace pixels within this column, with the legend and inset excluded.
        y=np.mean(ys)
        rows.append(dict(x=x,y=y,V=v,G=(1789.2-y)*350/(1789.2-1380),thickness=np.ptp(ys)))
    save('sis_trace.csv',rows)
if __name__=='__main__':run(Path(sys.argv[1]))
