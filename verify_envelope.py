"""Exact dyadic verification conditional on the saved response matrices."""
import numpy as np
from bilayer import save
from envelope import NSEG,SETS,TIPS

S=10**10
def endpoints(filters):
    vals=[[float(x).as_integer_ratio() for x in row] for row in filters]
    common=max(d for row in vals for n,d in row)
    a,b=[[n*(common//d) for n,d in row] for row in vals]
    assert min(a[1],a[3],b[1],b[3])>0
    def leg(k):
        c,r,d,s=a[k],a[k+1],b[k],b[k+1]
        return [(S*((NSEG-i)*c+i*d))//((NSEG-i)*r+i*s) for i in range(NSEG+1)]
    f,g=leg(0),leg(2)
    lo=[min(f[i],f[i+1])+min(g[i],g[i+1]) for i in range(NSEG)]
    hi=[max(f[i],f[i+1])+max(g[i],g[i+1])+2 for i in range(NSEG)]
    return lo,hi

def verify(n):
    vertices=np.load(f'results/vertices{n}.npy',allow_pickle=False)
    mult=np.load(f'results/multipliers{n}.npy',allow_pickle=False)
    assert vertices.shape==(len(SETS)*len(TIPS),3,8,2,4)
    assert mult.shape==(len(vertices),2,NSEG)
    rows=[]
    for idx,b in enumerate(vertices):
        minima=[100*S,100*S]
        for i in range(8):
            _,upper=endpoints(b[1,i])
            for k,j in enumerate((0,2)):
                lower,_=endpoints(b[j,i])
                # 40*(A_end - (m/40)*(A_ref-0.0882))
                for l,h,m in zip(lower,upper,mult[idx,k]):
                    assert m>=0
                    minima[k]=min(minima[k],40*l-int(m)*(h-882*S//10000))
        rows.append(dict(block=idx,n=n,numer12=minima[0],numer21=minima[1],denom=40*S))
    save(f'dyadic{n}.csv',rows)
    print(n,*[min(row[key] for row in rows)/(40*S) for key in ['numer12','numer21']])

if __name__=='__main__':
    for n in [128,256,'128wide','256wide']: verify(n)
