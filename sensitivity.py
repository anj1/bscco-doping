"""Stress the assumption that the model and experiment share an energy axis."""
import numpy as np
from transfer import spectrum,read
from bilayer import save
from charge import area

def run():
    x,d=spectrum()
    dist=read('occupation.csv')['distance']
    use=abs(x)<1
    x,d=x[use],d[:,:,use]
    rows=[]
    t=np.linspace(-.30,.30,121)
    for sigma in [0,.01,.025,.05,.10]:
        for offset in [-.05,-.025,-.01,0,.01,.025,.05]:
            if sigma==0:
                g=np.array([[np.interp(t+offset,x,y) for y in row] for row in d])
            else:
                w=np.exp(-.5*((x[:,None]-offset-t)/sigma)**2)
                w*=np.gradient(x)[:,None]
                g=d@(w/w.sum(0))
            for name,c in zip(['Cu','O','sum'],g.transpose(1,0,2)):
                r=np.array([area(t,y,-.30,-.10)/area(t,y,.10,.30) for y in c])
                slope,mean=np.polyfit(dist-2.44,r,1)
                rows.append(dict(channel=name,sigma=sigma,offset=offset,A=.14*slope/mean))
    save('sensitivity.csv',rows)

if __name__=='__main__': run()
