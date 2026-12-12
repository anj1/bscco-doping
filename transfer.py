"""Stress test for a nonflat normal reference. No fitting to the Josephson curve."""
import numpy as np
from bilayer import save,P,Q
from pathlib import Path

def read(name):
    return np.genfromtxt(Path('results')/name,delimiter=',',names=True)

def spectrum():
    data=[]
    for i in range(1,5):
        a,b=[np.loadtxt(f'inputs/Apical{i}.gc{j}') for j in (1,3)]
        data.append(-np.array([a[:,2],b[:,4],a[:,2]+2.76*b[:,4]]))
    return a[:,0],np.array(data)

def run():
    x,data=spectrum()
    r=read('bilayer.csv')
    r=r[(r['n']==768)&(r['q']==Q)]
    distance=read('occupation.csv')['distance']
    results=[]
    for voltage in [.25,.30,.315,.35,.385,.40,.45,-.35]:
        for sigma in [0,.02,.05]:
            for j,label in enumerate(['Cu','O','sum']):
                if sigma:
                    kernel=np.exp(-.5*((x-voltage)/sigma)**2)
                    g=np.trapezoid(data[:,j]*kernel,x,axis=1)/np.trapezoid(kernel,x)
                else:
                    g=np.array([np.interp(voltage,x,y) for y in data[:,j]])
                slope,center=np.polyfit(distance-2.44,g,1)
                eta=.14*slope/center
                for row in r:
                    # Expand J^2 / G^2 to first order in displacement
                    A=row['A']-2*eta
                    results.append(dict(V=voltage,sigma=sigma,channel=label,p=row['p'],
                                        conductance=eta,raw=row['A'],corrected=A))
    save('normal.csv',results)
if __name__=='__main__': run()
