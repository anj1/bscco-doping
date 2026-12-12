"""Reference calibration and complete enumeration of allowed angular mixtures."""
import numpy as np
from projected import uniform,response,observables,physical,P,save
from transfer import read

PS=(.13,.15,.17)
TARGET=np.array([.055,.047,.037])
D0=-.012026591421598273
J0=.0703
Q0=.102

def gapfit():
    data=[]
    for j in np.arange(660,751,1)/10000:
        gaps=np.array([uniform(128,p,j)['gap'] for p in PS])
        data.append(dict(J=j,rmse=np.mean((gaps-TARGET)**2)**.5,ud=gaps[0],near=gaps[1],od=gaps[2]))
    save('fit_gap.csv',data)
    return min(data,key=lambda row:row['rmse'])

def calibrate(states,q,goal=-.045,target=D0,hop=1,cap=0):
    def matched(dj):
        off=response(states[.17],0,dJ=dj,hop=hop,cap=cap,force=target)['shift']
        gap=np.mean([response(states[p],q,shift=off,dJ=dj,hop=hop,cap=cap)['dgap']/states[p]['gap'] for p in PS])
        return gap,off
    a,b=matched(0)
    c,d=matched(1)
    dj=(goal-a)/(c-a)
    return b+(d-b)*dj,dj

def mixture(obs,u):
    # u is the contribution of the filtered channel before its matrix elements.
    def mean(key): return (1-u)*obs[0][key]+u*obs[1][key]
    J=mean('J')
    G=mean('N0.35')
    dG=mean('dN0.35')
    raw=((1-u)*obs[0]['J']*obs[0]['Araw']+u*obs[1]['J']*obs[1]['Araw'])/J
    return raw-2*dG/G,raw,dG/G,(J/G)**2

def evaluate(n=192,J=J0,q=Q0,target=D0,goal=-.045,hop=1,cap=0,tip=.035,gamma=.05):
    states={p:uniform(n,p,J) for p in sorted(set(PS+P))}
    off,dj=calibrate(states,q,goal,target,hop,cap)
    for p,st in states.items():
        r=response(st,q,shift=off,dJ=dj,hop=hop,cap=cap)
        obs=observables(st,r,tip,gamma)
        yield dict(**physical(st,r),q=q,dJ=dj,target=target,goal=goal,hop=hop,cap=cap,
                   tip=tip,gamma=gamma,gapfrac=r['dgap']/st['gap']),obs

def main():
    fit=gapfit()
    print(fit,flush=True)
    rows=[]
    for n in [96,192,384,512]:
        for base,obs in evaluate(n):
            for u in [0,.5,.8,.9,.95,1]:
                A,raw,dG,F=mixture(obs,u)
                rows.append(dict(**base,filter=u,A=A,raw=raw,dG=dG,F=F))
        save('projected.csv',rows)
if __name__=='__main__': main()
