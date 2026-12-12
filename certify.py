"""Exact rational arithmetic on the deposited decimal text, no NumPy quadrature."""
from fractions import Fraction as F
from pathlib import Path
from itertools import product
import csv

def spectral(file,col):
    with file.open() as f:
        vals=[(F(z[0]),-F(z[col])) for line in f if not line.startswith('#')
              and (z:=line.split()) and abs(float(z[0]))<.4]
    assert all(v>0 for _,v in vals)
    return vals

def area(data,l,r):
    total=F(0)
    for (x,y),(z,w) in zip(data,data[1:]):
        assert z>x
        a,b=max(l,x),min(r,z)
        if a<b:
            total+=(b-a)*(y+(a+b-2*x)*(w-y)/(2*(z-x)))
    return total

def sampled(data,l,r):
    vals=[]
    for k in range(int(l*20),int(r*20)+1):
        t=F(k,20)
        vals.append(next(y+(t-x)*(w-y)/(z-x) for (x,y),(z,w) in zip(data,data[1:]) if x<=t<=z))
    return (sum(vals)-(vals[0]+vals[-1])/2)/20

def run():
    root=Path('inputs')
    distances=[F(line.split()[0]) for line in (root/'msc_LattAv_16x16x4.dat').read_text().splitlines() if not line.startswith('#')]
    assert len(distances)==4
    centered=[d-sum(distances)/4 for d in distances]
    raw=[[spectral(root/f'Apical{i}.gc{j}',col) for j,col in [(1,2),(3,4)]] for i in range(1,5)]
    with open('results/certificate.csv','w') as f:
        writer=csv.writer(f)
        writer.writerow(['sampling','test','low','high','O_power','numerator','denominator','decimal'])
        for l,r in [(F(1,10),F(3,10)),(F(1,10),F(2,10)),(F(2,10),F(3,10))]:
            for integration,label in [(area,'native'),(sampled,'50mV')]:
                for weights,kind in [(centered,'slope'),([-1,0,0,1],'endpoints')]:
                    numer,denom=[[[integration(s,a,b) for s in row] for row in raw] for a,b in [(-r,-l),(l,r)]]
                    assert all(v>0 for row in denom for v in row)
                    coefficients=[F(0)]*5
                    for choice in product([0,1],repeat=4):
                        for i in range(4):
                            term=weights[i]
                            for j,c in enumerate(choice):
                                term*=(numer if i==j else denom)[j][c]
                            coefficients[sum(choice)]+=term
                    if l==F(1,10): assert all(v<0 for v in coefficients)
                    for i,v in enumerate(coefficients):
                        writer.writerow([label,kind,l,r,i,v.numerator,v.denominator,float(v)])
        
if __name__=='__main__': run()
