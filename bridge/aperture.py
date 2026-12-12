"""Finite tunnelling area between two d-wave superconducting surfaces.

All normal and anomalous interferences of the real-space contact are kept.
The width of the contact specifies which tip orbitals can tunnel. The tip
itself is a uniform bilayer, with no finite-size edge reconstruction.
"""
if __name__ == '__main__':
    from bridge_limits import cap_memory
    cap_memory()

import argparse
from dataclasses import dataclass
from itertools import product
import numpy as np
from scipy.fft import rfft,irfft,next_fast_len

from coherent import harmonic
from conductance import compare
from intervene import constrained
from projected import point, uniform
from response_model import ProjectedCell, P, charge, drive_by_name, save
from wannier import surface, DZ, BI

# 4 pi e/hbar for energy in eV and current in pA (both spins).
PA = 4*np.pi*1.602176634e-19/6.582119569e-16*1e12


def square(n):
    return list(product(np.arange(n)-(n-1)/2,repeat=2))


def apertures(half=False, large=False):
    if half:
        return {'square2':square(2), 'square4':square(4)}
    areas = {'point':square(1), 'cross':[a for a in square(3) if 0 in a], 'square3':square(3)}
    if large:
        areas['square5']=square(5)
    return areas


def deposit(x, size):
    k=np.floor(x).astype(int)
    if min(k)<0 or max(k)+1>=size:
        raise ValueError('pole outside quadrature')
    z=x-k
    def add(weights):
        return (np.bincount(k,(1-z)*weights,minlength=size)
                +np.bincount(k+1,z*weights,minlength=size))
    return add


def displacements(areas):
    """Collect unordered site pairs with their multiplicities and folded origins."""
    groups = {}
    for name, sites in areas.items():
        for (x,y),(s,t) in product(sites,repeat=2):
            a,b = x-s,y-t
            if a<0 or (a==0 and b<0):
                continue
            if not (int(a)==a and int(b)==b and int(x+y)==x+y):
                raise ValueError('incommensurate tip')
            key = (int(a),int(b))
            entry = groups.setdefault(key,{}).setdefault(name,{})
            origin=int(x+y)
            entry[origin]=entry.get(origin,0)+(1 if key==(0,0) else 2)
    return groups


class Tip:
    """Response of the uniform tip sorted by displacement.

    Complete the mesh by independent coordinate reflections and x-y
    exchange. The latter reverses sign only for the anomalous kernel.
    """
    def __init__(self,J,nt,step,areas,pt=.17,upper=1.8):
        st=uniform(nt,pt,J)
        self.z,self.step,self.gap=st['z'],step,st['gap']
        self.population=2*nt*nt
        self.size=round(upper/step)+2
        self.N=next_fast_len(2*self.size-1,real=True)
        self.groups=displacements(areas)
        dists={tuple(sorted(map(abs,d),reverse=True)) for d in self.groups}
        self.table={}
        self.measures={}
        xi,delta,E,_=point(st,0)[:4]
        x,y=st['x'],st['y']
        v=(xi/E).ravel()
        f=(delta/E).ravel()
        add=deposit(E.ravel()/step,self.size)
        pair=deposit(np.maximum(1,E.ravel()/step),self.size)
        # Reversal turns the pair Hankel kernel into a convolution.
        denom=1/(np.maximum(np.arange(2*self.size-1),1)*step)
        npair=next_fast_len(3*self.size-2,real=True)
        fft=rfft(denom,npair)
        for a,b in sorted(dists):
            u=np.cos(a*x)*np.cos(b*y)
            w=np.cos(b*x)*np.cos(a*y)
            c=np.broadcast_to((u+w)/(2*E.size), E.shape).ravel()
            d=np.broadcast_to((u-w)/(2*E.size), E.shape).ravel()
            empty=add(c*(1+v)/2)
            full=add(c*(1-v)/2)
            anomalous=pair(d*f)
            self.measures[a,b]=(empty,full,add(d*f/2))
            K=irfft(rfft(anomalous[::-1],npair)*fft,npair)[self.size-1:2*self.size-1]
            self.table[a,b]=rfft(full,self.N),rfft(empty,self.N),K
        c,d,f=self.table[0,0]
        np.testing.assert_allclose([c[0],d[0]],[(1-pt)/2,(1+pt)/2],atol=1e-9)
        assert np.max(abs(f))==0

    def kernel(self,a,b):
        u,v=abs(a),abs(b)
        c,d,f=self.table[max(u,v),min(u,v)]
        return c,d,f if u>=v else -f


class Sample:
    """Keep the exact finite-cell eigenmodes for repeated contact evaluations."""
    def __init__(self,model,p,n,L=10,h=1,mode='archive'):
        cell=ProjectedCell(n,L,h)
        self.model,self.p,self.n,self.L,self.h,self.mode=model,p,n,L,h,mode
        self.local=charge(p,L,h,mode)
        self.x=cell.x
        blocks=[]
        def collect(E,u,v,f):
            if not np.all((E[:,:L]<0)&(E[:,L:]>0)):
                raise ArithmeticError('zero energy pole')
            blocks.append((E[:,L:].copy(),u[:,:,L:].copy(),v[:,:,L:].copy()))
        cell.collect=collect
        _,self.error=constrained(cell,model.J,p,self.local,model.dJ,0,int(mode!='replay'))
        assert self.error<3e-8
        self.gap=cell.maps[2].copy()
        self.E,self.U,self.V=(np.concatenate(t) for t in zip(*blocks))
        self.nb=len(self.E)
        assert self.nb==2*n*n//L
        k=2*np.pi*(np.arange(n)+.5)/n
        self.kx=np.tile(np.repeat(k[:n//L],n),2)
        self.ky=np.tile(k+.25*2*np.pi/n,2*n//L)
        shift=2*np.pi*np.arange(L)/L
        self.X=self.kx[:,None]+shift
        self.Y=self.ky[:,None]+shift
        np.testing.assert_allclose(cell.f,(np.cos(self.X)-np.cos(self.Y))/2,atol=1e-12)

    def project(self,stencil,depth=0.):
        """Apply the signed orbital to the projected electron on each sheet."""
        coords,weights=stencil
        # The table is invariant under independent sign flips. Group cosine products.
        pairs={}
        for (a,b),w in zip(coords,weights,strict=True):
            key=abs(a),abs(b)
            pairs[key]=pairs.get(key,0)+w
        x={a:np.cos(a*self.X) for a,b in pairs}
        y={b:np.cos(b*self.Y) for a,b in pairs}
        form=sum(w*x[a]*y[b] for (a,b),w in pairs.items())
        form[:self.nb//2]*=1+depth
        form[self.nb//2:]*=1-depth
        def transform(u):
            return (np.fft.ifft(u*form[:,:,None],axis=1)*np.sqrt(self.L)
                    ).transpose(1,0,2).reshape(self.L,-1)
        return transform(self.U),transform(self.V)


@dataclass
class Probe:
    j: np.ndarray
    current: np.ndarray
    step: float

    @property
    def axis(self):
        m=len(self.current[0])//2
        return np.arange(-m,m+1)*self.step

    def at(self,v,sigma,derivative=False):
        """Convolve the signed current with a Gaussian, optionally differentiating."""
        x=(self.axis-v)/sigma
        weights=np.exp(-x*x/2)*self.step/(np.sqrt(2*np.pi)*sigma)
        if derivative:
            weights*=x/sigma
        return self.current@weights


def by_displacement(sample,tip,stencil,areas,depth=0.,bias_limit=.75):
    """Return one matrix element per inequivalent ordered displacement."""
    L=sample.L
    step,size,N=tip.step,tip.size,tip.N
    k=round(bias_limit/step)
    assert k<size
    groups=displacements(areas)
    U,V=sample.project(stencil,depth)
    x=sample.E.ravel()/step
    direct=deposit(x,size)
    pair=deposit(np.maximum(x,1),size)
    for a,b in groups:
        c,d,F=tip.kernel(a,b)
        phase=np.repeat(np.exp(1j*(a*sample.kx+b*sample.ky)),L)
        plus,minus=np.empty((2,L,size))
        j=np.zeros(L)
        for i in range(L):
            h=(i-a-b)%L
            up=U[i]*phase
            vp=V[i]*phase
            plus[i]=direct((up*U[h].conj()).real)
            minus[i]=direct((vp*V[h].conj()).real)
            if abs(a)!=abs(b):
                anomalous=.5*(up*V[h].conj()+vp*U[h].conj()).real
                j[i]=pair(anomalous)@F
        pos=irfft(rfft(plus,N)*c,N)[:,:k+1]
        neg=irfft(rfft(minus,N)*d,N)[:,:k+1]
        # Keep both half axes including a possible linearly deposited zero bin.
        I=np.zeros((L,2*k+1))
        I[:,k:]+=pos
        I[:,k::-1]-=neg
        factor=tip.z/sample.nb
        yield (a,b),Probe(j*factor,I*(factor/step),step)


def evaluate(sample,tip,stencil,areas,depth=0.,bias_limit=.75,visit=None):
    """Contract the contact coherently, including displaced sample coordinates."""
    groups=displacements(areas)
    L=sample.L
    k=round(bias_limit/tip.step)
    outputs={name:Probe(np.zeros(L),np.zeros((L,2*k+1)),tip.step) for name in areas}
    for key,term in by_displacement(sample,tip,stencil,areas,depth,bias_limit):
        if visit is not None:
            visit(key,term)
        for name, weights in groups[key].items():
            probe=outputs[name]
            for origin,m in weights.items():
                probe.j+=m*np.roll(term.j,-origin)
                probe.current+=m*np.roll(term.current,-origin,axis=0)
    mirror=(-np.arange(L))%L
    for name,z in outputs.items():
        np.testing.assert_allclose(z.j,z.j[mirror],atol=max(abs(z.j))*1e-10)
        np.testing.assert_allclose(z.current,z.current[mirror],atol=np.max(abs(z.current))*1e-10)
        if len(areas[name])==1:
            assert not z.j.any()
    return outputs


def response_matrix(sites,terms):
    """Quadratic form on arbitrary real tip weights, indexed by sample site."""
    template=next(iter(terms.values()))
    result=np.empty((*template.shape,len(sites),len(sites)))
    for i,(x,y) in enumerate(sites):
        for j,(s,t) in enumerate(sites):
            a,b=x-s,y-t
            if a<0 or (a==0 and b<0):
                continue
            value=np.roll(terms[int(a),int(b)],-int(x+y),axis=-1)
            result[...,i,j]=result[...,j,i]=value
    return result


def summarize(sample,probe,metadata,sigmas=(.01,.02,.03,.04)):
    x,local=sample.x,sample.local
    j=probe.j
    feed=probe.at(.015,.001)
    high=probe.at(.350,.020)
    base=dict(**metadata,p=sample.p,model=sample.model.name,n=sample.n,L=sample.L,
              h=sample.h,mode=sample.mode,step=probe.step,gap=sample.gap.mean(),
              mean_j=j.mean(),low_pA=PA*feed.mean(),high_pA=PA*high.mean(),
              min_feed=feed.min(),min_high=high.min())
    if np.any(j):
        base['A_pair']=harmonic(x,j*j)
        if min(feed)>0:
            base['raw']=harmonic(x,(j/feed)**2)
    for sigma in sigmas:
        G=probe.at(.350,sigma,True)
        row=dict(**base,sigma_mv=round(sigma*1000),min_G=G.min(),mean_G=G.mean(),
                 positive=int(G.min()>0))
        if G.min()>0:
            row['AN']=harmonic(x,G)
            if min(feed)>0:
                R=10000*feed/G
                row.update(R_Mohm=R.mean(),AR=harmonic(x,R))
        if np.any(j):
            row.update(compare(x,local,j,G))
        yield row


def analyze(sample,tip,iz=65,kind='integer',radius=None,depth=0.,large=True):
    """Independent FFT diagnostics, including the whole nonnegative aperture cone."""
    areas=apertures(kind=='half',large)
    terms={}
    widths=(.01,.02,.03,.04)
    def visit(key,probe):
        terms[key]=np.vstack([probe.at(.35,s,True) for s in widths]+
                             [probe.at(.015,.001),probe.at(.35,.02),probe.j])
    datum=surface(iz,kind,radius)
    probes=evaluate(sample,tip,datum,areas,depth,visit=visit)
    for name,probe in probes.items():
        mat=response_matrix(areas[name],terms)
        ns=len(areas[name])
        # All nonnegative tip envelopes with a common transfer stencil are
        # bounded by zeroing negative *off-diagonal* entries only.
        Q=np.maximum(mat,0)
        diag=np.arange(ns)
        Q[...,diag,diag]=mat[...,diag,diag]
        np.testing.assert_allclose(mat[-1].sum((1,2)),probe.j,atol=1e-20)
        metadata=dict(nt=round(np.sqrt(tip.population/2)),iz=iz,
                      separation_A=None if kind=='onsite' else 2*(iz*DZ-BI),
                      stencil=kind,area=name,depth=depth,radius=radius,
                      low_bound_pA=ns*PA*np.linalg.eigvalsh(mat[-3]).max(),
                      high_bound_pA=ns*PA*np.linalg.eigvalsh(mat[-2]).max())
        for i,row in enumerate(summarize(sample,probe,metadata,widths)):
            v=probe.at(.35,widths[i],True)
            np.testing.assert_allclose(mat[i].sum((1,2)),v,rtol=1e-10,atol=np.max(abs(v))*1e-12)
            row.update(max_G=v.max(),unrestricted=np.linalg.eigvalsh(mat[i]).max(),
                       nonnegative_upper=np.linalg.eigvalsh(Q[i]).max())
            yield row


def run(name,extended=False):
    model=drive_by_name(name)
    rows=[]
    configs=[(160,640,10,1,.000125,'archive')]
    if extended:
        configs.extend([(160,640,10,1,.00025,'archive'),(320,960,10,1,.000125,'archive'),
                        (152,640,19,2,.000125,'archive')])
        configs.extend((160,640,10,1,.000125,mode) for mode in ('fixed','replay','band'))
    for idx,(n,nt,L,h,step,mode) in enumerate(configs):
        tip=Tip(model.J,nt,step,{'largest':square(5)})
        for p in P if not idx else (.12,.17,.21):
            sample=Sample(model,p,n,L,h,mode)
            if idx:
                choices=[(65,'integer',None,0.)]
            else:
                choices=[(iz,kind,None,0.) for iz in [59,65,71] for kind in ['integer','half']]
                # Sensitivities without using a Josephson or a feedback target.
                choices+=[(65,'onsite',None,0.)]
                if p==.17:
                    choices+=[(65,'integer',r,0.) for r in (0,1,2,3,4)]
                    choices+=[(65,kind,None,0.) for kind in ('plane','central')]
                    choices+=[(65,'integer',None,d) for d in (-.2,-.05,.05,.2)]
            for iz,kind,radius,depth in choices:
                rows.extend(analyze(sample,tip,iz,kind,radius,depth))
            print(name,p,n,L,step,mode,len(rows),flush=True)
    save(f'aperture_{name}'+('_extended' if extended else '')+'.csv',rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('models',nargs='*',default=['cas2Jpt','ligand3','natural3_common'])
    parser.add_argument('--extended',action='store_true')
    opts=parser.parse_args()
    for name in opts.models:
        run(name,opts.extended)
