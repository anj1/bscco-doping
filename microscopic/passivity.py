"""Full particle-count response bounds without constructing a determinant.

Observable: voltage-conjugate TOTAL charge in a cosine electrode mode.
A static step H - v Q is followed by an end time with density
(2/T)sin^2(pi t/T). Divide the mean charge change by mean duration T/2.
All quantities are in atomic units unless annotated. The results here are
not a dc junction conductance or a claim about superconductivity.
"""
from flint import arb,ctx
from instrument import positive,real,checked
from bi2212 import inputs,beta
from structures import ROOT,expand
import json

def thermal_bounds(h,b,extra=0):
    """Gibbs mean and upper form constants for the specified cell.
    A further arbitrary static bounded operator of norm <= extra is
    permitted, in addition to h.fields. Increase the shift by extra.
    """
    extra=real(extra)
    if not extra>=0:raise ValueError('setup norm')
    if h.comparison!='stability' or h.explicit_modes or not h.radiation or h.radiation.shell:
        raise ValueError('Expected a stability cell with vacuum trial and all modes in the tail')
    n=sum(s.number for s in h.species if s.electron)
    q=sum(abs(s.charge)*s.number for s in h.species)
    d=sum(s.number*s.charge**2/M for s,M in zip(h.species,h.M) if not s.electron)
    eta=h.omitted_variance
    p=2*arb.pi()/h.short
    shift=h.shift+extra
    # A normalized product of Slater determinants and pure condensates.
    # Mean-zero Coulomb has vanishing direct terms and nonpositive exchange.
    # Use only the maximum occupied momentum, no convergence assumption.
    K=0
    while not h.count(K,0):K+=1
    Etrial=shift+h.vbound+extra+d*eta/2
    for s,M in zip(h.species,h.M):
        if s.electron:Etrial+=s.number*h.c*arb(3).sqrt()*K*p
        else:Etrial+=s.number*3*(K*p)**2/(2*M)
    entropy=positive(h.heat(b/2).upper(),'heat').log()/b
    E=positive(2*(Etrial+max(arb(0),entropy.upper())),'mean energy').upper()
    # B <= constant + multiplier W by the periodic Schur inequality,
    # the triangle inequality for minimal coupling and a field norm bound.
    c0=real('5.2')
    c1=25*arb.pi()**3/16+10
    g=h.field_coefficient
    offset=shift+h.vbound+extra+2*d*eta+(n*h.c)**2*g+c0*h.charge_scale*h.coulomb_strength
    rates=[2*(real('1.25')+d*g)]
    for s,w,M in zip(h.species,h.wparticle,h.M):
        z=abs(s.charge)
        linear=c1*arb(3).sqrt()*h.charge_scale*z*(q-z)/2
        rate=(h.c*p*arb(3).sqrt() if s.electron else 3*p*p/M)
        rates.append((linear+rate)/w)
    return dict(Etrial=Etrial.upper(),log_heat_over_beta=entropy,mean=E,
                constant=offset.upper(),multiplier=max(a.upper() for a in rates),
                Qnorm=real(q),shift=shift)

def witness(h,stats,name='O',homogeneous=False):
    # A is an average over the nuclei of isotope 'name', hence respects
    # indistinguishability. The mode and translation are along axis 3.
    i=[s.name for s in h.species].index(name)
    s=h.species[i]
    if s.electron:raise ValueError('Choose a nuclear witness')
    q=2*arb.pi()/h.lengths[2]
    pmax=(2*h.M[i]*stats['mean']/(s.number*h.theta)).sqrt().upper()
    if homogeneous:
        # exp(i q z) times translation, with only the zero wave-vector
        # retained by translation invariance.
        delta=1/(pmax+q)
        r=s.charge*(q*delta/2).sin()/2
    else:
        # sin(qz) times translation. From the canonical commutator with
        # sin(2qz), <sin²(qz)> >= m. No positions are assumed known.
        m=q*q/(16*(pmax*pmax+q*q))
        delta=m/(2*(pmax+q))
        r=s.charge*q*delta*m/2
    r=positive(r,'commutator lower bound').lower()
    EA=stats['constant']+stats['multiplier']*(2*stats['mean']+2*h.wparticle[i])
    # PAP approximates A in the equilibrium commutator against Q.
    # sqrt(R) is chosen so this costs at most r/2.
    R=(4*stats['Qnorm']*(stats['mean'].sqrt()+EA.sqrt())/r)**2
    return dict(momentum=pmax,shift_distance=delta,full=r,energy_of_A=EA.upper(),
                spectral_cut=R.upper(),commutator=r/2)

def response(st,w,b,t,v):
    T=positive(real(t),'window')
    y=abs(real(v))
    q=st['Qnorm']
    # With rho stationary, test the Liouville equation against PAP.
    # ||[H-vQ,PAP]|| <= 2(R+|v| ||Q||). The taper derivative costs 2 pi/T.
    C=2*(w['spectral_cut']+y*q)+2*arb.pi()/T
    # Positive lower bound for J(v)/v, also J'(0) by continuity.
    lower=positive(2*w['commutator']**2/(4*b*C**2*T),'response coefficient').lower()
    # The Duhamel norm and charge capacity bounds are both exact.
    upper=2*q*q
    if y>0:upper=min(upper.upper(),(4*q/(T*y)).upper())
    if not upper>=lower:raise ArithmeticError('bad current range')
    return lower,upper

def local(h,st,extra,name,hom,T,v,b):
    """Only the *witness* includes a photon energy projection.
    Neither the Gibbs state nor its dynamics use a photon cutoff.
    """
    idx=[s.name for s in h.species].index(name)
    s=h.species[idx]
    mass=h.M[idx]
    q=2*arb.pi()/h.lengths[2]
    N=sum(u.number for u in h.species if u.electron)
    Q=st['Qnorm']
    Ei=st['mean']
    Ef=Ei+2*abs(v)*Q
    # At least half the equilibrium weight survives F <= 4 Ei.
    max_photons=4*Ei/h.omitted_frequency
    # Permutation symmetry of the selected isotope survives this restriction.
    K=(4*mass*Ei/(s.number*h.theta)+q*q).sqrt().upper()
    if hom:
        delta=1/K
        r=s.charge*(q*delta/2).sin()/4
        d1=q
        d2=q*q
    else:
        delta=1/(16*K)
        eps=q*delta/4
        # f=eps sin(y)/(eps^2+sin^2(y)), y=q(z+delta/2).
        r=s.charge*(q*delta/2).sin()*eps/8
        d1=q/eps
        d2=4*d1*d1
    r=positive(r,'witness').lower()
    # Control [H-vQ,A] on either square root of a state. Only the
    # selected nucleus contributes to the Coulomb commutator.
    P=(2*mass*Ef/(s.number*h.theta)).sqrt()
    lap=(2*d1*P+d2)/(2*mass)
    z=arb.pi()*h.short/h.L
    rem=312*h.charge_scale/z**2+arb.pi()*h.short**2/(10*h.volume)
    coul=2*s.charge*(Q-s.charge)*((8*P*P+144/h.short**2).sqrt()+rem)
    eta=h.omitted_variance
    # A field on either side of the photon projector. For the
    # quadratic term the intermediate photon number may increase by one.
    a=2*(eta*(max_photons+1)).sqrt()
    aa=4*eta*(max_photons+2)
    field=2*N*h.c*a+s.charge*d1*a/mass
    for u,M in zip(h.species,h.M):
        if u.electron:continue
        p=(2*M*Ef/(u.number*h.theta)).sqrt()
        field+=u.number*(2*u.charge*p*a+u.charge**2*aa)/M
    D=(lap+coul+field+2*(real(extra)+h.vbound+abs(v)*Q)).upper()
    factor=2*D+4*arb.pi()/T
    lo=positive(2*r*r/(b*T*factor*factor),'local lower').lower()
    return dict(bound=lo,commutator=r,kinetic=lap.upper(),coulomb=coul.upper(),field=field.upper(),
                momentum=K,shift=delta,rate=D)

def dump(d):
    return {k:checked(v,k).str(52,more=True) for k,v in d.items()}

def audit(h,extra=0):
    b=beta()
    st=thermal_bounds(h,b,extra=extra)
    cases=[]
    for hom in ([False,True]if not extra and not h.fields else [False]):
        opts=[(name,witness(h,st,name,hom))for name in ('Bi','O','Cu','Sr','Ca')]
        label,w=min(opts,key=lambda a:(a[1]['spectral_cut']/a[1]['commutator']).upper())
        res=[]
        for time_s in ['1e-15','1e-9','1e-6','0.001']:
            for voltage in ['0','0.0003','0.35']:
                v=real(voltage)/real('27.211386245981')
                T=real(time_s)/real('2.4188843265864e-17')
                lo,hi=response(st,w,b,T,v)
                candidates=[(species,local(h,st,extra,species,hom,T,v,b))
                            for species in ('O','Cu','Bi','Sr','Ca')]
                atom,info=max(candidates,key=lambda pair:pair[1]['bound'])
                lower=max(lo,info['bound'])
                assert 0<lower and lower<hi
                res.append(dict(seconds=time_s,volts=voltage,local_isotope=atom,
                            **dump(dict(lower=lower,upper=hi,via_spectrum=lo))))
                if voltage=='0.35' and time_s=='0.001':res[-1]['detail']=dump(info)
        cases.append(dict(homogeneous=hom,isotope=label,bounds=dump(w),responses=res))
    return dict(setup_norm_Ha=str(extra),thermal=dump(st),cases=cases)

def run():
    ctx.prec=192
    rows=[]
    for row in expand():
        h,_=inputs(row,1)
        data=dict(cell=row['source'],results=[audit(h),audit(h,'1000')])
        rows.append(data)
    root=dict(quantity='J(v)/v for v nonzero, J prime at zero, in atomic units of conductance',
              electrode='sum Z_i cos(2 pi z_i/L_z), electron factors projected',
              window='2 sin^2(pi s/T)/T, divide charge difference by T/2',
              cells=rows)
    (ROOT/'data/passivity.json').write_text(json.dumps(root,indent=2)+'\n')
    for row in rows[0]['results']:
        print('Additional bounded static potential',row['setup_norm_Ha'])
        for case in row['cases']:
            r=case['responses'][-1]
            print(case['homogeneous'],case['isotope'],r['volts'],arb(r['lower']).str(9),
                  arb(r['upper']).str(8))
if __name__=='__main__':run()
