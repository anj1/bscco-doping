import numpy as np
import matplotlib.pyplot as plt
from bilayer import OUT,P,Q

def data(name):
    return np.genfromtxt(OUT/(name+'.csv'),delimiter=',',names=True,dtype=None,encoding='utf8')

blue='#17598a'
green='#008471'
red='#bf4c24'
gray='#565c72'
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.labelcolor':'#243440','axes.edgecolor':'#82919d','axes.titlepad':9,
                     'pdf.fonttype':42,'axes.titleweight':'bold','legend.frameon':False,
                     'axes.titlesize':10,'legend.fontsize':8,'lines.markersize':4})

def finish(fig,name):
    for ext in ['pdf','png']:
        fig.savefig(OUT/f'{name}.{ext}',dpi=320,metadata={'CreationDate':None} if ext=='pdf' else None)
    plt.close(fig)

def panel(ax,title):
    ax.set_title(title,loc='left')
    ax.axhline(0,color='#bcc7cc',lw=.8,zorder=-3)

fig,axs=plt.subplots(2,2,figsize=(7.2,5.25),layout='constrained')
a,b,c,d=axs.flat
panel(a,'A   Normal-tip spectra at two phases')
r=data('ordering')
a.bar(r['V'],r['upward_shift'],width=.035,color=np.where(r['V']<0,blue,red))
a.set(xlabel='Sample bias (V)',ylabel='Upward shift at π (pt)')
panel(b,'B   Calculated orbital occupations')
r=data('occupation')
for key,scale,label,col in [('Cu',1,'Cu',blue),('O_pair',1.38,'Two O, scaled',red),('total',1,'Sum',green)]:
    b.plot(r['distance'],1000*scale*(r[key]-r[key][0]),'o-',label=label,color=col)
b.set(xlabel='Apical distance (Å)',ylabel='Change (10⁻³ electrons)')
b.legend()
panel(c,'C   Occupied / empty spectral weight')
r=data('proxy')
e=data('edges')
for i,(name,col) in enumerate([('Cu',blue),('O',red),('sum',green),('Line cut',gray)]):
    vals=r['A'][r['channel']==name] if i<3 else e['fraction'][9:12]
    c.bar(np.arange(3)+(i-1.5)*.20,vals*100,width=.185,color=col,label=name)
c.set_xticks([0,1,2],['0.1–0.2','0.1–0.3','0.2–0.3'])
c.set(xlabel='Absolute bias window (V)',ylabel='Signed harmonic (%)',ylim=(-8,12))
c.legend(ncol=4,loc='upper center',columnspacing=.8,handlelength=.9)
panel(d,'D   Josephson field at p ≈ 0.17')
r=data('digitized')
for trim,col,off in [(0,blue,-.11),(1,red,.11)]:
    s=r[(r['common']==1)&(r['width']==.15)&(r['trim']==trim)]
    vals=[s['A'][s['panel']==k][0] for k in ('g','R','product','unfiltered')]
    d.bar(np.arange(4)+off,np.array(vals)*100,width=.22,color=col,label=['Full','Trimmed'][trim])
d.set_xticks(range(4),['$g_0$','$R_N$','$g_0 R_N^2$','Fig. 4d'])
d.set(ylabel='Signed harmonic (%)',xlabel='Digitized observable')
d.legend(loc='upper right')
finish(fig,'evidence')

fig,(a,b)=plt.subplots(1,2,figsize=(7.2,2.95),layout='constrained')
panel(a,'A   Bilayer at fixed charge amplitude')
r=data('bilayer')
for q,col,label in [(0,gray,'Uniform'),(Q,blue,'q = 0.105'),(.15,red,'q = 0.150')]:
    s=r[(r['n']==768)&(r['q']==q)]
    a.plot(P,s['A']*100,'o-',color=col,label=label)
s=data('supercell')
for L,col in [(19,blue),(20,red)]:
    t=s[s['L']==L]
    a.plot(t['p'],100*t['A'],'s',ms=6,mec=col,mfc='none',label='Supercells' if L==19 else None)
a.set(xlabel='Holes per planar Cu',ylabel='Pair harmonic (%)',ylim=(-14,16))
a.legend(ncol=2,loc='upper left',columnspacing=.9)
panel(b,'B   Two fits to one reference')
s=data('exact')
for k,col,label in [(0,blue,'Local'),(.6,gray,'Boundary'),(1,green,'Three sites')]:
    t=s[s['k']==k]
    b.plot(t['p'],100*t['A'],'o-',color=col,label=label)
b.plot(.17,100*data('reference')[0]['A'],'*',color=red,ms=10,zorder=5)
b.set(xlabel='Holes per planar Cu',ylabel='Pair harmonic (%)',ylim=(-21,41))
b.legend(loc='upper left')
for ax in (a,b): ax.set_xticks([.12,.14,.16,.17,.19,.21])
finish(fig,'response')

fig,(a,b)=plt.subplots(1,2,figsize=(7.2,3),layout='constrained')
for k,ax,title in [(0,a,'A   Simulated local response'),(1,b,'B   Three-site simulation')]:
    panel(ax,title)
    s=data('synthetic_crystals')
    g=data('synthetic_groups')
    t=s[s['k']==k]
    u=g[g['k']==k]
    ax.scatter(t['p'],100*t['A'],s=10,color=blue,alpha=.55)
    ax.errorbar(u['p'],100*u['A'],yerr=100*(u['hi']-u['A']),fmt='o',capsize=3,color=red)
    ax.set(xlabel='Simulated holes per planar Cu',ylabel='Recovered harmonic (%)',ylim=(-26,48))
finish(fig,'synthetic')

fig,axes=plt.subplots(2,2,figsize=(7.2,5.25),layout='constrained')
a,b,c,d=axes.flat
panel(a,'A   Charge from local occupation')
r=data('spectral_fit')
def select(s):
    return np.array([s[s['p']==p][0] for p in P])
s=select(r[r['n']==160])
z=select(r[r['n']==228])
a.plot(P,1000*s['D'],'o-',color=blue,label='10 sites')
a.plot(P,1000*z['D'],'s--',color=red,label='19 sites',mfc='none')
a.set(ylabel='D (10⁻³ holes per Cu)',ylim=(-14,-8))
a.legend(loc='upper right')
panel(b,'B   Normalized pair contrast')
u=select(data('empirical160'))
b.plot(P,100*s['A'],'o-',color=blue,label='Common coupling')
b.plot(P,100*z['A'],'s--',mfc='none',color=red,label='19 sites')
b.plot(P,100*u['A'],'^-',color=green,label='Gap matched at each p')
b.errorbar(.17,11.9,yerr=3.08,fmt='k*',capsize=3,ms=7,zorder=6)
b.set(ylabel='A (%)',ylim=(-1,30))
b.legend(loc='upper left',fontsize=7)
panel(c,'C   Charge interventions')
i=data('interventions')
i=i[i['n']==100]
c.plot(P,100*i['A'],'o-',color=blue,label='Full')
c.plot(P,100*i['fixed'],'s-',color=red,label='Uniform charge')
c.plot(P,100*i['replay'],'^-',color=green,label='Charge alone')
c.set(ylabel='A (%)',ylim=(-1,24))
c.legend(loc='upper left',fontsize=7)
panel(d,'D   Synthetic microscope recovery')
t=data('synthetic_crystals')
t=t[t['k']==2]
u=data('synthetic_groups')
u=u[u['k']==2]
d.scatter(t['p'],100*t['A'],s=8,color=gray,alpha=.55)
d.plot(P,s['A']*100,ls='--',color=blue,label='Input')
d.errorbar(u['p'],100*u['A'],yerr=100*(u['hi']-u['A']),fmt='o',capsize=3,color=red,label='Recovered')
d.legend(loc='upper left',fontsize=7)
d.set(ylabel='A (%)',ylim=(-1,30))
for ax in axes.flat:
    ax.set_xticks([.12,.14,.16,.17,.19,.21])
    ax.set_xlabel('Holes per planar Cu')
finish(fig,'simplified')

fig,(a,b)=plt.subplots(1,2,figsize=(7.2,2.9),layout='constrained')
panel(a,'A   Spectral peaks vs pairing field')
a.plot(P,100*s['Agap'],'o-',color=gray,label='Pairing field')
a.plot(P,100*s['Asmooth'],'s-',color=blue,label='Peak separation')
a.plot(P,100*z['Asmooth'],'s--',color=red,mfc='none',label='19 sites')
a.axhspan(-5.5,-3.5,color=green,alpha=.18,label='Gap target')
a.legend(loc='lower center',ncol=2,fontsize=7,columnspacing=.9)
a.set(ylabel='Signed harmonic (%)',ylim=(-35,2))
panel(b,'B   Testing the charge proxy')
r=data('inversion')
r=r[(r['p']==.17)&(r['shape']==3)&(r['energy']>.17)]
for i,(label,col,y) in enumerate([('Observed',gray,r['measured']),('Model',blue,r['A']),('No charge wave',red,r['structural'])]):
    b.bar(np.arange(3)+(i-1)*.24,y*100,width=.22,label=label,color=col)
b.set_xticks(range(3),['0.1–0.3','0.1–0.2','0.2–0.3'])
b.set(xlabel='Absolute bias window (V)',ylabel='Asymmetry harmonic (%)',ylim=(0,12))
b.legend(fontsize=7,loc='upper center',ncol=3,columnspacing=.8,handlelength=1)
a.set_xlabel('Holes per planar Cu')
finish(fig,'spectral')

# Main figure. All experimentally derived points at 0.17 are calibration only.
def dopings(ax):
    ax.set(xticks=P,xlim=(.113,.217),xlabel='Holes per planar Cu')
    ax.tick_params(axis='x',labelsize=8)
    ax.grid(axis='y',alpha=.17,linewidth=.65)

r=data('decision')
q=data('orbital')
q=q[q['case']=='absolute']
fig,axes=plt.subplots(2,2,figsize=(7.3,5.2),layout='constrained')
a,b,c,d=axes.flat
panel(a,'A   Independent charge calculation')
a.bar(P,1000*q['Dcu'],width=.006,color=blue,label='Cu')
a.bar(P,1000*q['Do'],bottom=1000*q['Dcu'],width=.006,color=green,label='Two O')
a.plot(P,1000*r['D'],'o-',color='#172a3a',markerfacecolor='white',label='Total',lw=1.25)
kin=data('kinetic')
a.plot(P,1000*kin[kin['case']=='fine']['D'],'s--',color=red,ms=3,label='Nonlinear',lw=1.1)
a.set(ylabel='D (10⁻³ holes per Cu)',ylim=(-18,1))
a.legend(ncol=2,loc='lower left',columnspacing=.85,fontsize=7,handlelength=1.2)
panel(b,'B   Josephson contrast at +350 mV')
b.plot(P,100*r['A'],'o-',color=blue,label='Two electrodes')
b.plot(P,100*r['long'],'s--',color=red,mfc='none',label='19-site cell')
b.plot(P,100*r['matched'],'^-',color=green,label='Gap matched at each p')
b.errorbar(.17,11.9,yerr=3.08,fmt='*',color='#162b38',capsize=3,ms=8,label='Calibration')
b.set(ylabel='A (%)',ylim=(-1,31))
b.legend(loc='upper left',fontsize=7,ncol=2,columnspacing=.85,handlelength=1.4)
panel(c,'C   What charge alone predicts')
c.plot(P,100*r['fixed'],'s-',color=red,label='Structure at fixed charge')
c.plot(P,100*r['replay'],'o-',color=green,label='Charge replay')
c.plot(P,100*r['local'],'^--',mfc='none',color=gray,label='Local approximation')
c.set(ylabel='A (%)',ylim=(-2,23))
c.legend(loc='upper left',fontsize=7,ncol=1,handlelength=1.6)
panel(d,'D   Simulated crystal series')
t=data('synthetic_crystals')
t=t[t['k']==3]
d.scatter(t['p'],100*t['A'],s=10,color=gray,alpha=.58)
d.plot(P,100*r['A'],'--',color=blue,label='Input')
d.errorbar(P,100*r['simulated'],yerr=100*(r['sim_hi']-r['simulated']),fmt='o',capsize=3,color=red,label='Recovered')
d.legend(loc='upper left',ncol=2,fontsize=7,columnspacing=.85)
d.set(ylabel='A (%)',ylim=(-1,33))
for ax in axes.flat: dopings(ax)
finish(fig,'prediction')

fig,axes=plt.subplots(2,2,figsize=(7.3,5.15),layout='constrained')
a,b,c,d=axes.flat
panel(a,'A   Representative junction spectrum')
q=data('comparison_trace')
for low,high in [(-.315,-.260),(-.150,-.10),(.10,.15),(.260,.315)]:
    a.axvspan(low*1000,high*1000,color='#e5ebee',alpha=.95,zorder=-4)
for key,col,label,ls in [('observed','#273542','Published','-'),('joint',blue,'Model','--')]:
    for sign in [-1,1]:
        sub=q[q['V']*sign>0]
        a.plot(1000*sub['V'],sub[key],color=col,ls=ls,lw=1.45,label=label if sign==1 else None)
a.set(xlabel='Junction bias (mV)',ylabel='Conductance (nS)',xlim=(-323,323),ylim=(-5,395))
a.legend(loc='upper left',fontsize=7,handlelength=1.6)
b.set_title('B   Resistance as a separate constraint',loc='left')
k=data('comparison')
s=k[k['fit']=='free']
t=k[k['fit']=='joint']
target=data('absolute')[0]
b.axhspan(target['p05'],target['p95'],color=gray,alpha=.15,label='Central 90% of pixels')
b.axhline(target['mean'],lw=1,ls=':',color=gray)
b.plot(1000*s['window'],s['R'],'^-',color=red,label='Reversing fit')
b.plot(1000*t['window'],t['R'],'o-',color=blue,label='Setpoint fit')
b.set(yscale='log',xticks=[15,20,25,30,35],ylabel='Mean R$_{N}$ (MΩ)',xlabel='Overlap half-width (mV)',ylim=(7,1400))
b.legend(loc='center left',fontsize=7,ncol=1)
panel(c,'C   Predicted endpoint signs')
alt=data('junction_test160')
alt=alt[(alt['selected']==1)&(alt['mode']=='orbital')&(alt['weight']==25)][0]
c.plot(P,100*r['A'],'o-',color=blue,label='Setpoint fit')
c.plot(P,[100*alt['A'+str(round(p*100))] for p in P],'^--',color=red,label='Reversing fit')
c.errorbar(.17,11.9,yerr=3.08,fmt='*',color='#162b38',capsize=3,ms=8)
c.set(ylabel='A (%)',ylim=(-15,60))
c.legend(loc='upper right',fontsize=7)
panel(d,'D   Choice of normalization bias')
q=data('normalization')
q=q[(q['charge']=='absolute')&(q['case']=='full')]
for val,col,sty,label in [(.35,blue,'o-','+350 mV'),(-.35,red,'s--','−350 mV')]:
    y=q[q['V']==val]['A']
    d.plot(P,y*100,sty,color=col,label=label)
d.set(ylabel='A (%)',ylim=(-40,36))
d.legend(loc='upper left',fontsize=7,ncol=2,handlelength=1.8,columnspacing=1.)
for ax in [c,d]: dopings(ax)
finish(fig,'junction')

fig,axes=plt.subplots(1,2,figsize=(7.3,2.6),layout='constrained')
a,b=axes
h=data('homogeneous')
h=h[h['n']==320]
a.set_title('A   Uniform pair proxy',loc='left')
a.plot(h['p'],h['F'],color=blue)
a.plot(P,r['F'],'o',color=blue)
a.axvline(.138,ls=':',color=gray,lw=1)
a.set(ylabel='F (common model units)',xlabel='Holes per planar Cu')
a.tick_params(axis='x',labelsize=8)
panel(b,'B   Measured SrO interstitial profiles')
g=data('defect_bins')
for tc,col in zip([55,68,82,91],[blue,green,red,gray]):
    a1=g[(g['channel']=='Sr')&(g['Tc']==tc)]
    b.plot(a1['phi']*180/np.pi,a1['density'],label=f'{tc} K',lw=1.2,color=col)
b.set(xlabel='Phase about crest (degrees)',xticks=[-180,-90,0,90,180],ylabel='Density (nm⁻²)',ylim=(0,.68))
b.legend(loc='upper center',ncol=4,columnspacing=.9,handlelength=1.2,fontsize=7)
finish(fig,'charge_control')

fig,axes=plt.subplots(2,2,figsize=(7.3,5.3),layout='constrained')
a,b,c,d=axes.flat
panel(a,'A   Which pair amplitude?')
z=data('pair_energy')
z=z[(z['n']==160)&(z['mode']=='orbital')]
for k,label,col,mark in [('equal','Equal time',gray,'^--'),('J','Pair current',green,'s-'),('P','Normalized',blue,'o-')]:
    a.plot(P,100*z[k],mark,color=col,label=label)
a.legend(loc='upper left',ncol=3,columnspacing=.85,handlelength=1.3,fontsize=7)
a.set(ylabel='Signed harmonic (%)',ylim=(-13,26))
panel(b,'B   Contributions to contrast')
q=data('marginal')
q=q[q['observable']=='A']
for k,label,col,mark in [('charge','Charge',green,'o-'),('hop','Hopping',blue,'s-'),('exchange','Interaction',red,'^-')]:
    b.plot(P,100*q[k],mark,color=col,label=label)
b.set(ylabel='Contribution (% points)',ylim=(-2.,17.5))
b.legend(loc='upper right',fontsize=7,handlelength=1.35)
panel(c,'C   Spatially varying tunneling paths')
u=data('filter_dynamic')
v=u[u['refpass']==1]
lo=np.array([min(v[v['p']==p]['A']) for p in P])
hi=np.array([max(v[v['p']==p]['A']) for p in P])
c.fill_between(P,100*lo,100*hi,color=blue,alpha=.2,label='148 filters')
c.plot(P,100*r['A'],'o-',color=blue,label='Fixed contact')
var=data('path_variation')
alt=var[(var['case']=='log_slope')&(var['parameter']==2)]
c.plot(P,100*alt['A'],'^--',color=red,label='Varying ratio')
c.set(ylabel='A (%)',ylim=(-9,40))
c.legend(loc='upper left',fontsize=7,handlelength=1.45,columnspacing=.9)
for ax in [a,b,c]:dopings(ax)
panel(d,'D   Testing the reference constraint')
s=u[u['p']==.12]
t=u[u['p']==.21]
d.axvline(0,color='#bcc7cc',lw=.8,zorder=-3)
rev=(s['A']*t['A']<0)
for m,label,col,sz,alpha in [((s['refpass']==0)&~rev,'Outside',gray,11,.28),
        (rev,'Reversing',red,13,.9),(s['refpass']==1,'Admitted',blue,13,.6)]:
    d.scatter(100*s[m]['A'],100*t[m]['A'],s=sz,c=col,alpha=alpha,label=label,lw=0)
d.set(xlabel='A at 0.12 (%)',ylabel='A at 0.21 (%)',xlim=(-70,94),ylim=(-68,93))
d.legend(loc='upper left',fontsize=7,handletextpad=.1,handlelength=1.2)
d.tick_params(labelsize=8)
finish(fig,'mechanism')

fig,axes=plt.subplots(1,2,figsize=(7.3,2.85),layout='constrained')
a,b=axes
panel(a,'A   Subgap conductance at p ≈ 0.17')
panel(b,'B   Subgap spatial harmonic')
r=data('low_bias')
for channel,col,shape,label in [(1,'#1b2839','o','Low range'),(2,gray,'s','Rescaled')]:
    q=r[(r['channel']==channel)&(r['width']==.15)&(r['topograph']==0)]
    a.plot(1000*q['V'],q['mean'],shape,color=col,mfc='white',zorder=4,label=label)
    b.plot(1000*q['V'],100*q['A'],shape,color=col,mfc='white',zorder=4)
k=data('matched_test160')
k=k[(k['window']==.015)&(k['p']==.17)]
for name,scale,pair,col,style,title in [('principal',100,1,blue,'-','Main fit'),('matched',78,1,red,'--','Matched tip'),
                                         ('matched',78,0,green,':','Pair datum withheld')]:
    row=k[(k['label']==name)&(k['scale']==scale)&(k['pair']==pair)][0]
    a.plot(1000*q['V'],[row['g'+str(i)] for i in range(4)],ls=style,color=col,label=title,lw=1.7)
    b.plot(1000*q['V'],[100*row['a'+str(i)] for i in range(4)],ls=style,color=col,lw=1.7)
a.legend(loc='upper left',fontsize=7,handlelength=1.45)
for ax in axes:ax.set(xlabel='Junction bias (mV)',xticks=[3.5,7.,10.5,14.])
a.set(ylabel='Mean (nS)',ylim=(-.6,18.3))
b.set(ylabel='Signed harmonic (%)',ylim=(-11,11))
finish(fig,'low_check')

fig,axes=plt.subplots(1,2,figsize=(7.3,2.9),layout='constrained')
a,b=axes
panel(a,'A   Different charge descriptions')
z=data('orbital')
q=data('kinetic')
s=data('decision')
a.plot(P,1000*s['D'],'o-',color=blue,label='Orbital')
for case,key,col,mark,name in [('fine','D',red,'s--','Nonlinear'),
        ('fine','bare_D',gray,'^-','Bare band'),('no_onsite','bare_D',green,'v:','Bare, no site shift')]:
    t=q[q['case']==case]
    a.plot(P,1000*t[key],mark,color=col,label=name)
a.set(ylabel='D (10⁻³ holes per Cu)',ylim=(-41,3))
a.legend(loc='lower left',ncol=2,fontsize=7,handlelength=1.4,columnspacing=1.)
panel(b,'B   Propagation to the microscope')
b.plot(P,s['A']*100,'o-',color=blue,label='Orbital')
u=data('kinetic_test')
for case,col,mark,name in [('kinetic_fine',red,'s--','Nonlinear'),('bare_fine',gray,'^-','Bare band'),
                           ('bare_no_onsite',green,'v:','Bare, no site shift')]:
    t=u[(u['charge']==case)&(u['case']=='full')]
    b.plot(P,t['A']*100,mark,color=col,label=name)
b.set(ylabel='A (%)',ylim=(0,25))
b.legend(loc='lower left',ncol=2,fontsize=7,handlelength=1.5,columnspacing=1.)
for ax in axes:dopings(ax)
finish(fig,'charge_transfer')
