"""Simulated pilot, precision, mask diagnostics and paired residual bootstrap.

No draw is used to update the Hamiltonian. Reuse the main synthetic seeds
only for reproducing the field fits and estimating their within-field errors.
"""
import numpy as np
from virtual import field, P,save,N_BLOCKS
from transfer import read

def crit(df,central=.975):
    nodes,weights=np.polynomial.legendre.leggauss(64)
    def integral(end):
        return np.sum(weights*np.cos(.5*(nodes+1)*end)**(df-1))*end/2
    left,right=0.,np.pi/2
    target=central*integral(right)
    for _ in range(52):
        t=.5*(left+right)
        if integral(t)<target:left=t
        else:right=t
    return np.sqrt(df)*np.tan((left+right)*.5)

def within(diagnostics,groups,seed,source,block,target,j):
    r=np.random.default_rng(seed)
    def audit(X,Y,keep,ph,maps,b,result,topo):
        mask=(X>=1/15)&(X<1-1/15)&(Y>=1/15)&(Y<1-1/15)
        # Tiles span 2.6 nominal periods. Use all unfiltered retained pixels.
        x,y=X[keep],Y[keep]
        design=np.stack([np.ones(len(ph)),x-.5,y-.5,np.cos(ph),np.sin(ph),
                        np.cos(2*ph),np.sin(2*ph)],axis=1)
        tile=lambda u:np.floor((u-1/15)*75/13).astype(int)
        t=tile(x)+5*tile(y)
        assert len(np.unique(t))==25
        xx=np.stack([design[t==d].T@design[t==d] for d in range(25)])
        obs=maps[[0,3]].T
        xy=np.stack([design[t==d].T@obs[t==d] for d in range(25)])
        counts=r.multinomial(25,[.04]*25,size=499)
        c=np.linalg.solve(np.einsum('bk,kij->bij',counts,xx),np.einsum('bk,kij->bij',counts,xy))
        pairs=-c[:,3,0]/c[:,0,0]
        charge=-c[:,3,1]
        mu=c[:,0,0]
        lo,hi=np.quantile(pairs,[.025,.975])
        dl,dh=np.quantile(charge,[.025,.975])
        # Tabulate the invalid fraction for every phase bin, including masked pixels.
        from virtual import phase
        base=phase(topo,.15)
        use=np.floor((ph+np.pi)*8/np.pi).astype(int)%16
        total=np.floor((base[mask]+np.pi)*8/np.pi).astype(int)%16
        labels=dict(series=source,block=block,target=target,field=j)
        losses=[]
        for k in range(16):
            on=use==k
            missing=1-on.sum()/(total==k).sum()
            losses.append(missing)
            groups.append(dict(**labels,bin=k,n=on.sum(),invalid=missing,pair=maps[0,on].mean(),
                                density=maps[3,on].mean(),slope=maps[5,on].mean(),R=maps[4,on].mean()))
        diagnostics.append(dict(**labels,usable=keep.sum(),invalid=1-keep.sum()/mask.sum(),
                              max_invalid=max(losses),min_mu=np.quantile(mu,.025),A=result['A'],B=result['B'],
                              D=result['D'],tile_lo=lo,tile_hi=hi,charge_lo=dl,charge_hi=dh,
                              peak=result['Apeak'],reverse=result['Areverse'],off=result['off']))
    return audit

def scans(pilot_only=False):
    pilots=[];diag=[];bins=[]
    # "pilot" and "main" use disjoint seeds. Neither simulator is read back
    # into the material calibration. k=3 does not access the injection width.
    if not pilot_only:reference=read('synthetic_fields.csv')
    for source,seed,nominal,blocks in [('pilot',802772,(.12,.17,.21),2),('main',2212,P,N_BLOCKS)]:
        if source=='main' and pilot_only:break
        rng=np.random.default_rng(seed)
        for block in range(blocks):
            drift=rng.normal(0,.009)
            tip=rng.uniform(.8,1.2)
            index=rng.integers(2,7)
            for target in rng.permutation(nominal):
                p=target+rng.normal(0,.001)
                measured=p+rng.normal(0,.0015)
                extra=drift+rng.normal(0,.035)
                runs=[field(rng,p,3,None,extra,tip,index,
                            diagnose=within(diag,bins,99930+len(diag),source,block,target,j)) for j in range(2)]
                if source=='main':
                    old=reference[(reference['k']==3)&(reference['block']==block)&(reference['target']==target)]
                    np.testing.assert_allclose(old['A'],[r['A'] for r in runs],atol=1.e-12,rtol=0)
                else:
                    pilots.append(dict(block=block,target=target,ptrue=p,p=measured,p_sd=.0015,tip=tip,
                                 **{k:np.mean([r[k] for r in runs]) for k in runs[0]}))
    save('synthetic_pilot.csv',pilots)
    if pilot_only:return pilots
    save('synthetic_tiles.csv',diag)
    save('synthetic_bins.csv',bins)
    return pilots

def power(pilots):
    # Pooled pilot scatter of paired, block-demeaned crystal contrasts.
    # Three independent groups and two blocks leave just two residual df.
    a=np.array([[next(r['A'] for r in pilots if r['block']==b and r['target']==p)
                for p in [.12,.17,.21]] for b in range(2)])
    err=a-a.mean(0,keepdims=True)-a.mean(1,keepdims=True)+a.mean()
    df=2
    sigma=np.sqrt(np.sum(err**2)/df)
    print('Pilot estimate',sigma,'t23',crit(N_BLOCKS-1))
    rows=[]
    from defect_test import table
    experiment=table('protocol')
    key={name:experiment[(experiment['charge']=='absolute')&(experiment['case']==name)]['A']
         for name in ['full','replay']}
    f=table('local_doping')
    key['local']=f[(f['mode']=='orbital')&(f['n']==320)]['local']
    truth=key['full'][::5]
    for n in [6,8,10,12,16,20,24]:
        rng=np.random.default_rng(6711+n)
        size=40000
        # 10% independent field-pair loss for each crystal plus a 5% block loss.
        # A failed simulated block is redone to yield n valid complete blocks.
        needed=n+rng.negative_binomial(n,.95*.90**6,size=size)
        tip=rng.normal(0,.009,(size,n,1))
        e=rng.normal(size=(size,n,2))
        sig=sigma*np.sqrt(df/np.maximum(rng.chisquare(df,size),1.e-12))
        for name,sd in [('design',.035),('pilot',sig[:,None,None])]:
            obs=tip+e*sd
            m=obs.mean(1)
            width=crit(n-1)*obs.std(1,ddof=1)/np.sqrt(n)
            for scenario,a in [('small',np.array([-.05,.05])),('full',truth),
                           ('replay',key['replay'][::5]),('local',key['local'][::5]),('null',np.zeros(2))]:
                val=m+a
                lo=val-width
                hi=val+width
                reversal=np.any(hi<0,1)&np.any(lo>0,1)
                same=np.all(lo>0,1)|np.all(hi<0,1)
                correct=np.all((np.sign(a)*val)>width,1)
                rows.append(dict(n=n,model=name,scenario=scenario,repetitions=size,pilot_sd=sigma,df=df,
                            t=crit(n-1),correct=correct.mean(),reversal=reversal.mean(),same=same.mean(),
                            missed=(~(same|reversal)).mean(),mean_blocks_redo=needed.mean()-n,
                            joint_coverage=np.all((lo<=a)&(a<=hi),axis=1).mean()))
                if n==N_BLOCKS:print(n,name,scenario,round(correct.mean(),5),round(same.mean(),5))
    assert min(q['n'] for q in rows if q['model']=='pilot' and q['scenario']=='small' and q['correct']>=.8)==N_BLOCKS
    save('power.csv',rows)

def joint():
    # A separate calibration simulator for the local uniform F model.
    # The two held-out settings p ± .003 use the same gain on each block.
    groups=read('synthetic_crystals.csv')
    groups=groups[groups['k']==3]
    f=read('homogeneous.csv')
    f=f[f['n']==320]
    rng=np.random.default_rng(984322)
    rows=[]
    raw=[]
    b=10000
    idx=rng.integers(0,N_BLOCKS,size=(b,N_BLOCKS))
    idx_cal=rng.integers(0,N_BLOCKS,size=(b,N_BLOCKS))
    scale=rng.normal(0,.035,size=(N_BLOCKS,1))
    for p in P:
        t=groups[groups['target']==p]
        assert np.array_equal(t['block'],np.arange(N_BLOCKS))
        # Common tip scale cancels in logarithm. 1% independent fractional noise
        # and 5e-4 true filling SD per held-out setting are stress assumptions.
        q=p+np.array([-.003,.003])+rng.normal(0,.0005,size=(N_BLOCKS,2))
        h=np.interp(q,f['p'],f['F'])*np.exp(scale+rng.normal(0,.01,size=(N_BLOCKS,2)))
        for i in range(N_BLOCKS):
            raw.append(dict(p=p,calibration_block=i,low_p=q[i,0],high_p=q[i,1],
                            F_low=h[i,0],F_high=h[i,1]))
        def estimator(a,cal):
            S=np.diff(np.log(h[cal]),axis=2)[:,:,0].mean(1)/.006
            D=t['D'][a].mean(1)
            A=t['A'][a].mean(1)
            return np.stack([A,D,S,D*S,A-D*S])
        draws=estimator(idx,idx_cal)
        source=np.arange(N_BLOCKS)[None,:]
        point=estimator(source,source)[:,0]
        vals={}
        for k,obs,z in zip(['A','D','slope','local','difference'],draws,point):
            lo,hi=np.quantile(obs,[.0125,.9875])
            vals.update({k:z,k+'_lo':lo,k+'_hi':hi})
        rows.append(dict(p=p,**vals))
        print('Synthetic residual',p,point[-1],vals['difference_lo'],vals['difference_hi'])
    save('synthetic_calibration.csv',raw)
    save('synthetic_joint.csv',rows)

if __name__=='__main__':
    import sys
    planning='pilot' in sys.argv
    pilot=scans(planning)
    power(pilot)
    if not planning:joint()
