import unittest,csv
import numpy as np
from charge import simpson
from bilayer import P,D,Q,uniform,response
from supercell import Cell
from virtual import pair,sweep,BANK
from transfer import read

class Checks(unittest.TestCase):
    def test_nonuniform_quadrature(self):
        x=np.array([0.,.01,.17,.37,1.])
        self.assertAlmostEqual(simpson(x,x**2),1/3)
        self.assertAlmostEqual(np.ptp(read('occupation.csv')['total']),.01888027,places=6)

    def test_derivatives(self):
        # Test both columns independently, without imposing the gap equation.
        cell=Cell(40)
        st=uniform(40,.17)
        h=1e-6
        for j in [1,2,3]:
            wave=-np.cos(2*np.pi*j*np.arange(10)/10)
            cols=[]
            for i in [0,1]:
                def obs(a):
                    v=np.full(10,-st['mu'])
                    gap=np.full(10,st['gap'])
                    (v if i==0 else gap)[:] += a*wave
                    return cell.observe(v,gap)@wave/5
                cols.append((obs(h)-obs(-h))/(2*h))
            np.testing.assert_allclose(np.array(cols).T,response(st,j/10),atol=2e-8)

    def test_grid(self):
        r=read('bilayer.csv')
        for q in (0,.1,Q,.15):
            a=r[r['q']==q]['A'].reshape(4,6)
            self.assertLess(max(abs(a[-1]-a[-2])),.004 if q==0 else .0002)
        u=r[r['q']==0]
        np.testing.assert_allclose(u['A'],u['A_local'],atol=3e-6)
        self.assertTrue((read('variants.csv')['A'][read('variants.csv')['q']==Q]<0).all())
        s=read('supercell.csv')
        self.assertEqual(len(s),30)
        self.assertLess(max(s['error']),2e-8)
        for L in (10,19,20):
            a=s[s['L']==L][-6:]
            self.assertLess(max(abs(a['A']-a['A_linear'])),.0005)
            np.testing.assert_allclose(a['D'],D,atol=3e-8)

    def test_matching(self):
        with open('results/structure.csv') as f:
            rows=list(csv.DictReader(f))
        targets=np.genfromtxt('results/reference.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
        for r in rows:
            if r['drive'].startswith('joint') and float(r['p'])==.17 and float(r['q'])==0:
                i=int(r['drive'][5:])
                self.assertAlmostEqual(float(r['A_M']),targets['A'][i+1])
                self.assertAlmostEqual(float(r['D']),-.0120265914)

    def test_stencil(self):
        x=-np.cos(2*np.pi*np.arange(200)/200)
        for p in P:
            y=p+D*x
            c=np.cos(2*np.pi*21/200)
            m=(np.roll(y,21)+np.roll(y,-21)-2*c*y)/(2*(1-c))
            np.testing.assert_allclose(m,p)
            np.testing.assert_allclose(pair(p,0,0,.045),pair(p,0,1,.045))
        np.testing.assert_allclose(pair(.17,x,0,.045),pair(.17,x,1,.045))

    def test_sweep(self):
        v,widths,q,r,*_=BANK
        np.testing.assert_allclose(q@r[:,:-2],v[:,None]/(v[:,None]**2+widths**2),atol=1e-13)
        class Quiet:
            def normal(self,*args): return np.zeros(args[-1])
        a=np.array([-.3,0.,.7,1.])
        for i,w in enumerate(widths):
            g,peak,_=sweep(Quiet(),a,np.ones(4),i)
            np.testing.assert_allclose(g,a,atol=1e-12)
            np.testing.assert_allclose(peak,w*a/2,atol=1e-12)
        s=read('synthetic_groups.csv')
        self.assertTrue(s['hi'][0]<0<s['lo'][5] and min(s['lo'][6:24])>0)

    def test_evidence(self):
        self.assertGreater(float(read('registration.csv')['correlation']),.98)
        markers=read('ordering.csv')
        self.assertTrue((markers['upward_shift']*markers['V']<0).all())
        with open('results/certificate.csv') as f:
            r=list(csv.DictReader(f))
        self.assertEqual(len(r),60)
        self.assertTrue(all(int(x['numerator'])<0 for x in r if x['low']=='1/10'))
        self.assertTrue(any(int(x['numerator'])>0 for x in r if x['low']=='1/5'))

    def test_projected_uniform(self):
        from projected import uniform as projected, response as kernel
        from calibrate import J0
        for p in P:
            st=projected(128,p,J0)
            left,right=[projected(128,p+v,J0) for v in [-1e-5,1e-5]]
            r=kernel(st,0,hop=0,force=1)
            for label,key in [('gap','dgap'),('chi','dchi')]:
                self.assertAlmostEqual((right[label]-left[label])/2e-5,r[key],delta=1e-5)

    def test_nonlinear_charge(self):
        from projected_cell import ProjectedCell
        cell=ProjectedCell(60,10,1)
        t=read('training.csv')[-1]
        shift=read('spectral_fit.csv')[0]['offset']
        for p in [.12,.17,.21]:
            r=cell.run(p,shift,t['dj'],t['eta'],amp=.05,J=t['J'])
            self.assertLess(abs(r['A']-r['Alin'])/.05,5e-5)
            self.assertLess(abs(r['D']-r['Dlin'])/.05,1e-6)
        for name in ['spectral_fit.csv','projected_cell.csv']:
            s=read(name)
            self.assertLess(max(s['sum_error']),4e-8)
            self.assertLess(max(s['error']),3e-8)
            self.assertTrue(np.all(s['D']<0))
        self.assertEqual(len(read('nonlinear.csv')),72)

    def test_independent_calibrations(self):
        for n in [100,160]:
            r=read(f'empirical{n}.csv')
            self.assertEqual(len(r),6)
            self.assertLess(max(abs(r['Apeak']+.045)),.00031)
            self.assertTrue((r['A']>.05).all())
        r=read('spectral_fit.csv')
        self.assertEqual(len(r),24)
        self.assertLess(max(abs(r[r['n']==152]['A']-r[r['n']==228]['A'])),.0005)
        s=read('interventions.csv')
        self.assertLess(max(abs(s['interaction'])),.004)
        self.assertTrue((s['fixed']>s['replay']).all())
        self.assertTrue((read('continuum.csv')['A']>0).all())

    def test_certificate(self):
        for label in ['128','256','128wide','256wide']:
            r=read('dyadic'+label+'.csv')
            self.assertEqual(len(r),243)
            self.assertGreater(min(r['numer12']/r['denom']),.03)
            self.assertGreater(min(r['numer21']/r['denom']),.10)
        r=read('screen.csv')
        self.assertEqual(sum(r['count']),sum(r['same']))
        self.assertEqual(sum(r['reverse']),0)

    def test_field_transfer(self):
        from virtual import projected_maps
        m=np.load('results/maps160.npy')
        for i,p in enumerate(P):
            got=projected_maps(p,np.arange(10)*2*np.pi/10)
            np.testing.assert_allclose(got,m[i,[1,4,5]],atol=1e-10)
        r=read('synthetic_groups.csv')
        self.assertTrue((r['lo'][r['k']==2]>0).all())


    def test_independent_charge(self):
        from orbital import Archive,solve,lindhard
        from defect_test import table
        a=Archive()
        o=read('occupation.csv')
        np.testing.assert_allclose(a.occ0[:,0],o['Cu'])
        np.testing.assert_allclose(a.occ0[:,1],o['O_pair'])
        q=table('orbital')
        self.assertEqual(len(q),78)
        self.assertLess(max(q['D']),0)
        self.assertLess(max(q['Dcu']),0)
        self.assertLess(max(q['Do']),0)
        self.assertLess(max(q['error']),1e-12)
        self.assertGreater(min(q['curv']),0)
        base=q[q['case']=='absolute']
        self.assertLess(max(abs(base['D']-q[q['case']=='fine']['D'])),1.e-6)
        z=table('orbital_sites')
        for p in P:
            u=z[(z['case']=='absolute')&(z['p']==p)]
            np.testing.assert_allclose(u['p_local'],5-u['Cu_n']-u['oxygen_n'],atol=2.e-12)
            self.assertAlmostEqual(p,u['p_local'].mean())
            v=lindhard(p,10,320,.01)
            self.assertLess(max(abs(1/v-1/v[0])),.5)
        self.assertLess(abs(solve(a,.17,amplitude=0)[0]['D']),1.e-12)
        b=read('orbital_bound.csv')
        self.assertEqual(len(b),192)
        self.assertGreater(min(b['electron_harmonic_lower']),.0066)

    def test_defects_and_quadrature(self):
        from defect_test import table
        from projected_cell import ProjectedCell
        from intervene import constrained
        r=table('defect_harmonics')
        self.assertEqual(len(r),11)
        self.assertTrue((r['per_Cu'][r['channel']=='Sr']<0).all())
        # A rigid translation of charge alone must translate both quadratures.
        t=read('training.csv')[-1]
        m=ProjectedCell(40,10,1,asymmetric=True)
        local=.17+.01*m.x
        constrained(m,t['J'],.17,local,t['dj'],t['eta'],0)
        baseline=m.maps.copy()
        constrained(m,t['J'],.17,np.roll(local,3),t['dj'],t['eta'],0)
        np.testing.assert_allclose(m.maps,np.roll(baseline,3,axis=1),atol=2.e-7)
        for n in [80,120]:
            s=read(f'defect_test{n}.csv')
            self.assertEqual(len(s),36)
            self.assertLess(max(s['error_full']),3.e-8)
            self.assertGreater(min(s['full']),.05)

    def test_electrodes(self):
        from redistribution import conv,value,envelope,folded,nodal_broaden
        rng=np.random.default_rng(417)
        a,b=rng.random((2,2,3,141)),rng.random((2,2,1,141))
        g=conv(a,b,.0025)
        for i in [1,35,64,139,140]:
            np.testing.assert_allclose(g[:,:,i],value(a[:,:,:,:i+1],b[:,:,:,:i+1],.0025),atol=2e-13)
        sx=np.arange(2001)*.001
        f,d=envelope(sx,.05,.1)
        self.assertAlmostEqual(np.trapezoid(f,dx=.001),1,places=6)
        np.testing.assert_allclose(np.gradient(f,.001,edge_order=2)[1:-1],d[1:-1],atol=.35)
        # Half-axis broadening kernels are positive with analytic derivative.
        poles=np.zeros((1,1,2001))
        poles[0,0,137]=1
        for func in [folded,nodal_broaden]:
            f,d=func(poles,.025,.001,2000)
            self.assertGreaterEqual(f.min(),-1e-11)
            self.assertGreater(np.trapezoid(f[0,0],dx=.001),.99)
            self.assertLess(max(abs(np.gradient(f[0,0],.001)[1:-1]-d[0,0,1:-1])),.92)
        self.assertLess(abs(f[0,0,0]),1.e-11)

    def test_trace_and_calibration(self):
        from defect_test import table
        r=read('sis_trace.csv')
        self.assertTrue(np.all(np.diff(r['V'])>0))
        self.assertTrue(.060<r['V'][r['G'].argmax()]<.065)
        self.assertLess(abs(read('absolute.csv')[0]['mean']-18.133),.002)
        train=read('absolute_train.csv')
        self.assertEqual(len(train),48)
        fit=read('absolute_choice.csv')[-1]
        self.assertLess(abs(fit['Aref']-.119),.002)
        self.assertLess(abs(fit['R']-18.133),.10)
        self.assertEqual(fit['score'],train['score'][(train['weight']==25)&(train['minimum']>0)].min())
        self.assertTrue(fit['test']>fit['train'])
        t=table('absolute_test160')
        high=t[(t['index']==fit['index'])&(t['mode']=='orbital')]
        self.assertEqual(len(high),30)
        self.assertTrue((high['Gmin_positive']>0).all())
        self.assertGreater(high['A'].min(),.05)
        b=table('junction_test160')
        y=b[(b['selected']==1)&(b['mode']=='native')&(b['weight']==25)][0]
        self.assertTrue(y['A12']>0>y['A21'])
        s=read('setpoint160.csv')
        rejected=s[s['index']==y['index']]
        self.assertAlmostEqual(rejected['R'][rejected['window']==.015][0],791.74,delta=.25)
        self.assertGreater(min(rejected['R']),max(read('absolute.csv')['p95'])*2)
        g=table('width160')
        ref=g[(g['p']==.17)&(g['label']=='fit')][0]
        self.assertAlmostEqual(ref['resistance'],-.05164335,delta=.00005)

    def test_nonlinear_contact_bounds(self):
        from contact_bound import mul,left,right,polynomial
        p=mul([2,7,4],[1,8,3])
        def f(p,x):return sum(c*x**j*(1-x)**(len(p)-1-j) for j,c in enumerate(p))
        for x in [0.,.1,.5,.8,1.]:
            self.assertAlmostEqual(f(left(p),x),16*f(p,x/2))
            self.assertAlmostEqual(f(right(p),x),16*f(p,(1+x)/2))
        for n in [100,160]:
            a=read(f'partial{n}_proof.csv')
            self.assertEqual(sum((a['level']==0)&(a['holds']==0)),1)
            self.assertTrue((a['holds'][a['level']<0]==1).all())
            self.assertTrue((a['holds'][a['tolerance']<1]==1).all())
            self.assertTrue((a['error'][a['holds']==0]>.45).all())

    def test_decision(self):
        from defect_test import table
        t=table('protocol')
        self.assertEqual(len(t),66)
        self.assertLess(max(t['sum_error']),4e-8)
        self.assertLess(max(t['error']),3e-8)
        r=read('decision.csv')
        self.assertLess(max(abs(r['interaction'])),.003)
        self.assertTrue(np.all(r['fixed']>r['replay']))
        self.assertTrue(np.all(r['A']>.05))
        self.assertLess(r['local'][0],0)
        self.assertLess(max(abs(r['local']-r['derivative'])),.00025)
        self.assertLess(max(abs(r['B'])),1e-10)
        self.assertTrue(np.all(r['sim_lo']>0))
        self.assertTrue(np.all((r['sim_lo']<r['A'])&(r['A']<r['sim_hi'])))
        m=read('margins.csv')
        self.assertLess(max(abs(m['adverse']-m['threshold'])),1e-12)
        self.assertTrue(min(m['margin'][m['threshold']==0])>.09)
        t=table('normalization')
        s=t[(t['charge']=='absolute')&(t['case']=='full')]
        self.assertTrue((s['A'][s['V']>0]>0).all())
        self.assertTrue((s['A'][s['V']<0]<0).all())
        v=read('synthetic_fields.csv')
        v=v[v['k']==3]
        self.assertEqual(len(v),288)
        for k in ['Apeak','Areverse','narrow','wide']:
            self.assertLess(max(abs(v['A']-v[k])),.002)
        self.assertLess(max(abs(v['B'])),.002)

    def test_kinetic_functional(self):
        from kinetic import NormalCell,kinetic,Archive
        from defect_test import table
        # Check the real inversion Hessian along every even Fourier mode.
        cell=NormalCell(40)
        mu=np.full(10,-.83)+.02*cell.x
        n,H=cell.observe(mu,True)
        self.assertGreater(np.linalg.eigvalsh(H).min(),0)
        for k in range(6):
            d=np.cos(np.pi*k*np.arange(10)/5)
            h=1e-6
            diff=(cell.observe(mu+h*d)[0]-cell.observe(mu-h*d)[0])/(2*h)
            np.testing.assert_allclose(H@d,diff,atol=1.e-8)
        flat=NormalCell(40,amplitude=0)
        state,sites=kinetic(flat,Archive(),.17)
        self.assertAlmostEqual(state['D'],0,places=10)
        np.testing.assert_allclose([s['p_local'] for s in sites],.17,atol=1.e-10)
        z=table('kinetic')
        self.assertEqual(len(z),66)
        self.assertGreater(min(z['curvature']),1.)
        self.assertLess(max(z['residual']),1.1e-11)
        self.assertLess(max(z['D']),0.)
        for key in ['D','Dcu','Do']:
            np.testing.assert_allclose(z[key][z['case']=='base'],z[key][z['case']=='no_onsite'],atol=1e-11)
        a=table('kinetic_gap')
        self.assertTrue(np.all(a['difference']<=a['estimate']))
        self.assertLess(max(a['difference']),.00062)
        s=table('kinetic_test')
        self.assertEqual(len(s),24)
        m=s[(s['charge']=='kinetic_fine')&(s['case']=='full')]
        self.assertLess(max(abs(m['A']-read('decision.csv')['A'])),.001)

    def test_mechanism_isolation(self):
        from defect_test import table
        q=read('mechanisms.csv')
        self.assertEqual(len(q),48)
        d=read('decision.csv')
        for c,h,j,key in [(1,1,1,'A'),(1,0,0,'replay'),(0,1,1,'fixed')]:
            z=q[(q['charge']==c)&(q['hop']==h)&(q['exchange']==j)]
            np.testing.assert_allclose(z['A'],d[key],atol=1.e-12,rtol=0)
        t=table('marginal')
        np.testing.assert_allclose(t['charge']+t['hop']+t['exchange'],t['total'],atol=1.e-12)
        a=table('pair_energy')
        b=a[(a['mode']=='orbital')&(a['n']==160)]
        np.testing.assert_allclose(b['P'],d['A'],atol=1.e-12)
        self.assertTrue(np.all((b['equal']<0)&(b['J']>0)))
        np.testing.assert_allclose(b['L0']+b['Ltransfer']+b['Lkernel']+b['LG'],b['L'],atol=1.e-12)

    def test_imaginary_frequency(self):
        from lifetime import contract,hankel,thermal,KB
        from filter_layer import quadrature
        rng=np.random.default_rng(4562)
        m=125
        b=rng.normal(size=m);b[0]=0
        a=rng.normal(size=(3,m));a[:,0]=0
        h=.00025
        e=np.arange(m)*h
        np.testing.assert_allclose(hankel(b,h),thermal(e,e,0)@b,atol=2.e-10)
        for T in [0.,2.1,15.]:
            np.testing.assert_allclose(contract(a,b,h,T),a@thermal(e,e,T)@b,atol=1.e-9,rtol=1.e-12)
        # Matsubara series independent of the thermal quotient formula.
        T=2.1
        w=np.pi*KB*T*(2*np.arange(50000)+1)
        x=np.array([.00025,.0037,.022])
        y=x[:,None]/(x[:,None]**2+w[None,:]**2)
        np.testing.assert_allclose(4*KB*T*y@y.T,thermal(x,x,T),atol=1.e-8,rtol=1.e-8)
        w,weight=quadrature(10)
        y=x[:,None]/(x[:,None]**2+w[None,:]**2)
        np.testing.assert_allclose((y*weight)@y.T,thermal(x,x,0),rtol=2.e-12)

    def test_lifetime(self):
        from defect_test import table
        a=table('lifetime')
        z=a[(a['mode']=='orbital')&(a['n']==160)]
        b=lambda m,t:z[(z['maximum']==m)&(z['temperature']==t)&(z['broadened']==1)]['A']
        self.assertLess(max(abs(b(7.2,2.1)-b(7.2,0.))),3.e-6)
        self.assertLess(max(abs(b(7.2,2.1)-b(3.6,2.1))),6.e-6)
        self.assertLess(max(abs(b(7.2,2.1)-read('decision.csv')['A'])),.0042)

    def test_matched_maps(self):
        from defect_test import table
        from matched_tip import low_reference
        v,m,a,i=low_reference()
        self.assertAlmostEqual(i,.0780226,places=6)
        self.assertTrue(a[0]>0>a[-1])
        s=table('low_bias')
        self.assertTrue(min(s['alignment'])>.80)
        q=table('matched_test160')
        a=q[(q['p']==.17)&(q['window']==.015)&(q['label']=='matched')]
        self.assertEqual(len(a),4)
        self.assertTrue(min(a['min_curve'])>0)
        self.assertTrue(min(a[a['pair']==0]['A'])>.3)
        self.assertTrue(max(a[a['pair']==1]['A'])<.15)
        c=table('comparison')
        self.assertGreater(c[c['fit']=='free']['R'].min(),270)
        t=table('break_check')
        v=t[(t['kind']=='frozen')&(t['group']=='UD')]
        self.assertTrue(min(v['ratio'])>1>max(v['predicted']))

    def test_transfer_proofs(self):
        from defect_test import table
        from transfer_box import LOW,HIGH,stats
        from verify_box import verify
        cert=table('box_proof')
        self.assertEqual(len(cert),8)
        choice=read('absolute_choice.csv')[-1]
        pars=np.array([choice['rs'],choice['rt'],choice['z'],choice['z'],choice['u']])
        q=((pars-LOW)/(HIGH-LOW))[None,:]
        data=np.load('results/box160_13.npy')
        pred=stats(data,q)[0]
        tab=read('decision.csv')[[0,3,5]]
        np.testing.assert_allclose(pred[:3],tab['A'],atol=1.e-12)
        self.assertAlmostEqual(pred[3],tab[1]['R_Mohm'],places=9)
        for r in cert:
            v=verify(int(r['n']),int(r['tip']),r['tag'])
            for name in v:self.assertEqual(v[name],r[name])
        for stem in ['challenge','challenge_orbital']:
            t=table(stem+'160')
            b=t[t['coarse_valid']==1]
            self.assertEqual(len(b),10)
            self.assertTrue(np.all((b['A12']>.09)&(b['A21']>.14)))

    def test_filter_paths(self):
        from defect_test import table
        from filter_layer import determinant
        for A,B,t in [(2.173,1.98,.2),(2.533,1.62,1.23)]:
            for e in [-.11,.11,1j*.2,.35]:
                H=np.array([[B,t],[t,-A]])
                exact=np.linalg.inv(e*np.eye(2)-H)[0,1]
                self.assertAlmostEqual(abs(-t/determinant(A,B,t,e)-exact),0,places=12)
        q=table('filter_dynamic')
        self.assertEqual(len(q),6*486)
        v=q[q['refpass']==1]
        self.assertEqual(len(v),6*148)
        self.assertGreater(min(v['A']),.08)
        self.assertLess(max(v['quad']),1.1e-9)
        self.assertLess(max(q['err']),1.e-12)
        t=read('filter_static.csv')
        self.assertGreater(min(t['A_lower'][::5]),.05)
        a=table('path_variation')
        v=a[(a['case']=='log_slope')&(a['parameter']==2)]
        self.assertTrue(v[0]['A']<-.05<0<v[-1]['A'])
        self.assertAlmostEqual(v[3]['A'],read('decision.csv')[3]['A'],places=12)
        self.assertLess(max(abs(v['R']-read('decision.csv')['R_Mohm'])),.001)

    def test_pilot_and_uncertainty(self):
        from defect_test import table
        from recovery import crit
        self.assertAlmostEqual(crit(23),2.3978751,places=6)
        a=table('power')
        t=a[(a['scenario']=='small')&(a['model']=='pilot')]
        self.assertEqual(min(t[t['correct']>=.80]['n']),24)
        v=table('synthetic_tiles')
        self.assertEqual(len(v),300)
        self.assertGreater(min(v['min_mu']),0)
        self.assertLess(max(v['max_invalid']),.05)
        self.assertEqual(len(table('synthetic_bins')),4800)
        self.assertTrue(min(read('synthetic_joint.csv')['difference_lo'])>0)

if __name__=='__main__': unittest.main(verbosity=2)
