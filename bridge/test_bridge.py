"""Fast checks using the archived coefficients and no expensive PySCF runs."""
if __name__ == '__main__':
    from bridge_limits import cap_memory
    cap_memory()

import json
from itertools import product
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from bridge_limits import MAX_BYTES, share_memory
from bridge_output import save_json
from calibration import transfer
from coherent import harmonic, allowed
from conductance import compare, imbalance, spread
from measurement import integrate
from resolution import slopes
from sign_audit import amplitude_bounds, audit, mixture, shape_mixture
from nonlinear_bound import certify, fields, combine, thermal
from proofmath import R, ctx, rat, real, mesh, Tip, midpoint
from projected import point
from response_model import ProjectedCell, cluster_drive, charge, uniform, OUT


class BudgetTests(unittest.TestCase):
    def test_process_limits(self):
        # Check the hard cap in a fresh process, without permanently lowering
        # the test runner's own limit when run by unittest discovery.
        cmd = [sys.executable, '-c', '''import resource, bridge_limits as limits
limits.cap_memory()
print(*resource.getrlimit(resource.RLIMIT_AS))''']
        before = resource.getrlimit(resource.RLIMIT_AS)
        capped = tuple(MAX_BYTES if a < 0 else min(MAX_BYTES, a) for a in before)
        self.assertEqual(tuple(map(int, subprocess.check_output(cmd).split())), capped)
        with self.assertRaisesRegex(RuntimeError, 'abort'):
            with share_memory(3):
                self.assertEqual(resource.getrlimit(resource.RLIMIT_AS)[0], capped[0]//4)
                child = subprocess.check_output(cmd)
                self.assertEqual(int(child.split()[0]), capped[0]//4)
                raise RuntimeError('abort')
        self.assertEqual(before, resource.getrlimit(resource.RLIMIT_AS))
        with self.assertRaises(MemoryError):
            with share_memory(10**9):
                self.fail('must reject a share smaller than existing mappings')

    def test_atomic_output(self):
        with TemporaryDirectory() as folder:
            p = Path(folder)/'result.json'
            save_json(p, {'value': 1})
            with self.assertRaises(ValueError):
                save_json(p, {'value': float('nan')})
            self.assertEqual(json.loads(p.read_text()), {'value': 1})
            self.assertEqual(list(p.parent.iterdir()), [p])


class ApertureTests(unittest.TestCase):
    def test_phase_parity(self):
        from aperture_bound import phase_tables
        with ctx.workprec(112):
            n,i,j=20,1,7
            phases=phase_tables([(1,0),(0,1),(1,-1)],n,10)
            kx,ky=2*np.pi*(i+.5)/n,2*np.pi*(j+.75)/n
            for a,b in ((1,0),(0,1),(1,-1)):
                u=np.exp(1j*(a*kx+b*ky))
                v=np.exp(1j*(b*kx+a*ky))
                for odd,target in ((False,(u+v)/2),(True,(u-v)/2)):
                    c,s=phases(i,j,a,b,odd=odd)
                    self.assertLess(abs(complex(float(c),float(s))-target),2e-15)

    def test_dressed_pair_displacements(self):
        """Exercise the live interval contraction, independent of the stored result."""
        import dressed_bound as db
        from pair_check import explicit_response,check_unbinned
        # Skip only the expensive Gaussian normal convolutions. Retain
        # both anomalous tip kernels, phase projections and orbit sums.
        class OnlyPairs(db.Satellites):
            def finish(self,*args):
                self.norms=()
                self.low_plaquette=self.low_local=R(0)
            def evaluate(self,E):
                return [R(0)]*4

        source='bound_cas2Jpt_archive_17_20_40.json'
        record=json.loads((OUT/source).read_text())
        heights=[59,65,71]
        # The zero normal block is only a placeholder for combine_contact.
        zero=[[0.,0.]]*9
        info=dict(heights=heights,sigma_mv=20,source=source,order=[(0,0)],
                  sheets=[[[zero]*10]]*2,low_tip=0.,low_sample=[0.,0.],z=1.,
                  l1=[1.,1.],tip_z=1.,norms=[[1.,1.]]*3)
        with ctx.workprec(112), patch.object(db,'Satellites',OnlyPairs):
            data=db.combine_contact(info,*db.gather(record,info))
        lo,hi,exact=check_unbinned(data,record,order=0)
        self.assertTrue(np.all(lo>0))
        self.assertTrue(np.all(hi-lo<1.e-7))
        np.testing.assert_allclose(exact,explicit_response(record,heights),atol=1e-13,rtol=0)
        # An even projection on both sides passes reflection symmetry but
        # cancels the whole pair response of this cross-shaped contact.
        data['pair']=[zero]*6
        with self.assertRaisesRegex(ArithmeticError,'unbinned check outside interval'):
            check_unbinned(data,record)

    def test_archived_dressed_matrices(self):
        from aperture import apertures, displacements
        from wannier import surface
        import csv
        self.assertEqual(sum(sum(w['cross'].values()) for w in
                             displacements({'cross':apertures()['cross']}).values()),25)
        for path in sorted(OUT.glob('dressed_*_archive_*_d20.json')):
            data=json.loads(path.read_text())
            rec=json.loads((OUT/data['source']).read_text())
            lo,hi=np.moveaxis(np.array(data['pair']).reshape(6,3,3,2),-1,0)
            self.assertTrue(np.all(lo>0))
            self.assertTrue(np.all(lo<=hi))
            np.testing.assert_array_equal(lo,lo.transpose(0,2,1))
            np.testing.assert_array_equal(hi,hi.transpose(0,2,1))
            with (OUT/f"removal_{rec['model']}_extended.csv").open() as stream:
                rows={int(r['iz']):r for r in csv.DictReader(stream)
                      if r['area']=='cross' and r['p']==rec['p'] and r['route']=='coherent'
                      and r['sigma_mv']=='20'}
            for k,iz in enumerate(data['heights']):
                _,w=surface(iz)
                j=(lo[:,k,k]+hi[:,k,k])/2
                full=j[np.minimum(np.arange(10),10-np.arange(10))]
                self.assertAlmostEqual(float(rows[iz]['mean_j'])/(w@w)/full.mean(),1.,places=6)


class NumericalTests(unittest.TestCase):
    def setUp(self):
        self.model = cluster_drive()
        precision = ctx.prec
        self.addCleanup(setattr, ctx, 'prec', precision)
        ctx.prec = 112

    def test_mesh(self):
        for L, h in [(10, 1), (19, 2)]:
            cell = ProjectedCell(2*L, L, h)
            data = np.array(list(mesh(2*L, L)), float)
            for j, ref in enumerate((cell.e, cell.drive, cell.h, cell.f)):
                np.testing.assert_allclose(data[:, j], ref, atol=1e-14, rtol=0)
            counts, cos, basis = fields(L)
            z = [-cos[(i*h) % L] for i in range(len(counts))]
            np.testing.assert_allclose(midpoint(combine(basis, counts, z)),
                                       cell.mat(cell.x), atol=1e-15, rtol=0)

    def test_divided_difference(self):
        t, d = thermal([R(0), R(0), R(1)], R(2))
        self.assertEqual(d[1], 2)
        self.assertTrue(d[2].overlaps(t[2]))

    def test_tip(self):
        tip = Tip(20, rat(self.model.J))
        vals = [-9., -1.5, -.5, -.015, -.001, 2.**-30, .002, .02, .25, 1., 1.5]
        for z, bound in zip(vals, tip.kernel(vals)):
            exact = R(0)
            for e0, e1, w0, w1 in tip.grid:
                e = real(e0).union(real(e1))
                w = real(w0).union(real(w1))
                exact += w/(real(abs(z))+e)
            self.assertTrue(bound.overlaps(exact if z > 0 else -exact))
            self.assertLess(float(bound.rad()), 1e-9)
        with self.assertRaises(ValueError):
            Tip(708, rat(self.model.J))

    def test_certificate(self):
        # Compare with the repository's independent FFT implementation using
        # direct summation over the tip instead of an energy histogram.
        m = self.model
        nt, n, L, p = 40, 20, 10, .17
        result = certify(m, p, n, nt, sigma_mv=20)
        self.assertLess(result['step'] + result['norm']*float(result['radius']),
                        float(result['radius']))
        cell = ProjectedCell(n, L, 1)
        idx = np.minimum(np.arange(L), L-np.arange(L))
        potential, chi, gap = np.reshape(result['center'], (3, -1))[:, idx]
        local = charge(p, L, 1)
        alpha = 1.5*m.J*(1+m.dJ*cell.x)/(1+local)**2
        state = uniform(nt, p, m.J)
        state['gap'] = result['tip']['gap']
        state['mu'] = result['tip']['mu']
        state['params'][0] += state['alpha']*(result['tip']['chi']-state['chi'])
        xi, d, E, f = point(state, 0)[:4]
        weights = (d*f/E).ravel()/E.size
        current = np.zeros(L)
        occupied = (1-xi/E)/(2*E.size)
        tip_weights = np.stack([occupied.ravel(), (occupied*f**2).ravel()])
        mass, direct, filtered = np.zeros((3, L))

        def collect(energies, u, v, form):
            def site(b):
                return np.fft.ifft(b, axis=1)*np.sqrt(L)
            mix = (site(u)*site(v*form[:, :, None]).conj() +
                   site(v)*site(u*form[:, :, None]).conj()).real/2
            a = abs(site(u))**2
            b = abs(site(u*form[:, :, None]))**2
            for i, poles in enumerate(energies):
                kernel = (weights/(abs(poles[:, None])+E.ravel())).sum(axis=1)
                current[:] += mix[i]@(kernel*np.sign(poles))/len(cell.e)
                mask = poles > 0
                y = (.35-poles[mask, None]-E.ravel())/.02
                deriv = -y*np.exp(-y*y/2)/(.02**2*np.sqrt(2*np.pi))
                g, h = tip_weights@deriv.T
                mass[:] += a[i][:, mask].sum(1)/len(cell.e)
                direct[:] += a[i][:, mask]@g/len(cell.e)
                filtered[:] += b[i][:, mask]@h/len(cell.e)

        cell.collect = collect
        density, bond, pair = cell.observe(local, chi, gap, -potential, alpha, 0, 1, True)[:3]
        np.testing.assert_allclose([density, bond, 4*alpha*pair], [local, chi, gap],
                                   atol=1e-13, rtol=0)
        for v, bounds in zip(current, result['currents']):
            self.assertLess(bounds[0], v)
            self.assertLess(v, bounds[1])
        for key, sig in [('A_pair', current**2), ('A', (current/local)**2),
                         ('raw', (current*gap/local)**2), ('AR', 1/gap)]:
            ref = harmonic(cell.x, sig)
            lo, hi = result[key]
            self.assertLess(lo-2e-14, ref)
            self.assertLess(ref, hi+2e-14)
            self.assertLess(hi-lo, 1e-7)
        direct *= local/mass
        for key, signal in [('direct', direct), ('filtered', filtered),
                            ('equal', (direct+filtered)/2)]:
            bounds = np.array(result['differential'][key]['G'])
            self.assertTrue(np.all(signal >= bounds[idx, 0]), key)
            self.assertTrue(np.all(signal <= bounds[idx, 1]), key)
        critical = np.mean(result['critical'])
        worst = (current/(local*(1+critical*np.sign(cell.x))))**2
        self.assertLess(abs(harmonic(cell.x, worst)), 1e-10)

    def test_imbalance(self):
        x = -np.cos(2*np.pi*np.arange(10)/10)
        proxy = 1+.06*x
        bound = allowed(x, proxy)
        for eps in (bound-.001, bound, bound+.001):
            ratio = 1+eps*np.sign(x)
            self.assertAlmostEqual(spread(ratio*3.1), eps)
            self.assertAlmostEqual(imbalance(x, proxy, ratio*3.1), eps)
        rng = np.random.default_rng(2212)
        for _ in range(100):
            ratio = np.exp(rng.normal(0, .23, len(x)))
            d = imbalance(x, proxy, ratio)
            self.assertLessEqual(abs(d), spread(ratio)+1e-14)
            self.assertEqual(d < bound, x@(proxy/ratio**2) > 0)
        with self.assertRaises(ValueError):
            spread(np.array([0, 1]))
        bad = compare(x, np.ones_like(x), np.sqrt(proxy), x)
        self.assertEqual(bad['positive'], 0)
        self.assertNotIn('A', bad)

    def test_differentiation(self):
        step = .00025
        E = np.arange(3001)*step
        spectrum = np.array([1+2*E, 2-E])
        primitive = np.array([E+E**2, 2*E-E**2/2])
        np.testing.assert_allclose(integrate(E, spectrum, .35001),
                                   [.35001+.35001**2, .70002-.35001**2/2])
        for sigma, width in [(0., .05), (.02, 0.), (.01, .05)]:
            flat, d = slopes(E, primitive, spectrum*step, step, sigma, width)
            np.testing.assert_allclose([flat, d], [[1.7, 1.65]]*2, rtol=1e-11)

    def test_affine_transfer(self):
        axis = .00025*np.arange(-1400, 1401)
        g = 3+np.array([1., 2.])[:, None]*(axis/.015)**2
        scale, offset = np.array([.2, 3.]), np.array([.8, .1])
        high = g*scale[:, None]+offset[:, None]
        a, b, endpoint = transfer(axis, g, high, .025)
        np.testing.assert_allclose(a, 1/scale, rtol=1e-12)
        np.testing.assert_allclose(b, -offset/scale, atol=1e-12)
        np.testing.assert_allclose(endpoint, g[:, -1], rtol=1e-12)
        # Even with smoothing and nonparabolic terms, a sitewise gain on
        # the second trace cancels when used in both the fit and endpoint.
        g += np.cos(20*axis)
        ref = transfer(axis, g, g, .025, .002)[-1]
        reduced = transfer(axis, g, g*scale[:, None], .025, .002)[-1]
        np.testing.assert_allclose(ref, reduced, rtol=1e-12)

    def test_amplitude_extrema(self):
        x = [R(1), -R(3)/4, R(0), R(1)/4, -R(1)]
        mass = list(map(R, (5, 4, 1, 3, 2)))
        eps = rat('.03')
        lo, hi = amplitude_bounds(x, mass, eps)
        values = []
        for signs in product((-1, 1), repeat=len(x)):
            y = [m/(1+sign*eps)**2 for m, sign in zip(mass, signs)]
            values.append(2*sum(u*v for u,v in zip(x, y))/sum(y))
        self.assertTrue(lo.overlaps(min(values, key=float)))
        self.assertTrue(hi.overlaps(max(values, key=float)))

    def test_equal_sum_different_sign(self):
        # A flat tip measures the local density at +350 mV. Redistribute
        # weight in four adjacent 50 mV strips. The first two end at the
        # setpoint. The two central strips span the slope window.
        row = json.loads((OUT/'bound_cas2Jpt_archive_12_160_640_d20.json').read_text())
        i = np.arange(10)
        x = -np.cos(2*np.pi*i/10)
        idx = np.minimum(i, 10-i)
        p = np.array(row['charges_before_centering'], dtype=float)[idx]
        p += float(row['p'])-p.mean()
        pair = np.mean(row['currents'], axis=1)[idx]
        widths = np.full(4, .05)
        centers = np.array([.275, .325, .375, .425])
        delta = .03*x[:, None]*np.array([-1., 1., 1., -1.])
        np.testing.assert_allclose(delta@widths, 0, atol=1e-16)
        np.testing.assert_allclose(delta@(centers*widths), 0, atol=1e-16)
        np.testing.assert_allclose(delta[:, :2]@widths[:2], 0, atol=1e-16)
        self.assertTrue(np.all(1+delta > 0))
        perturbed = p*(1+delta[:, 1:3].mean(axis=1))
        self.assertGreater(harmonic(x, (pair/p)**2), 0)
        self.assertLess(harmonic(x, (pair/perturbed)**2), 0)

    def test_fixed_mean_spectrum(self):
        # Positive channels have identical integrated site weights before
        # and after mixing. Any common linear tip acts on their mean equally.
        p = np.array([.11, .13])
        spectrum = p[:, None]*np.array([[.75,.25], [.25,.75]])
        mean = spectrum.sum(axis=0)/p.sum()
        G = spectrum[:, 0]
        x, pair = [R(1), R(-1)], [.13, .12]
        sign, crossing = shape_mixture(x, [1, 1], list(map(real, pair)),
                                       list(map(real, p)), list(map(real, G)))
        self.assertEqual(sign, 'positive_then_negative')
        for fraction in [0., float(crossing), 1.]:
            s = (1-fraction)*p[:, None]*mean + fraction*spectrum
            np.testing.assert_allclose(s.sum(axis=1), p)
            np.testing.assert_allclose(s.sum(axis=0), spectrum.sum(axis=0))
            if 0 < fraction < 1:
                self.assertLess(abs(harmonic(np.array([1., -1.]), (pair/s[:, 0])**2)), 1e-12)

    def test_channel_signs(self):
        # +4/(1+2u)^2 - 1 changes sign at u = 1/2.
        end, sign, crossing = mixture([R(1), R(-1)], [1, 1], [R(2), R(1)],
                                      [R(1), R(1)], [R(3), R(1)])
        self.assertEqual(sign, 'positive_then_negative')
        self.assertTrue(crossing.contains(R(1)/2))
        self.assertTrue(end.contains(1))
        data = audit(OUT/'bound_cas2Jpt_archive_12_160_640_d20.json')
        self.assertEqual(data['sign_normalized'], 'negative')
        self.assertEqual(data['sign_original'], 'negative')
        self.assertGreater(data['critical_lo'], .02232)
        self.assertLess(data['critical_hi'], .02234)
        self.assertLess(data['A_cosine_3pct_hi'], 0)
        self.assertLess(data['A_direct_hi'], 0)
        self.assertGreater(data['A_sum_lo'], 0)

    def test_rejects_bad_grid_and_ball(self):
        with self.assertRaises(ValueError):
            certify(self.model, n=21)
        with self.assertRaises(ArithmeticError):
            certify(self.model, n=10, nt=20, radius='1e-4')


if __name__ == '__main__':
    unittest.main()
