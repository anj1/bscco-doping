"""Fast checks using the archived coefficients and no expensive PySCF runs."""
if __name__ == '__main__':
    from bridge_limits import cap_memory
    cap_memory()

import json
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from bridge_limits import MAX_BYTES, share_memory
from bridge_output import save_json
from coherent import harmonic, allowed
from conductance import compare, imbalance, spread
from measurement import integrate
from resolution import slopes
from sign_audit import audit, mixture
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
