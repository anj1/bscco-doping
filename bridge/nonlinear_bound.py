"""Local existence and harmonic enclosures for the fixed-charge folded cell.

See Bounds.md for the matrix remainder estimates. The input charges and the
two exchange coefficients are frozen decimals. No spectral binning is used.
"""
if __name__ == '__main__':
    from bridge_limits import cap_memory
    cap_memory()

import argparse
from functools import lru_cache
from math import gcd
import numpy as np
from scipy.optimize import root

from bridge_output import save_json
from proofmath import (R, Mat, ctx, rat, diagonal, mat, midpoint, eye, mmax, sup, fro,
                       err, constants, mesh, clip_bounds, exact_vec, Tip)
from response_model import charge, drive_by_name, MODELS, ProjectedCell, uniform, OUT, P


def fields(L):
    """Reflection-even Fourier projectors, with multiplicities kept separate."""
    k = L // 2 + 1
    index = [min(i, L-i) for i in range(L)]
    counts = [index.count(j) for j in range(k)]
    cos = [(2*R.pi()*i/L).cos() for i in range(L)]
    basis = [Mat([[cos[((a-b)*j) % L]/L for b in range(L)] for a in range(L)])
             for j in range(k)]
    return counts, cos, basis


def combine(basis, counts, values):
    L = basis[0].nrows()
    return sum((A*(m*y) for A, m, y in zip(basis, counts, values)), Mat(L, L))


def average(A, values):
    """Anticommutator with a diagonal form factor, divided by two."""
    D = diagonal(values)
    return (A*D + D*A)/2


def proposal(model, p, local, n, L, h, drive):
    """Untrusted center. The certificate recomputes the residual independently."""
    cell = ProjectedCell(n, L, h)
    k = L//2+1
    st = uniform(n, p, model.J)
    sites = np.minimum(np.arange(L), L-np.arange(L))
    a = 1.5*model.J*(1+model.dJ*cell.x*drive)/(1+local)**2

    def fun(y):
        potential, chi, gap = y.reshape(3, k)[:, sites]
        density, bond, pair = cell.observe(local, chi, gap, -potential, a, 0, drive)[:3]
        return np.stack([density-local, chi-bond, gap-4*a*pair])[:, :k].ravel()

    y = np.stack([local-p-st['mu'], np.full(L, st['chi']),
                  st['gap']*(1+drive*model.dJ*cell.x)])[:, :k].ravel()
    sol = root(fun, y, tol=1.e-12)
    if max(abs(sol.fun)) > 1.e-12:
        raise ArithmeticError(('no accurate center', sol.message, sol.fun))
    return sol.x


def eig_frame(H):
    """Enclose a nearby exact orthogonal frame, including repeated eigenvalues."""
    values, vectors = np.linalg.eigh(midpoint(H))
    lam = exact_vec(values)
    U = mat(vectors)
    I = eye(len(lam))
    # One polar Newton step makes the frame error quadratic.
    V = U*(3*I-U.transpose()*U)/2
    eta = fro(V.transpose()*V-I)
    assert eta < rat('1e-20')
    Q = V + Mat(len(lam), len(lam), [err(eta)]*len(lam)**2)
    residual = Q.transpose()*H*Q-diagonal(lam)
    return values, lam, Q, residual


def thermal(lam, beta):
    """Function values and first divided differences, including the diagonal."""
    t = [(beta*v).tanh() for v in lam]
    def difference(i, j):
        if lam[i] == lam[j]:
            return beta*(1-t[i]**2)
        return (t[i]-t[j])/(lam[i]-lam[j])
    return t, [difference(i, j) for i in range(len(lam)) for j in range(len(lam))]


def block_matrix(normal, pair):
    a, b = normal.tolist(), pair.tolist()
    return Mat([x+y for x, y in zip(a, b)] +
               [y+[-v for v in x] for x, y in zip(a, b)])


def projections(Q, basis, h, f):
    """Rows are the three unscaled symmetric BdG directions in the Q frame."""
    L = len(h)
    U, V = Mat(Q.tolist()[:L]), Mat(Q.tolist()[L:])
    ut, vt = U.transpose(), V.transpose()
    def normal(A):
        return ut*A*U-vt*A*V
    def pair(A):
        B = ut*A*V
        return B+B.transpose()
    rows = [normal(A) for A in basis]
    rows += [normal(average(A, h)) for A in basis]
    rows += [pair(average(A, f)) for A in basis]
    return Mat([row.entries() for row in rows]), U, V


def evaluate_block(H, basis, h, f, S, tip, beta, variation, differential, forms=None):
    values, lam, Q, residual = eig_frame(H)
    rho = fro(residual)
    gap = min(abs(v) for v in lam)-rho-variation
    if not gap > 0:
        raise ArithmeticError('sample pole may cross zero')
    t, div = thermal(lam, beta)
    A, U, V = projections(Q, basis, h, f)
    if differential is not None:
        for bias_mv, detector in differential.items():
            detector.observe(lam, U, f, gap, bias_mv)
    # Taylor correction at the nearby diagonal matrix. Use a separate norm
    # estimate below for the second-order remainder and derivative variation.
    slope = Mat([[x*y for x, y in zip(row, div)] for row in A.tolist()])
    size = len(lam)**2
    center = A*Mat(size, 1, diagonal(t).entries()) + slope*Mat(size, 1, residual.entries())
    derivative = slope*A.transpose()

    anomalous = S*U*diagonal(tip.kernel(values))*V.transpose()*S
    if forms is not None:
        forms.observe(h, f, anomalous, differential[350].frame)
    current = Mat([[(average(Aj, f)*anomalous).trace()] for Aj in basis])
    # The trace against a symmetric test matrix uses either off-diagonal block.
    kernel_lip = 1/(gap*(gap+tip.minimum))
    return center, derivative, current, kernel_lip, rho, gap


def interval(x):
    return list(clip_bounds(x))


def observables(counts, x, local, gaps, currents):
    def total(y):
        return sum(v*m for v, m in zip(y, counts))
    def harmonic(y):
        assert total(y) > 0
        return 2*total([u*v for u, v in zip(x, y)])/total(y)
    assert all(v > 0 for v in local+gaps+currents)
    proxy = [(j/p)**2 for j, p in zip(currents, local)]
    raw = [a*g*g for a, g in zip(proxy, gaps)]
    pos = total([(abs(u)+u)*v/2 for u, v in zip(x, proxy)])
    neg = total([(abs(u)-u)*v/2 for u, v in zip(x, proxy)])
    assert pos > 0 and neg > 0
    critical = (pos.sqrt()-neg.sqrt())/(pos.sqrt()+neg.sqrt())
    return dict(A_pair=harmonic([j*j for j in currents]), A=harmonic(proxy),
                raw=harmonic(raw), AR=harmonic([1/g for g in gaps]),
                gap=total(gaps)/sum(counts), gap_A=harmonic(gaps), critical=critical)


def certify(model, p=.17, n=20, nt=40, mode='archive', L=10, h=1, radius='2e-12',
            sigma_mv=None, spectroscopy=False, form_factors=False):
    if not __debug__:
        raise RuntimeError('certificate requires assertions')
    if L < 3 or not 0 < h < L or gcd(h, L) != 1 or n < L or n % L:
        raise ValueError('expected a full period and a compatible sample mesh')
    with ctx.workprec(112):
        if (spectroscopy or form_factors) and sigma_mv is None:
            raise ValueError('contact probes require a bias resolution')
        return _certify(model, p, n, nt, mode, L, h, radius, sigma_mv, spectroscopy, form_factors)


@lru_cache(maxsize=1)
def _tip(n, coefficient, precision, sigma_mv):
    # One grid per series. Include working precision in the cache key.
    assert ctx.prec == precision
    return Tip(n, rat(coefficient), sigma_mv=sigma_mv)


def _certify(model, p, n, nt, mode, L, h, radius, sigma_mv, spectroscopy, form_factors):
    counts, cos, basis = fields(L)
    k = len(counts)
    x = [-cos[(j*h) % L] for j in range(k)]
    drive = int(mode != 'replay')
    r = rat(radius)
    assert r > 0
    data = charge(p, L, h, mode)
    np.testing.assert_allclose(data, data[(-np.arange(L)) % L], atol=1e-12, rtol=0)
    inputs = [format(v, '.15f') for v in data[:k]]
    local = [rat(v) for v in inputs]
    offset = rat(p)-sum(m*v for m, v in zip(counts, local))/L
    local = [v+offset for v in local]
    assert all(0 < v < 1 for v in local)
    full = np.array([float(local[min(i, L-i)]) for i in range(L)])
    y = proposal(model, p, full, n, L, h, drive)
    potential, chi, gap = [exact_vec(v) for v in y.reshape(3, k)]
    assert min(gap) > r
    J, dJ = rat(model.J), rat(model.dJ)
    tip = _tip(nt, str(model.J), ctx.prec, sigma_mv)
    alpha = [3*J*(1+drive*dJ*u)/(2*(1+v)**2) for u, v in zip(x, local)]
    assert min(alpha) > 0
    z = [2*v/(1+v) for v in local]
    def field(values):
        return combine(basis, counts, values)
    Z, S = field(z), field([v.sqrt() for v in z])
    differential = None
    sheets = []
    forms = [None, None]
    if form_factors:
        from form_bound import Forms
        forms = [Forms(basis) for _ in range(2)]
    if sigma_mv is not None:
        from differential_bound import Differential
        differential = Differential(tip.normal, basis, S)
        biases = range(150, 351, 25) if spectroscopy else (350,)
        sheets = [{v:Differential(tip.normal, basis, S) for v in biases} for _ in range(2)]
    onsite = constants()[1][-1]
    B = field([drive*v*u for v, u in zip(z, x)])
    V = field([v+drive*onsite*u for v, u in zip(potential, x)])
    C = field([-4*a*c for a, c in zip(alpha, chi)])
    G = field(gap)
    beta = 1/(2*rat('8.617333262e-5')*rat('2.1'))
    variation = r*(2*L*((1+4*mmax(alpha))**2+1)).sqrt()
    residual = Mat(3*k, 1)
    jac = Mat(3*k, 3*k)
    current = Mat(k, 1)
    components = [Mat(k, 1), Mat(k, 1)]
    pole = R(10)
    worst = R(0)
    error = R(0)
    lip = R(0)
    blocks = 2*n*n//L
    for index, (e, de, hform, fform) in enumerate(mesh(n, L)):
        sheet = index//(blocks//2)
        detector = sheets[sheet] if sheets else None
        normal = average(Z, e)+average(B, de)+V+average(C, hform)
        H = block_matrix(normal, average(G, fform))
        val, diff, j, bound, rho, floor = evaluate_block(H, basis, hform, fform, S,
                                                     tip, beta, variation, detector, forms[sheet])
        residual += val
        jac += diff
        current += j
        components[sheet] += j
        error += rho*bound
        lip += bound
        pole = min(pole, floor.lower())
        worst = max(worst, rho.upper())

    # All test and perturbation directions have Frobenius norm <= sqrt(2).
    val_err = R(2).sqrt()*beta**2*worst**2
    jac_err = 4*beta**2*(worst+variation)
    rows = diagonal([R(1)/2]*(2*k)+[-2*a for a in alpha])
    cols = diagonal(counts+[-4*a*m for a, m in zip(alpha, counts)]+counts)
    F = Mat(3*k, 1, [-v for v in local]+chi+gap) + rows*(
        residual/blocks + Mat(3*k, 1, [err(val_err)]*(3*k)))
    D = diagonal([0]*k+[1]*(2*k)) + rows*(
        jac/blocks + Mat(3*k, 3*k, [err(jac_err)]*(3*k)**2))*cols
    inv = mat(np.linalg.inv(midpoint(D)))
    step = sup(inv*F)
    norm = sup(eye(3*k)-inv*D)
    if not (norm < 1 and step+r*norm < r):
        raise ArithmeticError(('contraction failed', step, norm, r))
    # A posteriori distance to the fixed point. Each current test has
    # Frobenius norm at most ||S||_2^2 = max(z).
    distance = step/(1-norm)
    error = mmax(z)*(error + lip*variation*distance/r)
    currents = [v+err(error/blocks) for v in (current/blocks).entries()]
    gaps = [v+err(distance) for v in gap]
    values = observables(counts, x, local, gaps, currents)
    result = dict(model=model.name, J=str(model.J), dJ=str(model.dJ), p=str(p), mode=mode,
                n=n, L=L, h=h, blocks=blocks, precision=ctx.prec, charges_before_centering=inputs,
                tip=tip.stats, center=y.tolist(), radius=radius, step=interval(step)[1],
                norm=interval(norm)[1], distance=interval(distance)[1], min_abs_pole=interval(pole)[0],
                max_frame_residual=interval(worst)[1], currents=list(map(interval, currents)),
                **{key: interval(v) for key, v in values.items()})


    if differential is not None:
        perturbation = mmax(z)*(worst+variation*distance/r)
        result['sheets'] = []
        for name, sweep, component in zip(('+', '-'), sheets, components):
            detector = sweep[350]
            assert detector.blocks*2 == blocks
            differential.blocks += detector.blocks
            differential.total += detector.total
            differential.inverse_gap += detector.inverse_gap
            mass, direct, filtered = detector.measures(perturbation)
            # Each term includes its share of the full Brillouin-zone
            # normalization. The summed current error also bounds either
            # sheet because the per-block remainder bounds are nonnegative.
            result['sheets'].append(dict(sheet=name,
                currents=[interval(v+err(error/blocks)) for v in (component/blocks).entries()],
                mass=[interval(m/2) for m in mass],
                direct=[interval(g/2) for g in direct],
                filtered=[interval(g/2) for g in filtered]))
            if form_factors:
                collector = forms[len(result['sheets'])-1]
                result['sheets'][-1]['forms'] = collector.result(
                    blocks, err(error/blocks), detector.errors(perturbation)[1]/2)
            if spectroscopy:
                spectrum = {}
                for bias, sensor in sweep.items():
                    if bias == 350:
                        continue
                    assert sensor.blocks*2 == blocks
                    _, direct, filtered = sensor.measures(perturbation)
                    spectrum[str(bias)] = dict(direct=[interval(g/2) for g in direct],
                                               filtered=[interval(g/2) for g in filtered])
                result['sheets'][-1]['spectrum'] = spectrum
        result['differential'] = differential.result(perturbation, x, counts, local, currents)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=MODELS, default='cas2Jpt')
    parser.add_argument('--mode', choices=['archive', 'fixed', 'replay', 'band'], default='archive')
    parser.add_argument('--p', type=float, nargs='+', choices=P, default=[.17])
    parser.add_argument('--n', type=int, default=20)
    parser.add_argument('--nt', type=int, default=40)
    parser.add_argument('--period', type=int, choices=[10, 19], default=10)
    parser.add_argument('--sigma-mv', type=int, help='also bound Gaussian dI/dV at +350 mV')
    parser.add_argument('--spectroscopy', action='store_true', help='resolve 150 to 350 mV by sheet')
    parser.add_argument('--form-factors', action='store_true', help='resolve finite-range hopping forms')
    args = parser.parse_args()
    if args.spectroscopy and args.form_factors:
        parser.error('use separate output files for each probe')
    model = drive_by_name(args.model)
    L, h = (10, 1) if args.period == 10 else (19, 2)
    for p in args.p:
        result = certify(model, p, args.n, args.nt, args.mode, L, h, sigma_mv=args.sigma_mv,
                         spectroscopy=args.spectroscopy, form_factors=args.form_factors)
        tag = f'{model.name}_{args.mode}_{round(100*p)}_{args.n}_{args.nt}'
        if L != 10:
            tag += f'_{L}_{h}'
        if args.sigma_mv is not None:
            tag += f'_d{args.sigma_mv}'
        prefix = 'spectrum' if args.spectroscopy else 'forms' if args.form_factors else 'bound'
        path = OUT/f'{prefix}_{tag}.json'
        save_json(path, result)
        print(path.name, 'A', result['A'], 'A_pair', result['A_pair'], flush=True)


if __name__ == '__main__':
    main()
