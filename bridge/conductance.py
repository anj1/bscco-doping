"""Check the empty-weight approximation against +350 mV *differential* conductance."""
if __name__ == '__main__':
    from bridge_limits import cap_memory
    cap_memory()

import argparse

import numpy as np
from scipy.optimize import brentq

from alternative import external, nodal
from coherent import current, harmonic, pair_kernel
from response_model import P, MODELS, OUT, calculate, drive_by_name, save, tip
from coherent import allowed, masses

BIAS = .35
WINDOWS = (.05, .025, .01, .005)


def spread(ratio):
    """Minimize max |r_i/c - 1| over one positive common scale c."""
    if not np.all(np.isfinite(ratio)) or np.min(ratio) <= 0:
        raise ValueError('a conductance ratio must be positive and finite')
    lo, hi = np.min(ratio), np.max(ratio)
    return (hi-lo)/(hi+lo)


def smooth_threshold(x, proxy):
    """Root for a pure first harmonic in the conductance error."""
    def numerator(a):
        return x @ (proxy/(1+a*x)**2)
    return brentq(numerator, -.999, .999, xtol=1e-14)


def imbalance(x, proxy, ratio):
    """Actual conductance error that affects the sign, after a common scale.

    Average the inverse-square ratios separately with positive and negative
    moment weights. The equivalent two gains completely determine the sign.
    """
    if not np.all(np.isfinite(ratio)) or np.min(ratio) <= 0:
        raise ValueError('need positive finite gains')
    def gain(weights):
        if not weights.sum() > 0:
            raise ValueError('both signs of the moment are required')
        return np.sqrt(weights.sum()/(weights @ (1/ratio**2)))
    plus = gain(np.maximum(x*proxy, 0))
    minus = gain(np.maximum(-x*proxy, 0))
    return (plus-minus)/(plus+minus)


def compare(x, local, j, G):
    """Report sign insurance and the actual signed result separately."""
    proxy = (j/local)**2
    bound = allowed(x, proxy)
    row = dict(A_sum=harmonic(x, proxy), critical=bound, cosine=smooth_threshold(x, proxy),
               min_G=np.min(G), positive=int(np.all(G > 0)))
    if row['positive']:
        r = G/local
        signal = (j/G)**2
        eps = spread(r)
        signed = imbalance(x, proxy, r)
        assert abs(signed) <= eps+1e-13
        assert abs(bound-signed) < 1e-13 or (bound > signed) == (x @ signal > 0)
        row.update(error=eps, margin=bound-eps, imbalance=signed, signed_margin=bound-signed,
                   harmonic_error=harmonic(x, r),
                   A=harmonic(x, signal), guaranteed=int(bound > eps),
                   residual_critical=allowed(x, signal))
        if bound > eps:
            assert row['A'] > 0
    return row


def fields(model, p):
    """Recorded ten-site profiles, independent of the contact measurement."""
    path = OUT/f'sites_{model.name}.csv'
    a = np.genfromtxt(path, delimiter=',', names=True, dtype=None, encoding='utf8')
    a = a[(a['p'] == p) & (a['mode'] == 'archive') & (a['n'] == 160) & (a['L'] == 10)]
    np.testing.assert_array_equal(a['site'], np.arange(10))
    return a['x'], a['charge'], a['gap'], a['J_pair']


def feedback_profiles(model, x, local, gap):
    node = np.array([nodal(v, g, model.J*(1+model.dJ*u), u)
                     for v, g, u in zip(local, gap, x)])
    return {'local': local/gap, 'velocity': node}


def window_slope(I, step, width):
    k, b = round(BIAS/step), round(width/step)
    if b < 1 or abs(width-b*step)>1e-12 or abs(BIAS-k*step)>1e-12:
        raise ValueError('bias and window must lie on grid')
    return (I[..., k+b]-I[..., k-b])/(2*width)


def audit(model, p, n=160, step=.00025):
    _, H = calculate(model, p, n=n, step=step)
    T = tip(model.J, .17, step)
    x, local = H.phase_coordinate, H.local
    j = pair_kernel(H, T)[0]
    shared = dict(model=model.name, p=p, n=n, step=step)
    rows = []

    def record(source, width, G, feed=None, **extra):
        data = compare(x, local, j, G)
        if feed is not None:
            data['min_feed'] = min(feed)
            if data['positive'] and min(feed)>0:
                data['R_Mohm'] = 10000*np.mean(feed/G)
        rows.append(dict(**shared, source=source, half_window=width, **data, **extra))

    # This checks the full addition sum and the mass that is actually covered.
    integral, total = masses(H, BIAS, p)
    record('area_to_350', 0., integral, coverage=np.mean(integral/total),
           sum_error=max(abs(total-local)))

    # Flat tip, then the uniform superconducting tip. Use identical positive
    # bias and identical numerator in every case. Half weight at both bin edges.
    E = H.energy[H.M:]
    spectrum = H.even[0, :, H.M:]
    I = current(H, T, BIAS+max(WINDOWS))
    for w in WINDOWS:
        a, b = [round((BIAS+u)/step) for u in (-w, w)]
        assert abs(E[a]-BIAS+w)<1e-12 and abs(E[b]-BIAS-w)<1e-12
        G = np.trapezoid(spectrum[:, a:b+1], axis=1)/(2*w)
        record('band_flat', w, G)
        grad = window_slope(I, step, w)
        for label, u in [('direct', 0.), ('equal', .5), ('filtered', 1.)]:
            weights = np.array([1-u, u])
            record('band_'+label, w, weights @ grad[:2], weights @ I[:2, :, round(.015/step)])

    # Entirely separate Cu and O spectra, including the other electrode.
    for component in ('Cu', 'O', 'both'):
        for meta, G, feed in external(p, 10, 1, component, False, step):
            if meta['bias'] == BIAS:
                record('archive_'+component, meta['window'], G, feed)
    return rows


def run(models, n, step):
    for name in models:
        model = drive_by_name(name)
        rows = []
        for p in P:
            new = audit(model, p, n, step)
            rows.extend(new)
            print(name, p, [(r['source'], round(float(r.get('error', np.nan)), 4),
                             round(float(r.get('A', np.nan)), 4))
                            for r in new if r['half_window'] == .05], flush=True)
        save(f'conductance_{name}_{n}_{round(step*1e6)}.csv', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=['cas2Jpt', 'natural3'])
    parser.add_argument('--n', type=int, default=160)
    parser.add_argument('--step', type=float, default=.00025)
    args = parser.parse_args()
    run(args.models, args.n, args.step)
