"""Diagnostics of the +350 mV assumption from O'Mahony et al., Figs. 3 and S8.

The tungsten spectra constrain a *shape*. The registered S8 map constrains a
conductance divided by feedback current, subject to the S18 affine transfer.
No Josephson map or reference contrast enters either reconstruction.
"""
if __name__ == '__main__':
    from bridge_limits import cap_memory
    cap_memory()

import hashlib
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from bridge_limits import share_memory
from conductance import BIAS, feedback_profiles, fields, spread, imbalance
from coherent import allowed
from maps import image_data, project
from response_model import drive_by_name, save, tip
from shape_transfer import shape

SOURCE = '38089807ab7038ee288650e88318c00ce019356a0867cc728617a627c2d9cd01'
TOPS = (.35, .45, .55, .65, .70)


def vector_spectra(svg):
    """Phase 0 and pi marker coordinates from Fig. 3b. Same grid as digitize.py."""
    text = svg.read_text()
    coords = []
    for color in ('0%, 14.90', '91.764'):
        pattern = r'fill="rgb\(' + color + r'[^>]*?d="M [0-9.]+ ([0-9.]+) C (?:[0-9.]+ ){4}([0-9.]+)'
        xy = [(float(x), float(y)) for y, x in re.findall(pattern, text)
              if 120 < float(x) < 300 and 320 < float(y) < 510]
        grid = [(x, y) for x, y in xy if abs((x-200.06)/2.22135-round((x-200.06)/2.22135)) < .02]
        x, y = np.array(grid).T
        np.testing.assert_allclose(x, 200.06+2.22135*np.arange(-32, 41), atol=.012, rtol=0)
        coords.append(y[32:])
    return np.array(coords)


def two_phases(svg):
    """Use both log conventions without relying on absolute calibration."""
    y = vector_spectra(svg)
    rows = []
    for base in (np.e, 10.):
        g = base**((475-y)/50.7936)
        for top in TOPS:
            mass = np.trapezoid(g[:, :round(top/.05)+1], dx=.05, axis=1)
            for v in (.30, .35, .40):
                differential = g[:, round(v/.05)]
                shape_ratio = differential/mass
                def contrast(z):
                    return (z[1]-z[0])/sum(z)
                rows.append(dict(base=base, top=top, bias=v, area=contrast(mass),
                                 differential=contrast(differential), shape=contrast(shape_ratio)))
    return rows


def integrate(E, spectra, top):
    """Integral of the piecewise linear spectrum from zero to an exact endpoint."""
    k = np.searchsorted(E, top)
    if not (0 < k < len(E)):
        raise ValueError('integration endpoint out of range')
    last = E[k-1]
    y = spectra[:, k-1] + (top-last)/(E[k]-last)*(spectra[:, k]-spectra[:, k-1])
    return np.trapezoid(spectra[:, :k], E[:k], axis=1)+(top-last)*(spectra[:, k-1]+y)/2


def trial_currents(E, sample, occupied, step, v):
    """Fold W-tip sample shape with the indicated occupied tip weights."""
    k = round(v/step)
    assert abs(v-k*step) < 1e-12
    energy = v-step*np.arange(k+1)
    values = np.stack([np.interp(energy, E, row) for row in sample])
    weights = occupied[:k+1].copy()
    weights[[0, -1]] *= .5
    return values @ weights


def line_shapes(root, models):
    """W-tip Fig. 3c. Trial tip substitution only, no adjustment of the phase."""
    g, t, V = shape(root)
    mid = len(V)//2
    E, sample = V[mid:], g[:, mid:]
    step = .00025
    grid = step*np.arange(round(.41/step)+1)
    trials = {'W': np.ones_like(grid)*step,
              'WW': np.interp(grid, E, g[:, mid::-1].mean(0))*step}
    for model in models:
        T = tip(model.J, .17, step)
        trials[model.name] = T.even[0, 0, T.M-np.arange(len(grid))]
    rows = []
    for w in (.025, .05):
        for name, weights in trials.items():
            I = [trial_currents(E, sample, weights, step, BIAS+s) for s in (-w, w)]
            G = (I[1]-I[0])/(2*w)
            if min(G) <= 0:
                raise ArithmeticError('nonpositive trial derivative')
            for top in TOPS:
                mass = integrate(E, sample, top)
                ratio = G/mass
                for cycles in (7., 7.1):
                    ph = 2*np.pi*cycles*(t-.525)+np.pi
                    X = np.column_stack([np.ones_like(ph), -np.cos(ph), np.sin(ph),
                                         t-.5, np.cos(2*ph), np.sin(2*ph)])
                    b = np.linalg.lstsq(X, ratio, rcond=None)[0]
                    rows.append(dict(tip=name, half_window=w, top=top, cycles=cycles,
                                     in_phase=b[1]/b[0], quadrature=b[2]/b[0],
                                     amplitude=np.hypot(b[1], b[2])/b[0], spread=spread(ratio)))
    return rows


def tile_coefficients(X, Y, x, y, trim, count=4000):
    """Spatial sensitivity within one field. Return full field first."""
    k = 2 if trim else 3
    tile = np.floor(x*k).astype(int)+k*np.floor(y*k).astype(int)
    xx = np.stack([X[tile==i].T@X[tile==i] for i in range(k*k)])
    xy = np.stack([X[tile==i].T@Y[tile==i] for i in range(k*k)])
    rng = np.random.default_rng(8905)
    copies = rng.multinomial(k*k, [1/(k*k)]*(k*k), size=count)
    copies = np.vstack([np.ones(k*k), copies])
    return np.linalg.solve(np.einsum('bk,kij->bij', copies, xx),
                           np.einsum('bk,kij->bij', copies, xy))


def registered(root, models):
    """Use R_N alone from S8. The unknown feedback current must be supplied."""
    rows = []
    for width, trim, phase, u, v, X, Y in image_data(root):
        # Weights of the signed structural coefficient, including all
        # nuisance regressors and the actual field mask.
        influence = np.linalg.pinv(X)[3]
        R = Y[:, 1]
        assert np.all(R > 0)
        for model in models:
            x, local, gap, j = fields(model, .17)
            for name, feed in feedback_profiles(model, x, local, gap).items():
                # S19 reports the low-setpoint equivalent inverse conductance.
                # I15 and p are interpolated separately to the observed phases.
                f, charge, pair = [project(a, phase) for a in (feed, local, j)]
                assert min(f) > 0 and min(charge) > 0
                ratio = f/(R*charge)
                proxy = (pair*R/f)**2
                base = (pair/charge)**2
                b = tile_coefficients(X, np.column_stack([ratio, proxy, base, 1/R]), u, v, trim)
                modes = b[:, 3:5]/b[:, :1]
                delta, A, A0, measured = modes[0, 0]
                sine = modes[0, 1, 0]
                limit = allowed(influence, base)
                signed = imbalance(influence, base, ratio)
                assert b[0, 0, 1] > 0 and (signed < limit) == (A > 0)
                # Only the coherent, fitted first harmonic is reconstructed here.
                # Refit the nonlinear proxy directly as a separate diagnostic.
                sf = np.hypot(modes[:, 0, 0], modes[:, 1, 0])
                def sensitivity(vals):
                    return np.quantile(vals[1:], [.025, .975])
                lo, hi = sensitivity(modes[:, 0, 0])
                alo, ahi = sensitivity(modes[:, 0, 1])
                slo, shi = sensitivity(sf)
                rows.append(dict(model=model.name, feedback=name, width=width, trim=trim,
                                 measured=measured, critical=limit, imbalance=signed,
                                 signed_margin=limit-signed, in_phase=delta, quadrature=sine,
                                 amplitude=sf[0], in_phase_low=lo, in_phase_high=hi,
                                 amplitude_low=slo, amplitude_high=shi, A_sum=A0,
                                 A_map=A, A_map_low=alo, A_map_high=ahi))
    return rows


def run(pdf):
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != SOURCE:
        raise ValueError('expected the registered arXiv PDF')
    models = [drive_by_name(name) for name in ('cas2Jpt', 'natural3')]
    with TemporaryDirectory() as folder:
        root = Path(folder)
        with share_memory(1):
            for page, label in [('14','edge'), ('16','refmap'), ('48','s8')]:
                subprocess.run(['pdfimages', '-f', page, '-l', page, '-png', pdf, root/label],
                               check=True)
            svg = root/'markers.svg'
            subprocess.run(['pdftocairo', '-f', '14', '-l', '14', '-svg', pdf, svg], check=True)
        save('shape_markers.csv', two_phases(svg))
        save('shape_line.csv', line_shapes(root, models))
        save('conductance_map.csv', registered(root, models))


if __name__ == '__main__':
    run(Path(sys.argv[1]))
