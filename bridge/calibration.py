"""Sensitivity to the S18 affine calibration with the frozen spectral contacts.

The transfer uses the ratio of two fitted curvatures. A site-dependent
scalar gain on the high-setpoint trace cancels exactly. Retain the low gain
for the resistance, then divide it out for the test of G proportional to p.
"""
if __name__ == '__main__':
    from bridge_limits import cap_memory
    cap_memory()

import numpy as np
from scipy.ndimage import gaussian_filter1d

from coherent import pair_kernel
from conductance import compare, spread
from response_model import P, calculate, drive_by_name, save, tip
from trace_only import contacts, evaluate


def coefficients(axis, g, window):
    mask = (abs(axis) <= window+1e-10) & (abs(axis) >= .001-1e-10)
    design = np.column_stack(((axis[mask]/.015)**2, np.ones(mask.sum())))
    if np.linalg.matrix_rank(design) != 2:
        raise ValueError('need two or more distinct absolute biases')
    return np.linalg.lstsq(design, g[:, mask].T, rcond=None)[0]


def transfer(axis, low, high, window, smooth=0.):
    """Use a smoothed overlap fit and retain the original high-bias endpoint."""
    if smooth:
        high_fit = gaussian_filter1d(high, smooth/(axis[1]-axis[0]), axis=-1)
    else:
        high_fit = high
    a, b = coefficients(axis, low, .015)
    c, d = coefficients(axis, high_fit, window)
    if not np.all(np.isfinite(c)) or np.any(c == 0):
        raise ArithmeticError('undefined curvature ratio')
    alpha = a/c
    offset = b-alpha*d
    return alpha, offset, alpha*high[:, -1]+offset


def study(model, contact, p, local, pair):
    # G already has the low-setpoint gain. Using it for both inputs sets
    # the unknown high/low gain ratio to one without changing the transfer.
    stats, data = evaluate(model, contact, p, window=None, details=True)
    g, v, gain, j = (data[k] for k in ('G', 'axis', 'feed', 'J'))
    if np.any(gain <= 0):
        raise ArithmeticError('invalid feedback gain')
    x = data['x']
    nominal = compare(x, local, j, g[:, -1]/gain)
    if nominal['positive']:
        np.testing.assert_allclose(nominal['A'], stats['A'], atol=1e-12, rtol=0)
    rows = []
    for smooth in (0., .002, .005):
        for window in (.015, .020, .025, .030, .035):
            factor, offset, high = transfer(v, g, g, window, smooth)
            if window == .015 and not smooth:
                np.testing.assert_allclose(high, g[:, -1], rtol=1e-13)
            row = {k: stats[k] for k in ('model', 'p', 'n', 'step', 'cut', 'gamma', 'seed',
                                          'A_pair', 'raw')}
            row.update(window=window, smooth=smooth, min_factor=min(factor),
                       max_factor=max(factor), min_G350_nS=min(high),
                       original_A=nominal.get('A'), original_R_Mohm=stats['R'],
                       test_error_17=stats['test'] if p == .17 else None)
            # The multiplicative transfer must preserve the orientation
            # and the endpoint must be positive at every phase.
            valid = min(factor) > 0 and min(high) > 0
            row['valid'] = int(valid)
            if valid:
                row.update(compare(x, local, j, high/gain))
                # Isolate the denominator as a separate control. These
                # columns use the original unattenuated pair kernel.
                fixed = compare(x, local, pair, high/gain)
                for k in ('A', 'A_sum', 'imbalance', 'critical', 'guaranteed'):
                    row['fixed_'+k] = fixed[k]
                if nominal['positive']:
                    row['transfer_spread'] = spread(high/g[:, -1])
                row.update(R_Mohm=np.mean(1000/high), max_abs_beta_fraction=max(abs(offset/high)))
            rows.append(row)
    return rows


def run():
    model = drive_by_name('cas2Jpt')
    selected = [r for r in contacts(model) if r['selected']]
    rows = []
    for p in P:
        _, H = calculate(model, p, n=160, step=.00025)
        pair = pair_kernel(H, tip(model.J, .17, .00025))[0]
        for contact in selected:
            rows.extend(study(model, contact, p, H.local, pair))
        print(p, len(selected), 'contacts', flush=True)
    save('calibration.csv', rows)


if __name__ == '__main__':
    run()
