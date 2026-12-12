"""Resolution and mesh dependence of the sum-rule test at +350 mV.

Normalize the *entire* empty spectral measure to p at every site before
taking any derivatives. Keep the pair numerator fixed across the tests.
"""
if __name__ == '__main__':
    from bridge_limits import cap_memory
    cap_memory()

import numpy as np

from coherent import current, pair_kernel
from conductance import BIAS, compare, window_slope
from response_model import calculate, drive_by_name, tip, save


def gaussian(energy, bias, sigma):
    w = np.exp(-.5*((energy-bias)/sigma)**2)
    return w/w.sum()


def slopes(energy, I, sample, step, sigma, width):
    """Gaussian in bias, optionally followed by a box average of the derivative."""
    if width:
        if not sigma:
            left, right = (round((BIAS+s)/step) for s in (-width, width))
            flat = np.trapezoid(sample[:, left:right+1], axis=1)/(2*width)
            return flat, window_slope(I, step, width)
        wl, wr = [gaussian(energy, BIAS+s, sigma) for s in (-width, width)]
        weight = (wr-wl)/(2*width)
        # Trapezoid the flat-tip DOS's primitive before smoothing.
        flat = np.cumsum(sample, axis=1)-.5*sample
        return flat@weight, I@weight
    w = gaussian(energy, BIAS, sigma)
    # Differentiate the normalized discrete Gaussian, including its denominator.
    return sample@(w/step), I@(w*(energy-w@energy)/sigma**2)


def study(model, p, n, nt, L, h, step):
    _, H = calculate(model, p, n, L, h, step=step)
    T = tip(model.J, .17, step, nt)
    j = pair_kernel(H, T)[0]
    x = H.phase_coordinate
    sample = H.even[0, :, H.M:]
    mass = sample.sum(axis=1)-.5*sample[:, 0]
    correction = H.local/mass
    I = current(H, T, .75)[:2]
    E = np.arange(I.shape[-1])*step
    rows = []
    for sigma in (0., .005, .01, .02, .03, .04):
        for width in ([.05] if sigma == 0. else [.05, 0.]):
            flat, (direct, filtered) = slopes(E, I, sample[:, :len(E)], step, sigma, width)
            # Only the direct unfiltered channel obeys the local empty sum.
            for label, G in [('flat', flat*correction), ('direct', direct*correction),
                             ('equal', (direct*correction+filtered)/2)]:
                rows.append(dict(model=model.name, p=p, n=n, nt=nt, L=L, h=h, step=step,
                                 bias=BIAS, sigma=sigma, half_window=width, channel=label,
                                 max_mass_correction=np.max(abs(correction-1)),
                                 **compare(x, H.local, j, G)))
    return rows


def run():
    rows = []
    # Mesh, spectral binning, tip mesh and modulation wavelength are varied
    # separately. No row is chosen on the basis of its sign or amplitude.
    for name in ('cas2Jpt', 'natural3'):
        model = drive_by_name(name)
        for n, nt, L, h, step in [(160, 640, 10, 1, .00025), (160, 640, 10, 1, .000125),
                                  (240, 640, 10, 1, .000125), (320, 640, 10, 1, .000125),
                                  (320, 960, 10, 1, .000125), (152, 640, 19, 2, .000125)]:
            for p in (.12, .17, .21):
                data = study(model, p, n, nt, L, h, step)
                rows.extend(data)
                print(name, n, nt, p, step, [round(float(a.get('A', np.nan)), 5)
                      for a in data if a['channel']=='direct' and a['half_window']==0], flush=True)
    save('resolution.csv', rows)


if __name__ == '__main__':
    run()
