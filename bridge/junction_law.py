"""Two paths into a bilayer, with a common microscopic hopping operator.

The incoming normal wave and the d-filtered wave can land on different
layers. Keep their signed products in the Josephson calculation. No
experimental Josephson contrast is read. See Junction.md for conventions.
"""
if __name__ == '__main__':
    from bridge_limits import cap_memory
    cap_memory()

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import json
from math import prod

from flint import arb_poly
from nonlinear_bound import fields
from proofmath import R, rat, real, ctx, clip_bounds, err, Tip
from sign_audit import read_ball
from response_model import OUT, P, save
from bridge_output import save_json


def bounds(v):
    return list(clip_bounds(v))


def homogeneous(values, weights, x):
    total = sum(m*q for m, q in zip(weights, values))
    assert total > 0
    return 2*sum(m*t*q for m, t, q in zip(weights, x, values))/total


@dataclass
class Junction:
    record: dict

    def __post_init__(self):
        rec = self.record
        self.counts, cos, _ = fields(rec['L'])
        self.x = [-cos[(i*rec['h']) % rec['L']] for i in range(len(self.counts))]
        assert [s['sheet'] for s in rec['sheets']] == ['+', '-']
        def terms(name):
            return [[read_ball(v) for v in s[name]] for s in rec['sheets']]
        self.D, self.F, self.J = (terms(k) for k in ('direct', 'filtered', 'currents'))
        self.sigma = rat(rec['differential']['sigma_mv'])/1000
        pair = list(map(read_ball, rec['currents']))
        data = rec['differential']
        local = list(map(rat, rec['charges_before_centering']))
        shift = rat(rec['p'])-sum(m*v for m, v in zip(self.counts,local))/sum(self.counts)
        for i in range(len(self.x)):
            assert pair[i].overlaps(self.J[0][i]+self.J[1][i])
            mass = read_ball(data['mass'][i])
            assert mass.overlaps(sum(s[i] for s in terms('mass')))
            assert read_ball(data['direct']['G'][i]).overlaps(
                (local[i]+shift)*(self.D[0][i]+self.D[1][i])/mass)
            assert read_ball(data['filtered']['G'][i]).overlaps(self.F[0][i]+self.F[1][i])

    def channels(self, a, b):
        """The same real sheet amplitudes in both probes, with a common tip."""
        j, g = [], []
        for i in range(len(self.x)):
            j.append(sum(a[k]*b[k]*self.J[k][i] for k in (0, 1)))
            g.append(sum(a[k]**2*self.D[k][i]+b[k]**2*self.F[k][i] for k in (0, 1)))
        return j, g

    def response(self, a, b):
        j, g = self.channels(a,b)
        if not all(v > 0 for v in g):
            raise ArithmeticError('nonpositive conductance')
        return j, g

    def amplitude(self, j, g):
        return homogeneous([(v/z)**2 for v, z in zip(j, g)], self.counts, self.x)

    def box(self, depth, b_min, b_max):
        """All contacts a=(1+d,1-d), b=c(1+f,1-f).

        Both |d| and |f| are at most depth. Cover the entire interval of
        c**2 by a third positive polynomial variable. Bound the harmonic by
        ratios of coefficients after clearing the common denominators.
        """
        assert 0 <= depth < 1 and 0 < b_min <= b_max
        N = len(self.x)
        # Kronecker encoding. The degrees are at most 4(N-1)+2 in the
        # first two variables and 2(N-1) in the last variable.
        stride = 4*(N-1)+3
        if stride > 40:
            raise ValueError('too many sites for the three-variable bound')
        def variable(n):
            u = arb_poly([])
            u[n] = 1
            return u
        r, s, t = map(variable, (1, stride, stride*stride))
        def linear(z, sign):
            return (1-sign*depth)+z*(1+sign*depth)
        a = [linear(r, sign) for sign in (1, -1)]
        b = [linear(s, sign) for sign in (1, -1)]
        direct = [(v*(1+s))**2*(1+t) for v in a]
        filtered = [(v*(1+r))**2*(b_min**2+t*b_max**2) for v in b]
        currents, detectors = [], []
        lower_j, lower_g = R(1), R(1)
        for i in range(N):
            current = sum((a[k]*b[k]*self.J[k][i] for k in (0,1)), arb_poly([]))
            detector = sum((direct[k]*self.D[k][i]+filtered[k]*self.F[k][i]
                            for k in (0,1)), arb_poly([]))
            # Compare each coefficient to that of the omitted denominator.
            for p in (0, 1):
                for q in (0, 1):
                    lower_j = min(lower_j, (current[p+q*stride]*b_min).lower())
            for p in (0, 1, 2):
                for q in (0, 1, 2):
                    for l in (0, 1):
                        v = detector[p+q*stride+l*stride**2]
                        lower_g = min(lower_g, (v/((1+(p==1))*(1+(q==1)))).lower())
            currents.append(current**2)
            detectors.append(detector**2)
        if not (lower_j > 0 and lower_g > 0):
            raise ArithmeticError('conductance or current may vanish inside this box')
        top, bottom = arb_poly([]), arb_poly([])
        for i in range(N):
            w = currents[i]*self.counts[i]*prod(detectors[:i]+detectors[i+1:])
            top += w*(2*self.x[i])
            bottom += w
        size = stride*stride*(2*(N-1)+1)
        assert len(bottom) == size and all(bottom[i] > 0 for i in range(size))
        ratios = [top[i]/bottom[i] for i in range(size)]
        low = min(v.lower() for v in ratios)
        high = max(v.upper() for v in ratios)
        return low.union(high), lower_j, lower_g, size


@lru_cache(maxsize=4)
def tip_bounds(n, J, radius, precision):
    """Verify the tip gap and inverse first moment independently of the sample."""
    assert precision == ctx.prec
    t = Tip(n, rat(J), radius)
    inv = sum(1/real(e) for e in t.grid[:, 0])/len(t.grid)
    return t.stats, t.minimum, inv.upper()


def electrode_bounds(cell):
    rec = cell.record
    tip = rec['tip']
    info, floor, moment = tip_bounds(tip['n'], rec['J'], tip['radius'], ctx.prec)
    assert all(info[k] == tip[k] for k in ('chi', 'mu', 'gap'))
    return min(real(rec['min_abs_pole']), floor), moment


def weak_errors(cell, norm, coupling, theta):
    """Absolute remainders for the finite Hamiltonian and pulse in Junction.md.

    norm bounds the sum of the two channel norms before summing over spin.
    Energies are in eV. coupling is an upper bound, including feedback.
    """
    gap, moment = electrode_bounds(cell)
    sigma = cell.sigma
    assert gap > 0 and theta > 0 and coupling > 0 and sigma > 0 and norm > 0
    B = 2*norm
    t = coupling*B/gap
    assert t < rat('.2')
    # The even-parity Schur complement relative to the isolated vacuum.
    c2 = 2*norm**2*moment
    shift = coupling**2*c2/(1-t)
    u = t+shift/gap
    assert u < 1
    remainder = c2*(shift/gap+u**2/(1-u))
    # Gaussian voltage pulse. The sign-averaged charge has an even expansion.
    duration = R.pi().sqrt()/sigma
    q = 2*coupling*duration*B
    assert 2*q < rat('.5')
    delta = (4*duration*B)**4*coupling**2/(2*duration**2*(2*R.pi()).sqrt()*sigma**2*R.pi().sqrt())
    # Negative transfer at positive drive, omitted in the tabulated kernel.
    y = rat('.35')/sigma
    assert y > 1
    delta += B**2*y*(-y**2/2).exp()/(sigma**2*(2*R.pi()).sqrt())
    # Uniform bound on the phase-dependent energy, in thermal units.
    thermal = 2*shift/theta
    assert thermal < 1
    return dict(gap=gap, moment=moment, c2=c2, t=t, shift=shift, q=q,
                energy_error=remainder, G_error=delta, phase=thermal)


def relative_amplitude_error(errors, lower_j, lower_g):
    """Bound the relative error of sqrt(P), including exact phase diffusion."""
    ej = errors['energy_error']/(R(2).sqrt()*lower_j)
    eg = errors['G_error']/lower_g
    if not (0 <= ej < 1 and 0 <= eg < 1):
        raise ArithmeticError('weak-coupling bound insufficient')
    high = (1+ej)*errors['phase'].cosh().sqrt()/(1-eg)
    low = (1-ej)/(1+eg)
    e = max((high-1).upper(), (1-low).upper())
    assert 0 <= e < 1
    # |2E_new x - 2E_old x| <= 4e/(1+e^2) also follows by TV.
    # Use the elementary centered estimate with mean absolute deviation <= 1.
    return e, 4*e/(1-e)**2


def report(cell, coupling):
    """One symmetric normal data set, two signs of the odd sheet coefficient."""
    a = [R(1), R(1)]
    b0, b1 = R(1)/4, R(3)/8
    j, g = cell.response(a, [b0, b1])
    k, g2 = cell.response(a, [b0, -b1])
    assert all(v.overlaps(w) for v,w in zip(g,g2))
    reference = cell.amplitude(j, g)
    alternate = cell.amplitude(k, g)
    pair_floor = min(abs(x).lower() for x in j+k)
    G_floor = min(v.lower() for v in g)
    theta = rat('8.617333262e-5')*rat('2.1')
    errors = weak_errors(cell, 1+b1, coupling, theta)
    relative, error = relative_amplitude_error(errors, pair_floor, G_floor)
    data = dict(model=cell.record['model'], p=cell.record['p'],
                coupling=str(float(coupling)), theta=bounds(theta),
                G=list(map(bounds,g)), same=list(map(bounds,j)), exchanged=list(map(bounds,k)),
                A_same=bounds(reference), A_exchanged=bounds(alternate),
                weak={key:bounds(v) for key,v in errors.items()},
                relative_error=bounds(relative), harmonic_error=bounds(error),
                finite_same=bounds(reference+err(error)), finite_exchanged=bounds(alternate+err(error)))
    data['boxes'] = []
    for radius in ('0', '.005', '.01', '.025', '.05', '.10', '.20'):
        r = rat(radius)
        try:
            A, floor_j, floor_g, count = cell.box(r, R(1)/4, R(1)/2)
        except ArithmeticError:
            # Reject the box only with an explicit witness. An interval
            # failure alone would leave the status of this family open.
            witness = None
            for d, h, c in product((-r, R(0), r), (-r, R(0), r), (R(1)/2, R(1)/4)):
                _, extreme = cell.channels([1+d, 1-d], [c*(1+h), c*(1-h)])
                i = next((i for i, value in enumerate(extreme) if value < 0), None)
                if i is not None:
                    witness = dict(d=float(d), h=float(h), c=float(c), site=i, G=bounds(extreme[i]))
                    break
            if witness is None:
                raise
            data['boxes'].append(dict(depth=radius, failure='nonpositive conductance',
                                      **witness))
            continue
        remainder = weak_errors(cell, 3*(1+r)/2, coupling, theta)
        eps, bound = relative_amplitude_error(remainder, floor_j, floor_g)
        data['boxes'].append(dict(depth=radius, A=bounds(A), min_j=bounds(floor_j)[0],
            min_G=bounds(floor_g)[0], coefficients=count,
            relative_error=bounds(eps)[1], harmonic_error=bounds(bound)[1], finite=bounds(A+err(bound))))
    return data


def run(model='cas2Jpt'):
    if not __debug__:
        raise RuntimeError('assertions must be enabled')
    rows = []
    with ctx.workprec(112):
        for p in P:
            file = f'bound_{model}_archive_{round(p*100)}_160_640_d20.json'
            cell = Junction(json.loads((OUT/file).read_text()))
            data = report(cell, rat('1e-9'))
            data['source'] = file
            save_json(OUT/f'junction_{model}_{round(100*p)}.json', data)
            print(p, data['finite_same'], data['finite_exchanged'], flush=True)
            for box in data['boxes']:
                if 'failure' in box:
                    rows.append(dict(model=model,p=p,depth=box['depth'],failure=box['failure']))
                    continue
                rows.append(dict(model=model, p=p, depth=box['depth'], low=box['finite'][0],
                                 high=box['finite'][1], error=box['harmonic_error'],
                                 min_G=box['min_G'], min_j=box['min_j']))
        save(f'layer_boxes_{model}.csv', rows)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='cas2Jpt')
    run(parser.parse_args().model)
