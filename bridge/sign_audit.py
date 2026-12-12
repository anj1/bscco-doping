"""Sharp error thresholds and continuous channel tests from interval endpoints."""
if __name__ == '__main__':
    from bridge_limits import cap_memory
    cap_memory()

import json
from flint import arb_poly

from nonlinear_bound import fields
from proofmath import ctx, R, real, rat, clip_bounds
from response_model import OUT, save


def read_ball(bounds):
    a, b = bounds
    assert a <= b
    return real(a).union(real(b))


def tolerance(weights, x):
    """An unrestricted relative box and the smooth error u_i = 1+a x_i."""
    pos = sum(w for w in weights if w > 0)
    neg = -sum(w for w in weights if w < 0)
    assert all(w > 0 or w < 0 for w in weights) and min(pos, neg) > 0
    box = (pos.sqrt()-neg.sqrt())/(pos.sqrt()+neg.sqrt())

    def moment(a):
        return sum(w/(1+a*u)**2 for w, u in zip(weights, x))

    # Strictly decreasing since each w_i*x_i is positive.
    assert all(w*u > 0 for w, u in zip(weights, x))
    a, b = -R(1)/2, R(1)/2
    assert moment(a) > 0 and moment(b) < 0
    for _ in range(48):
        middle = (a+b)/2
        z = moment(middle)
        if z > 0:
            a = middle
        elif z < 0:
            b = middle
        else:
            break
    return box, a.union(b), pos, neg


def amplitude_bounds(x, mass, epsilon):
    """Sharp range of 2 sum(x y)/sum(y) when y_i = mass_i/(1+e_i)^2.

    At a minimum, only sites below the resulting mean take the large mass.
    Reverse this assignment for a maximum. Scan the possible split points.
    """
    assert 0 <= epsilon < 1 and all(a > 0 for a in mass)
    order = sorted(range(len(x)), key=lambda i: float(x[i]))
    assert all(x[i] < x[k] for i, k in zip(order, order[1:]))
    endpoints = []
    for e in (epsilon, -epsilon):
        low, high = 1/(1-e)**2, 1/(1+e)**2
        values = []
        for split in range(len(order)+1):
            weights = [mass[i]*(low if k < split else high) for k, i in enumerate(order)]
            values.append(2*sum(x[i]*v for i, v in zip(order, weights))/sum(weights))
        ex = min if not endpoints else max
        endpoints.append(ex(v.lower() for v in values).union(ex(v.upper() for v in values)))
    return endpoints


def sign_radius(x, mass):
    """Positive or negative according to the nominal sign of the harmonic."""
    pos = sum(t*y for t, y in zip(x, mass) if t > 0).sqrt()
    neg = (-sum(t*y for t, y in zip(x, mass) if t < 0)).sqrt()
    return (pos-neg)/(pos+neg)


def mixture(x, counts, j, direct, filtered):
    """Sign over every nonnegative channel mixture with positive site conductances.

    Substitute u=U t/(1+t), U an upper bound on the admissible intensity.
    Clear all squared denominators and check every coefficient, including the
    leading one. Also isolate a zero for one positive-to-negative change.
    """
    assert all(g > 0 for g in direct)
    limits = [R(1)]
    for a, b in zip(direct, filtered):
        if b < 0:
            limits.append(a/(a-b))
        elif not b >= 0:
            limits.append(a/((a-b).union(a)))
    U = min(v.upper() for v in limits)
    low = min(v.lower() for v in limits)
    factors = [arb_poly([a, a+U*(b-a)])**2 for a, b in zip(direct, filtered)]
    polynomial = arb_poly([])
    for i, (u, m, current) in enumerate(zip(x, counts, j)):
        term = arb_poly([u*m*current**2])
        for index, factor in enumerate(factors):
            if index != i:
                term *= factor
        polynomial += term
    coeffs = [polynomial[k] for k in range(2*len(x)-1)]
    sign = 'negative' if all(v < 0 for v in coeffs) else (
        'positive' if all(v > 0 for v in coeffs) else 'inconclusive')
    crossing = None
    k = next((i for i, v in enumerate(coeffs) if not v > 0), len(coeffs))
    if 0 < k < len(coeffs) and all(v < 0 for v in coeffs[k:]):
        # After division by t^(k-1), the numerator decreases strictly for
        # t > 0. Locate its zero while all denominators are positive.
        left, right = R(0), R(1)
        while U*right < low*(1+right) and not polynomial(right) < 0:
            right *= 2
        if U*right < low*(1+right) and polynomial(right) < 0:
            for _ in range(48):
                mid = (left+right)/2
                y = polynomial(mid)
                if y == 0:
                    left = right = mid
                    break
                if y > 0:
                    left = mid
                elif y < 0:
                    right = mid
                else:
                    break
            crossing = (U*left/(1+left)).union(U*right/(1+right))
            sign = 'positive_then_negative'
    return low.union(U), sign, crossing


def shape_mixture(x, counts, j, p, G):
    """Remove the site dependence of the spectral shape at fixed mean spectrum.

    For a common tip the current is linear in the sample spectrum. Replace
    each local spectrum by p_i times the spatial mean per hole, then mix
    that with the original. This keeps the mean current at every bias.
    """
    mean = sum(m*g for m, g in zip(counts, G))/sum(m*v for m, v in zip(counts, p))
    reference = [mean*v for v in p]
    assert all(g > 0 for g in G)
    _, sign, crossing = mixture(x, counts, j, reference, G)
    return sign, crossing


def audit(path):
    record = json.loads(path.read_text())
    counts, cos, _ = fields(record['L'])
    x = [-cos[(i*record['h']) % record['L']] for i in range(len(counts))]
    p = [rat(v) for v in record['charges_before_centering']]
    shift = rat(record['p'])-sum(m*v for m, v in zip(counts, p))/sum(counts)
    p = [v+shift for v in p]
    j = list(map(read_ball, record['currents']))
    assert len(p) == len(j) == len(x)
    weights = [m*u*(v/z)**2 for m, u, v, z in zip(counts, x, j, p)]
    critical, smooth, pos, neg = tolerance(weights, x)
    assert critical.overlaps(read_ball(record['critical']))
    row = dict(file=path.name, model=record['model'], p=record['p'], mode=record['mode'],
               n=record['n'], nt=record['tip']['n'], L=record['L'], h=record['h'])

    def add(name, value):
        row[name+'_lo'], row[name+'_hi'] = clip_bounds(value)
    add('critical', critical)
    add('cosine', smooth)
    add('A_sum', read_ball(record['A']))
    nominal = [m*(v/z)**2 for m, v, z in zip(counts, j, p)]
    for percent in (1, 2, 3, 5):
        bottom, top = amplitude_bounds(x, nominal, rat(percent)/100)
        row[f'A_min_{percent}pct'] = clip_bounds(bottom)[0]
        row[f'A_max_{percent}pct'] = clip_bounds(top)[1]
    trial = [m*(v/(z*(1+rat('.03')*u)))**2 for m, v, z, u in zip(counts, j, p, x)]
    add('A_cosine_3pct', 2*sum(u*w for u, w in zip(x, trial))/sum(trial))
    if 'differential' in record:
        data = record['differential']
        row.update(sigma_mv=data['sigma_mv'])
        for label in ('direct', 'equal'):
            if not data[label]['positive']:
                continue
            G = list(map(read_ball, data[label]['G']))
            perturbed = [w*(z/g)**2 for w, z, g in zip(weights, p, G)]
            plus = (pos/sum(v for v in perturbed if v > 0)).sqrt()
            minus = (neg/(-sum(v for v in perturbed if v < 0))).sqrt()
            signed = (plus-minus)/(plus+minus)
            A = read_ball(data[label]['A'])
            assert (signed < critical and A > 0) or (signed > critical and A < 0) or (
                signed.overlaps(critical) or A.contains(0))
            add('A_'+label, A)
            add('critical_'+label, sign_radius(x, [m*(v/g)**2 for m,v,g in zip(counts,j,G)]))
            add('imbalance_'+label, signed)
            add('error_'+label, read_ball(data[label]['error']))
            shape_sign, fraction = shape_mixture(x, counts, j, p, G)
            row['shape_sign_'+label] = shape_sign
            if fraction is not None:
                add('shape_crossing_'+label, fraction)
        direct = list(map(read_ball, data['direct']['G']))
        filtered = list(map(read_ball, data['filtered']['G']))
        mass = list(map(read_ball, data['mass']))
        for label, values in [('normalized', direct),
                              ('original', [g*m/z for g, m, z in zip(direct, mass, p)])]:
            end, sign, crossing = mixture(x, counts, j, values, filtered)
            add('max_u_'+label, end)
            row['sign_'+label] = sign
            if crossing is not None:
                add('crossing_'+label, crossing)
    return row


def run():
    if not __debug__:
        raise RuntimeError('assertions are required')
    with ctx.workprec(112):
        rows = [audit(path) for path in sorted(OUT.glob('bound_*.json'))]
    for row in rows:
        if 'sigma_mv' in row:
            print(row['file'], row['sign_normalized'], row['sign_original'], row['max_u_normalized_hi'])
    save('sign_audit.csv', rows)


if __name__ == '__main__':
    run()
