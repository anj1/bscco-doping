"""Which aspects of the bilayer tunnel amplitudes are identifiable?

All targets in this module are synthetic forward responses of the same
Hamiltonian. No conductance or Josephson signal is used as training data.
"""
if __name__ == '__main__':
    from bridge_limits import cap_memory
    cap_memory()

from itertools import product
import json

import numpy as np
from scipy.optimize import linprog

from junction_law import Junction, homogeneous
from proofmath import mat, midpoint, Mat, R, real, rat, ctx, clip_bounds, eye, sup
from response_model import P, OUT, save
from sign_audit import read_ball, sign_radius


def gain_bound(M, channels=4):
    """Sharp amplification from l-infinity data error to a power coefficient.

    Linear programs propose numbers. A corrected left inverse proves the
    upper bound and explicit feasible perturbations prove the lower bound.
    The intercept, when present, is never counted among the targets.
    """
    a = midpoint(M)
    n, m = a.shape
    I = np.eye(m)
    solutions = [linprog(np.ones(2*n), A_eq=np.hstack((a.T,-a.T)), b_eq=b,
                         method='highs',options={'threads':1}) for b in I]
    if not all(sol.success for sol in solutions):
        raise ArithmeticError('no left inverse proposed')
    Y = mat(np.array([q.x[:n]-q.x[n:] for q in solutions]))
    residual = sup(eye(m)-Y*M)
    if not residual < 1:
        raise ArithmeticError('unresolved rank')
    # For each admissible M, (YM)^-1 Y is an exact left inverse.
    inverse = (Y*M).inv()*Y
    lo, hi = [], []
    for k, sol in enumerate(solutions[:channels]):
        v = mat(sol.eqlin.marginals[:,None])
        low = abs(v[k,0])/sup(M*v)
        high = sum(abs(inverse[k,j]) for j in range(n))
        assert low > 0 and low.lower() <= high.upper()
        lo.append(low.lower())
        hi.append(high.upper())
    return max(lo), max(hi), residual


def design(rows, powers, offset=False):
    """Scale errors by |g_i| before any unknown gain and offset."""
    out = []
    for row in rows:
        terms = [q*h for q,h in zip(row,powers)]
        scale = abs(sum(terms))
        assert scale > 0
        # Any nonzero scaling for the nuisance column gives the same target.
        out.append([u/scale for u in terms+([R(1)/20] if offset else [])])
    return Mat(out)


def inverse_report(cell):
    sheets = cell.record['sheets']
    p = cell.record['p']
    def row(i,v):
        return [read_ball((s if v==350 else s['spectrum'][str(v)])[label][i])
                for label in ('direct','filtered') for s in sheets]
    powers = [R(1),R(1),R(1)/16,R(9)/64]
    def fit(label, index, series, offset):
        M = design(series,powers,offset)
        lo,hi,residual = gain_bound(M)
        return dict(p=p, data=label, site=index, offset=int(offset), rows=M.nrows(),
                    gain_lo=clip_bounds(lo)[0], gain_hi=clip_bounds(hi)[1],
                    residual=clip_bounds(residual)[1], sufficient_for_10pct=clip_bounds(rat('.10')/hi)[0])
    rows = []
    sites = range(len(cell.x))
    biases = range(150,351,25)
    for offset in (False,True):
        rows.append(fit('map350',-1,[row(i,350) for i in sites],offset))
        for i in sites:
            rows.append(fit('trace',i,[row(i,v) for v in biases],offset))
        rows.append(fit('combined',-1,[row(i,v) for i in sites for v in biases],offset))
    return rows


def coefficients(x, counts, left, right, G, eta, error, direction):
    """Worst signed numerator over all independent gain errors at a given r.

    Minimize direction times the numerator, where direction is +/-1.
    The same adverse endpoint works for every r because the current is squared.
    """
    assert direction in (-1,1) and eta in (-1,1)
    coeffs = [R(0),R(0),R(0)]
    for u,m,j,k,g in zip(x,counts,left,right,G):
        assert abs(u)>0 and g>0
        w = direction*m*u/(g*(1+error if direction*u>0 else 1-error))**2
        for i,c in enumerate((j*j, 2*eta*j*k, k*k)):
            coeffs[i] += w*c
    return coeffs


def positive_on(coeffs, lo, hi):
    """Prove positivity of a quadratic for lo <= r <= hi or r >= lo."""
    a,b,c = coeffs
    base = a+lo*(b+c*lo)
    slope = b+2*lo*c
    if not base > 0:
        return False
    if hi is None:
        if not c > 0:
            return False
    elif not a+hi*(b+hi*c)>0:
        return False
    elif c <= 0 or b+2*hi*c <= 0:
        return True
    return slope >= 0 or 4*a*c-b*b>0


def contrast_report(cell):
    a, b = cell.J
    _, G = cell.response([R(1),R(1)],[R(1)/4,R(3)/8])
    rows = []
    # Pure even or odd injection is included by a limit when the interval
    # is unbounded. The 3/2 point is the benchmark magnitude ratio.
    for eta, direction, interval in [(1,-1,('0',None)), (1,-1,('0','2')),
                                     (1,-1,('1.5','1.5')), (-1,1,('1.5','1.5')),
                                     (-1,1,('1.4','1.6'))]:
        left, right = interval
        l = rat(left)
        h = rat(right) if right else None
        def check(e):
            c = coefficients(cell.x,cell.counts,a,b,G,eta,e,direction)
            return positive_on(c,l,h)
        low, high = R(0), R(1)/2
        nominal = check(low)
        if nominal:
            for _ in range(35):
                mid = (low+high)/2
                if check(mid):
                    low = mid
                else:
                    high = mid
        row = dict(p=cell.record['p'], eta=eta, r_min=left, r_max=right or 'infinity',
                   direction=direction, certified=int(nominal),
                   sufficient_error=clip_bounds(low)[0] if nominal else None)
        if left==right:
            y = [m*((j+eta*l*k)/g)**2 for m,j,k,g in zip(cell.counts,a,b,G)]
            limit = direction*sign_radius(cell.x,y)
            assert nominal and limit.lower() > low-rat('1e-6')
        rows.append(row)
    return rows


def run():
    import warnings
    from scipy.optimize import OptimizeWarning
    if not __debug__:
        raise RuntimeError('assertions must be enabled')
    inverse, signs = [], []
    with ctx.workprec(112), warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'Unrecognized options.*threads', OptimizeWarning)
        for p in P:
            file = OUT/f'spectrum_cas2Jpt_archive_{round(100*p)}_160_640_d20.json'
            cell = Junction(json.loads(file.read_text()))
            inverse.extend(inverse_report(cell))
            signs.extend(contrast_report(cell))
    save('observable_powers.csv',inverse)
    save('observable_sign.csv',signs)


if __name__ == '__main__':
    run()
