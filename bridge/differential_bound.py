"""Enclose the derivative of a Gaussian-smoothed positive-bias SIS current.

The Gaussian is a specified bias resolution, not a fitted quasiparticle lifetime.
The occupied tip measure is compressed into centered moments. Convolution uses
Arb polynomials. A global Taylor bound covers every pair of energies.
"""
from math import comb, factorial

from flint import arb_poly
from proofmath import R, Mat, rat, err, clip_bounds, diagonal


class GaussianTip:
    degree = 6

    def __init__(self, sigma_mv):
        if not 5 <= sigma_mv <= 50:
            raise ValueError('expected resolution in [5, 50] mV')
        self.sigma_mv = sigma_mv
        self.sigma = rat(sigma_mv)/1000
        self.bias = rat('.35')
        self.width = self.sigma/20
        self.moments = [{}, {}]
        # The seventh-order remainder uses the eighth derivative of the
        # standard Gaussian, bounded by its absolute Fourier moment.
        self.tail = 105 * rat('.050002')**7 / ((2*R.pi()).sqrt()*self.sigma**2*factorial(7))

    def center(self, energy):
        i = round(float((energy/self.width).mid()))
        delta = (energy-i*self.width)/self.sigma
        assert 0 <= i <= 10000 and abs(delta) <= rat('.025001')
        return i, delta

    def add(self, energy, weight, form):
        i, delta = self.center(energy)
        for bins, w in zip(self.moments, (weight, weight*form**2)):
            if i not in bins:
                bins[i] = [R(0)]*(self.degree+1)
            for k in range(self.degree+1):
                bins[i][k] += w
                w *= delta

    def prepare(self, sample_bins):
        # phi'(x-d) = -phi(x) sum He_{k+1}(x) d^k/k! + remainder
        degree = self.degree
        last = max(self.moments[0])
        self.sample_bins = sample_bins
        scale = 1/((2*R.pi()).sqrt()*self.sigma**2)
        coeff = [[] for _ in range(degree+1)]
        for index in range(last+sample_bins+1):
            x = (self.bias-index*self.width)/self.sigma
            prev, value = R(1), x
            g = -scale*(-x*x/2).exp()
            for k in range(degree+1):
                coeff[k].append(g*value/factorial(k))
                prev, value = value, x*value-(k+1)*prev
        polys = [arb_poly(row) for row in coeff]
        self.tables = []
        for bins in self.moments:
            moments = [arb_poly([bins[i][k] if i in bins else 0 for i in range(last, -1, -1)])
                       for k in range(degree+1)]
            table = []
            for r in range(degree+1):
                poly = sum((polys[k+r]*moments[k]*comb(k+r, r) for k in range(degree-r+1)),
                           arb_poly([]))
                table.append([poly[i+last] for i in range(sample_bins+1)])
            self.tables.append(table)

    def evaluate(self, energy):
        i, delta = self.center(energy)
        if not hasattr(self, 'tables') or self.sample_bins < i:
            self.prepare(max(i, round(1.5/float(self.width))))
        out = []
        for table in self.tables:
            v = R(0)
            for row in reversed(table):
                v = v*delta+row[i]
            out.append(v+err(self.tail))
        return out


class Differential:
    """Accumulate direct empty mass and two differential channels by site."""
    def __init__(self, kernel, basis, S):
        self.kernel = kernel
        self.basis = basis
        self.S = S
        self.total = Mat(len(basis), 3)
        self.blocks = 0
        self.inverse_gap = R(0)

    def observe(self, lam, U, f, gap, bias_mv=350):
        positive = [i for i, v in enumerate(lam) if v > 0]
        assert len(positive) == len(f)
        # V - s - E = .35 - (s + .35 - V) - E. The projector still
        # uses the unshifted eigenvalue. Only the smooth kernel changes.
        offset = rat(350-bias_mv)/1000
        g0, g1 = zip(*(self.kernel.evaluate(lam[i]+offset) for i in positive))
        W = self.S*Mat([[row[i] for i in positive] for row in U.tolist()])
        F = diagonal(f)*W
        tests = [W*W.transpose(), W*diagonal(g0)*W.transpose(), F*diagonal(g1)*F.transpose()]
        self.total += Mat([[(A*T).trace() for T in tests] for A in self.basis])
        self.blocks += 1
        self.inverse_gap += 1/(2*gap)
        if bias_mv == 350:
            self.frame = (W, g1)

    def errors(self, perturbation):
        # The projector changes by <= perturbation/(2g). The differentiated
        # kernel has derivative bounded by sigma^-3 on the positive half-line,
        # and a jump across the gap bounded by sigma^-2.
        sigma = self.kernel.sigma
        inverse = self.inverse_gap/self.blocks
        mass_error = err(perturbation*inverse)
        kernel_error = err(perturbation*(1/sigma+inverse)/sigma**2)
        return mass_error, kernel_error

    def measures(self, perturbation):
        mass_error, kernel_error = self.errors(perturbation)
        mass, direct, filtered = [], [], []
        for m, a, b in (self.total/self.blocks).tolist():
            m += mass_error
            assert m > 0
            mass.append(m)
            direct.append(a+kernel_error)
            filtered.append(b+kernel_error)
        return mass, direct, filtered

    def result(self, perturbation, x, counts, local, pair):
        mass, original, filtered = self.measures(perturbation)
        direct = [g*p/m for g, p, m in zip(original, local, mass)]

        def score(G):
            answer = dict(G=[list(clip_bounds(g)) for g in G], positive=all(g > 0 for g in G))
            if not answer['positive']:
                return answer
            weights = [m*(j/g)**2 for j, g, m in zip(pair, G, counts)]
            A = 2*sum(u*w for u, w in zip(x, weights))/sum(weights)
            ratio = [g/p for g, p in zip(G, local)]
            # Enclose both extrema even if the ordering is uncertain.
            high = max(v.lower() for v in ratio).union(max(v.upper() for v in ratio))
            low = min(v.lower() for v in ratio).union(min(v.upper() for v in ratio))
            answer.update(A=list(clip_bounds(A)), error=list(clip_bounds((high-low)/(high+low))))
            return answer

        return dict(bias='0.35', sigma_mv=self.kernel.sigma_mv,
                    mass=[list(clip_bounds(m)) for m in mass], direct=score(direct),
                    equal=score([(a+b)/2 for a, b in zip(direct, filtered)]),
                    filtered=score(filtered))
