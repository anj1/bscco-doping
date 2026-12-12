"""Construct a finite-range contact invisible at one reference doping.

The six independent sites give six linear pair constraints. Ten fixed
cosine form factors leave a null space. The normal spectra are protected
by tip reflection for either sign of the entire odd-sheet pathway.
"""
if __name__ == '__main__':
    from bridge_limits import cap_memory
    cap_memory()

import json
import numpy as np

from bridge_output import save_json
from form_bound import INDICES
from junction_law import Junction, bounds, weak_errors, relative_amplitude_error
from proofmath import Mat, R, rat, ctx, mat, midpoint, sup, eye, err
from response_model import OUT
from sign_audit import read_ball


class ContactBasis(Junction):
    def __post_init__(self):
        super().__post_init__()
        self.propagators = []
        self.normal = []
        for k, sheet in enumerate(self.record['sheets']):
            data = sheet['forms']
            assert [tuple(a) for a in data['order']] == INDICES
            J = Mat([list(map(read_ball,row)) for row in data['J']])
            self.propagators.append(J)
            matrices = []
            for i, row in enumerate(data['lower_triangle']):
                n = len(INDICES)
                assert len(row)==n*(n+1)//2
                M = Mat(n,n)
                for a in range(n):
                    for b in range(a+1):
                        M[a,b] = M[b,a] = read_ball(row[a*(a+1)//2+b])
                assert M[0,0].overlaps(self.F[k][i])
                assert J[i,0].overlaps(self.J[k][i])
                matrices.append(M)
            self.normal.append(matrices)


class NullPath:
    def __init__(self, reference):
        # Y and seed are fixed dyadic inputs. Their numerical generation
        # need not be accurate for the following right-inverse proof.
        M = reference.propagators[1]
        k = len(INDICES)
        Y = np.linalg.pinv(midpoint(M))
        u = (np.eye(k)-Y@midpoint(M))[:,0]
        self.seed = mat((.5*u/np.linalg.norm(u,1))[:,None])
        self.Y = mat(Y)
        B = M*self.Y
        self.defect = sup(eye(M.nrows())-B)
        if not self.defect < 1:
            raise ArithmeticError('could not prove full row rank')
        # v = seed - Y (M Y)^-1 M seed, so M v = 0 exactly.
        self.z = B.inv()*(M*self.seed)
        self.v = self.seed-self.Y*self.z
        self.one = sum(abs(z) for z in self.v.entries())
        self.u = Mat(k,1)
        self.u[k-1,0] = R(1)/32
        assert rat('.49') < self.one < rat('.51')
        assert all(z.contains(0) for z in (M*self.v).entries())

    def lift(self, cell):
        E,O = cell.propagators
        alpha = (E*self.u).entries()
        # Keep the inverse correction grouped for a tighter interval.
        beta = (O*self.seed-(O*self.Y)*self.z).entries()
        if cell.record['p']=='0.17':
            assert all(z.contains(0) for z in beta)
            beta = [R(0)]*len(alpha)
        g = []
        for i, (a,b) in enumerate(zip(*cell.normal)):
            direct = cell.D[0][i]+cell.D[1][i]
            g.append(direct+(self.u.transpose()*a*self.u)[0,0]+(self.v.transpose()*b*self.v)[0,0])
        if not all(z>0 for z in g):
            raise ArithmeticError('invalid differential conductance')
        return alpha, beta, g

    def record(self):
        return dict(seed=midpoint(self.seed).ravel().tolist(), Y=midpoint(self.Y).tolist(),
                    rank_defect=bounds(self.defect), odd_norm=bounds(self.one),
                    odd=list(map(bounds,self.v.entries())), even=list(map(bounds,self.u.entries())))


def load_cell(p):
    return ContactBasis(json.loads((OUT/f'forms_cas2Jpt_archive_{p}_160_640_d20.json').read_text()))


def rank_certificate(M):
    """Neumann criterion for an exact right or left inverse, as appropriate."""
    Y = mat(np.linalg.pinv(midpoint(M)))
    m, n = M.nrows(), M.ncols()
    defect = sup(eye(m)-M*Y) if m <= n else sup(eye(n)-Y*M)
    if not defect < 1:
        raise ArithmeticError('inconclusive rank test')
    return dict(dimensions=[m,n], rank=min(m,n), defect=bounds(defect)[1],
                inverse_norm_upper=bounds(sup(Y)/(1-defect))[1])


def observability(cells):
    checks = {}
    # Fixing four individual signed Fourier amplitudes can complete the six
    # reference constraints. These are theoretical inputs, not measured data.
    probes = [(1,1), (2,0), (3,0), (3,2)]
    basis = eye(len(INDICES)).tolist()
    for k, label in enumerate(('even', 'odd')):
        M = cells[17].propagators[k]
        N = cells[12].propagators[k]
        aug = Mat(M.tolist() + [basis[INDICES.index(i)] for i in probes])
        checks[label] = dict(reference=rank_certificate(M),
                             joint=rank_certificate(Mat(M.tolist()+N.tolist())),
                             probes=probes, completed=rank_certificate(aug))
    # If only the sum over sheets is available, six readings at one doping
    # are compatible with arbitrary signed profiles at the second doping.
    def joint(ps):
        return Mat([a+b for p in ps for a,b in zip(
            cells[p].propagators[0].tolist(), cells[p].propagators[1].tolist())])
    for ps in ((17,12), (17,16,19), (17,12,14,21), tuple(cells)):
        checks['_'.join(map(str,ps))] = rank_certificate(joint(ps))
    return checks


def witness(cell,path):
    a,b,g = path.lift(cell)
    # max over sheets of l1 coefficient norm bounds the filtered operator.
    errors = weak_errors(cell,1+path.one.upper(),rat('1e-9'),rat('8.617333262e-5')*rat('2.1'))
    result = dict(p=cell.record['p'], G=list(map(bounds,g)), even=list(map(bounds,a)),
                  odd=list(map(bounds,b)), weak={k:bounds(v) for k,v in errors.items()})
    for s,name in [(1,'plus'),(-1,'minus')]:
        j = [u+s*v for u,v in zip(a,b)]
        low = min(abs(v).lower() for v in j)
        A = cell.amplitude(j,g)
        relative, e = relative_amplitude_error(errors,low,min(v.lower() for v in g))
        result[name] = dict(A=bounds(A),min_abs_j=bounds(low)[0],relative_error=bounds(relative)[1],
                            finite=bounds(A+err(e)))
    return result


def run():
    if not __debug__:
        raise RuntimeError('assertions must be enabled')
    with ctx.workprec(112):
        cells = {p: load_cell(p) for p in (12,14,16,17,19,21)}
        path = NullPath(cells[17])
        output = path.record()
        output['rank_checks'] = observability(cells)
        output['results'] = []
        for p, cell in cells.items():
            value = witness(cell,path)
            output['results'].append(value)
            print(p, value['plus']['finite'],value['minus']['finite'],flush=True)
        save_json(OUT/'hidden_path.json',output)


if __name__ == '__main__':
    run()
