"""Interval response basis for real finite-range, square-symmetric contacts."""
from proofmath import R, Mat, diagonal, clip_bounds

INDICES = [(m,n) for m in range(4) for n in range(m+1)]


def functions(h, f):
    """Rows are f times the reflection-even cosine products."""
    def cheb(z):
        return (R(1),z,2*z*z-1,4*z**3-3*z)
    def column(h0, f0):
        a, b = cheb(h0+f0), cheb(h0-f0)
        return [f0*(a[m]*b[n]+a[n]*b[m])/2 for m,n in INDICES]
    return Mat([column(u,v) for u,v in zip(h,f)]).transpose()


class Forms:
    def __init__(self,basis):
        self.basis = basis
        k = len(INDICES)
        self.J = Mat(len(basis),k)
        self.F = [Mat(k,k) for _ in basis]
        self.blocks = 0

    def observe(self,h,f,anomalous,frame):
        B = functions(h,f)
        Bt = B.transpose()
        A = (anomalous+anomalous.transpose())/2
        W, slope = frame
        T = W*diagonal(slope)*W.transpose()
        size = T.nrows()
        # Each J test contracts diag(B_r) with the diagonal of A P_i.
        # Each F cross test contracts the entrywise product P_i .* T.
        rows = []
        for i,P in enumerate(self.basis):
            C = A*P
            rows.append([C[j,j] for j in range(size)])
            K = Mat(size,size,[x*y for x,y in zip(P.entries(), T.entries())])
            self.F[i] += B*K*Bt
        self.J += Mat(rows)*Bt
        self.blocks += 1

    def result(self,blocks,j_error,g_error):
        assert self.blocks*2 == blocks
        J = [[list(clip_bounds(v/blocks+j_error)) for v in row] for row in self.J.tolist()]
        F = [[list(clip_bounds(A[i,j]/blocks+g_error)) for i in range(A.nrows())
              for j in range(i+1)] for A in self.F]
        return dict(order=INDICES,J=J,lower_triangle=F)
