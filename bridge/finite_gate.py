"""Independent all-orders check on a spinful junction with four orbitals.

An explicit fermion basis, no spectral compression for the exact probes.
The small example tests factors, signs and the weak limit. The numerical
ODE integration here is not used in any interval certificate.
"""
if __name__ == '__main__':
    from bridge_limits import cap_memory
    cap_memory()

from itertools import product
import numpy as np
from scipy.integrate import solve_ivp
from response_model import save

PARAMS = ((.170,.110,.80),(-.160,.109,.75))
SIGMA = .020
BIAS = .350


def operator(a, b):
    """Return H0, W in a fixed Sz=0 Fock basis. Adjacent bits are up, down."""
    states = [s for s in range(256) if (s & 85).bit_count() == (s & 170).bit_count()]
    assert len(states)==70
    where = {s:i for i,s in enumerate(states)}
    H = np.zeros((len(states),)*2)
    W = np.zeros_like(H)
    def add(A, weight, left, right, create=False):
        # c_left^dagger c_right or c_left^dagger c_right^dagger.
        for column, state in enumerate(states):
            if bool(state & (1<<right)) == create or state & (1<<left):
                continue
            intermediate = state ^ (1<<right)
            target = intermediate | (1<<left)
            parity = (state & ((1<<right)-1)).bit_count()
            parity += (intermediate & ((1<<left)-1)).bit_count()
            A[where[target],column] += (-1)**parity*weight
    for k, (xi, delta, form) in enumerate(PARAMS):
        for s in (0,1):
            bit = 4*k+2*s
            for i,z in enumerate(states):
                H[i,i] += xi*((z>>bit)&3).bit_count()
            add(H,-delta*form*(-1)**s,bit,bit+1,create=True)
    H = H+H.T-np.diag(np.diag(H))
    for i,k,spin in product((0,1),repeat=3):
        factor = (a+b*(-1)**(i+k)*PARAMS[0][2]*PARAMS[1][2])/2
        add(W,factor,2*i+spin,4+2*k+spin)
    return H,W


def reduction(a,b):
    (x,d,f),(y,h,k) = PARAMS
    E,F = np.hypot(x,d*f),np.hypot(y,h*k)
    pair = a*b*(d*f**2/E)*(h*k**2/F)/(E+F)
    normal = a*a+(b*f*k)**2
    def slope(w):
        z = w/SIGMA
        return -z*np.exp(-z*z/2)/(SIGMA**2*np.sqrt(2*np.pi))
    g = normal*((1+x/E)*(1-y/F)*slope(BIAS-E-F)
              -(1-x/E)*(1+y/F)*slope(BIAS+E+F))/4
    return pair,g


def spectral(H,W):
    """Use only the exact many-body spectrum and the transfer matrix."""
    E,Q = np.linalg.eigh(H)
    U = Q.T@W@Q
    A, B = U[1:,0], U[0,1:]
    D = E[1:]-E[0]
    def slope(w):
        z = w/SIGMA
        return -z*np.exp(-z*z/2)/(SIGMA**2*np.sqrt(2*np.pi))
    return np.sum(A*B/D), np.sum(A*A*slope(BIAS-D)-B*B*slope(BIAS+D))/2


def phase(H,W,lam,nphase=32):
    phase = 2*np.pi*np.arange(nphase)/nphase
    energies = np.array([np.linalg.eigvalsh(H+lam*(t*W+t.conjugate()*W.T))[0]
                         for t in np.exp(.5j*phase)])
    theta = 2.1*8.617333262e-5
    diff = (energies[:,None]-energies)/theta
    R = np.mean(2*np.sinh(diff/2)**2)
    return -(energies-energies.mean())@np.cos(phase)/(nphase*lam**2), theta*np.sqrt(R/2)/lam**2


def pulse(H,W,lam,nphase=8):
    """Propagate the state and its theta, V and mixed derivatives together."""
    e,U = np.linalg.eigh(H)
    H = H-e[0]*np.eye(len(e))
    angles = np.exp(2j*np.pi*np.arange(nphase)/nphase)
    # Columns contain independent phase preparations.
    initial = np.zeros((4,len(e),nphase),complex)
    initial[0] = U[:,:1]
    def evolve(t,y):
        q = y.reshape(initial.shape)
        c = lam*np.exp(-(SIGMA*t)**2-1j*BIAS*t)*angles
        left, right = (W@q)*c, (W.T@q)*c.conjugate()
        first = 1j*(left-right)
        out = H@q + left + right
        out[1] += first[0]
        out[2] -= t*first[0]
        out[3] += first[2]-t*first[1]+t*(left[0]+right[0])
        return -1j*out.ravel()
    end = 7/SIGMA
    sol = solve_ivp(evolve,(-end,end),initial.ravel(),method='DOP853',
                    t_eval=[end],rtol=2e-11,atol=1e-13)
    if not sol.success:
        raise ArithmeticError(sol.message)
    x,z,v,m = sol.y[:,-1].reshape(initial.shape)
    np.testing.assert_allclose(np.sum(abs(x)**2,axis=0),1,rtol=0,atol=1e-9)
    q = (np.vdot(v,z)+np.vdot(x,m)).imag/nphase
    return q/(2*lam**2*(np.pi/SIGMA**2)*np.sqrt(2*np.pi)*SIGMA)


def run():
    rows = []
    for b in (3/8,-3/8):
        H,W = operator(1,b)
        j,g = reduction(1,b)
        np.testing.assert_allclose(spectral(H,W),(j,g),rtol=1e-11,atol=1e-12)
        for lam in (.001,.0005,.00025):
            mean, slope = phase(H,W,lam)
            G = pulse(H,W,lam)
            pair_error = abs(slope/abs(j)-1)
            g_error = abs(G/g-1)
            row = dict(b=b,lam=lam,j=j,G=g,equilibrium=mean,phase=slope,
                       pulse=G,pair_error=pair_error,normal_error=g_error,
                       proxy_error=abs((slope*g/(j*G))**2-1))
            print(row,flush=True)
            rows.append(row)
    save('finite_gate.csv',rows)


if __name__=='__main__':
    run()
