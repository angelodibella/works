"""Channel spectra and four-qubit recovery optimization (Secs. III, S2 and S3)."""

import itertools
from math import cos, log, log2, sin, sqrt
import cvxpy as cp
import numpy as np


def h2(p):
    """Binary entropy in bits."""
    return 0.0 if p <= 0 or p >= 1 else -p * log2(p) - (1 - p) * log2(1 - p)


def vn(rho):
    """von Neumann entropy in bits."""
    w = np.linalg.eigvalsh(rho)
    w = w[w > 1e-15]
    return float(-(w * np.log2(w)).sum())


def delta_kraus(Ks):
    """Information deficit log2 D - I_c of the channel with Kraus maps Ks (each dB x D), on the maximally mixed input."""
    D = Ks[0].shape[1]
    W = np.stack([K for K in Ks])  # (E, B, D): the isometry L -> B E
    psi = W / sqrt(D)  # amplitude over (E, B, R) of the purified Bell output
    rb = np.einsum("ebr,ecs->brcs", psi, psi.conj()).reshape(W.shape[1] * D, W.shape[1] * D)
    b = np.einsum("ebr,ecr->bc", psi, psi.conj())
    return log2(D) - (vn(b) - vn(rb))


def hidden_flip(p):
    """Phase flip with probability p and no record: q_opt = p, deficit = h(p)."""
    return p, h2(p)


def flagged_dephasing(p):
    """Complete dephasing announced with probability p: q_opt = p/2, deficit = p."""
    return p / 2, p


def quantum_flag(p):
    """Flip with probability p; flag |0> or |f_p> = p|0> + sqrt(1-p^2)|1>. Returns (q_opt, deficit), evaluated at 50
    digits because both are differences of nearly equal numbers at small p."""
    import mpmath as mp

    with mp.workdps(50):
        p = mp.mpf(p)
        x = 4 * p**3 * (1 - p)
        q = x / (2 * (1 + mp.sqrt(1 - x)))
        det = p * (1 - p) * (1 - p * p)  # of the average flag state (1-p)|0><0| + p|f><f|
        lam = 2 * det / (1 + mp.sqrt(1 - 4 * det))  # its smaller eigenvalue
        h = lambda z: -(z * mp.log(z, 2) + (1 - z) * mp.log(1 - z, 2)) if 0 < z < 1 else mp.mpf(0)
        return float(q), float(h(p) - h(lam))


def kernel_entropy(x):
    """Entropy weight of a pair of modes, in units of the rarer probability: ln(1/x)/(1-x), x = rarer/commoner."""
    return 1.0 if abs(x - 1) < 1e-12 else log(1 / x) / (1 - x)


def kernel_recovery(x):
    """Recovery weight in the same units: 1/(1+x)."""
    return 1 / (1 + x)


def adc_code(theta):
    """Isometry [|0_L>, |1_L(theta)>] on four qubits (16 x 2), Eq. (adc-code); bit string b1b2b3b4 -> index int."""
    V = np.zeros((16, 2))
    V[0b0000, 0] = V[0b1111, 0] = 1 / sqrt(2)
    V[0b0011, 1] = V[0b1100, 1] = cos(theta) / sqrt(2)
    V[0b0101, 1] = sin(theta) / sqrt(2)
    V[0b1010, 1] = -sin(theta) / sqrt(2)
    return V


def adc_kraus(theta, p):
    """The sixteen encoded Kraus maps (16 x 2) of independent amplitude damping."""
    A = [np.array([[1, 0], [0, sqrt(1 - p)]]), np.array([[0, sqrt(p)], [0, 0]])]
    V = adc_code(theta)
    out = []
    for js in itertools.product((0, 1), repeat=4):
        K = np.array([[1.0]])
        for j in js:
            K = np.kron(K, A[j])
        out.append(K @ V)
    return out


def adc_delta(theta, p):
    return delta_kraus(adc_kraus(theta, p))


def adc_crec(theta):
    """Leading recovery coefficient of Eq. (adc-response)."""
    return (5 - abs(sin(2 * theta))) / 4


def ptr(M):
    """Partial trace over the logical qubit (index = 2 b + a, b the sixteen outputs)."""
    return M[0::2, 0::2] + M[1::2, 1::2]


def solve(theta, p, tol=2e-10, maxit=400000):
    """(lower, upper) bounds on q_opt and the number of iterations. The iterate is kept as a factor, J = L L^T, and
    The polar factor normalizes each iterate without inverting small singular values. The rarest
    four-qubit outputs have probabilities of order p^4."""
    K = adc_kraus(theta, p)
    C = sum(np.outer(k.reshape(-1), k.reshape(-1)) for k in K) / 4
    I2 = np.eye(2)
    L = np.eye(32) / np.sqrt(2)
    for it in range(1, maxit + 1):
        B = C @ L  # C J C = B B^T
        # If [B_even B_odd] = U diag(s) V*, its normalized factor is U V*.
        # Forming diag(1/s) first loses precision on the rarest outputs.
        U, sv, Vh = np.linalg.svd(np.hstack([B[0::2], B[1::2]]), full_matrices=False)
        assert sv[-1] > 0
        normalized = U @ Vh
        L[0::2], L[1::2] = np.hsplit(normalized, 2)
        if L.shape[1] > 16:  # C has rank 16: keep the factor small
            Q, s2, _ = np.linalg.svd(L, full_matrices=False)
            L = Q[:, :16] * s2[:16]
        if it % 100 == 0 or it == maxit:
            CL = C @ L
            F = float(np.sum(L * CL))
            Y = ptr(CL @ L.T)
            Y = (Y + Y.T) / 2
            slack = max(0.0, -float(np.linalg.eigvalsh(np.kron(Y, I2) - C)[0]))
            Fup = float(np.trace(Y)) + 16 * slack
            if Fup - F < tol * p * p:
                break
    J = L @ L.T
    assert np.linalg.norm(ptr(J) - np.eye(16), 2) < 1e-12, np.linalg.norm(ptr(J) - np.eye(16), 2)
    return 1 - Fup, 1 - F, it


def check(theta, p, output, index):
    K = adc_kraus(theta, p)
    C = sum(np.outer(k.reshape(-1), k.reshape(-1)) for k in K) / 4
    J = cp.Variable((32, 32), symmetric=True)
    ptr = J[0::2, 0::2] + J[1::2, 1::2]
    constraint = ptr == np.eye(16)
    prob = cp.Problem(cp.Maximize(cp.sum(cp.multiply(C, J))), [J >> 0, constraint])
    prob.solve(solver="CLARABEL", tol_gap_abs=2e-10, tol_gap_rel=2e-10, tol_feas=2e-10, max_iter=150)
    eig, U = np.linalg.eigh(J.value)
    Jplus = (U * np.maximum(eig, 0)) @ U.T
    T = Jplus[0::2, 0::2] + Jplus[1::2, 1::2]
    teig, TU = np.linalg.eigh(T)
    W = np.kron((TU * (teig**-0.5)) @ TU.T, np.eye(2))
    Jfeas = W @ Jplus @ W.T
    Fpr = float(np.sum(C * Jfeas))
    Y = constraint.dual_value
    Y = (Y + Y.T) / 2
    eigdual = np.linalg.eigvalsh(np.kron(Y, np.eye(2)) - C)
    slack = max(0, -float(eigdual[0])) + 1e-11
    Y += slack * np.eye(16)
    Fdu = float(np.trace(Y))
    np.savez(output / f"certificate_{index:02d}.npz", objective=C, primal=Jfeas, dual=Y)
    x = 1 - p
    r = abs(np.sin(2 * theta))
    Fatt = (
        (np.sqrt((1 + x**4) / 2) + x) ** 2 / 4
        + p * x * (1 + x) ** 2 / 2
        + p**4 / (8 * (1 + x**4))
        + 5 * p * p * x * x / 8
        + p * p * x**4 / (4 * (1 + x**4))
        + r * p * p * x**3 / (2 * np.sqrt(2) * np.sqrt(1 + x**4))
    )
    assert Fatt <= Fdu + 1e-10
    assert Fpr <= Fdu + 1e-10
    return dict(
        theta=theta,
        p=p,
        status=prob.status,
        q_lower=1 - Fdu,
        q_upper=1 - Fpr,
        q_attainable=1 - Fatt,
        leading_coefficient=(5 - r) / 4,
        coefficient_lower=(1 - Fdu) / p**2,
        coefficient_upper=(1 - Fpr) / p**2,
        gap=Fdu - Fpr,
        tp_residual=float(np.linalg.norm(Jfeas[0::2, 0::2] + Jfeas[1::2, 1::2] - np.eye(16), 2)),
        primal_min_eigen=float(np.linalg.eigvalsh(Jfeas)[0]),
        dual_min_eigen=float(np.linalg.eigvalsh(np.kron(Y, np.eye(2)) - C)[0]),
    )
