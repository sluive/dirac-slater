"""Eigensolver with high relative accuracy for strongly graded matrices.

The B-spline matrices span many orders of magnitude (kinetic energies from ~1e-4 to
~1e22 Ha). LAPACK's symmetric eigensolvers are accurate relative to the *largest*
eigenvalue only, which destroys the small ones. One-sided Jacobi (Hestenes) on a
column-scaled factor keeps every eigenvalue accurate to its own size
(Demmel & Veselic, SIAM J. Matrix Anal. Appl. 13, 1204 (1992)).
"""
import numpy as np
from scipy.linalg import cholesky, solve_triangular


def _jacobi_kernel(Y, V, tol, max_sweeps):
    """Orthogonalise the rows of Y by plane rotations; the same rotations are applied to V.

    Runs unchanged under numba and as plain NumPy code.
    """
    n = Y.shape[0]
    for sweep in range(max_sweeps):
        rotations = 0
        for i in range(n - 1):
            for j in range(i + 1, n):
                g = np.dot(Y[i], Y[j])
                a = np.dot(Y[i], Y[i])
                b = np.dot(Y[j], Y[j])
                if g * g <= tol * tol * a * b:
                    continue
                zeta = (b - a) / (2.0 * g)
                t = 1.0 / (abs(zeta) + np.sqrt(1.0 + zeta * zeta))
                if zeta < 0.0:
                    t = -t
                c = 1.0 / np.sqrt(1.0 + t * t)
                s = c * t
                yi = Y[i].copy()
                Y[i] = c * yi - s * Y[j]
                Y[j] = s * yi + c * Y[j]
                vi = V[i].copy()
                V[i] = c * vi - s * V[j]
                V[j] = s * vi + c * V[j]
                rotations += 1
        if rotations == 0:
            return sweep
    return -1


try:
    from numba import njit

    _jacobi = njit(cache=True)(_jacobi_kernel)
except ImportError:  # pragma: no cover
    _jacobi = _jacobi_kernel


def eigh_graded(T, S, chol_S=None):
    """All eigenpairs of T c = t S c for symmetric positive definite, graded T and S.

    Returns (t, C) with C^T S C = 1 and C^T T C = diag(t), t ascending. With S = L L^T and
    T = M M^T the eigenvalues are the squared singular values of M^T L^-T, whose columns
    carry the grading; they are found by one-sided Jacobi.
    """
    L = cholesky(S, lower=True) if chol_S is None else chol_S
    M = cholesky(T, lower=True)
    Y = np.ascontiguousarray(solve_triangular(L, M, lower=True))   # rows of Y = columns of M^T L^-T
    V = np.eye(Y.shape[0])
    if _jacobi(Y, V, 1e-15, 60) < 0:
        raise np.linalg.LinAlgError("Jacobi iteration did not converge")
    t = np.einsum("ij,ij->i", Y, Y)
    order = np.argsort(t)
    C = solve_triangular(L.T, V[order].T, lower=False)
    return t[order], C
