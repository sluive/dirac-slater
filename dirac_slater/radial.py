"""Radial eigenvalue solvers for a spherical potential V(r).

Both equations are written as a linear first-order system in x = ln r,

    d/dx (P, Q) = A(x; eps) (P, Q),

and integrated with the implicit 4th-order Adams-Moulton method, outward from
the origin to the classical turning point and inward from "infinity". The
eigenvalue is found by node counting (bisection) plus the matching correction
derived from the Wronskian-like identity of each equation.

Dirac (P = large, Q = small component, eps excludes the rest mass):
    dP/dr = -kappa/r P + (eps - V + 2c^2)/c Q
    dQ/dr =  kappa/r Q - (eps - V)/c P
Schroedinger (Q = dP/dr):
    d2P/dr2 = [l(l+1)/r^2 + 2(V - eps)] P
"""
import numpy as np

try:  # optional speed-up
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(f=None, **kw):
        return f if f is not None else (lambda g: g)


class EigenError(RuntimeError):
    pass


@njit(cache=True)
def _am4(a11, a12, a21, a22, P, Q, k):
    """Implicit Adams-Moulton 4 for the linear system y' = A y.

    Arrays are in integration order; P[0:3], Q[0:3] must be set. k = h/24
    (signed). Returns the number of the last valid point (rescaling on overflow).
    """
    n = a11.shape[0]
    fp2 = a11[0] * P[0] + a12[0] * Q[0]
    fq2 = a21[0] * P[0] + a22[0] * Q[0]
    fp1 = a11[1] * P[1] + a12[1] * Q[1]
    fq1 = a21[1] * P[1] + a22[1] * Q[1]
    fp0 = a11[2] * P[2] + a12[2] * Q[2]
    fq0 = a21[2] * P[2] + a22[2] * Q[2]
    p = P[2]
    q = Q[2]
    k9 = 9.0 * k
    for i in range(3, n):
        rp = p + k * (19.0 * fp0 - 5.0 * fp1 + fp2)
        rq = q + k * (19.0 * fq0 - 5.0 * fq1 + fq2)
        b11 = 1.0 - k9 * a11[i]
        b12 = -k9 * a12[i]
        b21 = -k9 * a21[i]
        b22 = 1.0 - k9 * a22[i]
        det = b11 * b22 - b12 * b21
        p = (b22 * rp - b12 * rq) / det
        q = (b11 * rq - b21 * rp) / det
        if abs(p) > 1e150:  # rescale everything so far to avoid overflow
            for j in range(i):
                P[j] *= 1e-150
                Q[j] *= 1e-150
            p *= 1e-150
            q *= 1e-150
            fp0 *= 1e-150
            fp1 *= 1e-150
            fq0 *= 1e-150
            fq1 *= 1e-150
        P[i] = p
        Q[i] = q
        fp2, fp1 = fp1, fp0
        fq2, fq1 = fq1, fq0
        fp0 = a11[i] * p + a12[i] * q
        fq0 = a21[i] * p + a22[i] * q
    return n


def _am4_py(a11, a12, a21, a22, P, Q, k):
    """Pure-Python version of _am4 working on lists (faster than ndarray indexing)."""
    a11 = a11.tolist(); a12 = a12.tolist(); a21 = a21.tolist(); a22 = a22.tolist()
    Pl = P.tolist(); Ql = Q.tolist()
    fp2 = a11[0] * Pl[0] + a12[0] * Ql[0]
    fq2 = a21[0] * Pl[0] + a22[0] * Ql[0]
    fp1 = a11[1] * Pl[1] + a12[1] * Ql[1]
    fq1 = a21[1] * Pl[1] + a22[1] * Ql[1]
    fp0 = a11[2] * Pl[2] + a12[2] * Ql[2]
    fq0 = a21[2] * Pl[2] + a22[2] * Ql[2]
    p, q = Pl[2], Ql[2]
    k9 = 9.0 * k
    for i in range(3, len(a11)):
        rp = p + k * (19.0 * fp0 - 5.0 * fp1 + fp2)
        rq = q + k * (19.0 * fq0 - 5.0 * fq1 + fq2)
        b11 = 1.0 - k9 * a11[i]
        b12 = -k9 * a12[i]
        b21 = -k9 * a21[i]
        b22 = 1.0 - k9 * a22[i]
        det = b11 * b22 - b12 * b21
        p = (b22 * rp - b12 * rq) / det
        q = (b11 * rq - b21 * rp) / det
        if p > 1e150 or p < -1e150:
            s = 1e-150
            Pl = [v * s for v in Pl]
            Ql = [v * s for v in Ql]
            p *= s; q *= s; fp0 *= s; fp1 *= s; fq0 *= s; fq1 *= s
        Pl[i] = p
        Ql[i] = q
        fp2, fp1 = fp1, fp0
        fq2, fq1 = fq1, fq0
        fp0 = a11[i] * p + a12[i] * q
        fq0 = a21[i] * p + a22[i] * q
    P[:] = Pl
    Q[:] = Ql


try:
    import numba  # noqa: F401
    _integrate = _am4
except ImportError:
    _integrate = _am4_py


def l_of_kappa(kappa):
    return kappa if kappa > 0 else -kappa - 1


def dirac_hydrogenic_energy(Z, n, kappa, c):
    """Exact Dirac-Coulomb energy (rest mass removed) for a point nucleus."""
    g = np.sqrt(kappa**2 - (Z / c) ** 2)
    return c**2 / np.sqrt(1.0 + (Z / c) ** 2 / (n - abs(kappa) + g) ** 2) - c**2


class _System:
    """Coefficients of d/dx (P,Q) = A (P,Q) for one equation type."""

    def __init__(self, grid, V, Z, n, l, kappa, c, relativistic):
        self.grid, self.V, self.Z = grid, V, Z
        self.n, self.l, self.kappa, self.c = n, l, kappa, c
        self.rel = relativistic
        self.nodes = n - l - 1
        r = grid.r
        # effective potential for the classical turning point
        self.veff = V + l * (l + 1) / (2.0 * r * r)

    def A(self, eps, sl):
        r = self.grid.r[sl]
        V = self.V[sl]
        if self.rel:
            c, kp = self.c, self.kappa
            a11 = np.full(r.shape, -float(kp))
            a12 = r * (eps - V + 2.0 * c * c) / c
            a21 = -r * (eps - V) / c
            a22 = np.full(r.shape, float(kp))
        else:
            l = self.l
            a11 = np.zeros_like(r)
            a12 = r.copy()
            a21 = r * (l * (l + 1) / (r * r) + 2.0 * (V - eps))
            a22 = np.zeros_like(r)
        return a11, a12, a21, a22

    def origin(self, r):
        """Regular solution near r = 0 (V ~ -Z/r)."""
        if self.rel:
            g = np.sqrt(self.kappa**2 - (self.Z / self.c) ** 2)
            P = r**g
            return P, P * self.c * (g + self.kappa) / self.Z
        l, Z = self.l, self.Z
        P = r ** (l + 1) * (1.0 - Z * r / (l + 1))
        Q = (l + 1) * r**l - Z * (l + 2) / (l + 1) * r ** (l + 1)
        return P, Q

    def lam(self, eps):
        if self.rel:
            c = self.c
            return np.sqrt(-eps * (eps + 2.0 * c * c)) / c
        return np.sqrt(-2.0 * eps)

    def tail(self, r, eps, r0):
        lam = self.lam(eps)
        P = np.exp(-lam * (r - r0))
        if self.rel:
            return P, -self.c * lam / (eps + 2.0 * self.c**2) * P
        return P, -lam * P

    def weight(self):
        """Factor w in d/dr(P Q~ - P~ Q) = w (eps - eps~) * (overlap density)."""
        return 1.0 / self.c if self.rel else 2.0

    def density(self, P, Q):
        return P * P + Q * Q if self.rel else P * P


def solve_orbital(grid, V, Z, n, l, kappa=None, c=137.0359895, relativistic=True,
                  eps_guess=None, tol=1e-12, max_iter=200):
    """Find the bound state (n, l[, kappa]) in the potential V(r).

    Returns (eps, P, Q) with int (P^2 + Q^2) dr = 1 (Dirac) or int P^2 dr = 1.
    """
    sysm = _System(grid, V, Z, n, l, kappa, c, relativistic)
    r, h, N = grid.r, grid.h, grid.n
    if relativistic:
        e_hyd = dirac_hydrogenic_energy(Z, n, kappa, c)
    else:
        e_hyd = -Z * Z / (2.0 * n * n)
    elo = 1.5 * e_hyd - 1.0
    ehi = 0.0
    eps = eps_guess if eps_guess is not None and elo < eps_guess < 0 else 0.5 * e_hyd
    w = sysm.weight()

    for _ in range(max_iter):
        # classical turning point
        inside = np.nonzero(sysm.veff < eps)[0]
        if inside.size == 0:
            elo = eps
            eps = 0.5 * (elo + ehi)
            continue
        m = min(int(inside[-1]), N - 30)
        m = max(m, 10)

        # outward
        sl = slice(0, m + 1)
        a = sysm.A(eps, sl)
        Po = np.empty(m + 1); Qo = np.empty(m + 1)
        Po[:3], Qo[:3] = sysm.origin(r[:3])
        _integrate(*a, Po, Qo, h / 24.0)
        nodes = int(np.count_nonzero(Po[1:-1] * Po[2:] < 0))  # skip origin point
        if nodes != sysm.nodes:
            if nodes > sysm.nodes:
                ehi = eps
            else:
                elo = eps
            eps = 0.5 * (elo + ehi)
            continue

        # inward, from where the solution has decayed by ~e^-45 relative to r_m
        lam = sysm.lam(eps)
        target = r[m] + 45.0 / lam
        i_inf = int(min(np.searchsorted(r, target), N - 1))
        i_inf = max(i_inf, m + 5)
        if i_inf > N - 1:
            i_inf = N - 1
        idx = np.arange(i_inf, m - 1, -1)
        a = tuple(np.ascontiguousarray(x) for x in sysm.A(eps, idx))
        Pi = np.empty(idx.size); Qi = np.empty(idx.size)
        Pi[:3], Qi[:3] = sysm.tail(r[idx[:3]], eps, r[i_inf])
        _integrate(*a, Pi, Qi, -h / 24.0)
        Pi = Pi[::-1]; Qi = Qi[::-1]  # now indices m .. i_inf
        s = Po[m] / Pi[0]
        Pi *= s; Qi *= s

        P = np.zeros(N); Q = np.zeros(N)
        P[: m + 1] = Po; Q[: m + 1] = Qo
        P[m : i_inf + 1] = Pi; Q[m : i_inf + 1] = Qi
        Q[m] = Qo[-1]
        norm = grid.integrate(sysm.density(P, Q))
        de = Po[m] * (Qo[-1] - Qi[0]) / (w * norm)

        if abs(de) < tol * max(1.0, abs(eps)):
            P /= np.sqrt(norm); Q /= np.sqrt(norm)
            return eps, P, Q
        if de > 0:
            elo = max(elo, eps)
        else:
            ehi = min(ehi, eps)
        new = eps + de
        eps = new if elo < new < ehi else 0.5 * (elo + ehi)
        if ehi - elo < tol * max(1.0, abs(eps)) * 1e-2:
            break
    raise EigenError(f"no convergence for n={n} l={l} kappa={kappa} (eps={eps:.6g})")
