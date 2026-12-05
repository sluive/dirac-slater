"""Shooting solver on a logarithmic grid: Schroedinger, Dirac and ZORA radial equations.

All three are written as a linear first-order system in x = ln r,

    d/dx (P, Q) = r * [[a, f], [g, -a]] (P, Q),

    Dirac        a = -kappa/r   f = (eps - V + 2c^2)/c   g = -(eps - V)/c
    ZORA         a = -kappa/r   f = (2c^2 - V)/c         g = -(eps - V)/c
    Schroedinger a = 0          f = 1                    g = l(l+1)/r^2 + 2(V - eps)

(eps excludes the rest mass; for ZORA and Schroedinger Q is an auxiliary function, not a
wavefunction component). The system is integrated with the implicit 4th-order
Adams-Moulton method, outward from the origin to the classical turning point and inward
from the asymptotic region. The eigenvalue is found by node counting (bisection) and the
first-order correction from the mismatch of Q at the matching point.
"""
import numpy as np
from scipy.integrate import cumulative_simpson, simpson

from .config import L_LETTERS

MODES = ("schroedinger", "dirac", "zora")


class EigenError(RuntimeError):
    """A requested bound state could not be found (usually: it is not bound)."""


# --------------------------------------------------------------------------- mesh


class LogMesh:
    """Exponential mesh r_i = r_min exp(i h). Integrals are done in x = ln r (dr = r dx)."""

    def __init__(self, r_min=1e-8, r_max=100.0, n=4801):
        self.x = np.linspace(np.log(r_min), np.log(r_max), n)
        self.h = self.x[1] - self.x[0]
        self.r = np.exp(self.x)
        self.n = n

    def integrate(self, f):
        """Integral of f(r) dr over the mesh."""
        return simpson(f * self.r, dx=self.h)

    def cumulative(self, f):
        return cumulative_simpson(f * self.r, dx=self.h, initial=0.0)

    def hartree(self, u):
        """Hartree potential of the radial density u(r) = 4 pi r^2 rho(r)."""
        inner = self.cumulative(u)
        outer = self.cumulative(u / self.r)
        return inner / self.r + (outer[-1] - outer)


# ------------------------------------------------------------------------- kernel


def _am4_kernel(a11, a12, a21, a22, P, Q, k):
    """Implicit Adams-Moulton 4 for y' = A y in integration order; k = (signed step)/24.

    P[0:3], Q[0:3] must hold starting values. The solution is rescaled on overflow.
    Written to run unchanged on NumPy arrays (numba) and on Python lists (fallback).
    """
    n = len(a11)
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
        if p > 1e150 or p < -1e150:
            s = 1e-150
            for j in range(i):
                P[j] *= s
                Q[j] *= s
            p *= s
            q *= s
            fp0 *= s
            fp1 *= s
            fq0 *= s
            fq1 *= s
        P[i] = p
        Q[i] = q
        fp2 = fp1
        fp1 = fp0
        fq2 = fq1
        fq1 = fq0
        fp0 = a11[i] * p + a12[i] * q
        fq0 = a21[i] * p + a22[i] * q
    return 0


def _integrate_lists(a11, a12, a21, a22, P, Q, k):
    Pl, Ql = P.tolist(), Q.tolist()
    _am4_kernel(a11.tolist(), a12.tolist(), a21.tolist(), a22.tolist(), Pl, Ql, k)
    P[:] = Pl
    Q[:] = Ql


try:
    from numba import njit

    _integrate_numba = njit(cache=True)(_am4_kernel)
    HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    _integrate_numba = None
    HAVE_NUMBA = False

_integrate = _integrate_numba if HAVE_NUMBA else _integrate_lists


def set_kernel(name):
    """Select the integration kernel: 'numba' or 'python' (for testing)."""
    global _integrate
    if name == "numba":
        if not HAVE_NUMBA:
            raise RuntimeError("numba is not installed")
        _integrate = _integrate_numba
    elif name == "python":
        _integrate = _integrate_lists
    else:
        raise ValueError(name)


# ------------------------------------------------------------------- exact results


def dirac_hydrogenic_energy(Z, n, kappa, c):
    """Exact Dirac-Coulomb energy (rest mass removed) for a point nucleus."""
    g = np.sqrt(kappa**2 - (Z / c) ** 2)
    return c**2 / np.sqrt(1.0 + (Z / c) ** 2 / (n - abs(kappa) + g) ** 2) - c**2


def zora_hydrogenic_energy(Z, n, kappa, c):
    """Exact ZORA energy of a hydrogen-like ion: E = 2c^2 E_D / (2c^2 + E_D)."""
    ed = dirac_hydrogenic_energy(Z, n, kappa, c)
    return 2.0 * c * c * ed / (2.0 * c * c + ed)


# ---------------------------------------------------------------------- one orbital


class _Equation:
    """Coefficients, boundary behaviour and normalisation of one radial equation."""

    def __init__(self, mesh, V, n, l, kappa, mode, c, Z, point_nucleus):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.mesh, self.V, self.n, self.l, self.kappa = mesh, V, n, l, kappa
        self.mode, self.c, self.Z = mode, c, Z
        self.z_point = Z if point_nucleus else None
        self.nodes = n - l - 1
        self.veff = V + l * (l + 1) / (2.0 * mesh.r**2)

    def coefficients(self, eps, idx):
        r, V, c = self.mesh.r[idx], self.V[idx], self.c
        if self.mode == "schroedinger":
            l = self.l
            zero = np.zeros_like(r)
            return zero, r.copy(), r * (l * (l + 1) / (r * r) + 2.0 * (V - eps)), zero
        a11 = np.full(r.shape, -float(self.kappa))
        f = (eps - V + 2.0 * c * c) if self.mode == "dirac" else (2.0 * c * c - V)
        return a11, r * f / c, -r * (eps - V) / c, -a11

    def origin(self, r, eps):
        """Regular solution at the first mesh points."""
        l, c, kp, Z = self.l, self.c, self.kappa, self.z_point
        if self.mode == "schroedinger":
            if Z is not None:  # V ~ -Z/r
                return (r ** (l + 1) * (1.0 - Z * r / (l + 1)),
                        (l + 1) * r**l - Z * (l + 2) / (l + 1) * r ** (l + 1))
            return r ** (l + 1), (l + 1) * r**l
        if Z is not None:      # point nucleus: P, Q ~ r^gamma
            g = np.sqrt(kp * kp - (Z / c) ** 2)
            P = r**g
            return P, P * c * (g + kp) / Z
        v0 = self.V[0]         # finite nucleus: V is regular at the origin
        f0 = ((eps - v0 + 2.0 * c * c) if self.mode == "dirac" else (2.0 * c * c - v0)) / c
        if kp < 0:
            return r ** (l + 1), -(eps - v0) / (c * (2 * l + 3)) * r ** (l + 2)
        return f0 / (2 * l + 1) * r ** (l + 1), r**l

    def decay(self, eps):
        if self.mode == "dirac":
            return np.sqrt(-eps * (eps + 2.0 * self.c**2)) / self.c
        return np.sqrt(-2.0 * eps)

    def tail(self, r, eps, r0):
        lam, c = self.decay(eps), self.c
        P = np.exp(-lam * (r - r0))
        if self.mode == "dirac":
            return P, -c * lam / (eps + 2.0 * c * c) * P
        if self.mode == "zora":
            return P, -lam / (2.0 * c) * P
        return P, -lam * P

    def norm_density(self, P, Q):
        return P * P + Q * Q if self.mode == "dirac" else P * P

    @property
    def weight(self):
        """w in d/dr (P Q' - P' Q) = w (eps - eps') * (norm density), for two energies."""
        return 2.0 if self.mode == "schroedinger" else 1.0 / self.c

    def bounds(self):
        """Lower bound and first guess for the eigenvalue."""
        # The bare point-nucleus level is a lower bound: screening and a finite nuclear
        # size both make the state less bound.
        Z, n, c = self.Z, self.n, self.c
        if self.mode == "schroedinger":
            e = -Z * Z / (2.0 * n * n)
        elif self.mode == "dirac":
            e = dirac_hydrogenic_energy(Z, n, self.kappa, c)
        else:
            e = zora_hydrogenic_energy(Z, n, self.kappa, c)
        return 1.5 * e - 1.0, 0.5 * e


def solve_orbital(mesh, V, Z, n, l, kappa=None, mode="dirac", c=137.0359895,
                  point_nucleus=True, eps_guess=None, tol=1e-12, max_iter=200):
    """Bound state (n, l[, kappa]) of the radial equation `mode` in the potential V(r).

    Z: nuclear charge. point_nucleus: True if V ~ -Z/r at the origin, False if V is finite
    there (finite nucleus).
    Returns (eps, P, Q), normalised to int (P^2 + Q^2) dr = 1 for Dirac and int P^2 dr = 1
    otherwise.
    """
    eq = _Equation(mesh, V, n, l, kappa, mode, c, Z, point_nucleus)
    r, h, N = mesh.r, mesh.h, mesh.n
    elo, start = eq.bounds()
    ehi = 0.0
    eps = eps_guess if eps_guess is not None and elo < eps_guess < 0.0 else start
    w = eq.weight

    for _ in range(max_iter):
        if ehi - elo < 1e-14 * max(1.0, abs(eps)):
            break
        inside = np.nonzero(eq.veff < eps)[0]
        if inside.size == 0:        # energy below the potential everywhere
            elo = eps
            eps = 0.5 * (elo + ehi)
            continue
        m = max(min(int(inside[-1]), N - 30), 10)   # classical turning point

        # outward integration, origin -> r_m
        Po = np.empty(m + 1)
        Qo = np.empty(m + 1)
        Po[:3], Qo[:3] = eq.origin(r[:3], eps)
        _integrate(*eq.coefficients(eps, slice(0, m + 1)), Po, Qo, h / 24.0)
        nodes = int(np.count_nonzero(Po[1:-1] * Po[2:] < 0.0))
        if nodes != eq.nodes:
            if nodes > eq.nodes:
                ehi = eps
            else:
                elo = eps
            eps = 0.5 * (elo + ehi)
            continue

        # inward integration, from where the tail has decayed by ~e^-45, -> r_m
        i_inf = int(min(np.searchsorted(r, r[m] + 45.0 / eq.decay(eps)), N - 1))
        i_inf = max(i_inf, m + 5)
        idx = np.arange(i_inf, m - 1, -1)
        Pi = np.empty(idx.size)
        Qi = np.empty(idx.size)
        Pi[:3], Qi[:3] = eq.tail(r[idx[:3]], eps, r[i_inf])
        _integrate(*eq.coefficients(eps, idx), Pi, Qi, -h / 24.0)
        Pi = Pi[::-1]
        Qi = Qi[::-1]
        s = Po[m] / Pi[0]
        Pi *= s
        Qi *= s

        P = np.zeros(N)
        Q = np.zeros(N)
        P[: m + 1] = Po
        Q[: m + 1] = Qo
        P[m: i_inf + 1] = Pi
        Q[m + 1: i_inf + 1] = Qi[1:]
        norm = mesh.integrate(eq.norm_density(P, Q))
        de = Po[m] * (Qo[m] - Qi[0]) / (w * norm)   # first-order eigenvalue correction

        if abs(de) < tol * max(1.0, abs(eps)):
            s = 1.0 / np.sqrt(norm)
            return eps, P * s, Q * s
        if de > 0.0:
            elo = max(elo, eps)
        else:
            ehi = min(ehi, eps)
        new = eps + de
        eps = new if elo < new < ehi else 0.5 * (elo + ehi)

    label = f"{n}{L_LETTERS[l]}" + ("" if kappa is None else f" (kappa={kappa})")
    raise EigenError(f"no bound {label} state in this potential (search ended at eps={eps:.3g})")


# ------------------------------------------------------------------------- backend


class ShootingBackend:
    """Orbital solver used by the SCF driver. hamiltonian: 'schroedinger', 'dirac', 'zora'."""

    name = "shooting"

    def __init__(self, nucleus, hamiltonian="dirac", c=137.0359895, mesh=None):
        if hamiltonian not in MODES:
            raise ValueError(f"the shooting solver supports {MODES}, not {hamiltonian!r}")
        self.nucleus, self.hamiltonian, self.c = nucleus, hamiltonian, c
        self.mesh = mesh or LogMesh(r_min=min(1e-8, 1e-6 / nucleus.Z))
        self.r = self.mesh.r
        self.vnuc = nucleus.potential(self.r)

    integrate = property(lambda self: self.mesh.integrate)
    hartree = property(lambda self: self.mesh.hartree)

    def solve(self, v_el, orbitals, use_guess=True):
        """Solve all orbitals in the potential V_nuc + v_el; fills eps, P, Q in place."""
        V = self.vnuc + v_el
        mode, c = self.hamiltonian, self.c
        for o in orbitals:
            eps, P, Q = solve_orbital(self.mesh, V, self.nucleus.Z, o.n, o.l, o.kappa, mode, c,
                                      self.nucleus.is_point,
                                      eps_guess=o.eps if use_guess else None)
            o.eps, o.P = eps, P
            if mode == "dirac":
                o.Q = Q
            elif mode == "zora":   # scaled ZORA: eps / (1 + <Q|Q>), Q = c/(2c^2-V) (d/dr + kappa/r) P
                o.Q = None
                o.eps_scaled = eps / (1.0 + self.mesh.integrate(Q * Q))
            else:
                o.Q = None
