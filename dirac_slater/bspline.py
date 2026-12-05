"""Matrix (basis-set) solver: B-splines on an exponential knot sequence.

The large component is expanded in B-splines pi_i(r); for the relativistic Hamiltonians
the small component uses the kinetically balanced functions D pi_i / (2c), with
D = d/dr + kappa/r (restricted kinetic balance). With

    S_ij = <pi_i|pi_j>         T_ij = 1/2 <D pi_i|D pi_j>
    V_ij = <pi_i|V|pi_j>       W_ij = <D pi_i|V|D pi_j>

the radial equations become generalised symmetric eigenvalue problems:

    Schroedinger  (T_l + V) c = eps S c
    Dirac         [[V, T], [T, W/4c^2 - T]] (cL, cS) = eps [[S, 0], [0, T/2c^2]] (cL, cS)
    ZORA          (T[2c^2/(2c^2 - V)] + V) c = eps S c       (T with a weight function)
    X2C           exact decoupling of the Dirac matrix for the bare nucleus; the electronic
                  potential is added untransformed (one-electron X2C).
    amfX2C        X2C with an atomic mean-field picture-change correction: the converged
                  four-component Kohn-Sham matrix of a reference state is decoupled exactly,
                  and only the change of the electronic potential relative to that
                  reference is added untransformed (see BSplineBackend.set_reference).
    DKH1, DKH2    Douglas-Kroll-Hess decoupling to first / second order in the nuclear
                  potential, evaluated in the eigenbasis of p^2 (Hess); the electronic
                  potential is added untransformed.

Every diagonalisation gives all states of one symmetry at once.

Numerical note: the knots span many orders of magnitude, so the matrices are strongly
graded (kinetic energies from ~1 to ~1e14 Ha). Bound states are therefore computed by
shift-and-invert, which gives them full relative accuracy; LAPACK's partial-spectrum
drivers are only accurate relative to the largest eigenvalue.
"""
import numpy as np
from numpy.polynomial import legendre
from scipy.interpolate import BSpline
from scipy.linalg import cholesky, eigh, lu_factor, lu_solve

from .config import l_of_kappa
from .linalg import eigh_graded
from .shooting import EigenError, dirac_hydrogenic_energy, zora_hydrogenic_energy

HAMILTONIANS = ("schroedinger", "dirac", "zora", "x2c", "amfx2c", "dkh1", "dkh2")
DECOUPLED = ("x2c", "amfx2c", "dkh1", "dkh2")   # two-component Hamiltonians built once per symmetry


def lowest_states(H, M, sigma, nstates, chol=None):
    """The `nstates` eigenpairs of H x = eps M x just above the shift sigma.

    Solves L^T (H - sigma M)^-1 L y = mu y with M = L L^T; eps = sigma + 1/mu.
    Eigenvectors are M-normalised.
    """
    L = cholesky(M, lower=True) if chol is None else chol
    Y = lu_solve(lu_factor(H - sigma * M), L)
    A = L.T @ Y
    mu, y = eigh(0.5 * (A + A.T))
    mu, y = mu[::-1][:nstates], y[:, ::-1][:, :nstates]
    if np.any(mu <= 0.0):
        raise EigenError("fewer states above the shift than requested")
    return sigma + 1.0 / mu, (Y @ y) / mu


class SplineMesh:
    """Exponentially spaced breakpoints with Gauss-Legendre points in each interval.

    r_first : first breakpoint after the origin.
    ratio   : growth factor of successive intervals (approximately; adjusted to hit r_max).
    order   : B-spline order k (polynomial degree k-1).
    """

    def __init__(self, r_first=1e-6, r_max=100.0, ratio=1.2, order=10, nquad=None):
        n = int(np.ceil(np.log(r_max / r_first) / np.log(ratio)))
        self.breaks = np.concatenate(([0.0], np.geomspace(r_first, r_max, n + 1)))
        self.order = order
        self.nquad = nquad or order + 6
        xi, wi = legendre.leggauss(self.nquad)
        a, b = self.breaks[:-1, None], self.breaks[1:, None]
        self.half = 0.5 * (b - a)                                   # (nint, 1)
        self.r = (0.5 * (a + b) + self.half * xi).ravel()
        self.w = (self.half * wi).ravel()
        # Cq[m, j]: integral of the j-th Lagrange polynomial from -1 to node m, so that
        # running integrals at the nodes are exact for polynomials of degree nquad-1.
        nq = self.nquad
        vander = legendre.legvander(xi, nq - 1)
        pn = legendre.legvander(xi, nq)                              # P_0 .. P_nq at nodes
        ints = np.empty((nq, nq))
        ints[:, 0] = xi + 1.0
        for k in range(1, nq):
            ints[:, k] = (pn[:, k + 1] - pn[:, k - 1]) / (2 * k + 1)
        self._cq = ints @ np.linalg.inv(vander)

    def integrate(self, f):
        return float(np.dot(self.w, f))

    def cumulative(self, f):
        """Running integral of f from 0 to every mesh point."""
        fe = f.reshape(-1, self.nquad)
        totals = (fe * self.w.reshape(-1, self.nquad)).sum(axis=1)
        start = np.concatenate(([0.0], np.cumsum(totals)[:-1]))
        return (start[:, None] + self.half * (fe @ self._cq.T)).ravel()

    def total(self, f):
        return float(np.dot(self.w, f))

    def hartree(self, u):
        inner = self.cumulative(u)
        g = u / self.r
        return inner / self.r + (self.total(g) - self.cumulative(g))

    def basis(self, drop_first=1):
        """Values and first derivatives of the B-splines at the mesh points.

        The first `drop_first` splines (non-zero value / slope at the origin) and the last
        one (non-zero at r_max) are removed, so every function vanishes at both ends.
        """
        k = self.order
        t = np.concatenate(([0.0] * (k - 1), self.breaks, [self.breaks[-1]] * (k - 1)))
        nb = len(t) - k
        spl = BSpline(t, np.eye(nb), k - 1)
        keep = slice(drop_first, nb - 1)
        return spl(self.r)[:, keep], spl.derivative(1)(self.r)[:, keep]


class BSplineBackend:
    """Orbital solver used by the SCF driver (see module docstring)."""

    name = "bspline"

    def __init__(self, nucleus, hamiltonian="dirac", c=137.0359895, mesh=None):
        if hamiltonian not in HAMILTONIANS:
            raise ValueError(f"hamiltonian must be one of {HAMILTONIANS}")
        self.nucleus, self.hamiltonian, self.c = nucleus, hamiltonian, c
        if mesh is None:
            if not nucleus.is_point:
                r_first = nucleus.rms / 10.0      # solutions are analytic inside the nucleus
            elif hamiltonian == "schroedinger":
                r_first = 1e-5 / nucleus.Z
            else:
                # Point nucleus: the relativistic solutions behave as r^gamma with
                # non-integer gamma, so the knots have to start very close to the origin.
                r_first = 1e-10
            mesh = SplineMesh(r_first=r_first)
        self.mesh = mesh
        self.r, self.w = mesh.r, mesh.w
        self.vnuc = nucleus.potential(self.r)
        B, dB = mesh.basis()
        norm = 1.0 / np.sqrt(np.einsum("qi,q,qi->i", B, self.w, B))
        self._B, self._dB = B * norm, dB * norm
        self._blocks = {}    # per kappa (or l): basis and potential-independent matrices
        self._v_ref4c = self._v_ref2c = None   # amfX2C reference potentials

    integrate = property(lambda self: self.mesh.integrate)
    hartree = property(lambda self: self.mesh.hartree)

    def _mat(self, F, weight):
        w = self.w if weight is None else self.w * weight
        M = F.T @ (F * w[:, None])
        return 0.5 * (M + M.T)

    # ------------------------------------------------------------- fixed matrices

    def _block(self, key):
        """Basis and potential-independent matrices for one symmetry.

        key is kappa, or l for Schroedinger. With a point nucleus W = <D pi|V|D pi> is
        finite only if D pi = O(r) at the origin: the spline linear in r is allowed for
        kappa = -1 (D r = 0) and has to be removed for every other kappa.
        """
        if key in self._blocks:
            return self._blocks[key]
        ham, Z, c = self.hamiltonian, self.nucleus.Z, self.c
        rel = ham != "schroedinger"
        first = 1 if (rel and self.nucleus.is_point and key != -1) else 0
        B, dB = self._B[:, first:], self._dB[:, first:]
        blk = {"B": B, "n": B.shape[1], "S": self._mat(B, None)}
        l = l_of_kappa(key) if rel else key
        if rel:
            blk["D"] = dB + key * B / self.r[:, None]
            blk["T"] = 0.5 * self._mat(blk["D"], None)
        else:
            blk["T"] = 0.5 * self._mat(dB, None) + 0.5 * l * (l + 1) * self._mat(B, 1.0 / self.r**2)
        # Shift below the lowest state of this symmetry: the bare point-nucleus level is a
        # lower bound, since screening and a finite nucleus only make states less bound.
        if ham == "schroedinger":
            e0 = -Z * Z / (2.0 * (l + 1) ** 2)
        elif ham == "zora":
            e0 = zora_hydrogenic_energy(Z, l + 1, key, c)
        else:
            e0 = dirac_hydrogenic_energy(Z, l + 1, key, c)
        blk["sigma"] = 1.2 * e0 - 0.5
        if ham == "dirac":
            n = blk["n"]
            M = np.zeros((2 * n, 2 * n))
            M[:n, :n] = blk["S"]
            M[n:, n:] = blk["T"] / (2.0 * c * c)
            blk["M"], blk["cholM"] = M, cholesky(M, lower=True)
        else:
            blk["cholS"] = cholesky(blk["S"], lower=True)
        if ham == "x2c":
            blk["h"] = self._x2c(blk, self.vnuc)
        elif ham == "amfx2c":
            if self._v_ref4c is None:
                raise RuntimeError("amfx2c needs a reference: call set_reference first")
            blk["hF"] = self._x2c(blk, self.vnuc + self._v_ref4c)
            if self._v_ref2c is not None:
                blk["h"] = blk["hF"] - self._mat(B, self._v_ref2c)
        elif ham in ("dkh1", "dkh2"):
            blk["h"] = self._dkh(blk, self.vnuc, order=int(ham[-1]))
            # DKH levels can lie below the Dirac ones, so take the shift from the
            # decoupled Hamiltonian itself.
            blk["sigma"] = 1.2 * min(eigh(blk["h"], blk["S"], eigvals_only=True)[0], e0) - 0.5
        self._blocks[key] = blk
        return blk

    def _dirac_matrix(self, blk, V):
        n, c2 = blk["n"], self.c**2
        T = blk["T"]
        H = np.empty((2 * n, 2 * n))
        H[:n, :n] = self._mat(blk["B"], V)
        H[:n, n:] = H[n:, :n] = T
        H[n:, n:] = self._mat(blk["D"], V) / (4.0 * c2) - T
        return H

    def _x2c(self, blk, V):
        """One-electron X2C Hamiltonian (in the pi basis, metric S) for the potential V."""
        n, c2 = blk["n"], self.c**2
        S, T = blk["S"], blk["T"]
        M = np.zeros((2 * n, 2 * n))
        M[:n, :n] = S
        M[n:, n:] = T / (2.0 * c2)
        C = eigh(self._dirac_matrix(blk, V), M)[1][:, n:]      # positive-energy solutions
        X = np.linalg.solve(C[:n].T, C[n:].T).T                # C_S = X C_L
        s_val, s_vec = np.linalg.eigh(S)
        s_half = (s_vec * np.sqrt(s_val)) @ s_vec.T
        s_inv_half = (s_vec / np.sqrt(s_val)) @ s_vec.T
        s_tilde = S + X.T @ (T / (2.0 * c2)) @ X
        m_val, m_vec = np.linalg.eigh(s_inv_half @ s_tilde @ s_inv_half)
        R = s_inv_half @ ((m_vec / np.sqrt(m_val)) @ m_vec.T) @ s_half   # renormalisation
        Vm, W = self._mat(blk["B"], V), self._mat(blk["D"], V)
        h = Vm + T @ X + X.T @ T + X.T @ (W / (4.0 * c2) - T) @ X
        h = R.T @ h @ R
        return 0.5 * (h + h.T)

    def set_reference(self, v_ref4c, orbitals, potential_of_density):
        """Set up the atomic mean-field correction from a four-component reference.

        v_ref4c: electronic potential of the converged 4c reference calculation (on this
        mesh). orbitals: the reference orbitals (n, kappa, occ). potential_of_density:
        function u(r) -> Hartree + xc potential. Returns the reference density rho~ (as u).

        With F = X2C[V_nuc + v_ref4c] (the decoupled reference Kohn-Sham matrix, whose
        spectrum is the four-component one) and rho~ the two-component density of its
        occupied states, the Hamiltonian for any other density rho is

            H[rho] = F + <pi| v[rho] - v[rho~] |pi>.

        For the reference state itself H = F: the four-component orbital energies are
        reproduced exactly. This equals h(1e-X2C) + v[rho] + Delta with the correction
        Delta = F - h(1e-X2C) - v[rho~], the two-electron picture-change term of amfX2C
        (Knecht, Repisky, Jensen, Saue, J. Chem. Phys. 157, 114106 (2022)).
        """
        self._blocks, self._v_ref4c, self._v_ref2c = {}, v_ref4c, None
        u = np.zeros_like(self.r)
        groups = {}
        for o in orbitals:
            groups.setdefault(o.kappa, []).append(o)
        for kappa, orbs in groups.items():
            blk, l = self._block(kappa), l_of_kappa(kappa)
            nstates = max(o.n for o in orbs) - l
            _, C = lowest_states(blk["hF"], blk["S"], blk["sigma"], nstates, blk["cholS"])
            P = blk["B"] @ C
            for o in orbs:
                u += o.occ * P[:, o.n - l - 1] ** 2
        self._v_ref2c = potential_of_density(u)
        for blk in self._blocks.values():
            blk["h"] = blk["hF"] - self._mat(blk["B"], self._v_ref2c)
        return u

    def _dkh(self, blk, V, order):
        """Douglas-Kroll-Hess Hamiltonian of order 1 or 2 (in the pi basis, metric S).

        In the eigenbasis of p^2 = 2T, with E = c sqrt(p^2 + c^2), A = sqrt((E + c^2)/2E),
        K = c/(E + c^2), and R = K sigma.p:

            h1 = E - c^2 + A (V + R V R) A
            h2 = h1 - 1/2 (w o + o w),   o = A [R, V] A,   w_kl = o_kl / (E_k + E_l)

        Products with sigma.p reduce to the matrix W = <D pi|V|D pi> ("pVp") and factors p^2.
        """
        c2 = self.c**2
        S = blk["S"]
        t, C = eigh_graded(blk["T"], S, blk["cholS"])  # C^T S C = 1, C^T T C = diag(p^2/2)
        p2 = 2.0 * t
        root = np.sqrt(1.0 + p2 / c2)
        E = c2 * root
        A = np.sqrt((E + c2) / (2.0 * E))
        K = self.c / (E + c2)
        Vp = C.T @ self._mat(blk["B"], V) @ C
        Wp = C.T @ self._mat(blk["D"], V) @ C
        col, row = (lambda d: d[:, None]), (lambda d: d[None, :])
        h = np.diag(p2 / (1.0 + root)) + col(A) * (Vp + col(K) * Wp * row(K)) * row(A)
        if order >= 2:
            den = col(E) + row(E)
            Vt, Wt = Vp / den, Wp / den
            A2 = A * A
            KWt = col(K) * Wt
            WK = Wp * row(K)
            m = (KWt @ (col(A2 * K) * Vp) - KWt @ (col(A2 / p2) * WK)
                 - Vt @ (col(A2 * K * K * p2) * Vp) + Vt @ (col(A2 * K) * WK))
            m = col(A) * m * row(A)                   # = w o;  o w is its transpose
            h -= 0.5 * (m + m.T)
        SC = S @ C
        h = SC @ h @ SC.T
        return 0.5 * (h + h.T)

    # ---------------------------------------------------------------- eigenstates

    def eigenstates(self, V_total, v_el, key, nstates):
        """Lowest `nstates` electronic states of one symmetry.

        Returns (eps, P, Q, qq): P, Q are (npoints, nstates) arrays (Q is None unless
        Dirac); qq holds <Q|Q> for scaled ZORA, else None.
        """
        ham, c = self.hamiltonian, self.c
        blk = self._block(key)
        B, sigma = blk["B"], blk["sigma"]
        if ham == "dirac":
            n = blk["n"]
            eps, C = lowest_states(self._dirac_matrix(blk, V_total), blk["M"], sigma, nstates,
                                   blk["cholM"])
            return eps, B @ C[:n], blk["D"] @ C[n:] / (2.0 * c), None
        if ham == "schroedinger":
            H = blk["T"] + self._mat(B, V_total)
        elif ham in DECOUPLED:
            H = blk["h"] + self._mat(B, v_el)
        else:   # zora
            kfac = 2.0 * c * c / (2.0 * c * c - V_total)
            H = 0.5 * self._mat(blk["D"], kfac) + self._mat(B, V_total)
        eps, C = lowest_states(H, blk["S"], sigma, nstates, blk["cholS"])
        if ham != "zora":
            return eps, B @ C, None, None
        small = (blk["D"] @ C) * (kfac / (2.0 * c))[:, None]
        return eps, B @ C, None, np.einsum("q,qi,qi->i", self.w, small, small)

    def solve(self, v_el, orbitals, use_guess=True):
        V = self.vnuc + v_el
        groups = {}
        for o in orbitals:
            groups.setdefault(o.l if o.kappa is None else o.kappa, []).append(o)
        for key, orbs in groups.items():
            l = key if self.hamiltonian == "schroedinger" else l_of_kappa(key)
            nstates = max(o.n for o in orbs) - l
            eps, P, Q, qq = self.eigenstates(V, v_el, key, nstates)
            for o in orbs:
                i = o.n - l - 1
                if eps[i] >= 0.0:
                    raise EigenError(f"no bound {o.label} state in this potential")
                o.eps, o.P = float(eps[i]), P[:, i]
                o.Q = None if Q is None else Q[:, i]
                if qq is not None:
                    o.eps_scaled = float(eps[i] / (1.0 + qq[i]))
