"""Self-consistent spherical atom: Dirac-Slater (relativistic) or Schroedinger-LDA."""
from dataclasses import dataclass, field
import re
import numpy as np

from .grid import RadialGrid
import warnings

from .radial import solve_orbital, EigenError
from . import xc as xcmod

C_LIGHT = 137.0359895  # 1/alpha (CODATA 1986), as used by the NIST atomic reference data

SYMBOLS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce "
    "Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn "
    "Fr Ra Ac Th Pa U"
).split()
L_LETTERS = "spdfg"
_CORES = {"He": 2, "Ne": 10, "Ar": 18, "Kr": 36, "Xe": 54, "Rn": 86}
_MADELUNG = sorted(
    [(n, l) for n in range(1, 8) for l in range(0, min(n, 4))], key=lambda t: (t[0] + t[1], t[0])
)
# ground-state configurations that differ from the Madelung order (valence part only)
_EXCEPTIONS = {
    24: "[Ar] 3d5 4s1", 29: "[Ar] 3d10 4s1", 41: "[Kr] 4d4 5s1", 42: "[Kr] 4d5 5s1",
    44: "[Kr] 4d7 5s1", 45: "[Kr] 4d8 5s1", 46: "[Kr] 4d10", 47: "[Kr] 4d10 5s1",
    57: "[Xe] 5d1 6s2", 58: "[Xe] 4f1 5d1 6s2", 64: "[Xe] 4f7 5d1 6s2",
    78: "[Xe] 4f14 5d9 6s1", 79: "[Xe] 4f14 5d10 6s1",
    89: "[Rn] 6d1 7s2", 90: "[Rn] 6d2 7s2", 91: "[Rn] 5f2 6d1 7s2", 92: "[Rn] 5f3 6d1 7s2",
}


def _madelung(nelec):
    shells = {}
    for n, l in _MADELUNG:
        if nelec <= 0:
            break
        k = min(nelec, 4 * l + 2)
        shells[(n, l)] = k
        nelec -= k
    return shells


def parse_config(config):
    """'[Xe] 4f14 5d9 6s1' -> {(n, l): occupation}. Occupations may be fractional."""
    shells = {}
    for tok in config.split():
        m = re.fullmatch(r"\[(\w+)\]", tok)
        if m:
            shells.update(_madelung(_CORES[m.group(1)]))
            continue
        m = re.fullmatch(r"(\d)([spdfg])([\d.]+)", tok)
        if not m:
            raise ValueError(f"cannot parse configuration token {tok!r}")
        shells[(int(m.group(1)), L_LETTERS.index(m.group(2)))] = float(m.group(3))
    return shells


def ground_config(Z):
    if Z in _EXCEPTIONS:
        return parse_config(_EXCEPTIONS[Z])
    return {k: float(v) for k, v in _madelung(Z).items()}


@dataclass
class Orbital:
    n: int
    l: int
    kappa: int | None
    occ: float
    eps: float = 0.0
    P: np.ndarray = field(default=None, repr=False)
    Q: np.ndarray = field(default=None, repr=False)

    @property
    def label(self):
        s = f"{self.n}{L_LETTERS[self.l]}"
        if self.kappa is None:
            return s
        return f"{s}{2 * abs(self.kappa) - 1}/2"


def build_orbitals(shells, relativistic, split="statistical"):
    """Turn {(n,l): occ} into orbitals; relativistic shells split into j = l -/+ 1/2.

    split='statistical': occupations proportional to 2j+1 (NIST convention).
    split='jj': fill j = l-1/2 first.
    """
    orbs = []
    for (n, l), occ in sorted(shells.items()):
        if not relativistic:
            orbs.append(Orbital(n, l, None, occ))
            continue
        if l == 0:
            orbs.append(Orbital(n, 0, -1, occ))
            continue
        cap_lo, cap_hi = 2 * l, 2 * l + 2  # j = l-1/2 (kappa = l), j = l+1/2 (kappa = -l-1)
        if split == "statistical":
            o_lo = occ * cap_lo / (4 * l + 2)
        elif split == "jj":
            o_lo = min(occ, cap_lo)
        else:
            raise ValueError(split)
        orbs.append(Orbital(n, l, l, o_lo))
        orbs.append(Orbital(n, l, -l - 1, occ - o_lo))
    return orbs


def thomas_fermi_potential(Z, r):
    """Approximate Thomas-Fermi potential of a neutral atom (starting guess)."""
    x = r * (128.0 / (9.0 * np.pi**2)) ** (1.0 / 3.0) * Z ** (1.0 / 3.0)
    s = np.sqrt(x)
    phi = 1.0 / (1 + 0.02747 * s + 1.243 * x - 0.1486 * x * s + 0.2302 * x**2
                 + 0.007298 * x**2 * s + 0.006944 * x**3)
    return -Z * phi / r - 1e-30


@dataclass
class AtomResult:
    Z: int
    orbitals: list
    energies: dict
    grid: RadialGrid
    V: np.ndarray
    rho: np.ndarray
    iterations: int
    converged: bool

    def table(self):
        lines = [f"{'orbital':>9} {'occ':>8} {'eps (Ha)':>18}"]
        for o in self.orbitals:
            lines.append(f"{o.label:>9} {o.occ:8.4f} {o.eps:18.9f}")
        lines.append("")
        for k, v in self.energies.items():
            lines.append(f"{k:>9} {v:18.9f}")
        return "\n".join(lines)


def solve_atom(Z, config=None, relativistic=True, alpha=2.0 / 3.0, correlation=True,
               relativistic_xc=True, latter=False, c=C_LIGHT, split="statistical",
               grid=None, tol=1e-9, max_iter=200, mix=0.3, diis=8, verbose=False):
    """Self-consistent field for a spherical atom.

    relativistic     : Dirac radial equation (True) or Schroedinger (False).
    alpha            : Slater X-alpha parameter (2/3 = Dirac/LDA exchange).
    correlation      : add VWN correlation.
    relativistic_xc  : MacDonald-Vosko correction to exchange (only if relativistic).
    latter           : Latter tail correction, V >= -(Z-N+1)/r (classic Herman-Skillman).
    config           : e.g. '[Xe] 4f14 5d9 6s1'; default = ground state.
    """
    grid = grid or RadialGrid()
    r = grid.r
    shells = parse_config(config) if isinstance(config, str) else (config or ground_config(Z))
    orbs = build_orbitals(shells, relativistic, split)
    nelec = sum(o.occ for o in orbs)
    cx = c if (relativistic and relativistic_xc) else None

    # Thomas-Fermi start with a Coulomb tail -(Z-N+1)/r, so that every occupied shell is
    # bound in the first iteration (bare TF binds no outer p/d/f shell for e.g. B, Sc, La).
    V_in = np.minimum(thomas_fermi_potential(Z, r), -max(Z - nelec + 1.0, 1.0) / r)
    hist_x, hist_r = [], []
    e_old = 0.0
    energies = {}
    converged = False
    last_good = None  # (V_in, residual) of the last iteration whose orbitals all solved

    for it in range(1, max_iter + 1):
        u = np.zeros_like(r)
        try:
            for o in orbs:
                o.eps, o.P, o.Q = solve_orbital(grid, V_in, Z, o.n, o.l, o.kappa, c=c,
                                                relativistic=relativistic,
                                                eps_guess=o.eps if it > 1 else None)
                u += o.occ * (o.P**2 + (o.Q**2 if relativistic else 0.0))
        except EigenError:
            # DIIS extrapolated into a potential where a shell is unbound: drop the history
            # and take a short linear step from the last good potential instead.
            if last_good is None or last_good[2] < 1e-3:
                raise
            V_good, res_good, step = last_good
            step *= 0.5
            last_good = (V_good, res_good, step)
            hist_x, hist_r = [], []
            V_in = V_good + step * res_good / r
            if verbose:
                print(f"it {it:3d}  unbound shell, retrying with linear step {step:.3g}")
            continue
        rho = u / (4.0 * np.pi * r * r)
        VH = grid.hartree(u)
        exc, vxc = xcmod.lda(rho, alpha=alpha, correlation=correlation, c=cx)
        V_out = -Z / r + VH + vxc
        if latter:
            V_out = np.minimum(V_out, -(Z - nelec + 1.0) / r)

        # energies (evaluated with the orbitals of V_in)
        e_band = sum(o.occ * o.eps for o in orbs)
        e_kin = e_band - grid.integrate(u * V_in)
        e_en = grid.integrate(u * (-Z / r))
        e_h = 0.5 * grid.integrate(u * VH)
        e_xc = grid.integrate(u * exc)
        e_tot = e_kin + e_en + e_h + e_xc
        energies = {"Etot": e_tot, "Ekin": e_kin, "Ecoul": e_h, "Eenuc": e_en, "Exc": e_xc}

        res = r * (V_out - V_in)
        err = np.max(np.abs(res))
        if verbose:
            print(f"it {it:3d}  Etot {e_tot:20.10f}  dE {e_tot - e_old:10.2e}  |r dV| {err:9.2e}")
        if err < tol * 10 * Z ** 0.5 and abs(e_tot - e_old) < tol:
            converged = True
            break
        e_old = e_tot
        last_good = (V_in, res, mix)

        # Pulay/DIIS mixing on r*V
        xin = r * V_in
        hist_x.append(xin); hist_r.append(res)
        hist_x, hist_r = hist_x[-diis:], hist_r[-diis:]
        k = len(hist_r)
        if k > 1:
            B = np.empty((k + 1, k + 1))
            B[-1, :] = B[:, -1] = -1.0
            B[-1, -1] = 0.0
            for i in range(k):
                for j in range(k):
                    B[i, j] = np.dot(hist_r[i], hist_r[j])
            rhs = np.zeros(k + 1); rhs[-1] = -1.0
            try:
                cvec = np.linalg.solve(B, rhs)[:k]
                xbar = sum(ci * xi for ci, xi in zip(cvec, hist_x))
                rbar = sum(ci * ri for ci, ri in zip(cvec, hist_r))
                xnew = xbar + mix * rbar
            except np.linalg.LinAlgError:
                xnew = xin + mix * res
        else:
            xnew = xin + mix * res
        V_in = xnew / r

    if not converged:
        warnings.warn(f"Z={Z}: SCF not converged after {max_iter} iterations", RuntimeWarning)
    return AtomResult(Z, orbs, energies, grid, V_in, rho, it, converged)
