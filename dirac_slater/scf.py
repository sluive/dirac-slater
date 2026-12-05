"""Self-consistent field for a spherical atom, independent of the orbital solver."""
from dataclasses import dataclass, field
import warnings

import numpy as np

from . import xc as xcmod
from .config import build_orbitals, ground_config, parse_config
from .constants import C_LIGHT
from .nucleus import make_nucleus
from .shooting import EigenError, ShootingBackend

HAMILTONIANS = ("schroedinger", "dirac", "zora", "x2c", "amfx2c", "dkh1", "dkh2")
DECOUPLED = ("x2c", "amfx2c", "dkh1", "dkh2")   # matrix-defined; need the B-spline solver


def thomas_fermi_screening(Z, r):
    """Electronic part r-dependence Z (1 - phi(r)) / r of the neutral Thomas-Fermi atom."""
    x = r * (128.0 / (9.0 * np.pi**2)) ** (1.0 / 3.0) * Z ** (1.0 / 3.0)
    s = np.sqrt(x)
    phi = 1.0 / (1 + 0.02747 * s + 1.243 * x - 0.1486 * x * s + 0.2302 * x**2
                 + 0.007298 * x**2 * s + 0.006944 * x**3)
    return Z * (1.0 - phi) / r


@dataclass
class AtomResult:
    Z: float
    hamiltonian: str
    method: str
    nucleus: object
    orbitals: list
    energies: dict
    converged: bool
    iterations: int
    r: np.ndarray = field(repr=False)       # mesh points of the solver
    rho: np.ndarray = field(repr=False)     # electron density at r
    v_el: np.ndarray = field(repr=False)    # Hartree + xc potential at r
    v_nuc: np.ndarray = field(repr=False)   # nuclear potential at r
    backend: object = field(repr=False, default=None)

    def orbital(self, label):
        for o in self.orbitals:
            if o.label == label:
                return o
        raise KeyError(label)

    def expect(self, label, power):
        """<r^power> of one orbital."""
        o = self.orbital(label)
        return self.backend.integrate(o.density * self.r**power)

    def table(self):
        zora = self.hamiltonian == "zora"
        head = f"{'orbital':>9} {'occ':>8} {'eps (Ha)':>18}" + (f" {'scaled eps':>18}" if zora else "")
        lines = [head]
        for o in self.orbitals:
            line = f"{o.label:>9} {o.occ:8.4f} {o.eps:18.9f}"
            lines.append(line + (f" {o.eps_scaled:18.9f}" if zora else ""))
        lines.append("")
        lines += [f"{k:>12} {v:18.9f}" for k, v in self.energies.items()]
        return "\n".join(lines)

    def save(self, path):
        """Write mesh, density, potentials and orbitals to a NumPy .npz file."""
        data = dict(Z=self.Z, hamiltonian=self.hamiltonian, nucleus=self.nucleus.name,
                    r=self.r, rho=self.rho, v_el=self.v_el, v_nuc=self.v_nuc,
                    labels=[o.label for o in self.orbitals],
                    occ=[o.occ for o in self.orbitals], eps=[o.eps for o in self.orbitals],
                    P=np.array([o.P for o in self.orbitals]))
        if self.orbitals[0].Q is not None:
            data["Q"] = np.array([o.Q for o in self.orbitals])
        data.update({k: v for k, v in self.energies.items()})
        np.savez_compressed(path, **data)


def _make_backend(method, nucleus, hamiltonian, c, mesh):
    if method == "shooting":
        return ShootingBackend(nucleus, hamiltonian, c, mesh)
    if method == "bspline":
        from .bspline import BSplineBackend
        return BSplineBackend(nucleus, hamiltonian, c, mesh)
    raise ValueError(f"unknown method {method!r} (use 'shooting' or 'bspline')")


def solve_atom(Z, config=None, hamiltonian="dirac", method=None, nucleus="point",
               alpha=2.0 / 3.0, correlation=True, relativistic_xc=None, latter=False,
               c=C_LIGHT, split="statistical", mesh=None, tol=1e-9, max_iter=200,
               mix=0.3, diis=8, verbose=False, amf_config=None):
    """Self-consistent Kohn-Sham calculation for a spherical atom or ion.

    hamiltonian     : 'dirac' (4-component), 'zora', 'x2c' (one-electron X2C), 'amfx2c' (X2C
                      with atomic mean-field picture-change correction), 'dkh2' / 'dkh1'
                      (Douglas-Kroll-Hess, nuclear potential only) or 'schroedinger'.
    method          : 'shooting' (log-grid ODE solver) or 'bspline' (matrix solver).
                      Default: shooting; x2c and dkh need the matrix solver.
    nucleus         : 'point', 'gaussian', 'fermi', 'uniform', or a nucleus object.
    config          : e.g. '[Xe] 4f14 5d9 6s1' or {(n, l): occ}; default = neutral ground state.
    alpha           : Slater X-alpha parameter (2/3 = Dirac/LDA exchange).
    correlation     : add VWN correlation.
    relativistic_xc : MacDonald-Vosko correction to exchange. Default: on for 'dirac' (the
                      NIST RLDA convention) and for 'amfx2c', which reproduces it; off otherwise.
    latter          : Latter tail correction, V <= -(Z-N+1)/r.
    split           : 'statistical' or 'jj' occupation of the j = l -/+ 1/2 subshells.
    mesh            : a LogMesh (shooting) or SplineMesh (bspline) to override the default.
    amf_config      : for 'amfx2c', the configuration of the four-component reference
                      calculation that defines the correction. Default: the neutral atom.
    """
    if hamiltonian not in HAMILTONIANS:
        raise ValueError(f"hamiltonian must be one of {HAMILTONIANS}")
    if method is None:
        method = "bspline" if hamiltonian in DECOUPLED else "shooting"
    nuc = make_nucleus(Z, nucleus)
    if relativistic_xc is None:
        relativistic_xc = hamiltonian in ("dirac", "amfx2c")
    cx = c if relativistic_xc else None

    def electronic(u, be):
        """Hartree potential, xc energy density and xc potential of the radial density u."""
        rho = u / (4.0 * np.pi * be.r**2)
        exc, vxc = xcmod.lda(rho, alpha=alpha, correlation=correlation, c=cx)
        return be.hartree(u), exc, vxc

    reference = None
    if hamiltonian == "amfx2c":
        if method != "bspline":
            raise ValueError("amfx2c needs method='bspline'")
        reference = solve_atom(Z, config=amf_config, hamiltonian="dirac", method="bspline",
                               nucleus=nuc, alpha=alpha, correlation=correlation,
                               relativistic_xc=relativistic_xc, c=c, split=split, mesh=mesh,
                               tol=min(tol, 1e-10), max_iter=max_iter, mix=mix, diis=diis)
        mesh = reference.backend.mesh
    backend = _make_backend(method, nuc, hamiltonian, c, mesh)
    r = backend.r
    e_shift = 0.0
    if reference is not None:
        u_ref = backend.set_reference(reference.v_el, reference.orbitals,
                                      lambda u: sum(electronic(u, backend)[::2]))
        # Constant that makes the reference state reproduce its four-component total energy.
        v_h, exc, vxc = electronic(u_ref, backend)
        e_ref = (sum(o.occ * o.eps for o in reference.orbitals)
                 + backend.integrate(u_ref * (exc - vxc - 0.5 * v_h)))
        e_shift = reference.energies["Etot"] - e_ref

    if config is None:
        shells = ground_config(Z)
    else:
        shells = parse_config(config) if isinstance(config, str) else dict(config)
    orbs = build_orbitals(shells, spin_orbit=hamiltonian != "schroedinger", split=split)
    nelec = sum(o.occ for o in orbs)
    tail = -max(Z - nelec + 1.0, 1.0) / r   # asymptotic potential seen by one electron

    # Thomas-Fermi start with a Coulomb tail, so that every occupied shell is bound in the
    # first iteration (the bare TF potential binds no outer p/d/f shell for e.g. B, Sc, La).
    v_in = np.minimum(-Z / r + thomas_fermi_screening(Z, r), tail) + Z / r
    hist_x, hist_r = [], []
    e_old = 0.0
    last_good = None    # (v_in, residual, step) of the last iteration that solved
    converged = False
    energies, rho = {}, None

    for it in range(1, max_iter + 1):
        try:
            backend.solve(v_in, orbs, use_guess=it > 1)
        except EigenError as err:
            # The mixing step led to a potential in which a shell is unbound: drop the DIIS
            # history and retry with a shorter linear step from the last good potential.
            if last_good is None or last_good[2] < 1e-3:
                raise EigenError(
                    f"Z={Z}: {err}. The configuration may be unbound at this level of "
                    "theory (typical for anions in LDA).") from None
            v_good, res_good, step = last_good
            step *= 0.5
            last_good = (v_good, res_good, step)
            hist_x, hist_r = [], []
            v_in = v_good + step * res_good / r
            if verbose:
                print(f"it {it:3d}  unbound shell; retrying with linear step {step:.3g}")
            continue

        u = sum(o.occ * o.density for o in orbs)
        rho = u / (4.0 * np.pi * r * r)
        v_h, exc, vxc = electronic(u, backend)
        v_out = v_h + vxc
        if latter:
            v_out = np.minimum(backend.vnuc + v_out, tail) - backend.vnuc

        integ = backend.integrate
        e_band = sum(o.occ * o.eps for o in orbs)
        e_one = e_band - integ(u * v_in) + e_shift  # kinetic + nuclear attraction
        e_nuc = integ(u * backend.vnuc)
        e_h = 0.5 * integ(u * v_h)
        e_xc = integ(u * exc)
        e_tot = e_one + e_h + e_xc
        energies = {"Etot": e_tot}
        if hamiltonian in DECOUPLED:   # no separate kinetic term in the decoupled Hamiltonian
            energies["Eone"] = e_one
        else:
            energies.update(Ekin=e_one - e_nuc, Eenuc=e_nuc)
        energies.update(Ecoul=e_h, Exc=e_xc)
        if hamiltonian == "zora":
            energies["Etot_scaled"] = e_tot + sum(o.occ * (o.eps_scaled - o.eps) for o in orbs)

        res = r * (v_out - v_in)
        err = np.max(np.abs(res))
        if verbose:
            print(f"it {it:3d}  Etot {e_tot:20.10f}  dE {e_tot - e_old:10.2e}  |r dV| {err:9.2e}")
        if err < tol * max(1.0, np.sqrt(Z)) and abs(e_tot - e_old) < tol:
            converged = True
            break
        e_old = e_tot
        last_good = (v_in, res, mix)

        # Pulay (DIIS) mixing of r * V
        hist_x.append(r * v_in)
        hist_r.append(res)
        hist_x, hist_r = hist_x[-diis:], hist_r[-diis:]
        k = len(hist_r)
        x_new = hist_x[-1] + mix * res
        if k > 1:
            B = np.zeros((k + 1, k + 1))
            B[:k, :k] = np.array(hist_r) @ np.array(hist_r).T
            B[k, :k] = B[:k, k] = -1.0
            rhs = np.zeros(k + 1)
            rhs[k] = -1.0
            try:
                coef = np.linalg.solve(B, rhs)[:k]
                x_new = coef @ np.array(hist_x) + mix * (coef @ np.array(hist_r))
            except np.linalg.LinAlgError:
                pass
        v_in = x_new / r

    if not converged:
        warnings.warn(f"Z={Z}: SCF not converged after {max_iter} iterations", RuntimeWarning)
    return AtomResult(Z, hamiltonian, backend.name, nuc, orbs, energies, converged, it,
                      r, rho, v_in, backend.vnuc, backend)
