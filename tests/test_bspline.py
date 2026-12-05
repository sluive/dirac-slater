"""Matrix solver: exact results, and cross-checks against the independent shooting solver."""
import numpy as np
import pytest

from dirac_slater import LogMesh, make_nucleus, solve_atom
from dirac_slater.bspline import BSplineBackend, SplineMesh
from dirac_slater.shooting import (dirac_hydrogenic_energy, solve_orbital,
                                   zora_hydrogenic_energy)

C = 137.0359895
STATES = [(1, 0, -1), (2, 0, -1), (2, 1, 1), (2, 1, -2), (3, 2, 2), (3, 2, -3), (4, 3, 3)]


def _eigenvalues(backend, states=STATES):
    zero = np.zeros_like(backend.r)
    out = []
    for n, l, kappa in states:
        key = l if backend.hamiltonian == "schroedinger" else kappa
        out.append(backend.eigenstates(backend.vnuc, zero, key, n - l)[0][n - l - 1])
    return np.array(out)


@pytest.mark.parametrize("Z", [1, 78])
def test_hydrogenic_point_nucleus(Z):
    nuc = make_nucleus(Z, "point")
    exact = {
        "schroedinger": [-Z * Z / (2.0 * n * n) for n, l, k in STATES],
        "dirac": [dirac_hydrogenic_energy(Z, n, k, C) for n, l, k in STATES],
        "zora": [zora_hydrogenic_energy(Z, n, k, C) for n, l, k in STATES],
    }
    exact["x2c"] = exact["dirac"]
    for ham, ref in exact.items():
        eps = _eigenvalues(BSplineBackend(nuc, ham, C))
        np.testing.assert_allclose(eps, ref, rtol=0, atol=1e-8 * Z, err_msg=ham)


def test_scaled_zora_equals_dirac():
    be = BSplineBackend(make_nucleus(78, "point"), "zora", C)
    zero = np.zeros_like(be.r)
    for n, l, kappa in STATES:
        eps, _, _, qq = be.eigenstates(be.vnuc, zero, kappa, n - l)
        scaled = eps[n - l - 1] / (1.0 + qq[n - l - 1])
        assert scaled == pytest.approx(dirac_hydrogenic_energy(78, n, kappa, C), abs=1e-7)


@pytest.mark.parametrize("ham", ["dirac", "zora"])
def test_gaussian_nucleus_matches_shooting(ham):
    """H-like Pt with a Gaussian nucleus: two independent methods agree to ~1e-8 Ha."""
    nuc = make_nucleus(78, "gaussian")

    def shoot(npts):
        g = LogMesh(1e-8, 100.0, npts)
        V = nuc.potential(g.r)
        return np.array([solve_orbital(g, V, 78, n, l, k, ham, C, False)[0] for n, l, k in STATES])

    coarse, fine = shoot(4801), shoot(9601)
    reference = fine + (fine - coarse) / 15.0          # Richardson, O(h^4)
    np.testing.assert_allclose(_eigenvalues(BSplineBackend(nuc, ham, C)), reference, rtol=0, atol=2e-8)


def test_x2c_reproduces_dirac_spectrum():
    """For one electron, X2C is exact: same spectrum as the 4-component matrix."""
    nuc = make_nucleus(78, "gaussian")
    d = _eigenvalues(BSplineBackend(nuc, "dirac", C))
    x = _eigenvalues(BSplineBackend(nuc, "x2c", C))
    np.testing.assert_allclose(x, d, rtol=0, atol=1e-9)


def test_spline_mesh_integration():
    m = SplineMesh(r_first=1e-5, r_max=40.0)
    u = 4.0 * m.r**2 * np.exp(-2.0 * m.r)               # hydrogen 1s radial density
    assert m.integrate(u) == pytest.approx(1.0, abs=1e-12)
    exact = 1.0 / m.r - np.exp(-2.0 * m.r) * (1.0 + 1.0 / m.r)
    np.testing.assert_allclose(m.hartree(u), exact, rtol=1e-10)


@pytest.mark.parametrize("ham,nucleus", [("schroedinger", "point"), ("dirac", "gaussian"),
                                         ("zora", "gaussian")])
def test_scf_matches_shooting(ham, nucleus):
    """Full Pt SCF: total energies of the two solvers agree to < 1e-7 Ha."""
    b = solve_atom(78, hamiltonian=ham, nucleus=nucleus, method="bspline")
    e = [solve_atom(78, hamiltonian=ham, nucleus=nucleus, mesh=LogMesh(1e-8, 100.0, n)).energies["Etot"]
         for n in (4801, 9601)]
    reference = e[1] + (e[1] - e[0]) / 15.0
    assert b.energies["Etot"] == pytest.approx(reference, abs=1e-7)


def test_x2c_scf_pt():
    """One-electron X2C without two-electron picture-change correction: close to Dirac,
    with the known pattern of overestimated spin-orbit splittings."""
    kw = dict(nucleus="gaussian", method="bspline", relativistic_xc=False)
    d, x = solve_atom(78, hamiltonian="dirac", **kw), solve_atom(78, hamiltonian="x2c", **kw)
    assert x.converged
    assert abs(x.orbital("6s1/2").eps - d.orbital("6s1/2").eps) < 1e-3
    so_d = d.orbital("5d5/2").eps - d.orbital("5d3/2").eps
    so_x = x.orbital("5d5/2").eps - x.orbital("5d3/2").eps
    assert so_d < so_x < 1.3 * so_d
