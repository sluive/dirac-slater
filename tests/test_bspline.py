"""Matrix solver: exact results, and cross-checks against the independent shooting solver."""
import numpy as np
import pytest

from dirac_slater import LogMesh, make_nucleus, solve_atom
from dirac_slater.bspline import BSplineBackend, SplineMesh
from dirac_slater.linalg import eigh_graded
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


def _ground_state(Z, ham, c=C):
    be = BSplineBackend(make_nucleus(Z, "point"), ham, c)
    return be.eigenstates(be.vnuc, np.zeros_like(be.r), -1, 1)[0][0]


def test_eigh_graded():
    """Jacobi eigensolver: every eigenvalue of the kinetic matrix is accurate to its own
    size, although they span 25 orders of magnitude."""
    blk = BSplineBackend(make_nucleus(78, "point"), "x2c", C)._block(1)
    t, Cm = eigh_graded(blk["T"], blk["S"])
    assert t[0] > 0.0 and t[-1] / t[0] > 1e24
    R = Cm.T @ blk["T"] @ Cm
    scaled = R / np.sqrt(np.outer(t, t))
    np.testing.assert_allclose(scaled, np.eye(len(t)), atol=1e-12)
    np.testing.assert_allclose(Cm.T @ blk["S"] @ Cm, np.eye(len(t)), atol=1e-11)


def test_dkh_hydrogenic():
    """One-electron ion, Z = 20, point nucleus. DKH2 literature value -201.072540 Ha
    (Wolf, Reiher, Hess, J. Chem. Phys. 117, 9215 (2002); quoted from memory)."""
    exact = dirac_hydrogenic_energy(20, 1, -1, C)
    dkh1, dkh2 = _ground_state(20, "dkh1"), _ground_state(20, "dkh2")
    assert dkh2 == pytest.approx(-201.072540, abs=2e-6)
    assert dkh1 < exact < dkh2                      # first order overbinds, second corrects
    assert abs(dkh2 - exact) < 0.02 * abs(dkh1 - exact)


def test_dkh_limits():
    """DKH tends to Schroedinger for c -> infinity, and the second-order error falls off
    faster with decreasing Z than the first-order one."""
    assert _ground_state(20, "dkh2", c=1e5) == pytest.approx(-200.0, abs=1e-5)
    err = {Z: (abs(_ground_state(Z, "dkh1") - dirac_hydrogenic_energy(Z, 1, -1, C)),
               abs(_ground_state(Z, "dkh2") - dirac_hydrogenic_energy(Z, 1, -1, C))) for Z in (10, 20)}
    slope1 = np.log2(err[20][0] / err[10][0])
    slope2 = np.log2(err[20][1] / err[10][1])
    assert slope2 > slope1 + 0.8


def test_dkh2_scf_pt():
    """Pt: DKH2 is close to X2C for valence levels and less accurate for the core."""
    kw = dict(nucleus="gaussian", relativistic_xc=False)
    x, k = solve_atom(78, hamiltonian="x2c", **kw), solve_atom(78, hamiltonian="dkh2", **kw)
    assert k.converged
    assert abs(k.orbital("6s1/2").eps - x.orbital("6s1/2").eps) < 2e-3
    assert abs(k.orbital("5d5/2").eps - x.orbital("5d5/2").eps) < 1e-3
    assert 5.0 < k.orbital("1s1/2").eps - x.orbital("1s1/2").eps < 10.0


def _eps(result):
    return np.array([o.eps for o in result.orbitals])


def test_amfx2c_reproduces_reference():
    """For its own reference state, amfX2C gives the four-component orbital energies and
    total energy; one-electron X2C is off by up to 6 Ha (1s) and 9 mHa (valence)."""
    kw = dict(nucleus="gaussian", method="bspline")
    d, a = solve_atom(78, hamiltonian="dirac", **kw), solve_atom(78, hamiltonian="amfx2c", **kw)
    assert a.converged
    np.testing.assert_allclose(_eps(a), _eps(d), rtol=0, atol=1e-6)
    assert a.energies["Etot"] == pytest.approx(d.energies["Etot"], abs=1e-7)


def test_amfx2c_transfers_to_ions():
    """The correction taken from neutral Pt, applied to Pt2+ and Pt4+: valence levels,
    the 5d spin-orbit splitting and ionisation energies stay close to Dirac."""
    kw = dict(nucleus="gaussian", method="bspline")
    d0, a0 = solve_atom(78, hamiltonian="dirac", **kw), solve_atom(78, hamiltonian="amfx2c", **kw)
    for config in ("[Xe] 4f14 5d8", "[Xe] 4f14 5d6"):
        d = solve_atom(78, config=config, hamiltonian="dirac", **kw)
        a = solve_atom(78, config=config, hamiltonian="amfx2c", **kw)
        x = solve_atom(78, config=config, hamiltonian="x2c", relativistic_xc=True, **kw)
        valence = [i for i, o in enumerate(d.orbitals) if o.n >= 5]
        err_a, err_x = np.abs(_eps(a) - _eps(d)), np.abs(_eps(x) - _eps(d))
        assert err_a[valence].max() < 2e-5 and err_a.max() < 1e-3
        assert err_x[valence].max() > 5e-3 and err_x.max() > 5.0      # uncorrected X2C
        ion_d = d.energies["Etot"] - d0.energies["Etot"]
        ion_a = a.energies["Etot"] - a0.energies["Etot"]
        assert ion_a == pytest.approx(ion_d, abs=2e-5)


def test_amfx2c_own_reference():
    """With the ion as its own reference, the ion is reproduced exactly as well."""
    kw = dict(config="[Xe] 4f14 5d8", nucleus="gaussian", method="bspline")
    d = solve_atom(78, hamiltonian="dirac", **kw)
    a = solve_atom(78, hamiltonian="amfx2c", amf_config="[Xe] 4f14 5d8", **kw)
    np.testing.assert_allclose(_eps(a), _eps(d), rtol=0, atol=1e-6)
