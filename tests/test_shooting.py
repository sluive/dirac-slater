"""Shooting solver: exact one-electron results and both integration kernels."""
import numpy as np
import pytest

from dirac_slater import LogMesh, make_nucleus
from dirac_slater import shooting
from dirac_slater.shooting import (dirac_hydrogenic_energy, solve_orbital,
                                   zora_hydrogenic_energy)

C = 137.0359895
STATES = [(1, 0, -1), (2, 1, 1), (2, 1, -2), (3, 2, -3), (4, 3, 3)]


def _mesh(Z):
    return LogMesh(r_max=300.0 if Z == 1 else 100.0)


@pytest.mark.parametrize("Z", [1, 26, 78])
@pytest.mark.parametrize("n,l,kappa", STATES)
def test_dirac_hydrogenic(Z, n, l, kappa):
    g = _mesh(Z)
    eps, P, Q = solve_orbital(g, -Z / g.r, Z, n, l, kappa, "dirac", C)
    assert eps == pytest.approx(dirac_hydrogenic_energy(Z, n, kappa, C), rel=1e-8)
    assert g.integrate(P**2 + Q**2) == pytest.approx(1.0, abs=1e-10)


@pytest.mark.parametrize("Z", [1, 26, 78])
@pytest.mark.parametrize("n,l,kappa", STATES)
def test_zora_hydrogenic(Z, n, l, kappa):
    """ZORA has the closed form 2c^2 E_D / (2c^2 + E_D); scaled ZORA equals Dirac exactly."""
    g = _mesh(Z)
    eps, P, Q = solve_orbital(g, -Z / g.r, Z, n, l, kappa, "zora", C)
    assert eps == pytest.approx(zora_hydrogenic_energy(Z, n, kappa, C), rel=1e-8)
    scaled = eps / (1.0 + g.integrate(Q * Q))
    assert scaled == pytest.approx(dirac_hydrogenic_energy(Z, n, kappa, C), rel=1e-8)


@pytest.mark.parametrize("n,l", [(1, 0), (2, 1), (3, 2)])
def test_schroedinger_hydrogenic(n, l):
    g = LogMesh()
    eps, P, Q = solve_orbital(g, -10.0 / g.r, 10, n, l, None, "schroedinger")
    assert eps == pytest.approx(-100.0 / (2 * n * n), rel=1e-9)


def test_nonrelativistic_limit():
    """Dirac and ZORA tend to Schroedinger for c -> infinity."""
    g = LogMesh()
    for mode in ("dirac", "zora"):
        eps = solve_orbital(g, -10.0 / g.r, 10, 2, 1, 1, mode, c=1e5)[0]
        assert eps == pytest.approx(-12.5, abs=1e-6)


@pytest.mark.skipif(not shooting.HAVE_NUMBA, reason="numba not installed")
def test_kernels_agree():
    """The numba and the pure-Python kernel run the same code and give the same numbers."""
    g = LogMesh()
    V = make_nucleus(78, "gaussian").potential(g.r)
    try:
        out = {}
        for kernel in ("numba", "python"):
            shooting.set_kernel(kernel)
            out[kernel] = solve_orbital(g, V, 78, 5, 2, 2, "dirac", C, point_nucleus=False)
    finally:
        shooting.set_kernel("numba")
    assert out["numba"][0] == out["python"][0]
    np.testing.assert_array_equal(out["numba"][1], out["python"][1])


def test_finite_nucleus_models():
    """H-like Pt 1s: every finite-nucleus model is less bound than the point nucleus by
    about 1.6 Ha, and the three models agree with each other to about 0.02 Ha."""
    g = LogMesh()
    e = {}
    for model in ("point", "gaussian", "fermi", "uniform"):
        nuc = make_nucleus(78, model)
        e[model] = solve_orbital(g, nuc.potential(g.r), 78, 1, 0, -1, "dirac", C, nuc.is_point)[0]
    for model in ("gaussian", "fermi", "uniform"):
        assert 1.55 < e[model] - e["point"] < 1.70
        assert abs(e[model] - e["fermi"]) < 0.02


def test_nuclear_parameters():
    """Pt-195 parameters of Visscher & Dyall (1997)."""
    g = make_nucleus(78, "gaussian")
    assert g.rms == pytest.approx(1.0238293593e-4, rel=1e-6)
    assert g.xi == pytest.approx(1.4309883584e8, rel=1e-6)
    assert make_nucleus(78, "fermi").half_radius == pytest.approx(1.23360e-4, rel=1e-5)
    # all models approach -Z/r outside the nucleus
    r = np.array([1e-2, 1.0])
    for model in ("gaussian", "fermi", "uniform"):
        np.testing.assert_allclose(make_nucleus(78, model).potential(r), -78.0 / r, rtol=1e-12)


def test_fermi_undefined_for_light_nuclei():
    with pytest.raises(ValueError, match="Gaussian"):
        make_nucleus(1, "fermi").potential(np.array([1.0]))
    make_nucleus(3, "fermi").potential(np.array([1.0]))   # defined from Li on
