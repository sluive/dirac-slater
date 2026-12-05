"""Validation against exact hydrogenic energies and NIST SRD 141 atomic LDA/RLDA data.

NIST: Kotochigova, Levine, Shirley, Stiles, Clark, "Atomic Reference Data for
Electronic Structure Calculations" (point nucleus, VWN, c = 137.0359895,
MacDonald-Vosko relativistic exchange, statistical j-occupations).
"""
import numpy as np
import pytest

from dirac_slater.atom import solve_atom
from dirac_slater.grid import RadialGrid
from dirac_slater.radial import solve_orbital, dirac_hydrogenic_energy

C = 137.0359895


@pytest.mark.parametrize("Z", [1, 26, 78])
@pytest.mark.parametrize("n,l,kappa", [(1, 0, -1), (2, 1, 1), (2, 1, -2), (3, 2, -3), (4, 3, 3)])
def test_dirac_hydrogenic(Z, n, l, kappa):
    g = RadialGrid(r_max=300.0 if Z == 1 else 100.0)
    eps, P, Q = solve_orbital(g, -Z / g.r, Z, n, l, kappa, c=C)
    exact = dirac_hydrogenic_energy(Z, n, kappa, C)
    assert eps == pytest.approx(exact, rel=1e-8)
    assert g.integrate(P**2 + Q**2) == pytest.approx(1.0, abs=1e-10)


@pytest.mark.parametrize("n,l", [(1, 0), (2, 1), (3, 2)])
def test_schroedinger_hydrogenic(n, l):
    g = RadialGrid()
    eps, P, Q = solve_orbital(g, -10.0 / g.r, 10, n, l, relativistic=False)
    assert eps == pytest.approx(-100.0 / (2 * n * n), rel=1e-9)


NIST = {
    # Z, relativistic: (Etot, [eigenvalues in solver order])
    (2, False): (-2.834836, [-0.570425]),
    (2, True): (-2.834785, [-0.570345]),
    (10, False): (-128.233481, [-30.305855, -1.322809, -0.498034]),
    (10, True): (-128.336403, [-30.314393, -1.326075, -0.500040, -0.496232]),
    (78, True): (-18399.215801, [
        -2857.485793, -502.202126, -481.660768, -418.961606, -118.010661, -108.735067,
        -94.938089, -79.426231, -76.435279, -25.328067, -21.383680, -18.087196,
        -11.603639, -10.987462, -2.666956, -2.539966, -3.727034, -2.461916,
        -1.912464, -0.265999, -0.216936, -0.218086]),
}


@pytest.mark.parametrize("Z", [5, 21, 24, 26, 57, 63, 92])
@pytest.mark.parametrize("rel", [False, True])
def test_scf_robust(Z, rel):
    """Atoms whose open p/d/f shell is unbound in the bare Thomas-Fermi start (B, Sc, La)
    or that DIIS pushed into an unbound potential (Cr, Fe, Eu, U) in v0.1."""
    a = solve_atom(Z, relativistic=rel, grid=RadialGrid(n=2401))
    assert a.converged


@pytest.mark.parametrize("key", list(NIST))
def test_nist(key):
    Z, rel = key
    etot, eigs = NIST[key]
    a = solve_atom(Z, relativistic=rel)
    assert a.converged
    assert a.energies["Etot"] == pytest.approx(etot, abs=5e-6)
    np.testing.assert_allclose([o.eps for o in a.orbitals], eigs, atol=2e-6)
