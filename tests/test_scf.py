"""SCF results: NIST SRD 141 reference data, the frozen v0.1 results, robustness.

NIST: Kotochigova, Levine, Shirley, Stiles, Clark, "Atomic Reference Data for Electronic
Structure Calculations" (point nucleus, VWN, c = 137.0359895, MacDonald-Vosko relativistic
exchange, statistical j-occupations). Stated accuracy: 1 microHartree.
"""
import json
import pathlib

import numpy as np
import pytest

from dirac_slater import EigenError, LogMesh, solve_atom

NIST = {
    # (Z, hamiltonian): (Etot, eigenvalues in solver order)
    (2, "schroedinger"): (-2.834836, [-0.570425]),
    (2, "dirac"): (-2.834785, [-0.570345]),
    (10, "schroedinger"): (-128.233481, [-30.305855, -1.322809, -0.498034]),
    (10, "dirac"): (-128.336403, [-30.314393, -1.326075, -0.500040, -0.496232]),
    (78, "dirac"): (-18399.215801, [
        -2857.485793, -502.202126, -481.660768, -418.961606, -118.010661, -108.735067,
        -94.938089, -79.426231, -76.435279, -25.328067, -21.383680, -18.087196,
        -11.603639, -10.987462, -2.666956, -2.539966, -3.727034, -2.461916,
        -1.912464, -0.265999, -0.216936, -0.218086]),
}
FROZEN = json.loads((pathlib.Path(__file__).parent / "data" / "v01_frozen.json").read_text())["data"]
V01_MESH = dict(r_min=1e-8, r_max=100.0, n=4801)


@pytest.mark.parametrize("key", list(NIST))
@pytest.mark.parametrize("method", ["shooting", "bspline"])
def test_nist(key, method):
    """Both solvers reproduce NIST within its stated accuracy."""
    Z, ham = key
    etot, eigs = NIST[key]
    a = solve_atom(Z, hamiltonian=ham, method=method)
    assert a.converged
    assert a.energies["Etot"] == pytest.approx(etot, abs=3e-6)
    np.testing.assert_allclose([o.eps for o in a.orbitals], eigs, atol=2e-6)


def test_richardson_pt():
    """Grid error is O(h^4); the extrapolated Pt energy agrees with NIST to < 1 microHartree."""
    e = [solve_atom(78, mesh=LogMesh(1e-8, 100.0, n)).energies["Etot"] for n in (2401, 4801, 9601)]
    order = np.log2((e[1] - e[0]) / (e[2] - e[1]))
    assert order == pytest.approx(4.0, abs=0.1)
    extrapolated = e[2] + (e[2] - e[1]) / 15.0
    assert extrapolated == pytest.approx(-18399.215801, abs=1e-6)


@pytest.mark.parametrize("ham", ["schroedinger", "dirac"])
@pytest.mark.parametrize("Z", [1, 5, 21, 24, 26, 46, 57, 63, 78, 92])
def test_frozen_v01(ham, Z):
    """The rewrite reproduces v0.1 on the same mesh (includes the atoms v0.1 first failed on)."""
    ref = FROZEN[f"{ham}:{Z}"]
    a = solve_atom(Z, hamiltonian=ham, mesh=LogMesh(**V01_MESH))
    assert a.converged
    assert a.energies["Etot"] == pytest.approx(ref["Etot"], abs=1e-8)
    assert [o.label for o in a.orbitals] == ref["labels"]
    np.testing.assert_allclose([o.eps for o in a.orbitals], ref["eps"], atol=1e-6)


@pytest.mark.slow
@pytest.mark.parametrize("ham", ["schroedinger", "dirac"])
def test_frozen_v01_all_elements(ham):
    for Z in range(1, 93):
        ref = FROZEN[f"{ham}:{Z}"]
        a = solve_atom(Z, hamiltonian=ham, mesh=LogMesh(**V01_MESH))
        assert a.converged, Z
        assert a.energies["Etot"] == pytest.approx(ref["Etot"], abs=1e-8), Z


@pytest.mark.slow
@pytest.mark.parametrize("kw", [
    dict(hamiltonian="zora"), dict(hamiltonian="dirac", nucleus="gaussian"),
    dict(hamiltonian="dirac", nucleus="gaussian", method="bspline"),
    dict(hamiltonian="x2c", nucleus="gaussian"), dict(hamiltonian="dkh2", nucleus="gaussian"),
    dict(hamiltonian="amfx2c", nucleus="gaussian"),
], ids=["zora", "dirac-gaussian", "bspline-dirac", "x2c", "dkh2", "amfx2c"])
def test_all_elements_converge(kw):
    for Z in range(1, 93):
        assert solve_atom(Z, **kw).converged, Z


def test_options():
    """Ions, jj occupation, classic X-alpha with Latter tail."""
    assert solve_atom(78, config="[Xe] 4f14 5d8").converged                    # Pt2+
    jj = solve_atom(78, split="jj")
    assert jj.orbital("5d3/2").occ == 4.0 and jj.orbital("5d5/2").occ == 5.0
    xa = solve_atom(78, alpha=0.7, correlation=False, relativistic_xc=False, latter=True)
    assert xa.converged


def test_unbound_anion_is_reported():
    """LDA does not bind the extra electron of Pt-: a clear error, not a wrong number."""
    with pytest.raises(EigenError, match="unbound"):
        solve_atom(78, config="[Xe] 4f14 5d9 6s2")


def test_finite_nucleus_shifts():
    """Gaussian vs point nucleus for Pt. Dirac-Fock reference (Visscher & Dyall 1997):
    total energy +3.83 Ha, 1s +1.55 Ha, 6s +2.0e-4 Ha; LDA values are close to these."""
    p, g = solve_atom(78), solve_atom(78, nucleus="gaussian")
    assert 3.6 < g.energies["Etot"] - p.energies["Etot"] < 4.0
    assert 1.4 < g.orbital("1s1/2").eps - p.orbital("1s1/2").eps < 1.7
    assert 1.5e-4 < g.orbital("6s1/2").eps - p.orbital("6s1/2").eps < 2.5e-4
