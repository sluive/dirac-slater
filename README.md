# dirac-slater

[![tests](https://github.com/sluive/dirac-slater/actions/workflows/tests.yml/badge.svg)](https://github.com/sluive/dirac-slater/actions/workflows/tests.yml)

A small, self-contained Kohn–Sham code for spherical atoms and ions with **Slater (Dirac)
exchange**, built to compare relativistic Hamiltonians on equal footing:

| Hamiltonian | What it is |
|---|---|
| `dirac` | four-component Dirac equation |
| `zora` | zeroth-order regular approximation, with scaled-ZORA eigenvalues |
| `x2c` | exact two-component, decoupled for the bare nucleus (one-electron X2C) |
| `amfx2c` | X2C with an atomic mean-field correction for the two-electron picture change |
| `dkh2`, `dkh1` | Douglas–Kroll–Hess to second / first order in the nuclear potential |
| `schroedinger` | nonrelativistic |

Two independent solvers are included and are tested against each other:

- **`shooting`** — radial ODE integration on a logarithmic grid (Adams–Moulton 4,
  node counting). Fast, and the reference for everything else. Dirac, ZORA, Schrödinger.
- **`bspline`** — B-spline basis with kinetic balance and dense matrices. Gives all states of
  a symmetry at once and is the basis for the matrix-defined methods (X2C, amfX2C, DKH).

Nuclear models: point, Gaussian, Fermi, uniform sphere (Visscher–Dyall parameters).
Functional: Slater X-α exchange, optional VWN correlation, optional MacDonald–Vosko
relativistic exchange correction, optional Latter tail.

## Usage

```python
from dirac_slater import solve_atom

a = solve_atom(78)                                   # Pt, Dirac, point nucleus, LDA
print(a.table())

solve_atom(78, nucleus="gaussian")                   # finite nucleus
solve_atom(78, hamiltonian="zora")                   # ZORA + scaled ZORA
solve_atom(78, hamiltonian="x2c", nucleus="gaussian")
solve_atom(78, hamiltonian="dkh2", nucleus="gaussian")
solve_atom(78, hamiltonian="amfx2c", nucleus="gaussian", config="[Xe] 4f14 5d8")  # Pt2+, correction from neutral Pt
solve_atom(78, hamiltonian="schroedinger")
solve_atom(78, method="bspline", nucleus="gaussian") # matrix solver instead of shooting
solve_atom(78, config="[Xe] 4f14 5d8")               # ions, any configuration
solve_atom(78, alpha=0.7, correlation=False, relativistic_xc=False, latter=True)  # classic X-alpha

a.orbital("6s1/2").eps        # one orbital
a.expect("5d5/2", -3)         # <r^-3>
a.save("pt.npz")              # mesh, density, potentials, orbitals
```

Requires NumPy and SciPy. With numba installed the shooting solver is about 20× faster
(Pt: 0.3 s instead of 6 s); results are identical.

```powershell
python -m pytest
```

```powershell
python -m pytest -m slow
```

```powershell
python examples/platinum.py
```

## Accuracy

| Check | Result |
|---|---|
| Exact hydrogen-like energies (Dirac, ZORA, Schrödinger; Z = 1, 26, 78), shooting | relative error ≤ 5e-9 |
| Scaled ZORA = Dirac for one-electron ions | to the same accuracy |
| Same, B-spline solver | ≤ 1e-8·Z Ha |
| NIST SRD 141 LDA/RLDA (He, Ne, Pt), both solvers | within NIST's stated 1 µHa |
| Pt RLDA total energy, shooting (Richardson) vs B-spline | −18399.2158008 Ha both; they differ by 4 nHa |
| X2C vs Dirac matrix, one electron, Gaussian nucleus | 3e-12 Ha |
| DKH2, one-electron ion Z = 20 | −201.072540 Ha, equal to the published value as quoted from memory (see NOTES.md) |
| amfX2C vs Dirac, Pt reference state | orbital energies to 1e-8 Ha, total energy to 1e-10 Ha |
| amfX2C correction from neutral Pt, used for Pt²⁺ | valence levels to about 2e-6 Ha (plain X2C: 9e-3), ionisation energy to 8e-7 Ha (plain X2C: 2e-4) |
| All elements Z = 1–92 converge | every Hamiltonian and solver |

Details and the remaining gaps are in [NOTES.md](NOTES.md).

## Layout

```
dirac_slater/
  scf.py        solve_atom, SCF driver (solver-independent), AtomResult
  shooting.py   log mesh, ODE kernel, Schroedinger/Dirac/ZORA shooting solver
  bspline.py    spline mesh, matrices, Schroedinger/Dirac/ZORA/X2C/amfX2C/DKH matrix solver
  linalg.py     Jacobi eigensolver for strongly graded matrices
  nucleus.py    point, Gaussian, Fermi, uniform nuclei
  xc.py         Slater exchange, VWN, MacDonald-Vosko
  config.py     configurations and orbital bookkeeping
tests/          exact results, NIST, cross-checks, frozen v0.1 data
```

## Licence

GNU General Public License v3.0 or later; see [LICENSE](LICENSE).
