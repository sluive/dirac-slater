# dirac-slater

A small, self-contained atomic DFT code: the radial **Dirac** (or Schrödinger)
equation solved self-consistently with **Slater/Dirac exchange** (X-alpha),
optional VWN correlation and the MacDonald–Vosko relativistic exchange
correction. Plain NumPy/SciPy; uses numba automatically if installed.

## Status (v0.1)

- Radial Dirac and Schrödinger solvers on a logarithmic grid (implicit
  Adams–Moulton 4, outward/inward shooting, node counting + Wronskian
  eigenvalue correction).
- Spherical SCF with Pulay (DIIS) mixing on r·V.
- Reproduces the NIST SRD 141 LDA and RLDA reference data
  (He, Ne, Pt) to ~1 µHa in total energy and eigenvalues. Pt RLDA SCF ≈ 6 s.

## Usage

```python
from dirac_slater.atom import solve_atom
a = solve_atom(78)                      # Dirac + LDA (VWN), ground config [Xe] 4f14 5d9 6s1
print(a.table())
solve_atom(78, relativistic=False)      # nonrelativistic LDA
solve_atom(78, alpha=0.7, correlation=False, relativistic_xc=False, latter=True)  # classic X-alpha
solve_atom(78, config="[Xe] 4f14 5d10") # any configuration, fractional occupations allowed
```

```powershell
python -m pytest
python examples/platinum.py
```

## Roadmap

1. ✅ Atomic radial Dirac–Slater solver, validated against NIST
2. Pauli, ZORA and DKH2 radial modes on the same grid, for direct comparison
3. Finite-nucleus model; atomic densities/potentials as building blocks for amfX2C or frozen cores
