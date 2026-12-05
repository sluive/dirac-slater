# Project notes: dirac-slater

Context for anyone (human or model) reviewing or continuing this project.

## Goal
A small, self-written DFT-style program as an alternative to and learning tool next to
ORCA/ADF, separate from the Qvis project. The author works on Pt complexes and ¹⁹⁵Pt NMR,
so relativity (Dirac equation) is the focus.

## Decisions so far
1. **Scope:** start with an **atomic** (spherical) solver: the radial Dirac equation with Slater
   (Dirac, α = 2/3) exchange. A molecular 4-component code is out of scope for now. It would need
   spinor basis sets and kinetic balance, a much larger project.
2. **Why not molecules yet:** for real ¹⁹⁵Pt NMR work, ADF (SO-ZORA) or ReSpect (4c DKS with
   GIAOs) remain the tools. This code is for understanding the methods and for building blocks.
3. **Speed-ups discussed** (relevant once going beyond atoms):
   - Slater exchange is local, so there are no exchange integrals, only Coulomb.
   - Atomic mean-field X2C (amfX2C/eamfX2C) and AMFI spin–orbit: atomic 4c runs feed a cheap
     molecular 2c/1c Hamiltonian.
   - Frozen relativistic core / relativistic ECPs built from atomic Dirac calculations.
   - Perturbative routes: Pauli (fails for heavy-atom cores), DPT, ZORA, DKH2, X2C (exact decoupling).
4. **Other newer approaches noted** (not pursued yet): ML potentials (UMA/OMol25, MACE, AIMNet2)
   for geometries and conformers; ML functionals (Skala, DM21, via PySCF); g-xTB; GPU DFT
   (GPU4PySCF). None replaces relativistic NMR shielding calculations.

## Current state (v0.1, commit 60693b7)
- `dirac_slater/radial.py`: radial Dirac and Schrödinger solvers. Log grid in x = ln r, implicit
  Adams–Moulton 4 on the linear 2×2 system, outward integration to the turning point, inward
  integration from the asymptotic tail, node counting with bisection, and a Wronskian-based
  eigenvalue correction. Point nucleus.
- `dirac_slater/atom.py`: spherical SCF with Pulay/DIIS mixing on r·V, Thomas–Fermi start,
  configuration parser, statistical (2j+1) or jj occupation of j = l ± 1/2.
- `dirac_slater/xc.py`: Slater X-α, VWN5 correlation, MacDonald–Vosko relativistic exchange.
- `dirac_slater/grid.py`: radial grid, Simpson integration, Hartree potential.
- Optional numba; it runs in plain Python too. Pt RLDA SCF takes about 6 s.

## Validation (`tests/test_reference.py`, 23 tests passing)
- Exact Dirac hydrogen-like energies (Z = 1, 26, 78): relative error ≤ 4e-10.
- NIST SRD 141 (Kotochigova et al.; point nucleus, VWN, c = 137.0359895, MacDonald–Vosko,
  statistical j-occupation): He and Ne LDA/RLDA match every printed digit. Pt RLDA:
  Etot −18399.215802 Ha (NIST −18399.215801), all 22 eigenvalues within about 1 µHa.
- Doubling the grid changes Pt Etot by 1.5 µHa.

## Roadmap
1. ✅ Atomic Dirac–Slater solver, validated
2. Pauli, ZORA and DKH2 radial modes on the same grid, for side-by-side comparison
3. Finite-nucleus model; atomic densities and potentials as input for amfX2C or frozen cores

## Planned review process (author's plan)
1. Research review with Opus 5.5: current progress in CS, maths, physics, physical chemistry and
   computational chemistry, and the best way to write such a solver (numerics, algorithms,
   architecture).
2. Re-check the existing code with Fable and decide whether a rewrite should be done with Fable
   or with Opus.
3. Any rewrite must still pass `tests/test_reference.py`.
