# Project notes: dirac-slater

Context for anyone (human or model) reviewing or continuing this project.

## Goal
A small, self-written DFT-style program as a learning tool next to ORCA/ADF, separate from
the Qvis project. The author works on Pt complexes and ¹⁹⁵Pt NMR, so relativity is the focus.
Scope is **atoms** (spherical); a molecular four-component code is out of scope. For real
¹⁹⁵Pt NMR work, ADF (SO-ZORA) or ReSpect (4c DKS with GIAOs) remain the tools.

## History
- **v0.1** (tag `v0.1`): shooting solver for Dirac and Schrödinger, point nucleus,
  validated against NIST SRD 141. Written with Opus 5.5.
- **Review** ([REVIEW.md](REVIEW.md)): code check plus verification of a research review
  (https://claude.ai/artifact/MFVXWVTAoH4KC1fgTndt5N). Found and fixed an SCF bug that made
  29 of 92 elements fail.
- **v0.2** (tag `v0.2`): rewrite with Fable 5.2, following the review's plan.
- **v0.3** (tag `v0.3`): DKH1 and DKH2 in the matrix solver.
- **v0.4** (this version): atomic mean-field picture-change correction for X2C (`amfx2c`).

## What the code contains
- `scf.py`: one SCF driver for every Hamiltonian and solver. Pulay/DIIS on r·V,
  Thomas–Fermi start with Coulomb tail, fallback to a damped linear step when a mixing step
  unbinds a shell.
- `shooting.py`: Schrödinger, Dirac and ZORA as one first-order 2×2 system on a log mesh.
  ZORA is the Dirac system with the energy dropped from the small-component equation, so it
  is a one-line change; scaled ZORA follows from the auxiliary function Q. Point and
  finite-nucleus series starts. One kernel source for numba and pure Python.
- `bspline.py`: B-splines (order 10) on exponential knots, Gauss–Legendre quadrature,
  restricted kinetic balance for the small component. Schrödinger, Dirac (4c matrix), ZORA
  one-electron X2C, amfX2C, and DKH1/DKH2. Bound states by shift-and-invert.
- `linalg.py`: one-sided Jacobi eigensolver for the p² eigenbasis that DKH needs.
- `nucleus.py`: point, Gaussian, Fermi, uniform sphere; Visscher–Dyall sizes.
- `xc.py`: unchanged from v0.1 (Slater X-α, VWN5, MacDonald–Vosko).

## Decisions made in the rewrite, and why
1. **Restricted kinetic balance (RKB), not dual kinetic balance.** The review recommended
   DKB. RKB gives the bound electron states without spurious solutions as well, it is what
   molecular 4c codes use, and X2C is defined directly in terms of its matrices (S, T, V, W).
   DKB matters when sums over negative-energy states are needed (QED); not the case here.
2. **Shift-and-invert instead of LAPACK's partial-spectrum drivers.** With knots from 1e-10
   to 100 bohr the matrices are strongly graded. `eigh(..., subset_by_index=...)` returned
   errors of 1e-2 Ha; shift-and-invert gives full relative accuracy for the bound states.
3. **κ-dependent boundary condition at a point nucleus.** W = ⟨Dπ|V|Dπ⟩ is finite only if
   Dπ = O(r). The spline linear in r is kept for κ = −1 (D r = 0) and removed otherwise.
   Removing it for κ = −1 as well gives a wrong s-state energy that does **not** converge with
   the mesh (a fixed error of order Z⁴/c², the size of the Darwin term).
4. **SCF stopping rule tightened** to |r·ΔV| < tol·√Z (was 10× looser), since eigenvalues
   were only converged to ~1e-7 Ha.
5. **DKH needs a Jacobi eigensolver.** DKH is evaluated in the eigenbasis of p² = 2T. The
   eigenvalues of T span 25 orders of magnitude (1e-3 to 1e22 Ha); LAPACK returned
   *negative* values for the small ones. One-sided Jacobi on the Cholesky factors gives every
   eigenvalue to its own relative accuracy. SciPy does not expose LAPACK's `dgesvj`, so
   `linalg.py` implements it (numba-compiled when available).
6. **DKH and X2C use the nuclear potential only** for the decoupling, as production codes do
   by default; the electronic potential is added untransformed.
7. **amfX2C in an atom.** A four-component reference calculation (default: the neutral
   atom) gives the electronic potential v_ref. Its Kohn–Sham matrix is decoupled exactly,
   F = X2C[V_nuc + v_ref], and ρ̃ is the two-component density of F's occupied states. For any
   other state the Hamiltonian is H[ρ] = F + ⟨π|v[ρ] − v[ρ̃]|π⟩. Written as
   h(1e-X2C) + v[ρ] + Δ, the constant matrix Δ = F − h(1e-X2C) − v[ρ̃] is the two-electron
   picture-change correction of amfX2C (Knecht, Repisky, Jensen, Saue 2022). For the
   reference state H = F, so the four-component orbital energies come out exactly. A
   constant is added to the total energy so that the reference state also reproduces its
   four-component total energy. This is my formulation of the idea for a single atom in a
   numerical basis; it was not checked line by line against the paper's equations, and the
   extended variant (eamfX2C) is not implemented.
8. **Default MacDonald–Vosko correction for `dirac` and `amfx2c`** (the NIST convention). For
   comparisons between Hamiltonians, pass `relativistic_xc=False` to all of them.

## Validation (98 tests; 8 of them slow sweeps)
- Exact one-electron energies: Dirac, ZORA (closed form 2c²E_D/(2c²+E_D)), scaled ZORA = Dirac,
  Schrödinger; both solvers.
- NIST SRD 141 (He, Ne, Pt; LDA and RLDA) within its stated 1 µHa, both solvers.
- Grid convergence order 4 is asserted; Richardson-extrapolated Pt agrees with NIST to < 1 µHa.
- Shooting vs B-spline: H-like Pt with Gaussian nucleus to 2e-8 Ha; full Pt SCF total energies
  to < 1e-7 Ha (observed: 4e-9).
- X2C reproduces the 4c matrix spectrum for one electron (3e-12 Ha, Gaussian nucleus).
- DKH2 for the one-electron ion Z = 20 gives −201.072540 Ha (Dirac: −201.076523), equal to
  the value published by Wolf, Reiher and Hess (J. Chem. Phys. 117, 9215 (2002)). That
  reference value is quoted from memory and was **not** re-checked against the paper. DKH1
  overbinds (−201.341496); DKH tends to Schrödinger for c → ∞.
- amfX2C: for its reference state it reproduces the Dirac orbital energies (1e-8 Ha, limited
  by SCF convergence) and total energy. With the correction from neutral Pt used for Pt⁺,
  Pt²⁺ and Pt⁴⁺: valence levels within 1e-5 Ha of Dirac (one-electron X2C: 9e-3), core
  levels within 4e-4 Ha (6 Ha), 5d spin–orbit splitting within 1e-5 Ha (1e-2), ionisation
  energies within 7e-6 Ha (2e-4 to 8e-4).
- Frozen v0.1 results for all 92 elements (`tests/data/v01_frozen.json`) are reproduced on
  the v0.1 mesh to 5e-11 Ha.
- Finite nucleus, Pt, Gaussian − point: Etot +3.78 Ha, 1s +1.51 Ha, 6s +1.8e-4 Ha. The
  Dirac–Fock values quoted in the research review (Visscher & Dyall 1997: +3.83, +1.55,
  +2.0e-4) are of the same size; they were **not** re-checked against the original tables.
- All elements Z = 1–92 converge for every Hamiltonian/solver combination tested.

## Known limits
- Point nucleus in the matrix solver: p₁/₂ levels converge slowly with the first knot
  (error ~2e-9 Ha for H-like Pt at 1e-10 bohr). Finite nuclei have no such issue and are the
  intended use of the matrix solver.
- `x2c` is one-electron X2C: the electronic potential is not picture-change transformed, so
  spin–orbit splittings come out too large (Pt 5d: +17%). `amfx2c` corrects this. In both,
  the density is the untransformed two-component one, so properties that probe the nucleus
  (contact densities, ⟨r⁻³⟩) still carry a picture-change error.
- The uniform-sphere nucleus has a kink at its radius; grid convergence is slower for it.
- The Fermi nucleus is undefined for H and He (their radius is below the skin-thickness scale); a clear error says to use the Gaussian model.
- Anions that LDA does not bind (e.g. Pt⁻) raise `EigenError` with an explanation.
- The matrix solver uses dense algebra and ignores the band structure: Pt takes 2–7 s versus
  0.3 s for shooting.
- DKH2 is accurate for valence levels (Pt 6s: 0.0006 Ha from X2C) but not for the deep core
  (Pt 1s: 7.5 Ha from X2C); higher DKH orders would close that gap.
- Only LDA. No libxc yet.

## Roadmap
1. ✅ Atomic Dirac–Slater solver, validated (v0.1)
2. ✅ Finite nucleus; ZORA and scaled ZORA; matrix solver; one-electron X2C (v0.2)
3. ✅ DKH1/DKH2 in the matrix solver (v0.3). Open: model-potential ZORA
4. ✅ Two-electron picture-change correction for X2C (v0.4). Open: picture-change corrected
   densities and properties; export of the correction for use in a molecular code (needs a
   projection onto its Gaussian basis)
5. libxc (GGA); Dirac–Fock exchange, to use Visscher–Dyall and GRASP numbers as direct tests
