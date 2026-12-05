# Code check of v0.1 + verification of the research review

Inputs: the code at commit c982596, and the Opus research review artifact
"Dirac-Slater v0.1 Review: Numerics, Reference Codes, Relativistic Hamiltonians and
Architecture" (https://claude.ai/artifact/MFVXWVTAoH4KC1fgTndt5N).
Purpose: a handover for the Fable rewrite and its quick check.

## 1. Bugs found and fixed in v0.1 (commit after c982596)

| # | Problem | Evidence | Fix |
|---|---|---|---|
| 1 | **SCF failed for 29 of 92 elements** (Z = 1–92, both Dirac and Schrödinger): B, C, Al, Si, Sc–Mn, Y–Tc, La–Dy, Yb, Ac–U | Sweep over all Z. Each failure was an outer p/d/f shell pushed to ε → 0 | — |
| 1a | Cause 1: the bare Thomas–Fermi start binds no open outer p/d/f shell for many atoms | Fixed 13 of the 29 by itself | Start potential `min(V_TF, -max(Z-N+1, 1)/r)` |
| 1b | Cause 2: DIIS extrapolation in iterations 2–4 overshoots into a potential where 3d/4f are unbound (Cr, Fe, Nd–Dy, Yb) | Cr converges with diis=1 or mix=0.1 | On `EigenError`: drop the DIIS history and take a halved linear step from the last good potential |
| 2 | A non-converged SCF returned silently | — | `RuntimeWarning` |

After the fixes, all 184 runs (Z = 1–92, rel and nonrel) converge in at most 20 iterations.
`test_scf_robust` covers B, Sc, Cr, Fe, La, Eu and U. NIST results are unchanged (37 tests pass).

**Rewrite requirement:** the new code must pass an all-element sweep, not only He/Ne/Pt.

## 2. Remaining weaknesses (not fixed; for the rewrite)

- **The numba path has never run.** numba is not installed, so `_am4` (njit) is untested; only
  `_am4_py` is exercised. Either test both or keep a single kernel.
- **Point nucleus only.** The origin series `P ~ r^γ, Q ~ r^γ c(γ+κ)/Z` is wrong for a finite nucleus.
- **Anions:** e.g. Pt⁻ `[Xe] 4f14 5d9 6s2` raises `EigenError`. This is expected physics: LDA
  self-interaction leaves the extra electron unbound. The rewrite should report it clearly.
- `r_min = 1e-8` is fixed for all Z (Z-scaled would be cleaner); the grid is otherwise fine.
- The SCF stopping rule (`|r·ΔV| < 1e-8·√Z` and |ΔE| < 1e-9) is ad hoc but works.
- `solve_orbital` raises if the bracket collapses before the Newton step converges. Never observed.
- **Trivial test:** the review's suggested check r·V_H → N passes to 1e-13 automatically, because
  orbitals are normalised with the same quadrature. It does not test anything.

## 3. Verification of the review's claims

| Review claim | Check | Result |
|---|---|---|
| Error is O(h⁴); grid error at n = 4801 ≈ 1.6 µHa | Pt and Ne at n = 2401/4801/9601/19201 | **Confirmed.** Observed order 4.00 (Pt) and 3.95–3.97 (Ne). Pt error at 4801 = 1.65 µHa |
| Richardson-extrapolate against NIST | Pt RLDA | **Done:** −18399.2158008 Ha vs NIST −18399.215801, a 0.2 µHa difference |
| ~1900 grid points inside 10⁻⁴ bohr | ln(10⁻⁴/10⁻⁸)/h | **Confirmed** (≈1920) |
| Gaussian ξ = 3/(2·RMS²) = 1.4309883584e8 for Pt | arithmetic | **Consistent** |
| Design matches dftatom (AM + bisection + perturbation) | code | **Agree** |
| ZORA fits the shooting framework; DKH2/X2C need a basis | theory | **Agree** |
| Squared-Dirac caveat: electron and positron eigenvalues land "near c⁴" | theory | **Partly wrong.** Bound electrons have 0 < (c²+ε)² < c⁴; both continua are ≥ c⁴. Bound states are cleanly separated as the lowest eigenvalues, which is how featom gets "just the electron states". The point that X2C needs the **unsquared** matrix (with its positronic block) still holds, so the DKB recommendation stands |
| Visscher–Dyall Pt DF energies, ¹⁹⁵Pt/¹⁹⁹Hg literature numbers, 2025–26 preprints | — | **Not verified** (no source access in this check). Confirm before using them as test targets |

## 4. Recommended plan for the Fable rewrite

Agrees with the review, with priorities adjusted for what this check found:

1. **Keep the shooting solver as the oracle** (now robust for Z = 1–92). Freeze its outputs for
   all elements (Etot and eigenvalues, n = 4801 plus a Richardson value) as regression data.
2. **New code structure:** `nucleus/` (point, uniform, Fermi, Gaussian), `hamiltonians/`,
   `solvers/` (shooting + FEM/B-spline), `scf/`, `xc/` (pylibxc + legacy VWN/MacDonald–Vosko), `export/`.
3. **Implementation order:** finite nucleus in the shooting code → radial ZORA / scaled ZORA
   (test: scaled ZORA = Dirac exactly for one-electron ions) → FEM Schrödinger → DKB Dirac
   (cross-check against the shooting code to ~1e-8 Ha) → 1e-X2C, DKH2 → Dirac–Fock.
4. **Quick-check criteria for the rewrite:**
   - the existing 37 tests pass;
   - an all-element sweep converges;
   - observed convergence order is checked automatically;
   - shooting and FEM agree for every Hamiltonian both implement.

## 5. Outcome (v0.2 rewrite)

The rewrite followed this plan through "1e-X2C"; see [NOTES.md](NOTES.md) for what was built
and the decisions taken. Against the quick-check criteria above:

- the v0.1 tests were carried over and extended (89 tests);
- all elements converge for every Hamiltonian and solver;
- the convergence order is asserted in `test_richardson_pt`;
- shooting and B-spline solvers agree for Schrödinger, Dirac and ZORA (full Pt SCF: 4e-9 Ha).

Two points of the plan were changed: restricted instead of dual kinetic balance, and the
numba kernel is now the same source as the pure-Python one and is tested against it.
DKH1/DKH2 followed in v0.3 and amfX2C in v0.4. Not done yet: Dirac–Fock, libxc.
