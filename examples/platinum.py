"""Pt atom: the same calculation with six Hamiltonians, on one Gaussian nucleus.

Shows the relativistic effects (6s contraction, 5d spin-orbit splitting) and how well
one-electron X2C, DKH2, ZORA and scaled ZORA reproduce the four-component Dirac result.
"""
from dirac_slater import solve_atom

# No relativistic exchange correction here, so that all columns use the same functional.
kw = dict(nucleus="gaussian", method="bspline", relativistic_xc=False)
dirac = solve_atom(78, hamiltonian="dirac", **kw)
x2c = solve_atom(78, hamiltonian="x2c", **kw)
dkh2 = solve_atom(78, hamiltonian="dkh2", **kw)
zora = solve_atom(78, hamiltonian="zora", **kw)
nonrel = solve_atom(78, hamiltonian="schroedinger", **kw)
nr = {o.label: o.eps for o in nonrel.orbitals}

print("Pt [Xe] 4f14 5d9 6s1, LDA, Gaussian nucleus. Orbital energies in Hartree.\n")
print(f"{'':8}{'Dirac':>14}{'nonrel - D':>13}{'X2C-1e - D':>13}{'DKH2 - D':>13}"
      f"{'ZORA - D':>13}{'sc.ZORA - D':>13}")
for d, x, k, z in zip(dirac.orbitals, x2c.orbitals, dkh2.orbitals, zora.orbitals):
    shell = d.label[:2]
    print(f"{d.label:8}{d.eps:14.6f}{nr[shell] - d.eps:+13.6f}{x.eps - d.eps:+13.6f}"
          f"{k.eps - d.eps:+13.6f}{z.eps - d.eps:+13.6f}{z.eps_scaled - d.eps:+13.6f}")

print("\nTotal energies (Ha):")
print(f"  Dirac        {dirac.energies['Etot']:18.6f}")
print(f"  X2C-1e       {x2c.energies['Etot']:18.6f}")
print(f"  DKH2         {dkh2.energies['Etot']:18.6f}")
print(f"  ZORA         {zora.energies['Etot']:18.6f}   scaled: {zora.energies['Etot_scaled']:.6f}")
print(f"  nonrel.      {nonrel.energies['Etot']:18.6f}")

point = solve_atom(78)
gauss = solve_atom(78, nucleus="gaussian")
print("\nFinite nucleus (Gaussian - point), Dirac:")
print(f"  Etot  {gauss.energies['Etot'] - point.energies['Etot']:+.4f} Ha")
for lab in ("1s1/2", "2p1/2", "6s1/2", "5d5/2"):
    print(f"  {lab:6} {gauss.orbital(lab).eps - point.orbital(lab).eps:+.6f} Ha")
