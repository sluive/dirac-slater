"""Pt atom: nonrelativistic LDA vs. Dirac-Slater (RLDA) — relativistic effects at a glance."""
import time

from dirac_slater.atom import solve_atom

t = time.time()
nr = solve_atom(78, relativistic=False)
rel = solve_atom(78, relativistic=True)
print(f"SCF time: {time.time() - t:.1f} s\n")

print("Nonrelativistic LDA")
print(nr.table(), "\n")
print("Dirac-Slater (RLDA)")
print(rel.table(), "\n")

nr_eps = {o.label: o.eps for o in nr.orbitals}
print("Relativistic shifts of valence levels (Ha):")
for o in rel.orbitals:
    base = o.label.split("1/2")[0].split("3/2")[0].split("5/2")[0].split("7/2")[0]
    if o.n >= 5:
        print(f"  {o.label:>6}: {o.eps:10.5f}  (nonrel {base}: {nr_eps[base]:10.5f}, "
              f"shift {o.eps - nr_eps[base]:+.5f})")
print(f"\nTotal-energy change from relativity: "
      f"{rel.energies['Etot'] - nr.energies['Etot']:.3f} Ha")
