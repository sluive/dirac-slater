"""Electron configurations and orbital bookkeeping."""
from dataclasses import dataclass, field
import re

import numpy as np

SYMBOLS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce "
    "Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn "
    "Fr Ra Ac Th Pa U"
).split()
L_LETTERS = "spdfg"
_CORES = {"He": 2, "Ne": 10, "Ar": 18, "Kr": 36, "Xe": 54, "Rn": 86}
_MADELUNG = sorted(
    [(n, l) for n in range(1, 8) for l in range(0, min(n, 4))], key=lambda t: (t[0] + t[1], t[0])
)
# Ground-state configurations that deviate from the Madelung order.
_EXCEPTIONS = {
    24: "[Ar] 3d5 4s1", 29: "[Ar] 3d10 4s1", 41: "[Kr] 4d4 5s1", 42: "[Kr] 4d5 5s1",
    44: "[Kr] 4d7 5s1", 45: "[Kr] 4d8 5s1", 46: "[Kr] 4d10", 47: "[Kr] 4d10 5s1",
    57: "[Xe] 5d1 6s2", 58: "[Xe] 4f1 5d1 6s2", 64: "[Xe] 4f7 5d1 6s2",
    78: "[Xe] 4f14 5d9 6s1", 79: "[Xe] 4f14 5d10 6s1",
    89: "[Rn] 6d1 7s2", 90: "[Rn] 6d2 7s2", 91: "[Rn] 5f2 6d1 7s2", 92: "[Rn] 5f3 6d1 7s2",
}


def _madelung(nelec):
    shells = {}
    for n, l in _MADELUNG:
        if nelec <= 0:
            break
        k = min(nelec, 4 * l + 2)
        shells[(n, l)] = float(k)
        nelec -= k
    return shells


def parse_config(config):
    """'[Xe] 4f14 5d9 6s1' -> {(n, l): occupation}. Occupations may be fractional."""
    shells = {}
    for tok in config.split():
        m = re.fullmatch(r"\[(\w+)\]", tok)
        if m:
            if m.group(1) not in _CORES:
                raise ValueError(f"unknown noble-gas core {tok!r}")
            shells.update(_madelung(_CORES[m.group(1)]))
            continue
        m = re.fullmatch(r"(\d)([spdfg])([\d.]+)", tok)
        if not m:
            raise ValueError(f"cannot parse configuration token {tok!r}")
        n, l, occ = int(m.group(1)), L_LETTERS.index(m.group(2)), float(m.group(3))
        if l >= n or occ > 4 * l + 2:
            raise ValueError(f"impossible shell {tok!r}")
        shells[(n, l)] = occ
    return {k: v for k, v in shells.items() if v > 0}


def ground_config(Z):
    """Ground-state configuration of the neutral atom, Z = 1..92."""
    if Z in _EXCEPTIONS:
        return parse_config(_EXCEPTIONS[Z])
    return _madelung(Z)


def l_of_kappa(kappa):
    return kappa if kappa > 0 else -kappa - 1


@dataclass
class Orbital:
    n: int
    l: int
    kappa: int | None      # None for spin-free (Schroedinger) shells
    occ: float
    eps: float = 0.0
    eps_scaled: float | None = None   # scaled-ZORA eigenvalue (ZORA only)
    P: np.ndarray = field(default=None, repr=False)   # large component r*R(r) on the mesh
    Q: np.ndarray = field(default=None, repr=False)   # small component (Dirac), else None

    @property
    def label(self):
        s = f"{self.n}{L_LETTERS[self.l]}"
        return s if self.kappa is None else f"{s}{2 * abs(self.kappa) - 1}/2"

    @property
    def density(self):
        """Radial density P^2 (+ Q^2); integrates to 1 over r."""
        return self.P**2 if self.Q is None else self.P**2 + self.Q**2


def build_orbitals(shells, spin_orbit, split="statistical"):
    """Turn {(n, l): occ} into orbitals. With spin-orbit, l > 0 shells split into j = l -/+ 1/2.

    split='statistical': occupations proportional to 2j+1 (the NIST convention).
    split='jj': fill j = l - 1/2 first.
    """
    orbs = []
    for (n, l), occ in sorted(shells.items()):
        if not spin_orbit:
            orbs.append(Orbital(n, l, None, occ))
        elif l == 0:
            orbs.append(Orbital(n, 0, -1, occ))
        else:
            cap_lo = 2 * l  # j = l - 1/2 (kappa = l); j = l + 1/2 has kappa = -l-1
            if split == "statistical":
                o_lo = occ * cap_lo / (4 * l + 2)
            elif split == "jj":
                o_lo = min(occ, cap_lo)
            else:
                raise ValueError(f"unknown split {split!r}")
            orbs.append(Orbital(n, l, l, o_lo))
            orbs.append(Orbital(n, l, -l - 1, occ - o_lo))
    return orbs
