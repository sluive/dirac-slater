"""Nuclear charge models: point, Gaussian, Fermi and uniform sphere.

Each model gives the electron-nucleus potential V(r) in Hartree. Sizes follow
Visscher & Dyall, At. Data Nucl. Data Tables 67, 207 (1997):
rms radius = (0.836 A^(1/3) + 0.570) fm, Fermi skin thickness 2.30 fm.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import cumulative_simpson
from scipy.interpolate import CubicSpline
from scipy.special import erf

from .constants import FM

# Default mass numbers (most abundant or longest-lived isotope), Z = 1..92.
MASS_NUMBER = [
    1, 4, 7, 9, 11, 12, 14, 16, 19, 20, 23, 24, 27, 28, 31, 32, 35, 40, 39, 40,
    45, 48, 51, 52, 55, 56, 59, 58, 63, 64, 69, 74, 75, 80, 79, 84, 85, 88, 89, 90,
    93, 98, 98, 102, 103, 106, 107, 114, 115, 120, 121, 130, 127, 132, 133, 138, 139, 140, 141, 142,
    145, 152, 153, 158, 159, 164, 165, 166, 169, 174, 175, 180, 181, 184, 187, 192, 193, 195, 197, 202,
    205, 208, 209, 209, 210, 222, 223, 226, 227, 232, 231, 238,
]


def rms_radius(A):
    """Root-mean-square nuclear charge radius in bohr for mass number A."""
    return (0.836 * A ** (1.0 / 3.0) + 0.570) * FM


@dataclass
class PointNucleus:
    Z: float
    is_point = True
    name = "point"

    def potential(self, r):
        return -self.Z / np.asarray(r, dtype=float)


@dataclass
class GaussianNucleus:
    """rho(r) ~ exp(-xi r^2), xi = 3 / (2 rms^2); V(r) = -Z erf(sqrt(xi) r) / r."""
    Z: float
    rms: float
    is_point = False
    name = "gaussian"

    @property
    def xi(self):
        return 1.5 / self.rms**2

    def potential(self, r):
        r = np.asarray(r, dtype=float)
        return -self.Z * erf(np.sqrt(self.xi) * r) / r


@dataclass
class UniformNucleus:
    """Homogeneously charged sphere of radius R0 = sqrt(5/3) rms.

    V has a discontinuous second derivative at R0, so grid-based solvers converge more
    slowly for this model than for the smooth ones.
    """
    Z: float
    rms: float
    is_point = False
    name = "uniform"

    @property
    def radius(self):
        return np.sqrt(5.0 / 3.0) * self.rms

    def potential(self, r):
        r = np.asarray(r, dtype=float)
        R0 = self.radius
        inside = -self.Z / (2.0 * R0) * (3.0 - (r / R0) ** 2)
        return np.where(r < R0, inside, -self.Z / r)


@dataclass
class FermiNucleus:
    """Two-parameter Fermi distribution rho(r) ~ 1 / (1 + exp((r - C)/a)).

    a = T / (4 ln 3) with skin thickness T; the half-density radius C follows from the
    rms radius, C^2 = (5/3) rms^2 - (7/3) pi^2 a^2. The potential is obtained by
    numerical integration of the charge density.
    """
    Z: float
    rms: float
    skin: float = 2.30 * FM
    is_point = False
    name = "fermi"
    _q: object = field(default=None, repr=False)
    _w: object = field(default=None, repr=False)
    _smax: float = field(default=0.0, repr=False)
    _wtot: float = field(default=0.0, repr=False)

    @property
    def a(self):
        return self.skin / (4.0 * np.log(3.0))

    @property
    def half_radius(self):
        c2 = 5.0 / 3.0 * self.rms**2 - 7.0 / 3.0 * np.pi**2 * self.a**2
        if c2 <= 0.0:
            raise ValueError("the Fermi model is not defined for a nucleus this small "
                             "(rms radius below the skin thickness scale, e.g. H and He); "
                             "use the Gaussian model")
        return np.sqrt(c2)

    def _setup(self):
        C, a = self.half_radius, self.a
        self._smax = C + 45.0 * a
        s = np.linspace(0.0, self._smax, 40001)
        rho = 1.0 / (1.0 + np.exp((s - C) / a))
        q = cumulative_simpson(rho * s * s, x=s, initial=0.0)   # charge inside s
        w = cumulative_simpson(rho * s, x=s, initial=0.0)
        scale = self.Z / q[-1]
        self._q = CubicSpline(s, q * scale)
        self._w = CubicSpline(s, w * scale)
        self._wtot = w[-1] * scale

    def potential(self, r):
        if self._q is None:
            self._setup()
        r = np.asarray(r, dtype=float)
        rc = np.minimum(r, self._smax)
        inside = -(self._q(rc) / r + (self._wtot - self._w(rc)))
        return np.where(r < self._smax, inside, -self.Z / r)


_MODELS = {"gaussian": GaussianNucleus, "fermi": FermiNucleus, "uniform": UniformNucleus}


def make_nucleus(Z, model="point", A=None, rms=None):
    """Build a nucleus from a model name ('point', 'gaussian', 'fermi', 'uniform').

    A: mass number (default: table value). rms: charge radius in bohr (default: from A).
    """
    if not isinstance(model, str):
        return model  # already a nucleus object
    if model == "point":
        return PointNucleus(Z)
    if model not in _MODELS:
        raise ValueError(f"unknown nuclear model {model!r}")
    if rms is None:
        if A is None:
            if not 1 <= Z <= len(MASS_NUMBER):
                raise ValueError("give the mass number A or the rms radius for this Z")
            A = MASS_NUMBER[int(Z) - 1]
        rms = rms_radius(A)
    return _MODELS[model](Z, rms)
