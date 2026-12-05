"""Logarithmic radial grid r_i = r_min * exp(i*h) and integration helpers."""
import numpy as np
from scipy.integrate import simpson, cumulative_simpson


class RadialGrid:
    """Exponential grid. Integrals over r are done in x = ln r, with dr = r dx."""

    def __init__(self, r_min=1e-8, r_max=100.0, n=4801):
        self.x = np.linspace(np.log(r_min), np.log(r_max), n)
        self.h = self.x[1] - self.x[0]
        self.r = np.exp(self.x)
        self.n = n

    def integrate(self, f):
        """Integral of f(r) dr from r_min to r_max."""
        return simpson(f * self.r, dx=self.h)

    def cumulative(self, f):
        """Running integral of f(r) dr from r_min to each r_i."""
        return cumulative_simpson(f * self.r, dx=self.h, initial=0.0)

    def hartree(self, u):
        """Hartree potential of the radial charge u(r) = 4 pi r^2 rho(r).

        V_H(r) = (1/r) * int_0^r u dr' + int_r^inf u/r' dr'
        """
        inner = self.cumulative(u)
        outer_cum = self.cumulative(u / self.r)
        return inner / self.r + (outer_cum[-1] - outer_cum)
