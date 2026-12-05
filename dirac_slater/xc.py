"""Local exchange-correlation functionals (spin-unpolarised).

All functions take the density rho(r) and return (eps_xc, v_xc): the energy
per electron and the potential, in Hartree atomic units.
"""
import numpy as np

_RHO_MIN = 1e-30


def slater_exchange(rho, alpha=2.0 / 3.0):
    """Slater X-alpha exchange.

    E_x = -(9/8) alpha (3/pi)^(1/3) int rho^(4/3).
    alpha = 2/3 is Dirac (LDA) exchange; ~0.7 is Slater's original X-alpha.
    """
    rho = np.maximum(rho, _RHO_MIN)
    eps = -(9.0 / 8.0) * alpha * (3.0 / np.pi) ** (1.0 / 3.0) * rho ** (1.0 / 3.0)
    return eps, (4.0 / 3.0) * eps


def relativistic_exchange_factors(rho, c):
    """MacDonald-Vosko relativistic correction to LDA exchange.

    Returns (Phi, R) such that eps_x^rel = Phi * eps_x and v_x^rel = R * v_x,
    with beta = (3 pi^2 rho)^(1/3) / c the Fermi momentum over c.
    """
    rho = np.maximum(rho, _RHO_MIN)
    beta = (3.0 * np.pi**2 * rho) ** (1.0 / 3.0) / c
    eta = np.sqrt(1.0 + beta**2)
    ash = np.arcsinh(beta)
    small = beta < 1e-3
    bs = np.where(small, 1.0, beta)  # avoid 0/0 in the unused branch
    a = np.where(small, 2.0 * beta / 3.0 - beta**3 / 5.0, (bs * eta - ash) / bs**2)
    phi = 1.0 - 1.5 * a**2
    r = np.where(small, 1.0 - beta**2, -0.5 + 1.5 * ash / (bs * eta))
    return phi, r


def vwn_correlation(rho):
    """Vosko-Wilk-Nusair (VWN5) paramagnetic correlation, fit to Ceperley-Alder."""
    A, b, c, x0 = 0.0310907, 3.72744, 12.9352, -0.10498
    rho = np.maximum(rho, _RHO_MIN)
    rs = (3.0 / (4.0 * np.pi * rho)) ** (1.0 / 3.0)
    x = np.sqrt(rs)
    X = x * x + b * x + c
    X0 = x0 * x0 + b * x0 + c
    Q = np.sqrt(4.0 * c - b * b)
    at = np.arctan(Q / (2.0 * x + b))
    eps = A * (
        np.log(x * x / X)
        + 2.0 * b / Q * at
        - b * x0 / X0 * (np.log((x - x0) ** 2 / X) + 2.0 * (b + 2.0 * x0) / Q * at)
    )
    d = (2.0 * x + b) ** 2 + Q * Q
    deps_dx = A * (
        2.0 / x
        - (2.0 * x + b) / X
        - 4.0 * b / d
        - b * x0 / X0 * (2.0 / (x - x0) - (2.0 * x + b) / X - 4.0 * (b + 2.0 * x0) / d)
    )
    # v_c = eps - (rs/3) d eps/d rs, with d/d rs = (1/(2x)) d/dx
    return eps, eps - x / 6.0 * deps_dx


def lda(rho, alpha=2.0 / 3.0, correlation=True, c=None):
    """Slater exchange (+ optional VWN correlation, + optional relativistic correction).

    c: speed of light; if given, the MacDonald-Vosko correction is applied to exchange.
    """
    ex, vx = slater_exchange(rho, alpha)
    if c is not None:
        phi, r = relativistic_exchange_factors(rho, c)
        ex, vx = ex * phi, vx * r
    if correlation:
        ec, vc = vwn_correlation(rho)
        ex, vx = ex + ec, vx + vc
    return ex, vx
