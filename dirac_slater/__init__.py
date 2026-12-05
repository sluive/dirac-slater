"""Atomic Kohn-Sham solver with Slater exchange: Dirac, ZORA, X2C, DKH and Schroedinger."""
from .constants import C_LIGHT
from .nucleus import make_nucleus, PointNucleus, GaussianNucleus, FermiNucleus, UniformNucleus
from .scf import solve_atom, AtomResult
from .shooting import LogMesh, EigenError

__version__ = "0.3.0"
__all__ = ["solve_atom", "AtomResult", "make_nucleus", "PointNucleus", "GaussianNucleus",
           "FermiNucleus", "UniformNucleus", "LogMesh", "EigenError", "C_LIGHT"]
