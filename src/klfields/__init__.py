"""klfields: Karhunen-Loeve expansion of random fields on finite element meshes."""

from . import covariance, mesh
from .backends import HAS_CPP, HAS_CUDA, available
from .covariance import (
    Callable, Exponential, Isotropic, Matern32, Matern52, RationalQuadratic, SquaredExponential, from_legacy,
)
from .mesh import Mesh
from .solver import KLExpansion, solve
from .vector import VectorKLExpansion, vector_kl

__version__ = "0.1.0"

__all__ = [
    "solve", "KLExpansion", "vector_kl", "VectorKLExpansion", "Mesh",
    "SquaredExponential", "Exponential", "Matern32", "Matern52", "RationalQuadratic", "Isotropic",
    "Callable", "from_legacy",
    "available", "HAS_CPP", "HAS_CUDA", "covariance", "mesh",
]
