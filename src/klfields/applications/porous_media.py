"""Log-normal permeability fields (flow in porous media)."""

from __future__ import annotations

import numpy as np

from ..solver import KLExpansion

__all__ = ["lognormal_permeability"]

DARCY_TO_M2 = 9.869233e-13


def lognormal_permeability(kl: KLExpansion, log10_mean, n_samples=1, *, xi=None, rng=None) -> np.ndarray:
    """K = 10 ** (log10_mean + KL sample), as in legacy/porous_media_pce.

    ``log10_mean`` is a nodal array (or scalar) of log10 permeability in m^2,
    e.g. ``np.log10(DARCY_TO_M2 * perm_darcy)``.
    """
    return 10.0 ** kl.sample(n_samples, xi=xi, mean=np.asarray(log10_mean, float), rng=rng)
