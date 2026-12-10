"""Minimal P1 finite element toolkit (pure NumPy/SciPy, no FEniCS).

Enough to run the workflows around the KL expansion without FEniCS, which is
hard to install and has no native Windows support:

* stiffness matrices (isotropic or anisotropic conductivity per cell),
* gradients of P1 fields (per cell and averaged to the nodes),
* boundary facet extraction and marking,
* Laplace/Poisson problems with Dirichlet conditions (used by the rule-based
  fibre generator in :mod:`klfields.applications.lv`).

All routines work on :class:`klfields.mesh.Mesh` simplices whose topological
dimension equals the spatial dimension (intervals in 1D, triangles in 2D,
tetrahedra in 3D).
"""

from __future__ import annotations

from typing import Callable as _Fn, Mapping

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .mesh import Mesh, mass_matrix

__all__ = [
    "shape_gradients",
    "stiffness_matrix",
    "cell_gradients",
    "nodal_gradients",
    "boundary_facets",
    "mark_facets",
    "facet_nodes",
    "solve_dirichlet",
]


def _check_volume_mesh(mesh: Mesh) -> None:
    if mesh.tdim != mesh.dim:
        raise ValueError(f"need tdim == dim (got tdim={mesh.tdim}, dim={mesh.dim}); "
                         "embedded surfaces are supported by mass_matrix only")


def shape_gradients(mesh: Mesh) -> tuple[np.ndarray, np.ndarray]:
    """Constant gradients of the P1 basis functions on each cell.

    Returns ``(G, vol)`` with ``G`` of shape ``(ncells, dim + 1, dim)``
    (``G[c, a]`` = grad of local basis ``a`` on cell ``c``) and cell volumes.
    """
    _check_volume_mesh(mesh)
    x = mesh.points[mesh.cells]  # (nc, d+1, d)
    J = (x[:, 1:, :] - x[:, :1, :]).transpose(0, 2, 1)  # columns = edge vectors, (nc, d, d)
    det = np.linalg.det(J)
    if np.any(np.abs(det) < 1e-300):
        raise ValueError("degenerate (zero-volume) cells in mesh")
    Jinv_T = np.linalg.inv(J).transpose(0, 2, 1)  # (nc, d, d)
    d = mesh.dim
    ref = np.vstack([-np.ones((1, d)), np.eye(d)])  # reference gradients (d+1, d)
    G = np.einsum("cij,aj->cai", Jinv_T, ref)
    from math import factorial

    return G, np.abs(det) / factorial(d)


def stiffness_matrix(mesh: Mesh, conductivity=None) -> sparse.csr_matrix:
    """``K_ij = int (D grad phi_j) . grad phi_i``.

    ``conductivity``: None (identity), a scalar, an array ``(ncells,)``, a
    tensor ``(dim, dim)``, or per-cell tensors ``(ncells, dim, dim)``. Use
    tensors for anisotropic diffusion, e.g. ``D = s_t I + (s_l - s_t) f f^T``
    along cardiac fibres.
    """
    G, vol = shape_gradients(mesh)
    nc, k1, d = G.shape
    if conductivity is None:
        Ke = np.einsum("cai,cbi->cab", G, G)
    else:
        D = np.asarray(conductivity, dtype=float)
        if D.ndim == 0:
            Ke = D * np.einsum("cai,cbi->cab", G, G)
        elif D.ndim == 1:
            Ke = D[:, None, None] * np.einsum("cai,cbi->cab", G, G)
        elif D.ndim == 2:
            Ke = np.einsum("cai,ij,cbj->cab", G, D, G)
        else:
            Ke = np.einsum("cai,cij,cbj->cab", G, D, G)
    Ke *= vol[:, None, None]
    rows = np.repeat(mesh.cells, k1, axis=1).ravel()
    cols = np.tile(mesh.cells, (1, k1)).ravel()
    n = mesh.n_points
    return sparse.csr_matrix((Ke.ravel(), (rows, cols)), shape=(n, n))


def cell_gradients(mesh: Mesh, u: np.ndarray) -> np.ndarray:
    """Gradient of the P1 field ``u`` (nodal values) on each cell: ``(ncells, dim)``."""
    G, _ = shape_gradients(mesh)
    return np.einsum("cai,ca->ci", G, np.asarray(u, float)[mesh.cells])


def nodal_gradients(mesh: Mesh, u: np.ndarray) -> np.ndarray:
    """Volume-weighted average of cell gradients at each node: ``(n_points, dim)``."""
    G, vol = shape_gradients(mesh)
    g = np.einsum("cai,ca->ci", G, np.asarray(u, float)[mesh.cells]) * vol[:, None]
    out = np.zeros((mesh.n_points, mesh.dim))
    w = np.zeros(mesh.n_points)
    for a in range(mesh.cells.shape[1]):
        np.add.at(out, mesh.cells[:, a], g)
        np.add.at(w, mesh.cells[:, a], vol)
    return out / w[:, None]


def boundary_facets(mesh: Mesh) -> np.ndarray:
    """Facets (sorted node indices) that belong to exactly one cell: ``(nf, tdim)``."""
    k1 = mesh.cells.shape[1]
    faces = np.vstack([np.delete(mesh.cells, a, axis=1) for a in range(k1)])
    faces = np.sort(faces, axis=1)
    uniq, counts = np.unique(faces, axis=0, return_counts=True)
    return uniq[counts == 1]


def mark_facets(mesh: Mesh, facets: np.ndarray, predicate: _Fn[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Subset of ``facets`` whose centroid satisfies ``predicate(centroids (nf, dim)) -> bool``."""
    c = mesh.points[facets].mean(axis=1)
    return facets[np.asarray(predicate(c), dtype=bool)]


def facet_nodes(facets: np.ndarray) -> np.ndarray:
    return np.unique(np.asarray(facets).ravel())


def solve_dirichlet(
    mesh: Mesh,
    bcs: Mapping[str, tuple] | list[tuple],
    *,
    conductivity=None,
    source: np.ndarray | float | None = None,
) -> np.ndarray:
    """Solve ``-div(D grad u) = f`` with Dirichlet data; natural (zero-flux) elsewhere.

    ``bcs``: list (or dict of named entries) of ``(nodes, value)``, where
    ``value`` is a scalar or an array matching ``nodes``. Later entries win
    on shared nodes. ``source``: nodal values of ``f`` (P1 interpolant).
    """
    K = stiffness_matrix(mesh, conductivity).tocsr()
    n = mesh.n_points
    b = np.zeros(n)
    if source is not None:
        fval = np.broadcast_to(np.asarray(source, float), (n,))
        b = mass_matrix(mesh) @ fval
    u = np.zeros(n)
    fixed = np.zeros(n, dtype=bool)
    for nodes, value in (bcs.values() if isinstance(bcs, Mapping) else bcs):
        nodes = np.asarray(nodes, dtype=np.int64)
        u[nodes] = value
        fixed[nodes] = True
    if not fixed.any():
        raise ValueError("at least one Dirichlet node is required")
    free = ~fixed
    rhs = b[free] - K[free][:, fixed] @ u[fixed]
    u[free] = spsolve(K[free][:, free].tocsc(), rhs)
    return u
