"""Readers for the text files produced by the pre-package workflow (legacy/)."""

from __future__ import annotations

import numpy as np
from scipy import sparse

__all__ = ["read_legacy_points", "read_legacy_mass", "write_vtu"]


def read_legacy_points(path: str) -> np.ndarray:
    """``coordinates_*.txt`` / ``my_points.txt``: one row per spatial dimension -> (n, dim)."""
    p = np.loadtxt(path)
    return np.ascontiguousarray(p.T if p.shape[0] <= 3 else p)


def read_legacy_mass(path: str, n: int | None = None) -> sparse.csr_matrix:
    """``Matrix_M_*.txt``: ``row col value`` triplets exported from dolfin."""
    t = np.loadtxt(path)
    i, j = t[:, 0].astype(np.int64), t[:, 1].astype(np.int64)
    n = n or int(max(i.max(), j.max()) + 1)
    return sparse.csr_matrix((t[:, 2], (i, j)), shape=(n, n))


def write_vtu(path: str, mesh, point_data: dict) -> None:
    """Write a mesh with nodal fields (modes, samples) for ParaView. Needs meshio."""
    import meshio

    ctype = {2: "line", 3: "triangle", 4: "tetra"}[mesh.cells.shape[1]]
    meshio.write(path, meshio.Mesh(mesh.points, [(ctype, mesh.cells)], point_data=point_data))
