"""Minimal simplicial mesh container and P1 mass matrices.

The package deliberately does not depend on FEniCS: the KL Galerkin problem only
needs nodal coordinates and the P1 mass matrix. Users of FEniCS/dolfinx,
scikit-fem, etc. can pass their own mass matrix to :func:`klfields.solve`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import factorial

import numpy as np
from scipy import sparse

__all__ = ["Mesh", "mass_matrix", "lumped_mass", "interval", "rectangle", "box", "read"]


@dataclass
class Mesh:
    """Nodal coordinates ``points (n, dim)`` and simplices ``cells (ncells, k+1)``.

    ``k`` (topological dimension) may be smaller than ``dim``, e.g. a triangle
    surface embedded in 3D.
    """

    points: np.ndarray
    cells: np.ndarray
    #: named boundary facet sets, e.g. {"endo": (nf, tdim) node indices}
    facet_tags: dict = field(default_factory=dict)

    def __post_init__(self):
        self.points = np.ascontiguousarray(np.atleast_2d(self.points), dtype=float)
        self.cells = np.ascontiguousarray(self.cells, dtype=np.int64)

    @property
    def n_points(self) -> int:
        return self.points.shape[0]

    @property
    def dim(self) -> int:
        return self.points.shape[1]

    @property
    def tdim(self) -> int:
        return self.cells.shape[1] - 1

    def cell_volumes(self) -> np.ndarray:
        """Length/area/volume of each simplex (works for embedded simplices)."""
        x = self.points[self.cells]  # (nc, k+1, dim)
        E = x[:, 1:, :] - x[:, :1, :]  # (nc, k, dim)
        G = np.einsum("cid,cjd->cij", E, E)  # Gram matrix
        return np.sqrt(np.abs(np.linalg.det(G))) / factorial(self.tdim)


def mass_matrix(mesh: Mesh) -> sparse.csr_matrix:
    """Consistent P1 mass matrix ``M_ij = int phi_i phi_j``.

    Element matrix for a k-simplex: ``|K| / ((k+1)(k+2)) * (1 + delta_ij)``.
    """
    k1 = mesh.tdim + 1
    vol = mesh.cell_volumes()
    local = (np.ones((k1, k1)) + np.eye(k1)) / (k1 * (k1 + 1))
    data = (vol[:, None, None] * local[None]).ravel()
    rows = np.repeat(mesh.cells, k1, axis=1).ravel()
    cols = np.tile(mesh.cells, (1, k1)).ravel()
    n = mesh.n_points
    return sparse.csr_matrix((data, (rows, cols)), shape=(n, n))


def lumped_mass(mesh_or_M) -> np.ndarray:
    """Row-sum lumped mass (nodal quadrature weights)."""
    M = mass_matrix(mesh_or_M) if isinstance(mesh_or_M, Mesh) else mesh_or_M
    return np.asarray(M.sum(axis=1)).ravel()


# --- structured generators (tests, examples, benchmarks) ---------------------


def interval(a: float, b: float, n: int) -> Mesh:
    x = np.linspace(a, b, n + 1)[:, None]
    cells = np.column_stack([np.arange(n), np.arange(1, n + 1)])
    return Mesh(x, cells)


def rectangle(lx: float, ly: float, nx: int, ny: int) -> Mesh:
    xs, ys = np.linspace(0, lx, nx + 1), np.linspace(0, ly, ny + 1)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    pts = np.column_stack([X.ravel(), Y.ravel()])
    idx = np.arange((nx + 1) * (ny + 1)).reshape(nx + 1, ny + 1)
    a, b = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel()
    c, d = idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    cells = np.vstack([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
    return Mesh(pts, cells)


def box(lx: float, ly: float, lz: float, nx: int, ny: int, nz: int) -> Mesh:
    """Structured tetrahedral mesh (6 tets per hexahedron, Kuhn split)."""
    xs, ys, zs = (np.linspace(0, L, m + 1) for L, m in ((lx, nx), (ly, ny), (lz, nz)))
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    idx = np.arange(pts.shape[0]).reshape(nx + 1, ny + 1, nz + 1)
    v = [idx[i : i + nx, j : j + ny, k : k + nz].ravel() for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    # corners v[ijk] with ijk in binary order; Kuhn split along the 0 -> 7 diagonal
    paths = [(0, 1, 3, 7), (0, 1, 5, 7), (0, 2, 3, 7), (0, 2, 6, 7), (0, 4, 5, 7), (0, 4, 6, 7)]
    cells = np.vstack([np.column_stack([v[p] for p in path]) for path in paths])
    return Mesh(pts, cells)


def read(path: str, cell_type: str | None = None) -> Mesh:
    """Read any meshio-supported file (gmsh .msh, .vtu, .xdmf, legacy dolfin .xml, ...).

    Gmsh physical groups on facets (triangles of a tet mesh, lines of a
    triangle mesh) become ``mesh.facet_tags`` by physical name (or tag number).
    """
    try:
        import meshio
    except ImportError as e:  # pragma: no cover
        raise ImportError("klfields.mesh.read requires meshio: pip install klfields[io]") from e
    m = meshio.read(path)
    order = ["tetra", "triangle", "line"] if cell_type is None else [cell_type]
    for ct in order:
        blocks = [c.data for c in m.cells if c.type == ct]
        if blocks:
            pts = m.points
            # drop a trailing all-zero z column for planar meshes
            if ct != "tetra" and pts.shape[1] == 3 and np.allclose(pts[:, 2], 0.0):
                pts = pts[:, :2]
            return Mesh(pts, np.vstack(blocks), _gmsh_facet_tags(m, ct))
    raise ValueError(f"no simplicial cells ({order}) found in {path}")


def _gmsh_facet_tags(m, cell_type: str) -> dict:
    facet_type = {"tetra": "triangle", "triangle": "line", "line": "vertex"}[cell_type]
    phys = m.cell_data.get("gmsh:physical")
    if phys is None:
        return {}
    names = {int(v[0]): k for k, v in getattr(m, "field_data", {}).items()}
    tags: dict = {}
    for block, ids in zip(m.cells, phys):
        if block.type != facet_type:
            continue
        for t in np.unique(ids):
            key = names.get(int(t), str(int(t)))
            sel = np.sort(block.data[ids == t], axis=1)
            tags[key] = np.vstack([tags[key], sel]) if key in tags else sel
    return tags
