"""Left-ventricle geometry and rule-based fibres without FEniCS/ldrb.

* :func:`lv_ellipsoid`: truncated prolate-ellipsoid LV mesh (pure NumPy), with
  the same geometry as the legacy scripts (endo a=20 mm, c=60 mm; epi a=33 mm,
  c=70 mm; base plane y=0, apex toward -y).
* :func:`mark_lv_boundaries`: endo/epi/base facets of any LV mesh, using the
  ellipsoid rule from the legacy ``Make_SubDomains`` (works on the legacy
  ``LV_mesh.xml``).
* :func:`rule_based_fibers`: LV-only Laplace-Dirichlet rule-based fibres
  (Bayer et al. 2012, Ann Biomed Eng 40:2243): two Laplace solves (transmural,
  apico-basal) give a local frame (e_c, e_l, e_t), and the fibre is rotated
  by a helix angle that varies linearly from endo to epi.

Coordinates: long axis = ``axis`` (default y, as in the legacy meshes).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import fem
from ..mesh import Mesh

__all__ = ["lv_ellipsoid", "mark_lv_boundaries", "LVFibers", "rule_based_fibers"]


def _ellipsoid_point(a, c, theta, phi, axis):
    """Point on the prolate ellipsoid x^2/a^2 + y^2/c^2 + z^2/a^2 = 1 (long axis = axis).

    theta = 0 at the apex (-c on the long axis), pi/2 at the base plane.
    """
    r = a * np.sin(theta)
    out = np.empty(np.broadcast(theta, phi).shape + (3,))
    lat = [i for i in range(3) if i != axis]
    out[..., axis] = -c * np.cos(theta)
    out[..., lat[0]] = r * np.cos(phi)
    out[..., lat[1]] = r * np.sin(phi)
    return out


def lv_ellipsoid(
    a_endo: float = 0.020, c_endo: float = 0.060,
    a_epi: float = 0.033, c_epi: float = 0.070,
    n_long: int = 16, n_circ: int = 32, n_trans: int = 4, *, axis: int = 1,
) -> Mesh:
    """Structured tetrahedral mesh of a truncated ellipsoidal LV wall.

    Built from (long, circ, trans) indices: hexahedra split into 6 tetrahedra
    (Kuhn split, conforming across the periodic seam) and an apex cap of
    wedges split into 3 tetrahedra. Facet tags "endo", "epi", "base" are set.
    """
    # theta grid uniform in arc-length-ish sense: denser near the apex is not needed here
    th = np.linspace(0.0, np.pi / 2, n_long + 1)[1:]  # rings 0..n_long-1 (apex handled separately)
    ph = np.linspace(0.0, 2 * np.pi, n_circ, endpoint=False)
    tt = np.linspace(0.0, 1.0, n_trans + 1)
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    endo = _ellipsoid_point(a_endo, c_endo, TH, PH, axis)
    epi = _ellipsoid_point(a_epi, c_epi, TH, PH, axis)
    ring = (1 - tt)[None, None, :, None] * endo[:, :, None] + tt[None, None, :, None] * epi[:, :, None]
    nl, nc, nt = n_long, n_circ, n_trans + 1
    ring_pts = ring.reshape(-1, 3)
    apex_pts = np.zeros((nt, 3))
    apex_pts[:, axis] = -((1 - tt) * c_endo + tt * c_epi)
    pts = np.vstack([ring_pts, apex_pts])
    rid = np.arange(nl * nc * nt).reshape(nl, nc, nt)
    aid = nl * nc * nt + np.arange(nt)

    # hexahedra between rings i, i+1 (Kuhn split along the 0->7 diagonal)
    I, J, K = np.meshgrid(np.arange(nl - 1), np.arange(nc), np.arange(nt - 1), indexing="ij")
    I, J, K = I.ravel(), J.ravel(), K.ravel()
    J1 = (J + 1) % nc
    v = {}
    for di in (0, 1):
        for dj in (0, 1):
            for dk in (0, 1):
                v[4 * di + 2 * dj + dk] = rid[I + di, J1 if dj else J, K + dk]
    paths = [(0, 1, 3, 7), (0, 1, 5, 7), (0, 2, 3, 7), (0, 2, 6, 7), (0, 4, 5, 7), (0, 4, 6, 7)]
    hex_tets = np.vstack([np.column_stack([v[p] for p in path]) for path in paths])

    # apex cap: wedges (apex_k, r_k[j], r_k[j+1]) x (k, k+1); order apex < r[j] < r[j+1]
    J, K = np.meshgrid(np.arange(nc), np.arange(nt - 1), indexing="ij")
    J, K = J.ravel(), K.ravel()
    a0, b0, c0 = aid[K], rid[0, J, K], rid[0, (J + 1) % nc, K]
    a1, b1, c1 = aid[K + 1], rid[0, J, K + 1], rid[0, (J + 1) % nc, K + 1]
    # Conformity: the quad (b, c) is shared with hex (i=0, j, k), whose Kuhn split
    # uses the diagonal v0-v3 = b0-c1 (also at the periodic seam, j+1 -> 0); the quad
    # (a, b) is shared with wedge j-1, where it is its (a, c) quad. Splitting every
    # wedge with diagonals a0-b1, a0-c1, b0-c1 (vertex order a < b < c) matches both.
    wedge_tets = [np.column_stack(t) for t in ((a0, b0, c0, c1), (a0, b0, b1, c1), (a0, a1, b1, c1))]
    cells = np.vstack([hex_tets] + wedge_tets)

    mesh = Mesh(pts, cells)
    mesh.facet_tags = _tag_structured(mesh, rid, aid, nl, nc, nt)
    return mesh


def _tag_structured(mesh, rid, aid, nl, nc, nt):
    endo_nodes = set(np.r_[rid[:, :, 0].ravel(), aid[0]].tolist())
    epi_nodes = set(np.r_[rid[:, :, -1].ravel(), aid[-1]].tolist())
    base_nodes = set(rid[-1].ravel().tolist())
    facets = fem.boundary_facets(mesh)
    tags = {"endo": [], "epi": [], "base": []}
    for f in facets:
        fs = set(f.tolist())
        if fs <= base_nodes:
            tags["base"].append(f)
        elif fs <= endo_nodes:
            tags["endo"].append(f)
        elif fs <= epi_nodes:
            tags["epi"].append(f)
    return {k: np.array(v, dtype=np.int64).reshape(-1, 3) for k, v in tags.items()}


def mark_lv_boundaries(mesh: Mesh, a_endo: float = 0.020, c_endo: float = 0.060, *,
                       axis: int = 1, base_tol: float = 1e-7) -> dict:
    """Endo/epi/base facets using the legacy rule (``Make_SubDomains``).

    base: facet centroid on the plane ``x[axis] > -base_tol``;
    endo: inside the endocardial ellipsoid (+1e-7 tolerance, as in the legacy code);
    epi : every other boundary facet. Stored in ``mesh.facet_tags`` and returned.
    """
    facets = fem.boundary_facets(mesh)
    c = mesh.points[facets].mean(axis=1)
    lat = [i for i in range(3) if i != axis]
    base = c[:, axis] > -base_tol
    # facet centroids lie slightly inside a curved surface; test the vertices instead
    v = mesh.points[facets]
    rv2 = v[..., lat[0]] ** 2 + v[..., lat[1]] ** 2
    inside = rv2 < a_endo**2 * (1.0 - v[..., axis] ** 2 / c_endo**2) + 1e-7
    endo = inside.all(axis=1) & ~base
    epi = ~base & ~endo
    mesh.facet_tags = {"endo": facets[endo], "epi": facets[epi], "base": facets[base]}
    return mesh.facet_tags


@dataclass
class LVFibers:
    """Nodal orthonormal frame and the fields it was built from."""

    f: np.ndarray  # fibre
    s: np.ndarray  # sheet
    n: np.ndarray  # sheet normal
    e_c: np.ndarray  # circumferential
    e_l: np.ndarray  # longitudinal (apex -> base)
    e_t: np.ndarray  # transmural (endo -> epi)
    transmural: np.ndarray  # Laplace solution, 0 endo -> 1 epi
    apicobasal: np.ndarray  # Laplace solution, 0 apex -> 1 base
    helix: np.ndarray  # prescribed helix angle (deg)


def _unit(v, fallback=None):
    nrm = np.linalg.norm(v, axis=1, keepdims=True)
    bad = nrm[:, 0] < 1e-12
    out = v / np.where(nrm < 1e-12, 1.0, nrm)
    if fallback is not None and bad.any():
        out[bad] = fallback[bad]
    return out


def rule_based_fibers(
    mesh: Mesh,
    *,
    alpha_endo: float = 60.0,
    alpha_epi: float = -60.0,
    beta_endo: float = 0.0,
    beta_epi: float = 0.0,
    apex: int | None = None,
    axis: int = 1,
    tags: dict | None = None,
) -> LVFibers:
    """LV rule-based fibres (Bayer et al. 2012, single-ventricle case).

    1. transmural ``t``: Laplace, t=0 on endo, t=1 on epi;
    2. apico-basal ``ab``: Laplace, ab=1 on base, ab=0 at the apex node;
    3. frame: e_l = grad(ab)/|.|, e_t = grad(t) orthogonalised to e_l,
       e_c = e_l x e_t;
    4. helix angle alpha(t) = alpha_endo + (alpha_epi - alpha_endo) t,
       f = cos(alpha) e_c + sin(alpha) e_l; sheet angle beta(t) rotates
       s = e_t about f; n = f x s.

    Defaults (+60 / -60 deg) are those of the legacy ldrb runs. ``apex``
    defaults to the epicardial node farthest from the base plane.
    """
    tags = tags or mesh.facet_tags
    endo = fem.facet_nodes(tags["endo"])
    epi = fem.facet_nodes(tags["epi"])
    base = fem.facet_nodes(tags["base"])
    if apex is None:
        apex = int(epi[np.argmin(mesh.points[epi, axis])])

    t = fem.solve_dirichlet(mesh, [(endo, 0.0), (epi, 1.0)])
    ab = fem.solve_dirichlet(mesh, [(base, 1.0), ([apex], 0.0)])

    long_fallback = np.zeros((mesh.n_points, 3))
    long_fallback[:, axis] = 1.0
    e_l = _unit(fem.nodal_gradients(mesh, ab), long_fallback)
    gt = fem.nodal_gradients(mesh, t)
    gt = gt - np.sum(gt * e_l, axis=1, keepdims=True) * e_l
    # fallback for e_t where grad(t) is parallel to e_l (apex): radial direction
    radial = mesh.points.copy()
    radial[:, axis] = 0.0
    radial = _unit(radial, np.tile(np.roll([1.0, 0.0, 0.0], axis + 1), (mesh.n_points, 1)))
    e_t = _unit(gt, radial)
    e_c = np.cross(e_l, e_t)

    alpha = np.radians(alpha_endo + (alpha_epi - alpha_endo) * t)
    beta = np.radians(beta_endo + (beta_epi - beta_endo) * t)
    f = np.cos(alpha)[:, None] * e_c + np.sin(alpha)[:, None] * e_l
    # sheet: e_t rotated about f by beta (e_t is orthogonal to f)
    s = np.cos(beta)[:, None] * e_t + np.sin(beta)[:, None] * np.cross(f, e_t)
    n = np.cross(f, s)
    return LVFibers(f, s, n, e_c, e_l, e_t, t, ab, np.degrees(alpha))
