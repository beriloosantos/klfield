from pathlib import Path

import numpy as np
import pytest

from klfields import fem
from klfields import mesh as km
from klfields.applications import lv
from klfields.applications.fibers import helix_angle

DATA = Path(__file__).resolve().parents[1] / "data"


def test_stiffness_properties_and_linear_exactness():
    m = km.box(1.0, 2.0, 0.5, 4, 5, 3)
    K = fem.stiffness_matrix(m)
    np.testing.assert_allclose(K @ np.ones(m.n_points), 0.0, atol=1e-12)
    g = np.array([0.3, -1.2, 2.0])
    u = m.points @ g
    vol = m.cell_volumes().sum()
    assert u @ (K @ u) == pytest.approx(vol * g @ g)
    np.testing.assert_allclose(fem.cell_gradients(m, u), np.tile(g, (len(m.cells), 1)), atol=1e-12)
    np.testing.assert_allclose(fem.nodal_gradients(m, u), np.tile(g, (m.n_points, 1)), atol=1e-12)


def test_anisotropic_stiffness_energy():
    m = km.rectangle(1.0, 1.0, 6, 6)
    D = np.array([[2.0, 0.5], [0.5, 1.0]])
    g = np.array([1.0, -2.0])
    u = m.points @ g
    K = fem.stiffness_matrix(m, D)
    assert u @ (K @ u) == pytest.approx(g @ D @ g)


def test_dirichlet_laplace_reproduces_linear_and_poisson():
    m = km.box(1.0, 1.0, 1.0, 5, 5, 5)
    bnd = fem.boundary_facets(m)
    left = fem.facet_nodes(fem.mark_facets(m, bnd, lambda c: c[:, 0] < 1e-12))
    right = fem.facet_nodes(fem.mark_facets(m, bnd, lambda c: c[:, 0] > 1 - 1e-12))
    u = fem.solve_dirichlet(m, [(left, 0.0), (right, 1.0)])
    np.testing.assert_allclose(u, m.points[:, 0], atol=1e-10)
    # 1D Poisson -u'' = 2, u(0)=u(1)=0 -> u = x(1-x); P1 is nodally exact in 1D
    m1 = km.interval(0.0, 1.0, 20)
    x = m1.points[:, 0]
    u1 = fem.solve_dirichlet(m1, [([0], 0.0), ([20], 0.0)], source=2.0)
    np.testing.assert_allclose(u1, x * (1 - x), atol=1e-12)


def test_boundary_facets_area():
    m = km.box(1.0, 2.0, 3.0, 3, 4, 5)
    f = fem.boundary_facets(m)
    x = m.points[f]
    area = 0.5 * np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1).sum()
    assert area == pytest.approx(2 * (1 * 2 + 1 * 3 + 2 * 3))


def test_lv_ellipsoid_mesh_is_valid():
    m = lv.lv_ellipsoid(n_long=12, n_circ=24, n_trans=3)
    vols = m.cell_volumes()
    assert vols.min() > 0
    exact = 2.0 / 3.0 * np.pi * (0.033**2 * 0.070 - 0.020**2 * 0.060)  # half-ellipsoid shell
    assert vols.sum() == pytest.approx(exact, rel=0.05)
    # conforming: every interior facet is shared by exactly two cells, the boundary is closed
    tags = m.facet_tags
    nb = sum(len(v) for v in tags.values())
    assert nb == len(fem.boundary_facets(m)) and all(len(v) for v in tags.values())
    # the same tags are found by the legacy geometric rule
    t2 = lv.mark_lv_boundaries(lv.lv_ellipsoid(n_long=12, n_circ=24, n_trans=3))
    for k in ("endo", "epi", "base"):
        assert len(t2[k]) == len(tags[k])


def test_rule_based_fibers_frame_and_helix():
    m = lv.lv_ellipsoid(n_long=12, n_circ=24, n_trans=4)
    fb = lv.rule_based_fibers(m, alpha_endo=60, alpha_epi=-60, beta_endo=-20, beta_epi=20)
    for a in (fb.f, fb.s, fb.n):
        np.testing.assert_allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-10)
    np.testing.assert_allclose(np.sum(fb.f * fb.s, 1), 0.0, atol=1e-10)
    np.testing.assert_allclose(np.cross(fb.f, fb.s), fb.n, atol=1e-10)
    assert fb.transmural.min() == pytest.approx(0) and fb.transmural.max() == pytest.approx(1)
    np.testing.assert_allclose(helix_angle(fb.f, fb.e_c, fb.e_l), fb.helix, atol=1e-8)
    endo = fem.facet_nodes(m.facet_tags["endo"])
    epi = fem.facet_nodes(m.facet_tags["epi"])
    np.testing.assert_allclose(fb.helix[endo], 60.0)
    np.testing.assert_allclose(fb.helix[epi], -60.0)
    # away from the apex, e_l is close to the long axis and e_t to the radial direction
    mid = (m.points[:, 1] > -0.04) & (m.points[:, 1] < -0.01)
    assert np.mean(np.abs(fb.e_l[mid, 1])) > 0.8


def test_legacy_lv_mesh_roundtrip():
    m = km.read(str(DATA / "meshes" / "LV_mesh_3_6395" / "mesh_3_6395.xml"))
    assert m.n_points == 1786 and len(m.cells) == 6395
    tags = lv.mark_lv_boundaries(m)
    assert all(len(tags[k]) > 0 for k in ("endo", "epi", "base"))
    fb = lv.rule_based_fibers(m)
    np.testing.assert_allclose(np.linalg.norm(fb.f, axis=1), 1.0, atol=1e-10)


def test_frame_axes_meaning_on_lv():
    """About s (transmural) -> helix angle changes by exactly the angle; about n -> helix unchanged."""
    from klfields.applications.fibers import perturb_frame

    m = lv.lv_ellipsoid(n_long=10, n_circ=20, n_trans=3)
    fb = lv.rule_based_fibers(m)
    a = np.full(m.n_points, np.radians(7.0))
    f_s, _, _ = perturb_frame(fb.f, fb.s, fb.n, angles={"s": a})
    f_n, _, _ = perturb_frame(fb.f, fb.s, fb.n, angles={"n": a})
    dh = (helix_angle(f_s, fb.e_c, fb.e_l) - fb.helix + 180) % 360 - 180
    np.testing.assert_allclose(np.abs(dh), 7.0, atol=1e-8)
    np.testing.assert_allclose(helix_angle(f_n, fb.e_c, fb.e_l), fb.helix, atol=1e-8)
    np.testing.assert_allclose(np.abs(np.sum(f_n * fb.e_t, 1)), np.sin(np.radians(7.0)), atol=1e-10)
