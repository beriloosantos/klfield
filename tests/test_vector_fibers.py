import numpy as np

import klfields as kf
from klfields import mesh as km
from klfields.applications.fibers import mean_dispersion_index, perturb_fibers


def test_vector_kl_covariance():
    m = km.rectangle(1.0, 1.0, 12, 12)
    scalar = kf.solve(m, kf.SquaredExponential(length_scale=0.4), 30)
    B = np.array([[1.0, 0.6], [0.6, 2.0]])
    v = kf.vector_kl(scalar, B)
    s = v.sample(20000, rng=0)  # (s, n, 2)
    emp = np.einsum("snp,snq->pq", s, s) / (s.shape[0] * s.shape[1])
    # spatially averaged component covariance ~ B * (captured variance fraction)
    frac = (scalar.modes**2 @ scalar.eigenvalues).mean()
    np.testing.assert_allclose(emp, B * frac, rtol=0.06, atol=0.03)
    assert v.modes().shape == (v.n_modes, m.n_points, 2)


def test_fiber_rotation_keeps_unit_norm_and_frame():
    rng = np.random.default_rng(0)
    f = np.tile([1.0, 0.0, 0.0], (100, 1))
    s = np.tile([0.0, 1.0, 0.0], (100, 1))
    ang = rng.normal(0, 0.3, 100)
    fr, sr = perturb_fibers(f, ang, s=s)
    np.testing.assert_allclose(np.linalg.norm(fr, axis=1), 1.0)
    np.testing.assert_allclose(np.sum(fr * sr, axis=1), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.arccos(np.clip(fr[:, 0], -1, 1)), np.abs(ang), atol=1e-12)


def test_mdi_limits():
    """MDI = 1 for perfectly aligned fibres, -> 0 for isotropic dispersion."""
    rng = np.random.default_rng(1)
    pts = rng.random((400, 3))
    aligned = np.tile([0.0, 0.0, 1.0], (400, 1))
    np.testing.assert_allclose(mean_dispersion_index(pts, aligned, 0.3), 1.0)
    iso = rng.standard_normal((400, 3))
    assert mean_dispersion_index(pts, iso, 0.5).mean() < 0.3


def test_perturb_frame_axes():
    from klfields.applications.fibers import perturb_frame, sample_frame_angles

    rng = np.random.default_rng(2)
    n = 50
    f = np.tile([1.0, 0.0, 0.0], (n, 1))
    s = np.tile([0.0, 1.0, 0.0], (n, 1))
    # rotation about f only: fibre unchanged, sheet rotates
    a = rng.normal(0, 0.4, n)
    f1, s1, n1 = perturb_frame(f, s, angles={"f": a})
    np.testing.assert_allclose(f1, f, atol=1e-12)
    # all three axes: frame stays orthonormal and right-handed
    ang = {ax: rng.normal(0, 0.3, n) for ax in "fsn"}
    f3, s3, n3 = perturb_frame(f, s, angles=ang)
    for u, v in ((f3, s3), (f3, n3), (s3, n3)):
        np.testing.assert_allclose(np.sum(u * v, axis=1), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.cross(f3, s3), n3, atol=1e-12)


def test_sample_frame_angles_iso_aniso():
    from klfields.applications.fibers import sample_frame_angles

    m = km.rectangle(1.0, 1.0, 10, 10)
    k1 = kf.solve(m, kf.SquaredExponential(sigma=0.1, length_scale=0.3), 8)
    k2 = kf.solve(m, kf.SquaredExponential(sigma=0.3, length_scale=0.3), 8)
    iso = sample_frame_angles(k1, axes=("n", "s"), n_samples=3, rng=0)
    assert set(iso) == {"n", "s"} and iso["n"].shape == (3, m.n_points)
    assert not np.allclose(iso["n"], iso["s"])  # independent germs
    aniso = sample_frame_angles({"n": k1, "s": k2}, n_samples=2000, rng=0)
    np.testing.assert_allclose(aniso["s"].std() / aniso["n"].std(), 3.0, rtol=0.05)


def test_grid_dispersion_index_limits():
    from klfields.applications.fibers import grid_dispersion_index

    rng = np.random.default_rng(1)
    pts = rng.random((20000, 3))
    aligned = np.tile([0.0, 0.0, 1.0], (len(pts), 1))
    mdi, box = grid_dispersion_index(pts, aligned, n_boxes=5)
    np.testing.assert_allclose(mdi, 1.0, atol=1e-12)
    iso = rng.standard_normal((len(pts), 3))
    mdi_iso, _ = grid_dispersion_index(pts, iso, n_boxes=5)
    assert np.nanmax(mdi_iso) < 0.25
    assert box.shape == (len(pts),) and mdi.ravel()[box].shape == (len(pts),)
