import numpy as np
import pytest
from scipy.optimize import brentq

import klfields as kf
from klfields import mesh as km
from klfields.backends import CovarianceOperator


def exp_kernel_eigenvalues(a, b, n):
    """Analytic KL eigenvalues of exp(-|x-y|/b) on [-a, a] (Ghanem & Spanos 1991)."""
    c = 1.0 / b
    lam = []
    eps = 1e-12
    for k in range(n):
        # even modes: c - w tan(w a) = 0, w a in (k pi, k pi + pi/2)
        w = brentq(lambda w: c - w * np.tan(w * a), (k * np.pi + eps) / a, (k * np.pi + np.pi / 2 - eps) / a)
        lam.append(2 * c / (w**2 + c**2))
        # odd modes: w + c tan(w a) = 0, w a in (k pi + pi/2, (k+1) pi)
        w = brentq(lambda w: w + c * np.tan(w * a), (k * np.pi + np.pi / 2 + eps) / a, ((k + 1) * np.pi - eps) / a)
        lam.append(2 * c / (w**2 + c**2))
    return np.sort(lam)[::-1][:n]


@pytest.mark.parametrize("mass", ["consistent", "lumped"])
@pytest.mark.parametrize("method,matrix_free", [("eigh", False), ("lanczos", False), ("lanczos", True),
                                                ("block", False), ("block", True)])
def test_exponential_1d_matches_analytic(mass, method, matrix_free):
    m = km.interval(-1.0, 1.0, 800)
    kl = kf.solve(m, kf.Exponential(length_scale=1.0), 8, mass=mass, method=method, matrix_free=matrix_free)
    ref = exp_kernel_eigenvalues(1.0, 1.0, 8)
    np.testing.assert_allclose(kl.eigenvalues, ref, rtol=2e-3)


def test_modes_are_mass_orthonormal():
    m = km.rectangle(1.0, 1.0, 20, 20)
    kl = kf.solve(m, kf.SquaredExponential(length_scale=0.3), 10)
    M = km.mass_matrix(m)
    np.testing.assert_allclose(kl.modes.T @ (M @ kl.modes), np.eye(10), atol=1e-8)


@pytest.mark.parametrize("cov", [kf.SquaredExponential, kf.Exponential, kf.Matern32, kf.Matern52])
def test_backends_agree(cov):
    m = km.box(1.0, 0.5, 0.5, 6, 4, 4)
    c = cov(sigma=0.7, length_scale=(0.5, 0.3, 0.4))
    ref = kf.solve(m, c, 6, backend="numpy", method="eigh")
    for be, mf, meth in [("cpp", False, "lanczos"), ("cpp", True, "lanczos"), ("cpp", True, "block")]:
        kl = kf.solve(m, c, 6, backend=be, method=meth, matrix_free=mf)
        np.testing.assert_allclose(kl.eigenvalues, ref.eigenvalues, rtol=1e-8)
        # modes up to sign (fixed by convention) -> compare directly
        np.testing.assert_allclose(np.abs(kl.modes), np.abs(ref.modes), atol=1e-6)


def test_dense_packed_matmat_consistent():
    from klfields.backends import CovarianceOperator

    rng = np.random.default_rng(0)
    pts = rng.random((300, 3))
    c = kf.Matern52(sigma=2.0, length_scale=0.4)
    ref = c(pts, pts)
    op = CovarianceOperator(c, pts, "cpp")
    np.testing.assert_allclose(op.dense(), ref, atol=1e-12)
    np.testing.assert_allclose(op.packed(), ref[np.tril_indices(300)], atol=1e-12)
    X = rng.standard_normal((300, 4))
    np.testing.assert_allclose(op.matmat(X), ref @ X, atol=1e-10)
    np.testing.assert_allclose(op.cross(pts[:5]), ref[:5], atol=1e-12)


def test_variance_fraction_and_sampling():
    m = km.rectangle(1.0, 1.0, 30, 30)
    kl = kf.solve(m, kf.SquaredExponential(sigma=1.0, length_scale=0.5), 40)
    vf = kl.variance_fraction()
    assert np.all(np.diff(vf) > 0) and 0.9 < vf[-1] <= 1.0 + 1e-9
    # total variance = sigma^2 |D| for the continuous problem
    assert kl.total_variance == pytest.approx(1.0, rel=1e-2)
    s = kl.sample(4000, rng=1)
    # pointwise variance of truncated KL ~ sum lambda_k phi_k^2
    var_kl = (kl.modes**2) @ kl.eigenvalues
    np.testing.assert_allclose(s.var(axis=0).mean(), var_kl.mean(), rtol=0.05)
    assert kl.truncate(energy=0.9).n_modes <= 40


def test_nystrom_reproduces_nodal_values():
    m = km.rectangle(1.0, 1.0, 25, 25)
    kl = kf.solve(m, kf.Exponential(length_scale=0.5), 5)
    vals = kl.evaluate_modes(m.points[::37])
    np.testing.assert_allclose(vals, kl.modes[::37], atol=5e-3)


def test_legacy_kernel_regression():
    """from_legacy reproduces sigma^2 exp(-d / (2 l^2)) used in the old scripts."""
    rng = np.random.default_rng(3)
    p = rng.random((50, 2))
    s, l = 0.5, 0.3
    d = np.linalg.norm(p[:, None] - p[None], axis=-1)
    np.testing.assert_allclose(kf.from_legacy(s, l)(p, p), s**2 * np.exp(-d / (2 * l**2)), atol=1e-14)


def test_mesh_volumes():
    assert km.box(2, 3, 4, 3, 3, 3).cell_volumes().sum() == pytest.approx(24.0)
    assert km.rectangle(2, 3, 4, 5).cell_volumes().sum() == pytest.approx(6.0)
    assert km.mass_matrix(km.box(1, 1, 1, 2, 2, 2)).sum() == pytest.approx(1.0)


def test_user_isotropic_kernel_runs_compiled():
    """A Python rho(r) is tabulated and evaluated in C++; matches the exact NumPy path."""
    m = km.box(1.0, 1.0, 1.0, 5, 5, 5)
    rho = lambda r: np.exp(-r) * np.cos(0.5 * r)  # noqa: E731 (damped cosine, positive definite in 3D)
    c = kf.Isotropic(rho=rho, sigma=0.8, length_scale=0.4)
    ref = kf.solve(m, c, 6, backend="numpy", method="eigh")
    kl = kf.solve(m, c, 6, backend="cpp", method="lanczos", matrix_free=True)
    np.testing.assert_allclose(kl.eigenvalues, ref.eigenvalues, rtol=1e-6)


def test_rational_quadratic_and_default():
    m = km.rectangle(1.0, 1.0, 12, 12)
    c = kf.RationalQuadratic(sigma=1.0, length_scale=0.3, alpha=2.0)
    a = kf.solve(m, c, 5, backend="numpy")
    b = kf.solve(m, c, 5, backend="cpp", method="lanczos", matrix_free=True)
    np.testing.assert_allclose(a.eigenvalues, b.eigenvalues, rtol=1e-8)
    # large alpha -> squared exponential; default covariance is SquaredExponential
    big = kf.solve(m, kf.RationalQuadratic(length_scale=1.0, alpha=1e6), 5)
    np.testing.assert_allclose(big.eigenvalues, kf.solve(m, n_modes=5).eigenvalues, rtol=1e-4)


@pytest.mark.parametrize("cov,k", [(kf.Exponential(length_scale=0.1), 40),  # slow decay, forces restarts
                                   (kf.SquaredExponential(length_scale=2.0), 8)])  # spectrum near round-off
def test_block_krylov_hard_spectra(cov, k):
    from klfields.eigensolvers import block_krylov

    m = km.rectangle(1.0, 1.0, 30, 30)
    M = km.mass_matrix(m)
    ref = kf.solve(m, cov, k, method="eigh")
    op = CovarianceOperator(cov, m.points, "cpp")
    lam, phi, info = block_krylov(op.matmat, M, k, max_blocks=6)
    np.testing.assert_allclose(lam, ref.eigenvalues, rtol=1e-8, atol=1e-12 * ref.eigenvalues[0])
    np.testing.assert_allclose(phi.T @ (M @ phi), np.eye(k), atol=1e-10)
