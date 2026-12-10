"""GPU backend tests (CuPy). Skipped when no CUDA device/driver is available."""

import numpy as np
import pytest

import klfields as kf
from klfields import mesh as km
from klfields.gpu import HAS_GPU

pytestmark = pytest.mark.skipif(not HAS_GPU, reason="no CUDA device (CuPy + NVIDIA driver required)")

COVS = [
    kf.SquaredExponential(sigma=0.7, length_scale=(0.5, 0.3, 0.4)),
    kf.Exponential(sigma=1.2, length_scale=0.3),
    kf.Matern32(length_scale=0.4),
    kf.Matern52(length_scale=0.4),
    kf.RationalQuadratic(length_scale=0.4, alpha=1.5),
    kf.Isotropic(rho=lambda r: np.exp(-r) * np.cos(0.5 * r), length_scale=0.4),
]


@pytest.mark.parametrize("cov", COVS, ids=lambda c: type(c).__name__)
def test_gpu_matches_cpp_operator(cov):
    from klfields.backends import CovarianceOperator

    pts = np.random.default_rng(0).random((700, 3))
    X = np.random.default_rng(1).standard_normal((700, 3))
    cpu = CovarianceOperator(cov, pts, "cpp")
    gpu = CovarianceOperator(cov, pts, "cuda")
    np.testing.assert_allclose(gpu.matmat(X), cpu.matmat(X), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(gpu.dense(), cpu.dense(), atol=1e-12)


def test_gpu_mixed_precision_close():
    from klfields.backends import CovarianceOperator

    pts = np.random.default_rng(0).random((1000, 2))
    X = np.random.default_rng(1).standard_normal((1000, 2))
    cov = kf.SquaredExponential(length_scale=0.2)
    ref = CovarianceOperator(cov, pts, "cpp").matmat(X)
    mix = CovarianceOperator(cov, pts, "cuda", precision="mixed").matmat(X)
    np.testing.assert_allclose(mix, ref, rtol=1e-4, atol=1e-4)


def test_gpu_solve_matches_cpu():
    m = km.box(1.0, 0.5, 0.5, 8, 4, 4)
    cov = kf.Matern52(sigma=0.5, length_scale=0.3)
    ref = kf.solve(m, cov, 8, backend="cpp")
    for method, mf in [("eigh", False), ("lanczos", True), ("block", True)]:
        kl = kf.solve(m, cov, 8, backend="cuda", method=method, matrix_free=mf)
        np.testing.assert_allclose(kl.eigenvalues, ref.eigenvalues, rtol=1e-8)
