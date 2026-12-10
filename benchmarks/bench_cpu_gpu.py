"""Matrix-free covariance product and full KL solve: C++/OpenMP vs GPU (FP64, mixed).

Usage: python benchmarks/bench_cpu_gpu.py [n1 n2 ...]   (2D rectangle meshes)
"""

import sys
import time

import numpy as np

import klfields as kf
from klfields import mesh as km
from klfields.backends import CovarianceOperator


def timeit(fn, repeat=3):
    fn()  # warm-up (GPU: NVRTC compile + context)
    t = []
    for _ in range(repeat):
        t0 = time.perf_counter(); fn(); t.append(time.perf_counter() - t0)
    return min(t)


def main(sizes):
    cov = kf.SquaredExponential(sigma=0.5, length_scale=0.3)
    configs = [("cpp", "double"), ("cuda", "double"), ("cuda", "mixed")]
    print(f"{'n':>8} | " + " | ".join(f"Qx {b}/{p}" for b, p in configs) + " | " + " | ".join(f"solve {b}/{p}" for b, p in configs))
    for n_target in sizes:
        nx = int(np.sqrt(n_target * 3.67)); ny = max(1, int(nx / 3.67))
        m = km.rectangle(3.67, 1.0, nx, ny)
        x = np.random.default_rng(0).standard_normal((m.n_points, 1))
        mv, sv = [], []
        ref = None
        for b, p in configs:
            op = CovarianceOperator(cov, m.points, b, p)
            mv.append(timeit(lambda: op.matmat(x)))
            t0 = time.perf_counter()
            kl = kf.solve(m, cov, 8, method="block", matrix_free=True, backend=b, precision=p)
            sv.append(time.perf_counter() - t0)
            ref = kl.eigenvalues if ref is None else ref
            err = np.max(np.abs(kl.eigenvalues - ref) / ref)
            if err > 1e-6:
                print(f"   note: {b}/{p} eigenvalue rel. diff {err:.1e}")
        print(f"{m.n_points:>8} | " + " | ".join(f"{t*1e3:9.1f} ms" for t in mv) + " | " + " | ".join(f"{t:9.2f} s" for t in sv))


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [2000, 5000, 13500, 30000])
