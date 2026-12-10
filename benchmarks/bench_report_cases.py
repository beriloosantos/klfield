"""Reproduce the CAD-report cases with klfields and compare with the legacy algorithm.

Cases
-----
1. LV mesh (1786 nodes, mass matrix exported from dolfin): legacy algorithm
   (dense T = M^T Q M, scipy eigs) vs klfields, same legacy kernel.
2. SPE10-like rectangle 60 x 220 cells (13,481 nodes, the report's final case,
   legacy timings: Python 13.28 h, C 5.90 h, CUDA 0.56 h).
"""

import sys
import time

import numpy as np
import scipy.sparse.linalg as spla

import klfields as kf
from klfields import mesh as km
from klfields.io import read_legacy_mass, read_legacy_points

N_KL = 8


def legacy_solve(points, M, cov, n_kl):
    Q = cov(points, points)
    Md = M.toarray()
    T = Md.T @ (Q @ Md)
    lam, phi = spla.eigs(T, M=M, k=n_kl, which="LR")
    return np.sort(lam.real)[::-1]


def case_lv():
    base = "data/meshes/LV_mesh_3_6395"
    p = read_legacy_points(f"{base}/coordinates_3_6395.txt")
    M = read_legacy_mass(f"{base}/Matrix_M_3_6395.txt", p.shape[0])
    cov = kf.from_legacy(0.1, 0.1)
    # legacy scripts used only (x, y) in the distance even on this 3D mesh;
    # use the same here so both solve the same problem
    p2 = np.ascontiguousarray(p[:, :2])
    t = time.perf_counter(); ref = legacy_solve(p2, M, cov, N_KL); t_leg = time.perf_counter() - t
    t = time.perf_counter(); kl = kf.solve(p2, cov, N_KL, mass=M, method="block"); t_new = time.perf_counter() - t
    rel = np.max(np.abs(kl.eigenvalues - ref) / ref)
    print(f"LV n={p.shape[0]}: legacy {t_leg:.2f}s, klfields {t_new:.2f}s, max rel diff {rel:.2e}")
    t = time.perf_counter(); kl3 = kf.solve(p, cov, N_KL, mass=M); t3 = time.perf_counter() - t
    print(f"LV with full 3D distance: {t3:.2f}s, lambda[:3] = {kl3.eigenvalues[:3]}")


def case_spe10(matrix_free):
    m = km.rectangle(3.67, 1.0, 220, 60)  # 221 * 61 = 13,481 nodes
    cov = kf.from_legacy(0.5, 0.5)
    t = time.perf_counter()
    kl = kf.solve(m, cov, N_KL, method="block", matrix_free=matrix_free)
    dt = time.perf_counter() - t
    print(f"SPE10 n={m.n_points} matrix_free={matrix_free}: {dt:.1f}s ({kl.info}); "
          f"variance captured {kl.variance_fraction()[-1]:.3f}")


if __name__ == "__main__":
    case_lv()
    case_spe10(False)
    case_spe10(True)
