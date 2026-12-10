"""Demo 04: the CUDA backend (double and mixed precision)."""

# %% [markdown]
# # 04 · Running on a GPU
#
# With an NVIDIA GPU and CuPy installed (`pip install cupy-cuda12x`, no CUDA toolkit needed), add
# `backend="cuda"` to `kf.solve`. The covariance tiles are computed on the GPU and never stored, as in the
# C++ matrix-free path. Two precisions:
#
# * `precision="double"`: everything in FP64. Same results as the CPU.
# * `precision="mixed"`: covariance values and tile sums in FP32, sums across tiles in FP64. Products are accurate to
#   about $10^{-7}$, so the solver tolerance is raised to $10^{-6}$. Much faster on GPUs with weak FP64
#   (consumer cards); eigenvalues still agree to ~6 digits.
#
# The first call compiles the CUDA kernels (a few seconds); later calls reuse them.
# If no GPU is available, this notebook only prints a message.

# %%
import time

import matplotlib.pyplot as plt
import numpy as np

import klfields as kf
from klfields import mesh

HAS_GPU = "cuda" in kf.available()
if HAS_GPU:
    from klfields import gpu

    print(gpu.device_info())
else:
    print("No CUDA device / CuPy found: the GPU cells below are skipped.")

# %%
m = mesh.rectangle(2.0, 1.0, 120, 60)
cov = kf.Matern52(sigma=1.0, length_scale=0.2)
print(m.n_points, "nodes")

if HAS_GPU:
    kf.solve(mesh.rectangle(1.0, 1.0, 10, 10), cov, 4, backend="cuda", precision="double")  # compile once
    kf.solve(mesh.rectangle(1.0, 1.0, 10, 10), cov, 4, backend="cuda", precision="mixed")

# %% [markdown]
# ## CPU vs GPU, matrix-free
#
# Same mesh, same 20 modes. The table compares time and the eigenvalue difference to the CPU result.

# %%
runs = [("cpp", "double")] + ([("cuda", "double"), ("cuda", "mixed")] if HAS_GPU else [])
res = {}
for backend, prec in runs:
    t = time.perf_counter()
    kl = kf.solve(m, cov, 20, backend=backend, precision=prec, matrix_free=True)
    res[(backend, prec)] = (time.perf_counter() - t, kl)
ref = res[("cpp", "double")][1].eigenvalues
for (backend, prec), (dt, kl) in res.items():
    err = np.abs(kl.eigenvalues - ref).max() / ref[0]
    print(f"{backend:4s} {prec:6s}: {dt:6.2f} s   max relative eigenvalue difference {err:.1e}")

# %%
if HAS_GPU:
    labels = [f"{b}\n{p}" for b, p in res]
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.barh(labels, [v[0] for v in res.values()], color=["#1baf7a", "#e87ba4", "#6250d6"][: len(res)])
    ax.invert_yaxis()
    ax.set_xlabel("time [s]")
    ax.set_title(f"{m.n_points} nodes, 20 modes, matrix-free")
    plt.show()

# %% [markdown]
# On a laptop GPU the gain is modest; it grows with the mesh. On the benchmark server (A100 80 GB, 2× EPYC 7742,
# 32 threads), a cube with $10^6$ nodes and 20 modes took 2949 s on the CPU, 136 s on the GPU in double precision
# and 73 s in mixed precision, using 7.1 GB of memory (storing $\mathbf{Q}$ would need 8 TB).
#
# ## Mixed precision: when is it good enough?
#
# Mixed precision changes the eigenvalues in the 7th-8th digit and rotates the mode subspace by a tiny angle, far below the truncation error of any
# practical KL expansion and the uncertainty in the covariance parameters themselves. For verification studies at
# tight tolerance use `precision="double"`.

# %%
if HAS_GPU:
    kd, km_ = res[("cuda", "double")][1], res[("cuda", "mixed")][1]
    M = mesh.mass_matrix(m)
    # Compare the subspaces, not mode by mode: on this 2:1 rectangle some eigenvalues are nearly equal, and
    # inside such a pair any rotation of the two modes is an equally valid answer. The singular values of
    # Phi_d^T M Phi_m are the cosines of the angles between the two 20-dimensional subspaces.
    cosines = np.linalg.svd(kd.modes.T @ (M @ km_.modes), compute_uv=False)
    print(f"largest angle between the double and mixed subspaces: {np.degrees(np.arccos(min(cosines.min(), 1))):.1e} degrees")
    print("eigenvalue gaps lambda_i - lambda_(i+1), smallest:", f"{np.diff(-kd.eigenvalues).min():.1e}")
