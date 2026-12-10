"""Demo 03: meshes (2D, 3D, files), mass matrices, eigensolvers and memory."""

# %% [markdown]
# # 03 · Meshes, mass matrices and solvers
#
# `klfields` discretizes the KL eigenproblem with P1 (linear) finite elements. The Galerkin method turns
# $\int_D C(\mathbf{x},\mathbf{y})\phi(\mathbf{y})\,d\mathbf{y} = \lambda\phi(\mathbf{x})$ into the generalized eigenproblem
#
# $$ \mathbf{M}\mathbf{Q}\mathbf{M}\,\boldsymbol{\phi} = \lambda\,\mathbf{M}\boldsymbol{\phi}, \qquad Q_{ij} = C(\mathbf{x}_i, \mathbf{x}_j), $$
#
# where $\mathbf{M}$ is the sparse mass matrix and $\mathbf{Q}$ is the **dense** covariance matrix between nodes.
# $\mathbf{Q}$ has $n^2$ entries: 1.5 GB for 13 000 nodes, 8 TB for a million. This notebook shows how to
#
# * build or read meshes in 1D, 2D and 3D;
# * choose the mass matrix (consistent, lumped, or one from your own FE code);
# * choose the eigensolver and when to go **matrix-free** (never store $\mathbf{Q}$);
# * evaluate the modes at points that are not mesh nodes.

# %%
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import klfields as kf
from klfields import mesh

ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "data" / "meshes").is_dir())

# %% [markdown]
# ## Built-in meshes
#
# `interval`, `rectangle` (triangles) and `box` (tetrahedra). A `Mesh` holds `points (n, dim)` and `cells (n_cells, dim + 1)`.

# %%
m2 = mesh.rectangle(2.0, 1.0, 40, 20)
m3 = mesh.box(1.0, 1.0, 0.5, 12, 12, 6)
for name, mm in (("rectangle", m2), ("box", m3)):
    print(f"{name:9s}: {mm.n_points:5d} nodes, {len(mm.cells):5d} cells of {mm.cells.shape[1]} nodes")

# %% [markdown]
# ## Reading a mesh from a file: a left ventricle (3D)
#
# `mesh.read` uses meshio, so gmsh `.msh`, `.vtu`, `.xdmf` and legacy dolfin `.xml` all work. Gmsh physical
# groups on the boundary become `mesh.facet_tags`. The mesh below is in metres, so the correlation length is too.

# %%
lv = mesh.read(str(ROOT / "data" / "meshes" / "LV_mesh_3_6395" / "mesh_3_6395.xml"))
print(lv.n_points, "nodes,", len(lv.cells), "tetrahedra")
kl_lv = kf.solve(lv, kf.Matern52(sigma=1.0, length_scale=0.01), 30)
f = kl_lv.sample(rng=0)[0]

fig = plt.figure(figsize=(10, 4))
for k, (elev, azim) in enumerate(((15, 30), (15, 210))):
    ax = fig.add_subplot(1, 2, k + 1, projection="3d")
    p = lv.points
    ax.scatter(p[:, 0], p[:, 2], p[:, 1], c=f, cmap="RdBu_r", s=6)
    ax.view_init(elev, azim)
    ax.set_axis_off()
fig.suptitle("one realization on the LV mesh (Matérn 5/2, ℓ = 1 cm)")
plt.show()

# %% [markdown]
# To look at it properly, write a VTU file and open it in ParaView:
#
# ```python
# from klfields.io import write_vtu
# write_vtu("lv_sample.vtu", lv, {"sample": f, "phi1": kl_lv.modes[:, 0]})
# ```

# %% [markdown]
# ## Mass matrix: consistent, lumped or your own
#
# * `mass="consistent"` (default): the exact P1 mass matrix, most accurate.
# * `mass="lumped"`: row sums on the diagonal; the problem becomes a standard symmetric one. Slightly less accurate.
# * a sparse matrix: if you already have a mesh and mass matrix in FEniCS/dolfinx, scikit-fem, etc., pass the nodal
#   coordinates and the matrix: `kf.solve(points, cov, k, mass=M)`. The nodes of `points` must be in the same order as the rows of `M`.

# %%
cov = kf.SquaredExponential(1.0, 0.3)
kl_c = kf.solve(m2, cov, 10)
kl_l = kf.solve(m2, cov, 10, mass="lumped")
M = mesh.mass_matrix(m2)  # stands in for a matrix from another FE code
kl_x = kf.solve(m2.points, cov, 10, mass=M)
print("consistent:", np.round(kl_c.eigenvalues[:4], 5))
print("lumped    :", np.round(kl_l.eigenvalues[:4], 5))
print("external M:", np.round(kl_x.eigenvalues[:4], 5))

# %% [markdown]
# ## Eigensolvers
#
# `method=` chooses how the leading eigenpairs are found:
#
# | method | what it does | use it when |
# |---|---|---|
# | `"eigh"` | dense LAPACK, full spectrum | small meshes, or many modes (default up to 1000 nodes, or when n_modes > n/20) |
# | `"block"` | block Krylov with Rayleigh-Ritz in the $M$ inner product | default otherwise; works matrix-free |
# | `"lanczos"` | ARPACK, one vector at a time | for comparison |
# | `"auto"` | picks one of the above | almost always |
#
# `matrix_free=True` never stores $\mathbf{Q}$: each product $\mathbf{Q}\mathbf{X}$ recomputes the covariance in tiles
# (C++/OpenMP, or CUDA, see demo 04). Memory then grows like $O(n)$ instead of $O(n^2)$. By default `klfields` goes
# matrix-free by itself when $\mathbf{Q}$ would exceed `memory_limit_gb` (2 GB).
#
# All methods give the same eigenvalues. Timings depend a lot on the machine and the mesh size; on small meshes
# like this one any choice is fine, and the differences matter from ~10⁴ nodes up.

# %%
mm = mesh.rectangle(2.0, 1.0, 60, 30)
cov = kf.Matern52(1.0, 0.2)
ref = None
for method, mf in (("eigh", None), ("lanczos", False), ("block", False), ("block", True)):
    t = time.perf_counter()
    kl = kf.solve(mm, cov, 20, method=method, matrix_free=mf)
    dt = time.perf_counter() - t
    ref = kl.eigenvalues if ref is None else ref
    err = np.abs(kl.eigenvalues - ref).max() / ref[0]
    extra = f", {kl.info['products']} block products" if method == "block" else ""
    print(f"{method:8s} matrix_free={kl.info['matrix_free']!s:5s}: {dt:6.2f} s, max eigenvalue difference {err:.1e}{extra}")

# %% [markdown]
# The `info` dictionary records what was done:

# %%
print(kl.info)

# %% [markdown]
# ## Memory: why matrix-free matters
#
# Storing $\mathbf{Q}$ in double precision takes $8n^2$ bytes. The matrix-free solver keeps a few blocks of
# $n \times b$ vectors, with $b \approx 1.5\,n_{KL}$.

# %%
n = np.logspace(3, 6, 50)
b = 30
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.loglog(n, 8 * n**2 / 1e9, lw=2, label="stored Q (8 n² bytes)")
ax.loglog(n, 8 * n * b * 6 / 1e9, lw=2, label=f"matrix-free (~6 blocks of n × {b})")
for gb, lab in ((16, "laptop 16 GB"), (1000, "server 1 TB")):
    ax.axhline(gb, color="gray", ls="--", lw=1)
    ax.text(1.1e3, gb * 1.2, lab, color="gray")
ax.set(xlabel="mesh nodes n", ylabel="memory [GB]")
ax.legend(frameon=False, loc="lower right")
plt.show()

# %% [markdown]
# ## Modes at arbitrary points (Nyström interpolation)
#
# `kl.evaluate_modes(points)` evaluates $\phi_k(\mathbf{x}) = \frac{1}{\lambda_k}\sum_j C(\mathbf{x}, \mathbf{x}_j)(\mathbf{M}\phi_k)_j$
# at any points, e.g. quadrature points of another mesh, sensor locations, or a finer grid for plotting.

# %%
coarse = mesh.rectangle(2.0, 1.0, 20, 10)
klc = kf.solve(coarse, kf.SquaredExponential(1.0, 0.3), 6)
gx, gy = np.meshgrid(np.linspace(0, 2, 200), np.linspace(0, 1, 100))
phi = klc.evaluate_modes(np.c_[gx.ravel(), gy.ravel()])
fig, axs = plt.subplots(1, 3, figsize=(13, 2.4))
for k, ax in enumerate(axs):
    ax.imshow(phi[:, k].reshape(gx.shape), origin="lower", extent=(0, 2, 0, 1), cmap="RdBu_r")
    ax.plot(*coarse.points.T, "k.", ms=1.5)
    ax.set_title(rf"$\phi_{k + 1}$ on a 200 × 100 grid (dots: mesh nodes)")
plt.tight_layout()
plt.show()

# %% [markdown]
# **Next:** demo 04 runs the same solver on a GPU.
