"""Demo 05: permeability fields on the SPE10 layer, the inverse problem, and uncertainty in a Darcy flow."""

# %% [markdown]
# # 05 · Application: permeability of a reservoir layer (SPE10)
#
# A common use of the KL expansion is to generate **log-normal permeability** fields for flow in porous media:
#
# $$ \log_{10} K(\mathbf{x}, \xi) = \bar{K}(\mathbf{x}) + \sum_{i=1}^{n_{KL}} \sqrt{\lambda_i}\,\phi_i(\mathbf{x})\,\xi_i . $$
#
# Here $\bar{K}$ is layer 1 of the SPE10 benchmark (220 × 60 cells, 3.67 × 1 in model units) and the covariance is
# the one used in the earlier scripts of this project. This notebook covers three steps:
#
# 1. **forward**: draw permeability realizations around the SPE10 field;
# 2. **inverse**: write the SPE10 field itself in the KL basis, and see how many modes are needed;
# 3. **propagation**: push the realizations through a Darcy flow model and look at the spread of the outlet flux.

# %%
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import klfields as kf
from klfields import fem, mesh
from klfields.applications.porous_media import DARCY_TO_M2, lognormal_permeability

ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "data" / "spe10").is_dir())
LX, LY = 3.67, 1.0


def spe10_log10_mean(nx, ny, path=ROOT / "data" / "spe10" / "perm_spe10_1.prm"):
    """log10 K [m²] of the 60 × 220 layer, block-averaged to the (nx+1)(ny+1) mesh nodes."""
    d = np.log10(DARCY_TO_M2 * np.loadtxt(path)).reshape(60, 220)
    yi, xi = (np.arange(60) * ny) // 60, (np.arange(220) * nx) // 220
    cells, cnt = np.zeros((ny, nx)), np.zeros((ny, nx))
    np.add.at(cells, (yi[:, None], xi[None, :]), d)
    np.add.at(cnt, (yi[:, None], xi[None, :]), 1)
    pad = np.pad(cells / cnt, 1, mode="edge")
    nodes = 0.25 * (pad[:-1, :-1] + pad[1:, :-1] + pad[:-1, 1:] + pad[1:, 1:])
    return nodes.T.ravel()  # rectangle() numbers nodes with x slowest


nx, ny = 110, 30
m = mesh.rectangle(LX, LY, nx, ny)
grid = lambda v: v.reshape(nx + 1, ny + 1).T  # nodal vector -> image  # noqa: E731
Kbar = spe10_log10_mean(nx, ny)
print(m.n_points, "nodes; log10 K from", Kbar.min().round(2), "to", Kbar.max().round(2))

# %% [markdown]
# ## 1. Forward: realizations
#
# `kf.from_legacy(sigma, l)` is the kernel $\sigma^2\exp(-\lVert\mathbf{x}-\mathbf{y}\rVert/2l^2)$ of the earlier scripts
# (an exponential kernel with $\ell = 2l^2$). With $\sigma = 0.5$ and $l = 0.5$:

# %%
cov = kf.from_legacy(0.5, 0.5)
t = time.perf_counter()
kl = kf.solve(m, cov, 30)
print(f"30 modes in {time.perf_counter() - t:.1f} s, {100 * kl.variance_fraction()[-1]:.1f}% of the variance")

logK = kl.sample(3, rng=1, mean=Kbar)  # log10 K realizations
K = lognormal_permeability(kl, Kbar, 3, rng=1)  # the same, as K = 10**logK in m²

fig, axs = plt.subplots(2, 2, figsize=(13, 4.2))
vmin, vmax = np.percentile(logK, [1, 99])
for ax, z, title in zip(axs.ravel(), [Kbar, *logK], ["mean (SPE10)", "realization 1", "realization 2", "realization 3"]):
    im = ax.imshow(grid(z), origin="lower", extent=(0, LX, 0, LY), cmap="viridis", vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
fig.colorbar(im, ax=axs, label=r"$\log_{10} K$ [m²]", shrink=0.8)
plt.show()
print("K = 10**logK:", np.allclose(K, 10.0**logK))

# %% [markdown]
# ## 2. Inverse: the SPE10 field in the KL basis
#
# Turn the question around: given a field $k(\mathbf{x})$, which coefficients represent it? Because the modes are
# orthonormal in the $\mathbf{M}$ inner product, the projection is direct:
#
# $$ \eta_i = \frac{(k - \bar{k},\ \phi_i)_M}{\sqrt{\lambda_i}}, \qquad k_m = \bar{k} + \sum_{i=1}^{m} \eta_i\sqrt{\lambda_i}\,\phi_i , $$
#
# where $\bar{k}$ is the spatial mean of the field. The **energy** captured by $m$ modes is
# $E(m) = \sum_{i\le m} (k-\bar{k}, \phi_i)_M^2 \,/\, \lVert k-\bar{k}\rVert_M^2$, and the relative $L^2$ error of the
# fluctuation is exactly $\sqrt{1 - E(m)}$.
#
# We need many modes here, so we compute the full spectrum with dense LAPACK (~1-2 min for 3441 nodes).

# %%
t = time.perf_counter()
klf = kf.solve(m, cov, m.n_points - 1, method="eigh")
print(f"{klf.n_modes} modes in {time.perf_counter() - t:.0f} s")

M = mesh.mass_matrix(m)
kbar = (M @ Kbar).sum() / M.sum()
c = klf.modes.T @ (M @ (Kbar - kbar))  # c_i = eta_i sqrt(lambda_i)
eta = c / np.sqrt(klf.eigenvalues)
E = np.cumsum(c**2) / ((Kbar - kbar) @ (M @ (Kbar - kbar)))
m99, m999 = (int(np.searchsorted(E, p)) + 1 for p in (0.99, 0.999))
for p, mm in ((90, int(np.searchsorted(E, 0.9)) + 1), (99, m99), (99.9, m999)):
    print(f"energy {p:5.1f}%: {mm:5d} modes, relative L2 error {100 * np.sqrt(1 - E[mm - 1]):.1f}%")

# %%
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 3.6))
a1.semilogx(np.arange(1, len(E) + 1), 100 * E, lw=2, label="energy of the SPE10 field")
a1.semilogx(np.arange(1, len(E) + 1), 100 * klf.variance_fraction(), lw=2, ls="--", label="variance of the covariance model")
a1.axhline(99, color="gray", ls=":")
a1.set(xlabel="number of modes m", ylabel="%", ylim=(0, 101))
a1.legend(frameon=False)
a2.semilogy(np.abs(eta[:1500]), ".", ms=2)
a2.set(xlabel="i", title=r"$|\eta_i|$ of the SPE10 field")
plt.tight_layout()
plt.show()

# %% [markdown]
# The SPE10 field reaches 99% of its energy with fewer modes than the covariance model reaches 99% of its variance,
# because most of its energy sits in the large structures. But **99% of the energy still means 10% relative error**
# in the fluctuation, since the error is $\sqrt{1-E}$; the missing 1% is the fine-scale detail.

# %%
fig, axs = plt.subplots(2, 3, figsize=(14, 3.8))
vmin, vmax = np.percentile(Kbar, [0.5, 99.5])
for col, mm in enumerate((30, m99, m999)):
    rec = kbar + klf.modes[:, :mm] @ c[:mm]
    axs[0, col].imshow(grid(rec), origin="lower", extent=(0, LX, 0, LY), cmap="viridis", vmin=vmin, vmax=vmax)
    axs[0, col].set_title(f"m = {mm}  (energy {100 * E[mm - 1]:.1f}%)")
    axs[1, col].imshow(grid(Kbar - rec), origin="lower", extent=(0, LX, 0, LY), cmap="RdBu_r", vmin=-0.6, vmax=0.6)
    axs[1, col].set_title(f"error, max |e| = {np.abs(Kbar - rec).max():.2f}")
for ax in axs.ravel():
    ax.set_xticks([])
    ax.set_yticks([])
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 3. Propagation: Darcy flow through random layers
#
# A simple model: $-\nabla\cdot(K\nabla p) = 0$ with $p = 1$ on the left, $p = 0$ on the right and no flow at top and
# bottom. The quantity of interest is the flux through the outlet, i.e. the effective permeability of the layer.
# `klfields.fem` has the P1 stiffness matrix and a Dirichlet solver, so no external FE code is needed.

# %%
inlet = np.nonzero(np.isclose(m.points[:, 0], 0.0))[0]
outlet = np.nonzero(np.isclose(m.points[:, 0], LX))[0]


def outlet_flux(log10_k):
    k_cell = 10.0 ** log10_k[m.cells].mean(axis=1) / DARCY_TO_M2  # darcy, per triangle
    p = fem.solve_dirichlet(m, [(inlet, 1.0), (outlet, 0.0)], conductivity=k_cell)
    return -float((fem.stiffness_matrix(m, k_cell) @ p)[outlet].sum())


q_mean = outlet_flux(Kbar)
t = time.perf_counter()
samples = kl.sample(300, rng=7, mean=Kbar)
q = np.array([outlet_flux(s) for s in samples])
print(f"300 flow solves in {time.perf_counter() - t:.1f} s")
print(f"flux of the mean field: {q_mean:.4f}; Monte Carlo mean {q.mean():.4f} ± {q.std():.4f}")

fig, ax = plt.subplots(figsize=(7, 3.2))
ax.hist(q, bins=30, color="#2a78d6", alpha=0.8)
ax.axvline(q_mean, color="k", ls="--", label="flux of the mean field")
ax.set(xlabel="outlet flux", ylabel="count", title="uncertainty in the outlet flux (300 KL realizations)")
ax.legend(frameon=False)
plt.show()

# %% [markdown]
# The realizations are log-normal, so the mean flux differs from the flux of the mean field. For a cheaper and
# more informative study (Sobol indices per KL mode), replace Monte Carlo by polynomial chaos on the germ $\xi$:
# `kl.sample(xi=...)` accepts any set of points. `examples/spe10_kl_pce.py` does this with chaospy.
