"""Demo 02: covariance models, anisotropy and user-defined kernels."""

# %% [markdown]
# # 02 · Covariance models
#
# The covariance decides what the random field looks like: how smooth it is, how far values stay correlated,
# and whether it has a preferred direction. In `klfields` every covariance is an object with a standard deviation
# `sigma` and a `length_scale` (a number, or one value per direction).
#
# | class | correlation $\rho(r)$, $r = \lVert\mathbf{x}-\mathbf{y}\rVert/\ell$ | sample paths |
# |---|---|---|
# | `SquaredExponential` | $e^{-r^2/2}$ | infinitely smooth |
# | `Matern52` | $(1+\sqrt5 r+5r^2/3)\,e^{-\sqrt5 r}$ | twice differentiable |
# | `Matern32` | $(1+\sqrt3 r)\,e^{-\sqrt3 r}$ | once differentiable |
# | `Exponential` | $e^{-r}$ | continuous, rough |
# | `RationalQuadratic(alpha)` | $(1+r^2/2\alpha)^{-\alpha}$ | mixture of length scales |
# | `Isotropic(rho)` | any $\rho(r)$ you write | your choice, at compiled speed |
# | `Callable(func)` | any $C(\mathbf{x},\mathbf{y})$, e.g. non-stationary | NumPy backend |

# %%
import matplotlib.pyplot as plt
import numpy as np

import klfields as kf
from klfields import mesh

m = mesh.interval(0.0, 1.0, 500)
x = m.points[:, 0]
ell = 0.15
models = {
    "squared exponential": kf.SquaredExponential(1.0, ell),
    "Matérn 5/2": kf.Matern52(1.0, ell),
    "Matérn 3/2": kf.Matern32(1.0, ell),
    "exponential": kf.Exponential(1.0, ell),
    "rational quadratic (α=0.5)": kf.RationalQuadratic(1.0, ell, alpha=0.5),
}

# %% [markdown]
# ## Correlation functions, eigenvalue decay and samples
#
# Same `sigma` and `length_scale`, very different fields. The smoother the kernel, the faster the eigenvalues decay,
# and the fewer modes you need. Rough kernels (exponential) need many modes to reach the same accuracy.
# The samples below use the **same germ** $\xi$ for every model, so the differences come only from the covariance.
# (The squared-exponential eigenvalues flatten at ~$10^{-16}$: that is machine precision, the true values keep decaying.)

# %%
xi = np.random.default_rng(4).standard_normal(60)
fig, axs = plt.subplots(1, 3, figsize=(14, 3.6))
r = np.linspace(0, 4 * ell, 200)
for name, cov in models.items():
    kl = kf.solve(m, cov, 60)
    axs[0].plot(r, cov.correlation(r / ell), lw=2, label=name)
    axs[1].semilogy(np.arange(1, 61), kl.eigenvalues, lw=2)
    axs[2].plot(x, kl.sample(xi=xi)[0], lw=1.4)
    n95 = np.searchsorted(kl.variance_fraction(), 0.95) + 1
    print(f"{name:28s}: {n95:3d} modes for 95% of the variance")
axs[0].set(title="correlation ρ(r)", xlabel="distance")
axs[1].set(title=r"eigenvalues $\lambda_i$", xlabel="i")
axs[2].set(title="one sample (same ξ)", xlabel="x")
axs[0].legend(frameon=False, fontsize=9)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Effect of the correlation length
#
# A longer `length_scale` gives smoother, larger structures and faster eigenvalue decay.

# %%
fig, ax = plt.subplots(figsize=(8, 3.2))
for ell_i in (0.05, 0.15, 0.5):
    kl = kf.solve(m, kf.Matern52(1.0, ell_i), 40)
    ax.plot(x, kl.sample(xi=xi[:40])[0], lw=1.6, label=f"ℓ = {ell_i}")
ax.set_xlabel("x")
ax.legend(frameon=False)
plt.show()

# %% [markdown]
# ## Anisotropy in 2D
#
# Give one length scale per direction. Here the field is correlated over long distances in $x$ and short ones
# in $y$, like layered geology.

# %%
nx, ny = 120, 40
m2 = mesh.rectangle(3.0, 1.0, nx, ny)
grid = lambda v: v.reshape(nx + 1, ny + 1).T  # rectangle() numbers nodes with x slowest  # noqa: E731
fig, axs = plt.subplots(1, 2, figsize=(13, 2.6))
for ax, ls, title in zip(axs, (0.3, (1.0, 0.08)), ("isotropic ℓ = 0.3", "anisotropic ℓ = (1.0, 0.08)")):
    kl = kf.solve(m2, kf.SquaredExponential(1.0, ls), 60)
    ax.imshow(grid(kl.sample(rng=3)[0]), origin="lower", extent=(0, 3, 0, 1), cmap="RdBu_r")
    ax.set_title(f"{title}: {100 * kl.variance_fraction()[-1]:.0f}% with 60 modes")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Your own isotropic kernel: `Isotropic`
#
# Pass any correlation $\rho(r)$ with $\rho(0) = 1$. `klfields` tabulates it once and the C++/CUDA backends
# interpolate the table, so a Python function costs nothing per matrix entry. A damped cosine gives a
# "hole effect" (negative correlation at medium distance), which produces quasi-periodic fields.
#
# (Not every function is a valid covariance: it must be positive definite. The negative eigenvalues of an
# invalid kernel show up in `kl.eigenvalues`.)

# %%
hole = kf.Isotropic(rho=lambda r: np.exp(-r) * np.cos(3 * r), sigma=1.0, length_scale=0.1)
kl = kf.solve(m, hole, 40)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.2))
a1.plot(r, hole.correlation(r / 0.1), lw=2)
a1.axhline(0, color="gray", lw=0.8)
a1.set(title="damped cosine ρ(r)", xlabel="distance")
a2.plot(x, kl.sample(2, rng=5).T, lw=1.4)
a2.set(title="samples", xlabel="x")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Fully general kernels: `Callable`
#
# For non-stationary covariances, write $C(\mathbf{x}, \mathbf{y})$ for two point sets `(n, d)` and `(m, d)`
# returning an `(n, m)` array. Here the standard deviation grows from left to right:
# $C(x, y) = s(x)\, s(y)\, e^{-|x-y|^2/2\ell^2}$ with $s(x) = 0.2 + x$.

# %%
def growing_variance(X, Y, ell=0.1):
    s = lambda p: 0.2 + p[:, 0]  # noqa: E731
    d2 = (X[:, None, 0] - Y[None, :, 0]) ** 2
    return s(X)[:, None] * s(Y)[None, :] * np.exp(-0.5 * d2 / ell**2)


kl = kf.solve(m, kf.Callable(func=growing_variance), 30)
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.plot(x, kl.sample(6, rng=6).T, lw=1.2)
ax.plot(x, 2 * (0.2 + x), "k--", lw=1, label="±2 s(x)")
ax.plot(x, -2 * (0.2 + x), "k--", lw=1)
ax.set(xlabel="x", title="non-stationary samples")
ax.legend(frameon=False)
plt.show()

# %% [markdown]
# ## The kernel of the earlier scripts
#
# The pre-package scripts used $\sigma^2 \exp(-\lVert\mathbf{x}-\mathbf{y}\rVert / 2l^2)$. The distance is not squared,
# so this is an **exponential** kernel with $\ell = 2l^2$. `kf.from_legacy(sigma, l)` reproduces it exactly.

# %%
print(kf.from_legacy(0.5, 0.5))
