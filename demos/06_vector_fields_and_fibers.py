"""Demo 06: vector-valued fields and uncertain cardiac fibres on a left ventricle."""

# %% [markdown]
# # 06 · Vector fields and an application to cardiac fibres
#
# The KL expansion is not only for scalar material properties. This notebook shows
#
# 1. **vector fields** whose components are correlated with each other (`kf.vector_kl`);
# 2. **uncertain fibre directions** in a left ventricle (LV): a KL field gives a random rotation angle at every node,
#    and the reference fibres are rotated by it.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import klfields as kf
from klfields import mesh
from klfields.applications import lv
from klfields.applications.fibers import helix_angle, perturb_frame, sample_frame_angles

ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "data" / "meshes").is_dir())

# %% [markdown]
# ## 1. Vector fields with correlated components
#
# A separable model: $\mathrm{Cov}[u_a(\mathbf{x}), u_b(\mathbf{y})] = B_{ab}\, C(\mathbf{x}, \mathbf{y})$, where $B$ is a
# symmetric positive definite matrix between components. Solve the scalar KL of $C$ once (unit variance) and
# `kf.vector_kl(unit_kl, B)` builds the vector expansion from it.

# %%
nx, ny = 60, 30
m = mesh.rectangle(2.0, 1.0, nx, ny)
unit = kf.solve(m, kf.Matern52(sigma=1.0, length_scale=0.3), 40)
B = np.array([[1.0, 0.8], [0.8, 1.0]])  # strongly correlated x and y components
vkl = kf.vector_kl(unit, B)
u = vkl.sample(2000, rng=0)  # (samples, nodes, components)
print("sample shape:", u.shape)
print("empirical correlation between components at one node:", np.corrcoef(u[:, 500, 0], u[:, 500, 1])[0, 1].round(3))

fig, ax = plt.subplots(figsize=(9, 4.5))
p = m.points
ax.quiver(p[::3, 0], p[::3, 1], u[0, ::3, 0], u[0, ::3, 1], np.hypot(u[0, ::3, 0], u[0, ::3, 1]), cmap="viridis")
ax.set_aspect("equal")
ax.set_title("one vector realization (correlation 0.8 between components)")
plt.show()

# %% [markdown]
# ## 2. Left ventricle: reference fibres
#
# `klfields.applications.lv` reads or generates an LV mesh, tags the endocardium, epicardium and base, and builds
# rule-based fibres (Bayer et al., 2012) with helix angle +60° at the endocardium and -60° at the epicardium.
# This is the legacy LV mesh of the project (1786 nodes, metres).

# %%
heart = mesh.read(str(ROOT / "data" / "meshes" / "LV_mesh_3_6395" / "mesh_3_6395.xml"))
lv.mark_lv_boundaries(heart)
fb = lv.rule_based_fibers(heart, alpha_endo=60, alpha_epi=-60)
print({k: len(v) for k, v in heart.facet_tags.items()}, "boundary facets")

fig, ax = plt.subplots(figsize=(6, 3.4))
ax.plot(fb.transmural, fb.helix, ".", ms=2)
ax.set(xlabel="transmural coordinate (0 endo, 1 epi)", ylabel="helix angle [deg]", title="reference fibres")
plt.show()

# %% [markdown]
# ## 3. Random rotation angles from a KL expansion
#
# The perturbation angle is a Gaussian field with standard deviation 0.1 rad (~6°) and a correlation length of 5 mm.
# `sample_frame_angles` draws one angle field per rotation axis, and `perturb_frame` rotates the local frame
# (fibre $f$, sheet $s$, normal $n$). Rotating about $s$ changes the helix angle.

# %%
kl_ang = kf.solve(heart, kf.SquaredExponential(sigma=0.10, length_scale=0.005), 64)
print(f"64 modes: {100 * kl_ang.variance_fraction()[-1]:.1f}% of the variance")
# A 5 mm correlation length on a ventricle ~7 cm tall is short, so 64 modes capture only part of the variance.
# Increase n_modes (or use kl_ang.truncate(energy=...) on a larger solve) when the small scales matter.

angles = sample_frame_angles(kl_ang, axes=("s",), n_samples=3, rng=1)
fig, axs = plt.subplots(1, 3, figsize=(14, 3.4), sharey=True)
for i, ax in enumerate(axs):
    f, s, n = perturb_frame(fb.f, fb.s, fb.n, angles={"s": angles["s"][i]})
    h = helix_angle(f, fb.e_c, fb.e_l)
    ax.plot(fb.transmural, fb.helix, ".", ms=1.5, color="0.75", label="reference")
    ax.plot(fb.transmural, h, ".", ms=1.5, label="perturbed")
    ax.set(xlabel="transmural coordinate", title=f"sample {i + 1}: mean |Δ helix| = {np.abs(h - fb.helix).mean():.1f}°")
axs[0].set_ylabel("helix angle [deg]")
axs[0].legend(markerscale=6, frameon=False)
plt.tight_layout()
plt.show()

# %% [markdown]
# The angle field is smooth in space because of the correlation length: neighbouring fibres rotate together.

# %%
fig = plt.figure(figsize=(6, 5))
ax = fig.add_subplot(projection="3d")
sc = ax.scatter(heart.points[:, 0], heart.points[:, 2], heart.points[:, 1], c=np.degrees(angles["s"][0]), cmap="RdBu_r", s=6)
fig.colorbar(sc, shrink=0.6, label="rotation angle [deg]")
ax.set_axis_off()
plt.show()

# %% [markdown]
# For the full study (isotropic vs anisotropic perturbations, mean dispersion index, VTU output for ParaView), run
# `python examples/lv_fibers_kl.py`.
