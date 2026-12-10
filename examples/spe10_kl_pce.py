"""KLE + PCE uncertainty propagation for Darcy flow on the SPE10 layer.

The workflow of de Oliveira Santos et al. (2025, Gas Sci. Eng. 142:205710), with a
single-phase Darcy problem from klfields's built-in FE toolkit in place of the foam
simulator, so that it runs anywhere with NumPy/SciPy (+ chaospy for the PCE):

  1. mean field: log10 K of the SPE10 layer (block-averaged to the mesh nodes)
  2. KLE: log10 K(x, xi) = mean(x) + sum_i sqrt(lambda_i) phi_i(x) xi_i, squared
     exponential covariance (sigma_KL, l_KL), xi_i ~ N(0, 1), i = 1..n_KL
  3. model: -div(K grad p) = 0, p = 1 at x = 0, p = 0 at x = Lx, no flow elsewhere;
     quantity of interest: outlet flux (effective permeability of the layer)
  4. PCE (chaospy, point collocation on Sobol samples), Sobol indices per KL mode,
     and a Monte Carlo check of mean and standard deviation

Usage: python examples/spe10_kl_pce.py [--nx 110 --ny 30 --n-kl 8 --l-kl 0.5 --order 2]
"""

from __future__ import annotations

import argparse
import time

import numpy as np

import klfields as kf
from klfields import fem
from klfields import mesh as km
from klfields.applications.porous_media import DARCY_TO_M2

LX, LY = 3.67, 1.0


def spe10_log10_mean(nx, ny, path="data/spe10/perm_spe10_1.prm"):
    """log10 K [m^2] of the 60 x 220 layer, block-averaged to the (nx+1)(ny+1) mesh nodes."""
    d = np.log10(DARCY_TO_M2 * np.loadtxt(path)).reshape(60, 220)
    yi, xi = (np.arange(60) * ny) // 60, (np.arange(220) * nx) // 220
    cells, cnt = np.zeros((ny, nx)), np.zeros((ny, nx))
    np.add.at(cells, (yi[:, None], xi[None, :]), d)
    np.add.at(cnt, (yi[:, None], xi[None, :]), 1)
    pad = np.pad(cells / cnt, 1, mode="edge")
    nodes = 0.25 * (pad[:-1, :-1] + pad[1:, :-1] + pad[:-1, 1:] + pad[1:, 1:])
    return nodes.T.ravel()  # rectangle() numbering: x slowest


class Darcy:
    """P1 Darcy model with cell-wise permeability (geometric mean of the nodal values)."""

    def __init__(self, mesh):
        self.mesh = mesh
        x = mesh.points[:, 0]
        self.inlet = np.nonzero(np.isclose(x, 0.0))[0]
        self.outlet = np.nonzero(np.isclose(x, LX))[0]

    def outlet_flux(self, log10_k):
        k_cell = 10.0 ** log10_k[self.mesh.cells].mean(axis=1) / DARCY_TO_M2  # darcy
        p = fem.solve_dirichlet(self.mesh, [(self.inlet, 1.0), (self.outlet, 0.0)], conductivity=k_cell)
        reaction = fem.stiffness_matrix(self.mesh, k_cell) @ p  # consistent nodal fluxes
        return -float(reaction[self.outlet].sum())  # flux leaving through x = Lx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, default=110)
    ap.add_argument("--ny", type=int, default=30)
    ap.add_argument("--n-kl", type=int, default=8)
    ap.add_argument("--l-kl", type=float, default=0.5)
    ap.add_argument("--sigma-kl", type=float, default=0.5, help="std of log10 K")
    ap.add_argument("--order", type=int, default=2)
    ap.add_argument("--n-mc", type=int, default=1000)
    args = ap.parse_args()
    import chaospy as cp

    mesh = km.rectangle(LX, LY, args.nx, args.ny)
    mean = spe10_log10_mean(args.nx, args.ny)
    t0 = time.perf_counter()
    kl = kf.solve(mesh, kf.SquaredExponential(sigma=args.sigma_kl, length_scale=args.l_kl), args.n_kl)
    print(f"KLE: {mesh.n_points} nodes, {args.n_kl} modes in {time.perf_counter() - t0:.2f} s, "
          f"variance captured {kl.variance_fraction()[-1]:.1%}")
    model = Darcy(mesh)

    def qoi(xi):
        return np.array([model.outlet_flux(f) for f in kl.sample(xi=np.atleast_2d(xi), mean=mean)])

    # PCE by point collocation (2x oversampling) on Sobol points of the standard normal germ
    germ = cp.J(*[cp.Normal(0, 1) for _ in range(args.n_kl)])
    basis = cp.generate_expansion(args.order, germ, normed=True)
    n_train = 2 * len(basis)
    xi_train = germ.sample(n_train, rule="sobol", seed=1).T
    t0 = time.perf_counter()
    y_train = qoi(xi_train)
    pce = cp.fit_regression(basis, xi_train.T, y_train)
    print(f"PCE: order {args.order}, {len(basis)} terms, {n_train} model runs in {time.perf_counter() - t0:.1f} s")

    # Monte Carlo reference
    xi_mc = np.random.default_rng(0).standard_normal((args.n_mc, args.n_kl))
    t0 = time.perf_counter()
    y_mc = qoi(xi_mc)
    print(f"MC : {args.n_mc} model runs in {time.perf_counter() - t0:.1f} s")
    print(f"\n  outlet flux    mean          std\n  PCE         {float(cp.E(pce, germ)):.5e}   {float(cp.Std(pce, germ)):.5e}"
          f"\n  MC          {y_mc.mean():.5e}   {y_mc.std(ddof=1):.5e}   (+- {y_mc.std() / np.sqrt(args.n_mc):.1e} on the mean)")
    s1, st = cp.Sens_m(pce, germ), cp.Sens_t(pce, germ)
    print("\n  mode   lambda       S1      ST")
    for i in range(args.n_kl):
        print(f"  {i + 1:>4}   {kl.eigenvalues[i]:.4e}  {float(s1[i]):.3f}  {float(st[i]):.3f}")


if __name__ == "__main__":
    main()
