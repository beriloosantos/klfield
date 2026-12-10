"""Cross-package KL comparison: eigenvalues and eigenfunctions only.

Packages (released versions installed in .venv):
  klfields    this package, block Krylov eigensolver: stored Q ("dense"), matrix-free
             ("matrix_free"), matrix-free ARPACK Lanczos ("lanczos_mf", ablation), and the
             GPU backend in mixed ("gpu_mixed") and double ("gpu_double") precision
  openturns  KarhunenLoeveP1Algorithm (P1 Galerkin on the mesh), with the default solver
             (LAPACK, full spectrum) and with its partial eigensolver (SPECTRA); dense
             covariance storage (HMAT is not compiled into the pip wheel)
  uqpy       KarhunenLoeveExpansion2D (nested discrete KL on a rectangular grid)

Problem: squared exponential covariance, sigma = 1, length l = 0.5, on
[0, 3.67] x [0, 1] (the SPE10 domain), N_MODES = 8 leading eigenpairs, on SPE10-like
grids. The kernel is separable, so the exact eigenpairs are products of 1D
eigenpairs, computed independently of every package by Gauss-Legendre Nystrom
quadrature (accurate to ~1e-14). Every package is scored against this
reference on the same nodes:

  eigenvalue error  |lambda_k - lambda_k^ref| / lambda_k^ref
  eigenfunction err 1 - ||P_ref(k) phi_k||_M   (P_ref(k): projection onto the
                    reference eigenspace of lambda_k, so (near-)degenerate modes
                    are compared as subspaces; 0 = identical up to sign)

Each (package, grid) runs in its own subprocess: wall time and peak memory
(ru_maxrss) are measured in isolation, and a timeout protects the machine.

UQpy note: UQpy 4.2.1 pins numpy 1.26 / torch 2.2 / scikit-learn 1.4 and cannot
be installed or imported on Python 3.14 (``import UQpy`` fails). Its two KL
modules are loaded *unmodified* from site-packages, with a stub for the
type-hint-only ``torch`` import and the ``UQpy.utilities`` namespace. UQpy's
discrete KL decomposes the covariance matrix itself (no quadrature weights), so
its eigenvalues are matrix eigenvalues and are scaled by dx*dy here. It also does
not sort the ``np.linalg.eig`` output; its pairs are sorted here before scoring.

Usage (laptop):  python benchmarks/bench_packages.py --gpu
Usage (server):  python benchmarks/bench_packages.py --grids server --gpu --timeout 7200 \
                     --out outputs/server/packages
Configurations whose dense covariance would not fit in the available RAM are skipped
(see ``mem_estimate``), so the same command is safe on any machine.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time

import numpy as np

LX, LY, ELL, N_MODES = 3.67, 1.0, 0.5, 8
GRIDS = {
    "laptop": [(55, 15), (73, 20), (110, 30), (147, 40), (220, 60)],
    # SPE10-shaped grids up to ~2e5 nodes (dense Q at 2e5 nodes = 320 GB: only matrix-free runs)
    "server": [(55, 15), (110, 30), (220, 60), (330, 90), (440, 120), (660, 180), (880, 240)],
}
HERE = os.path.dirname(os.path.abspath(__file__))


# ----------------------------------------------------------------- reference
def nystrom_1d(a, ell, nq=400):
    """Eigenpairs of exp(-(x-y)^2/(2 ell^2)) on [0, a] (Gauss-Legendre Nystrom)."""
    t, w = np.polynomial.legendre.leggauss(nq)
    x, w = 0.5 * a * (t + 1), 0.5 * a * w
    K = np.exp(-((x[:, None] - x[None, :]) ** 2) / (2 * ell**2))
    sw = np.sqrt(w)
    lam, V = np.linalg.eigh(sw[:, None] * K * sw[None, :])
    lam, V = lam[::-1], V[:, ::-1]
    U = V / sw[:, None]  # nodal values at quadrature points

    def evaluate(xe, k):
        """Nystrom interpolation phi_k(xe) = 1/lam_k sum_j w_j K(xe, x_j) phi_k(x_j)."""
        Ke = np.exp(-((xe[:, None] - x[None, :]) ** 2) / (2 * ell**2))
        return (Ke * w) @ U[:, k] / lam[k]

    return lam, evaluate


def reference(points, n_modes=N_MODES, n1d=12):
    lx, ex = nystrom_1d(LX, ELL)
    ly, ey = nystrom_1d(LY, ELL)
    prod = np.outer(lx[:n1d], ly[:n1d])
    order = np.argsort(prod.ravel())[::-1]
    ii, jj = np.unravel_index(order, prod.shape)
    lam = prod.ravel()[order]
    # keep extra modes so eigenspaces of the last requested modes are complete
    m = n_modes + 4
    modes = np.column_stack([ex(points[:, 0], i) * ey(points[:, 1], j) for i, j in zip(ii[:m], jj[:m])])
    return lam[:m], modes


def eigenfunction_errors(phi, ref_lam, ref_modes, M, rel_cluster=1e-3):
    def mnorm(v):
        return v / np.sqrt(np.einsum("ik,ik->k", v, M @ v))

    phi, R = mnorm(phi), mnorm(ref_modes)
    errs = []
    for k in range(phi.shape[1]):
        cl = np.nonzero(np.abs(ref_lam - ref_lam[k]) <= rel_cluster * ref_lam[k])[0]
        c = R[:, cl].T @ (M @ phi[:, k])
        errs.append(max(0.0, 1.0 - np.sqrt(np.sum(c**2))))
    return errs


# ----------------------------------------------------------------- runners
def run_klfields(nx, ny, variant):
    import klfields as kf
    from klfields import mesh as km

    m = km.rectangle(LX, LY, nx, ny)
    cov = kf.SquaredExponential(sigma=1.0, length_scale=ELL)
    kw = {"dense": dict(method="block", matrix_free=False),
          "matrix_free": dict(method="block", matrix_free=True),
          "lanczos_mf": dict(method="lanczos", matrix_free=True),
          "gpu_mixed": dict(method="block", matrix_free=True, backend="cuda", precision="mixed"),
          "gpu_double": dict(method="block", matrix_free=True, backend="cuda", precision="double")}[variant]
    if variant.startswith("gpu"):
        kf.solve(km.rectangle(1.0, 1.0, 10, 10), cov, 4, **kw)  # warm-up: CUDA context + NVRTC compile
    t0 = time.perf_counter()
    kl = kf.solve(m, cov, N_MODES, **kw)
    return kl.eigenvalues, kl.modes, time.perf_counter() - t0


def run_openturns(nx, ny, variant):
    import openturns as ot

    from klfields import mesh as km

    ot.ResourceMap.SetAsString("KarhunenLoeveP1Algorithm-EigenvaluesSolver", variant.upper())
    m = km.rectangle(LX, LY, nx, ny)
    t0 = time.perf_counter()
    mesh = ot.Mesh(ot.Sample(m.points), [list(map(int, c)) for c in m.cells])
    cov = ot.SquaredExponential([ELL, ELL], [1.0])  # sigma^2 exp(-|h/l|^2 / 2)
    algo = ot.KarhunenLoeveP1Algorithm(mesh, cov, 0.0)
    algo.setNbModes(N_MODES)
    algo.run()
    res = algo.getResult()
    lam = np.array(res.getEigenvalues())
    modes = np.column_stack([np.array(res.getModesAsProcessSample()[k]).ravel() for k in range(len(lam))])
    return lam, modes, time.perf_counter() - t0


def run_uqpy(nx, ny, _variant):
    import importlib.util
    import logging
    import site
    import types
    from typing import Union

    root = next(os.path.join(p, "UQpy") for p in site.getsitepackages() if os.path.isdir(os.path.join(p, "UQpy")))
    torch = types.ModuleType("torch")
    torch.Tensor = type("Tensor", (), {})
    sys.modules["torch"] = torch
    for name in ("UQpy", "UQpy.utilities", "UQpy.stochastic_process"):
        mod = types.ModuleType(name)
        mod.__path__ = [os.path.join(root, *name.split(".")[1:])]
        sys.modules[name] = mod

    def load(name, rel):
        spec = importlib.util.spec_from_file_location(name, os.path.join(root, rel))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    vt = load("UQpy.utilities.ValidationTypes", "utilities/ValidationTypes.py")
    util = sys.modules["UQpy.utilities"]
    util.__dict__.update({k: v for k, v in vt.__dict__.items() if not k.startswith("__")})
    util.__dict__.update(np=np, logging=logging, Union=Union)
    util.__all__ = [k for k in util.__dict__ if not k.startswith("_")]
    kle1 = load("UQpy.stochastic_process.KarhunenLoeveExpansion", "stochastic_process/KarhunenLoeveExpansion.py")
    kle2 = load("UQpy.stochastic_process.KarhunenLoeveExpansion2D", "stochastic_process/KarhunenLoeveExpansion2D.py")

    xs, ys = np.linspace(0, LX, nx + 1), np.linspace(0, LY, ny + 1)
    dx, dy = xs[1] - xs[0], ys[1] - ys[0]
    t0 = time.perf_counter()
    # UQpy input: R(x1, x2, y1, y2) of shape (n1, n1, n2, n2)
    Cx = np.exp(-((xs[:, None] - xs[None, :]) ** 2) / (2 * ELL**2))
    Cy = np.exp(-((ys[:, None] - ys[None, :]) ** 2) / (2 * ELL**2))
    R = Cx[:, :, None, None] * Cy[None, None, :, :]
    th = [N_MODES, N_MODES]
    obj = kle2.KarhunenLoeveExpansion2D(n_samples=1, correlation_function=R, time_intervals=[dx, dy],
                                        thresholds=th, random_state=0)
    # UQpy's eigenpairs: dim-2 pairs (w[:, n], v[:, :, n]) per x-slice, and for each n a 1D KL
    # along dim 1 (lam, phi), built inside run() and not stored; rebuild them the same way.
    lams, modes = [], []
    for n in range(obj.one_dimensional_correlation_function.shape[0]):
        k1 = kle1.KarhunenLoeveExpansion(n_samples=1, correlation_function=obj.one_dimensional_correlation_function[n],
                                         time_interval=dx, threshold=th[0], random_state=0)
        lam1 = np.diag(k1.lam)
        for k in range(th[0]):
            # field term: sqrt(w[u, n]) v[u, :, n] * sqrt(lam1_k) phi_k(u)
            mode = (np.sqrt(obj.w[:, n])[:, None] * obj.v[:, :, n]) * k1.phi[:, k][:, None]  # (n1, n2)
            lams.append(lam1[k])
            modes.append(mode.ravel())
    elapsed = time.perf_counter() - t0
    lams = np.array(lams)
    modes = np.column_stack(modes)
    # variance carried by each term: lam1_k * ||sqrt(w) v||^2 -> normalise modes, move scale to lambda
    scale = np.linalg.norm(modes, axis=0) ** 2
    lam_full = lams * scale * dx * dy  # matrix eigenvalue -> operator eigenvalue (rectangle rule)
    modes = modes / np.sqrt(scale)
    order = np.argsort(lam_full)[::-1][:N_MODES]  # UQpy itself does not sort np.linalg.eig output
    return lam_full[order], modes[:, order], elapsed


RUNNERS = {"klfields": run_klfields, "openturns": run_openturns, "uqpy": run_uqpy}


def _rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def child(pkg, variant, nx, ny, out):
    # import everything the runner needs first, so the memory delta is the solve only
    import scipy.sparse.linalg  # noqa: F401

    import klfields  # noqa: F401
    if pkg == "openturns":
        import openturns  # noqa: F401
    if variant.startswith("gpu"):
        import cupy  # noqa: F401
    if pkg == "uqpy":
        run_uqpy(10, 10, variant)  # loads UQpy's modules (small problem)
    import gc

    gc.collect()

    def status_mb(field):
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith(field + ":"):
                    return int(line.split()[1]) / 1024
        raise RuntimeError(field)

    # reset the kernel's peak-RSS counter (VmHWM) so the peak covers the solve only;
    # exact for C/C++/Fortran allocations and independent of the GIL
    with open("/proc/self/clear_refs", "w") as fh:
        fh.write("5")
    before = status_mb("VmRSS")
    lam, modes, t = RUNNERS[pkg](nx, ny, variant)
    peak = status_mb("VmHWM")
    np.savez(out, lam=np.asarray(lam, float), modes=np.asarray(modes, float))
    print(json.dumps(dict(time=t, peak_mb=peak - before)))


def mem_estimate(pkg, variant, n):
    """Rough peak bytes of one run (used to skip runs that cannot fit in RAM)."""
    if pkg == "klfields" and variant != "dense":
        return 3e3 * n * 8 + 5e8  # basis + points; GPU host side ~ CUDA context
    if pkg == "uqpy":
        return 3 * 8.0 * n * n  # 4D correlation array plus copies
    if pkg == "openturns" and variant == "lapack":
        return 4 * 8.0 * n * n
    return 1.25 * 8.0 * n * n  # one dense n x n matrix (klfields dense, OpenTURNS SPECTRA)


def mem_available():
    with open("/proc/meminfo") as fh:
        for line in fh:
            if line.startswith("MemAvailable:"):
                cap = float(os.environ.get("KLF_MEM_CAP_GB", "inf")) * 1e9  # shared servers
                return min(int(line.split()[1]) * 1024, cap)
    return float("inf")


def machine_info():
    info = dict(cpu_count=os.cpu_count(), omp_num_threads=os.environ.get("OMP_NUM_THREADS"),
                mem_total_gb=None, cpu=None, gpu=None, python=sys.version.split()[0])
    try:
        with open("/proc/cpuinfo") as fh:
            info["cpu"] = next(l.split(":", 1)[1].strip() for l in fh if l.startswith("model name"))
        with open("/proc/meminfo") as fh:
            info["mem_total_gb"] = int(next(l for l in fh if l.startswith("MemTotal")).split()[1]) / 2**20
    except (OSError, StopIteration):
        pass
    try:
        from klfields.gpu import device_info

        info["gpu"] = device_info() or None
    except Exception:
        pass
    import klfields
    import scipy

    info.update(numpy=np.__version__, scipy=scipy.__version__, klfields=klfields.__version__)
    try:
        import openturns

        info["openturns"] = openturns.__version__
    except ImportError:
        pass
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grids", default="laptop", help="'laptop', 'server', or a list like 110x30,220x60")
    ap.add_argument("--configs", default=None,
                    help="comma list of pkg:variant to run (default: all), e.g. klfields:matrix_free,openturns:spectra")
    ap.add_argument("--max-nodes", type=int, default=10**9)
    ap.add_argument("--max-lapack", type=int, default=3500, help="node limit for OpenTURNS default (LAPACK)")
    ap.add_argument("--max-uqpy", type=int, default=6100, help="node limit for UQpy (4D correlation array)")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--out", default="outputs/packages")
    ap.add_argument("--child", nargs=5, metavar=("PKG", "VARIANT", "NX", "NY", "OUT"))
    args = ap.parse_args()
    if args.child:
        pkg, variant, nx, ny, out = args.child
        return child(pkg, variant, int(nx), int(ny), out)

    sys.path.insert(0, os.path.join(HERE, "..", "src"))
    from klfields import mesh as km

    os.makedirs(args.out, exist_ok=True)
    configs = [("klfields", "dense"), ("klfields", "matrix_free"), ("klfields", "lanczos_mf")]
    if args.gpu:
        configs += [("klfields", "gpu_mixed"), ("klfields", "gpu_double")]
    configs += [("openturns", "lapack"), ("openturns", "spectra"), ("uqpy", "discrete")]
    if args.configs:
        wanted = [tuple(c.split(":")) for c in args.configs.split(",")]
        configs = [c for c in configs if c in wanted]
    grids = GRIDS[args.grids] if args.grids in GRIDS else [tuple(map(int, g.split("x"))) for g in args.grids.split(",")]
    # per-configuration node limits (protect the laptop; OpenTURNS/LAPACK timed out at 6,068 nodes)
    limits = {("openturns", "lapack"): args.max_lapack, ("uqpy", "discrete"): args.max_uqpy,
              ("klfields", "lanczos_mf"): 31000}  # ARPACK ablation only up to ~3e4 nodes

    rows = []
    machine = machine_info()
    print(json.dumps(machine), flush=True)
    for nx, ny in grids:
        m = km.rectangle(LX, LY, nx, ny)
        if m.n_points > args.max_nodes:
            continue
        M = km.mass_matrix(m)
        ref_lam, ref_modes = reference(m.points)
        saved = {}
        for pkg, variant in configs:
            if m.n_points > limits.get((pkg, variant), 10**9):
                continue
            if mem_estimate(pkg, variant, m.n_points) > 0.8 * mem_available():
                rows.append(dict(package=pkg, variant=variant, grid=f"{nx}x{ny}", nodes=m.n_points,
                                 error=f"skipped: needs ~{mem_estimate(pkg, variant, m.n_points) / 1e9:.0f} GB RAM"))
                print(json.dumps(rows[-1]), flush=True)
                continue
            tag = f"{pkg}-{variant}-{nx}x{ny}"
            npz = os.path.join(args.out, tag + ".npz")
            cmd = [sys.executable, __file__, "--child", pkg, variant, str(nx), str(ny), npz]
            row = dict(package=pkg, variant=variant, grid=f"{nx}x{ny}", nodes=m.n_points)
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
                if p.returncode != 0:
                    row["error"] = p.stderr.strip().splitlines()[-1] if p.stderr else "failed"
                else:
                    info = json.loads(p.stdout.strip().splitlines()[-1])
                    z = np.load(npz)
                    lam, modes = z["lam"], z["modes"]
                    k = min(len(lam), N_MODES)
                    row.update(time_s=info["time"], peak_mb=info["peak_mb"],
                               eig_err=[float(abs(lam[i] - ref_lam[i]) / ref_lam[i]) for i in range(k)],
                               fun_err=eigenfunction_errors(modes[:, :k], ref_lam, ref_modes, M))
                    row["eig_err_max"] = max(row["eig_err"])
                    row["fun_err_max"] = max(row["fun_err"])
                    saved[(pkg, variant)] = (lam[:k], modes[:, :k])
                    os.remove(npz)
            except subprocess.TimeoutExpired:
                row["error"] = f"timeout > {args.timeout}s"
            rows.append(row)
            show = {k: (f"{v:.3g}" if isinstance(v, float) else v) for k, v in row.items() if k not in ("eig_err", "fun_err")}
            print(json.dumps(show), flush=True)
        # pairwise: klfields vs OpenTURNS (both P1 Galerkin -> should agree to round-off)
        if ("openturns", "spectra") in saved:
            lo, mo = saved[("openturns", "spectra")]
            for r in rows:
                key = (r["package"], r["variant"])
                if r["grid"] == f"{nx}x{ny}" and r["package"] == "klfields" and key in saved:
                    lk, mk = saved[key]
                    r["vs_openturns_eig"] = float(np.max(np.abs(lk - lo) / lo))
                    r["vs_openturns_fun"] = float(max(eigenfunction_errors(mk, lo, mo, M)))
                    print(f"   {key[1]} vs openturns/spectra: eig {r['vs_openturns_eig']:.1e}, "
                          f"fun {r['vs_openturns_fun']:.1e}", flush=True)
    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump(dict(reference="separable SE, Gauss-Legendre Nystrom (400 pts per direction)",
                       ell=ELL, n_modes=N_MODES, machine=machine, rows=rows), fh, indent=1)
    print(f"saved {args.out}/results.json")


if __name__ == "__main__":
    main()
