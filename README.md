# klfield

Karhunen-Loève (KL) expansion of scalar and vector Gaussian random fields on
1D/2D/3D finite element meshes. Compiled C++/OpenMP backend, optional CUDA
backend, and matrix-free solvers whose memory grows linearly with mesh size.

[![tests](https://github.com/beriloosantos/klfield/actions/workflows/tests.yml/badge.svg)](https://github.com/beriloosantos/klfield/actions/workflows/tests.yml)

> Status: alpha (0.1.0). The API may still change; see [CHANGELOG.md](CHANGELOG.md).

## Install (from source)

```bash
git clone https://github.com/beriloosantos/klfield.git && cd klfield
python -m venv .venv && . .venv/bin/activate
pip install scikit-build-core pybind11 numpy scipy
pip install -e . --no-build-isolation      # builds the C++/OpenMP backend
pip install meshio pytest                  # mesh files (gmsh, VTU, XDMF, dolfin XML) and tests
pip install cupy-cuda12x                   # optional GPU backend (no CUDA toolkit needed)
pytest
```

## Quick start

```python
import numpy as np
import klfield as kf
from klfield import mesh

m = mesh.box(1.0, 0.5, 0.5, 20, 10, 10)                 # or mesh.read("lv.msh")
cov = kf.Matern52(sigma=0.3, length_scale=(0.4, 0.2, 0.2))  # anisotropic
kl = kf.solve(m, cov, n_modes=32)                       # auto: dense LAPACK / block Krylov / matrix-free
print(kl.eigenvalues[:5], kl.variance_fraction()[-1])
fields = kl.sample(100, rng=0)                          # (100, n_points)
kl_gpu = kf.solve(m, cov, 32, backend="cuda", precision="mixed")  # GPU, if available
my = kf.Isotropic(rho=lambda r: np.exp(-r) * np.cos(2 * r), length_scale=0.2)  # user kernel, compiled speed

# vector field with correlated components
unit = kf.solve(m, kf.Matern52(sigma=1.0, length_scale=0.3), 32)
vkl = kf.vector_kl(unit, B=[[1.0, 0.3, 0.0], [0.3, 1.0, 0.0], [0.0, 0.0, 0.5]])
u = vkl.sample(10)                                      # (10, n_points, 3)
```

Tutorials (scripts and Jupyter notebooks): see [`demos/`](demos/README.md).

No FEniCS needed: `klfield.fem` has P1 stiffness/gradients/Laplace solves, and
`klfield.applications.lv` builds LV meshes and rule-based fibres
(`examples/lv_fibers_kl.py` runs the full fibre-uncertainty pipeline).

Mass matrices from other FE codes (FEniCS/dolfinx, scikit-fem, ...) can be
passed directly: `kf.solve(points, cov, k, mass=M)`.

## Formulation

The P1 Galerkin discretisation of the Fredholm problem
`∫ C(x,y) φ(y) dy = λ φ(x)` gives `M Q M c = λ M c`, where `Q_ij = C(x_i, x_j)`
and `M` is the mass matrix. klfield keeps `M` sparse, computes only the leading
eigenpairs, and can apply `Q` without storing it.

## Benchmarks

* SPE10 layer (896 to 3,441 nodes, 8 modes): 104-262x faster than the earlier
  implementation on the CPU and up to ~1,000x on a GPU, with eigenvalues equal to
  ~1e-15.
* 119,641 nodes, 8 modes: 42.6 s and 450 MB matrix-free on 32 CPU threads (OpenTURNS
  with Spectra: 239 s and 109 GB); 1.9 s on an A100 in mixed precision.
* Cube with 10^6 nodes, 20 modes: 2,949 s on 32 CPU threads, 136 s (double) and
  73 s (mixed) on an A100, using 7.1 GB (a stored covariance matrix would need 8 TB).

Scripts and instructions: [`benchmarks/`](benchmarks/) and
[`benchmarks/server/README.md`](benchmarks/server/README.md).

## Project history

klfield replaces earlier research scripts (Python, C with OpenMP/MPI, and CUDA)
used for permeability fields in porous media and fibre uncertainty in cardiac
models. Copies are kept in [`legacy/`](legacy/README.md); the course project that
started the parallel versions is at
https://github.com/beriloosantos/parallel_programming.

## Contributing and support

Bug reports, questions and feature requests: open an
[issue](https://github.com/beriloosantos/klfield/issues). Pull requests are
welcome; see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT, see [LICENSE](LICENSE).
