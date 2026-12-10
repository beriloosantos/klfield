---
title: 'klfield: scalable Karhunen-Loève expansion of random fields on finite element meshes in Python'
tags:
  - Python
  - C++
  - CUDA
  - uncertainty quantification
  - random fields
  - Karhunen-Loève expansion
  - finite element method
authors:
  - name: Berilo de Oliveira Santos
    orcid: 0000-0000-0000-0000  # TODO
    affiliation: "1, 2"
  # TODO: co-authors (e.g. B. M. Rocha, R. Weber dos Santos), as agreed with the group
affiliations:
  - name: Laboratory of Applied Mathematics (LAMAP), Federal University of Juiz de Fora, Brazil
    index: 1
  - name: Graduate Program in Computational Modeling, Federal University of Juiz de Fora, Brazil
    index: 2
date: TBD
bibliography: paper.bib
---

<!--
DRAFT v0.2 (2026-12-08). All numbers come from the server benchmark campaign
(2x AMD EPYC 7742, 1 TB RAM, NVIDIA A100 80 GB, 32 OpenMP threads unless stated;
benchmarks/server/run_all.sh -> outputs/server/{packages,scaling,spe10}/results.json).
JOSS limit: 750-1750 words in the body.
-->

# Summary

The Karhunen-Loève expansion (KLE) is a widely employed method for the representation
of random fields, since it decomposes a field with a given expected value and covariance
function into deterministic eigenfunctions weighted by uncorrelated random variables
[@Karhunen1947; @Loeve1977; @GhanemSpanos1991]. When truncated to the $n_{KL}$ terms
associated with the largest eigenvalues, a scalar field $k(\mathbf{x}, \theta)$ defined over
$D \subset \mathbb{R}^d$ is written as

$$
k(\mathbf{x}, \theta) \approx \bar{K}(\mathbf{x}) + \sum_{i=1}^{n_{KL}} \eta_i(\theta) \sqrt{\lambda_i}\, \phi_i(\mathbf{x}),
\qquad
\int_D C(\mathbf{y}, \mathbf{x})\, \phi_i(\mathbf{y})\, d\mathbf{y} = \lambda_i \phi_i(\mathbf{x}),
$$

where $\bar{K}(\mathbf{x})$ is the expected value, $\{\eta_i(\theta)\}$ are independent random
variables and $(\lambda_i, \phi_i)$ are the eigenpairs of the Fredholm integral equation with
covariance function $C$. In this way, the dimension of the stochastic space is reduced from
infinity to $n_{KL}$, which makes the KLE the usual input of uncertainty quantification (UQ)
and sensitivity analysis (SA) studies based on Monte Carlo or Polynomial Chaos Expansion
(PCE) [@deOliveiraSantos2025]. On a finite element mesh with $n$ nodes and P1 basis
functions $v_j$, the eigenpairs are obtained from the generalized eigenvalue problem

$$
\mathbf{T}\boldsymbol{\phi}_i = \lambda_i \mathbf{M}\boldsymbol{\phi}_i, \qquad
\mathbf{T} = \mathbf{M}^T\mathbf{Q}\mathbf{M}, \qquad
M_{ij} = \int_D v_i v_j\, d\mathbf{x}, \qquad Q_{ij} = C(\mathbf{x}_i, \mathbf{x}_j).
$$

`klfield` is a Python package that solves this problem on 1D, 2D and 3D simplicial meshes
(including surfaces embedded in 3D) for scalar and vector-valued fields. Its compute
kernels are written in C++/OpenMP and CUDA, while the user works only with NumPy arrays.
The package provides the covariance models, the P1 mass matrices, the eigensolvers and
the sampling of realizations, together with application modules for cardiac fibre
orientation and porous media permeability.

# Statement of need

The main difficulty of the KLE on realistic geometries is its computational cost. The
covariance matrix $\mathbf{Q}$ is dense, so its storage grows as $O(n^2)$, and a full
eigendecomposition of $\mathbf{T}$ costs $O(n^3)$ operations, although only a few dozen
eigenpairs are usually needed. In previous works of the authors, the KLE was used to
generate permeability fields for foam flow in porous media [@deOliveiraSantos2025] and
spatially correlated perturbations of cardiac fibres in left ventricle (LV) models
[@Santos2021; @RodriguezCantano2019]. In those studies the expansion was computed with
in-house Python scripts that assembled $\mathbf{Q}$ in nested loops, formed $\mathbf{T}$
as a product of dense matrices and computed the eigenpairs with a non-symmetric solver.
For the SPE10 layer with 13,481 nodes [@Christie2001], computing and saving the
covariance matrix alone took 756 s and the matrix occupied 4.5 GB, and a realistic LV mesh with 210,407 nodes could not be
treated at all, since its dense covariance matrix requires 354 GB. This restricted the
correlation lengths, the mesh resolutions and the number of samples that could be
considered in the UQ studies.

`klfield` was developed to remove these limitations. It targets researchers who already
have a finite element model and need the KLE of an input field on the same mesh, without
changing their solver. In this context, the package has three goals: (i) to compute only
the leading eigenpairs, with a cost dominated by a few products with $\mathbf{Q}$;
(ii) to never store $\mathbf{Q}$ when it does not fit in memory, so that the memory grows
as $O(n)$ instead of $O(n^2)$; and (iii) to run the same computation on CPUs and GPUs
from the same Python call. Moreover, since installing finite element libraries such as
FEniCS [@Logg2012] is not always simple and is not supported natively on Windows,
`klfield` includes the minimal P1 tools needed by the applications (mass and stiffness
matrices, gradients, boundary markers and a Poisson solver) and depends only on NumPy and
SciPy [@Harris2020; @Virtanen2020].

# State of the field

Several open-source packages generate random fields, but few of them compute the KLE on
unstructured meshes. GSTools [@Muller2022] generates fields by the randomization method
and does not provide eigenpairs. UQpy [@Olivier2020; @Tsapetis2023] computes a discrete
KLE from a user-supplied correlation matrix on one- and two-dimensional grids.
GaussianRandomFields.jl [@Robbe2023] provides the KLE on grids and finite element meshes,
but in Julia. OpenTURNS [@Baudin2017] is the closest alternative: its
`KarhunenLoeveP1Algorithm` solves the same P1 Galerkin problem on arbitrary meshes from
Python, with a C++ core. It stores $\mathbf{Q}$ as a dense matrix (the hierarchical-matrix
option is not included in the distributed wheels) and, by default, computes the full
spectrum with LAPACK; a partial eigensolver (Spectra) can be selected through its
resource map. Fast methods for the KLE based on fast multipole or hierarchical matrices
have also been proposed [@Schwab2006; @Khoromskij2009], but, to the best of our
knowledge, no maintained Python package combines a mesh-based Galerkin KLE with
matrix-free products and GPU execution.

\autoref{tab:packages} compares `klfield`, OpenTURNS and UQpy on the SPE10 domain
($3.67 \times 1$) with the squared exponential covariance function, $\sigma_{KL} = 1$,
$l_{KL} = 0.5$ and $n_{KL} = 8$, on the same nodes. Since this covariance function is
separable, the exact eigenpairs are products of one-dimensional eigenpairs, which were
computed independently of all packages by Gauss-Legendre Nyström quadrature. `klfield`
and OpenTURNS agree with each other to $10^{-13}$ (eigenvalues) and $10^{-14}$
(eigenfunctions), as expected, since both solve the same discrete problem. UQpy, which
decomposes the covariance matrix without quadrature weights, presents eigenvalue errors
16 to 64 times larger. The results show that the performance of
OpenTURNS depends strongly on the eigensolver: with Spectra its run time is comparable to
`klfield` with a stored $\mathbf{Q}$, while the default solver is two to three orders of
magnitude slower. The main difference is in memory: at 119,641 nodes, the matrix-free
mode of `klfield` reaches the same accuracy with 450 MB, against 109 GB for OpenTURNS,
in a shorter time (43 s against 239 s), and the GPU reduces the time to 1.9 s. At
212,321 nodes, where a dense $\mathbf{Q}$ would require about 450 GB, only the matrix-free
modes were run (110 s on the CPU and 2.9 s on the GPU).

: Eigenvalue and eigenfunction errors (maximum over the 8 modes) with respect to the
exact reference, wall time and peak memory (one run on a server with two AMD EPYC 7742
processors, 32 OpenMP threads, and an NVIDIA A100 GPU; GPU memory is host memory, mostly
the CUDA context).
\label{tab:packages}

| Nodes | Package / mode | Time [s] | Memory [MB] | Eigenvalue error | Eigenfunction error |
|---:|---|---:|---:|---:|---:|
| 3,441 | `klfield`, stored $\mathbf{Q}$ | 0.17 | 108 | 2.5e-3 | 5.2e-6 |
| 3,441 | `klfield`, matrix-free | 0.11 | 19 | 2.5e-3 | 5.2e-6 |
| 3,441 | OpenTURNS, LAPACK (default) | 150 | 832 | 2.5e-3 | 5.2e-6 |
| 3,441 | OpenTURNS, Spectra | 0.26 | 114 | 2.5e-3 | 5.2e-6 |
| 3,441 | UQpy 4.2.1 | 0.70 | 100 | 8.1e-2 | 3.5e-4 |
| 13,481 | `klfield`, stored $\mathbf{Q}$ | 1.7 | 1,433 | 6.3e-4 | 3.3e-7 |
| 13,481 | `klfield`, matrix-free | 0.68 | 45 | 6.3e-4 | 3.3e-7 |
| 13,481 | `klfield`, GPU (mixed precision) | 0.12 | 195 | 6.3e-4 | 3.3e-7 |
| 13,481 | OpenTURNS, Spectra | 2.6 | 1,414 | 6.3e-4 | 3.3e-7 |
| 13,481 | UQpy 4.2.1 | 9.5 | 1,426 | 4.0e-2 | 8.7e-5 |
| 119,641 | `klfield`, stored $\mathbf{Q}$ | 180 | 109,657 | 7.0e-5 | 4.1e-9 |
| 119,641 | `klfield`, matrix-free | 43 | 450 | 7.0e-5 | 4.1e-9 |
| 119,641 | `klfield`, GPU (mixed precision) | 1.9 | 553 | 7.0e-5 | 4.1e-9 |
| 119,641 | OpenTURNS, Spectra | 239 | 109,339 | 7.0e-5 | 4.1e-9 |
| 212,321 | `klfield`, matrix-free | 110 | 700 | 3.9e-5 | 1.3e-9 |
| 212,321 | `klfield`, GPU (mixed precision) | 2.9 | 730 | 3.9e-5 | 1.3e-9 |

# Software design

The user interface is a single function, `klfield.solve(mesh, covariance, n_modes)`,
which returns an object with the eigenvalues, the M-orthonormal modes, the fraction of
the variance captured and methods to sample realizations, to evaluate the modes at new
points (Nyström interpolation) and to save the results. The design follows three ideas.

*Covariance models as data.* Each covariance model (squared exponential, which is the
default, exponential, Matérn 3/2 and 5/2, rational quadratic, and a tabulated isotropic
function $\rho(r)$ defined by the user) is a small Python object with a variance and
isotropic or anisotropic correlation lengths. Coordinates are scaled by the correlation
lengths in Python, and the compiled backends only evaluate $\rho(r)$ from a single C++
header shared by the CPU and GPU code, so both evaluate identical formulas. Arbitrary
Python functions are also accepted, with the NumPy backend.

*Interchangeable backends.* The covariance operator offers dense assembly and the
product $\mathbf{Q}\mathbf{X}$ for a block of vectors $\mathbf{X}$. The NumPy, C++/OpenMP
(pybind11) and CUDA backends implement the same operations; the CUDA kernels are compiled
at run time through CuPy [@Okuta2017] and NVRTC, so no CUDA toolkit is needed at
installation. On consumer GPUs, whose double-precision throughput is a small fraction of
the single-precision one, a mixed-precision mode evaluates the kernel in single precision
and accumulates in double precision, with relative errors of about $10^{-7}$ in the
eigenvalues.

*A block eigensolver for matrix-free products.* When $\mathbf{Q}$ is not stored, each
product with $\mathbf{Q}$ requires the $n^2$ kernel evaluations, whose cost is almost
independent of the number of columns of $\mathbf{X}$. Single-vector Lanczos methods such
as ARPACK [@Lehoucq1998] require one full pass over the $n^2$ pairs per Krylov vector. For
this reason, `klfield` uses a block Krylov method with Rayleigh-Ritz extraction in the
$\mathbf{M}$ inner product and thick restart [@Golub1977; @Saad2011], with blocks of about
$1.5\,n_{KL}$ vectors. In the benchmarks of this paper, it converges in four to nine block
products to a relative residual of $10^{-10}$, which made the matrix-free solve up to four
times faster than ARPACK on the same backend. In the C++ backend, the kernel values are computed in
tiles of 32 rows by 128 points, so that each tile of $\mathbf{X}$ is reused from cache by
all rows of the tile; this made the products limited by arithmetic instead of memory
bandwidth and allowed them to scale with the number of cores. The sparse mass matrix is never densified, and a
lumped mass option turns the problem into a standard symmetric one. Vector-valued fields
are handled through a separable coregionalization model $\mathbf{B} \otimes \rho$, whose
eigenpairs follow from the scalar ones.

\autoref{fig:scaling} shows the scaling of the matrix-free solver on three-dimensional
meshes up to one million nodes with $n_{KL} = 20$, for a unit cube with an exact
reference and for an LV wall mesh. A stored $\mathbf{Q}$ would require about 10 TB at this
size, while the matrix-free solve used 7.1 GB (cube) and 11.1 GB (LV) and took 2,949 s and
6,556 s on 32 CPU threads, 136 s and 246 s on the GPU in double precision, and 73 s and
122 s in mixed precision. The wall time grows as $O(n^2)$, and the eigenvalue error in the cube decreases at second order, from
$1.3 \times 10^{-2}$ at 10,648 nodes to $6.0 \times 10^{-4}$ at $10^6$ nodes. The OpenMP
backend reaches speedups of 27 and 44 on 32 and 64 threads.

![Wall time of the matrix-free KLE on 3D meshes (CPU and GPU) and strong scaling of the
OpenMP backend for the cube with 97,336 nodes.\label{fig:scaling}](figures/fig_scaling.pdf)

# Research impact statement

`klfield` replaces the scripts used in the foam flow study of @deOliveiraSantos2025 and in
the fibre dispersion study of @Santos2021. For the SPE10 case it reproduces the eigenpairs
of the original scripts to $5 \times 10^{-15}$ while being 104 to 262 times faster on the
same nodes (up to about 1,000 times on the GPU), and it writes the permeability realizations in the format read by the flow
simulator. For cardiac models, the `applications` modules build a truncated ellipsoidal LV
mesh, compute rule-based fibres with the Laplace-Dirichlet rule-based method of
@Bayer2012 without FEniCS, and perturb the local fibre frame with spatially correlated
angles generated by the KLE, either about one axis (isotropic) or about up to three axes
with independent expansions (anisotropic). The dispersion of the resulting fibre fields
can be measured with the myoarchitectural disarray index [@GarciaCanadilla2019]. These
tools allow UQ studies of cardiac electromechanics and of flow in porous media on mesh
resolutions that were not feasible with the previous implementation. The package has an automated test suite (analytical eigenvalues, agreement between
backends and with the previous implementation), and all benchmarks in this paper are
reproduced by the scripts in the `benchmarks` folder.

# AI usage disclosure

<!-- TODO (authors): JOSS asks for a statement on the use of generative AI. Draft: -->
Generative AI tools (Claude, Anthropic) were used to assist in writing parts of the code,
the tests, the benchmark scripts and the first draft of this paper. All results were
checked by the authors against analytical solutions, against the previous implementation
and against OpenTURNS, and the authors take full responsibility for the content.

# Acknowledgements

<!-- TODO: funding (CAPES / CNPq / FAPEMIG / UFJF, grant numbers) and computing resources. -->
The authors thank the Graduate Program in Computational Modeling of the Federal
University of Juiz de Fora for the computational resources.

# References
