# Server benchmark campaign

Everything the paper needs from the server is produced by one script. Each stage is
safe to rerun: finished runs are skipped, and runs that cannot fit in RAM are
skipped with a note instead of crashing the machine.

## 0. On a shared server without a queue

Run directly on the node, but follow the local rules. If `$HOME` has a small
quota, put the project, venv and pip cache on a data disk; the scripts lower
their own priority (`renice 10`) and the variables below keep the run polite.

```bash
mkdir -p /data/$USER && cd /data/$USER                   # copy/unpack the project here
export PIP_CACHE_DIR=/data/$USER/.pipcache               # keep pip out of a small $HOME
module avail 2>&1 | grep -iE 'python|gcc'                 # if the system python/g++ are old:
# module load gcc/13.1.0 python/3.11                      # (names as listed by module avail)
nvidia-smi                                                # with several GPUs: pick an idle one
export CUDA_VISIBLE_DEVICES=0                             # (or 1)
```

Then do the setup below (CUDA 13 driver: `cupy-cuda13x`), and launch with limits:

```bash
THREADS=64 MAX_THREADS=128 MEM_CAP_GB=300 \
  nohup bash benchmarks/server/run_all.sh > server.log 2>&1 &
```

* `THREADS`: OpenMP threads of every run (server default is 8, which would throttle
  the CPU results); 64 = one of the two 64-core sockets.
* `MAX_THREADS`: top of the strong-scaling sweep (1, 2, 4, ..., 128). Run it when the
  machine is quiet (`htop`), otherwise the curve measures the other users.
* `MEM_CAP_GB`: RAM the dense (stored Q) and OpenTURNS runs may plan for. 300 GB
  allows stored Q up to ~150k nodes; the matrix-free runs need far less.

## 1. Setup (once)

```bash
# copy the project (no data beyond data/spe10 is needed), then:
cd KL_py
python3 -m venv .venv            # Python >= 3.10
.venv/bin/pip install -U pip scikit-build-core pybind11 numpy scipy pytest meshio matplotlib
.venv/bin/pip install -e . --no-build-isolation          # builds the C++/OpenMP backend

# GPU (optional): pick the CuPy wheel that matches the driver's CUDA major version
nvidia-smi                                               # "CUDA Version: 12.x" or "13.x"
.venv/bin/pip install cupy-cuda12x                       # or cupy-cuda13x
# CuPy needs NVRTC; if `python -c "import cupy; cupy.arange(3).sum()"` fails, also:
.venv/bin/pip install nvidia-cuda-nvrtc-cu12             # (cu13 for CUDA 13)

# competitors
.venv/bin/pip install openturns
.venv/bin/pip install --no-deps UQpy==4.2.1 && .venv/bin/pip install beartype
```

UQpy 4.2.1 pins old numpy/torch versions; it is installed without dependencies and
its two KL modules are loaded through a shim (see `benchmarks/bench_packages.py`).
If UQpy is missing, its rows report an import error and everything else runs.

Check:

```bash
.venv/bin/python -m pytest -q tests          # 46 tests; GPU tests are skipped without a GPU
```

## 2. Run

```bash
nohup bash benchmarks/server/run_all.sh > server.log 2>&1 &
tail -f server.log
```

Useful variables:

| variable | default | meaning |
|---|---|---|
| `STAGES` | `tests packages scaling threads spe10 figures` | subset/order of stages |
| `TIMEOUT` | `14400` | per-run timeout in seconds |
| `OUT` | `outputs/server` | output folder (archived to `outputs/server.tar.gz`) |
| `OMP_NUM_THREADS` | all cores | threads of the C++ backend (the `threads` stage sets it itself) |

On a shared node, pin the job (e.g. `taskset -c 0-31` or a SLURM allocation with
`--exclusive`) so timings are not disturbed by other users.

## 3. What each stage measures

| stage | script | sizes | output |
|---|---|---|---|
| tests | `pytest` | | `tests.log` |
| packages | `bench_packages.py --grids server` | SPE10 domain, 896 ... 212k nodes | eigenvalue/eigenfunction error vs exact separable reference, time, peak RAM; klfields (stored Q, matrix-free, ARPACK ablation, GPU FP64/mixed), OpenTURNS (LAPACK, SPECTRA), UQpy |
| scaling | `bench_scaling.py --preset server` | 1e4, 3e4, 1e5, 3e5, 1e6 nodes | 3D unit cube (exact reference) and LV wall; CPU matrix-free / stored Q, GPU FP64 / mixed |
| threads | `bench_scaling.py --threads ...` | 1e5 nodes | OpenMP strong scaling 1, 2, 4, ... cores |
| spe10 | `bench_spe10.py` | SPE10 grids up to 13k | legacy algorithm vs klfields |
| figures | `make_figures.py` | | `fig_packages.pdf`, `fig_scaling.pdf` |

Rough cost on a 64-core node with one A100 (estimates; matrix-free time grows as n^2):
packages ~1-2 h (dominated by OpenTURNS/LAPACK at 6k nodes and matrix-free at 2e5),
scaling ~4-8 h (1e6-node CPU runs ~30-60 min each), threads ~1 h. Drop `1e6` with
`--sizes` in `run_all.sh` if time is short.

## 4. Bring back

`outputs/server.tar.gz` (JSON + logs + figures, a few MB). The paper tables are
filled from `packages/results.json` and `scaling/results.json`.
