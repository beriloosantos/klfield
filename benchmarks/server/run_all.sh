#!/usr/bin/env bash
# Server benchmark campaign for the klfields paper.
#
#   bash benchmarks/server/run_all.sh            # everything (CPU + GPU if CuPy finds one)
#   STAGES="packages" bash benchmarks/server/run_all.sh
#   NOHUP: nohup bash benchmarks/server/run_all.sh > server.log 2>&1 &
#   shared server: THREADS=64 MAX_THREADS=128 MEM_CAP_GB=300 nohup bash ... &
#   (THREADS: OpenMP threads of every run; MAX_THREADS: top of the strong-scaling sweep;
#    MEM_CAP_GB: RAM the benchmarks may plan for; NICE: priority, default 10)
#
# Stages (each resumable/safe to rerun; outputs in outputs/server/<stage>):
#   tests     full test suite (CPU + GPU) on this machine
#   packages  klfields vs OpenTURNS vs UQpy, eigenvalues/eigenfunctions vs exact reference,
#             SPE10 domain, up to ~2e5 nodes (dense runs skipped when RAM is short)
#   scaling   3D cube (exact reference) and LV meshes, 1e4..1e6 nodes, CPU/GPU, FP64/mixed
#   threads   CPU strong scaling (OpenMP threads) at 1e5 nodes
#   spe10     legacy algorithm vs klfields on SPE10 grids (eigen errors + speedup)
#   figures   paper/figures from the JSON results
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-.venv/bin/python}
OUT=${OUT:-outputs/server}
STAGES=${STAGES:-"tests packages scaling threads spe10 figures"}
TIMEOUT=${TIMEOUT:-14400}          # per run, seconds
# Shared machines: the OpenMP thread count of the normal runs, the largest count of the
# strong-scaling stage, and a RAM cap for the dense/OpenTURNS runs (GB, empty = all free RAM).
export OMP_NUM_THREADS=${THREADS:-$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)}
MAX_THREADS=${MAX_THREADS:-$OMP_NUM_THREADS}
[ -n "${MEM_CAP_GB:-}" ] && export KLF_MEM_CAP_GB=$MEM_CAP_GB
USABLE=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)   # CPUs this process may run on
if [ "$OMP_NUM_THREADS" -gt "$USABLE" ] || [ "$MAX_THREADS" -gt "$USABLE" ]; then
  echo "WARNING: only $USABLE usable CPU(s) (affinity/cgroup limit; 'nproc --all' = $(nproc --all))," \
       "but THREADS=$OMP_NUM_THREADS MAX_THREADS=$MAX_THREADS: CPU timings would be wrong." >&2
  [ -z "${FORCE:-}" ] && { echo "Fix the limit (or set FORCE=1) and rerun." >&2; exit 1; }
fi
renice -n "${NICE:-10}" $$ >/dev/null 2>&1 || true   # low priority, inherited by every run
mkdir -p "$OUT"

GPU_FLAG=""
if $PY -c "import klfields.gpu as g; raise SystemExit(0 if g.HAS_GPU else 1)" 2>/dev/null; then
  GPU_FLAG="--gpu"; echo "GPU: $($PY -c 'import klfields.gpu as g; print(g.device_info())')"
else
  echo "GPU: none (CPU-only campaign)"
fi
$PY -c "import klfields, numpy, scipy; print('klfields', klfields.__version__, '| numpy', numpy.__version__, '| scipy', scipy.__version__)"
echo "CPU: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) | $(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc) logical CPUs, OMP_NUM_THREADS=$OMP_NUM_THREADS, RAM $(free -g | awk '/Mem/{print $2}') GB, cap ${MEM_CAP_GB:-none}"

for stage in $STAGES; do
  echo "=== $stage  ($(date -Is))"
  case $stage in
    tests)
      $PY -m pytest -q tests | tee "$OUT/tests.log" ;;
    packages)
      $PY benchmarks/bench_packages.py --grids server $GPU_FLAG --timeout "$TIMEOUT" \
          --max-lapack 6100 --max-uqpy 14000 --out "$OUT/packages" | tee -a "$OUT/packages.log" ;;
    scaling)
      $PY benchmarks/bench_scaling.py --preset server $GPU_FLAG --timeout "$TIMEOUT" \
          --out "$OUT/scaling" | tee -a "$OUT/scaling.log" ;;
    threads)
      T=1; LIST=""; while [ $T -le "$MAX_THREADS" ]; do LIST="$LIST${LIST:+,}$T"; T=$((T*2)); done
      [ "${LIST##*,}" != "$MAX_THREADS" ] && LIST="$LIST,$MAX_THREADS"
      $PY benchmarks/bench_scaling.py --cases cube --sizes 1e5 --variants cpu_mf --threads "$LIST" \
          --threads-size 1e5 --timeout "$TIMEOUT" --out "$OUT/scaling" | tee -a "$OUT/threads.log" ;;
    spe10)
      $PY benchmarks/bench_spe10.py --legacy-max 3500 $GPU_FLAG --out "$OUT/spe10" | tee "$OUT/spe10.log" ;;
    figures)
      $PY benchmarks/make_figures.py --packages "$OUT/packages/results.json" \
          --scaling "$OUT/scaling/results.json" --out "$OUT/figures" ;;
    *) echo "unknown stage $stage"; exit 1 ;;
  esac
done
tar czf "$OUT.tar.gz" "$OUT" && echo "results archived in $OUT.tar.gz"
