#!/usr/bin/env bash
#MSUB -r inlet-fmm-dense-compare
#MSUB -A gen18004
#MSUB -q rome
#MSUB -n 1
#MSUB -N 1
#MSUB -c 32
#MSUB -T 14400
#MSUB -M 3500
#MSUB -m work
set -eo pipefail
ROOT=/ccc/work/cont003/gen18004/fierroma/pollution-platform
source "$ROOT/activate_kifmm.sh"
module load llvm/20.1.6 mpi/openmpi/4.1.4 fftw3/vanilla/3.3.10
export PYTHONPATH="$ROOT/tools/kifmm-mpi-v2/python:$PYTHONPATH"
export BEMPP_KIFMM_LIBRARY="$ROOT/tools/kifmm-mpi-v2-sleef/lib/libkifmm.so"
if [ "$POLLUTION_FMM_BACKEND" = kifmm ]; then test -s "$BEMPP_KIFMM_LIBRARY"; fi
THREADS=${SLURM_CPUS_PER_TASK:-32}
export OMP_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS"
export NUMBA_NUM_THREADS="$THREADS" RAYON_NUM_THREADS="$THREADS"
export NUMBA_CACHE_DIR="$ROOT/numba-cache"
OUT="$ROOT/../pollution-output/inlet-fmm-dense-compare"
mkdir -p "$OUT"
OUT=$(mktemp -d "$OUT/run.XXXXXX")
echo "backend=$POLLUTION_FMM_BACKEND nodes=$POLLUTION_DENSE_NODES threads=$THREADS results=$OUT/results.jsonl"
cd "$OUT"
ccc_mprun python -X faulthandler -uc 'import ctypes, os, runpy, sys
ctypes.CDLL("libmpi.so.40", mode=ctypes.RTLD_GLOBAL)
script = sys.argv.pop(1)
sys.argv[0] = script
sys.path.insert(0,os.path.dirname(script))
runpy.run_path(script,run_name="__main__")' \
    "$POLLUTION_DENSE_BENCH_ROOT/validation/fmm_dense_compare.py" \
    --mesh "$POLLUTION_BENCH_MESH" --dense "$POLLUTION_DENSE_REFERENCE" \
    --backend "$POLLUTION_FMM_BACKEND" --nodes "$POLLUTION_DENSE_NODES" \
    --ncrit "${POLLUTION_NCRIT:-100}" --output "$OUT/results.jsonl"
