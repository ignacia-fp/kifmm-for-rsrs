#!/usr/bin/env bash
#MSUB -r inlet-dense-mpi
#MSUB -A gen18004
#MSUB -q rome
#MSUB -n 2
#MSUB -N 2
#MSUB -c 32
#MSUB -T 21600
#MSUB -M 3500
#MSUB -m work
set -eo pipefail
ROOT=/ccc/work/cont003/gen18004/fierroma/pollution-platform
source "$ROOT/activate_kifmm.sh"
module load llvm/20.1.6 mpi/openmpi/4.1.4
export PYTHONPATH="$ROOT/tools/kifmm-mpi-v2/python:$PYTHONPATH"
THREADS=${SLURM_CPUS_PER_TASK:-32}
export OMP_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS"
export NUMBA_NUM_THREADS="$THREADS"
export NUMBA_CACHE_DIR="$ROOT/numba-cache"
OUT="$ROOT/../pollution-output/inlet-distributed-dense"
mkdir -p "$OUT"
OUT=$(mktemp -d "$OUT/run.XXXXXX")
echo "results=$OUT/results.jsonl mesh=$POLLUTION_BENCH_MESH"
EXTRA=()
if [ "${POLLUTION_DENSE_VALIDATE:-0}" = 1 ]; then EXTRA+=(--validate); fi
if [ "${POLLUTION_DENSE_SOLVE:-1}" = 1 ]; then EXTRA+=(--gmres); fi
ccc_mprun python -X faulthandler -uc 'import ctypes, os, runpy, sys
ctypes.CDLL("libmpi.so.40", mode=ctypes.RTLD_GLOBAL)
script = sys.argv.pop(1)
sys.argv[0] = script
sys.path.insert(0, os.path.dirname(script))
runpy.run_path(script, run_name="__main__")' \
    "$POLLUTION_DENSE_BENCH_ROOT/validation/distributed_dense_benchmark.py" \
    --mesh "$POLLUTION_BENCH_MESH" --kappa "${POLLUTION_BENCH_KAPPA:-11.05}" \
    --require-nodes "${POLLUTION_DENSE_NODES:-2}" --output "$OUT/results.jsonl" "${EXTRA[@]}"
