#!/usr/bin/env bash
#MSUB -r inlet-fmm-passes
#MSUB -A gen18004
#MSUB -q rome
#MSUB -n 1
#MSUB -N 1
#MSUB -c 32
#MSUB -T 3600
#MSUB -M 3500
#MSUB -m work
set -eo pipefail
ROOT=/ccc/work/cont003/gen18004/fierroma/pollution-platform
source "$ROOT/activate_kifmm.sh"
module load llvm/20.1.6 mpi/openmpi/4.1.4 fftw3/vanilla/3.3.10
export PYTHONPATH="$ROOT/tools/kifmm-mpi-v2/python:$PYTHONPATH"
export BEMPP_KIFMM_LIBRARY="${POLLUTION_KIFMM_LIBRARY:-$ROOT/tools/kifmm-mpi-v2/lib/libkifmm.so}"
if [ "$POLLUTION_FMM_BACKEND" = kifmm ]; then test -s "$BEMPP_KIFMM_LIBRARY"; fi
THREADS=${SLURM_CPUS_PER_TASK:-32}
export RAYON_NUM_THREADS="$THREADS" NUMBA_NUM_THREADS="$THREADS"
export OMP_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS"
export NUMBA_CACHE_DIR="$ROOT/numba-cache"
OUT="$ROOT/../pollution-output/native-fmm-passes"
mkdir -p "$OUT"
OUT=$(mktemp -d "$OUT/run.XXXXXX")
cd "$OUT"
echo "host=$(hostname -s) threads=$THREADS library=$BEMPP_KIFMM_LIBRARY m2l_baseline=${KIFMM_M2L_BASELINE:-off} results=$OUT/profile.log"
python -u "$POLLUTION_PASS_DRIVER" --backend "$POLLUTION_FMM_BACKEND" \
    --cloud "$POLLUTION_POINT_CLOUD" --points "${POLLUTION_POINT_COUNT:-100000}" \
    --mesh "$POLLUTION_BENCH_MESH" --kappa "$POLLUTION_BENCH_KAPPA" \
    --order "$POLLUTION_FMM_ORDER" --ncrit "${POLLUTION_NCRIT:-400}" | tee profile.log
