#!/usr/bin/env bash
#MSUB -r kifmm-m2l-build
#MSUB -A gen18004
#MSUB -q rome
#MSUB -n 1
#MSUB -N 1
#MSUB -c 16
#MSUB -T 7200
#MSUB -M 3500
#MSUB -m work
set -eo pipefail
ROOT=/ccc/work/cont003/gen18004/fierroma/pollution-platform
ORIGINAL="$ROOT/tools/kifmm-mpi-v2-sleef"
source "$ROOT/activate_kifmm.sh"
module load llvm/20.1.6 rust/1.93.0 mpi/openmpi/4.1.4
export CC=gcc CXX=g++ BZIP2_NO_PKG_CONFIG=1
export RUSTFLAGS='-C target-cpu=x86-64-v3'
export LIBRARY_PATH="${OPENBLAS_LIBDIR:?}${LIBRARY_PATH:+:$LIBRARY_PATH}"
export CMAKE_BUILD_PARALLEL_LEVEL=${SLURM_CPUS_PER_TASK:-16}
export NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export NUMBA_CACHE_DIR="$ROOT/numba-cache"
DEST="$ROOT/tools/kifmm-mpi-v2-sleef-m2l"
test ! -e "$DEST"
STAGE=$(mktemp -d "$ROOT/tools/.kifmm-m2l.XXXXXX")
echo "Staging: $STAGE"
mkdir -p "$STAGE/src" "$STAGE/lib"
rsync -a --exclude='/target/' "$ORIGINAL/src/" "$STAGE/src/"
rsync -a --exclude='/target/' "$ORIGINAL/green-kernels/" "$STAGE/green-kernels/"
export POLLUTION_SLEEF_SOURCE="$ORIGINAL/sleef"
cd "$STAGE/src"
python "$POLLUTION_M2L_PATCH"
cargo build --offline --release -p kifmm \
    --features mpi,rlst/openblas,rlst/disable_system_blas_lapack,rlst/sleef \
    --jobs "${SLURM_CPUS_PER_TASK:-16}"
install -m 755 target/release/libkifmm.so "$STAGE/lib/libkifmm.so"
export PYTHONPATH="$ROOT/tools/kifmm-mpi-v2/python:$PYTHONPATH"
export BEMPP_KIFMM_LIBRARY="$STAGE/lib/libkifmm.so"
python -c 'from bempp_cl.api.fmm.kifmm import _load_kifmm_library; print(_load_kifmm_library())'
mv "$STAGE" "$DEST"
echo "Installed $DEST/lib/libkifmm.so"
