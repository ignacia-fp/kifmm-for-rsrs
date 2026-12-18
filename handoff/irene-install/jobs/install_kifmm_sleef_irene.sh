#!/usr/bin/env bash
#MSUB -r kifmm-sleef-build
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
ORIGINAL="$ROOT/tools/kifmm-mpi-v2"
source "$ROOT/activate_kifmm.sh"
module load llvm/20.1.6 rust/1.93.0 mpi/openmpi/4.1.4
export CC=gcc CXX=g++ BZIP2_NO_PKG_CONFIG=1
if [ -n "${OPENBLAS_LIBDIR:-}" ]; then
    export LIBRARY_PATH="$OPENBLAS_LIBDIR${LIBRARY_PATH:+:$LIBRARY_PATH}"
fi
export RUSTFLAGS='-C target-cpu=x86-64-v3'
export CMAKE_BUILD_PARALLEL_LEVEL=${SLURM_CPUS_PER_TASK:-16}
export NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export NUMBA_CACHE_DIR="$ROOT/numba-cache"
DEST="$ROOT/tools/kifmm-mpi-v2-sleef"
test ! -e "$DEST"
STAGE=${POLLUTION_SLEEF_STAGE:-}
if [ -z "$STAGE" ]; then STAGE=$(mktemp -d "$ROOT/tools/.kifmm-sleef.XXXXXX"); fi
echo "Staging: $STAGE"
mkdir -p "$STAGE/src" "$STAGE/lib"
if [ ! -f "$STAGE/src/Cargo.toml" ]; then
    rsync -a --exclude='/target/' "$ORIGINAL/src/kifmm-for-rsrs/" "$STAGE/src/"
fi
rsync -a --exclude='/target/' "$ORIGINAL/src/green-kernels/" "$STAGE/green-kernels/"
if [ ! -f "$STAGE/sleef/CMakeLists.txt" ]; then tar -xf "$POLLUTION_SLEEF_ARCHIVE" -C "$STAGE"; fi
export POLLUTION_SLEEF_SOURCE="$STAGE/sleef"
cd "$STAGE/src"
# In the isolated vendored copy, replace the network clone with the pinned
# source archive and disable SLEEF's optional tests and unrelated libraries.
python - <<'PY'
import hashlib
import json
from pathlib import Path
p = Path('vendor/rlst/build.rs')
s = p.read_text()
if 'POLLUTION_SLEEF_SOURCE' in s:
    raise SystemExit(0)
start = s.index('    let sleef_dir = out_dir.join("sleef");')
end = s.index('    Config::new(sleef_dir.clone())', start)
s = s[:start] + '    let sleef_dir = PathBuf::from(env::var("POLLUTION_SLEEF_SOURCE").unwrap());\n' + s[end:]
s = s.replace('Config::new(sleef_dir.clone())', 'Config::new(sleef_dir.clone())\n        .define("BUILD_SHARED_LIBS", "OFF")\n        .define("CMAKE_POSITION_INDEPENDENT_CODE", "ON")\n        .define("SLEEF_BUILD_TESTS", "OFF")\n        .define("SLEEF_BUILD_GNUABI_LIBS", "OFF")\n        .define("CMAKE_INSTALL_LIBDIR", "lib")', 1)
s = s.replace('println!("cargo:rustc-link-lib=static=sleef");\n    println!("cargo:rustc-link-lib=static=sleef_interface");', 'println!("cargo:rustc-link-search=native={}", out_dir.join("lib").display());\n    println!("cargo:rustc-link-lib=static=sleef_interface");\n    println!("cargo:rustc-link-lib=static=sleef");', 1)
p.write_text(s)
checksum = p.parent / '.cargo-checksum.json'
data = json.loads(checksum.read_text())
data['files']['build.rs'] = hashlib.sha256(p.read_bytes()).hexdigest()
checksum.write_text(json.dumps(data))
PY
echo 'Building isolated KiFMM with RLST SLEEF enabled'
cargo build --offline --release -p kifmm \
    --features mpi,rlst/openblas,rlst/disable_system_blas_lapack,rlst/sleef \
    --jobs "${SLURM_CPUS_PER_TASK:-16}"
install -m 755 target/release/libkifmm.so "$STAGE/lib/libkifmm.so"
grep -l '\\"sleef\\"' target/release/.fingerprint/rlst-*/lib-rlst.json
nm "$STAGE/lib/libkifmm.so" | grep -E 'rlst_avx_sin_cos_f64|Sleef_sincosd4_u10avx2'
export PYTHONPATH="$ORIGINAL/python:$PYTHONPATH"
export BEMPP_KIFMM_LIBRARY="$STAGE/lib/libkifmm.so"
python -c 'from bempp_cl.api.fmm.kifmm import _load_kifmm_library; print(_load_kifmm_library())'
mv "$STAGE" "$DEST"
echo "Installed isolated SLEEF build: $DEST/lib/libkifmm.so"
