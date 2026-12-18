#!/usr/bin/env bash
#MSUB -r inlet-k50-accuracy
#MSUB -A gen18004
#MSUB -q rome
#MSUB -n 1
#MSUB -N 1
#MSUB -c 32
#MSUB -T 10800
#MSUB -M 3500
#MSUB -m work
set -eo pipefail
ROOT=/ccc/work/cont003/gen18004/fierroma/pollution-platform
source "$ROOT/activate_kifmm.sh"
module load llvm/20.1.6 mpi/openmpi/4.1.4 fftw3/vanilla/3.3.10
export PYTHONPATH="$ROOT/tools/kifmm-mpi-v2/python:$PYTHONPATH"
export BEMPP_KIFMM_LIBRARY="$ROOT/tools/kifmm-mpi-v2/lib/libkifmm.so"
THREADS=${SLURM_CPUS_PER_TASK:-32}
export OMP_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS"
export NUMBA_NUM_THREADS="$THREADS" RAYON_NUM_THREADS="$THREADS"
export NUMBA_CACHE_DIR="$ROOT/numba-cache"
OUT="$ROOT/../pollution-output/${POLLUTION_ACCURACY_OUTPUT:-inlet-k50-accuracy}"
mkdir -p "$OUT"
OUT=$(mktemp -d "$OUT/run.XXXXXX")
cd "$OUT"
echo "host=$(hostname -s) results=$OUT/accuracy.jsonl"
python -u - <<'PY'
import gc
import json
import os
from pathlib import Path
from time import perf_counter

import bempp_cl.api as api
from bempp_cl.api.fmm.kifmm import KifmmInterface
from bempp_cl.api.fmm.exafmm import ExafmmInterface
import numpy as np

with np.load(os.environ["POLLUTION_BENCH_MESH"]) as data:
    grid = api.Grid(data["vertices"], data["elements"], domain_indices=data["domains"])
p4 = api.function_space(grid, "P", 4, scatter=False)
points = grid.map_to_point_cloud(8, precision="double")
rng = np.random.default_rng(14)
rng.standard_normal(grid.number_of_elements)
rng.standard_normal(grid.number_of_elements)
n = p4.global_dof_count
x = (rng.standard_normal(n) + 1j*rng.standard_normal(n)) / np.sqrt(2*n)
charges = p4.map_to_points(8) @ x
indices = np.sort(np.random.default_rng(2026).choice(len(points), 96, replace=False))
k = float(os.environ.get("POLLUTION_BENCH_KAPPA", "50"))

def direct(mode):
    # Evaluate the same discrete point kernel, excluding coincident self terms.
    alpha = 1j*k if mode == "helmholtz" else -k
    result = np.zeros((len(indices), 4), dtype=np.complex128)
    for i, index in enumerate(indices):
        delta = points[index] - points
        r = np.linalg.norm(delta, axis=1)
        valid = r > 0
        r = r[valid]
        terms = charges[valid] * np.exp(alpha*r) / (4*np.pi*r)
        result[i, 0] = terms.sum()
        result[i, 1:] = (delta[valid] * (terms*(alpha*r - 1)/r**2)[:, None]).sum(axis=0)
    return result

def report(**row):
    line = json.dumps(row)
    print(line, flush=True)
    with Path("accuracy.jsonl").open("a") as file:
        file.write(line + "\n")

backend = os.environ["POLLUTION_FMM_BACKEND"]
interface_class = {"kifmm": KifmmInterface, "exafmm": ExafmmInterface}[backend]
print(f"backend={backend} source/target points={len(points)} sampled targets={len(indices)}", flush=True)
for mode in os.environ.get("POLLUTION_ACCURACY_MODES", "helmholtz,modified_helmholtz").split(","):
    truth = direct(mode)
    for order in map(int, os.environ.get("POLLUTION_ACCURACY_ORDERS", "8,10,12,14,16").split(",")):
        print(f"Starting {mode} order={order}", flush=True)
        start = perf_counter()
        interface = interface_class(points, points, mode, wavenumber=k,
                                    expansion_order=order, ncrit=api.GLOBAL_PARAMETERS.fmm.ncrit)
        setup = perf_counter() - start
        start = perf_counter()
        if backend == "exafmm" and mode == "modified_helmholtz":
            # The native modified Helmholtz interface is real-valued.
            real = interface.evaluate(np.ascontiguousarray(charges.real), apply_singular_correction=False)[indices].copy()
            imag = interface.evaluate(np.ascontiguousarray(charges.imag), apply_singular_correction=False)[indices].copy()
            result = real + 1j * imag
        else:
            result = interface.evaluate(charges, apply_singular_correction=False)[indices]
        elapsed = perf_counter() - start
        error = result - truth
        report(backend=backend, mode=mode, order=order, kappa=k, triangles=grid.number_of_elements,
               p4Dofs=n, sourcePoints=len(points), targetsSampled=len(indices),
               setupSeconds=setup, evaluationSeconds=elapsed,
               potentialRelativeError=float(np.linalg.norm(error[:, 0])/np.linalg.norm(truth[:, 0])),
               gradientRelativeError=float(np.linalg.norm(error[:, 1:])/np.linalg.norm(truth[:, 1:])))
        np.savez(f"{mode}-p{order}.npz", indices=indices, direct=truth, evaluated=result)
        del interface
        gc.collect()
PY
